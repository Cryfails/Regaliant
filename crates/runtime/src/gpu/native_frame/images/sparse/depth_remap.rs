//! Guest HTILE only proves the representation of ingested texels. Vulkan
//! sparse metadata has its own lifetime and is never populated with these words.

use crate::gpu::native_frame::images::*;
use crate::gpu::native_frame::issue::barrier::{ClearEvidence, Held, Subresources};
use crate::gpu::native_frame::issue::seam::RetireGate;
use crate::mem::{DirectBacking, direct_backing_current, direct_backing_survived};
use super::{Part, Residency, Tail, units};
use super::make::SparseRecord;
use super::feed::{ImageChange, UnitBacking};

pub(super) const SOURCE_UNPROVEN: &str = "image_map_depth_stencil_source_unproven";
const SCRATCH_BUDGET: u64 = 64 << 20;
const SCRATCH_FULL: &str = "image_map_depth_stencil_scratch_budget";

#[derive(Clone, Copy, Debug)]
struct Rectangle {
    plane: DsPlane,
    layer: u32,
    level: u32,
    rect: vk::Rect2D,
}

fn part_rectangles(rec: &SparseRecord, part: Part, primary: DsPlane) -> Result<Vec<Rectangle>, &'static str> {
    use units::Place;
    let Some(place) = units::place_of_in(part, &rec.fs, &rec.geom, rec.block_bytes, rec.compressed, rec.block_mode, &rec.extra) else {
        return Err(primary.layout_error());
    };
    let (planes, fs, levels) = match part {
        Part::Meta(_) => return Ok(Vec::new()),
        Part::Stencil(_) | Part::StencilTail(_) => {
            let stencil = rec.extra.stencil.as_ref().ok_or(DsPlane::Stencil.layout_error())?;
            (&[DsPlane::Stencil][..], &stencil.fs, &stencil.levels)
        }
        _ if primary == DsPlane::Depth && rec.stencil.is_some() && rec.extra.stencil.is_none() =>
            (&[DsPlane::Depth, DsPlane::Stencil][..], &rec.fs, &rec.geom),
        _ => (std::slice::from_ref(&primary), &rec.fs, &rec.geom),
    };
    let rect = |x, y, width, height| vk::Rect2D {
        offset: vk::Offset2D { x: x as i32, y: y as i32 }, extent: vk::Extent2D { width, height },
    };
    let mut out = Vec::new();
    match place {
        Place::Blocks { mip_level, array_layer, offset: [x, y, 0], extent: [width, height, 1], .. } => {
            for &plane in planes {
                out.push(Rectangle { plane, layer: array_layer, level: mip_level, rect: rect(x, y, width, height) });
            }
        }
        Place::Opaque { .. } => {
            let (Part::Tail(Tail { layer }) | Part::StencilTail(Tail { layer })) = part else { return Err(primary.layout_error()) };
            // Vulkan VkSparseImageMemoryRequirements: SINGLE_MIPTAIL means
            // "the size of the whole mip tail"; otherwise the tail is per layer.
            let layers = if fs.single_miptail() { 0..rec.layers } else { layer..layer + 1 };
            let (lo, hi) = units::part_levels(fs, rec.levels, part);
            for level in lo..=hi {
                let m = levels.get(level as usize).ok_or(primary.layout_error())?;
                for layer in layers.clone() {
                    for &plane in planes {
                        out.push(Rectangle { plane, layer, level, rect: rect(0, 0, m.texel_w, m.texel_h) });
                    }
                }
            }
        }
        _ => return Err(primary.layout_error()),
    }
    Ok(out)
}

impl Rectangle {
    fn matches(self, other: Self) -> bool {
        (self.plane, self.layer, self.level, self.rect.offset.x, self.rect.offset.y, self.rect.extent.width, self.rect.extent.height)
            == (other.plane, other.layer, other.level, other.rect.offset.x, other.rect.offset.y, other.rect.extent.width, other.rect.extent.height)
    }
    fn subresources(self) -> Subresources {
        Subresources { mip: self.level, levels: 1, layer: self.layer, layers: 1 }
    }

    fn layers(self, scratch: bool) -> vk::ImageSubresourceLayers {
        vk::ImageSubresourceLayers::default().aspect_mask(match self.plane {
            DsPlane::Depth => vk::ImageAspectFlags::DEPTH, DsPlane::Stencil => vk::ImageAspectFlags::STENCIL,
        }).mip_level(if scratch { 0 } else { self.level }).base_array_layer(if scratch { 0 } else { self.layer }).layer_count(1)
    }

    fn copy(self, to_scratch: bool) -> vk::ImageCopy {
        let zero = vk::Offset3D::default();
        let offset = vk::Offset3D { x: self.rect.offset.x, y: self.rect.offset.y, z: 0 };
        let extent = vk::Extent3D { width: self.rect.extent.width, height: self.rect.extent.height, depth: 1 };
        vk::ImageCopy::default().src_subresource(self.layers(!to_scratch)).dst_subresource(self.layers(to_scratch))
            .src_offset(if to_scratch { offset } else { zero }).dst_offset(if to_scratch { zero } else { offset }).extent(extent)
    }
}

fn backing_for(part: Part, plane: DsPlane, primary: DsPlane, backing: UnitBacking) -> Option<DirectBacking> {
    if plane == primary || matches!(part, Part::Stencil(_) | Part::StencilTail(_)) { backing.primary } else { backing.stencil }
}

fn same_allocation(old: DirectBacking, new: DirectBacking) -> bool {
    old.physical == new.physical && old.len == new.len && old.lifetime == new.lifetime
        && new.exposure == old.exposure.saturating_add(1)
}

struct Scratch {
    image: vk::Image,
    memory: vk::DeviceMemory,
    bytes: u64,
    backing: DirectBacking,
    metadata: Option<DirectBacking>,
    region: Rectangle,
    format: vk::Format,
    aspects: vk::ImageAspectFlags,
    samples: u32,
    shape: (u32, u32, u64, u32),
    pattern: Option<Held>,
    source: (super::SparseId, u64),
    confirmed: bool,
}

#[derive(Default)]
pub(in crate::gpu::native_frame::images) struct DepthMoves {
    saved: Vec<Scratch>,
    retired: Vec<Scratch>,
    bytes: u64,
}

impl DepthMoves {
    pub(in crate::gpu::native_frame::images) fn is_empty(&self) -> bool {
        self.saved.is_empty() && self.retired.is_empty()
    }

    fn expire(&mut self) {
        let mut i = 0;
        while i < self.saved.len() {
            if direct_backing_survived(self.saved[i].backing) && self.saved[i].metadata.is_none_or(direct_backing_survived) {
                i += 1;
            } else {
                self.retired.push(self.saved.swap_remove(i));
            }
        }
    }

    pub(in crate::gpu::native_frame::images) fn finish(&mut self, changes: &[ImageChange]) {
        for change in changes.iter().filter(|c| c.depth_tracked) {
            let mut i = 0;
            while i < self.saved.len() {
                let item = &mut self.saved[i];
                if item.source != (change.id, change.generation) {
                    i += 1;
                } else if change.refusal.is_some() {
                    self.retired.push(self.saved.swap_remove(i));
                } else {
                    item.confirmed = true;
                    i += 1;
                }
            }
        }
    }

    pub(in crate::gpu::native_frame::images) fn reap(&mut self, gate: &dyn RetireGate, placer: &memplace::SharedPlacer) {
        let mut i = 0;
        while i < self.retired.len() {
            let image = self.retired[i].image;
            if gate.passed(image) {
                gate.forget(image);
                let item = self.retired.swap_remove(i);
                self.bytes -= item.bytes;
                item.free(placer);
            } else {
                i += 1;
            }
        }
    }

    pub(in crate::gpu::native_frame::images) fn free(&mut self, placer: &memplace::SharedPlacer) {
        for item in self.saved.drain(..).chain(self.retired.drain(..)) {
            item.free(placer);
        }
        self.bytes = 0;
    }
}

impl Scratch {
    fn free(self, placer: &memplace::SharedPlacer) {
        let c = ctx();
        unsafe {
            c.device.destroy_image(self.image, None);
            if !placer.release_on(c, self.image) {
                c.device.free_memory(self.memory, None);
            }
        }
    }
}

fn pattern(e: &Entry, rec: &dyn Recorder, r: Rectangle) -> Result<Option<Held>, &'static str> {
    if e.samples == 1 {
        return Ok(None);
    }
    let p = rec.depth_image_initial(e.image).ok_or(name::IMAGE_DEPTH_LOCATIONS)?;
    if rec.depth_pattern_check(e.image, r.subresources(), p, ClearEvidence::PendingUnproven)?.is_some() {
        return Err(name::IMAGE_DEPTH_LOCATIONS);
    }
    Ok(Some(p))
}

impl NativeImages {
    pub(in crate::gpu::native_frame) fn preserve_depth_remap(&mut self, io: &mut Io<'_>, change: &ImageChange) -> bool {
        self.depth_moves.expire();
        let Some(base) = self.surfaces.iter().find_map(|(&base, e)| (e.sparse == Some(change.id) && e.image == change.image).then_some(base)) else {
            return false;
        };
        let mut saved = false;
        for delta in &change.depth {
            let setup = (|| {
                let e = self.surfaces.get(&base).ok_or(SOURCE_UNPROVEN)?;
                let r = self.sparse.records.get(&change.id).ok_or(SOURCE_UNPROVEN)?;
                let primary = DsPlane::of_aspect(super::dense::copy_aspect(e.format, e.aspect)).ok_or(SOURCE_UNPROVEN)?;
                Ok::<_, &'static str>((primary, part_rectangles(r, delta.part, primary)?))
            })();
            let Ok((primary, rects)) = setup else { continue };
            for r in rects {
                let Some(old) = backing_for(delta.part, r.plane, primary, delta.old) else { continue };
                let incoming = backing_for(delta.part, r.plane, primary, delta.incoming);
                if (incoming == Some(old) || incoming.is_some_and(|new| same_allocation(old, new))) && !delta.metadata_replaced
                    || !direct_backing_survived(old)
                {
                    continue;
                }
                if let Err(why) = self.preserve_rectangle(io, base, old, delta.old.metadata, r, (change.id, change.generation)) {
                    if why == SCRATCH_FULL {
                        io.holes.hole(Hole::new(why, base));
                    }
                } else {
                    saved = true;
                }
            }
        }
        saved
    }

    fn preserve_rectangle(
        &mut self, io: &mut Io<'_>, base: u64, backing: DirectBacking, metadata: Option<DirectBacking>, region: Rectangle,
        transaction: (super::SparseId, u64),
    ) -> Result<(), &'static str> {
        let e = &self.surfaces[&base];
        let plane = e.checked_plane(region.plane, e.image, (region.level, 1), (region.layer, 1))?;
        if plane.is_plain() || !metadata.is_some_and(direct_backing_survived) {
            return Err(SOURCE_UNPROVEN);
        }
        let range = plane.layer_range(region.layer).ok_or(region.plane.layout_error())?;
        let sub = (region.layer, 1);
        if e.stale || io.arena.gpu_written(range) || self.refill_view_owed(base, (region.level, region.level), sub)
            || self.ledger.homes.has_skipped_writer(range.base, range.base + range.len)
            || e.depth_contents.as_ref().is_some_and(|c| c.missing(region.plane, sub))
        {
            return Err(SOURCE_UNPROVEN);
        }
        if region.plane == DsPlane::Depth {
            self.check_held_depth_texels(e, base, range, (region.level, 1), sub)?;
        } else {
            e.check_stencil_read(io.arena, e.image, (region.level, 1), sub)?;
            if let Some(meta) = plane.htile_layers(sub) {
                if io.arena.gpu_written(meta) || self.meta.find(meta.base, meta.base + meta.len) != metaclear::Found::None
                    || self.ledger.homes.has_skipped_writer(meta.base, meta.base + meta.len)
                {
                    return Err(SOURCE_UNPROVEN);
                }
            }
            if self.ledger.unproven_of(base, range.base, region.level, region.level, sub, e.holes_for_plane(region.plane, sub), e.incomplete).is_some() {
                return Err(SOURCE_UNPROVEN);
            }
        }
        super::dense::check_map_copy_queue(e.aspect, io.rec.graphics_queue())?;
        let pattern = pattern(e, io.rec, region)?;
        // A 2x2 pattern is anchored at absolute framebuffer coordinates.
        if pattern.is_some_and(|p| p.1 && (region.rect.offset.x | region.rect.offset.y) & 1 != 0) {
            return Err(name::IMAGE_DEPTH_LOCATIONS);
        }
        let spec = createinfo::CreateSpec {
            flags: msaaimg::create_flags(true, false, e.locations), image_type: vk::ImageType::TYPE_2D, format: e.format,
            extent: region.copy(true).extent, mip_levels: 1, array_layers: 1, samples: vk::SampleCountFlags::from_raw(e.samples),
            tiling: vk::ImageTiling::OPTIMAL, usage: msaaimg::usage_ms(true, false, false),
            initial_layout: vk::ImageLayout::UNDEFINED, cube_ok: false,
        };
        let (source, aspects, format, samples, custom) = (e.image, e.aspect, e.format, e.samples, e.locations);
        let shape = (e.width, e.height, plane.slice_stride(), plane.sw_mode());
        let logical_bytes: u64 = [vk::ImageAspectFlags::DEPTH, vk::ImageAspectFlags::STENCIL]
            .into_iter().filter_map(|a| format_table::aspect_bytes(format, a)).map(u64::from).sum();
        let bytes = (u64::from(spec.extent.width) * u64::from(spec.extent.height) * u64::from(samples) * logical_bytes).next_multiple_of(65536);
        if self.depth_moves.bytes.checked_add(bytes).is_none_or(|total| total > SCRATCH_BUDGET) {
            return Err(SCRATCH_FULL);
        }
        let sharing = self.sharing_for_new_image();
        let (image, memory) = self.make_image(&spec, None, &sharing)?;
        let bytes = unsafe { ctx().device.get_image_memory_requirements(image) }.size;
        let scratch = Scratch { image, memory, bytes, backing, metadata, region, format, aspects, samples, shape, pattern, source: transaction, confirmed: false };
        if self.depth_moves.bytes.checked_add(bytes).is_none_or(|total| total > SCRATCH_BUDGET) {
            scratch.free(&self.placer);
            return Err(SCRATCH_FULL);
        }
        let dst = Subresources { mip: 0, levels: 1, layer: 0, layers: 1 };
        if samples > 1 {
            io.rec.depth_image_created(image, dst, custom, pattern);
        }
        // Vulkan vkCmdCopyImage VUID 00136: "The sample count of srcImage and
        // dstImage must match". The recorder transitions the driver's image
        // (RADV radv_handle_depth_image_transition), not the guest HTILE.
        io.rec.image_use(source, aspects, Use::TransferSrc);
        io.rec.image_use(image, aspects, Use::TransferDst);
        let cmd = io.rec.cmd();
        self.depth_moves.bytes += bytes;
        if let Some(why) = io.rec.failed().or_else(|| (cmd == vk::CommandBuffer::null()).then_some(SOURCE_UNPROVEN)) {
            self.depth_moves.retired.push(scratch);
            return Err(why);
        }
        unsafe { ctx().device.cmd_copy_image(cmd, source, vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &[region.copy(true)]) };
        if let Some(p) = pattern {
            io.rec.depth_image_rendered(image, dst, p, region.layers(true).aspect_mask);
        }
        self.depth_moves.saved.push(scratch);
        Ok(())
    }

    pub(in crate::gpu::native_frame) fn abandon_unsubmitted_depth_remaps(&mut self) {
        self.depth_moves.retired.append(&mut self.depth_moves.saved);
    }

    pub(super) fn remap_depth(&mut self, io: &mut Io<'_>, base: u64, change: &ImageChange) -> Result<(), &'static str> {
        if let Some(why) = change.refusal {
            return Err(why);
        }
        let e = self.surfaces.get(&base).ok_or(SOURCE_UNPROVEN)?;
        let primary = DsPlane::of_aspect(super::dense::copy_aspect(e.format, e.aspect)).ok_or(SOURCE_UNPROVEN)?;
        let rec = self.sparse.records.get(&change.id).ok_or(SOURCE_UNPROVEN)?;
        if e.image != change.image || (change.depth.is_empty() && change.generation != 0 && change.mapped.is_empty() && change.unmapped.is_empty()) {
            return Err(SOURCE_UNPROVEN);
        }
        let mut staged = Vec::new();
        let mut multisample = Vec::new();
        let mut transfers = Vec::new();
        let mut copies = Vec::new();
        for &part in &change.mapped {
            if matches!(part, Part::Meta(_)) { continue }
            let backing = change.depth.iter().find(|d| d.part == part).ok_or(SOURCE_UNPROVEN)?;
            let rects = part_rectangles(rec, part, primary)?;
            for r in rects {
                let old = backing_for(part, r.plane, primary, backing.old);
                let incoming = backing_for(part, r.plane, primary, backing.incoming);
                let plane = e.checked_plane(r.plane, change.image, (r.level, 1), (r.layer, 1))?;
                let changed_meta = !plane.is_plain() && backing.metadata_replaced;
                if incoming.is_some() && old == incoming && !changed_meta {
                    // Only the sibling of this aspect changed. Its binding
                    // and logical samples in this resident region survived.
                    continue;
                }
                if !changed_meta && old.zip(incoming).is_some_and(|(old, new)| same_allocation(old, new) && direct_backing_current(new)) {
                    // Resident-to-resident remap of the same allocation:
                    // the binder kept the engine-owned page in place.
                    continue;
                }
                if let Some((index, src, incoming)) = incoming.and_then(|incoming| self.depth_moves.saved.iter().enumerate().filter(|(_, src)| {
                    src.confirmed && same_allocation(src.backing, incoming)
                        && src.metadata.zip(backing.incoming.metadata).is_some_and(|(old, new)| {
                            (old == new || same_allocation(old, new)) && direct_backing_current(new)
                        })
                        && src.region.matches(r) && src.format == e.format && src.samples == e.samples
                        && src.shape == (e.width, e.height, plane.slice_stride(), plane.sw_mode())
                        && src.aspects == e.aspect
                }).max_by_key(|(_, src)| src.source.1).map(|(index, src)| (index, src, incoming))) {
                    let range = plane.layer_range(r.layer).ok_or(r.plane.layout_error())?;
                    if !direct_backing_current(incoming) || pattern(e, io.rec, r)? != src.pattern
                        || io.arena.gpu_written(range) || self.ledger.homes.has_skipped_writer(range.base, range.base + range.len)
                    {
                        return Err(SOURCE_UNPROVEN);
                    }
                    copies.push((index, r));
                    continue;
                }
                let guest = if r.plane == primary { e.layout.as_ref().map_err(|r| r.name())? } else {
                    &rec.stencil.as_ref().ok_or(r.plane.layout_error())?.layout
                };
                plane.check_map_layout(r.plane, plane.range().base, guest, e.levels, e.layers)?;
                let ms_layout;
                let guest = if e.samples > 1 {
                    ms_layout = plane.raw_msaa_layout(r.plane)?;
                    &ms_layout
                } else { guest };
                let range = part_read_range(rec, part, primary, plane, guest, r)?;
                self.raw_source_check(io.arena, range).map_err(|_| SOURCE_UNPROVEN)?;
                if let Some((meta, tiled_stencil)) = plane.raw_metadata(r.layer)? {
                    if incoming.is_none() { return Err(SOURCE_UNPROVEN) }
                    self.expanded_depth_source(io.arena, r.plane, meta, tiled_stencil, e.width, e.samples, r.layer, r.rect)?;
                }
                let bytes = read_rectangle(io.arena, guest, plane.range().base, range, r, e.samples, &mut staged)?;
                if e.samples > 1 {
                    multisample.push(bytes);
                } else {
                    super::dense::check_copy_depth_range(e.format, r.layers(false).aspect_mask, &staged[bytes.offset as usize..], &|| self.transfer_caps())?;
                    transfers.push(vk::BufferImageCopy::default().buffer_offset(bytes.offset).image_subresource(r.layers(false))
                        .image_offset(r.copy(true).src_offset).image_extent(r.copy(true).extent));
                }
            }
        }
        // A concurrent map mutation invalidates the whole preflight, before
        // any command can publish the wrong backing's bytes.
        if crate::mem::MAP_GEN.load(std::sync::atomic::Ordering::Acquire) != change.generation {
            return Err(SOURCE_UNPROVEN);
        }
        let (image, aspects) = (e.image, e.aspect);
        if !transfers.is_empty() || !copies.is_empty() {
            super::dense::check_map_copy_queue(aspects, io.rec.graphics_queue())?;
        }
        if !transfers.is_empty() {
            let c = ctx();
            let size = staged.len() as u64;
            let (buffer, memory, ptr) = c.host_buffer(size, vk::BufferUsageFlags::TRANSFER_SRC).map_err(|_| name::IMAGE_UPLOAD)?;
            unsafe { std::ptr::copy_nonoverlapping(staged.as_ptr(), ptr, staged.len()) };
            self.hold(memstat::Kind::Upload, buffer, memory, size);
            io.rec.image_use(image, aspects, Use::TransferDst);
            let cmd = io.rec.cmd();
            if let Some(why) = io.rec.failed().or_else(|| (cmd == vk::CommandBuffer::null()).then_some(SOURCE_UNPROVEN)) {
                return Err(why);
            }
            unsafe { c.device.cmd_copy_buffer_to_image(cmd, buffer, image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &transfers) };
        }
        self.restore_samples_to_held(io, base, &staged, &multisample)?;
        self.copy_preserved_rectangles(io, image, aspects, &copies)?;
        self.commit_depth_residency(io.arena, base, change);
        Ok(())
    }

    /// Dense PRT fallback uses the same logical uploads and aspect-specific
    /// proof. A map event that names only part of a layer gives no authority
    /// to refill the entire Vulkan layer.
    pub(super) fn dense_depth_remap(&mut self, io: &mut Io<'_>, base: u64, events: &[super::MapEvent]) -> Result<(u32, u32), &'static str> {
        let e = self.surfaces.get(&base).ok_or(SOURCE_UNPROVEN)?;
        let d = e.dense.as_ref().ok_or(SOURCE_UNPROVEN)?;
        if e.volume || e.levels != 1 {
            return Err(DsPlane::Depth.layout_error());
        }
        let mut clears = Vec::new();
        let mut staged = Vec::new();
        let mut transfers = Vec::new();
        let mut multisample = Vec::new();
        let mut count = 0;
        for which in [DsPlane::Depth, DsPlane::Stencil] {
            let aspect = if which == DsPlane::Depth { vk::ImageAspectFlags::DEPTH } else { vk::ImageAspectFlags::STENCIL };
            if !e.aspect.contains(aspect) { continue }
            let p = e.checked_plane(which, e.image, (0, 1), (0, e.layers))?;
            let ms = if e.samples > 1 { Some(p.raw_msaa_layout(which)?) } else { None };
            let stencil_layout;
            let data = if let Some(ms) = &ms { ms } else if which == DsPlane::Depth {
                e.layout.as_ref().map_err(|why| why.name())?
            } else {
                let s = SurfaceDesc { sw_mode: p.sw_mode(), format: 1, width: e.width, height: e.height, levels: 1, slices: e.layers, linear_pitch: None };
                stencil_layout = NativeLayout::for_game(&s).map_err(|why| why.name())?;
                &stencil_layout
            };
            p.check_map_layout(which, p.range().base, data, 1, e.layers)?;
            for layer in 0..e.layers {
                let range = p.layer_range(layer).ok_or(which.layout_error())?;
                let end = range.base + range.len;
                let mut touched = RangeSet::default();
                for ev in events.iter().filter(|ev| ev.start < end && range.base < ev.end) {
                    touched.add(ev.start.max(range.base), ev.end.min(end));
                }
                if !touched.overlaps(range.base, end) { continue }
                let rect = vk::Rect2D { offset: vk::Offset2D::default(), extent: vk::Extent2D { width: e.width, height: e.height } };
                let r = Rectangle { layer, plane: which, level: 0, rect };
                let missing = io.arena.non_resident_spans(range);
                let mut absent = RangeSet::default();
                for (lo, hi) in missing { absent.add(lo, hi) }
                if absent.covers(range.base, end) {
                    clears.push((r, pattern(e, io.rec, r)?));
                    continue;
                }
                if absent.overlaps(range.base, end) || !touched.covers(range.base, end) {
                    return Err(SOURCE_UNPROVEN);
                }
                self.raw_source_check(io.arena, range).map_err(|_| SOURCE_UNPROVEN)?;
                if let Some((meta, tiled_stencil)) = p.raw_metadata(layer)? {
                    if crate::mem::direct_backing(range.base, end).is_none() { return Err(SOURCE_UNPROVEN) }
                    self.expanded_depth_source(io.arena, which, meta, tiled_stencil, e.width, e.samples, layer, rect)?;
                }
                let src = read_rectangle(io.arena, data, p.range().base, range, r, e.samples, &mut staged)?;
                if e.samples > 1 {
                    multisample.push(src);
                } else {
                    super::dense::check_copy_depth_range(e.format, aspect, &staged[src.offset as usize..], &|| self.transfer_caps())?;
                    transfers.push(vk::BufferImageCopy::default().buffer_offset(src.offset).image_subresource(r.layers(false))
                        .image_extent(r.copy(false).extent));
                }
                count += 1;
            }
        }
        let generation = events.last().map(|e| e.map_gen).ok_or(SOURCE_UNPROVEN)?;
        if crate::mem::MAP_GEN.load(std::sync::atomic::Ordering::Acquire) != generation {
            return Err(SOURCE_UNPROVEN);
        }
        let (image, aspects) = (e.image, e.aspect);
        let now = io.arena.non_resident_spans(d.range());
        if !clears.is_empty() || !transfers.is_empty() {
            super::dense::check_map_copy_queue(aspects, io.rec.graphics_queue())?;
        }
        if !transfers.is_empty() {
            self.upload_single_sample_remap(io, image, aspects, &staged, &transfers)?;
        }
        self.restore_samples_to_held(io, base, &staged, &multisample)?;
        for (r, pattern) in &clears {
            let aspect = r.layers(false).aspect_mask;
            let init = issue::barrier::Initialize { range: r.subresources(), aspects: aspect };
            io.rec.image_initialize(image, aspects, init);
            let cmd = io.rec.cmd();
            if let Some(why) = io.rec.failed().or_else(|| (cmd == vk::CommandBuffer::null()).then_some(SOURCE_UNPROVEN)) {
                return Err(why);
            }
            let range = vk::ImageSubresourceRange::default().aspect_mask(aspect).base_mip_level(r.level)
                .level_count(1).base_array_layer(r.layer).layer_count(1);
            // Dense residency fallback models the sparse nonresident value.
            // The clear touches this aspect and array slice and no neighbour.
            io.rec.clear_depth_stencil_image(cmd, image, range, vk::ClearDepthStencilValue { depth: 0.0, stencil: 0 });
            io.rec.depth_image_cleared(image, init, (r.plane == DsPlane::Depth).then_some(0.0));
            if let Some(p) = *pattern {
                io.rec.depth_image_rendered(image, r.subresources(), p, aspect);
            }
        }
        if let Some(e) = self.surfaces.get_mut(&base) {
            if let Some(d) = &mut e.dense { d.spans = now }
            if let Ok(layout) = &e.layout {
                let all = (0..e.layers).collect::<BTreeSet<_>>();
                e.device_value = device_value_layers(0, base, e.layers, layout, None, &all, io.arena);
            }
        }
        Ok((clears.len() as u32, count))
    }

    fn upload_single_sample_remap(
        &mut self, io: &mut Io<'_>, image: vk::Image, aspects: vk::ImageAspectFlags, bytes: &[u8], transfers: &[vk::BufferImageCopy],
    ) -> Result<(), &'static str> {
        let c = ctx();
        let size = bytes.len() as u64;
        let (buffer, memory, ptr) = c.host_buffer(size, vk::BufferUsageFlags::TRANSFER_SRC).map_err(|_| name::IMAGE_UPLOAD)?;
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr, bytes.len()) };
        self.hold(memstat::Kind::Upload, buffer, memory, size);
        io.rec.image_use(image, aspects, Use::TransferDst);
        let cmd = io.rec.cmd();
        if let Some(why) = io.rec.failed().or_else(|| (cmd == vk::CommandBuffer::null()).then_some(SOURCE_UNPROVEN)) {
            return Err(why);
        }
        unsafe { c.device.cmd_copy_buffer_to_image(cmd, buffer, image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, transfers) };
        Ok(())
    }

    fn copy_preserved_rectangles(
        &mut self, io: &mut Io<'_>, image: vk::Image, aspects: vk::ImageAspectFlags, copies: &[(usize, Rectangle)],
    ) -> Result<(), &'static str> {
        for &(index, rect) in copies {
            let old = &self.depth_moves.saved[index];
            io.rec.image_use(old.image, aspects, Use::TransferSrc);
            io.rec.image_use(image, aspects, Use::TransferDst);
            let cmd = io.rec.cmd();
            if let Some(why) = io.rec.failed().or_else(|| (cmd == vk::CommandBuffer::null()).then_some(SOURCE_UNPROVEN)) {
                return Err(why);
            }
            unsafe { ctx().device.cmd_copy_image(cmd, old.image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &[rect.copy(false)]) };
            if let Some(p) = old.pattern {
                io.rec.depth_image_rendered(image, rect.subresources(), p, rect.layers(false).aspect_mask);
            }
        }
        let mut used = copies.iter().map(|&(i, _)| i).collect::<Vec<_>>();
        used.sort_unstable();
        used.dedup();
        for i in used.into_iter().rev() {
            self.depth_moves.retired.push(self.depth_moves.saved.swap_remove(i));
        }
        Ok(())
    }

    fn commit_depth_residency(&mut self, arena: &dyn Arena, base: u64, change: &ImageChange) {
        let Some(rec) = self.sparse.records.get_mut(&change.id) else { return };
        let mapped = change.mapped.iter().copied().collect::<BTreeSet<_>>();
        let unmapped = change.unmapped.iter().copied().collect::<BTreeSet<_>>();
        for (part, state) in &mut rec.units {
            if mapped.contains(part) { *state = Residency::Resident }
            if unmapped.contains(part) { *state = Residency::NonResident }
        }
        rec.mask = units::LevelMask::of_planes(&rec.units, rec.layers, rec.levels, &rec.fs, &rec.extra);
        // A move publishes the new writes only after commands have been
        // recorded. Leave any older incomplete layer proof in place.
        if let Some(e) = self.surfaces.get_mut(&base) {
            if let Ok(layout) = &e.layout {
                let all = (0..rec.layers).collect::<BTreeSet<_>>();
                e.device_value = device_value_layers(0, base, rec.layers, layout, rec.view.as_ref(), &all, arena);
            }
        }
    }
}

fn part_read_range(
    rec: &SparseRecord, part: Part, primary: DsPlane, plane: depth_layout::PlaneLayout, layout: &NativeLayout, r: Rectangle,
) -> Result<GuestRange, &'static str> {
    let which = r.plane.layout_error();
    let base = plane.range().base;
    let (unit, fs, block_mode) = match part {
        Part::Unit(u) => if r.plane == primary { (u, rec.fs, rec.block_mode) }
            else { (super::Unit { block: None, ..u }, rec.fs, false) },
        Part::Stencil(u) => {
            let st = rec.extra.stencil.as_ref().ok_or(which)?;
            (u, st.fs, st.block_mode)
        }
        _ => return plane.layer_range(r.layer).ok_or(which),
    };
    let (base, end) = units::guest_extent(layout, base, rec.levels, &fs, block_mode, Part::Unit(unit)).ok_or(which)?;
    Ok(GuestRange { base, len: end - base })
}

fn read_rectangle(
    arena: &dyn Arena, layout: &NativeLayout, plane_base: u64, range: GuestRange, r: Rectangle, samples: u32, dst: &mut Vec<u8>,
) -> Result<depth_restore::Samples, &'static str> {
    let why = r.plane.layout_error();
    let width = r.rect.extent.width;
    let height = r.rect.extent.height;
    let elem = 1usize.checked_shl(layout.elem_log2).ok_or(why)?;
    let stride = if samples == 1 { u64::from(width) * u64::from(height) * elem as u64 }
        else { msaaimg::plane_stride(width, height, layout.elem_log2) };
    let stride = u32::try_from(stride).map_err(|_| why)?;
    let size = stride.checked_mul(samples).ok_or(why)? as usize;
    let at = dst.len().checked_next_multiple_of(upload::STAGE_ALIGN).ok_or(why)?;
    let end = at.checked_add(size).ok_or(why)?;
    dst.try_reserve(end - dst.len()).map_err(|_| name::IMAGE_UPLOAD)?;
    let len = usize::try_from(range.len).map_err(|_| why)?;
    let mut src = Vec::new();
    src.try_reserve_exact(len).map_err(|_| name::IMAGE_UPLOAD)?;
    src.resize(len, 0);
    arena.read(range, &mut src)?;
    dst.resize(end, 0);
    let x0 = r.rect.offset.x as u32;
    let y0 = r.rect.offset.y as u32;
    for sample in 0..samples {
        for y in 0..height {
            for x in 0..width {
                let off = if let Some(ms) = &layout.msaa { ms.offset(r.layer, x0 + x, y0 + y, sample) }
                    else { layout.offset(r.level as usize, r.layer, x0 + x, y0 + y) };
                let offset = plane_base.checked_add(off).and_then(|a| a.checked_sub(range.base)).ok_or(why)?;
                let offset = usize::try_from(offset).map_err(|_| why)?;
                let texel = src.get(offset..offset.checked_add(elem).ok_or(why)?).ok_or(why)?;
                let out = at + sample as usize * stride as usize + (y as usize * width as usize + x as usize) * elem;
                dst[out..out + elem].copy_from_slice(texel);
            }
        }
    }
    Ok(depth_restore::Samples { plane: r.plane, layer: r.layer, rect: r.rect, offset: at as u64, stride })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::native_frame::issue::seam::fakes::OneRun;

    #[test]
    fn depthslice7_remap_contents() {
        // Distinct rows in AMD's 16-pipe HTILE table at slice 1.
        assert_eq!(htile_offset(1032, 4, 1, 0, 0), Some(2048));
        assert_eq!(htile_offset(1032, 8, 1, 0, 0), Some(1024));
        assert_eq!(htile_offset(1032, 4, 1, 1024, 0), Some(32768 + 2048));
        assert_eq!(htile_offset(1032, 4, 1, 0, 512), Some(65536 + 2048));
        let src = DirectBacking { physical: 0x20000, len: 65536, lifetime: 11, exposure: 3 };
        assert!(same_allocation(src, DirectBacking { exposure: 4, ..src }));
        assert!(!same_allocation(src, DirectBacking { exposure: 5, ..src }));
        assert!(!same_allocation(src, DirectBacking { lifetime: 12, exposure: 4, ..src }));
        assert!(!same_allocation(src, DirectBacking { physical: 0x40000, exposure: 4, ..src }));
        let mut raw = OneRun { base: 0x20000, bytes: vec![0; BLOCK_BYTES as usize], save_holes: Vec::new() };
        let range = GuestRange { base: raw.base, len: BLOCK_BYTES };
        let rect = vk::Rect2D { offset: vk::Offset2D { x: 8, y: 0 }, extent: vk::Extent2D { width: 3, height: 7 } };
        let at = htile_offset(64, 2, 0, 8, 0).unwrap();
        raw.bytes[at..at+4].copy_from_slice(&0x0000_030fu32.to_le_bytes());
        for plane in [DsPlane::Depth, DsPlane::Stencil] {
            assert_eq!(prove_expanded(&raw, plane, true, range, 64, 2, 0, rect), Ok(()));
        }
        raw.bytes[at + 1] = 0;
        assert_eq!(prove_expanded(&raw, DsPlane::Depth, true, range, 64, 2, 0, rect), Ok(()));
        assert_eq!(prove_expanded(&raw, DsPlane::Stencil, true, range, 64, 2, 0, rect), Err(name::IMAGE_GUEST_BYTES_COMPRESSED));
        raw.bytes[at] = 0;
        assert_eq!(prove_expanded(&raw, DsPlane::Depth, true, range, 64, 2, 0, rect), Err(name::IMAGE_GUEST_BYTES_COMPRESSED));
    }
}

const BLOCK_WIDTH: u32 = 1024;
const BLOCK_HEIGHT: u32 = 512;
const BLOCK_BYTES: u64 = 32768;
const TILE_WIDTH: u32 = 8;

// AMD AddrLib gfx10SwizzlePattern.h, GFX10_HTILE_PATIDX and
// GFX10_HTILE_SW_PATTERN rows 4 and 5 (16 pipes, non-RB+, pipe-aligned).
// Only nibble-address bits 3..=15 are nonzero. Each tuple masks x, y, slice.
// Copyright (c) 2007-2024 Advanced Micro Devices, Inc. SPDX-License-Identifier: MIT
const HTILE_1_2_4: [(u32, u32, u32); 13] = [
    (8, 0, 0), (0, 16, 0), (64, 0, 0), (0, 64, 0), (128, 0, 0), (0, 128, 0),
    (8, 8, 8), (16, 16, 4), (64, 32, 2), (32, 64, 1), (256, 0, 0), (0, 256, 0), (512, 0, 0),
];
const HTILE_8: [(u32, u32, u32); 13] = [
    (8, 0, 0), (0, 16, 0), (64, 0, 0), (0, 64, 0), (128, 0, 0), (0, 128, 0),
    (8, 8, 4), (16, 16, 2), (64, 32, 1), (32, 64, 0), (256, 0, 0), (0, 256, 0), (512, 0, 0),
];

/// Return the metadata word offset relative to the start of this array slice.
fn htile_offset(width: u32, samples: u32, layer: u32, x: u32, y: u32) -> Option<usize> {
    let table = match samples {
        1 | 2 | 4 => &HTILE_1_2_4,
        8 => &HTILE_8,
        _ => return None,
    };
    // Gfx10Lib::HwlComputeHtileAddrFromCoord computes a nibble offset from
    // the input coordinates and applies the pipe XOR to the byte address.
    // The allocation and base proof established zero address XOR.
    let byte = table.iter().enumerate().fold(0, |offset, (bit, (xm, ym, zm))| {
        let parity = ((x & xm).count_ones() ^ (y & ym).count_ones() ^ (layer & zm).count_ones()) & 1;
        offset | u64::from(parity) << (bit + 2)
    });
    let block = u64::from(y / BLOCK_HEIGHT) * u64::from(width.div_ceil(BLOCK_WIDTH)) + u64::from(x / BLOCK_WIDTH);
    usize::try_from(block.checked_mul(BLOCK_BYTES)?.checked_add(byte)?).ok()
}

fn expanded(word: u32, plane: DsPlane, tiled_stencil: bool) -> bool {
    // AMD PAL Gfx9Htile::GetInitialValue: ZMask=0xf means "No Z
    // compression", SMem=0x3 "No stencil compression" in the Z/S layout.
    match plane {
        DsPlane::Depth => word & 0xf == 0xf,
        DsPlane::Stencil => tiled_stencil && (word >> 8) & 3 == 3,
    }
}

pub(in crate::gpu::native_frame::images) fn prove_expanded(
    arena: &dyn Arena, plane: DsPlane, tiled_stencil: bool, range: GuestRange,
    width: u32, samples: u32, layer: u32, rect: vk::Rect2D,
) -> Result<(), &'static str> {
    let extent = metaclear::name::EXTENT_UNPROVEN;
    if arena.gpu_written(range) || arena.gpu_image_dirty(range) || arena.save_hole(range).is_some() || arena.non_resident(range) {
        return Err(name::IMAGE_GUEST_BYTES_COMPRESSED);
    }
    let x = u32::try_from(rect.offset.x).map_err(|_| extent)?;
    let y = u32::try_from(rect.offset.y).map_err(|_| extent)?;
    let r = x.checked_add(rect.extent.width).ok_or(extent)?;
    let b = y.checked_add(rect.extent.height).ok_or(extent)?;
    if x == r || y == b || r > width {
        return Err(extent);
    }
    let len = usize::try_from(range.len).map_err(|_| extent)?;
    let mut metadata = Vec::new();
    metadata.try_reserve_exact(len).map_err(|_| name::IMAGE_UPLOAD)?;
    metadata.resize(len, 0);
    arena.read(range, &mut metadata)?;
    for y in ((y / TILE_WIDTH * TILE_WIDTH)..b).step_by(TILE_WIDTH as usize) {
        for x in ((x / TILE_WIDTH * TILE_WIDTH)..r).step_by(TILE_WIDTH as usize) {
            let index = htile_offset(width, samples, layer, x, y).ok_or(extent)?;
            let word = metadata.get(index..index.checked_add(4).ok_or(extent)?).ok_or(extent)?;
            if !expanded(u32::from_le_bytes(word.try_into().unwrap()), plane, tiled_stencil) {
                return Err(name::IMAGE_GUEST_BYTES_COMPRESSED);
            }
        }
    }
    Ok(())
}
