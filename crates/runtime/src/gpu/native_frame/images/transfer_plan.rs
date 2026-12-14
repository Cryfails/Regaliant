//! Native resource transfers. History decides which producer won, residency
//! proves backing, and the recorder alone creates output receipts.

use super::super::{ImageDiagnostics, NativeImages, depth_layout, format_table};
use depth_layout::{DsPlane, depth_restore, plane_msaa::PlaneMsaaOffer, select_depth_route};
use crate::gpu::native_frame::{
    compute::GuestRange,
    issue::seam::{Arena, BufRef, Io, Surface, Use},
    resource::{
        Access, AliasInvalidation, Backing, BindingProof, Blocker, ByteForm, ClearValue, Content,
        ContentState, ConversionJob, ConversionUpload, ConversionView, Coverage, Dependency, Evidence,
        Operation, Producer, RecordedWrite, Region, Resource, ResourceHistory, ResourceVersion, Storage,
        Store, TransferPiece, TransferPlanner, VersionId, ViewDecision, WriteDeclaration, checked_end,
    },
};
use ash::vk;

type History<'a> = dyn Fn(&mut dyn FnMut(&mut dyn ResourceHistory) -> Result<(), &'static str>) -> Result<(), &'static str>
    + 'a;
type Aliases<'a> = dyn Fn(&mut dyn FnMut(&dyn AliasInvalidation) -> Result<(), &'static str>) -> Result<(), &'static str>
    + 'a;

struct Planner<'a> {
    history: &'a History<'a>,
    aliases: &'a Aliases<'a>,
    contents: &'a dyn ContentState,
    upload: Option<&'a mut dyn ConversionUpload>,
    /// G487 carry (live, `stand.carry`, `stand.on` unset): a missing proof of a buffer reader's metadata or guest layout is a count, not a
    /// refusal (`work_with`). False for every planner a caller builds with `transfer_planner`: strict and replay answers are unchanged.
    carry: bool,
}

/// G487 carry: the transfers planned since boot that were answered from the memory as it is, or with keys uncompressed (`note_carried`). For the
/// status row (the owner of `live.rs` reads it through `images`).
pub(super) static CARRIED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// G487 carry: one count and, for the first 16, one plain line for a transfer answered under carry (`case` names the rule). Cost: one atomic add.
fn note_carried(case: &'static str, bytes: GuestRange) {
    let n = CARRIED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if n < 16 {
        crate::info!("NFRAME LIVE transfer_carried case={case} at={:#x}+{:#x}", bytes.base, bytes.len);
    }
}

/// One plain line when a transfer plan is refused `image_guest_bytes_compressed` (the line of `NativeImages::note_guest_compressed`; the
/// planner holds no store, so the reader is the access it was asked for). Once per case and address, 48 lines in all. No behaviour change.
fn note_compressed(case: &'static str, bytes: GuestRange, access: Option<Access>) {
    static SEEN: parking_lot::Mutex<Vec<(&'static str, u64)>> = parking_lot::Mutex::new(Vec::new());
    {
        let mut seen = SEEN.lock();
        if seen.len() >= 48 || seen.contains(&(case, bytes.base)) { return; }
        seen.push((case, bytes.base));
    }
    crate::info!("NFRAME LIVE guest_bytes_compressed case={case} at={:#x} read={:#x}+{:#x} reader={access:?}", bytes.base, bytes.base, bytes.len);
}

impl<D: ImageDiagnostics> NativeImages<D> {
    pub(crate) fn transfer_planner<'a>(
        history: &'a History<'a>,
        aliases: &'a Aliases<'a>,
        contents: &'a dyn ContentState,
        upload: Option<&'a mut dyn ConversionUpload>,
    ) -> impl TransferPlanner + 'a {
        Self::transfer_planner_carrying(history, aliases, contents, upload, false)
    }

    /// [`Self::transfer_planner`] with the G487 carry rules (`carry`: `stand.carry` and not `stand.on`, the live store). Under carry a buffer
    /// reader's piece is never refused for its metadata or its guest layout: the metadata of bytes the engine's image gives plain answers keys
    /// uncompressed (every byte 0xFF: Mesa `DCC_UNCOMPRESSED`; an HTILE word of all ones has zmask 0xF and smem 3, `metastate::htile_uncompressed`), and
    /// an image whose guest layout cannot be named gives the memory as the game holds it, counted (`CARRIED`). An image destination keeps its
    /// refusals (its contents are taken from memory by `standin::carry_upload`).
    pub(crate) fn transfer_planner_carrying<'a>(
        history: &'a History<'a>,
        aliases: &'a Aliases<'a>,
        contents: &'a dyn ContentState,
        upload: Option<&'a mut dyn ConversionUpload>,
        carry: bool,
    ) -> impl TransferPlanner + 'a {
        Planner {
            history,
            aliases,
            contents,
            upload,
            carry,
        }
    }

    /// Run after the destination is registered and any queue dependencies are
    /// ready. The caller publishes the returned receipts outside the store lock.
    pub(in crate::gpu::native_frame) fn record_initial_image_transfer(
        planner: &mut dyn TransferPlanner, io: &mut Io<'_>, op: Operation, target: Region,
        out: &mut Vec<RecordedWrite>,
    ) -> Result<(), &'static str> {
        if !matches!(target.resource, Resource::Image { .. }) {
            return Err("resource_image_binding_required");
        }
        let mut pieces = Vec::new();
        planner.plan(io.arena, target, Access::Gpu { op, usage: Use::TransferSrc }, &mut pieces)?;
        planner.record(io, op, &pieces, out)
    }

    /// The refill already proved one ordered GPU fill and complete backing
    /// for this cell. Both sides describe exactly this placement.
    pub(in crate::gpu::native_frame::images) fn record_initial_fill_transfer(
        &mut self, io: &mut Io<'_>, op: Operation, target: Region, backing: Backing,
        out: &mut Vec<RecordedWrite>,
    ) -> Result<(), &'static str> {
        struct NoMetadata;
        impl ContentState for NoMetadata {
            fn content(&self, _: Region, _: Operation, _: &[VersionId]) -> Result<Content, &'static str> {
                Err("resource_view_metadata_unproven")
            }

            fn metadata(&self, _: GuestRange, _: Access) -> Result<VersionId, &'static str> {
                Err("resource_view_metadata_unproven")
            }
        }
        let history = std::cell::RefCell::new(&mut self.contents.ledger.history);
        let with_history = |visit: &mut dyn FnMut(&mut dyn ResourceHistory) -> Result<(), &'static str>| {
            visit(&mut **history.borrow_mut())
        };
        let runs = |_: &dyn Arena, reach: Region| {
            if reach.bytes != target.bytes || !matches!(reach.resource, Resource::Buffer(_) | Resource::Image { .. }) {
                return Err("resource_transfer_bounds");
            }
            Ok(vec![backing])
        };
        let versions = |run, visit: &mut dyn FnMut(&ResourceVersion) -> Result<(), &'static str>| {
            history.borrow().visit_backed(run, visit)
        };
        let with_aliases = |visit: &mut dyn FnMut(&dyn AliasInvalidation) -> Result<(), &'static str>| {
            visit(&Self::alias_plan(&runs, &versions))
        };
        let mut planner = Self::transfer_planner(&with_history, &with_aliases, &NoMetadata, None);
        Self::record_initial_image_transfer(&mut planner, io, op, target, out)
    }
}

#[derive(Clone, Copy)]
enum Work {
    Direct,
    HostUpload(ConversionJob),
    Buffer(BufRef, BufRef),
    ColorClear(Surface, vk::ImageSubresourceRange, [u32; 4]),
    PlaneClear(Surface, vk::ImageSubresourceRange, DsPlane, u32),
    Image(Surface, Surface, vk::ImageCopy),
    Upload(BufRef, Surface, vk::BufferImageCopy),
    Export(Surface, BufRef, vk::BufferImageCopy),
    /// G487 carry: the range's every byte becomes 0xFF (`vkCmdFillBuffer`): the metadata of blocks served plain, keys uncompressed.
    Keys(BufRef),
}

fn same_image_span(from: Resource, to: Resource) -> bool {
    match (from, to) {
        (
            Resource::Image {
                id: a,
                surface: src,
                span: s,
            },
            Resource::Image {
                id: b,
                surface: dst,
                span: d,
            },
        ) => {
            a == b
                && src.image == dst.image
                && src.aspect == dst.aspect
                && src.format == dst.format
                && s.covers(&d)
        }
        _ => false,
    }
}

fn same_image_region(from: Region, to: Region) -> bool {
    same_image_span(from.resource, to.resource)
        && from.bytes == to.bytes
        && from.rect == to.rect
        && from.z == to.z
        && from.samples == to.samples
}

fn overlaps(a: Region, a_backing: Backing, b: Region, b_backing: Backing) -> Result<bool, &'static str> {
    if let (
        Resource::Image {
            surface: src,
            span: s,
            ..
        },
        Resource::Image {
            surface: dst,
            span: d,
            ..
        },
    ) = (a.resource, b.resource)
        && src.image == dst.image
        && src.aspect == dst.aspect
    {
        let layer_end =
            |span: crate::gpu::native_frame::issue::seam::Span| u64::from(span.first) + u64::from(span.count);
        if s.hi < d.lo
            || d.hi < s.lo
            || layer_end(s) <= u64::from(d.first)
            || layer_end(d) <= u64::from(s.first)
        {
            return Ok(false);
        }
        if let (Some(a), Some(b)) = (a.rect, b.rect)
            && (a.2 <= b.0 || b.2 <= a.0 || a.3 <= b.1 || b.3 <= a.1)
        {
            return Ok(false);
        }
    }
    a_backing.overlaps(b_backing)
}

struct Prepared {
    piece: TransferPiece,
    work: Work,
    source_backing: Backing,
    target_backing: Backing,
    content: Content,
}

fn byte_buffer(region: Region, bytes: GuestRange) -> Result<BufRef, &'static str> {
    let (Resource::Buffer(binding) | Resource::Metadata(binding)) = region.resource else {
        return Err("image_guest_layout_unknown");
    };
    let offset = bytes
        .base
        .checked_sub(region.bytes.base)
        .ok_or("resource_transfer_bounds")?;
    if binding.buffer == vk::Buffer::null()
        || checked_end(bytes)? > checked_end(region.bytes)?
        || offset.checked_add(bytes.len).is_none_or(|end| end > binding.len)
        || binding.offset.checked_add(binding.len).is_none()
        || region.rect.is_some()
        || region.z.is_some()
        || region.samples.is_some()
    {
        return Err("resource_transfer_bounds");
    }
    Ok(BufRef {
        buffer: binding.buffer,
        offset: binding.offset + offset,
        len: bytes.len,
    })
}

/// The addresses can differ for a physical alias. Keep the receipt's own
/// coordinates and only translate when both runs prove that relation.
fn source_bytes(
    source: &ResourceVersion,
    to: GuestRange,
    target: Backing,
) -> Result<GuestRange, &'static str> {
    let old = source.backing.clip(source.region.bytes)?;
    let start = match (old.storage, target.storage) {
        (Storage::Direct(a), Storage::Direct(b))
            if old.allocation == target.allocation && a.backing.lifetime == b.backing.lifetime =>
        {
            let delta = b
                .backing
                .physical
                .checked_sub(a.backing.physical)
                .ok_or("resource_transfer_bounds")?;
            a.guest.checked_add(delta).ok_or("resource_transfer_bounds")?
        }
        _ => to.base,
    };
    let bytes = GuestRange {
        base: start,
        len: to.len,
    };
    old.clip(bytes)?;
    Ok(bytes)
}

struct Cell {
    surface: Surface,
    layers: vk::ImageSubresourceLayers,
    offset: vk::Offset3D,
    extent: vk::Extent3D,
    whole: bool,
    mip_offset: u64,
    row: u32,
    rows: u32,
    element: u64,
    stride: u64,
    linear: bool,
    mode: u32,
    has_metadata: bool,
}

impl Cell {
    fn image_copy(&self, other: &Self) -> Result<vk::ImageCopy, &'static str> {
        // The registered cell layouts must describe the same texel placement.
        // Compatibility of command formats alone cannot prove that mapping.
        if self.element != other.element
            || self.surface.aspect != other.surface.aspect
            || self.surface.aspect != vk::ImageAspectFlags::COLOR
            || self.extent != other.extent
            || (self.mode, self.row, self.rows, self.stride, self.mip_offset)
                != (other.mode, other.row, other.rows, other.stride, other.mip_offset)
            || (!self.linear
                && (self.layers.base_array_layer != other.layers.base_array_layer
                    || self.layers.mip_level != other.layers.mip_level
                    || self.offset != other.offset))
        {
            return Err("resource_new_lifetime_required");
        }
        Ok(vk::ImageCopy {
            src_subresource: self.layers,
            src_offset: self.offset,
            dst_subresource: other.layers,
            dst_offset: other.offset,
            extent: self.extent,
        })
    }

    fn linear_copy(&self, buffer: BufRef) -> Result<vk::BufferImageCopy, &'static str> {
        // An upload into a surface that carries metadata stays refused: the
        // bytes a game wrote there are the compressor's, not texels.
        if self.has_metadata {
            return Err("image_guest_layout_unknown");
        }
        self.linear_rows(buffer)
    }

    /// The engine's image handed to a buffer reader (G391, best evidence: PAL
    /// and Mesa decompress a DCC surface before any raw access to its memory,
    /// and the engine keeps no compression, so its image holds the plain
    /// texels a raw reader means to see). The caller has proved that the read
    /// holds colour bytes only (`colour_clear_of_metadata`).
    fn linear_export(&self, buffer: BufRef) -> Result<vk::BufferImageCopy, &'static str> {
        self.linear_rows(buffer)
    }

    fn linear_rows(&self, buffer: BufRef) -> Result<vk::BufferImageCopy, &'static str> {
        // No raw tiled interpretation. Export would also have to provide the
        // padding bytes if it promised more than these actual texels.
        if !self.linear
            || !self.whole
            || self.surface.aspect != vk::ImageAspectFlags::COLOR
            || self.row != self.extent.width
            || self.rows != self.extent.height
            || buffer.offset % self.element.max(4) != 0
        {
            return Err("image_guest_layout_unknown");
        }
        Ok(vk::BufferImageCopy {
            buffer_offset: buffer.offset,
            image_subresource: self.layers,
            image_extent: self.extent,
            ..Default::default()
        })
    }

    fn clear_range(&self) -> vk::ImageSubresourceRange {
        vk::ImageSubresourceRange {
            aspect_mask: self.layers.aspect_mask,
            base_mip_level: self.layers.mip_level,
            level_count: 1,
            base_array_layer: self.layers.base_array_layer,
            layer_count: 1,
        }
    }
}

impl Planner<'_> {
    fn depth_work(
        history: &dyn ResourceHistory, source: &ResourceVersion, from: Region, to: Region, access: Access,
    ) -> Result<(Work, Content), &'static str> {
        use crate::gpu::native_frame::resource::DepthRoute;
        let bad = "target_depth_storage_changed";
        let Resource::Image { id: source_id, surface: src, span: source_span } = from.resource else { return Err(bad) };
        let Resource::Image { id: target_id, surface: dst, span } = to.resource else { return Err(bad) };
        let source_layout = history.layout(source_id, src.aspect)?;
        let target_layout = history.layout(target_id, dst.aspect)?;
        let route = select_depth_route(from, source.content, source.origin.is_some(), source_layout, target_layout, to,
            access, false, true, PlaneMsaaOffer::NONE)?;
        if route == DepthRoute::Sample {
            return Ok((Work::Direct, source.content));
        }
        if span.count != 1 || target_layout.samples != 1 || from.rect.is_some() || to.rect.is_some()
            || source_layout.native_layer_bytes(source_span.lo, source_span.first) != Some(from.bytes)
            || target_layout.native_layer_bytes(span.lo, span.first) != Some(to.bytes)
        {
            return Err(bad);
        }
        let plane = DsPlane::of_aspect(dst.aspect).ok_or(bad)?;
        if route == DepthRoute::Render {
            let value = depth_restore::import_clear(dst.format, plane, src.format, source.content).ok_or(bad)?;
            let range = vk::ImageSubresourceRange::default().aspect_mask(dst.aspect)
                .base_mip_level(span.lo).level_count(1).base_array_layer(span.first).layer_count(1);
            return Ok((Work::PlaneClear(dst, range, plane, value), depth_restore::plane_clear_content(plane, value)?));
        }
        if src.aspect != dst.aspect || src.format != dst.format {
            return Err(bad);
        }
        let mip = &target_layout.layout.mips[span.lo as usize];
        let layers = |span: super::super::Span| vk::ImageSubresourceLayers::default().aspect_mask(dst.aspect)
            .mip_level(span.lo).base_array_layer(span.first).layer_count(1);
        let copy = vk::ImageCopy::default().src_subresource(layers(source_span)).dst_subresource(layers(span))
            .extent(vk::Extent3D { width: mip.texel_w, height: mip.texel_h, depth: 1 });
        Ok((Work::Image(src, dst, copy), Content::Native))
    }

    fn cell(history: &dyn ResourceHistory, region: Region) -> Result<Cell, &'static str> {
        let Resource::Image { id, surface, span } = region.resource else {
            return Err("image_guest_layout_unknown");
        };
        let layout = history.layout(id, surface.aspect)?;
        let translated = &layout.layout;
        let mip = translated
            .mips
            .get(span.lo as usize)
            .ok_or("image_guest_layout_unknown")?;
        let block = format_table::color(layout.format)
            .ok_or("image_guest_layout_unknown")?
            .block;
        let element = 1u64
            .checked_shl(translated.elem_log2)
            .ok_or("image_guest_layout_unknown")?;
        if span.lo != span.hi
            || span.count != 1
            || span.first >= layout.layers
            || layout.samples != 1
            || layout.extent.depth != 1
            || translated.thick.is_some()
            || translated.repack
            || mip.tail.is_some()
            || mip.texel_w != mip.width
            || mip.texel_h != mip.height
            || block.width != 1
            || block.height != 1
            || u64::from(block.bytes) != element
            || layout.format != surface.format
            || layout.aspect != surface.aspect
            || region.z.is_some()
            || region.samples.is_some()
        {
            return Err("image_guest_layout_unknown");
        }
        let start = u64::from(span.first)
            .checked_mul(layout.stride)
            .and_then(|layer| layout.plane.base.checked_add(layer))
            .and_then(|layer| layer.checked_add(mip.offset))
            .ok_or("resource_transfer_bounds")?;
        let len = u64::from(mip.pitch)
            .checked_mul(u64::from(mip.padded_height))
            .and_then(|texels| texels.checked_mul(element))
            .ok_or("resource_transfer_bounds")?;
        if region.bytes != (GuestRange { base: start, len })
            || checked_end(region.bytes)? > checked_end(layout.plane)?
        {
            return Err("image_guest_layout_unknown");
        }
        let (left, top, right, bottom) = region.rect.unwrap_or((0, 0, mip.width, mip.height));
        if left >= right || top >= bottom || right > mip.width || bottom > mip.height {
            return Err("resource_transfer_bounds");
        }
        let offset = vk::Offset3D {
            x: i32::try_from(left).map_err(|_| "resource_transfer_bounds")?,
            y: i32::try_from(top).map_err(|_| "resource_transfer_bounds")?,
            z: 0,
        };
        Ok(Cell {
            surface,
            layers: vk::ImageSubresourceLayers {
                aspect_mask: surface.aspect,
                mip_level: span.lo,
                base_array_layer: span.first,
                layer_count: 1,
            },
            offset,
            extent: vk::Extent3D {
                width: right - left,
                height: bottom - top,
                depth: 1,
            },
            whole: (left, top, right, bottom) == (0, 0, mip.width, mip.height),
            mip_offset: mip.offset,
            row: mip.pitch,
            rows: mip.padded_height,
            element,
            stride: layout.stride,
            linear: translated.linear,
            mode: translated.sw,
            has_metadata: !layout.metadata.is_empty(),
        })
    }

    /// A read of a compressed surface's memory is served from the engine's
    /// image only where it holds colour bytes. The DCC and HTILE words are the
    /// console compressor's own encoding: nothing a native engine holds can
    /// supply them, so a read that meets them keeps the named refusal.
    fn colour_clear_of_metadata(history: &dyn ResourceHistory, from: Region) -> Result<(), &'static str> {
        let Resource::Image { id, surface, .. } = from.resource else {
            return Err("image_guest_layout_unknown");
        };
        let end = checked_end(from.bytes)?;
        for meta in history.layout(id, surface.aspect)?.metadata.iter() {
            if from.bytes.base < checked_end(*meta)? && meta.base < end {
                note_compressed("transfer_colour_meets_metadata", from.bytes, None);
                return Err("image_guest_bytes_compressed");
            }
        }
        Ok(())
    }

    #[cfg(test)]
    fn work(
        history: &dyn ResourceHistory,
        source: &ResourceVersion,
        from: Region,
        to: Region,
        destination: Region,
        source_backing: Backing,
        target_backing: Backing,
        access: Access,
    ) -> Result<(Work, Content), &'static str> {
        Self::work_with(history, source, from, to, destination, source_backing, target_backing, access, false)
    }

    /// The work that makes `to` hold what `from` holds. `carry`: see [`NativeImages::transfer_planner_carrying`]; with it false every answer
    /// and refusal is the strict one.
    #[allow(clippy::too_many_arguments)]
    fn work_with(
        history: &dyn ResourceHistory,
        source: &ResourceVersion,
        from: Region,
        to: Region,
        destination: Region,
        source_backing: Backing,
        target_backing: Backing,
        access: Access,
        carry: bool,
    ) -> Result<(Work, Content), &'static str> {
        let from_image = matches!(from.resource, Resource::Image { .. });
        let to_image = matches!(to.resource, Resource::Image { .. });
        if let Resource::Image { surface, .. } = to.resource
            && surface.aspect.intersects(vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL)
        {
            return Self::depth_work(history, source, from, to, access);
        }
        if from_image && to_image && same_image_region(from, to) {
            return Ok((Work::Direct, source.content));
        }
        let byte_content = matches!(
            source.content,
            Content::Plain | Content::Clear(ClearValue::Fill(_))
        );
        if matches!(to.resource, Resource::Metadata(_))
            && (!matches!(from.resource, Resource::Metadata(_)) || !byte_content)
        {
            if !carry {
                note_compressed("transfer_into_metadata", to.bytes, Some(access));
                return Err("image_guest_bytes_compressed");
            }
            // G487 carry: the bytes the game copied into its metadata (a buffer holding plain bytes) are copied below, as any buffer bytes are. The
            // newest producer of these metadata bytes being anything else (an engine image, a host upload, contents that are no bytes) means the
            // data it made is served plain (an image's texels, never compressed blocks: the engine keeps no compression), and the metadata of
            // plain blocks says so: every key uncompressed. No encoding is made and no GPU output is read by the CPU. A range that is not whole
            // dwords has no `vkCmdFillBuffer` form (the metadata of DCC and HTILE is dword aligned, so this is a malformed region only).
            if !(matches!(from.resource, Resource::Buffer(_)) && byte_content) {
                let dst = byte_buffer(destination, to.bytes)?;
                if dst.offset % 4 != 0 || dst.len % 4 != 0 || dst.len == 0 {
                    return Err("resource_transfer_bounds");
                }
                note_carried("transfer_keys_uncompressed", to.bytes);
                return Ok((Work::Keys(dst), Content::Plain));
            }
        }
        if to_image && matches!(from.resource, Resource::Metadata(_)) && !carry {
            note_compressed("transfer_metadata_into_image", from.bytes, Some(access));
            return Err("image_guest_bytes_compressed");
        }
        if matches!(from.resource, Resource::Host) && to_image {
            let dst = Self::cell(history, to)?;
            if !dst.linear || !dst.whole || dst.has_metadata {
                return Err("image_guest_layout_unknown");
            }
            let source = ResourceVersion {
                region: from,
                backing: source_backing,
                ..source.clone()
            };
            let view = ConversionView {
                format: dst.surface.format,
                aspect: dst.surface.aspect,
                form: ByteForm::PlainLinear,
            };
            let job = ConversionJob::plan(&source, view, view, to)?;
            return Ok((Work::HostUpload(job), Content::Native));
        }
        match (from_image, to_image) {
            (false, false) if byte_content => {
                let src = byte_buffer(source.region, from.bytes)?;
                let dst = byte_buffer(destination, to.bytes)?;
                if src == dst {
                    return Ok((Work::Direct, Content::Plain));
                }
                if source_backing.overlaps(target_backing)?
                    || (src.buffer == dst.buffer
                        && src.offset < dst.offset + dst.len
                        && dst.offset < src.offset + src.len)
                {
                    return Err("resource_transfer_overlap");
                }
                Ok((Work::Buffer(src, dst), Content::Plain))
            }
            (false, true) if byte_content => {
                let dst = Self::cell(history, to)?;
                if let Content::Clear(ClearValue::Fill(word)) = source.content
                    && dst.whole
                    && from.bytes.base % 4 == 0
                {
                    let words = match (dst.surface.format, word) {
                        (vk::Format::R32_UINT, _) => Some([word, 0, 0, 0]),
                        (vk::Format::R16G16B16A16_SFLOAT, 0) if !dst.has_metadata => Some([0; 4]),
                        _ => None,
                    };
                    if let Some(words) = words {
                        return Ok((
                            Work::ColorClear(dst.surface, dst.clear_range(), words),
                            Content::Clear(ClearValue::Color { format: dst.surface.format, words }),
                        ));
                    }
                }
                let src = byte_buffer(source.region, from.bytes)?;
                Ok((
                    Work::Upload(src, dst.surface, dst.linear_copy(src)?),
                    Content::Native,
                ))
            }
            (true, false) => {
                let exported: Result<(Work, Content), &'static str> = (|| {
                    let src = Self::cell(history, from)?;
                    let dst = byte_buffer(destination, to.bytes)?;
                    if src.has_metadata {
                        match Self::colour_clear_of_metadata(history, from) {
                            // G487 carry: the texels go out whole. A metadata range inside the colour bytes of its own image has no AMD layout
                            // (DCC and HTILE have their own base registers), so the overlap is a malformed region, counted.
                            Err("image_guest_bytes_compressed") if carry => {
                                note_carried("transfer_colour_meets_metadata", from.bytes)
                            }
                            other => other?,
                        }
                    }
                    Ok((
                        Work::Export(src.surface, dst, src.linear_export(dst)?),
                        Content::Plain,
                    ))
                })();
                match exported {
                    // G487 carry: the engine cannot lay this image out in guest bytes here (tiled, several levels or layers, a block format, a
                    // volume, repacked texels). The reader gets the memory as the game holds it, counted. (The tiled guest bytes of an image
                    // newer than memory are `guestsync::sync_to_arena`'s, by the tile kernel.)
                    Err("image_guest_layout_unknown") if carry => {
                        note_carried("transfer_layout_as_is", from.bytes);
                        Ok((Work::Direct, Content::Plain))
                    }
                    other => other,
                }
            }
            (true, true) => {
                let src = Self::cell(history, from)?;
                let dst = Self::cell(history, to)?;
                if src.surface.image == dst.surface.image {
                    return Err("resource_transfer_overlap");
                }
                Ok((
                    Work::Image(src.surface, dst.surface, src.image_copy(&dst)?),
                    Content::Native,
                ))
            }
            // G487 carry: a buffer that no byte form describes (its newest producer is not bytes) is the memory as the game holds it, counted.
            _ if carry && !to_image => {
                note_carried("transfer_layout_as_is", to.bytes);
                Ok((Work::Direct, Content::Plain))
            }
            _ => Err("image_guest_layout_unknown"),
        }
    }

    fn visit(
        &self,
        arena: &dyn Arena,
        request: Region,
        access: Access,
        visit: &mut dyn FnMut(Prepared) -> Result<(), &'static str>,
    ) -> Result<(), &'static str> {
        checked_end(request.bytes)?;
        // These callbacks acquire the store independently. Never nest them,
        // call queue order, or hand work to a recorder while the lock is held.
        let mut resident = Vec::new();
        (self.aliases)(&mut |aliases| {
            aliases.resident(arena, request, &mut |reach, backing| {
                resident.push((reach, backing));
                Ok(())
            })
        })?;
        let mut versions = Vec::new();
        (self.history)(&mut |history| {
            if let Resource::Image { id, surface, .. } = request.resource
                && history.identity(surface)? != id
            {
                return Err("resource_transfer_stale");
            }
            for (reach, target) in &resident {
                history.inspect(*reach, &[*target], access, &mut |to, evidence| {
                    let version = match evidence {
                        Evidence::Version(version) => version,
                        Evidence::Blocked(Blocker::Skipped { why, .. }) => return Err(*why),
                        Evidence::Missing(why) => return Err(why),
                        Evidence::Blocked(Blocker::Possible(possible)) => return Err(possible.why),
                    };
                    versions.push((to, target.clip(to.bytes)?, (*version).clone()));
                    Ok(())
                })?;
            }
            Ok(())
        })?;
        if versions.is_empty() {
            return Err("resource_missing_backing");
        }
        for (to, target, version) in versions {
            visit(self.prepare(arena, request, to, target, &version, access)?)?;
        }
        Ok(())
    }

    /// The metadata arm of `prepare`: the metadata `bytes` a piece reads must still be the version the planner saw. Strict: a moved receipt (or none) refuses
    /// `image_guest_bytes_compressed`. Carry (G487): the bytes are the memory's as the game holds them now, so a moved or missing receipt is counted and the
    /// piece goes on with the version history found. Cost: one receipt lookup.
    fn metadata_receipt(&self, bytes: GuestRange, access: Access, version: VersionId) -> Result<(), &'static str> {
        if self.carry {
            if self.contents.metadata(bytes, access) != Ok(version) {
                note_carried("transfer_metadata_version_changed", bytes);
            }
        } else if self.contents.metadata(bytes, access)? != version {
            note_compressed("transfer_metadata_version_changed", bytes, Some(access));
            return Err("image_guest_bytes_compressed");
        }
        Ok(())
    }

    fn prepare(
        &self,
        arena: &dyn Arena,
        request: Region,
        to: Region,
        target_backing: Backing,
        version: &ResourceVersion,
        access: Access,
    ) -> Result<Prepared, &'static str> {
        match version.content {
            Content::Unknown(why) => return Err(why),
            Content::Pending { .. } => return Err("resource_transfer_pending"),
            _ => (),
        }
        let bytes = source_bytes(version, to.bytes, target_backing)?;
        let mut from = Region {
            bytes,
            ..version.region
        };
        if from.resource == to.resource || same_image_span(from.resource, to.resource) {
            // Revalidate the smaller read even if its producer was recorded
            // through a different view of this incarnation.
            from = Region { bytes, ..to };
        } else if let (Resource::Image { .. }, Resource::Image { .. }, Some(rect)) =
            (from.resource, to.resource, to.rect)
            && from
                .rect
                .is_none_or(|r| r.0 <= rect.0 && r.1 <= rect.1 && rect.2 <= r.2 && rect.3 <= r.3)
        {
            from.rect = Some(rect);
        }
        if matches!(from.resource, Resource::Metadata(_)) {
            self.metadata_receipt(bytes, access, version.id)?;
        }
        if let Producer::Gpu { ref write, .. } = version.producer {
            let order = arena.queue_order()?;
            if order
                .dependency(write.declaration().op, access)
                .map_err(|stop| stop.0)?
                != Dependency::Ready
            {
                return Err("resource_transfer_dependency_pending");
            }
        }
        let mut source_backing = None;
        (self.aliases)(&mut |aliases| {
            aliases.resident(arena, from, &mut |clip, backing| {
                if clip != from || source_backing.is_some() {
                    return Err("resource_missing_backing");
                }
                source_backing = Some(backing.clip(from.bytes)?);
                Ok(())
            })
        })?;
        let source_backing = source_backing.ok_or("resource_missing_backing")?;
        let mut output = None;
        (self.history)(&mut |history| {
            let pinned = history.revalidate(version.id, from, source_backing, access)?;
            output = Some(Self::work_with(
                history,
                pinned,
                from,
                to,
                request,
                source_backing,
                target_backing,
                access,
                self.carry,
            )?);
            Ok(())
        })?;
        let (work, content) = output.ok_or("resource_history_unavailable")?;
        let decision = match work {
            Work::Direct => ViewDecision::Compatible,
            Work::HostUpload(_) => ViewDecision::Convert,
            _ => ViewDecision::NativeCopy,
        };
        // Buffer binding offsets in the returned clip denote that clip's start.
        let to = match to.resource {
            Resource::Buffer(_) => Region {
                resource: Resource::Buffer(byte_buffer(request, to.bytes)?),
                ..to
            },
            Resource::Metadata(_) => Region {
                resource: Resource::Metadata(byte_buffer(request, to.bytes)?),
                ..to
            },
            _ => to,
        };
        Ok(Prepared {
            piece: TransferPiece {
                source: version.id,
                from,
                to,
                decision,
            },
            work,
            content,
            source_backing,
            target_backing,
        })
    }
}

impl TransferPlanner for Planner<'_> {
    fn plan(
        &self,
        arena: &dyn Arena,
        request: Region,
        access: Access,
        out: &mut Vec<TransferPiece>,
    ) -> Result<(), &'static str> {
        let start = out.len();
        let result = self.visit(arena, request, access, &mut |prepared| {
            out.push(prepared.piece);
            Ok(())
        });
        if result.is_err() {
            out.truncate(start);
        }
        result
    }

    fn record(
        &mut self,
        io: &mut Io<'_>,
        op: Operation,
        pieces: &[TransferPiece],
        out: &mut Vec<RecordedWrite>,
    ) -> Result<(), &'static str> {
        let access = Access::Gpu {
            op,
            usage: Use::TransferSrc,
        };
        let mut work = Vec::new();
        let mut direct = Vec::new();
        for piece in pieces {
            let mut found = false;
            self.visit(io.arena, piece.to, access, &mut |current| {
                if found
                    || current.piece.source != piece.source
                    || current.piece.from != piece.from
                    || current.piece.to != piece.to
                    || current.piece.decision != piece.decision
                {
                    return Err("resource_transfer_stale");
                }
                found = true;
                if matches!(current.work, Work::Direct) {
                    direct.push(current);
                } else {
                    work.push(current);
                }
                Ok(())
            })?;
            if !found {
                return Err("resource_transfer_stale");
            }
        }
        // A transaction cannot clobber its own source or depend on the order in
        // which overlapping output pieces happen to be visited.
        for (index, piece) in work.iter().enumerate() {
            for input in &direct {
                if overlaps(
                    piece.piece.to,
                    piece.target_backing,
                    input.piece.from,
                    input.source_backing,
                )? {
                    return Err("resource_transfer_overlap");
                }
            }
            for other in &work[..index] {
                if overlaps(
                    piece.piece.to,
                    piece.target_backing,
                    other.piece.to,
                    other.target_backing,
                )? || overlaps(
                    piece.piece.to,
                    piece.target_backing,
                    other.piece.from,
                    other.source_backing,
                )? || overlaps(
                    other.piece.to,
                    other.target_backing,
                    piece.piece.from,
                    piece.source_backing,
                )? {
                    return Err("resource_transfer_overlap");
                }
            }
        }
        (self.history)(&mut |history| {
            for piece in pieces {
                history.retain(piece.source, op.batch)?;
            }
            Ok(())
        })?;
        if work.is_empty() {
            return Ok(());
        }
        if work.iter().any(|item| matches!(item.work, Work::HostUpload(_))) {
            // D owns the upload claim. Its shared contract does not reserve
            // output numbers alongside a separate native-copy transaction.
            let [
                Prepared {
                    work: Work::HostUpload(job),
                    ..
                },
            ] = work.as_slice()
            else {
                return Err("resource_mixed_upload_claims_unavailable");
            };
            let upload = self
                .upload
                .as_mut()
                .ok_or("resource_conversion_upload_unavailable")?;
            let start = out.len();
            let result = upload.upload(io, op, job, out).and_then(|()| {
                if out.len() > start {
                    Ok(())
                } else {
                    Err("resource_transfer_not_recorded")
                }
            });
            if result.is_err() {
                out.truncate(start);
            }
            return result;
        }
        // The caller forms `op` after closing its rendering scope. A utility
        // boundary here would change the recorder generation after planning.
        let cb = io.rec.cmd();
        if cb == vk::CommandBuffer::null() || io.rec.recording() != op.recording {
            return Err("resource_transfer_recording_changed");
        }
        let mut declarations = Vec::with_capacity(work.len());
        let claims = io.rec.write_claims()?;
        if claims.operation(op.at, op.ordinal)? != op {
            return Err("resource_transfer_recording_changed");
        }
        let admitted = (|| {
            for (index, item) in work.iter().enumerate() {
                let declaration = WriteDeclaration {
                    op,
                    output: u32::try_from(index).map_err(|_| "resource_transfer_count")?,
                    usage: Use::TransferDst,
                    reach: item.piece.to,
                    load: Coverage::None,
                    overwrite: Coverage::Whole,
                };
                declaration.validate()?;
                let claim = claims.declare(declaration, &BindingProof::Prepared(op))?;
                declarations.push(claim);
                claims.reserve(claim, cb, &[item.target_backing])?;
            }
            Ok(())
        })();
        if let Err(why) = admitted {
            for claim in declarations {
                claims.cancel(claim)?;
            }
            return Err(why);
        }
        let start = out.len();
        let mut issued = 0;
        let result = (|| {
            for (item, &claim) in work.iter().zip(&declarations) {
                item.work.issue(io, cb)?;
                let before = out.len();
                io.rec.write_claims()?.recorded(
                    claim,
                    cb,
                    &[Store {
                        region: item.piece.to,
                        overwrite: Coverage::Whole,
                        content: item.content,
                        origin: Some(item.piece.source),
                    }],
                    out,
                )?;
                issued += 1;
                if out.len() != before + 1 || out[before].claim() != claim {
                    return Err("resource_transfer_not_recorded");
                }
            }
            Ok(())
        })();
        if result.is_err() {
            out.truncate(start);
            let claims = io.rec.write_claims()?;
            for &claim in &declarations[issued..] {
                let _ = claims.cancel(claim);
            }
        }
        result
    }
}

impl Work {
    fn issue(self, io: &mut Io<'_>, cb: vk::CommandBuffer) -> Result<(), &'static str> {
        let rec = &mut *io.rec;
        let image_use =
            |rec: &mut dyn crate::gpu::native_frame::issue::seam::Recorder, image: Surface, usage| {
                rec.image_use(image.image, image.image_aspect, usage);
            };
        match self {
            Work::Direct => return Ok(()),
            Work::HostUpload(_) => return Err("resource_conversion_upload_unavailable"),
            Work::Buffer(src, dst) => {
                rec.buffer_use(src, Use::TransferSrc);
                rec.buffer_use(dst, Use::TransferDst);
            }
            Work::ColorClear(dst, ..) => image_use(rec, dst, Use::TransferDst),
            Work::PlaneClear(dst, ..) => {
                if !rec.graphics_queue() {
                    return Err("image_depth_clear_queue");
                }
                image_use(rec, dst, Use::TransferDst);
            }
            Work::Image(src, dst, _) => {
                if dst.aspect != vk::ImageAspectFlags::COLOR && !rec.graphics_queue() {
                    return Err("image_depth_copy_queue");
                }
                image_use(rec, src, Use::TransferSrc);
                image_use(rec, dst, Use::TransferDst);
            }
            Work::Upload(src, dst, _) => {
                rec.buffer_use(src, Use::TransferSrc);
                image_use(rec, dst, Use::TransferDst);
            }
            Work::Export(src, dst, _) => {
                image_use(rec, src, Use::TransferSrc);
                rec.buffer_use(dst, Use::TransferDst);
            }
            Work::Keys(dst) => rec.buffer_use(dst, Use::TransferDst),
        }
        if let Some(why) = rec.failed() {
            return Err(why);
        }
        if rec.cmd() != cb {
            return Err("resource_transfer_recording_changed");
        }
        const DST: vk::ImageLayout = vk::ImageLayout::TRANSFER_DST_OPTIMAL;
        const SRC: vk::ImageLayout = vk::ImageLayout::TRANSFER_SRC_OPTIMAL;
        unsafe {
            match self {
                Work::Direct | Work::HostUpload(_) => unreachable!(),
                Work::ColorClear(dst, range, words) => {
                    rec.clear_color_image(cb, dst.image, range, vk::ClearColorValue { uint32: words })
                }
                Work::PlaneClear(dst, range, plane, value) => {
                    depth_restore::record_import_clear(rec, cb, dst, range, plane, value)?;
                }
                Work::Buffer(src, dst) => crate::gpu::vk::ctx().device.cmd_copy_buffer(
                    cb,
                    src.buffer,
                    dst.buffer,
                    &[vk::BufferCopy {
                        src_offset: src.offset,
                        dst_offset: dst.offset,
                        size: src.len,
                    }],
                ),
                Work::Image(src, dst, copy) => {
                    crate::gpu::vk::ctx()
                        .device
                        .cmd_copy_image(cb, src.image, SRC, dst.image, DST, &[copy])
                }
                Work::Upload(src, dst, copy) => crate::gpu::vk::ctx().device.cmd_copy_buffer_to_image(
                    cb,
                    src.buffer,
                    dst.image,
                    DST,
                    &[copy],
                ),
                Work::Export(src, dst, copy) => crate::gpu::vk::ctx().device.cmd_copy_image_to_buffer(
                    cb,
                    src.image,
                    SRC,
                    dst.buffer,
                    &[copy],
                ),
                Work::Keys(dst) => {
                    crate::gpu::vk::ctx().device.cmd_fill_buffer(cb, dst.buffer, dst.offset, dst.len, u32::MAX)
                }
            }
        }
        rec.failed().map_or(Ok(()), Err)
    }
}

#[cfg(test)]
impl NativeImages<super::super::ImageCensusOnly> {
    pub(crate) fn package_c_check_capture_shapes() {
        use ash::vk::Handle as _;

        let cell = |format, element, extent: vk::Extent3D, mode| Cell {
            surface: Surface {
                base: 0x10_0000,
                image: vk::Image::from_raw(element),
                view: vk::ImageView::from_raw(element),
                format,
                extent,
                aspect: vk::ImageAspectFlags::COLOR,
                image_aspect: vk::ImageAspectFlags::COLOR,
            },
            layers: vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                layer_count: 1,
                ..Default::default()
            },
            offset: vk::Offset3D::default(),
            extent,
            whole: true,
            mip_offset: 0,
            row: extent.width,
            rows: extent.height,
            element,
            stride: u64::from(extent.width) * u64::from(extent.height) * element,
            linear: false,
            mode,
            has_metadata: false,
        };
        let extent = vk::Extent3D {
            width: 1280,
            height: 720,
            depth: 1,
        };
        let writer = cell(vk::Format::R16G16B16A16_SFLOAT, 8, extent, 27);
        let reader = cell(
            vk::Format::R32_UINT,
            4,
            vk::Extent3D {
                width: 27,
                height: 15,
                depth: 1,
            },
            9,
        );
        assert_eq!(
            writer.image_copy(&reader).unwrap_err(),
            "resource_new_lifetime_required"
        );
        let buffer = BufRef {
            buffer: vk::Buffer::from_raw(1),
            len: 64 << 10,
            offset: 0,
        };
        assert_eq!(
            writer.linear_copy(buffer).unwrap_err(),
            "image_guest_layout_unknown"
        );

        let independent = cell(vk::Format::R16G16B16A16_SFLOAT, 8, extent, 27);
        let copy = writer.image_copy(&independent).unwrap();
        assert_eq!(copy.extent, extent);
        assert_eq!(copy.dst_subresource.layer_count, 1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::native_frame::{
        detile::{NativeLayout, SurfaceDesc},
        issue::seam::{RangeMark, Span},
        resource::ImageLayout,
    };
    use ash::vk::Handle;
    use std::sync::Arc;

    const BASE: u64 = 0x10_0000;
    const META: GuestRange = GuestRange { base: BASE + 0x100_0000, len: 0x1000 };

    struct Fixture {
        store: NativeImages,
        image: Region,
    }

    /// One 64x16 RGBA8 surface registered with the engine, linear or tiled, with or without game metadata ranges.
    fn fixture(linear: bool, metadata: &[GuestRange]) -> Fixture {
        let desc = SurfaceDesc {
            sw_mode: if linear { 0 } else { 27 },
            format: 56,
            width: 64,
            height: 16,
            levels: 1,
            slices: 1,
            linear_pitch: linear.then_some(64),
        };
        let native = NativeLayout::for_game(&desc).unwrap();
        let bytes = GuestRange { base: BASE, len: native.slice_size };
        let layout = Arc::new(ImageLayout {
            format: vk::Format::R8G8B8A8_UNORM,
            aspect: vk::ImageAspectFlags::COLOR,
            extent: vk::Extent3D { width: 64, height: 16, depth: 1 },
            layers: 1,
            samples: 1,
            stride: native.slice_size,
            plane: bytes,
            layout: Arc::new(native),
            metadata: metadata.into(),
        });
        let surface = Surface {
            base: BASE,
            image: vk::Image::from_raw(5),
            view: vk::ImageView::from_raw(5),
            format: layout.format,
            extent: layout.extent,
            aspect: layout.aspect,
            image_aspect: layout.aspect,
        };
        let mut store = NativeImages::new();
        let id = store.resource_history().register(surface.image, None, layout).unwrap();
        store.bind_resource_view(id, surface).unwrap();
        let image = Region {
            resource: Resource::Image { id, surface, span: Span { base: BASE, lo: 0, hi: 0, first: 0, count: 1 } },
            bytes,
            rect: None,
            z: None,
            samples: None,
        };
        Fixture { store, image }
    }

    fn backing(bytes: GuestRange) -> Backing {
        Backing {
            allocation: 1,
            storage: Storage::Owned { bytes, offset: bytes.base, lifetime: 1 },
            mark: RangeMark { touched: 0, image: 0, cp: 0, map: 1, copies: 0 },
            watch: 0,
        }
    }

    fn buffer(bytes: GuestRange, metadata: bool) -> Region {
        let binding = BufRef { buffer: vk::Buffer::from_raw(9), offset: 0, len: bytes.len };
        Region {
            resource: if metadata { Resource::Metadata(binding) } else { Resource::Buffer(binding) },
            bytes,
            rect: None,
            z: None,
            samples: None,
        }
    }

    fn version(region: Region, content: Content) -> ResourceVersion {
        ResourceVersion {
            id: VersionId(1),
            region,
            backing: backing(region.bytes),
            producer: Producer::Host { event: 1 },
            content,
            origin: None,
        }
    }

    /// A buffer reader (`to`) over the memory `from` holds, as the planner's visit asks it.
    fn serve(
        source: Region, content: Content, to: Region, fixture: &mut Fixture,
    ) -> Result<(Work, Content), &'static str> {
        let version = version(source, content);
        Planner::work(
            fixture.store.resource_history(),
            &version,
            source,
            to,
            to,
            backing(source.bytes),
            backing(to.bytes),
            Access::CpuRead { slot: None },
        )
    }

    fn exported(work: Result<(Work, Content), &'static str>) -> Result<(Surface, BufRef, vk::BufferImageCopy), &'static str> {
        work.map(|(work, content)| {
            assert!(matches!(content, Content::Plain));
            let Work::Export(from, to, copy) = work else { panic!("the reader is served by an image to buffer copy") };
            (from, to, copy)
        })
    }

    /// The colour bytes of a surface that carries metadata go to the reader's buffer by one image to buffer copy of the engine's image,
    /// and only the colour bytes: the plain surface is served exactly as before.
    #[test]
    fn the_colour_range_of_a_compressed_image_is_served_by_copy() {
        for metadata in [&[][..], &[META][..]] {
            let mut f = fixture(true, metadata);
            let to = buffer(f.image.bytes, false);
            let (from, dst, copy) = exported(serve(f.image, Content::Native, to, &mut f)).unwrap();
            let Resource::Image { surface, .. } = f.image.resource else { unreachable!() };
            assert_eq!(from, surface);
            assert_eq!((dst.buffer, dst.offset, dst.len), (to_buffer(to), 0, f.image.bytes.len));
            assert_eq!(copy.buffer_offset, 0);
            assert_eq!(copy.image_extent, vk::Extent3D { width: 64, height: 16, depth: 1 });
            assert_eq!(copy.image_subresource.aspect_mask, vk::ImageAspectFlags::COLOR);
        }
    }

    fn to_buffer(region: Region) -> vk::Buffer {
        let Resource::Buffer(b) = region.resource else { unreachable!() };
        b.buffer
    }

    /// The compressor's own bytes are never supplied: a reader over the metadata ranges, a read of colour bytes that meet one, and a
    /// metadata source into an image keep the named refusal.
    #[test]
    fn the_metadata_range_still_refuses() {
        let mut f = fixture(true, &[META]);
        // A metadata destination from an image.
        let to = buffer(META, true);
        assert_eq!(serve(f.image, Content::Native, to, &mut f).err(), Some("image_guest_bytes_compressed"));
        // Metadata bytes into an image.
        let meta = buffer(META, true);
        let to = f.image;
        assert_eq!(serve(meta, Content::Plain, to, &mut f).err(), Some("image_guest_bytes_compressed"));
        // A layout whose metadata range meets the colour bytes: the read covers metadata, so it is refused.
        let mut f = fixture(true, &[GuestRange { base: BASE + 0x100, len: 0x40 }]);
        let to = buffer(f.image.bytes, false);
        assert_eq!(exported(serve(f.image, Content::Native, to, &mut f)).err(), Some("image_guest_bytes_compressed"));
        // Metadata beside the colour bytes, not meeting them, does not refuse a colour read.
        let mut f = fixture(true, &[GuestRange { base: BASE + 0x1000, len: 0x40 }]);
        let to = buffer(f.image.bytes, false);
        assert!(exported(serve(f.image, Content::Native, to, &mut f)).is_ok());
    }

    /// Must change nothing: a plain linear image still exports, a tiled image (compressed or not) is still not given as raw texels here
    /// (its guest layout is the tile kernel's, `guestsync.rs`), and an upload into a surface with metadata is still refused.
    #[test]
    fn plain_and_tiled_images_and_uploads_are_unchanged() {
        let mut f = fixture(true, &[]);
        let to = buffer(f.image.bytes, false);
        assert!(exported(serve(f.image, Content::Native, to, &mut f)).is_ok());
        for metadata in [&[][..], &[META][..]] {
            let mut f = fixture(false, metadata);
            let to = buffer(f.image.bytes, false);
            assert_eq!(exported(serve(f.image, Content::Native, to, &mut f)).err(), Some("image_guest_layout_unknown"));
        }
        let mut f = fixture(true, &[META]);
        let from = buffer(f.image.bytes, false);
        let to = f.image;
        assert_eq!(serve(from, Content::Plain, to, &mut f).err(), Some("image_guest_layout_unknown"));
        let mut f = fixture(true, &[]);
        let from = buffer(f.image.bytes, false);
        let to = f.image;
        assert!(serve(from, Content::Plain, to, &mut f).is_ok());
    }

    // ---- G487 carry (unit N4). Not run in the lane (G484); the merge runs the filter `n20n4_`. ----

    /// `serve` under carry (`Planner::work_with` with `carry` true).
    fn serve_carrying(
        source: Region, content: Content, to: Region, fixture: &mut Fixture,
    ) -> Result<(Work, Content), &'static str> {
        let version = version(source, content);
        Planner::work_with(
            fixture.store.resource_history(),
            &version,
            source,
            to,
            to,
            backing(source.bytes),
            backing(to.bytes),
            Access::CpuRead { slot: None },
            true,
        )
    }

    /// A buffer region of its own buffer handle (`raw`) and binding offset, so two of them never overlap as one buffer.
    fn buffer_at(raw: u64, offset: u64, bytes: GuestRange, metadata: bool) -> Region {
        let binding = BufRef { buffer: vk::Buffer::from_raw(raw), offset, len: bytes.len };
        Region {
            resource: if metadata { Resource::Metadata(binding) } else { Resource::Buffer(binding) },
            bytes,
            rect: None,
            z: None,
            samples: None,
        }
    }

    /// R8 under carry: the metadata of a range the engine's image gives plain answers keys uncompressed (one fill of 0xFF bytes over the
    /// metadata range), where strict refuses `image_guest_bytes_compressed`. The game's own bytes copied into its metadata are copied, not
    /// replaced by keys. A range that is not whole dwords has no fill form and is named.
    #[test]
    fn n20n4_carry_answers_the_metadata_of_plain_blocks_with_keys() {
        let mut f = fixture(true, &[META]);
        let to = buffer(META, true);
        assert_eq!(serve(f.image, Content::Native, to, &mut f).err(), Some("image_guest_bytes_compressed"), "strict refuses");
        let (work, content) = serve_carrying(f.image, Content::Native, to, &mut f).unwrap();
        assert!(matches!(content, Content::Plain));
        let Work::Keys(keys) = work else { panic!("the metadata of plain blocks is filled with keys") };
        assert_eq!((keys.buffer, keys.offset, keys.len), (vk::Buffer::from_raw(9), 0, META.len));

        // The game's own plain bytes copied into its metadata stay a copy of those bytes.
        let source = buffer_at(10, 0, GuestRange { base: BASE + 0x200_0000, len: META.len }, false);
        assert_eq!(serve(source, Content::Plain, to, &mut f).err(), Some("image_guest_bytes_compressed"), "strict refuses");
        let (work, content) = serve_carrying(source, Content::Plain, to, &mut f).unwrap();
        assert!(matches!(content, Content::Plain));
        let Work::Buffer(src, dst) = work else { panic!("a byte copy") };
        assert_eq!((src.buffer, dst.buffer), (vk::Buffer::from_raw(10), vk::Buffer::from_raw(9)));

        // Metadata that is already bytes in a metadata buffer copies as strict does (must change nothing).
        let meta_source = buffer_at(11, 0, GuestRange { base: BASE + 0x300_0000, len: META.len }, true);
        let strict = serve(meta_source, Content::Plain, to, &mut f).unwrap();
        let carried = serve_carrying(meta_source, Content::Plain, to, &mut f).unwrap();
        assert!(matches!((strict.0, carried.0), (Work::Buffer(..), Work::Buffer(..))));

        // A destination that is not whole dwords has no fill form.
        let odd = buffer_at(9, 2, GuestRange { base: META.base, len: 0x40 }, true);
        assert_eq!(serve_carrying(f.image, Content::Native, odd, &mut f).err(), Some("resource_transfer_bounds"));
        let short = buffer_at(9, 0, GuestRange { base: META.base, len: 0x3e }, true);
        assert_eq!(serve_carrying(f.image, Content::Native, short, &mut f).err(), Some("resource_transfer_bounds"));
    }

    /// R8 under carry: bytes the game wrote into its metadata, read as an image's bytes, are image bytes (a buffer holds them, a linear image is
    /// made from them as from any bytes). Strict keeps `image_guest_bytes_compressed`.
    #[test]
    fn n20n4_carry_takes_a_metadata_source_into_an_image_as_bytes() {
        let mut f = fixture(true, &[]);
        let meta = buffer(META, true);
        let to = f.image;
        assert_eq!(serve(meta, Content::Plain, to, &mut f).err(), Some("image_guest_bytes_compressed"), "strict refuses");
        let (work, content) = serve_carrying(meta, Content::Plain, to, &mut f).unwrap();
        assert!(matches!(work, Work::Upload(..)));
        assert!(matches!(content, Content::Native));
        // An image that carries metadata still cannot take bytes into its texels here: that refusal is the layout's, named as before.
        let mut g = fixture(true, &[META]);
        let (meta, to) = (buffer(META, true), g.image);
        assert_eq!(serve_carrying(meta, Content::Plain, to, &mut g).err(), Some("image_guest_layout_unknown"));
    }

    /// R8 under carry: an export of colour bytes that meet metadata goes out whole (strict refuses).
    #[test]
    fn n20n4_carry_exports_colour_bytes_that_meet_metadata() {
        let mut f = fixture(true, &[GuestRange { base: BASE + 0x100, len: 0x40 }]);
        let to = buffer(f.image.bytes, false);
        assert_eq!(exported(serve(f.image, Content::Native, to, &mut f)).err(), Some("image_guest_bytes_compressed"));
        let (from, dst, copy) = exported(serve_carrying(f.image, Content::Native, to, &mut f)).unwrap();
        let Resource::Image { surface, .. } = f.image.resource else { unreachable!() };
        assert_eq!(from, surface);
        assert_eq!((dst.offset, dst.len, copy.buffer_offset), (0, f.image.bytes.len, 0));
    }

    /// R9 under carry: an image whose guest bytes this planner cannot lay out gives the memory as it is (`Work::Direct`, no command), where strict
    /// refuses `image_guest_layout_unknown`. A plain linear image is exported as strict does (must change nothing). A buffer whose newest producer is
    /// no bytes gives the memory as it is. An image destination keeps its refusal.
    #[test]
    fn n20n4_carry_gives_memory_as_is_for_a_layout_the_planner_cannot_name() {
        for metadata in [&[][..], &[META][..]] {
            let mut f = fixture(false, metadata);
            let to = buffer(f.image.bytes, false);
            assert_eq!(exported(serve(f.image, Content::Native, to, &mut f)).err(), Some("image_guest_layout_unknown"), "strict refuses");
            let (work, content) = serve_carrying(f.image, Content::Native, to, &mut f).unwrap();
            assert!(matches!(work, Work::Direct) && matches!(content, Content::Plain));
        }
        // A plain linear image: the same export either way.
        let mut f = fixture(true, &[]);
        let to = buffer(f.image.bytes, false);
        let strict = exported(serve(f.image, Content::Native, to, &mut f)).unwrap();
        let carried = exported(serve_carrying(f.image, Content::Native, to, &mut f)).unwrap();
        assert_eq!((strict.1, strict.2.buffer_offset), (carried.1, carried.2.buffer_offset));
        // A buffer read of a buffer whose content is no bytes.
        let bytes = GuestRange { base: BASE + 0x400_0000, len: 0x100 };
        let (from, to) = (buffer_at(10, 0, bytes, false), buffer_at(9, 0, bytes, false));
        assert_eq!(serve(from, Content::Native, to, &mut f).err(), Some("image_guest_layout_unknown"), "strict refuses");
        let (work, _) = serve_carrying(from, Content::Native, to, &mut f).unwrap();
        assert!(matches!(work, Work::Direct));
        // An image destination from a buffer that is no bytes: no layout-free way to make the texels here (`standin::carry_upload` makes them
        // from memory), so the refusal stays.
        let to = f.image;
        assert_eq!(serve_carrying(from, Content::Native, to, &mut f).err(), Some("image_guest_layout_unknown"));
    }

    /// Must change nothing: the carry flag off answers every case the strict tests above give.
    #[test]
    fn n20n4_carry_off_is_the_strict_answer() {
        let mut f = fixture(true, &[META]);
        let to = buffer(META, true);
        let off = Planner::work_with(
            f.store.resource_history(),
            &version(f.image, Content::Native),
            f.image,
            to,
            to,
            backing(f.image.bytes),
            backing(to.bytes),
            Access::CpuRead { slot: None },
            false,
        );
        assert_eq!(off.err(), Some("image_guest_bytes_compressed"));
    }

    // ---- G487 carry (unit N4b). Not run in the lane (G484); the merge runs the filter `n20n4b_`. ----

    /// The receipt the content state answers for a metadata range: a version, or a named failure.
    struct Receipt(Result<VersionId, &'static str>);

    impl ContentState for Receipt {
        fn content(&self, _: Region, _: Operation, _: &[VersionId]) -> Result<Content, &'static str> {
            Err("resource_view_metadata_unproven")
        }

        fn metadata(&self, _: GuestRange, _: Access) -> Result<VersionId, &'static str> {
            self.0
        }
    }

    /// The metadata arm of `Planner::prepare` (`metadata_receipt`): strict refuses a moved or missing receipt, carry counts it and goes on; the same
    /// receipt is accepted either way (must change nothing). A planner with no history and no aliases is enough: the arm reads only the content state.
    #[test]
    fn n20n4b_the_metadata_version_arm_refuses_strict_and_counts_under_carry() {
        let history = |_: &mut dyn FnMut(&mut dyn ResourceHistory) -> Result<(), &'static str>| -> Result<(), &'static str> { Ok(()) };
        let aliases = |_: &mut dyn FnMut(&dyn AliasInvalidation) -> Result<(), &'static str>| -> Result<(), &'static str> { Ok(()) };
        let bytes = GuestRange { base: META.base, len: META.len };
        let access = Access::CpuRead { slot: None };
        let mine = VersionId(1);
        for (receipt, strict, carried) in [
            (Receipt(Ok(VersionId(1))), Ok(()), Ok(())),
            (Receipt(Ok(VersionId(2))), Err("image_guest_bytes_compressed"), Ok(())),
            (Receipt(Err("resource_view_metadata_unproven")), Err("resource_view_metadata_unproven"), Ok(())),
        ] {
            for (carry, want) in [(false, strict), (true, carried)] {
                let planner = Planner { history: &history, aliases: &aliases, contents: &receipt, upload: None, carry };
                let before = CARRIED.load(std::sync::atomic::Ordering::Relaxed);
                assert_eq!(planner.metadata_receipt(bytes, access, mine), want, "carry {carry} receipt {:?}", receipt.0);
                let counted = CARRIED.load(std::sync::atomic::Ordering::Relaxed) > before;
                // `CARRIED` is process-wide: another test may count between the two loads, so only a count that must happen is checked.
                if carry && receipt.0 != Ok(mine) {
                    assert!(counted, "a moved receipt under carry is counted: receipt {:?}", receipt.0);
                }
            }
        }
    }
}
