use crate::gpu::native_frame::images::sparse::units::LevelMask;
use crate::gpu::native_frame::images::*;
use crate::gpu::native_frame::issue::allwhy::what_if::wifimg;
use rdna::seal::{Evaluation, EvaluationPolicy, Off as SealOff, RowKey};
use crate::gpu::native_frame::resource as history;
use crate::gpu::native_frame::images::depth_layout::planes::{ImageInitialization, record_image_initializations};

#[cfg(test)]
pub(crate) struct CaptureImageCopy {
    bytes: std::ops::Range<usize>,
    transfer: vk::BufferImageCopy,
    surface: Surface,
    saved: SavedTexels,
}

/// One complete, exactly described subresource of a joined fixture's input.
/// The fixture supplies the corresponding frame-start binding and backing.
#[cfg(test)]
pub(crate) fn capture_image_copy(
    saved: SavedTexels, layout: &history::ImageLayout, target: history::Region,
) -> Result<CaptureImageCopy, &'static str> {
    use history::Resource;
    let mismatch = name::GPU_IMAGE_SAVED_SPEC_DIFFERS;
    let Resource::Image { surface, span, .. } = target.resource else { return Err(mismatch) };
    NativeImages::<NoDiag>::check_resource_layout(layout)?;
    if target.rect.is_some() || target.z.is_some() || target.samples.is_some()
        || layout.samples != 1 || layout.layout.repack
        || span.count != 1 || span.lo != span.hi || span.base != surface.base
        || saved.base != surface.base || saved.base != layout.plane.base
        || saved.vkformat != layout.format.as_raw() || surface.format != layout.format
        || surface.aspect != layout.aspect || vkformat::image_aspects(layout.format) != layout.aspect
        || (saved.width, saved.height, saved.depth) != (layout.extent.width, layout.extent.height, layout.extent.depth)
        || saved.layers != layout.layers || saved.levels as usize != layout.layout.mips.len()
    {
        return Err(mismatch);
    }
    crate::gpu::native_frame::images::version::visit_image_cells(layout, target, |cell| {
        if cell == target { Ok(()) } else { Err(mismatch) }
    })?;
    let block_bytes = format_table::color(layout.format).map(|color| color.block.bytes)
        .or_else(|| format_table::aspect_bytes(layout.format, layout.aspect));
    if block_bytes.is_none() || saved.texel_bytes() != block_bytes {
        return Err(mismatch);
    }
    let (offset, width, height) = saved.region(span.lo, span.first).ok_or(mismatch)?;
    let depth = savefmt::level_extent3(saved.width, saved.height, span.lo, saved.depth).2;
    let mip = &layout.layout.mips[span.lo as usize];
    if (width, height) != (mip.texel_w, mip.texel_h) {
        return Err(mismatch);
    }
    let offset = usize::try_from(offset).map_err(|_| mismatch)?;
    let len = usize::try_from(saved.level_len(span.lo).ok_or(mismatch)?).map_err(|_| mismatch)?;
    let end = offset.checked_add(len).filter(|&end| end <= saved.data.len()).ok_or(mismatch)?;
    let transfer = vk::BufferImageCopy::default()
        .image_subresource(vk::ImageSubresourceLayers {
            aspect_mask: layout.aspect, mip_level: span.lo, base_array_layer: span.first, layer_count: 1,
        })
        .image_extent(vk::Extent3D { width, height, depth });
    Ok(CaptureImageCopy { bytes: offset..end, transfer, surface, saved })
}

#[cfg(test)]
impl<D: ImageDiagnostics> NativeImages<D> {
    /// Record the fixture's transfer into its startup batch. The fixture
    /// waits for completion and publishes capture provenance separately.
    pub(crate) fn record_capture_image_copy(
        &mut self, io: &mut Io<'_>, copy: &CaptureImageCopy,
    ) -> Result<(), &'static str> {
        let surface = copy.surface;
        if surface.aspect != vk::ImageAspectFlags::COLOR && !io.rec.graphics_queue() {
            return Err("conversion_upload_graphics_queue_required");
        }
        if surface.aspect == vk::ImageAspectFlags::DEPTH && depth_aspect_texel(surface.format) == Some(4)
            && !self.transfer_caps().depth_range_unrestricted
        {
            return Err(IMAGE_REFILL_DEPTH_RANGE);
        }
        let bytes = &copy.saved.data[copy.bytes.clone()];
        let cb = io.rec.cmd();
        if cb == vk::CommandBuffer::null() {
            return Err("resource_transfer_not_recorded");
        }
        io.rec.image_use(surface.image, surface.image_aspect, Use::TransferDst);
        if let Some(why) = io.rec.failed() { return Err(why); }
        if io.rec.cmd() != cb { return Err("resource_transfer_recording_changed"); }
        let device = self.device();
        let (buffer, memory, ptr) = device.host_buffer(bytes.len() as u64, vk::BufferUsageFlags::TRANSFER_SRC)
            .map_err(|_| name::IMAGE_UPLOAD)?;
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr, bytes.len());
            device.device.cmd_copy_buffer_to_image(cb, buffer, surface.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &[copy.transfer]);
        }
        self.hold(crate::gpu::native_frame::memstat::Kind::Upload, buffer, memory, bytes.len() as u64);
        Ok(())
    }
}

#[cfg(test)]
#[test]
fn n16k_capture_copy_selects_the_exact_mip_and_layer() {
    use ash::vk::Handle as _;

    let base = 0x40000;
    let format = vk::Format::R8G8B8A8_UNORM;
    let aspect = vk::ImageAspectFlags::COLOR;
    let extent = vk::Extent3D { width: 4, height: 4, depth: 1 };
    let native = NativeLayout::for_game(&detile::SurfaceDesc {
        sw_mode: 9, format: 56, width: 4, height: 4, levels: 2, slices: 2, linear_pitch: None,
    }).unwrap();
    let layout = history::ImageLayout {
        format, aspect, extent, layers: 2, samples: 1, stride: native.slice_size,
        plane: GuestRange { base, len: 2 * native.slice_size }, layout: std::sync::Arc::new(native),
        metadata: std::sync::Arc::from([]),
    };
    let surface = Surface { base, image: vk::Image::from_raw(1), view: vk::ImageView::from_raw(1),
        format, extent, aspect, image_aspect: aspect };
    let span = Span { base, lo: 1, hi: 1, first: 1, count: 1 };
    let (offset, len) = layout.layout.level_bytes(1).unwrap_or((0, layout.stride));
    let target = history::Region {
        resource: history::Resource::Image { id: history::ImageId { logical: 1, incarnation: 1 }, surface, span },
        bytes: GuestRange { base: base + layout.stride + offset, len }, rect: None, z: None, samples: None,
    };
    let saved = SavedTexels { base, vkformat: format.as_raw(), width: 4, height: 4, layers: 2, depth: 1,
        levels: 2, data: (0..160).collect() };
    let copy = capture_image_copy(saved.clone(), &layout, target).unwrap();
    assert_eq!(copy.bytes, 144..160);
    assert_eq!(&copy.saved.data[copy.bytes], &(144..160).collect::<Vec<u8>>());
    assert_eq!(copy.transfer.image_subresource.mip_level, 1);
    assert_eq!(copy.transfer.image_subresource.base_array_layer, 1);
    assert_eq!(copy.transfer.image_extent, vk::Extent3D { width: 2, height: 2, depth: 1 });
    let wrong = SavedTexels { vkformat: vk::Format::R32_UINT.as_raw(), ..saved.clone() };
    assert_eq!(capture_image_copy(wrong, &layout, target).err(), Some(name::GPU_IMAGE_SAVED_SPEC_DIFFERS));
    let short = SavedTexels { data: vec![0; 159], ..saved };
    assert_eq!(capture_image_copy(short, &layout, target).err(), Some(name::GPU_IMAGE_SAVED_SPEC_DIFFERS));
}

fn upload_copy(job: &history::ConversionJob, layout: &history::ImageLayout) -> Result<vk::BufferImageCopy, &'static str> {
    use history::{ByteForm, Resource};
    NativeImages::<NoDiag>::check_resource_layout(layout)?;
    let (from, to) = job.views();
    let target = job.destination();
    let Resource::Image { span, .. } = target.resource else { return Err("conversion_requires_image") };
    if from.format != to.format && format_table::srgb_twin(from.format) != Some(to.format)
        && format_table::srgb_twin(to.format) != Some(from.format)
    {
        return Err("conversion_upload_operation_unproven");
    }
    if from.aspect != to.aspect || from.form != ByteForm::PlainLinear || to.form != ByteForm::PlainLinear
        || target.rect.is_some() || target.z.is_some() || target.samples.is_some()
        || span.count != 1 || span.lo != span.hi || span.first >= layout.layers
        || layout.format != to.format || layout.aspect != to.aspect || layout.samples != 1 || layout.extent.depth != 1
        || !layout.layout.linear || layout.layout.repack || !layout.metadata.is_empty()
    {
        return Err("conversion_upload_layout_unavailable");
    }
    let block = format_table::color(to.format).map(|f| f.block)
        .or_else(|| format_table::aspect_bytes(to.format, to.aspect).map(|bytes| format_table::Block { width: 1, height: 1, bytes }))
        .ok_or("conversion_unknown_format")?;
    let mip = layout.layout.mips.get(span.lo as usize).ok_or("conversion_target_mismatch")?;
    let base = layout.stride.checked_mul(u64::from(span.first))
        .and_then(|layer| layer.checked_add(mip.offset))
        .and_then(|offset| layout.plane.base.checked_add(offset))
        .ok_or("resource_invalid_range")?;
    let pitch = u64::from(mip.pitch) * u64::from(block.bytes);
    let bytes = pitch.checked_mul(u64::from(mip.padded_height)).ok_or("resource_invalid_range")?;
    let mip_end = layout.layout.mips.iter().map(|m| m.offset).filter(|&offset| offset > mip.offset)
        .min().unwrap_or(layout.stride);
    if 1u32.checked_shl(layout.layout.elem_log2) != Some(block.bytes) || mip.texel_w == 0 || mip.texel_h == 0
        || mip.width != mip.texel_w.div_ceil(block.width) || mip.height != mip.texel_h.div_ceil(block.height)
        || mip.width > mip.pitch || mip.height > mip.padded_height || mip.tail.is_some()
        || mip_end > layout.stride || mip.offset.checked_add(bytes).is_none_or(|end| end > mip_end)
        || target.bytes.base != base || target.bytes.len != bytes
        || history::checked_end(target.bytes)? > history::checked_end(layout.plane)?
    {
        return Err("conversion_target_mismatch");
    }
    let row_length = mip.pitch.checked_mul(block.width).ok_or("resource_invalid_range")?;
    Ok(vk::BufferImageCopy::default()
        .buffer_row_length(row_length)
        .image_subresource(vk::ImageSubresourceLayers { aspect_mask: to.aspect, mip_level: span.lo, base_array_layer: span.first, layer_count: 1 })
        .image_extent(vk::Extent3D { width: mip.texel_w, height: mip.texel_h, depth: 1 }))
}

impl<D: ImageDiagnostics> NativeImages<D> {
    /// Deliver an exact, completed CPU write from the write-watch or capture
    /// before planning a conversion. Uncertain writes only invalidate history.
    pub(in crate::gpu::native_frame) fn record_initial_host_contents(
        &mut self, change: history::CpuChange, cuts: &[history::Invalidation],
    ) -> Result<history::VersionId, &'static str> {
        use history::{CpuChange, Resource, Storage};
        let CpuChange::Written { event, run } = change else { return Err("resource_host_write_unproven") };
        let bytes = match run.storage {
            Storage::Direct(direct) => GuestRange { base: direct.guest, len: direct.backing.len },
            Storage::Owned { bytes, .. } => bytes,
        };
        let region = history::Region { resource: Resource::Host, bytes, rect: None, z: None, samples: None };
        self.resource_history().host_write(region, run, event, cuts)
    }

    fn conversion_backing(&self, arena: &dyn Arena, reach: history::Region) -> Result<history::Backing, &'static str> {
        let mut current = None;
        self.with_aliases(&mut |aliases| aliases.resident(arena, reach, &mut |piece, backing| {
            if piece != reach || current.is_some() {
                return Err("conversion_upload_split_backing");
            }
            current = Some(backing.clip(reach.bytes)?);
            Ok(())
        }))?;
        current.ok_or("resource_missing_backing")
    }

    fn conversion_source(&mut self, arena: &dyn Arena, job: &history::ConversionJob, source: history::Region,
        access: history::Access) -> Result<(), &'static str>
    {
        let (id, event, _) = job.source();
        let backing = self.conversion_backing(arena, source)?;
        self.with_history(&mut |versions| {
            let current = versions.revalidate(id, source, backing, access)?;
            if current.content == history::Content::Plain
                && matches!(current.producer, history::Producer::Host { event: actual } if actual == event)
            {
                return Ok(());
            }
            Err("conversion_requires_cpu_write")
        })
    }
}

impl<D: ImageDiagnostics> history::ConversionUpload for NativeImages<D> {
    fn upload(&mut self, io: &mut Io<'_>, op: history::Operation, job: &history::ConversionJob,
        out: &mut Vec<history::RecordedWrite>) -> Result<(), &'static str>
    {
        use history::{Access, Content, Coverage, Resource, Storage, Store};
        let target = job.destination();
        let Resource::Image { id, surface, .. } = target.resource else { return Err("conversion_requires_image") };
        let (source_id, _, old) = job.source();
        let bytes = match old.storage {
            Storage::Direct(run) => GuestRange { base: run.guest, len: run.backing.len },
            Storage::Owned { bytes, .. } => bytes,
        };
        if bytes.len != target.bytes.len {
            return Err("conversion_upload_byte_count");
        }
        // A host receipt supplies contiguous bytes and their address. It has
        // no separate source pitch. For an upload from another guest range,
        // require Q to describe the source layout before pairing the rows.
        if bytes.base != target.bytes.base {
            return Err("conversion_upload_source_layout_unproven");
        }
        if !io.rec.graphics_queue() && surface.aspect != vk::ImageAspectFlags::COLOR {
            return Err("conversion_upload_graphics_queue_required");
        }
        if surface.aspect == vk::ImageAspectFlags::DEPTH && depth_aspect_texel(surface.format) == Some(4)
            && !self.transfer_caps().depth_range_unrestricted
        {
            return Err(IMAGE_REFILL_DEPTH_RANGE);
        }
        if io.rec.write_claims()?.operation(op.at, op.ordinal)? != op {
            return Err("conversion_upload_recording_changed");
        }
        let source = history::Region { resource: Resource::Host, bytes, rect: None, z: None, samples: None };
        let access = Access::Gpu { op, usage: Use::TransferSrc };
        let mut copy = None;
        self.with_history(&mut |versions| {
            if versions.identity(surface)? != id {
                return Err("conversion_target_mismatch");
            }
            copy = Some(upload_copy(job, versions.layout(id, surface.aspect)?)?);
            Ok(())
        })?;
        let copy = copy.ok_or("conversion_target_mismatch")?;
        self.conversion_source(io.arena, job, source, access)?;
        let size = usize::try_from(bytes.len).map_err(|_| "conversion_upload_byte_count")?;
        let mut data = Vec::new();
        data.try_reserve_exact(size).map_err(|_| "conversion_upload_staging_unavailable")?;
        data.resize(size, 0);
        io.arena.read(bytes, &mut data)?;
        self.conversion_source(io.arena, job, source, access)?;
        let backing = self.conversion_backing(io.arena, target)?;
        self.resource_history().retain(source_id, op.batch)?;

        let device = self.device();
        let (buffer, memory, ptr) = device.host_buffer(bytes.len, vk::BufferUsageFlags::TRANSFER_SRC)
            .map_err(|_| "conversion_upload_staging_unavailable")?;
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), ptr, size) };
        self.hold(crate::gpu::native_frame::memstat::Kind::Upload, buffer, memory, bytes.len);

        let write = ImageInitialization {
            reach: target,
            backing: vec![backing],
            stores: vec![Store { region: target, overwrite: Coverage::Whole, content: Content::Native, origin: Some(source_id) }],
        };
        record_image_initializations(io, op, &[write], out, |io, cb| {
            io.rec.image_use(surface.image, surface.image_aspect, Use::TransferDst);
            if let Some(why) = io.rec.failed() { return Err(why); }
            if io.rec.cmd() != cb { return Err("conversion_upload_recording_changed"); }
            unsafe { device.device.cmd_copy_buffer_to_image(cb, buffer, surface.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &[copy]) };
            Ok(())
        })
    }
}

#[cfg(test)]
#[test]
fn conversion_upload_uses_recorded_pitch_and_padding() {
    use ash::vk::Handle as _;
    use crate::gpu::native_frame::issue::seam::RangeMark;
    use history::{Backing, ByteForm, Content, ConversionJob, ConversionView, ImageId, ImageLayout, Producer, Resource, ResourceVersion, Storage, VersionId};

    let format = vk::Format::R8G8B8A8_UNORM;
    let aspect = vk::ImageAspectFlags::COLOR;
    let native = NativeLayout::for_game(&detile::SurfaceDesc {
        sw_mode: 0, format: 56, width: 4, height: 2, levels: 1, slices: 1, linear_pitch: Some(8),
    }).unwrap();
    let bytes = GuestRange { base: 1024, len: native.slice_size };
    let layout = ImageLayout {
        format, aspect, extent: vk::Extent3D { width: 4, height: 2, depth: 1 },
        layers: 1, samples: 1, stride: native.slice_size,
        plane: bytes, layout: std::sync::Arc::new(native), metadata: std::sync::Arc::from([]),
    };
    let plain = history::Region { resource: Resource::Host, bytes, rect: None, z: None, samples: None };
    let input = ResourceVersion {
        id: VersionId(1), region: plain, producer: Producer::Host { event: 1 }, content: Content::Plain, origin: None,
        backing: Backing { allocation: 1, watch: 1, storage: Storage::Owned { bytes, offset: 0, lifetime: 1 },
            mark: RangeMark { touched: 1, map: 1, cp: 1, image: 1, copies: 1 } },
    };
    let output = Resource::Image {
        id: ImageId { logical: 1, incarnation: 1 },
        surface: Surface { base: bytes.base, image: vk::Image::from_raw(1), view: vk::ImageView::from_raw(1),
            format, extent: layout.extent, aspect, image_aspect: aspect },
        span: Span { base: bytes.base, lo: 0, hi: 0, first: 0, count: 1 },
    };
    let view = ConversionView { format, aspect, form: ByteForm::PlainLinear };
    let job = |len| ConversionJob::plan(&input, view, view, history::Region {
        resource: output, bytes: GuestRange { len, ..bytes }, ..plain
    }).unwrap();
    let copy = upload_copy(&job(bytes.len), &layout).unwrap();
    assert_eq!(copy.buffer_row_length, 8);
    assert_eq!(copy.image_extent, layout.extent);
    assert_eq!(upload_copy(&job(4 * 4 * 2), &layout).err(), Some("conversion_target_mismatch"));
}

pub(in crate::gpu::native_frame::images) const INITIAL_LAYER: RowKey<'static> = RowKey {
    family: "wifimg", owner: "images/create.rs::fill", check: "image.fill.bytes",
    part: "0", prerequisite: "resident requested layer and source route",
};
pub(in crate::gpu::native_frame::images) const INITIAL_MSAA_LAYER: RowKey<'static> = RowKey {
    owner: "images/create.rs::fill_msaa", part: "1",
    prerequisite: "resident requested MSAA colour layer", ..INITIAL_LAYER
};
pub(in crate::gpu::native_frame::images) const INITIAL_VALUE: RowKey<'static> = RowKey {
    check: "image.fill.value", prerequisite: "known copy interpretation with missing values", ..INITIAL_LAYER
};

/// One buffer to image copy of an upload.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Region {
    pub mip: u32,
    pub layer: u32,
    pub buffer_offset: u64,
    /// The mip's size in texels.
    pub width: u32,
    pub height: u32,
    /// Slices the copy covers: 1, except one region of a whole volume mip (slices z-major, tightly packed).
    pub depth: u32,
}

/// Alignment of each copy's start in the staging buffer (a multiple of every texel and block size, and of 4).
pub(in crate::gpu::native_frame::images) const STAGE_ALIGN: usize = 16;

/// Detiles array slice `layer` of the resource (`slice` holds its whole mip chain, tiled) into `staging` at its
/// end: one packed region per mip, in mip order.
pub fn detile_slice(layout: &NativeLayout, slice: &[u8], layer: u32, staging: &mut Vec<u8>, regions: &mut Vec<Region>) {
    detile_slice_levels(layout, slice, layer, 0..layout.mips.len(), staging, regions)
}

/// [`detile_slice`] for the mips in `mips` only (a view's levels): the bytes of the other mips are never read.
pub fn detile_slice_levels(layout: &NativeLayout, slice: &[u8], layer: u32, mips: impl IntoIterator<Item = usize>, staging: &mut Vec<u8>, regions: &mut Vec<Region>) {
    for mip in mips {
        let m = &layout.mips[mip];
        let at = staging.len().next_multiple_of(STAGE_ALIGN);
        staging.resize(at, 0);
        let bytes = m.width as usize * m.height as usize * (1usize << layout.elem_log2);
        staging.resize(at + bytes, 0);
        layout.detile_mip_of_slice_into(slice, mip, layer, &mut staging[at..at + bytes]);
        regions.push(Region { mip: mip as u32, layer, buffer_offset: at as u64, width: m.texel_w, height: m.texel_h, depth: 1 });
    }
}

/// Detiles array slice `layer` of a multisampled surface (`slice` holds its tiled bytes) into `staging` at its end: the fragment planes, sample-major, each
/// `msaaimg::plane_stride` bytes apart (the kernels' form), as one region whose `depth` is the fragment count.
pub fn detile_slice_msaa(ms: &detile::MsaaLayout, slice: &[u8], layer: u32, staging: &mut Vec<u8>, regions: &mut Vec<Region>) {
    let (w, h, frags) = (ms.width as usize, ms.height as usize, ms.frags as usize);
    let plane = (w * h) << ms.elem_log2;
    let stride = crate::gpu::native_frame::images::msaaimg::plane_stride(ms.width, ms.height, ms.elem_log2) as usize;
    let at = staging.len().next_multiple_of(STAGE_ALIGN);
    staging.resize(at + stride * frags, 0);
    let mut tight = vec![0u8; plane * frags];
    ms.detile_slice_into(slice, layer, &mut tight);
    for s in 0..frags {
        staging[at + s * stride..at + s * stride + plane].copy_from_slice(&tight[s * plane..(s + 1) * plane]);
    }
    regions.push(Region { mip: 0, layer, buffer_offset: at as u64, width: ms.width, height: ms.height, depth: ms.frags });
}

/// The hole pattern as compressed-format bytes (`levels` mips of each of `layers`), as one region per (mip, layer).
pub fn compressed_hole(width: u32, height: u32, levels: u32, layers: impl IntoIterator<Item = u32>, block_bytes: u32, staging: &mut Vec<u8>, regions: &mut Vec<Region>) {
    for layer in layers {
        compressed_hole_mips(width, height, 0..levels, layer, block_bytes, staging, regions);
    }
}

/// The hole pattern for the mips in `mips` of one layer.
pub fn compressed_hole_mips(width: u32, height: u32, mips: impl IntoIterator<Item = u32>, layer: u32, block_bytes: u32, staging: &mut Vec<u8>, regions: &mut Vec<Region>) {
    for mip in mips {
        let (w, h) = ((width >> mip).max(1), (height >> mip).max(1));
        let at = staging.len().next_multiple_of(STAGE_ALIGN);
        staging.resize(at + w.div_ceil(4) as usize * h.div_ceil(4) as usize * block_bytes as usize, 0xFF);
        regions.push(Region { mip, layer, buffer_offset: at as u64, width: w, height: h, depth: 1 });
    }
}

/// The save hole kind a GPU-written texture's base carries; the save tool reads such an image back when it can (`gimg-<i>.bin`).
pub(in crate::gpu::native_frame::images) const GPU_IMAGE_HOLE: &str = "gpu_image_contents";

/// Whether the saved texels are the contents of a native image of this spec: native's own format, size and layer count, the
/// texel size that format has, and levels that reach `last_level` (the last level the view reads). Nothing is converted.
/// `depth` is the slice count of a 3D plan (1 for 2D, arrays and cubes): a 3D image fits only a 3D save of that depth, one
/// layer and one level, and a 2D plan never takes a 3D save. A plan of fewer array layers than the save holds takes the first
/// layers of it (every layer of an array has the same size, so layer `l` is the same memory whatever the layer count: the old
/// core made one array image and a bind names a prefix of it).
pub fn saved_texels_fit(t: &SavedTexels, format: vk::Format, width: u32, height: u32, layers: u32, depth: u32, last_level: u32) -> bool {
    let Some(bytes) = format_table::aspect_bytes(format, vk::ImageAspectFlags::COLOR) else { return false };
    // (A volume of several levels: each level halves the slice count, and the texels of a level are its slices one after another.)
    let shape = depth == t.depth.max(1) && (depth <= 1 || layers == 1);
    shape && t.vkformat == format.as_raw() && (t.width, t.height) == (width, height) && (t.layers == layers || (depth <= 1 && t.layers > layers)) && t.levels > last_level && t.texel_bytes() == Some(bytes)
}

/// Copies the levels `mips` of every layer of saved texels into the staging buffer and the copy list (level `mip` of layer
/// `layer` is one region; each region starts aligned). The caller checked `saved_texels_fit`.
pub fn upload_saved(t: &SavedTexels, mips: std::ops::RangeInclusive<u32>, staging: &mut Vec<u8>, regions: &mut Vec<Region>) {
    upload_saved_layers(t, mips, 0..t.layers, staging, regions)
}

/// Whether the level `mip` of `layer` is copied: always, or (a sparse image) only where it holds memory. A write to a non-resident region is
/// discarded (`residencyNonResidentStrict`), so none is made and its bytes are never staged.
fn keeps(mask: Option<&LevelMask>, layer: u32, mip: u32) -> bool {
    mask.is_none_or(|m| m.resident(layer, mip))
}

/// [`upload_saved`] for the layers `layers` of the saved image only (a plan of fewer layers than the save holds, or one whose
/// first layers are copied from an older image).
pub fn upload_saved_layers(t: &SavedTexels, mips: std::ops::RangeInclusive<u32>, layers: std::ops::Range<u32>, staging: &mut Vec<u8>, regions: &mut Vec<Region>) {
    upload_saved_layers_in(t, mips, layers, None, staging, regions)
}

/// [`upload_saved_layers`] for the levels of each layer `mask` says hold memory (all of them with no mask).
pub fn upload_saved_layers_in(t: &SavedTexels, mips: std::ops::RangeInclusive<u32>, layers: std::ops::Range<u32>, mask: Option<&LevelMask>, staging: &mut Vec<u8>, regions: &mut Vec<Region>) {
    for layer in layers.start..layers.end.min(t.layers) {
        for mip in mips.clone() {
            if !keeps(mask, layer, mip) {
                continue;
            }
            let Some((off, w, h)) = t.region(mip, layer) else { continue };
            let depth = crate::gpu::native_frame::images::savefmt::level_extent3(t.width, t.height, mip, t.depth).2;
            // (A block-compressed record's level is `ceil(w/4) x ceil(h/4)` blocks of the format's own size: `level_len`; its region
            // extent is the level's size in texels, which at the edge of the subresource need not be a whole number of blocks.)
            let Some(bytes) = t.level_len(mip).map(|n| n as usize) else { continue };
            let at = staging.len().next_multiple_of(STAGE_ALIGN);
            staging.resize(at, 0);
            staging.extend_from_slice(&t.data[off as usize..off as usize + bytes]);
            regions.push(Region { mip, layer, buffer_offset: at as u64, width: w, height: h, depth });
        }
    }
}

/// Whether the saved texels are the 4x4 blocks of a block-compressed native image of this spec, held by the old core as the
/// uncompressed format of the same texel size: a block of BC1 and BC4 is 64 bits and one of BC2, BC3, BC5, BC6H and BC7 is 128, and
/// those formats are in the same format compatibility class as `R16G16B16A16_UINT` and `R32G32_UINT` (64 bits) and
/// `R32G32B32A32_UINT` (128 bits) (Vulkan spec, "Format Compatibility Classes", the table of compatible formats; "Size-compatible
/// block-compressed and uncompressed formats": a texel of the uncompressed image is one block, so its extent is the block extent).
/// `vkCmdCopyBufferToImage` reads the buffer as the blocks the image's format has, tightly packed. The saved image holds one
/// texel a block at every level: level `m` of the native image is `ceil(max(1, w >> m) / 4)` by `ceil(max(1, h >> m) / 4)` blocks.
/// Nothing is converted: the bytes are the blocks. `last_level` is the last level the view reads.
pub fn saved_block_fits(t: &SavedTexels, format: vk::Format, width: u32, height: u32, layers: u32, last_level: u32) -> bool {
    let Some(bb) = format_table::color(format).filter(|f| f.compressed()).map(|f| f.block.bytes) else { return false };
    let same_class = matches!(t.vkformat, v if (v == vk::Format::R32G32B32A32_UINT.as_raw() && bb == 16) || ((v == vk::Format::R32G32_UINT.as_raw() || v == vk::Format::R16G16B16A16_UINT.as_raw()) && bb == 8));
    same_class
        && t.depth.max(1) == 1
        && t.layers == layers
        && t.levels > last_level
        && t.texel_bytes() == Some(bb)
        && (0..=last_level).all(|m| {
            let (w, h) = ((width >> m).max(1), (height >> m).max(1));
            crate::gpu::native_frame::images::savefmt::level_extent(t.width, t.height, m) == (w.div_ceil(4), h.div_ceil(4))
        })
}

/// Copies the levels `mips` of every layer of saved blocks (`saved_block_fits`) into the staging buffer and the copy list: each
/// region is the level's texel extent in the native image and the saved level's bytes (its blocks) in the buffer.
pub fn upload_saved_blocks(t: &SavedTexels, width: u32, height: u32, mips: std::ops::RangeInclusive<u32>, staging: &mut Vec<u8>, regions: &mut Vec<Region>) {
    upload_saved_blocks_in(t, width, height, mips, None, staging, regions)
}

/// [`upload_saved_blocks`] for the levels of each layer `mask` says hold memory.
pub fn upload_saved_blocks_in(t: &SavedTexels, width: u32, height: u32, mips: std::ops::RangeInclusive<u32>, mask: Option<&LevelMask>, staging: &mut Vec<u8>, regions: &mut Vec<Region>) {
    for layer in 0..t.layers {
        for mip in mips.clone() {
            if !keeps(mask, layer, mip) {
                continue;
            }
            let Some((off, bw, bh)) = t.region(mip, layer) else { continue };
            let bytes = bw as usize * bh as usize * t.texel_bytes().unwrap_or(0) as usize;
            let at = staging.len().next_multiple_of(STAGE_ALIGN);
            staging.resize(at, 0);
            staging.extend_from_slice(&t.data[off as usize..off as usize + bytes]);
            regions.push(Region { mip, layer, buffer_offset: at as u64, width: (width >> mip).max(1), height: (height >> mip).max(1), depth: 1 });
        }
    }
}

/// The saved texels a new image of this spec is made from: the texels the save tool read back from the old core's image at
/// `base` when they are this image's spec with every one of its `levels` (`saved_texels_fit` with the last level: nothing
/// converted). A texture takes them when the save names `gpu_image_contents` at its base. A colour target takes them only
/// when it has DCC (`color_dcc`; its DCC bytes are never decoded: the native image is plain and holds the saved values)
/// and the save names `gpu_image_contents` or `target_contents` at its base.
#[allow(clippy::too_many_arguments)]
pub(in crate::gpu::native_frame::images) fn saved_whole<'a>(arena: &'a dyn Arena, made: Made, color_dcc: bool, base: u64, format: vk::Format, width: u32, height: u32, layers: u32, depth: u32, levels: u32) -> Option<&'a SavedTexels> {
    let kind_ok = match (made, arena.save_hole_at(base)) {
        (Made::Texture, k) => saved_kind_ok(k, &["target_contents"]),
        (Made::Color, k) => color_dcc && saved_kind_ok(k, &["target_contents"]),
        _ => false,
    };
    if !kind_ok {
        return None;
    }
    arena.gpu_image_where(base, &|t| saved_texels_fit(t, format, width, height, layers, depth, levels.saturating_sub(1)))
}

/// Whether the save hole kind at a surface's base (None: no hole) leaves the saved GPU texels at that base as the surface's
/// frame-start contents: no hole at all (the save tool read the old core's image back and names nothing missing there, as a
/// save with one `gimg` list per frame does), the save's own `gpu_image_contents`, or one of the `also` kinds that name the
/// same GPU-written contents for this kind of surface (`target_contents`, `target_depth`). A base the frame both binds as a colour
/// target and reads as a texture carries two names (`target_contents` for the bind, `gpu_image_contents` for the read): the save
/// lists them in the order its walk met them, and either one names the one image the old core's record is of, so a texture takes
/// `target_contents` as well and the first listed does not decide. Any other kind is a real hole in
/// the bytes (`texture_unmapped`, `cpu_rewrote_between_reads`, ...) and the texels are not taken over it.
pub(in crate::gpu::native_frame::images) fn saved_kind_ok(kind: Option<&str>, also: &[&str]) -> bool {
    kind.is_none_or(|k| k == GPU_IMAGE_HOLE || also.contains(&k))
}

/// Whether the save names the memory at a texture's base as the contents of a GPU image (`gpu_image_contents`, or
/// `target_contents` for a render target the GPU wrote): the guest bytes there are not what the game's GPU made (the old core
/// renders into its own images and never into guest memory), so whether those bytes would have been DCC compressed is moot: the
/// frame-start contents are the GPU image's, which the save holds as texels (`gpu_image`) or names as the hole it lists
/// (`hole_name_of_save_kind`, `read_before_write`). `texture_dcc` names bytes of memory that are the game's own and carry DCC
/// compression that native does not decode; it is not a second name for the same missing GPU contents.
pub(in crate::gpu::native_frame::images) fn gpu_produced(kind: Option<&str>) -> bool {
    matches!(kind, Some(GPU_IMAGE_HOLE | "target_contents"))
}

/// The save hole kinds at a depth target's base that name its frame-start depth as GPU contents the save could not hold
/// (`save.rs`: `target_depth` for the bound depth target, `gpu_image_contents` for the image the old core holds there).
pub(in crate::gpu::native_frame::images) fn depth_hole_kind(kind: Option<&str>) -> bool {
    matches!(kind, Some(GPU_IMAGE_HOLE | "target_depth"))
}

/// Whether the saved texels are the depth plane of a native depth image of `format`, `width` x `height` and `layers`
/// layers: the old core reads a depth surface as the colour format of its family (R32 float for D32 and D32 with stencil,
/// R16 unorm for D16: `Images::depth_family`), one level, one slice, same extent and layer count, tightly packed at that
/// format's texel size. The texels are the values of the depth plane; HTILE is never decoded (the old core's image is
/// plain). Vulkan `vkCmdCopyBufferToImage` on the depth aspect of D32_SFLOAT (also in D32_SFLOAT_S8_UINT) reads 4 bytes
/// a texel as a float and on D16_UNORM 2 bytes as a unorm, so nothing is converted. Anything else is not taken.
pub fn saved_depth_fits(t: &SavedTexels, format: vk::Format, width: u32, height: u32, layers: u32) -> bool {
    let (class, bytes) = match t.vkformat {
        v if v == vk::Format::R32_SFLOAT.as_raw() => (vk::Format::R32_SFLOAT, 4),
        v if v == vk::Format::R16_UNORM.as_raw() => (vk::Format::R16_UNORM, 2),
        _ => return false,
    };
    vkformat::depth_family(class).contains(&format) && t.depth.max(1) == 1 && t.levels >= 1 && (t.width, t.height) == (width, height) && t.layers >= layers && t.texel_bytes() == Some(bytes)
}

/// The first contents of a texture that has a layout: a texture the GPU wrote (the save names `gpu_image_contents` at its
/// base) takes the texels the save tool read back from the old core's image when they are this image's spec
/// (`saved_texels_fit`: nothing converted, no hole named); else, and for every other texture, what the save proves read
/// from the arena and detiled (`upload_layers`), the holes named, and for saved texels that are not this spec also
/// `gpu_image_saved_spec_differs`. Returns the layers uploaded.
pub(in crate::gpu::native_frame::images) fn first_upload(p: &Plan, layout: &NativeLayout, arena: &dyn Arena, names: &mut BTreeSet<String>, staging: &mut Vec<u8>, regions: &mut Vec<Region>) -> BTreeSet<u32> {
    first_upload_range(p, layout, arena, names, staging, regions).0
}

/// [`first_upload`] and the level range the saved texels filled: every level of the image when the saved image holds all
/// its levels (the saved image is the whole chain), else the view's levels. None when nothing was taken from the save's
/// texels.
pub(in crate::gpu::native_frame::images) fn first_upload_range(p: &Plan, layout: &NativeLayout, arena: &dyn Arena, names: &mut BTreeSet<String>, staging: &mut Vec<u8>, regions: &mut Vec<Region>) -> (BTreeSet<u32>, Option<(u32, u32)>) {
    first_upload_range_masked(p, layout, arena, None, names, staging, regions)
}

/// [`first_upload_range`] for a sparse image (`mask` Some): a layer or level that holds no memory is not read, detiled or staged and names nothing (a
/// read of it gives the device's value for a non-resident region, `residencyNonResidentStrict`); such a layer counts as done (no hole pattern is
/// written under it). With no mask exactly [`first_upload_range`]. Cost: one mask lookup per (layer, level) of the upload.
pub(in crate::gpu::native_frame::images) fn first_upload_range_masked(p: &Plan, layout: &NativeLayout, arena: &dyn Arena, mask: Option<&LevelMask>, names: &mut BTreeSet<String>, staging: &mut Vec<u8>, regions: &mut Vec<Region>) -> (BTreeSet<u32>, Option<(u32, u32)>) {
    first_upload_for_fill(&NoDiag::default(), p, layout, arena, mask, names, staging, regions)
}

#[inline(always)]
pub(in crate::gpu::native_frame::images) fn first_upload_for_fill<D: ImageDiagnostics>(diag: &D, p: &Plan, layout: &NativeLayout,
    arena: &dyn Arena, mask: Option<&LevelMask>, names: &mut BTreeSet<String>, staging: &mut Vec<u8>, regions: &mut Vec<Region>,
) -> (BTreeSet<u32>, Option<(u32, u32)>) {
    let kind = arena.save_hole_at(p.base);
    let uint_route = arena.uint_block_route();
    let color = vkformat::image_aspects(p.format) == vk::ImageAspectFlags::COLOR;
    let kind_ok = match p.made {
        Made::Texture => saved_kind_ok(kind, &["target_contents"]),
        Made::Color => p.dcc_saved && saved_kind_ok(kind, &["target_contents"]),
        Made::Depth => p.dcc_saved && saved_kind_ok(kind, &["target_depth"]),
    };
    let last = p.view.as_ref().map_or(p.levels.saturating_sub(1), |v| v.last_level);
    // (The image of the spec when the save holds one at this base; else the first saved there, which the spec check below names.
    // A depth twin texture judges every record with the depth fit test, as `upload_record` takes it: `saved_texels_fit` refuses a
    // depth format, so the record of the colour class (R32 under D32) placed after another record at the base would be missed.)
    let spec_fits = |t: &SavedTexels| match p.made {
        Made::Depth => saved_depth_fits(t, p.format, p.width, p.height, p.layers),
        _ if depth_twin_plan(p) => depth_twin_fits(p, t, last),
        _ => saved_texels_fit(t, p.format, p.width, p.height, p.layers, p.depth, last) || (uint_route && saved_block_fits(t, p.format, p.width, p.height, p.layers, last)),
    };
    let first = p.view.as_ref().map_or(0, |v| v.base_level);
    // The texels are the frame's start: a buffer write recorded over the memory since is not in them (the layers read from memory
    // below name it).
    let rewritten = layout.slice_size > 0 && arena.gpu_written(GuestRange { base: p.base + p.skip_layers as u64 * layout.slice_size, len: layout.slice_size * (p.layers - p.skip_layers.min(p.layers)) as u64 });
    // A repacked layout (10_10_10_2) never takes a saved record: the record holds the old core's texels as it made them (guest bits as they
    // lie, in the Vulkan format of another reading of the same memory), and "nothing is converted" would put them in the image unrotated.
    // (No saved texels for a multisampled plan: the save names a multisampled image, it does not hold its texels, `gpu_image_msaa_not_saved`.)
    let saved = if color && kind_ok && !rewritten && !layout.repack && p.samples == 1 { arena.gpu_image_where(p.base, &spec_fits).or_else(|| arena.gpu_image(p.base)) } else { None };
    if let Some(r) = saved.and_then(|t| upload_record_for_fill(diag, p, t, first, last, uint_route, mask, staging, regions)) {
        return r;
    }
    // Not saved as GPU contents (or not this spec): what the save proves, read from the arena and detiled.
    let (staged, planned) = (staging.len(), regions.len());
    let mut read_names = BTreeSet::new();
    let done = upload_layers_for_fill(diag, INITIAL_LAYER, p.skip_layers, p.base, p.layers, layout, p.view.as_ref(),
        arena, mask, &mut read_names, staging, regions);
    // The frame-start rule: a surface the device held at the frame's start whose every byte is outside the save (`arena_gap`: no
    // layer was read, no other hole named) and for which the save holds the old core's whole image of this spec (`gimg-<i>`,
    // the device's own contents at the hold that starts the session): the image is made from that record, the way a texture
    // the save names `gpu_image_contents` is, whatever the kind of the surface (texture, colour or depth target, array, volume,
    // block compressed). It reads saved files only. The record counts only while no command of an earlier frame wrote the
    // surface (`Arena::gpu_image_where`) and no buffer write recorded since replaced it (`rewritten`); a surface with a hole of
    // its own (`start_hole`) is not this rule's.
    if color && done.is_empty() && !rewritten && !layout.repack && p.start_hole.is_none() && !read_names.is_empty() && read_names.iter().all(|n| n == hole::ARENA_GAP) {
        if let Some(r) = arena.gpu_image_where(p.base, &spec_fits).and_then(|t| {
            staging.truncate(staged);
            regions.truncate(planned);
            upload_record_for_fill(diag, p, t, first, last, uint_route, mask, staging, regions)
        }) {
            return r;
        }
    }
    names.extend(read_names);
    if saved.is_some() {
        names.insert(name::GPU_IMAGE_SAVED_SPEC_DIFFERS.to_string());
    }
    (done, None)
}

/// A depth upload uses the chosen packed record, or the actual arena bytes.
/// A saved record can replace the arena only when every attempted range is a gap.
pub(in crate::gpu::native_frame::images) fn first_depth_upload<'a>(
    p: &Plan, layout: &NativeLayout, arena: &'a dyn Arena, mask: Option<&LevelMask>, picked: &mut Option<depth_layout::SavedPlane<'a>>,
    priority_checked: bool, caps: TransferCaps, names: &mut BTreeSet<String>, staging: &mut Vec<u8>, regions: &mut Vec<Region>,
) -> Result<(BTreeSet<u32>, Option<(u32, u32)>), &'static str> {
    first_depth_for_fill(&NoDiag::default(), p, layout, arena, mask, picked, priority_checked, caps, names, staging, regions)
}

#[inline(always)]
pub(in crate::gpu::native_frame::images) fn first_depth_for_fill<'a, D: ImageDiagnostics>(diag: &D, p: &Plan, layout: &NativeLayout,
    arena: &'a dyn Arena, mask: Option<&LevelMask>, picked: &mut Option<depth_layout::SavedPlane<'a>>,
    priority_checked: bool, caps: TransferCaps, names: &mut BTreeSet<String>, staging: &mut Vec<u8>, regions: &mut Vec<Region>,
) -> Result<(BTreeSet<u32>, Option<(u32, u32)>), &'static str> {
    let (first, last) = p.view.as_ref().map_or((0, p.levels - 1), |v| (v.base_level, v.last_level));
    // An image held in another format than the guest's depth (covdbz4, `depth_formats`): the arena's guest words are converted to the held
    // texels in the staging below (the 24-bit unorm as a float); the old core's saved texels are not the guest's words in a form this says, so
    // they are not taken for it. A conversion nobody serves is the named stop.
    let conv = p.depth_layout.map_or(DepthConv::Exact, |d| d.conv);
    if let Some(why) = depth_formats::transfer_refusal(conv, false) {
        return Err(why);
    }
    let held = conv.word_mapped();
    if let Some(record) = *picked {
        return upload_record_for_fill(diag, p, record.texels, first, last, false, mask, staging, regions).ok_or(name::TARGET_DEPTH_LAYOUT_CHANGED);
    }
    if p.made == Made::Depth && depth_layout::raw_db_swizzle(layout.sw).is_err() {
        if !held && let Some(record) = depth_layout::select_saved_plane(arena, p, DsPlane::Depth, &|| caps, mask)? {
            *picked = Some(record);
            return upload_record_for_fill(diag, p, record.texels, first, last, false, mask, staging, regions).ok_or(name::TARGET_DEPTH_LAYOUT_CHANGED);
        }
        names.insert(name::TARGET_DEPTH_LAYOUT_CHANGED.to_string());
        return Ok((BTreeSet::new(), None));
    }
    let mut arena_names = BTreeSet::new();
    let done = upload_layers_for_fill(diag, INITIAL_LAYER, p.skip_layers, p.base, p.layers, layout, p.view.as_ref(),
        arena, mask, &mut arena_names, staging, regions);
    if !priority_checked && !held && done.is_empty() && arena_names.len() == 1 && arena_names.contains(hole::ARENA_GAP) && p.depth_layout.is_some() {
        if let Some(record) = depth_layout::select_saved_plane(arena, p, DsPlane::Depth, &|| caps, mask)? {
            *picked = Some(record);
            return upload_record_for_fill(diag, p, record.texels, first, last, false, mask, staging, regions).ok_or(name::TARGET_DEPTH_LAYOUT_CHANGED);
        }
    }
    // The guest's 24-bit words as the held floats, before the range check (a held float is in [0, 1] by its construction).
    if held && !depth_formats::convert_regions(conv, depth_formats::Way::ToHeld, staging, regions) {
        return Err(name::IMAGE_MEMORY_WRITE_NOT_APPLIED);
    }
    wifimg::with_image_evaluation(diag, INITIAL_VALUE, INITIAL_VALUE.prerequisite,
        |evaluation| take_initial_depth_values(evaluation, p.format, caps, staging, regions),
        || take_initial_depth_values(&mut Evaluation::<SealOff>::off(), p.format, caps, staging, regions))?;
    names.extend(arena_names);
    Ok((done, None))
}

#[inline(always)]
fn decide_initial_depth_values<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>,
    format: vk::Format, caps: TransferCaps, staging: &[u8], regions: &[Region],
) -> Result<(), &'static str> {
    // VUID-vkCmdCopyBufferToImage-pRegions-07931 requires each copied depth
    // value to be in [0,1] when unrestricted depth is unavailable.
    if depth_aspect_texel(format) != Some(4) {
        return rdna::decide!(P, evaluation, "image.fill.depth_value.non_float", Ok(()));
    }
    if caps.depth_range_unrestricted {
        return rdna::decide!(P, evaluation, "image.fill.depth_value.unrestricted", Ok(()));
    }
    if regions.iter().any(|r| {
        let end = r.buffer_offset + u64::from(r.width) * u64::from(r.height) * u64::from(r.depth) * 4;
        !depth_layout::depth_floats_in_range(&staging[r.buffer_offset as usize..end as usize])
    }) {
        return rdna::decide!(P, evaluation, "image.fill.depth_value.out_of_range", Err(IMAGE_REFILL_DEPTH_RANGE));
    }
    rdna::decide!(P, evaluation, "image.fill.depth_value.in_range", Ok(()))
}

#[inline(always)]
pub(in crate::gpu::native_frame::images) fn take_initial_depth_values<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>,
    format: vk::Format, caps: TransferCaps, staging: &[u8], regions: &[Region],
) -> Result<(), &'static str> {
    let result = decide_initial_depth_values(evaluation, format, caps, staging, regions);
    rdna::consume_decision!(P, evaluation, "image.fill.depth_value.consume", result)
}

/// Whether the plan is a texture made as the depth twin of its colour format (`depth_twin`): a texture whose format is a depth format.
fn depth_twin_plan(p: &Plan) -> bool {
    p.made == Made::Texture && vkformat::image_aspects(p.format) != vk::ImageAspectFlags::COLOR && p.depth <= 1
}

/// Whether the saved record is the depth plane of a depth twin plan with the levels the view reads (`saved_depth_fits` and a record
/// that reaches `last`): the one test of both the record pick (`first_upload_range`) and the record's upload (`upload_record`).
/// One compare per saved record at image creation; nothing per frame.
fn depth_twin_fits(p: &Plan, t: &SavedTexels, last: u32) -> bool {
    t.levels > last && saved_depth_fits(t, p.format, p.width, p.height, p.layers)
}

/// A saved record of the old core's image taken as the first contents of the plan's image: the levels and layers it holds, by the
/// kind of the image. A depth image takes level 0 of every layer of the saved depth plane (it has one level); a block-compressed
/// image the old core holds as its blocks (`saved_block_fits`) takes every level it has, as does any saved image: when the saved
/// image holds all the levels the plan has, every level is uploaded, so no view of this image reads a level nothing filled, else
/// the view's levels. Returns the layers uploaded and the level range, None when the record is not this plan's spec.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(in crate::gpu::native_frame::images) fn upload_record_for_fill<D: ImageDiagnostics>(diag: &D, p: &Plan, t: &SavedTexels, first: u32, last: u32,
    uint_route: bool, mask: Option<&LevelMask>, staging: &mut Vec<u8>, regions: &mut Vec<Region>,
) -> Option<(BTreeSet<u32>, Option<(u32, u32)>)> {
    depth_layout::depth_restore::with_depth_evaluation(diag, INITIAL_LAYER, (staging, regions),
        |evaluation, (staging, regions)| take_saved_initial(evaluation, p, t, first, last, uint_route, mask, staging, regions),
        |evaluation, (staging, regions)| take_saved_initial(evaluation, p, t, first, last, uint_route, mask, staging, regions))
}

#[inline(always)]
fn take_saved_initial<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, p: &Plan, t: &SavedTexels, first: u32, last: u32,
    uint_route: bool, mask: Option<&LevelMask>, staging: &mut Vec<u8>, regions: &mut Vec<Region>,
) -> Option<(BTreeSet<u32>, Option<(u32, u32)>)> {
    let used = decide_saved_initial(evaluation, p, t, first, last, uint_route, mask, staging, regions);
    rdna::consume_decision!(P, evaluation, "image.fill.saved_source.consume", used)
}

#[inline(always)]
fn decide_saved_initial<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, p: &Plan, t: &SavedTexels, first: u32, last: u32,
    uint_route: bool, mask: Option<&LevelMask>, staging: &mut Vec<u8>, regions: &mut Vec<Region>,
) -> Option<(BTreeSet<u32>, Option<(u32, u32)>)> {
    // A depth image takes level 0 of every layer of the saved depth plane (it has one level).
    if p.made == Made::Depth {
        if !saved_depth_fits(t, p.format, p.width, p.height, p.layers) {
            return rdna::decide!(P, evaluation, "image.fill.saved_source.depth_mismatch", None);
        }
        upload_saved_layers_in(t, 0..=0, p.skip_layers..p.layers, mask, staging, regions);
        return rdna::decide!(P, evaluation, "image.fill.saved_source.depth", Some(((0..p.layers).collect(), Some((0, 0)))));
    }
    // A texture made as the depth twin of its colour format (`depth_twin`) takes the saved texels of its levels as a depth image
    // does: the same bytes, copied through the depth aspect (`saved_depth_fits`); every level the plan has when the saved image
    // holds them all, else the view's.
    if depth_twin_plan(p) && depth_twin_fits(p, t, last) {
        let range = if t.levels >= p.levels { (0, p.levels.saturating_sub(1)) } else { (first, last) };
        // (Only the layers the plan has, past the layers an older image supplies: a record of more layers is a prefix.)
        upload_saved_layers_in(t, range.0..=range.1, p.skip_layers..p.layers, mask, staging, regions);
        return rdna::decide!(P, evaluation, "image.fill.saved_source.depth_twin", Some(((0..p.layers).collect(), Some(range))));
    }
    // A block-compressed image the old core holds as its blocks (`saved_block_fits`): every level it has, as for any saved image.
    if uint_route && p.made == Made::Texture && saved_block_fits(t, p.format, p.width, p.height, p.layers, last) {
        let whole = saved_block_fits(t, p.format, p.width, p.height, p.layers, p.levels.saturating_sub(1));
        let range = if whole { (0, p.levels.saturating_sub(1)) } else { (first, last) };
        upload_saved_blocks_in(t, p.width, p.height, range.0..=range.1, mask, staging, regions);
        return rdna::decide!(P, evaluation, "image.fill.saved_source.blocks", Some(((0..p.layers).collect(), Some(range))));
    }
    if saved_texels_fit(t, p.format, p.width, p.height, p.layers, p.depth, last) {
        let whole = saved_texels_fit(t, p.format, p.width, p.height, p.layers, p.depth, p.levels.saturating_sub(1));
        let range = if whole { (0, p.levels.saturating_sub(1)) } else { (first, last) };
        upload_saved_layers_in(t, range.0..=range.1, p.skip_layers..p.layers, mask, staging, regions);
        return rdna::decide!(P, evaluation, "image.fill.saved_source.color", Some(((0..p.layers).collect(), Some(range))));
    }
    rdna::decide!(P, evaluation, "image.fill.saved_source.unsuitable", None)
}

/// The first contents of a texture's layers: what the save proves, read from the arena and detiled; the holes named.
/// With a view interval only [lo, hi) of each layer is looked up and read, and only the view's mips are detiled
/// (the rest of the slice buffer stays zero and is never read). Returns the layers that were uploaded.
pub fn upload_layers(base: u64, layers: u32, layout: &NativeLayout, view: Option<&ViewFill>, arena: &dyn Arena, names: &mut BTreeSet<String>, staging: &mut Vec<u8>, regions: &mut Vec<Region>) -> BTreeSet<u32> {
    upload_layers_from(0, base, layers, layout, view, arena, names, staging, regions)
}

/// The copies that make the layers of a LINEAR image that `done` lacks from the device's copy of their memory, when the GPU wrote
/// bytes there (the arena refused to read them): one `vkCmdCopyBufferToImage` per layer. Vulkan, `VkBufferImageCopy`:
/// "bufferRowLength and bufferImageHeight specify in texels a subregion of a larger two- or three-dimensional image in buffer
/// memory"; a linear surface is rows of `pitch` elements, `slice_size` bytes a layer, so the copy of a layer reads its rows
/// as they lie (no address swizzle in between). `bufferOffset` must be a multiple of the texel size and of 4. None unless every
/// missing layer can be copied (a 2D surface of one level, mapped, with no save hole in it). A block-compressed surface is copied too:
/// its layout counts blocks (`pitch` blocks a row), the copy's row length is in texels (`pitch * 4`: "bufferRowLength must be a multiple of
/// the compressed texel block width"), and `bufferOffset` is a multiple of the block size (`texel` here is the block's bytes).
pub(in crate::gpu::native_frame::images) fn linear_device_copies(arena: &dyn Arena, p: &Plan, layout: &NativeLayout, done: &BTreeSet<u32>) -> Option<Vec<(u32, BufRef, vk::BufferImageCopy)>> {
    linear_copies(arena, p.base, p.layers, p.format, p.depth > 1 || p.made == Made::Depth, layout, done)
}

/// [`linear_device_copies`] on the plan's facts: `not_2d_colour` for a volume or a depth image.
pub(in crate::gpu::native_frame::images) fn linear_copies(arena: &dyn Arena, base: u64, layers: u32, format: vk::Format, not_2d_colour: bool, layout: &NativeLayout, done: &BTreeSet<u32>) -> Option<Vec<(u32, BufRef, vk::BufferImageCopy)>> {
    // A repacked layout (10_10_10_2) is not a copy of the guest's rows: the texels are rotated on the way in (`image_repack_device_unmapped`).
    if !layout.linear || layout.mips.len() != 1 || layout.thick.is_some() || layout.repack || not_2d_colour {
        return None;
    }
    let m = &layout.mips[0];
    // A block format's layout is in blocks (`m.width` blocks of the `texel_w` texels), a plain one's in texels: the row length is in texels.
    let row_length = if is_compressed(format) {
        if m.width != m.texel_w.div_ceil(4) || m.height != m.texel_h.div_ceil(4) {
            return None;
        }
        m.pitch.checked_mul(4)?
    } else {
        m.pitch
    };
    let texel = 1u64 << layout.elem_log2;
    let mut out = Vec::new();
    for layer in (0..layers).filter(|l| !done.contains(l)) {
        let range = GuestRange { base: base + layer as u64 * layout.slice_size, len: layout.slice_size };
        if arena.save_hole(range).is_some() || !arena.gpu_written(range) {
            return None;
        }
        let b = arena.locate(range).ok()?;
        if b.offset % texel != 0 || b.offset % 4 != 0 {
            return None;
        }
        let copy = vk::BufferImageCopy::default()
            .buffer_offset(b.offset)
            .buffer_row_length(row_length)
            .buffer_image_height(0)
            .image_subresource(vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, base_array_layer: layer, layer_count: 1 })
            .image_extent(vk::Extent3D { width: m.texel_w, height: m.texel_h, depth: 1 });
        out.push((layer, b, copy));
    }
    Some(out)
}

/// One layer of an image over GPU-written memory, ready for the device detiler: its source in the arena and, for each mip of the view,
/// the region to copy and the kernel's words.
#[derive(Debug)]
pub(in crate::gpu::native_frame::images) struct DeviceLayer {
    pub(in crate::gpu::native_frame::images) layer: u32,
    pub(in crate::gpu::native_frame::images) src: BufRef,
    /// The first byte of the layer the kernel may read (the view's interval; the layer's byte 0 is `lo` before `src.offset`).
    pub(in crate::gpu::native_frame::images) lo: u64,
    pub(in crate::gpu::native_frame::images) mips: Vec<(Region, [u32; 28])>,
}

/// The plan of [`DeviceLayer`] for `layer`, or the name of the reason the device rule cannot serve it: the layer's bytes (the view's
/// interval, as the CPU path reads) are not on the device in one buffer, the layout is past the kernel's arithmetic (`device_words`), the
/// layer's address is not a multiple of 4 (the kernel loads dwords), or a part of it is non-resident. Nothing is converted.
pub(in crate::gpu::native_frame::images) fn device_layer(arena: &dyn Arena, base: u64, layout: &NativeLayout, view: Option<&ViewFill>, layer: u32) -> Result<DeviceLayer, &'static str> {
    let (lo, hi, mips) = match view {
        Some(v) => (v.lo, v.hi, v.base_level as usize..v.last_level as usize + 1),
        None => (0, layout.slice_size, 0..layout.mips.len()),
    };
    // A 10_10_10_2 layer (`layout.repack`) has the kernel's rotate bit in its words (`device_words`: `DETILE_NATIVE_ROTATE`, the device twin of
    // the CPU's `repack_texel`), so the same pass serves it; a repacked layout the words cannot take is `IMAGE_GPU_WRITTEN_RANGE` below.
    let range = GuestRange { base: base + layer as u64 * layout.slice_size + lo, len: hi - lo };
    if arena.non_resident(range) {
        return Err(name::IMAGE_GPU_WRITTEN_NONRESIDENT);
    }
    let src = arena.locate(range).map_err(|_| name::IMAGE_GPU_WRITTEN_RANGE)?;
    if src.offset.wrapping_sub(lo) % 4 != 0 {
        return Err(name::IMAGE_GPU_WRITTEN_RANGE);
    }
    let mut out = Vec::new();
    for mip in mips {
        let m = layout.mips.get(mip).ok_or(name::IMAGE_GPU_WRITTEN_RANGE)?;
        let words = layout.device_words(mip, layer, lo, hi).ok_or(name::IMAGE_GPU_WRITTEN_RANGE)?;
        let depth = layout.thick.as_ref().map_or(1, |t| t.mip_depth[mip]);
        out.push((Region { mip: mip as u32, layer, buffer_offset: 0, width: m.texel_w, height: m.texel_h, depth }, words));
    }
    Ok(DeviceLayer { layer, src, lo, mips: out })
}

/// The layers of `first..layers` of `done` whose guest range (the view's levels, else the whole slice) the arena names non-resident: the layers the
/// upload read as the device's value for a non-resident region (`Layer::DeviceValue`, `prt_nonresident_device_value`), as runs `[first, end)`
/// (`ledger::runs_of`). A layer that is not in `done` was not read and is no mark (it carries its own name). Empty when no byte of the image's layers is
/// non-resident (one range test), so an image with no non-resident byte pays one binary search and keeps every cell it has today. Cost: one binary
/// search a layer of an image that has such a byte, once per image made.
pub fn device_value_layers(first: u32, base: u64, layers: u32, layout: &NativeLayout, view: Option<&ViewFill>, done: &BTreeSet<u32>, arena: &dyn Arena) -> Vec<(u32, u32)> {
    let whole = GuestRange { base: base + first as u64 * layout.slice_size, len: layout.slice_size.saturating_mul(layers.saturating_sub(first) as u64) };
    if whole.len == 0 || !arena.non_resident(whole) {
        return Vec::new();
    }
    let (lo, hi) = view.map_or((0, layout.slice_size), |v| (v.lo, v.hi));
    crate::gpu::native_frame::images::ledger::runs_of((first..layers).filter(|l| done.contains(l) && arena.non_resident(GuestRange { base: base + *l as u64 * layout.slice_size + lo, len: hi - lo })))
}

/// [`upload_layers`] for the layers from `first` on: the layers before it are counted done and nothing is read for them (a
/// copy of an older image overwrites them, `NativeImages::grow`).
#[allow(clippy::too_many_arguments)]
pub fn upload_layers_from(first: u32, base: u64, layers: u32, layout: &NativeLayout, view: Option<&ViewFill>, arena: &dyn Arena, names: &mut BTreeSet<String>, staging: &mut Vec<u8>, regions: &mut Vec<Region>) -> BTreeSet<u32> {
    upload_layers_masked(first, base, layers, layout, view, arena, None, names, staging, regions)
}

/// [`upload_layers_from`] for a sparse image (`mask` Some): a layer none of whose levels (of the view's) holds memory is done without a read and
/// without a name; in any other layer only the levels that hold memory are detiled, and a non-resident span in it is not a name (its bytes are
/// dropped by the device, `residencyNonResidentStrict`: "writes ... are discarded"). With no mask exactly [`upload_layers_from`].
#[allow(clippy::too_many_arguments)]
pub fn upload_layers_masked(first: u32, base: u64, layers: u32, layout: &NativeLayout, view: Option<&ViewFill>, arena: &dyn Arena, mask: Option<&LevelMask>, names: &mut BTreeSet<String>, staging: &mut Vec<u8>, regions: &mut Vec<Region>) -> BTreeSet<u32> {
    upload_layers_for_fill(&NoDiag::default(), INITIAL_LAYER, first, base, layers, layout, view,
        arena, mask, names, staging, regions)
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(in crate::gpu::native_frame::images) fn upload_layers_for_fill<D: ImageDiagnostics>(diag: &D, row: RowKey<'static>, first: u32, base: u64, layers: u32,
    layout: &NativeLayout, view: Option<&ViewFill>, arena: &dyn Arena, mask: Option<&LevelMask>,
    names: &mut BTreeSet<String>, staging: &mut Vec<u8>, regions: &mut Vec<Region>,
) -> BTreeSet<u32> {
    let mut done: BTreeSet<u32> = (0..first.min(layers)).collect();
    let (lo, hi, mips) = match view {
        Some(v) => (v.lo, v.hi, v.base_level as usize..v.last_level as usize + 1),
        None => (0, layout.slice_size, 0..layout.mips.len()),
    };
    for layer in first..layers {
        let start = base + layer as u64 * layout.slice_size;
        if mask.is_some_and(|m| !m.layer_any(layer, mips.start as u32, (mips.end as u32).saturating_sub(1))) {
            done.insert(layer);
            continue;
        }
        let limits = (lo, hi, mips.clone());
        let result = depth_layout::depth_restore::with_depth_evaluation(diag, row, (&mut *staging, &mut *regions),
            |evaluation, (staging, regions)| take_initial_layer(evaluation, row, base, start, layer, limits.clone(),
                layout, arena, mask, staging, regions),
            |evaluation, (staging, regions)| take_initial_layer(evaluation, row, base, start, layer, limits.clone(),
                layout, arena, mask, staging, regions));
        match result {
            Ok(()) => { done.insert(layer); }
            Err(why) => { names.insert(why); }
        }
    }
    done
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn take_initial_layer<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, row: RowKey<'static>, base: u64, start: u64, layer: u32,
    limits: (u64, u64, std::ops::Range<usize>), layout: &NativeLayout, arena: &dyn Arena, mask: Option<&LevelMask>,
    staging: &mut Vec<u8>, regions: &mut Vec<Region>,
) -> Result<(), String> {
    let result = decide_initial_layer(evaluation, base, start, layer, limits, layout, arena, mask, staging, regions);
    // A saved image may replace an all-gap initial upload. Do not publish its
    // arena-gap candidates as adopted source decisions.
    if P::SEALED_EVALUATION && row == INITIAL_LAYER && result.as_ref().err().is_some_and(|why| why == hole::ARENA_GAP) {
        return result;
    }
    rdna::consume_decision!(P, evaluation, "image.fill.layer_source.consume", result)
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn decide_initial_layer<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, base: u64, start: u64, layer: u32,
    (lo, hi, mips): (u64, u64, std::ops::Range<usize>), layout: &NativeLayout, arena: &dyn Arena, mask: Option<&LevelMask>,
    staging: &mut Vec<u8>, regions: &mut Vec<Region>,
) -> Result<(), String> {
    // A hole at the T# base can lie below a partial mip read.
    if layer == 0 && lo > 0 && let Some(kind) = arena.save_hole_at(base) {
        return rdna::decide!(P, evaluation, "image.fill.layer_source.base_hole", Err(hole_name_of_save_kind(kind)));
    }
    let range = GuestRange { base: start + lo, len: hi - lo };
    if let Some(kind) = arena.save_hole(range) {
        return rdna::decide!(P, evaluation, "image.fill.layer_source.span_hole", Err(hole_name_of_save_kind(kind)));
    }
    // Vulkan residencyNonResidentStrict: non-resident reads behave "as if
    // the resource was populated with 0". Arena::read_texture supplies this.
    let mut bytes = vec![0u8; layout.slice_size as usize];
    if let Err(why) = arena.read_texture(range, &mut bytes[lo as usize..hi as usize]) {
        return rdna::decide!(P, evaluation, "image.fill.layer_source.read_refused", Err(why.to_string()));
    }
    if let Some(ms) = &layout.msaa {
        // A multisampled surface: every fragment plane of the layer, one region (`detile_slice_msaa`).
        detile_slice_msaa(ms, &bytes, layer, staging, regions);
    } else if let Some(thick) = &layout.thick {
        // A volume has one region per mip, containing only the mip's logical slices.
        for mip in mips.clone() {
            let m = &layout.mips[mip];
            let depth = thick.mip_depth[mip];
            let at = staging.len().next_multiple_of(STAGE_ALIGN);
            staging.resize(at + m.texel_w as usize * m.texel_h as usize * depth as usize * (1usize << layout.elem_log2), 0);
            layout.detile_volume_mip_into(&bytes, mip, &mut staging[at..]);
            regions.push(Region { mip: mip as u32, layer, buffer_offset: at as u64, width: m.texel_w, height: m.texel_h, depth });
        }
    } else {
        detile_slice_levels(layout, &bytes, layer, mips.clone().filter(|m| keeps(mask, layer, *m as u32)), staging, regions);
    }
    rdna::decide!(P, evaluation, "image.fill.layer_source.staged", Ok(()))
}

// ---------------------------------------------------------------------------------------------
// Which transfer gives a stale cell the bytes of a newer home (R18 step 3; asked by `ledger::reshape_refusal` where a read of another shape's bytes is refused, steps 2 to 4 make the transfer)
// ---------------------------------------------------------------------------------------------

/// The name a refill of a 32-bit float depth cell is refused by when the device lacks `VK_EXT_depth_range_unrestricted`: Vulkan,
/// "Copying Data Between Buffers and Images": "If any region accesses a depth aspect in dstImage and the VK_EXT_depth_range_unrestricted
/// extension is not enabled, values copied from srcBuffer outside of the range [0,1] will be written as poison". The bytes of a
/// float depth plane are not known on the CPU (nothing reads GPU memory to decide), so none is proven to lie in [0,1].
pub(in crate::gpu::native_frame::images) const IMAGE_REFILL_DEPTH_RANGE: &str = "image_refill_depth_range";
/// A depth packing `depth_aspect_texel` does not take (a 24-bit one): no buffer copy of its plane is defined here.
pub(in crate::gpu::native_frame::images) const IMAGE_REFILL_DEPTH_PACKING: &str = "image_refill_depth_packing";

/// What the device gives the transfers: `VK_KHR_maintenance8` (depth-stencil aspects size-compatible with single-component colour
/// formats for bitwise copies), and `VK_EXT_depth_range_unrestricted`.
#[derive(Clone, Copy, Debug, Default)]
pub(in crate::gpu::native_frame::images) struct TransferCaps {
    pub(in crate::gpu::native_frame::images) maintenance8: bool,
    pub(in crate::gpu::native_frame::images) depth_range_unrestricted: bool,
    /// The engine's multisample store and load kernels exist (`msaaimg::available`, built on this device): a multisampled colour image that
    /// was made with `STORAGE` usage (`Entry::msaa_storage`, "VUID-VkImageCreateInfo-usage-00968": a storage image of more than one sample
    /// needs `shaderStorageImageMultisample`) is then refilled one fragment plane at a time and stored (`refill_msaa`). Not offered: a
    /// multisampled cell keeps `IMAGE_MSAA_COPY`.
    pub(in crate::gpu::native_frame::images) msaa_kernels: bool,
    /// What the device gives the multisample routes (`msaaroute`): the depth copy of maintenance8 and the sample counts of the scratch images, as reported.
    pub(in crate::gpu::native_frame::images) msaa_route: crate::gpu::native_frame::images::msaaroute::MsaaCaps,
}

impl TransferCaps {
    /// What a device that reports `depth_range_unrestricted` (`VK_EXT_depth_range_unrestricted` enabled) offers the transfers. Nothing is
    /// keyed to a card, a vendor or a driver: only the report. `VK_KHR_maintenance8` is not enabled by the device, so it is not offered
    /// (the fallback is the buffer route of `ViaArena`).
    pub(in crate::gpu::native_frame::images) fn of_device(depth_range_unrestricted: bool) -> TransferCaps {
        TransferCaps { maintenance8: false, depth_range_unrestricted, msaa_kernels: false, msaa_route: crate::gpu::native_frame::images::msaaroute::MsaaCaps::default() }
    }
}

/// How the newest bytes of one cell reach another cell of the same guest span.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_frame::images) enum Transfer {
    /// `vkCmdCopyImage` between the two cells, outside a rendering instance (Vulkan, "Copying Data Between Images": the formats must be
    /// size-compatible; the levels "need not have the same index"). Same addressing: the bytes of the guest span are in the same places.
    Direct,
    /// The newer cell is written back to the arena (the `guestsync` path) and the stale cell is refilled from it (the `gpudetile` path:
    /// the detile kernel and `vkCmdCopyBufferToImage`). Bytes move, nothing is converted.
    ViaArena,
    /// No defined transfer: the reader is refused by this name.
    Refuse(&'static str),
}

/// Whether two layouts put the bytes of a guest span in the same places: the same swizzle mode, level and layer extents, and the same
/// element size, compressed or not. (A copy between them then moves bytes as the guest memory has them.)
pub(in crate::gpu::native_frame::images) fn same_addressing(a: &Family, b: &Family) -> bool {
    let same_block = match (format_table::color(a.format), format_table::color(b.format)) {
        (Some(a), Some(b)) => a.block == b.block,
        (None, None) => a.format == b.format && matches!(a.format,
            vk::Format::D16_UNORM | vk::Format::D32_SFLOAT | vk::Format::D32_SFLOAT_S8_UINT | vk::Format::S8_UINT),
        (Some(c), None) => colour_matches_depth(c, b.format),
        (None, Some(c)) => colour_matches_depth(c, a.format),
    };
    same_block && a.repack == b.repack
        && a.sw_mode == b.sw_mode
        && a.samples == b.samples
        && (a.width, a.height, a.levels, a.volume_depth) == (b.width, b.height, b.levels, b.volume_depth)
}

fn colour_matches_depth(color: format_table::Color, depth: vk::Format) -> bool {
    // The whole combined D/S image has no single guest element. The
    // separately proved plane copy uses only the aspect being moved.
    !vkformat::has_stencil(depth) && !color.compressed()
        && format_table::guest_depth_bytes(depth) == Some(color.block.bytes)
}

/// Vulkan, "Size Compatibility": colour formats with the same texel block size are size-compatible as long as neither or both are alpha
/// formats (`A8_UNORM`); an image of one block extent is represented in another at the ratio of the extents; and, "Each depth/stencil format
/// is only compatible with itself" except the maintenance8 list: 32-bit depth with `R32_{SFLOAT,SINT,UINT}`, 16-bit depth with
/// `R16_{SFLOAT,UNORM,SNORM,UINT,SINT}`. Block extents here are 4x4 for every compressed format the engine makes and 1x1 for the rest.
pub(in crate::gpu::native_frame::images) fn size_compatible(a: vk::Format, b: vk::Format, caps: TransferCaps) -> bool {
    let (da, db) = (vkformat::is_depth_stencil(a), vkformat::is_depth_stencil(b));
    match (da, db) {
        (true, true) => a == b,
        (false, false) => format_table::color(a).zip(format_table::color(b)).is_some_and(|(a, b)| a.block == b.block),
        (true, false) | (false, true) => {
            let (depth, colour) = if da { (a, b) } else { (b, a) };
            caps.maintenance8 && !vkformat::has_stencil(depth)
                && match depth_aspect_texel(depth) {
                    Some(4) => matches!(colour, vk::Format::R32_SFLOAT | vk::Format::R32_SINT | vk::Format::R32_UINT),
                    Some(2) => matches!(colour, vk::Format::R16_SFLOAT | vk::Format::R16_UNORM | vk::Format::R16_SNORM | vk::Format::R16_UINT | vk::Format::R16_SINT),
                    _ => false,
                }
        }
    }
}

/// The transfer that gives a cell of `dst` (format and shape) the newest bytes, which a cell of `src` holds. Direct only where the two
/// share addressing and their formats are size-compatible; else through the arena, and a refill of a depth cell is refused where Vulkan
/// leaves the copied values undefined (`IMAGE_REFILL_DEPTH_RANGE`) or no packing is defined (`IMAGE_REFILL_DEPTH_PACKING`). Cost: a few
/// comparisons, once per stale cell read.
pub(in crate::gpu::native_frame::images) fn transfer_between(src: &Family, dst: &Family, caps: TransferCaps) -> Transfer {
    // Vulkan, `vkCmdCopyImage`: "If any region accesses a depth aspect in dstImage and the VK_EXT_depth_range_unrestricted extension is not
    // enabled, values copied from srcImage outside of the range [0,1] will be written as poison to the destination image." A colour image
    // (`R32_*`, size-compatible with a 32-bit depth aspect by maintenance8) holds any bits: its copy into a 32-bit depth image is the same
    // refusal the buffer route has. A depth source holds only [0,1] in a depth image of a device without the extension, so its copy stays Direct.
    if !caps.depth_range_unrestricted && !vkformat::is_depth_stencil(src.format) && vkformat::is_depth_stencil(dst.format)
        && depth_aspect_texel(dst.format) == Some(4) && same_addressing(src, dst) && size_compatible(src.format, dst.format, caps)
    {
        return Transfer::Refuse(IMAGE_REFILL_DEPTH_RANGE);
    }
    if same_addressing(src, dst) && size_compatible(src.format, dst.format, caps) {
        return Transfer::Direct;
    }
    // A repacked 10_10_10_2 image holds its texels rotated: a copy to or from an image that is not repacked would move other bits, and the
    // write back to the arena (the kernels move bytes) would put the rotated bits in the guest's memory. Refused by name.
    if src.repack || dst.repack {
        return Transfer::Refuse(name::IMAGE_REPACK_TRANSFER);
    }
    // Through the arena a stale cell is refilled by buffer-to-image copies of one-sample images; a multisampled cell (either side) has only the
    // direct copy of an image of its own shape (Vulkan VUID-vkCmdCopyImage-srcImage-00136: both images have one sample count).
    if src.samples > 1 || dst.samples > 1 {
        return Transfer::Refuse(name::IMAGE_MSAA_COPY);
    }
    if vkformat::is_depth_stencil(dst.format) {
        return match depth_aspect_texel(dst.format) {
            None => Transfer::Refuse(IMAGE_REFILL_DEPTH_PACKING),
            Some(4) if !caps.depth_range_unrestricted => Transfer::Refuse(IMAGE_REFILL_DEPTH_RANGE),
            // 16-bit unorm depth lies in [0,1] whatever the bits: the copy cannot write poison.
            Some(_) => Transfer::ViaArena,
        };
    }
    Transfer::ViaArena
}
