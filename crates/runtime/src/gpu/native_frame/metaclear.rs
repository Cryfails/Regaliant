//! Whole-image clears the command stream asks for through a surface's metadata.
//!
//! A dispatch the dataflow proved (`fillproof.rs`) fills a range of memory with one word of its own user data. When
//! that memory is the DCC (colour) or HTILE (depth) metadata of a target, the word is what the game asked the card to
//! treat the whole image as: a clear to a known value. Native does not use DCC or HTILE. It reads the value the word
//! means and issues the Vulkan clear of its own image; nothing here decodes a block or keeps AMD metadata.
//!
//! Sources, all AMD-authored open code:
//! - DCC clear codes: Mesa 23.0.0 `si_pipe.h` (`DCC_CODE(x)` is `x` in all four bytes; `GFX8_DCC_CLEAR_0000` 0x00,
//!   `_0001` 0x40, `_1110` 0x80, `_1111` 0xC0, `_REG` 0x20, `GFX9_DCC_CLEAR_SINGLE` 0x10, `DCC_UNCOMPRESSED` 0xFF) and
//!   PAL `gfx9MaskRam.h` (`Gfx9DccClearColor`: 0x20 comp-to-reg, 0x10 gfx10 comp-to-single, 0xFF invalid), PAL
//!   `gfx9MaskRam.cpp` (the codes picked for colours 0000, 0001, 1110, 1111).
//! - What "1" means for a format: Mesa 23.0.0 `si_clear.c` `vi_get_fast_clear_parameters` (a normalized or float
//!   channel is 1.0, an unsigned integer channel its maximum, a signed integer channel the maximum of size minus one
//!   bits). On a chip from Raven2 on the codes need not match the clear registers (`si_clear.c:276` comment); the code
//!   alone carries its value.
//! - 0x10 (comp-to-single) writes the colour into the first pixel of each block in the image data: it needs a read per
//!   block and stays refused.
//! - HTILE fast-clear word: PAL `Gfx9Htile::GetClearValue` (`gfx9MaskRam.cpp`), Mesa `si_clear.c` (the same
//!   words; ZMask = SMem = 0, stencil results 0xF in the layout with stencil).
//! - Metadata size: addrlib `Gfx10Lib::HwlComputeDccInfo`, `HwlComputeHtileInfo`, `GetMetaBlkSize` (2D, one mip, one
//!   sample, pipe aligned, the console's pipe input `detile::GAME_PIPES`). The game's own sizes are the oracles
//!   (`tests`): HTILE 1024x512 = 0x8000, HTILE 3840x2160 = 0xa0000, DCC 3840x2160 RGBA16F = 0x48000.

use ash::vk;

use super::metapattern;

use super::{
    compute::GuestRange,
    issue::seam::{BufRef, RecordedFill, Recorder, Use},
    resource::{
        Access, Backing, ClearValue, Content, ContentState, Coverage, CpuWriteHistory, Dependency,
        Evidence, Operation, Phase, Producer, QueueOrder, RecordedWrite, Region, Resource, ResourceHistory, ResourceVersion,
        Store, VersionId, Timeline, ViewDecision, WriteCursor, WriteDeclaration, checked_end,
    },
};

/// Materialize a proven clear in its original format. When the consumer
/// wants another compatible view, use the image that this command writes.
/// A rectangular clear needs a render-area clear and comes through the
/// attachment recorder. This transfer command covers whole subresources.
pub(crate) fn record_color_materialization(
    rec: &mut dyn Recorder,
    destination: Region,
    clear: ClearValue,
) -> Result<Store, &'static str> {
    record_color_in(rec, destination, clear, None)
}

pub(super) fn record_color_in(
    rec: &mut dyn Recorder, destination: Region, clear: ClearValue,
    recording: Option<(vk::CommandBuffer, u64)>,
) -> Result<Store, &'static str> {
    checked_end(destination.bytes)?;
    let (Resource::Image { surface, span, .. }, ClearValue::Color { format, words }) = (destination.resource, clear)
    else { return Err(name::CLEAR_WORD_UNPROVEN); };
    if surface.format != format || surface.aspect != vk::ImageAspectFlags::COLOR
        || !surface.image_aspect.contains(vk::ImageAspectFlags::COLOR)
        || super::images::format_table::color(format).is_none_or(|color| color.compressed())
    {
        return Err(name::CLEAR_WORD_UNPROVEN);
    }
    if span.base != surface.base || span.lo != span.hi || span.count == 0
        || span.first.checked_add(span.count).is_none() || surface.image == vk::Image::null()
        || destination.rect.is_some() || destination.z.is_some() || destination.samples.is_some()
    {
        return Err(name::EXTENT_UNPROVEN);
    }
    rec.image_use(surface.image, surface.aspect, Use::TransferDst);
    let cmd = rec.cmd();
    if let Some(why) = rec.failed() {
        return Err(why);
    }
    if cmd == vk::CommandBuffer::null() {
        return Err("resource_clear_recording_unavailable");
    }
    if recording.is_some_and(|expected| expected != (cmd, rec.recording())) {
        return Err("write_recording_changed");
    }
    let range = vk::ImageSubresourceRange {
        aspect_mask: surface.aspect,
        base_mip_level: span.lo,
        level_count: 1,
        base_array_layer: span.first,
        layer_count: span.count,
    };
    rec.clear_color_image(cmd, surface.image, range, vk::ClearColorValue { uint32: words });
    if let Some(why) = rec.failed() {
        return Err(why);
    }
    Ok(Store { region: destination, overwrite: Coverage::Whole, content: Content::Clear(clear), origin: None })
}

/// Keep a logical colour from an issued native clear or image write. A
/// metadata fill can never pass as an image producer. A different view of
/// the same native image can consume the image, but clear words stay typed
/// in the producer's format.
pub(super) fn recorded_color(request: Region, store: &Store) -> Result<Content, &'static str> {
    let Resource::Image { id, surface, span } = request.resource else { return Err(name::DCC_COMP_TO_SINGLE); };
    let Resource::Image { id: written, surface: source, span: covered } = store.region.resource else {
        return Err(name::DCC_COMP_TO_SINGLE);
    };
    if id != written || surface.image != source.image || surface.format != source.format || span != covered
        || surface.aspect != vk::ImageAspectFlags::COLOR || surface.aspect != source.aspect
        || request.bytes != store.region.bytes || request.rect != store.region.rect
        || request.z != store.region.z || request.samples != store.region.samples
    {
        return Err(name::DCC_COMP_TO_SINGLE);
    }
    match classify_store(store.region, store, store.origin.as_slice())? {
        content @ (Content::Native | Content::Clear(ClearValue::Color { .. })) => Ok(content),
        _ => Err(name::DCC_COMP_TO_SINGLE),
    }
}

/// Build declarations before issue using the actual buffer binding. The
/// recorder must reserve and record each destination through WriteClaims.
pub(crate) fn metadata_write(
    op: Operation,
    output: u32,
    usage: Use,
    bytes: GuestRange,
    buffer: BufRef,
    overwrite: Coverage,
) -> Result<WriteDeclaration, &'static str> {
    let declaration = WriteDeclaration {
        op, output, usage,
        reach: Region { resource: Resource::Metadata(buffer), bytes, rect: None, z: None, samples: None },
        load: Coverage::None,
        overwrite,
    };
    declaration.validate()?;
    Ok(declaration)
}

/// A byte interval clipped from an issued binding, never looked up again
/// by guest address alone. Used for metadata receipts and completed reads.
fn byte_binding(region: Region, bytes: GuestRange) -> Result<BufRef, &'static str> {
    let (Resource::Buffer(buffer) | Resource::Metadata(buffer)) = region.resource else {
        return Err("resource_byte_destination_unproven");
    };
    let end = checked_end(region.bytes)?;
    if bytes.base < region.bytes.base || checked_end(bytes)? > end
        || buffer.buffer == vk::Buffer::null() || buffer.len < region.bytes.len
        || buffer.offset.checked_add(buffer.len).is_none()
        || region.rect.is_some() || region.z.is_some() || region.samples.is_some()
    {
        return Err("resource_byte_destination_unproven");
    }
    Ok(BufRef { offset: buffer.offset + (bytes.base - region.bytes.base), len: bytes.len, ..buffer })
}

/// A's immutable GPU byte version captured while attributing the reader.
/// The version and command are retained even when diagnostics roll over.
pub(crate) struct ByteResult {
    version: VersionId,
    declaration: WriteDeclaration,
    region: Region,
    backing: Backing,
    buffer: BufRef,
}

pub(crate) struct CompletedByteResult<'a> {
    result: &'a ByteResult,
    backing: Backing,
    reader: Access,
}

impl ByteResult {
    pub(crate) fn capture(
        version: &ResourceVersion,
        expected: WriteDeclaration,
        bytes: GuestRange,
    ) -> Result<Self, &'static str> {
        let Producer::Gpu { write, .. } = &version.producer else {
            return Err("resource_byte_producer_missing");
        };
        if *write.declaration() != expected {
            return Err("resource_byte_producer_changed");
        }
        let store = write.store();
        let buffer = Self::store_binding(expected, store, bytes)?;
        if version.region != store.region || version.content != store.content || version.origin != store.origin
            || version.backing.clip(bytes)? != write.backing().clip(bytes)?
        {
            return Err("resource_byte_producer_changed");
        }
        let resource = match store.region.resource {
            Resource::Metadata(_) => Resource::Metadata(buffer),
            _ => Resource::Buffer(buffer),
        };
        Ok(Self {
            version: version.id,
            declaration: expected,
            region: Region { resource, bytes, ..store.region },
            backing: version.backing,
            buffer,
        })
    }

    pub(super) fn store_binding(declaration: WriteDeclaration, store: &Store, bytes: GuestRange) -> Result<BufRef, &'static str> {
        declaration.validate()?;
        if std::mem::discriminant(&declaration.reach.resource) != std::mem::discriminant(&store.region.resource)
            || byte_binding(store.region, store.region.bytes)? != byte_binding(declaration.reach, store.region.bytes)?
            || !matches!(classify_store(store.region, store, store.origin.as_slice())?, Content::Plain | Content::Clear(ClearValue::Fill(_)))
        {
            return Err("resource_byte_destination_unproven");
        }
        byte_binding(store.region, bytes)
    }

    /// Run before taking A's lock. J must also make the readback available
    /// without racing later writers. This check never submits or waits.
    pub(crate) fn completion(&self, cpu: &dyn CpuWriteHistory, order: &dyn QueueOrder, reader: Access) -> Result<CompletedByteResult<'_>, &'static str> {
        Self::require_completed(order, self.declaration.op, reader)?;
        let backing = current_metadata_backing(cpu, self.backing, self.region.bytes)?;
        Ok(CompletedByteResult { result: self, backing, reader })
    }

    pub(super) fn require_completed(order: &dyn QueueOrder, writer: Operation, reader: Access) -> Result<(), &'static str> {
        if !matches!(reader, Access::CpuRead { .. }) {
            return Err("resource_byte_reader_unproven");
        }
        if order.phase(writer.batch).map_err(|stop| stop.0)? != Phase::Completed
            || order.dependency(writer, reader).map_err(|stop| stop.0)? != Dependency::Ready
        {
            return Err("resource_byte_result_pending");
        }
        Ok(())
    }

}

impl CompletedByteResult<'_> {
    /// Revalidate the pinned result after completion and before handing it
    /// to J's readback. A fresh version at the same address cannot replace it.
    pub(crate) fn revalidate(&self, history: &dyn ResourceHistory) -> Result<BufRef, &'static str> {
        let result = self.result;
        let version = history.revalidate(result.version, result.region, self.backing, self.reader)?;
        if version.id != result.version || ByteResult::capture(version, result.declaration, result.region.bytes)?.buffer != result.buffer {
            return Err("resource_byte_producer_changed");
        }
        Ok(result.buffer)
    }
}

/// A borrow of the recording and A's history. E keeps no second version
/// index. The caller prepares H's resident runs and O's snapshots before
/// borrowing the history, and J handles any wait outside this borrow.
pub(crate) struct NativeContent<'a> {
    pub write: Option<&'a RecordedWrite>,
    pub metadata_read: Option<MetadataRead<'a>>,
}

pub(crate) struct MetadataRead<'a> {
    pub history: &'a dyn ResourceHistory,
    pub buffer: BufRef,
    pub runs: &'a [Backing],
    pub ordered: &'a [MetadataOrder],
}

/// Capture order outside the image-store lock. A different producer or
/// consumer after reacquiring that lock needs a new dependency check.
#[derive(Clone, Copy)]
pub(crate) struct MetadataOrder {
    writer: Operation,
    reader: Access,
}

impl MetadataOrder {
    pub(crate) fn prove(order: &dyn QueueOrder, writer: Operation, reader: Access) -> Result<Self, &'static str> {
        match order.dependency(writer, reader).map_err(|stop| stop.0)? {
            Dependency::Ready => Ok(Self { writer, reader }),
            Dependency::Retry => Err("resource_metadata_order_retry"),
            Dependency::Wait(_) | Dependency::Submit(_) => Err("resource_metadata_order_pending"),
        }
    }

    pub(crate) fn reader(self) -> Access { self.reader }

    pub(crate) fn matches(self, writer: Operation, reader: Access) -> bool {
        self.writer == writer && self.reader == reader
    }
}

/// Revalidate one exact receipt clip through O before looking under the
/// resource-history lock. A global map change is allowed if O proves this
/// run survived it without a write. The caller rechecks after a wait.
pub(crate) fn current_metadata_backing(
    cpu: &dyn CpuWriteHistory,
    old: Backing,
    bytes: GuestRange,
) -> Result<Backing, &'static str> {
    let run = old.clip(bytes)?;
    let next = cpu.since(WriteCursor { run }, &mut |_| Err("resource_metadata_backing_changed"))?;
    if next.run.storage != run.storage || next.run.allocation != run.allocation
        || next.run.watch < run.watch || next.run.mark.map < run.mark.map
        || next.run.mapping() != cpu.generation()
    {
        return Err("resource_metadata_backing_changed");
    }
    Ok(next.run)
}

impl ContentState for NativeContent<'_> {
    fn content(&self, region: Region, producer: Operation, inputs: &[VersionId]) -> Result<Content, &'static str> {
        let write = self.write.ok_or("resource_content_producer_missing")?;
        if write.declaration().op != producer {
            return Err("resource_content_producer_mismatch");
        }
        write.backing().clip(region.bytes)?;
        classify_store(region, write.store(), inputs)
    }

    fn metadata(&self, bytes: GuestRange, access: Access) -> Result<VersionId, &'static str> {
        self.read_metadata(bytes, access, None)
    }
}

impl NativeContent<'_> {
    fn read_metadata(&self, bytes: GuestRange, access: Access, fill: Option<&OrderedClearFill>) -> Result<VersionId, &'static str> {
        let read = self.metadata_read.as_ref().ok_or("resource_metadata_history_unavailable")?;
        let mut receipt = MetadataReceipt::new(bytes)?;
        if read.buffer.buffer == vk::Buffer::null() || read.buffer.len < bytes.len
            || read.buffer.offset.checked_add(read.buffer.len).is_none()
        {
            return Err("resource_metadata_binding_missing");
        }
        let request = Region {
            resource: Resource::Metadata(read.buffer),
            bytes,
            rect: None,
            z: None,
            samples: None,
        };
        read.history.inspect(request, read.runs, access, &mut |clip, evidence| {
            if let Evidence::Version(version) = evidence {
                if let Some(fill) = fill {
                    let Producer::Gpu { write, .. } = &version.producer else {
                        return Err("resource_clear_fill_changed");
                    };
                    let declaration = write.declaration();
                    let store = write.store();
                    // A fill can be issued before a descriptor identifies its
                    // destination as metadata. Only the exact recorded fill
                    // may give that byte result a metadata interpretation.
                    let expected = super::images::NativeImages::<super::images::NoDiag>::recorded_clear_fill(
                        *declaration, fill.fill, store.region,
                    )?;
                    if declaration.op != fill.edge.writer || store.origin.is_some()
                        || classify_store(store.region, store, &[])? != expected.content || version.content != store.content
                    {
                        return Err("resource_clear_fill_changed");
                    }
                } else if let Producer::Gpu { write, .. } = &version.producer
                    && !read.ordered.iter().any(|edge| edge.writer == write.declaration().op && edge.reader == access)
                {
                    return Err("resource_metadata_order_unproven");
                }
            }
            receipt.include_byte_result(clip, evidence, fill.is_some())
        })?;
        receipt.finish()
    }
}

/// A full descriptor, not the minimum bytes reached by the sampled view.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TextureClearRequest {
    pub words: [u32; 8],
    pub plane: GuestRange,
    pub metadata_bytes: GuestRange,
    pub format: vk::Format,
    pub descriptor_format: u16,
    pub alpha_on_msb: bool,
    pub channels: [u8; 4],
}

/// H partitions the two full ranges at actual physical boundaries. O and
/// the fill publisher supply the snapshots of those runs at the fill.
#[derive(Clone, Copy)]
pub(crate) struct ClearBacking {
    pub bytes: GuestRange,
    pub at_fill: Backing,
}

pub(crate) struct ClearProducer<'a> {
    pub fill: RecordedFill,
    pub operation: Operation,
    pub plane: &'a [ClearBacking],
    pub metadata: &'a [ClearBacking],
    /// Complete physical-overlap query from A/H, including parked owners.
    /// Reject blockers before supplying this list.
    pub plane_writers: &'a [Operation],
}

/// Prepared outside the store lock. Rebuild after a wait, split or remap.
pub(crate) struct OrderedClearFill {
    request: TextureClearRequest,
    fill: RecordedFill,
    edge: MetadataOrder,
    metadata: Vec<(GuestRange, Backing)>,
    metadata_at_fill: Vec<ClearBacking>,
    plane: Vec<(GuestRange, Backing)>,
}

/// E supplies initialization only. This receipt says nothing about the old
/// image's contents or whether D should replace it.
pub(crate) struct LifetimeClear {
    ordered: OrderedClearFill,
    sources: Vec<VersionId>,
    value: ClearValue,
}

impl OrderedClearFill {
    pub(crate) fn prove(
        request: TextureClearRequest,
        source: Option<ClearProducer<'_>>,
        reader: Access,
        cpu: &dyn CpuWriteHistory,
        order: &dyn QueueOrder,
    ) -> Result<Self, &'static str> {
        let ClearProducer { fill, operation: producer, plane, metadata, plane_writers }
            = source.ok_or("resource_clear_producer_missing")?;
        if fill.range.base != request.metadata_bytes.base || fill.range.len > request.metadata_bytes.len {
            return Err("resource_clear_fill_placement");
        }
        if fill.range.len < request.metadata_bytes.len {
            return Err(super::images::name::TEXTURE_DCC_FILL_PARTIAL);
        }
        if !matches!(reader, Access::Gpu { .. }) || fill.at != producer.at
            || producer.batch.timeline != Timeline::Queue(fill.point.slot)
            || producer.batch.value == 0 || producer.batch.value != fill.point.batch
            || fill.point.version == 0 || fill.point.buffer.buffer == vk::Buffer::null()
            || fill.point.buffer.len < fill.range.len
        {
            return Err("resource_clear_fill_unproven");
        }
        let edge = MetadataOrder::prove(order, producer, reader)?;
        let before_fill = Access::Gpu { op: producer, usage: Use::Write };
        for &writer in plane_writers {
            MetadataOrder::prove(order, writer, before_fill)?;
        }
        let generation = cpu.generation();
        let check = |range, pieces: &[ClearBacking]| {
            let end = checked_end(range)?;
            let mut next = range.base;
            let mut runs = Vec::with_capacity(pieces.len());
            for piece in pieces {
                if piece.bytes.base != next || piece.at_fill.mark.map != fill.point.start.map {
                    return Err("resource_clear_backing_unproven");
                }
                next = checked_end(piece.bytes)?;
                if next > end {
                    return Err("resource_clear_backing_unproven");
                }
                let current = current_metadata_backing(cpu, piece.at_fill, piece.bytes)?;
                if current.mapping() != generation {
                    return Err("resource_metadata_backing_changed");
                }
                runs.push((piece.bytes, current));
            }
            if next != end {
                return Err("resource_clear_backing_unproven");
            }
            Ok(runs)
        };
        let plane = check(request.plane, plane)?;
        let metadata_at_fill = metadata.to_vec();
        let metadata = check(request.metadata_bytes, metadata)?;
        for &(_, data) in &plane {
            for &(_, meta) in &metadata {
                if data.overlaps(meta)? {
                    return Err("resource_clear_metadata_alias");
                }
            }
        }
        if cpu.generation() != generation {
            return Err("resource_metadata_backing_changed");
        }
        Ok(Self { request, fill, edge, metadata, metadata_at_fill, plane })
    }

    /// Query A after CPU and queue checks. Only the same game fill may be
    /// current over every byte. A later fill, a host write or a skipped
    /// writer cannot silently take the place of the prepared producer.
    pub(crate) fn finish(
        self,
        history: &dyn ResourceHistory,
    ) -> Result<LifetimeClear, &'static str> {
        self.finish_with(|fill, bytes, _| fill.current_version(history, bytes))
    }

    fn current_version(
        &self, history: &dyn ResourceHistory, bytes: GuestRange,
    ) -> Result<VersionId, &'static str> {
        // History keeps the producer's cursor. CPU proof has separately
        // checked the entire interval from that cursor through this bind.
        let original = self.metadata_at_fill.iter().find(|piece| piece.bytes == bytes)
            .ok_or("resource_metadata_binding_missing")?;
        let offset = self.fill.point.buffer.offset.checked_add(bytes.base - self.fill.range.base)
            .ok_or("resource_metadata_binding_missing")?;
        let read = NativeContent {
            write: None,
            metadata_read: Some(MetadataRead {
                history,
                buffer: BufRef { offset, len: bytes.len, ..self.fill.point.buffer },
                runs: std::slice::from_ref(&original.at_fill),
                ordered: &[],
            }),
        };
        read.read_metadata(bytes, self.edge.reader, Some(self))
    }

    pub(super) fn finish_with(
        self,
        mut current_fill: impl FnMut(&Self, GuestRange, Backing) -> Result<VersionId, &'static str>,
    ) -> Result<LifetimeClear, &'static str> {
        let mut sources = Vec::with_capacity(self.metadata.len());
        for &(bytes, run) in &self.metadata {
            sources.push(current_fill(&self, bytes, run)?);
        }
        let code = dcc_code(self.fill.word)?;
        let value = dcc_clear_view(code, self.request.descriptor_format, self.request.alpha_on_msb)?;
        let value = clear_in_components(value, self.request.channels);
        let value = ClearValue::Color { format: self.request.format, words: unsafe { value.uint32 } };
        Ok(LifetimeClear { ordered: self, sources, value })
    }
}

impl LifetimeClear {
    pub(super) fn revalidate(
        &self, history: &dyn ResourceHistory, cpu: &dyn CpuWriteHistory,
    ) -> Result<(), &'static str> {
        for (&(bytes, prior), &source) in self.ordered.metadata.iter().zip(&self.sources) {
            let current = current_metadata_backing(cpu, prior, bytes)?;
            if current.mapping() != prior.mapping()
                || self.ordered.current_version(history, bytes)? != source
            {
                return Err("resource_clear_fill_changed");
            }
        }
        for &(bytes, prior) in &self.ordered.plane {
            if current_metadata_backing(cpu, prior, bytes)?.mapping() != prior.mapping() {
                return Err("resource_metadata_backing_changed");
            }
        }
        Ok(())
    }

    pub(crate) fn value_for(&self, request: TextureClearRequest, decision: ViewDecision) -> Result<ClearValue, &'static str> {
        if decision != ViewDecision::NewLifetime || self.ordered.request != request {
            return Err("resource_clear_lifetime_mismatch");
        }
        Ok(self.value)
    }

    /// Pins for the commit check. Source ids correspond to metadata clips in
    /// order. The plane snapshots cover the full destination independently.
    pub(crate) fn inputs(&self) -> LifetimeClearInputs<'_> {
        LifetimeClearInputs {
            sources: &self.sources,
            metadata: &self.ordered.metadata,
            plane: &self.ordered.plane,
            producer: self.ordered.edge.writer,
            reader: self.ordered.edge.reader,
        }
    }
}

pub(crate) struct LifetimeClearInputs<'a> {
    pub sources: &'a [VersionId],
    pub metadata: &'a [(GuestRange, Backing)],
    pub plane: &'a [(GuestRange, Backing)],
    pub producer: Operation,
    pub reader: Access,
}

/// Classify one recorded output, already split by the recorder. For a color
/// clear these are Vulkan clear bits in the *producer's* format. A different
/// native view can read the materialized image without reusing the clear
/// words as values of that view's format.
pub(super) fn classify_store(region: Region, store: &Store, inputs: &[VersionId]) -> Result<Content, &'static str> {
    checked_end(region.bytes)?;
    if store.region != region {
        return Err("resource_content_region_mismatch");
    }
    if store.origin.is_some_and(|id| !inputs.contains(&id)) {
        return Err("resource_content_source_missing");
    }
    match store.overwrite {
        Coverage::Whole => (),
        Coverage::Bytes(bytes) if bytes == region.bytes => (),
        Coverage::Texels { rect, extent }
            if rect == region.rect.unwrap_or((0, 0, extent.0, extent.1)) => (),
        _ => return Err("resource_content_coverage_unproven"),
    }
    match (region.resource, store.content) {
        (_, Content::Unknown(why)) => Err(why),
        (Resource::Image { .. }, Content::Pending { source, .. }) if inputs.contains(&source) => Ok(store.content),
        (Resource::Image { .. }, Content::Pending { .. }) => Err("resource_content_source_missing"),
        (Resource::Image { surface, .. }, Content::Clear(ClearValue::Color { format, .. }))
            if surface.aspect == vk::ImageAspectFlags::COLOR && surface.format == format => Ok(store.content),
        (Resource::Image { surface, .. }, Content::Clear(ClearValue::Depth(_)))
            if surface.aspect == vk::ImageAspectFlags::DEPTH => Ok(store.content),
        (Resource::Image { surface, .. }, Content::Clear(ClearValue::Stencil(_)))
            if surface.aspect == vk::ImageAspectFlags::STENCIL => Ok(store.content),
        (Resource::Image { .. }, Content::Plain | Content::Native)
        | (Resource::Buffer(_) | Resource::Metadata(_), Content::Plain | Content::Clear(ClearValue::Fill(_))) => Ok(store.content),
        (_, Content::Clear(_)) => Err(name::CLEAR_WORD_UNPROVEN),
        _ => Err("resource_content_wrong_binding"),
    }
}

/// Metadata bytes can come from a real fill or a real byte store. Never use
/// an image clear as a byte receipt. A caller that needs several producer ids
/// must split its request at the partition supplied by A.
pub(super) struct MetadataReceipt {
    next: u64,
    end: u64,
    id: Option<VersionId>,
}

impl MetadataReceipt {
    pub(super) fn new(bytes: GuestRange) -> Result<Self, &'static str> {
        Ok(Self { next: bytes.base, end: checked_end(bytes)?, id: None })
    }

    pub(super) fn include(&mut self, clip: Region, evidence: Evidence<'_>) -> Result<(), &'static str> {
        self.include_byte_result(clip, evidence, false)
    }

    fn include_byte_result(&mut self, clip: Region, evidence: Evidence<'_>, recorded_fill: bool) -> Result<(), &'static str> {
        let end = checked_end(clip.bytes)?;
        if self.next != clip.bytes.base || end > self.end || !matches!(clip.resource, Resource::Metadata(_)) {
            return Err("resource_metadata_coverage_unproven");
        }
        let version = match evidence {
            Evidence::Version(version) => version,
            Evidence::Missing(why) => return Err(why),
            Evidence::Blocked(super::resource::Blocker::Skipped { why, .. }) => return Err(why),
            Evidence::Blocked(super::resource::Blocker::Possible(_)) => return Err("texture_dcc_meta_writer_unknown"),
        };
        if !(matches!(version.region.resource, Resource::Metadata(_))
            || recorded_fill && matches!(version.region.resource, Resource::Buffer(_)))
            || !matches!(version.content, Content::Plain | Content::Clear(ClearValue::Fill(_)))
        {
            return Err("resource_metadata_producer_missing");
        }
        if self.id.is_some_and(|id| id != version.id) {
            return Err("resource_metadata_multiple_versions");
        }
        self.id = Some(version.id);
        self.next = end;
        Ok(())
    }

    pub(super) fn finish(self) -> Result<VersionId, &'static str> {
        self.id.filter(|_| self.next == self.end).ok_or("resource_metadata_coverage_unproven")
    }
}

/// Stable refusal names for logical clear and metadata operations.
pub mod name {
    /// The metadata's byte size is not proven for this target (a swizzle mode, a pipe alignment or a resource type the
    /// size rule is not shown for).
    pub const EXTENT_UNPROVEN: &str = "target_meta_extent_unproven";
    /// A fill covers the metadata base but not all of the metadata.
    pub const FILL_PARTIAL: &str = "target_meta_fill_partial";
    /// DCC code 0x10: the colour sits in the image data of each block.
    pub const DCC_COMP_TO_SINGLE: &str = "target_dcc_comp_to_single";
    /// A DCC fill whose bytes differ, or a byte that is no clear code.
    pub const DCC_CODE_UNKNOWN: &str = "target_dcc_code_unknown";
    /// A "1" code whose alpha is not proven to be channel 3 of a standard swap.
    pub const DCC_ALPHA_UNPROVEN: &str = "target_dcc_alpha_unproven";
    /// A texture's DCC code 0x40 or 0x80 (colour and alpha differ) on a T# format with no alpha channel the code can name: Mesa
    /// `gfx8_get_dcc_clear_parameters` (`si_clear.c`) gives a three channel format no alpha (`alpha_channel = -1`, the alpha value
    /// follows the colour value) and a one channel format one channel that is colour and alpha at once, so no clear makes a mixed code
    /// on either.
    pub const TEXTURE_DCC_ALPHA_UNPROVEN: &str = "texture_dcc_alpha_unproven";
    /// A texture's DCC code 0x40 or 0x80 on a layout that has one channel narrower than the others (2_10_10_10, 10_10_10_2, 1_5_5_5,
    /// 5_5_5_1: Mesa `ac_get_cb_format` names these by `HAS_SIZE`, and the narrow channel is their alpha) when the T# bit "Alpha is on
    /// MSB" puts the alpha on another channel (`si_clear.c`: the most significant stored channel when the bit is set, else channel 0).
    /// The two disagree, so no source says which channel the code means.
    pub const TEXTURE_DCC_ALPHA_LAYOUT_UNPROVEN: &str = "texture_dcc_alpha_layout_unproven";
    /// A texture's nonzero DCC clear code on a T# format no colour target writes: its layout is no `ColorFormat` value of the
    /// register database (a block-compressed layout, 32_32_32, 4_4, 1 and every other layout that is no `ColorFormat` value) or its number kind is a
    /// scaled one (USCALED, SSCALED). No surface of that format was cleared through DCC, so the code has no value there. Only
    /// formats no target writes carry this name; a format a target writes but whose "1" no source defines is
    /// `TEXTURE_DCC_VALUE_UNPROVEN`.
    pub const TEXTURE_DCC_FORMAT_UNPROVEN: &str = "texture_dcc_clear_format_unproven";
    /// A texture's nonzero DCC clear code on a layout a colour target writes (it is a `ColorFormat` value) whose channels have no
    /// "1" a code can name: 5_9_9_9 (one shared exponent) and the depth and stencil packings 8_24, 24_8 and X24_8_32.
    pub const TEXTURE_DCC_VALUE_UNPROVEN: &str = "texture_dcc_clear_value_unproven";
    /// A texture's DCC code 0x20: the colour is in the writing target's `CB_COLORn_CLEAR_WORD`, which a T# cannot read. AMD's
    /// drivers run a fast-clear eliminate first (Mesa `si_clear.c`: `eliminate_needed` with `GFX8_DCC_CLEAR_REG`), so a texture
    /// that meets this code is invalid input.
    pub const TEXTURE_DCC_REGISTER_CLEAR_UNREAD: &str = "texture_dcc_register_clear_unread";
    /// A clear value that does not survive the Vulkan conversion bit for bit (a NaN, or a value the format cannot hold).
    pub const CLEAR_INEXACT: &str = "target_clear_inexact";
    /// A register clear (0x20) of a format or swap whose word packing is not proven.
    pub const CLEAR_WORD_UNPROVEN: &str = "target_clear_word_unproven";
    /// Two targets of one draw sit on one metadata block: which image the clear was for is not known.
    pub const DCC_SHARED_UNRESOLVED: &str = "target_dcc_shared_unresolved";
    /// DCC code 0xFF: the image is uncompressed, which is no clear.
    pub const DCC_UNCOMPRESSED: &str = "target_dcc";
    /// An HTILE word that is not the fast-clear word of the depth clear register.
    pub const HTILE_WORD: &str = "target_htile";
    /// The clear registers' fast clear word beside DCC (illegal with DCC, Mesa `ac_descriptors.h`), and a fill word that is not one map for the whole
    /// word where one is asked (`fmask_map`). A CMASK word whose nibbles differ and an FMASK word whose bytes differ are placed tile by tile and pixel by pixel
    /// by addrlib's own pattern tables (`metapattern.rs`, [`cmask_plan`], [`fmask_gathers`]). Every code that has a meaning is taken (see [`cmask_state`], [`fmask_map`]).
    pub const CMASK_FMASK_FILL_UNMODELED: &str = "target_cmask_fmask_fill_unmodeled";
    /// A metadata layout addrlib itself refuses (`ADDR_INVALIDPARAMS`), so no source gives the plane's bytes: a CMASK or FMASK swizzle mode that is not
    /// in `Gfx10ZSwModeMask` (`ADDR_SW_64KB_Z_X`, `ADDR_SW_VAR_Z_X`), `ADDR_SW_VAR_Z_X` on the console's library (`m_blockVarSizeLog2` is set only
    /// with RB+, `HwlInitGlobalParams`; the console's pipe input is `NonRbPlus`, `detile::GAME_PIPES`, read from the game binary), a resource that is not
    /// 2D, or a CMASK that is not pipe aligned (`HwlComputeCmaskInfo`). The input names no layout the card holds.
    pub const META_LAYOUT_INVALID: &str = "target_meta_layout_invalid";
    /// A CMASK nibble no source gives a meaning for: the fast clear state with an FMASK code (`CMASK_CLR00_F1`, `_F2`, `_FX`), the two clear states
    /// the PAL register enum names and no AMD driver writes (`CMASK_CLR01_*`, `CMASK_CLR10_*`), and an "FMASK uncompressed" code of another sample count.
    pub const CMASK_CODE_UNNAMED: &str = "target_cmask_code_unnamed";
    /// An FMASK sample index no source defines: a 2 sample element with bits set above the two 1-bit indices, or an index of an 8 sample element
    /// above 7 (Mesa `ac_descriptors.h`: "8x MSAA stores 8 4-bit sample indices (only using range [0, 7])", "2x MSAA stores 2 1-bit sample indices").
    pub const FMASK_CODE_UNNAMED: &str = "target_fmask_code_unnamed";
}

// ---------------------------------------------------------------------------------------------
// Metadata sizes (addrlib gfx10)
// ---------------------------------------------------------------------------------------------

/// `m_pipesLog2` of the console's address library (`detile::GAME_PIPES`: `NonRbPlus { pipes_log2: 4 }`).
const PIPES_LOG2: u32 = 4;
/// `m_pipeInterleaveLog2`: 256 bytes (addrlib asserts it for its equation tables; the oracles in `tests` fail without it).
const PIPE_INTERLEAVE_LOG2: u32 = 8;
/// `ADDR_SW_64KB_Z_X` and `ADDR_SW_64KB_R_X` (addrtypes.h).
const SW_64KB_Z_X: u32 = 24;
const SW_64KB_R_X: u32 = 27;
/// `ADDR_RSRC_TEX_2D`.
const RSRC_2D: u32 = 1;

/// `GetMetaBlkSize` for a 2D thin surface that is not a standard or display swizzle (no RB+, one sample): the block's size
/// log2 and its width and height in elements. `color`: the data is colour (else depth). `pipe_aligned`: a metadata block
/// that is not pipe aligned is `Min(data block size log2, 12)` bytes (the 64 KiB swizzle modes: 4 KiB), addrlib's
/// `pipeAlign == FALSE` branch; the pipe aligned size is never below `pipe interleave + pipes` = 12 here, so the two meet
/// for every element size.
fn meta_block(color: bool, elem_log2: u32, pipe_aligned: bool) -> (u32, u32, u32) {
    // GetMetaElementSizeLog2 / GetMetaCacheSizeLog2: colour 0 and 6, depth 2 and 8.
    let (meta_elem, cache) = if color { (0i32, 6i32) } else { (2, 8) };
    // GetCompressedBlockSizeLog2 / GetBlk256SizeLog2 for the overlap: colour uses the 256 byte micro block, depth 3+3.
    let blk256 = {
        let bits = 8 - elem_log2 as i32;
        (bits >> 1) + (bits & 1) + (bits >> 1)
    };
    let comp = if color { blk256 } else { 6 };
    let overlap = (PIPES_LOG2 as i32 - comp.max(blk256)).max(0);
    // numPipesLog2 >= 4 here (GAME_PIPES is 4).
    let mut size_log2 = cache + overlap + PIPES_LOG2 as i32;
    size_log2 = size_log2.max(PIPE_INTERLEAVE_LOG2 as i32 + PIPES_LOG2 as i32);
    if !color {
        // "For htile surfaces, pad meta block size to 2K * num_pipes".
        size_log2 = size_log2.max(11 + PIPES_LOG2 as i32);
    }
    if !pipe_aligned {
        // addrlib: `metablkSizeLog2 = Min(dataBlkSizeLog2, 12)`; GetBlockSizeLog2 of the 64 KiB modes is 16.
        size_log2 = 12;
    }
    let comp_blk_size_log2 = if color { 8 } else { 6 };
    let bits = size_log2 + comp_blk_size_log2 - elem_log2 as i32 - meta_elem;
    (size_log2 as u32, 1 << ((bits >> 1) + (bits & 1)), 1 << (bits >> 1))
}

/// One dimension of mip `i`: addrlib `Gfx10Lib::GetMipSize` (gfx10addrlib.h, read as web text from the Mesa addrlib source at sources.debian.org,
/// mesa 26.3.2-2): `*pMipWidth = ShiftCeil(Max(mip0Width, 1u), mipId)`, with `ShiftCeil` (addrcommon.h) `(a >> b) + (((a & ((1 << b) - 1)) != 0) ? 1 : 0)`:
/// the ceiling of the size over 2^i, not the floor (an odd size of 5 is 3 at mip 1, not 2).
fn mip_dim(v: u32, i: u32) -> u32 {
    ((u64::from(v.max(1)) + (1u64 << i) - 1) >> i) as u32
}

/// `GetMetaBlkSize` for the CMASK of a 2D thin `ADDR_SW_64KB_Z_X` surface, pipe aligned, as `Gfx10Lib::HwlComputeCmaskInfo` asks it
/// (`Gfx10DataFmask`, `elemLog2` 0, `numSamplesLog2` 0): the block's size log2 and its width and height in pixels. addrlib gfx10 (the lines
/// are the ones `meta_block` takes for colour and depth, with these inputs):
/// - `GetMetaElementSizeLog2(Gfx10DataFmask)` = -1 (a CMASK element is a nibble), `GetMetaCacheSizeLog2(Gfx10DataFmask)` = 8;
/// - `compBlkSizeLog2 = 6 + numSamplesLog2 + elemLog2` = 6 for a data type that is not colour (`GetCompressedBlockSizeLog2` gives the
///   fmask and depth block 3 by 3 bits), `GetBlk256SizeLog2` (thin, Z order, 1 byte an element) 8;
/// - `GetMetaOverlapLog2` = `Max(numPipesLog2 - Max(6, 8), 0)` = 0 with 16 pipes; `metablkSizeLog2 = cache + overlap + pipes` = 12, no
///   less than `pipeInterleaveLog2 + numPipesLog2` = 12 (the fmask type has no depth floor);
/// - `metablkBitsLog2 = 12 + 6 - 0 - 0 - (-1)` = 19, split with the width taking the odd bit: 1024 by 512 pixels in 4096 bytes (a nibble
///   for each 8 by 8 pixels).
fn cmask_block() -> (u32, u32, u32) {
    let (meta_elem, cache, comp, elem_log2) = (-1i32, 8i32, 6i32, 0i32);
    let blk256 = 8i32;
    let overlap = (PIPES_LOG2 as i32 - comp.max(blk256)).max(0);
    let size_log2 = (cache + overlap + PIPES_LOG2 as i32).max(PIPE_INTERLEAVE_LOG2 as i32 + PIPES_LOG2 as i32);
    let bits = size_log2 + comp - elem_log2 - meta_elem;
    (size_log2 as u32, 1 << ((bits >> 1) + (bits & 1)), 1 << (bits >> 1))
}

/// The log2 of the block of the FMASK's swizzle mode. Gfx10 admits Z order for FMASK only (`ValidateSwModeParams`: `fmask &&
/// (swizzleMask & Gfx10ZSwModeMask) == 0` is invalid); the one Z order mode this tree proves is `ADDR_SW_64KB_Z_X` (24, `GetBlockSizeLog2`
/// 16, the mode `HwlComputeCmaskInfo` asks for too). Any other value (the 256 KiB `ADDR_SW_VAR_Z_X`, whose size is the console's own
/// `m_blockVarSizeLog2`) is `EXTENT_UNPROVEN`.
fn fmask_block_log2(sw_mode: u32) -> Option<u32> {
    (sw_mode == SW_64KB_Z_X).then_some(16)
}

/// How a metadata plane is cut into blocks (addrlib gfx10 `HwlComputeCmaskInfo`, `HwlComputeDccInfo`): `block_w` by `block_h` pixels in `block_bytes`
/// bytes each, `blocks_x` by `blocks_y` blocks in a slice (`pitch = PowTwoAlign(unalignedWidth, metaBlk.w)`, likewise the height). The blocks of a slice
/// are laid row by row, `blkIndex = yb * pitchInBlock + xb` (`HwlComputeCmaskAddrFromCoord` and `HwlComputeDccAddrFromCoord`), and the slices follow
/// each other, `sliceSize = metaBlkNumPerSlice * metaBlkSize` apart.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MetaGeometry {
    pub block_bytes: u64,
    pub block_w: u32,
    pub block_h: u32,
    pub blocks_x: u64,
    pub blocks_y: u64,
}

impl MetaGeometry {
    /// `sliceSize`: the bytes of one array slice's metadata.
    pub fn slice_bytes(&self) -> u64 {
        self.blocks_x * self.blocks_y * self.block_bytes
    }
}

/// The geometry of a colour target's CMASK (`Gfx10Lib::HwlComputeCmaskInfo`, one mip level), from the picture's size. addrlib returns
/// `ADDR_INVALIDPARAMS` for a resource that is not 2D, a CMASK that is not pipe aligned, or a swizzle mode outside `Gfx10ZSwModeMask` (`ADDR_SW_64KB_Z_X`
/// and `ADDR_SW_VAR_Z_X`); `ADDR_SW_VAR_Z_X` is valid only when `m_blockVarSizeLog2` is set (`HwlInitGlobalParams`, RB+ only: `m_pipesLog2 + 14`), and the
/// console's pipe input is `NonRbPlus` (`detile::GAME_PIPES`, read from the game binary), so it is invalid here too. All of those are
/// `META_LAYOUT_INVALID`. Linear metadata (`CMASK_IS_LINEAR`, `META_LINEAR`, `CMASK_ADDR_TYPE` 1) has no input in `HwlComputeCmaskInfo`: no source gives its
/// bytes, `EXTENT_UNPROVEN`, as does an empty picture.
pub fn cmask_geometry(width: u32, height: u32, sw_mode: u32, pipe_aligned: bool, resource_type: u32, meta_linear: bool) -> Result<MetaGeometry, &'static str> {
    if width == 0 || height == 0 || meta_linear {
        return Err(name::EXTENT_UNPROVEN);
    }
    if sw_mode != SW_64KB_Z_X || !pipe_aligned || resource_type != RSRC_2D {
        return Err(name::META_LAYOUT_INVALID);
    }
    let (size_log2, w, h) = cmask_block();
    Ok(MetaGeometry { block_bytes: 1u64 << size_log2, block_w: w, block_h: h, blocks_x: align_pow2(width, w) / w as u64, blocks_y: align_pow2(height, h) / h as u64 })
}

/// The bytes of a colour target's CMASK (`Gfx10Lib::HwlComputeCmaskInfo`, one mip level): `cmaskBytes = sliceSize * numSlices` over the blocks of
/// [`cmask_geometry`] (which names every layout addrlib has no size for).
pub fn cmask_size(width: u32, height: u32, layers: u32, sw_mode: u32, pipe_aligned: bool, resource_type: u32, meta_linear: bool) -> Result<u64, &'static str> {
    cmask_geometry(width, height, sw_mode, pipe_aligned, resource_type, meta_linear).map(|g| g.slice_bytes() * layers.max(1) as u64)
}

/// `Lib::GetFmaskBpp` (addrlib2.h) for `samples` equal to `fragments` (a colour target whose NUM_SAMPLES and NUM_FRAGMENTS differ is
/// refused as EQAA before any FMASK is sized): `QLog2(frag)`, 3 made 4, times `sample`, no less than 8.
pub fn fmask_bpp(samples: u32, fragments: u32) -> u32 {
    let (sample, frag) = (samples.max(1), if fragments == 0 { samples.max(1) } else { fragments });
    let mut bpp = frag.next_power_of_two().trailing_zeros();
    if sample > frag {
        bpp += 1;
    }
    if bpp == 3 {
        bpp = 4;
    }
    (bpp * sample).max(8)
}

/// The bytes of a colour target's FMASK (`Lib::ComputeFmaskInfo`, addrlib2.cpp): a one sample, one fragment 2D surface of
/// `GetFmaskBpp(samples, fragments)` bits a texel in the FMASK swizzle mode (`CB_COLORn_ATTRIB3.FMASK_SW_MODE`), `numSlices` of them. Its
/// block is `Lib::ComputeThinBlockDimension`: `log2NumEle = log2BlkSize - log2EleBytes`, the width `1 << ((log2NumEle + 1) / 2)` (one sample
/// makes the width the larger side) and the height the rest; the pitch and height are the picture's rounded up to the block
/// (`Gfx10Lib::ComputeSurfaceInfoMacroTiled`: `sliceSize = pitch * height * bytesPerElement`, `surfSize = sliceSize * numSlices`).
/// A swizzle mode that is not 64KB_Z_X (addrlib gfx10 `ValidateSwModeParams`: an FMASK must be in `Gfx10ZSwModeMask`; `ADDR_SW_VAR_Z_X` is invalid on the
/// console's non RB+ library) or a resource that is not 2D is `META_LAYOUT_INVALID`; a linear metadata flag or an empty picture is `EXTENT_UNPROVEN`.
pub fn fmask_size(width: u32, height: u32, layers: u32, samples: u32, fragments: u32, sw_mode: u32, resource_type: u32, meta_linear: bool) -> Result<u64, &'static str> {
    fmask_geometry(width, height, samples, fragments, sw_mode, resource_type, meta_linear).map(|g| g.slice_bytes() * layers.max(1) as u64)
}

/// The geometry of a colour target's FMASK (`Lib::ComputeFmaskInfo`, [`MetaGeometry`]): the thin block of [`fmask_size`], 64 KiB of `GetFmaskBpp / 8`
/// byte elements, one element a pixel, the blocks of a slice laid row by row (`Gfx10Lib::ComputeSurfaceAddrFromCoordMacroTiled`:
/// `blkIdx = yb * pitchInBlock + xb`, the slice `sliceSize` bytes in). The refusals are [`fmask_size`]'s.
pub fn fmask_geometry(width: u32, height: u32, samples: u32, fragments: u32, sw_mode: u32, resource_type: u32, meta_linear: bool) -> Result<MetaGeometry, &'static str> {
    if width == 0 || height == 0 || meta_linear {
        return Err(name::EXTENT_UNPROVEN);
    }
    // Every other swizzle mode is outside `Gfx10ZSwModeMask` (and `ADDR_SW_VAR_Z_X` is invalid on the console's non RB+ library): `META_LAYOUT_INVALID`.
    let Some(block_log2) = fmask_block_log2(sw_mode) else { return Err(name::META_LAYOUT_INVALID) };
    if resource_type != RSRC_2D {
        return Err(name::META_LAYOUT_INVALID);
    }
    let bpp = fmask_bpp(samples, fragments);
    let ele_log2 = (bpp >> 3).trailing_zeros();
    let num_ele_log2 = block_log2 - ele_log2;
    let log2_width = (num_ele_log2 + 1) / 2;
    let (w, h) = (1u32 << log2_width, 1u32 << (num_ele_log2 - log2_width));
    Ok(MetaGeometry { block_bytes: 1u64 << block_log2, block_w: w, block_h: h, blocks_x: align_pow2(width, w) / w as u64, blocks_y: align_pow2(height, h) / h as u64 })
}

fn align_pow2(v: u32, a: u32) -> u64 {
    ((v as u64) + a as u64 - 1) & !(a as u64 - 1)
}

/// The bytes of a colour target's DCC (`HwlComputeDccInfo`, one mip level): `bytes` per texel, `layers` array slices.
/// Only the 64KB_R_X swizzle and 2D resources are shown (the sizes the game's own oracle covers).
pub fn dcc_size(width: u32, height: u32, layers: u32, bytes: u32, sw_mode: u32, pipe_aligned: bool, resource_type: u32, meta_linear: bool) -> Result<u64, &'static str> {
    dcc_size_chain(width, height, layers, bytes, sw_mode, pipe_aligned, resource_type, meta_linear, 1, 1)
}

/// The geometry of a colour target's DCC at one mip level (`HwlComputeDccInfo`, see [`MetaGeometry`]): the shapes [`dcc_size`] sizes, `bytes` per texel.
pub fn dcc_geometry(width: u32, height: u32, bytes: u32, sw_mode: u32, pipe_aligned: bool, resource_type: u32, meta_linear: bool) -> Result<MetaGeometry, &'static str> {
    if sw_mode != SW_64KB_R_X || resource_type != RSRC_2D || meta_linear || !bytes.is_power_of_two() || bytes > 16 || width == 0 || height == 0 {
        return Err(name::EXTENT_UNPROVEN);
    }
    let (size_log2, w, h) = meta_block(true, bytes.trailing_zeros(), pipe_aligned);
    Ok(MetaGeometry { block_bytes: 1u64 << size_log2, block_w: w, block_h: h, blocks_x: align_pow2(width, w) / w as u64, blocks_y: align_pow2(height, h) / h as u64 })
}

/// [`dcc_size`] for a chain of `levels` mip levels (`HwlComputeDccInfo` with `numMipLevels` above 1): the mips that are
/// not in the mip tail (`first_mip_in_tail` is the first level in the tail, `levels` when there is none) each take their
/// own blocks, the smallest first at the lowest offset, and the tail takes one block in front of them; every array slice
/// repeats that. The chain is the T#'s own (`BASE_LEVEL` 0 to `LAST_LEVEL`), the one the texel layout (`detile.rs`)
/// uses.
#[allow(clippy::too_many_arguments)]
pub fn dcc_size_chain(width: u32, height: u32, layers: u32, bytes: u32, sw_mode: u32, pipe_aligned: bool, resource_type: u32, meta_linear: bool, levels: u32, first_mip_in_tail: u32) -> Result<u64, &'static str> {
    if sw_mode != SW_64KB_R_X || resource_type != RSRC_2D || meta_linear || !bytes.is_power_of_two() || bytes > 16 || width == 0 || height == 0 || levels == 0 || levels > 16 || first_mip_in_tail > levels {
        return Err(name::EXTENT_UNPROVEN);
    }
    let (size_log2, w, h) = meta_block(true, bytes.trailing_zeros(), pipe_aligned);
    let block = 1u64 << size_log2;
    let blocks = |mw: u32, mh: u32| (align_pow2(mw, w) / w as u64) * (align_pow2(mh, h) / h as u64);
    let slice = if levels == 1 {
        blocks(width, height) * block
    } else {
        // `offset` starts at one block for the tail; mips are laid from the first one before the tail down to level 0.
        let mut offset = if first_mip_in_tail == levels { 0 } else { block };
        for i in (0..first_mip_in_tail).rev() {
            offset += blocks(mip_dim(width, i), mip_dim(height, i)) * block;
        }
        offset
    };
    Ok(slice * layers.max(1) as u64)
}

/// The bytes of a depth target's HTILE (`HwlComputeHtileInfo`, one mip level). Only the 64KB_Z_X swizzle, pipe aligned.
pub fn htile_size(width: u32, height: u32, layers: u32, sw_mode: u32, pipe_aligned: bool) -> Result<u64, &'static str> {
    htile_size_chain(width, height, layers, sw_mode, pipe_aligned, 1, 1)
}

/// [`htile_size`] for a chain of `levels` mip levels: AMD AddrLib `Gfx10Lib::HwlComputeHtileInfo` with `numMipLevels` above 1 (read as web text from
/// the Mesa copy of addrlib, sources.debian.org mesa 26.3.2-2 `src/amd/addrlib/src/gfx10/gfx10addrlib.cpp`, as the page's text: the input check
/// `swizzleMode != ADDR_SW_64KB_Z_X` (or `ADDR_SW_VAR_Z_X` with `m_blockVarSizeLog2 == 0`) or `hTileFlags.pipeAligned != TRUE` is `ADDR_INVALIDPARAMS`;
/// `GetMetaBlkSize(Gfx10DataDepthStencil, ADDR_RSRC_TEX_2D, swizzleMode, 0, 0, TRUE, &metaBlk)`; `offset = (firstMipIdInTail == numMipLevels) ? 0 : metaBlkSize`;
/// `for (INT_32 i = firstMipIdInTail - 1; i >= 0; i--)` with `GetMipSize(unalignedWidth, unalignedHeight, 1, i, ..)`, `PowTwoAlign(mipWidth, metaBlk.w)`,
/// `mipSliceSize = pitchInM * heightInM * metaBlkSize`, `offset += mipSliceSize`; `sliceSize = offset`; `htileBytes = sliceSize * numSlices`, with no further
/// alignment; the VAR_Z_X mode stays refused here: no RDNA2 variable block size is in the register sources). `offset` starts at one meta block when a mip tail exists (`firstMipIdInTail`
/// below `numMipLevels`) and at 0 when it does not; each mip before the tail, from the last down to mip 0, takes its meta blocks
/// (`PowTwoAlign` of the mip's size to the meta block, times the block size) and the slice size is the final offset; `htileBytes` is the slice size times
/// `numSlices`. The same shape as [`dcc_size_chain`] with the HTILE meta block. `first_mip_in_tail` is `levels` when there is no tail.
pub fn htile_size_chain(width: u32, height: u32, layers: u32, sw_mode: u32, pipe_aligned: bool, levels: u32, first_mip_in_tail: u32) -> Result<u64, &'static str> {
    if sw_mode != SW_64KB_Z_X || !pipe_aligned || width == 0 || height == 0 || levels == 0 || levels > 16 || first_mip_in_tail > levels {
        return Err(name::EXTENT_UNPROVEN);
    }
    let (size_log2, w, h) = meta_block(false, 0, true);
    let block = 1u64 << size_log2;
    let blocks = |mw: u32, mh: u32| (align_pow2(mw, w) / w as u64) * (align_pow2(mh, h) / h as u64);
    let slice = if levels == 1 {
        blocks(width, height) * block
    } else {
        let mut offset = if first_mip_in_tail == levels { 0 } else { block };
        for i in (0..first_mip_in_tail).rev() {
            offset += blocks(mip_dim(width, i), mip_dim(height, i)) * block;
        }
        offset
    };
    Ok(slice * layers.max(1) as u64)
}

// ---------------------------------------------------------------------------------------------
// The pixels of metadata blocks
// ---------------------------------------------------------------------------------------------

/// A rectangle of one array slice, in pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AreaRect {
    pub layer: u32,
    pub x: u32,
    pub y: u32,
    pub w: u32,
    pub h: u32,
}

/// The pixels the metadata bytes `lo..hi` (offsets from the plane's base) hold the state of, when they are whole metadata blocks: a block is
/// `block_w` by `block_h` pixels of one slice (addrlib: `xb = x / metaBlkWidth`, `yb = y / metaBlkHeight`, `blkIndex = yb * pitchInBlock + xb`, slice
/// `sliceSize * slice` bytes in), so a fill of whole blocks changes exactly those rectangles, as one rectangle for each run of neighbours in a block row,
/// clipped to the picture. A byte range that starts or ends inside a block changes some tiles of it, and which ones only the metadata's address equation
/// says (`cmask_tiles_in`, `dcc_cells_in`, `fmask_units_in`): a range past the plane is `FILL_PARTIAL`. There is no cap on the rectangles: Vulkan's `vkCmdClearAttachments` takes any
/// `rectCount` (Clear Commands: every rectangle must lie in the render area and the layers), and the gather's region form (`msaaimg`) takes any number. Cost: one pass over the blocks of the range.
pub fn blocks_area(g: &MetaGeometry, layers: u32, width: u32, height: u32, lo: u64, hi: u64) -> Result<Vec<AreaRect>, &'static str> {
    let per_slice = g.blocks_x * g.blocks_y;
    let total = per_slice * g.block_bytes * layers.max(1) as u64;
    if lo >= hi || hi > total || lo % g.block_bytes != 0 || hi % g.block_bytes != 0 {
        return Err(name::FILL_PARTIAL);
    }
    let mut out: Vec<AreaRect> = Vec::new();
    for b in lo / g.block_bytes..hi / g.block_bytes {
        let (layer, index) = ((b / per_slice) as u32, b % per_slice);
        let (bx, by) = (index % g.blocks_x, index / g.blocks_x);
        let (x, y) = ((bx * g.block_w as u64) as u32, (by * g.block_h as u64) as u32);
        let (w, h) = ((g.block_w).min(width.saturating_sub(x)), (g.block_h).min(height.saturating_sub(y)));
        if w == 0 || h == 0 {
            continue;
        }
        if let Some(last) = out.last_mut().filter(|r| r.layer == layer && r.y == y && r.h == h && r.x + r.w == x) {
            last.w += w;
            continue;
        }
        out.push(AreaRect { layer, x, y, w, h });
    }
    Ok(out)
}

// ---------------------------------------------------------------------------------------------
// Tiles of metadata bytes (addrlib's pattern tables, `metapattern.rs`)
// ---------------------------------------------------------------------------------------------

/// The block of the CMASK and DCC planes in bytes (`metapattern::CMASK_BLOCK_LOG2`, `DCC_BLOCK_LOG2`: addrlib's `blkSizeLog2` 12 for both).
pub const COLOR_META_BLOCK: u64 = 1 << metapattern::CMASK_BLOCK_LOG2;

/// Where a metadata plane's blocks start and the pipe xor its base carries. The metadata base registers hold the address in 256 byte units with the surface's tile swizzle in the low bits
/// (best evidence, G391: Mesa radeonsi `si_state.c` ORs `dcc_tile_swizzle & (((1 << meta_alignment_log2) - 1) >> 8)` into `cb_dcc_base` and the FMASK's `fmask_tile_swizzle` into `cb_color_fmask`;
/// PAL `Gfx9MaskRam::GetPipeBankXor` makes it, a CMASK taking its FMASK's). The plane's bytes are the block aligned ones from the origin (Mesa clears from `meta_offset`, not from the swizzled
/// base), and addrlib places inside a block with `(blkOffset >> 1) ^ pipeXor` (`HwlComputeCmaskAddrFromCoord`, `HwlComputeDccAddrFromCoord`) or `blkOffset ^ pipeBankXor`
/// (`ComputeSurfaceAddrFromCoordMacroTiled`, FMASK). Returns `(origin, xor_bytes)` with `origin = base - base % block` and `xor_bytes = base % block`, the byte xor of the stored position
/// against addrlib's offset. The xor is the one addrlib can make: the pipe bits (and for an FMASK the bank bits, `metapattern::fmask_pipe_bank_xor_bytes`); a base with other low bits has no
/// source that places it and is `FILL_PARTIAL`. An aligned base is `(base, 0)`, the case the engine placed before. Cost: a remainder.
pub fn plane_origin(base: u64, g: &MetaGeometry, fmask: bool) -> Result<(u64, u32), &'static str> {
    let xor = (base % g.block_bytes) as u32;
    let made = if fmask { metapattern::fmask_pipe_bank_xor_bytes(xor >> PIPE_INTERLEAVE_LOG2) } else { metapattern::cmask_pipe_xor_bytes(xor >> PIPE_INTERLEAVE_LOG2) };
    if made != xor {
        return Err(name::FILL_PARTIAL);
    }
    Ok((base - u64::from(xor), xor))
}

/// `ceil(a / b)` of the cells a picture of `extent` pixels holds from `from` with a cell of `cell` pixels.
fn cells_in(extent: u32, from: u32, cell: u32) -> u32 {
    extent.saturating_sub(from).div_ceil(cell)
}

/// The cells `pts` (`(layer, y, x)` of their corners) as rectangles of one array slice in pixels, `cell_w` by `cell_h` a cell, clipped to the picture: neighbours in a row are
/// one rectangle, and rows of cells with the same extent are one rectangle. Cost: a sort and one pass over the cells.
fn merge_cells(mut pts: Vec<(u32, u32, u32)>, cell_w: u32, cell_h: u32, width: u32, height: u32) -> Vec<AreaRect> {
    pts.sort_unstable();
    pts.dedup();
    let mut runs: Vec<AreaRect> = Vec::new();
    for (layer, y, x) in pts {
        let (w, h) = (cell_w.min(width - x), cell_h.min(height - y));
        if let Some(last) = runs.last_mut().filter(|r| r.layer == layer && r.y == y && r.h == h && r.x + r.w == x) {
            last.w += w;
            continue;
        }
        runs.push(AreaRect { layer, x, y, w, h });
    }
    let mut out: Vec<AreaRect> = Vec::new();
    let mut open: std::collections::HashMap<(u32, u32, u32), usize> = std::collections::HashMap::new();
    for r in runs {
        let key = (r.layer, r.x, r.w);
        if let Some(&i) = open.get(&key) {
            if out[i].y + out[i].h == r.y && out[i].h % cell_h == 0 {
                out[i].h += r.h;
                continue;
            }
        }
        open.insert(key, out.len());
        out.push(r);
    }
    out
}

/// The dword run `lo..hi` (offsets from the plane's origin) inside the plane: a fill writes whole dwords from the origin, whose four bytes are the word's, so a run is
/// placed from its first dword. A run that is not whole dwords, or leaves the plane, is `FILL_PARTIAL`.
fn dword_run_in(g: &MetaGeometry, layers: u32, lo: u64, hi: u64) -> Result<(), &'static str> {
    let total = g.slice_bytes() * layers.max(1) as u64;
    if lo >= hi || hi > total || lo % 4 != 0 || hi % 4 != 0 {
        return Err(name::FILL_PARTIAL);
    }
    Ok(())
}

/// `fmaskElemLog2` of a CMASK of `samples` samples: `Log2(GetFmaskBpp(numSamples, numFrags) >> 3)`.
pub fn fmask_elem_log2(samples: u32) -> u32 {
    (fmask_bpp(samples, samples) >> 3).trailing_zeros()
}

/// The tiles of the CMASK bytes `lo..hi` (offsets from the plane's origin) filled with `word`, grouped by the nibble each holds: a nibble of the word is placed on the tile addrlib
/// puts it on (`metapattern::cmask_nibble_address`, `GFX10_CMASK_64K_PATIDX` and `GFX10_CMASK_SW_PATTERN`), each tile is 8 by 8 pixels of one array slice, and the tiles of
/// one nibble are merged into rectangles. Nibble `k` of the word is the low (even `k`) or high nibble of byte `k / 2` of the dword (`bitPosition = (blkOffset & 1) << 2`).
/// Tiles of the block padding outside the picture are dropped. `xor_bytes` is the plane's pipe xor ([`plane_origin`]): the byte stored at `jb` of a block holds the nibbles addrlib puts at `jb ^ xor_bytes`
/// (0 for a plane that starts on a block). No cap on the rectangles. Cost: one pass over the nibbles of the run (and the inverse table of the block's slice class, made once).
#[allow(clippy::too_many_arguments)]
pub fn cmask_tiles_in(g: &MetaGeometry, layers: u32, width: u32, height: u32, samples: u32, lo: u64, hi: u64, word: u32, xor_bytes: u32) -> Result<Vec<(u8, Vec<AreaRect>)>, &'static str> {
    dword_run_in(g, layers, lo, hi)?;
    let elem = fmask_elem_log2(samples);
    let per_slice = g.blocks_x * g.blocks_y;
    let mut by_nibble: [Vec<(u32, u32, u32)>; 16] = Default::default();
    for b in lo / g.block_bytes..=(hi - 1) / g.block_bytes {
        let (layer, index) = ((b / per_slice) as u32, b % per_slice);
        let (bx, by) = ((index % g.blocks_x) as u32, (index / g.blocks_x) as u32);
        let tiles = metapattern::cmask_tiles(elem, layer).ok_or(name::EXTENT_UNPROVEN)?;
        let (start, end) = (lo.max(b * g.block_bytes) - b * g.block_bytes, hi.min((b + 1) * g.block_bytes) - b * g.block_bytes);
        for jb in start..end {
            let byte = ((word >> (8 * ((jb & 3) as u32))) & 0xFF) as u8;
            for half in 0..2u64 {
                let tile = tiles[(((jb ^ u64::from(xor_bytes)) * 2 + half) as usize)];
                let (tx, ty) = ((tile & 127) as u32, (tile >> 7) as u32);
                let (x, y) = (bx * g.block_w + tx * metapattern::CMASK_TILE, by * g.block_h + ty * metapattern::CMASK_TILE);
                if x < width && y < height {
                    by_nibble[((byte >> (4 * half)) & 0xF) as usize].push((layer, y, x));
                }
            }
        }
    }
    let mut out = Vec::new();
    for (nibble, pts) in by_nibble.into_iter().enumerate() {
        if pts.is_empty() {
            continue;
        }
        out.push((nibble as u8, merge_cells(pts, metapattern::CMASK_TILE, metapattern::CMASK_TILE, width, height)));
    }
    Ok(out)
}

/// What a CMASK fill piece does to the tiles it covers (`cmask_plan`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CmaskPlan {
    /// Tiles in the clear registers' fast clear state (`CmaskState::ColorClearReg`): cleared to the registers' colour.
    pub clear: Vec<AreaRect>,
    /// Tiles whose FMASK reads sample 0 with no clear of the colour beside it (`CmaskState::Fmask0ColorExpanded`): the samples are gathered from sample 0.
    pub gather0: Vec<AreaRect>,
    /// Some tile is in a state that leaves the colours as they are.
    pub unchanged: bool,
}

/// The state a CMASK nibble means (`cmask_state` of the word that has it in every nibble).
pub fn cmask_nibble_state(nibble: u8, samples: u32) -> Result<CmaskState, &'static str> {
    cmask_state(u32::from(nibble) * 0x1111_1111, samples)
}

/// A CMASK fill piece `lo..hi` of `word`, tile by tile (Mesa `ac_descriptors.h` states of each nibble, placed by [`cmask_tiles_in`]): which tiles are cleared to the registers' colour,
/// which are gathered from sample 0 and whether some are left as they are. `beside_dcc`: the target has DCC, whose clear is the colour's (the registers' clear state is illegal
/// beside DCC and stays `CMASK_FMASK_FILL_UNMODELED`; "FMASK cleared to 0" is then no gather, the colours being the DCC clear's). A nibble no source names is its own refusal (the
/// first by value among the nibbles that sit on a tile of the picture). Whole blocks of one nibble need no placement: [`blocks_area`]. `geometry` is needed only for a piece
/// that changes a tile; a piece whose every nibble leaves the colours alone needs none.
#[allow(clippy::too_many_arguments)]
pub fn cmask_plan(geometry: &Result<MetaGeometry, &'static str>, layers: u32, width: u32, height: u32, samples: u32, lo: u64, hi: u64, word: u32, beside_dcc: bool,
    xor_bytes: u32) -> Result<CmaskPlan, &'static str> {
    let acts = |nibble: u8| -> Result<(bool, bool, bool), &'static str> {
        // (clear, gather0, unchanged)
        Ok(match cmask_nibble_state(nibble, samples)? {
            CmaskState::ColorClearReg if beside_dcc => return Err(name::CMASK_FMASK_FILL_UNMODELED),
            CmaskState::ColorClearReg => (true, false, false),
            CmaskState::Fmask0ColorExpanded if beside_dcc => (false, false, true),
            CmaskState::Fmask0ColorExpanded => (false, true, false),
            CmaskState::Uncompressed { .. } => (false, false, true),
        })
    };
    let uniform = word == (word & 0xF) * 0x1111_1111;
    let g = match geometry {
        Ok(g) => g,
        Err(why) => {
            // No geometry: only a piece that touches no tile's colour can be answered, whichever tile each nibble is for.
            let mut plan = CmaskPlan::default();
            for k in 0..8 {
                match acts(((word >> (4 * k)) & 0xF) as u8) {
                    Ok((false, false, true)) => plan.unchanged = true,
                    Ok(_) => return Err(why),
                    Err(e) => return Err(e),
                }
            }
            return Ok(plan);
        }
    };
    let aligned = lo % g.block_bytes == 0 && hi % g.block_bytes == 0;
    let groups: Vec<(u8, Vec<AreaRect>)> = if uniform && aligned {
        vec![((word & 0xF) as u8, blocks_area(g, layers, width, height, lo, hi)?)]
    } else {
        cmask_tiles_in(g, layers, width, height, samples, lo, hi, word, xor_bytes)?
    };
    let mut plan = CmaskPlan::default();
    for (nibble, rects) in groups {
        let (clear, gather0, unchanged) = acts(nibble)?;
        if clear {
            plan.clear.extend(rects);
        } else if gather0 {
            plan.gather0.extend(rects);
        } else if unchanged {
            plan.unchanged = true;
        }
    }
    Ok(plan)
}

/// What FMASK element `i` of a dword is (`fmask_lane_maps`): the map of the element, for each of the dword's four bytes when the element is a byte.
pub fn fmask_lane_maps(word: u32, samples: u32) -> Result<[SampleMap; 4], &'static str> {
    let one = |v: u32| -> Result<SampleMap, &'static str> {
        let expand = |bits: u32, count: u32| (0..count).fold(0u32, |acc, i| acc | (((v >> (bits * i)) & ((1 << bits) - 1)) << (4 * i)));
        match samples {
            2 if v > 3 => Err(name::FMASK_CODE_UNNAMED),
            2 => Ok(SampleMap { samples, nibbles: expand(1, 2) }),
            4 => Ok(SampleMap { samples, nibbles: expand(2, 4) }),
            _ => Err(name::EXTENT_UNPROVEN),
        }
    };
    match samples {
        2 | 4 => {
            let mut lanes = [SampleMap::zero(samples); 4];
            for (l, lane) in lanes.iter_mut().enumerate() {
                *lane = one((word >> (8 * l)) & 0xFF)?;
            }
            Ok(lanes)
        }
        8 if (0..8).any(|i| (word >> (4 * i)) & 0xF > 7) => Err(name::FMASK_CODE_UNNAMED),
        8 => Ok([SampleMap { samples, nibbles: word }; 4]),
        _ => Err(name::EXTENT_UNPROVEN),
    }
}

/// One gather the FMASK fill piece asks: the pixels `(x + i * step, y + j * step)` of each rectangle (`i < w`, `j < h`; `step` 1 is the plain rectangle) are gathered through `map`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LaneGather {
    pub map: SampleMap,
    pub step: u32,
    pub rects: Vec<AreaRect>,
}

/// The pixels of the FMASK bytes `lo..hi` of a plane (offsets from its origin), each placed by the FMASK's own swizzle pattern (`metapattern::fmask_elements`, an element of
/// `GetFmaskBpp / 8` bytes of any size the table has): rectangles of pixels and the unit `(width, height)` of pixels they are made of, the surface rule of `Lib::ComputeFmaskInfo` for every element
/// size: the 2 by 2 quad one dword of 1 byte elements is, the pair of pixels a dword of 2 byte elements is, or one pixel (a dword of a 4 byte element, or the 2 or 4 dwords of an element of 8 or
/// 16 bytes). A run that is not whole dwords (and for an element above 4 bytes not whole elements) is `FILL_PARTIAL`. `xor_bytes` is the plane's pipe/bank xor ([`plane_origin`]): the byte stored at
/// `jb` of a block holds what addrlib puts at `jb ^ xor_bytes`. Padding outside the picture is dropped. No cap on the rectangles.
#[allow(clippy::too_many_arguments)]
pub fn fmask_units_in(g: &MetaGeometry, layers: u32, width: u32, height: u32, samples: u32, lo: u64, hi: u64, xor_bytes: u32) -> Result<((u32, u32), Vec<AreaRect>), &'static str> {
    fmask_units_of(g, layers, width, height, fmask_elem_log2(samples), lo, hi, xor_bytes)
}

/// [`fmask_units_in`] for an element of `1 << elem` bytes (the FMASK surface rule is the same for every size the pattern table has; an element no row has is `EXTENT_UNPROVEN`).
#[allow(clippy::too_many_arguments)]
pub fn fmask_units_of(g: &MetaGeometry, layers: u32, width: u32, height: u32, elem: u32, lo: u64, hi: u64, xor_bytes: u32) -> Result<((u32, u32), Vec<AreaRect>), &'static str> {
    dword_run_in(g, layers, lo, hi)?;
    let unit = metapattern::fmask_dword_unit(elem).ok_or(name::EXTENT_UNPROVEN)?;
    // Whole elements: a dword of an element above 4 bytes is not placed alone.
    let step = 4u64.max(1u64 << elem);
    if lo % step != 0 || hi % step != 0 {
        return Err(name::FILL_PARTIAL);
    }
    let per_slice = g.blocks_x * g.blocks_y;
    let mut pts: Vec<(u32, u32, u32)> = Vec::new();
    for b in lo / g.block_bytes..=(hi - 1) / g.block_bytes {
        let (layer, index) = ((b / per_slice) as u32, b % per_slice);
        let (bx, by) = ((index % g.blocks_x) as u32, (index / g.blocks_x) as u32);
        let elems = metapattern::fmask_elements(elem, layer).ok_or(name::EXTENT_UNPROVEN)?;
        // The offset bits the block's position adds (a pattern that names a bit above its block: elements of 8 and 16 bytes); 0 for the 1, 2 and 4 byte elements.
        let block_xor = u64::from(metapattern::fmask_block_xor(elem, bx * g.block_w, by * g.block_h).ok_or(name::EXTENT_UNPROVEN)?) ^ u64::from(xor_bytes);
        let (start, end) = (lo.max(b * g.block_bytes) - b * g.block_bytes, hi.min((b + 1) * g.block_bytes) - b * g.block_bytes);
        for jb in (start..end).step_by(step as usize) {
            let e = elems[((jb ^ block_xor) >> elem) as usize];
            let (x, y) = (bx * g.block_w + (e & 0xFF) as u32, by * g.block_h + (e >> 8) as u32);
            if x < width && y < height {
                pts.push((layer, y, x));
            }
        }
    }
    Ok((unit, merge_cells(pts, unit.0, unit.1, width, height)))
}

/// The gathers an FMASK fill piece `lo..hi` of `word` asks, from the maps its bytes hold (`fmask_lane_maps`): identity maps ask none. All four bytes of a dword the same map (and 8 sample
/// elements, a dword each) is one gather over the pixels of the piece; bytes that differ are four pixels of a 2 by 2 quad, each lane its own gather of every second pixel of every second
/// row (`step` 2) over the quads of the piece. A piece of whole blocks needs no placement ([`blocks_area`]) when its bytes agree. `xor_bytes` is the plane's pipe/bank xor ([`plane_origin`]).
/// No cap on the rectangles (a gather over more than `msaaimg::GATHER_RECT_DISPATCHES` is the region form). Cost: one pass over the dwords of the piece.
#[allow(clippy::too_many_arguments)]
pub fn fmask_gathers(geometry: &Result<MetaGeometry, &'static str>, layers: u32, width: u32, height: u32, samples: u32, lo: u64, hi: u64, word: u32,
    xor_bytes: u32) -> Result<Vec<LaneGather>, &'static str> {
    let lanes = fmask_lane_maps(word, samples)?;
    if lanes.iter().all(|m| m.is_identity()) {
        return Ok(Vec::new());
    }
    let g = geometry.as_ref().map_err(|why| *why)?;
    let agree = lanes.iter().all(|m| *m == lanes[0]);
    let whole = lo % g.block_bytes == 0 && hi % g.block_bytes == 0;
    if agree && whole {
        return Ok(vec![LaneGather { map: lanes[0], step: 1, rects: blocks_area(g, layers, width, height, lo, hi)? }]);
    }
    let (unit, rects) = fmask_units_in(g, layers, width, height, samples, lo, hi, xor_bytes)?;
    if agree {
        // One dword is one `unit` of pixels: a quad of 1 byte elements, one pixel of the 4 byte elements of 8 samples.
        return Ok(vec![LaneGather { map: lanes[0], step: 1, rects }]);
    }
    debug_assert_eq!(unit, (2, 2), "bytes that differ are the lanes of a quad");
    let mut out = Vec::new();
    for (l, map) in lanes.iter().enumerate() {
        if map.is_identity() {
            continue;
        }
        let (ox, oy) = ((l & 1) as u32, (l >> 1) as u32);
        let rects: Vec<AreaRect> = rects.iter().filter_map(|r| {
            let (w, h) = (cells_in(r.x + r.w, r.x + ox, 2), cells_in(r.y + r.h, r.y + oy, 2));
            (w > 0 && h > 0).then_some(AreaRect { layer: r.layer, x: r.x + ox, y: r.y + oy, w, h })
        }).collect();
        if !rects.is_empty() {
            out.push(LaneGather { map: *map, step: 2, rects });
        }
    }
    Ok(out)
}

/// The pixels the DCC key bytes `lo..hi` of a plane (offsets from its origin) hold the state of, for a one sample 2D surface of `1 << elem_log2` byte pixels and the pipe alignment
/// `pipe_aligned` (`HwlComputeDccAddrFromCoord`, `metapattern::dcc_cells`): a key byte is `256 >> elem_log2` pixels in cells of the pattern's own grid, so a run at any byte offset is placed (the
/// key is a byte; there is no dword rule for DCC). `xor_bytes` is the plane's pipe xor ([`plane_origin`]): the byte stored at `jb` of a block is the key addrlib puts at `jb ^ xor_bytes`.
/// A run outside the plane is `FILL_PARTIAL`. Padding outside the picture is dropped. No cap on the rectangles. Cost: one pass over the bytes of the run and a sort of its cells.
#[allow(clippy::too_many_arguments)]
pub fn dcc_cells_in(g: &MetaGeometry, layers: u32, width: u32, height: u32, elem_log2: u32, pipe_aligned: bool, lo: u64, hi: u64, xor_bytes: u32) -> Result<Vec<AreaRect>, &'static str> {
    let total = g.slice_bytes() * layers.max(1) as u64;
    if lo >= hi || hi > total {
        return Err(name::FILL_PARTIAL);
    }
    let per_slice = g.blocks_x * g.blocks_y;
    let mut cell = (1, 1);
    let mut pts: Vec<(u32, u32, u32)> = Vec::new();
    for b in lo / g.block_bytes..=(hi - 1) / g.block_bytes {
        let (layer, index) = ((b / per_slice) as u32, b % per_slice);
        let (bx, by) = ((index % g.blocks_x) as u32, (index / g.blocks_x) as u32);
        let map = metapattern::dcc_cells(elem_log2, pipe_aligned, layer).ok_or(name::EXTENT_UNPROVEN)?;
        cell = map.cell;
        let (start, end) = (lo.max(b * g.block_bytes) - b * g.block_bytes, hi.min((b + 1) * g.block_bytes) - b * g.block_bytes);
        for jb in start..end {
            let key = (jb ^ u64::from(xor_bytes)) as usize;
            for c in &map.cells[map.start[key] as usize..map.start[key + 1] as usize] {
                let (x, y) = (bx * g.block_w + (u32::from(*c & 0xFF)) * cell.0, by * g.block_h + (u32::from(*c >> 8)) * cell.1);
                if x < width && y < height {
                    pts.push((layer, y, x));
                }
            }
        }
    }
    Ok(merge_cells(pts, cell.0, cell.1, width, height))
}

// ---------------------------------------------------------------------------------------------
// DCC clear codes
// ---------------------------------------------------------------------------------------------

/// A DCC clear code.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DccCode {
    /// 0x00: every bit 0.
    C0000,
    /// 0x40: colour channels 0, alpha 1.
    C0001,
    /// 0x80: colour channels 1, alpha 0.
    C1110,
    /// 0xC0: every channel 1.
    C1111,
    /// 0x20: the colour is in CB_COLORn_CLEAR_WORD0/1.
    Register,
}

/// The code a fill word of the DCC memory means: its four bytes are one byte (`DCC_CODE`), and that byte is a clear code.
pub fn dcc_code(word: u32) -> Result<DccCode, &'static str> {
    let b = (word & 0xFF) as u8;
    if word != u32::from_ne_bytes([b; 4]) {
        return Err(name::DCC_CODE_UNKNOWN);
    }
    match b {
        0x00 => Ok(DccCode::C0000),
        0x40 => Ok(DccCode::C0001),
        0x80 => Ok(DccCode::C1110),
        0xC0 => Ok(DccCode::C1111),
        0x20 => Ok(DccCode::Register),
        0x10 => Err(name::DCC_COMP_TO_SINGLE),
        0xFF => Err(name::DCC_UNCOMPRESSED),
        _ => Err(name::DCC_CODE_UNKNOWN),
    }
}

/// The state a CMASK fill word puts the plane's tiles in. AMD's drivers write one 4 bit code in every nibble of the word
/// (Mesa `ac_descriptors.h`, `DUPL_4BITS_IN_DWORD`): the code is `fmask | color << 2`, the FMASK's compression code and the colour
/// state (`CMASK_MSAA_CODE(fmask, color)`). PAL's register enum `CmaskCode` (`gfx9_plus_merged_enum.h`, gfx9 and later) names the same 16 codes
/// `CMASK_CLR<color>_F<fmask>` (`F0`, `F1`, `F2`, `FX` for 0 to 3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CmaskState {
    /// `CMASK_MSAA_FMASK_CLEAR_0_COLOR_CLEAR_REG` (0x0), and `CMASK_NOAA_COLOR_CLEAR_REG` for one sample: the tiles are fast cleared, and their colour is in
    /// CB_COLORn_CLEAR_WORD0/1. This is the clear.
    ColorClearReg,
    /// `CMASK_MSAA_FMASK_CLEAR_0_COLOR_EXPANDED` (0xC): the colour is in the colour data (decided by DCC when it is on) and the FMASK reads sample 0 for
    /// every logical sample ("FMASK fast clear": Mesa `ac_descriptors.h`, "cleared to 0: All logical samples map to physical sample 0"). Mesa
    /// `radv_get_cmask_fast_clear_value` writes it beside the DCC clear of an image that has both: the colour is uniform there, so sample 0 is every sample.
    Fmask0ColorExpanded,
    /// `CMASK_2x/4x/8xMSAA_FMASK_UNCOMPRESSED_COLOR_EXPANDED` (0xD, 0xE, 0xF) and, for one sample, `CMASK_NOAA_COLOR_EXPANDED` (0xF, `samples` 1): the
    /// colour is in the colour data and the FMASK image is read as stored (the layout transition that initialises or expands the plane, Mesa
    /// `radv_init_color_image_metadata`; "Uncompressed doesn't mean expanded ... FMASK compression only affects bandwidth, not stored values"). The
    /// engine's image holds the colours as they are in memory: the fill changes none. `samples` is the count the code is for.
    Uncompressed { samples: u32 },
}

/// The state a CMASK fill word means for a target of `samples` samples (Mesa `ac_descriptors.h` CMASK codes, PAL `CmaskCode`) when all its nibbles are one code. A word
/// whose nibbles differ puts neighbouring tiles in different states, which [`cmask_plan`] places tile by tile (addrlib's pattern tables); here it is `CMASK_FMASK_FILL_UNMODELED`:
/// the word is not one state. The one sample
/// codes `CMASK_NOAA_*` are Mesa's gfx6-9 driver states; they are the codes `CLR00_F0` and `CLR11_FX` of the register enum, which the register database
/// carries for gfx10 too (best evidence, G391), so one sample takes 0x0 and 0xF. A code no source gives a meaning for is `CMASK_CODE_UNNAMED`.
pub fn cmask_state(word: u32, samples: u32) -> Result<CmaskState, &'static str> {
    let nibble = word & 0xF;
    if word != nibble * 0x1111_1111 {
        return Err(name::CMASK_FMASK_FILL_UNMODELED);
    }
    match (nibble, samples) {
        (0x0, _) => Ok(CmaskState::ColorClearReg),
        (0xF, 0 | 1) => Ok(CmaskState::Uncompressed { samples: 1 }),
        (0xC, 2..) => Ok(CmaskState::Fmask0ColorExpanded),
        (0xD, 2) | (0xE, 4) | (0xF, 8) => Ok(CmaskState::Uncompressed { samples }),
        _ => Err(name::CMASK_CODE_UNNAMED),
    }
}

/// What an FMASK element maps: logical sample `i` reads physical sample `(nibbles >> 4 * i) & 0xF` (Mesa `ac_descriptors.h`: the FMASK holds sample indices
/// "that map logical samples to physical samples"; "FMASK value 0 means all logical samples map to physical sample 0").
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SampleMap {
    pub samples: u32,
    pub nibbles: u32,
}

impl SampleMap {
    /// Logical sample `i`'s physical sample.
    pub fn physical(&self, i: u32) -> u32 {
        (self.nibbles >> (4 * i)) & 0xF
    }

    /// Every logical sample reads its own physical sample ("0x76543210, 0x3210, and 0x10 are identity mappings for 8 samples, 4 samples, and 2 samples").
    /// On the engine's image, which keeps every sample as it is, the fill changes none.
    pub fn is_identity(&self) -> bool {
        (0..self.samples).all(|i| self.physical(i) == i)
    }

    /// Every logical sample reads physical sample 0 (CMASK "FMASK cleared to 0", and FMASK value 0).
    pub fn zero(samples: u32) -> SampleMap {
        SampleMap { samples, nibbles: 0 }
    }
}

/// The map an FMASK fill word puts in the elements it fills, for a target of `samples` (2, 4 or 8) samples and as many fragments (Mesa
/// `ac_descriptors.h`: "8x MSAA stores 8 4-bit sample indices (only using range [0, 7]) in FMASK that map logical samples to physical samples, 4x MSAA stores
/// 4 2-bit sample indices (range [0, 3]), and 2x MSAA stores 2 1-bit sample indices"; the expanded values `FMASK_2xMSAA_EXPANDED` 0x02 and
/// `FMASK_4xMSAA_EXPANDED` 0xE4 are bytes, `FMASK_8xMSAA_EXPANDED` is a dword). The element is `GetFmaskBpp / 8` bytes (`fmask_bpp`): 8 samples fill whole
/// dwords, so every pixel has the word's map; 2 and 4 samples are a byte each and a fill writes the dword's four bytes in turn, so the bytes of one word are
/// four pixels' elements ([`fmask_lane_maps`], placed by [`fmask_gathers`]): this is the word as ONE map for every pixel, so a word whose bytes differ is
/// `CMASK_FMASK_FILL_UNMODELED` here. An index no source defines is `FMASK_CODE_UNNAMED`; a sample count with no FMASK is `EXTENT_UNPROVEN`.
pub fn fmask_map(word: u32, samples: u32) -> Result<SampleMap, &'static str> {
    let byte = word & 0xFF;
    let uniform = word == byte * 0x0101_0101;
    let expand = |bits: u32, count: u32, v: u32| (0..count).fold(0u32, |acc, i| acc | (((v >> (bits * i)) & ((1 << bits) - 1)) << (4 * i)));
    match samples {
        2 | 4 if !uniform => Err(name::CMASK_FMASK_FILL_UNMODELED),
        2 if byte > 3 => Err(name::FMASK_CODE_UNNAMED),
        2 => Ok(SampleMap { samples, nibbles: expand(1, 2, byte) }),
        4 => Ok(SampleMap { samples, nibbles: expand(2, 4, byte) }),
        8 if (0..8).any(|i| (word >> (4 * i)) & 0xF > 7) => Err(name::FMASK_CODE_UNNAMED),
        8 => Ok(SampleMap { samples, nibbles: word }),
        _ => Err(name::EXTENT_UNPROVEN),
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Num {
    Unorm,
    Snorm,
    Uint,
    Sint,
    Float,
    Srgb,
}

/// A format of four components of one width, in the order the Vulkan format names them (R, G, B, A): the number
/// kind and the component width in bits.
fn rgba(format: vk::Format) -> Option<(Num, u32)> {
    use vk::Format as F;
    Some(match format {
        F::R8G8B8A8_UNORM => (Num::Unorm, 8),
        F::R8G8B8A8_SNORM => (Num::Snorm, 8),
        F::R8G8B8A8_UINT => (Num::Uint, 8),
        F::R8G8B8A8_SINT => (Num::Sint, 8),
        F::R8G8B8A8_SRGB => (Num::Srgb, 8),
        F::R16G16B16A16_UNORM => (Num::Unorm, 16),
        F::R16G16B16A16_SNORM => (Num::Snorm, 16),
        F::R16G16B16A16_UINT => (Num::Uint, 16),
        F::R16G16B16A16_SINT => (Num::Sint, 16),
        F::R16G16B16A16_SFLOAT => (Num::Float, 16),
        F::R32G32B32A32_UINT => (Num::Uint, 32),
        F::R32G32B32A32_SINT => (Num::Sint, 32),
        F::R32G32B32A32_SFLOAT => (Num::Float, 32),
        _ => return None,
    })
}

fn is_int(format: vk::Format) -> bool {
    super::images::format_table::is_integer_color(format)
}

/// A clear value of `num` and `width` whose four channels are `v` (1 = the "1" of the format, 0 = zero).
fn one_or_zero(num: Num, width: u32, v: [bool; 4]) -> vk::ClearColorValue {
    match num {
        Num::Unorm | Num::Snorm | Num::Float | Num::Srgb => vk::ClearColorValue { float32: v.map(|b| if b { 1.0 } else { 0.0 }) },
        Num::Uint => {
            let max = if width >= 32 { u32::MAX } else { (1u32 << width) - 1 };
            vk::ClearColorValue { uint32: v.map(|b| if b { max } else { 0 }) }
        }
        Num::Sint => {
            let max = if width >= 32 { i32::MAX } else { (1i32 << (width - 1)) - 1 };
            vk::ClearColorValue { int32: v.map(|b| if b { max } else { 0 }) }
        }
    }
}

/// The 16 bit float `h` as an f32 (exact).
fn f16_to_f32(h: u16) -> f32 {
    let (s, e, m) = ((h >> 15) as u32, ((h >> 10) & 0x1F) as u32, (h & 0x3FF) as u32);
    let bits = match (e, m) {
        (0, 0) => s << 31,
        (0, m) => {
            // A subnormal: normalize.
            let shift = m.leading_zeros() - 21;
            let m2 = (m << shift) & 0x3FF;
            (s << 31) | ((113 - shift) << 23) | (m2 << 13)
        }
        (0x1F, m) => (s << 31) | (0xFF << 23) | (m << 13),
        (e, m) => (s << 31) | ((e + 112) << 23) | (m << 13),
    };
    f32::from_bits(bits)
}

/// The value a register clear (0x20) holds: CB_COLORn_CLEAR_WORD0/1 are the packed colour bits in the format
/// (PAL `gfx9MaskRam.h`: "Packed fast-clear color bits"). Component `i` is bits `i*w..(i+1)*w` of the 64 bit word (the
/// standard swap: R in the lowest bits), unpacked to the value the format means, then packed again as Vulkan converts a
/// clear value; the bits must come back unchanged.
fn register_value(num: Num, width: u32, words: [u32; 2]) -> Result<vk::ClearColorValue, &'static str> {
    if width * 4 > 64 {
        return Err(name::CLEAR_WORD_UNPROVEN);
    }
    let all = words[0] as u64 | (words[1] as u64) << 32;
    let mask = (1u64 << width) - 1;
    let comp = |i: u32| ((all >> (i * width)) & mask) as u32;
    let signed = |c: u32| ((c << (32 - width)) as i32) >> (32 - width);
    match num {
        // Vulkan: an integer clear value is used as is (it is in the format's range here by construction).
        Num::Uint => Ok(vk::ClearColorValue { uint32: [comp(0), comp(1), comp(2), comp(3)] }),
        Num::Sint => Ok(vk::ClearColorValue { int32: [signed(comp(0)), signed(comp(1)), signed(comp(2)), signed(comp(3))] }),
        Num::Unorm => {
            let max = mask as f32;
            let f = [0, 1, 2, 3].map(|i| comp(i) as f32 / max);
            // Vulkan converts a float to unorm as round(f * max): it must give the code back.
            if (0..4).any(|i| (f[i as usize] * max).round() as u32 != comp(i)) {
                return Err(name::CLEAR_INEXACT);
            }
            Ok(vk::ClearColorValue { float32: f })
        }
        Num::Snorm => {
            let max = (mask >> 1) as f32;
            let f = [0, 1, 2, 3].map(|i| (signed(comp(i)) as f32 / max).max(-1.0));
            // The most negative code is -1.0 on conversion back, which is -max: not the same code.
            if (0..4).any(|i| (f[i as usize] * max).round() as i32 != signed(comp(i))) {
                return Err(name::CLEAR_INEXACT);
            }
            Ok(vk::ClearColorValue { float32: f })
        }
        Num::Float if width == 16 => {
            let f = [0, 1, 2, 3].map(|i| f16_to_f32(comp(i) as u16));
            // Every 16 bit float is an exact f32 and converts back to its own bits; a NaN has no one set of bits.
            if f.iter().any(|v| v.is_nan()) {
                return Err(name::CLEAR_INEXACT);
            }
            Ok(vk::ClearColorValue { float32: f })
        }
        Num::Float | Num::Srgb => Err(name::CLEAR_WORD_UNPROVEN),
    }
}

/// Number of colour words that contain the four packed components.
pub(super) fn register_clear_words(format: vk::Format) -> Option<u32> {
    let (_, width) = rgba(format)?;
    match width * 4 {
        1..=32 => Some(1),
        33..=64 => Some(2),
        _ => None,
    }
}

/// The clear a DCC code asks for, on a colour target of `format`. `comp_swap`: CB_COLORn_INFO.COMP_SWAP; `words`:
/// CB_COLORn_CLEAR_WORD0/1 (used by the register code only).
pub fn dcc_clear(code: DccCode, format: vk::Format, comp_swap: u32, words: Option<[u32; 2]>) -> Result<vk::ClearColorValue, &'static str> {
    match code {
        // Every bit 0 is zero in every colour format.
        DccCode::C0000 => Ok(if is_int(format) { vk::ClearColorValue { uint32: [0; 4] } } else { vk::ClearColorValue { float32: [0.0; 4] } }),
        DccCode::C0001 | DccCode::C1110 | DccCode::C1111 => {
            // Mixed codes need channel 3 to be alpha. All-one is independent of component order.
            let (num, width) = match rgba(format) {
                Some(f) if comp_swap == 0 || code == DccCode::C1111 => f,
                _ => return Err(name::DCC_ALPHA_UNPROVEN),
            };
            let v = match code {
                DccCode::C0001 => [false, false, false, true],
                DccCode::C1110 => [true, true, true, false],
                _ => [true; 4],
            };
            Ok(one_or_zero(num, width, v))
        }
        DccCode::Register => match (rgba(format), words) {
            (Some((num, width)), Some(words)) if comp_swap == 0 => register_value(num, width, words),
            _ => Err(name::CLEAR_WORD_UNPROVEN),
        },
    }
}

/// The layouts (the T# format's name without its number suffix: `8_8_8_8` of `8_8_8_8_UNORM`) that name a colour target's
/// `FORMAT` (Mesa register database `gfx103.json`, enum `ColorFormat`: COLOR_8, COLOR_16, COLOR_8_8, COLOR_32, COLOR_16_16,
/// COLOR_10_11_11, COLOR_11_11_10, COLOR_10_10_10_2, COLOR_2_10_10_10, COLOR_8_8_8_8, COLOR_32_32, COLOR_16_16_16_16,
/// COLOR_32_32_32_32, COLOR_5_6_5, COLOR_1_5_5_5, COLOR_5_5_5_1, COLOR_4_4_4_4, COLOR_8_24, COLOR_24_8, COLOR_X24_8_32_FLOAT,
/// COLOR_5_9_9_9). The enum has no 32_32_32, no block-compressed layout and none of the other T# layouts. The T# names come from
/// `rdna::format` (Mesa `gfx10-rsrc.json`, `GFX10_FORMAT`), the same table every T# of the engine is read through.
const COLOR_LAYOUTS: [&str; 21] = [
    "8", "16", "8_8", "32", "16_16", "10_11_11", "11_11_10", "10_10_10_2", "2_10_10_10", "8_8_8_8", "32_32", "16_16_16_16", "32_32_32_32", "5_6_5", "1_5_5_5", "5_5_5_1", "4_4_4_4",
    "8_24", "24_8", "X24_8_32", "5_9_9_9",
];

/// The colour layouts whose channels have no "1" of their own for a clear code to name: a shared exponent (5_9_9_9: the three
/// channels share one exponent) and the depth and stencil packings (8_24, 24_8, X24_8_32). A target writes them (they are in
/// `COLOR_LAYOUTS`), but no source in the engine's hand says what a DCC code's "1" is in them.
const NO_ONE_LAYOUTS: [&str; 4] = ["5_9_9_9", "8_24", "24_8", "X24_8_32"];

/// The number kind of a T# format that has a value for "1" and the colour target of the engine can write: not USCALED or SSCALED
/// (a scaled integer is no colour attachment: the engine's colour-target table, `COLOR_STD`, admits neither, and Vulkan names no
/// colour-attachment support for them).
fn view_num(n: rdna::format::Num) -> Option<Num> {
    use rdna::format::Num as N;
    Some(match n {
        N::Unorm => Num::Unorm,
        N::Snorm => Num::Snorm,
        N::Uint => Num::Uint,
        N::Sint => Num::Sint,
        N::Float => Num::Float,
        N::Srgb => Num::Srgb,
        N::Uscaled | N::Sscaled => return None,
    })
}

/// The stored channel (index into `rdna::format::Format::bits`: 0 is the least significant bits) that is the one narrower channel of a
/// four channel layout, if there is exactly one: 2_10_10_10 (3), 10_10_10_2 (0), 1_5_5_5 (3), 5_5_5_1 (0). A layout whose channels all
/// have one width (8_8_8_8, 16_16_16_16, 4_4_4_4, 32_32_32_32) has none.
fn narrow_channel(bits: [u32; 4], n: usize) -> Option<usize> {
    if n != 4 {
        return None;
    }
    let min = *bits.iter().min()?;
    let mut at = (0..4).filter(|&i| bits[i] == min);
    let first = at.next()?;
    (at.next().is_none() && bits.iter().filter(|&&b| b != min).count() == 3).then_some(first)
}

/// The stored channel a mixed DCC code (0x40, 0x80) calls alpha, for a layout of `n` channels (2 or 4) and the T#'s "Alpha is on MSB" bit.
///
/// Mesa `si_clear.c` `gfx8_get_dcc_clear_parameters` (AMD, `alpha_channel`, a stored channel index): three channels have none
/// (`-1`), otherwise "if alpha is on the MSB: `nr_channels - 1`, otherwise `0`". The bit is `ac_alpha_is_on_msb` (`ac_formats.c`:
/// false exactly when the format's component swap is SWAP_STD_REV or SWAP_ALT_REV, the reversed ones; `ac_translate_colorswap`),
/// which the driver puts in T# word 6 bit 22 (RDNA2 ISA Table 45: "Set to 1 if the surface's component swap is not reversed (DCC)").
/// DST_SEL is the sampling view's mapping only: the DCC code names a stored channel, so the position needs neither the ledger nor the
/// target (the texture is the first user of the image) nor DST_SEL. The layout is the cross check: a layout with one narrow channel
/// (`narrow_channel`; `ac_get_cb_format` maps `HAS_SIZE(2, 10, 10, 10)` to COLOR_10_10_10_2 and `HAS_SIZE(10, 10, 10, 2)` to
/// COLOR_2_10_10_10, the 1 and 5 bit forms likewise) has its alpha there, so a bit that puts the alpha on any other channel names
/// no channel (`texture_dcc_alpha_layout_unproven`). Cost: a few comparisons once per texture made.
fn mixed_alpha_channel(bits: [u32; 4], n: usize, alpha_on_msb: bool) -> Result<usize, &'static str> {
    if n != 2 && n != 4 {
        return Err(name::TEXTURE_DCC_ALPHA_UNPROVEN);
    }
    let alpha = if alpha_on_msb { n - 1 } else { 0 };
    match narrow_channel(bits, n) {
        Some(narrow) if narrow != alpha => Err(name::TEXTURE_DCC_ALPHA_LAYOUT_UNPROVEN),
        _ => Ok(alpha),
    }
}

/// The clear a DCC code asks for on a texture whose T# names the gfx10 FORMAT `format`, with no writing target to say its
/// format or registers (the texture is the first user of the image: a proven fill of its metadata made the clear). `alpha_on_msb`
/// is the T#'s own word 6 bit 22 (see `mixed_alpha_channel`). The channels come from the engine's own T# format table
/// (`rdna::format::gfx10`: widths from the least significant bits up, and the number kind), so every format the T# can name is
/// judged by one rule, not by a hand-picked list. The value is in STORED channel order (index 0 is the least significant channel):
/// a caller whose Vulkan format holds the channels in another order permutes it (`vkformat::NativeFormat::chan`).
///
/// "1" is the format's own one, read through the T#'s number kind: 1.0 for a normalized, float or sRGB channel, the maximum for an
/// unsigned and the maximum of size minus one bits for a signed integer channel (Mesa `si_clear.c`,
/// `gfx8_get_dcc_clear_parameters`: the codes are chosen only when each channel's clear is 0 or exactly that one). From Raven2 on
/// the code alone carries the value (`si_clear.c`: only chips predating Raven2 need the codes to match the clear registers), so no
/// register is read.
///
/// The refusals, each a name that proves only what it says:
/// * `texture_dcc_clear_format_unproven`: the format is none a colour target writes (its layout is no `ColorFormat` value, so a
///   block-compressed one, 32_32_32 and the rest; or a scaled number kind): no surface of that format was cleared through DCC.
/// * `texture_dcc_clear_value_unproven`: a layout a target writes but whose channels have no "1" a code names (`NO_ONE_LAYOUTS`).
/// * `texture_dcc_register_clear_unread`: code 0x20, the colour is in the writing target's `CB_COLORn_CLEAR_WORD`, which a T# cannot read.
/// * `texture_dcc_alpha_unproven`: a mixed code (0x40, 0x80) on a format with one channel (colour and alpha are the one channel) or
///   three (no alpha).
/// * `texture_dcc_alpha_layout_unproven`: a mixed code on a layout with one narrow channel when the bit puts the alpha elsewhere.
///
/// A mixed code names its alpha channel by `mixed_alpha_channel`: the most significant stored channel when the swap is not reversed,
/// channel 0 when it is. All ones (0xC0) names no channel and is independent of the swap. Code 0x00 is zero in every format (the
/// same value `dcc_clear` gives a target).
/// Cost: none per frame; one table lookup and a few comparisons once when the image is made.
pub fn dcc_clear_view(code: DccCode, format: u16, alpha_on_msb: bool) -> Result<vk::ClearColorValue, &'static str> {
    let info = rdna::format::gfx10(format);
    if code == DccCode::C0000 {
        // Every bit 0 is zero in every format; the integer formats take the integer union (the same bytes).
        let int = info.is_some_and(|f| matches!(f.num, rdna::format::Num::Uint | rdna::format::Num::Sint));
        return Ok(if int { vk::ClearColorValue { uint32: [0; 4] } } else { vk::ClearColorValue { float32: [0.0; 4] } });
    }
    if code == DccCode::Register {
        return Err(name::TEXTURE_DCC_REGISTER_CLEAR_UNREAD);
    }
    let f = info.ok_or(name::TEXTURE_DCC_FORMAT_UNPROVEN)?;
    let layout = f.name.rsplit_once('_').map_or("", |(l, _)| l);
    if f.block || !COLOR_LAYOUTS.contains(&layout) {
        return Err(name::TEXTURE_DCC_FORMAT_UNPROVEN);
    }
    let num = view_num(f.num).ok_or(name::TEXTURE_DCC_FORMAT_UNPROVEN)?;
    if NO_ONE_LAYOUTS.contains(&layout) {
        return Err(name::TEXTURE_DCC_VALUE_UNPROVEN);
    }
    let n = f.components();
    let bits = f.bits.map(u32::from);
    let one: [bool; 4] = match code {
        DccCode::C1111 => [true; 4],
        _ => {
            let alpha = mixed_alpha_channel(bits, n, alpha_on_msb)?;
            let mixed = code == DccCode::C0001;
            std::array::from_fn(|i| if i == alpha { mixed } else { !mixed })
        }
    };
    Ok(match num {
        Num::Unorm | Num::Snorm | Num::Float | Num::Srgb => vk::ClearColorValue { float32: std::array::from_fn(|i| if i < n && one[i] { 1.0 } else { 0.0 }) },
        Num::Uint => vk::ClearColorValue { uint32: std::array::from_fn(|i| if i < n && one[i] { if bits[i] >= 32 { u32::MAX } else { (1u32 << bits[i]) - 1 } } else { 0 }) },
        Num::Sint => vk::ClearColorValue { int32: std::array::from_fn(|i| if i < n && one[i] { if bits[i] >= 32 { i32::MAX } else { (1i32 << (bits[i] - 1)) - 1 } } else { 0 }) },
    })
}

/// A clear value in stored channel order, in the component order of the Vulkan format that holds the channels: `chan[i]` is the Vulkan
/// component (0 R, 1 G, 2 B, 3 A) of stored channel `i`. The four lanes are moved as 32 bit words, so every number kind keeps its bits.
pub fn clear_in_components(v: vk::ClearColorValue, chan: [u8; 4]) -> vk::ClearColorValue {
    let stored = unsafe { v.uint32 };
    let mut out = [0u32; 4];
    for i in 0..4 {
        out[chan[i] as usize & 3] = stored[i];
    }
    vk::ClearColorValue { uint32: out }
}

// ---------------------------------------------------------------------------------------------
// HTILE clear word
// ---------------------------------------------------------------------------------------------

/// `Gfx9Htile::GetClearValue`: the HTILE word of a fast depth clear to `depth` (`stencil_layout`: each HTILE holds a
/// Z range, SMem, SR1/SR0 and ZMask; else a max Z, a min Z and ZMask). ZMask and SMem are 0 for a clear.
pub fn htile_word(depth: f32, stencil_layout: bool) -> u32 {
    // Mesa `HTILE_Z_CLEAR_REG`/`HTILE_ZS_CLEAR_REG` (ac_descriptors.h): `lroundf((depth) * 0x3FFF)`, half away from zero, the product in f32.
    let z_min = (depth * 0x3FFF as f32).round() as u32;
    let z_max = z_min;
    if stencil_layout {
        let z_range = (z_max << 6) | 0;
        ((z_range & 0xFFFFF) << 12) | (0xF << 4)
    } else {
        ((z_max & 0x3FFF) << 18) | ((z_min & 0x3FFF) << 4)
    }
}

/// radeonsi `si_clear.c`: the bits of a stencil-layout HTILE word that hold the depth (`HTILE_DEPTH_WRITEMASK`) and the stencil
/// (`HTILE_STENCIL_WRITEMASK`: SR0, SR1 and SMEM, bits 4 to 9).
pub const HTILE_DEPTH_WRITEMASK: u32 = 0xffff_fc0f;
pub const HTILE_STENCIL_WRITEMASK: u32 = 0x0000_03f0;

/// Mesa `HTILE_Z_UNCOMPRESSED` (zmask 0xF, minz 0, maxz 0x3FFF) and `HTILE_ZS_UNCOMPRESSED` (zmask 0xF, sr0 3, sr1 3, smem 3, zdelta 0x3F,
/// zbase 0x3FFF), `radv_get_htile_initial_value`: the word that says "the plane's bytes are the data". `stencil_layout`: the word holds the stencil.
pub fn htile_uncompressed(stencil_layout: bool) -> u32 {
    if stencil_layout { 0xFFFF_F3FF } else { 0xFFFC_000F }
}

/// What one aspect of an HTILE word says (`htile_parts`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    /// The word is the fast-clear word: the aspect is the clear register's value (Mesa `HTILE_*_CLEAR_REG`: "This only clears HiZ and sets the
    /// Z/S state to cleared. The DB register contain the full clear values").
    Clear,
    /// The word is the uncompressed word: the aspect's bytes in the plane are the data.
    Plain,
}

/// An HTILE word read aspect by aspect: the depth part, the stencil part (the layout with stencil results only) and the clear values the
/// register names.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HtileParts {
    pub depth: Part,
    pub stencil: Option<Part>,
    pub depth_value: f32,
    pub stencil_value: u32,
    /// The word is an uncompressed word (`Plain` depth) whose Z range is not [0, 1] (`zmask` 0xF with minz/maxz or zdelta/zbase set to a narrower
    /// range): the range only steers the card's early Z test (counted `alias_htile_zrange_narrow`).
    pub z_range_narrow: bool,
    /// The word is an uncompressed stencil word (`smem` 3) whose SR0/SR1 stencil pretest bits are not both 3, "pretest is unknown"
    /// (counted `alias_htile_pretest_set`).
    pub pretest_set: bool,
}

/// The Z-only layout's fields (Mesa `ac_htile_dword.z`): zmask bits 3:0, minz bits 17:4, maxz bits 31:18.
const Z_ZMASK: u32 = 0xF;
/// The depth plus stencil layout's fields (`ac_htile_dword.zs`): zmask bits 3:0, sr0 5:4, sr1 7:6, smem 9:8, unused 11:10, zdelta 17:12,
/// zbase 31:18.
const ZS_UNUSED: u32 = 0xC00;

/// Whether `word` of the layout is a compressed word: its zmask is one of 1 to 0xE (compressed Z planes), or, in the layout with stencil, its
/// smem is 1 or 2 (compressed stencil). Mesa (`ac_descriptors.h`) only says zmask 0xF and smem 3 are "uncompressed" and zmask 0 / smem 0
/// the "cleared" state; the planes a compressed word holds are an AMD encoding no source held defines, and decoding it would imitate the card
/// (not native): `htile_parts` refuses it with `HTILE_WORD` and the caller counts it apart (`alias_htile_word_compressed`).
pub fn htile_word_compressed(word: u32, stencil_layout: bool) -> bool {
    matches!(word & Z_ZMASK, 1..=0xE) || (stencil_layout && matches!((word >> 8) & 3, 1 | 2))
}

/// Reads `word` aspect by aspect by its fields (Mesa `ac_htile_dword`, `ac_descriptors.h`; PAL `Gfx9Htile::GetInitialValue`: zmask 0xF is "no Z
/// compression", smem 3 "no stencil compression"; a Z range and the stencil pretest bits are the card's early test state: Mesa, "Z expansion
/// ... No change to image data. It only affects subsequent Z tests", "Stencil expansion ... No change to image data"):
/// - depth: zmask 0xF (and, with stencil in the word, the unused bits 0) is `Plain`, whatever the Z range (`z_range_narrow` says it is not
///   [0, 1]); the word that is the clear word of DB_DEPTH_CLEAR (zmask 0) is `Clear`; any other zmask is `HTILE_WORD`;
/// - stencil (the layout with stencil only): smem 3 is `Plain`, whatever SR0 and SR1 (`pretest_set` says one is not 3); the word whose bits 4 to
///   9 are 0x0F0 (SR0 3, SR1 3, SMEM 0) is `Clear`; any other smem is `HTILE_WORD`.
/// `Clear` follows `htile_clear`'s format rules (`CLEAR_INEXACT` for a D16 depth that is not 0 or 1); `htile_clear` Ok is exactly (Clear, Clear
/// or none) here. Cost: a few comparisons.
pub fn htile_parts(word: u32, depth_bits: u32, stencil_clear: u32, tile_stencil_disabled: bool, format: vk::Format) -> Result<HtileParts, &'static str> {
    let depth = f32::from_bits(depth_bits);
    if !(0.0..=1.0).contains(&depth) {
        return Err(name::CLEAR_INEXACT);
    }
    let stencil_layout = !tile_stencil_disabled;
    if stencil_layout && format != vk::Format::D32_SFLOAT_S8_UINT {
        return Err(name::HTILE_WORD);
    }
    let mask = if stencil_layout { HTILE_DEPTH_WRITEMASK } else { u32::MAX };
    let mut z_range_narrow = false;
    let depth_part = if word & mask == htile_word(depth, stencil_layout) & mask {
        Part::Clear
    } else if word & Z_ZMASK == Z_ZMASK && (!stencil_layout || word & ZS_UNUSED == 0) {
        // The Z range: minz 0 and maxz 0x3FFF (Z only), zdelta 0x3F and zbase 0x3FFF (with stencil) are [0, 1].
        z_range_narrow = word & mask != htile_uncompressed(stencil_layout) & mask;
        Part::Plain
    } else {
        return Err(name::HTILE_WORD);
    };
    let mut pretest_set = false;
    let stencil_part = if stencil_layout {
        match (word >> 8) & 3 {
            3 => {
                pretest_set = word & 0xF0 != 0xF0;
                Some(Part::Plain)
            }
            0 if word & HTILE_STENCIL_WRITEMASK == 0x0F0 => Some(Part::Clear),
            _ => return Err(name::HTILE_WORD),
        }
    } else {
        None
    };
    if depth_part == Part::Clear {
        match format {
            vk::Format::D32_SFLOAT | vk::Format::D32_SFLOAT_S8_UINT => {}
            // Vulkan Fundamentals: only the endpoints of the float to normalized conversion are exact.
            vk::Format::D16_UNORM if matches!(depth, 0.0 | 1.0) => {}
            vk::Format::D16_UNORM => return Err(name::CLEAR_INEXACT),
            _ => return Err(name::HTILE_WORD),
        }
    }
    Ok(HtileParts { depth: depth_part, stencil: stencil_part, depth_value: depth, stencil_value: stencil_clear & 0xFF, z_range_narrow, pretest_set })
}

/// What an HTILE fill asks for: the depth, and the stencil value when the layout holds the stencil.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DepthClear {
    pub depth: f32,
    /// The stencil clear value, only in the layout with stencil results (the stencil plane is cleared with it).
    pub stencil: Option<u32>,
}

/// The clear an HTILE fill word asks for, given DB_DEPTH_CLEAR (`depth_bits`, an f32), DB_STENCIL_CLEAR,
/// DB_STENCIL_INFO.TILE_STENCIL_DISABLE (`tile_stencil_disabled`) and the image's format. Only the word that equals the
/// fast-clear word of the depth clear register is a clear; the "uncompressed" words and PAL's initial word are not.
pub fn htile_clear(word: u32, depth_bits: u32, stencil_clear: u32, tile_stencil_disabled: bool, format: vk::Format) -> Result<DepthClear, &'static str> {
    let depth = f32::from_bits(depth_bits);
    if !(0.0..=1.0).contains(&depth) {
        return Err(name::CLEAR_INEXACT);
    }
    let stencil_layout = !tile_stencil_disabled;
    if word != htile_word(depth, stencil_layout) {
        return Err(name::HTILE_WORD);
    }
    match format {
        vk::Format::D32_SFLOAT => {}
        vk::Format::D32_SFLOAT_S8_UINT => {}
        // Vulkan Fundamentals, Conversion From Floating-Point to Normalized
        // Fixed-Point: "If r is equal to an integer, then that integer value
        // must be returned." The two endpoints are guaranteed. An original
        // float and its lossy PAL HTILE word do not prove an interior D16 code.
        vk::Format::D16_UNORM if matches!(depth, 0.0 | 1.0) => {}
        vk::Format::D16_UNORM => return Err(name::CLEAR_INEXACT),
        _ => return Err(name::HTILE_WORD),
    }
    // The layout with stencil results needs the stencil plane to clear (SMem 0, SR 0xF: the stencil is the clear value).
    if stencil_layout && format != vk::Format::D32_SFLOAT_S8_UINT {
        return Err(name::HTILE_WORD);
    }
    Ok(DepthClear { depth, stencil: stencil_layout.then_some(stencil_clear & 0xFF) })
}

// ---------------------------------------------------------------------------------------------
// Pending clears
// ---------------------------------------------------------------------------------------------

/// A metadata range a proven fill wrote, not yet bound by a target.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MetaFill {
    pub lo: u64,
    pub hi: u64,
    pub word: u32,
    /// Which fill of the frame's text it was (its order among the fills seen).
    pub index: u32,
}

/// What a target's metadata range finds among the pending fills.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Found {
    /// No fill touches the range.
    None,
    /// A fill holds the whole range.
    Whole(MetaFill),
    /// A fill touches the range without proving the whole range.
    Partial(MetaFill),
}

/// The clear registers the game had set when a metadata fill was recorded: DB_DEPTH_CLEAR (the bits of an f32) and DB_STENCIL_CLEAR (the clear
/// value is bits 7:0), each kept when the game wrote it, whatever the other one is. An HTILE word is only the fast-clear word of a value (PAL
/// `Gfx9Htile::GetClearValue`, Mesa `HTILE_Z_CLEAR_REG`: "The DB register contain the full clear values"), so a reader that has no draw beside
/// it (a sampled read of the depth image) needs these to name the value an interior depth word or the stencil half of a stencil-results word
/// stands for. They are kept with the fill, never read later: a later register write must not change a value an earlier fill was made with.
///
/// DB_DEPTH_CLEAR never written is `depth_bits == DEPTH_UNWRITTEN` (read it with [`ClearRegs::depth`]): a quiet NaN, which no clear depth is
/// (every reader judges a depth outside 0..=1 by `htile_parts` as `CLEAR_INEXACT`, and a stencil-results word is then read against 0.0 and 1.0),
/// so a fill made with only the stencil register still names its stencil value. The field stays a bare `u32` only because the readers of
/// other lanes name it; the next round that touches them makes it an `Option`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClearRegs {
    pub depth_bits: u32,
    pub stencil_clear: Option<u32>,
}

impl ClearRegs {
    /// `depth_bits` of a fill whose DB_DEPTH_CLEAR the game never wrote: the quiet NaN of an f32.
    pub const DEPTH_UNWRITTEN: u32 = 0x7FC0_0000;

    /// The clear registers `regs` holds now. Each register stands on its own: DB_DEPTH_CLEAR is `DEPTH_UNWRITTEN` and DB_STENCIL_CLEAR None when
    /// the game never wrote that one, and only a file that wrote neither gives None (no value is known: no source gives the hardware's value of
    /// a register nothing wrote). Cost: two register reads.
    pub fn of(regs: &super::regs::Regs) -> Option<ClearRegs> {
        use super::targets::depth_block::{DB_DEPTH_CLEAR, DB_STENCIL_CLEAR};
        let depth = regs.proven_addr(DB_DEPTH_CLEAR).then(|| regs.by_addr(DB_DEPTH_CLEAR));
        let stencil_clear = regs.proven_addr(DB_STENCIL_CLEAR).then(|| regs.by_addr(DB_STENCIL_CLEAR) & 0xFF);
        if depth.is_none() && stencil_clear.is_none() {
            return None;
        }
        Some(ClearRegs { depth_bits: depth.unwrap_or(Self::DEPTH_UNWRITTEN), stencil_clear })
    }

    /// The DB_DEPTH_CLEAR bits the game wrote, or None when it never did.
    pub fn depth(&self) -> Option<u32> {
        (self.depth_bits != Self::DEPTH_UNWRITTEN).then_some(self.depth_bits)
    }
}

/// The fills no target has bound yet, keyed by their metadata range. A later fill replaces what it overlaps; a write
/// removes what it overlaps; a target that binds the metadata takes its range.
#[derive(Clone, Debug, Default)]
pub struct Pending {
    fills: Vec<MetaFill>,
    seen: u32,
    /// The clear registers of the fills that were recorded with them, by the fill's `index` (ascending: `seen` only grows). A fill recorded
    /// without them (`add`) has no entry. Entries of fills that are gone are dropped when the table doubles the fills it could serve.
    regs: Vec<(u32, ClearRegs)>,
}

impl Pending {
    /// Removes `lo..hi` from the pending fills.
    pub fn subtract(&mut self, lo: u64, hi: u64) {
        if lo >= hi || self.fills.is_empty() {
            return;
        }
        let mut out = Vec::with_capacity(self.fills.len() + 1);
        for &f in &self.fills {
            if f.hi <= lo || f.lo >= hi {
                out.push(f);
                continue;
            }
            if f.lo < lo {
                out.push(MetaFill { hi: lo, ..f });
            }
            if f.hi > hi {
                out.push(MetaFill { lo: hi, ..f });
            }
        }
        self.fills = out;
    }

    /// A proven fill of `lo..hi` with `word` (the second fill replaces the first where they overlap).
    pub fn add(&mut self, lo: u64, hi: u64, word: u32) {
        self.add_with_regs(lo, hi, word, None);
    }

    /// [`Pending::add`] with the clear registers the game had set when it made the fill (`ClearRegs::of`). A reader with no draw beside it reads
    /// them back with [`Pending::regs_of`]. Cost: as `add`; one push when `regs` is given (and a sweep when the table has doubled).
    pub fn add_with_regs(&mut self, lo: u64, hi: u64, word: u32, regs: Option<ClearRegs>) {
        self.subtract(lo, hi);
        // A metadata word must have the same byte phase throughout the range. The compute proof emits aligned stores.
        if lo < hi && (lo | hi) & 3 == 0 {
            let at = self.fills.partition_point(|f| f.lo < lo);
            self.fills.insert(at, MetaFill { lo, hi, word, index: self.seen });
            if let Some(regs) = regs {
                if self.regs.len() >= 16 && self.regs.len() >= 2 * self.fills.len() {
                    let fills = &self.fills;
                    self.regs.retain(|(i, _)| fills.iter().any(|f| f.index == *i));
                }
                self.regs.push((self.seen, regs));
            }
        }
        self.seen += 1;
    }

    /// The clear registers the fill `f` (or a piece of it: a split keeps its `index`) was recorded with, if it was recorded with them.
    /// Cost: one binary search; nothing while no fill carries registers.
    pub fn regs_of(&self, f: &MetaFill) -> Option<ClearRegs> {
        if self.regs.is_empty() {
            return None;
        }
        self.regs.binary_search_by_key(&f.index, |(i, _)| *i).ok().map(|at| self.regs[at].1)
    }

    /// Whether two fills were recorded with the same clear registers (two pieces of one memset are one fill only then).
    fn same_regs(&self, a: &MetaFill, b: &MetaFill) -> bool {
        self.regs.is_empty() || self.regs_of(a) == self.regs_of(b)
    }

    /// The fill that holds the metadata `lo..hi`. A game clears one metadata block with several fills (a memset in pieces):
    /// fills that follow each other with no gap and carry one word hold the range together, as one fill (the first piece's
    /// number). A gap, or a piece with another word, leaves the range partial: its clear value is not one value.
    pub fn find(&self, lo: u64, hi: u64) -> Found {
        if lo >= hi {
            return Found::None;
        }
        let at = self.fills.partition_point(|f| f.hi <= lo);
        let Some(&first) = self.fills.get(at).filter(|f| f.lo < hi) else { return Found::None };
        if first.lo > lo {
            return Found::Partial(first);
        }
        let mut end = first.hi;
        for next in &self.fills[at + 1..] {
            if end >= hi || next.lo != end || next.word != first.word || !self.same_regs(&first, next) {
                break;
            }
            end = next.hi;
        }
        if end >= hi { Found::Whole(MetaFill { hi: end, ..first }) } else { Found::Partial(first) }
    }

    /// The pending fills inside `lo..hi`, clipped to it and in address order; fills that follow each other with no gap and carry one word are one piece
    /// (as in [`Pending::find`]). A piece's `index` is its first fill's. Cost: one binary search and a pass over the fills inside the range.
    pub fn runs(&self, lo: u64, hi: u64) -> Vec<MetaFill> {
        let mut out: Vec<MetaFill> = Vec::new();
        if lo >= hi {
            return out;
        }
        let at = self.fills.partition_point(|f| f.hi <= lo);
        for f in &self.fills[at..] {
            if f.lo >= hi {
                break;
            }
            let piece = MetaFill { lo: f.lo.max(lo), hi: f.hi.min(hi), ..*f };
            match out.last_mut() {
                Some(last) if last.hi == piece.lo && last.word == piece.word && self.same_regs(last, &piece) => last.hi = piece.hi,
                _ => out.push(piece),
            }
        }
        out
    }

    /// The fills that meet `lo..hi`, sorted and disjoint, not cut to the range (ALIAS-07b, a part of each layer: `alias/htile_part.rs`).
    pub fn runs_meeting(&self, lo: u64, hi: u64) -> &[MetaFill] {
        let first = self.fills.partition_point(|f| f.hi <= lo);
        let end = self.fills.partition_point(|f| f.lo < hi).max(first);
        &self.fills[first..end]
    }

    /// A target took the metadata `lo..hi`: no later target takes it again.
    pub fn take(&mut self, lo: u64, hi: u64) {
        self.subtract(lo, hi);
    }

    pub fn is_empty(&self) -> bool {
        self.fills.is_empty()
    }

    pub fn len(&self) -> usize {
        self.fills.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// covcb2m5: the 4096 byte block `COLOR_META_BLOCK` is the block of the CMASK and of the DCC for every element size and alignment (the origin of a plane off a block start rests on it).
    #[test]
    fn covcb2m5_the_color_metadata_block_is_4096_bytes() {
        assert_eq!(COLOR_META_BLOCK, 4096);
        assert_eq!(cmask_block().0, 12);
        for elem in 0..5 {
            for pa in [true, false] {
                assert_eq!(meta_block(true, elem, pa).0, 12, "elem {elem} pa {pa}");
            }
        }
    }

    #[test]
    fn the_metadata_sizes_are_the_games_own() {
        // The oracles: the sizes the game's own fills have.
        assert_eq!(htile_size(1024, 512, 1, 24, true), Ok(0x8000));
        assert_eq!(htile_size(3840, 2160, 1, 24, true), Ok(0xa0000));
        // RGBA16F, 8 bytes a texel.
        assert_eq!(dcc_size(3840, 2160, 1, 8, 27, true, 1, false), Ok(0x48000));
        // Layers multiply; another swizzle mode, no pipe alignment, a 3D resource or linear metadata are unproven.
        assert_eq!(htile_size(1024, 512, 3, 24, true), Ok(0x18000));
        for r in [
            htile_size(1024, 512, 1, 25, true),
            htile_size(1024, 512, 1, 24, false),
            dcc_size(3840, 2160, 1, 8, 25, true, 1, false),
            dcc_size(3840, 2160, 1, 8, 27, true, 2, false),
            dcc_size(3840, 2160, 1, 8, 27, true, 1, true),
        ] {
            assert_eq!(r, Err(name::EXTENT_UNPROVEN));
        }
    }

    /// covcb2m2: CMASK sizes, worked by hand from `HwlComputeCmaskInfo` with the block of `cmask_block` (1024 by 512 pixels in 4096 bytes: a nibble for
    /// each 8 by 8 pixels): pitch and height aligned up to the block, one block of `1 << 12` bytes each, times the slices. No game oracle exists (the game
    /// writes zero words), so each value is the formula's.
    #[test]
    fn covcb2m2_cmask_size_is_addrlibs() {
        assert_eq!(cmask_block(), (12, 1024, 512));
        // 128x64: one block. 1024x512: one block. 1025x512 and 1024x513: two. 1920x1080: 2x3 blocks. 3840x2160: 4x5 blocks.
        for (w, h, layers, want) in [(128, 64, 1, 0x1000u64), (1024, 512, 1, 0x1000), (1025, 512, 1, 0x2000), (1024, 513, 1, 0x2000),
            (1920, 1080, 1, 0x6000), (3840, 2160, 1, 0x14000), (1920, 1080, 3, 0x12000), (1, 1, 0, 0x1000)] {
            assert_eq!(cmask_size(w, h, layers, 24, true, 1, false), Ok(want), "{w}x{h} x{layers}");
        }
        // addrlib `HwlComputeCmaskInfo`: not 2D, not pipe aligned, or a swizzle mode outside `Gfx10ZSwModeMask` (every mode but 64KB_Z_X, and VAR_Z_X, which
        // the console's non RB+ library has no block size for) is `ADDR_INVALIDPARAMS`.
        for r in [cmask_size(128, 64, 1, 24, true, 2, false), cmask_size(128, 64, 1, 24, false, 1, false), cmask_size(128, 64, 1, 27, true, 1, false),
            cmask_size(128, 64, 1, 28, true, 1, false)] {
            assert_eq!(r, Err(name::META_LAYOUT_INVALID));
        }
        // Every swizzle mode the field can hold (5 bits) other than 64KB_Z_X is invalid.
        for sw in (0..32u32).filter(|&sw| sw != SW_64KB_Z_X) {
            assert_eq!(cmask_size(128, 64, 1, sw, true, 1, false), Err(name::META_LAYOUT_INVALID), "mode {sw}");
        }
        // Linear metadata has no input in addrlib's size function; an empty picture has no blocks.
        for r in [cmask_size(128, 64, 1, 24, true, 1, true), cmask_size(0, 64, 1, 24, true, 1, false), cmask_size(128, 0, 1, 24, true, 1, false)] {
            assert_eq!(r, Err(name::EXTENT_UNPROVEN));
        }
    }

    /// covcb2m3: the geometry the size is made of, and the pixels of whole blocks (`blocks_area`): 1024x512 pixel blocks in rows, slices in turn.
    #[test]
    fn covcb2m3_blocks_area_is_addrlibs_block_grid() {
        let g = cmask_geometry(3840, 2160, 24, true, 1, false).unwrap();
        assert_eq!((g.block_bytes, g.block_w, g.block_h, g.blocks_x, g.blocks_y, g.slice_bytes()), (0x1000, 1024, 512, 4, 5, 0x14000));
        // Block 5 (row 1, column 1): one rectangle.
        assert_eq!(blocks_area(&g, 1, 3840, 2160, 5 * 0x1000, 6 * 0x1000), Ok(vec![AreaRect { layer: 0, x: 1024, y: 512, w: 1024, h: 512 }]));
        // Blocks 2..6: the end of row 0 (columns 2 and 3) and the start of row 1 (columns 0 and 1): two rectangles.
        assert_eq!(blocks_area(&g, 1, 3840, 2160, 2 * 0x1000, 6 * 0x1000), Ok(vec![
            AreaRect { layer: 0, x: 2048, y: 0, w: 1792, h: 512 }, AreaRect { layer: 0, x: 0, y: 512, w: 2048, h: 512 }]), "the last column is clipped to the picture");
        // The last block row is clipped to the height (2160 = 4 * 512 + 112); the second slice starts 0x14000 bytes in.
        assert_eq!(blocks_area(&g, 2, 3840, 2160, 0x14000 + 16 * 0x1000, 0x14000 + 20 * 0x1000), Ok(vec![AreaRect { layer: 1, x: 0, y: 2048, w: 3840, h: 112 }]));
        // A run across the slice boundary is one rectangle for each slice.
        let across = blocks_area(&g, 2, 3840, 2160, 19 * 0x1000, 21 * 0x1000).unwrap();
        assert_eq!(across.iter().map(|r| (r.layer, r.x, r.y)).collect::<Vec<_>>(), [(0, 3072, 2048), (1, 0, 0)]);
        // Not whole blocks, outside the plane, and empty are the named partial hole.
        for (lo, hi) in [(0x800u64, 0x1000u64), (0, 0x1800), (0, 0x29000), (0x1000, 0x1000), (0x2000, 0x1000)] {
            assert_eq!(blocks_area(&g, 2, 3840, 2160, lo, hi), Err(name::FILL_PARTIAL), "{lo:#x}..{hi:#x}");
        }
        // covcb2m5: no cap. One slice of a tall array, every layer a rectangle of its own: all 1000 are returned.
        let tall = cmask_geometry(1024, 512, 24, true, 1, false).unwrap();
        assert_eq!(blocks_area(&tall, 1000, 1024, 512, 0, 1000 * 0x1000).map(|r| r.len()), Ok(1000));
    }

    /// covcb2m3: the pieces of the pending fills inside a range: clipped, in order, neighbours with one word joined, others apart.
    #[test]
    fn covcb2m3_pending_runs_are_clipped_joined_and_ordered() {
        let mut p = Pending::default();
        p.add(0x100, 0x200, 7);
        p.add(0x200, 0x300, 7);
        p.add(0x300, 0x400, 9);
        p.add(0x500, 0x600, 9);
        let at = |f: &MetaFill| (f.lo, f.hi, f.word);
        assert_eq!(p.runs(0, 0x1000).iter().map(at).collect::<Vec<_>>(), [(0x100, 0x300, 7), (0x300, 0x400, 9), (0x500, 0x600, 9)]);
        assert_eq!(p.runs(0x180, 0x580).iter().map(at).collect::<Vec<_>>(), [(0x180, 0x300, 7), (0x300, 0x400, 9), (0x500, 0x580, 9)]);
        assert!(p.runs(0x400, 0x500).is_empty());
        assert!(p.runs(0x600, 0x600).is_empty());
        assert_eq!(p.runs(0, 0x1000)[0].index, 0);
    }

    /// covcb2m3: the DCC geometry is the one `dcc_size` multiplies out, and every FMASK identity word is the one Mesa names.
    #[test]
    fn covcb2m3_dcc_geometry_and_fmask_identity_words() {
        for (w, h, bytes) in [(3840u32, 2160u32, 8u32), (1920, 1080, 4), (128, 64, 1), (4096, 4096, 16)] {
            let g = dcc_geometry(w, h, bytes, 27, true, 1, false).unwrap();
            assert_eq!(g.slice_bytes(), dcc_size(w, h, 1, bytes, 27, true, 1, false).unwrap(), "{w}x{h} {bytes}");
        }
        assert_eq!(dcc_geometry(128, 64, 4, 24, true, 1, false), Err(name::EXTENT_UNPROVEN));
        for (samples, word) in [(2u32, 0x0202_0202u32), (4, 0xE4E4_E4E4), (8, 0x7654_3210)] {
            assert!(fmask_map(word, samples).unwrap().is_identity(), "{samples}x");
        }
    }

    /// covcb2m3: every FMASK fill word is a map of the sample count's own index width (2: two 1-bit, 4: four 2-bit, 8: eight 4-bit indices), the same
    /// for every pixel when the word is one element (8 samples) or four equal bytes (2 and 4); the identity words are Mesa's; the rest are named.
    #[test]
    fn covcb2m3_fmask_map_every_word() {
        let phys = |m: SampleMap| (0..m.samples).map(|i| m.physical(i)).collect::<Vec<_>>();
        // 2 samples: byte b, sample i reads bit i. Every byte 0..=3 is a map; identity is 0x02 (sample 1 reads 1).
        for (b, want) in [(0u32, [0u32, 0]), (1, [1, 0]), (2, [0, 1]), (3, [1, 1])] {
            let m = fmask_map(b * 0x0101_0101, 2).unwrap();
            assert_eq!((phys(m), m.is_identity()), (want.to_vec(), b == 2), "2x byte {b:#x}");
        }
        // Bits above the two indices are no source's.
        for b in [4u32, 0x10, 0x80, 0xFF] {
            assert_eq!(fmask_map(b * 0x0101_0101, 2), Err(name::FMASK_CODE_UNNAMED), "2x byte {b:#x}");
        }
        // 4 samples: byte b, sample i reads bits 2i..2i+1; every byte is a map; 0xE4 is the identity, 0 reads sample 0 everywhere, 0x1B reverses.
        for b in 0..=255u32 {
            let m = fmask_map(b * 0x0101_0101, 4).unwrap();
            assert_eq!(phys(m), (0..4).map(|i| (b >> (2 * i)) & 3).collect::<Vec<_>>(), "4x byte {b:#x}");
            assert_eq!(m.is_identity(), b == 0xE4);
        }
        assert_eq!(phys(fmask_map(0x1B1B_1B1B, 4).unwrap()), [3, 2, 1, 0]);
        // 8 samples: the dword is the element; indices 0..=7; 0x76543210 is the identity, 0 reads sample 0 everywhere.
        assert!(fmask_map(0x7654_3210, 8).unwrap().is_identity());
        assert_eq!(phys(fmask_map(0x0123_4567, 8).unwrap()), [7, 6, 5, 4, 3, 2, 1, 0]);
        assert_eq!(phys(fmask_map(0, 8).unwrap()), [0; 8]);
        assert_eq!(fmask_map(0x7654_3218, 8), Err(name::FMASK_CODE_UNNAMED));
        assert_eq!(fmask_map(0xF654_3210, 8), Err(name::FMASK_CODE_UNNAMED));
        // 2 and 4 samples: four bytes of one dword are four pixels' elements, placed by the address equation: named.
        for word in [0x0000_0002u32, 0x0202_0200, 0xE4E4_E4E5, 0x00E4_0000] {
            for samples in [2u32, 4] {
                assert_eq!(fmask_map(word, samples), Err(name::CMASK_FMASK_FILL_UNMODELED), "{word:#x} {samples}x");
            }
        }
        // A target with no FMASK.
        for samples in [0u32, 1, 3, 16] {
            assert_eq!(fmask_map(0, samples), Err(name::EXTENT_UNPROVEN));
        }
        assert!(SampleMap::zero(4).physical(3) == 0 && !SampleMap::zero(4).is_identity());
    }

    /// covcb2m3: the FMASK's blocks are the thin blocks `fmask_size` multiplies out: 256x256 pixels at 8 bits (2 and 4 samples), 128x128 at 32 bits (8).
    #[test]
    fn covcb2m3_fmask_geometry_is_the_thin_block() {
        for (w, h, samples, bw, bh, bytes_each) in [(1920u32, 1080u32, 4u32, 256u32, 256u32, 1u64), (1920, 1080, 2, 256, 256, 1), (1920, 1080, 8, 128, 128, 4)] {
            let g = fmask_geometry(w, h, samples, samples, 24, 1, false).unwrap();
            assert_eq!((g.block_w, g.block_h, g.block_bytes), (bw, bh, 0x10000), "{samples}x");
            assert_eq!(g.slice_bytes(), fmask_size(w, h, 1, samples, samples, 24, 1, false).unwrap());
            assert_eq!(u64::from(g.block_w) * u64::from(g.block_h) * bytes_each, g.block_bytes, "one element a pixel");
        }
    }

    /// covcb2m2: FMASK sizes, worked by hand from `GetFmaskBpp` and `ComputeThinBlockDimension` (the 64 KiB block of 1, 2 or 4 bytes a texel is
    /// 256x256, 256x128, 128x128 texels).
    #[test]
    fn covcb2m2_fmask_size_is_addrlibs() {
        // GetFmaskBpp(sample, frag): 2x and 4x are 8 bits (Max(8, QLog2(frag) * sample) = 2 and 8), 8x is QLog2 3 made 4, times 8 = 32.
        assert_eq!([2, 4, 8].map(|s| fmask_bpp(s, s)), [8, 8, 32]);
        assert_eq!(fmask_bpp(1, 1), 8);
        // 2x and 4x: 1 byte, 256x256 blocks. 128x64: one block of 64 KiB. 1920x1080: 8x5 blocks.
        for samples in [2u32, 4] {
            assert_eq!(fmask_size(128, 64, 1, samples, samples, 24, 1, false), Ok(0x10000), "{samples}x");
            assert_eq!(fmask_size(1920, 1080, 1, samples, samples, 24, 1, false), Ok(0x280000), "{samples}x");
            assert_eq!(fmask_size(1920, 1080, 2, samples, samples, 24, 1, false), Ok(0x500000), "{samples}x slices");
        }
        // 8x: 4 bytes, 128x128 blocks: 1920x1080 is 15x9 blocks of 64 KiB.
        assert_eq!(fmask_size(1920, 1080, 1, 8, 8, 24, 1, false), Ok(15 * 9 * 0x10000));
        assert_eq!(fmask_size(128, 128, 1, 8, 8, 24, 1, false), Ok(0x10000));
        assert_eq!(fmask_size(129, 128, 1, 8, 8, 24, 1, false), Ok(0x20000));
        // Not Z order 64KB_Z_X (only it and VAR_Z_X are in `Gfx10ZSwModeMask`, and VAR_Z_X has no size on the console's non RB+ library), or not 2D: addrlib
        // refuses the layout.
        for r in [fmask_size(128, 64, 1, 4, 4, 27, 1, false), fmask_size(128, 64, 1, 4, 4, 28, 1, false), fmask_size(128, 64, 1, 4, 4, 0, 1, false),
            fmask_size(128, 64, 1, 4, 4, 24, 2, false)] {
            assert_eq!(r, Err(name::META_LAYOUT_INVALID));
        }
        for sw in (0..32u32).filter(|&sw| sw != SW_64KB_Z_X) {
            assert_eq!(fmask_size(128, 64, 1, 4, 4, sw, 1, false), Err(name::META_LAYOUT_INVALID), "mode {sw}");
        }
        // Linear metadata has no input in addrlib's size function; an empty picture has no texels.
        for r in [fmask_size(128, 64, 1, 4, 4, 24, 1, true), fmask_size(0, 64, 1, 4, 4, 24, 1, false)] {
            assert_eq!(r, Err(name::EXTENT_UNPROVEN));
        }
    }

    /// covcb2m2, covcb2m3: every CMASK fill word. The words AMD's drivers write (Mesa `ac_descriptors.h`: one 4 bit code `fmask | color << 2` in every
    /// nibble) are their states for the sample count they are for; the one sample codes are `CLR00_F0` and `CLR11_FX` of the register enum; every other
    /// nibble is no source's and is named; a word whose nibbles differ puts tiles in different states.
    #[test]
    fn covcb2m2_cmask_state_every_word() {
        let nibbles = |n: u32| n * 0x1111_1111;
        for samples in [2u32, 4, 8] {
            assert_eq!(cmask_state(nibbles(0x0), samples), Ok(CmaskState::ColorClearReg));
            assert_eq!(cmask_state(nibbles(0xC), samples), Ok(CmaskState::Fmask0ColorExpanded));
            for (code, count) in [(0xDu32, 2u32), (0xE, 4), (0xF, 8)] {
                let want = if count == samples { Ok(CmaskState::Uncompressed { samples }) } else { Err(name::CMASK_CODE_UNNAMED) };
                assert_eq!(cmask_state(nibbles(code), samples), want, "code {code:#x} for {samples}x");
            }
            // The other codes (0x1 to 0xB): the clear states that no driver writes (CLR01, CLR10) and the fast clear with an FMASK code: named.
            for code in 1u32..=0xB {
                assert_eq!(cmask_state(nibbles(code), samples), Err(name::CMASK_CODE_UNNAMED), "code {code:#x}");
            }
        }
        // Words whose nibbles differ.
        for word in [0x0000_0001u32, 0x1000_0000, 0xCCCC_CCCD, 0xFFFF_FFFE, 0x0F0F_0F0F, 0x8000_0000] {
            for samples in [1u32, 4] {
                assert_eq!(cmask_state(word, samples), Err(name::CMASK_FMASK_FILL_UNMODELED), "{word:#x} {samples}x");
            }
        }
        // One sample (CMASK_NOAA_COLOR_CLEAR_REG 0x0, CMASK_NOAA_COLOR_EXPANDED 0xF); the MSAA codes and every other nibble mean nothing there.
        assert_eq!(cmask_state(0, 1), Ok(CmaskState::ColorClearReg));
        assert_eq!(cmask_state(0xFFFF_FFFF, 1), Ok(CmaskState::Uncompressed { samples: 1 }));
        for code in 1u32..=0xE {
            assert_eq!(cmask_state(nibbles(code), 1), Err(name::CMASK_CODE_UNNAMED), "code {code:#x} on 1 sample");
        }
        // The expanded and uncompressed states leave the colours alone, the clear is the clear, and the FMASK-zero state is not either.
        assert!(matches!(cmask_state(nibbles(0xC), 4), Ok(CmaskState::Fmask0ColorExpanded)));
    }

    #[test]
    fn a_dcc_mip_chain_is_sized_by_its_blocks_and_tail() {
        // The game's own fill: a 1920x1080 RGBA16F texture of 4 levels (no mip in the tail) has 0x1d000 bytes of DCC:
        // 512x256 blocks of 4 KiB: 4x5 + 2x3 + 1x2 + 1x1 blocks.
        assert_eq!(dcc_size_chain(1920, 1080, 1, 8, 27, true, 1, false, 4, 4), Ok(0x1d000));
        // The pipe alignment does not change a 64 KiB mode's block here (addrlib: `Min(16, 12)` against 12).
        assert_eq!(dcc_size_chain(1920, 1080, 1, 8, 27, false, 1, false, 4, 4), Ok(0x1d000));
        assert_eq!(dcc_size(3840, 2160, 1, 8, 27, false, 1, false), Ok(0x48000));
        // A tail adds one block in front of the mips before it; slices repeat the chain.
        // 256x256 at 4 bytes: 512x512 blocks hold each mip in one block: four mips and the tail are five blocks.
        assert_eq!(dcc_size_chain(256, 256, 1, 4, 27, true, 1, false, 9, 4), Ok(0x5000));
        assert_eq!(dcc_size_chain(1920, 1080, 3, 8, 27, true, 1, false, 4, 4), Ok(3 * 0x1d000));
        // A chain whose tail starts past its length is unproven; so is a mode other than 64KB_R_X.
        assert_eq!(dcc_size_chain(1920, 1080, 1, 8, 27, true, 1, false, 4, 5), Err(name::EXTENT_UNPROVEN));
        assert_eq!(dcc_size_chain(1920, 1080, 1, 8, 25, true, 1, false, 4, 4), Err(name::EXTENT_UNPROVEN));
    }

    #[test]
    fn every_dcc_code_is_taken_or_named() {
        let w = |b: u8| u32::from_ne_bytes([b; 4]);
        assert_eq!(dcc_code(w(0x00)), Ok(DccCode::C0000));
        assert_eq!(dcc_code(w(0x40)), Ok(DccCode::C0001));
        assert_eq!(dcc_code(w(0x80)), Ok(DccCode::C1110));
        assert_eq!(dcc_code(w(0xC0)), Ok(DccCode::C1111));
        assert_eq!(dcc_code(w(0x20)), Ok(DccCode::Register));
        assert_eq!(dcc_code(w(0x10)), Err(name::DCC_COMP_TO_SINGLE));
        assert_eq!(dcc_code(w(0xFF)), Err(name::DCC_UNCOMPRESSED));
        assert_eq!(dcc_code(w(0x22)), Err(name::DCC_CODE_UNKNOWN));
        assert_eq!(dcc_code(0x0000_0040), Err(name::DCC_CODE_UNKNOWN));
        assert_eq!(dcc_code(0x4000_0000), Err(name::DCC_CODE_UNKNOWN));
    }

    #[test]
    fn the_codes_mean_their_values_in_the_formats_that_prove_them() {
        use vk::Format as F;
        // 0x00 is exact in every colour format.
        unsafe {
            assert_eq!(dcc_clear(DccCode::C0000, F::R16G16B16A16_SFLOAT, 0, None).unwrap().float32, [0.0; 4]);
            assert_eq!(dcc_clear(DccCode::C0000, F::R8_UINT, 0, None).unwrap().uint32, [0; 4]);
            // 0xC0 and 0x40 and 0x80: 1.0, the unsigned maximum, the signed maximum.
            assert_eq!(dcc_clear(DccCode::C1111, F::R8G8B8A8_UNORM, 0, None).unwrap().float32, [1.0; 4]);
            assert_eq!(dcc_clear(DccCode::C1111, F::R8G8B8A8_UNORM, 1, None).unwrap().float32, [1.0; 4]);
            assert_eq!(dcc_clear(DccCode::C0001, F::R16G16B16A16_SFLOAT, 0, None).unwrap().float32, [0.0, 0.0, 0.0, 1.0]);
            assert_eq!(dcc_clear(DccCode::C1110, F::R8G8B8A8_UINT, 0, None).unwrap().uint32, [255, 255, 255, 0]);
            assert_eq!(dcc_clear(DccCode::C1111, F::R16G16B16A16_SINT, 0, None).unwrap().int32, [32767; 4]);
            assert_eq!(dcc_clear(DccCode::C1111, F::R32G32B32A32_UINT, 0, None).unwrap().uint32, [u32::MAX; 4]);
        }
        // Alpha is not proven for another swap, a format of fewer channels or a packed one.
        assert_eq!(dcc_clear(DccCode::C1110, F::R8G8B8A8_UNORM, 1, None).err().unwrap(), name::DCC_ALPHA_UNPROVEN);
        assert_eq!(dcc_clear(DccCode::C0001, F::R8G8_UNORM, 0, None).err().unwrap(), name::DCC_ALPHA_UNPROVEN);
        assert_eq!(dcc_clear(DccCode::C1110, F::A2B10G10R10_UNORM_PACK32, 0, None).err().unwrap(), name::DCC_ALPHA_UNPROVEN);
    }

    /// The T# FORMAT id of a Vulkan format, through the engine's own T# resolution (`vkformat::preferred`): the old table's id, else the
    /// optional form the engine admits (2_10_10_10 SNORM 51 and SINT 55, 1_5_5_5 134, 4_4_4_4 136, which the old table leaves out). Only an id
    /// whose stored channels run in the Vulkan format's own component order counts (the repacked 10_10_10_2 ids 44, 45, 48 and 49 do not).
    fn id(f: vk::Format) -> u16 {
        use super::super::images::vkformat::{preferred, NativeFormat, IDENTITY_CHAN};
        (0u16..256).find(|i| preferred(*i) == Ok(NativeFormat { format: f, chan: IDENTITY_CHAN })).unwrap_or_else(|| panic!("{f:?} has no T# id"))
    }

    /// A texture is the first user of the image: its T#'s format reads the code. Every code, every number kind, every width.
    #[test]
    fn a_textures_codes_are_read_in_the_t_sharps_own_format() {
        use vk::Format as F;
        let v = |c, f| dcc_clear_view(c, id(f), true).unwrap();
        unsafe {
            // 0xC0: every channel the format's one. UNORM, SNORM, SRGB and float: 1.0.
            assert_eq!(v(DccCode::C1111, F::R8G8B8A8_UNORM).float32, [1.0; 4]);
            assert_eq!(v(DccCode::C1111, F::R8G8B8A8_SNORM).float32, [1.0; 4]);
            assert_eq!(v(DccCode::C1111, F::R8G8B8A8_SRGB).float32, [1.0; 4]);
            assert_eq!(v(DccCode::C1111, F::R16G16B16A16_SFLOAT).float32, [1.0; 4]);
            assert_eq!(v(DccCode::C1111, F::R32_SFLOAT).float32, [1.0, 0.0, 0.0, 0.0]);
            assert_eq!(v(DccCode::C1111, F::R16_UNORM).float32, [1.0, 0.0, 0.0, 0.0]);
            // Unsigned integers: the maximum of the width, at every width.
            assert_eq!(v(DccCode::C1111, F::R32_UINT).uint32, [0xFFFF_FFFF, 0, 0, 0]);
            assert_eq!(v(DccCode::C1111, F::R16_UINT).uint32, [0xFFFF, 0, 0, 0]);
            assert_eq!(v(DccCode::C1111, F::R8_UINT).uint32, [0xFF, 0, 0, 0]);
            assert_eq!(v(DccCode::C1111, F::R32G32_UINT).uint32, [u32::MAX, u32::MAX, 0, 0]);
            assert_eq!(v(DccCode::C1111, F::R32G32B32A32_UINT).uint32, [u32::MAX; 4]);
            // Signed integers: the maximum of size minus one bits.
            assert_eq!(v(DccCode::C1111, F::R16_SINT).int32, [0x7FFF, 0, 0, 0]);
            assert_eq!(v(DccCode::C1111, F::R8_SINT).int32, [0x7F, 0, 0, 0]);
            assert_eq!(v(DccCode::C1111, F::R32_SINT).int32, [i32::MAX, 0, 0, 0]);
            assert_eq!(v(DccCode::C1111, F::R16G16B16A16_SINT).int32, [0x7FFF; 4]);
            // Packed formats: each channel its own width.
            assert_eq!(v(DccCode::C1111, F::A2B10G10R10_UINT_PACK32).uint32, [1023, 1023, 1023, 3]);
            assert_eq!(v(DccCode::C1111, F::A2B10G10R10_UNORM_PACK32).float32, [1.0; 4]);
            assert_eq!(v(DccCode::C1111, F::B10G11R11_UFLOAT_PACK32).float32, [1.0, 1.0, 1.0, 0.0]);
            assert_eq!(v(DccCode::C1111, F::B5G6R5_UNORM_PACK16).float32, [1.0, 1.0, 1.0, 0.0]);
            // 0x40: colour 0, alpha 1; 0x80: colour 1, alpha 0 (alpha is the last channel of a format of two or four channels).
            assert_eq!(v(DccCode::C0001, F::R8G8B8A8_UNORM).float32, [0.0, 0.0, 0.0, 1.0]);
            assert_eq!(v(DccCode::C1110, F::R8G8B8A8_UNORM).float32, [1.0, 1.0, 1.0, 0.0]);
            assert_eq!(v(DccCode::C0001, F::R8G8B8A8_UINT).uint32, [0, 0, 0, 255]);
            assert_eq!(v(DccCode::C1110, F::R32G32B32A32_UINT).uint32, [u32::MAX, u32::MAX, u32::MAX, 0]);
            assert_eq!(v(DccCode::C0001, F::R16G16B16A16_SINT).int32, [0, 0, 0, 0x7FFF]);
            assert_eq!(v(DccCode::C1110, F::R16G16B16A16_SFLOAT).float32, [1.0, 1.0, 1.0, 0.0]);
            assert_eq!(v(DccCode::C0001, F::A2B10G10R10_UINT_PACK32).uint32, [0, 0, 0, 3]);
            assert_eq!(v(DccCode::C1110, F::A2B10G10R10_UINT_PACK32).uint32, [1023, 1023, 1023, 0]);
            assert_eq!(v(DccCode::C0001, F::R8G8_UNORM).float32, [0.0, 1.0, 0.0, 0.0]);
            assert_eq!(v(DccCode::C1110, F::R16G16_SINT).int32, [0x7FFF, 0, 0, 0]);
            assert_eq!(v(DccCode::C0001, F::R32G32_UINT).uint32, [0, u32::MAX, 0, 0]);
            // 0x00: zero in every format (the target's value, unchanged), in the number kind of the format; the swap bit changes nothing.
            assert_eq!(dcc_clear_view(DccCode::C0000, id(F::R32_UINT), false).unwrap().uint32, [0; 4]);
            assert_eq!(dcc_clear_view(DccCode::C0000, id(F::R8G8B8A8_UNORM), false).unwrap().float32, [0.0; 4]);
            assert_eq!(dcc_clear_view(DccCode::C0000, id(F::BC7_UNORM_BLOCK), true).unwrap().float32, [0.0; 4]);
        }
        // A format of one channel (colour and alpha are one) or three (no alpha) has no mixed code.
        for f in [F::R32_UINT, F::R8_UNORM, F::R16_SFLOAT, F::B10G11R11_UFLOAT_PACK32, F::B5G6R5_UNORM_PACK16] {
            assert_eq!(dcc_clear_view(DccCode::C0001, id(f), true).err(), Some(name::TEXTURE_DCC_ALPHA_UNPROVEN), "{f:?}");
            assert_eq!(dcc_clear_view(DccCode::C1110, id(f), true).err(), Some(name::TEXTURE_DCC_ALPHA_UNPROVEN), "{f:?}");
        }
        // 0x20: the colour is in a register a T# cannot read, for every format.
        for f in [F::R8G8B8A8_UNORM, F::R32_UINT, F::R16G16B16A16_SFLOAT, F::R8_SINT] {
            assert_eq!(dcc_clear_view(DccCode::Register, id(f), true).err(), Some(name::TEXTURE_DCC_REGISTER_CLEAR_UNREAD), "{f:?}");
        }
        // A format no target writes has no DCC value for a nonzero code.
        for f in [F::BC7_UNORM_BLOCK, F::BC1_RGBA_UNORM_BLOCK] {
            assert_eq!(dcc_clear_view(DccCode::C1111, id(f), true).err(), Some(name::TEXTURE_DCC_FORMAT_UNPROVEN), "{f:?}");
        }
        // The shared-exponent format is a layout a target writes, but its "1" is no channel's one.
        assert_eq!(dcc_clear_view(DccCode::C1111, id(F::E5B9G9R9_UFLOAT_PACK32), true).err(), Some(name::TEXTURE_DCC_VALUE_UNPROVEN));
        // Must change nothing: the target's own rule (the writer's swap and registers) is the same as before.
        assert_eq!(dcc_clear(DccCode::C1111, F::R32_UINT, 0, None).err(), Some(name::DCC_ALPHA_UNPROVEN));
        assert_eq!(dcc_clear(DccCode::C1110, F::R8G8B8A8_UNORM, 1, None).err(), Some(name::DCC_ALPHA_UNPROVEN));
        assert_eq!(dcc_clear(DccCode::Register, F::R8G8B8A8_UNORM, 0, None).err(), Some(name::CLEAR_WORD_UNPROVEN));
    }

    /// Every gfx10 FORMAT the T# table names (ids 0..=255), every code: one rule judges all of them. A format that gets a value has
    /// the channels the table gives it; every refusal has the name that proves only its own reason.
    #[test]
    fn every_t_sharp_format_is_judged_by_one_rule() {
        use rdna::format::{gfx10, Num as N};
        let ones = [DccCode::C0001, DccCode::C1110, DccCode::C1111];
        let (mut valued, mut layouts, mut mixed) = (0, std::collections::BTreeSet::new(), std::collections::BTreeSet::new());
        for fid in 0u16..256 {
            let Some(f) = gfx10(fid) else {
                // No such format: a nonzero code has no value (the zero code is zero in any bytes).
                for c in ones {
                    assert_eq!(dcc_clear_view(c, fid, true).err(), Some(name::TEXTURE_DCC_FORMAT_UNPROVEN), "id {fid}");
                }
                continue;
            };
            let layout = f.name.rsplit_once('_').unwrap().0;
            let scaled = matches!(f.num, N::Uscaled | N::Sscaled);
            let writable = !f.block && COLOR_LAYOUTS.contains(&layout);
            for c in ones {
                for bit in [true, false] {
                    let got = dcc_clear_view(c, fid, bit);
                    // The alpha channel a mixed code means, from the source table written out by layout (not by the rule's own helper): Mesa
                    // `ac_get_cb_format` (`HAS_SIZE`) names the narrow layouts; `gfx8_get_dcc_clear_parameters` puts the alpha on the most
                    // significant stored channel when the swap is not reversed, else channel 0.
                    let n = f.components();
                    let alpha: Result<usize, &str> = match layout {
                        "2_10_10_10" | "1_5_5_5" => if bit { Ok(3) } else { Err(name::TEXTURE_DCC_ALPHA_LAYOUT_UNPROVEN) },
                        "10_10_10_2" | "5_5_5_1" => if bit { Err(name::TEXTURE_DCC_ALPHA_LAYOUT_UNPROVEN) } else { Ok(0) },
                        _ => Ok(if bit { n.max(1) - 1 } else { 0 }),
                    };
                    if !writable || scaled {
                        assert_eq!(got.err(), Some(name::TEXTURE_DCC_FORMAT_UNPROVEN), "{} {c:?}", f.name);
                    } else if NO_ONE_LAYOUTS.contains(&layout) {
                        assert_eq!(got.err(), Some(name::TEXTURE_DCC_VALUE_UNPROVEN), "{} {c:?}", f.name);
                    } else if c != DccCode::C1111 && n != 2 && n != 4 {
                        assert_eq!(got.err(), Some(name::TEXTURE_DCC_ALPHA_UNPROVEN), "{} {c:?}", f.name);
                    } else if c != DccCode::C1111 && alpha.is_err() {
                        assert_eq!(got.err(), alpha.err(), "{} {c:?} bit {bit}", f.name);
                    } else {
                        let v = got.unwrap_or_else(|e| panic!("{} {c:?} bit {bit}: {e}", f.name));
                        // Read back the channels by number kind: a channel is the format's one or zero.
                        let a = alpha.unwrap_or(0);
                        for i in 0..4 {
                            let want_one = i < n && match c { DccCode::C1111 => true, DccCode::C0001 => i == a, _ => i != a };
                            let w = u32::from(f.bits[i]);
                            unsafe {
                                match f.num {
                                    N::Uint => assert_eq!(v.uint32[i], if want_one { if w >= 32 { u32::MAX } else { (1 << w) - 1 } } else { 0 }, "{} ch{i}", f.name),
                                    N::Sint => assert_eq!(v.int32[i], if want_one { if w >= 32 { i32::MAX } else { (1 << (w - 1)) - 1 } } else { 0 }, "{} ch{i}", f.name),
                                    _ => assert_eq!(v.float32[i], if want_one { 1.0 } else { 0.0 }, "{} ch{i}", f.name),
                                }
                            }
                        }
                        valued += 1;
                        layouts.insert(layout);
                        if c != DccCode::C1111 {
                            mixed.insert((layout, bit));
                        }
                    }
                }
            }
        }
        // Both alpha positions are reached for every layout that can have one, and the four narrow layouts have exactly their own.
        for l in ["8_8", "16_16", "32_32", "8_8_8_8", "16_16_16_16", "32_32_32_32", "4_4_4_4"] {
            assert!(mixed.contains(&(l, true)) && mixed.contains(&(l, false)), "layout {l}");
        }
        for (l, bit) in [("2_10_10_10", true), ("1_5_5_5", true), ("10_10_10_2", false), ("5_5_5_1", false)] {
            assert!(mixed.contains(&(l, bit)) && !mixed.contains(&(l, !bit)), "layout {l}");
        }
        // Every colour layout the register database names that has a one is reached: 4444, 5551 (1_5_5_5), 565, the X-variants of
        // 2_10_10_10 and 10_10_10_2, and every 8, 16 and 32 bit form of one to four channels the T# table has.
        for l in ["4_4_4_4", "1_5_5_5", "5_6_5", "2_10_10_10", "10_10_10_2", "10_11_11", "11_11_10", "8", "8_8", "8_8_8_8", "16", "16_16", "16_16_16_16", "32", "32_32", "32_32_32_32", "5_5_5_1"] {
            assert!(layouts.contains(l), "layout {l} reached no value");
        }
        assert!(valued > 100, "{valued}");
        // 32_32_32 has no ColorFormat value: no target writes it.
        for fid in [72u16, 73, 74] {
            assert_eq!(dcc_clear_view(DccCode::C1111, fid, true).err(), Some(name::TEXTURE_DCC_FORMAT_UNPROVEN));
        }
        // Must change nothing: code 0x00 is zero in every format, whatever the swap bit; the number kind picks the union.
        for fid in 0u16..256 {
            let int = gfx10(fid).is_some_and(|f| matches!(f.num, N::Uint | N::Sint));
            for sw in [false, true] {
                let z = dcc_clear_view(DccCode::C0000, fid, sw).unwrap();
                unsafe { if int { assert_eq!(z.uint32, [0; 4]) } else { assert_eq!(z.float32, [0.0; 4]) } }
            }
        }
    }

    /// The alpha channel of a mixed code by layout and swap bit (Mesa `gfx8_get_dcc_clear_parameters`, `ac_alpha_is_on_msb`, `ac_get_cb_format`):
    /// the narrow channel of the four layouts that have one, whichever stored end it is on, and for a layout of equal channels the
    /// most significant one when the bit is set and channel 0 when it is clear. 10_10_10_2 and 2_10_10_10 both have a case.
    #[test]
    fn the_mixed_codes_alpha_is_the_layouts_narrow_channel_or_the_swap_bits_end() {
        let f = |c, id, bit| dcc_clear_view(c, id, bit);
        unsafe {
            // 2_10_10_10 (ids 50 UNORM, 54 UINT): alpha is the 2 bit channel on top (stored channel 3), bit set.
            assert_eq!(f(DccCode::C0001, 50, true).unwrap().float32, [0.0, 0.0, 0.0, 1.0]);
            assert_eq!(f(DccCode::C1110, 54, true).unwrap().uint32, [1023, 1023, 1023, 0]);
            assert_eq!(f(DccCode::C0001, 54, true).unwrap().uint32, [0, 0, 0, 3]);
            // 10_10_10_2 (44 UNORM, 48 UINT): the 2 bit channel is the least significant (stored channel 0), the swap is reversed.
            assert_eq!(f(DccCode::C0001, 44, false).unwrap().float32, [1.0, 0.0, 0.0, 0.0]);
            assert_eq!(f(DccCode::C0001, 48, false).unwrap().uint32, [3, 0, 0, 0]);
            assert_eq!(f(DccCode::C1110, 48, false).unwrap().uint32, [0, 1023, 1023, 1023]);
            // 1_5_5_5 (134, alpha on top) and 5_5_5_1 (135, alpha at the bottom).
            assert_eq!(f(DccCode::C0001, 134, true).unwrap().float32, [0.0, 0.0, 0.0, 1.0]);
            assert_eq!(f(DccCode::C0001, 135, false).unwrap().float32, [1.0, 0.0, 0.0, 0.0]);
            // 4_4_4_4 (136), 8_8_8_8 (56) and 8_8 (14) have equal channels: the bit decides the end.
            for id in [136u16, 56] {
                assert_eq!(f(DccCode::C0001, id, true).unwrap().float32, [0.0, 0.0, 0.0, 1.0]);
                assert_eq!(f(DccCode::C0001, id, false).unwrap().float32, [1.0, 0.0, 0.0, 0.0]);
                assert_eq!(f(DccCode::C1110, id, false).unwrap().float32, [0.0, 1.0, 1.0, 1.0]);
            }
            assert_eq!(f(DccCode::C0001, 14, false).unwrap().float32, [1.0, 0.0, 0.0, 0.0]);
            assert_eq!(f(DccCode::C0001, 14, true).unwrap().float32, [0.0, 1.0, 0.0, 0.0]);
            assert_eq!(f(DccCode::C1110, 69, false).unwrap().uint32, [0, 0xFFFF, 0xFFFF, 0xFFFF]);
        }
        // A bit that puts the alpha on a channel the layout says is colour names no channel: refused by its own name, never a value.
        for (id, bit) in [(50u16, false), (54, false), (134, false), (44, true), (48, true), (135, true)] {
            for c in [DccCode::C0001, DccCode::C1110] {
                assert_eq!(f(c, id, bit).err(), Some(name::TEXTURE_DCC_ALPHA_LAYOUT_UNPROVEN), "id {id} bit {bit}");
            }
            // 0xC0 and 0x00 name no channel: the bit changes nothing (must change nothing).
            assert!(f(DccCode::C1111, id, bit).is_ok() && f(DccCode::C0000, id, bit).is_ok(), "id {id}");
        }
        // One and three channel formats keep their refusal for either bit.
        for bit in [true, false] {
            for id in [20u16, 1, 36, 133] {
                assert_eq!(f(DccCode::C0001, id, bit).err(), Some(name::TEXTURE_DCC_ALPHA_UNPROVEN), "id {id}");
            }
        }
    }

    /// The clear value is in stored channel order; a Vulkan format that holds the channels in another order takes it through `chan`
    /// (stored channel i goes to component chan[i]). The identity changes nothing; every number kind keeps its bits.
    #[test]
    fn a_clear_value_follows_the_vulkan_formats_component_order() {
        unsafe {
            let v = vk::ClearColorValue { float32: [1.0, 0.0, 0.5, 0.25] };
            assert_eq!(clear_in_components(v, [0, 1, 2, 3]).float32, [1.0, 0.0, 0.5, 0.25]);
            assert_eq!(clear_in_components(v, [3, 2, 1, 0]).float32, [0.25, 0.5, 0.0, 1.0]);
            assert_eq!(clear_in_components(v, [2, 1, 0, 3]).float32, [0.5, 0.0, 1.0, 0.25]);
            let u = vk::ClearColorValue { uint32: [3, 0, 0, 0] };
            assert_eq!(clear_in_components(u, [3, 2, 1, 0]).uint32, [0, 0, 0, 3]);
            let i = vk::ClearColorValue { int32: [-1, 2, 3, i32::MIN] };
            assert_eq!(clear_in_components(i, [3, 2, 1, 0]).int32, [i32::MIN, 3, 2, -1]);
        }
    }

    /// The set the engine's colour-target table writes (`native_pass::tables::color_format`, the pairs of `COLOR_STD`, standard
    /// swap) is inside the set a texture takes: every format a target writes gets a value for the code 0xC0 and, with a four
    /// channel format, for 0x40 and 0x80. The target path (`dcc_clear`) gives the same value for the same format and the standard swap.
    #[test]
    fn every_format_the_engine_writes_as_a_target_is_valued_as_a_texture() {
        use crate::gpu::native_pass::tables::color_format;
        let (mut seen, mut unvalued) = (0, 0);
        for fmt in 0..32 {
            for ntype in 0..8 {
                let Ok(vkf) = color_format(fmt, ntype, 0) else { continue };
                let fid = id(vkf);
                // covcb: E5B9G9R9 (COLOR_5_9_9_9, number type FLOAT) is a target format with no "1" a DCC code names (a shared exponent,
                // `NO_ONE_LAYOUTS`): the code 0xC0 over it stays refused by name for a texture and a target, code 0x00 is zero.
                if vkf == vk::Format::E5B9G9R9_UFLOAT_PACK32 {
                    assert_eq!(dcc_clear_view(DccCode::C1111, fid, true).err(), Some(name::TEXTURE_DCC_VALUE_UNPROVEN));
                    assert_eq!(dcc_clear(DccCode::C1111, vkf, 0, None).err(), Some(name::DCC_ALPHA_UNPROVEN));
                    assert!(dcc_clear_view(DccCode::C0000, fid, true).is_ok() && dcc_clear(DccCode::C0000, vkf, 0, None).is_ok());
                    unvalued += 1;
                    continue;
                }
                let got = dcc_clear_view(DccCode::C1111, fid, true).unwrap_or_else(|e| panic!("{vkf:?}: {e}"));
                if let Ok(want) = dcc_clear(DccCode::C1111, vkf, 0, None) {
                    unsafe { assert_eq!((got.uint32, got.float32.map(f32::to_bits)), (want.uint32, want.float32.map(f32::to_bits)), "{vkf:?}") };
                }
                for c in [DccCode::C0001, DccCode::C1110] {
                    if let Ok(want) = dcc_clear(c, vkf, 0, None) {
                        let got = dcc_clear_view(c, fid, true).unwrap();
                        unsafe { assert_eq!((got.uint32, got.float32.map(f32::to_bits)), (want.uint32, want.float32.map(f32::to_bits)), "{vkf:?} {c:?}") };
                    }
                }
                seen += 1;
            }
        }
        // 43 pairs the old T# table names and the four covcb2t added at swap 0 (2_10_10_10 SNORM and SINT, 1_5_5_5 and 4_4_4_4 UNORM), whose T# ids
        // (51, 55, 134, 136) are the optional forms of `vkformat`; one pair (5_9_9_9) is refused by name.
        assert_eq!((seen, unvalued), (47, 1));
    }

    #[test]
    fn a_register_clear_is_taken_only_when_the_bits_come_back() {
        use vk::Format as F;
        // 8888 unorm: R = 0x10, G = 0x20, B = 0x30, A = 0xFF.
        let v = dcc_clear(DccCode::Register, F::R8G8B8A8_UNORM, 0, Some([0xFF30_2010, 0])).unwrap();
        let f = unsafe { v.float32 };
        assert_eq!(f.map(|x| (x * 255.0).round() as u32), [0x10, 0x20, 0x30, 0xFF]);
        // 16 bit float: 1.0 (0x3C00), 0.5 (0x3800), -2.0 (0xC000), 0.
        let v = dcc_clear(DccCode::Register, F::R16G16B16A16_SFLOAT, 0, Some([0x3800_3C00, 0x0000_C000])).unwrap();
        assert_eq!(unsafe { v.float32 }, [1.0, 0.5, -2.0, 0.0]);
        // A NaN (0x7E00) is refused; the most negative snorm code has no bit-exact value.
        assert_eq!(dcc_clear(DccCode::Register, F::R16G16B16A16_SFLOAT, 0, Some([0x0000_7E00, 0])).err().unwrap(), name::CLEAR_INEXACT);
        assert_eq!(dcc_clear(DccCode::Register, F::R8G8B8A8_SNORM, 0, Some([0x0000_0080, 0])).err().unwrap(), name::CLEAR_INEXACT);
        // Integers are exact; a signed value is sign extended.
        let v = dcc_clear(DccCode::Register, F::R8G8B8A8_SINT, 0, Some([0x0000_00FF, 0])).unwrap();
        assert_eq!(unsafe { v.int32 }, [-1, 0, 0, 0]);
        // 32 bit components do not fit the two words; sRGB and another swap are unproven.
        assert_eq!(dcc_clear(DccCode::Register, F::R32G32B32A32_UINT, 0, Some([0; 2])).err().unwrap(), name::CLEAR_WORD_UNPROVEN);
        assert_eq!(dcc_clear(DccCode::Register, F::R8G8B8A8_SRGB, 0, Some([0; 2])).err().unwrap(), name::CLEAR_WORD_UNPROVEN);
        assert_eq!(dcc_clear(DccCode::Register, F::R8G8B8A8_UNORM, 1, Some([0; 2])).err().unwrap(), name::CLEAR_WORD_UNPROVEN);
        assert_eq!(dcc_clear(DccCode::Register, F::R8G8B8A8_UNORM, 0, None).err().unwrap(), name::CLEAR_WORD_UNPROVEN);
    }

    #[test]
    fn the_htile_words_of_0_half_and_1_in_both_layouts() {
        // No stencil: max Z << 18 | min Z << 4. 0.0 -> 0; 1.0 -> 0x3FFF; 0.5 -> 0x2000 (8191.5 + 0.5 = 8192).
        assert_eq!(htile_word(0.0, false), 0);
        assert_eq!(htile_word(1.0, false), (0x3FFF << 18) | (0x3FFF << 4));
        assert_eq!(htile_word(0.5, false), (0x2000 << 18) | (0x2000 << 4));
        // With stencil: Z range (zMax << 6) at bit 12, SR 0xF at bit 4.
        assert_eq!(htile_word(0.0, true), 0xF0);
        assert_eq!(htile_word(1.0, true), ((0x3FFF << 6) << 12) | 0xF0);
        assert_eq!(htile_word(0.5, true), ((0x2000 << 6) << 12) | 0xF0);
    }

    #[test]
    fn an_htile_word_is_a_clear_only_when_it_is_the_clear_words_value() {
        use vk::Format as F;
        let d = |x: f32| x.to_bits();
        // Depth 0.0, no stencil layout, a D32 image: the zero word.
        assert_eq!(htile_clear(0, d(0.0), 0, true, F::D32_SFLOAT), Ok(DepthClear { depth: 0.0, stencil: None }));
        // A stencil image under the depth-only layout clears the depth plane only.
        assert_eq!(htile_clear(0, d(0.0), 7, true, F::D32_SFLOAT_S8_UINT), Ok(DepthClear { depth: 0.0, stencil: None }));
        // The layout with stencil results clears both: the stencil is DB_STENCIL_CLEAR's low byte.
        assert_eq!(htile_clear(htile_word(1.0, true), d(1.0), 0x1AB, false, F::D32_SFLOAT_S8_UINT), Ok(DepthClear { depth: 1.0, stencil: Some(0xAB) }));
        // The layout with stencil needs a stencil plane.
        assert_eq!(htile_clear(htile_word(1.0, true), d(1.0), 0, false, F::D32_SFLOAT), Err(name::HTILE_WORD));
        // 0.5 in D32 is exact; in D16 it is not (32767.5 rounds away); 1.0 is.
        assert!(htile_clear(htile_word(0.5, false), d(0.5), 0, true, F::D32_SFLOAT).is_ok());
        assert_eq!(htile_clear(htile_word(0.5, false), d(0.5), 0, true, F::D16_UNORM), Err(name::CLEAR_INEXACT));
        assert!(htile_clear(htile_word(1.0, false), d(1.0), 0, true, F::D16_UNORM).is_ok());
        // A word that is not the clear word: the "uncompressed" words, PAL's initial word, another depth.
        for w in [0xfffc_000f, 0xffff_f30f, 0xF, 0x1234_5678] {
            assert_eq!(htile_clear(w, d(0.0), 0, false, F::D32_SFLOAT_S8_UINT), Err(name::HTILE_WORD));
            assert_eq!(htile_clear(w, d(0.0), 0, true, F::D32_SFLOAT), Err(name::HTILE_WORD));
        }
        assert_eq!(htile_clear(0, d(0.5), 0, true, F::D32_SFLOAT), Err(name::HTILE_WORD));
        // A NaN or out of range clear depth.
        assert_eq!(htile_clear(0, f32::NAN.to_bits(), 0, true, F::D32_SFLOAT), Err(name::CLEAR_INEXACT));
        assert_eq!(htile_clear(0, d(2.0), 0, true, F::D32_SFLOAT), Err(name::CLEAR_INEXACT));
    }

    #[test]
    fn pending_fills_are_taken_by_the_first_target_and_replaced_by_the_next_fill() {
        let mut p = Pending::default();
        p.add(0x1000, 0x1000 + 0x48000, 0);
        // The same block filled again replaces the first (one entry).
        p.add(0x1000, 0x1000 + 0x48000, 0);
        assert_eq!(p.find(0x1000, 0x1000 + 0x48000), Found::Whole(MetaFill { lo: 0x1000, hi: 0x49000, word: 0, index: 1 }));
        // A target whose metadata is only part of the fill still finds it whole, and takes just its range.
        assert!(matches!(p.find(0x1000, 0x1000 + 0x8000), Found::Whole(_)));
        p.take(0x1000, 0x1000 + 0x8000);
        assert_eq!(p.find(0x1000, 0x2000), Found::None);
        assert!(matches!(p.find(0x1000 + 0x8000, 0x1000 + 0x10000), Found::Whole(_)));
        // A fill that holds the first byte but not the range is partial.
        assert!(matches!(p.find(0x1000 + 0x40000, 0x1000 + 0x60000), Found::Partial(_)));
        // A second fill of a shared block comes after the first was taken: one more clear, for the next target only.
        p.add(0x1000, 0x1000 + 0x48000, 0);
        let Found::Whole(f) = p.find(0x1000, 0x1000 + 0x48000) else { panic!() };
        assert_eq!(f.index, 2);
        p.take(0x1000, 0x1000 + 0x48000);
        assert!(p.is_empty());
        // A memset in pieces: fills that follow each other with one word hold the range together; a gap or another word does not.
        let mut q = Pending::default();
        for i in 0..8u64 {
            q.add(0x10_0000 + i * 0x10000, 0x10_0000 + (i + 1) * 0x10000, 0);
        }
        assert!(matches!(q.find(0x10_0000, 0x10_0000 + 0x80000), Found::Whole(f) if f.lo == 0x10_0000 && f.hi == 0x18_0000 && f.word == 0));
        assert!(matches!(q.find(0x10_0000, 0x10_0000 + 0x90000), Found::Partial(_)));
        q.add(0x13_0000, 0x14_0000, 7);
        assert!(matches!(q.find(0x10_0000, 0x10_0000 + 0x80000), Found::Partial(_)));
        q.take(0x10_0000, 0x11_0000);
        assert!(matches!(q.find(0x10_0000, 0x12_0000), Found::Partial(_)));
        q.take(0x10_0000, 0x12_0000);
        q.add(0x10_0000, 0x11_0000, 0);
        assert!(matches!(q.find(0x10_0000, 0x12_0000), Found::Partial(_)));
        // A write over a fill removes it.
        p.add(0, 0x100, 0x40404040);
        p.subtract(0x40, 0x80);
        assert_eq!(p.find(0, 0x100), Found::Partial(MetaFill { lo: 0, hi: 0x40, word: 0x40404040, index: 3 }));
    }

    // ---- ALIAS-07b: an HTILE word read aspect by aspect -------------------------------------------------------------------------------

    fn parts(word: u32, stencil_layout: bool, format: vk::Format) -> Result<HtileParts, &'static str> {
        htile_parts(word, 0.25f32.to_bits(), 0x55, !stencil_layout, format)
    }

    #[test]
    fn htile_parts_reads_every_pair_of_aspects_in_both_layouts() {
        let (z, zs) = (vk::Format::D32_SFLOAT, vk::Format::D32_SFLOAT_S8_UINT);
        // Depth only (no stencil in the word): the clear word, the uncompressed word, and anything else.
        let clear = htile_word(0.25, false);
        assert_eq!(parts(clear, false, z).map(|p| (p.depth, p.stencil)), Ok((Part::Clear, None)));
        assert_eq!(parts(htile_uncompressed(false), false, z).map(|p| (p.depth, p.stencil)), Ok((Part::Plain, None)));
        for word in [0u32, 0x1234_5678, clear ^ 0x10, htile_uncompressed(false) ^ 1] {
            assert_eq!(parts(word, false, z).map(|_| ()), Err(name::HTILE_WORD), "word {word:#x}");
        }
        // Depth and stencil: the four pairs. The depth bits are the depth mask's, the stencil bits bits 4 to 9.
        let (dc, dp) = (htile_word(0.25, true) & HTILE_DEPTH_WRITEMASK, htile_uncompressed(true) & HTILE_DEPTH_WRITEMASK);
        let (sc, sp) = (0x0F0u32, 0x3F0u32);
        for (d, dpart) in [(dc, Part::Clear), (dp, Part::Plain)] {
            for (s, spart) in [(sc, Part::Clear), (sp, Part::Plain)] {
                let p = parts(d | s, true, zs).unwrap();
                assert_eq!((p.depth, p.stencil, p.depth_value, p.stencil_value), (dpart, Some(spart), 0.25, 0x55), "word {:#x}", d | s);
            }
        }
        // A stencil nibble no rule reads, a depth part no rule reads, and the stencil layout of a format with no stencil.
        assert_eq!(parts(dc | 0x1F0, true, zs).map(|_| ()), Err(name::HTILE_WORD));
        assert_eq!(parts(0x1234_5678 & HTILE_DEPTH_WRITEMASK | sc, true, zs).map(|_| ()), Err(name::HTILE_WORD));
        assert_eq!(parts(dc | sc, true, z).map(|_| ()), Err(name::HTILE_WORD));
        // Bits 8 and 9 of the Z-only layout are minz bits (Mesa `ac_htile_dword.z`): an uncompressed word with a Z range that is not [0, 1].
        let narrow = parts(htile_uncompressed(false) | 0x0000_0300, false, z).unwrap();
        assert_eq!((narrow.depth, narrow.z_range_narrow), (Part::Plain, true), "minz is no longer 0: the Z range is not [0, 1]");
    }

    /// ALIAS-07b-expanded: every zmask value 0..=0xF and every smem value 0..=3 of both layouts, with the neutral and a narrow range.
    #[test]
    fn htile_parts_reads_every_zmask_and_smem_value() {
        let (z, zs) = (vk::Format::D32_SFLOAT, vk::Format::D32_SFLOAT_S8_UINT);
        let clear_z = htile_word(0.25, false);
        let clear_zs = htile_word(0.25, true);
        // Z only: zmask 0xF is Plain for any minz/maxz; 0 is Clear only as the whole clear word; 1..=0xE is the refusal and `compressed`.
        for zmask in 0..=0xFu32 {
            for range in [0x3FFF_u32 << 18, (0x1000u32 << 18) | (0x0200 << 4), 0] {
                let word = zmask | range;
                let got = parts(word, false, z);
                match zmask {
                    0xF => {
                        let p = got.unwrap();
                        assert_eq!((p.depth, p.stencil), (Part::Plain, None), "word {word:#x}");
                        assert_eq!(p.z_range_narrow, range != 0x3FFF_u32 << 18, "word {word:#x}");
                        assert!(!htile_word_compressed(word, false));
                    }
                    0 if word == clear_z => assert_eq!(got.unwrap().depth, Part::Clear),
                    _ => {
                        assert_eq!(got.map(|_| ()), Err(name::HTILE_WORD), "word {word:#x}");
                        assert_eq!(htile_word_compressed(word, false), (1..=0xE).contains(&zmask), "word {word:#x}");
                    }
                }
            }
        }
        // With stencil: zmask x smem x sr, neutral and narrow Z range, the unused bits set or clear.
        for zmask in 0..=0xFu32 {
            for smem in 0..=3u32 {
                for sr in [0xFu32, 0, 0x5] {
                    for zrange in [0xFFFF_F000u32, 0x1234_5000 & 0xFFFF_F000] {
                        let word = zmask | (sr << 4) | (smem << 8) | zrange;
                        let got = parts(word, true, zs);
                        let depth_clear = word & HTILE_DEPTH_WRITEMASK == clear_zs & HTILE_DEPTH_WRITEMASK;
                        let expect_depth = match zmask {
                            0xF => Some(Part::Plain),
                            0 if depth_clear => Some(Part::Clear),
                            _ => None,
                        };
                        let expect_stencil = match smem {
                            3 => Some(Part::Plain),
                            0 if sr == 0xF => Some(Part::Clear),
                            _ => None,
                        };
                        match (expect_depth, expect_stencil, got) {
                            (Some(d), Some(s), Ok(p)) => {
                                assert_eq!((p.depth, p.stencil), (d, Some(s)), "word {word:#x}");
                                assert_eq!(p.pretest_set, s == Part::Plain && sr != 0xF, "word {word:#x}");
                                assert_eq!(p.z_range_narrow, d == Part::Plain && zrange != 0xFFFF_F000, "word {word:#x}");
                            }
                            (_, _, got) => assert_eq!(got.map(|_| ()), Err(name::HTILE_WORD), "word {word:#x}"),
                        }
                        assert_eq!(htile_word_compressed(word, true), (1..=0xE).contains(&zmask) || matches!(smem, 1 | 2), "word {word:#x}");
                    }
                }
            }
        }
        // The unused bits (11:10) of the layout with stencil name nothing: a word with one set is no rule's.
        assert_eq!(parts(htile_uncompressed(true) | 0, true, zs).map(|p| p.depth), Ok(Part::Plain));
        assert_eq!(parts(htile_uncompressed(true) & !0x3FF | 0x3FF | 0x400, true, zs).map(|_| ()), Err(name::HTILE_WORD));
    }

    /// ALIAS-07b-expanded: where the whole word is a clear (or the uncompressed word) `htile_parts` is what it was.
    #[test]
    fn htile_parts_clear_unchanged_and_agrees_with_classify_tile() {
        let (z, zs) = (vk::Format::D32_SFLOAT, vk::Format::D32_SFLOAT_S8_UINT);
        for stencil_layout in [false, true] {
            let format = if stencil_layout { zs } else { z };
            let p = parts(htile_uncompressed(stencil_layout), stencil_layout, format).unwrap();
            assert_eq!((p.depth, p.stencil.is_some(), p.z_range_narrow, p.pretest_set), (Part::Plain, stencil_layout, false, false));
            let c = parts(htile_word(0.25, stencil_layout), stencil_layout, format).unwrap();
            assert_eq!((c.depth, c.stencil, c.z_range_narrow, c.pretest_set), (Part::Clear, stencil_layout.then_some(Part::Clear), false, false));
        }
    }

    #[test]
    fn htile_parts_and_htile_clear_agree_where_the_whole_word_is_a_clear() {
        let zs = vk::Format::D32_SFLOAT_S8_UINT;
        for k in 0..=64u32 {
            let depth = k as f32 / 64.0;
            for stencil_layout in [false, true] {
                let format = if stencil_layout { zs } else { vk::Format::D32_SFLOAT };
                let word = htile_word(depth, stencil_layout);
                let whole = htile_clear(word, depth.to_bits(), 7, !stencil_layout, format);
                let by_part = htile_parts(word, depth.to_bits(), 7, !stencil_layout, format);
                let (w, p) = (whole.unwrap(), by_part.unwrap());
                assert_eq!((p.depth, p.depth_value), (Part::Clear, w.depth));
                assert_eq!(p.stencil, stencil_layout.then_some(Part::Clear));
                assert_eq!(w.stencil, stencil_layout.then_some(7));
            }
        }
        // Many words: where `htile_clear` says Ok, `htile_parts` agrees; a word that is neither is the same refusal in both.
        let depth = 1.0f32.to_bits();
        for word in (0..4096u32).map(|i| i.wrapping_mul(0x9E37_79B1)).chain([0, u32::MAX, htile_word(1.0, true), htile_word(1.0, false)]) {
            for stencil_layout in [false, true] {
                let format = if stencil_layout { zs } else { vk::Format::D32_SFLOAT };
                if htile_clear(word, depth, 0, !stencil_layout, format).is_ok() {
                    let p = htile_parts(word, depth, 0, !stencil_layout, format).unwrap();
                    assert_eq!(p.depth, Part::Clear, "word {word:#x}");
                }
            }
        }
    }

    #[test]
    fn htile_parts_keeps_the_depth_range_and_d16_rules_of_htile_clear() {
        let zs = vk::Format::D32_SFLOAT_S8_UINT;
        for bits in [(-0.5f32).to_bits(), 1.5f32.to_bits(), f32::NAN.to_bits()] {
            assert_eq!(htile_parts(0, bits, 0, true, vk::Format::D32_SFLOAT).map(|_| ()), Err(name::CLEAR_INEXACT));
        }
        // D16: only 0 and 1 are exact clears; an interior value is inexact (a plain word of it is still plain).
        let d16 = vk::Format::D16_UNORM;
        assert!(htile_parts(htile_word(1.0, false), 1.0f32.to_bits(), 0, true, d16).is_ok());
        assert_eq!(htile_parts(htile_word(0.5, false), 0.5f32.to_bits(), 0, true, d16).map(|_| ()), Err(name::CLEAR_INEXACT));
        assert_eq!(htile_parts(htile_uncompressed(false), 0.5f32.to_bits(), 0, true, d16).map(|p| p.depth), Ok(Part::Plain));
        let _ = zs;
    }

    #[test]
    fn the_htile_word_rounds_as_lroundf_does() {
        // Mesa HTILE_Z_CLEAR_REG: `lroundf(depth * 0x3FFF)`, the product in f32, halves away from zero.
        for k in 0..=0x3FFFu32 {
            for nudge in [-1i32, 0, 1] {
                let depth = f32::from_bits((k as f32 / 16383.0).to_bits().wrapping_add(nudge as u32));
                if !(0.0..=1.0).contains(&depth) {
                    continue;
                }
                let want = (f64::from(depth * 0x3FFF as f32)).round() as u32;
                assert_eq!(htile_word(depth, false) >> 4 & 0x3FFF, want & 0x3FFF, "depth {depth}");
                assert_eq!(htile_word(depth, false) >> 18, want, "max z of {depth}");
            }
        }
        // The two uncompressed words and the clear words of the endpoints.
        assert_eq!((htile_uncompressed(false), htile_uncompressed(true)), (0xFFFC_000F, 0xFFFF_F3FF));
        assert_eq!(htile_word(1.0, true) & HTILE_STENCIL_WRITEMASK, 0x0F0);
        assert_eq!(HTILE_DEPTH_WRITEMASK | HTILE_STENCIL_WRITEMASK, u32::MAX);
    }

    /// Z clear registers kept with a fill: each value the fill was recorded with comes back by the fill, a split piece, and a merged run; a fill
    /// recorded without registers has none; a later fill replaces them where it replaces the fill; pieces of one memset made with other registers
    /// are not one fill.
    #[test]
    fn clear_registers_stay_with_the_fill_they_were_recorded_with() {
        let r = |d: f32, s: Option<u32>| ClearRegs { depth_bits: d.to_bits(), stencil_clear: s };
        let mut p = Pending::default();
        p.add_with_regs(0x1000, 0x2000, 7, Some(r(0.5, Some(3))));
        p.add(0x2000, 0x3000, 7);
        let Found::Whole(first) = p.find(0x1000, 0x2000) else { panic!("whole") };
        assert_eq!(p.regs_of(&first), Some(r(0.5, Some(3))));
        let Found::Whole(second) = p.find(0x2000, 0x3000) else { panic!("whole") };
        assert_eq!(p.regs_of(&second), None, "recorded without registers: none");
        // The same word with other registers is not one fill with its neighbour.
        assert!(matches!(p.find(0x1000, 0x3000), Found::Partial(_)));
        assert_eq!(p.runs(0x1000, 0x3000).len(), 2);
        // A split keeps the registers of both pieces.
        p.subtract(0x1400, 0x1800);
        let pieces = p.runs(0x1000, 0x2000);
        assert_eq!(pieces.len(), 2);
        assert!(pieces.iter().all(|f| p.regs_of(f) == Some(r(0.5, Some(3)))));
        // Pieces of one memset made with the same registers are one fill again.
        let mut q = Pending::default();
        q.add_with_regs(0, 0x100, 1, Some(r(1.0, None)));
        q.add_with_regs(0x100, 0x200, 1, Some(r(1.0, None)));
        let Found::Whole(f) = q.find(0, 0x200) else { panic!("same registers hold the range together") };
        assert_eq!(q.regs_of(&f), Some(r(1.0, None)));
        q.add_with_regs(0x100, 0x200, 1, Some(r(0.25, None)));
        assert!(matches!(q.find(0, 0x200), Found::Partial(_)));
        // A replacement carries its own registers; nothing recorded: no entry at all.
        q.add(0, 0x200, 1);
        let Found::Whole(f) = q.find(0, 0x200) else { panic!("whole") };
        assert_eq!(q.regs_of(&f), None);
        // A big run of fills over one range sweeps the dead entries, never a live one.
        let mut big = Pending::default();
        for i in 0..64u64 {
            big.add_with_regs(0, 0x100, i as u32, Some(r(0.5, None)));
        }
        let Found::Whole(f) = big.find(0, 0x100) else { panic!("whole") };
        assert_eq!((f.word, big.regs_of(&f)), (63, Some(r(0.5, None))));
        assert!(big.regs.len() < 40, "dead entries are swept: {}", big.regs.len());
    }

    /// `ClearRegs::of`: each register stands on its own. A register nothing wrote has no value (the depth one reads as `DEPTH_UNWRITTEN`, the
    /// stencil one as None); the stencil register is read only when proven, bits 7:0 only; a file that wrote neither gives None.
    #[test]
    fn clear_registers_are_read_only_where_the_game_wrote_them() {
        use super::super::regs::{Regs, Space};
        use super::super::targets::depth_block::{DB_DEPTH_CLEAR, DB_STENCIL_CLEAR};
        let idx = |a: u32| (a - 0x28000) / 4;
        let mut regs = Regs::unwritten();
        assert_eq!(ClearRegs::of(&regs), None, "neither written: no value is known");
        regs.set(Space::Ctx, idx(DB_STENCIL_CLEAR), 0xFFFF_FF05);
        let stencil_only = ClearRegs::of(&regs).expect("a stencil-only fast clear still carries DB_STENCIL_CLEAR");
        assert_eq!(stencil_only, ClearRegs { depth_bits: ClearRegs::DEPTH_UNWRITTEN, stencil_clear: Some(5) });
        assert_eq!((stencil_only.depth(), stencil_only.stencil_clear), (None, Some(5)), "each register is Some or None on its own, bits 7:0 only");
        regs.set(Space::Ctx, idx(DB_DEPTH_CLEAR), 0.5f32.to_bits());
        assert_eq!(ClearRegs::of(&regs), Some(ClearRegs { depth_bits: 0.5f32.to_bits(), stencil_clear: Some(5) }));
        // Must change nothing: a file that wrote the depth register gives what it gave before, with or without the stencil one.
        let mut only_depth = Regs::unwritten();
        only_depth.set(Space::Ctx, idx(DB_DEPTH_CLEAR), 1.0f32.to_bits());
        let depth_only = ClearRegs::of(&only_depth).unwrap();
        assert_eq!(depth_only, ClearRegs { depth_bits: 1.0f32.to_bits(), stencil_clear: None });
        assert_eq!((depth_only.depth(), depth_only.stencil_clear), (Some(1.0f32.to_bits()), None));
        // Every value the depth register can hold keeps its bits (and its meaning) except the one NaN that stands for "never written", which no
        // clear depth is.
        for bits in [0u32, 1, 0x3F80_0000, 0x4000_0000, 0xBF80_0000, 0x7F80_0000, 0x7FC0_0001, 0xFFFF_FFFF] {
            let mut regs = Regs::unwritten();
            regs.set(Space::Ctx, idx(DB_DEPTH_CLEAR), bits);
            assert_eq!(ClearRegs::of(&regs).map(|r| (r.depth_bits, r.depth())), Some((bits, Some(bits))), "{bits:#x}");
        }
    }

    /// A fill recorded with only the stencil register keeps it with the fill, as one made with both does; a reader that judges the depth word
    /// finds no usable depth value in it (`htile_parts` refuses `CLEAR_INEXACT` for it, so the readers try 0.0 and 1.0 as they do for any
    /// value no word matches).
    #[test]
    fn a_stencil_only_fill_keeps_its_stencil_register_and_names_no_depth() {
        use super::super::regs::{Regs, Space};
        use super::super::targets::depth_block::DB_STENCIL_CLEAR;
        let mut regs = Regs::unwritten();
        regs.set(Space::Ctx, (DB_STENCIL_CLEAR - 0x28000) / 4, 0x7);
        let kept = ClearRegs::of(&regs).unwrap();
        let mut p = Pending::default();
        p.add_with_regs(0x1000, 0x2000, 0xF0, Some(kept));
        let Found::Whole(fill) = p.find(0x1000, 0x2000) else { panic!("whole") };
        assert_eq!(p.regs_of(&fill), Some(kept));
        assert_eq!(p.regs_of(&fill).and_then(|r| r.stencil_clear), Some(7));
        assert_eq!(htile_parts(0xFFFC_000F, kept.depth_bits, 7, false, vk::Format::D32_SFLOAT_S8_UINT), Err(name::CLEAR_INEXACT));
        // The depth value a reader tries instead still reads the stencil value the fill carried.
        let word = htile_word(1.0, true);
        let parts = htile_parts(word, 1.0f32.to_bits(), 7, false, vk::Format::D32_SFLOAT_S8_UINT).unwrap();
        assert_eq!(parts.stencil_value, 7);
    }
}
