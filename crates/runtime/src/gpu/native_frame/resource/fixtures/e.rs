use ash::vk::{self, Handle};

use crate::gpu::native_frame::{
    compute::{At, GuestRange},
    images::{DCC_ALPHA_ON_MSB, DCC_ENABLE, DCC_PIPE_ALIGNED, NativeImages, NoDiag, TextureLifetime, TextureSpec, format_table, texture_clear_request, texture_spec},
    issue::seam::{Arena, BufRef, FillPoint, FillStart, Hole, HoleSink, ImageStore, ImageUses, Io, RangeMark, RecordedFill, Recorder, Span, Surface, Use},
    metaclear::{
        self, ByteResult, ClearBacking, ClearProducer, MetadataReceipt, OrderedClearFill, Pending, classify_store, current_metadata_backing,
        record_color_materialization,
    },
    resource::*,
    submit::{Stop, pending::ReadRefusal},
};

const FORMAT: vk::Format = vk::Format::R8G8B8A8_UINT;

fn image_region(layer: u32) -> Region {
    let base = 0x1000;
    let surface = Surface {
        base,
        image: vk::Image::from_raw(1),
        view: vk::ImageView::from_raw(2),
        format: FORMAT,
        extent: vk::Extent3D {
            width: 8,
            height: 8,
            depth: 1,
        },
        aspect: vk::ImageAspectFlags::COLOR,
        image_aspect: vk::ImageAspectFlags::COLOR,
    };
    Region {
        resource: Resource::Image {
            id: ImageId {
                logical: 1,
                incarnation: 1,
            },
            surface,
            span: Span {
                base,
                lo: 0,
                hi: 0,
                first: layer,
                count: 1,
            },
        },
        bytes: GuestRange {
            base: base + 256 * u64::from(layer),
            len: 256,
        },
        rect: None,
        z: None,
        samples: None,
    }
}

fn metadata_region(base: u64, len: u64) -> Region {
    Region {
        resource: Resource::Metadata(BufRef {
            buffer: vk::Buffer::from_raw(3),
            offset: base - 0x2000,
            len,
        }),
        bytes: GuestRange { base, len },
        rect: None,
        z: None,
        samples: None,
    }
}

fn backing(bytes: GuestRange) -> Backing {
    Backing {
        allocation: 1,
        storage: Storage::Owned {
            bytes,
            offset: bytes.base,
            lifetime: 7,
        },
        mark: RangeMark {
            touched: 1,
            image: 1,
            cp: 1,
            map: 3,
            copies: 1,
        },
        watch: 1,
    }
}

struct AdvanceMap {
    change: Option<CpuChange>,
}

impl CpuWriteHistory for AdvanceMap {
    fn generation(&self) -> MappingGeneration {
        MappingGeneration(4)
    }

    fn capture(&self, bytes: GuestRange) -> Result<WriteCursor, &'static str> {
        let mut run = backing(bytes);
        run.mark.map = self.generation().0;
        Ok(WriteCursor { run })
    }

    fn record(&mut self, change: CpuChange) -> Result<(), &'static str> {
        self.change = Some(change);
        Ok(())
    }

    fn since(
        &self,
        mut cursor: WriteCursor,
        visit: &mut dyn FnMut(CpuChange) -> Result<(), &'static str>,
    ) -> Result<WriteCursor, &'static str> {
        if let Some(change) = self.change {
            visit(change)?;
        }
        let mut next = cursor.run;
        next.mark.map = self.generation().0;
        cursor.advance(next, 1, MappingGeneration(3))?;
        Ok(cursor)
    }
}

#[derive(Default)]
struct Clears {
    writes: Vec<(vk::Image, u32, [u32; 4])>,
    transition: Option<vk::Image>,
}

impl Recorder for Clears {
    fn cmd(&mut self) -> vk::CommandBuffer {
        vk::CommandBuffer::from_raw(4)
    }

    fn buffer_use(&mut self, _: BufRef, _: Use) {
        panic!("a color clear does not write a metadata buffer");
    }
    fn cp_write(&mut self, _: BufRef, _: &[u32]) -> Result<(), &'static str> {
        Err("fixture_unexpected_buffer_write")
    }
    fn cp_copy(&mut self, _: BufRef, _: BufRef) -> Result<(), &'static str> {
        Err("fixture_unexpected_buffer_copy")
    }
    fn cp_fill(&mut self, _: BufRef, _: u32) -> Result<(), &'static str> {
        Err("fixture_unexpected_buffer_fill")
    }
    fn read_back(&mut self, _: BufRef, _: &mut [u8]) -> Result<(), &'static str> {
        Err("fixture_unexpected_readback")
    }

    fn image_use(&mut self, image: vk::Image, aspect: vk::ImageAspectFlags, usage: Use) {
        assert_eq!(aspect, vk::ImageAspectFlags::COLOR);
        assert_eq!(usage, Use::TransferDst);
        self.transition = Some(image);
    }

    fn clear_color_image(
        &mut self,
        _: vk::CommandBuffer,
        image: vk::Image,
        range: vk::ImageSubresourceRange,
        value: vk::ClearColorValue,
    ) {
        assert_eq!(self.transition.take(), Some(image));
        assert_eq!(
            (range.base_mip_level, range.level_count, range.layer_count),
            (0, 1, 1)
        );
        self.writes
            .push((image, range.base_array_layer, unsafe { value.uint32 }));
    }
}

fn clear_layer(rec: &mut Clears, region: Region, words: [u32; 4]) -> Content {
    let packed = u32::from_le_bytes(words.map(|component| u8::try_from(component).unwrap()));
    let value = metaclear::dcc_clear(metaclear::DccCode::Register, FORMAT, 0, Some([packed, 0]))
        .expect("valid RGBA8 register clear");
    let value = ClearValue::Color {
        format: FORMAT,
        words: unsafe { value.uint32 },
    };
    let store = record_color_materialization(rec, region, value).expect("full native layer clear");
    classify_store(region, &store, &[]).expect("clear recorded in producer format")
}

#[test]
fn dcc_clear() {
    let mut rec = Clears::default();
    let first = image_region(0);
    let second = image_region(1);
    let first_clear = clear_layer(&mut rec, first, [17, 23, 31, 255]);
    let second_clear = clear_layer(&mut rec, second, [41, 51, 61, 127]);
    assert_ne!(first_clear, second_clear);
    assert_eq!(
        rec.writes
            .iter()
            .map(|&(_, layer, words)| (layer, words))
            .collect::<Vec<_>>(),
        [(0, [17, 23, 31, 255]), (1, [41, 51, 61, 127])]
    );
    let missing = Store {
        region: first,
        overwrite: Coverage::Whole,
        content: Content::Unknown(metaclear::name::DCC_COMP_TO_SINGLE),
        origin: None,
    };
    assert_eq!(
        classify_store(first, &missing, &[]),
        Err(metaclear::name::DCC_COMP_TO_SINGLE)
    );
    let native = Store {
        content: Content::Native,
        ..missing
    };
    assert_eq!(classify_store(first, &native, &[]), Ok(Content::Native));

    let mut fills = Pending::default();
    fills.add(0x2000, 0x2020, 0);
    fills.add(0x2008, 0x2018, 0x1010_1010);
    fills.subtract(0x2010, 0x2014);
    assert_eq!(
        fills
            .runs(0x2000, 0x2020)
            .iter()
            .map(|f| (f.lo, f.hi, f.word))
            .collect::<Vec<_>>(),
        [
            (0x2000, 0x2008, 0),
            (0x2008, 0x2010, 0x1010_1010),
            (0x2014, 0x2018, 0x1010_1010),
            (0x2018, 0x2020, 0)
        ]
    );
    assert!(matches!(
        fills.find(0x2000, 0x2020),
        metaclear::Found::Partial(_)
    ));

    let before = backing(GuestRange {
        base: 0x2000,
        len: 32,
    });
    let unaffected = GuestRange {
        base: 0x2000,
        len: 8,
    };
    let remapped = GuestRange {
        base: 0x2010,
        len: 4,
    };
    let mut cpu = AdvanceMap { change: None };
    assert_eq!(
        current_metadata_backing(&cpu, before, unaffected)
            .unwrap()
            .mapping(),
        MappingGeneration(4)
    );
    cpu.record(CpuChange::Remapped {
        old: before.clip(remapped).unwrap(),
        generation: cpu.generation(),
    })
    .unwrap();
    assert_eq!(
        current_metadata_backing(&cpu, before, remapped),
        Err("resource_metadata_backing_changed")
    );
}

#[test]
fn wave3_clear_reinterpretation() {
    let region = image_region(0);
    let mut rec = Clears::default();
    let content = clear_layer(&mut rec, region, [11, 27, 109, 239]);
    let sample_format = vk::Format::R8G8B8A8_UNORM;
    let storage_form = ByteForm::Tiled(format_table::color(FORMAT).unwrap().block);
    let sample_form = ByteForm::Tiled(format_table::color(sample_format).unwrap().block);
    assert_eq!(storage_form.check_pair(sample_form), Ok(()));
    assert_eq!(
        ByteForm::CompressedGuest.check_pair(sample_form),
        Err("resource_compressed_guest_bytes")
    );
    let Resource::Image {
        id,
        mut surface,
        span,
    } = region.resource
    else {
        unreachable!()
    };
    surface.format = sample_format;
    surface.view = vk::ImageView::from_raw(5);
    assert_eq!(
        rec.writes[0],
        (surface.image, span.first, [11, 27, 109, 239])
    );
    let Content::Clear(value) = content else {
        unreachable!()
    };
    let view = Region {
        resource: Resource::Image { id, surface, span },
        ..region
    };
    assert_eq!(
        record_color_materialization(&mut rec, view, value).err(),
        Some(metaclear::name::CLEAR_WORD_UNPROVEN)
    );
    assert_eq!(rec.writes.len(), 1);

    let bytes = metadata_region(0x2000, 16);
    let literal = ResourceVersion {
        id: VersionId(8),
        region: bytes,
        backing: backing(bytes.bytes),
        producer: Producer::Host { event: 9 },
        content: Content::Clear(ClearValue::Fill(0x1010_1010)),
        origin: None,
    };
    let mut proof = MetadataReceipt::new(bytes.bytes).unwrap();
    proof.include(bytes, Evidence::Version(&literal)).unwrap();
    assert_eq!(proof.finish(), Ok(literal.id));
    let mut partial = MetadataReceipt::new(bytes.bytes).unwrap();
    partial
        .include(metadata_region(0x2000, 8), Evidence::Version(&literal))
        .unwrap();
    assert_eq!(partial.finish(), Err("resource_metadata_coverage_unproven"));
    let image_version = ResourceVersion {
        region,
        content,
        ..literal
    };
    let mut invalid = MetadataReceipt::new(bytes.bytes).unwrap();
    assert_eq!(
        invalid.include(bytes, Evidence::Version(&image_version)),
        Err("resource_metadata_producer_missing")
    );
}

struct ClearOrder<'a>(&'a [(Operation, Operation)]);

impl QueueOrder for ClearOrder<'_> {
    fn phase(&self, _: Batch) -> Result<Phase, Stop> {
        Ok(Phase::Recorded)
    }

    fn dependency(&self, writer: Operation, reader: Access) -> Result<Dependency, Stop> {
        match reader {
            Access::Gpu { op, .. } if self.0.contains(&(writer, op)) => Ok(Dependency::Ready),
            _ => Err(Stop("fixture_unordered_writer")),
        }
    }

    fn advance(&self, _: Batch, _: Access) -> Result<Dependency, Stop> {
        panic!("clear evidence must not advance a queue under the image lock")
    }

    fn pending_word(&self, _: Access, _: GuestRange, _: ReadRefusal) -> Result<Dependency, Stop> {
        panic!("clear evidence does not resolve argument words")
    }
}

fn clear_op(slot: usize, seq: u64) -> Operation {
    Operation {
        at: At { queue: slot as u32, submit: 1, packet: 0x1000 + seq * 4, seq },
        batch: Batch { timeline: Timeline::Queue(slot), value: 1 },
        recording: 1,
        ordinal: 0,
    }
}

struct NoTextureBytes;

impl Arena for NoTextureBytes {
    fn locate(&self, _: GuestRange) -> Result<BufRef, &'static str> { Err("fixture_no_bytes") }
    fn read(&self, _: GuestRange, _: &mut [u8]) -> Result<(), &'static str> { Err("fixture_no_bytes") }
    fn save_hole(&self, _: GuestRange) -> Option<&str> { None }
}

impl HoleSink for NoTextureBytes {
    fn hole(&mut self, _: Hole) { panic!("the lifetime check precedes image creation"); }
}

struct RefuseLifetime(metaclear::TextureClearRequest);

impl TextureLifetime<NoDiag> for RefuseLifetime {
    fn clear(&mut self, _: &NativeImages<NoDiag>, _: &Io<'_>, _: &TextureSpec, request: metaclear::TextureClearRequest, _: ImageUses)
        -> Result<Option<metaclear::LifetimeClear>, &'static str>
    {
        assert_eq!(request, self.0);
        Err("fixture_lifetime_provider_called")
    }

    fn decide(&mut self, _: &NativeImages<NoDiag>, _: &TextureSpec, _: &metaclear::LifetimeClear) -> Result<ViewDecision, &'static str> {
        unreachable!()
    }

    fn initialize(&mut self, _: &mut NativeImages<NoDiag>, _: &mut Io<'_>, _: &TextureSpec, _: metaclear::LifetimeClear) -> Result<(), &'static str> {
        unreachable!()
    }
}

#[test]
fn transient_image_lifetime_clear() {
    // Both the opening and gameplay geometry, at independently chosen bases.
    for (base, meta, width, height, metadata_len) in [
        (0x10cf700000_u64, 0x10ea7e6000_u64, 1280_u32, 720_u32, 0x9000),
        (0x10e0fc0000_u64, 0x10ea768000_u64, 1920_u32, 1080_u32, 0x14000),
    ] {
        let encoded_meta = meta >> 8;
        let dst = 4 | (5 << 3) | (6 << 6) | (7 << 9);
        let (w, h) = (width - 1, height - 1);
        let words = [
            (base >> 8) as u32, (71 << 20) | ((w & 3) << 30), (w >> 2) | (h << 14),
            dst | (27 << 20) | (9 << 28), 0, 0,
            DCC_ENABLE | DCC_PIPE_ALIGNED | DCC_ALPHA_ON_MSB | ((encoded_meta as u32 & 0xff) << 24),
            (encoded_meta >> 8) as u32,
        ];
        let spec = texture_spec(&words).unwrap();
        let request = texture_clear_request(&spec).unwrap();
        assert_eq!(request.metadata_bytes, GuestRange { base: meta, len: metadata_len });
        assert!(request.plane.len > u64::from(width) * u64::from(height) * 8);
        let mut images = NativeImages::<NoDiag>::new();
        images.set_texture_lifetime(Box::new(RefuseLifetime(request)));
        let mut rec = Clears::default();
        let mut io = Io { arena: &NoTextureBytes, rec: &mut rec, holes: &mut NoTextureBytes };
        assert_eq!(images.texture(&mut io, &words, false).err(), Some("fixture_lifetime_provider_called"));
        assert_eq!(images.texture(&mut io, &words, false).err(), Some("fixture_lifetime_provider_called"));

        let shadows = clear_op(2, 1);
        let fill_op = clear_op(0, 2);
        let sample = clear_op(0, 3);
        let reader = Access::Gpu { op: sample, usage: Use::Read };
        let ordered = ClearOrder(&[(shadows, fill_op), (fill_op, sample)]);
        let unordered = ClearOrder(&[(fill_op, sample)]);
        let fill = RecordedFill {
            at: fill_op.at,
            range: request.metadata_bytes,
            word: 0,
            point: FillPoint {
                start: FillStart { before: 1, memory: 1, map: 3, events: 1 },
                slot: 0,
                batch: fill_op.batch.value,
                version: 2,
                buffer: BufRef { buffer: vk::Buffer::from_raw(3), offset: 0, len: metadata_len },
            },
        };
        let data = backing(request.plane);
        let meta = backing(request.metadata_bytes);
        let plane = [ClearBacking { bytes: request.plane, at_fill: data }];
        let metadata = [ClearBacking { bytes: request.metadata_bytes, at_fill: meta }];
        let prove = |fill: Option<RecordedFill>, cpu: &AdvanceMap, order: &ClearOrder<'_>| {
            let writers = [shadows];
            let source = fill.map(|fill| ClearProducer { fill, operation: fill_op, plane: &plane, metadata: &metadata, plane_writers: &writers });
            OrderedClearFill::prove(request, source, reader, cpu, order)
        };
        let cpu = AdvanceMap { change: None };
        assert_eq!(prove(None, &cpu, &ordered).err(), Some("resource_clear_producer_missing"));
        let short = RecordedFill { range: GuestRange { len: metadata_len - 0x1000, ..fill.range }, ..fill };
        assert_eq!(prove(Some(short), &cpu, &ordered).err(), Some("texture_dcc_fill_partial"));
        assert_eq!(prove(Some(fill), &cpu, &unordered).err(), Some("fixture_unordered_writer"));
        let remapped = AdvanceMap { change: Some(CpuChange::Remapped { old: data, generation: cpu.generation() }) };
        assert_eq!(prove(Some(fill), &remapped, &ordered).err(), Some("resource_metadata_backing_changed"));

        let expired = prove(Some(fill), &cpu, &ordered).unwrap();
        assert_eq!(expired.finish_with(|_, _, _| Err("resource_metadata_order_unproven")).err(), Some("resource_metadata_order_unproven"));
        let clear = prove(Some(fill), &cpu, &ordered).unwrap().finish_with(|_, bytes, current| {
            assert_eq!(bytes, request.metadata_bytes);
            assert_eq!(current.storage, meta.storage);
            assert_eq!(current.mapping(), cpu.generation());
            // The combined fixture supplies this version from I's actual write through A.
            Ok(VersionId(10))
        }).unwrap();
        assert_eq!(clear.value_for(request, ViewDecision::Compatible), Err("resource_clear_lifetime_mismatch"));
        let value = clear.value_for(request, ViewDecision::NewLifetime).unwrap();
        assert_eq!(value, ClearValue::Color { format: vk::Format::R16G16B16A16_SFLOAT, words: [0; 4] });
        let inputs = clear.inputs();
        assert_eq!(inputs.sources, &[VersionId(10)]);
        assert_eq!(inputs.metadata[0].0, request.metadata_bytes);
        assert_eq!(inputs.plane[0].0, request.plane);
        assert_eq!((inputs.producer, inputs.reader), (fill_op, reader));

        let region = image_region(0);
        let Resource::Image { mut surface, mut span, .. } = region.resource else { unreachable!() };
        surface.base = base;
        surface.format = spec.format;
        surface.extent = vk::Extent3D { width, height, depth: 1 };
        surface.image = vk::Image::from_raw(20);
        span.base = base;
        let region = Region {
            resource: Resource::Image { id: ImageId { logical: 2, incarnation: 2 }, surface, span },
            bytes: request.plane,
            ..region
        };
        let mut rec = Clears::default();
        let store = record_color_materialization(&mut rec, region, value).unwrap();
        assert_eq!(rec.writes, [(surface.image, 0, [0; 4])]);
        assert_eq!(metaclear::recorded_color(region, &store), Ok(Content::Clear(value)));

        // A real draw samples this clear and writes two distinct attachments.
        // E checks the colour proof at each read; B/G supply the actual draw
        // reservations and I publishes/checks the cross-queue read in integration.
        let attachment = |base, handle, format, len| {
            let surface = Surface { base, image: vk::Image::from_raw(handle), view: vk::ImageView::from_raw(handle + 1), format, ..surface };
            let span = Span { base, ..span };
            Region {
                resource: Resource::Image { id: ImageId { logical: handle, incarnation: 1 }, surface, span },
                bytes: GuestRange { base, len },
                ..region
            }
        };
        let hdr = attachment(0x10bf900000, 40, spec.format, request.plane.len);
        let rgba8 = attachment(0x10c4590000, 50, vk::Format::R8G8B8A8_UNORM, request.plane.len / 2);
        let reduction = clear_op(0, 4);
        let rgba_reader = clear_op(1, 5);
        let temporal = clear_op(0, 6);
        let draw_order = ClearOrder(&[(sample, reduction), (sample, rgba_reader), (sample, temporal)]);
        let produced = |region| Store { region, overwrite: Coverage::Whole, content: Content::Native, origin: None };
        let reads = |hdr_store: Option<Store>, rgba_store: Option<Store>| {
            for (destination, writer, consumer) in [(hdr, hdr_store, reduction), (rgba8, rgba_store, rgba_reader), (rgba8, rgba_store, temporal)] {
                let access = Access::Gpu { op: consumer, usage: Use::Read };
                metaclear::MetadataOrder::prove(&draw_order, sample, access)?;
                let writer = writer.ok_or("fixture_attachment_missing")?;
                assert_eq!(metaclear::recorded_color(destination, &writer)?, Content::Native);
            }
            Ok(())
        };
        assert_eq!(reads(Some(produced(hdr)), Some(produced(rgba8))), Ok(()));
        assert_eq!(reads(None, Some(produced(rgba8))), Err("fixture_attachment_missing"));
        assert_eq!(reads(Some(produced(hdr)), None), Err("fixture_attachment_missing"));
        assert_eq!(reads(Some(produced(hdr)), Some(store)), Err(metaclear::name::DCC_COMP_TO_SINGLE));
    }
}

#[test]
fn late_color_initialization_and_metadata_writes() {
    let writer = clear_op(0, 1);
    let bytes = GuestRange { base: 0x10ea83f000, len: 0x1000 };
    let buffer = BufRef { buffer: vk::Buffer::from_raw(3), offset: 0x4000, len: bytes.len };
    let fill = RecordedFill {
        at: writer.at,
        range: bytes,
        word: 0x1010_1010,
        point: FillPoint {
            start: FillStart { before: 1, memory: 1, map: 3, events: 1 },
            slot: 0, batch: writer.batch.value, version: 2, buffer,
        },
    };
    let declaration = metaclear::metadata_write(writer, 1, Use::Write, bytes, buffer, Coverage::Whole).unwrap();
    let recorded = NativeImages::<NoDiag>::recorded_metadata_fill(declaration, fill, declaration.reach).unwrap();
    assert_eq!(recorded.content, Content::Clear(ClearValue::Fill(fill.word)));
    let later = WriteDeclaration { op: clear_op(0, 2), ..declaration };
    assert_eq!(NativeImages::<NoDiag>::recorded_metadata_fill(later, fill, later.reach).err(), Some("resource_clear_fill_changed"));
    let wrong_buffer = Region { resource: Resource::Metadata(BufRef { offset: 0, ..buffer }), ..declaration.reach };
    assert_eq!(NativeImages::<NoDiag>::recorded_metadata_fill(declaration, fill, wrong_buffer).err(), Some("resource_byte_destination_unproven"));

    let image = image_region(0);
    let logical = ClearValue::Color { format: FORMAT, words: [17, 93, 31, 255] };
    let mut rec = Clears::default();
    let image_clear = record_color_materialization(&mut rec, image, logical).unwrap();
    assert_eq!(metaclear::recorded_color(image, &recorded), Err(metaclear::name::DCC_COMP_TO_SINGLE));
    assert_eq!(metaclear::recorded_color(image, &image_clear), Ok(Content::Clear(logical)));
    assert_eq!(metaclear::recorded_color(image_region(1), &image_clear), Err(metaclear::name::DCC_COMP_TO_SINGLE));
    assert_eq!(ByteResult::store_binding(declaration, &image_clear, bytes), Err("resource_byte_destination_unproven"));
}

struct CpuOrder {
    phase: Phase,
    producer: Operation,
}

impl QueueOrder for CpuOrder {
    fn phase(&self, batch: Batch) -> Result<Phase, Stop> {
        if batch == self.producer.batch { Ok(self.phase) } else { Err(Stop("fixture_unknown_batch")) }
    }

    fn dependency(&self, writer: Operation, _: Access) -> Result<Dependency, Stop> {
        Ok(if writer == self.producer { Dependency::Ready } else { Dependency::Retry })
    }

    fn advance(&self, _: Batch, _: Access) -> Result<Dependency, Stop> {
        panic!("receipt checks may not wait")
    }

    fn pending_word(&self, _: Access, _: GuestRange, _: ReadRefusal) -> Result<Dependency, Stop> {
        panic!("receipt checks use the original result")
    }
}

#[test]
fn cpu_visibility_preserves_command_time_destination() {
    let producer = clear_op(7, 59408);
    let later = clear_op(7, 59409);
    let word = GuestRange { base: 0x10209ae000, len: 4 };
    let buffer = BufRef { buffer: vk::Buffer::from_raw(5), offset: 0x200, len: 4 };
    let region = Region { resource: Resource::Buffer(buffer), bytes: word, rect: None, z: None, samples: None };
    let declaration = WriteDeclaration { op: producer, output: 0, usage: Use::Write, reach: region, load: Coverage::None, overwrite: Coverage::Whole };
    let result = Store { region, overwrite: Coverage::Whole, content: Content::Plain, origin: None };
    let borrowed = GuestRange { base: 0x11de5013f0, len: 4 }; // Input to the refused command, not a resolved store address.
    assert_eq!(ByteResult::store_binding(declaration, &result, borrowed), Err("resource_byte_destination_unproven"));
    assert_eq!(ByteResult::store_binding(declaration, &result, word), Ok(buffer));
    let unrelated = Region { bytes: borrowed, ..region };
    assert_eq!(ByteResult::store_binding(declaration, &Store { region: unrelated, ..result }, word), Err("resource_byte_destination_unproven"));

    let access = Access::CpuRead { slot: None };
    let submitted = CpuOrder { phase: Phase::Submitted, producer };
    assert_eq!(ByteResult::require_completed(&submitted, producer, access), Err("resource_byte_result_pending"));
    let complete = CpuOrder { phase: Phase::Completed, producer };
    assert_eq!(ByteResult::require_completed(&complete, producer, access), Ok(()));
    assert_eq!(ByteResult::require_completed(&complete, later, access), Err("resource_byte_result_pending"));
}
