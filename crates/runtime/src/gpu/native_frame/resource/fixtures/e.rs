use ash::vk::{self, Handle};

use crate::gpu::native_frame::{
    compute::GuestRange,
    images::format_table,
    issue::seam::{BufRef, RangeMark, Recorder, Span, Surface, Use},
    metaclear::{
        self, MetadataReceipt, Pending, classify_store, current_metadata_backing,
        record_color_materialization,
    },
    resource::*,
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
    record_color_materialization(rec, region, value).expect("full native layer clear");
    classify_store(
        region,
        &Store {
            region,
            overwrite: Coverage::Whole,
            content: Content::Clear(value),
            origin: None,
        },
        &[],
    )
    .expect("clear recorded in producer format")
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
        record_color_materialization(&mut rec, view, value),
        Err(metaclear::name::CLEAR_WORD_UNPROVEN)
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
