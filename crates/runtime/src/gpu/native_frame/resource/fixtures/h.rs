use crate::gpu::native_frame::{
    compute::GuestRange,
    detile::{NativeLayout, SurfaceDesc},
    images::{
        NativeImages, NoDiag,
        sparse::{FormatSparse, Part, Residency, bindcheck, dense, host, make, units},
    },
    issue::seam::{RangeMark, Span, Surface, fakes::OneRun, hole},
    resource::{AliasInvalidation, Backing, Content, ImageId, Producer, Region, Resource, ResourceVersion, Storage, VersionId},
};
use crate::mem::{BackingRun, DirectBacking};
use ash::vk;
use ash::vk::Handle as _;

const BASE: u64 = 0x10_0000;
const PAGE: u64 = 0x1_0000;

fn bytes(base: u64, len: u64) -> GuestRange {
    GuestRange { base, len }
}

fn direct(guest: u64, physical: u64, len: u64, lifetime: u64, map: u64) -> Backing {
    Backing {
        allocation: lifetime,
        storage: Storage::Direct(BackingRun {
            guest,
            backing: DirectBacking { physical, len, lifetime, exposure: 1 },
            writer_protected: true,
        }),
        mark: RangeMark { touched: 0, image: 0, cp: 0, map, copies: 0 },
        watch: 0,
    }
}

fn image(base: u64, layer: u32, range: GuestRange) -> Region {
    Region {
        resource: Resource::Image {
            id: ImageId { logical: base, incarnation: 1 },
            surface: Surface {
                base,
                image: vk::Image::null(),
                view: vk::ImageView::null(),
                format: vk::Format::R16G16B16A16_SFLOAT,
                extent: vk::Extent3D { width: 256, height: 64, depth: 1 },
                aspect: vk::ImageAspectFlags::COLOR,
                image_aspect: vk::ImageAspectFlags::COLOR,
            },
            span: Span { base, lo: 0, hi: 0, first: layer, count: 1 },
        },
        bytes: range,
        rect: None,
        z: None,
        samples: None,
    }
}

fn written(id: u64, region: Region, backing: Backing) -> ResourceVersion {
    ResourceVersion {
        id: VersionId(id),
        region,
        backing,
        producer: Producer::Host { event: id },
        content: Content::Plain,
        origin: None,
    }
}

fn shaped(range: GuestRange, base: u64, layer: u32, incarnation: u64, format: vk::Format, size: (u32, u32)) -> Region {
    let mut region = image(base, layer, range);
    let Resource::Image { mut id, mut surface, span } = region.resource else { unreachable!() };
    id.incarnation = incarnation;
    surface.image = vk::Image::from_raw(incarnation);
    surface.format = format;
    surface.extent.width = size.0;
    surface.extent.height = size.1;
    if format == vk::Format::D32_SFLOAT {
        surface.aspect = vk::ImageAspectFlags::DEPTH;
        surface.image_aspect = surface.aspect;
    }
    region.resource = Resource::Image { id, surface, span };
    region
}

fn physical_versions(versions: &[ResourceVersion]) -> impl for<'visit> Fn(
    Backing, &'visit mut (dyn FnMut(&ResourceVersion) -> Result<(), &'static str> + 'visit),
) -> Result<(), &'static str> + '_ {
    move |incoming, visit| {
        for version in versions {
            if version.backing.overlaps(incoming)? { visit(version)?; }
        }
        Ok(())
    }
}

fn snapshot(_: &dyn crate::gpu::native_frame::issue::seam::Arena, region: Region) -> Result<Vec<Backing>, &'static str> {
    Ok(vec![direct(region.bytes.base, region.bytes.base, region.bytes.len, 1, 8)])
}

#[test]
fn wave4_h_shadow_alias_lifetime() {
    let base = 0x10c97b0000;
    let stride = 0x400000;
    let depth = (0..4).map(|layer| {
        shaped(bytes(base + u64::from(layer) * stride, stride), base, layer, 1, vk::Format::D32_SFLOAT, (1024, 1024))
    }).collect::<Vec<_>>();
    let native = |id, mut version: ResourceVersion| {
        version.id = VersionId(id);
        version.content = Content::Native;
        version
    };
    let versions = depth.iter().enumerate().map(|(i, &region)| {
        native(i as u64 + 1, written(0, region, direct(region.bytes.base, region.bytes.base, stride, 1, 7)))
    }).collect::<Vec<_>>();
    let arena = OneRun { base, bytes: Vec::new(), save_holes: Vec::new() };
    let index = physical_versions(&versions);
    let aliases = NativeImages::<NoDiag>::alias_plan(&snapshot, &index);
    let mut receipts = Vec::new();
    aliases.depth_alias_sources(&arena, &depth, &mut receipts).unwrap();
    assert_eq!(receipts, [VersionId(1), VersionId(2), VersionId(3), VersionId(4)]);

    let color = [0, 0x780000, 0xf00000].map(|offset| {
        let start = base + offset;
        let len = if offset == 0xf00000 { 0x3c0000 } else { 0x780000 };
        shaped(bytes(start, len), start, 0, 2 + offset, vk::Format::R16G16B16A16_SFLOAT, (1280, 720))
    });
    let mut cuts = Vec::new();
    aliases.lifetime_cuts(&arena, &color, &mut cuts).unwrap();
    for (i, cell) in depth.iter().enumerate() {
        let affected: u64 = cuts.iter().filter(|cut| cut.previous == VersionId(i as u64 + 1))
            .map(|cut| cut.affected.bytes.len).sum();
        assert_eq!(affected, cell.bytes.len);
    }

    // Reaching a shadow sample needs real depth even with fresh color backing.
    // Conditional access and the actual mask/buffer results are I/Q/S checks.
    let current = color.map(|region| written(9, region, direct(region.bytes.base, region.bytes.base, region.bytes.len, 1, 8)));
    let index = physical_versions(&current);
    let aliases = NativeImages::<NoDiag>::alias_plan(&snapshot, &index);
    assert_eq!(aliases.depth_alias_sources(&arena, &depth, &mut receipts), Err(hole::IMAGE_CONTENTS_UNPROVEN));
    assert_eq!(receipts.len(), 4, "a refused lookup leaves its caller's prior plan intact");
}

#[test]
fn wave4_h_partial_color_coverage() {
    let cases = [
        (0x10ca8f0000, 0x40000, 72, 0x10cb4f0000, vk::Format::R16G16B16A16_SFLOAT, (214, 120), 48, 71),
        (0x10cbb00000, 0xf00000, 4, 0x10cc3f0000, vk::Format::R32_UINT, (2560, 1440), 0, 1),
    ];
    for (base, stride, layers, target, format, size, first, last) in cases {
        let versions = (0..layers).map(|layer| {
            let start = base + u64::from(layer) * stride;
            let region = shaped(bytes(start, stride), base, layer, 1, format, size);
            written(u64::from(layer), region, direct(start, start, stride, 1, 7))
        }).collect::<Vec<_>>();
        let arena = OneRun { base, bytes: Vec::new(), save_holes: Vec::new() };
        let index = physical_versions(&versions);
        let aliases = NativeImages::<NoDiag>::alias_plan(&snapshot, &index);
        let new = shaped(bytes(target, 0x780000), target, 0, 2, vk::Format::R16G16B16A16_SFLOAT, (1280, 720));
        let mut cuts = Vec::new();
        let partial = Region { rect: Some((0, 0, 1280, 719)), ..new };
        assert_eq!(aliases.lifetime_cuts(&arena, &[new, partial], &mut cuts), Err("resource_alias_unproven"));
        assert!(cuts.is_empty());
        aliases.lifetime_cuts(&arena, &[new], &mut cuts).unwrap();
        assert_eq!(cuts.iter().map(|cut| cut.previous.0).collect::<Vec<_>>(), (first..=last).collect::<Vec<_>>());
        let old_end = (base + u64::from(layers) * stride).min(target + 0x780000);
        assert_eq!(cuts.iter().map(|cut| cut.affected.bytes.len).sum::<u64>(), old_end - target);
        assert_eq!(cuts[0].affected.bytes.base, target);
        assert_eq!(cuts.last().unwrap().affected.bytes.base + cuts.last().unwrap().affected.bytes.len, old_end);
    }
}

#[test]
fn wave4_h_saved_gameplay_depth() {
    let base = 0x10ab900000;
    let stride = 0x400000;
    let cells = (0..80).map(|layer| {
        shaped(bytes(base + u64::from(layer) * stride, stride), base, layer, 2, vk::Format::D32_SFLOAT, (1024, 1024))
    }).collect::<Vec<_>>();
    let arena = OneRun { base, bytes: Vec::new(), save_holes: Vec::new() };
    let version = |id, region: Region| written(id, region, direct(region.bytes.base, region.bytes.base, stride, 1, 8));
    let earlier_upload = cells.iter().enumerate().map(|(i, cell)| {
        version(i as u64, shaped(cell.bytes, base, i as u32, 1, vk::Format::R32_SFLOAT, (1024, 1024)))
    });
    let ordered_depth = cells.iter().enumerate().map(|(i, &cell)| version(80 + i as u64, cell));
    let versions = earlier_upload.chain(ordered_depth).collect::<Vec<_>>();
    let mut receipts = Vec::new();
    let complete = physical_versions(&versions);
    let planner = NativeImages::<NoDiag>::alias_plan(&snapshot, &complete);
    planner.depth_alias_sources(&arena, &cells, &mut receipts).unwrap();
    assert_eq!(receipts, (80..160).map(VersionId).collect::<Vec<_>>());
    for end in [80, 159] {
        let incomplete = physical_versions(&versions[..end]);
        let planner = NativeImages::<NoDiag>::alias_plan(&snapshot, &incomplete);
        assert_eq!(planner.depth_alias_sources(&arena, &cells, &mut receipts), Err(hole::IMAGE_CONTENTS_UNPROVEN));
        assert_eq!(receipts.len(), 80);
    }
}

#[test]
fn wave4_h_late_dense_migration() {
    use dense::MigrationSource::{Import, NonResident, Retain};
    let layout = NativeLayout::for_game(&SurfaceDesc {
        sw_mode: 27, format: 71, width: 256, height: 64, levels: 1, slices: 1, linear_pitch: None,
    }).unwrap();
    let fs = FormatSparse {
        granularity: [layout.block_w, layout.block_h, 1], flags: vk::SparseImageFormatFlags::empty(),
        first_tail_lod: 1, tail_size: 0, tail_offset: 0, tail_stride: 0,
    };
    let gap = bytes(BASE + PAGE / 2, PAGE / 4);
    assert_eq!(units::units_of(&layout, BASE, 1, 1, &[(gap.base, gap.base + gap.len)], &fs), Err("prt_bind_granularity"));
    let units = units::units_of(&layout, BASE, 1, 1, &[], &fs).unwrap();
    let record = make::SparseRecord {
        image: vk::Image::from_raw(1), fs, levels: 1, layers: 1, block_bytes: PAGE, memory_type_bits: 1,
        compressed: false, block_mode: true, geom: bindcheck::levels_of_image([256, 64, 1], 1, false),
        mask: units::LevelMask::of(&units, 1, 1, &fs), units, extra: Default::default(), stencil: None, view: None,
    };
    let planes = host::ImagePlanes {
        primary: host::ImageUnits { layout, base: BASE, layers: 1, levels: 1, fs }, stencil: None, meta: None,
    };
    let old = direct(BASE, 2 * PAGE, 2 * PAGE, 1, 7);
    let before = [old];
    let current = [
        direct(BASE, 2 * PAGE, PAGE / 2, 1, 8),
        direct(gap.base + gap.len, 9 * PAGE, PAGE / 4, 2, 8),
        direct(BASE + PAGE, 3 * PAGE, PAGE, 1, 8),
    ];
    let map = dense::MigrationMap { generation: 8, before: &before, after: &current, unmapped: &[gap] };
    let plan = map.plan("prt_bind_granularity", &record, &planes).unwrap();
    assert_eq!(plan.len(), 2);
    assert_eq!(plan[0].part, record.units[0].0);
    assert_eq!(plan[0].clips, [
        dense::MigrationClip { bytes: bytes(BASE, PAGE / 2), source: Retain { old: old.clip(bytes(BASE, PAGE / 2)).unwrap(), current: current[0] } },
        dense::MigrationClip { bytes: gap, source: NonResident },
        dense::MigrationClip { bytes: bytes(gap.base + gap.len, PAGE / 4), source: Import(current[1]) },
    ]);
    assert!(matches!(plan[1].clips.as_slice(), [dense::MigrationClip { source: Retain { .. }, .. }]));
    assert!(plan[0].retained_copies(&record, vk::ImageAspectFlags::COLOR).unwrap().is_empty());
    let kept = plan[1].retained_copies(&record, vk::ImageAspectFlags::COLOR).unwrap();
    assert_eq!(kept.len(), 1);
    assert_eq!(kept[0].extent.width, fs.granularity[0]);
    assert_eq!(kept[0].src_offset.x, fs.granularity[0] as i32);
    assert_eq!(kept[0].dst_offset, kept[0].src_offset);
    let unproven = dense::MigrationMap { unmapped: &[], ..map };
    assert_eq!(unproven.plan("prt_bind_granularity", &record, &planes).unwrap_err(), hole::ARENA_GAP);
    assert_eq!(unproven.plan("prt_page_pool_full", &record, &planes).unwrap_err(), "prt_page_pool_full");
}

#[test]
fn sparse_mapping() {
    let layout = NativeLayout::for_game(&SurfaceDesc {
        sw_mode: 27, format: 71, width: 256, height: 64, levels: 1, slices: 1, linear_pitch: None,
    }).unwrap();
    let fs = FormatSparse {
        granularity: [layout.block_w, layout.block_h, 1], flags: vk::SparseImageFormatFlags::empty(),
        first_tail_lod: 1, tail_size: 0, tail_offset: 0, tail_stride: 0,
    };
    let unmapped = [(BASE + PAGE, BASE + 2 * PAGE)];
    let tiled = units::units_of(&layout, BASE, 1, 1, &unmapped, &fs).unwrap();
    assert_eq!(tiled.len(), 2);
    assert_eq!([tiled[0].1, tiled[1].1], [Residency::Resident, Residency::NonResident]);
    let incompatible = FormatSparse { granularity: [layout.block_w * 2, layout.block_h, 1], ..fs };
    let why = units::units_of(&layout, BASE, 1, 1, &unmapped, &incompatible).unwrap_err();
    assert_eq!(dense::route_of(Some(why)), dense::Route::Dense("prt_bind_granularity"));
    assert_eq!(units::units_of(&layout, BASE, 1, 1, &[(BASE + PAGE, BASE + PAGE + 4096)], &fs),
        Err("prt_bind_granularity"));

    let shared = FormatSparse {
        flags: vk::SparseImageFormatFlags::SINGLE_MIPTAIL,
        first_tail_lod: 0, tail_size: PAGE, ..fs
    };
    let shared_units = units::units_of(&layout, BASE, 2, 1, &[], &shared).unwrap();
    assert!(matches!(shared_units.as_slice(), [(Part::Tail(_), Residency::Resident)]));
    let second = BASE + layout.slice_size;
    assert_eq!(units::units_of(&layout, BASE, 2, 1, &[(second, second + layout.slice_size)], &shared),
        Err("prt_sparse_single_miptail"));

    let first = bytes(BASE, PAGE);
    let kept = direct(BASE, PAGE * 12, PAGE, 1, 5);
    let arena = OneRun { base: BASE, bytes: Vec::new(), save_holes: Vec::new() };
    let snapshot = |_: &dyn crate::gpu::native_frame::issue::seam::Arena, _: Region| Ok(vec![kept]);
    let none = |_: Backing, _: &mut dyn FnMut(&ResourceVersion) -> Result<(), &'static str>| Ok(());
    let aliases = NativeImages::<NoDiag>::alias_plan(&snapshot, &none);
    let mut seen = Vec::new();
    aliases.resident(&arena, image(BASE, 0, first), &mut |region, current| {
        seen.push((region.bytes, current));
        Ok(())
    }).unwrap();
    assert_eq!(seen, [(first, kept)]);
    let whole = image(BASE, 0, bytes(BASE, 2 * PAGE));
    assert_eq!(aliases.resident(&arena, whole, &mut |_, _| panic!("partial proof escaped")), Err(hole::ARENA_GAP));
}

#[test]
fn wave3_partial_array() {
    let before = direct(BASE, PAGE * 2, PAGE * 72, 1, 7);
    let ranges = std::array::from_fn::<_, 72, _>(|n| bytes(BASE + n as u64 * PAGE, PAGE));
    let versions = ranges.map(|range| {
        let layer = ((range.base - BASE) / PAGE) as u32;
        written(u64::from(layer + 1), image(BASE, layer, range), before.clip(range).unwrap())
    });
    let backing = |_: &dyn crate::gpu::native_frame::issue::seam::Arena, _: Region| Ok(Vec::new());
    let index = |incoming: Backing, visit: &mut dyn FnMut(&ResourceVersion) -> Result<(), &'static str>| {
        for version in &versions {
            if version.backing.overlaps(incoming)? { visit(version)?; }
        }
        Ok(())
    };
    let aliases = NativeImages::<NoDiag>::alias_plan(&backing, &index);
    let mut cuts = Vec::new();
    let changed = bytes(BASE + PAGE / 2, 3 * PAGE);
    let same = direct(ranges[1].base, PAGE * 3, PAGE, 1, 8);
    let replaced = direct(ranges[2].base, PAGE * 4, PAGE, 9, 8);
    let right = before.clip(ranges[3]).unwrap();
    aliases.remap(changed, &[before], &[same, replaced, right], &mut cuts).unwrap();
    assert_eq!(cuts.len(), 2);
    assert_eq!(cuts[0].previous, VersionId(1));
    assert_eq!(cuts[0].affected.bytes, bytes(BASE + PAGE / 2, PAGE / 2));
    assert!(cuts[0].new.is_none());
    assert_eq!(cuts[1].previous, VersionId(3));
    assert_eq!(cuts[1].new, Some(replaced));

    cuts.clear();
    // A different virtual address reaches just half of the first layer's
    // physical backing. The other half and all other layers keep their receipts.
    let virtual_alias = bytes(BASE * 2, PAGE / 2);
    let alias_backing = direct(virtual_alias.base, PAGE * 2, PAGE / 2, 1, 8);
    aliases.cuts(image(virtual_alias.base, 0, virtual_alias), &[alias_backing], &mut cuts).unwrap();
    assert_eq!(cuts.len(), 1);
    assert_eq!(cuts[0].previous, VersionId(1));
    assert_eq!(cuts[0].affected.bytes, bytes(BASE, PAGE / 2));
    let unbacked = image(virtual_alias.base, 0, bytes(virtual_alias.base, PAGE));
    assert_eq!(aliases.cuts(unbacked, &[alias_backing], &mut cuts), Err("resource_alias_unproven"));
    assert_eq!(cuts.len(), 1, "a refused cut must leave the previous plan intact");
    // A native write in the same image narrows the cut in texels as well.
    let mut target = versions[71].region;
    target.rect = Some((64, 8, 192, 48));
    if let Resource::Image { id, surface, mut span } = target.resource {
        span.first = 70;
        span.count = 2;
        target.resource = Resource::Image { id, surface, span };
    }
    aliases.cuts(target, &[versions[71].backing], &mut cuts).unwrap();
    assert_eq!(cuts.last().unwrap().affected.bytes, ranges[71]);
    assert_eq!(cuts.last().unwrap().affected.rect, target.rect);
    let unrelated = direct(virtual_alias.base, PAGE * 80, PAGE / 2, 5, 8);
    aliases.cuts(image(virtual_alias.base, 0, virtual_alias), &[unrelated], &mut cuts).unwrap();
    assert_eq!(cuts.len(), 2);
}
