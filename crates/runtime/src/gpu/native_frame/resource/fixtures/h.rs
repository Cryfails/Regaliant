use crate::gpu::native_frame::{
    compute::GuestRange,
    detile::{NativeLayout, SurfaceDesc},
    images::{
        NativeImages, NoDiag,
        sparse::{FormatSparse, Part, Residency, dense, units},
    },
    issue::seam::{RangeMark, Span, Surface, fakes::OneRun, hole},
    resource::{AliasInvalidation, Backing, Content, ImageId, Producer, Region, Resource, ResourceVersion, Storage, VersionId},
};
use crate::mem::{BackingRun, DirectBacking};
use ash::vk;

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
