use super::*;
use crate::gpu::native_frame::images::sparse::offer::{SparseFamily, SparseReport, offer_of};
use rdna::seal::{Input, Occurrence, On, Provenance, Run, WitnessBatch};
use crate::seal_audit::{Direction, DomainProof};

pub(crate) fn attempt_batch() -> WitnessBatch {
    let mut batch = WitnessBatch::default();
    let mut ordinal = 0;
    let mut input = |row, class, domain: &'static str| {
        ordinal += 1;
        let provenance = if [SPARSE_VERDICT_ROW, DEPTH_LAYOUT_ROW, SPARSE_HOST_ROW, SPARSE_CARRY_ROW, SPARSE_BIND_ROW, SPARSE_DEPTH_FEED_ROW].contains(&row) {
            Provenance::Premise {
                missing: if row == DEPTH_LAYOUT_ROW { "registered DB/stencil plane proof" } else { "sparse binder attachment and device report" },
                preserved: domain,
            }
        } else {
            Provenance::Varied { domain, representative: class, preserved: "correlated native creation inputs" }
        };
        Input {
            row, class, scenario: "sparse_domain", run: Run::Fixture, provenance,
            occurrence: Occurrence { command: ordinal, version: 0, generation: 0 },
            device_offer: 0, specialization: "native sparse image creation",
        }
    };
    use std::cell::Cell;
    for (slice, has_spans, aperture, class, expected, queries) in [
        (None, false, true, "missing_layout", Case::PlainNamed(name::PRT_LAYOUT_UNAVAILABLE), 1),
        (None, false, false, "missing_layout", Case::Plain, 1),
        (Some(0), false, false, "empty_layout", Case::Plain, 0),
        (Some(0), false, true, "empty_layout", Case::Plain, 0),
        (Some(1), true, false, "nonempty_layout", Case::Prt, 0),
        (Some(u64::MAX), true, true, "nonempty_layout", Case::Prt, 0),
        (Some(1), false, true, "nonempty_layout", Case::Prt, 1),
        (Some(u64::MAX), false, false, "nonempty_layout", Case::Plain, 1),
    ] {
        let got_calls = Cell::new(0);
        let region = || { got_calls.set(got_calls.get() + 1); aperture };
        let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(PRT_CASE_ROW, class,
            "unknown, zero and positive slice sizes; mapped and aperture booleans with short circuit"));
        assert_eq!(take_prt_case(&mut evaluation, slice, has_spans, &region), expected);
        assert_eq!(got_calls.get(), queries);
        assert_eq!(prt_case(slice, has_spans, &|| aperture), expected);
    }

    let report = SparseReport {
        binding: true, image2d: true, strict: true,
        families: vec![SparseFamily { flags: vk::QueueFlags::SPARSE_BINDING, count: 1 }],
        ..Default::default()
    };
    let ask = Ask {
        format: vk::Format::R8G8B8A8_UNORM, usage: vk::ImageUsageFlags::SAMPLED,
        flags: make::sparse_flags(vk::ImageCreateFlags::empty()), volume: false,
        samples: vk::SampleCountFlags::TYPE_1, width: 256, height: 128, depth: 1, layers: 1, levels: 1,
    };
    use make::Verdict;
    for (attached, offered, unitless, expected) in [
        (false, true, false, Verdict::Dense(name::PRT_SPARSE_UNSUPPORTED)),
        (true, false, false, Verdict::Dense(name::PRT_SPARSE_UNSUPPORTED)),
        (true, true, true, Verdict::Dense(name::PRT_BIND_GRANULARITY)),
        (true, true, false, Verdict::Sparse),
    ] {
        let mut adjusted = report.clone();
        adjusted.image2d = offered;
        let device = offer_of(&adjusted);
        let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(SPARSE_VERDICT_ROW, "native_offer",
            "reported features, format offer, and the original first-refusal order"));
        let mut probe = make::fakes::FakeProbe::yes();
        assert_eq!(make::take_verdict(&mut evaluation, attached, unitless, &device, &ask, &mut probe), expected);
        assert_eq!(make::verdict(true, attached, unitless, &device, &ask, &mut probe), expected);
    }

    let span = |base, end| GuestRange { base, len: end - base };
    let primary = span(1, 3);
    for (stencil, accepted) in [(None, true), (Some(span(0, 1)), true), (Some(span(3, 4)), true),
        (Some(span(0, 2)), false), (Some(span(2, 4)), false), (Some(span(1, 3)), false),
        (Some(span(1, 2)), false), (Some(span(0, 4)), false)]
    {
        let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(STENCIL_OVERLAP_ROW, "plane_overlap",
            "positive-width guest byte ranges and optional stencil backing"));
        assert_eq!(take_stencil_disjoint(&mut evaluation, primary, stencil), accepted);
    }

    let local = vk::MemoryPropertyFlags::DEVICE_LOCAL;
    let host = vk::MemoryPropertyFlags::HOST_VISIBLE;
    for bit in 0..32 {
        let mut memory = [host; 32];
        memory[bit] |= local;
        for (allowed, expected) in [(0, None), (1 << bit, Some(bit as u32)), (!(1 << bit), None),
            (u32::MAX, Some(bit as u32))]
        {
            let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(MEMORY_TYPE_ROW, "memory_type_mask",
                "all reported type indices, permission bits and DEVICE_LOCAL flags"));
            assert_eq!(pool::take_memory_type(&mut evaluation, allowed, &memory), expected);
            assert_eq!(pool::pick_memory_type(allowed, &memory), expected);
        }
    }
    let ds = vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL;
    let span_input = "all 32 encoded gfx103 DB_STENCIL_INFO.SW_MODE values and supported sample counts";
    for samples in [1, 2, 4, 8, 16] {
        for mode in 0..32 {
            let identity = input(STENCIL_LAYOUT_ROW, "stencil_swizzle", span_input);
            let mut evaluation = Evaluation::<On>::begin(&mut batch, || identity);
            let candidate = Some((0x20_0000, mode));
            let known = matches!(take_stencil_plane(&mut evaluation, candidate, 256, 256, 1, 4, samples, ds), StencilPlane::Known(..));
            assert_eq!(known, stencil_layout(mode, 256, 256, 4, samples).is_some());
            assert_eq!(known, matches!(stencil_plane_of(candidate, 256, 256, 1, 4, samples, ds), StencilPlane::Known(..)));
        }
    }
    for (plane, levels, aspect, expected_absent) in [
        (None, 1, ds, false),
        (Some((0x20_0000, 24)), 2, ds, false),
        (Some((0x20_0000, 24)), 1, vk::ImageAspectFlags::DEPTH, true),
        (Some((0x20_0000, 24)), 1, vk::ImageAspectFlags::STENCIL, true),
        (None, 1, vk::ImageAspectFlags::COLOR, true),
    ] {
        let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(STENCIL_LAYOUT_ROW, "stencil_swizzle", span_input));
        let result = take_stencil_plane(&mut evaluation, plane, 256, 256, levels, 4, 1, aspect);
        assert!(!matches!(result, StencilPlane::Known(..)));
        assert_eq!(matches!(result, StencilPlane::Absent), expected_absent);
    }

    use crate::gpu::native_frame::images::{DepthLayout, depth_layout::PlaneLayout};
    let desc = SurfaceDesc { sw_mode: 24, format: 56, width: 256, height: 128, levels: 1, slices: 2, linear_pitch: None };
    let layout = NativeLayout::for_game(&desc).unwrap();
    let base = 0x20_0000;
    let depth = PlaneLayout::from_native(base, desc, &layout, 1);
    let proof = DepthLayout { depth: Some(depth), stencil: None, conv: crate::gpu::native_frame::images::depth_formats::DepthConv::Exact };
    for (supplied, layers, stencil, expected) in [
        (None, 2, StencilPlane::Absent, Err(DsPlane::Depth.layout_error())),
        (Some(proof), 3, StencilPlane::Absent, Err(DsPlane::Depth.layout_error())),
        (Some(proof), 2, StencilPlane::Unknown, Err(DsPlane::Stencil.layout_error())),
        (Some(proof), 2, StencilPlane::Absent, Ok(())),
    ] {
        let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(DEPTH_LAYOUT_ROW, "registered_planes",
            "unavailable proof, mismatching native primary geometry, missing required stencil, matching primary"));
        assert_eq!(take_depth_registration(&mut evaluation, supplied, DsPlane::Depth, &layout, base, 1, layers, &stencil), expected);
    }
    let mut hosted = host_fixture();
    let mut probe = make::fakes::FakeProbe::yes();
    assert_eq!(make::verdict(true, hosted.attached(), false, &offer_of(&report), &ask, &mut probe), Verdict::Sparse);
    let active_host = hosted.host.clone().unwrap();
    {
        let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(SPARSE_HOST_ROW, "attached_state",
            "the store state used by the immediately preceding native sparse verdict"));
        let taken = take_sparse_host(&mut evaluation, &hosted).unwrap();
        assert!(std::sync::Arc::ptr_eq(&active_host, &taken));
    }
    hosted.host = None;
    assert_eq!(make::verdict(true, hosted.attached(), false, &offer_of(&report), &ask, &mut probe),
        Verdict::Dense(name::PRT_SPARSE_UNSUPPORTED));
    assert!(take_sparse_host(&mut Evaluation::<Off>::off(), &hosted).is_none());

    let part = |layer| Part::Unit(super::super::Unit { layer, level: 0, block: None, slab: 0 });
    let old = [(part(0), Residency::NonResident), (part(1), Residency::Resident)];
    let initial = [(part(0), Residency::Resident), (part(1), Residency::NonResident), (part(2), Residency::Resident)];
    let mut new = initial;
    {
        let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(SPARSE_CARRY_ROW, "prior_units",
            "identity lookup for each newly formed unit in the prior sparse image"));
        make::carry_units_with(&mut evaluation, &mut new, &old);
    }
    assert_eq!(new, [old[0], old[1], initial[2]]);
    let mut control = initial;
    make::carry_units(&mut control, &old);
    assert_eq!(new, control);

    use super::super::offer::{AspectSparse, FormatEntry, PlaneSparse};
    let flags = vk::SparseImageFormatFlags::empty();
    let color = vk::ImageAspectFlags::COLOR;
    let d = vk::ImageAspectFlags::DEPTH;
    let st = vk::ImageAspectFlags::STENCIL;
    let meta = vk::ImageAspectFlags::METADATA;
    let format = |aspect, side| FormatEntry { aspect, granularity: [side, side, 1], flags };
    let requirement = |f: FormatEntry| vk::SparseImageMemoryRequirements::default()
        .format_properties(vk::SparseImageFormatProperties::default().aspect_mask(f.aspect)
            .image_granularity(vk::Extent3D { width: f.granularity[0], height: f.granularity[1], depth: f.granularity[2] })
            .flags(f.flags))
        .image_mip_tail_first_lod(1);
    let cf = format(color, 128);
    let df = format(d, 128);
    let sf = format(st, 256);
    let dsf = format(d | st, 128);
    let mf = format(meta, 128);
    // These inputs preserve the relationship between the advertised
    // aspect/block list, the actual requirements and the image's own aspects.
    let mut require = |aspect, props: &[FormatEntry], reqs: &[FormatEntry], expected| {
        let reqs: Vec<_> = reqs.iter().copied().map(requirement).collect();
        let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(SPARSE_REQUIREMENTS_ROW, "aspect_requirements",
            "covered, absent, repeated, mismatched and independently split device aspects and metadata"));
        let observed = make::take_image_requirements(&mut evaluation, &reqs, aspect, props);
        assert_eq!(observed.is_ok(), expected);
        assert_eq!(observed, make::pick_aspects(&reqs, aspect, props));
        observed
    };
    for f in [cf, df, sf, dsf] {
        let asp = require(f.aspect, &[f], &[f], true).unwrap();
        assert_eq!(asp.primary.aspect, f.aspect);
    }
    for reqs in [[df, sf], [sf, df]] {
        let asp = require(d | st, &[df, sf], &reqs, true).unwrap();
        assert_eq!(asp.stencil.unwrap().aspect, st);
    }
    assert!(require(color, &[cf], &[cf, mf], true).unwrap().meta.is_none());
    for (aspect, props, reqs) in [
        (color, vec![cf], vec![]),
        (color, vec![cf], vec![format(color, 256)]),
        (color, vec![cf], vec![format(color, 0)]),
        (color, vec![cf], vec![cf, mf, mf]),
        (color, vec![cf, format(meta | color, 128)], vec![format(meta | color, 128)]),
        (d | st, vec![df, dsf], vec![df, dsf]),
        (d | st, vec![df], vec![df]),
    ] {
        assert_eq!(require(aspect, &props, &reqs, false), Err(name::PRT_SPARSE_FORMAT_UNSUPPORTED));
    }

    let fs = |side| super::super::FormatSparse {
        granularity: [side, side, 1], flags, first_tail_lod: 1, tail_size: 0, tail_offset: 0, tail_stride: 0,
    };
    let primary = fs(128);
    let secondary = fs(256);
    let planes = |split: bool| AspectSparse {
        primary: PlaneSparse { fs: primary, aspect: if split { d } else { d | st } },
        stencil: split.then_some(PlaneSparse { fs: secondary, aspect: st }),
        meta: None,
    };
    let stencil_base = 0x60_0000;
    let d_layout = NativeLayout::for_game(&SurfaceDesc {
        sw_mode: 24, format: 22, width: 512, height: 512, levels: 1, slices: 2, linear_pitch: None,
    }).unwrap();
    let st_layout = stencil_layout(24, 512, 512, 2, 1).unwrap();
    for split in [false, true] {
        let asp = planes(split);
        let supplied = StencilPlane::Known(st_layout.clone(), stencil_base);
        for (stencil, valid) in [(&supplied, true), (&StencilPlane::Unknown, false)] {
            let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(SPARSE_STENCIL_ROW,
                if split { "split_aspects" } else { "shared_aspect" },
                "a separate Vulkan stencil entry or one shared depth/stencil entry, with or without guest bytes"));
            let observed = take_stencil_input(&mut evaluation, stencil, &asp);
            assert_eq!(observed.is_ok(), valid);
            if let Some(entry) = observed.unwrap_or(None) {
                assert_eq!(entry.base, stencil_base);
                assert_eq!(entry.split.is_some(), split);
            }
        }
    }
    assert!(stencil_input(&StencilPlane::Absent, &AspectSparse {
        primary: PlaneSparse { fs: primary, aspect: d }, stencil: None, meta: None,
    }).unwrap().is_none());

    let cuts_primary = [(base, base + 4096)];
    let cuts_stencil = [(stencil_base, stencil_base + 4096)];
    let depth_only = [(base, base + d_layout.slice_size)];
    let both = [depth_only[0], (stencil_base, stencil_base + st_layout.slice_size)];
    for (span, split, expected) in [
        (&[][..], None, true),
        (&cuts_primary, None, false),
        (&cuts_stencil, Some(false), false),
        (&cuts_stencil, Some(true), false),
        (&depth_only, Some(false), false),
        (&both, Some(false), true),
        (&both, Some(true), true),
    ] {
        let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(SPARSE_UNITS_ROW, "tracked_units",
            "optional stencil entry, partial/mapped/unmapped plane spans, and equality for shared residency"));
        let stencil = split.map(|split| units::StencilIn { layout: &st_layout, base: stencil_base, split: split.then_some(&secondary) });
        let observed = units::take_units_of_planes(&mut evaluation, &d_layout, base, 2, 1, span, &primary, stencil, None);
        assert_eq!(observed.is_ok(), expected);
        assert_eq!(observed, units::units_of_planes(&d_layout, base, 2, 1, span, &primary, stencil, None));
    }
    use super::super::bind::BindSink;
    use super::super::{MapEvent, feed::SparseLane};
    use ash::vk::Handle;

    struct BindProbe {
        allocate: bool,
        accept: bool,
        queued: Cell<usize>,
    }
    impl BindSink for BindProbe {
        fn queue_bind(&self, op: crate::gpu::native_frame::submit::binds::ImageBindOp) -> Result<u64, &'static str> {
            assert_eq!(op.blocks.len(), 1);
            assert!(op.blocks[0].memory.is_some());
            self.queued.set(self.queued.get() + 1);
            if self.accept { Ok(17) } else { Err("fixture_queue_stopped") }
        }
        fn submit_binds(&self) -> Result<(), &'static str> { Ok(()) }
        fn bind_done(&self) -> u64 { 0 }
        fn grow(&self, _: u32, _: u32, _: u64) -> bool { self.allocate }
    }

    let image = vk::Image::from_raw(5);
    let id = SparseId(7);
    let p0 = part(0);
    for (initially_resident, allocate, accept, expected) in [
        (false, false, false, Ok(0)),
        (true, false, false, Err(name::PRT_PAGE_POOL_FULL)),
        (true, true, false, Err("fixture_queue_stopped")),
        (true, true, true, Ok(17)),
    ] {
        let mut binder = super::super::host::HostBinder::new(BindProbe { allocate, accept, queued: Cell::new(0) });
        use super::super::host::StoreBinder;
        binder.register(id, image, ImageGeom {
            levels: vec![LevelGeom { texel_w: 128, texel_h: 128, width: 128, height: 128, depth: 1 }],
            mip_levels: 1, array_layers: 1, aspect: color.as_raw(), fs: primary, block_bytes: 65536,
            memory_type: 0, compressed: false, block_mode: false, extra: units::Aspects::default(),
            vk: crate::gpu::native_frame::images::sparse::bindcheck::VkFacts::for_levels(&[LevelGeom { texel_w: 128, texel_h: 128, width: 128, height: 128, depth: 1 }]),
        });
        let parts = if initially_resident { vec![(p0, Residency::Resident)] } else { Vec::new() };
        let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(SPARSE_BIND_ROW, "initial_parts",
            "actual HostBinder registration, unit geometry and page allocation/queue results"));
        assert_eq!(take_initial_sparse_bind(&mut evaluation, &mut binder, id, image, &parts), expected);
        if expected.is_err() {
            assert_eq!(binder.set_residency(image, &[]), Err(name::PRT_SPARSE_UNSUPPORTED));
        }
    }

    struct Generation(u64);
    impl MapLog for Generation {
        fn generation(&self) -> u64 { self.0 }
        fn changes_since(&self, _: u64) -> Option<(u64, Vec<MapEvent>)> { panic!("registration does not poll") }
    }
    for (aspect, origin, track) in [(color, false, false), (d, true, true), (st, true, true)] {
        let lane = SparseLane::new();
        lane.with(|feed, _| {
            let layout = if aspect == st { &st_layout } else { &d_layout };
            let geometry = ImageUnits { layout: layout.clone(), base, layers: 2, levels: 1, fs: primary };
            feed.register(id, image, base, base + 2 * layout.slice_size, Box::new(geometry), vec![(p0, Residency::Resident)], 1);
            let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(SPARSE_DEPTH_FEED_ROW, "registered_feed",
                "real sparse feed registration keyed to the followed image and an unchanged map generation"));
            register_sparse_depth(&mut evaluation, aspect, origin, feed, &Generation(1), base, id, 1, None);
        });
        assert!(!lane.depth_changes_pending(&Generation(1)));
        assert_eq!(lane.depth_changes_pending(&Generation(2)), track);
    }
    batch
}

#[test]
fn wifimg_fiximgc_attempt_domains() {
    use crate::seal_audit::{AuditMode, Proofs, catalogues, verify};
    let catalogue = catalogues::Catalogue::in_tree(catalogues::runtime_path(), "wifimg").unwrap();
    let keys = [PRT_CASE_ROW, SPARSE_VERDICT_ROW, STENCIL_OVERLAP_ROW, MEMORY_TYPE_ROW, STENCIL_LAYOUT_ROW, DEPTH_LAYOUT_ROW,
        SPARSE_HOST_ROW, SPARSE_REQUIREMENTS_ROW, SPARSE_STENCIL_ROW, SPARSE_UNITS_ROW, SPARSE_CARRY_ROW, SPARSE_BIND_ROW, SPARSE_DEPTH_FEED_ROW];
    let rows: Vec<_> = catalogue.catalogue_rows().unwrap().into_iter()
        .filter(|row| keys.contains(&row.key)).collect();
    let entries: Vec<_> = catalogue.entries().unwrap().into_iter()
        .filter(|entry| keys.contains(&entry.row)).collect();
    assert_eq!(rows.len(), keys.len());
    assert_eq!(entries.len(), 45);
    let batch = attempt_batch();
    let audit = verify(rows, &entries, [&batch], AuditMode::UNIT, &Proofs { domains: HOST_PROOFS, ..Proofs::default() }).unwrap();
    assert_eq!(audit.gap_rows(), 0, "{}", audit.report());
}

struct NoBindSink;

impl super::super::bind::BindSink for NoBindSink {
    fn queue_bind(&self, _: crate::gpu::native_frame::submit::binds::ImageBindOp) -> Result<u64, &'static str> {
        panic!("taking the attached host cannot queue binds")
    }

    fn submit_binds(&self) -> Result<(), &'static str> { panic!("no bind queued") }

    fn bind_done(&self) -> u64 { 0 }

    fn grow(&self, _: u32, _: u32, _: u64) -> bool { panic!("taking the host cannot allocate pages") }
}

fn host_fixture() -> make::State {
    use super::super::host::HostBinder;
    let mut state = make::State::default();
    state.host = Some(std::sync::Arc::new(parking_lot::Mutex::new(HostBinder::new(NoBindSink))));
    state
}

const HOST_PREMISE: &str = "The store's immediately preceding make::Verdict is Sparse.";
const HOST_CLASSES: &[(&str, &str)] = &[("sparse_domain", "attached_state")];

fn prove_attached_after_verdict(classes: &[(&str, &str)], premise: &str) -> bool {
    if classes != HOST_CLASSES || premise != HOST_PREMISE { return false; }
    let attached = host_fixture();
    let detached = make::State::default();
    attached.attached() && take_sparse_host(&mut Evaluation::<Off>::off(), &attached).is_some()
        && !detached.attached() && take_sparse_host(&mut Evaluation::<Off>::off(), &detached).is_none()
}

pub(crate) const HOST_PROOFS: &[DomainProof<'static>] = &[DomainProof {
    row: SPARSE_HOST_ROW, direction: Direction::PassesForAll, predicate: "image.sparse.host",
    branch: "image.sparse.host.attached", source: "make::State::attached and make::decide_verdict",
    premises: HOST_PREMISE, classes: HOST_CLASSES,
    exclusion: "Sparse requires State::attached(), which tests the same Option<SharedBinder> that sparse_try takes immediately after the verdict. The store is exclusively borrowed across the two operations. None stops at the earlier host-missing verdict.",
    test: "wifimg_fiximgc_attempt_domains", executable: prove_attached_after_verdict, earlier_stop: None, stop_inputs: &[],
}];

const CACHE_PREMISE: &str = "The same device and immutable Ask passed sparse support before image creation.";
const CACHE_CLASSES: &[(&str, &str)] = &[("sparse_domain", "format_offer")];

fn prove_cached_format(classes: &[(&str, &str)], premise: &str) -> bool {
    if classes != CACHE_CLASSES || premise != CACHE_PREMISE { return false; }
    use super::super::offer::{FormatKey, SparseMemo};
    let key = FormatKey::new(vk::Format::R8G8B8A8_UNORM, vk::ImageType::TYPE_2D, vk::SampleCountFlags::TYPE_1,
        vk::ImageUsageFlags::SAMPLED, vk::ImageCreateFlags::empty());
    let mut memo = SparseMemo::default();
    let warm = memo.get_or_query(&key, |_| Ok([vk::ImageAspectFlags::COLOR]));
    warm.is_ok() && memo.get_or_query(&key, |_| Err("second query must not run")) == warm
}

pub(crate) const CACHE_PROOFS: &[DomainProof<'static>] = &[DomainProof {
    row: SPARSE_PROPERTIES_ROW, direction: Direction::PassesForAll, predicate: "image.sparse.properties",
    branch: "image.sparse.properties.cached", source: "CtxProbe::support and SparseMemo::get_or_query",
    premises: CACHE_PREMISE, classes: CACHE_CLASSES,
    exclusion: "Support must successfully call CtxProbe::entries before returning Sparse. After creation the same immutable Ask is used with the same device kind and offer. SparseMemo stores the first response under the full key without replacement or eviction, so the second call must return that successful value.",
    test: "all_five_catalogues_use_one_audit", executable: prove_cached_format, earlier_stop: None, stop_inputs: &[],
}];

pub(crate) fn sparse_device_batch() -> WitnessBatch {
    use crate::gpu::vk::test_failure::{Call, with_failures};
    let _device = crate::mem::test_state::DEVICE.lock();
    crate::gpu::vk::init().expect("Vulkan for the sparse create and query boundaries");
    let c = ctx();
    let usage = vk::ImageUsageFlags::SAMPLED;
    let ask = Ask {
        format: vk::Format::R8G8B8A8_UNORM, usage,
        flags: make::sparse_flags(vk::ImageCreateFlags::empty()), volume: false,
        samples: vk::SampleCountFlags::TYPE_1, width: 256, height: 128, depth: 1, layers: 1, levels: 1,
    };
    let mut batch = WitnessBatch::default();
    let mut state = host_fixture();
    if make::verdict(true, state.attached(), false, &c.sparse, &ask, &mut state.probe()) != make::Verdict::Sparse {
        // Never exercise an unsupported Vulkan operation to satisfy the audit.
        return batch;
    }
    let input = |row, class, version| Input {
        row, class, scenario: "sparse_domain", run: Run::Fixture,
        provenance: Provenance::Premise { missing: "a guest command reached the enabled sparse image creation route",
            preserved: "native device offer and exact sparse image creation arguments" },
        occurrence: Occurrence { command: 1, version, generation: 1 },
        device_offer: 0, specialization: "native sparse Vulkan creation",
    };
    let info = vk::ImageCreateInfo::default().flags(ask.flags).image_type(vk::ImageType::TYPE_2D)
        .format(ask.format).extent(vk::Extent3D { width: ask.width, height: ask.height, depth: ask.depth })
        .array_layers(ask.layers).mip_levels(ask.levels).samples(ask.samples)
        .tiling(vk::ImageTiling::OPTIMAL).usage(ask.usage).initial_layout(vk::ImageLayout::UNDEFINED);
    {
        let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(SPARSE_CREATE_ROW, "vk_create", 0));
        assert_eq!(with_failures(&[Call::CreateImage], || take_sparse_creation(&mut evaluation, &c.device, &info, None)),
            Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY));
    }
    let (image, made_mutable) = {
        let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(SPARSE_CREATE_ROW, "vk_create", 1));
        take_sparse_creation(&mut evaluation, &c.device, &info, None).unwrap()
    };
    assert!(!made_mutable);
    {
        let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(SPARSE_PROPERTIES_ROW, "format_offer", 1));
        let props = take_sparse_properties(&mut evaluation, &mut state.probe(), &ask).unwrap();
        assert!(!props.is_empty());
        assert_eq!(props, state.probe().entries(&ask).unwrap());
    }
    unsafe { crate::gpu::native_frame::bindless::destroy_owned_image(&c.device, image) };
    batch
}
