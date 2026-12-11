use super::*;
use crate::gpu::native_frame::images::sparse::offer::{SparseFamily, SparseReport, offer_of};
use rdna::seal::{Input, Occurrence, On, Provenance, Run, WitnessBatch};

pub(crate) fn attempt_batch() -> WitnessBatch {
    let mut batch = WitnessBatch::default();
    let mut ordinal = 0;
    let mut input = |row, class, domain: &'static str| {
        ordinal += 1;
        let provenance = if row == SPARSE_VERDICT_ROW || row == DEPTH_LAYOUT_ROW {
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
    let proof = DepthLayout { depth, stencil: None };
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
    batch
}

#[test]
fn wifimg_fiximgc_attempt_domains() {
    use crate::seal_audit::{AuditMode, Proofs, catalogues, verify};
    let catalogue = catalogues::Catalogue::in_tree(catalogues::runtime_path(), "wifimg").unwrap();
    let keys = [PRT_CASE_ROW, SPARSE_VERDICT_ROW, STENCIL_OVERLAP_ROW, MEMORY_TYPE_ROW, STENCIL_LAYOUT_ROW, DEPTH_LAYOUT_ROW];
    let rows: Vec<_> = catalogue.catalogue_rows().unwrap().into_iter()
        .filter(|row| keys.contains(&row.key)).collect();
    let entries: Vec<_> = catalogue.entries().unwrap().into_iter()
        .filter(|entry| keys.contains(&entry.row)).collect();
    assert_eq!(rows.len(), keys.len());
    assert_eq!(entries.len(), 21);
    let batch = attempt_batch();
    let audit = verify(rows, &entries, [&batch], AuditMode::UNIT, &Proofs::default()).unwrap();
    assert_eq!(audit.gap_rows(), 0, "{}", audit.report());
}
