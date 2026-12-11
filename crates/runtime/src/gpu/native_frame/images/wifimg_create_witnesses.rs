use super::*;
use crate::gpu::native_frame::issue::allwhy::{Evidence, ImageWork};
use crate::gpu::native_frame::issue::seam::fakes::{HoleList, OneRun};
use super::super::wifimg_fixture::{DeviceBytes, recorder};
use crate::gpu::vk::test_failure::{Call, with_failures};
use std::cell::Cell;

const BASE: u64 = 0x10000;
const COLOR: vk::Format = vk::Format::R8G8B8A8_UNORM;

fn request(cube: bool, width: u32, layers: u32) -> Request {
    Request { format: COLOR, volume: false, cube, width, height: width, depth: 1, levels: 1, layers }
}

fn offers(witness: &mut wi::Witnesses) {
    let mut report = crate::gpu::offer::Report::nothing();
    report.limits.max_image_dimension_2d = 2048;
    report.limits.max_image_dimension_cube = 1024;
    report.limits.max_image_array_layers = 24;
    let device = crate::gpu::offer::Offer::from_report(report);
    let full = vk::FormatFeatureFlags::SAMPLED_IMAGE | vk::FormatFeatureFlags::TRANSFER_SRC | vk::FormatFeatureFlags::TRANSFER_DST;
    for features in [full, full & !vk::FormatFeatureFlags::SAMPLED_IMAGE] {
        let images = NativeImages::<WithImageWhatIf<NoDiag>>::with_diagnostics();
        let formats = Cell::new(0);
        let queried = Cell::new(0);
        let query = |request: ImageOfferQuery| {
            queried.set(queried.get() + 1);
            assert_eq!(request.kind, vk::ImageType::TYPE_2D);
            assert_eq!(request.format, COLOR);
            let max = if request.flags.contains(vk::ImageCreateFlags::CUBE_COMPATIBLE) { 512 } else { 2048 };
            Ok(vk::ImageFormatProperties {
                max_extent: vk::Extent3D { width: max, height: max, depth: 1 }, max_array_layers: 24,
                max_mip_levels: max.ilog2() + 1, sample_counts: if request.flags.contains(vk::ImageCreateFlags::CUBE_COMPATIBLE) {
                    vk::SampleCountFlags::TYPE_1
                } else {
                    vk::SampleCountFlags::TYPE_1 | vk::SampleCountFlags::TYPE_4
                },
                max_resource_size: 1 << 31,
            })
        };
        let run = |req: Request, samples| {
            let mut evidence = Evidence::default();
            images.observe_create_request_with(&req, samples, false, None, ImageWork::Target(None), &mut evidence, Some(&device), || false, || {
                formats.set(formats.get() + 1);
                Some(features)
            }, query);
            evidence
        };
        assert_eq!(run(request(false, 16, 1), 1).contains(name::IMAGE_FORMAT_USAGE), features != full);
        assert!(!run(request(true, 512, 6), 1).contains(name::IMAGE_CUBE_UNSUPPORTED));
        assert!(run(request(true, 513, 6), 1).contains(name::IMAGE_CUBE_UNSUPPORTED));
        assert!(!run(request(false, 513, 6), 1).contains(name::IMAGE_OVER_LIMIT));
        assert!(run(request(false, 2049, 1), 1).contains(name::IMAGE_OVER_LIMIT));
        for samples in [2, 4, 8, 16, 32, 64] {
            let before = queried.get();
            let out = run(request(false, 8, 1), samples);
            assert_eq!(out.has_failure(), features != full || samples != 4);
            let total = queried.get();
            run(request(false, 8, 1), samples);
            assert_eq!(queried.get(), total, "cache hit repeats the same device offer for {samples} samples");
            assert!(total - before <= 1);
        }
        assert_eq!(formats.get(), 1, "only one format lookup per replay store");
        assert!(queried.get() >= 2);
        witness.producer(&images.contents.ledger.diagnostics);
    }

    // Vulkan refusal and operational error are distinct. The refusal is cached,
    // while an operational error leaves an absent report and permits a later retry.
    let images = NativeImages::<WithImageWhatIf<NoDiag>>::with_diagnostics();
    let calls = Cell::new(0);
    for want_calls in [1, 2, 2] {
        let req = request(true, 512, 6);
        let mut evidence = Evidence::default();
        images.observe_create_request_with(&req, 1, false, None, ImageWork::Target(None), &mut evidence, Some(&device), || false,
            || Some(full), |_| {
                calls.set(calls.get() + 1);
                if calls.get() == 1 { Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY) } else { Err(vk::Result::ERROR_FORMAT_NOT_SUPPORTED) }
            });
        assert_eq!(calls.get(), want_calls);
        assert_eq!(evidence.contains(name::IMAGE_CUBE_UNSUPPORTED), want_calls == 2);
        assert!(!evidence.contains(name::IMAGE_OVER_LIMIT));
    }
    witness.producer(&images.contents.ledger.diagnostics);

    for count in [vk::SampleCountFlags::TYPE_2, vk::SampleCountFlags::TYPE_4] {
        let images = NativeImages::<WithImageWhatIf<NoDiag>>::with_diagnostics();
        let mut evidence = Evidence::default();
        let req = request(false, 16, 1);
        images.observe_create_request_with(&req, 4, false, None, ImageWork::Target(None), &mut evidence,
            Some(&device), || false, || Some(full), |_| Ok(vk::ImageFormatProperties {
                sample_counts: vk::SampleCountFlags::TYPE_1 | count,
                max_extent: vk::Extent3D { width: 1024, height: 1024, depth: 1 },
                max_mip_levels: 11, max_array_layers: 24, max_resource_size: 1 << 31,
            }));
        assert_eq!(evidence.contains(name::IMAGE_MSAA_SAMPLES), count != vk::SampleCountFlags::TYPE_4);
        witness.producer(&images.contents.ledger.diagnostics);
    }

    let images = NativeImages::<WithImageWhatIf<NoDiag>>::with_diagnostics();
    let twin = vk::Format::R8G8B8A8_SRGB;
    let queried = std::cell::RefCell::new(Vec::new());
    for (width, view) in [(512, Some(twin)), (513, Some(twin)), (512, None)] {
        let mut evidence = Evidence::default();
        images.observe_create_request_with(&request(false, width, 1), 1, false, view, ImageWork::Target(None),
            &mut evidence, Some(&device), || false, || Some(full), |key| {
                queried.borrow_mut().push((key.flags, key.twin));
                let limit = if key.twin.is_some() { 512u32 } else { 1024u32 };
                Ok(vk::ImageFormatProperties {
                    max_extent: vk::Extent3D { width: limit, height: limit, depth: 1 }, max_array_layers: 24,
                    max_mip_levels: limit.ilog2() + 1, sample_counts: vk::SampleCountFlags::TYPE_1, max_resource_size: 1 << 31,
                })
            });
        assert!(!evidence.has_failure());
    }
    assert_eq!(queried.into_inner(), [(vk::ImageCreateFlags::MUTABLE_FORMAT, Some(twin)), (vk::ImageCreateFlags::empty(), None)]);
    witness.producer(&images.contents.ledger.diagnostics);

    plain_extent_offers(witness, &device, full);

    let strict = NativeImages::<NoDiag>::new();
    strict.observe_create_request_with(&request(true, 512, 6), 1, false, None, ImageWork::Target(None),
        &mut Evidence::default(), Some(&device), || false,
        || panic!("strict format query"), |_| panic!("strict image query"));
}

fn plain_extent_offers(witness: &mut wi::Witnesses, device: &crate::gpu::offer::Offer, features: vk::FormatFeatureFlags) {
    let properties = vk::ImageFormatProperties {
        max_extent: vk::Extent3D { width: 16, height: 16, depth: 1 }, max_mip_levels: 5, max_array_layers: 24,
        sample_counts: vk::SampleCountFlags::TYPE_1, max_resource_size: 1 << 31,
    };
    let unsupported = Err(vk::Result::ERROR_FORMAT_NOT_SUPPORTED);
    for (width, result, expected, expected_failure) in [
        (16, Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY), Outcome::Unresolved("device_extent_or_cube_limits"), None),
        (16, unsupported, Outcome::Exact(false), Some(FORMAT_NOT_OFFERED)),
        (16, Ok(properties), Outcome::Exact(true), None),
        (17, Ok(properties), Outcome::Exact(false), Some(name::IMAGE_OVER_LIMIT)),
        (2049, unsupported, Outcome::Exact(false), Some(name::IMAGE_OVER_LIMIT)),
    ] {
        let images = NativeImages::<WithImageWhatIf<NoDiag>>::with_diagnostics();
        let calls = Cell::new(0);
        for run in 1..=2 {
            let mut evidence = Evidence::default();
            images.observe_create_request_with(&request(false, width, 1), 1, false, None, ImageWork::Target(None),
                &mut evidence, Some(device), || false, || Some(features), |key| {
                    assert!(key.flags.is_empty() && key.twin.is_none());
                    calls.set(calls.get() + 1);
                    result
                });
            assert_eq!(calls.get(), if matches!(expected, Outcome::Unresolved(_)) { run } else { 1 });
            assert_eq!(evidence.has_failure(), expected_failure.is_some());
            assert_eq!(evidence.contains(FORMAT_NOT_OFFERED), expected_failure == Some(FORMAT_NOT_OFFERED));
            assert_eq!(evidence.contains(name::IMAGE_OVER_LIMIT), expected_failure == Some(name::IMAGE_OVER_LIMIT));
        }
        let diag = &images.contents.ledger.diagnostics;
        let named_format = expected_failure.filter(|&n| n == FORMAT_NOT_OFFERED);
        assert_eq!(wi::observations(diag, w::CREATE_EXTENT), [(expected, None, named_format); 2]);
        let selector = wi::observations(diag, wi::CUBE_EXTENT_SELECTOR);
        assert_eq!(selector.len(), 2);
        for (outcome, cube, reason) in selector {
            assert_eq!(cube, Some(0));
            assert_eq!(reason, named_format);
            match expected {
                Outcome::Exact(fits) => assert!(matches!(outcome, Outcome::ImageValues { actual: Some(pass), .. } if pass == fits)),
                _ => assert_eq!(outcome, Outcome::Unresolved("effective_create_flags_or_reported_image_limits")),
            }
        }
        witness.producer(diag);
    }
}

fn color_plan(mode: u8, samples: u32) -> Plan {
    let desc = detile::SurfaceDesc {
        sw_mode: u32::from(mode), format: 56, width: 16, height: 8, levels: 1, slices: 1,
        linear_pitch: (mode == 0).then_some(64),
    };
    let layout = if samples == 1 {
        NativeLayout::new_evidence(&desc, detile::Pipes::NonRbPlus { pipes_log2: 4 })
    } else {
        NativeLayout::for_game_msaa(&desc, samples)
    };
    Plan { base: BASE, format: COLOR, width: desc.width, height: desc.height, levels: 1, layers: 1,
        sw_mode: desc.sw_mode, cube: false, volume: false, depth: 1, made: Made::Texture,
        layout, slice_extent: None, start_hole: None, stencil_hole: false, depth_layout: None,
        stencil_plane: None, view: None, dcc_saved: false, dcc_clear: None, skip_layers: 0, samples, locations: false }
}

fn shared_predicates(witness: &mut wi::Witnesses) {
    let diag = WithImageWhatIf::<NoDiag>::default();
    let req = request(false, 16, 1);
    diag.what_if(|v| {
        create_info_stand_ins(v, req.format, Some(vk::Format::R8G8B8A8_SRGB), Some(&[1, 3]), 4);
        create_info_stand_ins(v, req.format, None, Some(&[1, 3, 1]), 4);
        create_info_stand_ins(v, req.format, Some(vk::Format::BC1_RGBA_SRGB_BLOCK), Some(&[1, 2, 4]), 4);
        create_info_stand_ins(v, req.format, None, None, 4);
        for bits in [0, 1, 0x80000000, 0x3f800000, 0x3f800001, 0x55555555, 0xaaaaaaaa, u32::MAX] {
            d32_stand_in(v, false, BASE, Some(bits));
            d32_stand_in(v, true, BASE, Some(bits));
        }
    });
    for mip in 0..16 {
        assert_eq!(outside_mip(&diag, mip, (0, 6), Some((8, 15))), mip == 7);
    }
    for graphics in [false, true] {
        let (pattern, queue) = select_start_pattern(&diag, vk::Format::D16_UNORM, false, true, || true, false,
            || graphics, BASE);
        assert!(matches!(pattern, Some(HolePattern::Depth { .. })));
        assert_eq!(queue, graphics);
    }
    assert!(select_start_pattern(&diag, vk::Format::D16_UNORM, true, false, || false, false,
        || panic!("no depth clear needed"), BASE).0.is_none());
    for format in [vk::Format::R8_UINT, COLOR] {
        let pattern = start_pattern(format, false, false, false).unwrap();
        let value = color_pattern(&diag, pattern, BASE).unwrap();
        assert_eq!(unsafe { value.uint32[0] }, if format == vk::Format::R8_UINT { 1 } else { 1.0f32.to_bits() });
    }
    for format in [vk::Format::BC1_RGBA_UNORM_BLOCK, vk::Format::BC3_UNORM_BLOCK, vk::Format::R8_UINT, COLOR, vk::Format::UNDEFINED] {
        let _ = compressed_pattern(&diag, format);
        assert!(!msaa_pattern(&diag, true, format, BASE));
        assert_eq!(msaa_pattern(&diag, false, format, BASE), !is_compressed(format));
    }
    let p = color_plan(27, 1);
    let full = Region { width: p.width, height: p.height, depth: 1, mip: 0, layer: 0, buffer_offset: 0 };
    for partial in [
        Region { width: p.width - 1, ..full }, Region { height: p.height - 1, ..full },
        Region { depth: 2, ..full },
    ] {
        assert!(!complete_color_region(&diag, &p, None, &partial));
    }
    let sparse_offer = sparse::FormatSparse {
        granularity: [16, 8, 1], flags: vk::SparseImageFormatFlags::empty(),
        first_tail_lod: 1, tail_size: 0, tail_offset: 0, tail_stride: 0,
    };
    let withheld = sparse::units::LevelMask::of(&[], 1, 1, &sparse_offer);
    assert!(!complete_color_region(&diag, &p, Some(&withheld), &full));
    assert!(complete_color_region(&diag, &p, None, &full));

    let linear = color_plan(0, 1);
    let arena = route_tests::Pending(OneRun { base: BASE,
        bytes: vec![0; p.layout.as_ref().unwrap().slice_size.max(linear.layout.as_ref().unwrap().slice_size) as usize],
        save_holes: Vec::new() }, "desc_gpu_written_load");
    for (plan, direct) in [(&linear, true), (&p, false)] {
        let result = select_linear_device_copies(&diag, &arena, plan, plan.layout.as_ref().unwrap(), &BTreeSet::new());
        assert_eq!(result.as_ref().map(Vec::len), direct.then_some(1));
    }
    witness.producer(&diag);
}

fn device_witnesses(witness: &mut wi::Witnesses) {
    let mut holes = HoleList::default();
    let mut rec = recorder();
    let make = || {
        let images = NativeImages::<WithImageWhatIf<NoDiag>>::with_diagnostics();
        images.contents.ledger.diagnostics.what_if(w::Visits::staging_fixture);
        images
    };
    let spec = createinfo::CreateSpec {
        flags: vk::ImageCreateFlags::empty(), image_type: vk::ImageType::TYPE_2D,
        format: COLOR, extent: vk::Extent3D { width: 4, height: 4, depth: 1 },
        mip_levels: 1, array_layers: 1, samples: vk::SampleCountFlags::TYPE_1,
        tiling: vk::ImageTiling::OPTIMAL, usage: vk::ImageUsageFlags::TRANSFER_DST,
        initial_layout: vk::ImageLayout::UNDEFINED, cube_ok: false,
    };
    for (fault, expected) in [(Call::CreateImage, CreateStage::Image), (Call::BindImageMemory, CreateStage::Bind)] {
        let mut images = make();
        let mut failed = Vec::new();
        let outcome = with_failures(&[fault], || images.make_image_with(&spec, None, &None, |_, stage, image| {
            failed.push((stage, image));
        }));
        assert_eq!(outcome, Err(name::IMAGE_CREATE));
        let [(stage, image)] = failed.as_slice() else { panic!("expected one failure, got {failed:?}") };
        assert_eq!(*stage, expected);
        assert_eq!(*image == vk::Image::null(), expected == CreateStage::Image);
        assert_eq!(images.active.placer.placed_of(&[*image]), [None]);
        witness.producer(&images.contents.ledger.diagnostics);
    }
    let layout_plan = color_plan(27, 1);
    let len = layout_plan.layout.as_ref().unwrap().slice_size;
    let host = OneRun { base: BASE, bytes: vec![0; len as usize], save_holes: Vec::new() };
    host_staging_failure(witness, color_plan(27, 1), &host, wi::STAGE_ALLOCATION, vk::BufferUsageFlags::TRANSFER_SRC);
    {
        let mut images = make();
        images.create(&mut Io { arena: &host, rec: &mut rec, holes: &mut holes }, layout_plan).unwrap();
        rec.settle().unwrap();
        witness.producer(&images.contents.ledger.diagnostics);
    }
    let c = ctx();
    let detile = c.device_addresses && super::super::super::gpudetile::available();
    if detile {
        for mapped in [true, false] {
            let mut arena = DeviceBytes::filled(&mut rec, GuestRange { base: BASE, len }, 0x78563412);
            arena.mapped = mapped;
            let mut images = make();
            images.create(&mut Io { arena: &arena, rec: &mut rec, holes: &mut holes }, color_plan(27, 1)).unwrap();
            rec.settle().unwrap();
            let outcomes = wi::outcomes(&images.contents.ledger.diagnostics, wi::DEVICE_STAGING_COPY);
            assert!(outcomes.iter().any(|o| matches!(o, Outcome::ImageTainted { pass, source: "current_device_detile" } if *pass == mapped)), "{outcomes:?}");
            witness.producer(&images.contents.ledger.diagnostics);
        }
    } else {
        witness.residual(wi::DEVICE_STAGING_COPY, "vulkan_addressed_detile_pipeline_unavailable");
    }
    let features = unsafe { c.instance.get_physical_device_format_properties(c.pdev, COLOR) }.optimal_tiling_features;
    let attach = features.contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT);
    let shape = [4, 2, 8].into_iter().find_map(|samples| {
        let shape = msaaimg::shape(samples, false, false, attach, c.storage_image_multisample, true,
            |u, f| msaaimg::sample_counts(COLOR, u, f)).ok()?;
        shape.offer.contents.ok()?;
        Some((samples, shape))
    });
    let Some((samples, shape)) = shape.filter(|_| msaaimg::available()) else {
        for rule in [wi::MSAA_START_HOLE, wi::MSAA_VOIDED_SOURCE, wi::MSAA_DEVICE_SOURCE] {
            witness.residual(rule, "vulkan_msaa_color_storage_shape_or_utility_pipeline_unavailable");
        }
        return;
    };
    let msaa = || color_plan(27, samples);
    let len = msaa().layout.as_ref().unwrap().slice_size;
    // A report that offers the same sample count without storage has an
    // independent, legal draw-only shape. The fill preflight refuses those
    // bytes before attempting to initialise or record the utility pipeline.
    {
        let p = msaa();
        let draw_only = msaaimg::shape(samples, false, false, attach, false, true,
            |u, f| msaaimg::sample_counts(COLOR, u, f));
        let contents = draw_only.as_ref().map_or_else(|why| Err(*why), |shape| shape.offer.contents);
        let diag = WithImageWhatIf::<NoDiag>::default();
        assert!(msaa_source_layout(&diag, &p, p.layout.as_ref().unwrap(), contents).is_err());
        // A shape with storage still refuses a source with no fragment layout.
        let non_multisample = color_plan(27, 1);
        assert!(msaa_source_layout(&diag, &p, non_multisample.layout.as_ref().unwrap(), shape.offer.contents).is_err());
        witness.producer(&diag);
    }
    {
        let mut images = make();
        let host = OneRun { base: BASE, bytes: vec![0; len as usize], save_holes: Vec::new() };
        host_staging_failure(witness, msaa(), &host, wi::MSAA_HOST_STAGING, vk::BufferUsageFlags::STORAGE_BUFFER);
        images.create(&mut Io { arena: &host, rec: &mut rec, holes: &mut holes }, msaa()).unwrap();
        rec.settle().unwrap();
        witness.producer(&images.contents.ledger.diagnostics);
    }
    if detile {
        for (mapped, voided) in [(true, false), (false, false), (true, true)] {
            let mut arena = DeviceBytes::filled(&mut rec, GuestRange { base: BASE, len }, 0x78563412);
            arena.mapped = mapped;
            let mut images = make();
            if voided {
                images.skipped_wrote(GuestRange { base: BASE, len }, false, &[(BASE, BASE + len)]);
            }
            images.create(&mut Io { arena: &arena, rec: &mut rec, holes: &mut holes }, msaa()).unwrap();
            rec.settle().unwrap();
            let source = wi::outcomes(&images.contents.ledger.diagnostics, wi::MSAA_DEVICE_SOURCE);
            if !voided {
                assert!(source.iter().any(|o| matches!(o, Outcome::ImageTainted { pass, source: "current_device_sample_planes" } if *pass == mapped)), "{source:?}");
            }
            witness.producer(&images.contents.ledger.diagnostics);
        }
    } else {
        witness.residual(wi::MSAA_DEVICE_SOURCE, "vulkan_addressed_detile_pipeline_unavailable");
        witness.residual(wi::MSAA_VOIDED_SOURCE, "vulkan_addressed_writer_buffer_unavailable");
    }
}

fn host_staging_failure(witness: &mut wi::Witnesses, plan: Plan, host: &OneRun, rule: w::Rule, usage: vk::BufferUsageFlags) {
    let mut images = NativeImages::<WithImageWhatIf<NoDiag>>::with_diagnostics();
    images.contents.ledger.diagnostics.what_if(w::Visits::staging_fixture);
    let mut rec = recorder();
    let mut holes = HoleList::default();
    let result = with_failures(&[Call::HostBuffer(usage)], || {
        images.create(&mut Io { arena: host, rec: &mut rec, holes: &mut holes }, plan)
    });
    // Drop this recording without submitting references to the abandoned image.
    drop(rec);
    assert_eq!(result, Err(name::IMAGE_UPLOAD));
    assert!(images.active.surfaces.is_empty());
    assert!(images.transfers.staging.is_empty());
    let diag = &images.contents.ledger.diagnostics;
    let observed = wi::observations(diag, rule);
    assert!(matches!(observed.as_slice(), [(Outcome::Assumed { pass: false, .. }, Some(bytes), Some(name::IMAGE_UPLOAD))] if *bytes > 0), "{observed:?}");
    witness.producer(diag);
}

pub(in crate::gpu::native_frame) fn wifimg_create_witnesses(witness: &mut wi::Witnesses) {
    offers(witness);
    shared_predicates(witness);
    memplace::wifimg_memory_witnesses(witness);
    if crate::gpu::vk::try_ctx().is_some() {
        device_witnesses(witness);
    } else {
        for rule in [wi::DEVICE_STAGING_COPY, wi::MSAA_START_HOLE, wi::MSAA_VOIDED_SOURCE, wi::MSAA_DEVICE_SOURCE] {
            witness.residual(rule, "vulkan_device_initialization_unavailable");
        }
    }
}
