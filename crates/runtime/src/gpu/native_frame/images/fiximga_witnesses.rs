use super::*;
use crate::gpu::vk::test_failure::{Call, with_failures};
use crate::gpu::native_frame::issue::{allwhy::{Evidence, ImageWork}, arena::Written, seam::fakes::OneRun};
use ash::vk::Handle;
use crate::gpu::native_frame::hostlife::vk_lost;
use crate::seal_audit::{Direction, DomainProof};
use rdna::seal::{Input, Occurrence, Provenance, RowKey, Run, WitnessBatch};

type Diagnostics = WithImageWhatIf<NoDiag>;

fn fixture() -> NativeImages<Diagnostics> {
    let mut images = NativeImages::<Diagnostics>::with_diagnostics();
    images.active.placer = memplace::SharedPlacer::new();
    images.contents.ledger.diagnostics.what_if(w::Visits::staging_fixture);
    images
}

fn color_spec() -> createinfo::CreateSpec {
    createinfo::CreateSpec {
        flags: vk::ImageCreateFlags::empty(),
        image_type: vk::ImageType::TYPE_2D,
        format: vk::Format::R8G8B8A8_UNORM,
        extent: vk::Extent3D { width: 16, height: 8, depth: 1 },
        mip_levels: 1,
        array_layers: 1,
        samples: vk::SampleCountFlags::TYPE_1,
        tiling: vk::ImageTiling::OPTIMAL,
        usage: vk::ImageUsageFlags::TRANSFER_DST,
        initial_layout: vk::ImageLayout::UNDEFINED,
        cube_ok: false,
    }
}

fn create_and_bind(images: &mut NativeImages<Diagnostics>, c: &crate::gpu::vk::Ctx) {
    let spec = color_spec();
    for (failure, expected) in [(Call::CreateImage, CreateStage::Image), (Call::BindImageMemory, CreateStage::Bind)] {
        let mut refused = None;
        let result = with_failures(&[failure], || images.make_image_with(&spec, None, &None, |_, stage, image| {
            assert!(refused.replace((stage, image)).is_none());
        }));
        assert_eq!(result, Err(name::IMAGE_CREATE));
        let (stage, image) = refused.expect("native image refusal");
        assert_eq!(stage, expected);
        assert_eq!(images.active.placer.placed_of(&[image]), [None]);
    }
    let (image, _) = images.make_image(&spec, None, &None).expect("native image and binding");
    assert!(images.active.placer.placed_of(&[image])[0].is_some());
    unsafe { bindless::destroy_owned_image(&c.device, image) };
    assert!(images.active.placer.release_on(c, image));

    let mut off = NativeImages::<NoDiag>::with_diagnostics();
    off.active.placer = memplace::SharedPlacer::new();
    for failure in [Call::CreateImage, Call::BindImageMemory] {
        let mut refused_image = vk::Image::null();
        assert_eq!(
            with_failures(&[failure], || off.make_image_with(&spec, None, &None, |_, _, image| {
                refused_image = image;
            })),
            Err(name::IMAGE_CREATE),
        );
        assert_eq!(off.active.placer.placed_of(&[refused_image]), [None]);
        off.active.placer.free_idle_on(c);
        assert!(off.active.placer.is_empty());
    }
}

fn replay_image_decisions(c: &crate::gpu::vk::Ctx) {
    let mut images = NativeImages::<Diagnostics>::with_diagnostics();
    images.active.placer = memplace::SharedPlacer::new();
    let at = At { queue: 1, submit: 8, packet: 0x100, seq: 19 };
    images.contents.ledger.diagnostics.what_if(|visits| visits.set_owner(Some(at)));
    let (image, _) = images.make_image(&color_spec(), None, &None).unwrap();
    unsafe { bindless::destroy_owned_image(&c.device, image) };
    assert!(images.active.placer.release_on(c, image));
    images.contents.ledger.diagnostics.what_if(|visits| {
        let batch = visits.take_sealed();
        for expected in [w::CREATE_IMAGE_ROW, w::BIND_IMAGE_ROW] {
            assert!(batch.events().any(|(event, _, input)| {
                input.row == expected
                    && input.occurrence.command == at.cmd()
                    && input.occurrence.version == at.submit
                    && matches!(input.run, Run::Replay { .. })
                    && event.outcome() == rdna::seal::Outcome::Pass
            }));
        }
    });
}

fn placements(diag: &Diagnostics, c: &crate::gpu::vk::Ctx) {
    use memplace::{CtxDevice, Device, Placer, Policy, Refusal, Req};

    for (dedicated, first_fails, retry_fails) in [
        (true, false, false), (true, true, false),
        (false, false, false), (false, true, false), (false, true, true),
    ] {
        let image = unsafe { c.device.create_image(&color_spec().info(), None).map_err(vk_lost("vkCreateImage")) }.unwrap();
        let mut dedication = vk::MemoryDedicatedRequirements::default();
        let mut report = vk::MemoryRequirements2::default().push_next(&mut dedication);
        unsafe {
            c.device.get_image_memory_requirements2(&vk::ImageMemoryRequirementsInfo2::default().image(image), &mut report);
        }
        let memory = report.memory_requirements;
        assert!(dedicated || dedication.requires_dedicated_allocation == vk::FALSE);
        let ty = c.memory_type(memory.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL).unwrap();
        let mut device = CtxDevice(c);
        let block = Policy::new(device.max_allocations(), device.heap_size(ty)).block;
        assert!(dedicated || memory.size < block);
        let req = Req {
            size: memory.size,
            alignment: memory.alignment,
            requires_dedicated: dedicated,
            prefers_dedicated: false,
        };
        let mut failures = Vec::new();
        if first_fails {
            failures.push(Call::ImageMemory { bytes: if dedicated { req.size } else { block }, dedicated });
        }
        if retry_fails {
            failures.push(Call::ImageMemory { bytes: req.size, dedicated: false });
        }
        let mut placer = Placer::default();
        let placed = with_failures(&failures, || placer.place_with(&mut device, image, ty, req, diag));
        if (dedicated && first_fails) || retry_fails {
            assert!(matches!(placed, Err(Refusal::DeviceFull(_))));
        } else {
            let placed = placed.as_ref().unwrap();
            assert_eq!(placed.offset, 0);
            unsafe { c.device.bind_image_memory(image, placed.memory, placed.offset).map_err(vk_lost("vkBindImageMemory")) }.unwrap();
        }
        unsafe { bindless::destroy_owned_image(&c.device, image) };
        assert_eq!(placer.release(&mut device, image), placed.is_ok());
        placer.free_all(&mut device);
        assert!(placer.is_empty());
    }
}

fn staging(diag: &Diagnostics, c: &crate::gpu::vk::Ctx) {
    for (multisampled, usage) in [
        (false, vk::BufferUsageFlags::TRANSFER_SRC),
        (true, vk::BufferUsageFlags::STORAGE_BUFFER),
    ] {
        // One 16x8 resolved RGBA image or four equally sized sample planes.
        let size = 16 * 8 * 4 * if multisampled { 4 } else { 1 };
        let allocate = || host_stage(diag, c, size, usage, multisampled);
        let (buffer, memory, _) = allocate().unwrap();
        unsafe {
            c.device.unmap_memory(memory);
            c.device.destroy_buffer(buffer, None);
            c.device.free_memory(memory, None);
        }
        assert!(matches!(
            with_failures(&[Call::HostBuffer(usage)], allocate),
            Err(name::IMAGE_UPLOAD),
        ));
    }
}

pub(crate) fn fiximga_witnesses() -> WitnessBatch {
    let _device = crate::mem::test_state::DEVICE.lock();
    let mut images = fixture();
    match crate::gpu::vk::init() {
        Ok(()) => {
            let c = ctx();
            create_and_bind(&mut images, c);
            replay_image_decisions(c);
            let diag = &mut images.contents.ledger.diagnostics;
            placements(diag, c);
            staging(diag, c);
            placement_for_creation(diag, c);
            create_recording(diag);
        }
        Err(why) => eprintln!("fiximga Vulkan fixtures unavailable: {why}"),
    }
    let diag = &images.contents.ledger.diagnostics;
    placement_inputs(diag);
    carve_inputs(diag);
    create_inputs(diag);
    initial_upload_inputs(diag);
    varied(diag, STENCIL_VALUE_ROW, "s8_uint_words", "all bit patterns of the Vulkan S8_UINT aspect");
    assert!(all_stencil_payloads(diag));
    query_inputs(&mut images);
    refill_inputs(&mut images);
    plane_import_inputs(&mut images);
    let diag = &images.contents.ledger.diagnostics;
    let mut batch = None;
    diag.what_if(|visits| batch = Some(visits.take_sealed()));
    batch.unwrap()
}

fn placement_for_creation(diag: &mut Diagnostics, c: &crate::gpu::vk::Ctx) {
    use memplace::{CtxDevice, Device, PLACE_IMAGE_ROW, Policy, REQUIREMENTS_ROW, SharedPlacer};
    let placer = SharedPlacer::new();
    let spec = color_spec();
    let image = unsafe { c.device.create_image(&spec.info(), None).map_err(vk_lost("vkCreateImage")) }.unwrap();
    let mut dedication = vk::MemoryDedicatedRequirements::default();
    let mut requirements = vk::MemoryRequirements2::default().push_next(&mut dedication);
    unsafe {
        c.device.get_image_memory_requirements2(&vk::ImageMemoryRequirementsInfo2::default().image(image), &mut requirements);
    }
    let req = requirements.memory_requirements;
    let ty = c.memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL).unwrap();
    let mut device = CtxDevice(c);
    let policy = Policy::new(device.max_allocations(), device.heap_size(ty));
    let dedicated = policy.dedicated(req.size, dedication.requires_dedicated_allocation != 0, dedication.prefers_dedicated_allocation != 0);
    let mut errors = vec![Call::ImageMemory { bytes: if dedicated { req.size } else { policy.block }, dedicated }];
    if !dedicated && req.size < policy.block {
        errors.push(Call::ImageMemory { bytes: req.size, dedicated: false });
    }
    // All failures run before there is a reusable block or successful binding.
    premise(diag, PLACE_IMAGE_ROW);
    assert!(with_failures(&errors, || placer.bind_on_with(c, image, diag, |_, _, _| {})).is_err());
    placer.free_idle(&mut device);
    assert!(placer.is_empty());
    placer.bind_on_with(c, image, diag, |_, _, _| {}).unwrap();
    unsafe { bindless::destroy_owned_image(&c.device, image) };
    assert!(placer.release_on(c, image));
    placer.free_idle(&mut device);

    let image = unsafe { c.device.create_image(&spec.info(), None).map_err(vk_lost("vkCreateImage")) }.unwrap();
    varied(diag, REQUIREMENTS_ROW, "valid_created_image", QUERY_PREMISES);
    placer.bind_on_with(c, image, diag, |_, _, _| {}).unwrap();
    unsafe { bindless::destroy_owned_image(&c.device, image) };
    assert!(placer.release_on(c, image));
    placer.free_idle(&mut device);
}

fn create_recording(diag: &Diagnostics) {
    let mut recorder = super::super::wifimg_fixture::recorder();
    let cmd = recorder.cmd();
    premise(diag, FILL_RECORD_ROW);
    let failure = w::with_image_evaluation(diag, FILL_RECORD_ROW, FILL_RECORD_ROW.prerequisite,
        |evaluation| take_recording(evaluation, &recorder, cmd),
        || unreachable!("fixture supplies a native recorder"));
    assert!(failure.is_none());
    recorder.settle().unwrap();
}

fn query_inputs(images: &mut NativeImages<Diagnostics>) {
    let diag = &images.contents.ledger.diagnostics;
    let mut reported = crate::gpu::offer::Report::nothing();
    reported.limits.max_image_dimension_2d = 8192;
    reported.limits.max_image_dimension_cube = 4096;
    reported.limits.max_image_dimension_3d = 2048;
    reported.limits.max_image_array_layers = 256;
    let device = crate::gpu::offer::Offer::from_report(reported);
    let format = vk::Format::R8G8B8A8_UNORM;
    // Vulkan Additional Image Capabilities ties optimal 2D extents and
    // layers to the device minima, and maxMipLevels to the complete chain.
    let properties = vk::ImageFormatProperties {
        max_extent: vk::Extent3D { width: 8192, height: 8192, depth: 1 },
        max_array_layers: 256,
        max_mip_levels: 14,
        sample_counts: vk::SampleCountFlags::TYPE_1 | vk::SampleCountFlags::TYPE_4,
        max_resource_size: 1 << 31,
    };
    let cube_properties = vk::ImageFormatProperties {
        max_extent: vk::Extent3D { width: 4096, height: 4096, depth: 1 },
        max_mip_levels: 13,
        sample_counts: vk::SampleCountFlags::TYPE_1,
        ..properties
    };
    let request = |width, height, layers, levels, cube, format| Request {
        width, height, depth: 1, levels, layers, format, cube, volume: false, target: false,
    };
    let features = vk::FormatFeatureFlags::SAMPLED_IMAGE | vk::FormatFeatureFlags::TRANSFER_SRC
        | vk::FormatFeatureFlags::TRANSFER_DST | vk::FormatFeatureFlags::COLOR_ATTACHMENT;
    let evaluations = std::cell::Cell::new(0);
    let observe = |req: Request, samples, general: bool| {
        let mut evidence = Evidence::default();
        let unsupported = req.format == vk::Format::BC7_UNORM_BLOCK;
        images.observe_create_request_with(&req, samples, false, None, ImageWork::Target(None),
            &mut evidence, general.then_some(&device), || false,
            || Some(if unsupported { vk::FormatFeatureFlags::empty() } else { features }), |key| {
                evaluations.set(evaluations.get() + 1);
                assert_eq!(key.format, req.format);
                assert_eq!(key.kind, vk::ImageType::TYPE_2D);
                assert!(key.usage.contains(vk::ImageUsageFlags::SAMPLED));
                if unsupported {
                    Err(vk::Result::ERROR_FORMAT_NOT_SUPPORTED)
                } else if key.flags.contains(vk::ImageCreateFlags::CUBE_COMPATIBLE) {
                    Ok(cube_properties)
                } else {
                    Ok(properties)
                }
            });
        evidence
    };
    let cases = [
        ("device_extent_or_layers", request(8193, 8, 1, 1, false, format), true, Some(name::IMAGE_OVER_LIMIT)),
        ("device_extent_or_layers", request(32, 8, 257, 1, false, format), true, Some(name::IMAGE_OVER_LIMIT)),
        ("ordinary_format_not_supported", request(16, 16, 1, 1, false, vk::Format::BC7_UNORM_BLOCK), true, Some(FORMAT_NOT_OFFERED)),
        ("reported_format_extent_or_layers_or_mips", request(8193, 8, 1, 1, false, format), false, Some(name::IMAGE_OVER_LIMIT)),
        ("reported_format_extent_or_layers_or_mips", request(8, 8193, 1, 1, false, format), false, Some(name::IMAGE_OVER_LIMIT)),
        ("reported_format_extent_or_layers_or_mips", request(17, 16, 257, 1, false, format), false, Some(name::IMAGE_OVER_LIMIT)),
        ("reported_format_extent_or_layers_or_mips", request(8192, 8191, 1, 15, false, format), true, Some(name::IMAGE_OVER_LIMIT)),
        ("ordinary_image_fits", request(8192, 8191, 256, 14, false, format), true, None),
        ("cube_compatible_image_fits", request(4096, 4096, 6, 13, true, format), true, None),
    ];
    for (_, req, general, refusal) in cases {
        let evidence = observe(req, 1, general);
        assert_eq!(evidence.has_failure(), refusal.is_some());
        if let Some(why) = refusal { assert!(evidence.contains(why)); }
    }
    let before = evaluations.get();
    assert!(!observe(request(4096, 4096, 6, 13, true, format), 1, true).has_failure());
    assert!(observe(request(4097, 4097, 6, 13, true, format), 1, true).contains(name::IMAGE_CUBE_UNSUPPORTED));
    assert_eq!(evaluations.get(), before, "reuse the same format and flags report for a changed extent");

    for samples in [2, 4, 8, 16, 32, 64] {
        let req = request(16, 16, 1, 1, false, format);
        let observed = observe(req, samples, true);
        assert_eq!(observed.contains(name::IMAGE_MSAA_SAMPLES), samples != 4);
        let queried = evaluations.get();
        let _ = observe(req, samples, true);
        assert_eq!(evaluations.get(), queried);
    }

    let native_cube_report = createinfo::CubeLimits { extent: 4096, layers: 256, mips: 13 };
    for row in [CUBE_CACHE_ROW, createinfo::CREATE_CUBE_ROW] {
        for (class, req, result) in [
            ("supported_cube", request(16, 16, 6, 1, true, format), Ok(true)),
            ("unavailable_required_cube", request(4097, 4097, 6, 1, true, format), Err(name::IMAGE_CUBE_UNSUPPORTED)),
            ("unavailable_optional_cube", request(4097, 4097, 6, 1, false, format), Ok(false)),
            ("shape_excludes_cube", request(9, 8, 1, 1, false, format), Ok(false)),
        ] {
            let diag = &images.contents.ledger.diagnostics;
            if row == CUBE_CACHE_ROW {
                premise(diag, row);
            } else {
                varied(diag, row, class, "mandatory cube descriptor, optional cube-shaped array or plain image against the cached Vulkan limits");
            }
            let measured = images.create_spec_with_offer(&req, features, |_| Some(native_cube_report));
            assert_eq!(measured.map(|spec| spec.cube_ok), result);
        }
    }

    let diag = &images.contents.ledger.diagnostics;
    premise(diag, MSAA_CACHE_ROW);
    for samples in [2, 4, 8] {
        let count = msaaimg::count_flag(samples).unwrap();
        for offered in [false, true] {
            let result = create_msaa_shape(diag, samples, false, false, true, false, false, |_, _| {
                if offered { count } else { vk::SampleCountFlags::empty() }
            });
            assert_eq!(result.map(|shape| shape.offer.flag), if offered { Ok(count) } else { Err(name::IMAGE_MSAA_SAMPLES) });
        }
    }

    let req = request(16, 8, 2, 1, false, format);
    for samples in [2, 4, 8] {
        let count = msaaimg::count_flag(samples).unwrap();
        let cases = [
            ("shape_offered_first", true, true, false, false, Ok(count)),
            ("shape_offered_without_storage", false, true, false, false, Ok(count)),
            ("count_unavailable", false, false, false, false, Err(name::IMAGE_MSAA_SAMPLES)),
            ("locations_unavailable", false, false, true, true, Err(name::IMAGE_DEPTH_LOCATIONS)),
        ];
        for (class, extended_offer, base_offer, depth, locations, expected) in cases {
            varied(diag, CREATE_MSAA_ROW, class, "ordered storage and base image format offers for each native sample count");
            let result = create_msaa_shape(diag, samples, depth, locations, true, true, true, |_, flags| {
                let offered = if flags.contains(vk::ImageCreateFlags::EXTENDED_USAGE) { extended_offer } else { base_offer };
                if offered { count } else { vk::SampleCountFlags::empty() }
            });
            assert_eq!(result.map(|shape| shape.offer.flag), expected);
        }
    }
    supply(diag, createinfo::FORWARD_MSAA_ROW, "admitted_shape", Provenance::Premise {
        missing: "a sample count offered for the exact MSAA usage and flags",
        preserved: "the native image shape from the Vulkan report",
    });
    assert!(check_msaa_spec_forward(diag, &req));

    use vk::FormatFeatureFlags as Feature;
    let depth_req = Request { format: vk::Format::D16_UNORM, ..req };
    let msaa = create_msaa_shape(&NoDiag::default(), 4, false, false, true, true, true,
        |_, _| vk::SampleCountFlags::TYPE_4).unwrap();
    let msaa = createinfo::create_msaa_spec(&NoDiag::default(), &req, &msaa);
    for (class, spec, offer, accepted) in [
        ("single_sample_supported", createinfo::decide(&req, features, |_| None).unwrap(), features, true),
        ("sampled_missing", createinfo::decide(&req, Feature::empty(), |_| None).unwrap(), Feature::empty(), false),
        ("depth_attachment_missing", createinfo::decide(&depth_req, Feature::SAMPLED_IMAGE, |_| None).unwrap(), Feature::SAMPLED_IMAGE, false),
        ("depth_attachment_supported", createinfo::decide(&depth_req, Feature::SAMPLED_IMAGE | Feature::DEPTH_STENCIL_ATTACHMENT, |_| None).unwrap(),
            Feature::SAMPLED_IMAGE | Feature::DEPTH_STENCIL_ATTACHMENT, true),
        ("msaa_storage_missing", msaa, features, false),
        ("msaa_storage_supported", msaa, features | Feature::STORAGE_IMAGE, true),
    ] {
        varied(diag, CREATE_USAGE_ROW, class, "features required by the usage selected for the exact native image create specification");
        assert_eq!(create_usage(diag, spec, offer), if accepted { Ok(spec) } else { Err(name::IMAGE_FORMAT_USAGE) });
    }

    premise(diag, CREATE_FORMAT_ROW);
    for (format, result) in [
        (vk::Format::UNDEFINED, Err(name::IMAGE_FORMAT_USAGE)),
        (format, Ok(vk::ImageAspectFlags::COLOR)),
        (vk::Format::D32_SFLOAT, Ok(vk::ImageAspectFlags::DEPTH)),
        (vk::Format::D32_SFLOAT_S8_UINT, Ok(vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL)),
    ] {
        assert_eq!(create_aspects(diag, format, 1), result);
    }

    for (class, width, height, depth, layers, cube, fits) in [
        ("plain_2d_fits", 8192, 8192, 1, 256, false, true),
        ("plain_2d_exceeds", 8193, 8192, 1, 256, false, false),
        ("plain_2d_exceeds", 8192, 8193, 1, 256, false, false),
        ("plain_2d_exceeds", 8192, 8192, 1, 257, false, false),
        ("cube_fits", 4096, 4096, 1, 6, true, true),
        ("cube_exceeds", 4097, 4097, 1, 6, true, false),
        ("volume_fits", 2048, 2048, 2048, 1, false, true),
        ("volume_exceeds", 2049, 2048, 2048, 1, false, false),
        ("volume_exceeds", 2048, 2049, 2048, 1, false, false),
        ("volume_exceeds", 2048, 2048, 2049, 1, false, false),
    ] {
        varied(diag, CREATE_EXTENT_ROW, class, "the selected Vulkan image type and cube flag determine the applicable limits");
        let req = Request { width, height, depth, layers, volume: depth > 1,
            ..request(width, height, layers, 1, cube, format) };
        assert_eq!(create_extent::<false>(diag, &req, &device, cube, None), fits);
    }
}

fn check_msaa_spec_forward(diag: &impl ImageDiagnostics, req: &Request) -> bool {
    for samples in [2, 4, 8] {
        let flag = msaaimg::count_flag(samples).unwrap();
        for (depth, locations, storage) in [(false, false, true), (false, false, false), (true, true, false), (true, false, false)] {
            let shape = create_msaa_shape(&NoDiag::default(), samples, depth, locations, true, storage, storage, |_, _| flag).unwrap();
            let req = Request { format: if depth { vk::Format::D16_UNORM } else { req.format }, ..*req };
            let spec = createinfo::create_msaa_spec(diag, &req, &shape);
            assert_eq!(spec.image_type, vk::ImageType::TYPE_2D);
            assert_eq!(spec.extent, vk::Extent3D { width: req.width, height: req.height, depth: req.depth });
            assert_eq!((spec.array_layers, spec.mip_levels, spec.format), (req.layers, req.levels, req.format));
            assert_eq!((spec.samples, spec.flags, spec.usage), (flag, shape.flags, shape.usage));
            assert_eq!((spec.tiling, spec.initial_layout, spec.cube_ok), (vk::ImageTiling::OPTIMAL, vk::ImageLayout::UNDEFINED, false));
        }
    }
    true
}

fn plane_import_inputs(images: &mut NativeImages<Diagnostics>) {
    use super::super::planes::PLANE_IMPORT_ROW;
    use super::super::tests::refill::entry;

    let target = TargetSpec {
        base: REFILL_BASE, format: vk::Format::D32_SFLOAT_S8_UINT, width: 64, height: 64,
        layers: 1, slice: 0, slice_count: 1, sw_mode: 24, compressed: false,
        stencil: true, stencil_base: REFILL_BASE * 2, stencil_tiled: false, stencil_sw_mode: 24,
        samples: 1, mip: 0, levels: 1, form: ColorForm::Plain, conv: crate::gpu::native_frame::images::depth_formats::DepthConv::Exact,
    };
    #[derive(Clone, Copy)]
    enum Source { Missing, Foreign, Owned, Bound, Unwritten, Multisample, Restricted, Compatible, Lent, Compressed }
    let cases = [
        (DsPlane::Depth, "depth_absent", Source::Missing, Ok(())),
        (DsPlane::Stencil, "stencil_absent", Source::Missing, Ok(())),
        (DsPlane::Depth, "depth_alias", Source::Foreign, Ok(())),
        (DsPlane::Stencil, "stencil_foreign", Source::Foreign, Err(name::SURFACE_ALIAS)),
        (DsPlane::Stencil, "stencil_owned", Source::Owned, Ok(())),
        (DsPlane::Depth, "depth_bound", Source::Bound, Err(name::SURFACE_ALIAS)),
        (DsPlane::Stencil, "stencil_bound", Source::Bound, Err(name::SURFACE_ALIAS)),
        (DsPlane::Depth, "depth_unwritten", Source::Unwritten, Ok(())),
        (DsPlane::Stencil, "stencil_unwritten", Source::Unwritten, Ok(())),
        (DsPlane::Depth, "depth_multisample", Source::Multisample, Err(name::IMAGE_MSAA_COPY)),
        (DsPlane::Stencil, "stencil_multisample", Source::Multisample, Err(name::IMAGE_MSAA_COPY)),
        (DsPlane::Depth, "depth_restricted", Source::Restricted, Err(IMAGE_REFILL_DEPTH_RANGE)),
        (DsPlane::Depth, "depth_written_compatible", Source::Compatible, Ok(())),
        (DsPlane::Stencil, "stencil_written_compatible", Source::Compatible, Ok(())),
        (DsPlane::Depth, "depth_written_plane_lent_back", Source::Lent, Ok(())),
        (DsPlane::Depth, "depth_written_incompatible", Source::Compressed, Err(DsPlane::Depth.storage_error())),
        (DsPlane::Stencil, "stencil_written_incompatible", Source::Compressed, Err(DsPlane::Stencil.storage_error())),
    ];
    for (which, class, source, expected) in cases {
        images.active.surfaces.clear();
        images.depth_bindings.stencil_of.clear();
        images.refills.transfer_caps = Some(TransferCaps::of_device(!matches!(source, Source::Restricted)));
        // The multisample witnesses are the no-route case (`plane_msaa.rs` has its own tests of every offer): the made-up device offers none.
        images.refills.plane_msaa = Some(plane_msaa::PlaneMsaaOffer::NONE);
        images.depth_bindings.lent = Default::default();
        let lent = matches!(source, Source::Lent);
        let t = TargetSpec { samples: if matches!(source, Source::Multisample) { 2 } else { 1 }, compressed: lent, ..target };
        let stencil = stencil_bytes(&t, t.stencil_sw_mode << 4, t.stencil_base).unwrap();
        // The lent plane is an HTILE-backed depth image (RDNA2 DB_Z_INFO.TILE_SURFACE_ENABLE) with its stencil plane untiled.
        let meta = lent.then(|| {
            let stride = depth_layout::htile_stride(&t, true).expect("the HTILE stride of the fixture target");
            MetaBind { base: t.base + 0x4000_0000, size: Ok(stride * u64::from(t.layers)), pipe_aligned: true,
                kind: MetaKind::Htile { depth_bits: 0, stencil_clear: 0, tile_stencil_disabled: true } }
        });
        let proof = DepthLayout::for_target(&t, meta.as_ref(), Some(stencil)).unwrap();
        let plane = proof.plane(which).unwrap();
        let base = plane.range().base;
        if !matches!(source, Source::Missing) {
            let format = match (which, source) {
                (DsPlane::Depth, Source::Foreign | Source::Owned) => vk::Format::R32_UINT,
                (DsPlane::Stencil, Source::Foreign | Source::Owned) => vk::Format::R8_UNORM,
                (DsPlane::Depth, _) => vk::Format::R32_SFLOAT,
                (DsPlane::Stencil, _) => vk::Format::R8_UINT,
            };
            let mut held = entry(base, plane.remap_reference_layout().unwrap(), format, Made::Texture, 1, 1);
            held.samples = t.samples;
            held.native_made = matches!(source, Source::Multisample | Source::Restricted | Source::Compatible | Source::Lent | Source::Compressed);
            held.dcc = matches!(source, Source::Compressed);
            if matches!(source, Source::Bound) {
                held.bound_writer = Some((images.contents.frame_no, images.contents.ledger.cmd));
            }
            if matches!(source, Source::Owned) {
                images.depth_bindings.stencil_of.insert(base, t.base);
            }
            images.active.surfaces.insert(base, held);
            if lent {
                let desc = target_desc(&t, true).unwrap();
                let layout = NativeLayout::for_game(&desc).unwrap();
                let mut depth = entry(t.base, layout, t.format, Made::Depth, 1, t.layers);
                (depth.width, depth.height, depth.samples, depth.aspect) = (t.width, t.height, t.samples, vkformat::image_aspects(t.format));
                depth.depth_layout = Some(proof);
                images.lend_depth(base, depth);
            }
        }
        let diag = &images.contents.ledger.diagnostics;
        supply(diag, PLANE_IMPORT_ROW, class, Provenance::Premise {
            missing: PLANE_IMPORT_ROW.prerequisite,
            preserved: "target layout, held plane incarnation, and Vulkan transfer capabilities",
        });
        assert_eq!(images.preflight_import(&t, proof, base, which), expected, "{class}");
    }
    images.active.surfaces.clear();
    images.depth_bindings.stencil_of.clear();
    drop(images.depth_bindings.lent.entries());
}

fn color_plan(samples: u32) -> Plan {
    let desc = SurfaceDesc {
        sw_mode: 27, format: 56, width: 16, height: 8, levels: 1, slices: 1, linear_pitch: None,
    };
    let layout = if samples == 1 { NativeLayout::for_game(&desc) } else { NativeLayout::for_game_msaa(&desc, samples) };
    Plan {
        base: REFILL_BASE, format: vk::Format::R8G8B8A8_UNORM, width: desc.width, height: desc.height, levels: 1,
        layers: 1, sw_mode: desc.sw_mode, cube: false, volume: false, depth: 1, made: Made::Texture, layout,
        slice_extent: None, start_hole: None, stencil_hole: false, depth_layout: None, stencil_plane: None, view: None,
        dcc_saved: false, dcc_clear: None, skip_layers: 0, samples, locations: false,
    }
}

fn create_inputs(diag: &Diagnostics) {
    for (class, pair) in [("offered_twin", Some(vk::Format::R8G8B8A8_SRGB)), ("no_twin", None)] {
        varied(diag, FORMAT_LIST_ROW, class, "compatible offered base/twin list or plain image");
        assert_eq!(w::with_image_evaluation(diag, FORMAT_LIST_ROW, FORMAT_LIST_ROW.prerequisite,
            |evaluation| take_format_list(evaluation, pair),
            || unreachable!("fixture supplies the image format list input")), pair);
    }
    for (class, families) in [("multiple_distinct_reported_families", Some(&[0, 1][..])), ("single_family", None)] {
        varied(diag, SHARING_ROW, class, "deduplicated queue family report with one family or more than one");
        assert_eq!(w::with_image_evaluation(diag, SHARING_ROW, SHARING_ROW.prerequisite,
            |evaluation| take_sharing(evaluation, families),
            || unreachable!("fixture supplies the sharing input")), families);
    }
    premise(diag, FORMAT_USAGE_ROW);
    for (features, expected) in [
        (vk::FormatFeatureFlags::SAMPLED_IMAGE, None),
        (vk::FormatFeatureFlags::empty(), Some(name::IMAGE_FORMAT_USAGE)),
    ] {
        let usage = vk::ImageUsageFlags::SAMPLED;
        assert_eq!(w::with_image_evaluation(diag, FORMAT_USAGE_ROW, FORMAT_USAGE_ROW.prerequisite,
            |evaluation| take_format_usage(evaluation, usage, features),
            || unreachable!("fixture supplies the supported format use")), expected);
    }

    for row in [FILL_START_ROW, MSAA_START_ROW] {
        premise(diag, row);
        for hole in [None, Some(hole::READ_BEFORE_WRITE)] {
            assert_eq!(w::with_image_evaluation(diag, row, row.prerequisite,
                |evaluation| take_start_bytes(evaluation, hole),
                || unreachable!("fixture supplies the named start state")), hole);
        }
    }
    let plan = color_plan(1);
    for (row, samples) in [(FILL_LAYOUT_ROW, 1), (MSAA_LAYOUT_ROW, 4)] {
        let configured = color_plan(samples);
        let refused = Err(detile::Refusal::SwizzleModeNotOnChip);
        for (class, layout, expected) in [
            ("usable_guest_layout", &configured.layout, true),
            ("refused_guest_layout", &refused, false),
        ] {
            varied(diag, row, class, "single-sample or fragment native layouts and named guest layout refusal");
            assert_eq!(w::with_image_evaluation(diag, row, row.prerequisite,
                |evaluation| take_source_layout(evaluation, layout),
                || unreachable!("fixture supplies the native layout input")).is_ok(), expected);
        }
    }

    let saved = savefmt::SavedTexels {
        base: REFILL_BASE, vkformat: vk::Format::S8_UINT.as_raw(), width: 1, height: 1,
        layers: 1, depth: 1, levels: 1, data: vec![0xfe],
    };
    let plane = depth_layout::SavedPlane { texels: &saved, from_consumer: true };
    for (class, selected) in [("saved_stencil_plane", Some(plane)), ("no_saved_stencil_plane", None)] {
        varied(diag, STENCIL_SOURCE_ROW, class, "saved S8 plane selection");
        assert_eq!(w::with_image_evaluation(diag, STENCIL_SOURCE_ROW, STENCIL_SOURCE_ROW.prerequisite,
            |evaluation| take_stencil_source(evaluation, selected),
            || unreachable!("fixture supplies the stencil input")), selected);
    }

    premise(diag, FILL_QUEUE_ROW);
    for (graphics, expected) in [(false, Err(name::IMAGE_MAP_DEPTH_STENCIL_COPY_QUEUE)), (true, Ok(()))] {
        let copy = sparse::dense::check_map_copy_queue(vk::ImageAspectFlags::DEPTH, graphics);
        assert_eq!(w::with_image_evaluation(diag, FILL_QUEUE_ROW, FILL_QUEUE_ROW.prerequisite,
            |evaluation| take_copy_queue(evaluation, copy),
            || unreachable!("fixture supplies the requested queue")), expected);
    }
    for (class, unrestricted) in [("extension_enabled", true), ("extension_disabled", false)] {
        varied(diag, D32_RANGE_ROW, class, "device-written D32 bytes with and without depth_range_unrestricted");
        assert_eq!(w::with_image_evaluation(diag, D32_RANGE_ROW, D32_RANGE_ROW.prerequisite,
            |evaluation| take_device_depth_range(evaluation, unrestricted),
            || unreachable!("fixture supplies the device depth offer")), unrestricted);
    }

    for (class, view, upload, mip, expected) in [
        ("outside_view_no_upload", (3, 5), None, 2, true),
        ("outside_both", (3, 5), Some((6, 7)), 8, true),
        ("within_view", (3, 5), Some((5, 7)), 3, false),
        ("within_view", (3, 5), Some((5, 7)), 5, false),
        ("within_upload_only", (3, 5), Some((6, 7)), 7, false),
    ] {
        varied(diag, OUTSIDE_MIP_ROW, class, "inclusive view and saved-upload intervals");
        assert_eq!(outside_mip(diag, mip, view, upload), expected);
    }
    let sparse_offer = sparse::FormatSparse {
        granularity: [16, 8, 1], flags: vk::SparseImageFormatFlags::empty(), first_tail_lod: 1,
        tail_size: 0, tail_offset: 0, tail_stride: 0,
    };
    let nonresident = sparse::units::LevelMask::of(&[], 1, 1, &sparse_offer);
    for (class, width, height, depth, mask, complete) in [
        ("whole_resident_cell", plan.width, plan.height, 1, None, true),
        ("partial_extent", plan.width - 1, plan.height, 1, None, false),
        ("partial_extent", plan.width, plan.height - 1, 1, None, false),
        ("partial_extent", plan.width, plan.height, 2, None, false),
        ("whole_nonresident_cell", plan.width, plan.height, 1, Some(&nonresident), false),
    ] {
        let region = Region { width, height, depth, mip: 0, layer: 0, buffer_offset: 0 };
        varied(diag, COMPLETE_COLOR_ROW, class, "copied region extent and native sparse residency");
        assert_eq!(complete_color_region(diag, &plan, mask, &region), complete);
    }

    let format = vk::Format::D16_UNORM;
    premise(diag, START_PATTERN_ROW);
    assert!(select_start_pattern(diag, format, false, false, || false, false, || true, plan.base).0.is_some());
    assert!(select_start_pattern(diag, format, true, false, || false, false, || panic!("no clear"), plan.base).0.is_none());
    premise(diag, CLEAR_QUEUE_ROW);
    for graphics in [true, false] {
        let (pattern, queue) = select_start_pattern(diag, format, false, false, || false, false, || graphics, plan.base);
        assert!(pattern.is_some());
        assert_eq!(queue, graphics);
    }
    for (class, pattern, bits) in [
        ("unsigned_integer_format", HolePattern::ColorInt, 1),
        ("float_or_normalized_format", HolePattern::ColorFloat, 1.0_f32.to_bits()),
    ] {
        varied(diag, COLOR_PATTERN_ROW, class, "native color hole pattern and Vulkan clear union interpretation");
        assert_eq!(unsafe { color_pattern(diag, pattern, plan.base).unwrap().uint32 }, [bits, 0, bits, bits]);
    }
    varied(diag, COMPRESSED_PATTERN_ROW, "supported_compressed_format", COMPRESSED_PREMISES);
    assert!(test_compressed_formats(diag));

    let msaa = color_plan(4);
    let msaa_layout = msaa.layout.as_ref().unwrap();
    premise(diag, MSAA_OFFER_ROW);
    for contents in [Ok(()), Err(name::IMAGE_MSAA_STORAGE), Err(name::IMAGE_MSAA_DEPTH)] {
        assert_eq!(w::with_image_evaluation(diag, MSAA_OFFER_ROW, MSAA_OFFER_ROW.prerequisite,
            |evaluation| take_contents_offer(evaluation, contents),
            || unreachable!("fixture supplies the MSAA contents feature")), contents);
    }
    premise(diag, MSAA_UTILITY_ROW);
    for (layout, available, expected) in [
        (msaa_layout, true, true),
        (msaa_layout, false, false),
        (plan.layout.as_ref().unwrap(), false, false),
    ] {
        assert_eq!(w::with_image_evaluation(diag, MSAA_UTILITY_ROW, MSAA_UTILITY_ROW.prerequisite,
            |evaluation| take_msaa_utility(evaluation, layout, || {
                assert!(layout.msaa.is_some(), "availability is queried only with fragment planes");
                available
            }),
            || unreachable!("fixture supplies the MSAA utility report")).is_ok(), expected);
    }
    for (class, whole, format, expected) in [
        ("missing_uncompressed", false, plan.format, true),
        ("already_complete", true, plan.format, false),
        ("already_complete", true, vk::Format::BC1_RGBA_UNORM_BLOCK, false),
        ("missing_compressed", false, vk::Format::BC1_RGBA_UNORM_BLOCK, false),
    ] {
        varied(diag, MSAA_PATTERN_ROW, class, "complete MSAA coverage and the native format class");
        assert_eq!(msaa_pattern(diag, whole, format, plan.base), expected);
    }
}

fn initial_upload_inputs(diag: &Diagnostics) {
    use crate::gpu::native_frame::images::upload::{
        INITIAL_LAYER, INITIAL_MSAA_LAYER, INITIAL_VALUE, take_initial_depth_values, upload_record_for_fill,
    };
    use crate::gpu::native_frame::issue::seam::BufRef;
    use crate::gpu::native_frame::compute::refusal::DESC_GPU_WRITTEN_LOAD;

    struct DeviceWritten(OneRun);
    impl Arena for DeviceWritten {
        fn locate(&self, range: GuestRange) -> Result<BufRef, &'static str> {
            self.0.locate(range)
        }
        fn read(&self, _: GuestRange, _: &mut [u8]) -> Result<(), &'static str> {
            Err(DESC_GPU_WRITTEN_LOAD)
        }
        fn save_hole(&self, range: GuestRange) -> Option<&str> {
            self.0.save_hole(range)
        }
    }

    let base = REFILL_BASE;
    for (row, samples) in [(INITIAL_LAYER, 1), (INITIAL_MSAA_LAYER, 4)] {
        let plan = color_plan(samples);
        let layout = plan.layout.as_ref().unwrap();
        let bytes = vec![0xa5; layout.slice_size as usize];
        let mapped = OneRun { base, bytes: bytes.clone(), save_holes: Vec::new() };
        let saved_hole = OneRun {
            base, bytes: bytes.clone(),
            save_holes: vec![(GuestRange { base, len: 1 }, "cpu_write_during_frame".into())],
        };
        let written = DeviceWritten(OneRun { base, bytes, save_holes: Vec::new() });
        for (class, arena, expected) in [
            ("readable", &mapped as &dyn Arena, true),
            ("span_save_hole", &saved_hole, false),
            ("guest_read_refused", &written, false),
        ] {
            let mut actual_names = BTreeSet::new();
            let mut actual_staging = Vec::new();
            let mut actual_regions = Vec::new();
            varied(diag, row, class, "saved hole and command-time arena read for the same resident layer");
            let actual = upload_layers_for_fill(diag, row, 0, base, 1, layout, None, arena, None,
                &mut actual_names, &mut actual_staging, &mut actual_regions);
            let mut names = BTreeSet::new();
            let mut staging = Vec::new();
            let mut regions = Vec::new();
            let strict = upload_layers_from(0, base, 1, layout, None, arena, &mut names, &mut staging, &mut regions);
            assert_eq!(actual.contains(&0), expected);
            assert_eq!((actual, actual_names, actual_staging, actual_regions), (strict, names, staging, regions));
        }
    }
    let desc = SurfaceDesc { width: 512, height: 512, levels: 2, slices: 1, format: 56, sw_mode: 27, linear_pitch: None };
    let layout = NativeLayout::for_game(&desc).unwrap();
    let (lo, len) = layout.level_bytes(0).unwrap();
    assert!(lo > 0);
    let view = ViewFill { lo, hi: lo + len, base_level: 0, last_level: 0 };
    let arena = OneRun {
        base, bytes: vec![0xa5; layout.slice_size as usize],
        save_holes: vec![(GuestRange { base, len: 1 }, "cpu_write_during_frame".into())],
    };
    varied(diag, INITIAL_LAYER, "base_save_hole", "a saved base hole inherited by the mip view");
    assert!(upload_layers_for_fill(diag, INITIAL_LAYER, 0, base, 1, &layout, Some(&view), &arena, None,
        &mut BTreeSet::new(), &mut Vec::new(), &mut Vec::new()).is_empty());

    for (class, made, format, saved_format, block_view, expected) in [
        ("depth_record", Made::Depth, vk::Format::D32_SFLOAT, vk::Format::R32_SFLOAT, false, true),
        ("depth_record_mismatch", Made::Depth, vk::Format::D32_SFLOAT, vk::Format::R8G8B8A8_UNORM, false, false),
        ("depth_texture_record", Made::Texture, vk::Format::D32_SFLOAT, vk::Format::R32_SFLOAT, false, true),
        ("color_texel_record", Made::Texture, vk::Format::R8G8B8A8_UNORM, vk::Format::R8G8B8A8_UNORM, false, true),
        ("color_block_record", Made::Texture, vk::Format::BC1_RGBA_UNORM_BLOCK, vk::Format::R32G32_UINT, true, true),
        ("unsuitable_record", Made::Texture, vk::Format::R8G8B8A8_UNORM, vk::Format::R32_SFLOAT, false, false),
    ] {
        let plan = Plan { made, format, ..color_plan(1) };
        let (width, height, size) = if block_view {
            (plan.width.div_ceil(4), plan.height.div_ceil(4), 8)
        } else {
            (plan.width, plan.height, 4)
        };
        let texels = savefmt::SavedTexels {
            base, vkformat: saved_format.as_raw(), width, height, layers: 1, depth: 1, levels: 1,
            data: vec![0x5a; (width * height * size) as usize],
        };
        varied(diag, INITIAL_LAYER, class, "type, format and layout of the available frame-start record");
        let mut staging = Vec::new();
        let mut regions = Vec::new();
        let result = upload_record_for_fill(diag, &plan, &texels, 0, 0, block_view, None, &mut staging, &mut regions);
        assert_eq!(result.is_some(), expected);
        assert_eq!(!regions.is_empty(), expected);
        assert_eq!(!staging.is_empty(), expected);
    }

    for (format, effective) in [
        (vk::Format::R8G8B8A8_UNORM, vk::ImageAspectFlags::COLOR),
        (vk::Format::R32_SFLOAT, vk::ImageAspectFlags::COLOR),
        (vk::Format::R32_SINT, vk::ImageAspectFlags::COLOR),
        (vk::Format::A2B10G10R10_UNORM_PACK32, vk::ImageAspectFlags::COLOR),
        (vk::Format::BC1_RGBA_UNORM_BLOCK, vk::ImageAspectFlags::COLOR),
        (vk::Format::D16_UNORM, vk::ImageAspectFlags::DEPTH),
        (vk::Format::D32_SFLOAT_S8_UINT, vk::ImageAspectFlags::DEPTH),
    ] {
        let aspect = format_table::aspects(format).unwrap();
        let depth = aspect.contains(vk::ImageAspectFlags::DEPTH);
        let class = if depth { "depth_aspect" } else { "packed_color_blocks" };
        varied(diag, INITIAL_VALUE, class, "aspect selected for the staged bytes by the Vulkan image format");
        assert_eq!(initial_copy_aspect(diag, depth, aspect), effective);
    }

    let region = Region { mip: 0, layer: 0, buffer_offset: 0, width: 1, height: 1, depth: 1 };
    let domain = "Vulkan depth copies admit UNORM bits and restrict float element values to [0,1] unless offered";
    for (class, format, allow_unrestricted, values, pass) in [
        ("fixed_depth_bits", vk::Format::D16_UNORM, false, &[0, 1, 0xffff][..], true),
        ("offered_unrestricted", vk::Format::D32_SFLOAT, true, &[0x7fc0_0000, 0xff80_0000, 0x3f80_0001][..], true),
        ("restricted_in_range", vk::Format::D32_SFLOAT, false, &[0, 0x8000_0000, 1, 0x3f00_0000, 0x3f80_0000][..], true),
        ("restricted_out_of_range", vk::Format::D32_SFLOAT, false, &[0x8000_0001, 0x3f80_0001, 0xbf00_0000, 0x7f80_0000, 0xff80_0000, 0x7fc0_0000][..], false),
    ] {
        for &bits in values {
            let bytes = u32::to_le_bytes(bits);
            varied(diag, INITIAL_VALUE, class, domain);
            let caps = TransferCaps::of_device(allow_unrestricted);
            assert_eq!(w::with_image_evaluation(diag, INITIAL_VALUE, INITIAL_VALUE.prerequisite,
                |evaluation| take_initial_depth_values(evaluation, format, caps, &bytes, &[region]),
                || unreachable!("fixture supplies the property report and actual staged bytes")),
                if pass { Ok(()) } else { Err(IMAGE_REFILL_DEPTH_RANGE) });
        }
    }
}

fn varied(diag: &Diagnostics, row: RowKey<'static>, class: &'static str, domain: &'static str) {
    supply(diag, row, class, Provenance::Varied {
        domain,
        representative: class,
        preserved: "same native image operation with correlated fields",
    });
}

fn supply(diag: &Diagnostics, row: RowKey<'static>, class: &'static str, provenance: Provenance) {
    diag.what_if(|visits| visits.fiximga_fixture(Input {
        row,
        scenario: "image_fixture",
        class,
        occurrence: Occurrence { command: 1, version: 1, generation: 1 },
        run: Run::Fixture,
        provenance,
        device_offer: 0,
        specialization: "native image decision",
    }));
}

fn premise(diag: &Diagnostics, row: RowKey<'static>) {
    supply(diag, row, "native_input", Provenance::Premise {
        missing: row.prerequisite,
        preserved: "native refill or image operation",
    });
}

const REFILL_BASE: u64 = 0x10_0000;

fn refill_surface(format: vk::Format, guest_format: u16) -> Entry {
    let layout = NativeLayout::for_game(&SurfaceDesc {
        sw_mode: 27, format: guest_format, width: 512, height: 512, levels: 3, slices: 2, linear_pitch: None,
    }).unwrap();
    super::super::tests::refill::entry(REFILL_BASE, layout, format, Made::Texture, 3, 2)
}

fn hold_refill_surface(images: &mut NativeImages<Diagnostics>, entry: Entry, level: u32) {
    images.active.surfaces.clear();
    images.refills.refill.stale.clear();
    let (start, end) = entry.cell_span(level, 0).unwrap();
    images.surf_insert(REFILL_BASE, entry);
    images.refill_mark(GuestRange { base: start, len: end - start });
}

fn refill_inputs(images: &mut NativeImages<Diagnostics>) {
    use super::super::refill::*;

    let color = || refill_surface(vk::Format::R8G8B8A8_UNORM, 56);
    let arena = OneRun { base: REFILL_BASE, bytes: Vec::new(), save_holes: Vec::new() };
    let caps = TransferCaps::default();
    images.refills.transfer_caps = Some(caps);
    let base = REFILL_BASE;
    let full = (1, 1);
    let layer = (0, 1);
    let plan = |images: &NativeImages<Diagnostics>, levels, layers| {
        images.refill_plan(&arena, base, levels, layers, caps, &|| panic!("CPU arena has no device-write cell"))
    };

    premise(&images.contents.ledger.diagnostics, REFILL_CURRENT_ROW);
    assert!(!images.refill_current(base));
    hold_refill_surface(images, color(), 1);
    assert!(images.refill_current(base));
    let surface = images.active.surfaces.get_mut(&base).unwrap();
    surface.image = vk::Image::from_raw(1);
    assert!(!images.refill_current(base));
    let mut held = color();
    held.image = vk::Image::from_raw(2);
    hold_refill_surface(images, held, 1);
    images.active.surfaces.get_mut(&base).unwrap().image = vk::Image::from_raw(3);
    images.contents.grown += 1;
    assert!(images.refill_current(base));
    assert!(images.refill_will_serve(base));
    // These test handles were supplied to the decision and never allocated.
    images.active.surfaces.get_mut(&base).unwrap().image = vk::Image::null();
    hold_refill_surface(images, color(), 1);

    premise(&images.contents.ledger.diagnostics, CELL_LEDGER_ROW);
    assert!(plan(images, full, layer).unwrap().is_some());
    images.refills.refill.stale.clear();
    assert!(plan(images, full, layer).unwrap().is_none());
    hold_refill_surface(images, color(), 1);

    for (class, levels, layers, owed) in [
        ("intersecting_cells", full, layer, true),
        ("intersecting_cells", (0, u32::MAX), layer, true),
        ("no_intersection", (0, 0), layer, false),
        ("no_intersection", full, (1, 1), false),
    ] {
        varied(&images.contents.ledger.diagnostics, CELL_INTERSECT_ROW, class, "clamped mip and layer rectangle versus marked cells");
        assert_eq!(plan(images, levels, layers).unwrap().is_some(), owed);
    }

    // A multisampled image is refilled by the engine's store kernel where the image has the storage use and the device made the kernels
    // (`TransferCaps::msaa_kernels`); otherwise by none (`image_msaa_copy_unserved`). The last case, 8 samples without storage, is what follows.
    let kernels = TransferCaps { msaa_kernels: true, ..caps };
    for (samples, storage, class) in [(1, false, "single_sample"), (2, true, "multisample_storage"), (4, true, "multisample_storage"),
        (8, true, "multisample_storage"), (2, false, "multisample"), (4, false, "multisample"), (8, false, "multisample")] {
        let surface = images.active.surfaces.get_mut(&base).unwrap();
        (surface.samples, surface.msaa_storage) = (samples, storage);
        let caps = if storage { kernels } else { caps };
        let refused = (samples > 1 && !storage).then_some(name::IMAGE_MSAA_COPY);
        varied(&images.contents.ledger.diagnostics, REFILL_SAMPLE_ROW, class, "Vulkan one-sample copy and native 2, 4 and 8 sample images, with and without the storage use");
        let result = images.refill_plan_for_use(&arena, base, full, layer, caps, &|| false, true);
        assert_eq!(result.err(), refused);
        varied(&images.contents.ledger.diagnostics, CELL_SAMPLE_ROW, class, "Vulkan one-sample copy and native 2, 4 and 8 sample images, with and without the storage use");
        assert_eq!(images.refill_plan(&arena, base, full, layer, caps, &|| panic!("CPU arena has no device-write cell")).err(), refused);
    }
    premise(&images.contents.ledger.diagnostics, REFILL_PLAN_ROW);
    assert_eq!(plan(images, full, layer).unwrap_err(), name::IMAGE_MSAA_COPY);
    images.active.surfaces.get_mut(&base).unwrap().samples = 1;
    assert!(plan(images, full, layer).unwrap().is_some());
    assert!(plan(images, (0, 0), layer).unwrap().is_none());

    // The same arming inputs as the storage bind: a full rectangle for mip 1,
    // layer 0. Mip 0 still owes its bytes.
    let t = [
        (base >> 8) as u32, (56 << 20) | (3 << 30), 63 | (255 << 14) | (1 << 31),
        4 | (5 << 3) | (6 << 6) | (7 << 9) | (1 << 12) | (1 << 16) | (9 << 20) | (9 << 28),
        0, 2 << 4, 0, 0,
    ];
    images.refill_overwrite(&t, &|| vec![(0, (0, 0, 256, 256))]);
    assert_eq!(images.refills.refill.armed, [(base, 1, 0)]);
    images.refills.refill.skip = std::mem::take(&mut images.refills.refill.armed);
    let (start, end) = images.active.surfaces[&base].cell_span(0, 0).unwrap();
    images.refill_mark(GuestRange { base: start, len: end - start });
    for row in [REFILL_OVERWRITE_ROW, CELL_OWED_ROW] {
        premise(&images.contents.ledger.diagnostics, row);
        assert!(plan(images, full, layer).unwrap().is_none());
        let still_owed = plan(images, (0, 1), layer).unwrap().unwrap();
        assert_eq!(still_owed.cells.iter().map(|c| (c.level, c.layer)).collect::<Vec<_>>(), [(0, 0)]);
    }
    images.refills.refill.skip.clear();

    for (class, compressed) in [("compression_off", false), ("compression_on", true)] {
        images.active.surfaces.get_mut(&base).unwrap().dcc = compressed;
        varied(&images.contents.ledger.diagnostics, CELL_COMPRESSION_ROW, class, "native guest compression state of the marked surface");
        assert_eq!(plan(images, full, layer).err(), compressed.then_some(name::IMAGE_GUEST_BYTES_COMPRESSED));
    }
    // ALIAS-12: a compressed surface whose every wanted cell is owed by an alias debt alone (no buffer write marked it) is refilled, plain bytes.
    {
        let wanted: Vec<(u32, u32)> = images.refills.refill.stale[&base].cells().iter().copied().collect();
        images.refills.refill.stale.get_mut(&base).unwrap().alias_only.extend(wanted);
        varied(&images.contents.ledger.diagnostics, CELL_COMPRESSION_ROW, "compression_on_alias_owed", "native guest compression state of a surface owed by an alias debt alone");
        assert!(plan(images, full, layer).unwrap().is_some());
        images.refills.refill.stale.get_mut(&base).unwrap().alias_only.clear();
        images.active.surfaces.get_mut(&base).unwrap().dcc = false;
    }
    hold_refill_surface(images, color(), 1);
    premise(&images.contents.ledger.diagnostics, CELL_LAYOUT_ROW);
    assert!(plan(images, full, layer).unwrap().is_some());
    let entry = images.active.surfaces.get_mut(&base).unwrap();
    entry.layout = Err(detile::Refusal::SwizzleModeNotOnChip);
    assert_eq!(plan(images, full, layer).unwrap_err(), name::IMAGE_MEMORY_WRITE_NOT_APPLIED);

    let (layout, slice) = {
        let e = color();
        (e.layout.unwrap(), e.slice.unwrap())
    };
    let diag = &images.contents.ledger.diagnostics;
    for (class, bytes, volume, mip, good) in [
        ("matching_slice", slice, false, 1, true),
        ("volume_level_zero", slice, true, 0, true),
        ("zero_slice", 0, false, 1, false),
        ("wrong_slice", slice - 1, false, 1, false),
        ("nonzero_volume_level", slice, true, 1, false),
    ] {
        varied(diag, CELL_STRIDE_ROW, class, "positive matching stride and legal mip for volume copies");
        let want = [(mip, 0)];
        assert_eq!(w::with_image_evaluation(diag, CELL_STRIDE_ROW, CELL_STRIDE_ROW.prerequisite,
            |evaluation| take_stride(evaluation, bytes, &layout, volume, &want),
            || unreachable!("fixture supplies the stride input")), good);
    }

    for (class, format, elem_log2, unrestricted, refusal) in [
        ("color", vk::Format::R8G8B8A8_UNORM, 2, false, None),
        ("unhandled_packing", vk::Format::D24_UNORM_S8_UINT, 2, false, Some(IMAGE_REFILL_DEPTH_PACKING)),
        ("element_mismatch", vk::Format::D16_UNORM, 2, false, Some(IMAGE_REFILL_DEPTH_PACKING)),
        ("restricted_d32", vk::Format::D32_SFLOAT, 2, false, Some(IMAGE_REFILL_DEPTH_RANGE)),
        ("d16", vk::Format::D16_UNORM, 1, false, None),
        ("unrestricted_d32", vk::Format::D32_SFLOAT_S8_UINT, 2, true, None),
    ] {
        varied(diag, CELL_DEPTH_FORMAT_ROW, class, "depth aspect packing, guest element bytes and Vulkan depth-range offer");
        let caps = TransferCaps::of_device(unrestricted);
        assert_eq!(w::with_image_evaluation(diag, CELL_DEPTH_FORMAT_ROW, CELL_DEPTH_FORMAT_ROW.prerequisite,
            |evaluation| take_depth_format(evaluation, format, elem_log2, caps),
            || unreachable!("fixture supplies the depth transfer input")), refusal);
        assert_eq!(depth_refusal(format, elem_log2, caps), refusal);
    }

    for (class, format, elem_log2, good) in [
        ("depth_aspect", vk::Format::D32_SFLOAT, 2, true),
        ("matching_color", vk::Format::R8G8B8A8_UNORM, 2, true),
        ("mismatched_color", vk::Format::R8_UNORM, 2, false),
        ("unknown_color", vk::Format::UNDEFINED, 2, false),
    ] {
        varied(diag, CELL_COLOR_FORMAT_ROW, class, "format/aspect size against one native guest element");
        assert_eq!(w::with_image_evaluation(diag, CELL_COLOR_FORMAT_ROW, CELL_COLOR_FORMAT_ROW.prerequisite,
            |evaluation| take_color_format(evaluation, format, elem_log2),
            || unreachable!("fixture supplies the color transfer input")), good);
    }

    hold_refill_surface(images, color(), 1);
    varied(&images.contents.ledger.diagnostics, CELL_REACH_ROW, "contained_span", "one requested cell and its native layer interval");
    assert!(plan(images, full, layer).unwrap().is_some());
    refill_depth_and_detile(images);
    images.active.surfaces.clear();
}

fn refill_depth_and_detile(images: &mut NativeImages<Diagnostics>) {
    use super::super::refill::*;
    let base = REFILL_BASE;
    let levels = (0, 0);
    let layers = (0, 1);
    let caps = TransferCaps::default();
    let arena = OneRun { base, bytes: Vec::new(), save_holes: Vec::new() };
    hold_refill_surface(images, refill_surface(vk::Format::D16_UNORM, 14), 0);
    premise(&images.contents.ledger.diagnostics, CELL_PLANE_ROW);
    assert!(images.refill_plan(&arena, base, levels, layers, caps, &|| false).is_ok());
    images.active.surfaces.get_mut(&base).unwrap().depth_layout = None;
    assert_eq!(
        images.refill_plan(&arena, base, levels, layers, caps, &|| false).unwrap_err(),
        name::TARGET_DEPTH_LAYOUT_CHANGED,
    );

    struct Writer(Written);
    impl Arena for Writer {
        fn locate(&self, _range: GuestRange) -> Result<BufRef, &'static str> { Err(hole::ARENA_GAP) }
        fn read(&self, _range: GuestRange, _out: &mut [u8]) -> Result<(), &'static str> { Err(hole::ARENA_GAP) }
        fn save_hole(&self, _range: GuestRange) -> Option<&str> { None }
        fn gpu_written(&self, range: GuestRange) -> bool { self.0.overlaps(range.base, range.base + range.len) }
        fn gpu_written_newer(&self, range: GuestRange, stamp: u64) -> bool { self.0.newer_than(range.base, range.base + range.len, stamp) }
    }
    hold_refill_surface(images, refill_surface(vk::Format::R8G8B8A8_UNORM, 56), 0);
    let (start, end) = images.active.surfaces[&base].cell_span(0, 0).unwrap();
    let writer = Writer(Written::default());
    writer.0.add(start, end);
    premise(&images.contents.ledger.diagnostics, CELL_DETILE_ROW);
    for available in [false, true] {
        let plan = images.refill_plan(&writer, base, levels, layers, caps, &|| available);
        match plan {
            Ok(Some(plan)) if available => assert_eq!(plan.cells[0].route, Route::Device),
            Err(name::IMAGE_GPU_DETILE_UNAVAILABLE) if !available => {}
            other => panic!("unexpected detile offer result: {other:?}"),
        }
    }
}

// Models heap size and count for the CPU placement predicates. API result
// witnesses come from placements(), which calls the real Vulkan device.
#[derive(Default)]
struct PlacementDevice(u64);

impl memplace::Device for PlacementDevice {
    fn max_allocations(&self) -> u32 { 4096 }
    fn heap_size(&self, _ty: u32) -> u64 { 8192 }
    fn allocate(&mut self, _ty: u32, _size: u64, _dedicated: Option<vk::Image>) -> Result<vk::DeviceMemory, String> {
        self.0 += 1;
        Ok(vk::DeviceMemory::from_raw(self.0))
    }
    fn free(&mut self, _memory: vk::DeviceMemory) {}
}

fn placement_inputs(diag: &Diagnostics) {
    use memplace::*;

    varied(diag, DEVICE_LOCAL_ROW, "internal_image", DEVICE_LOCAL_PREMISES);
    assert!(test_all_local_indices(diag));
    let req = |size, requires_dedicated, prefers_dedicated| Req {
        size, alignment: 4, requires_dedicated, prefers_dedicated,
    };
    let block_size = Policy::new(4096, 8192).block;
    let preferred_min = block_size / 8;
    let image = vk::Image::from_raw(1);
    for (class, req, dedicated) in [
        ("required", req(4, true, false), true),
        ("oversize", req(block_size + 1, false, false), true),
        ("large_preferred", req(preferred_min, false, true), true),
        ("small_preferred", req(preferred_min - 1, false, true), false),
        ("fits_without_preference", req(block_size, false, false), false),
    ] {
        varied(diag, DEDICATED_ROUTE_ROW, class, "ordered required, too-large and preferred dedication conditions");
        let mut placer = Placer::default();
        placer.place_with(&mut PlacementDevice::default(), image, 0, req, diag).unwrap();
        assert_eq!(placer.placed(image).unwrap().dedicated, dedicated);
    }

    for (row, dedicated) in [(DEDICATED_BUDGET_ROW, true), (POOL_BUDGET_ROW, false)] {
        let mut placer = Placer::default();
        let mut dev = PlacementDevice::default();
        let budget = Policy::new(4096, 8192).budget;
        for raw in 1..u64::from(budget) {
            placer.place(&mut dev, vk::Image::from_raw(raw), 0, req(4, true, false)).unwrap();
        }
        varied(diag, row, "below_limit", "count of retained allocations, bounded by image policy");
        // A fresh memory type forces the pool path to need a fresh block.
        placer.place_with(&mut dev, vk::Image::from_raw(u64::from(budget)), 1, req(4, dedicated, false), diag).unwrap();
        varied(diag, row, "at_limit", "count of retained allocations, bounded by image policy");
        assert_eq!(
            placer.place_with(&mut dev, vk::Image::from_raw(u64::from(budget) + 1), 2, req(4, dedicated, false), diag),
            Err(Refusal::CountSpent),
        );
        assert_eq!(placer.allocations(), budget);
    }

    let mut placer = Placer::default();
    let mut dev = PlacementDevice::default();
    varied(diag, REUSED_ROW, "no_existing_block", "pooled range search");
    let first = placer.place_with(&mut dev, image, 0, req(4, false, false), diag).unwrap();
    varied(diag, REUSED_ROW, "fits_existing_range", "pooled range search");
    let reused = placer.place_with(&mut dev, vk::Image::from_raw(2), 0, req(block_size - 4, false, false), diag).unwrap();
    assert_eq!((reused.memory, reused.offset), (first.memory, 4));
    varied(diag, REUSED_ROW, "no_range_fits", "pooled range search");
    let next = placer.place_with(&mut dev, vk::Image::from_raw(3), 0, req(4, false, false), diag).unwrap();
    assert_ne!(next.memory, first.memory);
}

fn carve_inputs(diag: &Diagnostics) {
    use memplace::*;

    // Each range is made by a prior successful carve. The offset, retained
    // fragments and free byte count all belong to the same native block.
    for (row, class, start, size, align, expected) in [
        (FREE_TOTAL_ROW, "at_least_size", 4, 8, 4, Some(4)),
        (FREE_TOTAL_ROW, "below_size", 4, 9, 4, None),
        (PREFIX_ROW, "alignment_padding", 1, 8, 4, Some(4)),
        (PREFIX_ROW, "already_aligned", 4, 8, 4, Some(4)),
        (SUFFIX_ROW, "bytes_after_allocation", 4, 4, 4, Some(4)),
        (SUFFIX_ROW, "allocation_ends_span", 4, 8, 4, Some(4)),
    ] {
        let mut block = Block::new(vk::DeviceMemory::null(), 12);
        let mut off = Block::new(vk::DeviceMemory::null(), 12);
        assert_eq!(block.carve(start, 1, &NoDiag::default()), Some(0));
        assert_eq!(off.carve(start, 1, &NoDiag::default()), Some(0));
        varied(diag, row, class, "the free interval and the aligned requested subrange");
        assert_eq!(block.carve(size, align, diag), expected);
        assert_eq!(off.carve(size, align, &NoDiag::default()), expected);
        assert_eq!(block.carve(1, 1, &NoDiag::default()), off.carve(1, 1, &NoDiag::default()));
    }

    for row in [ALIGN_ROW, EXTENT_ROW] {
        let bound = Policy::new(4096, u64::MAX).block;
        for (class, alignment) in [("alignment_at_most_block", bound), ("alignment_larger_than_block", 1 << 63)] {
            let mut block = Block::new(vk::DeviceMemory::null(), bound);
            assert_eq!(block.carve(bound - 1, 1, &NoDiag::default()), Some(0));
            varied(diag, row, class, CARVE_PREMISES);
            assert_eq!(block.carve(1, alignment, diag), None, "aligned start outside the free range");
        }
    }
}

const DEVICE_LOCAL_PREMISES: &str = "internal Vulkan image with no external memory handles";
const CARVE_PREMISES: &str = "Vulkan allocation count at least 4096 and image alignment a power of two";
const COMPRESSED_PREMISES: &str = "the fill selected HolePattern::CompressedBytes";
const RECORDING_PREMISES: &str = "a replay VkRecorder constructed successfully and returned from cmd";
const QUERY_PREMISES: &str = "a successfully created ordinary non-disjoint image, queried before binding";
const CARVE_CLASSES: &[(&str, &str)] = &[
    ("image_fixture", "alignment_at_most_block"),
    ("image_fixture", "alignment_larger_than_block"),
];

fn test_all_local_indices<D: ImageDiagnostics>(diag: &D) -> bool {
    (0..32).all(|ty| {
        let req = vk::MemoryRequirements { size: 8192, alignment: 256, memory_type_bits: 1 << ty };
        let mut report = vk::PhysicalDeviceMemoryProperties { memory_type_count: ty + 1, ..Default::default() };
        report.memory_types[ty as usize].property_flags = vk::MemoryPropertyFlags::DEVICE_LOCAL;
        memplace::device_local_type(diag, req, &report) == Some(ty)
    })
}

fn internal_image_type_proof(classes: &[(&str, &str)], premises: &str) -> bool {
    classes == [("image_fixture", "internal_image")]
        && premises == DEVICE_LOCAL_PREMISES
        && test_all_local_indices(&NoDiag::default())
}

fn bounded_carve_proof(classes: &[(&str, &str)], premises: &str) -> bool {
    if classes != CARVE_CLASSES || premises != CARVE_PREMISES {
        return false;
    }
    // Vulkan Required Limits gives 4096 as the min maxMemoryAllocationCount.
    // Resource Creation says "The alignment member is a power of two."
    // All offsets and sizes in a pooled block are bounded above by Policy's
    // block limit at the largest heap and lowest allocation count. For each
    // possible alignment, even rounding that bound up and then adding it
    // fits in VkDeviceSize. This bounds every smaller offset and size.
    let bound = memplace::Policy::new(4096, u64::MAX).block;
    bound == 1 << 53 && (0..64).all(|shift| {
        bound.checked_next_multiple_of(1 << shift).and_then(|at| at.checked_add(bound)).is_some()
    })
}

fn test_compressed_formats<D: ImageDiagnostics>(diag: &D) -> bool {
    // Vulkan core BC1 through BC7 form the full block-compressed native
    // table. The format table has the same 8-/16-byte block interpretation.
    [
        (vk::Format::BC1_RGB_UNORM_BLOCK, 8), (vk::Format::BC1_RGB_SRGB_BLOCK, 8),
        (vk::Format::BC1_RGBA_UNORM_BLOCK, 8), (vk::Format::BC1_RGBA_SRGB_BLOCK, 8),
        (vk::Format::BC2_UNORM_BLOCK, 16), (vk::Format::BC2_SRGB_BLOCK, 16),
        (vk::Format::BC3_UNORM_BLOCK, 16), (vk::Format::BC3_SRGB_BLOCK, 16),
        (vk::Format::BC4_UNORM_BLOCK, 8), (vk::Format::BC4_SNORM_BLOCK, 8),
        (vk::Format::BC5_UNORM_BLOCK, 16), (vk::Format::BC5_SNORM_BLOCK, 16),
        (vk::Format::BC6H_UFLOAT_BLOCK, 16), (vk::Format::BC6H_SFLOAT_BLOCK, 16),
        (vk::Format::BC7_UNORM_BLOCK, 16), (vk::Format::BC7_SRGB_BLOCK, 16),
    ].into_iter().all(|(format, bytes)| {
        matches!(start_pattern(format, false, false, false), Some(HolePattern::CompressedBytes))
            && compressed_pattern(diag, format) == Ok(bytes)
    })
}

fn compressed_proof(classes: &[(&str, &str)], premises: &str) -> bool {
    classes == [("image_fixture", "supported_compressed_format")]
        && premises == COMPRESSED_PREMISES
        && test_compressed_formats(&NoDiag::default())
}

fn recording_proof(classes: &[(&str, &str)], premises: &str) -> bool {
    if classes != [("image_fixture", "native_input")] || premises != RECORDING_PREMISES {
        return false;
    }
    let _device = crate::mem::test_state::DEVICE.lock();
    if crate::gpu::vk::try_ctx().is_none() {
        return false;
    }
    // Cmd is the same allocated handle across begin and settle. Allocation
    // errors exit construction and begin errors stop before cmd returns.
    let mut recorder = super::super::wifimg_fixture::recorder();
    let cmd = recorder.cmd();
    let ready = cmd != vk::CommandBuffer::null() && recorder.failed().is_none();
    recorder.settle().is_ok() && ready
}

fn requirements_proof(classes: &[(&str, &str)], premises: &str) -> bool {
    let _: vk::PFN_vkGetImageMemoryRequirements2 = ctx().device.fp_v1_1().get_image_memory_requirements2;
    classes == [("image_fixture", "valid_created_image")] && premises == QUERY_PREMISES
}

const MSAA_SPEC_PREMISES: &str = "an admitted multisample request and the exact shape selected for it by msaaimg::shape";

fn msaa_spec_proof(classes: &[(&str, &str)], premises: &str) -> bool {
    if classes != [("image_fixture", "admitted_shape")] || premises != MSAA_SPEC_PREMISES {
        return false;
    }
    let req = Request {
        format: vk::Format::R8G8B8A8_UNORM, volume: false, cube: false,
        width: 16, height: 8, depth: 1, levels: 1, layers: 6, target: false,
    };
    check_msaa_spec_forward(&NoDiag::default(), &req)
}

const STENCIL_VALUE_PREMISES: &str = "an exact resident S8_UINT packed plane selected by select_saved_plane";

fn all_stencil_payloads(diag: &impl ImageDiagnostics) -> bool {
    let record = SavedTexels {
        base: REFILL_BASE, vkformat: vk::Format::R8_UINT.as_raw(), width: 16, height: 16, depth: 1, layers: 1, levels: 1,
        data: (0..=u8::MAX).collect(),
    };
    let plane = depth_layout::SavedPlane { texels: &record, from_consumer: false };
    let mut staging = Vec::new();
    let mut regions = Vec::new();
    upload_saved_layers_in(stencil_payload(diag, plane), 0..=0, 0..1, None, &mut staging, &mut regions);
    staging == record.data && regions.len() == 1
}

fn stencil_value_proof(classes: &[(&str, &str)], premises: &str) -> bool {
    classes == [("image_fixture", "s8_uint_words")] && premises == STENCIL_VALUE_PREMISES
        && all_stencil_payloads(&NoDiag::default())
}

const REFILL_REACH_PREMISES: &str =
    "a legal held image range, positive matched slice stride, and a cell selected by the native mip and layer clamp";

fn refill_reach_proof(classes: &[(&str, &str)], premises: &str) -> bool {
    if classes != [("image_fixture", "contained_span")] || premises != REFILL_REACH_PREMISES {
        return false;
    }
    let entry = refill_surface(vk::Format::R8G8B8A8_UNORM, 56);
    let slice = entry.slice.unwrap();
    let off = &mut Evaluation::<SealOff>::off();
    for layer in 0..entry.layers {
        for level in 0..entry.levels {
            let layer_base = REFILL_BASE + u64::from(layer) * slice;
            let Some((lo, hi)) = super::super::refill::take_reach(off, &entry, level, layer, layer_base, slice) else {
                return false;
            };
            if !(lo < hi && hi <= slice) {
                return false;
            }
        }
    }
    true
}

pub(crate) fn fiximga_domains() -> [DomainProof<'static>; 9] {
    use memplace::*;

    [
        DomainProof {
            row: STENCIL_VALUE_ROW,
            direction: Direction::PassesForAll,
            predicate: "image.fill.stencil_payload",
            branch: "image.fill.stencil_payload.copy",
            source: "Vulkan Depth/Stencil Aspect Copy S8_UINT",
            premises: STENCIL_VALUE_PREMISES,
            classes: &[("image_fixture", "s8_uint_words")],
            exclusion: "every S8_UINT value is represented by one byte; the selected region copies that byte without inspection, conversion, or a value-dependent refusal",
            test: "fiximga_witnesses",
            executable: stencil_value_proof,
            earlier_stop: None,
            stop_inputs: &[],
        },
        DomainProof {
            row: super::super::refill::CELL_REACH_ROW,
            direction: Direction::PassesForAll,
            predicate: "image.seal.refill.reach",
            branch: "image.seal.refill.reach.window",
            source: "native Entry::reach and layer range",
            premises: REFILL_REACH_PREMISES,
            classes: &[("image_fixture", "contained_span")],
            exclusion: "the clamped level and layer are in bounds. Entry::level_span returns either a strictly increasing interval ending at or before slice_size, or the entire positive slice. Entry::reach offsets that interval by the held layer base and visits exactly one layer. Legal held ranges fit in u64",
            test: "fiximga_witnesses",
            executable: refill_reach_proof,
            earlier_stop: None,
            stop_inputs: &[],
        },
        DomainProof {
            row: createinfo::FORWARD_MSAA_ROW,
            direction: Direction::PassesForAll,
            predicate: "image.create.msaa_spec",
            branch: "image.create.msaa_spec.constructed",
            source: "VkImageCreateInfo-samples-02257; image.create.msaa",
            premises: MSAA_SPEC_PREMISES,
            classes: &[("image_fixture", "admitted_shape")],
            exclusion: "the constructor is total: it copies the caller's geometry and the selected usage, flags and count, and its remaining fields are Vulkan constants. Validation and refusal occur before the constructor",
            test: "fiximga_witnesses",
            executable: msaa_spec_proof,
            earlier_stop: None,
            stop_inputs: &[],
        },
        DomainProof {
            row: DEVICE_LOCAL_ROW,
            direction: Direction::PassesForAll,
            predicate: "image.seal.memory.type",
            branch: "image.seal.memory.type.found",
            source: "VkMemoryRequirements.memoryTypeBits",
            premises: DEVICE_LOCAL_PREMISES,
            classes: &[("image_fixture", "internal_image")],
            // Vulkan Resource Creation requires a memoryTypeBits set bit for a
            // DEVICE_LOCAL type when the external handleTypes is zero.
            exclusion: "every allowed report has a compatible DEVICE_LOCAL bit; the search visits all reported indices",
            test: "fiximga_witnesses",
            executable: internal_image_type_proof,
            earlier_stop: None,
            stop_inputs: &[],
        },
        DomainProof {
            row: COMPRESSED_PATTERN_ROW,
            direction: Direction::PassesForAll,
            predicate: "image.seal.create.compressed.pattern",
            branch: "image.seal.create.compressed.pattern.compressed",
            source: "Vulkan format texel block size and actual resident cells",
            premises: COMPRESSED_PREMISES,
            classes: &[("image_fixture", "supported_compressed_format")],
            exclusion: "start_pattern selects compressed storage only when the same native format table resolves a compressed texel block",
            test: "fiximga_witnesses",
            executable: compressed_proof,
            earlier_stop: None,
            stop_inputs: &[],
        },
        DomainProof {
            row: FILL_RECORD_ROW,
            direction: Direction::PassesForAll,
            predicate: "image.seal.create.recording",
            branch: "image.seal.create.recording.ready",
            source: "Recorder::failed and Vulkan command-buffer recording state",
            premises: RECORDING_PREMISES,
            classes: &[("image_fixture", "native_input")],
            exclusion: "VkRecorder has no failed override, successful allocation returns a handle, and a begin error stops before cmd returns",
            test: "fiximga_witnesses",
            executable: recording_proof,
            earlier_stop: None,
            stop_inputs: &[],
        },
        DomainProof {
            row: REQUIREMENTS_ROW,
            direction: Direction::PassesForAll,
            predicate: "image.seal.memory.requirements",
            branch: "image.seal.memory.requirements.returned",
            source: "VkMemoryRequirements2 and VkMemoryDedicatedRequirements",
            premises: QUERY_PREMISES,
            classes: &[("image_fixture", "valid_created_image")],
            exclusion: "the Vulkan query fills its output structures and has no return status on this legal input domain",
            test: "fiximga_witnesses",
            executable: requirements_proof,
            earlier_stop: None,
            stop_inputs: &[],
        },
        DomainProof {
            row: ALIGN_ROW,
            direction: Direction::PassesForAll,
            predicate: "image.seal.memory.alignment",
            branch: "image.seal.memory.alignment.representable",
            source: "VkMemoryRequirements.alignment",
            premises: CARVE_PREMISES,
            classes: CARVE_CLASSES,
            exclusion: "block offsets are at most 2^53 and the highest power-of-two alignment is 2^63",
            test: "fiximga_witnesses",
            executable: bounded_carve_proof,
            earlier_stop: None,
            stop_inputs: &[],
        },
        DomainProof {
            row: EXTENT_ROW,
            direction: Direction::PassesForAll,
            predicate: "image.seal.memory.extent",
            branch: "image.seal.memory.extent.representable",
            source: "VkMemoryRequirements.size",
            premises: CARVE_PREMISES,
            classes: CARVE_CLASSES,
            exclusion: "rounded block offsets are at most 2^63 and requested bytes are at most 2^53",
            test: "fiximga_witnesses",
            executable: bounded_carve_proof,
            earlier_stop: None,
            stop_inputs: &[],
        },
    ]
}

pub(crate) fn cube_extent_domains() -> WitnessBatch {
    use createinfo::CubeLimits;
    let features = vk::FormatFeatureFlags::SAMPLED_IMAGE | vk::FormatFeatureFlags::COLOR_ATTACHMENT;
    let format = vk::Format::R8G8B8A8_UNORM;
    let ask = Request { format, volume: false, cube: true, width: 64, height: 64, depth: 1, levels: 2, layers: 6, target: false };
    let fits = CubeLimits { extent: 64, layers: 6, mips: 2 };
    let mut images = fixture();
    // A cube candidate is a square 2D image. The smaller reported side bounds
    // both dimensions, so side, array layers and mip count are the independent
    // comparisons. A report may limit any combination, or offer no such image.
    for (class, offer) in [
        ("limit_fit", Some(fits)),
        ("side_excess", Some(CubeLimits { extent: 63, ..fits })),
        ("layer_excess", Some(CubeLimits { layers: 5, ..fits })),
        ("mip_excess", Some(CubeLimits { mips: 1, ..fits })),
        ("side_excess", Some(CubeLimits { extent: 63, layers: 5, mips: 1 })),
        ("format_usage_unoffered", None),
    ] {
        images.active.cube_limits.clear();
        varied(&images.contents.ledger.diagnostics, CUBE_EXTENT_ROW, class,
            "legal square cube candidates versus the format and usage report's side, layer and mip limits");
        for required in [true, false] {
            let req = Request { cube: required, ..ask };
            let result = images.create_spec_with_offer(&req, features, |_| offer);
            let expected = createinfo::decide(&req, features, |_| offer);
            assert_eq!(result, expected);
            match (required, class, result) {
                (_, "limit_fit", Ok(spec)) => assert!(spec.cube_ok),
                (true, _, Err(name::IMAGE_CUBE_UNSUPPORTED)) => {}
                (false, _, Ok(spec)) => assert!(!spec.cube_ok),
                (_, _, other) => panic!("unexpected cube extent result: {other:?}"),
            }
        }
    }
    // A rectangular optional array never asks for the cube report.
    let req = Request { width: 32, cube: false, ..ask };
    let plain = images.create_spec_with_offer(&req, features, |_| panic!("rectangular images are not cube candidates")).unwrap();
    assert!(!plain.cube_ok);
    images.contents.ledger.diagnostics.what_if_visits().unwrap().take_sealed()
}

use super::super::fixm2a2_writers::{audit_rows, writer_case, writer_recorder, writer_recorder_for};

/// Every fixm2a2 writer batch with the exact inputs its decisions were made on.
pub(crate) fn fixm2a2_writer_batches() -> (Vec<WitnessBatch>, Vec<Input>) {
    use super::super::fixm2a2_writers::{creation_batch, depth_batch, sparse_batch};
    let (mut batches, mut inputs) = (Vec::new(), Vec::new());
    for (batch, expected) in [refill_writer_batch(), creation_batch(), depth_batch(), sparse_batch()] {
        batches.push(batch);
        inputs.extend(expected);
    }
    (batches, inputs)
}

fn refill_writer_batch() -> (WitnessBatch, Vec<Input>) {
    use super::super::issue::allwhy::writer_log::{Home, ImageVersion, Resource, Strength};
    use super::super::refill::{REFILL_HOME_ROW, REFILL_NEWER_ROW, REFILL_SYNC_ROW, Route};
    use super::super::tests::refill::Arn;

    let mut images = fixture();
    let base = REFILL_BASE;
    let levels = (1, 1);
    let layers = (0, 1);
    let held = refill_surface(vk::Format::R8G8B8A8_UNORM, 56);
    let (start, end) = held.cell_span(levels.0, layers.0).unwrap();
    let range = GuestRange { base: start, len: end - start };
    let len = held.slice.unwrap() as usize;
    let image = ImageVersion { incarnation: held.image.as_raw(), aspect: vk::ImageAspectFlags::COLOR.as_raw(), mip: 0, layer: 0, home: Home::Resident };
    hold_refill_surface(&mut images, held, levels.0);
    let caps = TransferCaps::default();
    let read = |images: &NativeImages<Diagnostics>, arena: &dyn Arena, rec: &dyn Recorder| {
        images.refill_plan_at(arena, base, levels, layers, caps, &|| true, false, Some(rec))
    };
    let mut cases = 0;

    let recorder = writer_recorder(range, None);
    let arena = Arn::new(base, len);
    arena.record_device_write(range);
    writer_case(&images.contents.ledger.diagnostics, REFILL_NEWER_ROW, "arena_covers_after_image");
    assert_eq!(read(&images, &arena, &recorder).unwrap().unwrap().cells[0].route, Route::Device);
    cases += 1;

    let stamp = super::super::issue::arena::write_stamp();
    images.contents.ledger.latest_layer.insert((base, 0), stamp);
    writer_case(&images.contents.ledger.diagnostics, REFILL_NEWER_ROW, "arena_not_newer");
    assert_eq!(read(&images, &arena, &recorder).unwrap().unwrap().cells[0].route, Route::Device);
    writer_case(&images.contents.ledger.diagnostics, REFILL_HOME_ROW, "arena_device_written");
    assert_eq!(read(&images, &arena, &recorder).unwrap().unwrap().cells[0].route, Route::Device);
    cases += 2;

    // A host-visible arena placement can supply a native buffer with no
    // device-written interval. The CPU route still needs readable host bytes.
    let cpu = OneRun { base, bytes: vec![0; len], save_holes: Vec::new() };
    writer_case(&images.contents.ledger.diagnostics, REFILL_HOME_ROW, "arena_host_visible");
    assert_eq!(read(&images, &cpu, &recorder).unwrap().unwrap().cells[0].route, Route::Cpu);
    cases += 1;

    // An ambiguous or unrecorded writer is a named refusal of the attribution, never a witness.
    let ambiguous = writer_recorder(range, Some(Strength::May));
    writer_case(&images.contents.ledger.diagnostics, REFILL_HOME_ROW, "arena_device_written");
    assert_eq!(read(&images, &arena, &ambiguous).unwrap().unwrap().cells[0].route, Route::Device);
    let unknown = writer_recorder(GuestRange { base: end, len: range.len }, None);
    assert_eq!(read(&images, &arena, &unknown).unwrap().unwrap().cells[0].route, Route::Device);

    // The cell's bytes can also come from the held image's own resident version of the cell. The log is asked for that kind too:
    // with only the image's writer recorded (the arena buffer has none), both decisions are witnessed on that writer.
    let cell_image = ImageVersion { mip: levels.0, ..image };
    let resident = writer_recorder_for(range, Resource::Image(cell_image), None);
    writer_case(&images.contents.ledger.diagnostics, REFILL_NEWER_ROW, "arena_not_newer");
    assert_eq!(read(&images, &arena, &resident).unwrap().unwrap().cells[0].route, Route::Device);
    writer_case(&images.contents.ledger.diagnostics, REFILL_HOME_ROW, "arena_device_written");
    assert_eq!(read(&images, &arena, &resident).unwrap().unwrap().cells[0].route, Route::Device);
    cases += 2;

    // The sync a layer owes: nothing when the arena holds the newest bytes, the layer when the image does, a refusal
    // when the order of the two homes cannot be proven. The writer is the held image's own recorded write.
    // A one-level image: its resident version is named by one (incarnation, aspect, mip, layer).
    let one_level = || {
        let layout = NativeLayout::for_game(&SurfaceDesc {
            sw_mode: 27, format: 56, width: 512, height: 512, levels: 1, slices: 2, linear_pitch: None,
        }).unwrap();
        super::super::tests::refill::entry(REFILL_BASE, layout, vk::Format::R8G8B8A8_UNORM, Made::Texture, 1, 2)
    };
    let len = one_level().slice.unwrap() as usize;
    let layer_range = GuestRange { base: REFILL_BASE, len: len as u64 };
    let held_again = |filled: (u32, u32), recorded: bool, proven: bool| {
        let mut entry = one_level();
        entry.filled = filled;
        let mut images = fixture();
        hold_refill_surface(&mut images, entry, 0);
        if recorded {
            images.contents.ledger.latest_layer.insert((base, 0), super::super::issue::arena::write_stamp());
            images.contents.ledger.recorded.insert((base, 0, 0));
        }
        if proven {
            // A command wrote every texel of the layer.
            images.contents.ledger.cover.insert((base, 0, 0),
                super::super::cover::Cover::of_rect((0, 0, 512, 512), (512, 512)).unwrap());
        }
        images
    };
    let recorder = writer_recorder_for(layer_range, Resource::Image(image), None);
    // An arena that keeps write stamps and holds no device write: the order of the two homes is provable.
    let cpu = Arn::new(base, len);
    let sync = |images: &NativeImages<Diagnostics>, class: &'static str| {
        writer_case(&images.contents.ledger.diagnostics, REFILL_SYNC_ROW, class);
        images.refill_plan_at(&cpu, base, (0, 0), layers, caps, &|| true, false, Some(&recorder))
    };
    let mut current = held_again((0, 0), false, false);
    assert_eq!(current.guest_sync_refusal_of(&cpu, layer_range), None);
    assert!(!current.guest_sync_owed_of(&cpu, layer_range));
    assert!(sync(&current, "sync_current").unwrap().unwrap().sync.is_empty());
    let mut owed = held_again((0, 0), true, true);
    assert_eq!(owed.guest_sync_refusal_of(&cpu, layer_range), None);
    assert!(owed.guest_sync_owed_of(&cpu, layer_range));
    assert_eq!(sync(&owed, "sync_owed").unwrap().unwrap().sync, [layer_range]);
    let mut refused = held_again((5, 4), true, false);
    assert!(refused.guest_sync_refusal_of(&cpu, layer_range).is_some());
    assert!(sync(&refused, "sync_refused").is_err());
    cases += 3;
    // The syncing stores' own diagnostics hold the witnesses of the three cases.
    let mut batch = WitnessBatch::default();
    let mut inputs = Vec::new();
    for store in [&current, &owed, &refused] {
        store.contents.ledger.diagnostics.what_if(|visits| {
            inputs.extend(std::mem::take(&mut visits.writer_fixture_inputs));
            batch.append(visits.take_sealed());
        });
    }
    images.contents.ledger.diagnostics.what_if(|visits| {
        inputs.extend(std::mem::take(&mut visits.writer_fixture_inputs));
        batch.append(visits.take_sealed());
    });
    assert_eq!(inputs.len(), cases);
    // The held surfaces own no device image: let the stores go without a device.
    for store in [&mut current, &mut owed, &mut refused, &mut images] {
        store.active.surfaces.clear();
    }
    (batch, inputs)
}

#[test]
fn fixm2a2_refill_writer_batch() {
    use super::super::refill::{REFILL_HOME_ROW, REFILL_NEWER_ROW, REFILL_SYNC_ROW};
    let (batch, expected) = refill_writer_batch();
    audit_rows(batch, expected, &[REFILL_NEWER_ROW, REFILL_HOME_ROW, REFILL_SYNC_ROW]);
}
