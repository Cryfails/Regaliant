use super::*;
use crate::gpu::native_frame::images::{tests::depthslice7 as fixture, wifimg_fixture::{DeviceBytes, recorder}};
use crate::gpu::native_frame::issue::seam::fakes::{HoleList, NoteRecorder, OneRun};
use crate::gpu::vk::test_failure::{Call, with_failures};

fn native_predicates(witness: &mut wi::Witnesses) {
    let base = 0x10000;
    let desc = detile::SurfaceDesc { sw_mode: 24, format: 22, width: 9, height: 9,
        levels: 1, slices: 3, linear_pitch: None };
    let layout = NativeLayout::for_game_msaa(&desc, 4).unwrap();
    let plane = depth_layout::PlaneLayout::from_native(base, desc, &layout, 4);
    let ms = layout.msaa.as_deref().unwrap();
    let bytes = vec![0u8; layout.slice_size as usize];
    let range = plane.layer_range(0).unwrap();
    let images = NativeImages::<WithImageWhatIf<NoDiag>>::with_diagnostics();
    let diag = &images.contents.ledger.diagnostics;
    diag.what_if(w::Visits::staging_fixture);
    let regs = fixture::target_regs(2, 3, false, 24);
    let mut target = depth_target_spec(&regs).unwrap();
    target.compressed = true;
    let meta = MetaBind { base: 0x1000000, size: depth_layout::htile_stride(&target, true)
            .map(|stride| stride * u64::from(target.layers)),
        pipe_aligned: true, kind: MetaKind::Htile {
            depth_bits: 0x3f000000, stencil_clear: 0, tile_stencil_disabled: true,
        } };
    let meta_plane = depth_layout::DepthLayout::for_target(&target, Some(&meta), None).unwrap().depth;
    diag.what_if(|v| {
        for layer in [0, 1, 2, 3, u32::MAX] {
            assert_eq!(plane.layer_range(layer).is_some(), layer < 3);
            plane_range(v, plane, layer);
        }
        assert!(!metadata_route(v, plane, 1));
        assert!(metadata_route(v, meta_plane, 1));
        let word = metaclear::htile_word(0.5, true);
        for (encoded, known_clear) in [(word | 0xf, None), (word, Some((word, 0x3f000000))),
            (word, None), (word | 0x1000, None)] {
            let source = sparse::depth_remap::classify_tile(encoded, DsPlane::Depth, true, known_clear);
            metadata_source(v, source);
        }
    });
    for empty in [false, true] {
        let arena = OneRun { base, bytes: bytes.clone(),
            save_holes: if empty { vec![(range, "target_depth".into())] } else { Vec::new() } };
        assert_eq!(images.raw_source_check(&arena, range).is_ok(), !empty);
    }
    let mut wide = ms.clone();
    wide.width = 65_537;
    wide.height = 65_536;
    assert!(stage_geometry(diag, ms, 4, DsPlane::Depth, 0).is_ok());
    assert!(stage_geometry(diag, &wide, 4, DsPlane::Depth, 0).is_err());
    for samples in [1, ms.frags, ms.frags + 1] {
        assert_eq!(stage_words(diag, ms, samples, 0, layout.slice_size, DsPlane::Depth).is_ok(), samples <= ms.frags);
    }
    let region = Rectangle { plane: DsPlane::Depth, layer: 0, level: 0, rect: rect(9, 9) };
    for raw in [&bytes[..], &bytes[..3]] {
        assert_eq!(stage_rect(diag, &layout, plane.range(), base, raw, region, 4, &mut Vec::new()).is_ok(), raw.len() > 3);
    }
    for offset in [4, u64::MAX - 120, u64::MAX - 119] {
        assert_eq!(staging_end(diag, offset, 120).is_ok(), offset <= u64::MAX - 120);
        assert_eq!(source_address(diag, 120, offset).is_ok(), offset <= u64::MAX - 120);
    }
    for len in [0, 1024, isize::MAX as u64 + 4096] {
        assert_eq!(raw_bytes(diag, len, DsPlane::Depth).is_ok(), len <= 1024);
    }
    // Every additional queue capability is immaterial to the COMPUTE bit.
    for other in [vk::QueueFlags::empty(), vk::QueueFlags::GRAPHICS,
        vk::QueueFlags::TRANSFER, vk::QueueFlags::from_raw(u32::MAX & !vk::QueueFlags::COMPUTE.as_raw())] {
        assert!(!compute_queue(diag, other, 0));
        assert!(compute_queue(diag, other | vk::QueueFlags::COMPUTE, 0));
    }
    assert!(command_state(diag, &mut NoteRecorder::default()).is_err());

    let job = Samples { plane: DsPlane::Depth, layer: 0, rect: rect(4, 4), offset: 0, stride: 16, mask: None };
    assert!(no_jobs(diag, &[]));
    assert!(!no_jobs(diag, &[job]));
    let mut interior = vec![0u8; 514];
    interior[438..440].copy_from_slice(&0x786du16.to_le_bytes());
    for exact in [false, true] {
        let mut report = crate::gpu::offer::Report::nothing();
        if exact {
            report.api_version = vk::API_VERSION_1_1;
            report.extensions.insert("VK_KHR_maintenance8".into());
            report.features.maintenance8 = true;
        }
        let cache = Pipelines {
            offer: Offer::enabled(&report, true), layout: vk::PipelineLayout::null(), pipes: HashMap::new(),
            uint_limits: vk::ImageFormatProperties { sample_counts: vk::SampleCountFlags::TYPE_4, ..Default::default() },
        };
        diag.what_if(|v| {
            for offset in [0, 36, 37, u64::MAX - 1] {
                assert_eq!(sample_offset(v, &[0; 100], Samples { offset, ..job }, 4).is_ok(), offset <= 36);
            }
            for data in [&[255, 255][..], &interior] {
                let output = output_with_evidence(v, &cache, vk::Format::D16_UNORM, 4, DsPlane::Depth, 0, data);
                assert_eq!(output.is_ok(), data.len() == 2 || exact);
            }
        });
        if exact {
            let output = cache.output_for(vk::Format::D16_UNORM, 4, DsPlane::Depth, Some(&interior)).unwrap();
            assert_eq!(output, Output::Uint16);
            let pattern = msaa::depth_pattern(4, &msaa::Locations::Standard).unwrap();
            let moves = sparse::depth_remap::DepthMoves::default();
            let limits = vk::Extent3D { width: 4, height: 8, depth: 1 };
            let caps = || vk::PhysicalDeviceLimits { max_framebuffer_width: 8, max_framebuffer_height: 16,
                max_viewport_dimensions: [8, 8], ..Default::default() };
            for (width, height, admitted) in [(4, 8, true), (5, 8, false), (4, 9, false)] {
                let planned = Draws { job: Samples { rect: rect(width, height), ..job }, view: vk::ImageView::null(),
                    output, pipes: Vec::new() };
                assert_eq!(uint_scratch_extent(diag, &moves, limits, caps, pattern, &[planned]).is_ok(), admitted);
            }
            assert!(uint_scratch_extent(diag, &moves, limits, || panic!("no integer jobs"),
                pattern, &[]).unwrap().is_none());
        }
    }
    // Use the same ledger mutation as restore_saved_depth, including the untouched stencil and layer.
    let regs = fixture::target_regs(2, 3, true, 24);
    let t = depth_target_spec(&regs).unwrap();
    let p = fixture::plan(t, fixture::proof(&t, &regs));
    let mut contents = depth_layout::DepthContents::initial(&p, true, true).unwrap();
    publish_restored(diag, &mut contents, &[]);
    assert!(contents.missing(DsPlane::Depth, (0, 2)));
    publish_restored(diag, &mut contents, &[(0, vk::ImageAspectFlags::DEPTH)]);
    assert!(!contents.missing(DsPlane::Depth, (0, 1)));
    assert!(contents.missing(DsPlane::Depth, (1, 1)));
    assert!(contents.missing(DsPlane::Stencil, (0, 1)));
    assert!(held_pipelines(diag, &OnceLock::new(), base).is_err());
    witness.producer(diag);
}

// Signal the recorder's queue and held location facts. Missing utility command
// buffers are observed at the actual record preflight before any Vulkan command.
struct RecorderInput {
    family: vk::QueueFlags,
    pattern: Option<Held>,
}
impl Recorder for RecorderInput {
    fn cmd(&mut self) -> vk::CommandBuffer { vk::CommandBuffer::null() }
    fn buffer_use(&mut self, _: BufRef, _: Use) {}
    fn image_use(&mut self, _: vk::Image, _: vk::ImageAspectFlags, _: Use) {}
    fn graphics_queue(&self) -> bool { self.family.contains(vk::QueueFlags::GRAPHICS) }
    fn depth_image_initial(&self, _: vk::Image) -> Option<Held> { self.pattern }
    fn cp_write(&mut self, _: BufRef, _: &[u32]) -> Result<(), &'static str> { unreachable!() }
    fn cp_copy(&mut self, _: BufRef, _: BufRef) -> Result<(), &'static str> { unreachable!() }
    fn cp_fill(&mut self, _: BufRef, _: u32) -> Result<(), &'static str> { unreachable!() }
    fn read_back(&mut self, _: BufRef, _: &mut [u8]) -> Result<(), &'static str> { unreachable!() }
}

const DEVICE_ROWS: &[w::Rule] = &[
    wi::DEPTH_PATTERN, wi::HELD_SAMPLE_PIPELINE, wi::HELD_IMAGE,
    wi::RECORD_HELD_SAMPLES, wi::RECORD_DEVICE_DRAWS, wi::GRAPHICS_QUEUE, wi::NO_JOBS, wi::CMD_STATE,
];

fn native_device(witness: &mut wi::Witnesses) {
    let c = ctx();
    let counts = msaaimg::sample_counts(vk::Format::D32_SFLOAT_S8_UINT, msaaimg::usage_ms(true, false, false), vk::ImageCreateFlags::empty());
    let Some(samples) = [4u32, 2, 8].into_iter().find(|&n| counts.contains(vk::SampleCountFlags::from_raw(n))) else {
        for &rule in DEVICE_ROWS { witness.residual(rule, "d32_sfloat_s8_uint_multisample_transfer_attachment_offer_unavailable"); }
        return;
    };
    if !c.device_addresses || c.limits.standard_sample_locations == vk::FALSE {
        for &rule in DEVICE_ROWS { witness.residual(rule, "vulkan_addressing_or_standard_depth_sample_locations_unavailable"); }
        return;
    }
    prepare();
    let diag = WithImageWhatIf::<NoDiag>::default();
    let Ok(cache) = held_pipelines(&diag, &PIPELINES, 0) else {
        for &rule in DEVICE_ROWS { witness.residual(rule, "depth_restore_vulkan_pipelines_unavailable"); }
        return;
    };
    let regs = fixture::target_regs(samples.trailing_zeros(), 3, true, 24);
    let t = depth_target_spec(&regs).unwrap();
    let base = t.base;
    let layout = fixture::proof(&t, &regs);
    let plan = fixture::plan(t, layout);
    let host = fixture::sample_arena(layout, samples);
    let pattern = msaa::depth_pattern(samples, &msaa::Locations::Standard).unwrap();
    let mut rec = recorder();
    assert!(command_state(&diag, &mut rec).is_ok());
    witness.producer(&diag);
    let mut holes = HoleList::default();

    let mut images = NativeImages::<WithImageWhatIf<NoDiag>>::with_diagnostics();
    images.depth_bindings.depth_pattern = Some((pattern, false));
    images.create(&mut Io { arena: &host, rec: &mut rec, holes: &mut holes }, plan).unwrap();
    assert!(!images.active.surfaces[&base].created_holes, "{:?}", images.active.surfaces[&base].pending);
    let job = Samples { plane: DsPlane::Depth, layer: 0, rect: rect(2, 2), offset: 0, stride: 16, mask: None };
    let mut bytes = vec![0u8; (16 * samples) as usize];
    for texel in bytes.chunks_exact_mut(4) {
        texel.copy_from_slice(&0.5f32.to_le_bytes());
    }
    {
        let mut io = Io { arena: &host, rec: &mut rec, holes: &mut holes };
        assert_eq!(images.restore_samples_to_held(&mut io, base, &[], &[]), Ok(()));
        assert_eq!(images.restore_samples_to_held(&mut io, base + 0x100, &bytes, &[job]), Err(name::IMAGE_MSAA_DEPTH));
        let staged = images.transfers.staging.len();
        let result = with_failures(&[Call::HostBuffer(vk::BufferUsageFlags::STORAGE_BUFFER)], || {
            images.restore_samples_to_held(&mut io, base, &bytes, &[job])
        });
        assert_eq!(result, Err(name::IMAGE_UPLOAD));
        assert_eq!(images.transfers.staging.len(), staged);
        wi::assert_attempt(&images.contents.ledger.diagnostics, wi::MSAA_STAGE, false, Some(bytes.len() as u64), Some(name::IMAGE_UPLOAD));
        images.restore_samples_to_held(&mut io, base, &bytes, &[job]).unwrap();
        wi::assert_attempt(&images.contents.ledger.diagnostics, wi::MSAA_STAGE, true, Some(bytes.len() as u64), None);
    }
    let entry = &images.active.surfaces[&base];
    let wrong = msaa::depth_pattern(if samples == 2 { 4 } else { 2 }, &msaa::Locations::Standard).unwrap();
    let diag = &images.contents.ledger.diagnostics;
    assert_eq!(depth_pattern(diag, wi::DEPTH_PATTERN, 0, entry, &rec, Some(wrong), base), Err(name::IMAGE_DEPTH_LOCATIONS));
    let mut missing = RecorderInput { family: vk::QueueFlags::GRAPHICS, pattern: None };
    {
        let mut io = Io { arena: &host, rec: &mut missing, holes: &mut holes };
        assert_eq!(images.restore_samples_to_held(&mut io, base, &bytes, &[job]), Err(name::IMAGE_DEPTH_LOCATIONS));
    }
    missing.family = vk::QueueFlags::TRANSFER;
    {
        let mut io = Io { arena: &host, rec: &mut missing, holes: &mut holes };
        assert_eq!(images.restore_samples_to_held(&mut io, base, &bytes, &[job]), Err(GRAPHICS_QUEUE));
    }
    missing.family = vk::QueueFlags::GRAPHICS;
    missing.pattern = Some(pattern);
    {
        let mut io = Io { arena: &host, rec: &mut missing, holes: &mut holes };
        assert_eq!(images.restore_samples_to_held(&mut io, base, &bytes, &[job]), Err(GRAPHICS_QUEUE));
    }
    {
        let e = images.active.surfaces.get_mut(&base).unwrap();
        let draws = [draws_with(e, base, job, cache, Some(&bytes), |_, _| {}).unwrap()];
        let mut helper = NativeImages::<WithImageWhatIf<NoDiag>>::with_diagnostics();
        // No command buffer is supplied. record() refuses before it can use an address.
        assert_eq!(helper.record_device_draws(&mut missing, e, cache, pattern, 0, &draws), Err(GRAPHICS_QUEUE));
        witness.producer(&helper.contents.ledger.diagnostics);
    }
    rec.settle().unwrap();
    witness.producer(&images.contents.ledger.diagnostics);

    if gpudetile::available() && c.queue_family_properties[c.queue_family as usize].queue_flags.contains(vk::QueueFlags::COMPUTE) {
        device_restore_attempts(witness, &regs, layout, pattern);
    } else {
        witness.residual(wi::RECORD_DEVICE_DRAWS, "vulkan_compute_queue_or_addressed_detile_pipeline_unavailable");
    }
}

fn device_restore_attempts(witness: &mut wi::Witnesses, regs: &Regs, layout: depth_layout::DepthLayout, pattern: Held) {
    for (failure, expected) in [
        (Some(Call::AddressedBuffer(vk::BufferUsageFlags::STORAGE_BUFFER)), Some(name::IMAGE_UPLOAD)),
        (Some(Call::DetilePipeline), Some(name::IMAGE_GPU_DETILE_UNAVAILABLE)),
        (None, None),
    ] {
        let mut rec = recorder();
        let arena = DeviceBytes::filled(&mut rec, layout.stencil.unwrap().range(), 0x31313131);
        let mut holes = HoleList::default();
        let mut images = NativeImages::<WithImageWhatIf<NoDiag>>::with_diagnostics();
        images.contents.ledger.diagnostics.what_if(w::Visits::staging_fixture);
        images.depth_bindings.depth_pattern = Some((pattern, false));
        let t = depth_target_spec(regs).unwrap();
        let base = t.base;
        with_failures(failure.as_slice(), || {
            images.create(&mut Io { arena: &arena, rec: &mut rec, holes: &mut holes }, fixture::plan(t, layout))
        }).unwrap();
        rec.settle().unwrap();
        let entry = &images.active.surfaces[&base];
        assert_eq!(entry.stencil_hole, expected.is_some(), "{:?}", entry.pending);
        if let Some(reason) = expected {
            assert!(entry.pending.iter().any(|why| why == reason), "{:?}", entry.pending);
        }

        let diag = &images.contents.ledger.diagnostics;
        let allocation_error = expected.filter(|&why| why == name::IMAGE_UPLOAD);
        let allocation = wi::observations(diag, wi::DEVICE_BUFFER_ALLOCATION);
        assert!(matches!(allocation.as_slice(), [(Outcome::Assumed { pass, .. }, Some(bytes), reason)]
            if *pass == allocation_error.is_none() && *bytes > 0 && *reason == allocation_error), "{allocation:?}");
        if allocation_error.is_none() {
            let detile = wi::observations(diag, wi::DETILE_RECORD);
            assert!(matches!(detile.as_slice(), [(Outcome::Assumed { pass, .. }, Some(jobs), reason)]
                if *pass == expected.is_none() && *jobs > 0 && *reason == expected), "{detile:?}");
        }
        let draws = wi::outcomes(diag, wi::RECORD_DEVICE_DRAWS);
        assert_eq!(draws.iter().any(|o| matches!(o, Outcome::Assumed { pass: true, .. })), expected.is_none(), "{draws:?}");
        witness.producer(diag);
    }
}

pub(in crate::gpu::native_frame) fn wifimg_depth_witnesses(witness: &mut wi::Witnesses) {
    native_predicates(witness);
    if crate::gpu::vk::try_ctx().is_some() {
        native_device(witness);
    } else {
        for &rule in DEVICE_ROWS { witness.residual(rule, "vulkan_device_initialization_unavailable"); }
    }
}
