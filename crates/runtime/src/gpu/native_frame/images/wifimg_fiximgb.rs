use super::*;
use crate::gpu::native_frame::images::{
    tests::{depthslice7 as db, refill::entry},
    wifimg_fixture::{DeviceBytes, recorder},
};
use crate::gpu::native_frame::issue::seam::fakes::{HoleList, NoteRecorder, OneRun};
use crate::gpu::vk::test_failure::{Call, with_failures};
use crate::seal_audit::{Direction, DomainProof};
use rdna::seal::{Input, InputKind, Occurrence, On, Provenance, RowKey, Run, WitnessBatch};

fn evaluation<'b>(
    batch: &'b mut WitnessBatch,
    row: RowKey<'static>,
    class: &'static str,
    kind: InputKind,
) -> Evaluation<'b, On> {
    evaluation_in(batch, row, class, kind, "depth and stencil restoration")
}

fn evaluation_in<'b>(
    batch: &'b mut WitnessBatch,
    row: RowKey<'static>,
    class: &'static str,
    kind: InputKind,
    specialization: &'static str,
) -> Evaluation<'b, On> {
    Evaluation::begin(batch, || Input {
        row,
        scenario: "image_fixture",
        class,
        occurrence: Occurrence {
            command: 0,
            version: 0,
            generation: 0,
        },
        run: Run::Fixture,
        provenance: match kind {
            InputKind::Varied => Provenance::Varied {
                domain: row.prerequisite,
                representative: class,
                preserved: "other operands held fixed",
            },
            InputKind::Premise => Provenance::Premise {
                missing: row.prerequisite,
                preserved: "native consumer and other prerequisites",
            },
            _ => unreachable!("fiximgb fixture must supply its prescribed operands"),
        },
        device_offer: 0,
        specialization,
    })
}

fn varied<'b>(
    batch: &'b mut WitnessBatch,
    row: RowKey<'static>,
    class: &'static str,
) -> Evaluation<'b, On> {
    evaluation(batch, row, class, InputKind::Varied)
}

fn premise<'b>(
    batch: &'b mut WitnessBatch,
    row: RowKey<'static>,
    class: &'static str,
) -> Evaluation<'b, On> {
    evaluation(batch, row, class, InputKind::Premise)
}

fn raw_db_fields(batch: &mut WitnessBatch) {
    use depth_layout::{RAW_MIPS, RAW_SAMPLES, RAW_SWIZZLE};
    let (_, layout) = db_layout(4);
    // DB_Z_INFO / DB_STENCIL_INFO use the same five-bit address mode.
    // The low 32 cases are exhaustive and all larger numbers reach the same
    // outside-mask return. Gfx10ZSwModeMask defines the two Z modes.
    let off = &mut Evaluation::<SealOff>::off();
    for (
        which,
        [
            z64,
            var,
            non_z,
            reserved,
            one,
            zero,
            multiple,
            two,
            four,
            eight,
            unsupported,
        ],
    ) in [
        (
            DsPlane::Depth,
            [
                "depth_z64",
                "depth_var",
                "depth_non_z",
                "depth_reserved",
                "depth_one",
                "depth_zero",
                "depth_multiple",
                "depth_2",
                "depth_4",
                "depth_8",
                "depth_unsupported",
            ],
        ),
        (
            DsPlane::Stencil,
            [
                "stencil_z64",
                "stencil_var",
                "stencil_non_z",
                "stencil_reserved",
                "stencil_one",
                "stencil_zero",
                "stencil_multiple",
                "stencil_2",
                "stencil_4",
                "stencil_8",
                "stencil_unsupported",
            ],
        ),
    ] {
        let plane = layout.plane(which).unwrap();
        let slot = which.seal_slot();
        for mode in (0..=32).chain([u32::MAX]) {
            let class = match mode {
                24 => z64,
                28 => var,
                0 | 1 | 2 | 5 | 6 | 9 | 10 | 17 | 18 | 21 | 22 | 25 | 26 | 27 | 31 => non_z,
                _ => reserved,
            };
            let candidate = plane.with_raw_db_fixture(1, 4, mode);
            let answer = candidate.take_plane_swizzle(&mut evaluation_in(
                batch,
                RAW_SWIZZLE,
                class,
                InputKind::Varied,
                slot,
            ));
            assert_eq!(answer, candidate.take_plane_swizzle(off));
            assert_eq!(answer.is_ok(), mode == 24);
        }
        for levels in (0..=16).chain([u32::MAX]) {
            let class = match levels {
                0 => zero,
                1 => one,
                _ => multiple,
            };
            let candidate = plane.with_raw_db_fixture(levels, 4, 24);
            let answer = candidate.take_plane_mips(&mut evaluation_in(
                batch,
                RAW_MIPS,
                class,
                InputKind::Varied,
                slot,
            ));
            assert_eq!(answer, candidate.take_plane_mips(off));
            assert_eq!(answer.is_ok(), levels == 1);
        }
        for samples in (0..=128).chain([u32::MAX]) {
            let class = match samples {
                2 => two,
                4 => four,
                8 => eight,
                _ => unsupported,
            };
            let candidate = plane.with_raw_db_fixture(1, samples, 24);
            let answer = candidate.take_plane_samples(&mut evaluation_in(
                batch,
                RAW_SAMPLES,
                class,
                InputKind::Varied,
                slot,
            ));
            assert_eq!(answer, candidate.take_plane_samples(off));
            assert_eq!(answer.is_ok(), matches!(samples, 2 | 4 | 8));
        }
    }
    for (_, _, input) in batch.events() {
        let slot = if input.class.starts_with("depth_") {
            DsPlane::Depth
        } else {
            DsPlane::Stencil
        };
        assert_eq!(input.specialization, slot.seal_slot());
    }
}

fn db_layout(samples: u32) -> (TargetSpec, DepthLayout) {
    let regs = db::target_regs(samples.trailing_zeros(), 3, true, 24);
    let target = depth_target_spec(&regs).unwrap();
    let layout = db::proof(&target, &regs);
    (target, layout)
}

fn tiled_db_layout(
    mut target: TargetSpec,
    plain: DepthLayout,
    tiled_stencil: bool,
) -> (TargetSpec, DepthLayout) {
    target.compressed = true;
    target.stencil_tiled = tiled_stencil;
    let meta = MetaBind {
        base: 0x100_0000,
        size: depth_layout::htile_stride(&target, true).map(|size| size * u64::from(target.layers)),
        pipe_aligned: true,
        kind: MetaKind::Htile {
            depth_bits: 0,
            stencil_clear: 0,
            tile_stencil_disabled: !tiled_stencil,
        },
    };
    let proof = DepthLayout::for_target(
        &target,
        Some(&meta),
        plain.stencil.map(|plane| plane.range()),
    )
    .unwrap();
    (target, proof)
}

fn sample_job() -> Samples {
    Samples {
        plane: DsPlane::Depth,
        layer: 0,
        rect: rect(9, 9),
        offset: 0,
        stride: 16,
        mask: None,
    }
}

fn cache() -> Pipelines {
    Pipelines {
        offer: Offer::enabled(&crate::gpu::offer::Report::nothing(), false),
        layout: vk::PipelineLayout::null(),
        pipes: HashMap::new(),
        uint_limits: vk::ImageFormatProperties {
            sample_counts: vk::SampleCountFlags::TYPE_4,
            ..Default::default()
        },
    }
}

fn depth_entry(target: TargetSpec, layout: DepthLayout) -> Entry {
    let plan = db::plan(target, layout);
    let mut entry = entry(
        plan.base,
        plan.layout.clone().unwrap(),
        plan.format,
        Made::Depth,
        1,
        plan.layers,
    );
    entry.depth_layout = Some(layout);
    let depth = layout.depth.range();
    let stencil = layout.stencil.unwrap().range();
    entry.range = Some((depth.base, depth.len));
    entry.stencil = Some((stencil.base, stencil.len));
    entry.depth_contents = depth_layout::DepthContents::initial(&plan, true, true);
    entry.aspect = vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL;
    entry.samples = plan.samples;
    entry.stencil_tiled = target.stencil_tiled;
    entry
}

fn layout_and_routes(batch: &mut WitnessBatch) {
    let (target, plain) = db_layout(4);
    for (samples, class) in [
        (1, "single"),
        (2, "multisample"),
        (4, "multisample"),
        (8, "multisample"),
    ] {
        assert_eq!(
            take_restore_route(&mut varied(batch, SEAL_ROUTE, class), samples),
            samples == 1
        );
    }
    for (layer, class) in [
        (0, "inside"),
        (target.layers - 1, "inside"),
        (target.layers, "outside"),
        (u32::MAX, "outside"),
    ] {
        let result = plain
            .depth
            .take_layer_range(&mut varied(batch, SEAL_PLANE_RANGE, class), layer);
        assert_eq!(result, plain.depth.layer_range(layer));
        assert_eq!(result.is_some(), layer < target.layers);
    }
    let metadata = tiled_db_layout(target, plain, false).1;
    assert!(take_metadata_route(
        &mut varied(batch, SEAL_METADATA_ROUTE, "nonplain_htile"),
        metadata.depth
    ));
    assert!(!take_metadata_route(
        &mut Evaluation::<SealOff>::off(),
        plain.depth
    ));

    let no_stencil = DepthLayout {
        stencil: None,
        ..plain
    };
    assert!(
        plain
            .take_stencil_rebind(
                &mut premise(batch, depth_layout::DEPTH_REBIND_ROW, "stencil_match"),
                plain
            )
            .is_ok()
    );
    assert!(
        no_stencil
            .take_stencil_rebind(
                &mut premise(batch, depth_layout::DEPTH_REBIND_ROW, "stencil_absent"),
                no_stencil
            )
            .is_ok()
    );
    assert_eq!(
        plain.take_stencil_rebind(
            &mut premise(batch, depth_layout::DEPTH_REBIND_ROW, "stencil_unpaired"),
            no_stencil
        ),
        Err(name::TARGET_STENCIL_LAYOUT_CHANGED)
    );
    let (_, different_samples) = db_layout(2);
    assert_eq!(
        plain.take_stencil_rebind(
            &mut premise(batch, depth_layout::DEPTH_REBIND_ROW, "stencil_changed"),
            different_samples
        ),
        Err(name::TARGET_STENCIL_LAYOUT_CHANGED)
    );
    assert!(
        plain
            .take_depth_rebind(
                &mut premise(batch, depth_layout::DEPTH_REBIND_ROW, "depth_match"),
                plain
            )
            .is_ok()
    );
    let changed_depth = DepthLayout {
        depth: different_samples.depth,
        ..plain
    };
    assert_eq!(
        plain.check_rebind_with(changed_depth, &NoDiag::default()),
        Err(name::TARGET_DEPTH_LAYOUT_CHANGED)
    );
    assert_eq!(
        plain.take_depth_rebind(
            &mut premise(batch, depth_layout::DEPTH_REBIND_ROW, "depth_changed"),
            changed_depth
        ),
        Err(name::TARGET_DEPTH_LAYOUT_CHANGED)
    );
}

fn staging_geometry(batch: &mut WitnessBatch) {
    let desc = detile::SurfaceDesc {
        sw_mode: 24,
        format: 22,
        width: 9,
        height: 9,
        levels: 1,
        slices: 2,
        linear_pitch: None,
    };
    let layout = NativeLayout::for_game_msaa(&desc, 4).unwrap();
    let ms = layout.msaa.as_deref().unwrap();
    let base = 0x10000;
    let bytes = vec![0u8; layout.slice_size as usize];
    let job = sample_job();
    let region = Rectangle {
        plane: job.plane,
        layer: job.layer,
        level: 0,
        rect: job.rect,
    };
    assert!(
        take_stage_geometry(
            &mut varied(batch, SEAL_GEOMETRY, "stride_and_total_fit"),
            ms,
            4,
            job.plane
        )
        .is_ok()
    );
    let wide_desc = detile::SurfaceDesc {
        width: 16_384,
        height: 16_384,
        ..desc
    };
    let wide_layout = NativeLayout::for_game_msaa(&wide_desc, 8).unwrap();
    let wide = wide_layout.msaa.as_deref().unwrap();
    assert_eq!(
        msaaimg::plane_stride(wide.width, wide.height, wide.elem_log2),
        1 << 30
    );
    assert!(
        take_stage_geometry(
            &mut varied(batch, SEAL_GEOMETRY, "total_overflows"),
            wide,
            8,
            job.plane
        )
        .is_err()
    );
    let mut buffer = Vec::new();
    let rect_source = |batch: &mut WitnessBatch, class, r, data: &[u8], buffer: &mut Vec<u8>| {
        take_stage_rectangle(
            &mut varied(batch, SEAL_GEOMETRY, class),
            &layout,
            base,
            base,
            data,
            r,
            4,
            buffer,
        )
    };
    assert!(rect_source(batch, "rect_source_complete", region, &bytes, &mut buffer).is_ok());
    assert!(
        rect_source(
            batch,
            "rect_source_missing",
            region,
            &bytes[..3],
            &mut buffer
        )
        .is_err()
    );
    let huge = Rectangle {
        rect: rect(wide_desc.width, wide_desc.height),
        ..region
    };
    assert!(
        take_stage_rectangle(
            &mut varied(batch, SEAL_GEOMETRY, "rect_geometry_overflow"),
            &wide_layout,
            base,
            base,
            &bytes,
            huge,
            8,
            &mut buffer,
        )
        .is_err()
    );

    // The packed stride fits, but AddrLib padding can make the guest slice
    // exactly 4 GiB. The kernel words cannot encode that source.
    let padded_desc = detile::SurfaceDesc {
        width: 16_383,
        height: 16_383,
        ..desc
    };
    let padded_layout = NativeLayout::for_game_msaa(&padded_desc, 4).unwrap();
    let padded = padded_layout.msaa.as_deref().unwrap();
    assert_eq!(padded_layout.slice_size, 1 << 32);
    assert!(take_stage_geometry(&mut Evaluation::<SealOff>::off(), padded, 4, job.plane).is_ok());
    for (candidate, size, class) in [
        (ms, layout.slice_size, "words_encodable"),
        (padded, padded_layout.slice_size, "words_unencodable"),
    ] {
        assert_eq!(
            take_stage_words(
                &mut varied(batch, SEAL_GEOMETRY, class),
                candidate,
                candidate.frags,
                0,
                size,
                job.plane,
            )
            .is_ok(),
            class == "words_encodable"
        );
    }
    for off in [0, u64::MAX - 120, u64::MAX - 119, u64::MAX] {
        let fits = off <= u64::MAX - 120;
        let size_class = if fits {
            "staging_end_fits"
        } else {
            "staging_end_overflows"
        };
        assert_eq!(
            take_staging_end(&mut varied(batch, SEAL_GEOMETRY, size_class), off, 120).is_ok(),
            fits
        );
        assert_eq!(
            take_source_address(
                &mut varied(batch, SEAL_ADDRESS, if fits { "fits" } else { "overflow" }),
                120,
                off
            )
            .is_ok(),
            fits
        );
    }
    for (offset, stride, class) in [
        (0, 16, "inside"),
        (36, 16, "inside"),
        (37, 16, "outside"),
        (u64::MAX, 1, "end_overflow"),
        (0, u32::MAX, "length_overflow"),
    ] {
        let job = Samples {
            offset,
            stride,
            ..job
        };
        let result = take_sample_values(&mut varied(batch, SEAL_OFFSET, class), &[9; 100], job, 4);
        assert_eq!(result.is_ok(), class == "inside");
    }
    for len in [0, 1, u32::MAX as u64, u64::MAX] {
        assert_eq!(
            take_raw_size(
                &mut varied(batch, SEAL_RAW_SIZE, "u64_fits_usize"),
                len,
                job.plane
            ),
            Ok(len as usize)
        );
    }
    let mut raw = Vec::new();
    assert!(
        take_raw_alloc(
            &mut varied(batch, SEAL_RAW_SIZE, "reserve_fits"),
            &mut raw,
            32
        )
        .is_ok()
    );
    assert_eq!(
        take_raw_alloc(
            &mut varied(batch, SEAL_RAW_SIZE, "capacity_overflow"),
            &mut raw,
            usize::MAX
        ),
        Err(name::IMAGE_UPLOAD)
    );
    assert_eq!(raw.len(), 0);
}

fn texture_words(base: u64, size: (u32, u32), format: u32, sw: u32, compression: u32) -> [u32; 8] {
    let width = size.0 - 1;
    let height = size.1 - 1;
    let components = 4 | (5 << 3) | (6 << 6) | (7 << 9);
    [
        (base >> 8) as u32,
        ((base >> 40) as u32 & 0xff) | (format << 20) | ((width & 3) << 30),
        (width >> 2) | (height << 14) | (1 << 31),
        components | (sw << 20) | (9 << 28),
        0,
        0,
        compression,
        0,
    ]
}

fn held_layout(batch: &mut WitnessBatch) {
    use depth_layout::{
        TEXTURE_COMPRESSION, TEXTURE_DEPTH, TEXTURE_HELD, TEXTURE_PLANE, TEXTURE_STENCIL,
        TEXTURE_STENCIL_READ,
    };
    use sparse::depth_remap::{SINGLE_STATE, take_single_state};
    let (target, layout) = db_layout(1);
    let depth = target.base;
    let stencil = target.stencil_base;
    let entry = depth_entry(target, layout);
    let mut store = NativeImages::<NoDiag>::with_diagnostics();
    store.active.surfaces.insert(depth, entry);
    store.depth_bindings.stencil_of.insert(stencil, depth);
    for (base, class, expected) in [
        (depth, "depth", Some((DsPlane::Depth, depth))),
        (stencil, "stencil", Some((DsPlane::Stencil, depth))),
        (depth + 256, "outside", None),
    ] {
        assert_eq!(
            store.take_texture_owner(&mut varied(batch, TEXTURE_PLANE, class), base),
            expected
        );
    }
    let e = store
        .take_held_texture(
            &mut premise(batch, TEXTURE_HELD, "held"),
            DsPlane::Stencil,
            depth,
        )
        .unwrap();
    let size = (target.width, target.height);
    for (which, base, id, good, bad, mismatch) in [
        (
            DsPlane::Depth,
            depth,
            22,
            "depth_same",
            "depth_incompatible",
            "depth_layout_changed",
        ),
        (
            DsPlane::Stencil,
            stencil,
            5,
            "stencil_read",
            "stencil_write",
            "stencil_layout_changed",
        ),
    ] {
        let row = if which == DsPlane::Depth {
            TEXTURE_DEPTH
        } else {
            TEXTURE_STENCIL
        };
        let mode = if which == DsPlane::Depth {
            InputKind::Varied
        } else {
            InputKind::Premise
        };
        let words = texture_words(base, size, id, 24, 0);
        let spec = texture_spec(&words).unwrap();
        let good_result = e.take_texture_range(
            &mut evaluation(batch, row, good, mode),
            which,
            &spec,
            false,
            false,
        );
        assert!(good_result.is_ok(), "{which:?}: {good_result:?}");
        let wrong_depth = texture_spec(&texture_words(base, size, 7, 24, 0)).unwrap();
        let (invalid, write) = if which == DsPlane::Depth {
            (&wrong_depth, false)
        } else {
            (&spec, true)
        };
        assert_eq!(
            e.take_texture_range(
                &mut evaluation(batch, row, bad, mode),
                which,
                invalid,
                write,
                false
            ),
            Err(name::SURFACE_ALIAS)
        );
        let sw = texture_spec(&texture_words(base, size, id, 27, 0)).unwrap();
        assert_eq!(
            e.take_texture_range(
                &mut evaluation(batch, row, mismatch, mode),
                which,
                &sw,
                false,
                false
            ),
            Err(if which == DsPlane::Depth { name::TEXTURE_DEPTH_VIEW_DESC } else { which.layout_error() })
        );
    }
    let plain_stencil = texture_spec(&texture_words(stencil, size, 5, 24, DCC_ENABLE)).unwrap();
    assert_eq!(
        e.take_texture_range(&mut premise(batch, TEXTURE_STENCIL, "plain_stencil_compression"),
            DsPlane::Stencil, &plain_stencil, false, false),
        Err(name::TEXTURE_STENCIL_COMPRESSION_ON_PLAIN_PLANE)
    );
    let (tiled_target, tiled_layout) = tiled_db_layout(target, layout, true);
    let tiled = depth_entry(tiled_target, tiled_layout);
    let mut missing_layout = depth_entry(target, layout);
    missing_layout.depth_layout = None;
    for (plane, base, format, row, kind) in [
        (DsPlane::Depth, depth, 22, TEXTURE_DEPTH, InputKind::Varied),
        (DsPlane::Stencil, stencil, 5, TEXTURE_STENCIL, InputKind::Premise),
    ] {
        let plain = texture_spec(&texture_words(base, size, format, 24, 0)).unwrap();
        let mut refused_layout = plain.clone();
        refused_layout.layout = Err(Refusal::SwizzleModeNotOnChip);
        let wrong_meta = texture_spec(&texture_words(base, size, format, 24, DCC_ENABLE)).unwrap();
        for (entry, spec, class, reason) in [
            (&missing_layout, &plain, "missing_held_plane", plane.layout_error()),
            (e, &refused_layout, "refused_guest_layout", "swizzle_mode_not_on_chip"),
            (&tiled, &plain, "missing_metadata_storage", plane.storage_error()),
            (&tiled, &wrong_meta, "mismatched_metadata_descriptor",
                if plane == DsPlane::Depth { name::TEXTURE_DEPTH_METADATA_BASE } else { plane.storage_error() }),
        ] {
            assert_eq!(
                entry.take_texture_range(&mut evaluation(batch, row, class, kind), plane, spec, false, false),
                Err(reason)
            );
        }
    }
    // Two valid adjacent planes overlap if the texture asks to grow depth.
    let depth_span = layout.depth.range();
    let grow = TargetSpec { stencil_base: depth_span.base + depth_span.len, ..target };
    let stencil_span = GuestRange { base: grow.stencil_base, ..layout.stencil.unwrap().range() };
    let grow_layout = DepthLayout::for_target(&grow, None, Some(stencil_span)).unwrap();
    let growing = depth_entry(grow, grow_layout);
    let mut words = texture_words(depth, size, 22, 24, 0);
    words[3] = (words[3] & !(15 << 28)) | (13 << 28);
    // RDNA2 ISA Table 45, DEPTH: last slice of this 2D array.
    words[4] = target.layers + 2;
    let grow_spec = texture_spec(&words).unwrap();
    assert!(grow_spec.desc.slices > target.layers);
    assert_eq!(grow_layout.resized(grow_spec.desc.slices).err(), Some(name::TARGET_STENCIL_LAYOUT_CHANGED));
    assert_eq!(
        growing.take_texture_range(&mut varied(batch, TEXTURE_DEPTH, "growth_overlaps_stencil"),
            DsPlane::Depth, &grow_spec, false, false),
        Err(name::TARGET_STENCIL_LAYOUT_CHANGED)
    );

    let compression = texture_words(stencil, size, 5, 24, DCC_ENABLE);
    assert!(depth_layout::take_stencil_conflict(
        &mut varied(batch, TEXTURE_COMPRESSION, "plain_compressed"),
        DsPlane::Stencil,
        e,
        &compression
    ));
    assert!(!depth_layout::take_stencil_conflict(
        &mut varied(batch, TEXTURE_COMPRESSION, "depth"),
        DsPlane::Depth,
        e,
        &compression
    ));
    assert!(!depth_layout::take_stencil_conflict(
        &mut varied(batch, TEXTURE_COMPRESSION, "plain"),
        DsPlane::Stencil,
        e,
        &[0; 8]
    ));
    let (tiled_target, tiled_layout) = tiled_db_layout(target, layout, true);
    let tiled = depth_entry(tiled_target, tiled_layout);
    assert!(!depth_layout::take_stencil_conflict(
        &mut varied(batch, TEXTURE_COMPRESSION, "htile_compressed"),
        DsPlane::Stencil,
        &tiled,
        &compression
    ));
    let arena = OneRun {
        base: stencil,
        bytes: Vec::new(),
        save_holes: Vec::new(),
    };
    assert_eq!(
        e.take_stencil_read(
            &mut premise(batch, TEXTURE_STENCIL_READ, "cpu_current"),
            &arena,
            e.image,
            (0, 1),
            (0, 1)
        ),
        Ok(stencil)
    );
    assert!(take_single_state(&mut premise(batch, SINGLE_STATE, "matched"), e).is_some());
    let e = store.active.surfaces.get_mut(&depth).unwrap();
    e.depth_layout = None;
    assert!(take_single_state(&mut premise(batch, SINGLE_STATE, "missing_layout"), e).is_none());
    e.depth_contents = None;
    assert!(take_single_state(&mut premise(batch, SINGLE_STATE, "missing_contents"), e).is_none());
    drop(store.active.surfaces.remove(&depth));
}

fn sample_values_domains(batch: &mut WitnessBatch) {
    for row in [SEAL_VALUES, SEAL_SAMPLE] {
        let mut pipes = cache();
        let inspect =
            |batch: &mut WitnessBatch, pipes: &Pipelines, class, format, plane, bytes: &[u8]| {
                pipes.take_output(
                    &mut varied(batch, row, class),
                    format,
                    4,
                    plane,
                    Some(bytes),
                )
            };
        for word in [0u16, u16::MAX] {
            assert_eq!(
                inspect(
                    batch,
                    &pipes,
                    "depth16_endpoints",
                    vk::Format::D16_UNORM,
                    DsPlane::Depth,
                    &word.to_le_bytes()
                ),
                Ok(Output::Depth16)
            );
        }
        let interior = 0x1234u16.to_le_bytes();
        assert_eq!(
            inspect(
                batch,
                &pipes,
                "depth16_imprecise",
                vk::Format::D16_UNORM,
                DsPlane::Depth,
                &interior
            ),
            Err(PRECISION)
        );
        // The route reads the reported maintenance8 and format/sample support.
        pipes.offer.depth_color_copy = true;
        assert_eq!(
            inspect(
                batch,
                &pipes,
                "depth16_integer",
                vk::Format::D16_UNORM,
                DsPlane::Depth,
                &interior
            ),
            Ok(Output::Uint16)
        );
        for signed_zero in [false, true] {
            for denorm in [false, true] {
                pipes.offer.signed_zero = signed_zero;
                pipes.offer.denorm = denorm;
                for word in [
                    0u32,
                    1,
                    0x007f_ffff,
                    0x0080_0000,
                    0x3f80_0000,
                    0x3f80_0001,
                    0x7f80_0000,
                    0x7fc0_0000,
                    0x8000_0000,
                    0x8000_0001,
                    0xbf80_0000,
                    0xffff_ffff,
                ] {
                    let exact = word == 0
                        || (0x0080_0000..=0x3f80_0000).contains(&word)
                        || (denorm && (1..=0x007f_ffff).contains(&word))
                        || (signed_zero && word == 0x8000_0000);
                    let class = if exact {
                        "depth32_exact"
                    } else {
                        "depth32_inexact"
                    };
                    let result = inspect(
                        batch,
                        &pipes,
                        class,
                        vk::Format::D32_SFLOAT,
                        DsPlane::Depth,
                        &word.to_le_bytes(),
                    );
                    assert_eq!(result.is_ok(), exact, "{word:#x}");
                }
            }
        }
        for (export, class, output) in [
            (true, "stencil_reference", Output::StencilReference),
            (false, "stencil_bit", Output::StencilBit),
        ] {
            pipes.offer.stencil_export = export;
            let bytes: Vec<_> = (0u8..=255).collect();
            assert_eq!(
                inspect(
                    batch,
                    &pipes,
                    class,
                    vk::Format::S8_UINT,
                    DsPlane::Stencil,
                    &bytes
                ),
                Ok(output)
            );
        }
        assert_eq!(
            inspect(
                batch,
                &pipes,
                "format_unsupported",
                vk::Format::R8_UNORM,
                DsPlane::Depth,
                &[]
            ),
            Err(name::TARGET_DEPTH_LAYOUT_CHANGED)
        );
    }
}

struct TransferRecorder;

impl Recorder for TransferRecorder {
    fn cmd(&mut self) -> vk::CommandBuffer {
        vk::CommandBuffer::null()
    }
    fn buffer_use(&mut self, _: BufRef, _: Use) {}
    fn image_use(&mut self, _: vk::Image, _: vk::ImageAspectFlags, _: Use) {}
    fn graphics_queue(&self) -> bool {
        false
    }
    fn cp_write(&mut self, _: BufRef, _: &[u32]) -> Result<(), &'static str> {
        unreachable!()
    }
    fn cp_copy(&mut self, _: BufRef, _: BufRef) -> Result<(), &'static str> {
        unreachable!()
    }
    fn cp_fill(&mut self, _: BufRef, _: u32) -> Result<(), &'static str> {
        unreachable!()
    }
    fn read_back(&mut self, _: BufRef, _: &mut [u8]) -> Result<(), &'static str> {
        unreachable!()
    }
}

fn held_batch(batch: &mut WitnessBatch) {
    let (target, layout) = db_layout(4);
    let mut surfaces = HashMap::new();
    surfaces.insert(target.base, depth_entry(target, layout));
    assert!(
        take_held_sample_image(
            &mut premise(batch, SEAL_HELD, "present"),
            &mut surfaces,
            target.base
        )
        .is_some()
    );
    assert!(
        take_held_sample_image(
            &mut premise(batch, SEAL_HELD, "missing"),
            &mut surfaces,
            target.base + 256
        )
        .is_none()
    );
    assert!(
        take_graphics_queue(
            &mut premise(batch, SEAL_GRAPHICS, "graphics"),
            &NoteRecorder::default()
        )
        .is_ok()
    );
    assert_eq!(
        take_graphics_queue(
            &mut premise(batch, SEAL_GRAPHICS, "transfer_only"),
            &TransferRecorder
        ),
        Err(GRAPHICS_QUEUE)
    );

    let pipelines = OnceLock::new();
    assert!(matches!(
        take_held_pipelines(
            &mut premise(batch, SEAL_PIPELINES, "cache_empty"),
            &pipelines
        ),
        Err(PIPELINE)
    ));
    assert!(matches!(
        take_held_pipelines(
            &mut premise(batch, SEAL_PIPELINES, "cache_ready"),
            &OnceLock::from(Ok(cache()))
        ),
        Ok(_)
    ));
    assert!(matches!(
        take_held_pipelines(
            &mut premise(batch, SEAL_PIPELINES, "cache_failed"),
            &OnceLock::from(Err(ADDRESSING))
        ),
        Err(ADDRESSING)
    ));

    let job = sample_job();
    assert!(take_empty_sample_batch(
        &mut premise(batch, w::DEPTH_EMPTY_ROW, "native_input"),
        &[]
    ));
    assert!(!take_empty_sample_batch(
        &mut premise(batch, w::DEPTH_EMPTY_ROW, "native_input"),
        &[job]
    ));
    for offered in [false, true] {
        let flags = vk::QueueFlags::GRAPHICS
            | if offered {
                vk::QueueFlags::COMPUTE
            } else {
                vk::QueueFlags::empty()
            };
        assert_eq!(
            take_depth_compute_queue(
                &mut premise(batch, w::DEPTH_COMPUTE_ROW, "native_input"),
                flags
            ),
            offered
        );
    }
}

fn published_contents() -> WitnessBatch {
    let (target, layout) = db_layout(4);
    let mut entry = depth_entry(target, layout);
    let contents = entry.depth_contents.as_mut().unwrap();
    let diag = WithImageWhatIf::<NoDiag>::default();
    diag.what_if(|visits| visits.staging_fixture_for(&[SEAL_MUTATION]));
    publish_restored(&diag, contents, &[]);
    assert!(contents.missing(DsPlane::Stencil, (1, 1)));
    publish_restored(&diag, contents, &[(1, vk::ImageAspectFlags::STENCIL)]);
    assert!(!contents.missing(DsPlane::Stencil, (1, 1)));
    assert!(contents.missing(DsPlane::Depth, (1, 1)));
    assert!(contents.missing(DsPlane::Stencil, (0, 1)));
    let mut batch = WitnessBatch::default();
    diag.what_if(|v| batch = v.take_sealed());
    batch
}

fn map_queue(batch: &mut WitnessBatch) {
    use sparse::depth_remap::{MAP_QUEUE, take_map_queue};
    let depth = vk::ImageAspectFlags::DEPTH;
    let stencil = vk::ImageAspectFlags::STENCIL;
    for aspects in [depth, stencil, depth | stencil] {
        for graphics in [false, true] {
            let check = take_map_queue(&mut premise(batch, MAP_QUEUE, "native_input"), aspects, graphics);
            assert_eq!(check, if graphics { Ok(()) } else { Err(name::IMAGE_MAP_DEPTH_STENCIL_COPY_QUEUE) });
        }
    }
}

fn device_restore(batch: &mut WitnessBatch) -> Vec<WitnessBatch> {
    let _device = crate::mem::test_state::DEVICE.lock();
    if let Err(why) = crate::gpu::vk::init() {
        eprintln!("fiximgb Vulkan fixture unavailable: {why}");
        return Vec::new();
    }
    let c = ctx();
    let mut rec = recorder();
    assert_ne!(
        take_command_state(&mut premise(batch, SEAL_COMMAND, "native_input"), &mut rec).unwrap(),
        vk::CommandBuffer::null()
    );
    let (target, layout) = db_layout(4);
    let mut entry = depth_entry(target, layout);
    let standard = msaa::depth_pattern(4, &msaa::Locations::Standard).unwrap();
    let wrong = msaa::depth_pattern(2, &msaa::Locations::Standard).unwrap();
    for row in [SEAL_PATTERN, SEAL_PIPELINES] {
        let mut absent = NoteRecorder::default();
        assert_eq!(
            take_selected_pattern(
                &mut premise(batch, row, "missing_pattern"),
                &entry,
                &absent,
                None
            ),
            Err(name::IMAGE_DEPTH_LOCATIONS)
        );
        if c.limits.standard_sample_locations == vk::TRUE {
            assert_eq!(
                take_selected_pattern(
                    &mut premise(batch, row, "matched"),
                    &entry,
                    &absent,
                    Some(standard)
                ),
                Ok(standard)
            );
        }
        assert_eq!(
            take_selected_pattern(
                &mut premise(batch, row, "different_pattern"),
                &entry,
                &absent,
                Some(wrong)
            ),
            Err(name::IMAGE_DEPTH_LOCATIONS)
        );
        entry.samples = 32;
        assert_eq!(
            take_selected_pattern(
                &mut premise(batch, row, "unsupported_samples"),
                &entry,
                &mut absent,
                None
            ),
            Err(name::IMAGE_MSAA_SAMPLES)
        );
        entry.samples = 4;
    }
    let pipelines = cache();
    let absent = NoteRecorder::default();
    for (class, requested) in [("pattern_accepted", Some(standard)), ("pattern_absent", None), ("pattern_incompatible", Some(wrong))] {
        // A device fixture may admit the standard locations or refuse them
        // through its own report. It never mints the expectation.
        if class == "pattern_accepted" && c.limits.standard_sample_locations != vk::TRUE {
            continue;
        }
        let selected = selected_pattern(&entry, &absent, requested);
        let setup = take_restore_setup(&mut premise(batch, SEAL_SETUP, class), &pipelines, selected);
        assert_eq!(setup.map(|(_, pattern)| pattern), selected);
    }
    let stencil = layout.stencil.unwrap().range();
    if c.device_addresses {
        let written = DeviceBytes::filled(&mut rec, stencil, 0x31313131);
        assert_eq!(
            entry.take_stencil_read(
                &mut premise(batch, depth_layout::TEXTURE_STENCIL_READ, "buffer_written"),
                &written,
                entry.image,
                (0, 1),
                (0, 1)
            ),
            Err(name::IMAGE_PLANE_BUFFER_WRITE)
        );
        rec.settle().unwrap();
    } else {
        rec.settle().unwrap();
    }

    let mut batches = vec![single_sample_recording(), uint_scratch_creation(batch)];
    batch_upload_sources(&mut batches);
    let queue_flags = c.queue_family_properties[c.queue_family as usize].queue_flags;
    let counts = msaaimg::sample_counts(
        vk::Format::D32_SFLOAT_S8_UINT,
        msaaimg::usage_ms(true, false, false),
        vk::ImageCreateFlags::empty(),
    );
    let Some(samples) = [4u32, 2, 8]
        .into_iter()
        .find(|&n| counts.contains(vk::SampleCountFlags::from_raw(n)))
    else {
        return batches;
    };
    if !c.device_addresses
        || c.limits.standard_sample_locations == vk::FALSE
        || !queue_flags.contains(vk::QueueFlags::COMPUTE)
    {
        return batches;
    }
    prepare();
    let Some(Ok(pipes)) = PIPELINES.get() else {
        return batches;
    };
    integer_copy_recording(batch, pipes);
    if !gpudetile::available() {
        return batches;
    }
    let regs = db::target_regs(samples.trailing_zeros(), 3, true, 24);
    let target = depth_target_spec(&regs).unwrap();
    let layout = db::proof(&target, &regs);
    let pattern = msaa::depth_pattern(samples, &msaa::Locations::Standard).unwrap();
    let base = target.base;
    for (failure, refusal) in [
        (
            Some(Call::AddressedBuffer(vk::BufferUsageFlags::STORAGE_BUFFER)),
            Some(name::IMAGE_UPLOAD),
        ),
        (
            Some(Call::DetilePipeline),
            Some(name::IMAGE_GPU_DETILE_UNAVAILABLE),
        ),
        (None, None),
    ] {
        let mut rec = recorder();
        let arena = DeviceBytes::filled(&mut rec, layout.stencil.unwrap().range(), 0x31313131);
        let mut holes = HoleList::default();
        let mut images = NativeImages::<WithImageWhatIf<NoDiag>>::with_diagnostics();
        images
            .contents
            .ledger
            .diagnostics
            .what_if(|visits| visits.staging_fixture_for(&[
                w::DEVICE_STAGE_ROW, w::DEPTH_DETILE_ROW, SEAL_BATCH, SEAL_STAGE,
                SEAL_DEVICE_RECORD, SEAL_HELD_RECORD, sparse::depth_remap::MAP_CLEAR,
            ]));
        images.depth_bindings.depth_pattern = Some((pattern, false));
        let mut io = Io {
            arena: &arena,
            rec: &mut rec,
            holes: &mut holes,
        };
        with_failures(failure.as_slice(), || {
            images.create(&mut io, db::plan(target, layout))
        })
        .unwrap();
        let e = &images.active.surfaces[&base];
        if let Some(why) = refusal {
            assert!(
                e.pending.iter().any(|named| named == why),
                "{:?}",
                e.pending
            );
        }
        if failure.is_none() {
            let job = Samples {
                rect: rect(2, 2),
                ..sample_job()
            };
            let bytes = vec![0; (job.stride * samples) as usize];
            let expect = with_failures(
                &[Call::HostBuffer(vk::BufferUsageFlags::STORAGE_BUFFER)],
                || images.restore_samples_to_held(&mut io, base, &bytes, &[job]),
            );
            assert_eq!(expect, Err(name::IMAGE_UPLOAD));
            let restored = images.restore_samples_to_held(&mut io, base, &bytes, &[job]);
            assert_eq!(restored, Ok(()));
            let e = images.active.surfaces.get_mut(&base).unwrap();
            use sparse::depth_remap::{MAP_RESTORE, take_map_restore};
            for restore in [restored, expect] {
                assert_eq!(take_map_restore(&mut premise(batch, MAP_RESTORE, "native_input"), restore), restore);
            }
            batch_order(batch, e, job, restored, expect);
            let draws = [draws_with(e, base, job, pipes, Some(&bytes), |_, _| {}).unwrap()];
            let diag = &images.contents.ledger.diagnostics;
            let e = images.active.surfaces.get_mut(&base).unwrap();
            msaa_clear_recording(diag, &mut rec, e, base, job, pattern);
            let addr = images.msaa_stage(&bytes).unwrap();
            let e = &images.active.surfaces[&base];
            assert_eq!(take_record(&mut premise(batch, SEAL_BATCH, "native_input"),
                &mut NoteRecorder::default(), e, pipes, pattern, addr, &draws, None), Err(GRAPHICS_QUEUE));
            assert_eq!(take_record(&mut premise(batch, SEAL_BATCH, "native_input"),
                &mut rec, e, pipes, pattern, addr, &draws, None), Ok(()));
            assert_eq!(
                take_record(
                    &mut premise(batch, SEAL_HELD_RECORD, "native_input"),
                    &mut NoteRecorder::default(),
                    e,
                    pipes,
                    pattern,
                    0,
                    &draws,
                    None
                ),
                Err(GRAPHICS_QUEUE)
            );
            assert_eq!(
                take_record(
                    &mut premise(batch, SEAL_DEVICE_RECORD, "native_input"),
                    &mut NoteRecorder::default(),
                    e,
                    pipes,
                    pattern,
                    0,
                    &draws,
                    None
                ),
                Err(GRAPHICS_QUEUE)
            );
        }
        rec.settle().unwrap();
        images
            .contents
            .ledger
            .diagnostics
            .what_if(|v| batches.push(v.take_sealed()));
    }
    batches
}

pub(crate) fn fiximgb_native_decisions() -> Vec<WitnessBatch> {
    let mut local = WitnessBatch::default();
    raw_db_fields(&mut local);
    layout_and_routes(&mut local);
    staging_geometry(&mut local);
    sample_values_domains(&mut local);
    held_layout(&mut local);
    held_batch(&mut local);
    restore_setup(&mut local);
    map_queue(&mut local);
    uint_scratch_domains(&mut local);
    let mut batches = device_restore(&mut local);
    batches.push(local);
    batches.push(published_contents());
    batches
}

fn htile_domain(classes: &[(&str, &str)], premises: &str) -> bool {
    if classes != [("image_fixture", "nonplain_htile")] || premises != "non-plain HTILE plane" {
        return false;
    }
    let off = &mut Evaluation::<SealOff>::off();
    for samples in [1, 2, 4, 8] {
        let (target, plain) = db_layout(samples);
        if take_metadata_route(off, plain.depth) {
            return false;
        }
        for tiled in [false, true] {
            let (_, layout) = tiled_db_layout(target, plain, tiled);
            if !take_metadata_route(off, layout.depth)
                || take_metadata_route(off, layout.stencil.unwrap()) != tiled
            {
                return false;
            }
        }
    }
    true
}

fn command_domain(classes: &[(&str, &str)], premises: &str) -> bool {
    if classes != [("image_fixture", "native_input")] || premises != "native recorder healthy" {
        return false;
    }
    let _device = crate::mem::test_state::DEVICE.lock();
    if crate::gpu::vk::try_ctx().is_none() {
        return false;
    }
    let off = &mut Evaluation::<SealOff>::off();
    let mut rec = recorder();
    let first = take_command_state(off, &mut rec);
    let second = take_command_state(off, &mut rec);
    first.is_ok_and(|cmd| cmd != vk::CommandBuffer::null() && second == Ok(cmd))
        && take_command_state(off, &mut NoteRecorder::default()).is_err()
        && rec.settle().is_ok()
}

fn held_texture_domain(classes: &[(&str, &str)], premise: &str) -> bool {
    if classes != [("image_fixture", "held")]
        || premise != "tracked plane owner must have held image"
    {
        return false;
    }
    let (target, layout) = db_layout(1);
    let mut store = NativeImages::<NoDiag>::with_diagnostics();
    store.surf_insert(target.base, depth_entry(target, layout));
    store
        .depth_bindings
        .stencil_of
        .insert(target.stencil_base, target.base);
    let off = &mut Evaluation::<SealOff>::off();
    let bound = [target.base, target.stencil_base].into_iter().all(|base| {
        store
            .take_texture_owner(off, base)
            .is_some_and(|(plane, owner)| store.take_held_texture(off, plane, owner).is_ok())
    });
    store.retire(target.base);
    bound
        && store.take_texture_owner(off, target.base).is_none()
        && store.take_texture_owner(off, target.stencil_base).is_none()
        && matches!(
            store.take_held_texture(off, DsPlane::Stencil, target.base),
            Err(name::TARGET_STENCIL_LAYOUT_CHANGED)
        )
}

pub(crate) const DOMAINS: [DomainProof<'static>; 3] = [
    DomainProof {
        row: depth_layout::TEXTURE_HELD,
        direction: Direction::PassesForAll,
        predicate: "image.depth.texture_held",
        branch: "image.depth.texture_held.present",
        source: "native image incarnation",
        premises: "tracked plane owner must have held image",
        classes: &[("image_fixture", "held")],
        exclusion: "The direct owner is found in the active map. Stencil aliases are installed after insertion and removed on take or retirement. Reshape keeps stencil owners and a failed grow restores the old entry.",
        test: "fiximgb_native_decisions",
        executable: held_texture_domain,
        earlier_stop: None,
        stop_inputs: &[],
    },
    DomainProof {
        row: SEAL_METADATA_ROUTE,
        direction: Direction::PassesForAll,
        predicate: "image.depth.restore.metadata_route",
        branch: "image.depth.restore.metadata_route.htile",
        source: "AMD AddrLib HTile and native htile_regions",
        premises: "non-plain HTILE plane",
        classes: &[("image_fixture", "nonplain_htile")],
        exclusion: "PlaneLayout::is_plain tests only the absence of the HTILE plane. The row requires one.",
        test: "fiximgb_native_decisions",
        executable: htile_domain,
        earlier_stop: None,
        stop_inputs: &[],
    },
    DomainProof {
        row: SEAL_COMMAND,
        direction: Direction::PassesForAll,
        predicate: "image.depth.restore.command",
        branch: "image.depth.restore.command.ready",
        source: "Recorder::failed",
        premises: "native recorder healthy",
        classes: &[("image_fixture", "native_input")],
        exclusion: "VkRecorder begins an allocated primary command buffer or stops at begin failure, and inherits the replay default Recorder::failed = None.",
        test: "fiximgb_native_decisions",
        executable: command_domain,
        earlier_stop: None,
        stop_inputs: &[],
    },
];

#[test]
fn fiximgb_off_evaluation_provides_no_input_or_storage() {
    let mut state = ();
    let mut evaluation =
        Evaluation::<SealOff>::begin(&mut state, || panic!("Off requested a depth operand"));
    assert!(take_restore_route(&mut evaluation, 1));
    assert!(!take_restore_route(&mut evaluation, 8));
    assert_eq!(std::mem::size_of_val(&evaluation), 0);
    assert!(!htile_domain(&[], "non-plain HTILE plane"));
    assert!(!command_domain(
        &[("image_fixture", "native_input")],
        "any recorder"
    ));
}

fn restore_setup(batch: &mut WitnessBatch) {
    assert!(
        take_graphics_queue(
            &mut premise(batch, SEAL_SETUP, "graphics"),
            &NoteRecorder::default()
        )
        .is_ok()
    );
    assert_eq!(
        take_graphics_queue(
            &mut premise(batch, SEAL_SETUP, "transfer_only"),
            &TransferRecorder
        ),
        Err(GRAPHICS_QUEUE)
    );
    let ready = OnceLock::from(Ok(cache()));
    assert!(take_held_pipelines(&mut premise(batch, SEAL_SETUP, "cache_ready"), &ready).is_ok());
    let failed = OnceLock::from(Err(ADDRESSING));
    assert!(matches!(
        take_held_pipelines(&mut premise(batch, SEAL_SETUP, "cache_failed"), &failed),
        Err(ADDRESSING)
    ));
    assert!(matches!(
        take_held_pipelines(
            &mut premise(batch, SEAL_SETUP, "cache_empty"),
            &OnceLock::new()
        ),
        Err(PIPELINE)
    ));
}

fn batch_order(
    batch: &mut WitnessBatch,
    e: &mut Entry,
    job: Samples,
    restored: Result<(), &'static str>,
    refused: Result<(), &'static str>,
) {
    let clear = ClearRegion {
        region: Rectangle {
            plane: job.plane,
            layer: job.layer,
            level: 0,
            rect: job.rect,
        },
        value: 0,
    };
    let base = e.range.unwrap().0;
    let empty_clear = record_clear_regions(&mut TransferRecorder, e, base, &[], None);
    assert_eq!(empty_clear, Ok(()));
    let stopped_clear = record_clear_regions(&mut TransferRecorder, e, base, &[clear], None);
    assert_eq!(stopped_clear, Err(GRAPHICS_QUEUE));
    for (cpu, clear, class, result) in [
        (restored, empty_clear, "complete", Ok(())),
        (
            restored,
            stopped_clear,
            "clear_refused",
            Err(GRAPHICS_QUEUE),
        ),
        (
            refused,
            stopped_clear,
            "cpu_refused",
            Err(name::IMAGE_UPLOAD),
        ),
    ] {
        assert_eq!(
            take_joined_restore(&mut premise(batch, SEAL_FORWARD, class), cpu, clear),
            result
        );
    }
}

fn uint_scratch_domains(batch: &mut WitnessBatch) {
    let limits = vk::Extent3D {
        width: 8192,
        height: 8192,
        depth: 1,
    };
    let fb = vk::PhysicalDeviceLimits {
        max_framebuffer_width: 8192,
        max_framebuffer_height: 8192,
        max_viewport_dimensions: [8192, 8192],
        ..Default::default()
    };
    let moves = sparse::depth_remap::DepthMoves::default();
    for (width, height, class, allowed) in [
        (5, 7, "fits", true),
        (8193, 1, "axis_over_limit", false),
        (1, 8193, "axis_over_limit", false),
        (8192, 8192, "over_budget", false),
    ] {
        let extent = vk::Extent3D {
            width,
            height,
            depth: 1,
        };
        assert_eq!(
            take_uint_extent(
                &mut premise(batch, SEAL_SCRATCH, class),
                &moves,
                extent,
                limits,
                &fb,
                4
            )
            .is_ok(),
            allowed
        );
    }
}

/// The graphics work uses the real recorder. A missing transfer command buffer
/// reaches either of the integer-copy failure exits without submitting a copy.
struct NoTransferRecorder<'a>(&'a mut crate::gpu::native_frame::issue::barrier::VkRecorder);

impl Recorder for NoTransferRecorder<'_> {
    fn cmd(&mut self) -> vk::CommandBuffer { vk::CommandBuffer::null() }

    fn graphics_utility_cmd(&mut self) -> vk::CommandBuffer { self.0.graphics_utility_cmd() }

    fn image_use(&mut self, image: vk::Image, aspect: vk::ImageAspectFlags, usage: Use) {
        self.0.image_use(image, aspect, usage);
    }

    fn buffer_use(&mut self, buffer: BufRef, usage: Use) { self.0.buffer_use(buffer, usage); }

    fn cp_write(&mut self, dst: BufRef, words: &[u32]) -> Result<(), &'static str> {
        self.0.cp_write(dst, words)
    }

    fn cp_copy(&mut self, src: BufRef, dst: BufRef) -> Result<(), &'static str> {
        self.0.cp_copy(src, dst)
    }

    fn cp_fill(&mut self, dst: BufRef, value: u32) -> Result<(), &'static str> {
        self.0.cp_fill(dst, value)
    }

    fn read_back(&mut self, src: BufRef, out: &mut [u8]) -> Result<(), &'static str> {
        self.0.read_back(src, out)
    }
}

fn integer_copy_recording(batch: &mut WitnessBatch, pipes: &Pipelines) {
    let counts = msaaimg::sample_counts(
        vk::Format::D16_UNORM,
        msaaimg::usage_ms(true, false, false),
        vk::ImageCreateFlags::empty(),
    ) & pipes.uint_limits.sample_counts;
    let Some(samples) = [4u32, 2, 8].into_iter().find(|&n| counts.contains(vk::SampleCountFlags::from_raw(n))) else {
        return;
    };
    let regs = db::target_regs(samples.trailing_zeros(), 1, false, 24);
    let target = depth_target_spec(&regs).unwrap();
    let layout = db::proof(&target, &regs);
    let pattern = msaa::depth_pattern(samples, &msaa::Locations::Standard).unwrap();
    let base = target.base;
    let arena = OneRun {
        base,
        bytes: vec![0; layout.depth.range().len as usize],
        save_holes: Vec::new(),
    };
    let mut rec = recorder();
    let mut holes = HoleList::default();
    let mut images = NativeImages::<NoDiag>::with_diagnostics();
    images.depth_bindings.depth_pattern = Some((pattern, false));
    images.create(&mut Io { arena: &arena, rec: &mut rec, holes: &mut holes }, db::plan(target, layout)).unwrap();
    let data = [1, 0].repeat(8 * samples as usize);
    let addr = images.msaa_stage(&data).unwrap();
    for mask in [Some(1), None] {
        let job = Samples { rect: rect(2, 2), mask, ..sample_job() };
        let e = images.active.surfaces.get_mut(&base).unwrap();
        let draw = draws_with(e, base, job, pipes, Some(&data), |_, _| {}).unwrap();
        assert_eq!(draw.output, Output::Uint16);
        let draws = [draw];
        let scratch = images.uint_scratch(pipes, pattern, &draws).unwrap().unwrap();
        let e = &images.active.surfaces[&base];
        // Restore from a saved frame or device source always has a full
        // sample mask. Only a held sparse restore can fail the initial copy.
        let rows: &[_] = if mask.is_some() { &[SEAL_HELD_RECORD] }
            else { &[SEAL_HELD_RECORD, SEAL_DEVICE_RECORD, SEAL_BATCH] };
        for &row in rows {
            assert_eq!(
                take_record(&mut premise(batch, row, "native_input"),
                    &mut NoTransferRecorder(&mut rec), e, pipes, pattern, addr, &draws, Some(&scratch)),
                Err(GRAPHICS_QUEUE),
            );
        }
        rec.settle().unwrap();
        scratch.free(&images.active.placer);
    }
}

fn batch_upload_sources(batches: &mut Vec<WitnessBatch>) {
    let mut images = NativeImages::<WithImageWhatIf<NoDiag>>::with_diagnostics();
    images.contents.ledger.diagnostics.what_if(|visits| visits.staging_fixture_for(&[SEAL_BATCH]));
    let bytes = [0u8; 16];
    let fail = Call::HostBuffer(vk::BufferUsageFlags::STORAGE_BUFFER);
    assert_eq!(with_failures(&[fail], || images.msaa_stage_with(&bytes, Some(SEAL_BATCH))), Err(name::IMAGE_UPLOAD));
    assert!(images.msaa_stage_with(&bytes, Some(SEAL_BATCH)).is_ok());
    images.contents.ledger.diagnostics.what_if(|visits| batches.push(visits.take_sealed()));
}

fn uint_scratch_creation(batch: &mut WitnessBatch) -> WitnessBatch {
    let device = ctx();
    let counts = msaaimg::sample_counts(UINT_FORMAT, UINT_USAGE, vk::ImageCreateFlags::empty());
    let Some(samples) = [4u32, 2, 8].into_iter().find(|&n| counts.contains(vk::SampleCountFlags::from_raw(n))) else {
        return WitnessBatch::default();
    };
    let pattern = msaa::depth_pattern(samples, &msaa::Locations::Standard).unwrap();
    let extent = vk::Extent3D { width: 2, height: 2, depth: 1 };
    let mut pipes = cache();
    pipes.uint_limits.max_extent = extent;
    let mut images = NativeImages::<WithImageWhatIf<NoDiag>>::with_diagnostics();
    let draws = [Draws {
        job: Samples { rect: rect(2, 2), ..sample_job() },
        view: vk::ImageView::null(),
        output: Output::Uint16,
        pipes: Vec::new(),
    }];

    for (class, failure, why) in [
        ("created_image", None, None),
        ("failed_image", Some(Call::CreateImage), Some(name::IMAGE_CREATE)),
        ("created_view", None, None),
        ("failed_view", Some(Call::DepthScratchView), Some(PIPELINE)),
    ] {
        images.contents.ledger.diagnostics.what_if(|visits| {
            visits.fiximga_fixture(Input {
                row: SEAL_SCRATCH, scenario: "image_fixture", class,
                occurrence: Occurrence { command: 0, version: 0, generation: 0 },
                run: Run::Fixture,
                provenance: Provenance::Premise {
                    missing: "legal integer scratch plan and the named Vulkan API result",
                    preserved: "the actual allocation, ownership and cleanup",
                },
                device_offer: 0, specialization: "depth and stencil restoration",
            });
        });
        let scratch = with_failures(failure.as_slice(), || images.uint_scratch(&pipes, pattern, &draws));
        match (scratch, why) {
            (Ok(Some(scratch)), None) => {
                assert_eq!(scratch.extent, extent);
                unsafe {
                    bindless::destroy_view(&device.device, scratch.view);
                    bindless::destroy_owned_image(&device.device, scratch.image);
                }
                assert!(images.active.placer.release_on(device, scratch.image));
            }
            (Err(actual), Some(expected)) => assert_eq!(actual, expected),
            _ => panic!("wrong scratch result for {class}"),
        }
    }
    let budget = take_uint_view(
        &mut premise(batch, SEAL_SCRATCH, "actual_allocation_over_budget"),
        &images.depth_bindings.depth_moves, vk::Image::null(), u64::MAX, extent,
        |_| unreachable!("over-budget storage cannot create a view"),
    );
    assert!(budget.is_err());
    assert!(matches!(images.uint_scratch(&pipes, pattern, &[]), Ok(None)));

    let mut evidence = WitnessBatch::default();
    images.contents.ledger.diagnostics.what_if(|visits| evidence = visits.take_sealed());
    evidence
}

fn msaa_clear_recording(diag: &WithImageWhatIf<NoDiag>,
    rec: &mut crate::gpu::native_frame::issue::barrier::VkRecorder,
    e: &mut Entry, base: u64, job: Samples, pattern: Held,
) {
    use sparse::depth_remap::MAP_CLEAR;
    let clear = ClearRegion {
        region: Rectangle { plane: job.plane, layer: job.layer, level: 0, rect: job.rect },
        value: 0.5f32.to_bits(),
    };
    // Private recorder history for the rejected pattern. No commands use
    // that history, and the successful case uses the image's actual pattern.
    let mut different = recorder();
    let mut prior = pattern;
    prior.2.swap(0, 1);
    let range = subresource(job.layer);
    different.depth_image_created(e.image, range, true, Some(prior));
    different.depth_image_rendered(e.image, range, prior, vk::ImageAspectFlags::DEPTH);
    for row in [MAP_CLEAR, SEAL_BATCH] {
        assert_eq!(record_clear_regions_with(diag, row, &mut different, e, base, &[clear], Some(pattern)),
            Err(crate::gpu::native_frame::issue::barrier::PATTERN_CHANGE));
    }
    for (recorder, value, result) in [
        (&mut TransferRecorder as &mut dyn Recorder, clear.value, Err(GRAPHICS_QUEUE)),
        (&mut NoteRecorder::default(), f32::INFINITY.to_bits(), Err(IMAGE_REFILL_DEPTH_RANGE)),
        (&mut NoteRecorder::default(), clear.value, Err(GRAPHICS_QUEUE)),
        (rec, clear.value, Ok(())),
    ] {
        let job = ClearRegion { value, ..clear };
        assert_eq!(record_clear_regions_with(diag, SEAL_BATCH, recorder, e, base, &[job], Some(pattern)), result);
    }
    let key = ViewKey {
        ty: vk::ImageViewType::TYPE_2D.as_raw(), format: e.format.as_raw(), aspect: vk::ImageAspectFlags::DEPTH.as_raw(),
        comps: [0; 4], levels: (0, 1), layers: (job.layer, 1), purpose: Purpose::Depth, min_lod: 0, slices: (0, 0),
    };
    let cached = e.views.remove(&key);
    assert_eq!(with_failures(&[Call::DepthAttachmentView], ||
        record_clear_regions_with(diag, SEAL_BATCH, &mut NoteRecorder::default(), e, base, &[clear], Some(pattern))),
        Err(name::IMAGE_CREATE));
    if let Some(view) = cached {
        e.views.insert(key, view);
    }
}

fn single_sample_recording() -> WitnessBatch {
    use sparse::depth_remap::{MAP_CLEAR, MAP_COPY_RECORD, SINGLE_BATCH};
    let regs = db::target_regs(0, 3, true, 24);
    let target = depth_target_spec(&regs).unwrap();
    let layout = db::proof(&target, &regs);
    let extent = layout.stencil.unwrap().range();
    let arena = OneRun {
        base: target.base,
        bytes: vec![0; (extent.base + extent.len - target.base) as usize],
        save_holes: Vec::new(),
    };
    let mut rec = recorder();
    let mut no_cmd = NoteRecorder::default();
    let mut holes = HoleList::default();
    let mut images = NativeImages::<WithImageWhatIf<NoDiag>>::with_diagnostics();
    images
        .contents
        .ledger
        .diagnostics
        .what_if(|visits| visits.staging_fixture_for(&[MAP_COPY_RECORD, SINGLE_BATCH, MAP_CLEAR, SEAL_BATCH]));
    let base = target.base;
    let mut io = Io {
        arena: &arena,
        rec: &mut rec,
        holes: &mut holes,
    };
    images.create(&mut io, db::plan(target, layout)).unwrap();
    let e = &images.active.surfaces[&base];
    let (image, aspects) = (e.image, e.aspect);
    let copy = [vk::BufferImageCopy::default()
        .image_subresource(
            vk::ImageSubresourceLayers::default()
                .aspect_mask(vk::ImageAspectFlags::DEPTH)
                .layer_count(1),
        )
        .image_extent(vk::Extent3D {
            width: 1,
            height: 1,
            depth: 1,
        })];
    let bytes = 0.5f32.to_le_bytes();
    for row in [MAP_COPY_RECORD, SINGLE_BATCH] {
        let refuse = with_failures(
            &[Call::HostBuffer(vk::BufferUsageFlags::TRANSFER_SRC)],
            || images.upload_single_sample_remap(&mut io, image, aspects, &bytes, &copy, row),
        );
        assert_eq!(refuse, Err(name::IMAGE_UPLOAD));
        assert!(
            images
                .upload_single_sample_remap(&mut io, image, aspects, &bytes, &copy, row)
                .is_ok()
        );
    }
    let mut absent_cmd = Io {
        arena: &arena,
        rec: &mut no_cmd,
        holes: &mut holes,
    };
    for row in [MAP_COPY_RECORD, SINGLE_BATCH] {
        assert_eq!(
            images.upload_single_sample_remap(&mut absent_cmd, image, aspects, &bytes, &copy, row),
            Err("image_map_depth_stencil_source_unproven")
        );
    }
    let e = images.active.surfaces.get_mut(&base).unwrap();
    let clear = ClearRegion {
        region: Rectangle {
            plane: DsPlane::Depth,
            layer: 0,
            level: 0,
            rect: rect(1, 1),
        },
        value: 0.5f32.to_bits(),
    };
    let diag = &images.contents.ledger.diagnostics;
    // Use the single-sample remap's real input: there is no sample pattern.
    for row in [MAP_CLEAR, SINGLE_BATCH] {
        // The production view cache must miss for an actual vkCreateImageView failure.
        let key = ViewKey {
            ty: vk::ImageViewType::TYPE_2D.as_raw(), format: e.format.as_raw(), aspect: vk::ImageAspectFlags::DEPTH.as_raw(),
            comps: [0; 4], levels: (clear.region.level, 1), layers: (clear.region.layer, 1), purpose: Purpose::Depth, min_lod: 0, slices: (0, 0),
        };
        let cached = e.views.remove(&key);
        assert_eq!(
            with_failures(&[Call::DepthAttachmentView], ||
                record_clear_regions_with(diag, row, &mut no_cmd, e, base, &[clear], None)),
            Err(name::IMAGE_CREATE)
        );
        if let Some(view) = cached {
            e.views.insert(key, view);
        }
        assert_eq!(
            record_clear_regions_with(diag, row, &mut TransferRecorder, e, base, &[clear], None),
            Err(GRAPHICS_QUEUE)
        );
        let invalid = ClearRegion {
            value: f32::INFINITY.to_bits(),
            ..clear
        };
        assert_eq!(
            record_clear_regions_with(diag, row, &mut no_cmd, e, base, &[invalid], None),
            Err(IMAGE_REFILL_DEPTH_RANGE)
        );
        assert_eq!(
            record_clear_regions_with(diag, row, &mut no_cmd, e, base, &[clear], None),
            Err(GRAPHICS_QUEUE)
        );
        assert!(record_clear_regions_with(diag, row, &mut rec, e, base, &[clear], None).is_ok());
    }
    rec.settle().unwrap();
    let mut batch = WitnessBatch::default();
    diag.what_if(|v| batch = v.take_sealed());
    batch
}
