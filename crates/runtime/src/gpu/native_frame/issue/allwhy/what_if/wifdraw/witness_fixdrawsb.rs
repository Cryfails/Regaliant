use super::*;
use super::super::super::{attachment, colorproof, depthproof};
use crate::seal_audit::{Direction, DomainProof};
use rdna::seal::{Evaluation, Input, Occurrence, On, Provenance, RowKey, Run, WitnessBatch};

fn input(row: RowKey<'static>, scenario: &'static str, class: &'static str,
    specialization: &'static str, provenance: Provenance) -> Input {
    Input {
        row, scenario, class, run: Run::Fixture, provenance, specialization,
        occurrence: Occurrence { command: 0, version: 0, generation: 0 }, device_offer: 0,
    }
}

pub(crate) fn plane_overlap_partitions() -> WitnessBatch {
    // AddrLib gives the aligned base and byte extent of each known plane.
    // In the native comparison a plane with no proved size contributes only
    // its base. Two known ranges overlap iff each start is before the other's
    // end. A single known range uses half-open membership of the other base.
    // Two unknown ranges compare base equality. These four forms exhaust the
    // two optional extents. CMASK and FMASK always have just a base here.
    const BLOCK: u64 = 0x1_0000;
    const BASE: u64 = BLOCK;
    const MID: u64 = BASE + BLOCK;
    const END: u64 = MID + BLOCK;
    const NEXT: u64 = END + BLOCK;
    let mut batch = WitnessBatch::default();
    for (check, left_range, right_range) in [
        ("target_ranges_overlap:colour+cmask", true, false),
        ("target_ranges_overlap:colour+fmask", true, false),
        ("target_ranges_overlap:colour+dcc", true, true),
        ("target_ranges_overlap:cmask+fmask", false, false),
        ("target_ranges_overlap:cmask+dcc", false, true),
        ("target_ranges_overlap:fmask+dcc", false, true),
    ] {
        for slot in colorproof::PAIR_SLOTS {
            for left_known in [false, true].into_iter().filter(|known| !*known || left_range) {
                for right_known in [false, true].into_iter().filter(|known| !*known || right_range) {
                    for (start, end, hit) in [(BASE, END, true), (MID, NEXT, left_known), (END, NEXT, false)] {
                        let a = (BASE, left_known.then_some(END));
                        let b = (start, right_known.then_some(end));
                        let class = colorproof::span_form(a.1, b.1);
                        let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(
                            colorproof::color_pair_row(check), slot, class, "color_plane_overlap",
                            Provenance::Varied { domain: "aligned plane bases and optional proved ends",
                                representative: class, preserved: "plane pair, slot and extent availability" },
                        ));
                        assert_eq!(colorproof::admit_color_pair(&mut evaluation, a, b), hit);
                        assert_eq!(colorproof::admit_color_pair(&mut Evaluation::off(), b, a), hit);
                    }
                }
            }
        }
    }
    for check in ["depth+stencil", "depth+HTILE", "stencil+HTILE"] {
        for (a, b, hit) in [
            ((BASE, END), (BASE, MID), true),
            ((BASE, END), (MID, NEXT), true),
            ((BASE, END), (END, NEXT), false),
            ((END, NEXT), (BASE, END), false),
        ] {
            let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(
                depthproof::depth_pair_row(check), "decoded_spans", "two_ranges", "depth_plane_overlap",
                Provenance::Varied { domain: "aligned plane bases and proved nonempty ranges",
                    representative: "two_ranges", preserved: "enabled DB plane pair" },
            ));
            assert_eq!(depthproof::admit_depth_pair(&mut evaluation, a, b), hit);
            assert_eq!(depthproof::ranges_overlap(&[Some(a), Some(b)]), hit);
        }
    }
    batch
}

const EXTENT_PREMISES: &str = "a materialized color target with CB_COLOR_ATTRIB2 dimensions and matching image identity";
const EXTENT_CLASSES: &[(&str, &str)] = &[("assume_attachment_input", "load_operand"), ("vary_attachment_input", "load_operand")];

pub(crate) const ATTACHMENT_EXTENT_PROOF: DomainProof<'static> = DomainProof {
    row: RowKey { family: "wifdraw", owner: "images/attachment.rs::holes", check: "draw.attachment.extent_nonzero",
        part: "slot/area/layer", prerequisite: "real Surface and first layer/count/rectangle" },
    direction: Direction::PassesForAll,
    predicate: "draw.attachment.load_guard", branch: "draw.attachment.load_guard.accept",
    source: "Vulkan VkAttachmentLoadOp and ordered native attachment ledger",
    premises: EXTENT_PREMISES, classes: EXTENT_CLASSES,
    exclusion: "color_target_spec_checked adds one to each independent 14-bit size-minus-one field. Materialization copies those dimensions into the surface. Neither decoded dimension can be zero.",
    test: "attachment_load_domains", executable: prove_attachment_extent,
    earlier_stop: None, stop_inputs: &[],
};

fn prove_attachment_extent(classes: &[(&str, &str)], premises: &str) -> bool {
    if classes != EXTENT_CLASSES || premises != EXTENT_PREMISES { return false; }
    // The gate is the conjunction of two independent nonzero checks. Walk
    // every decoded operand in each position. Zero has no register encoding.
    (1..=1 << 14).all(|size| {
        attachment::admit_attachment_gate(&mut Evaluation::off(), attachment::AttachmentGate::Extent((size, 1)))
            && attachment::admit_attachment_gate(&mut Evaluation::off(), attachment::AttachmentGate::Extent((1, size)))
    })
}

pub(crate) fn attachment_load_domains() -> WitnessBatch {
    use attachment::AttachmentGate;
    use vk::Handle as _;

    let mut batch = WitnessBatch::default();
    let target = color_target_spec(&color_regs(), 0).unwrap();
    let bound = surface(target);
    let mut rig = Rig::new();
    rig.0.surf_insert(COLOR, color_entry(target));
    let entry = &rig.0.active.surfaces[&COLOR];

    // The tests preserve the other inputs to the guard while substituting
    // the missing retained incarnation or the missing subresource selection.
    // For a varied operand, the native range comparisons only depend on
    // zero count, addition overflow, and the end relative to the image limit.
    // Identity is the conjunction of handle, format, width, and height match.
    let mut check = |gate: AttachmentGate<'_>, expected, case| {
        for assumed in [true, false] {
            let provenance = if assumed {
                Provenance::Premise { missing: "attachment incarnation or load-region input after earlier unrun work",
                    preserved: "the requested bound surface and independent portion of the attachment selection" }
            } else {
                Provenance::Varied { domain: "load-region limits and retained image identity operands",
                    representative: case, preserved: "other image and attachment fields" }
            };
            let row = gate.row();
            let scenario = if assumed { "assume_attachment_input" } else { "vary_attachment_input" };
            let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(row, scenario, "load_operand", "draw_target", provenance));
            assert_eq!(attachment::admit_attachment_gate(&mut evaluation, gate), expected);
        }
    };
    check(AttachmentGate::Incarnation(None), false, "no_held_image");
    check(AttachmentGate::Incarnation(Some(entry)), true, "held_image");
    check(AttachmentGate::Extent((1, 1)), true, "smallest_decoded_extent");
    check(AttachmentGate::Extent((1 << 14, 1 << 14)), true, "largest_decoded_extent");
    check(AttachmentGate::Shape(entry), true, "layered_2d_image");
    // A volume is a legal held image, including when a speculative load
    // names it as an attachment. Vulkan images always have a mip level.
    let mut volume = color_entry(target);
    volume.volume = true;
    volume.depth = 2;
    check(AttachmentGate::Shape(&volume), false, "held_volume_image");
    check(AttachmentGate::Aspect(entry, &bound), true, "color_aspect_all_the_way");
    let regs = depth_regs(true, false);
    let depth_target = depth_target_spec(&regs).unwrap();
    let depth = depth_entry(depth_target, &regs);
    let depth_surface = Surface { aspect: depth.aspect, image_aspect: depth.aspect, ..surface(depth_target) };
    check(AttachmentGate::Aspect(&depth, &depth_surface), false, "held_depth_stencil_image");
    for wrong_aspect in [
        Surface { aspect: vk::ImageAspectFlags::DEPTH, ..bound },
        Surface { image_aspect: vk::ImageAspectFlags::DEPTH, ..bound },
    ] {
        check(AttachmentGate::Aspect(entry, &wrong_aspect), false, "incompatible_requested_aspect");
    }
    check(AttachmentGate::Identity(entry, &bound), true, "surface_matches");
    for (candidate, case) in [
        (Surface { image: vk::Image::from_raw(1), ..bound }, "different_image"),
        (Surface { format: vk::Format::R8_UINT, ..bound }, "different_format"),
        (Surface { extent: vk::Extent3D { width: SIDE - 1, ..bound.extent }, ..bound }, "different_width"),
        (Surface { extent: vk::Extent3D { height: SIDE - 1, ..bound.extent }, ..bound }, "different_height"),
    ] {
        check(AttachmentGate::Identity(entry, &candidate), false, case);
    }
    for (area, pass, case) in [
        (FULL, true, "right_and_bottom_edges"), ((0, 0, 1, 1), true, "inside_edges"),
        ((0, 0, SIDE + 1, SIDE), false, "crosses_right_edge"),
        ((0, 0, SIDE, SIDE + 1), false, "crosses_bottom_edge"),
        ((SIDE, 0, SIDE + 1, SIDE), false, "outside_right_edge"),
        ((0, SIDE, SIDE, SIDE + 1), false, "outside_bottom_edge"),
    ] {
        check(AttachmentGate::Area(area, (SIDE, SIDE)), pass, case);
    }

    for (first, count, end, case) in [
        (0, 0, None, "zero_layers"), (0, 1, Some(1), "last_valid_layer"),
        (1, 1, None, "end_past_layers"), (u32::MAX, 1, None, "layer_end_overflow"),
    ] {
        for &(scenario, class) in EXTENT_CLASSES {
            let provenance = if scenario == "assume_attachment_input" {
                Provenance::Premise { missing: "the load reaches the held image's layer span", preserved: "image layers and requested first/count" }
            } else {
                Provenance::Varied { domain: "nonzero count and checked end relative to the layer limit",
                    representative: case, preserved: "held image layer count" }
            };
            let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(attachment::LAYER_SPAN,
                scenario, class, "draw_target", provenance));
            assert_eq!(attachment::admit_attachment_layers(&mut evaluation, first, count, entry.layers), end);
        }
    }

    // The two live ledger states use the same bound cell. Supplying a
    // pending guest write must name refill debt without touching the surface.
    rig.0.contents.ledger.initialize_cell((COLOR, 0, 0));
    for owed in [false, true] {
        if owed { rig.0.refill_mark(GuestRange { base: COLOR, len: 1 }); }
        let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(
            attachment::REFILL_CURRENT, "assume_refill_input", "refill_cell", "draw_target",
            Provenance::Premise { missing: "whether an earlier write still owes this cell a refill",
                preserved: "the held color attachment and its requested base-level cell" },
        ));
        assert_eq!(attachment::admit_attachment_refill(&mut evaluation, &rig.0, COLOR, 0), !owed);
        let holes = attachment::holes(&rig.0, &bound, (0, 1), FULL);
        assert_eq!(holes.iter().any(|hole| hole.name == name::IMAGE_MEMORY_WRITE_NOT_APPLIED), owed);
        assert!(attachment::holes(&rig.0, &bound, (0, 1), (0, 0, 0, SIDE)).is_empty());
    }
    batch
}

pub(crate) fn attachment_view_cells() -> WitnessBatch {
    let mut rig = Rig::new();
    let color = color_target_spec(&color_regs(), 0).unwrap();
    let regs = depth_regs(true, false);
    let depth = depth_target_spec(&regs).unwrap();
    rig.0.surf_insert(COLOR, color_entry(color));
    rig.0.surf_insert(DEPTH, depth_entry(depth, &regs));
    rig.0.depth_bindings.stencil_of.insert(STENCIL, DEPTH);
    let mut scope = Scope::seal_fixture();
    for base in [COLOR, DEPTH, STENCIL] {
        let image = rig.0.canon(base);
        let cell = (image, 0, 0);
        for proved in [true, false] {
            if proved {
                rig.0.contents.ledger.initialize_cell(cell);
            } else {
                rig.0.contents.ledger.unprove_cell(&cell);
                rig.0.contents.ledger.refused.insert(cell);
            }
            rig.0.visit_read_view(base, 0, 0, (0, 1), &mut Visit { at: AT, scope: &mut scope });
            assert_eq!(rig.0.unproven_view(image, base, 0, 0, (0, 1)).is_none(), proved);
        }
    }
    scope.take_sealed()
}

pub(crate) fn held_saved_target_states() -> [WitnessBatch; 2] {
    use super::super::super::target_spec::target_slot;

    let mut regs = color_regs();
    write(&mut regs, 0x28c70, (10 << 2) | (1 << 28));
    let target = color_target_spec(&regs, 0).unwrap();
    let plain = color_entry(target);
    let desc = target_desc(&target, false).unwrap();
    let layout = NativeLayout::for_game(&desc);
    let span = target_bytes(&target, false).unwrap();
    let unavailable = OneRun { base: COLOR, bytes: Vec::new(), save_holes: vec![(span, "target_contents".into())] };
    let available = WithTexels {
        run: OneRun { base: COLOR, bytes: Vec::new(), save_holes: unavailable.save_holes.clone() },
        texels: vec![SavedTexels { base: COLOR, vkformat: target.format.as_raw(), width: SIDE, height: SIDE,
            layers: 1, depth: 1, levels: 1, data: vec![0; (SIDE * SIDE * 4) as usize] }],
    };
    let mut batch = WitnessBatch::default();
    let mut scope = Scope::seal_fixture();
    for part in 0..=8 {
        let mut rig = Rig::new();
        for held in [false, true] {
            if held { rig.0.surf_insert(COLOR, color_entry(target)); }
            let row = RowKey { family: "wifdraw", owner: "images/target_spec.rs::observe_target_bind",
                check: "draw.target.held_incarnation", part: "slot or 8", prerequisite: "command-time attachment identity" };
            let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(row, target_slot(part), "target_base", "draw_target",
                Provenance::Premise { missing: "the draw reaches attachment binding", preserved: "decoded target base and command-local image store" }));
            assert_eq!(rig.0.admit_held_target(&mut evaluation, COLOR).is_some(), held);
        }
        if part == 8 { continue; }
        for (arena, has_fill, accepted) in [(&available as &dyn Arena, false, true), (&available, true, false), (&unavailable, false, false)] {
            rig.0.refills.fills.clear();
            if has_fill { rig.0.refills.fills.push((COLOR, COLOR + span.len, 0x5d)); }
            let mut visit = Visit { at: AT, scope: &mut scope };
            let got = rig.0.saved_target_color::<true>(arena, target, Made::Color, &layout, Some(&mut visit), part);
            assert_eq!(got, (accepted, !has_fill));
            assert_eq!(rig.0.saved_target_color::<false>(arena, target, Made::Color, &layout, None, part), got);
        }
        assert_eq!(rig.0.active.surfaces[&COLOR].image, plain.image);
    }
    let mut visit = Visit { at: AT, scope: &mut scope };
    let rig = Rig::new();
    assert!(!rig.0.saved_target_color::<true>(&available, target, Made::Depth, &layout, Some(&mut visit), 8).0);
    [batch, scope.take_sealed()]
}

pub(crate) fn target_extent_offers() -> WitnessBatch {
    use crate::gpu::offer::{Offer, Report};

    let mut scope = Scope::seal_fixture();
    for part in 0..=8 {
        let req = Request { format: if part == 8 { vk::Format::D32_SFLOAT } else { vk::Format::R8G8B8A8_UNORM },
            cube: false, volume: false, width: 64, height: 32, depth: 1, levels: 1, layers: 2 };
        for (req, dimension, layers, expected) in [
            (req, 64, 2, true), (req, 63, 2, false),
            (Request { width: 32, height: 64, ..req }, 63, 2, false), (req, 64, 1, false),
        ] {
            let mut report = Report::everything();
            report.limits.max_image_dimension_2d = dimension;
            report.limits.max_image_array_layers = layers;
            let offer = Offer::from_report(report);
            let mut visit = Visit { at: AT, scope: &mut scope };
            assert_eq!(create::target_extent_fits::<true>(&req, &offer, false, Some((part, COLOR, &mut visit))), expected);
            assert_eq!(create::target_extent_fits::<false>(&req, &offer, false, None), expected);
        }
    }
    scope.take_sealed()
}

pub(crate) fn target_description_routes() -> WitnessBatch {
    let arena = OneRun { base: COLOR, bytes: vec![], save_holes: vec![] };
    let recorder = NoteRecorder::default();
    let rig = Rig::new();
    let mut scope = Scope::seal_fixture();
    for slot in 0..8 {
        for supported in [true, false] {
            let mut regs = Regs::new();
            write(&mut regs, 0x28c60 + 0x3c * slot, (COLOR >> 8) as u32);
            write(&mut regs, 0x28c70 + 0x3c * slot, (10 << 2) | u32::from(!supported));
            write(&mut regs, 0x28ec0 + 4 * slot, ((SIDE - 1) << 14) | (SIDE - 1));
            write(&mut regs, 0x28ee0 + 4 * slot, (27 << 14) | (1 << 24) | (1 << 30));
            let mut visit = Visit { at: AT, scope: &mut scope };
            what_if_target_spec(&regs, Some(slot), &mut visit);
            rig.0.observe_target_bind(&arena, &recorder, &regs, Some(slot), None, &mut Evidence::default(), Some(&mut visit));
            assert_eq!(color_target_spec(&regs, slot).is_ok(), supported);
        }
    }
    for supported in [true, false] {
        let mut regs = depth_regs(true, false);
        if !supported { write(&mut regs, 0x28008, 1 << 26); }
        let mut visit = Visit { at: AT, scope: &mut scope };
        what_if_target_spec(&regs, None, &mut visit);
        rig.0.observe_target_bind(&arena, &recorder, &regs, None, None, &mut Evidence::default(), Some(&mut visit));
        assert_eq!(depth_target_spec(&regs).is_ok(), supported);
    }
    scope.take_sealed()
}

pub(crate) fn depth_attachment_forms() -> WitnessBatch {
    use crate::gpu::{native_frame::targets::{admit_depth_attachment, DEPTH_FORM_ROW, refusal},
        offer::{Offer, Report}, offer_modes, spirv_code::FloatFacts};

    let mut report = Report::everything();
    report.extensions.remove("VK_EXT_shader_stencil_export");
    let modes = offer_modes::modes(&Offer::from_report(report), &FloatFacts::NONE);
    let mut batch = WitnessBatch::default();
    let mut check = |regs: &Regs, expected: Result<bool, &'static str>, case| {
        for assumed in [true, false] {
            let scenario = if assumed { "assume_depth_attachment" } else { "vary_depth_attachment" };
            let provenance = if assumed {
                Provenance::Premise { missing: "the draw reaches depth/stencil attachment assembly",
                    preserved: "proved DB registers and device stencil-export mode" }
            } else {
                Provenance::Varied { domain: "DB_Z_INFO format, DB_STENCIL_INFO format, view, and reached DB gates",
                    representative: case, preserved: "other DB registers and the device stencil-export mode" }
            };
            let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(
                DEPTH_FORM_ROW, scenario, "db_register_form", "depth_attachment_form", provenance,
            ));
            let result = admit_depth_attachment(&mut evaluation, regs, &modes);
            let off = admit_depth_attachment(&mut Evaluation::off(), regs, &modes);
            assert_eq!(result, off);
            assert_eq!(result.map(|(attachment, _)| attachment.is_some()), expected);
        }
    };
    // AMD DB_Z_INFO.FORMAT has four encodings. The stencil bit forms
    // the product with those four. The null form never reaches binding.
    for z in 0..4 {
        for stencil in [false, true] {
            let mut regs = depth_regs(stencil, false);
            write(&mut regs, 0x28040, z | (24 << 4));
            write(&mut regs, 0x28800, if z == 0 { 1 } else { 2 });
            let expected = if z == 2 { Err(refusal::DEPTH_FORMAT_UNMAPPED) } else { Ok(z != 0 || stencil) };
            check(&regs, expected, "depth_and_stencil_format");
        }
    }
    let mut regs = depth_regs(false, false);
    write(&mut regs, 0x28800, 2);
    write(&mut regs, 0x28000, 1);
    check(&regs, Err(refusal::DEPTH_CLEAR_UNSUPPORTED), "unsupported_clear_control");
    write(&mut regs, 0x28000, 0);
    write(&mut regs, 0x28008, 1 << 26);
    check(&regs, Err(depth_target_spec(&regs).unwrap_err()), "unsupported_depth_mip");
    let mut regs = depth_regs(true, false);
    write(&mut regs, 0x28800, 1);
    write(&mut regs, 0x2880c, 2);
    check(&regs, Err(refusal::STENCIL_EXPORT_UNSUPPORTED), "unoffered_stencil_export");
    write(&mut regs, 0x2880c, 0);
    check(&regs, Ok(true), "stencil_without_export");
    batch
}

pub(crate) fn metadata_clear_claims() -> [WitnessBatch; 2] {
    use super::super::super::target_spec::ColorClearCheck;
    use vk::Handle as _;

    let mut batch = WitnessBatch::default();
    let mut scope = Scope::seal_fixture();
    let mut rig = Rig::new();
    let mut regs = color_regs();
    write(&mut regs, 0x28c70, (10 << 2) | (1 << 28));
    let target = color_target_spec(&regs, 0).unwrap();
    rig.0.surf_insert(COLOR, color_entry(target));
    let dcc = dcc_bind(&regs, 0, &target);
    let (lo, hi) = dcc.void_range();
    rig.0.refills.meta.add(lo, hi, 0);
    let color = rig.0.color_clear_job(&regs, 0, target, vk::Image::null(), dcc).unwrap().unwrap();

    let regs = depth_regs(false, true);
    let target = depth_target_spec(&regs).unwrap();
    rig.0.surf_insert(DEPTH, depth_entry(target, &regs));
    let meta = htile_bind(&regs, &target);
    let (zlo, zhi) = meta.void_range();
    rig.0.refills.meta.add(zlo, zhi, metaclear::htile_word(0.375, false));
    let (fill, slices, value) = meta.depth_clear(&rig.0.refills.meta, &target, target.layers).unwrap();
    let depth = DepthClearJob { image: vk::Image::null(), target, meta, fill, slices, value };
    let mut diagnose = |rig: &Rig, depth: &DepthClearJob| {
        rig.0.what_if_target_clear_claims(&[color], Some(depth), &mut Visit { at: AT, scope: &mut scope });
    };
    diagnose(&rig, &depth);
    diagnose(&rig, &DepthClearJob { image: vk::Image::from_raw(1), ..depth });
    diagnose(&rig, &DepthClearJob { slices: (0, 2), ..depth });
    let layout = rig.0.active.surfaces.get_mut(&DEPTH).unwrap().depth_layout.take();
    diagnose(&rig, &depth);
    rig.0.active.surfaces.get_mut(&DEPTH).unwrap().depth_layout = layout;
    assert!(rig.0.validate_depth_clear_claim(&depth).is_ok());

    let mut check = |rig: &Rig, kind: ColorClearCheck, expected, case| {
        let cross = matches!(kind, ColorClearCheck::DepthOverlap(_));
        for varied in [true, false] {
            if cross && !varied { continue; }
            let (scenario, provenance) = if varied { ("vary_clear_claim", Provenance::Varied {
                domain: "claim identity, ordered fill or refill state, and half-open metadata intervals",
                representative: case, preserved: "the independent operands of the selected DCC job",
            }) } else { ("assume_clear_claim", Provenance::Premise {
                missing: "the DCC job reaches clear-claim validation", preserved: "selected job and command-local ledgers",
            }) };
            let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(kind.row(), scenario,
                "metadata_claim", "draw_clear_claim", provenance));
            assert_eq!(rig.0.admit_color_clear_claim(&mut evaluation, &color, kind), expected);
        }
    };
    for kind in [ColorClearCheck::Incarnation, ColorClearCheck::Fill, ColorClearCheck::Refill] {
        check(&rig, kind, true, "delivered_claim");
    }
    for (range, overlaps, case) in [((hi, hi + 256), false, "touching"), ((lo, hi), true, "identical"),
        ((lo - 256, lo + 256), true, "crossing"), ((lo - 512, lo - 256), false, "separated")] {
        check(&rig, ColorClearCheck::ColorOverlap(range), !overlaps, case);
        check(&rig, ColorClearCheck::DepthOverlap(range), !overlaps, case);
    }
    rig.0.refill_mark(GuestRange { base: COLOR, len: 1 });
    check(&rig, ColorClearCheck::Refill, false, "cell_owed");
    rig.0.refills.meta.take(lo, hi);
    check(&rig, ColorClearCheck::Fill, false, "fill_consumed");
    rig.0.active.surfaces.get_mut(&COLOR).unwrap().image = vk::Image::from_raw(1);
    check(&rig, ColorClearCheck::Incarnation, false, "incarnation_changed");
    [batch, scope.take_sealed()]
}

pub(crate) fn depth_import_preflight() -> WitnessBatch {
    let regs = depth_regs(true, false);
    let target = depth_target_spec(&regs).unwrap();
    let proof = depth_entry(target, &regs).depth_layout.unwrap();
    let mut scope = Scope::seal_fixture();
    let mut verify = |rig: &Rig, target: TargetSpec, expected| {
        let mut visit = Visit { at: AT, scope: &mut scope };
        let exact = rig.0.preflight_imports_for_target::<true>(&target, proof, Some(&mut visit));
        assert_eq!(exact, expected);
        let mut evidence = Evidence::default();
        rig.0.observe_preflight_imports(&target, proof, &mut evidence, Some(&mut visit));
        assert_eq!(evidence.has_failure(), expected.is_err());
        assert_eq!(rig.0.preflight_imports(&target, proof), expected);
    };
    let mut rig = Rig::new();
    verify(&rig, target, Ok(()));
    for (base, plane) in [(DEPTH, DsPlane::Depth), (STENCIL, DsPlane::Stencil)] {
        rig.0.surf_insert(base, import_source(target, plane));
    }
    verify(&rig, target, Ok(()));
    let writer = Some((rig.0.contents.frame_no, rig.0.contents.ledger.cmd));
    for base in [DEPTH, STENCIL] {
        rig.0.active.surfaces.get_mut(&base).unwrap().bound_writer = writer;
        verify(&rig, target, Err(name::SURFACE_ALIAS));
        rig.0.active.surfaces.get_mut(&base).unwrap().bound_writer = None;
    }
    let color = color_target_spec(&color_regs(), 0).unwrap();
    for base in [DEPTH, STENCIL] { rig.0.surf_insert(base, color_entry(TargetSpec { base, ..color })); }
    verify(&rig, target, Err(name::SURFACE_ALIAS));
    rig.0.depth_bindings.stencil_of.insert(STENCIL, DEPTH);
    verify(&rig, target, Ok(()));

    for (base, plane) in [(DEPTH, DsPlane::Depth), (STENCIL, DsPlane::Stencil)] {
        let mut source = import_source(target, plane);
        source.native_made = true;
        rig.0.surf_insert(base, source);
    }
    rig.0.refills.transfer_caps = Some(TransferCaps::of_device(false));
    verify(&rig, target, Err(IMAGE_REFILL_DEPTH_RANGE));
    rig.0.refills.transfer_caps = Some(TransferCaps::of_device(true));
    verify(&rig, target, Ok(()));
    for (base, plane) in [(DEPTH, DsPlane::Depth), (STENCIL, DsPlane::Stencil)] {
        rig.0.active.surfaces.get_mut(&base).unwrap().dcc = true;
        verify(&rig, target, Err(plane.storage_error()));
        rig.0.active.surfaces.get_mut(&base).unwrap().dcc = false;
    }
    for samples in [2, 4, 8] {
        let multisample = TargetSpec { samples, ..target };
        for base in [DEPTH, STENCIL] { rig.0.active.surfaces.get_mut(&base).unwrap().samples = samples; }
        verify(&rig, multisample, Err(name::IMAGE_MSAA_COPY));
        rig.0.active.surfaces.get_mut(&DEPTH).unwrap().native_made = false;
        verify(&rig, multisample, Err(name::IMAGE_MSAA_COPY));
        rig.0.active.surfaces.get_mut(&DEPTH).unwrap().native_made = true;
    }
    scope.take_sealed()
}

pub(crate) fn depth_target_layouts() -> WitnessBatch {
    use super::super::super::target_spec::{admit_stencil_backing, admit_target_bound_plane, admit_target_import_layout,
        admit_target_layout, admit_target_rebind};

    const PREFLIGHT: &str = "images/target_spec.rs::observe_target_bind";
    const DESCENDANT: &str = "applicable target bind descendant";
    let mut batch = WitnessBatch::default();
    let row = |owner, check, part, prerequisite| RowKey { family: "wifdraw", owner, check, part, prerequisite };
    let premise = || Provenance::Premise { missing: "the proposed depth bind reaches this validation",
        preserved: "the decoded DB target and the current layout, if held" };
    let varied = |representative| Provenance::Varied { domain: "supported DB plane, HTILE and layer layout alternatives",
        representative, preserved: "other proved DB plane shapes and guest ranges" };
    let regs = depth_regs(true, false);
    let target = depth_target_spec(&regs).unwrap();
    let mut bad_regs = regs.clone();
    write(&mut bad_regs, 0x28044, 1 | (31 << 4));
    for assumed in [false, true] {
        let scenario = if assumed { "assume_stencil_backing" } else { "stencil_backing" };
        let make = || if assumed { premise() } else { Provenance::Exact { facts: "proved DB stencil registers" } };
        let row = row("images/target_spec.rs::bind_depth_with", "draw.target.stencil_backing", "color slot or depth plane", DESCENDANT);
        let bad_target = depth_target_spec(&bad_regs).unwrap();
        for (regs, target, pass) in [(&regs, &target, true), (&bad_regs, &bad_target, false)] {
            let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(row, scenario, "stencil", "depth_target_bind", make()));
            assert_eq!(admit_stencil_backing(&mut evaluation, regs, target).is_ok(), pass);
        }
    }
    let stencil = stencil_bytes(&target, ctx_reg(&regs, 0x28044), target.stencil_base).unwrap();
    let proof = DepthLayout::for_target(&target, None, Some(stencil)).unwrap();
    let mut entry = depth_entry(target, &regs);
    let mut inconsistent_htile = depth_regs(true, true);
    write(&mut inconsistent_htile, 0x28abc, (1 << 18) | (1 << 19));
    let htile_target = depth_target_spec(&inconsistent_htile).unwrap();
    let htile = htile_bind(&inconsistent_htile, &htile_target);
    let htile_stencil = stencil_bytes(&htile_target, ctx_reg(&inconsistent_htile, 0x28044), htile_target.stencil_base).unwrap();
    for assumed in [false, true] {
        let scenario = if assumed { "assume_depth_layout" } else { "vary_depth_layout" };
        let row = row(PREFLIGHT, "draw.depth.bind_layout", "8", "DB target layout and active stencil plane");
        for (asked, meta, supplied, pass) in [(&target, None, stencil, true), (&htile_target, Some(&htile), htile_stencil, false)] {
            let provenance = if assumed { premise() } else { varied("plain_or_unproved_htile_layout") };
            let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(row, scenario, "db_layout", "depth_target_bind", provenance));
            assert_eq!(admit_target_layout(&mut evaluation, asked, meta, Ok(Some(supplied))).is_ok(), pass);
        }
    }
    for plane in [DsPlane::Depth, DsPlane::Stencil] {
        let class = if plane == DsPlane::Depth { "depth" } else { "stencil" };
        let row = row(PREFLIGHT, "draw.depth.bound_plane", "0 or 1", "held DB image and matched active plane");
        for pass in [true, false] {
            let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(row, "assume_bound_plane", class, "depth_target_bind", premise()));
            let held = if plane == DsPlane::Depth { &mut entry.range } else { &mut entry.stencil };
            let saved = *held;
            if !pass { *held = None; }
            assert_eq!(admit_target_bound_plane(&mut evaluation, &entry, plane).is_ok(), pass);
            if plane == DsPlane::Depth { entry.range = saved; } else { entry.stencil = saved; }
        }
    }
    let mut moved_regs = regs.clone();
    write(&mut moved_regs, 0x2804c, ((STENCIL + 0x10_0000) >> 8) as u32);
    let moved = depth_target_spec(&moved_regs).unwrap();
    let moved_layout = depth_entry(moved, &moved_regs).depth_layout.unwrap();
    let rebind = row(PREFLIGHT, "draw.depth.rebind_preflight", "color slot or depth plane", DESCENDANT);
    for (held, next, pass) in [(Some(proof), proof, true), (Some(proof), moved_layout, false), (None, proof, false)] {
        entry.depth_layout = held;
        let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(rebind, "assume_depth_rebind", "held_depth", "depth_target_bind", premise()));
        assert_eq!(admit_target_rebind(&mut evaluation, &entry, next, &NoDiag::default()).is_ok(), pass);
    }
    let mut adjacent = regs.clone();
    let bytes = target_bytes(&target, true).unwrap();
    write(&mut adjacent, 0x2804c, ((DEPTH + bytes.len) >> 8) as u32);
    let adjacent_target = depth_target_spec(&adjacent).unwrap();
    let adjacent_layout = depth_entry(adjacent_target, &adjacent).depth_layout.unwrap();
    let resize = row(PREFLIGHT, "draw.depth.import_layout_resize", "8", "depth target and known layers");
    for assumed in [false, true] {
        let scenario = if assumed { "assume_import_resize" } else { "vary_import_resize" };
        for (layers, pass) in [(1, true), (2, false)] {
            let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(resize, scenario, "depth_import_layers", "depth_target_bind",
                if assumed { premise() } else { varied("resize_up_to_or_past_adjacent_plane") }));
            assert_eq!(admit_target_import_layout(&mut evaluation, adjacent_layout, layers).is_ok(), pass);
        }
    }
    batch
}

pub(crate) fn target_refill_plans() -> WitnessBatch {
    let target = color_target_spec(&color_regs(), 0).unwrap();
    let arena = OneRun { base: COLOR, bytes: vec![0; 0x10000], save_holes: Vec::new() };
    let caps = TransferCaps::default();
    let mut batch = WitnessBatch::default();
    let mut verify = |rig: &Rig, expected| {
        let row = RowKey { family: "wifdraw", owner: "images/refill.rs::observe_refill_view_with",
            check: "draw.target.refill_plan", part: "color slot or depth plane",
            prerequisite: "applicable target bind descendant" };
        let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(row, "assume_target_refill", "cb0", "draw_target_refill",
            Provenance::Premise { missing: "the requested target reaches refill",
                preserved: "held image incarnation, requested subresources, refill ledger and arena versions" }));
        let result = rig.0.admit_refill_plan(&mut evaluation, &arena, COLOR, (0, 0), (0, 1), caps, &|| true).map(|plan| plan.is_some());
        assert_eq!(result, expected);
        assert_eq!(rig.0.refill_plan(&arena, COLOR, (0, 0), (0, 1), caps, &|| true).map(|plan| plan.is_some()), expected);
    };
    let mut rig = Rig::new();
    rig.0.surf_insert(COLOR, color_entry(target));
    verify(&rig, Ok(false));
    rig.0.refill_mark(GuestRange { base: COLOR, len: 1 });
    verify(&rig, Ok(true));
    rig.0.active.surfaces.get_mut(&COLOR).unwrap().samples = 2;
    verify(&rig, Err(name::IMAGE_MSAA_COPY));
    rig.0.active.surfaces.get_mut(&COLOR).unwrap().samples = 1;
    rig.0.active.surfaces.get_mut(&COLOR).unwrap().dcc = true;
    verify(&rig, Err(name::IMAGE_GUEST_BYTES_COMPRESSED));
    rig.0.active.surfaces.get_mut(&COLOR).unwrap().dcc = false;
    let slice = rig.0.active.surfaces.get_mut(&COLOR).unwrap().slice.take();
    verify(&rig, Err(name::IMAGE_MEMORY_WRITE_NOT_APPLIED));
    rig.0.active.surfaces.get_mut(&COLOR).unwrap().slice = Some(slice.unwrap() + 1);
    verify(&rig, Err(name::IMAGE_MEMORY_WRITE_NOT_APPLIED));
    batch
}

pub(crate) fn target_materialization_routes() -> WitnessBatch {
    use crate::gpu::offer::{Offer, Report};

    let present = OneRun { base: COLOR_META, bytes: vec![0; 0x10000], save_holes: Vec::new() };
    let absent = OneRun { base: 0, bytes: Vec::new(), save_holes: Vec::new() };
    let mut scope = Scope::seal_fixture();
    for slot in 0..8 {
        let mut regs = Regs::new();
        write(&mut regs, 0x28c60 + 0x3c * slot, (COLOR >> 8) as u32);
        write(&mut regs, 0x28c70 + 0x3c * slot, (10 << 2) | (1 << 28));
        write(&mut regs, 0x28c94 + 0x3c * slot, (COLOR_META >> 8) as u32);
        write(&mut regs, 0x28ec0 + 4 * slot, ((SIDE - 1) << 14) | (SIDE - 1));
        write(&mut regs, 0x28ee0 + 4 * slot, (27 << 14) | (1 << 24) | (1 << 30));
        let target = color_target_spec(&regs, slot).unwrap();
        let (lo, hi) = dcc_bind(&regs, slot, &target).void_range();
        let mut rig = Rig::new();
        let mut entry = color_entry(target);
        cached_view(&mut entry, target);
        rig.0.surf_insert(COLOR, entry);
        for (arena, pass) in [(&present, true), (&absent, false)] {
            rig.0.refills.meta.add(lo, hi, 0);
            let mut rec = NoteRecorder::default();
            let mut holes = HoleList::default();
            let mut io = Io { arena, rec: &mut rec, holes: &mut holes };
            let mut visit = Visit { at: AT, scope: &mut scope };
            let result = rig.0.bind_color_with::<true>(&mut io, &regs, slot, Some((FULL, 1)), Some(&mut visit));
            assert_eq!(result.is_ok(), pass);
        }
    }

    let mut rig = Rig::new();
    let depth = depth_target_spec(&depth_regs(false, false)).unwrap();
    let color = color_target_spec(&color_regs(), 0).unwrap();
    for written in [false, true] {
        let mut source = color_entry(TargetSpec { base: depth.base, format: vk::Format::R8_UINT, ..color });
        source.native_made = written;
        let mut rec = NoteRecorder::default();
        let mut holes = HoleList::default();
        let mut io = Io { arena: &absent, rec: &mut rec, holes: &mut holes };
        let mut visit = Visit { at: AT, scope: &mut scope };
        let result = rig.0.import_target_planes::<true>(&mut io, &depth, vec![(depth.base, PlaneOf::Depth, source)], Some(&mut visit), 8);
        assert_eq!(result, if written { Err(name::SURFACE_ALIAS) } else { Ok(()) });
    }

    // Give the native materializer an actual device for the accepted branch.
    // A smaller advertised extent takes the engine's earlier named refusal.
    let _device = crate::mem::test_state::DEVICE.lock();
    crate::gpu::vk::init().expect("the allocation fixture needs the Vulkan test device");
    let mut regs = color_regs();
    write(&mut regs, 0x28c70, (10 << 2) | (1 << 28));
    for (limit, pass) in [(SIDE, true), (SIDE - 1, false)] {
        let mut report = Report::everything();
        report.limits.max_image_dimension_2d = limit;
        report.limits.max_image_array_layers = 1;
        let mut images = NativeImages::new();
        images.active.create_offer = Some(Offer::from_report(report));
        let mut rec = super::super::planes::fast_clear::Rec::new();
        let mut holes = HoleList::default();
        let mut io = Io { arena: &absent, rec: &mut rec, holes: &mut holes };
        let mut visit = Visit { at: AT, scope: &mut scope };
        let allocated = images.bind_color_with::<true>(&mut io, &regs, 0, None, Some(&mut visit));
        assert_eq!(allocated.is_ok(), pass);
        if !pass { assert_eq!(allocated.err(), Some(name::IMAGE_OVER_LIMIT)); }
    }
    scope.take_sealed()
}
