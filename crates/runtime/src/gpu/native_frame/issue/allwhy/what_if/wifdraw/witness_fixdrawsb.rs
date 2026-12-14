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
    check(AttachmentGate::Identity(entry, &bound, 0), true, "surface_matches");
    for (candidate, case) in [
        (Surface { image: vk::Image::from_raw(1), ..bound }, "different_image"),
        (Surface { format: vk::Format::R8_UINT, ..bound }, "different_format"),
        (Surface { extent: vk::Extent3D { width: SIDE - 1, ..bound.extent }, ..bound }, "different_width"),
        (Surface { extent: vk::Extent3D { height: SIDE - 1, ..bound.extent }, ..bound }, "different_height"),
    ] {
        check(AttachmentGate::Identity(entry, &candidate, 0), false, case);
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
        assert_eq!(attachment::admit_attachment_refill(&mut evaluation, &rig.0, COLOR, 0, 0), !owed);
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
            cube: false, volume: false, width: 64, height: 32, depth: 1, levels: 1, layers: 2, target: false };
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
            for other in 0..8 {
                write(&mut regs, color_info_addr(other), 0);
            }
            // Prove the optional high address, first slice and disabled
            // metadata inputs as well as the enabled slot's format and extent.
            for address in [0x28e40 + 4 * slot, 0x28c6c + 0x3c * slot, 0x28c74 + 0x3c * slot,
                0x28c7c + 0x3c * slot, 0x28e60 + 4 * slot, 0x28c84 + 0x3c * slot,
                0x28e80 + 4 * slot, 0x28c94 + 0x3c * slot, 0x28ea0 + 4 * slot] {
                write(&mut regs, address, 0);
            }
            write(&mut regs, 0x28c60 + 0x3c * slot, (COLOR >> 8) as u32);
            write(&mut regs, 0x28c70 + 0x3c * slot, (10 << 2) | 3 * u32::from(!supported));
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
        for address in [0x28068, 0x2806c, 0x28078] {
            write(&mut regs, address, 0);
        }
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
            let expected = Ok(z != 0 || stencil);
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
    // The stencil compare is EQUAL, which reads the exported test value (bit 1): the device does not offer the export, so no module has it.
    write(&mut regs, 0x28800, 1 | (2 << 8));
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
    // The multisample cases are the no-route case: the made-up device offers no multisample plane move (`plane_msaa.rs`).
    rig.0.refills.plane_msaa = Some(crate::gpu::native_frame::images::plane_msaa::PlaneMsaaOffer::NONE);
    for samples in [2, 4, 8] {
        let multisample = TargetSpec { samples, ..target };
        for base in [DEPTH, STENCIL] { rig.0.active.surfaces.get_mut(&base).unwrap().samples = samples; }
        verify(&rig, multisample, Err(name::IMAGE_MSAA_COPY));
        rig.0.active.surfaces.get_mut(&DEPTH).unwrap().native_made = false;
        verify(&rig, multisample, Err(name::IMAGE_MSAA_COPY));
        rig.0.active.surfaces.get_mut(&DEPTH).unwrap().native_made = true;
    }
    // A depth plane the game stored through a colour T# and binds as depth again, its HTILE-backed depth image lent
    // (`depth_lend.rs`): the bind takes the image back (`image.depth.import.written_plane_lent_back`); the plane's own storage is
    // not proved again. The same plane with no lend is the compressed-source refusal above (`written_incompatible`).
    let regs = depth_regs(false, true);
    let target = depth_target_spec(&regs).unwrap();
    let proof = depth_entry(target, &regs).depth_layout.unwrap();
    let mut rig = Rig::new();
    rig.0.refills.transfer_caps = Some(TransferCaps::of_device(true));
    let mut source = import_source(target, DsPlane::Depth);
    source.native_made = true;
    rig.0.surf_insert(DEPTH, source);
    rig.0.lend_depth(DEPTH, depth_entry(target, &regs));
    let mut visit = Visit { at: AT, scope: &mut scope };
    assert_eq!(rig.0.preflight_imports_for_target::<true>(&target, proof, Some(&mut visit)), Ok(()));
    let mut evidence = Evidence::default();
    rig.0.observe_preflight_imports(&target, proof, &mut evidence, Some(&mut visit));
    assert!(!evidence.has_failure());
    assert_eq!(rig.0.preflight_imports(&target, proof), Ok(()));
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
    let mut regs = color_regs();
    write(&mut regs, 0x28c6c, 1 << 13); // CB_COLOR0_VIEW.SLICE_MAX = 1.
    let target = color_target_spec(&regs, 0).unwrap();
    assert_eq!(target.layers, 2);
    let arena = OneRun { base: COLOR, bytes: vec![0; 0x10000], save_holes: Vec::new() };
    let caps = TransferCaps::default();
    let mut batch = WitnessBatch::default();
    let mut verify = |rig: &Rig, arena: &dyn Arena, base, class, expected, layers, detile| {
        let row = RowKey { family: "wifdraw", owner: "images/refill.rs::observe_refill_view_with",
            check: "draw.target.refill_plan", part: "color slot or depth plane",
            prerequisite: "applicable target bind descendant" };
        let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(row, "adopted_target_refill", class, "draw_target_refill",
            Provenance::Exact { facts: "held target, requested subresources, refill ledger and command-time arena" }));
        let result = rig.0.admit_refill_plan(&mut evaluation, arena, base, (0, 0), layers, caps, &|| detile, None).map(|plan| plan.is_some());
        assert_eq!(result, expected);
        assert_eq!(rig.0.refill_plan(arena, base, (0, 0), layers, caps, &|| detile).map(|plan| plan.is_some()), expected);
    };
    let mut rig = Rig::new();
    rig.0.surf_insert(COLOR, color_entry(target));
    verify(&rig, &arena, COLOR, "cb0", Ok(false), (0, 1), true);
    rig.0.refill_mark(GuestRange { base: COLOR, len: 1 });
    verify(&rig, &arena, COLOR, "cb0", Ok(false), (1, 1), true);
    verify(&rig, &arena, COLOR, "cb0", Ok(true), (0, 1), true);
    rig.0.refills.refill.skip.push((COLOR, 0, 0));
    verify(&rig, &arena, COLOR, "cb0", Ok(false), (0, 1), true);
    rig.0.refills.refill.skip.clear();
    for samples in [2, 4, 8] {
        rig.0.active.surfaces.get_mut(&COLOR).unwrap().samples = samples;
        verify(&rig, &arena, COLOR, "cb0", Err(name::IMAGE_MSAA_COPY), (0, 1), true);
    }
    rig.0.active.surfaces.get_mut(&COLOR).unwrap().samples = 1;
    rig.0.active.surfaces.get_mut(&COLOR).unwrap().dcc = true;
    verify(&rig, &arena, COLOR, "cb0", Err(name::IMAGE_GUEST_BYTES_COMPRESSED), (0, 1), true);
    rig.0.active.surfaces.get_mut(&COLOR).unwrap().dcc = false;
    let slice = rig.0.active.surfaces.get_mut(&COLOR).unwrap().slice.take();
    verify(&rig, &arena, COLOR, "cb0", Err(name::IMAGE_MEMORY_WRITE_NOT_APPLIED), (0, 1), true);
    rig.0.active.surfaces.get_mut(&COLOR).unwrap().slice = Some(slice.unwrap() + 1);
    verify(&rig, &arena, COLOR, "cb0", Err(name::IMAGE_MEMORY_WRITE_NOT_APPLIED), (0, 1), true);
    let surface = rig.0.active.surfaces.get_mut(&COLOR).unwrap();
    surface.slice = slice;
    surface.format = vk::Format::R8_UNORM;
    verify(&rig, &arena, COLOR, "cb0", Err(name::IMAGE_GUEST_FORMAT), (0, 1), true);
    let mut rig = Rig::new();
    let held = color_entry(target);
    let (start, end) = held.cell_span(0, 0).unwrap();
    rig.0.surf_insert(COLOR, held);
    let device = refill::Arn::new(start, (end - start) as usize);
    let bytes = GuestRange { base: start, len: end - start };
    device.record_device_write(bytes);
    rig.0.refill_mark(bytes);
    verify(&rig, &device, COLOR, "cb0", Err(name::IMAGE_GPU_DETILE_UNAVAILABLE), (0, 1), false);

    // A prior image writer and an arena without a write-order proof must
    // refuse the needed synchronization rather than prefer either source.
    rig.0.active.surfaces.get_mut(&COLOR).unwrap().native_made = true;
    verify(&rig, &arena, COLOR, "cb0", Err(name::IMAGE_TWO_HOMES), (0, 1), true);

    let mut rig = Rig::new();
    let regs = depth_regs(false, false);
    let target = depth_target_spec(&regs).unwrap();
    rig.0.surf_insert(DEPTH, depth_entry(target, &regs));
    rig.0.refill_mark(GuestRange { base: DEPTH, len: 1 });
    verify(&rig, &arena, DEPTH, "depth", Err(IMAGE_REFILL_DEPTH_RANGE), (0, 1), true);
    // A depth-format image held as a sampled texture has no DB plane proof.
    let mut held = depth_entry(target, &regs);
    held.made = Made::Texture;
    held.depth_layout = None;
    rig.0.surf_insert(DEPTH, held);
    verify(&rig, &arena, DEPTH, "depth", Err(name::TARGET_DEPTH_LAYOUT_CHANGED), (0, 1), true);
    batch
}

pub(crate) fn target_materialization_routes() -> Vec<WitnessBatch> {
    use crate::gpu::offer::{Offer, Report};
    use crate::gpu::vk::test_failure::{Call, with_failures};

    let present = OneRun { base: COLOR_META, bytes: vec![0; 0x10000], save_holes: Vec::new() };
    let absent = OneRun { base: 0, bytes: Vec::new(), save_holes: Vec::new() };
    let mut scope = Scope::seal_fixture();
    for slot in 0..8 {
        let mut regs = Regs::new();
        for other in 0..8 {
            write(&mut regs, 0x28c70 + 0x3c * other, 0);
        }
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
        let mut bind = |regs: &Regs, begin, expected| {
            let mut rec = NoteRecorder::default();
            let mut holes = HoleList::default();
            let mut io = Io { arena: &present, rec: &mut rec, holes: &mut holes };
            let mut visit = Visit { at: AT, scope: &mut scope };
            let result = rig.0.bind_color_with::<true>(&mut io, regs, slot, begin, Some(&mut visit));
            assert_eq!(result.err(), expected);
        };
        bind(&regs, Some((FULL, 1)), None);
        drop(bind);
        rig.0.refills.meta.add(lo, hi, 0);
        // The null command buffer is a real recorder refusal in the copy route.
        let mut rec = NoteRecorder::default();
        let mut holes = HoleList::default();
        let mut io = Io { arena: &present, rec: &mut rec, holes: &mut holes };
        let mut visit = Visit { at: AT, scope: &mut scope };
        assert_eq!(rig.0.bind_color_with::<true>(&mut io, &regs, slot, None, Some(&mut visit)).err(),
            Some(COLOR_CLEAR_CHANGED));
        rig.0.refills.meta.take(lo, hi);
        assert!(rig.0.bind_color_with::<true>(&mut io, &regs, slot, None, Some(&mut visit)).is_ok());
        rig.0.refills.meta.add(lo, hi, 0x3131_3131);
        assert!(rig.0.bind_color_with::<true>(&mut io, &regs, slot, None, Some(&mut visit)).is_ok());
        rig.0.refill_mark(GuestRange { base: COLOR, len: 1 });
        assert_eq!(rig.0.bind_color_with::<true>(&mut io, &regs, slot, None, Some(&mut visit)).err(),
            Some(name::IMAGE_GUEST_BYTES_COMPRESSED));
        rig.0.active.surfaces.get_mut(&COLOR).unwrap().bound_writer =
            Some((rig.0.contents.frame_no, rig.0.contents.ledger.cmd));
        let mut changed = regs.clone();
        write(&mut changed, 0x28ec0 + 4 * slot, ((SIDE - 2) << 14) | (SIDE - 1));
        assert_eq!(rig.0.bind_color_with::<true>(&mut io, &changed, slot, None, Some(&mut visit)).err(),
            Some(name::SURFACE_ALIAS));
        let mut invalid = regs.clone();
        write(&mut invalid, 0x28c70 + 0x3c * slot, 0);
        assert_eq!(rig.0.bind_color_with::<true>(&mut io, &invalid, slot, None, Some(&mut visit)).err(),
            Some(name::TARGET_UNBOUND));
        // (case, the fill's memory is absent from the arena, the store carries): the last two run the partial fill whose source buffer cannot be placed.
        for (case, unplaced, carry) in [("partial_fill", false, false), ("value", false, false), ("metadata_size", false, false), ("shared", false, false),
            ("extent", false, false), ("partial_fill", true, false), ("partial_fill", true, true)] {
            let mut state = Rig::new();
            if carry {
                crate::gpu::native_frame::issue::seam::ImageStore::set_carry(&mut state.0, true);
            }
            let mut variants = regs.clone();
            let other = (slot + 1) % 8;
            if case == "metadata_size" {
                write(&mut variants, 0x28ee0 + 4 * slot, ctx_reg(&regs, 0x28ee0 + 4 * slot) | (1 << 13));
            }
            if case == "value" {
                // The native color table admits ALT swap on COLOR_8_8_8_8
                // UNORM. The DCC register clear only admits standard swap.
                write(&mut variants, 0x28c70 + 0x3c * slot, ctx_reg(&regs, 0x28c70 + 0x3c * slot) | (1 << 11));
            }
            if case == "shared" {
                write(&mut variants, 0x28c60 + 0x3c * other, ((COLOR + 0x20_000) >> 8) as u32);
                write(&mut variants, 0x28c70 + 0x3c * other, (10 << 2) | (1 << 28));
                write(&mut variants, 0x28c94 + 0x3c * other, (COLOR_META >> 8) as u32);
            }
            let asked = color_target_spec(&variants, slot).unwrap();
            let mut held = color_entry(TargetSpec { layers: if case == "extent" { 2 } else { asked.layers }, ..asked });
            cached_view(&mut held, asked);
            state.0.surf_insert(COLOR, held);
            let (lo, hi) = dcc_bind(&variants, slot, &asked).void_range();
            let hi = match case {
                "metadata_size" => lo + 4,
                "partial_fill" => hi - 4,
                _ => hi,
            };
            let value = if case == "value" { 0x2020_2020 } else { 0 };
            state.0.refills.meta.add(lo, hi, value);
            let mut rec = NoteRecorder::default();
            let mut holes = HoleList::default();
            let mut io = Io { arena: if unplaced { &absent } else { &present }, rec: &mut rec, holes: &mut holes };
            let mut visit = Visit { at: AT, scope: &mut scope };
            let result = state.0.bind_color_with::<true>(&mut io, &variants, slot, Some((FULL, 1)), Some(&mut visit));
            if unplaced && !carry {
                // Strict: the fill's source buffer cannot be placed, so the bind is refused before anything reaches the recorder.
                assert!(result.is_err(), "{case} unplaced strict");
                assert!(!rec.0.iter().any(|n| n == "image Color"), "{case} unplaced strict: {:?}", rec.0);
            } else if case == "partial_fill" {
                // A DCC fill that ends inside a block is placed by the key byte map (`metaclear::dcc_cells_in`) and its cells are cleared by a rendering
                // instance. This fixture's recorder hands out no command buffer, so the recording is refused by name, and the fill stays pending for the next
                // bind (nothing taken, nothing lost). Live, a null buffer always comes with the recorder's own `failed()` name.
                assert_eq!(result.err(), Some(COLOR_CLEAR_CHANGED), "{case}");
                assert!(rec.0.iter().any(|n| n == "image Color"), "{case}: the clear reached the recorder: {:?}", rec.0);
                assert!(!state.0.refills.meta.runs_meeting(lo, hi).is_empty(), "{case}: the fill is not taken");
                if unplaced {
                    // G487 carry: the missing placement only loses the ordering edge: the clear still reached the recorder, and the miss is counted.
                    let notes = crate::gpu::native_frame::issue::seam::ImageStore::take_stand_ins(&mut state.0);
                    assert!(notes.iter().any(|(n, _)| n == "stand_in:color_partial_fill_unplaced_owed"), "{case}: {notes:?}");
                }
            } else {
                assert!(result.is_ok(), "{case}: {:?}", result.err());
            }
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

    let regs = depth_regs(true, false);
    let target = depth_target_spec(&regs).unwrap();
    let mut depth_rig = Rig::new();
    let mut held = depth_entry(target, &regs);
    cached_view(&mut held, target);
    depth_rig.0.surf_insert(DEPTH, held);
    depth_rig.0.depth_bindings.stencil_of.insert(STENCIL, DEPTH);
    let mut rec = NoteRecorder::default();
    let mut holes = HoleList::default();
    let mut io = Io { arena: &absent, rec: &mut rec, holes: &mut holes };
    let mut visit = Visit { at: AT, scope: &mut scope };
    assert!(depth_rig.0.bind_depth_with::<true, false>(&mut io, &regs, false, Some(&mut visit)).is_ok());
    let mut bad = regs.clone();
    write(&mut bad, 0x28044, 1 | (31 << 4));
    assert!(depth_rig.0.bind_depth_with::<true, false>(&mut io, &bad, false, Some(&mut visit)).is_err());
    // (No depth format and no stencil plane: no surface to describe; the stencil alone maps since covdbz4.)
    write(&mut bad, 0x28040, 0);
    write(&mut bad, 0x28044, 0);
    assert!(depth_rig.0.bind_depth_with::<true, false>(&mut io, &bad, false, Some(&mut visit)).is_err());
    depth_rig.0.refill_mark(GuestRange { base: DEPTH, len: 1 });
    assert!(depth_rig.0.bind_depth_with::<true, false>(&mut io, &regs, false, Some(&mut visit)).is_err());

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
    // Vulkan creation/binding/view outcomes belong to the actual slot.
    // Start each attempt with a fresh store so it cannot use a cached view.
    for part in 0..=8 {
        let mut regs = if part == 8 { depth_regs(false, false) } else { Regs::new() };
        let base = if part == 8 {
            // D16_UNORM has no unrestricted-depth transfer prerequisite.
            write(&mut regs, 0x28040, (ctx_reg(&depth_regs(false, false), 0x28040) & !3) | 1);
            write(&mut regs, 0x28008, 1 << 13);
            DEPTH
        } else {
            write(&mut regs, 0x28c60 + 0x3c * part, (COLOR >> 8) as u32);
            write(&mut regs, 0x28c70 + 0x3c * part, 10 << 2);
            write(&mut regs, 0x28c6c + 0x3c * part, 1 << 13);
            write(&mut regs, 0x28ec0 + 4 * part, ((SIDE - 1) << 14) | (SIDE - 1));
            write(&mut regs, 0x28ee0 + 4 * part, (27 << 14) | (1 << 24) | (1 << 30));
            COLOR
        };
        let view_fault = if part == 8 { Call::DepthAttachmentView } else { Call::ColorAttachmentView };
        for fault in [None, Some(Call::CreateImage), Some(Call::BindImageMemory), Some(view_fault)] {
            let mut images = NativeImages::new();
            let mut rec = super::super::planes::fast_clear::Rec::new();
            let mut holes = HoleList::default();
            let mut io = Io { arena: &absent, rec: &mut rec, holes: &mut holes };
            let mut visit = Visit { at: AT, scope: &mut scope };
            let result = with_failures(fault.as_slice(), || {
                if part == 8 {
                    images.bind_depth_with::<true, false>(&mut io, &regs, false, Some(&mut visit)).map(|(surface, _)| surface)
                } else {
                    images.bind_color_with::<true>(&mut io, &regs, part, None, Some(&mut visit)).map(|(surface, _)| surface)
                }
            });
            assert_eq!(result.as_ref().err().copied(), fault.map(|_| name::IMAGE_CREATE));
            if let Ok(surface) = result {
                // A stale first layer does not force a transfer of layer 1.
                // An empty CPU mapping then refuses the requested cell, leaving
                // it owed for the final bind using the full mapped CPU source.
                let stride = images.active.surfaces[&base].layout.as_ref().unwrap().slice_size;
                images.refill_mark(GuestRange { base, len: 1 });
                assert!(images.target_refill::<true>(&mut io, base, 0, (1, 1), part as u8, Some(&mut visit)).is_ok());
                assert!(images.target_refill::<true>(&mut io, base, 0, (0, 1), part as u8, Some(&mut visit)).is_err());
                let cpu = OneRun { base, bytes: vec![0; stride as usize], save_holes: Vec::new() };
                let mut io = Io { arena: &cpu, rec: &mut rec, holes: &mut holes };
                let result = images.target_refill::<true>(&mut io, base, 0, (0, 1), part as u8, Some(&mut visit));
                assert_eq!(result, Ok(()));
                assert_eq!(images.active.surfaces[&base].image, surface.image);
            }
        }
    }
    {
        let mut regs = depth_regs(false, false);
        write(&mut regs, 0x28040, 1 | (24 << 4));
        let asked = depth_target_spec(&regs).unwrap();
        let color = color_target_spec(&color_regs(), 0).unwrap();
        let mut rig = Rig::new();
        let mut held = color_entry(TargetSpec { base: DEPTH, ..color });
        held.bound_writer = Some((rig.0.contents.frame_no, rig.0.contents.ledger.cmd));
        rig.0.surf_insert(DEPTH, held);
        let mut rec = NoteRecorder::default();
        let mut holes = HoleList::default();
        let mut io = Io { arena: &absent, rec: &mut rec, holes: &mut holes };
        let mut visit = Visit { at: AT, scope: &mut scope };
        assert_eq!(rig.0.bind_depth_with::<true, false>(&mut io, &regs, false, Some(&mut visit)).err(), Some(name::SURFACE_ALIAS));

        let mut images = NativeImages::new();
        let mut rec = super::super::planes::fast_clear::Rec::new();
        let mut io = Io { arena: &absent, rec: &mut rec, holes: &mut holes };
        let layout = refill::layout_of(asked.sw_mode, 14, asked.width, asked.height, 1, 1);
        let bytes = layout.slice_size;
        images.create(&mut io, Plan {
            base: DEPTH, format: vk::Format::R16_UNORM, width: asked.width, height: asked.height,
            layers: 1, levels: 1, samples: 1, sw_mode: asked.sw_mode, cube: false, volume: false, depth: 1,
            made: Made::Texture, layout: Ok(layout), slice_extent: Some(bytes), start_hole: None,
            stencil_hole: false, depth_layout: None, stencil_plane: None, view: None,
            dcc_saved: false, dcc_clear: None, skip_layers: 0, locations: false,
        }).unwrap();
        let source = images.active.surfaces[&DEPTH].image;
        let aspect = vk::ImageAspectFlags::COLOR;
        io.rec.image_use(source, aspect, Use::TransferDst);
        let range = vk::ImageSubresourceRange::default().aspect_mask(aspect).level_count(1).layer_count(1);
        let clear = vk::ClearColorValue { float32: [0.25, 0.0, 0.0, 0.0] };
        unsafe {
            ctx().device.cmd_clear_color_image(io.rec.cmd(), source, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &clear, &[range]);
        }
        images.contents.ledger.record_levels(DEPTH, 0, 0, (0, 1));
        let usage = vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST;
        let refusal = with_failures(&[Call::DeviceBuffer(usage)], || {
            images.bind_depth_with::<true, false>(&mut io, &regs, false, Some(&mut visit)).err()
        });
        assert_eq!(refusal, Some(name::IMAGE_UPLOAD));
    }
    scope.take_target_sealed()
}

use super::super::super::fixm2a2_writers::PrtApron;

/// The sparse target allocation (`draw.target.create_attempt.sparse_*`): a target over a PRT aperture, the sparse binder attached, on the machine's device.
pub(crate) fn target_sparse_allocation() -> Vec<WitnessBatch> {
    let _device = crate::mem::test_state::DEVICE.lock();
    crate::gpu::vk::init().expect("the sparse target fixture needs the Vulkan test device");
    let c = crate::gpu::vk::ctx();
    assert!(c.sparse.usable() && c.sparse.image2d, "this device offers no usable sparse 2D residency: {:?}", c.sparse);
    let mut scope = Scope::seal_fixture();
    for variant in 0..11u32 {
        // 0..=7 the color slots, 8 the plain depth target, 9 depth with a stencil plane, 10 depth with HTILE.
        let part = variant.min(8);
        let mut regs = if part == 8 { depth_regs(variant == 9, variant == 10) } else { Regs::new() };
        let base = if part == 8 {
            if variant == 8 {
                let z = (ctx_reg(&regs, 0x28040) & !3) | 1;
                write(&mut regs, 0x28040, z);
                write(&mut regs, 0x28008, 1 << 13);
            }
            DEPTH
        } else {
            write(&mut regs, 0x28c60 + 0x3c * part, (COLOR >> 8) as u32);
            write(&mut regs, 0x28c70 + 0x3c * part, 10 << 2);
            write(&mut regs, 0x28c6c + 0x3c * part, 1 << 13);
            write(&mut regs, 0x28ec0 + 4 * part, ((SIDE - 1) << 14) | (SIDE - 1));
            write(&mut regs, 0x28ee0 + 4 * part, (27 << 14) | (1 << 24) | (1 << 30));
            COLOR
        };
        let arena = PrtApron { lo: base - 0x1_0000, hi: base + 0x10_0000 };
        let mut images = NativeImages::new();
        super::super::super::fixm2a2_writers::attach_test_sparse(&mut images);
        let mut rec = super::super::planes::fast_clear::Rec::new();
        let mut holes = HoleList::default();
        let mut io = Io { arena: &arena, rec: &mut rec, holes: &mut holes };
        let mut visit = Visit { at: AT, scope: &mut scope };
        let made = if part == 8 {
            images.bind_depth_with::<true, false>(&mut io, &regs, false, Some(&mut visit)).map(|_| ())
        } else {
            images.bind_color_with::<true>(&mut io, &regs, part, None, Some(&mut visit)).map(|_| ())
        };
        assert!(made.is_ok(), "variant {variant}: {made:?}");
    }
    scope.take_target_sealed()
}

pub(crate) fn target_resize_routes() -> WitnessBatch {
    let _device = crate::mem::test_state::DEVICE.lock();
    crate::gpu::vk::init().expect("resize needs the Vulkan test device");
    let recorder = super::super::planes::fast_clear::Rec::new();
    let mut batch = WitnessBatch::default();
    let row = RowKey { family: "wifdraw", owner: "images/target_spec.rs::observe_target_bind",
        check: "draw.depth.resize_preflight", part: "8",
        prerequisite: "held depth needs more layers or sample-location recreation" };
    let regs = depth_regs(false, false);
    let target = depth_target_spec(&regs).unwrap();
    let mut rig = Rig::new();
    for samples in [1u32, 2, 4, 8] {
        let mut held = depth_entry(target, &regs);
        // Match the Entry and DepthLayout sample counts. For a multisample
        // allocation with custom locations, the recorder has no prior pattern.
        if samples != 1 {
            let mut sample_regs = regs.clone();
            let log_samples = samples.trailing_zeros();
            write(&mut sample_regs, 0x28040, ctx_reg(&regs, 0x28040) | (log_samples << 2));
            let target = depth_target_spec(&sample_regs).unwrap();
            held = depth_entry(target, &sample_regs);
            held.locations = true;
        }
        rig.0.surf_insert(DEPTH, held);
        for assumed in [true, false] {
            let (scenario, provenance) = if assumed {
                ("assume_depth_resize", Provenance::Premise { missing: "the target reaches resize",
                    preserved: "held layout and the recorder's real location history" })
            } else {
                ("depth_resize", Provenance::Device { offer: 0,
                    observation: "the actual recorder's history for the held image" })
            };
            let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(row, scenario, "depth_resize", "draw_target", provenance));
            let result = rig.0.admit_preflight_growth(&mut evaluation, DEPTH, 2, false, &recorder, || false);
            assert_eq!(result.err(), (samples > 1).then_some(name::IMAGE_DEPTH_LOCATIONS));
        }
    }
    batch
}

pub(crate) fn target_alias_routes() -> WitnessBatch {
    let mut batch = WitnessBatch::default();
    let row = RowKey { family: "wifdraw", owner: "images/target_spec.rs::target_with_clear",
        check: "draw.target.reshape_alias", part: "color slot or depth plane",
        prerequisite: "applicable target bind descendant" };
    for part in 0..=8 {
        let stencil_regs = depth_regs(true, false);
        let (target, make): (_, fn(TargetSpec, &Regs) -> Entry) = if part == 8 {
            (depth_target_spec(&depth_regs(false, false)).unwrap(), depth_entry)
        } else {
            (color_target_spec(&color_regs(), 0).unwrap(), |t, _| color_entry(t))
        };
        let bare_depth = depth_regs(false, false);
        let changed = TargetSpec { width: target.width * 2, ..target };
        let shape = |target| {
            let family = family_of(&make(target, &bare_depth));
            AskedShape { family, stencil: false, plane_of_held: false, write: true }
        };
        let first = shape(target);
        let second = shape(changed);
        let mut verify = |rig: &mut Rig, ask: &AskedShape, expected| {
            let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(row, "target_reshape", target_slot(part),
                "draw_target", Provenance::Exact { facts: "a writable target and the ordered active and parked image states" }));
            assert_eq!(rig.0.admit_reshape(&mut evaluation, target.base, ask), expected);
        };
        for overwritten in [false, true] {
            let mut rig = Rig::new();
            rig.0.surf_insert(target.base, make(target, &bare_depth));
            verify(&mut rig, &second, Ok(Some(false)));
            rig.0.surf_insert(target.base, make(changed, &bare_depth));
            if overwritten {
                rig.0.shadow_parked(target.base, target.base + 1);
            }
            verify(&mut rig, &first, Ok(overwritten.then_some(true)));
        }

        let mut rig = Rig::new();
        let mut first_entry = make(target, &bare_depth);
        first_entry.native_made = true;
        rig.0.surf_insert(target.base, first_entry);
        verify(&mut rig, &second, Ok(Some(true)));
        verify(&mut rig, &first, Err(name::SURFACE_ALIAS));

        let mut rig = Rig::new();
        let mut bound = make(target, &bare_depth);
        bound.bound_writer = Some((rig.0.contents.frame_no, rig.0.contents.ledger.cmd));
        rig.0.surf_insert(target.base, bound);
        verify(&mut rig, &second, Err(name::SURFACE_ALIAS));

        if part != 8 {
            let mut rig = Rig::new();
            let stencil = depth_target_spec(&stencil_regs).unwrap();
            rig.0.surf_insert(target.base, depth_entry(stencil, &stencil_regs));
            verify(&mut rig, &first, Ok(None));
        }
    }
    batch
}

/// fixm4gap: `draw.target.initial_contents` decided on its T input at the place the engine picks a target's first
/// contents (`target_with_clear`). A held colour target's bound cell was produced by one executed definite write in the
/// command's held executed-write view: the ready and reshape-refused branches are decided on that producer. A pending
/// metadata clear gives the contents and asks no producer; an ambiguous producer and an absent view make no T witness
/// and change nothing in the native result.
pub(crate) fn target_contents_writers() -> (Vec<WitnessBatch>, Vec<Input>) {
    use crate::gpu::native_frame::images::fixm2a2_writers::writer_recorder_for;
    use crate::gpu::native_frame::issue::allwhy::{WriterView, what_if::wifdraw::attach_t};
    use crate::gpu::native_frame::issue::allwhy::writer_log::{ReadVersion, Strength};
    use crate::gpu::native_frame::issue::seam::Unrun;
    use super::super::super::target_spec::{CONTENTS_ROW, CONTENTS_T_CLASS, CONTENTS_T_SCENARIO};
    use rdna::seal::InputKind::{Exact, Tainted};

    let present = OneRun { base: COLOR_META, bytes: vec![0; 0x10000], save_holes: Vec::new() };
    let mut regs = color_regs();
    write(&mut regs, 0x28c70, (10 << 2) | (1 << 28));
    let target = color_target_spec(&regs, 0).unwrap();
    let (lo, hi) = dcc_bind(&regs, 0, &target).void_range();
    let mut rig = Rig::new();
    let mut entry = color_entry(target);
    cached_view(&mut entry, target);
    rig.0.surf_insert(COLOR, entry);
    let cells = rig.0.target_contents_cells(&target);
    let [(bytes, ReadVersion::Ordered(resource))] = cells.as_slice() else { panic!("one ordered held cell: {cells:?}") };
    let range = GuestRange { base: bytes.start, len: bytes.end - bytes.start };
    let recorder = writer_recorder_for(range, *resource, None);
    let view = recorder.0.read_view(&Unrun::default()).expect("active WhatIf index");
    let later = writer_recorder_for(range, *resource, Some(Strength::May));
    let ambiguous = later.0.read_view(&Unrun::default()).expect("active WhatIf index");
    let writer = attach_t::attachment_writer(&view, &cells, &mut Default::default()).expect("one known producer");
    assert_eq!(attach_t::attachment_writer(&ambiguous, &cells, &mut Default::default()).err(), Some("writer_ambiguous"));
    let expected = Input {
        row: CONTENTS_ROW, scenario: CONTENTS_T_SCENARIO, class: CONTENTS_T_CLASS,
        occurrence: Occurrence { command: AT.cmd(), version: AT.seq, generation: writer.generation },
        run: Run::Fixture, provenance: writer.provenance.clone(), device_offer: 0, specialization: "draw_target",
    };

    let mut scope = Scope::seal_fixture();
    let mut bind = |rig: &mut Rig, regs: &Regs, begin, view: Option<&WriterView>, scope: &mut Scope| {
        scope.attachment_writers = view.cloned();
        let mut rec = NoteRecorder::default();
        let mut holes = HoleList::default();
        let mut io = Io { arena: &present, rec: &mut rec, holes: &mut holes };
        let mut visit = Visit { at: AT, scope: &mut *scope };
        let result = rig.0.bind_color_with::<true>(&mut io, regs, 0, begin, Some(&mut visit)).map(|_| ());
        drop(visit);
        scope.attachment_writers = None;
        let (branch, input) = scope.last_target_event(CONTENTS_ROW).expect("an initial_contents evaluation");
        (result, (branch, input.provenance.kind(), input))
    };
    const READY: &str = "draw.target.initial_contents.ready";
    const RESHAPE: &str = "draw.target.initial_contents.reshape_refused";

    // A pending metadata clear gives the first contents: no producer is asked, the decision stays on its exact input.
    rig.0.refills.meta.add(lo, hi, 0);
    let (result, (branch, kind, _)) = bind(&mut rig, &regs, Some((FULL, 1)), Some(&view), &mut scope);
    assert_eq!((result, branch, kind), (Ok(()), READY, Exact));
    rig.0.refills.meta.take(lo, hi);
    // The held cell keeps what the executed command wrote: decided on its one known producer.
    let (result, (branch, kind, input)) = bind(&mut rig, &regs, None, Some(&view), &mut scope);
    assert_eq!((result, branch, kind), (Ok(()), READY, Tainted));
    assert_eq!(input, expected);
    // Must change nothing: no view, the same result on the exact input.
    let (result, (branch, kind, _)) = bind(&mut rig, &regs, None, None, &mut scope);
    assert_eq!((result, branch, kind), (Ok(()), READY, Exact));
    // A later MAY write over the cell: the named refusal makes no T witness; the native result is unchanged.
    let (result, (branch, kind, _)) = bind(&mut rig, &regs, None, Some(&ambiguous), &mut scope);
    assert_eq!((result, branch, kind), (Ok(()), READY, Exact));
    // Another shape over the held image this command already bound for writing: refused, on the same producer.
    rig.0.active.surfaces.get_mut(&COLOR).unwrap().bound_writer = Some((rig.0.contents.frame_no, rig.0.contents.ledger.cmd));
    let mut changed = regs.clone();
    write(&mut changed, 0x28ec0, ((SIDE - 2) << 14) | (SIDE - 1));
    let (result, (branch, kind, input)) = bind(&mut rig, &changed, None, Some(&view), &mut scope);
    assert_eq!((result, branch, kind), (Err(name::SURFACE_ALIAS), RESHAPE, Tainted));
    assert_eq!(input, expected);
    let (result, (branch, kind, _)) = bind(&mut rig, &changed, None, None, &mut scope);
    assert_eq!((result, branch, kind), (Err(name::SURFACE_ALIAS), RESHAPE, Exact));
    drop(bind);
    drop((recorder, later));
    (scope.take_target_sealed(), vec![expected])
}

#[test]
fn fixm4gap_target_contents_writers() {
    let (batches, expected) = target_contents_writers();
    let tainted: std::collections::BTreeSet<_> = batches.iter().flat_map(|batch| batch.events())
        .filter(|(_, _, input)| input.provenance.kind() == rdna::seal::InputKind::Tainted)
        .map(|(witness, _, input)| {
            assert_eq!(input, &expected[0], "every T witness was decided on the one known producer");
            witness.branch()
        }).collect();
    assert_eq!(tainted.into_iter().collect::<Vec<_>>(),
        ["draw.target.initial_contents.ready", "draw.target.initial_contents.reshape_refused"]);
}

/// fixm4gap: the retired kinds of `catalogue/retired.tsv` this module proves. `draw.target.unattempted_device_result`
/// T: the replay creates every target on the GPU at its bind, so its device result is the bind's own answer.
pub(crate) fn target_kind_retirements() -> Vec<crate::seal_audit::RetiredKindProof<'static>> {
    crate::seal_audit::retired::kind_proofs("wifdraw", |test| (test == "device_result_is_the_bind_commands_own_answer")
        .then_some((|| *std::sync::OnceLock::get_or_init(&DEVICE_ANSWER, device_result_is_the_bind_commands_own_answer)) as fn() -> bool))
}

static DEVICE_ANSWER: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

/// Every device-result evaluation the native target creation makes (every colour slot and the depth target, with and
/// without an injected create, bind or view failure) is the device's own answer at the binding command (`G`, the bind's
/// occurrence), and both the created and the failed branch are reached. No evaluation is made on an earlier command's
/// result (`T`), so that kind has no input to register.
fn device_result_is_the_bind_commands_own_answer() -> bool {
    use super::super::super::target_spec::DEVICE_RESULT_ROW;
    let mut branches = std::collections::BTreeSet::new();
    for (witness, _, input) in target_materialization_routes().iter().flat_map(|batch| batch.events()) {
        if input.row != DEVICE_RESULT_ROW {
            continue;
        }
        if input.provenance.kind() != rdna::seal::InputKind::Device || input.occurrence.command != AT.cmd() {
            return false;
        }
        branches.insert(witness.branch());
    }
    branches.into_iter().collect::<Vec<_>>() == ["draw.target.device_view.created", "draw.target.device_view.failed"]
}

#[test]
fn fixm4gap_retired_device_result_kind() {
    let proofs = target_kind_retirements();
    assert_eq!(proofs.len(), 1, "one retired kind in retired.tsv");
    assert_eq!((proofs[0].row, proofs[0].kind), (super::super::super::target_spec::DEVICE_RESULT_ROW, rdna::seal::InputKind::Tainted));
    assert!((proofs[0].executable)(), "the device result is the bind command's own answer");
}

/// covcb2m3: the fast clear through CMASK runs in live play and in the strict replay. The two are two instances of one bind (`bind_color`, the
/// production path; `bind_color_with::<true>`, the replay that reads the same fill and registers); a CMASK plane's all zero word is a clear job in both,
/// for a one sample target (`CMASK_NOAA_COLOR_CLEAR_REG`) and a multisampled one (`CMASK_MSAA_FMASK_CLEAR_0_COLOR_CLEAR_REG`), the colour is the clear
/// registers' (CB_COLORn_CLEAR_WORD0/1 as 8 bit unorm), and claiming the job takes the fill. A code that leaves the colours as they are is no job and no
/// hole in either path, and a code that is no clear and no expansion names the image (`target_cmask_code_unnamed`) in both.
#[test]
fn covcb2m3_cmask_fast_clear_runs_in_live_play_and_the_strict_replay() {
    use crate::gpu::native_frame::images::ImageStore as _;
    use crate::gpu::native_frame::metaclear;
    const CMASK: u64 = 0x60_0000;
    let arena = OneRun { base: CMASK, bytes: vec![0; 0x1000], save_holes: Vec::new() };
    let colour = [1u32, 2, 3, 4].map(|v| (v as f32 / 255.0).to_bits());
    for log2 in [0u32, 2] {
        let mut regs = color_regs();
        write(&mut regs, 0x28c70, (10 << 2) | (1 << 13));
        write(&mut regs, 0x28c74, (log2 << 12) | (log2 << 15));
        write(&mut regs, 0x28ee0, (24 << 14) | (1 << 24) | (1 << 26));
        write(&mut regs, 0x28c7c, (CMASK >> 8) as u32);
        write(&mut regs, 0x28c8c, 0x0403_0201);
        write(&mut regs, 0x28c90, 0);
        let target = color_target_spec(&regs, 0).unwrap();
        assert_eq!(target.samples, 1 << log2);
        let nibbles = |n: u32| n * 0x1111_1111;
        let unchanged = if log2 == 0 { nibbles(0xF) } else { nibbles(0xE) };
        // (word, is a clear job, names the image)
        for (word, job, hole) in [(0u32, true, None), (unchanged, false, None), (nibbles(0x5), false, Some(metaclear::name::CMASK_CODE_UNNAMED))] {
            for strict in [false, true] {
                let mut rig = Rig::new();
                let mut entry = color_entry(target);
                cached_view(&mut entry, target);
                rig.0.surf_insert(COLOR, entry);
                rig.0.refills.meta.add(CMASK, CMASK + 0x1000, word);
                let mut rec = NoteRecorder::default();
                let mut holes = HoleList::default();
                let mut io = Io { arena: &arena, rec: &mut rec, holes: &mut holes };
                let mut scope = Scope::seal_fixture();
                let mut visit = Visit { at: AT, scope: &mut scope };
                let bound = if strict {
                    rig.0.bind_color_with::<true>(&mut io, &regs, 0, Some((FULL, 1)), Some(&mut visit))
                } else {
                    rig.0.bind_color(&mut io, &regs, 0, Some((FULL, 1)))
                };
                let (_, deferred) = bound.unwrap_or_else(|why| panic!("{word:#x} {log2} strict {strict}: {why}"));
                let case = format!("word {word:#x}, samples {}, strict {strict}", 1 << log2);
                assert_eq!(deferred.is_some(), job, "{case}");
                if let Some(clear) = deferred {
                    assert_eq!(clear.bits(), colour, "{case}");
                    assert!(rig.0.refills.meta.find(CMASK, CMASK + 0x1000) != metaclear::Found::None, "{case}: the fill is taken when the pass claims the clear");
                    assert!(rig.0.begin_color_pass(&[], FULL, &[clear], None, &mut |_| {}).is_ok(), "{case}");
                    rig.0.finish_color_clears(&[clear], None);
                }
                assert_eq!(rig.0.refills.meta.find(CMASK, CMASK + 0x1000), metaclear::Found::None, "{case}: the fill is gone");
                let entry = &rig.0.active.surfaces[&COLOR];
                assert_eq!(entry.pending.iter().any(|n| Some(n.as_str()) == hole), hole.is_some(), "{case}: {:?}", entry.pending);
            }
        }
    }
}

/// covcb2m3: a CMASK fill of some of the plane's blocks takes the pixel-area route (`partclear.rs`), in live play and in the strict replay. The fixture
/// records no command buffer, so a clearing piece stops at the recorder with `color_attachment_clear_changed_before_recording` (the route was entered:
/// the fill is no longer the whole-fill hole `target_meta_fill_partial`), a piece with no answer keeps its own name, and a piece that leaves the colours
/// alone is taken with no hole.
#[test]
fn covcb2m3_partial_cmask_fill_takes_the_pixel_area_route() {
    use crate::gpu::native_frame::metaclear;
    const CMASK: u64 = 0x60_0000;
    let arena = OneRun { base: CMASK, bytes: vec![0; 0x2000], save_holes: Vec::new() };
    let mut regs = color_regs();
    // 2048 by 512, one sample: two CMASK blocks of 1024 by 512 pixels.
    write(&mut regs, 0x28ec0, (2047 << 14) | 511);
    write(&mut regs, 0x28c70, (10 << 2) | (1 << 13));
    write(&mut regs, 0x28ee0, (24 << 14) | (1 << 24) | (1 << 26));
    write(&mut regs, 0x28c7c, (CMASK >> 8) as u32);
    write(&mut regs, 0x28c8c, 0x0403_0201);
    let target = color_target_spec(&regs, 0).unwrap();
    assert_eq!(super::super::super::target_spec::cmask_bind(&regs, 0, &target).size, Ok(0x2000));
    let nibbles = |n: u32| n * 0x1111_1111;
    // (fills as (offset, length, word), the image's hole)
    let cases: [(&[(u64, u64, u32)], Option<&str>); 5] = [
        (&[(0, 0x1000, 0)], Some(super::super::super::target_spec::COLOR_CLEAR_CHANGED)),
        (&[(0x1000, 0x1000, 0)], Some(super::super::super::target_spec::COLOR_CLEAR_CHANGED)),
        // Half a block clears the tiles its bytes hold (covcb2m4, addrlib's CMASK pattern table): the route is entered. (A run that is no whole dwords is named in `partclear.rs`'s own test.)
        (&[(0, 0x800, 0)], Some(super::super::super::target_spec::COLOR_CLEAR_CHANGED)),
        (&[(0, 0x1000, nibbles(0xC))], Some(metaclear::name::CMASK_CODE_UNNAMED)),
        (&[(0, 0x1000, nibbles(0xF)), (0x1000, 0x1000, nibbles(0xF))], None),
    ];
    for (fills, hole) in cases {
        for strict in [false, true] {
            let mut rig = Rig::new();
            let mut entry = color_entry(target);
            cached_view(&mut entry, target);
            rig.0.surf_insert(COLOR, entry);
            for &(at, len, word) in fills {
                rig.0.refills.meta.add(CMASK + at, CMASK + at + len, word);
            }
            let mut rec = NoteRecorder::default();
            let mut holes = HoleList::default();
            let mut io = Io { arena: &arena, rec: &mut rec, holes: &mut holes };
            let mut scope = Scope::seal_fixture();
            let mut visit = Visit { at: AT, scope: &mut scope };
            let bound = if strict {
                rig.0.bind_color_with::<true>(&mut io, &regs, 0, Some((FULL, 1)), Some(&mut visit))
            } else {
                rig.0.bind_color(&mut io, &regs, 0, Some((FULL, 1)))
            };
            let case = format!("{fills:?} strict {strict}");
            let (_, deferred) = bound.unwrap_or_else(|why| panic!("{case}: {why}"));
            assert!(deferred.is_none(), "{case}: a partial fill is no pass-begin clear");
            assert_eq!(rig.0.refills.meta.find(CMASK, CMASK + 0x2000), metaclear::Found::None, "{case}: the fill is taken");
            let entry = &rig.0.active.surfaces[&COLOR];
            match hole {
                Some(h) => assert!(entry.pending.iter().any(|n| n == h), "{case}: {:?}", entry.pending),
                None => assert!(!entry.pending.iter().any(|n| n.starts_with("target_cmask") || n.starts_with("target_meta") || n.starts_with("target_fmask")
                    || n == "color_attachment_clear_changed_before_recording"), "{case}: {:?}", entry.pending),
            }
        }
    }
}

/// fixlive8c: the pixel clears of a partial CMASK fill are graphics-only work (a render pass and `vkCmdClearAttachments`: VUID-vkCmdBeginRendering-commandBuffer-cmdpool,
/// VUID-vkCmdClearAttachments-commandBuffer-cmdpool). Made-up device reports: a graphics queue (the clear reaches the recorder, which hands out no command buffer here,
/// so the old name stays), a live compute queue that offers a graphics side batch (the same, with one side batch opened and closed), and one that offers none (the new
/// name `color_attachment_clear_graphics_queue`, nothing opened). A fill that leaves the colours as they are records nothing and begins no scope, at every report.
#[test]
fn fixlive8c_partial_cmask_clear_follows_the_queue_offer() {
    use crate::gpu::native_frame::metaclear;
    use crate::gpu::native_frame::issue::seam::{BufRef, Recorder, Use};
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Report { Graphics, Side, None }
    struct Queue { report: Report, scopes: u32, begun: u32, opened: u32, ended: u32, open: bool }
    impl Recorder for Queue {
        fn cmd(&mut self) -> vk::CommandBuffer { vk::CommandBuffer::null() }
        fn buffer_use(&mut self, _: BufRef, _: Use) {}
        fn image_use(&mut self, _: vk::Image, _: vk::ImageAspectFlags, _: Use) {}
        fn cp_write(&mut self, _: BufRef, _: &[u32]) -> Result<(), &'static str> { Ok(()) }
        fn cp_copy(&mut self, _: BufRef, _: BufRef) -> Result<(), &'static str> { Ok(()) }
        fn cp_fill(&mut self, _: BufRef, _: u32) -> Result<(), &'static str> { Ok(()) }
        fn read_back(&mut self, _: BufRef, _: &mut [u8]) -> Result<(), &'static str> { Err("no_device") }
        fn graphics_queue(&self) -> bool { self.report == Report::Graphics }
        fn graphics_work_offered(&self) -> bool { self.report != Report::None }
        fn graphics_work(&mut self) -> bool {
            if self.report == Report::Graphics || self.open { return true }
            if self.report == Report::Side && self.scopes > 0 { self.open = true; self.opened += 1; return true }
            false
        }
        fn side_scope_begin(&mut self) { self.scopes += 1; self.begun += 1 }
        fn side_scope_end(&mut self) -> Result<(), &'static str> {
            self.scopes -= 1;
            if self.scopes == 0 && std::mem::take(&mut self.open) { self.ended += 1 }
            Ok(())
        }
    }
    const CMASK: u64 = 0x60_0000;
    let arena = OneRun { base: CMASK, bytes: vec![0; 0x2000], save_holes: Vec::new() };
    let mut regs = color_regs();
    write(&mut regs, 0x28ec0, (2047 << 14) | 511);
    write(&mut regs, 0x28c70, (10 << 2) | (1 << 13));
    write(&mut regs, 0x28ee0, (24 << 14) | (1 << 24) | (1 << 26));
    write(&mut regs, 0x28c7c, (CMASK >> 8) as u32);
    write(&mut regs, 0x28c8c, 0x0403_0201);
    let target = color_target_spec(&regs, 0).unwrap();
    let nibbles = |n: u32| n * 0x1111_1111;
    // (the fills as (offset, length, word), whether a clear is recorded)
    let cases: [(&[(u64, u64, u32)], bool); 2] = [
        (&[(0, 0x1000, 0)], true),
        (&[(0, 0x1000, nibbles(0xF)), (0x1000, 0x1000, nibbles(0xF))], false),
    ];
    for (fills, clears) in cases {
        for report in [Report::Graphics, Report::Side, Report::None] {
            let mut rig = Rig::new();
            let mut entry = color_entry(target);
            cached_view(&mut entry, target);
            rig.0.surf_insert(COLOR, entry);
            for &(at, len, word) in fills {
                rig.0.refills.meta.add(CMASK + at, CMASK + at + len, word);
            }
            let mut rec = Queue { report, scopes: 0, begun: 0, opened: 0, ended: 0, open: false };
            let mut holes = HoleList::default();
            let mut io = Io { arena: &arena, rec: &mut rec, holes: &mut holes };
            let case = format!("{fills:?} {report:?}");
            rig.0.bind_color(&mut io, &regs, 0, Some((FULL, 1))).unwrap_or_else(|why| panic!("{case}: {why}"));
            assert_eq!(rig.0.refills.meta.find(CMASK, CMASK + 0x2000), metaclear::Found::None, "{case}: the fill is taken");
            let pending = &rig.0.active.surfaces[&COLOR].pending;
            let has = |n: &str| pending.iter().any(|p| p == n);
            let (old, new) = (super::super::super::target_spec::COLOR_CLEAR_CHANGED, super::super::super::target_spec::COLOR_CLEAR_QUEUE);
            let side = u32::from(report == Report::Side);
            if clears {
                assert_eq!((has(old), has(new)), (report != Report::None, report == Report::None), "{case}: {pending:?}");
                assert_eq!((rec.begun, rec.opened, rec.ended), (u32::from(report != Report::None), side, side), "{case}");
            } else {
                assert!(!has(old) && !has(new), "{case}: {pending:?}");
                assert_eq!((rec.begun, rec.opened, rec.ended), (0, 0, 0), "{case}: nothing recorded, no scope");
            }
            assert_eq!(rec.scopes, 0, "{case}");
        }
    }
}

/// covcb2m3: a fill that maps samples to other samples is a gather of the samples (`samplemap.rs`), in live play and in the strict replay. The FMASK plane's
/// identity map and the CMASK's "colours expanded" code change nothing and name nothing; any other map, and CMASK "FMASK cleared to 0" with no clear beside it,
/// take the gather route (the fixture's image has no storage use, so the route ends in the device's own name, `image_msaa_storage_unsupported`, and the
/// fill is taken); a word that has no map names its own hole; a map over part of a block is `target_meta_fill_partial`.
#[test]
fn covcb2m3_sample_maps_are_gathered_in_live_play_and_the_strict_replay() {
    use crate::gpu::native_frame::metaclear;
    const FMASK: u64 = 0x70_0000;
    const CMASK: u64 = 0x60_0000;
    let arena = OneRun { base: CMASK, bytes: vec![0; 0x1000], save_holes: Vec::new() };
    let nibbles = |n: u32| n * 0x1111_1111;
    // (what the fill is on, (offset, length, word) fills, the image's hole)
    let cases: [(&str, &[(u64, u64, u32)], Option<&str>); 8] = [
        ("fmask", &[(0, 0x10000, 0xE4E4_E4E4)], None),
        ("fmask", &[(0, 0x10000, 0)], Some(crate::gpu::native_frame::images::name::IMAGE_MSAA_STORAGE)),
        ("fmask", &[(0, 0x10000, 0x1B1B_1B1B)], Some(crate::gpu::native_frame::images::name::IMAGE_MSAA_STORAGE)),
        // Bytes that differ (covcb2m4): each lane's pixels are placed by the FMASK's own pattern and gathered, so the route ends where the others end.
        ("fmask", &[(0, 0x10000, 0xE4E4_E4E5)], Some(crate::gpu::native_frame::images::name::IMAGE_MSAA_STORAGE)),
        // Half a block holds the pixels its bytes lie on (covcb2m4): the second half is a gather, so the route ends where the others end.
        ("fmask", &[(0, 0x8000, 0xE4E4_E4E4), (0x8000, 0x8000, 0)], Some(crate::gpu::native_frame::images::name::IMAGE_MSAA_STORAGE)),
        ("cmask", &[(0, 0x1000, nibbles(0xC))], Some(crate::gpu::native_frame::images::name::IMAGE_MSAA_STORAGE)),
        ("cmask", &[(0, 0x1000, nibbles(0xE))], None),
        ("cmask", &[(0, 0x1000, nibbles(0x4))], Some(metaclear::name::CMASK_CODE_UNNAMED)),
    ];
    for (plane, fills, hole) in cases {
        for strict in [false, true] {
            let mut regs = color_regs();
            write(&mut regs, 0x28c74, (2 << 12) | (2 << 15));
            write(&mut regs, 0x28ee0, (24 << 14) | (24 << 19) | (1 << 24) | (1 << 26));
            write(&mut regs, 0x28c8c, 0x0403_0201);
            write(&mut regs, 0x28c90, 0);
            if plane == "fmask" {
                // COMPRESSION names both planes (`colorproof::aux_planes`): the CMASK is bound too, with no fill.
                write(&mut regs, 0x28c70, (10 << 2) | (1 << 14));
                write(&mut regs, 0x28c7c, (CMASK >> 8) as u32);
                write(&mut regs, 0x28c84, (FMASK >> 8) as u32);
            } else {
                write(&mut regs, 0x28c70, (10 << 2) | (1 << 13));
                write(&mut regs, 0x28c7c, (CMASK >> 8) as u32);
            }
            let target = color_target_spec(&regs, 0).unwrap();
            assert_eq!(target.samples, 4);
            let base = if plane == "fmask" { FMASK } else { CMASK };
            let mut rig = Rig::new();
            let mut entry = color_entry(target);
            cached_view(&mut entry, target);
            rig.0.surf_insert(COLOR, entry);
            for &(at, len, word) in fills {
                rig.0.refills.meta.add(base + at, base + at + len, word);
            }
            let mut rec = NoteRecorder::default();
            let mut holes = HoleList::default();
            let mut io = Io { arena: &arena, rec: &mut rec, holes: &mut holes };
            let mut scope = Scope::seal_fixture();
            let mut visit = Visit { at: AT, scope: &mut scope };
            let bound = if strict {
                rig.0.bind_color_with::<true>(&mut io, &regs, 0, Some((FULL, 1)), Some(&mut visit))
            } else {
                rig.0.bind_color(&mut io, &regs, 0, Some((FULL, 1)))
            };
            let case = format!("{plane} {fills:?} strict {strict}");
            let (_, deferred) = bound.unwrap_or_else(|why| panic!("{case}: {why}"));
            assert!(deferred.is_none(), "{case}: a gather is no pass-begin clear");
            assert_eq!(rig.0.refills.meta.find(base, base + 0x10000), metaclear::Found::None, "{case}: the fill is taken");
            let entry = &rig.0.active.surfaces[&COLOR];
            match hole {
                Some(h) => assert!(entry.pending.iter().any(|n| n == h), "{case}: {:?}", entry.pending),
                None => assert!(!entry.pending.iter().any(|n| n.starts_with("target_cmask") || n.starts_with("target_meta") || n.starts_with("target_fmask")
                    || n.starts_with("image_msaa") || n == "color_attachment_clear_changed_before_recording"), "{case}: {:?}", entry.pending),
            }
        }
    }
}
