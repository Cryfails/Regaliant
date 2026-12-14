use super::*;
use crate::seal_example::other_entry;
use rdna::seal::{Evaluation, Off, On};
use rdna::seal_example::{TooLarge, candidate, checked_entry};
use std::io::Write as _;

mod memory;

#[path = "fiximgc_live_only.rs"]
mod fiximgc_live_only;

const EXAMPLE: &str = include_str!("../gpu/native_frame/issue/allwhy/catalogue/example.seal.tsv");
const CHECKED: RowKey<'static> = RowKey {
    family: "example",
    owner: "seal_example.rs::checked",
    check: "example.checked",
    part: "0",
    prerequisite: "example input supplied",
};
const OTHER: RowKey<'static> = RowKey {
    owner: "seal_example.rs::other",
    check: "example.other",
    ..CHECKED
};
const SOURCE: &str = "seal_example.rs: integer bound";

fn input(row: RowKey<'static>, class: &'static str, provenance: Provenance) -> Input {
    Input {
        row,
        scenario: "observed",
        class,
        occurrence: Occurrence {
            command: 4,
            version: 8,
            generation: 2,
        },
        run: Run::Fixture,
        provenance,
        device_offer: 9,
        specialization: "example unsigned operand",
    }
}

fn exact() -> Provenance {
    Provenance::Exact {
        facts: "example caller integer",
    }
}

fn example_rows() -> [Row<'static>; 2] {
    [
        Row {
            key: CHECKED,
            kinds: "E",
            source: SOURCE,
            retired: false,
        },
        Row {
            key: OTHER,
            kinds: "E",
            source: SOURCE,
            retired: false,
        },
    ]
}

fn registered() -> Vec<Entry<'static>> {
    rdna::seal::registry::parse("example", EXAMPLE).unwrap()
}

fn check_example(batch: &WitnessBatch, entries: &[Entry<'_>]) -> Audit {
    verify(
        example_rows(),
        entries,
        [batch],
        AuditMode::UNIT,
        &Proofs::default(),
    )
    .unwrap()
}

fn assert_reason(audit: &Audit, row: &str, branch: &str, reason: Missing) {
    assert!(
        audit.missing().iter().any(|line| line.contains(row)
            && line.contains(branch)
            && line.contains(&format!("{reason:?}"))),
        "{}",
        audit.report()
    );
}

#[test]
fn correct_native_pair_and_unchanged_off() {
    let mut batch = WitnessBatch::default();
    for (value, class, expected) in [(7, "small", Ok(8)), (8, "large", Err(TooLarge))] {
        let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(CHECKED, class, exact()));
        assert_eq!(checked_entry(&mut evaluation, value), expected);
        let mut state = ();
        let mut off =
            Evaluation::<Off>::begin(&mut state, || panic!("Off evaluated the operand provider"));
        assert_eq!(checked_entry(&mut off, value), expected);
    }

    assert_eq!(std::mem::size_of::<Evaluation<'_, Off>>(), 0);
    assert_eq!(
        std::mem::size_of::<<Off as rdna::seal::EvaluationPolicy>::Batch>(),
        0
    );
    let bindings = registered();
    let audit = check_example(&batch, &bindings);
    assert_eq!(audit.families["example"].witnessed, 1);
    assert_eq!(audit.families["example"].gaps, 1); // The other predicate never ran.
    assert_eq!(
        batch
            .events()
            .map(|(w, _, _)| w.outcome())
            .collect::<Vec<_>>(),
        [Outcome::Pass, Outcome::Fail]
    );
}

#[test]
fn two_native_predicates_cannot_supply_each_others_pair() {
    let mut batch = WitnessBatch::default();
    {
        let mut evaluation =
            Evaluation::<On>::begin(&mut batch, || input(CHECKED, "small", exact()));
        assert_eq!(checked_entry(&mut evaluation, 7), Ok(8));
    }
    {
        let mut evaluation =
            Evaluation::<On>::begin(&mut batch, || input(CHECKED, "large", exact()));
        assert_eq!(other_entry(&mut evaluation, 8), Err(TooLarge));
    }
    let audit = check_example(&batch, &registered());
    assert_reason(
        &audit,
        CHECKED.check,
        "branch=example.checked.fail",
        Missing::WrongPredicate,
    );
}

#[test]
fn actual_outcome_and_input_kind_must_match() {
    let mut batch = WitnessBatch::default();
    {
        let mut evaluation =
            Evaluation::<On>::begin(&mut batch, || input(CHECKED, "large", exact()));
        assert_eq!(checked_entry(&mut evaluation, 7), Ok(8));
    }
    let audit = check_example(&batch, &registered());
    assert_reason(
        &audit,
        CHECKED.check,
        "branch=example.checked.fail",
        Missing::WrongOutcome,
    );

    let mut batch = WitnessBatch::default();
    {
        let mut evaluation = Evaluation::<On>::begin(&mut batch, || {
            input(
                CHECKED,
                "small",
                Provenance::Premise {
                    missing: "a different premise",
                    preserved: "other input facts",
                },
            )
        });
        assert_eq!(checked_entry(&mut evaluation, 7), Ok(8));
    }
    let audit = check_example(&batch, &registered());
    assert_reason(
        &audit,
        CHECKED.check,
        "branch=example.checked.pass",
        Missing::WrongInputKind,
    );
}

#[test]
fn discarded_binding_and_dropped_candidate_give_no_evidence() {
    let mut batch = WitnessBatch::default();
    {
        let mut evaluation =
            Evaluation::<On>::begin(&mut batch, || input(CHECKED, "small", exact()));
        let binding = candidate(&mut evaluation, 7);
        assert_eq!(binding, Ok(8)); // The placement returned but was never used.
    }
    {
        let mut evaluation =
            Evaluation::<On>::begin(&mut batch, || input(CHECKED, "large", exact()));
        assert_eq!(candidate(&mut evaluation, 8), Err(TooLarge));
        drop(evaluation); // The failed candidate did not stop the outer native operation.
    }
    assert_eq!(batch.events().count(), 0);
    let audit = check_example(&batch, &registered());
    assert_reason(
        &audit,
        CHECKED.check,
        "branch=example.checked.pass",
        Missing::NoCommittedEvaluation,
    );
    assert_reason(
        &audit,
        CHECKED.check,
        "branch=example.checked.fail",
        Missing::NoCommittedEvaluation,
    );

    // Through the consuming outer entry, the same early refusal does stop the operation.
    {
        let mut evaluation =
            Evaluation::<On>::begin(&mut batch, || input(CHECKED, "large", exact()));
        assert_eq!(checked_entry(&mut evaluation, 8), Err(TooLarge));
    }
    let events: Vec<_> = batch.events().collect();
    assert_eq!(events.len(), 1);
    assert_eq!(events[0].0.outcome(), Outcome::Fail);
    assert_eq!(events[0].1, 2);
    let audit = check_example(&batch, &registered());
    assert_reason(
        &audit,
        CHECKED.check,
        "branch=example.checked.pass",
        Missing::WrongClass,
    );
    assert!(
        !audit
            .missing()
            .iter()
            .any(|line| line.contains("branch=example.checked.fail"))
    );
}

#[test]
fn witness_cannot_move_between_slots_or_runs() {
    let mut batch = WitnessBatch::default();
    let new_slot = RowKey {
        part: "1",
        ..CHECKED
    };
    {
        let mut evaluation =
            Evaluation::<On>::begin(&mut batch, || input(new_slot, "small", exact()));
        assert_eq!(checked_entry(&mut evaluation, 7), Ok(8));
    }
    let rows = [
        Row {
            key: new_slot,
            kinds: "E",
            source: SOURCE,
            retired: false,
        },
        Row {
            key: CHECKED,
            kinds: "E",
            source: SOURCE,
            retired: false,
        },
        Row {
            key: OTHER,
            kinds: "E",
            source: SOURCE,
            retired: false,
        },
    ];
    let entries = registered();
    let audit = verify(
        rows,
        &entries,
        [&batch],
        AuditMode::UNIT,
        &Proofs::default(),
    )
    .unwrap();
    assert_reason(
        &audit,
        CHECKED.check,
        "branch=example.checked.pass",
        Missing::NoCommittedEvaluation,
    );

    let mut replay = input(new_slot, "small", exact());
    replay.run = Run::Replay { capture: 11 };
    let entries: Vec<_> = registered()
        .into_iter()
        .filter_map(|mut entry| {
            if entry.row != CHECKED || entry.class != "small" {
                return None;
            }
            entry.row = new_slot;
            Some(entry)
        })
        .collect();
    let audit = verify(
        rows,
        &entries,
        [&batch],
        AuditMode::Replay {
            capture: 11,
            expected: &[replay],
        },
        &Proofs::default(),
    )
    .unwrap();
    assert_reason(
        &audit,
        CHECKED.check,
        "branch=example.checked.pass",
        Missing::WrongInputIdentity,
    );
}

#[test]
fn independent_roster_rejects_deleted_and_duplicate_rows() {
    let header = "owner\tcheck_id\tprerequisite\tstand_in\tdomain_authority\n";
    let a = "native.rs::read\tbytes\tselected\tP/V\tprimary source\n";
    let b = "native.rs::read\texact\tselected\tE\tprimary source\n";
    let source = format!("{header}{a}{b}");
    let roster = catalogues::parse("wiftrans", &source).unwrap();
    let smaller = format!("{header}{a}");
    let smaller = catalogues::parse("wiftrans", &smaller).unwrap();
    assert!(
        catalogues::reconcile(&smaller, &roster, &[], &[])
            .unwrap_err()
            .contains("deleted")
    );
    assert!(
        catalogues::parse("wiftrans", &format!("{header}{b}{b}"))
            .unwrap_err()
            .contains("duplicate")
    );
}

#[test]
fn all_five_catalogues_use_one_audit() {
    // The native draw fixtures need a shader-object device even when an
    // earlier test has already initialized the process's plain Vulkan device.
    let test = concat!(module_path!(), "::all_five_catalogues_use_one_audit");
    let (_, test) = test.split_once("::").unwrap();
    const CHILD: &str = "DS_SHARED_SEAL_AUDIT_CHILD";
    if std::env::var(CHILD).as_deref() != Ok(test) {
        let run = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", test, "--nocapture", "--test-threads=1"])
            .env(CHILD, test)
            .output()
            .unwrap();
        let output = String::from_utf8_lossy(&run.stdout);
        print!("{output}");
        assert!(run.status.success() && output.contains("running 1 test"),
            "{test}: {}", String::from_utf8_lossy(&run.stderr));
        return;
    }

    use crate::gpu::native_frame::{copyproof::fixcompa2_witnesses, draw, images::{fiximgb, fixdrawsb}, reader, stagedecode};
    use crate::gpu::native_frame::issue::{
        sched::fixcompc_fixtures,
        allwhy::what_if::{emission_checks, pops_checks, shader_probe, wifcomp, wifdraw,
            table_readback::tests::sealed_table_decisions, wifrange::{fixrangea_fixtures, fixrangeb, seal_fixtures}},
    };

    // The lead changes this gate to true after the family fix wave reconciles
    // the in-tree catalogues and supplies their native fixture drivers.
    // fixm4gap: every family shows 0 gaps (the last two wifdraw target rows are closed), so the gate is on.
    const REQUIRE_ZERO_GAPS: bool = true;
    let runtime = catalogues::runtime_path();
    assert_eq!(
        catalogues::PREVIEW.map(|(family, _)| family),
        catalogues::FAMILIES
    );
    let mut inventory = Vec::new();
    let mut catalogues = Vec::new();
    let draw_retired = wifdraw::fixdrawsc_retirements();
    let translation_retired = fetch_retirement();
    for (family, revision) in catalogues::PREVIEW {
        let roster = catalogues::from_preview(runtime, family, revision).unwrap();
        let catalogue = match catalogues::Catalogue::in_tree(runtime, family) {
            Ok(catalogue) => catalogue,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound && !REQUIRE_ZERO_GAPS => {
                println!("{family}: previewing pinned catalogue {revision}");
                catalogues::Catalogue {
                    family,
                    rows: roster.clone(),
                    crosswalk: std::fs::read_to_string(
                        runtime
                            .join(catalogues::DIRECTORY)
                            .join(format!("{family}.seal.tsv")),
                    )
                    .unwrap(),
                }
            }
            Err(error) => panic!("{family}: {error}"),
        };
        inventory.push((family, roster));
        catalogues.push(catalogue);
    }
    let mut entries = Vec::new();
    let mut rows = Vec::new();
    for (catalogue, (family, roster)) in catalogues.iter().zip(&inventory) {
        let family_rows = catalogue.catalogue_rows().unwrap();
        let guards = catalogues::parse(family, roster).unwrap();
        if *family == "wifdraw" {
            // wifdraw7c split the old inert-setup row at the actual draw
            // selection and native image-store admission.
            let old = RowKey {
                family: "wifdraw", owner: "draw.rs::run", check: "draw.inert_depth_setup",
                part: "route/occurrence", prerequisite: "inert draw: bound planes, held depth state, selected setup and actual bind attempt",
            };
            let selection = RowKey {
                owner: "draw.rs::plan_inert_depth", part: "0",
                prerequisite: "inert draw selects setup for bound depth with no held plan", ..old
            };
            let bind = RowKey {
                owner: "images/target_spec.rs::bind_depth_with", part: "1",
                prerequisite: "prepared depth view admitted to compression tracking and refill", ..old
            };
            assert!(family_rows.iter().any(|row| row.key == bind));
            let predicted_extent = RowKey {
                family: "wifdraw", owner: "draw/survey.rs::what_if_resolve_render_area => MISSING",
                check: "draw.resolve.recording_extent", part: "0",
                prerequisite: "decoded resolve under its real view and source load proof",
            };
            let guarded_extent = RowKey {
                owner: "draw/survey.rs::record_resolve_extent => draw.rs::resolve_framebuffer_extent",
                prerequisite: "zero-origin decoded resolve against the reported width and height limits before recording",
                ..predicted_extent
            };
            // covvgt: the VGT rows whose masks, names or output classes changed with the rules they describe (the part and the check stay).
            let csv = |text: &str| -> &'static str { Box::leak(format!("\"{}\"", text.replace('"', "\"\"")).into_boxed_str()) };
            let vgt_field = |part: &'static str, prerequisite: &'static str| RowKey {
                family: "wifdraw", owner: "draw/vgt.rs::observe/what_if => draw/vgt.rs::predicate::changed_bits",
                check: "draw.vgt.field", part, prerequisite,
            };
            let field_rename = |part: &'static str, before: &str, after: &str| {
                (vgt_field(part, csv(&format!("selected geometry and {before}"))), vgt_field(part, csv(&format!("selected geometry and {after}"))))
            };
            let output_primitive = |prerequisite| RowKey {
                family: "wifdraw", owner: "draw/vgt.rs::out_prim_class => draw/vgt.rs::predicate::output_primitive_check",
                check: "draw.vgt.output_primitive", part: "0", prerequisite,
            };
            let renames = [
                (old, selection), (predicted_extent, guarded_extent),
                field_rename("2", "STAGE_RULES 0x0000_0018, 0, \"vgt_stage_unsupported:es_en\"", "STAGE_RULES 0x0000_0008, 0, \"vgt_stage_unsupported:es_en\""),
                field_rename("13", "STAGE_RULES 0x0400_0000, 0, \"vgt_stage_unsupported:primgen_passthru_no_msg\"", "STAGE_RULES 0xF800_0000, 0, \"vgt_stage_unsupported:reserved_bits\""),
                field_rename("21", "ZERO_CTX 0x28A6C, 0x8FFF3F00, \"vgt_state_unproven:VGT_GS_OUT_PRIM_TYPE\"", "ZERO_CTX 0x28A6C, 0xFFFF_FFC0, \"vgt_state_unproven:VGT_GS_OUT_PRIM_TYPE\""),
                field_rename("46", "ZERO_CTX 0x28B90, 0x800001FD, \"vgt_state_unproven:VGT_GS_INSTANCE_CNT\"", "ZERO_CTX 0x28B90, 0xFFFF_FFFF, \"vgt_state_unproven:VGT_GS_INSTANCE_CNT\""),
                field_rename("50", "ZERO_UC 0x3097C, 0x0000017F, \"vgt_state_unproven:GE_STEREO_CNTL\"", "ZERO_UC 0x3097C, 0xFFFF_FF80, \"vgt_state_unproven:GE_STEREO_CNTL\""),
                field_rename("51", "ZERO_UC 0x30988, 0x00000007, \"vgt_state_unproven:GE_USER_VGPR_EN\"", "ZERO_UC 0x30988, 0xFFFF_FFFF, \"vgt_state_unproven:GE_USER_VGPR_EN\""),
                (output_primitive("geometry and primitive in 1..=6"), output_primitive("geometry and primitive in 1..=7 or 17")),
            ];
            catalogues::reconcile(&family_rows, &guards, &renames, &draw_retired).unwrap();
        } else if *family == "wiftrans" {
            let renames = renames::reviewed(family, &guards, &family_rows);
            assert!(!renames.is_empty(), "the stage preparation owners are renamed");
            catalogues::reconcile(&family_rows, &guards, &renames, std::slice::from_ref(&translation_retired)).unwrap();
        } else {
            let renames = renames::reviewed(family, &guards, &family_rows);
            catalogues::reconcile(&family_rows, &guards, &renames, &[]).unwrap();
        }
        rows.extend(family_rows);
        entries.extend(catalogue.entries().unwrap());
    }
    let mut draw_batches = crate::gpu::native_frame::issue::allwhy::what_if::wifdraw::seal_unit_batches();
    draw_batches.push(crate::gpu::native_frame::images::fixdrawsb::plane_overlap_partitions());
    draw_batches.push(crate::gpu::native_frame::images::fixdrawsb::attachment_load_domains());
    draw_batches.push(crate::gpu::native_frame::images::fixdrawsb::attachment_view_cells());
    draw_batches.extend(fixdrawsb::held_saved_target_states());
    draw_batches.push(fixdrawsb::target_extent_offers());
    draw_batches.push(fixdrawsb::target_description_routes());
    draw_batches.push(fixdrawsb::depth_attachment_forms());
    draw_batches.extend(fixdrawsb::metadata_clear_claims());
    draw_batches.push(fixdrawsb::depth_import_preflight());
    draw_batches.push(fixdrawsb::depth_target_layouts());
    draw_batches.push(fixdrawsb::target_refill_plans());
    draw_batches.push(fixdrawsb::target_alias_routes());
    draw_batches.push(fixdrawsb::target_resize_routes());
    draw_batches.extend(fixdrawsb::target_materialization_routes());
    draw_batches.extend(fixdrawsb::target_sparse_allocation());

    let (register_batch, register_domain) = crate::gpu::native_frame::regs::regvalid::seal_fixtures();
    draw_batches.push(register_batch);
    draw_batches.push(draw::fixdrawsa_batch());
    draw_batches.extend(wifdraw::fixdrawsc_batches());

    let (mut compute_batches, mut expected) = wifcomp::seal_fixture_batches();
    let (lane_batches, lane_inputs) = wifcomp::fixcompa_seal_fixtures();
    compute_batches.extend(lane_batches);
    expected.extend(lane_inputs);
    let (copy_batch, copy_inputs) = fixcompa2_witnesses::fixtures();
    compute_batches.push(copy_batch);
    expected.extend(copy_inputs);
    expected.extend(wifdraw::take_unit_expected());
    let (carry_batch, carry_inputs) = crate::gpu::native_frame::images::fixm3b1_carried_cover_writers();
    draw_batches.push(carry_batch);
    expected.extend(carry_inputs);
    let (load_batches, load_inputs) = draw::fixm3b1_attachment_load_writers();
    draw_batches.extend(load_batches);
    expected.extend(load_inputs);
    let (clean_batch, clean_inputs) = wifdraw::fixm3b1b_clean_inputs_writers();
    draw_batches.push(clean_batch);
    expected.extend(clean_inputs);
    let (set_batch, set_inputs) = wifdraw::fixm3b1b_refused_writer_set();
    draw_batches.push(set_batch);
    expected.extend(set_inputs);
    // fixm4gap: a held target's first contents decided on the one known executed producer of its cells.
    let (contents_batches, contents_inputs) = fixdrawsb::target_contents_writers();
    draw_batches.extend(contents_batches);
    expected.extend(contents_inputs);
    // fixm3b2: the native resolve view stops in the draw batches carry this
    // missing-input obligation.
    let resolve_absent = wifdraw::FIXM3B2_ABSENT_RESOLVE_AT;
    let resolve_absent = crate::gpu::native_frame::draw::RESOLVE_UNREACHED_AFTER_VIEWS
        .input(resolve_absent, Run::Fixture, "fixed_color_resolve");
    let mut absent = vec![resolve_absent_proof(&resolve_absent)];
    expected.push(resolve_absent);
    // fixm3b2b: the native code-only stops over a missing vertex and pixel program.
    let (program_present, program_stops, program_expected) = wifdraw::fixm3b2b_absent_program_stops();
    draw_batches.push(program_present);
    draw_batches.extend(program_stops);
    absent.extend(program_expected.iter().map(program_absent_proof));
    expected.extend(program_expected);
    // fixm3b1b: the carried cover's unspanned cell (its input is already in carry_inputs).
    absent.push(carried_span_absent_proof(&crate::gpu::native_frame::images::fixm3b1b_absent_span_input()));

    let (range, mut range_inputs) = seal_fixtures::collect();
    let range_a = fixrangea_fixtures::collect(&mut range_inputs);
    let (range_b, range_b_inputs) = fixrangeb::collect();
    let (table, gpu_inputs) = sealed_table_decisions();
    expected.extend(range_inputs);
    expected.extend(range_b_inputs);
    expected.extend_from_slice(gpu_inputs);

    let mut image_batches_inner = fiximgb::fiximgb_native_decisions();
    image_batches_inner.push(crate::gpu::native_frame::images::fiximga_witnesses());
    image_batches_inner.push(crate::gpu::native_frame::images::cube_extent_domains());
    let (image_writers, image_writer_inputs) = crate::gpu::native_frame::images::fixm2a2_writer_batches();
    image_batches_inner.extend(image_writers);
    expected.extend(image_writer_inputs);
    let image_feed = crate::gpu::native_frame::images::sparse::feed::tests::feed_census_batch();
    use crate::gpu::native_frame::images::sparse::dense::fiximgk_witnesses as dense_witnesses;
    let image_dense = dense_witnesses::dense_batch();
    let image_pending_maps = crate::gpu::native_frame::images::sparse::remap::tests::map_work_batch();
    let image_map_phases = crate::gpu::native_frame::images::sparse::remap::tests::map_phase_batches();
    let image_remap_layout = crate::gpu::native_frame::images::sparse::remap::tests::remap_layout_batch();
    let image_map_queues = crate::gpu::native_frame::images::sparse::remap::tests::map_queue_batch();
    let image_maps = crate::gpu::native_frame::images::sparse::feed::fiximgc_witnesses::map_batches();
    use crate::gpu::native_frame::ring::fiximgc_witnesses as ring_witnesses;
    let image_ring = ring_witnesses::ring_batch();
    let (image_ring_forwarded, image_ring_parsed) = ring_witnesses::forwarding_batch();
    use crate::gpu::native_frame::images::sparse::fiximgc_attempt_witnesses as attempt_witnesses;
    let image_attempt = attempt_witnesses::attempt_batch();
    let image_replay_map_order = crate::gpu::native_frame::images::sparse::attempt::fixrsparse2_tests::map_order_batch();
    let image_sparse_device = attempt_witnesses::sparse_device_batch();
    use crate::gpu::native_frame::images::fiximgc_alias_witnesses;
    let (image_alias, image_alias_pending) = fiximgc_alias_witnesses::alias_batch();
    use crate::gpu::native_frame::images::fiximgc_ledger_witnesses;
    let image_ledger = fiximgc_ledger_witnesses::ledger_batches();
    use crate::gpu::native_frame::resolve::fiximgc_witnesses as resolve_witnesses;
    let image_pictures = resolve_witnesses::picture_batches();
    use crate::gpu::native_frame::fiximgc_descriptor_witnesses as descriptor_witnesses;
    let image_picture_drain = descriptor_witnesses::drain_batch();
    let (image_picture_entries, picture_expected) = descriptor_witnesses::fenced_writer_batches();
    let (image_resolver, mut image_expected) = resolve_witnesses::resolver_batches();
    image_expected.extend(picture_expected);
    image_expected.extend_from_slice(dense_witnesses::STAGED_DEPTH_INPUTS);
    let sparse_domains: Vec<_> = fiximgc_alias_witnesses::PROOFS.iter().chain(fiximgc_ledger_witnesses::PROOFS).chain(ring_witnesses::PROOFS).chain(attempt_witnesses::HOST_PROOFS).chain(attempt_witnesses::CACHE_PROOFS).chain(dense_witnesses::PROOFS).chain(crate::gpu::native_frame::images::sparse::remap::tests::QUEUE_PROOFS)
        .map(|proof| DomainProof { ..*proof }).collect();
    let image_batches = [&image_maps, &image_remap_layout, &image_pending_maps, &image_dense, &image_map_queues, &image_feed, &image_ring, &image_ring_forwarded, &image_ring_parsed, &image_attempt, &image_replay_map_order, &image_sparse_device, &image_alias, &image_alias_pending, &image_picture_drain];

    expected.extend(image_expected);
    let (stage_writers, stage_writer_inputs) = stagedecode::stage_writer_attribution_fixtures();
    expected.extend(stage_writer_inputs);
    let translation_runtime = [
        reader::wiftrans4b1::sealed_packet_extent_fixtures(),
        reader::fixtrreada::fixture_batch(),
        reader::fixtrreadb_fixtures::sealed_reader_fixtures(),
        stagedecode::mrt_seal_fixtures(),
        stagedecode::device_offer_seal_fixtures(),
        stagedecode::stage_register_seal_fixtures(),
        stagedecode::stage_close_fixtures(),
        stage_writers,
        draw::fixtrreadc::stage_route_fixtures(),
        stagedecode::fixtrreadc::stage_field_fixtures(),
        stagedecode::fixtrreadc::stage_plan_fixtures(),
        stagedecode::fixtrreadc::stage_flow_fixtures(),
        stagedecode::fixtrreadc::stage_lowering_fixtures(),
        stagedecode::fixtrreadc::stage_outcome_fixtures(),
        stagedecode::fixtrreadc::stage_resource_fixtures(),
        stagedecode::fixtrreadc::stage_decode_cache_fixtures(),
        stagedecode::stage_pixel_plan_fixtures(),
        stagedecode::stage_object_seal_fixtures(),
        shader_probe::fixtrreadc::private_dispatch_seal_fixtures(),
    ];
    let mut live_only = Vec::from(reader::wiftrans4b1::live_only_reader_proofs());
    live_only.extend(reader::fixtrreadb_fixtures::live_only_proofs());
    live_only.extend(fiximgc_live_only::PROOFS.iter().map(|proof| LiveOnlyProof { ..*proof }));
    live_only.extend(wifcomp::live_only_proofs(&rows));
    let mut stage_domains = stagedecode::fixtrreadc::stage_domain_proofs().into_iter().collect::<Vec<_>>();
    stage_domains.push(stagedecode::census_domain_proof());

    let memory = memory::collect();
    expected.extend(memory.expected);
    let wave_entries = wave_reduction_entries();
    let wave_batch = wave_reduction::collect(&wave_entries);
    let translation_entries = translation_domains::entries();
    let sizing_batches = translation_domains::collect_sizing(&translation_entries);
    let translation_batches = translation_domains::collect_other(&translation_entries);
    emission_checks::validate_domains(&entries);
    let (pops_batch, pops_domains) = pops_checks::fixtures();
    let (emission_batch, emission_domains) = emission_checks::fixtures();
    let receipt_batch = crate::gpu::native_frame::issue::allwhy::what_if::translation_seal::receipt_lookup_fixtures();
    let (translator_input_batch, translator_input_domains) =
        crate::gpu::native_frame::issue::allwhy::what_if::translator_inputs::fixtures();

    let mut domains = Vec::from(wifcomp::seal_domain_proofs());
    domains.extend(wifcomp::fixcompa_domain_proofs());
    domains.extend(fixcompa2_witnesses::domain_proofs());
    domains.push(fixcompc_fixtures::fill_word_proof());
    domains.extend(wifdraw::fixdrawsc_domains());
    domains.extend(wifdraw::fixdrawsa_domains());
    domains.extend(wifdraw::draw_pops_domains());
    domains.push(crate::gpu::native_frame::drawstate::logic_operation_domain_proof());
    domains.extend([register_domain, fixdrawsb::ATTACHMENT_EXTENT_PROOF, crate::gpu::native_frame::images::COLOR_SW_MODE_PROOF]);
    domains.extend(crate::gpu::native_frame::images::fiximga_domains());
    domains.extend(fiximgb::DOMAINS);
    domains.extend(sparse_domains);
    domains.extend(seal_fixtures::domains());
    domains.extend(fixrangeb::domains());
    domains.extend(fixrangea_fixtures::domains());
    domains.extend(stage_domains);
    domains.extend(reader::fixtrreada::domain_proofs());
    domains.extend(reader::fixtrreadb_fixtures::domain_proofs());
    domains.extend(memory.domains);
    domains.extend(wave_reduction::proofs(&wave_entries));
    domains.extend(translation_domains::domains(&translation_entries));
    domains.extend(pops_domains);
    domains.extend(emission_domains);
    domains.extend(translator_input_domains);
    let mut retired = draw_retired;
    retired.push(translation_retired);
    let retired_kinds = fixdrawsb::target_kind_retirements();
    let live_only_branches = [crate::gpu::native_frame::images::DEVICE_VIEW_LIVE_ONLY];
    let branches = [crate::gpu::native_frame::images::sparse::attempt::fixm3b4_proof::branch_proof(),
        crate::gpu::native_frame::images::depth_format_proof::branch_proof(),
        crate::gpu::native_frame::images::depth_format_proof::form_branch_proof(),
        crate::gpu::native_frame::images::depth_format_proof::combined_branch_proof()];
    let proofs = Proofs { domains: &domains, absent: &absent, live_only: &live_only, retired: &retired,
        retired_kinds: &retired_kinds, live_only_branches: &live_only_branches, branches: &branches };
    let batches = compute_batches.iter().chain(fixcompc_fixtures::fixcompc_seal_fixtures())
        .chain(&draw_batches)
        .chain(&image_batches_inner).chain(image_batches)
        .chain(&image_map_phases).chain(&image_resolver).chain(&image_pictures)
        .chain(&image_picture_entries).chain(&image_ledger)
        .chain([&range, &range_a, &range_b, table, &memory.batch, &wave_batch, &pops_batch, &emission_batch])
        .chain(&translation_runtime).chain(&sizing_batches).chain(&translation_batches)
        .chain([&translator_input_batch, &receipt_batch]);
    let packet_rows: BTreeSet<_> = rows.iter().filter(|row| reader::fixtrreada::owns(row.key)).map(|row| row.key).collect();
    let batch = "draw.recording.batch_result";
    let command_checks = ["draw.resolve.unreached_environment", "draw.inert_stage_code_missing_program"];
    let batch_rows: Vec<_> = rows.iter().copied().filter(|row| {
        row.kinds == "G" && (row.key.check == batch || command_checks.contains(&row.key.check))
    }).collect();
    assert_eq!(batch_rows.len(), 1 + command_checks.len());
    let draw = catalogues.iter().find(|catalogue| catalogue.family == "wifdraw").unwrap();
    let batch_entries: Vec<_> = draw.entries().unwrap().into_iter().filter(|entry| entry.row.check == batch).collect();
    let registered: BTreeSet<_> = batch_entries.iter().map(|entry| {
        (entry.scenario, entry.class, entry.binding.branch)
    }).collect();
    let observed: BTreeSet<_> = draw_batches.iter().flat_map(|batch| batch.events())
        .filter(|(_, _, input)| input.row.check == batch)
        .map(|(event, _, input)| (input.scenario, input.class, event.branch()))
        .collect();
    assert_eq!(registered, observed, "every recorder result belongs to a registered batch class");
    let without_batch = verify(
        batch_rows.iter().copied(), &batch_entries,
        std::iter::empty(), AuditMode::UNIT, &proofs,
    ).unwrap();
    assert_eq!(without_batch.gap_rows(), batch_rows.len());
    assert_eq!(without_batch.missing().iter().filter(|gap| gap.contains("missing paired batch evidence")).count(),
        command_checks.len());

    let audit = verify(rows, &entries, batches, AuditMode::Unit { expected: &expected }, &proofs).unwrap();
    // Keep the table in the lane log even when libtest captures normal test output.
    std::io::stdout()
        .lock()
        .write_all(audit.report().as_bytes())
        .unwrap();
    assert!(audit.missing().iter().all(|gap| !gap.contains(" | draw.color_pass.unknown_writer | ")));
    assert!(audit.missing().iter().all(|gap| !gap.contains(" | draw.resolve.distinct_images | ")));
    assert!(audit.missing().iter().all(|gap| !gap.contains(" | draw.recording.batch_result | ")));
    let resolve_and_recording_gaps: Vec<_> = audit.missing().iter()
        .filter(|gap| [
            " | draw.resolve.source_load_plan | ",
            " | draw.resolve.unreached_environment | ",
            " | draw.inert_stage_code_missing_program | ",
        ].iter().any(|check| gap.contains(check)))
        .collect();
    assert!(resolve_and_recording_gaps.iter().all(|gap| gap.contains(" | prescribed=T ")),
        "uncovered non-writer resolve or recorder inputs: {resolve_and_recording_gaps:?}");
    writeln!(std::io::stdout().lock(), "fixdrawsc5 | E/P/G gaps=0 | open T obligations={}",
        resolve_and_recording_gaps.len()).unwrap();
    // This sweep is checked against the same audit that matches the other
    // families. The three executed-writer obligations remain with their lane.
    const STAGE_RECEIPT_SWEEP: &[&str] = &[
        "site.4c6266e028f1.1", "site.c95f8de7e236.1", "site.37346a6d50c8.1",
        "site.75aa0ca0eaba.1", "site.5e6155cb608f.1", "stage.plan.format",
        "site.8fb6a63f63b4.1", "site.5a348f3303c8.1", "site.ba3a5a28ad92.1",
        "site.db38f6822cc3.1", "site.107b9798a078.3", "stage.program.changed",
        "site.7f9e0e3a691a.1", "site.c94506ca2482.1", "site.011f09ed1c94.1",
        "site.8a05363d59c6.1",
    ];
    let sweep_gaps: Vec<_> = audit.missing().iter().filter(|diagnostic| {
        let mut fields = diagnostic.split(" | ");
        fields.next() == Some("wiftrans")
            && fields.nth(1).is_some_and(|check| STAGE_RECEIPT_SWEEP.contains(&check))
    }).collect();
    writeln!(std::io::stdout().lock(), "wiftrans stage receipt sweep | {} rows | {} gaps",
        STAGE_RECEIPT_SWEEP.len(), sweep_gaps.len()).unwrap();
    assert!(sweep_gaps.is_empty(), "stage receipt sweep: {sweep_gaps:#?}");
    assert!(audit.missing().iter().all(|gap| {
        !packet_rows.iter().any(|row| {
            gap.contains(&format!(" | {} | {} | ", row.owner, row.check))
        })
    }), "translation packet reader has uncovered rows");
    let translator_gaps: Vec<_> = audit.missing().iter().filter(|line| {
        line.starts_with("wiftrans | crates/rdna/")
    }).collect();
    assert!(translator_gaps.is_empty(), "uncovered translator rows: {translator_gaps:#?}");
    const FIXWRITER6: &[&str] = &[
        "stage.pixel.sample_mode", "site.d661de2999b5.1", "site.75aa0ca0eaba.1", "site.1ca5613b7342.1",
        "stage.pixel.input_count", "site.ca53407c26c5.1", "site.e892b4b39b54.1", "site.302200e8c317.1", "site.6ef8caf1382c.3",
        "stage.pixel.input_bits", "site.b18165fec6c5.1", "site.f30ea49aa576.1",
        "stage.pixel.input_offset", "site.0a65e2fa520a.1", "site.e33ec101c200.1", "site.5e6155cb608f.1",
        "stage.pixel.input_wrap", "site.36a0bdc41c29.1", "site.3e7c7c092487.1", "site.ce30bf9c8bab.1",
        "stage.program.registration", "site.7b82e1ea889f.1", "site.db38f6822cc3.1", "site.107b9798a078.3",
    ];
    const PROGRAM_FIXTURES: &[&str] = &[
        "site.2b49ed1e7fe5.1", "site.0ad7a1c40140.1", "site.aab03c0340d9.1",
    ];
    let fixture_gaps: Vec<_> = audit.missing().iter().filter(|diagnostic| {
        let mut fields = diagnostic.split(" | ");
        fields.next() == Some("wiftrans")
            && fields.nth(1).is_some_and(|check| FIXWRITER6.contains(&check) || PROGRAM_FIXTURES.contains(&check))
    }).collect();
    assert!(fixture_gaps.is_empty(), "ordered stage fixture coverage: {fixture_gaps:#?}");
    writeln!(std::io::stdout().lock(), "wiftrans fixwriter6 | {} rows | {} witnessed | 0 one-sided | 0 absent | 0 LIVE-ONLY | 0 gaps",
        FIXWRITER6.len(), FIXWRITER6.len()).unwrap();
    if REQUIRE_ZERO_GAPS {
        assert_eq!(audit.gap_rows(), 0, "uncovered catalogue rows: {:#?}", audit.missing());
    }
}

#[test]
fn one_sided_proof_requires_the_full_registered_domain_and_a_native_event() {
    fn prove(classes: &[(&str, &str)], premises: &str) -> bool {
        classes == [("observed", "small")] && premises == "value in 0 through 7"
    }
    let mut batch = WitnessBatch::default();
    {
        let mut evaluation =
            Evaluation::<On>::begin(&mut batch, || input(CHECKED, "small", exact()));
        assert_eq!(checked_entry(&mut evaluation, 7), Ok(8));
    }
    let entries: Vec<_> = registered()
        .into_iter()
        .filter(|entry| entry.row == CHECKED && entry.binding.outcome == ExpectedOutcome::Pass)
        .collect();
    let mut proof = DomainProof {
        row: CHECKED,
        direction: Direction::PassesForAll,
        predicate: "example.checked",
        branch: "example.checked.pass",
        source: SOURCE,
        premises: "value in 0 through 7",
        classes: &[("observed", "small")],
        exclusion: "all premises exclude values greater than 7",
        test: "seal_example_domains",
        executable: prove,
        earlier_stop: None,
        stop_inputs: &[],
    };
    let rows = [example_rows()[0]];
    let audit = verify(
        rows,
        &entries,
        [&batch],
        AuditMode::UNIT,
        &Proofs {
            domains: std::slice::from_ref(&proof),
            ..Proofs::default()
        },
    )
    .unwrap();
    assert_eq!(audit.families["example"].one_sided, 1);
    let audit = verify(
        rows,
        &entries,
        [],
        AuditMode::UNIT,
        &Proofs {
            domains: std::slice::from_ref(&proof),
            ..Proofs::default()
        },
    )
    .unwrap();
    assert_eq!(audit.gap_rows(), 1);
    proof.classes = &[];
    let audit = verify(
        rows,
        &entries,
        [&batch],
        AuditMode::UNIT,
        &Proofs {
            domains: std::slice::from_ref(&proof),
            ..Proofs::default()
        },
    )
    .unwrap();
    assert_eq!(audit.gap_rows(), 1);
    proof.classes = &[("observed", "small")];
    proof.premises = "value in 0 through 8";
    let audit = verify(
        rows,
        &entries,
        [&batch],
        AuditMode::UNIT,
        &Proofs {
            domains: &[proof],
            ..Proofs::default()
        },
    )
    .unwrap();
    assert_eq!(audit.gap_rows(), 1);
}

const RESOLVE_ABSENT_SEARCHED: &[(SearchSource, SearchResult<'static>)] = &[
    (SearchSource::CommandCapture,
        SearchResult::Absent("the capture holds the resolve's registers, never a Vulkan image-use, command-buffer or begin-pass result")),
    (SearchSource::HostMappings,
        SearchResult::Absent("a native recording result has no guest address and no host mapping")),
    (SearchSource::RunAllWriterVersions,
        SearchResult::Absent("the executed-write log records guest and image writes, and the resolve's own operations never ran")),
    (SearchSource::StagingAliasPlaneLifetimes,
        SearchResult::Absent("no staged copy, alias or plane holds a recording result")),
    (SearchSource::GpuResources,
        SearchResult::Absent("the refused view leaves no bound attachment, recorded command or begun pass on the device")),
];

/// The proof for the resolve's missing-input obligation at one occurrence.
fn resolve_absent_proof(input: &Input) -> AbsentInputProof<'static> {
    AbsentInputProof {
        row: input.row,
        run: input.run,
        operand: crate::gpu::native_frame::draw::RESOLVE_UNREACHED_AFTER_VIEWS.operand,
        bytes: None,
        consumer: input.occurrence,
        writer: None,
        expected_writer: "resolve_cb's own image uses, command buffer and begin pass after the view bind",
        searched: RESOLVE_ABSENT_SEARCHED,
        reference: "fixm3b2_resolve_absent_after_view_stop",
    }
}

const CARRIED_SPAN_SEARCHED: &[(SearchSource, SearchResult<'static>)] = &[
    (SearchSource::CommandCapture,
        SearchResult::Absent("the image entry has neither a cell span nor a guest range, so no captured command or page names the cell's guest bytes")),
    (SearchSource::HostMappings,
        SearchResult::Absent("an image with no guest range has no host mapping for the cell")),
    (SearchSource::RunAllWriterVersions,
        SearchResult::Absent("the executed-write log is asked by guest bytes, and the cell has none to ask with")),
    (SearchSource::StagingAliasPlaneLifetimes,
        SearchResult::Absent("staged copies, aliases and planes are keyed by guest spans the cell does not have")),
    (SearchSource::GpuResources,
        SearchResult::Absent("the device image holds the cell's texels, never a guest span; the span is the operand the carry checks against the previous frame's guest writers")),
];

/// The proof for the carried cover's missing-span obligation of one cell.
fn carried_span_absent_proof(input: &Input) -> AbsentInputProof<'static> {
    let Provenance::Absent { operand, .. } = input.provenance else { panic!("the carried cell's absent span input") };
    AbsentInputProof {
        row: input.row,
        run: input.run,
        operand,
        bytes: None,
        consumer: input.occurrence,
        writer: None,
        expected_writer: "the guest span of a carried cover cell, as the image entry's cell span or guest range",
        searched: CARRIED_SPAN_SEARCHED,
        reference: "fixm3b1b_carried_cover_absent_span",
    }
}

/// fixm3b1b: span absent closes the carried cover row through the absent
/// admission; span present falls to its known-writer witness; a proof naming
/// another cell, or none, leaves the missing-span arm a gap.
#[test]
fn fixm3b1b_carried_cover_absent_span() {
    use crate::gpu::native_frame::images;
    let runtime = catalogues::runtime_path();
    let draw = catalogues::Catalogue::in_tree(runtime, "wifdraw").unwrap();
    let rows = draw.catalogue_rows().unwrap();
    let entries = draw.entries().unwrap();
    let (batch, expected) = images::fixm3b1_carried_cover_writers();
    assert_eq!(expected[1], images::fixm3b1b_absent_span_input());
    let carry_gaps = |audit: &Audit| audit.missing().iter().filter(|gap| gap.contains(" | draw.attachment.carried_cover | ")).count();

    // Span absent: the native missing-span stop committed on the absent span, the
    // proof names that cell, and the stop's pass arms are this row's witnessed ones.
    let proof = carried_span_absent_proof(&expected[1]);
    let audit = audit_absent(&rows, &entries, &[&batch], &expected, std::slice::from_ref(&proof));
    assert_eq!(carry_gaps(&audit), 0, "{}", audit.report());

    // Span present: every spanned decision is the known-writer witness, never the absent input.
    let spanned: Vec<_> = batch.events().filter(|(witness, _, _)| witness.branch() != "draw.attachment.carried_cover.missing_span").collect();
    assert_eq!(spanned.len(), batch.events().count() - 1);
    assert!(spanned.iter().all(|(_, _, input)| matches!(input.provenance, rdna::seal::Provenance::OrderedImageWriter { .. })));
    // Without the unspanned case the missing-span arm stays open.
    let present_only = audit_absent(&rows, &entries, &[&batch], &expected[..1], std::slice::from_ref(&proof));
    assert!(carry_gaps(&present_only) >= 1, "{}", present_only.report());

    // A proof naming another cell, or no proof, leaves the stop unproved.
    let other = images::fixm3b1b_other_cell_input();
    assert_ne!(other.occurrence, expected[1].occurrence);
    let wrong = carried_span_absent_proof(&other);
    for proofs in [std::slice::from_ref(&wrong), &[][..]] {
        let audit = audit_absent(&rows, &entries, &[&batch], &expected, proofs);
        assert_eq!(carry_gaps(&audit), 1, "{}", audit.report());
        assert_reason(&audit, "draw.attachment.carried_cover", "draw.attachment.carried_cover.missing_span", Missing::UnprovedAbsence);
    }
    // A proof that skips a source is no proof.
    let partial = AbsentInputProof { searched: &CARRIED_SPAN_SEARCHED[..4], ..carried_span_absent_proof(&expected[1]) };
    let audit = audit_absent(&rows, &entries, &[&batch], &expected, std::slice::from_ref(&partial));
    assert_reason(&audit, "draw.attachment.carried_cover", "draw.attachment.carried_cover.missing_span", Missing::UnprovedAbsence);
}

fn audit_absent<'a>(
    rows: &[Row<'a>], entries: &'a [Entry<'a>], batches: &[&'a WitnessBatch], expected: &'a [Input],
    absent: &[AbsentInputProof<'a>],
) -> Audit {
    verify(rows.iter().copied(), entries, batches.iter().copied(), AuditMode::Unit { expected },
        &Proofs { absent, ..Proofs::default() }).unwrap()
}

#[test]
fn fixm3b2_resolve_absent_after_view_stop() {
    // The process's one Vulkan device is made by the first test that calls `vk::init`: a plain device when that test did not ask for the
    // shader-object device first (`direct::device::enable_tool`), and `VkDraw::new` then refuses. A test that needs the shader-object
    // device runs in a child process of its own (`test_state::isolated`), where it asks first.
    if !crate::mem::test_state::isolated(concat!(module_path!(), "::fixm3b2_resolve_absent_after_view_stop")) {
        return;
    }
    use crate::gpu::native_frame::issue::allwhy::what_if::wifdraw;
    const VIEW_ROW: RowKey<'static> = RowKey {
        family: "wifdraw", owner: "draw.rs::resolve_cb", check: "draw.resolve.target_view",
        part: "predicate part", prerequisite: "CB resolve and actual view-bind attempt",
    };
    let (present, stops, expected) = wifdraw::fixm3b2_absent_resolve_stops();
    assert_eq!(expected.occurrence.command, wifdraw::FIXM3B2_ABSENT_RESOLVE_AT.cmd());
    let runtime = catalogues::runtime_path();
    let draw = catalogues::Catalogue::in_tree(runtime, "wifdraw").unwrap();
    // The native draws also commit the family's other rows. They are audited
    // here too. Only these two rows are judged: wifdraw has no other residual.
    let rows = draw.catalogue_rows().unwrap();
    let entries = draw.entries().unwrap();
    assert_eq!(entries.iter().filter(|entry| entry.row == expected.row).count(), 2);
    assert!(rows.iter().any(|row| row.key == VIEW_ROW));
    let expected = [expected];
    let all = [&present, &stops[0], &stops[1]];
    let proof = resolve_absent_proof(&expected[0]);
    let unreached = |audit: &Audit| audit.missing().iter().filter(|gap| gap.contains(" | draw.resolve.unreached_environment | ")
        && gap.contains("part=missing input")).count();
    let view_gaps = |audit: &Audit| audit.missing().iter().filter(|gap| gap.contains(" | draw.resolve.target_view | ")).count();

    // Absent: both native stops committed, the proof names the operand, and
    // the stop's present arm is the view row's own witness.
    let audit = audit_absent(&rows, &entries, &all, &expected, std::slice::from_ref(&proof));
    assert_eq!(audit.families["wifdraw"].residual, 1, "{}", audit.report());
    assert_eq!((unreached(&audit), view_gaps(&audit)), (0, 0), "{}", audit.report());

    // A sealed stop without a proof, or with a proof that cannot name the
    // absent input or skips a source, stays a gap.
    let audit = audit_absent(&rows, &entries, &all, &expected, &[]);
    assert_eq!(audit.families["wifdraw"].residual, 0);
    assert!(unreached(&audit) >= 1);
    assert_reason(&audit, "draw.resolve.unreached_environment", "draw.resolve.target_view.source_refused", Missing::UnprovedAbsence);
    let present_gpu = [RESOLVE_ABSENT_SEARCHED[0], RESOLVE_ABSENT_SEARCHED[1], RESOLVE_ABSENT_SEARCHED[2],
        RESOLVE_ABSENT_SEARCHED[3], (SearchSource::GpuResources, SearchResult::Present("resident attachment"))];
    let broken = [
        AbsentInputProof { operand: "some resolve result", ..resolve_absent_proof(&expected[0]) },
        AbsentInputProof { bytes: Some(0..4), ..resolve_absent_proof(&expected[0]) },
        AbsentInputProof { searched: &RESOLVE_ABSENT_SEARCHED[..4], ..resolve_absent_proof(&expected[0]) },
        AbsentInputProof { searched: &present_gpu, ..resolve_absent_proof(&expected[0]) },
        AbsentInputProof { consumer: Occurrence { version: expected[0].occurrence.version + 1, ..expected[0].occurrence },
            ..resolve_absent_proof(&expected[0]) },
        AbsentInputProof { reference: "another proof", ..resolve_absent_proof(&expected[0]) },
    ];
    for proof in &broken {
        let audit = audit_absent(&rows, &entries, &all, &expected, std::slice::from_ref(proof));
        assert_eq!(audit.families["wifdraw"].residual, 0, "{}", audit.report());
        assert!(unreached(&audit) >= 1);
    }
    // One stop alone leaves the other registered stop arm unwitnessed.
    let audit = audit_absent(&rows, &entries, &[&present, &stops[0]], &expected, std::slice::from_ref(&proof));
    assert_eq!(audit.families["wifdraw"].residual, 0);
    assert!(unreached(&audit) >= 1);

    // Present: the resolve binds both views. Its pass arm is the view row's
    // normal witness and never closes the missing-input row.
    let audit = audit_absent(&rows, &entries, &[&present], &expected, std::slice::from_ref(&proof));
    assert_eq!(audit.families["wifdraw"].residual, 0);
    assert_reason(&audit, "draw.resolve.unreached_environment", "draw.resolve.target_view.source_refused", Missing::WrongOutcome);
    assert!(audit.missing().iter().all(|gap| !(gap.contains(" | draw.resolve.target_view | ")
        && gap.contains("branch=draw.resolve.target_view.bound "))), "{}", audit.report());
    assert!(view_gaps(&audit) >= 1, "the refused arms of the view row itself stay open");
}

/// What a missing stage program was searched in. The fixture's arena holds no byte of the range and no executed write,
/// staged copy or GPU resource of the frame names it.
const PROGRAM_ABSENT_SEARCHED: &[(SearchSource, SearchResult<'static>)] = &[
    (SearchSource::CommandCapture,
        SearchResult::Absent("the capture's arena holds no byte at the program's range: the program read was refused")),
    (SearchSource::HostMappings,
        SearchResult::Absent("no host mapping covers the program's guest range")),
    (SearchSource::RunAllWriterVersions,
        SearchResult::Absent("the executed-write log of the frame holds no write overlapping the program's range")),
    (SearchSource::StagingAliasPlaneLifetimes,
        SearchResult::Absent("no staged copy, alias or plane holds the program's range")),
    (SearchSource::GpuResources,
        SearchResult::Absent("no image or buffer of the frame was made over the program's range")),
];

/// The proof for one missing program at its occurrence: it names exactly the range the native stop carried.
fn program_absent_proof(input: &Input) -> AbsentInputProof<'static> {
    let rdna::seal::Provenance::Absent { operand, bytes, .. } = &input.provenance else {
        panic!("a missing program carries an absent operand");
    };
    AbsentInputProof {
        row: input.row,
        run: input.run,
        operand: *operand,
        bytes: bytes.clone(),
        consumer: input.occurrence,
        writer: None,
        expected_writer: "the game's own program bytes at the stage's SPI_SHADER_PGM address",
        searched: PROGRAM_ABSENT_SEARCHED,
        reference: "fixm3b2b_missing_program_absent",
    }
}

#[test]
fn fixm3b2b_missing_program_absent() {
    // The process's one Vulkan device is made by the first test that calls `vk::init`: a plain device when that test did not ask for the
    // shader-object device first (`direct::device::enable_tool`), and `VkDraw::new` then refuses. A test that needs the shader-object
    // device runs in a child process of its own (`test_state::isolated`), where it asks first.
    if !crate::mem::test_state::isolated(concat!(module_path!(), "::fixm3b2b_missing_program_absent")) {
        return;
    }
    use crate::gpu::native_frame::issue::allwhy::what_if::wifdraw;
    let (present, stops, expected) = wifdraw::fixm3b2b_absent_program_stops();
    let runtime = catalogues::runtime_path();
    let draw = catalogues::Catalogue::in_tree(runtime, "wifdraw").unwrap();
    let rows = draw.catalogue_rows().unwrap();
    let entries = draw.entries().unwrap();
    let row = crate::gpu::native_frame::draw::INERT_CODE_MISSING_PROGRAM_ROW;
    assert_eq!(entries.iter().filter(|entry| entry.row == row).count(), 2);
    // Each stop carries its own program's range: stage, guest address and length.
    for (stop, want) in stops.iter().zip(&expected) {
        let carried: Vec<_> = stop.events().filter(|(_, _, input)| input.row == row).map(|(event, _, input)| {
            assert_eq!(event.branch(), "draw.inert_stage_code.program_absent");
            assert_eq!(event.outcome(), rdna::seal::Outcome::Fail);
            input.clone()
        }).collect();
        assert_eq!(carried, [want.clone()]);
    }
    let missing_gaps = |audit: &Audit| audit.missing().iter()
        .filter(|gap| gap.contains(" | draw.inert_stage_code_missing_program | ") && gap.contains("part=missing input")).count();
    let proofs: Vec<_> = expected.iter().map(program_absent_proof).collect();
    let all = [&present, &stops[0], &stops[1]];

    // Absent: both stops committed and each proof names its range.
    let audit = audit_absent(&rows, &entries, &all, &expected, &proofs);
    assert_eq!(audit.families["wifdraw"].residual, 1, "{}", audit.report());
    assert_eq!(missing_gaps(&audit), 0, "{}", audit.report());

    // No proof, or a proof naming a different range (another address, another length, no bytes), stays a gap.
    let audit = audit_absent(&rows, &entries, &all, &expected, &[]);
    assert_eq!(audit.families["wifdraw"].residual, 0);
    assert_reason(&audit, "draw.inert_stage_code_missing_program", "draw.inert_stage_code.program_absent", Missing::UnprovedAbsence);
    let vertex = expected[0].provenance.clone();
    let rdna::seal::Provenance::Absent { bytes: Some(range), .. } = vertex else { panic!("vertex range") };
    for bytes in [Some(range.start + 0x100..range.end + 0x100), Some(range.start..range.end + 4), None] {
        let wrong = [AbsentInputProof { bytes, ..program_absent_proof(&expected[0]) }, program_absent_proof(&expected[1])];
        let audit = audit_absent(&rows, &entries, &all, &expected, &wrong);
        assert_eq!(audit.families["wifdraw"].residual, 0, "{}", audit.report());
        assert!(missing_gaps(&audit) >= 1);
    }
    // A proof that skips a source, or finds the range GPU-resident, stays a gap.
    let present_gpu = [PROGRAM_ABSENT_SEARCHED[0], PROGRAM_ABSENT_SEARCHED[1], PROGRAM_ABSENT_SEARCHED[2],
        PROGRAM_ABSENT_SEARCHED[3], (SearchSource::GpuResources, SearchResult::Present("image over the program range"))];
    for searched in [&PROGRAM_ABSENT_SEARCHED[..4], &present_gpu[..]] {
        let wrong = [AbsentInputProof { searched, ..program_absent_proof(&expected[0]) }, program_absent_proof(&expected[1])];
        let audit = audit_absent(&rows, &entries, &all, &expected, &wrong);
        assert_eq!(audit.families["wifdraw"].residual, 0);
    }
    // One stage's stop alone leaves the other class open.
    let audit = audit_absent(&rows, &entries, &[&present, &stops[0]], &expected, &proofs);
    assert_eq!(audit.families["wifdraw"].residual, 0);
    assert!(missing_gaps(&audit) >= 1);

    // Present: the program is read and stores nothing. The route takes its pass arm, the inert-code row's own
    // witness, and the missing-input row has no event.
    assert!(present.events().all(|(_, _, input)| input.row != row));
    assert!(present.events().any(|(event, _, input)| input.row.check == "draw.inert_stage_code"
        && event.branch() == "draw.inert_stage_code.no_stores"));
    let audit = audit_absent(&rows, &entries, &[&present], &expected, &proofs);
    assert_eq!(audit.families["wifdraw"].residual, 0);
    assert!(missing_gaps(&audit) >= 1);
    assert!(audit.missing().iter().all(|gap| !(gap.contains(" | draw.inert_stage_code | ")
        && gap.contains("branch=draw.inert_stage_code.no_stores "))), "{}", audit.report());
}

#[test]
fn cached_origin_requires_identity_and_remains_pending_until_adopted() {
    let mut batch = WitnessBatch::default();
    let original = input(CHECKED, "small", exact());
    {
        let mut evaluation = Evaluation::<On>::begin(&mut batch, || original.clone());
        assert_eq!(checked_entry(&mut evaluation, 7), Ok(8));
    }
    {
        let mut different = original.clone();
        different.device_offer += 1;
        let mut evaluation = Evaluation::<On>::begin(&mut batch, || different);
        assert!(!evaluation.reuse_cached(0));
    }
    {
        let mut evaluation = Evaluation::<On>::begin(&mut batch, || original);
        assert!(!evaluation.reuse_cached(30));
        assert!(evaluation.reuse_cached(0));
    }
    let events: Vec<_> = batch.events().collect();
    assert_eq!(events.len(), 1);
    assert_eq!(events[0].0.cached_origin(), None);
}
#[path = "wave_reduction.rs"]
mod wave_reduction;

fn wave_reduction_entries() -> Vec<Entry<'static>> {
    const CROSSWALK: &str = include_str!("../gpu/native_frame/issue/allwhy/catalogue/wiftrans.seal.tsv");
    rdna::seal::registry::parse("wiftrans", CROSSWALK).unwrap()
        .into_iter().filter(|entry| wave_reduction::owns(entry.row.owner)).collect()
}

#[test]
fn wave_reduction_domains() {
    const CATALOGUE: &str = include_str!("../gpu/native_frame/issue/allwhy/catalogue/wiftrans.tsv");
    let rows: Vec<_> = catalogues::parse("wiftrans", CATALOGUE).unwrap()
        .into_iter().filter(|row| wave_reduction::owns(row.key.owner)).collect();
    assert_eq!(rows.len(), 22);
    let entries = wave_reduction_entries();
    let batch = wave_reduction::collect(&entries);
    let domains = wave_reduction::proofs(&entries);
    for proof in &domains {
        assert!((proof.executable)(proof.classes, proof.premises));
        assert!(!(proof.executable)(&[], proof.premises));
        assert!(!(proof.executable)(proof.classes, "unrestricted"));
    }
    let proofs = Proofs { domains: &domains, ..Proofs::default() };
    let audit = verify(rows, &entries, [&batch], AuditMode::UNIT, &proofs).unwrap();
    assert_eq!(audit.gap_rows(), 0, "{}", audit.report());
}

#[path = "translation_domains.rs"]
mod translation_domains;

#[test]
fn translator_input_seals() {
    use crate::gpu::native_frame::issue::allwhy::what_if::translator_inputs;
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let catalogue = catalogues::Catalogue::in_tree(root, "wiftrans").unwrap();
    let entries = catalogue.entries().unwrap();
    let entries: Vec<_> = entries.into_iter().filter(|entry| entry.proof == translator_inputs::TEST).collect();
    let keys: BTreeSet<_> = entries.iter().map(|entry| entry.row).collect();
    assert_eq!(keys.len(), 60);
    let rows = catalogue.catalogue_rows().unwrap().into_iter().filter(|row| keys.contains(&row.key));
    let (batch, domains) = translator_inputs::fixtures();
    let proofs = Proofs { domains: &domains, ..Proofs::default() };
    let audit = verify(rows, &entries, [&batch], AuditMode::UNIT, &proofs).unwrap();
    assert_eq!(audit.gap_rows(), 0, "{}", audit.report());
}


const FETCH_COPY_KEYS: &[&str] = &[
    "texture_is_target:predraw_copy",
    "texture_is_target:depth_written:plane_copy_unavailable",
];

fn fetch_retirement() -> RetiredProof<'static> {
    const TEST: &str = "seal_audit::tests::retired_fetched_bits_has_no_production_consumer";
    let mut proofs = retired::proofs("wiftrans", |test| (test == TEST).then_some(fetched_bits_is_research_only as fn() -> bool));
    assert_eq!(proofs.len(), 1, "one wiftrans retirement in retired.tsv");
    let proof = proofs.pop().unwrap();
    assert_eq!(proof.row.owner, "crates/rdna/src/analysis.rs::fetched_bits");
    assert_eq!(proof.replacements, FETCH_COPY_KEYS);
    proof
}

fn fetched_bits_is_research_only() -> bool {
    fn test_module(source: &str, declaration: &str) -> bool {
        source.lines().zip(source.lines().skip(1))
            .any(|(attribute, item)| attribute == "#[cfg(test)]" && item == declaration)
    }

    fn search(workspace: &std::path::Path, dir: &std::path::Path) -> bool {
        std::fs::read_dir(dir).unwrap().all(|entry| {
            let path = entry.unwrap().path();
            if path.is_dir() {
                return search(workspace, &path);
            }
            if path.extension().and_then(|ext| ext.to_str()) != Some("rs") {
                return true;
            }
            let relative = path.strip_prefix(workspace).unwrap().to_str().unwrap().replace('\\', "/");
            let source = std::fs::read_to_string(path).unwrap();
            // The two test submodules are excluded from the production graph.
            let excluded = match relative.as_str() {
                "crates/runtime/src/gpu/direct/store/covscan.rs" => {
                    test_module(include_str!("../gpu/direct/store.rs"), "mod covscan;")
                }
                "crates/rdna/src/lanes/taint/tests.rs" => {
                    test_module(include_str!("../../../rdna/src/lanes/taint.rs"), "mod tests;")
                }
                _ => false,
            };
            if excluded {
                return true;
            }
            let pops_checks = relative == "crates/rdna/src/translate/what_if/pops_checks.rs";
            if pops_checks && !test_module(&source, "mod tests {") {
                return false;
            }
            source.lines().take_while(|line| !pops_checks || *line != "mod tests {").all(|line| {
                !line.split("//").next().unwrap().split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
                    .any(|token| token == "fetched_bits")
                    || relative == "crates/rdna/src/analysis.rs" && line.starts_with("pub fn fetched_bits(")
                    // The audit itself names the legacy producer by key.
                    || relative == "crates/runtime/src/seal_audit/tests.rs"
            })
        })
    }
    let workspace = catalogues::runtime_path().parent().unwrap().parent().unwrap();
    search(workspace, &workspace.join("crates/rdna/src"))
        && search(workspace, &workspace.join("crates/runtime/src"))
}

#[test]
fn retired_fetched_bits_has_no_production_consumer() {
    let retirement = fetch_retirement();
    let current = catalogues::Catalogue::in_tree(catalogues::runtime_path(), "wiftrans").unwrap();
    let rows: Vec<_> = current.catalogue_rows().unwrap().into_iter()
        .filter(|row| row.key == retirement.row).collect();
    assert_eq!(rows.len(), 1);
    assert!(current.entries().unwrap().iter().all(|entry| entry.row != retirement.row));
    assert!(catalogues::reconcile(&rows, &rows, &[], &[]).is_err());
    for bad in [
        RetiredProof { replacements: &[], ..fetch_retirement() },
        RetiredProof { replacements: &["unregistered_plane_copy"], ..fetch_retirement() },
        RetiredProof { test: "", ..fetch_retirement() },
        RetiredProof { executable: || false, ..fetch_retirement() },
    ] {
        assert!(catalogues::reconcile(&rows, &rows, &[], &[bad]).is_err());
    }
    catalogues::reconcile(&rows, &rows, &[], &[fetch_retirement()]).unwrap();
    let proofs = Proofs { retired: &[retirement], ..Proofs::default() };
    let audit = verify(rows, &[], [], AuditMode::UNIT, &proofs).unwrap();
    assert_eq!(audit.gap_rows(), 0, "{}", audit.report());
    assert!(audit.report().contains("RETIRED wiftrans"));
}

#[test]
fn translation_seal_domains() {
    const CATALOGUE: &str = include_str!("../gpu/native_frame/issue/allwhy/catalogue/wiftrans.tsv");
    let entries = translation_domains::entries();
    let keys: BTreeSet<_> = entries.iter().map(|entry| entry.row).collect();
    let sorted = [
        "crates/rdna/src/vgprs.rs", "crates/rdna/src/analysis.rs",
        "crates/rdna/src/translate/alu.rs", "crates/rdna/src/translate/sgframe.rs",
        "crates/rdna/src/translate/wlane.rs",
    ];
    let rows: Vec<_> = catalogues::parse("wiftrans", CATALOGUE).unwrap().into_iter()
        .filter(|row| row.key.owner.split_once("::").is_some_and(|(file, _)| sorted.contains(&file)))
        .collect();
    assert_eq!(rows.len(), 53);
    assert_eq!(rows.iter().filter(|row| !row.retired).map(|row| row.key).collect::<BTreeSet<_>>(), keys);
    let sizing_batches = translation_domains::collect_sizing(&entries);
    let other_batches = translation_domains::collect_other(&entries);
    let domains = translation_domains::domains(&entries);
    let proofs = Proofs { domains: &domains, retired: &[fetch_retirement()], ..Proofs::default() };
    let audit = verify(rows.iter().copied(), &entries, sizing_batches.iter().chain(&other_batches), AuditMode::UNIT, &proofs).unwrap();
    eprint!("{}", audit.report());
    assert_eq!(audit.gap_rows(), 0, "{}", audit.report());
    let vgpr_rows: Vec<_> = rows.into_iter().filter(|row| row.retired || row.key.owner.starts_with("crates/rdna/src/vgprs.rs::")).collect();
    assert_eq!(vgpr_rows.len(), 40);
    let keys: BTreeSet<_> = vgpr_rows.iter().map(|row| row.key).collect();
    let entries = translation_domains::entries().into_iter().filter(|entry| keys.contains(&entry.row)).collect::<Vec<_>>();
    let lane = verify(vgpr_rows, &entries, &sizing_batches, AuditMode::UNIT, &proofs).unwrap();
    eprint!("fixtrwave4\n{}", lane.report());
    assert_eq!(lane.gap_rows(), 0, "{}", lane.report());
}


#[test]
fn translation_replay_matches_consumed_native_wave_guards() {
    use crate::gpu::native_frame::stagedecode::{DeviceFacts, common_spec_of};
    use crate::gpu::offer_modes::Modes;
    use rdna::translate::{self, SgFrame, Stage};

    let mut capture = translation_replay::Capture::default();
    let mut batch = WitnessBatch::default();
    let device = Modes::NONE;
    let mut spec = common_spec_of(&DeviceFacts::default(), Stage::Fragment);
    spec.wave64 = true;
    let mut words = wave_reduction::REDUCTION;
    for (version, valid) in [true, false].into_iter().enumerate() {
        let at = capture.operands(12, 1, device.digest_bits(), "captured graphics specialization");
        if !valid {
            words[15] = 0x0001_3f12;
        }
        let code = rdna::decode_native_program(&words).unwrap();
        let plan = rdna::analysis::analyze_native(&code, 0, 0, &Default::default());
        let output = device.translate_sealed::<true>(&code, &plan, &spec, &mut batch, at, |_| {});
        let off = translate::what_if::translate_for_replay(
            &code, &plan, &spec, SgFrame::Exact32, device.gfx_lanes, device.pops_memory_model,
        );
        assert_eq!(output.map(|out| (out.spirv, out.warnings)), off.map(|out| (out.spirv, out.warnings)));
        let branch = if valid { "wave.chain.accept" } else { "wave.chain.reject" };
        assert!(batch.events().any(|(w, _, input)| {
            w.branch() == branch && input.row.check == "site.39c132a1ef5b.1"
                && input.occurrence.command == 12 && input.occurrence.version == version as u64
                && input.occurrence.generation >> 56 == 1
        }));
    }
    let mut report = String::new();
    capture.report(&batch, &mut report);
    assert!(report.contains("rejected=0"), "{report}");
    assert!(!report.contains("exact_rows=0"), "{report}");
}


#[test]
fn translation_replay_preserves_the_pops_signature_without_store_witnesses() {
    use crate::gpu::native_frame::stagedecode::{DeviceFacts, common_spec_of};
    use crate::gpu::offer_modes::Modes;
    use rdna::translate::{self, SgFrame, Stage};

    let mut capture = translation_replay::Capture::default();
    let mut batch = WitnessBatch::default();
    let device = Modes::NONE;
    let mut spec = common_spec_of(&DeviceFacts::default(), Stage::Fragment);
    spec.cs_rsrc2 = translate::RSRC2_LOAD_COLLISION_WAVEID;
    spec.vgprs = Some(rdna::vgprs::Allocation::of_field(0, false));
    // A delivered collision slot makes native POPS validate every retained
    // scalar read, even in a program without the ordered polling loop.
    for mnemonic in ["v_mov_b32", "v_movrels_b32"] {
        let opcode = rdna::tables::VOP1.iter().find(|(_, name)| name.split('/').next() == Some(mnemonic)).unwrap().0;
        let words = [0x7e02_0100 | u32::from(opcode) << 9, 0xbf81_0000];
        let code = rdna::decode_native_program(&words).unwrap();
        let plan = rdna::analysis::analyze_native(&code, 0, 0, &Default::default());
        let source = capture.operands(21, 1, device.digest_bits(), "captured graphics specialization");
        let output = device.translate_sealed::<true>(&code, &plan, &spec, &mut batch, source, |_| {});
        let native = translate::what_if::translate_for_replay(
            &code, &plan, &spec, SgFrame::Exact32, device.gfx_lanes, device.pops_memory_model,
        );
        assert_eq!(output.map(|out| (out.spirv, out.warnings)), native.map(|out| (out.spirv, out.warnings)));
        assert!(batch.events().all(|(w, _, _)| !w.branch().starts_with("vgpr.")), "{mnemonic}");
    }
    let mut report = String::new();
    capture.report(&batch, &mut report);
    assert!(!report.contains("vgpr."), "{report}");
    assert!(report.contains("rejected=0"), "{report}");
}

fn checked_batch(values: &[u32]) -> WitnessBatch {
    let mut batch = WitnessBatch::default();
    for &value in values {
        let class = if value < 8 { "small" } else { "large" };
        let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(CHECKED, class, exact()));
        let _ = checked_entry(&mut evaluation, value);
    }
    batch
}

fn checked_rows(kinds: &'static str) -> [Row<'static>; 1] {
    [Row { key: CHECKED, kinds, source: SOURCE, retired: false }]
}

const CHECKED_FAIL_LIVE_ONLY: LiveOnlyBranchProof<'static> = LiveOnlyBranchProof {
    row: CHECKED,
    branch: "example.checked.fail",
    boundary: rdna::seal::registry::SiteOwner { file: "crates/rdna/src/seal_example.rs", function: "checked" },
    reason: "example_live_only",
    reference: "seal_example.rs: integer bound",
};

#[test]
fn fixm4gap_live_only_branch_never_counts_as_witnessed() {
    let entries: Vec<_> = registered().into_iter().filter(|entry| entry.row == CHECKED).collect();
    let audit_with = |batch: &WitnessBatch, branches: &[LiveOnlyBranchProof<'static>]| {
        verify(checked_rows("E"), &entries, [batch], AuditMode::UNIT,
            &Proofs { live_only_branches: branches, ..Proofs::default() }).unwrap()
    };
    let pass_only = checked_batch(&[7]);
    // No proof: the unwitnessed failing branch is a gap.
    assert_eq!(audit_with(&pass_only, &[]).gap_rows(), 1);
    // One registered branch proved live-only, the other witnessed: LIVE-ONLY, never witnessed, and the row names the branch.
    let audit = audit_with(&pass_only, &[CHECKED_FAIL_LIVE_ONLY]);
    let count = &audit.families["example"];
    assert_eq!((count.witnessed, count.live_only, count.gaps), (0, 1, 0), "{}", audit.report());
    assert_eq!(audit.live_only_branch_rows().len(), 1);
    assert!(audit.live_only_branch_rows()[0].contains("branch=example.checked.fail")
        && audit.live_only_branch_rows()[0].contains("reason=example_live_only"), "{}", audit.report());
    assert!(audit.report().contains("LIVE-ONLY-BRANCH example | seal_example.rs::checked"));
    // The proof never stands in for another branch: with the passing branch unwitnessed the row is a gap.
    let fail_only = checked_batch(&[8]);
    assert_eq!(audit_with(&fail_only, &[CHECKED_FAIL_LIVE_ONLY]).gap_rows(), 1);
    // No evidence at all: the passing branch is open, a gap.
    assert_eq!(audit_with(&WitnessBatch::default(), &[CHECKED_FAIL_LIVE_ONLY]).gap_rows(), 1);
    // Must change nothing: both branches witnessed, the row is witnessed and no LIVE-ONLY branch is named.
    let both = checked_batch(&[7, 8]);
    let audit = audit_with(&both, &[CHECKED_FAIL_LIVE_ONLY]);
    let count = &audit.families["example"];
    assert_eq!((count.witnessed, count.live_only, count.gaps), (1, 0, 0), "{}", audit.report());
    assert!(audit.live_only_branch_rows().is_empty());
    // Invalid proofs: an unregistered branch, no reason, an unknown boundary, or two branches of one row.
    for bad in [
        vec![LiveOnlyBranchProof { branch: "example.checked.unregistered", ..CHECKED_FAIL_LIVE_ONLY }],
        vec![LiveOnlyBranchProof { reason: " ", ..CHECKED_FAIL_LIVE_ONLY }],
        vec![LiveOnlyBranchProof { boundary: rdna::seal::registry::SiteOwner { file: "elsewhere.rs", function: "checked" }, ..CHECKED_FAIL_LIVE_ONLY }],
        vec![CHECKED_FAIL_LIVE_ONLY, LiveOnlyBranchProof { branch: "example.checked.pass", ..CHECKED_FAIL_LIVE_ONLY }],
    ] {
        let audit = audit_with(&pass_only, &bad);
        assert_eq!(audit.gap_rows(), 1, "{}", audit.report());
        assert_eq!(audit.families["example"].live_only, 0);
        assert!(audit.missing().iter().any(|gap| gap.contains("invalid LIVE-ONLY branch proof")), "{}", audit.report());
        let proofs = Proofs { live_only_branches: &bad, ..Proofs::default() };
        assert!(live_only_branch_of(&proofs, CHECKED, &entries).is_none());
    }
    // The replay audit takes the same one valid proof.
    let one = [CHECKED_FAIL_LIVE_ONLY];
    let proofs = Proofs { live_only_branches: &one, ..Proofs::default() };
    assert_eq!(live_only_branch_of(&proofs, CHECKED, &entries).map(|proof| proof.branch), Some("example.checked.fail"));
    assert!(live_only_branch_of(&proofs, OTHER, &entries).is_none());
    // The registered device view proof names a registered branch of its row, with the named reason.
    let draw = catalogues::Catalogue::in_tree(catalogues::runtime_path(), "wifdraw").unwrap();
    let device = crate::gpu::native_frame::images::DEVICE_VIEW_LIVE_ONLY;
    assert_eq!(device.reason, "device_out_of_memory_live_only");
    let device_proofs = [device];
    let proofs = Proofs { live_only_branches: &device_proofs, ..Proofs::default() };
    let row_entries: Vec<_> = draw.entries().unwrap().into_iter().filter(|entry| entry.row == device.row).collect();
    assert_eq!(live_only_branch_of(&proofs, device.row, &row_entries).map(|proof| proof.branch), Some("draw.target.device_view.failed"));
}

fn retired_t(executable: fn() -> bool) -> RetiredKindProof<'static> {
    RetiredKindProof { row: CHECKED, kind: InputKind::Tainted, reason: "example has no earlier writer",
        retired_by: "fixm4gap", test: "example_kind_test", executable }
}

#[test]
fn fixm4gap_retired_kind_closes_only_an_unregistered_prescribed_kind() {
    let entries: Vec<_> = registered().into_iter().filter(|entry| entry.row == CHECKED).collect();
    let both = checked_batch(&[7, 8]);
    let audit_with = |kinds: &'static str, retired: &[RetiredKindProof<'static>]| {
        verify(checked_rows(kinds), &entries, [&both], AuditMode::UNIT,
            &Proofs { retired_kinds: retired, ..Proofs::default() }).unwrap()
    };
    // T prescribed and not registered: a missing registration gap.
    let audit = audit_with("T/E", &[]);
    assert_eq!(audit.gap_rows(), 1);
    assert!(audit.missing().iter().any(|gap| gap.contains("prescribed=T actual=none | missing class/branch registration")));
    // Retired with a passing test: the row is judged on its E branches alone, and the report names the retired kind.
    let audit = audit_with("T/E", &[retired_t(|| true)]);
    let count = &audit.families["example"];
    assert_eq!((count.witnessed, count.gaps), (1, 0), "{}", audit.report());
    assert!(audit.report().contains("RETIRED-KIND example | seal_example.rs::checked | example.checked | part=0"));
    assert!(audit.report().contains("kind=T | reason=example has no earlier writer | retired_by=fixm4gap"));
    // Invalid: a failing test, a registered kind, a kind the catalogue does not prescribe, an empty reason.
    for (kinds, bad) in [
        ("T/E", retired_t(|| false)),
        ("T/E", RetiredKindProof { kind: InputKind::Exact, ..retired_t(|| true) }),
        ("E", retired_t(|| true)),
        ("T/E", RetiredKindProof { reason: "", ..retired_t(|| true) }),
    ] {
        let audit = audit_with(kinds, &[bad]);
        assert_eq!(audit.gap_rows(), 1, "{}", audit.report());
        assert!(audit.missing().iter().any(|gap| gap.contains("invalid kind retirement")), "{}", audit.report());
    }
    // The file's kind section: the one retired kind, found by the replay audit's lookup and by no other kind.
    let kinds = retired::kinds();
    assert_eq!(kinds.len(), 1);
    assert_eq!((kinds[0].key.check, kinds[0].kind), ("draw.target.unattempted_device_result", InputKind::Tainted));
    assert!(retired::kind_retired(kinds[0].key, InputKind::Tainted).is_some());
    assert!(retired::kind_retired(kinds[0].key, InputKind::Device).is_none());
    assert!(kinds[0].retired_by.contains("efe1ff57d"));
    // Must change nothing: the row retirements of the file are the same rows as before, and the two of the ES_GS and GS program high words (fixlive3), and the EXEC_IF_OVERLAPPED row (fixlive4), and the multisample metadata, not-EOP and GE_INDX_OFFSET rows of the fixm9 merge.
    assert_eq!(retired::rows().len(), 28);
}
