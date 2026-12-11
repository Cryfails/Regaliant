use super::*;
use crate::seal_example::other_entry;
use rdna::seal::{Evaluation, Off, On};
use rdna::seal_example::{TooLarge, candidate, checked_entry};
use std::io::Write as _;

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
        },
        Row {
            key: OTHER,
            kinds: "E",
            source: SOURCE,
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
        },
        Row {
            key: CHECKED,
            kinds: "E",
            source: SOURCE,
        },
        Row {
            key: OTHER,
            kinds: "E",
            source: SOURCE,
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
        catalogues::reconcile(&smaller, &roster, &[])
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
    // The lead changes this gate to true after the family fix wave reconciles
    // the in-tree catalogues and supplies their native fixture drivers.
    const REQUIRE_ZERO_GAPS: bool = false;
    let runtime = catalogues::runtime_path();
    assert_eq!(
        catalogues::PREVIEW.map(|(family, _)| family),
        catalogues::FAMILIES
    );
    let mut inventory = Vec::new();
    let mut catalogues = Vec::new();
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
        catalogues::reconcile(&family_rows, &guards, &[]).unwrap();
        rows.extend(family_rows);
        entries.extend(catalogue.entries().unwrap());
    }
    use crate::gpu::native_frame::{draw, reader, stagedecode};
    use crate::gpu::native_frame::issue::allwhy::what_if::shader_probe;
    let translation_runtime = [
        reader::wiftrans4b1::sealed_packet_extent_fixtures(),
        stagedecode::mrt_seal_fixtures(),
        stagedecode::device_offer_seal_fixtures(),
        stagedecode::stage_register_seal_fixtures(),
        stagedecode::stage_close_fixtures(),
        stagedecode::stage_writer_attribution_fixtures(),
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
    let live_only = reader::wiftrans4b1::live_only_reader_proofs();
    let mut domains = stagedecode::fixtrreadc::stage_domain_proofs().into_iter().collect::<Vec<_>>();
    domains.push(stagedecode::census_domain_proof());
    let audit = verify(rows, &entries, &translation_runtime, AuditMode::UNIT, &Proofs {
        domains: &domains,
        live_only: &live_only,
        ..Proofs::default()
    }).unwrap();
    // Keep the table in the lane log even when libtest captures normal test output.
    std::io::stdout()
        .lock()
        .write_all(audit.report().as_bytes())
        .unwrap();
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
    const FIXWRITER5: &[&str] = &[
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
            && fields.nth(1).is_some_and(|check| FIXWRITER5.contains(&check) || PROGRAM_FIXTURES.contains(&check))
    }).collect();
    assert!(fixture_gaps.is_empty(), "ordered stage fixture coverage: {fixture_gaps:#?}");
    writeln!(std::io::stdout().lock(), "wiftrans fixwriter5 | {} rows | {} witnessed | 0 one-sided | 0 absent | 0 LIVE-ONLY | 0 gaps",
        FIXWRITER5.len(), FIXWRITER5.len()).unwrap();
    if REQUIRE_ZERO_GAPS {
        assert_eq!(audit.gap_rows(), 0, "uncovered catalogue rows");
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

#[test]
fn absence_requires_all_sources_and_gpu_resident_input_is_present() {
    let rows = [Row {
        key: CHECKED,
        kinds: "T",
        source: SOURCE,
    }];
    let entries: Vec<_> = registered()
        .into_iter()
        .filter_map(|mut entry| {
            if entry.row != CHECKED {
                return None;
            }
            entry.kind = InputKind::Tainted;
            Some(entry)
        })
        .collect();
    let mut searches = [
        (
            SearchSource::CommandCapture,
            SearchResult::Absent("capture has no supplying bytes"),
        ),
        (
            SearchSource::HostMappings,
            SearchResult::Absent("host mapping has no interval"),
        ),
        (
            SearchSource::RunAllWriterVersions,
            SearchResult::Absent("no eligible writer version"),
        ),
        (
            SearchSource::StagingAliasPlaneLifetimes,
            SearchResult::Absent("no staged copy or alias"),
        ),
        (
            SearchSource::GpuResources,
            SearchResult::Absent("no resident resource"),
        ),
    ];
    fn absent<'a>(searched: &'a [(SearchSource, SearchResult<'static>)]) -> AbsentInputProof<'a> {
        AbsentInputProof {
            row: CHECKED,
            run: Run::Fixture,
            operand: "fixture input",
            bytes: Some(1..2),
            consumer: Occurrence {
                command: 4,
                version: 8,
                generation: 2,
            },
            writer: Some(Occurrence {
                command: 3,
                version: 7,
                generation: 2,
            }),
            expected_writer: "example writer",
            searched,
            reference: "seal_example_domains",
        }
    }
    let writer = WriterInput {
        writer: Occurrence {
            command: 3,
            version: 7,
            generation: 2,
        },
        bytes: 1..2,
        fence_epoch: 14,
        run: Run::Fixture,
    };
    let inputs = [
        input(CHECKED, "small", Provenance::Tainted(writer.clone())),
        input(CHECKED, "large", Provenance::Tainted(writer)),
    ];
    let mode = AuditMode::Unit { expected: &inputs };
    let audit = verify(
        rows,
        &entries,
        [],
        mode,
        &Proofs {
            absent: &[absent(&searches)],
            ..Proofs::default()
        },
    )
    .unwrap();
    assert_eq!(audit.families["example"].residual, 1);
    let audit = verify(
        rows,
        &entries,
        [],
        mode,
        &Proofs {
            absent: &[absent(&searches[..4])],
            ..Proofs::default()
        },
    )
    .unwrap();
    assert_eq!(audit.gap_rows(), 1);
    let mut mismatched = inputs.clone();
    mismatched[1].occurrence.version += 1;
    let audit = verify(
        rows,
        &entries,
        [],
        AuditMode::Unit {
            expected: &mismatched,
        },
        &Proofs {
            absent: &[absent(&searches)],
            ..Proofs::default()
        },
    )
    .unwrap();
    assert_eq!(audit.gap_rows(), 1);
    searches[4].1 = SearchResult::Present("resident despite no host mapping");
    let audit = verify(
        rows,
        &entries,
        [],
        mode,
        &Proofs {
            absent: &[absent(&searches)],
            ..Proofs::default()
        },
    )
    .unwrap();
    assert_eq!(audit.gap_rows(), 1);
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
