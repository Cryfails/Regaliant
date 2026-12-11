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
            retired: false,
            source: SOURCE,
        },
        Row {
            key: OTHER,
            kinds: "E",
            retired: false,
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
            retired: false,
            source: SOURCE,
        },
        Row {
            key: CHECKED,
            kinds: "E",
            retired: false,
            source: SOURCE,
        },
        Row {
            key: OTHER,
            kinds: "E",
            retired: false,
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
    let retired = crate::gpu::native_frame::issue::allwhy::what_if::wifdraw::fixdrawsc_retirements();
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
            catalogues::reconcile(&family_rows, &guards, &[(old, selection), (predicted_extent, guarded_extent)], &retired).unwrap();
        } else {
            catalogues::reconcile(&family_rows, &guards, &[], &[]).unwrap();
        }
        rows.extend(family_rows);
        entries.extend(catalogue.entries().unwrap());
    }
    let mut draw_batches = crate::gpu::native_frame::issue::allwhy::what_if::wifdraw::seal_unit_batches();
    draw_batches.extend(crate::gpu::native_frame::issue::allwhy::what_if::wifdraw::fixdrawsc_batches());
    let domains = crate::gpu::native_frame::issue::allwhy::what_if::wifdraw::fixdrawsc_domains();
    let proofs = Proofs { domains: &domains, retired: &retired, ..Proofs::default() };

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

    let audit = verify(rows, &entries, &draw_batches, AuditMode::UNIT, &proofs).unwrap();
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
        retired: false,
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
