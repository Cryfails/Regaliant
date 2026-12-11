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
    let wave_entries = wave_reduction_entries();
    let wave_batch = wave_reduction::collect(&wave_entries);
    let wave_proofs = wave_reduction::proofs(&wave_entries);
    let proofs = Proofs { domains: &wave_proofs, ..Proofs::default() };
    let audit = verify(rows, &entries, [&wave_batch], AuditMode::UNIT, &proofs).unwrap();
    // Keep the table in the lane log even when libtest captures normal test output.
    std::io::stdout()
        .lock()
        .write_all(audit.report().as_bytes())
        .unwrap();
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
    assert_eq!(rows.iter().map(|row| row.key).collect::<BTreeSet<_>>(), keys);
    let batches = translation_domains::collect(&entries);
    let domains = translation_domains::domains(&entries);
    let proofs = Proofs { domains: &domains, ..Proofs::default() };
    let audit = verify(rows, &entries, &batches, AuditMode::UNIT, &proofs).unwrap();
    eprint!("{}", audit.report());
    assert_eq!(audit.gap_rows(), 0, "{}", audit.report());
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
fn translation_replay_records_the_signature_pops_preparation_uses() {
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
    for (mnemonic, expected) in [("v_mov_b32", "vgpr.relative_sig.pass"), ("v_movrels_b32", "vgpr.relative_sig.fail")] {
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
        assert!(batch.events().any(|(w, _, input)| {
            w.branch() == expected && input.row.check == "site.3d99c27cb0e9.1"
        }), "{mnemonic}");
    }
    let mut report = String::new();
    capture.report(&batch, &mut report);
    assert!(report.contains("seal_translation_check=site.3d99c27cb0e9.1 branch=vgpr.relative_sig.fail"), "{report}");
    assert!(report.contains("rejected=0"), "{report}");
}
