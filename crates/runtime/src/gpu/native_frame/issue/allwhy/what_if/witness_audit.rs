//! Catalogue acceptance checks for the packet reader and graphics stage decode.

use super::{Outcome, Rule, Scope};
use std::{cell::RefCell, collections::{BTreeMap, BTreeSet}};

const CATALOGUE: &str = include_str!("../catalogue/wiftrans.tsv");

#[derive(Default)]
struct Witnesses {
    pass: bool,
    fail: bool,
    proof: bool,
    tainted: bool,
    varies: bool,
    static_guards: BTreeSet<bool>,
    dispositions: BTreeSet<&'static str>,
    decisive: BTreeSet<(&'static str, &'static str, bool)>,
}

thread_local! {
    static AUDIT: RefCell<Option<BTreeMap<&'static str, Witnesses>>> = const { RefCell::new(None) };
}

pub(crate) fn collect_reader_without_hook(at: crate::gpu::native_frame::compute::At, visit: crate::gpu::native_frame::reader::ReaderPredicateVisit) {
    if AUDIT.with_borrow(|audit| audit.is_some()) {
        let mut scope = Scope::default();
        super::wiftrans::record_reader(&mut scope, at, visit);
        collect(&scope);
    }
}

pub(crate) fn collect(scope: &Scope) {
    AUDIT.with_borrow_mut(|audit| {
        let Some(audit) = audit else { return };
        for row in scope.checks.values().flatten() {
            let Rule::WifTrans(check) = row.rule else {
                continue;
            };
            let witnesses = audit.entry(check.metadata().0).or_default();
            match row.outcome {
                Outcome::Assumed { .. } => witnesses.proof = true,
                Outcome::Tainted { .. } => witnesses.tainted = true,
                Outcome::StageTainted { .. } => witnesses.tainted = true,
                Outcome::Finite { .. }
                | Outcome::MaskEqual { .. }
                | Outcome::WordEquality
                | Outcome::MaskedBranch { .. }
                | Outcome::BranchTargets { .. }
                | Outcome::PairOffsets { .. }
                | Outcome::SampleModes { .. }
                | Outcome::UserSgprCounts { .. }
                | Outcome::ProgramEnable { .. }
                | Outcome::InterfaceDomain { .. }
                | Outcome::StageSpecDomain { .. }
                | Outcome::Disposition { encodings: Some(_), .. }
                | Outcome::Interval { .. }
                | Outcome::VertexOutputDomain { .. } => witnesses.varies = true,
                _ => {}
            }
            if !row.has_native_predicate() {
                continue;
            }
            if let Some(branch) = row.decisive_branch() {
                witnesses.decisive.insert(branch);
            }
            match row.outcome {
                Outcome::Exact(true) => witnesses.pass = true,
                Outcome::Selector { taken: true, .. } => witnesses.pass = true,
                Outcome::Policy { pass } => {
                    witnesses.static_guards.insert(pass);
                }
                Outcome::Disposition { route, encodings: None } => {
                    witnesses.dispositions.insert(route);
                }
                Outcome::Exact(false) | Outcome::Selector { taken: false, .. } => {
                    witnesses.fail = true
                }
                _ => {}
            }
        }
    });
}

fn decisive_pair(id: &str, witness: Option<&Witnesses>) -> Option<bool> {
    use super::wiftrans_stage as site;
    let (predicate, pass, fail) = match id {
        "stream_tail" => ("packet_extent", "extent_fits", "extent_undefined"),
        id if id == site::WALK_IN_RANGE.id => ("packet_extent", "extent_fits", "extent_truncated"),
        id if id == site::PS_EXPORT_EXIT.id || id == site::PIXEL_EXPORT.id || id == "stage.pixel.export_format" =>
            ("pixel_export_format", "format_accepted", "format_refused"),
        id if id == site::SURVEY_WRAP_INPUT.id => ("survey_pixel_wrap", "wrap_supported", "wrap_unoffered"),
        "stage.program.registration" => ("stage_registration", "registration_accepted", "registration_refused"),
        "stage.resources" => ("stage_resource_result", "resources_resolved", "resources_refused"),
        "stage.payload" => ("stage_payload_result", "payload_resolved", "payload_refused"),
        _ => return None,
    };
    Some(witness.is_some_and(|w| {
        w.decisive.contains(&(predicate, pass, true)) && w.decisive.contains(&(predicate, fail, false))
            && (id != "stream_tail" || w.decisive.contains(&(predicate, "extent_truncated", false)))
    }))
}

#[test]
fn extent_audit_rejects_partitions_other_predicates_and_wrong_branch_outcomes() {
    let mut witness = Witnesses { pass: true, fail: true, varies: true, ..Default::default() };
    witness.decisive.extend([
        ("packet_extent", "extent_fits", true),
        ("packet_extent", "extent_truncated", false),
        ("packet_header", "extent_undefined", false),
        ("packet_extent", "extent_undefined", true),
    ]);
    assert_eq!(decisive_pair("stream_tail", Some(&witness)), Some(false));
    witness.decisive.insert(("packet_extent", "extent_undefined", false));
    assert_eq!(decisive_pair("stream_tail", Some(&witness)), Some(true));
}

fn owned(owner: &str) -> bool {
    let owner = owner.split_once("::").unwrap().0;
    matches!(
        owner,
        "crates/runtime/src/gpu/native_frame/reader.rs"
            | "crates/runtime/src/gpu/native_frame/stagedecode.rs"
    )
}

#[test]
fn reader_and_stage_catalogue_requires_native_witness_pairs_or_named_residuals() {
    // The decisions use branch markers keyed by source and mode. A reader
    // partition or an independent proof visit cannot satisfy those rows.
    let mut missing = crate::gpu::native_frame::stagedecode::translation_checks::translation_refusal_audit_visits_deciding_branches();
    AUDIT.with_borrow_mut(|audit| *audit = Some(BTreeMap::new()));
    super::wiftrans::tests::audit_reader_fixtures();
    crate::gpu::native_frame::reader::wiftrans4b1::audit_reader_fixtures();
    crate::gpu::native_frame::stagedecode::audit_stage_fixtures();
    let witnesses = AUDIT.with_borrow_mut(|audit| audit.take().unwrap());
    let mut count = 0;
    let mut residuals = 0;
    let mut ids = std::collections::BTreeSet::new();
    for line in CATALOGUE.lines().skip(1) {
        let columns: Vec<_> = line.split('\t').collect();
        if !owned(columns[0]) {
            continue;
        }
        let [owner, id, _, mode, source, status, _] = columns[..] else {
            panic!("invalid catalogue row: {line}")
        };
        count += 1;
        if !ids.insert(id) || source.is_empty() || !matches!(mode, "E" | "P" | "T" | "V") {
            missing.push(format!(
                "{id} {owner}: invalid or duplicate rule, mode or authority"
            ));
            continue;
        }
        if let Some(reason) = status
            .strip_prefix("residual:")
            .filter(|reason| !reason.is_empty())
        {
            assert!(
                reason
                    .chars()
                    .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_'),
                "{reason}"
            );
            residuals += 1;
            continue;
        }
        if let Some(decision) = status.strip_prefix("decision:") {
            if !crate::gpu::native_frame::stagedecode::translation_checks::owns_catalogue_rule(id, mode, decision) {
                missing.push(format!("{id}: unknown translation decision {decision} in mode {mode}"));
            }
            continue;
        }
        let witness = witnesses.get(id);
        if let Some(scope) = status.strip_prefix("live-only:") {
            let sites = super::wiftrans_stage::reader_live_boundary(scope);
            if sites.is_empty() || sites.iter().any(|site| {
                !witnesses.get(site.id).is_some_and(|w| w.fail && !w.pass)
            }) || witness.is_some_and(|w| w.pass) {
                missing.push(format!("{id} {owner}: live path reached from replay or missing boundary witness"));
            }
            continue;
        }
        if let Some(expected) = status.strip_prefix("static:") {
            if !matches!(expected, "pass" | "fail")
                || !witness.is_some_and(|w| w.static_guards == BTreeSet::from([expected == "pass"]))
            {
                missing.push(format!("{id} {owner}: missing or contradicted static {expected} witness"));
            }
            continue;
        }
        if status == "disposition" {
            let expected = super::wiftrans_stage::reader_dispositions(id);
            let expected = expected.iter().copied().collect::<BTreeSet<_>>();
            if expected.is_empty() || !witness.is_some_and(|w| w.dispositions == expected) {
                let routes = witness.map(|w| &w.dispositions);
                missing.push(format!("{id} {owner}: expected native branches {expected:?}, reached {routes:?}"));
            }
            continue;
        }
        let evaluated = match mode {
            "E" => witness.is_some(),
            "P" => witness.is_some_and(|w| w.proof),
            "T" => witness.is_some_and(|w| w.tainted),
            "V" => witness.is_some_and(|w| w.varies) || packet_fields_are_captured(id),
            _ => false,
        };
        let pair = decisive_pair(id, witness).unwrap_or_else(|| witness.is_some_and(|w| w.pass && w.fail));
        if status != "visitor" || !evaluated || !pair {
            missing.push(format!(
                "{id} {owner}: mode={mode} evaluated={evaluated} matching_pair={pair} branches={:?}",
                witness.map(|w| &w.decisive),
            ));
        }
    }
    assert_eq!(count, 278, "reader and stage catalogue membership changed");
    assert!(
        missing.is_empty(),
        "{} translation witness gaps, {residuals} named residuals:\n{}",
        missing.len(),
        missing.join("\n")
    );
}

fn packet_fields_are_captured(id: &str) -> bool {
    // The parser cannot enter these rules without the header or complete
    // operands. The fixture runs both sides of each sourced partition. A
    // missing parent byte produces the separate ranged stream-tail residual.
    matches!(
        id,
        "reader.noop"
            | "reader.load.layout"
            | "reader.load.index"
            | "reader.load.count"
            | "reader.control"
    )
}

#[test]
fn scripted_pass_and_fail_rows_have_no_native_marker() {
    let mut scope = Scope::default();
    let at = crate::gpu::native_frame::compute::At {
        queue: 0,
        submit: 1,
        seq: 1,
        packet: 0,
    };
    for pass in [false, true] {
        super::wiftrans::record(
            &mut scope,
            at,
            super::wiftrans::Check::ReaderLoadLayout,
            0,
            Outcome::Exact(pass),
            Some(3),
            "scripted",
        );
    }
    assert!(
        scope
            .checks
            .values()
            .flatten()
            .all(|row| !row.has_native_predicate())
    );
}
