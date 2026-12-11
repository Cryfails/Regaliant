//! Catalogue acceptance checks for the packet reader and graphics stage decode.

use super::{Outcome, Rule, Scope};
use std::{cell::RefCell, collections::BTreeMap};

const CATALOGUE: &str = include_str!("../catalogue/wiftrans.tsv");

#[derive(Default)]
struct Witnesses {
    pass: bool,
    fail: bool,
    proof: bool,
    tainted: bool,
    varies: bool,
}

thread_local! {
    static AUDIT: RefCell<Option<BTreeMap<&'static str, Witnesses>>> = const { RefCell::new(None) };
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
                | Outcome::Interval { .. }
                | Outcome::VertexOutputDomain { .. } => witnesses.varies = true,
                _ => {}
            }
            if !row.has_native_predicate() {
                continue;
            }
            match row.outcome {
                Outcome::Exact(true) | Outcome::Selector { taken: true, .. } => {
                    witnesses.pass = true
                }
                Outcome::Exact(false) | Outcome::Selector { taken: false, .. } => {
                    witnesses.fail = true
                }
                _ => {}
            }
        }
    });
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
    crate::gpu::native_frame::stagedecode::translation_checks::translation_refusal_audit_visits_deciding_branches();
    AUDIT.with_borrow_mut(|audit| *audit = Some(BTreeMap::new()));
    super::wiftrans::tests::audit_reader_fixtures();
    crate::gpu::native_frame::stagedecode::audit_stage_fixtures();
    let witnesses = AUDIT.with_borrow_mut(|audit| audit.take().unwrap());
    let mut missing = Vec::new();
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
            assert!(crate::gpu::native_frame::stagedecode::translation_checks::owns_catalogue_rule(id, mode, decision),
                "unknown translation decision {id} {decision}");
            continue;
        }
        let witness = witnesses.get(id);
        let evaluated = match mode {
            "E" => witness.is_some(),
            "P" => witness.is_some_and(|w| w.proof),
            "T" => witness.is_some_and(|w| w.tainted),
            "V" => witness.is_some_and(|w| w.varies) || packet_fields_are_captured(id),
            _ => false,
        };
        if status != "visitor" || !evaluated || !witness.is_some_and(|w| w.pass && w.fail) {
            missing.push(format!(
                "{id} {owner}: mode={mode} evaluated={evaluated} pass={} fail={}",
                witness.is_some_and(|w| w.pass),
                witness.is_some_and(|w| w.fail)
            ));
        }
    }
    assert_eq!(count, 278, "reader and stage catalogue membership changed");
    assert!(
        missing.is_empty(),
        "{residuals} named residuals. Missing native witnesses or evaluation modes:\n{}",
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
