//! Diagnostic fixtures for the packet reader and graphics stage decoder.

use super::{Outcome, Rule, Scope};
use std::{cell::RefCell, collections::BTreeSet};

thread_local! {
    static VISITS: RefCell<Option<BTreeSet<&'static str>>> = const { RefCell::new(None) };
}

pub(crate) fn collect_reader_without_hook(at: crate::gpu::native_frame::compute::At, visit: crate::gpu::native_frame::reader::ReaderPredicateVisit) {
    if VISITS.with_borrow(|visits| visits.is_some()) {
        let mut scope = Scope::default();
        super::wiftrans::record_reader(&mut scope, at, visit);
        collect(&scope);
    }
}

pub(crate) fn collect(scope: &Scope) {
    VISITS.with_borrow_mut(|visits| {
        let Some(visits) = visits else { return };
        for row in scope.checks.values().flatten() {
            if let Rule::WifTrans(check) = row.rule {
                visits.insert(check.metadata().0);
            }
        }
    });
}

#[test]
fn reader_and_stage_diagnostic_fixtures_report_the_native_checks() {
    // Exercise diagnostic reporting without crediting a survey, a legacy
    // label or an unresolved operand in the shared seal audit.
    VISITS.with_borrow_mut(|visits| *visits = Some(BTreeSet::new()));
    super::wiftrans::tests::audit_reader_fixtures();
    crate::gpu::native_frame::reader::wiftrans4b1::audit_reader_fixtures();
    crate::gpu::native_frame::stagedecode::audit_stage_fixtures();
    let visits = VISITS.with_borrow_mut(|visits| visits.take().unwrap());
    for check in ["stream_tail", "reader.load.layout", "stage.program.registration", "stage.spec"] {
        assert!(visits.contains(check), "fixture omitted diagnostic check {check}");
    }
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
