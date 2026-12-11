//! Exact replay log attribution for stage input ranges. The log can contain skipped writes.

use super::super::compute::{At, GuestRange};
use super::super::issue::allwhy::what_if::{On, Policy, Scope, wiftrans::Check};
use super::super::issue::allwhy::{AttributedBytes, ByteWriter, StageWriterView};
use rdna::seal::{Evaluation, EvaluationPolicy, RowKey};

const PROGRAM: RowKey<'static> = RowKey {
    family: "wiftrans",
    owner: "crates/runtime/src/gpu/native_frame/stagedecode.rs::observe_unprepared",
    check: "stage.program.bytes",
    part: "0",
    prerequisite: "registered extent or closed prefix",
};
const RESOURCES: RowKey<'static> = RowKey {
    owner: "crates/runtime/src/gpu/native_frame/stagedecode.rs::stage_pre",
    check: "stage.resources",
    prerequisite: "known plan and user data",
    ..PROGRAM
};
const PAYLOAD: RowKey<'static> = RowKey {
    owner: "crates/runtime/src/gpu/native_frame/stagedecode.rs::stage_post",
    check: "stage.payload",
    prerequisite: "known SGPR plan and user data",
    ..PROGRAM
};

const WRITER_UNRECORDED: &str = "writer_unrecorded";

fn check_coverage<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    view: &StageWriterView,
    ranges: &[GuestRange],
) -> Result<Vec<AttributedBytes>, &'static str> {
    let mut attributed = Vec::new();
    for range in ranges {
        let Some(end) = range.base.checked_add(range.len) else {
            return rdna::decide!(
                P,
                evaluation,
                "translation.stage.writer.range_overflow",
                Err(WRITER_UNRECORDED)
            );
        };
        attributed.extend(view.attribution(range.base..end));
    }
    if attributed
        .iter()
        .any(|span| span.writer == ByteWriter::Unrecorded)
    {
        return rdna::decide!(
            P,
            evaluation,
            "translation.stage.writer.unrecorded",
            Err(WRITER_UNRECORDED)
        );
    }
    rdna::decide!(
        P,
        evaluation,
        "translation.stage.writer.recorded",
        Ok(attributed)
    )
}

fn stage_report<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    view: &StageWriterView,
    ranges: &[GuestRange],
) -> String {
    let result = check_coverage(evaluation, view, ranges);
    let detail = match &result {
        Ok(spans) => format!(
            "stage_input_writer_output_unproved frame={} attribution={spans:?}",
            view.frame()
        ),
        Err(reason) => format!("{reason} frame={}", view.frame()),
    };
    // The branch chose the report's attribution or refusal. No stage data came from this log.
    rdna::consume_decision!(P, evaluation, "translation.stage.writer.consume", detail)
}

pub(super) fn report(
    scope: &mut Scope,
    at: At,
    check: Check,
    ranges: &[GuestRange],
) -> Option<String> {
    let view = scope.stage_writers.clone()?;
    let row = match check {
        Check::ProgramBytes => PROGRAM,
        Check::Resources => RESOURCES,
        Check::StagePayload => PAYLOAD,
        _ => return Some(stage_report(&mut Evaluation::off(), &view, ranges)),
    };
    let Some(run) = scope.shader_checks.seal_run() else {
        return Some(stage_report(&mut Evaluation::off(), &view, ranges));
    };
    Some(observe(On::seal_batch(scope), run, at, row, &view, ranges))
}

fn observe(
    batch: &mut rdna::seal::WitnessBatch,
    run: rdna::seal::Run,
    at: At,
    row: RowKey<'static>,
    view: &StageWriterView,
    ranges: &[GuestRange],
) -> String {
    use rdna::seal::{Input, Occurrence, Provenance};
    let mut evaluation = Evaluation::<On>::begin(batch, || Input {
        row,
        run,
        scenario: "stage_writer_attribution",
        class: "command_log_prefix",
        occurrence: Occurrence {
            command: at.cmd(),
            version: at.submit,
            generation: at.packet,
        },
        provenance: Provenance::Exact {
            facts: "requested stage input bytes and replay writer log prefix",
        },
        device_offer: 0,
        specialization: "stage_input_range",
    });
    stage_report(&mut evaluation, view, ranges)
}

#[cfg(test)]
pub(crate) fn stage_writer_attribution_fixtures() -> rdna::seal::WitnessBatch {
    use super::super::issue::allwhy::Frame;
    use rdna::seal::{Outcome, Run, WitnessBatch};
    let frame = Frame::new(3);
    let mut log = vec![(8, 16, 90, false), (12, 16, 7, true)];
    frame.update_writes(&log);
    let held = frame.stage_writer_view();
    log.push((16, 20, 3, true));
    frame.update_writes(&log);
    let at = At {
        queue: 0,
        submit: 2,
        seq: 100,
        packet: 0,
    };
    let mut batch = WitnessBatch::default();
    for row in [PROGRAM, RESOURCES, PAYLOAD] {
        for (range, outcome, reason) in [
            (
                GuestRange { base: 8, len: 8 },
                Outcome::Pass,
                "stage_input_writer_output_unproved",
            ),
            (
                GuestRange { base: 8, len: 12 },
                Outcome::Fail,
                WRITER_UNRECORDED,
            ),
            (
                GuestRange {
                    base: u64::MAX - 1,
                    len: 4,
                },
                Outcome::Fail,
                WRITER_UNRECORDED,
            ),
        ] {
            let report = observe(&mut batch, Run::Fixture, at, row, &held, &[range]);
            assert!(report.starts_with(reason), "{report}");
            assert_eq!(batch.events().last().unwrap().0.outcome(), outcome);
        }
    }
    batch
}
