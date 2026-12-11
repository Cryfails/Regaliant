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
    if matches!(run, rdna::seal::Run::Replay { .. }) {
        report_writer_candidates(scope, &view, at, row, ranges);
    }
    Some(observe(On::seal_batch(scope), run, at, row, &view, ranges))
}

fn report_writer_candidates(
    scope: &mut Scope, view: &StageWriterView, at: At, row: RowKey<'static>, ranges: &[GuestRange],
) {
    use super::super::issue::allwhy::writer_log::{Attribution, ReadVersion, Resource};
    for range in ranges {
        let Some(end) = range.base.checked_add(range.len) else { continue };
        let result = view.visit_attribution(range.base..end, ReadVersion::Ordered(Resource::Buffer), |piece| {
            if let Attribution::Candidates { base, later } = piece.result {
                scope.replay_finding(at, Some(row), "ordered_replay_writer", "writer_ambiguous",
                    format_args!("frame={} bytes={:#x}..{:#x} base={base:?} later={later:?}",
                        view.frame(), piece.bytes.start, piece.bytes.end));
            }
        });
        if let Err(reason) = result {
            scope.replay_finding(at, Some(row), "ordered_replay_writer", reason.reason(),
                format_args!("frame={} bytes={:#x}..{end:#x}", view.frame(), range.base));
        }
    }
}

#[cfg(test)]
#[test]
fn fixm2c_report_names_the_actual_ambiguous_writer_interval() {
    use super::super::issue::{allwhy::{CollectWithWhatIf, ReplayDiagnostics, writer_log::{
        ExecutedWrite, Extent, Predication, Resource, Strength, WriterOwner,
    }}, seam::Unrun};
    let mut totals = Default::default();
    let mut frame = CollectWithWhatIf::start(&totals, 2);
    let write = |frame: &mut _, bytes, seq, strength| {
        let frame = CollectWithWhatIf::collecting(frame);
        let at = At { queue: 1, submit: 3, seq, packet: 0x1000 };
        let reservation = frame.reserve_writer(&Unrun::default(), Extent::Exact(bytes), ExecutedWrite {
            owner: Some(WriterOwner { at, opcode: 0 }), strength, resource: Resource::Buffer,
            predication: Predication::Unconditional, origin: None,
        }, false);
        assert!(reservation.is_some());
        frame.finish_writer(reservation, true);
    };
    write(&mut frame, 8..24, 1, Strength::Definite);
    write(&mut frame, 12..16, 2, Strength::May);
    let view = CollectWithWhatIf::collecting(&mut frame).writer_read_view(&Unrun::default(), None);
    let scope = CollectWithWhatIf::what_if(&mut frame);
    let at = At { queue: 1, submit: 3, seq: 3, packet: 0x1010 };
    report_writer_candidates(scope, &view, at, PROGRAM, &[GuestRange { base: 8, len: 16 }]);
    let output = CollectWithWhatIf::finish(frame, &mut totals).unwrap();
    let gaps: Vec<_> = output.lines().filter(|line| line.starts_with("seal_runtime_gap=writer_ambiguous")).collect();
    assert_eq!(gaps.len(), 1);
    assert!(gaps[0].contains("stage.program.bytes"));
    assert!(gaps[0].contains("bytes=0xc..0x10") && gaps[0].contains("seq=3"));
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
