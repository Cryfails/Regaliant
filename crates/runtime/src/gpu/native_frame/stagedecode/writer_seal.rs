//! Publish stage read attribution after the recorder's existing fence.

use super::super::compute::{At, GuestRange};
use super::super::issue::allwhy::{WriterView, writer_log::ReadWriters};
use super::super::issue::allwhy::what_if::{On, Policy, Scope, wiftrans::Check};
use rdna::seal::{Evaluation, EvaluationPolicy, Input, Occurrence, Provenance, RowKey, Run};

const PROGRAM: RowKey<'static> = RowKey {
    family: "wiftrans",
    owner: "crates/runtime/src/gpu/native_frame/stagedecode/stage_prepare.rs::pair",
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

pub(crate) struct Pending {
    at: At,
    stage: u8,
    check: Check,
    row: RowKey<'static>,
    view: WriterView,
    ranges: Vec<GuestRange>,
}

fn check_coverage<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    evidence: ReadWriters,
) -> Result<Vec<rdna::seal::WriterInput>, &'static str> {
    match evidence.refusal {
        Some("writer_ambiguous") => rdna::decide!(
            P, evaluation, "translation.stage.writer.ambiguous", Err("writer_ambiguous")
        ),
        Some(_) => rdna::decide!(
            P, evaluation, "translation.stage.writer.unrecorded", Err("writer_unrecorded")
        ),
        None => rdna::decide!(
            P, evaluation, "translation.stage.writer.recorded", Ok(evidence.known)
        ),
    }
}

fn stage_report<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    evidence: ReadWriters,
    frame: usize,
) -> String {
    let report = match check_coverage(evaluation, evidence) {
        Ok(writers) => format!("stage_input_writer_known frame={frame} attribution={writers:?}"),
        Err(reason) => format!("{reason} frame={frame}"),
    };
    rdna::consume_decision!(P, evaluation, "translation.stage.writer.consume", report)
}

pub(super) fn capture(scope: &mut Scope, at: At, stage: u8, check: Check, ranges: &[GuestRange]) {
    if ranges.is_empty() { return; }
    let Some(view) = scope.stage_writers.clone() else { return };
    let row = match check {
        Check::ProgramBytes => PROGRAM,
        Check::Resources => RESOURCES,
        Check::StagePayload => PAYLOAD,
        _ => return,
    };
    scope.pending_stage_writers.push(Pending { at, stage, check, row, view, ranges: ranges.to_vec() });
}

pub(crate) fn finish(scope: &mut Scope, run: Option<Run>) {
    for pending in std::mem::take(&mut scope.pending_stage_writers) {
        let frame = pending.view.frame();
        if matches!(run, Some(rdna::seal::Run::Replay { .. })) {
            report_writer_candidates(scope, &pending.view, pending.at, pending.row, &pending.ranges);
        }
        let query_run = run.unwrap_or(Run::Fixture);
        let evidence = ReadWriters::query(&pending.view, &pending.ranges, query_run);
        scope.game_memory.add(Some(pending.at), &evidence.game);
        let detail = if let Some(run) = run {
            let class = evidence.refusal.unwrap_or("known");
            let at_read = |writer| pending.view.prefix().map(|read| Provenance::OrderedWriter { writer, read: read.into() });
            let provenance = match (&evidence.tainted, evidence.refusal) {
                (Some(_), None) => evidence.known.first().cloned().and_then(at_read),
                (Some(writer), Some(_)) => at_read(writer.clone()),
                (None, None) => Some(Provenance::Exact { facts: "exact read and completed writer span" }),
                (None, Some(_)) => None,
            };
            if let Some(provenance) = provenance {
                let mut evaluation = Evaluation::<On>::begin(On::seal_batch(scope), || Input {
                    row: pending.row, run, scenario: "stage_writer_attribution", class,
                    occurrence: Occurrence {
                        command: pending.at.cmd(), version: pending.at.submit, generation: pending.at.packet,
                    },
                    provenance, device_offer: 0, specialization: "stage_input_range",
                });
                stage_report(&mut evaluation, evidence, frame)
            } else {
                stage_report(&mut Evaluation::off(), evidence, frame)
            }
        } else {
            stage_report(&mut Evaluation::off(), evidence, frame)
        };
        scope.shader_checks.detail(pending.at, pending.stage, &[format!(
            "{} {detail} requested={:?}", pending.check.metadata().0, pending.ranges,
        ).into()]);
    }
}

fn report_writer_candidates(
    scope: &mut Scope, view: &WriterView, at: At, row: RowKey<'static>, ranges: &[GuestRange],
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

#[cfg(test)]
pub(crate) fn stage_writer_attribution_fixtures() -> (rdna::seal::WitnessBatch, Vec<Input>) {
    use super::super::issue::allwhy::{CollectWithWhatIf as D, ReplayDiagnostics};
    use super::super::issue::allwhy::writer_log::{
        ExecutedWrite, Extent, Predication, Resource, Strength, WriterFence, WriterFences, WriterOwner,
    };
    use super::super::issue::seam::Unrun;
    let at = |seq| At { queue: 0, submit: 2, seq, packet: 0x1000 + seq * 4 };
    let mut collected = D::start(&Default::default(), 3);
    let frame = D::collecting(&mut collected);
    let mut recorder = WriterFences::default();
    recorder.attach(frame);

    let mut unrun = Unrun { cmd: at(1).cmd(), ..Unrun::default() };
    let tainted = GuestRange { base: 0x2000, len: 16 };
    let exact = GuestRange { base: 0x3000, len: 16 };
    unrun.note(tainted);
    frame.import_writer_notes(&unrun, Some(WriterOwner { at: at(1), opcode: 0 }));
    let publish = |seq, range, strength| {
        let write = frame.reserve_writer(&unrun, Extent::exact(range).unwrap(), ExecutedWrite {
            owner: Some(WriterOwner { at: at(seq), opcode: 0 }), strength,
            resource: Resource::Buffer, predication: Predication::Unconditional, origin: None,
        }, false);
        frame.finish_writer(write, true);
    };
    let missing = frame.writer_read_view(&unrun, None);
    publish(2, tainted, Strength::Definite);
    let known = frame.writer_read_view(&unrun, None);
    publish(3, tainted, Strength::May);
    let ambiguous = frame.writer_read_view(&unrun, None);
    publish(4, exact, Strength::Definite);
    let clean = frame.writer_read_view(&unrun, None);

    let reader = at(10);
    let scenarios = [
        (&missing, tainted, "writer_unrecorded", Some(1)),
        (&known, tainted, "known", Some(2)),
        (&ambiguous, tainted, "writer_ambiguous", Some(1)),
        (&clean, exact, "known", None),
    ];
    let mut scope = Scope::default();
    for check in [Check::ProgramBytes, Check::Resources, Check::StagePayload] {
        for (view, range, _, _) in scenarios {
            scope.stage_writers = Some(view.clone());
            capture(&mut scope, reader, 0, check, &[range]);
        }
    }
    assert!(On::seal_batch(&mut scope).events().next().is_none());
    recorder.finish(true);
    let mut expected = Vec::new();
    for row in [PROGRAM, RESOURCES, PAYLOAD] {
        for (view, range, class, owner) in scenarios {
            let result = ReadWriters::query(view, &[range], Run::Fixture);
            let provenance = if let Some(owner) = owner {
                let writer = if class == "known" { result.known.into_iter().next() } else { result.tainted };
                let writer = writer.expect("fixture has a source for the T input");
                assert_eq!(writer.writer.command, at(owner).cmd());
                Provenance::OrderedWriter { writer, read: view.prefix().unwrap().into() }
            } else {
                Provenance::Exact { facts: "exact read and completed writer span" }
            };
            expected.push(Input {
                row, run: Run::Fixture, scenario: "stage_writer_attribution", class,
                occurrence: Occurrence { command: reader.cmd(), version: reader.submit, generation: reader.packet },
                provenance, device_offer: 0, specialization: "stage_input_range",
            });
        }
    }
    finish(&mut scope, Some(Run::Fixture));
    let batch = std::mem::take(On::seal_batch(&mut scope));
    assert_eq!(batch.events().count(), expected.len());
    for input in &expected {
        assert!(batch.events().any(|(_, _, seen)| seen == input), "{input:?}");
    }
    (batch, expected)
}

#[cfg(test)]
#[test]
fn stage_writer_attribution_uses_completed_read_prefix() {
    let _ = stage_writer_attribution_fixtures();
}
