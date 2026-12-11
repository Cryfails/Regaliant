//! Executed-writer evidence (T) for the stage resource decisions. The stage's
//! descriptor bytes are asked of the replay's ordered writer log at the draw's
//! read position. A known writer supplies the exact operands. A candidate set or
//! an unrecorded writer is the named refusal, and no witness is made for it.
//! Bytes that no command wrote in the frame are the game's own memory and are
//! witnessed by the exact (E) evaluations instead.
use super::super::super::WriterView;
use super::super::game_memory::Tally;
use super::indirect::read_operands;
use super::{DrawRule, Visit};
use rdna::seal::{Evaluation, On, RowKey};

pub(in crate::gpu::native_frame) const ORDERED_SCENARIO: &str = "ordered_stage_descriptor";

pub(in crate::gpu::native_frame) fn stage_class(stage: &str) -> Option<&'static str> {
    match stage {
        "vertex" => Some("vertex_resource"),
        "pixel" => Some("pixel_resource"),
        _ => None,
    }
}

/// The consumer's own call: the held stage view of the scope, the stage's reads.
pub(in crate::gpu::native_frame) fn ordered_resource<'a>(
    visit: &'a mut Visit<'_>, row: RowKey<'static>, rule: DrawRule, stage: &str, reads: &[(u64, u64)],
) -> Option<Evaluation<'a, On>> {
    let view = visit.scope.stage_writers.clone()?;
    ordered_resource_from(visit, &view, row, rule, stage, reads)
}

pub(in crate::gpu::native_frame) fn ordered_resource_from<'a>(
    visit: &'a mut Visit<'_>, view: &WriterView, row: RowKey<'static>, rule: DrawRule, stage: &str, reads: &[(u64, u64)],
) -> Option<Evaluation<'a, On>> {
    let class = stage_class(stage)?;
    let run = visit.scope.sealed_run?;
    let spans = reads.iter().filter(|&&(_, len)| len != 0)
        .map(|&(base, len)| base..base.saturating_add(len)).collect::<Vec<_>>();
    if spans.is_empty() {
        return None;
    }
    let provenance = match read_operands(view, run, spans.iter().cloned()) {
        Ok(provenance) => provenance,
        Err(stop) => {
            // Nothing wrote these bytes in the frame: they are the game's memory, one counted line of the command.
            visit.scope.game_memory.add(Some(visit.at), &stop.game);
            if stop.name != "writer_unrecorded" {
                stop.report(visit, rule, spans[0].start);
            }
            return None;
        }
    };
    visit.resource_evaluation(row, ORDERED_SCENARIO, class, provenance, 0, 0, row.check)
}

/// The stage's reads asked of the ordered log once, for every decision the stage makes over them (a table's slots). A candidate
/// set or an unrecorded writer is the named refusal and no evaluation is made.
pub(in crate::gpu::native_frame) fn ordered_provenance(
    visit: &mut Visit<'_>, rule: DrawRule, reads: &[(u64, u64)],
) -> Option<rdna::seal::Provenance> {
    let view = visit.scope.stage_writers.clone()?;
    ordered_provenance_from(visit, &view, rule, reads)
}

pub(in crate::gpu::native_frame) fn ordered_provenance_from(
    visit: &mut Visit<'_>, view: &WriterView, rule: DrawRule, reads: &[(u64, u64)],
) -> Option<rdna::seal::Provenance> {
    let run = visit.scope.sealed_run?;
    let spans = reads.iter().filter(|&&(_, len)| len != 0)
        .map(|&(base, len)| base..base.saturating_add(len)).collect::<Vec<_>>();
    if spans.is_empty() {
        return None;
    }
    match read_operands(view, run, spans.iter().cloned()) {
        Ok(provenance) => Some(provenance),
        Err(stop) => {
            visit.scope.game_memory.add(Some(visit.at), &stop.game);
            if stop.name != "writer_unrecorded" {
                stop.report(visit, rule, spans[0].start);
            }
            None
        }
    }
}

/// The reads' operands at the held prefix, for a consumer that decides after the fence: the exact writers, or the refusal name. A
/// range no executed command wrote is the game's own memory (`writer_unrecorded`): the exact evaluations witness it, not this.
/// The unrecorded bytes the reads found are added to `game`, for the caller's command counter.
pub(in crate::gpu::native_frame) fn ordered_operands(
    view: &WriterView, run: rdna::seal::Run, reads: &[(u64, u64)], game: &mut Tally,
) -> Result<rdna::seal::Provenance, &'static str> {
    let spans = reads.iter().filter(|&&(_, len)| len != 0)
        .map(|&(base, len)| base..base.saturating_add(len)).collect::<Vec<_>>();
    if spans.is_empty() {
        return Err("writer_unrecorded");
    }
    read_operands(view, run, spans).map_err(|stop| {
        game.absorb(stop.game);
        stop.name
    })
}

/// One decision of the stage made under the provenance `ordered_provenance` returned.
pub(in crate::gpu::native_frame) fn ordered_decision<'a>(
    visit: &'a mut Visit<'_>, row: RowKey<'static>, stage: &str, provenance: rdna::seal::Provenance,
) -> Option<Evaluation<'a, On>> {
    visit.resource_evaluation(row, ORDERED_SCENARIO, stage_class(stage)?, provenance, 0, 0, row.check)
}

/// The T instance the unit audit requires, built from the fixture's own writer.
#[cfg(test)]
pub(in crate::gpu::native_frame) fn expected_input(
    view: &WriterView, at: super::At, row: RowKey<'static>, stage: &str, reads: &[(u64, u64)],
) -> rdna::seal::Input {
    use super::super::super::writer_log::{Attribution, ReadVersion, Resource};
    use rdna::seal::{Occurrence, Provenance, Run, WriterInput};
    let prefix = view.prefix().expect("fixture prefix");
    let mut operands = Vec::new();
    for &(base, len) in reads {
        view.visit_attribution(base..base + len, ReadVersion::Ordered(Resource::Buffer), |piece| {
            let Attribution::Known(owner, version) = piece.result else { panic!("fixture bytes have one definite writer") };
            assert_eq!(owner.at.cmd(), 1);
            operands.push(WriterInput {
                writer: Occurrence { command: owner.at.cmd(), generation: version.frame, version: version.position },
                bytes: piece.bytes, fence_epoch: piece.base.and_then(|base| base.fence_epoch).unwrap() as u64, run: Run::Fixture,
            });
        }).unwrap();
    }
    rdna::seal::Input {
        row, scenario: ORDERED_SCENARIO, class: stage_class(stage).unwrap(),
        occurrence: Occurrence { command: at.cmd(), version: at.seq, generation: 0 },
        run: Run::Fixture,
        provenance: Provenance::OrderedWriters { frame: prefix.frame(), read_position: prefix.read_position(), operands: operands.into() },
        device_offer: 0, specialization: row.check,
    }
}
