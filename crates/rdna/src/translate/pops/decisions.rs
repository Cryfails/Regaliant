//! Deciding operations used by the native POPS validator.

use super::{
    Access, COLLISION_STATE, EXITING_OUTSIDE_PIXEL, INPUT_UNAVAILABLE, Region, WAIT_SEQUENCE,
    allows_early_termination, bad_message, is_done, is_packer, reads_exit, successors,
};
use crate::seal::{Evaluation, EvaluationPolicy};
use crate::translate::{R, Spec, Stage};
use crate::{Enc, Inst};

#[inline]
pub(super) fn interlock_order<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    phase: u8,
    expected: u8,
) -> R<()> {
    if phase == expected {
        crate::decide!(P, evaluation, "pops.interlock_order.pass", Ok(()))
    } else {
        crate::decide!(
            P,
            evaluation,
            "pops.interlock_order.fail",
            Err(WAIT_SEQUENCE.into())
        )
    }
}

#[inline]
pub(super) fn interlock_complete<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    phase: u8,
) -> R<()> {
    if phase == 2 {
        crate::decide!(P, evaluation, "pops.interlock_complete.pass", Ok(()))
    } else {
        crate::decide!(
            P,
            evaluation,
            "pops.interlock_complete.fail",
            Err(WAIT_SEQUENCE.into())
        )
    }
}

#[inline]
pub(super) fn message<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    instruction: &Inst,
) -> R<()> {
    if !bad_message(instruction) {
        crate::decide!(P, evaluation, "pops.message.pass", Ok(()))
    } else {
        crate::decide!(
            P,
            evaluation,
            "pops.message.fail",
            Err("message_ordered_ps_done".into())
        )
    }
}

#[inline]
pub(super) fn exit_operand<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    poll: bool,
    stage: Stage,
) -> R<()> {
    if !poll || stage == Stage::Fragment {
        crate::decide!(P, evaluation, "pops.exit_operand.pass", Ok(()))
    } else {
        crate::decide!(
            P,
            evaluation,
            "pops.exit_operand.fail",
            Err(EXITING_OUTSIDE_PIXEL.into())
        )
    }
}

#[inline]
pub(super) fn protocol_stage<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    stage: Stage,
) -> R<()> {
    if stage == Stage::Fragment {
        crate::decide!(P, evaluation, "pops.protocol_stage.pass", Ok(()))
    } else {
        crate::decide!(
            P,
            evaluation,
            "pops.protocol_stage.fail",
            Err(COLLISION_STATE.into())
        )
    }
}

#[inline]
pub(super) fn protocol<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    code: &[Inst],
    packer: bool,
    poll: bool,
    is_guard: impl FnMut(&Inst) -> bool,
) -> R<()> {
    if (packer && poll) || code.iter().any(is_guard) {
        crate::decide!(P, evaluation, "pops.protocol.pass", Ok(()))
    } else {
        crate::decide!(
            P,
            evaluation,
            "pops.protocol.fail",
            Err(COLLISION_STATE.into())
        )
    }
}

#[inline]
pub(super) fn wave_slot_present<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    wave: Option<u32>,
) -> R<()> {
    if wave.is_some() {
        crate::decide!(P, evaluation, "pops.wave_slot_present.pass", Ok(()))
    } else {
        crate::decide!(
            P,
            evaluation,
            "pops.wave_slot_present.fail",
            Err(INPUT_UNAVAILABLE.into())
        )
    }
}

#[inline]
pub(super) fn interlock_offer<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    spec: &Spec,
) -> R<()> {
    if spec.pops_interlock {
        crate::decide!(P, evaluation, "pops.interlock_offer.pass", Ok(()))
    } else {
        crate::decide!(
            P,
            evaluation,
            "pops.interlock_offer.fail",
            Err(WAIT_SEQUENCE.into())
        )
    }
}

#[inline]
pub(super) fn release_shape<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    code: &[Inst],
    release: usize,
    body: usize,
    releases: &mut impl Iterator,
) -> R<()> {
    if release >= body && releases.next().is_none() && code[release].enc == Enc::Sopp {
        crate::decide!(P, evaluation, "pops.release_shape.pass", Ok(()))
    } else {
        crate::decide!(
            P,
            evaluation,
            "pops.release_shape.fail",
            Err(WAIT_SEQUENCE.into())
        )
    }
}

#[inline]
pub(super) fn release_immediate<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    instruction: &Inst,
) -> R<()> {
    if instruction.op != 30 || instruction.simm16() == 0 {
        crate::decide!(P, evaluation, "pops.release_immediate.pass", Ok(()))
    } else {
        crate::decide!(
            P,
            evaluation,
            "pops.release_immediate.fail",
            Err(WAIT_SEQUENCE.into())
        )
    }
}

#[inline]
pub(super) fn stray_instruction<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    instruction: &Inst,
) -> R<()> {
    if !reads_exit(instruction) && !is_packer(instruction) {
        crate::decide!(P, evaluation, "pops.stray_instruction.pass", Ok(()))
    } else {
        crate::decide!(
            P,
            evaluation,
            "pops.stray_instruction.fail",
            Err(COLLISION_STATE.into())
        )
    }
}

#[inline]
pub(super) fn initialized_wave<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    live: u128,
    wave: u128,
    clobbered: bool,
) -> R<()> {
    if live & wave != 0 && !clobbered {
        crate::decide!(P, evaluation, "pops.initialized_wave.pass", Ok(()))
    } else {
        crate::decide!(
            P,
            evaluation,
            "pops.initialized_wave.fail",
            Err(WAIT_SEQUENCE.into())
        )
    }
}

#[inline]
pub(super) fn valid_use<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    instruction: &Inst,
    at: usize,
    region: Option<Region>,
) -> R<()> {
    if !(is_packer(instruction) || reads_exit(instruction) || is_done(instruction))
        || region.is_some_and(|region| at == region.release)
    {
        crate::decide!(P, evaluation, "pops.valid_use.pass", Ok(()))
    } else {
        Err(COLLISION_STATE.into())
    }
}

#[inline]
pub(super) fn direct_flow<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    spec: &Spec,
) -> R<()> {
    if !spec.force_dispatcher && spec.probe.is_none() && spec.dump.is_none() {
        crate::decide!(P, evaluation, "pops.direct_flow.pass", Ok(()))
    } else {
        crate::decide!(
            P,
            evaluation,
            "pops.direct_flow.fail",
            Err(WAIT_SEQUENCE.into())
        )
    }
}

#[inline]
pub(super) fn forward_edge<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    instruction: &Inst,
    region: Region,
    at: usize,
    next: usize,
) -> R<()> {
    if next > at
        && (next != region.body || at == region.start)
        && (!(region.start..region.body).contains(&next) || instruction.branch_target().is_none())
    {
        crate::decide!(P, evaluation, "pops.forward_edge.pass", Ok(()))
    } else {
        crate::decide!(
            P,
            evaluation,
            "pops.forward_edge.fail",
            Err(WAIT_SEQUENCE.into())
        )
    }
}

#[inline]
pub(super) fn start_phase<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    phase: u8,
) -> R<()> {
    if phase == 0 {
        crate::decide!(P, evaluation, "pops.start_phase.pass", Ok(()))
    } else {
        Err(WAIT_SEQUENCE.into())
    }
}

#[inline]
pub(super) fn is_terminating(instruction: &Inst, spec: &Spec) -> bool {
    instruction.enc == Enc::Exp && instruction.exp_vm()
        || instruction.name() == Some("s_trap")
            && spec.cs_rsrc2 & crate::translate::RSRC2_TRAP_PRESENT != 0
}

#[inline]
pub(super) fn early_termination<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    instruction: &Inst,
    phase: u8,
    spec: &Spec,
) -> R<()> {
    if allows_early_termination(phase, || is_terminating(instruction, spec)) {
        crate::decide!(P, evaluation, "pops.early_termination.pass", Ok(()))
    } else {
        crate::decide!(
            P,
            evaluation,
            "pops.early_termination.fail",
            Err(WAIT_SEQUENCE.into())
        )
    }
}

#[inline]
pub(super) fn release_phase<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    instruction: &Inst,
    phase: u8,
    outstanding: u8,
) -> R<()> {
    if phase == 1 && (instruction.op == 30 || outstanding == 0) {
        crate::decide!(P, evaluation, "pops.release_phase.pass", Ok(()))
    } else {
        crate::decide!(
            P,
            evaluation,
            "pops.release_phase.fail",
            Err(WAIT_SEQUENCE.into())
        )
    }
}

#[inline]
pub(super) fn no_cross_lane<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    instruction: &Inst,
) -> R<()> {
    if !crate::cross_lane(instruction) {
        crate::decide!(P, evaluation, "pops.no_cross_lane.pass", Ok(()))
    } else {
        crate::decide!(
            P,
            evaluation,
            "pops.no_cross_lane.fail",
            Err(WAIT_SEQUENCE.into())
        )
    }
}

#[inline]
pub(super) fn end_phase<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    phase: u8,
) -> R<()> {
    if phase == 2 {
        crate::decide!(P, evaluation, "pops.end_phase.pass", Ok(()))
    } else {
        crate::decide!(
            P,
            evaluation,
            "pops.end_phase.fail",
            Err(WAIT_SEQUENCE.into())
        )
    }
}

#[inline]
pub(super) fn next_edge<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    instruction: &Inst,
    edges: [Option<usize>; 2],
) -> R<()> {
    if edges[0].is_some()
        && (instruction.branch_target().is_none() || instruction.op == 2 || edges[1].is_some())
    {
        crate::decide!(P, evaluation, "pops.next_edge.pass", Ok(()))
    } else {
        crate::decide!(
            P,
            evaluation,
            "pops.next_edge.fail",
            Err(WAIT_SEQUENCE.into())
        )
    }
}

#[inline]
pub(super) fn join_phase<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    previous: u8,
    phase: u8,
) -> R<()> {
    if previous == phase {
        crate::decide!(P, evaluation, "pops.join_phase.pass", Ok(()))
    } else {
        crate::decide!(
            P,
            evaluation,
            "pops.join_phase.fail",
            Err(WAIT_SEQUENCE.into())
        )
    }
}

#[inline]
pub(super) fn completed<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    completed: bool,
) -> R<()> {
    if completed {
        crate::decide!(P, evaluation, "pops.completed.pass", Ok(()))
    } else {
        Err(WAIT_SEQUENCE.into())
    }
}

#[inline]
pub(super) fn protocol_start<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    code: &[Inst],
    is_guard: impl FnMut(&Inst) -> bool,
) -> R<usize> {
    match code.iter().position(is_guard) {
        Some(value) => crate::decide!(P, evaluation, "pops.protocol_start.pass", Ok(value)),
        None => crate::decide!(
            P,
            evaluation,
            "pops.protocol_start.fail",
            Err(WAIT_SEQUENCE.into())
        ),
    }
}

#[inline]
pub(super) fn release_present<P: EvaluationPolicy, T>(
    evaluation: &mut Evaluation<'_, P>,
    releases: &mut impl Iterator<Item = (usize, T)>,
) -> R<usize> {
    match releases.next().map(|(at, _)| at) {
        Some(value) => crate::decide!(P, evaluation, "pops.release_present.pass", Ok(value)),
        None => crate::decide!(
            P,
            evaluation,
            "pops.release_present.fail",
            Err(WAIT_SEQUENCE.into())
        ),
    }
}

#[inline]
pub(super) fn boundary_edges<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    code: &[Inst],
    at: usize,
) -> R<[Option<usize>; 2]> {
    match successors(code, at) {
        Some(value) => crate::decide!(P, evaluation, "pops.boundary_edges.pass", Ok(value)),
        None => crate::decide!(
            P,
            evaluation,
            "pops.boundary_edges.fail",
            Err(WAIT_SEQUENCE.into())
        ),
    }
}

#[inline]
pub(super) fn wait_shape<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    matched: Option<(usize, u128)>,
    bad_state: bool,
) -> R<(usize, u128)> {
    match matched {
        Some(value) => crate::decide!(P, evaluation, "pops.wait_shape.pass", Ok(value)),
        None if bad_state => crate::decide!(
            P,
            evaluation,
            "pops.wait_shape.collision",
            Err(COLLISION_STATE.into())
        ),
        None => crate::decide!(
            P,
            evaluation,
            "pops.wait_shape.fail",
            Err(WAIT_SEQUENCE.into())
        ),
    }
}

#[inline]
pub(super) fn safe_read<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    live: u128,
    raw: u128,
    access: &Access,
) -> R<()> {
    if live & access.reads == 0 {
        crate::decide!(P, evaluation, "pops.safe_read.pass", Ok(()))
    } else if live & raw & access.reads != 0 {
        crate::decide!(
            P,
            evaluation,
            "pops.safe_read.collision",
            Err(COLLISION_STATE.into())
        )
    } else {
        crate::decide!(
            P,
            evaluation,
            "pops.safe_read.fail",
            Err(WAIT_SEQUENCE.into())
        )
    }
}

#[inline]
pub(super) fn read_successor<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    code: &[Inst],
    at: usize,
    live: u128,
    in_region: bool,
) -> R<[Option<usize>; 2]> {
    match successors(code, at) {
        Some(edges) => crate::decide!(P, evaluation, "pops.read_successor.pass", Ok(edges)),
        None if live == 0 && !in_region => {
            crate::decide!(P, evaluation, "pops.read_successor.terminal", Ok([None; 2]))
        }
        // In an admitted ordered region prove_boundaries has already read the
        // same successors for every instruction outside the removed poll.
        // An unknown edge is refused there before check_reads can reach here.
        None if in_region => Err(WAIT_SEQUENCE.into()),
        None => crate::decide!(
            P,
            evaluation,
            "pops.read_successor.collision",
            Err(COLLISION_STATE.into())
        ),
    }
}
