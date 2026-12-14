//! Operand partitions for POPS seal evidence. Decisions stay in
//! `pops::decisions`. These classify the operands before it returns.

use crate::{Enc, Inst, translate::Stage};

// RDNA2 ISA §§5.8, 12.5 and 13.1.5. The predicates only inspect SOPP
// OP and SIMM16. Low nibble 7 with upper bits is a different encoding
// from the exact legacy SENDMSG 7.
pub fn message_class(inst: &Inst) -> &'static str {
    if inst.enc != Enc::Sopp || inst.simm16() & 15 != 7 {
        return "ordinary";
    }
    match (inst.op, inst.simm16()) {
        (16, 7) => "sendmsg-seven",
        (16, _) => "sendmsg-seven-with-upper-bits",
        (17, _) => "sendmsghalt-seven",
        _ => "ordinary",
    }
}

pub fn stage_class(stage: Stage) -> &'static str {
    match stage {
        Stage::Vertex | Stage::TessEval => "vertex",
        Stage::Fragment => "fragment",
        Stage::Compute | Stage::MeshGs(_) => "compute",
    }
}

pub fn exit_class(stage: Stage, poll: bool) -> &'static str {
    match (stage, poll) {
        (Stage::Vertex | Stage::TessEval, false) => "vertex-ordinary",
        (Stage::Vertex | Stage::TessEval, true) => "vertex-poll",
        (Stage::Fragment, false) => "fragment-ordinary",
        (Stage::Fragment, true) => "fragment-poll",
        (Stage::Compute | Stage::MeshGs(_), false) => "compute-ordinary",
        (Stage::Compute | Stage::MeshGs(_), true) => "compute-poll",
    }
}

pub fn release_class(inst: &Inst) -> &'static str {
    match (inst.op, inst.simm16()) {
        (30, 0) => "combined-zero",
        (30, _) => "combined-nonzero",
        _ => "legacy-seven",
    }
}

// EXP.VM and S_TRAP with the decoded TRAP_PRESENT bit do not depend on
// the other instruction bits for this branch. Phases 0 and 1 precede
// release. Phase 2 follows it.
pub fn termination_class(phase: u8, terminates: bool) -> &'static str {
    match (phase < 2, terminates) {
        (true, false) => "ordinary-before-release",
        (true, true) => "terminating-before-release",
        (false, false) => "ordinary-after-release",
        (false, true) => "terminating-after-release",
    }
}
