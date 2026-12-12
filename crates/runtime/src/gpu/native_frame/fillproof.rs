//! A proof, once per program, that a dispatch fills a range of memory with one value its user data names.
//!
//! The proof is a dataflow over the decoded program (no program is named by its address, hash or instruction list):
//! a straight-line program, every instruction of which has a rule below, whose only memory effect is one formatted
//! buffer store through a descriptor held in unmodified user SGPRs, at the element index
//! `(workgroup id X << log2(group size)) + thread id X`, storing components that are unmodified user SGPRs. Any
//! instruction without a rule means there is no proof. The sources are the AMD RDNA2 ISA: user data SGPRs come first,
//! then the workgroup id X when COMPUTE_PGM_RSRC2.tgid_x_en is set (initial SGPR state of a compute shader), VGPR0 is
//! the thread id in the group, X dimension (initial wave state); `BUFFER_STORE_FORMAT_{x,xy,xyz,xyzw}` stores the
//! components through the descriptor's format.
//!
//! [`dispatch_fill`] then checks one dispatch against the proved shape: the descriptor's words, the launch, and that
//! the stored components are one 32-bit word. It answers the guest range every byte of which holds that word.

use super::{compute::GuestRange, fixcompc as seal};
use crate::gpu::desc::Vsharp;
use rdna::seal::{Evaluation, EvaluationPolicy};
use rdna::{Enc, Ext, Inst};

/// What the program does, in terms of user data (every index below is a user SGPR number).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FillShape {
    /// The first of the four user SGPRs holding the buffer descriptor.
    pub vsharp: u16,
    /// Components the store writes (1 to 4), and the user SGPR each one is.
    pub comps: u8,
    pub data: [u16; 4],
    /// The element index is `(workgroup id X << shift) + thread id X`; the workgroup id X is SGPR `sys`.
    pub shift: u32,
    pub sys: u16,
}

/// A value the program can be proved to hold.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Sym {
    Unknown,
    Const(u32),
    /// The word user SGPR `n` held at the start.
    User(u16),
    /// A system SGPR after the user data (the workgroup id X when enabled).
    Sys(u16),
    /// The thread id in the group, X dimension.
    Tid,
    /// `(Sys(sys) << shift) + Tid`.
    Lin { shift: u32, sys: u16 },
}

const NO_BRANCH: &str = "fill_proof_branch_or_unlisted_scalar_op";
const UNLISTED: &str = "fill_proof_instruction_without_rule";
const NO_STORE: &str = "fill_proof_no_store";
const ONE_STORE: &str = "fill_proof_more_than_one_store";
const STORE_FORM: &str = "fill_proof_store_form";
const STORE_INDEX: &str = "fill_proof_index_not_linear_thread_id";
const STORE_DATA: &str = "fill_proof_data_not_user_data";
const STORE_DESC: &str = "fill_proof_descriptor_not_user_data";
const MODIFIERS: &str = "fill_proof_instruction_modifiers";

/// The proof for a decoded program run with `user_sgprs` words of user data.
pub fn prove(insts: &[Inst], user_sgprs: u16) -> Result<FillShape, &'static str> {
    prove_with(insts, user_sgprs, &mut ProofTrace::<false>(None))
}

pub(super) fn prove_with<const WHAT_IF: bool>(
    insts: &[Inst], user_sgprs: u16, proof: &mut ProofTrace<'_, WHAT_IF>,
) -> Result<FillShape, &'static str> {
    prove_evaluated(insts, user_sgprs, proof, &mut seal::Trace::off(&mut ()))
}

pub(super) fn prove_evaluated<P: seal::TracePolicy, const WHAT_IF: bool>(
    insts: &[Inst], user_sgprs: u16, proof: &mut ProofTrace<'_, WHAT_IF>,
    seal: &mut seal::Trace<'_, P>,
) -> Result<FillShape, &'static str> {
    let mut sgpr = vec![Sym::Unknown; 128];
    for (n, s) in sgpr.iter_mut().enumerate().take(106) {
        *s = if (n as u16) < user_sgprs { Sym::User(n as u16) } else { Sym::Sys(n as u16) };
    }
    let mut vgpr = vec![Sym::Unknown; 256];
    vgpr[0] = Sym::Tid;
    let value = |code: u16, i: &Inst, sgpr: &[Sym], vgpr: &[Sym]| -> Sym {
        match code {
            0..=105 => sgpr[code as usize],
            128..=192 => Sym::Const((code - 128) as u32),
            193..=208 => Sym::Const((-((code - 192) as i32)) as u32),
            rdna::OP_LITERAL => i.lit.map_or(Sym::Unknown, Sym::Const),
            c if c >= rdna::OP_VGPR0 => vgpr[(c - rdna::OP_VGPR0) as usize],
            _ => Sym::Unknown,
        }
    };
    let mut shape: Option<FillShape> = None;
    let mut ended = false;
    for i in insts {
        if !proof.check(Check::FillProgEnd, i.pc, 0, program_end_with(EndCheck::Next(ended), &mut seal.entry(&seal::PROGRAM_END, || u64::from(i.pc) << 2)), NO_BRANCH) {
            return Err(NO_BRANCH);
        }
        let op = proof.capture(Check::FillProgOpcode, i.pc, 0,
            program_opcode_with(i, &mut seal.entry(&seal::PROGRAM_OPCODE, || u64::from(i.pc))))?;
        match op {
            FillOp::End => ended = true,
            FillOp::Nop => {}
            FillOp::Branch => {
                if !program_end_with(EndCheck::Branch, &mut seal.entry(&seal::PROGRAM_END, || (u64::from(i.pc) << 2) | 1)) {
                    return proof.capture(Check::FillProgEnd, i.pc, 1, Err(NO_BRANCH));
                }
            }
            FillOp::Move => {
                if !proof.check(Check::FillProgModifiers, i.pc, 0, program_modifiers_with(i, &mut seal.entry(&seal::PROGRAM_MODIFIERS, || u64::from(i.pc))), MODIFIERS) {
                    return Err(MODIFIERS);
                }
                let v = value(i.src(0), i, &sgpr, &vgpr);
                vgpr[i.vdst() as usize] = v;
            }
            FillOp::Index => {
                if !proof.check(Check::FillProgModifiers, i.pc, 1, program_modifiers_with(i, &mut seal.entry(&seal::PROGRAM_MODIFIERS, || u64::from(i.pc))), MODIFIERS) {
                    return Err(MODIFIERS);
                }
                let (a, b, c) = (value(i.src(0), i, &sgpr, &vgpr), value(i.src(1), i, &sgpr, &vgpr), value(i.src(2), i, &sgpr, &vgpr));
                vgpr[i.vdst() as usize] = program_linear_with(a, b, c, &mut seal.entry(&seal::PROGRAM_LINEAR, || u64::from(i.pc)));
                proof.selector(Check::FillProgLinear, i.pc, vgpr[i.vdst() as usize] != Sym::Unknown, "fill_linear_index");
            }
            FillOp::Store(n) => {
                if !proof.check(Check::FillProgStores, i.pc, 0, program_stores_with(shape, false, &mut seal.entry(&seal::PROGRAM_STORES, || u64::from(i.pc))).is_ok(), ONE_STORE) {
                    return Err(ONE_STORE);
                }
                let comps = proof.capture(Check::FillProgForm, i.pc, 1, program_form_with(i, n, &mut seal.entry(&seal::PROGRAM_FORM, || u64::from(i.pc))))?;
                let index = program_index_with(vgpr[i.buf_vaddr() as usize], &mut seal.entry(&seal::PROGRAM_INDEX, || u64::from(i.pc)));
                let (sys, shift) = proof.capture(Check::FillProgIndex, i.pc, 0, index)?;
                let mut data = [0u16; 4];
                for (k, d) in data.iter_mut().enumerate().take(comps as usize) {
                    let word = program_data_with(vgpr[(i.vdst() as usize + k).min(255)], &mut seal.entry(&seal::PROGRAM_DATA, || (u64::from(i.pc) << 2) | k as u64));
                    *d = proof.capture(Check::FillProgData, i.pc, k as u8, word)?;
                }
                let vsharp = i.buf_srsrc();
                let desc = program_descriptor_with(&sgpr, vsharp, &mut seal.entry(&seal::PROGRAM_DESCRIPTOR, || u64::from(i.pc)));
                if !proof.check(Check::FillProgDesc, i.pc, 0, desc, STORE_DESC) {
                    return Err(STORE_DESC);
                }
                shape = Some(FillShape { vsharp, comps: comps as u8, data, shift, sys });
            }
        }
    }
    if !proof.check(Check::FillProgEnd, u32::MAX, 2, program_end_with(EndCheck::Finish(ended), &mut seal.entry(&seal::PROGRAM_END, || (u64::from(u32::MAX) << 2) | 2)), NO_BRANCH) {
        return Err(NO_BRANCH);
    }
    proof.capture(Check::FillProgStores, u32::MAX, 1, program_stores_with(shape, true, &mut seal.entry(&seal::PROGRAM_STORES, || u64::from(u32::MAX))).map(|shape| shape.expect("terminal store decision")))
}

/// The words a fill dispatch stores, from one dispatch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Filled {
    /// Every byte of the range holds this word's bytes (`word` repeated).
    pub range: GuestRange,
    pub word: u32,
}

/// The dispatch's refusal names, one each.
pub mod why {
    pub const USER_SHORT: &str = "fill_user_data_short";
    pub const FORMAT: &str = "fill_format_not_32_bit_components";
    pub const SWIZZLE: &str = "fill_descriptor_swizzled_components";
    pub const ADDRESSING: &str = "fill_descriptor_thread_id_or_swizzled_addressing";
    pub const UNCHECKED: &str = "fill_descriptor_indices_not_checked";
    pub const STRIDE: &str = "fill_components_do_not_fill_stride";
    pub const LAUNCH: &str = "fill_launch_not_one_dimensional_whole_groups";
    pub const GROUP_SIZE: &str = "fill_group_size_not_the_index_shift";
    pub const WORKGROUP_ID: &str = "fill_workgroup_id_register_differs";
    pub const COMPONENTS: &str = "fill_stored_components_differ";
    pub const FLOAT_WORD: &str = "fill_float_word_unproven";
    pub const EMPTY: &str = "fill_empty";
}

/// The range one dispatch of a proved program fills. `user`: the dispatch's user data; `rsrc2`: its
/// COMPUTE_PGM_RSRC2; `groups` and `local`: the launch; `whole_groups`: the thread count the launch asked for is a
/// whole number of groups (no partial group) and no start offset was set.
pub fn dispatch_fill(shape: &FillShape, user: &[u32], rsrc2: u32, groups: [u32; 3], local: [u32; 3], whole_groups: bool) -> Result<Filled, &'static str> {
    dispatch_fill_evaluated(shape, user, rsrc2, groups, local, whole_groups, &mut seal::Trace::off(&mut ()))
}

use super::issue::allwhy::what_if::{Outcome, wifcomp::{Check, Domain, FillEquality, NativePredicate, ProofTrace}};

#[cfg(test)]
pub(super) fn dispatch_fill_observed(
    shape: &FillShape, user: &[u32], rsrc2: u32, groups: [u32; 3], local: [u32; 3], whole_groups: bool,
    mut emit: impl FnMut(Check, Outcome, &'static str),
) -> Result<Filled, &'static str> {
    dispatch_fill_native(shape, user, rsrc2, groups, local, whole_groups, |check, outcome, why, _| {
        emit(check, outcome, why);
    })
}

pub(super) fn dispatch_fill_native(
    shape: &FillShape, user: &[u32], rsrc2: u32, groups: [u32; 3], local: [u32; 3], whole_groups: bool,
    emit: impl FnMut(Check, Outcome, &'static str, NativePredicate),
) -> Result<Filled, &'static str> {
    dispatch_fill_with::<_, true>(shape, user, rsrc2, groups, local, whole_groups, emit, &mut seal::Trace::off(&mut ()))
}

pub(super) fn dispatch_fill_evaluated<P: seal::TracePolicy>(
    shape: &FillShape, user: &[u32], rsrc2: u32, groups: [u32; 3], local: [u32; 3], whole_groups: bool,
    seal: &mut seal::Trace<'_, P>,
) -> Result<Filled, &'static str> {
    dispatch_fill_with::<P, false>(shape, user, rsrc2, groups, local, whole_groups, |_, _, _, _| {}, seal)
}

fn dispatch_fill_with<P: seal::TracePolicy, const OBSERVE: bool>(
    shape: &FillShape, user: &[u32], rsrc2: u32, groups: [u32; 3], local: [u32; 3], whole_groups: bool,
    mut emit: impl FnMut(Check, Outcome, &'static str, NativePredicate),
    seal: &mut seal::Trace<'_, P>,
) -> Result<Filled, &'static str> {
    let mut first = Ok(());
    let mut check = |rule, pass: Option<bool>, name| {
        let (pass, native) = NativePredicate::evaluate(|| pass);
        if OBSERVE {
            emit(rule, pass.map_or(Outcome::Unresolved("fill_check_operands_unproved"), Outcome::Exact), name, native);
        }
        if pass == Some(false) && first.is_ok() {
            first = Err(name);
        }
        if OBSERVE { Ok(()) } else { first }
    };

    let at = shape.vsharp as usize;
    let desc_words = user_descriptor_with(user, at, &mut seal.entry(&seal::USER_DESCRIPTOR, || 0));
    check(Check::FillUserDesc, Some(desc_words.is_some()), why::USER_SHORT)?;
    let data_known = user_values_with(shape, user, &mut seal.entry(&seal::USER_VALUES, || 0));
    check(Check::FillUserData, Some(data_known), why::USER_SHORT)?;
    let d = desc_words.map(Vsharp::decode);
    // AMD RDNA2 ISA 8.1.8: typed stores convert according to the descriptor format.
    let format = d.as_ref().and_then(|d| fill_format_with(d.format, &mut seal.entry(&seal::FILL_FORMAT, || 0)));
    check(Check::FillFormat, d.as_ref().map(|_| format.is_some()), why::FORMAT)?;
    check(Check::FillSwizzle, d.as_ref().map(|d| swizzle_with(d, &mut seal.entry(&seal::SWIZZLE, || 0))), why::SWIZZLE)?;
    check(Check::FillAddressing, d.as_ref().map(|d| addressing_with(d, &mut seal.entry(&seal::ADDRESSING, || 0))), why::ADDRESSING)?;
    check(Check::FillOob, d.as_ref().map(|d| oob_with(d, &mut seal.entry(&seal::OOB, || 0))), why::UNCHECKED)?;
    let n = format.as_ref().map(|f| f.components() as u32);
    check(Check::FillStride, d.as_ref().zip(n).map(|(d, n)| fill_stride_with(shape, d.stride, n, &mut seal.entry(&seal::FILL_STRIDE, || 0))), why::STRIDE)?;
    let lx = local[0].max(1);
    let launch = topology_with(groups, local, lx, whole_groups, &mut seal.entry(&seal::TOPOLOGY, || 0));
    check(Check::FillTopology, Some(launch), why::LAUNCH)?;
    check(Check::FillGroupSize, Some(fill_group_size_with(shape, lx, &mut seal.entry(&seal::FILL_GROUP_SIZE, || 0))), why::GROUP_SIZE)?;
    // Mesa gfx103 COMPUTE_PGM_RSRC2: TGID_X_EN bit 7 and USER_SGPR bits 5:1.
    let group_id = fill_group_id_with(shape, rsrc2, &mut seal.entry(&seal::FILL_GROUP_ID, || 0));
    check(Check::FillGroupId, Some(group_id), why::WORKGROUP_ID)?;

    let word = data_known.then(|| user[shape.data[0] as usize]);
    let components = n.filter(|&n| n <= u32::from(shape.comps)).zip(word).map(|(n, word)| {
        components_with(shape, user, n, word, &mut seal.entry(&seal::COMPONENTS, || 0))
    });
    check(Check::FillComponents, components, why::COMPONENTS)?;
    // A float component is proved to preserve its bits for the word +0.0.
    let is_float = format.map(|f| matches!(f.num, rdna::format::Num::Float));
    let float = is_float.zip(word).map(|(is_float, word)| fill_float_word_with(is_float, word, &mut seal.entry(&seal::FILL_FLOAT_WORD, || 0)));
    check(Check::FillFloat, float, why::FLOAT_WORD)?;
    let threads = u64::from(groups[0]) * u64::from(lx);
    let elements = d.as_ref().map(|d| threads.min(u64::from(d.num_records)));
    check(Check::FillEmpty, elements.map(|n| nonempty_with(n, &mut seal.entry(&seal::NONEMPTY, || 0))), why::EMPTY)?;
    if OBSERVE {
        let uniform = if first.is_ok() {
            Outcome::Exact(word.is_some_and(|w| uniform_byte(w).is_some()))
        } else if first == Err(why::USER_SHORT)
            && d.as_ref().zip(n).is_some_and(|(d, n)| {
                d.dst_sel == 0xFAC && !d.add_tid && !d.swizzle_en() && d.oob_select <= 1
                    && fill_stride(shape, d.stride, n)
                    && usize::from(shape.data[0]) >= user.len()
                    && shape.data[..n as usize].iter().all(|&k| k == shape.data[0])
            })
            && is_float == Some(false) && launch && fill_group_size(shape, lx) && group_id
            && elements.is_some_and(|n| n != 0)
        {
            Outcome::WifComp(super::issue::allwhy::what_if::wifcomp::Domain::UniformByte)
        } else {
            Outcome::Unresolved("fill_word_bit_preservation_unproved")
        };
        let (uniform, native) = NativePredicate::evaluate(|| uniform);
        emit(Check::FillByte, uniform, super::images::name::FILL_VALUE_UNPROVEN, native);
    }
    first?;
    let d = d.expect("descriptor supplied");
    let elements = elements.expect("descriptor extent supplied");
    Ok(Filled { range: GuestRange { base: d.base, len: elements * u64::from(d.stride) }, word: word.expect("user value supplied") })
}

#[inline(always)]
fn fill_stride(shape: &FillShape, stride: u32, components: u32) -> bool {
    fill_stride_with(shape, stride, components, &mut Evaluation::off())
}

#[inline(always)]
pub(super) fn fill_stride_with<P: EvaluationPolicy>(shape: &FillShape, stride: u32, components: u32, evaluation: &mut Evaluation<'_, P>) -> bool {
    let accepted = decide_fill_stride(shape, stride, components, evaluation);
    rdna::consume_decision!(P, evaluation, "wifcomp.fill.stride.use", accepted)
}

#[inline(always)]
fn decide_fill_stride<P: EvaluationPolicy>(shape: &FillShape, stride: u32, components: u32, evaluation: &mut Evaluation<'_, P>) -> bool {
    if stride == 4 * components && u32::from(shape.comps) >= components {
        return rdna::decide!(P, evaluation, "wifcomp.fill.stride.full", true);
    }
    rdna::decide!(P, evaluation, "wifcomp.fill.stride.partial", false)
}

// RDNA2 ISA 3.12.2 and V_LSHL_ADD_U32. The topology check separately
// requires a power of two. This predicate sees exactly the low-bit run.
#[inline(always)]
fn fill_group_size(shape: &FillShape, lx: u32) -> bool {
    fill_group_size_with(shape, lx, &mut Evaluation::off())
}

#[inline(always)]
pub(super) fn fill_group_size_with<P: EvaluationPolicy>(shape: &FillShape, lx: u32, evaluation: &mut Evaluation<'_, P>) -> bool {
    let accepted = decide_fill_group_size(shape, lx, evaluation);
    rdna::consume_decision!(P, evaluation, "wifcomp.fill.group_size.use", accepted)
}

#[inline(always)]
fn decide_fill_group_size<P: EvaluationPolicy>(shape: &FillShape, lx: u32, evaluation: &mut Evaluation<'_, P>) -> bool {
    if lx.trailing_zeros() == shape.shift {
        return rdna::decide!(P, evaluation, "wifcomp.fill.group_size.matching_shift", true);
    }
    rdna::decide!(P, evaluation, "wifcomp.fill.group_size.different_shift", false)
}

// gfx103 COMPUTE_PGM_RSRC2: TGID_X_EN bit 7; USER_SGPR bits 5:1.
#[inline(always)]
fn fill_group_id(shape: &FillShape, rsrc2: u32) -> bool {
    fill_group_id_with(shape, rsrc2, &mut Evaluation::off())
}

#[inline(always)]
pub(super) fn fill_group_id_with<P: EvaluationPolicy>(shape: &FillShape, rsrc2: u32, evaluation: &mut Evaluation<'_, P>) -> bool {
    let accepted = decide_fill_group_id(shape, rsrc2, evaluation);
    rdna::consume_decision!(P, evaluation, "wifcomp.fill.group_id.use", accepted)
}

#[inline(always)]
fn decide_fill_group_id<P: EvaluationPolicy>(shape: &FillShape, rsrc2: u32, evaluation: &mut Evaluation<'_, P>) -> bool {
    if rsrc2 & (1 << 7) != 0 && ((rsrc2 >> 1) & 0x1f) as u16 == shape.sys {
        return rdna::decide!(P, evaluation, "wifcomp.fill.group_id.enabled_match", true);
    }
    rdna::decide!(P, evaluation, "wifcomp.fill.group_id.unavailable", false)
}

#[inline(always)]
fn fill_float_word(float: bool, word: u32) -> bool {
    fill_float_word_with(float, word, &mut Evaluation::off())
}

#[inline(always)]
pub(super) fn fill_float_word_with<P: EvaluationPolicy>(float: bool, word: u32, evaluation: &mut Evaluation<'_, P>) -> bool {
    let accepted = decide_fill_float_word(float, word, evaluation);
    rdna::consume_decision!(P, evaluation, "wifcomp.fill.float_word.use", accepted)
}

#[inline(always)]
fn decide_fill_float_word<P: EvaluationPolicy>(float: bool, word: u32, evaluation: &mut Evaluation<'_, P>) -> bool {
    if !float || word == 0 {
        return rdna::decide!(P, evaluation, "wifcomp.fill.float_word.preserved", true);
    }
    rdna::decide!(P, evaluation, "wifcomp.fill.float_word.unproved", false)
}

enum EndCheck { Next(bool), Finish(bool), Branch }

#[inline(always)]
fn program_end_with<P: EvaluationPolicy>(check: EndCheck, evaluation: &mut Evaluation<'_, P>) -> bool {
    let result = decide_program_end(check, evaluation);
    rdna::consume_decision!(P, evaluation, "wifcomp.fixcompc.program_end.use", result)
}

#[inline(always)]
fn decide_program_end<P: EvaluationPolicy>(check: EndCheck, evaluation: &mut Evaluation<'_, P>) -> bool {
    if match check { EndCheck::Next(ended) => !ended, EndCheck::Finish(ended) => ended, EndCheck::Branch => false } {
        return rdna::decide!(P, evaluation, "wifcomp.fixcompc.program_end.in_order", true);
    }
    rdna::decide!(P, evaluation, "wifcomp.fixcompc.program_end.invalid_order", false)
}

enum FillOp {
    End,
    Nop,
    Branch,
    Move,
    Index,
    Store(&'static str),
}

#[inline(always)]
fn program_opcode_with<P: EvaluationPolicy>(i: &Inst, evaluation: &mut Evaluation<'_, P>) -> Result<FillOp, &'static str> {
    let result = decide_program_opcode(i, evaluation);
    rdna::consume_decision!(P, evaluation, "wifcomp.fixcompc.program_opcode.use", result)
}

#[inline(always)]
fn decide_program_opcode<P: EvaluationPolicy>(i: &Inst, evaluation: &mut Evaluation<'_, P>) -> Result<FillOp, &'static str> {
    match (i.enc, i.name()) {
        (Enc::Sopp, Some("s_endpgm")) => rdna::decide!(P, evaluation, "wifcomp.fixcompc.program_opcode.end", Ok(FillOp::End)),
        (Enc::Sopp, Some("s_nop" | "s_waitcnt"))
        | (Enc::Sopk, Some("s_waitcnt_vscnt" | "s_waitcnt_vmcnt")) =>
            rdna::decide!(P, evaluation, "wifcomp.fixcompc.program_opcode.wait_or_nop", Ok(FillOp::Nop)),
        (Enc::Sopp, Some(_)) => rdna::decide!(P, evaluation, "wifcomp.fixcompc.program_opcode.branch", Ok(FillOp::Branch)),
        (Enc::Vop1, Some("v_mov_b32")) => rdna::decide!(P, evaluation, "wifcomp.fixcompc.program_opcode.move", Ok(FillOp::Move)),
        (Enc::Vop3, Some("v_lshl_add_u32")) => rdna::decide!(P, evaluation, "wifcomp.fixcompc.program_opcode.index", Ok(FillOp::Index)),
        (Enc::Mubuf, Some(name)) if name.starts_with("buffer_store_format_") =>
            rdna::decide!(P, evaluation, "wifcomp.fixcompc.program_opcode.typed_store", Ok(FillOp::Store(name))),
        _ => rdna::decide!(P, evaluation, "wifcomp.fixcompc.program_opcode.unlisted", Err(UNLISTED)),
    }
}

#[inline(always)]
fn program_modifiers_with<P: EvaluationPolicy>(i: &Inst, evaluation: &mut Evaluation<'_, P>) -> bool {
    let result = decide_program_modifiers(i, evaluation);
    rdna::consume_decision!(P, evaluation, "wifcomp.fixcompc.program_modifiers.use", result)
}

#[inline(always)]
fn decide_program_modifiers<P: EvaluationPolicy>(i: &Inst, evaluation: &mut Evaluation<'_, P>) -> bool {
    if match i.enc {
        Enc::Vop1 => i.ext == Ext::None,
        _ => i.vop3_abs() == 0 && i.vop3_neg() == 0 && !i.vop3_clamp() && i.vop3_omod() == 0 && i.vop3_opsel() == 0,
    } {
        return rdna::decide!(P, evaluation, "wifcomp.fixcompc.program_modifiers.plain", true);
    }
    rdna::decide!(P, evaluation, "wifcomp.fixcompc.program_modifiers.modified", false)
}

#[inline(always)]
fn program_linear_with<P: EvaluationPolicy>(a: Sym, b: Sym, c: Sym, evaluation: &mut Evaluation<'_, P>) -> Sym {
    let result = decide_program_linear(a, b, c, evaluation);
    rdna::consume_decision!(P, evaluation, "wifcomp.fixcompc.program_linear.use", result)
}

#[inline(always)]
fn decide_program_linear<P: EvaluationPolicy>(a: Sym, b: Sym, c: Sym, evaluation: &mut Evaluation<'_, P>) -> Sym {
    match (a, b, c) {
        (Sym::Sys(sys), Sym::Const(shift), Sym::Tid) if shift < 32 => rdna::decide!(P, evaluation, "wifcomp.fixcompc.program_linear.linear", Sym::Lin { shift, sys }),
        _ => rdna::decide!(P, evaluation, "wifcomp.fixcompc.program_linear.unknown", Sym::Unknown),
    }
}

#[inline(always)]
fn program_stores_with<P: EvaluationPolicy>(shape: Option<FillShape>, end: bool, evaluation: &mut Evaluation<'_, P>) -> Result<Option<FillShape>, &'static str> {
    let result = decide_program_stores(shape, end, evaluation);
    rdna::consume_decision!(P, evaluation, "wifcomp.fixcompc.program_stores.use", result)
}

#[inline(always)]
fn decide_program_stores<P: EvaluationPolicy>(shape: Option<FillShape>, end: bool, evaluation: &mut Evaluation<'_, P>) -> Result<Option<FillShape>, &'static str> {
    match (shape, end) {
        (None, false) => rdna::decide!(P, evaluation, "wifcomp.fixcompc.program_stores.vacant", Ok(None)),
        (Some(_), false) => rdna::decide!(P, evaluation, "wifcomp.fixcompc.program_stores.repeated", Err(ONE_STORE)),
        (None, true) => rdna::decide!(P, evaluation, "wifcomp.fixcompc.program_stores.no_store", Err(NO_STORE)),
        (shape @ Some(_), true) => rdna::decide!(P, evaluation, "wifcomp.fixcompc.program_stores.one_store", Ok(shape)),
    }
}

#[inline(always)]
fn program_form_with<P: EvaluationPolicy>(i: &Inst, name: &str, evaluation: &mut Evaluation<'_, P>) -> Result<u16, &'static str> {
    let result = decide_program_form(i, name, evaluation);
    rdna::consume_decision!(P, evaluation, "wifcomp.fixcompc.program_form.use", result)
}

#[inline(always)]
fn decide_program_form<P: EvaluationPolicy>(i: &Inst, name: &str, evaluation: &mut Evaluation<'_, P>) -> Result<u16, &'static str> {
    let comps = match &name["buffer_store_format_".len()..] {
        "x" => 1,
        "xy" => 2,
        "xyz" => 3,
        "xyzw" => 4,
        _ => return rdna::decide!(P, evaluation, "wifcomp.fixcompc.program_form.component_form", Err(STORE_FORM)),
    };
    if i.buf_idxen() && !i.buf_offen() && i.buf_offset() == 0 && matches!(i.buf_soffset(), 128 | rdna::OP_NULL) {
        return rdna::decide!(P, evaluation, "wifcomp.fixcompc.program_form.indexed", Ok(comps));
    }
    rdna::decide!(P, evaluation, "wifcomp.fixcompc.program_form.address_form", Err(STORE_FORM))
}

#[inline(always)]
fn program_index_with<P: EvaluationPolicy>(index: Sym, evaluation: &mut Evaluation<'_, P>) -> Result<(u16, u32), &'static str> {
    let result = decide_program_index(index, evaluation);
    rdna::consume_decision!(P, evaluation, "wifcomp.fixcompc.program_index.use", result)
}

#[inline(always)]
fn decide_program_index<P: EvaluationPolicy>(index: Sym, evaluation: &mut Evaluation<'_, P>) -> Result<(u16, u32), &'static str> {
    match index {
        Sym::Lin { shift, sys } => rdna::decide!(P, evaluation, "wifcomp.fixcompc.program_index.linear", Ok((sys, shift))),
        _ => rdna::decide!(P, evaluation, "wifcomp.fixcompc.program_index.unknown", Err(STORE_INDEX)),
    }
}

#[inline(always)]
fn program_data_with<P: EvaluationPolicy>(word: Sym, evaluation: &mut Evaluation<'_, P>) -> Result<u16, &'static str> {
    let result = decide_program_data(word, evaluation);
    rdna::consume_decision!(P, evaluation, "wifcomp.fixcompc.program_data.use", result)
}

#[inline(always)]
fn decide_program_data<P: EvaluationPolicy>(word: Sym, evaluation: &mut Evaluation<'_, P>) -> Result<u16, &'static str> {
    match word {
        Sym::User(n) => rdna::decide!(P, evaluation, "wifcomp.fixcompc.program_data.user", Ok(n)),
        _ => rdna::decide!(P, evaluation, "wifcomp.fixcompc.program_data.other", Err(STORE_DATA)),
    }
}

#[inline(always)]
fn program_descriptor_with<P: EvaluationPolicy>(sgpr: &[Sym], vsharp: u16, evaluation: &mut Evaluation<'_, P>) -> bool {
    let result = decide_program_descriptor(sgpr, vsharp, evaluation);
    rdna::consume_decision!(P, evaluation, "wifcomp.fixcompc.program_descriptor.use", result)
}

#[inline(always)]
fn decide_program_descriptor<P: EvaluationPolicy>(sgpr: &[Sym], vsharp: u16, evaluation: &mut Evaluation<'_, P>) -> bool {
    if (0..4).all(|k| sgpr[vsharp as usize + k] == Sym::User(vsharp + k as u16)) {
        return rdna::decide!(P, evaluation, "wifcomp.fixcompc.program_descriptor.user", true);
    }
    rdna::decide!(P, evaluation, "wifcomp.fixcompc.program_descriptor.other", false)
}

#[inline(always)]
fn user_descriptor_with<'a, P: EvaluationPolicy>(user: &'a [u32], at: usize, evaluation: &mut Evaluation<'_, P>) -> Option<&'a [u32]> {
    let result = decide_user_descriptor(user, at, evaluation);
    rdna::consume_decision!(P, evaluation, "wifcomp.fixcompc.user_descriptor.use", result)
}

#[inline(always)]
fn decide_user_descriptor<'a, P: EvaluationPolicy>(user: &'a [u32], at: usize, evaluation: &mut Evaluation<'_, P>) -> Option<&'a [u32]> {
    match user.get(at..at + 4) {
        Some(words) => rdna::decide!(P, evaluation, "wifcomp.fixcompc.user_descriptor.available", Some(words)),
        None => rdna::decide!(P, evaluation, "wifcomp.fixcompc.user_descriptor.short", None),
    }
}

#[inline(always)]
fn user_values_with<P: EvaluationPolicy>(shape: &FillShape, user: &[u32], evaluation: &mut Evaluation<'_, P>) -> bool {
    let result = decide_user_values(shape, user, evaluation);
    rdna::consume_decision!(P, evaluation, "wifcomp.fixcompc.user_values.use", result)
}

#[inline(always)]
fn decide_user_values<P: EvaluationPolicy>(shape: &FillShape, user: &[u32], evaluation: &mut Evaluation<'_, P>) -> bool {
    if shape.data[..shape.comps as usize].iter().all(|&k| usize::from(k) < user.len()) {
        return rdna::decide!(P, evaluation, "wifcomp.fixcompc.user_values.available", true);
    }
    rdna::decide!(P, evaluation, "wifcomp.fixcompc.user_values.short", false)
}

#[inline(always)]
fn swizzle_with<P: EvaluationPolicy>(d: &Vsharp, evaluation: &mut Evaluation<'_, P>) -> bool {
    let result = decide_swizzle(d, evaluation);
    rdna::consume_decision!(P, evaluation, "wifcomp.fixcompc.swizzle.use", result)
}

#[inline(always)]
fn decide_swizzle<P: EvaluationPolicy>(d: &Vsharp, evaluation: &mut Evaluation<'_, P>) -> bool {
    if d.dst_sel == 0xFAC {
        return rdna::decide!(P, evaluation, "wifcomp.fixcompc.swizzle.accepted", true);
    }
    rdna::decide!(P, evaluation, "wifcomp.fixcompc.swizzle.refused", false)
}

#[inline(always)]
fn addressing_with<P: EvaluationPolicy>(d: &Vsharp, evaluation: &mut Evaluation<'_, P>) -> bool {
    let result = decide_addressing(d, evaluation);
    rdna::consume_decision!(P, evaluation, "wifcomp.fixcompc.addressing.use", result)
}

#[inline(always)]
fn decide_addressing<P: EvaluationPolicy>(d: &Vsharp, evaluation: &mut Evaluation<'_, P>) -> bool {
    // (CACHE_SWIZZLE, word 1 bit 30, is inert: Table 37 "swizzle texture cache TC L0 cache banks"; only ADD_TID and SWIZZLE_ENABLE change an address.)
    if !d.add_tid && !d.swizzle_en() {
        return rdna::decide!(P, evaluation, "wifcomp.fixcompc.addressing.accepted", true);
    }
    rdna::decide!(P, evaluation, "wifcomp.fixcompc.addressing.refused", false)
}

#[inline(always)]
fn oob_with<P: EvaluationPolicy>(d: &Vsharp, evaluation: &mut Evaluation<'_, P>) -> bool {
    let result = decide_oob(d, evaluation);
    rdna::consume_decision!(P, evaluation, "wifcomp.fixcompc.oob.use", result)
}

#[inline(always)]
fn decide_oob<P: EvaluationPolicy>(d: &Vsharp, evaluation: &mut Evaluation<'_, P>) -> bool {
    if d.oob_select <= 1 {
        return rdna::decide!(P, evaluation, "wifcomp.fixcompc.oob.accepted", true);
    }
    rdna::decide!(P, evaluation, "wifcomp.fixcompc.oob.refused", false)
}

#[inline(always)]
fn topology_with<P: EvaluationPolicy>(groups: [u32; 3], local: [u32; 3], lx: u32, whole_groups: bool, evaluation: &mut Evaluation<'_, P>) -> bool {
    let result = decide_topology(groups, local, lx, whole_groups, evaluation);
    rdna::consume_decision!(P, evaluation, "wifcomp.fixcompc.topology.use", result)
}

#[inline(always)]
fn decide_topology<P: EvaluationPolicy>(groups: [u32; 3], local: [u32; 3], lx: u32, whole_groups: bool, evaluation: &mut Evaluation<'_, P>) -> bool {
    if whole_groups && groups[1] <= 1 && groups[2] <= 1 && local[1] <= 1 && local[2] <= 1 && lx.is_power_of_two() {
        return rdna::decide!(P, evaluation, "wifcomp.fixcompc.topology.accepted", true);
    }
    rdna::decide!(P, evaluation, "wifcomp.fixcompc.topology.refused", false)
}

#[inline(always)]
fn components_with<P: EvaluationPolicy>(shape: &FillShape, user: &[u32], n: u32, word: u32, evaluation: &mut Evaluation<'_, P>) -> bool {
    let result = decide_components(shape, user, n, word, evaluation);
    rdna::consume_decision!(P, evaluation, "wifcomp.fixcompc.components.use", result)
}

#[inline(always)]
fn decide_components<P: EvaluationPolicy>(shape: &FillShape, user: &[u32], n: u32, word: u32, evaluation: &mut Evaluation<'_, P>) -> bool {
    if shape.data[..n as usize].iter().all(|&k| user[k as usize] == word) {
        return rdna::decide!(P, evaluation, "wifcomp.fixcompc.components.equal", true);
    }
    rdna::decide!(P, evaluation, "wifcomp.fixcompc.components.different", false)
}

#[inline(always)]
fn nonempty_with<P: EvaluationPolicy>(elements: u64, evaluation: &mut Evaluation<'_, P>) -> bool {
    let result = decide_nonempty(elements, evaluation);
    rdna::consume_decision!(P, evaluation, "wifcomp.fixcompc.nonempty.use", result)
}

#[inline(always)]
fn decide_nonempty<P: EvaluationPolicy>(elements: u64, evaluation: &mut Evaluation<'_, P>) -> bool {
    if elements != 0 {
        return rdna::decide!(P, evaluation, "wifcomp.fixcompc.nonempty.nonempty", true);
    }
    rdna::decide!(P, evaluation, "wifcomp.fixcompc.nonempty.empty", false)
}

struct FillFormatDomain {
    counts: [u128; 4],
    float: u128,
}

fn fill_format_domain() -> &'static FillFormatDomain {
    static DOMAIN: std::sync::OnceLock<FillFormatDomain> = std::sync::OnceLock::new();
    DOMAIN.get_or_init(|| {
        let mut domain = FillFormatDomain { counts: [0; 4], float: 0 };
        for code in 0..128u8 {
            if let Some(format) = fill_format(code) {
                let bit = 1u128 << code;
                domain.counts[format.components() - 1] |= bit;
                if format.num == rdna::format::Num::Float {
                    domain.float |= bit;
                }
            }
        }
        domain
    })
}

pub(super) fn fill_formats_for_shape(components: u8) -> [u128; 4] {
    let mut counts = fill_format_domain().counts;
    counts[usize::from(components)..].fill(0);
    counts
}

pub(super) fn fill_float_formats() -> (u128, u128) {
    let domain = fill_format_domain();
    let all = domain.counts.into_iter().fold(0, |all, bits| all | bits);
    (all & !domain.float, domain.float)
}

pub(super) fn fill_group_domains(shape: &FillShape) -> [(Check, Domain, &'static str, NativePredicate); 2] {
    // COMPUTE_NUM_THREAD_X.NUM_THREAD_FULL is 16 bits; a zero field
    // reaches the fill predicate clamped to one, just like a known size.
    let (groups, size) = NativePredicate::evaluate(|| Domain::FillGroupSize(shape.shift));
    let (controls, id) = NativePredicate::evaluate(|| {
        let rsrc2 = (u32::from(shape.sys) << 1) | (1 << 7);
        if fill_group_id(shape, rsrc2) { 1u64 << (32 + shape.sys) } else { 0 }
    });
    [
        (Check::FillGroupSize, groups, why::GROUP_SIZE, size),
        (Check::FillGroupId, Domain::FillGroupId(controls), why::WORKGROUP_ID, id),
    ]
}

fn fill_format(code: u8) -> Option<rdna::format::Format> {
    fill_format_with(code, &mut Evaluation::off())
}

#[inline(always)]
pub(super) fn fill_format_with<P: EvaluationPolicy>(code: u8, evaluation: &mut Evaluation<'_, P>) -> Option<rdna::format::Format> {
    let format = decide_fill_format(code, evaluation);
    rdna::consume_decision!(P, evaluation, "wifcomp.fill.format.use", format)
}

#[inline(always)]
fn decide_fill_format<P: EvaluationPolicy>(code: u8, evaluation: &mut Evaluation<'_, P>) -> Option<rdna::format::Format> {
    let Some(format) = rdna::format::gfx10(u16::from(code)) else {
        return rdna::decide!(P, evaluation, "wifcomp.fill.format.unlisted", None);
    };
    let components = format.components();
    if components == 0 || !format.bits[..components].iter().all(|&bits| bits == 32) {
        return rdna::decide!(P, evaluation, "wifcomp.fill.format.wrong_width", None);
    }
    rdna::decide!(P, evaluation, "wifcomp.fill.format.dwords", Some(format))
}

/// Evaluate the independent predicates of a known fill shape with absent user
/// words. No projected descriptor or word is used by the native proof.
pub(super) fn observe_partial_fill(
    shape: &FillShape, user: &[Option<u32>], rsrc2: u32, groups: [u32; 3], local: [u32; 3], whole: bool,
    mut record: impl FnMut(Check, Outcome, &'static str, NativePredicate),
) {
    let mut emit = |rule, outcome, name| {
        let (outcome, predicate) = NativePredicate::evaluate(|| outcome);
        record(rule, outcome, name, predicate);
    };
    let word = |sgpr: u16| user.get(usize::from(sgpr)).copied().flatten();
    let [lo, hi, count, control] = std::array::from_fn(|k| word(shape.vsharp + k as u16));
    let known = [lo, hi, count, control].into_iter().all(|w| w.is_some());
    emit(Check::FillUserDesc, Outcome::Exact(known), why::USER_SHORT);
    emit(Check::FillUserData, Outcome::Exact(shape.data[..usize::from(shape.comps)].iter().all(|&sgpr| word(sgpr).is_some())), why::USER_SHORT);

    // RDNA2 ISA 8.1.8 Table 37: word 1 has STRIDE and SWIZZLE, word 2
    // NUM_RECORDS, and word 3 has FORMAT, DST_SEL, ADD_TID and OOB_SELECT.
    let format = control.and_then(|word| fill_format(((word >> 12) & 127) as u8));
    let domain = control.is_none().then(fill_format_domain);
    let all_formats = || domain.expect("format missing").counts.into_iter().fold(0, |all, bits| all | bits);
    let formats_by_counts = || fill_formats_for_shape(shape.comps);
    let format_check = if control.is_some() {
        Outcome::Exact(format.is_some())
    } else {
        Outcome::WifComp(Domain::FillFormats(all_formats()))
    };
    emit(Check::FillFormat, format_check, why::FORMAT);
    let swizzle = control.map_or(Outcome::MaskEqual { mask: 0xfff, expected: 0xfac },
        |word| Outcome::Exact(word & 0xfff == 0xfac));
    emit(Check::FillSwizzle, swizzle, why::SWIZZLE);
    let addr_flags = [hi.map(|word| word >> 30), control.map(|word| (word >> 23) & 1)];
    let addressing = if addr_flags.iter().flatten().any(|&bits| bits != 0) {
        Outcome::Exact(false)
    } else {
        match (addr_flags[0], addr_flags[1]) {
            (Some(_), Some(_)) => Outcome::Exact(true),
            (None, Some(_)) => Outcome::Finite { encodings: 4, pass_bits: 1 },
            (Some(_), None) => Outcome::Finite { encodings: 2, pass_bits: 1 },
            (None, None) => Outcome::Finite { encodings: 8, pass_bits: 1 },
        }
    };
    emit(Check::FillAddressing, addressing, why::ADDRESSING);
    let oob = control.map_or(Outcome::Finite { encodings: 4, pass_bits: 0b0011 },
        |word| Outcome::Exact((word >> 28) & 3 <= 1));
    emit(Check::FillOob, oob, why::UNCHECKED);

    let stride = hi.map(|word| (word >> 16) & 0x3fff);
    let fits_shape = |f: rdna::format::Format| f.components() <= usize::from(shape.comps);
    let stride_test = match (format, stride, control) {
        (Some(f), Some(stride), _) => Outcome::Exact(fill_stride(shape, stride, f.components() as u32)),
        (Some(f), None, _) if fits_shape(f) => Outcome::MaskEqual { mask: 0x3fff, expected: 4 * f.components() as u32 },
        (Some(_), None, _) => Outcome::Exact(false),
        (None, Some(stride), None) => {
            let allowed = formats_by_counts().into_iter().enumerate()
                .find(|(n, _)| fill_stride(shape, stride, (*n + 1) as u32)).map_or(0, |(_, mask)| mask);
            Outcome::WifComp(Domain::FillFormats(allowed))
        },
        (None, None, None) => Outcome::WifComp(Domain::FillStride(shape.comps)),
        _ => Outcome::NotApplicable("fill_format_refused"),
    };
    emit(Check::FillStride, stride_test, why::STRIDE);

    let lx = local[0].max(1);
    let topology = whole && groups[1] <= 1 && groups[2] <= 1 && local[1] <= 1 && local[2] <= 1 && lx.is_power_of_two();
    let group_size = fill_group_size(shape, lx);
    let group_id = fill_group_id(shape, rsrc2);
    emit(Check::FillTopology, Outcome::Exact(topology), why::LAUNCH);
    emit(Check::FillGroupSize, Outcome::Exact(group_size), why::GROUP_SIZE);
    emit(Check::FillGroupId, Outcome::Exact(group_id), why::WORKGROUP_ID);
    let first = word(shape.data[0]);
    let classify_words = |count: usize| {
        let used = &shape.data[..count];
        let fixed = used.iter().find_map(|&sgpr| word(sgpr));
        let distinct = used.iter().filter_map(|&sgpr| word(sgpr)).any(|value| Some(value) != fixed);
        let shared = used.iter().all(|&sgpr| sgpr == shape.data[0]);
        // A command entry has at most 31 user SGPRs (USER_SGPR is u5).
        let missing = used.iter().filter(|&&sgpr| word(sgpr).is_none())
            .fold(0u32, |mask, &sgpr| mask | (1u32 << sgpr));
        if distinct {
            FillEquality::Never
        } else if shared || missing == 0 {
            FillEquality::Always
        } else {
            FillEquality::Words { missing, fixed }
        }
    };
    let (components, shared) = if let Some(f) = format.filter(|f| fits_shape(*f)) {
        let count = f.components();
        let result = match classify_words(count) {
            FillEquality::Never => Outcome::Exact(false),
            FillEquality::Always => Outcome::Exact(true),
            FillEquality::Words { missing, fixed } => Outcome::WifComp(Domain::EqualFillWords { missing, fixed }),
        };
        (result, shape.data[..count].iter().all(|&sgpr| sgpr == shape.data[0]))
    } else if control.is_none() {
        let counts = formats_by_counts();
        let partition = std::array::from_fn(|n| {
            let formats = counts[n];
            let equality = if formats == 0 { FillEquality::Never } else { classify_words(n + 1) };
            equality
        });
        (Outcome::WifComp(Domain::FillComponents { components: shape.comps, partition }), false)
    } else {
        (Outcome::NotApplicable("fill_component_count_refused"), false)
    };
    emit(Check::FillComponents, components, why::COMPONENTS);
    let float = match (format, first, control) {
        (Some(f), value, _) if f.num == rdna::format::Num::Float =>
            value.map_or(Outcome::Interval { pass_through: 0 }, |word| Outcome::Exact(fill_float_word(true, word))),
        (Some(_), _, _) => Outcome::Exact(true),
        (None, Some(value), None) => {
            let allowed = if fill_float_word(true, value) { all_formats() } else { all_formats() & !domain.unwrap().float };
            Outcome::WifComp(Domain::FillFormats(allowed))
        },
        (None, None, None) => Outcome::WifComp(Domain::FillFloatWord),
        (None, _, Some(_)) => Outcome::NotApplicable("fill_format_refused"),
    };
    emit(Check::FillFloat, float, why::FLOAT_WORD);
    let nonempty = if groups[0] == 0 { Outcome::Exact(false) } else {
        count.map_or(Outcome::WifComp(Domain::NonzeroFillCount), |records| Outcome::Exact(records != 0))
    };
    emit(Check::FillEmpty, nonempty, why::EMPTY);

    let all_fixed_checks_pass = topology && group_size && group_id
        && [format_check, swizzle, addressing, oob, stride_test, components, float, nonempty]
            .into_iter().all(|outcome| outcome == Outcome::Exact(true));
    let repeated = match (all_fixed_checks_pass, first, shared) {
        (true, Some(word), _) => Outcome::Exact(uniform_byte(word).is_some()),
        (true, None, true) => Outcome::WifComp(Domain::UniformByte),
        _ => Outcome::Unresolved("fill_word_bit_preservation_unproved"),
    };
    emit(Check::FillByte, repeated, super::images::name::FILL_VALUE_UNPROVEN);
}

/// The byte every byte of `word` is, if they are all one value.
pub fn uniform_byte(word: u32) -> Option<u8> {
    uniform_byte_with(word, &mut Evaluation::off())
}

#[inline(always)]
pub(super) fn uniform_byte_with<P: EvaluationPolicy>(word: u32, evaluation: &mut Evaluation<'_, P>) -> Option<u8> {
    let byte = decide_uniform_byte(word, evaluation);
    rdna::consume_decision!(P, evaluation, "wifcomp.fill.uniform_byte.use", byte)
}

#[inline(always)]
fn decide_uniform_byte<P: EvaluationPolicy>(word: u32, evaluation: &mut Evaluation<'_, P>) -> Option<u8> {
    let byte = (word & 0xFF) as u8;
    if word == u32::from_ne_bytes([byte; 4]) {
        return rdna::decide!(P, evaluation, "wifcomp.fill.uniform_byte.repeated", Some(byte));
    }
    rdna::decide!(P, evaluation, "wifcomp.fill.uniform_byte.mixed", None)
}

#[cfg(test)]
pub(super) use tests::fill_operand_witnesses;
#[cfg(test)]
pub(super) use tests::{ENDPGM, RSRC2, insts, kernel, lshl_add, store, user, vop1_mov, vsharp};

#[cfg(test)]
mod tests {
    use super::*;
    use rdna::tables::*;

    fn op(t: &[(u16, &str)], n: &str) -> u32 {
        t.iter().find(|(_, x)| x.split('/').next() == Some(n)).unwrap().0 as u32
    }

    pub(in crate::gpu::native_frame) fn vop1_mov(vdst: u32, src: u32) -> Vec<u32> {
        vec![0x7E00_0000 | (vdst << 17) | (op(VOP1, "v_mov_b32") << 9) | src]
    }

    /// v_lshl_add_u32 vdst, src0, src1, src2 (VOP3).
    pub(in crate::gpu::native_frame) fn lshl_add(vdst: u32, a: u32, b: u32, c: u32) -> Vec<u32> {
        vec![0xD400_0000 | (op(VOP3, "v_lshl_add_u32") << 16) | vdst, a | (b << 9) | (c << 18)]
    }

    pub(in crate::gpu::native_frame) fn store(name: &str, vaddr: u32, vdata: u32, srsrc: u32) -> Vec<u32> {
        vec![(0x38 << 26) | (op(MUBUF, name) << 18) | (1 << 13), vaddr | (vdata << 8) | ((srsrc / 4) << 16) | (0x80 << 24)]
    }

    pub(in crate::gpu::native_frame) const ENDPGM: u32 = 0xBF81_0000;

    /// The kernel shape: index v4 = (s8 << 6) + v0; v0..v3 = s4..s7; store v[0:3] at v4 through s[0:3]; end.
    pub(in crate::gpu::native_frame) fn kernel(shift: u32) -> Vec<u32> {
        kernel_with_data(shift, |k| 4 + k)
    }

    fn kernel_with_data(shift: u32, sgpr: impl Fn(u32) -> u32) -> Vec<u32> {
        let mut w = lshl_add(4, 8, 128 + shift, 256);
        for k in 0..4 {
            w.extend(vop1_mov(k, sgpr(k)));
        }
        w.extend(store("buffer_store_format_xyzw", 4, 0, 0));
        w.push(ENDPGM);
        w
    }

    pub(in crate::gpu::native_frame) fn insts(w: &[u32]) -> Vec<Inst> {
        rdna::decode_program(w).unwrap()
    }

    pub(in crate::gpu::native_frame) const RSRC2: u32 = (8 << 1) | (1 << 7);

    /// A V# of 32_32_32_32_UINT (format 75), stride 16, 1024 records, identity selects, index checked.
    pub(in crate::gpu::native_frame) fn vsharp(base: u64) -> [u32; 4] {
        [base as u32, ((base >> 32) as u32 & 0xFFFF) | (16 << 16), 1024, 0xFAC | (75 << 12) | (1 << 28)]
    }

    pub(in crate::gpu::native_frame) fn user(v: [u32; 4], word: [u32; 4]) -> Vec<u32> {
        let mut u = v.to_vec();
        u.extend(word);
        u
    }

    #[test]
    fn the_proof_accepts_the_kernel_shape_built_here() {
        let s = prove(&insts(&kernel(6)), 8).unwrap();
        assert_eq!(s, FillShape { vsharp: 0, comps: 4, data: [4, 5, 6, 7], shift: 6, sys: 8 });
        // 16 groups of 64 threads over 1024 records: the whole range.
        let u = user(vsharp(0x10_0000_0000), [0; 4]);
        let f = dispatch_fill(&s, &u, RSRC2, [16, 1, 1], [64, 1, 1], true).unwrap();
        assert_eq!((f.range, f.word), (GuestRange { base: 0x10_0000_0000, len: 16 * 1024 }, 0));
        // 0xFFFFFFFF into a UINT format; fewer threads than records fill fewer elements.
        let u = user(vsharp(0x10_0000_0000), [u32::MAX; 4]);
        let f = dispatch_fill(&s, &u, RSRC2, [4, 1, 1], [64, 1, 1], true).unwrap();
        assert_eq!((f.range.len, f.word, uniform_byte(f.word)), (256 * 16, u32::MAX, Some(0xFF)));
        assert_eq!(uniform_byte(0x0101_0100), None);
    }

    #[test]
    fn what_if_fill_keeps_independent_checks_after_data_and_format_failures() {
        let shape = prove(&insts(&kernel(6)), 8).unwrap();
        let words = user(vsharp(0x10_0000_0000), [0; 4]);
        let verify = |words: &[u32], groups, expect| {
            let mut checks = std::collections::BTreeMap::new();
            let same = dispatch_fill_observed(&shape, words, RSRC2, groups, [64, 1, 1], true, |rule, outcome, reason| {
                assert!(checks.insert(rule, (outcome, reason)).is_none());
            });
            assert_eq!(same.as_ref().err().copied(), expect);
            assert_eq!(same, dispatch_fill(&shape, words, RSRC2, groups, [64, 1, 1], true));
            assert_eq!(checks.len(), 14);
            checks
        };
        for groups_y in [1, 2] {
            let groups = [16, groups_y, 1];
            let blocked = verify(&words[..4], groups, Some(why::USER_SHORT));
            let actual = verify(&words, groups, (groups_y == 2).then_some(why::LAUNCH));
            assert_eq!(blocked[&Check::FillTopology], actual[&Check::FillTopology]);
            assert_eq!(blocked[&Check::FillComponents].0, Outcome::Unresolved("fill_check_operands_unproved"));
        }
        // Every encoded format runs through the same dispatch proof.
        for format in 0..128 {
            let mut words = words.clone();
            words[3] = (words[3] & !(127 << 12)) | (format << 12);
            let real = dispatch_fill(&shape, &words, RSRC2, [16, 1, 1], [64, 1, 1], true);
            verify(&words, [16, 1, 1], real.err());
        }
    }

    pub(in crate::gpu::native_frame) fn fill_operand_witnesses(
        mut visit: impl FnMut(Check, Outcome),
        mut record: impl FnMut(crate::gpu::native_frame::issue::allwhy::what_if::Scope),
    ) {
        let shape = prove(&insts(&kernel(6)), 8).unwrap();
        let descriptor = vsharp(0x10_0000_0000);
        let clean = user(descriptor, [0x7f7f_7f7f; 4]);
        let observe = |words: &[u32], rsrc2, groups, local, whole, visit: &mut dyn FnMut(Check, Outcome)| {
            let actual = dispatch_fill(&shape, words, rsrc2, groups, local, whole);
            assert_eq!(dispatch_fill_observed(&shape, words, rsrc2, groups, local, whole, |rule, result, _| {
                visit(rule, result);
            }), actual);
            visit(Check::FillLaunch, Outcome::Exact(actual.is_ok()));
        };

        for reg in 0..=31 {
            observe(&clean, (RSRC2 & !(31 << 1)) | (reg << 1), [16, 1, 1], [64, 1, 1], true, &mut visit);
        }
        for bit in 0..128 {
            let mut words = clean.clone();
            words[bit / 32] ^= 1 << (bit % 32);
            observe(&words, RSRC2, [16, 1, 1], [64, 1, 1], true, &mut visit);
        }
        for words in [clean.as_slice(), &clean[..4], &clean[..3], &user(descriptor, [0, 1, 0, 0]), &user(descriptor, [0x7f01_7f7f; 4])] {
            observe(words, RSRC2, [16, 1, 1], [64, 1, 1], true, &mut visit);
        }
        for (groups, local, whole) in [
            ([0, 1, 1], [64, 1, 1], true),
            ([16, 2, 1], [64, 1, 1], true),
            ([16, 1, 1], [32, 1, 1], true),
            ([16, 1, 1], [64, 1, 1], false),
        ] {
            observe(&clean, RSRC2, groups, local, whole, &mut visit);
        }
        let at = crate::gpu::native_frame::compute::At { queue: 1, submit: 0, seq: 2, packet: 4 };
        let mut scope = crate::gpu::native_frame::issue::allwhy::what_if::Scope::default();
        let mut trace = crate::gpu::native_frame::issue::allwhy::what_if::wifcomp::Trace::<true>::new(Some(&mut scope), at);
        for words in [clean.as_slice(), &user(descriptor, [0, 1, 0, 0])] {
            let real = dispatch_fill(&shape, words, RSRC2, [16, 1, 1], [64, 1, 1], true);
            trace.fill_proof(&shape, words, RSRC2, [16, 1, 1], [64, 1, 1], true);
            assert!(trace.has_outcome(Check::FillLaunch, Outcome::Assumed {
                pass: real.is_ok(), proof: "recorded_launch_with_clean_fill_inputs",
            }));
        }
        trace.program_shapes(1, 0x1000, 8, || Ok(insts(&kernel(6))));
        let mut branch = kernel(6);
        branch.insert(0, 0xBF82_0000);
        trace.program_shapes(2, 0x2000, 8, || Ok(insts(&branch)));
        assert!(trace.has_outcome(Check::FillShape, Outcome::Exact(true)));
        assert!(trace.has_outcome(Check::FillShape, Outcome::Exact(false)));
        record(scope);
        // Cover the format codes and the joint flag/shape gates with held
        // siblings. The lost words exercise the production partial evaluator.
        for code in 0..128 {
            let mut words = clean.clone();
            words[3] = (words[3] & !(127 << 12)) | (code << 12);
            observe(&words, RSRC2, [16, 1, 1], [64, 1, 1], true, &mut visit);
        }
        for missing in [1, 2, 3, 4] {
            let mut words: Vec<_> = clean.iter().copied().map(Some).collect();
            words[missing] = None;
            observe_partial_fill(&shape, &words, RSRC2, [16, 1, 1], [64, 1, 1], true, |rule, result, _, _| visit(rule, result));
        }
        let mut zero_count = clean.clone();
        zero_count[2] = 0;
        observe(&zero_count, RSRC2, [16, 1, 1], [64, 1, 1], true, &mut visit);
        let one_word = prove(&insts(&kernel_with_data(6, |_| 4)), 8).unwrap();
        assert_eq!(dispatch_fill_observed(&one_word, &descriptor, RSRC2, [16, 1, 1], [64, 1, 1], true,
            |rule, result, _| visit(rule, result)), Err(why::USER_SHORT));
    }

    #[test]
    fn replay_fill_shape_and_uniform_byte_match_real_pass_and_refusal() {
        let good = kernel(6);
        let mut bad = good.clone();
        bad.insert(0, 0xBF82_0000); // S_BRANCH, excluded by the fill proof.
        for (words, pass) in [(&good, true), (&bad, false)] {
            let instructions = insts(words);
            let mut visits = Vec::new();
            let observed = prove_with(&instructions, 8, &mut ProofTrace::<true>(Some(&mut visits)));
            assert_eq!(observed, prove(&instructions, 8));
            assert_eq!(observed.is_ok(), pass);
            assert!(visits.iter().any(|v| v.matches(Check::FillProgEnd, Outcome::Exact(pass))));
        }

        let shared = prove(&insts(&kernel_with_data(6, |_| 4)), 8).unwrap();
        let independent = prove(&insts(&good), 8).unwrap();
        let v = vsharp(0x10_0000_0000);
        let observed = |shape: &FillShape, user: &[u32]| {
            let mut out = None;
            let result = dispatch_fill_observed(shape, user, RSRC2, [16, 1, 1], [64, 1, 1], true, |rule, value, _| {
                if rule == Check::FillByte {
                    out = Some(value);
                }
            });
            let actual = dispatch_fill(shape, user, RSRC2, [16, 1, 1], [64, 1, 1], true);
            assert_eq!(result, actual);
            (out.unwrap(), actual)
        };
        use super::super::issue::allwhy::what_if::wifcomp::Domain;
        assert_eq!(observed(&shared, &v).0, Outcome::WifComp(Domain::UniformByte));
        assert_eq!(observed(&independent, &v).0, Outcome::Unresolved("fill_word_bit_preservation_unproved"));
        assert_eq!(observed(&independent, &user(v, [0, 1, 0, 0])).1, Err(why::COMPONENTS));
        // All 256 repeated words and each one-byte neighbor in each byte position.
        for byte in 0..=255u8 {
            let word = u32::from_ne_bytes([byte; 4]);
            for bit in [None, Some(0), Some(8), Some(16), Some(24)] {
                let sample = word ^ bit.map_or(0, |bit| 1u32 << bit);
                let (visit, fill) = observed(&shared, &user(v, [sample; 4]));
                let check = uniform_byte(fill.unwrap().word);
                assert_eq!(check, bit.is_none().then_some(byte));
                assert_eq!(visit, Outcome::Exact(check.is_some()));
            }
        }
    }

    #[test]
    fn the_proof_rejects_a_store_offset_a_lane_dependent_value_and_other_programs() {
        // A store offset.
        let mut w = lshl_add(4, 8, 128 + 6, 256);
        for k in 0..4 {
            w.extend(vop1_mov(k, 4 + k));
        }
        let mut st = store("buffer_store_format_xyzw", 4, 0, 0);
        st[0] |= 16;
        w.extend(st);
        w.push(ENDPGM);
        assert_eq!(prove(&insts(&w), 8).unwrap_err(), STORE_FORM);
        // A lane-dependent value: component y is the thread id (v0 is never overwritten for it).
        let mut w = lshl_add(4, 8, 128 + 6, 256);
        w.extend(vop1_mov(1, 256));
        w.extend(vop1_mov(2, 6));
        w.extend(vop1_mov(3, 7));
        w.extend(vop1_mov(0, 4));
        let mut w2 = w.clone();
        w2.extend(store("buffer_store_format_xyzw", 4, 0, 0));
        w2.push(ENDPGM);
        assert_eq!(prove(&insts(&w2), 8).unwrap_err(), STORE_DATA);
        // An index that is the thread id alone; a program with a branch; one with no store.
        let mut w = vop1_mov(4, 256);
        for k in 0..4 {
            w.extend(vop1_mov(k, 4 + k));
        }
        w.extend(store("buffer_store_format_xyzw", 4, 0, 0));
        w.push(ENDPGM);
        assert_eq!(prove(&insts(&w), 8).unwrap_err(), STORE_INDEX);
        assert_eq!(prove(&insts(&[ENDPGM]), 8).unwrap_err(), NO_STORE);
        let mut w = kernel(6);
        w.insert(0, 0xBF82_0000);
        assert_eq!(prove(&insts(&w), 8).unwrap_err(), NO_BRANCH);
    }

    #[test]
    fn a_dispatch_that_is_not_a_whole_fill_is_refused_by_name() {
        let s = prove(&insts(&kernel(6)), 8).unwrap();
        let u = user(vsharp(0x10_0000_0000), [0; 4]);
        let go = |u: &[u32], rsrc2: u32, g: [u32; 3], l: [u32; 3], whole: bool| dispatch_fill(&s, u, rsrc2, g, l, whole).unwrap_err();
        assert_eq!(go(&u, RSRC2, [16, 1, 1], [64, 1, 1], false), why::LAUNCH);
        assert_eq!(go(&u, RSRC2, [16, 2, 1], [64, 1, 1], true), why::LAUNCH);
        assert_eq!(go(&u, RSRC2, [16, 1, 1], [32, 1, 1], true), why::GROUP_SIZE);
        assert_eq!(go(&u, (7 << 1) | (1 << 7), [16, 1, 1], [64, 1, 1], true), why::WORKGROUP_ID);
        let mut v = u.clone();
        v[5] = 1;
        assert_eq!(go(&v, RSRC2, [16, 1, 1], [64, 1, 1], true), why::COMPONENTS);
        let mut v = u.clone();
        v[3] = (v[3] & !0xFFF) | 0xFAB;
        assert_eq!(go(&v, RSRC2, [16, 1, 1], [64, 1, 1], true), why::SWIZZLE);
        let mut v = u.clone();
        v[1] = (v[1] & 0xFFFF) | (8 << 16);
        assert_eq!(go(&v, RSRC2, [16, 1, 1], [64, 1, 1], true), why::STRIDE);
        // A float format stores only zero as proven bits.
        let mut v = u.clone();
        v[3] = 0xFAC | (77 << 12) | (1 << 28);
        assert!(dispatch_fill(&s, &v, RSRC2, [16, 1, 1], [64, 1, 1], true).is_ok());
        for k in 4..8 {
            v[k] = u32::MAX;
        }
        assert_eq!(go(&v, RSRC2, [16, 1, 1], [64, 1, 1], true), why::FLOAT_WORD);
    }
    /// R16 (rows proof 123, 126): the program and launch refusals the other tests do not reach. V# word 1 bit 31 is SWIZZLE_ENABLE and
    /// bit 30 CACHE_SWIZZLE (Mesa `gfx10-rsrc.json` SQ_BUF_RSRC_WORD1), word 3 bit 23 ADD_TID_ENABLE and bits 29:28 OOB_SELECT (RDNA2 ISA
    /// 8.1 Tables 35 and 37; `Vsharp::decode`). Cost: none per frame beyond the dispatch's own checks (a few comparisons of the descriptor words).
    #[test]
    fn r16_every_other_refusal_of_the_fill_proof_is_named() {
        // Program: an op with no rule, a modifier, a second store, a store form with no rule, a descriptor that is not user data.
        let mut w = kernel(6);
        w.insert(0, op(VOP1, "v_not_b32") << 9 | 0x7E00_0000);
        assert_eq!(prove(&insts(&w), 8).unwrap_err(), UNLISTED);
        let mut w = lshl_add(4, 8, 128 + 6, 256);
        w[0] |= 1 << 15;
        for k in 0..4 {
            w.extend(vop1_mov(k, 4 + k));
        }
        w.extend(store("buffer_store_format_xyzw", 4, 0, 0));
        w.push(ENDPGM);
        assert_eq!(prove(&insts(&w), 8).unwrap_err(), MODIFIERS);
        let mut w = kernel(6);
        w.pop();
        w.extend(store("buffer_store_format_xyzw", 4, 0, 0));
        w.push(ENDPGM);
        assert_eq!(prove(&insts(&w), 8).unwrap_err(), ONE_STORE);
        let mut w = lshl_add(4, 8, 128 + 6, 256);
        for k in 0..4 {
            w.extend(vop1_mov(k, 4 + k));
        }
        w.extend(store("buffer_store_format_d16_x", 4, 0, 0));
        w.push(ENDPGM);
        assert_eq!(prove(&insts(&w), 8).unwrap_err(), STORE_FORM);
        let mut w = lshl_add(4, 8, 128 + 6, 256);
        for k in 0..4 {
            w.extend(vop1_mov(k, 4 + k));
        }
        w.extend(store("buffer_store_format_xyzw", 4, 0, 8));
        w.push(ENDPGM);
        assert_eq!(prove(&insts(&w), 8).unwrap_err(), STORE_DESC);
        // Launch and descriptor.
        let s = prove(&insts(&kernel(6)), 8).unwrap();
        let u = user(vsharp(0x10_0000_0000), [0; 4]);
        let go = |u: &[u32], g: [u32; 3]| dispatch_fill(&s, u, RSRC2, g, [64, 1, 1], true).unwrap_err();
        assert_eq!(go(&u[..6], [16, 1, 1]), why::USER_SHORT);
        let mut v = u.clone();
        v[3] = 0xFAC | (1 << 12) | (1 << 28);
        assert_eq!(go(&v, [16, 1, 1]), why::FORMAT, "an 8-bit component is not a 32-bit word");
        for (word, bit) in [(1usize, 31u32), (3, 23)] {
            let mut v = u.clone();
            v[word] |= 1 << bit;
            assert_eq!(go(&v, [16, 1, 1]), why::ADDRESSING, "word {word} bit {bit}");
        }
        // CACHE_SWIZZLE (word 1 bit 30, covdesc2v2 COVDESC-0034) changes no address: the dispatch is what it is without it.
        let mut v = u.clone();
        v[1] |= 1 << 30;
        let s2 = prove(&insts(&kernel(6)), 8).unwrap();
        assert_eq!(dispatch_fill(&s2, &v, RSRC2, [16, 1, 1], [64, 1, 1], true), dispatch_fill(&s2, &u, RSRC2, [16, 1, 1], [64, 1, 1], true));
        for sel in [2u32, 3] {
            let mut v = u.clone();
            v[3] = (v[3] & !(3 << 28)) | (sel << 28);
            assert_eq!(go(&v, [16, 1, 1]), why::UNCHECKED, "OOB_SELECT {sel}");
        }
        assert_eq!(go(&u, [0, 1, 1]), why::EMPTY);
    }
}
