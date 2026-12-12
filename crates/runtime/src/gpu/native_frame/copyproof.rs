//! A proof, once per program, that a dispatch copies dwords from memory to memory by a rule the CPU can evaluate, and what one
//! dispatch of such a program copies.
//!
//! A game that builds descriptors on the GPU (a table of T# and S# copied from a staging table the CPU wrote) runs a compute
//! program that stores into the table. The CPU never decoded those words, so no view or sampler was registered for them. When the
//! stored words are proven to be the words of memory the CPU holds, the CPU knows them (`Guest`'s forward source), and the
//! descriptor takes the path of any descriptor the CPU holds. Nothing here runs a program: the proof is a dataflow over the
//! decoded instructions (no program is named by its address, hash or instruction list), and a program without a rule for every
//! instruction has no proof and its writes stay what they were (`desc_gpu_written_*`).
//!
//! The dataflow keeps, for every register, an expression over the things a dispatch fixes: user data, the workgroup id and the
//! thread id of each axis, the fields of a descriptor in user data, and dwords of memory the CPU reads (scalar loads). The
//! expression forms are the exact 32-bit integer operations of the ISA (add, subtract, multiply low and high, shifts, and, or,
//! xor, min, max) and the exact unsigned remainder and quotient of a divisor the program takes from user data or memory: the
//! unsigned division sequence the AMDGPU backend of LLVM expands a 32-bit `urem`/`udiv` into (`AMDGPUCodeGenPrepare::
//! expandDivRem32`: an estimate of 2^32/d from `v_rcp_iflag_f32` scaled by 0x4F7FFFFE and converted, one Newton-Raphson round
//! with `-d * z` and `mulhi`, the quotient estimate `mulhi(x, z)`, the remainder `x - q * d`, and two conditional corrections
//! `r >= d ? r - d : r` and `r >= d ? q + 1 : q`). The expansion computes `x mod d` and `x div d` for every `x` and every `d > 0`;
//! the proof recognises that exact dataflow only, and the dispatch requires `d > 0`. A division by a constant the compiler makes
//! from a multiplier and a shift (`mulhi(x, m) >> s`) is the exact quotient `x / d` for every 32-bit `x` when `m * d = 2^(32 + s)
//! + e` with `0 <= e <= 2^s` (`d` is the least integer with `m d >= 2^(32 + s)`; the remainder made from that quotient follows);
//! a pair with the compiler's fix-up (a multiplier of more than 32 bits) fails that test and is not recognised. A value any
//! instruction form without a rule makes is unknown, and a store or an address that depends on it is refused by name (`why::*`,
//! with the instruction form).
//!
//! A copy program is one whose only memory effects are stores, each of dwords loaded by a load (typed or raw buffer loads, global
//! loads with a scalar base, scalar loads of the dwords themselves), run by the lanes a prefix guard leaves on (`v_cmpx` or
//! `v_cmp` and `s_and_saveexec`, then `s_cbranch_execz` to the end). The dispatch (`dispatch_copy`) evaluates what the program
//! took from user data and memory, lays the lanes out by the store addresses (a dense mixed-radix layout of the thread ids and
//! workgroup ids of every axis), checks every access against its descriptor's range rule (RDNA2 ISA 8.1.5, Table 35) with exact
//! interval arithmetic over the lanes (an index that could wrap 32 bits is refused), and gives each destination dword the
//! expression of the source dword it holds (`Copied::source_of`).
//!
//! Sources: the AMD RDNA2 ISA (initial SGPR state of a compute shader: user data, then the workgroup ids of the enabled axes,
//! and VGPR0..2 the thread id in the group, by COMPUTE_PGM_RSRC2; `V_CMPX_*` writes EXEC; `S_AND_SAVEEXEC`; `S_CBRANCH_EXECZ`;
//! typed buffer loads and stores convert per the descriptor's format; 8.1 Range Checking, Table 35: reads out of range return 0
//! and writes are dropped) and the LLVM expansion above.
//!
//! Not covered, each a named refusal: a loop or any branch but the guard's, a scalar condition code, a float value, a
//! constant divisor whose multiplier and shift do not give the exact quotient (the compiler's fix-up form), a divisor the program
//! computes, a store address that is not a dense layout of the lanes, a 64-bit vector address, flat and scratch memory, LDS,
//! atomics, a partial last group, an index read from memory per lane.

use super::compute::GuestRange;
use crate::gpu::desc::Vsharp;
use rdna::{Enc, Ext, Inst};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

type Id = u32;
const UNK: Id = 0;

/// The 32-bit integer operations of the ISA a copy's address and guard may be made of.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Op {
    Add,
    Sub,
    Mul,
    MulHi,
    Shl,
    Shr,
    And,
    Or,
    Xor,
    Min,
    Max,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum CmpOp {
    Lt,
    Le,
    Gt,
    Ge,
}

/// The stages of the remainder and quotient expansion, in the order of its instructions (`d`: the divisor, `x`: the lane value).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Stage {
    /// `f32(d)`, `rcp_iflag`, `* 0x4F7FFFFE`, `u32(...)` (the same in every lane).
    Cvt,
    Rcp,
    Scaled,
    Z,
    /// `0 - d`, `z` read by lane 0, `(0 - d) * z`, `mulhi(that, z)`.
    Neg,
    Zs,
    M1,
    M2,
    /// `z + m2`.
    Rp,
    /// `mulhi(rp, x)` and, after `k` corrections, the quotient.
    Q,
    /// `q * d`.
    Qd,
    /// `x - q * d` after `k` corrections: k = 0 is the estimate, k = 2 is `x mod d`.
    R,
    /// `r - d` for the remainder after `k` corrections.
    Sub,
    /// VCC: `d <= r` for the remainder after `k` corrections.
    Cond,
    /// `q + 1` for the quotient after `k` corrections.
    Qp1,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Nd {
    Unknown,
    Const(u64),
    /// The word user SGPR `n` held at the start.
    User(u16),
    /// The 64-bit pointer in user SGPRs `n`, `n + 1`.
    User64(u16),
    /// A system SGPR after the user data: the workgroup id of the axis it is enabled for (decided by the dispatch's RSRC2).
    Sys(u16),
    /// The thread id in the group of an axis (VGPR0 to 2 at the start).
    Tid(u8),
    Bin(Op, Id, Id),
    /// Exact unsigned `x mod d` and `x div d`, `d` the same in every lane.
    Mod(Id, Id),
    Div(Id, Id),
    /// Fields of the V# in the four user SGPRs from `vs`.
    VBase(u16),
    VStride(u16),
    /// Address arithmetic in 64 bits, no wrap.
    Add64(Id, Id),
    Mul64(Id, Id),
    /// The dword of memory at an address the same in every lane, read by the CPU at the dispatch (a scalar load); the access rule.
    Rd(Id, u16),
    /// A dword a vector or scalar load read at an address; only a store's data uses it.
    Ld(Id, u16),
    St(Stage, Id, Id, u8),
    /// A comparison of two values, `a op b` (a lane mask).
    Cmp(CmpOp, Id, Id),
}

/// The range rule an access carries (RDNA2 ISA 8.1.5).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Req {
    None,
    /// A MUBUF access through the V# in user SGPRs from `vs`: `off` is the byte offset from the base (index * stride + offset),
    /// `inner` the offset inside a record (the offset VGPR and the instruction offset); `dwords` the payload; `idx` whether an
    /// index VGPR is used; `typed` a `buffer_*_format_*` access (the descriptor's format converts).
    Buf { vs: u16, off: Id, inner: Id, dwords: u8, idx: bool, typed: bool },
    /// A scalar buffer load of `dwords` dwords at the byte offset `off` of the V# from `vs`.
    SBuf { vs: u16, off: u32, dwords: u8 },
}

/// One store of the program: the address of its first dword, its range rule, and the load each of its dwords holds.
#[derive(Clone, Debug, PartialEq, Eq)]
struct StoreRec {
    addr: Id,
    req: Req,
    data: Vec<Id>,
}

/// What the program does (see the module comment): the expressions of its guards and stores, over its own node table.
#[derive(Clone, Debug)]
pub struct CopyShape {
    nodes: Arc<[Nd]>,
    /// Per node: whether it reaches a thread id or a workgroup id (its value differs between lanes).
    dep: Arc<[bool]>,
    reqs: Arc<[Req]>,
    /// The lane masks (`Cmp` nodes) the lanes that store satisfy, all of them.
    guards: Vec<Id>,
    stores: Vec<StoreRec>,
}

/// The program's refusals: what stopped the proof, and the form of the instruction (when one did).
pub mod proof_why {
    pub const BRANCH: &str = "copy_proof_branch_or_unlisted_scalar_op";
    pub const UNLISTED: &str = "copy_proof_instruction_without_rule";
    pub const NO_STORE: &str = "copy_proof_no_store";
    pub const STORE_FORM: &str = "copy_proof_store_form";
    pub const LOAD_FORM: &str = "copy_proof_load_form";
    pub const STORE_DATA: &str = "copy_proof_store_data_not_loaded";
    pub const STORE_ADDR: &str = "copy_proof_store_address_unknown";
    pub const LOAD_ADDR: &str = "copy_proof_load_address_unknown";
    pub const DESC: &str = "copy_proof_descriptor_not_user_data";
    pub const MODIFIERS: &str = "copy_proof_instruction_modifiers";
    pub const GUARD: &str = "copy_proof_guard_form";
    pub const AFTER_GUARD: &str = "copy_proof_work_after_the_guard_ends";
    pub const CBUF: &str = "copy_proof_scalar_load_form";
    pub const MEMORY_AFTER_STORE: &str = "copy_proof_load_after_store";
}
use proof_why as pw;

/// A refusal's name with the instruction form appended (`why:form`). Interned: a proof runs once per distinct program.
fn named(why: &'static str, form: &str) -> &'static str {
    static NAMES: OnceLock<Mutex<HashMap<String, &'static str>>> = OnceLock::new();
    let key = format!("{why}:{form}");
    let mut m = NAMES.get_or_init(Default::default).lock().unwrap();
    if let Some(n) = m.get(&key) {
        return n;
    }
    let leaked: &'static str = Box::leak(key.clone().into_boxed_str());
    m.insert(key, leaked);
    leaked
}

/// `0x4F7FFFFE` is 2^32 - 512 as an f32, the scale of the reciprocal in the remainder expansion.
const RCP_SCALE: u32 = 0x4F7F_FFFE;

struct Build {
    nodes: Vec<Nd>,
    dep: Vec<bool>,
    map: HashMap<Nd, Id>,
    reqs: Vec<Req>,
}

impl Build {
    fn new() -> Build {
        let mut b = Build { nodes: Vec::new(), dep: Vec::new(), map: HashMap::new(), reqs: Vec::new() };
        b.nodes.push(Nd::Unknown);
        b.dep.push(false);
        b
    }

    fn mk(&mut self, n: Nd) -> Id {
        if n == Nd::Unknown {
            return UNK;
        }
        if let Some(&i) = self.map.get(&n) {
            return i;
        }
        let d = |b: &Build, i: Id| b.dep[i as usize];
        let dep = match n {
            Nd::Tid(_) | Nd::Sys(_) => true,
            Nd::Bin(_, a, c) | Nd::Add64(a, c) | Nd::Mul64(a, c) | Nd::Mod(a, c) | Nd::Div(a, c) | Nd::Cmp(_, a, c) => d(self, a) || d(self, c),
            Nd::Ld(a, _) => d(self, a),
            Nd::St(_, a, c, _) => d(self, a) || d(self, c),
            _ => false,
        };
        let id = self.nodes.len() as Id;
        self.nodes.push(n);
        self.dep.push(dep);
        self.map.insert(n, id);
        id
    }

    fn req(&mut self, r: Req) -> u16 {
        if let Some(p) = self.reqs.iter().position(|&x| x == r) {
            return p as u16;
        }
        self.reqs.push(r);
        (self.reqs.len() - 1) as u16
    }

    fn konst(&mut self, c: u64) -> Id {
        self.mk(Nd::Const(c))
    }

    fn c(&self, i: Id) -> Option<u64> {
        match self.nodes[i as usize] {
            Nd::Const(c) => Some(c),
            _ => None,
        }
    }

    /// A value as an operand of an integer instruction: a loaded dword the CPU reads at one address in every lane is read at the
    /// dispatch; a stage that is a finished remainder or quotient is that; any other stage or a per-lane load is unknown.
    fn arith(&mut self, i: Id) -> Id {
        match self.nodes[i as usize] {
            Nd::Ld(a, r) if !self.dep[a as usize] => self.mk(Nd::Rd(a, r)),
            Nd::Ld(..) => UNK,
            Nd::St(Stage::R, d, x, 2) => self.mk(Nd::Mod(x, d)),
            Nd::St(Stage::Q, d, x, 2) => self.mk(Nd::Div(x, d)),
            Nd::St(Stage::Neg, d, _, _) => {
                let z = self.konst(0);
                self.bin(Op::Sub, z, d)
            }
            Nd::St(..) | Nd::Cmp(..) => UNK,
            _ => i,
        }
    }

    fn bin(&mut self, op: Op, a: Id, b: Id) -> Id {
        let (a, b) = (self.arith(a), self.arith(b));
        if a == UNK || b == UNK {
            return UNK;
        }
        if let (Some(x), Some(y)) = (self.c(a), self.c(b)) {
            return self.konst(u64::from(alu(op, x as u32, y as u32)));
        }
        // The division by a constant the compiler emits as a multiply by a reciprocal and a shift (see `magic_divisor`), and the
        // remainder made from it.
        match op {
            Op::MulHi => {
                let (x, m) = if let Some(m) = self.c(b) { (a, m) } else if let Some(m) = self.c(a) { (b, m) } else { (UNK, 0) };
                if x != UNK {
                    if let Some(d) = magic_divisor(m, 0) {
                        let d = self.konst(d);
                        return self.mk(Nd::Div(x, d));
                    }
                }
            }
            Op::Shr => {
                if let (Nd::Bin(Op::MulHi, p, q), Some(sh)) = (self.nodes[a as usize], self.c(b)) {
                    let (x, m) = if let Some(m) = self.c(q) { (p, m) } else if let Some(m) = self.c(p) { (q, m) } else { (UNK, 0) };
                    if let (true, Some(d)) = (x != UNK && (1..32).contains(&sh), magic_divisor(m, sh as u32)) {
                        let d = self.konst(d);
                        return self.mk(Nd::Div(x, d));
                    }
                }
            }
            Op::Sub => {
                // `x - (x div d) * d` is `x mod d`.
                if let Nd::Bin(Op::Mul, p, q) = self.nodes[b as usize] {
                    for (qt, dv) in [(p, q), (q, p)] {
                        if let Nd::Div(x, d) = self.nodes[qt as usize] {
                            if x == a && d == dv {
                                return self.mk(Nd::Mod(a, d));
                            }
                        }
                    }
                }
            }
            _ => {}
        }
        match (op, self.c(a), self.c(b)) {
            (Op::Add | Op::Or | Op::Xor, Some(0), _) => b,
            (Op::Add | Op::Sub | Op::Or | Op::Xor | Op::Shl | Op::Shr, _, Some(0)) => a,
            (Op::Mul, Some(1), _) => b,
            (Op::Mul, _, Some(1)) => a,
            _ => self.mk(Nd::Bin(op, a, b)),
        }
    }
}

/// The divisor `d` for which `mulhi(x, m) >> s` is `x / d` for every 32-bit `x`, when there is one. With `m * d = 2^(32 + s) + e`
/// and `0 <= e <= 2^s`: write `x = q d + r`, `0 <= r < d`; then `x m / 2^(32 + s) = x / d + x e / (d 2^(32 + s))`, whose
/// second term is under `1 / d` (as `x < 2^32` and `e <= 2^s`) and whose first is `q + r / d <= q + (d - 1) / d`, so the sum is
/// under `q + 1` and at least `q`: the floor is `q`. `d` is the least integer with `m d >= 2^(32 + s)`. A pair for which the
/// compiler adds a fix-up (a multiplier of more than 32 bits) fails the test and is not recognised.
fn magic_divisor(m: u64, s: u32) -> Option<u64> {
    if m == 0 || m > u64::from(u32::MAX) || s > 31 {
        return None;
    }
    let two = 1u128 << (32 + s);
    let d = two.div_ceil(u128::from(m));
    if !(2..=u128::from(u32::MAX)).contains(&d) {
        return None;
    }
    (u128::from(m) * d - two <= 1u128 << s).then_some(d as u64)
}

/// The exact 32-bit result of an ISA integer operation (shift counts use their low five bits).
fn alu(op: Op, a: u32, b: u32) -> u32 {
    match op {
        Op::Add => a.wrapping_add(b),
        Op::Sub => a.wrapping_sub(b),
        Op::Mul => a.wrapping_mul(b),
        Op::MulHi => ((u64::from(a) * u64::from(b)) >> 32) as u32,
        Op::Shl => a << (b & 31),
        Op::Shr => a >> (b & 31),
        Op::And => a & b,
        Op::Or => a | b,
        Op::Xor => a ^ b,
        Op::Min => a.min(b),
        Op::Max => a.max(b),
    }
}

// Bind each native step to its replay input before running the predicate.
macro_rules! copy_seal {
    ($trace:expr, $row:expr, $predicate:literal, $operand:expr, $decide:ident($($arg:expr),* $(,)?)) => {{
        if let Some(mut evaluation) = $trace.copy_evaluation($row, $predicate, $operand) {
            let result = $decide($($arg,)* &mut evaluation);
            adopt_copy_step(&mut evaluation, result)
        } else {
            $decide($($arg,)* &mut Evaluation::off())
        }
    }};
}

// Preserve the original first refusal while sharing the native refusal
// arm of a recursive operand decision.
macro_rules! require_operand {
    ($arm:lifetime, $result:expr) => {
        match $result {
            Ok(value) => value,
            Err(reason) => break $arm reason,
        }
    };
}

#[inline(always)]
fn adopt_copy_step<P: EvaluationPolicy, T>(evaluation: &mut Evaluation<'_, P>, result: T) -> T {
    rdna::consume_decision!(P, evaluation, "wifcomp.copy.step.use", result)
}

/// The proof for a decoded program run with `user_sgprs` words of user data.
pub fn prove(insts: &[Inst], user_sgprs: u16) -> Result<CopyShape, &'static str> {
    prove_with(insts, user_sgprs, &mut ProofTrace::<false>(None))
}

pub(super) fn prove_with<const WHAT_IF: bool>(
    insts: &[Inst], user_sgprs: u16, proof: &mut ProofTrace<'_, WHAT_IF>,
) -> Result<CopyShape, &'static str> {
    prove_program(insts, user_sgprs, proof, &mut Trace::<false>::new(None, At {
        queue: 0, submit: 0, seq: 0, packet: 0,
    }))
}

/// Analyse the exact decoded program for forwarding, with a replay batch.
pub(super) fn prove_recorded(
    insts: &[Inst], user_sgprs: u16, seal: &mut Trace<'_, false, true>,
) -> Result<CopyShape, &'static str> {
    prove_program(insts, user_sgprs, &mut ProofTrace::<false>(None), seal)
}

fn prove_program<const WHAT_IF: bool, const COPY_SEAL: bool>(
    insts: &[Inst], user_sgprs: u16, proof: &mut ProofTrace<'_, WHAT_IF>,
    seal: &mut Trace<'_, false, COPY_SEAL>,
) -> Result<CopyShape, &'static str> {
    let mut b = Build::new();
    let mut sgpr = vec![UNK; 128];
    for n in 0..106u16 {
        sgpr[n as usize] = if n < user_sgprs { b.mk(Nd::User(n)) } else { b.mk(Nd::Sys(n)) };
    }
    let mut vgpr = vec![UNK; 256];
    for a in 0..3u8 {
        vgpr[a as usize] = b.mk(Nd::Tid(a));
    }
    let mut guards: Vec<Id> = Vec::new();
    // The instruction (by pc) a taken `s_cbranch_execz` lands on, and the saved exec the guard's `s_and_saveexec` wrote.
    let mut branch_to: Option<u32> = None;
    let mut saved_exec: Option<u16> = None;
    let mut after = false;
    let mut stores: Vec<StoreRec> = Vec::new();
    let mut loaded = false;
    let mut ended = false;
    for i in insts {
        let accepted = copy_seal!(seal, COPY_PROGRAM_END, "wifcomp.copy.program.before_end", u64::from(i.pc), decide_program_before_end(ended));
        if !proof.check_origin::<true>(Check::CopyProgEnd, i.pc, 0, accepted, pw::BRANCH) {
            return Err(pw::BRANCH);
        }
        let opcode = copy_seal!(seal, COPY_PROGRAM_OPCODE, "wifcomp.copy.program.opcode", u64::from(i.pc), decide_program_opcode(i));
        let name = proof.capture_origin::<true, _>(Check::CopyProgDecode, i.pc, 0, opcode)?;
        let form = |why: &'static str| named(why, name);
        if branch_to == Some(i.pc) {
            after = true;
        }
        // The raw operand of a scalar or vector source: sgpr, inline constant, literal, vgpr.
        let raw = |code: u16, b: &mut Build, sgpr: &[Id], vgpr: &[Id]| -> Id {
            match code {
                0..=124 => sgpr[code as usize],
                128..=192 => b.konst(u64::from(code - 128)),
                193..=208 => b.konst(u64::from((-((code - 192) as i32)) as u32)),
                rdna::OP_LITERAL => i.lit.map_or(UNK, |l| b.konst(u64::from(l))),
                c if c >= rdna::OP_VGPR0 => vgpr[(c - rdna::OP_VGPR0) as usize],
                _ => UNK,
            }
        };
        // After the guard's branch target only the exec restore and the end may run.
        if after && !matches!((i.enc, name), (Enc::Sopp, "s_endpgm" | "s_nop" | "s_waitcnt") | (Enc::Sopk, "s_waitcnt_vscnt" | "s_waitcnt_vmcnt")) {
            let accepted = copy_seal!(seal, COPY_PROGRAM_BRANCH, "wifcomp.copy.program.exec_restore", u64::from(i.pc), decide_program_exec_restore(i, name, saved_exec));
            if !proof.check_origin::<true>(Check::CopyProgBranch, i.pc, 0, accepted, pw::AFTER_GUARD) {
                return Err(form(pw::AFTER_GUARD));
            }
            continue;
        }
        match (i.enc, name) {
            (Enc::Sopp, "s_endpgm") => ended = true,
            (Enc::Sopp, "s_nop" | "s_waitcnt" | "s_inst_prefetch" | "s_clause") | (Enc::Sopk, "s_waitcnt_vscnt" | "s_waitcnt_vmcnt") => {}
            // The lanes the guard turned off skip to the end of the program (RDNA2 ISA: S_CBRANCH_EXECZ branches when EXEC is zero).
            (Enc::Sopp, _) => {
                let target = copy_seal!(seal, COPY_PROGRAM_BRANCH, "wifcomp.copy.program.branch_target", u64::from(i.pc), decide_program_branch_target(i, name, || form(pw::BRANCH)));
                let part = if name == "s_cbranch_execz" { 1 } else { 3 };
                let to = proof.capture_origin::<true, _>(Check::CopyProgBranch, i.pc, part, target)?;
                let accepted = copy_seal!(seal, COPY_PROGRAM_BRANCH, "wifcomp.copy.program.branch_guard", u64::from(i.pc), decide_program_branch_guard(!guards.is_empty(), branch_to, to, i.pc));
                if !proof.check_origin::<true>(Check::CopyProgBranch, i.pc, 2, accepted, pw::BRANCH) {
                    return Err(form(pw::BRANCH));
                }
                branch_to = Some(to);
            }
            (Enc::Sop1 | Enc::Sop2 | Enc::Sopk, _) => {
                let s0 = raw(i.ssrc0(), &mut b, &sgpr, &vgpr);
                let s1 = raw(i.ssrc1(), &mut b, &sgpr, &vgpr);
                let d = i.sdst() as usize;
                // A scalar op that writes EXEC changes the lanes that run in a way this proof does not follow (the guard's own
                // `s_and_saveexec` is the one rule for it; the restore after the branch is allowed above).
                let accepted = copy_seal!(seal, COPY_PROGRAM_SCALAR, "wifcomp.copy.program.scalar_exec", u64::from(i.pc), decide_program_scalar_exec(d, name));
                if !proof.check_origin::<true>(Check::CopyProgScalar, i.pc, 0, accepted, pw::GUARD) {
                    return Err(form(pw::GUARD));
                }
                let operation = copy_seal!(seal, COPY_PROGRAM_SCALAR, "wifcomp.copy.program.scalar_instruction",
                    u64::from(i.pc), decide_program_scalar_instruction(i, name, &mut b, &mut sgpr, d, s0, s1));
                if let Some(vcc) = proof.capture_origin::<true, _>(Check::CopyProgScalar, i.pc, 1, operation)? {
                    // EXEC := EXEC & VCC: the lanes the compare left on.
                    let accepted = copy_seal!(seal, COPY_PROGRAM_GUARD, "wifcomp.copy.program.saveexec",
                        u64::from(i.pc), decide_program_saveexec(i, &b, vcc));
                    if !proof.check_origin::<true>(Check::CopyProgGuard, i.pc, 0, accepted, pw::GUARD) {
                        return Err(form(pw::GUARD));
                    }
                    guards.push(vcc);
                    saved_exec = Some(i.sdst());
                    if d < 126 {
                        sgpr[d] = UNK;
                    }
                }
            }
            (Enc::Smem, n) if n.starts_with("s_load_dword") || n.starts_with("s_buffer_load_dword") => {
                let buffer = n.starts_with("s_buffer");
                let width = copy_seal!(seal, COPY_PROGRAM_SCALAR_LOAD, "wifcomp.copy.program.smem_width", u64::from(i.pc), decide_program_smem_width(n, || form(pw::CBUF)));
                let words = proof.capture_origin::<true, _>(Check::CopyProgScalarLoad, i.pc, 0, width)?;
                let at = i.smem_sbase();
                let accepted = copy_seal!(seal, COPY_PROGRAM_SCALAR_LOAD, "wifcomp.copy.program.smem_offset", u64::from(i.pc), decide_program_smem_offset(i));
                if !proof.check_origin::<true>(Check::CopyProgScalarLoad, i.pc, 1, accepted, pw::CBUF) {
                    return Err(form(pw::CBUF));
                }
                let (base, req) = if buffer {
                    let accepted = copy_seal!(seal, COPY_PROGRAM_SCALAR_LOAD, "wifcomp.copy.program.smem_descriptor", u64::from(i.pc), decide_program_smem_descriptor(&mut b, &sgpr, at));
                    if !proof.check_origin::<true>(Check::CopyProgScalarLoad, i.pc, 2, accepted, pw::CBUF) {
                        return Err(form(pw::CBUF));
                    }
                    let base = b.mk(Nd::VBase(at));
                    let r = b.req(Req::SBuf { vs: at, off: i.smem_offset() as u32, dwords: words as u8 });
                    (base, r)
                } else {
                    let (lo, hi) = (b.mk(Nd::User(at)), b.mk(Nd::User(at + 1)));
                    let accepted = copy_seal!(seal, COPY_PROGRAM_SCALAR_LOAD, "wifcomp.copy.program.smem_base", u64::from(i.pc), decide_program_smem_base(&sgpr, at, lo, hi));
                    if !proof.check_origin::<true>(Check::CopyProgScalarLoad, i.pc, 3, accepted, pw::CBUF) {
                        return Err(form(pw::CBUF));
                    }
                    (b.mk(Nd::User64(at)), b.req(Req::None))
                };
                let d = i.sdst() as usize;
                let accepted = copy_seal!(seal, COPY_PROGRAM_SCALAR_LOAD, "wifcomp.copy.program.smem_destination", u64::from(i.pc), decide_program_smem_destination(d, words));
                if !proof.check_origin::<true>(Check::CopyProgScalarLoad, i.pc, 4, accepted, pw::CBUF) {
                    return Err(form(pw::CBUF));
                }
                for k in 0..words {
                    let off = b.konst(u64::from(i.smem_offset() as u32) + 4 * u64::from(k));
                    let a = b.mk(Nd::Add64(base, off));
                    sgpr[d + k as usize] = b.mk(Nd::Ld(a, req));
                }
                loaded = true;
            }
            (Enc::Vopc, _) | (Enc::Vop3, "v_cmp_lt_u32" | "v_cmp_le_u32" | "v_cmp_gt_u32" | "v_cmp_ge_u32") if name.starts_with("v_cmp") => {
                let accepted = copy_seal!(seal, COPY_PROGRAM_MODIFIERS, "wifcomp.copy.program.compare_modifiers", u64::from(i.pc), decide_program_compare_modifiers(i));
                if !proof.check_origin::<true>(Check::CopyProgMod, i.pc, 0, accepted, pw::MODIFIERS) {
                    return Err(form(pw::MODIFIERS));
                }
                let accepted = copy_seal!(seal, COPY_PROGRAM_GUARD, "wifcomp.copy.program.compare_destination", u64::from(i.pc), decide_program_compare_destination(i));
                if !proof.check_origin::<true>(Check::CopyProgGuard, i.pc, 1, accepted, pw::GUARD) {
                    return Err(form(pw::GUARD));
                }
                let (a, c) = (raw(i.src(0), &mut b, &sgpr, &vgpr), raw(i.src(1), &mut b, &sgpr, &vgpr));
                let exec = name.starts_with("v_cmpx");
                let compare = copy_seal!(seal, COPY_PROGRAM_GUARD, "wifcomp.copy.program.compare_opcode", u64::from(i.pc), decide_program_compare_opcode(name, || form(pw::GUARD)));
                let op = proof.capture_origin::<true, _>(Check::CopyProgGuard, i.pc, 2, compare)?;
                // `d <= r` of the remainder expansion is a stage of it, not a lane mask.
                let stage = match (op, b.nodes[a as usize], b.nodes[c as usize]) {
                    (CmpOp::Le, d, Nd::St(Stage::R, e, x, k)) if k < 2 && !exec && b.arith(a) == e && d != Nd::Unknown => Some(b.mk(Nd::St(Stage::Cond, e, x, k))),
                    _ => None,
                };
                // VCC (SGPRs 106 and 107) is written by the compare: the mask in VCC_LO, nothing known in VCC_HI.
                if let Some(s) = stage {
                    sgpr[106] = s;
                    sgpr[107] = UNK;
                } else {
                    let (a, c) = (b.arith(a), b.arith(c));
                    let m = if a == UNK || c == UNK { UNK } else { b.mk(Nd::Cmp(op, a, c)) };
                    if exec {
                        let accepted = copy_seal!(seal, COPY_PROGRAM_GUARD, "wifcomp.copy.program.cmpx_prefix", u64::from(i.pc), decide_program_cmpx_prefix(&b, m));
                        if !proof.check_origin::<true>(Check::CopyProgGuard, i.pc, 3, accepted, pw::GUARD) {
                            return Err(form(pw::GUARD));
                        }
                        guards.push(m);
                    } else {
                        sgpr[106] = m;
                        sgpr[107] = UNK;
                    }
                }
            }
            (Enc::Vop1 | Enc::Vop2 | Enc::Vop3, _) => {
                let accepted = copy_seal!(seal, COPY_PROGRAM_MODIFIERS, "wifcomp.copy.program.vector_modifiers", u64::from(i.pc), decide_program_vector_modifiers(i));
                if !proof.check_origin::<true>(Check::CopyProgMod, i.pc, 1, accepted, pw::MODIFIERS) {
                    return Err(form(pw::MODIFIERS));
                }
                let sources = [raw(i.src(0), &mut b, &sgpr, &vgpr), raw(i.src(1), &mut b, &sgpr, &vgpr),
                    if i.enc == Enc::Vop3 { raw(i.src(2), &mut b, &sgpr, &vgpr) } else { UNK }];
                let operation = copy_seal!(seal, COPY_PROGRAM_VECTOR, "wifcomp.copy.program.vector_instruction",
                    u64::from(i.pc), decide_program_vector_instruction(i, name, &mut b, sources, sgpr[106]));
                let v = proof.capture_origin::<true, _>(Check::CopyProgVector, i.pc, 0, operation)?;
                if WHAT_IF {
                    proof.copy_selector(Check::CopyProgVector, i.pc, v != UNK, "copy_vector_value_known");
                }
                let d = i.vdst() as usize;
                if name == "v_readfirstlane_b32" {
                    if d < 126 {
                        sgpr[d] = v;
                    }
                } else {
                    vgpr[d.min(255)] = v;
                }
            }
            (Enc::Mubuf, n) if n.starts_with("buffer_load_") || n.starts_with("buffer_store_") => {
                let store = n.starts_with("buffer_store");
                let kind = &n[if store { "buffer_store_".len() } else { "buffer_load_".len() }..];
                let width = copy_seal!(seal, COPY_PROGRAM_MEMORY, "wifcomp.copy.program.mubuf_width", u64::from(i.pc), decide_program_mubuf_width(kind, || form(if store { pw::STORE_FORM } else { pw::LOAD_FORM })));
                let (dwords, typed) = proof.capture_origin::<true, _>(Check::CopyProgMemory, i.pc, 0, width)?;
                let why = if store { pw::STORE_FORM } else { pw::LOAD_FORM };
                let address_reason = if store { pw::STORE_ADDR } else { pw::LOAD_ADDR };
                // No LDS destination, no texture-fail dword, no scalar offset (the range rule then reduces NumRecords by it).
                let accepted = copy_seal!(seal, COPY_PROGRAM_MEMORY, "wifcomp.copy.program.mubuf_flags", u64::from(i.pc), decide_program_mubuf_flags(i));
                if !proof.check_origin::<true>(Check::CopyProgMemory, i.pc, 1, accepted, why) {
                    return Err(form(why));
                }
                let vs = i.buf_srsrc();
                let accepted = copy_seal!(seal, COPY_PROGRAM_MEMORY, "wifcomp.copy.program.mubuf_descriptor", u64::from(i.pc), decide_program_mubuf_descriptor(&mut b, &sgpr, vs));
                if !proof.check_origin::<true>(Check::CopyProgMemory, i.pc, 2, accepted, pw::DESC) {
                    return Err(form(pw::DESC));
                }
                let (idx_en, off_en) = (i.buf_idxen(), i.buf_offen());
                let va = i.buf_vaddr();
                let vreg = |k: u16| vgpr.get((va + k) as usize).copied().unwrap_or(UNK);
                let (idx, voff) = match (idx_en, off_en) {
                    (true, true) => (vreg(0), vreg(1)),
                    (true, false) => (vreg(0), UNK),
                    (false, true) => (UNK, vreg(0)),
                    (false, false) => (UNK, UNK),
                };
                let (idx, voff) = (if idx_en { b.arith(idx) } else { UNK }, if off_en { b.arith(voff) } else { UNK });
                let accepted = copy_seal!(seal, COPY_PROGRAM_MEMORY, "wifcomp.copy.program.mubuf_address", u64::from(i.pc), decide_program_mubuf_address(idx_en, off_en, idx, voff));
                if !proof.check_origin::<true>(Check::CopyProgMemory, i.pc, 3, accepted, address_reason) {
                    return Err(form(if store { pw::STORE_ADDR } else { pw::LOAD_ADDR }));
                }
                let inst_off = b.konst(u64::from(i.buf_offset()));
                let inner = if off_en { b.bin(Op::Add, voff, inst_off) } else { inst_off };
                let stride = b.mk(Nd::VStride(vs));
                let off = if idx_en {
                    let m = b.mk(Nd::Mul64(idx, stride));
                    b.mk(Nd::Add64(m, inner))
                } else {
                    inner
                };
                let base = b.mk(Nd::VBase(vs));
                let addr = b.mk(Nd::Add64(base, off));
                let req = Req::Buf { vs, off, inner, dwords, idx: idx_en, typed };
                memory_op(&mut b, &mut vgpr, i, store, dwords, addr, req, &mut stores, &mut loaded, proof, seal)?;
            }
            (Enc::Global, n) if n.starts_with("global_load_dword") || n.starts_with("global_store_dword") => {
                let store = n.starts_with("global_store");
                let width = copy_seal!(seal, COPY_PROGRAM_MEMORY, "wifcomp.copy.program.global_width", u64::from(i.pc), decide_program_global_width(n, || form(if store { pw::STORE_FORM } else { pw::LOAD_FORM })));
                let dwords = proof.capture_origin::<true, _>(Check::CopyProgMemory, i.pc, 4, width)?;
                let why = if store { pw::STORE_FORM } else { pw::LOAD_FORM };
                let address_reason = if store { pw::STORE_ADDR } else { pw::LOAD_ADDR };
                // A scalar base (a user pointer) and a 32-bit offset VGPR; an address held in a VGPR pair is not followed.
                let sa = i.flat_saddr();
                let accepted = copy_seal!(seal, COPY_PROGRAM_MEMORY, "wifcomp.copy.program.global_base", u64::from(i.pc), decide_program_global_base(&mut b, &sgpr, sa));
                if !proof.check_origin::<true>(Check::CopyProgMemory, i.pc, 5, accepted, why) {
                    return Err(form(why));
                }
                let voff = {
                    let v = vgpr[i.flat_addr() as usize];
                    b.arith(v)
                };
                let accepted = copy_seal!(seal, COPY_PROGRAM_MEMORY, "wifcomp.copy.program.global_address", u64::from(i.pc), decide_program_global_address(voff));
                if !proof.check_origin::<true>(Check::CopyProgMemory, i.pc, 6, accepted, address_reason) {
                    return Err(form(if store { pw::STORE_ADDR } else { pw::LOAD_ADDR }));
                }
                let base = b.mk(Nd::User64(sa));
                let immediate = copy_seal!(seal, COPY_PROGRAM_MEMORY, "wifcomp.copy.program.global_immediate", u64::from(i.pc), decide_program_global_immediate(i, || form(why)));
                let imm = proof.capture_origin::<true, _>(Check::CopyProgMemory, i.pc, 7, immediate)?;
                let o = b.konst(imm);
                let a = b.mk(Nd::Add64(base, voff));
                let addr = b.mk(Nd::Add64(a, o));
                memory_op(&mut b, &mut vgpr, i, store, dwords, addr, Req::None, &mut stores, &mut loaded, proof, seal)?;
            }
            _ => return proof.capture_origin::<true, _>(Check::CopyProgDecode, i.pc, 1, Err(form(pw::UNLISTED))),
        }
        proof.check_origin::<true>(Check::CopyProgDecode, i.pc, 1, true, pw::UNLISTED);
    }
    let accepted = copy_seal!(seal, COPY_PROGRAM_END, "wifcomp.copy.program.ended", u64::from(u32::MAX), decide_program_ended(ended));
    if !proof.check_origin::<true>(Check::CopyProgEnd, u32::MAX, 1, accepted, pw::BRANCH) {
        return Err(pw::BRANCH);
    }
    let accepted = copy_seal!(seal, COPY_PROGRAM_STORES, "wifcomp.copy.program.stores", u64::from(u32::MAX), decide_program_stores(&stores));
    if !proof.check_origin::<true>(Check::CopyProgStores, u32::MAX, 0, accepted, pw::NO_STORE) {
        return Err(pw::NO_STORE);
    }
    Ok(CopyShape { nodes: b.nodes.into(), dep: b.dep.into(), reqs: b.reqs.into(), guards, stores })
}

const COPY_PROGRAM_END: RowKey<'static> = copy_site("copyproof.rs::prove", "dispatch.proof.copy.program.end", "identified decoded copy program");
const COPY_PROGRAM_BRANCH: RowKey<'static> = copy_site("copyproof.rs::prove", "dispatch.proof.copy.program.branch", "branch target or execution after the guard");
const COPY_PROGRAM_SCALAR: RowKey<'static> = copy_site("copyproof.rs::prove", "dispatch.proof.copy.program.scalar", "scalar operation in the copy analysis");
const COPY_PROGRAM_GUARD: RowKey<'static> = copy_site("copyproof.rs::prove", "dispatch.proof.copy.program.guard", "VCC or EXEC update parsed");
const COPY_PROGRAM_SCALAR_LOAD: RowKey<'static> = copy_site("copyproof.rs::prove", "dispatch.proof.copy.program.scalar_load", "each scalar memory load");
const COPY_PROGRAM_MODIFIERS: RowKey<'static> = copy_site("copyproof.rs::prove", "dispatch.proof.copy.program.modifiers", "vector operation supports the plain form");
const COPY_PROGRAM_MEMORY: RowKey<'static> = copy_site("copyproof.rs::prove", "dispatch.proof.copy.program.memory", "MUBUF or GLOBAL operand form");
const COPY_PROGRAM_STORES: RowKey<'static> = copy_site("copyproof.rs::prove", "dispatch.proof.copy.program.stores", "copy program reached S_ENDPGM");
const COPY_PROGRAM_MEMORY_FLOW: RowKey<'static> = copy_site("copyproof.rs::memory_op", "dispatch.proof.copy.program.memory_flow", "each proved load or store");
const COPY_PROGRAM_OPCODE: RowKey<'static> = copy_site("copyproof.rs::prove", "dispatch.proof.copy.program.opcode", "each decoded instruction");
const COPY_PROGRAM_VECTOR: RowKey<'static> = copy_site("copyproof.rs::prove", "dispatch.proof.copy.program.vector", "vector operation in the copy analysis");

#[inline(always)]
fn plain_vop(i: &Inst) -> bool {
    i.ext == Ext::None
        && (i.enc != Enc::Vop3
            || (i.vop3_abs() == 0 && i.vop3_neg() == 0 && !i.vop3_clamp()
                && i.vop3_omod() == 0 && i.vop3_opsel() == 0))
}

#[inline(always)]
fn decide_program_before_end<P: EvaluationPolicy>(ended: bool, evaluation: &mut Evaluation<'_, P>) -> bool {
    if !ended {
        return rdna::decide!(P, evaluation, "wifcomp.copy.program.before_end.pass", true);
    }
    rdna::decide!(P, evaluation, "wifcomp.copy.program.before_end.fail", false)
}

#[inline(always)]
fn decide_program_exec_restore<P: EvaluationPolicy>(i: &Inst, name: &str, saved_exec: Option<u16>, evaluation: &mut Evaluation<'_, P>) -> bool {
    if matches!((i.enc, name), (Enc::Sop2, "s_or_b32" | "s_or_b64"))
        && matches!(i.sdst(), 126 | 127) && Some(i.ssrc1()) == saved_exec {
        return rdna::decide!(P, evaluation, "wifcomp.copy.program.exec_restore.pass", true);
    }
    rdna::decide!(P, evaluation, "wifcomp.copy.program.exec_restore.fail", false)
}

#[inline(always)]
fn decide_program_branch_guard<P: EvaluationPolicy>(has_guard: bool, branch_to: Option<u32>, target: u32, pc: u32, evaluation: &mut Evaluation<'_, P>) -> bool {
    if has_guard && branch_to.is_none() && target > pc {
        return rdna::decide!(P, evaluation, "wifcomp.copy.program.branch_guard.pass", true);
    }
    rdna::decide!(P, evaluation, "wifcomp.copy.program.branch_guard.fail", false)
}

#[inline(always)]
fn decide_program_scalar_exec<P: EvaluationPolicy>(dest: usize, name: &str, evaluation: &mut Evaluation<'_, P>) -> bool {
    if !matches!(dest, 126 | 127) || matches!(name, "s_and_saveexec_b32" | "s_and_saveexec_b64") {
        return rdna::decide!(P, evaluation, "wifcomp.copy.program.scalar_exec.pass", true);
    }
    rdna::decide!(P, evaluation, "wifcomp.copy.program.scalar_exec.fail", false)
}

#[inline(always)]
fn decide_program_saveexec<P: EvaluationPolicy>(i: &Inst, b: &Build, vcc: Id, evaluation: &mut Evaluation<'_, P>) -> bool {
    if i.ssrc0() == rdna::OP_VCC_LO && matches!(b.nodes[vcc as usize], Nd::Cmp(..)) && prefix_cmp(b, vcc) {
        return rdna::decide!(P, evaluation, "wifcomp.copy.program.saveexec.pass", true);
    }
    rdna::decide!(P, evaluation, "wifcomp.copy.program.saveexec.fail", false)
}

#[inline(always)]
fn decide_program_smem_offset<P: EvaluationPolicy>(i: &Inst, evaluation: &mut Evaluation<'_, P>) -> bool {
    if i.smem_offset() >= 0 && matches!(i.smem_soffset(), 128 | rdna::OP_NULL) {
        return rdna::decide!(P, evaluation, "wifcomp.copy.program.smem_offset.pass", true);
    }
    rdna::decide!(P, evaluation, "wifcomp.copy.program.smem_offset.fail", false)
}

#[inline(always)]
fn decide_program_smem_descriptor<P: EvaluationPolicy>(b: &mut Build, sgpr: &[Id], at: u16, evaluation: &mut Evaluation<'_, P>) -> bool {
    if (0..4).all(|k| sgpr[at as usize + k] == b.mk(Nd::User(at + k as u16))) && at + 4 <= 106 {
        return rdna::decide!(P, evaluation, "wifcomp.copy.program.smem_descriptor.pass", true);
    }
    rdna::decide!(P, evaluation, "wifcomp.copy.program.smem_descriptor.fail", false)
}

#[inline(always)]
fn decide_program_smem_base<P: EvaluationPolicy>(sgpr: &[Id], at: u16, lo: Id, hi: Id, evaluation: &mut Evaluation<'_, P>) -> bool {
    if at + 2 <= 106 && sgpr[at as usize] == lo && sgpr[at as usize + 1] == hi {
        return rdna::decide!(P, evaluation, "wifcomp.copy.program.smem_base.pass", true);
    }
    rdna::decide!(P, evaluation, "wifcomp.copy.program.smem_base.fail", false)
}

#[inline(always)]
fn decide_program_smem_destination<P: EvaluationPolicy>(dest: usize, words: u16, evaluation: &mut Evaluation<'_, P>) -> bool {
    if dest + words as usize <= 124 {
        return rdna::decide!(P, evaluation, "wifcomp.copy.program.smem_destination.pass", true);
    }
    rdna::decide!(P, evaluation, "wifcomp.copy.program.smem_destination.fail", false)
}

#[inline(always)]
fn decide_program_compare_modifiers<P: EvaluationPolicy>(i: &Inst, evaluation: &mut Evaluation<'_, P>) -> bool {
    if plain_vop(i) {
        return rdna::decide!(P, evaluation, "wifcomp.copy.program.compare_modifiers.pass", true);
    }
    rdna::decide!(P, evaluation, "wifcomp.copy.program.compare_modifiers.fail", false)
}

#[inline(always)]
fn decide_program_compare_destination<P: EvaluationPolicy>(i: &Inst, evaluation: &mut Evaluation<'_, P>) -> bool {
    if i.enc != Enc::Vop3 || i.vop3_sdst() == rdna::OP_VCC_LO {
        return rdna::decide!(P, evaluation, "wifcomp.copy.program.compare_destination.pass", true);
    }
    rdna::decide!(P, evaluation, "wifcomp.copy.program.compare_destination.fail", false)
}

#[inline(always)]
fn decide_program_cmpx_prefix<P: EvaluationPolicy>(b: &Build, mask: Id, evaluation: &mut Evaluation<'_, P>) -> bool {
    if mask != UNK && prefix_cmp(b, mask) {
        return rdna::decide!(P, evaluation, "wifcomp.copy.program.cmpx_prefix.pass", true);
    }
    rdna::decide!(P, evaluation, "wifcomp.copy.program.cmpx_prefix.fail", false)
}

#[inline(always)]
fn decide_program_vector_modifiers<P: EvaluationPolicy>(i: &Inst, evaluation: &mut Evaluation<'_, P>) -> bool {
    if plain_vop(i) {
        return rdna::decide!(P, evaluation, "wifcomp.copy.program.vector_modifiers.pass", true);
    }
    rdna::decide!(P, evaluation, "wifcomp.copy.program.vector_modifiers.fail", false)
}

#[inline(always)]
fn decide_program_mubuf_flags<P: EvaluationPolicy>(i: &Inst, evaluation: &mut Evaluation<'_, P>) -> bool {
    if !bits1(i.w0, 16) && !bits1(i.w1, 23) && matches!(i.buf_soffset(), 128 | rdna::OP_NULL) {
        return rdna::decide!(P, evaluation, "wifcomp.copy.program.mubuf_flags.pass", true);
    }
    rdna::decide!(P, evaluation, "wifcomp.copy.program.mubuf_flags.fail", false)
}

#[inline(always)]
fn decide_program_mubuf_descriptor<P: EvaluationPolicy>(b: &mut Build, sgpr: &[Id], vs: u16, evaluation: &mut Evaluation<'_, P>) -> bool {
    if vs + 4 <= 106 && (0..4).all(|k| sgpr[vs as usize + k as usize] == b.mk(Nd::User(vs + k))) {
        return rdna::decide!(P, evaluation, "wifcomp.copy.program.mubuf_descriptor.pass", true);
    }
    rdna::decide!(P, evaluation, "wifcomp.copy.program.mubuf_descriptor.fail", false)
}

#[inline(always)]
fn decide_program_mubuf_address<P: EvaluationPolicy>(idx_en: bool, off_en: bool, idx: Id, voff: Id, evaluation: &mut Evaluation<'_, P>) -> bool {
    if (!idx_en || idx != UNK) && (!off_en || voff != UNK) {
        return rdna::decide!(P, evaluation, "wifcomp.copy.program.mubuf_address.pass", true);
    }
    rdna::decide!(P, evaluation, "wifcomp.copy.program.mubuf_address.fail", false)
}

#[inline(always)]
fn decide_program_global_base<P: EvaluationPolicy>(b: &mut Build, sgpr: &[Id], sa: u16, evaluation: &mut Evaluation<'_, P>) -> bool {
    if sa != 125 && sa + 2 <= 106 && (0..2).all(|k| sgpr[sa as usize + k as usize] == b.mk(Nd::User(sa + k))) {
        return rdna::decide!(P, evaluation, "wifcomp.copy.program.global_base.pass", true);
    }
    rdna::decide!(P, evaluation, "wifcomp.copy.program.global_base.fail", false)
}

#[inline(always)]
fn decide_program_global_address<P: EvaluationPolicy>(voff: Id, evaluation: &mut Evaluation<'_, P>) -> bool {
    if voff != UNK {
        return rdna::decide!(P, evaluation, "wifcomp.copy.program.global_address.pass", true);
    }
    rdna::decide!(P, evaluation, "wifcomp.copy.program.global_address.fail", false)
}

#[inline(always)]
fn decide_program_ended<P: EvaluationPolicy>(ended: bool, evaluation: &mut Evaluation<'_, P>) -> bool {
    if ended {
        return rdna::decide!(P, evaluation, "wifcomp.copy.program.ended.pass", true);
    }
    rdna::decide!(P, evaluation, "wifcomp.copy.program.ended.fail", false)
}

#[inline(always)]
fn decide_program_stores<P: EvaluationPolicy>(stores: &[StoreRec], evaluation: &mut Evaluation<'_, P>) -> bool {
    if !stores.is_empty() {
        return rdna::decide!(P, evaluation, "wifcomp.copy.program.stores.pass", true);
    }
    rdna::decide!(P, evaluation, "wifcomp.copy.program.stores.fail", false)
}

#[inline(always)]
fn decide_program_store_data<P: EvaluationPolicy>(nodes: &[Nd], value: Id, evaluation: &mut Evaluation<'_, P>) -> bool {
    if matches!(nodes[value as usize], Nd::Ld(..)) {
        return rdna::decide!(P, evaluation, "wifcomp.copy.program.store_data.pass", true);
    }
    rdna::decide!(P, evaluation, "wifcomp.copy.program.store_data.fail", false)
}

#[inline(always)]
fn decide_program_load_order<P: EvaluationPolicy>(stores: &[StoreRec], evaluation: &mut Evaluation<'_, P>) -> bool {
    if stores.is_empty() {
        return rdna::decide!(P, evaluation, "wifcomp.copy.program.load_order.pass", true);
    }
    rdna::decide!(P, evaluation, "wifcomp.copy.program.load_order.fail", false)
}

#[inline(always)]
fn decide_program_load_destination<P: EvaluationPolicy>(dest: usize, dwords: u8, evaluation: &mut Evaluation<'_, P>) -> bool {
    if dest + dwords as usize <= 256 {
        return rdna::decide!(P, evaluation, "wifcomp.copy.program.load_destination.pass", true);
    }
    rdna::decide!(P, evaluation, "wifcomp.copy.program.load_destination.fail", false)
}

#[inline(always)]
fn decide_program_opcode<P: EvaluationPolicy>(i: &Inst, evaluation: &mut Evaluation<'_, P>) -> Result<&'static str, &'static str> {
    match i.base_name().ok_or(pw::UNLISTED) {
        Ok(value) => rdna::decide!(P, evaluation, "wifcomp.copy.program.opcode.pass", Ok(value)),
        Err(reason) => rdna::decide!(P, evaluation, "wifcomp.copy.program.opcode.fail", Err(reason)),
    }
}

#[inline(always)]
fn decide_program_branch_target<P: EvaluationPolicy>(i: &Inst, name: &str, refusal: impl FnOnce() -> &'static str, evaluation: &mut Evaluation<'_, P>) -> Result<u32, &'static str> {
    match if name == "s_cbranch_execz" { i.branch_target().ok_or_else(refusal) } else { Err(refusal()) } {
        Ok(value) => rdna::decide!(P, evaluation, "wifcomp.copy.program.branch_target.pass", Ok(value)),
        Err(reason) => rdna::decide!(P, evaluation, "wifcomp.copy.program.branch_target.fail", Err(reason)),
    }
}

#[inline(always)]
fn decide_program_scalar_instruction<P: EvaluationPolicy>(
    i: &Inst, name: &str, b: &mut Build, sgpr: &mut [Id], d: usize, s0: Id, s1: Id,
    evaluation: &mut Evaluation<'_, P>,
) -> Result<Option<Id>, &'static str> {
    let set = |sgpr: &mut [Id], v: Id| {
        if d < 126 {
            sgpr[d] = v;
        }
    };
    match (i.enc, name) {
        (Enc::Sop1, "s_mov_b32") => set(sgpr, s0),
        (Enc::Sop1, "s_mov_b64") if d < 105 && i.ssrc0() < 105 => {
            let (lo, hi) = (sgpr[i.ssrc0() as usize], sgpr[i.ssrc0() as usize + 1]);
            sgpr[d] = lo;
            sgpr[d + 1] = hi;
        }
        (Enc::Sopk, "s_movk_i32") => {
            let v = b.konst(u64::from((i.simm16() as i16 as i32) as u32));
            set(sgpr, v)
        }
        (Enc::Sop1, "s_and_saveexec_b32" | "s_and_saveexec_b64") => {
            return rdna::decide!(P, evaluation, "wifcomp.copy.program.scalar_instruction.saveexec",
                Ok(Some(sgpr[106])));
        }
        (Enc::Sop2, "s_add_u32" | "s_add_i32") => {
            let v = b.bin(Op::Add, s0, s1);
            set(sgpr, v)
        }
        (Enc::Sop2, "s_sub_u32" | "s_sub_i32") => {
            // `0 - d` is the first stage of the unsigned division; read by anything else it is `0 - d`.
            let (a, c) = (b.arith(s0), b.arith(s1));
            let v = if b.c(a) == Some(0) && c != UNK && !b.dep[c as usize] && b.c(c).is_none() { b.mk(Nd::St(Stage::Neg, c, UNK, 0)) } else { b.bin(Op::Sub, s0, s1) };
            set(sgpr, v)
        }
        (Enc::Sop2, "s_mul_i32") => {
            let v = match (b.nodes[s0 as usize], b.nodes[s1 as usize]) {
                (Nd::St(Stage::Neg, d, _, _), Nd::St(Stage::Zs, e, _, _)) | (Nd::St(Stage::Zs, e, _, _), Nd::St(Stage::Neg, d, _, _)) if d == e => b.mk(Nd::St(Stage::M1, d, UNK, 0)),
                _ => b.bin(Op::Mul, s0, s1),
            };
            set(sgpr, v)
        }
        (Enc::Sop2, "s_mul_hi_u32") => {
            let v = match (b.nodes[s0 as usize], b.nodes[s1 as usize]) {
                (Nd::St(Stage::M1, d, _, _), Nd::St(Stage::Zs, e, _, _)) if d == e => b.mk(Nd::St(Stage::M2, d, UNK, 0)),
                _ => b.bin(Op::MulHi, s0, s1),
            };
            set(sgpr, v)
        }
        (Enc::Sop2, "s_lshl_b32") => {
            let v = b.bin(Op::Shl, s0, s1);
            set(sgpr, v)
        }
        (Enc::Sop2, "s_lshr_b32") => {
            let v = b.bin(Op::Shr, s0, s1);
            set(sgpr, v)
        }
        (Enc::Sop2, "s_and_b32") => {
            let v = b.bin(Op::And, s0, s1);
            set(sgpr, v)
        }
        (Enc::Sop2, "s_or_b32") => {
            let v = b.bin(Op::Or, s0, s1);
            set(sgpr, v)
        }
        (Enc::Sop2, "s_xor_b32") => {
            let v = b.bin(Op::Xor, s0, s1);
            set(sgpr, v)
        }
        (Enc::Sop2, "s_min_u32") => {
            let v = b.bin(Op::Min, s0, s1);
            set(sgpr, v)
        }
        (Enc::Sop2, "s_max_u32") => {
            let v = b.bin(Op::Max, s0, s1);
            set(sgpr, v)
        }
        (Enc::Sop2, "s_lshl1_add_u32" | "s_lshl2_add_u32" | "s_lshl3_add_u32" | "s_lshl4_add_u32") => {
            let k = b.konst(u64::from(name.as_bytes()[7] - b'0'));
            let sh = b.bin(Op::Shl, s0, k);
            let v = b.bin(Op::Add, sh, s1);
            set(sgpr, v)
        }
        // Any other scalar op whose result is written makes it unknown; an op with an effect this proof does not model
        // (a condition code a branch could read, a carry) has no rule.
        (Enc::Sop1 | Enc::Sop2 | Enc::Sopk, n) if is_plain_salu(n) => {
            if d < 126 {
                sgpr[d] = UNK;
            }
        }
        _ => return rdna::decide!(P, evaluation, "wifcomp.copy.program.scalar_instruction.fail",
            Err(named(pw::UNLISTED, name))),
    }
    rdna::decide!(P, evaluation, "wifcomp.copy.program.scalar_instruction.pass", Ok(None))
}

#[inline(always)]
fn decide_program_vector_instruction<P: EvaluationPolicy>(
    i: &Inst, name: &str, b: &mut Build, s: [Id; 3], vcc: Id, evaluation: &mut Evaluation<'_, P>,
) -> Result<Id, &'static str> {
    let n = |b: &Build, k: usize| b.nodes[s[k] as usize];
    let value = match name {
        "v_mov_b32" => s[0],
        "v_readfirstlane_b32" => match n(b, 0) {
            Nd::St(Stage::Z, d, _, _) => b.mk(Nd::St(Stage::Zs, d, UNK, 0)),
            _ => {
                let a = b.arith(s[0]);
                if a != UNK && !b.dep[a as usize] { a } else { UNK }
            }
        },
        "v_cvt_f32_u32" => {
            let d = b.arith(s[0]);
            if d != UNK && !b.dep[d as usize] && b.c(d).is_none() { b.mk(Nd::St(Stage::Cvt, d, UNK, 0)) } else { UNK }
        }
        "v_rcp_iflag_f32" => match n(b, 0) {
            Nd::St(Stage::Cvt, d, _, _) => b.mk(Nd::St(Stage::Rcp, d, UNK, 0)),
            _ => UNK,
        },
        "v_mul_f32" => match (n(b, 0), n(b, 1)) {
            (Nd::Const(c), Nd::St(Stage::Rcp, d, _, _)) | (Nd::St(Stage::Rcp, d, _, _), Nd::Const(c)) if c == u64::from(RCP_SCALE) => b.mk(Nd::St(Stage::Scaled, d, UNK, 0)),
            _ => UNK,
        },
        "v_cvt_u32_f32" => match n(b, 0) {
            Nd::St(Stage::Scaled, d, _, _) => b.mk(Nd::St(Stage::Z, d, UNK, 0)),
            _ => UNK,
        },
        "v_add_u32" => match (n(b, 0), n(b, 1)) {
            (Nd::St(Stage::M2, d, _, _), Nd::St(Stage::Z, e, _, _)) | (Nd::St(Stage::Z, e, _, _), Nd::St(Stage::M2, d, _, _)) if d == e => b.mk(Nd::St(Stage::Rp, d, UNK, 0)),
            (Nd::Const(1), Nd::St(Stage::Q, d, x, k)) | (Nd::St(Stage::Q, d, x, k), Nd::Const(1)) if k < 2 => b.mk(Nd::St(Stage::Qp1, d, x, k)),
            _ => b.bin(Op::Add, s[0], s[1]),
        },
        "v_mul_hi_u32" => match n(b, 0) {
            Nd::St(Stage::Rp, d, _, _) => {
                let x = b.arith(s[1]);
                if x == UNK { UNK } else { b.mk(Nd::St(Stage::Q, d, x, 0)) }
            }
            _ => b.bin(Op::MulHi, s[0], s[1]),
        },
        "v_mul_lo_u32" => match (n(b, 0), n(b, 1)) {
            (_, Nd::St(Stage::Q, d, x, 0)) if b.arith(s[0]) == d => b.mk(Nd::St(Stage::Qd, d, x, 0)),
            _ => b.bin(Op::Mul, s[0], s[1]),
        },
        "v_sub_u32" => match n(b, 1) {
            Nd::St(Stage::Qd, d, x, 0) if b.arith(s[0]) == x => b.mk(Nd::St(Stage::R, d, x, 0)),
            _ => b.bin(Op::Sub, s[0], s[1]),
        },
        "v_subrev_u32" => match n(b, 1) {
            // D = S1 - S0: `r - d`.
            Nd::St(Stage::R, d, x, k) if b.arith(s[0]) == d && k < 2 => b.mk(Nd::St(Stage::Sub, d, x, k)),
            _ => b.bin(Op::Sub, s[1], s[0]),
        },
        "v_cndmask_b32" => {
            // D = VCC ? S1 : S0 (VOP3: the mask is the third source, VCC).
            let mask_vcc = i.enc != Enc::Vop3 || s_is_vcc(i.src(2));
            match (mask_vcc, n(b, 0), n(b, 1), b.nodes[vcc as usize]) {
                (true, Nd::St(Stage::R, d, x, k), Nd::St(Stage::Sub, e, y, j), Nd::St(Stage::Cond, f, z, m)) if k < 2 && d == e && d == f && x == y && x == z && k == j && k == m => b.mk(Nd::St(Stage::R, d, x, k + 1)),
                (true, Nd::St(Stage::Q, d, x, k), Nd::St(Stage::Qp1, e, y, j), Nd::St(Stage::Cond, f, z, m)) if k < 2 && d == e && d == f && x == y && x == z && k == j && k == m => b.mk(Nd::St(Stage::Q, d, x, k + 1)),
                _ => UNK,
            }
        }
        "v_lshlrev_b32" => b.bin(Op::Shl, s[1], s[0]),
        "v_lshrrev_b32" => b.bin(Op::Shr, s[1], s[0]),
        "v_and_b32" => b.bin(Op::And, s[0], s[1]),
        "v_or_b32" => b.bin(Op::Or, s[0], s[1]),
        "v_xor_b32" => b.bin(Op::Xor, s[0], s[1]),
        "v_min_u32" => b.bin(Op::Min, s[0], s[1]),
        "v_max_u32" => b.bin(Op::Max, s[0], s[1]),
        "v_mul_u32_u24" => {
            let m = b.konst(0xFF_FFFF);
            let (x, y) = (b.bin(Op::And, s[0], m), b.bin(Op::And, s[1], m));
            b.bin(Op::Mul, x, y)
        }
        "v_mad_u32_u24" => {
            let m = b.konst(0xFF_FFFF);
            let (x, y) = (b.bin(Op::And, s[0], m), b.bin(Op::And, s[1], m));
            let p = b.bin(Op::Mul, x, y);
            b.bin(Op::Add, p, s[2])
        }
        "v_lshl_add_u32" => {
            let t = b.bin(Op::Shl, s[0], s[1]);
            b.bin(Op::Add, t, s[2])
        }
        "v_lshl_or_b32" => {
            let t = b.bin(Op::Shl, s[0], s[1]);
            b.bin(Op::Or, t, s[2])
        }
        "v_add_lshl_u32" => {
            let t = b.bin(Op::Add, s[0], s[1]);
            b.bin(Op::Shl, t, s[2])
        }
        "v_add3_u32" => {
            let t = b.bin(Op::Add, s[0], s[1]);
            b.bin(Op::Add, t, s[2])
        }
        "v_and_or_b32" => {
            let t = b.bin(Op::And, s[0], s[1]);
            b.bin(Op::Or, t, s[2])
        }
        // (S0 >> S1[4:0]) & ((1 << S2[4:0]) - 1) for constant field offset and width (RDNA2 ISA: V_BFE_U32).
        "v_bfe_u32" => match (b.c(s[1]), b.c(s[2])) {
            (Some(o), Some(w)) if w & 31 != 0 => {
                let (o, m) = (b.konst(o & 31), b.konst((1u64 << (w & 31)) - 1));
                let t = b.bin(Op::Shr, s[0], o);
                b.bin(Op::And, t, m)
            }
            _ => UNK,
        },
        _ => return rdna::decide!(P, evaluation, "wifcomp.copy.program.vector_instruction.fail",
            Err(named(pw::UNLISTED, name))),
    };
    rdna::decide!(P, evaluation, "wifcomp.copy.program.vector_instruction.pass", Ok(value))
}

#[inline(always)]
fn decide_program_compare_opcode<P: EvaluationPolicy>(name: &str, refusal: impl FnOnce() -> &'static str, evaluation: &mut Evaluation<'_, P>) -> Result<CmpOp, &'static str> {
    match match name.trim_start_matches("v_cmpx_").trim_start_matches("v_cmp_") {
        "lt_u32" => Ok(CmpOp::Lt),
        "le_u32" => Ok(CmpOp::Le),
        "gt_u32" => Ok(CmpOp::Gt),
        "ge_u32" => Ok(CmpOp::Ge),
        _ => Err(refusal()),
    } {
        Ok(value) => rdna::decide!(P, evaluation, "wifcomp.copy.program.compare_opcode.pass", Ok(value)),
        Err(reason) => rdna::decide!(P, evaluation, "wifcomp.copy.program.compare_opcode.fail", Err(reason)),
    }
}

#[inline(always)]
fn decide_program_smem_width<P: EvaluationPolicy>(name: &str, refusal: impl FnOnce() -> &'static str, evaluation: &mut Evaluation<'_, P>) -> Result<u16, &'static str> {
    match match name.rsplit("dword").next().unwrap_or("") {
        "" => Ok(1),
        "x2" => Ok(2),
        "x4" => Ok(4),
        "x8" => Ok(8),
        "x16" => Ok(16),
        _ => Err(refusal()),
    } {
        Ok(value) => rdna::decide!(P, evaluation, "wifcomp.copy.program.smem_width.pass", Ok(value)),
        Err(reason) => Err(reason),
    }
}

#[inline(always)]
fn decide_program_mubuf_width<P: EvaluationPolicy>(kind: &str, refusal: impl FnOnce() -> &'static str, evaluation: &mut Evaluation<'_, P>) -> Result<(u8, bool), &'static str> {
    match match kind {
        "dword" => Ok((1, false)),
        "dwordx2" => Ok((2, false)),
        "dwordx3" => Ok((3, false)),
        "dwordx4" => Ok((4, false)),
        "format_x" => Ok((1, true)),
        "format_xy" => Ok((2, true)),
        "format_xyz" => Ok((3, true)),
        "format_xyzw" => Ok((4, true)),
        _ => Err(refusal()),
    } {
        Ok(value) => rdna::decide!(P, evaluation, "wifcomp.copy.program.mubuf_width.pass", Ok(value)),
        Err(reason) => rdna::decide!(P, evaluation, "wifcomp.copy.program.mubuf_width.fail", Err(reason)),
    }
}

#[inline(always)]
fn decide_program_global_width<P: EvaluationPolicy>(name: &str, refusal: impl FnOnce() -> &'static str, evaluation: &mut Evaluation<'_, P>) -> Result<u8, &'static str> {
    match match name.rsplit("dword").next().unwrap_or("") {
        "" => Ok(1),
        "x2" => Ok(2),
        "x3" => Ok(3),
        "x4" => Ok(4),
        _ => Err(refusal()),
    } {
        Ok(value) => rdna::decide!(P, evaluation, "wifcomp.copy.program.global_width.pass", Ok(value)),
        Err(reason) => rdna::decide!(P, evaluation, "wifcomp.copy.program.global_width.fail", Err(reason)),
    }
}

#[inline(always)]
fn decide_program_global_immediate<P: EvaluationPolicy>(i: &Inst, refusal: impl FnOnce() -> &'static str, evaluation: &mut Evaluation<'_, P>) -> Result<u64, &'static str> {
    match u64::try_from(i.flat_offset()).map_err(|_| refusal()) {
        Ok(value) => rdna::decide!(P, evaluation, "wifcomp.copy.program.global_immediate.pass", Ok(value)),
        Err(reason) => rdna::decide!(P, evaluation, "wifcomp.copy.program.global_immediate.fail", Err(reason)),
    }
}

fn bits1(w: u32, at: u32) -> bool {
    (w >> at) & 1 != 0
}

fn s_is_vcc(code: u16) -> bool {
    code == rdna::OP_VCC_LO
}

/// A lane mask `lane < n` or `lane <= n` (one side the lane value, the other the same in every lane): the lanes it leaves on are a
/// prefix of the lane order, whichever side the compare names them on.
fn prefix_cmp(b: &Build, m: Id) -> bool {
    let Nd::Cmp(op, x, y) = b.nodes[m as usize] else { return false };
    let (dx, dy) = (b.dep[x as usize], b.dep[y as usize]);
    matches!((op, dx, dy), (CmpOp::Lt | CmpOp::Le, true, false) | (CmpOp::Gt | CmpOp::Ge, false, true))
}

/// A scalar op that only writes its destination: the value is unknown after it.
fn is_plain_salu(n: &str) -> bool {
    matches!(
        n,
        "s_not_b32" | "s_andn2_b32" | "s_orn2_b32" | "s_nand_b32" | "s_nor_b32" | "s_xnor_b32" | "s_ashr_i32" | "s_bfe_u32" | "s_bfe_i32" | "s_bfm_b32" | "s_pack_ll_b32_b16" | "s_min_i32" | "s_max_i32" | "s_abs_i32" | "s_ff1_i32_b32" | "s_flbit_i32_b32" | "s_brev_b32" | "s_mul_hi_i32"
    )
}

/// The register effects of one load or store of `dwords` dwords at `addr`.
#[allow(clippy::too_many_arguments)]
fn memory_op<const WHAT_IF: bool, const COPY_SEAL: bool>(b: &mut Build, vgpr: &mut [Id], i: &Inst, store: bool, dwords: u8, addr: Id, req: Req, stores: &mut Vec<StoreRec>, loaded: &mut bool, proof: &mut ProofTrace<'_, WHAT_IF>, seal: &mut Trace<'_, false, COPY_SEAL>) -> Result<(), &'static str> {
    let r = b.req(req);
    let name = i.base_name().unwrap_or("");
    if store {
        let data0 = if i.enc == Enc::Mubuf { i.vdst() } else { i.flat_data() } as usize;
        let mut data = Vec::new();
        for k in 0..dwords as usize {
            let v = vgpr.get(data0 + k).copied().unwrap_or(UNK);
            let accepted = copy_seal!(seal, COPY_PROGRAM_MEMORY_FLOW, "wifcomp.copy.program.store_data", u64::from(i.pc), decide_program_store_data(&b.nodes, v));
            if !proof.check_origin::<true>(Check::CopyProgFlow, i.pc, k as u8, accepted, pw::STORE_DATA) {
                return Err(named(pw::STORE_DATA, name));
            }
            data.push(v);
        }
        let _ = r;
        stores.push(StoreRec { addr, req, data });
    } else {
        let accepted = copy_seal!(seal, COPY_PROGRAM_MEMORY_FLOW, "wifcomp.copy.program.load_order", u64::from(i.pc), decide_program_load_order(stores));
        if !proof.check_origin::<true>(Check::CopyProgFlow, i.pc, 4, accepted, pw::MEMORY_AFTER_STORE) {
            return Err(named(pw::MEMORY_AFTER_STORE, name));
        }
        let d0 = i.vdst() as usize;
        let accepted = copy_seal!(seal, COPY_PROGRAM_MEMORY_FLOW, "wifcomp.copy.program.load_destination", u64::from(i.pc), decide_program_load_destination(d0, dwords));
        if !proof.check_origin::<true>(Check::CopyProgFlow, i.pc, 5, accepted, pw::LOAD_FORM) {
            return Err(named(pw::LOAD_FORM, name));
        }
        for k in 0..dwords as u64 {
            let off = b.konst(4 * k);
            let a = b.mk(Nd::Add64(addr, off));
            vgpr[d0 + k as usize] = b.mk(Nd::Ld(a, r));
        }
        *loaded = true;
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// The dispatch
// ---------------------------------------------------------------------------------------------

/// The dispatch's refusal names, one each.
pub mod why {
    pub const USER_SHORT: &str = "copy_user_data_short";
    pub(in crate::gpu::native_frame) const USER_ABSENT: &str = "copy_user_register_value_unavailable";
    pub const FORMAT: &str = "copy_format_not_32_bit_integer_components";
    pub const SWIZZLE: &str = "copy_descriptor_swizzled_components";
    pub const ADDRESSING: &str = "copy_descriptor_thread_id_or_swizzled_addressing";
    pub const STRIDE: &str = "copy_components_do_not_fill_stride";
    pub const LAUNCH: &str = "copy_launch_not_whole_groups";
    pub const THREAD_ID: &str = "copy_thread_id_or_workgroup_id_not_initialised";
    pub const EMPTY: &str = "copy_empty";
    pub const CONSTANT_BUFFER: &str = "copy_constant_buffer_dword_not_in_range";
    pub const CONSTANT_UNREAD: &str = "copy_constant_buffer_dword_not_known";
    pub const MODULUS_ZERO: &str = "copy_modulus_zero";
    pub const SOURCE_RANGE: &str = "copy_source_index_out_of_range";
    pub const OVERLAP: &str = "copy_source_and_destination_overlap";
    pub const TOO_LARGE: &str = "copy_destination_too_large_to_forward";
    pub const WRAP: &str = "copy_index_may_wrap_32_bits";
    pub const NOT_UNIFORM: &str = "copy_value_not_the_same_in_every_lane";
    pub const STORE_LAYOUT: &str = "copy_store_address_not_a_dense_layout_of_the_lanes";
    pub const STORES_DIFFER: &str = "copy_stores_differ_in_layout";
    pub const STORES_GAP: &str = "copy_stores_leave_gaps_or_overlap";
    pub const GUARD_RANK: &str = "copy_guard_not_a_prefix_of_the_lane_layout";
    pub const STORE_RANGE: &str = "copy_store_out_of_range_for_its_descriptor";
    pub const EXPANSION: &str = "copy_value_is_a_stage_of_the_division";
    pub const SHIFT: &str = "copy_shift_count_not_constant";
}

/// The lowered form of an expression: every value the dispatch fixes is a constant, the lane leaves are the thread id of each
/// axis (0 to 2) and the workgroup id of each (3 to 5).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Fnd {
    Const(u64),
    Leaf(u8),
    Bin(Op, u32, u32),
    Mod(u32, u32),
    Div(u32, u32),
    Add64(u32, u32),
    Mul64(u32, u32),
}

/// One digit of the lane layout: leaf `leaf` counts `extent` values, one step moving the address by `coeff` bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Digit {
    leaf: u8,
    coeff: u64,
    extent: u64,
}

/// What one dispatch of a proved program stores: the destination range, and for each destination dword where its word comes from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Copied {
    /// The destination bytes the dispatch writes (`elements * element bytes` of them).
    pub dst: GuestRange,
    /// The source bytes the dispatch reads (the hull of every dword it reads).
    pub src: GuestRange,
    /// Bytes of one element: the dwords of one lane's stores, tiled exactly.
    elem: u64,
    /// The lane layout, the smallest step first.
    digits: Vec<Digit>,
    /// Per dword of the element, the source address expression (an index into `nodes`).
    words: Vec<u32>,
    nodes: Vec<Fnd>,
}

impl Copied {
    /// A copy of `len` bytes (a whole number of dwords) to `dst` from `src`, dword for dword; with `modulus` (in dwords) the source
    /// dword is `e mod modulus` for destination dword `e`.
    #[cfg(test)]
    pub fn plain(dst: u64, src: u64, len: u64, modulus: Option<u64>) -> Copied {
        let dw = len / 4;
        let mut nodes = vec![Fnd::Leaf(3), Fnd::Const(4), Fnd::Const(src)];
        let idx = match modulus {
            Some(m) => {
                nodes.push(Fnd::Const(m));
                nodes.push(Fnd::Mod(0, 3));
                4
            }
            None => 0,
        };
        let n = nodes.len() as u32;
        nodes.push(Fnd::Mul64(idx, 1));
        nodes.push(Fnd::Add64(2, n));
        let hi = modulus.map_or(dw, |m| m.min(dw));
        Copied { dst: GuestRange { base: dst, len }, src: GuestRange { base: src, len: hi * 4 }, elem: 4, digits: vec![Digit { leaf: 3, coeff: 4, extent: dw }], words: vec![n + 1], nodes }
    }

    /// The address of the source dword the destination dword at `addr` holds, for `addr` in the destination.
    pub fn source_of(&self, addr: u64) -> u64 {
        let off = addr - self.dst.base;
        let (rank, within) = (off / self.elem, off % self.elem);
        let mut lv = [0u64; 6];
        let mut rest = rank;
        for d in &self.digits {
            lv[d.leaf as usize] = rest % d.extent;
            rest /= d.extent;
        }
        let mut memo = vec![None; self.nodes.len()];
        self.eval(self.words[(within / 4) as usize], &lv, &mut memo)
    }

    fn eval(&self, id: u32, lv: &[u64; 6], memo: &mut Vec<Option<u64>>) -> u64 {
        if let Some(v) = memo[id as usize] {
            return v;
        }
        let v = match self.nodes[id as usize] {
            Fnd::Const(c) => c,
            Fnd::Leaf(l) => lv[l as usize],
            Fnd::Bin(op, a, b) => u64::from(alu(op, self.eval(a, lv, memo) as u32, self.eval(b, lv, memo) as u32)),
            Fnd::Mod(a, b) => self.eval(a, lv, memo) % self.eval(b, lv, memo).max(1),
            Fnd::Div(a, b) => self.eval(a, lv, memo) / self.eval(b, lv, memo).max(1),
            Fnd::Add64(a, b) => self.eval(a, lv, memo).wrapping_add(self.eval(b, lv, memo)),
            Fnd::Mul64(a, b) => self.eval(a, lv, memo).wrapping_mul(self.eval(b, lv, memo)),
        };
        memo[id as usize] = Some(v);
        v
    }
}

/// The values a dispatch fixes, evaluated on demand.
struct Env<'a> {
    shape: &'a CopyShape,
    user: &'a [u32],
    known_user: Option<&'a [Option<u32>]>,
    word: &'a dyn Fn(u64) -> Result<u32, &'static str>,
    /// System SGPR number -> workgroup id axis; thread id components initialised.
    sys: [Option<u16>; 3],
    tid_comps: u8,
    vals: HashMap<Id, u64>,
    low: Vec<Fnd>,
    lowered: HashMap<Id, u32>,
}

// compute/survey.rs::what_if derives these words from proven command-entry
// COMPUTE_USER_DATA registers. A skipped writer can leave them unavailable.
const STORE_STRIDE_SOURCE: &str =
    "absent-input:producer:store-vsharp-word1-stride@run-all-command-entry-user-sgpr";

/// Evaluate both independent children for WhatIf, retaining the native first-error order.
#[inline(always)]
fn operands<const WHAT_IF: bool, T>(
    left: u32, right: u32, mut evaluate: impl FnMut(u32) -> Result<T, &'static str>,
) -> Result<(T, T), &'static str> {
    let left = evaluate(left);
    if !WHAT_IF {
        return Ok((left?, evaluate(right)?));
    }
    let right = evaluate(right);
    Ok((left?, right?))
}

impl<'a> Env<'a> {
    fn user_word<const WHAT_IF: bool>(&self, slot: u16) -> Result<u32, &'static str> {
        user_word_with(self.user, if WHAT_IF { self.known_user } else { None }, slot, &mut Evaluation::off())
    }

    fn address_word<const WHAT_IF: bool, const COPY_SEAL: bool>(
        &self, slot: u16, trace: &mut Trace<'_, WHAT_IF, COPY_SEAL>,
    ) -> Result<u32, &'static str> {
        let known = if WHAT_IF { self.known_user } else { None };
        match trace.native_evaluation(COPY_ADDRESS_INPUT, "copy user SGPR word") {
            Some(mut evaluation) => user_word_with(self.user, known, slot, &mut evaluation),
            None => user_word_with(self.user, known, slot, &mut Evaluation::off()),
        }
    }

    fn user_v<const WHAT_IF: bool, const COPY_SEAL: bool>(
        &self, vs: u16, row: RowKey<'static>, trace: &mut Trace<'_, WHAT_IF, COPY_SEAL>,
    ) -> Result<Vsharp, &'static str> {
        let known = if WHAT_IF { self.known_user } else { None };
        match trace.native_evaluation(row, "copy user V# words") {
            Some(mut evaluation) => user_descriptor_with(self.user, known, vs, &mut evaluation),
            None => user_descriptor_with(self.user, known, vs, &mut Evaluation::off()),
        }
    }

    fn observe_missing_store_stride<const WHAT_IF: bool, const COPY_SEAL: bool>(
        &self, store: &StoreRec, index: usize, ext: [u64; 6], trace: &mut Trace<'_, WHAT_IF, COPY_SEAL>,
    ) {
        let Req::Buf { vs, idx: true, .. } = store.req else { return };
        if self.user_word::<true>(vs + 1) != Err(why::USER_ABSENT) {
            return;
        }
        // Coefficients come from the first store, after address agreement.
        // Without that agreement for a multi-store shape, keep the source
        // residual. This projection never invents a descriptor or a read.
        if self.shape.stores.len() == 1
            && let Some((idx, inner)) = self.store_stride_terms(store, ext)
        {
            let mut reached = StrideSet::FULL;
            for (axis, _) in ext.iter().enumerate().filter(|(_, count)| **count > 1) {
                // The production loop stops at the first failed coefficient.
                // Each later axis can run only for the earlier pass set.
                if reached.is_empty() {
                    break;
                }
                let (partition, pass) = CopyPartition::indexed_stride_coefficient(
                    reached, idx[axis], inner[axis], store_coefficient);
                trace.copy_predicate(Check::CopyStoreCoeff, axis as u64, 0,
                    Outcome::WifComp(Domain::CopyProof(partition)), Some(why::USER_ABSENT));
                reached = pass;
            }
            return;
        }
        trace.copy_predicate(Check::CopyStoreCoeff, index as u64, 0,
            Outcome::Unresolved(STORE_STRIDE_SOURCE), Some(why::USER_ABSENT));
    }

    /// ISA 8.1.5 and Tables 32, 33 and 37: base + u32 index * 14-bit
    /// stride + u32 offset fits u64 for every base and stride encoding.
    /// Use the already lowered operands and native span and affine proofs.
    /// On any varying axis the coefficient is a*s+b, where a and b are
    /// differences of two u32 values at successive points on that axis.
    fn store_stride_terms(&self, store: &StoreRec, ext: [u64; 6]) -> Option<([i64; 6], [i64; 6])> {
        let Req::Buf { vs, off, inner, idx: true, .. } = store.req else { return None };
        let nodes = &self.shape.nodes;
        let Nd::Add64(base, addr_off) = nodes[store.addr as usize] else { return None };
        let Nd::Add64(product, byte_offset) = nodes[off as usize] else { return None };
        let Nd::Mul64(idx, stride) = nodes[product as usize] else { return None };
        if nodes[base as usize] != Nd::VBase(vs) || addr_off != off
            || nodes[stride as usize] != Nd::VStride(vs) || byte_offset != inner
        {
            return None;
        }
        let mut no_trace = Trace::<false>::new(None, At { queue: 0, submit: 0, seq: 0, packet: 0 });
        let mut spans = Spans { nodes: &self.low, ext, clip: Vec::new(), memo: HashMap::new() };
        let mut terms = |id| {
            if let Some(&value) = self.vals.get(&id) {
                return (value <= u64::from(u32::MAX)).then_some([0; 6]);
            }
            let &lowered = self.lowered.get(&id)?;
            if spans.iv(lowered, &mut no_trace).ok()?.1 > U32 {
                return None;
            }
            let (form, _) = affine::<true>(&self.low, lowered)?;
            let mut result = [0; 6];
            for (coefficient, term) in result.iter_mut().zip(form) {
                *coefficient = i64::try_from(term).ok()?;
            }
            Some(result)
        };
        Some((terms(idx)?, terms(inner)?))
    }

    /// With the base, stride, flags and layout known, the record count is
    /// the only missing operand of the first-store extent check.
    fn observe_missing_store_extent<const WHAT_IF: bool, const COPY_SEAL: bool>(
        &self, vs: u16, address: u64, typed: bool, dwords: u8, index: u64, trace: &mut Trace<'_, WHAT_IF, COPY_SEAL>,
    ) {
        let (Ok(lo), Ok(hi), Err(why::USER_ABSENT), Ok(format)) = (
            self.user_word::<true>(vs), self.user_word::<true>(vs + 1),
            self.user_word::<true>(vs + 2), self.user_word::<true>(vs + 3),
        ) else { return };
        let mut v = Vsharp::decode(&[lo, hi, 0, format]);
        let Some(offset) = address.checked_sub(v.base) else { return };
        if buffer_flags(&v, typed, dwords).is_err() {
            return;
        }
        let partition = CopyPartition::first_passing_count(|records| {
            v.num_records = records;
            first_store_in_extent(offset, 4 * u64::from(dwords), v.extent())
        });
        trace.copy_predicate(Check::CopyStoreExtent, index, 0,
            Outcome::WifComp(Domain::CopyProof(partition)), Some(why::USER_ABSENT));
    }

    fn dep(&self, id: Id) -> bool {
        self.shape.dep[id as usize]
    }

    /// A value the same in every lane.
    fn uni<const WHAT_IF: bool, const COPY_SEAL: bool>(&mut self, id: Id, trace: &mut Trace<'_, WHAT_IF, COPY_SEAL>) -> Result<u64, &'static str> {
        if let Some(&v) = self.vals.get(&id) {
            return Ok(v);
        }
        let v = match self.shape.nodes[id as usize] {
            Nd::Const(c) => c,
            Nd::User(n) => {
                let result = self.address_word(n, trace);
                u64::from(trace.capture(Check::CopyAddressInput, u64::from(id), 0, result)?)
            }
            Nd::User64(n) => {
                let (lo, hi) = operands::<WHAT_IF, _>(u32::from(n), u32::from(n) + 1, |slot| {
                    let result = self.address_word(slot as u16, trace);
                    trace.capture(Check::CopyAddressInput, u64::from(id), (slot - u32::from(n)) as u8, result)
                })?;
                u64::from(lo) | u64::from(hi) << 32
            }
            Nd::VBase(vs) if WHAT_IF && self.known_user.is_some() => {
                // RDNA2 ISA Table 37: BASE_ADDRESS occupies only words 0 and 1.
                let (lo, hi) = operands::<WHAT_IF, _>(u32::from(vs), u32::from(vs) + 1, |slot| {
                    let result = self.address_word(slot as u16, trace);
                    trace.capture(Check::CopyAddressInput, u64::from(id), (slot - u32::from(vs)) as u8, result)
                })?;
                crate::gpu::desc::buffer_address(lo, hi)
            }
            Nd::VStride(vs) if WHAT_IF && self.known_user.is_some() => {
                // RDNA2 ISA Table 37: STRIDE is word 1 bits 29:16.
                let result = self.address_word(vs + 1, trace);
                let hi = trace.capture(Check::CopyAddressInput, u64::from(id), 1, result)?;
                u64::from((hi >> 16) & 0x3fff)
            }
            Nd::VBase(vs) => {
                let result = self.user_v(vs, COPY_ADDRESS_INPUT, trace);
                trace.capture(Check::CopyAddressInput, u64::from(id), 0, result)?.base
            }
            Nd::VStride(vs) => {
                let result = self.user_v(vs, COPY_ADDRESS_INPUT, trace);
                u64::from(trace.capture(Check::CopyAddressInput, u64::from(id), 0, result)?.stride)
            }
            Nd::Bin(op, a, c) => {
                let (a, c) = operands::<WHAT_IF, _>(a, c, |child| self.uni(child, trace))?;
                u64::from(alu(op, a as u32, c as u32))
            }
            node @ (Nd::Mod(x, d) | Nd::Div(x, d)) => {
                let x = self.uni(x, trace);
                if !WHAT_IF && x.is_err() {
                    return x;
                }
                let divisor = self.uni(d, trace).and_then(|d| {
                    let result = uniform_nonzero_divisor_traced(d, trace);
                    trace.capture(Check::CopyAddressDivisor, u64::from(id), 0, result)
                });
                let (x, d) = (x?, divisor?);
                if matches!(node, Nd::Mod(..)) { x % d } else { x / d }
            }
            Nd::Add64(a, c) => {
                let (a, c) = operands::<WHAT_IF, _>(a, c, |child| self.uni(child, trace))?;
                let result = uniform_add_traced(a, c, trace);
                trace.capture(Check::CopyAddressArithmetic, u64::from(id), 0, result)?
            },
            Nd::Mul64(a, c) => {
                let (a, c) = operands::<WHAT_IF, _>(a, c, |child| self.uni(child, trace))?;
                let result = uniform_mul_traced(a, c, trace);
                trace.capture(Check::CopyAddressArithmetic, u64::from(id), 0, result)?
            },
            Nd::Rd(a, r) => {
                let address = self.uni(a, trace);
                if !WHAT_IF && address.is_err() {
                    return address;
                }
                let bounds = self.uniform_read_bounds(id, self.shape.reqs[r as usize], trace);
                let at = address?;
                bounds?;
                // A failed address or access proof must never cause a read.
                let word = match trace.native_evaluation(COPY_UNIFORM_WORD, "command-entry uniform load") {
                    Some(mut evaluation) => uniform_word_with(self.word, at, &mut evaluation),
                    None => uniform_word_with(self.word, at, &mut Evaluation::off()),
                };
                if WHAT_IF {
                    // This asks whether the replay source supplies the command-entry word.
                    // The value remains unavailable on refusal.
                    trace.copy_predicate(Check::CopyAddressRead, u64::from(id), 0,
                        Outcome::Exact(word.is_ok()), word.as_ref().err().copied());
                }
                u64::from(word?)
            }
            Nd::Tid(_) | Nd::Sys(_) => return Err(why::NOT_UNIFORM),
            Nd::Ld(..) | Nd::Unknown | Nd::St(..) | Nd::Cmp(..) => return Err(why::EXPANSION),
        };
        self.vals.insert(id, v);
        Ok(v)
    }

    fn uniform_read_bounds<const WHAT_IF: bool, const COPY_SEAL: bool>(
        &mut self, id: Id, req: Req, trace: &mut Trace<'_, WHAT_IF, COPY_SEAL>,
    ) -> Result<(), &'static str> {
        let node = u64::from(id);
        match req {
            Req::None => Ok(()),
            Req::SBuf { vs, off, dwords } => {
                let result = self.user_v(vs, COPY_ADDRESS_INPUT, trace);
                let v = trace.capture(Check::CopyAddressInput, node, 0, result)?;
                let flags = buffer_flags_with(&v, false, dwords, Check::CopyAddressFlags, node, trace);
                if !WHAT_IF {
                    flags?;
                }
                trace.indexed_result(Check::CopyAddressFlags, node, 0, &flags);
                // RDNA2 ISA 8.1, Table 35: out-of-range scalar buffer reads
                // get zero, which cannot prove the uniform address.
                let bytes = match trace.native_evaluation(COPY_UNIFORM_SCALAR_SIZE, "uniform scalar V# bound") {
                    Some(mut evaluation) => uniform_scalar_size_with(&v, &mut evaluation),
                    None => uniform_scalar_size_with(&v, &mut Evaluation::off()),
                };
                let bytes = trace.capture(Check::CopyAddressExtent, node, 0, bytes);
                let bytes = match (flags, bytes) {
                    (_, Ok(bytes)) => bytes,
                    (Err(err), _) | (_, Err(err)) => return Err(err),
                };
                let extent = uniform_scalar_extent_traced(off, dwords, bytes, trace);
                let extent = trace.capture(Check::CopyAddressExtent, node, 1, extent);
                flags.and(extent)
            }
            Req::Buf { vs, off, inner, dwords, idx, typed } => {
                let result = self.user_v(vs, COPY_ADDRESS_INPUT, trace);
                let v = trace.capture(Check::CopyAddressInput, node, 0, result)?;
                let flags = buffer_flags_with(&v, typed, dwords, Check::CopyAddressFlags, node, trace);
                let flags = trace.capture(Check::CopyAddressFlags, node, 0, flags);
                if !WHAT_IF {
                    flags?;
                }
                let offsets = operands::<WHAT_IF, _>(off, inner, |child| self.uni(child, trace));
                let (off, inner) = match (flags, offsets) {
                    (_, Ok(offsets)) => offsets,
                    (Err(err), _) | (_, Err(err)) => return Err(err),
                };
                let size = 4 * u128::from(dwords);
                let extent = uniform_vector_extent_traced(off, size, v.extent(), trace);
                let extent = trace.capture(Check::CopyAddressExtent, node, 1, extent);
                if !WHAT_IF {
                    extent?;
                }
                let stride = if v.stride != 0 && (idx || v.oob_select == 0) {
                    let result = uniform_read_stride_traced(inner, size, v.stride, trace);
                    trace.capture(Check::CopyAddressStride, node, 0, result)
                } else {
                    Ok(())
                };
                flags.and(extent).and(stride)
            }
        }
    }

    fn add_low(&mut self, f: Fnd) -> u32 {
        if let Some(p) = self.low.iter().position(|&x| x == f) {
            return p as u32;
        }
        self.low.push(f);
        (self.low.len() - 1) as u32
    }

    /// The expression of `id` with every value the dispatch fixes a constant.
    #[inline]
    fn lower<const WHAT_IF: bool, const COPY_SEAL: bool>(&mut self, id: Id, trace: &mut Trace<'_, WHAT_IF, COPY_SEAL>) -> Result<u32, &'static str> {
        self.lower_operand(id, None, trace)
    }

    #[inline(always)]
    fn lower_operand<const WHAT_IF: bool, const COPY_SEAL: bool>(
        &mut self, id: Id, operand: Option<CopyOperand>, trace: &mut Trace<'_, WHAT_IF, COPY_SEAL>,
    ) -> Result<u32, &'static str> {
        if COPY_SEAL && let Some(operand) = operand {
            let (row, predicate, index) = operand.address_site();
            if let Some(input) = trace.prepare_copy_input(row, predicate, index) {
                let mut sealed = None;
                let recording = CopyRecording { operand, input, evaluation: &mut sealed };
                let result = self.lower_node::<On, WHAT_IF, COPY_SEAL>(id, recording, trace);
                return adopt_copy_operand(sealed, result);
            }
        }
        self.lower_node::<Off, WHAT_IF, COPY_SEAL>(id, (), trace)
    }

    #[inline(always)]
    fn lower_node<'slot, 'trace: 'slot, P: CopyOperandPolicy, const WHAT_IF: bool, const COPY_SEAL: bool>(
        &mut self, id: Id, recording: P::Recording<'slot, 'trace>,
        trace: &'trace mut Trace<'_, WHAT_IF, COPY_SEAL>,
    ) -> Result<u32, &'static str> {
        let refusal = 'lower: {
            let index = if let Some(&index) = self.lowered.get(&id) {
                index
            } else {
                let node = if !self.dep(id) {
                    Fnd::Const(require_operand!('lower, self.uni(id, trace)))
                } else {
                    match self.shape.nodes[id as usize] {
                        Nd::Tid(a) => {
                            let axis = thread_axis_traced(a, self.tid_comps, trace);
                            require_operand!('lower, trace.capture(Check::CopyAddressLane, u64::from(id), 0, axis));
                            Fnd::Leaf(a)
                        }
                        Nd::Sys(n) => {
                            let axis = system_axis_traced(self.sys, n, trace);
                            let axis = require_operand!('lower, trace.capture(Check::CopyAddressLane, u64::from(id), 0, axis));
                            Fnd::Leaf(3 + axis as u8)
                        }
                        Nd::Bin(op, a, c) => {
                            let (a, c) = require_operand!('lower, operands::<WHAT_IF, _>(a, c, |child| self.lower(child, trace)));
                            Fnd::Bin(op, a, c)
                        }
                        node @ (Nd::Mod(x, d) | Nd::Div(x, d)) => {
                            let x = self.lower(x, trace);
                            if !WHAT_IF {
                                require_operand!('lower, x);
                            }
                            let divisor = self.lower(d, trace).and_then(|d| {
                                let fixed = match trace.native_evaluation(COPY_LOWERED_DIVISOR, "lowered unsigned divisor") {
                                    Some(mut evaluation) => lowered_divisor_with(self.low[d as usize], d, &mut evaluation),
                                    None => lowered_divisor_with(self.low[d as usize], d, &mut Evaluation::off()),
                                };
                                trace.capture(Check::CopyAddressDivisor, u64::from(id), 1, fixed)
                            });
                            let x = require_operand!('lower, x);
                            let d = require_operand!('lower, divisor);
                            if matches!(node, Nd::Mod(..)) { Fnd::Mod(x, d) } else { Fnd::Div(x, d) }
                        }
                        Nd::Add64(a, c) => {
                            let (a, c) = require_operand!('lower, operands::<WHAT_IF, _>(a, c, |child| self.lower(child, trace)));
                            Fnd::Add64(a, c)
                        }
                        Nd::Mul64(a, c) => {
                            let (a, c) = require_operand!('lower, operands::<WHAT_IF, _>(a, c, |child| self.lower(child, trace)));
                            Fnd::Mul64(a, c)
                        }
                        _ => break 'lower why::EXPANSION,
                    }
                };
                let index = self.add_low(node);
                self.lowered.insert(id, index);
                index
            };

            // A cache hit is local to this dispatch's fixed inputs and word
            // provider. Here the native lookup supplies the admitted node.
            if const { P::SEALED_EVALUATION } && let Some((operand, evaluation)) = P::begin_operand(recording, trace) {
                return match operand {
                    CopyOperand::Store(_) => rdna::decide!(P, evaluation, "wifcomp.copy.store_address.pass", Ok(index)),
                    CopyOperand::Source(_) => rdna::decide!(P, evaluation, "wifcomp.copy.source_address.pass", Ok(index)),
                    CopyOperand::BufferOffset(_) => rdna::decide!(P, evaluation, "wifcomp.copy.source_buffer_offset.lower.pass", Ok(index)),
                };
            }
            return Ok(index);
        };

        // These are the same exits that stop native lowering. No completed
        // lowering result is passed back into a second decision.
        if const { P::SEALED_EVALUATION } && let Some((operand, evaluation)) = P::begin_operand(recording, trace) {
            return match operand {
                CopyOperand::Store(_) => rdna::decide!(P, evaluation, "wifcomp.copy.store_address.fail", Err(refusal)),
                CopyOperand::Source(_) => rdna::decide!(P, evaluation, "wifcomp.copy.source_address.fail", Err(refusal)),
                CopyOperand::BufferOffset(_) => Err(refusal),
            };
        }
        Err(refusal)
    }
}

/// An exact interval of a lowered expression over the lanes, or the reason it cannot be had: a 32-bit operation whose result may
/// leave 32 bits (it would wrap, and the interval would not hold), a shift by a count the dispatch does not fix.
struct Spans<'a> {
    nodes: &'a [Fnd],
    ext: [u64; 6],
    clip: Vec<(u32, u128)>,
    memo: HashMap<u32, (u128, u128)>,
}

const U32: u128 = u32::MAX as u128;

type Interval = (u128, u128);

#[derive(Clone, Copy)]
enum IntervalCandidate {
    Ready(Interval),
    Bound { range: Interval, limit: u128, part: u8 },
    Subtract { lhs: Interval, rhs: Interval },
}

impl Spans<'_> {
    #[inline]
    fn iv<const WHAT_IF: bool, const COPY_SEAL: bool>(&mut self, id: u32, trace: &mut Trace<'_, WHAT_IF, COPY_SEAL>) -> Result<(u128, u128), &'static str> {
        self.operand_interval(id, None, trace)
    }

    #[inline(always)]
    fn operand_interval<const WHAT_IF: bool, const COPY_SEAL: bool>(
        &mut self, id: u32, operand: Option<CopyOperand>, trace: &mut Trace<'_, WHAT_IF, COPY_SEAL>,
    ) -> Result<Interval, &'static str> {
        if COPY_SEAL && let Some(operand) = operand {
            let (row, predicate, index) = operand.span_site();
            if let Some(input) = trace.prepare_copy_input(row, predicate, index) {
                let mut sealed = None;
                let recording = CopyRecording { operand, input, evaluation: &mut sealed };
                let result = self.check_span::<On, WHAT_IF, COPY_SEAL>(id, recording, trace);
                return adopt_copy_operand(sealed, result);
            }
        }
        self.check_span::<Off, WHAT_IF, COPY_SEAL>(id, (), trace)
    }

    #[inline(always)]
    fn check_span<'slot, 'trace: 'slot, P: CopyOperandPolicy, const WHAT_IF: bool, const COPY_SEAL: bool>(
        &mut self, id: u32, recording: P::Recording<'slot, 'trace>,
        trace: &'trace mut Trace<'_, WHAT_IF, COPY_SEAL>,
    ) -> Result<Interval, &'static str> {
        let refusal = 'bounds: {
            let range = if let Some(&range) = self.memo.get(&id) {
                range
            } else {
                // Check each operation's bounds once. The same checked
                // interval controls both clipping and the copy proof result.
                let range = match require_operand!('bounds, self.interval_candidate(id, trace)) {
                    IntervalCandidate::Ready(range) => range,
                    IntervalCandidate::Bound { range, limit, part } =>
                        require_operand!('bounds, self.record_interval_bound(id, range, limit, part, trace)),
                    IntervalCandidate::Subtract { lhs, rhs } =>
                        require_operand!('bounds, self.record_interval_subtract(id, lhs, rhs, trace)),
                };
                self.clip_interval(id, range)
            };

            if const { P::SEALED_EVALUATION } && let Some((operand, evaluation)) = P::begin_operand(recording, trace) {
                return match operand {
                    CopyOperand::Store(_) => rdna::decide!(P, evaluation, "wifcomp.copy.store_span.pass", Ok(range)),
                    CopyOperand::Source(_) => rdna::decide!(P, evaluation, "wifcomp.copy.source_span.pass", Ok(range)),
                    CopyOperand::BufferOffset(_) => rdna::decide!(P, evaluation, "wifcomp.copy.source_buffer_offset.span.pass", Ok(range)),
                };
            }
            return Ok(range);
        };

        if const { P::SEALED_EVALUATION } && let Some((operand, evaluation)) = P::begin_operand(recording, trace) {
            return match operand {
                CopyOperand::Store(_) => rdna::decide!(P, evaluation, "wifcomp.copy.store_span.fail", Err(refusal)),
                CopyOperand::Source(_) => rdna::decide!(P, evaluation, "wifcomp.copy.source_span.fail", Err(refusal)),
                CopyOperand::BufferOffset(_) => Err(refusal),
            };
        }
        Err(refusal)
    }

    #[inline(always)]
    fn record_interval_bound<const WHAT_IF: bool, const COPY_SEAL: bool>(
        &self, id: u32, range: Interval, limit: u128, part: u8,
        trace: &mut Trace<'_, WHAT_IF, COPY_SEAL>,
    ) -> Result<Interval, &'static str> {
        let result = interval_bound_traced(range, limit, trace);
        trace.capture(Check::CopyIntervalWrap, u64::from(id), part, result)
    }

    #[inline(always)]
    fn record_interval_subtract<const WHAT_IF: bool, const COPY_SEAL: bool>(
        &self, id: u32, lhs: Interval, rhs: Interval, trace: &mut Trace<'_, WHAT_IF, COPY_SEAL>,
    ) -> Result<Interval, &'static str> {
        let result = interval_subtract_traced(lhs, rhs, trace);
        trace.capture(Check::CopyIntervalWrap, u64::from(id), 0, result)
    }

    #[inline(always)]
    fn interval_candidate<const WHAT_IF: bool, const COPY_SEAL: bool>(
        &mut self, id: u32, trace: &mut Trace<'_, WHAT_IF, COPY_SEAL>,
    ) -> Result<IntervalCandidate, &'static str> {
        let range = match self.nodes[id as usize] {
            Fnd::Const(c) => (u128::from(c), u128::from(c)),
            Fnd::Leaf(l) => (0, u128::from(self.ext[l as usize]) - 1),
            Fnd::Bin(op, a, b) => {
                let left = self.iv(a, trace);
                if !WHAT_IF {
                    left?;
                }
                let right = self.iv(b, trace).and_then(|(lo, hi)| {
                    if matches!(op, Op::Shl | Op::Shr) {
                        let result = interval_shift_count_traced(lo, hi, trace);
                        trace.capture(Check::CopyIntervalShift, u64::from(id), 0, result)
                    } else {
                        Ok((lo, hi))
                    }
                });
                let ((la, ha), (lb, hb)) = (left?, right?);
                match op {
                    Op::Add => return Ok(IntervalCandidate::Bound { range: (la + lb, ha + hb), limit: U32, part: 0 }),
                    Op::Sub => return Ok(IntervalCandidate::Subtract { lhs: (la, ha), rhs: (lb, hb) }),
                    Op::Mul => return Ok(IntervalCandidate::Bound { range: (la * lb, ha * hb), limit: U32, part: 0 }),
                    Op::MulHi => ((la * lb) >> 32, (ha * hb) >> 32),
                    Op::Shl => return Ok(IntervalCandidate::Bound { range: (la << (lb & 31), ha << (lb & 31)), limit: U32, part: 0 }),
                    Op::Shr => {
                        (la >> (lb & 31), ha >> (lb & 31))
                    }
                    Op::And => (0, ha.min(hb)),
                    Op::Or | Op::Xor => (0, (1u128 << (128 - ha.max(hb).leading_zeros())) - 1),
                    Op::Min => (la.min(lb), ha.min(hb)),
                    Op::Max => (la.max(lb), ha.max(hb)),
                }
            }
            Fnd::Mod(x, d) => {
                let ((lx, hx), (dv, _)) = operands::<WHAT_IF, _>(x, d, |child| self.iv(child, trace))?;
                if hx < dv { (lx, hx) } else { (0, dv - 1) }
            }
            Fnd::Div(x, d) => {
                let ((lx, hx), (dv, _)) = operands::<WHAT_IF, _>(x, d, |child| self.iv(child, trace))?;
                (lx / dv, hx / dv)
            }
            Fnd::Add64(a, b) => {
                let ((la, ha), (lb, hb)) = operands::<WHAT_IF, _>(a, b, |child| self.iv(child, trace))?;
                return Ok(IntervalCandidate::Bound { range: (la + lb, ha + hb), limit: u128::from(u64::MAX), part: 1 });
            }
            Fnd::Mul64(a, b) => {
                let ((la, ha), (lb, hb)) = operands::<WHAT_IF, _>(a, b, |child| self.iv(child, trace))?;
                return Ok(IntervalCandidate::Bound { range: (la * lb, ha * hb), limit: u128::from(u64::MAX), part: 1 });
            }
        };
        Ok(IntervalCandidate::Ready(range))
    }

    #[inline(always)]
    fn clip_interval(&mut self, id: u32, mut range: Interval) -> Interval {
        for &(n, hi) in &self.clip {
            if n == id {
                range.1 = range.1.min(hi);
                range.0 = range.0.min(range.1);
            }
        }
        self.memo.insert(id, range);
        range
    }
}

/// The exact linear form of a lowered expression over the six leaves: `terms[leaf] * leaf + konst`, or None (not affine).
type Linear = ([i128; 6], i128);

fn affine<const WHAT_IF: bool>(nodes: &[Fnd], id: u32) -> Option<Linear> {
    let mut memo = WHAT_IF.then(HashMap::new);
    affine_node::<WHAT_IF>(nodes, id, &mut memo)
}

#[inline]
fn affine_node<const WHAT_IF: bool>(
    nodes: &[Fnd], id: u32, memo: &mut Option<HashMap<u32, Option<Linear>>>,
) -> Option<Linear> {
    if let Some(&result) = memo.as_ref().and_then(|memo| memo.get(&id)) {
        return result;
    }
    let result = affine_form::<WHAT_IF>(nodes, id, memo);
    if let Some(memo) = memo {
        memo.insert(id, result);
    }
    result
}

fn affine_form<const WHAT_IF: bool>(
    nodes: &[Fnd], id: u32, memo: &mut Option<HashMap<u32, Option<Linear>>>,
) -> Option<Linear> {
    let mut t = [0i128; 6];
    match nodes[id as usize] {
        Fnd::Const(c) => return Some((t, i128::from(c))),
        Fnd::Leaf(l) => {
            t[l as usize] = 1;
            return Some((t, 0));
        }
        Fnd::Bin(Op::Add, a, b) | Fnd::Add64(a, b) => {
            let ((ta, ca), (tb, cb)) = (affine_node::<WHAT_IF>(nodes, a, memo)?, affine_node::<WHAT_IF>(nodes, b, memo)?);
            for k in 0..6 {
                t[k] = if WHAT_IF { ta[k].checked_add(tb[k])? } else { ta[k] + tb[k] };
            }
            return Some((t, if WHAT_IF { ca.checked_add(cb)? } else { ca + cb }));
        }
        Fnd::Bin(Op::Sub, a, b) => {
            let ((ta, ca), (tb, cb)) = (affine_node::<WHAT_IF>(nodes, a, memo)?, affine_node::<WHAT_IF>(nodes, b, memo)?);
            for k in 0..6 {
                t[k] = if WHAT_IF { ta[k].checked_sub(tb[k])? } else { ta[k] - tb[k] };
            }
            return Some((t, if WHAT_IF { ca.checked_sub(cb)? } else { ca - cb }));
        }
        Fnd::Bin(Op::Mul, a, b) | Fnd::Mul64(a, b) => {
            let ((ta, ca), (tb, cb)) = (affine_node::<WHAT_IF>(nodes, a, memo)?, affine_node::<WHAT_IF>(nodes, b, memo)?);
            let (scale, (tt, cc)) = if ta.iter().all(|&x| x == 0) { (ca, (tb, cb)) } else if tb.iter().all(|&x| x == 0) { (cb, (ta, ca)) } else { return None };
            for k in 0..6 {
                t[k] = if WHAT_IF { tt[k].checked_mul(scale)? } else { tt[k] * scale };
            }
            return Some((t, if WHAT_IF { cc.checked_mul(scale)? } else { cc * scale }));
        }
        Fnd::Bin(Op::Shl, a, b) => {
            let ((ta, ca), (tb, cb)) = (affine_node::<WHAT_IF>(nodes, a, memo)?, affine_node::<WHAT_IF>(nodes, b, memo)?);
            if !tb.iter().all(|&x| x == 0) {
                return None;
            }
            let s = 1i128 << (cb & 31);
            for k in 0..6 {
                t[k] = if WHAT_IF { ta[k].checked_mul(s)? } else { ta[k] * s };
            }
            return Some((t, if WHAT_IF { ca.checked_mul(s)? } else { ca * s }));
        }
        _ => {}
    }
    None
}

const COPY_STORE_ADDRESS: RowKey<'static> = copy_row("dispatch.proof.copy.store_address", "known operand of proved copy shape");
const COPY_STORE_SPAN: RowKey<'static> = copy_row("dispatch.proof.copy.store_span", "known operand of proved copy shape");
const COPY_STORE_NONEMPTY: RowKey<'static> = copy_row("dispatch.proof.copy.store_nonempty", "a program copy shape supplied");
const COPY_GUARD_FORM: RowKey<'static> = copy_row("dispatch.proof.copy.guard_form", "each proved guard");
const COPY_GUARD_LANE: RowKey<'static> = copy_row("dispatch.proof.copy.guard_lane", "comparison decoded");
const COPY_GUARD_RANK: RowKey<'static> = copy_row("dispatch.proof.copy.guard_rank", "guard lane expression lowered");
const COPY_GUARD_BOUND: RowKey<'static> = copy_row("dispatch.proof.copy.guard_bound", "guard comparison is a lane prefix");
const COPY_SOURCE_SLOT: RowKey<'static> = copy_row("dispatch.proof.copy.source_slot", "each dword of the copied element");
const COPY_SOURCE_LOAD: RowKey<'static> = copy_row("dispatch.proof.copy.source_load", "a store owns the dword");
const COPY_SOURCE_ADDRESS: RowKey<'static> = copy_row("dispatch.proof.copy.source_address", "the dword is supplied by a load");
const COPY_SOURCE_SPAN: RowKey<'static> = copy_row("dispatch.proof.copy.source_span", "known operand of proved copy shape");
const COPY_SOURCE_BUFFER_OFFSET: RowKey<'static> = copy_row("dispatch.proof.copy.source_buffer_offset", "plain vector buffer descriptor");

#[derive(Clone, Copy)]
enum CopyOperand {
    Store(u64),
    Source(u64),
    BufferOffset(u64),
}

impl CopyOperand {
    fn address_site(self) -> (RowKey<'static>, &'static str, u64) {
        match self {
            Self::Store(index) => (COPY_STORE_ADDRESS, "wifcomp.copy.store_address", index),
            Self::Source(index) => (COPY_SOURCE_ADDRESS, "wifcomp.copy.source_address", index),
            Self::BufferOffset(index) => (COPY_SOURCE_BUFFER_OFFSET, "wifcomp.copy.source_buffer_offset", index),
        }
    }

    fn span_site(self) -> (RowKey<'static>, &'static str, u64) {
        match self {
            Self::Store(index) => (COPY_STORE_SPAN, "wifcomp.copy.store_span", index),
            Self::Source(index) => (COPY_SOURCE_SPAN, "wifcomp.copy.source_span", index),
            Self::BufferOffset(index) => (COPY_SOURCE_BUFFER_OFFSET, "wifcomp.copy.source_buffer_offset", index),
        }
    }
}

struct CopyRecording<'slot, 'trace> {
    operand: CopyOperand,
    input: CopyEvaluationInput,
    evaluation: &'slot mut Option<Evaluation<'trace, On>>,
}

trait CopyOperandPolicy: EvaluationPolicy {
    type Recording<'slot, 'trace: 'slot>;

    fn begin_operand<'slot, 'trace: 'slot, const WHAT_IF: bool, const COPY_SEAL: bool>(
        recording: Self::Recording<'slot, 'trace>,
        trace: &'trace mut Trace<'_, WHAT_IF, COPY_SEAL>,
    ) -> Option<(CopyOperand, &'slot mut Evaluation<'trace, Self>)>;
}

impl CopyOperandPolicy for Off {
    type Recording<'slot, 'trace: 'slot> = ();

    #[inline(always)]
    fn begin_operand<'slot, 'trace: 'slot, const WHAT_IF: bool, const COPY_SEAL: bool>(
        _: (),
        _: &'trace mut Trace<'_, WHAT_IF, COPY_SEAL>,
    ) -> Option<(CopyOperand, &'slot mut Evaluation<'trace, Self>)> {
        None
    }
}

impl CopyOperandPolicy for On {
    type Recording<'slot, 'trace: 'slot> = CopyRecording<'slot, 'trace>;

    // Recursive operands can have evaluations of their own. Borrow the
    // batch for this operand at its deciding arm, until the caller adopts it.
    #[inline(always)]
    fn begin_operand<'slot, 'trace: 'slot, const WHAT_IF: bool, const COPY_SEAL: bool>(
        recording: CopyRecording<'slot, 'trace>,
        trace: &'trace mut Trace<'_, WHAT_IF, COPY_SEAL>,
    ) -> Option<(CopyOperand, &'slot mut Evaluation<'trace, Self>)> {
        let evaluation = trace.begin_copy_evaluation(recording.input);
        Some((recording.operand, recording.evaluation.insert(evaluation)))
    }
}

#[inline(always)]
fn adopt_copy_operand<T>(evaluation: Option<Evaluation<'_, On>>, result: T) -> T {
    match evaluation {
        Some(mut evaluation) => rdna::consume_decision!(On, &mut evaluation, "wifcomp.copy.operand.use", result),
        None => result,
    }
}

#[inline(always)]
fn decide_store_nonempty<'s, P: EvaluationPolicy, T>(stores: &'s [T], evaluation: &mut Evaluation<'_, P>) -> Result<&'s T, &'static str> {
    match stores.first().ok_or(why::STORE_LAYOUT) {
        Ok(value) => rdna::decide!(P, evaluation, "wifcomp.copy.store_nonempty.pass", Ok(value)),
        Err(reason) => Err(reason),
    }
}

#[inline(always)]
fn decide_guard_form<P: EvaluationPolicy>(node: Nd, evaluation: &mut Evaluation<'_, P>) -> Result<(CmpOp, Id, Id), &'static str> {
    match match node {
        Nd::Cmp(op, x, y) => Ok((op, x, y)),
        _ => Err(why::GUARD_RANK),
    } {
        Ok(value) => rdna::decide!(P, evaluation, "wifcomp.copy.guard_form.pass", Ok(value)),
        Err(reason) => Err(reason),
    }
}

#[inline(always)]
fn decide_guard_lane<P: EvaluationPolicy>(result: Result<u32, &'static str>, evaluation: &mut Evaluation<'_, P>) -> Result<u32, &'static str> {
    match result {
        Ok(value) => rdna::decide!(P, evaluation, "wifcomp.copy.guard_lane.pass", Ok(value)),
        Err(reason) => rdna::decide!(P, evaluation, "wifcomp.copy.guard_lane.fail", Err(reason)),
    }
}

#[inline(always)]
fn decide_guard_rank<P: EvaluationPolicy>(rank: bool, evaluation: &mut Evaluation<'_, P>) -> Result<(), &'static str> {
    match if rank { Ok(()) } else { Err(why::GUARD_RANK) } {
        Ok(value) => rdna::decide!(P, evaluation, "wifcomp.copy.guard_rank.pass", Ok(value)),
        Err(reason) => rdna::decide!(P, evaluation, "wifcomp.copy.guard_rank.fail", Err(reason)),
    }
}

#[inline(always)]
fn decide_guard_bound<P: EvaluationPolicy>(result: Result<u64, &'static str>, evaluation: &mut Evaluation<'_, P>) -> Result<u64, &'static str> {
    match result {
        Ok(value) => rdna::decide!(P, evaluation, "wifcomp.copy.guard_bound.pass", Ok(value)),
        Err(reason) => rdna::decide!(P, evaluation, "wifcomp.copy.guard_bound.fail", Err(reason)),
    }
}

#[inline(always)]
fn decide_source_slot<P: EvaluationPolicy>(slot: Option<(usize, usize)>, evaluation: &mut Evaluation<'_, P>) -> Result<(usize, usize), &'static str> {
    match slot.ok_or(why::STORES_GAP) {
        Ok(value) => rdna::decide!(P, evaluation, "wifcomp.copy.source_slot.pass", Ok(value)),
        Err(reason) => Err(reason),
    }
}

#[inline(always)]
fn decide_source_load<P: EvaluationPolicy>(node: Nd, evaluation: &mut Evaluation<'_, P>) -> Result<(Id, u16), &'static str> {
    match match node {
        Nd::Ld(addr, req) => Ok((addr, req)),
        _ => Err(why::EXPANSION),
    } {
        Ok(value) => rdna::decide!(P, evaluation, "wifcomp.copy.source_load.pass", Ok(value)),
        Err(reason) => Err(reason),
    }
}

/// The destination and source of one dispatch of a proved program. `user`: the dispatch's user data; `rsrc2`: its
/// COMPUTE_PGM_RSRC2; `groups` and `local`: the launch; `whole_groups`: the thread count the launch asked for is a whole number
/// of groups and no start offset was set. `word`: a dword of memory the walk holds (a constant buffer's), or why it does not.
pub fn dispatch_copy(shape: &CopyShape, user: &[u32], rsrc2: u32, groups: [u32; 3], local: [u32; 3], whole_groups: bool, word: &dyn Fn(u64) -> Result<u32, &'static str>) -> Result<Copied, &'static str> {
    dispatch_copy_with(shape, user, rsrc2, groups, local, whole_groups, word, &mut Trace::<false>::new(None, At { queue: 0, submit: 0, seq: 0, packet: 0 }))
}

use super::compute::At;
use super::issue::allwhy::what_if::{
    Outcome,
    wifcomp::{Check, CopyEvaluationInput, Domain, ProofTrace, Trace},
};

mod partition;
pub(in crate::gpu::native_frame) use partition::CopyPartition;
use partition::StrideSet;

pub(super) fn dispatch_copy_with<const WHAT_IF: bool, const COPY_SEAL: bool>(
    shape: &CopyShape, user: &[u32], rsrc2: u32, groups: [u32; 3], local: [u32; 3], whole_groups: bool,
    word: &dyn Fn(u64) -> Result<u32, &'static str>, trace: &mut Trace<'_, WHAT_IF, COPY_SEAL>,
) -> Result<Copied, &'static str> {
    dispatch_copy_inputs(shape, user, None, rsrc2, groups, local, whole_groups, word, trace)
}

pub(super) fn dispatch_copy_known<const WHAT_IF: bool, const COPY_SEAL: bool>(
    shape: &CopyShape, user: &[Option<u32>], rsrc2: u32, groups: [u32; 3], local: [u32; 3], whole_groups: bool,
    word: &dyn Fn(u64) -> Result<u32, &'static str>, trace: &mut Trace<'_, WHAT_IF, COPY_SEAL>,
) -> Result<Copied, &'static str> {
    dispatch_copy_inputs(shape, &[], Some(user), rsrc2, groups, local, whole_groups, word, trace)
}

fn dispatch_copy_inputs<const WHAT_IF: bool, const COPY_SEAL: bool>(
    shape: &CopyShape, user: &[u32], known_user: Option<&[Option<u32>]>, rsrc2: u32,
    groups: [u32; 3], local: [u32; 3], whole_groups: bool, word: &dyn Fn(u64) -> Result<u32, &'static str>,
    trace: &mut Trace<'_, WHAT_IF, COPY_SEAL>,
) -> Result<Copied, &'static str> {
    if WHAT_IF && shape.nodes.len() > 512 {
        return Err("copy_observation_budget");
    }
    let whole = whole_groups_traced(whole_groups, trace);
    // Vulkan VkDispatchIndirectCommand: "uint32_t x; uint32_t y; uint32_t z;"
    // COMPUTE_NUM_THREAD full counts are clamped to at least one below.
    if WHAT_IF {
        trace.result(Check::CopyWhole, &whole);
        let lanes = lanes_traced(groups, trace);
        let lanes = copy_partition(trace, Check::CopyLanes, 0, 0, CopyPartition::Groups, lanes);
        whole?;
        lanes?;
    } else {
        whole?;
        lanes_traced(groups, trace)?;
    }
    let l = [local[0].max(1), local[1].max(1), local[2].max(1)];
    // The system SGPRs follow the user data, one per enabled axis (RDNA2 ISA 3.12.2); VGPR0 to 2 hold the thread ids of the first
    // `TIDIG_COMP_CNT + 1` axes.
    let mut sys = [None; 3];
    let mut next = ((rsrc2 >> 1) & 0x1F) as u16;
    for (axis, s) in sys.iter_mut().enumerate() {
        if rsrc2 >> (7 + axis) & 1 != 0 {
            *s = Some(next);
            next += 1;
        }
    }
    let tid_comps = (((rsrc2 >> 11) & 3) as u8 + 1).min(3);
    let mut env = Env { shape, user, known_user, word, sys, tid_comps, vals: HashMap::new(), low: Vec::new(), lowered: HashMap::new() };
    let ext = [u64::from(l[0]), u64::from(l[1]), u64::from(l[2]), u64::from(groups[0]), u64::from(groups[1]), u64::from(groups[2])];

    // The stores: where each writes, as a linear form of the lanes.
    struct Shaped {
        base: u64,
        terms: [i128; 6],
        addr: u32,
        req: Req,
        data: Vec<Id>,
    }
    let mut shaped: Vec<Shaped> = Vec::new();
    let mut store_error = None;
    for (index, s) in shape.stores.iter().enumerate() {
        let mut probe = || -> Result<Shaped, &'static str> {
            let lowered = env.lower_operand(s.addr, Some(CopyOperand::Store(index as u64)), trace);
            if WHAT_IF && lowered == Err(why::USER_ABSENT) {
                env.observe_missing_store_stride(s, index, ext, trace);
            }
            let a = trace.capture(Check::CopyStoreAddress, index as u64, 0, lowered)?;
            let mut sp = Spans { nodes: &env.low, ext, clip: Vec::new(), memo: HashMap::new() };
            let span = sp.operand_interval(a, Some(CopyOperand::Store(index as u64)), trace);
            trace.capture(Check::CopyStoreSpan, index as u64, 0, span)?;
            let address = match trace.native_evaluation(COPY_AFFINE_STORE, "affine store address") {
                Some(mut evaluation) => affine_store_with::<WHAT_IF, _>(&env.low, a, &mut evaluation),
                None => affine_store_with::<WHAT_IF, _>(&env.low, a, &mut Evaluation::off()),
            };
            let (terms, konst) = copy_decision(trace, Check::CopyStoreAffine, index as u64, 0, "store_address_affine", address)?;
            Ok(Shaped { base: konst as u64, terms, addr: a, req: s.req, data: s.data.clone() })
        };
        match probe() {
            Ok(store) => shaped.push(store),
            Err(error) if WHAT_IF => { store_error.get_or_insert(error); }
            Err(error) => return Err(error),
        }
    }
    if WHAT_IF && let Some(error) = store_error {
        return Err(error);
    }
    // The layout: the steps of the leaves that count more than one value form a dense mixed-radix address, the smallest step first.
    let first = copy_seal!(trace, COPY_STORE_NONEMPTY, "wifcomp.copy.store_nonempty", 0, decide_store_nonempty(&shaped));
    let first = trace.copy_capture(Check::CopyStoreNonempty, 0, 0, first)?;
    let agreement = shaped.iter().try_for_each(|s| store_agree_traced(&s.terms, &first.terms, trace));
    copy_partition(trace, Check::CopyStoreAgree, 0, 0, CopyPartition::Agreement(shaped.len() > 1), agreement)?;
    let mut digits: Vec<Digit> = Vec::new();
    for leaf in 0..6usize {
        if ext[leaf] > 1 {
            let c = first.terms[leaf];
            let aligned = match trace.native_evaluation(COPY_COEFFICIENT, "affine lane coefficient") {
                Some(mut evaluation) => store_coefficient_with(c, &mut evaluation),
                None => store_coefficient(c),
            }.then_some(()).ok_or(why::STORE_LAYOUT);
            copy_decision(trace, Check::CopyStoreCoeff, leaf as u64, 0, "store_dword_coefficient", aligned)?;
            digits.push(Digit { leaf: leaf as u8, coeff: c as u64, extent: ext[leaf] });
        }
    }
    digits.sort_by_key(|d| d.coeff);
    let lanes = if WHAT_IF {
        ext.iter().try_fold(1u64, |total, &count| total.checked_mul(count)).ok_or("copy_observation_budget")?
    } else {
        ext.iter().product()
    };
    let elem = match digits.first() {
        Some(d) => d.coeff,
        // One lane: the element is what its stores write.
        None => shaped.iter().map(|s| 4 * s.data.len() as u64).sum(),
    };
    let mut step = elem;
    for d in &digits {
        let dense = store_dense_step_traced(d.coeff, step, trace);
        copy_partition(trace, Check::CopyStoreStep, u64::from(d.leaf), 0, CopyPartition::Coefficient(step), dense)?;
        let next = store_next_step_traced(step, d.extent, trace);
        step = copy_partition(trace, Check::CopyStoreStep, u64::from(d.leaf), 1, CopyPartition::StepExtent(step), next)?;
    }
    // The dwords of one element are tiled exactly by the stores' dwords.
    let dmin = shaped.iter().map(|s| s.base).min().unwrap_or(0);
    let slots = elem / 4;
    // A very large stride can imply an enormous, necessarily incomplete
    // tile. Replay checks its actual writes with at most one entry per dword.
    let sparse = WHAT_IF && slots > shape.stores.iter().map(|s| s.data.len() as u64).sum();
    let mut sparse_owner = WHAT_IF.then(HashMap::new);
    let mut owner: Vec<Option<(usize, usize)>> = if sparse { Vec::new() } else { vec![None; slots as usize] };
    for (si, s) in shaped.iter().enumerate() {
        for k in 0..s.data.len() {
            let pos = s.base + 4 * k as u64 - dmin;
            let slot = if sparse {
                (pos / 4 < slots).then(|| sparse_owner.as_mut().unwrap().entry(pos / 4).or_insert(None))
            } else {
                owner.get_mut((pos / 4) as usize)
            };
            let vacant = match trace.native_evaluation(COPY_TILE_VACANCY, "store dword tile vacancy") {
                Some(mut evaluation) => tile_vacancy_with(slot, pos, &mut evaluation),
                None => tile_vacancy_with(slot, pos, &mut Evaluation::off()),
            };
            *copy_partition(trace, Check::CopyStoreTile, (si as u64) << 32 | k as u64, 0,
                CopyPartition::Tile(slots), vacant)? = Some((si, k));
        }
    }
    if sparse {
        // Each visit wrote a distinct valid slot; the map cannot cover the tile.
        store_tile_completion(false, trace)?;
    } else {
        store_tiles_complete(&owner, trace)?;
    }
    // The rank of a lane in that layout: an expression equal to it (a guard, a buffer index) is the lane's place.
    let rank_terms: Vec<i128> = (0..6).map(|k| digits.iter().find(|d| d.leaf as usize == k).map_or(0, |d| i128::from(d.coeff / elem))).collect();
    // An expression is the lane's rank when it is that linear form and its 32-bit operations cannot wrap.
    let is_rank = |nodes: &[Fnd], id: u32, trace: &mut Trace<'_, WHAT_IF, COPY_SEAL>| {
        // A leaf that counts one value (a launch of one group, say) is 0 whatever its step: only the leaves that count more matter.
        // A refused interval leaves no safe affine arithmetic for the replay
        // visitor. Keep the native order for the strict copy proof.
        if WHAT_IF && (Spans { nodes, ext, clip: Vec::new(), memo: HashMap::new() }).iv(id, trace).is_err() {
            return false;
        }
        affine::<WHAT_IF>(nodes, id).is_some_and(|(t, c)| c == 0 && (0..6).all(|k| ext[k] <= 1 || t[k] == rank_terms[k]))
            && (WHAT_IF || (Spans { nodes, ext, clip: Vec::new(), memo: HashMap::new() }).iv(id, trace).is_ok())
    };

    // The lanes that store: every guard keeps a prefix (`rank < n`), and a buffer store drops what is out of its descriptor's range.
    let mut elements = lanes;
    for (index, &g) in shape.guards.iter().enumerate() {
        let index = index as u64;
        let compare = copy_seal!(trace, COPY_GUARD_FORM, "wifcomp.copy.guard_form", index, decide_guard_form(shape.nodes[g as usize]));
        let (op, x, y) = trace.copy_capture(Check::CopyGuardForm, index, 0, compare)?;
        let (lane, bound, inclusive) = match op {
            CmpOp::Lt => (x, y, false),
            CmpOp::Le => (x, y, true),
            CmpOp::Gt => (y, x, false),
            CmpOp::Ge => (y, x, true),
        };
        let lane = env.lower(lane, trace);
        let lane = copy_seal!(trace, COPY_GUARD_LANE, "wifcomp.copy.guard_lane", index, decide_guard_lane(lane));
        let lane = trace.copy_capture(Check::CopyGuardLane, index, 0, lane)?;
        let rank = is_rank(&env.low, lane, trace);
        let rank = copy_seal!(trace, COPY_GUARD_RANK, "wifcomp.copy.guard_rank", index, decide_guard_rank(rank));
        copy_decision(trace, Check::CopyGuardRank, index, 0, "guard_uses_store_lane_rank", rank)?;
        let bound = env.uni(bound, trace);
        let bound = copy_seal!(trace, COPY_GUARD_BOUND, "wifcomp.copy.guard_bound", index, decide_guard_bound(bound));
        let bound = trace.copy_capture(Check::CopyGuardBound, index, 0, bound)?;
        let end = guard_bound_end_traced(bound, inclusive, trace);
        let bound = trace.copy_capture(Check::CopyGuardBoundEnd, index, 0, end)?;
        elements = elements.min(bound);
    }
    for (index, s) in shaped.iter().enumerate() {
        let index = index as u64;
        if let Req::Buf { vs, dwords, typed, inner, idx, .. } = s.req {
            let descriptor = env.user_v(vs, COPY_STORE_DESCRIPTOR, trace);
            if WHAT_IF && matches!(descriptor, Err(why::USER_ABSENT)) {
                env.observe_missing_store_extent(vs, s.base, typed, dwords, index, trace);
            }
            let v = copy_decision(trace, Check::CopyStoreDesc, index, 0, "store_descriptor_read", descriptor)?;
            let flags = buffer_flags_with(&v, typed, dwords, Check::CopyStoreDescFlags, index, trace);
            trace.copy_capture(Check::CopyStoreDescFlags, index, 0, flags)?;
            // The store of rank `r` writes in range when its last byte is inside the descriptor's extent, and (a record-strided access)
            // its offset in the record fits the stride.
            let (_, konst) = (0, s.base);
            let reach = konst.saturating_sub(v.base);
            let base = store_descriptor_base_traced(v.base, konst, trace);
            copy_decision(trace, Check::CopyStoreBase, index, 0, "store_at_or_above_base", base)?;
            let ext_bytes = v.extent();
            let last_dw = 4 * u64::from(dwords);
            let starts_in_extent = match trace.native_evaluation(COPY_FIRST_STORE, "first descriptor store") {
                Some(mut evaluation) => first_store_in_extent_with(reach, last_dw, ext_bytes, &mut evaluation),
                None => first_store_in_extent(reach, last_dw, ext_bytes),
            };
            if WHAT_IF {
                trace.copy_predicate(Check::CopyStoreExtent, index, 0,
                    Outcome::Selector { taken: starts_in_extent, route: "first_store_in_descriptor" }, None);
            }
            if !starts_in_extent {
                elements = 0;
            } else {
                elements = elements.min((ext_bytes - reach - last_dw) / elem + 1);
            }
            let checks_stride = v.stride != 0 && (idx || v.oob_select == 0);
            if WHAT_IF {
                trace.copy_predicate(Check::CopyStoreStride, index, 3,
                    Outcome::Selector { taken: checks_stride, route: "store_checks_record_stride" }, None);
            }
            if checks_stride {
                let inner = env.lower(inner, trace);
                let inner = copy_decision(trace, Check::CopyStoreStride, index, 0, "store_record_offset_lowered", inner)?;
                let mut sp = Spans { nodes: &env.low, ext, clip: Vec::new(), memo: HashMap::new() };
                let span = sp.iv(inner, trace);
                let (_, hi) = copy_decision(trace, Check::CopyStoreStride, index, 1, "store_record_offset_span", span)?;
                let inside = store_record_end_traced(hi, last_dw, v.stride, trace);
                copy_decision(trace, Check::CopyStoreStride, index, 2, "store_fits_record_stride", inside)?;
            } else if WHAT_IF {
                trace.copy_predicate(Check::CopyStoreStride, index, 0,
                    super::issue::allwhy::what_if::Outcome::NotApplicable("descriptor_does_not_check_record_stride"), None);
            }
        }
    }
    let populated = elements_traced(elements, trace);
    copy_partition(trace, Check::CopyElements, 0, 0, CopyPartition::Elements, populated)?;
    let len = if WHAT_IF {
        elements.checked_mul(elem).ok_or("copy_observation_budget")?
    } else {
        elements * elem
    };
    if WHAT_IF && dmin.checked_add(len).is_none() {
        return Err("copy_observation_budget");
    }
    let dst = GuestRange { base: dmin, len };
    let within_budget = limit_traced(dst.len, trace);
    copy_partition(trace, Check::CopyLimit, 0, 0, CopyPartition::Limit, within_budget)?;
    // The lanes that run, as clips on every expression equal to the rank.
    let mut clips: Vec<(u32, u128)> = Vec::new();
    // The sources: for each dword of the element, the address of the dword it holds, and the range every lane reads it in.
    let mut words: Vec<u32> = Vec::new();
    let (mut lo, mut hi) = (u64::MAX, 0u64);
    for (index, slot) in owner.iter().enumerate() {
        let index = index as u64;
        let (si, k) = source_slot(*slot, index, trace)?;
        let ld = shaped[si].data[k];
        let load = copy_seal!(trace, COPY_SOURCE_LOAD, "wifcomp.copy.source_load", index, decide_source_load(shape.nodes[ld as usize]));
        let (addr, r) = trace.copy_capture(Check::CopySourceLoad, index, 0, load)?;
        let a = env.lower_operand(addr, Some(CopyOperand::Source(index)), trace);
        let a = trace.capture(Check::CopySourceAddress, index, 0, a)?;
        // Every expression the dispatch lowered that is the lane's rank is cut to the lanes that run.
        clips.clear();
        for id in 0..env.low.len() as u32 {
            if matches!(env.low[id as usize], Fnd::Const(_)) {
                continue;
            }
            if is_rank(&env.low, id, trace) {
                clips.push((id, u128::from(elements) - 1));
            }
        }
        let mut sp = Spans { nodes: &env.low, ext, clip: clips.clone(), memo: HashMap::new() };
        let range = sp.operand_interval(a, Some(CopyOperand::Source(index)), trace);
        let (alo, ahi) = trace.capture(Check::CopySourceSpan, index, 0, range)?;
        match shape.reqs[r as usize] {
            Req::None => {}
            Req::SBuf { vs, off, dwords } => {
                let result = env.user_v(vs, COPY_SOURCE_DESCRIPTOR, trace);
                let v = trace.copy_capture(Check::CopySourceDesc, index, 0, result)?;
                let addressing = buffer_flags_with(&v, false, dwords, Check::CopySourceDescFlags, index, trace);
                trace.copy_capture(Check::CopySourceDescFlags, index, 0, addressing)?;
                let bytes = match trace.native_evaluation(COPY_SOURCE_SCALAR_SIZE, "source scalar V# bound") {
                    Some(mut evaluation) => source_scalar_size_with(&v, &mut evaluation),
                    None => source_scalar_size_with(&v, &mut Evaluation::off()),
                };
                let bytes = trace.copy_capture(Check::CopySourceBufferSize, index, 0, bytes)?;
                let inside = source_scalar_extent_traced(off, dwords, bytes, trace);
                trace.copy_capture(Check::CopySourceExtent, index, 0, inside)?;
            }
            Req::Buf { vs, off, inner, dwords, idx, typed } => {
                let result = env.user_v(vs, COPY_SOURCE_DESCRIPTOR, trace);
                let v = trace.copy_capture(Check::CopySourceDesc, index, 0, result)?;
                let flags = buffer_flags_with(&v, typed, dwords, Check::CopySourceDescFlags, index, trace);
                trace.copy_capture(Check::CopySourceDescFlags, index, 0, flags)?;
                let off = env.lower_operand(off, Some(CopyOperand::BufferOffset(index << 2)), trace);
                let off = trace.capture(Check::CopySourceBufferOffset, index, 0, off)?;
                let inner = env.lower_operand(inner, Some(CopyOperand::BufferOffset((index << 2) | 1)), trace);
                let inner = trace.capture(Check::CopySourceBufferOffset, index, 1, inner)?;
                let mut sp = Spans { nodes: &env.low, ext, clip: clips.clone(), memo: HashMap::new() };
                let span = sp.operand_interval(off, Some(CopyOperand::BufferOffset((index << 2) | 2)), trace);
                let (_, off_hi) = trace.capture(Check::CopySourceBufferOffset, index, 2, span)?;
                let span = sp.operand_interval(inner, Some(CopyOperand::BufferOffset((index << 2) | 3)), trace);
                let (_, inner_hi) = trace.capture(Check::CopySourceBufferOffset, index, 3, span)?;
                // A read in range returns the memory's words, anything else returns zero (RDNA2 ISA 8.1.5, Table 35): every lane's
                // access must end inside the descriptor, and inside its record when the range rule checks the offset against the stride.
                let inside = source_vector_extent_traced(off_hi, dwords, v.extent(), trace);
                trace.copy_capture(Check::CopySourceExtent, index, 1, inside)?;
                if v.stride != 0 && (idx || v.oob_select == 0) {
                    let inside = source_record_end_traced(inner_hi, dwords, v.stride, trace);
                    trace.copy_capture(Check::CopySourceStride, index, 0, inside)?;
                } else if WHAT_IF {
                    trace.copy_predicate(Check::CopySourceStride, index, 0,
                        super::issue::allwhy::what_if::Outcome::NotApplicable("descriptor_does_not_check_record_stride"), None);
                }
            }
        }
        let alo = source_endpoint(alo, index, 0, trace)?;
        let ahi = source_endpoint(ahi, index, 1, trace)?;
        lo = lo.min(alo);
        if WHAT_IF && ahi.checked_add(4).is_none() {
            return Err("copy_observation_budget");
        }
        hi = hi.max(ahi + 4);
        words.push(a);
    }
    source_nonempty(lo, hi, trace)?;
    let src = GuestRange { base: lo, len: hi - lo };
    let overlap = overlap_traced(dst, src, trace);
    copy_partition(trace, Check::CopyOverlap, 0, 0, CopyPartition::Overlap, overlap)?;
    let _ = shaped.iter().map(|s| s.addr).count();
    Ok(Copied { dst, src, elem, digits, words, nodes: env.low })
}

// The shadow records an exact specimen and the covering partition of this
// predicate's input. The partition is conditioned on reaching the predicate;
// it does not claim any otherwise unproved launch or address is legal.
#[inline(always)]
fn copy_partition<const WHAT_IF: bool, const COPY_SEAL: bool, T>(
    trace: &mut Trace<'_, WHAT_IF, COPY_SEAL>, rule: Check, index: u64, part: u8, partition: CopyPartition,
    result: Result<T, &'static str>,
) -> Result<T, &'static str> {
    if WHAT_IF {
        trace.copy_predicate(rule, index, part, Outcome::WifComp(Domain::CopyProof(partition)),
            result.as_ref().err().copied());
    }
    if WHAT_IF && let Some(route) = partition.decision_route() {
        return copy_decision(trace, rule, index, part, route, result);
    }
    trace.copy_capture(rule, index, part, result)
}

/// Rule and part identify the predicate even when replay qualifies its
/// verdict as assumed or tainted. The selector names the actual decision.
#[inline(always)]
fn copy_decision<const WHAT_IF: bool, const COPY_SEAL: bool, T>(
    trace: &mut Trace<'_, WHAT_IF, COPY_SEAL>, rule: Check, index: u64, part: u8, route: &'static str,
    result: Result<T, &'static str>,
) -> Result<T, &'static str> {
    if WHAT_IF {
        let reason = result.as_ref().err().copied();
        if matches!(reason, Some(why::USER_ABSENT | why::CONSTANT_UNREAD | "copy_observation_budget")) {
            return trace.copy_capture(rule, index, part, result);
        }
        trace.copy_predicate(rule, index, part, Outcome::Selector { taken: result.is_ok(), route }, reason);
    }
    result
}

use rdna::seal::{Evaluation, EvaluationPolicy, Off, On, RowKey};

const fn copy_site(owner: &'static str, check: &'static str, prerequisite: &'static str) -> RowKey<'static> {
    RowKey { family: "wifcomp", owner, check, part: "0", prerequisite }
}

const COPY_INTERVAL_BOUND: RowKey<'static> = copy_site(
    "copyproof.rs::Spans::iv", "dispatch.proof.copy.interval.wrap", "lowered address has a representable child interval",
);

#[inline(always)]
fn interval_bound_traced<const WHAT_IF: bool, const COPY_SEAL: bool>(range: (u128, u128), limit: u128, trace: &mut Trace<'_, WHAT_IF, COPY_SEAL>) -> Result<(u128, u128), &'static str> {
    if let Some(mut evaluation) = trace.native_evaluation(COPY_INTERVAL_BOUND, "interval_bound") {
        return interval_bound_with(range, limit, &mut evaluation);
    }
    interval_bound_with(range, limit, &mut Evaluation::off())
}

#[inline(always)]
fn interval_bound_with<P: EvaluationPolicy>(range: (u128, u128), limit: u128, evaluation: &mut Evaluation<'_, P>) -> Result<(u128, u128), &'static str> {
    let result = decide_interval_bound(range, limit, evaluation);
    rdna::consume_decision!(P, evaluation, "wifcomp.copy.interval_bound.use", result)
}

#[inline(always)]
fn decide_interval_bound<P: EvaluationPolicy>(range: (u128, u128), limit: u128, evaluation: &mut Evaluation<'_, P>) -> Result<(u128, u128), &'static str> {
    if interval_fits(range, limit) {
        return rdna::decide!(P, evaluation, "wifcomp.copy.interval_bound.pass", Ok(range));
    }
    rdna::decide!(P, evaluation, "wifcomp.copy.interval_bound.fail", Err(why::WRAP))
}

#[inline(always)]
fn interval_fits(range: Interval, limit: u128) -> bool {
    range.1 <= limit
}

const COPY_INTERVAL_SUBTRACT: RowKey<'static> = copy_site(
    "copyproof.rs::Spans::iv", "dispatch.proof.copy.interval.wrap", "lowered address has a representable child interval",
);

#[inline(always)]
fn interval_subtract_traced<const WHAT_IF: bool, const COPY_SEAL: bool>(lhs: (u128, u128), rhs: (u128, u128), trace: &mut Trace<'_, WHAT_IF, COPY_SEAL>) -> Result<(u128, u128), &'static str> {
    if let Some(mut evaluation) = trace.native_evaluation(COPY_INTERVAL_SUBTRACT, "interval_subtract") {
        return interval_subtract_with(lhs, rhs, &mut evaluation);
    }
    interval_subtract_with(lhs, rhs, &mut Evaluation::off())
}

#[inline(always)]
fn interval_subtract_with<P: EvaluationPolicy>(lhs: (u128, u128), rhs: (u128, u128), evaluation: &mut Evaluation<'_, P>) -> Result<(u128, u128), &'static str> {
    let result = decide_interval_subtract(lhs, rhs, evaluation);
    rdna::consume_decision!(P, evaluation, "wifcomp.copy.interval_subtract.use", result)
}

#[inline(always)]
fn decide_interval_subtract<P: EvaluationPolicy>(lhs: (u128, u128), rhs: (u128, u128), evaluation: &mut Evaluation<'_, P>) -> Result<(u128, u128), &'static str> {
    if interval_can_subtract(lhs, rhs) {
        return rdna::decide!(P, evaluation, "wifcomp.copy.interval_subtract.pass", Ok((lhs.0 - rhs.1, lhs.1 - rhs.0)));
    }
    rdna::decide!(P, evaluation, "wifcomp.copy.interval_subtract.fail", Err(why::WRAP))
}

#[inline(always)]
fn interval_can_subtract(lhs: Interval, rhs: Interval) -> bool {
    lhs.0 >= rhs.1
}

const COPY_INTERVAL_SHIFT_COUNT: RowKey<'static> = copy_site(
    "copyproof.rs::Spans::iv", "dispatch.proof.copy.interval.shift", "lowered shift has a representable count interval",
);

#[inline(always)]
fn interval_shift_count_traced<const WHAT_IF: bool, const COPY_SEAL: bool>(lo: u128, hi: u128, trace: &mut Trace<'_, WHAT_IF, COPY_SEAL>) -> Result<(u128, u128), &'static str> {
    if let Some(mut evaluation) = trace.native_evaluation(COPY_INTERVAL_SHIFT_COUNT, "interval_shift_count") {
        return interval_shift_count_with(lo, hi, &mut evaluation);
    }
    interval_shift_count_with(lo, hi, &mut Evaluation::off())
}

#[inline(always)]
fn interval_shift_count_with<P: EvaluationPolicy>(lo: u128, hi: u128, evaluation: &mut Evaluation<'_, P>) -> Result<(u128, u128), &'static str> {
    let result = decide_interval_shift_count(lo, hi, evaluation);
    rdna::consume_decision!(P, evaluation, "wifcomp.copy.interval_shift_count.use", result)
}

#[inline(always)]
fn decide_interval_shift_count<P: EvaluationPolicy>(lo: u128, hi: u128, evaluation: &mut Evaluation<'_, P>) -> Result<(u128, u128), &'static str> {
    if let Some(value) = (lo == hi).then_some((lo, hi)) {
        return rdna::decide!(P, evaluation, "wifcomp.copy.interval_shift_count.pass", Ok(value));
    }
    rdna::decide!(P, evaluation, "wifcomp.copy.interval_shift_count.fail", Err(why::SHIFT))
}

const COPY_UNIFORM_ADD: RowKey<'static> = copy_site(
    "copyproof.rs::Env::lower/uni", "dispatch.proof.copy.address.arithmetic", "lane-uniform address uses 64-bit addition or multiplication",
);

#[inline(always)]
fn uniform_add_traced<const WHAT_IF: bool, const COPY_SEAL: bool>(a: u64, c: u64, trace: &mut Trace<'_, WHAT_IF, COPY_SEAL>) -> Result<u64, &'static str> {
    if let Some(mut evaluation) = trace.native_evaluation(COPY_UNIFORM_ADD, "uniform_add") {
        return uniform_add_with(a, c, &mut evaluation);
    }
    uniform_add_with(a, c, &mut Evaluation::off())
}

#[inline(always)]
fn uniform_add_with<P: EvaluationPolicy>(a: u64, c: u64, evaluation: &mut Evaluation<'_, P>) -> Result<u64, &'static str> {
    let result = decide_uniform_add(a, c, evaluation);
    rdna::consume_decision!(P, evaluation, "wifcomp.copy.uniform_add.use", result)
}

#[inline(always)]
fn decide_uniform_add<P: EvaluationPolicy>(a: u64, c: u64, evaluation: &mut Evaluation<'_, P>) -> Result<u64, &'static str> {
    if let Some(value) = a.checked_add(c) {
        return rdna::decide!(P, evaluation, "wifcomp.copy.uniform_add.pass", Ok(value));
    }
    rdna::decide!(P, evaluation, "wifcomp.copy.uniform_add.fail", Err(why::WRAP))
}

const COPY_UNIFORM_MUL: RowKey<'static> = copy_site(
    "copyproof.rs::Env::lower/uni", "dispatch.proof.copy.address.arithmetic", "lane-uniform address uses 64-bit addition or multiplication",
);

#[inline(always)]
fn uniform_mul_traced<const WHAT_IF: bool, const COPY_SEAL: bool>(a: u64, c: u64, trace: &mut Trace<'_, WHAT_IF, COPY_SEAL>) -> Result<u64, &'static str> {
    if let Some(mut evaluation) = trace.native_evaluation(COPY_UNIFORM_MUL, "uniform_mul") {
        return uniform_mul_with(a, c, &mut evaluation);
    }
    uniform_mul_with(a, c, &mut Evaluation::off())
}

#[inline(always)]
fn uniform_mul_with<P: EvaluationPolicy>(a: u64, c: u64, evaluation: &mut Evaluation<'_, P>) -> Result<u64, &'static str> {
    let result = decide_uniform_mul(a, c, evaluation);
    rdna::consume_decision!(P, evaluation, "wifcomp.copy.uniform_mul.use", result)
}

#[inline(always)]
fn decide_uniform_mul<P: EvaluationPolicy>(a: u64, c: u64, evaluation: &mut Evaluation<'_, P>) -> Result<u64, &'static str> {
    if let Some(value) = a.checked_mul(c) {
        return rdna::decide!(P, evaluation, "wifcomp.copy.uniform_mul.pass", Ok(value));
    }
    rdna::decide!(P, evaluation, "wifcomp.copy.uniform_mul.fail", Err(why::WRAP))
}

const COPY_UNIFORM_NONZERO_DIVISOR: RowKey<'static> = copy_site(
    "copyproof.rs::Env::lower/uni", "dispatch.proof.copy.address.divisor", "address node uses the proved quotient or remainder",
);

#[inline(always)]
fn uniform_nonzero_divisor_traced<const WHAT_IF: bool, const COPY_SEAL: bool>(d: u64, trace: &mut Trace<'_, WHAT_IF, COPY_SEAL>) -> Result<u64, &'static str> {
    if let Some(mut evaluation) = trace.native_evaluation(COPY_UNIFORM_NONZERO_DIVISOR, "uniform_nonzero_divisor") {
        return uniform_nonzero_divisor_with(d, &mut evaluation);
    }
    uniform_nonzero_divisor_with(d, &mut Evaluation::off())
}

#[inline(always)]
fn uniform_nonzero_divisor_with<P: EvaluationPolicy>(d: u64, evaluation: &mut Evaluation<'_, P>) -> Result<u64, &'static str> {
    let result = decide_uniform_nonzero_divisor(d, evaluation);
    rdna::consume_decision!(P, evaluation, "wifcomp.copy.uniform_nonzero_divisor.use", result)
}

#[inline(always)]
fn decide_uniform_nonzero_divisor<P: EvaluationPolicy>(d: u64, evaluation: &mut Evaluation<'_, P>) -> Result<u64, &'static str> {
    if let Some(value) = (d != 0).then_some(d) {
        return rdna::decide!(P, evaluation, "wifcomp.copy.uniform_nonzero_divisor.pass", Ok(value));
    }
    rdna::decide!(P, evaluation, "wifcomp.copy.uniform_nonzero_divisor.fail", Err(why::MODULUS_ZERO))
}

const COPY_UNIFORM_READ_STRIDE: RowKey<'static> = copy_site(
    "copyproof.rs::Env::lower/uni", "dispatch.proof.copy.address.read_stride", "lane-uniform strided access with record-offset check",
);

#[inline(always)]
fn uniform_read_stride_traced<const WHAT_IF: bool, const COPY_SEAL: bool>(inner: u64, size: u128, stride: u32, trace: &mut Trace<'_, WHAT_IF, COPY_SEAL>) -> Result<(), &'static str> {
    if let Some(mut evaluation) = trace.native_evaluation(COPY_UNIFORM_READ_STRIDE, "uniform_read_stride") {
        return uniform_read_stride_with(inner, size, stride, &mut evaluation);
    }
    uniform_read_stride_with(inner, size, stride, &mut Evaluation::off())
}

#[inline(always)]
fn uniform_read_stride_with<P: EvaluationPolicy>(inner: u64, size: u128, stride: u32, evaluation: &mut Evaluation<'_, P>) -> Result<(), &'static str> {
    let result = decide_uniform_read_stride(inner, size, stride, evaluation);
    rdna::consume_decision!(P, evaluation, "wifcomp.copy.uniform_read_stride.use", result)
}

#[inline(always)]
fn decide_uniform_read_stride<P: EvaluationPolicy>(inner: u64, size: u128, stride: u32, evaluation: &mut Evaluation<'_, P>) -> Result<(), &'static str> {
    if let Some(value) = (u128::from(inner) + size <= u128::from(stride)).then_some(()) {
        return rdna::decide!(P, evaluation, "wifcomp.copy.uniform_read_stride.pass", Ok(value));
    }
    rdna::decide!(P, evaluation, "wifcomp.copy.uniform_read_stride.fail", Err(why::SOURCE_RANGE))
}

const COPY_UNIFORM_SCALAR_EXTENT: RowKey<'static> = copy_site(
    "copyproof.rs::Env::lower/uni", "dispatch.proof.copy.address.read_extent", "lane-uniform descriptor or offset available",
);

#[inline(always)]
fn uniform_scalar_extent_traced<const WHAT_IF: bool, const COPY_SEAL: bool>(off: u32, dwords: u8, bytes: u64, trace: &mut Trace<'_, WHAT_IF, COPY_SEAL>) -> Result<(), &'static str> {
    if let Some(mut evaluation) = trace.native_evaluation(COPY_UNIFORM_SCALAR_EXTENT, "uniform_scalar_extent") {
        return uniform_scalar_extent_with(off, dwords, bytes, &mut evaluation);
    }
    uniform_scalar_extent_with(off, dwords, bytes, &mut Evaluation::off())
}

#[inline(always)]
fn uniform_scalar_extent_with<P: EvaluationPolicy>(off: u32, dwords: u8, bytes: u64, evaluation: &mut Evaluation<'_, P>) -> Result<(), &'static str> {
    let result = decide_uniform_scalar_extent(off, dwords, bytes, evaluation);
    rdna::consume_decision!(P, evaluation, "wifcomp.copy.uniform_scalar_extent.use", result)
}

#[inline(always)]
fn decide_uniform_scalar_extent<P: EvaluationPolicy>(off: u32, dwords: u8, bytes: u64, evaluation: &mut Evaluation<'_, P>) -> Result<(), &'static str> {
    if let Some(value) = (u64::from(off) + 4 * u64::from(dwords) <= bytes).then_some(()) {
        return rdna::decide!(P, evaluation, "wifcomp.copy.uniform_scalar_extent.pass", Ok(value));
    }
    rdna::decide!(P, evaluation, "wifcomp.copy.uniform_scalar_extent.fail", Err(why::CONSTANT_BUFFER))
}

const COPY_UNIFORM_VECTOR_EXTENT: RowKey<'static> = copy_site(
    "copyproof.rs::Env::lower/uni", "dispatch.proof.copy.address.read_extent", "lane-uniform descriptor or offset available",
);

#[inline(always)]
fn uniform_vector_extent_traced<const WHAT_IF: bool, const COPY_SEAL: bool>(off: u64, size: u128, bytes: u64, trace: &mut Trace<'_, WHAT_IF, COPY_SEAL>) -> Result<(), &'static str> {
    if let Some(mut evaluation) = trace.native_evaluation(COPY_UNIFORM_VECTOR_EXTENT, "uniform_vector_extent") {
        return uniform_vector_extent_with(off, size, bytes, &mut evaluation);
    }
    uniform_vector_extent_with(off, size, bytes, &mut Evaluation::off())
}

#[inline(always)]
fn uniform_vector_extent_with<P: EvaluationPolicy>(off: u64, size: u128, bytes: u64, evaluation: &mut Evaluation<'_, P>) -> Result<(), &'static str> {
    let result = decide_uniform_vector_extent(off, size, bytes, evaluation);
    rdna::consume_decision!(P, evaluation, "wifcomp.copy.uniform_vector_extent.use", result)
}

#[inline(always)]
fn decide_uniform_vector_extent<P: EvaluationPolicy>(off: u64, size: u128, bytes: u64, evaluation: &mut Evaluation<'_, P>) -> Result<(), &'static str> {
    if let Some(value) = (u128::from(off) + size <= u128::from(bytes)).then_some(()) {
        return rdna::decide!(P, evaluation, "wifcomp.copy.uniform_vector_extent.pass", Ok(value));
    }
    rdna::decide!(P, evaluation, "wifcomp.copy.uniform_vector_extent.fail", Err(why::SOURCE_RANGE))
}

const COPY_THREAD_AXIS: RowKey<'static> = copy_site(
    "copyproof.rs::Env::lower/uni", "dispatch.proof.copy.address.lane", "address node reads a system SGPR or thread ID",
);

#[inline(always)]
fn thread_axis_traced<const WHAT_IF: bool, const COPY_SEAL: bool>(axis: u8, components: u8, trace: &mut Trace<'_, WHAT_IF, COPY_SEAL>) -> Result<(), &'static str> {
    if let Some(mut evaluation) = trace.native_evaluation(COPY_THREAD_AXIS, "thread_axis") {
        return thread_axis_with(axis, components, &mut evaluation);
    }
    thread_axis_with(axis, components, &mut Evaluation::off())
}

#[inline(always)]
fn thread_axis_with<P: EvaluationPolicy>(axis: u8, components: u8, evaluation: &mut Evaluation<'_, P>) -> Result<(), &'static str> {
    let result = decide_thread_axis(axis, components, evaluation);
    rdna::consume_decision!(P, evaluation, "wifcomp.copy.thread_axis.use", result)
}

#[inline(always)]
fn decide_thread_axis<P: EvaluationPolicy>(axis: u8, components: u8, evaluation: &mut Evaluation<'_, P>) -> Result<(), &'static str> {
    if let Some(value) = (axis < components).then_some(()) {
        return rdna::decide!(P, evaluation, "wifcomp.copy.thread_axis.pass", Ok(value));
    }
    rdna::decide!(P, evaluation, "wifcomp.copy.thread_axis.fail", Err(why::THREAD_ID))
}

const COPY_SYSTEM_AXIS: RowKey<'static> = copy_site(
    "copyproof.rs::Env::lower/uni", "dispatch.proof.copy.address.lane", "address node reads a system SGPR or thread ID",
);

#[inline(always)]
fn system_axis_traced<const WHAT_IF: bool, const COPY_SEAL: bool>(sys: [Option<u16>; 3], sgpr: u16, trace: &mut Trace<'_, WHAT_IF, COPY_SEAL>) -> Result<usize, &'static str> {
    if let Some(mut evaluation) = trace.native_evaluation(COPY_SYSTEM_AXIS, "system_axis") {
        return system_axis_with(sys, sgpr, &mut evaluation);
    }
    system_axis_with(sys, sgpr, &mut Evaluation::off())
}

#[inline(always)]
fn system_axis_with<P: EvaluationPolicy>(sys: [Option<u16>; 3], sgpr: u16, evaluation: &mut Evaluation<'_, P>) -> Result<usize, &'static str> {
    let result = decide_system_axis(sys, sgpr, evaluation);
    rdna::consume_decision!(P, evaluation, "wifcomp.copy.system_axis.use", result)
}

#[inline(always)]
fn decide_system_axis<P: EvaluationPolicy>(sys: [Option<u16>; 3], sgpr: u16, evaluation: &mut Evaluation<'_, P>) -> Result<usize, &'static str> {
    if let Some(value) = sys.iter().position(|&slot| slot == Some(sgpr)) {
        return rdna::decide!(P, evaluation, "wifcomp.copy.system_axis.pass", Ok(value));
    }
    rdna::decide!(P, evaluation, "wifcomp.copy.system_axis.fail", Err(why::THREAD_ID))
}

const COPY_AFFINE_STORE: RowKey<'static> = copy_site("copyproof.rs::dispatch_copy", "dispatch.proof.copy.store_affine", "known operand of proved copy shape");

#[inline(always)]
fn affine_store_with<const WHAT_IF: bool, P: EvaluationPolicy>(nodes: &[Fnd], id: u32, evaluation: &mut Evaluation<'_, P>) -> Result<Linear, &'static str> {
    let result = decide_affine_store::<WHAT_IF, P>(nodes, id, evaluation);
    rdna::consume_decision!(P, evaluation, "wifcomp.copy.affine_store.use", result)
}

#[inline(always)]
fn decide_affine_store<const WHAT_IF: bool, P: EvaluationPolicy>(nodes: &[Fnd], id: u32, evaluation: &mut Evaluation<'_, P>) -> Result<Linear, &'static str> {
    match affine::<WHAT_IF>(nodes, id) {
        Some((terms, constant)) if constant >= 0 =>
            rdna::decide!(P, evaluation, "wifcomp.copy.affine_store.nonnegative", Ok((terms, constant))),
        // With a proved unsigned span at the unshifted launch origin,
        // the affine intercept is its value at that origin. Keep the
        // original defensive rejection for direct callers.
        Some(_) => Err(why::STORE_LAYOUT),
        None => rdna::decide!(P, evaluation, "wifcomp.copy.affine_store.nonlinear", Err(why::STORE_LAYOUT)),
    }
}

const COPY_TILE_VACANCY: RowKey<'static> = copy_site("copyproof.rs::dispatch_copy", "dispatch.proof.copy.store_tile", "known operand of proved copy shape");

#[inline(always)]
fn tile_vacancy_with<'s, P: EvaluationPolicy>(slot: Option<&'s mut Option<(usize, usize)>>, pos: u64, evaluation: &mut Evaluation<'_, P>) -> Result<&'s mut Option<(usize, usize)>, &'static str> {
    let result = decide_tile_vacancy::<P>(slot, pos, evaluation);
    rdna::consume_decision!(P, evaluation, "wifcomp.copy.tile_vacancy.use", result)
}

#[inline(always)]
fn decide_tile_vacancy<'s, P: EvaluationPolicy>(slot: Option<&'s mut Option<(usize, usize)>>, pos: u64, evaluation: &mut Evaluation<'_, P>) -> Result<&'s mut Option<(usize, usize)>, &'static str> {
    match slot {
        Some(slot) if pos % 4 == 0 && slot.is_none() =>
            rdna::decide!(P, evaluation, "wifcomp.copy.tile_vacancy.vacant", Ok(slot)),
        Some(_) => rdna::decide!(P, evaluation, "wifcomp.copy.tile_vacancy.occupied_or_unaligned", Err(why::STORES_GAP)),
        None => rdna::decide!(P, evaluation, "wifcomp.copy.tile_vacancy.outside", Err(why::STORES_GAP)),
    }
}

const COPY_UNIFORM_WORD: RowKey<'static> = copy_site("copyproof.rs::Env::lower/uni", "dispatch.proof.copy.address.read_word", "address and lane-uniform access are proved");

#[inline(always)]
fn uniform_word_with<P: EvaluationPolicy>(word: &dyn Fn(u64) -> Result<u32, &'static str>, at: u64, evaluation: &mut Evaluation<'_, P>) -> Result<u32, &'static str> {
    let result = decide_uniform_word(word, at, evaluation);
    rdna::consume_decision!(P, evaluation, "wifcomp.copy.uniform_word.use", result)
}

#[inline(always)]
fn decide_uniform_word<P: EvaluationPolicy>(word: &dyn Fn(u64) -> Result<u32, &'static str>, at: u64, evaluation: &mut Evaluation<'_, P>) -> Result<u32, &'static str> {
    match word(at) {
        Ok(value) => rdna::decide!(P, evaluation, "wifcomp.copy.uniform_word.supply", Ok(value)),
        Err(_) => rdna::decide!(P, evaluation, "wifcomp.copy.uniform_word.unread", Err(why::CONSTANT_UNREAD)),
    }
}

const COPY_LOWERED_DIVISOR: RowKey<'static> = copy_site("copyproof.rs::Env::lower/uni", "dispatch.proof.copy.address.divisor", "address node uses the proved quotient or remainder");

#[inline(always)]
fn lowered_divisor_with<P: EvaluationPolicy>(node: Fnd, id: u32, evaluation: &mut Evaluation<'_, P>) -> Result<u32, &'static str> {
    let result = decide_lowered_divisor(node, id, evaluation);
    rdna::consume_decision!(P, evaluation, "wifcomp.copy.lowered_divisor.use", result)
}

#[inline(always)]
fn decide_lowered_divisor<P: EvaluationPolicy>(node: Fnd, id: u32, evaluation: &mut Evaluation<'_, P>) -> Result<u32, &'static str> {
    match node {
        Fnd::Const(0) => rdna::decide!(P, evaluation, "wifcomp.copy.lowered_divisor.zero", Err(why::MODULUS_ZERO)),
        Fnd::Const(_) => rdna::decide!(P, evaluation, "wifcomp.copy.lowered_divisor.fixed", Ok(id)),
        _ => rdna::decide!(P, evaluation, "wifcomp.copy.lowered_divisor.varying", Err(why::NOT_UNIFORM)),
    }
}

const COPY_SOURCE_SCALAR_SIZE: RowKey<'static> = copy_site("copyproof.rs::dispatch_copy", "dispatch.proof.copy.source_buffer_size", "plain scalar buffer descriptor");

#[inline(always)]
fn source_scalar_size_with<P: EvaluationPolicy>(v: &Vsharp, evaluation: &mut Evaluation<'_, P>) -> Result<u64, &'static str> {
    let result = decide_source_scalar_size(v, evaluation);
    rdna::consume_decision!(P, evaluation, "wifcomp.copy.source_scalar_size.use", result)
}

#[inline(always)]
fn decide_source_scalar_size<P: EvaluationPolicy>(v: &Vsharp, evaluation: &mut Evaluation<'_, P>) -> Result<u64, &'static str> {
    match v.isa_bytes() {
        Some(bytes) => rdna::decide!(P, evaluation, "wifcomp.copy.source_scalar_size.known", Ok(bytes)),
        None => rdna::decide!(P, evaluation, "wifcomp.copy.source_scalar_size.unproved", Err(why::CONSTANT_BUFFER)),
    }
}

const COPY_UNIFORM_SCALAR_SIZE: RowKey<'static> = copy_site("copyproof.rs::Env::lower/uni", "dispatch.proof.copy.address.read_extent", "lane-uniform descriptor or offset available");

#[inline(always)]
fn uniform_scalar_size_with<P: EvaluationPolicy>(v: &Vsharp, evaluation: &mut Evaluation<'_, P>) -> Result<u64, &'static str> {
    let result = decide_uniform_scalar_size(v, evaluation);
    rdna::consume_decision!(P, evaluation, "wifcomp.copy.uniform_scalar_size.use", result)
}

#[inline(always)]
fn decide_uniform_scalar_size<P: EvaluationPolicy>(v: &Vsharp, evaluation: &mut Evaluation<'_, P>) -> Result<u64, &'static str> {
    match v.isa_bytes() {
        Some(bytes) => rdna::decide!(P, evaluation, "wifcomp.copy.uniform_scalar_size.known", Ok(bytes)),
        None => rdna::decide!(P, evaluation, "wifcomp.copy.uniform_scalar_size.unproved", Err(why::CONSTANT_BUFFER)),
    }
}

const fn copy_row(check: &'static str, prerequisite: &'static str) -> RowKey<'static> {
    RowKey { family: "wifcomp", owner: "copyproof.rs::dispatch_copy", check, part: "0", prerequisite }
}

const COPY_WHOLE_GROUPS: RowKey<'static> = copy_row("dispatch.proof.copy.whole_groups", "known operand of proved copy shape");

#[inline(always)]
fn whole_groups_traced<const WHAT_IF: bool, const COPY_SEAL: bool>(whole_groups: bool, trace: &mut Trace<'_, WHAT_IF, COPY_SEAL>) -> Result<(), &'static str> {
    if let Some(mut evaluation) = trace.native_evaluation(COPY_WHOLE_GROUPS, "whole_groups") {
        return whole_groups_with(whole_groups, &mut evaluation);
    }
    whole_groups_with(whole_groups, &mut Evaluation::off())
}

#[inline(always)]
fn whole_groups_with<P: EvaluationPolicy>(whole_groups: bool, evaluation: &mut Evaluation<'_, P>) -> Result<(), &'static str> {
    let result = decide_whole_groups(whole_groups, evaluation);
    rdna::consume_decision!(P, evaluation, "wifcomp.copy.whole_groups.use", result)
}

#[inline(always)]
fn decide_whole_groups<P: EvaluationPolicy>(whole_groups: bool, evaluation: &mut Evaluation<'_, P>) -> Result<(), &'static str> {
    if whole_groups {
        return rdna::decide!(P, evaluation, "wifcomp.copy.whole_groups.pass", Ok(()));
    }
    rdna::decide!(P, evaluation, "wifcomp.copy.whole_groups.fail", Err(why::LAUNCH))
}

const COPY_LANES: RowKey<'static> = copy_row("dispatch.proof.copy.lanes", "known operand of proved copy shape");

#[inline(always)]
fn lanes_traced<const WHAT_IF: bool, const COPY_SEAL: bool>(groups: [u32; 3], trace: &mut Trace<'_, WHAT_IF, COPY_SEAL>) -> Result<(), &'static str> {
    if let Some(mut evaluation) = trace.native_evaluation(COPY_LANES, "lanes") {
        return lanes_with(groups, &mut evaluation);
    }
    lanes_with(groups, &mut Evaluation::off())
}

#[inline(always)]
fn lanes_with<P: EvaluationPolicy>(groups: [u32; 3], evaluation: &mut Evaluation<'_, P>) -> Result<(), &'static str> {
    let result = decide_lanes(groups, evaluation);
    rdna::consume_decision!(P, evaluation, "wifcomp.copy.lanes.use", result)
}

#[inline(always)]
fn decide_lanes<P: EvaluationPolicy>(groups: [u32; 3], evaluation: &mut Evaluation<'_, P>) -> Result<(), &'static str> {
    if !groups.contains(&0) {
        return rdna::decide!(P, evaluation, "wifcomp.copy.lanes.pass", Ok(()));
    }
    rdna::decide!(P, evaluation, "wifcomp.copy.lanes.fail", Err(why::EMPTY))
}

const COPY_ELEMENTS: RowKey<'static> = copy_row("dispatch.proof.copy.elements", "known operand of proved copy shape");

#[inline(always)]
fn elements_traced<const WHAT_IF: bool, const COPY_SEAL: bool>(elements: u64, trace: &mut Trace<'_, WHAT_IF, COPY_SEAL>) -> Result<(), &'static str> {
    if let Some(mut evaluation) = trace.native_evaluation(COPY_ELEMENTS, "elements") {
        return elements_with(elements, &mut evaluation);
    }
    elements_with(elements, &mut Evaluation::off())
}

#[inline(always)]
fn elements_with<P: EvaluationPolicy>(elements: u64, evaluation: &mut Evaluation<'_, P>) -> Result<(), &'static str> {
    let result = decide_elements(elements, evaluation);
    rdna::consume_decision!(P, evaluation, "wifcomp.copy.elements.use", result)
}

#[inline(always)]
fn decide_elements<P: EvaluationPolicy>(elements: u64, evaluation: &mut Evaluation<'_, P>) -> Result<(), &'static str> {
    if elements != 0 {
        return rdna::decide!(P, evaluation, "wifcomp.copy.elements.pass", Ok(()));
    }
    rdna::decide!(P, evaluation, "wifcomp.copy.elements.fail", Err(why::EMPTY))
}

const COPY_LIMIT: RowKey<'static> = copy_row("dispatch.proof.copy.limit", "known operand of proved copy shape");

#[inline(always)]
fn limit_traced<const WHAT_IF: bool, const COPY_SEAL: bool>(bytes: u64, trace: &mut Trace<'_, WHAT_IF, COPY_SEAL>) -> Result<(), &'static str> {
    if let Some(mut evaluation) = trace.native_evaluation(COPY_LIMIT, "limit") {
        return limit_with(bytes, &mut evaluation);
    }
    limit_with(bytes, &mut Evaluation::off())
}

#[inline(always)]
fn limit_with<P: EvaluationPolicy>(bytes: u64, evaluation: &mut Evaluation<'_, P>) -> Result<(), &'static str> {
    let result = decide_limit(bytes, evaluation);
    rdna::consume_decision!(P, evaluation, "wifcomp.copy.limit.use", result)
}

#[inline(always)]
fn decide_limit<P: EvaluationPolicy>(bytes: u64, evaluation: &mut Evaluation<'_, P>) -> Result<(), &'static str> {
    if bytes <= FORWARD_BYTES_MAX {
        return rdna::decide!(P, evaluation, "wifcomp.copy.limit.pass", Ok(()));
    }
    rdna::decide!(P, evaluation, "wifcomp.copy.limit.fail", Err(why::TOO_LARGE))
}

const COPY_OVERLAP: RowKey<'static> = copy_row("dispatch.proof.copy.overlap", "known operand of proved copy shape");

#[inline(always)]
fn overlap_traced<const WHAT_IF: bool, const COPY_SEAL: bool>(dst: GuestRange, src: GuestRange, trace: &mut Trace<'_, WHAT_IF, COPY_SEAL>) -> Result<(), &'static str> {
    if let Some(mut evaluation) = trace.native_evaluation(COPY_OVERLAP, "overlap") {
        return overlap_with(dst, src, &mut evaluation);
    }
    overlap_with(dst, src, &mut Evaluation::off())
}

#[inline(always)]
fn overlap_with<P: EvaluationPolicy>(dst: GuestRange, src: GuestRange, evaluation: &mut Evaluation<'_, P>) -> Result<(), &'static str> {
    let result = decide_overlap(dst, src, evaluation);
    rdna::consume_decision!(P, evaluation, "wifcomp.copy.overlap.use", result)
}

#[inline(always)]
fn decide_overlap<P: EvaluationPolicy>(dst: GuestRange, src: GuestRange, evaluation: &mut Evaluation<'_, P>) -> Result<(), &'static str> {
    if dst.base >= src.base + src.len || src.base >= dst.base + dst.len {
        return rdna::decide!(P, evaluation, "wifcomp.copy.overlap.pass", Ok(()));
    }
    rdna::decide!(P, evaluation, "wifcomp.copy.overlap.fail", Err(why::OVERLAP))
}

const COPY_STORE_DESCRIPTOR_BASE: RowKey<'static> = copy_row("dispatch.proof.copy.store_descriptor_base", "store descriptor accepted");

#[inline(always)]
fn store_descriptor_base_traced<const WHAT_IF: bool, const COPY_SEAL: bool>(base: u64, address: u64, trace: &mut Trace<'_, WHAT_IF, COPY_SEAL>) -> Result<(), &'static str> {
    if let Some(mut evaluation) = trace.native_evaluation(COPY_STORE_DESCRIPTOR_BASE, "store_descriptor_base") {
        return store_descriptor_base_with(base, address, &mut evaluation);
    }
    store_descriptor_base_with(base, address, &mut Evaluation::off())
}

#[inline(always)]
fn store_descriptor_base_with<P: EvaluationPolicy>(base: u64, address: u64, evaluation: &mut Evaluation<'_, P>) -> Result<(), &'static str> {
    let result = decide_store_descriptor_base(base, address, evaluation);
    rdna::consume_decision!(P, evaluation, "wifcomp.copy.store_descriptor_base.use", result)
}

#[inline(always)]
fn decide_store_descriptor_base<P: EvaluationPolicy>(base: u64, address: u64, evaluation: &mut Evaluation<'_, P>) -> Result<(), &'static str> {
    if address >= base {
        return rdna::decide!(P, evaluation, "wifcomp.copy.store_descriptor_base.pass", Ok(()));
    }
    rdna::decide!(P, evaluation, "wifcomp.copy.store_descriptor_base.fail", Err(why::STORE_RANGE))
}

const COPY_GUARD_BOUND_END: RowKey<'static> = copy_row("dispatch.proof.copy.guard_bound_end", "uniform comparison bound known");

#[inline(always)]
fn guard_bound_end_traced<const WHAT_IF: bool, const COPY_SEAL: bool>(bound: u64, inclusive: bool, trace: &mut Trace<'_, WHAT_IF, COPY_SEAL>) -> Result<u64, &'static str> {
    if let Some(mut evaluation) = trace.native_evaluation(COPY_GUARD_BOUND_END, "guard_bound_end") {
        return guard_bound_end_with(bound, inclusive, &mut evaluation);
    }
    guard_bound_end_with(bound, inclusive, &mut Evaluation::off())
}

#[inline(always)]
fn guard_bound_end_with<P: EvaluationPolicy>(bound: u64, inclusive: bool, evaluation: &mut Evaluation<'_, P>) -> Result<u64, &'static str> {
    let result = decide_guard_bound_end(bound, inclusive, evaluation);
    rdna::consume_decision!(P, evaluation, "wifcomp.copy.guard_bound_end.use", result)
}

#[inline(always)]
fn decide_guard_bound_end<P: EvaluationPolicy>(bound: u64, inclusive: bool, evaluation: &mut Evaluation<'_, P>) -> Result<u64, &'static str> {
    if let Some(end) = bound.checked_add(u64::from(inclusive)) {
        return rdna::decide!(P, evaluation, "wifcomp.copy.guard_bound_end.pass", Ok(end));
    }
    rdna::decide!(P, evaluation, "wifcomp.copy.guard_bound_end.fail", Err(why::WRAP))
}

const COPY_STORE_AGREE: RowKey<'static> = copy_row("dispatch.proof.copy.store_agree", "known operand of proved copy shape");

#[inline(always)]
fn store_agree_traced<const WHAT_IF: bool, const COPY_SEAL: bool>(terms: &[i128; 6], first: &[i128; 6], trace: &mut Trace<'_, WHAT_IF, COPY_SEAL>) -> Result<(), &'static str> {
    if let Some(mut evaluation) = trace.native_evaluation(COPY_STORE_AGREE, "store_agree") {
        return store_agree_with(terms, first, &mut evaluation);
    }
    store_agree_with(terms, first, &mut Evaluation::off())
}

#[inline(always)]
fn store_agree_with<P: EvaluationPolicy>(terms: &[i128; 6], first: &[i128; 6], evaluation: &mut Evaluation<'_, P>) -> Result<(), &'static str> {
    let result = decide_store_agree(terms, first, evaluation);
    rdna::consume_decision!(P, evaluation, "wifcomp.copy.store_agree.use", result)
}

#[inline(always)]
fn decide_store_agree<P: EvaluationPolicy>(terms: &[i128; 6], first: &[i128; 6], evaluation: &mut Evaluation<'_, P>) -> Result<(), &'static str> {
    if let Some(_) = (terms == first).then_some(()) {
        return rdna::decide!(P, evaluation, "wifcomp.copy.store_agree.pass", Ok(()));
    }
    rdna::decide!(P, evaluation, "wifcomp.copy.store_agree.fail", Err(why::STORES_DIFFER))
}

const COPY_STORE_DENSE_STEP: RowKey<'static> = copy_row("dispatch.proof.copy.store_step", "known operand of proved copy shape");

#[inline(always)]
fn store_dense_step_traced<const WHAT_IF: bool, const COPY_SEAL: bool>(coefficient: u64, step: u64, trace: &mut Trace<'_, WHAT_IF, COPY_SEAL>) -> Result<(), &'static str> {
    if let Some(mut evaluation) = trace.native_evaluation(COPY_STORE_DENSE_STEP, "store_dense_step") {
        return store_dense_step_with(coefficient, step, &mut evaluation);
    }
    store_dense_step_with(coefficient, step, &mut Evaluation::off())
}

#[inline(always)]
fn store_dense_step_with<P: EvaluationPolicy>(coefficient: u64, step: u64, evaluation: &mut Evaluation<'_, P>) -> Result<(), &'static str> {
    let result = decide_store_dense_step(coefficient, step, evaluation);
    rdna::consume_decision!(P, evaluation, "wifcomp.copy.store_dense_step.use", result)
}

#[inline(always)]
fn decide_store_dense_step<P: EvaluationPolicy>(coefficient: u64, step: u64, evaluation: &mut Evaluation<'_, P>) -> Result<(), &'static str> {
    if let Some(_) = (coefficient == step).then_some(()) {
        return rdna::decide!(P, evaluation, "wifcomp.copy.store_dense_step.pass", Ok(()));
    }
    rdna::decide!(P, evaluation, "wifcomp.copy.store_dense_step.fail", Err(why::STORE_LAYOUT))
}

const COPY_STORE_NEXT_STEP: RowKey<'static> = copy_row("dispatch.proof.copy.store_step", "known operand of proved copy shape");

#[inline(always)]
fn store_next_step_traced<const WHAT_IF: bool, const COPY_SEAL: bool>(step: u64, extent: u64, trace: &mut Trace<'_, WHAT_IF, COPY_SEAL>) -> Result<u64, &'static str> {
    if let Some(mut evaluation) = trace.native_evaluation(COPY_STORE_NEXT_STEP, "store_next_step") {
        return store_next_step_with(step, extent, &mut evaluation);
    }
    store_next_step_with(step, extent, &mut Evaluation::off())
}

#[inline(always)]
fn store_next_step_with<P: EvaluationPolicy>(step: u64, extent: u64, evaluation: &mut Evaluation<'_, P>) -> Result<u64, &'static str> {
    let result = decide_store_next_step(step, extent, evaluation);
    rdna::consume_decision!(P, evaluation, "wifcomp.copy.store_next_step.use", result)
}

#[inline(always)]
fn decide_store_next_step<P: EvaluationPolicy>(step: u64, extent: u64, evaluation: &mut Evaluation<'_, P>) -> Result<u64, &'static str> {
    if let Some(next) = step.checked_mul(extent) {
        return rdna::decide!(P, evaluation, "wifcomp.copy.store_next_step.pass", Ok(next));
    }
    rdna::decide!(P, evaluation, "wifcomp.copy.store_next_step.fail", Err(why::WRAP))
}

const COPY_STORE_RECORD_END: RowKey<'static> = copy_row("dispatch.proof.copy.store_record_stride", "strided store with record-offset check");

#[inline(always)]
fn store_record_end_traced<const WHAT_IF: bool, const COPY_SEAL: bool>(highest: u128, bytes: u64, stride: u32, trace: &mut Trace<'_, WHAT_IF, COPY_SEAL>) -> Result<(), &'static str> {
    if let Some(mut evaluation) = trace.native_evaluation(COPY_STORE_RECORD_END, "store_record_end") {
        return store_record_end_with(highest, bytes, stride, &mut evaluation);
    }
    store_record_end_with(highest, bytes, stride, &mut Evaluation::off())
}

#[inline(always)]
fn store_record_end_with<P: EvaluationPolicy>(highest: u128, bytes: u64, stride: u32, evaluation: &mut Evaluation<'_, P>) -> Result<(), &'static str> {
    let result = decide_store_record_end(highest, bytes, stride, evaluation);
    rdna::consume_decision!(P, evaluation, "wifcomp.copy.store_record_end.use", result)
}

#[inline(always)]
fn decide_store_record_end<P: EvaluationPolicy>(highest: u128, bytes: u64, stride: u32, evaluation: &mut Evaluation<'_, P>) -> Result<(), &'static str> {
    if let Some(_) = (highest + u128::from(bytes) <= u128::from(stride)).then_some(()) {
        return rdna::decide!(P, evaluation, "wifcomp.copy.store_record_end.pass", Ok(()));
    }
    rdna::decide!(P, evaluation, "wifcomp.copy.store_record_end.fail", Err(why::STORE_RANGE))
}

const COPY_SOURCE_RECORD_END: RowKey<'static> = copy_row("dispatch.proof.copy.source_record_stride", "strided load with record-offset check");

#[inline(always)]
fn source_record_end_traced<const WHAT_IF: bool, const COPY_SEAL: bool>(highest: u128, dwords: u8, stride: u32, trace: &mut Trace<'_, WHAT_IF, COPY_SEAL>) -> Result<(), &'static str> {
    if let Some(mut evaluation) = trace.native_evaluation(COPY_SOURCE_RECORD_END, "source_record_end") {
        return source_record_end_with(highest, dwords, stride, &mut evaluation);
    }
    source_record_end_with(highest, dwords, stride, &mut Evaluation::off())
}

#[inline(always)]
fn source_record_end_with<P: EvaluationPolicy>(highest: u128, dwords: u8, stride: u32, evaluation: &mut Evaluation<'_, P>) -> Result<(), &'static str> {
    let result = decide_source_record_end(highest, dwords, stride, evaluation);
    rdna::consume_decision!(P, evaluation, "wifcomp.copy.source_record_end.use", result)
}

#[inline(always)]
fn decide_source_record_end<P: EvaluationPolicy>(highest: u128, dwords: u8, stride: u32, evaluation: &mut Evaluation<'_, P>) -> Result<(), &'static str> {
    if let Some(_) = (highest + 4 * u128::from(dwords) <= u128::from(stride)).then_some(()) {
        return rdna::decide!(P, evaluation, "wifcomp.copy.source_record_end.pass", Ok(()));
    }
    rdna::decide!(P, evaluation, "wifcomp.copy.source_record_end.fail", Err(why::SOURCE_RANGE))
}

const COPY_SOURCE_SCALAR_EXTENT: RowKey<'static> = copy_row("dispatch.proof.copy.source_descriptor_extent", "buffer read extent known");

#[inline(always)]
fn source_scalar_extent_traced<const WHAT_IF: bool, const COPY_SEAL: bool>(off: u32, dwords: u8, bytes: u64, trace: &mut Trace<'_, WHAT_IF, COPY_SEAL>) -> Result<(), &'static str> {
    if let Some(mut evaluation) = trace.native_evaluation(COPY_SOURCE_SCALAR_EXTENT, "source_scalar_extent") {
        return source_scalar_extent_with(off, dwords, bytes, &mut evaluation);
    }
    source_scalar_extent_with(off, dwords, bytes, &mut Evaluation::off())
}

#[inline(always)]
fn source_scalar_extent_with<P: EvaluationPolicy>(off: u32, dwords: u8, bytes: u64, evaluation: &mut Evaluation<'_, P>) -> Result<(), &'static str> {
    let result = decide_source_scalar_extent(off, dwords, bytes, evaluation);
    rdna::consume_decision!(P, evaluation, "wifcomp.copy.source_scalar_extent.use", result)
}

#[inline(always)]
fn decide_source_scalar_extent<P: EvaluationPolicy>(off: u32, dwords: u8, bytes: u64, evaluation: &mut Evaluation<'_, P>) -> Result<(), &'static str> {
    if let Some(_) = (u64::from(off) + 4 * u64::from(dwords) <= bytes).then_some(()) {
        return rdna::decide!(P, evaluation, "wifcomp.copy.source_scalar_extent.pass", Ok(()));
    }
    rdna::decide!(P, evaluation, "wifcomp.copy.source_scalar_extent.fail", Err(why::CONSTANT_BUFFER))
}

const COPY_SOURCE_VECTOR_EXTENT: RowKey<'static> = copy_row("dispatch.proof.copy.source_descriptor_extent", "buffer read extent known");

#[inline(always)]
fn source_vector_extent_traced<const WHAT_IF: bool, const COPY_SEAL: bool>(highest: u128, dwords: u8, bytes: u64, trace: &mut Trace<'_, WHAT_IF, COPY_SEAL>) -> Result<(), &'static str> {
    if let Some(mut evaluation) = trace.native_evaluation(COPY_SOURCE_VECTOR_EXTENT, "source_vector_extent") {
        return source_vector_extent_with(highest, dwords, bytes, &mut evaluation);
    }
    source_vector_extent_with(highest, dwords, bytes, &mut Evaluation::off())
}

#[inline(always)]
fn source_vector_extent_with<P: EvaluationPolicy>(highest: u128, dwords: u8, bytes: u64, evaluation: &mut Evaluation<'_, P>) -> Result<(), &'static str> {
    let result = decide_source_vector_extent(highest, dwords, bytes, evaluation);
    rdna::consume_decision!(P, evaluation, "wifcomp.copy.source_vector_extent.use", result)
}

#[inline(always)]
fn decide_source_vector_extent<P: EvaluationPolicy>(highest: u128, dwords: u8, bytes: u64, evaluation: &mut Evaluation<'_, P>) -> Result<(), &'static str> {
    if let Some(_) = (highest + 4 * u128::from(dwords) <= u128::from(bytes)).then_some(()) {
        return rdna::decide!(P, evaluation, "wifcomp.copy.source_vector_extent.pass", Ok(()));
    }
    rdna::decide!(P, evaluation, "wifcomp.copy.source_vector_extent.fail", Err(why::SOURCE_RANGE))
}

const COPY_SOURCE_END_WORD: RowKey<'static> = copy_row("dispatch.proof.copy.source_endpoint", "source address span proved");

#[inline(always)]
fn source_end_word_traced<const WHAT_IF: bool, const COPY_SEAL: bool>(endpoint: u128, trace: &mut Trace<'_, WHAT_IF, COPY_SEAL>) -> Result<u64, &'static str> {
    if let Some(mut evaluation) = trace.native_evaluation(COPY_SOURCE_END_WORD, "source_end_word") {
        return source_end_word_with(endpoint, &mut evaluation);
    }
    source_end_word_with(endpoint, &mut Evaluation::off())
}

#[inline(always)]
fn source_end_word_with<P: EvaluationPolicy>(endpoint: u128, evaluation: &mut Evaluation<'_, P>) -> Result<u64, &'static str> {
    let result = decide_source_end_word(endpoint, evaluation);
    rdna::consume_decision!(P, evaluation, "wifcomp.copy.source_end_word.use", result)
}

#[inline(always)]
fn decide_source_end_word<P: EvaluationPolicy>(endpoint: u128, evaluation: &mut Evaluation<'_, P>) -> Result<u64, &'static str> {
    if let Some(word) = u64::try_from(endpoint).ok() {
        return rdna::decide!(P, evaluation, "wifcomp.copy.source_end_word.pass", Ok(word));
    }
    rdna::decide!(P, evaluation, "wifcomp.copy.source_end_word.fail", Err(why::WRAP))
}

const COPY_NATIVE_SOURCE_NONEMPTY: RowKey<'static> = copy_row("dispatch.proof.copy.source_nonempty", "source spans collected");

#[inline(always)]
fn native_source_nonempty_traced<const WHAT_IF: bool, const COPY_SEAL: bool>(lo: u64, hi: u64, trace: &mut Trace<'_, WHAT_IF, COPY_SEAL>) -> Result<(), &'static str> {
    if let Some(mut evaluation) = trace.native_evaluation(COPY_NATIVE_SOURCE_NONEMPTY, "native_source_nonempty") {
        return native_source_nonempty_with(lo, hi, &mut evaluation);
    }
    native_source_nonempty_with(lo, hi, &mut Evaluation::off())
}

#[inline(always)]
fn native_source_nonempty_with<P: EvaluationPolicy>(lo: u64, hi: u64, evaluation: &mut Evaluation<'_, P>) -> Result<(), &'static str> {
    let result = decide_native_source_nonempty(lo, hi, evaluation);
    rdna::consume_decision!(P, evaluation, "wifcomp.copy.native_source_nonempty.use", result)
}

#[inline(always)]
fn decide_native_source_nonempty<P: EvaluationPolicy>(lo: u64, hi: u64, evaluation: &mut Evaluation<'_, P>) -> Result<(), &'static str> {
    if let Some(_) = (lo < hi).then_some(()) {
        return rdna::decide!(P, evaluation, "wifcomp.copy.native_source_nonempty.pass", Ok(()));
    }
    rdna::decide!(P, evaluation, "wifcomp.copy.native_source_nonempty.fail", Err(why::EMPTY))
}



const COPY_ADDRESS_INPUT: RowKey<'static> = copy_site(
    "copyproof.rs::Env::lower/uni", "dispatch.proof.copy.address.input", "address node reads a user operand or descriptor",
);
const COPY_STORE_DESCRIPTOR: RowKey<'static> =
    copy_row("dispatch.proof.copy.store_descriptor", "each MUBUF store");
const COPY_SOURCE_DESCRIPTOR: RowKey<'static> =
    copy_row("dispatch.proof.copy.source_descriptor", "scalar or vector buffer load");

#[inline(always)]
fn user_word_with<P: EvaluationPolicy>(
    user: &[u32], known: Option<&[Option<u32>]>, slot: u16, evaluation: &mut Evaluation<'_, P>,
) -> Result<u32, &'static str> {
    let result = decide_user_word(user, known, slot, evaluation);
    rdna::consume_decision!(P, evaluation, "wifcomp.copy.user_word.use", result)
}

#[inline(always)]
fn decide_user_word<P: EvaluationPolicy>(
    user: &[u32], known: Option<&[Option<u32>]>, slot: u16, evaluation: &mut Evaluation<'_, P>,
) -> Result<u32, &'static str> {
    let at = usize::from(slot);
    let word = if let Some(known) = known {
        let Some(word) = known.get(at) else {
            return rdna::decide!(P, evaluation, "wifcomp.copy.user_word.short", Err(why::USER_SHORT));
        };
        let Some(word) = *word else {
            return rdna::decide!(P, evaluation, "wifcomp.copy.user_word.unproved", Err(why::USER_ABSENT));
        };
        Some(word)
    } else {
        user.get(at).copied()
    };
    if let Some(word) = word {
        return rdna::decide!(P, evaluation, "wifcomp.copy.user_word.read", Ok(word));
    }
    rdna::decide!(P, evaluation, "wifcomp.copy.user_word.direct_short", Err(why::USER_SHORT))
}

#[inline(always)]
fn user_descriptor_with<P: EvaluationPolicy>(
    user: &[u32], known: Option<&[Option<u32>]>, vs: u16, evaluation: &mut Evaluation<'_, P>,
) -> Result<Vsharp, &'static str> {
    let result = decide_user_descriptor(user, known, vs, evaluation);
    rdna::consume_decision!(P, evaluation, "wifcomp.copy.user_descriptor.use", result)
}

#[inline(always)]
fn decide_user_descriptor<P: EvaluationPolicy>(
    user: &[u32], known: Option<&[Option<u32>]>, vs: u16, evaluation: &mut Evaluation<'_, P>,
) -> Result<Vsharp, &'static str> {
    let at = usize::from(vs);
    let words: [u32; 4];
    let slice = if let Some(known) = known {
        let mut read = [0; 4];
        for (offset, value) in read.iter_mut().enumerate() {
            let Some(word) = known.get(at + offset) else {
                return rdna::decide!(P, evaluation, "wifcomp.copy.user_descriptor.short", Err(why::USER_SHORT));
            };
            let Some(word) = *word else {
                return rdna::decide!(P, evaluation, "wifcomp.copy.user_descriptor.unproved", Err(why::USER_ABSENT));
            };
            *value = word;
        }
        words = read;
        &words[..]
    } else {
        let Some(words) = user.get(at..at + 4) else {
            return rdna::decide!(P, evaluation, "wifcomp.copy.user_descriptor.direct_short", Err(why::USER_SHORT));
        };
        words
    };
    rdna::decide!(P, evaluation, "wifcomp.copy.user_descriptor.read", Ok(Vsharp::decode(slice)))
}

const COPY_COEFFICIENT: RowKey<'static> =
    copy_row("dispatch.proof.copy.store_coefficient", "each varying lane axis");
const COPY_FIRST_STORE: RowKey<'static> =
    copy_row("dispatch.proof.copy.store_descriptor_extent", "store starts within its address space");
const COPY_TILE_COMPLETION: RowKey<'static> =
    copy_row("dispatch.proof.copy.store_tile_complete", "each store dword assigned to a slot");

#[inline(always)]
fn store_coefficient(coefficient: i128) -> bool {
    store_coefficient_with(coefficient, &mut Evaluation::off())
}

#[inline(always)]
fn store_coefficient_with<P: EvaluationPolicy>(coefficient: i128, evaluation: &mut Evaluation<'_, P>) -> bool {
    let aligned = decide_store_coefficient(coefficient, evaluation);
    rdna::consume_decision!(P, evaluation, "wifcomp.copy.store_coefficient.use", aligned)
}

#[inline(always)]
fn decide_store_coefficient<P: EvaluationPolicy>(coefficient: i128, evaluation: &mut Evaluation<'_, P>) -> bool {
    if coefficient <= 0 {
        return rdna::decide!(P, evaluation, "wifcomp.copy.store_coefficient.nonpositive", false);
    }
    if coefficient % 4 != 0 {
        return rdna::decide!(P, evaluation, "wifcomp.copy.store_coefficient.unaligned", false);
    }
    rdna::decide!(P, evaluation, "wifcomp.copy.store_coefficient.dword", true)
}

#[inline(always)]
fn first_store_in_extent(offset: u64, bytes: u64, extent: u64) -> bool {
    first_store_in_extent_with(offset, bytes, extent, &mut Evaluation::off())
}

#[inline(always)]
fn first_store_in_extent_with<P: EvaluationPolicy>(offset: u64, bytes: u64, extent: u64, evaluation: &mut Evaluation<'_, P>) -> bool {
    let in_extent = decide_first_store_in_extent(offset, bytes, extent, evaluation);
    rdna::consume_decision!(P, evaluation, "wifcomp.copy.first_store_extent.use", in_extent)
}

#[inline(always)]
fn decide_first_store_in_extent<P: EvaluationPolicy>(offset: u64, bytes: u64, extent: u64, evaluation: &mut Evaluation<'_, P>) -> bool {
    if offset + bytes <= extent {
        return rdna::decide!(P, evaluation, "wifcomp.copy.first_store_extent.fits", true);
    }
    rdna::decide!(P, evaluation, "wifcomp.copy.first_store_extent.outside", false)
}

#[inline(always)]
fn store_tiles_complete<const WHAT_IF: bool, const COPY_SEAL: bool>(
    owner: &[Option<(usize, usize)>], trace: &mut Trace<'_, WHAT_IF, COPY_SEAL>,
) -> Result<(), &'static str> {
    store_tile_completion(owner.iter().all(Option::is_some), trace)
}

#[inline(always)]
fn store_tile_completion<const WHAT_IF: bool, const COPY_SEAL: bool>(complete: bool, trace: &mut Trace<'_, WHAT_IF, COPY_SEAL>) -> Result<(), &'static str> {
    let result = match trace.native_evaluation(COPY_TILE_COMPLETION, "assigned tile dwords") {
        Some(mut evaluation) => store_tile_completion_with(complete, &mut evaluation),
        None => store_tile_completion_with(complete, &mut Evaluation::off()),
    };
    copy_decision(trace, Check::CopyStoreHoles, 0, 0, "store_tile_complete", result)
}

#[inline(always)]
fn store_tile_completion_with<P: EvaluationPolicy>(complete: bool, evaluation: &mut Evaluation<'_, P>) -> Result<(), &'static str> {
    let result = decide_store_tile_completion(complete, evaluation);
    rdna::consume_decision!(P, evaluation, "wifcomp.copy.store_tile_completion.use", result)
}

#[inline(always)]
fn decide_store_tile_completion<P: EvaluationPolicy>(complete: bool, evaluation: &mut Evaluation<'_, P>) -> Result<(), &'static str> {
    if complete {
        return rdna::decide!(P, evaluation, "wifcomp.copy.store_tile_completion.full", Ok(()));
    }
    rdna::decide!(P, evaluation, "wifcomp.copy.store_tile_completion.hole", Err(why::STORES_GAP))
}

#[inline(always)]
fn source_slot<const WHAT_IF: bool, const COPY_SEAL: bool>(
    slot: Option<(usize, usize)>, index: u64, trace: &mut Trace<'_, WHAT_IF, COPY_SEAL>,
) -> Result<(usize, usize), &'static str> {
    let slot = copy_seal!(trace, COPY_SOURCE_SLOT, "wifcomp.copy.source_slot", index, decide_source_slot(slot));
    trace.copy_capture(Check::CopySourceSlot, index, 0, slot)
}

#[inline(always)]
fn source_endpoint<const WHAT_IF: bool, const COPY_SEAL: bool>(
    endpoint: u128, index: u64, part: u8, trace: &mut Trace<'_, WHAT_IF, COPY_SEAL>,
) -> Result<u64, &'static str> {
    let result = source_end_word_traced(endpoint, trace);
    trace.copy_capture(Check::CopySourceEnd, index, part, result)
}

#[inline(always)]
fn source_nonempty<const WHAT_IF: bool, const COPY_SEAL: bool>(
    lo: u64, hi: u64, trace: &mut Trace<'_, WHAT_IF, COPY_SEAL>,
) -> Result<(), &'static str> {
    let nonempty = native_source_nonempty_traced(lo, hi, trace);
    trace.copy_capture(Check::CopySourceNonempty, 0, 0, nonempty)
}

/// What a typed or raw buffer access needs of its descriptor to be the plain linear access the proof models.
fn buffer_flags(v: &Vsharp, typed: bool, dwords: u8) -> Result<(), &'static str> {
    buffer_flags_with(v, typed, dwords, Check::CopyStoreDescFlags, 0,
        &mut Trace::<false>::new(None, At { queue: 0, submit: 0, seq: 0, packet: 0 }))
}

#[inline(always)]
fn buffer_flags_with<const WHAT_IF: bool, const COPY_SEAL: bool>(
    v: &Vsharp, typed: bool, dwords: u8, check: Check, index: u64, trace: &mut Trace<'_, WHAT_IF, COPY_SEAL>,
) -> Result<(), &'static str> {
    let row = match check {
        Check::CopyStoreDescFlags => COPY_STORE_FLAGS,
        Check::CopySourceDescFlags => COPY_SOURCE_FLAGS,
        _ => COPY_UNIFORM_FLAGS,
    };
    let result = match trace.native_evaluation(row, "copy V# use") {
        Some(mut evaluation) => buffer_layout_with(v, typed, dwords, &mut evaluation),
        None => buffer_layout_with(v, typed, dwords, &mut Evaluation::off()),
    };
    if WHAT_IF && check == Check::CopyStoreDescFlags {
        // The older partition matrix still checks the intermediate fields.
        // Its visits are shadows. Only the native layout result above seals.
        let linear = if result == Err(why::ADDRESSING) { result } else { Ok(()) };
        copy_decision(trace, check, index, 1, "plain_buffer_addressing", linear)?;
        if typed && matches!(result, Ok(()) | Err(why::STRIDE)) {
            copy_decision(trace, check, index, 2, "typed_buffer_fills_stride", result)?;
        }
    }
    result
}

const COPY_STORE_FLAGS: RowKey<'static> =
    copy_row("dispatch.proof.copy.store_descriptor_flags", "store descriptor supplied");
const COPY_SOURCE_FLAGS: RowKey<'static> =
    copy_row("dispatch.proof.copy.source_descriptor_flags", "source descriptor supplied");
const COPY_UNIFORM_FLAGS: RowKey<'static> = copy_site(
    "copyproof.rs::Env::lower/uni", "dispatch.proof.copy.address.read_flags", "lane-uniform address reads a buffer descriptor",
);

#[inline(always)]
fn buffer_layout_with<P: EvaluationPolicy>(
    v: &Vsharp, typed: bool, dwords: u8, evaluation: &mut Evaluation<'_, P>,
) -> Result<(), &'static str> {
    let layout = decide_buffer_layout(v, typed, dwords, evaluation);
    rdna::consume_decision!(P, evaluation, "wifcomp.copy.buffer_layout.use", layout)
}

#[inline(always)]
fn decide_buffer_layout<P: EvaluationPolicy>(
    v: &Vsharp, typed: bool, dwords: u8, evaluation: &mut Evaluation<'_, P>,
) -> Result<(), &'static str> {
    // RDNA2 ISA Tables 33 and 37: ADD_TID and SWIZZLE_ENABLE change the address (the layout of the swizzled formula is not the affine
    // mixed-radix layout of the lanes this proof evaluates: the dispatch itself runs on the device through the swizzled side of the translated
    // accesses, and the words it stores stay what the device wrote, resolved by the device resolver). CACHE_SWIZZLE (word 1 bit 30) is
    // inert: Table 37 "swizzle texture cache TC L0 cache banks" (`Vsharp::cache_swizzle`), it changes no address and no byte moved.
    if v.add_tid || v.swizzle_en() {
        return rdna::decide!(P, evaluation, "wifcomp.copy.buffer_layout.addressing", Err(why::ADDRESSING));
    }
    if typed {
        let n = u32::from(dwords);
        // Keep the original integer width and DST_SEL proofs, in that order.
        let Some(f) = rdna::format::gfx10(v.format as u16) else {
            return rdna::decide!(P, evaluation, "wifcomp.copy.buffer_layout.unknown_format", Err(why::FORMAT));
        };
        if f.components() as u32 != n || f.bits.iter().take(n as usize).any(|&b| b != 32) || f.num.is_float() {
            return rdna::decide!(P, evaluation, "wifcomp.copy.buffer_layout.format_not_dwords", Err(why::FORMAT));
        }
        if (0..n).any(|k| (v.dst_sel >> (3 * k)) & 7 != 4 + k as u16) {
            return rdna::decide!(P, evaluation, "wifcomp.copy.buffer_layout.component_select", Err(why::SWIZZLE));
        }
        if v.stride != 4 * n {
            return rdna::decide!(P, evaluation, "wifcomp.copy.buffer_layout.stride", Err(why::STRIDE));
        }
    }
    rdna::decide!(P, evaluation, "wifcomp.copy.buffer_layout.linear", Ok(()))
}

/// The most destination bytes one forwarded copy may name: a descriptor heap or a table, not a buffer of data. The forward is
/// evaluated where a word is read, so the size costs nothing per dispatch; the bound only keeps the interval map small.
pub const FORWARD_BYTES_MAX: u64 = 64 << 20;

#[cfg(test)]
pub(super) use tests::copy_operand_witnesses;

#[cfg(test)]
#[path = "issue/allwhy/what_if/wifcomp_copy_witnesses.rs"]
pub(super) mod copy_witnesses;

#[cfg(test)]
mod tests {
    use super::*;
    use rdna::tables as t;

    /// The game's descriptor copy program as its code holds it (38 dwords): `dst[i] = src[i mod d]` for `i < n`, `n` and `d` the
    /// first two dwords of the constant buffer in user SGPRs 8 to 11, the source V# in 0 to 3, the destination V# in 4 to 7.
    pub(super) const KERNEL: [u32; 38] = [
        0xbfa00002, 0xd7460000, 0x04010c0c, 0xf4201a84, 0xfa000000, 0xbf8cc07f, 0x7da8006a, 0xbf88001d, 0xf4200204, 0xfa000004, 0xbf8cc07f, 0x7e020c08, 0x81ea0880, 0x7e025701, 0x100202ff, 0x4f7ffffe,
        0x7e020f01, 0x7ed60501, 0x936a6b6a, 0x9aea6b6a, 0x4a02026a, 0xd56a0001, 0x00020101, 0xd5690001, 0x00020208, 0x4c020300, 0x7d860208, 0x4e040208, 0x02020501, 0x7d860208, 0x4e040208, 0x02020501,
        0xe0002000, 0x80000101, 0xbf8c3f70, 0xe0102000, 0x80010100, 0xbf810000,
    ];

    pub(super) fn insts(w: &[u32]) -> Vec<Inst> {
        rdna::decode_program(w).unwrap()
    }

    // A small assembler for the forms the tests need (encodings: RDNA2 ISA chapter 12).
    pub(super) fn op(table: t::Table, name: &str) -> u32 {
        table.iter().find(|(_, n)| n.split('/').next() == Some(name)).map(|(o, _)| u32::from(*o)).unwrap_or_else(|| panic!("no op {name}"))
    }
    pub(super) fn sop2(name: &str, d: u32, a: u32, b: u32) -> u32 {
        0x8000_0000 | op(t::SOP2, name) << 23 | d << 16 | b << 8 | a
    }
    pub(super) fn sop1(name: &str, d: u32, a: u32) -> u32 {
        0xBE80_0000 | d << 16 | op(t::SOP1, name) << 8 | a
    }
    pub(super) fn sopp(name: &str, simm: u32) -> u32 {
        0xBF80_0000 | op(t::SOPP, name) << 16 | (simm & 0xFFFF)
    }
    pub(super) fn vop2(name: &str, d: u32, s0: u32, v1: u32) -> u32 {
        op(t::VOP2, name) << 25 | d << 17 | v1 << 9 | s0
    }
    pub(super) fn vop1(name: &str, d: u32, s0: u32) -> u32 {
        0x7E00_0000 | d << 17 | op(t::VOP1, name) << 9 | s0
    }
    pub(super) fn vopc(name: &str, s0: u32, v1: u32) -> u32 {
        0x7C00_0000 | op(t::VOPC, name) << 17 | v1 << 9 | s0
    }
    pub(super) fn vop3(name: &str, d: u32, s0: u32, s1: u32, s2: u32) -> [u32; 2] {
        let code = t::VOP3.iter().find(|(_, n)| n.split('/').next() == Some(name)).map(|(o, _)| u32::from(*o)).or_else(|| t::VOP2.iter().find(|(_, n)| *n == name).map(|(o, _)| 0x100 + u32::from(*o))).unwrap_or_else(|| panic!("no vop3 {name}"));
        [0xD400_0000 | code << 16 | d, s0 | s1 << 9 | s2 << 18]
    }
    pub(super) fn smem(name: &str, d: u32, base: u32, off: u32) -> [u32; 2] {
        [0xF400_0000 | op(t::SMEM, name) << 18 | d << 6 | base / 2, off | 125 << 25]
    }
    pub(super) fn mubuf(name: &str, data: u32, vaddr: u32, rsrc: u32, idxen: bool, offen: bool, off: u32) -> [u32; 2] {
        [0xE000_0000 | op(t::MUBUF, name) << 18 | u32::from(idxen) << 13 | u32::from(offen) << 12 | off, vaddr | data << 8 | (rsrc / 4) << 16 | 128 << 24]
    }
    pub(super) fn global(name: &str, data_or_dst: u32, vaddr: u32, saddr: u32, off: u32) -> [u32; 2] {
        let store = name.contains("store");
        [0xDC00_0000 | op(t::GLOBAL, name) << 18 | 2 << 14 | off, vaddr | if store { data_or_dst << 8 } else { 0 } | saddr << 16 | if store { 0 } else { data_or_dst << 24 }]
    }
    const V: u32 = 256;
    pub(super) fn prog(parts: &[&[u32]]) -> Vec<u32> {
        parts.iter().flat_map(|p| p.iter().copied()).collect()
    }

    #[test]
    fn the_proof_accepts_the_remainder_copy_kernel() {
        let s = prove(&insts(&KERNEL), 12).unwrap();
        assert_eq!(s.stores.len(), 1);
        assert_eq!(s.guards.len(), 1);
    }

    #[test]
    fn the_proof_rejects_a_changed_program() {
        // A different scale in the reciprocal: the expansion is not the one that computes the remainder.
        let mut w = KERNEL;
        w[15] = 0x4f7ffffd;
        assert!(prove(&insts(&w), 12).is_err());
        // The load index is the lane index (no remainder): a plain copy, still proven.
        let mut w = KERNEL.to_vec();
        w[32] = 0xe0002000;
        w[33] = 0x80000100;
        assert!(prove(&insts(&w), 12).is_ok());
        // The store index is not the lane index: still an address, but its layout is refused by the dispatch, not the proof; with
        // the user data count moved, the descriptors are no longer unmodified user SGPRs.
        assert!(prove(&insts(&KERNEL), 8).is_err());
    }

    /// V# of a 32-bit unsigned integer, one component, stride 4, `n` records, component x selected.
    pub(super) fn vs(base: u64, n: u32) -> [u32; 4] {
        [base as u32, ((base >> 32) as u32 & 0xFFF) | (4 << 16), n, 0x004 | (20 << 12)]
    }

    /// V# of a raw buffer: `stride` bytes a record, `n` bytes (OOB_SELECT 3).
    pub(super) fn raw_vs(base: u64, stride: u32, n: u32) -> [u32; 4] {
        [base as u32, ((base >> 32) as u32 & 0xFFF) | (stride << 16), n, 3 << 28]
    }

    pub(super) fn user(parts: &[&[u32]]) -> Vec<u32> {
        parts.iter().flat_map(|p| p.iter().copied()).collect()
    }

    const RSRC2: u32 = (12 << 1) | (1 << 7);

    #[test]
    fn a_dispatch_gives_the_copied_range_and_where_each_word_comes_from() {
        let s = prove(&insts(&KERNEL), 12).unwrap();
        let cb = [0x1000, 16 << 16, 1, 0x4dfac];
        let u = user(&[&vs(0x20_0000, 100), &vs(0x10_0000, 180), &cb]);
        let mem = |a: u64| -> Result<u32, &'static str> {
            match a {
                0x1000 => Ok(180),
                0x1004 => Ok(72),
                _ => Err("unknown"),
            }
        };
        // 3 groups of 64 lanes: 192 lanes, 180 records, n = 180: 180 elements; the source index is `i mod 72`.
        let c = dispatch_copy(&s, &u, RSRC2, [3, 1, 1], [64, 1, 1], true, &mem).unwrap();
        assert_eq!((c.dst, c.src), (GuestRange { base: 0x10_0000, len: 720 }, GuestRange { base: 0x20_0000, len: 288 }));
        assert_eq!(c.source_of(0x10_0000), 0x20_0000);
        assert_eq!(c.source_of(0x10_0000 + 4 * 73), 0x20_0000 + 4);
        assert_eq!(c.source_of(0x10_0000 + 4 * 179), 0x20_0000 + 4 * (179 % 72));
        // One group (the launch counts one value on the group axis): the guard and the index are the lane's rank all the same.
        let one = dispatch_copy(&s, &u, RSRC2, [1, 1, 1], [64, 1, 1], true, &mem).unwrap();
        assert_eq!(one.dst.len, 256);
        assert_eq!(one.source_of(0x10_0000 + 4 * 63), 0x20_0000 + 4 * (63 % 72));
        // The guard cuts the copy; a modulus past the source range is refused; a zero modulus is refused.
        let mem2 = |a: u64| -> Result<u32, &'static str> { Ok(if a == 0x1000 { 10 } else { 72 }) };
        assert_eq!(dispatch_copy(&s, &u, RSRC2, [3, 1, 1], [64, 1, 1], true, &mem2).unwrap().dst.len, 40);
        let u2 = user(&[&vs(0x20_0000, 50), &vs(0x10_0000, 180), &cb]);
        assert_eq!(dispatch_copy(&s, &u2, RSRC2, [3, 1, 1], [64, 1, 1], true, &mem).unwrap_err(), why::SOURCE_RANGE);
        let mem3 = |a: u64| -> Result<u32, &'static str> { Ok(if a == 0x1000 { 180 } else { 0 }) };
        assert_eq!(dispatch_copy(&s, &u, RSRC2, [3, 1, 1], [64, 1, 1], true, &mem3).unwrap_err(), why::MODULUS_ZERO);
        // A word the walk does not hold, an overlap, a float format, another launch.
        let none = |_: u64| -> Result<u32, &'static str> { Err("unknown") };
        assert_eq!(dispatch_copy(&s, &u, RSRC2, [3, 1, 1], [64, 1, 1], true, &none).unwrap_err(), why::CONSTANT_UNREAD);
        let u3 = user(&[&vs(0x10_0100, 100), &vs(0x10_0000, 180), &cb]);
        assert_eq!(dispatch_copy(&s, &u3, RSRC2, [3, 1, 1], [64, 1, 1], true, &mem).unwrap_err(), why::OVERLAP);
        let mut u4 = u.clone();
        u4[3] = 0x004 | (22 << 12);
        assert_eq!(dispatch_copy(&s, &u4, RSRC2, [3, 1, 1], [64, 1, 1], true, &mem).unwrap_err(), why::FORMAT);
        assert!(dispatch_copy(&s, &u, RSRC2, [3, 1, 1], [32, 1, 1], true, &mem).is_err());
        assert_eq!(dispatch_copy(&s, &u, RSRC2, [3, 1, 1], [64, 1, 1], false, &mem).unwrap_err(), why::LAUNCH);
        assert!(dispatch_copy(&s, &u, (11 << 1) | (1 << 7), [3, 1, 1], [64, 1, 1], true, &mem).is_err());
    }

    #[test]
    fn observed_copy_preserves_ranges_and_exposes_the_real_overlap_refusal() {
        use super::super::issue::allwhy::what_if::{Outcome, Scope};
        let instructions = insts(&KERNEL);
        let mut visits = Vec::new();
        let shape = prove_with(&instructions, 12, &mut ProofTrace::<true>(Some(&mut visits))).unwrap();
        assert!(visits.iter().any(|v| v.matches(Check::CopyProgStores, Outcome::Exact(true))));
        let end_only = insts(&[sopp("s_endpgm", 0)]);
        assert!(prove_with(&end_only, 12, &mut ProofTrace::<true>(Some(&mut visits))).is_err());
        assert!(visits.iter().any(|v| v.matches(Check::CopyProgStores, Outcome::Exact(false))));

        let cb = [0x1000, 16 << 16, 1, 0x4dfac];
        let memory = |a| match a { 0x1000 => Ok(180), 0x1004 => Ok(72), _ => Err("unknown") };
        let at = At { queue: 1, submit: 2, seq: 3, packet: 4 };
        for (base, expected) in [(0x20_0000, true), (0x10_0100, false)] {
            let u = user(&[&vs(base, 100), &vs(0x10_0000, 180), &cb]);
            let mut scope = Scope::default();
            let mut trace = Trace::<true>::new(Some(&mut scope), at);
            let observed = dispatch_copy_with(&shape, &u, RSRC2, [3, 1, 1], [64, 1, 1], true, &memory, &mut trace);
            let real = dispatch_copy(&shape, &u, RSRC2, [3, 1, 1], [64, 1, 1], true, &memory);
            assert_eq!(observed.as_ref().err(), real.as_ref().err());
            assert_eq!(observed.is_ok(), expected);
            if let (Ok(observed), Ok(real)) = (observed, real) {
                assert_eq!((observed.src, observed.dst), (real.src, real.dst));
                for offset in (0..real.dst.len).step_by(4) {
                    assert_eq!(observed.source_of(real.dst.base + offset), real.source_of(real.dst.base + offset));
                }
            }
            assert!(trace.has_outcome(Check::CopyOverlap, Outcome::Selector {
                taken: expected, route: "store_source_disjoint",
            }));
            assert!(trace.has_outcome(Check::CopyGuardRank, Outcome::Selector {
                taken: true, route: "guard_uses_store_lane_rank",
            }));
        }
    }

    /// Give the catalogue audit both outcomes from the same expression
    /// evaluator the production proof uses.
    pub(in crate::gpu::native_frame) fn copy_operand_witnesses(mut record: impl FnMut(crate::gpu::native_frame::issue::allwhy::what_if::Scope)) {
        use crate::gpu::native_frame::issue::allwhy::what_if::{Outcome, Scope};

        let at = At { queue: 1, submit: 2, seq: 3, packet: 4 };
        fn span(nodes: &[Fnd], id: u32, extent: u64, trace: &mut Trace<'_, true>) -> Result<(u128, u128), &'static str> {
            Spans { nodes, ext: [extent, 1, 1, 1, 1, 1], clip: Vec::new(), memo: HashMap::new() }.iv(id, trace)
        }
        for (extent, valid) in [(1, true), (2, false)] {
            let nodes = [Fnd::Leaf(0), Fnd::Const(u64::from(u32::MAX)), Fnd::Bin(Op::Add, 0, 1),
                Fnd::Bin(Op::Shl, 1, 0), Fnd::Add64(2, 3)];
            let mut scope = Scope::default();
            let mut trace = Trace::new(Some(&mut scope), at);
            assert_eq!(span(&nodes, 4, extent, &mut trace).is_ok(), valid);
            assert!(trace.has_outcome(Check::CopyIntervalWrap, Outcome::Exact(valid)));
            assert!(trace.has_outcome(Check::CopyIntervalShift, Outcome::Exact(valid)));
            if !valid {
                // Both independent failures are observable. The strict
                // first failure remains the left child's wrapping sum.
                assert_eq!(span(&nodes, 4, extent, &mut trace), Err(why::WRAP));
            }
            record(scope);
        }

        let shape = CopyShape {
            nodes: vec![Nd::User(0), Nd::Const(1), Nd::Const(u64::MAX), Nd::Div(1, 0),
                Nd::Add64(0, 2), Nd::Tid(1), Nd::Add64(3, 4)].into(),
            dep: vec![false, false, false, false, false, true, false].into(),
            reqs: Vec::new().into(),
            guards: Vec::new(),
            stores: Vec::new(),
        };
        for (user, comps, fail) in [(vec![0], 2, why::MODULUS_ZERO), (vec![1], 1, why::WRAP), (vec![], 1, why::USER_SHORT)] {
            let mut env = Env {
                shape: &shape, user: &user, known_user: None, word: &|_| panic!("no loads in this expression"),
                sys: [None; 3], tid_comps: comps, vals: Default::default(), low: Vec::new(), lowered: Default::default(),
            };
            let mut scope = Scope::default();
            let mut trace = Trace::<true>::new(Some(&mut scope), at);
            assert_eq!(env.uni(6, &mut trace), Err(fail));
            assert_eq!(env.lower(5, &mut trace).is_ok(), comps == 2);
            if user == [0] {
                assert!(trace.has_outcome(Check::CopyAddressDivisor, Outcome::Exact(false)));
                assert!(trace.has_outcome(Check::CopyAddressArithmetic, Outcome::Exact(true)));
            }
            record(scope);
        }

        let mut scope = Scope::default();
        let mut trace = Trace::<true>::new(Some(&mut scope), at);
        trace.program_shapes(1, 0x1000, 12, || Ok(insts(&KERNEL)));
        trace.program_shapes(2, 0x2000, 12, || Ok(insts(&[sopp("s_endpgm", 0)])));
        assert!(trace.has_outcome(Check::CopyShape, Outcome::Exact(true)));
        assert!(trace.has_outcome(Check::CopyShape, Outcome::Exact(false)));
        record(scope);

        let shape = CopyShape {
            nodes: vec![Nd::Const(4), Nd::Const(13)].into(),
            dep: vec![false, false].into(),
            reqs: Vec::new().into(),
            guards: Vec::new(),
            stores: Vec::new(),
        };
        let req = Req::Buf { vs: 0, off: 0, inner: 1, dwords: 1, idx: true, typed: false };
        for (stride, len, flags, expected) in [(32, 16, 0, Ok(())), (16, 16, 0, Err(why::SOURCE_RANGE)),
            (32, 7, 0, Err(why::SOURCE_RANGE)), (16, 7, 1 << 31, Err(why::ADDRESSING))] {
            let mut user = raw_vs(0x1000, stride, len);
            user[1] |= flags;
            let mut env = Env {
                shape: &shape, user: &user, known_user: None, word: &|_| panic!("bounds check must not load"),
                sys: [None; 3], tid_comps: 1, vals: Default::default(), low: Vec::new(), lowered: Default::default(),
            };
            let mut scope = Scope::default();
            let mut trace = Trace::<true>::new(Some(&mut scope), at);
            let mut native = Trace::<false>::new(None, at);
            assert_eq!(env.uniform_read_bounds(0, req, &mut native), expected);
            assert_eq!(env.uniform_read_bounds(0, req, &mut trace), expected);
            assert!(trace.has_outcome(Check::CopyAddressFlags, Outcome::Exact(flags == 0)));
            if flags == 0 {
                assert!(trace.has_outcome(Check::CopyAddressExtent, Outcome::Exact(len >= 8)));
                assert!(trace.has_outcome(Check::CopyAddressStride, Outcome::Exact(stride >= 17)));
            }
            record(scope);
        }

        let shape = prove(&insts(&KERNEL), 12).unwrap();
        for (records, control, bound, divisor, dst, expected) in [
            (1, 16 << 16, 180, 72, 0x20_0000, true),
            (1, 16 << 16, 180, 72, 0x10_0100, false),
            (1, 16 << 16, 180, 0, 0x20_0000, false),
            (1, 16 << 16, 0, 72, 0x20_0000, false),
            (0, 16 << 16, 180, 72, 0x20_0000, false),
            (1, (16 << 16) | (1 << 30), 180, 72, 0x20_0000, false),
        ] {
            let cb = [0x1000, control, records, 0x4dfac];
            let user = user(&[&vs(dst, 100), &vs(0x10_0000, 180), &cb]);
            let word = |address| match address { 0x1000 => Ok(bound), 0x1004 => Ok(divisor), _ => Err("missing") };
            let mut scope = Scope::default();
            let mut trace = Trace::<true>::new(Some(&mut scope), at);
            for (groups, whole) in [([3, 1, 1], true), ([0, 1, 1], true), ([3, 1, 1], false)] {
                let direct = dispatch_copy(&shape, &user, RSRC2, groups, [64, 1, 1], whole, &word).map(|_| ());
                if whole && groups[0] != 0 {
                    assert_eq!(direct.is_ok(), expected);
                }
                let observed = dispatch_copy_with(&shape, &user, RSRC2, groups, [64, 1, 1], whole, &word, &mut trace).map(|_| ());
                assert_eq!(observed, direct);
                trace.result(Check::CopyLaunch, &direct);
                let known: Vec<_> = user.iter().copied().map(Some).collect();
                trace.copy_proof(&shape, &known, RSRC2, groups, [64, 1, 1], whole, &word);
                assert!(trace.has_outcome(Check::CopyLaunch, Outcome::Assumed {
                    pass: direct.is_ok(), proof: "recorded_launch_with_command_entry_words",
                }));
            }
            record(scope);
        }
    }

    /// `s12 = gid x`, `v1 = (s12 << 6) + v0`, the lane index with 64 lanes a group.
    pub(super) fn lane_index() -> Vec<u32> {
        let a = vop3("v_lshl_add_u32", 1, 12, 134, V);
        vec![a[0], a[1]]
    }

    #[test]
    fn a_raw_dwordx4_copy_with_a_guard_through_saveexec_and_a_branch() {
        // dst[i] = src[i] (16 bytes each) for i < n, `n` the first dword of the constant buffer (SGPRs 8 to 11).
        let ld = smem("s_buffer_load_dword", 13, 8, 0);
        let l = mubuf("buffer_load_dwordx4", 2, 1, 0, true, false, 0);
        let st = mubuf("buffer_store_dwordx4", 2, 1, 4, true, false, 0);
        // v_cmp_gt_u32 vcc, s13, v1 : n > i; then s_and_saveexec_b32 s14, vcc_lo; s_cbranch_execz to the restore.
        let p = prog(&[&ld, &[sopp("s_waitcnt", 0)], &lane_index(), &[vopc("v_cmp_gt_u32", 13, 1)], &[sop1("s_and_saveexec_b32", 14, 106)], &[sopp("s_cbranch_execz", 5)], &l, &[sopp("s_waitcnt", 0)], &st, &[sop2("s_or_b32", 126, 126, 14), sopp("s_endpgm", 0)]]);
        let s = prove(&insts(&p), 12).unwrap();
        assert_eq!((s.stores.len(), s.stores[0].data.len(), s.guards.len()), (1, 4, 1));
        let u = user(&[&raw_vs(0x20_0000, 16, 4096), &raw_vs(0x10_0000, 16, 4096), &[0x1000, 16 << 16, 1, 0x4dfac]]);
        let mem = |a: u64| -> Result<u32, &'static str> { if a == 0x1000 { Ok(100) } else { Err("unknown") } };
        let c = dispatch_copy(&s, &u, RSRC2, [2, 1, 1], [64, 1, 1], true, &mem).unwrap();
        assert_eq!(c.dst, GuestRange { base: 0x10_0000, len: 1600 });
        assert_eq!(c.src, GuestRange { base: 0x20_0000, len: 1600 });
        for k in [0u64, 1, 5, 399] {
            assert_eq!(c.source_of(0x10_0000 + 4 * k), 0x20_0000 + 4 * k);
        }
        // The load reads past the descriptor (the source has too few bytes for 100 elements): refused, no word is zero-filled.
        let u2 = user(&[&raw_vs(0x20_0000, 16, 800), &raw_vs(0x10_0000, 16, 4096), &[0x1000, 16 << 16, 1, 0x4dfac]]);
        assert_eq!(dispatch_copy(&s, &u2, RSRC2, [2, 1, 1], [64, 1, 1], true, &mem).unwrap_err(), why::SOURCE_RANGE);
        // A destination with room for fewer elements drops the rest (writes out of range are dropped): the copy is the prefix.
        let u3 = user(&[&raw_vs(0x20_0000, 16, 4096), &raw_vs(0x10_0000, 16, 160), &[0x1000, 16 << 16, 1, 0x4dfac]]);
        assert_eq!(dispatch_copy(&s, &u3, RSRC2, [2, 1, 1], [64, 1, 1], true, &mem).unwrap().dst.len, 160);
    }

    #[test]
    fn a_global_copy_with_a_scalar_base_and_a_byte_offset() {
        // s[0:1] source, s[2:3] destination, s4 the workgroup id; no guard: every lane copies one dword.
        let a = vop3("v_lshl_add_u32", 1, 4, 134, V);
        let p = prog(&[&a, &[vop2("v_lshlrev_b32", 1, 130, 1)], &global("global_load_dword", 2, 1, 0, 0), &[sopp("s_waitcnt", 0)], &global("global_store_dword", 2, 1, 2, 0), &[sopp("s_endpgm", 0)]]);
        let s = prove(&insts(&p), 4).unwrap();
        let u = [0x30_0000, 0, 0x40_0000, 0];
        let none = |_: u64| -> Result<u32, &'static str> { Err("x") };
        let c = dispatch_copy(&s, &u, 4 << 1 | 1 << 7, [3, 1, 1], [64, 1, 1], true, &none).unwrap();
        assert_eq!((c.dst, c.src), (GuestRange { base: 0x40_0000, len: 768 }, GuestRange { base: 0x30_0000, len: 768 }));
        assert_eq!(c.source_of(0x40_0000 + 4 * 130), 0x30_0000 + 4 * 130);
        // A load through an address in a VGPR pair is not followed.
        let p2 = prog(&[&a, &[vop2("v_lshlrev_b32", 1, 130, 1)], &global("global_load_dword", 2, 1, 125, 0), &[sopp("s_waitcnt", 0)], &global("global_store_dword", 2, 1, 2, 0), &[sopp("s_endpgm", 0)]]);
        assert_eq!(prove(&insts(&p2), 4).unwrap_err(), "copy_proof_load_form:global_load_dword");
    }

    #[test]
    fn a_two_dimensional_launch_with_a_pitch_from_user_data() {
        // user: src V# 0..3, dst V# 4..7, pitch 8; system SGPRs: gid x = s9, gid y = s10. x = gid x * 8 + tid x, y = gid y * 8 + tid y,
        // index = y * pitch + x; typed one-component copy.
        let x = vop3("v_lshl_add_u32", 2, 9, 131, V);
        let y = vop3("v_lshl_add_u32", 3, 10, 131, V + 1);
        let m = vop3("v_mul_lo_u32", 3, 8, V + 3, 0);
        let p = prog(&[&x, &y, &m, &[vop2("v_add_u32", 2, V + 2, 3)], &mubuf("buffer_load_format_x", 4, 2, 0, true, false, 0), &[sopp("s_waitcnt", 0)], &mubuf("buffer_store_format_x", 4, 2, 4, true, false, 0), &[sopp("s_endpgm", 0)]]);
        let s = prove(&insts(&p), 9).unwrap();
        let u = user(&[&vs(0x20_0000, 1000), &vs(0x10_0000, 1000), &[16]]);
        let none = |_: u64| -> Result<u32, &'static str> { Err("x") };
        let rsrc2 = 9 << 1 | 1 << 7 | 1 << 8 | 1 << 11;
        // 16 x 24 lanes, a pitch of 16.
        let c = dispatch_copy(&s, &u, rsrc2, [2, 3, 1], [8, 8, 1], true, &none).unwrap();
        assert_eq!(c.dst, GuestRange { base: 0x10_0000, len: 4 * 16 * 24 });
        for e in [0u64, 7, 8, 15, 16, 100, 383] {
            assert_eq!(c.source_of(0x10_0000 + 4 * e), 0x20_0000 + 4 * e);
        }
        // A pitch that is not the width the launch covers leaves a layout that is not dense.
        let u2 = user(&[&vs(0x20_0000, 1000), &vs(0x10_0000, 1000), &[20]]);
        assert_eq!(dispatch_copy(&s, &u2, rsrc2, [2, 3, 1], [8, 8, 1], true, &none).unwrap_err(), why::STORE_LAYOUT);
        // The thread id of Y is not initialised when TIDIG_COMP_CNT is 0.
        assert_eq!(dispatch_copy(&s, &u, 9 << 1 | 1 << 7 | 1 << 8, [2, 3, 1], [8, 8, 1], true, &none).unwrap_err(), why::THREAD_ID);
    }

    #[test]
    fn a_power_of_two_mask_and_a_shift_map_the_index() {
        // load index = i & 7 (a ring of 8 elements), store index i; typed copy, 64 lanes.
        let idx = vop2("v_and_b32", 2, 135, 1);
        let p = prog(&[&lane_index(), &[idx], &mubuf("buffer_load_format_x", 3, 2, 0, true, false, 0), &[sopp("s_waitcnt", 0)], &mubuf("buffer_store_format_x", 3, 1, 4, true, false, 0), &[sopp("s_endpgm", 0)]]);
        let s = prove(&insts(&p), 12).unwrap();
        let u = user(&[&vs(0x20_0000, 8), &vs(0x10_0000, 64), &[0; 4]]);
        let none = |_: u64| -> Result<u32, &'static str> { Err("x") };
        let c = dispatch_copy(&s, &u, RSRC2, [1, 1, 1], [64, 1, 1], true, &none).unwrap();
        assert_eq!(c.src, GuestRange { base: 0x20_0000, len: 32 });
        assert_eq!(c.source_of(0x10_0000 + 4 * 13), 0x20_0000 + 4 * 5);
        // The source has 4 records, so index 7 is out of range: refused (a read out of range returns 0).
        let u2 = user(&[&vs(0x20_0000, 4), &vs(0x10_0000, 64), &[0; 4]]);
        assert_eq!(dispatch_copy(&s, &u2, RSRC2, [1, 1, 1], [64, 1, 1], true, &none).unwrap_err(), why::SOURCE_RANGE);
    }

    /// The unsigned division the game's compiler emits, with `d` in `s8`..., `n` not guarded: remainder or quotient of the lane index
    /// `v1` by the dword at `s12`, as a typed copy index.
    fn division(quotient: bool) -> Vec<u32> {
        let ldd = smem("s_buffer_load_dword", 13, 8, 4);
        let mut w = prog(&[&ldd, &[sopp("s_waitcnt", 0)], &lane_index()]);
        let mulf = [vop2("v_mul_f32", 2, 255, 2), 0x4f7ffffe];
        w.extend(prog(&[&[vop1("v_cvt_f32_u32", 2, 13), sop2("s_sub_i32", 14, 128, 13), vop1("v_rcp_iflag_f32", 2, V + 2)], &mulf, &[vop1("v_cvt_u32_f32", 2, V + 2), vop1("v_readfirstlane_b32", 15, V + 2), sop2("s_mul_i32", 14, 14, 15), sop2("s_mul_hi_u32", 14, 14, 15), vop2("v_add_u32", 2, 14, 2)]]));
        let q0 = vop3("v_mul_hi_u32", 2, V + 2, V + 1, 0);
        let qd = vop3("v_mul_lo_u32", 3, 13, V + 2, 0);
        w.extend(prog(&[&q0, &qd, &[vop2("v_sub_u32", 4, V + 1, 3)]]));
        // v2 = q, v4 = r.
        for _ in 0..2 {
            let mut round = vec![vopc("v_cmp_le_u32", 13, 4)];
            if quotient {
                round.insert(0, vop2("v_add_u32", 5, 129, 2));
            }
            round.push(vop2("v_subrev_u32", 6, 13, 4));
            round.push(vop2("v_cndmask_b32", 4, V + 4, 6));
            if quotient {
                round.push(vop2("v_cndmask_b32", 2, V + 2, 5));
            }
            w.extend(round);
        }
        let idx = if quotient { 2 } else { 4 };
        w.extend(prog(&[&mubuf("buffer_load_format_x", 7, idx, 0, true, false, 0), &[sopp("s_waitcnt", 0)], &mubuf("buffer_store_format_x", 7, 1, 4, true, false, 0), &[sopp("s_endpgm", 0)]]));
        w
    }

    #[test]
    fn the_division_sequence_is_the_remainder_or_the_quotient_and_nothing_else() {
        let u = user(&[&vs(0x20_0000, 1000), &vs(0x10_0000, 64), &[0x1000, 16 << 16, 1, 0x4dfac]]);
        let mem = |a: u64| -> Result<u32, &'static str> { if a == 0x1004 { Ok(5) } else { Err("x") } };
        for quotient in [false, true] {
            let s = prove(&insts(&division(quotient)), 12).unwrap_or_else(|e| panic!("{quotient}: {e}"));
            let c = dispatch_copy(&s, &u, RSRC2, [1, 1, 1], [64, 1, 1], true, &mem).unwrap();
            for e in [0u64, 4, 5, 6, 63] {
                let want = if quotient { e / 5 } else { e % 5 };
                assert_eq!(c.source_of(0x10_0000 + 4 * e), 0x20_0000 + 4 * want, "{quotient} {e}");
            }
            // d = 0 is refused.
            let zero = |_: u64| -> Result<u32, &'static str> { Ok(0) };
            assert_eq!(dispatch_copy(&s, &u, RSRC2, [1, 1, 1], [64, 1, 1], true, &zero).unwrap_err(), why::MODULUS_ZERO);
        }
        // A correction missing: the value is a stage of the division, not the remainder.
        let mut w = division(false);
        let at = w.iter().rposition(|&x| x == vop2("v_cndmask_b32", 4, V + 4, 6)).unwrap();
        w.remove(at);
        w.remove(at - 1);
        w.remove(at - 2);
        assert!(prove(&insts(&w), 12).is_err());
    }

    fn vop3_lit(name: &str, d: u32, s0: u32, s1: u32, s2: u32, lit: u32) -> [u32; 3] {
        let a = vop3(name, d, s0, s1, s2);
        [a[0], a[1], lit]
    }

    #[test]
    fn a_division_by_a_constant_through_a_reciprocal_and_a_shift_is_exact_or_refused() {
        // 10: x / 10 = mulhi(x, 0xCCCCCCCD) >> 3 for every 32-bit x (m * 10 = 2^35 + 4, e = 4 <= 2^3).
        assert_eq!(magic_divisor(0xCCCC_CCCD, 3), Some(10));
        assert_eq!(magic_divisor(0xCCCC_CCCD, 2), Some(5));
        // 7 needs a 33-bit multiplier: with the 32-bit one the error term is above 2^s.
        assert_eq!(magic_divisor(0x2492_4925, 0), None);
        assert_eq!(magic_divisor(0x2492_4925, 1), None);
        // The claim of the comment, over the boundary values of every multiple's neighbours for a few divisors.
        for (m, s) in [(0xCCCC_CCCDu64, 3u32), (0xCCCC_CCCD, 2), (0xAAAA_AAABu64, 1)] {
            let d = magic_divisor(m, s).unwrap();
            let mut k = 0u64;
            while k * d + d < (1 << 32) {
                for x in [k * d, k * d + d - 1] {
                    assert_eq!(((x * m) >> 32) >> s, x / d, "{m:#x} {s} {x}");
                }
                k += 1;
            }
        }
        // The index map x / 5 and x - (x / 5) * 5 from the instructions: typed copy, load index from the map, 64 lanes.
        let q = vop3_lit("v_mul_hi_u32", 2, 255, V + 1, 0, 0xCCCC_CCCD);
        let sh = vop2("v_lshrrev_b32", 2, 130, 2);
        let mul5 = vop3("v_mul_lo_u32", 3, 133, V + 2, 0);
        let rem = vop2("v_sub_u32", 4, V + 1, 3);
        let quot = prog(&[&lane_index(), &q, &[sh], &mubuf("buffer_load_format_x", 5, 2, 0, true, false, 0), &[sopp("s_waitcnt", 0)], &mubuf("buffer_store_format_x", 5, 1, 4, true, false, 0), &[sopp("s_endpgm", 0)]]);
        let remp = prog(&[&lane_index(), &q, &[sh], &mul5, &[rem], &mubuf("buffer_load_format_x", 5, 4, 0, true, false, 0), &[sopp("s_waitcnt", 0)], &mubuf("buffer_store_format_x", 5, 1, 4, true, false, 0), &[sopp("s_endpgm", 0)]]);
        let u = user(&[&vs(0x20_0000, 64), &vs(0x10_0000, 64), &[0; 4]]);
        let none = |_: u64| -> Result<u32, &'static str> { Err("x") };
        let c = dispatch_copy(&prove(&insts(&quot), 12).unwrap(), &u, RSRC2, [1, 1, 1], [64, 1, 1], true, &none).unwrap();
        assert_eq!((c.source_of(0x10_0000 + 4 * 63), c.src.len), (0x20_0000 + 4 * 12, 52));
        let c = dispatch_copy(&prove(&insts(&remp), 12).unwrap(), &u, RSRC2, [1, 1, 1], [64, 1, 1], true, &none).unwrap();
        assert_eq!((c.source_of(0x10_0000 + 4 * 63), c.src.len), (0x20_0000 + 4 * 3, 20));
        // 7 (the 33-bit multiplier's low part): the value is not a division but it is still the exact value of the two operations,
        // which the lanes evaluate as they are.
        let bad = prog(&[&lane_index(), &vop3_lit("v_mul_hi_u32", 2, 255, V + 1, 0, 0x2492_4925), &[sh], &mubuf("buffer_load_format_x", 5, 2, 0, true, false, 0), &[sopp("s_waitcnt", 0)], &mubuf("buffer_store_format_x", 5, 1, 4, true, false, 0), &[sopp("s_endpgm", 0)]]);
        let c = dispatch_copy(&prove(&insts(&bad), 12).unwrap(), &u, RSRC2, [1, 1, 1], [64, 1, 1], true, &none).unwrap();
        assert_eq!(c.source_of(0x10_0000 + 4 * 63), 0x20_0000 + 4 * ((63u64 * 0x2492_4925) >> 32 >> 2));
    }

    #[test]
    fn what_the_proof_cannot_follow_is_named_with_the_instruction() {
        // A loop (a branch back).
        let p = prog(&[&lane_index(), &[sopp("s_branch", 0xFFFF)], &[sopp("s_endpgm", 0)]]);
        assert!(prove(&insts(&p), 12).unwrap_err().starts_with("copy_proof_branch_or_unlisted_scalar_op"));
        // A float operation.
        let p = prog(&[&[vop2("v_add_f32", 1, 128, 1)], &[sopp("s_endpgm", 0)]]);
        assert!(prove(&insts(&p), 12).unwrap_err().ends_with("v_add_f32"));
        // A store of data that was not loaded.
        let p = prog(&[&lane_index(), &mubuf("buffer_store_dword", 2, 1, 4, true, false, 0), &[sopp("s_endpgm", 0)]]);
        assert!(prove(&insts(&p), 12).unwrap_err().starts_with("copy_proof_store_data_not_loaded"));
        // A load after the store may read what it wrote.
        let l = mubuf("buffer_load_dword", 2, 1, 0, true, false, 0);
        let st = mubuf("buffer_store_dword", 2, 1, 4, true, false, 0);
        let p = prog(&[&lane_index(), &l, &[sopp("s_waitcnt", 0)], &st, &l, &[sopp("s_endpgm", 0)]]);
        assert!(prove(&insts(&p), 12).unwrap_err().starts_with("copy_proof_load_after_store"));
        // A guard that is not a prefix of the lanes.
        let p = prog(&[&lane_index(), &[vopc("v_cmpx_lt_u32", 130, 1)], &mubuf("buffer_load_dword", 2, 1, 0, true, false, 0), &[sopp("s_waitcnt", 0)], &mubuf("buffer_store_dword", 2, 1, 4, true, false, 0), &[sopp("s_endpgm", 0)]]);
        assert!(prove(&insts(&p), 12).unwrap_err().starts_with("copy_proof_guard_form"));
        // A write of EXEC by anything but the guard.
        let p = prog(&[&[sop1("s_mov_b32", 126, 128)], &[sopp("s_endpgm", 0)]]);
        assert!(prove(&insts(&p), 12).unwrap_err().starts_with("copy_proof_guard_form"));
        // No store at all.
        assert_eq!(prove(&insts(&prog(&[&[sopp("s_endpgm", 0)]])), 12).unwrap_err(), "copy_proof_no_store");
    }

    #[test]
    fn an_index_that_may_wrap_32_bits_is_refused() {
        // load index = i * 0x10000000 wraps for 64 lanes of 4 groups.
        let sh = vop2("v_lshlrev_b32", 2, 155, 1);
        let p = prog(&[&lane_index(), &[sh], &mubuf("buffer_load_dword", 3, 2, 0, true, false, 0), &[sopp("s_waitcnt", 0)], &mubuf("buffer_store_dword", 3, 1, 4, true, false, 0), &[sopp("s_endpgm", 0)]]);
        let s = prove(&insts(&p), 12).unwrap();
        let u = user(&[&raw_vs(0x20_0000, 4, 1 << 20), &raw_vs(0x10_0000, 4, 1 << 20), &[0; 4]]);
        let none = |_: u64| -> Result<u32, &'static str> { Err("x") };
        // v1 << 27: lanes up to 255 overflow 32 bits.
        assert_eq!(dispatch_copy(&s, &u, RSRC2, [4, 1, 1], [64, 1, 1], true, &none).unwrap_err(), why::WRAP);
    }
    /// R16 (rows proof 127, desc 130): names the program refusals the other tests do not reach, each from a one-instruction change of a
    /// proved copy. The name carries the instruction form after a colon (`why:form`). Cost: none per frame (a proof runs once per
    /// distinct program).
    #[test]
    fn r16_the_program_refusals_not_reached_elsewhere_are_named() {
        let end = [sopp("s_endpgm", 0)];
        let wait = [sopp("s_waitcnt", 0)];
        let ld = mubuf("buffer_load_format_x", 3, 1, 0, true, false, 0);
        let st = mubuf("buffer_store_format_x", 3, 1, 4, true, false, 0);
        let name = |p: &[u32]| prove(&insts(p), 12).unwrap_err();
        // The unchanged copy is proved.
        assert!(prove(&insts(&prog(&[&lane_index(), &ld, &wait, &st, &end])), 12).is_ok());
        // A store of a form the proof has no rule for.
        let p = prog(&[&lane_index(), &mubuf("buffer_store_byte", 3, 1, 4, true, false, 0), &end]);
        assert_eq!(name(&p), "copy_proof_store_form:buffer_store_byte");
        // A load or store address no expression gives (v9 is never written).
        let p = prog(&[&lane_index(), &mubuf("buffer_load_format_x", 3, 9, 0, true, false, 0), &wait, &st, &end]);
        assert!(name(&p).starts_with("copy_proof_load_address_unknown"), "{}", name(&p));
        let p = prog(&[&lane_index(), &ld, &wait, &mubuf("buffer_store_format_x", 3, 9, 4, true, false, 0), &end]);
        assert!(name(&p).starts_with("copy_proof_store_address_unknown"), "{}", name(&p));
        // A descriptor that is not four unmodified user SGPRs (s16 is a system register at 12 user SGPRs).
        let p = prog(&[&lane_index(), &mubuf("buffer_load_format_x", 3, 1, 16, true, false, 0), &wait, &st, &end]);
        assert!(name(&p).starts_with("copy_proof_descriptor_not_user_data"), "{}", name(&p));
        // A VOP3 with the clamp bit set is not the plain operation.
        let mut a = lane_index();
        a[0] |= 1 << 15;
        let p = prog(&[&a, &ld, &wait, &st, &end]);
        assert!(name(&p).starts_with("copy_proof_instruction_modifiers"), "{}", name(&p));
        // A scalar buffer load from a base that is not a user descriptor.
        let p = prog(&[&smem("s_buffer_load_dword", 13, 16, 0), &wait, &lane_index(), &ld, &wait, &st, &end]);
        assert!(name(&p).starts_with("copy_proof_scalar_load_form"), "{}", name(&p));
        // Work after the guard's branch target other than the exec restore.
        let ldc = smem("s_buffer_load_dword", 13, 8, 0);
        let body = prog(&[&ldc, &wait, &lane_index(), &[vopc("v_cmp_gt_u32", 13, 1)], &[sop1("s_and_saveexec_b32", 14, 106)], &[sopp("s_cbranch_execz", 5)], &ld, &wait, &st]);
        let restore = [sop2("s_or_b32", 126, 126, 14)];
        assert!(prove(&insts(&prog(&[&body, &restore, &end])), 12).is_ok());
        let p = prog(&[&body, &restore, &[vop1("v_mov_b32", 9, 129)], &end]);
        assert!(name(&p).starts_with("copy_proof_work_after_the_guard_ends"), "{}", name(&p));
    }

    /// R16 (rows proof 128, desc 130): the dispatch refusals of the descriptor and the launch the other tests do not reach. V# word 1 bit
    /// 31 is SWIZZLE_ENABLE, bit 30 CACHE_SWIZZLE (Mesa `gfx10-rsrc.json` SQ_BUF_RSRC_WORD1), word 3 bit 23 ADD_TID_ENABLE (RDNA2 ISA 8.1.8
    /// Table 37): any of them is `copy_descriptor_thread_id_or_swizzled_addressing`, in the source and in the destination descriptor.
    /// Cost: none per frame beyond the dispatch's own proof (a few comparisons of the descriptor words).
    #[test]
    fn r16_the_dispatch_refuses_a_descriptor_or_launch_it_cannot_follow() {
        let wait = [sopp("s_waitcnt", 0)];
        let end = [sopp("s_endpgm", 0)];
        let ld = mubuf("buffer_load_format_x", 3, 1, 0, true, false, 0);
        let st = mubuf("buffer_store_format_x", 3, 1, 4, true, false, 0);
        let s = prove(&insts(&prog(&[&lane_index(), &ld, &wait, &st, &end])), 12).unwrap();
        let none = |_: u64| -> Result<u32, &'static str> { Err("x") };
        let base = user(&[&vs(0x20_0000, 64), &vs(0x10_0000, 64), &[0; 4]]);
        let go = |u: &[u32], g: [u32; 3]| dispatch_copy(&s, u, RSRC2, g, [64, 1, 1], true, &none);
        assert_eq!(go(&base, [1, 1, 1]).unwrap().dst.len, 256);
        assert_eq!(go(&base, [0, 1, 1]).unwrap_err(), why::EMPTY);
        for d in [0usize, 4] {
            for (word, bit) in [(1usize, 31u32), (3, 23)] {
                let mut u = base.clone();
                u[d + word] |= 1 << bit;
                assert_eq!(go(&u, [1, 1, 1]).unwrap_err(), why::ADDRESSING, "descriptor {d} word {word} bit {bit}");
            }
            // CACHE_SWIZZLE (covdesc2v2, COVDESC-0034) changes no address: the proof is what it is without the bit.
            let mut u = base.clone();
            u[d + 1] |= 1 << 30;
            assert_eq!(go(&u, [1, 1, 1]), go(&base, [1, 1, 1]), "descriptor {d}: CACHE_SWIZZLE");
        }
        // The destination selects: component x from selector 5 (G) is a swizzled component.
        let mut u = base.clone();
        u[7] = 0x005 | (20 << 12);
        assert_eq!(go(&u, [1, 1, 1]).unwrap_err(), why::SWIZZLE);
        // A source stride that is not the element (a destination stride other than the element changes the store layout first).
        let mut u = base.clone();
        u[1] = (u[1] & 0xFFFF) | (8 << 16);
        assert_eq!(go(&u, [1, 1, 1]).unwrap_err(), why::STRIDE);
        // User data that ends before the destination descriptor.
        assert_eq!(go(&base[..6], [1, 1, 1]).unwrap_err(), why::USER_SHORT);
        // A destination past the forwarding bound (2^25 records of 4 B is 128 MiB).
        let big = user(&[&vs(0x1000_0000, 1 << 25), &vs(0x2000_0000, 1 << 25), &[0; 4]]);
        assert_eq!(go(&big, [1 << 19, 1, 1]).unwrap_err(), why::TOO_LARGE);
        assert!(go(&big, [1 << 18, 1, 1]).is_ok(), "64 MiB is the bound itself");
    }

    /// R16 (row proof 128): a guard on a value that is not the lane's rank, a constant buffer with no bytes, and stores that overlap or
    /// differ in layout.
    #[test]
    fn r16_a_guard_a_constant_buffer_and_stores_that_do_not_tile_the_element_are_named() {
        let wait = [sopp("s_waitcnt", 0)];
        let end = [sopp("s_endpgm", 0)];
        let ldc = smem("s_buffer_load_dword", 13, 8, 0);
        let ld = mubuf("buffer_load_dword", 2, 1, 0, true, false, 0);
        let st = mubuf("buffer_store_dword", 2, 1, 4, true, false, 0);
        let restore = [sop2("s_or_b32", 126, 126, 14)];
        let guarded = |lane: &[u32]| prog(&[&ldc, &wait, &lane_index(), lane, &[vopc("v_cmp_gt_u32", 13, if lane.is_empty() { 1 } else { 3 })], &[sop1("s_and_saveexec_b32", 14, 106)], &[sopp("s_cbranch_execz", 5)], &ld, &wait, &st, &restore, &end]);
        let u = |n: u32| user(&[&raw_vs(0x20_0000, 4, 4096), &raw_vs(0x10_0000, 4, 4096), &[0x1000, 4 << 16, n, 0x4dfac]]);
        let mem = |a: u64| -> Result<u32, &'static str> { if a == 0x1000 { Ok(100) } else { Err("x") } };
        // The guard on the lane index is a prefix: 100 elements.
        let s = prove(&insts(&guarded(&[])), 12).unwrap();
        assert_eq!(dispatch_copy(&s, &u(1), RSRC2, [2, 1, 1], [64, 1, 1], true, &mem).unwrap().dst.len, 400);
        // The guard on twice the lane index is not the rank of a lane in the stored layout.
        let s = prove(&insts(&guarded(&[vop2("v_lshlrev_b32", 3, 129, 1)])), 12).unwrap();
        assert_eq!(dispatch_copy(&s, &u(1), RSRC2, [2, 1, 1], [64, 1, 1], true, &mem).unwrap_err(), why::GUARD_RANK);
        // The bound is read from a constant buffer of no records: RDNA2 ISA 8.1 Table 35, every access is out of range.
        let s = prove(&insts(&guarded(&[])), 12).unwrap();
        assert_eq!(dispatch_copy(&s, &u(0), RSRC2, [2, 1, 1], [64, 1, 1], true, &mem).unwrap_err(), why::CONSTANT_BUFFER);
        // Two stores to the same dword of the element leave no clean tiling; two stores whose lane steps differ are not one layout.
        let two = mubuf("buffer_load_dwordx2", 2, 1, 0, true, false, 0);
        let same = prog(&[&lane_index(), &two, &wait, &mubuf("buffer_store_dword", 2, 1, 4, true, false, 0), &mubuf("buffer_store_dword", 3, 1, 4, true, false, 0), &end]);
        let s = prove(&insts(&same), 12).unwrap();
        let v = user(&[&raw_vs(0x20_0000, 8, 4096), &raw_vs(0x10_0000, 4, 4096), &[0; 4]]);
        assert_eq!(dispatch_copy(&s, &v, RSRC2, [1, 1, 1], [64, 1, 1], true, &mem).unwrap_err(), why::STORES_GAP);
        let doubled = prog(&[&lane_index(), &[vop2("v_lshlrev_b32", 5, 129, 1)], &two, &wait, &mubuf("buffer_store_dword", 2, 1, 4, true, false, 0), &mubuf("buffer_store_dword", 3, 5, 4, true, false, 0), &end]);
        let s = prove(&insts(&doubled), 12).unwrap();
        assert_eq!(dispatch_copy(&s, &v, RSRC2, [1, 1, 1], [64, 1, 1], true, &mem).unwrap_err(), why::STORES_DIFFER);
    }
}

#[cfg(test)]
#[path = "issue/allwhy/what_if/fixcompa_witnesses.rs"]
pub(crate) mod fixcompa_witnesses;


#[cfg(test)]
#[path = "copyproof/fixcompa2_witnesses.rs"]
pub(crate) mod fixcompa2_witnesses;
