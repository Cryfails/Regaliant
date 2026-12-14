//! The wave-wide OR reduction of a wave64 pixel shader, run per 32-lane subgroup.
//!
//! The game's pixel shaders gather a value over the wave (HLSL `WaveActiveBitOr`, the light and cluster masks they loop over
//! with `s_ff1`) the way the compiler emits it: the lanes of the wave are all enabled (`s_orn2_saveexec_b64 vcc, exec`
//! writes EXEC | ~EXEC, every lane), `v_cndmask_b32 v, 0, x, mask` gives each lane its value or 0, four row_shr DPP
//! `v_or_b32` (1, 2, 4, 8) make each row of 16 lanes a prefix OR, `v_permlanex16_b32` with both selects -1 reads lane 15
//! of the other row, `v_or_b32` joins the rows, and `v_readlane_b32` of lanes 31 and 63 give the OR of each 32-lane half;
//! the shader ORs those two scalars.
//!
//! A Vulkan fragment stage has 32-lane subgroups, no workgroup memory and no way to require 64 (the device reports sizes
//! 32 to 32; Vulkan 1.3, 9.27.7: only task, mesh and compute shaders have defined workgroups), so the translation runs
//! every subgroup as a wave of its own: lanes 0 to 31 launched, lanes 32 to 63 not. RDNA2 ISA 2.1: "Either half of the
//! execution of a wave64 may be skipped if there is no work to do for that half (i.e. EXEC == 0 for that half)", and
//! table 6, EXEC at launch is the "workitem valid mask. Indicates which workitems are valid for this wavefront": a wave64
//! whose upper half holds no pixel is a launch the hardware makes. Which pixels share a wave is the hardware's choice, not
//! the program's. In that wave the OR over lanes 32 to 63 is the OR of zeros (their mask bits are 0, the mask being a
//! subset of the lanes launched), so `v_readlane_b32 s, v, 63` is 0 and `v_readlane_b32 s, v, 31` is the OR over the
//! subgroup: exactly `subgroupOr` of every invocation's final `v` (each lane's final value holds its own contribution and
//! only contributions of its half, and lane 31's holds all of them).
//!
//! This module proves, for each such lane read of a program, the facts that make that translation exact:
//!  - the five-step chain above reaches the read in one basic block, nothing else writing its registers between;
//!  - EXEC is every lane at each instruction of the chain (the all-lanes idiom with its source equal to EXEC);
//!  - the mask of the `v_cndmask_b32` is a subset of the EXEC the all-lanes idiom saved, and that EXEC is a subset of the
//!    launched lanes (so no lane of the unlaunched half, and no lane that does not run the chain, has a mask bit: the
//!    lanes that skip the chain contribute 0 on the hardware too).
//! The mask facts come from a forward analysis over the control flow graph (labels for EXEC values, "subset of" sets for
//! the mask registers). Anything it cannot follow keeps the lane read's warning.

use super::{block_starts, writes_sgpr as writes_sgpr_wide};
use crate::{Enc, Ext, Inst, OP_EXEC_LO, OP_VCC_LO, OP_VGPR0};
use crate::HashMap;
use crate::seal::{Evaluation, EvaluationPolicy, Off, On};
use std::collections::{BTreeSet, VecDeque};

/// What a lane read of the reduction gives in a subgroup run as a wave of its own.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OrRead {
    /// Lane 31: the OR over the subgroup (`subgroupOr` of each invocation's register).
    Low,
    /// Lane 63: the OR over the unlaunched half, 0.
    High,
}

type Lab = u32;
/// The lanes launched, completed to whole quads (the upper half holds none).
const LAUNCH: Lab = 0;
/// Every lane (`EXEC | ~EXEC`).
const ALL: Lab = u32::MAX;

/// A mask register's value: which labels it is known to lie inside (`le`), the label whose value it equals (`eq`), or that
/// it is 0 (inside everything).
#[derive(Clone, PartialEq, Eq, Debug, Default)]
struct Val {
    le: Vec<Lab>,
    eq: Option<Lab>,
    zero: bool,
}

fn union(a: &[Lab], b: &[Lab]) -> Vec<Lab> {
    let mut v: Vec<Lab> = a.iter().chain(b).copied().collect();
    v.sort_unstable();
    v.dedup();
    v
}

fn inter(a: &[Lab], b: &[Lab]) -> Vec<Lab> {
    a.iter().filter(|x| b.contains(x)).copied().collect()
}

impl Val {
    fn zero() -> Val {
        Val { le: Vec::new(), eq: None, zero: true }
    }
    fn all() -> Val {
        Val { le: Vec::new(), eq: Some(ALL), zero: false }
    }
    /// Inside `l` (0 is inside everything).
    fn inside(&self, l: Lab) -> bool {
        self.zero || self.le.contains(&l)
    }
    fn and(&self, o: &Val) -> Val {
        if self.zero || o.zero {
            return Val::zero();
        }
        Val { le: union(&self.le, &o.le), eq: None, zero: false }
    }
    /// The OR (also the XOR) of two masks lies inside what both lie inside.
    fn or(&self, o: &Val) -> Val {
        if self.zero {
            return o.clone();
        }
        if o.zero {
            return self.clone();
        }
        Val { le: inter(&self.le, &o.le), eq: None, zero: false }
    }
    fn join(&self, o: &Val) -> Val {
        Val { le: inter(&self.le, &o.le), eq: if self.eq == o.eq { self.eq } else { None }, zero: self.zero && o.zero }
    }
}

#[derive(Clone, PartialEq, Eq, Debug)]
struct St {
    /// SGPRs 0-127 (a pair held at its even register; EXEC at 126).
    r: Vec<Val>,
    /// EXEC before the all-lanes idiom (its label and what it lies inside), while EXEC is every lane.
    prev: Option<(Lab, Vec<Lab>)>,
}

/// Label of the value an instruction made (kind 0: a new mask value, 2: a join, 3: unknown).
fn label(pc: u32, kind: u32) -> Lab {
    1 + pc + kind
}

fn label_pc(l: Lab) -> u32 {
    (l - 1) & !3
}

impl St {
    fn exec(&self) -> &Val {
        &self.r[OP_EXEC_LO as usize]
    }

    /// Everything that says something about label `g` is dropped: `g` now names a new value.
    fn scrub(&mut self, g: Lab) {
        for v in &mut self.r {
            v.le.retain(|&x| x != g);
            if v.eq == Some(g) {
                v.eq = None;
            }
        }
        if let Some((l, le)) = &mut self.prev {
            le.retain(|&x| x != g);
            if *l == g {
                self.prev = None;
            }
        }
    }

    fn set_exec(&mut self, v: Val, pc: u32, kind: u32) {
        let lab = match v.eq {
            Some(h) => h,
            None => {
                let g = label(pc, kind);
                self.scrub(g);
                g
            }
        };
        let mut le = v.le;
        if lab != ALL && !le.contains(&lab) {
            le.push(lab);
            le.sort_unstable();
        }
        self.r[OP_EXEC_LO as usize] = Val { le, eq: Some(lab), zero: v.zero };
        self.prev = None;
    }

    fn read(&self, code: u16) -> Val {
        match code {
            0..=105 | 106 | 126 if code % 2 == 0 => self.r[code as usize].clone(),
            128 => Val::zero(),
            193 => Val::all(),
            _ => Val::default(),
        }
    }

    /// Joins `o` into `self` at the block starting at `pc`; whether it changed.
    fn join_from(&mut self, o: &St, pc: u32) -> bool {
        let before = self.clone();
        for i in 0..self.r.len() {
            if i == OP_EXEC_LO as usize {
                continue;
            }
            self.r[i] = self.r[i].join(&o.r[i]);
        }
        let (a, b) = (self.r[OP_EXEC_LO as usize].clone(), o.r[OP_EXEC_LO as usize].clone());
        let mut j = a.join(&b);
        if a.eq != b.eq || a.eq.is_none() {
            let g = label(pc, 2);
            j.eq = Some(g);
            if g != ALL && !j.le.contains(&g) {
                j.le.push(g);
                j.le.sort_unstable();
            }
        }
        self.r[OP_EXEC_LO as usize] = j;
        self.prev = match (&self.prev, &o.prev) {
            (Some(x), Some(y)) if x.0 == y.0 => Some((x.0, inter(&x.1, &y.1))),
            _ => None,
        };
        *self != before
    }
}

/// Whether `ins` may write SGPR `s`. A scalar load writes exactly the registers its width names
/// (RDNA2 ISA 9.1, SMEM: `s_load_dword` one, `x2` two, `x4` four, `x8` eight, `x16` sixteen), not a fixed span.
fn writes_sgpr(ins: &Inst, s: u16) -> bool {
    if ins.enc == Enc::Smem {
        let name = ins.base_name().unwrap_or("");
        if let Some(rest) = name.strip_prefix("s_load_dword").or_else(|| name.strip_prefix("s_buffer_load_dword")) {
            let n: u16 = match rest {
                "" => 1,
                "x2" => 2,
                "x4" => 4,
                "x8" => 8,
                "x16" => 16,
                _ => return writes_sgpr_wide(ins, s),
            };
            return ins.sdst() <= s && s < ins.sdst() + n;
        }
        if name.starts_with("s_store") || name.starts_with("s_buffer_store") || name.starts_with("s_dcache") {
            return false;
        }
    }
    writes_sgpr_wide(ins, s)
}

/// One instruction's effect on the masks. False where the analysis cannot follow the program.
fn step(st: &mut St, ins: &Inst) -> bool {
    let name = ins.base_name().unwrap_or("");
    if name.starts_with("s_movrel") || name.starts_with("s_subvector_loop") || matches!(name, "s_setpc_b64" | "s_swappc_b64" | "s_rfe_b64" | "s_call_b64" | "s_cbranch_join" | "s_cbranch_g_fork" | "s_cbranch_i_fork") {
        return false;
    }
    let pre = st.clone();
    let wrote_exec = writes_sgpr(ins, OP_EXEC_LO) || writes_sgpr(ins, OP_EXEC_LO + 1);
    for s in 0..128u16 {
        if writes_sgpr(ins, s) {
            st.r[(s & !1) as usize] = Val::default();
            st.r[s as usize] = Val::default();
        }
    }
    let wide = name.ends_with("_b64");
    let d = ins.sdst();
    let pair_dst = wide && d % 2 == 0 && d < 128;
    let mut done = false;
    match ins.enc {
        Enc::Sop1 if wide => {
            let s0 = pre.read(ins.ssrc0());
            if let Some(stem) = name.strip_suffix("_saveexec_b64").map(|s| s.trim_start_matches("s_")) {
                let old = pre.exec().clone();
                if pair_dst {
                    st.r[d as usize] = old.clone();
                }
                let same = ins.ssrc0() == OP_EXEC_LO || (s0.eq.is_some() && s0.eq == old.eq);
                let cur = old.eq;
                let new = match stem {
                    // EXEC = S0 | ~EXEC, every lane where S0 holds the lanes EXEC does (RDNA2 ISA 6.1, SOP1).
                    "orn2" if same || s0.eq == Some(ALL) => Some(Val::all()),
                    "or" if s0.eq == Some(ALL) => Some(Val::all()),
                    "or" if same => Some(old.clone()),
                    "and" => Some(s0.and(&old)),
                    "andn2" => Some(Val { le: s0.le.clone(), eq: None, zero: s0.zero }),
                    "or" | "xor" => Some(s0.or(&old)),
                    _ => None,
                };
                match new {
                    Some(v) if v.eq == Some(ALL) => {
                        st.set_exec(v, ins.pc, 0);
                        if let Some(c) = cur {
                            st.prev = Some((c, old.le.clone()));
                        }
                    }
                    Some(v) => st.set_exec(Val { eq: if v.eq == cur { cur } else { None }, ..v }, ins.pc, 0),
                    None => st.set_exec(Val::default(), ins.pc, 3),
                }
                done = true;
            } else if pair_dst {
                match name {
                    "s_mov_b64" => {
                        st.r[d as usize] = s0;
                        done = true;
                    }
                    "s_wqm_b64" => {
                        // The whole quads of the lanes of `s0`: inside the launched quads where `s0` is (quads are launched whole).
                        st.r[d as usize] = if s0.zero { Val::zero() } else if s0.inside(LAUNCH) { Val { le: vec![LAUNCH], eq: None, zero: false } } else { Val::default() };
                        done = true;
                    }
                    _ => {}
                }
            }
            if done && !wrote_exec {
                return true;
            }
        }
        Enc::Sop2 if wide => {
            let (a, b) = (pre.read(ins.ssrc0()), pre.read(ins.ssrc1()));
            let stem = name.strip_suffix("_b64").map(|s| s.trim_start_matches("s_"));
            let v = match stem {
                Some("and") => Some(a.and(&b)),
                Some("andn2") => Some(Val { le: a.le.clone(), eq: None, zero: a.zero }),
                Some("or") | Some("xor") => Some(a.or(&b)),
                Some("cselect") => Some(a.join(&b)).map(|j| Val { eq: None, ..j }),
                _ => None,
            };
            if let Some(v) = v {
                if pair_dst {
                    st.r[d as usize] = v;
                    done = true;
                }
            }
        }
        Enc::Vopc | Enc::Vop3 if name.starts_with("v_cmp") => {
            let e = pre.exec().clone();
            let v = Val { le: e.le.clone(), eq: None, zero: e.zero };
            if name.starts_with("v_cmpx") {
                st.set_exec(v, ins.pc, 0);
            } else {
                let dst = if ins.enc == Enc::Vop3 { ins.vdst() } else { ins.sdwa_sdst().unwrap_or(OP_VCC_LO) };
                if dst % 2 == 0 && dst < 128 {
                    st.r[dst as usize] = v;
                } else {
                    st.r[(dst & !1) as usize] = Val::default();
                }
            }
            return true;
        }
        _ => {}
    }
    if wrote_exec && !done {
        st.set_exec(Val::default(), ins.pc, 3);
        return true;
    }
    // A move or an and of EXEC: the value written is a new EXEC (or the same one).
    if wrote_exec && done && pair_dst && d == OP_EXEC_LO {
        let v = st.r[OP_EXEC_LO as usize].clone();
        let src_reg = (ins.enc == Enc::Sop1 && name == "s_mov_b64" && ins.ssrc0() < 126 && ins.ssrc0() % 2 == 0).then(|| ins.ssrc0());
        st.set_exec(v, ins.pc, 0);
        // The source now equals EXEC.
        if let Some(sr) = src_reg {
            let lab = st.exec().eq;
            if let (Some(l), true) = (lab, st.r[sr as usize].eq.is_none()) {
                st.r[sr as usize].eq = Some(l);
                if l != ALL && !st.r[sr as usize].le.contains(&l) {
                    st.r[sr as usize].le.push(l);
                    st.r[sr as usize].le.sort_unstable();
                }
            }
        }
    }
    true
}

struct Facts {
    /// Pcs at whose start EXEC is every lane.
    exec_all: BTreeSet<u32>,
    /// At each `v_cndmask_b32`: the mask register's value and the EXEC the all-lanes idiom saved.
    cnd: HashMap<u32, (Val, Option<(Lab, Vec<Lab>)>)>,
}

fn analyze(code: &[Inst]) -> Option<Facts> {
    let starts = block_starts(code);
    let index: HashMap<u32, usize> = code.iter().enumerate().map(|(i, x)| (x.pc, i)).collect();
    let st_list: Vec<u32> = starts.iter().copied().collect();
    let mut blocks: HashMap<u32, (usize, usize)> = HashMap::default();
    for (n, &s) in st_list.iter().enumerate() {
        let a = *index.get(&s)?;
        let b = st_list.get(n + 1).and_then(|e| index.get(e).copied()).unwrap_or(code.len());
        if a < b {
            blocks.insert(s, (a, b));
        }
    }
    let mut entry = St { r: vec![Val::default(); 128], prev: None };
    entry.r[OP_EXEC_LO as usize] = Val { le: vec![LAUNCH], eq: Some(LAUNCH), zero: false };
    let mut at: HashMap<u32, St> = HashMap::default();
    at.insert(code[0].pc, entry);
    let mut work: VecDeque<u32> = VecDeque::from([code[0].pc]);
    let mut queued: BTreeSet<u32> = BTreeSet::from([code[0].pc]);
    let mut steps = 0usize;
    while let Some(b) = work.pop_front() {
        queued.remove(&b);
        steps += 1;
        if steps > 64 * blocks.len() + 64 {
            return None;
        }
        let &(a, e) = blocks.get(&b)?;
        let mut st = at[&b].clone();
        let mut edges: Vec<(u32, St, u32)> = Vec::new();
        let mut falls = true;
        let mut last_pc = b;
        for ins in &code[a..e] {
            last_pc = ins.pc;
            if ins.is_endpgm() {
                falls = false;
                break;
            }
            if let Some(t) = ins.branch_target() {
                if ins.name() == Some("s_branch") {
                    falls = false;
                }
                edges.push((t, st.clone(), ins.pc));
                continue;
            }
            if !step(&mut st, ins) {
                return None;
            }
        }
        if falls {
            if let Some(n) = code.get(e) {
                edges.push((n.pc, st, last_pc));
            }
        }
        for (t, mut s, from) in edges {
            if !blocks.contains_key(&t) {
                return None;
            }
            if t <= from {
                // A back edge: what the loop's instructions made is the next iteration's, not this one's.
                for lab in s.r.iter().flat_map(|v| v.le.iter().copied().chain(v.eq)).chain(s.prev.iter().flat_map(|(l, le)| std::iter::once(*l).chain(le.iter().copied()))).collect::<BTreeSet<Lab>>() {
                    if lab != ALL && lab != LAUNCH && (t..=from).contains(&label_pc(lab)) {
                        s.scrub(lab);
                    }
                }
            }
            let changed = match at.get_mut(&t) {
                Some(old) => old.join_from(&s, t),
                None => {
                    at.insert(t, s);
                    true
                }
            };
            if changed && queued.insert(t) {
                work.push_back(t);
            }
        }
    }
    let mut facts = Facts { exec_all: BTreeSet::new(), cnd: HashMap::default() };
    for (&b, &(a, e)) in &blocks {
        let Some(mut st) = at.get(&b).cloned() else { continue };
        for ins in &code[a..e] {
            if st.exec().eq == Some(ALL) {
                facts.exec_all.insert(ins.pc);
            }
            if ins.base_name() == Some("v_cndmask_b32") {
                let m = mask_operand(ins).map(|c| st.read(c)).unwrap_or_default();
                facts.cnd.insert(ins.pc, (m, st.prev.clone()));
            }
            if ins.is_endpgm() || ins.branch_target().is_some() {
                continue;
            }
            if !step(&mut st, ins) {
                return None;
            }
        }
    }
    Some(facts)
}

/// The mask SGPR pair a `v_cndmask_b32` selects by (VOP3 source 2; VOP2: VCC).
fn mask_operand(ins: &Inst) -> Option<u16> {
    match ins.enc {
        Enc::Vop3 => {
            let m = ins.src(2);
            (m < 128 && m % 2 == 0).then_some(m)
        }
        Enc::Vop2 => Some(OP_VCC_LO),
        _ => None,
    }
}

/// VGPRs an instruction may write.
enum Writes {
    None,
    Range(u16, u16),
    Unknown,
}

fn vgpr_writes(ins: &Inst) -> Writes {
    let Some(name) = ins.base_name() else { return Writes::Unknown };
    match ins.enc {
        Enc::Sop1 | Enc::Sop2 | Enc::Sopk | Enc::Sopc | Enc::Sopp | Enc::Smem | Enc::Exp => Writes::None,
        Enc::Vopc => Writes::None,
        Enc::Vop3 if name.starts_with("v_cmp") || matches!(name, "v_readlane_b32" | "v_readfirstlane_b32") => Writes::None,
        Enc::Vop1 if name == "v_readfirstlane_b32" => Writes::None,
        // RDNA2 ISA 12.8. M0 indexes the source only. The destination is explicit.
        Enc::Vop1 if name == "v_movrels_b32" && ins.ext == Ext::None => Writes::Range(ins.vdst(), 1),
        Enc::Vop1 | Enc::Vop2 | Enc::Vop3 | Enc::Vop3p | Enc::Vintrp => {
            if name.starts_with("v_swap") || name.starts_with("v_movrel") {
                return Writes::Unknown;
            }
            let n = if name.contains("f64") || name.contains("u64") || name.contains("i64") { 2 } else { 1 };
            Writes::Range(ins.vdst(), n)
        }
        Enc::Mubuf | Enc::Mtbuf | Enc::Mimg | Enc::Flat | Enc::Global | Enc::Scratch => {
            if name.contains("_store") {
                Writes::None
            } else {
                Writes::Range(ins.vdst(), 6)
            }
        }
        Enc::Ds => {
            if (name.contains("write") || name.contains("store")) && !name.contains("rtn") {
                Writes::None
            } else {
                Writes::Range(ins.vdst(), 4)
            }
        }
    }
}

/// The index in `code[lo..hi]` of the last instruction that may write VGPR `v`, scanning back from `hi` and not past the
/// block that starts at `lo`. None: no writer in the block, or an instruction that may write anything.
fn last_write(code: &[Inst], lo: usize, hi: usize, v: u16) -> Option<usize> {
    for j in (lo..hi).rev() {
        match vgpr_writes(&code[j]) {
            Writes::None => {}
            Writes::Range(d, n) => {
                if (d..d.saturating_add(n)).contains(&v) {
                    return Some(j);
                }
            }
            Writes::Unknown => return None,
        }
    }
    None
}

fn is_vgpr(code: u16) -> Option<u16> {
    (code >= OP_VGPR0 && code < OP_VGPR0 + 256).then(|| code - OP_VGPR0)
}

/// The lane reads of `code` (a wave64 pixel shader) that are the high or low half of a proven wave OR reduction, by pc.
pub fn or_reads(code: &[Inst]) -> HashMap<u32, OrRead> {
    or_reads_checked::<false, Off>(code, 0, &mut Evaluation::off(), |_| {})
}

pub(super) fn sealed_or_reads(
    code: &[Inst], pc: u32, evaluation: &mut Evaluation<'_, On>,
) -> HashMap<u32, OrRead> {
    or_reads_checked::<false, On>(code, pc, evaluation, |_| {})
}

/// Replay owns the prepared body so the normal lane-read emitter can
/// evaluate only the reductions it actually needs. All native predicates
/// receive the same block bounds and EXEC facts as the eager native walk.
pub(super) struct PreparedReads {
    code: Box<[Inst]>,
    facts: Facts,
    starts: BTreeSet<u32>,
    indices: HashMap<u32, usize>,
}

impl PreparedReads {
    pub(super) fn new(code: &[Inst]) -> Option<Self> {
        let indices: HashMap<u32, usize> = code.iter().enumerate()
            .filter(|(_, ins)| matches!(ins.const_lane_op(), Some((false, _, 31 | 63))))
            .map(|(index, ins)| (ins.pc, index))
            .collect();
        if indices.is_empty() {
            return None;
        }
        Some(Self { code: code.into(), facts: analyze(code)?, starts: block_starts(code), indices })
    }

    pub(super) fn has(&self, pc: u32) -> bool {
        self.indices.contains_key(&pc)
    }

    pub(super) fn read<P: EvaluationPolicy>(
        &self, pc: u32, evaluation: &mut Evaluation<'_, P>,
    ) -> Option<OrRead> {
        let &site = self.indices.get(&pc)?;
        let (_, reg, lane) = self.code[site].const_lane_op().expect("prepared lane-read instruction");
        let lo = (0..=site).rev().find(|&j| self.starts.contains(&self.code[j].pc)).unwrap_or(0);
        let result = select_read::<false, P>(&self.code, &self.facts, lo, site, reg, lane, evaluation, |_, _, _| {});
        read_route(result.ok(), evaluation)
    }
}

fn or_reads_checked<const SURVEY: bool, P: EvaluationPolicy>(
    code: &[Inst],
    selected_pc: u32,
    evaluation: &mut Evaluation<'_, P>,
    mut visit: impl FnMut(Visit),
) -> HashMap<u32, OrRead> {
    let mut out = HashMap::default();
    let sites: Vec<usize> = code.iter().enumerate().filter(|(_, i)| matches!(i.const_lane_op(), Some((false, _, 31 | 63)))).map(|(k, _)| k).collect();
    if sites.is_empty() {
        return out;
    }
    let Some(facts) = analyze(code) else {
        if !SURVEY && !P::SEALED_EVALUATION && std::env::var("DS_WAVEOR_WHY").is_ok() {
            eprintln!("waveor: the mask analysis could not follow the program");
        }
        if SURVEY {
            visit(Visit { site: CHAIN, operand: None, verdict: Verdict::Residual("wave_or_mask_analysis_unavailable") });
        }
        return out;
    };
    let starts = block_starts(code);
    for k in sites {
        let ins = &code[k];
        let Some((_, v, lane)) = ins.const_lane_op() else { continue };
        let lo = (0..=k).rev().find(|&j| starts.contains(&code[j].pc)).unwrap_or(0);
        let mut report = |site, pc, verdict| {
            let operand = u64::from(ins.pc) << 32 | u64::from(pc);
            visit(Visit { site, operand: Some(operand), verdict });
        };
        let chain = if P::SEALED_EVALUATION && ins.pc == selected_pc {
            select_read::<SURVEY, P>(code, &facts, lo, k, v, lane, evaluation, &mut report)
        } else {
            select_read::<SURVEY, Off>(code, &facts, lo, k, v, lane, &mut Evaluation::off(), &mut report)
        };
        match chain {
            Ok(r) => {
                out.insert(ins.pc, r);
            }
            Err(why) => {
                if !SURVEY && !P::SEALED_EVALUATION && std::env::var("DS_WAVEOR_WHY").is_ok() {
                    eprintln!("waveor: {:#x} lane {lane}: {why}", ins.pc);
                }
            }
        }
    }
    out
}

use super::what_if::{Masked, Projection, Site, Verdict, Visit, wave_checks};

const DATA: &str = "AMD RDNA2 ISA §§6.2, 12.10, 12.12: VALU operands, EXEC and the V_OR/V_CNDMASK/V_PERMLANE operations";
const DPP: &str = "AMD RDNA2 ISA §13.3.9 DPP16: SRC0, DPP_CTRL, ROW_MASK and BANK_MASK";
const PROOF: &str = "AMD RDNA2 ISA Table 4 and §6.2: EXEC mask; waveor tracks definitions within basic blocks";
const fn check(id: &'static str, refusal: &'static str, source: &'static str, stand_in: &'static str) -> Site {
    Site { id, refusal, source, stand_in }
}

const CHAIN: &Site = &check("site.39c132a1ef5b.1", "wave_or_chain_unproved", PROOF, "P");
const JOIN_WRITER: &Site = &check("site.18003d14704d.1", "no join writer", PROOF, "P");
const JOIN_OP: &Site = &check("site.8d67294ac534.1", "join is not v_or", DATA, "V");
const JOIN_SOURCES: &Site = &check("site.582865410e59.1", "join source is not a VGPR", DATA, "V");
const JOIN_IN_PLACE: &Site = &check("site.ceaea7210aeb.1", "join operands", DATA, "V");
const PERM_WRITER: &Site = &check("site.c9759c66094b.1", "no permlane writer", PROOF, "P");
const PERM_SHAPE: &Site = &check("site.b16c3c29a0bc.1", "not permlanex16 -1,-1", DATA, "V");
const PERM_VALUE_LIVE: &Site = &check("site.6fde1446353b.1", "v rewritten after permlane", PROOF, "P");
const DPP_WRITER: &Site = &check("site.36999bdcd440.1", "no dpp writer", PROOF, "P");
const DPP_EXTENSION: &Site = &check("site.80c9e8a6ff04.1", "not dpp", DPP, "V");
const DPP_SHAPE: &Site = &check("site.2224e2a8ee0d.1", "dpp shape", DPP, "V");
const DPP_CONTROL: &Site = &check("site.c50b1996ef97.1", "dpp ctrl", DPP, "V");
const DPP_MASKS: &Site = &check("site.ec565257540f.1", "dpp masks", DPP, "V");
const CND_WRITER: &Site = &check("site.be05482ad7e0.1", "no cndmask writer", PROOF, "P");
const CND_BASE: &Site = &check("site.79366f660142.1", "base is not cndmask 0,x", DATA, "V");
const CND_MODIFIERS: &Site = &check("site.00c0a5e9387e.1", "cndmask modifiers", DATA, "V");
const CND_EXTENSION: &Site = &check("site.ff6cdaea5061.1", "cndmask ext", DPP, "V");
const CND_MASK_OPERAND: &Site = &check("site.c7818934a5fb.1", "cndmask mask operand", DATA, "V");
const CND_EXEC: &Site = &check("site.94c254342e61.1", "exec not all lanes", PROOF, "P");
const CND_FACT: &Site = &check("site.74b991acfeb4.1", "no fact", PROOF, "P");
const CND_SAVED: &Site = &check("site.0d47f9a6739e.1", "no saved exec", PROOF, "P");
#[cfg(test)]
const CND_CONTAINED: &Site = &check("site.5fd18ca8ab23.1", "wave_or_exec_containment_unproved", PROOF, "P");

#[inline]
fn join_opcode<P: EvaluationPolicy>(
    inst: &Inst, v: u16, evaluation: &mut Evaluation<'_, P>,
) -> bool {
    if inst.base_name() == Some("v_or_b32") && inst.enc == Enc::Vop2
        && inst.ext == Ext::None && inst.vdst() == v
    {
        crate::decide!(P, evaluation, "wave.join.op.accept", true)
    } else {
        crate::decide!(P, evaluation, "wave.join.op.reject", false)
    }
}

#[inline]
fn join_sources<P: EvaluationPolicy>(
    inst: &Inst, evaluation: &mut Evaluation<'_, P>,
) -> Result<(u16, u16), &'static str> {
    let Some(s0) = is_vgpr(inst.src(0)) else {
        return crate::decide!(P, evaluation, "wave.join.sources.reject", Err("join src0"));
    };
    // VOP2 VSRC1 is an eight-bit VGPR number. The decoder supplies the
    // VGPR encoding; keep the existing defensive error for an invalid Inst.
    let s1 = is_vgpr(inst.src(1)).ok_or("join src1")?;
    crate::decide!(P, evaluation, "wave.join.sources.accept", Ok((s0, s1)))
}

// RDNA2 ISA §§6.2, 12.7, 12.19 and 13.3.1, 13.3.4, 13.3.7, 13.3.9–10.
// A VOP2 OR writer's SRC0 is an ordinary operand, inline constant, literal,
// SDWA, DPP16, DPP8, or DPP8FI. VOP3 OR has its own encoding. Other
// formats cannot name V_OR_B32. Within each class only enc and ext can
// affect join_opcode; extension words, register numbers, modifiers and
// literal values cannot. An OR writer of v necessarily names v as VDST.
const JOIN_FORMS: [[u32; 2]; 8] = [
    [0x3800_0300, 0],           // VOP2 v0, v0, v1
    [0xd51c_0000, 0x0002_0300], // VOP3 v0, v0, v1
    [0x3800_02fa, 0xff00_e400], // DPP16 identity
    [0x3800_02e9, 0xfac6_8800], // DPP8 identity
    [0x3800_02ea, 0xfac6_8800], // DPP8FI identity
    [0x3800_02f9, 0x0606_0600], // SDWA full dword on each operand
    [0x3800_0280, 0],           // Inline 0
    [0x3800_02ff, 0],           // Literal 0
];

fn missing_join_writer() -> Verdict {
    use std::sync::OnceLock;
    static DOMAIN: OnceLock<Projection> = OnceLock::new();
    Verdict::Projected(*DOMAIN.get_or_init(|| {
        let mut domain = Projection {
            fields: "hypothetical writer of lane VGPR: OR classes 0:VOP2 plain,1:VOP3,2:DPP16,3:DPP8,4:DPP8FI,5:SDWA,6:inline,7:literal; 8:other opcode",
            encodings: 9, applicable_bits: 0, pass_bits: 0,
        };
        for (class, words) in JOIN_FORMS.iter().chain(&[[0x3a00_0300, 0]]).enumerate() {
            let i = crate::decode(words, 0).expect("join writer representative");
            domain.observe(class as u8, Some(join_opcode::<Off>(&i, 0, &mut Evaluation::off())));
        }
        domain
    }))
}

#[inline]
fn join_writer<P: EvaluationPolicy>(
    code: &[Inst], lo: usize, hi: usize, v: u16, evaluation: &mut Evaluation<'_, P>,
) -> Option<usize> {
    match last_write(code, lo, hi, v) {
        Some(value) => crate::decide!(P, evaluation, "wave.join.writer.accept", Some(value)),
        None => crate::decide!(P, evaluation, "wave.join.writer.reject", None),
    }
}

#[inline]
fn perm_writer<P: EvaluationPolicy>(
    code: &[Inst], lo: usize, hi: usize, v: u16, evaluation: &mut Evaluation<'_, P>,
) -> Option<usize> {
    match last_write(code, lo, hi, v) {
        Some(value) => crate::decide!(P, evaluation, "wave.perm.writer.accept", Some(value)),
        None => crate::decide!(P, evaluation, "wave.perm.writer.reject", None),
    }
}

#[inline]
fn dpp_writer<P: EvaluationPolicy>(
    code: &[Inst], lo: usize, hi: usize, v: u16, evaluation: &mut Evaluation<'_, P>,
) -> Option<usize> {
    match last_write(code, lo, hi, v) {
        Some(value) => crate::decide!(P, evaluation, "wave.dpp.writer.accept", Some(value)),
        None => crate::decide!(P, evaluation, "wave.dpp.writer.reject", None),
    }
}

#[inline]
fn cnd_writer<P: EvaluationPolicy>(
    code: &[Inst], lo: usize, hi: usize, v: u16, evaluation: &mut Evaluation<'_, P>,
) -> Option<usize> {
    match last_write(code, lo, hi, v) {
        Some(value) => crate::decide!(P, evaluation, "wave.cnd.writer.accept", Some(value)),
        None => crate::decide!(P, evaluation, "wave.cnd.writer.reject", None),
    }
}

#[inline]
fn perm_shape<P: EvaluationPolicy>(
    ins: &Inst, v: u16, w: u16, evaluation: &mut Evaluation<'_, P>,
) -> bool {
    if ins.base_name() == Some("v_permlanex16_b32") && ins.enc == Enc::Vop3
        && ins.vdst() == w && is_vgpr(ins.src(0)) == Some(v) && ins.src(1) == 193 && ins.src(2) == 193 {
        crate::decide!(P, evaluation, "wave.perm.shape.accept", true)
    } else {
        crate::decide!(P, evaluation, "wave.perm.shape.reject", false)
    }
}

#[inline]
fn perm_value_live<P: EvaluationPolicy>(
    writer: usize, permute: usize, evaluation: &mut Evaluation<'_, P>,
) -> bool {
    if writer < permute {
        crate::decide!(P, evaluation, "wave.perm.value_live.accept", true)
    } else {
        crate::decide!(P, evaluation, "wave.perm.value_live.reject", false)
    }
}

#[inline]
fn dpp_extension<P: EvaluationPolicy>(
    ins: &Inst, evaluation: &mut Evaluation<'_, P>,
) -> Option<u32> {
    match ins.ext {
        Ext::Dpp16(word) => crate::decide!(P, evaluation, "wave.dpp.extension.accept", Some(word)),
        _ => crate::decide!(P, evaluation, "wave.dpp.extension.reject", None),
    }
}

#[inline]
fn dpp_shape<P: EvaluationPolicy>(
    ins: &Inst, dword: u32, v: u16, evaluation: &mut Evaluation<'_, P>,
) -> bool {
    if ins.base_name() == Some("v_or_b32") && ins.enc == Enc::Vop2
        && ins.vdst() == v && crate::bits(dword, 0, 8) as u16 == v && is_vgpr(ins.src(1)) == Some(v) {
        crate::decide!(P, evaluation, "wave.dpp.shape.accept", true)
    } else {
        crate::decide!(P, evaluation, "wave.dpp.shape.reject", false)
    }
}

#[inline]
fn dpp_control<P: EvaluationPolicy>(
    dword: u32, evaluation: &mut Evaluation<'_, P>,
) -> Option<usize> {
    let step = match crate::bits(dword, 8, 9) {
        0x111 => 0,
        0x112 => 1,
        0x114 => 2,
        0x118 => 3,
        _ => return crate::decide!(P, evaluation, "wave.dpp.control.reject", None),
    };
    crate::decide!(P, evaluation, "wave.dpp.control.accept", Some(step))
}

#[inline]
fn dpp_masks<P: EvaluationPolicy>(
    dword: u32, seen_shift: bool, evaluation: &mut Evaluation<'_, P>,
) -> bool {
    if !seen_shift && crate::bits(dword, 28, 4) == 0xF
        && crate::bits(dword, 24, 4) == 0xF && crate::bits(dword, 20, 4) == 0 {
        crate::decide!(P, evaluation, "wave.dpp.masks.accept", true)
    } else {
        crate::decide!(P, evaluation, "wave.dpp.masks.reject", false)
    }
}

#[inline]
fn cnd_base<P: EvaluationPolicy>(
    ins: &Inst, v: u16, evaluation: &mut Evaluation<'_, P>,
) -> bool {
    if ins.base_name() == Some("v_cndmask_b32") && ins.vdst() == v
        && ins.src(0) == 128 && is_vgpr(ins.src(1)).is_some() {
        crate::decide!(P, evaluation, "wave.cnd.base.accept", true)
    } else {
        crate::decide!(P, evaluation, "wave.cnd.base.reject", false)
    }
}

#[inline]
fn cnd_modifiers<P: EvaluationPolicy>(
    ins: &Inst, evaluation: &mut Evaluation<'_, P>,
) -> bool {
    if ins.vop3_abs() == 0 && ins.vop3_neg() == 0 && ins.vop3_omod() == 0 && !ins.vop3_clamp() {
        crate::decide!(P, evaluation, "wave.cnd.modifiers.accept", true)
    } else {
        crate::decide!(P, evaluation, "wave.cnd.modifiers.reject", false)
    }
}

#[inline]
fn cnd_extension<P: EvaluationPolicy>(
    ins: &Inst, evaluation: &mut Evaluation<'_, P>,
) -> bool {
    if ins.ext == Ext::None {
        crate::decide!(P, evaluation, "wave.cnd.extension.accept", true)
    } else {
        false
    }
}

#[inline]
fn cnd_mask_operand<P: EvaluationPolicy>(
    ins: &Inst, evaluation: &mut Evaluation<'_, P>,
) -> Option<u16> {
    match mask_operand(ins) {
        Some(value) => crate::decide!(P, evaluation, "wave.cnd.mask_operand.accept", Some(value)),
        None => crate::decide!(P, evaluation, "wave.cnd.mask_operand.reject", None),
    }
}

#[inline]
fn cnd_exec<P: EvaluationPolicy>(
    code: &[Inst], used: &[usize], facts: &Facts, evaluation: &mut Evaluation<'_, P>,
) -> bool {
    if used.iter().all(|&index| facts.exec_all.contains(&code[index].pc)) {
        crate::decide!(P, evaluation, "wave.cnd.exec.accept", true)
    } else {
        crate::decide!(P, evaluation, "wave.cnd.exec.reject", false)
    }
}

#[inline]
fn cnd_fact<'facts, P: EvaluationPolicy>(
    facts: &'facts Facts, pc: u32, evaluation: &mut Evaluation<'_, P>,
) -> Option<&'facts (Val, Option<(Lab, Vec<Lab>)>)> {
    match facts.cnd.get(&pc) {
        Some(value) => crate::decide!(P, evaluation, "wave.cnd.fact.accept", Some(value)),
        None => None,
    }
}

#[inline]
fn cnd_saved<'facts, P: EvaluationPolicy>(
    prev: &'facts Option<(Lab, Vec<Lab>)>, evaluation: &mut Evaluation<'_, P>,
) -> Option<&'facts (Lab, Vec<Lab>)> {
    match prev.as_ref() {
        Some(value) => crate::decide!(P, evaluation, "wave.cnd.saved.accept", Some(value)),
        None => crate::decide!(P, evaluation, "wave.cnd.saved.reject", None),
    }
}

#[inline]
fn cnd_containment<P: EvaluationPolicy>(
    mask: &Val, saved: Lab, saved_subsets: &[Lab], evaluation: &mut Evaluation<'_, P>,
) -> bool {
    if mask.inside(saved) && (saved == LAUNCH || saved_subsets.contains(&LAUNCH)) {
        crate::decide!(P, evaluation, "wave.cnd.containment.accept", true)
    } else {
        crate::decide!(P, evaluation, "wave.cnd.containment.reject", false)
    }
}

fn chain_checked<const SURVEY: bool, P: EvaluationPolicy>(
    code: &[Inst], facts: &Facts, lo: usize, site: usize, v: u16,
    evaluation: &mut Evaluation<'_, P>,
    mut visit: impl FnMut(&'static Site, u32, Verdict),
) -> Result<OrRead, &'static str> {
    macro_rules! projected {
        ($check:ident, $pc:expr, $domain:expr) => {
            if SURVEY { visit($check, $pc, $domain); }
        };
    }
    macro_rules! proof {
        ($check:ident, $pass:expr) => {{
            if !($pass) {
                return Err($check.refusal);
            }
        }};
    }
    macro_rules! present {
        ($check:ident, $operand:expr) => {{
            $operand.ok_or($check.refusal)?
        }};
    }

    let mut used: Vec<usize> = Vec::new();
    // The join: v_or_b32 v, v, w.
    let ja = join_writer::<P>(code, lo, site, v, evaluation);
    if SURVEY && ja.is_none() {
        projected!(JOIN_OP, code[site].pc, missing_join_writer());
    }
    let ja = present!(JOIN_WRITER, ja);
    let a = &code[ja];
    if !join_opcode::<P>(a, v, evaluation) {
        return Err(JOIN_OP.refusal);
    }
    if SURVEY {
        let mut domain = Projection {
            fields: "VOP2.SRC0 classes index=0:0..255 excluding DPP/SDWA,1:256..511; VSRC1 is always a VGPR",
            encodings: 2, applicable_bits: 0, pass_bits: 0,
        };
        for (class, src0) in [0, OP_VGPR0].into_iter().enumerate() {
            let words = [0x3800_0200 | u32::from(src0), 0];
            let inst = crate::decode(&words, 0).expect("plain VOP2 join source representative");
            let result = join_sources::<Off>(&inst, &mut Evaluation::off());
            domain.observe(class as u8, Some(result.is_ok()));
        }
        projected!(JOIN_SOURCES, a.pc, Verdict::Projected(domain));
    }
    let (s0, s1) = join_sources::<P>(a, evaluation)?;
    if SURVEY {
        let mut domain = Projection { fields: "VOP2 join operand classes index=(SRC0==VDST)+2*(VSRC1==VDST)", encodings: 4, applicable_bits: 0, pass_bits: 0 };
        for index in 0..4 {
            let a = u16::from(index & 1 == 0);
            let b = u16::from(index & 2 == 0);
            let source = join_source::<Off>(0, a, b, &mut Evaluation::off());
            domain.observe(index, Some(source.is_some()));
        }
        projected!(JOIN_IN_PLACE, a.pc, Verdict::Projected(domain));
    }
    let Some(w) = join_source::<P>(v, s0, s1, evaluation) else {
        return Err(JOIN_IN_PLACE.refusal);
    };
    used.push(ja);
    // The other row: v_permlanex16_b32 w, v, -1, -1 (every lane reads lane 15 of the other row of its half).
    let jb = present!(PERM_WRITER, perm_writer::<P>(code, lo, ja, w, evaluation));
    let b = &code[jb];
    proof!(PERM_SHAPE, perm_shape::<P>(b, v, w, evaluation));
    used.push(jb);
    if let Some(jv) = last_write(code, lo, ja, v) {
        proof!(PERM_VALUE_LIVE, perm_value_live::<P>(jv, jb, evaluation));
    }
    // The four row_shr steps.
    let mut cursor = jb;
    let mut shifts = [false; 4];
    for _ in 0..4 {
        let j = present!(DPP_WRITER, dpp_writer::<P>(code, lo, cursor, v, evaluation));
        let d = &code[j];
        projected!(DPP_EXTENSION, d.pc, Verdict::Masked(Masked {
            fields: "SRC0 encoding for a DPP16 extension in VOP1/VOP2/VOPC; fixed other formats",
            variable: if matches!(d.enc, Enc::Vop1 | Enc::Vop2 | Enc::Vopc) { 0x1ff } else { 0 },
            mask: 0x1ff, expected: u32::from(crate::OP_DPP16),
        }));
        let Some(dw) = dpp_extension::<P>(d, evaluation) else {
            return Err(DPP_EXTENSION.refusal);
        };
        proof!(DPP_SHAPE, dpp_shape::<P>(d, dw, v, evaluation));
        // DPP16 control: row_shr 1, 2, 4, 8 are 0x111, 0x112, 0x114, 0x118; every row and bank enabled.
        let Some(k) = dpp_control::<P>(dw, evaluation) else {
            return Err(DPP_CONTROL.refusal);
        };
        proof!(DPP_MASKS, dpp_masks::<P>(dw, shifts[k], evaluation));
        shifts[k] = true;
        used.push(j);
        cursor = j;
    }
    // The lane's value: v_cndmask_b32 v, 0, x, mask.
    let jd = present!(CND_WRITER, cnd_writer::<P>(code, lo, cursor, v, evaluation));
    let c = &code[jd];
    proof!(CND_BASE, cnd_base::<P>(c, v, evaluation));
    if c.enc == Enc::Vop3 {
        projected!(CND_MODIFIERS, c.pc, Verdict::Masked(Masked {
            fields: "VOP3 modifiers packed as ABS|(NEG<<3)|(OMOD<<6)|(CLAMP<<8)", variable: 0x1ff, mask: 0x1ff, expected: 0,
        }));
        proof!(CND_MODIFIERS, cnd_modifiers::<P>(c, evaluation));
    }
    if c.enc == Enc::Vop2 {
        proof!(CND_EXTENSION, cnd_extension::<P>(c, evaluation));
        // SRC0 is already proved to be inline zero (128). RDNA2 ISA
        // Tables 75 and 90 select VOP2 extensions with different SRC0
        // encodings. No other bits can select an extension.
        projected!(CND_EXTENSION, c.pc, wave_checks::passes_for_all(
            "decoded VOP2 V_CNDMASK_B32 with SRC0=128; extensions require SRC0=233,234,249,250",
        ));
    }
    if c.enc == Enc::Vop3 {
        projected!(CND_MASK_OPERAND, c.pc, Verdict::Masked(Masked {
            fields: "VOP3.SRC2 (even scalar pair selector)", variable: 0x1ff, mask: 0x181, expected: 0,
        }));
    } else if c.enc == Enc::Vop2 {
        projected!(CND_MASK_OPERAND, c.pc, Verdict::Projected(Projection {
            fields: "VOP2 V_CNDMASK_B32 implicit VCC mask, one encoding", encodings: 1,
            applicable_bits: 1, pass_bits: u64::from(mask_operand(c).is_some()),
        }));
    }
    let m = present!(CND_MASK_OPERAND, cnd_mask_operand::<P>(c, evaluation));
    used.push(jd);
    // Every lane enabled at each step, the mask inside the EXEC saved, which lies inside the launched lanes.
    proof!(CND_EXEC, cnd_exec::<P>(code, &used, facts, evaluation));
    let (mv, prev) = present!(CND_FACT, cnd_fact::<P>(facts, c.pc, evaluation));
    // The same reached block walk inserts exec_all from EXEC and inserts
    // cnd from the opcode at the same PC. CND_BASE and CND_EXEC established
    // both facts; a missing block contributes neither record.
    projected!(CND_FACT, c.pc, wave_checks::passes_for_all(
        "analyzed CNDMASK PC in exec_all: reached block walk inserts cnd at that PC",
    ));
    let (lab, prev_le) = present!(CND_SAVED, cnd_saved::<P>(prev, evaluation));
    let contained = cnd_containment::<P>(mv, *lab, prev_le, evaluation);
    if !contained {
        if !SURVEY && !P::SEALED_EVALUATION && std::env::var("DS_WAVEOR_WHY").is_ok() {
            eprintln!("waveor:   cndmask {:#x} mask {m} {mv:?} saved {lab} {prev_le:?}", c.pc);
        }
        return Err(if mv.inside(*lab) { "saved exec not in launch" } else { "mask not inside saved exec" });
    }
    Ok(OrRead::Low)
}

#[inline]
fn join_source<P: EvaluationPolicy>(
    v: u16, a: u16, b: u16, evaluation: &mut Evaluation<'_, P>,
) -> Option<u16> {
    let other = if a == v && b != v {
        b
    } else if b == v && a != v {
        a
    } else {
        return crate::decide!(P, evaluation, "wave.join.in_place.reject", None);
    };
    crate::decide!(P, evaluation, "wave.join.in_place.accept", Some(other))
}

/// The lane-read emitter has exhausted its earlier routes and adopts the
/// recognizer's result. Until this point, candidates can still be discarded.
#[inline]
pub(super) fn read_route<P: EvaluationPolicy>(
    read: Option<OrRead>, evaluation: &mut Evaluation<'_, P>,
) -> Option<OrRead> {
    crate::consume_decision!(P, evaluation, "wave.reduction.consume", read)
}

#[inline]
fn select_read<const SURVEY: bool, P: EvaluationPolicy>(
    code: &[Inst], facts: &Facts, lo: usize, site: usize, v: u16, lane: u32,
    evaluation: &mut Evaluation<'_, P>,
    visit: impl FnMut(&'static Site, u32, Verdict),
) -> Result<OrRead, &'static str> {
    match chain_checked::<SURVEY, P>(code, facts, lo, site, v, evaluation, visit) {
        Ok(read) => crate::decide!(
            P, evaluation, "wave.chain.accept", Ok(if lane == 31 { read } else { OrRead::High }),
        ),
        Err(why) => crate::decide!(P, evaluation, "wave.chain.reject", Err(why)),
    }
}

/// Proof-only look at the existing wave-OR recognized pattern. A refusal
/// means the specialization cannot prove its required chain. It is distinct
/// from a shader rejection, and no unknown writer is introduced.
pub(super) fn observe_or_reads(code: &[Inst], visit: impl FnMut(Visit)) {
    or_reads_checked::<true, Off>(code, 0, &mut Evaluation::off(), visit);
}

pub(super) fn unprepared_or_reads(code: &[Inst], mut visit: impl FnMut(Visit)) {
    for ins in code.iter().filter(|i| matches!(i.const_lane_op(), Some((false, _, 31 | 63)))) {
        visit(Visit {
            site: CHAIN,
            operand: Some(u64::from(ins.pc)),
            verdict: Verdict::Residual("wave_or_lowering_region_unproved"),
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn observe_sealed(code: &[Inst], mut visit: impl FnMut(Visit)) {
        use crate::seal::{Input, Occurrence, Provenance, RowKey, Run, WitnessBatch};
        use crate::translate::what_if::NativePredicate;

        observe_or_reads(code, &mut visit);
        for ins in code.iter().filter(|i| matches!(i.const_lane_op(), Some((false, _, 31 | 63)))) {
            let mut batch = WitnessBatch::default();
            {
                let mut evaluation = Evaluation::<On>::begin(&mut batch, || Input {
                    row: RowKey {
                        family: "wiftrans", owner: "translate/waveor", check: "decoded-field-sweep",
                        part: "0", prerequisite: "decoded lane read",
                    },
                    scenario: "wave-reduction-field-sweep",
                    class: "decoded instruction stream",
                    occurrence: Occurrence { command: u64::from(ins.pc), version: 0, generation: 0 },
                    run: Run::Fixture,
                    provenance: Provenance::Exact { facts: "fixture instructions" },
                    device_offer: 32,
                    specialization: "fragment-wave64-exact32",
                });
                let reads = sealed_or_reads(code, ins.pc, &mut evaluation);
                let _ = read_route::<On>(reads.get(&ins.pc).copied(), &mut evaluation);
            }
            for (event, _, _) in batch.events() {
                let site = match event.predicate() {
                    "wave.chain" => CHAIN,
                    "wave.join.writer" => JOIN_WRITER,
                    "wave.join.op" => JOIN_OP,
                    "wave.join.sources" => JOIN_SOURCES,
                    "wave.join.in_place" => JOIN_IN_PLACE,
                    "wave.perm.writer" => PERM_WRITER,
                    "wave.perm.shape" => PERM_SHAPE,
                    "wave.perm.value_live" => PERM_VALUE_LIVE,
                    "wave.dpp.writer" => DPP_WRITER,
                    "wave.dpp.extension" => DPP_EXTENSION,
                    "wave.dpp.shape" => DPP_SHAPE,
                    "wave.dpp.control" => DPP_CONTROL,
                    "wave.dpp.masks" => DPP_MASKS,
                    "wave.cnd.writer" => CND_WRITER,
                    "wave.cnd.base" => CND_BASE,
                    "wave.cnd.modifiers" => CND_MODIFIERS,
                    "wave.cnd.extension" => CND_EXTENSION,
                    "wave.cnd.mask_operand" => CND_MASK_OPERAND,
                    "wave.cnd.exec" => CND_EXEC,
                    "wave.cnd.fact" => CND_FACT,
                    "wave.cnd.saved" => CND_SAVED,
                    "wave.cnd.containment" => CND_CONTAINED,
                    predicate => panic!("unexpected wave predicate {predicate}"),
                };
                let pass = event.outcome() == crate::seal::Outcome::Pass;
                let marker = NativePredicate::from_branch_id(site.id, pass);
                visit(Visit { site, operand: Some(u64::from(ins.pc)), verdict: Verdict::Native(marker) });
            }
        }
    }

    /// Diagnosis: `DS_WAVEOR_HEX=<file of `FORM_HEX` lines>` runs the proof over those programs.
    #[test]
    #[ignore]
    fn real_programs() {
        let Ok(path) = std::env::var("DS_WAVEOR_HEX") else { return };
        let text = std::fs::read_to_string(path).unwrap();
        let (mut sites, mut proven) = (0, 0);
        for line in text.lines().filter(|l| l.starts_with("A7 FORM_HEX")) {
            let mut it = line.split(' ').skip(2);
            let code = it.next();
            let words: Vec<u32> = it.map(|w| u32::from_str_radix(w, 16).unwrap()).collect();
            let insts = crate::decode_program(&words).unwrap();
            let n = insts.iter().filter(|i| matches!(i.const_lane_op(), Some((false, _, 31 | 63)))).count();
            let got = or_reads(&insts);
            eprintln!("{:?}: {} sites, {} proven", code, n, got.len());
            sites += n;
            proven += got.len();
        }
        eprintln!("total {sites} sites, {proven} proven");
    }

    /// A pixel shader of the game (the all-lanes OR of the compiler's wave reduction): the proof holds on it,
    /// and stops holding when the all-lanes instruction is gone.
    const PS: &[u32] = &[
        0xbfa00003, 0xbefc0302, 0xbe94047e, 0xbefe0a7e, 0xf4040580, 0xfa000000, 0xc82e1602, 0xc8140400,
        0xc8180500, 0xc8260c02, 0xc8220d02, 0xd5480007, 0x0209150b, 0xc8150401, 0xc8190501, 0xc8320e02,
        0xc83a1402, 0xbe82047e, 0x061a1305, 0x06141106, 0x7da40e82, 0xbf8cc07f, 0xf408030b, 0xfa000258,
        0xbf88003b, 0x342102f9, 0x8603060e, 0x8784147e, 0x7e0e270e, 0x2c1e1c98, 0x7e100280, 0x7e120280,
        0x7e0e4707, 0xbeea287e, 0xd5010011, 0x00122080, 0x382222fa, 0xff011111, 0x382222fa, 0xff011211,
        0x382222fa, 0xff011411, 0x382222fa, 0xff011811, 0xd7781010, 0x03058311, 0x38222111, 0xbefe046a,
        0xd7600004, 0x00013f11, 0xd7600005, 0x00017f11, 0x88120504, 0xbf071280, 0xbf84000d, 0xbeeb1312,
        0xbe90047e, 0x7da41e6b, 0xbf880006, 0x8f6a856b, 0xf40c010b, 0xd4000158, 0xbf8cc07f, 0xf0800328,
        0x00610805, 0xbefe0410, 0xbe921b6b, 0xbf82fff1, 0xbf8c3f70, 0xd5410008, 0x03ce10f4, 0xc83e1202,
        0xd5410009, 0x03ce12f4, 0xc8421302, 0x080e18f2, 0x1010110f, 0x10121310, 0x3e1a1107, 0xd51f0005,
        0x40021908, 0xd51f0006, 0x40021909, 0x3e141307, 0xbefe0402, 0xd5480007, 0x0221110e, 0x7d8a1cf9,
        0x01860081, 0x7e10230e, 0x7daa1cf9, 0x01860080, 0xbf880096, 0xbe90246a, 0xbf880081, 0x7d8a0ef9,
        0x06868883, 0x7d8a0ef9, 0x06868684, 0x7d8a0ef9, 0x06868485, 0x7d8a0e86, 0xbe92047e, 0x7daa0e82,
        0xbf880064, 0xbe982408, 0xbf88004f, 0xbe9a2406, 0xbf88003a, 0xbe9c2404, 0xbf880025, 0xbeea246a,
        0xbf880010, 0x7e0e4708, 0xf40c010b, 0xfa000238, 0xbf8cc07f, 0xf080032a, 0x0061090d, 0x0000070a,
        0xf0800328, 0x00610705, 0xbf8c3f70, 0x08120f09, 0x081c110a, 0xd541000a, 0x041e130c, 0xd541000c,
        0x04221d0c, 0x8afe7e6a, 0xbf880010, 0x7e0e4708, 0xf40c010b, 0xfa000218, 0xbf8cc07f, 0xf080032a,
        0x0061090d, 0x0000070a, 0xf0800328, 0x00610705, 0xbf8c3f70, 0x08120f09, 0x081c110a, 0xd541000a,
        0x041e130c, 0xd541000c, 0x04221d0c, 0xbefe046a, 0x8afe7e1c, 0xbf880010, 0x7e0e4708, 0xf40c010b,
        0xfa0001f8, 0xbf8cc07f, 0xf080032a, 0x0061090d, 0x0000070a, 0xf0800328, 0x00610705, 0xbf8c3f70,
        0x08120f09, 0x081c110a, 0xd541000a, 0x041e130c, 0xd541000c, 0x04221d0c, 0xbefe041c, 0x8afe7e1a,
        0xbf880010, 0x7e0e4708, 0xf40c010b, 0xfa0001d8, 0xbf8cc07f, 0xf080032a, 0x0061090d, 0x0000070a,
        0xf0800328, 0x00610705, 0xbf8c3f70, 0x08120f09, 0x081c110a, 0xd541000a, 0x041e130c, 0xd541000c,
        0x04221d0c, 0xbefe041a, 0x8afe7e18, 0xbf880010, 0x7e0e4708, 0xf40c010b, 0xfa0001b8, 0xbf8cc07f,
        0xf080032a, 0x0061090d, 0x0000070a, 0xf0800328, 0x00610705, 0xbf8c3f70, 0x08120f09, 0x081c110a,
        0xd541000a, 0x041e130c, 0xd541000c, 0x04221d0c, 0xbefe0418, 0x8afe7e12, 0xbf880010, 0x7e0e4708,
        0xf40c010b, 0xfa000198, 0xbf8cc07f, 0xf080032a, 0x0061090d, 0x0000070a, 0xf0800328, 0x00610705,
        0xbf8c3f70, 0x08120f09, 0x081c110a, 0xd541000a, 0x041e130c, 0xd541000c, 0x04221d0c, 0xbefe0412,
        0x8afe7e10, 0xbf880010, 0x7e0e4708, 0xf40c010b, 0xfa000178, 0xbf8cc07f, 0xf080032a, 0x0061090d,
        0x0000070a, 0xf0800328, 0x00610705, 0xbf8c3f70, 0x08120f09, 0x081c110a, 0xd541000a, 0x041e130c,
        0xd541000c, 0x04221d0c, 0xbefe0410, 0x8afe7e02, 0xbf880011, 0x7e124708, 0xf40c010b, 0xfa000158,
        0xbf8cc07f, 0xf080032a, 0x0061070d, 0x0000090a, 0xf080032a, 0x00610505, 0x00000906, 0xbf8c3f70,
        0x080e0b07, 0x08100d08, 0xd541000a, 0x04160f0c, 0xd541000c, 0x041a110c, 0xbefe0402, 0xd548000e,
        0x02091d0b, 0xd548000d, 0x0209190b, 0x7e1002f2, 0x7e1202f2, 0x7d841cf9, 0x06868283, 0x7d841c81,
        0x88ea026a, 0xbe98246a, 0xbf880045, 0xc8140600, 0xc8180700, 0xbe82047e, 0xc8150601, 0xc8190701,
        0x7da41a82, 0xbf88000a, 0xc81c0b00, 0xd5410008, 0x03ce18f4, 0xd5410009, 0x03ce14f4, 0xc81d0b01,
        0xd51f0006, 0x20020f08, 0xd51f0005, 0x20020f09, 0xbefe0402, 0xbeea03ff, 0x3f780000, 0xc8421502,
        0x4222146a, 0x3c800000, 0x7d841c83, 0x7e100280, 0x7e120280, 0x341f02f9, 0x86010610, 0x7e0e2310,
        0x87821402, 0x020a2305, 0xd5480010, 0x02211110, 0x7e0e4707, 0xbeea287e, 0xd5010011, 0x000a1e80,
        0x382222fa, 0xff011111, 0x382222fa, 0xff011211, 0x382222fa, 0xff011411, 0x382222fa, 0xff011811,
        0xd778100f, 0x03058311, 0x38221f11, 0xbefe046a, 0xd7600002, 0x00013f11, 0xd7600003, 0x00017f11,
        0x88100302, 0xbf071080, 0xbf84000d, 0xbeeb1310, 0xbe82047e, 0x7da4206b, 0xbf880006, 0x8f6a856b,
        0xf40c010b, 0xd4000158, 0xbf8cc07f, 0xf0800328, 0x00610805, 0xbefe0402, 0xbe901b6b, 0xbf82fff1,
        0xbefe0418, 0x360c1688, 0x7e0a02f2, 0x7daa0c80, 0xbf880026, 0xc8140a00, 0xf4041a8b, 0xfa000048,
        0xbf8cc07f, 0x1020066b, 0x101e046a, 0xf4080200, 0xfa000008, 0xbf8cc07f, 0xf4080405, 0xfa0000a0,
        0xf40c000b, 0xfa000138, 0xc8150a01, 0xbf8cc07f, 0xf09c0108, 0x0080060f, 0xf40c0204, 0xfa000060,
        0xc81e1002, 0xc80a1102, 0x08080907, 0x7c1700f9, 0x86060002, 0x10060af9, 0x06262602, 0xbf8c0070,
        0xd5410005, 0x003c1d06, 0xd5410006, 0x002c1506, 0x7e0a5505, 0x3e080b06, 0x100408f9, 0x06262602,
        0x080804f2, 0x02040902, 0x100a0702, 0xbefe0418, 0xf408000b, 0xfa000060, 0x7d841c83, 0xc8080300,
        0xbf8c3f70, 0x10061909, 0x7d841af9, 0x06868482, 0xc8000000, 0x0208190a, 0xc8090301, 0xc8010001,
        0xd5010001, 0x00121303, 0x10060908, 0x200404f9, 0x06862680, 0xbf8cc07f, 0xd5410001, 0x000e0201,
        0xd5010003, 0x00121103, 0x10040b02, 0xd5410003, 0x000a0600, 0x10080500, 0x5e000502, 0x10040704,
        0x10020304, 0x5e020302, 0xbefe0414, 0xf8001c0f, 0x00000001, 0xbf810000,
    ];

    #[test]
    fn proves_the_all_lanes_or_of_a_real_shader() {
        let insts = crate::decode_program(PS).unwrap();
        let sites = insts.iter().filter(|i| matches!(i.const_lane_op(), Some((false, _, 31 | 63)))).count();
        assert!(sites > 0);
        let got = or_reads(&insts);
        assert_eq!(got.len(), sites);
        assert!(got.values().any(|r| *r == OrRead::Low) && got.values().any(|r| *r == OrRead::High));
        let mut cut = insts.clone();
        cut.retain(|i| i.base_name() != Some("s_orn2_saveexec_b64"));
        assert!(or_reads(&cut).is_empty());
    }

    #[test]
    fn wave_or_replay_distinguishes_interior_dpp_ctrls_and_mask_mutations() {
        let insts = crate::decode_program(PS).unwrap();
        let decoded_words = |insts: &[Inst]| {
            let mut rows = Vec::new();
            observe_sealed(insts, |row| rows.push(row));
            rows
        };
        let baseline = decoded_words(&insts);
        let mut audit = wave_checks::witnesses::BranchAudit::default();
        let accepted = |rows: &[Visit]| rows.iter().filter(|row| row.site == CHAIN && row.verdict.exact_result() == Some(true)).count();
        assert_eq!(accepted(&baseline), or_reads(&insts).len());
        assert!(accepted(&baseline) > 0);
        let pc = insts.iter().find(|i| matches!(i.ext, Ext::Dpp16(w) if w == 0xff01_1111)).unwrap().pc;
        let inst = insts.iter().position(|i| i.pc == pc).unwrap();
        let Ext::Dpp16(word) = insts[inst].ext else { unreachable!() };
        let mut fixture = insts.clone();
        let failed_here = |rows: &[Visit], site| rows.iter().any(|row| {
            row.site == site && row.verdict.exact_result() == Some(false)
        });
        // 0x113 is between the admitted row_shr 2 and 4 forms and rejects the proof.
        for ctrl in 0..512 {
            fixture[inst].ext = Ext::Dpp16((word & !(511 << 8)) | (ctrl << 8));
            let rows = decoded_words(&fixture);
            assert_eq!(accepted(&rows), or_reads(&fixture).len(), "{ctrl:#x}");
            if ctrl == 0x111 {
                assert_eq!(baseline, rows);
            } else {
                assert!(accepted(&rows) < accepted(&baseline), "{ctrl:#x}");
                if matches!(ctrl, 0x112 | 0x114 | 0x118) {
                    assert!(rows.iter().any(|row| row.site == DPP_MASKS && row.verdict.exact_result() == Some(false)));
                } else {
                    assert!(failed_here(&rows, DPP_CONTROL), "{ctrl:#x}");
                }
            }
            for row in rows { audit.visit(row); }
        }
        for row_mask in 0..16 {
            for bank_mask in 0..16 {
                fixture[inst].ext = Ext::Dpp16((word & 0x00ff_ffff) | (row_mask << 28) | (bank_mask << 24));
                let rows = decoded_words(&fixture);
                assert_eq!(failed_here(&rows, DPP_MASKS), row_mask != 15 || bank_mask != 15);
                assert_eq!(accepted(&rows), or_reads(&fixture).len());
                for row in rows { audit.visit(row); }
            }
        }
        for bits in 0..16 {
            fixture[inst].ext = Ext::Dpp16((word & !(15 << 20)) | (bits << 20));
            let rows = decoded_words(&fixture);
            assert_eq!(failed_here(&rows, DPP_MASKS), bits != 0);
            for row in rows { audit.visit(row); }
        }
        audit.require_both(&[CHAIN, DPP_CONTROL, DPP_MASKS]);
    }

    // RDNA2 ISA §§6.9, 6.10, 12.12: the four DPP row shifts, a
    // cross-row permute, VOP2 OR, then lane 31. The saved launch EXEC
    // in s[106:107] supplies the VOP3 CNDMASK input mask.
    const REDUCTION: [u32; 17] = [
        0xbeea_287e, 0xd501_0011, 0x01aa_1880,
        0x3822_22fa, 0xff01_1111, 0x3822_22fa, 0xff01_1211,
        0x3822_22fa, 0xff01_1411, 0x3822_22fa, 0xff01_1811,
        0xd778_1010, 0x0305_8311, 0x3822_2111, 0xd760_0004, 0x0001_3f11,
        0xbf81_0000,
    ];

    #[test]
    fn reduction_join_operand_forms_reach_decisive_native_branches() {
        let baseline = crate::decode_native_program(&REDUCTION).unwrap();
        let before = or_reads(&baseline);
        assert_eq!(before.len(), 1);
        let mut audit = wave_checks::witnesses::BranchAudit::default();
        // Put the same operand forms into the real writer's v17/v16
        // positions. Use OR and XOR so the opcode predicate also has
        // opposing outcomes where the operand encoding can pass it.
        let classes = [
            [REDUCTION[13], 0],
            [0xd51c_0011, 0x0002_2111],
            [0x3822_20fa, JOIN_FORMS[2][1] | 17],
            [0x3822_20e9, JOIN_FORMS[3][1] | 17],
            [0x3822_20ea, JOIN_FORMS[4][1] | 17],
            [0x3822_20f9, JOIN_FORMS[5][1] | 17],
            [0x3822_2080, 0],
            [0x3822_20ff, 0],
        ];
        let branch = |rows: &[Visit], site: &Site| {
            let mut matching = rows.iter().filter_map(|row| match row.verdict {
                Verdict::Native(result) if row.site == site => {
                    assert_eq!(result.branch(), Some(site.id));
                    assert!(row.operand.is_some());
                    Some(result.passed())
                }
                _ => None,
            });
            let decision = matching.next();
            assert_eq!(matching.next(), None);
            decision
        };
        for (class, words) in classes.into_iter().enumerate() {
            for is_or in [true, false] {
                let mut words = words;
                if !is_or {
                    words[0] += if class == 1 { 1 << 16 } else { 1 << 25 };
                }
                let i = crate::decode(&words, 0).unwrap();
                assert_eq!(i.base_name(), Some(if is_or { "v_or_b32" } else { "v_xor_b32" }));
                assert_eq!(i.enc, if class == 1 { Enc::Vop3 } else { Enc::Vop2 });
                assert_eq!(i.ext, match class {
                    2 => Ext::Dpp16(words[1]),
                    3 | 4 => Ext::Dpp8(words[1], class == 4),
                    5 => Ext::Sdwa(words[1]),
                    _ => Ext::None,
                });
                assert_eq!(i.lit, (class == 7).then_some(0));
                let mut code = REDUCTION.to_vec();
                code.splice(13..14, words[..usize::from(i.len)].iter().copied());
                let code = crate::decode_native_program(&code).unwrap();
                let mut rows = Vec::new();
                observe_sealed(&code, |row| rows.push(row));
                let op_pass = is_or && matches!(class, 0 | 6 | 7);
                assert_eq!(branch(&rows, JOIN_OP), Some(op_pass), "form {class}");
                assert_eq!(branch(&rows, JOIN_SOURCES), op_pass.then_some(class == 0));
                assert_eq!(branch(&rows, JOIN_IN_PLACE), (is_or && class == 0).then_some(true));
                assert_eq!(!or_reads(&code).is_empty(), is_or && class == 0);
                for row in rows { audit.visit(row); }
            }
        }
        // Cross the source-class and in-place predicates as well. Only
        // the predicates actually reached on these inputs can witness.
        for src0 in 0..512 {
            let mut words = REDUCTION.to_vec();
            let join = (REDUCTION[13] & !511) | src0;
            let i = crate::decode(&[join, 0], 0).unwrap();
            words.splice(13..14, [join, 0][..usize::from(i.len)].iter().copied());
            let code = crate::decode_native_program(&words).unwrap();
            let mut rows = Vec::new();
            observe_sealed(&code, |row| rows.push(row));
            let opcode_pass = !matches!(src0, 233 | 234 | 249 | 250);
            assert_eq!(branch(&rows, JOIN_OP), Some(opcode_pass));
            assert_eq!(branch(&rows, JOIN_SOURCES), opcode_pass.then_some(src0 >= 256));
            assert_eq!(branch(&rows, JOIN_IN_PLACE), (src0 >= 256).then_some(src0 == 273));
            assert_eq!(!or_reads(&code).is_empty(), src0 == 273);
            for row in rows { audit.visit(row); }
        }
        // VSRC1 selects every VGPR. SRC0 already names v17. The
        // same-register class fails; each other register passes the
        // join before the next guard looks for its writer.
        for src1 in 0..256 {
            let mut words = REDUCTION;
            words[13] = words[13] & !(255 << 9) | src1 << 9;
            let code = crate::decode_native_program(&words).unwrap();
            let mut rows = Vec::new();
            observe_sealed(&code, |row| rows.push(row));
            assert_eq!(branch(&rows, JOIN_SOURCES), Some(true));
            assert_eq!(branch(&rows, JOIN_IN_PLACE), Some(src1 != 17));
            for row in rows { audit.visit(row); }
        }
        audit.require_both(&[JOIN_OP, JOIN_SOURCES, JOIN_IN_PLACE]);
        assert_eq!(or_reads(&baseline), before);

        // Without a reached writer the same predicate can describe the
        // covered shadow domain. It cannot witness either actual branch.
        let mut no_writer = REDUCTION;
        no_writer[15] = 0x0001_3f12;
        let code = crate::decode_native_program(&no_writer).unwrap();
        let mut rows = Vec::new();
        observe_sealed(&code, |row| rows.push(row));
        assert_eq!(branch(&rows, JOIN_OP), None);
        assert!(rows.iter().any(|row| row.site == JOIN_WRITER
            && row.verdict.exact_result() == Some(false)));
        assert!(rows.iter().any(|row| row.site == JOIN_OP && matches!(row.verdict,
            Verdict::Projected(p) if p.applicable_bits == 0x1ff && p.pass_bits == 0xc1)));
    }

    #[test]
    fn reduction_opcode_and_operand_witnesses() {
        let mut audit = wave_checks::witnesses::BranchAudit::default();
        // Every changed instruction is decoded with its own extension
        // length. All other instructions are the known chain and the
        // observed terms are conjunctions. Varying one member over its
        // encoding covers every class of that member; a failing member
        // cannot be repaired by varying a sibling of the same guard.
        let replace = |index: usize, len: usize, replacement: [u32; 3]| {
            let ins = crate::decode(&replacement, 0).unwrap();
            let mut words = REDUCTION.to_vec();
            words.splice(index..index + len, replacement[..usize::from(ins.len)].iter().copied());
            let code = crate::decode_native_program(&words).unwrap();
            let before = or_reads(&code);
            let mut rows = Vec::new();
            observe_sealed(&code, |row| rows.push(row));
            assert_eq!(
                rows.iter().filter(|row| row.site == CHAIN && row.verdict.exact_result() == Some(true)).count(),
                before.len(),
            );
            assert_eq!(or_reads(&code), before);
            rows
        };
        let outcome = |rows: &[Visit], site| {
            rows.iter().filter(|row| row.site == site).find_map(|row| row.verdict.exact_result())
        };

        // VOP2 writer OP (0..61), and the equivalent e64 OR is a
        // different, failing writer form. Unknown OP stops at JOIN_WRITER.
        for op in 0..62 {
            let word = REDUCTION[13] & !(0x3f << 25) | op << 25;
            let rows = replace(13, 1, [word, 0, 0]);
            let i = crate::decode(&[word, 0], 0).unwrap();
            let expected = i.name().map(|_| op == 28);
            assert_eq!(outcome(&rows, JOIN_OP), expected, "{word:#x}");
            for row in rows { audit.visit(row); }
        }
        let rows = replace(13, 1, [0xd51c_0011, 0x0002_2111, 0]);
        assert_eq!(outcome(&rows, JOIN_OP), Some(false));

        // V_PERMLANEX16 reads one VGPR and two exact inline -1
        // selectors. SRC0/1/2 are each nine bits with independent tests.
        for (shift, correct) in [(0, 273), (9, 193), (18, 193)] {
            for src in 0..512 {
                let word = REDUCTION[12] & !(511 << shift) | src << shift;
                let rows = replace(11, 2, [REDUCTION[11], word, 0]);
                assert_eq!(outcome(&rows, PERM_SHAPE), Some(src == correct), "{word:#x}");
                for row in rows { audit.visit(row); }
            }
        }
        // VOP3 PERMLANE16 writes the same destination as PERMLANEX16
        // but stays within the row. Its source fields are the same.
        let rows = replace(11, 2, [REDUCTION[11] - (1 << 16), REDUCTION[12], 0]);
        assert_eq!(outcome(&rows, PERM_SHAPE), Some(false));

        // DPP16 SRC0 and the VOP2 VSRC1 must name the reduction
        // register. Another OPCODE can have the same DPP16 fields.
        let shifted = |rows: &[Visit]| {
            rows.iter().filter(|row| row.site == DPP_SHAPE)
                .filter_map(|row| row.verdict.exact_result()).min()
        };
        for index in 0..256 {
            let rows = replace(3, 2, [REDUCTION[3], REDUCTION[4] & !255 | index, 0]);
            assert_eq!(shifted(&rows), Some(index == 17));
            for row in rows { audit.visit(row); }
            let rows = replace(3, 2, [REDUCTION[3] & !(255 << 9) | index << 9, REDUCTION[4], 0]);
            assert_eq!(shifted(&rows), Some(index == 17));
            for row in rows { audit.visit(row); }
        }
        let rows = replace(3, 2, [REDUCTION[3] + (1 << 25), REDUCTION[4], 0]);
        assert_eq!(shifted(&rows), Some(false));

        // SRC0 is inline zero in both forms. VOP3 SRC1 is a nine-bit
        // selector; VOP2 VSRC1 is always a VGPR. SRC0=128 cannot select
        // a VOP2 extension even when it selects a different VGPR in VSRC1.
        for src in 0..512 {
            let w1 = REDUCTION[2];
            let rows = replace(1, 2, [REDUCTION[1], w1 & !511 | src, 0]);
            assert_eq!(outcome(&rows, CND_BASE), Some(src == 128));
            for row in rows { audit.visit(row); }
            let rows = replace(1, 2, [REDUCTION[1], w1 & !(511 << 9) | src << 9, 0]);
            assert_eq!(outcome(&rows, CND_BASE), Some(src >= 256));
            for row in rows { audit.visit(row); }
            let rows = replace(1, 2, [0x0222_1880 & !511 | src, REDUCTION[4], 0]);
            assert_eq!(outcome(&rows, CND_BASE), Some(src == 128));
            assert_eq!(outcome(&rows, CND_EXTENSION), (src == 128).then_some(true));
            for row in rows { audit.visit(row); }
        }
        let mut vop2 = wave_checks::witnesses::BranchAudit::default();
        for src1 in 0..256 {
            let rows = replace(1, 2, [0x0222_0080 | src1 << 9, 0, 0]);
            assert_eq!(outcome(&rows, CND_EXTENSION), Some(true));
            assert_eq!(outcome(&rows, CND_FACT), Some(true));
            assert_eq!(outcome(&rows, CND_MASK_OPERAND), Some(true));
            for row in rows {
                audit.visit(row);
                vop2.visit(row);
            }
        }
        vop2.require_one_sided(&[CND_MASK_OPERAND], true);
        // RDNA2 ISA VOP3: ABS and NEG each contribute three bits,
        // OMOD two and CLAMP one. Any nonzero modifier fails.
        for modifiers in 0..512 {
            let header = REDUCTION[1] | (modifiers & 7) << 8 | (modifiers >> 8) << 15;
            let operands = REDUCTION[2] | ((modifiers >> 3) & 7) << 29
                | ((modifiers >> 6) & 3) << 27;
            let rows = replace(1, 2, [header, operands, 0]);
            assert_eq!(outcome(&rows, CND_MODIFIERS), Some(modifiers == 0));
            for row in rows { audit.visit(row); }
        }
        for src2 in 0..512 {
            let words = REDUCTION[2] & !(511 << 18) | src2 << 18;
            let rows = replace(1, 2, [REDUCTION[1], words, 0]);
            assert_eq!(outcome(&rows, CND_MASK_OPERAND), Some(src2 < 128 && src2 % 2 == 0));
            for row in rows { audit.visit(row); }
        }
        let mut words = vec![0xbf82_0010]; // Branch directly to END; no reached CNDMASK facts.
        words.extend(REDUCTION);
        let code = crate::decode_native_program(&words).unwrap();
        let facts = analyze(&code).unwrap();
        assert!(facts.cnd.is_empty());
        assert!(or_reads(&code).is_empty());
        observe_sealed(&code, |row| assert_ne!(row.site, CND_FACT));
        audit.require_one_sided(&[CND_EXTENSION, CND_FACT], true);
        audit.require_both(&[JOIN_OP, PERM_SHAPE, DPP_SHAPE, CND_BASE]);
    }

    #[test]
    fn reduction_witnesses_follow_native_writers_and_exec() {
        let baseline = REDUCTION;
        let mut audit = wave_checks::witnesses::BranchAudit::default();
        let mut evaluate = |words: &[u32], pass| {
            let code = crate::decode_native_program(words).unwrap();
            let before = or_reads(&code);
            assert_eq!(!before.is_empty(), pass, "{words:x?}");
            observe_sealed(&code, |row| audit.visit(row));
            assert_eq!(or_reads(&code), before);
        };
        evaluate(&baseline, true);
        for (word, value) in [
            (15, 0x0001_3f12), // Lane read names v18, which has no writer.
            (13, baseline[13] & !0x1ff), // OR src0 selects s0.
            (13, baseline[13] | 1 << 9), // Both OR sources name the destination.
            (13, baseline[13] & !(0xff << 9) | 18 << 9), // Other OR operand has no writer.
            (1, baseline[1] | 1 << 8), // CNDMASK modifier.
            (2, baseline[2] | 1 << 18), // Odd mask pair.
            (0, 0xbf80_0000), // No all-lanes EXEC.
            (0, 0xbefe_04c1), // EXEC is all lanes, with no save of the old mask.
            (2, baseline[2] & !(0x1ff << 18) | 20 << 18), // Unproved mask containment.
        ] {
            let mut words = baseline;
            words[word] = value;
            evaluate(&words, false);
        }
        let mut rewrite = baseline.to_vec();
        rewrite.insert(13, 0x7e22_0311); // Rewrite the original OR value after permute.
        evaluate(&rewrite, false);
        let mut plain = baseline.to_vec();
        plain.splice(3..5, [0x3822_2311]); // Earlier OR is not a DPP instruction.
        evaluate(&plain, false);
        let mut no_initial = baseline.to_vec();
        no_initial.drain(1..3);
        evaluate(&no_initial, false);
        no_initial.drain(1..9);
        evaluate(&no_initial, false);
        audit.require_both(&[
            JOIN_WRITER, JOIN_SOURCES, JOIN_IN_PLACE, PERM_WRITER, PERM_VALUE_LIVE,
            DPP_WRITER, DPP_EXTENSION, CND_WRITER, CND_MODIFIERS, CND_MASK_OPERAND,
            CND_EXEC, CND_SAVED, CND_CONTAINED,
        ]);
    }

    #[test]
    fn a_source_relative_move_between_permutation_and_join_checks_its_destination() {
        // The reduction permutes v17 into v16, then ORs both back to v17.
        let prove = |word: u32| {
            let mut words = REDUCTION.to_vec();
            words.insert(13, word);
            let code = crate::decode_native_program(&words).unwrap();
            let read = code.iter().find(|i| matches!(i.const_lane_op(), Some((false, _, 31)))).unwrap();
            or_reads(&code).get(&read.pc).copied()
        };
        assert_eq!(prove(0xbf80_0000), Some(OrRead::Low)); // s_nop
        assert_eq!(prove(0x7e44_8704), Some(OrRead::Low)); // v_movrels_b32 v34, v4
        assert_eq!(prove(0x7e22_8704), None); // v_movrels_b32 v17, v4
        assert_eq!(prove(0x7e20_8704), None); // v_movrels_b32 v16, v4
        assert_eq!(prove(0x7e44_8504), None); // v_movreld_b32 v34, v4
    }

    #[test]
    fn labels_are_distinct_per_instruction() {
        assert_ne!(label(0, 0), label(4, 0));
        assert_ne!(label(0, 3), label(4, 0));
        assert_eq!(label_pc(label(12, 3)), 12);
    }

    #[test]
    fn mask_values() {
        let a = Val { le: vec![1, 2], eq: None, zero: false };
        let b = Val { le: vec![2, 3], eq: None, zero: false };
        assert_eq!(a.and(&b).le, vec![1, 2, 3]);
        assert_eq!(a.or(&b).le, vec![2]);
        assert!(Val::zero().inside(7));
        assert!(!a.inside(3));
    }
}
