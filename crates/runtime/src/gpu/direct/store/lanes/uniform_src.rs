//! Which `v_readfirstlane_b32` sources are the same value in every lane, by construction.
//!
//! The translation reads the first active lane of the wave where the block is one every invocation runs together; in code only
//! some invocations run (a `v_cmpx` guard and its `s_cbranch_execz`) each invocation is a wave of one and reads its own
//! lane (`FirstLane::Own`). The two agree when the VGPR holds one value in every lane that runs the instruction: the guide
//! (RDNA2 ISA, section 12.8, V_READFIRSTLANE_B32) reads "the first active lane"; if the active lanes hold one value it is that value.
//!
//! The value is one value in every lane that is on when it is read if, on every path to the read, the lanes that are on were on
//! at each write that made it (no EXEC write that can turn a lane on lies between: `v_cmpx` and the `s_and` forms of EXEC only
//! narrow it, `narrows_exec`), and every write computed it from wave-uniform inputs only, through operations whose result in a
//! lane depends on that lane's inputs only (a forward dataflow over the blocks, `block_vstates`):
//! - an inline constant or a literal;
//! - an SGPR that is wave-uniform at that point (`block_states`: the program's user and system SGPRs are one value for the wave;
//!   a write makes it uniform when it is a scalar load, a scalar ALU operation or a lane read of uniform sources, and not when
//!   it is a compare, a carry, a mask, EXEC or SCC; at a join the SGPR must be uniform on every path in);
//! - a VGPR written by a pure VALU operation (no lane reads, no DPP) of such inputs or by a `v_cndmask_b32` or a compare whose
//!   mask is built of uniform values, or by a buffer load (not an atomic) whose address registers and descriptor are such inputs
//!   (the same address read by every lane gives the same value).
//! Anything else, in particular the lane id (v0) and the results of atomics, is not: the read stays refused `@own_lane`.

use super::{valu_dwords, writes_exec, writes_vgpr, Flow};
use rdna::{Enc, Ext, Inst, OP_VGPR0};
use std::collections::HashSet;

/// The pure VALU operations (the result of a lane is a function of that lane's source values only; the 16-bit forms are left out:
/// a half-register write keeps the other half of the destination).
const PURE: &[&str] = &[
    "v_mov_b32", "v_not_b32", "v_bfrev_b32", "v_cvt_", "v_rcp_", "v_rsq_", "v_sqrt_", "v_exp_", "v_log_", "v_sin_", "v_cos_", "v_fract_",
    "v_floor_", "v_ceil_", "v_trunc_", "v_rndne_", "v_frexp_", "v_add_", "v_sub_", "v_subrev_", "v_mul_", "v_mad_", "v_fma_",
    "v_min", "v_max", "v_med3_", "v_and_", "v_or_", "v_xor_", "v_lshl", "v_lshr", "v_ashr", "v_bfe_", "v_bfi_", "v_alignbit_", "v_ldexp_",
    "v_mac_", "v_fmac_", "v_madmk_", "v_madak_", "v_fmamk_", "v_fmaak_",
];

/// Whether the VALU operation `name` is pure (see `PURE`) and has no carry or mask operand or result.
fn pure_valu(name: &str) -> bool {
    PURE.iter().any(|p| name.starts_with(p))
        && !["_co_", "addc", "subb", "cndmask", "cmp", "lane", "pk_", "interp", "swap", "movrel", "16"].iter().any(|x| name.contains(x))
}

/// Whether operand code `op` (a scalar source) is a wave-uniform value given the uniform SGPRs `uni`.
fn uniform_operand(op: u16, lit: Option<u32>, wide: bool, uni: &[bool; 128]) -> bool {
    match op {
        0..=124 => uni[op as usize] && (!wide || op >= 123 || uni[op as usize + 1]),
        125 | 128..=208 | 240..=248 => true,
        255 => lit.is_some(),
        _ => false,
    }
}

/// The SGPRs a scalar or scalar-writing instruction writes, as (first, count, uniform kind): `kind` says whether the value is
/// uniform when its sources are (a scalar load, a scalar ALU operation of whitelisted kind, a lane read).
fn sgpr_def(i: &Inst) -> Option<(u16, u16, bool)> {
    let Some(name) = i.base_name() else { return Some((0, 126, false)) };
    let wide = |n: &str| if n.contains("b64") || n.contains("u64") || n.contains("i64") { 2 } else { 1 };
    match i.enc {
        Enc::Smem => {
            if name.starts_with("s_load_dword") || name.starts_with("s_buffer_load_dword") {
                let n = if name.ends_with("x16") { 16 } else if name.ends_with("x8") { 8 } else if name.ends_with("x4") { 4 } else if name.ends_with("x2") { 2 } else { 1 };
                Some((i.sdst(), n, true))
            } else if name.starts_with("s_store") || name.starts_with("s_dcache") || name.starts_with("s_gl1") || name == "s_atc_probe" {
                None
            } else {
                Some((i.sdst(), 16, false))
            }
        }
        Enc::Sop1 | Enc::Sop2 | Enc::Sopk => {
            if name.starts_with("s_setreg") {
                return None;
            }
            // s_movrel writes SGPR[D + M0]: any.
            if name.starts_with("s_movrel") {
                return Some((0, 126, false));
            }
            let ok = ["s_mov_", "s_not_", "s_and_b", "s_or_b", "s_xor_b", "s_andn2_b", "s_orn2_b", "s_nand_b", "s_nor_b", "s_xnor_b",
                "s_lshl_", "s_lshr_", "s_ashr_", "s_add_", "s_sub_", "s_mul_", "s_min_", "s_max_", "s_bfe_", "s_bfm_", "s_abs_", "s_movk_",
                "s_addk_", "s_mulk_", "s_bcnt", "s_ff", "s_flbit", "s_sext_", "s_brev_", "s_lshl1_add", "s_lshl2_add", "s_lshl3_add",
                "s_lshl4_add", "s_absdiff", "s_pack_"].iter().any(|p| name.starts_with(p))
                && !["saveexec", "wrexec", "movrel", "cselect", "cmov", "addc", "subb", "getpc", "setpc", "swappc"].iter().any(|x| name.contains(x));
            let n = if name.starts_with("s_bfm_b64") || name.contains("b64") { 2 } else { wide(name) };
            Some((i.sdst(), n, ok))
        }
        Enc::Vop1 | Enc::Vop2 | Enc::Vop3 | Enc::Vop3p | Enc::Vopc => {
            if name == "v_readlane_b32" || name == "v_readfirstlane_b32" {
                // The lane read's result is one value for the wave (its own exactness is `lanes::judge`'s and the translation's).
                return Some((i.vdst(), 1, true));
            }
            // A compare writes a lane mask (VCC or its SGPR pair), a carry form writes VCC or its SGPR pair, `v_div_scale`
            // writes a mask: none is wave-uniform.
            // `v_cmpx_*` writes EXEC and no SGPR pair (RDNA2 ISA 6.2.2: "All V_CMPX instructions write the result of their
            // comparison (one bit per thread) the EXEC mask"; the carry and compare destinations below are VCC or an SGPR pair).
            if name.starts_with("v_cmpx") {
                return None;
            }
            if i.enc == Enc::Vopc {
                return Some((i.sdwa_sdst().unwrap_or(106), 2, false));
            }
            if i.enc == Enc::Vop3 && (name.starts_with("v_cmp") || i.is_vop3b()) {
                return Some((i.vop3_sdst(), 2, false));
            }
            if name.contains("_co_") || name.contains("addc") || name.contains("subb") {
                return Some((106, 2, false));
            }
            None
        }
        _ => None,
    }
}

/// The scalar sources an instruction reads as values (operand code, 64-bit).
fn sgpr_sources(i: &Inst) -> Vec<(u16, bool)> {
    let name = i.base_name().unwrap_or("");
    let w = name.contains("b64") || name.contains("u64") || name.contains("i64");
    match i.enc {
        Enc::Sop1 => vec![(i.ssrc0(), w)],
        Enc::Sop2 => vec![(i.ssrc0(), w), (i.ssrc1(), w)],
        Enc::Sopk => vec![(i.sdst(), w)],
        Enc::Smem => {
            // The base pair (a buffer load's descriptor is four registers) and the offset register.
            let mut v = vec![(i.smem_sbase(), true), (i.smem_soffset(), false)];
            if name.starts_with("s_buffer") {
                v.push((i.smem_sbase() + 2, true));
            }
            v
        }
        _ => Vec::new(),
    }
}

/// One instruction's effect on which SGPRs are wave-uniform (`st`): what it writes is uniform when it is a uniform kind of
/// operation (`sgpr_def`) of uniform sources, else not.
fn sgpr_step(i: &Inst, st: &mut [bool; 128]) {
    let Some((first, n, kind)) = sgpr_def(i) else { return };
    // A lane read reads a VGPR lane, not a scalar source: its result is one value for the wave.
    let valu_read = matches!(i.enc, Enc::Vop1 | Enc::Vop2 | Enc::Vop3 | Enc::Vop3p) && matches!(i.base_name(), Some("v_readlane_b32" | "v_readfirstlane_b32"));
    let ok = kind && (valu_read || sgpr_sources(i).into_iter().all(|(op, wide)| uniform_operand(op, i.lit, wide, st)));
    for r in first..(first + n).min(128) {
        st[r as usize] = ok;
    }
}

/// The wave-uniform SGPRs at the start of each block of `flow` (the greatest solution of the forward dataflow: at the program
/// start the user and system SGPRs are one value for the wave; a block's state is the meet of its predecessors' end states).
fn block_states(flow: &Flow) -> Vec<[bool; 128]> {
    let nb = flow.starts.len();
    let end = |b: usize| flow.starts.get(b + 1).copied().unwrap_or(flow.insts.len());
    let mut preds = vec![Vec::new(); nb];
    for (b, ss) in flow.succ.iter().enumerate() {
        for &t in ss {
            if t < nb {
                preds[t].push(b);
            }
        }
    }
    let run = |b: usize, mut st: [bool; 128]| {
        for i in &flow.insts[flow.starts[b]..end(b)] {
            sgpr_step(i, &mut st);
        }
        st
    };
    let mut ins = vec![[true; 128]; nb];
    let mut outs: Vec<[bool; 128]> = (0..nb).map(|b| run(b, ins[b])).collect();
    loop {
        let mut changed = false;
        for b in 1..nb {
            let mut st = [true; 128];
            for &p in &preds[b] {
                for r in 0..128 {
                    st[r] &= outs[p][r];
                }
            }
            if st != ins[b] {
                ins[b] = st;
                outs[b] = run(b, st);
                changed = true;
            }
        }
        if !changed {
            return ins;
        }
    }
}

/// What is one value in every lane that runs the read, at a point: VGPRs, and the lane masks (SGPR pairs, held at the even
/// register) whose bit is one value in every lane that is on (a compare of such VGPRs: "VCC[n] = EXEC[n] & (test passed for
/// thread[n])", RDNA2 ISA 3.9, so the bit of every lane that is on is the test's one result; an `s_cselect_b64 d, exec, 0` of a
/// scalar condition: EXEC or 0; and, or, xor, andn2 and not of such masks).
#[derive(Clone, Copy, PartialEq, Eq)]
struct VState {
    v: [bool; 256],
    m: [bool; 128],
}

impl VState {
    fn empty() -> Self {
        VState { v: [false; 256], m: [false; 128] }
    }
    fn top() -> Self {
        VState { v: [true; 256], m: [true; 128] }
    }
    fn meet(&mut self, o: &VState) {
        for k in 0..256 {
            self.v[k] &= o.v[k];
        }
        for k in 0..128 {
            self.m[k] &= o.m[k];
        }
    }
}

/// The source operands of a VALU instruction as operand codes (VGPR 256+; scalar codes), and whether it carries a modifier
/// that makes a lane's result depend on more than the sources' values (DPP, a sub-dword SDWA select). SDWA with every select
/// the whole dword is the plain operation (RDNA2 ISA 13.3.8: SRC0_SEL, SRC1_SEL and DST_SEL 6 = DWORD).
fn valu_sources(i: &Inst) -> Option<Vec<u16>> {
    match (i.enc, i.ext) {
        (Enc::Vop1, Ext::None) => Some(vec![i.src(0)]),
        (Enc::Vop2 | Enc::Vopc, Ext::None) => Some(vec![i.src(0), i.src(1)]),
        (Enc::Vop3, Ext::None) => Some(vec![i.src(0), i.src(1), i.src(2)]),
        (Enc::Vop1 | Enc::Vop2 | Enc::Vopc, Ext::Sdwa(d)) => {
            let sel = |at: u32| rdna::bits(d, at, 3);
            let dst_ok = i.enc == Enc::Vopc || sel(8) == 6;
            if !dst_ok || sel(16) != 6 || (i.enc != Enc::Vop1 && sel(24) != 6) {
                return None;
            }
            let src = |code: u32, scalar: bool| if scalar { code as u16 } else { OP_VGPR0 + code as u16 };
            let mut v = vec![src(rdna::bits(d, 0, 8), rdna::bits(d, 23, 1) != 0)];
            if i.enc != Enc::Vop1 {
                v.push(src(rdna::bits(i.w0, 9, 8), rdna::bits(d, 31, 1) != 0));
            }
            Some(v)
        }
        _ => None,
    }
}

/// A mask operand (an SGPR pair, VCC, EXEC, or the constants 0 and -1) whose bit is one value in every lane that is on.
fn mask_uniform(vs: &VState, op: u16) -> bool {
    match op {
        126 | 128 | 193 => true,
        0..=125 if op % 2 == 0 => vs.m[op as usize],
        _ => false,
    }
}

/// Whether `i` only narrows EXEC: the lanes on afterwards are among the lanes on before. `v_cmpx_*` (RDNA2 ISA 6.1, the VOPC
/// compare writes EXEC with the result of the compare, run for the lanes that are on: "EXEC = EXEC & result" per lane since a lane
/// that is off does not execute) and `s_and_b64` / `s_and_b32` of EXEC with a source into EXEC and `s_and_saveexec_b64`
/// (12.3: `D = EXEC; EXEC = S0 & EXEC`). A VGPR that is one value in every lane that is on stays one value in the lanes that remain.
fn narrows_exec(i: &Inst) -> bool {
    let name = i.base_name().unwrap_or("");
    match i.enc {
        Enc::Vopc | Enc::Vop3 => name.starts_with("v_cmpx"),
        Enc::Sop1 => matches!(name, "s_and_saveexec_b64" | "s_and_saveexec_b32"),
        Enc::Sop2 => matches!(name, "s_and_b64" | "s_and_b32") && i.sdst() == 126 && (i.ssrc0() == 126 || i.ssrc1() == 126),
        _ => false,
    }
}

/// A write of EXEC that is not a narrowing: what was known of the VGPRs no longer holds for the lanes that are on.
fn widens_exec(i: &Inst) -> bool {
    super::writes_exec(i) && !narrows_exec(i)
}

/// One instruction's effect on `vs`, `sg` and `scc` (EXEC narrowings change none of the VGPR facts).
fn step_one(i: &Inst, sg: &mut [bool; 128], vs: &mut VState, scc: &mut bool) {
    if narrows_exec(i) {
        // The saveexec form writes an SGPR pair with the old EXEC: not a uniform value; nothing else changes.
        if let Some((first, n, _)) = sgpr_def(i) {
            for r in first..(first + n).min(128) {
                sg[r as usize] = false;
                vs.m[r as usize] = false;
                if r % 2 == 1 {
                    vs.m[(r - 1) as usize] = false;
                }
            }
        }
        *scc = false;
        return;
    }
    vstep(i, sg, vs, scc);
}

/// One instruction's effect on `vs` and the SGPR uniformity `sg` (and `scc`: SCC is one value for the wave). The caller has
/// handled EXEC writes.
fn vstep(i: &Inst, sg: &mut [bool; 128], vs: &mut VState, scc: &mut bool) {
    let name = i.base_name().unwrap_or("");
    let vgpr_ok = |vs: &VState, sg: &[bool; 128], op: u16, wide: bool| -> bool {
        match op {
            256..=511 => {
                let r = (op - OP_VGPR0) as usize;
                vs.v[r] && (!wide || (r + 1 < 256 && vs.v[r + 1]))
            }
            _ => uniform_operand(op, i.lit, wide, sg),
        }
    };
    // The VGPR result, as (first, count).
    let mut def: Option<(u16, u16)> = None;
    // The mask result (the even SGPR register of the pair), if it is one value in every lane that is on.
    let mut mask_def: Option<u16> = None;
    let mut mask_dst: Option<u16> = None;
    match i.enc {
        Enc::Vop1 | Enc::Vop2 | Enc::Vop3 | Enc::Vopc if i.base_name().is_some() => {
            let srcs = valu_sources(i);
            let wide = name.contains("64");
            if let Some(mut srcs) = srcs {
                if name.contains("mac_") || name.contains("fmac") {
                    srcs.push(OP_VGPR0 + i.vdst());
                }
                let all_ok = srcs.iter().all(|&s| vgpr_ok(vs, sg, s, wide));
                if i.enc == Enc::Vopc || (i.enc == Enc::Vop3 && name.starts_with("v_cmp") && !name.starts_with("v_cmpx")) {
                    let d = if i.enc == Enc::Vop3 { i.vdst() } else { i.sdwa_sdst().unwrap_or(106) };
                    mask_dst = Some(d & !1);
                    if all_ok && !name.starts_with("v_cmpx") {
                        mask_def = Some(d & !1);
                    }
                } else if name == "v_cndmask_b32" && !i.is_vop3b() {
                    // The mask: VCC (VOP2), or source 2 (VOP3).
                    let m = if i.enc == Enc::Vop3 { srcs[2] } else { 106 };
                    let srcs01 = if i.enc == Enc::Vop3 { &srcs[..2] } else { &srcs[..] };
                    if mask_uniform(vs, m) && srcs01.iter().all(|&s| vgpr_ok(vs, sg, s, false)) {
                        def = Some((i.vdst(), 1));
                    }
                } else if pure_valu(name) && !i.is_vop3b() && all_ok {
                    def = Some((i.vdst(), valu_dwords(name)));
                }
            } else if i.enc == Enc::Vopc || (i.enc == Enc::Vop3 && name.starts_with("v_cmp")) {
                mask_dst = Some(if i.enc == Enc::Vop3 { i.vdst() & !1 } else { i.sdwa_sdst().unwrap_or(106) & !1 });
            }
        }
        Enc::Mubuf if i.base_name().is_some_and(|n| n.starts_with("buffer_load_")) && !name.contains("lds") => {
            let regs = u16::from(i.buf_idxen()) + u16::from(i.buf_offen());
            let addr_ok = (0..regs).all(|r| vgpr_ok(vs, sg, OP_VGPR0 + i.buf_vaddr() + r, false));
            let rsrc = i.buf_srsrc();
            let rsrc_ok = (0..4).all(|r| rsrc + r <= 124 && sg[(rsrc + r) as usize]);
            let so_ok = uniform_operand(i.buf_soffset(), None, false, sg);
            let tfe = (i.w1 >> 23 & 1) as u16;
            let n = if name.ends_with("xyzw") || name.ends_with("x4") { 4 } else if name.ends_with("xyz") || name.ends_with("x3") { 3 } else if name.ends_with("xy") || name.ends_with("x2") { 2 } else { 1 };
            if addr_ok && rsrc_ok && so_ok {
                def = Some((i.vdst(), n + tfe));
            }
        }
        // The scalar side: SCC, and the masks scalar operations make of masks and SCC.
        Enc::Sopc => {
            let wide = name.ends_with("_u64") || name.ends_with("_b64");
            *scc = uniform_operand(i.ssrc0(), i.lit, wide, sg) && uniform_operand(i.ssrc1(), i.lit, false, sg);
        }
        Enc::Sop1 | Enc::Sop2 if name.ends_with("_b64") && i.sdst() % 2 == 0 && i.sdst() < 126 => {
            let d = i.sdst();
            mask_dst = Some(d);
            let (a, b) = (i.ssrc0(), i.ssrc1());
            let stem = name.strip_suffix("_b64").and_then(|n| n.strip_prefix("s_")).unwrap_or("");
            let ok = if i.enc == Enc::Sop1 {
                match stem {
                    "mov" | "not" => mask_uniform(vs, a),
                    _ => false,
                }
            } else {
                match stem {
                    "and" | "or" | "xor" | "andn2" => mask_uniform(vs, a) && mask_uniform(vs, b),
                    "cselect" => *scc && mask_uniform(vs, a) && mask_uniform(vs, b),
                    _ => false,
                }
            };
            if ok {
                mask_def = Some(d);
            }
        }
        _ => {}
    }
    // SCC after a scalar ALU operation: one value when its scalar sources are.
    if matches!(i.enc, Enc::Sop1 | Enc::Sop2 | Enc::Sopk) && rdna::uniform::writes_scc(i) {
        *scc = sgpr_sources(i).into_iter().all(|(op, wide)| uniform_operand(op, i.lit, wide, sg));
    }
    // What the instruction writes loses its uniformity; what it makes uniform gains it.
    for r in 0..256u16 {
        if super::writes_vgpr(i, r) {
            vs.v[r as usize] = false;
        }
    }
    if let Some(d) = mask_dst {
        vs.m[d as usize] = false;
        vs.m[(d + 1) as usize] = false;
    }
    if let Some((first, n, _)) = sgpr_def(i) {
        for r in first..(first + n).min(128) {
            vs.m[r as usize] = false;
            if r % 2 == 1 {
                vs.m[(r - 1) as usize] = false;
            }
        }
    }
    if let Some((d, n)) = def {
        for r in d..(d + n).min(256) {
            vs.v[r as usize] = true;
        }
    }
    if let Some(d) = mask_def {
        vs.m[d as usize] = true;
    }
    sgpr_step(i, sg);
}

/// Per block: whether no EXEC write can have run before its start (so the lanes that run a read are the lanes every earlier
/// instruction ran), and the VGPR and mask state at its start where that holds (the greatest solution of the forward dataflow:
/// at the program start no VGPR is known uniform).
fn block_vstates(flow: &Flow, sgs: &[[bool; 128]]) -> Vec<Option<VState>> {
    let nb = flow.starts.len();
    let end = |b: usize| flow.starts.get(b + 1).copied().unwrap_or(flow.insts.len());
    let mut preds = vec![Vec::new(); nb];
    for (b, ss) in flow.succ.iter().enumerate() {
        for &t in ss {
            if t < nb {
                preds[t].push(b);
            }
        }
    }
    let writes: Vec<bool> = (0..nb).map(|b| flow.insts[flow.starts[b]..end(b)].iter().any(widens_exec)).collect();
    // Tainted: some path from the start passes an EXEC write before the block's start.
    let mut tainted = vec![false; nb];
    loop {
        let mut changed = false;
        for b in 1..nb {
            let t = preds[b].iter().any(|&p| tainted[p] || writes[p]);
            if t && !tainted[b] {
                tainted[b] = true;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    let run = |b: usize, mut vs: VState| {
        let mut sg = sgs[b];
        let mut scc = false;
        for i in &flow.insts[flow.starts[b]..end(b)] {
            step_one(i, &mut sg, &mut vs, &mut scc);
        }
        vs
    };
    let mut ins: Vec<VState> = (0..nb).map(|b| if b == 0 { VState::empty() } else { VState::top() }).collect();
    let mut outs: Vec<VState> = (0..nb).map(|b| if tainted[b] || writes[b] { VState::empty() } else { run(b, ins[b]) }).collect();
    let mut guard = 0;
    loop {
        guard += 1;
        let mut changed = false;
        for b in 1..nb {
            if tainted[b] {
                continue;
            }
            let mut st = VState::top();
            for &p in &preds[b] {
                st.meet(&outs[p]);
            }
            if preds[b].is_empty() {
                st = VState::empty();
            }
            if st != ins[b] {
                ins[b] = st;
                if !writes[b] {
                    outs[b] = run(b, st);
                }
                changed = true;
            }
        }
        if !changed {
            break;
        }
        if guard > 4 * nb + 16 {
            return vec![None; nb];
        }
    }
    (0..nb).map(|b| (!tainted[b]).then_some(ins[b])).collect()
}

/// Whether the VGPR `v` read by `insts[k]` is one value in every lane (see the module documentation).
fn vgpr_uniform_at(flow: &Flow, states: &[[bool; 128]], vstates: &[Option<VState>], k: usize, v: u16) -> bool {
    let insts = flow.insts;
    let b = flow.starts.partition_point(|&s| s <= k) - 1;
    let start = flow.starts[b];
    let mut sg = states[b];
    let mut vs = vstates[b].unwrap_or_else(VState::empty);
    let mut scc = false;
    for i in &insts[start..k] {
        if widens_exec(i) {
            vs = VState::empty();
            scc = false;
            sgpr_step(i, &mut sg);
            continue;
        }
        step_one(i, &mut sg, &mut vs, &mut scc);
    }
    vs.v[v as usize]
}

/// The pcs of the `v_readfirstlane_b32` sites (of `sites`) whose source is one value in every lane. A program with a jump to a
/// register has no known blocks: none.
pub(super) fn uniform_sites(insts: &[Inst], sites: &[u32]) -> Vec<u32> {
    let flow = Flow::new(insts);
    if flow.indirect {
        return Vec::new();
    }
    let states = block_states(&flow);
    let vstates = block_vstates(&flow, &states);
    sites.iter().copied().filter(|&pc| {
        let Some(k) = insts.iter().position(|i| i.pc == pc) else { return false };
        let v = insts[k].src(0);
        v >= OP_VGPR0 && vgpr_uniform_at(&flow, &states, &vstates, k, v - OP_VGPR0)
    }).collect()
}
