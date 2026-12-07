//! Which `v_readfirstlane_b32` sources are the same value in every lane, by construction.
//!
//! The translation reads the first active lane of the wave where the block is one every invocation runs together; in code only
//! some invocations run (a `v_cmpx` guard and its `s_cbranch_execz`) each invocation is a wave of one and reads its own
//! lane (`FirstLane::Own`). The two agree when the VGPR holds one value in every lane that runs the instruction: the guide
//! (RDNA2 ISA, section 12.8, V_READFIRSTLANE_B32) reads "the first active lane"; if the active lanes hold one value it is that value.
//!
//! The value is one value in every lane when it is computed, in the same basic block (so every lane that is active at the read
//! was active at the write, with no EXEC write between), from wave-uniform inputs only through operations whose result in a
//! lane depends on that lane's inputs only:
//! - an inline constant or a literal;
//! - an SGPR that is wave-uniform at that point (`block_states`: the program's user and system SGPRs are one value for the wave;
//!   a write makes it uniform when it is a scalar load, a scalar ALU operation or a lane read of uniform sources, and not when
//!   it is a compare, a carry, a mask, EXEC or SCC; at a join the SGPR must be uniform on every path in);
//! - a VGPR written earlier in the block by a pure VALU operation (no DPP, no SDWA, no lane reads, no mask inputs) of such inputs,
//!   or by a buffer load (not an atomic) whose address registers and descriptor are such inputs (the same address read by
//!   every lane gives the same value).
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

/// Whether the VGPR `v` read by `insts[k]` is one value in every lane (see the module documentation).
fn vgpr_uniform_at(flow: &Flow, states: &[[bool; 128]], k: usize, v: u16) -> bool {
    let insts = flow.insts;
    let b = flow.starts.partition_point(|&s| s <= k) - 1;
    let start = flow.starts[b];
    let mut sg = states[b];
    let mut uni: HashSet<u16> = HashSet::new();
    let vgpr_ok = |uni: &HashSet<u16>, sg: &[bool; 128], op: u16, lit: Option<u32>, wide: bool| -> bool {
        match op {
            256..=511 => {
                let r = op - OP_VGPR0;
                uni.contains(&r) && (!wide || uni.contains(&(r + 1)))
            }
            _ => uniform_operand(op, lit, wide, sg),
        }
    };
    for i in &insts[start..k] {
        let name = i.base_name().unwrap_or("");
        if writes_exec(i) {
            uni.clear();
            sgpr_step(i, &mut sg);
            continue;
        }
        let def: Option<(u16, u16)> = match i.enc {
            Enc::Vop1 | Enc::Vop2 | Enc::Vop3 if i.base_name().is_some() && pure_valu(name) && i.ext == Ext::None && !i.is_vop3b() => {
                let wide = name.contains("64");
                let mut srcs: Vec<u16> = match i.enc {
                    Enc::Vop1 => vec![i.src(0)],
                    Enc::Vop2 => vec![i.src(0), i.src(1)],
                    _ => vec![i.src(0), i.src(1), i.src(2)],
                };
                // The multiply-accumulate forms read their destination too.
                if name.contains("mac_") || name.contains("fmac") {
                    srcs.push(OP_VGPR0 + i.vdst());
                }
                (srcs.iter().all(|&s| vgpr_ok(&uni, &sg, s, i.lit, wide))).then(|| (i.vdst(), valu_dwords(name)))
            }
            Enc::Mubuf if i.base_name().is_some_and(|n| n.starts_with("buffer_load_")) && !name.contains("lds") => {
                let idx = i.buf_idxen();
                let off = i.buf_offen();
                let regs = u16::from(idx) + u16::from(off);
                let addr_ok = (0..regs).all(|r| vgpr_ok(&uni, &sg, OP_VGPR0 + i.buf_vaddr() + r, None, false));
                let rsrc = i.buf_srsrc();
                let rsrc_ok = (0..4).all(|r| rsrc + r <= 124 && sg[(rsrc + r) as usize]);
                let so = i.buf_soffset();
                let so_ok = uniform_operand(so, None, false, &sg);
                let tfe = (i.w1 >> 23 & 1) as u16;
                // The width the name gives (an upper bound; x2, x3, x4, xy, xyz, xyzw) plus the status dword.
                let n = if name.ends_with("xyzw") || name.ends_with("x4") { 4 } else if name.ends_with("xyz") || name.ends_with("x3") { 3 } else if name.ends_with("xy") || name.ends_with("x2") { 2 } else { 1 };
                (addr_ok && rsrc_ok && so_ok).then(|| (i.vdst(), n + tfe))
            }
            _ => None,
        };
        // Every VGPR the instruction may write loses its uniformity; the ones it makes uniform gain it.
        let gone: Vec<u16> = uni.iter().copied().filter(|&r| writes_vgpr(i, r)).collect();
        for r in gone {
            uni.remove(&r);
        }
        if let Some((d, n)) = def {
            // A lane-masked write keeps the old value in the lanes that are off: the lanes that run the read ran the write.
            for r in d..d + n {
                uni.insert(r);
            }
        }
        sgpr_step(i, &mut sg);
    }
    uni.contains(&v)
}

/// The pcs of the `v_readfirstlane_b32` sites (of `sites`) whose source is one value in every lane. A program with a jump to a
/// register has no known blocks: none.
pub(super) fn uniform_sites(insts: &[Inst], sites: &[u32]) -> Vec<u32> {
    let flow = Flow::new(insts);
    if flow.indirect {
        return Vec::new();
    }
    let states = block_states(&flow);
    sites.iter().copied().filter(|&pc| {
        let Some(k) = insts.iter().position(|i| i.pc == pc) else { return false };
        let v = insts[k].src(0);
        v >= OP_VGPR0 && vgpr_uniform_at(&flow, &states, k, v - OP_VGPR0)
    }).collect()
}
