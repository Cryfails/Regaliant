//! Images a program reads only under a flag of its own data (NATIVE-DESIGN.md 9, "Images read
//! only under a flag"). For an image resource whose every image instruction lies where a scalar
//! branch on a word the program loads leads, the test of that word: the record leaves the image
//! out (index 0, the null view) when its word fails the test, as the program's own branch skips
//! those instructions on the GPU. A particle program samples a 3D T# of its table only when bit 10
//! of a word of the same table is set; with the bit clear the T#'s words are other data, read as
//! images of up to 4.1 GB, some past the device's limits (NATIVE-FINDINGS.md 2026-12-06).
//!
//! The branch's block must hold the load of the word, the test and the branch, and the block the
//! branch leads to must have no other way in; programs with indirect jumps or branches out of
//! their code have no guards.

use rdna::analysis::{Plan, ResKind};
use rdna::{Enc, Inst};
use std::collections::{BTreeSet, HashMap};

/// A test of a dword a program loads: it holds when `(word & mask) == value` is `eq`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Guard {
    /// The plan's load (`Plan::loads`) and the dword of it the test reads.
    pub load: u32,
    pub dword: u32,
    pub mask: u32,
    pub value: u32,
    pub eq: bool,
}

impl Guard {
    pub fn holds(&self, word: u32) -> bool {
        ((word & self.mask) == self.value) == self.eq
    }

    fn not(self) -> Guard {
        Guard { eq: !self.eq, ..self }
    }
}

/// An operand's integer constant: inline integers and literals.
fn konst(ins: &Inst, r: u16) -> Option<u32> {
    match r {
        128..=192 => Some((r - 128) as u32),
        193..=208 => Some((-((r - 192) as i32)) as u32),
        rdna::OP_LITERAL => ins.lit,
        _ => None,
    }
}

/// An SGPR operand a scalar load can write: s0-s105 and VCC.
fn sgpr(r: u16) -> Option<u16> {
    (r <= rdna::OP_VCC_HI).then_some(r)
}

/// The test a scalar compare makes, SCC set when it holds: the SGPR it reads and (mask, value, eq).
fn test_of(ins: &Inst) -> Option<(u16, u32, u32, bool)> {
    let name = ins.base_name()?;
    let reg_const = |a: u16, b: u16| match (sgpr(a), konst(ins, b), sgpr(b), konst(ins, a)) {
        (Some(x), Some(k), _, _) | (_, _, Some(x), Some(k)) => Some((x, k)),
        _ => None,
    };
    match (ins.enc, name) {
        (Enc::Sopc, "s_bitcmp1_b32" | "s_bitcmp0_b32") => {
            let x = sgpr(ins.ssrc0())?;
            let b = konst(ins, ins.ssrc1())? & 31;
            Some((x, 1 << b, 0, name == "s_bitcmp0_b32"))
        }
        (Enc::Sopc, "s_bitcmp1_b64" | "s_bitcmp0_b64") => {
            let b = konst(ins, ins.ssrc1())? & 63;
            let x = sgpr(ins.ssrc0().checked_add((b >> 5) as u16)?)?;
            Some((x, 1 << (b & 31), 0, name == "s_bitcmp0_b64"))
        }
        (Enc::Sopc, "s_cmp_eq_u32" | "s_cmp_eq_i32" | "s_cmp_lg_u32" | "s_cmp_lg_i32") => {
            let (x, k) = reg_const(ins.ssrc0(), ins.ssrc1())?;
            Some((x, u32::MAX, k, name.starts_with("s_cmp_eq")))
        }
        (Enc::Sop2, "s_and_b32") => {
            let (x, k) = reg_const(ins.ssrc0(), ins.ssrc1())?;
            Some((x, k, 0, false))
        }
        (Enc::Sopk, "s_cmpk_eq_u32" | "s_cmpk_lg_u32") => Some((sgpr(ins.sdst())?, u32::MAX, ins.simm16() as u32, name == "s_cmpk_eq_u32")),
        (Enc::Sopk, "s_cmpk_eq_i32" | "s_cmpk_lg_i32") => Some((sgpr(ins.sdst())?, u32::MAX, ins.simm16() as i16 as i32 as u32, name == "s_cmpk_eq_i32")),
        _ => None,
    }
}

/// The dwords a scalar memory instruction writes from its `sdst` (2 for those that are not loads,
/// as `s_memtime`).
fn smem_dwords(name: &str) -> u16 {
    if name.ends_with("dwordx16") {
        16
    } else if name.ends_with("dwordx8") {
        8
    } else if name.ends_with("dwordx4") {
        4
    } else if name.ends_with("dwordx2") {
        2
    } else if name.ends_with("dword") {
        1
    } else {
        2
    }
}

/// Whether `ins` may write SGPR `x` (an instruction that writes no SGPR may still be counted).
fn may_write(ins: &Inst, x: u16) -> bool {
    let name = ins.base_name().unwrap_or("");
    let pair = |d: u16| x == d || x == d.wrapping_add(1);
    let vcc = x == rdna::OP_VCC_LO || x == rdna::OP_VCC_HI;
    match ins.enc {
        Enc::Sop1 | Enc::Sop2 | Enc::Sopk => !(name.starts_with("s_waitcnt") || name.starts_with("s_cmpk")) && pair(ins.sdst()),
        Enc::Sopc | Enc::Sopp => false,
        Enc::Smem => {
            let d = ins.sdst();
            x >= d && x < d + smem_dwords(name)
        }
        Enc::Vopc => vcc || ins.sdwa_sdst().is_some_and(pair),
        Enc::Vop2 => vcc,
        Enc::Vop1 => name == "v_readfirstlane_b32" && ins.vdst() == x,
        Enc::Vop3 => ["_co", "cmp", "readlane", "readfirstlane", "div_scale", "mad_u64", "mad_i64"].iter().any(|s| name.contains(s)) && (pair(ins.sdst()) || pair(ins.vdst())),
        Enc::Vop3p | Enc::Vintrp | Enc::Ds | Enc::Mubuf | Enc::Mtbuf | Enc::Mimg | Enc::Exp | Enc::Flat | Enc::Global | Enc::Scratch => false,
    }
}

/// The plan's load (and its dword) that last wrote SGPR `x` among `insts[from..to]`: None where
/// another instruction may write it after that load, or no load there does.
fn load_of(insts: &[Inst], from: usize, to: usize, x: u16, plan: &Plan) -> Option<(u32, u32)> {
    for ins in insts[from..to].iter().rev() {
        let name = ins.base_name().unwrap_or("");
        if ins.enc == Enc::Smem && name.starts_with("s_load_dword") {
            let d = ins.sdst();
            if x >= d && x < d + smem_dwords(name) {
                let k = *plan.inst_load.get(&ins.pc)?;
                return Some((k as u32, (x - d) as u32));
            }
            continue;
        }
        if may_write(ins, x) {
            return None;
        }
    }
    None
}

/// Per resource of `plan`: the guards all of its image instructions lie under (empty for one with
/// none, and for every resource that is not an image).
pub fn image_guards(insts: &[Inst], plan: &Plan) -> Vec<Vec<Guard>> {
    let mut out = vec![Vec::new(); plan.resources.len()];
    let n = insts.len();
    if n == 0 || !plan.resources.iter().any(|r| r.kind == ResKind::Image) {
        return out;
    }
    // (Indirect jumps and calls: the graph below would miss their edges.)
    if insts.iter().any(|i| i.name().is_some_and(|m| m.starts_with("s_setpc") || m.starts_with("s_swappc") || m.starts_with("s_call") || m.starts_with("s_rfe") || m.contains("join") || m.contains("fork"))) {
        return out;
    }
    // The basic blocks, as the analysis makes them.
    let index: HashMap<u32, usize> = insts.iter().enumerate().map(|(i, ins)| (ins.pc, i)).collect();
    let mut starts = BTreeSet::new();
    starts.insert(0usize);
    for (i, ins) in insts.iter().enumerate() {
        if let Some(t) = ins.branch_target() {
            let Some(&j) = index.get(&t) else { return out };
            starts.insert(j);
            if i + 1 < n {
                starts.insert(i + 1);
            }
        }
        if ins.is_endpgm() && i + 1 < n {
            starts.insert(i + 1);
        }
    }
    let starts: Vec<usize> = starts.into_iter().collect();
    let nb = starts.len();
    let block_at: HashMap<usize, usize> = starts.iter().enumerate().map(|(b, &s)| (s, b)).collect();
    let end = |b: usize| starts.get(b + 1).copied().unwrap_or(n);
    let succ: Vec<Vec<usize>> = (0..nb)
        .map(|b| {
            let e = end(b);
            let last = &insts[e - 1];
            let mut v = Vec::new();
            if last.is_endpgm() {
                return v;
            }
            match last.branch_target() {
                Some(t) => {
                    v.push(block_at[&index[&t]]);
                    if last.name() != Some("s_branch") && e < n {
                        v.push(block_at[&e]);
                    }
                }
                None if e < n => v.push(b + 1),
                None => {}
            }
            v
        })
        .collect();
    // The blocks reachable from the entry in reverse postorder, their predecessors and immediate
    // dominators (Cooper, Harvey and Kennedy's iteration).
    let mut post = Vec::with_capacity(nb);
    let mut seen = vec![false; nb];
    let mut stack = vec![(0usize, 0usize)];
    seen[0] = true;
    while let Some(top) = stack.last_mut() {
        let b = top.0;
        if let Some(&s) = succ[b].get(top.1) {
            top.1 += 1;
            if !seen[s] {
                seen[s] = true;
                stack.push((s, 0));
            }
        } else {
            post.push(b);
            stack.pop();
        }
    }
    let rpo: Vec<usize> = post.iter().rev().copied().collect();
    let mut order = vec![usize::MAX; nb];
    for (k, &b) in rpo.iter().enumerate() {
        order[b] = k;
    }
    let mut preds = vec![Vec::new(); nb];
    for &b in &rpo {
        for &s in &succ[b] {
            preds[s].push(b);
        }
    }
    const NONE: usize = usize::MAX;
    let mut idom = vec![NONE; nb];
    idom[0] = 0;
    loop {
        let mut changed = false;
        for &b in rpo.iter().skip(1) {
            let mut new = NONE;
            for &p in &preds[b] {
                if idom[p] == NONE {
                    continue;
                }
                new = if new == NONE {
                    p
                } else {
                    let (mut x, mut y) = (p, new);
                    while x != y {
                        while order[x] > order[y] {
                            x = idom[x];
                        }
                        while order[y] > order[x] {
                            y = idom[y];
                        }
                    }
                    x
                };
            }
            if new != NONE && idom[b] != new {
                idom[b] = new;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    // The blocks a scalar branch on a loaded word leads to with no other way in: the test that
    // holds there.
    let mut guard_at: Vec<Option<Guard>> = vec![None; nb];
    for &b in &rpo {
        let e = end(b);
        let last = &insts[e - 1];
        let scc1 = match last.name() {
            Some("s_cbranch_scc0") => false,
            Some("s_cbranch_scc1") => true,
            _ => continue,
        };
        if e >= n {
            continue;
        }
        let Some(t) = last.branch_target().map(|t| block_at[&index[&t]]) else { continue };
        let f = block_at[&e];
        if t == f {
            continue;
        }
        // (The test: the last scalar ALU instruction before the branch, waits aside.)
        let Some(ci) = (starts[b]..e - 1).rev().find(|&j| matches!(insts[j].enc, Enc::Sop1 | Enc::Sop2 | Enc::Sopc | Enc::Sopk) && !insts[j].base_name().is_some_and(|m| m.starts_with("s_waitcnt"))) else { continue };
        let Some((x, mask, value, eq)) = test_of(&insts[ci]) else { continue };
        let Some((load, dword)) = load_of(insts, starts[b], ci, x, plan) else { continue };
        let g = Guard { load, dword, mask, value, eq };
        let (on_t, on_f) = if scc1 { (g, g.not()) } else { (g.not(), g) };
        for (s, cond) in [(t, on_t), (f, on_f)] {
            if s != 0 && s != b && preds[s].len() == 1 {
                guard_at[s] = Some(cond);
            }
        }
    }
    if guard_at.iter().all(|g| g.is_none()) {
        return out;
    }
    // Each image instruction's guards: those of the blocks that dominate its own; a resource's,
    // those all of its instructions share.
    let mut block_of = vec![0usize; n];
    for b in 0..nb {
        block_of[starts[b]..end(b)].fill(b);
    }
    let mut acc: Vec<Option<Vec<Guard>>> = vec![None; plan.resources.len()];
    for (j, ins) in insts.iter().enumerate() {
        if ins.enc != Enc::Mimg {
            continue;
        }
        let Some(&(ri, _)) = plan.inst_res.get(&ins.pc) else { continue };
        if plan.resources[ri].kind != ResKind::Image {
            continue;
        }
        let mut b = block_of[j];
        if idom[b] == NONE {
            continue;
        }
        let mut gs = Vec::new();
        loop {
            if let Some(g) = guard_at[b] {
                gs.push(g);
            }
            if b == 0 {
                break;
            }
            b = idom[b];
        }
        acc[ri] = Some(match acc[ri].take() {
            None => gs,
            Some(prev) => prev.into_iter().filter(|g| gs.contains(g)).collect(),
        });
    }
    for (o, a) in out.iter_mut().zip(acc) {
        *o = a.unwrap_or_default();
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A program's code from its words.
    fn code(words: &[u32]) -> Vec<Inst> {
        rdna::decode_program(words).expect("decode")
    }

    #[test]
    fn guard_holds_as_its_test() {
        let bit = Guard { load: 0, dword: 0, mask: 1 << 10, value: 0, eq: false };
        assert!(bit.holds(0x400) && !bit.holds(0x3FF));
        assert!(!bit.not().holds(0x400) && bit.not().holds(0));
        let eq = Guard { load: 0, dword: 0, mask: u32::MAX, value: 7, eq: true };
        assert!(eq.holds(7) && !eq.holds(6));
    }

    #[test]
    fn no_guards_without_images() {
        // s_endpgm alone.
        let insts = code(&[0xBF81_0000]);
        assert!(image_guards(&insts, &Plan::default()).is_empty());
    }
}
