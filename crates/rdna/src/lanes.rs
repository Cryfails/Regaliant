//! Per-lane facts under the EXEC mask: which lanes run an instruction, and the values a vector register holds in them.
//!
//! A global load adds a per-lane 32-bit VGPR offset to its SGPR base (RDNA2 ISA, "Flat, Global and Scratch Microcode
//! Formats": "Use the SGPR to provide a base address; the VGPR provides a 32-bit offset per lane"), so how many bytes of the
//! base it can reach follows from the largest value that VGPR holds in a lane that executes the load. A lane that does not
//! execute it does not matter ("A thread only writes a result if the associated bit in the EXEC mask is set to 1"; RDNA2 ISA,
//! 3.9: "V_CMP_* VCC[n] = EXEC[n] & (test passed for thread[n])"), so the values are kept per set of lanes.
//!
//! A set of lanes (`Set`) is a union of cubes over atoms (a boolean function in disjunctive form, kept reduced). Atom
//! `ENTRY_ATOM` is the EXEC the wave started with (the lanes the hardware launched), every compare that runs makes an atom of
//! its own (its per-lane result), and every write to EXEC (or another mask register) that is not followed makes a fresh atom:
//! an unknown set of lanes, which is a sound stand-in for what the write produced. The number of atoms is not capped; a set
//! that would need more than `MAX_CUBES` cubes is not built (its user keeps nothing), and a question over several sets (is
//! this set inside that one?) is answered by a truth table over the atoms they name (at most `MAX_ATOMS`; more is "not
//! proven"). An atom stands for the result of the most recent execution of its instruction: running it again frees the old
//! one (everything that said something about it is dropped or widened), and a loop's back edge frees every atom made inside
//! the loop.
//!
//! `imp` holds the atom assignments that cannot occur (an `s_cbranch_execz` that is taken says EXEC is zero in every
//! lane, so assignments with EXEC set cannot occur on that edge); it is kept as the union of what is excluded, so adding an
//! exclusion never needs a complement. A piece says: in the lanes of `mask` (that can occur) VGPR `reg` holds a value in `lo..=hi`. A lane that no piece covers is unknown. Nothing is guessed: what is not
//! followed is unknown.

use crate::{Enc, Ext, Inst, OP_EXEC_LO, OP_VCC_LO, OP_VGPR0};
use std::cell::Cell;
use std::rc::Rc;

mod taint;
pub(crate) use taint::{FetchForm, TaintOut, TaintReq};
use taint::TPiece;

/// What a dispatch's launch gives the entry state of a compute program (RDNA2 ISA 3.12.2, "Compute shaders have up to 3 VGPRs
/// initialized as well: VGPR0 = thread ID in group, X dimension; VGPR1 = ... Y; VGPR2 = ... Z"). `tid_max[k]` is the largest thread
/// id the launch gives axis `k` (its group size minus one), None where the axis is not initialised or not known.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Seeds {
    pub tid_max: [Option<u32>; 3],
    /// The generated hull pass of a tessellation draw (`translate::tess`, `Spec` with `RSRC2_HULL`): `Some(n)` says the SGPR data's words
    /// are the hardware's front-end wave state (AMD RDNA 2 ISA 3.12.2, "Front End Shader (LS+HS)"), of which only s0 and s1 (the user
    /// data address) and the HS shader's `n` user data registers from s8 are values the game's registers give; s2 to s7 and the
    /// scalars after the user data are the engine's own per-group values and hold nothing a plan may take as known.
    pub hull_user: Option<u8>,
    /// The SGPRs that hold a tessellation ring's base as the wave starts (`translate::tess`; AMD RDNA 2 ISA 3.12.2: the hull wave's s2 "Off-chip LDS
    /// base" and s4 "TF buffer base", the domain wave's s4 "Off-chip LDS base"): [off-chip, factor]. The analysis follows a buffer access whose
    /// SOFFSET is one of them unchanged as an access of the engine's ring (`Plan::rings`).
    pub rings: [Option<u16>; 2],
    /// A VGPR the stage's front end fills in every lane that runs, with a value in `0..=max` (`(register, max)`). The tessellation evaluation
    /// stage's v7 is the patch's index in its thread group (AMD RDNA 2 ISA 3.12.2, "Primitive Shader (GS)" VGPR table; the engine's own control stage
    /// computes it as `PrimitiveId % patches`, `translate::tess`), so it is below the draw's patches per group.
    pub front_vgpr: Option<(u16, u32)>,
}

impl Seeds {
    /// What a compute dispatch's own registers give: `num_thread` the COMPUTE_NUM_THREAD_X/Y/Z words, `rsrc2` COMPUTE_PGM_RSRC2.
    /// A word above 16 bits is a partial group (no ids are claimed). Axis `k` is initialised when `k <= TIDIG_COMP_CNT` (RSRC2 bits
    /// 12:11; AMD, LLVM AMDGPUUsage, compute_pgm_rsrc2 `ENABLE_VGPR_WORKITEM_ID`, bits 12:11, "set up COMPUTE_PGM_RSRC2.TIDIG_CMP_CNT":
    /// 0 `SYSTEM_VGPR_WORKITEM_ID_X`, 1 `SYSTEM_VGPR_WORKITEM_ID_X_Y`, 2 `SYSTEM_VGPR_WORKITEM_ID_X_Y_Z`); a value above 2 is not
    /// defined by that table, so only X (always initialised, RDNA2 ISA 3.12.2) is claimed. The ids of an axis of `n` threads are
    /// `0..n`.
    pub fn of_launch(num_thread: [u32; 3], rsrc2: u32) -> Seeds {
        if num_thread.iter().any(|&w| w >> 16 != 0) {
            return Seeds::default();
        }
        let comps = (rsrc2 >> 11) & 3;
        let axes = if comps <= 2 { comps as usize + 1 } else { 1 };
        let mut tid_max = [None; 3];
        for k in 0..axes {
            let n = num_thread[k] & 0xFFFF;
            if n >= 1 {
                tid_max[k] = Some(n - 1);
            }
        }
        Seeds { tid_max, hull_user: None, rings: [None; 2], front_vgpr: None }
    }
}

/// Atoms one truth table may name.
const MAX_ATOMS: usize = 14;
/// Pieces one register keeps, and all registers together.
const MAX_REG_PIECES: usize = 24;
const MAX_PIECES: usize = 512;
/// Truth-table words one analysis may spend: a program that needs more keeps no lane facts for the rest of the run.
pub(crate) const BUDGET: u64 = 60_000_000;

const ENTRY_ATOM: u32 = u32::MAX;
const K_CMP: u32 = 0;
const K_UNKNOWN: u32 = 1;
const K_JOIN: u32 = 2;
const K_SCC: u32 = 3;

fn atom_id(pc: u32, kind: u32) -> u32 {
    (pc / 4) * 4 + kind
}

/// One conjunction of atoms (`true`: the atom, `false`: its negation), sorted by atom, no atom twice.
type Cube = Vec<(u32, bool)>;

/// Cubes of one set and literals of all of them a set may hold: a set that would be larger is not built (its user keeps
/// nothing, which is always sound).
const MAX_CUBES: usize = 48;
const MAX_LITS: usize = 400;

/// A set of lanes: a union of cubes, kept reduced (no cube inside another, two cubes that differ in one literal merged), so
/// the sets this analysis builds from a few nested conditions stay small and an empty set is the one with no cube.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct Set(Rc<Vec<Cube>>);

fn cube_and(a: &Cube, b: &Cube) -> Option<Cube> {
    let mut out = Vec::with_capacity(a.len() + b.len());
    let (mut i, mut j) = (0, 0);
    while i < a.len() || j < b.len() {
        match (a.get(i), b.get(j)) {
            (Some(x), Some(y)) if x.0 == y.0 => {
                if x.1 != y.1 {
                    return None;
                }
                out.push(*x);
                i += 1;
                j += 1;
            }
            (Some(x), Some(y)) if x.0 < y.0 => {
                out.push(*x);
                i += 1;
            }
            (Some(_), Some(y)) => {
                out.push(*y);
                j += 1;
            }
            (Some(x), None) => {
                out.push(*x);
                i += 1;
            }
            (None, Some(y)) => {
                out.push(*y);
                j += 1;
            }
            (None, None) => break,
        }
    }
    Some(out)
}

/// Whether every literal of `small` is in `big` (the cube `big` lies inside the cube `small`).
fn cube_within(big: &Cube, small: &Cube) -> bool {
    let mut rest = big.as_slice();
    for (i, literal) in small.iter().enumerate() {
        while rest.first().is_some_and(|x| x.0 < literal.0) {
            rest = &rest[1..];
        }
        if rest.len() < small.len() - i || rest[0] != *literal {
            return false;
        }
        rest = &rest[1..];
    }
    true
}

fn reduce(mut cubes: Vec<Cube>) -> Option<Set> {
    loop {
        cubes.sort();
        cubes.dedup();
        // After deduplication a cube inside another has strictly more literals.
        let mut keep = vec![true; cubes.len()];
        for i in 0..cubes.len() {
            if !keep[i] {
                continue;
            }
            for j in 0..cubes.len() {
                if cubes[i].len() < cubes[j].len() && keep[j] && cube_within(&cubes[j], &cubes[i]) {
                    keep[j] = false;
                }
            }
        }
        let mut k = keep.into_iter();
        cubes.retain(|_| k.next().unwrap_or(true));
        // Removing cubes preserves sorted order and cannot create new pairs. Only a merge needs another pass.
        let mut changed = false;
        // Two cubes that differ only in one atom's polarity are the cube without it.
        'merge: for i in 0..cubes.len() {
            for j in i + 1..cubes.len() {
                if cubes[i].len() == cubes[j].len() {
                    let mut diff = (0..cubes[i].len()).filter(|&k| cubes[i][k] != cubes[j][k]);
                    if let (Some(k), None) = (diff.next(), diff.next()) {
                        if cubes[i][k].0 == cubes[j][k].0 {
                            cubes.remove(j);
                            cubes[i].remove(k);
                            changed = true;
                            break 'merge;
                        }
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }
    (cubes.len() <= MAX_CUBES && cubes.iter().map(|c| c.len() + 1).sum::<usize>() <= MAX_LITS).then(|| Set(Rc::new(cubes)))
}

impl Set {
    fn full() -> Set {
        Set(Rc::new(vec![Vec::new()]))
    }
    fn empty() -> Set {
        Set(Rc::new(Vec::new()))
    }
    fn atom(i: u32) -> Set {
        Set(Rc::new(vec![vec![(i, true)]]))
    }
    fn is_full(&self) -> bool {
        self.0.first().is_some_and(|c| c.is_empty())
    }
    fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
    /// The size the caps are counted in.
    fn size(&self) -> usize {
        self.0.iter().map(|c| c.len() + 1).sum()
    }
    fn not(&self) -> Option<Set> {
        let mut acc = Set::full();
        for c in self.0.iter() {
            // not (l1 & l2 & ..) = !l1 | !l2 | ..; an empty cube (everything) has the empty set as its complement.
            let neg = reduce(c.iter().map(|&(i, v)| vec![(i, !v)]).collect())?;
            acc = acc.and(&neg)?;
        }
        Some(acc)
    }
    fn and(&self, o: &Set) -> Option<Set> {
        if self.is_empty() || o.is_empty() {
            return Some(Set::empty());
        }
        if self.is_full() || self == o {
            return Some(o.clone());
        }
        if o.is_full() {
            return Some(self.clone());
        }
        let mut out = Vec::new();
        for a in self.0.iter() {
            for b in o.0.iter() {
                if let Some(c) = cube_and(a, b) {
                    out.push(c);
                }
            }
            if out.len() > 4 * MAX_CUBES {
                return None;
            }
        }
        reduce(out)
    }
    fn or(&self, o: &Set) -> Option<Set> {
        if self.is_full() || o.is_full() {
            return Some(Set::full());
        }
        if self.is_empty() || self == o {
            return Some(o.clone());
        }
        if o.is_empty() {
            return Some(self.clone());
        }
        reduce(self.0.iter().chain(o.0.iter()).cloned().collect())
    }
    fn mentions(&self, id: u32) -> bool {
        self.0.iter().any(|c| c.binary_search_by_key(&id, |x| x.0).is_ok())
    }
    fn collect(&self, out: &mut Vec<u32>) {
        out.extend(self.0.iter().flat_map(|c| c.iter().map(|l| l.0)));
    }
    /// The set with atom `id` replaced by the constant `v`.
    fn subst(&self, id: u32, v: bool) -> Option<Set> {
        if !self.mentions(id) {
            return Some(self.clone());
        }
        let mut out = Vec::with_capacity(self.0.len());
        for c in self.0.iter() {
            match c.binary_search_by_key(&id, |x| x.0) {
                Ok(k) if c[k].1 != v => {}
                Ok(k) => {
                    let mut c = c.clone();
                    c.remove(k);
                    out.push(c);
                }
                Err(_) => out.push(c.clone()),
            }
        }
        reduce(out)
    }
}

/// Truth of atom `j` (of the sorted atoms of a table) in word `w`: bit `b` of the word is atom assignment `64 * w + b`.
const ATOM_TT: [u64; 6] = [0xAAAA_AAAA_AAAA_AAAA, 0xCCCC_CCCC_CCCC_CCCC, 0xF0F0_F0F0_F0F0_F0F0, 0xFF00_FF00_FF00_FF00, 0xFFFF_0000_FFFF_0000, 0xFFFF_FFFF_0000_0000];

/// Truth tables of sets over the atoms they name.
struct Tables {
    atoms: Vec<u32>,
    words: usize,
    /// Valid bits of the only word of a table of fewer than 6 atoms.
    valid: u64,
}

impl Tables {
    fn new(sets: &[&Set]) -> Option<Tables> {
        let mut atoms = Vec::new();
        for s in sets {
            s.collect(&mut atoms);
        }
        atoms.sort_unstable();
        atoms.dedup();
        if atoms.len() > MAX_ATOMS {
            return None;
        }
        let bits = 1usize << atoms.len();
        let valid = if bits >= 64 { !0 } else { (1u64 << bits) - 1 };
        Some(Tables { atoms, words: bits.div_ceil(64).max(1), valid })
    }
    fn mask(&self, _w: usize) -> u64 {
        if self.words == 1 { self.valid } else { !0 }
    }
    fn eval(&self, s: &Set) -> Vec<u64> {
        let mut out = vec![0u64; self.words];
        for c in s.0.iter() {
            let mut t = vec![!0u64; self.words];
            for &(i, v) in c {
                let j = self.atoms.binary_search(&i).unwrap_or(0);
                for (w, x) in t.iter_mut().enumerate() {
                    let a = if j < 6 { ATOM_TT[j] } else if (w >> (j - 6)) & 1 == 1 { !0 } else { 0 };
                    *x &= if v { a } else { !a };
                }
            }
            for (o, x) in out.iter_mut().zip(t) {
                *o |= x;
            }
        }
        out
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Piece {
    reg: u16,
    mask: Set,
    lo: u32,
    hi: u32,
    tz: u8,
}

fn int_order<T: Ord + Copy>(name: &str, a: T, b: T, c: T) -> T {
    match name {
        "v_min_u32" | "v_min_i32" => a.min(b),
        "v_max_u32" | "v_max_i32" => a.max(b),
        "v_min3_u32" | "v_min3_i32" => a.min(b).min(c),
        "v_max3_u32" | "v_max3_i32" => a.max(b).max(c),
        "v_med3_u32" | "v_med3_i32" => a.min(b).max(a.max(b).min(c)),
        _ => unreachable!("integer order statistic"),
    }
}

#[derive(Clone)]
pub(crate) struct Lanes {
    /// Nothing is tracked unless the program has a global access whose address a lane range can bound.
    on: bool,
    wave32: bool,
    /// The mask SGPR `r` holds. Wave64: a pair is held at its even register; wave32: one register.
    masks: Vec<Option<Set>>,
    /// Atom assignments that cannot occur in any lane.
    imp: Set,
    pieces: Vec<Piece>,
    budget: Rc<Cell<u64>>,
    /// VGPRs whose values can reach a global access address (`relevant_vgprs`): the only ones given pieces.
    live: Rc<Vec<bool>>,
    /// The fetched-bit run (`taint.rs`): what it seeds, the taint pieces and where the sinks add their bits.
    taint: Option<Rc<TaintReq>>,
    tp: Vec<TPiece>,
    out: Rc<std::cell::RefCell<TaintOut>>,
    /// Whether the sinks record now (the final pass of the analysis only).
    collect: bool,
}

/// The unsigned interval hull of the values of `r` (an unsigned interval) that satisfy `value REL other` (`holds`) or its
/// negation, where `rel` is 0 equal, 1 not equal, 2 greater, 3 greater or equal, 4 less, 5 less or equal (RDNA2 ISA, VOPC
/// V_CMP_{EQ,NE,GT,GE,LT,LE}_{I32,U32}). None: no value satisfies it.
pub(crate) fn refine_range(r: (u32, u32), other: (u32, u32), signed: bool, rel: u8, holds: bool) -> Option<(u32, u32)> {
    let rel = if holds { rel } else { [1, 0, 5, 4, 3, 2][usize::from(rel)] };
    let sign = 1u32 << 31;
    let domain = if signed { (i64::from(i32::MIN), i64::from(i32::MAX)) } else { (0, i64::from(u32::MAX)) };
    let ordered = |x: u32| if signed { i64::from(x as i32) } else { i64::from(x) };
    let (x, y) = if signed && other.0 < sign && other.1 >= sign { domain } else { (ordered(other.0), ordered(other.1)) };
    let halves = if signed { [(r.0, r.1.min(sign - 1)), (r.0.max(sign), r.1)] } else { [r, (1, 0)] };
    let mut result: Option<(u32, u32)> = None;
    for (l, h) in halves {
        if l > h {
            continue;
        }
        let (mut l, mut h) = (ordered(l), ordered(h));
        match rel {
            0 => {
                l = l.max(x);
                h = h.min(y);
            }
            1 => {
                if x == y {
                    if l == x {
                        l += 1;
                    }
                    if h == x {
                        h -= 1;
                    }
                }
            }
            2 => l = l.max(x + 1),
            3 => l = l.max(x),
            4 => h = h.min(y - 1),
            5 => h = h.min(y),
            _ => return None,
        }
        if l <= h {
            let (l, h) = (l as u32, h as u32);
            result = Some(result.map_or((l, h), |(a, b)| (a.min(l), b.max(h))));
        }
    }
    result
}

/// Source operand `i` of a vector instruction in the numbering of `Inst::src` (256 and up: a VGPR; below: an SGPR or an inline
/// constant). An SDWA instruction whose selects take whole dwords and that has no modifiers is the plain instruction (RDNA2 ISA,
/// 13.3.7 SDWA and 13.3.8 SDWAB: SRC0 is [7:0] of the SDWA dword and S0 [23] says whether it is a VGPR or an SGPR (or an inline
/// constant, the scalar operand encoding of the ISA's source table); S1 [31] says the same for the VOP2/VOPC VSRC1 field; the
/// selects are DST_SEL [10:8], SRC0_SEL [18:16], SRC1_SEL [26:24] with 6 = data[31:0]; DST_U [12:11], CLMP [13], OMOD [15:14] of
/// a VOP1/VOP2 and SEXT, NEG and ABS of both sources must be clear). None: an operand not followed (DPP, a sub-dword select, a
/// modifier).
pub(crate) fn operand_code(ins: &Inst, i: usize) -> Option<u16> {
    match ins.ext {
        Ext::None => Some(ins.src(i)),
        Ext::Sdwa(d) if matches!(ins.enc, Enc::Vop1 | Enc::Vop2 | Enc::Vopc) => {
            let dst_ok = ins.enc == Enc::Vopc || (crate::bits(d, 8, 3) == 6 && crate::bits(d, 13, 3) == 0 && crate::bits(d, 14, 2) == 0);
            let src_ok = crate::bits(d, 16, 3) == 6 && crate::bits(d, 19, 3) == 0 && crate::bits(d, 24, 3) == 6 && crate::bits(d, 27, 3) == 0 && crate::bits(d, 29, 1) == 0;
            if !dst_ok || !src_ok {
                return None;
            }
            match i {
                0 => Some(if crate::bits(d, 23, 1) != 0 { crate::bits(d, 0, 8) as u16 } else { OP_VGPR0 + crate::bits(d, 0, 8) as u16 }),
                1 if ins.enc != Enc::Vop1 => {
                    let raw = crate::bits(ins.w0, 9, 8) as u16;
                    Some(if crate::bits(d, 31, 1) != 0 { raw } else { OP_VGPR0 + raw })
                }
                _ => None,
            }
        }
        _ => None,
    }
}

/// `operand_code` for an SDWA instruction that selects a byte or a word of a source (RDNA2 ISA, 13.3.7 SDWA: SRC0_SEL [18:16] and SRC1_SEL [26:24]:
/// 0 to 3 BYTE_0 to BYTE_3, 4 WORD_0, 5 WORD_1, 6 DWORD; "SEXT" [19] and [27] sign-extend the selection, so it is not followed): the operand's code and
/// the select. The destination select, the clamp and the output modifier must be as `operand_code` asks, and no source has a modifier.
pub(crate) fn operand_code_selected(ins: &Inst, i: usize) -> Option<(u16, u32)> {
    let Ext::Sdwa(d) = ins.ext else { return operand_code(ins, i).map(|op| (op, 6)) };
    if !matches!(ins.enc, Enc::Vop1 | Enc::Vop2 | Enc::Vopc) {
        return None;
    }
    let dst_ok = ins.enc == Enc::Vopc || (crate::bits(d, 8, 3) == 6 && crate::bits(d, 13, 3) == 0 && crate::bits(d, 14, 2) == 0);
    let two = ins.enc != Enc::Vop1;
    let mods_ok = crate::bits(d, 19, 3) == 0 && (!two || crate::bits(d, 27, 3) == 0);
    let (sel0, sel1) = (crate::bits(d, 16, 3), crate::bits(d, 24, 3));
    if !dst_ok || !mods_ok || sel0 > 6 || (two && sel1 > 6) {
        return None;
    }
    match i {
        0 => Some((if crate::bits(d, 23, 1) != 0 { crate::bits(d, 0, 8) as u16 } else { OP_VGPR0 + crate::bits(d, 0, 8) as u16 }, sel0)),
        1 if two => {
            let raw = crate::bits(ins.w0, 9, 8) as u16;
            Some((if crate::bits(d, 31, 1) != 0 { raw } else { OP_VGPR0 + raw }, sel1))
        }
        _ => None,
    }
}

/// The interval of the values a select (`operand_code_selected`) takes of a source holding `(lo, hi)`: zero-extended, so a byte is below 2^8 and a word
/// below 2^16; a source already below the selected field's top is unchanged for the lowest byte and word, and 0 for a higher one.
fn select_range((lo, hi): (u32, u32), sel: u32) -> (u32, u32) {
    let (shift, mask) = match sel {
        0..=3 => (8 * sel, 0xFF),
        4 | 5 => (16 * (sel - 4), 0xFFFF),
        _ => return (lo, hi),
    };
    if shift > 0 && hi >> shift == 0 {
        (0, 0)
    } else if shift == 0 && hi <= mask {
        (lo, hi)
    } else {
        (0, mask)
    }
}

/// The VGPR dwords an LDS (DS) instruction writes from `vdst` (RDNA 2 ISA, section 12.12 and 13.9, DS: `DS_WRITE_*` is `DS[ADDR] = DATA` with no result, `DS_READ2_B32`
/// and `DS_READ2ST64_B32` return two dwords and the `_B64` forms four, `DS_READ_B64`, `_B96` and `_B128` two, three and four, every other read one, an atomic
/// with a return (`_RTN_`) one dword or, for a 64-bit type, two, `DS_WRXCHG2*_RTN` two dwords or, for `_B64`, four). Any other instruction is taken to write
/// four, which leaves no fact about a register it could write.
fn ds_dst_dwords(name: &str) -> u16 {
    if name.starts_with("ds_write") {
        return 0;
    }
    if name.contains("wrxchg2") {
        return if name.ends_with("b64") { 4 } else { 2 };
    }
    if name.starts_with("ds_read2") {
        return if name.ends_with("b64") { 4 } else { 2 };
    }
    match name {
        "ds_read_b64" => return 2,
        "ds_read_b96" => return 3,
        "ds_read_b128" => return 4,
        _ => {}
    }
    if name.starts_with("ds_read") {
        return 1;
    }
    if name.contains("_rtn_") {
        return if name.ends_with("64") { 2 } else { 1 };
    }
    4
}

fn next_mask(hi: u32) -> u32 {
    if hi == 0 { 0 } else { u32::MAX >> hi.leading_zeros() }
}

/// Dwords a VALU instruction can write at `vdst` (over-approximated: 64-bit results two, v_mqsad_u32_u8 four).
fn valu_dwords(name: &str) -> u16 {
    if name.contains("mqsad_u32") {
        4
    } else if name.contains("64") || name.contains("qsad_pk") {
        2
    } else {
        1
    }
}

fn flat_dwords(name: &str) -> u16 {
    if name.ends_with("x4") {
        4
    } else if name.ends_with("x3") {
        3
    } else if name.ends_with("x2") {
        2
    } else {
        1
    }
}

/// SALU ops whose destination is a 64-bit register pair.
fn writes_pair(name: &str) -> bool {
    name.ends_with("_b64") || name.ends_with("_u64") || name.ends_with("_i64") || name == "s_getpc_b64" || name == "s_swappc_b64"
}

/// The mask combiner named by an `s_<op>_b64`/`_b32` instruction or the stem of a saveexec form (RDNA2 ISA, SOP2 and SOP1:
/// ANDN2 is `S0 & ~S1`, ORN2 is `S0 | ~S1`; saveexec: ANDN2 `EXEC = S0 & ~EXEC`, ORN2 `EXEC = S0 | ~EXEC`, ANDN1
/// `EXEC = ~S0 & EXEC`, ORN1 `EXEC = ~S0 | EXEC`). `a` is S0 and `b` is S1 (EXEC for a saveexec).
fn combine(op: &str, a: &Set, b: &Set) -> Option<Set> {
    match op {
        "and" => a.and(b),
        "or" => a.or(b),
        "xor" => a.and(&b.not()?)?.or(&a.not()?.and(b)?),
        "andn2" => a.and(&b.not()?),
        "orn2" => a.or(&b.not()?),
        "andn1" => a.not()?.and(b),
        "orn1" => a.not()?.or(b),
        "nand" => a.and(b)?.not(),
        "nor" => a.or(b)?.not(),
        "xnor" => a.and(&b.not()?)?.or(&a.not()?.and(b)?)?.not(),
        _ => None,
    }
}

impl Lanes {
    /// `live`: the VGPRs worth tracking (None: the program has no global access, so nothing is tracked).
    pub(crate) fn new(live: Option<Vec<bool>>, wave32: bool, seeds: &Seeds, taint: Option<Rc<TaintReq>>) -> Lanes {
        let mut masks = vec![None; 128];
        masks[OP_EXEC_LO as usize] = Some(Set::atom(ENTRY_ATOM));
        let mut l = Lanes {
            on: live.is_some() || taint.is_some(),
            wave32,
            masks,
            imp: Set::empty(),
            pieces: Vec::new(),
            budget: Rc::new(Cell::new(BUDGET)),
            live: Rc::new(live.unwrap_or_default()),
            taint,
            tp: Vec::new(),
            out: Rc::new(std::cell::RefCell::new(TaintOut::default())),
            collect: false,
        };
        // The thread ids of the launch: in every lane that runs, VGPR `k` holds a value of `0..=tid_max[k]`. The piece covers every lane,
        // not only the lanes EXEC started with. The native translation makes one invocation per thread of the group and cuts the
        // guest's thread ids from the invocation's index (`T::identity`; Vulkan spec, built-in variables, LocalInvocationId: "Each
        // component ranges from zero through to the size of the workgroup in that dimension minus one"), so a lane that has no thread
        // has no invocation and executes nothing, and every lane that does run has ids in range, whatever mask the program's own
        // writes give EXEC (`s_bfm_b64 exec_lo, 10, 0`, a mask built from SGPRs). Without a launch there is no piece at all.
        // (A hull pass's v0 and v1 are the front end's patch id and `rel_ids`, not thread ids: it claims none, and the range of the one it
        // knows: `rel_ids` holds the patch's index in its group in bits 7:0 and the control point in 12:8, so it is below 2^13.)
        if let Some((reg, max)) = seeds.front_vgpr {
            if l.live(reg) {
                l.pieces.push(Piece { reg, mask: Set::full(), lo: 0, hi: max, tz: if max == 0 { 32 } else { 0 } });
            }
        }
        if seeds.hull_user.is_some() {
            if l.live(1) {
                l.pieces.push(Piece { reg: 1, mask: Set::full(), lo: 0, hi: 0x1FFF, tz: 0 });
            }
            return l;
        }
        for (k, max) in seeds.tid_max.iter().enumerate() {
            if let (Some(max), true) = (max, l.live(k as u16)) {
                l.pieces.push(Piece { reg: k as u16, mask: Set::full(), lo: 0, hi: *max, tz: if *max == 0 { 32 } else { 0 } });
            }
        }
        l
    }

    /// The sinks record from now on (the final pass).
    pub(crate) fn set_collect(&mut self, on: bool) {
        self.collect = on;
    }

    /// What the sinks recorded (shared by every clone of this state).
    pub(crate) fn taint_out(&self) -> TaintOut {
        self.out.borrow().clone()
    }

    pub(crate) fn is_on(&self) -> bool {
        self.on
    }

    fn charge(&self, n: u64) -> bool {
        let b = self.budget.get();
        if b < n {
            self.budget.set(0);
            false
        } else {
            self.budget.set(b - n);
            true
        }
    }

    /// Runs `f` on the truth tables of `sets` (None: too many atoms, or the budget is spent).
    fn tt<R>(&self, sets: &[&Set], f: impl FnOnce(&Tables, &[Vec<u64>]) -> R) -> Option<R> {
        let t = Tables::new(sets)?;
        let cost = sets.iter().map(|s| s.size() as u64).sum::<u64>() * t.words as u64 + 1;
        if !self.charge(cost) {
            return None;
        }
        let v: Vec<Vec<u64>> = sets.iter().map(|s| t.eval(s)).collect();
        Some(f(&t, &v))
    }

    fn equivalent(&self, a: &Set, b: &Set) -> bool {
        a == b || self.tt(&[a, b], |t, v| (0..t.words).all(|w| (v[0][w] ^ v[1][w]) & t.mask(w) == 0)).unwrap_or(false)
    }

    fn exec(&self) -> Set {
        self.masks[OP_EXEC_LO as usize].clone().unwrap_or_else(Set::empty)
    }

    /// EXEC is never left unknown: a write that is not followed gives it an atom of its own, an unknown set of lanes.
    fn ensure_exec(&mut self, pc: u32) {
        if self.masks[OP_EXEC_LO as usize].is_none() {
            let id = atom_id(pc, K_UNKNOWN);
            self.free_atom(id);
            self.masks[OP_EXEC_LO as usize] = Some(Set::atom(id));
        }
    }

    /// Everything that says something about atom `id` is dropped (masks, pieces) or widened (the care set).
    fn free_atom(&mut self, id: u32) {
        for m in self.masks.iter_mut() {
            if m.as_ref().is_some_and(|s| s.mentions(id)) {
                *m = None;
            }
        }
        self.pieces.retain(|p| !p.mask.mentions(id));
        self.taint_free_atom(id);
        self.exists_care(id);
    }

    /// The excluded set with atom `id` quantified out: an atom that can take any value in any lane, so an assignment stays
    /// excluded only if it is excluded for both values.
    fn exists_care(&mut self, id: u32) {
        if self.imp.mentions(id) {
            self.imp = match (self.imp.subst(id, false), self.imp.subst(id, true)) {
                (Some(a), Some(b)) => a.and(&b).unwrap_or_else(Set::empty),
                _ => Set::empty(),
            };
        }
    }

    /// Quantifies out of the excluded set every atom that no mask or piece names any more: nothing can ask about it, and what
    /// it said about the others stays as the projection.
    fn prune_care(&mut self) {
        if self.imp.is_empty() {
            return;
        }
        let mut used = Vec::new();
        for m in self.masks.iter().flatten() {
            m.collect(&mut used);
        }
        for p in &self.pieces {
            p.mask.collect(&mut used);
        }
        used.sort_unstable();
        used.dedup();
        let mut cs = Vec::new();
        self.imp.collect(&mut cs);
        cs.sort_unstable();
        cs.dedup();
        for id in cs {
            if used.binary_search(&id).is_err() {
                self.exists_care(id);
            }
        }
    }

    /// Frees every atom made by an instruction in `lo_pc..=hi_pc`: a loop's back edge brings the next iteration, whose atoms are
    /// new tests.
    pub(crate) fn free_range(&mut self, lo_pc: u32, hi_pc: u32) {
        if !self.on {
            return;
        }
        let mut ids = Vec::new();
        for m in self.masks.iter().flatten() {
            m.collect(&mut ids);
        }
        for p in &self.pieces {
            p.mask.collect(&mut ids);
        }
        self.imp.collect(&mut ids);
        ids.sort_unstable();
        ids.dedup();
        for id in ids {
            if id != ENTRY_ATOM && id / 4 >= lo_pc / 4 && id / 4 <= hi_pc / 4 {
                self.free_atom(id);
            }
        }
    }

    /// The registers `lo..lo+n` are written with something not followed: a mask held there is gone.
    fn kill(&mut self, lo: u16, n: u16) {
        for r in lo..lo.saturating_add(n) {
            if r < 128 {
                let k = if self.wave32 { r } else { r & !1 };
                self.masks[k as usize] = None;
            }
        }
    }

    fn set_mask(&mut self, d: u16, m: Option<Set>) {
        if self.wave32 {
            if d < 128 {
                self.masks[d as usize] = m;
            }
        } else if d < 127 && d % 2 == 0 {
            self.masks[d as usize] = m;
            self.masks[d as usize + 1] = None;
        } else {
            self.kill(d, 2);
        }
    }

    /// The mask scalar operand `op` holds (a pair in wave64, a register in wave32, or the constants 0 and -1).
    fn read_mask(&self, op: u16) -> Option<Set> {
        match op {
            128 => Some(Set::empty()),
            193 => Some(Set::full()),
            0..=127 if self.wave32 || op % 2 == 0 => self.masks[op as usize].clone(),
            _ => None,
        }
    }

    /// `care` loses the assignments where `mask` (the register an `s_cbranch_*z` tests) is not zero.
    pub(crate) fn is_zero(&mut self, reg: u16) {
        if !self.on {
            return;
        }
        if let Some(m) = self.read_mask(reg) {
            if let Some(c) = self.imp.or(&m) {
                self.imp = c;
                self.prune_care();
            }
        }
    }

    /// Gives up every range fact (a loop that keeps changing).
    pub(crate) fn widen(&mut self) {
        self.pieces.clear();
        self.imp = Set::empty();
        self.taint_widen();
    }

    fn live(&self, reg: u16) -> bool {
        self.live.get(reg as usize).copied().unwrap_or(false)
    }

    /// VGPRs `lo..lo+n` are written with something not followed, in every lane.
    fn drop_regs(&mut self, lo: u16, n: u16) {
        self.pieces.retain(|p| p.reg < lo || p.reg >= lo.saturating_add(n));
    }

    /// The VGPRs `v_movrels_b32`, `v_swap_b32` and the other relative or swap moves write (RDNA 2 ISA, section 12.8, VOP1): `V_MOVRELS_B32` is
    /// `addr = VGPR address in SRC0; addr += M0.u[31:0]; D.u = VGPR[addr].u`, so only its destination register is written (the indexed one is read);
    /// `V_SWAP_B32` is `tmp = D.u; D.u = S0.u; S0.u = tmp`, so the destination and the VGPR of SRC0 are written. `V_MOVRELD_B32` (`VGPR[addr]` with
    /// `addr` the DST field plus M0), `V_MOVRELSD_B32`, `V_MOVRELSD_2_B32` and `V_SWAPREL_B32` write a register M0 names at run time: no fact about any
    /// VGPR is kept past them. Cost: static, at store build, one retain over the pieces; nothing per frame.
    fn relative_or_swap(&mut self, ins: &Inst, name: &str) {
        match name {
            "v_movrels_b32" => self.drop_regs(ins.vdst(), 1),
            "v_swap_b32" => match operand_code(ins, 0).filter(|&op| op >= OP_VGPR0) {
                Some(src) => {
                    self.drop_regs(ins.vdst(), 1);
                    self.drop_regs(src - OP_VGPR0, 1);
                }
                None => self.pieces.clear(),
            },
            _ => self.pieces.clear(),
        }
    }

    /// The values VGPR `reg` holds in the lanes of `x` that can occur: None when some of them are not covered by a piece.
    fn range_over(&self, reg: u16, x: &Set) -> Option<(u32, u32)> {
        self.range_aligned_over(reg, x).map(|(lo, hi, _)| (lo, hi))
    }

    fn range_aligned_over(&self, reg: u16, x: &Set) -> Option<(u32, u32, u8)> {
        let ps: Vec<&Piece> = self.pieces.iter().filter(|p| p.reg == reg).collect();
        if ps.is_empty() {
            return None;
        }
        let mut sets: Vec<&Set> = vec![x, &self.imp];
        sets.extend(ps.iter().map(|p| &p.mask));
        self.tt(&sets, |t, v| {
            let need: Vec<u64> = (0..t.words).map(|w| v[0][w] & !v[1][w] & t.mask(w)).collect();
            if need.iter().all(|&w| w == 0) {
                return None;
            }
            let mut covered = vec![0u64; t.words];
            let (mut lo, mut hi) = (u32::MAX, 0u32);
            let mut tz = 32;
            for (k, p) in ps.iter().enumerate() {
                if (0..t.words).any(|w| v[2 + k][w] & need[w] != 0) {
                    for w in 0..t.words {
                        covered[w] |= v[2 + k][w];
                    }
                    lo = lo.min(p.lo);
                    hi = hi.max(p.hi);
                    tz = tz.min(p.tz);
                }
            }
            (0..t.words).all(|w| need[w] & !covered[w] == 0).then_some((lo, hi, tz))
        })
        .flatten()
    }

    /// The values VGPR `reg` holds in the lanes that run the instruction now (EXEC).
    pub(crate) fn reg_range(&self, reg: u16) -> Option<(u32, u32)> {
        if !self.on {
            return None;
        }
        self.range_over(reg, &self.exec())
    }

    /// The values `v_readfirstlane_b32` copies from VGPR `reg` (RDNA 2 ISA, VOP1: "Lane# = FindFirst1fromLSB(exec) (Lane# = 0 if exec is
    /// zero)"): one of the values the register holds in the lanes that run it, provided EXEC is not zero. That is proven only where EXEC is
    /// exactly the mask the wave started with (`ENTRY_ATOM`), which holds the wave's valid work-items (RDNA 2 ISA 3.12.1, Table 6: "workitem
    /// valid mask. Indicates which workitems are valid for this wavefront"); a wave is launched for at least one. Any other EXEC may be zero
    /// at run time (lane 0 is then read, whatever it holds), so nothing is claimed.
    pub(crate) fn first_lane_range(&self, reg: u16) -> Option<(u32, u32, u8)> {
        if !self.on || self.exec() != Set::atom(ENTRY_ATOM) {
            return None;
        }
        self.range_aligned_over(reg, &self.exec())
    }

    /// VGPR `reg` is written in the lanes of `x` with a value in `r`; lanes outside `x` keep theirs.
    fn write_range(&mut self, reg: u16, x: &Set, r: Option<(u32, u32)>) {
        self.write_aligned_range(reg, x, r, 0);
    }

    fn write_aligned_range(&mut self, reg: u16, x: &Set, r: Option<(u32, u32)>, tz: u8) {
        if !self.live(reg) {
            return;
        }
        let nx = x.not();
        let mut kept = Vec::with_capacity(self.pieces.len());
        for p in self.pieces.drain(..) {
            if p.reg != reg {
                kept.push(p);
                continue;
            }
            match nx.as_ref().and_then(|n| p.mask.and(n)) {
                Some(m) if !m.is_empty() => kept.push(Piece { mask: m, ..p }),
                _ => {}
            }
        }
        self.pieces = kept;
        if let (Some((lo, hi)), false) = (r, x.is_empty()) {
            let tz = if lo == hi { lo.trailing_zeros() as u8 } else { tz };
            self.pieces.push(Piece { reg, mask: x.clone(), lo, hi, tz });
            if let Some(i) = self.pieces.iter().position(|p| p.reg == reg).filter(|_| self.pieces.iter().filter(|p| p.reg == reg).count() > MAX_REG_PIECES) {
                self.pieces.remove(i);
            }
            if self.pieces.len() > MAX_PIECES {
                self.pieces.remove(0);
            }
        }
    }

    /// The range of source operand `i` of `ins` in the lanes of `x`: a VGPR's pieces, or what the scalar side proved.
    fn operand_range(&self, ins: &Inst, i: usize, x: &Set, sr: &[Option<(u32, u32)>; 3]) -> Option<(u32, u32)> {
        let (op, sel) = operand_code_selected(ins, i)?;
        let range = if op >= OP_VGPR0 {
            self.range_over(op - OP_VGPR0, x)
        } else {
            sr.get(i).copied().flatten()
        };
        // A zero-extended byte or word select is below 2^8 or 2^16 whatever the source holds (RDNA2 ISA 13.3.7: SRC0_SEL 0..=5 BYTE_0..WORD_1,
        // SEXT clear: `operand_code_selected` refuses SEXT); a whole dword (6) of an unknown source stays unknown.
        match range {
            Some(r) => Some(select_range(r, sel)),
            None if sel <= 3 => Some((0, 0xFF)),
            None if sel <= 5 => Some((0, 0xFFFF)),
            None => None,
        }
    }

    /// v_cmp / v_cmpx: "VCC[n] = EXEC[n] & (test passed for thread[n])"; v_cmpx writes the result to EXEC.
    fn compare(&mut self, ins: &Inst, name: &str, sr: &[Option<(u32, u32)>; 3]) {
        let id = atom_id(ins.pc, K_CMP);
        self.free_atom(id);
        self.ensure_exec(ins.pc);
        let e = self.exec();
        let a = Set::atom(id);
        let m = e.and(&a);
        let cmpx = name.starts_with("v_cmpx_");
        let sdst = if ins.enc == Enc::Vop3 { Some(ins.vdst()) } else { ins.sdwa_sdst() };
        if let Some(m) = &m {
            self.refine(ins, name, sr, &e, &a, m);
        }
        if cmpx {
            if let Some(d) = sdst {
                self.kill(d, 2);
            }
            self.masks[OP_EXEC_LO as usize] = m;
        } else {
            self.set_mask(sdst.unwrap_or(OP_VCC_LO), m);
        }
    }

    /// What a 32-bit integer compare says about the VGPR it reads, in the lanes that passed (`m`) and, when the register's
    /// range is known, in the lanes that ran and failed.
    fn refine(&mut self, ins: &Inst, name: &str, sr: &[Option<(u32, u32)>; 3], e: &Set, a: &Set, m: &Set) {
        if ins.enc == Enc::Vop3 && (ins.vop3_abs() != 0 || ins.vop3_neg() != 0 || ins.vop3_clamp() || ins.vop3_omod() != 0 || ins.vop3_opsel() != 0) {
            return;
        }
        if operand_code(ins, 0).is_none() || operand_code(ins, 1).is_none() {
            return;
        }
        let rest = name.strip_prefix("v_cmpx_").or_else(|| name.strip_prefix("v_cmp_")).unwrap_or("");
        let Some((rel, ty)) = rest.split_once('_') else { return };
        let signed = match ty {
            "u32" => false,
            "i32" => true,
            _ => return,
        };
        // S0 REL S1 (RDNA2 ISA, VOPC: V_CMP_LT_U32 is `D = (S0 < S1)`; `lg` is not equal).
        let rel = match rel {
            "eq" => 0u8,
            "lg" | "ne" => 1,
            "gt" => 2,
            "ge" => 3,
            "lt" => 4,
            "le" => 5,
            _ => return,
        };
        let swapped = [0u8, 1, 4, 5, 2, 3][usize::from(rel)];
        for (v_slot, o_slot, rel) in [(0usize, 1usize, rel), (1, 0, swapped)] {
            let Some(op) = operand_code(ins, v_slot) else { continue };
            if op < OP_VGPR0 || !self.live(op - OP_VGPR0) {
                continue;
            }
            let reg = op - OP_VGPR0;
            let Some(other) = self.operand_range(ins, o_slot, e, sr) else { continue };
            let na = a.not();
            // Per piece: the lanes of the piece that ran and passed (failed) hold what the piece's own range leaves of the
            // relation; lanes where nothing is left cannot occur (their atom assignment leaves the care set). Lanes of EXEC
            // no piece covers pass with the full range of the register.
            let mine: Vec<Piece> = self.pieces.iter().filter(|p| p.reg == reg).cloned().collect();
            let mut writes: Vec<(Set, (u32, u32), u8)> = Vec::new();
            let mut never: Vec<Set> = Vec::new();
            let mut covered = Set::empty();
            let mut exact = true;
            for p in &mine {
                let Some(pe) = p.mask.and(e) else {
                    exact = false;
                    continue;
                };
                if pe.is_empty() {
                    continue;
                }
                match covered.or(&pe) {
                    Some(c) => covered = c,
                    None => exact = false,
                }
                for (lanes, holds) in [(pe.and(a), true), (na.as_ref().and_then(|n| pe.and(n)), false)] {
                    let Some(lanes) = lanes else { continue };
                    if lanes.is_empty() {
                        continue;
                    }
                    match refine_range((p.lo, p.hi), other, signed, rel, holds) {
                        Some(r) => writes.push((lanes, r, p.tz)),
                        None => never.push(lanes),
                    }
                }
            }
            if mine.is_empty() || !exact {
                // Nothing per lane is known: the passing lanes hold what the relation allows of any value.
                if let Some(r) = refine_range((0, u32::MAX), other, signed, rel, true) {
                    writes.push((m.clone(), r, 0));
                }
            } else if let Some(rest) = covered.not().and_then(|n| m.and(&n)) {
                if !rest.is_empty() {
                    if let Some(r) = refine_range((0, u32::MAX), other, signed, rel, true) {
                        writes.push((rest, r, 0));
                    }
                }
            }
            for (x, r, tz) in writes {
                self.write_aligned_range(reg, &x, Some(r), tz);
            }
            for x in never {
                if let Some(c) = self.imp.or(&x) {
                    self.imp = c;
                }
            }
        }
    }

    /// The range an integer VALU instruction of the few followed gives its result in the lanes of `x` (VOP1, VOP2 or VOP3
    /// without modifiers, no SDWA or DPP). Every rule is the ISA's operation on the operand intervals; where a result could wrap
    /// past 2^32 nothing is claimed.
    fn alu_range(&self, ins: &Inst, name: &str, x: &Set, sr: &[Option<(u32, u32)>; 3]) -> Option<(u32, u32)> {
        if operand_code_selected(ins, 0).is_none() || (ins.enc == Enc::Vop2 && operand_code_selected(ins, 1).is_none()) {
            return None;
        }
        if ins.enc == Enc::Vop3 && (ins.vop3_abs() != 0 || ins.vop3_neg() != 0 || ins.vop3_clamp() || ins.vop3_omod() != 0 || ins.vop3_opsel() != 0) {
            return None;
        }
        if !matches!(ins.enc, Enc::Vop1 | Enc::Vop2 | Enc::Vop3) {
            return None;
        }
        let r = |i: usize| self.operand_range(ins, i, x, sr);
        let konst = |i: usize| r(i).filter(|(l, h)| l == h).map(|(l, _)| l);
        let add = |a: (u32, u32), b: (u32, u32)| u32::try_from(u64::from(a.0) + u64::from(b.0)).ok().zip(u32::try_from(u64::from(a.1) + u64::from(b.1)).ok());
        let shl = |a: (u32, u32), s: u32| ((u64::from(a.1) << s) <= u64::from(u32::MAX)).then(|| (a.0 << s, a.1 << s));
        match name {
            // D = S0.
            "v_mov_b32" => r(0),
            // D = ~S0.
            "v_not_b32" => r(0).map(|(l, h)| (!h, !l)),
            // D = S0 + S1 (no carry out); D = S0 - S1 (S1 - S0 for the rev form).
            "v_add_u32" => add(r(0)?, r(1)?),
            "v_sub_u32" | "v_subrev_u32" => {
                let (a, b) = if name == "v_sub_u32" { (r(0)?, r(1)?) } else { (r(1)?, r(0)?) };
                (a.0 >= b.1).then(|| (a.0 - b.1, a.1 - b.0))
            }
            // D.u32 = S1.u32 << S0[4:0]; D.u32 = S1.u32 >> S0[4:0]; the arithmetic shift of a non-negative value.
            "v_lshlrev_b32" => shl(r(1)?, konst(0)? & 31),
            "v_lshrrev_b32" => {
                let (l, h) = r(1)?;
                let s = konst(0)? & 31;
                Some((l >> s, h >> s))
            }
            "v_ashrrev_i32" => {
                let (l, h) = r(1)?;
                let s = konst(0)? & 31;
                (h < 1 << 31).then(|| (l >> s, h >> s))
            }
            // D = S0 & S1 is at most either operand.
            "v_and_b32" => {
                let (a, b) = (r(0), r(1));
                let hi = match (a, b) {
                    (Some(a), Some(b)) => a.1.min(b.1),
                    (Some(a), None) | (None, Some(a)) => a.1,
                    (None, None) => return None,
                };
                Some((0, hi))
            }
            // D = S0 | S1 and D = S0 ^ S1 stay below the next power of two of the larger operand.
            "v_or_b32" => {
                let (a, b) = (r(0)?, r(1)?);
                Some((a.0.max(b.0), next_mask(a.1.max(b.1))))
            }
            "v_xor_b32" => {
                let (a, b) = (r(0)?, r(1)?);
                Some((0, next_mask(a.1.max(b.1))))
            }
            // RDNA2 ISA VOP2 and VOP3 integer MIN/MAX/MED3: each order statistic is monotone
            // in every operand. A missing operand range is the full domain, not a missing result.
            "v_min_u32" | "v_max_u32" | "v_min3_u32" | "v_max3_u32" | "v_med3_u32" => {
                let a = r(0).unwrap_or((0, u32::MAX));
                let b = r(1).unwrap_or((0, u32::MAX));
                let c = r(2).unwrap_or((0, u32::MAX));
                Some((int_order(name, a.0, b.0, c.0), int_order(name, a.1, b.1, c.1)))
            }
            "v_min_i32" | "v_max_i32" | "v_min3_i32" | "v_max3_i32" | "v_med3_i32" => {
                let signed = |i| match r(i) {
                    Some((lo, hi)) if (lo ^ hi) >> 31 == 0 => (lo as i32, hi as i32),
                    _ => (i32::MIN, i32::MAX),
                };
                let (a, b, c) = (signed(0), signed(1), signed(2));
                let lo = int_order(name, a.0, b.0, c.0);
                let hi = int_order(name, a.1, b.1, c.1);
                ((lo < 0) == (hi < 0)).then_some((lo as u32, hi as u32))
            }
            // D = S0.u[23:0] * S1.u[23:0] (low 32 bits), D = that + S2.
            "v_mul_u32_u24" | "v_mad_u32_u24" => {
                let (a, b) = (r(0)?, r(1)?);
                let m = 0xFF_FFFF;
                if a.1 > m || b.1 > m {
                    return None;
                }
                let (lo, hi) = (u64::from(a.0) * u64::from(b.0), u64::from(a.1) * u64::from(b.1));
                let (lo, hi) = if name == "v_mad_u32_u24" {
                    let c = r(2)?;
                    (lo + u64::from(c.0), hi + u64::from(c.1))
                } else {
                    (lo, hi)
                };
                (hi <= u64::from(u32::MAX)).then_some((lo as u32, hi as u32))
            }
            // D = S0 * S1 (low 32 bits).
            "v_mul_lo_u32" => {
                let (a, b) = (r(0)?, r(1)?);
                let hi = u64::from(a.1) * u64::from(b.1);
                (hi <= u64::from(u32::MAX)).then(|| ((u64::from(a.0) * u64::from(b.0)) as u32, hi as u32))
            }
            // D = (S0 << S1[4:0]) + S2.
            "v_lshl_add_u32" => add(shl(r(0)?, konst(1)? & 31)?, r(2)?),
            // D = (S0 + S1) << S2[4:0].
            "v_add_lshl_u32" => shl(add(r(0)?, r(1)?)?, konst(2)? & 31),
            // D = (S0 << S1[4:0]) | S2: at least either side, at most their sum.
            "v_lshl_or_b32" => {
                let a = shl(r(0)?, konst(1)? & 31)?;
                let c = r(2)?;
                Some((a.0.max(c.0), add(a, c)?.1))
            }
            // D = (S0 & S1) | S2.
            "v_and_or_b32" => {
                let (a, b, c) = (r(0), r(1), r(2)?);
                let hi = match (a, b) {
                    (Some(a), Some(b)) => a.1.min(b.1),
                    (Some(a), None) | (None, Some(a)) => a.1,
                    (None, None) => return None,
                };
                Some((c.0, u32::try_from(u64::from(hi) + u64::from(c.1)).ok()?))
            }
            // D = S0 | S1 | S2.
            "v_or3_b32" => {
                let (a, b, c) = (r(0)?, r(1)?, r(2)?);
                Some((a.0.max(b.0).max(c.0), add(add(a, b)?, c)?.1))
            }
            // D = S0 + S1 + S2.
            "v_add3_u32" => add(add(r(0)?, r(1)?)?, r(2)?),
            // D = (S0 ^ S1) + S2.
            "v_xad_u32" => {
                let (a, b, c) = (r(0)?, r(1)?, r(2)?);
                add((0, next_mask(a.1.max(b.1))), c).map(|(_, hi)| (c.0, hi))
            }
            // D.u = (S0.u >> S1.u[4:0]) & ((1 << S2.u[4:0]) - 1).
            "v_bfe_u32" => {
                let w = konst(2)? & 31;
                let mask = (1u32 << w) - 1;
                match (r(0), konst(1)) {
                    (Some((_, h)), Some(off)) => Some((0, (h >> (off & 31)).min(mask))),
                    _ => Some((0, mask)),
                }
            }
            // D = VCC[lane] ? S1 : S0: one of the two sources, whatever the mask says.
            "v_cndmask_b32" => {
                let (a, b) = (r(0)?, r(1)?);
                Some((a.0.min(b.0), a.1.max(b.1)))
            }
            // D = popcount(S0 & lanes below this one) + S1: at most 32 set bits are counted (RDNA2 ISA, V_MBCNT_{LO,HI}_U32_B32).
            "v_mbcnt_lo_u32_b32" | "v_mbcnt_hi_u32_b32" => {
                let b = r(1)?;
                Some((b.0, u32::try_from(u64::from(b.1) + 32).ok()?))
            }
            // D = popcount(S0) + S1.
            "v_bcnt_u32_b32" => {
                let b = r(1)?;
                Some((b.0, u32::try_from(u64::from(b.1) + 32).ok()?))
            }
            _ => None,
        }
    }

    fn valu(&mut self, ins: &Inst, name: &str, sr: &[Option<(u32, u32)>; 3]) {
        let ex = self.exec();
        let d = ins.vdst();
        let n = valu_dwords(name);
        let range = self.alu_range(ins, name, &ex, sr);
        let tz = if range.is_some() { self.alu_alignment(ins, name, &ex, sr) } else { 0 };
        self.write_aligned_range(d, &ex, range, tz);
        for k in 1..n {
            self.write_range(d + k, &ex, None);
        }
    }

    /// Only called with an unmodified VALU instruction whose result range is known.
    fn alu_alignment(&self, ins: &Inst, name: &str, x: &Set, sr: &[Option<(u32, u32)>; 3]) -> u8 {
        let tz = |i: usize| match operand_code(ins, i) {
            Some(op) if op >= OP_VGPR0 => self.range_aligned_over(op - OP_VGPR0, x).map_or(0, |(_, _, tz)| tz),
            Some(_) => sr[i].filter(|(lo, hi)| lo == hi).map_or(0, |(value, _)| value.trailing_zeros() as u8),
            None => 0,
        };
        let shift = |i| self.operand_range(ins, i, x, sr).filter(|(lo, hi)| lo == hi).map_or(0, |(value, _)| (value & 31) as u8);
        match name {
            "v_mov_b32" => tz(0),
            "v_and_b32" => tz(0).max(tz(1)),
            "v_add_u32" | "v_sub_u32" | "v_subrev_u32" | "v_or_b32" | "v_xor_b32"
            | "v_min_u32" | "v_max_u32" | "v_min_i32" | "v_max_i32" => tz(0).min(tz(1)),
            "v_min3_u32" | "v_max3_u32" | "v_med3_u32" | "v_min3_i32" | "v_max3_i32" | "v_med3_i32"
            | "v_add3_u32" | "v_or3_b32" | "v_xad_u32" => tz(0).min(tz(1)).min(tz(2)),
            "v_lshlrev_b32" => tz(1).saturating_add(shift(0)).min(32),
            "v_lshrrev_b32" | "v_ashrrev_i32" => tz(1).saturating_sub(shift(0)),
            "v_lshl_add_u32" | "v_lshl_or_b32" => tz(0).saturating_add(shift(1)).min(tz(2)),
            "v_add_lshl_u32" => tz(0).min(tz(1)).saturating_add(shift(2)).min(32),
            "v_and_or_b32" => tz(0).max(tz(1)).min(tz(2)),
            "v_mul_lo_u32" | "v_mul_u32_u24" => tz(0).saturating_add(tz(1)).min(32),
            "v_mad_u32_u24" => tz(0).saturating_add(tz(1)).min(tz(2)),
            _ => 0,
        }
    }

    /// Effect of one instruction on the masks and ranges. `sr` holds the intervals the scalar side proved for the instruction's
    /// source operands 0 to 2 that are not VGPRs.
    pub(crate) fn step(&mut self, ins: &Inst, sr: &[Option<(u32, u32)>; 3]) {
        if !self.on {
            return;
        }
        self.ensure_exec(ins.pc);
        self.step_inner(ins, sr);
        self.ensure_exec(ins.pc);
    }

    fn step_inner(&mut self, ins: &Inst, sr: &[Option<(u32, u32)>; 3]) {
        if self.taint.is_some() {
            self.taint_step(ins, sr);
        }
        let Some(name) = ins.base_name() else {
            self.masks.fill(None);
            self.pieces.clear();
            return;
        };
        match ins.enc {
            Enc::Sop1 => self.sop1(ins, name),
            Enc::Sop2 => self.sop2(ins, name),
            Enc::Sopk => self.kill(ins.sdst(), if writes_pair(name) { 2 } else { 1 }),
            Enc::Smem => {
                if name.starts_with("s_store") || name.starts_with("s_buffer_store") {
                    return;
                }
                let n = if name.ends_with("dwordx16") {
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
                    4
                };
                self.kill(ins.sdst(), n);
            }
            Enc::Sopc | Enc::Sopp | Enc::Exp => {}
            Enc::Vopc => self.compare(ins, name, sr),
            Enc::Vop3 if crate::vop3_kind(ins.op) == crate::Vop3Kind::FromVopc => self.compare(ins, name, sr),
            Enc::Vop1 | Enc::Vop2 | Enc::Vop3 | Enc::Vop3p | Enc::Vintrp => {
                // Results in SGPRs.
                if matches!(name, "v_readfirstlane_b32" | "v_readlane_b32") {
                    self.kill(ins.vdst(), 1);
                    return;
                }
                if ins.enc == Enc::Vop3 && ins.is_vop3b() {
                    self.kill(ins.vop3_sdst(), 2);
                }
                if ins.enc == Enc::Vop2 && name.contains("_co_") {
                    self.kill(OP_VCC_LO, 2);
                }
                // Results in VGPRs.
                if name.starts_with("v_swap") || name.starts_with("v_movrel") {
                    self.relative_or_swap(ins, name);
                    return;
                }
                // v_writelane writes one lane whatever EXEC says.
                if name == "v_writelane_b32" {
                    self.drop_regs(ins.vdst(), 1);
                    return;
                }
                self.valu(ins, name, sr);
            }
            // (The VGPRs an LDS instruction writes: `ds_dst_dwords`; a write instruction writes none, so a value kept across `ds_write_b128` stays.)
            Enc::Ds => {
                let n = ds_dst_dwords(name);
                if n > 0 {
                    self.drop_regs(ins.vdst(), n);
                }
            }
            Enc::Mubuf | Enc::Mtbuf => {
                if !name.contains("_store") {
                    // The components named, and the status dword of tfe (MUBUF and MTBUF word 1 bit 23, "TFE [55]").
                    let comps = if name.ends_with("xyzw") || name.ends_with("x4") {
                        4
                    } else if name.ends_with("xyz") || name.ends_with("x3") {
                        3
                    } else if name.ends_with("xy") || name.ends_with("x2") {
                        2
                    } else {
                        1
                    };
                    self.write_exec_none(ins.vdst(), comps + crate::bits(ins.w1, 23, 1) as u16);
                }
            }
            Enc::Mimg => {
                if !name.starts_with("image_store") {
                    let comps = if name.starts_with("image_gather4") { 4 } else { (ins.mimg_dmask().count_ones() as u16).max(1) };
                    // Plus the status dwords of tfe and lwe (MIMG word 0 bits 16 and 17, "TFE [16]", "LWE [17]").
                    self.write_exec_none(ins.vdst(), comps + crate::bits(ins.w0, 16, 2).count_ones() as u16);
                }
            }
            Enc::Flat | Enc::Global | Enc::Scratch => {
                if !name.contains("_store") {
                    self.write_exec_none(ins.vdst(), flat_dwords(name));
                }
            }
        }
    }

    /// VGPRs `lo..lo+n` are written with something not followed, in the lanes of EXEC.
    fn write_exec_none(&mut self, lo: u16, n: u16) {
        let ex = self.exec();
        for r in lo..lo.saturating_add(n) {
            self.write_range(r, &ex, None);
        }
    }

    fn sop1(&mut self, ins: &Inst, name: &str) {
        let (d, s) = (ins.sdst(), ins.ssrc0());
        let wide = !self.wave32;
        let width_ok = |n: &str| if wide { n.ends_with("_b64") } else { n.ends_with("_b32") };
        // S_<OP>_SAVEEXEC: "D.u64 = EXEC; EXEC = <op>(S0.u64, EXEC); SCC = (EXEC != 0)".
        if let Some(stem) = name.strip_suffix("_saveexec_b64").or_else(|| name.strip_suffix("_saveexec_b32")) {
            let op = stem.strip_prefix("s_").unwrap_or(stem);
            let old = self.masks[OP_EXEC_LO as usize].clone();
            let new = match (width_ok(name), self.read_mask(s), &old) {
                (true, Some(v), Some(e)) => combine(op, &v, e),
                _ => None,
            };
            self.set_mask(d, if width_ok(name) { old } else { None });
            self.masks[OP_EXEC_LO as usize] = new;
            return;
        }
        match name {
            "s_mov_b64" | "s_mov_b32" if width_ok(name) => {
                let v = self.read_mask(s);
                self.set_mask(d, v);
            }
            "s_not_b64" | "s_not_b32" if width_ok(name) => {
                let v = self.read_mask(s).and_then(|v| v.not());
                self.set_mask(d, v);
            }
            "s_movreld_b32" | "s_movreld_b64" => self.masks.fill(None),
            _ => {
                self.kill(d, if writes_pair(name) { 2 } else { 1 });
                if name.contains("exec") {
                    self.kill(OP_EXEC_LO, 2);
                }
            }
        }
    }

    fn sop2(&mut self, ins: &Inst, name: &str) {
        let d = ins.sdst();
        let wide = !self.wave32;
        let width_ok = if wide { name.ends_with("_b64") } else { name.ends_with("_b32") };
        let stem = name.strip_suffix("_b64").or_else(|| name.strip_suffix("_b32")).and_then(|n| n.strip_prefix("s_"));
        match stem {
            // RDNA2 ISA, SOP2: S_AND, S_OR, S_XOR, S_ANDN2, S_ORN2, S_NAND, S_NOR, S_XNOR on the whole mask.
            Some(op @ ("and" | "or" | "xor" | "andn2" | "orn2" | "nand" | "nor" | "xnor")) if width_ok => {
                let v = match (self.read_mask(ins.ssrc0()), self.read_mask(ins.ssrc1())) {
                    (Some(a), Some(b)) => combine(op, &a, &b),
                    _ => None,
                };
                self.set_mask(d, v);
            }
            // RDNA2 ISA, SOP2: S_CSELECT_B64 `D.u64 = SCC ? S0.u64 : S1.u64`. The SCC is one value for the whole wave; treating
            // it as a per-lane atom is a superset of that.
            Some("cselect") if width_ok => {
                let id = atom_id(ins.pc, K_SCC);
                self.free_atom(id);
                let c = Set::atom(id);
                let v = match (self.read_mask(ins.ssrc0()), self.read_mask(ins.ssrc1())) {
                    (Some(a), Some(b)) => c.not().and_then(|nc| a.and(&c)?.or(&b.and(&nc)?)),
                    _ => None,
                };
                self.set_mask(d, v);
            }
            _ => self.kill(d, if writes_pair(name) { 2 } else { 1 }),
        }
    }

    /// Joins the state of another path into this one (`join_pc`: the block both reach); returns whether it changed.
    pub(crate) fn merge(&mut self, o: &Lanes, join_pc: u32, bounds: Option<&[u32]>) -> bool {
        if !self.on {
            return false;
        }
        let mut changed = false;
        // The join's own atom is an unknown set that stands for EXEC at the block entry; an older one in the other path is a
        // different set.
        let mut b = o.clone();
        let jid = atom_id(join_pc, K_JOIN);
        b.free_atom(jid);
        // The taint pieces: both paths' (`taint.rs`).
        let taint_changed = self.taint_merge(&b, jid);
        if taint_changed {
            changed = true;
        }
        // The pieces first (they read both care sets as they were).
        let mut pieces = self.join_pieces(&b);
        // At a loop head (`bounds` given) an end that moves out of what the register held before jumps to the next constant the
        // program compares against (sorted) or the end of the range, so a counter does not creep one step a visit until the facts are
        // given up (`widen`); the entry facts stay a fixpoint of the transfer, so a jump only costs precision. Same rule as the scalar
        // side's (`State::merge`).
        if let Some(bounds) = bounds {
            for p in &mut pieces {
                let (old_lo, old_hi) = self.pieces.iter().filter(|q| q.reg == p.reg).fold((u32::MAX, 0), |(l, h), q| (l.min(q.lo), h.max(q.hi)));
                if self.pieces.iter().any(|q| q.reg == p.reg) {
                    if p.hi > old_hi {
                        p.hi = bounds.iter().copied().find(|t| *t >= p.hi).unwrap_or(u32::MAX);
                    }
                    if p.lo < old_lo {
                        p.lo = 0;
                    }
                }
            }
            pieces = canon_pieces(pieces);
        }
        for r in 0..self.masks.len() {
            let same = match (&self.masks[r], &b.masks[r]) {
                (Some(x), Some(y)) => x == y || self.equivalent(x, y),
                _ => false,
            };
            if !same && self.masks[r].is_some() {
                if r == OP_EXEC_LO as usize {
                    let j = Set::atom(jid);
                    if self.masks[r].as_ref() != Some(&j) {
                        self.masks[r] = Some(j);
                        changed = true;
                    }
                } else {
                    self.masks[r] = None;
                    changed = true;
                }
            }
        }
        if self.masks[OP_EXEC_LO as usize].is_none() {
            self.masks[OP_EXEC_LO as usize] = Some(Set::atom(jid));
            changed = true;
        }
        // What cannot occur shrinks to what neither path can have.
        let imp = self.imp.and(&b.imp).unwrap_or_else(Set::empty);
        if imp != self.imp && !self.equivalent(&imp, &self.imp) {
            self.imp = imp;
            changed = true;
        }
        if pieces != canon_pieces(self.pieces.clone()) {
            self.pieces = pieces;
            changed = true;
        }
        self.prune_care();
        changed
    }

    /// The pieces both paths agree on: per lane, the hull of what either path says; a lane only one path can have takes that
    /// path's piece.
    fn join_pieces(&self, o: &Lanes) -> Vec<Piece> {
        let mut out: Vec<Piece> = Vec::new();
        let mut regs: Vec<u16> = self.pieces.iter().chain(o.pieces.iter()).map(|p| p.reg).collect();
        regs.sort_unstable();
        regs.dedup();
        for reg in regs {
            let p1: Vec<&Piece> = self.pieces.iter().filter(|p| p.reg == reg).collect();
            let p2: Vec<&Piece> = o.pieces.iter().filter(|p| p.reg == reg).collect();
            if p1 == p2 {
                out.extend(p1.into_iter().cloned());
                continue;
            }
            let push = |mask: Option<Set>, lo: u32, hi: u32, tz: u8, out: &mut Vec<Piece>| {
                if let Some(m) = mask {
                    if !m.is_empty() && !out.iter().any(|p| p.reg == reg && p.mask == m && p.lo <= lo && p.hi >= hi && p.tz <= tz) && out.iter().filter(|p| p.reg == reg).count() < MAX_REG_PIECES {
                        out.push(Piece { reg, mask: m, lo, hi, tz });
                    }
                }
            };
            for a in &p1 {
                for b in &p2 {
                    push(a.mask.and(&b.mask), a.lo.min(b.lo), a.hi.max(b.hi), a.tz.min(b.tz), &mut out);
                }
                push(a.mask.and(&o.imp), a.lo, a.hi, a.tz, &mut out);
            }
            for b in &p2 {
                push(b.mask.and(&self.imp), b.lo, b.hi, b.tz, &mut out);
            }
        }
        out.truncate(MAX_PIECES);
        canon_pieces(out)
    }
}

/// The pieces in one fixed form: pieces of one register with the same range are one piece (the union of their lanes), a piece
/// whose lanes lie inside those of a piece with a range that holds its own is dropped, and the order is fixed. The same facts
/// then always have the same form, so a join that learns nothing new leaves the pieces as they were.
fn canon_pieces(mut v: Vec<Piece>) -> Vec<Piece> {
    v.sort_by_key(|p| (p.reg, p.lo, p.hi, p.tz));
    let mut out: Vec<Piece> = Vec::with_capacity(v.len());
    for p in v {
        match out.last_mut() {
            Some(q) if q.reg == p.reg && q.lo == p.lo && q.hi == p.hi && q.tz == p.tz => match q.mask.or(&p.mask) {
                Some(m) => q.mask = m,
                None => out.push(p),
            },
            _ => out.push(p),
        }
    }
    let keep: Vec<bool> = (0..out.len())
        .map(|i| {
            !out.iter().enumerate().any(|(j, q)| {
                j != i && q.reg == out[i].reg && q.lo <= out[i].lo && q.hi >= out[i].hi && q.tz <= out[i].tz
                    && (q.lo, q.hi, q.tz) != (out[i].lo, out[i].hi, out[i].tz) && out[i].mask.and(&q.mask).is_some_and(|m| m == out[i].mask)
            })
        })
        .collect();
    let mut k = keep.into_iter();
    out.retain(|_| k.next().unwrap_or(true));
    out
}

/// The VGPRs whose values can reach the address of a global access that takes an SGPR base, or the slice operand of a 2D-array image
/// instruction: the register the access reads and,
/// transitively, every VGPR a VALU instruction that writes one of them reads. None when the program has no such access.
pub(crate) fn relevant_vgprs(code: &[Inst]) -> Option<Vec<bool>> {
    let mut live = vec![false; 256];
    let mut any = false;
    // (An SGPR or VCC `SOFFSET` of a scalar memory or buffer instruction: the registers below the trap temporaries.)
    let sgpr_offsets = code.iter().any(|i| match i.enc {
        Enc::Smem => i.smem_soffset() < 108,
        Enc::Mubuf | Enc::Mtbuf => i.buf_soffset() < 108,
        _ => false,
    });
    for ins in code {
        if ins.enc == Enc::Global && ins.flat_saddr() != crate::OP_NULL && ins.flat_saddr() != crate::OP_EXEC_HI {
            if let Some(l) = live.get_mut(ins.flat_addr() as usize) {
                *l = true;
                any = true;
            }
        }
        // The VGPR index and offset of a buffer access (`analysis::buffer_access_extent`; Table 30: the index is VGPR n, the offset n + 1 with an
        // index and n without).
        if matches!(ins.enc, Enc::Mubuf | Enc::Mtbuf) {
            for (on, at) in [(ins.buf_idxen(), ins.buf_vaddr()), (ins.buf_offen(), ins.buf_vaddr() + u16::from(ins.buf_idxen()))] {
                if let (true, Some(l)) = (on, live.get_mut(at as usize)) {
                    *l = true;
                    any = true;
                }
            }
        }
        // The source of a `v_readfirstlane_b32` in a program that offsets a buffer or scalar load by an SGPR (`Lanes::first_lane_range`: the
        // scalar side takes the interval of what the first lane holds).
        if sgpr_offsets && matches!(ins.enc, Enc::Vop1 | Enc::Vop3) && ins.base_name() == Some("v_readfirstlane_b32") {
            if let Some(op) = operand_code(ins, 0).filter(|&op| op >= OP_VGPR0) {
                live[usize::from(op - OP_VGPR0)] = true;
                any = true;
            }
        }
        // The slice operand of an arrayed image instruction, DIM 4, 5 or 7 (`analysis::mimg_slice_zero`, `analysis::slice_operand`: the component of the
        // address its DIM puts the slice in).
        if ins.enc == Enc::Mimg {
            if let Some(slice) = crate::analysis::slice_operand(ins) {
                if let Some(l) = live.get_mut(usize::from(slice)) {
                    *l = true;
                    any = true;
                }
            }
        }
    }
    if !any {
        return None;
    }
    loop {
        let mut grew = false;
        for ins in code {
            if !matches!(ins.enc, Enc::Vop1 | Enc::Vop2 | Enc::Vop3 | Enc::Vop3p | Enc::Vintrp) {
                continue;
            }
            let name = ins.base_name().unwrap_or("");
            let d = usize::from(ins.vdst());
            let n = usize::from(valu_dwords(name));
            if !(d..d + n).any(|r| live.get(r).copied().unwrap_or(false)) {
                continue;
            }
            let nsrc = match ins.enc {
                Enc::Vop1 => 1,
                Enc::Vop2 => 2,
                Enc::Vop3 | Enc::Vop3p => 3,
                _ => 0,
            };
            for i in 0..nsrc {
                // A selected byte or word of a source reads that source (RDNA2 ISA 13.3.7: SRC0 [39:32], S0 [55] 0 = VGPR; `operand_range` follows it).
                let Some(op) = operand_code_selected(ins, i).map(|(op, _)| op) else { continue };
                if op >= OP_VGPR0 && !live[usize::from(op - OP_VGPR0)] {
                    live[usize::from(op - OP_VGPR0)] = true;
                    grew = true;
                }
            }
        }
        if !grew {
            break;
        }
    }
    Some(live)
}

/// Whether the program is wave32: it writes EXEC as a 32-bit mask (a `_b32` saveexec form or a `_b32` mask operation writing
/// EXEC) and no instruction treats EXEC as a 64-bit mask. Anything else is read as wave64.
pub(crate) fn is_wave32(code: &[Inst]) -> bool {
    let (mut w32, mut w64) = (false, false);
    for ins in code {
        let name = ins.base_name().unwrap_or("");
        match ins.enc {
            Enc::Sop1 | Enc::Sop2 => {
                let exec_dst = ins.sdst() == OP_EXEC_LO;
                let uses_exec = exec_dst || ins.ssrc0() == OP_EXEC_LO || (ins.enc == Enc::Sop2 && ins.ssrc1() == OP_EXEC_LO);
                if name.ends_with("_saveexec_b32") || (exec_dst && name.ends_with("_b32") && !name.starts_with("s_mov")) {
                    w32 = true;
                }
                if name.ends_with("_saveexec_b64") || (uses_exec && name.ends_with("_b64")) {
                    w64 = true;
                }
            }
            _ => {}
        }
    }
    w32 && !w64
}

#[cfg(test)]
mod tests {
    use super::*;

    fn atoms(n: u32) -> Vec<Set> {
        (0..n).map(|i| Set::atom(i * 4)).collect()
    }

    /// The set algebra the lane facts rest on: De Morgan, absorption, merging of cubes that differ in one literal, and
    /// substitution of a constant for an atom.
    #[test]
    fn set_algebra() {
        let a = atoms(3);
        let (x, y, z) = (&a[0], &a[1], &a[2]);
        let xy = x.and(y).unwrap();
        // x | (x & y) = x.
        assert_eq!(x.or(&xy).unwrap(), *x);
        // (x & y) | (x & !y) = x.
        assert_eq!(xy.or(&x.and(&y.not().unwrap()).unwrap()).unwrap(), *x);
        // !(x & y) = !x | !y, and its complement is x & y again.
        let n = xy.not().unwrap();
        assert_eq!(n, x.not().unwrap().or(&y.not().unwrap()).unwrap());
        assert_eq!(n.not().unwrap(), xy);
        // x & !x is empty, x | !x is everything.
        assert!(x.and(&x.not().unwrap()).unwrap().is_empty());
        assert!(x.or(&x.not().unwrap()).unwrap().is_full());
        // Setting x true in (x & z) | y leaves z | y; setting it false leaves y.
        let f = x.and(z).unwrap().or(y).unwrap();
        assert_eq!(f.subst(0, true).unwrap(), z.or(y).unwrap());
        assert_eq!(f.subst(0, false).unwrap(), *y);
    }

    /// A set that would need more cubes than the cap is not built (its user keeps nothing).
    #[test]
    fn oversized_sets_are_not_built() {
        // (a0 | b0) & (a1 | b1) & ... has 2^n cubes.
        let mut acc = Set::full();
        let mut built = true;
        for i in 0..12u32 {
            let t = Set::atom(8 * i).or(&Set::atom(8 * i + 4)).unwrap();
            match acc.and(&t) {
                Some(s) => acc = s,
                None => {
                    built = false;
                    break;
                }
            }
        }
        assert!(!built);
    }

    // ---- Coverage round R3: what the lane facts follow and what they give up, each named value with its test ----

    fn tab_op(t: &[(u16, &str)], name: &str) -> u32 {
        t.iter().find(|(_, x)| x.split('/').next() == Some(name)).unwrap_or_else(|| panic!("{name}")).0 as u32
    }

    /// VOP1 `name vdst, src0` with src0 a VGPR (`vsrc`) or the inline constant `128 + k` (`vsrc` = None, `k`).
    fn vop1(name: &str, vdst: u32, src0: u32) -> u32 {
        0x7e00_0000 | vdst << 17 | tab_op(crate::tables::VOP1, name) << 9 | src0
    }

    /// The proven extent of `global_load_dword v1, v1, s48 offset:12` after `body` (the words that set up v1 and others): the analysis the lane
    /// facts feed. `body` may make the load's address unknown (None) or known (the bytes it reaches).
    fn reach_after(body: &[u32]) -> Option<u32> {
        reach_seeded(body, None)
    }

    /// `reach_after` for a program whose launch seeds are `seeds` (None: the plain analysis).
    fn reach_seeded(body: &[u32], seeds: Option<&Seeds>) -> Option<u32> {
        let mut words = vec![0xf408_0c00, 0xfa00_0008];
        words.extend_from_slice(body);
        words.extend_from_slice(&[0xdc30_800c, 0x0130_0001, 0xbf81_0000]);
        let code = crate::decode_program(&words).unwrap();
        let plan = match seeds {
            None => crate::analysis::analyze(&code, 2, 0),
            Some(s) => crate::analysis::analyze_seeded(&code, 2, 0, false, s),
        };
        let g: Vec<_> = plan.resources.iter().filter(|r| r.kind == crate::analysis::ResKind::Global && r.dwords.len() == 2).collect();
        assert_eq!(g.len(), 1, "{:?}", plan.resources);
        g[0].proven_extent
    }

    /// Row proof-0038 (RDNA 2 ISA 12.8, VOP1): `v_movrels_b32` is `D.u = VGPR[SRC0 + M0].u`, so it writes its destination register only;
    /// `v_swap_b32` writes D and S0; `v_movreld_b32`, `v_movrelsd_b32`, `v_movrelsd_2_b32` and `v_swaprel_b32` write a register M0 names at run time.
    /// With `v1 = 0` known and the other register of the instruction away from v1, the fact survives the first two forms and the global load at
    /// `v1` reaches `0 + 12 + 4` bytes; a form that writes v1 (or any register) leaves none. (Cost: static, nothing per frame.)
    #[test]
    fn the_relative_and_swap_moves_drop_only_the_registers_the_isa_says_they_write() {
        let v = |n: u32| 256 + n;
        let set = vop1("v_mov_b32", 1, 128);
        // writes v2 only (reads VGPR[v3 + M0]).
        assert_eq!(reach_after(&[set, vop1("v_movrels_b32", 2, v(3))]), Some(16));
        // swaps v2 and v3.
        assert_eq!(reach_after(&[set, vop1("v_swap_b32", 2, v(3))]), Some(16));
        // writes v1 (the destination), and v1 (the S0 of a swap of v2 with v1).
        assert_eq!(reach_after(&[set, vop1("v_movrels_b32", 1, v(3))]), None);
        assert_eq!(reach_after(&[set, vop1("v_swap_b32", 2, v(1))]), None);
        assert_eq!(reach_after(&[set, vop1("v_swap_b32", 1, v(2))]), None);
        // a register M0 names: any register may be written.
        assert_eq!(reach_after(&[set, vop1("v_movreld_b32", 2, v(3))]), None);
        assert_eq!(reach_after(&[set, vop1("v_movrelsd_b32", 2, v(3))]), None);
        assert_eq!(reach_after(&[set, vop1("v_swaprel_b32", 2, v(3))]), None);
        // The same load with no move at all (the known fact the moves above must not lose or invent).
        assert_eq!(reach_after(&[set]), Some(16));
    }

    /// Rows COVVGT-0007, 0008 (the game's hull program reads LDS between the registers it computes): an LDS instruction drops the VGPRs it writes and no
    /// others (RDNA 2 ISA, DS). With `v1 = 0` known, the global load at `v1` reaches 16 bytes after a write (`ds_write_b128` has no result) and after a read
    /// whose result registers are v2.. (`ds_read2_b32` v2 writes v2 and v3), and none after a read that writes v1 (`ds_read2_b32` v0 writes v0 and v1,
    /// `ds_read_b128` v0 writes v0 to v3, `ds_add_rtn_u64` v1 writes v1 and v2). An instruction of a name not listed writes four, as it did.
    #[test]
    fn an_lds_instruction_drops_the_registers_it_writes_and_no_others() {
        let set = vop1("v_mov_b32", 1, 128);
        let ds = |name: &str, vdst: u32| [0xD800_0000 | tab_op(crate::tables::DS, name) << 18, 10 | vdst << 24];
        let after = |name: &str, vdst: u32| {
            let d = ds(name, vdst);
            reach_after(&[set, d[0], d[1]])
        };
        assert_eq!(after("ds_write_b128", 0), Some(16));
        assert_eq!(after("ds_write2_b32", 0), Some(16));
        assert_eq!(after("ds_read2_b32", 2), Some(16));
        assert_eq!(after("ds_read2_b32", 0), None);
        assert_eq!(after("ds_read_b32", 2), Some(16));
        assert_eq!(after("ds_read_b32", 1), None);
        assert_eq!(after("ds_read_b64", 2), Some(16));
        assert_eq!(after("ds_read_b96", 2), Some(16));
        assert_eq!(after("ds_read_b128", 2), Some(16));
        assert_eq!(after("ds_read_b128", 0), None);
        assert_eq!(after("ds_read2_b64", 2), Some(16));
        assert_eq!(after("ds_read2_b64", 0), None);
        assert_eq!(after("ds_add_rtn_u64", 2), Some(16));
        assert_eq!(after("ds_add_rtn_u64", 1), None);
        assert_eq!(after("ds_add_rtn_u32", 1), None);
        assert_eq!(after("ds_wrxchg2_rtn_b64", 2), Some(16));
        assert_eq!(after("ds_wrxchg2_rtn_b64", 0), None);
        // (Not listed: four registers, as before.)
        assert_eq!(after("ds_add_u32", 0), None);
        for (name, want) in [
            ("ds_write_b32", 0), ("ds_write_addtid_b32", 0), ("ds_read2_b32", 2), ("ds_read2st64_b32", 2), ("ds_read2_b64", 4), ("ds_read2st64_b64", 4),
            ("ds_read_b64", 2), ("ds_read_b96", 3), ("ds_read_b128", 4), ("ds_read_u8", 1), ("ds_read_u16_d16_hi", 1), ("ds_read_addtid_b32", 1),
            ("ds_add_rtn_u32", 1), ("ds_cmpst_rtn_b64", 2), ("ds_wrxchg2_rtn_b32", 2), ("ds_wrxchg2st64_rtn_b64", 4), ("ds_swizzle_b32", 4), ("ds_add_u32", 4),
        ] {
            assert_eq!(ds_dst_dwords(name), want, "{name}");
        }
    }

    /// VOP3 `v_add_u32 v1, 4, v1` (a VOP2 op in the VOP3 encoding: opcode 0x100 + the VOP2 opcode; RDNA 2 ISA 13.3): `w0` flag bits are added.
    fn vop3_add(w0_flags: u32, w1_flags: u32) -> [u32; 2] {
        [0xd500_0000 | (0x100 + tab_op(crate::tables::VOP2, "v_add_u32")) << 16 | 1 | w0_flags, 132 | 257 << 9 | w1_flags]
    }

    /// Row proof-0036: a VOP3 instruction with abs, neg, clamp, omod or opsel, a SDWA operand that selects a sub-dword and a DPP operand give no
    /// range (the plain VOP3 form of the same add does: `0 + 4` then `+ 12 + 4`).
    #[test]
    fn a_vop3_modifier_a_sub_dword_select_and_a_dpp_operand_give_no_range() {
        let set = vop1("v_mov_b32", 1, 128);
        let with = |w: [u32; 2]| {
            let mut body = vec![set];
            body.extend_from_slice(&w);
            reach_after(&body)
        };
        assert_eq!(with(vop3_add(0, 0)), Some(20));
        assert_eq!(with(vop3_add(1 << 15, 0)), None, "clamp");
        assert_eq!(with(vop3_add(1 << 8, 0)), None, "abs of src0");
        assert_eq!(with(vop3_add(0, 1 << 29)), None, "neg of src0");
        assert_eq!(with(vop3_add(0, 1 << 27)), None, "omod");
        assert_eq!(with(vop3_add(1 << 11, 0)), None, "opsel");
        // v_mov_b32 v1, v2 (v2 = 0) as SDWA with src0_sel WORD_0 (4): a sub-dword select is followed (zero-extended, `select_range`: the word of a value below 2^16 is
        // the value), so the load reaches 16 bytes; with SEXT (bit 19) the select is sign-extended and not followed; and as DPP quad_perm identity (dpp_ctrl 0xe4).
        let set2 = vop1("v_mov_b32", 2, 128);
        let mov = vop1("v_mov_b32", 1, 0xf9);
        let sdwa = [mov, 2 | 6 << 8 | 4 << 16];
        let sdwa_sext = [mov, 2 | 6 << 8 | 4 << 16 | 1 << 19];
        let dpp = [vop1("v_mov_b32", 1, 0xfa), 2 | 0xe4 << 8 | 0xf << 24 | 0xf << 28];
        for (w, want) in [(sdwa, Some(16)), (sdwa_sext, None), (dpp, None)] {
            let mut body = vec![set, set2];
            body.extend_from_slice(&w);
            assert_eq!(reach_after(&body), want, "{w:x?}");
        }
        // v_mul_u32_u24 v1, 48, v2 as SDWA with the inline constant 48 as its scalar source (S0, bit 23, with SRC0 = 128 + 48) and the byte 0 of v2 as the
        // other (SRC1_SEL 0): the scalar side's range of the constant is read through the SDWA dword, so the product of 48 and the byte of 0 is 0.
        let mul = [tab_op(crate::tables::VOP2, "v_mul_u32_u24") << 25 | 1 << 17 | 2 << 9 | 0xf9, (128 + 48) | 6 << 8 | 6 << 16 | 1 << 23];
        assert_eq!(reach_after(&[set, set2, mul[0], mul[1]]), Some(16));
    }

    /// Rows covvgt4td-R2 and R3 (RDNA2 ISA 13.3.7 SDWA: SRC0_SEL [18:16], SRC1_SEL [26:24], 0 to 3 BYTE_0 to BYTE_3, 4 WORD_0, 5 WORD_1, 6 DWORD, 7 reserved;
    /// SEXT [19] and [27] clear: zero-extended): a selected byte or word of a source is followed with the source's value (0 shifted out of a higher byte) and, of a
    /// source with no fact, is below 2^8 or 2^16; a dword select of an unknown source and a reserved select give no range; a sign-extended select is not followed.
    /// Cost: one match per SDWA source in the liveness walk and one compare per selected operand, at plan time.
    #[test]
    fn every_sdwa_source_select_is_followed_zero_extended() {
        let set2 = vop1("v_mov_b32", 2, 128);
        let mov = vop1("v_mov_b32", 1, 0xf9);
        // v_mov_b32 v1, v2 with SRC0_SEL `sel`, v2 = 0: the select of 0 is 0 in every select, so the load at v1 reaches 16 bytes.
        for sel in 0..=7u32 {
            let want = if sel == 7 { None } else { Some(16) };
            assert_eq!(reach_after(&[set2, mov, 2 | 6 << 8 | sel << 16]), want, "known 0, sel {sel}");
            assert_eq!(reach_after(&[set2, mov, 2 | 6 << 8 | sel << 16 | 1 << 19]), None, "known 0, sel {sel} with SEXT");
        }
        // v2 holds nothing known (no write): a byte is below 2^8, a word below 2^16; a dword and the reserved select give nothing.
        for sel in 0..=7u32 {
            let want = match sel {
                0..=3 => Some(0xFF + 16),
                4 | 5 => Some(0xFFFF + 16),
                _ => None,
            };
            assert_eq!(reach_after(&[mov, 2 | 6 << 8 | sel << 16]), want, "unknown, sel {sel}");
            assert_eq!(reach_after(&[mov, 2 | 6 << 8 | sel << 16 | 1 << 19]), None, "unknown, sel {sel} with SEXT");
        }
        // A byte above the value: v2 = 5, BYTE_1 is 0, WORD_0 is 5, BYTE_0 is 5.
        let set5 = vop1("v_mov_b32", 2, 133);
        assert_eq!(reach_after(&[set5, mov, 2 | 6 << 8 | 1 << 16]), Some(16));
        assert_eq!(reach_after(&[set5, mov, 2 | 6 << 8 | 4 << 16]), Some(21));
        assert_eq!(reach_after(&[set5, mov, 2 | 6 << 8]), Some(21));
        // VOP2 SRC1_SEL: v_mul_u32_u24 v1, 48, v2 with the byte 0 or the word 0 of the unknown v2: 48 * 255 and 48 * 65535 plus the load's 16 bytes.
        let mul = |sel1: u32| [tab_op(crate::tables::VOP2, "v_mul_u32_u24") << 25 | 1 << 17 | 2 << 9 | 0xf9, (128 + 48) | 6 << 8 | 6 << 16 | 1 << 23 | sel1 << 24];
        let m = mul(0);
        assert_eq!(reach_after(&[m[0], m[1]]), Some(48 * 0xFF + 16));
        let m = mul(4);
        assert_eq!(reach_after(&[m[0], m[1]]), Some(48 * 0xFFFF + 16));
        let m = mul(6);
        assert_eq!(reach_after(&[m[0], m[1]]), None, "a dword of an unknown register");
    }

    /// Row covvgt4td-R1: a VGPR the stage's front end fills (`Seeds::front_vgpr`, the evaluation stage's v7, the patch's index in its group) is bounded in
    /// every lane that runs, and no other register is: `v_lshlrev_b32 v1, 4, v7` reaches 254 * 16 + 16 bytes; the same program with no seed, and v8 with the
    /// seed on v7, reach nothing. Cost: one piece per analysis, at plan time.
    #[test]
    fn a_front_vgpr_seed_bounds_its_register_and_no_other() {
        let shl = |vsrc1: u32| tab_op(crate::tables::VOP2, "v_lshlrev_b32") << 25 | 1 << 17 | (vsrc1 - 256) << 9 | 132;
        let seeds = |reg: u16, max: u32| Seeds { front_vgpr: Some((reg, max)), ..Default::default() };
        assert_eq!(reach_seeded(&[shl(256 + 7)], Some(&seeds(7, 254))), Some(254 * 16 + 16));
        assert_eq!(reach_seeded(&[shl(256 + 7)], Some(&seeds(7, 0))), Some(16));
        // Must change nothing: no seed, the plain analysis, and the other register.
        assert_eq!(reach_seeded(&[shl(256 + 7)], Some(&Seeds::default())), None);
        assert_eq!(reach_after(&[shl(256 + 7)]), None);
        assert_eq!(reach_seeded(&[shl(256 + 8)], Some(&seeds(7, 254))), None);
        // A write replaces the seed: v7 = 3 after the front end's value.
        assert_eq!(reach_seeded(&[vop1("v_mov_b32", 7, 131), shl(256 + 7)], Some(&seeds(7, 254))), Some(3 * 16 + 16));
    }

    /// Row proof-0035: the value range of a VALU result is followed only for the listed integer ops (`alu_range`): `v_add_u32` of 0 and 4 is 4
    /// and the load reaches 20 bytes; the float add, the int24 multiply-add and a float-to-int conversion give an unknown range, so the address
    /// built from them has no reach.
    #[test]
    fn a_valu_result_outside_the_followed_integer_ops_has_no_range() {
        let set = vop1("v_mov_b32", 1, 128);
        // VOP2 v_add_u32 v1, 4, v1; v_add_f32 v1, 4, v1.
        let vop2 = |name: &str| tab_op(crate::tables::VOP2, name) << 25 | 1 << 17 | 257 << 9 | 132;
        assert_eq!(reach_after(&[set, vop2("v_add_u32")]), Some(20));
        assert_eq!(reach_after(&[set, vop2("v_add_f32")]), None);
        // v_cvt_u32_f32 v1, v1 (VOP1).
        assert_eq!(reach_after(&[set, vop1("v_cvt_u32_f32", 1, 257)]), None);
        // v_mad_i32_i24 v1, v1, v1, 0 (VOP3: v1 * v1 + 0 in 24-bit signed products).
        let mad = [0xd500_0000 | tab_op(crate::tables::VOP3, "v_mad_i32_i24") << 16 | 1, 257 | 257 << 9 | 128 << 18];
        assert_eq!(reach_after(&[set, mad[0], mad[1]]), None);
    }

    /// Row proof-0042: a VGPR is tracked only if it can reach a global address, a buffer index or offset, a readfirstlane source or a 2D-array
    /// slice (`relevant_vgprs`); the address of a FLAT or SCRATCH access and the registers of an LDS write are not tracked, and a program with
    /// none of the tracked uses tracks nothing (`None`).
    #[test]
    fn only_the_registers_that_reach_a_tracked_use_are_tracked() {
        // v_mov_b32 v1, 0; v_mov_b32 v5, 3; global_load_dword v1, v1, s48 offset:12; ds_write_b32 v5, v6;
        // flat_load_dword v6, v[7:8]; s_endpgm.
        let flat = 0xdc00_0000 | tab_op(crate::tables::FLAT, "flat_load_dword") << 18;
        let words = [vop1("v_mov_b32", 1, 128), vop1("v_mov_b32", 5, 131), 0xdc30_800c, 0x0130_0001, 0xd834_0000, 0x0000_0605, flat, 0x0600_0007, 0xbf81_0000];
        let code = crate::decode_program(&words).unwrap();
        let names: Vec<_> = code.iter().map(|i| i.name().unwrap_or("")).collect();
        assert_eq!(&names[2..6], ["global_load_dword", "ds_write_b32", "flat_load_dword", "s_endpgm"], "{names:?}");
        let live = relevant_vgprs(&code).expect("a global access takes its address register");
        assert!(live[1], "the global address");
        assert!(!live[5] && !live[6], "the LDS write's registers");
        assert!(!live[7] && !live[8], "the FLAT address pair");
        // Without the global load nothing is tracked.
        let none = crate::decode_program(&[vop1("v_mov_b32", 5, 131), 0xd834_0000, 0x0000_0605, flat, 0x0600_0007, 0xbf81_0000]).unwrap();
        assert!(relevant_vgprs(&none).is_none());
    }

    /// Row proof-0040: the limits (`MAX_ATOMS` 14, `MAX_CUBES` 48, `MAX_LITS` 400, `MAX_REG_PIECES` 24, `MAX_PIECES` 512, and the truth-table
    /// `BUDGET`): past each of them the question is not answered or the fact is dropped (never a wrong claim): 15 atoms build no truth table, 49 cubes
    /// or 401 literals build no set, a register keeps 24 pieces and the analysis 512, and a spent budget answers no question.
    #[test]
    fn the_lane_facts_drop_what_passes_their_limits() {
        // Atoms: 14 build a table, 15 do not.
        let a = atoms(15);
        assert!(Tables::new(&a[..14].iter().collect::<Vec<_>>()).is_some());
        assert!(Tables::new(&a.iter().collect::<Vec<_>>()).is_none());
        // Cubes: x0 | x1 | ... has one cube each: 48 build, the 49th does not.
        let mut acc = Set::empty();
        for i in 0..48 {
            acc = acc.or(&Set::atom(4 * i)).unwrap();
        }
        assert!(acc.or(&Set::atom(4 * 48)).is_none());
        // Literals: nine-atom cubes cost 10 each: 40 of them are 400 literals (built), the 41st is not.
        let cube = |k: u32| (0..9).fold(Set::full(), |c, j| c.and(&Set::atom(4 * (9 * k + j))).unwrap());
        let mut acc = Set::empty();
        for k in 0..40 {
            acc = acc.or(&cube(k)).unwrap();
        }
        assert!(acc.or(&cube(40)).is_none());
        // Pieces: one register keeps 24 and the analysis 512.
        let mut l = Lanes::new(Some(vec![true; 256]), false, &Seeds::default(), None);
        for i in 0..40 {
            l.write_range(1, &Set::atom(4 * i), Some((i, i)));
        }
        assert_eq!(l.pieces.iter().filter(|p| p.reg == 1).count(), MAX_REG_PIECES);
        for r in 2..40u16 {
            for i in 0..30 {
                l.write_range(r, &Set::atom(1000 + 4 * (u32::from(r) * 30 + i)), Some((0, 0)));
            }
        }
        assert!(l.pieces.len() <= MAX_PIECES, "{}", l.pieces.len());
        // The budget: a table question is answered, the whole budget then spent, and the next question is not answered.
        let (x, y) = (Set::atom(0), Set::atom(4));
        assert!(l.tt(&[&x, &y], |_, _| ()).is_some());
        assert!(!l.charge(BUDGET + 1));
        assert!(l.tt(&[&x, &y], |_, _| ()).is_none());
    }
}
