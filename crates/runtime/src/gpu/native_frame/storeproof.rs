//! A proof, once per program, of which texels of a storage image its `image_store`s overwrite, as a rectangle of the launch.
//!
//! The write ledger proves a (level, layer) only for the texels recorded writes overwrote (`images/cover.rs`). A dispatch
//! overwrites a rectangle of a storage image when a store's coordinate is the thread's own grid position and nothing narrows
//! the threads that reach it but a bound the program names. The proof is a walk over the decoded program in address order that
//! follows the value of each register it has a rule for and forgets what an instruction it has no rule for may have written
//! (exactly the registers the instruction names as its destination, by its width, and the scalar registers it names):
//!
//! - a value is `tgid * a + tid * b + c` (an affine form of one axis's workgroup id and thread id and a constant) or a user SGPR;
//!   the rules are the adds, shifts and multiplies of it by a constant (`v_add_u32`, `v_add3_u32`, `v_lshlrev_b32`,
//!   `v_lshl_add_u32`, `v_add_lshl_u32`, `v_mul_u32_u24`, `v_mad_u32_u24`, `v_mul_lo_u32`, `s_add_u32`, `s_lshl_b32`, `s_mul_i32`,
//!   the moves); every step is checked, an overflow is unknown. The coordinate of an axis is `(workgroup id << k) + thread id`
//!   of one axis. The initial state is the AMD RDNA2 ISA's (user SGPRs first, then the workgroup ids
//!   `COMPUTE_PGM_RSRC2.tgid_x_en` and the following enables name, in order; VGPR0, 1, 2 are the thread id in the group, X, Y, Z:
//!   "Initial Wave State"), which is also how the translator numbers them (`rdna/src/translate/mem.rs`);
//! - EXEC is a lower bound of the threads that are active: the threads whose coordinates meet a list of bounds (`Some(guards)`;
//!   the empty list is every thread) or nothing known (`None`). It is narrowed by `v_cmp_lt_u32` / `v_cmp_gt_u32` of a coordinate
//!   against an inline constant or a user SGPR (compare, then `s_and_saveexec_b64` or `s_and_b64` into EXEC, or `v_cmpx_lt_u32` /
//!   `v_cmpx_gt_u32` itself: "The EXEC mask determines which threads execute an instruction", ISA 3.x, and VOPC `cmpx` writes its
//!   result to EXEC), by any other `cmpx` (nothing known after it), and set again by `s_mov_b64 exec, -1` (every thread: the
//!   64-bit inline constant -1 is sign extended to all ones), by `s_mov_b64 exec, <a mask the walk holds>` and by the restore of a
//!   `s_and_saveexec_b64` (`s_or_b64 exec, exec, <the saved EXEC>`); any other write of EXEC ends the proof (nothing known after it);
//! - a VGPR written while a thread was not known to be active holds the written value only for the threads that were active. Such
//!   a register is marked, and every write of EXEC that is not a narrowing makes it unknown again (a thread active at a later store
//!   may not have been active at the write);
//! - the only branch is a forward `s_cbranch_execz`: it skips code only when no thread is active, which writes nothing. The state at
//!   its target is the join of the state the code before it falls through with and the state at each branch to it: a register
//!   keeps its value when every path agrees, else it is unknown; EXEC keeps the bounds of the path that falls through only when
//!   they include every bound at the branch (a thread that meets them all cannot be in a wave that took the branch), else nothing
//!   is known. A target nothing falls into (code after `s_endpgm`) takes the state at its branches;
//! - a store of dimension 2D, 1D or 2D array, no packed address: it writes the whole texel (ISA, MIMG: for a write, "missing
//!   components get 0"), so its DMASK narrows nothing of the cover. `image_store_mip` names its level after the coordinates
//!   (ISA, MIMG: "2D x y lod"); a store whose level is a constant or a user SGPR proves the rectangle of that level.
//!
//! A store that does not meet all of these proves nothing: it is still a write (the ledger records it), and a read of the
//! texels it covers keeps the name it had. Nothing is guessed: a value the walk cannot name is unknown.
//!
//! [`dispatch_rects`] then answers, for one dispatch of a proved program, the rectangle of each layer and level its stores
//! overwrite. Cost: compile time only for the proof (linear in the program: one pass, a state of 128 + 256 registers copied at each
//! branch and join); per dispatch a few integer operations per proven store.

use super::mipproof::{effect, Effect};
use rdna::analysis::Plan;
use rdna::{Enc, Ext, Inst};
use std::collections::BTreeMap;

pub const BRANCH: &str = "store_proof_branch";
pub const INDIRECT_JUMP: &str = "store_proof_indirect_jump";

/// A bound the program compares a coordinate with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bound {
    Const(u32),
    /// User SGPR `n` (the dispatch's user data word `n`).
    User(u16),
}

/// The coordinate `(workgroup id of `axis` << shift) + thread id of `axis`` of one image axis, and the bound that narrows its
/// threads (`coordinate < bound`), if any.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Grid {
    pub axis: u8,
    pub shift: u32,
    pub bound: Option<Bound>,
}

/// The slice a store writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Slice {
    /// A plain 2D or 1D store: the view's one layer.
    Plane,
    /// An array store at this slice of the view.
    Const(u32),
    User(u16),
    /// The workgroup id of this axis (an array store whose slice is the group's own): layer `g` for every group `g` of the launch.
    Group(u8),
}

/// The mip level a store writes, counted from the T#'s base level.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Level {
    /// `image_store`: the base level.
    Base,
    /// `image_store_mip` at a constant level.
    Const(u32),
    /// `image_store_mip` at a level in user SGPR `n`.
    User(u16),
}

/// One store proved to overwrite the rectangle its grids name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StoreShape {
    pub x: Grid,
    /// None: a 1D store (one row).
    pub y: Option<Grid>,
    pub slice: Slice,
    pub level: Level,
}

/// `tg * tg_mul + tid * tid_mul + add` of one axis's workgroup id and thread id (an absent term has a zero multiplier).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Aff {
    tg: Option<u8>,
    tg_mul: u32,
    tid: Option<u8>,
    tid_mul: u32,
    add: u32,
}

impl Aff {
    fn konst(add: u32) -> Aff {
        Aff { tg: None, tg_mul: 0, tid: None, tid_mul: 0, add }
    }
    fn tgid(axis: u8) -> Aff {
        Aff { tg: Some(axis), tg_mul: 1, ..Aff::konst(0) }
    }
    fn tid(axis: u8) -> Aff {
        Aff { tid: Some(axis), tid_mul: 1, ..Aff::konst(0) }
    }
    fn as_const(&self) -> Option<u32> {
        (self.tg.is_none() && self.tid.is_none()).then_some(self.add)
    }
    fn plus(self, o: Aff) -> Option<Aff> {
        let term = |a: Option<u8>, am: u32, b: Option<u8>, bm: u32| -> Option<(Option<u8>, u32)> {
            match (a, b) {
                (None, None) => Some((None, 0)),
                (Some(x), None) => Some((Some(x), am)),
                (None, Some(y)) => Some((Some(y), bm)),
                (Some(x), Some(y)) if x == y => Some((Some(x), am.checked_add(bm)?)),
                _ => None,
            }
        };
        let (tg, tg_mul) = term(self.tg, self.tg_mul, o.tg, o.tg_mul)?;
        let (tid, tid_mul) = term(self.tid, self.tid_mul, o.tid, o.tid_mul)?;
        Some(Aff { tg, tg_mul, tid, tid_mul, add: self.add.checked_add(o.add)? })
    }
    fn times(self, c: u32) -> Option<Aff> {
        if c == 0 {
            return Some(Aff::konst(0));
        }
        Some(Aff {
            tg: self.tg,
            tg_mul: self.tg_mul.checked_mul(c)?,
            tid: self.tid,
            tid_mul: self.tid_mul.checked_mul(c)?,
            add: self.add.checked_mul(c)?,
        })
    }
    fn shl(self, k: u32) -> Option<Aff> {
        if k >= 32 { None } else { self.times(1u32 << k) }
    }
    /// The coordinate `(tgid << shift) + tid` of one axis.
    fn grid(&self) -> Option<(u8, u32)> {
        match (self.tg, self.tid) {
            (Some(a), Some(b)) if a == b && self.tid_mul == 1 && self.add == 0 && self.tg_mul.is_power_of_two() => Some((a, self.tg_mul.trailing_zeros())),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Sym {
    Unknown,
    User(u16),
    Aff(Aff),
}

type Guard = (u8, u32, Bound);

/// The threads known to be active: those whose coordinates meet every bound of `Some(guards)` (the empty list: every thread), or
/// None when no thread is known to be.
type Exec = Option<Vec<Guard>>;

/// What a scalar register pair (named by its first register) holds that the walk follows.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Pair {
    /// A compare's result: the threads active when it was made that met its bound (these bounds, with those of EXEC then).
    Mask(Vec<Guard>),
    /// The EXEC an `s_and_saveexec_b64` saved.
    Saved(Exec),
}

fn constant(i: &Inst, code: u16) -> Option<u32> {
    match code {
        128..=192 => Some(u32::from(code - 128)),
        193..=208 => Some((-i32::from(code - 192)) as u32),
        rdna::OP_LITERAL => i.lit,
        _ => None,
    }
}

/// The address VGPR `k` of an image instruction (`Inst::mimg_addr_vgpr`).
fn addr(i: &Inst, k: u32) -> usize {
    i.mimg_addr_vgpr(k) as usize
}

fn union(a: &[Guard], b: &[Guard]) -> Vec<Guard> {
    let mut out = a.to_vec();
    for g in b {
        if !out.contains(g) {
            out.push(*g);
        }
    }
    out
}

#[derive(Clone)]
struct State {
    sgpr: Vec<Sym>,
    vgpr: Vec<Sym>,
    pairs: Vec<Option<Pair>>,
    /// A VGPR written while EXEC was not known to be every thread: it holds the value only for the threads that were active.
    dirty: Vec<bool>,
    exec: Exec,
}

impl State {
    fn initial(rsrc2: u32) -> State {
        let user = (rsrc2 >> 1) & 0x1F;
        let mut sgpr = vec![Sym::Unknown; 128];
        for n in 0..user.min(106) {
            sgpr[n as usize] = Sym::User(n as u16);
        }
        let mut at = user as usize;
        for k in 0..3u8 {
            if rsrc2 & (1 << (7 + k)) != 0 {
                if at < 106 {
                    sgpr[at] = Sym::Aff(Aff::tgid(k));
                }
                at += 1;
            }
        }
        let mut vgpr = vec![Sym::Unknown; 256];
        for k in 0..=((rsrc2 >> 11) & 3).min(2) {
            vgpr[k as usize] = Sym::Aff(Aff::tid(k as u8));
        }
        State { sgpr, vgpr, pairs: vec![None; 128], dirty: vec![false; 256], exec: Some(Vec::new()) }
    }

    fn forget_all(&mut self) {
        self.sgpr.iter_mut().for_each(|s| *s = Sym::Unknown);
        self.vgpr.iter_mut().for_each(|s| *s = Sym::Unknown);
        self.pairs.iter_mut().for_each(|m| *m = None);
        self.dirty.iter_mut().for_each(|d| *d = false);
        self.exec = None;
    }

    fn forget_sgprs(&mut self, lo: usize, n: usize) {
        for r in lo.saturating_sub(1)..(lo + n).min(128) {
            if r >= lo {
                self.sgpr[r] = Sym::Unknown;
            }
            self.pairs[r] = None;
        }
    }

    fn forget_vgprs(&mut self, lo: usize, n: usize) {
        for r in lo..(lo + n).min(256) {
            self.vgpr[r] = Sym::Unknown;
            self.dirty[r] = false;
        }
    }

    fn set_vgpr(&mut self, r: usize, v: Sym) {
        if r < 256 {
            self.vgpr[r] = v;
            self.dirty[r] = self.exec.as_ref().map_or(true, |g| !g.is_empty());
        }
    }

    /// EXEC is written to something that is not a narrowing of what it was: a thread active after may not have been active at
    /// the write of a register that was written while EXEC was narrower.
    fn set_exec(&mut self, exec: Exec) {
        for r in 0..256 {
            if self.dirty[r] {
                self.vgpr[r] = Sym::Unknown;
                self.dirty[r] = false;
            }
        }
        self.exec = exec;
    }

    /// EXEC is narrowed by a mask whose bounds are `with` (None: by something not known).
    fn narrow(&mut self, with: Option<&[Guard]>) {
        self.exec = match (self.exec.take(), with) {
            (Some(now), Some(w)) => Some(union(&now, w)),
            _ => None,
        };
    }

    fn value(&self, i: &Inst, code: u16) -> Sym {
        match code {
            0..=105 => self.sgpr[code as usize],
            128..=192 | 193..=208 | rdna::OP_LITERAL => constant(i, code).map_or(Sym::Unknown, |c| Sym::Aff(Aff::konst(c))),
            c if c >= rdna::OP_VGPR0 => self.vgpr.get((c - rdna::OP_VGPR0) as usize).copied().unwrap_or(Sym::Unknown),
            _ => Sym::Unknown,
        }
    }

    fn aff(&self, i: &Inst, code: u16) -> Option<Aff> {
        match self.value(i, code) {
            Sym::Aff(a) => Some(a),
            _ => None,
        }
    }

    /// The join of the state a path falls through with (`self`) and the state at a branch to the same place (`taken`).
    fn join(&mut self, taken: &State) {
        self.join_regs(taken);
        // A wave takes the branch only when no thread is active at it, so no thread that meets every bound there is in it; the
        // threads known active after the fall-through meet them all (and so are not in a wave that took it) only when the bounds
        // there include the bounds at the branch.
        self.exec = match (self.exec.take(), &taken.exec) {
            (Some(f), Some(b)) if b.iter().all(|g| f.contains(g)) => Some(f),
            _ => None,
        };
    }

    /// The join of the states at two branches to the same place: a thread that meets the bounds of both is in no wave that took
    /// either.
    fn join_branches(&mut self, other: &State) {
        self.join_regs(other);
        self.exec = match (self.exec.take(), &other.exec) {
            (Some(a), Some(b)) => Some(union(&a, b)),
            _ => None,
        };
    }

    fn join_regs(&mut self, taken: &State) {
        for r in 0..self.sgpr.len() {
            if self.sgpr[r] != taken.sgpr[r] {
                self.sgpr[r] = Sym::Unknown;
            }
            if self.pairs[r] != taken.pairs[r] {
                self.pairs[r] = None;
            }
        }
        for r in 0..self.vgpr.len() {
            if self.vgpr[r] != taken.vgpr[r] {
                self.vgpr[r] = Sym::Unknown;
            }
            self.dirty[r] |= taken.dirty[r];
        }
    }
}

fn plain_vop3(i: &Inst) -> bool {
    i.enc != Enc::Vop3 || (i.vop3_abs() == 0 && i.vop3_neg() == 0 && !i.vop3_clamp() && i.vop3_omod() == 0 && i.vop3_opsel() == 0)
}

fn bound_of(s: Sym) -> Option<Bound> {
    match s {
        Sym::Aff(a) => a.as_const().map(Bound::Const),
        Sym::User(n) => Some(Bound::User(n)),
        Sym::Unknown => None,
    }
}

/// How many VGPRs an instruction writes from its destination: what the walk must forget of it. A conservative count where the
/// instruction's result width is not by its name (a name not read is as wide as the widest).
pub(super) fn vgprs_written(i: &Inst, name: &str) -> usize {
    match i.enc {
        Enc::Sopp | Enc::Sopc | Enc::Sop1 | Enc::Sop2 | Enc::Sopk | Enc::Smem | Enc::Vopc => 0,
        Enc::Vop1 | Enc::Vop2 | Enc::Vop3 | Enc::Vop3p => {
            // A compare writes scalar registers only.
            if name.starts_with("v_cmp") {
                0
            } else if name.contains("qsad") {
                4
            } else if name.contains("64") {
                2
            } else {
                1
            }
        }
        Enc::Ds => {
            // The loads and the atomics that return (ISA, DS): one dword by their size, two for the paired forms and 64 bit,
            // three and four for the wide forms. Stores write none.
            if name.starts_with("ds_write") || name.starts_with("ds_store") {
                return 0;
            }
            let wide = if name.contains("b128") {
                4
            } else if name.contains("b96") {
                3
            } else if name.contains("64") {
                2
            } else if name.contains("32") || name.contains("16") || name.contains("u8") || name.contains("i8") || name.contains("b8") {
                1
            } else {
                return 8;
            };
            let pair = name.contains("read2") || name.contains("ld2") || name.contains("wrxchg2");
            if pair { 2 * wide } else { wide }
        }
        Enc::Mubuf | Enc::Mtbuf => {
            if name.contains("_store") {
                return 0;
            }
            let comps = if name.ends_with("xyzw") || name.ends_with("x4") {
                4
            } else if name.ends_with("xyz") || name.ends_with("x3") {
                3
            } else if name.ends_with("xy") || name.ends_with("x2") {
                2
            } else {
                1
            };
            // The status dword of tfe (word 1 bit 23, "TFE [55]").
            comps + rdna::bits(i.w1, 23, 1) as usize
        }
        Enc::Mimg => {
            if name.starts_with("image_store") {
                return 0;
            }
            let comps = if name.starts_with("image_gather4") { 4 } else { (i.mimg_dmask().count_ones() as usize).max(1) };
            // Plus the status dwords of tfe and lwe (word 0 bits 16 and 17, "TFE [16]", "LWE [17]").
            comps + rdna::bits(i.w0, 16, 2).count_ones() as usize
        }
        Enc::Flat | Enc::Global | Enc::Scratch => {
            if name.contains("_store") {
                0
            } else if name.ends_with("x4") {
                4
            } else if name.ends_with("x3") {
                3
            } else if name.ends_with("x2") {
                2
            } else {
                1
            }
        }
        _ => 8,
    }
}

/// The stores of `insts` to image resource `res` of `plan` that overwrite a rectangle of the launch, for a program run with
/// COMPUTE_PGM_RSRC2 `rsrc2`; an error when the code's control flow is not one the walk can follow at all.
pub fn prove(insts: &[Inst], plan: &Plan, res: usize, rsrc2: u32) -> Result<Vec<StoreShape>, &'static str> {
    for i in insts {
        let name = i.name().unwrap_or("");
        if matches!(name, "s_setpc_b64" | "s_swappc_b64" | "s_call_b64" | "s_rfe_b64") {
            return Err(INDIRECT_JUMP);
        }
        if let Some(t) = i.branch_target() {
            if name != "s_cbranch_execz" || t <= i.pc {
                return Err(BRANCH);
            }
        }
    }
    let mut st = State::initial(rsrc2);
    let mut shapes: Vec<StoreShape> = Vec::new();
    let mut dead = false;
    // The states at the branches to each forward target, joined.
    let mut pending: BTreeMap<u32, State> = BTreeMap::new();
    for i in insts {
        if let Some(taken) = pending.remove(&i.pc) {
            if dead {
                st = taken;
                dead = false;
            } else {
                st.join(&taken);
            }
        }
        if dead {
            continue;
        }
        let name = i.base_name().unwrap_or("");
        if i.is_endpgm() {
            dead = true;
            continue;
        }
        if let Some(t) = i.branch_target() {
            // The forward `s_cbranch_execz`: skips code only when no thread is active.
            match pending.get_mut(&t) {
                Some(p) => p.join_branches(&st),
                None => {
                    pending.insert(t, st.clone());
                }
            }
            continue;
        }
        if scalar_or_vector_rule(i, name, &mut st) {
            continue;
        }
        if i.enc == Enc::Mimg && matches!(name, "image_store" | "image_store_mip") && plan.inst_res.get(&i.pc).is_some_and(|&(r, _)| r == res) {
            if let (Some(shape), Some(guards)) = (store_shape(i, name, &st), st.exec.as_ref()) {
                if let Some(shape) = narrowed(shape, guards) {
                    shapes.push(shape);
                }
            }
        }
        // What the instruction may have written.
        let hits_exec = if i.enc == Enc::Smem { name.is_empty() || (i.sdst() <= 127 && usize::from(i.sdst()) + smem_width(name) > 126) } else { effect(i) == Effect::All };
        if hits_exec {
            st.forget_all();
        } else {
            let n = vgprs_written(i, name);
            st.forget_vgprs(i.vdst() as usize, n);
        }
        match i.enc {
            Enc::Sop1 | Enc::Sop2 | Enc::Sopk => st.forget_sgprs(i.sdst() as usize, 2),
            Enc::Smem => st.forget_sgprs(i.sdst() as usize, smem_width(name)),
            Enc::Vopc => {
                st.forget_sgprs(rdna::OP_VCC_LO as usize, 2);
                if let Some(d) = i.sdwa_sdst() {
                    st.forget_sgprs(d as usize, 2);
                }
            }
            Enc::Vop3 if name.starts_with("v_cmp") => st.forget_sgprs(i.vdst() as usize, 2),
            Enc::Vop3 if i.is_vop3b() => st.forget_sgprs(i.vop3_sdst() as usize, 2),
            Enc::Vop1 | Enc::Vop2 | Enc::Vop3 | Enc::Vop3p => st.forget_sgprs(rdna::OP_VCC_LO as usize, 2),
            _ => {}
        }
        if name.starts_with("v_swap") || name.contains("movrel") || name.contains("lane") {
            st.forget_all();
        }
    }
    Ok(shapes)
}

/// The registers a scalar memory load writes (ISA, SMEM: `s_load_dword`, `x2`, `x4`, `x8`, `x16` dwords); a name not read is as
/// wide as the widest.
pub(super) fn smem_width(name: &str) -> usize {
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
        16
    }
}

/// The instructions the walk has a rule for (values, compares, EXEC). Returns whether it handled `i` (nothing more to forget).
fn scalar_or_vector_rule(i: &Inst, name: &str, st: &mut State) -> bool {
    let vdst = i.vdst() as usize;
    let vop = |e: Enc| matches!(e, Enc::Vop2 | Enc::Vop3);
    match (i.enc, name) {
        (Enc::Vop1 | Enc::Vop3, "v_mov_b32") if plain_vop3(i) && i.ext == Ext::None => {
            let v = st.value(i, i.src(0));
            st.set_vgpr(vdst, v);
            true
        }
        (e, "v_add_u32" | "v_add_nc_u32") if vop(e) && plain_vop3(i) && i.ext == Ext::None => {
            let v = st.aff(i, i.src(0)).zip(st.aff(i, i.src(1))).and_then(|(a, b)| a.plus(b));
            st.set_vgpr(vdst, v.map_or(Sym::Unknown, Sym::Aff));
            true
        }
        (Enc::Vop3, "v_add3_u32") if plain_vop3(i) => {
            let v = (|| st.aff(i, i.src(0))?.plus(st.aff(i, i.src(1))?)?.plus(st.aff(i, i.src(2))?))();
            st.set_vgpr(vdst, v.map_or(Sym::Unknown, Sym::Aff));
            true
        }
        (e, "v_lshlrev_b32") if vop(e) && plain_vop3(i) && i.ext == Ext::None => {
            let v = (|| st.aff(i, i.src(1))?.shl(st.aff(i, i.src(0))?.as_const()?))();
            st.set_vgpr(vdst, v.map_or(Sym::Unknown, Sym::Aff));
            true
        }
        (Enc::Vop3, "v_lshl_add_u32") if plain_vop3(i) => {
            let v = (|| st.aff(i, i.src(0))?.shl(st.aff(i, i.src(1))?.as_const()?)?.plus(st.aff(i, i.src(2))?))();
            st.set_vgpr(vdst, v.map_or(Sym::Unknown, Sym::Aff));
            true
        }
        (Enc::Vop3, "v_add_lshl_u32") if plain_vop3(i) => {
            let v = (|| st.aff(i, i.src(0))?.plus(st.aff(i, i.src(1))?)?.shl(st.aff(i, i.src(2))?.as_const()?))();
            st.set_vgpr(vdst, v.map_or(Sym::Unknown, Sym::Aff));
            true
        }
        // The 24-bit multiplies are exact when both operands are below 2^24; a launch that names a coordinate that large proves
        // nothing (`dispatch_rects`).
        (e, "v_mul_u32_u24") if vop(e) && plain_vop3(i) && i.ext == Ext::None => {
            let v = (|| mul_const(st.aff(i, i.src(0))?, st.aff(i, i.src(1))?))();
            st.set_vgpr(vdst, v.map_or(Sym::Unknown, Sym::Aff));
            true
        }
        (Enc::Vop3, "v_mul_lo_u32") if plain_vop3(i) => {
            let v = (|| mul_const(st.aff(i, i.src(0))?, st.aff(i, i.src(1))?))();
            st.set_vgpr(vdst, v.map_or(Sym::Unknown, Sym::Aff));
            true
        }
        (Enc::Vop3, "v_mad_u32_u24") if plain_vop3(i) => {
            let v = (|| mul_const(st.aff(i, i.src(0))?, st.aff(i, i.src(1))?)?.plus(st.aff(i, i.src(2))?))();
            st.set_vgpr(vdst, v.map_or(Sym::Unknown, Sym::Aff));
            true
        }
        // A scalar value: one register.
        (Enc::Sop1, "s_mov_b32") => {
            let v = st.value(i, i.ssrc0());
            scalar_set(st, i.sdst() as usize, v);
            true
        }
        (Enc::Sop2, "s_lshl_b32") => {
            let v = (|| st.aff(i, i.ssrc0())?.shl(st.aff(i, i.ssrc1())?.as_const()?))();
            scalar_set(st, i.sdst() as usize, v.map_or(Sym::Unknown, Sym::Aff));
            true
        }
        (Enc::Sop2, "s_add_u32" | "s_add_i32") => {
            let v = st.aff(i, i.ssrc0()).zip(st.aff(i, i.ssrc1())).and_then(|(a, b)| a.plus(b));
            scalar_set(st, i.sdst() as usize, v.map_or(Sym::Unknown, Sym::Aff));
            true
        }
        (Enc::Sop2, "s_mul_i32") => {
            let v = (|| mul_const(st.aff(i, i.ssrc0())?, st.aff(i, i.ssrc1())?))();
            scalar_set(st, i.sdst() as usize, v.map_or(Sym::Unknown, Sym::Aff));
            true
        }
        // A compare of a coordinate against a bound: a mask of the threads that meet it, made under the EXEC it is made under.
        (Enc::Vopc | Enc::Vop3, "v_cmp_lt_u32" | "v_cmp_gt_u32") if plain_vop3(i) && i.ext == Ext::None => {
            let g = guard_of(i, name, st);
            let dst = if i.enc == Enc::Vopc { usize::from(rdna::OP_VCC_LO) } else { i.vdst() as usize };
            st.forget_sgprs(dst, 2);
            if let (Some(g), Some(now), true) = (g, st.exec.clone(), dst < 126) {
                st.pairs[dst] = Some(Pair::Mask(union(&now, &[g])));
            }
            true
        }
        // The same compare, written to EXEC: it narrows what EXEC was by that mask. (`cmpx` writes EXEC, not the destination
        // of the compare: ISA, VOPC.) Any other `cmpx` narrows by something not known.
        (Enc::Vopc | Enc::Vop3, n) if n.starts_with("v_cmpx_") => {
            let g = if matches!(n, "v_cmpx_lt_u32" | "v_cmpx_gt_u32") && plain_vop3(i) && i.ext == Ext::None { guard_of(i, n.replace("cmpx", "cmp").as_str(), st) } else { None };
            st.narrow(g.as_ref().map(std::slice::from_ref));
            true
        }
        (Enc::Sop1, "s_and_saveexec_b64") => {
            // EXEC = EXEC & mask; the old EXEC goes to the destination pair.
            let (d, s) = (i.sdst(), i.ssrc0());
            let old = st.exec.clone();
            let mask = if s < 126 { st.pairs[s as usize].clone() } else { None };
            if d >= 126 || (d as usize) < 128 && d % 2 != 0 {
                st.forget_all();
                return true;
            }
            st.forget_sgprs(d as usize, 2);
            match mask {
                Some(Pair::Mask(m)) => st.narrow(Some(&m)),
                _ => st.narrow(None),
            }
            st.pairs[d as usize] = Some(Pair::Saved(old));
            true
        }
        (Enc::Sop2, "s_and_b64") if i.sdst() == rdna::OP_EXEC_LO => {
            let (a, b) = (i.ssrc0(), i.ssrc1());
            let other = if a == rdna::OP_EXEC_LO { Some(b) } else if b == rdna::OP_EXEC_LO { Some(a) } else { None };
            match other.filter(|&m| m < 126) {
                Some(m) => match st.pairs[m as usize].clone() {
                    Some(Pair::Mask(g)) => st.narrow(Some(&g)),
                    _ => st.narrow(None),
                },
                None => st.forget_all(),
            }
            true
        }
        (Enc::Sop1, "s_mov_b64") if i.sdst() == rdna::OP_EXEC_LO => {
            let s = i.ssrc0();
            let exec = if s == 193 {
                // The 64-bit inline constant -1 is all ones: every thread.
                Some(Vec::new())
            } else if s < 126 {
                match st.pairs[s as usize].clone() {
                    Some(Pair::Mask(g)) => Some(g),
                    Some(Pair::Saved(e)) => e,
                    None => None,
                }
            } else {
                None
            };
            st.set_exec(exec);
            true
        }
        // EXEC saved in a scalar pair (a plain copy): the restore of it later is `s_mov_b64 exec, <that pair>`.
        (Enc::Sop1, "s_mov_b64") if i.ssrc0() == rdna::OP_EXEC_LO && i.sdst() < 126 && i.sdst() % 2 == 0 => {
            let d = i.sdst() as usize;
            st.forget_sgprs(d, 2);
            st.pairs[d] = Some(Pair::Saved(st.exec.clone()));
            true
        }
        (Enc::Sop2, "s_or_b64") if i.sdst() == rdna::OP_EXEC_LO => {
            // The restore after a saveexec: EXEC | the EXEC it saved holds at least the threads the saved EXEC knew.
            let (a, b) = (i.ssrc0(), i.ssrc1());
            let other = if a == rdna::OP_EXEC_LO { Some(b) } else if b == rdna::OP_EXEC_LO { Some(a) } else { None };
            let exec = match other.filter(|&m| m < 126).and_then(|m| st.pairs[m as usize].clone()) {
                Some(Pair::Saved(e)) => e,
                _ => None,
            };
            st.set_exec(exec);
            true
        }
        _ => false,
    }
}

fn scalar_set(st: &mut State, d: usize, v: Sym) {
    st.forget_sgprs(d, 1);
    if d < 106 {
        st.sgpr[d] = v;
    }
}

/// `a * b` when one of them is a constant.
fn mul_const(a: Aff, b: Aff) -> Option<Aff> {
    match (a.as_const(), b.as_const()) {
        (Some(c), _) => b.times(c),
        (_, Some(c)) => a.times(c),
        _ => None,
    }
}

/// The bound a `v_cmp_lt_u32` / `v_cmp_gt_u32` (`name`) puts on a coordinate: `coordinate < bound`.
fn guard_of(i: &Inst, name: &str, st: &State) -> Option<Guard> {
    let (a, b) = (st.value(i, i.src(0)), st.value(i, i.src(1)));
    let (coord, bound) = if name == "v_cmp_lt_u32" { (a, b) } else { (b, a) };
    match (coord, bound_of(bound)) {
        (Sym::Aff(c), Some(bound)) => c.grid().map(|(axis, shift)| (axis, shift, bound)),
        _ => None,
    }
}

/// The grids, slice and level of a store (`image_store` or `image_store_mip`, no packed address), from the coordinates the walk
/// holds.
fn store_shape(i: &Inst, name: &str, st: &State) -> Option<StoreShape> {
    if i.mimg_a16() {
        return None;
    }
    let sym = |k: u32| st.vgpr.get(addr(i, k)).copied();
    let lin = |k: u32| match sym(k) {
        Some(Sym::Aff(a)) => a.grid(),
        _ => None,
    };
    let grid = |(axis, shift): (u8, u32)| Grid { axis, shift, bound: None };
    let slice_of = |k: u32| match sym(k) {
        Some(Sym::Aff(a)) if a.tg.is_some() && a.tid.is_none() && a.tg_mul == 1 && a.add == 0 => a.tg.map(Slice::Group),
        Some(Sym::Aff(a)) => a.as_const().map(Slice::Const),
        Some(Sym::User(n)) => Some(Slice::User(n)),
        _ => None,
    };
    // The coordinates, then (a mip store) its level.
    let mip = name == "image_store_mip";
    let level_of = |k: u32| -> Option<Level> {
        if !mip {
            return Some(Level::Base);
        }
        match sym(k) {
            Some(Sym::Aff(a)) => a.as_const().map(Level::Const),
            Some(Sym::User(n)) => Some(Level::User(n)),
            _ => None,
        }
    };
    match i.mimg_dim() {
        // 1D
        0 => Some(StoreShape { x: grid(lin(0)?), y: None, slice: Slice::Plane, level: level_of(1)? }),
        // 2D
        1 => {
            let (x, y) = (lin(0)?, lin(1)?);
            (x.0 != y.0).then(|| level_of(2)).flatten().map(|level| StoreShape { x: grid(x), y: Some(grid(y)), slice: Slice::Plane, level })
        }
        // 2D array
        5 => {
            let (x, y, slice) = (lin(0)?, lin(1)?, slice_of(2)?);
            // A slice that is a group id of an axis the coordinates use is not independent of them.
            let apart = !matches!(slice, Slice::Group(a) if a == x.0 || a == y.0);
            (x.0 != y.0 && apart).then(|| level_of(3)).flatten().map(|level| StoreShape { x: grid(x), y: Some(grid(y)), slice, level })
        }
        _ => None,
    }
}

/// The shape with the bounds the compares since the program began put on its coordinates, or None when a compare narrows the
/// threads by something the store's coordinates are not (the narrowing is then not known to leave the rectangle).
fn narrowed(mut shape: StoreShape, guards: &[(u8, u32, Bound)]) -> Option<StoreShape> {
    let mut used = vec![false; guards.len()];
    let mut bound_of = |g: &mut Grid| -> Option<()> {
        for (k, &(axis, shift, b)) in guards.iter().enumerate() {
            if (axis, shift) != (g.axis, g.shift) {
                continue;
            }
            used[k] = true;
            g.bound = match (g.bound, b) {
                (None, b) => Some(b),
                (Some(Bound::Const(a)), Bound::Const(c)) => Some(Bound::Const(a.min(c))),
                // Two bounds the program names, one of them a user word: not ordered here.
                _ => return None,
            };
        }
        Some(())
    };
    bound_of(&mut shape.x)?;
    if let Some(y) = shape.y.as_mut() {
        bound_of(y)?;
    }
    used.iter().all(|&u| u).then_some(shape)
}

/// The rectangle of each layer and level one dispatch of a proved program overwrites, as (layer, level, (x0, y0, x1, y1)) in
/// texels of that level (counted from the T#'s base level). `user`: the dispatch's user data; `groups` and `local`: the launch
/// (direct, no start offset: `whole_groups`); `layers`: the view's (first layer, count). A store whose grid, bound, slice or
/// level the launch does not name proves nothing.
pub fn dispatch_rects(shapes: &[StoreShape], user: &[u32], groups: [u32; 3], local: [u32; 3], whole_groups: bool, layers: (u32, u32)) -> Vec<(u32, u32, (u32, u32, u32, u32))> {
    dispatch_rects_with::<false, _>(shapes, user, groups, local, whole_groups, layers, |_, _| {})
}

pub(super) fn dispatch_rects_with<const OBSERVE: bool, F: FnMut(&'static str, bool)>(
    shapes: &[StoreShape], user: &[u32], groups: [u32; 3], local: [u32; 3], whole_groups: bool, layers: (u32, u32),
    mut decide: F,
) -> Vec<(u32, u32, (u32, u32, u32, u32))> {
    let mut out = Vec::new();
    if !whole_groups {
        if OBSERVE { decide("rect_launch_not_whole", false); }
        return out;
    }
    let extent_of = |g: &Grid, decide: &mut F| -> Option<u32> {
        let axis = g.axis as usize;
        let l = local[axis].max(1);
        // The coordinate of the group is (group << shift) + thread. Consecutive
        // groups cover the axis only when their width matches the shift.
        if !l.is_power_of_two() {
            if OBSERVE { decide("rect_grid_local_not_power_of_two", false); }
            return None;
        }
        if l.trailing_zeros() != g.shift {
            if OBSERVE { decide("rect_grid_shift_mismatch", false); }
            return None;
        }
        if groups[axis] == 0 {
            if OBSERVE { decide("rect_grid_no_groups", false); }
            return None;
        }
        let launch_extent = u64::from(groups[axis]) * u64::from(l);
        let bound = match g.bound {
            None => launch_extent,
            Some(Bound::Const(c)) => u64::from(c),
            Some(Bound::User(k)) => {
                let Some(&count) = user.get(k as usize) else {
                    if OBSERVE { decide("rect_grid_bound_word_missing", false); }
                    return None;
                };
                u64::from(count)
            }
        };
        let n = launch_extent.min(bound);
        if n == 0 {
            if OBSERVE { decide("rect_grid_zero_extent", false); }
            return None;
        }
        // The 24-bit multiplies of the walk are exact through this endpoint.
        if n > 1 << 24 {
            if OBSERVE { decide("rect_grid_outside_exact_extent", false); }
            return None;
        }
        if OBSERVE {
            decide(if bound < launch_extent { "rect_grid_clamped" } else { "rect_grid_unclamped" }, true);
        }
        Some(n as u32)
    };
    let level_of = |level, decide: &mut F| match level {
        Level::Base => {
            if OBSERVE { decide("rect_mip_base", true); }
            Some(0)
        }
        Level::Const(level) => {
            if OBSERVE { decide("rect_mip_constant", true); }
            Some(level)
        }
        Level::User(k) => match user.get(k as usize) {
            Some(&level) => {
                if OBSERVE { decide("rect_mip_user_in_register", true); }
                Some(level)
            }
            None => {
                if OBSERVE { decide("rect_mip_word_missing", false); }
                None
            }
        },
    };
    let count = layers.1.max(1);
    for s in shapes {
        let Some(nx) = extent_of(&s.x, &mut decide) else { continue };
        let ny = match &s.y {
            Some(y) => match extent_of(y, &mut decide) {
                Some(n) => n,
                None => continue,
            },
            None => u32::MAX,
        };
        // A group slice uses the groups of its independent axis, clipped to
        // the layer count of the view. A constant or user slice names one layer.
        let slices = match s.slice {
            Slice::Group(a) => {
                let groups = groups[a as usize];
                if groups == 0 {
                    if OBSERVE { decide("rect_slice_group_empty", false); }
                    continue;
                }
                if OBSERVE {
                    decide(if groups > count { "rect_slice_group_clamped" } else { "rect_slice_group_in_range" }, true);
                }
                0..groups.min(count)
            }
            Slice::Plane if layers.1 <= 1 => {
                if OBSERVE { decide("rect_slice_plane", true); }
                0..1
            }
            Slice::Plane => {
                if OBSERVE { decide("rect_slice_plane_on_array", false); }
                continue;
            }
            Slice::Const(slice) if slice < count => {
                if OBSERVE { decide("rect_slice_constant_in_range", true); }
                slice..slice + 1
            }
            Slice::Const(_) => {
                if OBSERVE { decide("rect_slice_constant_outside_view", false); }
                continue;
            }
            Slice::User(k) => match user.get(k as usize) {
                Some(&slice) if slice < count => {
                    if OBSERVE { decide("rect_slice_user_in_range", true); }
                    slice..slice + 1
                }
                Some(_) => {
                    if OBSERVE { decide("rect_slice_user_outside_view", false); }
                    continue;
                }
                None => {
                    if OBSERVE { decide("rect_slice_word_missing", false); }
                    continue;
                }
            },
        };
        let Some(level) = level_of(s.level, &mut decide) else { continue };
        for layer in slices {
            out.push((layers.0 + layer, level, (0, 0, nx, ny)));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use rdna::tables::*;

    fn op(t: &[(u16, &str)], n: &str) -> u32 {
        t.iter().find(|(_, x)| x.split('/').next() == Some(n)).unwrap().0 as u32
    }

    /// v_lshl_add_u32 vdst, a, b, c (VOP3).
    fn lshl_add(vdst: u32, a: u32, b: u32, c: u32) -> Vec<u32> {
        vec![0xD400_0000 | (op(VOP3, "v_lshl_add_u32") << 16) | vdst, a | (b << 9) | (c << 18)]
    }

    /// v_mad_u32_u24 vdst, a, b, c (VOP3).
    fn mad24(vdst: u32, a: u32, b: u32, c: u32) -> Vec<u32> {
        vec![0xD400_0000 | (op(VOP3, "v_mad_u32_u24") << 16) | vdst, a | (b << 9) | (c << 18)]
    }

    /// VOPC e32 `name src0, vsrc1` (writes VCC); `src0` is a 9-bit source (SGPR 0..105, 128.. inline, 256.. VGPR), `vsrc1` a VGPR.
    fn vopc(name: &str, src0: u32, vsrc1: u32) -> Vec<u32> {
        vec![(0x3E << 25) | (op(VOPC, name) << 17) | (vsrc1 << 9) | src0]
    }

    /// s_and_saveexec_b64 sdst, ssrc0.
    fn saveexec(sdst: u32, ssrc0: u32) -> Vec<u32> {
        vec![0xBE80_0000 | (sdst << 16) | (op(SOP1, "s_and_saveexec_b64") << 8) | ssrc0]
    }

    /// s_cbranch_execz with `words` forward.
    fn execz(words: u32) -> Vec<u32> {
        vec![0xBF80_0000 | (op(SOPP, "s_cbranch_execz") << 16) | words]
    }

    /// `image_store` of data v8 at address VGPRs from `vaddr`, dimension `dim`, through the T# at s[0:7].
    fn store(dim: u32, vaddr: u32) -> Vec<u32> {
        vec![0xF000_0000 | (op(MIMG, "image_store") << 18) | (dim << 3) | (0xF << 8), vaddr | (8 << 8)]
    }

    const ENDPGM: u32 = 0xBF81_0000;
    /// COMPUTE_PGM_RSRC2: 8 user SGPRs (the T# in s[0:7]), tgid x and y enabled, thread ids x and y (TIDIG_COMP_CNT 1).
    const RSRC2: u32 = (8 << 1) | (1 << 7) | (1 << 8) | (1 << 11);
    const TGX: u32 = 8;
    const TGY: u32 = 9;
    const TIDX: u32 = 256;
    const TIDY: u32 = 257;

    fn prove_words(code: &[u32]) -> Result<Vec<StoreShape>, &'static str> {
        let insts = rdna::decode_program(code).unwrap();
        let plan = rdna::analysis::analyze_opts(&insts, 8, 0, false);
        // (A store no path reaches is not in the plan: any index then names no store.)
        let res = plan.resources.iter().position(|r| r.written).unwrap_or(0);
        prove(&insts, &plan, res, RSRC2)
    }

    /// x = (tgid x << 3) + tid x in v4, y = (tgid y << 3) + tid y in v5; the store reads v[4:5].
    fn coords() -> Vec<u32> {
        let mut w = lshl_add(4, TGX, 128 + 3, TIDX);
        w.extend(lshl_add(5, TGY, 128 + 3, TIDY));
        w
    }

    fn grid(axis: u8, bound: Option<Bound>) -> Grid {
        Grid { axis, shift: 3, bound }
    }

    #[test]
    fn a_store_at_the_grid_position_covers_the_launch() {
        let mut w = coords();
        w.extend(store(1, 4));
        w.push(ENDPGM);
        assert_eq!(prove_words(&w), Ok(vec![StoreShape { x: grid(0, None), y: Some(grid(1, None)), slice: Slice::Plane, level: Level::Base }]));
    }

    #[test]
    fn the_mad_form_and_the_shift_then_add_form_give_the_same_coordinate() {
        // v4 = tgid x * 8 + tid x (v_mad_u32_u24).
        let mut w = mad24(4, TGX, 128 + 8, TIDX);
        // v5 = tgid y << 3 (v_lshlrev_b32 as VOP3: src0 the shift count, src1 the value), then v5 = tid y + v5 (v_add_u32, VOP2).
        w.extend(vec![0xD400_0000 | ((0x100 + op(VOP2, "v_lshlrev_b32")) << 16) | 5, (128 + 3) | (TGY << 9)]);
        w.push((op(VOP2, "v_add_u32") << 25) | (5 << 17) | (5 << 9) | TIDY);
        w.extend(store(1, 4));
        w.push(ENDPGM);
        let got = prove_words(&w);
        assert_eq!(got, Ok(vec![StoreShape { x: grid(0, None), y: Some(grid(1, None)), slice: Slice::Plane, level: Level::Base }]), "{got:?}");
    }

    #[test]
    fn a_coordinate_that_is_not_the_grid_position_proves_nothing() {
        // x = (tgid x << 3) + tid y: the thread id of the other axis.
        let mut w = lshl_add(4, TGX, 128 + 3, TIDY);
        w.extend(lshl_add(5, TGY, 128 + 3, TIDY));
        w.extend(store(1, 4));
        w.push(ENDPGM);
        assert_eq!(prove_words(&w), Ok(Vec::new()));
        // x and y both from the x axis.
        let mut w = lshl_add(4, TGX, 128 + 3, TIDX);
        w.extend(lshl_add(5, TGX, 128 + 3, TIDX));
        w.extend(store(1, 4));
        w.push(ENDPGM);
        assert_eq!(prove_words(&w), Ok(Vec::new()));
    }

    #[test]
    fn a_coordinate_overwritten_before_the_store_proves_nothing() {
        let mut w = coords();
        // v_mov_b32 v4, 0 (VOP1 with the inline constant 0).
        w.push(0x7E00_0000 | (4 << 17) | (op(VOP1, "v_mov_b32") << 9) | 128);
        w.extend(store(1, 4));
        w.push(ENDPGM);
        assert_eq!(prove_words(&w), Ok(Vec::new()));
    }

    #[test]
    fn a_compare_guard_on_the_coordinate_gives_its_bound() {
        // vcc = (v4 < 100): v_cmp_gt_u32 vcc, 100 (literal is awkward: use the inline constant 40), v4.
        let mut w = coords();
        w.extend(vopc("v_cmp_gt_u32", 128 + 40, 4));
        w.extend(saveexec(10, rdna::OP_VCC_LO as u32));
        w.extend(execz(2));
        w.extend(store(1, 4));
        w.push(ENDPGM);
        let got = prove_words(&w);
        assert_eq!(got, Ok(vec![StoreShape { x: grid(0, Some(Bound::Const(40))), y: Some(grid(1, None)), slice: Slice::Plane, level: Level::Base }]), "{got:?}");
    }

    #[test]
    fn a_user_bound_is_a_user_word_and_a_compare_of_something_else_proves_nothing() {
        let mut w = coords();
        w.extend(vopc("v_cmp_gt_u32", 2, 5));
        w.extend(saveexec(10, rdna::OP_VCC_LO as u32));
        w.extend(store(1, 4));
        w.push(ENDPGM);
        assert_eq!(prove_words(&w), Ok(vec![StoreShape { x: grid(0, None), y: Some(grid(1, Some(Bound::User(2)))), slice: Slice::Plane, level: Level::Base }]));
        // The compare is of the thread id alone: EXEC is narrowed by something that is not the coordinate.
        let mut w = coords();
        w.extend(vopc("v_cmp_gt_u32", 128 + 4, 0));
        w.extend(saveexec(10, rdna::OP_VCC_LO as u32));
        w.extend(store(1, 4));
        w.push(ENDPGM);
        assert_eq!(prove_words(&w), Ok(Vec::new()));
    }

    #[test]
    fn a_compare_of_a_coordinate_the_store_does_not_use_proves_nothing() {
        let mut w = coords();
        w.extend(lshl_add(6, TGX, 128 + 4, TIDX));
        w.extend(vopc("v_cmp_gt_u32", 128 + 40, 6));
        w.extend(saveexec(10, rdna::OP_VCC_LO as u32));
        w.extend(store(1, 4));
        w.push(ENDPGM);
        assert_eq!(prove_words(&w), Ok(Vec::new()));
    }

    #[test]
    fn a_branch_other_than_a_forward_execz_refuses_the_proof() {
        let mut w = coords();
        // s_branch +1
        w.push(0xBF80_0000 | (op(SOPP, "s_branch") << 16) | 1);
        w.push(0xBF80_0000);
        w.extend(store(1, 4));
        w.push(ENDPGM);
        assert_eq!(prove_words(&w), Err(BRANCH));
    }

    #[test]
    fn a_store_after_a_branch_target_agreed_on_is_proven_and_one_after_the_end_of_the_program_is_not() {
        // execz skips the store and lands on a second store: nothing is known at the target.
        let mut w = coords();
        w.extend(execz(2));
        w.extend(store(1, 4));
        w.extend(store(1, 4));
        w.push(ENDPGM);
        // The target is reached by the fall-through and by the branch (taken only by a wave with no thread active at it): both agree on
        // the coordinates and on EXEC, so the second store is proven too.
        let got = prove_words(&w).unwrap();
        assert_eq!(got.len(), 2, "both stores: {got:?}");
        // A store after s_endpgm is never reached.
        let mut w = coords();
        w.push(ENDPGM);
        w.extend(store(1, 4));
        assert_eq!(prove_words(&w), Ok(Vec::new()));
    }

    #[test]
    fn an_exec_write_before_the_store_proves_nothing() {
        // s_mov_b64 exec, 0 (SOP1)
        let mut w = coords();
        w.push(0xBE80_0000 | (126 << 16) | (op(SOP1, "s_mov_b64") << 8) | 128);
        w.extend(store(1, 4));
        w.push(ENDPGM);
        assert_eq!(prove_words(&w), Ok(Vec::new()));
    }

    #[test]
    fn a_launch_names_the_rectangle_each_shape_covers() {
        let s = StoreShape { x: grid(0, None), y: Some(grid(1, None)), slice: Slice::Plane, level: Level::Base };
        // 240 x 135 groups of 8 x 8: 1920 x 1080 texels.
        let r = dispatch_rects(&[s], &[], [240, 135, 1], [8, 8, 1], true, (0, 1));
        assert_eq!(r, vec![(0, 0, (0, 0, 1920, 1080))]);
        // A launch that is not whole groups proves nothing.
        assert!(dispatch_rects(&[s], &[], [240, 135, 1], [8, 8, 1], false, (0, 1)).is_empty());
        // A group size that is not the shift's power of two proves nothing.
        assert!(dispatch_rects(&[s], &[], [240, 135, 1], [16, 4, 1], true, (0, 1)).is_empty());
        // A plain store to a view of several layers proves nothing.
        assert!(dispatch_rects(&[s], &[], [240, 135, 1], [8, 8, 1], true, (0, 6)).is_empty());
    }

    #[test]
    fn a_bound_narrows_the_rectangle_and_a_user_bound_is_read_from_the_user_data() {
        let s = StoreShape { x: grid(0, Some(Bound::Const(100))), y: Some(grid(1, Some(Bound::User(2)))), slice: Slice::Plane, level: Level::Base };
        let r = dispatch_rects(&[s], &[0, 0, 70, 0], [240, 135, 1], [8, 8, 1], true, (3, 1));
        assert_eq!(r, vec![(3, 0, (0, 0, 100, 70))]);
        // A user word the dispatch does not hold proves nothing.
        assert!(dispatch_rects(&[s], &[0], [240, 135, 1], [8, 8, 1], true, (0, 1)).is_empty());
        // A zero bound covers no texel.
        assert!(dispatch_rects(&[s], &[0, 0, 0, 0], [240, 135, 1], [8, 8, 1], true, (0, 1)).is_empty());
    }

    #[test]
    fn a_slice_names_a_layer_of_the_view() {
        let s = StoreShape { x: grid(0, None), y: Some(grid(1, None)), slice: Slice::Const(2), level: Level::Base };
        assert_eq!(dispatch_rects(&[s], &[], [2, 2, 1], [8, 8, 1], true, (1, 4)), vec![(3, 0, (0, 0, 16, 16))]);
        assert!(dispatch_rects(&[s], &[], [2, 2, 1], [8, 8, 1], true, (1, 2)).is_empty(), "slice 2 is past a view of 2 layers");
        let u = StoreShape { slice: Slice::User(1), ..s };
        assert_eq!(dispatch_rects(&[u], &[0, 3], [2, 2, 1], [8, 8, 1], true, (0, 4)), vec![(3, 0, (0, 0, 16, 16))]);
    }

    /// SOP2 `name sdst, ssrc0, ssrc1`.
    fn sop2(name: &str, sdst: u32, ssrc0: u32, ssrc1: u32) -> Vec<u32> {
        vec![0x8000_0000 | (op(SOP2, name) << 23) | (sdst << 16) | (ssrc1 << 8) | ssrc0]
    }

    /// `s_mov_b64 exec, ssrc0`.
    fn exec_from(ssrc0: u32) -> Vec<u32> {
        vec![0xBE80_0000 | (126 << 16) | (op(SOP1, "s_mov_b64") << 8) | ssrc0]
    }

    /// VOP2 `name vdst, src0, vsrc1`.
    fn vop2(name: &str, vdst: u32, src0: u32, vsrc1: u32) -> Vec<u32> {
        vec![(op(VOP2, name) << 25) | (vdst << 17) | (vsrc1 << 9) | src0]
    }

    /// `v_mov_b32 vdst, src0` (VOP1).
    fn vmov(vdst: u32, src0: u32) -> Vec<u32> {
        vec![0x7E00_0000 | (vdst << 17) | (op(VOP1, "v_mov_b32") << 9) | src0]
    }

    const FULL: u32 = 193; // the inline constant -1

    #[test]
    fn a_scalar_shift_of_the_group_id_then_a_vector_add_of_the_thread_id_is_the_coordinate() {
        // s10 = tgid x << 3, s11 = tgid y << 3 (s_lshl_b32); v4 = s10 + tid x, v5 = s11 + tid y (v_add_u32 with an SGPR source).
        let mut w = sop2("s_lshl_b32", 10, TGX, 128 + 3);
        w.extend(sop2("s_lshl_b32", 11, TGY, 128 + 3));
        w.extend(vop2("v_add_u32", 4, 10, 0));
        w.extend(vop2("v_add_u32", 5, 11, 1));
        w.extend(store(1, 4));
        w.push(ENDPGM);
        assert_eq!(prove_words(&w), Ok(vec![StoreShape { x: grid(0, None), y: Some(grid(1, None)), slice: Slice::Plane, level: Level::Base }]));
        // The shift of a thread id (not of a group id) is not a group position.
        let mut w = sop2("s_lshl_b32", 10, TGX, 128 + 2);
        w.extend(sop2("s_lshl_b32", 11, TGY, 128 + 3));
        w.extend(vop2("v_add_u32", 4, 10, 0));
        w.extend(vop2("v_add_u32", 5, 11, 1));
        w.extend(store(1, 4));
        w.push(ENDPGM);
        let got = prove_words(&w).unwrap();
        assert_eq!(got.len(), 1, "a shift of 2 is still a coordinate (the launch decides whether the groups tile it): {got:?}");
        assert_eq!(got[0].x.shift, 2);
    }

    #[test]
    fn exec_narrowed_by_a_cmpx_and_set_to_every_thread_again_keeps_what_was_computed_before() {
        // The shape of a program that narrows EXEC to some threads for a part, skips the part when none is active, and sets EXEC back to
        // every thread: v_cmpx of something that is not the coordinate (v8), s_cbranch_execz over a write of v9, s_mov_b64 exec, -1.
        let mut w = coords();
        w.extend(vopc("v_cmpx_gt_u32", 128 + 36, 8));
        w.extend(execz(1));
        w.extend(vop2("v_mul_f32", 9, 9, 9));
        w.extend(exec_from(FULL));
        w.extend(store(1, 4));
        w.push(ENDPGM);
        let got = prove_words(&w);
        assert_eq!(got, Ok(vec![StoreShape { x: grid(0, None), y: Some(grid(1, None)), slice: Slice::Plane, level: Level::Base }]), "{got:?}");
        // The same with EXEC set from a compare mask the walk does not know (`s_mov_b64 exec, vcc` after a compare of something else), as
        // a second narrowing and a second restore.
        let mut w = coords();
        w.extend(vopc("v_cmp_gt_u32", 128 + 36, 8));
        w.extend(exec_from(rdna::OP_VCC_LO as u32));
        w.extend(execz(1));
        w.extend(vop2("v_mul_f32", 9, 9, 9));
        w.extend(exec_from(FULL));
        w.extend(store(1, 4));
        w.push(ENDPGM);
        assert_eq!(prove_words(&w).map(|s| s.len()), Ok(1));
    }

    #[test]
    fn a_store_under_exec_nothing_is_known_of_proves_nothing() {
        // v_cmpx of something that is not a coordinate, then the store with no restore.
        let mut w = coords();
        w.extend(vopc("v_cmpx_gt_u32", 128 + 36, 8));
        w.extend(store(1, 4));
        w.push(ENDPGM);
        assert_eq!(prove_words(&w), Ok(Vec::new()));
        // EXEC from a mask the walk does not know, with no restore.
        let mut w = coords();
        w.extend(vopc("v_cmp_gt_u32", 128 + 36, 8));
        w.extend(exec_from(rdna::OP_VCC_LO as u32));
        w.extend(store(1, 4));
        w.push(ENDPGM);
        assert_eq!(prove_words(&w), Ok(Vec::new()));
        // Any other write of EXEC (`s_mov_b64 exec, 0`), then the restore: the restore is a write the walk follows, and the store after
        // it is proven only by what was computed before.
        let mut w = coords();
        w.extend(exec_from(128));
        w.extend(store(1, 4));
        w.push(ENDPGM);
        assert_eq!(prove_words(&w), Ok(Vec::new()));
    }

    #[test]
    fn a_register_written_while_exec_was_narrowed_is_unknown_once_exec_is_every_thread_again() {
        // v4 is computed under a v_cmpx of something else: only the threads that were active hold it.
        let mut w = lshl_add(5, TGY, 128 + 3, TIDY);
        w.extend(vopc("v_cmpx_gt_u32", 128 + 36, 8));
        w.extend(lshl_add(4, TGX, 128 + 3, TIDX));
        w.extend(exec_from(FULL));
        w.extend(store(1, 4));
        w.push(ENDPGM);
        assert_eq!(prove_words(&w), Ok(Vec::new()));
        // Computed under a compare that is the coordinate's own bound, still narrowed at the store: the threads that store are the ones
        // that computed it.
        let mut w = coords();
        w.extend(vopc("v_cmpx_gt_u32", 128 + 40, 4));
        w.extend(lshl_add(5, TGY, 128 + 3, TIDY));
        w.extend(store(1, 4));
        w.push(ENDPGM);
        assert_eq!(prove_words(&w), Ok(vec![StoreShape { x: grid(0, Some(Bound::Const(40))), y: Some(grid(1, None)), slice: Slice::Plane, level: Level::Base }]));
    }

    #[test]
    fn a_register_the_skipped_code_changes_is_unknown_at_the_target() {
        // execz over `v_mov_b32 v4, 0` (EXEC is every thread, so the branch is never taken, but the join does not know that it is not a
        // join of two values): the coordinate is not proven after the target.
        let mut w = coords();
        w.extend(execz(1));
        w.extend(vmov(4, 128));
        w.extend(store(1, 4));
        w.push(ENDPGM);
        assert_eq!(prove_words(&w), Ok(Vec::new()));
    }

    #[test]
    fn the_saved_exec_of_a_saveexec_is_every_thread_again_at_the_restore() {
        // v_cmp (coordinate x < 40), s_and_saveexec_b64 s[10:11], vcc; store (the bound is the compare's); s_or_b64 exec, exec, s[10:11]; store
        // again: the second store has no bound.
        let mut w = coords();
        w.extend(vopc("v_cmp_gt_u32", 128 + 40, 4));
        w.extend(saveexec(10, rdna::OP_VCC_LO as u32));
        w.extend(store(1, 4));
        w.extend(sop2("s_or_b64", 126, 126, 10));
        w.extend(store(1, 4));
        w.push(ENDPGM);
        let got = prove_words(&w).unwrap();
        assert_eq!(got.len(), 2, "{got:?}");
        assert_eq!(got[0].x.bound, Some(Bound::Const(40)));
        assert_eq!(got[1].x.bound, None);
        // A restore from a register that is not the saved EXEC (here s[12:13]) leaves nothing known.
        let mut w = coords();
        w.extend(vopc("v_cmp_gt_u32", 128 + 40, 4));
        w.extend(saveexec(10, rdna::OP_VCC_LO as u32));
        w.extend(sop2("s_or_b64", 126, 126, 12));
        w.extend(store(1, 4));
        w.push(ENDPGM);
        assert_eq!(prove_words(&w), Ok(Vec::new()));
    }

    #[test]
    fn a_target_after_a_narrowing_keeps_the_bounds_only_when_the_fall_through_has_the_branch_ones() {
        // The branch is made under the bound (x < 40); the fall-through has it still: the store at the target has it.
        let mut w = coords();
        w.extend(vopc("v_cmp_gt_u32", 128 + 40, 4));
        w.extend(saveexec(10, rdna::OP_VCC_LO as u32));
        w.extend(execz(1));
        w.extend(vop2("v_mul_f32", 9, 9, 9));
        w.extend(store(1, 4));
        w.push(ENDPGM);
        assert_eq!(prove_words(&w).map(|s| s.iter().map(|x| x.x.bound).collect::<Vec<_>>()), Ok(vec![Some(Bound::Const(40))]));
        // The fall-through sets EXEC to every thread before the target: a wave that took the branch has no thread active, so the store at
        // the target would not be reached by the threads it names. Nothing is known there.
        let mut w = coords();
        w.extend(vopc("v_cmp_gt_u32", 128 + 40, 4));
        w.extend(saveexec(10, rdna::OP_VCC_LO as u32));
        w.extend(execz(2));
        w.extend(vop2("v_mul_f32", 9, 9, 9));
        w.extend(exec_from(FULL));
        w.extend(store(1, 4));
        w.push(ENDPGM);
        assert_eq!(prove_words(&w), Ok(Vec::new()));
    }

    /// `image_store_mip` of data v8 at v[vaddr..], dimension `dim`, through the T# at s[0:7].
    fn store_mip(dim: u32, vaddr: u32) -> Vec<u32> {
        vec![0xF000_0000 | (op(MIMG, "image_store_mip") << 18) | (dim << 3) | (0xF << 8), vaddr | (8 << 8)]
    }

    #[test]
    fn a_mip_store_at_a_constant_level_proves_the_rectangle_of_that_level() {
        let mut w = coords();
        w.extend(vmov(6, 128 + 2));
        w.extend(store_mip(1, 4));
        w.push(ENDPGM);
        let got = prove_words(&w);
        assert_eq!(got, Ok(vec![StoreShape { x: grid(0, None), y: Some(grid(1, None)), slice: Slice::Plane, level: Level::Const(2) }]), "{got:?}");
        // A level the walk does not hold (v6 never written): nothing.
        let mut w = coords();
        w.extend(store_mip(1, 4));
        w.push(ENDPGM);
        assert_eq!(prove_words(&w), Ok(Vec::new()));
        // A level in a user SGPR (s3) comes from the dispatch's user data.
        let mut w = coords();
        w.extend(vmov(6, 3));
        w.extend(store_mip(1, 4));
        w.push(ENDPGM);
        let got = prove_words(&w).unwrap();
        assert_eq!(got[0].level, Level::User(3));
        let r = dispatch_rects(&got, &[0, 0, 0, 1], [2, 2, 1], [8, 8, 1], true, (0, 1));
        assert_eq!(r, vec![(0, 1, (0, 0, 16, 16))]);
        let r = dispatch_rects(&got, &[0, 0, 0], [2, 2, 1], [8, 8, 1], true, (0, 1));
        assert!(r.is_empty(), "a user word the dispatch does not hold proves nothing");
    }

    #[test]
    fn a_load_a_sample_and_a_ds_read_forget_exactly_the_registers_they_write() {
        // image_load v8 with dmask 3 (v8, v9): the coordinates in v4 and v5 are kept, and v4 itself, as the destination, is not.
        // `image_load v4` (dmask 0x3, dim 2D, address v4) writes v4 and v5.
        let load = |vdst: u32| vec![0xF000_0000 | (op(MIMG, "image_load") << 18) | (1 << 3) | (0x3 << 8), 4 | (vdst << 8)];
        let mut w = coords();
        w.extend(load(8));
        w.extend(store(1, 4));
        w.push(ENDPGM);
        assert_eq!(prove_words(&w).map(|s| s.len()), Ok(1), "the load of v8, v9 leaves v4, v5");
        let mut w = coords();
        w.extend(load(4));
        w.extend(store(1, 4));
        w.push(ENDPGM);
        assert_eq!(prove_words(&w), Ok(Vec::new()), "the load of v4, v5 does not");
        // A vector multiply of v6 leaves v7, and one of v4 does not leave v4.
        let mut w = coords();
        w.extend(vop2("v_mul_f32", 6, 6, 6));
        w.extend(store(1, 4));
        w.push(ENDPGM);
        assert_eq!(prove_words(&w).map(|s| s.len()), Ok(1));
        let mut w = coords();
        w.extend(vop2("v_mul_f32", 5, 5, 5));
        w.extend(store(1, 4));
        w.push(ENDPGM);
        assert_eq!(prove_words(&w), Ok(Vec::new()));
    }

    /// `s_mov_b64 sdst, ssrc0` (SOP1).
    fn mov64(sdst: u32, ssrc0: u32) -> Vec<u32> {
        vec![0xBE80_0000 | (sdst << 16) | (op(SOP1, "s_mov_b64") << 8) | ssrc0]
    }

    #[test]
    fn exec_copied_to_a_pair_is_what_a_move_back_restores() {
        let mut w = coords();
        w.extend(mov64(12, rdna::OP_EXEC_LO as u32));
        w.extend(vopc("v_cmpx_gt_u32", 128 + 40, 4));
        w.extend(store(1, 4));
        w.extend(exec_from(12));
        w.extend(store(1, 4));
        w.push(ENDPGM);
        let got = prove_words(&w).unwrap();
        assert_eq!(got.len(), 2, "{got:?}");
        assert_eq!((got[0].x.bound, got[1].x.bound), (Some(Bound::Const(40)), None));
        // The pair overwritten before the move back: nothing known after it.
        let mut w = coords();
        w.extend(mov64(12, rdna::OP_EXEC_LO as u32));
        w.extend(vopc("v_cmpx_gt_u32", 128 + 40, 4));
        w.extend(vec![0xBE80_0000 | (12 << 16) | (op(SOP1, "s_mov_b32") << 8) | 128]);
        w.extend(exec_from(12));
        w.extend(store(1, 4));
        w.push(ENDPGM);
        assert_eq!(prove_words(&w), Ok(Vec::new()));
    }

    /// COMPUTE_PGM_RSRC2 of `RSRC2` with the workgroup id z enabled too (s10).
    const RSRC2_Z: u32 = RSRC2 | (1 << 9);

    #[test]
    fn an_array_store_at_the_workgroup_id_z_covers_one_layer_per_group() {
        let insts_of = |w: &[u32]| {
            let insts = rdna::decode_program(w).unwrap();
            let plan = rdna::analysis::analyze_opts(&insts, 8, 0, false);
            let res = plan.resources.iter().position(|r| r.written).unwrap_or(0);
            prove(&insts, &plan, res, RSRC2_Z)
        };
        // x, y at the grid, the slice (v6) the group id z (s10); a 2D array store (dim 5).
        let mut w = coords();
        w.extend(vmov(6, 10));
        w.extend(store(5, 4));
        w.push(ENDPGM);
        let got = insts_of(&w).unwrap();
        assert_eq!(got, vec![StoreShape { x: grid(0, None), y: Some(grid(1, None)), slice: Slice::Group(2), level: Level::Base }]);
        // 2 x 2 groups of 8 x 8 and 3 groups in z: layers 0, 1, 2 of a view of 4 layers; a view of 2 layers has two.
        assert_eq!(dispatch_rects(&got, &[], [2, 2, 3], [8, 8, 1], true, (0, 4)), vec![(0, 0, (0, 0, 16, 16)), (1, 0, (0, 0, 16, 16)), (2, 0, (0, 0, 16, 16))]);
        assert_eq!(dispatch_rects(&got, &[], [2, 2, 3], [8, 8, 1], true, (5, 2)).len(), 2);
        assert_eq!(dispatch_rects(&got, &[], [2, 2, 3], [8, 8, 1], true, (5, 2))[1].0, 6);
        // The slice is the group id of an axis the x coordinate uses: not a layer of its own.
        let mut w = coords();
        w.extend(vmov(6, TGX));
        w.extend(store(5, 4));
        w.push(ENDPGM);
        assert_eq!(insts_of(&w), Ok(Vec::new()));
    }
}
