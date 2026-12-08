//! A proof, once per program, of which texels of a storage image its `image_store`s overwrite, as a rectangle of the launch.
//!
//! The write ledger proves a (level, layer) only for the texels recorded writes overwrote (`images/cover.rs`). A dispatch
//! overwrites a rectangle of a storage image when a store's coordinate is the thread's own grid position and nothing narrows
//! the threads that reach it but a bound the program names. The proof is a walk over the decoded program in address order that
//! follows the value of each register it has a rule for and forgets what an instruction it has no rule for may have written
//! (the registers it can write, `mipproof::effect`, and the scalar registers it names):
//!
//! - the coordinate of an axis is `(workgroup id << k) + thread id` of one axis: `v_lshl_add_u32`, `v_mad_u32_u24` by a
//!   power of two, or `v_lshlrev_b32` then `v_add_u32`; the initial state is the AMD RDNA2 ISA's (user SGPRs first, then the
//!   workgroup ids `COMPUTE_PGM_RSRC2.tgid_x_en` and the following enables name, in order; VGPR0, 1, 2 are the thread id in the
//!   group, X, Y, Z: "Initial Wave State"), which is also how the translator numbers them (`rdna/src/translate/mem.rs`);
//! - EXEC is full at the store, or narrowed by `v_cmp_lt_u32` / `v_cmp_gt_u32` of that coordinate against an inline constant or
//!   a user SGPR, `s_and_saveexec_b64` or `s_and_b64` into EXEC ("The EXEC mask determines which threads execute an
//!   instruction", ISA 3.x), and any other write of EXEC ends the proof of the stores after it;
//! - the only branch is a forward `s_cbranch_execz`: it skips code when no thread is active, which writes nothing, and the code at
//!   its target is not proven (every value is forgotten there);
//! - a store of dimension 2D, 1D or 2D array, no packed address: it writes the whole texel (ISA, MIMG: for a write, "missing
//!   components get 0"), so its DMASK narrows nothing of the cover.
//!
//! A store that does not meet all of these proves nothing: it is still a write (the ledger records it), and a read of the
//! texels it covers keeps the name it had. Nothing is guessed: a value the walk cannot name is unknown.
//!
//! [`dispatch_rects`] then answers, for one dispatch of a proved program, the rectangle of each layer its stores overwrite.
//! Cost: compile time only for the proof (linear in the program); per dispatch a few integer operations per proven store.

use super::mipproof::{effect, Effect};
use rdna::analysis::Plan;
use rdna::{Enc, Ext, Inst};
use std::collections::BTreeSet;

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
}

/// One store proved to overwrite the rectangle its grids name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StoreShape {
    pub x: Grid,
    /// None: a 1D store (one row).
    pub y: Option<Grid>,
    pub slice: Slice,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Sym {
    Unknown,
    Const(u32),
    User(u16),
    Tgid(u8),
    Tid(u8),
    /// `Tgid(axis) << shift`.
    Shifted { axis: u8, shift: u32 },
    /// `(Tgid(axis) << shift) + Tid(axis)`.
    Lin { axis: u8, shift: u32 },
}

/// The threads narrowed by compares since the program began: `Some(guards)` (each: axis, shift, bound), or None when EXEC is not
/// known to be only that.
type Exec = Option<Vec<(u8, u32, Bound)>>;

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

struct State {
    sgpr: Vec<Sym>,
    vgpr: Vec<Sym>,
    /// A scalar pair (first register) a compare wrote as a mask of the threads whose coordinate is below a bound.
    masks: Vec<Option<(u8, u32, Bound)>>,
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
                if k < 2 && at < 106 {
                    sgpr[at] = Sym::Tgid(k);
                }
                at += 1;
            }
        }
        let mut vgpr = vec![Sym::Unknown; 256];
        for k in 0..=((rsrc2 >> 11) & 3).min(2) {
            vgpr[k as usize] = Sym::Tid(k as u8);
        }
        State { sgpr, vgpr, masks: vec![None; 128], exec: Some(Vec::new()) }
    }

    fn forget_all(&mut self) {
        self.sgpr.iter_mut().for_each(|s| *s = Sym::Unknown);
        self.vgpr.iter_mut().for_each(|s| *s = Sym::Unknown);
        self.masks.iter_mut().for_each(|m| *m = None);
        self.exec = None;
    }

    fn forget_sgprs(&mut self, lo: usize, n: usize) {
        for r in lo.saturating_sub(1)..(lo + n).min(128) {
            if r >= lo {
                self.sgpr[r] = Sym::Unknown;
            }
            self.masks[r] = None;
        }
    }

    fn value(&self, i: &Inst, code: u16) -> Sym {
        match code {
            0..=105 => self.sgpr[code as usize],
            128..=192 | 193..=208 | rdna::OP_LITERAL => constant(i, code).map_or(Sym::Unknown, Sym::Const),
            c if c >= rdna::OP_VGPR0 => self.vgpr.get((c - rdna::OP_VGPR0) as usize).copied().unwrap_or(Sym::Unknown),
            _ => Sym::Unknown,
        }
    }
}

fn plain_vop3(i: &Inst) -> bool {
    i.enc != Enc::Vop3 || (i.vop3_abs() == 0 && i.vop3_neg() == 0 && !i.vop3_clamp() && i.vop3_omod() == 0 && i.vop3_opsel() == 0)
}

fn bound_of(s: Sym) -> Option<Bound> {
    match s {
        Sym::Const(c) => Some(Bound::Const(c)),
        Sym::User(n) => Some(Bound::User(n)),
        _ => None,
    }
}

/// The stores of `insts` to image resource `res` of `plan` that overwrite a rectangle of the launch, for a program run with
/// COMPUTE_PGM_RSRC2 `rsrc2`; an error when the code's control flow is not one the walk can follow at all.
pub fn prove(insts: &[Inst], plan: &Plan, res: usize, rsrc2: u32) -> Result<Vec<StoreShape>, &'static str> {
    let mut targets: BTreeSet<u32> = BTreeSet::new();
    for i in insts {
        let name = i.name().unwrap_or("");
        if matches!(name, "s_setpc_b64" | "s_swappc_b64" | "s_call_b64" | "s_rfe_b64") {
            return Err(INDIRECT_JUMP);
        }
        if let Some(t) = i.branch_target() {
            if name != "s_cbranch_execz" || t <= i.pc {
                return Err(BRANCH);
            }
            targets.insert(t);
        }
    }
    let mut st = State::initial(rsrc2);
    let mut shapes: Vec<StoreShape> = Vec::new();
    let mut dead = false;
    for i in insts {
        if targets.contains(&i.pc) {
            st.forget_all();
            dead = false;
        }
        if dead {
            continue;
        }
        let name = i.base_name().unwrap_or("");
        if i.is_endpgm() {
            dead = true;
            continue;
        }
        if i.branch_target().is_some() {
            // The forward `s_cbranch_execz`: skips code only when no thread is active.
            continue;
        }
        match (i.enc, name) {
            (Enc::Vop1, "v_mov_b32") if i.ext == Ext::None => {
                st.vgpr[i.vdst() as usize] = st.value(i, i.src(0));
                continue;
            }
            (Enc::Vop3, "v_lshl_add_u32") if plain_vop3(i) => {
                let (a, k, c) = (st.value(i, i.src(0)), st.value(i, i.src(1)), st.value(i, i.src(2)));
                st.vgpr[i.vdst() as usize] = match (a, k, c) {
                    (Sym::Tgid(x), Sym::Const(k), Sym::Tid(y)) if x == y && k < 32 => Sym::Lin { axis: x, shift: k },
                    _ => Sym::Unknown,
                };
                continue;
            }
            (Enc::Vop2 | Enc::Vop3, "v_lshlrev_b32") if plain_vop3(i) && i.ext == Ext::None => {
                let (k, a) = (st.value(i, i.src(0)), st.value(i, i.src(1)));
                st.vgpr[i.vdst() as usize] = match (k, a) {
                    (Sym::Const(k), Sym::Tgid(x)) if k < 32 => Sym::Shifted { axis: x, shift: k },
                    _ => Sym::Unknown,
                };
                continue;
            }
            (Enc::Vop2 | Enc::Vop3, "v_add_u32" | "v_add_nc_u32") if plain_vop3(i) && i.ext == Ext::None => {
                let (a, b) = (st.value(i, i.src(0)), st.value(i, i.src(1)));
                st.vgpr[i.vdst() as usize] = match (a, b) {
                    (Sym::Shifted { axis, shift }, Sym::Tid(y)) | (Sym::Tid(y), Sym::Shifted { axis, shift }) if axis == y => Sym::Lin { axis, shift },
                    _ => Sym::Unknown,
                };
                continue;
            }
            (Enc::Vop3, "v_mad_u32_u24") if plain_vop3(i) => {
                let (a, b, c) = (st.value(i, i.src(0)), st.value(i, i.src(1)), st.value(i, i.src(2)));
                st.vgpr[i.vdst() as usize] = match (a, b, c) {
                    (Sym::Tgid(x), Sym::Const(m), Sym::Tid(y)) | (Sym::Const(m), Sym::Tgid(x), Sym::Tid(y)) if x == y && m.is_power_of_two() => Sym::Lin { axis: x, shift: m.trailing_zeros() },
                    _ => Sym::Unknown,
                };
                continue;
            }
            (Enc::Sop1, "s_mov_b32") => {
                let v = st.value(i, i.ssrc0());
                let d = i.sdst() as usize;
                st.forget_sgprs(d, 1);
                if d < 106 {
                    st.sgpr[d] = v;
                }
                continue;
            }
            (Enc::Vopc | Enc::Vop3, "v_cmp_lt_u32" | "v_cmp_gt_u32") if plain_vop3(i) && i.ext == Ext::None => {
                let (a, b) = (st.value(i, i.src(0)), st.value(i, i.src(1)));
                let (coord, bound) = if name == "v_cmp_lt_u32" { (a, b) } else { (b, a) };
                let dst = if i.enc == Enc::Vopc { usize::from(rdna::OP_VCC_LO) } else { i.vdst() as usize };
                st.forget_sgprs(dst, 2);
                if let (Sym::Lin { axis, shift }, Some(bound)) = (coord, bound_of(bound)) {
                    if dst < 126 {
                        st.masks[dst] = Some((axis, shift, bound));
                    }
                }
                continue;
            }
            (Enc::Sop1, "s_and_saveexec_b64") | (Enc::Sop2, "s_and_b64") if name == "s_and_saveexec_b64" || i.sdst() == rdna::OP_EXEC_LO => {
                // EXEC = EXEC & mask (saveexec also keeps the old EXEC in the destination, which is not EXEC).
                let (mask_reg, saves) = if name == "s_and_saveexec_b64" {
                    (Some(i.ssrc0()), Some(i.sdst()))
                } else if i.sdst() == rdna::OP_EXEC_LO {
                    let (a, b) = (i.ssrc0(), i.ssrc1());
                    (if a == rdna::OP_EXEC_LO { Some(b) } else if b == rdna::OP_EXEC_LO { Some(a) } else { None }, None)
                } else {
                    (None, None)
                };
                match (mask_reg, saves) {
                    (Some(m), s) if m < 126 && s.map_or(true, |d| d < 126) => {
                        let mask = st.masks[m as usize];
                        if let Some(d) = s {
                            st.forget_sgprs(d as usize, 2);
                        }
                        match (mask, st.exec.as_mut()) {
                            (Some(g), Some(guards)) => guards.push(g),
                            _ => st.exec = None,
                        }
                    }
                    _ => {
                        // Anything else with EXEC as its destination.
                        st.forget_all();
                    }
                }
                continue;
            }
            _ => {}
        }
        if i.enc == Enc::Mimg && name == "image_store" && plan.inst_res.get(&i.pc).is_some_and(|&(r, _)| r == res) {
            if let (Some(shape), Some(guards)) = (store_shape(i, &st), st.exec.as_ref()) {
                if let Some(shape) = narrowed(shape, guards) {
                    shapes.push(shape);
                }
            }
        }
        // What the instruction may have written.
        match effect(i) {
            Effect::None => {}
            Effect::All => st.forget_all(),
            Effect::Vgprs(lo) => (lo..(lo + 8).min(256)).for_each(|r| st.vgpr[r] = Sym::Unknown),
        }
        match i.enc {
            Enc::Sop1 | Enc::Sop2 | Enc::Sopk => st.forget_sgprs(i.sdst() as usize, 2),
            Enc::Smem => st.forget_sgprs(i.sdst() as usize, 16),
            Enc::Vopc => st.forget_sgprs(rdna::OP_VCC_LO as usize, 2),
            Enc::Vop3 if name.starts_with("v_cmp") => st.forget_sgprs(i.vdst() as usize, 2),
            Enc::Vop3 if i.is_vop3b() => st.forget_sgprs(i.vop3_sdst() as usize, 2),
            Enc::Vop1 | Enc::Vop2 | Enc::Vop3 | Enc::Vop3p => st.forget_sgprs(rdna::OP_VCC_LO as usize, 2),
            _ => {}
        }
        if name.contains("movrel") || name.contains("lane") {
            st.forget_all();
        }
    }
    Ok(shapes)
}

/// The grids and slice of a store (`image_store`, no packed address), from the coordinates the walk holds.
fn store_shape(i: &Inst, st: &State) -> Option<StoreShape> {
    if i.mimg_a16() {
        return None;
    }
    let lin = |k: u32| match st.vgpr.get(addr(i, k)).copied() {
        Some(Sym::Lin { axis, shift }) => Some((axis, shift)),
        _ => None,
    };
    let grid = |(axis, shift): (u8, u32)| Grid { axis, shift, bound: None };
    let slice_of = |k: u32| match st.vgpr.get(addr(i, k)).copied() {
        Some(Sym::Const(c)) => Some(Slice::Const(c)),
        Some(Sym::User(n)) => Some(Slice::User(n)),
        _ => None,
    };
    match i.mimg_dim() {
        // 1D
        0 => Some(StoreShape { x: grid(lin(0)?), y: None, slice: Slice::Plane }),
        // 2D
        1 => {
            let (x, y) = (lin(0)?, lin(1)?);
            (x.0 != y.0).then(|| StoreShape { x: grid(x), y: Some(grid(y)), slice: Slice::Plane })
        }
        // 2D array
        5 => {
            let (x, y, slice) = (lin(0)?, lin(1)?, slice_of(2)?);
            (x.0 != y.0).then(|| StoreShape { x: grid(x), y: Some(grid(y)), slice })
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

/// The rectangle of each layer one dispatch of a proved program overwrites, as (layer, (x0, y0, x1, y1)) in texels of the level
/// the T# names. `user`: the dispatch's user data; `groups` and `local`: the launch (direct, no start offset: `whole_groups`);
/// `layers`: the view's (first layer, count). A store whose grid, bound or slice the launch does not name proves nothing.
pub fn dispatch_rects(shapes: &[StoreShape], user: &[u32], groups: [u32; 3], local: [u32; 3], whole_groups: bool, layers: (u32, u32)) -> Vec<(u32, (u32, u32, u32, u32))> {
    let mut out = Vec::new();
    if !whole_groups {
        return out;
    }
    let extent_of = |g: &Grid| -> Option<u32> {
        let axis = g.axis as usize;
        let l = local[axis].max(1);
        // The coordinate of the group `w` is `(w << shift) + t`, `t < l`: its groups tile the axis only when `l` is `1 << shift`.
        if !l.is_power_of_two() || l.trailing_zeros() != g.shift || groups[axis] == 0 {
            return None;
        }
        let mut n = u64::from(groups[axis]) * u64::from(l);
        match g.bound {
            None => {}
            Some(Bound::Const(c)) => n = n.min(u64::from(c)),
            Some(Bound::User(k)) => n = n.min(u64::from(*user.get(k as usize)?)),
        }
        u32::try_from(n).ok().filter(|&n| n > 0)
    };
    for s in shapes {
        let Some(nx) = extent_of(&s.x) else { continue };
        let ny = match &s.y {
            Some(y) => match extent_of(y) {
                Some(n) => n,
                None => continue,
            },
            None => u32::MAX,
        };
        let layer = match s.slice {
            Slice::Plane if layers.1 <= 1 => layers.0,
            Slice::Plane => continue,
            Slice::Const(c) if c < layers.1.max(1) => layers.0 + c,
            Slice::User(k) => match user.get(k as usize) {
                Some(&c) if c < layers.1.max(1) => layers.0 + c,
                _ => continue,
            },
            Slice::Const(_) => continue,
        };
        out.push((layer, (0, 0, nx, ny)));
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
        assert_eq!(prove_words(&w), Ok(vec![StoreShape { x: grid(0, None), y: Some(grid(1, None)), slice: Slice::Plane }]));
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
        assert_eq!(got, Ok(vec![StoreShape { x: grid(0, None), y: Some(grid(1, None)), slice: Slice::Plane }]), "{got:?}");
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
        assert_eq!(got, Ok(vec![StoreShape { x: grid(0, Some(Bound::Const(40))), y: Some(grid(1, None)), slice: Slice::Plane }]), "{got:?}");
    }

    #[test]
    fn a_user_bound_is_a_user_word_and_a_compare_of_something_else_proves_nothing() {
        let mut w = coords();
        w.extend(vopc("v_cmp_gt_u32", 2, 5));
        w.extend(saveexec(10, rdna::OP_VCC_LO as u32));
        w.extend(store(1, 4));
        w.push(ENDPGM);
        assert_eq!(prove_words(&w), Ok(vec![StoreShape { x: grid(0, None), y: Some(grid(1, Some(Bound::User(2)))), slice: Slice::Plane }]));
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
    fn a_store_after_a_branch_target_or_the_end_of_the_program_proves_nothing() {
        // execz skips the store and lands on a second store: nothing is known at the target.
        let mut w = coords();
        w.extend(execz(2));
        w.extend(store(1, 4));
        w.extend(store(1, 4));
        w.push(ENDPGM);
        let got = prove_words(&w).unwrap();
        assert_eq!(got.len(), 1, "the first store only: {got:?}");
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
        let s = StoreShape { x: grid(0, None), y: Some(grid(1, None)), slice: Slice::Plane };
        // 240 x 135 groups of 8 x 8: 1920 x 1080 texels.
        let r = dispatch_rects(&[s], &[], [240, 135, 1], [8, 8, 1], true, (0, 1));
        assert_eq!(r, vec![(0, (0, 0, 1920, 1080))]);
        // A launch that is not whole groups proves nothing.
        assert!(dispatch_rects(&[s], &[], [240, 135, 1], [8, 8, 1], false, (0, 1)).is_empty());
        // A group size that is not the shift's power of two proves nothing.
        assert!(dispatch_rects(&[s], &[], [240, 135, 1], [16, 4, 1], true, (0, 1)).is_empty());
        // A plain store to a view of several layers proves nothing.
        assert!(dispatch_rects(&[s], &[], [240, 135, 1], [8, 8, 1], true, (0, 6)).is_empty());
    }

    #[test]
    fn a_bound_narrows_the_rectangle_and_a_user_bound_is_read_from_the_user_data() {
        let s = StoreShape { x: grid(0, Some(Bound::Const(100))), y: Some(grid(1, Some(Bound::User(2)))), slice: Slice::Plane };
        let r = dispatch_rects(&[s], &[0, 0, 70, 0], [240, 135, 1], [8, 8, 1], true, (3, 1));
        assert_eq!(r, vec![(3, (0, 0, 100, 70))]);
        // A user word the dispatch does not hold proves nothing.
        assert!(dispatch_rects(&[s], &[0], [240, 135, 1], [8, 8, 1], true, (0, 1)).is_empty());
        // A zero bound covers no texel.
        assert!(dispatch_rects(&[s], &[0, 0, 0, 0], [240, 135, 1], [8, 8, 1], true, (0, 1)).is_empty());
    }

    #[test]
    fn a_slice_names_a_layer_of_the_view() {
        let s = StoreShape { x: grid(0, None), y: Some(grid(1, None)), slice: Slice::Const(2) };
        assert_eq!(dispatch_rects(&[s], &[], [2, 2, 1], [8, 8, 1], true, (1, 4)), vec![(3, (0, 0, 16, 16))]);
        assert!(dispatch_rects(&[s], &[], [2, 2, 1], [8, 8, 1], true, (1, 2)).is_empty(), "slice 2 is past a view of 2 layers");
        let u = StoreShape { slice: Slice::User(1), ..s };
        assert_eq!(dispatch_rects(&[u], &[0, 3], [2, 2, 1], [8, 8, 1], true, (0, 4)), vec![(3, (0, 0, 16, 16))]);
    }
}
