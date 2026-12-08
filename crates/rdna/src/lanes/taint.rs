//! Fetched-bit taint: which bits of the value an image fetch returns can change what the program does.
//!
//! The question this answers (`analysis::fetched_bits`): for the fetches of one image resource, the bits of each returned
//! component that reach anything with an effect outside the registers (a store, an export, an address, a compare that makes a
//! mask or a branch). A draw that samples a plane it also writes may read a copy of the plane taken before it only when none
//! of those bits is a bit the draw writes (`draw::own_plane`).
//!
//! Taint is tracked per lane set, in the same pieces as the value ranges (`lanes.rs`), with "may" meaning: a piece says the
//! VGPR `reg` may hold in the lanes of `mask` a value that depends on fetched bits `taint`. A lane no piece covers holds a value
//! that does not depend on the fetch. A VALU write is made "only if the associated bit in the EXEC mask is set to 1" (RDNA2 ISA,
//! 3.9), so a write under EXEC `x` takes `x` out of the pieces it overwrites (when the complement cannot be built the old piece
//! stays, which is sound) and the lanes that skipped the write keep theirs. A piece is never dropped on uncertainty.
//!
//! A `Taint` has a positional part (destination bit `j` of the dwords in `dmask` is bit `j + shift` of fetched component `comp`
//! and nothing else; a mask, a shift and a bit-field extract with constants only narrow it) and an `any` part (the fetched bits of
//! each component the value may depend on in any way: it never narrows). Every instruction that is not one of the few narrowing
//! ones turns its sources' bits into `any` of its destination.
//!
//! Control flow needs no taint of its own: every value an execution mask, the SCC or an SGPR gets from a vector register passes
//! through a sink first (`v_cmp`, a carry-out, `v_readlane`), and a sink adds the bits to the result. RDNA2 ISA S_AND_SAVEEXEC_B64:
//! "D.u64 = EXEC; EXEC = S0.u64 & EXEC; SCC = (EXEC != 0)"; S_CBRANCH_EXECZ: "if(EXEC == 0) then PC = PC + signext(SIMM16 * 4) + 4".

use super::*;
use crate::{Enc, Ext, Inst, OP_VGPR0};
use std::collections::HashMap;

/// How an image instruction of the requested resource returns its fetched value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FetchForm {
    /// `image_load`, `image_load_mip`, or a plain `image_sample*`: the returned VGPR of component `c` holds the fetched component
    /// `c` as it is (the sample forms with the sampler's filter: the caller says which filters it accepts).
    Exact,
    /// Every other form that returns data of the resource (a gather, a compare sample, a packed load, an atomic, D16): any bit of
    /// any component may reach any returned register.
    All,
}

/// What a run is asked: the instructions (by pc) that fetch the resource and how.
#[derive(Debug, Default)]
pub(crate) struct TaintReq {
    pub seeds: HashMap<u32, FetchForm>,
}

/// What the sinks collected: per fetched component (the DMASK component, 0 to 3), the bits that reach one.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct TaintOut {
    pub bits: [u32; 4],
}

/// Destination bit `j` of `dmask` carries bit `j + shift` of fetched component `comp`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Pos {
    comp: u8,
    dmask: u32,
    shift: i16,
}

impl Pos {
    /// The fetched bits it carries.
    fn bits(&self) -> u32 {
        let mut o = 0u32;
        for j in 0..32i32 {
            if self.dmask >> j & 1 == 1 {
                let s = j + i32::from(self.shift);
                if (0..32).contains(&s) {
                    o |= 1 << s;
                }
            }
        }
        o
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct Taint {
    pos: Option<Pos>,
    any: [u32; 4],
}

impl Taint {
    fn exact(comp: u8) -> Taint {
        Taint { pos: Some(Pos { comp, dmask: !0, shift: 0 }), any: [0; 4] }
    }
    fn all() -> Taint {
        Taint { pos: None, any: [!0; 4] }
    }
    /// The fetched bits the value may depend on.
    fn carried(&self) -> [u32; 4] {
        let mut o = self.any;
        if let Some(p) = &self.pos {
            o[usize::from(p.comp & 3)] |= p.bits();
        }
        o
    }
    fn is_clean(&self) -> bool {
        self.pos.is_none() && self.any == [0; 4]
    }
    /// The same dependence with the positional part gone into `any` (what any instruction that is not narrowing does).
    fn collapsed(&self) -> Taint {
        Taint { pos: None, any: self.carried() }
    }
    fn absorb(&mut self, o: &Taint) {
        let c = o.carried();
        for (a, b) in self.any.iter_mut().zip(c) {
            *a |= b;
        }
    }
    /// `D = S & c` (RDNA2 ISA, V_AND_B32 `D = S0 & S1`): the bits `c` clears carry nothing.
    fn and_const(&self, c: u32) -> Taint {
        self.map_pos(|p| Pos { dmask: p.dmask & c, ..p })
    }
    /// `D = S | c`: the bits `c` sets are 1 whatever `S` holds.
    fn or_const(&self, c: u32) -> Taint {
        self.map_pos(|p| Pos { dmask: p.dmask & !c, ..p })
    }
    /// `D = S << s` (V_LSHLREV_B32 `D.u32 = S1.u32 << S0[4:0]`).
    fn shl(&self, s: u32) -> Taint {
        self.map_pos(|p| Pos { dmask: p.dmask << s, shift: p.shift - s as i16, ..p })
    }
    /// `D = S >> s` (V_LSHRREV_B32 `D.u32 = S1.u32 >> S0[4:0]`).
    fn lshr(&self, s: u32) -> Taint {
        self.map_pos(|p| Pos { dmask: p.dmask >> s, shift: p.shift + s as i16, ..p })
    }
    /// `D.u = (S0.u >> S1.u[4:0]) & ((1 << S2.u[4:0]) - 1)` (V_BFE_U32).
    fn bfe_u(&self, off: u32, width: u32) -> Taint {
        let m = (1u32 << width) - 1;
        self.map_pos(|p| Pos { dmask: (p.dmask >> off) & m, shift: p.shift + off as i16, ..p })
    }
    /// `D.i = signext((S0.i >> S1.u[4:0]) & ((1 << S2.u[4:0]) - 1))` (V_BFE_I32, a bit field extract then a sign extension; RDNA2 ISA,
    /// S_BFE_I32: "Bit Field Extract, then sign-extend result"): the result is a function of the field's bits only. The field's
    /// low `w - 1` bits are the result's low bits (positional) when the field lies inside the dword; its top bit is replicated into
    /// every higher result bit, so that bit goes to `any`. A field that runs past bit 31, and a width of 1, have no positional part.
    fn bfe_i(&self, off: u32, w: u32) -> Taint {
        if w == 0 {
            return Taint::default();
        }
        let Some(p) = self.pos else { return self.clone() };
        let top = (off + w - 1).min(31);
        let field = if top >= off { (u32::MAX >> (31 - top)) & (u32::MAX << off) } else { 0 };
        let inside = off + w <= 32 && w >= 2;
        let mut t = if inside { self.bfe_u(off, w - 1) } else { Taint { pos: None, any: self.any } };
        // The input dest bits whose values the result's non-positional bits depend on, as fetched bits.
        let rest = if inside { 1u32 << top } else { field };
        let bits = Pos { dmask: p.dmask & rest, ..p }.bits();
        t.any[usize::from(p.comp & 3)] |= bits;
        t
    }
    fn map_pos(&self, f: impl Fn(Pos) -> Pos) -> Taint {
        let pos = self.pos.map(f).filter(|p| p.dmask != 0);
        Taint { pos, any: self.any }
    }
}

/// One piece: in the lanes of `mask`, VGPR `reg` may hold a value that depends on the fetched bits of `t`.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct TPiece {
    reg: u16,
    t: Taint,
    mask: Set,
}

/// Pieces one register keeps, and all registers together; beyond them a register's pieces are joined into one that holds in
/// every lane (a superset).
const MAX_T_REG: usize = 12;
const MAX_T_ALL: usize = 600;

fn widen_set(s: &Set, id: u32) -> Set {
    match (s.subst(id, true), s.subst(id, false)) {
        (Some(a), Some(b)) => a.or(&b).unwrap_or_else(Set::full),
        _ => Set::full(),
    }
}

/// The VGPR source operands of a vector ALU instruction as (register, dwords read), by the instruction's own encoding, extension
/// dwords included. An operand not a VGPR is not listed.
fn src_regs(ins: &Inst, name: &str) -> Vec<(u16, u16)> {
    let width = if name.contains("mqsad") {
        4
    } else if name.contains("64") || name.contains("qsad") {
        2
    } else {
        1
    };
    let mut out = Vec::new();
    let mut push = |r: u16| out.push((r, width));
    let ext_src0 = match ins.ext {
        Ext::None => None,
        Ext::Dpp16(d) | Ext::Dpp8(d, _) => Some(Some(crate::bits(d, 0, 8) as u16)),
        // SDWA: SRC0 [7:0], S0 [23] says an SGPR (or constant) when set.
        Ext::Sdwa(d) => Some((crate::bits(d, 23, 1) == 0).then(|| crate::bits(d, 0, 8) as u16)),
    };
    match ins.enc {
        Enc::Vop1 | Enc::Vop2 | Enc::Vopc => {
            match ext_src0 {
                Some(Some(r)) => push(r),
                Some(None) => {}
                None => {
                    if ins.src(0) >= OP_VGPR0 {
                        push(ins.src(0) - OP_VGPR0);
                    }
                }
            }
            if ins.enc != Enc::Vop1 {
                let s1_sgpr = matches!(ins.ext, Ext::Sdwa(d) if crate::bits(d, 31, 1) != 0);
                if !s1_sgpr {
                    push(crate::bits(ins.w0, 9, 8) as u16);
                }
            }
        }
        Enc::Vop3 | Enc::Vop3p => {
            for i in 0..3 {
                if ins.src(i) >= OP_VGPR0 {
                    push(ins.src(i) - OP_VGPR0);
                }
            }
        }
        Enc::Vintrp => push(ins.intrp_vsrc()),
        _ => {}
    }
    out
}

/// Whether an instruction's destination VGPR is written whole, in every lane of EXEC (so the old pieces of that lane set are gone):
/// no DPP (its row and bank masks can leave lanes out), an SDWA whose DST_SEL is the whole dword (RDNA2 ISA, SDWA: DST_SEL [10:8],
/// 6 = data[31:0]; `lanes::operand_code`), and no 16-bit result (which can leave the other half).
fn writes_whole(ins: &Inst, name: &str) -> bool {
    let ext_ok = match ins.ext {
        Ext::None => true,
        Ext::Sdwa(d) => crate::bits(d, 8, 3) == 6,
        _ => false,
    };
    ext_ok && !name.contains("16")
}

/// The VGPRs an image instruction reads as its address (RDNA2 ISA, MIMG: "the address VGPRs": contiguous from VADDR, or each named
/// by the NSA form), counted from the dimension and the name's modifiers, over-counted (a derivative takes 6, an unknown name takes
/// all 12).
fn mimg_addr_count(ins: &Inst, name: &str) -> u32 {
    let coords = [1, 2, 3, 3, 2, 3, 3, 4][ins.mimg_dim() as usize & 7];
    let mut extra = 0;
    if let Some(mods) = name.strip_prefix("image_sample").or_else(|| name.strip_prefix("image_gather4")) {
        for m in mods.split('_').filter(|m| !m.is_empty()) {
            extra += match m {
                "c" | "cl" | "b" | "l" | "o" => 1,
                "lz" => 0,
                "d" => 6,
                "cd" => 7,
                _ => return 12,
            };
        }
    } else if name.starts_with("image_load") || name.starts_with("image_store") || name.starts_with("image_atomic") {
        if name.contains("_mip") {
            extra += 1;
        }
    } else if name == "image_get_lod" {
    } else if name == "image_get_resinfo" {
        return 1;
    } else {
        return 12;
    }
    (coords + extra).min(12)
}

/// A VGPR count the data operand of a store or an atomic can have (x4 at most; a 64-bit compare-and-swap has 4).
const DATA_DWORDS: u16 = 4;

impl Lanes {
    /// Whether a piece's lanes can meet the lanes `x`.
    fn t_meets(p: &TPiece, x: &Set) -> bool {
        p.mask.and(x).is_none_or(|m| !m.is_empty())
    }

    /// The taint of VGPR `reg` in the lanes of `x` (None: in any lane), as one collapsed taint.
    fn t_union(&self, reg: u16, x: Option<&Set>) -> Taint {
        let mut t = Taint::default();
        for p in self.tp.iter().filter(|p| p.reg == reg) {
            if x.is_none_or(|x| Self::t_meets(p, x)) {
                t.absorb(&p.t);
            }
        }
        t
    }

    fn t_record(&mut self, t: &Taint) {
        if self.collect {
            let c = t.carried();
            let mut o = self.out.borrow_mut();
            for (a, b) in o.bits.iter_mut().zip(c) {
                *a |= b;
            }
        }
    }

    /// The value of `regs` (consecutive) reaches a sink in the lanes `x` (None: in any lane).
    fn t_sink(&mut self, reg: u16, n: u16, x: Option<&Set>) {
        for r in reg..reg.saturating_add(n) {
            let t = self.t_union(r, x);
            self.t_record(&t);
        }
    }

    /// Every taint there is reaches a sink (an instruction not followed).
    fn t_sink_all(&mut self) {
        let mut t = Taint::default();
        for p in &self.tp {
            t.absorb(&p.t);
        }
        self.t_record(&t);
    }

    /// VGPR `reg` is written whole in the lanes of `x`: the lanes leave its pieces.
    fn t_cut(&mut self, reg: u16, x: &Set) {
        let nx = x.not();
        let old = std::mem::take(&mut self.tp);
        for p in old {
            if p.reg != reg {
                self.tp.push(p);
                continue;
            }
            match nx.as_ref().map(|n| p.mask.and(n)) {
                Some(Some(m)) if m.is_empty() => {}
                Some(Some(m)) => self.tp.push(TPiece { mask: m, ..p }),
                // The complement or the intersection cannot be built: the piece stays as it was (a superset).
                _ => self.tp.push(p),
            }
        }
    }

    fn t_add(&mut self, reg: u16, mask: Set, t: Taint) {
        if t.is_clean() || mask.is_empty() {
            return;
        }
        self.tp.push(TPiece { reg, mask, t });
        self.t_canon();
    }

    /// The pieces in one form: pieces of one register with one taint are one piece (the union of their lanes); a register or a state
    /// with too many pieces has them joined into one that holds in every lane.
    fn t_canon(&mut self) {
        self.tp.sort();
        let mut out: Vec<TPiece> = Vec::with_capacity(self.tp.len());
        for p in std::mem::take(&mut self.tp) {
            match out.last_mut() {
                Some(q) if q.reg == p.reg && q.t == p.t => match q.mask.or(&p.mask) {
                    Some(m) => q.mask = m,
                    None => out.push(p),
                },
                _ => out.push(p),
            }
        }
        self.tp = out;
        let mut regs: Vec<u16> = self.tp.iter().map(|p| p.reg).collect();
        regs.dedup();
        for r in regs {
            let n = self.tp.iter().filter(|p| p.reg == r).count();
            if n > MAX_T_REG || (self.tp.len() > MAX_T_ALL && n > 1) {
                let mut t = Taint::default();
                for p in self.tp.iter().filter(|p| p.reg == r) {
                    t.absorb(&p.t);
                }
                self.tp.retain(|p| p.reg != r);
                self.tp.push(TPiece { reg: r, t, mask: Set::full() });
            }
        }
        self.tp.sort();
    }

    /// Atom `id` is gone: the lanes a piece named by it are the lanes it could name, either way (a superset).
    pub(super) fn taint_free_atom(&mut self, id: u32) {
        if self.taint.is_none() || !self.tp.iter().any(|p| p.mask.mentions(id)) {
            return;
        }
        for p in self.tp.iter_mut() {
            if p.mask.mentions(id) {
                p.mask = widen_set(&p.mask, id);
            }
        }
        self.t_canon();
    }

    /// A loop that keeps changing: every piece holds in every lane. Taint is never dropped.
    pub(super) fn taint_widen(&mut self) {
        if self.taint.is_none() {
            return;
        }
        for p in self.tp.iter_mut() {
            p.mask = Set::full();
        }
        self.t_canon();
    }

    /// The join of another path: both paths' pieces (a lane a path has no piece for holds nothing from it). `jid` is the join's own
    /// atom: it stands for EXEC at the block entry, which is now another set, so the pieces that name it are widened first.
    pub(super) fn taint_merge(&mut self, b: &Lanes, jid: u32) -> bool {
        if self.taint.is_none() {
            return false;
        }
        let before = self.tp.clone();
        self.taint_free_atom(jid);
        self.tp.extend(b.tp.iter().cloned());
        self.t_canon();
        self.tp != before
    }

    fn t_sink_srcs(&mut self, ins: &Inst, name: &str, ex: &Set, all_lanes: bool) {
        for (r, w) in src_regs(ins, name) {
            self.t_sink(r, w, if all_lanes { None } else { Some(ex) });
        }
    }

    /// The transfer of one instruction, run before the lane facts move (it reads the EXEC the instruction runs under).
    pub(super) fn taint_step(&mut self, ins: &Inst, sr: &[Option<(u32, u32)>; 3]) {
        let Some(name) = ins.base_name() else {
            self.t_sink_all();
            return;
        };
        let ex = self.exec();
        match ins.enc {
            Enc::Sop1 | Enc::Sop2 | Enc::Sopk | Enc::Sopc | Enc::Sopp | Enc::Smem => {}
            // v_cmp / v_cmpx: the result is a mask.
            Enc::Vopc => self.t_sink_srcs(ins, name, &ex, false),
            Enc::Vop3 if crate::vop3_kind(ins.op) == crate::Vop3Kind::FromVopc => self.t_sink_srcs(ins, name, &ex, false),
            Enc::Vop1 | Enc::Vop2 | Enc::Vop3 | Enc::Vop3p | Enc::Vintrp => self.t_valu(ins, name, &ex, sr),
            Enc::Exp => {
                // Exports: the sources the enable bits name; a compressed export has two, each of two components.
                let en = ins.exp_en();
                for i in 0..4usize {
                    let used = if ins.exp_compr() { en >> (2 * (i & 1)) & 3 != 0 && i < 2 } else { en >> i & 1 != 0 };
                    if used {
                        self.t_sink(ins.exp_src(i), 1, Some(&ex));
                    }
                }
            }
            Enc::Ds => {
                self.t_sink(ins.ds_addr(), 1, Some(&ex));
                if !name.starts_with("ds_read") && !name.starts_with("ds_load") {
                    self.t_sink(ins.ds_data0(), DATA_DWORDS, Some(&ex));
                    self.t_sink(ins.ds_data1(), DATA_DWORDS, Some(&ex));
                }
                // (A value loaded from LDS is written by another instruction of the program, which was a sink; the destination
                // keeps whatever taint it had, which is a superset.)
            }
            Enc::Mubuf | Enc::Mtbuf => {
                let n = u16::from(ins.buf_idxen()) + u16::from(ins.buf_offen());
                self.t_sink(ins.buf_vaddr(), n, Some(&ex));
                let loads = name.contains("_load");
                if !loads {
                    self.t_sink(ins.vdst(), DATA_DWORDS, Some(&ex));
                } else if !name.contains("d16") {
                    // The components named, and the status dword of tfe (as `step_inner`).
                    let comps = if name.ends_with("xyzw") || name.ends_with("x4") {
                        4
                    } else if name.ends_with("xyz") || name.ends_with("x3") {
                        3
                    } else if name.ends_with("xy") || name.ends_with("x2") {
                        2
                    } else {
                        1
                    };
                    for r in ins.vdst()..ins.vdst() + comps + crate::bits(ins.w1, 23, 1) as u16 {
                        self.t_cut(r, &ex);
                    }
                }
            }
            Enc::Flat | Enc::Global | Enc::Scratch => {
                self.t_sink(ins.flat_addr(), 2, Some(&ex));
                let loads = name.contains("_load");
                if !loads {
                    self.t_sink(ins.flat_data(), DATA_DWORDS, Some(&ex));
                } else if !name.contains("d16") {
                    for r in ins.vdst()..ins.vdst() + flat_dwords(name) {
                        self.t_cut(r, &ex);
                    }
                }
            }
            Enc::Mimg => self.t_mimg(ins, name, &ex),
        }
    }

    fn t_mimg(&mut self, ins: &Inst, name: &str, ex: &Set) {
        // The address.
        let n = mimg_addr_count(ins, name);
        for k in 0..n {
            self.t_sink(ins.mimg_addr_vgpr(k) as u16, 1, Some(ex));
        }
        let stores = name.starts_with("image_store");
        if stores || name.starts_with("image_atomic") {
            self.t_sink(ins.vdst(), DATA_DWORDS, Some(ex));
        }
        if stores {
            return;
        }
        // What it returns.
        let dmask = ins.mimg_dmask();
        let gather = name.starts_with("image_gather4");
        let comps = if gather { 4 } else { (dmask.count_ones() as u16).max(1) };
        let d16 = ins.mimg_d16();
        let regs = if d16 { comps.div_ceil(2) } else { comps };
        let status = crate::bits(ins.w0, 16, 2).count_ones() as u16;
        let form = self.taint.as_ref().and_then(|t| t.seeds.get(&ins.pc).copied());
        let d = ins.vdst();
        if !d16 {
            for r in d..d + regs + status {
                self.t_cut(r, ex);
            }
        }
        match form {
            Some(FetchForm::Exact) if !d16 && !gather && dmask != 0 => {
                let mut k = 0;
                for c in 0..4u8 {
                    if dmask >> c & 1 == 1 {
                        self.t_add(d + k, ex.clone(), Taint::exact(c));
                        k += 1;
                    }
                }
            }
            Some(_) => {
                for r in d..d + regs {
                    self.t_add(r, ex.clone(), Taint::all());
                }
            }
            None => {}
        }
    }

    fn t_valu(&mut self, ins: &Inst, name: &str, ex: &Set, sr: &[Option<(u32, u32)>; 3]) {
        // Instructions that write no VGPR.
        if matches!(name, "v_nop" | "v_clrexcp" | "v_pipeflush") {
            return;
        }
        // The destination is an SGPR: the value is read out of the vector register.
        if matches!(name, "v_readfirstlane_b32" | "v_readlane_b32") {
            self.t_sink_srcs(ins, name, ex, true);
            return;
        }
        // One lane of the destination is written whatever EXEC says; the source is an SGPR.
        if name == "v_writelane_b32" {
            return;
        }
        // Swaps and the indexed moves name a register by M0 or write the source: every taint is counted.
        if name.starts_with("v_swap") || name.starts_with("v_movrel") {
            self.t_sink_all();
            return;
        }
        let srcs = src_regs(ins, name);
        // A carry-out or flag in an SGPR is a mask (VOP3B, or a `_co_` VOP2 that writes VCC).
        if (ins.enc == Enc::Vop3 && ins.is_vop3b()) || name.contains("_co_") || name.starts_with("v_div_scale") {
            self.t_sink_srcs(ins, name, ex, false);
        }
        let d = ins.vdst();
        let n = valu_dwords(name);
        let cross = crate::cross_lane(ins) || name.starts_with("v_permlane");
        let plain = ins.ext == Ext::None
            && (ins.enc != Enc::Vop3 || (ins.vop3_abs() == 0 && ins.vop3_neg() == 0 && !ins.vop3_clamp() && ins.vop3_omod() == 0 && ins.vop3_opsel() == 0));
        // The taint of the plain source operand `i` in the lanes that write: its pieces cut to EXEC.
        let pieces_of = |s: &Lanes, i: usize| -> Vec<(Set, Taint)> {
            let Some(op) = lanes_operand(ins, i).filter(|&op| op >= OP_VGPR0) else { return Vec::new() };
            s.tp.iter().filter(|p| p.reg == op - OP_VGPR0).filter_map(|p| p.mask.and(ex).or_else(|| Some(ex.clone())).filter(|m| !m.is_empty()).map(|m| (m, p.t.clone()))).collect()
        };
        let mut news: Vec<(Set, Taint)> = Vec::new();
        let mut handled = false;
        if plain {
            match name {
                "v_mov_b32" => {
                    news = pieces_of(self, 0);
                    handled = true;
                }
                // D = VCC[lane] ? S1 : S0: one of the two sources.
                "v_cndmask_b32" => {
                    news = pieces_of(self, 0);
                    news.extend(pieces_of(self, 1));
                    handled = true;
                }
                "v_and_b32" | "v_or_b32" | "v_lshlrev_b32" | "v_lshrrev_b32" | "v_bfe_u32" | "v_bfe_i32" => {
                    let konst = |s: &Lanes, i: usize| -> Option<u32> {
                        let op = lanes_operand(ins, i)?;
                        let r = if op >= OP_VGPR0 { s.range_over(op - OP_VGPR0, ex) } else { sr.get(i).copied().flatten() };
                        r.filter(|(l, h)| l == h).map(|(l, _)| l)
                    };
                    // (the value operand, what it takes from the constant(s))
                    let narrowed: Option<(usize, Box<dyn Fn(&Taint) -> Taint>)> = match name {
                        "v_and_b32" | "v_or_b32" => {
                            let and = name == "v_and_b32";
                            [(0usize, 1usize), (1, 0)].into_iter().find_map(|(v, c)| {
                                let k = konst(self, c)?;
                                let vop = lanes_operand(ins, v)?;
                                (vop >= OP_VGPR0).then(|| (v, Box::new(move |t: &Taint| if and { t.and_const(k) } else { t.or_const(k) }) as Box<dyn Fn(&Taint) -> Taint>))
                            })
                        }
                        // D.u32 = S1.u32 << S0[4:0]; D.u32 = S1.u32 >> S0[4:0].
                        "v_lshlrev_b32" | "v_lshrrev_b32" => {
                            let k = konst(self, 0).map(|k| k & 31);
                            let vop = lanes_operand(ins, 1);
                            match (k, vop) {
                                (Some(k), Some(vop)) if vop >= OP_VGPR0 => {
                                    let left = name == "v_lshlrev_b32";
                                    Some((1, Box::new(move |t: &Taint| if left { t.shl(k) } else { t.lshr(k) }) as Box<dyn Fn(&Taint) -> Taint>))
                                }
                                _ => None,
                            }
                        }
                        "v_bfe_u32" | "v_bfe_i32" => match (konst(self, 1), konst(self, 2), lanes_operand(ins, 0)) {
                            (Some(off), Some(w), Some(vop)) if vop >= OP_VGPR0 => {
                                let signed = name == "v_bfe_i32";
                                Some((0, Box::new(move |t: &Taint| if signed { t.bfe_i(off & 31, w & 31) } else { t.bfe_u(off & 31, w & 31) }) as Box<dyn Fn(&Taint) -> Taint>))
                            }
                            _ => None,
                        },
                        _ => None,
                    };
                    if let Some((v, f)) = narrowed {
                        news = pieces_of(self, v).into_iter().map(|(m, t)| (m, f(&t))).collect();
                        handled = true;
                    }
                }
                _ => {}
            }
        }
        if !handled {
            // Every other instruction: the result depends on every fetched bit any source depends on (a source read from other lanes
            // from any lane), and, for the accumulating forms, on the old destination.
            let mut t = Taint::default();
            for (r, w) in &srcs {
                for k in 0..*w {
                    t.absorb(&self.t_union(r + k, if cross { None } else { Some(ex) }));
                }
            }
            if name.contains("mac") || name.contains("dot2c") || name.contains("dot4c") {
                for k in 0..n {
                    t.absorb(&self.t_union(d + k, None));
                }
            }
            news.push((ex.clone(), t.collapsed()));
        }
        if writes_whole(ins, name) {
            self.t_cut(d, ex);
        }
        for (m, t) in news {
            for k in 0..n {
                // Only the first dword is known to be overwritten (`writes_whole`); the others get the dependence added.
                self.t_add(d + k, m.clone(), if k == 0 || !handled { t.clone() } else { t.collapsed() });
            }
        }
    }
}

fn lanes_operand(ins: &Inst, i: usize) -> Option<u16> {
    super::operand_code(ins, i)
}

#[cfg(test)]
mod tests;
