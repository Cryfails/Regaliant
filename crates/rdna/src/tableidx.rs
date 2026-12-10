//! The largest run-time offset of a T#-sized scalar load (an image table read through a pointer).
//!
//! `s_load_dwordx8 sdst, s[ptr], soffset` with a register `soffset` reads the 32-byte T# at `ptr + imm + soffset`: an
//! entry of a table picked at run time. How long the table is, is what the offset register can hold at the load. This
//! is a forward interval analysis of the scalar registers (RDNA 2 ISA, chapter 12: SOP1, SOP2, SOPK, SOPC, SOPP): every
//! SGPR has an unsigned range `[lo, hi]` and the number of low bits that are known zero. A value the analysis cannot
//! follow (a load, an unproven lane read, an instruction it has no rule for) is the whole 32-bit range, so a bound is only ever
//! given when every path to the load is proven; the table's length is then `hi` plus one entry, else None (the caller
//! names the refusal). Ranges are narrowed on the edges of `s_cbranch_scc0/1` that follow a compare of a register
//! against a constant or another bounded register, and a loop that keeps widening is cut to the whole range, then
//! narrowed again by its own exit test.

use crate::{Enc, Inst};
use std::collections::{BTreeSet, HashMap, VecDeque};

/// Scalar registers followed: s0..s105, vcc (106, 107), ttmp, m0 and the rest of the 7-bit operand space.
const REGS: usize = 128;
/// The inline integer constants of an operand: 128 is 0, 129..=192 are 1..=64, 193..=208 are -1..=-16 (ISA, 3.1).
const INLINE_ZERO: u16 = 128;
const INLINE_NEG_ONE: u16 = 193;

/// What is known of one 32-bit value: an unsigned range, and how many low bits are zero in every value of it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Iv {
    lo: u32,
    hi: u32,
    /// A signed bound that crosses zero cannot be represented by one unsigned interval.
    signed: Option<(i32, i32)>,
    /// Trailing zero bits every value in the range has (0 to 32; 32 only for the constant 0).
    tz: u8,
    residue: Option<u8>,
}

impl Iv {
    const TOP: Iv = Iv { lo: 0, hi: u32::MAX, signed: None, tz: 0, residue: None };

    fn constant(c: u32) -> Iv {
        Iv { lo: c, hi: c, signed: None, tz: c.trailing_zeros() as u8, residue: Some((c & 31) as u8) }
    }

    fn range(lo: u64, hi: u64, tz: u8) -> Iv {
        if lo > hi || hi > u64::from(u32::MAX) {
            return Iv::TOP;
        }
        if lo == hi {
            return Iv::constant(lo as u32);
        }
        Iv { lo: lo as u32, hi: hi as u32, signed: None, tz: tz.min(32), residue: (tz >= 5).then_some(0) }
    }

    fn with_residue(mut self, residue: Option<u8>) -> Self {
        self.residue = self.residue.or(residue.map(|r| r & 31));
        self
    }

    fn residue_with(self, other: Self, op: impl FnOnce(u8, u8) -> u8) -> Option<u8> {
        Some(op(self.residue?, other.residue?) & 31)
    }

    fn as_const(self) -> Option<u32> {
        (self.lo == self.hi).then_some(self.lo)
    }

    fn join(self, o: Iv) -> Iv {
        let mut joined = Iv::range(u64::from(self.lo.min(o.lo)), u64::from(self.hi.max(o.hi)), self.tz.min(o.tz))
            .with_residue((self.residue == o.residue).then_some(self.residue).flatten());
        let (a, b) = (self.signed_bounds(), o.signed_bounds());
        let signed = (a.0.min(b.0), a.1.max(b.1));
        if signed != joined.signed_bounds() {
            joined.signed = Some(signed);
        }
        joined
    }

    fn signed_bounds(self) -> (i32, i32) {
        self.signed.unwrap_or_else(|| {
            if (self.lo ^ self.hi) >> 31 == 0 { (self.lo as i32, self.hi as i32) } else { (i32::MIN, i32::MAX) }
        })
    }

    fn from_signed(lo: i32, hi: i32, tz: u8) -> Self {
        if lo < 0 && hi >= 0 {
            Iv { signed: Some((lo, hi)), tz, ..Iv::TOP }
        } else {
            Iv::range(u64::from(lo as u32), u64::from(hi as u32), tz)
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct State {
    r: [Iv; REGS],
    /// The last scalar compare, while neither of its registers has been written since.
    cmp: Option<Cmp>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Rel {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

impl Rel {
    fn negate(self) -> Rel {
        match self {
            Rel::Eq => Rel::Ne,
            Rel::Ne => Rel::Eq,
            Rel::Lt => Rel::Ge,
            Rel::Le => Rel::Gt,
            Rel::Gt => Rel::Le,
            Rel::Ge => Rel::Lt,
        }
    }

    fn flip(self) -> Rel {
        match self {
            Rel::Lt => Rel::Gt,
            Rel::Le => Rel::Ge,
            Rel::Gt => Rel::Lt,
            Rel::Ge => Rel::Le,
            r => r,
        }
    }
}

/// A scalar compare as an operand pair: `a rel b`, each side a register or a constant, with the ranges the registers
/// had at the compare.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Cmp {
    rel: Rel,
    a: Side,
    b: Side,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Side {
    Reg(u16, Iv),
    Const(u32),
}

impl Side {
    fn iv(self) -> Iv {
        match self {
            Side::Reg(_, iv) => iv,
            Side::Const(c) => Iv::constant(c),
        }
    }
}

impl State {
    fn top() -> State {
        State { r: [Iv::TOP; REGS], cmp: None }
    }

    fn set(&mut self, r: u16, v: Iv) {
        if let Some(slot) = self.r.get_mut(r as usize) {
            *slot = v;
        }
        self.touched(r, 1);
    }

    /// A write to registers `r..r+n`: a compare that read one of them no longer describes it.
    fn touched(&mut self, r: u16, n: u16) {
        if let Some(c) = self.cmp {
            let hit = |s: Side| matches!(s, Side::Reg(x, _) if x >= r && x < r + n);
            if hit(c.a) || hit(c.b) {
                self.cmp = None;
            }
        }
    }

    fn kill(&mut self, r: u16, n: u16) {
        for k in r..r.saturating_add(n) {
            if let Some(slot) = self.r.get_mut(k as usize) {
                *slot = Iv::TOP;
            }
        }
        self.touched(r, n);
    }

    /// `self` joined with `o`; widened for the registers that keep changing (`widen`). Whether `self` changed.
    fn merge(&mut self, o: &State, widen: bool) -> bool {
        let mut changed = false;
        for (a, b) in self.r.iter_mut().zip(o.r.iter()) {
            let mut j = a.join(*b);
            if j != *a {
                if widen {
                    if j.hi > a.hi {
                        j.hi = u32::MAX;
                    }
                    if j.lo < a.lo {
                        j.lo = 0;
                    }
                    j.tz = 0;
                    j.residue = None;
                    j.signed = None;
                }
                *a = j;
                changed = true;
            }
        }
        // A compare survives a join only when both sides carry it, with the same ranges.
        if self.cmp != o.cmp && self.cmp.is_some() {
            self.cmp = None;
        }
        changed
    }
}

/// The value of operand `op` of `ins`: a register's range, an inline or literal constant, else the whole range.
fn operand(st: &State, ins: &Inst, op: u16) -> Iv {
    match op {
        0..=107 | 124 => st.r[op as usize],
        INLINE_ZERO..=192 => Iv::constant(u32::from(op - INLINE_ZERO)),
        INLINE_NEG_ONE..=208 => Iv::constant((-(i32::from(op) - 192)) as u32),
        crate::OP_LITERAL => ins.lit.map_or(Iv::TOP, Iv::constant),
        crate::OP_NULL => Iv::constant(0),
        _ => Iv::TOP,
    }
}

/// The operand as a compare side: a register keeps its number so an edge can narrow it.
fn side(st: &State, ins: &Inst, op: u16) -> Side {
    match op {
        0..=107 | 124 => Side::Reg(op, st.r[op as usize]),
        _ => match operand(st, ins, op).as_const() {
            Some(c) => Side::Const(c),
            None => Side::Reg(u16::MAX, Iv::TOP),
        },
    }
}

fn mask_above(v: u32) -> u32 {
    if v == 0 { 0 } else { u32::MAX >> v.leading_zeros() }
}

fn pair(name: &str) -> bool {
    name.ends_with("_b64") || name.ends_with("_u64") || name.ends_with("_i64") || name == "s_getpc_b64" || name == "s_swappc_b64"
}

fn smem_dwords(name: &str) -> u16 {
    if name.ends_with("dwordx16") {
        16
    } else if name.ends_with("dwordx8") {
        8
    } else if name.ends_with("dwordx4") {
        4
    } else if name.ends_with("dwordx2") {
        2
    } else {
        1
    }
}

fn sop2_value(name: &str, st: &State, ins: &Inst) -> Iv {
    let a = operand(st, ins, ins.ssrc0());
    let b = operand(st, ins, ins.ssrc1());
    let (la, ha, lb, hb) = (u64::from(a.lo), u64::from(a.hi), u64::from(b.lo), u64::from(b.hi));
    match name {
        // D = S0 + S1 (the carry goes to SCC): exact while the sum stays in 32 bits.
        "s_add_u32" | "s_add_i32" => Iv::range(la + lb, ha + hb, a.tz.min(b.tz)).with_residue(a.residue_with(b, u8::wrapping_add)),
        "s_sub_u32" | "s_sub_i32" if la >= hb => Iv::range(la - hb, ha - lb, a.tz.min(b.tz)).with_residue(a.residue_with(b, u8::wrapping_sub)),
        "s_mul_i32" => Iv::range(la * lb, ha * hb, a.tz.saturating_add(b.tz).min(32)).with_residue(a.residue_with(b, u8::wrapping_mul)),
        // D = S0 << S1[4:0] (ISA, SOP2: S_LSHL_B32).
        "s_lshl_b32" => match b.as_const() {
            Some(n) => {
                let n = n & 31;
                Iv::range(la << n, ha << n, a.tz.saturating_add(n as u8).min(32))
                    .with_residue(if n >= 5 { Some(0) } else { a.residue.map(|r| (u32::from(r) << n) as u8) })
            }
            None => Iv::TOP,
        },
        "s_lshr_b32" => match b.as_const() {
            Some(n) => {
                let n = n & 31;
                Iv::range(la >> n, ha >> n, a.tz.saturating_sub(n as u8))
            }
            // The shift amount is S1[4:0]: at most 31 places, never larger than S0.
            None => Iv::range(0, ha, 0),
        },
        "s_ashr_i32" if a.hi <= i32::MAX as u32 => match b.as_const() {
            Some(n) => {
                let n = n & 31;
                Iv::range(la >> n, ha >> n, a.tz.saturating_sub(n as u8))
            }
            None => Iv::range(0, ha, 0),
        },
        "s_lshl1_add_u32" | "s_lshl2_add_u32" | "s_lshl3_add_u32" | "s_lshl4_add_u32" => {
            let n = u32::from(name.as_bytes()[7] - b'0');
            Iv::range((la << n) + lb, (ha << n) + hb, (a.tz.saturating_add(n as u8)).min(b.tz))
        }
        // RDNA2 ISA §12.2: AND cannot set a bit either operand cleared. MIN and MAX select an
        // operand, so the trailing zeros common to both survive. Keep signed bounds for either order of a clamp.
        "s_and_b32" => Iv::range(0, ha.min(hb), a.tz.max(b.tz)),
        "s_andn2_b32" => b.as_const().map_or(Iv::range(0, ha, a.tz), |mask| {
            Iv::range(0, ha.min(u64::from(!mask)), a.tz.max((!mask).trailing_zeros() as u8))
        }),
        "s_or_b32" | "s_xor_b32" => Iv::range(0, u64::from(mask_above(a.hi | b.hi)), a.tz.min(b.tz))
            .with_residue(a.residue_with(b, |a, b| if name == "s_or_b32" { a | b } else { a ^ b })),
        "s_min_u32" => Iv::range(la.min(lb), ha.min(hb), a.tz.min(b.tz)),
        "s_max_u32" => Iv::range(la.max(lb), ha.max(hb), a.tz.min(b.tz)),
        "s_min_i32" | "s_max_i32" => {
            let ((la, ha), (lb, hb)) = (a.signed_bounds(), b.signed_bounds());
            let select = if name == "s_min_i32" { i32::min } else { i32::max };
            Iv::from_signed(select(la, lb), select(ha, hb), a.tz.min(b.tz))
        }
        // D = (S0 >> S1[4:0]) & ((1 << S1[22:16]) - 1) (ISA, SOP2: S_BFE_U32).
        "s_bfe_u32" => match b.as_const() {
            Some(c) => {
                let (off, w) = (c & 31, (c >> 16) & 0x7F);
                let by_width = if w >= 32 { u64::MAX } else { (1u64 << w) - 1 };
                if w == 0 {
                    Iv::constant(0)
                } else {
                    Iv::range(0, (ha >> off).min(by_width), 0)
                }
            }
            None => Iv::TOP,
        },
        // S_CSELECT_B32: S0 when SCC, else S1.
        "s_cselect_b32" => match st.cmp {
            Some(cmp) => operand(&on_edge(st, cmp, true), ins, ins.ssrc0())
                .join(operand(&on_edge(st, cmp, false), ins, ins.ssrc1())),
            None => a.join(b),
        },
        "s_and_b64" | "s_or_b64" => Iv::TOP,
        _ => Iv::TOP,
    }
}

fn sop1_value(name: &str, st: &State, ins: &Inst) -> Iv {
    let a = operand(st, ins, ins.ssrc0());
    match name {
        "s_mov_b32" => a,
        // The count of one bits of a 32-bit value (ISA, SOP1: S_BCNT1_I32_B32): 0 to 32.
        "s_bcnt1_i32_b32" | "s_bcnt0_i32_b32" => Iv::range(0, 32, 0),
        "s_not_b32" => match a.as_const() {
            Some(c) => Iv::constant(!c),
            None => Iv::TOP,
        },
        // The position of the first one bit from the LSB, -1 when there is none (RDNA 2 ISA, SOP1: S_FF1_I32_B32:
        // `D.i = -1; for i in 0 ... 31: if S0[i] == 1 then D.i = i; break`). A source known not to be zero never gives -1; the
        // position is at least the trailing zero bits every value of the range has, and at most the position of the highest
        // bit the range's top has (a value with a one below it cannot have its first one above). A source that may be zero
        // keeps the whole range (-1 is 0xFFFFFFFF).
        "s_ff1_i32_b32" if a.lo >= 1 => Iv::range(u64::from(a.tz.min(31)), u64::from(31 - a.hi.leading_zeros()), 0),
        _ => Iv::TOP,
    }
}

fn sopk_value(name: &str, st: &State, ins: &Inst, d: u16) -> Option<Iv> {
    let imm = i32::from(ins.simm16() as i16);
    let cur = st.r.get(d as usize).copied().unwrap_or(Iv::TOP);
    match name {
        // D = signext(SIMM16) (ISA, SOPK: S_MOVK_I32).
        "s_movk_i32" => Some(Iv::constant(imm as u32)),
        // D = D + signext(SIMM16) (S_ADDK_I32).
        "s_addk_i32" if imm >= 0 => Some(Iv::range(u64::from(cur.lo) + imm as u64, u64::from(cur.hi) + imm as u64, if imm == 0 { cur.tz } else { cur.tz.min(imm.trailing_zeros() as u8) })),
        "s_addk_i32" if cur.lo >= imm.unsigned_abs() => Some(Iv::range(u64::from(cur.lo - imm.unsigned_abs()), u64::from(cur.hi - imm.unsigned_abs()), cur.tz.min(imm.trailing_zeros() as u8))),
        // D = D * signext(SIMM16) (S_MULK_I32).
        "s_mulk_i32" if imm >= 0 => Some(Iv::range(u64::from(cur.lo) * imm as u64, u64::from(cur.hi) * imm as u64, cur.tz.saturating_add(if imm == 0 { 32 } else { imm.trailing_zeros() as u8 }).min(32))),
        _ => None,
    }
}

/// The relation and the sides of a scalar compare, when it is one the edges can use. A signed compare is read as
/// unsigned only while both sides are below 2^31 (the two orders agree there).
fn compare(st: &State, ins: &Inst, name: &str) -> Option<Cmp> {
    let (kind, signed) = if let Some(k) = name.strip_prefix("s_cmp_") {
        (k, k.ends_with("_i32"))
    } else if let Some(k) = name.strip_prefix("s_cmpk_") {
        (k, k.ends_with("_i32"))
    } else {
        return None;
    };
    let rel = match kind.split('_').next()? {
        "eq" => Rel::Eq,
        "lg" => Rel::Ne,
        "lt" => Rel::Lt,
        "le" => Rel::Le,
        "gt" => Rel::Gt,
        "ge" => Rel::Ge,
        _ => return None,
    };
    if !(kind.ends_with("_u32") || kind.ends_with("_i32")) {
        return None;
    }
    let (a, b) = if ins.enc == Enc::Sopk {
        // S0 is the SDST field, the constant SIMM16: zero-extended for the unsigned forms, sign-extended for the signed
        // ones (ISA, SOPK: S_CMPK_*).
        let imm = if signed { i32::from(ins.simm16() as i16) as u32 } else { u32::from(ins.simm16()) };
        (side(st, ins, ins.sdst()), Side::Const(imm))
    } else {
        (side(st, ins, ins.ssrc0()), side(st, ins, ins.ssrc1()))
    };
    if signed && (a.iv().hi > i32::MAX as u32 || b.iv().hi > i32::MAX as u32) {
        return None;
    }
    Some(Cmp { rel, a, b })
}

/// `a rel b` is known true: the range of `a` it leaves, against the range of `b` (all unsigned).
fn narrow(a: Iv, rel: Rel, b: Iv) -> Iv {
    let (mut lo, mut hi) = (a.lo, a.hi);
    match rel {
        Rel::Lt => {
            if b.hi == 0 {
                return a;
            }
            hi = hi.min(b.hi - 1);
        }
        Rel::Le => hi = hi.min(b.hi),
        Rel::Gt => {
            if b.lo == u32::MAX {
                return a;
            }
            lo = lo.max(b.lo + 1);
        }
        Rel::Ge => lo = lo.max(b.lo),
        Rel::Eq => {
            lo = lo.max(b.lo);
            hi = hi.min(b.hi);
        }
        // `a != b` against a single value trims an end of the range that is that value (the only exact narrowing a range allows).
        Rel::Ne => {
            if b.lo == b.hi {
                if lo == b.lo && lo < hi {
                    lo += 1;
                } else if hi == b.lo && hi > lo {
                    hi -= 1;
                }
            }
        }
    }
    if lo > hi {
        // This edge cannot be taken: leave the range as it was.
        return a;
    }
    Iv::range(u64::from(lo), u64::from(hi), a.tz).with_residue(a.residue)
}

/// The state on an edge where the compare `c` is known to have come out `holds`.
fn on_edge(st: &State, c: Cmp, holds: bool) -> State {
    let mut out = st.clone();
    let rel = if holds { c.rel } else { c.rel.negate() };
    if let Side::Reg(r, iv) = c.a {
        if (r as usize) < REGS {
            out.r[r as usize] = narrow(iv, rel, c.b.iv());
        }
    }
    if let Side::Reg(r, iv) = c.b {
        if (r as usize) < REGS {
            out.r[r as usize] = narrow(iv, rel.flip(), c.a.iv());
        }
    }
    out.cmp = None;
    out
}

/// One instruction's effect on the scalar registers.
fn step(st: &mut State, ins: &Inst, lane_read: Option<(u32, u32, u8)>) {
    let name = ins.base_name().unwrap_or("");
    match ins.enc {
        Enc::Sop1 => {
            let d = ins.sdst();
            if name.starts_with("s_movrel") {
                // An indirect write (the register is picked by M0): any register may change.
                st.kill(0, REGS as u16);
                return;
            }
            let v = sop1_value(name, st, ins);
            st.kill(d, if pair(name) { 2 } else { 1 });
            if !pair(name) {
                st.set(d, v);
            }
            st.cmp = None;
        }
        Enc::Sop2 => {
            let d = ins.sdst();
            let v = sop2_value(name, st, ins);
            st.kill(d, if pair(name) { 2 } else { 1 });
            if !pair(name) {
                st.set(d, v);
            }
            st.cmp = None;
        }
        Enc::Sopk => {
            let d = ins.sdst();
            if let Some(c) = compare(st, ins, name) {
                st.cmp = Some(c);
                return;
            }
            if name.starts_with("s_cmpk_") {
                st.cmp = None;
                return;
            }
            if name.starts_with("s_setreg") || name == "s_version" {
                return;
            }
            let v = sopk_value(name, st, ins, d);
            st.kill(d, 1);
            if let Some(v) = v {
                st.set(d, v);
            }
            st.cmp = None;
        }
        Enc::Sopc => {
            st.cmp = compare(st, ins, name);
        }
        Enc::Smem => {
            let name = ins.base_name().unwrap_or("");
            if name.starts_with("s_store") || name.starts_with("s_buffer_store") {
                return;
            }
            if name.starts_with("s_load") || name.starts_with("s_buffer_load") {
                st.kill(ins.sdst(), smem_dwords(name));
            } else {
                // memtime, atomics with a return, cache operations: the destination pair at most.
                st.kill(ins.sdst(), 2);
            }
        }
        Enc::Vop1 | Enc::Vop2 | Enc::Vop3 | Enc::Vop3p | Enc::Vopc => {
            // The scalar results of vector instructions: a lane read (into the destination field), a carry or a compare
            // mask (VCC, or the SDST of the VOP3B forms). A VOPC `v_cmpx` (no SDWA or DPP word) writes EXEC and not VCC
            // (RDNA 2 ISA, 6.3, Table 23 "VALU Compare Instruction Set": V_CMP "Write VCC", V_CMPX "Write exec").
            if !(ins.enc == Enc::Vopc && ins.ext == crate::Ext::None && name.starts_with("v_cmpx_")) {
                st.kill(crate::OP_VCC_LO, 2);
            }
            if matches!(name, "v_readfirstlane_b32" | "v_readlane_b32") {
                st.kill(ins.vdst(), 1);
                if let Some((lo, hi, tz)) = lane_read {
                    st.set(ins.vdst(), Iv::range(u64::from(lo), u64::from(hi), tz));
                }
            }
            if ins.enc == Enc::Vop3 {
                if ins.is_vop3b() {
                    st.kill(ins.vop3_sdst(), 2);
                } else if crate::vop3_kind(ins.op) == crate::Vop3Kind::FromVopc {
                    st.kill(ins.vdst(), 2);
                }
            }
            if ins.enc == Enc::Vopc {
                if let Some(d) = ins.sdwa_sdst() {
                    st.kill(d, 2);
                }
            }
            st.cmp = None;
        }
        // Vector memory, LDS, export and interpolation write no scalar register.
        Enc::Sopp | Enc::Vintrp | Enc::Ds | Enc::Mubuf | Enc::Mtbuf | Enc::Mimg | Enc::Exp | Enc::Flat | Enc::Global | Enc::Scratch => {}
    }
}

/// The largest value, and the trailing zero bits, of the offset register of each load in `loads` (the pcs of
/// run-time-offset scalar loads), at the load. A load whose register is not bounded on every path is absent.
pub fn offset_ranges(code: &[Inst], loads: &[u32]) -> HashMap<u32, (u32, u8)> {
    offset_ranges_with_lane_reads(code, loads, &crate::HashMap::default(), false)
}

pub(crate) fn offset_ranges_with_lane_reads(
    code: &[Inst], loads: &[u32], lane_reads: &crate::HashMap<u32, (u32, u32, u8)>, native: bool,
) -> HashMap<u32, (u32, u8)> {
    offset_facts(code, loads, lane_reads, native).into_iter()
        .filter(|(_, (hi, _, _))| *hi != u32::MAX)
        .map(|(pc, (hi, tz, _))| (pc, (hi, tz))).collect()
}

/// The high end and grid residue in the origin used by the table lookup.
pub(crate) fn offset_facts(
    code: &[Inst], loads: &[u32], lane_reads: &crate::HashMap<u32, (u32, u32, u8)>, native: bool,
) -> HashMap<u32, (u32, u8, Option<u8>)> {
    let n = code.len();
    let mut found = HashMap::new();
    if n == 0 || loads.is_empty() {
        return found;
    }
    let index: HashMap<u32, usize> = code.iter().enumerate().map(|(i, ins)| (ins.pc, i)).collect();
    if code.iter().any(|ins| {
        matches!(ins.base_name(), Some("s_setpc_b64" | "s_swappc_b64" | "s_rfe_b64" | "s_call_b64"))
            || (native && matches!(ins.base_name(), Some("s_memtime" | "s_memrealtime" | "s_get_waveid_in_workgroup")))
            || ins.branch_target().is_some_and(|target| !index.contains_key(&target))
    }) {
        return found;
    }
    let mut starts = BTreeSet::new();
    starts.insert(0usize);
    for (i, ins) in code.iter().enumerate() {
        if let Some(t) = ins.branch_target() {
            if let Some(&j) = index.get(&t) {
                starts.insert(j);
            }
            if i + 1 < n {
                starts.insert(i + 1);
            }
        }
        if ins.is_endpgm() && i + 1 < n {
            starts.insert(i + 1);
        }
    }
    let starts: Vec<usize> = starts.into_iter().collect();
    let block_at: HashMap<usize, usize> = starts.iter().enumerate().map(|(b, &s)| (s, b)).collect();
    let end = |b: usize| starts.get(b + 1).copied().unwrap_or(n);
    let succ: Vec<(Option<usize>, Option<usize>)> = (0..starts.len())
        .map(|b| {
            let e = end(b);
            let last = &code[e - 1];
            if last.is_endpgm() {
                return (None, None);
            }
            let fall = (e < n).then(|| block_at[&e]);
            match last.branch_target() {
                Some(t) => {
                    let target = index.get(&t).map(|j| block_at[j]);
                    if last.name() == Some("s_branch") { (target, None) } else { (target, fall) }
                }
                None => (None, fall),
            }
        })
        .collect();
    let mut entry: Vec<Option<State>> = vec![None; starts.len()];
    entry[0] = Some(State::top());
    let mut work: VecDeque<usize> = VecDeque::from([0]);
    let mut queued = vec![false; starts.len()];
    queued[0] = true;
    let mut visits = vec![0u32; starts.len()];
    // A block entry that changed this often widens to the whole range for what moved: a counted loop of up to
    // `IMAGE_TABLE_LEN` entries (64) converges exactly before it, one that keeps growing is cut.
    const WIDEN_AFTER: u32 = 80;
    // A hard stop on the visits of one block, widened ranges included: every register of it is then unknown.
    const MAX_VISITS: u32 = 400;
    while let Some(b) = work.pop_front() {
        queued[b] = false;
        let mut st = entry[b].clone().unwrap();
        st.cmp = None;
        for ins in &code[starts[b]..end(b)] {
            step(&mut st, ins, lane_reads.get(&ins.pc).copied());
        }
        let last = &code[end(b) - 1];
        let (taken, fall) = succ[b];
        let scc = match last.name() {
            Some("s_cbranch_scc1") => Some(true),
            Some("s_cbranch_scc0") => Some(false),
            _ => None,
        };
        for (sb, holds) in [(taken, scc), (fall, scc.map(|t| !t))] {
            let Some(sb) = sb else { continue };
            let edge = match (st.cmp, holds) {
                (Some(c), Some(h)) => on_edge(&st, c, h),
                _ => {
                    let mut e = st.clone();
                    e.cmp = None;
                    e
                }
            };
            let changed = match &mut entry[sb] {
                None => {
                    entry[sb] = Some(edge);
                    true
                }
                Some(old) => {
                    let changed = old.merge(&edge, visits[sb] >= WIDEN_AFTER);
                    if changed {
                        visits[sb] += 1;
                    }
                    changed
                }
            };
            if changed && visits[sb] > MAX_VISITS {
                // Cannot converge: every register of the block is unknown from here.
                entry[sb] = Some(State::top());
            }
            if changed && !queued[sb] {
                queued[sb] = true;
                work.push_back(sb);
            }
        }
    }
    for b in 0..starts.len() {
        let Some(mut st) = entry[b].clone() else { continue };
        for ins in &code[starts[b]..end(b)] {
            if loads.contains(&ins.pc) {
                let off = ins.smem_soffset();
                let mut iv = operand(&st, ins, off);
                let imm = ins.smem_offset();
                if native {
                    let scalar_descriptor = ins.base_name().is_some_and(|name| name.starts_with("s_buffer_load"));
                    // The pointer form folds a nonnegative immediate into the
                    // origin. SMEM ignores the low bits (RDNA2 ISA §7.2.1).
                    let add = if scalar_descriptor { imm } else { (imm & !3).min(0) };
                    let lo = i64::from(iv.lo) + i64::from(add);
                    let hi = i64::from(iv.hi) + i64::from(add);
                    let raw_end = hi + if scalar_descriptor { 0 } else { i64::from((imm & !3).max(0)) };
                    if lo < 0 || raw_end > i64::from(u32::MAX) {
                        iv = Iv::TOP;
                    } else {
                        iv = Iv::range(lo as u64, hi as u64, iv.tz.min(add.trailing_zeros() as u8))
                            .with_residue(iv.residue.map(|r| r.wrapping_add(add as u8)));
                    }
                }
                found.insert(ins.pc, (iv.hi, iv.tz, iv.residue.map(|r| r & !3)));
            }
            step(&mut st, ins, lane_reads.get(&ins.pc).copied());
        }
    }
    found
}

#[cfg(test)]
mod tests {
    use super::*;

    fn enc_sop2(op: u32, sdst: u32, s0: u32, s1: u32) -> u32 {
        (0b10 << 30) | (op << 23) | (sdst << 16) | (s1 << 8) | s0
    }
    fn enc_sop1(op: u32, sdst: u32, s0: u32) -> u32 {
        (0x17D << 23) | (sdst << 16) | (op << 8) | s0
    }
    fn enc_vopc(op: u32, src0: u32, vsrc1: u32) -> u32 {
        (0x3E << 25) | (op << 17) | (vsrc1 << 9) | src0
    }
    fn enc_sopk(op: u32, sdst: u32, imm: u32) -> u32 {
        (0b1011 << 28) | (op << 23) | (sdst << 16) | (imm & 0xFFFF)
    }
    fn enc_sopc(op: u32, s0: u32, s1: u32) -> u32 {
        (0x17E << 23) | (op << 16) | (s1 << 8) | s0
    }
    fn enc_sopp(op: u32, simm: i16) -> u32 {
        (0x17F << 23) | (op << 16) | u32::from(simm as u16)
    }
    /// `s_load_dwordx8 s[sdst], s[sbase*2..], soffset` (gfx10 SMEM: SOE set, the SOFFSET field names the register).
    fn enc_smem_x8(sdst: u32, sbase_pair: u32, soffset: u32) -> [u32; 2] {
        let op = op_of(crate::tables::SMEM, "s_load_dwordx8");
        [(0b111101 << 26) | (op << 18) | (sdst << 6) | sbase_pair, (soffset << 25) | 0]
    }
    fn op_of(table: crate::tables::Table, name: &str) -> u32 {
        table.iter().find(|(_, n)| n.split('/').next() == Some(name)).unwrap_or_else(|| panic!("{name}")).0 as u32
    }
    fn sop2(name: &str, d: u32, a: u32, b: u32) -> u32 {
        enc_sop2(op_of(crate::tables::SOP2, name), d, a, b)
    }
    fn sop1(name: &str, d: u32, a: u32) -> u32 {
        enc_sop1(op_of(crate::tables::SOP1, name), d, a)
    }
    fn sopk(name: &str, d: u32, imm: u32) -> u32 {
        enc_sopk(op_of(crate::tables::SOPK, name), d, imm)
    }
    fn sopc(name: &str, a: u32, b: u32) -> u32 {
        enc_sopc(op_of(crate::tables::SOPC, name), a, b)
    }
    fn sopp(name: &str, simm: i16) -> u32 {
        enc_sopp(op_of(crate::tables::SOPP, name), simm)
    }
    const ENDPGM: u32 = (0x17F << 23) | (1 << 16);

    fn bound(words: &[u32]) -> Option<(u32, u8)> {
        let code = crate::decode_program(words).unwrap();
        let load = code.iter().find(|i| i.name() == Some("s_load_dwordx8")).expect("a table load").pc;
        offset_ranges(&code, &[load]).get(&load).copied()
    }

    fn table_load(offset_reg: u32) -> Vec<u32> {
        enc_smem_x8(8, 2, offset_reg).to_vec()
    }

    fn native_table(prefix: &[u32], immediate: i32) -> crate::analysis::Plan {
        let mut words = prefix.to_vec();
        let mut load = table_load(1);
        load[1] |= immediate as u32 & 0x1f_ffff;
        let mimg = (0x3c << 26) | (op_of(crate::tables::MIMG, "image_load") << 18) | (0xf << 8) | (1 << 3);
        words.extend(load);
        words.extend([0xbf8c_c07f, mimg, 4 << 8 | 2 << 16, ENDPGM]);
        let code = crate::decode_program(&words).unwrap();
        let plan = crate::analysis::analyze_native(&code, 6, 0, &Default::default());
        assert!(plan.errors.is_empty(), "{:?}", plan.errors);
        plan
    }

    #[test]
    fn scalar_min_masks_and_both_signed_clamp_orders_prove_the_native_table() {
        let shift = sop2("s_lshl_b32", 1, 1, 133);
        let yes = [
            vec![sop2("s_and_b32", 1, 0, 135)],
            vec![sop2("s_min_u32", 1, 0, 135)],
            vec![sop2("s_max_i32", 1, 0, 128), sop2("s_min_i32", 1, 1, 135)],
            vec![sop2("s_min_i32", 1, 0, 135), sop2("s_max_i32", 1, 1, 128)],
            vec![sopc("s_cmp_lt_u32", 0, 135), sop2("s_cselect_b32", 1, 0, 135)],
        ];
        for mut prefix in yes {
            prefix.push(shift);
            let plan = native_table(&prefix, 0);
            assert_eq!(plan.resources[plan.table_backings[0].0].proven_extent, Some(8 * 32), "{prefix:x?}");
        }
        for mut prefix in [vec![sop2("s_min_i32", 1, 0, 135)], vec![sop1("s_mov_b32", 1, 0)]] {
            prefix.push(shift);
            let plan = native_table(&prefix, 0);
            assert_eq!(plan.resources[plan.table_backings[0].0].proven_extent, None, "{prefix:x?}");
        }
    }

    #[test]
    fn native_table_offsets_account_for_signed_smem_displacements() {
        let prefix = [sop2("s_and_b32", 1, 0, 135), sop2("s_lshl_b32", 1, 1, 133), sop2("s_add_u32", 1, 1, 160)];
        for (immediate, expected_bytes, delta) in [(-32, Some(8 * 32), 0), (0, Some(9 * 32), 0), (32, Some(9 * 32), 32), (-64, None, 0)] {
            let plan = native_table(&prefix, immediate);
            let (table, _, backing_delta) = plan.table_backings[0];
            assert_eq!(plan.resources[table].proven_extent, expected_bytes, "immediate {immediate}");
            assert_eq!(backing_delta, delta);
        }
    }

    #[test]
    fn a_first_lane_read_keeps_the_vector_clamp_and_the_alignment_of_the_entry_offset() {
        let shift = (op_of(crate::tables::VOP2, "v_lshlrev_b32") << 25) | (1 << 17) | (1 << 9) | 133;
        let firstlane = (0x3f << 25) | (1 << 17) | (op_of(crate::tables::VOP1, "v_readfirstlane_b32") << 9) | 257;
        for op in ["v_min3_u32", "v_med3_u32", "v_med3_i32"] {
            let (a, b) = if op == "v_min3_u32" { (135, 136) } else { (128, 135) };
            let order = 0xd400_0000 | (op_of(crate::tables::VOP3, op) << 16) | 1;
            let form = a << 9 | b << 18 | 256;
            let good = native_table(&[order, form, shift, firstlane], 0);
            let bad = native_table(&[order, form, firstlane], 0);
            assert_eq!(good.resources[good.table_backings[0].0].proven_extent, Some(8 * 32), "{op}");
            assert_eq!(bad.resources[bad.table_backings[0].0].proven_extent, None, "{op} result is not a whole-entry offset");
        }
    }

    #[test]
    fn a_constant_shifted_index_is_bounded() {
        // s0 = 5; s1 = s0 << 5: 160, a multiple of 32.
        let mut w = vec![sopk("s_movk_i32", 0, 5), sop2("s_lshl_b32", 1, 0, 128 + 5)];
        w.extend(table_load(1));
        w.push(ENDPGM);
        assert_eq!(bound(&w), Some((160, 5)));
    }

    #[test]
    fn a_masked_index_is_bounded_by_the_mask_and_a_loaded_one_is_not() {
        // s1 = s0 & 7 (s0 unknown: a user register) then << 5.
        let mut w = vec![sop2("s_and_b32", 1, 0, 128 + 7), sop2("s_lshl_b32", 1, 1, 128 + 5)];
        w.extend(table_load(1));
        w.push(ENDPGM);
        assert_eq!(bound(&w), Some((7 << 5, 5)));
        // The same without the mask.
        let mut w = vec![sop2("s_lshl_b32", 1, 0, 128 + 5)];
        w.extend(table_load(1));
        w.push(ENDPGM);
        assert_eq!(bound(&w), None);
    }

    #[test]
    fn a_counted_loop_is_bounded_by_its_exit_test() {
        // s1 = 0; loop: load [s1]; s1 += 32; s_cmp_lt_u32 s1, 256; s_cbranch_scc1 loop.
        let mut w = vec![sopk("s_movk_i32", 1, 0)];
        let loop_at = w.len();
        w.extend(table_load(1));
        w.push(sop2("s_add_u32", 1, 1, 128 + 32));
        w.push(sopc("s_cmp_lt_u32", 1, 255));
        // Literal 256 is a second dword: use the compare against s2 = 256 instead.
        w.pop();
        w.insert(loop_at, sopk("s_movk_i32", 2, 256));
        let loop_at = loop_at + 1;
        w.push(sopc("s_cmp_lt_u32", 1, 2));
        let back = loop_at as i32 - (w.len() as i32 + 1);
        w.push(sopp("s_cbranch_scc1", back as i16));
        w.push(ENDPGM);
        // The load sees s1 below 256 (the add's result is below 256 on the edge that loops back): every value a multiple
        // of 32, the range's top the last value of the edge's test.
        assert_eq!(bound(&w), Some((255, 5)));
    }

    #[test]
    fn an_uncounted_loop_is_not_bounded() {
        // The same loop with no exit test on s1.
        let mut w = vec![sopk("s_movk_i32", 1, 0)];
        let loop_at = w.len();
        w.extend(table_load(1));
        w.push(sop2("s_add_u32", 1, 1, 128 + 32));
        w.push(sopc("s_cmp_lg_u32", 3, 128));
        let back = loop_at as i32 - (w.len() as i32 + 1);
        w.push(sopp("s_cbranch_scc1", back as i16));
        w.push(ENDPGM);
        assert_eq!(bound(&w), None);
    }

    #[test]
    fn a_register_written_by_a_load_or_a_lane_read_is_unbounded() {
        let mut w = vec![sopk("s_movk_i32", 1, 3)];
        // s_load_dword s1 from s[2:3]: the destination is unknown afterwards.
        let op = op_of(crate::tables::SMEM, "s_load_dword");
        w.extend([(0b111101 << 26) | (op << 18) | (1 << 6) | 1, 0]);
        w.extend(table_load(1));
        w.push(ENDPGM);
        assert_eq!(bound(&w), None);
    }

    /// An instruction the analysis has no rule for (here `s_xnor_b32`, a scalar ALU op with no arm) leaves its destination unknown: the
    /// load that reads it has no bound (the caller names that `image_table_extent_unknown`), even from constants; a later mask puts a
    /// bound back, and the unknown register is not guessed.
    #[test]
    fn an_instruction_with_no_rule_gives_no_bound_until_a_mask_bounds_it_again() {
        let mut w = vec![sopk("s_movk_i32", 0, 5), sop2("s_xnor_b32", 1, 0, 0)];
        w.extend(table_load(1));
        w.push(ENDPGM);
        assert_eq!(bound(&w), None);
        let mut w = vec![sopk("s_movk_i32", 0, 5), sop2("s_xnor_b32", 1, 0, 0), sop2("s_and_b32", 1, 1, 128 + 7), sop2("s_lshl_b32", 1, 1, 128 + 5)];
        w.extend(table_load(1));
        w.push(ENDPGM);
        assert_eq!(bound(&w), Some((7 << 5, 5)));
    }

    #[test]
    fn a_pointer_table_takes_the_proven_length_and_an_unproven_one_has_none() {
        use crate::analysis::{table_proven_extents_for_test, Prov, Ptr, ResKind, Resource};
        let table = |w: &[u32]| {
            let code = crate::decode_program(w).unwrap();
            let pc = code.iter().find(|i| i.name() == Some("s_load_dwordx8")).unwrap().pc;
            let ptr = Ptr::User(0);
            let res = Resource {
                kind: ResKind::ImageTable, dwords: vec![Prov::PtrLo(ptr.clone(), 0x10), Prov::PtrHi(ptr, 0x10)], written: false, read: true,
                formatted: false, atomic: false, table: Some(pc), extent: None, proven_extent: None, proven_index: 0, proven_voffset: 0, proven_soffset: 0, scalar: false,
            };
            table_proven_extents_for_test(&code, res)
        };
        let mut w = vec![sopk("s_movk_i32", 0, 5), sop2("s_lshl_b32", 1, 0, 128 + 5)];
        w.extend(table_load(1));
        w.push(ENDPGM);
        // Offsets 0..=160 reach six entries: 192 bytes.
        assert_eq!(table(&w), Some(192));
        // An offset that is a whole number of entries is not proven by a shift of nothing.
        let mut w = vec![sopk("s_movk_i32", 1, 33)];
        w.extend(table_load(1));
        w.push(ENDPGM);
        assert_eq!(table(&w), None);
    }

    /// The waterfall loop the game's compiler makes for a lane-divergent table index: the lanes' index bits are OR-ed into a
    /// scalar mask (a lane read, unknown), and each pass takes the first set bit (`s_ff1_i32_b32`), loads that entry
    /// (`index << 5`) and clears the bit, until the mask is zero. The first-one position of a mask known not to be zero is
    /// 0 to 31 (RDNA 2 ISA, SOP1: S_FF1_I32_B32), so the table has 32 entries at most.
    fn waterfall(with_exit_test: bool, offset_reg: u32, between: &[u32]) -> Vec<u32> {
        // s2: the mask (unknown). loop: [s_cmp_lg_u32 0, s2; s_cbranch_scc0 done]; s3 = ff1(s2); s4 = s3 << 5; load [s4];
        // s2 &= ~(1 << s3) (the clearing: an unknown result); branch loop.
        let mut w = vec![sop2("s_or_b32", 2, 0, 1)];
        let head = w.len();
        let exit_at = w.len() + 1;
        if with_exit_test {
            w.push(sopc("s_cmp_lg_u32", 128, 2));
            w.push(0);
        }
        w.push(sop1("s_ff1_i32_b32", 3, 2));
        w.extend_from_slice(between);
        w.push(sop2("s_lshl_b32", 4, 3, 128 + 5));
        w.extend(table_load(offset_reg));
        w.push(sop1("s_bitset0_b32", 2, 3));
        let back = head as i32 - (w.len() as i32 + 1);
        w.push(sopp("s_branch", back as i16));
        let done = w.len();
        w.push(ENDPGM);
        if with_exit_test {
            w[exit_at] = sopp("s_cbranch_scc0", (done as i32 - (exit_at as i32 + 1)) as i16);
        }
        w
    }

    #[test]
    fn a_waterfall_loops_first_set_bit_is_below_32_entries_only_when_the_mask_is_not_zero() {
        // Behind the `mask != 0` exit test: positions 0..=31, offsets up to 31 << 5.
        assert_eq!(bound(&waterfall(true, 4, &[])), Some((31 << 5, 5)));
        // The same loop with no exit test: the mask may be zero, and the position is then -1.
        assert_eq!(bound(&waterfall(false, 4, &[])), None);
    }

    #[test]
    fn a_compare_of_the_lanes_with_cmpx_writes_exec_and_leaves_the_offset_in_vcc() {
        // s_ff1 into vcc_hi (107), then `v_cmpx_eq_u32 vcc_hi, v9` (EXEC only), then vcc_lo = vcc_hi << 5 as the compiler emits.
        let cmpx = enc_vopc(op_of(crate::tables::VOPC, "v_cmpx_eq_u32"), 107, 9);
        let build = |between: u32| {
            let mut w = vec![sop2("s_or_b32", 2, 0, 1), sopc("s_cmp_lg_u32", 128, 2), 0, sop1("s_ff1_i32_b32", 107, 2), between];
            w.push(sop2("s_lshl_b32", 106, 107, 128 + 5));
            w.extend(table_load(106));
            let done = w.len() as i32;
            w[2] = sopp("s_cbranch_scc0", (done - 3) as i16);
            w.push(ENDPGM);
            w
        };
        assert_eq!(bound(&build(cmpx)), Some((31 << 5, 5)));
        // A compare that writes VCC (the non-X form) leaves nothing known of vcc_hi.
        let cmp = enc_vopc(op_of(crate::tables::VOPC, "v_cmp_eq_u32"), 107, 9);
        assert_eq!(bound(&build(cmp)), None);
    }

    #[test]
    fn s_ff1_of_a_range_is_bounded_by_its_top_bit_and_a_not_equal_test_trims_the_range() {
        // s2 = s0 & 0x30 (1 to 48 behind the `!= 0` test, no bit below bit 4): the first one is at 4 or 5.
        let mut w = vec![sop2("s_and_b32", 2, 0, 128 + 48), sopc("s_cmp_lg_u32", 128, 2), 0, sop1("s_ff1_i32_b32", 3, 2), sop2("s_lshl_b32", 4, 3, 128 + 5)];
        w.extend(table_load(4));
        w[2] = sopp("s_cbranch_scc0", (w.len() as i32 - 3) as i16);
        w.push(ENDPGM);
        assert_eq!(bound(&w), Some((5 << 5, 5)));
    }
}
