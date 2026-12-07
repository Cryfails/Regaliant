//! The number type of each colour export, from the program's own data flow.
//!
//! A 32-bit colour export (SPI_SHADER_COL_FORMAT 1, 2, 3, 9) names no number type: the render target's format says how the
//! raw bits are taken. A native shader declares the type of each output, so the type comes back from the game's code: the
//! destination type in the ISA opcode name of the instruction that made each exported VGPR (RDNA 2 ISA, instruction tables:
//! `_F32` float, `_I32` / `_I24` signed, `_U32` / `_U24` unsigned, `_B32` raw bits; V_CVT_PK_U8_F32's pseudocode is `D.u`).
//!
//! Forward data flow over the basic blocks. Each VGPR and SGPR has a set of render target classes it is valid for (`F` float,
//! `S` signed, `U` unsigned; a bit each):
//! * a typed result (an ISA opcode whose name or pseudocode gives the destination type) is that one class;
//! * an inline integer constant other than 0 is `I`, both integer classes (a float reads it as a denormal);
//! * everything else says nothing and is `ALL`: the inline constant 0 (it reads the same in every class), a literal, a load from
//!   memory, LDS or SMEM, an image result other than a sample's (the T# class is known only at run time), packed 16-bit data,
//!   a register nothing wrote, anything the pass does not know;
//! * moves, selects and lane reads pass the set of what they read; a raw `_B32` op (the bits of its operands) the sets of its
//!   operands met; joins, and a write while EXEC is not proven to be the full mask (the lanes that did not run keep the old
//!   value), meet with the old value.
//! The meet of two sets is their intersection; where it is empty (the two disagree) it is `I` when both are integer sets and
//! `ALL` otherwise: a program that mixes float and integer data in one value says nothing.
//!
//! The class of a slot is the meet over its exported components (every component of a render target has the target's number
//! type), so a slot of one float and three loaded components is float. The result says which output types the pixel stage
//! writes (`slot_mrt_class`: 1 Location per class in the set); the bits of every output are the program's, so a wrong class is
//! never a wrong picture: the draw compares the set with the target's class and refuses a mismatch (`mrt_class_mismatch`).
//!
//! Cost: compile time only, linear in the program size times the number of block-entry changes.

use crate::uniform::Cfg;
use crate::{bits, Enc, Ext, Inst, OP_EXEC_LO, OP_LITERAL};

/// Render target classes a value is valid for, a bit each.
pub const F: u8 = 1;
pub const S: u8 = 2;
pub const U: u8 = 4;
/// Both integer classes.
pub const I: u8 = S | U;
/// Every class: the value says nothing.
pub const ALL: u8 = F | S | U;

/// The meet of two sets: their intersection; where the two disagree, both integer sets give `I` and anything else `ALL`.
pub fn meet(a: u8, b: u8) -> u8 {
    match a & b {
        0 if (a | b) & F == 0 => I,
        0 => ALL,
        r => r,
    }
}

/// A set of lanes the pass can name: every lane the program started with, a mask an instruction made (`Mask`: the result of the
/// scalar instruction at that pc, such as the kill mask `s_andn2_b64 s26, s26, vcc`), the whole quads of such a mask (`Wqm`, RDNA 2
/// ISA S_WQM_B64: "Computes whole quad mode for an EXEC mask": a lane of the mask turns on its quad), or a set not named.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Lanes {
    Top,
    Full,
    Mask(u32),
    Wqm(u32),
}

impl Lanes {
    /// Whether every lane of `self` is a lane of `of`: all lanes contain every set, a set contains itself, and a quad-widened
    /// mask contains the mask it was made from.
    fn within(self, of: Lanes) -> bool {
        match (self, of) {
            (_, Lanes::Full) => true,
            (Lanes::Top, _) => false,
            (a, b) if a == b => true,
            (Lanes::Mask(a), Lanes::Wqm(b)) => a == b,
            _ => false,
        }
    }

    /// The same set with a mask value replaced: a mask made again at `pc` is not the one made before at it.
    fn without(self, pc: u32) -> Lanes {
        match self {
            Lanes::Mask(k) | Lanes::Wqm(k) if k == pc => Lanes::Top,
            other => other,
        }
    }
}

#[derive(Clone, PartialEq, Eq)]
struct St {
    v: [u8; 256],
    s: [u8; 128],
    /// The opcode that left each VGPR saying nothing (class `ALL`), for the dry run's count; "" when not known.
    why: [&'static str; 256],
    /// EXEC is proven to be the full mask the program started with.
    full: bool,
    /// SGPR pairs (bit of the first register) that hold the full mask.
    masks: u128,
    /// The lanes EXEC holds when `full` is not proven.
    exec: Lanes,
    /// The lanes each SGPR pair (by its first register) holds as a mask.
    sym: [Lanes; 108],
    /// For each VGPR the class its last write gave it and the lanes that write ran on: on those lanes the register has that class
    /// whatever it held before (`v` also meets the old value, for the lanes the write did not run on).
    fresh: [Option<(u8, Lanes)>; 256],
}

impl St {
    fn join(&mut self, o: &St) -> bool {
        let mut changed = false;
        for (k, (a, b)) in self.v.iter_mut().zip(&o.v).enumerate() {
            let m = meet(*a, *b);
            changed |= m != *a;
            if m == ALL && *a != ALL && self.why[k].is_empty() {
                self.why[k] = "join_disagree";
            }
            *a = m;
        }
        for (a, b) in self.s.iter_mut().zip(&o.s) {
            let m = meet(*a, *b);
            changed |= m != *a;
            *a = m;
        }
        for (a, b) in self.why.iter_mut().zip(&o.why) {
            if a.is_empty() {
                *a = b;
            }
        }
        let exec = if self.cur_exec() == o.cur_exec() { self.cur_exec() } else { Lanes::Top };
        let full = self.full && o.full;
        let masks = self.masks & o.masks;
        changed |= full != self.full || masks != self.masks || (!full && exec != self.exec);
        self.full = full;
        self.masks = masks;
        self.exec = exec;
        for (a, b) in self.sym.iter_mut().zip(&o.sym) {
            if *a != *b && *a != Lanes::Top {
                *a = Lanes::Top;
                changed = true;
            }
        }
        for (a, b) in self.fresh.iter_mut().zip(&o.fresh) {
            if *a != *b && a.is_some() {
                *a = None;
                changed = true;
            }
        }
        changed
    }

    /// The lanes EXEC holds now.
    fn cur_exec(&self) -> Lanes {
        if self.full { Lanes::Full } else { self.exec }
    }

    /// Forgets every lane set made by the instruction at `pc`: it is made again.
    fn forget(&mut self, pc: u32) {
        self.exec = self.exec.without(pc);
        for l in self.sym.iter_mut() {
            *l = l.without(pc);
        }
        for f in self.fresh.iter_mut() {
            if let Some((_, l)) = f {
                *l = l.without(pc);
            }
        }
    }

    /// The class of a 32-bit source operand.
    fn read(&self, op: u16) -> u8 {
        match op {
            0..=107 => self.s[op as usize],
            129..=208 => I,
            240..=248 => F,
            256..=511 => self.v[(op - 256) as usize],
            _ => ALL,
        }
    }

    fn why_of(&self, op: u16) -> &'static str {
        if (256..512).contains(&op) {
            self.why[(op - 256) as usize]
        } else if op == OP_LITERAL {
            "literal"
        } else {
            "scalar"
        }
    }

    fn put_v(&mut self, r: u16, n: u16, c: u8, why: &'static str) {
        let ran = self.cur_exec();
        for k in r..(r + n).min(256) {
            let k = k as usize;
            self.fresh[k] = (ran != Lanes::Top).then_some((c, ran));
            self.v[k] = if self.full { c } else { meet(self.v[k], c) };
            if self.v[k] == ALL {
                self.why[k] = if c == ALL { why } else { "partial_exec_disagree" };
            }
        }
    }

    fn put_s(&mut self, r: u16, n: u16, c: u8) {
        for k in r..(r + n).min(108) {
            self.s[k as usize] = c;
            self.masks &= !(1u128 << k);
            self.sym[k as usize] = Lanes::Top;
        }
    }
}

/// The class a destination of this opcode name has, and its width in registers: the first type token of the name
/// (`v_cvt_u32_f32` is a `u32`). `None`: a raw bit result (`b32`), which only a move or a bit operation passes on.
fn dest_type(name: &str) -> (Option<u8>, u16) {
    // RDNA 2 ISA, V_CVT_PK_U8_F32: "D.u = (S2.u & ~(0xff << (8 * S1.u[1:0]))) | ((flt32_to_uint8(S0.f) & 0xff) << ...)": a dword.
    if name == "v_cvt_pk_u8_f32" {
        return (Some(U), 1);
    }
    if name.starts_with("v_pk_") || name.starts_with("v_pack_") || name.starts_with("v_cvt_pk") {
        return (Some(ALL), 1);
    }
    for tok in name.split('_').skip(1) {
        let (c, w) = match tok {
            "f32" => (Some(F), 1),
            "i32" | "i24" => (Some(S), 1),
            "u32" | "u24" => (Some(U), 1),
            "b32" => (None, 1),
            "f64" | "i64" | "u64" | "b64" => (Some(ALL), 2),
            "f16" | "i16" | "u16" | "b16" | "u8" | "i8" | "i4" | "u4" => (Some(ALL), 1),
            _ => continue,
        };
        return (c, w);
    }
    (Some(ALL), 1)
}

/// Registers a load of this name writes: the size suffix of the name.
fn load_width(name: &str) -> u16 {
    let n = name;
    if n.contains("2addr") {
        return if n.ends_with("b64") { 4 } else { 2 };
    }
    for (suffix, w) in [("x16", 16), ("x8", 8), ("x4", 4), ("x3", 3), ("x2", 2), ("xyzw", 4), ("xyz", 3), ("xy", 2), ("b128", 4), ("b96", 3), ("b64", 2)] {
        if n.ends_with(suffix) {
            return if n.contains("d16") && w > 1 { (w + 1) / 2 } else { w };
        }
    }
    1
}

fn is_exec(op: u16) -> bool {
    op == OP_EXEC_LO || op == OP_EXEC_LO + 1
}

/// The lanes a scalar source operand holds as a mask: EXEC's now, an SGPR pair's, and the inline constant -1 (every lane).
fn lanes_of(st: &St, op: u16) -> Lanes {
    if is_exec(op) {
        st.cur_exec()
    } else if op < 108 {
        st.sym[op as usize]
    } else if op == 193 {
        Lanes::Full
    } else {
        Lanes::Top
    }
}

/// The state of EXEC after a scalar instruction that wrote it (`name` the opcode, `a` and `b` its sources, `d` its destination, `pc`
/// its address).
fn exec_after(st: &mut St, name: &str, a: u16, b: u16, d: u16, pc: u32) {
    let is_full_src = |st: &St, op: u16| -> bool {
        (op < 108 && st.masks >> op & 1 != 0) || op == 193 || (is_exec(op) && st.full)
    };
    let stem = name.trim_end_matches("_b64").trim_end_matches("_b32");
    let full = match stem {
        "s_mov" => is_full_src(st, a),
        "s_or" => st.full || is_full_src(st, a) || is_full_src(st, b),
        "s_and" => is_full_src(st, a) && is_full_src(st, b),
        "s_wqm" => is_full_src(st, a),
        "s_or_saveexec" => st.full,
        _ => false,
    };
    // The lanes it leaves in EXEC, where it makes a set the pass can name: a move copies the mask it names, `s_wqm` widens a mask
    // to its quads, and an AND (or AND-NOT) of EXEC is a new set, named by the instruction.
    let was = st.cur_exec();
    let lanes = match stem {
        "s_mov" => lanes_of(st, a),
        "s_wqm" => match lanes_of(st, a) {
            Lanes::Full => Lanes::Full,
            Lanes::Mask(k) | Lanes::Wqm(k) => Lanes::Wqm(k),
            Lanes::Top => Lanes::Top,
        },
        "s_and" | "s_andn2" | "s_and_saveexec" | "s_andn2_saveexec" => {
            st.forget(pc);
            Lanes::Mask(pc)
        }
        _ => Lanes::Top,
    };
    if name.contains("saveexec") && d < 108 {
        let old = st.full;
        st.put_s(d, 2, ALL);
        st.sym[d as usize] = was;
        if old {
            st.masks |= 1u128 << d;
        }
    }
    st.full = full;
    st.exec = lanes;
}

fn step(st: &mut St, ins: &Inst) {
    let name = ins.base_name().unwrap_or("");
    match ins.enc {
        Enc::Sop2 => {
            let (d, a, b) = (ins.sdst(), ins.ssrc0(), ins.ssrc1());
            if is_exec(d) {
                exec_after(st, name, a, b, d, ins.pc);
                return;
            }
            let (ty, w) = dest_type(name);
            let wide = name.ends_with("_b64") || name.ends_with("_u64") || name.ends_with("_i64");
            let c = if name.starts_with("s_cselect") { meet(st.read(a), st.read(b)) } else { ty.unwrap_or(ALL) };
            st.put_s(d, if wide { 2 } else { w }, c);
            // An AND (or AND-NOT) of two masks is a set of its own, a subset of the first (the kill mask of a discard).
            if wide && d < 108 && matches!(name.trim_end_matches("_b64"), "s_and" | "s_andn2") {
                st.forget(ins.pc);
                st.sym[d as usize] = Lanes::Mask(ins.pc);
            }
        }
        Enc::Sop1 => {
            let (d, a) = (ins.sdst(), ins.ssrc0());
            if is_exec(d) || name.contains("saveexec") {
                exec_after(st, name, a, 0, d, ins.pc);
                return;
            }
            if matches!(name, "s_setpc_b64" | "s_rfe_b64" | "s_set_gpr_idx_idx" | "s_sethalt") {
                return;
            }
            let wide = name.ends_with("_b64") || name.ends_with("_u64") || name.ends_with("_i64");
            let w = if wide { 2 } else { 1 };
            match name {
                "s_mov_b32" | "s_mov_b64" => {
                    for k in 0..w {
                        let c = if a < 108 { st.read(a + k) } else { st.read(a) };
                        st.put_s(d + k, 1, c);
                    }
                    if w == 2 && d < 108 && ((a < 108 && st.masks >> a & 1 != 0) || (is_exec(a) && st.full)) {
                        st.masks |= 1u128 << d;
                    }
                    if w == 2 && d < 108 {
                        st.sym[d as usize] = lanes_of(st, a);
                    }
                }
                "s_cmov_b32" | "s_cmov_b64" => {
                    let c = st.read(a);
                    for k in 0..w {
                        let old = st.s.get((d + k) as usize).copied().unwrap_or(ALL);
                        st.put_s(d + k, 1, meet(old, c));
                    }
                }
                _ => {
                    let (ty, w2) = dest_type(name);
                    st.put_s(d, if wide { 2 } else { w2 }, ty.unwrap_or(ALL));
                }
            }
        }
        Enc::Sopk => {
            let d = ins.sdst();
            match name {
                "s_movk_i32" => st.put_s(d, 1, I),
                "s_cmovk_i32" => {
                    let old = st.s.get(d as usize).copied().unwrap_or(ALL);
                    st.put_s(d, 1, meet(old, I));
                }
                "s_addk_i32" | "s_mulk_i32" => st.put_s(d, 1, S),
                "s_getreg_b32" => st.put_s(d, 1, ALL),
                "s_call_b64" => st.put_s(d, 2, ALL),
                _ => {}
            }
        }
        Enc::Smem => {
            if name.starts_with("s_load") || name.starts_with("s_buffer_load") {
                st.put_s(ins.sdst(), load_width(name), ALL);
            } else if name.starts_with("s_memtime") || name.starts_with("s_memrealtime") || name.starts_with("s_getpc") {
                st.put_s(ins.sdst(), 2, ALL);
            }
        }
        Enc::Vintrp => st.put_v(ins.vdst(), 1, if name.ends_with("_f32") { F } else { ALL }, "vintrp"),
        Enc::Vopc => {
            if name.starts_with("v_cmpx") {
                st.full = false;
                st.exec = Lanes::Top;
            }
        }
        Enc::Vop1 | Enc::Vop2 | Enc::Vop3 | Enc::Vop3p => valu(st, ins, name),
        Enc::Ds => {
            let reads = name.contains("read") || name.contains("rtn") || name.contains("swizzle") || name.contains("permute") || name.contains("append") || name.contains("consume");
            if reads {
                st.put_v(ins.vdst(), load_width(name), ALL, "memory");
            }
        }
        Enc::Mubuf | Enc::Mtbuf | Enc::Flat | Enc::Global | Enc::Scratch => {
            if !name.contains("store") || name.contains("atomic") {
                st.put_v(ins.vdst(), load_width(name), ALL, "memory");
            }
        }
        Enc::Mimg => {
            if !name.starts_with("image_store") {
                let n = if name.contains("gather4") { 4 } else { ins.mimg_dmask().count_ones().max(1) as u16 };
                let n = if ins.mimg_d16() { n.div_ceil(2) } else { n };
                // A sample (with or without a compare) takes a view that has the filter feature or the depth comparison: floating
                // point (`translate::mimg_facts`); a load, a gather and the others read the T#'s class, known at run time.
                let c = if name.starts_with("image_sample") || name.starts_with("image_gather4_c") { F } else { ALL };
                st.put_v(ins.vdst(), n + bits(ins.w0, 16, 1) as u16, c, "image");
            }
        }
        Enc::Sopc | Enc::Sopp | Enc::Exp => {}
    }
}

/// An SDWA extension that selects whole dwords everywhere (DST_SEL, SRC0_SEL and SRC1_SEL all 6, data[31:0], RDNA 2 ISA table
/// 88; bits 10:8, 18:16 and 26:24 of the extension dword): it only names source 0 in the extension.
fn sdwa_plain(d: u32) -> bool {
    bits(d, 8, 3) == 6 && bits(d, 16, 3) == 6 && bits(d, 24, 3) == 6
}

/// An extension that moves or selects sub-dword data, which the class of the dword does not describe.
fn sub_dword(ins: &Inst) -> bool {
    matches!(ins.ext, Ext::Sdwa(d) if !sdwa_plain(d))
}

/// Source 0 of a VOP1 or VOP2 as the instruction reads it: with an extension the register its dword names (bits 7:0; for
/// SDWA, bit 23 set makes it an SGPR), else the operand field.
fn src0_of(ins: &Inst) -> u16 {
    match ins.ext {
        Ext::Dpp16(d) | Ext::Dpp8(d, _) => 256 + bits(d, 0, 8) as u16,
        Ext::Sdwa(d) => bits(d, 0, 8) as u16 + if bits(d, 23, 1) != 0 { 0 } else { 256 },
        Ext::None => ins.src(0),
    }
}

/// The sources of a raw bit operation (`_b32`), which gives the bits of those.
fn raw_sources(ins: &Inst, name: &str) -> Vec<u16> {
    match ins.enc {
        Enc::Vop1 => vec![src0_of(ins)],
        Enc::Vop2 => vec![src0_of(ins), ins.src(1)],
        _ => {
            let three = name.contains("_or_b32") || name.contains("_and_b32") && name != "v_and_b32" || name.contains("bfi") || name.contains("alignbit")
                || name.contains("alignbyte") || name.contains("perm") || name.contains("xor3") || name.contains("or3") || name.contains("lerp");
            if three { vec![ins.src(0), ins.src(1), ins.src(2)] } else if name.contains("not") || name.contains("brev") { vec![ins.src(0)] } else { vec![ins.src(0), ins.src(1)] }
        }
    }
}

fn valu(st: &mut St, ins: &Inst, name: &'static str) {
    if name.starts_with("v_cmp") {
        if name.starts_with("v_cmpx") {
            st.full = false;
            st.exec = Lanes::Top;
        }
        if ins.enc == Enc::Vop3 {
            st.put_s(ins.vdst(), 2, ALL);
        }
        return;
    }
    if matches!(name, "v_nop" | "v_clrexcp" | "v_pipeflush") {
        return;
    }
    if ins.is_vop3b() {
        st.put_s(ins.vop3_sdst(), 2, ALL);
    }
    let odd = sub_dword(ins);
    let dpp = matches!(ins.ext, Ext::Dpp16(_) | Ext::Dpp8(..));
    let old = st.v[ins.vdst() as usize & 255];
    match name {
        "v_readfirstlane_b32" | "v_readlane_b32" => {
            let c = if odd { ALL } else { st.read(src0_of(ins)) };
            st.put_s(ins.vdst(), 1, c);
        }
        "v_writelane_b32" => {
            let d = ins.vdst() as usize & 255;
            let c = meet(st.v[d], st.read(ins.src(0)));
            st.v[d] = c;
            st.fresh[d] = None;
        }
        "v_mov_b32" | "v_cndmask_b32" => {
            let (c, why) = if odd {
                (ALL, "sdwa")
            } else if name == "v_mov_b32" {
                (st.read(src0_of(ins)), st.why_of(src0_of(ins)))
            } else {
                (meet(st.read(src0_of(ins)), st.read(ins.src(1))), if st.read(src0_of(ins)) == ALL { st.why_of(src0_of(ins)) } else { st.why_of(ins.src(1)) })
            };
            // A DPP result of a lane its masks or an invalid source disable keeps the old value.
            let c = if dpp { meet(c, old) } else { c };
            st.put_v(ins.vdst(), 1, c, why);
        }
        _ => {
            let (ty, w) = dest_type(name);
            let (c, why) = match ty {
                _ if odd => (ALL, "sdwa"),
                Some(c) => (c, name),
                // A raw bit operation: the bits of its sources.
                None => {
                    let srcs = raw_sources(ins, name);
                    let c = srcs.iter().fold(ALL, |m, &op| meet(m, st.read(op)));
                    let why = srcs.iter().find(|&&op| st.read(op) == ALL).map_or(name, |&op| if (256..512).contains(&op) { st.why_of(op) } else { name });
                    (c, why)
                }
            };
            let c = if dpp { meet(c, old) } else { c };
            st.put_v(ins.vdst(), w, c, why);
        }
    }
}

/// The class of each colour slot (0 to 7) the program exports, the meet over its exported components, `None` for a slot the
/// program does not export.
pub fn slot_classes(code: &[Inst]) -> [Option<u8>; 8] {
    slot_classes_causes(code, &mut |_, _| {})
}

/// `slot_classes`, and for each slot that comes out saying nothing (`ALL`) the opcode that left its first such component so,
/// given to `cause` with the slot (the dry run counts them).
pub fn slot_classes_causes(code: &[Inst], cause: &mut dyn FnMut(usize, &'static str)) -> [Option<u8>; 8] {
    let mut out = [None; 8];
    if code.is_empty() {
        return out;
    }
    let cfg = Cfg::new(code);
    let nb = cfg.starts.len();
    let start = St { v: [ALL; 256], s: [ALL; 128], why: [""; 256], full: true, masks: 0, exec: Lanes::Full, sym: [Lanes::Top; 108], fresh: [None; 256] };
    let mut entry: Vec<Option<St>> = vec![None; nb];
    entry[0] = Some(start);
    let mut work: std::collections::VecDeque<usize> = std::collections::VecDeque::from([0]);
    while let Some(b) = work.pop_front() {
        let Some(mut st) = entry[b].clone() else { continue };
        for ins in &code[cfg.starts[b]..cfg.end(b)] {
            step(&mut st, ins);
        }
        for &s in &cfg.succ[b] {
            if s >= nb {
                continue;
            }
            let changed = match &mut entry[s] {
                Some(e) => e.join(&st),
                slot @ None => {
                    *slot = Some(st.clone());
                    true
                }
            };
            if changed && !work.contains(&s) {
                work.push_back(s);
            }
        }
    }
    let mut why: [&'static str; 8] = [""; 8];
    for b in 0..nb {
        let Some(mut st) = entry[b].clone() else { continue };
        for ins in &code[cfg.starts[b]..cfg.end(b)] {
            if ins.enc == Enc::Exp && ins.exp_target() < 8 {
                let t = ins.exp_target() as usize;
                let mut c = out[t].unwrap_or(ALL);
                for k in 0..4 {
                    if ins.exp_en() >> k & 1 != 0 {
                        let r = ins.exp_src(k) as usize & 255;
                        // The lanes that export are within the lanes the last write ran on: the register has that write's class.
                        let rc = match st.fresh[r] {
                            Some((fc, ran)) if st.cur_exec().within(ran) => fc,
                            _ => st.v[r],
                        };
                        c = meet(c, rc);
                        if rc == ALL && why[t].is_empty() {
                            why[t] = if st.why[r].is_empty() { "unknown" } else { st.why[r] };
                        }
                    }
                }
                out[t] = Some(c);
            }
            step(&mut st, ins);
        }
    }
    for t in 0..8 {
        if out[t] == Some(ALL) {
            cause(t, if why[t].is_empty() { "constant_zero_only" } else { why[t] });
        }
    }
    out
}

/// The `MrtSpec::class` of an untyped colour slot from its set of classes: float 0, signed 1, unsigned 2, signed and unsigned
/// `MRT_INTS`, float and signed `MRT_FLOAT_SINT`, float and unsigned `MRT_FLOAT_UINT`, and every class `MRT_SPLIT`.
pub fn slot_mrt_class(c: u8) -> u8 {
    match c {
        F => 0,
        S => 1,
        U => 2,
        I => super::MRT_INTS,
        x if x == F | S => super::MRT_FLOAT_SINT,
        x if x == F | U => super::MRT_FLOAT_UINT,
        _ => super::MRT_SPLIT,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vop2(op: u16, vdst: u32, src0: u32, vsrc1: u32) -> u32 {
        vdst << 17 | vsrc1 << 9 | src0 | (op as u32) << 25
    }

    fn exp(target: u32, en: u32, srcs: [u32; 4]) -> [u32; 2] {
        [0xF800_0000 | target << 4 | en, srcs[0] | srcs[1] << 8 | srcs[2] << 16 | srcs[3] << 24]
    }

    fn program(words: &[&[u32]]) -> Vec<Inst> {
        let mut code = Vec::new();
        for w in words {
            code.extend_from_slice(w);
        }
        crate::decode_program(&code).unwrap()
    }

    fn name_of(name: &str, enc: Enc) -> u16 {
        (0..512u16).find(|&op| Inst { enc, op, pc: 0, len: 1, w0: 0, w1: 0, lit: None, ext: Ext::None, nsa: [0; 12] }.name() == Some(name)).unwrap()
    }

    const END: u32 = 0xBF81_0000;

    #[test]
    fn meets() {
        assert_eq!(meet(ALL, F), F);
        assert_eq!(meet(F, F), F);
        assert_eq!(meet(F, S), ALL);
        assert_eq!(meet(S, U), I);
        assert_eq!(meet(I, U), U);
        assert_eq!(meet(ALL, S), S);
        assert_eq!(meet(ALL, ALL), ALL);
        assert_eq!(meet(F | S, U), ALL);
    }

    #[test]
    fn dest_types_come_from_the_opcode_name() {
        assert_eq!(dest_type("v_add_f32"), (Some(F), 1));
        assert_eq!(dest_type("v_cvt_u32_f32"), (Some(U), 1));
        assert_eq!(dest_type("v_cvt_f32_u32"), (Some(F), 1));
        assert_eq!(dest_type("v_cvt_flr_i32_f32"), (Some(S), 1));
        assert_eq!(dest_type("v_mul_i32_i24"), (Some(S), 1));
        assert_eq!(dest_type("v_add_nc_u32"), (Some(U), 1));
        assert_eq!(dest_type("v_and_b32"), (None, 1));
        assert_eq!(dest_type("v_cvt_pk_u8_f32"), (Some(U), 1));
        assert_eq!(dest_type("v_cvt_pkrtz_f16_f32"), (Some(ALL), 1));
        assert_eq!(dest_type("v_pack_b32_f16"), (Some(ALL), 1));
        assert_eq!(dest_type("v_cvt_f64_f32"), (Some(ALL), 2));
        assert_eq!(dest_type("v_fma_mix_f32"), (Some(F), 1));
    }

    #[test]
    fn a_float_slot_and_an_unsigned_slot() {
        let mul = name_of("v_mul_f32", Enc::Vop2);
        let cvt = name_of("v_cvt_u32_f32", Enc::Vop1);
        let float = vop2(mul, 1, 256, 2);
        let cvt_u = 0x7E00_0000u32 | 2 << 17 | (cvt as u32) << 9 | 256;
        let a = exp(0, 0b0001, [1, 0, 0, 0]);
        let b = exp(1, 0b0001, [2, 0, 0, 0]);
        let code = program(&[&[float], &[cvt_u], &a, &b, &[END]]);
        let classes = slot_classes(&code);
        assert_eq!(classes[0], Some(F));
        assert_eq!(classes[1], Some(U));
        assert_eq!(classes[2], None);
        assert_eq!(slot_mrt_class(F), 0);
        assert_eq!(slot_mrt_class(U), 2);
        assert_eq!(slot_mrt_class(I), super::super::MRT_INTS);
        assert_eq!(slot_mrt_class(F | U), super::super::MRT_FLOAT_UINT);
        assert_eq!(slot_mrt_class(ALL), super::super::MRT_SPLIT);
    }

    /// The components of a render target share its type: a slot of one float component and components that say nothing (an
    /// unwritten register, the constant 0) is float, and a slot of float and unsigned components says nothing.
    #[test]
    fn a_slot_is_the_meet_of_its_components() {
        let mul = name_of("v_mul_f32", Enc::Vop2);
        let cvt = name_of("v_cvt_u32_f32", Enc::Vop1);
        let float = vop2(mul, 1, 256, 2);
        let cvt_u = 0x7E00_0000u32 | 2 << 17 | (cvt as u32) << 9 | 256;
        let mixed = exp(0, 0b0011, [1, 2, 0, 0]);
        let one_and_unwritten = exp(1, 0b1111, [1, 9, 9, 9]);
        let code = program(&[&[float], &[cvt_u], &mixed, &one_and_unwritten, &[END]]);
        let classes = slot_classes(&code);
        assert_eq!(classes[0], Some(ALL));
        assert_eq!(classes[1], Some(F));
    }

    /// A write under the widened quads of a kill mask, exported under the kill mask itself: the export's lanes all ran the write, so the
    /// register has the write's class (the pixel shaders that discard end this way). A write under a set the pass cannot name keeps
    /// meeting with the old value.
    #[test]
    fn a_register_written_under_the_wider_quads_is_what_the_kill_mask_exports() {
        let mul = name_of("v_mul_f32", Enc::Vop2);
        let cvt = name_of("v_cvt_u32_f32", Enc::Vop1);
        let float = vop2(mul, 1, 256, 2);
        let cvt_u = 0x7E00_0000u32 | 1 << 17 | (cvt as u32) << 9 | 256;
        let mov = name_of("s_mov_b64", Enc::Sop1);
        let wqm = name_of("s_wqm_b64", Enc::Sop1);
        let andn2 = name_of("s_andn2_b64", Enc::Sop2);
        // SOP1: 0xBE80_0000 | sdst << 16 | op << 8 | ssrc; EXEC is 126, VCC 106.
        let sop1 = |op: u16, d: u32, src: u32| 0xBE80_0000u32 | d << 16 | (op as u32) << 8 | src;
        // s_andn2_b64 s26, s26, vcc  ->  SOP2: 0x8000_0000 | op << 23 | sdst << 16 | ssrc1 << 8 | ssrc0
        let kill = 0x8000_0000u32 | (andn2 as u32) << 23 | 26 << 16 | 106 << 8 | 26;
        let a = exp(0, 0b0001, [1, 0, 0, 0]);
        let body = |restore: u32| program(&[
            &[sop1(mov, 26, 126)], &[float], &[kill], &[sop1(wqm, 126, 26)], &[cvt_u], &[restore], &a, &[END],
        ]);
        // Exported under the kill mask (s_mov_b64 exec, s26): within the quads the conversion ran on.
        assert_eq!(slot_classes(&body(sop1(mov, 126, 26)))[0], Some(U));
        // Under a mask made by something else: not proven; under the same widened quads the write ran on: its class.
        assert_eq!(slot_classes(&body(sop1(mov, 126, 27)))[0], Some(ALL));
        assert_eq!(slot_classes(&body(sop1(wqm, 126, 26)))[0], Some(U));
    }

    /// A write while EXEC is only part of the lanes meets with the old value; after `s_or_b64 exec, exec, <the saved mask>` the
    /// next write replaces it.
    #[test]
    fn a_write_under_a_partial_exec_meets_the_old_value() {
        let mul = name_of("v_mul_f32", Enc::Vop2);
        let cvt = name_of("v_cvt_u32_f32", Enc::Vop1);
        let float = vop2(mul, 1, 256, 2);
        let cvt_u = 0x7E00_0000u32 | 1 << 17 | (cvt as u32) << 9 | 256;
        let and_saveexec = name_of("s_and_saveexec_b64", Enc::Sop1);
        let or_b64 = name_of("s_or_b64", Enc::Sop2);
        // s_and_saveexec_b64 s[2:3], vcc  ->  SOP1: 0xBE80_0000 | sdst << 16 | op << 8 | ssrc (vcc = 106)
        let save = 0xBE80_0000u32 | 2 << 16 | (and_saveexec as u32) << 8 | 106;
        // s_or_b64 exec, exec, s[2:3]  ->  SOP2: 0x8000_0000 | op << 23 | sdst << 16 | ssrc1 << 8 | ssrc0
        let restore = 0x8000_0000u32 | (or_b64 as u32) << 23 | 126 << 16 | 2 << 8 | 126;
        let a = exp(0, 0b0001, [1, 0, 0, 0]);
        let under = program(&[&[float], &[save], &[cvt_u], &[restore], &a, &[END]]);
        // v1 float, then converted to unsigned while only part of the lanes run: float met unsigned says nothing.
        assert_eq!(slot_classes(&under)[0], Some(ALL));
        let after = program(&[&[float], &[save], &[restore], &[cvt_u], &a, &[END]]);
        // The same conversion with EXEC the full mask again replaces the value.
        assert_eq!(slot_classes(&after)[0], Some(U));
    }
}
