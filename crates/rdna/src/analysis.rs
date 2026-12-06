//! Scalar provenance analysis (ported from the earlier native port's GCN
//! analysis to gfx10).
//!
//! Tracks where each SGPR dword comes from (user data, a scalar memory load
//! through a pointer derived from user data, or a constant) so that resource
//! descriptors and scalar-loaded data can be resolved on the CPU at draw time.
//! Flow-sensitive: states are propagated along the basic-block graph and
//! merged at joins (values that differ between paths become unknown), so a
//! register clobbered on one branch does not affect the others.

use crate::{Enc, Inst};
use std::collections::{BTreeSet, HashSet, VecDeque};
use crate::HashMap;

/// Source of a 64-bit pointer used by scalar loads.
#[derive(Clone, Debug, Eq, Hash)]
pub enum Ptr {
    /// User-data SGPR pair (lo index).
    User(u16),
    /// Pointer loaded from memory: dword pair at `offset` from another pointer.
    Mem(Box<Ptr>, u32),
    /// Program-relative address (s_getpc_b64): byte offset from the
    /// program's first instruction, resolved with the address of the copy
    /// that runs (the title loads the same program at several addresses).
    Pc(u64),
}

/// Structural equality with a chain's offset compared before the chain it
/// is loaded from: unequal chains (most comparisons when a preparation
/// looks up the pointers it loaded) differ without following the boxes.
impl PartialEq for Ptr {
    #[inline]
    fn eq(&self, other: &Ptr) -> bool {
        match (self, other) {
            (Ptr::User(a), Ptr::User(b)) => a == b,
            (Ptr::Mem(pa, oa), Ptr::Mem(pb, ob)) => oa == ob && pa == pb,
            (Ptr::Pc(a), Ptr::Pc(b)) => a == b,
            _ => false,
        }
    }
}

/// Provenance of one SGPR dword.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Prov {
    Unknown,
    User(u16),
    Const(u32),
    /// dword at byte `offset` from pointer `ptr` (plus a constant pointer bias).
    Mem(Ptr, u32),
    /// Low/high half of `ptr + bias` (pointer arithmetic).
    PtrLo(Ptr, u32),
    PtrHi(Ptr, u32),
    /// Dword `.1` of what the s_buffer_load (or T#-sized s_load) at pc `.0`
    /// read: an entry of a table read at a run-time offset (e.g. a T# picked
    /// per light probe, or per material layer in a waterfall loop).
    Table(u32, u8),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ResKind {
    /// V# used by buffer instructions (MUBUF/MTBUF/s_buffer_load).
    Buffer,
    /// T# used by image instructions.
    Image,
    /// S# used by sampling instructions.
    Sampler,
    /// 64-bit base address (SGPR pair `saddr`) of GLOBAL instructions.
    Global,
    /// T#s read from a buffer at a run-time offset (a descriptor table):
    /// `dwords` is the table's V#, `Resource::table` the pc of the
    /// s_buffer_load_dwordx8 that reads the T#.
    ImageTable,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Resource {
    pub kind: ResKind,
    /// Provenance of each descriptor dword (4 for V#/S#, 8 for T#, 2 for a
    /// global base address).
    pub dwords: Vec<Prov>,
    /// Buffer is written by the shader / image is a storage image.
    pub written: bool,
    /// Buffer is read by the shader (loads, atomics, scalar buffer loads).
    pub read: bool,
    /// Buffer is read with format conversion (buffer_load_format/tbuffer).
    pub formatted: bool,
    /// Buffer is accessed with atomics.
    pub atomic: bool,
    /// Image tables: pc of the load that reads the T# from the table.
    pub table: Option<u32>,
    /// Global bases: the bytes from the base its loads read when all of them
    /// are scalar loads at constant offsets (data loads read by the shader,
    /// see `analyze_opts`), None when one is not or when a vector `global_*`
    /// instruction uses the base. This is the old core's extent: it is
    /// unchanged by `proven_extent`.
    pub extent: Option<u32>,
    /// Global bases: the byte span from the base that contains every access.
    /// None when any access lacks a proof. Read only by the native path.
    pub proven_extent: Option<u32>,
}

/// A scalar memory load whose dwords are resolved on the CPU at draw time.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ScalarLoad {
    pub ptr: Ptr,
    pub offset: u32,
    pub dwords: u32,
}

#[derive(Default, Clone, Debug)]
pub struct Plan {
    pub resources: Vec<Resource>,
    /// Instruction pc -> resource indices (descriptor, sampler) it uses.
    pub inst_res: HashMap<u32, (usize, Option<usize>)>,
    pub loads: Vec<ScalarLoad>,
    /// Instruction pc -> index into `loads` for s_load_dword* instructions.
    pub inst_load: HashMap<u32, usize>,
    /// Problems found (unresolvable descriptors etc.).
    pub errors: Vec<String>,
    /// s_buffer_load pc -> provenance of the V# it reads through.
    pub table_loads: HashMap<u32, Vec<Prov>>,
    /// Per resource: its descriptor dwords are consecutive words behind one
    /// pointer (read as one block).
    pub blocks: Vec<bool>,
    /// Per entry of `loads`: data only (no dword it reads is a descriptor
    /// dword or a pointer; see `data_only_loads`). Such words may reach the
    /// shader by another route than the CPU reading them (the runtime copies
    /// them on the GPU when GPU work is still writing them).
    pub load_data: Vec<bool>,
    /// Per entry of `loads`, then per entry of `resources` (the pointer of
    /// its first dword when that is loaded from memory): the number of its
    /// pointer chain among the plan's structurally distinct `Ptr::Mem`
    /// chains (u32::MAX: none), so that a preparation resolves each distinct
    /// chain once; `chain_count` of them. Empty for a plan not numbered.
    pub chain_ids: Vec<u32>,
    pub chain_count: u32,
}

impl Plan {
    /// Numbers the pointer chains of the loads and resources (`chain_ids`).
    fn number_chains(&mut self) {
        let mut ids: HashMap<Ptr, u32> = HashMap::default();
        let mut id_of = |p: &Ptr| -> u32 {
            match p {
                Ptr::Mem(..) => {
                    let n = ids.len() as u32;
                    *ids.entry(p.clone()).or_insert(n)
                }
                _ => u32::MAX,
            }
        };
        let mut v = Vec::with_capacity(self.loads.len() + self.resources.len());
        for l in &self.loads {
            v.push(id_of(&l.ptr));
        }
        for r in &self.resources {
            v.push(match r.dwords.first() {
                Some(Prov::Mem(p, _)) => id_of(p),
                _ => u32::MAX,
            });
        }
        self.chain_count = ids.len() as u32;
        self.chain_ids = v;
    }

    fn resource(&mut self, r: Resource) -> usize {
        if let Some(i) = self.resources.iter().position(|x| x.kind == r.kind && x.dwords == r.dwords && x.table == r.table) {
            let x = &mut self.resources[i];
            x.written |= r.written;
            x.read |= r.read;
            x.formatted |= r.formatted;
            x.atomic |= r.atomic;
            x.extent = match (x.extent, r.extent) {
                (Some(a), Some(b)) => Some(a.max(b)),
                _ => None,
            };
            x.proven_extent = match (x.proven_extent, r.proven_extent) {
                (Some(a), Some(b)) => Some(a.max(b)),
                _ => None,
            };
            return i;
        }
        self.resources.push(r);
        self.resources.len() - 1
    }
}

/// An SGPR pair `reg`, `reg + 1` that holds `S0` when the SCC was set and zero otherwise, or the other way round (a
/// `s_cselect_b64` with a zero operand: RDNA2 ISA, SOP2, S_CSELECT_B64 `D.u64 = SCC ? S0.u64 : S1.u64`), and copies of
/// it. The pair is not zero only if the compare `cmp` came out `holds` (a pair that is not zero is not the zero operand).
#[derive(Clone)]
struct Gate {
    reg: u16,
    cmp: Inst,
    holds: bool,
}

#[derive(Clone)]
struct State {
    s: Vec<Prov>,
    /// The values a scalar register can hold, as an unsigned interval `(lowest, highest)`, where it is not a `Const`: the
    /// counter of a loop whose compare against a constant bounds it (see `refine_edge`). None: any value.
    rng: Vec<Option<(u32, u32)>>,
    /// The scalar compare (SOPC) whose result the SCC holds, while nothing since has written the SCC or one of its operand
    /// registers. Only valid inside a block (cleared when a block is entered).
    scc: Option<Inst>,
    /// SGPR pairs known to be zero unless a scalar compare held (see `Gate`). Only valid inside a block.
    gates: Vec<Gate>,
    /// SGPR values spilled into VGPR lanes (v_writelane with constant lanes).
    lanes: Vec<((u16, u32), Prov)>,
    /// EXEC and compare masks and the value ranges of VGPRs per lane set (see `Lanes`).
    lm: Lanes,
}

impl State {
    /// Merges another path's state into this one; returns whether it changed.
    fn merge(&mut self, o: &State, widen: bool, bounds: Option<&[u32]>) -> bool {
        let mut changed = false;
        // The interval of each register on either path (a `Const` is the interval of its one value); `widen` gives it up
        // (a loop whose entry keeps changing). At a loop head (`bounds` given) an end that moves out jumps to the next
        // constant the program compares against (sorted) or the end of the range, so a counter does not creep one step a
        // visit; the entry states stay a fixpoint of the transfer, so any such jump only costs precision.
        for r in 0..self.rng.len() {
            let hull = match (self.range(r as u16), o.range(r as u16)) {
                (Some((a, b)), Some((c, d))) if !widen => {
                    let (mut lo, mut hi) = (a.min(c), b.max(d));
                    if let Some(bounds) = bounds {
                        if hi > b {
                            hi = bounds.iter().copied().find(|t| *t >= hi).unwrap_or(u32::MAX);
                        }
                        if lo < a {
                            lo = 0;
                        }
                    }
                    Some((lo, hi))
                }
                _ => None,
            };
            // A register still the same `Const` on both paths keeps no interval of its own.
            let hull = if self.s[r] == o.s[r] && matches!(self.s[r], Prov::Const(_)) { None } else { hull };
            if self.rng[r] != hull {
                self.rng[r] = hull;
                changed = true;
            }
        }
        for (a, b) in self.s.iter_mut().zip(o.s.iter()) {
            if a != b && *a != Prov::Unknown {
                *a = Prov::Unknown;
                changed = true;
            }
        }
        let before = self.lanes.len();
        self.lanes.retain(|(k, v)| o.lanes.iter().any(|(k2, v2)| k2 == k && v2 == v));
        let lm = self.lm.merge(&o.lm);
        changed || self.lanes.len() != before || lm
    }
    /// The interval of values scalar register `r` holds: a `Const`'s value, or what `rng` proves.
    fn range(&self, r: u16) -> Option<(u32, u32)> {
        match self.s.get(r as usize)? {
            Prov::Const(c) => Some((*c, *c)),
            _ => self.rng[r as usize],
        }
    }
    fn get(&self, r: u16) -> Prov {
        match r {
            0..=127 => self.s[r as usize].clone(),
            128 => Prov::Const(0),
            129..=192 => Prov::Const((r - 128) as u32),
            193..=208 => Prov::Const((-((r - 192) as i32)) as u32),
            _ => Prov::Unknown,
        }
    }
    fn set(&mut self, r: u16, p: Prov) {
        if (r as usize) < self.s.len() && r != crate::OP_NULL {
            self.s[r as usize] = p;
            self.rng[r as usize] = None;
            self.forget(r);
        }
    }
    /// Register `r` was written: a compare that read it and a pair that held it no longer say what they said.
    fn forget(&mut self, r: u16) {
        if self.scc.is_some_and(|c| reads_reg(&c, r)) {
            self.scc = None;
        }
        self.gates.retain(|g| g.reg != r && g.reg + 1 != r && !reads_reg(&g.cmp, r));
    }
    /// Scalar register `r` holds an unknown value inside `lo..=hi` (unsigned).
    fn set_range(&mut self, r: u16, lo: u32, hi: u32) {
        self.set(r, Prov::Unknown);
        if (r as usize) < self.s.len() && r != crate::OP_NULL {
            self.rng[r as usize] = Some((lo, hi));
        }
    }
    /// Interprets SGPR pair `r` as a pointer.
    fn ptr(&self, r: u16) -> Option<(Ptr, u32)> {
        match (self.get(r), self.get(r + 1)) {
            (Prov::User(a), Prov::User(b)) if b == a + 1 => Some((Ptr::User(a), 0)),
            (Prov::Mem(p, o), Prov::Mem(q, o2)) if p == q && o2 == o + 4 => Some((Ptr::Mem(Box::new(p), o), 0)),
            (Prov::PtrLo(p, b), Prov::PtrHi(q, b2)) if p == q && b == b2 => Some((p, b)),
            _ => None,
        }
    }
}

// ---------------------------------------------------------------------------
// Per-lane value ranges under the EXEC mask.
//
// A global load adds a per-lane 32-bit VGPR offset to its SGPR base (RDNA2
// ISA, "Flat, Global and Scratch Microcode Formats": "Use the SGPR to provide
// a base address; the VGPR provides a 32-bit offset per lane"), so how many
// bytes of the base the load can reach follows from the largest value that
// VGPR can hold in a lane that executes the load. A lane that does not
// execute it does not matter ("A thread only writes a result if the
// associated bit in the EXEC mask is set to 1"), so ranges are kept per set of
// lanes, and a set of lanes is a boolean function of a few per-lane facts.
//
// Masks (EXEC, an SGPR pair that holds one) are truth tables over at most six
// atoms: atom 0 is the EXEC bit the wave started with, every v_cmp/v_cmpx that
// runs gets an atom of its own (its per-lane test result). A mask is a u64
// whose bit `k` is the mask's value for the atom assignment `k` (bit `i` of
// `k` is atom `i`). The care set (`Lanes::care`) holds the assignments that
// can still occur (an s_cbranch_execz that is taken says EXEC is zero in
// every lane, so assignments with EXEC set cannot occur on that edge).
// A piece says: in the lanes of `mask` (that are in the care set) VGPR `reg`
// holds a value in `lo..=hi`. A lane that no piece covers is unknown.
// Everything not followed is unknown: no widening and no guess.
// ---------------------------------------------------------------------------

type Tt = u64;
const ATOMS: usize = 6;
/// Truth table of atom `i`: bit `k` is bit `i` of `k`.
const ATOM_TT: [Tt; ATOMS] = [0xAAAA_AAAA_AAAA_AAAA, 0xCCCC_CCCC_CCCC_CCCC, 0xF0F0_F0F0_F0F0_F0F0, 0xFF00_FF00_FF00_FF00, 0xFFFF_0000_FFFF_0000, 0xFFFF_FFFF_0000_0000];
/// Index of the pair EXEC (s126, s127) in `Lanes::pair`.
const EXEC_PAIR: usize = 63;
const MAX_PIECES: usize = 48;

/// Whether truth table `t` depends on atom `i`.
fn depends(t: Tt, i: usize) -> bool {
    ((t >> (1 << i)) ^ t) & !ATOM_TT[i] != 0
}

/// `t` with atom `i` quantified out existentially: an assignment is in the
/// result when it is in `t` for either value of atom `i`. A freed atom can
/// take any value in any lane, so the care set may only grow; keeping only
/// the assignments in `t` for both values would drop lanes that can occur
/// and let a piece look like it covers every lane that runs a load.
fn exists_atom(t: Tt, i: usize) -> Tt {
    let s = 1 << i;
    let either = (t | (t >> s)) & !ATOM_TT[i];
    either | (either << s)
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Piece {
    reg: u16,
    mask: Tt,
    lo: u32,
    hi: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Lanes {
    /// Mask held by SGPR pair `r / 2` (r even), None when not known.
    pair: [Option<Tt>; 64],
    /// Pc of the compare that made atom `i` (atom 0: the wave's entry EXEC).
    atom_pc: [Option<u32>; ATOMS],
    /// Atom assignments that can occur.
    care: Tt,
    pieces: Vec<Piece>,
}

/// Value of an inline constant or literal source operand.
fn const_value(ins: &Inst, op: u16) -> Option<u32> {
    match op {
        128 => Some(0),
        129..=192 => Some((op - 128) as u32),
        193..=208 => Some((-((op - 192) as i32)) as u32),
        crate::OP_LITERAL => ins.lit,
        _ => None,
    }
}

/// Dwords a VALU instruction can write at `vdst` (over-approximated: 64-bit
/// results two, v_mqsad_u32_u8 four).
fn valu_dwords(name: &str) -> u16 {
    if name.contains("mqsad_u32") {
        4
    } else if name.contains("64") || name.contains("qsad_pk") {
        2
    } else {
        1
    }
}

/// Dwords a flat/global/scratch instruction can write at `vdst`.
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

impl Lanes {
    fn new() -> Lanes {
        let mut pair = [None; 64];
        pair[EXEC_PAIR] = Some(ATOM_TT[0]);
        let mut atom_pc = [None; ATOMS];
        atom_pc[0] = Some(u32::MAX);
        Lanes { pair, atom_pc, care: !0, pieces: Vec::new() }
    }

    /// The mask SGPR operand `op` holds (a pair, or the constants 0 and -1).
    fn op_mask(&self, op: u16) -> Option<Tt> {
        match op {
            128 => Some(0),
            193 => Some(!0),
            0..=127 if op % 2 == 0 => self.pair[(op / 2) as usize],
            _ => None,
        }
    }

    /// SGPRs `lo..lo+n` are written with something not followed.
    fn kill(&mut self, lo: u16, n: u16) {
        for r in lo..lo.saturating_add(n) {
            if r < 128 {
                self.pair[(r / 2) as usize] = None;
            }
        }
    }

    fn set_pair(&mut self, d: u16, m: Option<Tt>) {
        if d < 128 && d % 2 == 0 {
            self.pair[(d / 2) as usize] = m;
        } else {
            self.kill(d, 2);
        }
    }

    fn kill_all(&mut self) {
        self.pair = [None; 64];
        self.pieces.clear();
    }

    /// VGPRs `lo..lo+n` are written with something not followed.
    fn drop_regs(&mut self, lo: u16, n: u16) {
        self.pieces.retain(|p| p.reg < lo || p.reg >= lo.saturating_add(n));
    }

    /// Frees atom `i`: every mask and piece that names it is dropped, and the
    /// care set forgets what it said about it.
    fn free_atom(&mut self, i: usize) {
        for m in self.pair.iter_mut() {
            if m.is_some_and(|t| depends(t, i)) {
                *m = None;
            }
        }
        self.pieces.retain(|p| !depends(p.mask, i));
        self.care = exists_atom(self.care, i);
        self.atom_pc[i] = None;
    }

    /// An atom for the compare at `pc` (None: no atom to give).
    fn alloc_atom(&mut self, pc: u32) -> Option<usize> {
        // The same compare running again is a new test: the old one is gone.
        if let Some(i) = (1..ATOMS).find(|&i| self.atom_pc[i] == Some(pc)) {
            self.free_atom(i);
        }
        let by_mask = |s: &Lanes, i: usize| s.pair.iter().flatten().any(|&t| depends(t, i));
        let by_piece = |s: &Lanes, i: usize| s.pieces.iter().any(|p| depends(p.mask, i));
        let pick = (1..ATOMS)
            .find(|&i| self.atom_pc[i].is_none())
            .or_else(|| (1..ATOMS).find(|&i| !by_mask(self, i) && !by_piece(self, i)))
            .or_else(|| (1..ATOMS).find(|&i| !by_mask(self, i)))?;
        if self.atom_pc[pick].is_some() {
            self.free_atom(pick);
        }
        self.atom_pc[pick] = Some(pc);
        Some(pick)
    }

    /// The values VGPR `reg` holds in the lanes of `x` that can occur: None
    /// when some of them are not covered by a piece.
    fn range_over(&self, reg: u16, x: Tt) -> Option<(u32, u32)> {
        let need = x & self.care;
        if need == 0 {
            return None;
        }
        let (mut covered, mut lo, mut hi) = (0, u32::MAX, 0);
        for p in self.pieces.iter().filter(|p| p.reg == reg && p.mask & need != 0) {
            covered |= p.mask;
            lo = lo.min(p.lo);
            hi = hi.max(p.hi);
        }
        if need & !covered != 0 {
            None
        } else {
            Some((lo, hi))
        }
    }

    fn operand_range(&self, ins: &Inst, op: u16, x: Tt) -> Option<(u32, u32)> {
        if op >= crate::OP_VGPR0 {
            self.range_over(op - crate::OP_VGPR0, x)
        } else {
            const_value(ins, op).map(|c| (c, c))
        }
    }

    /// VGPR `reg` is written in the lanes of `x` with a value in `r`; lanes
    /// outside `x` keep theirs.
    fn write_range(&mut self, reg: u16, x: Option<Tt>, r: Option<(u32, u32)>) {
        let Some(x) = x else {
            self.drop_regs(reg, 1);
            return;
        };
        for p in self.pieces.iter_mut().filter(|p| p.reg == reg) {
            p.mask &= !x;
        }
        self.pieces.retain(|p| p.mask != 0);
        if let (Some((lo, hi)), true) = (r, x != 0) {
            self.pieces.push(Piece { reg, mask: x, lo, hi });
            if self.pieces.len() > MAX_PIECES {
                self.pieces.remove(0);
            }
        }
    }

    /// The range an integer VALU instruction of the few followed gives its
    /// result in the lanes of `x` (VOP2 or VOP3 without modifiers, no SDWA or
    /// DPP).
    fn alu_range(&self, ins: &Inst, name: &str, x: Tt) -> Option<(u32, u32)> {
        if ins.ext != crate::Ext::None {
            return None;
        }
        if ins.enc == Enc::Vop3 && (ins.vop3_abs() != 0 || ins.vop3_neg() != 0 || ins.vop3_clamp() || ins.vop3_omod() != 0 || ins.vop3_opsel() != 0) {
            return None;
        }
        match (ins.enc, name) {
            // D.u = (S0.u >> S1.u[4:0]) & ((1 << S2.u[4:0]) - 1): below 2^width.
            (Enc::Vop3, "v_bfe_u32") => {
                let w = const_value(ins, ins.src(2))? & 31;
                Some((0, (1u32 << w) - 1))
            }
            // D.u32 = S1.u32 << S0[4:0].
            (Enc::Vop2 | Enc::Vop3, "v_lshlrev_b32") => {
                let s = const_value(ins, ins.src(0))? & 31;
                let (lo, hi) = self.operand_range(ins, ins.src(1), x)?;
                if (hi as u64) << s > u32::MAX as u64 {
                    return None;
                }
                Some((lo << s, hi << s))
            }
            // D = S0 & S1 is at most either operand.
            (Enc::Vop2 | Enc::Vop3, "v_and_b32") => {
                let c = const_value(ins, ins.src(0)).or_else(|| const_value(ins, ins.src(1)))?;
                Some((0, c))
            }
            _ => None,
        }
    }

    /// v_cmp / v_cmpx: "VCC[n] = EXEC[n] & (test passed for thread[n])"; v_cmpx
    /// writes the result to EXEC.
    fn compare(&mut self, ins: &Inst, name: &str) {
        let cmpx = name.starts_with("v_cmpx_");
        let sdst = if ins.enc == Enc::Vop3 { Some(ins.vdst()) } else { ins.sdwa_sdst() };
        let dpp = matches!(ins.ext, crate::Ext::Dpp16(_) | crate::Ext::Dpp8(..));
        let atom = if dpp { None } else { self.alloc_atom(ins.pc) };
        let ex = self.pair[EXEC_PAIR];
        let m = match (atom, ex) {
            (Some(i), Some(e)) => Some(e & ATOM_TT[i]),
            _ => None,
        };
        if cmpx {
            if let Some(d) = sdst {
                self.kill(d, 2);
            }
            self.pair[EXEC_PAIR] = m;
        } else {
            self.set_pair(sdst.unwrap_or(crate::OP_VCC_LO), m);
        }
    }

    /// Effect of one instruction on the masks and ranges.
    fn step(&mut self, ins: &Inst) {
        use crate::OP_VCC_LO;
        let Some(name) = ins.base_name() else {
            self.kill_all();
            return;
        };
        match ins.enc {
            Enc::Sop1 => {
                let (d, s) = (ins.sdst(), ins.ssrc0());
                match name {
                    "s_mov_b64" => {
                        let v = self.op_mask(s);
                        self.set_pair(d, v);
                    }
                    // D.u64 = EXEC; EXEC = S0.u64 & EXEC (andn1: ~S0.u64 & EXEC).
                    "s_and_saveexec_b64" | "s_andn1_saveexec_b64" => {
                        let ex = self.pair[EXEC_PAIR];
                        let new = match (ex, self.op_mask(s)) {
                            (Some(e), Some(v)) => Some(if name == "s_and_saveexec_b64" { v & e } else { !v & e }),
                            _ => None,
                        };
                        self.set_pair(d, ex);
                        self.pair[EXEC_PAIR] = new;
                    }
                    _ => {
                        self.kill(d, if writes_pair(name) { 2 } else { 1 });
                        if name.contains("exec") {
                            self.kill(crate::OP_EXEC_LO, 2);
                        }
                        // The register written is picked by M0.
                        if name.starts_with("s_movreld") {
                            self.pair = [None; 64];
                        }
                    }
                }
            }
            Enc::Sop2 => {
                let d = ins.sdst();
                match name {
                    // D = S0 & S1; D = ~(S0 | S1).
                    "s_and_b64" | "s_nor_b64" => {
                        let v = match (self.op_mask(ins.ssrc0()), self.op_mask(ins.ssrc1())) {
                            (Some(a), Some(b)) => Some(if name == "s_and_b64" { a & b } else { !(a | b) }),
                            _ => None,
                        };
                        self.set_pair(d, v);
                    }
                    _ => self.kill(d, if writes_pair(name) { 2 } else { 1 }),
                }
            }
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
            Enc::Vopc => self.compare(ins, name),
            Enc::Vop3 if crate::vop3_kind(ins.op) == crate::Vop3Kind::FromVopc => self.compare(ins, name),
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
                    self.pieces.clear();
                    return;
                }
                let d = ins.vdst();
                let followed = matches!(name, "v_bfe_u32" | "v_lshlrev_b32" | "v_and_b32") && matches!(ins.enc, Enc::Vop2 | Enc::Vop3);
                if followed {
                    // A VALU instruction writes the lanes of EXEC only.
                    let ex = self.pair[EXEC_PAIR];
                    let r = ex.and_then(|x| self.alu_range(ins, name, x));
                    self.write_range(d, ex, r);
                } else {
                    self.drop_regs(d, valu_dwords(name));
                }
            }
            Enc::Ds => self.drop_regs(ins.vdst(), 4),
            Enc::Mubuf | Enc::Mtbuf => {
                if !name.contains("_store") {
                    // The components named, and the status dword of tfe (MUBUF
                    // and MTBUF word 1 bit 23, "TFE [55]").
                    let comps = if name.ends_with("xyzw") || name.ends_with("x4") {
                        4
                    } else if name.ends_with("xyz") || name.ends_with("x3") {
                        3
                    } else if name.ends_with("xy") || name.ends_with("x2") {
                        2
                    } else {
                        1
                    };
                    self.drop_regs(ins.vdst(), comps + crate::bits(ins.w1, 23, 1) as u16);
                }
            }
            Enc::Mimg => {
                if !name.starts_with("image_store") {
                    let comps = if name.starts_with("image_gather4") { 4 } else { (ins.mimg_dmask().count_ones() as u16).max(1) };
                    // Plus the status dwords of tfe and lwe (MIMG word 0 bits 16
                    // and 17, "TFE [16]", "LWE [17]").
                    self.drop_regs(ins.vdst(), comps + crate::bits(ins.w0, 16, 2).count_ones() as u16);
                }
            }
            Enc::Flat | Enc::Global | Enc::Scratch => {
                if !name.contains("_store") {
                    self.drop_regs(ins.vdst(), flat_dwords(name));
                }
            }
        }
    }

    /// An s_cbranch_execz that is taken (an s_cbranch_execnz that is not)
    /// leaves EXEC zero in every lane: assignments with EXEC set cannot occur.
    fn exec_is_zero(&mut self) {
        if let Some(e) = self.pair[EXEC_PAIR] {
            self.care &= !e;
        }
    }

    /// Joins another path's state into this one; returns whether it changed.
    fn merge(&mut self, o: &Lanes) -> bool {
        let mut changed = false;
        let mut adjusted: Option<Lanes> = None;
        // Atoms made by different compares on the two paths mean different
        // things: what names them is dropped on both.
        for i in 1..ATOMS {
            if self.atom_pc[i] != o.atom_pc[i] {
                if self.atom_pc[i].is_some() {
                    self.free_atom(i);
                    changed = true;
                }
                if o.atom_pc[i].is_some() {
                    adjusted.get_or_insert_with(|| o.clone()).free_atom(i);
                }
            }
        }
        let o = adjusted.as_ref().unwrap_or(o);
        for (a, b) in self.pair.iter_mut().zip(o.pair.iter()) {
            if a.is_some() && a != b {
                *a = None;
                changed = true;
            }
        }
        // A piece stays when both paths have it for the same lanes (the
        // ranges join), or when the other path has no lane of it that can occur.
        let mut out: Vec<Piece> = Vec::with_capacity(self.pieces.len());
        for p in &self.pieces {
            match o.pieces.iter().find(|q| q.reg == p.reg && q.mask == p.mask) {
                Some(q) => out.push(Piece { reg: p.reg, mask: p.mask, lo: p.lo.min(q.lo), hi: p.hi.max(q.hi) }),
                None if p.mask & o.care == 0 => out.push(p.clone()),
                None => {}
            }
        }
        for q in &o.pieces {
            if q.mask & self.care == 0 && !self.pieces.iter().any(|p| p.reg == q.reg && p.mask == q.mask) {
                out.push(q.clone());
            }
        }
        out.truncate(MAX_PIECES);
        if out != self.pieces {
            self.pieces = out;
            changed = true;
        }
        let care = self.care | o.care;
        if care != self.care {
            self.care = care;
            changed = true;
        }
        changed
    }
}

/// RDNA 2 ISA, Table 51 and the Global instructions in sections 12.18 and 13.8.
/// "The VGPR provides a 32-bit offset per lane." OFFSET is signed. An atomic
/// accesses one memory operand, including compare-and-swap with two input values.
fn global_access_extent(lm: &Lanes, ins: &Inst) -> Option<u32> {
    let bytes = match ins.op {
        0x08..=0x09 | 0x18..=0x19 | 0x20..=0x23 => 1,
        0x0a..=0x0b | 0x1a..=0x1b | 0x24..=0x25 => 2,
        0x0c | 0x1c | 0x30..=0x40 => 4,
        0x0d | 0x1d | 0x50..=0x53 | 0x55..=0x60 => 8,
        0x0f | 0x1f => 12,
        0x0e | 0x1e => 16,
        // ADDTID uses a hardware thread id. No VGPR range can bound it.
        _ => return None,
    };
    // The LDS bit moves the data to LDS instead; SADDR 0x7f (exec_hi) and
    // NULL turn the SGPR base off.
    if crate::bits(ins.w0, 13, 1) != 0 || ins.flat_saddr() == crate::OP_EXEC_HI || ins.flat_saddr() == crate::OP_NULL {
        return None;
    }
    access_extent(lm.range_over(ins.flat_addr(), lm.pair[EXEC_PAIR]?)?, ins.flat_offset() as i64, bytes)
}

fn access_extent((lo, hi): (u32, u32), offset: i64, bytes: i64) -> Option<u32> {
    if i64::from(lo) + offset < 0 {
        return None;
    }
    u32::try_from(i64::from(hi) + offset + bytes).ok()
}

fn src_operand(st: &State, ins: &Inst, op: u16) -> Prov {
    if op == crate::OP_LITERAL {
        return ins.lit.map(Prov::Const).unwrap_or(Prov::Unknown);
    }
    st.get(op)
}

/// SALU ops whose destination is a 64-bit register pair.
fn writes_pair(name: &str) -> bool {
    name.ends_with("_b64") || name.ends_with("_u64") || name.ends_with("_i64") || name == "s_getpc_b64" || name == "s_swappc_b64"
}

/// Runs the analysis. User-data dword `i` (of `user_sgprs`) is loaded into
/// SGPR `user_base + i` (8 for merged/NGG shaders, 0 otherwise).
/// Whether the instruction writes memory (or an atomic updates it): a buffer, tbuffer or image store or atomic, a
/// flat, global or scratch store or atomic, a scalar store, or any GDS operation. LDS writes (the DS GDS field
/// clear: "0 = LDS, 1 = GDS", RDNA2 ISA) and exports are not memory the program's descriptors name.
fn writes_memory(ins: &Inst) -> bool {
    let Some(name) = ins.base_name() else { return false };
    match ins.enc {
        Enc::Mubuf | Enc::Mtbuf => name.contains("_store") || name.contains("_atomic"),
        Enc::Mimg => name.starts_with("image_store") || name.starts_with("image_atomic"),
        Enc::Flat => name.starts_with("flat_store") || name.starts_with("flat_atomic"),
        Enc::Global => name.starts_with("global_store") || name.starts_with("global_atomic"),
        Enc::Scratch => name.starts_with("scratch_store"),
        Enc::Smem => name.starts_with("s_store") || name.starts_with("s_scratch_store") || name.starts_with("s_buffer_store") || name.starts_with("s_atomic") || name.starts_with("s_buffer_atomic"),
        Enc::Ds => ins.ds_gds() || is_gds_only(name),
        _ => false,
    }
}

/// The DS operations that only exist on GDS (RDNA2 ISA: DS_ORDERED_COUNT is GDS-only, DS_GWS_* are GDS only).
fn is_gds_only(name: &str) -> bool {
    name.starts_with("ds_gws_") || name == "ds_ordered_count"
}

/// Whether the code writes memory at all (see `writes_memory`).
pub fn has_store(code: &[Inst]) -> bool {
    code.iter().any(writes_memory)
}

/// The first write in the code that no descriptor bounds, by name: a flat store or atomic (a flat address may be
/// video, system, LDS or scratch memory, and takes no V#), a scratch store, a global store whose SADDR is NULL (the
/// address is a VGPR plus the instruction offset), any GDS operation, or a scalar store (RDNA2 has none: a guard).
/// A global store with an SGPR base is the plan's `Global` resource and a buffer or image store is its descriptor's.
pub fn unbounded_store(code: &[Inst]) -> Option<&'static str> {
    for ins in code {
        if !writes_memory(ins) {
            continue;
        }
        let why = match ins.enc {
            Enc::Flat => "store_flat",
            Enc::Scratch => "store_scratch",
            Enc::Global if matches!(ins.flat_saddr(), crate::OP_NULL | crate::OP_EXEC_HI) => "store_global_vaddr",
            Enc::Ds => "store_gds",
            Enc::Smem => "store_scalar",
            _ => continue,
        };
        return Some(why);
    }
    None
}

pub fn analyze(code: &[Inst], user_sgprs: u16, user_base: u16) -> Plan {
    analyze_opts(code, user_sgprs, user_base, false)
}

/// `gpu_data_loads`: scalar loads whose results feed no descriptor and no
/// pointer (data only, e.g. a matrix in a constant block) are read by the
/// shader at run time through a binding of their base, as loads at a
/// dynamic offset are, instead of being resolved on the CPU when the
/// command is recorded. GPU work that writes such data shortly before (the
/// title computes per-view constants on the GPU) then costs the command
/// processor no wait for that work to complete.
pub fn analyze_opts(code: &[Inst], user_sgprs: u16, user_base: u16, gpu_data_loads: bool) -> Plan {
    let with_data = |mut p: Plan| {
        p.load_data = data_only_loads(&p);
        table_extents(&mut p);
        p.number_chains();
        p
    };
    let plan = run(code, user_sgprs, user_base, &HashSet::new());
    if !gpu_data_loads || plan.loads.is_empty() {
        return with_data(plan);
    }
    let data = data_only_loads(&plan);
    let force: HashSet<u32> = plan.inst_load.iter().filter(|&(_, &k)| data[k]).map(|(&pc, _)| pc).collect();
    if force.is_empty() {
        return with_data(plan);
    }
    let p2 = run(code, user_sgprs, user_base, &force);
    if p2.errors.len() > plan.errors.len() {
        return with_data(plan);
    }
    with_data(p2)
}

/// Image tables read by T#-sized s_loads at run-time offsets (a pointer,
/// `table_loads` of two dwords): their length in bytes (`Resource::extent`)
/// from the loads at constant offsets that read the same entries in order
/// from the first (the title's shaders also unroll such a loop); left
/// unknown without them.
fn table_extents(plan: &mut Plan) {
    for i in 0..plan.resources.len() {
        let r = &plan.resources[i];
        if !matches!(r.kind, ResKind::ImageTable) {
            continue;
        }
        let Some(v) = r.table.and_then(|pc| plan.table_loads.get(&pc)) else { continue };
        let [Prov::PtrLo(p, at), Prov::PtrHi(..)] = v.as_slice() else { continue };
        let mut k = 0u32;
        while k < 64 && plan.loads.iter().any(|l| l.ptr == *p && l.offset == at.wrapping_add(32 * k) && l.dwords == 8) {
            k += 1;
        }
        if k > 0 {
            plan.resources[i].extent = Some(32 * k);
        }
    }
}

/// Which scalar loads only produce data: no dword they read is a descriptor
/// dword (of a resource or an s_buffer_load table) or a pointer that a load
/// or descriptor goes through.
fn data_only_loads(plan: &Plan) -> Vec<bool> {
    fn walk_ptr(p: &Ptr, refs: &mut Vec<(Ptr, u32)>) {
        if let Ptr::Mem(inner, off) = p {
            refs.push(((**inner).clone(), *off));
            refs.push(((**inner).clone(), off + 4));
            walk_ptr(inner, refs);
        }
    }
    fn walk_prov(p: &Prov, refs: &mut Vec<(Ptr, u32)>) {
        match p {
            Prov::Mem(ptr, off) => {
                refs.push((ptr.clone(), *off));
                walk_ptr(ptr, refs);
            }
            Prov::PtrLo(ptr, _) | Prov::PtrHi(ptr, _) => walk_ptr(ptr, refs),
            _ => {}
        }
    }
    let mut refs = Vec::new();
    for r in &plan.resources {
        for d in &r.dwords {
            walk_prov(d, &mut refs);
        }
    }
    for l in &plan.loads {
        walk_ptr(&l.ptr, &mut refs);
    }
    for v in plan.table_loads.values() {
        for d in v {
            walk_prov(d, &mut refs);
        }
    }
    plan.loads.iter().map(|l| !refs.iter().any(|(p, o)| *p == l.ptr && *o >= l.offset && *o < l.offset + 4 * l.dwords)).collect()
}

/// The analysis proper; s_load instructions at the pcs in `force` are read
/// at run time through a binding of their base (see `analyze_opts`).
fn run(code: &[Inst], user_sgprs: u16, user_base: u16, force: &HashSet<u32>) -> Plan {
    let mut init = State { s: vec![Prov::Unknown; 128], rng: vec![None; 128], scc: None, gates: Vec::new(), lanes: Vec::new(), lm: Lanes::new() };
    for i in 0..user_sgprs.min(32) {
        if let Some(s) = init.s.get_mut((user_base + i) as usize) {
            *s = Prov::User(i);
        }
    }
    let n = code.len();
    if n == 0 {
        return Plan::default();
    }
    // Basic blocks.
    let index: HashMap<u32, usize> = code.iter().enumerate().map(|(i, ins)| (ins.pc, i)).collect();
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
    let succ: Vec<Vec<usize>> = (0..starts.len())
        .map(|b| {
            let e = end(b);
            let last = &code[e - 1];
            let mut v = Vec::new();
            if last.is_endpgm() {
                return v;
            }
            match last.branch_target() {
                Some(t) => {
                    if let Some(j) = index.get(&t) {
                        v.push(block_at[j]);
                    }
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
    // The constants a scalar compare of the program holds a register against (and one more): where a growing interval
    // end stops first (`State::merge`).
    let mut bounds: Vec<u32> = code
        .iter()
        .filter(|i| i.enc == Enc::Sopc)
        .flat_map(|i| [i.ssrc0(), i.ssrc1()].into_iter().filter_map(|op| const_operand(i, op)))
        .flat_map(|c| [c, c.saturating_add(1)])
        .collect();
    bounds.sort_unstable();
    bounds.dedup();
    // The loop heads: blocks a block at or after them in the code branches back to.
    let mut head = vec![false; starts.len()];
    for (b, ss) in succ.iter().enumerate() {
        for &sb in ss {
            if sb <= b {
                head[sb] = true;
            }
        }
    }
    // Fixpoint over block entry states (records are discarded here).
    let mut entry: Vec<Option<State>> = vec![None; starts.len()];
    entry[0] = Some(init);
    let mut work: VecDeque<usize> = VecDeque::from([0]);
    let mut queued = vec![false; starts.len()];
    queued[0] = true;
    let mut scratch = Plan::default();
    // Value ranges can widen without end around a loop: a block entry that
    // changed more than `MAX_VISITS` times keeps none.
    const MAX_VISITS: u32 = 8;
    let mut visits = vec![0u32; starts.len()];
    while let Some(b) = work.pop_front() {
        queued[b] = false;
        let mut st = entry[b].clone().unwrap();
        // The SCC and the pairs gated by a compare belong to the block that made them.
        st.scc = None;
        st.gates.clear();
        for ins in &code[starts[b]..end(b)] {
            step(&mut st, ins, &mut scratch, force);
        }
        scratch = Plan::default();
        // s_cbranch_execz taken, s_cbranch_execnz not taken: EXEC is zero.
        let last = &code[end(b) - 1];
        let target = last.branch_target().and_then(|t| index.get(&t)).map(|j| block_at[j]);
        let fall = if end(b) < n { Some(block_at[&end(b)]) } else { None };
        for &sb in &succ[b] {
            let zero = match last.name() {
                Some("s_cbranch_execz") => target == Some(sb) && fall != Some(sb),
                Some("s_cbranch_execnz") => fall == Some(sb) && target != Some(sb),
                _ => false,
            };
            let mut edge = if zero { Some(st.clone()) } else { None };
            if let Some(e) = &mut edge {
                e.lm.exec_is_zero();
            }
            if target != fall {
                // A branch on the SCC: the edge's state holds what the compare that set the SCC says on that edge.
                if let (Some(taken), Some(cmp)) = (scc_branch_taken(last), st.scc) {
                    let holds = if target == Some(sb) { taken } else { !taken };
                    let mut e = edge.take().unwrap_or_else(|| st.clone());
                    refine_edge(&mut e, &cmp, holds);
                    edge = Some(e);
                }
                // A mask branch proves the gate only on the edge where the mask is nonzero (RDNA 2 ISA, §12.5).
                if let Some((reg, nonzero_on_target)) = mask_branch(last) {
                    if (target == Some(sb)) == nonzero_on_target {
                        if let Some(g) = st.gates.iter().find(|g| g.reg == reg) {
                            let mut e = edge.take().unwrap_or_else(|| st.clone());
                            refine_edge(&mut e, &g.cmp, g.holds);
                            edge = Some(e);
                        }
                    }
                }
            }
            let es = edge.as_ref().unwrap_or(&st);
            let changed = match &mut entry[sb] {
                None => {
                    entry[sb] = Some(es.clone());
                    true
                }
                Some(old) if visits[sb] > MAX_VISITS => {
                    let mut e2 = es.clone();
                    e2.lm.pieces.clear();
                    old.merge(&e2, true, None)
                }
                Some(old) => {
                    let changed = old.merge(es, false, head[sb].then_some(&bounds[..]));
                    if changed {
                        visits[sb] += 1;
                        if visits[sb] > MAX_VISITS {
                            old.lm.pieces.clear();
                            old.rng.fill(None);
                        }
                    }
                    changed
                }
            };
            if changed && !queued[sb] {
                queued[sb] = true;
                work.push_back(sb);
            }
        }
    }
    // A register jump can bypass a comparison. The SMEM time and wave-ID
    // queries also write SGPRs outside the scalar-load transfer below.
    // Neither can contribute a native extent until it has a transfer function.
    let range_proof = code.iter().all(|ins| {
        let name = ins.base_name().unwrap_or("");
        !matches!(name, "s_setpc_b64" | "s_swappc_b64" | "s_rfe_b64" | "s_call_b64" | "s_memtime" | "s_memrealtime" | "s_get_waveid_in_workgroup")
            && ins.branch_target().is_none_or(|target| index.contains_key(&target))
    });
    // Final pass over reachable blocks with their converged entry states.
    let mut plan = Plan::default();
    for b in 0..starts.len() {
        let Some(mut st) = entry[b].clone() else { continue };
        st.scc = None;
        st.gates.clear();
        for ins in &code[starts[b]..end(b)] {
            step(&mut st, ins, &mut plan, force);
        }
    }
    plan.blocks = plan
        .resources
        .iter()
        .map(|r| match r.dwords.first() {
            Some(Prov::Mem(p0, o0)) => r.dwords.iter().enumerate().all(|(k, d)| matches!(d, Prov::Mem(p, o) if p == p0 && *o == o0 + 4 * k as u32)),
            _ => false,
        })
        .collect();
    for (i, r) in plan.resources.iter().enumerate() {
        if r.dwords.iter().any(|p| matches!(p, Prov::Unknown | Prov::Table(..))) {
            plan.errors.push(format!("resource {i} ({:?}) has unresolvable descriptor dwords {:?}", r.kind, r.dwords));
        }
    }
    if !range_proof {
        for r in &mut plan.resources {
            r.proven_extent = None;
        }
    }
    plan
}

/// Whether the branch `ins` is taken when the SCC is 1 (`Some(true)`, s_cbranch_scc1) or 0 (`Some(false)`, s_cbranch_scc0);
/// None for any other instruction (RDNA2 ISA, SOPP: S_CBRANCH_SCC0 branches if SCC == 0, S_CBRANCH_SCC1 if SCC == 1).
fn scc_branch_taken(ins: &Inst) -> Option<bool> {
    match ins.name() {
        Some("s_cbranch_scc1") => Some(true),
        Some("s_cbranch_scc0") => Some(false),
        _ => None,
    }
}

/// The mask read by the branch, and whether it is nonzero on the taken edge.
fn mask_branch(ins: &Inst) -> Option<(u16, bool)> {
    match ins.name() {
        Some("s_cbranch_vccnz") => Some((crate::OP_VCC_LO, true)),
        Some("s_cbranch_vccz") => Some((crate::OP_VCC_LO, false)),
        Some("s_cbranch_execnz") => Some((crate::OP_EXEC_LO, true)),
        Some("s_cbranch_execz") => Some((crate::OP_EXEC_LO, false)),
        _ => None,
    }
}

/// Whether the compare `cmp` reads scalar register `r`.
fn reads_reg(cmp: &Inst, r: u16) -> bool {
    r < 128 && (cmp.ssrc0() == r || cmp.ssrc1() == r)
}

/// Whether a scalar instruction leaves the SCC as it was (RDNA2 ISA, SOP1 and SOP2: the moves and S_CSELECT do not write
/// it; the other scalar ALU instructions set it from their result and so lose the compare that set it).
fn leaves_scc(name: &str) -> bool {
    matches!(name, "s_mov_b32" | "s_mov_b64" | "s_cmov_b32" | "s_cmov_b64" | "s_cselect_b32" | "s_cselect_b64" | "s_movk_i32" | "s_cmovk_i32" | "s_getpc_b64")
}

/// The value of an inline-constant or literal operand of `ins` (RDNA2 ISA, operand encoding: 128 is 0, 129 to 192 are 1 to
/// 64, 193 to 208 are -1 to -16, 255 is the literal dword that follows).
fn const_operand(ins: &Inst, op: u16) -> Option<u32> {
    match op {
        128 => Some(0),
        129..=192 => Some((op - 128) as u32),
        193..=208 => Some((-((op - 192) as i32)) as u32),
        o if o == crate::OP_LITERAL => ins.lit,
        _ => None,
    }
}

/// The interval an operand of `ins` holds: a constant (inline or literal) or a scalar register's proven interval.
fn operand_range(st: &State, ins: &Inst, op: u16) -> Option<(u32, u32)> {
    match src_operand(st, ins, op) {
        Prov::Const(c) => Some((c, c)),
        _ if op < 128 => st.range(op),
        _ => None,
    }
}

/// RDNA 2 ISA, §12.4, SOPC integer comparisons: "SCC = (S0 == S1)" and
/// "SCC = (S0.u < S1.u)" (the I32 ordering instead compares signed values).
/// Intersect each side with the values that can satisfy the relation.
fn refine_edge(st: &mut State, cmp: &Inst, holds: bool) {
    if cmp.enc != Enc::Sopc || cmp.op >= 12 {
        return;
    }
    // Equality compares the bits regardless of signedness.
    let rel = cmp.op % 6;
    let signed = cmp.op < 6 && rel >= 2;
    let (a, b) = (cmp.ssrc0(), cmp.ssrc1());
    let rel = if holds { rel } else { [1, 0, 5, 4, 3, 2][usize::from(rel)] };
    let swapped = [0, 1, 4, 5, 2, 3][usize::from(rel)];
    let ar = operand_range(st, cmp, a).unwrap_or((0, u32::MAX));
    let br = operand_range(st, cmp, b).unwrap_or((0, u32::MAX));
    for (reg, (lo, hi), other, rel) in [(a, ar, br, rel), (b, br, ar, swapped)] {
        if reg >= 128 || reg == crate::OP_NULL || matches!(st.s[reg as usize], Prov::Const(_)) {
            continue;
        }
        let sign = 1 << 31;
        let domain = if signed { (i32::MIN as i64, i32::MAX as i64) } else { (0, u32::MAX as i64) };
        let ordered = |x: u32| if signed { x as i32 as i64 } else { i64::from(x) };
        let (x, y) = if signed && other.0 < sign && other.1 >= sign {
            domain
        } else {
            (ordered(other.0), ordered(other.1))
        };
        let edges = match rel {
            0 => (x, y),
            1 if x == y && ordered(lo) == x && !(signed && lo < sign && hi >= sign) => (x + 1, domain.1),
            1 if x == y && ordered(hi) == x && !(signed && lo < sign && hi >= sign) => (domain.0, x - 1),
            1 => domain,
            2 => (x + 1, domain.1),
            3 => (x, domain.1),
            4 => (domain.0, y - 1),
            5 => (domain.0, y),
            _ => unreachable!(),
        };
        // Intersect each half separately, then retain their unsigned hull.
        let halves = if signed { [(lo, hi.min(sign - 1)), (lo.max(sign), hi)] } else { [(lo, hi), (1, 0)] };
        let mut result: Option<(u32, u32)> = None;
        for (l, h) in halves {
            if l > h {
                continue;
            }
            let l = ordered(l).max(edges.0);
            let h = ordered(h).min(edges.1);
            if l <= h {
                let (l, h) = (l as u32, h as u32);
                result = Some(result.map_or((l, h), |(a, b)| (a.min(l), b.max(h))));
            }
        }
        // An empty edge gives no range proof. The CFG still carries the edge.
        if let Some(r) = result.filter(|r| *r != (0, u32::MAX)) {
            st.rng[reg as usize] = Some(r);
        }
    }
}

/// Transfer function of one instruction (records resources/loads in `plan`).
fn step(st: &mut State, ins: &Inst, plan: &mut Plan, force: &HashSet<u32>) {
    // The SCC: a scalar compare sets it, any other scalar ALU instruction but the moves and selects writes it. A vector
    // instruction can write VCC, EXEC or any SGPR pair, so no pair stays gated across one.
    match ins.enc {
        Enc::Sopc => st.scc = Some(*ins),
        Enc::Sop1 | Enc::Sop2 | Enc::Sopk if !leaves_scc(ins.base_name().unwrap_or("")) => st.scc = None,
        Enc::Sop1 | Enc::Sop2 | Enc::Sopk | Enc::Sopp | Enc::Smem => {}
        _ => st.gates.clear(),
    }
    // What a global load can reach is read before the instruction's own result
    // (it can be written over its address register).
    let extent = if ins.enc == Enc::Global { global_access_extent(&st.lm, ins) } else { None };
    st.lm.step(ins);
    // SGPR spills through VGPR lanes.
    if let Some((write, vgpr, lane)) = ins.const_lane_op() {
        if write {
            let v = src_operand(st, ins, ins.src(0));
            st.lanes.retain(|(k, _)| *k != (vgpr, lane));
            st.lanes.push(((vgpr, lane), v));
        } else {
            let v = st.lanes.iter().find(|(k, _)| *k == (vgpr, lane)).map(|(_, p)| p.clone()).unwrap_or(Prov::Unknown);
            st.set(ins.vdst(), v);
        }
        return;
    }
    let name = ins.base_name().unwrap_or("");
    match ins.enc {
        Enc::Sop1 => {
            let d = ins.sdst();
            let s = ins.ssrc0();
            match name {
                "s_getpc_b64" => {
                    let pc = ins.pc as u64 + 4;
                    st.set(d, Prov::PtrLo(Ptr::Pc(pc), 0));
                    st.set(d + 1, Prov::PtrHi(Ptr::Pc(pc), 0));
                }
                "s_mov_b32" => {
                    let range = operand_range(st, ins, s);
                    st.set(d, src_operand(st, ins, s));
                    if let (Some((lo, hi)), true) = (range, d < 128 && d != crate::OP_NULL) {
                        if !matches!(st.s[d as usize], Prov::Const(_)) {
                            st.rng[d as usize] = Some((lo, hi));
                        }
                    }
                }
                "s_not_b32" => {
                    let v = match src_operand(st, ins, s) {
                        Prov::Const(x) => Prov::Const(!x),
                        _ => Prov::Unknown,
                    };
                    st.set(d, v);
                }
                "s_brev_b32" => {
                    let v = match src_operand(st, ins, s) {
                        Prov::Const(x) => Prov::Const(x.reverse_bits()),
                        _ => Prov::Unknown,
                    };
                    st.set(d, v);
                }
                "s_mov_b64" => {
                    let gate = st.gates.iter().find(|g| g.reg == s).map(|g| (g.cmp, g.holds));
                    st.set(d, src_operand(st, ins, s));
                    let hi = if s < 128 { st.get(s + 1) } else { Prov::Const(0) };
                    st.set(d + 1, hi);
                    // A copy of a gated pair is gated by the same compare (unless the copy overwrote a register the compare read).
                    if let Some((cmp, holds)) = gate.filter(|(c, _)| d + 1 < 128 && !reads_reg(c, d) && !reads_reg(c, d + 1)) {
                        st.gates.push(Gate { reg: d, cmp, holds });
                    }
                }
                _ => {
                    st.set(d, Prov::Unknown);
                    if writes_pair(name) {
                        st.set(d + 1, Prov::Unknown);
                    }
                    // saveexec forms also write EXEC (no provenance kept for it).
                }
            }
        }
        Enc::Sop2 => {
            let d = ins.sdst();
            let a = src_operand(st, ins, ins.ssrc0());
            let b = src_operand(st, ins, ins.ssrc1());
            let result = match (name, &a, &b) {
                // s_add_u32 lo, ptr_lo, const (pointer arithmetic, paired with s_addc_u32)
                ("s_add_u32", _, Prov::Const(c)) => match st.ptr(ins.ssrc0()) {
                    Some((p, bias)) => Prov::PtrLo(p, bias.wrapping_add(*c)),
                    None => match a {
                        Prov::Const(x) => Prov::Const(x.wrapping_add(*c)),
                        _ => Prov::Unknown,
                    },
                },
                // The same with the constant first: s_getpc_b64 s[4:5];
                // s_add_u32 s4, lit, s4; s_addc_u32 s5, 0, s5 addresses a
                // table in the shader's code (descriptors built in the shader).
                ("s_add_u32", Prov::Const(c), _) => match st.ptr(ins.ssrc1()) {
                    Some((p, bias)) => Prov::PtrLo(p, bias.wrapping_add(*c)),
                    None => Prov::Unknown,
                },
                ("s_addc_u32", _, Prov::Const(0)) | ("s_addc_u32", Prov::Const(0), _) => {
                    // s_addc_u32 hi, ptr_hi, 0 following the s_add_u32 above
                    match st.get(d.saturating_sub(1)) {
                        Prov::PtrLo(p, bias) => Prov::PtrHi(p, bias),
                        _ => Prov::Unknown,
                    }
                }
                ("s_add_i32", Prov::Const(x), Prov::Const(y)) => Prov::Const(x.wrapping_add(*y)),
                ("s_sub_u32" | "s_sub_i32", Prov::Const(x), Prov::Const(y)) => Prov::Const(x.wrapping_sub(*y)),
                ("s_and_b32", Prov::Const(x), Prov::Const(y)) => Prov::Const(x & y),
                ("s_or_b32", Prov::Const(x), Prov::Const(y)) => Prov::Const(x | y),
                ("s_xor_b32", Prov::Const(x), Prov::Const(y)) => Prov::Const(x ^ y),
                ("s_andn2_b32", Prov::Const(x), Prov::Const(y)) => Prov::Const(x & !y),
                ("s_orn2_b32", Prov::Const(x), Prov::Const(y)) => Prov::Const(x | !y),
                ("s_mul_i32", Prov::Const(x), Prov::Const(y)) => Prov::Const(x.wrapping_mul(*y)),
                ("s_lshl_b32", Prov::Const(x), Prov::Const(y)) => Prov::Const(x << (y & 31)),
                ("s_lshr_b32", Prov::Const(x), Prov::Const(y)) => Prov::Const(x >> (y & 31)),
                ("s_ashr_i32", Prov::Const(x), Prov::Const(y)) => Prov::Const(((*x as i32) >> (y & 31)) as u32),
                // Bitfield mask: ((1 << size) - 1) << offset.
                ("s_bfm_b32", Prov::Const(x), Prov::Const(y)) => Prov::Const((((1u64 << (x & 31)) - 1) as u32) << (y & 31)),
                ("s_bfe_u32", Prov::Const(x), Prov::Const(y)) => {
                    let (off, w) = (y & 31, (y >> 16) & 0x7F);
                    Prov::Const(if w == 0 { 0 } else { (((*x as u64) >> off) & ((1u64 << w.min(32)) - 1)) as u32 })
                }
                ("s_lshl1_add_u32", Prov::Const(x), Prov::Const(y)) => Prov::Const((x << 1).wrapping_add(*y)),
                ("s_lshl2_add_u32", Prov::Const(x), Prov::Const(y)) => Prov::Const((x << 2).wrapping_add(*y)),
                ("s_lshl3_add_u32", Prov::Const(x), Prov::Const(y)) => Prov::Const((x << 3).wrapping_add(*y)),
                ("s_lshl4_add_u32", Prov::Const(x), Prov::Const(y)) => Prov::Const((x << 4).wrapping_add(*y)),
                ("s_pack_ll_b32_b16", Prov::Const(x), Prov::Const(y)) => Prov::Const((x & 0xFFFF) | (y << 16)),
                // s_and_b32 hi, ptr_hi, 0xffff (address masking keeps the pointer)
                ("s_and_b32", Prov::PtrHi(p, bias), Prov::Const(0xFFFF)) => Prov::PtrHi(p.clone(), *bias),
                _ => Prov::Unknown,
            };
            // What a 32-bit add or add of a shifted value can hold, from the intervals of its operands (no wrap past 2^32:
            // RDNA2 ISA, SOP2: S_ADD_U32 D = S0 + S1, S_LSHL4_ADD_U32 D = (S0 << 4) + S1, the same for shifts 1 to 3).
            let (ra, rb) = (operand_range(st, ins, ins.ssrc0()), operand_range(st, ins, ins.ssrc1()));
            let shift = match name {
                "s_add_u32" | "s_add_i32" => Some(0),
                "s_lshl1_add_u32" => Some(1),
                "s_lshl2_add_u32" => Some(2),
                "s_lshl3_add_u32" => Some(3),
                "s_lshl4_add_u32" => Some(4),
                _ => None,
            };
            let range = match (shift, ra, rb) {
                (Some(k), Some((al, ah)), Some((bl, bh))) if result == Prov::Unknown && (ah as u64) << k <= u32::MAX as u64 => {
                    let (lo, hi) = (((al as u64) << k) + bl as u64, ((ah as u64) << k) + bh as u64);
                    (hi <= u32::MAX as u64).then_some((lo as u32, hi as u32))
                }
                // The other scalar ALU instructions whose result stays in an interval when their operands do (RDNA2 ISA, SOP2:
                // S_SUB_{U32,I32} D = S0 - S1, only where no value wraps below 0; S_LSHL_B32 D = S0 << S1[4:0] and S_LSHR_B32
                // D = S0 >> S1[4:0] by a constant; S_MUL_I32 D = S0 * S1 (low 32 bits) where the product fits; S_MIN_U32 and
                // S_MAX_U32; S_AND_B32 with a constant mask, which is at most the mask and at most the other side).
                (None, Some((al, ah)), Some((bl, bh))) if result == Prov::Unknown => match name {
                    "s_sub_u32" | "s_sub_i32" if al >= bh => Some((al - bh, ah - bl)),
                    "s_lshl_b32" if bl == bh && (ah as u64) << (bl & 31) <= u32::MAX as u64 => Some((al << (bl & 31), ah << (bl & 31))),
                    "s_lshr_b32" if bl == bh => Some((al >> (bl & 31), ah >> (bl & 31))),
                    "s_mul_i32" if (ah as u64) * (bh as u64) <= u32::MAX as u64 => Some((al * bl, ah * bh)),
                    "s_min_u32" => Some((al.min(bl), ah.min(bh))),
                    "s_max_u32" => Some((al.max(bl), ah.max(bh))),
                    "s_and_b32" if bl == bh => Some((0, ah.min(bl))),
                    "s_and_b32" if al == ah => Some((0, bh.min(al))),
                    _ => None,
                },
                _ => None,
            };
            // A select of the SCC that has zero for one of its sides: the pair is not zero only on the other side (RDNA2 ISA,
            // SOP2, S_CSELECT_B64 D.u64 = SCC ? S0.u64 : S1.u64; an inline 0 is operand 128).
            let gate = match (name, st.scc) {
                ("s_cselect_b64", Some(cmp)) if const_operand(ins, ins.ssrc1()) == Some(0) => Some((cmp, true)),
                ("s_cselect_b64", Some(cmp)) if const_operand(ins, ins.ssrc0()) == Some(0) => Some((cmp, false)),
                _ => None,
            };
            st.set(d, result);
            if let (Some((lo, hi)), true) = (range, !writes_pair(name)) {
                st.set_range(d, lo, hi);
            }
            if writes_pair(name) {
                st.set(d + 1, Prov::Unknown);
            }
            if let Some((cmp, holds)) = gate.filter(|(c, _)| d + 1 < 128 && !reads_reg(c, d) && !reads_reg(c, d + 1)) {
                st.gates.push(Gate { reg: d, cmp, holds });
            }
        }
        Enc::Sopk => {
            let d = ins.sdst();
            match name {
                "s_movk_i32" => st.set(d, Prov::Const(ins.simm16() as i16 as i32 as u32)),
                n if n.starts_with("s_cmpk_") => {}
                "s_setreg_b32" | "s_setreg_imm32_b32" => {}
                _ => st.set(d, Prov::Unknown),
            }
        }
        Enc::Smem => {
            let d = ins.sdst();
            let n: u32 = if name.ends_with("dwordx16") {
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
                return; // cache control, memtime, ...
            };
            if name.starts_with("s_store") || name.starts_with("s_buffer_store") {
                return;
            }
            // gfx10: address = base + imm offset + soffset (unless null).
            let soff = ins.smem_soffset();
            let off = if soff == crate::OP_NULL {
                Some(ins.smem_offset() as u32)
            } else {
                match st.get(soff) {
                    Prov::Const(c) => Some((ins.smem_offset() as u32).wrapping_add(c)),
                    _ => None,
                }
            };
            if name.starts_with("s_load") {
                match (st.ptr(ins.smem_sbase()), off) {
                    (Some((p, bias)), Some(o)) if !force.contains(&ins.pc) => {
                        let o = o.wrapping_add(bias);
                        let idx = plan.loads.iter().position(|l| l.ptr == p && l.offset == o && l.dwords == n).unwrap_or_else(|| {
                            plan.loads.push(ScalarLoad { ptr: p.clone(), offset: o, dwords: n });
                            plan.loads.len() - 1
                        });
                        plan.inst_load.insert(ins.pc, idx);
                        for k in 0..n {
                            st.set(d + k as u16, Prov::Mem(p.clone(), o + 4 * k));
                        }
                    }
                    (Some((p, bias)), _) => {
                        // Known base, dynamic offset (e.g. a loop over a constant
                        // table), or data read on the GPU (`analyze_opts`): the
                        // base is bound as a buffer and read at run time.
                        let dwords = vec![Prov::PtrLo(p.clone(), bias), Prov::PtrHi(p.clone(), bias)];
                        let extent = off.map(|o| o.saturating_add(4 * n));
                        // An offset register whose value is inside an interval (a loop counter bounded by a constant compare)
                        // reaches at most the immediate offset plus the interval's highest value plus what the load reads
                        // (SOFFSET is an unsigned byte offset and OFFSET a signed one: RDNA2 ISA, SMEM). The old core's
                        // `extent` stays what it was.
                        let range = if soff == crate::OP_NULL { Some((0, 0)) } else { st.range(soff) };
                        let proven = range.and_then(|r| access_extent(r, i64::from(ins.smem_offset()), i64::from(4 * n)));
                        let r = plan.resource(Resource { kind: ResKind::Global, dwords, written: false, read: true, formatted: false, atomic: false, table: None, extent, proven_extent: proven });
                        plan.inst_res.insert(ins.pc, (r, None));
                        if n == 8 && off.is_none() {
                            // A T#-sized load at a run-time offset (the title's
                            // waterfall loops over a material's textures): an
                            // entry of a table from the base plus the immediate
                            // offset, the offset register selecting it (32
                            // bytes per entry; `table_extents`).
                            let at = bias.wrapping_add(ins.smem_offset() as u32);
                            plan.table_loads.insert(ins.pc, vec![Prov::PtrLo(p.clone(), at), Prov::PtrHi(p, at)]);
                            for k in 0..n {
                                st.set(d + k as u16, Prov::Table(ins.pc, k as u8));
                            }
                        } else {
                            for k in 0..n {
                                st.set(d + k as u16, Prov::Unknown);
                            }
                        }
                    }
                    _ => {
                        plan.errors.push(format!("{:#x}: s_load with unresolvable address", ins.pc));
                        for k in 0..n {
                            st.set(d + k as u16, Prov::Unknown);
                        }
                    }
                }
            } else if name.starts_with("s_buffer_load") {
                // V# in s[sbase:sbase+3]. What it reads is known only at run
                // time: a T# loaded this way is a table entry (ImageTable).
                let dwords: Vec<Prov> = (0..4).map(|k| st.get(ins.smem_sbase() + k)).collect();
                plan.table_loads.insert(ins.pc, dwords.clone());
                let r = plan.resource(Resource { kind: ResKind::Buffer, dwords, written: false, read: true, formatted: false, atomic: false, table: None, extent: None, proven_extent: None });
                plan.inst_res.insert(ins.pc, (r, None));
                for k in 0..n {
                    st.set(d + k as u16, Prov::Table(ins.pc, k as u8));
                }
            } else {
                for k in 0..n {
                    st.set(d + k as u16, Prov::Unknown);
                }
            }
        }
        Enc::Mubuf | Enc::Mtbuf => {
            let base = ins.mem_srsrc();
            let dwords = (0..4).map(|k| st.get(base + k)).collect();
            let store = name.contains("_store") || name.contains("_atomic");
            let atomic = name.contains("_atomic");
            let formatted = name.contains("_format") || ins.enc == Enc::Mtbuf;
            let r = plan.resource(Resource { kind: ResKind::Buffer, dwords, written: store, read: !store || atomic, formatted, atomic, table: None, extent: None, proven_extent: None });
            plan.inst_res.insert(ins.pc, (r, None));
        }
        Enc::Mimg => {
            let base = ins.mem_srsrc();
            let dwords: Vec<Prov> = (0..8).map(|k| st.get(base + k)).collect();
            let store = name.starts_with("image_store") || name.starts_with("image_atomic");
            // A whole T# from one table load: an image table.
            let table = match dwords.first() {
                Some(&Prov::Table(pc, 0)) if dwords.iter().enumerate().all(|(k, p)| *p == Prov::Table(pc, k as u8)) => plan.table_loads.get(&pc).cloned().map(|v| (pc, v)),
                _ => None,
            };
            let img = match table {
                Some((pc, v)) => plan.resource(Resource { kind: ResKind::ImageTable, dwords: v, written: store, read: !store, formatted: false, atomic: false, table: Some(pc), extent: None, proven_extent: None }),
                None => plan.resource(Resource { kind: ResKind::Image, dwords, written: store, read: !store, formatted: false, atomic: false, table: None, extent: None, proven_extent: None }),
            };
            let samp = if name.starts_with("image_sample") || name.starts_with("image_gather4") || name == "image_get_lod" {
                let sb = ins.mimg_ssamp();
                let sd = (0..4).map(|k| st.get(sb + k)).collect();
                Some(plan.resource(Resource { kind: ResKind::Sampler, dwords: sd, written: false, read: false, formatted: false, atomic: false, table: None, extent: None, proven_extent: None }))
            } else {
                None
            };
            plan.inst_res.insert(ins.pc, (img, samp));
        }
        Enc::Vop1 if name == "v_readfirstlane_b32" => st.set(ins.vdst(), Prov::Unknown),
        // A carry out of a VOP2 add or subtract is written to VCC: no interval is kept for it.
        Enc::Vop2 if name.contains("_co_") => {
            st.rng[crate::OP_VCC_LO as usize] = None;
            st.rng[crate::OP_VCC_LO as usize + 1] = None;
        }
        Enc::Vop3 => {
            if crate::vop3_kind(ins.op) == crate::Vop3Kind::FromVopc {
                // Compare result: SGPR pair in the VDST field (gfx10 v_cmpx:
                // EXEC only).
                let d = if name.starts_with("v_cmpx_") { crate::OP_EXEC_LO } else { ins.vdst() };
                st.set(d, Prov::Unknown);
                st.set(d + 1, Prov::Unknown);
            } else if ins.is_vop3b() {
                let d = ins.vop3_sdst();
                st.set(d, Prov::Unknown);
                st.set(d + 1, Prov::Unknown);
            } else if matches!(name, "v_readfirstlane_b32" | "v_readlane_b32") {
                st.set(ins.vdst(), Prov::Unknown);
            }
        }
        Enc::Vopc => {
            // gfx10 v_cmpx writes EXEC only (VCC keeps e.g. a descriptor
            // table pointer across it).
            let d = if name.starts_with("v_cmpx_") { crate::OP_EXEC_LO } else { ins.sdwa_sdst().unwrap_or(crate::OP_VCC_LO) };
            st.set(d, Prov::Unknown);
            st.set(d + 1, Prov::Unknown);
        }
        Enc::Global if ins.flat_saddr() != crate::OP_NULL => {
            let sa = ins.flat_saddr();
            let dwords = vec![st.get(sa), st.get(sa + 1)];
            let store = name.starts_with("global_store") || name.starts_with("global_atomic");
            let atomic = name.starts_with("global_atomic");
            let r = plan.resource(Resource { kind: ResKind::Global, dwords, written: store, read: !store || atomic, formatted: false, atomic, table: None, extent: None, proven_extent: extent });
            plan.inst_res.insert(ins.pc, (r, None));
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A V# built in the shader: s_getpc_b64 plus a constant given as the
    /// first operand of s_add_u32 addresses a table in the code (cs
    /// 0x1008898d00 of PPSA01341 01.007.000).
    #[test]
    fn getpc_descriptor_with_constant_first() {
        let Some(words) = crate::title_words("getpc_table") else { return };
        let code = crate::decode_program(&words).unwrap();
        let plan = analyze(&code, 0, 0);
        assert!(plan.errors.is_empty(), "{:?}", plan.errors);
        let r = &plan.resources[0];
        assert_eq!(r.kind, ResKind::Buffer);
        // s_getpc_b64 is at pc 0xc: the next instruction's offset.
        let pc = Ptr::Pc(0xc + 4);
        assert_eq!(r.dwords, vec![Prov::PtrLo(pc.clone(), 0x474), Prov::PtrHi(pc, 0x474), Prov::Const(16), Prov::Const(0x1000_5004)]);
    }

    /// A V# and a data dword loaded through the same user pointer: with
    /// `gpu_data_loads` only the data load moves to the GPU (a binding of the
    /// base), the descriptor stays resolved on the CPU.
    #[test]
    fn data_loads_move_to_the_gpu() {
        // s_load_dwordx4 s[4:7], s[0:1], 0x0; s_load_dword s8, s[0:1], 0x10;
        // s_waitcnt lgkmcnt(0); buffer_load_dword v1, v0, s[4:7], 0 offen;
        // v_mov_b32 v2, s8; s_endpgm
        let words = [0xf4080100, 0xfa000000, 0xf4000200, 0xfa000010, 0xbf8cc07f, 0xe0301000, 0x80010100, 0x7e040208, 0xbf810000];
        let code = crate::decode_program(&words).unwrap();
        assert_eq!(code[1].name(), Some("s_load_dword"));
        let cpu = analyze_opts(&code, 2, 0, false);
        assert!(cpu.errors.is_empty(), "{:?}", cpu.errors);
        assert_eq!(cpu.loads.len(), 2);
        // The V# load feeds a descriptor, the dword load is data only.
        let v = cpu.loads.iter().position(|l| l.dwords == 4).unwrap();
        let d = cpu.loads.iter().position(|l| l.dwords == 1).unwrap();
        assert!(!cpu.load_data[v] && cpu.load_data[d]);
        let gpu = analyze_opts(&code, 2, 0, true);
        assert!(gpu.errors.is_empty(), "{:?}", gpu.errors);
        assert_eq!(gpu.loads.len(), 1);
        assert_eq!(gpu.loads[0].dwords, 4);
        let (r, _) = gpu.inst_res[&code[1].pc];
        assert_eq!(gpu.resources[r].kind, ResKind::Global);
        assert_eq!(gpu.resources[r].dwords, vec![Prov::PtrLo(Ptr::User(0), 0), Prov::PtrHi(Ptr::User(0), 0)]);
        // It reads the dword at 0x10: the binding needs 0x14 bytes of the base.
        assert_eq!(gpu.resources[r].extent, Some(0x14));
        assert!(!gpu.inst_load.contains_key(&code[1].pc));
    }

    /// The offset of a global load is a per-lane VGPR: v7 is a 4-bit field
    /// (v_bfe_u32) written only in the lanes that stay on after
    /// s_andn1_saveexec_b64, shifted by 5 and used as the offset of three
    /// loads (pixel shader 0x10089bf600 of the title, save title-5357289c).
    /// The loads run in lanes that are a subset of those: at most
    /// 15 * 32 + 16 + 16 = 512 bytes of the base are read.
    #[test]
    fn global_load_extent_from_lane_ranges() {
        let Some(words) = crate::title_words("ps_10089bf600") else { return };
        let code = crate::decode_program(&words).unwrap();
        let plan = analyze(&code, 2, 0);
        let g: Vec<_> = plan.resources.iter().filter(|r| r.kind == ResKind::Global).collect();
        assert_eq!(g.len(), 1);
        assert_eq!(g[0].dwords, vec![Prov::Mem(Ptr::User(0), 8), Prov::Mem(Ptr::User(0), 12)]);
        assert_eq!(g[0].proven_extent, Some(512));
        // The old core's extent is what it was before the lane ranges: a vector load gives none.
        assert_eq!(g[0].extent, None);
    }

    /// A load that runs in the lanes v7 was written in is bounded; one that
    /// runs after EXEC was restored to the lanes the wave started with is not
    /// (v7 holds anything in the lanes that were off when it was written).
    #[test]
    fn global_load_extent_needs_the_lanes_it_runs_in() {
        // s_load_dwordx4 s[48:51], s[0:1], 0x8; v_cmp_ge_f32 vcc, 0, v0;
        // s_and_saveexec_b64 s[2:3], vcc; v_bfe_u32 v7, v1, 12, 4;
        // [s_mov_b64 exec, s[2:3];] v_lshlrev_b32 v1, 5, v7;
        // global_load_dword v1, v1, s48 offset:12; s_endpgm
        let head = [0xf4080c00, 0xfa000008, 0x7c0c0080, 0xbe82246a, 0xd5480007, 0x02111901];
        let tail = [0x34020e85, 0xdc30800c, 0x01300001, 0xbf810000];
        let extent = |restore: bool, store: bool| {
            let mut words = head.to_vec();
            if restore {
                words.push(0xbefe0402);
            }
            words.extend_from_slice(&tail);
            if store {
                let end = words.len();
                words[end - 3] = 0xdc70800c;
                words[end - 2] = 0x00300001;
            }
            let code = crate::decode_program(&words).unwrap();
            let names: Vec<_> = code.iter().map(|i| i.name().unwrap()).collect();
            assert_eq!(&names[..5], ["s_load_dwordx4", "v_cmp_ge_f32", "s_and_saveexec_b64", "v_bfe_u32", if restore { "s_mov_b64" } else { "v_lshlrev_b32" }]);
            let plan = analyze(&code, 2, 0);
            let g: Vec<_> = plan.resources.iter().filter(|r| r.kind == ResKind::Global).collect();
            assert_eq!(g.len(), 1);
            assert_eq!(g[0].extent, None);
            assert_eq!(g[0].written, store);
            g[0].proven_extent
        };
        // 15 * 32 + 12 + 4.
        assert_eq!(extent(false, false), Some(496));
        assert_eq!(extent(false, true), Some(496));
        assert_eq!(extent(true, false), None);
        assert_eq!(extent(true, true), None);
    }
    /// `unbounded_store` names the writes no descriptor bounds and passes the ones a V# or a base pointer bounds
    /// (RDNA2 ISA: flat addresses take no V#, a global address with SADDR NULL is VGPR plus offset, scratch is private
    /// memory, DS GDS bit 1 = GDS). Each program is one store and s_endpgm.
    #[test]
    fn unbounded_store_names_what_no_descriptor_bounds() {
        let end = 0xbf810000;
        let one = |w0: u32, w1: u32, name: &str| {
            let code = crate::decode_program(&[w0, w1, end]).unwrap();
            assert_eq!(code[0].base_name(), Some(name));
            (unbounded_store(&code), has_store(&code))
        };
        assert_eq!(one(0xdc700000, 0x007d0100, "flat_store_dword"), (Some("store_flat"), true));
        assert_eq!(one(0xdc704000, 0x007d0100, "scratch_store_dword"), (Some("store_scratch"), true));
        assert_eq!(one(0xdc708000, 0x007d0100, "global_store_dword"), (Some("store_global_vaddr"), true));
        assert_eq!(one(0xd8360000, 0x00000100, "ds_write_b32"), (Some("store_gds"), true));
        // Bounded: a global store from an SGPR base, a buffer store, an LDS write.
        assert_eq!(one(0xdc708000, 0x00020100, "global_store_dword"), (None, true));
        assert_eq!(one(0xe0701000, 0x00000100, "buffer_store_dword"), (None, true));
        assert_eq!(one(0xd8340000, 0x00000100, "ds_write_b32"), (None, false));
        // No store at all.
        let code = crate::decode_program(&[end]).unwrap();
        assert_eq!((unbounded_store(&code), has_store(&code)), (None, false));
    }

    /// A counted loop over a constant table: `s_mov_b32 s26, 0; loop: s_cmp_lt_i32 s26, <bound>; s_cbranch_scc0 exit;
    /// s_lshl4_add_u32 vcc_lo, s26, 32; s_load_dwordx4 s[16:19], s[0:1], 0x0 + vcc_lo; s_add_i32 s26, s26, 1; s_branch loop`.
    fn counted_loop(bound_word: u32) -> Plan {
        let words = [0xBE9A0380, bound_word, 0xBF840005, 0x98EAA01A, 0xF4080400, 0xD4000000, 0x811A811A, 0xBF82FFF9, 0xBF810000];
        let code = crate::decode_program(&words).unwrap();
        let names: Vec<_> = code.iter().map(|i| i.name().unwrap_or("")).collect();
        assert_eq!(names, ["s_mov_b32", "s_cmp_lt_i32", "s_cbranch_scc0", "s_lshl4_add_u32", "s_load_dwordx4", "s_add_i32", "s_branch", "s_endpgm"]);
        analyze(&code, 2, 0)
    }

    /// The loop bounded by a constant compare reaches `32 + 16 * 48 + 16` bytes of its base; the old core's extent is none.
    #[test]
    fn scalar_loop_counter_bounds_the_offset_of_an_s_load() {
        // s_cmp_lt_i32 s26, 49
        let plan = counted_loop(0xBF04B11A);
        let g: Vec<_> = plan.resources.iter().filter(|r| r.kind == ResKind::Global).collect();
        assert_eq!(g.len(), 1);
        assert_eq!(g[0].proven_extent, Some(816));
        assert_eq!(g[0].extent, None);
    }

    /// Must change nothing: the same loop bounded by a register (no constant to cut the counter by) proves no extent.
    #[test]
    fn scalar_loop_bounded_by_a_register_proves_no_extent() {
        // s_cmp_lt_i32 s26, s27
        let plan = counted_loop(0xBF041B1A);
        let g: Vec<_> = plan.resources.iter().filter(|r| r.kind == ResKind::Global).collect();
        assert_eq!(g.len(), 1);
        assert_eq!((g[0].proven_extent, g[0].extent), (None, None));
    }

    /// The same counted loop the way the title's shaders compile it: the compare feeds `s_cselect_b64 s[24:25], exec, 0`, the
    /// pair is copied into VCC and EXEC, and `s_cbranch_vccz` leaves the loop. `select_word` is the select.
    fn counted_loop_by_select(select_word: u32) -> Plan {
        let words = [0xBE9A0380, 0xBF04B11A, 0xBF800000, select_word, 0xBEEA0418, 0xBEFE0418, 0xBF860005, 0x98EAA01A, 0xF4080400, 0xD4000000, 0x811A811A, 0xBF82FFF5, 0xBF810000];
        let code = crate::decode_program(&words).unwrap();
        let names: Vec<_> = code.iter().map(|i| i.name().unwrap_or("")).collect();
        assert_eq!(
            names,
            ["s_mov_b32", "s_cmp_lt_i32", "s_nop", "s_cselect_b64", "s_mov_b64", "s_mov_b64", "s_cbranch_vccz", "s_lshl4_add_u32", "s_load_dwordx4", "s_add_i32", "s_branch", "s_endpgm"]
        );
        analyze(&code, 2, 0)
    }

    /// VCC is not zero only when the compare held (its other side of the select is zero), so the body sees the counter
    /// below the bound: `32 + 16 * 48 + 16` bytes of the base.
    #[test]
    fn a_pair_selected_by_a_compare_and_branched_on_through_vcc_bounds_the_counter() {
        // s_cselect_b64 s[24:25], exec, 0
        let plan = counted_loop_by_select(0x8598807E);
        let g: Vec<_> = plan.resources.iter().filter(|r| r.kind == ResKind::Global).collect();
        assert_eq!(g.len(), 1);
        assert_eq!(g[0].proven_extent, Some(816));
    }

    /// Must change nothing: a select whose other side is not zero (`exec` or 2) leaves VCC non-zero when the compare failed,
    /// so the branch says nothing about the compare.
    #[test]
    fn a_pair_selected_between_two_non_zero_values_proves_no_extent() {
        // s_cselect_b64 s[24:25], exec, 2
        let plan = counted_loop_by_select(0x8598827E);
        let g: Vec<_> = plan.resources.iter().filter(|r| r.kind == ResKind::Global).collect();
        assert_eq!(g.len(), 1);
        assert_eq!(g[0].proven_extent, None);
    }

    /// A loop that counts down: `s_sub_i32 s26, s26, 1` keeps the counter in `1..=48` inside the body (the compare against 0 cuts
    /// the lower end, the entry value the upper), so the load reaches `32 + 16 * 48 + 16` bytes.
    #[test]
    fn a_counter_that_counts_down_bounds_the_offset_of_an_s_load() {
        // s_mov_b32 s26, 48; loop: s_cmp_gt_i32 s26, 0; s_cbranch_scc0 exit; s_lshl4_add_u32 vcc_lo, s26, 32;
        // s_load_dwordx4 .. + vcc_lo; s_sub_i32 s26, s26, 1; s_branch loop
        let words = [0xBE9A03B0, 0xBF02801A, 0xBF840005, 0x98EAA01A, 0xF4080400, 0xD4000000, 0x819A811A, 0xBF82FFF9, 0xBF810000];
        let code = crate::decode_program(&words).unwrap();
        let names: Vec<_> = code.iter().map(|i| i.name().unwrap_or("")).collect();
        assert_eq!(names, ["s_mov_b32", "s_cmp_gt_i32", "s_cbranch_scc0", "s_lshl4_add_u32", "s_load_dwordx4", "s_sub_i32", "s_branch", "s_endpgm"]);
        let plan = analyze(&code, 2, 0);
        let g: Vec<_> = plan.resources.iter().filter(|r| r.kind == ResKind::Global).collect();
        assert_eq!(g.len(), 1);
        assert_eq!(g[0].proven_extent, Some(816));
    }
}
