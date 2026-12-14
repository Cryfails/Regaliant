//! Scalar provenance analysis (ported from the earlier native port's GCN
//! analysis to gfx10).
//!
//! Tracks where each SGPR dword comes from (user data, a scalar memory load
//! through a pointer derived from user data, or a constant) so that resource
//! descriptors and scalar-loaded data can be resolved on the CPU at draw time.
//! Flow-sensitive: states are propagated along the basic-block graph and
//! merged at joins (values that differ between paths become unknown), so a
//! register clobbered on one branch does not affect the others.

use crate::translate::what_if::{Visit, pops_checks::{
    DESCRIPTOR_DWORDS, FETCH_FLOW, IMAGE_ORIGIN, Observer, SCALAR_ADDRESS,
}};
use crate::lanes::{self, Lanes};
pub use crate::lanes::Seeds;
use crate::{Enc, Inst};
use crate::seal::{Evaluation, EvaluationPolicy, Input, Off, On, WitnessBatch};
use std::rc::Rc;
use std::collections::{BTreeSet, HashSet, VecDeque};
use crate::HashMap;

/// Source of a 64-bit pointer used by scalar loads.
#[derive(Clone, Debug, Eq, Hash)]
pub enum Ptr {
    /// User-data SGPR pair (lo index).
    User(u16),
    /// Pointer loaded from memory: dword pair at `offset` from another pointer.
    Mem(Box<Ptr>, u32),
    /// Native pointer loaded by S_BUFFER_LOAD_DWORDX2. The V# is the source resource, and the two dwords are at this byte offset.
    Buffer(Box<[Prov; 4]>, u32),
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
            (Ptr::Buffer(da, oa), Ptr::Buffer(db, ob)) => oa == ob && da == db,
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
    /// Buffers: the highest index (the `IDXEN` VGPR) any access of the V# adds, which the V#'s stride scales (RDNA 2 ISA 8.1.5: the address is
    /// `stride * index` plus the offsets); `proven_extent` is then the bytes past that term. 0 for a V# no access of which takes an index.
    /// The bytes from the base are `proven_extent + proven_index * stride` (`Resource::reach`). Read only by the native path.
    pub proven_index: u32,
    /// Buffers (round 9, swizzled addressing): the highest VGPR offset plus instruction offset plus the bytes an access moves, apart from the SGPR
    /// offset (`proven_extent` is the sum of the two highest ones), and the highest SGPR offset (`SOFFSET`). The swizzled address scales the
    /// first and adds the second unscaled (RDNA 2 ISA 8.1.5, "Swizzled Buffer Addressing": "the sgpr_offset is not a part of the offset term"),
    /// so its reach needs them apart. Meaningful only where `proven_extent` is Some. Read only by the native path.
    pub proven_voffset: u32,
    pub proven_soffset: u32,
    /// Buffers: a scalar memory load (`s_buffer_load`) reads the V#. "Scalar memory read does not support swizzled buffers" (RDNA 2 ISA 8.1.5).
    pub scalar: bool,
}

impl Resource {
    /// The bytes from the V#'s base that every access of this buffer can reach, given the V#'s stride (RDNA 2 ISA 8.1.5, Buffer Addressing:
    /// the offset within the record plus `stride * index`; a V# of stride 0 has no index term): None where an access is not proven.
    pub fn reach(&self, stride: u32) -> Option<u64> {
        self.proven_extent.map(|e| u64::from(e) + u64::from(self.proven_index) * u64::from(stride))
    }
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
    /// The 2D-array image instructions by pc: whether the code proves the slice operand is 0 in every lane that runs them,
    /// on every visit of the instruction (`mimg_slice_zero`).
    pub slice_zero: HashMap<u32, bool>,
    /// Native pointer tables and the raw SMEM buffer used by each table-producing load.
    /// Each row is (image-table resource, buffer resource, byte offset from buffer to table).
    pub table_backings: Vec<(usize, usize, u32)>,
    /// Each shared backing's raw accesses after excluding only the table-producing PCs.
    pub table_siblings: Vec<(usize, BackingReach)>,
    /// For pointer tables with a negative immediate, the native index is the full offset from the original base.
    pub native_table_offsets: bool,
    /// Validated table-entry origins by scalar producer PC. The residual
    /// dword offset is added once at binding and subtracted in the index.
    pub table_grids: HashMap<u32, u8>,
    /// A tessellation program's accesses of the engine's rings (`Seeds::rings`): the buffer accesses whose SOFFSET is the ring's base SGPR as the
    /// wave started with it, by pc. They have no resource: the engine's ring is their buffer (`translate::tess`), and the V# the program
    /// loaded for them is never read.
    pub rings: HashMap<u32, RingAccess>,
    /// The first ring access the lowering cannot take, by name (`RING_ACCESS_UNPROVEN`), and per ring (off-chip, factor) the bytes past the
    /// SOFFSET term that any access reaches, with whether one access had no proof.
    pub ring_refusal: Option<&'static str>,
    pub ring_reach: [u64; 2],
    pub ring_unproven: [bool; 2],
    /// The plan names the stage's user data address (`USER_ADDR`): a pointer chain, descriptor dword or table load reads the SGPR pair 0:1 of a
    /// merged ES+GS wave (`MERGED_USER_BASE`) as the hardware fills it. Only the native analysis seeds the pair.
    pub user_addr: bool,
}

/// The first SGPR number of the user data of a merged (NGG ES+GS) wave: SGPR 0 to 7 are fixed, then the user data registers (RDNA 2 ISA 3.12.2
/// "SGPR Initialization", Geometry Shader (ES+GS)).
pub const MERGED_USER_BASE: u16 = 8;
/// The plan's name for the user data address of a merged wave: the stage's user area dwords `USER_ADDR` (low) and `USER_ADDR + 1` (high), the
/// last two of the 32 the SGPR data holds. RDNA 2 ISA 3.12.2, Geometry Shader (ES+GS): "0 GS User Data Address Low ([31:0]) comes from:
/// SPI_SHADER_USER_DATA_LO_GS", "1 GS User Data Address High ([47:32]) comes from: SPI_SHADER_USER_DATA_HI_GS" (Mesa's `gfx10.json`:
/// SPI_SHADER_USER_DATA_ADDR_LO_GS 0xB208, SPI_SHADER_USER_DATA_ADDR_HI_GS 0xB20C). A merged stage whose user words reach `USER_ADDR` has no
/// free word for the pair: it keeps the unresolved-address error.
pub const USER_ADDR: u16 = 30;

/// Whether a merged ES+GS wave has room for the address pair in its user data area.
pub const fn has_merged_user_addr(user_base: u16, user_sgprs: u16) -> bool {
    user_base == MERGED_USER_BASE && user_sgprs <= USER_ADDR
}

/// The ring a buffer access takes its SOFFSET from, and what it moves.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct RingAccess {
    /// 0 the off-chip ring, 1 the factor ring (`Seeds::rings`).
    pub ring: u8,
    pub store: bool,
    /// Dwords moved (1 to 4).
    pub dwords: u8,
    /// The V# dwords the program named (dead: kept to find a V# also read by a non-ring access).
    pub vsharp: Vec<Prov>,
}

/// A ring SGPR (hull: the off-chip base s2 and the factor ring base s4; domain: the off-chip base s4) as the analysis's `Prov::User(RING_USER + ring)`
/// at the wave's start. No program has this many user data words (at most 32).
pub const RING_USER: u16 = 0xFFF0;
/// A ring access the lowering does not take: an index, a swizzle or format, a sub-dword or atomic access, the LDS form, or a V# that a non-ring
/// access also reads.
pub const RING_ACCESS_UNPROVEN: &str = "tess_ring_access_unproven";

/// The joined shader interval of a backing's non-table accesses, measured from its own base.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BackingReach {
    Empty,
    End(u32),
    Unknown,
}

impl BackingReach {
    fn include(&mut self, end: Option<u32>) {
        *self = match (*self, end) {
            (Self::Empty, Some(end)) => Self::End(end),
            (Self::End(prior), Some(end)) => Self::End(prior.max(end)),
            _ => Self::Unknown,
        };
    }
}

mod backing;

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
        if let Some(i) = self.resources.iter().position(|x| x.kind == r.kind && x.dwords == r.dwords && x.table == r.table
            && (!self.native_table_offsets || x.scalar == r.scalar)) {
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
            x.proven_index = x.proven_index.max(r.proven_index);
            x.proven_voffset = x.proven_voffset.max(r.proven_voffset);
            x.proven_soffset = x.proven_soffset.max(r.proven_soffset);
            x.scalar |= r.scalar;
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
    /// Merges another path's state into this one.
    /// Returns whether the scalar facts changed and whether the lane facts did.
    fn merge(&mut self, o: &State, widen: bool, bounds: Option<&[u32]>, join_pc: u32) -> (bool, bool) {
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
        let lm = self.lm.merge(&o.lm, join_pc, bounds);
        (changed || self.lanes.len() != before, lm)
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
        if (r as usize) < self.s.len() && r != crate::OP_NULL && (lo, hi) != (0, u32::MAX) {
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

// The per-lane ranges under the EXEC mask live in `lanes.rs`.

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
    access_extent(lm.reg_range(ins.flat_addr())?, ins.flat_offset() as i64, bytes)
}

/// The interval of the SGPR a `v_readfirstlane_b32` writes: the values its source VGPR holds in the lanes that run it (`Lanes::first_lane_range`;
/// an SGPR, M0 or constant source, a sub-dword select or a modifier is not followed).
fn first_lane_range(st: &State, ins: &Inst) -> Option<(u32, u32, u8)> {
    let src = lanes::operand_code(ins, 0).filter(|&op| op >= crate::OP_VGPR0)?;
    if ins.enc == Enc::Vop3 && (ins.vop3_abs() != 0 || ins.vop3_neg() != 0 || ins.vop3_opsel() != 0) {
        return None;
    }
    st.lm.first_lane_range(src - crate::OP_VGPR0)
}

/// The ring (0 off-chip, 1 factor) whose base SGPR, as the wave started with it, is the SOFFSET of a MUBUF or MTBUF access.
fn ring_of(st: &State, ins: &Inst) -> Option<u8> {
    match st.s.get(usize::from(ins.buf_soffset()))? {
        Prov::User(u) if (RING_USER..RING_USER + 2).contains(u) => Some((*u - RING_USER) as u8),
        _ => None,
    }
}

/// Records a ring access (`Plan::rings`): the unformatted dword loads and stores with no index and no LDS form, whose address is
/// the ring's base plus SOFFSET plus the VGPR offset plus the instruction's offset (RDNA 2 ISA 8.1.5, Buffer Addressing, linear addressing:
/// "Final Address = const_base + sgpr_offset + buffer_offset" with `buffer_offset` the VGPR offset plus the instruction offset and a stride of
/// 0 with no index). Anything else is `RING_ACCESS_UNPROVEN`. The reach is the VGPR offset's proven top, the instruction offset and the bytes moved.
/// `voffset_range` is the VGPR offset's interval read BEFORE the instruction's own result is written (a load can write over its address register: the
/// game's domain program loads `buffer_load_dwordx4 v0, v0, ...`, the result registers are written after the address is read).
fn ring_access(st: &State, ins: &Inst, plan: &mut Plan, voffset_range: Option<(u32, u32)>) {
    let Some(ring) = ring_of(st, ins) else { return };
    let name = ins.base_name().unwrap_or("");
    let (store, dwords) = match name {
        "buffer_load_dword" => (false, 1),
        "buffer_load_dwordx2" => (false, 2),
        "buffer_load_dwordx3" => (false, 3),
        "buffer_load_dwordx4" => (false, 4),
        "buffer_store_dword" => (true, 1),
        "buffer_store_dwordx2" => (true, 2),
        "buffer_store_dwordx3" => (true, 3),
        "buffer_store_dwordx4" => (true, 4),
        _ => (false, 0),
    };
    // (Bit 16 of a MUBUF is its LDS bit: the data goes to LDS.)
    let lds = ins.enc == Enc::Mubuf && crate::bits(ins.w0, 16, 1) != 0;
    if ins.enc != Enc::Mubuf || dwords == 0 || ins.buf_idxen() || lds {
        plan.ring_refusal.get_or_insert(RING_ACCESS_UNPROVEN);
        return;
    }
    let bytes = u64::from(dwords) * 4;
    let voffset = if ins.buf_offen() { voffset_range } else { Some((0, 0)) };
    match voffset {
        Some((_, hi)) => {
            let reach = u64::from(hi) + u64::from(ins.buf_offset()) + bytes;
            let r = &mut plan.ring_reach[usize::from(ring)];
            *r = (*r).max(reach);
        }
        None => {
            plan.ring_unproven[usize::from(ring)] = true
        }
    }
    let vsharp = (0..4).map(|k| st.get(ins.mem_srsrc() + k)).collect();
    plan.rings.insert(ins.pc, RingAccess { ring, store, dwords, vsharp });
}

/// After the final pass: a V# that a ring access and a non-ring access both name is a ring read through a changed offset (or a game buffer read
/// with the ring's base): the ring base the engine gives is not what that access means, so the plan is refused by name.
fn ring_check(plan: &mut Plan) {
    if plan.rings.is_empty() {
        return;
    }
    let mixed = plan.resources.iter().any(|r| r.kind == ResKind::Buffer && plan.rings.values().any(|a| a.vsharp == r.dwords));
    if mixed {
        plan.ring_refusal.get_or_insert(RING_ACCESS_UNPROVEN);
    }
}

/// What a MUBUF or MTBUF access can reach from the base of its buffer V#: `(bytes, index)`, the reach being `bytes + index * stride` with the
/// V#'s stride (RDNA 2 ISA 8.1.5, "Buffer Addressing": the byte address is the V#'s base plus `stride * index` plus the offset, which is the
/// SGPR `SOFFSET` plus the instruction's 12-bit `OFFSET` plus, with `OFFEN`, the VGPR offset; Table 30 gives the address VGPRs: with `IDXEN`
/// the index is VGPR n and, with `OFFEN`, the offset is VGPR n + 1). The VGPR index and offset are the intervals the lane facts prove in the
/// lanes that run the access (`Lanes::reg_range`), `SOFFSET` the interval the scalar side proved (a null `SOFFSET` is 0). The bytes the
/// access moves past that address: the opcode's for the plain dword and sub-dword loads and stores (the D16 forms move the sub-dword they
/// name) and the atomics (one operand of 4 bytes, 8 for the `_x2` forms; "an atomic accesses one memory operand", Table 28); a formatted
/// access moves one element of a data format, whose size the V# gives for MUBUF (the program does not say: at most 16 bytes, the
/// 32_32_32_32 format, which bounds it) and the instruction gives for MTBUF (`FORMAT`, the element's size). Not followed (None): the LDS form
/// (the data goes to LDS) and a sum that passes 2^32 (the hardware address does not wrap here, so a wrap is not claimed). The runtime
/// applies this only to a V# that has no add-tid or swizzle layout (`Vsharp::unchecked` and a linear V#). An access with no proof makes the
/// resource's reach None (`Plan::resource`), by name in the census.
fn buffer_access_extent(st: &State, ins: &Inst) -> Option<(u32, u32, u32, u32)> {
    let name = ins.base_name()?;
    let bytes: u64 = match ins.enc {
        Enc::Mubuf => match name {
            "buffer_load_ubyte" | "buffer_load_sbyte" | "buffer_store_byte" | "buffer_store_byte_d16_hi" | "buffer_load_ubyte_d16" | "buffer_load_ubyte_d16_hi" | "buffer_load_sbyte_d16"
            | "buffer_load_sbyte_d16_hi" => 1,
            "buffer_load_ushort" | "buffer_load_sshort" | "buffer_store_short" | "buffer_store_short_d16_hi" | "buffer_load_short_d16" | "buffer_load_short_d16_hi" => 2,
            "buffer_load_dword" | "buffer_store_dword" => 4,
            "buffer_load_dwordx2" | "buffer_store_dwordx2" => 8,
            "buffer_load_dwordx3" | "buffer_store_dwordx3" => 12,
            "buffer_load_dwordx4" | "buffer_store_dwordx4" => 16,
            n if n.starts_with("buffer_load_format_") || n.starts_with("buffer_store_format_") => 16,
            n if n.starts_with("buffer_atomic_") => {
                if n.ends_with("_x2") {
                    8
                } else {
                    4
                }
            }
            _ => return None,
        },
        Enc::Mtbuf => u64::from(crate::format::gfx10(ins.mtbuf_format() as u16)?.bytes()),
        _ => return None,
    };
    // (Bit 16 of a MUBUF is its LDS bit: the data goes to LDS.)
    if ins.enc == Enc::Mubuf && crate::bits(ins.w0, 16, 1) != 0 {
        return None;
    }
    let vaddr = ins.buf_vaddr();
    let index = if ins.buf_idxen() { st.lm.reg_range(vaddr)? } else { (0, 0) };
    let voffset = if ins.buf_offen() { st.lm.reg_range(vaddr + u16::from(ins.buf_idxen()))? } else { (0, 0) };
    let soffset = if ins.buf_soffset() == crate::OP_NULL { (0, 0) } else { operand_range(st, ins, ins.buf_soffset())? };
    let hi = u64::from(voffset.1) + u64::from(soffset.1) + u64::from(ins.buf_offset()) + bytes;
    // (The VGPR offset part apart from the SGPR offset, for the swizzled address: `Resource::proven_voffset`.)
    let v_part = u64::from(voffset.1) + u64::from(ins.buf_offset()) + bytes;
    Some((u32::try_from(hi).ok()?, index.1, u32::try_from(v_part).ok()?, soffset.1))
}

/// Whether the slice operand of an arrayed image instruction (DIM 4, 5 or 7) is 0 in every lane that runs it (RDNA 2 ISA, section 8.2.3 Table
/// 42 and 8.2.4 Table 43: `image_load` takes `x, slice` for a 1D array, `x, y, slice` for a 2D array and `x, y, slice, fragid` for a multisampled 2D
/// array, and the samples without an offset, bias, compare or gradient take `x, slice` and `x, y, slice` (`_l`: then the lod) from the address VGPRs, in
/// this order; an integer for a load, a float for a sample; Table 42 gives `load / store / atomics` one address row and `load_mip / store_mip` the same
/// with the level after the slice). The register's value range over the lanes that run the instruction is exactly 0, which is the integer 0 and the float
/// +0.0. Another opcode, or 16-bit addresses (A16), is not proven.
fn mimg_slice_zero(lm: &Lanes, ins: &Inst) -> bool {
    slice_operand(ins).is_some_and(|r| lm.reg_range(r) == Some((0, 0)))
}

/// The component of the address of an image instruction that holds the slice, by its DIM (RDNA 2 ISA, Table 42, the `load / store / atomics`
/// rows): 1 for the 1D array (DIM 4: `x, slice`), 2 for the 2D array (DIM 5: `x, y, slice`) and the multisampled 2D array (DIM 7: `x, y, slice,
/// fragid`). None for the other DIM values (0 to 3 and 6 have no slice operand: 1D, 2D, 3D, cube and multisampled 2D; a cube's face is its third
/// component but the cube is not clamped here).
fn slice_component(dim: u32) -> Option<u32> {
    match dim {
        4 => Some(1),
        5 | 7 => Some(2),
        _ => None,
    }
}

/// Whether the DIM names an arrayed resource whose slice operand `slice_operand` finds (DIM 4, 5, 7).
pub(crate) fn has_slice_operand(dim: u32) -> bool {
    slice_component(dim).is_some()
}

/// The address VGPR that holds the slice of an arrayed image instruction (DIM 4, 5, 7) of the forms `mimg_slice_zero` reads (a load, a store, an
/// atomic, a sample without modifiers beyond the level), else None.
pub(crate) fn slice_operand(ins: &Inst) -> Option<u16> {
    // (An atomic's address row is the load's and the store's: RDNA 2 ISA, Table 42, `x, y, slice`.)
    let atomic = ins.name().is_some_and(|n| n.starts_with("image_atomic_"));
    let component = slice_component(ins.mimg_dim())?;
    if ins.mimg_a16() || !(atomic || matches!(ins.name(), Some("image_load" | "image_load_mip" | "image_store" | "image_store_mip" | "image_sample" | "image_sample_l" | "image_sample_lz"))) {
        return None;
    }
    Some(ins.mimg_addr_vgpr(component) as u16)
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
    analyze_seeded(code, user_sgprs, user_base, gpu_data_loads, &Seeds::default())
}

/// `analyze_opts` for a program whose launch is known: `seeds` gives the thread ids the launch hands the program (a compute
/// dispatch's NUM_THREAD and RSRC2; `Seeds::default()` gives none, which is `analyze_opts`).
pub fn analyze_seeded(code: &[Inst], user_sgprs: u16, user_base: u16, gpu_data_loads: bool, seeds: &Seeds) -> Plan {
    let with_data = |mut p: Plan| {
        p.load_data = data_only_loads(&p);
        table_extents(&mut p);
        table_proven_extents(&mut p, code);
        p.number_chains();
        p
    };
    let plan = run(code, user_sgprs, user_base, &HashSet::new(), seeds, None, None).0;
    if !gpu_data_loads || plan.loads.is_empty() {
        return with_data(plan);
    }
    let data = data_only_loads(&plan);
    let force: HashSet<u32> = plan.inst_load.iter().filter(|&(_, &k)| data[k]).map(|(&pc, _)| pc).collect();
    if force.is_empty() {
        return with_data(plan);
    }
    let p2 = run(code, user_sgprs, user_base, &force, seeds, None, None).0;
    if p2.errors.len() > plan.errors.len() {
        return with_data(plan);
    }
    with_data(p2)
}

/// Analysis for the native frame and its store. Tracks pointer loads through a V# and supplies the proven
/// lane-read intervals to the image-table offset analysis. The old core keeps its existing plan.
pub fn analyze_native(code: &[Inst], user_sgprs: u16, user_base: u16, seeds: &Seeds) -> Plan {
    observe_native(code, user_sgprs, user_base, seeds, &mut Observer::<false, _>(|_| {}))
}

pub(crate) fn observe_native<const REPLAY: bool>(
    code: &[Inst], user_sgprs: u16, user_base: u16, seeds: &Seeds,
    observer: &mut Observer<REPLAY, impl FnMut(Visit)>,
) -> Plan {
    native_plan(code, user_sgprs, user_base, seeds, observer, &mut SilentAnalysis)
}

pub fn analyze_native_sealed(
    code: &[Inst], user_sgprs: u16, user_base: u16, seeds: &Seeds,
    batch: &mut WitnessBatch, provide: impl FnMut(u64, &'static str) -> Option<Input>,
) -> Plan {
    native_plan(code, user_sgprs, user_base, seeds, &mut Observer::<false, _>(|_| {}),
        &mut SealedAnalysis { batch, provide })
}

fn native_plan<const REPLAY: bool>(
    code: &[Inst], user_sgprs: u16, user_base: u16, seeds: &Seeds,
    observer: &mut Observer<REPLAY, impl FnMut(Visit)>, recorder: &mut impl RecordAnalysis,
) -> Plan {
    let mut lane_reads = HashMap::default();
    let (mut plan, _) = run_with(code, user_sgprs, user_base, &HashSet::new(), seeds, None, Some(&mut lane_reads), observer, recorder);
    plan.native_table_offsets = true;
    plan.user_addr = has_merged_user_addr(user_base, user_sgprs) && names_user_addr(&plan);
    plan.load_data = data_only_loads(&plan);
    table_extents(&mut plan);
    table_proven_extents_with_lane_reads(&mut plan, code, &lane_reads);
    plan.number_chains();
    if REPLAY && plan.resources.iter().any(|r| matches!(r.kind, ResKind::Image | ResKind::ImageTable)) {
        let _ = fetched_flow(code, observer);
    }
    plan
}

/// The refusal `fetched_bits` names for a program whose control flow the analysis does not follow (an indirect jump or call, or a
/// branch out of the program).
pub const FETCH_FLOW_UNFOLLOWED: &str = "fetch_bits_flow_unfollowed";

/// The bits of the values a program fetches through one image resource that can change what the program does.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FetchedBits {
    /// By the DMASK component (0 to 3) of the fetch: the bits of it that reach a store, an export, an address, or a compare, mask
    /// or branch (`lanes/taint.rs`). A component of an instruction that returns it any other way (gather, compare sample, packed
    /// or atomic forms, 16-bit data) has every bit of every component it may reach.
    pub bits: [u32; 4],
    /// Some fetch is a sample (`image_sample*`): its value is what the sampler's filter makes of the texels, so `bits` hold for it
    /// only for a filter that returns a texel as it is (nearest).
    pub sampled: bool,
    /// Some fetch is a gather: its four returns are texels of one channel (the DMASK names it), so the components are not the
    /// image's DMASK components.
    pub gathered: bool,
}

/// The bits of fetched values of image resource `res` that the program's behaviour depends on (`FetchedBits`), or why
/// that is not followed. `inst_res` is the plan's (`Plan::inst_res`: the image resource of each image instruction of `code`).
///
/// Every instruction of the resource that returns data is a fetch: `image_load` and `image_load_mip`, and the plain `image_sample*`
/// forms, return each component as it is; every other form that returns data of the resource (a gather, a compare sample, a packed
/// load, an atomic) may let any bit of it reach any returned register. `image_get_resinfo` and `image_get_lod` return the shape,
/// not the contents, and stores return nothing.
///
/// Test-side analysis retained for the ISA fixtures and coverage scan.
pub fn fetched_bits(code: &[Inst], user_sgprs: u16, user_base: u16, inst_res: &HashMap<u32, (usize, Option<usize>)>, res: usize) -> Result<FetchedBits, &'static str> {
    fetched_flow(code, &mut Observer::<false, _>(|_| {}))?;
    let mut req = lanes::TaintReq::default();
    let mut out = FetchedBits::default();
    for ins in code.iter().filter(|i| i.enc == Enc::Mimg && inst_res.get(&i.pc).is_some_and(|r| r.0 == res)) {
        let name = ins.base_name().unwrap_or("");
        if name.starts_with("image_store") || matches!(name, "image_get_resinfo" | "image_get_lod") {
            continue;
        }
        let compare = name.strip_prefix("image_sample_").is_some_and(|m| m.split('_').any(|t| t == "c"));
        let form = if matches!(name, "image_load" | "image_load_mip") {
            lanes::FetchForm::Exact
        } else if name.starts_with("image_sample") && !compare {
            out.sampled = true;
            lanes::FetchForm::Exact
        } else {
            out.gathered |= name.starts_with("image_gather4");
            lanes::FetchForm::All
        };
        req.seeds.insert(ins.pc, form);
    }
    if req.seeds.is_empty() {
        return Ok(out);
    }
    let (_, got) = run(code, user_sgprs, user_base, &HashSet::new(), &Seeds::default(), Some(Rc::new(req)), None);
    out.bits = got.bits;
    Ok(out)
}

pub(crate) fn fetched_flow<const REPLAY: bool>(
    code: &[Inst], observer: &mut Observer<REPLAY, impl FnMut(Visit)>,
) -> Result<(), &'static str> {
    let pcs: HashSet<u32> = code.iter().map(|i| i.pc).collect();
    for ins in code {
        let name = ins.base_name().unwrap_or("");
        let supported = !matches!(name, "s_setpc_b64" | "s_swappc_b64" | "s_rfe_b64" | "s_call_b64")
            && ins.branch_target().is_none_or(|target| pcs.contains(&target));
        if REPLAY {
            observer.check(FETCH_FLOW, u64::from(ins.pc), supported);
        }
        if !supported {
            return Err(FETCH_FLOW_UNFOLLOWED);
        }
    }
    Ok(())
}

trait RecordAnalysis {
    const ACTIVE: bool = false;

    fn evaluation(&mut self, _operand: u64, _site: &'static str) -> Option<Evaluation<'_, On>> {
        None
    }
}

struct SilentAnalysis;
impl RecordAnalysis for SilentAnalysis {}

struct SealedAnalysis<'a, F> {
    batch: &'a mut WitnessBatch,
    provide: F,
}

impl<F: FnMut(u64, &'static str) -> Option<Input>> RecordAnalysis for SealedAnalysis<'_, F> {
    const ACTIVE: bool = true;

    fn evaluation(&mut self, operand: u64, site: &'static str) -> Option<Evaluation<'_, On>> {
        let input = (self.provide)(operand, site)?;
        assert_eq!(input.row.check, site, "analysis input selected for a different check");
        Some(Evaluation::begin(self.batch, || input))
    }
}

#[inline(always)]
fn adopt_analysis<P: EvaluationPolicy, R>(evaluation: &mut Evaluation<'_, P>, result: R) -> R {
    crate::consume_decision!(P, evaluation, "analysis.consume", result)
}

type AnalysisCheck<P, A, R> = fn(&mut Evaluation<'_, P>, A) -> R;

#[inline(always)]
fn analysis_decision<H: RecordAnalysis, A, R>(
    recorder: &mut H, position: u64, site: &'static str, operands: A,
    off: AnalysisCheck<Off, A, R>, on: AnalysisCheck<On, A, R>,
) -> R {
    if H::ACTIVE && let Some(mut evaluation) = recorder.evaluation(position, site) {
        let result = on(&mut evaluation, operands);
        return adopt_analysis(&mut evaluation, result);
    }
    off(&mut Evaluation::off(), operands)
}

#[inline(always)]
fn descriptor_known<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, dwords: &[Prov]) -> bool {
    if dwords.iter().all(|p| !matches!(p, Prov::Unknown | Prov::Table(..))) {
        crate::decide!(P, evaluation, "analysis.descriptor_known.pass", true)
    } else {
        crate::decide!(P, evaluation, "analysis.descriptor_known.fail", false)
    }
}

#[inline(always)]
fn scalar_base<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, (state, base): (&State, u16),
) -> Option<(Ptr, u32)> {
    match state.ptr(base) {
        Some(pointer) => crate::decide!(P, evaluation, "analysis.scalar_base.pass", Some(pointer)),
        None => crate::decide!(P, evaluation, "analysis.scalar_base.fail", None),
    }
}

#[inline(always)]
fn image_origin<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, (bias, imm): (u32, i32),
) -> Option<u32> {
    match bias.checked_add((imm & !3).max(0) as u32) {
        Some(origin) => crate::decide!(P, evaluation, "analysis.image_origin.pass", Some(origin)),
        None => crate::decide!(P, evaluation, "analysis.image_origin.fail", None),
    }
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

/// The native path's length of an image table read through a pointer (`Resource::proven_extent`): the bytes from the
/// table's base the run-time offset register of its T#-sized load can reach, plus the entry it selects. Only a range
/// proven on every path to the load counts (`tableidx`), and only for an offset that is a whole number of entries (a
/// multiple of 32, the translator's index is the offset shifted right by 5); no loads counted at constant offsets (they
/// say what some path reads, never how far the run-time one reaches). None when the offset is not bounded: the caller
/// names the refusal.
fn table_proven_extents(plan: &mut Plan, code: &[Inst]) {
    table_proven_extents_with_lane_reads(plan, code, &HashMap::default());
}

fn table_proven_extents_with_lane_reads(plan: &mut Plan, code: &[Inst], lane_reads: &HashMap<u32, (u32, u32, u8)>) {
    if plan.native_table_offsets {
        let pcs: Vec<u32> = plan.resources.iter().filter_map(|res| res.table).collect();
        let facts = crate::tableidx::offset_facts(code, &pcs, lane_reads, true);
        for res in &mut plan.resources {
            let Some(pc) = res.table else { continue };
            let Some(&(last, _, Some(residue))) = facts.get(&pc) else { continue };
            plan.table_grids.insert(pc, residue);
            res.proven_extent = (last & !31).checked_add(32);
        }
        return;
    }
    let pcs: Vec<u32> = plan.resources.iter().filter(|r| r.kind == ResKind::ImageTable && r.dwords.len() == 2).filter_map(|r| r.table).collect();
    if pcs.is_empty() {
        return;
    }
    let bounds = crate::tableidx::offset_ranges_with_lane_reads(code, &pcs, lane_reads, plan.native_table_offsets);
    for r in plan.resources.iter_mut().filter(|r| r.kind == ResKind::ImageTable && r.dwords.len() == 2) {
        if let Some(&(hi, tz)) = r.table.and_then(|pc| bounds.get(&pc)) {
            if tz >= 5 {
                // The last entry the offset can select starts at `hi` rounded down to a whole entry.
                r.proven_extent = (hi & !31).checked_add(32);
            }
        }
    }
}

/// `table_proven_extents` over one resource, for the tests of `tableidx`.
#[cfg(test)]
pub(crate) fn table_proven_extents_for_test(code: &[Inst], res: Resource) -> Option<u32> {
    let mut plan = Plan::default();
    plan.resources.push(res);
    table_proven_extents(&mut plan, code);
    plan.resources[0].proven_extent
}

/// Whether the plan's provenance names the user data address pair (`USER_ADDR`): a load's pointer chain, a descriptor dword or a table load.
fn names_user_addr(plan: &Plan) -> bool {
    fn ptr(p: &Ptr) -> bool {
        match p {
            Ptr::User(i) => *i == USER_ADDR,
            Ptr::Mem(inner, _) => ptr(inner),
            Ptr::Buffer(vsharp, _) => vsharp.iter().any(prov),
            Ptr::Pc(_) => false,
        }
    }
    fn prov(p: &Prov) -> bool {
        match p {
            Prov::User(i) => *i == USER_ADDR || *i == USER_ADDR + 1,
            Prov::Mem(p, _) | Prov::PtrLo(p, _) | Prov::PtrHi(p, _) => ptr(p),
            Prov::Const(_) | Prov::Unknown | Prov::Table(..) => false,
        }
    }
    plan.resources.iter().any(|r| r.dwords.iter().any(prov))
        || plan.loads.iter().any(|l| ptr(&l.ptr))
        || plan.table_loads.values().any(|v| v.iter().any(prov))
}

/// Which scalar loads only produce data: no dword they read is a descriptor
/// dword (of a resource or an s_buffer_load table) or a pointer that a load
/// or descriptor goes through.
fn data_only_loads(plan: &Plan) -> Vec<bool> {
    fn walk_ptr(p: &Ptr, refs: &mut Vec<(Ptr, u32)>) {
        match p {
            Ptr::Mem(inner, off) => {
                refs.push(((**inner).clone(), *off));
                refs.push(((**inner).clone(), off + 4));
                walk_ptr(inner, refs);
            }
            Ptr::Buffer(vsharp, _) => vsharp.iter().for_each(|word| walk_prov(word, refs)),
            _ => {}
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
fn run(code: &[Inst], user_sgprs: u16, user_base: u16, force: &HashSet<u32>, seeds: &Seeds, taint: Option<Rc<lanes::TaintReq>>, lane_reads: Option<&mut HashMap<u32, (u32, u32, u8)>>) -> (Plan, lanes::TaintOut) {
    run_with(code, user_sgprs, user_base, force, seeds, taint, lane_reads, &mut Observer::<false, _>(|_| {}), &mut SilentAnalysis)
}

fn run_with<const REPLAY: bool>(
    code: &[Inst], user_sgprs: u16, user_base: u16, force: &HashSet<u32>, seeds: &Seeds,
    taint: Option<Rc<lanes::TaintReq>>, mut lane_reads: Option<&mut HashMap<u32, (u32, u32, u8)>>,
    observer: &mut Observer<REPLAY, impl FnMut(Visit)>, recorder: &mut impl RecordAnalysis,
) -> (Plan, lanes::TaintOut) {
    let native = lane_reads.is_some();
    let taint_run = taint.is_some();
    let mut init = State { s: vec![Prov::Unknown; 128], rng: vec![None; 128], scc: None, gates: Vec::new(), lanes: Vec::new(), lm: Lanes::new(lanes::relevant_vgprs(code), lanes::is_wave32(code), seeds, taint) };
    // The handle the final pass's sinks write to (every state clone shares it).
    let probe = taint_run.then(|| init.lm.clone());
    for i in 0..user_sgprs.min(32) {
        // The hull pass's words that are the engine's own per-group values are not user data (`Seeds::hull_user`).
        if seeds.hull_user.is_some_and(|n| !(i < 2 || (8..8 + u16::from(n)).contains(&i))) {
            continue;
        }
        if let Some(s) = init.s.get_mut((user_base + i) as usize) {
            *s = Prov::User(i);
        }
    }
    // The merged ES+GS wave's SGPRs 0 and 1 are the stage's user data address (`USER_ADDR`).
    if native && has_merged_user_addr(user_base, user_sgprs) {
        init.s[0] = Prov::User(USER_ADDR);
        init.s[1] = Prov::User(USER_ADDR + 1);
    }
    // (After the user data: a ring SGPR is the engine's base, whatever a program's user data would have put there.)
    for (k, reg) in seeds.rings.iter().enumerate() {
        if let Some(s) = reg.and_then(|r| init.s.get_mut(usize::from(r))) {
            *s = Prov::User(RING_USER + k as u16);
        }
    }
    let n = code.len();
    if n == 0 {
        return (Plan::default(), lanes::TaintOut::default());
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
    // (The constants a vector compare of the program holds a register against too: the lane facts of a loop counter stop there.)
    for i in code.iter().filter(|i| i.base_name().is_some_and(|n| n.starts_with("v_cmp"))) {
        for k in 0..2 {
            if let Some(c) = lanes::operand_code(i, k).filter(|&op| op < crate::OP_VGPR0).and_then(|op| const_operand(i, op)) {
                bounds.extend([c, c.saturating_add(1)]);
            }
        }
    }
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
    // The lane facts of a block that is not a loop head only follow what its predecessors settle on (each of their changes
    // is one more visit), so they get a much larger count; a loop head keeps the small one.
    let lm_cap = |head: bool| if head { MAX_VISITS } else { 16 * MAX_VISITS };
    let mut visits = vec![0u32; starts.len()];
    let mut lm_visits = vec![0u32; starts.len()];
    while let Some(b) = work.pop_front() {
        queued[b] = false;
        let mut st = entry[b].clone().unwrap();
        // The SCC and the pairs gated by a compare belong to the block that made them.
        st.scc = None;
        st.gates.clear();
        for ins in &code[starts[b]..end(b)] {
            step(&mut st, ins, &mut scratch, force, false, native, None, &mut Observer::<false, _>(|_| {}), &mut SilentAnalysis);
        }
        scratch = Plan::default();
        // s_cbranch_execz taken, s_cbranch_execnz not taken: EXEC is zero.
        let last = &code[end(b) - 1];
        let target = last.branch_target().and_then(|t| index.get(&t)).map(|j| block_at[j]);
        let fall = if end(b) < n { Some(block_at[&end(b)]) } else { None };
        for &sb in &succ[b] {
            // The mask the branch tests (RDNA2 ISA, SOPP: S_CBRANCH_EXECZ / EXECNZ / VCCZ / VCCNZ branch when EXEC or VCC is zero
            // / not zero; VCCZ is updated by every write of VCC, scalar writes included: 3.9) is zero on the taken edge of a
            // `z` branch and on the fall-through edge of an `nz` branch.
            let zero = match last.name() {
                Some("s_cbranch_execz") => target == Some(sb) && fall != Some(sb),
                Some("s_cbranch_execnz") => fall == Some(sb) && target != Some(sb),
                Some("s_cbranch_vccz") => target == Some(sb) && fall != Some(sb),
                Some("s_cbranch_vccnz") => fall == Some(sb) && target != Some(sb),
                _ => false,
            };
            let mut edge = if zero && st.lm.is_on() { Some(st.clone()) } else { None };
            if let Some(e) = &mut edge {
                let reg = if matches!(last.name(), Some("s_cbranch_execz" | "s_cbranch_execnz")) { crate::OP_EXEC_LO } else { crate::OP_VCC_LO };
                e.lm.is_zero(reg);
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
            // A back edge brings the next iteration: the tests the loop makes are new ones there.
            let back = if sb <= b && st.lm.is_on() {
                let mut c = edge.clone().unwrap_or_else(|| st.clone());
                c.lm.free_range(code[starts[sb]].pc, last.pc);
                Some(c)
            } else {
                None
            };
            let es = back.as_ref().or(edge.as_ref()).unwrap_or(&st);
            let join_pc = code[starts[sb]].pc;
            let changed = match &mut entry[sb] {
                None => {
                    entry[sb] = Some(es.clone());
                    true
                }
                Some(old) if visits[sb] > MAX_VISITS => {
                    let mut e2 = es.clone();
                    if lm_visits[sb] > lm_cap(head[sb]) {
                        e2.lm.widen();
                    }
                    let (a, b) = old.merge(&e2, true, None, join_pc);
                    if b {
                        lm_visits[sb] += 1;
                    }
                    a || b
                }
                Some(old) => {
                    let (sc, lm) = old.merge(es, false, head[sb].then_some(&bounds[..]), join_pc);
                    if sc {
                        visits[sb] += 1;
                        if visits[sb] > MAX_VISITS {
                            old.rng.fill(None);
                        }
                    }
                    // The lane facts have their own count: a scalar that keeps moving does not make them give up.
                    if lm {
                        lm_visits[sb] += 1;
                        if lm_visits[sb] > lm_cap(head[sb]) {
                            old.lm.widen();
                        }
                    }
                    sc || lm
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
    let mut plan = Plan { native_table_offsets: native, ..Plan::default() };
    let mut native_accesses = Vec::new();
    for b in 0..starts.len() {
        let Some(mut st) = entry[b].clone() else { continue };
        st.scc = None;
        st.gates.clear();
        st.lm.set_collect(true);
        for ins in &code[starts[b]..end(b)] {
            if let Some(reads) = &mut lane_reads {
                if ins.base_name() == Some("v_readfirstlane_b32") {
                    if let Some(range) = first_lane_range(&st, ins) {
                        reads.insert(ins.pc, range);
                    }
                }
            }
            step(&mut st, ins, &mut plan, force, true, native, native.then_some(&mut native_accesses), observer, recorder);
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
        let known = analysis_decision(recorder, i as u64, DESCRIPTOR_DWORDS.id, r.dwords.as_slice(),
            descriptor_known::<Off>, descriptor_known::<On>);
        if REPLAY {
            observer.check(DESCRIPTOR_DWORDS, i as u64, known);
        }
        if !known {
            plan.errors.push(format!("resource {i} ({:?}) has unresolvable descriptor dwords {:?}", r.kind, r.dwords));
        }
    }
    if !range_proof {
        for r in &mut plan.resources {
            r.proven_extent = None;
        }
    }
    ring_check(&mut plan);
    if native {
        backing::collect(&mut plan, native_accesses, range_proof);
    }
    (plan, probe.map(|p| p.taint_out()).unwrap_or_default())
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
fn step<const REPLAY: bool>(
    st: &mut State, ins: &Inst, plan: &mut Plan, force: &HashSet<u32>, last: bool, native: bool,
    native_accesses: Option<&mut Vec<(u32, usize, Option<u32>)>>,
    observer: &mut Observer<REPLAY, impl FnMut(Visit)>, recorder: &mut impl RecordAnalysis,
) {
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
    let extent = if last && ins.enc == Enc::Global { global_access_extent(&st.lm, ins) } else { None };
    let buffer_extent = if last && matches!(ins.enc, Enc::Mubuf | Enc::Mtbuf) { buffer_access_extent(st, ins) } else { None };
    let ring_voffset = if last && matches!(ins.enc, Enc::Mubuf | Enc::Mtbuf) && ins.buf_offen() { st.lm.reg_range(ins.buf_vaddr()) } else { None };
    if last && ins.enc == Enc::Mimg && has_slice_operand(ins.mimg_dim()) {
        let proven = mimg_slice_zero(&st.lm, ins);
        plan.slice_zero.entry(ins.pc).and_modify(|b| *b &= proven).or_insert(proven);
    }
    if st.lm.is_on() {
        // The intervals the scalar side proved for the scalar source operands of a vector instruction.
        let mut sr = [None; 3];
        if matches!(ins.enc, Enc::Vop1 | Enc::Vop2 | Enc::Vop3 | Enc::Vop3p | Enc::Vopc) {
            for (i, r) in sr.iter_mut().enumerate() {
                // (An SDWA instruction's scalar source is named by its SDWA word: `operand_code_selected`, the code `Lanes::alu_range` reads it by.)
                if let Some(op) = lanes::operand_code_selected(ins, i).map(|(op, _)| op).filter(|&op| op < crate::OP_VGPR0) {
                    *r = operand_range(st, ins, op);
                }
            }
        }
        st.lm.step(ins, &sr);
    }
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
                "s_not_b32" if matches!(src_operand(st, ins, s), Prov::Const(_)) => {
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
                    // What the result can hold, from the interval of the operand (RDNA2 ISA, SOP1).
                    let a = operand_range(st, ins, s);
                    let old = if d < 128 { st.range(d) } else { None };
                    let range = match name {
                        // D.i = the index of the lowest set bit of S0.u (-1 for zero): below the highest set bit of S0.
                        "s_ff1_i32_b32" => a.filter(|r| r.0 >= 1).map(|r| (0, 31 - r.1.leading_zeros())),
                        // D.i = the number of zero bits above the highest set bit of S0.u (-1 for zero).
                        "s_flbit_i32_b32" => a.filter(|r| r.0 >= 1).map(|r| (r.1.leading_zeros(), r.0.leading_zeros())),
                        // D.i = the number of set bits of S0.u; of clear bits.
                        "s_bcnt1_i32_b32" => Some((u32::from(a.is_some_and(|r| r.0 > 0)), a.map_or(32, |r| 32 - r.1.leading_zeros()))),
                        "s_bcnt0_i32_b32" => Some((0, 32)),
                        "s_bcnt1_i32_b64" | "s_bcnt0_i32_b64" => Some((0, 64)),
                        // D = ~S0.
                        "s_not_b32" => a.map(|(l, h)| (!h, !l)),
                        // D.u[S0.u[4:0]] = 0 on the old D: it cannot grow.
                        "s_bitset0_b32" => old.map(|(_, h)| (0, h)),
                        // D = SCC ? S0 : D.
                        "s_cmov_b32" => a.zip(old).map(|(a, o)| (a.0.min(o.0), a.1.max(o.1))),
                        _ => None,
                    };
                    st.set(d, Prov::Unknown);
                    if writes_pair(name) {
                        st.set(d + 1, Prov::Unknown);
                    } else if let Some((lo, hi)) = range {
                        st.set_range(d, lo, hi);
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
                (None, _, _) if result == Prov::Unknown => {
                    let known = ra.is_some() && rb.is_some();
                    let (al, ah) = ra.unwrap_or((0, u32::MAX));
                    let (bl, bh) = rb.unwrap_or((0, u32::MAX));
                    let up = |h: u32| if h == 0 { 0 } else { u32::MAX >> h.leading_zeros() };
                    match name {
                        "s_sub_u32" | "s_sub_i32" if known && al >= bh => Some((al - bh, ah - bl)),
                        // The shifts take the amount from S1[4:0] (RDNA2 ISA, SOP2): an amount interval inside 0..=31 gives the
                        // interval of the result.
                        "s_lshl_b32" if rb.is_some() && bh < 32 && (ah as u64) << bh <= u32::MAX as u64 => Some((al << bl, ah << bh)),
                        "s_lshr_b32" if rb.is_some() && bh < 32 => Some((al >> bh, ah >> bl)),
                        "s_ashr_i32" if known && ah < 1 << 31 && bh < 32 => Some((al >> bh, ah >> bl)),
                        "s_mul_i32" if known && (ah as u64) * (bh as u64) <= u32::MAX as u64 => Some((al * bl, ah * bh)),
                        "s_min_u32" => Some((al.min(bl), ah.min(bh))),
                        "s_max_u32" => Some((al.max(bl), ah.max(bh))),
                        // S_MIN_I32 and S_MAX_I32 where both sides are below 2^31 compare like the unsigned ones.
                        "s_min_i32" if known && ah < 1 << 31 && bh < 1 << 31 => Some((al.min(bl), ah.min(bh))),
                        "s_max_i32" if known && ah < 1 << 31 && bh < 1 << 31 => Some((al.max(bl), ah.max(bh))),
                        // D = S0 & S1 is at most either side.
                        "s_and_b32" => Some((0, ah.min(bh))),
                        // D = S0 | S1 is at least either side and below the next power of two of the larger; D = S0 ^ S1 too.
                        "s_or_b32" if known => Some((al.max(bl), up(ah.max(bh)))),
                        "s_xor_b32" if known => Some((0, up(ah.max(bh)))),
                        // D.u = (S0.u >> S1.u[4:0]) & ((1 << S1.u[22:16]) - 1).
                        "s_bfe_u32" if rb.is_some() && bl == bh => {
                            let (off, w) = (bl & 31, (bl >> 16) & 0x7F);
                            Some((0, (ah >> off).min(if w >= 32 { u32::MAX } else { (1u32 << w) - 1 })))
                        }
                        // D = SCC ? S0 : S1.
                        "s_cselect_b32" if known => Some((al.min(bl), ah.max(bh))),
                        _ => None,
                    }
                }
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
                // D.i = D.i + signext(SIMM16): the interval moves by the immediate where it stays inside 0..2^32.
                "s_addk_i32" => {
                    let r = st.range(d).and_then(|(l, h)| {
                        let k = i64::from(ins.simm16() as i16);
                        let (l, h) = (i64::from(l) + k, i64::from(h) + k);
                        (l >= 0 && h <= i64::from(u32::MAX)).then_some((l as u32, h as u32))
                    });
                    st.set(d, Prov::Unknown);
                    if let Some((l, h)) = r {
                        st.set_range(d, l, h);
                    }
                }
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
                let base = analysis_decision(recorder, u64::from(ins.pc), SCALAR_ADDRESS.id, (&*st, ins.smem_sbase()),
                    scalar_base::<Off>, scalar_base::<On>);
                if REPLAY {
                    observer.check(SCALAR_ADDRESS, u64::from(ins.pc), base.is_some());
                }
                match (base, off) {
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
                        let r = plan.resource(Resource { kind: ResKind::Global, dwords, written: false, read: true, formatted: false, atomic: false, table: None, extent, proven_extent: proven, proven_index: 0, proven_voffset: 0, proven_soffset: 0, scalar: native });
                        plan.inst_res.insert(ins.pc, (r, None));
                        if let Some(accesses) = native_accesses {
                            accesses.push((ins.pc, r, proven));
                        }
                        if n == 8 && off.is_none() {
                            // A T#-sized load at a run-time offset (the title's
                            // waterfall loops over a material's textures): an
                            // entry of a table from the base plus the immediate
                            // offset, the offset register selecting it (32
                            // bytes per entry; `table_extents`).
                            let imm = ins.smem_offset();
                            // For a native load with a negative immediate, use the original base and
                            // let the full offset select the entry. RDNA2 ISA §7.2.1 requires that sum
                            // to be nonnegative. Folding the negative immediate into a u32 bias loses it.
                            let at = if native {
                                analysis_decision(recorder, u64::from(ins.pc), IMAGE_ORIGIN.id, (bias, imm),
                                    image_origin::<Off>, image_origin::<On>)
                            } else {
                                Some(bias.wrapping_add(imm as u32))
                            };
                            if REPLAY {
                                observer.check(IMAGE_ORIGIN, u64::from(ins.pc), at.is_some());
                            }
                            let Some(at) = at else {
                                plan.errors.push(format!("{:#x}: image table origin overflows", ins.pc));
                                for k in 0..n {
                                    st.set(d + k as u16, Prov::Unknown);
                                }
                                return;
                            };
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
                // RDNA2 ISA §7.2.1: S_BUFFER_LOAD_DWORDX2 reads consecutive dwords from the V# with a
                // nonnegative immediate and an unsigned SOFFSET. Keep the V# itself with the pair.
                let pair = if native && n == 2 {
                    let imm = u32::try_from(ins.smem_offset()).ok();
                    let offset = match soff {
                        crate::OP_NULL => imm,
                        _ => match st.get(soff) {
                            Prov::Const(so) => imm.and_then(|imm| imm.checked_add(so)),
                            _ => None,
                        },
                    };
                    offset.filter(|&offset| offset <= u32::MAX - 7)
                        .filter(|_| dwords.iter().all(|p| !matches!(p, Prov::Unknown | Prov::Table(..))))
                        .map(|offset| Ptr::Buffer(Box::new(dwords.clone().try_into().unwrap()), offset & !3))
                } else {
                    None
                };
                // What the load reaches from the V#'s base: the immediate offset plus SOFFSET (null is 0, else the interval the scalar side
                // proved) plus the dwords read (RDNA2 ISA, SMEM: `ADDR = SBASE + OFFSET + SOFFSET`; the unsigned SOFFSET and the signed
                // OFFSET as for `s_load` above).
                let range = if soff == crate::OP_NULL { Some((0, 0)) } else { st.range(soff) };
                let proven = range.and_then(|r| access_extent(r, i64::from(ins.smem_offset()), i64::from(4 * n)));
                let r = plan.resource(Resource { kind: ResKind::Buffer, dwords, written: false, read: true, formatted: false, atomic: false, table: None, extent: None, proven_extent: if last { proven } else { None }, proven_index: 0, proven_voffset: 0, proven_soffset: 0, scalar: true });
                plan.inst_res.insert(ins.pc, (r, None));
                if let Some(ptr) = pair {
                    st.set(d, Prov::PtrLo(ptr.clone(), 0));
                    st.set(d + 1, Prov::PtrHi(ptr, 0));
                } else {
                    for k in 0..n {
                        st.set(d + k as u16, Prov::Table(ins.pc, k as u8));
                    }
                }
            } else {
                for k in 0..n {
                    st.set(d + k as u16, Prov::Unknown);
                }
            }
        }
        Enc::Mubuf | Enc::Mtbuf if ring_of(st, ins).is_some() => {
            if last {
                ring_access(st, ins, plan, ring_voffset);
            }
        }
        Enc::Mubuf | Enc::Mtbuf => {
            let base = ins.mem_srsrc();
            let dwords = (0..4).map(|k| st.get(base + k)).collect();
            let store = name.contains("_store") || name.contains("_atomic");
            let atomic = name.contains("_atomic");
            let formatted = name.contains("_format") || ins.enc == Enc::Mtbuf;
            // (What a MUBUF or MTBUF access reaches from the V#'s base, `buffer_access_extent`; an access it does not follow leaves it None.)
            let (proven, index, voff, soff) = buffer_extent.map_or((None, 0, 0, 0), |(bytes, index, voff, soff)| (Some(bytes), index, voff, soff));
            let r = plan.resource(Resource { kind: ResKind::Buffer, dwords, written: store, read: !store || atomic, formatted, atomic, table: None, extent: None, proven_extent: proven, proven_index: index, proven_voffset: voff, proven_soffset: soff, scalar: false });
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
                Some((pc, v)) => plan.resource(Resource { kind: ResKind::ImageTable, dwords: v, written: store, read: !store, formatted: false, atomic: false, table: Some(pc), extent: None, proven_extent: None, proven_index: 0, proven_voffset: 0, proven_soffset: 0, scalar: false }),
                None => plan.resource(Resource { kind: ResKind::Image, dwords, written: store, read: !store, formatted: false, atomic: name.starts_with("image_atomic"), table: None, extent: None, proven_extent: None, proven_index: 0, proven_voffset: 0, proven_soffset: 0, scalar: false }),
            };
            let samp = if name.starts_with("image_sample") || name.starts_with("image_gather4") || name == "image_get_lod" {
                let sb = ins.mimg_ssamp();
                let sd = (0..4).map(|k| st.get(sb + k)).collect();
                Some(plan.resource(Resource { kind: ResKind::Sampler, dwords: sd, written: false, read: false, formatted: false, atomic: false, table: None, extent: None, proven_extent: None, proven_index: 0, proven_voffset: 0, proven_soffset: 0, scalar: false }))
            } else {
                None
            };
            plan.inst_res.insert(ins.pc, (img, samp));
        }
        Enc::Vop1 if name == "v_readfirstlane_b32" => {
            let range = first_lane_range(st, ins);
            st.set(ins.vdst(), Prov::Unknown);
            if let Some((lo, hi, _)) = range {
                st.set_range(ins.vdst(), lo, hi);
            }
        }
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
                let range = if name == "v_readfirstlane_b32" { first_lane_range(st, ins) } else { None };
                st.set(ins.vdst(), Prov::Unknown);
                if let Some((lo, hi, _)) = range {
                    st.set_range(ins.vdst(), lo, hi);
                }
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
            let r = plan.resource(Resource { kind: ResKind::Global, dwords, written: store, read: !store || atomic, formatted: false, atomic, table: None, extent: None, proven_extent: extent, proven_index: 0, proven_voffset: 0, proven_soffset: 0, scalar: false });
            plan.inst_res.insert(ins.pc, (r, None));
            if let Some(accesses) = native_accesses {
                accesses.push((ins.pc, r, extent));
            }
        }
        _ => {}
    }
}

/// A pixel stage of the title screen: it samples one 2D-array image at `[x, y, slice]` twice (`image_sample ... dim:5`), the slice
/// being `v_rndne_f32 v17, v2` of an interpolated attribute (test fixture of the slice proof and of the translation of the form).
#[cfg(test)]
pub(crate) const TEXT_PS_2DA: [u32; 162] = [0xbfa00003, 0xbefc0302, 0xf4080200, 0xfa000018, 0xbf8cc07f, 0xf4080305, 0xfa0000c0, 0xf40c0004, 0xfa000050, 0xf4040504, 0xfa000044, 0xf4000604, 0xfa000038, 0xbe9a047e, 0xbefe0a7e, 0xc8080600, 0xc8280400, 0xc8240500, 0xbf8cc07f, 0x7c0700f9, 0x86869018, 0xc8090601, 0xc8290401, 0xc8250501, 0x7e224702, 0x7e1002fa, 0xff08000a, 0x7e0c02fa, 0xff080009, 0xf0800f2a, 0x0060020a, 0x00001109, 0x081010fa, 0xff08550a, 0x080c0cfa, 0xff08aa09, 0x060c0cf9, 0x26260608, 0xd541000c, 0x20520c15, 0x100c0c15, 0x0a161818, 0xbf8c3f70, 0x7c0c16f9, 0x06069205, 0x7c0c0a14, 0x87ea6a12, 0x8bea6a10, 0xbe96246a, 0xbf880004, 0x7c0900f9, 0x86860018, 0x7e1002f2, 0x0216170c, 0x8afe7e16, 0xbf880019, 0x0a1e0a14, 0xf4001a84, 0xfa00003c, 0xbf8cc07f, 0x7e1054f9, 0x0096066a, 0xf4080404, 0xfa000010, 0xbf8cc07f, 0x08180410, 0x081a0611, 0x081c0812, 0x10201ef9, 0x06062608, 0x061026f9, 0x868606f3, 0x421e20f5, 0x40400000, 0x10202110, 0x101e1f10, 0xd5410008, 0x03ca110f, 0x3e041f0c, 0x3e061f0d, 0x3e081f0e, 0xbefe0416, 0xf4041a84, 0xfa000030, 0xbf8cc07f, 0x061e146a, 0x0620126b, 0x10120cf4, 0x08161705, 0xf4001a84, 0xfa000040, 0xbf8cc07f, 0x200a0c6a, 0xf0800828, 0x0060070f, 0x7e125509, 0x101416f9, 0x06062609, 0x08120a14, 0x420a14f5, 0x40400000, 0x1014150a, 0x10140b0a, 0x10161502, 0x10181503, 0x101a1504, 0x10041508, 0xbf8c3f70, 0x7c281307, 0xbf88001e, 0x080e1307, 0xf4001a84, 0xfa00004c, 0xbf8cc07f, 0x200c0cf9, 0x0686466a, 0xf4080004, 0xfa000020, 0x7e0c5506, 0x100e0ef9, 0x06062606, 0x420c0ef5, 0x40400000, 0x100e0f07, 0x100c0d07, 0xbf8cc07f, 0xd5410005, 0x242e0c00, 0x10160c00, 0xd5410003, 0x24320c01, 0x10180c01, 0xd5410004, 0x24360c02, 0x101a0c02, 0x100c0c03, 0x3e160505, 0x3e180503, 0x3e1a0504, 0x20040d02, 0xbefe0416, 0xc8200000, 0xc81c0100, 0xc8180200, 0xc8000300, 0x100a050b, 0xc8210001, 0xc81d0101, 0x1006050c, 0xc8190201, 0x1008050d, 0xc8010301, 0x10021105, 0x10060f03, 0x10080d04, 0x10000102, 0x5e020701, 0x5e000104, 0xbefe041a, 0xf8001c0f, 0x00000001, 0xbf810000];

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
    /// Seven nested lane tests (more atoms than any small fixed set): a VGPR is 0 in every lane of the wave, then set to 1 to 7
    /// in the lanes that pass the first compare, the first two, and so on. Restoring EXEC to the lanes the wave started with, a
    /// global load at `v7 << 5` reads at most `7 * 32 + 12 + 4` bytes of its base; without the first write the lanes that
    /// failed the first compare hold nothing known and no extent is proven.
    #[test]
    fn global_load_extent_through_nested_lane_tests() {
        let extent = |init: bool| {
            // s_load_dwordx4 s[48:51], s[0:1], 0x8; [v_mov_b32 v7, 0;]
            let mut words = vec![0xf4080c00, 0xfa000008];
            if init {
                words.push(0x7e0e0280);
            }
            for k in 1..=7u32 {
                // v_cmp_ge_f32 vcc, 0, v0; s_and_saveexec_b64 s[2k:2k+1], vcc; v_mov_b32 v7, k.
                words.extend_from_slice(&[0x7c0c0080, 0xbe80246a | (2 * k) << 16, 0x7e0e0280 + k]);
            }
            // s_mov_b64 exec, s[2:3]; v_lshlrev_b32 v1, 5, v7; global_load_dword v1, v1, s48 offset:12; s_endpgm.
            words.extend_from_slice(&[0xbefe0402, 0x34020e85, 0xdc30800c, 0x01300001, 0xbf810000]);
            let code = crate::decode_program(&words).unwrap();
            let names: Vec<_> = code.iter().map(|i| i.name().unwrap()).collect();
            assert_eq!(names.iter().filter(|n| **n == "s_and_saveexec_b64").count(), 7);
            assert_eq!(&names[names.len() - 4..], ["s_mov_b64", "v_lshlrev_b32", "global_load_dword", "s_endpgm"]);
            let plan = analyze(&code, 2, 0);
            let g: Vec<_> = plan.resources.iter().filter(|r| r.kind == ResKind::Global).collect();
            assert_eq!(g.len(), 1);
            g[0].proven_extent
        };
        assert_eq!(extent(true), Some(7 * 32 + 12 + 4));
        assert_eq!(extent(false), None);
    }

    /// A compute program of the game (the 4-2 and 1-1 saves' shadow pass) reads a 16-byte table its own code holds (a V# built with
    /// `s_getpc_b64`, num_records 16, OOB_SELECT 1: no byte offset is checked) at `buffer_load_dword v0, v0, s[12:15], 0 offen`, where
    /// `v0 = 4 * v20` and a `v_cmpx_gt_u32 4, v20` runs the lanes with `v20` below 4 (RDNA 2 ISA, VOPC: `D = (S0 > S1)`, v_cmpx writes
    /// EXEC). The access reaches `4 * 3 + 4` bytes of the V#'s base: its own table, so the arena run behind the base is not what it reads.
    #[test]
    fn a_buffer_read_at_four_times_a_counter_the_program_bounds_reaches_only_what_the_bound_allows() {
        const CS: [u32; 320] = [
        0xbfa00003, 0xd7460010, 0x04010602, 0xd7460011, 0x04050603, 0xf4080500, 0xfa000000, 0xbf8cc07f,
        0xf40c010a, 0xfa000980, 0x7e0002f2, 0x7e0202f2, 0xbf8cc07f, 0xf0000108, 0x00010210, 0xbf8c3f70,
        0x7c3a0480, 0xbf880127, 0x7e080d11, 0x7e060d10, 0xf4041a8b, 0xfa000008, 0xf404008a, 0xfa0001c0,
        0xf410010a, 0xfa000040, 0x060c08f0, 0x061006f0, 0xbf8cc07f, 0xd5410005, 0x004c2502, 0xd5410004,
        0x001c0d02, 0xd5410003, 0x002c1502, 0x100e0c6b, 0x1010106a, 0xd5410006, 0x003c1d02, 0xf4041a8a,
        0xfa000918, 0xbf8cc07f, 0x1004d6f9, 0x8686066b, 0xd5410007, 0x800e0ef5, 0xd5410009, 0x800a10f4,
        0x7e280280, 0xbe98047e, 0x06100ef2, 0x060e12f3, 0x3e0a1011, 0x3e081005, 0x3e061009, 0x3e0c100d,
        0x3e0a0e10, 0x3e080e04, 0x3e060e08, 0x3e0c0e0c, 0x7e0a5505, 0x10240905, 0x10260705, 0xd5410003,
        0x81aa0d05, 0x102a0d05, 0x10322512, 0x3e322713, 0xd5410003, 0x04660703, 0x7c3c0503, 0xbf880021,
        0x7e280281, 0xf4041a8a, 0xfa000928, 0xbf8cc07f, 0x0a062a6a, 0x1004d6f9, 0x8686066b, 0xd5410003,
        0x04660703, 0x7c3c0503, 0xbf880016, 0x7e280282, 0xf4041a8a, 0xfa000938, 0xbf8cc07f, 0x0a062a6a,
        0x1004d6f9, 0x8686066b, 0xd5410003, 0x04660703, 0x7c3c0503, 0xbf88000b, 0xf4041a8a, 0xfa000948,
        0xbf8cc07f, 0x0a062a6a, 0x1004d6f9, 0x8686066b, 0xd5410003, 0x04660703, 0x7c020503, 0x022906f9,
        0x86860684, 0xbefe0418, 0x7da82884, 0xbf8800cd, 0xf4041a8a, 0xfa0006d8, 0xbf8cc07f, 0x4a02206a,
        0x4a04226b, 0xf4001a8a, 0xfa00095c, 0xbf8cc07f, 0x7e00546a, 0xf40c010a, 0xfa000ba0, 0x3608029f,
        0x360a049f, 0xf4001a8a, 0xfa00096c, 0xbf8cc07f, 0x1004006a, 0xbe90047e, 0xf0000308, 0x00010004,
        0xbf8c3f70, 0x060000f1, 0x060202f1, 0x102e0102, 0x10300302, 0x7e340317, 0x7e360318, 0x7da22880,
        0xbf880006, 0x4a002881, 0x7e000cf9, 0x00064600, 0x7e005500, 0x10342f00, 0x10363100, 0xbefe0410,
        0xf4041a80, 0xfa000010, 0xd7470000, 0x02194314, 0xd7460004, 0x03fd0d14, 0x00000820, 0xd7460008,
        0x03fd0d14, 0x00000810, 0xd746000c, 0x03fd0d14, 0x00000830, 0xd746001d, 0x03fd0914, 0x00000918,
        0x7e380d14, 0xbf8cc07f, 0xf4080235, 0xfa000150, 0xf40c000a, 0xfa0009a0, 0xdc388000, 0x00140000,
        0xdc388000, 0x04140004, 0xdc388000, 0x08140008, 0xdc388000, 0x0c14000c, 0x7e2c0280, 0xbf8c3f73,
        0x3e060515, 0xdc308000, 0x0214001d, 0xbf8c3f73, 0xd541001d, 0x041e2b06, 0xbf8c3f72, 0x3e161515,
        0xbf8c3f71, 0x3e1e1d15, 0x3e060313, 0x3e3a0b13, 0x3e161313, 0x3e1e1b13, 0x3e060112, 0x3e3a0912,
        0x3e161112, 0x3e1e1912, 0x7e0c5503, 0xd5410003, 0x846e3b06, 0xd5410004, 0x846a1706, 0x100a1f06,
        0x3e360d1d, 0x3e340d0b, 0xbf8cc07f, 0xf0bc012a, 0x00400305, 0x001c0304, 0xf0bc012a, 0x00400005,
        0x001c1b1a, 0xbf8c3f70, 0x063400f9, 0x0606c603, 0x7c280515, 0xbf880019, 0x16002884, 0xbe8e0390,
        0xbe8f03ff, 0x10005004, 0xbe8c1f00, 0x800c0cff, 0x00000194, 0x820d0d80, 0xd7460001, 0x03fd0914,
        0x0000091c, 0xe0301000, 0x80030000, 0x08042b02, 0xdc308000, 0x01140001, 0x3e320502, 0x7e046719,
        0xbf8c3f71, 0x06040500, 0x7e005500, 0xbf8c3f70, 0x08020302, 0x102c02f9, 0x06062600, 0xbefe0410,
        0xbeea0410, 0x4a002881, 0x7e3202f2, 0x7e02031a, 0x7c222c80, 0x7da80084, 0xbf88003d, 0xd747000c,
        0x02194514, 0xd7460001, 0x03fd0d14, 0x00000860, 0xd7460004, 0x03fd0d14, 0x00000850, 0xd7460008,
        0x03fd0d14, 0x00000870, 0x4a282882, 0x7e3e0d00, 0x7e320280, 0xdc388000, 0x0c14000c, 0xdc388000,
        0x00140001, 0xdc388000, 0x04140004, 0xdc388000, 0x08140008, 0x7e280cf9, 0x00064614, 0x7e385514,
        0x1028311c, 0x102e2f1c, 0xbf8c3f73, 0x3e1e1d15, 0xbf8c3f72, 0xd5410002, 0x040e2b02, 0xbf8c3f71,
        0x3e0e0d15, 0xbf8c3f70, 0x3e161515, 0x3e1e1b13, 0xd5410001, 0x040a2701, 0x3e0e0b13, 0x3e161313,
        0x3e1e1912, 0x3e020112, 0x3e0e0912, 0x3e161112, 0x7e0a550f, 0xd541001e, 0x84520305, 0xd541001d,
        0x845e0f05, 0x10381705, 0x3e280b01, 0x3e2e0b07, 0xf0bc0128, 0x0040001c, 0xf0bc012a, 0x0040011c,
        0x001f1417, 0xbf8c3f70, 0x060202f9, 0x0606c600, 0xbefe046a, 0x08003501, 0x10023316, 0xd5410000,
        0x046a0116, 0xbefe04c1, 0xf40c000b, 0xfa000030, 0xbf8cc07f, 0xf0200308, 0x00000010, 0xbf810000,
        ];
        let code = crate::decode_program(&CS).unwrap();
        let plan = analyze(&code, 2, 0);
        let b: Vec<_> = plan.resources.iter().filter(|r| r.kind == ResKind::Buffer && r.dwords.get(3) == Some(&Prov::Const(0x1000_5004))).collect();
        assert_eq!(b.len(), 1, "{:?}", plan.resources);
        assert_eq!(b[0].proven_extent, Some(16));
        // The old core's extent is not touched.
        assert_eq!(b[0].extent, None);
    }

    /// What a MUBUF or MTBUF access reaches from the V#'s base: the instruction offset, SOFFSET, the VGPR offset and, with IDXEN, the
    /// VGPR index (times the V#'s stride: `proven_index`) the lane facts bound, plus the bytes the access moves (RDNA 2 ISA 8.1.5, Buffer
    /// Addressing, Table 30). A VGPR nothing bounds proves nothing: the old refusals stand. A formatted MUBUF access moves at most 16 bytes
    /// (an element of any buffer data format), an MTBUF one the element of its own format, an atomic its 4 (or 8) byte operand.
    #[test]
    fn a_mubuf_access_reaches_its_offsets_and_the_bytes_it_moves() {
        // s_load_dwordx4 s[4:7], s[0:1], 0x0; s_waitcnt; [v_and_b32 v0, 15, v0;] [v_and_b32 v1, 7, v1;] <mubuf>; s_endpgm.
        let reach = |and: &[u32], w0: u32, w1: u32| {
            let mut words = vec![0xf4080100, 0xfa000000, 0xbf8cc07f];
            words.extend_from_slice(and);
            words.extend_from_slice(&[w0, w1, 0xbf810000]);
            let code = crate::decode_program(&words).unwrap();
            let plan = analyze(&code, 2, 0);
            let b: Vec<_> = plan.resources.iter().filter(|r| r.kind == ResKind::Buffer).collect();
            assert_eq!(b.len(), 1, "{:?}", plan.resources);
            (b[0].proven_extent, b[0].proven_index)
        };
        const AND0: u32 = 0x3600008f;
        const AND1: u32 = 0x36020287;
        // buffer_load_dword v1, v0, s[4:7], 0 offset:8 (no OFFEN), SOFFSET 0 or the inline constant 4.
        assert_eq!(reach(&[], 0xe0300008, 0x80010100), (Some(12), 0));
        assert_eq!(reach(&[], 0xe0300008, 0x84010100), (Some(16), 0));
        // buffer_load_dwordx4 and buffer_load_ubyte move 16 and 1 bytes.
        assert_eq!(reach(&[], 0xe0380008, 0x80010100), (Some(24), 0));
        assert_eq!(reach(&[], 0xe0200008, 0x80010100), (Some(9), 0));
        // buffer_store_dword v1, ... offset:8 reaches the same.
        assert_eq!(reach(&[], 0xe0700008, 0x80010100), (Some(12), 0));
        // OFFEN with a VGPR no code bounds: nothing is proven. With `v_and_b32 v0, 15, v0` first the offset is 0 to 15.
        assert_eq!(reach(&[], 0xe0301008, 0x80010100), (None, 0));
        assert_eq!(reach(&[AND0], 0xe0301008, 0x80010100), (Some(15 + 8 + 4), 0));
        // IDXEN: the index (v0 below 16) is scaled by the V#'s stride, which the program does not state: it is `proven_index`, the bytes past it
        // the offset and the 4 moved. An index nothing bounds proves nothing.
        assert_eq!(reach(&[AND0], 0xe0302008, 0x80010100), (Some(8 + 4), 15));
        assert_eq!(reach(&[], 0xe0302008, 0x80010100), (None, 0));
        // IDXEN with OFFEN: the index is v0 and the offset v1 (Table 30); both must be bounded.
        assert_eq!(reach(&[AND0, AND1], 0xe0303008, 0x80010100), (Some(7 + 8 + 4), 15));
        assert_eq!(reach(&[AND0], 0xe0303008, 0x80010100), (None, 0));
        // buffer_load_format_x moves one element of the V#'s format: at most 16 bytes. Its D16 form and the store likewise.
        assert_eq!(reach(&[], 0xe0000008, 0x80010100), (Some(8 + 16), 0));
        assert_eq!(reach(&[AND0], 0xe0002008, 0x80010100), (Some(8 + 16), 15));
        // buffer_atomic_add (4 bytes) and buffer_atomic_add_x2 (8): one memory operand.
        assert_eq!(reach(&[], 0xe0c80008, 0x80010100), (Some(8 + 4), 0));
        assert_eq!(reach(&[], 0xe1480008, 0x80010100), (Some(8 + 8), 0));
        assert_eq!(reach(&[AND0], 0xe0c82008, 0x80010100), (Some(8 + 4), 15));
        // tbuffer_load_format_x with the format 56 in the instruction (8_8_8_8: 4 bytes): the element of its own format.
        assert_eq!(reach(&[], 0xe9c00008, 0x80010100), (Some(8 + 4), 0));
        assert_eq!(reach(&[AND0], 0xe9c02008, 0x80010100), (Some(8 + 4), 15));
        // The LDS form moves its data to LDS: no reach is claimed.
        assert_eq!(reach(&[], 0xe0310008, 0x80010100), (None, 0));
    }

    /// The first lane of a `v_readfirstlane_b32` holds a value the register holds in some lane that runs it, so where EXEC is the mask the wave
    /// started with the SGPR it writes holds a value in the register's interval (RDNA 2 ISA, VOP1: "Lane# = FindFirst1fromLSB(exec) (Lane# =
    /// 0 if exec is zero)"). A program of the game (the shadow cascade pass of the 4-2 and 1-1 saves) selects a cascade index 0 to 4 per lane,
    /// reads it with `v_readfirstlane_b32` and offsets an `s_buffer_load_dword` of a 16-byte table its own code holds by four times it:
    /// the load reaches `4 * 4 + 4` bytes of the V#'s base.
    #[test]
    fn a_scalar_buffer_load_at_four_times_a_first_lane_index_the_program_bounds_reaches_only_what_the_bound_allows() {
        const CS: [u32; 195] = [
        0xbfa00003, 0x7e060280, 0xf4080700, 0xfa000000, 0xbf8cc07f, 0xf408060f, 0xfa000050, 0xbf8cc07f,
        0xe03c0000, 0x80060000, 0xf40c010e, 0xfa0001e0, 0xf408030e, 0xfa000200, 0xf4041a8e, 0xfa000918,
        0xbf8cc07f, 0x1008d6f9, 0x8686066b, 0xbf8c3f70, 0xd5410006, 0x001e0406, 0xd5410005, 0x002c1502,
        0xd5410007, 0x003c1d02, 0x3e0c0205, 0xd5410002, 0x04141301, 0x3e0e020d, 0xd5410001, 0x041a0004,
        0x3e040008, 0xd5410000, 0x041e000c, 0x100a0301, 0x0a0c006a, 0x3e0a0502, 0xd5410006, 0x04160d06,
        0x7c020906, 0xbf870021, 0x7e060281, 0xf4041a8e, 0xfa000928, 0xbf8cc07f, 0x0a0c006a, 0x1008d6f9,
        0x8686066b, 0xd5410006, 0x04160d06, 0x7c020906, 0xbf870016, 0x7e060282, 0xf4041a8e, 0xfa000938,
        0xbf8cc07f, 0x0a0c006a, 0x1008d6f9, 0x8686066b, 0xd5410006, 0x04160d06, 0x7c020906, 0xbf87000b,
        0xf4041a8e, 0xfa000948, 0xbf8cc07f, 0x0a08006a, 0x1006d6f9, 0x8686066b, 0xd5410004, 0x04160904,
        0x7c020704, 0x020706f9, 0x86860684, 0x7d880684, 0x7e0c02f2, 0xbf860072, 0x7e3c0503, 0x7e0c0d03,
        0x7e080280, 0xf4041a80, 0xfa000010, 0xbf8cc07f, 0xf4080835, 0xfa000150, 0x8f6a861e, 0xf40c040e,
        0xfa0009a0, 0xf410000e, 0xd4000810, 0xbf8cc07f, 0xd5410008, 0x003e000e, 0xd5410009, 0x002e000a,
        0xd541000a, 0x000e0002, 0xd5410007, 0x001e0006, 0x98ebff1e, 0x00000918, 0x3e10040d, 0x3e120409,
        0x3e140401, 0x3e0e0405, 0xf400078e, 0xd6000000, 0x3e10020c, 0x3e120208, 0x3e140200, 0x3e0e0204,
        0xbf8cc07f, 0x7c02001e, 0x7e105508, 0x10121308, 0x10141508, 0x100e0f08, 0xf0bc012a, 0x01040609,
        0x0006070a, 0xbf860018, 0x0808001e, 0x7ed60503, 0xbe801f00, 0x800000ff, 0x0000011c, 0x82010180,
        0xbe820390, 0xbe8303ff, 0x10005004, 0x3e0a0904, 0x936a846b, 0x98ebff6b, 0x0000091c, 0xf4201a80,
        0xd4000000, 0xf4001ace, 0xd6000000, 0x7e0a6705, 0xbf8cc07f, 0x7e08546a, 0x060a0a6a, 0x0a0a0a6b,
        0x10080af9, 0x06062604, 0x4a0a0681, 0x7c0208f9, 0x06868080, 0x7e040503, 0xbf8c3f70, 0x7e060306,
        0x7d880a84, 0x8f0c8602, 0x87ea006a, 0xbf860021, 0x7e160d05, 0xf408000e, 0x18000880, 0xbf8cc07f,
        0xd5410009, 0x000e0002, 0xf408010e, 0x18000870, 0xf408020e, 0x18000850, 0xf408030e, 0x18000860,
        0xbf8cc07f, 0xd541000a, 0x001e0006, 0xd5410003, 0x002e000a, 0xd5410007, 0x003e000e, 0x3e120401,
        0x3e140405, 0x3e060409, 0x3e0e040d, 0x3e120200, 0x3e140204, 0x3e060208, 0x3e0e020c, 0x7e045509,
        0x10101502, 0x10120702, 0x10140f02, 0xf0bc0128, 0x01040308, 0xbf8c3f70, 0x08000d03, 0x3e0c0900,
        0xe070000c, 0x80060600, 0xbf810000,
        ];
        let code = crate::decode_program(&CS).unwrap();
        let plan = analyze(&code, 2, 0);
        let b: Vec<_> = plan.resources.iter().filter(|r| r.kind == ResKind::Buffer && r.dwords.get(2) == Some(&Prov::Const(16)) && r.dwords.get(3) == Some(&Prov::Const(0x1000_5004))).collect();
        assert_eq!(b.len(), 1, "{:?}", plan.resources);
        assert_eq!(b[0].proven_extent, Some(20));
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

    /// A pixel stage of the title screen that samples one 2D-array image at `[x, y, slice]` twice (`image_sample ... dim:5`),
    /// the slice being `v_rndne_f32 v17, v2` of an interpolated attribute. The code proves nothing of that slice. With the
    /// `v_rndne_f32` replaced by `v_mov_b32 v17, 0` the slice is 0 in every lane at both samples, and a move of 1.0 is not 0.
    #[test]
    fn a_2d_array_slice_is_proven_zero_only_when_the_code_makes_it_zero() {
        let slices = |patch: Option<u32>| {
            let mut words = TEXT_PS_2DA.to_vec();
            let at = words.iter().position(|&w| w == 0x7e224702).unwrap();
            if let Some(w) = patch {
                words[at] = w;
            }
            let code = crate::decode_program(&words).unwrap();
            let plan = analyze(&code, 2, 0);
            let mut v: Vec<_> = plan.slice_zero.iter().map(|(&pc, &z)| (pc, z)).collect();
            v.sort();
            v
        };
        assert_eq!(slices(None), vec![(0x74, false), (0x174, false)]);
        // v_mov_b32 v17, 0 (VOP1: src0 0x80 is the inline constant 0).
        assert_eq!(slices(Some(0x7e220280)), vec![(0x74, true), (0x174, true)]);
        // v_mov_b32 v17, 1.0 (src0 0xf2).
        assert_eq!(slices(Some(0x7e2202f2)), vec![(0x74, false), (0x174, false)]);
    }

    /// The slice of an arrayed image instruction is the component of the address its DIM puts it in (RDNA 2 ISA, Table 42 and 43: 1D array `x, slice`,
    /// 2D array `x, y, slice`, multisampled 2D array `x, y, slice, fragid`), and is proven 0 where the code makes that register 0, for DIM 4, 5 and 7 alike.
    /// The first sample of the title-screen stage (`TEXT_PS_2DA`, pc 0x74) names its addresses in the non-sequential form: v10, then v9 (component 1),
    /// then v17 (component 2); the test's swapped word names v10, v17, v9. Every other DIM has no slice operand, and 16-bit addresses are not proven.
    #[test]
    fn an_arrayed_slice_is_proven_zero_at_the_component_its_dim_puts_it_in() {
        // (dim, the address word of the non-sequential form: [component 1, component 2], v_mov of the slice source v17, A16) -> the proof of pc 0x74.
        let proof = |dim: u32, nsa: u32, mov: u32, a16: bool| {
            let mut words = TEXT_PS_2DA.to_vec();
            let at = words.iter().position(|&w| w == 0x7e224702).unwrap();
            words[at] = mov;
            let m = words.iter().position(|&w| w == 0xf0800f2a).unwrap();
            words[m] = (words[m] & !(7 << 3)) | (dim << 3);
            words[m + 2] = nsa;
            if a16 {
                words[m + 1] |= 1 << 30;
            }
            let code = crate::decode_program(&words).unwrap();
            plan_slice(&code, 0x74)
        };
        fn plan_slice(code: &[Inst], pc: u32) -> Option<bool> {
            analyze(code, 2, 0).slice_zero.get(&pc).copied()
        }
        const ZERO: u32 = 0x7e220280; // v_mov_b32 v17, 0
        const ONE: u32 = 0x7e2202f2; // v_mov_b32 v17, 1.0
        const ORIGINAL: u32 = 0x00001109; // component 1 is v9, component 2 is v17
        const SWAPPED: u32 = 0x00000911; // component 1 is v17, component 2 is v9
        // Component 2 (DIM 5, as before, and DIM 7): v17 is 0, so the slice is 0; with the components swapped it is v9, which nothing proves.
        for dim in [5, 7] {
            assert_eq!(proof(dim, ORIGINAL, ZERO, false), Some(true), "DIM {dim}");
            assert_eq!(proof(dim, ORIGINAL, ONE, false), Some(false), "DIM {dim}: 1.0 is not 0");
            assert_eq!(proof(dim, SWAPPED, ZERO, false), Some(false), "DIM {dim}: the slice is component 2 (v9)");
            assert_eq!(proof(dim, ORIGINAL, ZERO, true), Some(false), "DIM {dim}: 16-bit addresses are not proven");
        }
        // Component 1 (DIM 4): the swapped word puts v17 there; the original puts v9 there.
        assert_eq!(proof(4, SWAPPED, ZERO, false), Some(true));
        assert_eq!(proof(4, SWAPPED, ONE, false), Some(false), "DIM 4: 1.0 is not 0");
        assert_eq!(proof(4, ORIGINAL, ZERO, false), Some(false), "DIM 4: the slice is component 1 (v9)");
        assert_eq!(proof(4, SWAPPED, ZERO, true), Some(false), "DIM 4: 16-bit addresses are not proven");
        // The other DIM values have no slice operand: no row.
        for dim in [0, 1, 2, 3, 6] {
            assert_eq!(proof(dim, ORIGINAL, ZERO, false), None, "DIM {dim}");
        }
        // The helpers say the same.
        assert_eq!([0, 1, 2, 3, 4, 5, 6, 7].map(has_slice_operand), [false, false, false, false, true, true, false, true]);
        assert_eq!([0, 1, 2, 3, 4, 5, 6, 7].map(slice_component), [None, None, None, None, Some(1), Some(2), None, Some(2)]);
    }

    // ---- Coverage round R3: the proof limits of the scalar and range analysis, each named value with its test ----

    /// Opcode of `name` in an instruction table (the tables list `name/alias` for a few).
    fn tab_op(t: &[(u16, &str)], name: &str) -> u32 {
        t.iter().find(|(_, x)| x.split('/').next() == Some(name)).unwrap_or_else(|| panic!("{name}")).0 as u32
    }

    /// `global_load_dword v1, v1, s48 offset:12` (RDNA 2 ISA 13.8.1: SEG 2 = global, SADDR s48, OFFSET 12) after `s_load_dwordx4 s[48:51],
    /// s[0:1], 0x8`: the proven extent of the one global base, the instruction `load` after `body`.
    fn global_reach(body: &[u32], load: [u32; 2]) -> Option<u32> {
        let mut words = vec![0xf408_0c00, 0xfa00_0008];
        words.extend_from_slice(body);
        words.extend_from_slice(&load);
        words.push(0xbf81_0000);
        let code = crate::decode_program(&words).unwrap();
        assert!(code.iter().any(|i| i.enc == Enc::Global), "{:?}", code.iter().map(|i| i.name()).collect::<Vec<_>>());
        let plan = analyze(&code, 2, 0);
        let g: Vec<_> = plan.resources.iter().filter(|r| r.kind == ResKind::Global && r.dwords.len() == 2).collect();
        assert_eq!(g.len(), 1, "{:?}", plan.resources);
        g[0].proven_extent
    }

    const GLOBAL_LOAD: [u32; 2] = [0xdc30_800c, 0x0130_0001];
    /// `v_mov_b32 v1, 0` and `v_mov_b32 v1, 4`: the address VGPR holds a constant in every lane.
    fn v1_is(inline: u32) -> u32 {
        0x7e00_0000 | 1 << 17 | tab_op(crate::tables::VOP1, "v_mov_b32") << 9 | (128 + inline)
    }

    /// Row proof-0016: a `global_*` access reaches the bytes its opcode moves past `VGPR + OFFSET` (RDNA 2 ISA 12.18.3, Table 51: byte, short,
    /// dword, dwordx2, dwordx3, dwordx4); the LDS bit (the data goes to LDS), the ADDTID forms (a hardware thread id is the address) and SADDR
    /// = exec_hi give no reach (`None`); SADDR = NULL has no SGPR base at all, so the access is no global base.
    #[test]
    fn a_global_access_reaches_what_its_opcode_and_fields_prove_and_no_more() {
        use crate::tables::GLOBAL;
        // v1 = 0, offset 12, 4 bytes.
        assert_eq!(global_reach(&[v1_is(0)], GLOBAL_LOAD), Some(16));
        // global_load_ubyte: 1 byte; global_load_dwordx4: 16 bytes.
        let with_op = |name: &str| [0xdc00_800c | tab_op(GLOBAL, name) << 18, GLOBAL_LOAD[1]];
        assert_eq!(global_reach(&[v1_is(0)], with_op("global_load_ubyte")), Some(13));
        assert_eq!(global_reach(&[v1_is(0)], with_op("global_load_dwordx4")), Some(28));
        // An address VGPR no code bounds proves nothing.
        assert_eq!(global_reach(&[], GLOBAL_LOAD), None);
        // The LDS bit (13), the ADDTID form, SADDR = exec_hi (0x7f): no reach.
        assert_eq!(global_reach(&[v1_is(0)], [GLOBAL_LOAD[0] | 1 << 13, GLOBAL_LOAD[1]]), None);
        assert_eq!(global_reach(&[v1_is(0)], with_op("global_load_dword_addtid")), None);
        assert_eq!(global_reach(&[v1_is(0)], [GLOBAL_LOAD[0], 0x017f_0001]), None);
        // SADDR = NULL (0x7d): the address is a 64-bit VGPR pair, not a base the SGPRs name: no global base resource at all.
        let words = [0xf408_0c00, 0xfa00_0008, v1_is(0), GLOBAL_LOAD[0], 0x017d_0001, 0xbf81_0000];
        let code = crate::decode_program(&words).unwrap();
        let plan = analyze(&code, 2, 0);
        assert!(plan.resources.iter().all(|r| r.kind != ResKind::Global), "{:?}", plan.resources);
    }

    /// Row proof-0017: the lowest address a lane can reach is `lowest VGPR + signed OFFSET` (the 12-bit global OFFSET is signed, ISA 13.8.1);
    /// below the base there is no extent from the base to prove. Row proof-0015 (global form): a high end past 2^32 is not claimed to wrap.
    #[test]
    fn a_global_access_below_its_base_or_past_32_bits_proves_no_extent() {
        // offset:-4 (12 bits, 0xffc) at v1 = 0: the lowest address is -4. At v1 = 4 it is 0 and the access reaches 4 bytes of the base.
        let minus4 = [GLOBAL_LOAD[0] & !0xfff | 0xffc, GLOBAL_LOAD[1]];
        assert_eq!(global_reach(&[v1_is(0)], minus4), None);
        assert_eq!(global_reach(&[v1_is(4)], minus4), Some(4));
        // v_mov_b32 v1, -16 (0xfffffff0): offset 0, 4 bytes ends at 0xfffffff4 (fits); offset 12 ends at 2^32 (does not).
        let neg16 = 0x7e00_0000 | 1 << 17 | tab_op(crate::tables::VOP1, "v_mov_b32") << 9 | 0xd0;
        assert_eq!(global_reach(&[neg16], [GLOBAL_LOAD[0] & !0xfff, GLOBAL_LOAD[1]]), Some(0xffff_fff4));
        assert_eq!(global_reach(&[neg16], GLOBAL_LOAD), None);
    }

    /// The reach of a buffer access `w0 w1` of V# s[4:7] (read through `s_load_dwordx4`) after `body`: Some(bytes), as in
    /// `a_mubuf_access_reaches_its_offsets_and_the_bytes_it_moves`.
    fn buffer_reach(body: &[u32], w0: u32, w1: u32) -> Option<u32> {
        let mut words = vec![0xf408_0100, 0xfa00_0000, 0xbf8c_c07f];
        words.extend_from_slice(body);
        words.extend_from_slice(&[w0, w1, 0xbf81_0000]);
        let code = crate::decode_program(&words).unwrap();
        let plan = analyze(&code, 2, 0);
        let b: Vec<_> = plan.resources.iter().filter(|r| r.kind == ResKind::Buffer).collect();
        assert_eq!(b.len(), 1, "{:?}", plan.resources);
        b[0].proven_extent
    }

    /// Row proof-0014 (SOFFSET an SGPR with no interval) and row proof-0015 (buffer form: the sum passes 2^32): neither is claimed.
    #[test]
    fn a_buffer_access_with_an_unproven_soffset_or_a_sum_past_32_bits_proves_no_extent() {
        // buffer_load_dword v1, v0, s[4:7], s8 offset:8: s8 is no user data and nothing set it.
        assert_eq!(buffer_reach(&[], 0xe030_0008, 0x0801_0100), None);
        // After s_mov_b32 s8, 4 the same access reaches 4 + 8 + 4 bytes.
        let (set, load) = ([0xbe88_0384], (0xe030_0008, 0x0801_0100));
        assert_eq!(buffer_reach(&set, load.0, load.1), Some(16));
        // v_mov_b32 v0, -16; buffer_load_dword v1, v0, s[4:7], 0 offen offset:N: N = 8 ends at 0xfffffffc, N = 20 at 2^32 + 8.
        let neg16 = 0x7e00_0000 | tab_op(crate::tables::VOP1, "v_mov_b32") << 9 | 0xd0;
        assert_eq!(buffer_reach(&[neg16], 0xe030_1008, 0x8001_0100), Some(0xffff_fffc));
        assert_eq!(buffer_reach(&[neg16], 0xe030_1014, 0x8001_0100), None);
    }

    /// The plan errors of a program that builds the V# s[4:7] = {0, 0, `s6`, 0x10005004} with `s6` set by `set` (two words or one) and then
    /// reads a buffer through it after a branch on s20 that skips the second setting of s6.
    fn built_buffer_errors(first: u32, second: u32) -> Vec<String> {
        // s_mov_b32 s4, 0; s_mov_b32 s5, 0; s6 = first; s_mov_b32 s7, <lit>; s_cmp_eq_u32 s20, 0; s_cbranch_scc1 +1; s6 = second;
        // buffer_load_dword v1, v0, s[4:7], 0 offen; s_endpgm.
        let words = [0xbe84_0380, 0xbe85_0380, first, 0xbe87_03ff, 0x1000_5004, 0xbf06_8014, 0xbf85_0001, second, 0xe030_1000, 0x8001_0100, 0xbf81_0000];
        let code = crate::decode_program(&words).unwrap();
        let names: Vec<_> = code.iter().map(|i| i.name().unwrap_or("")).collect();
        assert_eq!((names[4], names[5], names[7], names[8]), ("s_cmp_eq_u32", "s_cbranch_scc1", "buffer_load_dword", "s_endpgm"), "{names:?}");
        analyze(&code, 2, 0).errors
    }

    /// Row proof-0003: a descriptor dword two paths set differently is `Unknown` where they join, and the resource that reads it is the named plan
    /// error `has unresolvable descriptor dwords`; the same two paths setting it alike resolve.
    #[test]
    fn a_descriptor_dword_two_paths_set_differently_is_unresolvable_where_they_join() {
        // s_mov_b32 s6, 16 / s_mov_b32 s6, 32 (inline 160) against s_mov_b32 s6, 16 twice.
        let (s16, s32) = (0xbe86_0390, 0xbe86_03a0);
        let e = built_buffer_errors(s16, s32);
        assert!(e.iter().any(|m| m.contains("unresolvable descriptor dwords")), "{e:?}");
        assert_eq!(built_buffer_errors(s16, s16), Vec::<String>::new());
    }

    /// Row proof-0025: SALU constant folding follows the listed ops (`s_add_u32` with 0 keeps 16); any other op (here `s_min_u32 s6, s6, 32`, whose
    /// result is 16) leaves its destination `Unknown`, so the descriptor it builds is unresolvable by name.
    #[test]
    fn a_salu_op_outside_the_folded_set_leaves_its_result_unknown() {
        use crate::tables::SOP2;
        let sop2 = |name: &str, d: u32, s0: u32, s1: u32| 0x8000_0000 | tab_op(SOP2, name) << 23 | d << 16 | s1 << 8 | s0;
        // s_add_u32 s6, s6, 0 is folded; s_min_u32 s6, s6, 32 is not.
        let folded = built_buffer_errors(0xbe86_0390, sop2("s_add_u32", 6, 6, 128));
        assert_eq!(folded, Vec::<String>::new());
        let min = built_buffer_errors(0xbe86_0390, sop2("s_min_u32", 6, 6, 128 + 32));
        assert!(min.iter().any(|m| m.contains("unresolvable descriptor dwords")), "{min:?}");
    }

    /// Row proof-0024: a counter that moves up to a compare constant by one a visit is given up after more than 8 changes of the loop head's entry
    /// (`MAX_VISITS`): the same counted loop proves its 816 bytes when the program holds no other small constants, and no extent when it holds twenty
    /// (each one a stop the interval steps through, one visit each).
    #[test]
    fn a_loop_counter_that_changes_its_entry_more_than_eight_times_is_given_up() {
        let loop_words = [0xBE9A0380, 0xBF04B11A, 0xBF840005, 0x98EAA01A, 0xF4080400, 0xD4000000, 0x811A811A, 0xBF82FFF9, 0xBF810000];
        let extent = |dummies: u32| {
            // s_cmp_eq_u32 s20, k: SOPC op 6; the constants 1 to 20 are compare constants of the program (`bounds`).
            let mut words: Vec<u32> = (1..=dummies).map(|k| 0xbf06_0000 | (128 + k) << 8 | 0x14).collect();
            words.extend_from_slice(&loop_words);
            let code = crate::decode_program(&words).unwrap();
            let plan = analyze(&code, 2, 0);
            let g: Vec<_> = plan.resources.iter().filter(|r| r.kind == ResKind::Global).collect();
            assert_eq!(g.len(), 1);
            g[0].proven_extent
        };
        assert_eq!(extent(0), Some(816));
        assert_eq!(extent(20), None);
    }

    /// Row proof-0023: one instruction the range proof cannot follow (`s_memrealtime` writes SGPRs outside the scalar-load transfer, a branch whose
    /// target is outside the code can skip a comparison) drops every range fact of the program: the same global load that proves 16 bytes proves none.
    #[test]
    fn an_instruction_the_range_proof_cannot_follow_drops_every_proven_extent() {
        let extent = |before: &[u32]| {
            let mut words = vec![0xf408_0c00, 0xfa00_0008];
            words.extend_from_slice(before);
            words.extend_from_slice(&[v1_is(0), GLOBAL_LOAD[0], GLOBAL_LOAD[1], 0xbf81_0000]);
            let code = crate::decode_program(&words).unwrap();
            let plan = analyze(&code, 2, 0);
            let g: Vec<_> = plan.resources.iter().filter(|r| r.kind == ResKind::Global && r.dwords.len() == 2).collect();
            assert_eq!(g.len(), 1);
            g[0].proven_extent
        };
        assert_eq!(extent(&[]), Some(16));
        // s_memrealtime s[8:9] (SMEM op 0x25; second word SOFFSET null).
        let rt = 0xf400_0000 | tab_op(crate::tables::SMEM, "s_memrealtime") << 18 | 8 << 6;
        assert_eq!(extent(&[rt, 0xfa00_0000]), None);
        // s_cbranch_scc1 100 (0xbf850064): a branch whose target is outside the code (the load stays reachable by the fall-through).
        assert_eq!(extent(&[0xbf85_0064]), None);
    }

    /// Row proof-0010: a scalar load at a run-time offset no interval bounds (a register compared to a register) keeps no proven extent
    /// (`scalar_loop_bounded_by_a_register_proves_no_extent`), and the same loop bounded by a constant does
    /// (`scalar_loop_counter_bounds_the_offset_of_an_s_load`); this one adds the s_buffer_load form, whose offset register holds a value from nowhere.
    #[test]
    fn a_scalar_buffer_load_at_an_offset_nothing_bounds_proves_no_extent() {
        // s_buffer_load_dword s8, s[4:7], s9 (SOFFSET register s9, nothing set it); the V# is s[4:7] = {0,0,16,0x10005004}.
        let sbl = |soff: u32| {
            let words = [0xbe84_0380, 0xbe85_0380, 0xbe86_0390, 0xbe87_03ff, 0x1000_5004, 0xf420_0202, soff << 25, 0xbf81_0000];
            let code = crate::decode_program(&words).unwrap();
            assert_eq!(code[4].base_name(), Some("s_buffer_load_dword"));
            let plan = analyze(&code, 2, 0);
            let b: Vec<_> = plan.resources.iter().filter(|r| r.kind == ResKind::Buffer).collect();
            assert_eq!(b.len(), 1, "{:?}", plan.resources);
            b[0].proven_extent
        };
        // SOFFSET s9 (unset): none. SOFFSET null (0x7d): offset 0, 4 bytes.
        assert_eq!(sbl(9), None);
        assert_eq!(sbl(0x7d), Some(4));
    }

    /// The merged ES+GS wave's SGPRs 0 and 1 are the stage's user data address (RDNA 2 ISA 3.12.2, Geometry Shader (ES+GS): "GS User Data Address
    /// Low/High comes from SPI_SHADER_USER_DATA_LO/HI_GS"): the game's geometry program loads its pointer table through `s[0:1]`.
    /// `s_load_dwordx2 s[8:9], s[0:1], 0; s_load_dwordx4 s[12:15], s[8:9], 0x10; s_waitcnt; buffer_load_dword v1, v0, s[12:15]; s_endpgm`.
    const PAIR_PROGRAM: [u32; 8] = [0xf404_0200, 0xfa00_0000, 0xf408_0300 | 4, 0xfa00_0010, 0xbf8c_c07f, 0xe030_1000, 0x8003_0100, 0xbf81_0000];

    #[test]
    fn merged_wave_s0_s1_are_the_user_data_address() {
        let code = crate::decode_program(&PAIR_PROGRAM).unwrap();
        assert_eq!(code[0].name(), Some("s_load_dwordx2"));
        let plan = analyze_native(&code, 2, MERGED_USER_BASE, &Default::default());
        assert!(plan.errors.is_empty(), "{:?}", plan.errors);
        assert!(plan.user_addr);
        assert_eq!(plan.loads[0].ptr, Ptr::User(USER_ADDR));
        assert_eq!(plan.resources[0].kind, ResKind::Buffer);
        // Every user count below the pair's words seeds it; at 31 and 32 no word is free: the named error stays (the cap).
        for count in [0, 2, 21, USER_ADDR] {
            let plan = analyze_native(&code, count, MERGED_USER_BASE, &Default::default());
            assert!(plan.errors.is_empty() && plan.user_addr, "{count}: {:?}", plan.errors);
        }
        for count in [USER_ADDR + 1, USER_ADDR + 2] {
            let plan = analyze_native(&code, count, MERGED_USER_BASE, &Default::default());
            assert!(plan.errors.iter().any(|e| e.contains("s_load with unresolvable address")), "{count}: {:?}", plan.errors);
            assert!(!plan.user_addr);
        }
        // A wave that is not merged starts its user data at s0: SGPRs 0 and 1 are user words 0 and 1 there, never the pair.
        let other = analyze_native(&code, 2, 0, &Default::default());
        assert!(!other.user_addr && other.errors.is_empty(), "{:?}", other.errors);
        assert_eq!(other.loads[0].ptr, Ptr::User(0));
        let none = analyze_native(&code, 0, 0, &Default::default());
        assert!(!none.user_addr && none.errors.iter().any(|e| e.contains("s_load with unresolvable address")), "{:?}", none.errors);
        // The old core's analysis is unchanged.
        for old in [analyze(&code, 2, MERGED_USER_BASE), analyze_opts(&code, 2, MERGED_USER_BASE, false)] {
            assert!(!old.user_addr && old.errors.iter().any(|e| e.contains("s_load with unresolvable address")), "{:?}", old.errors);
        }
    }

    /// A merged wave that does not read SGPRs 0 and 1 as its address plans as it did: the loads through its own user words, and the game's pattern of
    /// writing `s[0:1]` (a compare's lane mask) and reading the new value.
    #[test]
    fn a_merged_wave_that_does_not_read_s0_s1_plans_as_before() {
        // `s_load_dwordx4 s[12:15], s[8:9], 0x10; s_waitcnt; buffer_load_dword v1, v0, s[12:15]; s_endpgm`.
        let own = [0xf408_0300 | 4, 0xfa00_0010, 0xbf8c_c07f, 0xe030_1000, 0x8003_0100, 0xbf81_0000];
        // The same with `s_mov_b64 s[0:1], 0` first and `s_mov_b64 exec, s[0:1]` before the end.
        let mut written = vec![0xbe80_0480];
        written.extend(own);
        written.splice(written.len() - 1..written.len() - 1, [0xbefe_0400]);
        for words in [own.to_vec(), written] {
            let code = crate::decode_program(&words).unwrap();
            let plan = analyze_native(&code, 2, MERGED_USER_BASE, &Default::default());
            assert!(plan.errors.is_empty(), "{:?}", plan.errors);
            assert!(!plan.user_addr);
            assert_eq!(plan.loads[0].ptr, Ptr::User(0));
            assert_eq!(plan.resources.len(), 1);
        }
    }

    #[test]
    fn actual_user_words_at_30_and_31_are_not_the_merged_wave_address() {
        // s_load_dwordx4 s[12:15], s[38:39] (merged) or s[30:31] (other), 0x10;
        // s_waitcnt; buffer_load_dword v1, v0, s[12:15]; s_endpgm.
        for (base, pair) in [(MERGED_USER_BASE, 19), (0, 15)] {
            let words = [0xf408_0300 | pair, 0xfa00_0010, 0xbf8c_c07f, 0xe030_1000, 0x8003_0100, 0xbf81_0000];
            let code = crate::decode_program(&words).unwrap();
            let plan = analyze_native(&code, 32, base, &Default::default());
            assert!(plan.errors.is_empty(), "{base}: {:?}", plan.errors);
            assert_eq!(plan.loads[0].ptr, Ptr::User(USER_ADDR));
            assert!(!plan.user_addr, "base {base}");
        }
    }
}
