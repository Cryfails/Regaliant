//! The register disposition table (round R13): what the reader does with every register write it decodes.
//!
//! A native engine keeps the register state the game wrote and applies through Vulkan only what a draw or dispatch needs. This table gives
//! every dword of the three register windows (context 0x28000.., SH 0xB000.., UCONFIG 0x30000..) exactly one disposition:
//!
//! - `Applied(round)`: a decode of that round reads the register at draw or dispatch time (the round's own decode cites the fields).
//! - `Gated(gate)`: the register only has an effect through a stage or mode another register turns on; the gate's own rule refuses an
//!   enable that has no route (`draw/vgt.rs` `STAGE_RULES` for the stage gates, the S# rule for the border colour). Writes are kept.
//! - `NoEffect(source)`: the written value does not change the drawn result, with a cited primary source.
//! - `Refused(class)`: no meaning is defined by any primary source (or the register is not command state); a write is kept in the file
//!   and named in the census with its address (`reg_unlisted_0x0B000`), never defaulted and never read as zero. This is a census name,
//!   not a draw refusal: a draw still refuses only where a decode reads the register.
//!
//! Hot path: one bit test per register write against a 3,200 byte bitmap (`ATTN_*`, built at compile time from the table). A set bit means
//! `Refused`, or a register the two public register tables describe differently (`layout`, owners G369 and G391). The cold path counts the
//! address in `Pending` (in `Regs`) when the register is `Refused`, and when the written value sets a bit or enum value only one table
//! defines (`register_layout_one_table:<address>`, a label, never a refusal and never a changed value); `fold` moves the counts into the
//! reader's `Skips` once per walked command buffer, never per write. No GPU cost and no per-draw cost.
//!
//! Sources (primary text; the generator `Range::rows` field names the coverage list rows each run came from):
//! - Mesa `src/amd/registers/gfx103.json` and `gfx10.json`: register names and fields (a name with no field list defines no meaning).
//! - Mesa `src/amd/common/ac_shadowed_regs.c`: `Gfx103ContextShadowRange`, `Gfx103UserConfigShadowRange`, `Gfx10ShShadowRange`,
//!   `Gfx10CsShShadowRange` are the registers a command buffer sets (command state); `sid.h` `SI_UCONFIG_PERF_REG_OFFSET`..`END`
//!   (0x34000..0x37FFF) is the performance counter setup range.
//! - Linux `gc_10_3_0_offset.h`: registers named only there (RLC, SDMA, CP microcode, clock gating): no public list of privileged
//!   registers exists, so they are refused, not called unused.
//! - PAL `gfx9AbiToPipelineRegisters.h` `SpiShaderPgmChksum{Gs,Hs,Ps,Vs}` and `ComputeShaderChkSum`: the checksum is put in the
//!   register only when `chipProps.gfx9.supportSpp` is set (PAL `src/core/device.h`: `supportSpp : 1; // HW supports Shader Profiling
//!   for Power`) and is 0 otherwise for the same shader binary, so the drawn result does not depend on it.
//!
//! Cost per register write: one shift and one test of a bit in a 64-bit word (measured in plan-R13.md: +0.29 ns per write, +0.113 ms per
//! frame on the 383,839 writes of 1-1, none on the GPU). With the layout label (`layout`) the bit is set for 36% of the writes of 1-1, and each of
//! those does one more load and test (`layout::trips`): see `layout.rs` for the measured cost.

pub mod layout;
mod layout_table;
mod table;
#[cfg(test)]
mod layout_tests;
#[cfg(test)]
mod rows;
#[cfg(test)]
mod tests;

use super::{CTX_BASE, CTX_DWORDS, Regs, SH_BASE, SH_DWORDS, Space, UC_BASE, UC_DWORDS};
use crate::gpu::native_frame::{NO_DETAIL, Skips};
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

/// Why a register is named and not given a meaning. The name is the census line's prefix (`reg_unlisted_0x0B000`).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Class {
    /// `CONTEXT_RESERVED_REG0/1` and `UCONFIG_RESERVED_REG0/1` (Mesa `gfx103.json` register_mappings: a name, no `type_ref`, so no field) and
    /// `SH_RESERVED_REG0/1` (Linux `gc_10_3_0_offset.h` only: `mmSH_RESERVED_REG0` 0x1c20, Mesa has no such register): the name says reserved
    /// and no source defines a field or a meaning.
    Reserved,
    /// An address with no row and no name in any saved source (Mesa gfx10.json, gfx103.json, Linux gc_10_3_0_offset.h), or a register the
    /// saves hold with no name (`UNNAMED_CTX`, `UNNAMED_SH`, `UNNAMED_UCONFIG`).
    Unlisted,
    /// Named by Mesa (`gfx10.json` and `gfx103.json` register_mappings; this includes COMPUTE_DESTINATION_EN_SE1 at 47196 = 0xB85C and
    /// _SE3 at 47208 = 0xB868, which Mesa names without fields: only the CU_EN field list is Linux's, COVERAGE rows sh-0250 and sh-0254 say
    /// "Linux-only" about the fields) but outside the GFX10.3 shadow ranges (`ac_shadowed_regs.c` `Gfx10CsShShadowRange` holds 0xB810..0xB824,
    /// 0xB82C..0xB838, 0xB848..0xB850, 0xB854, 0xB860, 0xB878, 0xB890..0xB8A4, 0xB8A8, 0xB900..0xB93C and 0xB9F4, not 0xB85C or 0xB868): not state a command buffer sets, so no
    /// draw state is derived from it.
    NotCommandState,
    /// Named only by the Linux `gc_10_3_0_offset.h` (kernel and firmware registers). No public privileged list exists: refused, not unused.
    KernelOnly,
    /// The performance counter range 0x34000..0x37FFF (Mesa `sid.h`): counter setup for the game's profiling. A native engine does not
    /// program GPU counters for the game.
    PerfCounter,
    /// Command state (inside a GFX10.3 shadow range) whose decode is not built and whose values no source defines yet:
    /// COHER_DEST_BASE and its HI registers, CP_STRMOUT_CNTL, CP_COHER_START_DELAY, GE_MIN_VTX_INDX, GE_INDX_OFFSET, VGT_NUM_INSTANCES,
    /// GE_MAX_VTX_INDX, VGT_INSTANCE_BASE_ID. Each line closes when its owning round cites a source.
    ValueUnsourced,
    /// A register index or address outside the register file: a LOAD_*_REG pair-table index past the file (detail 4 of
    /// `reg_beyond_file`) or an address outside the three windows. The SET_*, WRITE_DATA, COPY_DATA and WAIT_REG_MEM forms are named at their
    /// packets (R12, details 1 to 3).
    BeyondFile,
}

impl Class {
    pub const fn name(self) -> &'static str {
        match self {
            Class::Reserved => "reg_reserved",
            Class::Unlisted => "reg_unlisted",
            Class::NotCommandState => "reg_not_command_state",
            Class::KernelOnly => "reg_kernel_only",
            Class::PerfCounter => "reg_perf_counter",
            Class::ValueUnsourced => "reg_value_unsourced",
            Class::BeyondFile => "reg_beyond_file",
        }
    }

    /// The classes a register in a window can have (all but `BeyondFile`).
    pub const IN_FILE: [Class; 6] = [Class::Reserved, Class::Unlisted, Class::NotCommandState, Class::KernelOnly, Class::PerfCounter, Class::ValueUnsourced];
}

/// The stage or mode that gives a register an effect.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Gate {
    /// The legacy VS stage (VGT_SHADER_STAGES_EN VS_EN `VS_STAGE_REAL`/`DS`/`COPY_SHADER`, Mesa gfx103.json): PAL `gfx9PipelineChunkVsPs.cpp`
    /// `LateInit` writes the hardware VS registers only when NGG is not enabled; the engine's vertex stage is the NGG stage.
    Vs,
    /// The legacy GS stage (GS_EN with the legacy GS, not NGG), the same PAL rule.
    GsLegacy,
    /// The HS stage (HS_EN `HS_STAGE_ON`), refused by `draw/vgt.rs` `vgt_stage_unsupported:hs_en`.
    Hs,
    /// The LS stage (LS_EN `LS_STAGE_ON`), refused by `vgt_stage_unsupported:ls_en`.
    Ls,
    /// The ES stage (ES_EN `ES_STAGE_DS`/`ES_STAGE_REAL`), refused by `vgt_stage_unsupported:es_en`.
    Es,
    /// The border colour table base: read only for an S# whose BORDER_COLOR_TYPE is 3 (the S# rule of R14 refuses that value).
    BorderColor,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum NoEffect {
    /// SPI_SHADER_PGM_CHKSUM_{PS,VS,GS,HS} and COMPUTE_SHADER_CHKSUM: shader profiling for power (PAL `supportSpp`), see the module doc.
    Chksum,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Disp {
    Applied(&'static str),
    Gated(Gate),
    NoEffect(NoEffect),
    Refused(Class),
}

/// Dwords `lo..=hi` (indices in the window's file) have one disposition; `rows` names the coverage list rows the run came from.
#[derive(Clone, Copy, Debug)]
pub struct Range {
    pub lo: u16,
    pub hi: u16,
    pub disp: Disp,
    pub rows: &'static str,
}

pub const CTX_RANGES: &[Range] = table::CTX;
pub const SH_RANGES: &[Range] = table::SH;
pub const UC_RANGES: &[Range] = table::UC;

const fn build_bits<const W: usize>(ranges: &[Range]) -> [u64; W] {
    let mut out = [0u64; W];
    let mut r = 0;
    while r < ranges.len() {
        if matches!(ranges[r].disp, Disp::Refused(_)) {
            let mut i = ranges[r].lo as usize;
            while i <= ranges[r].hi as usize {
                out[i >> 6] |= 1u64 << (i & 63);
                i += 1;
            }
        }
        r += 1;
    }
    out
}

/// `refused` plus a bit for every register that has a layout entry.
const fn with_layout<const W: usize>(mut bits: [u64; W], space: Space) -> [u64; W] {
    let mut i = 0;
    while i < W * 64 {
        if layout::has_entry(space, i) {
            bits[i >> 6] |= 1u64 << (i & 63);
        }
        i += 1;
    }
    bits
}

const REFUSED_CTX_BITS: [u64; CTX_DWORDS / 64] = build_bits::<{ CTX_DWORDS / 64 }>(table::CTX);
const REFUSED_SH_BITS: [u64; SH_DWORDS / 64] = build_bits::<{ SH_DWORDS / 64 }>(table::SH);
const REFUSED_UC_BITS: [u64; UC_DWORDS / 64] = build_bits::<{ UC_DWORDS / 64 }>(table::UC);

/// One bit per dword of each file (context 1 KiB, SH 128 B, UCONFIG 2 KiB): set where the table says `Refused`.
pub static REFUSED_CTX: [u64; CTX_DWORDS / 64] = REFUSED_CTX_BITS;
pub static REFUSED_SH: [u64; SH_DWORDS / 64] = REFUSED_SH_BITS;
pub static REFUSED_UC: [u64; UC_DWORDS / 64] = REFUSED_UC_BITS;

/// The attention bitmaps: set where the table says `Refused` or the register has a layout entry (`layout`).
pub static ATTN_CTX: [u64; CTX_DWORDS / 64] = with_layout(REFUSED_CTX_BITS, Space::Ctx);
pub static ATTN_SH: [u64; SH_DWORDS / 64] = with_layout(REFUSED_SH_BITS, Space::Sh);
pub static ATTN_UC: [u64; UC_DWORDS / 64] = with_layout(REFUSED_UC_BITS, Space::Uc);

#[inline(always)]
const fn bit(bits: &[u64], index: usize) -> bool {
    // An index past the file has no bit: the write is not in the file either (the callers name that).
    index >> 6 < bits.len() && bits[index >> 6] >> (index & 63) & 1 != 0
}

/// The bitmap of a window.
#[inline(always)]
pub fn bits(space: Space) -> &'static [u64] {
    match space {
        Space::Ctx => &ATTN_CTX,
        Space::Sh => &ATTN_SH,
        Space::Uc => &ATTN_UC,
    }
}

/// The refused-only bitmap of a window.
#[inline(always)]
pub fn refused_bits(space: Space) -> &'static [u64] {
    match space {
        Space::Ctx => &REFUSED_CTX,
        Space::Sh => &REFUSED_SH,
        Space::Uc => &REFUSED_UC,
    }
}

/// The hot-path test: is register `index` of `space` one the table names on write, or one whose layout the two tables differ on? One bit test.
#[inline(always)]
pub fn attn(space: Space, index: u32) -> bool {
    bit(bits(space), index as usize)
}

/// Is register `index` of `space` `Refused` in the table?
#[inline(always)]
pub fn refused(space: Space, index: u32) -> bool {
    bit(refused_bits(space), index as usize)
}

pub const fn base(space: Space) -> u32 {
    match space {
        Space::Ctx => CTX_BASE,
        Space::Sh => SH_BASE,
        Space::Uc => UC_BASE,
    }
}

pub const fn ranges(space: Space) -> &'static [Range] {
    match space {
        Space::Ctx => table::CTX,
        Space::Sh => table::SH,
        Space::Uc => table::UC,
    }
}

/// The table entry of register `index` of `space` (the ranges are sorted, disjoint and cover the whole file); None past the file.
pub fn range_of(space: Space, index: u32) -> Option<&'static Range> {
    let r = ranges(space);
    let k = r.partition_point(|x| u32::from(x.hi) < index);
    r.get(k).filter(|x| u32::from(x.lo) <= index && index <= u32::from(x.hi))
}

/// The disposition of the register at byte address `a`; `Refused(BeyondFile)` outside the three windows.
pub fn disp_of_addr(a: u32) -> Disp {
    match space_of_addr(a) {
        Some((space, index)) => range_of(space, index).map_or(Disp::Refused(Class::BeyondFile), |r| r.disp),
        None => Disp::Refused(Class::BeyondFile),
    }
}

/// The window and register index of a byte address (None outside the three windows).
pub fn space_of_addr(a: u32) -> Option<(Space, u32)> {
    match a {
        0x28000..=0x2FFFF => Some((Space::Ctx, (a - CTX_BASE) / 4)),
        0xB000..=0xBFFF => Some((Space::Sh, (a - SH_BASE) / 4)),
        0x30000..=0x3FFFF => Some((Space::Uc, (a - UC_BASE) / 4)),
        _ => None,
    }
}

/// The census class of the register at byte address `a` when a write to it is named (None: applied, gated or no effect, so not named).
pub fn class_of_addr(a: u32) -> Option<Class> {
    match disp_of_addr(a) {
        Disp::Refused(c) => Some(c),
        _ => None,
    }
}

/// The census name of one register: `<class>_0x<byte address, 5 hex digits>`. Each (class, address) is built once and kept (there are at
/// most 25,600 registers, so the table of names is bounded).
pub fn name_of(class: Class, addr: u32) -> &'static str {
    static NAMES: OnceLock<Mutex<HashMap<(Class, u32), &'static str>>> = OnceLock::new();
    let mut m = NAMES.get_or_init(|| Mutex::new(HashMap::new())).lock().unwrap_or_else(|e| e.into_inner());
    *m.entry((class, addr)).or_insert_with(|| Box::leak(format!("{}_{:#07X}", class.name(), addr).into_boxed_str()))
}

/// The census name of a CLEAR_STATE or CONTEXT_STATE that clears to the Agc default table (ctx-1070): `agc_defaults.rs` says that table
/// came from a public research table, not from the firmware, so its values are not a primary source. Counted per clear; nothing is changed.
pub const CLEAR_STATE_VALUES_UNSOURCED: &str = "clear_state_values_unsourced";

/// The detail of `reg_beyond_file` for a LOAD_*_REG pair-table entry whose register index is past the file (1 to 3 are the SET_*,
/// WRITE_DATA and COPY_DATA and register read forms, named at their packets).
pub const BEYOND_FILE_PAIR_DETAIL: u32 = 4;

/// Writes the table named since the last `fold`: byte address -> count. Cold path only.
#[derive(Clone, Default, Debug)]
pub struct Pending {
    map: HashMap<u32, u32>,
    /// Writes that set a bit or enum value only one of the two register tables defines (`layout`): byte address -> count.
    layout: HashMap<u32, u32>,
}

fn bump(m: &mut HashMap<u32, u32>, addr: u32) {
    let c = m.entry(addr).or_insert(0);
    *c = c.saturating_add(1);
}

impl Pending {
    /// Counts one write of `value` to register `index` of `space` (called only when its attention bit is set): by its class when the
    /// register is `Refused`, and as `register_layout_one_table` when the value sets a bit or enum value only one table defines (or the
    /// offset is in one table only). The value is never changed. The common case, a layout register written with a value that sets no such bit,
    /// is one load and one test (`layout::trips`) and returns without a call.
    #[inline(always)]
    pub fn note(&mut self, space: Space, index: u32, value: u32) {
        if layout::trips(space, index, value) | refused(space, index) {
            self.note_slow(space, index, value);
        }
    }

    #[cold]
    #[inline(never)]
    fn note_slow(&mut self, space: Space, index: u32, value: u32) {
        if refused(space, index) {
            bump(&mut self.map, base(space) + 4 * index);
        }
        if layout::flags(space, index, value) != 0 {
            bump(&mut self.layout, base(space) + 4 * index);
        }
    }

    /// Counts one write to a `Refused` register without a value (the seed pass: a seeded value is not a write of the game's stream).
    #[cold]
    #[inline(never)]
    pub fn note_refused(&mut self, space: Space, index: u32) {
        bump(&mut self.map, base(space) + 4 * index);
    }

    pub fn is_empty(&self) -> bool {
        self.map.is_empty() && self.layout.is_empty()
    }
}

/// Moves the pending counts into `skips` as `<class>_<address>` and `register_layout_one_table:<address>` lines. Once per walked command
/// buffer, never per write.
pub fn fold(pending: &mut Pending, skips: &mut Skips) {
    if pending.is_empty() {
        return;
    }
    for (addr, n) in pending.map.drain() {
        if let Some(class) = class_of_addr(addr) {
            *skips.map.entry((name_of(class, addr), NO_DETAIL)).or_insert(0) += u64::from(n);
        }
    }
    for (addr, n) in pending.layout.drain() {
        *skips.map.entry((layout::layout_name(addr), NO_DETAIL)).or_insert(0) += u64::from(n);
    }
}

/// Is `name` a census line of this table (`<class>_0x<address>` of one of the in-file classes, or `register_layout_one_table:0x<address>`)?
pub fn is_census_name(name: &str) -> bool {
    Class::IN_FILE.iter().any(|c| name.strip_prefix(c.name()).is_some_and(|rest| rest.starts_with("_0x")))
        || name.strip_prefix(layout::NAME_PREFIX).is_some_and(|rest| rest.starts_with("0x"))
}

/// How many writes the skips hold for `class` (any address).
pub fn count(skips: &Skips, class: Class) -> u64 {
    let mut prefix = class.name().to_string();
    prefix.push_str("_0x");
    let mut out = std::collections::BTreeMap::new();
    skips.add_into(&mut out);
    out.iter().filter(|(k, _)| k.starts_with(&prefix)).map(|(_, v)| *v).sum()
}

/// A LOAD_*_REG pair table written into the register array in one pass: `pair(i)` is the (offset word, value) of entry `i`; the register
/// index is the low 16 bits of the offset word. One bit test per write; an index past the file is dropped and counted in the return value
/// (the caller names it `reg_beyond_file`, detail `BEYOND_FILE_PAIR_DETAIL`).
#[inline]
pub fn apply_pairs(regs: &mut Regs, space: Space, n: usize, pair: impl Fn(usize) -> (u32, u32)) -> usize {
    let bits = bits(space);
    let (arr, pending) = match space {
        Space::Ctx => (&mut regs.ctx, &mut regs.pending),
        Space::Sh => (&mut regs.sh, &mut regs.pending),
        Space::Uc => (&mut regs.uc, &mut regs.pending),
    };
    let mut beyond = 0;
    for i in 0..n {
        let (o, v) = pair(i);
        let index = (o & 0xFFFF) as usize;
        match arr.get_mut(index) {
            Some(slot) => {
                *slot = v;
                if bit(bits, index) {
                    pending.note(space, index as u32, v);
                }
            }
            None => beyond += 1,
        }
    }
    beyond
}

/// The seed pass: a register file seeded from a saved frame (`Reader::seed`) holds values no write in the frame set ("written 0, in
/// force"). Every register the table names that holds a nonzero value is counted once, as a write would be; a zero is not (zero is the
/// file's reset value, and is not a value anyone gave the register). The live path has no seed. Once per replay start (25,600 dwords).
pub fn seed_pass(regs: &mut Regs) {
    for space in [Space::Ctx, Space::Sh, Space::Uc] {
        let arr: &[u32] = match space {
            Space::Ctx => &regs.ctx,
            Space::Sh => &regs.sh,
            Space::Uc => &regs.uc,
        };
        let bits = refused_bits(space);
        let mut found = Vec::new();
        for (w, &word) in bits.iter().enumerate() {
            let mut m = word;
            while m != 0 {
                let i = w * 64 + m.trailing_zeros() as usize;
                m &= m - 1;
                if arr.get(i).is_some_and(|&v| v != 0) {
                    found.push(i as u32);
                }
            }
        }
        for i in found {
            regs.pending.note_refused(space, i);
        }
    }
}
