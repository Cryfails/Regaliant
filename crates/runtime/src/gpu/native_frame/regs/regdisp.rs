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
//! `Refused`. The cold path counts the address in `Pending` (in `Regs`); `fold` moves the counts into the reader's `Skips` once per
//! walked command buffer, never per write. No GPU cost and no per-draw cost.
//!
//! The register layout label (`layout`, owners G369 and G391: `register_layout_one_table:<address>`, a label, never a refusal and never a
//! changed value) is not on this bitmap. The write path is the one above; a batch of writes (a SET packet's run, a pair table) ORs one probe
//! per write into one word and looks at it once, after the batch (`layout::probe`); only a batch whose word is not 0 is read again, write by
//! write, off the hot path (`rescan`). The batch loops read the refused bit from the same flag word (`flag_word`: the refused bit and the layout
//! key of each register dword) that gives the probe, so the one load serves both. See `layout.rs` for the cost.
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
//! frame on the 383,839 writes of 1-1, none on the GPU).

pub mod layout;
mod layout_table;
mod table;
#[cfg(test)]
mod layout_tests;
#[cfg(test)]
mod rows;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod l13g_tests;
#[cfg(test)]
pub(in crate::gpu::native_frame) mod covunk_tests;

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
    ///
    /// Piece covunk (rows COVUNK-0001, 0004 .. 0055), rule U1: a write of any 32-bit value is kept as written, proven, counted under this census name
    /// and never defaulted or read as zero. No decode reads these offsets (no `Applied` range, no `regvalid` proof entry), so no draw or dispatch
    /// state, and no draw or dispatch outcome, depends on any value; Vulkan has no state for a register no source defines, so the PC way is to draw
    /// from the state the engine decodes (owner G397 with G251). The console's library does write 0xDB (the library's clear image value 0) and
    /// 0xEB/0xEC (0xFF00FF00 and 0x00010000), so the console has registers there; no public source gives their meaning. A register-form read of
    /// one (COPY_DATA, DMA_DATA, WAIT_REG_MEM) returns the word the game wrote, as for every register the file holds (tested in `tests/covunk.rs`).
    Reserved,
    /// An address with no row and no name in any saved source (Mesa gfx10.json, gfx103.json, Linux gc_10_3_0_offset.h), or a register the
    /// saves hold with no name (`UNNAMED_CTX`, `UNNAMED_SH`, `UNNAMED_UCONFIG`).
    ///
    /// L13g, the two registers `reg_unlisted_0x283AC` and `reg_unlisted_0x283B0` (context dwords 0xEB and 0xEC, the two after PA_SC_HORIZ_GRID
    /// 0x283A8): checked against every public AMD source named below, and no source gives either one a field, a name or a statement that it has
    /// no effect. Each source was searched for byte address 0x283AC/0x283B0, context dword 0xEB/0xEC, and PAL's absolute dword 0xA0EB/0xA0EC.
    /// The sources read (the two units N21-RG and N21-RG2; the pinned copies are under `investigation/l17/rg2-src/`):
    /// - Mesa `src/amd/registers/gfx6.json`, `gfx7`, `gfx8`, `gfx9`, `gfx10`, `gfx103`, `gfx11`, `gfx115`, `gfx12` and `gfx13.json`
    ///   `register_mappings`, public Mesa repository commit 5b2fa8e69af3ea7ef93fe7c33eebec87710c2cbf: none of the ten maps an address from 0x283AC to 0x283CC.
    ///   The nearest mapped addresses below and above, per file: gfx6, gfx7, gfx8 0x28368 and 0x28400; gfx9 0x283A8 (PA_SC_HORIZ_GRID, after
    ///   PA_SC_RIGHT_VERT_GRID 0x283A0 and PA_SC_LEFT_VERT_GRID 0x283A4) and 0x2840C; gfx10 0x283A8 and 0x28400; gfx103 0x28370 and 0x28400; gfx11 and
    ///   gfx115 0x28370 and 0x283D0 (PA_SC_VRS_OVERRIDE_CNTL); gfx12 0x28380 and 0x283D0; gfx13 0x28380 and 0x28400. The names `PA_SC_FOV_WINDOW_LR` and `PA_SC_FOV_WINDOW_TB` (a foveated-view window, which would change a
    ///   draw) occur in none of the ten files, nor in any file below: that lead is refuted, not confirmed.
    /// - Linux `gc_10_1_0_offset.h`, `gc_10_3_0_offset.h`, `gc_11_0_0_offset.h`, `gc_11_5_0_offset.h` and `gc_12_0_0_offset.h` (Linux commit
    ///   741be8d29b7ed4f9410ff8e70589e93b816f150a), and their `_sh_mask.h`: no graphics register at dword 0xEB or 0xEC (`gc_10_1_0` maps the three GRID
    ///   registers at 0xE8 to 0xEA and then 0x100; `gc_10_3_0` has none of the three; `gc_11_0_0` and later map PA_SC_VRS_OVERRIDE_CNTL at 0xF4; the
    ///   only 0xEB and 0xEC hits are SDMA registers of another block).
    /// - PAL (GPUOpen-Drivers/pal commit c5e800072a32f68b6ccc4422936d96167c6e0728) `gfx9_plus_merged_offset.h` (RDNA 1 to 3, `mmPA_SC_VRS_OVERRIDE_CNTL`
    ///   0xA0F4 is the nearest) and `gfx12_merged_offset.h` (nearest below is `mmPA_SC_CLIPRECT_3_EXT` 0xA0E0): no `mm` at 0xA0EB or 0xA0EC;
    ///   `gfx9_plus_merged_{default,registers,mask,shift,typedef}.h` have no such register either.
    /// - Mesa `ac_shadowed_regs.c`: `Gfx103ContextShadowRange` ends at PA_SC_TILE_STEERING_OVERRIDE 0x2835C and restarts at 0x2840C, so Mesa
    ///   never sets 0x283A0..0x283B0 in a GFX10.3 command buffer. This says Mesa does not use them, not that they have no effect.
    /// - Mesa `sid.h`, LLVM `gfx1030_new.txt`, PAL `gfx10_sq_ko_reg.h` and the AMD RDNA 2 ISA manual (which does not list context registers).
    ///
    /// The title's own code (unit N21-RG2, read-only static scan of the title's `eboot.bin` text, data and read-only segments and of its
    /// `libSceAgc.sprx`, `libSceAgcDriver.sprx` and `libScePsml.sprx`):
    /// - No instruction or table of the title names either register. There is no 32-bit constant 0x283AC, 0x283B0 or 0xA0EB in the eboot (its 86 byte matches of 0xA0EC are all the
    ///   displacement of a `sub rsp` or a SIB byte, as is the one in `libSceAgcDriver`; the one 0x283B0 in `libSceAgc` is the address field of a
    ///   relocation record); no `movabs` of a
    ///   (register, value) pair with 0xEB or 0xEC in its low dword; no (0xEB, 0xFF00FF00) or (0xEC, 0x00010000) pair in the eboot; no
    ///   SET_CONTEXT_REG header (opcode 0x69) followed within 40 bytes by the dword 0xEA, 0xEB or 0xEC (eboot, `libSceAgc`, `libSceAgcDriver`).
    /// - The register type id 0x88F5E915 (the pair 0xEB, 0xEC of `agc_defaults.rs`) occurs once in the eboot: `cmp [rdx+rsi],0x88f5e915` at rva
    ///   0x1d087d0, inside the one function (rva 0x1d064b0 to 0x1d09585) that copies the console's register defaults into the title's own cache. That
    ///   function stores the pair's 16 bytes at rva 0x27833c0 and nothing else of the title references the address (no `lea` or `[rip+disp]` reaches
    ///   it). The 45 sites that read the cache slots near it (bases 0x27831a0, 0x27831a8, 0x27832d0, 0x2783330, 0x2783420 and others) each load the
    ///   slot they name, at fixed offsets below 0x27833c0 or above it. So the title builds no packet that writes 0xEB or 0xEC.
    /// - `libSceAgc.sprx` carries the pair (0xEB, 0xFF00FF00), (0xEC, 0x00010000) in ten clear-state images (file offsets 0x2d9e8, 0x2f718, 0x31268,
    ///   0x32f10, 0x34ad0, 0x367d0, 0x38350, 0x39ed0, 0x3bac8, 0x3d678) and in no other pair table; the ten hold the same two values. Those images are the queue-start values.
    /// - The strings of the four binaries hold no name for a foveation or grid window (`FOV` and `GRID` hits are game names, `VRS` hits are the SDK
    ///   toolkit's compute shaders `cs_vrs_tex_to_htile_2bit_c` and `cs_vrs_cmask_to_tex_c`).
    /// - The cooked shader bundles (`materials/!cookedshaders`, 4,378 `.csdr` files) hold none of the four register type ids, but they also hold
    ///   none of five ids the engine certainly reads (SPI_SHADER_PGM_RSRC1_PS and others), so they are not a plain list of register ids and say nothing.
    ///
    /// So the meaning is not known and the registers stay `Unlisted`: a write is kept as written and counted by name, never defaulted, and no
    /// decode reads them (no `Applied` range, no `FIELDS` row), so no draw state and no draw result is taken from them. What the saves and the
    /// console library say is evidence of use, not a definition: the value in force is the console's own clear-state value, `0xFF00FF00` at
    /// 0x283AC and `0x00010000` at 0x283B0 (register type id 0x88F5E915 of `sceAgcGetRegisterDefaults2`, `hle/libs/agc_defaults.rs`; libSceAgc.sprx
    /// pairs at file offsets 0x2f718 and 0x2f720, `regvalid_clear_values.rs`). It is in force at all 56,892 draws and 26,244 dispatches of the four
    /// scanned saves (1-1, 4-2 and two title saves; cmdscan-pair `regvals.tsv`), and no packet of the game writes either register in any of
    /// them (`regs.tsv` has only `in_force` rows for both; `regvals.tsv` has written = 0). The static scan above says the same for the whole
    /// title, not only the saves. The PC way is the engine's own: Vulkan has no state for a register no source defines, and a draw is made from
    /// the state the engine decodes. A game that wrote another value would be counted here and drawn as if the console value were in force. That is
    /// what this entry cannot promise, and the reason it is not `NoEffect` and not a named class with a meaning: no public AMD source for any
    /// generation from GFX6 to GFX13 defines these two dwords (they are not Mesa's, Linux's or PAL's), so no field list exists to decode and no
    /// no-effect statement exists to cite. It closes when a source defines the registers (the facts above are pinned by `l13g_tests`). The
    /// row `ctx-1096` spans dwords 0xEB to 0xFF, so 0xED to 0xFF carry the same class and the same gap (the four scanned saves hold no
    /// write and no in-force row for 0xED to 0xFF in `regs.tsv`; the clear image holds 0xED to 0xF1 as zero). That is not this unit's list and
    /// is left as it was.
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
    /// COHER_DEST_BASE and its HI registers, CP_STRMOUT_CNTL, CP_COHER_START_DELAY, GE_MIN_VTX_INDX, VGT_NUM_INSTANCES,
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
    /// PA_SC_TILE_STEERING_OVERRIDE (ENABLE, NUM_SE, NUM_RB_PER_SE, NUM_SC, NUM_RB_PER_SC, NUM_PACKER_PER_SC: Mesa `gfx103.json`): how the card spreads
    /// raster work over its render backends, the device's own layout. Mesa's CLEAR_STATE emulation (`ac_shadowed_regs.c`) writes the value from
    /// the device's properties (`info->pa_sc_tile_steering_override`), not from the game. Vulkan has no such state, and the drawn result is defined
    /// in rasterization order whatever the card's layout is (`drawstate.rs`, `Kind::Free`: the layout of the card): the written value changes
    /// nothing. Label `REGISTER_DEVICE_TUNING`.
    DeviceTuning,
}

impl NoEffect {
    /// The label of the reason, where the owner's rows name one (a write names nothing either way).
    pub const fn label(self) -> Option<&'static str> {
        match self {
            NoEffect::Chksum => None,
            NoEffect::DeviceTuning => Some(REGISTER_DEVICE_TUNING),
        }
    }
}

/// The label of a register that tunes the card (`NoEffect::DeviceTuning`): PA_SC_TILE_STEERING_OVERRIDE. Never a refusal, never counted per write.
pub const REGISTER_DEVICE_TUNING: &str = "register_device_tuning";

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

/// One bit per dword of each file (context 1 KiB, SH 128 B, UCONFIG 2 KiB): set where the table says `Refused`.
pub static ATTN_CTX: [u64; CTX_DWORDS / 64] = build_bits::<{ CTX_DWORDS / 64 }>(table::CTX);
pub static ATTN_SH: [u64; SH_DWORDS / 64] = build_bits::<{ SH_DWORDS / 64 }>(table::SH);
pub static ATTN_UC: [u64; UC_DWORDS / 64] = build_bits::<{ UC_DWORDS / 64 }>(table::UC);

#[inline(always)]
const fn bit(bits: &[u64], index: usize) -> bool {
    // An index past the file has no bit: the write is not in the file either (the callers name that).
    index >> 6 < bits.len() && bits[index >> 6] >> (index & 63) & 1 != 0
}

/// Bit 33 of a flag word: the register is `Refused` (the attention bitmap's bit; the batch loops read it from the word they load for the layout
/// probe anyway, so one load serves both). Bit 32 is `layout::EVERY_WRITE`, bits 0 to 31 the layout key.
const REFUSED_BIT: u64 = 1 << 33;

// PGM_LO/HI for the graphics stages registered by AGC (PS, ES, LS, GS, HS).
// Keep the register indices in stage-kind order, independent of packet layout.
pub(in crate::gpu::native_frame) const GRAPHICS_PROGRAM_LO: [u32; 5] = [0x008, 0x0c8, 0x148, 0x088, 0x108];
const PROGRAM_WRITE: u64 = 1 << 34;

const fn graphics_program_word(index: u32) -> u8 {
    let mut stage = 0;
    while stage < GRAPHICS_PROGRAM_LO.len() {
        if index & !1 == GRAPHICS_PROGRAM_LO[stage] {
            return 1 << stage;
        }
        stage += 1;
    }
    0
}

/// The flag word of every register dword of a window: the layout key (`layout::build_keys`) and `REFUSED_BIT` where the bitmap has the bit.
const fn build_flags<const N: usize, const W: usize>(space: Space, bits: &[u64; W]) -> [u64; N] {
    const { assert!(W * 64 == N) };
    let mut out = layout::build_keys::<N>(space);
    let mut i = 0;
    while i < N {
        if bits[i >> 6] >> (i & 63) & 1 != 0 {
            out[i] |= REFUSED_BIT;
        }
        if matches!(space, Space::Sh) && graphics_program_word(i as u32) != 0 {
            out[i] |= PROGRAM_WRITE;
        }
        i += 1;
    }
    out
}

static FLAGS_CTX: [u64; CTX_DWORDS] = build_flags::<CTX_DWORDS, { CTX_DWORDS / 64 }>(Space::Ctx, &ATTN_CTX);
static FLAGS_SH: [u64; SH_DWORDS] = build_flags::<SH_DWORDS, { SH_DWORDS / 64 }>(Space::Sh, &ATTN_SH);
static FLAGS_UC: [u64; UC_DWORDS] = build_flags::<UC_DWORDS, { UC_DWORDS / 64 }>(Space::Uc, &ATTN_UC);

/// The flag word of register `index` of `space` (0 past the file): `REFUSED_BIT`, and the layout key (`layout::probe`).
#[inline(always)]
pub fn flag_word(space: Space, index: usize) -> u64 {
    let t: &[u64] = match space {
        Space::Ctx => &FLAGS_CTX,
        Space::Sh => &FLAGS_SH,
        Space::Uc => &FLAGS_UC,
    };
    let flags = t.get(index).copied().unwrap_or(0);
    // Regs::set uses the per-write probe. Route a program word through it
    // even when that value does not generate a layout diagnostic.
    if flags & PROGRAM_WRITE != 0 { flags | layout::EVERY_WRITE } else { flags }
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

/// The hot-path test: is register `index` of `space` one the table names on write? One bit test.
#[inline(always)]
pub fn attn(space: Space, index: u32) -> bool {
    bit(bits(space), index as usize)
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

/// The detail of `reg_beyond_file` for a LOAD_*_REG packet with an index past the file (1 to 3 are the SET_*,
/// WRITE_DATA and COPY_DATA and register read forms, named at their packets).
pub const BEYOND_FILE_PAIR_DETAIL: u32 = 4;

/// Writes the table named since the last `fold`: byte address -> count. Cold path only.
#[derive(Clone, Default, Debug)]
pub struct Pending {
    map: HashMap<u32, u32>,
    graphics_program_writes: u8,
    /// Writes that set a bit or enum value only one of the two register tables defines (`layout`): byte address -> count.
    layout: HashMap<u32, u32>,
}

fn bump(m: &mut HashMap<u32, u32>, addr: u32) {
    let c = m.entry(addr).or_insert(0);
    *c = c.saturating_add(1);
}

impl Pending {
    /// Counts one write to register `index` of `space` (called only when its bit is set).
    #[cold]
    #[inline(never)]
    pub fn note(&mut self, space: Space, index: u32) {
        bump(&mut self.map, base(space) + 4 * index);
    }

    /// Counts one write of `value` to register `index` of `space` as `register_layout_one_table` when it sets a bit or an enum value only one
    /// table defines (or the offset is in one table only). The value is never changed. Called after `layout::probe` said the write may count.
    #[cold]
    #[inline(never)]
    pub fn note_layout(&mut self, space: Space, index: u32, value: u32) {
        if space == Space::Sh {
            self.graphics_program_writes |= graphics_program_word(index);
        }
        if layout::flags(space, index, value) != 0 {
            bump(&mut self.layout, base(space) + 4 * index);
        }
    }

    pub(in crate::gpu::native_frame) fn take_graphics_program_writes(&mut self) -> u8 {
        std::mem::take(&mut self.graphics_program_writes)
    }

    pub fn is_empty(&self) -> bool {
        self.map.is_empty() && self.layout.is_empty()
    }
}

/// The second look at a batch of writes whose probe word (`layout::probe` or-ed over the batch) was not 0: every write of the batch again, in
/// order, `at(k)` giving the register index and value of write `k` (an index past the file is skipped, as the write was). Each write that
/// counts is counted by `Pending::note_layout`, so the counts are the ones the writes would give one by one. Cold: only a batch with a write whose
/// value sets a bit of a register's key gets here (0.3% of the SET packets of 1-1).
#[cold]
#[inline(never)]
pub fn rescan(pending: &mut Pending, space: Space, file_len: usize, n: usize, at: impl Fn(usize) -> (usize, u32)) {
    for k in 0..n {
        let (index, value) = at(k);
        if index < file_len && layout::probe(flag_word(space, index), value) != 0 {
            pending.note_layout(space, index as u32, value);
        }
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

/// Commit the pair table already checked by `Regs::apply_pairs`, folding layout probes in one pass.
#[inline]
pub(super) fn apply_pairs(regs: &mut Regs, space: Space, pairs: &[(u32, u32)]) {
    let done = match space {
        Space::Ctx => <&mut [u32; CTX_DWORDS]>::try_from(regs.ctx.as_mut_slice()).map(|a| pairs_in(a, &mut regs.pending, space, &FLAGS_CTX, pairs)),
        Space::Sh => <&mut [u32; SH_DWORDS]>::try_from(regs.sh.as_mut_slice()).map(|a| pairs_in(a, &mut regs.pending, space, &FLAGS_SH, pairs)),
        Space::Uc => <&mut [u32; UC_DWORDS]>::try_from(regs.uc.as_mut_slice()).map(|a| pairs_in(a, &mut regs.pending, space, &FLAGS_UC, pairs)),
    };
    if done.is_err() {
        for &(offset, value) in pairs {
            regs.set(space, offset & 0xFFFF, value);
        }
    }
}

/// `apply_pairs` for one window of `N` dwords. The file and the flag table are arrays of the window's size, so a register index below `N` needs no
/// bounds test on either; one load of the flag word gives both the refused bit and the layout key.
#[inline(always)]
fn pairs_in<const N: usize>(arr: &mut [u32; N], pending: &mut Pending, space: Space, flags: &[u64; N], pairs: &[(u32, u32)]) {
    let mut probed = 0u64;
    for &(o, v) in pairs {
        let index = (o & 0xFFFF) as usize;
        arr[index] = v;
        let f = flags[index];
        if f & REFUSED_BIT != 0 {
            pending.note(space, index as u32);
        }
        if f & PROGRAM_WRITE != 0 {
            pending.graphics_program_writes |= graphics_program_word(index as u32);
        }
        probed |= layout::probe(f, v);
    }
    if probed != 0 {
        rescan(pending, space, N, pairs.len(), |i| {
            let (o, v) = pairs[i];
            ((o & 0xFFFF) as usize, v)
        });
    }
}

/// Commit the inclusive range already checked by `Regs::set_run`.
#[inline]
pub(super) fn set_run(regs: &mut Regs, space: Space, first: u32, n: u64, p: &dyn Fn(u64) -> u32) {
    let done = match space {
        Space::Ctx => <&mut [u32; CTX_DWORDS]>::try_from(regs.ctx.as_mut_slice()).map(|a| run_in(a, &mut regs.pending, space, &FLAGS_CTX, first, n, p)),
        Space::Sh => <&mut [u32; SH_DWORDS]>::try_from(regs.sh.as_mut_slice()).map(|a| run_in(a, &mut regs.pending, space, &FLAGS_SH, first, n, p)),
        Space::Uc => <&mut [u32; UC_DWORDS]>::try_from(regs.uc.as_mut_slice()).map(|a| run_in(a, &mut regs.pending, space, &FLAGS_UC, first, n, p)),
    };
    if done.is_err() {
        for i in 1..n {
            regs.set(space, first.wrapping_add((i - 1) as u32), p(i));
        }
    }
}

#[inline(always)]
fn run_in<const N: usize>(arr: &mut [u32; N], pending: &mut Pending, space: Space, flags: &[u64; N], first: u32, n: u64, p: &dyn Fn(u64) -> u32) {
    let at = first as usize;
    let count = n.saturating_sub(1) as usize;
    let values = &mut arr[at..at + count];
    let flags = &flags[at..at + count];
    let mut probed = 0u64;
    for (k, (slot, &f)) in values.iter_mut().zip(flags).enumerate() {
        let index = at + k;
        let v = p(k as u64 + 1);
        *slot = v;
        if f & REFUSED_BIT != 0 {
            pending.note(space, index as u32);
        }
        if f & PROGRAM_WRITE != 0 {
            pending.graphics_program_writes |= graphics_program_word(index as u32);
        }
        probed |= layout::probe(f, v);
    }
    if probed != 0 {
        rescan(pending, space, N, count, |k| (at + k, p(k as u64 + 1)));
    }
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
        let bits = bits(space);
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
            regs.pending.note(space, i);
        }
    }
}
