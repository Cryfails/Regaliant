//! The native draw lane's stage decode: what a draw's two stages are, from the registers, the shader objects' headers
//! and the descriptors in the arena. No old-core state is in this path: the program is read through the arena and hashed
//! as `compute::content_hash` does, the plan is `rdna::analysis`'s, the descriptors and scalar loads are read through
//! [`Guest`] (the compute lane's reader), and the translation is `rdna::translate::translate` over a spec this file
//! builds from the registers and the engine's own options ([`Options`]).
//!
//! Where each register is, and what each field of it means, is cited at its constant below (AMD's Linux amdgpu
//! headers, AMD's RDNA 2 instruction set manual, AMD-authored Mesa code). A field with no citation is refused by
//! name (`stage_prepare_failed`, detail `ps_input_offset`), never read as a guess.

use crate::gpu::native_frame::issue::allwhy::what_if::wifrange::descriptor_branch;
use super::issue::allwhy::what_if::{Outcome as RangeOutcome, wifrange::{RangeRule as R, Watch}};
use super::compute::{self, AgcRegistry, GuestRange, Lookup, ProgramRegistry, content_hash, program_extent, refusal as cs_refusal};
use super::draw::{CodeRefusal, CodeStore, Instance, MissingProgram, ProgramStage, StageIo, StageMem, StagePair, Stages, code_changed, instance_of_header, refusal};
use super::guest::{Addr, Guest, Val, Why};
use super::coverproof::{self, StageCover};
use super::issue::seam::{Arena, BufRef, Unrun};
use super::issue::allwhy::{Census, CensusRows, Evidence};
use super::compute::TableCounter;
use super::issue::taint::{StandIn, stand_in_of_lax};
use super::regs::Regs;
use super::resolve::{Chain, GpuRes, Job, Kind, Src};
use super::targets;
use crate::gpu::desc::{Resolved, Tsharp, Vsharp};
use crate::gpu::native_pass::direct::store::fromsave::{self, PushFits, Stage, StageView};
use crate::gpu::native_pass::direct::store::layout;
use crate::gpu::shaders::Translated;
use rdna::analysis::{Plan, ResKind};
use rdna::translate::{self, ImageDim, MrtSpec, NumClass, Output, PaForm, PsInput, ResSpec, Spec, Stage as StageKind};
use std::cell::RefCell;
use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

// The decision is observed only in unit tests. In other builds the macro
// expands to the operation itself, including when strict and live use it.
macro_rules! translation_decision {
    ($decision:ident, $value:expr, $passes:expr) => {{
        let value = $value;
        #[cfg(test)]
        translation_checks::observe(translation_checks::Decision::$decision, $passes(&value));
        value
    }};
}

// Value and premise evidence is attached only to native branch visits in
// this operation, after the replay source is checked. No diagnostic work
// is emitted by this macro in a shipping build.
macro_rules! translation_input {
    ($decision:ident, $run:expr, $evidence:expr) => {{
        #[cfg(test)]
        let value = translation_checks::with_input(translation_checks::Decision::$decision, || $run, $evidence);
        #[cfg(not(test))]
        let value = $run;
        value
    }};
}

#[cfg(test)]
pub(crate) mod translation_checks;
mod wiftrans;
mod stage_prepare;
mod predicate;
mod offer_seal;
mod register_seal;
#[cfg(test)]
mod spish;
#[cfg(test)]
mod placed_tests;
#[cfg(test)]
pub(crate) use register_seal::stage_register_seal_fixtures;
#[cfg(test)]
pub(crate) use offer_seal::device_offer_seal_fixtures;
#[cfg(test)]
pub(crate) use wiftrans::mrt_seal_fixtures;
mod field_seal;
mod pixel_seal;
#[cfg(test)]
pub(crate) use pixel_seal::tests::stage_pixel_plan_fixtures;
mod outcome_seal;
mod close_seal;
pub(super) mod writer_seal;
#[cfg(test)]
pub(crate) use writer_seal::stage_writer_attribution_fixtures;
pub(crate) use close_seal::census_domain_proof;
#[cfg(test)]
pub(crate) use close_seal::stage_close_fixtures;
pub(super) mod lowering_seal;
#[cfg(test)]
pub(crate) mod fixtrreadc;
#[cfg(test)]
mod object_fixture;
#[cfg(test)]
pub(crate) use object_fixture::stage_object_seal_fixtures;
pub use predicate::StagePredicateVisit;

#[cfg(test)]
pub(crate) use wiftrans::tests::audit_stage_fixtures;
mod saved_images;
pub(super) use saved_images::{SavedImageGap, SavedImages};

// ---------------------------------------------------------------------------------------------
// Registers (every offset cited)
// ---------------------------------------------------------------------------------------------

/// SH register dword index of an `mm` offset of Linux `gc_10_3_0_offset.h` (segment 0, `BASE_IDX` 0): the GC block's
/// segment 0 base (`GC_BASE__INST0_SEG0` 0x1260, `sienna_cichlid_ip_offset.h`) added, the SH window's start
/// (`PACKET3_SET_SH_REG_START` 0x2c00, `nvd.h`) taken off.
const fn sh_index(mm: u32) -> u32 {
    mm + 0x1260 - 0x2c00
}

/// Byte address of a context register `mm` offset of `gc_10_3_0_offset.h` (`BASE_IDX` 1: segment 1, 0xA000, which is
/// `PACKET3_SET_CONTEXT_REG_START` of `nvd.h`; the walk's context file is addressed by byte, from 0x28000).
const fn ctx_addr(mm: u32) -> u32 {
    0x28000 + 4 * mm
}

/// `mmSPI_SHADER_PGM_LO_ES` 0x1a68, `mmSPI_SHADER_PGM_HI_ES` 0x1a69: the NGG stage's program address (gfx10 NGG runs
/// the merged ES and GS in the ES registers' program; the GS registers hold its resources and user data).
const ES_PGM_LO: u32 = sh_index(0x1a68);
const ES_PGM_HI: u32 = ES_PGM_LO + 1;
/// `mmSPI_SHADER_PGM_RSRC2_GS` 0x1a2b and `mmSPI_SHADER_USER_DATA_GS_0` 0x1a2c.
const GS_RSRC2: u32 = sh_index(0x1a2b);
/// `mmSPI_SHADER_PGM_RSRC1_GS` 0x1a2a and `mmSPI_SHADER_PGM_RSRC1_PS` 0x19aa (the register before each RSRC2): the stage's float mode.
const GS_RSRC1: u32 = sh_index(0x1a2a);
const PS_RSRC1: u32 = sh_index(0x19aa);
const GS_USER_DATA: u32 = sh_index(0x1a2c);
/// `mmSPI_SHADER_PGM_LO_PS` 0x19a8, `mmSPI_SHADER_PGM_HI_PS` 0x19a9, `mmSPI_SHADER_PGM_RSRC2_PS` 0x19ab,
/// `mmSPI_SHADER_USER_DATA_PS_0` 0x19ac.
const PS_PGM_LO: u32 = sh_index(0x19a8);
const PS_PGM_HI: u32 = PS_PGM_LO + 1;
const PS_RSRC2: u32 = sh_index(0x19ab);
const PS_USER_DATA: u32 = sh_index(0x19ac);

/// The program address is `MEM_BASE` (`SPI_SHADER_PGM_HI_*__MEM_BASE_MASK` 0xFF, `gc_10_3_0_sh_mask.h`) over the low
/// dword, in units of 256 bytes (the registers hold the address shifted right by 8; Mesa `radv_cmd_buffer.c` writes
/// `va >> 8` to `PGM_LO` and the high bits to `PGM_HI`).
fn program_addr(lo: u32, hi: u32) -> u64 {
    (u64::from(lo) | (u64::from(hi) & 0xFF) << 32) << 8
}

/// `SPI_SHADER_PGM_RSRC2_{GS,PS}__USER_SGPR_MASK` 0x3E (bits 5:1) and `__USER_SGPR_MSB_MASK` 0x08000000 (bit 27): the
/// user-data dword count (a sixth bit above 31 is clamped to the 32 the register file holds).
fn user_count(rsrc2: u32) -> u16 {
    (((rsrc2 >> 1) & 0x1F) | (((rsrc2 >> 27) & 1) << 5)).min(32) as u16
}

/// The address of the draw's vertex (NGG) program from the registers (`ES_PGM_LO`/`HI`), 0 when none is set.
pub(crate) fn vertex_addr(regs: &Regs) -> u64 {
    program_addr(sh(regs, ES_PGM_LO), sh(regs, ES_PGM_HI))
}

/// The vertex inputs used by the cover evaluator (SGPR `NGG_USER_BASE + n`), within the register run the stage declares.
pub(crate) fn vertex_user(regs: &Regs) -> &[u32] {
    stage_user(regs, GS_USER_DATA, user_count(sh(regs, GS_RSRC2)))
}

/// The 32 user-data words the pixel stage's registers hold (`psfillproof::PsExports::words` reads only those the program's proof names, below its
/// `user_sgprs`).
pub(crate) fn pixel_user(regs: &Regs) -> &[u32] {
    stage_user(regs, PS_USER_DATA, 32)
}

fn stage_user(regs: &Regs, base: u32, count: u16) -> &[u32] {
    &regs.sh[base as usize..base as usize + usize::from(count)]
}

/// `mmSPI_SHADER_USER_DATA_ADDR_LO_GS` 0x1a22 and `mmSPI_SHADER_USER_DATA_ADDR_HI_GS` 0x1a23 (Mesa `gfx103.json`: 45576 = 0xB208 and 45580 = 0xB20C; the
/// user data registers `SPI_SHADER_USER_DATA_GS_0` start at 0xB230): the merged ES+GS wave's SGPRs 0 and 1 (RDNA 2 ISA 3.12.2 "SGPR Initialization",
/// Geometry Shader (ES+GS): "GS User Data Address Low/High comes from SPI_SHADER_USER_DATA_LO/HI_GS").
const GS_USER_ADDR: u32 = sh_index(0x1a22);

/// The register that fills a user-area dword. The address registers replace slots 30 and 31 only when the plan names the merged
/// wave's address pair. A larger user allocation keeps its own registers at those slots.
fn user_register(base: u32, index: u32, user_addr: bool) -> u32 {
    let addr = u32::from(rdna::analysis::USER_ADDR);
    if user_addr && base == GS_USER_DATA && (addr..addr + 2).contains(&index) { GS_USER_ADDR + (index - addr) } else { base + index }
}

/// A stage's user words as its SGPR data holds them: `count` words from the user data registers, then (a plan that names the user data address,
/// `Plan::user_addr`, of the merged ES+GS wave) zero words up to the pair's dwords and the address registers' two words, 32 in all, taken as the hardware loads
/// them (nothing is assumed of a register no command wrote: a read through it refuses as any other pointer read does). Every other stage borrows its registers.
fn stage_user_words<'a>(regs: &'a Regs, base: u32, count: u16, plan: &Plan, buf: &'a mut [u32; 32]) -> &'a [u32] {
    if !plan.user_addr || base != GS_USER_DATA {
        return stage_user(regs, base, count);
    }
    let words = usize::from(count.min(rdna::analysis::USER_ADDR));
    buf.fill(0);
    buf[..words].copy_from_slice(stage_user(regs, base, words as u16));
    for k in 0..2 {
        buf[usize::from(rdna::analysis::USER_ADDR) + k] = sh(regs, GS_USER_ADDR + k as u32);
    }
    &buf[..]
}

/// The address of the draw's pixel program from the registers (`PS_PGM_LO`/`HI`), 0 when none is set.
pub(crate) fn pixel_addr(regs: &Regs) -> u64 {
    program_addr(sh(regs, PS_PGM_LO), sh(regs, PS_PGM_HI))
}

/// The tessellation set's first and hull stage registers (`gfx103.json` `register_mappings`, SH space from byte 0xB000, a dword index each):
/// `SPI_SHADER_USER_DATA_ADDR_LO_HS` 0xB408 and `_HI_HS` 0xB40C (the front-end wave's s0 and s1, AMD RDNA 2 ISA 3.12.2 "Front End Shader (LS+HS)"),
/// `SPI_SHADER_PGM_LO_HS` 0xB420 and `_HI_HS` 0xB424 (the HS program), `SPI_SHADER_PGM_RSRC1_HS` 0xB428, `SPI_SHADER_PGM_RSRC2_HS` 0xB42C and
/// `SPI_SHADER_USER_DATA_HS_0` 0xB430 (its user data), `SPI_SHADER_PGM_LO_LS` 0xB520 and `_HI_LS` 0xB524 (the LS program, the front end's first half).
const HS_ADDR_LO: u32 = (0xB408 - 0xB000) / 4;
const HS_PGM_LO: u32 = (0xB420 - 0xB000) / 4;
const HS_RSRC1: u32 = (0xB428 - 0xB000) / 4;
const HS_RSRC2: u32 = (0xB42C - 0xB000) / 4;
const HS_USER_DATA: u32 = (0xB430 - 0xB000) / 4;
const LS_PGM_LO: u32 = (0xB520 - 0xB000) / 4;

/// The address of the draw's LS program (the first half of the front-end stage, `SPI_SHADER_PGM_LO_LS`/`HI_LS`), 0 when none is set.
#[allow(dead_code)]
pub(crate) fn ls_addr(regs: &Regs) -> u64 {
    program_addr(sh(regs, LS_PGM_LO), sh(regs, LS_PGM_LO + 1))
}

/// The address of the draw's HS program (`SPI_SHADER_PGM_LO_HS`/`HI_HS`), 0 when none is set.
#[allow(dead_code)]
pub(crate) fn hull_addr(regs: &Regs) -> u64 {
    program_addr(sh(regs, HS_PGM_LO), sh(regs, HS_PGM_LO + 1))
}

/// The HS stage's user data, as many words as its `SPI_SHADER_PGM_RSRC2_HS` names (USER_SGPR bits 5:1 and USER_SGPR_MSB bit 27, the same fields as the
/// other stages' `user_count`), and its resources word (the hull pass's LDS and trap bits are the translation's `rdna::translate::tess`).
#[allow(dead_code)]
pub(crate) fn hull_user(regs: &Regs) -> &[u32] {
    stage_user(regs, HS_USER_DATA, user_count(sh(regs, HS_RSRC2)))
}

/// `SPI_SHADER_PGM_RSRC2_HS` and `SPI_SHADER_PGM_RSRC1_HS` as the registers hold them.
#[allow(dead_code)]
pub(crate) fn hull_resources(regs: &Regs) -> (u32, u32) {
    (sh(regs, HS_RSRC1), sh(regs, HS_RSRC2))
}

/// The front-end wave's s0 and s1: the HS user data address (`SPI_SHADER_USER_DATA_ADDR_LO_HS` and `_HI_HS`, bits 47:32 of the high word).
#[allow(dead_code)]
pub(crate) fn hull_user_data_address(regs: &Regs) -> u64 {
    u64::from(sh(regs, HS_ADDR_LO)) | u64::from(sh(regs, HS_ADDR_LO + 1) & 0xFFFF) << 32
}

/// The address of the dispatch's compute program from the registers (`COMPUTE_PGM_LO`/`HI`), 0 when none is set.
pub(crate) fn compute_addr(regs: &Regs) -> u64 {
    program_addr(sh(regs, compute::REG_PGM_LO), sh(regs, compute::REG_PGM_LO + 1))
}

/// The user SGPRs of an NGG (merged ES+GS) wave start after the eight system SGPRs: AMD's RDNA 2 instruction set manual,
/// section 3.12.2 "SGPR Initialization", Geometry Shader (ES+GS): SGPR 0 to 7 are fixed, then the user data registers.
/// The pixel stage's user data starts at s0 (same section, Pixel Shader).
const NGG_USER_BASE: u16 = 8;
/// A flag on the user base of a stage plan's key: the plan of a geometry stage's mesh form (`Spec::stage` is `MeshGs`). Never a real SGPR number.
const MESH_PLAN: u16 = 0x8000;

/// The plan and descriptor memo keys distinguish the mesh and domain forms at the same physical SGPR base.
fn plan_base(spec: &Spec, tess_domain: bool) -> u16 {
    spec.user_base | match (spec.stage, tess_domain) {
        (StageKind::MeshGs(_), _) => MESH_PLAN,
        (StageKind::Vertex, true) => TESS_PLAN_KEY,
        _ => 0,
    }
}

/// `mmVGT_SHADER_STAGES_EN` 0x02d5; `VGT_SHADER_STAGES_EN__GS_W32_EN_MASK` 0x00400000 (bit 22): the NGG stage runs
/// as wave32; clear means wave64.
const VGT_SHADER_STAGES_EN: u32 = ctx_addr(0x02d5);
/// The bit of a plan's cache key that marks a tessellation domain program's plan (no user base has it).
const TESS_PLAN_KEY: u16 = 0x4000;
/// `VGT_SHADER_STAGES_EN` LS_EN (bits 1:0) and HS_EN (bit 2): the stage enables a tessellation draw has on (`draw::vgt::tess_gate`).
const TESS_STAGE_BITS: u32 = 0b111;
/// `mmPA_CL_VS_OUT_CNTL` 0x0207 (`gfx103.json`): which outputs the vertex stage exports after POS0 and in which vector
/// (`rdna::translate::posexport`).
const PA_CL_VS_OUT_CNTL: u32 = ctx_addr(0x0207);
/// `mmSPI_PS_IN_CONTROL` 0x01b6: NUM_INTERP bits 5:0, NUM_PRIM_INTERP bits 13:9, PS_W32_EN bit 15.
const SPI_PS_IN_CONTROL: u32 = ctx_addr(0x01b6);
/// `mmSPI_PS_INPUT_CNTL_0` 0x0191 (the following dwords are `_1` to `_31`): `OFFSET_MASK` 0x3F, `DEFAULT_VAL_MASK`
/// 0x300 (bits 9:8), `FLAT_SHADE_MASK` 0x400 (bit 10). OFFSET 0x20 with a `DEFAULT_VAL` is a constant input and
/// OFFSET 0 to 0x1F a parameter (Mesa `radv_cmd_buffer.c` `offset_to_ps_input`); an OFFSET above 0x20 is RADV's
/// passthrough ("explicit") form of a parameter, which the translator has no form for: refused.
const SPI_PS_INPUT_CNTL_0: u32 = ctx_addr(0x0191);
/// `mmSPI_PS_INPUT_ADDR` 0x01b4.
const SPI_PS_INPUT_ADDR: u32 = ctx_addr(0x01b4);
/// `mmSPI_SHADER_COL_FORMAT` 0x01c5: four bits an MRT (the export format).
const SPI_SHADER_COL_FORMAT: u32 = ctx_addr(0x01c5);
/// `mmCB_COLOR0_INFO` 0x031c, `mmCB_COLOR1_INFO` 0x032b: 0xF dwords (0x3C bytes) between slots. `NUMBER_TYPE_MASK`
/// 0x700 (bits 10:8); the values are Mesa's `SurfaceNumber` (`gfx10.json`): 4 NUMBER_UINT, 5 NUMBER_SINT.
const CB_COLOR0_INFO: u32 = ctx_addr(0x031c);
const CB_COLOR_STRIDE: u32 = 0x3C;
/// `mmDB_SHADER_CONTROL` 0x0203: `DEPTH_BEFORE_SHADER` bit 12, `KILL_ENABLE` bit 6, `Z_EXPORT_ENABLE` bit 0,
/// `STENCIL_TEST_VAL_EXPORT_ENABLE` bit 1, `STENCIL_OP_VAL_EXPORT_ENABLE` bit 2, `COVERAGE_TO_MASK_ENABLE` bit 7,
/// `MASK_EXPORT_ENABLE` bit 8.
const DB_SHADER_CONTROL: u32 = ctx_addr(0x0203);
/// `mmDB_DEPTH_CONTROL` 0x0200: `STENCIL_ENABLE` bit 0, `Z_ENABLE` bit 1, `Z_WRITE_ENABLE` bit 2.
const DB_DEPTH_CONTROL: u32 = ctx_addr(0x0200);
/// `mmDB_STENCIL_CONTROL` 0x010b (`STENCILFAIL_MASK` 0xF and the operations above it), `mmDB_STENCILREFMASK` 0x010c and
/// `mmDB_STENCILREFMASK_BF` 0x010d (`STENCILWRITEMASK` 0x00FF0000).
const DB_STENCIL_CONTROL: u32 = ctx_addr(0x010b);
const DB_STENCILREFMASK: u32 = ctx_addr(0x010c);
const DB_STENCILREFMASK_BF: u32 = ctx_addr(0x010d);
/// `mmDB_ALPHA_TO_MASK` 0x02dc: `ALPHA_TO_MASK_ENABLE` bit 0.
const DB_ALPHA_TO_MASK: u32 = ctx_addr(0x02dc);
/// `mmVGT_PRIMITIVE_TYPE` 0x2242 (UCONFIG, segment 1 = 0xA000... `BASE_IDX` 1 with `PACKET3_SET_UCONFIG_REG_START`
/// 0xC000 in `nvd.h`): dword index 0x242 of the UCONFIG file; the rect-list value is 0x11 (as `fromsave` has it).
const VGT_PRIMITIVE_TYPE: usize = 0x242;

// ---------------------------------------------------------------------------------------------
// Stage interface registers (coverage round R8)
// ---------------------------------------------------------------------------------------------
//
// The registers the draw lane's two stages are launched with besides the program and its user data: SPI_PS_INPUT_*,
// SPI_PS_IN_CONTROL, SPI_VS_OUT_CONFIG, SPI_INTERP_CONTROL_0, SPI_BARYC_CNTL, the SPI_SHADER_*_FORMAT registers, the stages'
// SPI_SHADER_PGM_RSRC1..4, REQ_CTRL and USER_ACCUM registers. `FIELDS` is the one table of what the native decode does with
// each field (one entry per coverage row, `row`); `Rule` says which:
//
// * `Only(values)`: the decode takes exactly these values of the field; any other value is refused by name (`refusal`, a
//   `stage_prepare_failed` detail) before the stage is prepared. Each field names its primary source (`src`, the `src` module
//   below: AMD's RDNA 2 instruction set manual, PAL's pipeline ABI register code, Mesa's `gfx103.json` and RADV 23.1.0's own
//   register settings, LLVM's AMDGPUUsage field text) and the values that source defines for it (`def`: every value the field can
//   hold, or the list). The taken values are a subset of the defined ones: a defined value is taken when the decode reads it
//   (OFFSET, NUM_INTERP, the COL_FORMAT nibbles) or the translation provably does not depend on it (the source says so, in the
//   field's `src`), and is refused by name when the source defines it and the translation has no form for it (the extra
//   SGPRs of RSRC2, 16-bit and point sprite interpolants); a value no source defines is refused as undefined. No value is
//   taken because a saved command stream writes it (owner G272): `r8_every_taken_value_is_defined_by_the_fields_source`.
// * `Vgprs`: RSRC1's VGPRS of the pixel and NGG stages (sh-0020, sh-0118) is the program's own allocation: every value is taken and sets
//   `Spec::vgprs` (`rdna::vgprs::Allocation::of_field`), which the translation of an M0-relative VGPR index checks against (RDNA 2 ISA 3.6.1).
//   It changes nothing else of the spec. Cost: one mask, one add and two multiplies per stage per draw.
// * `Any`: no value changes anything a program can read. RSRC1's SGPRS, the CU masks, wave limits, request
//   throttling, accumulation weights and late-allocation limits only size and place the hardware's waves; ISA section 3.12
//   gives the complete initial state of a wave and none of these is in it. SPI_TMPRING_SIZE sizes the scratch ring, which a
//   stage reads only with SCRATCH_EN (ISA 3.12.2), and SCRATCH_EN is `Only(0)`. VS_EXPORT_COUNT and PRIM_EXPORT_COUNT size the
//   parameter cache for the exports the vertex program's own `exp` instructions make.
//   Two `Any` fields are carried: EXCP_EN (`FloatMode::excp_en`, read back by `s_getreg_b32` of MODE; refused with a trap handler present) and SHARED_VGPR_CNT
//   (`Allocation::shared`; the translation refuses a wave64 program that names a shared register).
// * `Counted`: `Any` for a field that only sizes, places or paces waves and has no state in ISA 3.12: ROTATE_PC_PTR (SPI_PS_INPUT_CNTL),
//   LATE_PC_DEALLOC (SPI_PS_IN_CONTROL), CU_GROUP_DISABLE, CU_GROUP_ENABLE and FWD_PROGRESS (the pixel and NGG RSRC1), and the second-attribute block of
//   SPI_PS_INPUT_CNTL (DUP, USE_DEFAULT_ATTR1, DEFAULT_VAL_ATTR1, PT_SPRITE_TEX_ATTR1: inert while ATTR1_VALID and FP16_INTERP_MODE are 0, and
//   both of those stay `Only(0)`). Every value is taken and nothing is read; the replay census counts the draws that carry a nonzero value
//   (`counted_nonzero`, rows `reg_field_no_effect:<name>`), which no draw does itself.
// * `Gated`: a register of a stage the draw lane does not run (the legacy VS, GS_VS, HS and LS programs). The decode never reads it while
//   VGT_SHADER_STAGES_EN keeps that stage off, so whatever the register holds changes nothing, and no refusal is made for it; a draw whose
//   VGT_SHADER_STAGES_EN names such a stage (ES_EN other than 0 and `ES_STAGE_REAL`; or has no NGG, PRIMGEN_EN clear) is refused as `legacy_stage_enabled` (Mesa `gfx103.json`
//   enums VGT_STAGES_*_EN; RADV 23.1.0 radv_emit_hw_ngg writes the NGG stage's program to the ES register and its resources to the GS
//   registers; PAL fills a stage's registers only when the pipeline has the stage): the stage itself is unbuilt, not its registers.
// * `FollowAddr`: SPI_PS_INPUT_ENA must be a subset of SPI_PS_INPUT_ADDR, the word the translation lays the pixel VGPRs out by.
//
// Cost per draw: `pixel_spec` reads six registers and tests them against a mask and value each (one compare per register),
// eight COL_FORMAT nibbles, and one AND, one offset compare and one bit test (OFFSET 0x20 with FLAT_SHADE) per interpolant;
// `vertex_spec` reads six registers and one gate word. About forty ALU operations; no allocation, no GPU work. The `src` and `def`
// of a field are table data read by the tests only.

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Sp {
    Ctx,
    Sh,
}

/// The values a primary source defines for a field: every value of its width, or a list.
#[derive(Clone, Copy, Debug)]
enum Def {
    All,
    List(&'static [u32]),
}

#[derive(Clone, Copy, Debug)]
enum Rule {
    Any,
    /// `Any` for a field that only sizes, places or paces waves (cgshdwavefields): every value is taken, nothing is read, and the replay
    /// census counts the draws that carry a nonzero value, by name (`counted_nonzero`, `reg_field_no_effect:<name>`). The counting is
    /// census only: a draw does the same mask tests as before, fewer bits of them.
    Counted,
    Gated,
    FollowAddr,
    /// VGPRS of the PS and NGG RSRC1: taken whatever the value, and it sets `Spec::vgprs` (the program's own allocation, `rdna::vgprs`) and
    /// nothing else of the spec.
    Vgprs,
    /// A field of the pixel stage's input words (SPI_BARYC_CNTL.POS_FLOAT_ULC and FRONT_FACE_ALL_BITS, SPI_PS_INPUT_CNTL.CYL_WRAP): every
    /// value its source defines is taken, and `pixel_spec` reads it into `Spec::ps_words` (the position corner, the wrapped channels) or
    /// notes it for the census (`ps_word_counts`). A value the device cannot give a form is refused by name (CYL_WRAP without per-vertex
    /// values: `rdna::translate::CYL_WRAP_UNOFFERED`).
    Words,
    Only(&'static [u32]),
}

/// One field of a stage interface register: the coverage row it closes, where it is (`addr`: the register's byte address,
/// `inst` registers `stride` bytes apart), its bits, what the decode does with it, and the refusal name for a value it does not take.
#[derive(Clone, Copy, Debug)]
#[allow(dead_code)]
struct Fld {
    row: &'static str,
    sp: Sp,
    addr: u32,
    lo: u8,
    w: u8,
    inst: u8,
    stride: u8,
    /// The values the field's source defines (`src`).
    def: Def,
    /// The primary source of the field's meaning, from the `src` module.
    src: &'static str,
    rule: Rule,
    refusal: &'static str,
}

/// What the primary source of each field says (one line each; file names are the sources' own).
mod src {
    pub const OFFSET: &str = "RADV 23.1.0 radv_pipeline_graphics.c offset_to_ps_input and Mesa main radv_shader_graphics.c radv_ps_input_type_bits (local copy r6c): OFFSET 0..31 is a parameter (FLAT_SHADE by the interpolation mode); a DEFAULT_VAL constant is OFFSET 0x20 with DEFAULT_VAL and no FLAT_SHADE; the passthrough form (\"Force parameter cache to be read in passthrough mode\") is OFFSET bit 5 ORed into the parameter number with FLAT_SHADE, so OFFSET 0x21..0x3F reads parameter OFFSET & 31 and OFFSET 0x20 with FLAT_SHADE and DEFAULT_VAL 0 reads parameter 0 as each vertex's raw value (RDNA 2 ISA 10.4.2 Table 53: v_interp_mov selects P10, P20 or P0, p1 is P10 * S + P0, p2 is P20 * S + D, with the raw values of vertices 1, 2 and 0). OFFSET 0x20 with FLAT_SHADE and DEFAULT_VAL 1..3 is the DEFAULT_VAL constant (radv_precompute_vgt_ps_inputs writes OFFSET(0x20) | DEFAULT_VAL(v) for a constant slot and radv_ps_input_type_bits ORs FLAT_SHADE on top for a flat input; radeonsi si_emit_spi_map reads OFFSET 0x20 as the default form before it reads FLAT_SHADE; the passthrough of parameter 0 is written with DEFAULT_VAL 0 only); OFFSET 0x21..0x3F without FLAT_SHADE is taken as the passthrough form (the source ties the form to OFFSET bit 5 alone: best evidence, G391); the form needs per-vertex values (fragmentShaderBarycentric or the geometry-stage route), else ps_input_passthrough_unoffered";
    pub const ROTATE: &str = "Mesa main radv_shader_graphics.c radv_ps_input_type_bits: ROTATE_PC_PTR with OFFSET bit 5 and FLAT_SHADE is \"Rotate parameter cache contents to strict vertex order\", the order of Vulkan's PerVertexKHR (Vulkan spec, Interfaces, PerVertexKHR) which the passthrough form reads (value 1, `PsWords::passthrough` 2); value 0 reads the order the game's own per-vertex programs were checked on (the same input, `PsWords::passthrough` 1; best evidence); a word that is not a passthrough input does not depend on it (RDNA 2 ISA 3.12 lists the complete state of a pixel wave and ROTATE_PC_PTR is not in it; the interpolation P0 + I * P10 + J * P20 does not depend on the order of vertices): taken, counted";
    pub const CYL: &str = "PAL SpiPsInputCntl writes CYL_WRAP (gfx10) from the pipeline's cylWrap word, PAL pipeline metadata cylWrap: \"Cylindrical wrap control\" (4 bits, bit c wraps channel c: best evidence, the field's width and name); RADV never sets it; a wrapped channel is interpolated the shorter way round [0, 1] from the per-vertex values (VK_KHR_fragment_shader_barycentric, `rdna::translate::mem::cyl_wrap_vertex`), without that feature the refusal is cyl_wrap_unoffered";
    pub const PTSPRITE: &str = "RADV radv_shader_graphics.c radv_ps_inputs (local copy r6c): the point coordinate input (VARYING_SLOT_PNTC) has PT_SPRITE_TEX and OFFSET 0x20; radeonsi si_state_shaders.cpp ORs PT_SPRITE_TEX into the word of a sprite texture coordinate and keeps its OFFSET; PAL SpiPsInputCntl writes it from a flag. The word is the point coordinate of a point: each channel by SPI_INTERP_CONTROL_0 (`PsWords::sprite`, translation PointCoord, Vulkan Interfaces: PointCoord, normalized to the size of the point with its origin in the upper left corner of the point, defined for point primitives), taken for a parameter or a constant input of a draw whose VGT_PRIMITIVE_TYPE is POINTLIST with PNT_SPRITE_ENA 1; refused by name otherwise (ps_point_coord_not_point, ps_point_sprite_disabled, ps_point_sprite_form for a passthrough input)";
    pub const DUP: &str = "SPI_PS_INPUT_CNTL.DUP (bit 18, the second-attribute block beside FP16_INTERP_MODE and ATTR0/1_VALID: Mesa gfx103.json and Linux gc_10_3_0_sh_mask.h name it, PAL SpiPsInputCntl and RADV never write it, no text read says what 1 does). Value 0 is what every driver sends. Value 1 on a 32-bit input (FP16_INTERP_MODE 0, which also keeps ATTR0_VALID and ATTR1_VALID 0): the block it belongs to is the 16-bit attribute pair and a 32-bit input has none, so the translation reads no value from it and takes it (best evidence, named `dup_32bit_inert`, G391 and G397; the same reading `ATTR1_BLOCK` gives its neighbours). Value 1 with FP16_INTERP_MODE 1: refused `ps_input_control_bits` (the 16-bit pair is where it could change a value and no text read gives that form). Not read: no AMD register guide for this generation exists on amd.com or gpuopen.com (the programming documentation page lists ISA documents only; the Southern Islands and Sea Islands register guides are on x.org and answered HTTP 403, and they are not an allowed download). Census (covspips4): 0 of 8973 pixel programs and 0 saved draws (SPI_PS_INPUT_CNTL values 0x400 and 0x14 only) set it.";
    pub const UNWRITTEN: &str = "Mesa gfx103.json names the field; neither RADV 23.1.0 (radv_pipeline_graphics.c) nor PAL (SpiPsInputCntl) sets it: RADV writes the whole word, so 0 is the value a conformant driver sends and no source defines another";
    pub const FP16: &str = "RADV radv_ps_input_type_bits (Mesa main radv_shader_graphics.c, local copy r6c) sets FP16_INTERP_MODE with ATTR0_VALID for a 16-bit input and ATTR1_VALID as well for the high half (\"must be set even if only the high 16 bits are used\"); PAL SpiPsInputCntl writes them from flags; RDNA 2 ISA 10.4.3 and 12.12 V_INTERP_P1LL_F16 (D.f32 = P10.f16 * S0.f32 + P0.f16), V_INTERP_P1LV_F16 and V_INTERP_P2_F16 (D.f16 = P20.f16 * S0.f32 + S2.f32) read the halves of the parameter dwords the vertex stage exported packed (SRC0 = {attr_word, attr_chan, attr}, attr_word picking the half). The word is `PsWords::fp16` (`pixel_fp16`): the pixel translation reads the vertex stage's 32-bit parameter dword bit-exact per vertex (the passthrough form's route, `translate::mem::fp16_params`) and applies the ISA's three formulas in f32 over the exact halves, writing the f16 half the instruction names (`translate::alu::psfp16`); a device that gives no per-vertex values refuses a smooth 16-bit input by name (`ps_input_fp16_unoffered`). Every combination of FP16_INTERP_MODE, ATTR0_VALID and ATTR1_VALID is a form: each valid bit says which half the word holds, and a program that reads a half the word does not mark valid is refused by the translation (`ps_input_fp16_half_invalid`; RADV's \"must be set\" is a driver's rule for what hardware needs, not a definition of the other values, so the PC way reads only what the word marks); with FP16_INTERP_MODE clear the two bits are inert (`pixel_input_valid_inert`, best evidence: no driver sets them for a 32-bit input). The form beside the passthrough form reads the raw per-vertex halves (P0, P10, P20 are the halves of vertices 0, 1 and 2, as a 32-bit passthrough input's are the values, RDNA 2 ISA 10.4.2 and 10.4.3), and beside a CYL_WRAP channel the exact halves of that channel's vertices 1 and 2 are taken the shorter way round from vertex 0, as a 32-bit wrapped channel's (`translate::mem::fp16_params`); best evidence, named `fp16_composition`: the two definitions compose, no text defines the pair";
    pub const ATTR1: &str = "PAL SpiPsInputCntl writes ATTR1_VALID from a flag and RADV (radv_ps_input_type_bits) sets it only with FP16_INTERP_MODE and ATTR0_VALID for a high-half 16-bit input; it is the high half of the 16-bit form (see FP16): the pixel translation reads that half only with ATTR1_VALID set and refuses a read of a half the word does not mark valid (`ps_input_fp16_half_invalid`); ATTR1_VALID without ATTR0_VALID is the 16-bit input whose only valid half is the high one, and without FP16_INTERP_MODE it is inert (`pixel_input_valid_inert`)";
    pub const ATTR1_BLOCK: &str = "Mesa gfx103.json and Linux gc_10_3_0_sh_mask.h name DUP (bit 18, taken for value 1 on a 32-bit input and refused with the 16-bit form by its own row), USE_DEFAULT_ATTR1 (20), DEFAULT_VAL_ATTR1 (22:21) and PT_SPRITE_TEX_ATTR1 (23) beside ATTR0_VALID (24) and ATTR1_VALID (25) and FP16_INTERP_MODE (19); PAL SpiPsInputCntl writes none of them and RADV 23.1.0 sets only the ATTR*_VALID and FP16 bits for a 16-bit input; the _ATTR1 fields belong to the second 16-bit attribute (the high half), which exists only with ATTR1_VALID and FP16_INTERP_MODE set. Best evidence, named (G391, `attr1_by_name`): no program text settles what the fields do beyond their names, so a word with FP16_INTERP_MODE and ATTR1_VALID takes them as the constant (USE_DEFAULT_ATTR1 with DEFAULT_VAL_ATTR1, the same four vectors as the 32-bit OFFSET 0x20 form) or the point sprite channel (PT_SPRITE_TEX_ATTR1) of the high half (`pixel_fp16`); in every other word the block bits are counted by name and inert";
    pub const VSOUT_COUNT: &str = "RADV radv_emit_hw_ngg: VS_EXPORT_COUNT = param exports - 1 and PRIM_EXPORT_COUNT = per-primitive exports, both counted from the program's own exports, which the translation reads from its exp instructions";
    pub const HALFPACK: &str = "PAL SpiVsOutConfig (pal-gfx9AbiToPipelineRegisters.h 341-366, local copy r6c) sets VS_HALF_PACK from a device setting alone (vsHalfPackThreshold against the export count): \"If the number of VS output semantics exceeds the half-pack threshold, then enable VS half-pack mode\", the same code object either way; RADV 23.1.0 never sets it. It changes how the parameter cache stores the vertex stage's exports, not what the program exports: the 32-bit forms read the same values and the 16-bit forms (FP16_INTERP_MODE, `PsWords::fp16`) read the raw parameter dwords the vertex program wrote through the per-vertex route (`translate::mem::fp16_params`), which the field does not change, so it is taken and counted (`reg_field_no_effect`)";
    pub const NOPC: &str = "RADV radv_emit_hw_ngg: NO_PC_EXPORT = the program has no parameter and no per-primitive exports; PAL SpiVsOutConfig writes it from a flag; both values follow the program's own exports";
    pub const ENA: &str = "RADV radv_compute_spi_ps_input (radv_shader_graphics.c) builds ENA from the inputs the program reads and radv_emit_ps_state (radv_cmd_buffer.c) clears the ENA bits of \"the initialized PS VGPRs that the shader doesn't use\" per draw, leaving SPI_PS_INPUT_ADDR, the layout, as it is; the translation lays the pixel VGPRs out by SPI_PS_INPUT_ADDR and gives every laid-out VGPR its value, so an ENA bit that is off for a laid-out VGPR changes only what a program that does not read it could see: ENA must be a subset of ADDR (an ENA bit outside the layout names a VGPR with no place)";
    pub const ADDR: &str = "RADV radv_compute_spi_ps_input (radv_shader_graphics.c 819-878, local copy r6c) sets PERSP_PULL_MODEL (reads_barycentric_model), ANCILLARY (sample id, shading rate, layer, fully covered) and POS_FIXED_PT (reads_pixel_coord) from the inputs read, and LINE_STIPPLE_TEX only as the dummy that \"uses the least number of initialized VGPRs\"; PAL SpiPsInputAddr writes them from pipeline flags. A layout bit lays out VGPRs; a program that never names one cannot read the value the hardware started it with (`rdna::vgprs::names_vgpr`), so every value of the four bits is taken here and the translation (`rdna::translate::psinput`) builds the value of one the program names: POS_FIXED_PT as floor(FragCoord.xy) with x in the low and y in the high 16 bits (Mesa ac_nir_lower_intrinsics_to_args.c load_pixel_coord = unpack_32_2x16; RADV radv_cmd_buffer.c 13187-13211: the integer pixel position), PERSP_PULL_MODEL as {1/W, I/W, J/W} from FragCoord.w and the center pair's barycentrics (best evidence, named `pull_model_by_name`: AMD's GL_AMD_shader_explicit_vertex_parameter gl_BaryCoordPullModelAMD is (1/W, 1/I, 1/J); refused ps_pull_model_per_sample at a per-sample stage and ps_pull_model_unoffered without barycentrics) and the SAMPLE and CENTROID barycentric pairs from Vulkan's barycentrics at the sample and the centroid; it refuses by name only ps_line_stipple_tex_read (Vulkan gives stippling to the rasterizer and no shader-visible stipple coordinate, the unit of the VGPR is in no text, and computing the hardware's counter would imitate AMD hardware: not native) and ps_ancillary_read outside a per-sample stage (only the sample id has a source: LLPC BuiltInSampleId, `pixel_spec`)";
    pub const INTERP_FLAT: &str = "RADV si_cmd_buffer.c si_emit_graphics writes FLAT_SHADE_ENA 1 once for every command buffer and PAL SpiInterpControl0 writes (shadeMode == Flat), 0 otherwise: a Vulkan interpolant is flat or smooth by its own FLAT_SHADE bit (SPI_PS_INPUT_CNTL, RADV offset_to_ps_input) under either value";
    pub const SPRITE: &str = "RADV si_cmd_buffer.c si_emit_graphics writes PNT_SPRITE_ENA 1, OVRD_X S, OVRD_Y T, OVRD_Z 0, OVRD_W 1, TOP_1 0; PAL SpiInterpControl0 (pal-gfx9AbiToPipelineRegisters.h) writes the enable and the four overrides from the pipeline metadata and PNT_SPRITE_TOP_1 only when the enable is set, as (pointCoordOrigin != UpperLeft); Mesa gfx103.json enum SPI_PNT_SPRITE_OVERRIDE 0 SEL_0, 1 SEL_1, 2 SEL_S, 3 SEL_T, 4 SEL_NONE: the fields override the channels of an input word with PT_SPRITE_TEX (SPI_PS_INPUT_CNTL) and of no other, so a draw with no such word does not depend on any value of them (taken, every value); with one they are read into `PsWords::sprite` (0.0, 1.0, PointCoord.x, PointCoord.y or 1 - PointCoord.y with TOP_1, the input's own value for SEL_NONE); a code past 4 is refused ps_point_sprite_override, the enable clear ps_point_sprite_disabled";
    pub const NUMINTERP: &str = "RADV radv_emit_fragment_shader: NUM_INTERP = the program's input count; Mesa gfx103.json NUM_INTERP[5:0]; the interpolant words are SPI_PS_INPUT_CNTL_0..31, so a count above 32 is no count";
    pub const PARAMGEN: &str = "Mesa gfx10.json names SPI_PS_IN_CONTROL bit 6 PARAM_GEN and Mesa gfx103.json, the PS5's generation, has no field there (its bits are NUM_INTERP 0..5, OFFCHIP_PARAM_EN 7, LATE_PC_DEALLOC 8, NUM_PRIM_INTERP 9..13, BC_OPTIMIZE_DISABLE 14, PS_W32_EN 15); Linux gc_10_3_0_sh_mask.h agrees; RADV radv_shader_graphics.c writes PARAM_GEN only as a GFX11 workaround and never on gfx10.3: bit 6 is no field of this hardware, so it changes nothing the program sees and is taken and counted (`reg_field_no_effect`)";
    pub const OFFCHIP: &str = "SPI_PS_IN_CONTROL.OFFCHIP_PARAM_EN (bit 7; Mesa gfx103.json and Linux gc_10_3_0_sh_mask.h). Native way taken, PS5 meaning unread (G391, G397, best evidence, named `offchip_native_way`): the name, PAL (SpiPsInControl takes it from a code object metadata flag, gfx9AbiToPipelineRegisters.h, and PAL writes nothing else about it) and the ISA (RDNA 2 ISA 10.4: a pixel program's interpolation values are only P0, P10 and P20 of the parameters the vertex program exports) say where parameters are stored, not what they are; a PC engine has no parameter cache to place and passes the vertex stage's outputs as Vulkan stage interface variables. RADV never sets it. Not read: no AMD register guide for this generation exists on amd.com or gpuopen.com (the programming documentation page lists ISA documents only; the Southern Islands and Sea Islands register guides are on x.org and answered HTTP 403, and they are not an allowed download). Every value is taken, nothing is read, and the replay census counts the draws that carry 1 (`Counted`). Census (covspips4): 0 of 8973 pixel programs and every saved draw (SPI_PS_IN_CONTROL 1..7) have it clear.";
    pub const LATEPC: &str = "RDNA 2 ISA 3.12 Initial Wave State lists the complete state of a pixel wave and LATE_PC_DEALLOC is not in it; PAL SpiPsInControl writes it from a pipeline flag and RADV never sets it; Mesa gfx103.json names it and gives it no other meaning; it paces when the parameter cache is freed, so no value a program reads depends on it";
    pub const NUMPRIM: &str = "Mesa gfx103.json NUM_PRIM_INTERP[13:9]; RADV radv_precompute_ps_inputs appends per-primitive inputs after per-vertex inputs, and radv_emit_ps_inputs counts them separately. RADV radv_precompute_vgt_ps_inputs and radv_emit_ps_inputs write OFFSET 0x20 plus DEFAULT_VAL, without FLAT_SHADE, for an input supplied by a constant. A 32-bit default needs no primitive exporter. Other tail inputs or a nonzero PRIM_EXPORT_COUNT need a native primitive producer";
    pub const BCOPT: &str = "PAL SpiPsInControl (pal-gfx9AbiToPipelineRegisters.h 316-338, local copy r6c) writes BC_OPTIMIZE_DISABLE from a pipeline flag and RADV never sets it; RDNA 2 ISA 3.12.2 lists the pixel SGPR {bc_optimize, prim_mask[14:0], lds_offset[15:0]} and radeonsi si_state_shaders.cpp (r6c, bc_optimize_for_persp / bc_optimize_for_linear) shows the bit means the prolog may take the center I/J for the centroid I/J when the whole pixel is covered. Re-read with real centroid pairs (covspips3): the translation's centroid pairs are the card's own centroid interpolation (Centroid decoration or InterpolateAtCentroid, `translate::psinput`), equal to the center's wherever the optimization applies, and the prim_mask SGPR's bc_optimize bit is 0 (\"centroid valid\"), so both values of the field give the program the same values: taken and counted (`reg_field_no_effect`)";
    pub const CNTLS: &str = "SPI_BARYC_CNTL PERSP_CENTER_CNTL, PERSP_CENTROID_CNTL, LINEAR_CENTER_CNTL and LINEAR_CENTROID_CNTL (bits 0, 4, 8, 12; Mesa gfx103.json and Linux gc_10_3_0_sh_mask.h name them and give no meaning). Native way taken, PS5 meaning unread (G391, G397, best evidence, named `baryc_cntl_native_way`): the translation builds each barycentric pair the program lays out (SPI_PS_INPUT_ADDR bits 0..2 and 4..6, RDNA 2 ISA 10.4 and 3.12) at the location the pair is named for, which is what Vulkan's fixed function does (`psinput`: CENTER, CENTROID, SAMPLE), so a bit of this register that only chooses between the hardware's pairs has no PC counterpart and changes nothing the translation builds. Evidence for that reading: PAL writes only POS_FLOAT_LOCATION and FRONT_FACE_ALL_BITS (gfx9AbiToPipelineRegisters.h SpiBarycCntl), RADV radv_emit_rasterization_samples writes the four bits as 0, Mesa radeonsi commit 5edcb682 stopped setting them (\\\"The centroid / center interpolation related bits have different meanings as of SI\\\") and instead lays out separate CENTER and CENTROID pairs in SPI_PS_INPUT_ADDR, which is the layout the translation reads; the RDNA 2 ISA text does not mention them. Not read: no AMD register guide for this generation exists on amd.com or gpuopen.com (the programming documentation page lists ISA documents only; the Southern Islands and Sea Islands register guides are on x.org and answered HTTP 403, and they are not an allowed download). Every value is taken, nothing is read, and the replay census counts the draws that carry 1 (`Counted`). Census (covspips4): 0 of 8973 pixel programs and 0 saved draws set one.";
    pub const ULC: &str = "Mesa radeonsi si_shader_ps (23.1, si_state_shaders.cpp) writes SPI_BARYC_CNTL POS_FLOAT_ULC(info->base.fs.pixel_center_integer): 1 puts the upper-left corner of the pixel in the position VGPRs (GLSL pixel_center_integer: FragCoord.xy a half pixel below Vulkan's pixel-center FragCoord), 0 the center; RADV never sets it";
    pub const POSLOC: &str = "RADV radv_emit_rasterization_samples (radv_cmd_buffer.c 4978-4982, local copy r6c): POS_FLOAT_LOCATION 2 only when ps_iter_samples > 1 (the pixel shader runs per sample), else 0; PAL writes it from pipeline metadata; Mesa gfx103.json names the field and has no enum of its values (read). So 2 is the position at the sample, which is what Vulkan's FragCoord is under sample shading (\"reflect the location of one of the samples corresponding to the shader invocation\"), and 0, the value of every other draw, is the pixel's own position: at a per-sample stage the position VGPRs are the pixel centre (`PsWords::pos_center`: floor(FragCoord.xy) + 0.5, the corner with POS_FLOAT_ULC; best evidence, named: the field's default 0 is the per-pixel value, G391); POS_Z and POS_W named by such a stage have no pixel-centre value (Vulkan's depth and w are the sample's) and are refused ps_pos_center_depth_per_sample; 1, 3 and every other pairing are refused";
    pub const FFALL: &str = "Value 0, the float sign: Mesa (main, src/amd/common/nir/ac_nir_lower_intrinsics_to_args.c) lowers load_front_face to a float compare `0 < VGPR` (nir_fgt_imm) and load_front_face_fsign to the VGPR itself, and RADV (radv_emit_rast_samples_state) writes FRONT_FACE_ALL_BITS(0): +1.0 front, -1.0 back, the form the translation builds from FrontFacing. Value 1 (the game's own, and RADV 23.1.0's): the name says every bit of the VGPR is the facing, so all ones for a front face and zero for a back face, a form an integer nonzero test reads (older Mesa read value 1 so: the previous commits switching radv and radeonsi to value 0, hashes aee0c7274 and 43fca7ff, whose pages could not be fetched in this round). The game's own pixel programs read it that way: of the 32 distinct pixel programs of the three saved stores that name the front face VGPR in their input address and use it in code, 31 test it first with v_cmp_lg_u32 0, v (integer not equal zero) and none with a float compare (v_cmp_*_f32); the one other first mention is an SDWA v_max_f32 operand the disassembler cannot place, not a front face test. Each value gets its own form (PsWords::front_all_bits), counted by value (ps_front_face_bits:<v>)";
    pub const IDX: &str = "Mesa gfx103.json enum SPI_SHADER_FORMAT (0 NONE, 1 1COMP, 2 2COMP, 3 4COMPRESS, 4 4COMP); RADV radv_shader_graphics.c radv_precompute_registers_hw_vs (radv_emit_hw_ngg) writes IDX0 1COMP, or 2COMP when a layer, viewport index or shading rate is exported per primitive (the second dword is the per-primitive layer, viewport index and shading rate): the PC route for 2COMP is a stage the translation does not build (VK_EXT_mesh_shader PerPrimitiveEXT or a geometry stage; Vulkan's vertex-stage Layer and ViewportIndex are per vertex), and no source defines a primitive export in the other formats, so they stay refused";
    pub const POS: &str = "Mesa gfx103.json enum SPI_SHADER_FORMAT (0 NONE, 1 1COMP, 2 2COMP, 3 4COMPRESS, 4 4COMP: no other value is named); RADV radv_shader_graphics.c radv_emit_hw_ngg (radv_precompute_registers_hw_vs) writes only NONE or 4COMP for every position slot, 4COMP from the number of position exports the program makes; RDNA 2 ISA Table 56 defines a position export as x, y, z, w, and no read source says what a 1 or 2 component or compressed position export puts in the other channels, so those values (1, 2, 3) stay refused; NONE and 4COMP are taken at POS1..POS4 (the exports after POS0 land by PA_CL_VS_OUT_CNTL, `posexport`, and no vector of it lands in POS4); POS0 is the position itself and stays 4COMP";
    pub const COL: &str = "Mesa gfx103.json enum SPI_SHADER_EX_FORMAT (0 ZERO, 1 32_R, 2 32_GR, 3 32_AR, 4 FP16_ABGR, 5 UNORM16_ABGR, 6 SNORM16_ABGR, 7 UINT16_ABGR, 8 SINT16_ABGR, 9 32_ABGR): the export format of each colour slot, which the translation reads (MrtSpec.export_format)";
    pub const SIZING: &str = "RDNA 2 ISA 3.12 Initial Wave State lists the complete state of a wave and none of this field is in it: it sizes or places waves, or sizes the parameter cache for exports the program makes";
    pub const VGPRS: &str = "LLVM AMDGPUUsage GRANULATED_WORKITEM_VGPR_COUNT (GFX10-GFX12: max(0, ceil(vgprs_used / g) - 1), g 4 wave64 / 8 wave32) and RDNA 2 ISA 3.6.1 (an M0-relative VGPR index at or past the allocation reads VGPR0 or drops the write): the field is the program's own VGPR allocation, which the translation of an M0-relative access checks against (`Spec::vgprs`); RDNA 2 ISA 3.12 Initial Wave State has none of it, so no other part of the spec depends on it";
    pub const GATE: &str = "Mesa gfx103.json enums VGT_STAGES_*_EN name the stages; PAL and RADV write only the active stage's registers (RADV radv_emit_hw_ngg writes the NGG stage's program to the ES register and its resources to the GS registers; PAL AbiRegisters fill a stage's registers only when the pipeline has the stage) and VGT_SHADER_STAGES_EN is the documented enable of each stage (Mesa enums VGT_STAGES_*_EN), so a register of a stage that VGT_SHADER_STAGES_EN keeps off is not read by the decode and cannot act; a draw that turns one of those stages on is refused `legacy_stage_enabled`";
    pub const CUGRP: &str = "RDNA 2 ISA 3.12 Initial Wave State lists the complete state of a wave and CU_GROUP_DISABLE (pixel) and CU_GROUP_ENABLE (NGG) are not in it; PAL pal-gfx9AbiToPipelineRegisters.h writes them from its device settings (gsCuGroupEnabled, numPsWavesSoftGroupedPerCu: scheduling settings, not pipeline results); Mesa gfx103.json names them; they place waves on compute units, so no result of a draw depends on them";
    pub const FLOAT: &str = "RDNA 2 ISA 3.5 Table 4 and 6.4 Table 24 (MODE: FP_ROUND [1:0] single and [3:2] double and half, 0 nearest even, 1 +infinity, 2 -infinity, 3 toward zero; FP_DENORM [5:4] and [7:6], 0 flush input and output, 1 allow input only, 2 allow output only, 3 allow both; DX10_CLAMP; IEEE; FP16_OVFL) and 3.12.1 Table 6 (initialised from SPI_SHADER_PGM_RSRC1_*.FLOAT_MODE, DX10_CLAMP, IEEE_MODE, FP16_OVFL; Mesa gfx103.json field positions): every one of the four fields is carried in `Spec::float_mode` (`rdna::translate::floatmode::FloatMode::from_rsrc1`), which makes the module's Vulkan float controls (SPV_KHR_float_controls RoundingModeRTE and RTZ, DenormPreserve, DenormFlushToZero, SignedZeroInfNanPreserve; Vulkan precision text) and the DX10_CLAMP 0 NaN pass-through; FLOAT_MODE takes the sixteen values whose four two-bit groups are each 0 or 3 (a value Vulkan has a mode for), and the values Vulkan has no mode for stay refused by name (FloatMode::refusal: float_round_directed for FP_ROUND 1 or 2, float_denorm_partial for FP_DENORM 1 or 2: no program of the game's files sets either, covspish2 census, and Vulkan float controls offer only RTE and RTZ and DenormPreserve or DenormFlushToZero per width); IEEE_MODE 1 (the signaling NaN quieting of V_MIN/V_MAX_F32 and the ignored OMOD, ISA 3.5, 6.2.2, 12.7) and FP16_OVFL 1 (the clamp of an overflowed f16 result to +/-MAX_FP16, ISA 3.5) are translation rules and take both values; what the device offers of those modes is judged at module load (`spirv_code::float_check`); RADV radv_postprocess_config writes DX10_CLAMP 1 and the shader's own FLOAT_MODE";
    pub const FWD: &str = "LLVM AMDGPUUsage rsrc1.txt FWD_PROGRESS (GFX10-GFX12): 0 executes SIMD wavefronts oldest first, 1 executes them so that wavefronts make some forward progress; it is a wave scheduling policy, RDNA 2 ISA 3.12 Initial Wave State has no state from it, Mesa gfx103.json names it and RADV never sets it: every value is taken, nothing is read, and the replay census counts the draws that carry 1 (`Counted`)";
    pub const PROVOKE: &str = "RDNA 2 ISA 3.12.2 pixel SGPRs: LOAD_PROVOKING_VTX adds the provoking vertex as one more SGPR; the translation initialises none";
    pub const MEMORD: &str = "LLVM AMDGPUUsage MEM_ORDERED: 0 or 1 only changes the order in which s_waitcnt's vmcnt counts loads and samples completing; RADV writes 1 for gfx10 on; the translation takes s_waitcnt as a nop (rdna translate/alu.rs): every access completes before its result is used, so no counter order is observable";
    pub const PRIO: &str = "RDNA 2 ISA 4.1 S_SETPRIO: priority 0 lowest to 3 highest, scheduling only; LLVM AMDGPUUsage PRIORITY: the wavefront's starting priority; the translation takes s_setprio as a nop (rdna translate/alu.rs)";
    pub const PRIV: &str = "LLVM AMDGPUUsage PRIV (the same-named field of SPI_SHADER_PGM_RSRC1_*, Mesa gfx103.json): start in privilege trap handler mode, must be 0; RADV never sets it";
    pub const EXCP: &str = "RDNA 2 ISA 3.10 (\"If trap_en == 0, all traps and exceptions are ignored\"; STATUS.TRAP_EN is the trap handler being present) and 3.12.1 Table 6 (MODE.EXCP_EN initialised from SPI_SHADER_PGM_RSRC2_*.excp_en; MODE[20:12] is readable with s_getreg, 5.8): with TRAP_PRESENT 0 every value is taken and carried in `FloatMode::excp_en`, which `s_getreg_b32` of MODE reads back exactly (`FloatMode::mode_register`); Vulkan raises no float exceptions (precision text: exceptions are never raised); with TRAP_PRESENT 1 and a nonzero EXCP_EN a handler would run, its code is system code no source defines, so the draw is refused `excp_en_with_trap_handler`; RADV sets bit 8 only with a trap handler";
    pub const COLLISION: &str = "RDNA 2 ISA 3.12.2 places the enabled POPS inputs after the user data and prim-mask SGPR. Native translation proves the GFX10.3 wave wait or refuses a read of guest collision state";
    pub const SCRATCH: &str = "RDNA 2 ISA 3.12.2: SCRATCH_EN adds the scratch offset SGPR; RADV sets it when the program uses scratch (scratch_bytes_per_wave > 0); the translation has no scratch ring";
    pub const SHARED: &str = "RDNA 2 ISA 3.6.5 (wave64 only: shared VGPRs \"logically occupy the VGPR addresses immediately following the private VGPRs\", shared between the two halves of a wave64) and the register tables (Mesa gfx103.json SHARED_VGPR_CNT [31:28]): every value is taken and carried in `Allocation::shared`; the translation keeps one private register per lane, so a wave64 program that names a VGPR at or past its private allocation while the count is nonzero is refused `shared_vgpr_access` (the ISA does not say how the two halves of one instruction order a write and a read of the shared register); every other program does not touch them and reads and writes what it did before";
    pub const TRAP: &str = "RADV radv_postprocess_config: TRAP_PRESENT when a trap handler shader exists; both values pass here and the translation refuses s_trap itself (translate::RSRC2_TRAP_PRESENT)";
    pub const WAVECNT: &str = "RDNA 2 ISA 3.12.2 pixel SGPRs: WAVE_CNT_EN adds {ps_wave_id, ps_wave_index} as an SGPR; the translation initialises none";
    pub const MEMBASE: &str = "RADV radv_emit_hw_ngg writes the NGG program address to SPI_SHADER_PGM_LO_ES (va >> 8) and the resources to RSRC1_GS and RSRC2_GS; it writes no GS program address, so the ES_GS and GS high words are not the NGG program's; radeonsi si_state_shaders.cpp (si_shader_gs, si_shader_ngg path) writes the GFX10 merged ES-GS program to R_00B320 (SPI_SHADER_PGM_LO_ES) and R_00B210 only below GFX10, and R_00B220/R_00B224 only in the pre-GFX9 GS branch, while Linux gc_10_3_0_offset.h names mmSPI_SHADER_PGM_LO_ES_GS/HI_ES_GS and LO_GS/HI_GS apart from LO_ES/HI_ES: with VGT_SHADER_STAGES_EN keeping every legacy stage off (a draw that turns one on is refused `legacy_stage_enabled`) the two high words are not read by the decode and cannot act, written or not";
    pub const GSCOMP: &str = "RADV radv_postprocess_config and radeonsi si_state_shaders.cpp (si_shader_gs): GS_VGPR_COMP_CNT 3 when the program uses InvocationID, 2 PrimitiveID, 1 the vertex offsets 2 and 3, else 0, and the offsets 4 and 5 force VGPR[0:4] whatever the count (\"GS_VGPR_COMP_CNT is ignored\"): VGPR0 holds offsets 0 and 1, VGPR1 offsets 2 and 3, VGPR2 the primitive id, VGPR3 the invocation id, at fixed registers, and the count only says how many of them are loaded, so the registers loaded under n are a prefix of those loaded under 3; the translation gives the vertex stage no value in v0..v4 and v5 (vertex id) and v8 (instance id) sit past them whatever the count (rdna translate/mem.rs stage_inputs): every value 0..3 is taken, a program written for n reads only what it also gets here";
    pub const WGP: &str = "LLVM AMDGPUUsage WGP_MODE (gfx10): 0 executes work-groups in CU wavefront execution mode, 1 in WGP mode; RADV writes either (radv_should_use_wgp_mode); where a group runs is placement, the translation's workgroup memory and barriers are Vulkan's";
    pub const ESCOMP: &str = "radeonsi si_state_shaders.cpp si_get_vs_vgpr_comp_cnt (GFX10 ES: the VGPRs are VertexID, UserVGPR1, UserVGPR2 or VSPrimID, UserVGPR3 or InstanceID, loaded in that order up to the count) and RADV radv_postprocess_config (3 when a vertex program needs the instance id, else 0): VGPR5 holds the vertex id and VGPR8 the instance id, the two the translation gives (rdna translate/mem.rs stage_inputs), so 0 and 3 are taken; 1 and 2 load UserVGPR1 and UserVGPR2, whose values no source gives (and 2 may carry VSPrimID), so they are refused by name";
    pub const LDS: &str = "RDNA 2 ISA 3.6.6 (\"All accesses to LDS are restricted to the space allocated\": the size bounds LDS accesses and nothing else) and the translation (rdna translate/mem.rs `ds`: a vertex or pixel stage has no workgroup memory, a DS access to LDS is a translator warning, which the store records as translator_warning so the program is not run; only ds_swizzle, ds_permute, ds_bpermute and the addtid spill forms translate, none reads LDS): every LDS_SIZE value is taken, since no program the engine runs reads the allocation; RADV radv_postprocess_config writes the program's own LDS blocks";
    pub const SGPRS: &str = "LLVM AMDGPUUsage rsrc1.txt GRANULATED_WAVEFRONT_SGPR_COUNT: \"GFX10-GFX12 Reserved, must be 0. (128 SGPRs always allocated.)\" (Mesa gfx103.json SGPRS [9:6]); no SGPR count depends on the field on this generation, RDNA 2 ISA 3.6.2 gives every wave the same fixed SGPRs, and 3.12 Initial Wave State has none of it";
    pub const EXTRALDS: &str = "RDNA 2 ISA 3.12.2 pixel shader SGPR order and 3.6.6 (LDS accesses are restricted to the allocated space): the extra LDS the pixel stage is given (Mesa gfx103.json EXTRA_LDS_SIZE [15:8]) bounds LDS accesses and holds the parameters of parameter interpolation, whose results the translation takes from the interpolant inputs; a pixel stage has no workgroup memory in the translation (rdna translate/mem.rs `ds`: an LDS access is a translator warning the store refuses), so no program the engine runs reads the allocation";
    pub const OCLDS: &str = "RDNA 2 ISA 3.12.2 Geometry Shader table: SGPR 4 is the off-chip LDS base [31:0], enabled by SPI_SHADER_PGM_RSRC2_GS.oc_lds_en, and the user data follow at SGPR 8 whatever the enables are (no other register moves); RADV sets it only for tessellation evaluation (radv_postprocess_config). One program of the game's files sets it (the tessellation test's domain shader, covspish2 census): both values are taken, the bit is kept in the stage's spec (`translate::RSRC2_NGG_OC_LDS_EN`), and a program that reads SGPR 4 is refused ngg_offchip_lds_base_read, since no stage of the engine writes an off-chip LDS (a draw with a tessellation stage is refused by the stage gate)";
}

const UP_TO_32: [u32; 33] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32];
/// The FLOAT_MODE values (MODE[7:0], RDNA 2 ISA 3.5 Table 4) the translation has a Vulkan float control for: FP_ROUND and FP_DENORM of both widths each
/// 0 or 3 (nearest even or toward zero; flush or preserve), the sixteen values `FloatMode::refusal` takes (the game's own 0xC0 first: the test baseline) (`float_round_directed`, `float_denorm_partial`
/// for the rest).
const FLOAT_MODE_TAKEN: [u32; 16] = [0xC0, 0x00, 0x03, 0x0C, 0x0F, 0x30, 0x33, 0x3C, 0x3F, 0xC3, 0xCC, 0xCF, 0xF0, 0xF3, 0xFC, 0xFF];

const UP_TO_63: [u32; 64] = {
    let mut all = [0u32; 64];
    let mut n = 0;
    while n < 64 {
        all[n] = n as u32;
        n += 1;
    }
    all
};
const UP_TO_9: [u32; 10] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9];

/// SPI_PS_INPUT_CNTL_0 (`mmSPI_PS_INPUT_CNTL_0` 0x0191, Linux `gc_10_3_0_offset.h`), SPI_PS_INPUT_ENA 0x286CC, SPI_INTERP_CONTROL_0
/// 0x286D4, SPI_BARYC_CNTL 0x286E0 and the three export formats, as Mesa `gfx103.json` `register_mappings` has them. The stage
/// registers the decode already reads (`SPI_PS_IN_CONTROL`, `SPI_PS_INPUT_ADDR`, `SPI_SHADER_COL_FORMAT`, `*_RSRC2`) are above.
const SPI_PS_INPUT_ENA: u32 = ctx_addr(0x01b3);
/// `mmSPI_BARYC_CNTL` 0x286E0.
const SPI_BARYC_CNTL: u32 = ctx_addr(0x01b8);
/// `mmSPI_INTERP_CONTROL_0` 0x286D4: FLAT_SHADE_ENA, PNT_SPRITE_ENA, the four PNT_SPRITE_OVRD channels and PNT_SPRITE_TOP_1.
const SPI_INTERP_CONTROL_0: u32 = ctx_addr(0x01b5);
/// The POINTLIST value of VGT_PRIMITIVE_TYPE (enum VGT_DI_PRIM_TYPE).
const VGT_POINTLIST: u32 = 1;
const SPI_VS_OUT_CONFIG: u32 = ctx_addr(0x01b1);
/// The stage fields of `VGT_SHADER_STAGES_EN` (bits 7:0: LS_EN, HS_EN, ES_EN, GS_EN, VS_EN) that name a stage the draw lane does not run, as a
/// mask: all of them but bit 4 (ES_EN value 2, `ES_STAGE_REAL`, with bit 3 clear). ES_STAGE_REAL is what Mesa programs for a plain NGG vertex draw
/// (radv `radv_emit_vgt_shader_config_gfx`: `else if (key->ngg) stages |= S_028B54_ES_EN(V_028B54_ES_STAGE_REAL)`; radeonsi `si_state_shaders.cpp`:
/// `ES_EN(es_stage == MESA_SHADER_TESS_EVAL ? ES_STAGE_DS : ES_STAGE_REAL)`), and radv writes that NGG stage's program to the ES program registers
/// (`radv_emit_hw_ngg`), the registers `vertex_spec` reads: the same stage as with ES_EN 0. ES_STAGE_DS (1, a tessellation evaluation shader in the ES
/// slot) and the reserved 3 stay a stage the lane does not run.
const VGT_STAGES_LEGACY: u32 = 0xEF;
const VGT_STAGES_PRIMGEN_EN: u32 = 1 << 13;
/// VGT_SHADER_STAGES_EN.GS_EN (bit 5, Mesa `gfx103.json`).
const VGT_STAGES_GS_EN: u32 = 1 << 5;
/// VGT_GS_OUT_PRIM_TYPE (context 0x28A6C).
const VGT_GS_OUT_PRIM_TYPE: u32 = ctx_addr(0x029b);
/// The refusal of a draw whose VGT_SHADER_STAGES_EN names a stage the draw lane does not run, or has no NGG.
const LEGACY_STAGE_ENABLED: &str = "legacy_stage_enabled";

/// The fields of the round, by coverage row.
static FIELDS: &[Fld] = &[
    Fld { row: "ctx-0300", sp: Sp::Ctx, addr: 0x28644, lo: 0, w: 6, inst: 20, stride: 4, def: Def::All, src: src::OFFSET, rule: Rule::Only(&UP_TO_63), refusal: "ps_input_offset" },
    Fld { row: "ctx-0303", sp: Sp::Ctx, addr: 0x28644, lo: 11, w: 1, inst: 20, stride: 4, def: Def::All, src: src::ROTATE, rule: Rule::Counted, refusal: "" },
    Fld { row: "ctx-0304", sp: Sp::Ctx, addr: 0x28644, lo: 13, w: 4, inst: 20, stride: 4, def: Def::All, src: src::CYL, rule: Rule::Words, refusal: "ps_input_control_bits" },
    Fld { row: "ctx-0305", sp: Sp::Ctx, addr: 0x28644, lo: 17, w: 1, inst: 20, stride: 4, def: Def::List(&[0, 1]), src: src::PTSPRITE, rule: Rule::Words, refusal: "ps_input_control_bits" },
    Fld { row: "ctx-0306", sp: Sp::Ctx, addr: 0x28644, lo: 18, w: 1, inst: 20, stride: 4, def: Def::List(&[0, 1]), src: src::DUP, rule: Rule::Words, refusal: "ps_input_control_bits" },
    Fld { row: "ctx-0307", sp: Sp::Ctx, addr: 0x28644, lo: 19, w: 1, inst: 20, stride: 4, def: Def::List(&[0, 1]), src: src::FP16, rule: Rule::Words, refusal: "ps_input_control_bits" },
    Fld { row: "ctx-0308", sp: Sp::Ctx, addr: 0x28644, lo: 20, w: 1, inst: 20, stride: 4, def: Def::All, src: src::ATTR1_BLOCK, rule: Rule::Counted, refusal: "" },
    Fld { row: "ctx-0309", sp: Sp::Ctx, addr: 0x28644, lo: 21, w: 2, inst: 20, stride: 4, def: Def::All, src: src::ATTR1_BLOCK, rule: Rule::Counted, refusal: "" },
    Fld { row: "ctx-0310", sp: Sp::Ctx, addr: 0x28644, lo: 23, w: 1, inst: 20, stride: 4, def: Def::All, src: src::ATTR1_BLOCK, rule: Rule::Counted, refusal: "" },
    Fld { row: "ctx-0311", sp: Sp::Ctx, addr: 0x28644, lo: 24, w: 1, inst: 20, stride: 4, def: Def::List(&[0, 1]), src: src::FP16, rule: Rule::Words, refusal: "ps_input_control_bits" },
    Fld { row: "ctx-0312", sp: Sp::Ctx, addr: 0x28644, lo: 25, w: 1, inst: 20, stride: 4, def: Def::List(&[0, 1]), src: src::ATTR1, rule: Rule::Words, refusal: "ps_input_control_bits" },
    Fld { row: "ctx-0313", sp: Sp::Ctx, addr: 0x28694, lo: 0, w: 6, inst: 12, stride: 4, def: Def::All, src: src::OFFSET, rule: Rule::Only(&UP_TO_63), refusal: "ps_input_offset" },
    Fld { row: "ctx-0316", sp: Sp::Ctx, addr: 0x28694, lo: 11, w: 1, inst: 12, stride: 4, def: Def::All, src: src::ROTATE, rule: Rule::Counted, refusal: "" },
    Fld { row: "ctx-0317", sp: Sp::Ctx, addr: 0x28694, lo: 18, w: 1, inst: 12, stride: 4, def: Def::List(&[0, 1]), src: src::DUP, rule: Rule::Words, refusal: "ps_input_control_bits" },
    Fld { row: "ctx-0318", sp: Sp::Ctx, addr: 0x28694, lo: 19, w: 1, inst: 12, stride: 4, def: Def::List(&[0, 1]), src: src::FP16, rule: Rule::Words, refusal: "ps_input_control_bits" },
    Fld { row: "ctx-0319", sp: Sp::Ctx, addr: 0x28694, lo: 20, w: 1, inst: 12, stride: 4, def: Def::All, src: src::ATTR1_BLOCK, rule: Rule::Counted, refusal: "" },
    Fld { row: "ctx-0320", sp: Sp::Ctx, addr: 0x28694, lo: 21, w: 2, inst: 12, stride: 4, def: Def::All, src: src::ATTR1_BLOCK, rule: Rule::Counted, refusal: "" },
    Fld { row: "ctx-0321", sp: Sp::Ctx, addr: 0x28694, lo: 24, w: 1, inst: 12, stride: 4, def: Def::List(&[0, 1]), src: src::FP16, rule: Rule::Words, refusal: "ps_input_control_bits" },
    Fld { row: "ctx-0322", sp: Sp::Ctx, addr: 0x28694, lo: 25, w: 1, inst: 12, stride: 4, def: Def::List(&[0, 1]), src: src::ATTR1, rule: Rule::Words, refusal: "ps_input_control_bits" },
    Fld { row: "ctx-0323", sp: Sp::Ctx, addr: 0x286C4, lo: 1, w: 5, inst: 1, stride: 0, def: Def::All, src: src::VSOUT_COUNT, rule: Rule::Any, refusal: "" },
    Fld { row: "ctx-0324", sp: Sp::Ctx, addr: 0x286C4, lo: 6, w: 1, inst: 1, stride: 0, def: Def::All, src: src::HALFPACK, rule: Rule::Counted, refusal: "" },
    Fld { row: "ctx-0325", sp: Sp::Ctx, addr: 0x286C4, lo: 7, w: 1, inst: 1, stride: 0, def: Def::List(&[0, 1]), src: src::NOPC, rule: Rule::Only(&[0, 1]), refusal: "spi_vs_out_config" },
    Fld { row: "ctx-0326", sp: Sp::Ctx, addr: 0x286C4, lo: 8, w: 5, inst: 1, stride: 0, def: Def::All, src: src::VSOUT_COUNT, rule: Rule::Any, refusal: "" },
    Fld { row: "ctx-0327", sp: Sp::Ctx, addr: 0x286CC, lo: 0, w: 1, inst: 1, stride: 0, def: Def::All, src: src::ENA, rule: Rule::FollowAddr, refusal: "ps_input_ena" },
    Fld { row: "ctx-0328", sp: Sp::Ctx, addr: 0x286CC, lo: 1, w: 1, inst: 1, stride: 0, def: Def::All, src: src::ENA, rule: Rule::FollowAddr, refusal: "ps_input_ena" },
    Fld { row: "ctx-0329", sp: Sp::Ctx, addr: 0x286CC, lo: 2, w: 1, inst: 1, stride: 0, def: Def::All, src: src::ENA, rule: Rule::FollowAddr, refusal: "ps_input_ena" },
    Fld { row: "ctx-0330", sp: Sp::Ctx, addr: 0x286CC, lo: 3, w: 1, inst: 1, stride: 0, def: Def::All, src: src::ENA, rule: Rule::FollowAddr, refusal: "ps_input_ena" },
    Fld { row: "ctx-0331", sp: Sp::Ctx, addr: 0x286CC, lo: 4, w: 1, inst: 1, stride: 0, def: Def::All, src: src::ENA, rule: Rule::FollowAddr, refusal: "ps_input_ena" },
    Fld { row: "ctx-0332", sp: Sp::Ctx, addr: 0x286CC, lo: 5, w: 1, inst: 1, stride: 0, def: Def::All, src: src::ENA, rule: Rule::FollowAddr, refusal: "ps_input_ena" },
    Fld { row: "ctx-0333", sp: Sp::Ctx, addr: 0x286CC, lo: 6, w: 1, inst: 1, stride: 0, def: Def::All, src: src::ENA, rule: Rule::FollowAddr, refusal: "ps_input_ena" },
    Fld { row: "ctx-0334", sp: Sp::Ctx, addr: 0x286CC, lo: 7, w: 1, inst: 1, stride: 0, def: Def::All, src: src::ENA, rule: Rule::FollowAddr, refusal: "ps_input_ena" },
    Fld { row: "ctx-0335", sp: Sp::Ctx, addr: 0x286CC, lo: 8, w: 1, inst: 1, stride: 0, def: Def::All, src: src::ENA, rule: Rule::FollowAddr, refusal: "ps_input_ena" },
    Fld { row: "ctx-0336", sp: Sp::Ctx, addr: 0x286CC, lo: 9, w: 1, inst: 1, stride: 0, def: Def::All, src: src::ENA, rule: Rule::FollowAddr, refusal: "ps_input_ena" },
    Fld { row: "ctx-0337", sp: Sp::Ctx, addr: 0x286CC, lo: 10, w: 1, inst: 1, stride: 0, def: Def::All, src: src::ENA, rule: Rule::FollowAddr, refusal: "ps_input_ena" },
    Fld { row: "ctx-0338", sp: Sp::Ctx, addr: 0x286CC, lo: 11, w: 1, inst: 1, stride: 0, def: Def::All, src: src::ENA, rule: Rule::FollowAddr, refusal: "ps_input_ena" },
    Fld { row: "ctx-0339", sp: Sp::Ctx, addr: 0x286CC, lo: 12, w: 1, inst: 1, stride: 0, def: Def::All, src: src::ENA, rule: Rule::FollowAddr, refusal: "ps_input_ena" },
    Fld { row: "ctx-0340", sp: Sp::Ctx, addr: 0x286CC, lo: 13, w: 1, inst: 1, stride: 0, def: Def::All, src: src::ENA, rule: Rule::FollowAddr, refusal: "ps_input_ena" },
    Fld { row: "ctx-0341", sp: Sp::Ctx, addr: 0x286CC, lo: 14, w: 1, inst: 1, stride: 0, def: Def::All, src: src::ENA, rule: Rule::FollowAddr, refusal: "ps_input_ena" },
    Fld { row: "ctx-0342", sp: Sp::Ctx, addr: 0x286CC, lo: 15, w: 1, inst: 1, stride: 0, def: Def::All, src: src::ENA, rule: Rule::FollowAddr, refusal: "ps_input_ena" },
    Fld { row: "ctx-0346", sp: Sp::Ctx, addr: 0x286D0, lo: 3, w: 1, inst: 1, stride: 0, def: Def::List(&[0, 1]), src: src::ADDR, rule: Rule::Words, refusal: "ps_input_addr_bit" },
    Fld { row: "ctx-0350", sp: Sp::Ctx, addr: 0x286D0, lo: 7, w: 1, inst: 1, stride: 0, def: Def::List(&[0, 1]), src: src::ADDR, rule: Rule::Words, refusal: "ps_input_addr_bit" },
    Fld { row: "ctx-0356", sp: Sp::Ctx, addr: 0x286D0, lo: 13, w: 1, inst: 1, stride: 0, def: Def::List(&[0, 1]), src: src::ADDR, rule: Rule::Words, refusal: "ps_input_addr_bit" },
    Fld { row: "ctx-0358", sp: Sp::Ctx, addr: 0x286D0, lo: 15, w: 1, inst: 1, stride: 0, def: Def::List(&[0, 1]), src: src::ADDR, rule: Rule::Words, refusal: "ps_input_addr_bit" },
    Fld { row: "ctx-0359", sp: Sp::Ctx, addr: 0x286D4, lo: 0, w: 1, inst: 1, stride: 0, def: Def::List(&[0, 1]), src: src::INTERP_FLAT, rule: Rule::Only(&[1, 0]), refusal: "ps_interp_control" },
    Fld { row: "ctx-0360", sp: Sp::Ctx, addr: 0x286D4, lo: 1, w: 1, inst: 1, stride: 0, def: Def::List(&[0, 1]), src: src::SPRITE, rule: Rule::Words, refusal: "ps_interp_control" },
    Fld { row: "ctx-0361", sp: Sp::Ctx, addr: 0x286D4, lo: 2, w: 3, inst: 1, stride: 0, def: Def::List(&[0, 1, 2, 3, 4]), src: src::SPRITE, rule: Rule::Words, refusal: "ps_interp_control" },
    Fld { row: "ctx-0362", sp: Sp::Ctx, addr: 0x286D4, lo: 5, w: 3, inst: 1, stride: 0, def: Def::List(&[0, 1, 2, 3, 4]), src: src::SPRITE, rule: Rule::Words, refusal: "ps_interp_control" },
    Fld { row: "ctx-0363", sp: Sp::Ctx, addr: 0x286D4, lo: 8, w: 3, inst: 1, stride: 0, def: Def::List(&[0, 1, 2, 3, 4]), src: src::SPRITE, rule: Rule::Words, refusal: "ps_interp_control" },
    Fld { row: "ctx-0364", sp: Sp::Ctx, addr: 0x286D4, lo: 11, w: 3, inst: 1, stride: 0, def: Def::List(&[0, 1, 2, 3, 4]), src: src::SPRITE, rule: Rule::Words, refusal: "ps_interp_control" },
    Fld { row: "ctx-0365", sp: Sp::Ctx, addr: 0x286D4, lo: 14, w: 1, inst: 1, stride: 0, def: Def::List(&[0, 1]), src: src::SPRITE, rule: Rule::Words, refusal: "ps_interp_control" },
    Fld { row: "ctx-0366", sp: Sp::Ctx, addr: 0x286D8, lo: 0, w: 6, inst: 1, stride: 0, def: Def::List(&[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32]), src: src::NUMINTERP, rule: Rule::Only(&UP_TO_32), refusal: "ps_in_control_count" },
    Fld { row: "ctx-0367", sp: Sp::Ctx, addr: 0x286D8, lo: 7, w: 1, inst: 1, stride: 0, def: Def::All, src: src::OFFCHIP, rule: Rule::Counted, refusal: "" },
    Fld { row: "ctx-0368", sp: Sp::Ctx, addr: 0x286D8, lo: 8, w: 1, inst: 1, stride: 0, def: Def::All, src: src::LATEPC, rule: Rule::Counted, refusal: "" },
    Fld { row: "ctx-0369", sp: Sp::Ctx, addr: 0x286D8, lo: 9, w: 5, inst: 1, stride: 0, def: Def::All, src: src::NUMPRIM, rule: Rule::Words, refusal: PRIM_INTERP_PRODUCER_UNSUPPORTED },
    Fld { row: "ctx-0370", sp: Sp::Ctx, addr: 0x286D8, lo: 14, w: 1, inst: 1, stride: 0, def: Def::All, src: src::BCOPT, rule: Rule::Counted, refusal: "" },
    Fld { row: "ctx-1091", sp: Sp::Ctx, addr: 0x286D8, lo: 6, w: 1, inst: 1, stride: 0, def: Def::All, src: src::PARAMGEN, rule: Rule::Counted, refusal: "" },
    Fld { row: "ctx-0372", sp: Sp::Ctx, addr: 0x286E0, lo: 0, w: 1, inst: 1, stride: 0, def: Def::All, src: src::CNTLS, rule: Rule::Counted, refusal: "" },
    Fld { row: "ctx-0373", sp: Sp::Ctx, addr: 0x286E0, lo: 4, w: 1, inst: 1, stride: 0, def: Def::All, src: src::CNTLS, rule: Rule::Counted, refusal: "" },
    Fld { row: "ctx-0374", sp: Sp::Ctx, addr: 0x286E0, lo: 8, w: 1, inst: 1, stride: 0, def: Def::All, src: src::CNTLS, rule: Rule::Counted, refusal: "" },
    Fld { row: "ctx-0375", sp: Sp::Ctx, addr: 0x286E0, lo: 12, w: 1, inst: 1, stride: 0, def: Def::All, src: src::CNTLS, rule: Rule::Counted, refusal: "" },
    Fld { row: "ctx-0376", sp: Sp::Ctx, addr: 0x286E0, lo: 16, w: 2, inst: 1, stride: 0, def: Def::List(&[0, 2]), src: src::POSLOC, rule: Rule::Only(&[0]), refusal: "ps_baryc_cntl" },
    Fld { row: "ctx-0377", sp: Sp::Ctx, addr: 0x286E0, lo: 20, w: 1, inst: 1, stride: 0, def: Def::List(&[0, 1]), src: src::ULC, rule: Rule::Words, refusal: "ps_baryc_cntl" },
    Fld { row: "ctx-0378", sp: Sp::Ctx, addr: 0x286E0, lo: 24, w: 1, inst: 1, stride: 0, def: Def::List(&[0, 1]), src: src::FFALL, rule: Rule::Words, refusal: "ps_baryc_cntl" },
    Fld { row: "ctx-0379", sp: Sp::Ctx, addr: 0x286E8, lo: 0, w: 12, inst: 1, stride: 0, def: Def::All, src: src::SIZING, rule: Rule::Any, refusal: "" },
    Fld { row: "ctx-0380", sp: Sp::Ctx, addr: 0x286E8, lo: 12, w: 13, inst: 1, stride: 0, def: Def::All, src: src::SIZING, rule: Rule::Any, refusal: "" },
    Fld { row: "ctx-0381", sp: Sp::Ctx, addr: 0x28708, lo: 0, w: 4, inst: 1, stride: 0, def: Def::List(&[0, 1, 2, 3, 4]), src: src::IDX, rule: Rule::Only(&[1]), refusal: "spi_idx_format" },
    Fld { row: "ctx-0382", sp: Sp::Ctx, addr: 0x2870C, lo: 0, w: 4, inst: 1, stride: 0, def: Def::List(&[0, 1, 2, 3, 4]), src: src::POS, rule: Rule::Only(&[4]), refusal: "spi_pos_format" },
    Fld { row: "ctx-0383", sp: Sp::Ctx, addr: 0x2870C, lo: 4, w: 4, inst: 1, stride: 0, def: Def::List(&[0, 1, 2, 3, 4]), src: src::POS, rule: Rule::Only(&[0, 4]), refusal: "spi_pos_format" },
    Fld { row: "ctx-0384", sp: Sp::Ctx, addr: 0x2870C, lo: 8, w: 4, inst: 1, stride: 0, def: Def::List(&[0, 1, 2, 3, 4]), src: src::POS, rule: Rule::Only(&[0, 4]), refusal: "spi_pos_format" },
    Fld { row: "ctx-0385", sp: Sp::Ctx, addr: 0x2870C, lo: 12, w: 4, inst: 1, stride: 0, def: Def::List(&[0, 1, 2, 3, 4]), src: src::POS, rule: Rule::Only(&[0, 4]), refusal: "spi_pos_format" },
    Fld { row: "ctx-0386", sp: Sp::Ctx, addr: 0x2870C, lo: 16, w: 4, inst: 1, stride: 0, def: Def::List(&[0, 1, 2, 3, 4]), src: src::POS, rule: Rule::Only(&[0, 4]), refusal: "spi_pos_format" },
    Fld { row: "ctx-0388", sp: Sp::Ctx, addr: 0x28714, lo: 0, w: 4, inst: 1, stride: 0, def: Def::List(&[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]), src: src::COL, rule: Rule::Only(&UP_TO_9), refusal: "spi_col_format" },
    Fld { row: "ctx-0389", sp: Sp::Ctx, addr: 0x28714, lo: 4, w: 4, inst: 1, stride: 0, def: Def::List(&[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]), src: src::COL, rule: Rule::Only(&UP_TO_9), refusal: "spi_col_format" },
    Fld { row: "ctx-0390", sp: Sp::Ctx, addr: 0x28714, lo: 8, w: 4, inst: 1, stride: 0, def: Def::List(&[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]), src: src::COL, rule: Rule::Only(&UP_TO_9), refusal: "spi_col_format" },
    Fld { row: "ctx-0391", sp: Sp::Ctx, addr: 0x28714, lo: 12, w: 4, inst: 1, stride: 0, def: Def::List(&[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]), src: src::COL, rule: Rule::Only(&UP_TO_9), refusal: "spi_col_format" },
    Fld { row: "ctx-0392", sp: Sp::Ctx, addr: 0x28714, lo: 16, w: 4, inst: 1, stride: 0, def: Def::List(&[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]), src: src::COL, rule: Rule::Only(&UP_TO_9), refusal: "spi_col_format" },
    Fld { row: "ctx-0393", sp: Sp::Ctx, addr: 0x28714, lo: 20, w: 4, inst: 1, stride: 0, def: Def::List(&[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]), src: src::COL, rule: Rule::Only(&UP_TO_9), refusal: "spi_col_format" },
    Fld { row: "ctx-0394", sp: Sp::Ctx, addr: 0x28714, lo: 24, w: 4, inst: 1, stride: 0, def: Def::List(&[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]), src: src::COL, rule: Rule::Only(&UP_TO_9), refusal: "spi_col_format" },
    Fld { row: "ctx-0395", sp: Sp::Ctx, addr: 0x28714, lo: 28, w: 4, inst: 1, stride: 0, def: Def::List(&[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]), src: src::COL, rule: Rule::Only(&UP_TO_9), refusal: "spi_col_format" },
    Fld { row: "sh-0002", sp: Sp::Sh, addr: 0xB004, lo: 0, w: 16, inst: 1, stride: 4, def: Def::All, src: src::SIZING, rule: Rule::Any, refusal: "" },
    Fld { row: "sh-0004", sp: Sp::Sh, addr: 0xB01C, lo: 0, w: 16, inst: 1, stride: 4, def: Def::All, src: src::SIZING, rule: Rule::Any, refusal: "" },
    Fld { row: "sh-0005", sp: Sp::Sh, addr: 0xB01C, lo: 22, w: 4, inst: 1, stride: 4, def: Def::All, src: src::SIZING, rule: Rule::Any, refusal: "" },
    Fld { row: "sh-0006", sp: Sp::Sh, addr: 0xB01C, lo: 16, w: 6, inst: 1, stride: 4, def: Def::All, src: src::SIZING, rule: Rule::Any, refusal: "" },
    Fld { row: "sh-0009", sp: Sp::Sh, addr: 0xB028, lo: 24, w: 1, inst: 1, stride: 4, def: Def::All, src: src::CUGRP, rule: Rule::Counted, refusal: "" },
    Fld { row: "sh-0010", sp: Sp::Sh, addr: 0xB028, lo: 21, w: 1, inst: 1, stride: 4, def: Def::All, src: src::FLOAT, rule: Rule::Only(&[1, 0]), refusal: "ps_rsrc_bits" },
    Fld { row: "sh-0011", sp: Sp::Sh, addr: 0xB028, lo: 12, w: 8, inst: 1, stride: 4, def: Def::All, src: src::FLOAT, rule: Rule::Only(&FLOAT_MODE_TAKEN), refusal: "ps_float_mode" },
    Fld { row: "sh-0012", sp: Sp::Sh, addr: 0xB028, lo: 29, w: 1, inst: 1, stride: 4, def: Def::All, src: src::FLOAT, rule: Rule::Any, refusal: "" },
    Fld { row: "sh-0013", sp: Sp::Sh, addr: 0xB028, lo: 26, w: 1, inst: 1, stride: 4, def: Def::All, src: src::FWD, rule: Rule::Counted, refusal: "" },
    Fld { row: "sh-0014", sp: Sp::Sh, addr: 0xB028, lo: 23, w: 1, inst: 1, stride: 4, def: Def::All, src: src::FLOAT, rule: Rule::Any, refusal: "" },
    Fld { row: "sh-0015", sp: Sp::Sh, addr: 0xB028, lo: 27, w: 1, inst: 1, stride: 4, def: Def::List(&[0, 1]), src: src::PROVOKE, rule: Rule::Only(&[0]), refusal: "ps_rsrc_bits" },
    Fld { row: "sh-0016", sp: Sp::Sh, addr: 0xB028, lo: 25, w: 1, inst: 1, stride: 4, def: Def::List(&[0, 1]), src: src::MEMORD, rule: Rule::Only(&[1, 0]), refusal: "ps_rsrc_bits" },
    Fld { row: "sh-0017", sp: Sp::Sh, addr: 0xB028, lo: 10, w: 2, inst: 1, stride: 4, def: Def::All, src: src::PRIO, rule: Rule::Any, refusal: "" },
    Fld { row: "sh-0018", sp: Sp::Sh, addr: 0xB028, lo: 20, w: 1, inst: 1, stride: 4, def: Def::List(&[0, 1]), src: src::PRIV, rule: Rule::Only(&[0]), refusal: "ps_rsrc_bits" },
    Fld { row: "sh-0019", sp: Sp::Sh, addr: 0xB028, lo: 6, w: 4, inst: 1, stride: 4, def: Def::All, src: src::SGPRS, rule: Rule::Any, refusal: "" },
    Fld { row: "sh-0020", sp: Sp::Sh, addr: 0xB028, lo: 0, w: 6, inst: 1, stride: 4, def: Def::All, src: src::VGPRS, rule: Rule::Vgprs, refusal: "" },
    Fld { row: "sh-0021", sp: Sp::Sh, addr: 0xB02C, lo: 16, w: 9, inst: 1, stride: 4, def: Def::All, src: src::EXCP, rule: Rule::Any, refusal: "" },
    Fld { row: "sh-0022", sp: Sp::Sh, addr: 0xB02C, lo: 8, w: 8, inst: 1, stride: 4, def: Def::All, src: src::EXTRALDS, rule: Rule::Any, refusal: "" },
    Fld { row: "sh-0023", sp: Sp::Sh, addr: 0xB02C, lo: 25, w: 1, inst: 1, stride: 4, def: Def::List(&[0, 1]), src: src::COLLISION, rule: Rule::Any, refusal: "" },
    Fld { row: "sh-0024", sp: Sp::Sh, addr: 0xB02C, lo: 26, w: 1, inst: 1, stride: 4, def: Def::List(&[0, 1]), src: src::COLLISION, rule: Rule::Any, refusal: "" },
    Fld { row: "sh-0025", sp: Sp::Sh, addr: 0xB02C, lo: 0, w: 1, inst: 1, stride: 4, def: Def::List(&[0, 1]), src: src::SCRATCH, rule: Rule::Only(&[0]), refusal: "ps_rsrc_bits" },
    Fld { row: "sh-0026", sp: Sp::Sh, addr: 0xB02C, lo: 28, w: 4, inst: 1, stride: 4, def: Def::All, src: src::SHARED, rule: Rule::Any, refusal: "" },
    Fld { row: "sh-0027", sp: Sp::Sh, addr: 0xB02C, lo: 6, w: 1, inst: 1, stride: 4, def: Def::List(&[0, 1]), src: src::TRAP, rule: Rule::Only(&[0, 1]), refusal: "ps_rsrc_bits" },
    Fld { row: "sh-0030", sp: Sp::Sh, addr: 0xB02C, lo: 7, w: 1, inst: 1, stride: 4, def: Def::List(&[0, 1]), src: src::WAVECNT, rule: Rule::Only(&[0]), refusal: "ps_rsrc_bits" },
    Fld { row: "sh-0032", sp: Sp::Sh, addr: 0xB0C0, lo: 17, w: 3, inst: 1, stride: 4, def: Def::All, src: src::SIZING, rule: Rule::Any, refusal: "" },
    Fld { row: "sh-0033", sp: Sp::Sh, addr: 0xB0C0, lo: 16, w: 1, inst: 1, stride: 4, def: Def::All, src: src::SIZING, rule: Rule::Any, refusal: "" },
    Fld { row: "sh-0034", sp: Sp::Sh, addr: 0xB0C0, lo: 9, w: 1, inst: 1, stride: 4, def: Def::All, src: src::SIZING, rule: Rule::Any, refusal: "" },
    Fld { row: "sh-0035", sp: Sp::Sh, addr: 0xB0C0, lo: 10, w: 5, inst: 1, stride: 4, def: Def::All, src: src::SIZING, rule: Rule::Any, refusal: "" },
    Fld { row: "sh-0036", sp: Sp::Sh, addr: 0xB0C0, lo: 1, w: 4, inst: 1, stride: 4, def: Def::All, src: src::SIZING, rule: Rule::Any, refusal: "" },
    Fld { row: "sh-0037", sp: Sp::Sh, addr: 0xB0C0, lo: 15, w: 1, inst: 1, stride: 4, def: Def::All, src: src::SIZING, rule: Rule::Any, refusal: "" },
    Fld { row: "sh-0038", sp: Sp::Sh, addr: 0xB0C0, lo: 5, w: 4, inst: 1, stride: 4, def: Def::All, src: src::SIZING, rule: Rule::Any, refusal: "" },
    Fld { row: "sh-0039", sp: Sp::Sh, addr: 0xB0C0, lo: 0, w: 1, inst: 1, stride: 4, def: Def::All, src: src::SIZING, rule: Rule::Any, refusal: "" },
    Fld { row: "sh-0040", sp: Sp::Sh, addr: 0xB0C8, lo: 0, w: 7, inst: 4, stride: 4, def: Def::All, src: src::SIZING, rule: Rule::Any, refusal: "" },
    Fld { row: "sh-0041", sp: Sp::Sh, addr: 0xB104, lo: 0, w: 16, inst: 1, stride: 4, def: Def::All, src: src::GATE, rule: Rule::Gated, refusal: "legacy_stage_enabled" },
    Fld { row: "sh-0043", sp: Sp::Sh, addr: 0xB118, lo: 0, w: 16, inst: 1, stride: 4, def: Def::All, src: src::GATE, rule: Rule::Gated, refusal: "legacy_stage_enabled" },
    Fld { row: "sh-0044", sp: Sp::Sh, addr: 0xB118, lo: 22, w: 4, inst: 1, stride: 4, def: Def::All, src: src::GATE, rule: Rule::Gated, refusal: "legacy_stage_enabled" },
    Fld { row: "sh-0045", sp: Sp::Sh, addr: 0xB118, lo: 16, w: 6, inst: 1, stride: 4, def: Def::All, src: src::GATE, rule: Rule::Gated, refusal: "legacy_stage_enabled" },
    Fld { row: "sh-0046", sp: Sp::Sh, addr: 0xB11C, lo: 0, w: 6, inst: 1, stride: 4, def: Def::All, src: src::GATE, rule: Rule::Gated, refusal: "legacy_stage_enabled" },
    Fld { row: "sh-0048", sp: Sp::Sh, addr: 0xB124, lo: 0, w: 8, inst: 1, stride: 4, def: Def::All, src: src::GATE, rule: Rule::Gated, refusal: "legacy_stage_enabled" },
    Fld { row: "sh-0049", sp: Sp::Sh, addr: 0xB128, lo: 26, w: 1, inst: 1, stride: 4, def: Def::All, src: src::GATE, rule: Rule::Gated, refusal: "legacy_stage_enabled" },
    Fld { row: "sh-0050", sp: Sp::Sh, addr: 0xB128, lo: 21, w: 1, inst: 1, stride: 4, def: Def::All, src: src::GATE, rule: Rule::Gated, refusal: "legacy_stage_enabled" },
    Fld { row: "sh-0051", sp: Sp::Sh, addr: 0xB128, lo: 12, w: 8, inst: 1, stride: 4, def: Def::All, src: src::GATE, rule: Rule::Gated, refusal: "legacy_stage_enabled" },
    Fld { row: "sh-0052", sp: Sp::Sh, addr: 0xB128, lo: 31, w: 1, inst: 1, stride: 4, def: Def::All, src: src::GATE, rule: Rule::Gated, refusal: "legacy_stage_enabled" },
    Fld { row: "sh-0053", sp: Sp::Sh, addr: 0xB128, lo: 28, w: 1, inst: 1, stride: 4, def: Def::All, src: src::GATE, rule: Rule::Gated, refusal: "legacy_stage_enabled" },
    Fld { row: "sh-0054", sp: Sp::Sh, addr: 0xB128, lo: 23, w: 1, inst: 1, stride: 4, def: Def::All, src: src::GATE, rule: Rule::Gated, refusal: "legacy_stage_enabled" },
    Fld { row: "sh-0055", sp: Sp::Sh, addr: 0xB128, lo: 27, w: 1, inst: 1, stride: 4, def: Def::All, src: src::GATE, rule: Rule::Gated, refusal: "legacy_stage_enabled" },
    Fld { row: "sh-0056", sp: Sp::Sh, addr: 0xB128, lo: 10, w: 2, inst: 1, stride: 4, def: Def::All, src: src::GATE, rule: Rule::Gated, refusal: "legacy_stage_enabled" },
    Fld { row: "sh-0057", sp: Sp::Sh, addr: 0xB128, lo: 20, w: 1, inst: 1, stride: 4, def: Def::All, src: src::GATE, rule: Rule::Gated, refusal: "legacy_stage_enabled" },
    Fld { row: "sh-0058", sp: Sp::Sh, addr: 0xB128, lo: 6, w: 4, inst: 1, stride: 4, def: Def::All, src: src::GATE, rule: Rule::Gated, refusal: "legacy_stage_enabled" },
    Fld { row: "sh-0059", sp: Sp::Sh, addr: 0xB128, lo: 0, w: 6, inst: 1, stride: 4, def: Def::All, src: src::GATE, rule: Rule::Gated, refusal: "legacy_stage_enabled" },
    Fld { row: "sh-0060", sp: Sp::Sh, addr: 0xB128, lo: 24, w: 2, inst: 1, stride: 4, def: Def::All, src: src::GATE, rule: Rule::Gated, refusal: "legacy_stage_enabled" },
    Fld { row: "sh-0061", sp: Sp::Sh, addr: 0xB12C, lo: 24, w: 1, inst: 1, stride: 4, def: Def::All, src: src::GATE, rule: Rule::Gated, refusal: "legacy_stage_enabled" },
    Fld { row: "sh-0062", sp: Sp::Sh, addr: 0xB12C, lo: 13, w: 9, inst: 1, stride: 4, def: Def::All, src: src::GATE, rule: Rule::Gated, refusal: "legacy_stage_enabled" },
    Fld { row: "sh-0063", sp: Sp::Sh, addr: 0xB12C, lo: 7, w: 1, inst: 1, stride: 4, def: Def::All, src: src::GATE, rule: Rule::Gated, refusal: "legacy_stage_enabled" },
    Fld { row: "sh-0064", sp: Sp::Sh, addr: 0xB12C, lo: 22, w: 1, inst: 1, stride: 4, def: Def::All, src: src::GATE, rule: Rule::Gated, refusal: "legacy_stage_enabled" },
    Fld { row: "sh-0065", sp: Sp::Sh, addr: 0xB12C, lo: 0, w: 1, inst: 1, stride: 4, def: Def::All, src: src::GATE, rule: Rule::Gated, refusal: "legacy_stage_enabled" },
    Fld { row: "sh-0066", sp: Sp::Sh, addr: 0xB12C, lo: 28, w: 4, inst: 1, stride: 4, def: Def::All, src: src::GATE, rule: Rule::Gated, refusal: "legacy_stage_enabled" },
    Fld { row: "sh-0067", sp: Sp::Sh, addr: 0xB12C, lo: 8, w: 1, inst: 1, stride: 4, def: Def::All, src: src::GATE, rule: Rule::Gated, refusal: "legacy_stage_enabled" },
    Fld { row: "sh-0068", sp: Sp::Sh, addr: 0xB12C, lo: 9, w: 1, inst: 1, stride: 4, def: Def::All, src: src::GATE, rule: Rule::Gated, refusal: "legacy_stage_enabled" },
    Fld { row: "sh-0069", sp: Sp::Sh, addr: 0xB12C, lo: 10, w: 1, inst: 1, stride: 4, def: Def::All, src: src::GATE, rule: Rule::Gated, refusal: "legacy_stage_enabled" },
    Fld { row: "sh-0070", sp: Sp::Sh, addr: 0xB12C, lo: 11, w: 1, inst: 1, stride: 4, def: Def::All, src: src::GATE, rule: Rule::Gated, refusal: "legacy_stage_enabled" },
    Fld { row: "sh-0071", sp: Sp::Sh, addr: 0xB12C, lo: 12, w: 1, inst: 1, stride: 4, def: Def::All, src: src::GATE, rule: Rule::Gated, refusal: "legacy_stage_enabled" },
    Fld { row: "sh-0072", sp: Sp::Sh, addr: 0xB12C, lo: 6, w: 1, inst: 1, stride: 4, def: Def::All, src: src::GATE, rule: Rule::Gated, refusal: "legacy_stage_enabled" },
    Fld { row: "sh-0073", sp: Sp::Sh, addr: 0xB12C, lo: 1, w: 5, inst: 1, stride: 4, def: Def::All, src: src::GATE, rule: Rule::Gated, refusal: "legacy_stage_enabled" },
    Fld { row: "sh-0074", sp: Sp::Sh, addr: 0xB12C, lo: 27, w: 1, inst: 1, stride: 4, def: Def::All, src: src::GATE, rule: Rule::Gated, refusal: "legacy_stage_enabled" },
    Fld { row: "sh-0076", sp: Sp::Sh, addr: 0xB1C0, lo: 17, w: 3, inst: 1, stride: 4, def: Def::All, src: src::GATE, rule: Rule::Gated, refusal: "legacy_stage_enabled" },
    Fld { row: "sh-0077", sp: Sp::Sh, addr: 0xB1C0, lo: 16, w: 1, inst: 1, stride: 4, def: Def::All, src: src::GATE, rule: Rule::Gated, refusal: "legacy_stage_enabled" },
    Fld { row: "sh-0078", sp: Sp::Sh, addr: 0xB1C0, lo: 9, w: 1, inst: 1, stride: 4, def: Def::All, src: src::GATE, rule: Rule::Gated, refusal: "legacy_stage_enabled" },
    Fld { row: "sh-0079", sp: Sp::Sh, addr: 0xB1C0, lo: 10, w: 5, inst: 1, stride: 4, def: Def::All, src: src::GATE, rule: Rule::Gated, refusal: "legacy_stage_enabled" },
    Fld { row: "sh-0080", sp: Sp::Sh, addr: 0xB1C0, lo: 1, w: 4, inst: 1, stride: 4, def: Def::All, src: src::GATE, rule: Rule::Gated, refusal: "legacy_stage_enabled" },
    Fld { row: "sh-0081", sp: Sp::Sh, addr: 0xB1C0, lo: 15, w: 1, inst: 1, stride: 4, def: Def::All, src: src::GATE, rule: Rule::Gated, refusal: "legacy_stage_enabled" },
    Fld { row: "sh-0082", sp: Sp::Sh, addr: 0xB1C0, lo: 5, w: 4, inst: 1, stride: 4, def: Def::All, src: src::GATE, rule: Rule::Gated, refusal: "legacy_stage_enabled" },
    Fld { row: "sh-0083", sp: Sp::Sh, addr: 0xB1C0, lo: 0, w: 1, inst: 1, stride: 4, def: Def::All, src: src::GATE, rule: Rule::Gated, refusal: "legacy_stage_enabled" },
    Fld { row: "sh-0084", sp: Sp::Sh, addr: 0xB1C8, lo: 0, w: 7, inst: 4, stride: 4, def: Def::All, src: src::GATE, rule: Rule::Gated, refusal: "legacy_stage_enabled" },
    Fld { row: "sh-0085", sp: Sp::Sh, addr: 0xB1EC, lo: 7, w: 9, inst: 1, stride: 4, def: Def::All, src: src::GATE, rule: Rule::Gated, refusal: "legacy_stage_enabled" },
    Fld { row: "sh-0086", sp: Sp::Sh, addr: 0xB1EC, lo: 19, w: 8, inst: 1, stride: 4, def: Def::All, src: src::GATE, rule: Rule::Gated, refusal: "legacy_stage_enabled" },
    Fld { row: "sh-0087", sp: Sp::Sh, addr: 0xB1EC, lo: 18, w: 1, inst: 1, stride: 4, def: Def::All, src: src::GATE, rule: Rule::Gated, refusal: "legacy_stage_enabled" },
    Fld { row: "sh-0088", sp: Sp::Sh, addr: 0xB1EC, lo: 0, w: 1, inst: 1, stride: 4, def: Def::All, src: src::GATE, rule: Rule::Gated, refusal: "legacy_stage_enabled" },
    Fld { row: "sh-0089", sp: Sp::Sh, addr: 0xB1EC, lo: 27, w: 1, inst: 1, stride: 4, def: Def::All, src: src::GATE, rule: Rule::Gated, refusal: "legacy_stage_enabled" },
    Fld { row: "sh-0090", sp: Sp::Sh, addr: 0xB1EC, lo: 6, w: 1, inst: 1, stride: 4, def: Def::All, src: src::GATE, rule: Rule::Gated, refusal: "legacy_stage_enabled" },
    Fld { row: "sh-0091", sp: Sp::Sh, addr: 0xB1EC, lo: 1, w: 5, inst: 1, stride: 4, def: Def::All, src: src::GATE, rule: Rule::Gated, refusal: "legacy_stage_enabled" },
    Fld { row: "sh-0092", sp: Sp::Sh, addr: 0xB1EC, lo: 28, w: 1, inst: 1, stride: 4, def: Def::All, src: src::GATE, rule: Rule::Gated, refusal: "legacy_stage_enabled" },
    Fld { row: "sh-0093", sp: Sp::Sh, addr: 0xB1EC, lo: 16, w: 2, inst: 1, stride: 4, def: Def::All, src: src::GATE, rule: Rule::Gated, refusal: "legacy_stage_enabled" },
    Fld { row: "sh-0095", sp: Sp::Sh, addr: 0xB204, lo: 0, w: 16, inst: 1, stride: 4, def: Def::All, src: src::SIZING, rule: Rule::Any, refusal: "" },
    Fld { row: "sh-0096", sp: Sp::Sh, addr: 0xB204, lo: 16, w: 7, inst: 1, stride: 4, def: Def::All, src: src::SIZING, rule: Rule::Any, refusal: "" },
    Fld { row: "sh-0100", sp: Sp::Sh, addr: 0xB214, lo: 0, w: 8, inst: 1, stride: 4, def: Def::All, src: src::MEMBASE, rule: Rule::Gated, refusal: "legacy_stage_enabled" },
    Fld { row: "sh-0101", sp: Sp::Sh, addr: 0xB21C, lo: 0, w: 16, inst: 1, stride: 4, def: Def::All, src: src::SIZING, rule: Rule::Any, refusal: "" },
    Fld { row: "sh-0102", sp: Sp::Sh, addr: 0xB21C, lo: 26, w: 6, inst: 1, stride: 4, def: Def::All, src: src::SIZING, rule: Rule::Any, refusal: "" },
    Fld { row: "sh-0103", sp: Sp::Sh, addr: 0xB21C, lo: 22, w: 4, inst: 1, stride: 4, def: Def::All, src: src::SIZING, rule: Rule::Any, refusal: "" },
    Fld { row: "sh-0104", sp: Sp::Sh, addr: 0xB21C, lo: 16, w: 6, inst: 1, stride: 4, def: Def::All, src: src::SIZING, rule: Rule::Any, refusal: "" },
    Fld { row: "sh-0106", sp: Sp::Sh, addr: 0xB224, lo: 0, w: 8, inst: 1, stride: 4, def: Def::All, src: src::MEMBASE, rule: Rule::Gated, refusal: "legacy_stage_enabled" },
    Fld { row: "sh-0107", sp: Sp::Sh, addr: 0xB228, lo: 24, w: 1, inst: 1, stride: 4, def: Def::All, src: src::CUGRP, rule: Rule::Counted, refusal: "" },
    Fld { row: "sh-0108", sp: Sp::Sh, addr: 0xB228, lo: 21, w: 1, inst: 1, stride: 4, def: Def::All, src: src::FLOAT, rule: Rule::Only(&[1, 0]), refusal: "ngg_rsrc_bits" },
    Fld { row: "sh-0109", sp: Sp::Sh, addr: 0xB228, lo: 12, w: 8, inst: 1, stride: 4, def: Def::All, src: src::FLOAT, rule: Rule::Only(&FLOAT_MODE_TAKEN), refusal: "ngg_float_mode" },
    Fld { row: "sh-0110", sp: Sp::Sh, addr: 0xB228, lo: 31, w: 1, inst: 1, stride: 4, def: Def::All, src: src::FLOAT, rule: Rule::Any, refusal: "" },
    Fld { row: "sh-0111", sp: Sp::Sh, addr: 0xB228, lo: 26, w: 1, inst: 1, stride: 4, def: Def::All, src: src::FWD, rule: Rule::Counted, refusal: "" },
    Fld { row: "sh-0112", sp: Sp::Sh, addr: 0xB228, lo: 29, w: 2, inst: 1, stride: 4, def: Def::All, src: src::GSCOMP, rule: Rule::Any, refusal: "" },
    Fld { row: "sh-0113", sp: Sp::Sh, addr: 0xB228, lo: 23, w: 1, inst: 1, stride: 4, def: Def::All, src: src::FLOAT, rule: Rule::Any, refusal: "" },
    Fld { row: "sh-0114", sp: Sp::Sh, addr: 0xB228, lo: 25, w: 1, inst: 1, stride: 4, def: Def::List(&[0, 1]), src: src::MEMORD, rule: Rule::Only(&[1, 0]), refusal: "ngg_rsrc_bits" },
    Fld { row: "sh-0115", sp: Sp::Sh, addr: 0xB228, lo: 10, w: 2, inst: 1, stride: 4, def: Def::All, src: src::PRIO, rule: Rule::Any, refusal: "" },
    Fld { row: "sh-0116", sp: Sp::Sh, addr: 0xB228, lo: 20, w: 1, inst: 1, stride: 4, def: Def::List(&[0, 1]), src: src::PRIV, rule: Rule::Only(&[0]), refusal: "ngg_rsrc_bits" },
    Fld { row: "sh-0117", sp: Sp::Sh, addr: 0xB228, lo: 6, w: 4, inst: 1, stride: 4, def: Def::All, src: src::SGPRS, rule: Rule::Any, refusal: "" },
    Fld { row: "sh-0118", sp: Sp::Sh, addr: 0xB228, lo: 0, w: 6, inst: 1, stride: 4, def: Def::All, src: src::VGPRS, rule: Rule::Vgprs, refusal: "" },
    Fld { row: "sh-0119", sp: Sp::Sh, addr: 0xB228, lo: 27, w: 1, inst: 1, stride: 4, def: Def::List(&[0, 1]), src: src::WGP, rule: Rule::Only(&[0, 1]), refusal: "ngg_rsrc_bits" },
    Fld { row: "sh-0120", sp: Sp::Sh, addr: 0xB22C, lo: 16, w: 2, inst: 1, stride: 4, def: Def::All, src: src::ESCOMP, rule: Rule::Only(&[3, 0]), refusal: "ngg_rsrc_bits" },
    Fld { row: "sh-0121", sp: Sp::Sh, addr: 0xB22C, lo: 7, w: 9, inst: 1, stride: 4, def: Def::All, src: src::EXCP, rule: Rule::Any, refusal: "" },
    Fld { row: "sh-0122", sp: Sp::Sh, addr: 0xB22C, lo: 19, w: 8, inst: 1, stride: 4, def: Def::All, src: src::LDS, rule: Rule::Any, refusal: "" },
    Fld { row: "sh-0123", sp: Sp::Sh, addr: 0xB22C, lo: 18, w: 1, inst: 1, stride: 4, def: Def::List(&[0, 1]), src: src::OCLDS, rule: Rule::Any, refusal: "" },
    Fld { row: "sh-0124", sp: Sp::Sh, addr: 0xB22C, lo: 0, w: 1, inst: 1, stride: 4, def: Def::List(&[0, 1]), src: src::SCRATCH, rule: Rule::Only(&[0]), refusal: "ngg_rsrc_bits" },
    Fld { row: "sh-0125", sp: Sp::Sh, addr: 0xB22C, lo: 28, w: 4, inst: 1, stride: 4, def: Def::All, src: src::SHARED, rule: Rule::Any, refusal: "" },
    Fld { row: "sh-0126", sp: Sp::Sh, addr: 0xB22C, lo: 6, w: 1, inst: 1, stride: 4, def: Def::List(&[0, 1]), src: src::TRAP, rule: Rule::Only(&[0, 1]), refusal: "ngg_rsrc_bits" },
    Fld { row: "sh-0130", sp: Sp::Sh, addr: 0xB2C0, lo: 17, w: 3, inst: 1, stride: 4, def: Def::All, src: src::SIZING, rule: Rule::Any, refusal: "" },
    Fld { row: "sh-0131", sp: Sp::Sh, addr: 0xB2C0, lo: 16, w: 1, inst: 1, stride: 4, def: Def::All, src: src::SIZING, rule: Rule::Any, refusal: "" },
    Fld { row: "sh-0132", sp: Sp::Sh, addr: 0xB2C0, lo: 9, w: 1, inst: 1, stride: 4, def: Def::All, src: src::SIZING, rule: Rule::Any, refusal: "" },
    Fld { row: "sh-0133", sp: Sp::Sh, addr: 0xB2C0, lo: 10, w: 5, inst: 1, stride: 4, def: Def::All, src: src::SIZING, rule: Rule::Any, refusal: "" },
    Fld { row: "sh-0134", sp: Sp::Sh, addr: 0xB2C0, lo: 1, w: 4, inst: 1, stride: 4, def: Def::All, src: src::SIZING, rule: Rule::Any, refusal: "" },
    Fld { row: "sh-0135", sp: Sp::Sh, addr: 0xB2C0, lo: 15, w: 1, inst: 1, stride: 4, def: Def::All, src: src::SIZING, rule: Rule::Any, refusal: "" },
    Fld { row: "sh-0136", sp: Sp::Sh, addr: 0xB2C0, lo: 5, w: 4, inst: 1, stride: 4, def: Def::All, src: src::SIZING, rule: Rule::Any, refusal: "" },
    Fld { row: "sh-0137", sp: Sp::Sh, addr: 0xB2C0, lo: 0, w: 1, inst: 1, stride: 4, def: Def::All, src: src::SIZING, rule: Rule::Any, refusal: "" },
    Fld { row: "sh-0138", sp: Sp::Sh, addr: 0xB2C8, lo: 0, w: 7, inst: 4, stride: 4, def: Def::All, src: src::SIZING, rule: Rule::Any, refusal: "" },
    Fld { row: "sh-0142", sp: Sp::Sh, addr: 0xB404, lo: 0, w: 16, inst: 1, stride: 4, def: Def::All, src: src::GATE, rule: Rule::Gated, refusal: "legacy_stage_enabled" },
    Fld { row: "sh-0146", sp: Sp::Sh, addr: 0xB414, lo: 0, w: 8, inst: 1, stride: 4, def: Def::All, src: src::GATE, rule: Rule::Gated, refusal: "legacy_stage_enabled" },
    Fld { row: "sh-0147", sp: Sp::Sh, addr: 0xB41C, lo: 16, w: 16, inst: 1, stride: 4, def: Def::All, src: src::GATE, rule: Rule::Gated, refusal: "legacy_stage_enabled" },
    Fld { row: "sh-0148", sp: Sp::Sh, addr: 0xB41C, lo: 10, w: 6, inst: 1, stride: 4, def: Def::All, src: src::GATE, rule: Rule::Gated, refusal: "legacy_stage_enabled" },
    Fld { row: "sh-0149", sp: Sp::Sh, addr: 0xB41C, lo: 6, w: 4, inst: 1, stride: 4, def: Def::All, src: src::GATE, rule: Rule::Gated, refusal: "legacy_stage_enabled" },
    Fld { row: "sh-0150", sp: Sp::Sh, addr: 0xB41C, lo: 0, w: 6, inst: 1, stride: 4, def: Def::All, src: src::GATE, rule: Rule::Gated, refusal: "legacy_stage_enabled" },
    Fld { row: "sh-0152", sp: Sp::Sh, addr: 0xB424, lo: 0, w: 8, inst: 1, stride: 4, def: Def::All, src: src::GATE, rule: Rule::Gated, refusal: "legacy_stage_enabled" },
    Fld { row: "sh-0153", sp: Sp::Sh, addr: 0xB428, lo: 21, w: 1, inst: 1, stride: 4, def: Def::All, src: src::GATE, rule: Rule::Gated, refusal: "legacy_stage_enabled" },
    Fld { row: "sh-0154", sp: Sp::Sh, addr: 0xB428, lo: 12, w: 8, inst: 1, stride: 4, def: Def::All, src: src::GATE, rule: Rule::Gated, refusal: "legacy_stage_enabled" },
    Fld { row: "sh-0155", sp: Sp::Sh, addr: 0xB428, lo: 30, w: 1, inst: 1, stride: 4, def: Def::All, src: src::GATE, rule: Rule::Gated, refusal: "legacy_stage_enabled" },
    Fld { row: "sh-0156", sp: Sp::Sh, addr: 0xB428, lo: 25, w: 1, inst: 1, stride: 4, def: Def::All, src: src::GATE, rule: Rule::Gated, refusal: "legacy_stage_enabled" },
    Fld { row: "sh-0157", sp: Sp::Sh, addr: 0xB428, lo: 23, w: 1, inst: 1, stride: 4, def: Def::All, src: src::GATE, rule: Rule::Gated, refusal: "legacy_stage_enabled" },
    Fld { row: "sh-0158", sp: Sp::Sh, addr: 0xB428, lo: 28, w: 2, inst: 1, stride: 4, def: Def::All, src: src::GATE, rule: Rule::Gated, refusal: "legacy_stage_enabled" },
    Fld { row: "sh-0159", sp: Sp::Sh, addr: 0xB428, lo: 24, w: 1, inst: 1, stride: 4, def: Def::All, src: src::GATE, rule: Rule::Gated, refusal: "legacy_stage_enabled" },
    Fld { row: "sh-0160", sp: Sp::Sh, addr: 0xB428, lo: 10, w: 2, inst: 1, stride: 4, def: Def::All, src: src::GATE, rule: Rule::Gated, refusal: "legacy_stage_enabled" },
    Fld { row: "sh-0161", sp: Sp::Sh, addr: 0xB428, lo: 20, w: 1, inst: 1, stride: 4, def: Def::All, src: src::GATE, rule: Rule::Gated, refusal: "legacy_stage_enabled" },
    Fld { row: "sh-0162", sp: Sp::Sh, addr: 0xB428, lo: 6, w: 4, inst: 1, stride: 4, def: Def::All, src: src::GATE, rule: Rule::Gated, refusal: "legacy_stage_enabled" },
    Fld { row: "sh-0163", sp: Sp::Sh, addr: 0xB428, lo: 0, w: 6, inst: 1, stride: 4, def: Def::All, src: src::GATE, rule: Rule::Gated, refusal: "legacy_stage_enabled" },
    Fld { row: "sh-0164", sp: Sp::Sh, addr: 0xB428, lo: 26, w: 1, inst: 1, stride: 4, def: Def::All, src: src::GATE, rule: Rule::Gated, refusal: "legacy_stage_enabled" },
    Fld { row: "sh-0165", sp: Sp::Sh, addr: 0xB42C, lo: 9, w: 9, inst: 1, stride: 4, def: Def::All, src: src::GATE, rule: Rule::Gated, refusal: "legacy_stage_enabled" },
    Fld { row: "sh-0166", sp: Sp::Sh, addr: 0xB42C, lo: 18, w: 9, inst: 1, stride: 4, def: Def::All, src: src::GATE, rule: Rule::Gated, refusal: "legacy_stage_enabled" },
    Fld { row: "sh-0167", sp: Sp::Sh, addr: 0xB42C, lo: 7, w: 1, inst: 1, stride: 4, def: Def::All, src: src::GATE, rule: Rule::Gated, refusal: "legacy_stage_enabled" },
    Fld { row: "sh-0168", sp: Sp::Sh, addr: 0xB42C, lo: 0, w: 1, inst: 1, stride: 4, def: Def::All, src: src::GATE, rule: Rule::Gated, refusal: "legacy_stage_enabled" },
    Fld { row: "sh-0169", sp: Sp::Sh, addr: 0xB42C, lo: 28, w: 4, inst: 1, stride: 4, def: Def::All, src: src::GATE, rule: Rule::Gated, refusal: "legacy_stage_enabled" },
    Fld { row: "sh-0170", sp: Sp::Sh, addr: 0xB42C, lo: 8, w: 1, inst: 1, stride: 4, def: Def::All, src: src::GATE, rule: Rule::Gated, refusal: "legacy_stage_enabled" },
    Fld { row: "sh-0171", sp: Sp::Sh, addr: 0xB42C, lo: 6, w: 1, inst: 1, stride: 4, def: Def::All, src: src::GATE, rule: Rule::Gated, refusal: "legacy_stage_enabled" },
    Fld { row: "sh-0172", sp: Sp::Sh, addr: 0xB42C, lo: 1, w: 5, inst: 1, stride: 4, def: Def::All, src: src::GATE, rule: Rule::Gated, refusal: "legacy_stage_enabled" },
    Fld { row: "sh-0173", sp: Sp::Sh, addr: 0xB42C, lo: 27, w: 1, inst: 1, stride: 4, def: Def::All, src: src::GATE, rule: Rule::Gated, refusal: "legacy_stage_enabled" },
    Fld { row: "sh-0175", sp: Sp::Sh, addr: 0xB4C0, lo: 17, w: 3, inst: 1, stride: 4, def: Def::All, src: src::GATE, rule: Rule::Gated, refusal: "legacy_stage_enabled" },
    Fld { row: "sh-0176", sp: Sp::Sh, addr: 0xB4C0, lo: 16, w: 1, inst: 1, stride: 4, def: Def::All, src: src::GATE, rule: Rule::Gated, refusal: "legacy_stage_enabled" },
    Fld { row: "sh-0177", sp: Sp::Sh, addr: 0xB4C0, lo: 9, w: 1, inst: 1, stride: 4, def: Def::All, src: src::GATE, rule: Rule::Gated, refusal: "legacy_stage_enabled" },
    Fld { row: "sh-0178", sp: Sp::Sh, addr: 0xB4C0, lo: 10, w: 5, inst: 1, stride: 4, def: Def::All, src: src::GATE, rule: Rule::Gated, refusal: "legacy_stage_enabled" },
    Fld { row: "sh-0179", sp: Sp::Sh, addr: 0xB4C0, lo: 1, w: 4, inst: 1, stride: 4, def: Def::All, src: src::GATE, rule: Rule::Gated, refusal: "legacy_stage_enabled" },
    Fld { row: "sh-0180", sp: Sp::Sh, addr: 0xB4C0, lo: 15, w: 1, inst: 1, stride: 4, def: Def::All, src: src::GATE, rule: Rule::Gated, refusal: "legacy_stage_enabled" },
    Fld { row: "sh-0181", sp: Sp::Sh, addr: 0xB4C0, lo: 5, w: 4, inst: 1, stride: 4, def: Def::All, src: src::GATE, rule: Rule::Gated, refusal: "legacy_stage_enabled" },
    Fld { row: "sh-0182", sp: Sp::Sh, addr: 0xB4C0, lo: 0, w: 1, inst: 1, stride: 4, def: Def::All, src: src::GATE, rule: Rule::Gated, refusal: "legacy_stage_enabled" },
    Fld { row: "sh-0183", sp: Sp::Sh, addr: 0xB4C8, lo: 0, w: 7, inst: 4, stride: 4, def: Def::All, src: src::GATE, rule: Rule::Gated, refusal: "legacy_stage_enabled" },
    Fld { row: "sh-0185", sp: Sp::Sh, addr: 0xB524, lo: 0, w: 8, inst: 1, stride: 4, def: Def::All, src: src::GATE, rule: Rule::Gated, refusal: "legacy_stage_enabled" },
];

/// A register read by space: context by byte address, SH by byte address from 0xB000.
fn iface_read(regs: &Regs, sp: Sp, addr: u32) -> u32 {
    match sp {
        Sp::Ctx => targets::ctx(regs, addr),
        Sp::Sh => sh(regs, (addr - 0xB000) / 4),
    }
}

/// A register's fields that must be one value: `(value & mask) == value_wanted` or the draw is refused as `refusal`.
struct Pin {
    sp: Sp,
    addr: u32,
    mask: u32,
    want: u32,
    refusal: &'static str,
}

/// A field that may be one of a few values.
struct Choice {
    sp: Sp,
    addr: u32,
    lo: u8,
    mask: u32,
    values: &'static [u32],
    refusal: &'static str,
}

/// `FIELDS` folded once into what each stage checks per draw.
#[derive(Default)]
struct Folded {
    pixel: Vec<Pin>,
    pixel_choices: Vec<Choice>,
    vertex: Vec<Pin>,
    vertex_choices: Vec<Choice>,
    /// The same for the geometry set's mesh form (`GEOMETRY_FREE` rows left out).
    geometry: Vec<Pin>,
    geometry_choices: Vec<Choice>,
    /// The SPI_PS_INPUT_CNTL bits no field takes beyond OFFSET: every interpolant's word.
    cntl_mask: u32,
}

/// The census names of the `Counted` fields, by row (one name for the rows of one field: SPI_PS_INPUT_CNTL_0..19 and 20..31 share a layout).
const COUNTED_NAMES: &[(&str, &str)] = &[
    ("ctx-0303", "SPI_PS_INPUT_CNTL.ROTATE_PC_PTR"),
    ("ctx-0316", "SPI_PS_INPUT_CNTL.ROTATE_PC_PTR"),
    ("ctx-0308", "SPI_PS_INPUT_CNTL.USE_DEFAULT_ATTR1"),
    ("ctx-0319", "SPI_PS_INPUT_CNTL.USE_DEFAULT_ATTR1"),
    ("ctx-0309", "SPI_PS_INPUT_CNTL.DEFAULT_VAL_ATTR1"),
    ("ctx-0320", "SPI_PS_INPUT_CNTL.DEFAULT_VAL_ATTR1"),
    ("ctx-0310", "SPI_PS_INPUT_CNTL.PT_SPRITE_TEX_ATTR1"),
    ("ctx-0368", "SPI_PS_IN_CONTROL.LATE_PC_DEALLOC"),
    ("ctx-0324", "SPI_VS_OUT_CONFIG.VS_HALF_PACK"),
    ("ctx-0370", "SPI_PS_IN_CONTROL.BC_OPTIMIZE_DISABLE"),
    ("ctx-0367", "SPI_PS_IN_CONTROL.OFFCHIP_PARAM_EN"),
    ("ctx-0372", "SPI_BARYC_CNTL.PERSP_CENTER_CNTL"),
    ("ctx-0373", "SPI_BARYC_CNTL.PERSP_CENTROID_CNTL"),
    ("ctx-0374", "SPI_BARYC_CNTL.LINEAR_CENTER_CNTL"),
    ("ctx-0375", "SPI_BARYC_CNTL.LINEAR_CENTROID_CNTL"),
    ("ctx-1091", "SPI_PS_IN_CONTROL.PARAM_GEN"),
    ("sh-0009", "SPI_SHADER_PGM_RSRC1_PS.CU_GROUP_DISABLE"),
    ("sh-0107", "SPI_SHADER_PGM_RSRC1_GS.CU_GROUP_ENABLE"),
    ("sh-0013", "SPI_SHADER_PGM_RSRC1_PS.FWD_PROGRESS"),
    ("sh-0111", "SPI_SHADER_PGM_RSRC1_GS.FWD_PROGRESS"),
];

/// The bits of an SPI_PS_INPUT_CNTL word the decode takes without reading (ROTATE_PC_PTR 11 of a word that is not a passthrough input, USE_DEFAULT_ATTR1 20, DEFAULT_VAL_ATTR1
/// 22:21, PT_SPRITE_TEX_ATTR1 23: the `Counted` fields of the interpolant words), and of an SPI_PS_IN_CONTROL word (LATE_PC_DEALLOC 8). The store
/// builder that makes a record from a draw's registers (`direct::store::fromsave`) drops them, so a record never depends on them.
pub(crate) const PS_INPUT_CNTL_NO_EFFECT: u32 = (1 << 11) | (1 << 20) | (3 << 21) | (1 << 23);
pub(crate) const PS_IN_CONTROL_NO_EFFECT: u32 = (1 << 6) | (1 << 7) | (1 << 8) | (1 << 14);

/// The `Counted` fields of the registers in force that hold a nonzero value the decode takes without reading it, by name, each once (the replay
/// census's rows `reg_field_no_effect:<name>`). An interpolant word counts only inside NUM_INTERP + NUM_PRIM_INTERP. Census only:
/// no draw calls it, so it costs the frame nothing.
pub(super) fn counted_nonzero(regs: &Regs) -> Vec<&'static str> {
    let words = pixel_input_total(targets::ctx(regs, SPI_PS_IN_CONTROL)).min(32);
    let mut out: Vec<&'static str> = Vec::new();
    for f in FIELDS.iter().filter(|f| matches!(f.rule, Rule::Counted)) {
        let Some(&(_, name)) = COUNTED_NAMES.iter().find(|(row, _)| *row == f.row) else { continue };
        let mask = (((1u64 << f.w) - 1) as u32) << f.lo;
        let per_word = f.addr == SPI_PS_INPUT_CNTL_0 || f.addr == SPI_PS_INPUT_CNTL_0 + 80;
        let nonzero = if per_word { (0..words).any(|n| targets::ctx(regs, SPI_PS_INPUT_CNTL_0 + 4 * n) & mask != 0) } else { iface_read(regs, f.sp, f.addr) & mask != 0 };
        if nonzero && !out.contains(&name) {
            out.push(name);
        }
    }
    out
}

/// The rows of the NGG stage's registers that the geometry stage's mesh form takes under a looser rule than the vertex form. None now: since the vertex form takes
/// every SPI_SHADER_PGM_RSRC2_GS.LDS_SIZE value (`sh-0122` is `Rule::Any`: no program the engine runs as a vertex stage reads LDS), the one row the mesh form
/// freed (the workgroup memory the merged ES+GS program declares for its ES-to-GS exchange, which the mesh shader declares as shared memory, `meshgs`) is
/// free in both. The list stays for a row the two forms would rule differently.
const GEOMETRY_FREE: &[&str] = &[];

/// Whether a field is checked by the vertex stage's decode (the NGG stage's registers and the vertex-side SPI registers).
fn vertex_side(f: &Fld) -> bool {
    f.refusal.starts_with("ngg_") || f.sp == Sp::Ctx && matches!(f.addr, 0x286C4 | 0x28708 | 0x2870C)
}

/// EXCP_EN's first bit in the pixel stage's RSRC2 ([24:16]) and in the NGG stage's, the GS RSRC2 ([15:7]) (Mesa gfx103.json, SPI_SHADER_PGM_RSRC2_PS and _GS).
const PS_EXCP_SHIFT: u32 = 16;
const GS_EXCP_SHIFT: u32 = 7;

/// A stage with a trap handler present (RSRC2 TRAP_PRESENT) and an exception enabled (EXCP_EN, nine bits at `shift`): the exception would take a trap into
/// the handler (RDNA 2 ISA 3.5 Table 4 "Enabled means if the exception occurs and TRAP_EN==1, a trap is taken", 3.10), whose code is system code no source
/// defines, so the stage is refused by name. With no handler "all traps and exceptions are ignored" (ISA 3.10): every EXCP_EN value is taken and carried in
/// `FloatMode::excp_en` (`FIELDS`, `src::EXCP`). Cost: two mask tests per stage per draw.
fn excp_trap_refusal(rsrc2: u32, shift: u32) -> Option<&'static str> {
    (rsrc2 & translate::RSRC2_TRAP_PRESENT != 0 && (rsrc2 >> shift) & u32::from(translate::floatmode::EXCP_EN_MASK) != 0).then_some(EXCP_WITH_TRAP_HANDLER)
}

/// The refusal of a stage with a trap handler present and an exception enabled (`excp_trap_refusal`).
const EXCP_WITH_TRAP_HANDLER: &str = "excp_en_with_trap_handler";

fn folded() -> &'static Folded {
    static FOLDED: std::sync::OnceLock<Folded> = std::sync::OnceLock::new();
    FOLDED.get_or_init(|| {
        let mut out = Folded::default();
        for f in FIELDS {
            // DUP is taken on a 32-bit input and refused with the 16-bit form (`pixel_control_valid`): its bit stays in the reserved mask.
            if matches!(f.rule, Rule::Words) && f.src == src::DUP {
                out.cntl_mask |= (((1u64 << f.w) - 1) as u32) << f.lo;
                continue;
            }
            let Rule::Only(values) = f.rule else { continue };
            let mask = ((1u64 << f.w) - 1) as u32;
            // Fields the decode reads itself: the interpolant offset and count, the colour format nibbles.
            if matches!(f.refusal, "ps_input_offset" | "ps_in_control_count" | "spi_col_format") {
                continue;
            }
            if f.refusal == "ps_input_control_bits" {
                out.cntl_mask |= mask << f.lo;
                continue;
            }
            // A field whose list is every value it can hold takes anything.
            if values.len() as u64 == 1u64 << f.w {
                continue;
            }
            let vertex = vertex_side(f);
            let geometry = vertex && !GEOMETRY_FREE.contains(&f.row);
            if values.len() == 1 {
                let mut put = |pins: &mut Vec<Pin>| {
                    let (sp, addr) = (f.sp, f.addr);
                    match pins.iter_mut().find(|p| p.sp == sp && p.addr == addr && p.refusal == f.refusal) {
                        Some(p) => {
                            p.mask |= mask << f.lo;
                            p.want |= values[0] << f.lo;
                        }
                        None => pins.push(Pin { sp, addr, mask: mask << f.lo, want: values[0] << f.lo, refusal: f.refusal }),
                    }
                };
                put(if vertex { &mut out.vertex } else { &mut out.pixel });
                if geometry {
                    put(&mut out.geometry);
                }
            } else {
                let choice = || Choice { sp: f.sp, addr: f.addr, lo: f.lo, mask, values, refusal: f.refusal };
                if vertex { out.vertex_choices.push(choice()) } else { out.pixel_choices.push(choice()) }
                if geometry {
                    out.geometry_choices.push(choice());
                }
            }
        }
        out
    })
}

#[cfg(test)]
#[test]
fn cp3resid_stage_pins_and_choices_are_proof_inputs() {
    use super::regs::regvalid::{DRAW_CTX, DRAW_SH, Gate};
    let folded = folded();
    for (pins, choices, gate) in [
        (&folded.vertex, &folded.vertex_choices, Gate::Always),
        (&folded.pixel, &folded.pixel_choices, Gate::PsOn),
    ] {
        for (space, addr) in pins.iter().map(|p| (p.sp, p.addr)).chain(choices.iter().map(|p| (p.sp, p.addr))) {
            let table = match space { Sp::Ctx => DRAW_CTX, Sp::Sh => DRAW_SH };
            assert!(table.iter().any(|e| e.addr == addr && (e.gate == gate || e.gate == Gate::Always)),
                "proof for stage input {addr:#x} ({gate:?})");
        }
    }
}

#[cfg(test)]
#[test]
fn cp3resid_user_data_reads_the_declared_run_only() {
    use super::regs::Space;

    let mut regs = Regs::new();
    regs.set(Space::Sh, GS_USER_DATA, 42);
    regs.set(Space::Sh, GS_USER_DATA + 1, 99);
    regs.unprove_range(Space::Sh, GS_USER_DATA + 1, 31);
    assert!(vertex_user(&regs).is_empty());
    regs.set(Space::Sh, GS_RSRC2, 1 << 1);
    assert_eq!(vertex_user(&regs), [42]);
}

/// The first register of `pins` and `choices` whose value is not the one the decode takes, as its refusal name.
fn iface_refusal(regs: &Regs, pins: &[Pin], choices: &[Choice]) -> Option<&'static str> {
    iface_refusal_free(regs, pins, choices, &[])
}

/// `iface_refusal` with bits of some registers left out of the pins: `free` is `(address, mask)` pairs, the bits another rule of the decode judges (a
/// per-sample draw's POS_FLOAT_LOCATION and ANCILLARY bit, `pixel_spec`). No allocation; the slice is empty for every draw that is not per-sample.
fn iface_refusal_free(regs: &Regs, pins: &[Pin], choices: &[Choice], free: &[(u32, u32)]) -> Option<&'static str> {
    outcome_seal::adopt_interface(&mut rdna::seal::Evaluation::off(), regs, pins, choices, free)
}

#[inline(always)]
fn decide_interface<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, regs: &Regs, pins: &[Pin],
    choices: &[Choice], free: &[(u32, u32)],
) -> Option<&'static str> {
    let refusal = pins.iter().find(|pin| pin_refused(regs, pin, free)).map(|pin| pin.refusal)
        .or_else(|| choices.iter().find(|choice| choice_refused(regs, choice)).map(|choice| choice.refusal));
    if let Some(reason) = refusal {
        return rdna::decide!(P, evaluation, "translation.stage.interface.refused", Some(reason));
    }
    rdna::decide!(P, evaluation, "translation.stage.interface.accepted", None)
}

fn pin_refused(regs: &Regs, pin: &Pin, free: &[(u32, u32)]) -> bool {
    let mask = pin_mask(pin, free);
    !predicate::pin(pin, mask, iface_read(regs, pin.sp, pin.addr)).passes()
}

fn pin_mask(pin: &Pin, free: &[(u32, u32)]) -> u32 {
    free.iter().filter(|f| f.0 == pin.addr).fold(pin.mask, |m, f| m & !f.1)
}

fn choice_refused(regs: &Regs, choice: &Choice) -> bool {
    !choice_accepts(choice, (iface_read(regs, choice.sp, choice.addr) >> choice.lo) & choice.mask)
}

fn choice_accepts(choice: &Choice, value: u32) -> bool {
    predicate::choice(choice, value).passes()
}

fn native_mrt_class(info: u32) -> u8 {
    outcome_seal::adopt_mrt_class(&mut rdna::seal::Evaluation::off(), info)
}

fn pixel_mrt_class(info: u32) -> u8 {
    let class = native_mrt_class(info);
    #[cfg(test)]
    translation_checks::observe_mrt(class);
    class
}

fn stage_atomic(inst: &rdna::Inst) -> bool {
    close_seal::adopt_atomic(&mut rdna::seal::Evaluation::off(), inst)
}

fn vertex_legacy_stages(stages: u32) -> bool {
    !predicate::legacy(stages).passes()
}

fn pixel_free_fields(per_sample: bool) -> &'static [(u32, u32)] {
    if per_sample { &[(SPI_BARYC_CNTL, 3 << 16), (SPI_PS_INPUT_ADDR, 1 << 13)] } else { &[] }
}

fn sample_position_bad(baryc: u32) -> bool {
    !predicate::sample_position(baryc).passes()
}

fn sample_coverage_bad(input_addr: u32) -> bool {
    !predicate::sample_coverage(input_addr).passes()
}

pub(crate) const PS_VERTEX_INPUT_COUNT_MASK: u32 = 0x3f;
pub(crate) const PS_PRIMITIVE_INPUT_COUNT_MASK: u32 = 0x1f << 9;

pub(crate) const fn pixel_primitive_input_count(control: u32) -> u32 {
    (control & PS_PRIMITIVE_INPUT_COUNT_MASK) >> 9
}

/// GFX10.3 supplies the per-vertex inputs first, followed by the per-primitive inputs, in one 32-word register array.
pub(crate) const fn pixel_input_total(control: u32) -> u32 {
    (control & PS_VERTEX_INPUT_COUNT_MASK) + pixel_primitive_input_count(control)
}

pub(crate) const fn primitive_export_count(vs_out_config: u32) -> u32 {
    (vs_out_config >> 8) & 0x1f
}

pub(crate) const PRIM_INTERP_PRODUCER_UNSUPPORTED: &str = "prim_interp_producer_unsupported";
pub(crate) const PRIM_INTERP_CONTROL_UNRECORDED: &str = "prim_interp_control_unrecorded";
pub(crate) const PS_IN_CONTROL_COUNT: &str = "ps_in_control_count";

/// N22-PS4: whether the per-primitive tail of a pixel stage has a producer this device can run. A vertex stage that exports primitive parameters
/// (SPI_VS_OUT_CONFIG.PRIM_EXPORT_COUNT, bits 12:8, nonzero) is the producer the game wrote: the only Vulkan form that writes a value for each primitive is the
/// mesh form's `PerPrimitiveEXT` output (`rdna::translate::meshgs::output_primitive`), so the producer is run where the device offers the mesh stage
/// (`offer_mesh::is_enabled`; a device that reports none keeps the named stop) and, at the pair, where the vertex stage is that form (`fromsave`, `tool`).
/// With no primitive export the tail is the constant each input's DEFAULT_VAL names (`primitive_input_default`, RADV's own form), which needs no producer.
pub(crate) fn primitive_inputs_have_producer(mesh_offered: bool, primitive_exports: u32, tail_defaults: bool) -> bool {
    if primitive_exports != 0 { mesh_offered } else { tail_defaults }
}

/// RADV writes OFFSET 0x20 and DEFAULT_VAL for these inputs, with no flat, sprite, or FP16 form.
pub(crate) fn primitive_input_default(word: u32) -> bool {
    let inert = PS_INPUT_CNTL_NO_EFFECT | pixel_input_dup_inert(word) | pixel_input_valid_inert(word) | (0xf << 13); // CYL_WRAP has no effect on a constant.
    word & !inert & !(3 << 8) == 0x20
}

/// No instruction of the stage exports a parameter (targets 32 to 63) or leaves the program by a call or an indirect jump.
pub(crate) fn exports_no_parameter(insts: &[rdna::Inst]) -> bool {
    insts.iter().all(|i| {
        !(i.enc == rdna::Enc::Exp && (32..64).contains(&i.exp_target()))
            && !matches!(i.base_name(), Some("s_setpc_b64" | "s_swappc_b64" | "s_call_b64"))
    })
}

/// The pixel attributes a stage's code reads: the ATTR field of each VINTRP instruction and the low six bits of SRC0 of the three 16-bit
/// VOP3 interpolations (RDNA 2 ISA 10.4.2 and 10.4.3). None when the code could read a parameter another way: an LDS instruction or an
/// LDS_DIRECT operand (254; the parameters are in LDS), an instruction the decode does not name, an interpolation in another encoding, or
/// a jump out of the listed code. An attribute missing from the set reaches no instruction of the program, so its input control is inert.
/// Cost: one pass over the program, once per distinct draw key (`Book::shared_key` caches it).
pub(crate) fn pixel_attributes_read(insts: &[rdna::Inst]) -> Option<std::collections::BTreeSet<u32>> {
    use rdna::Enc;
    let mut read = std::collections::BTreeSet::new();
    for i in insts {
        let name = i.base_name()?;
        if i.enc == Enc::Ds || matches!(name, "s_setpc_b64" | "s_swappc_b64" | "s_call_b64") {
            return None;
        }
        if matches!(i.enc, Enc::Vop1 | Enc::Vop2 | Enc::Vopc | Enc::Vop3 | Enc::Vop3p) && (0..3).any(|k| i.src(k) == 254) {
            return None;
        }
        match i.enc {
            Enc::Vintrp => {
                read.insert(i.intrp_attr());
            }
            Enc::Vop3 if matches!(name, "v_interp_p1ll_f16" | "v_interp_p1lv_f16") || name.starts_with("v_interp_p2_f16") => {
                read.insert(u32::from(i.src(0)) & 63);
            }
            _ if name.starts_with("v_interp_") => return None,
            _ => {}
        }
    }
    Some(read)
}

fn pixel_input_count(control: u32) -> Option<u32> {
    let count = pixel_input_total(control);
    predicate::input_count(count).passes().then_some(count)
}

fn pixel_export_bad(col: u32, slot: u32) -> bool {
    !predicate::export_format(col, slot).passes()
}

fn pixel_input_layout_matches(enable: u32, address: u32) -> bool {
    predicate::input_enable(enable, address).passes()
}

pub(crate) fn native_ps_input_control_valid(word: u32) -> bool {
    pixel_control_valid(word, folded().cntl_mask) && ps_input_of(word).is_some()
}

fn pixel_control_valid(word: u32, reserved: u32) -> bool {
    // DUP (18) of a 32-bit input is inert (`pixel_input_dup_inert`); with the 16-bit form it stays a reserved bit (no source defines it). ATTR0_VALID (24) and
    // ATTR1_VALID (25) are not reserved bits at all: with FP16_INTERP_MODE (19) clear they are inert (`pixel_input_valid_inert`), with it set they name which halves
    // the 16-bit input holds (`pixel_fp16`), every combination of the two being a form (a read of a half the word does not mark valid is the translation's own
    // named refusal, `ps_input_fp16_half_invalid`), beside the passthrough form and a CYL_WRAP channel as well (`translate::mem::fp16_params`).
    predicate::input_bits(word & !pixel_input_dup_inert(word), reserved).passes()
}

/// A word the pixel input control refuses by its reserved bits (DUP with the 16-bit form: `src::DUP`), for the tests and fixtures that need one.
#[allow(dead_code)]
pub(crate) const RESERVED_CONTROL_PROBE: u32 = (1 << 18) | (1 << 19);

/// ATTR0_VALID (24) and ATTR1_VALID (25) of an input word when they are inert: the word is a 32-bit input (FP16_INTERP_MODE 0), for which the two bits say
/// nothing (they are the valid flags of the two packed 16-bit attributes of one parameter dword: RADV `radv_ps_input_type_bits` and radeonsi
/// `si_emit_spi_map` set them only with FP16_INTERP_MODE, and a 32-bit interpolant is the parameter's 32-bit value whatever they hold: best evidence, named
/// `attr_valid_32bit_inert`, G391), else 0. The store builder drops them from a record (`direct::store::fromsave::record_control`), as it drops DUP of a 32-bit
/// input (`pixel_input_dup_inert`). Cost: two bit tests.
pub(crate) fn pixel_input_valid_inert(word: u32) -> u32 {
    if word >> 19 & 1 == 0 { word & (3 << 24) } else { 0 }
}

/// The DUP bit (18) of an input word when it is inert: the word is a 32-bit input (FP16_INTERP_MODE 0), which has no second 16-bit attribute for the
/// second-attribute block to act on (`src::DUP`, best evidence `dup_32bit_inert`), else 0. The store builder drops it from a record
/// (`direct::store::fromsave`) as it drops the counted bits, so a record never depends on it. Cost: two bit tests.
pub(crate) fn pixel_input_dup_inert(word: u32) -> u32 {
    if word >> 19 & 1 == 0 { word & (1 << 18) } else { 0 }
}

/// The 16-bit form of an input word for `PsWords::fp16` (`translate::FP16_*`): 0 for a 32-bit input. The second half's own source (USE_DEFAULT_ATTR1 with DEFAULT_VAL_ATTR1, PT_SPRITE_TEX_ATTR1) is
/// read only with ATTR1_VALID: the fields' own names are the best evidence (G391, `attr1_by_name`): PAL and RADV never set them.
pub(crate) fn pixel_fp16(control: u32) -> u8 {
    if control >> 19 & 1 == 0 {
        return 0;
    }
    // ATTR0_VALID marks the low half valid; without it the low half is not (a program that reads it gets the translation's `ps_input_fp16_half_invalid`).
    let mut w = translate::FP16_ON;
    if control >> 24 & 1 != 0 {
        w |= translate::FP16_ATTR0;
    }
    if control >> 17 & 1 != 0 {
        w |= translate::FP16_SPRITE0;
    }
    if control >> 25 & 1 != 0 {
        w |= translate::FP16_ATTR1;
        if control >> 20 & 1 != 0 {
            w |= translate::FP16_DEFAULT1 | ((control >> 21 & 3) as u8) << translate::FP16_DEFAULT_VAL_SHIFT;
        } else if control >> 23 & 1 != 0 {
            w |= translate::FP16_SPRITE1;
        }
    }
    w
}

fn pixel_wrap_supported(barycentric: bool, needs_wrap: bool) -> bool {
    predicate::input_wrap(barycentric, needs_wrap).passes()
}

fn pixel_input_offset_bad(control: u32) -> bool {
    !predicate::input_offset(control).passes()
}

/// How an SPI_PS_INPUT_CNTL word reads the parameter cache (OFFSET, FLAT_SHADE, DEFAULT_VAL and ROTATE_PC_PTR).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum InputForm {
    /// OFFSET 0 to 31: parameter OFFSET, interpolated (FLAT_SHADE 0) or the provoking vertex's (1).
    Parameter,
    /// OFFSET 0x20 with no FLAT_SHADE: the DEFAULT_VAL constant (RADV `offset_to_ps_input`).
    Constant(u8),
    /// OFFSET bit 5 with a parameter (OFFSET 0x21 to 0x3F, or 0x20 for parameter 0 with FLAT_SHADE and DEFAULT_VAL 0): the parameter cache is
    /// read in passthrough mode, each vertex's raw value (RADV `radv_ps_input_type_bits`: OFFSET(1 << 5) and FLAT_SHADE, "Force parameter
    /// cache to be read in passthrough mode"); `strict` is ROTATE_PC_PTR ("Rotate parameter cache contents to strict vertex order").
    Passthrough { strict: bool },
}

/// The form of an SPI_PS_INPUT_CNTL word (every word has one: the result is `Some` for every value, the `Option` is kept for the callers' signatures).
/// OFFSET 0x20 is the DEFAULT_VAL constant (RADV `radv_precompute_vgt_ps_inputs` writes `OFFSET(0x20) | DEFAULT_VAL(v)` for a constant or undefined slot and
/// `radv_ps_input_type_bits` ORs FLAT_SHADE on top of it for a flat input; radeonsi `si_emit_spi_map` reads OFFSET 0x20 as the default form before it reads
/// FLAT_SHADE), whatever FLAT_SHADE holds, except the one word RADV writes for the passthrough of parameter 0: OFFSET 0x20 with FLAT_SHADE and DEFAULT_VAL 0.
/// OFFSET 0x21 to 0x3F without FLAT_SHADE is the passthrough form too (RADV never writes it; the source ties the passthrough form to OFFSET bit 5, and
/// FLAT_SHADE only says which vertex a non-passthrough read takes): best evidence, named in the field's `src`. Cost: three bit tests.
pub(crate) fn pixel_input_form(control: u32) -> Option<InputForm> {
    let offset = control & 63;
    let flat = control & (1 << 10) != 0;
    let default = ((control >> 8) & 3) as u8;
    let strict = control & (1 << 11) != 0;
    match offset {
        0..=31 => Some(InputForm::Parameter),
        32 if !flat || default != 0 => Some(InputForm::Constant(default)),
        32 => Some(InputForm::Passthrough { strict }),
        _ => Some(InputForm::Passthrough { strict }),
    }
}

/// The translator's input of an SPI_PS_INPUT_CNTL word (`pixel_input_form` Some): the parameter, whether it is flat-shaded, and the constant.
/// The one rule of the draw (`pixel_seal`) and of the whole-game store (`direct::store_id`).
pub(crate) fn ps_input_of(control: u32) -> Option<PsInput> {
    let flat = control & (1 << 10) != 0;
    Some(match pixel_input_form(control)? {
        InputForm::Constant(default) => PsInput { param: 0, flat, default: Some(default) },
        InputForm::Parameter | InputForm::Passthrough { .. } => PsInput { param: (control & 31) as u8, flat, default: None },
    })
}

/// The 4-bit CYL_WRAP mask of an interpolated parameter input; 0 for a constant, a flat input and a passthrough input (nothing is interpolated).
fn pixel_cyl_wrap(control: u32) -> u8 {
    match pixel_input_form(control) {
        Some(InputForm::Parameter) if control & (1 << 10) == 0 => ((control >> 13) & 0xf) as u8,
        _ => 0,
    }
}

/// The passthrough form of an input word for `PsWords::passthrough`: 1 the parameter cache as it is, 2 in strict vertex order (ROTATE_PC_PTR 1).
pub(crate) fn pixel_input_passthrough(control: u32) -> u8 {
    match pixel_input_form(control) {
        Some(InputForm::Passthrough { strict }) => 1 + u8::from(strict),
        _ => 0,
    }
}

/// What an input word needs of the device's per-vertex values (`Spec::barycentric` or the geometry-stage route): the CYL_WRAP mask of an
/// interpolated parameter, and `PASSTHROUGH_NEEDS_VERTICES` for a passthrough input. 0: nothing.
const PASSTHROUGH_NEEDS_VERTICES: u8 = 0x10;
fn pixel_input_wrap(control: u32) -> u8 {
    pixel_cyl_wrap(control) | if pixel_input_passthrough(control) != 0 { PASSTHROUGH_NEEDS_VERTICES } else { 0 }
}

fn stage_failure(error: Refuse, field: impl std::fmt::Display, evidence: &mut Evidence) {
    if let Some(input) = error.detail.strip_prefix("unknown:") {
        evidence.unevaluated(format!("{field}:{input}"));
        return;
    }
    if error.detail == cs_refusal::UNRUN_WRITER_READ {
        let writers = error.addr.map_or_else(Vec::new, |base| evidence.overlapping_writers(GuestRange { base, len: 4 }, true));
        evidence.dependency(error.detail, writers);
        evidence.detail(error.detail, field.to_string());
        return;
    }
    let name = if error.name == refusal::STAGE_PREPARE_FAILED {
        format!("{}:{}", error.name, error.detail)
    } else {
        error.name.to_owned()
    };
    evidence.failure(&name);
    evidence.detail(&name, field.to_string());
    if let Some(addr) = error.addr {
        evidence.detail(&name, format!("operand:{addr:#x}"));
    }
}

#[cfg(test)]
fn survey_sample_mode(regs: &Regs) -> Option<bool> {
    match regs.proven_addr(0x28be0).then(|| super::msaa::log2_samples(regs)) {
        Some(Ok(0) | Err(_)) => Some(false),
        Some(Ok(_)) => regs.proven_addr(0x28804).then(|| (targets::ctx(regs, 0x28804) >> 4) & 7 != 0),
        None => None,
    }
}

#[cfg(test)]
const END_PGM: u32 = 0xBF81_0000;

/// No instruction of the program leaves it: every branch lands on an instruction start inside it, and none jumps or
/// calls through a register.
fn closed_prefix(insts: &[rdna::Inst]) -> bool {
    let end = insts.last().map_or(0, |l| l.pc + l.len as u32 * 4);
    insts.last().is_some_and(rdna::Inst::is_endpgm) && insts.iter().all(|i| {
        let indirect = i.name().is_some_and(|n| n.starts_with("s_setpc") || n.starts_with("s_swappc") || n.starts_with("s_call"));
        let lands = i.branch_target().is_none_or(|t| t < end && insts.binary_search_by_key(&t, |j| j.pc).is_ok());
        !indirect && lands
    })
}

/// The one spec every draw of a program has (no variants): what a stage's `ResSpec`s say comes from its instructions and the
/// engine, never from the words of a descriptor a draw binds.
///
/// * Buffers and globals are read by device address (`Spec::addresses`): the fixed layout has no storage buffer descriptor.
/// * A buffer the program reads or writes by format is converted by the card's own units (`FORMAT_NATIVE`): a vertex input
///   attribute or a texel buffer view, by what the code does with it (`translate::fmtplan`); the draw gives the unit the V#'s
///   format. A device-selected V# can feed an instruction-owned dword unpack by address; a unit that needs the V# format on the CPU
///   still reports `desc_gpu_formatted_buffer_written`.
///   A program whose formatted accesses no unit takes is the named refusal `fmtplan` gives (`buffer_format_d16_unsupported`, ...).
/// * An image whose T# a shader of the frame wrote has the dimension its MIMG instructions name (RDNA 2 ISA, MIMG DIM) and the
///   class its use gives (`one_form_images` or `table_form`). A dimension that is not one is a named refusal.
#[inline]
fn pixel_pops(shader: u32, interlock: bool) -> Result<targets::PopsForm, &'static str> {
    translation_decision!(PopsOffer, outcome_seal::adopt_pops_form(
        &mut rdna::seal::Evaluation::off(), shader, interlock,
    ), Result::is_ok)
}

#[inline]
fn pops_precedence(insts: &[rdna::Inst], spec: &Spec) -> Option<Refuse> {
    close_seal::adopt_pops(&mut rdna::seal::Evaluation::off(), insts, spec)
}

#[inline]
fn uses_empty_table(stood: &[StandIn]) -> bool {
    translation_decision!(EmptyTable,
        field_seal::native_field(field_seal::Field::EmptyTable(stood)),
        |v: &bool| *v)
}

#[inline]
fn stage_payload(result: Result<SgprBlock, Refuse>) -> Result<SgprBlock, Refuse> {
    translation_decision!(Payload, outcome_seal::adopt_payload(&mut rdna::seal::Evaluation::off(), result, |_| (None, true)).0, Result::is_ok)
}

#[inline]
fn stage_program<T, E>(result: Result<T, E>) -> Result<T, E> {
    translation_decision!(Program, result, Result::is_ok)
}

#[inline]
fn stage_program_sealed(result: Result<Arc<Code>, Refuse>) -> Result<Arc<Code>, Refuse> {
    translation_decision!(Program, outcome_seal::adopt_program(&mut rdna::seal::Evaluation::off(), result), Result::is_ok)
}

#[inline]
fn stage_resource_spec(planned: &Planned, facts: &Facts, spec: &mut Spec) -> Result<(), Refuse> {
    translation_decision!(ResourceSpec, outcome_seal::adopt_resource_spec(
        &mut rdna::seal::Evaluation::off(), planned, facts, spec,
    ), Result::is_ok).map_err(failed)
}

#[inline(always)]
fn native_format_plan(insts: &[rdna::Inst], plan: &Plan, vertex: bool) -> Result<Arc<translate::fmtplan::FormatPlan>, &'static str> {
    outcome_seal::adopt_format_plan(&mut rdna::seal::Evaluation::off(), insts, plan, vertex).map(Arc::new)
}

fn native_specs(planned: &Planned, facts: &Facts, spec: &mut Spec) -> Result<(), &'static str> {
    native_specs_with_format(planned, facts, spec, |planned| predicate::format(planned).0)
}

#[inline]
fn native_specs_with_format<'a>(
    planned: &'a Planned, facts: &Facts, spec: &mut Spec,
    format: impl FnOnce(&'a Planned) -> Result<&'a translate::fmtplan::FormatPlan, &'static str>,
) -> Result<(), &'static str> {
    if planned.formats != 0 {
        let fmt = format(planned)?;
        for g in &facts.gpu {
            if g.kind == Kind::Buffer && planned.formats & (1 << g.res.min(63)) != 0
                && fmt.device_unpack_offset(g.res).is_none()
            {
                return Err(cs_refusal::DESC_GPU_FORMATTED_BUFFER_WRITTEN);
            }
        }
        for (i, r) in spec.resources.iter_mut().enumerate() {
            if let ResSpec::Buffer { format, dst_sel } = r {
                if planned.formats & (1 << i.min(63)) != 0 {
                    (*format, *dst_sel) = (translate::FORMAT_NATIVE, 0);
                }
            }
        }
        limit_vertex_inputs(spec, fmt);
    }
    for g in &facts.gpu {
        match g.kind {
            Kind::Image if g.table => {
                let f = planned.table_images.iter().find(|(i, _)| *i == g.res).map(|(_, f)| f).ok_or("image_dim_unknown")?;
                let form = table_form(f)?;
                spec.bindless |= matches!(form, ResSpec::Image { class: NumClass::Any, .. });
                spec.resources[g.res] = form;
            }
            Kind::Image => {
                let f = planned.images.iter().find(|(i, _)| *i == g.res).map(|(_, f)| f).ok_or("image_dim_unknown")?;
                let [d] = f.dims.iter().copied().collect::<Vec<_>>()[..] else { return Err(if f.dims.is_empty() { "image_dim_unknown" } else { "image_dim_not_single" }) };
                spec.resources[g.res] = ResSpec::Image { dim: translate::dims_of_mimg(d)[0], class: if f.class_agnostic() { NumClass::Any } else { NumClass::Float }, depth: false };
            }
            _ => {}
        }
    }
    spec.addresses = addressable(&planned.plan);
    Ok(())
}

/// Whether a stage has a buffer or a global base: the resources the dyn_buffers form reads by device address.
fn addressable(plan: &Plan) -> bool {
    plan.resources.iter().any(|r| matches!(r.kind, ResKind::Buffer | ResKind::Global))
}

// ---------------------------------------------------------------------------------------------
// The input words' census counts
// ---------------------------------------------------------------------------------------------

/// Count the input words of one pixel stage decode in the owning replay.
fn note_ps_words(m: &mut std::collections::BTreeMap<String, u64>, baryc: u32, words: &translate::PsWords) {
    if (baryc >> 20) & 1 != 0 {
        *m.entry("ps_pos_ulc".into()).or_insert(0) += 1;
    }
    if words.pos_center {
        *m.entry("ps_pos_center".into()).or_insert(0) += 1;
    }
    *m.entry(format!("ps_front_face_bits:{}", (baryc >> 24) & 1)).or_insert(0) += 1;
    for &mask in words.cyl_wrap.iter().filter(|&&mask| mask != 0) {
        *m.entry(format!("ps_cyl_wrap:{mask}")).or_insert(0) += 1;
    }
}

/// The point sprite words of the interpolants (`PsWords::sprite`, one entry per word of `controls`, or none when no word has PT_SPRITE_TEX):
/// the override of each channel and PNT_SPRITE_TOP_1 of SPI_INTERP_CONTROL_0 (`interp`) for a word with PT_SPRITE_TEX 1, which must be a parameter
/// or a constant input of a draw that rasterizes points (`primitive`: VGT_PRIMITIVE_TYPE POINTLIST; the point coordinate is defined for point
/// primitives) with PNT_SPRITE_ENA 1 and every override code one SPI_PNT_SPRITE_OVERRIDE defines (0 to 4). A draw with no such word reads none of
/// the sprite fields. Cost: one bit test per interpolant; the rest only for a sprite word.
fn pixel_sprites(controls: &[u32], interp: u32, primitive: impl FnOnce() -> u32) -> Result<Vec<u16>, &'static str> {
    // A word with PT_SPRITE_TEX, or with PT_SPRITE_TEX_ATTR1 for the high half of a 16-bit input (`pixel_fp16`).
    let sprite_word = |c: u32| c & (1 << 17) != 0 || pixel_fp16(c) & translate::FP16_SPRITE1 != 0;
    if !controls.iter().any(|&c| sprite_word(c)) {
        return Ok(Vec::new());
    }
    if interp & (1 << 1) == 0 {
        return Err("ps_point_sprite_disabled");
    }
    if (2..14).step_by(3).any(|lo| (interp >> lo) & 7 > u32::from(translate::SPRITE_SEL_NONE)) {
        return Err("ps_point_sprite_override");
    }
    if primitive() != VGT_POINTLIST {
        return Err("ps_point_coord_not_point");
    }
    let word = translate::SPRITE_ON | ((interp >> 2) & 0xFFF) as u16 | if interp & (1 << 14) != 0 { translate::SPRITE_TOP_1 } else { 0 };
    controls.iter().map(|&c| {
        if !sprite_word(c) {
            return Ok(0);
        }
        match pixel_input_form(c) {
            Some(InputForm::Parameter | InputForm::Constant(_)) => Ok(word),
            _ => Err("ps_point_sprite_form"),
        }
    }).collect()
}

/// The pixel stage's input words (`translate::PsWords`) of SPI_BARYC_CNTL (`baryc`), SPI_PS_INPUT_ADDR (`input_addr`) and the raw
/// SPI_PS_INPUT_CNTL_n words of its interpolants (`controls`). The one rule of a draw (`pixel_spec`) and of the whole-game store
/// (`direct::store::tool::canonical_program`, which reads the same registers from the shader object's own register pairs), so the two keys
/// agree for every value:
/// * POS_FLOAT_ULC 1 (bit 20) is a word only for a program that has POS_X_FLOAT or POS_Y_FLOAT in its input address (bits 8 and 9);
/// * FRONT_FACE_ALL_BITS 1 (bit 24) is a word only for a program that has the front face VGPR (bit 12);
/// * CYL_WRAP (bits 13 to 16 of a control) of an interpolant read from a parameter and interpolated; a constant (OFFSET 0x20) or a flat
///   input has no interpolation to wrap, so its bits change nothing and are not kept. No wrapped channel: no `cyl_wrap` entry at all.
/// A program whose registers hold none of these has the default words and so the key it always had. Cost: a few shifts per draw.
pub(crate) fn ps_words_of(baryc: u32, input_addr: u32, controls: &[u32]) -> translate::PsWords {
    let wraps: Vec<u8> = controls.iter().copied().map(pixel_cyl_wrap).collect();
    let passthrough: Vec<u8> = controls.iter().copied().map(pixel_input_passthrough).collect();
    let fp16: Vec<u8> = controls.iter().copied().map(pixel_fp16).collect();
    translate::PsWords {
        pos_ulc: (baryc >> 20) & 1 != 0 && input_addr & 0x300 != 0,
        front_all_bits: (baryc >> 24) & 1 != 0 && input_addr & 0x1000 != 0,
        cyl_wrap: if wraps.iter().any(|&m| m != 0) { wraps } else { Vec::new() },
        passthrough: if passthrough.iter().any(|&m| m != 0) { passthrough } else { Vec::new() },
        sprite: Vec::new(),
        fp16: if fp16.iter().any(|&m| m != 0) { fp16 } else { Vec::new() },
        pos_center: false,
    }
}

/// The binding number the pixel stage's bindings start at (the translator's contract: the stages share one set).
const PS_BINDING_BASE: u32 = 32;

// ---------------------------------------------------------------------------------------------
// The engine's translator options
// ---------------------------------------------------------------------------------------------

/// The translator's options for a draw stage that are the engine's own choices, not hardware meanings. The values are
/// the ones the shared store's pairs were built with (the stage spec's words are in the store key), so they are
/// constants.
struct Options {
    /// `Spec::force_dispatcher`, `dispatcher_for_loops`, `dom_nest`: structured control flow with dominator nesting.
    dom_nest: bool,
    reg_vars: bool,
    lane_guards: bool,
    mip_views: bool,
    known_active: bool,
    pkrtz_rtz: bool,
    sgpr_ubo: u8,
    /// The depth and stencil tests may run before a program that writes no memory (`early_ok`).
    early_auto: bool,
    /// Depth-comparison sampling of colour images is emulated in the translation.
    cmp_emulate: bool,
}

const OPTIONS: Options = Options {
    dom_nest: true,
    reg_vars: true,
    lane_guards: true,
    mip_views: true,
    known_active: true,
    pkrtz_rtz: true,
    sgpr_ubo: 1,
    early_auto: true,
    cmp_emulate: true,
};

/// What the device gives the options (its features and limits, as the process's Vulkan context holds them).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DeviceFacts {
    pub barycentric: bool,
    pub bary_gs: bool,
    pub robust2_null: bool,
    pub subgroup_partitioned: bool,
    /// The device offers `EarlyAndLateFragmentTests` (`offer_modes::Modes::early_and_late`): what a pixel program that writes memory
    /// under an early-then-late Z_ORDER declares (`targets::ps_order`).
    pub early_and_late: bool,
    /// The device offers the pixel interlock (`offer_modes::Modes::pixel_interlock`): what a primitive ordered pixel program declares
    /// (`targets::pops_form`).
    pub pixel_interlock: bool,
    /// What the device offers the vertex stage's outputs (`rdna::translate::posexport::Offer`: clip and cull distances, the layer and the
    /// viewport index, with the limits): reported features and limits only. A made-up report (`Default`: nothing) refuses each by name.
    pub vs_out: rdna::translate::posexport::Offer,
}

/// Test builds only: a made-up device report for the thread (a unit test has no Vulkan context). The store tool's canonical program reads the device's position
/// outputs through `DeviceFacts::of_device` as a draw's stage does; a test that builds a program that exports a layer or a viewport index gives the report it
/// builds with here, and the thread reads the process's own again when the guard drops.
#[cfg(test)]
pub(crate) mod test_device {
    use super::DeviceFacts;
    use std::cell::RefCell;

    thread_local! {
        static OFFER: RefCell<Option<DeviceFacts>> = const { RefCell::new(None) };
    }

    pub(super) fn current() -> Option<DeviceFacts> {
        OFFER.with(|o| o.borrow().clone())
    }

    /// Restores what the thread read before.
    #[must_use = "the guard restores the report when it drops"]
    pub struct Guard(Option<DeviceFacts>);

    impl Drop for Guard {
        fn drop(&mut self) {
            OFFER.with(|o| *o.borrow_mut() = self.0.take());
        }
    }

    /// This thread reads `facts` as the device's until the guard drops.
    pub(crate) fn with(facts: DeviceFacts) -> Guard {
        Guard(OFFER.with(|o| o.borrow_mut().replace(facts)))
    }
}

impl DeviceFacts {
    /// From the process's Vulkan context (all off before it exists).
    pub fn of_device() -> DeviceFacts {
        #[cfg(test)]
        if let Some(facts) = test_device::current() {
            return facts;
        }
        // (No write-back switch of the old front end is read: a native stage translation has no written-bit map, by
        // construction, see `common_spec_of`.)
        match crate::gpu::vk::try_ctx() {
            Some(c) => DeviceFacts {
                barycentric: c.barycentric,
                bary_gs: c.bary_gs,
                robust2_null: c.robust2_null,
                subgroup_partitioned: crate::gpu::vk::subgroup_partitioned(),
                early_and_late: crate::gpu::offer_modes::current().early_and_late,
                pixel_interlock: crate::gpu::offer_modes::current().pixel_interlock,
                vs_out: c.vs_out,
            },
            None => DeviceFacts::default(),
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Programs, plans, translations
// ---------------------------------------------------------------------------------------------

/// A stage's program as read through the arena: its words up to the last instruction (`program_extent`), their
/// content hash (the store key's half) and the decoded instructions.
pub struct Code {
    pub hash: u64,
    pub words: Vec<u32>,
    pub insts: Vec<rdna::Inst>,
    /// Whether the program writes memory (`rdna::translate::writes_memory`), made once with the program: the order of the depth and
    /// stencil tests against a pixel program matters only to one that does (`targets::ps_order`).
    pub writes_memory: bool,
    /// The program exports the alpha channel to the Z target (`rdna::translate::mrtz_alpha`): a draw counts `mrtz_alpha_ignored`.
    pub mrtz_alpha: bool,
    /// The program has an export with no enabled channel to a colour target or MRTZ (`rdna::translate::exports_no_write`): a draw counts
    /// `export_enable_empty_color_no_write`.
    pub export_no_write: bool,
}

/// What the plan of a program is asked for besides the plan.
struct Planned {
    plan: Arc<Plan>,
    /// `format_resources`: the buffers whose V# format and swizzle the translation reads.
    formats: u64,
    /// What the program's formatted buffers are to the card's own units (`translate::fmtplan::format_plan`): a function of the
    /// code alone, or the refusal that names why a program has none.
    fmt: Result<Arc<translate::fmtplan::FormatPlan>, &'static str>,
    /// The image resources depth-comparison sampling instructions use.
    compared: u64,
    /// The instruction-side facts of the plan's plain image resources (`rdna::translate::mimg_facts`), by resource index:
    /// the dimensions the code names and whether it samples with a filter or a comparison. Empty when the plan has none.
    images: Vec<(usize, rdna::translate::MimgFacts)>,
    /// The corresponding facts for image tables, used by the fixed layout's table form.
    table_images: Vec<(usize, rdna::translate::MimgFacts)>,
    /// SGPR row offsets for the table resources, derived once from the plan.
    table_layouts: Arc<[Option<super::bindless::TableLayout>]>,
}

fn has_buffer_resources(plan: &Plan) -> bool {
    predicate::buffers(plan).passes()
}

fn has_image_resources(plan: &Plan) -> bool {
    predicate::images(plan).passes()
}

fn image_table(kind: ResKind) -> bool {
    predicate::image_table(kind).passes()
}

/// Why a stage did not prepare: the draw's refusal name and the detail (the old core's text is gone: the detail names
/// the branch).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Refuse {
    pub name: &'static str,
    pub detail: &'static str,
    /// The guest address of the word a `desc_block_gpu_written` refusal is about (`--run-all` asks for it to be read back).
    pub addr: Option<u64>,
}

/// The words an image resource is bound by (covdesc2t2 R3, R4; covdesc2t3 R3b; covdesc2t4): the T#'s own, or, for an unbound resource (FORMAT INVALID or in no AMD table:
/// `images::is_unbound`), the T# of its stand-in of the dimension the code's MIMG instructions name (`images::unbound_words_of`; the lowest DIM when the code
/// names several; the T#'s own TYPE when no MIMG instruction names one: such a resource is read by nothing, so any image of its own dimension is as good, and a TYPE that is no
/// image dimension is the 2D one), so that every reader of the words (spec, class, byte ranges, view) sees one ordinary T#. RDNA2 ISA 8.1.4: "A resource set to all zeros acts as an
/// unbound texture or buffer (return 0,0,0,0)" and a store to it is dropped. `read` is whether the code loads or samples the resource (`Resource::read`; an atomic is a write). The
/// kind of the stand-in follows the code:
/// * a multisampled DIM (6, 7) is the 8-sample stand-in, every sample index reading zero;
/// * a depth-comparison sample (`compared`) of a 2D, 1D, cube or array dimension is the depth stand-in (`StandIn::Depth`): the compare result goes through the view's selects of the
///   constant 0, so it is 0,0,0,0 as the unbound read is. A 3D or multisampled one has no depth image (Vulkan: `OpImageSampleDref*` needs a depth format, and a sampled image of a
///   multisampled `OpTypeImage` takes no `OpImageSample*`), so it is the NULL stand-in (below), whose sampled read returns zero;
/// * an atomic that returns no value (MIMG GLC clear, ISA "GLC means return pre-op value for atomics") is the integer stand-in of its number class in the scratch slot: it writes
///   nothing a read sees;
/// * the NULL stand-in (`images::unbound_null_words_of`, bound as a robustness2 null descriptor: VK_EXT_robustness2 makes access to one well defined, a load
///   gives zero, a store and an atomic write nothing) is every use a scratch image cannot give: an atomic that returns the value (the unbound resource returns zero, the scratch what earlier atomics
///   wrote), a resource a store goes to beside a load of it (the load reads zero, not what the store wrote), and the compare of a 3D or multisampled resource above.
/// Cost: one shift and a range test per image resource at preparation; nothing else for a bound T#.
pub(super) fn bound_image_words(w: [u32; 8], facts: Option<&translate::MimgFacts>, written: bool, read: bool) -> [u32; 8] {
    use super::images::{StandIn, unbound_null_words_of, unbound_words_of};
    if !super::images::is_unbound(&w) {
        return w;
    }
    let (ty, depth) = match facts.and_then(|f| f.dims.iter().next().copied()) {
        Some(0) => (8, 1),
        Some(1) => (9, 1),
        Some(2) => (10, 1),
        Some(3) => (11, 6),
        Some(4) => (12, 1),
        Some(5) => (13, 1),
        Some(6) => (14, 1),
        Some(7) => (15, 1),
        _ => match w[3] >> 28 {
            ty @ (8 | 10 | 12 | 13 | 14 | 15) => (ty, 1),
            11 => (11, 6),
            _ => (9, 1),
        },
    };
    let msaa = matches!(ty, 14 | 15);
    // A store beside a load (or a sample) of one unbound resource: the load reads zero whatever the store wrote, which the scratch image cannot give.
    let store_and_load = written && read;
    let Some(f) = facts else {
        return if store_and_load { unbound_null_words_of(StandIn::Colour, ty, depth) } else { unbound_words_of(StandIn::Colour, ty, depth, written) };
    };
    if let Some(class) = f.atomic {
        let kind = if class == NumClass::Sint { StandIn::Sint } else { StandIn::Uint };
        if f.atomic_returns || msaa || store_and_load {
            return unbound_null_words_of(kind, ty, depth);
        }
        return unbound_words_of(kind, ty, depth, true);
    }
    if f.compared {
        if matches!(ty, 10 | 14 | 15) {
            return unbound_null_words_of(StandIn::Depth, ty, depth);
        }
        return unbound_words_of(StandIn::Depth, ty, depth, written);
    }
    if store_and_load {
        return unbound_null_words_of(StandIn::Colour, ty, depth);
    }
    unbound_words_of(StandIn::Colour, ty, depth, written)
}

/// The refusal of a T# whose TYPE field no image instruction defines: 0 is a buffer (V#) and 1 to 7 are reserved
/// (RDNA 2 ISA, Table 45, image resource TYPE), each named by its value.
fn image_type_name(ty: u32) -> &'static str {
    const NAMES: [&str; 8] = [
        "image_type_unknown:0_buffer", "image_type_unknown:1_reserved", "image_type_unknown:2_reserved", "image_type_unknown:3_reserved",
        "image_type_unknown:4_reserved", "image_type_unknown:5_reserved", "image_type_unknown:6_reserved", "image_type_unknown:7_reserved",
    ];
    NAMES.get(ty as usize).copied().unwrap_or("image_type_unknown")
}

fn pops_translation_refusal(error: &str) -> Option<Refuse> {
    let name = translate::pops::refusal(error)?;
    Some(Refuse { name, detail: name, addr: None })
}

fn named_lowering_refusal(error: &str) -> Option<Refuse> {
    use translate::fmtplan::refusal as fr;
    pops_translation_refusal(error).or_else(|| {
        [fr::LDS_TFE, fr::D16, fr::TEXEL_OFFSET_NOT_ELEMENT].into_iter().find(|name| *name == error).map(failed)
    })
}

fn failed(detail: &'static str) -> Refuse {
    Refuse { name: refusal::STAGE_PREPARE_FAILED, detail, addr: None }
}

#[inline(always)]
fn native_pixel_interface(regs: &Regs, pins: &[Pin], choices: &[Choice], free: &[(u32, u32)]) -> Option<&'static str> {
    predicate::interface(regs, pins, choices, free, false).0
}

/// The vertex stage's output layout (`Spec::vs_out`): the register under its mask when the program exports after POS0, else none (its
/// translation is the same whatever the register holds). A layout whose enabled distance has no vector, or one the device cannot give
/// (a feature or a limit it does not report, `DeviceFacts::vs_out`), is refused by the name of what is missing.
pub(crate) fn vs_out_spec(insts: &[rdna::Inst], word: u32, device: &DeviceFacts) -> Result<Option<u32>, Refuse> {
    vs_out_spec_with(insts, word, |layout| {
        layout.check()?;
        // The two base Z planes already consume clip-distance budget.
        layout.check_offer(&device.vs_out, 2)
    })
}

#[inline]
fn vs_out_spec_with(
    insts: &[rdna::Inst], word: u32,
    check: impl FnOnce(rdna::translate::posexport::Layout) -> Result<(), &'static str>,
) -> Result<Option<u32>, Refuse> {
    use rdna::translate::posexport::{Layout, spec_word};
    spec_word(insts, word).map(|word| {
        check(Layout::of(word))?;
        Ok(word)
    }).transpose().map_err(failed)
}

/// The detail of a `desc_not_proven` refusal: the save hole kind that names the word (a static match over the kinds
/// of `issue/arena.rs`; any other kind is `other_save_hole`).
fn not_proven_detail(kind: &str) -> &'static str {
    match kind {
        "block_not_snapshotted" => "desc_not_proven:block_not_snapshotted",
        "gpu_write_not_undone" => "desc_not_proven:gpu_write_not_undone",
        "cpu_write_during_frame" => "desc_not_proven:cpu_write_during_frame",
        "gpu_home_not_written_back" => "desc_not_proven:gpu_home_not_written_back",
        "cpu_start_not_saved" => "desc_not_proven:cpu_start_not_saved",
        "cpu_version_not_kept" => "desc_not_proven:cpu_version_not_kept",
        "cpu_rewrote_between_reads" => "desc_not_proven:cpu_rewrote_between_reads",
        "read_after_cpu_wait" => "desc_not_proven:read_after_cpu_wait",
        "cpu_write_after_frame" => "desc_not_proven:cpu_write_after_frame",
        "cpu_write_unseen" => "desc_not_proven:cpu_write_unseen",
        _ => "desc_not_proven:other_save_hole",
    }
}

/// A read the arena refused: a word the save does not prove is refused (`stage_prepare_failed`, detail
/// `desc_not_proven`: the old preparation read the process's memory whatever the save proved of it), any other cause is a stage that did not
/// prepare.
fn refused(w: Why) -> Refuse {
    if w.verdict == cs_refusal::IMAGE_TABLE_EXTENT {
        Refuse { name: w.verdict, detail: w.verdict, addr: w.addr }
    } else if w.verdict == cs_refusal::DESC_NOT_PROVEN {
        failed(not_proven_detail(&w.hole))
    } else if w.verdict == cs_refusal::DESC_UNRESOLVED {
        failed("resource_dword_unresolvable")
    } else {
        Refuse { addr: w.addr, ..failed(w.verdict) }
    }
}

/// A stage prepared as far as its spec: everything but the translation.
struct Pre<F = Arc<Facts>> {
    code: Arc<Code>,
    planned: Arc<Planned>,
    spec: Spec,
    facts: F,
}

/// One prepared stage.
pub struct NativeStage {
    table_layouts: Arc<[Option<super::bindless::TableLayout>]>,
    pub code: Arc<Code>,
    pub tr: Arc<Translated>,
    pub resources: Vec<Resolved>,
    pub reads: Vec<(u64, u64)>,
    pub sgpr_data: Vec<u32>,
    loads: Vec<Job>,
    /// The resources whose descriptor words a shader of the frame wrote (the device resolves them before the draw).
    gpu: Vec<GpuRes>,
}

impl StageView for NativeStage {
    fn insts(&self) -> &[rdna::Inst] {
        &self.code.insts
    }
    fn code_words(&self) -> Option<&[u32]> {
        Some(&self.code.words)
    }
    fn code_hash(&self) -> u64 {
        self.code.hash
    }
    fn spec(&self) -> &Spec {
        &self.tr.spec
    }
    fn output(&self) -> &Output {
        &self.tr.out
    }
    fn plan(&self) -> &Plan {
        &self.tr.plan
    }
    fn translation_key(&self) -> u64 {
        self.tr.key
    }
}

/// A hull pass of the engine, made once for its programs and registers (`NativeStages::hull_stage`): the merged first stage and hull program joined, its
/// plan, its translation and the ring sizes the programs' proven reach gives (`rdna::translate::tess::ring_plan`). The draw's own words (the HS user data)
/// are not part of it.
pub struct HullPass {
    pub hull: super::hull::Hull,
    pub plan: Arc<Plan>,
    pub spirv: Vec<u32>,
    pub rings: rdna::translate::tess::RingPlan,
    /// What the pass is a function of (the programs' hashes, the resource words, the geometry, the wave size and the device's group limit).
    pub key: u64,
}

/// A tessellation draw's hull pass and the HS user data words of this draw.
pub struct HullStage {
    pub pass: Arc<HullPass>,
    /// Ring layout for this draw, including the domain program's reach.
    pub rings: translate::tess::RingPlan,
    pub user_words: Vec<u32>,
}

/// A dispatch's program and the descriptors its plan names (`NativeStages::dispatch_stage`).
pub struct DispatchStage {
    pub code: Arc<Code>,
    pub plan: Arc<Plan>,
    /// One per resource of the program's plan, in the plan's order.
    pub resources: Vec<Resolved>,
    /// The ranges (address, bytes) the descriptors and loads were read from.
    pub reads: Vec<(u64, u64)>,
}

/// A stage as the whole-game set's key sees it: the program and a translation (the key reads no descriptor and no data).
#[derive(Clone)]
pub(crate) struct KeyStage {
    code: Arc<Code>,
    tr: Arc<Translated>,
}

impl StageView for KeyStage {
    fn insts(&self) -> &[rdna::Inst] {
        &self.code.insts
    }
    fn code_words(&self) -> Option<&[u32]> {
        Some(&self.code.words)
    }
    fn code_hash(&self) -> u64 {
        self.code.hash
    }
    fn spec(&self) -> &Spec {
        &self.tr.spec
    }
    fn output(&self) -> &Output {
        &self.tr.out
    }
    fn plan(&self) -> &Plan {
        &self.tr.plan
    }
    fn translation_key(&self) -> u64 {
        self.tr.key
    }
}

impl NativeStage {
    /// Whether anything of the stage resolved on the CPU (descriptors, scalar loads and their pointers) depends on user-data word
    /// `slot`: then its value must be known when the draw is recorded. Read from the translation's plan (cached with the translation).
    pub fn uses_user_word(&self, slot: u16) -> bool {
        self.tr.derived().user_deps & (1u32 << slot.min(31)) != 0
    }

    pub fn io(&self) -> StageIo {
        let mut io = StageIo::build(&self.code.insts, &self.tr, self.code.hash, self.resources.clone(), self.reads.clone(), self.sgpr_data.clone(), self.code.writes_memory);
        io.gpu_loads.clone_from(&self.loads);
        io.gpu_res.clone_from(&self.gpu);
        io.table_layouts = self.table_layouts.clone();
        io.fetch = super::draw::FetchProof::of(Arc::clone(&self.code));
        io.mrtz_alpha = self.code.mrtz_alpha;
        io.export_no_write = self.code.export_no_write;
        // What a second form of the stage is made from (`forms`): the pixel stage's colour and interpolation forms, the vertex stage's rasterizer-state forms.
        if matches!(self.tr.spec.stage, StageKind::Fragment | StageKind::Vertex) {
            io.form = Some(super::forms::FormSource { code: Arc::clone(&self.code), tr: Arc::clone(&self.tr), stored: None });
        }
        io
    }
}

/// Whether the descriptors of these stages fit a push layout: the device's switch (`setpool::push_switch`: it offers push descriptors) and the one push rule
/// (`setpool::push_layout`: at most the 32 `maxPushDescriptors` that VK_KHR_push_descriptor guarantees, the same rule the
/// compute store applies; the device enters only as whether it offers push descriptors, a mode in the store's key).
pub fn push_fits(outs: &[&Output]) -> bool {
    push_fits_with(super::setpool::push_switch(), outs)
}

/// [`push_fits`] with the switch given: the one answer the draw and the store build (`wholeset::relayout`, which is handed `push_fits`) take.
pub(crate) fn push_fits_with(switch: bool, outs: &[&Output]) -> bool {
    super::setpool::push_choice(switch, outs.iter().map(|o| layout::descriptor_total(o, false)).sum::<u32>())
}

/// [`push_fits`] over the stages' descriptor total.
pub(crate) fn push_fits_total(total: u32) -> bool {
    super::setpool::push_choice(super::setpool::push_switch(), total)
}

/// The image resources (a bit each) that depth-comparison sampling instructions use: only for them does the
/// translation depend on whether the image is a depth view. (`image_sample_c*` and `image_gather4_c*`, not
/// `image_get_lod`.)
pub(crate) fn compared_images(insts: &[rdna::Inst], plan: &Plan) -> u64 {
    let mut mask = 0u64;
    for i in insts {
        let Some(name) = i.name() else { continue };
        if name == "image_get_lod" || !(name.starts_with("image_sample") || name.starts_with("image_gather4")) {
            continue;
        }
        let has_c = name.trim_start_matches("image_sample").trim_start_matches("image_gather4").split('_').any(|m| m == "c");
        if let (true, Some(&(ri, _))) = (has_c, plan.inst_res.get(&i.pc)) {
            if ri < 64 {
                mask |= 1 << ri;
            }
        }
    }
    mask
}

/// The translation's record (output, plan, key, the resources its atomics use, the spec it was made for).
pub(super) fn translated(insts: &[rdna::Inst], out: Output, plan: &Arc<Plan>, plan_key: u64, spec_hash: u64, spec: Spec) -> Translated {
    let atomic_res = atomic_resources(insts, plan, stage_atomic);
    Translated { out, plan: Arc::clone(plan), key: plan_key ^ spec_hash.rotate_left(1), atomic_res, spec, derived: std::sync::OnceLock::new(), lod_feed_at: std::sync::OnceLock::new(), agnostic: std::sync::OnceLock::new(), fmt: std::sync::OnceLock::new() }
}

#[inline]
fn atomic_resources(insts: &[rdna::Inst], plan: &Plan, mut select: impl FnMut(&rdna::Inst) -> bool) -> Vec<usize> {
    let mut resources: Vec<_> = insts
        .iter()
        .filter(|i| select(i))
        .filter_map(|i| plan.inst_res.get(&i.pc).map(|r| r.0))
        .collect();
    resources.sort_unstable();
    resources.dedup();
    resources
}

// ---------------------------------------------------------------------------------------------
// What the decode remembers of its reads
// ---------------------------------------------------------------------------------------------

/// The arena as one decode reads it: every range a read tried (the ones the arena refused too: a refusal is a result of
/// the read) is noted, merged where one follows the last. What the decode answers is a function of these ranges' bytes
/// and of the arena's holes, which are fixed for the frame.
struct Tried<'a> {
    inner: &'a dyn Arena,
    ranges: RefCell<Vec<(u64, u64)>>,
    /// Whether any read through it was answered (one flag write a read).
    read_any: std::cell::Cell<bool>,
}

impl<'a> Tried<'a> {
    fn new(inner: &'a dyn Arena) -> Tried<'a> {
        Tried { inner, ranges: RefCell::new(Vec::new()), read_any: std::cell::Cell::new(false) }
    }

    fn note(&self, r: GuestRange) {
        let mut v = self.ranges.borrow_mut();
        match v.last_mut() {
            Some(last) if last.0 + last.1 == r.base => last.1 += r.len,
            _ => v.push((r.base, r.len)),
        }
    }
}

impl Arena for Tried<'_> {
    fn locate(&self, r: GuestRange) -> Result<BufRef, &'static str> {
        self.note(r);
        self.inner.locate(r)
    }
    fn read(&self, r: GuestRange, out: &mut [u8]) -> Result<(), &'static str> {
        self.note(r);
        let read = self.inner.read(r, out);
        if read.is_ok() {
            self.read_any.set(true);
        }
        read
    }
    fn gpu_written(&self, r: GuestRange) -> bool {
        let written = self.inner.gpu_written(r);
        if written {
            self.note(r);
        }
        written
    }
    fn gpu_written_pieces(&self, r: GuestRange) -> Vec<(u64, u64)> {
        self.inner.gpu_written_pieces(r)
    }
    fn gpu_written_newer(&self, r: GuestRange, stamp: u64) -> bool {
        self.inner.gpu_written_newer(r, stamp)
    }
    fn stencil_copy_stamp(&self) -> u64 {
        self.inner.stencil_copy_stamp()
    }
    fn stencil_copy_current(&self, r: GuestRange, stamp: u64) -> bool {
        self.inner.stencil_copy_current(r, stamp)
    }
    fn gpu_written_newer_pieces(&self, r: GuestRange, stamp: u64) -> Option<Vec<(u64, u64)>> {
        self.inner.gpu_written_newer_pieces(r, stamp)
    }
    fn gpu_pending_write_pieces(&self, r: GuestRange) -> Option<Vec<(u64, u64)>> {
        self.inner.gpu_pending_write_pieces(r)
    }
    fn forward_source(&self, addr: u64) -> Option<u64> {
        self.note(GuestRange { base: addr, len: 4 });
        self.inner.forward_source(addr)
    }
    fn forwarded(&self, r: GuestRange) -> bool {
        self.note(r);
        self.inner.forwarded(r)
    }
    fn save_hole(&self, r: GuestRange) -> Option<&str> {
        self.inner.save_hole(r)
    }
    fn save_hole_at(&self, base: u64) -> Option<&str> {
        self.inner.save_hole_at(base)
    }
    fn save_hole_besides(&self, r: GuestRange, kind: &str) -> Option<&str> {
        self.inner.save_hole_besides(r, kind)
    }
    fn gpu_image_from(&self, base: u64) -> Option<u64> {
        self.inner.gpu_image_from(base)
    }
    fn submission(&self, queue: u32, submit: u64) -> Option<u32> {
        self.inner.submission(queue, submit)
    }
    fn cpu_word(&self, sub: u32, addr: u64) -> Option<u32> {
        self.inner.cpu_word(sub, addr)
    }
    fn content_stamp(&self) -> Option<u64> {
        self.inner.content_stamp()
    }
    fn unchanged_since(&self, ranges: &[(u64, u64)], stamp: u64) -> bool {
        self.inner.unchanged_since(ranges, stamp)
    }
}

/// A program read this frame: what the registry said of its address, and (when the arena keeps change stamps) the
/// stamp the read was made at and the ranges it tried. Held while the registry says the same and no page of those
/// ranges changed since; an arena with no stamps holds it for the frame, as before.
struct ProgramRead {
    result: Result<Arc<Code>, &'static str>,
    lookup: Lookup,
    seen: Option<(u64, Vec<(u64, u64)>)>,
    /// The length of the program's bytes the arena could not supply at all (`missing_program_len`).
    missing: Option<u64>,
}

enum ProgramSource<'a> {
    Cached(&'a ProgramRead),
    Read {
        lookup: Lookup,
        stamp: Option<u64>,
        tried: Vec<(u64, u64)>,
        words: Result<Vec<u32>, &'static str>,
        missing: Option<u64>,
    },
}

/// The length of a stage program's bytes the arena could not supply at all, from what `program_words` already tried
/// (no read of its own): a registered program whose one read of its registered size failed (`registered_words`; the
/// size is the game's `sceAgcCreateShader` size), or an unregistered address where no read answered, down to the
/// one-dword read `compute::read_prefix` ends with (`unregistered_words`): the program's first dword is absent. None:
/// bytes were read and refused for what they hold, or the registration itself refused (`Moving`, `Refused`, a
/// registered size under one dword).
fn missing_program_len(lookup: Lookup, read_any: bool) -> Option<u64> {
    if read_any {
        return None;
    }
    match lookup {
        Lookup::Registered { size, .. } if size >= 4 => Some(size as u64),
        Lookup::Absent => Some(4),
        _ => None,
    }
}

impl ProgramSource<'_> {
    fn ranges(&self) -> &[(u64, u64)] {
        match self {
            Self::Cached(read) => read.seen.as_ref().map_or(&[], |(_, ranges)| ranges),
            Self::Read { tried, .. } => tried,
        }
    }

    fn has_input(&self) -> bool {
        match self {
            Self::Cached(read) => read.result.is_ok(),
            Self::Read { words, .. } => words.is_ok(),
        }
    }
}

/// What a stage's decode takes from the arena and the registers, besides its program: the descriptors of the plan's
/// resources (and the translator's spec of each, before the depth views are decided: those come from the image
/// store), the scalar loads' data block (its refusal is kept: it is asked only once the translation is made, as before)
/// and the ranges read, in order.
struct Facts {
    spec_resources: Vec<ResSpec>,
    resources: Vec<Resolved>,
    /// The resources a shader of the frame wrote the descriptors of: their entries of `spec_resources` and `resources` are
    /// placeholders (a sampler's spec is known, an image's comes from the stored pair, `stages`).
    gpu: Vec<GpuRes>,
    sgpr: Result<SgprBlock, Refuse>,
    reads: Vec<(u64, u64)>,
    /// `--run-all`: the stand-ins the reads took (none otherwise).
    stood: Vec<StandIn>,
}

#[derive(Clone)]
pub(super) struct SgprBlock {
    words: Vec<u32>,
    loads: Vec<Job>,
}

/// Everything the arena-reading part of a stage's decode is a function of: the program (by content hash, with the plan's
/// user-register counts), its address (code-relative pointers and the code base word), all 32 user data words (the
/// descriptors' and loads' pointers, and the data block holds them), and the arena's bytes at `Memo::tried`.
#[derive(PartialEq, Eq, Hash)]
struct MemoKey {
    code: u64,
    user_sgprs: u16,
    user_base: u16,
    addr: u64,
    user: [u32; 32],
    /// The submission the draw is in: a page the CPU rewrote reads as that submission's version (a replay; None live).
    sub: Option<u32>,
    empty_image_tables: bool,
}

/// The answer for a key, with the arena stamp it was made at and every range it tried. It stands while no page of
/// those ranges changed after the stamp. A refusal is kept the same way: its inputs are the key and the ranges tried,
/// the refused read's included.
struct Memo<T> {
    stamp: u64,
    tried: Vec<(u64, u64)>,
    out: Result<Arc<Facts>, Refuse>,
    table_extents: T,
}

// ---------------------------------------------------------------------------------------------
// The book of what the lane learned across draws
// ---------------------------------------------------------------------------------------------

/// What a draw's shared key is made from besides the stages' code and headers: the translations, the shader objects,
/// the rect-list bit, the vertex form, and the registers `fromsave` reads for the pixel inputs (SPI_PS_IN_CONTROL and
/// the controls it counts).
#[derive(PartialEq, Eq, Hash)]
struct KeyInputs {
    rect_list: bool,
    instance_slot: Option<u8>,
    vertex: (u64, u64, Option<u64>),
    draw_vs_out: Option<u32>,
    /// The draw proves a headerless vertex stage exports no parameter (`exports_no_parameter` and the written registers).
    no_params: bool,
    pixel: Option<(u64, u64, Option<u64>)>,
    in_control: u32,
    controls: Vec<u32>,
    /// The key names the whole-game set's entry (`Origin::GameFile`), not a saved frame's.
    game_file: bool,
}

/// The shader object found beside a stage's code (as the game lays it out: a header after the code, 256-byte aligned).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StageObject {
    /// No header after the code (the eboot's own stages): the program is not registered.
    Absent,
    Found {
        /// The header's address and its stage kind (1 pixel, 2 vertex, ...).
        header: u64,
        kind: u8,
        /// The start-instance slot its specials name (`draw::instance_of_header`).
        instance: Instance,
        /// The same decode a second time (`census::instance_slot_with`), over the same memory.
        slot_check: Result<Option<u8>, &'static str>,
    },
    /// A header is there but something its registration is made of cannot be read, or it names another program: named, and the
    /// draw is refused by the name (`refusal::SHADER_HEADER_UNREAD`, `SHADER_HEADER_PROGRAM_DIFFERS`).
    Hole(&'static str),
}

/// Where the stage decode finds the shader objects of its stages and reads their header records. A replay's is the saved
/// memory through the host (`SavedRegistry`); the test tools' is the process's mapped frame (`MappedObjects`).
pub trait StageObjects: Send + Sync {
    /// The shader object beside the code at `addr`.
    fn object(&self, addr: u64) -> StageObject;
    fn inspect(&self, _addr: u64) -> Option<(StageObject, Lookup)> {
        None
    }
    /// Replay-only search and decode using the command's held bytes.
    fn inspect_held_header(&self, _addr: u64, _read: &dyn Fn(u64, &mut [u8]) -> Option<()>) -> Option<StageObject> {
        None
    }
    /// The header record (`capture::saved_header`) of the header at `header` for a stage whose program register is `program_lo`.
    /// Err names why there is none: `refusal::SHADER_HEADER_UNREAD` when a word the record is made of is not in the memory, `store_miss`
    /// when the words are there and do not lay out as a record.
    fn record(&self, header: u64, program_lo: u32) -> Result<Vec<u8>, &'static str>;
}

/// The executable and shader-object record from the registration reaching this command.
#[derive(Clone)]
pub(crate) struct GraphicsRegistration {
    pub program: u64,
    pub lookup: Lookup,
    pub code: Arc<Code>,
    pub object: StageObject,
    pub record: Option<Result<Arc<[u8]>, &'static str>>,
}

impl GraphicsRegistration {
    /// Read the executable once from the ordered view. Share the result with subsequent draws
    /// that reach this same executable version.
    pub(crate) fn read_code(arena: &dyn Arena, program: u64, lookup: Lookup) -> Result<Arc<Code>, &'static str> {
        let words = NativeStages::<super::images::NoDiag>::program_words(arena, program, lookup)?;
        let hash = content_hash(&words);
        NativeStages::<super::images::NoDiag>::decode_words(words, hash)
    }
}

/// The reader retains these with the original draw and its ordered memory view.
/// An unregistered program uses `Lookup::Absent` and `StageObject::Absent`.
#[derive(Clone)]
pub(crate) struct GraphicsRegistrations {
    pub vertex: GraphicsRegistration,
    pub pixel: Option<GraphicsRegistration>,
}

impl GraphicsRegistrations {
    fn validate(&self, regs: &Regs) -> Result<(), &'static str> {
        let (vs, ps) = stage_prepare::addresses(regs);
        let mismatch = refusal::SHADER_HEADER_PROGRAM_DIFFERS;
        if self.vertex.program != vs || self.pixel.as_ref().map(|p| p.program) != (ps != 0).then_some(ps) {
            return Err(mismatch);
        }
        if self.pixel.as_ref().is_some_and(|p| p.program == vs &&
            (p.lookup != self.vertex.lookup || (!Arc::ptr_eq(&p.code, &self.vertex.code) && p.code.words != self.vertex.code.words))) {
            return Err(mismatch);
        }
        for (stage, pixel) in std::iter::once((&self.vertex, false)).chain(self.pixel.iter().map(|p| (p, true))) {
            match stage.lookup {
                Lookup::Moving => return Err(cs_refusal::PGM_REGISTRATION_MOVED),
                Lookup::Refused(name) => return Err(name),
                _ => {}
            }
            match stage.object {
                StageObject::Found { kind, .. } => {
                    if !matches!(stage.lookup, Lookup::Registered { .. }) ||
                        !(if pixel { kind == 1 } else { matches!(kind, 2 | 6) })
                    {
                        return Err(mismatch);
                    }
                    let record = stage.record.as_ref().ok_or(refusal::SHADER_HEADER_UNREAD)?;
                    if let Ok(bytes) = record && bytes.get(0x1a) != Some(&kind) {
                        return Err(mismatch);
                    }
                }
                StageObject::Absent if stage.record.is_none() => {}
                StageObject::Absent => return Err(mismatch),
                StageObject::Hole(name) => return Err(name),
            }
        }
        Ok(())
    }

    fn program(&self, addr: u64) -> Option<&GraphicsRegistration> {
        if self.vertex.program == addr { Some(&self.vertex) } else { self.pixel.as_ref().filter(|p| p.program == addr) }
    }
}

/// The shader objects of the process's mapped frame (`census::map_frame`), as the test tools read them: registered with the
/// agc registry (`AgcRegistry` then gives the program sizes), found once per address. Never used by the replay.
#[derive(Default)]
pub struct MappedObjects {
    found: std::sync::Mutex<HashMap<u64, (Option<u64>, StageObject)>>,
}

impl StageObjects for MappedObjects {
    fn object(&self, addr: u64) -> StageObject {
        let registration = crate::hle::libs::agc::shader_registration(addr);
        let mut found = self.found.lock().unwrap();
        if let Some(&(_, object)) = found.get(&addr).filter(|(version, _)| *version == registration) {
            return object;
        }
        let located = super::census::locate_header(addr);
        // The mapped-frame locator can register the object it just found.
        let registration = crate::hle::libs::agc::shader_registration(addr);
        let object = match located {
            Some((h, kind, Ok(registered))) if registered == addr => {
                let rd = |a: u64| -> Option<u32> { crate::mem::readable(a, 4).then(|| unsafe { std::ptr::read_unaligned(a as *const u32) }) };
                let instance = instance_of_header(h, kind, &rd);
                let slot_check = super::census::header_instance_slot(h);
                StageObject::Found { header: h, kind, instance, slot_check }
            }
            Some((_, _, Ok(_))) => StageObject::Hole(refusal::SHADER_HEADER_PROGRAM_DIFFERS),
            Some((_, _, Err(name))) => StageObject::Hole(name),
            None => StageObject::Absent,
        };
        if crate::hle::libs::agc::shader_registration(addr) != registration {
            return StageObject::Hole(cs_refusal::PGM_REGISTRATION_MOVED);
        }
        found.insert(addr, (registration, object));
        object
    }

    fn record(&self, header: u64, program_lo: u32) -> Result<Vec<u8>, &'static str> {
        crate::gpu::native_pass::direct::capture::saved_header(header, program_lo).ok_or("store_miss")
    }
}

/// A stage's shader object as the draw uses it: the instance decision, the header's address and kind, and the second decode.
#[derive(Debug, PartialEq, Eq)]
struct Registered {
    instance: Instance,
    header: Option<(u64, u8)>,
    slot_check: Option<Result<Option<u8>, &'static str>>,
}

/// The shader object of the stage at `addr` (a stage address 0 has none): its header and the start-instance decisions. A header the
/// memory could not be read for is the named hole.
fn register(objects: &dyn StageObjects, addr: u64) -> Result<Registered, &'static str> {
    register_with(addr, |addr| outcome_seal::adopt_object(&mut rdna::seal::Evaluation::off(), objects.object(addr)))
}

#[inline]
fn register_with(addr: u64, inspect: impl FnOnce(u64) -> Result<Registered, &'static str>) -> Result<Registered, &'static str> {
    if addr == 0 {
        return Ok(Registered { instance: Instance::Unread, header: None, slot_check: None });
    }
    inspect(addr)
}

/// The program register a stage's header record is normalised for (the vertex stage is the NGG stage, the pixel stage the PS).
const NGG_PROGRAM_LO: u32 = 0xC8;
const PS_PROGRAM_LO: u32 = 0x8;

#[derive(Clone)]
struct HeaderVersion {
    serial: u64,
    record: Result<Arc<[u8]>, &'static str>,
}

struct GraphicsHeaders {
    vertex: Option<HeaderVersion>,
    pixel: Option<HeaderVersion>,
}

impl GraphicsHeaders {
    fn record(&self, program_lo: u32) -> Option<Vec<u8>> {
        let version = match program_lo {
            NGG_PROGRAM_LO => self.vertex.as_ref(),
            PS_PROGRAM_LO => self.pixel.as_ref(),
            _ => None,
        }?;
        version.record.as_deref().ok().map(<[u8]>::to_vec)
    }

    fn revisions(&self) -> (Option<u64>, Option<u64>) {
        (self.vertex.as_ref().map(|h| h.serial), self.pixel.as_ref().map(|h| h.serial))
    }
}

/// The keys made, and the code hashes seen (shared by the native stages and the test-only comparison's old preparation).
#[derive(Default)]
pub struct Book {
    /// The keys made so far, by everything the key is made from.
    keys: HashMap<KeyInputs, Result<u64, &'static str>>,
    /// Presence words and keys refer to the same immutable header revisions.
    presence: HashMap<(Option<u64>, Option<u64>), u32>,
    headers: HashMap<(u64, u32), HeaderVersion>,
    next_header: u64,
    /// The code hash each stage address had when first prepared, and the frame of the session it was.
    seen: HashMap<u64, (u64, u64)>,
    registrations: HashMap<u64, u64>,
    /// The frame of the session (0 for the first).
    pub frame: u64,
    /// Header records of the objects the game's executable places for a stage with no object beside its code
    /// (`fromsave::PlacedObjects`), by (object address, program register): what the key and the presence word read for them.
    placed: HashMap<(u64, u32), Vec<u8>>,
}

impl Book {
    /// The header record of the object at `at` for the stage of program register `program_lo` is `record` (read from the executable).
    pub fn place(&mut self, at: u64, program_lo: u32, record: Vec<u8>) {
        self.placed.insert((at, program_lo), record);
    }

    pub fn placed_record(&self, at: u64, program_lo: u32) -> Option<&[u8]> {
        self.placed.get(&(at, program_lo)).map(Vec::as_slice)
    }

    fn snapshot_header(&mut self, objects: &dyn StageObjects, at: u64, program_lo: u32, allow_placed: bool) -> HeaderVersion {
        let key = (at, program_lo);
        let read;
        let record = if let Some(placed) = self.placed.get(&key).filter(|_| allow_placed) {
            Ok(placed.as_slice())
        } else {
            read = objects.record(at, program_lo);
            read.as_deref().map_err(|&name| name)
        };
        Self::intern_header(&mut self.headers, &mut self.next_header, key, record, || record.map(Arc::from))
    }

    fn intern_header(headers: &mut HashMap<(u64, u32), HeaderVersion>, next: &mut u64, key: (u64, u32),
        record: Result<&[u8], &'static str>, retain: impl FnOnce() -> Result<Arc<[u8]>, &'static str>,
    ) -> HeaderVersion {
        if let Some(found) = headers.get(&key).filter(|old| old.record.as_deref().map_err(|&name| name) == record) {
            return found.clone();
        }
        *next = next.checked_add(1).expect("shader header revision exhausted");
        let version = HeaderVersion { serial: *next, record: retain() };
        headers.insert(key, version.clone());
        version
    }

    fn ordered_header(&mut self, registration: &GraphicsRegistration, lo: u32) -> Option<HeaderVersion> {
        let StageObject::Found { header, .. } = registration.object else { return None };
        let record = registration.record.as_ref()?;
        Some(Self::intern_header(&mut self.headers, &mut self.next_header, (header, lo),
            record.as_deref().map_err(|&name| name), || record.clone()))
    }

    #[cfg(test)]
    pub(crate) fn ordered_interface_fixture(&mut self, regs: &Regs, graphics: &GraphicsRegistrations)
        -> Result<(u64, Vec<PsInput>), String>
    {
        use crate::gpu::native_pass::direct::store::tool;
        graphics.validate(regs)?;
        let pixel = graphics.pixel.as_ref().expect("fixture includes a pixel stage");
        let vertex_record = self.ordered_header(&graphics.vertex, NGG_PROGRAM_LO).unwrap().record?;
        let pixel_record = self.ordered_header(pixel, PS_PROGRAM_LO).unwrap().record?;
        let read = pixel_attributes_read(&pixel.code.insts);
        tool::check_draw_interface(&vertex_record, &pixel_record, read.as_ref(), pixel_input_total(regs.ctx[0x1b6]),
            |i| regs.ctx[0x191 + i as usize])?;
        let (_, inputs) = tool::linked_pixel_controls(&vertex_record, &pixel_record,
            &graphics.vertex.code.insts, &pixel.code.insts, translate::semantic::SEMANTIC_LOCATIONS)?;
        Ok((graphics.vertex.code.hash, inputs))
    }

    fn snapshot(&mut self, objects: &dyn StageObjects, vs: Option<(u64, u8)>, ps: Option<(u64, u8)>) -> GraphicsHeaders {
        self.snapshot_from(objects, vs, ps, true, true)
    }

    fn snapshot_from(&mut self, objects: &dyn StageObjects, vs: Option<(u64, u8)>, ps: Option<(u64, u8)>, placed_vs: bool, placed_ps: bool) -> GraphicsHeaders {
        GraphicsHeaders {
            vertex: vs.map(|(at, _)| self.snapshot_header(objects, at, NGG_PROGRAM_LO, placed_vs)),
            pixel: ps.map(|(at, _)| self.snapshot_header(objects, at, PS_PROGRAM_LO, placed_ps)),
        }
    }

    pub fn note_code(&mut self, addr: u64, hash: u64) -> Result<(), &'static str> {
        self.note_code_with(addr, hash, &mut rdna::seal::Evaluation::off())
    }

    fn note_program(&mut self, addr: u64, hash: u64, source: Option<&ProgramRead>) -> Result<(), &'static str> {
        let lookup = source.filter(|read| read.result.as_ref().is_ok_and(|code| code.hash == hash)).map(|read| read.lookup);
        self.note_registered_code(addr, hash, lookup)
    }

    fn note_registered_code(&mut self, addr: u64, hash: u64, lookup: Option<Lookup>) -> Result<(), &'static str> {
        if let Some(Lookup::Registered { number, .. }) = lookup {
            let previous = self.registrations.get(&addr);
            if previous.is_some_and(|&old| old != number) {
                self.seen.remove(&addr);
            }
            let already_recorded = previous == Some(&number);
            self.note_code(addr, hash)?;
            if !already_recorded {
                self.registrations.insert(addr, number);
            }
            return Ok(());
        }
        self.note_code(addr, hash)
    }

    #[inline]
    fn note_code_with<P: rdna::seal::EvaluationPolicy>(
        &mut self, addr: u64, hash: u64, evaluation: &mut rdna::seal::Evaluation<'_, P>,
    ) -> Result<(), &'static str> {
        let seen = self.seen.get(&addr).copied();
        self.check_code(seen, hash, |field| field_seal::adopt_field(evaluation, field))?;
        self.seen.entry(addr).or_insert((hash, self.frame));
        Ok(())
    }

    #[inline]
    fn check_code(
        &self, seen: Option<(u64, u64)>, hash: u64, stable: impl FnOnce(field_seal::Field<'_>) -> bool,
    ) -> Result<(), &'static str> {
        if stable(field_seal::Field::ProgramStable { seen, hash, frame: self.frame }) {
            Ok(())
        } else {
            Err(refusal::STAGE_CODE_CHANGED)
        }
    }

    /// The draw's shared key, from the stages it prepared and the shader objects found beside their code.
    #[allow(clippy::too_many_arguments)]
    pub fn shared_key(
        &mut self, objects: &dyn StageObjects, push_fits: PushFits, regs: &Regs, vs: &dyn StageView, ps: Option<&dyn StageView>,
        vs_header: Option<(u64, u8)>, ps_header: Option<(u64, u8)>, instance_slot: Option<u8>, game_file: bool,
    ) -> Result<u64, &'static str> {
        let headers = self.snapshot(objects, vs_header, ps_header.filter(|_| ps.is_some()));
        self.shared_key_from(&headers, push_fits, regs, vs, ps, vs_header, ps_header, instance_slot, game_file)
    }

    #[allow(clippy::too_many_arguments)]
    fn shared_key_from(
        &mut self, headers: &GraphicsHeaders, push_fits: PushFits, regs: &Regs, vs: &dyn StageView, ps: Option<&dyn StageView>,
        vs_header: Option<(u64, u8)>, ps_header: Option<(u64, u8)>, instance_slot: Option<u8>, game_file: bool,
    ) -> Result<u64, &'static str> {
        // A shader object of another stage kind beside the code would be a different program: it has no record.
        let vertex_kind = if matches!(vs.spec().stage, StageKind::MeshGs(_)) { 6 } else { 2 };
        if vs_header.is_some_and(|(_, kind)| kind != vertex_kind) || ps_header.is_some_and(|(_, kind)| kind != 1) {
            return Err("store_miss");
        }
        let unset = |v: u32| if v == super::census::UNSET { 0 } else { v };
        let ctx = |index: u32| unset(regs.ctx.get(index as usize).copied().unwrap_or(0));
        let prim = regs.uc.get(VGT_PRIMITIVE_TYPE).copied().unwrap_or(0);
        let in_control = ps.map_or(0, |_| ctx(0x1b6));
        // Native stage preparation already validated this layout against the device.
        // The key may carry it only when the command proves the same register value.
        let draw_vs_out = if vs_header.is_none() {
            vs.spec().vs_out.filter(|&word| {
                let raw = targets::ctx(regs, PA_CL_VS_OUT_CNTL);
                regs.proven_addr(PA_CL_VS_OUT_CNTL) && raw != super::census::UNSET
                    && word == (raw & rdna::translate::posexport::MASK)
            })
        } else {
            None
        };
        // A stage with no shader object says nothing of its parameter exports. The draw proves it exports none when its SPI_VS_OUT_CONFIG is
        // written with NO_PC_EXPORT (bit 7), its code has no parameter export, and the pixel stage's SPI_PS_IN_CONTROL and input controls are
        // written too (`fromsave::pixel_inputs_unproduced_or_unread` reads them, with the attributes the pixel code reads).
        let no_params = vs_header.is_none() && ps.is_some() && {
            let raw = regs.by_addr(0x286c4); // SPI_VS_OUT_CONFIG
            regs.proven_addr(0x286c4) && raw != super::census::UNSET && raw & 0x80 != 0 && exports_no_parameter(vs.insts())
                && regs.proven_addr(0x286d8) && (0..pixel_input_total(in_control).min(32)).all(|i| regs.proven_addr(0x28644 + 4 * i))
        };
        let (vertex_revision, pixel_revision) = headers.revisions();
        let inputs = KeyInputs {
            rect_list: prim & 0x3F == 0x11,
            instance_slot,
            vertex: (vs.code_hash(), vs.translation_key(), vertex_revision),
            draw_vs_out,
            no_params,
            pixel: ps.map(|p| (p.code_hash(), p.translation_key(), pixel_revision)),
            in_control,
            controls: (0..pixel_input_total(in_control).min(32)).map(|i| ctx(0x191 + i)).collect(),
            game_file,
        };
        if let Some(found) = self.keys.get(&inputs) {
            return *found;
        }
        let records = |_: u64, program_lo| headers.record(program_lo);
        let mut made = fromsave::shared_key_origin_with(
            push_fits, prim, &Stage { prepared: vs, header: vs_header.map(|h| h.0) },
            ps.map(|prepared| Stage { prepared, header: ps_header.map(|h| h.0) }).as_ref(), &ctx, instance_slot, game_file, &records, draw_vs_out, no_params,
        );
        // A pair with no record because a header's words are not in the saved memory is named so (not a store miss).
        if made == Err("store_miss")
            && [&headers.vertex, &headers.pixel].into_iter().flatten().any(|h| h.record == Err(refusal::SHADER_HEADER_UNREAD))
        {
            made = Err(refusal::SHADER_HEADER_UNREAD);
        }
        self.keys.insert(inputs, made);
        made
    }

    /// The presence word for the exact revisions of the two shader objects.
    pub fn presence(&mut self, objects: &dyn StageObjects, vs_header: Option<(u64, u8)>, ps_header: Option<(u64, u8)>) -> u32 {
        let headers = self.snapshot(objects, vs_header, ps_header);
        self.presence_from(&headers)
    }

    fn presence_from(&mut self, headers: &GraphicsHeaders) -> u32 {
        let key = headers.revisions();
        if let Some(found) = self.presence.get(&key) {
            return *found;
        }
        let word = fromsave::semantic_presence_with(key.0, key.1, &|_, lo| headers.record(lo));
        self.presence.insert(key, word);
        word
    }

    pub fn begin_frame(&mut self) {
        self.frame += 1;
    }
}

// ---------------------------------------------------------------------------------------------
// The decode
// ---------------------------------------------------------------------------------------------

/// The native stage preparation over the walk's registers and the arena.
pub struct NativeStages<C: Census = super::images::NoDiag> {
    table_census: C::Tables,
    census: C::Rows,
    /// The replay uses the shared store: each draw gets its keys (`StagePair::key`, `StagePair::key_indirect`).
    pub shared_keys: bool,
    book: Book,
    device: DeviceFacts,
    /// The game's own shader-object registrations: a program's size is what its `sceAgcCreateShader` call gave.
    registry: Arc<dyn ProgramRegistry>,
    /// Where the shader object beside each stage's code is found and its header record read.
    objects: Arc<dyn StageObjects>,
    /// Programs by address, read this frame (the arena holds the frame's words; the next frame reads again).
    code: HashMap<u64, ProgramRead>,
    /// Programs by content hash (decoding is kept across frames: the hash proves the words).
    decoded: HashMap<u64, Arc<Code>>,
    plans: HashMap<(u64, u16, u16), Result<Arc<Planned>, &'static str>>,
    /// A tessellation draw's domain program is being prepared (`prepare_tess_stages`): its plan takes the tessellation evaluation stage's seeds and its translation
    /// is the stored tessellation evaluation form (`file_tess_eval_spec`). False for every other draw: the vertex path is byte for byte as it was.
    tess_domain: bool,
    /// The hull passes made so far, by everything they are a function of (`hull_stage`): a pass is translated once for its programs and registers.
    hull_passes: HashMap<u64, Arc<HullPass>>,
    translations: HashMap<(u64, u64), Vec<Arc<Translated>>>,
    /// A stage's whole-game form (`rt_form`) by its translation's key: a function of the stage's code and spec alone.
    rt_forms: HashMap<u64, Result<Option<Arc<Translated>>, &'static str>>,
    /// Lazily created by the first strict depth overwrite candidate and kept across frames.
    attachment_cover: Option<Box<AttachmentCover>>,
    /// The arena-reading part of the stage decodes of this frame, by everything it is a function of.
    memo: HashMap<MemoKey, Memo<C::Tables>>,
    /// Whether the code of a program (by its hash) is closed and stores nothing (`Stages::stores_nothing`).
    store_free: HashMap<u64, bool>,
    /// Words the decode reads, in order (address, bytes): one stage's.
    log: RefCell<Vec<(u64, u64)>>,
    /// The unrun book a draw's reads are not asked (`Guest::log`); the lane checks the logged ranges itself.
    none: Unrun,
    /// `--run-all`: a word the save does not prove is read as the arena holds it (the lane names the taint from the ranges
    /// `reads` lists, `Guest::lax`); the scratch is where the guest notes them.
    run_all: bool,
    /// A store input can lower an instruction's form before the frame proves its table's extent.
    capture_empty_image_tables: bool,
    lax_scratch: RefCell<Vec<(u64, &'static str)>>,
    /// The guest address of the word the last refusal is about, when it is a range device work wrote (`Refuse::addr`).
    last_addr: Option<u64>,
    /// The stand-ins the stages of the last `prepare` took (`--run-all`).
    stand_now: Vec<StandIn>,
    /// The detail of the last refusal.
    pub last_error: Option<&'static str>,
    /// The objects the game's executable places for code with no object beside it (`fromsave::PlacedObjects`): read on the first
    /// keyed draw of such a stage (`fromsave::live_placed_objects`), unless set (`set_placed_objects`).
    placed: std::sync::OnceLock<Arc<fromsave::PlacedObjects>>,
    /// The program a draw's prepare has just read through the arena and proved current (its change verdict, `program_source`), kept for
    /// the rest of that one prepare only (`prepare_stages_with`): the stage's own read of the same address is that read, not a second
    /// verdict. Empty outside a prepare, so the next draw (and every other entry point) asks the arena's stamps again.
    proven_now: Option<(u64, Arc<Code>)>,
    ordered_graphics: Option<GraphicsRegistrations>,
}

#[derive(Default)]
struct AttachmentCover {
    vertex: HashMap<(u64, u16, u16), Result<Arc<coverproof::VsPos>, &'static str>>,
    pixel: HashMap<u64, Result<coverproof::Pixel, &'static str>>,
}

impl AttachmentCover {
    fn vertex_cover(&mut self, code: &Code, spec: &Spec) -> StageCover {
        let key = (code.hash, spec.user_sgprs, spec.user_base);
        let vertex = self.vertex.entry(key).or_insert_with(|| coverproof::prove_vertex(&code.insts, key.1, key.2).map(Arc::new));
        StageCover::Vertex(vertex.clone())
    }

    fn pixel_cover(&mut self, code: &Code) -> StageCover {
        StageCover::Pixel(*self.pixel.entry(code.hash).or_insert_with(|| coverproof::prove_pixel(&code.insts)))
    }

    fn attach(&mut self, pair: &mut StagePair, vs: &NativeStage, ps: Option<&NativeStage>) {
        pair.vertex.cover = self.vertex_cover(&vs.code, &vs.tr.spec);
        if let (Some(io), Some(ps)) = (pair.pixel.as_mut(), ps) {
            io.cover = self.pixel_cover(&ps.code);
        }
    }
}

/// The fields every graphics stage's spec has from the engine's options and the device alone.
pub(crate) fn common_spec_of(device: &DeviceFacts, stage: StageKind) -> Spec {
    let o = &OPTIONS;
    Spec {
        stage,
        user_sgprs: 0,
        user_base: 0,
        code_base: 0,
        wave64: false,
        ps_input_addr: 0,
        ps_inputs: Vec::new(),
        sample_mode: Default::default(),
        barycentric: false,
        bary_gs: false,
        mrt: [MrtSpec::default(); 8],
        cs_local_size: [1, 1, 1],
        cs_rsrc2: 0,
        resources: Vec::new(),
        binding_base: 0,
        probe: None,
        dump: None,
        force_dispatcher: false,
        dispatcher_for_loops: false,
        dom_nest: o.dom_nest,
        reg_vars: o.reg_vars,
        lane_guards: o.lane_guards,
        mip_views: o.mip_views,
        lod_stats: false,
        lod_lean: false,
        early_tests: false,
        early_ok: false,
        per_lane: false,
        lane_votes: false,
        lockstep_off: false,
        sg_waves: false,
        sg_appends: false,
        known_active: o.known_active,
        hw_bounds: device.robust2_null,
        base_instance_sgpr: None,
        sgpr_pc: None,
        addresses: false,
        batched: false,
        // A native translation never writes the old front end's written-bit map (the emulator's way of writing GPU results
        // back to guest memory; the PS5 has none and a native engine needs none): no marks and none of their variants.
        write_marks: false,
        marks_untouched: false,
        touch_test: false,
        pkrtz_rtz: o.pkrtz_rtz,
        bindless: false,
        mark_twice: false,
        touch_twice: false,
        part_twice: false,
        dep_loads: false,
        marks_part: false,
        marks_held: false,
        sgpr_ubo: o.sgpr_ubo,
        gpu_loads: 0,
        gpu_res: 0,
        pt_linear: false,
        outlier: None,
        clip_planes: false,
        out_semantics: Vec::new(),
        lane_identity: false,
        lane_pad: false,
        partial_tail: false,
        stencil_dropped: false,
        vertex_input_limit: None,
        float_mode: None,
        vgprs: None,
        tests_declare: translate::TestsDeclare::Nothing,
        pops_interlock: false,
        smask_dropped: false,
        mrtz_alpha_color0: false,
        post_depth_coverage: false,
        ps_words: rdna::translate::PsWords::default(),
        vs_out: None,
        ps_out: rdna::translate::psout::PsOut::default(),
        pa_form: Default::default(),
        alpha_fold: None,
    }
}

/// The spec of a vertex stage of the game's own shader file (no draw): the engine's options and the device as a draw's
/// stage has them, the stage's own user data count and wave size, and its form (`instance_slot`: the plain form, or the
/// base-instance form of an indirect draw, which takes the start instance from user SGPR `NGG_USER_BASE + slot`).
pub(crate) fn file_vertex_spec(device: &DeviceFacts, user_sgprs: u16, trap_present: u32, wave64: bool, instance_slot: Option<u8>) -> Spec {
    let mut spec = common_spec_of(device, StageKind::Vertex);
    spec.user_sgprs = user_sgprs;
    spec.cs_rsrc2 = trap_present;
    spec.user_base = NGG_USER_BASE;
    spec.wave64 = wave64;
    spec.base_instance_sgpr = instance_slot.map(|k| NGG_USER_BASE + u16::from(k));
    spec
}

/// The spec of a geometry stage of the game's own shader file (the mesh form, `Stage::MeshGs`), as `mesh_spec` makes it from the registers: the engine's
/// options and the device as a draw's stage has them, the stage's own user data count, its RSRC2 bits (`translate::meshgs::cs_rsrc2_of`), wave size and output
/// class. The caller sets the float mode, the VGPR allocation and the resources, as for a vertex stage.
pub(crate) fn file_mesh_spec(device: &DeviceFacts, out: translate::MeshOut, user_sgprs: u16, cs_rsrc2: u32, wave64: bool, instance_slot: Option<u16>) -> Spec {
    let mut spec = common_spec_of(device, StageKind::MeshGs(out));
    spec.user_sgprs = user_sgprs;
    spec.cs_rsrc2 = cs_rsrc2;
    spec.user_base = NGG_USER_BASE;
    spec.wave64 = wave64;
    // The vertex stage's rule: the start instance goes to user SGPR `NGG_USER_BASE + slot` (the mesh stage writes the draw's first instance there).
    spec.base_instance_sgpr = instance_slot.map(|k| NGG_USER_BASE + k);
    spec
}

/// The spec of the game's domain program (the NGG passthrough form of a tessellation evaluation shader, `OC_LDS_EN` 1) as a Vulkan tessellation
/// evaluation stage: the vertex stage's one form with the stage changed (`rdna::translate::tess`): the same registers (the ES program, the GS resources
/// and user data), no start instance (a tessellation draw has no instance slot: the patches of every instance are drawn in one pass).
pub(crate) fn file_tess_eval_spec(device: &DeviceFacts, user_sgprs: u16, trap_present: u32, wave64: bool) -> Spec {
    let mut spec = file_vertex_spec(device, user_sgprs, trap_present, wave64, None);
    spec.stage = StageKind::TessEval;
    spec
}

/// The spec of a pixel stage of the game's own shader file, as `pixel_spec` makes it from the registers: SPI_SHADER_COL_FORMAT
/// (`export_formats`, four bits a slot) and the render target class of each slot (`classes`, the canonical form: a typed
/// export format names its own, the 32-bit ones the render target's), the interpolants, the early test bit.
#[allow(clippy::too_many_arguments)]
pub(crate) fn file_pixel_spec(
    device: &DeviceFacts, user_sgprs: u16, trap_present: u32, wave64: bool, input_addr: u32, early_tests: bool, export_formats: u32,
    classes: [u8; 8], ps_inputs: Vec<PsInput>,
) -> Spec {
    let mut spec = common_spec_of(device, StageKind::Fragment);
    spec.user_sgprs = user_sgprs;
    spec.cs_rsrc2 = trap_present;
    spec.user_base = 0;
    spec.wave64 = wave64;
    spec.ps_input_addr = input_addr;
    spec.barycentric = device.barycentric;
    spec.bary_gs = device.bary_gs;
    spec.binding_base = PS_BINDING_BASE;
    spec.ps_inputs = ps_inputs;
    for (m, slot) in spec.mrt.iter_mut().enumerate() {
        *slot = MrtSpec { export_format: ((export_formats >> (4 * m)) & 0xF) as u8, class: classes[m], swz: 0 };
    }
    spec.early_tests = early_tests;
    spec
}

/// The whole-game form of the replay's keys (the whole-game store's): a stage whose formatted buffers the draw's descriptors name by
/// format is also keyed with each of them converted by the card's own units (`FORMAT_NATIVE`), the form the whole set holds.
static WHOLE_RT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The one form of every program (shader store lane `nv`, no variants): a stage is translated in the form that does not
/// depend on what a draw binds, so one translation serves every draw of the program. There is no other form.
///
/// * a vertex stage takes its start instance from `gl_BaseInstance` whenever its object names a slot, and the draw passes it as
///   the first instance (`draw::first_instance_of`);
/// * a vertex stage writes the two Z clip planes as clip distances, the draw says which clip (`drawstate::clip_plane_bits`);
/// * a pixel stage writes an untyped colour slot (export format 1, 2, 3, 9) as the output types its own code gives it
///   (`rdna::translate::mrt_export_classes`: one Location for a float, signed or unsigned slot, two for a slot that is both
///   signed and unsigned, three for a slot whose code does not say) and the draw maps each attachment to the Location of its
///   target's class, or refuses it as `mrt_class_mismatch`; a typed slot has the class its export format names;
/// * a sampled image of cube dimension is a cube array (a single cube reads layer 0), a compared image is a depth-comparison
///   (Dref) sample and an unfiltered one has the class its T# names (`NumClass::Any`).
/// The render target class of a colour slot in the one form: an untyped export format (1, 2, 3, 9) names no type and takes the
/// class the program's own code gives its slot (`exported`, from `translate::mrt_export_classes`; 0 for a slot the code does not
/// export); a typed one has its own (`store_id::MrtClass::of_slot`: 7 uint, 8 sint, the others float).
pub(crate) fn one_form_mrt_class(export_format: u8, exported: Option<u8>) -> u8 {
    if translate::mrt_untyped(export_format) {
        exported.unwrap_or(0)
    } else {
        match export_format {
            7 => 2,
            8 => 1,
            _ => 0,
        }
    }
}

/// How many fragment output Locations the device has (`maxFragmentOutputAttachments`, the limit a pixel stage's one form is fitted
/// to: `rdna::translate::mrt_fit`); no limit where no device is up (a unit test, a tool that never opens one).
pub(crate) fn output_location_limit() -> u32 {
    crate::gpu::vk::try_ctx().map_or(u32::MAX, |c| c.limits.max_fragment_output_attachments)
}

/// How many vertex input Locations the device has (`maxVertexInputAttributes`, Vulkan, "Shader Input and Output Locations": "The number of
/// available vertex input Location slots is given by the maxVertexInputAttributes member of the VkPhysicalDeviceLimits structure"); no limit
/// where no device is up (a unit test, a tool that never opens one).
pub(crate) fn input_location_limit() -> u32 {
    crate::gpu::vk::try_ctx().map_or(u32::MAX, |c| c.limits.max_vertex_input_attributes)
}

/// A vertex stage with attributes past the device's vertex input Locations declares no input variable for them and reads them by device
/// address (`Spec::vertex_input_limit`): the spec carries the device's limit, one translation per device limit and only for such a stage. A
/// stage whose attributes all fit has none, so its spec, key and translation are as they were. Translation time only; nothing per draw.
pub(crate) fn limit_vertex_inputs(spec: &mut Spec, fmt: &translate::fmtplan::FormatPlan) {
    spec.vertex_input_limit = None;
    let limit = input_location_limit();
    if spec.stage == translate::Stage::Vertex && limit != u32::MAX && fmt.any_past(limit) {
        spec.vertex_input_limit = Some(limit);
    }
}

/// The one form's classes of every slot of a pixel stage's code, for the export formats the spec holds, fitted to the device's
/// fragment output Locations (`rdna::translate::mrt_fit`: a stage that already fits is unchanged).
pub(crate) fn one_form_mrt(mrt: &mut [MrtSpec; 8], code: &[rdna::Inst]) {
    one_form_mrt_unfit(mrt, code);
    translate::mrt_fit(mrt, translate::mrt_exports_written(code), output_location_limit());
}

/// The spec of a second form of a pixel stage (`forms`): the stored translation's spec with the colour slots the key names. Each
/// slot the key types (an untyped export format, exported, whose own code allows the class: `mrt_slot_classes` of the unfitted form)
/// is written as that one class and takes one Location, so a form never needs more Locations than the stored one; a class the code
/// rules out is `mrt_class_mismatch`, as it is for the stored form. The dual-source form (`key.dual`) writes slot 0 as the key's class and
/// slot 1 as the second blend source (`translate::MRT_SRC1`) and no other slot; it needs both slots exported and slot 1 able to be a
/// float (the second source of a blend is never an integer). Translation time only; nothing per draw.
pub(crate) fn second_form_spec(stored: &Spec, code: &[rdna::Inst], key: &super::forms::FormKey) -> Result<Spec, &'static str> {
    let exported = translate::mrt_exports_written(code);
    let mut unfit = stored.mrt;
    one_form_mrt_unfit(&mut unfit, code);
    let mut spec = stored.clone();
    // The linear interpolation of PERSP_CORR_DIS (`PaForm::persp_off`): the pixel stage's one rasterizer-state form.
    spec.pa_form = PaForm { persp_off: key.pa.persp_off, ..PaForm::default() };
    for n in 0..8 {
        let Some(class) = key.class_of(n) else { continue };
        if exported >> n & 1 == 0 || !translate::mrt_untyped(unfit[n].export_format) || !translate::mrt_slot_classes(&unfit[n]).contains(&class) {
            return Err(refusal::MRT_CLASS_MISMATCH);
        }
        spec.mrt[n].class = class;
    }
    // A slot whose target stores the components in another order than its format's (`FormKey::swaps`): the form permutes that slot's
    // output channels (`MrtSpec::swz`, translation time only). A slot the program does not export has nothing to permute.
    for n in 0..8 {
        if key.swz[n] == 0 {
            continue;
        }
        if exported >> n & 1 == 0 {
            return Err(refusal::MRT_CLASS_MISMATCH);
        }
        spec.mrt[n].swz = key.swz[n];
    }
    if key.dual {
        // The second source belongs to attachment 0's blend: it is stored in that target's order. A packed target (`cbpack`) is an unsigned
        // integer image no blend reads.
        if key.swz[0] >> translate::cbpack::CODE_SHIFT != 0 {
            return Err(super::drawstate::refusal::BLEND_FORMAT);
        }
        spec.mrt[1].swz = spec.mrt[0].swz;
        if exported & 3 != 3 || !translate::mrt_slot_classes(&unfit[1]).contains(&0) {
            return Err(super::drawstate::refusal::BLEND_DUAL_NO_SECOND_EXPORT);
        }
        if translate::mrt_untyped(unfit[0].export_format) && key.class_of(0).is_none() {
            return Err(refusal::MRT_CLASS_MISMATCH);
        }
        spec.mrt[1].class = translate::MRT_SRC1;
    }
    if let Some(set) = key.fold {
        // The fold form (covcb2b2, covcb2b3): every slot it changes is exported and a float output (a typed untyped export, or a typed float export format).
        let slots = set.slots();
        let layout = key.dual || set.carry() || set.second_used();
        if slots == 0 || u32::from(slots) & !exported != 0 || (layout && slots & !1 != 0) || (key.dual && set.carry())
            || set.iter().any(|f| (f.carry || f.second_used()) && f.slot != 0)
            || (0..8usize).any(|n| slots >> n & 1 != 0 && (!translate::mrt_slot_classes(&spec.mrt[n]).contains(&0) || translate::mrt_multi(&spec.mrt[n])))
        {
            return Err(super::drawstate::refusal::FORCE_DST_ALPHA_UNEXPRESSIBLE);
        }
        // A fold that reads the program's second export in the pixel stage (`AlphaFold::second_used`) needs it exported, as a float.
        if set.second_used() && (exported & 2 == 0 || !translate::mrt_slot_classes(&unfit[1]).contains(&0)) {
            return Err(super::drawstate::refusal::BLEND_DUAL_NO_SECOND_EXPORT);
        }
        // A fold that consumes export 1 itself or makes the second source (`AlphaFold::carry`), where the draw's own equation does not read the
        // program's second source (`key.dual`), is the dual-source layout of slot 0 with no output for slot 1 (`MRT_SRC1_FOLDED`): the carry is the
        // second source of slot 0, else there is none, and no other colour output.
        if !key.dual && (set.carry() || set.second_used()) {
            spec.mrt[1] = translate::MrtSpec { export_format: spec.mrt[1].export_format, class: translate::MRT_SRC1_FOLDED, swz: spec.mrt[1].swz };
        }
        spec.alpha_fold = Some(set);
    }
    if translate::mrt_location_count(&spec.mrt, exported) > output_location_limit() {
        return Err(refusal::MRT_UNTYPED_OVER_LOCATIONS);
    }
    // The output forms of the key (`rdna::translate::psout`). A depth offset writes `FragDepth`, which Vulkan applies after the early tests: the form
    // declares none (`draw::second_form` refuses a program the game orders early).
    spec.ps_out = key.out;
    if key.out.bias.is_some() {
        spec.tests_declare = translate::TestsDeclare::Nothing;
        spec.early_tests = false;
        spec.early_ok = false;
    }
    // The depth-block kinds of the key (`covdbs2`): the Z export's mask or stencil channel left out, the alpha to Location 0, the post-depth coverage input.
    super::forms::db_kinds(&mut spec, key);
    Ok(spec)
}

/// The spec of a second form of a vertex stage (`forms`): the stage's stored spec with the key's rasterizer-state form (`PaForm`, the vertex fields): the user clip planes,
/// the programmable near plane, the position transform and the x and y planes. The stage must be the one form of the draw's program (`Spec::clip_planes`: the control
/// dword and the vertex form block follow it); the clip and cull distances the form adds must be what the device offers over the stage's own, else the first thing it lacks by
/// name (`pastate::offered`). Translation time only; nothing per draw.
pub(crate) fn second_vertex_spec(stored: &Spec, key: &super::forms::FormKey, offer: &rdna::translate::posexport::Offer) -> Result<Spec, &'static str> {
    second_vertex_spec_pa(stored, key.pa, offer)
}

/// `second_vertex_spec` for the rasterizer forms alone (`pa`), as the copy form of a depth or stencil copy draw asks it (`forms_copy`, covdbs4c): a copy form has no
/// `FormKey`.
pub(crate) fn second_vertex_spec_pa(stored: &Spec, pa: PaForm, offer: &rdna::translate::posexport::Offer) -> Result<Spec, &'static str> {
    if stored.stage != StageKind::Vertex || !stored.clip_planes {
        return Err(super::forms::refusal::NO_SOURCE);
    }
    let mut spec = stored.clone();
    // The pixel stage's own fields (the rasterizer decoration and the stencil export pass) are not the vertex stage's: a pass form must not fork the vertex form key.
    spec.pa_form = PaForm { persp_off: false, stencil_bit: None, stencil_class: None, ..pa };
    let own = rdna::translate::posexport::Layout::of(stored.vs_out.unwrap_or(0));
    super::pastate::offered(offer, own, spec.pa_form)?;
    Ok(spec)
}

/// `one_form_mrt` before the fit to the device's Locations: the classes the program's code gives (the dry run's "after typing").
pub(crate) fn one_form_mrt_unfit(mrt: &mut [MrtSpec; 8], code: &[rdna::Inst]) {
    let classes = translate::mrt_export_classes(code);
    for (m, c) in mrt.iter_mut().zip(classes) {
        m.class = one_form_mrt_class(m.export_format, c);
    }
}

/// The (T# TYPE, MIMG DIM) pairs `image_type_not_dim` refused, counted per run, so a refused pair is a game-code fact the replay
/// report prints. What the sources say of the pair: RDNA 2 ISA, MIMG fields: DIM is the "Dimensionality of the resource constant.
/// Set to bits [3:1] of the resource type field"; Table 45 (Image Resource Definition): `depth` is the "last array slice for a
/// 2D-array or 1D-array or cube-map" and `base array` the "First slice in array of the resource view", both only in the 256-bit
/// resource, and `type` 9 (2d) is among the 128-bit resources ("1D-tex, 2d-tex, 2d-msaa"). No text of the ISA says what an image
/// instruction of DIM 2D-array does with a T# of type 2D (whether the slice is clamped to the view's layers, or what a 128-bit
/// resource holds as its layers); Mesa's resource builder (`si_state.c`, `si_make_texture_descriptor`) fills `depth` with the last
/// layer for 2D types too but says nothing of the instruction side. A 2D T# read only with DIM 2D-array is the one-layer 2D-array
/// view of its layer (`translate::array_view_of_2d`, `dim_agrees`), whose every slice takes Vulkan's layer clamp (textures.adoc, layer
/// selection: "layer = clamp(RNE(coord), 0, layerCount - 1)"), which for layerCount 1 is the layer it is: a sample's by the sampler, an
/// integer slice by the translation (`translate::mem::slice_clamp`); the census counts the instructions that clamp (`slice_clamped`).
/// Every other pair stays the named refusal, counted here.
static TYPE_DIM: std::sync::Mutex<Vec<(String, u32)>> = std::sync::Mutex::new(Vec::new());

fn note_type_dim(dim: ImageDim, mimg: &std::collections::BTreeSet<u8>, why: &str) {
    let key = format!("type={dim:?} dim={mimg:?} why={why}");
    let mut t = TYPE_DIM.lock().unwrap_or_else(|e| e.into_inner());
    match t.iter_mut().find(|(k, _)| *k == key) {
        Some((_, n)) => *n += 1,
        None => t.push((key, 1)),
    }
}

/// Takes the `image_type_not_dim` pair counts, as `type=<T# TYPE> dim=<MIMG DIM values> why=<case> n=<count>` lines (`type_dim_case`: the
/// view the pair would need, or `view_not_built`, or the device feature it lacks).
pub fn take_type_dim() -> Vec<String> {
    let mut t = TYPE_DIM.lock().unwrap_or_else(|e| e.into_inner());
    let mut v: Vec<_> = std::mem::take(&mut *t);
    v.sort();
    v.into_iter().map(|(k, n)| format!("{k} n={n}")).collect()
}

/// The spec the plain decode translates under: the plain form has the old core's LOD binding where `lod_stats` is set, and the feedback of the
/// fixed layout is the stored translation's (`lodfeed`), so the plain translation here is made without it. The spec as given is kept for the key.
pub(super) fn plain_spec(spec: &Spec) -> Spec {
    if spec.lod_stats { Spec { lod_stats: false, lod_lean: false, ..spec.clone() } } else { spec.clone() }
}

/// Whether the stage's translation in the store has the refusal ring (`translate::ring::PUSH_ADDR`): the stage
/// is of the fixed layout (the spec says so, or this process reads and builds a store of bindless programs, whose records are all of
/// it: `tool::set_bindless_records`, decided by the store's folder name) and is not batched. One relaxed atomic load.
fn store_ring(spec: &Spec) -> bool {
    store_form_bindless(spec)
}

/// Whether the translation the store keeps for this stage is of the fixed (bindless) layout (`translate::store_form_bindless`; the
/// records flag is one relaxed atomic load). The rings a draw binds the run for (`StageIo::ring_global`, `ring_buffer`) are the stored
/// form's, not the decode's `Spec::bindless`, which the decode never sets.
pub(super) fn store_form_bindless(spec: &Spec) -> bool {
    translate::store_form_bindless(spec, crate::gpu::native_pass::direct::store::tool::bindless_records())
}

/// Whether the instructions' DIM and the T#'s dimension `dim` agree, making the image's dimension the code's where the code names a
/// dimension Vulkan can view the T#'s image as (`translate::declared_view`: a 2D T# read as the one-layer 2D array of its layer, whose every
/// slice the code cannot prove is 0 takes Vulkan's layer clamp, `translate::mem::slice_clamp`; and the views of `translate::view_need`): the
/// shader then declares that dimension and the draw views the T# so (`ImageUses::form`). A view the engine does not make yet
/// (`images::view_form_built`) or the device does not offer (`images::view_offer`) is `image_type_not_dim`, as is any other pair.
fn dim_agrees(dim: &mut ImageDim, f: &translate::MimgFacts) -> bool {
    decide_live_dimension(dim, f, &mut rdna::seal::Evaluation::off())
}

/// `decide_stage_dimension` under the device's offer and the views the engine builds (`images::view_offer`, `images::view_form_built`).
#[inline(always)]
fn decide_live_dimension<P: rdna::seal::EvaluationPolicy>(
    dim: &mut ImageDim, f: &translate::MimgFacts, evaluation: &mut rdna::seal::Evaluation<'_, P>,
) -> bool {
    decide_stage_dimension(dim, f, evaluation, &super::images::view_offer(), super::images::view_form_built)
}

/// The stage's dimension under a device's `ViewOffer` and a view maker's list of the views it makes (`built`): the dimension the code
/// declares where it is not the T#'s own and the view is offered and built. Per stage decode, not per draw.
#[inline(always)]
fn decide_stage_dimension<P: rdna::seal::EvaluationPolicy>(
    dim: &mut ImageDim, f: &translate::MimgFacts, evaluation: &mut rdna::seal::Evaluation<'_, P>,
    offer: &translate::ViewOffer, built: fn(ImageDim, ImageDim) -> bool,
) -> bool {
    let exact = f.dims.iter().any(|&d| translate::dims_of_mimg(d).contains(dim));
    let declared = if exact { None } else { translate::declared_view_offered(*dim, f, offer).ok().filter(|&to| built(*dim, to)) };
    let promoted = declared.is_some();
    if !descriptor_branch!(ResourceSpec, exact || promoted) {
        return rdna::decide!(P, evaluation, "range.stage_dimension.refuse", false);
    }
    if exact {
        // A 2D T# the code also reads with the 2D-array DIM: its
        // one-layer view clamps the extra array coordinate.
        return rdna::decide!(P, evaluation, "range.stage_dimension.exact", true);
    }
    *dim = declared.unwrap_or(*dim);
    rdna::decide!(P, evaluation, "range.stage_dimension.promoted", true)
}

/// Why `decide_stage_dimension` refuses the pair: the case the census counts it under (`take_type_dim`).
fn type_dim_case(dim: ImageDim, f: &translate::MimgFacts, offer: &translate::ViewOffer, built: fn(ImageDim, ImageDim) -> bool) -> &'static str {
    match translate::declared_view_offered(dim, f, offer) {
        Ok(to) if !built(dim, to) => "view_not_built",
        Ok(_) => "agrees",
        Err(why) => why.name(),
    }
}

/// Sample an existing run-all word through the same lax reader. A zero
/// synthesized for an arena gap is outside the sample. Device-written words
/// that the reader leaves to the GPU use their typed encoded domains.
fn stage_word_sample<'a, const OBSERVE: bool, W: Watch>(
    guest: &super::guest::GuestReader<'a, OBSERVE, W>,
    why: &Why,
    read: impl FnOnce(&super::guest::GuestReader<'_, OBSERVE>) -> Result<u32, Why>,
) -> Option<(u32, &'static str)> {
    if !W::ENABLED || !guest.unrun.is_some_and(|book| book.run_all())
        || !matches!(why.verdict, cs_refusal::DESC_NOT_PROVEN | cs_refusal::UNRUN_WRITER_READ)
    {
        return None;
    }
    let lax = RefCell::default();
    let shadow = super::guest::GuestReader {
        arena: guest.arena, stale: guest.stale, unrun: guest.unrun, blanket: guest.blanket,
        log: None, sub: guest.sub, lax: Some(&lax), watch: (),
    };
    let value = read(&shadow).ok()?;
    let reads = lax.into_inner();
    if reads.iter().any(|&(_, reason)| reason == super::issue::seam::hole::ARENA_GAP) {
        return None;
    }
    reads.first().map(|&(_, reason)| (value, reason))
}

/// The stage translator distinguishes only six-or-fewer and more-than-six
/// faces, and only for TYPE=11 (RDNA2 ISA Table 45; ImageDim::from_type).
fn observe_resource_dim(w3: Option<u32>, w4: Option<u32>, facts: &translate::MimgFacts, watch: impl Watch) {
    let watch = watch.predicate("stagedecode::dim_agrees");
    let ty = w3.map(|w| w >> 28);
    let depth = w4.map(|w| (w & 0x1fff) + 1);
    let accepts = |ty, depth| ImageDim::from_type(ty, depth).is_some_and(|mut dim| dim_agrees(&mut dim, facts));
    match (ty, depth) {
        (Some(ty), depth) if ty != 11 || depth.is_some() => {
            watch.exact(R::ResourceSpec, accepts(ty, depth.unwrap_or(1)), Some(ty.into()));
        }
        (Some(11), None) => {
            let pass_bits = u64::from(accepts(11, 6)) | (u64::from(accepts(11, 7)) << 1);
            watch.record(R::ResourceSpec, 0, RangeOutcome::Finite { encodings: 2, pass_bits }, None,
                Some("cube_depth_1_to_6_bit0_7_to_8192_bit1"));
        }
        (None, depth) => {
            let depths = depth.map_or([6, 7], |depth| [depth, depth]);
            for (part, layers) in depths.into_iter().enumerate().take(if depth.is_some() { 1 } else { 2 }) {
                let pass_bits = (0..16).filter(|&ty| accepts(ty, layers))
                    .fold(0, |bits, ty| bits | (1 << ty));
                watch.record(R::ResourceSpec, part as u8, RangeOutcome::Finite { encodings: 16, pass_bits },
                    Some(u64::from(layers)), Some(if depth.is_some() { "descriptor_exact_depth" }
                        else { ["depth_1_to_6", "depth_7_to_8192"][part] }));
            }
        }
        _ => unreachable!("four-bit TYPE is partitioned by cube and all other encodings"),
    }
}

/// `dim_agrees` and the named refusal of a pair it does not agree: `image_type_not_dim` (the pair is counted).
fn form_agrees(dim: &mut ImageDim, f: &translate::MimgFacts) -> Result<(), &'static str> {
    form_agrees_evaluated(dim, f, &mut rdna::seal::Evaluation::off())
}

pub(super) fn form_agrees_evaluated<P: rdna::seal::EvaluationPolicy>(
    dim: &mut ImageDim, f: &translate::MimgFacts, evaluation: &mut rdna::seal::Evaluation<'_, P>,
) -> Result<(), &'static str> {
    let result = if decide_live_dimension(dim, f, evaluation) {
        Ok(())
    } else {
        note_type_dim(*dim, &f.dims, type_dim_case(*dim, f, &super::images::view_offer(), super::images::view_form_built));
        Err("image_type_not_dim")
    };
    rdna::consume_decision!(P, evaluation, "range.stage_dimension.use", result)
}

/// RDNA2 ISA, MIMG DIM names the resource type. Use the whole-game table form (`wholeset::image_choices`): cube array,
/// float for a filtered or comparing use, and the entry's own numeric class for an unfiltered use. Storage tables retain
/// their earlier refusal in `compute::read_table`.
pub(crate) fn table_form(f: &translate::MimgFacts) -> Result<ResSpec, &'static str> {
    let mut dims = f.dims.iter().copied();
    let dim = dims.next().ok_or("image_dim_unknown")?;
    if dims.next().is_some() {
        return Err("image_dim_not_single");
    }
    let dim = if dim == 3 { ImageDim::CubeArray } else { translate::dims_of_mimg(dim)[0] };
    let class = if f.class_agnostic() { NumClass::Any } else { f.atomic.unwrap_or(NumClass::Float) };
    Ok(ResSpec::Image { dim, class, depth: false })
}

/// A stage's image resources in the one form (the one form): an unfiltered image the class its T# names, a cube a cube array, a
/// compared image a depth-comparison one, and the other images as they are. An image whose T# TYPE is not the dimension the code
/// names is `image_type_not_dim` (the MIMG DIM, `translate::dims_of_mimg`). `compared`: the images comparisons sample (a bit each).
pub(crate) fn one_form_images(resources: &mut [ResSpec], facts: &[(usize, translate::MimgFacts)], compared: u64) -> Result<(), &'static str> {
    one_form_images_watched(resources, facts, compared, ())
}

fn one_form_images_watched(resources: &mut [ResSpec], facts: &[(usize, translate::MimgFacts)], compared: u64, watch: impl Watch) -> Result<(), &'static str> {
    for (i, f) in facts {
        let Some(ResSpec::Image { dim, class, .. }) = resources.get_mut(*i) else { continue };
        if f.dims.is_empty() {
            continue;
        }
        watch.resource(*i);
        super::issue::allwhy::what_if::wifrange::evaluate_range!(watch,
            "stagedecode.rs::NativeStages::resolve", "binding.resource.spec",
            "the selected image's T# dimension and the graphics shader's MIMG dimensions",
            form_agrees_evaluated, dim, f)?;
        if f.class_agnostic() {
            *class = NumClass::Any;
        }
    }
    for (i, r) in resources.iter_mut().enumerate() {
        if let ResSpec::Image { dim, depth, .. } = r {
            if *dim == ImageDim::Cube {
                *dim = ImageDim::CubeArray;
            }
            *depth = i < 64 && compared & (1 << i) != 0;
        }
    }
    Ok(())
}

/// Whether a stage is translated with the LOD feedback (`Spec::lod_stats`) under these modes: the stored form is the fixed layout, the code
/// has a sampling form the feedback counts, and the modes' offer (`Modes::lod_offer`, from the device's report and in the store key) offers
/// the stage kind. The one decision of the draw stages' decode (`stage_pre`, with the modes of the device) and of the store tool
/// (`one_form_recorded_spec`, with the modes it is given), so a program's key and its live module agree on every device. Never asks the
/// process's Vulkan context. A few bool tests and a scan of the stage's instructions, once per stage decode.
pub(crate) fn lod_stats_under(modes: &crate::gpu::offer_modes::Modes, fixed_form: bool, code: &[rdna::Inst], stage: translate::Stage) -> bool {
    super::lodfeed::stage_wants(&modes.lod_offer(), fixed_form, code, stage)
}

/// The one form of a recorded stage's spec (the store tool's canonical program, `store::tool::canonical_program`): what `stage` gives a
/// bound stage under the one form, made from the stage's code alone (the plan and the sampling instructions give the image facts,
/// as `NativeStages::plan` does). The vertex stage writes its clip distances; the images are as `one_form_images` has them.
///
/// `vs_out`: the vertex stage's recorded PA_CL_VS_OUT_CNTL (None: the record has none). A vertex stage that exports after POS0 has the
/// layout in its spec (`vs_out_spec`, from the same device offer as a draw's); one without such an export needs no layout.
pub(crate) fn one_form_recorded_spec(code: &[u32], spec: &mut Spec, vertex: bool, modes: &crate::gpu::offer_modes::Modes, vs_out: Option<u32>) -> Result<(), String> {
    let insts = rdna::decode_native_program(code).map_err(|e| format!("decode stored code: {}", e.0))?;
    one_form_recorded_insts(&insts, spec, vertex, modes, vs_out)
}

pub(crate) fn one_form_recorded_insts(insts: &[rdna::Inst], spec: &mut Spec, vertex: bool, modes: &crate::gpu::offer_modes::Modes, vs_out: Option<u32>) -> Result<(), String> {
    let plan = rdna::analysis::analyze_native(insts, spec.user_sgprs, spec.user_base, &Default::default());
    if !plan.errors.is_empty() {
        return Err("plan_errors".into());
    }
    let compared = compared_images(insts, &plan);
    let images: Vec<(usize, translate::MimgFacts)> = if plan.resources.iter().any(|r| r.kind == ResKind::Image) {
        translate::mimg_facts(insts, &plan).into_iter().filter(|(i, _)| plan.resources[*i].kind == ResKind::Image).collect()
    } else {
        Vec::new()
    };
    // No write-back marks, by construction: a record made by any capture (the old core's stage preparation among them) is of the
    // one native form, so the store's translations never refuse a written buffer as `layout_fixed_unsupported:marks`.
    spec.clear_marks();
    if vertex {
        spec.clip_planes = true;
        if rdna::translate::posexport::exports_pos1(insts) && vs_out.is_none() {
            return Err("vs_out_layout_unrecorded".into());
        }
        spec.vs_out = vs_out_spec(insts, vs_out.unwrap_or(0), &DeviceFacts::of_device()).map_err(|r| r.detail.to_string())?;
    }
    // The rules `native_specs` gives a draw's stage: a formatted buffer is converted by the card's own units, buffers are read by address.
    let formats = crate::gpu::desc::format_resources(insts, &plan);
    spec.vertex_input_limit = None;
    if formats != 0 {
        let fmt = translate::fmtplan::format_plan(insts, &plan, vertex).map_err(str::to_string)?;
        limit_vertex_inputs(spec, &fmt);
    }
    for (i, r) in spec.resources.iter_mut().enumerate() {
        if let ResSpec::Buffer { format, dst_sel } = r {
            if formats & (1 << i.min(63)) != 0 {
                (*format, *dst_sel) = (translate::FORMAT_NATIVE, 0);
            }
        }
    }
    spec.addresses = addressable(&plan);
    let ring = store_ring(spec);
    // The LOD feedback: as the decode of a draw's stage gives it (`stage_pre`), from the offer of the same modes (`lod_stats_under`).
    (spec.lod_stats, spec.lod_lean) = (lod_stats_under(modes, ring, insts, spec.stage), false);
    one_form_images(&mut spec.resources, &images, compared).map_err(str::to_string)
}

pub fn set_whole_rt(on: bool) {
    WHOLE_RT.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Whether the replay's keys are of the whole-game form (`set_whole_rt`).
pub fn whole_rt() -> bool {
    WHOLE_RT.load(std::sync::atomic::Ordering::Relaxed)
}

impl Default for NativeStages {
    fn default() -> Self {
        NativeStages::new(false)
    }
}

impl NativeStages {
    pub fn new(shared_keys: bool) -> NativeStages {
        NativeStages::with_device(shared_keys, DeviceFacts::of_device())
    }

    pub fn with_device(shared_keys: bool, device: DeviceFacts) -> NativeStages {
        NativeStages::with_registry(shared_keys, device, Arc::new(AgcRegistry))
    }

    pub fn with_registry(shared_keys: bool, device: DeviceFacts, registry: Arc<dyn ProgramRegistry>) -> NativeStages {
        NativeStages::with_objects(shared_keys, device, registry, Arc::new(MappedObjects::default()))
    }

}

impl<C: Census> NativeStages<C> {
    /// The replay's stage decode: shader objects, program sizes and header records all from the saved memory through the host
    /// (`SavedRegistry`), never from a mapped copy of it.
    ///
    /// The executable's placed objects (`SavedRegistry::with_placed_objects`) are passed to `set_placed_objects` when the registry
    /// carries them (the replay builds them when the store is the whole-game set, `replay_cli`); a registry with none leaves the decode
    /// as it was (it reads the live process's own, and a replay has none). Per-save stores never carry them.
    pub fn on_saved(shared_keys: bool, device: DeviceFacts, registry: Arc<super::issue::sched::SavedRegistry>) -> Self {
        let placed = registry.placed_objects();
        let mut stages = Self::with_objects(shared_keys, device, Arc::new(super::issue::sched::DrawPrograms(registry.clone())), registry);
        if let Some(placed) = placed {
            stages.set_placed_objects(placed);
        }
        stages
    }

    pub fn with_objects(shared_keys: bool, device: DeviceFacts, registry: Arc<dyn ProgramRegistry>, objects: Arc<dyn StageObjects>) -> Self {
        Self {
            table_census: Default::default(),
            census: Default::default(),
            shared_keys,
            book: Book::default(),
            device,
            registry,
            objects,
            code: HashMap::new(),
            decoded: HashMap::new(),
            plans: HashMap::new(),
            tess_domain: false,
            hull_passes: HashMap::new(),
            translations: HashMap::new(),
            rt_forms: HashMap::new(),
            attachment_cover: None,
            memo: HashMap::new(),
            store_free: HashMap::new(),
            log: RefCell::new(Vec::new()),
            none: Unrun::default(),
            run_all: false,
            capture_empty_image_tables: false,
            lax_scratch: RefCell::new(Vec::new()),
            last_addr: None,
            stand_now: Vec::new(),
            last_error: None,
            placed: std::sync::OnceLock::new(),
            proven_now: None,
            ordered_graphics: None,
        }
    }

    /// The executable's placed objects this decode keys headerless stages by (instead of the live process's own).
    pub fn set_placed_objects(&mut self, placed: Arc<fromsave::PlacedObjects>) {
        self.placed = std::sync::OnceLock::from(placed);
    }

    /// The header a keyed draw's stage at `addr` (code hash `hash`, no object beside its code) takes from the object the game's executable
    /// places for that code: None when none is placed, the object's address and stage byte with its record put in the book (`Book::place`)
    /// when it is this program in the plain form. A placement that names other code, another start-instance form, or does not resolve is
    /// the key's refusal by name: never the headerless key, never an entry of another program.
    fn placed_header(&mut self, addr: u64, hash: u64, program_lo: u32, kind: u8) -> Result<Option<(u64, u8)>, &'static str> {
        let placed = Arc::clone(self.placed.get_or_init(fromsave::live_placed_objects));
        match placed.get(addr) {
            None => Ok(None),
            Some(Err(name)) => Err(name),
            Some(Ok(object)) if object.code_hash != hash => Err(refusal::SHADER_HEADER_PROGRAM_DIFFERS),
            Some(Ok(object)) if object.instance_slot.is_some() => Err("instance_form_differs"),
            // An object of another stage kind is a different program: it has no record (as `Book::shared_key` answers such a header).
            Some(Ok(object)) if object.kind != kind => Err("store_miss"),
            Some(Ok(object)) => {
                self.place_record(object.at, program_lo, &object.record);
                Ok(Some((object.at, object.kind)))
            }
        }
    }

    /// Put a placed object's record in the book for the frame (`Book::place`), copying it only where the book does not already hold exactly
    /// these bytes for this program register: a keyed draw asks for the same few objects every time, and the book keeps them for the frame.
    fn place_record(&mut self, at: u64, program_lo: u32, record: &[u8]) {
        if self.book.placed_record(at, program_lo) != Some(record) {
            self.book.place(at, program_lo, record.to_vec());
        }
    }

    /// `placed_header` for a headerless vertex stage, in the one form the whole-game set builds the placed object's stage in
    /// (`wholeset::Entry::of`): the object's address and stage byte, and the start-instance slot of that form (None: the plain form). The
    /// form is the object's own; it is decided before the stage is prepared, so the stage is prepared and keyed in it. A domain draw has no
    /// base-instance form: an object that names a slot is then another form, by name.
    fn placed_vertex(&mut self, addr: u64, hash: u64) -> Result<Option<((u64, u8), Option<u8>)>, &'static str> {
        let placed = Arc::clone(self.placed.get_or_init(fromsave::live_placed_objects));
        match placed.get(addr) {
            None => Ok(None),
            Some(Err(name)) => Err(name),
            Some(Ok(object)) if object.code_hash != hash => Err(refusal::SHADER_HEADER_PROGRAM_DIFFERS),
            Some(Ok(object)) if object.kind != 2 => Err("store_miss"),
            Some(Ok(object)) if self.tess_domain && object.instance_slot.is_some() => Err("instance_form_differs"),
            Some(Ok(object)) => {
                self.place_record(object.at, NGG_PROGRAM_LO, &object.record);
                Ok(Some(((object.at, object.kind), object.instance_slot)))
            }
        }
    }

    /// The object the game's executable places for the headerless vertex stage of the draw at `addr` (`placed_vertex`), for a tool that
    /// records the pair the live key looks up (the store-input capture). The code is read as the stage decode reads it; code that cannot
    /// be read places nothing (the stage decode names it).
    pub fn placed_vertex_object(&mut self, mem: &StageMem<'_>, addr: u64) -> Result<Option<((u64, u8), Option<u8>)>, &'static str> {
        match self.program(mem, addr) {
            Ok(code) => self.placed_vertex(addr, code.hash),
            Err(_) => Ok(None),
        }
    }

    /// The object placed for the headerless pixel stage at `addr` (`placed_header`), as `placed_vertex_object` reads it.
    pub fn placed_pixel_object(&mut self, mem: &StageMem<'_>, addr: u64) -> Result<Option<(u64, u8)>, &'static str> {
        match self.program(mem, addr) {
            Ok(code) => self.placed_header(addr, code.hash, PS_PROGRAM_LO, 1),
            Err(_) => Ok(None),
        }
    }

    /// The header record placed for the object at `at` for program register `program_lo` (`Book::place`), if one was.
    pub fn placed_record(&self, at: u64, program_lo: u32) -> Option<Vec<u8>> {
        self.book.placed_record(at, program_lo).map(<[u8]>::to_vec)
    }

    /// Why the placed objects this decode keys headerless stages by are none (`PlacedObjects::unread`), and how many there are.
    pub fn placed_objects_state(&self) -> (usize, Option<&'static str>) {
        let placed = self.placed.get_or_init(fromsave::live_placed_objects);
        (placed.len(), placed.unread)
    }

    /// The program at `addr`, read through the arena: the registered size's words, cut at the last decoded
    /// instruction (`program_extent`).
    fn program(&mut self, mem: &StageMem<'_>, addr: u64) -> Result<Arc<Code>, Refuse> {
        if let Some(graphics) = &self.ordered_graphics {
            return graphics.program(addr).map(|stage| stage.code.clone()).ok_or_else(|| failed(refusal::SHADER_HEADER_PROGRAM_DIFFERS));
        }
        if let Some((at, code)) = &self.proven_now && *at == addr {
            return Ok(code.clone());
        }
        let (lookup, stamp, tried, words, missing) = match self.program_source(mem, addr, || self.registry.lookup(addr)) {
            ProgramSource::Cached(found) => return found.result.clone().map_err(failed),
            ProgramSource::Read { lookup, stamp, tried, words, missing } => (lookup, stamp, tried, words, missing),
        };
        let made = words.and_then(|words| self.decode_program(words));
        let seen = stamp.map(|stamp| (stamp, tried));
        self.code.insert(addr, ProgramRead { result: made.clone(), lookup, seen, missing });
        made.map_err(failed)
    }

    #[inline]
    fn program_source(&self, mem: &StageMem<'_>, addr: u64, mut lookup: impl FnMut() -> Lookup) -> ProgramSource<'_> {
        if let Some(found) = self.cached_program(mem, addr, &mut lookup) {
            return ProgramSource::Cached(found);
        }
        let stamp = mem.arena.content_stamp();
        let lookup = lookup();
        let tried = Tried::new(mem.arena);
        let words = Self::program_words(&tried, addr, lookup);
        let missing = if words.is_err() { missing_program_len(lookup, tried.read_any.get()) } else { None };
        ProgramSource::Read { lookup, stamp, tried: tried.ranges.into_inner(), words, missing }
    }

    #[inline]
    fn cached_program(&self, mem: &StageMem<'_>, addr: u64, lookup: impl FnOnce() -> Lookup) -> Option<&ProgramRead> {
        self.code.get(&addr).filter(|found| {
            lookup() == found.lookup && found.seen.as_ref().is_none_or(|(stamp, tried)| mem.arena.unchanged_since(tried, *stamp))
        })
    }

    #[cfg(test)]
    fn read_program(&mut self, arena: &dyn Arena, addr: u64, lookup: Lookup) -> Result<Arc<Code>, &'static str> {
        let words = Self::program_words(arena, addr, lookup)?;
        self.decode_program(words)
    }

    fn decode_program(&mut self, words: Vec<u32>) -> Result<Arc<Code>, &'static str> {
        let hash = content_hash(&words);
        if let Some(known) = self.decoded.get(&hash) {
            return if known.words == words { Ok(known.clone()) } else { Err(cs_refusal::PGM_UNDECODABLE) };
        }
        let code = Self::decode_words(words, hash)?;
        self.decoded.insert(hash, code.clone());
        Ok(code)
    }

    fn program_words(arena: &dyn Arena, addr: u64, lookup: Lookup) -> Result<Vec<u32>, &'static str> {
        // A registered program has the size its `sceAgcCreateShader` call gave (the compute lane's `hash_program`
        // takes it the same way). An address no registration names is read to its first s_endpgm, which is proven to
        // be the program's end only where no branch leaves that prefix (`closed_prefix`).
        let result = (|| Ok(match lookup {
            Lookup::Registered { size, .. } => {
                let mut words = Self::registered_words(arena, addr, size)?;
                let n = predicate::program_extent(&words).0?;
                words.truncate(n);
                words
            }
            Lookup::Moving => return Err(cs_refusal::PGM_REGISTRATION_MOVED),
            Lookup::Refused(name) => return Err(name),
            Lookup::Absent => Self::unregistered_words(arena, addr)?,
        }))();
        #[cfg(test)]
        descriptor_branch!(ResourcePlan, result.is_ok());
        result
    }

    fn registered_words(arena: &dyn Arena, addr: u64, size: usize) -> Result<Vec<u32>, &'static str> {
        if size < 4 {
            return Err(cs_refusal::PGM_UNREADABLE);
        }
        let mut bytes = vec![0u8; size];
        if arena.read(GuestRange { base: addr, len: size as u64 }, &mut bytes).is_err() {
            return Err(cs_refusal::PGM_UNREADABLE);
        }
        Ok(bytes.chunks_exact(4).map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]])).collect())
    }

    fn observed_program_cache(&self, hash: u64, words: &[u32]) -> (Option<&Arc<Code>>, StagePredicateVisit) {
        let cached = self.decoded.get(&hash).filter(|code| code.words == words);
        predicate::optional(cached, super::issue::allwhy::what_if::wiftrans_stage::PROGRAM_DECODE_REUSE)
    }

    fn decode_words(words: Vec<u32>, hash: u64) -> Result<Arc<Code>, &'static str> {
        Self::decode_words_with(words, hash, rdna::decode_native_program)
    }

    #[inline]
    fn decode_words_with(
        words: Vec<u32>, hash: u64, decode: impl FnOnce(&[u32]) -> Result<Vec<rdna::Inst>, rdna::DecodeError>,
    ) -> Result<Arc<Code>, &'static str> {
        let insts = decode(&words).map_err(|error| error.native_refusal().unwrap_or(cs_refusal::PGM_UNDECODABLE))?;
        let writes_memory = translate::writes_memory(&insts);
        let mrtz_alpha = translate::mrtz_alpha(&insts);
        let export_no_write = translate::exports_no_write(&insts);
        Ok(Arc::new(Code { hash, words, insts, writes_memory, mrtz_alpha, export_no_write }))
    }

    /// The words of an unregistered program: up to and including its first s_endpgm instruction, when no branch
    /// leaves them (nothing after it can run) and none is indirect.
    fn unregistered_words(arena: &dyn Arena, addr: u64) -> Result<Vec<u32>, &'static str> {
        let mut tried = 0u64;
        for len in compute::CODE_READS {
            let mut bytes = vec![0u8; len as usize];
            if arena.read(GuestRange { base: addr, len }, &mut bytes).is_err() {
                match compute::read_prefix(arena, addr, len) {
                    Some(b) if b.len() as u64 > tried => bytes = b,
                    _ => continue,
                }
            }
            tried = bytes.len() as u64;
            let words: Vec<u32> = bytes.chunks_exact(4).map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]])).collect();
            for (i, _) in words.iter().enumerate().filter(|(_, w)| rdna::native_end_word(**w)) {
                // Decoded from the start, the word must be an instruction of its own (not a literal) and the last one.
                let insts = match rdna::decode_native_program(&words[..=i]) {
                    Ok(insts) => insts,
                    Err(error) => match error.native_refusal() {
                        Some(name) => return Err(name),
                        None => continue,
                    },
                };
                if !insts.last().is_some_and(|l| l.is_endpgm() && l.pc as usize == 4 * i) {
                    continue;
                }
                return if closed_prefix(&insts) { Ok(words[..=i].to_vec()) } else { Err(cs_refusal::PGM_UNREGISTERED) };
            }
        }
        Err(cs_refusal::PGM_UNREGISTERED)
    }

    fn plan(&mut self, code: &Code, user_sgprs: u16, user_base: u16) -> Result<Arc<Planned>, Refuse> {
        self.plan_evaluated(code, user_sgprs, user_base, &mut rdna::seal::Evaluation::off())
    }

    #[inline(always)]
    fn plan_evaluated<P: rdna::seal::EvaluationPolicy>(
        &mut self, code: &Code, user_sgprs: u16, user_base: u16,
        evaluation: &mut rdna::seal::Evaluation<'_, P>,
    ) -> Result<Arc<Planned>, Refuse> {
        let plan = self.decide_stage_plan(code, user_sgprs, user_base, evaluation);
        rdna::consume_decision!(P, evaluation, "range.stage_plan.use", plan)
    }

    fn decide_stage_plan<P: rdna::seal::EvaluationPolicy>(
        &mut self, code: &Code, user_sgprs: u16, user_base: u16,
        evaluation: &mut rdna::seal::Evaluation<'_, P>,
    ) -> Result<Arc<Planned>, Refuse> {
        // A domain program's plan is its own (the engine's off-chip ring: `stage_seeds(TessEval)`): its cache key carries a bit no user base has.
        let tess = user_base & TESS_PLAN_KEY != 0;
        let key = (code.hash, user_sgprs, user_base);
        let planned = match self.cached_plan(key) {
            Some(found) => found.clone(),
            None => {
                let made = if tess { Self::make_plan_seeded(code, user_sgprs, user_base & !TESS_PLAN_KEY, &translate::stage_seeds(StageKind::TessEval)) } else { Self::make_plan(code, user_sgprs, user_base) };
                self.plans.insert(key, made.clone());
                made
            }
        };
        match planned {
            Ok(plan) => rdna::decide!(P, evaluation, "range.stage_plan.accept", Ok(plan)),
            Err(name) => rdna::decide!(P, evaluation, "range.stage_plan.refuse", Err(failed(name))),
        }
    }

    #[cfg(test)]
    pub(super) fn range_plan_fixture(
        &mut self, words: Vec<u32>, users: u16, evaluation: &mut rdna::seal::Evaluation<'_, rdna::seal::On>,
    ) -> bool {
        let hash = content_hash(&words);
        let code = Self::decode_words(words, hash).expect("decoded graphics plan fixture");
        self.plan_evaluated(&code, users, 0, evaluation).is_ok()
    }

    #[inline]
    fn cached_plan(&self, key: (u64, u16, u16)) -> Option<&Result<Arc<Planned>, &'static str>> {
        self.plans.get(&key)
    }

    #[inline]
    fn inspect_object(&self, addr: u64) -> Option<(StageObject, Lookup)> {
        self.objects.inspect(addr)
    }

    fn observe_program(&self, mem: &StageMem<'_>, addr: u64, lookup: Lookup) -> Result<Arc<Code>, &'static str> {
        let words = Self::program_words(mem.arena, addr, lookup)?;
        self.decode_observed_words(words)
    }

    fn decode_observed_words(&self, words: Vec<u32>) -> Result<Arc<Code>, &'static str> {
        let hash = content_hash(&words);
        if let Some(code) = self.cached_observed_code(hash, &words) {
            Ok(code.clone())
        } else {
            Self::decode_words(words, hash)
        }
    }

    fn cached_observed_code(&self, hash: u64, words: &[u32]) -> Option<&Arc<Code>> {
        // The replay survey has the currently captured words. A cache hit
        // is evidence only if it names exactly these instruction bytes.
        translation_decision!(DecodeCache,
            outcome_seal::adopt_decode_cache(&mut rdna::seal::Evaluation::off(), &self.decoded, hash, words),
            Option::is_some)
    }

    fn make_plan(code: &Code, user_sgprs: u16, user_base: u16) -> Result<Arc<Planned>, &'static str> {
        Self::make_plan_checked(code, user_sgprs, user_base).0
    }

    /// `make_plan` under the seeds of the stage's form (`translate::stage_seeds`).
    fn make_plan_seeded(code: &Code, user_sgprs: u16, user_base: u16, seeds: &rdna::analysis::Seeds) -> Result<Arc<Planned>, &'static str> {
        let plan = Arc::new(rdna::analysis::analyze_native(&code.insts, user_sgprs, user_base, seeds));
        Self::finish_plan_checked(code, user_base, plan).0
    }

    fn make_plan_checked(code: &Code, user_sgprs: u16, user_base: u16) -> (Result<Arc<Planned>, &'static str>, StagePredicateVisit) {
        // The geometry stage's mesh form (`plan_base`): its user data starts where the NGG stage's does, and it has no vertex input unit, so no load is
        // a vertex attribute (every access is a texel buffer element, the compute form of `fmtplan`).
        let mesh = user_base & MESH_PLAN != 0;
        let user_base = user_base & !MESH_PLAN;
        let plan = Arc::new(rdna::analysis::analyze_native(&code.insts, user_sgprs, user_base, &Default::default()));
        Self::finish_plan_checked(code, if mesh { MESH_PLAN } else { user_base }, plan)
    }

    fn finish_plan_checked(code: &Code, user_base: u16, plan: Arc<Plan>) -> (Result<Arc<Planned>, &'static str>, StagePredicateVisit) {
        Self::finish_plan_with(code, user_base, plan, field_seal::native_field, native_format_plan)
    }

    #[inline]
    fn finish_plan_with(
        code: &Code, user_base: u16, plan: Arc<Plan>,
        mut field: impl FnMut(field_seal::Field<'_>) -> bool,
        format: impl FnOnce(&[rdna::Inst], &Plan, bool) -> Result<Arc<translate::fmtplan::FormatPlan>, &'static str>,
    ) -> (Result<Arc<Planned>, &'static str>, StagePredicateVisit) {
        use field_seal::Field;
        let accepted = predicate::analysis_visit(field(Field::PlanErrors(&plan)));
        let result = if accepted.passes() {
            let formats = if field(Field::PlanBuffers(&plan)) { crate::gpu::desc::format_resources(&code.insts, &plan) } else { 0 };
            let compared = compared_images(&code.insts, &plan);
            let (images, table_images): (Vec<_>, Vec<_>) = if field(Field::PlanImages(&plan)) {
                rdna::translate::mimg_facts(&code.insts, &plan).into_iter().partition(|(i, _)| plan.resources[*i].kind == ResKind::Image)
            } else {
                (Vec::new(), Vec::new())
            };
            let table_layouts = if translation_decision!(TableLayout, field(Field::PlanLayouts(&table_images)), |v: &bool| *v) {
                let pairs = translate::sampler_pairs(&plan);
                plan.resources.iter().enumerate().map(|(res, r)| {
                    translation_decision!(TableResource, field(Field::PlanTable(r.kind)), |v: &bool| *v)
                        .then(|| super::bindless::TableLayout::of(&plan, &pairs, res))
                }).collect()
            } else {
                Arc::from([])
            };
            let fmt = if field(Field::PlanFormats(formats)) {
                translation_decision!(FormatPlan,
                    format(&code.insts, &plan, user_base == NGG_USER_BASE),
                    Result::is_ok)
            } else {
                Ok(Arc::new(translate::fmtplan::FormatPlan::default()))
            };
            Ok(Arc::new(Planned { plan, formats, fmt, compared, images, table_images, table_layouts }))
        } else {
            Err("plan_errors")
        };
        (result, accepted)
    }

    /// The translator's spec of the vertex (NGG) stage from the registers (the part before its resources).
    #[inline]
    fn vertex_spec(&self, regs: &Regs, base_instance: Option<u16>) -> Result<Spec, Refuse> {
        translation_decision!(VertexSpec, self.vertex_spec_impl(regs, base_instance), Result::is_ok)
    }

    fn vertex_spec_impl(&self, regs: &Regs, base_instance: Option<u16>) -> Result<Spec, Refuse> {
        // The geometry set (GS_EN, bit 5, in the stage word): its stage is the mesh form of the merged ES+GS program. One AND for every other draw.
        if targets::ctx(regs, VGT_SHADER_STAGES_EN) & VGT_STAGES_GS_EN != 0 {
            if let Ok(super::draw::vgt::StageSet::Geometry) = super::draw::vgt::stage_set(targets::ctx(regs, VGT_SHADER_STAGES_EN)) {
                return self.mesh_spec(regs, base_instance);
            }
        }
        let mut state = ();
        let mut evaluation = rdna::seal::Evaluation::<rdna::seal::Off>::begin(&mut state, || unreachable!());
        self.adopt_vertex_registers(regs, base_instance, &mut evaluation, vertex_legacy_stages, native_pixel_interface)
    }

    #[inline]
    fn adopt_vertex_registers<P: rdna::seal::EvaluationPolicy>(
        &self, regs: &Regs, base_instance: Option<u16>, evaluation: &mut rdna::seal::Evaluation<'_, P>,
        legacy: impl FnOnce(u32) -> bool,
        interface: impl FnOnce(&Regs, &[Pin], &[Choice], &[(u32, u32)]) -> Option<&'static str>,
    ) -> Result<Spec, Refuse> {
        let result = self.check_vertex_registers(regs, base_instance, evaluation, legacy, interface);
        rdna::consume_decision!(P, evaluation, "translation.stage.registers.vertex.consume", result)
    }

    fn check_vertex_registers<P: rdna::seal::EvaluationPolicy>(
        &self, regs: &Regs, base_instance: Option<u16>, evaluation: &mut rdna::seal::Evaluation<'_, P>,
        legacy: impl FnOnce(u32) -> bool,
        interface: impl FnOnce(&Regs, &[Pin], &[Choice], &[(u32, u32)]) -> Option<&'static str>,
    ) -> Result<Spec, Refuse> {
        let stages = targets::ctx(regs, VGT_SHADER_STAGES_EN);
        // The NGG stage only: no LS, HS, ES, GS or legacy VS stage on and NGG primitive generation on (`FIELDS`, `Gated`).
        if legacy(stages) {
            return rdna::decide!(P, evaluation, "translation.stage.registers.vertex.legacy", Err(failed(LEGACY_STAGE_ENABLED)));
        }
        let f = folded();
        let rsrc2 = sh(regs, GS_RSRC2);
        if let Some(d) = interface(regs, &f.vertex, &f.vertex_choices, &[]).or_else(|| excp_trap_refusal(rsrc2, GS_EXCP_SHIFT)) {
            return rdna::decide!(P, evaluation, "translation.stage.registers.vertex.interface", Err(failed(d)));
        }
        let mut spec = self.common_spec(StageKind::Vertex);
        spec.user_sgprs = user_count(rsrc2);
        spec.cs_rsrc2 = translate::ngg_rsrc2_bits(rsrc2);
        spec.float_mode = Some(translate::floatmode::FloatMode::from_rsrc1(StageKind::Vertex, sh(regs, GS_RSRC1)).with_excp(rsrc2 >> GS_EXCP_SHIFT));
        spec.user_base = NGG_USER_BASE;
        spec.wave64 = (stages >> 22) & 1 == 0;
        spec.vgprs = Some(rdna::vgprs::Allocation::of_field(sh(regs, GS_RSRC1), spec.wave64).with_shared(rsrc2));
        spec.base_instance_sgpr = base_instance.map(|k| NGG_USER_BASE + k);
        rdna::decide!(P, evaluation, "translation.stage.registers.vertex.accept", Ok(spec))
    }

    /// The geometry set's stage spec (`Stage::MeshGs`, `rdna::translate::meshgs`): the NGG ES+GS program as one mesh-shader workgroup of one wave. The
    /// registers of the NGG stage are the vertex form's (`GEOMETRY_FREE`), but SPI_SHADER_PGM_RSRC2_GS.LDS_SIZE is carried: the program's declared exchange memory,
    /// bits 26:19 in units of 128 dwords, the compute layout's unit (Mesa `ac_shader_encode_lds_size`, `S_00B22C_LDS_SIZE`); and the output primitive class
    /// is `VGT_GS_OUT_PRIM_TYPE.OUTPRIM_TYPE`. The draw's words go after the stage's user words in its SGPR data, so the user words and the draw's words
    /// must fit the record's user area. The start instance is the draw word FIRST_INSTANCE, written to the base-instance user SGPR when the program names a slot
    /// (`base_instance`, as the vertex stage); an indirect draw is refused in the draw (`ngg_gs_indirect_draw`).
    fn mesh_spec(&self, regs: &Regs, base_instance: Option<u16>) -> Result<Spec, Refuse> {
        let stages = targets::ctx(regs, VGT_SHADER_STAGES_EN);
        let f = folded();
        if let Some(d) = native_pixel_interface(regs, &f.geometry, &f.geometry_choices, &[]) {
            return Err(failed(d));
        }
        let out = translate::meshgs::out_of(targets::ctx(regs, VGT_GS_OUT_PRIM_TYPE)).map_err(failed)?;
        let rsrc2 = sh(regs, GS_RSRC2);
        let user_sgprs = user_count(rsrc2);
        if u32::from(user_sgprs) + translate::meshgs::WORDS > translate::SGPR_DATA_USER {
            return Err(failed(translate::meshgs::USER_WORDS_OVER_RECORD));
        }
        // The game file's object makes this spec by the same function (`file_mesh_spec`): one stored form per program.
        let wave64 = (stages >> 22) & 1 == 0;
        let mut spec = file_mesh_spec(&self.device, out, user_sgprs, translate::meshgs::cs_rsrc2_of(rsrc2), wave64, base_instance);
        // The vertex stage's register rules (`check_vertex_registers`): EXCP_EN of RSRC2 with a trap handler is refused by name, the float mode takes EXCP_EN and
        // the VGPR allocation SHARED_VGPR_CNT, as the game file's object gives them (`wholeset`).
        if let Some(d) = excp_trap_refusal(rsrc2, GS_EXCP_SHIFT) {
            return Err(failed(d));
        }
        spec.float_mode = Some(translate::floatmode::FloatMode::from_rsrc1(StageKind::Vertex, sh(regs, GS_RSRC1)).with_excp(rsrc2 >> GS_EXCP_SHIFT));
        spec.vgprs = Some(rdna::vgprs::Allocation::of_field(sh(regs, GS_RSRC1), spec.wave64).with_shared(rsrc2));
        Ok(spec)
    }

    /// The pixel stage's spec from the registers. A pixel input or an MRT the registers give in a form the cited
    /// sources do not define is refused.
    fn pixel_spec(&self, regs: &Regs) -> Result<Spec, Refuse> {
        self.pixel_spec_with(regs, crate::gpu::offer_modes::current())
    }

    /// `pixel_spec` under the modes of a device (the device's: `offer_modes::current`; a test's: a made-up report's).
    pub(crate) fn pixel_spec_with(&self, regs: &Regs, modes: &crate::gpu::offer_modes::Modes) -> Result<Spec, Refuse> {
        self.pixel_spec_impl::<true>(regs, modes)
    }

    #[inline]
    fn pixel_spec_impl<const COUNT: bool>(&self, regs: &Regs, modes: &crate::gpu::offer_modes::Modes) -> Result<Spec, Refuse> {
        translation_decision!(PixelSpec, self.pixel_spec_observed::<COUNT, false>(regs, modes, |_, _, _| {}, || close_seal::adopt_census::<COUNT, C, _>(&mut rdna::seal::Evaluation::off())), Result::is_ok)
    }

    fn pixel_spec_observed<const COUNT: bool, const OBSERVE: bool>(
        &self, regs: &Regs, modes: &crate::gpu::offer_modes::Modes,
        visit: impl FnMut(u8, StagePredicateVisit, Option<u64>),
        census: impl FnOnce() -> bool,
    ) -> Result<Spec, Refuse> {
        let mut state = ();
        let mut evaluation = rdna::seal::Evaluation::<rdna::seal::Off>::begin(&mut state, || unreachable!());
        self.pixel_spec_with_exports::<COUNT, OBSERVE, _>(regs, modes, &mut evaluation, visit, census)
    }

    fn pixel_spec_with_exports<const COUNT: bool, const OBSERVE: bool, P: rdna::seal::EvaluationPolicy>(
        &self, regs: &Regs, modes: &crate::gpu::offer_modes::Modes,
        evaluation: &mut rdna::seal::Evaluation<'_, P>,
        visit: impl FnMut(u8, StagePredicateVisit, Option<u64>),
        census: impl FnOnce() -> bool,
    ) -> Result<Spec, Refuse> {
        let mut state = ();
        let mut registers = rdna::seal::Evaluation::<rdna::seal::Off>::begin(&mut state, || unreachable!());
        self.adopt_pixel_registers::<COUNT, OBSERVE, P, _>(
            regs, modes, evaluation, &mut registers, pixel_seal::NativePixel, native_pixel_interface,
            |_, info| native_mrt_class(info), pixel_pops, visit, census,
        )
    }

    #[inline]
    fn adopt_pixel_registers<const COUNT: bool, const OBSERVE: bool, P: rdna::seal::EvaluationPolicy, Q: rdna::seal::EvaluationPolicy>(
        &self, regs: &Regs, modes: &crate::gpu::offer_modes::Modes,
        exports: &mut rdna::seal::Evaluation<'_, P>, registers: &mut rdna::seal::Evaluation<'_, Q>,
        pixel: impl pixel_seal::PixelPlan,
        interface: impl FnOnce(&Regs, &[Pin], &[Choice], &[(u32, u32)]) -> Option<&'static str>,
        mrt: impl FnMut(u8, u32) -> u8,
        pops: impl FnOnce(u32, bool) -> Result<targets::PopsForm, &'static str>,
        visit: impl FnMut(u8, StagePredicateVisit, Option<u64>),
        census: impl FnOnce() -> bool,
    ) -> Result<Spec, Refuse> {
        let result = self.check_pixel_registers::<COUNT, OBSERVE, P, Q>(regs, modes, exports, registers, pixel, interface, mrt, pops, visit, census);
        rdna::consume_decision!(Q, registers, "translation.stage.registers.pixel.consume", result)
    }

    fn check_pixel_registers<const COUNT: bool, const OBSERVE: bool, P: rdna::seal::EvaluationPolicy, Q: rdna::seal::EvaluationPolicy>(
        &self, regs: &Regs, modes: &crate::gpu::offer_modes::Modes,
        exports: &mut rdna::seal::Evaluation<'_, P>, registers: &mut rdna::seal::Evaluation<'_, Q>,
        mut pixel: impl pixel_seal::PixelPlan,
        interface: impl FnOnce(&Regs, &[Pin], &[Choice], &[(u32, u32)]) -> Option<&'static str>,
        mut mrt: impl FnMut(u8, u32) -> u8,
        pops: impl FnOnce(u32, bool) -> Result<targets::PopsForm, &'static str>,
        mut visit: impl FnMut(u8, StagePredicateVisit, Option<u64>),
        census: impl FnOnce() -> bool,
    ) -> Result<Spec, Refuse> {
        let ctx = |a: u32| targets::ctx(regs, a);
        let rsrc2 = sh(regs, PS_RSRC2);
        let in_control = ctx(SPI_PS_IN_CONTROL);
        let f = folded();
        // How the stage meets the samples (`msaa::pixel_mode`): nothing is read for a one-sample draw. A per-sample draw runs the stage once for
        // every sample: RADV `radv_emit_rasterization_samples` then writes SPI_BARYC_CNTL.POS_FLOAT_LOCATION 2 (the position at the sample, which is
        // what Vulkan's FragCoord is under sample shading), and the program that reads the sample id has the ANCILLARY VGPR enabled (LLPC: the id is
        // Ancillary[11:8]). Those two fields are this rule's, not the pinned zero of a one-sample draw; every other field of both words is pinned as ever.
        let mode = pixel.sample_mode(regs, ctx(SPI_PS_INPUT_ADDR));
        let per_sample = mode == translate::SampleMode::PerSample;
        let free = pixel_free_fields(per_sample);
        if let Some(d) = interface(regs, &f.pixel, &f.pixel_choices, free).or_else(|| excp_trap_refusal(rsrc2, PS_EXCP_SHIFT)) {
            return rdna::decide!(Q, registers, "translation.stage.registers.pixel.interface", Err(failed(d)));
        }
        if per_sample {
            // POS_FLOAT_LOCATION 2 (the sample's position, Vulkan's FragCoord) or 0 (the pixel's centre, `PsWords::pos_center`); 1 and 3 name no
            // Vulkan state and no source defines them; and no SAMPLE_COVERAGE VGPR:
            // under sample shading Vulkan's SampleMask input holds the one sample's bit, and the hardware's VGPR is the pixel's coverage (LLPC masks it
            // to the sample), so the value a program would read is not the one Vulkan offers.
            if sample_position_bad(ctx(SPI_BARYC_CNTL)) {
                return rdna::decide!(Q, registers, "translation.stage.registers.pixel.sample_position", Err(failed("ps_per_sample_pos_float_location")));
            }
            if sample_coverage_bad(ctx(SPI_PS_INPUT_ADDR)) {
                return rdna::decide!(Q, registers, "translation.stage.registers.pixel.sample_coverage", Err(failed("ps_per_sample_coverage")));
            }
        }
        // The enabled inputs are the laid-out ones, and an interpolant count above the 32 words there are is no count.
        if !pixel_input_layout_matches(ctx(SPI_PS_INPUT_ENA), ctx(SPI_PS_INPUT_ADDR)) {
            return rdna::decide!(Q, registers, "translation.stage.registers.pixel.input_layout", Err(failed("ps_input_ena")));
        }
        let vertex_count = in_control & PS_VERTEX_INPUT_COUNT_MASK;
        let input_count = pixel_input_total(in_control);
        if !pixel.count(input_count) {
            return rdna::decide!(Q, registers, "translation.stage.registers.pixel.input_count", Err(failed(PS_IN_CONTROL_COUNT)));
        }
        if input_count != vertex_count {
            let tail_defaults = (vertex_count..input_count).all(|n| primitive_input_default(ctx(SPI_PS_INPUT_CNTL_0 + 4 * n)));
            if !primitive_inputs_have_producer(crate::gpu::offer_mesh::is_enabled(), primitive_export_count(ctx(SPI_VS_OUT_CONFIG)), tail_defaults) {
                return rdna::decide!(Q, registers, "translation.stage.registers.pixel.primitive_input", Err(failed(PRIM_INTERP_PRODUCER_UNSUPPORTED)));
            }
        }
        let col = ctx(SPI_SHADER_COL_FORMAT);
        if predicate::adopt_export_formats::<OBSERVE, P>(exports, col, &mut visit).is_some() {
            return rdna::decide!(Q, registers, "translation.stage.registers.pixel.mrt", Err(failed("spi_col_format")));
        }
        let mut spec = self.common_spec(StageKind::Fragment);
        spec.user_sgprs = user_count(rsrc2);
        // The trap bit and the two POPS collision loads (`translate::RSRC2_PS_BITS`): the words the pixel stage's SGPRs carry (`translate::ps_collision_sgprs`).
        spec.cs_rsrc2 = rsrc2 & translate::RSRC2_PS_BITS;
        spec.float_mode = Some(translate::floatmode::FloatMode::from_rsrc1(StageKind::Fragment, sh(regs, PS_RSRC1)).with_excp(rsrc2 >> PS_EXCP_SHIFT));
        spec.user_base = 0;
        spec.wave64 = (in_control >> 15) & 1 == 0;
        spec.vgprs = Some(rdna::vgprs::Allocation::of_field(sh(regs, PS_RSRC1), spec.wave64).with_shared(rsrc2));
        spec.ps_input_addr = ctx(SPI_PS_INPUT_ADDR);
        spec.sample_mode = mode;
        spec.barycentric = self.device.barycentric;
        spec.bary_gs = self.device.bary_gs;
        spec.binding_base = PS_BINDING_BASE;
        // The input words (`Rule::Words`, `Spec::ps_words`, one rule for the draw and the whole-game store: `ps_words_of`).
        let baryc = ctx(SPI_BARYC_CNTL);
        let mut controls = Vec::new();
        for n in 0..input_count {
            let c = ctx(SPI_PS_INPUT_CNTL_0 + 4 * n);
            // OFFSET above 0x20 is a passthrough read of a parameter, and so is OFFSET 0x20 with FLAT_SHADE (RADV 23.1.0
            // `offset_to_ps_input`: the explicit form ORs bit 5 into parameter 0 and sets FLAT_SHADE; a DEFAULT_VAL constant has no
            // FLAT_SHADE): the translator has no passthrough form.
            let input = match pixel.control(c, f.cntl_mask) {
                Ok(input) => input,
                Err(pixel_seal::ControlRefusal::Bits) => return rdna::decide!(Q, registers, "translation.stage.registers.pixel.input_bits", Err(failed("ps_input_control_bits"))),
                Err(pixel_seal::ControlRefusal::Offset) => return rdna::decide!(Q, registers, "translation.stage.registers.pixel.input_offset", Err(failed("ps_input_offset"))),
            };
            controls.push(c);
            spec.ps_inputs.push(input);
        }
        spec.ps_words = ps_words_of(baryc, spec.ps_input_addr, &controls);
        // POS_FLOAT_LOCATION 0 at a per-sample stage (RADV `radv_emit_rasterization_samples`: 2 only when the shader runs per sample, else 0):
        // the position VGPRs are the pixel's centre, a word only for a program that has POS_X_FLOAT or POS_Y_FLOAT.
        spec.ps_words.pos_center = per_sample && (baryc >> 16) & 3 == 0 && spec.ps_input_addr & 0x300 != 0;
        // A point sprite word (PT_SPRITE_TEX) reads SPI_INTERP_CONTROL_0 and the primitive type; refused by name at the input words' site below.
        let sprite_refusal = match pixel_sprites(&controls, ctx(SPI_INTERP_CONTROL_0), || regs.get(super::regs::Space::Uc, VGT_PRIMITIVE_TYPE as u32) & 0x3f) {
            Ok(sprite) => {
                spec.ps_words.sprite = sprite;
                None
            }
            Err(name) => Some(name),
        };
        // The wrapped channels are interpolated from the per-vertex values and a passthrough input is each vertex's raw value: the device gives
        // them with VK_KHR_fragment_shader_barycentric or through the geometry stage (`DeviceFacts::bary_gs`; the translator refuses by name a
        // spec whose geometry-stage locations do not fit).
        let needs_vertices = !spec.ps_words.cyl_wrap.is_empty() || !spec.ps_words.passthrough.is_empty();
        let wrap_refusal = sprite_refusal.or_else(|| {
            let unoffered = !pixel.wrap(self.device.barycentric || self.device.bary_gs, needs_vertices);
            unoffered.then(|| if spec.ps_words.cyl_wrap.is_empty() { translate::PASSTHROUGH_UNOFFERED } else { translate::CYL_WRAP_UNOFFERED })
        });
        if let Some(name) = wrap_refusal {
            return rdna::decide!(Q, registers, "translation.stage.registers.pixel.input_wrap", Err(failed(name)));
        }
        let count_words = translation_decision!(PixelCensus, census(), |value: &bool| *value);
        if OBSERVE {
            use super::issue::allwhy::what_if::{Outcome, wiftrans::Check, wiftrans_stage as site};
            visit(0, StagePredicateVisit::new(Outcome::Policy { pass: count_words }, &[Check::Site(site::PS_CENSUS)]), None);
        }
        if count_words {
            C::record(&self.census, |out| note_ps_words(&mut out.pixel_words, baryc, &spec.ps_words));
        }
        for (m, slot) in spec.mrt.iter_mut().enumerate() {
            let info = ctx(CB_COLOR0_INFO + CB_COLOR_STRIDE * m as u32);
            let class = mrt(m as u8, info);
            if OBSERVE {
                visit(m as u8, predicate::mrt_class_visit(class).1, Some(u64::from((info >> 8) & 7)));
            }
            *slot = MrtSpec { export_format: ((col >> (4 * m)) & 0xF) as u8, class, swz: 0 };
        }
        spec.early_tests = ctx(DB_SHADER_CONTROL) & (1 << 12) != 0;
        spec.early_ok = early_ok(&ctx);
        // The stencil export (DB_SHADER_CONTROL bits 1 and 2) is kept or dropped by what the device offers, never by the draw's state: one module per
        // program on a device, and the store build (`store::tool::canonical_program`) makes the same decision from the program's own header.
        // A draw that consumes the exported reference runs or is refused by name in `targets::decode` (`stencil_export_unsupported`, `stencil_export_replace_opval`).
        spec.stencil_dropped = modes.drops_stencil_export(ctx(DB_SHADER_CONTROL));
        spec.pops_interlock = match pops(ctx(DB_SHADER_CONTROL), self.device.pixel_interlock) {
            Ok(form) => form == targets::PopsForm::Interlock,
            Err(name) => return rdna::decide!(Q, registers, "translation.stage.registers.pixel.pops", Err(Refuse { name, detail: name, addr: None })),
        };
        rdna::decide!(Q, registers, "translation.stage.registers.pixel.accept", Ok(spec))
    }

    /// The fields every graphics stage's spec has from the engine's options and the device alone.
    fn common_spec(&self, stage: StageKind) -> Spec {
        common_spec_of(&self.device, stage)
    }

    /// One stage up to its spec: its program, plan, the descriptors the CPU can read and their specs.
    fn stage_pre(&mut self, kind: StageKind, regs: &Regs, mem: &StageMem<'_>, addr: u64, base_instance: Option<u16>) -> Result<Pre, Refuse> {
        let mut lower = lower_checked_stage;
        stage_prepare::pre(&mut stage_prepare::Native::new(self, (), &mut lower), kind, regs, mem, addr, base_instance)
    }

    fn declare_stage(&self, regs: &Regs, code: &Code, spec: &mut Spec) {
        self.declare_stage_with(regs, code, spec, field_seal::native_field);
    }

    // Early depth/stencil declaration depends on the program's writes and
    // the device offer. It is part of the stage's form and shader-store key.
    #[inline]
    fn declare_stage_with(&self, regs: &Regs, code: &Code, spec: &mut Spec, field: impl FnOnce(field_seal::Field<'_>) -> bool) {
        if field(field_seal::Field::StageFragment(spec.stage)) {
            spec.tests_declare = targets::tests_declare_of(targets::ctx(regs, DB_SHADER_CONTROL), code.writes_memory, self.device.early_and_late);
        }
    }

    fn finish_stage_spec(&self, regs: &Regs, code: &Code, planned: &Planned, spec: &mut Spec) -> Result<(), Refuse> {
        self.finish_stage_spec_observed::<false>(regs, code, planned, spec, |_, _| {})
    }

    fn finish_stage_spec_observed<const OBSERVE: bool>(&self, regs: &Regs, code: &Code, planned: &Planned, spec: &mut Spec, visit: impl FnOnce(StagePredicateVisit, &'static str)) -> Result<(), Refuse> {
        self.finish_stage_spec_observed_with::<OBSERVE>(regs, code, planned, spec, visit, ())
    }

    fn finish_stage_spec_observed_with<const OBSERVE: bool>(&self, regs: &Regs, code: &Code, planned: &Planned, spec: &mut Spec, visit: impl FnOnce(StagePredicateVisit, &'static str), watch: impl Watch) -> Result<(), Refuse> {
        self.finish_stage_spec_with::<OBSERVE>(code, planned, spec, field_seal::native_field,
            |spec| self.finish_vertex_output(regs, &code.insts, spec, &mut rdna::seal::Evaluation::off(), vs_out_spec),
            |resources, images, compared| outcome_seal::adopt_image_form_with(
                &mut rdna::seal::Evaluation::off(), resources, images, compared, watch,
            ), visit)
    }

    #[inline(always)]
    fn check_vertex_output<P: rdna::seal::EvaluationPolicy>(
        &self, regs: &Regs, insts: &[rdna::Inst], evaluation: &mut rdna::seal::Evaluation<'_, P>,
        position: impl FnOnce(&[rdna::Inst], u32, &DeviceFacts) -> Result<Option<u32>, Refuse>,
    ) -> Result<Option<u32>, Refuse> {
        match position(insts, targets::ctx(regs, PA_CL_VS_OUT_CNTL), &self.device) {
            Ok(word) => rdna::decide!(P, evaluation, "translation.stage.vertex_output.accepted", Ok(word)),
            Err(reason) => rdna::decide!(P, evaluation, "translation.stage.vertex_output.refused", Err(reason)),
        }
    }

    #[inline(always)]
    fn finish_vertex_output<P: rdna::seal::EvaluationPolicy>(
        &self, regs: &Regs, insts: &[rdna::Inst], spec: &mut Spec, evaluation: &mut rdna::seal::Evaluation<'_, P>,
        position: impl FnOnce(&[rdna::Inst], u32, &DeviceFacts) -> Result<Option<u32>, Refuse>,
    ) -> Result<Option<u32>, Refuse> {
        spec.clip_planes = true;
        let result = self.check_vertex_output(regs, insts, evaluation, position);
        if let Ok(word) = result {
            spec.vs_out = word;
        }
        rdna::consume_decision!(P, evaluation, "translation.stage.vertex_output.consume", result)
    }

    fn finish_stage_spec_with<const OBSERVE: bool>(&self, code: &Code, planned: &Planned, spec: &mut Spec,
        field: impl FnOnce(field_seal::Field<'_>) -> bool,
        vertex_output: impl FnOnce(&mut Spec) -> Result<Option<u32>, Refuse>,
        image_form: impl FnOnce(&mut [ResSpec], &[(usize, translate::MimgFacts)], u64) -> Result<(), &'static str>,
        visit: impl FnOnce(StagePredicateVisit, &'static str),
    ) -> Result<(), Refuse> {
        use super::issue::allwhy::what_if::wiftrans_stage as site;

        if field(field_seal::Field::FinishVertex(spec.stage)) {
            vertex_output(spec)?;
        } else {
            one_form_mrt(&mut spec.mrt, &code.insts);
        }
        let ring = store_ring(spec);
        // The LOD feedback of the fixed layout (`lodfeed`): the stage that samples and the offer of the engine's modes (the store tool's spec
        // says the same: one function, `lod_stats_under`).
        spec.lod_stats = lod_stats_under(crate::gpu::offer_modes::current(), ring, &code.insts, spec.stage);
        let (result, marker) = predicate::result(translation_decision!(ImageForm, image_form(
            &mut spec.resources, &planned.images, planned.compared,
        ), Result::is_ok), site::PRE_ONE_FORM_IMAGES);
        if OBSERVE {
            visit(marker, result.as_ref().err().copied().unwrap_or("-"));
        }
        result.map_err(failed)
    }

    /// The stage's translation and SGPR data block. One form for every draw of the program: its spec does not depend on what a
    /// draw binds, so no pair of stages is searched for (no variants).
    fn stage_post(&mut self, pre: Pre) -> Result<NativeStage, Refuse> {
        let mut lower = lower_checked_stage;
        stage_prepare::post(&mut stage_prepare::Native::new(self, (), &mut lower), pre)
    }

    /// The draw's two stages (`slot`: a draw whose vertex object names a start-instance slot).
    fn stages(&mut self, regs: &Regs, mem: &StageMem<'_>, vs_addr: u64, ps_addr: u64, slot: Option<u8>, watch: impl Watch) -> Result<(NativeStage, Option<NativeStage>), Refuse> {
        self.stages_with(regs, mem, vs_addr, ps_addr, slot, watch, &mut lower_checked_stage)
    }

    /// The draw's two stages in native preparation order.
    fn stages_with(&mut self, regs: &Regs, mem: &StageMem<'_>, vs_addr: u64, ps_addr: u64, slot: Option<u8>, watch: impl Watch,
        lower: &mut impl FnMut(&Code, &Plan, &Spec, bool) -> Result<translate::R<Output>, Refuse>,
    ) -> Result<(NativeStage, Option<NativeStage>), Refuse> {
        stage_prepare::pair(&mut stage_prepare::Native::new(self, watch, lower), regs, mem, vs_addr, ps_addr, slot.map(u16::from))
    }

    /// The draw's vertex stage in the vertex form `slot` (None: the plain form; Some: the base-instance form, user SGPR
    /// `NGG_USER_BASE + slot` takes the start instance), as `prepare_stages` makes it, for a tool that decides the form from the
    /// shader objects' headers itself (the store-input capture).
    pub fn vertex_stage(&mut self, regs: &Regs, mem: &StageMem<'_>, slot: Option<u8>) -> Result<NativeStage, Refuse> {
        let pre = self.stage_pre(StageKind::Vertex, regs, mem, vertex_addr(regs), slot.map(u16::from))?;
        self.stage_post(pre)
    }

    /// The draw's pixel stage as `prepare_stages` makes it (None: the draw has no pixel program).
    pub fn pixel_stage(&mut self, regs: &Regs, mem: &StageMem<'_>) -> Result<Option<NativeStage>, Refuse> {
        let addr = pixel_addr(regs);
        if addr == 0 {
            return Ok(None);
        }
        let pre = self.stage_pre(StageKind::Fragment, regs, mem, addr, None)?;
        let stage = self.stage_post(pre)?;
        let mask = stage.tr.out.pops_delivery_mask;
        if mask != 0 {
            targets::pops_delivery(regs, mask)
                .map_err(|name| Refuse { name, detail: name, addr: None })?;
        }
        Ok(Some(stage))
    }

    /// A dispatch's program and the descriptors its plan names, read as the dispatch lane reads them: the program through the
    /// registration and the arena, the plan from `rdna::analysis`, the user data from `COMPUTE_USER_DATA_0` (the first
    /// `COMPUTE_PGM_RSRC2.USER_SGPR` dwords), the descriptors through [`Guest`]. No translation is made (a compute shape's spec is the
    /// store's own, `direct::store::compute::native_spec`). A descriptor a shader of the frame wrote has no words to give: refused.
    pub fn dispatch_stage(&mut self, regs: &Regs, mem: &StageMem<'_>) -> Result<DispatchStage, Refuse> {
        let addr = compute_addr(regs);
        // `COMPUTE_PGM_RSRC2__USER_SGPR_MASK` 0x3E (bits 5:1); the dispatch lane takes at most `MAX_USER_SGPRS`.
        let user_sgprs = (sh(regs, compute::REG_RSRC2) >> 1) & 0x1F;
        if user_sgprs > compute::MAX_USER_SGPRS {
            return Err(failed("dispatch_user_sgprs"));
        }
        let code = self.program(mem, addr)?;
        let planned = self.plan(&code, user_sgprs as u16, 0)?;
        let user = stage_user(regs, compute::REG_USER_DATA, user_sgprs as u16);
        let facts = self.facts(mem, &code, &planned, user, addr, (user_sgprs as u16, 0))?;
        if !facts.gpu.is_empty() {
            return Err(failed("desc_gpu_written"));
        }
        Ok(DispatchStage { code, plan: planned.plan.clone(), resources: facts.resources.clone(), reads: facts.reads.clone() })
    }

    /// A tessellation draw's stages: the domain program as the vertex slot's stage, prepared as the stored tessellation evaluation form (the vertex path with
    /// the LS and HS enables of `VGT_SHADER_STAGES_EN` read as off, which the route's gate has already proved, and the stage changed at the translation), and
    /// the hull pass (`hull_stage`). `max_invocations` is the device's `maxComputeWorkGroupInvocations`. A vertex-only draw never comes here.
    pub fn prepare_tess_stages(&mut self, regs: &Regs, mem: &StageMem<'_>, form: &super::draw::tess_form::TessForm, max_invocations: u32) -> Result<(StagePair, HullStage), &'static str> {
        self.last_error = None;
        self.last_addr = None;
        let mut hull = match self.hull_stage(regs, mem, form, max_invocations) {
            Ok(h) => h,
            Err(r) => {
                self.last_error = Some(r.detail);
                self.last_addr = r.addr;
                return Err(r.name);
            }
        };
        let mut domain = regs.clone();
        let stages = targets::ctx(regs, VGT_SHADER_STAGES_EN);
        domain.write_by_addr(VGT_SHADER_STAGES_EN, stages & !TESS_STAGE_BITS);
        self.tess_domain = true;
        let made = self.prepare_stages_with(&domain, mem, (), lower_checked_stage);
        self.tess_domain = false;
        let (pair, domain, _) = made?;
        let domain = domain.expect("tessellation draw prepares its domain program");
        use translate::tess::{ring_plan, ring_reaches};
        let [domain_oc, domain_tf] = ring_reaches(&domain.tr.plan)?;
        let [hull_oc, hull_tf] = ring_reaches(&hull.pass.plan)?;
        hull.rings = ring_plan(form.config, form.modes.domain, hull_oc.max(domain_oc), hull_tf.max(domain_tf))?;
        Ok((pair, hull))
    }

    /// The hull pass of a tessellation draw: the draw's LS and HS programs (registered objects, read through the arena like every stage) joined
    /// (`hull::hull_of`), planned under the pass's seeds and translated as the engine's compute form, once for the pair of programs, their resource words,
    /// the geometry and the wave size. The pass binds no resource: one the plan names is `tess_hull_resource_unsupported`. The rings' sizes come from the
    /// plan's proven reach (`tess::ring_reaches`, `tess::ring_plan`), never from the game's ring registers. Cost: the first draw of a pair decodes, joins,
    /// plans and translates; the next draws of the pair read the HS user words and one hash.
    pub fn hull_stage(&mut self, regs: &Regs, mem: &StageMem<'_>, form: &super::draw::tess_form::TessForm, max_invocations: u32) -> Result<HullStage, Refuse> {
        let (ls_at, hs_at) = (ls_addr(regs), hull_addr(regs));
        let ls = self.program(mem, ls_at)?;
        let hs = self.program(mem, hs_at)?;
        let (rsrc1, rsrc2) = hull_resources(regs);
        let user_words = hull_user(regs).to_vec();
        let key = {
            use std::hash::{Hash, Hasher};
            let mut h = std::collections::hash_map::DefaultHasher::new();
            (ls.hash, hs.hash, rsrc1, rsrc2, form.config.patches, form.config.input_cp, form.config.output_cp, form.hull_wave32, max_invocations).hash(&mut h);
            h.finish()
        };
        if let Some(pass) = self.hull_passes.get(&key) {
            if pass.hull.user as usize != user_words.len() {
                return Err(failed(super::hull::refusal::USER_WORDS));
            }
            return Ok(HullStage { pass: pass.clone(), rings: pass.rings, user_words });
        }
        let input = super::hull::HullIn { ls: &ls.words, hs: &hs.words, hs_rsrc1: rsrc1, hs_rsrc2: rsrc2, config: form.config, wave32: form.hull_wave32 };
        let hull = super::hull::hull_of(&self.device, max_invocations, &input).map_err(failed)?;
        if hull.user as usize != user_words.len() {
            return Err(failed(super::hull::refusal::USER_WORDS));
        }
        let insts = rdna::decode_native_program(&hull.code).map_err(|_| failed("tess_hull_undecodable"))?;
        let plan = Arc::new(rdna::analysis::analyze_native(&insts, hull.spec.user_sgprs, hull.spec.user_base, &translate::spec_seeds(&hull.spec)));
        if !plan.errors.is_empty() {
            return Err(failed("tess_hull_plan_errors"));
        }
        if !super::hull::buffers_only(&plan) || !plan.resources.is_empty() {
            return Err(failed(super::hull::refusal::RESOURCE));
        }
        let [oc, tf] = translate::tess::ring_reaches(&plan).map_err(failed)?;
        let rings = translate::tess::ring_plan(form.config, form.modes.domain, oc, tf).map_err(failed)?;
        let code = Self::decode_words(hull.code.clone(), content_hash(&hull.code)).map_err(failed)?;
        let spirv = match lower_checked_stage(&code, &plan, &hull.spec, true)? {
            Ok(out) => out.spirv,
            Err(_) => return Err(failed("translate_failed")),
        };
        let pass = Arc::new(HullPass { hull, plan, spirv, rings, key });
        self.hull_passes.insert(key, pass.clone());
        Ok(HullStage { pass, rings, user_words })
    }

    /// Capture the MIMG form even when only run-all can execute with an empty table.
    pub(super) fn capture_empty_image_tables(&mut self) {
        self.capture_empty_image_tables = true;
    }

    /// The descriptors, the scalar loads and the ranges read for a stage of this program and user data: found by
    /// everything they are a function of ([`MemoKey`]) while no page of the ranges the earlier decode tried changed since
    /// (the arena's own stamps; an arena with none is read every time). The reads go through [`Guest`] as before, logged.
    fn facts(&mut self, mem: &StageMem<'_>, code: &Code, planned: &Planned, user: &[u32], addr: u64, counts: (u16, u16)) -> Result<Arc<Facts>, Refuse> {
        self.facts_with(mem, code, planned, user, addr, counts, ())
    }

    fn facts_with(
        &mut self, mem: &StageMem<'_>, code: &Code, planned: &Planned, user: &[u32], addr: u64, counts: (u16, u16), watch: impl Watch,
    ) -> Result<Arc<Facts>, Refuse> {
        let mut key_user = [0; 32];
        key_user[..user.len()].copy_from_slice(user);
        let empty_image_tables = self.run_all || self.capture_empty_image_tables;
        let key = MemoKey { code: code.hash, user_sgprs: counts.0, user_base: counts.1, addr, user: key_user, sub: mem.sub, empty_image_tables };
        if let Some(m) = self.memo.get(&key) {
            if mem.arena.unchanged_since(&m.tried, m.stamp) {
                if C::ENABLED {
                    self.table_census.add(m.table_extents);
                }
                return m.out.clone();
            }
        }
        // The stamp is taken before the first read: a change after it makes the answer stale, never fresh.
        let stamp = mem.arena.content_stamp();
        let tried = Tried::new(mem.arena);
        self.log.borrow_mut().clear();
        self.lax_scratch.borrow_mut().clear();
        let mut table_extents = C::Tables::EMPTY;
        let out = (|| -> Result<Arc<Facts>, Refuse> {
            let guest = super::guest::GuestReader::<false, _> {
                arena: &tried, stale: &Default::default(), unrun: Some(super::issue::seam::BookRef::Plain(&self.none)),
                blanket: false, log: Some(&self.log), sub: mem.sub, lax: self.run_all.then_some(&self.lax_scratch), watch,
            };
            let mut stood = Vec::new();
            let mut facts = stage_prepare::read_facts(|| translation_decision!(Resources,
                close_seal::adopt_resources(&mut rdna::seal::Evaluation::off(), self, &guest, planned, user, addr, &mut table_extents, &mut stood, |_, _| (None, true)).0,
                Result::is_ok),
                || Self::sgpr_block(&guest, &planned.plan, user, addr, None),
            )?;
            facts.reads = std::mem::take(&mut *self.log.borrow_mut());
            // Run-all records the words it stood in for and the unbounded tables it replaced.
            stood.extend(self.lax_scratch.borrow().iter().filter(|(_, k)| *k == "arena_gap").map(|&(a, k)| StandIn { addr: a, ..stand_in_of_lax(k).unwrap() }));
            facts.stood = stood;
            Ok(Arc::new(facts))
        })();
        if C::ENABLED {
            self.table_census.add(table_extents);
        }
        if let Some(stamp) = stamp {
            self.memo.insert(key, Memo { stamp, tried: tried.ranges.take(), out: out.clone(), table_extents });
        }
        out
    }

    /// Depth views keep the hardware comparison, colour views emulate it: for the images comparison instructions
    /// sample (the others' translation does not depend on it). A view is a depth view when a command of the frame
    /// wrote or an earlier frame left a depth surface at its base. (The image store changes through the frame: this is
    /// decided at every draw, never remembered.)
    fn depth_views(mem: &StageMem<'_>, planned: &Planned, resources: &[Resolved], spec: &mut Spec) {
        if OPTIONS.cmp_emulate && planned.compared != 0 {
            for (i, (r, s)) in resources.iter().zip(spec.resources.iter_mut()).enumerate() {
                if let (Resolved::Image(t), ResSpec::Image { depth, .. }) = (r, s) {
                    if i < 64 && planned.compared & (1 << i) != 0 {
                        // (No surface held at the base: the store makes the texture a colour image from its T#.)
                        *depth = mem.images.held(t.base).is_some_and(|surface| super::images::vkformat::is_depth_stencil(surface.format));
                    }
                }
            }
        }
    }

    /// The descriptors of the plan's resources, read through the arena, and their specs.
    fn resolve<const OBSERVE: bool, S: TableCounter>(&self, guest: &super::guest::GuestReader<'_, OBSERVE, impl Watch>, planned: &Planned, user: &[u32], addr: u64,
        table_extents: &mut S, stood: &mut Vec<StandIn>, mut observation: Option<(&str, &mut Evidence)>, image_observation: Option<(&dyn super::issue::seam::ImageStore, &[Vec<super::images::Fetch>])>) -> Result<(Vec<ResSpec>, Vec<Resolved>, Vec<GpuRes>), Refuse> {
        let plan = &planned.plan;
        let watch = guest.watch;
        let mut resources = Vec::with_capacity(plan.resources.len());
        let mut specs: Vec<ResSpec> = Vec::with_capacity(plan.resources.len());
        let mut gpu: Vec<GpuRes> = Vec::new();
        let mut table_backings = super::ranges::TableBackings::new(plan);
        let bindings = super::ranges::RecordedBindings::new(plan);
        let mut table_sources = Vec::new();
        if !planned.table_images.is_empty() {
            for (i, _) in plan.resources.iter().enumerate().filter(|(_, r)| r.kind == ResKind::ImageTable) {
                watch.resource(i);
                let source = match compute::table_source(guest, plan, i, &bindings, user, addr, table_extents) {
                    Ok(source) => Ok(Some(source)),
                    Err(e) if OBSERVE => {
                        watch.unknown(R::TableProof, e.verdict);
                        let (stage, evidence) = observation.as_mut().expect("run-all evidence");
                        let error = refused(e);
                        stage_failure(error, format_args!("{stage}:table:{i}"), evidence);
                        evidence.unevaluated(format!("{stage}_stage_resource:{i}:table_entries"));
                        Err(error)
                    }
                    Err(e) if compute::table_can_be_empty(e.verdict) && (self.run_all || self.capture_empty_image_tables) => {
                        stood.push(compute::empty_image_table(e.addr.unwrap_or(addr), e.verdict));
                        Ok(None)
                    }
                    Err(e) => {
                        #[cfg(test)]
                        translation_checks::observe(translation_checks::Decision::Resources, false);
                        return Err(refused(e));
                    }
                };
                if let Ok(Some(source)) = &source {
                    source.include_backing_with(&mut table_backings, plan, i, watch);
                }
                table_sources.push(source);
            }
        }
        let mut table_sources = table_sources.into_iter();
        for (i, res) in plan.resources.iter().enumerate() {
            watch.resource(i);
            watch.exact(R::ResourceSlot, true, Some(i as u64));
            let result = (|| -> Result<(), Refuse> {
                if res.kind == ResKind::ImageTable {
                    // Read the same extent as a dispatch. A table a shader wrote is resolved on the device over that extent;
                    // `native_specs` supplies the form from the MIMG instructions.
                    let source = table_sources.next().ok_or(failed("image_dim_unknown"))?;
                    if OBSERVE && source.is_err() {
                        // The extent refusal was already recorded before visiting independent siblings.
                        return Ok(());
                    }
                    let Some(source) = source? else {
                        let facts = planned.table_images.iter().find(|(r, _)| *r == i).map(|(_, f)| f).ok_or(failed("image_dim_unknown"))?;
                        specs.push(table_form(facts).map_err(failed)?);
                        resources.push(Resolved::ImageTable(Vec::new()));
                        return Ok(());
                    };
                    match compute::read_table(guest, source, true).map_err(refused)? {
                        compute::TableRead::Cpu(entries, _) => {
                            let first = entries.iter().flatten().next().ok_or(failed("image_table_unusable"))?;
                            let dim = ImageDim::from_type(first.ty, first.depth).ok_or(failed("image_table_unusable"))?;
                            specs.push(ResSpec::Image { dim, class: compute::image_num_class(first.format).map_err(failed)?, depth: false });
                            resources.push(Resolved::ImageTable(entries));
                        }
                        compute::TableRead::Device(entries) => {
                            specs.push(ResSpec::Sampler);
                            resources.push(Resolved::ImageTable(Vec::new()));
                            gpu.push(GpuRes { res: i, kind: Kind::Image, words: entries.into_iter().flatten().collect(), table: true, written: res.written });
                        }
                    }
                    return Ok(());
                }
                if res.kind == ResKind::Global {
                    let table_bytes = table_backings.bytes_with(i, watch).map_err(failed)?;
                    let (base, extent) = bindings.global_range(guest, res, user, addr, table_bytes).map_err(refused)?;
                    if watch.enabled() && extent.is_none() {
                        super::ranges::observe_guest_range(Some(base), None, watch);
                    }
                    specs.push(ResSpec::Global);
                    resources.push(Resolved::Global(base, extent));
                    return Ok(());
                }
                let mut w = [0u32; 8];
                let mut known = [None; 8];
                let mut samples = [None; 8];
                let mut words: Vec<Src> = Vec::with_capacity(res.dwords.len().min(8));
                let mut any_gpu = false;
                let mut missing_word = false;
                for (k, p) in res.dwords.iter().take(8).enumerate() {
                    let resolved = super::issue::allwhy::what_if::wifrange::evaluate_range!(
                        watch, "stagedecode.rs::NativeStages::resolve", "binding.resource.word",
                        "the original resource dword of the selected graphics stage",
                        compute::resource_word_evaluated, || guest.chain_prov(p, user, addr));
                    #[cfg(test)]
                    if !matches!(resolved, Ok(Val::Gpu(_))) {
                        descriptor_branch!(ResourceWord, resolved.is_ok());
                    }
                    let v = match resolved {
                        Ok(value) => value,
                        Err(error) if OBSERVE => {
                            let words = watch.predicate("GuestReader::chain_prov");
                            words.record(R::ResourceWord, k as u8, RangeOutcome::Exact(false), error.addr, Some(error.verdict));
                            words.unknown_payload(R::ResourceWord, k as u8, error.addr);
                            if let Some((value, reason)) = stage_word_sample(guest, &error, |g| {
                                match g.chain_prov(p, user, addr)? {
                                    Val::Known(word) => Ok(word),
                                    Val::Gpu(_) => Err(error.clone()),
                                }
                            }) {
                                samples[k] = Some(value);
                                watch.under_taint(reason, || {
                                    words.record(R::ResourceWord, k as u8, RangeOutcome::Exact(true), Some(u64::from(value)), None);
                                });
                            }
                            let (stage, evidence) = observation.as_mut().expect("run-all evidence");
                            stage_failure(refused(error), format_args!("{stage}:resource:{i}:word:{k}"), evidence);
                            missing_word = true;
                            continue;
                        }
                        Err(error) => return Err(refused(error)),
                    };
                    match &v {
                        Val::Known(word) => {
                            w[k] = *word;
                            if watch.enabled() {
                                known[k] = Some(*word);
                                watch.predicate("GuestReader::chain_prov")
                                    .record(R::ResourceWord, k as u8, RangeOutcome::Exact(true), Some(u64::from(*word)), None);
                            }
                        }
                        Val::Gpu(chain) => {
                            any_gpu = true;
                            if watch.enabled() {
                                watch.predicate("GuestReader::chain_prov")
                                    .unknown_payload(R::ResourceWord, k as u8, Some(chain.base));
                            }
                        }
                    }
                    words.push(v.src());
                }
                if watch.surveys_operands() {
                    match res.kind {
                        ResKind::Buffer => {
                            super::fmtbuf::observe_vsharp_fields(known[3], watch);
                            if !res.scalar {
                                super::fmtbuf::observe_vsharp_oob(known[2], known[3], watch);
                            }
                            let formatted = planned.formats & (1 << i.min(63)) != 0;
                            if formatted { super::fmtbuf::observe_vsharp_format(known[3], watch); }
                            if samples.iter().any(Option::is_some) {
                                watch.under_taint("run_all_saved_descriptor_word_sample", || {
                                    let words = std::array::from_fn(|k| known[k].or(samples[k]));
                                    super::fmtbuf::observe_vsharp_fields(words[3], watch);
                                    if res.scalar {
                                        super::ranges::observe_scalar_span(words, watch);
                                    } else {
                                        super::fmtbuf::observe_vsharp_oob(words[2], words[3], watch);
                                    }
                                    if formatted { super::fmtbuf::observe_vsharp_format(words[3], watch); }
                                });
                            }
                            if known[..4].iter().any(Option::is_none) {
                                let words = [known[0], known[1], known[2], known[3]];
                                if res.scalar {
                                    super::ranges::observe_scalar_span(words, watch);
                                } else {
                                    super::ranges::observe_partial_vector_range(res, words, watch);
                                }
                            }
                        }
                        ResKind::Image => {
                            let facts = planned.images.iter().find(|(res, facts)| *res == i && !facts.dims.is_empty())
                                .map(|(_, facts)| facts);
                            if let Some(facts) = facts {
                                observe_resource_dim(known[3], known[4], facts, watch);
                            }
                            let (store, fetches) = image_observation.unzip();
                            let (degamma, no_degamma) = super::compute::dispatch_degamma(fetches.and_then(|fetches| fetches.get(i)), plan, |p| {
                                match guest.chain_prov(p, user, addr) {
                                    Ok(Val::Known(word)) => Some(word),
                                    _ => None,
                                }
                            });
                            let uses = facts.map(|facts| super::issue::seam::ImageUses {
                                degamma, no_degamma,
                                plain_form: facts.dims.contains(&1),
                                array_form: facts.dims.contains(&5),
                                ..Default::default()
                            });
                            super::images::observe_texture_fields_in(known, uses, res.written, store, watch);
                            if samples.iter().any(Option::is_some) {
                                let words = std::array::from_fn(|k| known[k].or(samples[k]));
                                watch.under_taint("run_all_saved_descriptor_word_sample", || {
                                    super::images::observe_texture_fields_in(words, uses, res.written, store, watch);
                                });
                            }
                        },
                        ResKind::Sampler => {
                            let observe = |words: [Option<u32>; 8]| crate::gpu::native_pass::rres_sampler::observe_native_fields(
                                [words[0], words[1], words[2], words[3]], None, watch);
                            observe(known);
                            if samples.iter().any(Option::is_some) {
                                watch.under_taint("run_all_saved_descriptor_word_sample", || {
                                    observe(std::array::from_fn(|k| known[k].or(samples[k])));
                                });
                            }
                        },
                        _ => {}
                    }
                }
                if OBSERVE && missing_word {
                    let (stage, evidence) = observation.as_mut().expect("run-all evidence");
                    evidence.unevaluated(format!("{stage}_stage_resource:{i}:descriptor_words"));
                    return Ok(());
                }
                if any_gpu {
                    // A descriptor a shader of the frame wrote is never decoded here: the device resolves it before the draw
                    // (`resolve.rs`), and what the CPU needs of it (its spec) comes from the stored pair (`stages`). A store through
                    // it runs: the device writes where the descriptor says, the CPU cannot bound it, and the draw is booked as a
                    // device-ranged writer (`Recorder::write_unbounded`). A Global pointer has no resolver job (it is no V# or T#).
                    if OBSERVE {
                        let (stage, evidence) = observation.as_mut().expect("run-all evidence");
                        if res.kind == ResKind::Buffer && planned.formats & (1 << i.min(63)) != 0
                            && planned.fmt.as_ref().ok().and_then(|fmt| fmt.device_unpack_offset(i)).is_none()
                        {
                            stage_failure(failed(cs_refusal::DESC_GPU_FORMATTED_BUFFER_WRITTEN), format_args!("{stage}:resource:{i}"), evidence);
                        }
                        evidence.unevaluated(format!("{stage}_stage_resource:{i}:device_selected_words"));
                    }
                    match res.kind {
                        ResKind::Image => {
                            specs.push(ResSpec::Sampler);
                            resources.push(Resolved::Image(Tsharp::decode(&[0; 8])));
                            gpu.push(GpuRes { res: i, kind: Kind::Image, words, table: false, written: res.written });
                        }
                        ResKind::Sampler => {
                            specs.push(ResSpec::Sampler);
                            resources.push(Resolved::Sampler([0; 4]));
                            gpu.push(GpuRes { res: i, kind: Kind::Sampler, words, table: false, written: false });
                        }
                        // A buffer a shader wrote the V# of is read by its device address (the dyn_buffers form of the pair): the
                        // device resolves it before the draw, and its spec is the stored pair's (`stages`).
                        ResKind::Buffer => {
                            specs.push(ResSpec::Buffer { format: 0, dst_sel: 0 });
                            resources.push(Resolved::Buffer(Vsharp::decode(&[0; 4])));
                            gpu.push(GpuRes { res: i, kind: Kind::Buffer, words, table: false, written: res.written });
                        }
                        ResKind::ImageTable => unreachable!("an image table is read above"),
                        ResKind::Global => unreachable!("refused above"),
                    }
                    return Ok(());
                }
                match res.kind {
                    ResKind::Buffer => {
                        // (A V# of FORMAT 0 is an unbound resource for the vector memory accesses: no records, `Vsharp::decode_bound`; a scalar
                        // read does not read the format.)
                        let v = if res.scalar { Vsharp::decode(&w) } else { Vsharp::decode_bound(&w) };
                        // A V# whose TYPE is not 0 (RDNA2 ISA 8.1.8, Table 37 "Value == 0 for buffer") or that has a bit set no source lists (word 3 bits 20:19
                        // and 25) gives no access a result by any source (`fmtbuf::v_sharp_fields`). A scalar memory read does not read those fields: "Buffer
                        // constant fields used: base_address, stride, num_records. Other fields are ignored" (ISA 7.2.1), so a scalar read refuses nothing. A
                        // vector access refuses only if it RUNS (covdesc2v2, `fmtbuf::executed_only`): the plan has a resource for every instruction, executed or
                        // not, so the V# is bound undecided and a lane that runs an access through it names the refusal. A vertex attribute (a fetch shader
                        // runs every one of its loads) and a stage that cannot name a lane keep the refusal at decode. Cost: one shift and one mask test per V#.
                        let fields = super::fmtbuf::v_sharp_fields_watched(&v, watch);
                        let v = if res.scalar {
                            v
                        } else {
                            let formatted = planned.formats & (1 << i.min(63)) != 0;
                            let attribute = formatted && planned.fmt.as_ref().map_or(true, |f| f.has_form(i, translate::fmtplan::Form::Attribute));
                            let mubuf_format = planned.fmt.as_ref().is_ok_and(|f| f.texels.iter().any(|t| t.res == i && t.own_format.is_none()));
                            super::fmtbuf::executed_only(&v, fields, !attribute && super::fmtbuf::undecided_nameable(plan), mubuf_format).map_err(failed)?
                        };
                        // The consuming draw checks the span when it binds the buffer.
                        specs.push(compute::buffer_spec(planned.formats & (1 << i.min(63)) != 0, &v));
                        resources.push(Resolved::Buffer(v));
                    }
                    ResKind::Global => unreachable!("global resolved above"),
                    ResKind::Image => {
                        let facts = planned.images.iter().find(|(res, _)| *res == i).map(|(_, facts)| facts);
                        let t = Tsharp::decode(&bound_image_words(w, facts, res.written, res.read));
                        let dim = ImageDim::from_type(t.ty, t.depth).ok_or(failed(image_type_name(t.ty)))?;
                        if OBSERVE {
                            if let Some((_, facts)) = planned.images.iter().find(|(res, _)| *res == i).filter(|(_, facts)| !facts.dims.is_empty()) {
                                let mut view = dim;
                                if !dim_agrees(&mut view, facts) {
                                    return Err(failed("image_type_not_dim"));
                                }
                            }
                        }
                        // `depth` is decided below for the images comparisons sample.
                        specs.push(ResSpec::Image { dim, class: compute::image_num_class(t.format).map_err(failed)?, depth: !OPTIONS.cmp_emulate });
                        resources.push(Resolved::Image(t));
                    }
                    ResKind::Sampler => {
                        specs.push(ResSpec::Sampler);
                        resources.push(Resolved::Sampler([w[0], w[1], w[2], w[3]]));
                    }
                    ResKind::ImageTable => unreachable!("an image table is read above"),
                }
                Ok(())
            })();
            if OBSERVE {
                if let Err(error) = result {
                    let (stage, evidence) = observation.as_mut().expect("run-all evidence");
                    stage_failure(error, format_args!("{stage}:resource:{i}"), evidence);
                    evidence.unevaluated(format!("{stage}_stage_resource:{i}:dependent_binding"));
                }
            } else if let Err(error) = result {
                #[cfg(test)]
                translation_checks::observe(translation_checks::Decision::Resources, false);
                return Err(error);
            }
        }
        #[cfg(test)]
        if !OBSERVE {
            translation_checks::observe(translation_checks::Decision::Resources, true);
        }
        Ok((specs, resources, gpu))
    }

    /// The translation of `code` under `spec`, made once per (program, spec): found by the spec's hash, then by full
    /// comparison.
    fn translation(&mut self, code: &Code, plan: &Arc<Plan>, spec: Spec) -> Result<Arc<Translated>, Refuse> {
        self.translation_with(code, plan, spec, true, &mut lower_checked_stage)
    }

    fn translation_with(&mut self, code: &Code, plan: &Arc<Plan>, spec: Spec, proved: bool,
        lower: &mut impl FnMut(&Code, &Plan, &Spec, bool) -> Result<translate::R<Output>, Refuse>,
    ) -> Result<Arc<Translated>, Refuse> {
        let spec_hash = {
            let mut h = std::collections::hash_map::DefaultHasher::new();
            spec.hash(&mut h);
            h.finish()
        };
        if let Some(found) = self.translations.get(&(code.hash, spec_hash)).and_then(|v| v.iter().find(|t| t.spec == spec)) {
            return Ok(found.clone());
        }
        // The decode normally uses plain bindings. A class-agnostic image table uses the fixed layout, the only form with a
        // slot per entry class. LOD feedback belongs to the stored module. Keep the spec as given for the key.
        let plain = plain_spec(&spec);
        // The guest's cross-lane code on the subgroup size this device gives the stage (`offer_modes::Modes::translate`: its frame and size).
        let out = lower(code, plan, &plain, proved)?.map_err(|e| {
            // A refusal of the formatted-buffer plan keeps its own name (`rdna::translate::fmtplan::refusal`); any other translator
            // error is `translate_failed`, its text noted once for each.
            if let Some(refused) = named_lowering_refusal(&e) {
                return refused;
            }
            static SEEN: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());
            if let Ok(mut seen) = SEEN.lock() {
                if !seen.contains(&e) && seen.len() < 64 {
                    crate::info!("stage translation failed: {e}");
                    seen.push(e);
                }
            }
            failed("translate_failed")
        })?;
        let plan_key = code.hash ^ u64::from(spec.user_sgprs) << 48 ^ u64::from(spec.user_base) << 56;
        let made = Arc::new(translated(&code.insts, out, plan, plan_key, spec_hash, spec));
        self.translations.entry((code.hash, spec_hash)).or_default().push(made.clone());
        Ok(made)
    }

    /// The stage's SGPR data block: the user data, the scalar loads as read, the resource info blocks (their index
    /// range unchecked until the draw places them), the program's address.

    #[inline(always)]
    fn decide_sgpr_source<P: rdna::seal::EvaluationPolicy>(
        input: impl FnOnce() -> Result<Addr, super::guest::Why>, evaluation: &mut rdna::seal::Evaluation<'_, P>,
    ) -> Result<Addr, super::guest::Why> {
        match input() {
            value @ Ok(_) => rdna::decide!(P, evaluation, "binding.sgpr.source.supplied", value),
            value @ Err(_) => rdna::decide!(P, evaluation, "binding.sgpr.source.refused", value),
        }
    }

    #[inline(always)]
    fn check_sgpr_source<P: rdna::seal::EvaluationPolicy>(
        input: impl FnOnce() -> Result<Addr, super::guest::Why>, evaluation: &mut rdna::seal::Evaluation<'_, P>,
    ) -> Result<Addr, super::guest::Why> {
        let result = Self::decide_sgpr_source(input, evaluation);
        rdna::consume_decision!(P, evaluation, "binding.sgpr.source.use", result)
    }

    #[inline(always)]
    fn decide_sgpr_word<P: rdna::seal::EvaluationPolicy>(
        input: impl FnOnce() -> Result<u32, super::guest::Why>, evaluation: &mut rdna::seal::Evaluation<'_, P>,
    ) -> Result<u32, super::guest::Why> {
        match input() {
            value @ Ok(_) => rdna::decide!(P, evaluation, "binding.sgpr.word.supplied", value),
            value @ Err(_) => rdna::decide!(P, evaluation, "binding.sgpr.word.refused", value),
        }
    }

    #[inline(always)]
    fn check_sgpr_word<P: rdna::seal::EvaluationPolicy>(
        input: impl FnOnce() -> Result<u32, super::guest::Why>, evaluation: &mut rdna::seal::Evaluation<'_, P>,
    ) -> Result<u32, super::guest::Why> {
        let result = Self::decide_sgpr_word(input, evaluation);
        rdna::consume_decision!(P, evaluation, "binding.sgpr.word.use", result)
    }

    #[inline(always)]
    fn decide_sgpr_placement<P: rdna::seal::EvaluationPolicy>(
        input: impl FnOnce() -> Result<BufRef, &'static str>, evaluation: &mut rdna::seal::Evaluation<'_, P>,
    ) -> Result<BufRef, &'static str> {
        match input() {
            value @ Ok(_) => rdna::decide!(P, evaluation, "binding.sgpr.device_placement.supplied", value),
            value @ Err(_) => rdna::decide!(P, evaluation, "binding.sgpr.device_placement.refused", value),
        }
    }

    #[inline(always)]
    fn check_sgpr_placement<P: rdna::seal::EvaluationPolicy>(
        input: impl FnOnce() -> Result<BufRef, &'static str>, evaluation: &mut rdna::seal::Evaluation<'_, P>,
    ) -> Result<BufRef, &'static str> {
        let result = Self::decide_sgpr_placement(input, evaluation);
        rdna::consume_decision!(P, evaluation, "binding.sgpr.device_placement.use", result)
    }

    #[inline(always)]
    fn decide_sgpr_address<P: rdna::seal::EvaluationPolicy>(
        input: (u64, u32, u32), evaluation: &mut rdna::seal::Evaluation<'_, P>,
    ) -> Option<(u64, u64)> {
        match input.0.checked_add(u64::from(input.1)).and_then(|start| {
            start.checked_add(4 * u64::from(input.2)).map(|limit| (start, limit))
        }) {
            value @ Some(_) => rdna::decide!(P, evaluation, "binding.sgpr.address.bounded", value),
            None => None,
        }
    }

    #[inline(always)]
    fn check_sgpr_address<P: rdna::seal::EvaluationPolicy>(
        input: (u64, u32, u32), evaluation: &mut rdna::seal::Evaluation<'_, P>,
    ) -> Option<(u64, u64)> {
        let result = Self::decide_sgpr_address(input, evaluation);
        rdna::consume_decision!(P, evaluation, "binding.sgpr.address.use", result)
    }

    #[inline(always)]
    fn decide_sgpr_contents<'a, P: rdna::seal::EvaluationPolicy>(
        input: (&'a dyn super::issue::seam::Arena, GuestRange), evaluation: &mut rdna::seal::Evaluation<'_, P>,
    ) -> Option<&'a str> {
        match input.0.save_hole(input.1) {
            None => rdna::decide!(P, evaluation, "binding.sgpr.device_contents.proved", None),
            value @ Some(_) => rdna::decide!(P, evaluation, "binding.sgpr.device_contents.save_hole", value),
        }
    }

    #[inline(always)]
    fn check_sgpr_contents<'a, P: rdna::seal::EvaluationPolicy>(
        input: (&'a dyn super::issue::seam::Arena, GuestRange), evaluation: &mut rdna::seal::Evaluation<'_, P>,
    ) -> Option<&'a str> {
        let result = Self::decide_sgpr_contents(input, evaluation);
        rdna::consume_decision!(P, evaluation, "binding.sgpr.device_contents.use", result)
    }

    pub(super) fn sgpr_block<const OBSERVE: bool>(guest: &super::guest::GuestReader<'_, OBSERVE, impl Watch>, plan: &Plan, user: &[u32], addr: u64,
        mut observation: Option<(&str, &mut Evidence)>) -> Result<SgprBlock, Refuse> {
        let watch = guest.watch;
        let mut data = Vec::with_capacity((translate::sgpr_data_dwords(plan) as usize).max(translate::SGPR_DATA_USER as usize));
        let mut loads = Vec::new();
        data.extend_from_slice(user);
        data.resize(translate::SGPR_DATA_USER as usize, 0);
        data.resize(translate::sgpr_data_dwords(plan) as usize, 0);
        for (index, (load, out)) in plan.loads.iter().zip(translate::load_offsets(plan)).enumerate() {
            watch.resource(index);
            let result = (|| -> Result<(), Refuse> {
                let source = super::issue::allwhy::what_if::wifrange::seal_range!(watch, "binding.sgpr.source", index, || guest.chain_ptr(&load.ptr, user, addr), Self::check_sgpr_source);
                #[cfg(test)]
                {
                    descriptor_branch!(SgprSource, source.is_ok());
                    if !matches!(source, Ok(Addr::Gpu(_))) {
                        descriptor_branch!(SgprAddress, source.is_ok());
                    }
                }
                if watch.enabled() {
                    let proof = watch.predicate("GuestReader::chain_ptr");
                    proof.assumed(R::SgprSource, 0, source.is_ok(), "the_stage_uses_this_scalar_load",
                        source.as_ref().err().and_then(|why| why.addr), source.as_ref().err().map(|why| why.verdict));
                }
                if watch.enabled() && let Err(why) = &source {
                    if why.verdict == cs_refusal::POINTER_HIGH_BITS {
                        watch.predicate("GuestReader::ptr_addr")
                            .record(R::SgprAddress, 2, RangeOutcome::Exact(false), why.addr, Some(why.verdict));
                    }
                    super::ranges::observe_guest_range(None, Some(u64::from(load.offset) + 4 * u64::from(load.dwords)), watch);
                }
                let base = match source.map_err(refused)? {
                    Addr::Known(base) => base,
                    // The pointer itself is a word a shader wrote: the device follows the chain and copies the data (as a dispatch's
                    // load does). An address it cannot map is the kernel's `desc_gpu_unmapped`, a hole after the fence, with the
                    // data words zero.
                    Addr::Gpu(chain) => {
                        watch.route(R::SgprDevice, true, "sgpr_load_pointer_chain");
                        if watch.enabled() {
                            super::ranges::observe_guest_range(None, Some(u64::from(load.offset) + 4 * u64::from(load.dwords)), watch);
                            for word in 0..load.dwords {
                                watch.predicate("NativeStages::sgpr_block").unknown_payload(R::SgprWord, word as u8, None);
                            }
                        }
                        loads.push(Job::load(Src::Chain(chain), load.offset, out, load.dwords));
                        return Ok(());
                    }
                };
                let span = super::issue::allwhy::what_if::wifrange::seal_range!(watch, "binding.sgpr.address", index, (base, load.offset, load.dwords), Self::check_sgpr_address);
                if watch.enabled() {
                    let watch = watch.predicate("NativeStages::sgpr_block::load_span");
                    // pointer_decode supplies a 48-bit base. Both addends are bounded u32
                    // fields, so neither checked u64 addition can overflow in that domain.
                    watch.record(R::SgprAddress, 2, RangeOutcome::UnsignedWindow {
                        lo: 0, hi: super::ranges::GUEST_END - 1, max: super::ranges::GUEST_END - 1,
                    }, Some(base), None);
                    let start = base.checked_add(u64::from(load.offset));
                    watch.record(R::SgprAddress, 0, RangeOutcome::Exact(start.is_some()), start, Some(super::resolve::refusal::LOAD_ADDRESS_UNPROVEN));
                    watch.record(R::SgprAddress, 1, RangeOutcome::Exact(span.is_some()), span.map(|(_, limit)| limit), Some(super::resolve::refusal::LOAD_ADDRESS_UNPROVEN));
                }
                let (base, limit) = span.ok_or(failed(super::resolve::refusal::LOAD_ADDRESS_UNPROVEN))?;
                let mut at = base;
                while at < limit {
                    let start = at;
                    let dword = out + ((start - base) / 4) as u32;
                    let word = super::issue::allwhy::what_if::wifrange::seal_range!(watch, "binding.sgpr.word", (dword - out) as usize, || guest.word(at), Self::check_sgpr_word);
                    #[cfg(test)]
                    descriptor_branch!(SgprWord, word.is_ok());
                    if watch.enabled() {
                        let words = watch.predicate("GuestReader::word");
                        let part = (dword - out) as u8;
                        match &word {
                            Ok(value) => words.record(R::SgprWord, part, RangeOutcome::Exact(true), Some((*value).into()), None),
                            Err(why) => {
                                words.record(R::SgprWord, part, RangeOutcome::Exact(false), why.addr, Some(why.verdict));
                                words.unknown_payload(R::SgprWord, part, why.addr);
                                if let Some((value, reason)) = stage_word_sample(guest, why, |g| g.word(at)) {
                                    watch.under_taint(reason, || {
                                        words.record(R::SgprWord, part, RangeOutcome::Exact(true), Some(u64::from(value)), None);
                                    });
                                }
                            }
                        }
                    }
                    match word {
                        Ok(word) => {
                            data[dword as usize] = word;
                            at += 4;
                        }
                        Err(why) if why.verdict == cs_refusal::DESC_GPU_WRITTEN_LOAD && guest.gpu_written(at, 4) => {
                            at += 4;
                            while at < limit && guest.gpu_written(at, 4) {
                                at += 4;
                            }
                            let range = GuestRange { base: start, len: at - start };
                            // The draw checks this range's device address and skipped writers before issuing the copy.
                            let placement = super::issue::allwhy::what_if::wifrange::seal_range!(watch, "binding.sgpr.device_placement", index, || guest.arena.locate(range), Self::check_sgpr_placement);
                            #[cfg(test)]
                            descriptor_branch!(SgprPlacement, placement.is_ok());
                            watch.predicate("Arena::locate").assumed(R::SgprPlacement, 0, placement.is_ok(),
                                "ordered_device_source_selected", Some(range.base), placement.as_ref().err().copied());
                            if watch.surveys_operands() {
                                watch.route(R::SgprDevice, true, "sgpr_known_device_copy_span");
                                for word in ((start - base) / 4 + 1)..((at - base) / 4) {
                                    watch.predicate("NativeStages::sgpr_block")
                                        .unknown_payload(R::SgprWord, word as u8, Some(base + 4 * word));
                                }
                                let hole = guest.arena.save_hole(range);
                                #[cfg(test)]
                                if placement.is_ok() { descriptor_branch!(SgprContents, hole.is_none()); }
                                watch.predicate("Arena::save_hole").assumed(R::SgprContents, 0, hole.is_none(), "ordered_device_source_selected", Some(range.base), hole.map(not_proven_detail));
                                if placement.is_err() || hole.is_some() { continue; }
                            }
                            placement.map_err(failed)?;
                            if let Some(kind) = super::issue::allwhy::what_if::wifrange::seal_range!(watch, "binding.sgpr.device_contents", index, (guest.arena, range), Self::check_sgpr_contents) {
                                if watch.surveys_operands() { continue; }
                                return Err(failed(not_proven_detail(kind)));
                            }
                            guest.note_read(range);
                            loads.push(Job::load(Src::Chain(Chain { base: start, ops: Vec::new() }), 0, dword, (range.len / 4) as u32));
                        }
                        Err(_) if watch.surveys_operands() => at += 4,
                        Err(why) => return Err(refused(why)),
                    }
                }
                Ok(())
            })();
            if OBSERVE {
                if let Err(error) = result {
                    let (stage, evidence) = observation.as_mut().expect("run-all evidence");
                    stage_failure(error, format_args!("{stage}:scalar_load:{index}"), evidence);
                }
            } else {
                result?;
            }
        }
        let cb = translate::code_base_offset(plan) as usize;
        data[cb] = addr as u32;
        data[cb + 1] = (addr >> 32) as u32;
        let ri = translate::res_info_offset(plan) as usize;
        for k in 0..plan.resources.len() {
            data[ri + translate::RES_INFO_DWORDS as usize * k + 3] = u32::MAX;
        }
        Ok(SgprBlock { words: data, loads })
    }

    /// The stage as the whole-game set holds it: each formatted buffer converted by the card's own units (`FORMAT_NATIVE`) and each
    /// unfiltered image of the class its bound T# names (`NumClass::Any`). None when the stage is already in that form. Err: an
    /// image whose T# TYPE is not the dimension the code names (the MIMG DIM, `translate::dims_of_mimg`) is `image_type_not_dim`.
    ///
    /// Per draw: one lookup by the stage's translation key; the form is made, translated and kept once per distinct spec.
    fn rt_stage(&mut self, stage: &NativeStage) -> Result<Option<KeyStage>, &'static str> {
        let made = match self.rt_forms.get(&stage.tr.key) {
            Some(found) => found.clone(),
            None => {
                let made = self.rt_form(stage);
                self.rt_forms.insert(stage.tr.key, made.clone());
                made
            }
        };
        Ok(made?.map(|tr| KeyStage { code: stage.code.clone(), tr }))
    }

    fn rt_form(&mut self, stage: &NativeStage) -> Result<Option<Arc<Translated>>, &'static str> {
        let mut spec = stage.tr.spec.clone();
        let mut changed = false;
        for r in spec.resources.iter_mut() {
            if let ResSpec::Buffer { format, .. } = *r {
                // (A native spec's formatted buffers are the card's own units already, `FORMAT_NATIVE`.)
                if format != 0 && format != translate::FORMAT_NATIVE {
                    *r = ResSpec::Buffer { format: translate::FORMAT_NATIVE, dst_sel: 0 };
                    changed = true;
                }
            }
        }
        if spec.resources.iter().any(|r| matches!(r, ResSpec::Image { .. })) {
            let planned = self.plan(&stage.code, spec.user_sgprs, spec.user_base).map_err(|r| r.name)?;
            for (i, facts) in &planned.images {
                let Some(ResSpec::Image { dim, class, .. }) = spec.resources.get_mut(*i) else { continue };
                if facts.dims.is_empty() {
                    continue;
                }
                let before = *dim;
                form_agrees(dim, facts)?;
                changed |= *dim != before;
                if facts.class_agnostic() && *class != NumClass::Any {
                    *class = NumClass::Any;
                    changed = true;
                }
            }
            for (i, facts) in &planned.table_images {
                let form = table_form(facts)?;
                changed |= spec.resources[*i] != form;
                if matches!(form, ResSpec::Image { class: NumClass::Any, .. }) {
                    changed |= !spec.bindless;
                    spec.bindless = true;
                }
                spec.resources[*i] = form;
            }
        }
        if !changed {
            return Ok(None);
        }
        let planned = self.plan(&stage.code, spec.user_sgprs, spec.user_base).map_err(|r| r.name)?;
        let tr = self.translation(&stage.code, &planned.plan, spec).map_err(|r| r.name)?;
        Ok(Some(tr))
    }

    /// The whole-game set's key of the pair (`Origin::GameFile`): each formatted buffer of its stages converted by the card's own units (`FORMAT_NATIVE`),
    /// each unfiltered image of the class its T# names (`rt_stage`); a stage with none of these is keyed as it is.
    #[allow(clippy::too_many_arguments)]
    fn rt_key(
        &mut self, push_fits: PushFits, regs: &Regs, vs: &NativeStage, ps: Option<&NativeStage>, vs_header: Option<(u64, u8)>,
        ps_header: Option<(u64, u8)>, headers: &GraphicsHeaders, slot: Option<u8>,
    ) -> Option<Result<u64, &'static str>> {
        let whole = |stage: &NativeStage| KeyStage { code: stage.code.clone(), tr: stage.tr.clone() };
        let vs_key = match self.rt_stage(vs) { Ok(s) => s.unwrap_or_else(|| whole(vs)), Err(name) => return Some(Err(name)) };
        let ps_key = match ps.map(|p| self.rt_stage(p).map(|s| s.unwrap_or_else(|| whole(p)))).transpose() { Ok(s) => s, Err(name) => return Some(Err(name)) };
        Some(self.book.shared_key_from(headers, push_fits, regs, &vs_key, ps_key.as_ref().map(|p| p as &dyn StageView), vs_header, ps_header, slot, true))
    }

    /// The start-instance form of the vertex stage (an indirect draw's): the same stage with user SGPR `slot` taking
    /// the start instance.
    fn indirect_vertex(&mut self, regs: &Regs, mem: &StageMem<'_>, addr: u64, slot: u8) -> Result<NativeStage, Refuse> {
        let ps_addr = program_addr(sh(regs, PS_PGM_LO), sh(regs, PS_PGM_HI));
        self.stages(regs, mem, addr, ps_addr, Some(slot), ()).map(|(vs, _)| vs)
    }

    fn capture_graphics_stage(
        &mut self, mem: &StageMem<'_>, program: u64, selection: Option<super::reader::GraphicsSelection>, pixel: bool,
    ) -> Result<GraphicsRegistration, &'static str> {
        use crate::hle::libs::agc;
        let lookup = self.registry.lookup(program);
        let selection = selection.filter(|selection| selection.program == program);
        let (object, record) = match lookup {
            Lookup::Registered { number, .. } => {
                let reached = selection.ok_or("shader_registration_unseen")?;
                reached.require_registration(super::reader::ShaderRegistration { address: program, number })?;
                let captured = agc::graphics_registration(program, number)?.stage;
                let kind = captured.kind;
                let header = captured.object;
                if captured.program != program || !(if pixel { kind == 1 } else { matches!(kind, 2 | 6) }) {
                    return Err(refusal::SHADER_HEADER_PROGRAM_DIFFERS);
                }
                let mut read = |address, out: &mut [u8]| mem.arena.read(GuestRange { base: address, len: out.len() as u64 }, out).ok();
                let instance = instance_of_header(header, kind, &|address| {
                    let mut data = [0; 4];
                    mem.arena.read(GuestRange { base: address, len: 4 }, &mut data).ok()?;
                    Some(u32::from_le_bytes(data))
                });
                let slot_check = super::census::instance_slot_with(header, &mut read);
                (StageObject::Found { header, kind, instance, slot_check }, Some(Ok(captured.header)))
            }
            Lookup::Absent if selection.is_none_or(|selection| selection.registration.is_none()) => (StageObject::Absent, None),
            Lookup::Refused(why) => return Err(why),
            _ => return Err(cs_refusal::PGM_REGISTRATION_MOVED),
        };
        let code = self.program(mem, program).map_err(|refusal| refusal.name)?;
        if self.registry.lookup(program) != lookup {
            return Err(cs_refusal::PGM_REGISTRATION_MOVED);
        }
        Ok(GraphicsRegistration { program, lookup, code, object, record })
    }

    /// Prepares the draw's stages (`Stages::prepare`), with the cause of a refusal in `last_error`.
    pub fn prepare_stages(&mut self, regs: &Regs, mem: &StageMem<'_>) -> Result<(StagePair, Option<NativeStage>, Option<NativeStage>), &'static str> {
        self.prepare_stages_with(regs, mem, (), lower_checked_stage)
    }

    /// Use the original draw's registration snapshots, including when issue is retried later.
    /// `regs` and `mem` must also belong to that original command.
    pub(crate) fn prepare_ordered_stages(&mut self, regs: &Regs, mem: &StageMem<'_>, graphics: &GraphicsRegistrations)
        -> Result<(StagePair, Option<NativeStage>, Option<NativeStage>), &'static str>
    {
        if let Err(name) = graphics.validate(regs) {
            self.last_error = Some(name);
            self.last_addr = None;
            self.stand_now.clear();
            return Err(name);
        }
        self.ordered_graphics = Some(graphics.clone());
        let result = self.prepare_stages(regs, mem);
        self.ordered_graphics = None;
        result
    }

    fn prepare_stages_with(&mut self, regs: &Regs, mem: &StageMem<'_>, watch: impl Watch,
        lower: impl FnMut(&Code, &Plan, &Spec, bool) -> Result<translate::R<Output>, Refuse>,
    ) -> Result<(StagePair, Option<NativeStage>, Option<NativeStage>), &'static str> {
        let made = self.prepare_stages_in(regs, mem, watch, lower);
        // What one prepare proved of the program's bytes is not the next draw's: its own read asks the arena's stamps again.
        self.proven_now = None;
        made
    }

    fn prepare_stages_in(&mut self, regs: &Regs, mem: &StageMem<'_>, watch: impl Watch,
        mut lower: impl FnMut(&Code, &Plan, &Spec, bool) -> Result<translate::R<Output>, Refuse>,
    ) -> Result<(StagePair, Option<NativeStage>, Option<NativeStage>), &'static str> {
        self.last_error = None;
        self.last_addr = None;
        self.stand_now.clear();
        let (vs_addr, ps_addr) = stage_prepare::addresses(regs);
        let registration_epoch = self.ordered_graphics.is_none().then(|| self.registry.epoch());
        let (Registered { instance, header: vs_header, slot_check }, Registered { header: ps_header, .. }) =
            stage_prepare::register_pair(vs_addr, ps_addr, |kind, addr| {
                let Some(graphics) = &self.ordered_graphics else { return register(&*self.objects, addr) };
                let registration = if kind == StageKind::Vertex { Some(&graphics.vertex) } else { graphics.pixel.as_ref() };
                register_with(addr, |_| {
                    let object = registration.ok_or(refusal::SHADER_HEADER_UNREAD)?.object;
                    outcome_seal::adopt_object(&mut rdna::seal::Evaluation::off(), object)
                })
            })?;
        // A domain program has no start-instance form (a tessellation draw's instances are drawn in one pass).
        let instance = if self.tess_domain { Instance::NoSlot } else { instance };
        // A keyed vertex stage with no object beside its code (the executable's built-in programs) takes the object the game's own data
        // places for that code (`placed_vertex`): its record keys the pair, and the start-instance slot it names is the stage's one form, as
        // the whole-game set builds it (`wholeset::Entry::of`). The object then proves the instance, as a header beside the code would.
        let (mut placed_vs, mut placed_refusal, mut placed_hash) = (None, None, None);
        let registered_instance = instance;
        let mut instance = if self.shared_keys && vs_header.is_none() && vs_addr != 0 {
            let placement = match self.program(mem, vs_addr) {
                Ok(code) => {
                    placed_hash = Some(code.hash);
                    let placement = self.placed_vertex(vs_addr, code.hash);
                    // This read is the one the stage below takes (and the start-instance form's): one verdict for the draw.
                    self.proven_now = Some((vs_addr, code));
                    placement
                }
                // Code that cannot be read places nothing: the stage decode below names it.
                Err(_) => Ok(None),
            };
            match placement {
                Ok(Some((header, Some(slot)))) => {
                    placed_vs = Some(header);
                    Instance::Slot(slot)
                }
                Ok(Some((header, None))) => {
                    placed_vs = Some(header);
                    Instance::NoSlot
                }
                Ok(None) => instance,
                Err(name) => {
                    placed_refusal = Some(name);
                    instance
                }
            }
        } else {
            instance
        };
        let fail = |this: &mut Self, r: Refuse| {
            this.last_error = Some(r.detail);
            this.last_addr = r.addr;
            r.name
        };
        // A vertex stage whose object names a start-instance slot is always the base-instance form (the one form).
        let one_slot = match instance {
            Instance::Slot(slot) => Some(slot),
            _ => None,
        };
        let (vs, ps) = self.stages_with(regs, mem, vs_addr, ps_addr, one_slot, watch, &mut lower).map_err(|r| fail(self, r))?;
        stage_prepare::note_pair((vs_addr, vs.code.hash), ps.as_ref().map(|pixel| (ps_addr, pixel.code.hash)), |_, (addr, hash), _| {
            if let Some(graphics) = &self.ordered_graphics {
                self.book.note_registered_code(addr, hash, graphics.program(addr).map(|stage| stage.lookup))
            } else {
                self.book.note_program(addr, hash, self.code.get(&addr))
            }
        })?;
        let mut key_rt = None;
        let mut key_rt_indirect = None;
        // A stage with no object beside its code (the executable's built-in programs) is keyed, with the presence word, by the object the
        // game's own data places for that code, as the whole-game set builds its pair (`wholeset::GameSet::add_eboot`). The vertex stage's
        // placement was taken before it was prepared (its form); the code it was taken for is the code prepared (the same read).
        let (key_vs_header, mut key_ps_header) = (vs_header.or(placed_vs), ps_header);
        // Code that changed between the placement and the preparation is not the placed program: its key is refused, and the draw keeps
        // only what its own registration proved of the instance.
        if placed_vs.is_some() && placed_hash != Some(vs.code.hash) {
            placed_refusal = Some(refusal::SHADER_HEADER_PROGRAM_DIFFERS);
            instance = registered_instance;
        }
        if self.shared_keys {
            if let (None, Some(pixel)) = (ps_header, ps.as_ref()) {
                match self.placed_header(ps_addr, pixel.code.hash, PS_PROGRAM_LO, 1) {
                    Ok(found) => key_ps_header = found,
                    Err(name) => placed_refusal = placed_refusal.or(Some(name)),
                }
            }
        }
        let mut headers = self.book.snapshot_from(&*self.objects,
            if (self.shared_keys || ps.is_some()) && (self.ordered_graphics.is_none() || vs_header.is_none()) { key_vs_header } else { None },
            key_ps_header.filter(|_| ps.is_some() && (self.ordered_graphics.is_none() || ps_header.is_none())), vs_header.is_none(), ps_header.is_none());
        if let Some(graphics) = &self.ordered_graphics {
            if vs_header.is_some() && (self.shared_keys || ps.is_some()) {
                headers.vertex = self.book.ordered_header(&graphics.vertex, NGG_PROGRAM_LO);
            }
            if ps_header.is_some() && ps.is_some() {
                headers.pixel = graphics.pixel.as_ref().and_then(|p| self.book.ordered_header(p, PS_PROGRAM_LO));
            }
        }
        if registration_epoch.is_some_and(|epoch| self.registry.epoch() != epoch)
            && [(vs_addr, true), (ps_addr, ps.is_some())].into_iter().any(|(addr, used)| {
                used && self.code.get(&addr).is_some_and(|read| read.lookup != self.registry.lookup(addr))
            })
        {
            return Err(cs_refusal::PGM_REGISTRATION_MOVED);
        }
        let (key, key_indirect) = if let (true, Some(name)) = (self.shared_keys, placed_refusal) {
            (Some(Err(name)), matches!(instance, Instance::Slot(_)).then_some(Err(name)))
        } else if self.shared_keys {
            let (vs_header, ps_header) = (key_vs_header, key_ps_header);
            let ps_view = ps.as_ref().map(|p| p as &dyn StageView);
            let plain = self.book.shared_key_from(&headers, push_fits, regs, &vs, ps_view, vs_header, ps_header, one_slot, false);
            // An indirect draw asks for the base-instance form of the vertex stage (the slot its header names).
            let indirect = match instance {
                Instance::Slot(_) if one_slot.is_some() => Some(plain.clone()),
                Instance::Slot(slot) => Some(match self.indirect_vertex(regs, mem, vs_addr, slot) {
                    Ok(based) => self.book.shared_key_from(&headers, push_fits, regs, &based, ps_view, vs_header, ps_header, Some(slot), false),
                    Err(r) => {
                        self.last_error = Some(r.detail);
                        Err(refusal::STAGE_PREPARE_FAILED)
                    }
                }),
                Instance::NoSlot | Instance::Unread => None,
            };
            if WHOLE_RT.load(std::sync::atomic::Ordering::Relaxed) {
                key_rt = self.rt_key(push_fits, regs, &vs, ps.as_ref(), vs_header, ps_header, &headers, None);
                if let Instance::Slot(slot) = instance {
                    if let Ok(based) = self.indirect_vertex(regs, mem, vs_addr, slot) {
                        key_rt_indirect = self.rt_key(push_fits, regs, &based, ps.as_ref(), vs_header, ps_header, &headers, Some(slot));
                    }
                }
            }
            (Some(plain), indirect)
        } else {
            (None, None)
        };
        // The presence word is the one the keyed program's interface is made from (a placed object's semantic words included).
        let presence = if ps.is_some() { self.book.presence_from(&headers) } else { u32::MAX };
        let mut pair = StagePair { vertex: vs.io(), pixel: ps.as_ref().map(NativeStage::io), instance, header: vs_header.map(|h| h.0), slot_check, key, key_indirect, key_rt, key_rt_indirect, deferred: None, presence, pixel_off: None, copy: false };
        // The border colour table entries of the stages' type 3 S# (`bordertable.rs`): read per draw, only for a stage that has one; the ranges read join
        // the stage's reads, which the draw checks against skipped writers like every descriptor word.
        let (tables, reads) = super::bordertable::read_tables(regs, mem.arena, mem.sub, &vs.resources, super::bordertable::Table::Graphics);
        pair.vertex.border_tables = tables;
        pair.vertex.reads.extend(reads);
        if let (Some(io), Some(stage)) = (pair.pixel.as_mut(), ps.as_ref()) {
            let (tables, reads) = super::bordertable::read_tables(regs, mem.arena, mem.sub, &stage.resources, super::bordertable::Table::Graphics);
            io.border_tables = tables;
            io.reads.extend(reads);
        }
        Ok((pair, Some(vs), ps))
    }
}

#[cfg(test)]
impl<C: Census> NativeStages<C> {
    /// The pixel stage's plan and descriptor facts through the native operand provider, which carries the
    /// range decisions (`binding.plan` and the resource rows). The descriptor witnesses drive it under a
    /// capture that is not a native replay and with only the program, user count and user data set, so the
    /// decisions run with the inputs of the research survey.
    pub(super) fn prepare_pixel_with_range_decisions(&mut self, regs: &Regs, mem: &StageMem<'_>,
        unrun: Option<super::issue::seam::BookRef<'_>>, capture: &super::issue::allwhy::what_if::wifrange::Capture<'_>,
    ) -> Result<(), Refuse> {
        use stage_prepare::Operands as _;
        let addr = pixel_addr(regs);
        let (_, lookup) = self.inspect_object(addr).ok_or_else(|| failed("stage_program_registration_unproved"))?;
        let code = self.observe_program(mem, addr, lookup).map_err(failed)?;
        let mut lower = lower_checked_stage;
        let mut ops = stage_prepare::Native::new(self, capture, &mut lower);
        let mut spec = common_spec_of(&DeviceFacts::default(), StageKind::Fragment);
        spec.user_sgprs = user_count(sh(regs, PS_RSRC2));
        spec.user_base = 0;
        let planned = ops.plan(&code, &spec);
        // The research survey states the plan's evaluation mode; a native replay's plan is sealed instead.
        capture.assumed(R::ResourcePlan, 0, planned.is_ok(), "stage_program_and_user_sgpr_count_are_proven",
            Some(u64::from(spec.user_sgprs)), planned.as_ref().err().map(|refuse| refuse.name));
        let planned = planned?;
        let user = stage_user(regs, PS_USER_DATA, spec.user_sgprs);
        let facts = ops.facts(regs, mem, &code, &planned, &user, addr, &spec).map(|_| ());
        // The run-all observation reads the same descriptors again, sampling the words it cannot prove.
        let guest = super::guest::GuestReader::<true, _> {
            arena: mem.arena, stale: &Default::default(), unrun, blanket: false, log: None, sub: mem.sub, lax: None, watch: capture,
        };
        let mut evidence = Evidence::default();
        let _ = self.resolve(&guest, &planned, user, addr, &mut (), &mut Vec::new(), Some(("pixel", &mut evidence)),
            Some((mem.images, &super::images::fetches(&code.insts, &planned.plan))));
        facts
    }
}

#[cfg(test)]
pub(super) fn descriptor_witness_regs(program: u64, user: &[u32]) -> Regs {
    use super::regs::Space::Sh;
    let mut regs = Regs::new();
    for (reg, word) in [
        (PS_PGM_LO, (program >> 8) as u32),
        (PS_PGM_LO + 1, (program >> 40) as u32),
        (PS_RSRC2, (user.len() as u32) << 1),
    ] {
        regs.set(Sh, reg, word);
    }
    for (i, &word) in user.iter().enumerate() {
        regs.set(Sh, PS_USER_DATA + i as u32, word);
    }
    regs
}

impl<C: Census> Stages for NativeStages<C> {
    fn what_if_stages(&self, at: compute::At, regs: &Regs, mem: &StageMem<'_>, instance_table: bool, unrun: Option<super::issue::seam::BookRef<'_>>, scope: &mut super::issue::allwhy::what_if::Scope) {
        wiftrans::stages(self, at, regs, mem, instance_table, unrun, scope);
    }

    fn take_table_census(&mut self) -> Option<compute::TableExtentCounts> { self.table_census.take() }
    fn take_census_rows(&mut self) -> CensusRows { C::take(&mut self.census) }

    fn observe_binding_ranges(&self, regs: &Regs, mem: &StageMem<'_>, unrun: Option<super::issue::seam::BookRef<'_>>, capture: &super::issue::allwhy::what_if::wifrange::Capture<'_>) {
        stage_prepare::study_binding_ranges(self, regs, mem, unrun, capture);
    }

    fn prepare(&mut self, regs: &Regs, mem: &StageMem<'_>) -> Result<StagePair, &'static str> {
        self.prepare_stages(regs, mem).map(|(pair, ..)| pair)
    }

    fn prepare_selected(
        &mut self, regs: &Regs, mem: &StageMem<'_>, selections: &super::reader::GraphicsSelections, cover: bool,
    ) -> Result<StagePair, &'static str> {
        use super::reader::GraphicsStage;
        let (vs, ps) = stage_prepare::addresses(regs);
        let mut capture = |program, stage, pixel| {
            self.capture_graphics_stage(mem, program, selections[stage as usize], pixel)
        };
        let graphics = GraphicsRegistrations {
            vertex: capture(vs, GraphicsStage::Vertex, false)?,
            pixel: (ps != 0).then(|| capture(ps, GraphicsStage::Pixel, true)).transpose()?,
        };
        let (mut pair, vs, ps) = self.prepare_ordered_stages(regs, mem, &graphics)?;
        if cover && self.stand_now.is_empty() && let Some(vs) = vs.as_ref() {
            self.attachment_cover.get_or_insert_with(Box::default).attach(&mut pair, vs, ps.as_ref());
        }
        Ok(pair)
    }

    fn prepare_tess(&mut self, regs: &Regs, mem: &StageMem<'_>, form: &super::draw::tess_form::TessForm, max_invocations: u32) -> Result<(StagePair, HullStage), &'static str> {
        self.prepare_tess_stages(regs, mem, form, max_invocations)
    }

    fn color_opening_cover(&mut self, pair: &StagePair) -> Option<(StageCover, StageCover)> {
        let pixel = pair.pixel.as_ref()?;
        let (vs, ps) = (pair.vertex.form.as_ref()?, pixel.form.as_ref()?);
        if !self.stand_now.is_empty() || pair.deferred.is_some() || pair.copy || pair.pixel_off.is_some()
            || vs.tr.spec.stage != StageKind::Vertex || ps.tr.spec.stage != StageKind::Fragment
            || vs.code.hash != pair.vertex.code_hash || ps.code.hash != pixel.code_hash
        {
            return None;
        }
        let cache = self.attachment_cover.get_or_insert_with(Box::default);
        let export = cache.pixel_cover(&ps.code);
        if !matches!(export, StageCover::Pixel(Ok(_))) {
            return Some((StageCover::Deferred, export));
        }
        Some((cache.vertex_cover(&vs.code, &vs.tr.spec), export))
    }

    fn prepare_depth_cover(&mut self, regs: &Regs, mem: &StageMem<'_>) -> Result<StagePair, &'static str> {
        let (mut pair, vs, ps) = self.prepare_stages(regs, mem)?;
        if self.stand_now.is_empty() && let Some(vs) = vs.as_ref() {
            self.attachment_cover.get_or_insert_with(Box::default).attach(&mut pair, vs, ps.as_ref());
        }
        Ok(pair)
    }

    fn prepare_what_if(&mut self, regs: &Regs, mem: &StageMem<'_>, depth_cover: bool,
        visit: &mut super::issue::allwhy::what_if::wifdraw::Visit<'_>,
        translation_stop: &mut Option<super::issue::allwhy::what_if::translation_seal::Refused>,
        capture: Option<&super::issue::allwhy::what_if::wifrange::Capture<'_>>,
    ) -> Result<StagePair, &'static str> {
        use super::issue::allwhy::what_if::translation_seal;

        let lower = |code: &Code, plan: &Plan, spec: &Spec, proved: bool| {
            if !proved {
                let result = lower_checked_stage(code, plan, spec, proved);
                if !matches!(&result, Ok(Ok(_))) {
                    *translation_stop = Some(translation_seal::Refused::unproved(code.hash, spec.stage));
                }
                return result;
            }
            let candidate = translation_seal::lower(visit.scope.sealed_capture, visit.at,
                code.hash, &code.insts, plan, spec, "draw stage preparation");
            let (result, refusal) = candidate.into_stage_result(|out| accept_stage_translation(out, plan, spec));
            *translation_stop = refusal;
            result
        };
        let (mut pair, vs, ps) = match capture {
            Some(capture) => self.prepare_stages_with(regs, mem, capture, lower),
            None => self.prepare_stages_with(regs, mem, (), lower),
        }?;
        if depth_cover && self.stand_now.is_empty() && let Some(vs) = vs.as_ref() {
            self.attachment_cover.get_or_insert_with(Box::default).attach(&mut pair, vs, ps.as_ref());
        }
        Ok(pair)
    }

    fn prepare_range_replay(
        &mut self, regs: &Regs, mem: &StageMem<'_>, cover: bool,
        capture: &super::issue::allwhy::what_if::wifrange::Capture<'_>,
    ) -> Result<StagePair, &'static str> {
        let (mut pair, vs, ps) = self.prepare_stages_with(regs, mem, capture, lower_checked_stage)?;
        if cover && self.stand_now.is_empty() && let Some(vs) = vs.as_ref() {
            self.attachment_cover.get_or_insert_with(Box::default).attach(&mut pair, vs, ps.as_ref());
        }
        Ok(pair)
    }

    fn last_refusal(&self) -> Option<&'static str> {
        self.last_error
    }

    fn set_run_all(&mut self, on: bool) {
        self.run_all = on;
    }

    fn stand_ins(&self) -> Vec<StandIn> {
        self.stand_now.clone()
    }

    fn code_only(&mut self, regs: &Regs, mem: &StageMem<'_>) -> Result<Vec<CodeStore>, CodeRefusal> {
        let vs_addr = program_addr(sh(regs, ES_PGM_LO), sh(regs, ES_PGM_HI));
        let ps_addr = program_addr(sh(regs, PS_PGM_LO), sh(regs, PS_PGM_HI));
        // The vertex stage's user data and counts as `vertex_spec` and `pixel_spec` take them.
        let mut stages = vec![(ProgramStage::Vertex, vs_addr, user_count(sh(regs, GS_RSRC2)), NGG_USER_BASE, GS_USER_DATA)];
        if ps_addr != 0 {
            stages.push((ProgramStage::Pixel, ps_addr, user_count(sh(regs, PS_RSRC2)), 0, PS_USER_DATA));
        }
        let mut stores = Vec::new();
        for (stage, addr, user_sgprs, user_base, user_data) in stages {
            // The refusal of a program the arena could not supply names its range: what the read already held.
            let code = self.program(mem, addr).map_err(|r| CodeRefusal {
                refusal: r.detail,
                missing: self.code.get(&addr).and_then(|read| read.missing).map(|len| MissingProgram { stage, base: addr, len }),
            })?;
            // Code that jumps or calls through a register, or branches out of what was read, runs code not read here:
            // what that code writes is not known.
            if !closed_prefix(&code.insts) {
                return Err(CodeRefusal::from("stage_code_leaves"));
            }
            if let Some(why) = rdna::analysis::unbounded_store(&code.insts) {
                return Err(CodeRefusal::from(why));
            }
            if !rdna::analysis::has_store(&code.insts) {
                continue;
            }
            let planned = self.plan(&code, user_sgprs, user_base).map_err(|r| CodeRefusal::from(r.detail))?;
            let mut words = [0u32; 32];
            let user = stage_user_words(regs, user_data, user_sgprs, &planned.plan, &mut words);
            for res in planned.plan.resources.iter().filter(|r| r.written) {
                stores.push(CodeStore { kind: res.kind, proven_extent: res.proven_extent, proven_index: res.proven_index, dwords: res.dwords.clone(), user: user.to_vec(), code_base: addr });
            }
        }
        Ok(stores)
    }

    fn stores_nothing(&mut self, regs: &Regs, mem: &StageMem<'_>) -> bool {
        let vs_addr = program_addr(sh(regs, ES_PGM_LO), sh(regs, ES_PGM_HI));
        let ps_addr = program_addr(sh(regs, PS_PGM_LO), sh(regs, PS_PGM_HI));
        for (k, addr) in [vs_addr, ps_addr].into_iter().enumerate() {
            // (A draw with no pixel stage has none to read.)
            if k == 1 && addr == 0 {
                continue;
            }
            let Ok(code) = self.program(mem, addr) else { return false };
            let hash = code.hash;
            let free = *self.store_free.entry(hash).or_insert_with(|| {
                // The same three facts `code_only` states for a stage it leaves out of its answer.
                closed_prefix(&code.insts) && rdna::analysis::unbounded_store(&code.insts).is_none() && !rdna::analysis::has_store(&code.insts)
            });
            if !free {
                return false;
            }
        }
        true
    }

    fn begin_frame(&mut self) {
        self.book.begin_frame();
        self.code.clear();
        self.memo.clear();
        // A plan that failed was judged on the memory of its frame: the next frame judges its own.
        self.plans.retain(|_, p| p.is_ok());
    }
}

fn sh(regs: &Regs, i: u32) -> u32 {
    regs.sh.get(i as usize).copied().unwrap_or(0)
}

/// The stage refusal of a module the device does not offer something for (`Offer::module_missing`): `stage_prepare_failed` with the
/// stable name and, for a capability or subgroup operation, what is missing: `capability_not_offered(StencilExportEXT)`.
#[cfg(test)]
fn lower_stage(insts: &[rdna::Inst], plan: &Plan, spec: &Spec) -> Result<Output, String> {
    let inputs = lowering_seal::Inputs { modes: crate::gpu::offer_modes::current(), code: insts, plan, spec };
    translation_decision!(Lowered, lowering_seal::adopt_lowering(
        &mut rdna::seal::Evaluation::off(), inputs, None::<fn(translate::what_if::Visit)>, |_| {},
    ), Result::is_ok)
}

fn lower_checked_stage(code: &Code, plan: &Plan, spec: &Spec, _: bool) -> Result<translate::R<Output>, Refuse> {
    let inputs = lowering_seal::Inputs {
        modes: crate::gpu::offer_modes::current(), code: &code.insts, plan, spec,
    };
    let result = close_seal::adopt_post(
        &mut rdna::seal::Evaluation::off(),
        inputs,
        None::<fn(translate::what_if::Visit)>,
        || (crate::gpu::offer::shader_current(), crate::gpu::offer::current()),
    );
    match result {
        Ok(output) => Ok(Ok(output)),
        Err(close_seal::PostRefusal::Lowering(reason)) => Ok(Err(reason)),
        Err(close_seal::PostRefusal::Offer { reason, .. }) => Err(reason),
    }
}

fn accept_stage_translation(out: &Output, plan: &Plan, spec: &Spec) -> Result<(), Refuse> {
    stage_translation_offer(&out.spirv, spec.stage, plan, crate::gpu::offer::shader_current(), crate::gpu::offer::current())
}

#[inline]
fn stage_translation_offer(
    spirv: &[u32],
    stage: StageKind,
    plan: &Plan,
    shader: Option<&crate::gpu::offer::Offer>,
    physical: Option<&crate::gpu::offer::Offer>,
) -> Result<(), Refuse> {
    let result = offer_seal::off(spirv, stage, plan, shader, || physical);
    // An engine without a recorded device report has no offer witness.
    #[cfg(test)]
    if shader.is_some() && physical.is_some() {
        translation_checks::observe(translation_checks::Decision::DeviceOffer, result.is_ok());
    }
    result
}

fn offer_refusal(offer: &crate::gpu::offer::Offer, spirv: &[u32]) -> Option<Refuse> {
    offer.module_missing(spirv).map(|m| failed(missing_detail(&m)))
}

/// `name(what)` of a `Missing` as a static string: one string for each distinct pair (the capabilities and subgroup operations of
/// `offer.rs`'s tables, a few dozen at most), made on the first refusal of it and kept.
#[inline]
fn translation_offer<'a>(
    module_offer: Option<&crate::gpu::offer::Offer>,
    stage_offer: impl FnOnce() -> Option<&'a crate::gpu::offer::Offer>,
    spirv: &[u32],
    stage: StageKind,
    plan: &Plan,
) -> (Result<(), Refuse>, StagePredicateVisit) {
    let checked = offer_seal::off(spirv, stage, plan, module_offer, stage_offer);
    predicate::offer(checked)
}

fn missing_detail(m: &crate::gpu::offer::Missing) -> &'static str {
    m.detail()
}

fn observed_format_refusal(planned: &Planned) -> Option<&'static str> {
    translation_decision!(ObservedFormat, planned.fmt.as_ref().err().copied(), Option::is_none)
}

/// Whether the draw's state lets the depth and stencil tests run before a pixel program that writes no memory
/// (`Spec::early_ok`): it exports no depth, stencil or coverage (`DB_SHADER_CONTROL` bits 0 to 2 and 7 to 8), and it
/// cannot kill (`KILL_ENABLE` clear, no `ALPHA_TO_MASK_ENABLE`) or the draw writes neither depth nor stencil.
fn early_ok(ctx: &dyn Fn(u32) -> u32) -> bool {
    let dsc = ctx(DB_SHADER_CONTROL);
    let dctl = ctx(DB_DEPTH_CONTROL);
    let z_write = dctl & 6 == 6;
    let s_write = dctl & 1 != 0 && (ctx(DB_STENCILREFMASK) | ctx(DB_STENCILREFMASK_BF)) & 0x00FF_0000 != 0 && ctx(DB_STENCIL_CONTROL) & 0xFF_FFFF != 0;
    let exports = dsc & (0x7 | 0x3 << 7) != 0;
    let may_kill = dsc & (1 << 6) != 0 || super::drawstate::alpha_to_mask_on(ctx(DB_ALPHA_TO_MASK), dsc);
    OPTIONS.early_auto && !exports && (!may_kill || !(z_write || s_write))
}

#[allow(dead_code)]
const _: NumClass = NumClass::Float;

#[cfg(test)]
mod tests {
    use super::*;

    /// covpa2v2: a vertex stage's second spec is the stored spec with the key's form and nothing else, refused by the name of what a made-up device lacks; the pixel
    /// stage's linear form changes only `pa_form.persp_off`; a stage with no clip control dword has no vertex form.
    #[test]
    fn covpa2v2_second_vertex_spec_by_made_up_offer() {
        use rdna::translate::posexport::Offer;
        let mut stored = file_vertex_spec(&DeviceFacts::default(), 4, 0, false, None);
        let key = |pa: PaForm| super::super::forms::FormKey { pa, ..Default::default() };
        let ucp = PaForm { ucp: 0x3F, ..PaForm::default() };
        // No clip control dword: no form.
        assert_eq!(second_vertex_spec(&stored, &key(ucp), &Offer::default()).err(), Some(super::super::forms::refusal::NO_SOURCE));
        stored.clip_planes = true;
        let made = |max_clip: u32, max_combined: u32, clip: bool| Offer { clip_distance: clip, cull_distance: true, max_clip, max_cull: 8, max_combined, ..Offer::default() };
        let spec = second_vertex_spec(&stored, &key(ucp), &made(8, 8, true)).unwrap();
        assert_eq!(spec.pa_form, ucp);
        assert_eq!(Spec { pa_form: PaForm::default(), ..spec }, stored, "nothing else changes");
        // The made-up device's limits, each named.
        assert_eq!(second_vertex_spec(&stored, &key(ucp), &made(7, 8, true)).err(), Some(super::super::pastate::form_refusal::DEVICE_MAX_CLIP));
        assert_eq!(second_vertex_spec(&stored, &key(ucp), &made(16, 7, true)).err(), Some(super::super::pastate::form_refusal::DEVICE_MAX_COMBINED));
        assert_eq!(second_vertex_spec(&stored, &key(ucp), &made(8, 8, false)).err(), Some(super::super::pastate::form_refusal::DEVICE_CLIP));
        let cull = PaForm { ucp: 0xBF, ..PaForm::default() };
        assert!(second_vertex_spec(&stored, &key(cull), &Offer { cull_distance: false, ..made(8, 8, true) }).is_err());
        // The transform and the near plane need no more than the planes they add.
        let near = PaForm { prog_near: true, ..PaForm::default() };
        assert_eq!(second_vertex_spec(&stored, &key(near), &made(8, 8, true)).unwrap().pa_form, near);
        // The pixel stage's form.
        let mut pixel = file_pixel_spec(&DeviceFacts::default(), 4, 0, false, 0, false, 0, [0; 8], Vec::new());
        pixel.pa_form = PaForm::default();
        let linear = key(PaForm { persp_off: true, ..PaForm::default() });
        let spec = second_form_spec(&pixel, &[], &linear).unwrap();
        assert_eq!(spec.pa_form, PaForm { persp_off: true, ..PaForm::default() });
    }

    /// N22-PS3: the vertex form of a pixel stage's pass key does not carry the pass: `second_vertex_spec_pa` strips `stencil_bit` and `stencil_class` (and
    /// `persp_off`) and keeps the vertex fields. Must change nothing: a form with none of those fields is copied whole.
    #[test]
    fn n22ps3_the_vertex_form_has_no_stencil_pass_fields() {
        use rdna::translate::posexport::Offer;
        let mut stored = file_vertex_spec(&DeviceFacts::default(), 4, 0, false, None);
        stored.clip_planes = true;
        let offer = Offer { clip_distance: true, cull_distance: true, max_clip: 8, max_cull: 8, max_combined: 8, ..Offer::default() };
        let pass = PaForm { ucp: 0x3F, persp_off: true, stencil_bit: Some(3), ..PaForm::default() };
        assert_eq!(second_vertex_spec_pa(&stored, pass, &offer).unwrap().pa_form, PaForm { ucp: 0x3F, ..PaForm::default() });
        let class = PaForm { prog_near: true, stencil_class: Some((0x10, 0xF0)), ..PaForm::default() };
        assert_eq!(second_vertex_spec_pa(&stored, class, &offer).unwrap().pa_form, PaForm { prog_near: true, ..PaForm::default() });
        let plain = PaForm { ucp: 0x3F, prog_near: true, ..PaForm::default() };
        assert_eq!(second_vertex_spec_pa(&stored, plain, &offer).unwrap().pa_form, plain);
    }

    /// N22-PS4: the producer of the per-primitive tail, over every made-up device (mesh stage offered or not), every PRIM_EXPORT_COUNT value (the field's five
    /// bits) and the two tail forms. A device that reports no mesh stage keeps the named stop for any primitive export; the constant tail needs no producer on
    /// any device; a tail that is not the default form with no primitive export has no producer on any device.
    #[test]
    fn n22ps4_primitive_inputs_have_a_producer_only_by_the_mesh_form_or_the_default_constant() {
        for mesh in [false, true] {
            for exports in 0..32u32 {
                let config = exports << 8 | 0x1f;
                assert_eq!(primitive_export_count(config), exports);
                for defaults in [false, true] {
                    let want = if exports != 0 { mesh } else { defaults };
                    assert_eq!(primitive_inputs_have_producer(mesh, primitive_export_count(config), defaults), want, "mesh {mesh} exports {exports} defaults {defaults}");
                }
            }
        }
    }

    /// N22-PS3: the valid bits of a 32-bit input are inert (`pixel_input_valid_inert`) over every value of the two bits and FP16_INTERP_MODE, and the
    /// per-primitive default form (`primitive_input_default`) takes a constant word with them as it takes one without. Must change nothing: a word with none of
    /// them is as it was; a flat constant or a passthrough word is no default form.
    #[test]
    fn n22ps3_valid_bits_are_inert_for_a_32_bit_word_and_the_primitive_default_ignores_them() {
        for fp16 in 0..2u32 {
            for valid in 0..4u32 {
                let word = fp16 << 19 | valid << 24;
                assert_eq!(pixel_input_valid_inert(word), if fp16 == 0 { valid << 24 } else { 0 }, "{word:#x}");
            }
        }
        for default in 0..4u32 {
            let constant = 0x20 | default << 8;
            assert!(primitive_input_default(constant), "{constant:#x}");
            assert!(primitive_input_default(constant | 3 << 24), "{constant:#x} with the valid bits of a 32-bit input");
            assert!(!primitive_input_default(constant | 1 << 19 | 1 << 24), "{constant:#x} as a 16-bit input");
            assert!(!primitive_input_default(constant | 1 << 10), "a flat constant is not the default form: {constant:#x}");
        }
        assert!(!primitive_input_default(0x21));
    }

    /// The tessellation set's registers: the LS and HS programs, the HS resources and user data and the user data address, at the pairs `gfx103.json` gives
    /// (the values are hs_main's: PGM_LO_HS and PGM_HI_HS are patched by the registration, RSRC2_HS 0x200084 has 2 user data words).
    #[test]
    fn ls_and_hull_registers_are_read_from_their_pairs() {
        use super::super::regs::Space;
        let mut r = Regs::new();
        for (idx, v) in [(0x108u32, 0x1234_5678u32), (0x109, 0x1FF), (0x148, 0xABCD), (0x149, 0x7), (0x10A, 0x312C_0081), (0x10B, 0x20_0084), (0x10C, 0xAAAA), (0x10D, 0xBBBB), (0x10E, 0xCCCC),
            (0x102, 0x8000_0010), (0x103, 0xFFFF_1234)] {
            r.set(Space::Sh, idx, v);
        }
        // MEM_BASE is the low 8 bits of the high word, the address is shifted left by 8.
        assert_eq!(hull_addr(&r), (0x1234_5678u64 | 0xFF << 32) << 8);
        assert_eq!(ls_addr(&r), (0xABCDu64 | 0x7 << 32) << 8);
        assert_eq!(hull_resources(&r), (0x312C_0081, 0x20_0084));
        assert_eq!(hull_user(&r), &[0xAAAA, 0xBBBB], "USER_SGPR 2 words, not the next register");
        assert_eq!(hull_user_data_address(&r), 0x8000_0010u64 | 0x1234 << 32);
        // The vertex form's registers are no part of it, and a program of the pairs left alone is 0.
        let mut none = Regs::new();
        none.set(Space::Sh, 0x108, 0);
        assert_eq!((ls_addr(&none), hull_addr(&none)), (0, 0));
        assert_eq!(hull_user(&none).len(), 0);
        let (device, trap) = (DeviceFacts::default(), 0);
        let tes = file_tess_eval_spec(&device, 4, trap, true);
        let vertex = file_vertex_spec(&device, 4, trap, true, None);
        assert_eq!(tes.stage, StageKind::TessEval);
        assert_eq!(Spec { stage: StageKind::Vertex, ..tes }, vertex, "the one form of the domain program is the vertex form with the stage changed");
    }

    #[test]
    fn wifrange_stage_decode_marks_only_decisions_it_uses() {
        use super::super::{
            compute::At,
            guest::GuestReader,
            issue::{allwhy::what_if::{Scope, wifrange::{Capture, witnesses}}, arena::RangeSet},
        };
        use rdna::analysis::{Prov, Resource};

        let stages = lane(&Arc::new(registered()));
        let memory = witnesses::Memory::new();
        let stale = RangeSet::default();
        let strict = GuestReader::<false, _> {
            arena: &memory, stale: &stale, unrun: None, blanket: false,
            log: None, sub: None, lax: None, watch: (),
        };
        let check = |kind, scalar, words: &[u32], proven_extent| {
            let resource = Resource {
                kind, scalar, read: true, written: false,
                dwords: words.iter().copied().map(Prov::Const).collect(),
                formatted: false, atomic: false, table: None, extent: None,
                proven_extent, proven_index: 0, proven_voffset: 0, proven_soffset: 0,
            };
            let planned = Planned {
                plan: Arc::new(Plan { resources: vec![resource], ..Default::default() }),
                formats: 0, compared: 0, fmt: Err("unused_format_plan"),
                images: Vec::new(), table_images: Vec::new(), table_layouts: Arc::from([]),
            };
            let mut scope = Scope::default();
            let capture = Capture::new(At { queue: 0, submit: 0, packet: 0, seq: 0 }, &mut scope, 0);
            let observed = GuestReader::<true, _> {
                arena: &memory, stale: &stale, unrun: None, blanket: false,
                log: None, sub: None, lax: None, watch: &capture,
            };
            let mut evidence = Evidence::default();
            let (specs, resources, gpu) = stages.resolve(&observed, &planned, &[], 0, &mut (),
                &mut Vec::new(), Some(("vertex", &mut evidence)), None).unwrap();
            let (strict_specs, strict_resources, strict_gpu) =
                stages.resolve(&strict, &planned, &[], 0, &mut (), &mut Vec::new(), None, None).unwrap();
            assert_eq!(resources.len(), 1);
            assert_eq!((specs, resources), (strict_specs, strict_resources));
            assert!(gpu.is_empty() && strict_gpu.is_empty());
            witnesses::assert_no_stage_span_branches(&scope);
        };
        for scalar in [false, true] {
            check(ResKind::Buffer, scalar, &[0x8000, 0, 32, 3 << 28], None);
            check(ResKind::Buffer, scalar, &[0xffff_fffc, 0xffff, 32, 3 << 28], None);
            check(ResKind::Buffer, scalar, &[0x8000, 0, 32, 1 << 28], None);
        }
        for extent in [None, Some(32)] {
            check(ResKind::Global, false, &[0x8000, 0], extent);
        }
    }

    /// The plain decode makes the stage without the LOD feedback, which is the stored fixed layout's: a spec with `lod_stats` set is translated
    /// by the decode without it, so the old core's `LodStats` binding (`draw.rs` names it unsupported) is never reached from the native path;
    /// a spec without it is unchanged.
    #[test]
    fn the_plain_decode_has_no_lod_binding() {
        use translate::BindingKind;
        // `image_sample v[4:7], v[0:1], s[0:7], s[8:11] dmask 0xf dim 2D; s_endpgm`: counted by the old core's form, not by the plain decode.
        let op = rdna::tables::MIMG.iter().find(|(_, x)| x.split('/').next() == Some("image_sample")).unwrap().0 as u32;
        let code = rdna::decode_program(&[(0x3C << 26) | (op << 18) | (0xF << 8) | (1 << 3), 4 << 8 | 2 << 21, 0xBF81_0000]).unwrap();
        let plan = rdna::analysis::analyze(&code, 24, 0);
        assert!(plan.errors.is_empty(), "{:?}", plan.errors);
        let mut spec = common_spec_of(&DeviceFacts::default(), StageKind::Fragment);
        spec.user_sgprs = 24;
        spec.resources = plan
            .resources
            .iter()
            .map(|r| match r.kind {
                rdna::analysis::ResKind::Image => translate::ResSpec::Image { dim: translate::ImageDim::D2, class: translate::NumClass::Float, depth: false },
                rdna::analysis::ResKind::Sampler => translate::ResSpec::Sampler,
                _ => translate::ResSpec::Buffer { format: 0, dst_sel: 0 },
            })
            .collect();
        assert_eq!(plain_spec(&spec), spec, "no feedback asked: the spec is as it was");
        let has = |s: &Spec| translate::translate(&code, &plan, s).map(|o| o.bindings.iter().any(|b| matches!(b.kind, BindingKind::LodStats)));
        assert_eq!(has(&spec), Ok(false));
        let mut counted = spec.clone();
        counted.lod_stats = true;
        counted.lod_lean = true;
        let plain = plain_spec(&counted);
        assert!(!plain.lod_stats && !plain.lod_lean);
        assert_eq!(plain, spec, "nothing else of the spec changes");
        assert_eq!(has(&plain), Ok(false));
        // (The spec as given, with the feedback, is the old core's form: it has the binding, which is why the decode never translates it.)
        assert_eq!(has(&counted), Ok(true));
    }

    /// The rings a draw binds an arena run for are those of the stored translation (`store_form_bindless`): the fixed layout, which the decode
    /// never says itself (`Spec::bindless` false), and never a batched stage. A global pointer needs the ring when the analysis proves no
    /// extent for it; a buffer V# needs it when its word 3 is not a constant that checks the offset (OOB_SELECT 0 or 3); both need address mode.
    #[test]
    fn the_rings_follow_the_form_the_store_keeps_not_the_decode_flag() {
        use rdna::analysis::{Plan, Prov, ResKind, Resource};
        use translate::{buffer_ring, buffer_ring_of_form, global_ring_of_form, store_form_bindless as rdna_store_form};
        let res = |kind: ResKind, dwords: Vec<Prov>, proven_extent: Option<u32>| Resource {
            kind, dwords, written: false, read: true, formatted: false, atomic: false, table: None, extent: None, proven_extent,
            proven_index: 0, proven_voffset: 0, proven_soffset: 0, scalar: false,
        };
        let global = |extent: Option<u32>| Plan { resources: vec![res(ResKind::Global, vec![Prov::Unknown, Prov::Unknown], extent)], ..Plan::default() };
        let buffer = |w3: Prov| Plan { resources: vec![res(ResKind::Buffer, vec![Prov::Unknown, Prov::Unknown, Prov::Unknown, w3], None)], ..Plan::default() };
        let w3 = |oob: u32| Prov::Const(0x5004 | oob << 28);
        let mut spec = common_spec_of(&DeviceFacts::default(), StageKind::Vertex);
        for (records, bindless, batched, addresses) in (0..16).map(|i| (i & 1 != 0, i & 2 != 0, i & 4 != 0, i & 8 != 0)) {
            spec.bindless = bindless;
            spec.batched = batched;
            spec.addresses = addresses;
            let form = rdna_store_form(&spec, records);
            assert_eq!(form, !batched && (bindless || records), "records {records} bindless {bindless} batched {batched}");
            let note = format!("records {records} bindless {bindless} batched {batched} addresses {addresses}");
            // A global with no proven extent: the ring where the form is the fixed layout and the stage reads by address.
            assert_eq!(global_ring_of_form(&global(None), &spec, form), form && addresses, "{note}");
            assert!(!global_ring_of_form(&global(Some(64)), &spec, form), "a proven extent needs no ring: {note}");
            // A buffer V# whose word 3 is not shown to check the offset (not constant, or OOB_SELECT 1 or 2); a constant 0 or 3 checks.
            for (word, unchecked) in [(Prov::Unknown, true), (w3(1), true), (w3(2), true), (w3(0), false), (w3(3), false)] {
                assert_eq!(buffer_ring_of_form(&buffer(word.clone()), &spec, form), unchecked && form && addresses && !batched, "{word:?} {note}");
            }
        }
        // The decode's own flag is what `buffer_ring` has always read: unchanged.
        spec.bindless = true;
        spec.batched = false;
        spec.addresses = true;
        assert!(buffer_ring(&buffer(Prov::Unknown), &spec) && !buffer_ring(&buffer(w3(3)), &spec));
        spec.bindless = false;
        assert!(!buffer_ring(&buffer(Prov::Unknown), &spec));
        // Not a pointer or a V#: never a ring.
        assert!(!global_ring_of_form(&Plan::default(), &spec, true) && !buffer_ring_of_form(&Plan::default(), &spec, true));
    }

    /// covdesc2v2 (COVDESC-0035, plan R6): every native stage that has a buffer or a global base in its plan has the address block (`spec.addresses`), the
    /// block the swizzled side of the translated accesses reads (`rdna::translate::mem::swz_branch`): so a swizzled or ADD_TID V# of a graphics stage is
    /// served as a compute stage's, and `buffer_swizzled_addressing` (`DrawStage::buffer_with`) is a guard for a stage the engine did not make. A plan
    /// with neither has none (an image-only stage is not changed).
    #[test]
    fn a_graphics_or_compute_stage_with_a_buffer_has_the_address_block() {
        use rdna::analysis::{Plan, Prov, ResKind, Resource};
        let res = |kind: ResKind| Resource {
            kind, dwords: vec![Prov::Unknown; 4], written: false, read: true, formatted: false, atomic: false, table: None, extent: None, proven_extent: None,
            proven_index: 0, proven_voffset: 0, proven_soffset: 0, scalar: false,
        };
        for kind in [ResKind::Buffer, ResKind::Global] {
            let plan = Plan { resources: vec![res(ResKind::Image), res(kind)], ..Plan::default() };
            assert!(addressable(&plan), "{kind:?}");
        }
        assert!(!addressable(&Plan { resources: vec![res(ResKind::Image)], ..Plan::default() }));
        assert!(!addressable(&Plan::default()));
    }

    struct Words(Vec<u32>);

    impl Arena for Words {
        fn locate(&self, _: GuestRange) -> Result<crate::gpu::native_frame::issue::seam::BufRef, &'static str> {
            Err("arena_gap")
        }
        fn read(&self, r: GuestRange, out: &mut [u8]) -> Result<(), &'static str> {
            let end = r.base + r.len;
            if end > 4 * self.0.len() as u64 {
                return Err("arena_gap");
            }
            for (k, b) in out.iter_mut().enumerate() {
                let at = r.base as usize + k;
                *b = self.0[at / 4].to_le_bytes()[at % 4];
            }
            Ok(())
        }
        fn save_hole(&self, _: GuestRange) -> Option<&str> {
            None
        }
    }

    /// A 2D T# read by 2D-array instructions is the code's dimension (2D array) whatever its slices: each slice the code does not prove is
    /// 0 takes Vulkan's layer clamp (`translate::mem::slice_clamp`), in every form of instruction (a sample, a load, a store, an atomic, a
    /// resource info) and every layout (with or without the refusal ring, batched or not), so no refusal names a slice. A mixed DIM and
    /// any other pair keep `image_type_not_dim`.
    #[test]
    fn a_2d_t_sharp_read_with_the_2d_array_dim_agrees_whatever_its_slices() {
        // `clamped`: the instructions whose slice is not proven 0.
        let facts = |dims: &[u8], clamped: u32| translate::MimgFacts { dims: dims.iter().copied().collect(), filtered: true, compared: false, slice_clamped: clamped, atomic: None, atomic_returns: false, stored: false };
        let spec = |dim| vec![ResSpec::Image { dim, class: NumClass::Float, depth: false }];
        let run = |dim, f| {
            let mut r = spec(dim);
            let out = one_form_images(&mut r, &[(0, f)], 0);
            (out, r)
        };
        // An unproven slice, one instruction or several: the one-layer array view.
        for clamped in [0, 1, 3] {
            let (out, r) = run(ImageDim::D2, facts(&[5], clamped));
            assert_eq!(out, Ok(()), "{clamped}");
            assert!(matches!(r[0], ResSpec::Image { dim: ImageDim::D2Array, .. }), "{clamped}");
        }
        // Another type with the 2D-array DIM, a mixed DIM: the named refusal.
        assert_eq!(run(ImageDim::D3, facts(&[5], 0)).0, Err("image_type_not_dim"));
        assert_eq!(run(ImageDim::D2, facts(&[2, 5], 1)).0, Err("image_type_not_dim"));
        // A 2D T# read by DIM 1 and DIM 5 is one 2D image whose 2D-array instructions read its one layer (the slice is dropped).
        for clamped in [0, 2] {
            let (out, r) = run(ImageDim::D2, facts(&[1, 5], clamped));
            assert_eq!(out, Ok(()), "{clamped}");
            assert!(matches!(r[0], ResSpec::Image { dim: ImageDim::D2, .. }));
        }
        // A 2D T# read by DIM 1 as always: nothing changes.
        let (out, r) = run(ImageDim::D2, facts(&[1], 0));
        assert_eq!(out, Ok(()));
        assert!(matches!(r[0], ResSpec::Image { dim: ImageDim::D2, .. }));
        // A 2D-array T# with an unproven slice clamps the same way: agreed, whatever the layout.
        assert_eq!(run(ImageDim::D2Array, facts(&[5], 1)).0, Ok(()));
        assert!(matches!(run(ImageDim::D2Array, facts(&[5], 1)).1[0], ResSpec::Image { dim: ImageDim::D2Array, .. }));
    }

    /// The stage's dimension under a made-up device report and a made-up list of the views the view maker builds: every pair `translate::declared_view`
    /// allows sets the dimension the code declares where the view is built and offered, and refuses by the census case where it is not. The live
    /// decode (`decide_live_dimension`) builds every view `translate::view_need` has but a volume as 2D (`images::view_form_built`), so that pair refuses
    /// as `view_not_built` and the pairs Vulkan has no view for by their own case; the agreeing pairs keep their dimension.
    #[test]
    fn the_stage_dimension_is_the_declared_view_where_it_is_built_and_offered() {
        use translate::ImageDim::*;
        let facts = |dims: &[u8], stored: bool| translate::MimgFacts { dims: dims.iter().copied().collect(), stored, ..Default::default() };
        let all = translate::ViewOffer { cube_array: true, sampled_2d_of_3d: true, storage_2d_of_3d: true };
        let none = translate::ViewOffer::default();
        let open: fn(ImageDim, ImageDim) -> bool = |_, _| true;
        let closed: fn(ImageDim, ImageDim) -> bool = |_, _| false;
        let decide = |dim: ImageDim, f: &translate::MimgFacts, offer: &translate::ViewOffer, built: fn(ImageDim, ImageDim) -> bool| {
            let mut d = dim;
            let ok = decide_stage_dimension(&mut d, f, &mut rdna::seal::Evaluation::off(), offer, built);
            (ok, d)
        };
        // The pairs the code and the T# agree on: the T#'s own dimension, whatever the device and the view maker.
        for (dim, d) in [(D2, 1u8), (D2Array, 5), (D3, 2), (Cube, 3), (CubeArray, 3), (D1, 0), (D1Array, 4), (D2Msaa, 6), (D2MsaaArray, 7)] {
            for (offer, built) in [(&none, closed), (&all, open)] {
                assert_eq!(decide(dim, &facts(&[d], false), offer, built), (true, dim), "{dim:?} DIM {d}");
            }
        }
        // The view of another type: its dimension, with the device's offer and the view maker's list.
        for (dim, d, to) in [(D2, 5u8, D2Array), (D2Array, 1, D2), (Cube, 1, D2), (CubeArray, 5, D2Array), (D2Array, 3, CubeArray), (D1Array, 0, D1), (D2MsaaArray, 6, D2Msaa), (D3, 1, D2), (D1, 4, D1Array), (D2Msaa, 7, D2MsaaArray)] {
            assert_eq!(decide(dim, &facts(&[d], false), &all, open), (true, to), "{dim:?} DIM {d}");
            // Not built: the refusal, the dimension untouched.
            assert_eq!(decide(dim, &facts(&[d], false), &all, closed), (false, dim), "{dim:?} DIM {d} not built");
        }
        // Not offered: a 3D image as 2D by its descriptor's feature, a cube array view by imageCubeArray.
        assert_eq!(decide(D3, &facts(&[1], false), &none, open), (false, D3));
        assert_eq!(decide(D3, &facts(&[1], true), &translate::ViewOffer { sampled_2d_of_3d: true, ..none }, open), (false, D3));
        assert_eq!(decide(D3, &facts(&[1], true), &translate::ViewOffer { storage_2d_of_3d: true, ..none }, open), (true, D2));
        assert_eq!(decide(D2Array, &facts(&[3], false), &none, open), (false, D2Array));
        // No Vulkan view: the 1D family as 2D, a 3D image as a 2D array, a 2D image as a volume, a multisampled one as a single-sample 2D.
        for (dim, d) in [(D1, 1u8), (D1Array, 1), (D3, 5), (D2, 2), (D2Msaa, 1), (D2, 6)] {
            assert_eq!(decide(dim, &facts(&[d], false), &all, open), (false, dim), "{dim:?} DIM {d}");
        }
        // The live decode: the views the engine builds, every pair the code agrees on, and nothing else.
        let live = |dim: ImageDim, f: &translate::MimgFacts| {
            let mut d = dim;
            (decide_live_dimension(&mut d, f, &mut rdna::seal::Evaluation::off()), d)
        };
        assert_eq!(live(D2, &facts(&[5], false)), (true, D2Array));
        assert_eq!(live(D2, &facts(&[1, 5], false)), (true, D2));
        assert_eq!(live(D2Array, &facts(&[1], false)), (true, D2));
        assert_eq!(live(D1, &facts(&[4], false)), (true, D1Array));
        assert_eq!(live(D2Msaa, &facts(&[7], false)), (true, D2MsaaArray));
        assert_eq!(live(Cube, &facts(&[5], false)), (true, D2Array));
        // The volume as 2D stays closed until its image is made with the 2D-view flag; the pairs with no view refuse by their case.
        assert_eq!(live(D3, &facts(&[1], false)), (false, D3));
        assert_eq!(live(D1Array, &facts(&[1], false)), (false, D1Array));
        assert_eq!(live(D3, &facts(&[5], false)), (false, D3));
        // The census names the case of a refused pair.
        assert_eq!(type_dim_case(D2Array, &facts(&[1], false), &all, closed), "view_not_built");
        assert_eq!(type_dim_case(D3, &facts(&[1], false), &none, open), "image_view_sampled_2d_of_3d_unoffered");
        assert_eq!(type_dim_case(D3, &facts(&[1], true), &none, open), "image_view_storage_2d_of_3d_unoffered");
        assert_eq!(type_dim_case(D2Array, &facts(&[3], false), &none, open), "image_view_cube_array_unoffered");
        assert_eq!(type_dim_case(D1Array, &facts(&[1], false), &all, open), "image_view_none");
        assert_eq!(type_dim_case(D1, &facts(&[4], false), &all, open), "agrees");
        assert_eq!(type_dim_case(D3, &facts(&[5], false), &all, open), "image_view_2d_array_of_3d");
        assert_eq!(type_dim_case(D3, &facts(&[1], false), &all, crate::gpu::native_frame::images::view_form_built), "view_not_built");
        // A refusal in the run's counts has its case.
        let mut d = D1Array;
        assert_eq!(form_agrees(&mut d, &facts(&[1], false)), Err("image_type_not_dim"));
        let lines = take_type_dim();
        assert!(lines.iter().any(|l| l.starts_with("type=D1Array dim={1} why=image_view_none n=")), "{lines:?}");
    }

    const NOP: u32 = 0xBF80_0000;
    const BRANCH_PLUS_1: u32 = 0xBF82_0001;

    #[test]
    fn shader_registration_versions_control_program_reuse() {
        let source = |number, words: Vec<u32>| {
            let size = words.len() * 4;
            let hash = content_hash(&words);
            let code = NativeStages::<super::super::images::NoDiag>::decode_words(words, hash).unwrap();
            (hash, ProgramRead { result: Ok(code), lookup: Lookup::Registered { number, size }, seen: None, missing: None })
        };
        let (old, original) = source(1, vec![END_PGM]);
        let (new, unexplained) = source(1, vec![NOP, END_PGM]);
        let (_, registered) = source(2, vec![NOP, END_PGM]);
        let mut book = Book::default();
        assert_eq!(book.note_program(0x4000, old, Some(&original)), Ok(()));
        book.begin_frame();
        assert_eq!(book.note_program(0x4000, new, Some(&unexplained)), Err(refusal::STAGE_CODE_CHANGED));
        assert_eq!(book.note_program(0x4000, new, Some(&registered)), Ok(()));
        book.begin_frame();
        assert_eq!(book.note_program(0x4000, new, Some(&registered)), Ok(()));
    }

    /// Where it must change nothing: a program that ends at its first s_endpgm with nothing branching out of it keeps
    /// exactly those words, whatever follows.
    #[test]
    fn unregistered_program_ends_at_its_first_endpgm() {
        let arena = Words(vec![NOP, END_PGM, NOP, END_PGM]);
        // (The arena holds less than the smallest read: the longest prefix that reads is used.)
        assert_eq!(NativeStages::<super::super::images::NoDiag>::unregistered_words(&arena, 0), Ok(vec![NOP, END_PGM]));
    }

    /// Where the change matters: a branch that lands beyond the first s_endpgm means the program goes on, so its end is
    /// not proven and the program is refused.
    #[test]
    fn unregistered_program_with_a_branch_past_its_first_endpgm_is_refused() {
        let arena = Words(vec![BRANCH_PLUS_1, END_PGM, NOP, END_PGM]);
        assert_eq!(NativeStages::<super::super::images::NoDiag>::unregistered_words(&arena, 0), Err(cs_refusal::PGM_UNREGISTERED));
    }

    #[test]
    fn pops_stagedecode_extents_distinguish_ordered_end_from_a_literal() {
        let literal = 0xbe80_03ff; // s_mov_b32 s0, literal
        let end = 0xbf9e_0000;
        let arena = Words(vec![literal, end, NOP, end, NOP]);
        assert_eq!(NativeStages::<super::super::images::NoDiag>::unregistered_words(&arena, 0), Ok(vec![literal, end, NOP, end]));
        assert_eq!(program_extent(&arena.0), Ok(4));
        let closed = [BRANCH_PLUS_1, END_PGM, NOP, end, NOP];
        assert_eq!(program_extent(&closed), Ok(4));
        let bad_target = [BRANCH_PLUS_1, literal, end, end];
        assert!(NativeStages::<super::super::images::NoDiag>::unregistered_words(&Words(bad_target.to_vec()), 0).is_err());
    }

    #[test]
    fn pops_stagedecode_refusal_keeps_both_names() {
        for name in [translate::pops::COLLISION_STATE, translate::pops::WAIT_SEQUENCE, translate::pops::INPUT_UNAVAILABLE] {
            let r = pops_translation_refusal(name).unwrap();
            assert_eq!((r.name, r.detail, r.addr), (name, name, None));
        }
        assert!(pops_translation_refusal("another translation error").is_none());
    }

    /// The draw lane's stage decode reads no process memory and calls none of the old core's preparation.
    /// A recorded spec with write-back marks (an old-core capture's) is made mark-free by the one form: the store's translations
    /// of a written buffer never refuse it as `layout_fixed_unsupported:marks`.
    #[test]
    fn the_one_form_of_a_recorded_spec_has_no_marks() {
        let mut spec = common_spec_of(&DeviceFacts::default(), StageKind::Vertex);
        spec.write_marks = true;
        spec.marks_untouched = true;
        spec.touch_test = true;
        spec.mark_twice = true;
        spec.touch_twice = true;
        spec.part_twice = true;
        spec.marks_part = true;
        spec.marks_held = true;
        assert!(spec.has_marks());
        one_form_recorded_spec(&[0xbf81_0000], &mut spec, true, &crate::gpu::offer_modes::Modes::NONE, None).unwrap();
        assert!(!spec.has_marks());
        // And the bindless refusal that followed from them is gone: a spec as clear_marks leaves it has none.
        assert!(!common_spec_of(&DeviceFacts::default(), StageKind::Fragment).has_marks());
    }

    /// Instructions of a program that samples with an explicit-LOD form (`image_sample_l`, `image_sample_lz`) and stores the result: a form the
    /// LOD feedback counts in every stage kind.
    fn lod_sampling_insts(form: &str) -> Vec<rdna::Inst> {
        let op = rdna::tables::MIMG.iter().find(|(_, n)| n.split('/').next() == Some(form)).unwrap().0 as u32;
        rdna::decode_program(&[(0x3C << 26) | (op << 18) | (0xF << 8) | (1 << 3), 4 << 8 | 2 << 21, 0xBF81_0000]).unwrap()
    }

    /// The modes of a made-up device report, a made-up change of it applied first.
    fn modes_of(change: &dyn Fn(&mut crate::gpu::offer::Report)) -> crate::gpu::offer_modes::Modes {
        use crate::gpu::offer::{Offer, Report};
        let mut report = Report::everything();
        change(&mut report);
        crate::gpu::offer_modes::modes(&Offer::from_report(report), &crate::gpu::spirv_code::FloatFacts::NONE)
    }

    /// Row fl3lodcs3 (the draw stages' LOD feedback): a stage is translated with the feedback only where the modes' offer, which is made from a
    /// device report, offers its stage kind, in the fixed layout, for code with a handled sampling form. Two made-up reports (everything, nothing)
    /// and each fact the offer rests on taken away from the first give the matching answer for every stage kind; the modes of no device (the default,
    /// what a test process without a device holds) keep the translation the stage always had (feedback off); another form, a stage that does not
    /// sample and a stage not of the fixed layout never get it, on any report.
    #[test]
    fn the_draw_stages_lod_feedback_follows_the_offer_of_the_modes_alone() {
        use crate::gpu::offer::Report;
        use ash::vk::{ShaderStageFlags as S, SubgroupFeatureFlags as F};
        let kinds = [StageKind::Vertex, StageKind::Fragment, StageKind::Compute];
        let all = modes_of(&|_| {});
        let none = modes_of(&|r| *r = Report::nothing());
        for form in ["image_sample_l", "image_sample_lz"] {
            let code = lod_sampling_insts(form);
            for kind in kinds {
                assert!(lod_stats_under(&all, true, &code, kind), "{form} {kind:?}: offered");
                assert!(!lod_stats_under(&none, true, &code, kind), "{form} {kind:?}: not offered");
                assert!(!lod_stats_under(&crate::gpu::offer_modes::Modes::NONE, true, &code, kind), "{form} {kind:?}: no device");
                assert!(!lod_stats_under(&all, false, &code, kind), "{form} {kind:?}: not the fixed layout");
                assert!(!lod_stats_under(&all, true, &rdna::decode_program(&[0xBF81_0000]).unwrap(), kind), "{form} {kind:?}: no sample");
            }
        }
        // Each fact the offer rests on, taken away from the report that offers everything, takes the stage kinds it decides and no other.
        let take = |f: &dyn Fn(&mut Report)| {
            let m = modes_of(f);
            let code = lod_sampling_insts("image_sample_l");
            kinds.map(|k| lod_stats_under(&m, true, &code, k))
        };
        assert_eq!(take(&|r| r.limits.subgroup_supported_operations &= !F::BALLOT), [false; 3]);
        assert_eq!(take(&|r| r.limits.subgroup_supported_operations &= !F::ARITHMETIC), [false; 3]);
        assert_eq!(take(&|r| r.limits.subgroup_supported_operations &= !F::BASIC), [false; 3]);
        assert_eq!(take(&|r| r.features.shader_int64 = false), [false; 3]);
        assert_eq!(take(&|r| r.features.buffer_device_address = false), [false; 3]);
        assert_eq!(take(&|r| r.features.vertex_pipeline_stores_and_atomics = false), [false, true, true]);
        assert_eq!(take(&|r| r.features.fragment_stores_and_atomics = false), [true, false, true]);
        assert_eq!(take(&|r| r.limits.subgroup_supported_stages &= !S::VERTEX), [false, true, true]);
        assert_eq!(take(&|r| r.limits.subgroup_supported_stages &= !S::FRAGMENT), [true, false, true]);
        assert_eq!(take(&|r| r.limits.subgroup_supported_stages &= !S::COMPUTE), [true, true, false]);
        assert_eq!(take(&|_| {}), [true; 3]);
        // The decision is the one of the offer the modes hold: for every offer of the three stage kinds the answer is that bit.
        let code = lod_sampling_insts("image_sample_lz");
        for bits in 0..8u32 {
            let lod = [bits & 1 != 0, bits & 2 != 0, bits & 4 != 0];
            let m = crate::gpu::offer_modes::Modes { lod, ..all };
            assert_eq!(kinds.map(|k| lod_stats_under(&m, true, &code, k)), lod, "{bits}");
        }
        // Every sample form the feedback has a rule for (`lodfeed::lod_use`: a gradient, a compare, a gather) is translated with it where the offer
        // is made; a form that reads no texel (`image_get_lod`) is no feedback on any report.
        for form in ["image_sample_d", "image_sample_c", "image_gather4"] {
            let counted = lod_sampling_insts(form);
            assert!(lod_stats_under(&all, true, &counted, StageKind::Fragment), "{form}");
            assert!(!lod_stats_under(&none, true, &counted, StageKind::Fragment), "{form}: not offered");
        }
        let reads_no_texel = lod_sampling_insts("image_get_lod");
        for kind in kinds {
            assert!(!lod_stats_under(&all, true, &reads_no_texel, kind), "image_get_lod {kind:?}");
        }
    }

    /// `export_enable_empty_color_no_write`: the program's decode records whether it has an export with no enabled channel to a colour target
    /// or MRTZ (the census a draw counts), and the draw's census name is the translator's rule name. A real export, NULL and no export
    /// record false.
    #[test]
    fn the_decode_records_the_programs_with_a_no_write_export() {
        assert_eq!(super::super::drawstate::refusal::EXPORT_NO_WRITE, rdna::translate::EXPORT_ENABLE_EMPTY_COLOR_NO_WRITE);
        let export = |target: u32, en: u32| 0xf800_0000 | 1 << 11 | target << 4 | en;
        let decode = |words: &[u32]| NativeStages::<super::super::images::NoDiag>::decode_words(words.to_vec(), content_hash(words)).unwrap();
        for target in 0..=8 {
            let code = decode(&[export(target, 0), 0, END_PGM]);
            assert!(code.export_no_write, "target {target}");
            assert!(!code.mrtz_alpha);
            assert!(!decode(&[export(target, 0xf), 0, END_PGM]).export_no_write, "target {target}");
        }
        assert!(!decode(&[export(9, 0), 0, END_PGM]).export_no_write);
        assert!(!decode(&[END_PGM]).export_no_write);
        assert!(decode(&[export(0xf, 0xf), 0, export(2, 0), 0, END_PGM]).export_no_write);
    }

    /// Row fl3lodcs3 (the store tool and the stage decode agree): `DeviceFacts` carries no LOD offer, and no LOD decision of the decode reads the
    /// process's device (its Vulkan context, a device report, `DeviceFacts::of_device`): the stage decode takes the offer from
    /// `offer_modes::current()` and the store tool from the modes it is given, both through `lod_stats_under`.
    #[test]
    fn no_lod_decision_of_the_stage_decode_reads_the_process_device() {
        let production = include_str!("stagedecode.rs").split("mod tests {").next().unwrap().to_string();
        let code: String = production.lines().filter(|l| !l.trim_start().starts_with("//")).collect::<Vec<_>>().join("\n");
        for needle in [["device", ".lod"], ["of_device()", ".lod"], ["lod: super::lodfeed", "::device_offer"], ["device_", "report"]] {
            let n = needle.concat();
            assert!(!code.contains(&n), "the stage decode uses {n}");
        }
        assert_eq!(code.matches("lod_stats_under(").count(), 3, "the definition and the two calls (stage decode, one form of a recorded spec)");
        assert!(code.contains("lod_stats_under(crate::gpu::offer_modes::current(), ring, &code.insts, spec.stage)"), "the stage decode");
        assert!(code.contains("lod_stats_under(modes, ring, &insts, spec.stage)"), "the store tool's form");
        let facts = code.split("pub struct DeviceFacts {").nth(1).unwrap().split("\n}").next().unwrap();
        assert!(!facts.contains("lod"), "DeviceFacts has no LOD offer: {facts}");
    }

    /// A vertex program that exports POS0 and then `targets`, all four channels.
    fn vertex_exporting(targets: &[u32]) -> (Vec<u32>, Vec<rdna::Inst>) {
        let mut words = Vec::new();
        for t in [12u32].iter().chain(targets) {
            words.extend([0xF800_0000 | (t << 4) | 0xF | (1 << 11), 0x0302_0100]);
        }
        words.push(0xBF81_0000);
        let insts = rdna::decode_program(&words).unwrap();
        (words, insts)
    }

    /// The layout of the vertex stage's position exports is asked of the device by the name of what is missing, whatever the device (a
    /// made-up report included), and a program with no export after POS0 asks nothing and has no layout.
    #[test]
    fn the_vertex_stage_layout_is_asked_of_the_device_by_name() {
        use rdna::translate::posexport::{refusal as pr, Offer, MASK};
        let (_, layer) = vertex_exporting(&[13]);
        let (_, none) = vertex_exporting(&[]);
        let full = Offer { clip_distance: true, cull_distance: true, output_layer: true, output_viewport_index: true, viewport_index_layer_ext: true, multi_viewport: true, max_clip: 8, max_cull: 8, max_combined: 8, max_viewports: 16, max_framebuffer_layers: 256 };
        let dev = |vs_out| DeviceFacts { vs_out, ..DeviceFacts::default() };
        let name = |r: Result<Option<u32>, Refuse>| r.err().map(|e| e.detail);
        let (misc_layer, clip0, cull0) = (1u32 << 21 | 1 << 18, 1u32 << 22 | 1, 1u32 << 22 | 1 << 8);
        // A layer export with the feature off, on a made-up device that reports nothing and on one that lacks one piece each.
        assert_eq!(name(vs_out_spec(&layer, misc_layer, &DeviceFacts::default())), Some(pr::DEVICE_LAYER));
        assert_eq!(name(vs_out_spec(&layer, misc_layer, &dev(Offer { output_layer: false, ..full }))), Some(pr::DEVICE_LAYER));
        assert_eq!(name(vs_out_spec(&layer, misc_layer, &dev(Offer { viewport_index_layer_ext: false, ..full }))), Some(pr::DEVICE_VIEWPORT_LAYER_EXT));
        assert_eq!(name(vs_out_spec(&layer, 1 << 21 | 1 << 19, &dev(Offer { output_viewport_index: false, ..full }))), Some(pr::DEVICE_VIEWPORT));
        assert_eq!(name(vs_out_spec(&layer, clip0, &dev(Offer { clip_distance: false, ..full }))), Some(pr::DEVICE_CLIP));
        assert_eq!(name(vs_out_spec(&layer, cull0, &dev(Offer { cull_distance: false, ..full }))), Some(pr::DEVICE_CULL));
        // The device's limits count the two Z planes the stage always has.
        assert_eq!(name(vs_out_spec(&layer, clip0, &dev(Offer { max_clip: 2, ..full }))), Some(pr::DEVICE_MAX_CLIP));
        assert_eq!(vs_out_spec(&layer, clip0, &dev(Offer { max_clip: 3, ..full })).unwrap(), Some(clip0));
        // A device that offers everything takes the layout (under the mask); an enabled distance with no vector is the layout's refusal.
        assert_eq!(vs_out_spec(&layer, misc_layer | 0xFF00_0000, &dev(full)).unwrap(), Some(misc_layer));
        assert_eq!(MASK & misc_layer, misc_layer);
        assert_eq!(name(vs_out_spec(&layer, 1, &dev(full))), Some(pr::DISTANCE_VECTOR_OFF));
        // Must change nothing: no export after POS0, no layout, whatever the register holds and whatever the device is.
        for word in [0, misc_layer, clip0, 0xFFFF_FFFF] {
            assert_eq!(vs_out_spec(&none, word, &DeviceFacts::default()).unwrap(), None, "{word:#x}");
            assert_eq!(vs_out_spec(&none, word, &dev(full)).unwrap(), None, "{word:#x}");
        }
    }

    /// The store tool's canonical spec of a vertex stage has the layout its header recorded, and a header that records none cannot state
    /// it for a program that exports after POS0.
    #[test]
    fn a_recorded_vertex_stage_takes_its_layout_from_the_header() {
        // The recorded form checks the process's Vulkan offer. Use a child without a device.
        if !crate::mem::test_state::isolated(concat!(module_path!(), "::a_recorded_vertex_stage_takes_its_layout_from_the_header")) {
            return;
        }
        let (words, _) = vertex_exporting(&[13]);
        let mut spec = common_spec_of(&DeviceFacts::default(), StageKind::Vertex);
        assert_eq!(one_form_recorded_spec(&words, &mut spec, true, &crate::gpu::offer_modes::Modes::NONE, None), Err("vs_out_layout_unrecorded".to_string()));
        // A recorded layout reaches the device check (this process has no device: the layer is refused by name).
        let mut spec = common_spec_of(&DeviceFacts::default(), StageKind::Vertex);
        assert_eq!(one_form_recorded_spec(&words, &mut spec, true, &crate::gpu::offer_modes::Modes::NONE, Some(1 << 21 | 1 << 18)), Err(rdna::translate::posexport::refusal::DEVICE_LAYER.to_string()));
        // No export after POS0: no layout needed, none made, the spec as it was.
        let (words, _) = vertex_exporting(&[]);
        let (mut a, mut b) = (common_spec_of(&DeviceFacts::default(), StageKind::Vertex), common_spec_of(&DeviceFacts::default(), StageKind::Vertex));
        one_form_recorded_spec(&words, &mut a, true, &crate::gpu::offer_modes::Modes::NONE, None).unwrap();
        one_form_recorded_spec(&words, &mut b, true, &crate::gpu::offer_modes::Modes::NONE, Some(0xFFFF_FFFF)).unwrap();
        assert_eq!((a.vs_out, b.vs_out), (None, None));
        assert_eq!(a, b);
    }

    #[test]
    fn the_draw_lane_has_no_old_core_calls() {
        let production = |src: &'static str| src.split("#[cfg(test)]").next().unwrap().to_string();
        for (name, src) in [("stagedecode", include_str!("stagedecode.rs")), ("draw", include_str!("draw.rs")), ("guest", include_str!("guest.rs"))] {
            let src = production(src);
            for banned in ["shaders::prepare_ngg", "shaders::prepare_ps", "OldStages", "guest_readable", "read_volatile"] {
                assert!(!src.contains(banned), "{name} names {banned}");
            }
        }
    }

    // -----------------------------------------------------------------------------------------
    // The memo of the arena-reading part (`Facts`)
    // -----------------------------------------------------------------------------------------

    use crate::gpu::native_frame::issue::arena::PageVersions;
    use crate::gpu::native_frame::issue::seam::fakes::NoImages;
    use std::cell::Cell;

    const MEM: u64 = 0x4_0000_0000;
    const PROGRAM: u64 = MEM;
    const TABLE: u64 = MEM + 0x1000;
    const BUFFER: u64 = MEM + 0x2000;
    const OTHER_TABLE: u64 = MEM + 0x1800;
    /// s_load_dwordx4 s[4:7], s[8:9], 0; s_load_dword s8, s[8:9], 0x10; buffer_load_dword v1, v0, s[4:7]; v_mov_b32 v2, s8; s_endpgm
    /// (the NGG stage's user data starts at s8).
    const READER: [u32; 9] = [0xf4080104, 0xfa000000, 0xf4000204, 0xfa000010, 0xbf8cc07f, 0xe0301000, 0x80010100, 0x7e040208, END_PGM];

    /// Guest memory with change stamps (or without), counting the reads it is asked, and a range it refuses.
    struct Mem {
        bytes: RefCell<Vec<u8>>,
        vers: PageVersions,
        stamped: bool,
        reads: Cell<u32>,
        refused: Cell<Option<(u64, u64)>>,
        /// A range outside every saved block (`arena_gap`).
        gap: Cell<Option<(u64, u64)>>,
        /// A save hole kind over the table's words (TABLE..TABLE+0x20).
        hole: Cell<Option<&'static str>>,
    }

    impl Mem {
        fn new(stamped: bool) -> Mem {
            let m = Mem { bytes: RefCell::new(vec![0; 0x4000]), vers: PageVersions::default(), stamped, reads: Cell::new(0), refused: Cell::new(None), gap: Cell::new(None), hole: Cell::new(None) };
            m.put(PROGRAM, &READER);
            m.put(TABLE, &vsharp(BUFFER, 64));
            m.put(TABLE + 0x10, &[0x1234]);
            m.put(OTHER_TABLE, &vsharp(BUFFER + 0x100, 32));
            m.put(OTHER_TABLE + 0x10, &[0x5678]);
            m
        }

        fn put(&self, at: u64, words: &[u32]) {
            let mut b = self.bytes.borrow_mut();
            for (i, w) in words.iter().enumerate() {
                let o = (at - MEM) as usize + 4 * i;
                b[o..o + 4].copy_from_slice(&w.to_le_bytes());
            }
            drop(b);
            self.vers.changed(at, at + 4 * words.len() as u64);
        }

        fn refuse(&self, r: Option<(u64, u64)>) {
            let old = self.refused.replace(r);
            for (a, l) in old.into_iter().chain(r) {
                self.vers.changed(a, a + l);
            }
        }
    }

    impl Arena for Mem {
        fn locate(&self, _: GuestRange) -> Result<crate::gpu::native_frame::issue::seam::BufRef, &'static str> {
            Err("arena_gap")
        }
        fn read(&self, r: GuestRange, out: &mut [u8]) -> Result<(), &'static str> {
            self.reads.set(self.reads.get() + 1);
            let off = r.base.checked_sub(MEM).filter(|o| o + r.len <= 0x4000).ok_or("arena_gap")? as usize;
            if self.gap.get().is_some_and(|(a, l)| a < r.base + r.len && r.base < a + l) {
                return Err("arena_gap");
            }
            if self.refused.get().is_some_and(|(a, l)| a < r.base + r.len && r.base < a + l) {
                return Err("desc_gpu_written_load");
            }
            out.copy_from_slice(&self.bytes.borrow()[off..off + r.len as usize]);
            Ok(())
        }
        fn save_hole(&self, r: GuestRange) -> Option<&str> {
            self.hole.get().filter(|_| r.base < TABLE + 0x20 && TABLE < r.base + r.len)
        }
        fn save_hole_besides(&self, r: GuestRange, kind: &str) -> Option<&str> {
            self.save_hole(r).filter(|k| *k != kind)
        }
        fn cpu_word(&self, sub: u32, addr: u64) -> Option<u32> {
            // The version submission 7 sees is the bytes the test holds.
            let o = addr.checked_sub(MEM).filter(|o| o + 4 <= 0x4000)? as usize;
            (sub == 7).then(|| u32::from_le_bytes(self.bytes.borrow()[o..o + 4].try_into().unwrap()))
        }
        fn content_stamp(&self) -> Option<u64> {
            self.stamped.then(|| self.vers.stamp())
        }
        fn unchanged_since(&self, ranges: &[(u64, u64)], stamp: u64) -> bool {
            self.stamped && self.vers.unchanged(ranges, stamp)
        }
    }

    fn vsharp(base: u64, bytes: u32) -> [u32; 4] {
        [base as u32, (base >> 32) as u32 & 0xFFFF, bytes, 3 << 28 | 4 << 12]
    }

    fn registered() -> object_fixture::ShaderFixture<super::super::images::NoDiag> {
        object_fixture::ShaderFixture::new(PROGRAM, &READER, object_fixture::Header::Registered, DeviceFacts::default())
    }

    fn lane(registry: &object_fixture::ShaderFixture<super::super::images::NoDiag>) -> NativeStages {
        NativeStages::with_registry(false, DeviceFacts::default(), registry.registry.clone())
    }

    /// The registers of a draw with the reader as its vertex stage over `table`, no pixel stage.
    fn draw_regs(table: u64) -> Regs {
        let mut regs = iface_baseline();
        regs.sh[ES_PGM_LO as usize] = (PROGRAM >> 8) as u32;
        regs.sh[GS_RSRC2 as usize] |= 2 << 1;
        regs.sh[GS_USER_DATA as usize] = table as u32;
        regs.sh[GS_USER_DATA as usize + 1] = (table >> 32) as u32;
        regs
    }

    /// The geometry set (round covvgt3g): a stage word with GS_EN gives the mesh form's spec, the one the game file's geometry object gives
    /// (`file_mesh_spec`: one stored form per program), made from the same bits (`meshgs::cs_rsrc2_of`); the exchange memory the NGG stage of a vertex
    /// draw must not have (`ngg_rsrc_bits`) is the program's own here; every other register rule is the vertex stage's.
    #[test]
    fn a_geometry_stage_word_gives_the_mesh_spec_the_game_file_gives_its_object() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let registry = Arc::new(registered());
        let stages = lane(&registry);
        let ctx_at = |regs: &mut Regs, addr: u32, v: u32| regs.ctx[((addr - 0x28000) / 4) as usize] = v;
        let mut regs = draw_regs(TABLE);
        // The vertex form of the registers takes the exchange memory of the NGG stage as it is (`sh-0122` is any value) and carries none of it.
        let vertex_word = targets::ctx(&regs, VGT_SHADER_STAGES_EN);
        let mut with_lds = regs.clone();
        with_lds.sh[GS_RSRC2 as usize] |= 19 << 19;
        assert_eq!(translate::meshgs::lds_dwords(stages.vertex_spec(&with_lds, None).expect("any LDS_SIZE").cs_rsrc2), 0);
        // The geometry set: ES_STAGE_REAL, GS_EN, PRIMGEN_EN, wave32 (GS_W32_EN, bit 22), and the registers of a program with 19 units of exchange memory.
        ctx_at(&mut regs, VGT_SHADER_STAGES_EN, 0x10 | 0x20 | 0x2000 | 1 << 22);
        ctx_at(&mut regs, VGT_GS_OUT_PRIM_TYPE, 2);
        regs.sh[GS_RSRC2 as usize] |= 0x40 | 19 << 19;
        let spec = stages.vertex_spec(&regs, None).expect("the geometry set's stage");
        assert_eq!(spec.stage, StageKind::MeshGs(translate::MeshOut::Triangles));
        assert!(!spec.wave64 && spec.user_sgprs == 2 && spec.user_base == NGG_USER_BASE);
        assert_eq!(translate::meshgs::lds_dwords(spec.cs_rsrc2), 19 * 128);
        // The game file's object gives the same spec from the fields it holds (its RSRC2 value, wave size, output class).
        let rsrc2 = sh(&regs, GS_RSRC2);
        let rsrc1 = sh(&regs, GS_RSRC1);
        let mut file = file_mesh_spec(&DeviceFacts::default(), translate::MeshOut::Triangles, user_count(rsrc2), translate::meshgs::cs_rsrc2_of(rsrc2), false, None);
        file.float_mode = Some(translate::floatmode::FloatMode::from_rsrc1(StageKind::Vertex, rsrc1).with_excp(rsrc2 >> GS_EXCP_SHIFT));
        file.vgprs = Some(rdna::vgprs::Allocation::of_field(rsrc1, false).with_shared(rsrc2));
        assert_eq!(file.to_words(), spec.to_words());
        // EXCP_EN and SHARED_VGPR_CNT are the spec's too (the vertex stage's rule), and a trap handler with an exception enabled is refused by name.
        let mut shared = regs.clone();
        shared.sh[GS_RSRC2 as usize] = (shared.sh[GS_RSRC2 as usize] & !translate::RSRC2_TRAP_PRESENT) | 3 << 28 | 1 << GS_EXCP_SHIFT;
        let spec_shared = stages.vertex_spec(&shared, None).expect("shared VGPRs and EXCP_EN, no trap handler");
        assert_ne!(spec_shared.to_words(), spec.to_words());
        let mut file_shared = file_mesh_spec(&DeviceFacts::default(), translate::MeshOut::Triangles, user_count(sh(&shared, GS_RSRC2)), translate::meshgs::cs_rsrc2_of(sh(&shared, GS_RSRC2)), false, None);
        file_shared.float_mode = Some(translate::floatmode::FloatMode::from_rsrc1(StageKind::Vertex, rsrc1).with_excp(sh(&shared, GS_RSRC2) >> GS_EXCP_SHIFT));
        file_shared.vgprs = Some(rdna::vgprs::Allocation::of_field(rsrc1, false).with_shared(sh(&shared, GS_RSRC2)));
        assert_eq!(file_shared.to_words(), spec_shared.to_words());
        let mut trapped = shared.clone();
        trapped.sh[GS_RSRC2 as usize] |= translate::RSRC2_TRAP_PRESENT;
        assert_eq!(stages.vertex_spec(&trapped, None).unwrap_err().detail, EXCP_WITH_TRAP_HANDLER);
        // The base-instance form (5.1, `mesh_spec_takes_the_base_instance_slot`): the slot is the spec's, as the vertex stage's.
        let slotted = stages.vertex_spec(&regs, Some(3)).expect("a slot");
        assert_eq!(slotted.base_instance_sgpr, Some(NGG_USER_BASE + 3));
        assert_eq!(spec.base_instance_sgpr, None);
        let file_slotted = file_mesh_spec(&DeviceFacts::default(), translate::MeshOut::Triangles, user_count(rsrc2), translate::meshgs::cs_rsrc2_of(rsrc2), false, Some(3));
        assert_eq!(file_slotted.base_instance_sgpr, slotted.base_instance_sgpr);
        // Wave64 is the stage word's own bit; the output class is the register's, the two rectangle classes and the reserved values are named.
        let mut wave64 = regs.clone();
        ctx_at(&mut wave64, VGT_SHADER_STAGES_EN, 0x10 | 0x20 | 0x2000);
        assert!(stages.vertex_spec(&wave64, None).unwrap().wave64);
        for (value, want) in [(0, Ok(translate::MeshOut::Points)), (1, Ok(translate::MeshOut::Lines)), (3, Err("ngg_gs_out_prim_unsupported:rect")), (9, Err("ngg_gs_out_prim_unsupported:reserved"))] {
            let mut r = regs.clone();
            ctx_at(&mut r, VGT_GS_OUT_PRIM_TYPE, value);
            let got = stages.vertex_spec(&r, None).map(|s| s.stage).map_err(|e| e.detail);
            assert_eq!(got, want.map(StageKind::MeshGs), "OUTPRIM_TYPE {value}");
        }
        // The draw's words and the user words must fit the 32 dwords of the user area (24 + 10 do not).
        let mut over = regs.clone();
        over.sh[GS_RSRC2 as usize] = (over.sh[GS_RSRC2 as usize] & !(0x1F << 1)) | 24 << 1;
        assert_eq!(stages.vertex_spec(&over, None).unwrap_err().detail, "ngg_gs_user_words_over_record");
        // Any other stage word with GS_EN (ES_EN 0 with GS_EN and passthrough) is not the geometry set: the vertex stage's legacy refusal, as before.
        let mut legacy = regs.clone();
        ctx_at(&mut legacy, VGT_SHADER_STAGES_EN, vertex_word | 0x20);
        assert_eq!(stages.vertex_spec(&legacy, None).unwrap_err().detail, LEGACY_STAGE_ENABLED);
    }

    #[test]
    fn domain_preparation_keeps_pixel_stage_and_separates_plans() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let (arena, registry) = (Mem::new(true), Arc::new(registered()));
        let fragment = PROGRAM + 0x100;
        arena.put(fragment, &[0x7e00_0280, 0xf800_080f, 0, END_PGM]);
        let mut regs = draw_regs(TABLE);
        regs.sh[PS_PGM_LO as usize] = (fragment >> 8) as u32;
        regs.ctx[((SPI_SHADER_COL_FORMAT - 0x28000) / 4) as usize] = 9;
        let mem = StageMem { arena: &arena, images: &NoImages, sub: None, shaders: None };
        // The shared READER fixture loads a descriptor table and needs a refusal ring.
        // Domain shaders receive the patch interface instead, so keep this as a rejection.
        let mut reader = lane(&registry);
        reader.prepare_stages(&regs, &mem).unwrap();
        reader.tess_domain = true;
        let mut reason = None;
        let failed = reader.prepare_stages_with(&regs, &mem, (), |code, plan, spec, proved| {
            let out = lower_checked_stage(code, plan, spec, proved)?;
            if let Err(why) = &out {
                reason = Some(why.clone());
            }
            Ok(out)
        });
        assert!(failed.is_err());
        assert_eq!(reason.as_deref(), Some(translate::tess::TESS_EVAL_TABLE_ACCESS));

        // A position export with no table access is legal in both stages. Keep identical
        // code bytes so the analysis cache must distinguish the stage, not just the hash.
        let position = [0x7e00_0280, 0xf800_08cf, 0, END_PGM];
        arena.put(PROGRAM, &position);
        let simple = object_fixture::ShaderFixture::new(PROGRAM, &position, object_fixture::Header::Registered, DeviceFacts::default());
        let mut stages = lane(&simple);

        let (_, vertex, pixel) = stages.prepare_stages(&regs, &mem).unwrap();
        let (vertex, pixel) = (vertex.unwrap(), pixel.unwrap());
        assert_eq!(vertex.tr.spec.stage, StageKind::Vertex);
        assert_eq!(pixel.tr.spec.stage, StageKind::Fragment);

        // Run the same pre/post pair as prepare_tess_stages after it has admitted the hull.
        stages.tess_domain = true;
        let (_, domain, tess_pixel) = stages.prepare_stages(&regs, &mem).unwrap_or_else(|name| panic!("{name}: {:?}", stages.last_error));
        let (domain, tess_pixel) = (domain.unwrap(), tess_pixel.unwrap());
        assert_eq!(domain.tr.spec.stage, StageKind::TessEval);
        assert!(domain.tr.spec.bindless);
        assert_eq!(tess_pixel.tr.spec.stage, StageKind::Fragment);
        assert!(Arc::ptr_eq(&tess_pixel.tr, &pixel.tr));

        let spec = &vertex.tr.spec;
        let hash = vertex.code.hash;
        let key = |base| (hash, spec.user_sgprs, base);
        let mut mesh = spec.clone();
        mesh.stage = StageKind::MeshGs(translate::MeshOut::Triangles);
        let ordinary_base = plan_base(spec, false);
        let domain_base = plan_base(spec, true);
        let mesh_base = plan_base(&mesh, false);
        assert_eq!([ordinary_base, domain_base, mesh_base], [NGG_USER_BASE, NGG_USER_BASE | TESS_PLAN_KEY, NGG_USER_BASE | MESH_PLAN]);
        stages.plan(&vertex.code, spec.user_sgprs, mesh_base).unwrap();
        let ordinary_plan = stages.plans.get(&key(ordinary_base)).unwrap().as_ref().unwrap();
        let domain_plan = stages.plans.get(&key(domain_base)).unwrap().as_ref().unwrap();
        let mesh_plan = stages.plans.get(&key(mesh_base)).unwrap().as_ref().unwrap();
        assert!(Arc::ptr_eq(&ordinary_plan.plan, &vertex.tr.plan));
        assert!(Arc::ptr_eq(&domain_plan.plan, &domain.tr.plan));
        assert!(!Arc::ptr_eq(ordinary_plan, domain_plan));
        assert!(!Arc::ptr_eq(mesh_plan, domain_plan) && !Arc::ptr_eq(mesh_plan, ordinary_plan));
    }

    #[test]
    fn strict_depth_stage_preparation_caches_coverage_only_when_requested() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let (arena, registry) = (Mem::new(true), Arc::new(registered()));
        let fragment = PROGRAM + 0x100;
        // v_mov_b32 v0, 0; exp mrt0 v0, v0, v0, v0 done; s_endpgm (RDNA 2 ISA §11.1).
        arena.put(fragment, &[0x7e00_0280, 0xf800_080f, 0, END_PGM]);
        let mut regs = draw_regs(TABLE);
        regs.sh[PS_PGM_LO as usize] = (fragment >> 8) as u32;
        regs.ctx[((SPI_SHADER_COL_FORMAT - 0x28000) / 4) as usize] = 9; // 32_ABGR
        let mem = StageMem { arena: &arena, images: &NoImages, sub: None, shaders: None };
        let mut stages = lane(&registry);
        let live = stages.prepare(&regs, &mem).unwrap_or_else(|e| panic!("{e}: {:?}", stages.last_error));
        let live_pixel = live.pixel.as_ref().unwrap();
        assert!(matches!(live.vertex.cover, StageCover::Deferred));
        assert!(matches!(live_pixel.cover, StageCover::Deferred));
        assert!(stages.attachment_cover.is_none());

        let (vs, ps) = stages.color_opening_cover(&live).unwrap();
        assert!(matches!(vs, StageCover::Vertex(_)));
        assert!(matches!(ps, StageCover::Pixel(Ok(p)) if p.covers_color(0, 9, 15, 15)));
        assert!(matches!(live.vertex.cover, StageCover::Deferred));
        assert!(matches!(live_pixel.cover, StageCover::Deferred));
        let mut mismatch = stages.prepare(&regs, &mem).unwrap();
        mismatch.vertex.code_hash ^= 1;
        assert!(stages.color_opening_cover(&mismatch).is_none());

        let candidate = stages.prepare_depth_cover(&regs, &mem).unwrap();
        let pixel = candidate.pixel.unwrap();
        assert_eq!(pixel.code_hash, live_pixel.code_hash);
        assert!(matches!(pixel.cover, StageCover::Pixel(Ok(p)) if p.covers_color(0, 9, 15, 15) && !p.covers_color(1, 9, 15, 15)));
        let cache = stages.attachment_cover.as_ref().unwrap();
        assert_eq!((cache.vertex.len(), cache.pixel.len()), (1, 1));
        assert!(matches!(stages.prepare(&regs, &mem).unwrap().pixel.unwrap().cover, StageCover::Deferred));
    }

    fn decode(lane: &mut NativeStages, mem: &Mem, regs: &Regs) -> Result<NativeStage, &'static str> {
        match lane.prepare_stages(regs, &StageMem { arena: mem, images: &NoImages, sub: None, shaders: None }) {
            Ok((_, vs, _)) => Ok(vs.expect("a vertex stage")),
            Err(n) => Err(lane.last_error.unwrap_or(n)),
        }
    }

    /// What a stage is, as the lane takes it (the facts the decode gives, field by field).
    fn facts_of(s: &NativeStage) -> (u64, u64, Vec<Resolved>, Vec<(u64, u64)>, Vec<u32>) {
        (s.code.hash, s.tr.key, s.resources.clone(), s.reads.clone(), s.sgpr_data.clone())
    }

    /// Where the change matters: a second decode of the same draw is the memo's answer (the arena is not read for the
    /// descriptors again) and it equals what a fresh lane decodes.
    #[test]
    fn a_hit_returns_what_a_fresh_decode_returns() {
        let (mem, registry) = (Mem::new(true), Arc::new(registered()));
        let regs = draw_regs(TABLE);
        let mut warm = lane(&registry);
        let first = decode(&mut warm, &mem, &regs).expect("the reader prepares");
        assert!(!first.resources.is_empty() && !first.reads.is_empty(), "the decode read descriptors");
        let reads = mem.reads.get();
        let second = decode(&mut warm, &mem, &regs).unwrap();
        assert_eq!(mem.reads.get(), reads, "a hit reads nothing");
        let fresh = decode(&mut lane(&registry), &mem, &regs).unwrap();
        assert_eq!(facts_of(&second), facts_of(&fresh));
        assert_eq!(facts_of(&first), facts_of(&fresh));
        // (The start-instance form of the same stage shares the memo.)
        let reads = mem.reads.get();
        warm.indirect_vertex(&regs, &StageMem { arena: &mem, images: &NoImages, sub: None, shaders: None }, PROGRAM, 3).unwrap();
        assert_eq!(mem.reads.get(), reads);
    }

    /// One prepare takes the program it proved current once: its own read of the same address is that read (no second verdict), for that
    /// prepare only. Another address is not served by it, and once the prepare is over a change of the program's bytes is seen.
    #[test]
    fn a_program_proven_in_a_prepare_is_served_to_that_prepare_only() {
        let (mem, registry) = (Mem::new(true), Arc::new(registered()));
        let stage_mem = StageMem { arena: &mem, images: &NoImages, sub: None, shaders: None };
        let mut stages = lane(&registry);
        let proven = stages.program(&stage_mem, PROGRAM).unwrap();
        stages.proven_now = Some((PROGRAM, proven.clone()));
        let mut changed = READER;
        changed[7] = 0x7e04_0209;
        mem.put(PROGRAM, &changed);
        let reads = mem.reads.get();
        assert!(Arc::ptr_eq(&stages.program(&stage_mem, PROGRAM).unwrap(), &proven), "the prepare in progress keeps the code it proved");
        assert_eq!(mem.reads.get(), reads, "and asks the arena for nothing");
        // Another address is read for itself (here, none is registered there).
        assert!(stages.program(&stage_mem, PROGRAM + 0x800).is_err());
        // A prepare ends the proof: the next read sees the program's new bytes.
        stages.proven_now = None;
        let now = stages.program(&stage_mem, PROGRAM).unwrap();
        assert_ne!(now.hash, proven.hash, "a change of the code after the prepare is detected");
        assert!(mem.reads.get() > reads);
    }

    /// Whatever a prepare answers (here it refuses), no proof of its program outlives it.
    #[test]
    fn a_prepare_leaves_no_proven_program_behind() {
        let (mem, registry) = (Mem::new(true), Arc::new(registered()));
        let stage_mem = StageMem { arena: &mem, images: &NoImages, sub: None, shaders: None };
        let mut stages = lane(&registry);
        let proven = stages.program(&stage_mem, PROGRAM).unwrap();
        stages.proven_now = Some((PROGRAM, proven));
        let _ = stages.prepare_stages(&draw_regs(TABLE), &stage_mem);
        assert!(stages.proven_now.is_none());
    }

    /// An arena whose table page the CPU rewrote between reads: the save holds version A for submissions 2 to 4 and B for 5 to 6.
    struct Rewrote<'a> {
        mem: &'a Mem,
        holes: Vec<(String, u64)>,
        vers: Vec<crate::gpu::native_frame::savefmt::CpuVer>,
    }

    impl Arena for Rewrote<'_> {
        fn locate(&self, r: GuestRange) -> Result<crate::gpu::native_frame::issue::seam::BufRef, &'static str> {
            self.mem.locate(r)
        }
        fn read(&self, r: GuestRange, out: &mut [u8]) -> Result<(), &'static str> {
            self.mem.read(r, out)
        }
        fn save_hole(&self, r: GuestRange) -> Option<&str> {
            crate::gpu::native_frame::issue::arena::save_hole_of(&self.holes, r)
        }
        fn save_hole_besides(&self, r: GuestRange, kind: &str) -> Option<&str> {
            crate::gpu::native_frame::issue::arena::save_hole_besides_of(&self.holes, r, kind)
        }
        fn cpu_word(&self, sub: u32, addr: u64) -> Option<u32> {
            crate::gpu::native_frame::issue::arena::cpu_word_of(&self.vers, sub, addr)
        }
        fn content_stamp(&self) -> Option<u64> {
            self.mem.content_stamp()
        }
        fn unchanged_since(&self, ranges: &[(u64, u64)], stamp: u64) -> bool {
            self.mem.unchanged_since(ranges, stamp)
        }
    }

    fn table_version(first_sub: u32, last_sub: u32, buffer: u64, data: u32) -> crate::gpu::native_frame::savefmt::CpuVer {
        let mut bytes = vec![0u8; 4096];
        for (i, w) in vsharp(buffer, 64).iter().enumerate() {
            bytes[4 * i..4 * i + 4].copy_from_slice(&w.to_le_bytes());
        }
        bytes[0x10..0x14].copy_from_slice(&data.to_le_bytes());
        crate::gpu::native_frame::savefmt::CpuVer { page: TABLE, first_sub, last_sub, bytes }
    }

    /// Where the change matters: a page the CPU rewrote reads as the version of the draw's submission, and the memo does
    /// not answer one submission with another's. Must stay refused: no version for the submission, no submission, and
    /// another hole on the page.
    #[test]
    fn a_rewritten_page_decodes_as_its_submissions_version_and_the_memo_does_not_cross() {
        let (mem, registry) = (Mem::new(true), Arc::new(registered()));
        // (The frame-start bytes in `mem` are another descriptor: the decode must not take them.)
        let rewrote = "cpu_rewrote_between_reads".to_string();
        let mut arena = Rewrote { mem: &mem, holes: vec![(rewrote.clone(), TABLE)], vers: vec![table_version(2, 4, BUFFER + 0x400, 0xAAAA), table_version(5, 6, BUFFER + 0x800, 0xBBBB)] };
        let regs = draw_regs(TABLE);
        let at = |arena: &Rewrote, lane: &mut NativeStages, sub: Option<u32>| match lane.prepare_stages(&regs, &StageMem { arena, images: &NoImages, sub, shaders: None }) {
            Ok((_, vs, _)) => Ok(vs.expect("a vertex stage")),
            Err(n) => Err(lane.last_error.unwrap_or(n)),
        };
        let mut warm = lane(&registry);
        let a = at(&arena, &mut warm, Some(2)).expect("version A");
        let b = at(&arena, &mut warm, Some(5)).expect("version B");
        assert_ne!(facts_of(&a).2, facts_of(&b).2, "each submission is decoded on its own version");
        assert_ne!(facts_of(&a).4, facts_of(&b).4);
        // A hit for the same submission, and the same as a fresh decode.
        let a2 = at(&arena, &mut warm, Some(4)).unwrap();
        assert_eq!(facts_of(&a2).2, facts_of(&a).2);
        let fresh = at(&arena, &mut lane(&registry), Some(5)).unwrap();
        assert_eq!(facts_of(&fresh), facts_of(&b));
        // No version for the submission, no submission number: refused by name, whatever the memo holds.
        assert!(at(&arena, &mut warm, Some(9)).is_err());
        assert!(at(&arena, &mut warm, None).is_err());
        // Another hole on the page: never lifted by the versions.
        arena.holes.push(("read_after_cpu_wait".to_string(), TABLE));
        assert!(at(&arena, &mut lane(&registry), Some(2)).is_err());
    }

    /// A changed user register, a rewritten descriptor word and a rewritten data word each miss.
    #[test]
    fn a_changed_register_or_rewritten_descriptor_misses() {
        let (mem, registry) = (Mem::new(true), Arc::new(registered()));
        let mut warm = lane(&registry);
        let a = decode(&mut warm, &mem, &draw_regs(TABLE)).unwrap();
        let before = mem.reads.get();
        // Another table in the user data: another key.
        let b = decode(&mut warm, &mem, &draw_regs(OTHER_TABLE)).unwrap();
        assert!(mem.reads.get() > before, "a changed register is read for");
        assert_ne!(facts_of(&a).2, facts_of(&b).2);
        assert_eq!(facts_of(&b), facts_of(&decode(&mut lane(&registry), &mem, &draw_regs(OTHER_TABLE)).unwrap()));
        // The V# the key's pointer names is rewritten in the frame.
        mem.put(TABLE, &vsharp(BUFFER + 0x40, 16));
        let c = decode(&mut warm, &mem, &draw_regs(TABLE)).unwrap();
        assert_ne!(facts_of(&a).2, facts_of(&c).2);
        assert_eq!(facts_of(&c), facts_of(&decode(&mut lane(&registry), &mem, &draw_regs(TABLE)).unwrap()));
        // The scalar load's data word is rewritten.
        mem.put(TABLE + 0x10, &[0x4321]);
        let d = decode(&mut warm, &mem, &draw_regs(TABLE)).unwrap();
        assert_ne!(facts_of(&c).4, facts_of(&d).4);
        assert_eq!(facts_of(&d), facts_of(&decode(&mut lane(&registry), &mem, &draw_regs(TABLE)).unwrap()));
        // A write elsewhere in the frame changes nothing the key read: the entry stands.
        let before = mem.reads.get();
        mem.put(MEM + 0x3000, &[1, 2, 3]);
        let e = decode(&mut warm, &mem, &draw_regs(TABLE)).unwrap();
        assert_eq!(mem.reads.get(), before);
        assert_eq!(facts_of(&d), facts_of(&e));
    }

    fn decode_sub(lane: &mut NativeStages, mem: &Mem, regs: &Regs, sub: Option<u32>) -> Result<NativeStage, &'static str> {
        match lane.prepare_stages(regs, &StageMem { arena: mem, images: &NoImages, sub, shaders: None }) {
            Ok((_, vs, _)) => Ok(vs.expect("a vertex stage")),
            Err(n) => Err(lane.last_error.unwrap_or(n)),
        }
    }

    /// Where the change matters: a word on a rewritten page decodes to its submission's version; without a version, or
    /// with another hole kind on it, it is a named refusal; the memo does not answer across submissions.
    #[test]
    fn a_rewritten_page_decodes_to_the_submissions_version() {
        let (mem, registry) = (Mem::new(true), Arc::new(registered()));
        let regs = draw_regs(TABLE);
        mem.hole.set(Some("cpu_rewrote_between_reads"));
        let mut warm = lane(&registry);
        assert_eq!(decode_sub(&mut warm, &mem, &regs, None).err(), Some("desc_not_proven:cpu_rewrote_between_reads"));
        let a = decode_sub(&mut warm, &mem, &regs, Some(7)).expect("the version of submission 7 decodes");
        // Another submission, with no version of the page: refused again, not the memoed answer.
        assert_eq!(decode_sub(&mut warm, &mem, &regs, Some(8)).err(), Some("desc_not_proven:cpu_rewrote_between_reads"));
        // No hole at all: the same decode.
        mem.hole.set(None);
        assert_eq!(facts_of(&a), facts_of(&decode_sub(&mut lane(&registry), &mem, &regs, None).unwrap()));
        // Another kind on the page stays refused, whatever version exists.
        mem.hole.set(Some("read_after_cpu_wait"));
        assert_eq!(decode_sub(&mut lane(&registry), &mem, &regs, Some(7)).err(), Some("desc_not_proven:read_after_cpu_wait"));
    }

    /// A program the frame rewrites does not hit its old entry: its words are read again, and a write the registry's size
    /// or the word's page names is seen.
    #[test]
    fn a_rewritten_program_misses() {
        let (mem, registry) = (Mem::new(true), Arc::new(registered()));
        let regs = draw_regs(TABLE);
        let mut warm = lane(&registry);
        let a = decode(&mut warm, &mem, &regs).unwrap();
        // v_mov_b32 v2, s8 becomes v_mov_b32 v2, s9: another program, another hash.
        mem.put(PROGRAM + 4 * 7, &[0x7e040209]);
        let b = decode(&mut warm, &mem, &regs).unwrap();
        assert_ne!(a.code.hash, b.code.hash);
        assert_eq!(facts_of(&b), facts_of(&decode(&mut lane(&registry), &mem, &regs).unwrap()));
        // The game registers another shader object at the address: the registry's answer is part of the entry.
        let shorter = object_fixture::ShaderFixture::new(PROGRAM, &READER[..READER.len() - 1],
            object_fixture::Header::Registered, DeviceFacts::default());
        assert_ne!(registry.registry.lookup(PROGRAM), shorter.registry.lookup(PROGRAM));
        warm.registry = shorter.registry.clone();
        let c = decode(&mut warm, &mem, &regs);
        assert_eq!(c.map(|s| s.code.hash).ok(), decode(&mut lane(&shorter), &mem, &regs).map(|s| s.code.hash).ok());
    }

    /// An arena that keeps no stamps is read every time (nothing is remembered over its reads).
    #[test]
    fn an_arena_without_stamps_is_read_every_time() {
        let (mem, registry) = (Mem::new(false), Arc::new(registered()));
        let regs = draw_regs(TABLE);
        let mut warm = lane(&registry);
        let a = decode(&mut warm, &mem, &regs).unwrap();
        let reads = mem.reads.get();
        let b = decode(&mut warm, &mem, &regs).unwrap();
        assert!(mem.reads.get() > reads, "the descriptors are read again");
        assert_eq!(facts_of(&a), facts_of(&b));
    }

    #[test]
    fn fixtrem5_device_refusal_keeps_the_original_stage_lowering() {
        use crate::gpu::native_frame::issue::allwhy::what_if::translation_seal;
        use crate::gpu::offer::{Offer, Report};

        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        // RDNA EXP POS0, then S_ENDPGM. The fixed layout uses buffer device addresses.
        let words = [0xf800_08cf, 0x0302_0100, 0xbf81_0000];
        let code = rdna::decode_native_program(&words).unwrap();
        let spec = Spec { bindless: true, ..common_spec_of(&DeviceFacts::default(), StageKind::Vertex) };
        let plan = rdna::analysis::analyze_native(&code, spec.user_sgprs, spec.user_base, &Default::default());
        let at = compute::At { queue: 0, submit: 0, packet: 0, seq: 0 };
        let output = lower_stage(&code, &plan, &spec).unwrap();
        for offered in [false, true] {
            let mut report = Report::everything();
            report.features.buffer_device_address = offered;
            let offer = Offer::from_report(report);
            let accept = |out: &Output| stage_translation_offer(&out.spirv, spec.stage, &plan, Some(&offer), None);
            let native = accept(&output);
            assert_eq!(native.as_ref().is_ok(), offered);
            let candidate = translation_seal::lower(None, at, content_hash(&words), &code, &plan, &spec, "device admission fixture");
            let (result, stop) = candidate.into_stage_result(accept);
            assert_eq!(stop.is_none(), offered);
            assert_eq!(result.as_ref().err().map(|why| why.detail), native.as_ref().err().map(|why| why.detail));
            if let Ok(result) = result {
                assert_eq!(result.unwrap().spirv, output.spirv);
            }
        }
    }

    pub(super) fn audit_stage_resource_and_device_branches() {
        use crate::gpu::{
            native_frame::issue::allwhy::what_if::{
                Scope, wiftrans::record_stage, wiftrans_stage as site, witness_audit::collect,
            },
            offer::{Offer, Report},
        };
        use rspirv::spirv::{Capability, Op};

        let at = compute::At { queue: 0, submit: 0, packet: 0, seq: 0 };
        let mut scope = Scope::default();
        let mut witness = |marker, why| record_stage(&mut scope, at, 1, marker, None, why);

        let (mem, registry) = (Mem::new(true), Arc::new(registered()));
        let mut stages = lane(&registry);
        let stage_mem = StageMem { arena: &mem, images: &NoImages, sub: None, shaders: None };
        let regs = draw_regs(TABLE);
        let code = stages.program(&stage_mem, PROGRAM).unwrap();
        let mut vs = stages.vertex_spec(&regs, None).unwrap();
        let plan = stages.plan(&code, vs.user_sgprs, vs.user_base).unwrap();
        let user = stage_user(&regs, GS_USER_DATA, vs.user_sgprs);
        let saved = (vs.user_sgprs, vs.user_base);
        let (facts, marker) = predicate::result(stages.facts(&stage_mem, &code, &plan, user, PROGRAM, saved), site::PRE_FACTS);
        witness(marker, "-");
        let facts = facts.unwrap();
        witness(predicate::empty_table(&facts.stood), "-");
        let (payload, marker) = predicate::result(facts.sgpr.clone(), site::POST_PAYLOAD);
        assert!(payload.unwrap().loads.is_empty());
        witness(marker, "-");
        vs.resources = facts.spec_resources.clone();
        let (result, marker) = predicate::result(native_specs(&plan, &facts, &mut vs), site::PRE_NATIVE_SPECS);
        result.unwrap();
        witness(marker, "-");

        // The same native resource path with the pointer table outside its
        // recorded extent. No CPU read supplies that missing resource.
        mem.gap.set(Some((TABLE, 0x10)));
        mem.vers.changed(TABLE, TABLE + 0x10);
        let (result, marker) = predicate::result(stages.facts(&stage_mem, &code, &plan, user, PROGRAM, saved), site::PRE_FACTS);
        assert!(result.is_err());
        witness(marker, result.err().unwrap().detail);
        mem.gap.set(Some((TABLE + 0x10, 4)));
        mem.vers.changed(TABLE, TABLE + 0x14);
        let scalar_gap = stages.facts(&stage_mem, &code, &plan, user, PROGRAM, saved).unwrap();
        let (payload, marker) = predicate::result(scalar_gap.sgpr.clone(), site::POST_PAYLOAD);
        assert!(payload.is_err());
        witness(marker, payload.err().unwrap().detail);
        mem.gap.set(None);
        mem.vers.changed(TABLE, TABLE + 0x14);

        let fragment = PROGRAM + 0x100;
        // An unbounded SMEM index into an image descriptor table. The
        // ordinary run-all table fallback is the only way stage_pre passes.
        let load = 0xf000_0f08;
        mem.put(fragment, &[0xf40c_0200, 0x0400_0000, 0xbf8c_c07f, load, 4 << 8 | 2 << 16, END_PGM]);
        let mut table_regs = regs.clone();
        table_regs.sh[PS_PGM_LO as usize] = (fragment >> 8) as u32;
        table_regs.sh[PS_RSRC2 as usize] |= 3 << 1;
        table_regs.sh[PS_USER_DATA as usize] = OTHER_TABLE as u32;
        table_regs.sh[PS_USER_DATA as usize + 1] = (OTHER_TABLE >> 32) as u32;
        stages.set_run_all(true);
        let prepared = stages.stage_pre(StageKind::Fragment, &table_regs, &stage_mem, fragment, None).unwrap();
        assert_eq!(prepared.facts.stood, [compute::empty_image_table(OTHER_TABLE, cs_refusal::IMAGE_TABLE_EXTENT)]);
        witness(predicate::empty_table(&prepared.facts.stood), cs_refusal::IMAGE_TABLE_EXTENT);

        // RDNA2 MUBUF formatted loads with LDS (word 0 bit 16) and
        // TFE (word 1 bit 23). Only a plan that reaches the format gate
        // can witness its refusal.
        let mut format_refused = false;
        for (lds, tfe) in [(1 << 16, 0), (0, 1 << 23), (1 << 16, 1 << 23)] {
            let formatted = [0xe000_000c | lds, 0x8000_0000 | tfe, END_PGM];
            let code_bad = NativeStages::<super::super::images::NoDiag>::decode_words(formatted.to_vec(), content_hash(&formatted)).unwrap();
            let Ok(bad) = NativeStages::<super::super::images::NoDiag>::make_plan(&code_bad, 4, 0) else { continue };
            let (result, marker) = predicate::format(&bad);
            if result.err() == Some(translate::fmtplan::refusal::LDS_TFE) {
                format_refused = true;
                witness(marker, translate::fmtplan::refusal::LDS_TFE);
                let (result, marker) = predicate::result(native_specs(&bad, &facts, &mut vs), site::PRE_NATIVE_SPECS);
                assert_eq!(result, Err(translate::fmtplan::refusal::LDS_TFE));
                witness(marker, translate::fmtplan::refusal::LDS_TFE);
            }
        }
        assert!(format_refused);

        let mut ps = stages.pixel_spec(&regs).unwrap();
        ps.float_mode = None;
        let end = [END_PGM];
        let pops_end = [0xbf9e_0000]; // RDNA2 S_ENDPGM_ORDERED_PS_DONE.
        let mut lowered = None;
        for (words, fallback) in [(&end[..], true), (&pops_end[..], false)] {
            let code = NativeStages::<super::super::images::NoDiag>::decode_words(words.to_vec(), content_hash(words)).unwrap();
            let (error, marker) = predicate::pops_precedence(&code.insts, &ps, failed("plan_errors"));
            assert_eq!(error.detail == "plan_errors", fallback);
            witness(marker, error.detail);

            let plan = rdna::analysis::analyze_native(&code.insts, 0, 0, &Default::default());
            let (output, visit) = predicate::output(crate::gpu::offer_modes::translate_stage(&code.insts, &plan, &ps));
            witness(visit, "-");
            if fallback {
                lowered = Some(output.unwrap());
            } else {
                assert!(output.is_err());
                let (_, visit) = predicate::result(output, site::POST_TRANSLATION);
                witness(visit, "translate_failed");
            }
        }

        // SPIR-V OpCapability Float64 and VkPhysicalDeviceFeatures::
        // shaderFloat64. Use the real generated shader with that capability
        // declaration inserted before its first declaration.
        let mut spirv = lowered.unwrap().spirv;
        spirv.splice(5..5, [(2 << 16) | Op::Capability as u32, Capability::Float64 as u32]);
        for offered in [false, true] {
            // The translator declares other capabilities, including Int64
            // and image gather. Isolate the Float64 decision in this fixture.
            let mut report = Report::everything();
            report.features.shader_float64 = offered;
            let offer = Offer::from_report(report);
            let plan = rdna::analysis::analyze_native(&[], 0, 0, &Default::default());
            let (result, visit) = translation_offer(Some(&offer), || Some(&offer), &spirv, StageKind::Fragment, &plan);
            assert_eq!(
                result.as_ref().err().map(|error| error.detail),
                (!offered).then_some("capability_not_offered(Float64)"),
            );
            witness(visit, "-");
            let (_, visit) = predicate::result(result, site::POST_TRANSLATION);
            witness(visit, "-");
        }

        // MIMG DIM=1 names D2. The same shader and image specification
        // consume one matching D2 image or one incompatible 3D image.
        let load = [0xf000_0f08, 0x0000_0400, END_PGM];
        let code = NativeStages::<super::super::images::NoDiag>::decode_words(load.to_vec(), content_hash(&load)).unwrap();
        let plan = NativeStages::<super::super::images::NoDiag>::make_plan(&code, 8, 0).unwrap();
        assert_eq!(plan.images.len(), 1);
        let resource = plan.images[0].0;
        for dim in [ImageDim::D2, ImageDim::D3] {
            let mut spec = ps.clone();
            spec.resources.resize(resource + 1, ResSpec::Image { dim, class: NumClass::Float, depth: false });
            let result = stages.finish_stage_spec_observed::<true>(&regs, &code, &plan, &mut spec, &mut witness);
            assert_eq!(result.is_ok(), dim == ImageDim::D2);
        }
        collect(&scope);
    }

    /// The offsets in the SGPR block of the reader's two scalar loads: the V# (four dwords) and `s_load_dword s8, s[8:9], 0x10`.
    fn load_at(s: &NativeStage) -> (usize, usize) {
        let at = translate::load_offsets(&s.tr.plan);
        let one = s.tr.plan.loads.iter().position(|l| l.dwords == 1).expect("the one-dword load");
        let four = s.tr.plan.loads.iter().position(|l| l.dwords == 4).expect("the four-dword load");
        (at[four] as usize, at[one] as usize)
    }

    /// A gap still refuses the scalar load; a readable word uses the ordinary SGPR data block.
    #[test]
    fn a_scalar_load_word_that_is_a_gap_is_refused_by_name() {
        let registry = Arc::new(registered());
        let mem = Mem::new(true);
        mem.gap.set(Some((TABLE + 0x10, 4)));
        mem.vers.changed(TABLE + 0x10, TABLE + 0x14);
        let mut lane = lane(&registry);
        assert_eq!(decode(&mut lane, &mem, &draw_regs(TABLE)).err(), Some("arena_gap"));
        assert_eq!(lane.last_error, Some("arena_gap"));
        mem.gap.set(None);
        mem.vers.changed(TABLE + 0x10, TABLE + 0x14);
        assert!(decode(&mut lane, &mem, &draw_regs(TABLE)).unwrap().loads.is_empty());
    }

    /// The draw's scalar load is patched from the device. Its other scalar words keep their ordinary CPU data.
    #[test]
    fn a_scalar_load_word_a_shader_wrote_is_resolved_on_the_device() {
        struct Written<'a>(&'a Mem);
        impl Arena for Written<'_> {
            fn locate(&self, r: GuestRange) -> Result<crate::gpu::native_frame::issue::seam::BufRef, &'static str> {
                // (The arena holds the words the shader wrote, at a device address of its own.)
                Ok(crate::gpu::native_frame::issue::seam::BufRef { buffer: ash::vk::Buffer::null(), offset: 0, len: r.len })
            }
            fn read(&self, r: GuestRange, out: &mut [u8]) -> Result<(), &'static str> {
                assert!(!self.gpu_written(r), "GPU-written word was read by the CPU");
                self.0.read(r, out)
            }
            fn save_hole(&self, r: GuestRange) -> Option<&str> {
                self.0.save_hole(r)
            }
            fn gpu_written(&self, r: GuestRange) -> bool {
                r.base < TABLE + 0x14 && TABLE + 0x10 < r.base + r.len
            }
        }
        let (mem, registry) = (Mem::new(true), Arc::new(registered()));
        let arena = Written(&mem);
        let mut lane = lane(&registry);
        let made = lane.prepare_stages(&draw_regs(TABLE), &StageMem { arena: &arena, images: &NoImages, sub: None, shaders: None });
        let (pair, vertex, _) = made.unwrap_or_else(|e| panic!("{e}: {:?}", lane.last_error));
        let (four, one) = load_at(&vertex.unwrap());
        assert_eq!(pair.vertex.gpu_loads, [Job::load(Src::Chain(Chain { base: TABLE + 0x10, ops: Vec::new() }), 0, one as u32, 1)]);
        assert_eq!(pair.vertex.sgpr_data[four..four + 4], vsharp(BUFFER, 64));
    }

    #[test]
    fn draw_stage_prepares_the_full_extent_from_known_and_shader_written_image_tables() {
        struct ImageTableMem<'a> {
            mem: &'a Mem,
            gpu_entry: Option<u64>,
        }
        impl Arena for ImageTableMem<'_> {
            fn locate(&self, r: GuestRange) -> Result<crate::gpu::native_frame::issue::seam::BufRef, &'static str> {
                Ok(crate::gpu::native_frame::issue::seam::BufRef { buffer: ash::vk::Buffer::null(), offset: 0, len: r.len })
            }
            fn read(&self, r: GuestRange, out: &mut [u8]) -> Result<(), &'static str> {
                assert!(!self.gpu_written(r), "the CPU read a shader-written T#");
                self.mem.read(r, out)
            }
            fn save_hole(&self, r: GuestRange) -> Option<&str> {
                self.mem.save_hole(r)
            }
            fn gpu_written(&self, r: GuestRange) -> bool {
                self.gpu_entry.is_some_and(|at| r.base < at + 32 && at < r.base + r.len)
            }
        }
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let op = |table: &[(u16, &str)], name| u32::from(table.iter().find(|(_, n)| n.split('/').next() == Some(name)).unwrap().0);
        let sop2 = |name, b: u32| (2 << 30) | (op(rdna::tables::SOP2, name) << 23) | (2 << 16) | (b << 8) | 2;
        let load = (0x3c << 26) | (op(rdna::tables::MIMG, "image_load") << 18) | (0xf << 8) | (1 << 3);
        let fragment = PROGRAM + 0x100;
        for n in [65u32, 200] {
            let mem = Mem::new(false);
            // s_min_u32 s2,s2,n-1; s_lshl_b32 s2,s2,5; s_load_dwordx8 s[8:15],s[0:1],s2; s_waitcnt; image_load; s_endpgm.
            mem.put(fragment, &[sop2("s_min_u32", 255), n - 1, sop2("s_lshl_b32", 133), 0xf40c_0200, 0x0400_0000, 0xbf8c_c07f, load, 4 << 8 | 2 << 16, END_PGM]);
            for k in 0..n {
                mem.put(TABLE + 32 * u64::from(k), &[0x1000 + k, 1 << 20, 0, 9 << 28, 0, 0, 0, 0]);
            }
            let last = TABLE + 32 * u64::from(n - 1);
            let mut regs = draw_regs(TABLE);
            regs.sh[PS_PGM_LO as usize] = (fragment >> 8) as u32;
            regs.sh[PS_RSRC2 as usize] |= 3 << 1;
            regs.sh[PS_USER_DATA as usize] = TABLE as u32;
            regs.sh[PS_USER_DATA as usize + 1] = (TABLE >> 32) as u32;
            regs.sh[PS_USER_DATA as usize + 2] = n - 1;
            for gpu in [false, true] {
                let arena = ImageTableMem { mem: &mem, gpu_entry: gpu.then_some(last) };
                let registry = Arc::new(registered());
                let mut stages = lane(&registry);
                let stage = stages.pixel_stage(&regs, &StageMem { arena: &arena, images: &NoImages, sub: None, shaders: None }).unwrap().unwrap();
                let (res, resource) = stage.tr.plan.resources.iter().enumerate().find(|(_, r)| r.kind == ResKind::ImageTable).unwrap();
                assert_eq!(resource.proven_extent, Some(32 * n));
                let io = stage.io();
                assert!(io.table_layouts[res].is_some());
                let (_, backing, _) = stage.tr.plan.table_backings[0];
                assert_eq!(io.buffer(backing).unwrap().0, GuestRange { base: TABLE, len: 32 * u64::from(n) });
                if gpu {
                    let g = stage.gpu.iter().find(|g| g.res == res).unwrap();
                    assert!(g.table && stage.tr.spec.bindless);
                    assert_eq!(stage.tr.spec.resources[res], ResSpec::Image { dim: ImageDim::D2, class: NumClass::Any, depth: false });
                    assert_eq!(g.words.len(), 8 * n as usize);
                    for j in 0..8 {
                        assert_eq!(g.words[8 * (n as usize - 1) + j], Src::Chain(Chain { base: last + 4 * j as u64, ops: vec![super::super::resolve::Op::Deref32(0)] }));
                    }
                } else {
                    let Resolved::ImageTable(entries) = &stage.resources[res] else { panic!("missing image table") };
                    assert_eq!(entries.len(), n as usize);
                    assert_eq!(entries.last().unwrap().as_ref().unwrap().raw[0], 0x1000 + n - 1);
                }
            }
        }
    }

    #[test]
    fn a_draw_table_rebind_uses_the_current_target_view_and_never_the_pointer_slot_view() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let mem = Mem::new(true);
        let fragment = PROGRAM + 0x100;
        let target = TABLE + 64;
        let opcode = |table: &[(u16, &str)], name| u32::from(table.iter().find(|(_, n)| n.split('/').next() == Some(name)).unwrap().0);
        let sop2 = |name, b: u32| (2 << 30) | (opcode(rdna::tables::SOP2, name) << 23) | (2 << 16) | (b << 8) | 2;
        let image_load = (0x3c << 26) | (opcode(rdna::tables::MIMG, "image_load") << 18) | (0xf << 8) | (1 << 3);
        let prefix = [
            // s_buffer_load_dwordx2 s[16:17], s[0:3], 8; s_buffer_load_dword s18, s[4:7], 0; s_waitcnt.
            (0x3d << 26) | (9 << 18) | (16 << 6), (u32::from(rdna::OP_NULL) << 25) | 8,
            (0x3d << 26) | (8 << 18) | (18 << 6) | 2, u32::from(rdna::OP_NULL) << 25, 0xbf8c_c07f,
        ];
        let suffix = [sop2("s_lshl_b32", 133), 0xf40c_0208, 0x0400_0000, 0xbf8c_c07f, image_load, 4 << 8 | 2 << 16, END_PGM];
        let mut words = prefix.into_iter().chain(suffix).collect::<Vec<_>>();
        mem.put(fragment, &words);
        mem.put(TABLE + 8, &[target as u32, (target >> 32) as u32]);
        for k in 0..4 {
            mem.put(target + 32 * u64::from(k), &[0x1000 + k, 1 << 20, 0, 9 << 28, 0, 0, 0, 0]);
        }
        let mut regs = draw_regs(TABLE);
        regs.sh[PS_PGM_LO as usize] = (fragment >> 8) as u32;
        regs.sh[PS_RSRC2 as usize] |= 8 << 1;
        let user = PS_USER_DATA as usize;
        regs.sh[user..user + 4].copy_from_slice(&vsharp(TABLE, 10 * 32));
        let registry = Arc::new(registered());
        let mut stages = lane(&registry);
        let stage_mem = StageMem { arena: &mem, images: &NoImages, sub: None, shaders: None };
        let table_len = |stage: &NativeStage| {
            let (_, backing, _) = stage.tr.plan.table_backings[0];
            let res = stage.tr.plan.resources.iter().position(|r| r.kind == ResKind::ImageTable).unwrap();
            let Resolved::ImageTable(entries) = &stage.resources[res] else { panic!("missing table") };
            assert_eq!(stage.io().buffer(backing).unwrap().0.len, entries.len() as u64 * 32);
            entries.len()
        };
        for (view, bytes, expected) in [(TABLE + 32, 4 * 32 + 31, 3), (TABLE + 32, 3 * 32, 2)] {
            regs.sh[user + 4..user + 8].copy_from_slice(&vsharp(view, bytes));
            let stage = stages.pixel_stage(&regs, &stage_mem).unwrap().unwrap();
            assert_eq!(table_len(&stage), expected);
        }
        regs.sh[user + 4..user + 8].copy_from_slice(&vsharp(OTHER_TABLE, 256));
        let refusal = stages.pixel_stage(&regs, &stage_mem).err().expect("source-only pointer must refuse");
        assert_eq!((refusal.name, refusal.addr), (cs_refusal::IMAGE_TABLE_EXTENT, Some(target)));
        stages.set_run_all(true);
        assert_eq!(table_len(&stages.pixel_stage(&regs, &stage_mem).unwrap().unwrap()), 0);
        assert_eq!(stages.stand_ins(), [compute::empty_image_table(target, cs_refusal::IMAGE_TABLE_EXTENT)]);

        // The complete four-entry shader proof works with the same pointer and no target declaration.
        words.insert(prefix.len(), sop2("s_and_b32", 131));
        mem.put(fragment, &words);
        let stage = lane(&registry).pixel_stage(&regs, &stage_mem).unwrap().unwrap();
        assert_eq!(table_len(&stage), 4);
    }

    #[test]
    fn an_unbounded_draw_table_names_the_refusal_and_run_all_reads_no_entries() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let mem = Mem::new(true);
        let fragment = PROGRAM + 0x100;
        let load = (0x3c << 26) | (0xf << 8) | (1 << 3);
        // s_load_dwordx8 s[8:15],s[0:1],s2; s_waitcnt; image_load; s_endpgm.
        mem.put(fragment, &[0xf40c_0200, 0x0400_0000, 0xbf8c_c07f, load, 4 << 8 | 2 << 16, END_PGM]);
        mem.refuse(Some((OTHER_TABLE, 0x800)));
        let mut regs = draw_regs(TABLE);
        regs.sh[PS_PGM_LO as usize] = (fragment >> 8) as u32;
        regs.sh[PS_RSRC2 as usize] |= 3 << 1;
        regs.sh[PS_USER_DATA as usize] = OTHER_TABLE as u32;
        regs.sh[PS_USER_DATA as usize + 1] = (OTHER_TABLE >> 32) as u32;
        let registry = Arc::new(registered());
        let mut stages = lane(&registry);
        let sm = StageMem { arena: &mem, images: &NoImages, sub: None, shaders: None };
        let refusal = stages.pixel_stage(&regs, &sm).err().expect("strict refusal");
        assert_eq!((refusal.name, refusal.addr), (cs_refusal::IMAGE_TABLE_EXTENT, Some(OTHER_TABLE)));
        assert_eq!(stages.take_table_census(), None);

        let mut stages = NativeStages::<super::super::issue::allwhy::ReplayCensus>::with_objects(
            false, DeviceFacts::default(), registry.registry.clone(), Arc::new(MappedObjects::default()),
        );
        assert_eq!(stages.pixel_stage(&regs, &sm).err().unwrap().name, cs_refusal::IMAGE_TABLE_EXTENT);
        let before = mem.reads.get();
        assert_eq!(stages.pixel_stage(&regs, &sm).err().unwrap().name, cs_refusal::IMAGE_TABLE_EXTENT);
        assert_eq!(mem.reads.get(), before, "the memoized refusal needs no descriptor reads");
        assert_eq!(stages.take_table_census().unwrap().rows().last(), Some(("image_table_extent_refused", 2)));
        assert_eq!(stages.take_table_census(), Some(Default::default()));
        stages.set_run_all(true);
        let stage = stages.pixel_stage(&regs, &sm).unwrap().unwrap();
        let before = mem.reads.get();
        assert_eq!(stages.stand_ins(), [compute::empty_image_table(OTHER_TABLE, cs_refusal::IMAGE_TABLE_EXTENT)]);
        stages.stand_now.clear(); // The actual draw entry clears the preceding command's notes.
        assert!(stages.pixel_stage(&regs, &sm).unwrap().is_some());
        assert_eq!(mem.reads.get(), before, "the memoized tainted result needs no descriptor reads");
        assert_eq!(stages.take_table_census().unwrap().rows().last(), Some(("image_table_extent_refused", 2)));
        let res = stage.tr.plan.resources.iter().position(|r| r.kind == ResKind::ImageTable).unwrap();
        assert_eq!(stage.tr.plan.resources[res].proven_extent, None);
        assert!(matches!(&stage.resources[res], Resolved::ImageTable(entries) if entries.is_empty()));
        let (_, backing, _) = stage.tr.plan.table_backings[0];
        assert_eq!(stage.io().buffer(backing).unwrap().0.len, 0);
        assert!(stage.gpu.iter().all(|g| g.res != res));
        assert_eq!(stages.stand_ins(), [compute::empty_image_table(OTHER_TABLE, cs_refusal::IMAGE_TABLE_EXTENT)]);
    }

    /// Where it must change nothing: a block made of proven words only holds the user data, the loaded word and the
    /// code address, as before.
    #[test]
    fn a_block_of_proven_words_is_the_same_data() {
        let (mem, registry) = (Mem::new(true), Arc::new(registered()));
        let s = decode(&mut lane(&registry), &mem, &draw_regs(TABLE)).unwrap();
        let (four, one) = load_at(&s);
        assert_eq!(s.sgpr_data[one], 0x1234);
        assert_eq!(s.sgpr_data[four..four + 4], vsharp(BUFFER, 64));
        assert_eq!(s.sgpr_data[..2], [TABLE as u32, (TABLE >> 32) as u32]);
        let cb = translate::code_base_offset(&s.tr.plan) as usize;
        assert_eq!(s.sgpr_data[cb..cb + 2], [PROGRAM as u32, (PROGRAM >> 32) as u32]);
        // The vertex stage's one form has the clip control dword after its blocks (`Spec::clip_planes`); the draw adds the bind
        // block, the table block and that dword (`draw.rs`), so the stage's own data is the SGPR data only.
        assert_eq!(s.sgpr_data.len(), translate::sgpr_data_dwords(&s.tr.plan) as usize);
    }

    /// A refusal is kept with the ranges it tried, the refused read's included: the same answer without reading, and
    /// the draw prepares once the range is readable again.
    #[test]
    fn a_refusal_stands_until_its_range_changes() {
        let (mem, registry) = (Mem::new(true), Arc::new(registered()));
        let regs = draw_regs(TABLE);
        let mut warm = lane(&registry);
        mem.refuse(Some((TABLE, 0x20)));
        let first = decode(&mut warm, &mem, &regs).err().expect("the descriptor read is refused");
        let reads = mem.reads.get();
        assert_eq!(decode(&mut warm, &mem, &regs).err(), Some(first));
        assert_eq!(mem.reads.get(), reads, "the refusal is remembered");
        mem.refuse(None);
        assert!(decode(&mut warm, &mem, &regs).is_ok(), "the range is readable again");
    }

    #[test]
    fn page_versions_name_what_changed_after_a_stamp() {
        let v = PageVersions::default();
        let s0 = v.stamp();
        assert!(v.unchanged(&[(0x1000, 0x100)], s0));
        v.changed(0x2000, 0x2004);
        assert!(v.unchanged(&[(0x1000, 0x100)], s0), "another page");
        assert!(!v.unchanged(&[(0x1ff0, 0x20)], s0), "a range that reaches the changed page");
        let s1 = v.stamp();
        assert!(v.unchanged(&[(0x2000, 0x10)], s1), "a change before the stamp");
        v.changed(0x10_0000, 0x10_0000 + (2 << 20));
        assert!(!v.unchanged(&[(0x5000_0000, 4)], s1), "a bulk change counts for everything");
        let s2 = v.stamp();
        v.changed_all();
        assert!(!v.unchanged(&[], s2), "a new frame");
        assert!(v.unchanged(&[(0x2000, 4)], v.stamp()));
    }

    /// The capture tools' stage decode (the store input, the census, the sheet) has no write-back marks in any stage form, with no
    /// device: a graphics stage in the plain form and in the base-instance form of a slot, and the stage's user-word dependence
    /// the capture asks of it. The draw has no pixel program (`None`).
    #[test]
    fn the_capture_decode_of_a_graphics_stage_has_no_marks_and_needs_no_device() {
        let (mem, registry) = (Mem::new(false), Arc::new(registered()));
        let regs = draw_regs(TABLE);
        let mem = StageMem { arena: &mem, images: &NoImages, sub: None, shaders: None };
        let mut lane = lane(&registry);
        let plain = lane.vertex_stage(&regs, &mem, None).unwrap_or_else(|e| panic!("{e:?}"));
        let slotted = lane.vertex_stage(&regs, &mem, Some(2)).unwrap_or_else(|e| panic!("{e:?}"));
        for stage in [&plain, &slotted] {
            assert!(!stage.tr.spec.has_marks(), "the stage's spec carries a marks field");
            assert_eq!(stage.tr.spec.stage, StageKind::Vertex);
        }
        assert_eq!(plain.tr.spec.base_instance_sgpr, None);
        assert_eq!(slotted.tr.spec.base_instance_sgpr, Some(NGG_USER_BASE + 2));
        // The reader loads through the pointer in user words 0 and 1 (s8, s9 of the NGG stage): the CPU needs them, not word 5.
        assert!(plain.uses_user_word(0) && plain.uses_user_word(1) && !plain.uses_user_word(5));
        assert!(lane.pixel_stage(&regs, &mem).unwrap().is_none());
    }

    /// Rows desc-0155 and desc-0157 (RDNA2 ISA 8.1.8, Table 37): a V# with TYPE (word 3 bits 31:30) other than 0, or a bit among word 3 bits 20:19 and 25
    /// that no source lists, is refused by name for every buffer the stage reads (this one is read by an untyped `buffer_load_dword`), in a draw and
    /// in a dispatch; the listed fields that change nothing (RESOURCE_LEVEL bit 24, LLC_NOALLOC bits 27:26, CACHE_SWIZZLE word 1 bit 30) decode as before.
    #[test]
    fn a_v_sharp_with_a_type_or_an_unlisted_bit_is_refused_for_every_buffer_a_stage_reads() {
        const COMPUTE: [u32; 9] = [0xf4080100, 0xfa000000, 0xf4000080, 0xfa000010, 0xbf8cc07f, 0xe0301000, 0x80010100, 0x7e040202, END_PGM];
        let registry = Arc::new(registered());
        let draw = draw_regs(TABLE);
        let mut dispatch = Regs::new();
        dispatch.sh[compute::REG_PGM_LO as usize] = (PROGRAM >> 8) as u32;
        dispatch.sh[compute::REG_RSRC2 as usize] = 2 << 1;
        dispatch.sh[compute::REG_USER_DATA as usize] = TABLE as u32;
        dispatch.sh[compute::REG_USER_DATA as usize + 1] = (TABLE >> 32) as u32;
        let cases: [(u32, Option<&str>); 12] = [
            (0, None),
            (1 << 30, Some("buffer_type_not_buffer")),
            (2 << 30, Some("buffer_type_not_buffer")),
            (3 << 30, Some("buffer_type_not_buffer")),
            (1 << 19, Some("buffer_words_unmapped")),
            (1 << 20, Some("buffer_words_unmapped")),
            (1 << 25, Some("buffer_words_unmapped")),
            (3 << 30 | 1 << 25, Some("buffer_type_not_buffer")),
            (1 << 24, None),
            (3 << 26, None),
            (1 << 24 | 3 << 26, None),
            (0, None),
        ];
        // (covdesc2v2, COVDESC-0045: a stage that can name a lane decodes a V# no source decides as an undecided one, unbound, and the lane that
        // runs an access through it names the same refusal; so the name is the decode's refusal or the undecided V#'s.)
        let undecided_name = |resources: &[Resolved]| resources.iter().find_map(|r| match r { Resolved::Buffer(v) => crate::gpu::native_frame::fmtbuf::deferred_name(v), _ => None });
        for (extra, want) in cases {
            let mem = Mem::new(false);
            let mut w = vsharp(BUFFER, 64);
            w[3] |= extra;
            mem.put(TABLE, &w);
            // The draw (the vertex stage of the reader).
            let got = decode(&mut lane(&registry), &mem, &draw);
            let got = match &got { Err(e) => Some(*e), Ok(s) => undecided_name(&s.resources) };
            assert_eq!(got, want, "draw, word 3 | {extra:#x}");
            if want.is_none() {
                let s = decode(&mut lane(&registry), &mem, &draw).unwrap();
                assert!(matches!(s.resources.as_slice(), [Resolved::Buffer(v)] if v.base == BUFFER && v.num_records == 64 && v.raw[3] == w[3]), "word 3 | {extra:#x}");
            }
            // The dispatch (the same table through the compute stage's user data).
            mem.put(PROGRAM, &COMPUTE);
            let sm = StageMem { arena: &mem, images: &NoImages, sub: None, shaders: None };
            let got = lane(&registry).dispatch_stage(&dispatch, &sm);
            assert_eq!(got.as_ref().err().map(|e| e.detail).or_else(|| undecided_name(&got.as_ref().unwrap().resources)), want, "dispatch, word 3 | {extra:#x}");
            if want.is_none() {
                assert!(matches!(got.unwrap().resources.as_slice(), [Resolved::Buffer(v)] if v.base == BUFFER && v.raw[3] == w[3]), "word 3 | {extra:#x}");
            }
        }
        // CACHE_SWIZZLE (word 1 bit 30) alone is read and ignored too.
        let mem = Mem::new(false);
        let mut w = vsharp(BUFFER, 64);
        w[1] |= 1 << 30;
        mem.put(TABLE, &w);
        assert!(decode(&mut lane(&registry), &mem, &draw).is_ok());
    }

    /// A dispatch's program and descriptors are decoded natively too (no translation, no device): the same table the draw reads,
    /// through the dispatch's own user data, one resource a V#.
    #[test]
    fn the_capture_decode_of_a_dispatch_reads_the_program_and_its_descriptors() {
        // s_load_dwordx4 s[4:7], s[0:1], 0; s_load_dword s2, s[0:1], 0x10; buffer_load_dword v1, v0, s[4:7]; v_mov_b32 v2, s2; s_endpgm
        // (a compute wave's user data starts at s0).
        const COMPUTE: [u32; 9] = [0xf4080100, 0xfa000000, 0xf4000080, 0xfa000010, 0xbf8cc07f, 0xe0301000, 0x80010100, 0x7e040202, END_PGM];
        let (mem, registry) = (Mem::new(false), Arc::new(registered()));
        mem.put(PROGRAM, &COMPUTE);
        let mut regs = Regs::new();
        regs.sh[compute::REG_PGM_LO as usize] = (PROGRAM >> 8) as u32;
        regs.sh[compute::REG_RSRC2 as usize] = 2 << 1;
        regs.sh[compute::REG_USER_DATA as usize] = TABLE as u32;
        regs.sh[compute::REG_USER_DATA as usize + 1] = (TABLE >> 32) as u32;
        assert_eq!(compute_addr(&regs), PROGRAM);
        let mem = StageMem { arena: &mem, images: &NoImages, sub: None, shaders: None };
        let mut lane = lane(&registry);
        let d = lane.dispatch_stage(&regs, &mem).unwrap_or_else(|e| panic!("{e:?}"));
        assert_eq!(d.code.words, COMPUTE);
        assert_eq!(d.resources.len(), d.plan.resources.len());
        assert!(matches!(d.resources.as_slice(), [Resolved::Buffer(v)] if v.base == BUFFER), "{:?}", d.resources.len());
        assert!(!d.reads.is_empty());
        // More user data than the dispatch lane takes is its refusal, as it is there.
        regs.sh[compute::REG_RSRC2 as usize] = 17 << 1;
        assert_eq!(lane.dispatch_stage(&regs, &mem).err().map(|e| e.detail), Some("dispatch_user_sgprs"));
    }

    /// The registers of a draw's stencil state: DB_SHADER_CONTROL, DB_DEPTH_CONTROL, DB_STENCIL_CONTROL, DB_STENCIL_INFO and DB_DEPTH_VIEW.
    fn stencil_regs(shader_control: u32, depth_control: u32, stencil_control: u32, stencil_info: u32, depth_view: u32) -> Regs {
        // The values every saved command stream sends for the stage interface (the raster state and stage tables' `Only` values), then the
        // registers the decision under test reads.
        let mut regs = iface_baseline();
        for (a, v) in [(0x2880C, shader_control), (0x28800, depth_control), (0x2842C, stencil_control), (0x28044, stencil_info), (0x28008, depth_view)] {
            regs.ctx[((a - 0x28000) / 4) as usize] = v;
        }
        regs
    }

    /// The modes of a made-up device report that does or does not offer VK_EXT_shader_stencil_export (the rest as the report gives it).
    fn modes_offering(stencil_export: bool) -> crate::gpu::offer_modes::Modes {
        use crate::gpu::offer::{Offer, Report};
        let mut report = Report::everything();
        if !stencil_export {
            report.extensions.remove("VK_EXT_shader_stencil_export");
        }
        let float = crate::gpu::spirv_code::FloatFacts::NONE;
        crate::gpu::offer_modes::modes(&Offer::from_report(report), &float)
    }

    /// The draw states the old rule tried: stencil test off, no plane, a compare that reads the reference, ALWAYS with every operation KEEP,
    /// with an operation REPLACE (either face), and a read-only stencil view.
    fn stencil_states() -> Vec<(u32, u32, u32, u32)> {
        const PLANE: u32 = 1;
        const ENABLE: u32 = 1;
        const ALWAYS: u32 = ENABLE | 1 << 7 | 7 << 8 | 7 << 20;
        const EQUAL: u32 = ENABLE | 1 << 7 | 2 << 8 | 7 << 20;
        const REPLACE_TEST: u32 = 3 << 4;
        const STENCIL_READ_ONLY: u32 = 1 << 25;
        vec![
            (0, 0, PLANE, 0),
            (2 | 4, 0x321, PLANE, 0),
            (EQUAL, 0, 0, 0),
            (EQUAL, 0, PLANE, 0),
            (ENABLE, 0, PLANE, 0),
            (ALWAYS, 0, PLANE, 0),
            (ALWAYS, REPLACE_TEST, PLANE, 0),
            (ALWAYS, REPLACE_TEST << 12, PLANE, 0),
            (ENABLE | 7 << 8 | 7 << 20, 0, PLANE, 0),
            (ALWAYS, REPLACE_TEST, PLANE, STENCIL_READ_ONLY),
            (EQUAL, REPLACE_TEST, PLANE, STENCIL_READ_ONLY),
        ]
    }

    /// The stencil export is kept or dropped by the device's offer alone: where the registers say the program exports a stencil value
    /// (bit 1, bit 2 or both of DB_SHADER_CONTROL) the spec drops it on a device that does not offer it and keeps it on one that does, in
    /// every draw state alike (the state that used to decide it no longer does); a program with no export has the same spec, words and
    /// hash on both devices and in every state. Every value of the two bits and of the bits around them.
    #[test]
    fn the_stencil_export_is_kept_or_dropped_by_the_device_offer_not_the_draw() {
        let stages = NativeStages::with_device(false, DeviceFacts::default());
        let (offered, withheld) = (modes_offering(true), modes_offering(false));
        let hash = |s: &Spec| {
            let mut h = std::collections::hash_map::DefaultHasher::new();
            s.hash(&mut h);
            h.finish()
        };
        for dsc in [2u32, 4, 6, 2 | 1, 4 | 1 << 6, 6 | 1 | 1 << 6 | 1 << 12, 2 | 1 << 12, 6 | 1 << 12] {
            let mut first: Option<(Spec, Spec)> = None;
            for (dctl, sctl, info, view) in stencil_states() {
                let regs = stencil_regs(dsc, dctl, sctl, info, view);
                let (kept, dropped) = (stages.pixel_spec_with(&regs, &offered).unwrap(), stages.pixel_spec_with(&regs, &withheld).unwrap());
                assert!(!kept.stencil_dropped && dropped.stencil_dropped, "dsc {dsc:#x} dctl {dctl:#x} sctl {sctl:#x} info {info} view {view:#x}");
                // Only the bit differs, so the words and the hash differ on the device that drops it, and the early-test fields are the registers'.
                let (mut a, b) = (kept.clone(), dropped.clone());
                a.stencil_dropped = true;
                assert_eq!(a, b);
                assert_ne!((kept.to_words(), hash(&kept)), (dropped.to_words(), hash(&dropped)));
                assert_eq!(kept.early_tests, dsc & (1 << 12) != 0);
                assert_eq!(dropped.early_tests, kept.early_tests);
                // One spec per device whatever the draw states.
                match &first {
                    None => first = Some((kept, dropped)),
                    Some((k, d)) => assert_eq!((&kept.to_words(), &dropped.to_words()), (&k.to_words(), &d.to_words()), "dsc {dsc:#x}: the draw state changed the spec"),
                }
            }
        }
        // No stencil export in the registers (bits 1 and 2 clear: nothing, depth only, mask and kill bits): the same spec on both devices
        // and in every state, with the words and hash it always had.
        for dsc in [0u32, 1, 1 << 6, 1 << 7 | 1 << 8, 1 << 12, 0x10, 0x50, 0x810, 0x1410, 0x0600] {
            let mut first: Option<Spec> = None;
            for (dctl, sctl, info, view) in stencil_states() {
                let regs = stencil_regs(dsc, dctl, sctl, info, view);
                let (mut kept, mut dropped) = (stages.pixel_spec_with(&regs, &offered).unwrap(), stages.pixel_spec_with(&regs, &withheld).unwrap());
                assert!(!kept.stencil_dropped && !dropped.stencil_dropped, "dsc {dsc:#x}");
                // (`early_ok` is the draw's own state: whether it writes depth or stencil. It is what it was and is not the decision under test.)
                (kept.early_ok, dropped.early_ok) = (false, false);
                assert_eq!((&kept, kept.to_words(), hash(&kept)), (&dropped, dropped.to_words(), hash(&dropped)));
                match &first {
                    None => first = Some(kept),
                    Some(k) => assert_eq!((&kept, kept.to_words(), hash(&kept)), (k, k.to_words(), hash(k)), "dsc {dsc:#x}"),
                }
            }
        }
        // No device (the modes of no device): nothing is dropped, the program is translated as it writes it.
        let none = stages.pixel_spec_with(&stencil_regs(6, 0, 0, 1, 0), &crate::gpu::offer_modes::Modes::NONE).unwrap();
        assert!(!none.stencil_dropped);
    }

    /// The module form per device, from the live decode: a program with a Z export of depth, stencil and mask has the export in its module
    /// on a made-up device that offers VK_EXT_shader_stencil_export and none on one that does not, the same module for every draw state;
    /// the device that does not offer it never refuses the module for the capability (it declares none), and the module with the export is
    /// the one it refuses by name; a program with no stencil export is the same module on both devices. (The draw that consumes the exported
    /// reference is refused by `targets::decode`, tested there.)
    #[test]
    fn a_program_has_one_module_per_device() {
        use crate::gpu::offer::{Offer, Report};
        let mut report_without = Report::everything();
        report_without.extensions.remove("VK_EXT_shader_stencil_export");
        let (offer_without, offer_with) = (Offer::from_report(report_without), Offer::from_report(Report::everything()));
        let (offered, withheld) = (modes_offering(true), modes_offering(false));
        let stages = NativeStages::with_device(false, DeviceFacts::default());
        let module = |words: &[u32], regs: &Regs, modes: &crate::gpu::offer_modes::Modes| {
            let code = rdna::decode_program(words).unwrap();
            let plan = rdna::analysis::analyze(&code, 0, 0);
            let spec = stages.pixel_spec_with(regs, modes).unwrap();
            translate::translate(&code, &plan, &spec).unwrap().spirv
        };
        // A pixel program: one Z export of depth, stencil and mask (`export done vm target 8 en 0x7`), then s_endpgm.
        let z_export = [0xF800_0000 | (8 << 4) | 0x7 | (1 << 11), 0x0302_0100, 0xBF81_0000];
        const PLANE: u32 = 1;
        let mut forms: Vec<(Vec<u32>, Vec<u32>)> = Vec::new();
        for (dctl, sctl, info, view) in stencil_states() {
            let regs = stencil_regs(6, dctl, sctl, info, view);
            let (kept, dropped) = (module(&z_export, &regs, &offered), module(&z_export, &regs, &withheld));
            assert_ne!(kept, dropped);
            // The device that offers the extension takes the module with the export; the one that does not takes the other: no refusal either way.
            assert_eq!(offer_refusal(&offer_with, &kept), None);
            assert_eq!(offer_refusal(&offer_without, &dropped), None);
            // The module with the export is the one a device without the extension would refuse by name (so it is never made for it).
            let refused = offer_refusal(&offer_without, &kept).expect("refused");
            assert_eq!((refused.name, refused.detail, refused.addr), (refusal::STAGE_PREPARE_FAILED, "capability_not_offered(StencilExportEXT)", None));
            forms.push((kept, dropped));
        }
        assert!(forms.windows(2).all(|w| w[0] == w[1]), "one module form per device, whatever the draw state");
        // A program with no stencil export (depth and mask only): the same module on both devices and in every state.
        let depth_mask = [0xF800_0000 | (8 << 4) | 0x5 | (1 << 11), 0x0302_0100, 0xBF81_0000];
        let plain = module(&depth_mask, &stencil_regs(0, 0, 0, PLANE, 0), &offered);
        for (dctl, sctl, info, view) in stencil_states() {
            let regs = stencil_regs(0, dctl, sctl, info, view);
            assert!(module(&depth_mask, &regs, &offered) == plain && module(&depth_mask, &regs, &withheld) == plain);
        }
        assert_eq!(offer_refusal(&offer_without, &plain), None);
        // A module with no capability the device lacks is not refused, and the name text is one string for each pair.
        let missing = crate::gpu::offer::Missing { name: crate::gpu::offer::Missing::CAPABILITY, what: "StencilExportEXT" };
        assert!(std::ptr::eq(missing_detail(&missing), missing_detail(&missing)));
        let sub = crate::gpu::offer::Missing { name: crate::gpu::offer::Missing::SUBGROUP_OPERATION, what: "GroupNonUniformBallot" };
        assert_eq!(missing_detail(&sub), "subgroup_operation_not_offered(GroupNonUniformBallot)");
    }

    /// The test value export alone (DB_SHADER_CONTROL bit 1) in both Z export formats (plain with depth, stencil and mask; compressed with
    /// stencil and mask): on a made-up device that offers VK_EXT_shader_stencil_export the module writes `FragStencilRefEXT` and the device takes
    /// it, on one that does not the module has none; the op value export (bit 2) alone or with bit 1 gives the same spec words and module
    /// (one module per program, the key changes only with the module), and a program with no Z export is the same module on both.
    #[test]
    fn the_test_value_export_alone_writes_the_stencil_reference_in_both_export_formats() {
        use crate::gpu::offer::{Offer, Report};
        let mut report_without = Report::everything();
        report_without.extensions.remove("VK_EXT_shader_stencil_export");
        let (offer_without, offer_with) = (Offer::from_report(report_without), Offer::from_report(Report::everything()));
        let (offered, withheld) = (modes_offering(true), modes_offering(false));
        let stages = NativeStages::with_device(false, DeviceFacts::default());
        // OpDecorate (71) BuiltIn (11) FragStencilRefEXT (5014).
        let writes_ref = |spirv: &[u32]| {
            let mut i = 5;
            let mut found = false;
            while i < spirv.len() {
                let (n, op) = ((spirv[i] >> 16) as usize, spirv[i] & 0xFFFF);
                found |= op == 71 && n >= 4 && spirv[i + 2] == 11 && spirv[i + 3] == 5014;
                i += n.max(1);
            }
            found
        };
        let build = |words: &[u32], regs: &Regs, modes: &crate::gpu::offer_modes::Modes| {
            let code = rdna::decode_program(words).unwrap();
            let plan = rdna::analysis::analyze(&code, 0, 0);
            let mut spec = stages.pixel_spec_with(regs, modes).unwrap();
            // (`early_ok` is the draw's own state, whether it writes depth or stencil: not the decision under test.)
            spec.early_ok = false;
            (translate::translate(&code, &plan, &spec).unwrap().spirv, spec.to_words())
        };
        let plain = [0xF800_0000 | (8 << 4) | 0x7 | (1 << 11), 0x0302_0100, 0xBF81_0000];
        let compressed = [0xF800_0000 | (8 << 4) | 0xF | (1 << 10) | (1 << 11), 0x0302_0100, 0xBF81_0000];
        for (name, words) in [("plain", &plain[..]), ("compressed", &compressed[..])] {
            let (test_only, test_only_key) = build(words, &stencil_regs(2, 1 | 2 << 8, 0, 1, 0), &offered);
            assert!(writes_ref(&test_only), "{name}: the module writes FragStencilRefEXT");
            assert_eq!(offer_refusal(&offer_with, &test_only), None, "{name}");
            // The device without the extension would refuse that module by name; its own module has no export and is not refused.
            assert!(offer_refusal(&offer_without, &test_only).is_some(), "{name}");
            let (dropped, dropped_key) = build(words, &stencil_regs(2, 1 | 2 << 8, 0, 1, 0), &withheld);
            assert!(!writes_ref(&dropped) && offer_refusal(&offer_without, &dropped).is_none(), "{name}");
            assert_ne!(test_only_key, dropped_key);
            // The module and the key are the program's: the same with the op value bit alone or with it, in every state of the draw.
            for dsc in [2u32, 4, 6] {
                for (dctl, sctl, info, view) in stencil_states() {
                    let regs = stencil_regs(dsc, dctl, sctl, info, view);
                    let (m, k) = build(words, &regs, &offered);
                    assert!(writes_ref(&m), "{name} dsc {dsc:#x}");
                    assert_eq!((&m, &k), (&test_only, &test_only_key), "{name} dsc {dsc:#x}");
                    let (d, _) = build(words, &regs, &withheld);
                    assert!(!writes_ref(&d), "{name} dsc {dsc:#x}");
                }
            }
        }
    }
}

/// The registers of a draw that sends the values every saved command stream sends for the stage interface: each `Only` field at its
/// first value, every `Any` and `Gated` field zero, no pixel interpolants.
#[cfg(test)]
pub(crate) fn iface_baseline() -> Regs {
    let mut regs = Regs::new();
    for f in FIELDS {
        if let Rule::Only(v) = f.rule {
            for k in 0..u32::from(f.inst) {
                iface_write(&mut regs, f, k, v[0]);
            }
        }
    }
    regs.ctx[((VGT_SHADER_STAGES_EN - 0x28000) / 4) as usize] = 0x0200_2000;
    regs
}

/// Writes `x` into the field of instance `k`.
#[cfg(test)]
fn iface_write(regs: &mut Regs, f: &Fld, k: u32, x: u32) {
    let addr = f.addr + k * u32::from(f.stride);
    let mask = (((1u64 << f.w) - 1) as u32) << f.lo;
    let slot = match f.sp {
        Sp::Ctx => &mut regs.ctx[((addr - 0x28000) / 4) as usize],
        Sp::Sh => &mut regs.sh[((addr - 0xB000) / 4) as usize],
    };
    *slot = *slot & !mask | (x << f.lo) & mask;
}

/// The coverage rows of round R8 (the ids of COVERAGE.tsv): every one is a `FIELDS` entry or one of the two descriptor rows.
#[cfg(test)]
const R8_ROWS: &[&str] = &["ctx-0300", "ctx-0303", "ctx-0304", "ctx-0305", "ctx-0306", "ctx-0307", "ctx-0308", "ctx-0309", "ctx-0310", "ctx-0311", "ctx-0312", "ctx-0313", "ctx-0316", "ctx-0317", "ctx-0318", "ctx-0319", "ctx-0320", "ctx-0321", "ctx-0322", "ctx-0323", "ctx-0324", "ctx-0325", "ctx-0326", "ctx-0327", "ctx-0328", "ctx-0329", "ctx-0330", "ctx-0331", "ctx-0332", "ctx-0333", "ctx-0334", "ctx-0335", "ctx-0336", "ctx-0337", "ctx-0338", "ctx-0339", "ctx-0340", "ctx-0341", "ctx-0342", "ctx-0346", "ctx-0350", "ctx-0356", "ctx-0358", "ctx-0359", "ctx-0360", "ctx-0361", "ctx-0362", "ctx-0363", "ctx-0364", "ctx-0365", "ctx-0366", "ctx-0367", "ctx-0368", "ctx-0369", "ctx-0370", "ctx-1091", "ctx-0372", "ctx-0373", "ctx-0374", "ctx-0375", "ctx-0376", "ctx-0377", "ctx-0378", "ctx-0379", "ctx-0380", "ctx-0381", "ctx-0382", "ctx-0383", "ctx-0384", "ctx-0385", "ctx-0386", "ctx-0388", "ctx-0389", "ctx-0390", "ctx-0391", "ctx-0392", "ctx-0393", "ctx-0394", "ctx-0395", "desc-0050", "desc-0079", "sh-0002", "sh-0004", "sh-0005", "sh-0006", "sh-0009", "sh-0010", "sh-0011", "sh-0012", "sh-0013", "sh-0014", "sh-0015", "sh-0016", "sh-0017", "sh-0018", "sh-0019", "sh-0020", "sh-0021", "sh-0022", "sh-0023", "sh-0024", "sh-0025", "sh-0026", "sh-0027", "sh-0030", "sh-0032", "sh-0033", "sh-0034", "sh-0035", "sh-0036", "sh-0037", "sh-0038", "sh-0039", "sh-0040", "sh-0041", "sh-0043", "sh-0044", "sh-0045", "sh-0046", "sh-0048", "sh-0049", "sh-0050", "sh-0051", "sh-0052", "sh-0053", "sh-0054", "sh-0055", "sh-0056", "sh-0057", "sh-0058", "sh-0059", "sh-0060", "sh-0061", "sh-0062", "sh-0063", "sh-0064", "sh-0065", "sh-0066", "sh-0067", "sh-0068", "sh-0069", "sh-0070", "sh-0071", "sh-0072", "sh-0073", "sh-0074", "sh-0076", "sh-0077", "sh-0078", "sh-0079", "sh-0080", "sh-0081", "sh-0082", "sh-0083", "sh-0084", "sh-0085", "sh-0086", "sh-0087", "sh-0088", "sh-0089", "sh-0090", "sh-0091", "sh-0092", "sh-0093", "sh-0095", "sh-0096", "sh-0100", "sh-0101", "sh-0102", "sh-0103", "sh-0104", "sh-0106", "sh-0107", "sh-0108", "sh-0109", "sh-0110", "sh-0111", "sh-0112", "sh-0113", "sh-0114", "sh-0115", "sh-0116", "sh-0117", "sh-0118", "sh-0119", "sh-0120", "sh-0121", "sh-0122", "sh-0123", "sh-0124", "sh-0125", "sh-0126", "sh-0130", "sh-0131", "sh-0132", "sh-0133", "sh-0134", "sh-0135", "sh-0136", "sh-0137", "sh-0138", "sh-0142", "sh-0146", "sh-0147", "sh-0148", "sh-0149", "sh-0150", "sh-0152", "sh-0153", "sh-0154", "sh-0155", "sh-0156", "sh-0157", "sh-0158", "sh-0159", "sh-0160", "sh-0161", "sh-0162", "sh-0163", "sh-0164", "sh-0165", "sh-0166", "sh-0167", "sh-0168", "sh-0169", "sh-0170", "sh-0171", "sh-0172", "sh-0173", "sh-0175", "sh-0176", "sh-0177", "sh-0178", "sh-0179", "sh-0180", "sh-0181", "sh-0182", "sh-0183", "sh-0185"];

#[cfg(test)]
pub(crate) mod r8_tests {
    use super::*;

    fn lane() -> NativeStages {
        NativeStages::with_device(false, DeviceFacts::default())
    }

    /// The proof of the retirement of the draw gate's rows for SPI_SHADER_PGM_HI_ES_GS (0xB214) and SPI_SHADER_PGM_HI_GS (0xB224)
    /// (`catalogue/retired.tsv`): the decode takes the NGG program from SPI_SHADER_PGM_LO_ES/HI_ES, so every value of the two high words
    /// (rows sh-0100 and sh-0106, `Gated` by `legacy_stage_enabled`) leaves the pixel and the vertex stage's spec as it was, and the
    /// draw gate's tables ask for neither register.
    pub(crate) fn es_gs_pgm_hi_words_have_no_draw_consumer() -> bool {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let lane = lane();
        let base = iface_baseline();
        let (Ok(want_ps), Ok(want_vs)) = (pixel(&lane, &base), vertex(&lane, &base)) else { return false };
        let rows: Vec<&Fld> = FIELDS.iter().filter(|f| f.row == "sh-0100" || f.row == "sh-0106").collect();
        if rows.len() != 2 || rows.iter().any(|f| !matches!(f.rule, Rule::Gated) || !matches!(f.addr, 0xB214 | 0xB224)) {
            return false;
        }
        for f in rows {
            for x in probes(f.w) {
                let mut regs = base.clone();
                iface_write(&mut regs, f, 0, x);
                if pixel(&lane, &regs) != Ok(want_ps.clone()) || vertex(&lane, &regs) != Ok(want_vs.clone()) {
                    return false;
                }
            }
        }
        use crate::gpu::native_frame::regs::regvalid::{DRAW_CTX, DRAW_SH, DRAW_UC};
        DRAW_CTX.iter().chain(DRAW_SH).chain(DRAW_UC).all(|e| !matches!(e.addr, 0xB214 | 0xB224))
    }

    /// The values to try in a field of `w` bits: every one of a narrow field, the corners and two bit patterns of a wide one.
    fn probes(w: u8) -> Vec<u32> {
        let max = ((1u64 << w) - 1) as u32;
        if w <= 6 {
            (0..=max).collect()
        } else {
            let mut v = vec![0, 1, max, max - 1, 0x5555_5555 & max, 0xAAAA_AAAA & max, max / 2, max / 2 + 1];
            v.sort_unstable();
            v.dedup();
            v
        }
    }

    fn takes(f: &Fld, x: u32) -> bool {
        match f.rule {
            Rule::Only(v) => v.contains(&x),
            _ => true,
        }
    }

    /// The instances to try: the first and the last register (and the one between of a long run).
    fn insts(f: &Fld) -> Vec<u32> {
        let n = u32::from(f.inst);
        let mut v = vec![0, n / 2, n - 1];
        v.dedup();
        v
    }

    /// A pixel stage's spec, or the refusal's detail.
    fn pixel(lane: &NativeStages, regs: &Regs) -> Result<Spec, &'static str> {
        lane.pixel_spec(regs).map_err(|e| e.detail)
    }

    #[test]
    fn pops_collision_slot_range_is_one_sided_on_native_pixel_inputs() {
        use crate::gpu::native_frame::regs::Space;
        use rdna::translate::{
            RSRC2_LOAD_COLLISION_WAVEID as WAVE, RSRC2_LOAD_INTRAWAVE_COLLISION as QUAD,
            pops,
        };
        use rdna::seal::{Evaluation, Input, Occurrence, On, Outcome, Provenance, Run, WitnessBatch};
        let row = rdna::seal::registry::parse("wiftrans", include_str!("issue/allwhy/catalogue/wiftrans.seal.tsv"))
            .unwrap().into_iter().find(|entry| entry.row.check == "site.c46f020341c4.1").unwrap().row;
        let lane = lane();
        let mut regs = iface_baseline();
        let ordinary_end = rdna::decode_native_program(&[0xbf81_0000]).unwrap();
        let ordered_end = rdna::decode_native_program(&[0xbf9e_0000]).unwrap();

        // Mesa gfx103 SPI_SHADER_PGM_RSRC2_PS: low five count bits, one high bit,
        // and independent collision enables. Native pixel decode refuses WAVE_CNT_EN
        // and caps the count at 32 from s0. AMD RDNA2 ISA §3.12.2 packs the enabled
        // slots after one system word, so the greatest possible slot is s34.
        for wave64 in [false, true] {
            assert!(regs.set(Space::Ctx, (SPI_PS_IN_CONTROL - 0x28000) / 4, u32::from(!wave64) << 15));
            for count in 0..64u32 {
                for loads in [0, WAVE, QUAD, WAVE | QUAD] {
                    let rsrc2 = (count & 31) << 1 | (count >> 5) << 27 | loads;
                    assert!(regs.set(Space::Sh, PS_RSRC2, rsrc2));
                    let spec = lane.pixel_spec_with(&regs, &crate::gpu::offer_modes::Modes::NONE)
                        .map_err(|reason| reason.detail).unwrap();
                    assert_eq!((spec.user_base, spec.user_sgprs, spec.wave64), (0, count.min(32) as u16, wave64));
                    let (wave, quad) = translate::ps_collision_sgprs(&spec);
                    let first = count.min(32) + 1;
                    assert_eq!(wave, (loads & WAVE != 0).then_some(first));
                    assert_eq!(quad, (loads & QUAD != 0).then_some(first + u32::from(wave.is_some())));
                    for (code, reaches) in [(&ordinary_end, loads != 0), (&ordered_end, true)] {
                        let mut batch = WitnessBatch::default();
                        let mut evaluation = Evaluation::<On>::begin(&mut batch, || Input {
                            row, scenario: "pixel", class: "packed-collision-inputs",
                            occurrence: Occurrence { command: 1, version: 0, generation: 0 },
                            run: Run::Fixture,
                            provenance: Provenance::Varied {
                                domain: "six-bit user-data count, both collision enables and both wave sizes",
                                representative: "packed-collision-inputs",
                                preserved: "native pixel stage from the register decoder",
                            },
                            device_offer: 0, specialization: "native pixel inputs",
                        });
                        assert_eq!(pops::delivery_mask_evaluated(&mut evaluation, code, &spec),
                            pops::delivery_mask(code, &spec));
                        drop(evaluation);
                        let decisions = batch.events().filter(|(event, _, _)| event.predicate() == "pops.collision_range");
                        assert_eq!(decisions.map(|(event, _, _)| (event.branch(), event.outcome())).collect::<Vec<_>>(),
                            if reaches { vec![("pops.collision_range.pass", Outcome::Pass)] } else { Vec::new() });
                    }
                }
            }
        }

        assert!(regs.set(Space::Sh, PS_RSRC2, 1 << 7));
        assert_eq!(lane.pixel_spec_with(&regs, &crate::gpu::offer_modes::Modes::NONE).err().map(|why| why.detail),
            Some("ps_rsrc_bits"));
    }

    fn vertex(lane: &NativeStages, regs: &Regs) -> Result<Spec, &'static str> {
        lane.vertex_spec(regs, None).map_err(|e| e.detail)
    }

    /// The pixel interpolants all 32 interpolant words of a draw are read for.
    fn all_interpolants(regs: &mut Regs) {
        let f = FIELDS.iter().find(|f| f.row == "ctx-0366").unwrap();
        iface_write(regs, f, 0, 32);
    }

    /// Every row of the round has a table entry (or is one of the two descriptor rows the tests below close), and no entry names a row
    /// that is not the round's.
    #[test]
    fn r8_every_row_of_the_round_is_a_table_entry_or_a_descriptor_row() {
        let mut table: Vec<&str> = FIELDS.iter().map(|f| f.row).collect();
        table.extend(["desc-0050", "desc-0079"]);
        table.sort_unstable();
        let mut rows: Vec<&str> = R8_ROWS.to_vec();
        rows.sort_unstable();
        assert_eq!(table, rows);
        assert_eq!(rows.len(), 239);
        // A field fits its register, and a register run its file.
        for f in FIELDS {
            assert!(u32::from(f.lo) + u32::from(f.w) <= 32 && f.inst >= 1, "{}", f.row);
        }
    }

    /// Where the change matters: the pixel stage's context registers (ctx-0300 to 0322, 0327 to 0342, 0346, 0350, 0356, 0358, 0359 to 0370,
    /// 0372 to 0380, 0388 to 0395). Every value of each field (or the corners and patterns of a wide one) is written into the first,
    /// the middle and the last register of its run on top of a draw that sends what the saves send; the stage prepares exactly when
    /// the field takes the value, refuses with the field's name otherwise, and a taken value changes nothing else of the spec.
    #[test]
    fn r8_pixel_stage_interface_context_rows_take_or_refuse_every_value() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let lane = lane();
        let base = iface_baseline();
        let mut regs = base.clone();
        all_interpolants(&mut regs);
        let want = pixel(&lane, &regs).expect("the baseline draw prepares");
        assert_eq!(want.ps_inputs.len(), 32);
        let mut rows = 0;
        for f in FIELDS.iter().filter(|f| f.sp == Sp::Ctx && !vertex_side(f)) {
            rows += 1;
            for k in insts(f) {
                for x in probes(f.w) {
                    let mut regs = base.clone();
                    all_interpolants(&mut regs);
                    let note = format!("{} instance {k} value {x}", f.row);
                    match f.rule {
                        Rule::FollowAddr => {
                            // The enabled inputs equal the laid-out ones: a bit set in one and not in the other is refused.
                            iface_write(&mut regs, f, k, x);
                            assert_eq!(pixel(&lane, &regs).err(), (x != 0).then_some("ps_input_ena"), "{note}: ENA alone");
                            // The same bit in the layout word too: taken unless the layout does not take that bit (3, 7, 13, 15).
                            ctx_addr_write(&mut regs, 0x286D0, f.lo, x);
                            let layout_refuses = x != 0 && FIELDS.iter().any(|a| a.refusal == "ps_input_addr_bit" && a.lo == f.lo && matches!(a.rule, Rule::Only(_)));
                            assert_eq!(pixel(&lane, &regs).err(), layout_refuses.then_some("ps_input_addr_bit"), "{note}: ENA and ADDR");
                        }
                        _ => {
                            if f.refusal == "ps_input_addr_bit" {
                                // The layout word moves with the enable word, so only the layout field is judged.
                                ctx_addr_write(&mut regs, 0x286CC, f.lo, x);
                            }
                            iface_write(&mut regs, f, k, x);
                            let got = pixel(&lane, &regs);
                            if matches!(f.rule, Rule::Words) {
                                // The input words: taken at every value; the baseline reads no position and has no barycentrics, so only a
                                // wrapped channel changes the outcome (no per-vertex values to interpolate from: refused by the device's name).
                                if f.row == "ctx-0369" {
                                    assert_eq!(got.err(), (x != 0).then_some(PS_IN_CONTROL_COUNT), "{note}: combined count on 32 vertex inputs");
                                } else if f.row == "ctx-0304" {
                                    assert_eq!(got.err(), (x != 0).then_some(translate::CYL_WRAP_UNOFFERED), "{note}");
                                } else if f.refusal == "ps_input_addr_bit" {
                                    // A layout bit (3, 7, 13, 15) is taken at every value: only the layout word of the spec changes (the translation refuses
                                    // by name a program that names the VGPR: `rdna::translate::psinput`).
                                    let spec = got.unwrap_or_else(|e| panic!("{note}: refused {e}"));
                                    let mut expect = want.clone();
                                    expect.ps_input_addr |= x << f.lo;
                                    assert_eq!(spec, expect, "{note}: a taken layout bit changes only the layout word");
                                } else if f.src == src::FP16 || f.src == src::ATTR1 {
                                    // FP16_INTERP_MODE, ATTR0_VALID and ATTR1_VALID are words of the 16-bit form (`pixel_fp16`): FP16_INTERP_MODE alone is the 16-bit
                                    // input with no half marked valid; either valid bit alone, with FP16_INTERP_MODE clear, is inert (`pixel_input_valid_inert`);
                                    // the pairs are `covspips3_fp16_*`.
                                    let spec = got.unwrap_or_else(|e| panic!("{note}: refused {e}"));
                                    if f.lo == 19 && x != 0 {
                                        let at = ((f.addr - SPI_PS_INPUT_CNTL_0) / 4 + k) as usize;
                                        assert_eq!(spec.ps_words.fp16.get(at).copied(), Some(translate::FP16_ON), "{note}");
                                        assert_eq!(spec.ps_words.fp16.iter().filter(|&&m| m != 0).count(), 1, "{note}");
                                    } else {
                                        assert_eq!(spec, want, "{note}: an inert valid bit changes nothing");
                                    }
                                } else if f.row == "ctx-0305" {
                                    // PT_SPRITE_TEX is a point sprite word: the baseline's PNT_SPRITE_ENA is clear (`covspips_point_sprite_*` take it apart).
                                    assert_eq!(got.err(), (x != 0).then_some("ps_point_sprite_disabled"), "{note}");
                                } else {
                                    assert_eq!(got.unwrap_or_else(|e| panic!("{note}: refused {e}")), want, "{note}: a taken input word changes nothing else here");
                                }
                            } else if f.refusal == "ps_input_offset" && x > 0x20 {
                                // OFFSET bit 5 is the passthrough form: each vertex's raw value, which this device report (none) cannot give.
                                assert_eq!(got.err(), Some(translate::PASSTHROUGH_UNOFFERED), "{note}");
                            } else if takes(f, x) {
                                let spec = got.unwrap_or_else(|e| panic!("{note}: refused {e}"));
                                match f.refusal {
                                    "ps_in_control_count" => assert_eq!(spec.ps_inputs.len() as u32, x, "{note}"),
                                    "ps_input_offset" => {
                                        let p = spec.ps_inputs[((f.addr - SPI_PS_INPUT_CNTL_0) / 4 + k) as usize];
                                        assert_eq!(u32::from(p.param), x & 0x1F, "{note}");
                                        assert_eq!(p.default.is_some(), x == 0x20, "{note}");
                                    }
                                    "spi_col_format" => assert_eq!(spec.mrt.iter().map(|m| u32::from(m.export_format)).collect::<Vec<_>>()[(f.lo / 4) as usize], x, "{note}"),
                                    _ => assert_eq!(spec, want, "{note}: a taken value changes nothing else"),
                                }
                            } else {
                                assert_eq!(got.err(), Some(f.refusal), "{note}");
                            }
                        }
                    }
                }
            }
        }
        assert_eq!(rows, 69);
    }

    /// Brief R8b item 1: no value is taken because a saved stream writes it. Every `Only` field names a source (`src`, none of them a save)
    /// and the values that source defines (`def`); each taken value is one of them, and a value outside `def` is refused by the field's name.
    #[test]
    fn r8_every_taken_value_is_defined_by_the_fields_source() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let mut fmtr = Vec::new();
        for f in FIELDS {
            assert!(f.src.len() > 40, "{}: a source", f.row);
            assert!(!f.src.to_lowercase().contains("saved stream") && !f.src.contains("title-") && !f.src.contains("4-2-v6"), "{}: {}", f.row, f.src);
            let max = ((1u64 << f.w) - 1) as u32;
            let defined = |x: u32| match f.def {
                Def::All => x <= max,
                Def::List(v) => v.contains(&x),
            };
            if let Def::List(v) = f.def {
                assert!(v.iter().all(|&x| x <= max), "{}: a defined value fits the field", f.row);
            }
            if let Rule::Only(v) = f.rule {
                assert!(!v.is_empty() && v.iter().all(|&x| defined(x)), "{}: every taken value is defined by its source", f.row);
                assert!(!f.refusal.is_empty(), "{}", f.row);
            }
            if f.src == src::FLOAT {
                fmtr.push(f.row);
            }
        }
        // The float and mode fields (the float-mode mechanism, `rdna::translate::floatmode`): the same eight rows. DX10_CLAMP takes both values;
        // FLOAT_MODE the sixteen with every two-bit group 0 or 3, IEEE_MODE and FP16_OVFL only 0: each still refused, by its own name, for a
        // value the table does not take.
        assert_eq!(fmtr, ["sh-0010", "sh-0011", "sh-0012", "sh-0014", "sh-0108", "sh-0109", "sh-0110", "sh-0113"]);
        let lane = lane();
        for row in &fmtr {
            let f = FIELDS.iter().find(|f| f.row == *row).unwrap();
            // IEEE_MODE and FP16_OVFL take both values (the translation has a rule for each: `rdna` `floatmode`).
            let Rule::Only(v) = f.rule else {
                assert!(matches!(f.rule, Rule::Any) && f.refusal.is_empty() && matches!(*row, "sh-0012" | "sh-0014" | "sh-0110" | "sh-0113"), "{row}");
                continue;
            };
            let Some(outside) = (0..=(((1u64 << f.w) - 1) as u32)).find(|x| !v.contains(x)) else {
                assert!(v.len() == 1 << f.w, "{row}: DX10_CLAMP takes every value");
                continue;
            };
            let mut regs = iface_baseline();
            iface_write(&mut regs, f, 0, outside);
            let got = if f.addr < 0xB100 { pixel(&lane, &regs) } else { vertex(&lane, &regs) };
            assert_eq!(got.err(), Some(f.refusal), "{row}");
        }
        // Where a source gives both values of a flag and the translation cannot tell them apart, both are taken and each is a field of
        // its own row: FLAT_SHADE_ENA, MEM_ORDERED (pixel and NGG), WGP_MODE (NGG), PRIORITY (pixel and NGG).
        for row in ["ctx-0359", "sh-0016", "sh-0114", "sh-0119", "sh-0017", "sh-0115"] {
            let f = FIELDS.iter().find(|f| f.row == row).unwrap();
            let all = matches!(f.rule, Rule::Any) || matches!(f.rule, Rule::Only(v) if v.len() == 1 << f.w);
            assert!(all, "{row}: every value taken");
        }
        // The `Counted` rows (cgshdwavefields) take every value of the field, so the source defines none of them as a refusal: no refusal name,
        // every value of the field is `Def::All`, the source names ISA 3.12 or the field's own sibling rows, and each has a census name.
        let mut counted: Vec<&str> = FIELDS.iter().filter(|f| matches!(f.rule, Rule::Counted)).map(|f| f.row).collect();
        let mut named: Vec<&str> = COUNTED_NAMES.iter().map(|(r, _)| *r).collect();
        counted.sort_unstable();
        named.sort_unstable();
        assert_eq!(counted, named, "one census name per Counted row");
        let union = |addr: u32, span: u32| FIELDS.iter().filter(|f| matches!(f.rule, Rule::Counted) && f.addr >= addr && f.addr < addr + span).fold(0u32, |m, f| m | ((((1u64 << f.w) - 1) as u32) << f.lo));
        assert_eq!(union(SPI_PS_INPUT_CNTL_0, 128), PS_INPUT_CNTL_NO_EFFECT);
        assert_eq!(union(SPI_PS_IN_CONTROL, 4), PS_IN_CONTROL_NO_EFFECT);
        for f in FIELDS.iter().filter(|f| matches!(f.rule, Rule::Counted)) {
            assert!(matches!(f.def, Def::All) && f.refusal.is_empty(), "{}: takes every value", f.row);
            assert!(f.src.contains("ISA 3.12") || f.src == src::ATTR1_BLOCK || f.src == src::HALFPACK || f.src == src::PARAMGEN || f.src == src::CNTLS || f.src == src::OFFCHIP, "{}: {}", f.row, f.src);
        }
    }

    /// OFFSET (ctx-0300, 0313): 0 to 31 a parameter, 0x20 with no FLAT_SHADE a DEFAULT_VAL constant (all four values), and the passthrough form
    /// (RADV `radv_ps_input_type_bits`: OFFSET bit 5 with a parameter and FLAT_SHADE): OFFSET 0x21 to 0x3F, and OFFSET 0x20 with FLAT_SHADE and
    /// DEFAULT_VAL 0 (parameter 0). The one pair no source defines (OFFSET 0x20, FLAT_SHADE, DEFAULT_VAL 1 to 3) is refused by name. The
    /// passthrough form needs per-vertex values: refused by name on a device that offers none, taken with `fragmentShaderBarycentric` or with
    /// the geometry-stage route, and then ROTATE_PC_PTR orders the vertices (`PsWords::passthrough` 1 or 2).
    #[test]
    fn r8_offset_bit_5_is_the_passthrough_form_and_needs_per_vertex_values() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let none = lane();
        let barycentric = NativeStages::with_device(false, DeviceFacts { barycentric: true, ..DeviceFacts::default() });
        let gs_route = NativeStages::with_device(false, DeviceFacts { bary_gs: true, ..DeviceFacts::default() });
        let mut base = iface_baseline();
        let at = ((SPI_PS_IN_CONTROL - 0x28000) / 4) as usize;
        base.ctx[at] = 1;
        let word = ((SPI_PS_INPUT_CNTL_0 - 0x28000) / 4) as usize;
        // A constant: OFFSET 0x20 and DEFAULT_VAL 0..3 without FLAT_SHADE, whatever the device offers.
        for dv in 0..4u32 {
            let mut regs = base.clone();
            regs.ctx[word] = 0x20 | dv << 8;
            for lane in [&none, &barycentric, &gs_route] {
                let spec = pixel(lane, &regs).unwrap();
                assert_eq!(spec.ps_inputs[0], PsInput { param: 0, flat: false, default: Some(dv as u8) }, "{dv}");
                assert!(spec.ps_words.passthrough.is_empty(), "{dv}");
            }
        }
        // OFFSET 0x20 with FLAT_SHADE: the passthrough of parameter 0 with DEFAULT_VAL 0, no source for 1 to 3.
        for dv in 0..4u32 {
            for rotate in [0, 1 << 11] {
                let mut regs = base.clone();
                regs.ctx[word] = 0x20 | 1 << 10 | dv << 8 | rotate;
                if dv != 0 {
                    for lane in [&none, &barycentric, &gs_route] {
                        assert_eq!(pixel(lane, &regs).err(), Some("ps_input_offset"), "{dv} {rotate:#x}");
                    }
                    continue;
                }
                assert_eq!(pixel(&none, &regs).err(), Some(translate::PASSTHROUGH_UNOFFERED), "{dv} {rotate:#x}");
                for lane in [&barycentric, &gs_route] {
                    let spec = pixel(lane, &regs).unwrap();
                    assert_eq!(spec.ps_inputs[0], PsInput { param: 0, flat: true, default: None }, "{dv} {rotate:#x}");
                    assert_eq!(spec.ps_words.passthrough, vec![if rotate != 0 { 2 } else { 1 }]);
                }
            }
        }
        // The passthrough form of parameters 1 to 31 (OFFSET 0x21 to 0x3F), with FLAT_SHADE (RADV's word) or without (best evidence).
        for off in 0x21..0x40u32 {
            for flat in [0, 1 << 10] {
                for rotate in [0, 1 << 11] {
                    let mut regs = base.clone();
                    regs.ctx[word] = off | flat | rotate;
                    assert_eq!(pixel(&none, &regs).err(), Some(translate::PASSTHROUGH_UNOFFERED), "{off:#x} {flat:#x}");
                    for lane in [&barycentric, &gs_route] {
                        let spec = pixel(lane, &regs).unwrap();
                        assert_eq!(spec.ps_inputs[0], PsInput { param: (off & 31) as u8, flat: flat != 0, default: None }, "{off:#x} {flat:#x}");
                        assert_eq!(spec.ps_words.passthrough, vec![if rotate != 0 { 2 } else { 1 }], "{off:#x} {flat:#x} {rotate:#x}");
                        // CYL_WRAP has nothing to wrap in a raw read.
                        regs.ctx[word] |= 0xF << 13;
                        assert_eq!(pixel(lane, &regs).unwrap().ps_words.cyl_wrap, Vec::<u8>::new(), "{off:#x}");
                        regs.ctx[word] &= !(0xF << 13);
                    }
                }
            }
        }
        // Must change nothing: a parameter 0 to 31, flat or smooth, and ROTATE_PC_PTR on one, are taken as before with the default words.
        for off in 0..0x20u32 {
            for flat in [0, 1 << 10] {
                for rotate in [0, 1 << 11] {
                    let mut regs = base.clone();
                    regs.ctx[word] = off | flat | rotate;
                    let spec = pixel(&none, &regs).unwrap();
                    assert_eq!(spec.ps_inputs[0], PsInput { param: off as u8, flat: flat != 0, default: None }, "{off:#x} {flat:#x}");
                    assert!(spec.ps_words.is_default(), "{off:#x} {flat:#x} {rotate:#x}");
                }
            }
        }
    }

    /// The pixel stage's input word of OFFSET and FLAT_SHADE (`pixel_input_form`, `ps_input_of`) over every word: the one rule of the draw and of the
    /// whole-game store.
    #[test]
    fn r8_input_forms_over_every_offset_flat_and_default_value() {
        for offset in 0..64u32 {
            for flat in 0..2u32 {
                for dv in 0..4u32 {
                    for rotate in 0..2u32 {
                        let word = offset | dv << 8 | flat << 10 | rotate << 11;
                        let form = pixel_input_form(word);
                        let want = if offset < 32 { Some(InputForm::Parameter) }
                            else if offset == 32 && (flat == 0 || dv != 0) { Some(InputForm::Constant(dv as u8)) }
                            else { Some(InputForm::Passthrough { strict: rotate == 1 }) };
                        assert_eq!(form, want, "{word:#x}");
                        assert_eq!(ps_input_of(word).is_some(), want.is_some(), "{word:#x}");
                        assert_eq!(pixel_input_passthrough(word), match want { Some(InputForm::Passthrough { strict }) => 1 + u8::from(strict), _ => 0 }, "{word:#x}");
                        // Only an interpolated parameter wraps; a passthrough input needs the vertices without a wrap mask.
                        let wrapped = word | 0xA << 13;
                        assert_eq!(pixel_cyl_wrap(wrapped), if offset < 32 && flat == 0 { 0xA } else { 0 }, "{word:#x}");
                        assert_eq!(pixel_input_wrap(wrapped) != 0, offset < 32 && flat == 0 || offset > 32 || offset == 32 && flat == 1 && dv == 0, "{word:#x}");
                    }
                }
            }
        }
    }

    /// Writes `x` into the bit position `lo` (a single bit) of the context register at byte address `addr`.
    fn ctx_addr_write(regs: &mut Regs, addr: u32, lo: u8, x: u32) {
        let slot = &mut regs.ctx[((addr - 0x28000) / 4) as usize];
        *slot = *slot & !(1 << lo) | (x & 1) << lo;
    }

    /// The words of a draw of `1 << l` samples on top of the baseline: RADV's multisample state, with the layout and enable words `addr` and, for a
    /// per-sample draw, PS_ITER_SAMPLES l (DB_EQAA bits 6:4 and PS_ITER_SAMPLE) and POS_FLOAT_LOCATION `pos`.
    fn sample_draw(l: u32, per_sample: bool, pos: u32, addr: u32) -> Regs {
        let mut regs = iface_baseline();
        if l > 0 {
            super::super::msaa::radv_words(&mut regs, l);
        }
        let set = |regs: &mut Regs, a: u32, v: u32| regs.ctx[((a - 0x28000) / 4) as usize] = v;
        if per_sample {
            let eqaa = regs.ctx[((0x28804 - 0x28000) / 4) as usize];
            set(&mut regs, 0x28804, eqaa & !(7 << 4) | l << 4);
            let m1 = regs.ctx[((0x28A4C - 0x28000) / 4) as usize];
            set(&mut regs, 0x28A4C, m1 | 1 << 16);
        }
        let baryc = regs.ctx[((0x286E0 - 0x28000) / 4) as usize];
        set(&mut regs, 0x286E0, baryc & !(3 << 16) | pos << 16);
        let prev = regs.ctx[((0x286D0 - 0x28000) / 4) as usize];
        set(&mut regs, 0x286D0, prev | addr);
        let ena = regs.ctx[((0x286CC - 0x28000) / 4) as usize];
        set(&mut regs, 0x286CC, ena | addr);
        regs
    }

    /// Where the change matters: how the pixel stage meets the samples. A one-sample draw keeps every pin (POS_FLOAT_LOCATION 2 and ANCILLARY are
    /// refused as before); a multisampled draw that reads no coverage is the one-sample draw's stage; SAMPLE_COVERAGE gives `Multi`; a per-sample draw
    /// (PS_ITER_SAMPLES = the count, 2 to 16 samples) takes POS_FLOAT_LOCATION 2 and ANCILLARY and gives `PerSample`, and refuses 0, 1 or 3 there and the
    /// coverage VGPR by name.
    #[test]
    fn the_pixel_stage_meets_the_samples_by_the_draws_multisample_state() {
        use rdna::translate::SampleMode;
        let lane = lane();
        let anc = 1u32 << 13;
        let cov = 1u32 << 14;
        // Must change nothing: a one-sample draw, and a stale per-sample word with one sample (not read).
        let one = pixel(&lane, &sample_draw(0, false, 0, 0)).unwrap();
        assert_eq!(one.sample_mode, SampleMode::Single);
        assert_eq!(pixel(&lane, &sample_draw(0, false, 2, 0)).err(), Some("ps_baryc_cntl"));
        // ANCILLARY is a layout bit now taken at decode (covspips2): the translation refuses a program that names it (`ps_ancillary_read`).
        assert_eq!(pixel(&lane, &sample_draw(0, false, 0, anc)).unwrap().ps_input_addr & anc, anc);
        let mut stale = sample_draw(0, false, 0, 0);
        stale.ctx[((0x28804 - 0x28000) / 4) as usize] |= 3 << 4;
        assert_eq!(pixel(&lane, &stale).unwrap(), one);
        for l in 1..=4u32 {
            // A multisampled draw with no coverage input: the same stage as the one-sample draw's, so the same key.
            let plain = pixel(&lane, &sample_draw(l, false, 0, 0)).unwrap();
            assert_eq!(plain, one, "{} samples", 1 << l);
            assert_eq!(pixel(&lane, &sample_draw(l, false, 0, anc)).unwrap().ps_input_addr & anc, anc);
            assert_eq!(pixel(&lane, &sample_draw(l, false, 2, 0)).err(), Some("ps_baryc_cntl"));
            // SAMPLE_COVERAGE: Multi, and nothing else of the spec changes.
            let multi = pixel(&lane, &sample_draw(l, false, 0, cov)).unwrap();
            assert_eq!(multi.sample_mode, SampleMode::Multi);
            assert_eq!(Spec { sample_mode: SampleMode::Single, ps_input_addr: one.ps_input_addr, ..multi.clone() }, one);
            // Per sample: with and without ANCILLARY.
            for addr in [0, anc] {
                let spec = pixel(&lane, &sample_draw(l, true, 2, addr)).unwrap_or_else(|e| panic!("{} samples, {addr:#x}: {e}", 1 << l));
                assert_eq!(spec.sample_mode, SampleMode::PerSample);
                assert_eq!(spec.ps_input_addr & anc, addr);
            }
            for pos in [1u32, 3] {
                assert_eq!(pixel(&lane, &sample_draw(l, true, pos, anc)).err(), Some("ps_per_sample_pos_float_location"), "{} samples pos {pos}", 1 << l);
            }
            // POS_FLOAT_LOCATION 0 at a per-sample stage is the pixel centre (covspips3): a word only for a program with POS_X or POS_Y.
            let centre = pixel(&lane, &sample_draw(l, true, 0, 0x100)).unwrap_or_else(|e| panic!("{} samples pos 0: {e}", 1 << l));
            assert_eq!((centre.sample_mode, centre.ps_words.pos_center), (SampleMode::PerSample, true));
            assert!(!pixel(&lane, &sample_draw(l, true, 0, 0)).unwrap().ps_words.pos_center, "no position VGPR, no word");
            assert!(!pixel(&lane, &sample_draw(l, true, 2, 0x100)).unwrap().ps_words.pos_center, "value 2 is the sample's position");
            assert_eq!(pixel(&lane, &sample_draw(l, true, 2, cov)).err(), Some("ps_per_sample_coverage"));
            // POS_FIXED_PT (bit 15) is a taken layout bit too (covspips2); the pinned fields of the two words stay pinned (POS_FLOAT_LOCATION above).
            assert_eq!(pixel(&lane, &sample_draw(l, true, 2, 1 << 15)).unwrap().ps_input_addr & (1 << 15), 1 << 15);
        }
    }

    /// covspips3: a SAMPLE barycentric pair (PERSP_SAMPLE bit 0, LINEAR_SAMPLE bit 4) in the layout of a multisampled per-pixel draw is `Multi`
    /// (the pair is the shaded sample's only under sample shading); every other pair, one sample and a per-sample draw keep their mode. Must change
    /// nothing: the one-sample draw and the multisampled draw with the other four pairs are `Single` as before.
    #[test]
    fn covspips3_check_pixel_mode_is_multi_for_a_sample_pair_only_when_multisampled() {
        use super::super::msaa::pixel_mode_fields;
        use rdna::translate::SampleMode::{Multi, PerSample, Single};
        for aa in 0..=4u32 {
            for addr in [0u32, 1 << 0, 1 << 1, 1 << 2, 1 << 4, 1 << 5, 1 << 6, 1 << 14, 1 | 1 << 4, 1 << 1 | 1 << 4, 0x2 | 1 << 8] {
                let sample_pair = addr & (1 | 1 << 4 | 1 << 14) != 0;
                let want = if aa > 0 && sample_pair { Multi } else { Single };
                assert_eq!(pixel_mode_fields(aa, || 0, addr), want, "samples 1<<{aa} addr {addr:#x}");
                // PS_ITER_SAMPLES above zero: per sample whatever the layout, with more than one sample.
                let iter = if aa > 0 { PerSample } else { Single };
                assert_eq!(pixel_mode_fields(aa, || 2, addr), iter, "samples 1<<{aa} iter addr {addr:#x}");
            }
        }
    }

    /// covspips3: the draw's stage for a SAMPLE pair: `Multi` when the draw is multisampled, the one-sample stage otherwise, `PerSample` with sample
    /// shading; the rest of the spec is the same.
    #[test]
    fn covspips3_the_sample_pairs_of_the_layout_give_the_stage_its_mode() {
        use rdna::translate::SampleMode;
        let lane = lane();
        let one = pixel(&lane, &sample_draw(0, false, 0, 0)).unwrap();
        for bit in [0u32, 4] {
            let addr = 1 << bit;
            let flat = pixel(&lane, &sample_draw(0, false, 0, addr)).unwrap();
            assert_eq!(flat.sample_mode, SampleMode::Single, "one sample, bit {bit}");
            assert_eq!(Spec { ps_input_addr: one.ps_input_addr, ..flat }, one);
            for l in 1..=4u32 {
                let multi = pixel(&lane, &sample_draw(l, false, 0, addr)).unwrap();
                assert_eq!(multi.sample_mode, SampleMode::Multi, "{} samples, bit {bit}", 1 << l);
                assert_eq!(Spec { sample_mode: SampleMode::Single, ps_input_addr: one.ps_input_addr, ..multi }, one);
                let per = pixel(&lane, &sample_draw(l, true, 2, addr)).unwrap();
                assert_eq!(per.sample_mode, SampleMode::PerSample, "{} samples sample shading, bit {bit}", 1 << l);
            }
        }
        // The four other pairs: the one-sample stage on a multisampled draw.
        for bit in [1u32, 2, 5, 6] {
            for l in 1..=4u32 {
                assert_eq!(pixel(&lane, &sample_draw(l, false, 0, 1 << bit)).unwrap().sample_mode, SampleMode::Single, "bit {bit}");
            }
        }
    }

    /// covspips3: the 16-bit input forms (FP16_INTERP_MODE bit 19, ATTR0_VALID bit 24, ATTR1_VALID bit 25 with USE_DEFAULT_ATTR1 bit 20, DEFAULT_VAL_ATTR1
    /// 22:21 and PT_SPRITE_TEX_ATTR1 bit 23): every combination of the three valid bits, and each form beside the passthrough, CYL_WRAP, constant and
    /// sprite words.
    #[test]
    fn covspips3_fp16_words_over_attr0_attr1_and_the_other_input_forms() {
        use translate::{FP16_ATTR0, FP16_ATTR1, FP16_DEFAULT1, FP16_DEFAULT_VAL_SHIFT, FP16_ON, FP16_SPRITE0, FP16_SPRITE1};
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let lane = lane();
        let with_bary = NativeStages::with_device(false, DeviceFacts { barycentric: true, ..DeviceFacts::default() });
        let mut base = iface_baseline();
        all_interpolants(&mut base);
        let word = ((SPI_PS_INPUT_CNTL_0 - 0x28000) / 4) as usize;
        let plain = pixel(&lane, &base).unwrap();
        let (fp16, a0, a1) = (1u32 << 19, 1u32 << 24, 1u32 << 25);
        for bits in 0..8u32 {
            let control = if bits & 1 != 0 { fp16 } else { 0 } | if bits & 2 != 0 { a0 } else { 0 } | if bits & 4 != 0 { a1 } else { 0 };
            let mut regs = base.clone();
            regs.ctx[word] = control;
            let got = pixel(&lane, &regs);
            match bits {
                // No FP16_INTERP_MODE: the valid bits are inert, the word is the 32-bit input's (`pixel_input_valid_inert`).
                0 | 2 | 4 | 6 => assert_eq!(got.unwrap(), plain, "{control:#x}"),
                // FP16_INTERP_MODE with every combination of the two valid bits is the 16-bit form that names exactly the halves it marks valid (RADV sets
                // ATTR0_VALID with it; the other combinations are forms too, a read of an unmarked half is the translation's own refusal).
                _ => {
                    let spec = got.unwrap_or_else(|e| panic!("{control:#x}: {e}"));
                    let want = FP16_ON | if bits & 2 != 0 { FP16_ATTR0 } else { 0 } | if bits & 4 != 0 { FP16_ATTR1 } else { 0 };
                    assert_eq!(spec.ps_words.fp16.first().copied(), Some(want), "{control:#x}");
                    assert!(spec.ps_words.fp16.iter().skip(1).all(|&m| m == 0));
                    assert_eq!(Spec { ps_words: plain.ps_words.clone(), ..spec }, plain, "{control:#x}: the word is all that changes");
                }
            }
        }
        // The second half's own source needs ATTR1_VALID: USE_DEFAULT_ATTR1 and DEFAULT_VAL_ATTR1 (the four constant vectors).
        for default in 0..4u32 {
            let mut regs = base.clone();
            regs.ctx[word] = fp16 | a0 | a1 | 1 << 20 | default << 21;
            let w = pixel(&lane, &regs).unwrap().ps_words.fp16[0];
            assert_eq!(w, FP16_ON | FP16_ATTR0 | FP16_ATTR1 | FP16_DEFAULT1 | (default as u8) << FP16_DEFAULT_VAL_SHIFT, "default {default}");
            // Without ATTR1_VALID the block is inert (counted), the word is the plain 16-bit one.
            regs.ctx[word] = fp16 | a0 | 1 << 20 | default << 21;
            assert_eq!(pixel(&lane, &regs).unwrap().ps_words.fp16[0], FP16_ON | FP16_ATTR0);
        }
        // A constant input (OFFSET 0x20, the constant vector of DEFAULT_VAL) in the 16-bit form is taken.
        let mut regs = base.clone();
        regs.ctx[word] = 0x20 | fp16 | a0;
        assert_eq!(pixel(&lane, &regs).unwrap().ps_words.fp16[0], FP16_ON | FP16_ATTR0);
        // The 16-bit form beside the passthrough form (OFFSET bit 5) or a wrapped channel: the parameter cache's raw per-vertex halves, and the halves of a
        // wrapped channel taken the shorter way round; both need the per-vertex values (the device's `barycentric`, else the named `*_unoffered` refusal).
        for exclusive in [0x21u32, 0x20 | 1 << 10, 1 << 13, 0xF << 13] {
            let mut regs = base.clone();
            regs.ctx[word] = exclusive | fp16 | a0;
            let spec = pixel(&with_bary, &regs).unwrap_or_else(|e| panic!("{exclusive:#x}: {e}"));
            assert_eq!(spec.ps_words.fp16[0], FP16_ON | FP16_ATTR0, "{exclusive:#x}");
            assert_eq!(spec.ps_words.passthrough.first().copied().unwrap_or(0) != 0, exclusive & 0x20 != 0, "{exclusive:#x}");
            assert_eq!(spec.ps_words.cyl_wrap.first().copied().unwrap_or(0), (exclusive >> 13 & 0xF) as u8, "{exclusive:#x}");
            let want = if exclusive & 0x20 != 0 { translate::PASSTHROUGH_UNOFFERED } else { translate::CYL_WRAP_UNOFFERED };
            assert_eq!(pixel(&lane, &regs).err(), Some(want), "{exclusive:#x}: no per-vertex values");
        }
        // A point sprite channel in either half (PT_SPRITE_TEX for the low one, PT_SPRITE_TEX_ATTR1 with ATTR1_VALID for the high one) reads the sprite fields.
        let interp = ((SPI_INTERP_CONTROL_0 - 0x28000) / 4) as usize;
        for (control, half) in [(1u32 << 17 | fp16 | a0, FP16_SPRITE0), (1 << 23 | fp16 | a0 | a1, FP16_SPRITE1)] {
            let mut regs = base.clone();
            regs.ctx[word] = control;
            assert_eq!(pixel(&lane, &regs).err(), Some("ps_point_sprite_disabled"), "{control:#x}");
            regs.ctx[interp] = 1 << 1 | 1 | 1 << 2 | 1 << 5 | 1 << 8 | 1 << 11;
            regs.set(super::super::regs::Space::Uc, VGT_PRIMITIVE_TYPE as u32, 1);
            let spec = pixel(&lane, &regs).unwrap_or_else(|e| panic!("{control:#x}: {e}"));
            assert_ne!(spec.ps_words.fp16[0] & half, 0, "{control:#x}");
            assert_ne!(spec.ps_words.sprite[0], 0, "{control:#x}");
        }
        // PT_SPRITE_TEX_ATTR1 without ATTR1_VALID reads nothing: the block is inert.
        let mut regs = base.clone();
        regs.ctx[word] = 1 << 23 | fp16 | a0;
        assert_eq!(pixel(&lane, &regs).unwrap().ps_words.fp16[0], FP16_ON | FP16_ATTR0);
        // The valid bits of a 32-bit input and the second-attribute block beside them change nothing; DUP with the 16-bit form stays refused (no source defines it).
        let mut regs = base.clone();
        regs.ctx[word] = a0 | a1 | 1 << 18;
        assert_eq!(pixel(&lane, &regs).unwrap(), plain);
        regs.ctx[word] = fp16 | 1 << 18;
        assert_eq!(pixel(&lane, &regs).err(), Some("ps_input_control_bits"));
        assert_eq!((pixel_input_valid_inert(a0 | a1), pixel_input_valid_inert(fp16 | a0), pixel_input_valid_inert(a1)), (a0 | a1, 0, a1));
    }

    /// covspips3: POS_FLOAT_LOCATION at each stage mode with a position VGPR (POS_X bit 8, POS_Y bit 9) or a depth one (POS_Z bit 10, POS_W bit 11):
    /// 0 and 2 at a per-sample stage (0 is the pixel centre, `PsWords::pos_center`), 1 and 3 refused; a stage that is not per sample takes 0 and
    /// refuses 2 as before.
    #[test]
    fn covspips3_pos_float_location_over_the_modes_and_the_position_bits() {
        let lane = lane();
        for addr in [0u32, 0x100, 0x200, 0x300, 0x400, 0x800, 0x100 | 0x400] {
            for l in 1..=4u32 {
                for pos in 0..4u32 {
                    let per = pixel(&lane, &sample_draw(l, true, pos, addr));
                    match pos {
                        0 => assert_eq!(per.unwrap().ps_words.pos_center, addr & 0x300 != 0, "{} samples addr {addr:#x}", 1 << l),
                        2 => assert!(!per.unwrap().ps_words.pos_center),
                        _ => assert_eq!(per.err(), Some("ps_per_sample_pos_float_location"), "pos {pos}"),
                    }
                    let flat = pixel(&lane, &sample_draw(l, false, pos, addr));
                    assert_eq!(flat.map(|s| s.ps_words.pos_center).map_err(|e| e), if pos == 0 { Ok(false) } else { Err("ps_baryc_cntl") }, "per pixel pos {pos}");
                }
            }
        }
    }

    #[test]
    fn covspips6_default_primitive_pixel_inputs_lower_to_the_existing_constants() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let lane = lane();
        let mut regs = iface_baseline();
        let count = ((SPI_PS_IN_CONTROL - 0x28000) / 4) as usize;
        let first = ((SPI_PS_INPUT_CNTL_0 - 0x28000) / 4) as usize;
        let vs_out = ((SPI_VS_OUT_CONFIG - 0x28000) / 4) as usize;
        regs.ctx[((SPI_SHADER_COL_FORMAT - 0x28000) / 4) as usize] = 4;
        let code = rdna::decode_program(&[0xc8160302, 0xf8001801, 5, 0xbf810000]).unwrap();
        let plan = rdna::analysis::analyze(&code, 0, 0);
        for value in 0..4 {
            regs.ctx[count] = 1;
            regs.ctx[first] = 0x20 | value << 8;
            let regular = pixel(&lane, &regs).unwrap();
            regs.ctx[count] = 1 << 9;
            let primitive = pixel(&lane, &regs).unwrap();
            assert_eq!(primitive.ps_inputs, [PsInput { param: 0, flat: false, default: Some(value as u8) }]);
            assert_eq!(primitive.to_words(), regular.to_words());
            assert_eq!(
                translate::translate(&code, &plan, &primitive).unwrap().spirv,
                translate::translate(&code, &plan, &regular).unwrap().spirv,
            );
        }
        regs.ctx[count] = (31 << 9) | 1;
        regs.ctx[first..first + 32].fill(0x320);
        regs.ctx[first] = 7;
        let bound = pixel(&lane, &regs).unwrap();
        assert_eq!(bound.ps_inputs.len(), 32);
        assert_eq!(bound.ps_inputs[0], PsInput { param: 7, flat: false, default: None });
        assert_eq!(bound.ps_inputs[31].default, Some(3));
        regs.ctx[count] += 1;
        assert_eq!(pixel(&lane, &regs).err(), Some(PS_IN_CONTROL_COUNT));
        regs.ctx[count] -= 1;
        for word in [3, 0x420, 0x21, 0x320 | 1 << 17, 0x320 | 1 << 19 | 1 << 24] {
            regs.ctx[first + 31] = word;
            assert_eq!(pixel(&lane, &regs).err(), Some(PRIM_INTERP_PRODUCER_UNSUPPORTED), "{word:#x}");
        }
        regs.ctx[first + 31] = 0x320;
        regs.ctx[vs_out] = 1 << 8;
        assert_eq!(pixel(&lane, &regs).err(), Some(PRIM_INTERP_PRODUCER_UNSUPPORTED));
    }

    /// An interpolant count above the 32 interpolant words there are was clamped to 32; it is refused now (ctx-0366 {33..63}), and
    /// a count of 32 reads the last word.
    #[test]
    fn r8_an_interpolant_count_above_32_is_refused_not_clamped() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let lane = lane();
        let mut regs = iface_baseline();
        for n in 33..64 {
            regs.ctx[((SPI_PS_IN_CONTROL - 0x28000) / 4) as usize] = n;
            assert_eq!(pixel(&lane, &regs).err(), Some("ps_in_control_count"), "{n}");
        }
        regs.ctx[((SPI_PS_IN_CONTROL - 0x28000) / 4) as usize] = 32;
        // The last interpolant word (index 31) is read: an offset above 0x20 there is refused by name.
        regs.ctx[((SPI_PS_INPUT_CNTL_0 - 0x28000) / 4) as usize + 31] = 0x21;
        assert_eq!(pixel(&lane, &regs).err(), Some(translate::PASSTHROUGH_UNOFFERED));
        // OFFSET 0x20 with FLAT_SHADE and a DEFAULT_VAL of 1 is the constant of that DEFAULT_VAL (RADV writes it for a flat constant), no refusal.
        regs.ctx[((SPI_PS_INPUT_CNTL_0 - 0x28000) / 4) as usize + 31] = 0x520;
        let spec = pixel(&lane, &regs).expect("a flat constant of DEFAULT_VAL 1 is a form");
        assert_eq!(spec.ps_inputs[31], PsInput { param: 0, flat: true, default: Some(1) });
    }

    /// SPI_PS_INPUT_ENA (ctx-0327 to 0342): the enabled inputs are a subset of the laid-out ones (RADV clears the ENA bits of the VGPRs the program
    /// does not use and leaves the layout, SPI_PS_INPUT_ADDR, alone). A layout bit with its enable off is taken (the layout is what the translation
    /// lays out by); an enable bit outside the layout is refused `ps_input_ena`; the layout bits the translation has no value for (3, 7, 13, 15)
    /// are taken here too (covspips2: the translation refuses a program that names their VGPRs). Must change nothing: ENA equal to ADDR, as the saves send, is taken as before.
    #[test]
    fn covspips_input_enable_is_a_subset_of_the_layout() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let lane = lane();
        let base = iface_baseline();
        let pinned = |_bit: u8| false;
        let want = pixel(&lane, &base).expect("the baseline draw prepares");
        for bit in 0..16u8 {
            // The layout word has the bit, the enable word does not.
            let mut regs = base.clone();
            ctx_addr_write(&mut regs, 0x286D0, bit, 1);
            assert_eq!(pixel(&lane, &regs).err(), pinned(bit).then_some("ps_input_addr_bit"), "ADDR bit {bit} alone");
            // Both words have it: as before.
            ctx_addr_write(&mut regs, 0x286CC, bit, 1);
            assert_eq!(pixel(&lane, &regs).err(), pinned(bit).then_some("ps_input_addr_bit"), "ENA and ADDR bit {bit}");
            // The enable word has it and the layout word does not.
            let mut regs = base.clone();
            ctx_addr_write(&mut regs, 0x286CC, bit, 1);
            assert_eq!(pixel(&lane, &regs).err(), Some("ps_input_ena"), "ENA bit {bit} alone");
            // Layout bit 1 (the one the saves send) with every other enable bit outside it.
            let mut regs = base.clone();
            ctx_addr_write(&mut regs, 0x286D0, 1, 1);
            ctx_addr_write(&mut regs, 0x286CC, bit, 1);
            assert_eq!(pixel(&lane, &regs).err(), (bit != 1).then_some("ps_input_ena"), "ADDR 1, ENA bit {bit}");
        }
        // A layout with an input the enable word turned off lays out as the same layout with it on.
        let mut on = base.clone();
        ctx_addr_write(&mut on, 0x286D0, 12, 1);
        ctx_addr_write(&mut on, 0x286CC, 12, 1);
        let mut off = base.clone();
        ctx_addr_write(&mut off, 0x286D0, 12, 1);
        assert_eq!(pixel(&lane, &off).unwrap(), pixel(&lane, &on).unwrap());
        assert_eq!(pixel(&lane, &base).unwrap(), want);
    }

    /// CYL_WRAP (ctx-0304) and the passthrough form need each vertex's value, which the device gives with `fragmentShaderBarycentric` or through
    /// the geometry stage: refused by name only when it offers neither (a made-up device report for each of the four combinations).
    #[test]
    fn covspips_per_vertex_forms_take_either_per_vertex_route() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let mut regs = iface_baseline();
        let word = ((SPI_PS_INPUT_CNTL_0 - 0x28000) / 4) as usize;
        regs.ctx[((SPI_PS_IN_CONTROL - 0x28000) / 4) as usize] = 1;
        for (barycentric, bary_gs) in [(false, false), (true, false), (false, true), (true, true)] {
            let device = DeviceFacts { barycentric, bary_gs, ..DeviceFacts::default() };
            let offered = barycentric || bary_gs;
            for (control, name, key) in [(0xF << 13, translate::CYL_WRAP_UNOFFERED, 0), (0x21 | 1 << 10, translate::PASSTHROUGH_UNOFFERED, 1)] {
                regs.ctx[word] = control;
                let got = pixel(&NativeStages::with_device(false, device), &regs);
                assert_eq!(got.as_ref().err().copied(), (!offered).then_some(name), "{barycentric} {bary_gs} {control:#x}");
                if let Ok(spec) = got {
                    assert_eq!(spec.ps_words.cyl_wrap.is_empty(), key == 1);
                    assert_eq!(spec.ps_words.passthrough.is_empty(), key == 0);
                }
            }
            // Must change nothing: a plain interpolant needs no per-vertex values on any device.
            regs.ctx[word] = 3;
            assert!(pixel(&NativeStages::with_device(false, device), &regs).unwrap().ps_words.is_default());
        }
    }

    /// PT_SPRITE_TEX (ctx-0305) with SPI_INTERP_CONTROL_0 (ctx-0360 to 0365): the point coordinate of a point. Taken for a parameter or a
    /// constant input of a POINTLIST draw with PNT_SPRITE_ENA 1 and every override code defined (0 to 4), as `PsWords::sprite` (the override of each
    /// channel and TOP_1); the enable clear, a code 5 to 7, another primitive and a passthrough input are refused by name. Must change nothing: a draw
    /// with no sprite word takes every value of the sprite fields and is the baseline's stage.
    #[test]
    fn covspips_point_sprite_words_read_the_sprite_fields_only_for_a_sprite_input() {
        use super::super::regs::Space;
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let lane = lane();
        let mut base = iface_baseline();
        base.ctx[((SPI_PS_IN_CONTROL - 0x28000) / 4) as usize] = 2;
        let (word0, word1) = (((SPI_PS_INPUT_CNTL_0 - 0x28000) / 4) as usize, ((SPI_PS_INPUT_CNTL_0 - 0x28000) / 4) as usize + 1);
        let interp = ((SPI_INTERP_CONTROL_0 - 0x28000) / 4) as usize;
        let plain = pixel(&lane, &base).unwrap();
        // No sprite word: every value of the sprite fields (the enable, each code of each channel including the undefined ones, TOP_1).
        for fields in 0..(1u32 << 15) {
            let mut regs = base.clone();
            regs.ctx[interp] = fields | 1;
            assert_eq!(pixel(&lane, &regs).unwrap(), plain, "{fields:#x}");
        }
        // A sprite word on a constant input (RADV's: OFFSET 0x20) and on a parameter (radeonsi's).
        for control in [0x20u32 | 1 << 17, 5 | 1 << 17, 3 | 1 << 10 | 1 << 17] {
            for primitive in [0u32, 1, 2, 3, 4, 5, 6, 17, 19] {
                for ena in 0..2u32 {
                    for code in 0..8u32 {
                        for top in 0..2u32 {
                            let mut regs = base.clone();
                            regs.ctx[word0] = control;
                            regs.set(Space::Uc, 0x242, primitive);
                            let fields = ena << 1 | code << 2 | (7 - code) << 5 | (code ^ 3) << 8 | (code ^ 4) << 11 | top << 14;
                            regs.ctx[interp] = fields | 1;
                            let got = pixel(&lane, &regs);
                            let codes = [fields >> 2 & 7, fields >> 5 & 7, fields >> 8 & 7, fields >> 11 & 7];
                            let note = format!("{control:#x} prim {primitive} ena {ena} code {code} top {top}");
                            let want = if ena == 0 { Some("ps_point_sprite_disabled") }
                                else if codes.iter().any(|&c| c > 4) { Some("ps_point_sprite_override") }
                                else if primitive != 1 { Some("ps_point_coord_not_point") }
                                else { None };
                            assert_eq!(got.as_ref().err().copied(), want, "{note}");
                            if let Ok(spec) = got {
                                let word = translate::SPRITE_ON | (fields >> 2 & 0xFFF) as u16 | if top != 0 { translate::SPRITE_TOP_1 } else { 0 };
                                assert_eq!(spec.ps_words.sprite, vec![word, 0], "{note}");
                                assert_eq!(spec.ps_inputs.len(), 2, "{note}");
                                // The second input is an ordinary one.
                                assert_eq!(spec.ps_inputs[1], plain.ps_inputs[1], "{note}");
                            }
                        }
                    }
                }
            }
        }
        // The passthrough form has no sprite reading: refused by name.
        let mut regs = base.clone();
        regs.ctx[word0] = 0x21 | 1 << 17;
        regs.ctx[interp] = 1 << 1 | 1;
        regs.set(Space::Uc, 0x242, 1);
        let device = NativeStages::with_device(false, DeviceFacts { barycentric: true, ..DeviceFacts::default() });
        assert_eq!(pixel(&device, &regs).err(), Some("ps_point_sprite_form"));
        // A sprite word on the second input only: the first stays ordinary.
        let mut regs = base.clone();
        regs.ctx[word1] = 0x20 | 1 << 17;
        regs.ctx[interp] = 1 << 1 | 2 << 2 | 3 << 5 | 1 | 1 << 14;
        regs.set(Space::Uc, 0x242, 1);
        let spec = pixel(&lane, &regs).unwrap();
        assert_eq!(spec.ps_words.sprite, vec![0, translate::SPRITE_ON | 2 | 3 << 3 | translate::SPRITE_TOP_1]);
    }

    /// Where the change matters: the vertex stage's context rows (ctx-0323 to 0326, 0381 to 0386).
    #[test]
    fn r8_vertex_stage_interface_context_rows_take_or_refuse_every_value() {
        let lane = lane();
        let base = iface_baseline();
        let want = vertex(&lane, &base).expect("the baseline draw prepares");
        let mut rows = 0;
        for f in FIELDS.iter().filter(|f| f.sp == Sp::Ctx && vertex_side(f)) {
            rows += 1;
            for x in probes(f.w) {
                let mut regs = base.clone();
                iface_write(&mut regs, f, 0, x);
                let note = format!("{} value {x}", f.row);
                match vertex(&lane, &regs) {
                    Ok(spec) => {
                        assert!(takes(f, x), "{note}: taken");
                        assert_eq!(spec, want, "{note}: a taken value changes nothing else");
                    }
                    Err(d) => {
                        assert!(!takes(f, x), "{note}: refused {d}");
                        assert_eq!(d, f.refusal, "{note}");
                    }
                }
            }
        }
        assert_eq!(rows, 10);
    }

    /// The two stages' RSRC, REQ_CTRL, USER_ACCUM and late allocation registers (sh-0002 to 0030 and sh-0095 to 0126): an `Any` field takes every value and changes nothing of either spec, an `Only` field refuses what it does not take,
    /// TRAP_PRESENT passes both values (sh-0027, sh-0126) and keeps its bit for the translator's `s_trap` refusal.
    #[test]
    fn r8_stage_resource_registers_take_or_refuse_every_value() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let lane = lane();
        let base = iface_baseline();
        let want_ps = pixel(&lane, &base).unwrap();
        let want_vs = vertex(&lane, &base).unwrap();
        let mut rows = 0;
        for f in FIELDS.iter().filter(|f| f.sp == Sp::Sh && !matches!(f.rule, Rule::Gated)) {
            rows += 1;
            let ps = f.addr < 0xB100;
            for k in 0..u32::from(f.inst) {
                for x in probes(f.w) {
                    let mut regs = base.clone();
                    iface_write(&mut regs, f, k, x);
                    let note = format!("{} instance {k} value {x}", f.row);
                    let got = if ps { pixel(&lane, &regs) } else { vertex(&lane, &regs) };
                    let want = if ps { &want_ps } else { &want_vs };
                    if takes(f, x) {
                        let spec = got.unwrap_or_else(|e| panic!("{note}: refused {e}"));
                        if f.row == "sh-0027" || f.row == "sh-0126" {
                            assert_eq!(spec.cs_rsrc2, x << 6, "{note}: the trap bit is kept");
                            assert_eq!(Spec { cs_rsrc2: 0, ..spec }, Spec { cs_rsrc2: 0, ..want.clone() }, "{note}");
                        } else if f.row == "sh-0123" {
                            // OC_LDS_EN (covspish2): both values taken, the bit kept as `RSRC2_NGG_OC_LDS_EN` for the translation's read of SGPR 4.
                            assert_eq!(spec.cs_rsrc2, x * translate::RSRC2_NGG_OC_LDS_EN, "{note}: the OC_LDS_EN flag is kept");
                            assert_eq!(Spec { cs_rsrc2: 0, ..spec }, Spec { cs_rsrc2: 0, ..want.clone() }, "{note}");
                        } else if f.row == "sh-0023" || f.row == "sh-0024" {
                            // The POPS collision loads (cgshdpopsxlate): both values taken, the bit kept in the pixel stage's spec (`RSRC2_PS_BITS`) for
                            // the SGPRs the translator checks (`translate::ps_collision_sgprs`), nothing else of the spec changes.
                            assert_eq!(spec.cs_rsrc2, x << f.lo, "{note}: the load bit is kept");
                            assert_eq!(Spec { cs_rsrc2: 0, ..spec }, Spec { cs_rsrc2: 0, ..want.clone() }, "{note}");
                        } else if f.src == src::FLOAT || f.src == src::EXCP {
                            // The float fields and EXCP_EN are the stage's own float mode (`FloatMode`, `Spec::float_mode`): a taken value sets it and nothing
                            // else of the spec changes.
                            let stage = if ps { StageKind::Fragment } else { StageKind::Vertex };
                            let rsrc1 = if f.src == src::FLOAT { regs.sh[((f.addr - 0xB000) / 4) as usize] } else { regs.sh[((f.addr - 4 - 0xB000) / 4) as usize] };
                            let excp = if f.src == src::EXCP { x } else { 0 };
                            let mode = translate::floatmode::FloatMode::from_rsrc1(stage, rsrc1).with_excp(excp);
                            assert_eq!(spec.float_mode, Some(mode), "{note}: the field is the mode's");
                            assert_eq!(&Spec { float_mode: want.float_mode, ..spec }, want, "{note}: a taken value changes nothing else");
                        } else if f.src == src::SHARED {
                            // SHARED_VGPR_CNT is part of the program's own allocation (`Allocation::shared`).
                            let alloc = want.vgprs.expect("an allocation");
                            assert_eq!(spec.vgprs, Some(rdna::vgprs::Allocation { shared: x, ..alloc }), "{note}: SHARED_VGPR_CNT sets Allocation::shared");
                            assert_eq!(&Spec { vgprs: want.vgprs, ..spec }, want, "{note}: a taken value changes nothing else");
                        } else if matches!(f.rule, Rule::Vgprs) {
                            // VGPRS is the program's own allocation (Spec::vgprs, RDNA 2 ISA 3.6.1): a taken value sets it and nothing else.
                            let alloc = rdna::vgprs::Allocation::of_field(x, spec.wave64);
                            assert_eq!(spec.vgprs, Some(alloc), "{note}: VGPRS sets Spec::vgprs");
                            assert_eq!(&Spec { vgprs: want.vgprs, ..spec }, want, "{note}: a taken value changes nothing else");
                        } else {
                            assert_eq!(&spec, want, "{note}: a taken value changes nothing else");
                        }
                    } else {
                        assert_eq!(got.err(), Some(f.refusal), "{note}");
                    }
                }
            }
        }
        assert_eq!(rows, 68);
    }

    /// The registers of the stages the draw lane does not run (the legacy VS, GS_VS, HS and LS programs and the ES_GS and GS high words; 90 rows of sh-0004 to 0185) are
    /// never read: all ones or zero in every field changes neither stage's spec, and a draw that turns one of those stages on, or has no NGG,
    /// is refused (`legacy_stage_enabled`) before any of them could matter.
    #[test]
    fn r8_legacy_stage_registers_are_not_read_and_the_stage_gate_refuses_their_use() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let lane = lane();
        let base = iface_baseline();
        let want_ps = pixel(&lane, &base).unwrap();
        let want_vs = vertex(&lane, &base).unwrap();
        let mut rows = 0;
        for f in FIELDS.iter().filter(|f| matches!(f.rule, Rule::Gated)) {
            rows += 1;
            for k in 0..u32::from(f.inst) {
                for x in probes(f.w) {
                    let mut regs = base.clone();
                    iface_write(&mut regs, f, k, x);
                    assert_eq!(pixel(&lane, &regs).unwrap(), want_ps, "{} instance {k} value {x}", f.row);
                    assert_eq!(vertex(&lane, &regs).unwrap(), want_vs, "{} instance {k} value {x}", f.row);
                }
            }
        }
        assert_eq!(rows, 90);
        // The gate: LS_EN [1:0], HS_EN 2, ES_EN [4:3], GS_EN 5, VS_EN [7:6] (any value but 0: DS, copy shader, reserved) and PRIMGEN_EN 13.
        let at = ((VGT_SHADER_STAGES_EN - 0x28000) / 4) as usize;
        for bit in (0..8).filter(|&bit| bit != 4) {
            let mut regs = base.clone();
            regs.ctx[at] |= 1 << bit;
            assert_eq!(vertex(&lane, &regs).err(), Some(LEGACY_STAGE_ENABLED), "stage bit {bit}");
        }
        // ES_EN 2 (ES_STAGE_REAL, bit 4 alone) is the NGG stage itself (radv and radeonsi program it for a plain NGG vertex draw): the same spec.
        let mut regs = base.clone();
        regs.ctx[at] |= 1 << 4;
        assert_eq!(vertex(&lane, &regs).unwrap(), want_vs, "ES_EN 2");
        // ES_EN 1 (ES_STAGE_DS) and 3 (reserved) have bit 3: still a stage the lane does not run.
        for es in [1u32, 3] {
            let mut regs = base.clone();
            regs.ctx[at] |= es << 3;
            assert_eq!(vertex(&lane, &regs).err(), Some(LEGACY_STAGE_ENABLED), "ES_EN {es}");
        }
        let mut regs = base.clone();
        regs.ctx[at] &= !VGT_STAGES_PRIMGEN_EN;
        assert_eq!(vertex(&lane, &regs).err(), Some(LEGACY_STAGE_ENABLED), "no NGG");
        // Bits above the stage fields (wave size, fast launch, passthrough) are not the gate's.
        let mut regs = base.clone();
        regs.ctx[at] |= 0x0FFF_FF00 & !VGT_STAGES_PRIMGEN_EN | VGT_STAGES_PRIMGEN_EN;
        assert!(vertex(&lane, &regs).is_ok());
    }

    /// Rows ctx-0303, 0306, 0308 to 0310, 0316, 0317, 0319, 0320, 0368, sh-0009, sh-0107 (cgshdwavefields): every value of each `Counted` field
    /// is taken, changes nothing of the spec, and is counted by its own name; the baseline (what the saves send) counts nothing; an interpolant
    /// word past NUM_INTERP is not read and not counted.
    #[test]
    fn r8_counted_fields_take_every_value_and_are_counted_by_name() {
        let lane = lane();
        let base = iface_baseline();
        assert_eq!(counted_nonzero(&base), Vec::<&str>::new(), "the saved registers count nothing");
        let mut full = base.clone();
        all_interpolants(&mut full);
        let want_ps = pixel(&lane, &full).unwrap();
        let want_vs = vertex(&lane, &full).unwrap();
        let mut seen = 0;
        for f in FIELDS.iter().filter(|f| matches!(f.rule, Rule::Counted)) {
            let name = COUNTED_NAMES.iter().find(|(r, _)| *r == f.row).unwrap().1;
            let ngg = f.addr >= 0xB100;
            for k in insts(f) {
                for x in probes(f.w) {
                    let mut regs = full.clone();
                    iface_write(&mut regs, f, k, x);
                    let note = format!("{} instance {k} value {x}", f.row);
                    if ngg {
                        assert_eq!(vertex(&lane, &regs).unwrap(), want_vs, "{note}");
                    } else {
                        assert_eq!(pixel(&lane, &regs).unwrap(), want_ps, "{note}");
                    }
                    assert_eq!(counted_nonzero(&regs), if x == 0 { Vec::new() } else { vec![name] }, "{note}");
                    seen += 1;
                }
            }
        }
        assert!(seen > 50, "{seen}");
        // An interpolant word the decode does not read (past NUM_INTERP) is not counted, and still changes nothing.
        let mut regs = base.clone();
        let f = FIELDS.iter().find(|f| f.row == "ctx-0303").unwrap();
        iface_write(&mut regs, f, 5, 1);
        assert_eq!(counted_nonzero(&regs), Vec::<&str>::new());
        assert_eq!(pixel(&lane, &regs).unwrap(), pixel(&lane, &base).unwrap());
        // The same field in the first and in the second group of words (CNTL_0..19 and CNTL_20..31) is one name.
        let mut regs = full.clone();
        iface_write(&mut regs, f, 19, 1);
        let g = FIELDS.iter().find(|f| f.row == "ctx-0316").unwrap();
        iface_write(&mut regs, g, 11, 1);
        assert_eq!(counted_nonzero(&regs), vec!["SPI_PS_INPUT_CNTL.ROTATE_PC_PTR"]);
    }

    /// The second-attribute block (USE_DEFAULT_ATTR1 20, DEFAULT_VAL_ATTR1 22:21, PT_SPRITE_TEX_ATTR1 23) is taken only while
    /// FP16_INTERP_MODE (19) and ATTR1_VALID (25) are 0: with either set the word is refused by name, as ATTR0_VALID (24) and CYL_WRAP (16:13) still are (PT_SPRITE_TEX 17 is a point sprite word). Where it must change nothing: the other refusals of the same registers.
    #[test]
    fn r8_the_attr1_block_is_inert_only_with_attr1_valid_and_fp16_clear_and_the_other_bits_still_refuse() {
        let lane = lane();
        let mut base = iface_baseline();
        all_interpolants(&mut base);
        let word = ((SPI_PS_INPUT_CNTL_0 - 0x28000) / 4) as usize;
        let block = (1u32 << 20) | (3 << 21) | (1 << 23);
        let mut regs = base.clone();
        regs.ctx[word] = block;
        assert_eq!(pixel(&lane, &regs).unwrap(), pixel(&lane, &base).unwrap());
        assert_eq!(counted_nonzero(&regs), vec!["SPI_PS_INPUT_CNTL.USE_DEFAULT_ATTR1", "SPI_PS_INPUT_CNTL.DEFAULT_VAL_ATTR1", "SPI_PS_INPUT_CNTL.PT_SPRITE_TEX_ATTR1"]);
        for guard in [1 << 13, 1 << 14, 1 << 15, 1 << 16, 0xF << 13] {
            for with in [0, block] {
                let mut regs = base.clone();
                regs.ctx[word] = guard | with;
                // CYL_WRAP (16:13) is the pixel stage's own input word rule (`PsWords`): refused `cyl_wrap_unoffered` where the device gives no
                // per-vertex values.
                assert_eq!(pixel(&lane, &regs).err(), Some(translate::CYL_WRAP_UNOFFERED), "{guard:#x} with block {with:#x}");
            }
        }
        // FP16_INTERP_MODE and the two valid bits are forms of their own now (`covspips3_fp16_words_over_attr0_attr1_and_the_other_input_forms`), and with
        // FP16_INTERP_MODE clear the valid bits are inert: the 32-bit word keeps its spec.
        for inert in [1u32 << 24, 1 << 25, 3 << 24] {
            for with in [0, block] {
                let mut regs = base.clone();
                regs.ctx[word] = inert | with;
                assert_eq!(pixel(&lane, &regs).unwrap(), pixel(&lane, &base).unwrap(), "{inert:#x} with block {with:#x}");
            }
        }
        // A reserved bit (6, 7, 12, 26..31) is still refused by name.
        for reserved in [1u32 << 6, 1 << 7, 1 << 12, 1 << 26, 1 << 31] {
            let mut regs = base.clone();
            regs.ctx[word] = reserved;
            assert_eq!(pixel(&lane, &regs).err(), Some("ps_input_control_bits"), "{reserved:#x}");
        }
    }

    /// covspips5 (rows COVSPIPS-0005 and COVSPIPS-0013): DUP (SPI_PS_INPUT_CNTL bit 18) is taken at value 1 on a 32-bit input, in both arrays (words 0 and 20),
    /// alone or with the second-attribute block, and changes nothing of the spec (`dup_32bit_inert`); with FP16_INTERP_MODE it is refused by name, whatever the
    /// halves. Must change nothing: DUP 0 keeps the baseline spec and the 16-bit forms without DUP keep theirs.
    #[test]
    fn covspips5_dup_is_inert_on_a_32_bit_input_and_refused_with_the_16_bit_form() {
        let lane = lane();
        let mut base = iface_baseline();
        all_interpolants(&mut base);
        let want = pixel(&lane, &base).unwrap();
        for word in [0u32, 19, 20, 31] {
            let at = ((SPI_PS_INPUT_CNTL_0 - 0x28000) / 4) as usize + word as usize;
            let dup = 1u32 << 18;
            for extra in [0u32, (1 << 20) | (3 << 21) | (1 << 23), 0x400] {
                let mut regs = base.clone();
                regs.ctx[at] = dup | extra;
                let mut plain = base.clone();
                plain.ctx[at] = extra;
                assert_eq!(pixel(&lane, &regs).unwrap(), pixel(&lane, &plain).unwrap(), "word {word} extra {extra:#x}: DUP changes nothing on a 32-bit input");
            }
            // The 16-bit form: with DUP no form, without it the form of the pair (FP16_INTERP_MODE 19 with ATTR0_VALID 24, ATTR1_VALID 25 for the high half).
            for halves in [(1u32 << 19) | (1 << 24), (1 << 19) | (1 << 24) | (1 << 25)] {
                let mut regs = base.clone();
                regs.ctx[at] = halves;
                assert!(pixel(&lane, &regs).is_ok(), "word {word} halves {halves:#x}");
                regs.ctx[at] = halves | dup;
                assert_eq!(pixel(&lane, &regs).err(), Some("ps_input_control_bits"), "word {word} halves {halves:#x} with DUP");
            }
        }
        assert_eq!(pixel(&lane, &base).unwrap(), want);
        // The record builder's rule: the bit is dropped only from a 32-bit word.
        assert_eq!(pixel_input_dup_inert(1 << 18), 1 << 18);
        assert_eq!(pixel_input_dup_inert(1 << 18 | 1 << 19), 0);
        assert_eq!(pixel_input_dup_inert(0x400), 0);
    }

    /// covspips5 (row COVSPIPS-0051): OFFCHIP_PARAM_EN (SPI_PS_IN_CONTROL bit 7) is taken at both values, counted by name when set, and changes nothing of the spec
    /// (`offchip_native_way`); the other bits of the word keep their refusals. Must change nothing: 0 keeps the baseline and counts nothing.
    #[test]
    fn covspips5_offchip_param_en_is_taken_counted_and_changes_nothing() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let lane = lane();
        let mut base = iface_baseline();
        all_interpolants(&mut base);
        let want = pixel(&lane, &base).unwrap();
        let want_vertex = vertex(&lane, &base).unwrap();
        assert!(counted_nonzero(&base).iter().all(|n| !n.contains("OFFCHIP")));
        let f = FIELDS.iter().find(|f| f.row == "ctx-0367").unwrap();
        assert!(matches!(f.rule, Rule::Counted) && f.refusal.is_empty());
        let mut regs = base.clone();
        iface_write(&mut regs, f, 0, 1);
        assert_eq!(pixel(&lane, &regs).unwrap(), want);
        assert_eq!(vertex(&lane, &regs).unwrap(), want_vertex);
        assert_eq!(counted_nonzero(&regs), vec!["SPI_PS_IN_CONTROL.OFFCHIP_PARAM_EN"]);
        assert_ne!(PS_IN_CONTROL_NO_EFFECT & (1 << 7), 0, "a record never depends on it");
        // Adding a primitive input to the full 32-word array exceeds the combined limit.
        let g = FIELDS.iter().find(|f| f.row == "ctx-0369").unwrap();
        let mut regs = base.clone();
        iface_write(&mut regs, g, 0, 1);
        assert_eq!(pixel(&lane, &regs).err(), Some(PS_IN_CONTROL_COUNT));
    }

    /// The fields the round leaves refused keep their names: PRIV of both stages, the rest of SPI_PS_IN_CONTROL, and a draw that turns a legacy
    /// stage on, whatever the counted fields hold.
    #[test]
    fn r8_priv_the_other_in_control_bits_and_a_legacy_stage_on_still_refuse_by_name() {
        let lane = lane();
        let mut base = iface_baseline();
        all_interpolants(&mut base);
        for row in ["ctx-0303", "ctx-0368", "sh-0009", "sh-0107", "ctx-0324", "ctx-0370", "ctx-1091", "ctx-0367"] {
            let f = FIELDS.iter().find(|f| f.row == row).unwrap();
            iface_write(&mut base, f, 0, 1);
        }
        assert!(pixel(&lane, &base).is_ok() && vertex(&lane, &base).is_ok());
        for (row, name, ngg) in [("sh-0018", "ps_rsrc_bits", false), ("sh-0116", "ngg_rsrc_bits", true), ("sh-0015", "ps_rsrc_bits", false), ("sh-0124", "ngg_rsrc_bits", true), ("sh-0013", "ps_rsrc_bits", false), ("sh-0111", "ngg_rsrc_bits", true)] {
            let f = FIELDS.iter().find(|f| f.row == row).unwrap();
            if matches!(f.rule, Rule::Counted) {
                continue;
            }
            let mut regs = base.clone();
            iface_write(&mut regs, f, 0, 1);
            let got = if ngg { vertex(&lane, &regs) } else { pixel(&lane, &regs) };
            assert_eq!(got.err(), Some(name), "{row}");
        }
        let at = ((VGT_SHADER_STAGES_EN - 0x28000) / 4) as usize;
        for bit in (0..8).filter(|&bit| bit != 4) {
            let mut regs = base.clone();
            regs.ctx[at] |= 1 << bit;
            assert_eq!(vertex(&lane, &regs).err(), Some(LEGACY_STAGE_ENABLED), "stage bit {bit}");
        }
    }

    /// covspips2 R3 (rows COVSPIPS-0020, 0054, 0062): VS_HALF_PACK, BC_OPTIMIZE_DISABLE and PARAM_GEN take both values and are counted by name
    /// (`counted_nonzero`), the other bits of their words still refuse as before. Must change nothing: the baseline counts none of the three.
    #[test]
    fn covspips2_counted_fields_with_no_program_visible_effect_are_taken_and_counted() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let lane = lane();
        let mut base = iface_baseline();
        all_interpolants(&mut base);
        let want = pixel(&lane, &base).unwrap();
        let want_vertex = vertex(&lane, &base).unwrap();
        assert!(counted_nonzero(&base).iter().all(|n| !n.contains("VS_HALF_PACK") && !n.contains("BC_OPTIMIZE") && !n.contains("PARAM_GEN")));
        for (row, name, vertex_side) in [("ctx-0324", "SPI_VS_OUT_CONFIG.VS_HALF_PACK", true), ("ctx-0370", "SPI_PS_IN_CONTROL.BC_OPTIMIZE_DISABLE", false), ("ctx-1091", "SPI_PS_IN_CONTROL.PARAM_GEN", false)] {
            let f = FIELDS.iter().find(|f| f.row == row).unwrap();
            assert!(matches!(f.rule, Rule::Counted) && f.refusal.is_empty(), "{row}");
            for x in 0..2 {
                let mut regs = base.clone();
                iface_write(&mut regs, f, 0, x);
                assert_eq!(pixel(&lane, &regs).unwrap(), want, "{row} {x}: the pixel stage is the same");
                assert_eq!(vertex(&lane, &regs).unwrap(), want_vertex, "{row} {x}: the vertex stage is the same");
                assert_eq!(counted_nonzero(&regs).contains(&name), x == 1, "{row} {x}");
                let _ = vertex_side;
            }
        }
    }

    /// covspips2 R2 (rows COVSPIPS-0039, 0040, 0041, 0042): the layout bits PERSP_PULL_MODEL (3), LINE_STIPPLE_TEX (7), ANCILLARY (13) and
    /// POS_FIXED_PT (15) are taken at decode, alone and with the enable bit, and the spec carries them in its layout word; a layout bit with no enable
    /// bit is the same. Must change nothing: the layout bits the translation has values for give the spec they gave.
    #[test]
    fn covspips2_layout_vgpr_bits_are_taken_at_decode_and_carried_in_the_layout_word() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let lane = lane();
        let base = iface_baseline();
        let want = pixel(&lane, &base).unwrap();
        for bit in [3u8, 7, 13, 15] {
            let mut regs = base.clone();
            ctx_addr_write(&mut regs, 0x286D0, bit, 1);
            let spec = pixel(&lane, &regs).unwrap();
            assert_eq!(spec.ps_input_addr, want.ps_input_addr | 1 << bit, "ADDR bit {bit}");
            ctx_addr_write(&mut regs, 0x286CC, bit, 1);
            assert_eq!(pixel(&lane, &regs).unwrap(), spec, "ENA and ADDR bit {bit}");
        }
    }

    /// Must change nothing: the values the seven saved frames write for these registers (every distinct value of the command-stream scan
    /// that is in force at a draw) are all taken, and the spec of the draw is the baseline's but for the fields the decode reads.
    #[test]
    fn r8_the_values_the_saves_write_are_taken() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let lane = lane();
        let write = |regs: &mut Regs, addr: u32, v: u32| {
            if addr >= 0x28000 {
                regs.ctx[((addr - 0x28000) / 4) as usize] = v;
            } else {
                regs.sh[((addr - 0xB000) / 4) as usize] = v;
            }
        };
        // (address, the saves' values)
        let table: &[(u32, &[u32])] = &[
            (0x286C4, &[0x0, 0x2, 0x4, 0x6, 0x8, 0xA, 0xC, 0x80]),
            (0x286D4, &[0x1]),
            (0x286D8, &[0x0, 0x1, 0x2, 0x3, 0x4, 0x5, 0x6, 0x7]),
            (0x286E0, &[0x0100_0000]),
            (0x28708, &[0x1]),
            (0x2870C, &[0x4, 0x44]),
            (0x28714, &[0x0, 0x4, 0x44, 0x41111, 0x41144, 0x441111, 0x4444_4444]),
            (0xB028, &[0x022C_0000, 0x022C_0001, 0x022C_0043, 0x022C_00C2, 0x022C_00C4, 0x022C_0083]),
            (0xB02C, &[0x0, 0x4, 0x8, 0x20, 0x38, 0x104]),
            (0xB228, &[0x622C_0042, 0x622C_0082, 0x622C_00C2, 0x622C_00C4, 0x622C_0104, 0x622C_0106]),
            (0xB22C, &[0x30000, 0x30004, 0x30006, 0x30010, 0x30018]),
        ];
        let is_vertex = |a: u32| matches!(a, 0x286C4 | 0x28708 | 0x2870C | 0xB228 | 0xB22C);
        for (addr, values) in table {
            for &v in *values {
                let mut regs = iface_baseline();
                write(&mut regs, *addr, v);
                let r = if is_vertex(*addr) { vertex(&lane, &regs).map(|_| ()) } else { pixel(&lane, &regs).map(|_| ()) };
                assert_eq!(r, Ok(()), "0x{addr:X} = 0x{v:X}");
            }
        }
        // The pair (enabled inputs, laid-out inputs) the saves write, and the interpolant words: an offset 0 to 31 with or without the flat bit.
        for ena in [0x2, 0x302, 0x402, 0x802, 0xB02, 0x1002, 0x1302] {
            let mut regs = iface_baseline();
            write(&mut regs, 0x286CC, ena);
            write(&mut regs, 0x286D0, ena);
            write(&mut regs, 0x286D8, 7);
            for n in 0..7 {
                regs.ctx[((SPI_PS_INPUT_CNTL_0 - 0x28000) / 4) as usize + n] = (n as u32 * 5 % 32) | if n % 2 == 1 { 0x400 } else { 0 };
            }
            let spec = pixel(&lane, &regs).unwrap_or_else(|e| panic!("{ena:#x}: {e}"));
            assert_eq!(spec.ps_input_addr, ena);
            assert_eq!(spec.ps_inputs.len(), 7);
            assert!(spec.ps_inputs.iter().enumerate().all(|(n, i)| u32::from(i.param) == n as u32 * 5 % 32 && i.flat == (n % 2 == 1)));
        }
    }

    /// desc-0050: a T# whose TYPE (word3[31:28]) is 0 (a buffer) or 1 to 7 (reserved) read by an image instruction is refused by its value;
    /// the types 8 to 15 name a dimension (RDNA 2 ISA, Table 45).
    #[test]
    fn r8_a_t_sharp_type_of_a_buffer_or_a_reserved_value_is_refused_by_its_value() {
        for ty in 0..8u32 {
            assert_eq!(ImageDim::from_type(ty, 1), None, "{ty}");
            let name = image_type_name(ty);
            assert!(name.starts_with("image_type_unknown:"), "{name}");
            assert!(name.contains(&ty.to_string()), "{name}");
            assert_eq!(name.contains("buffer"), ty == 0, "{name}");
        }
        for ty in 8..16u32 {
            assert!(ImageDim::from_type(ty, 1).is_some(), "{ty}");
        }
    }

    /// covdesc2t2 R3 (COVDESC-0003, 0004, 0046): an unbound T# (FORMAT INVALID or in no AMD table, an all-zero T# included) is bound as the zero stand-in of the dimension
    /// the code's MIMG DIM names, the spec of which the code accepts; a bound T# is its own words; the forms the stand-in does not model keep the words (and their refusal).
    #[test]
    fn covdesc2t2_an_unbound_t_sharp_is_the_zero_stand_in_of_the_dimension_the_code_names() {
        let facts = |dims: &[u8]| translate::MimgFacts { dims: dims.iter().copied().collect(), ..Default::default() };
        let bound = [0x0010_0000u32, 56 << 20, 15 | (1 << 31), 9 << 28, 0, 0, 0, 0];
        for (dim, ty, depth, want) in [(0u8, 8u32, 1u32, ImageDim::D1), (1, 9, 1, ImageDim::D2), (2, 10, 1, ImageDim::D3), (3, 11, 6, ImageDim::Cube),
                                        (4, 12, 1, ImageDim::D1Array), (5, 13, 1, ImageDim::D2Array)] {
            for unbound in [[0u32; 8], [0x0010_0000, 0, 15 | (1 << 31), 0, 0, 0, 0, 0], [0x0010_0000, 200 << 20, 15, (9 << 28) | 0x1234, 3, 0, 0, 0]] {
                let f = facts(&[dim]);
                for written in [false, true] {
                    let got = bound_image_words(unbound, Some(&f), written, false);
                    assert_eq!(got, super::super::images::unbound_words(ty, depth, written), "dim {dim}");
                    let t = Tsharp::decode(&got);
                    let mut shape = ImageDim::from_type(t.ty, t.depth).unwrap();
                    assert_eq!(shape, want);
                    assert!(dim_agrees(&mut shape, &f), "the code accepts the spec of dim {dim}");
                    assert_eq!(compute::image_spec(&t), Ok(ResSpec::Image { dim: want, class: NumClass::Float, depth: false }));
                }
            }
        }
        // The lowest DIM names it when the code names several (a 2D T# is read as plain and as array alike).
        assert_eq!(Tsharp::decode(&bound_image_words([0; 8], Some(&facts(&[5, 1])), false, false)).ty, 9);
        // Must change nothing: a bound T# is its own words, with and without facts, written or not.
        for f in [None, Some(facts(&[1])), Some(facts(&[]))] {
            for written in [false, true] {
                assert_eq!(bound_image_words(bound, f.as_ref(), written, false), bound);
            }
        }
        // The forms a scratch image cannot give since covdesc2t4 are the NULL stand-ins (`covdesc2t4_the_null_stand_in_is_every_use_a_scratch_image_cannot_give`).
    }

    /// covdesc2t3 R3b (COVDESC-0003, 0046): the kind of the stand-in follows the code. A non-returning atomic is the integer stand-in of its class (R32 UINT or SINT) in the scratch slot,
    /// whatever `written` says; a depth comparison is the depth stand-in of the dimensions a depth twin serves; a multisampled DIM is the 8-sample stand-in; no MIMG DIM names the
    /// T#'s own TYPE (a TYPE that is no image dimension is the 2D one); every other form is the colour stand-in as before. A bound T# is its own words (must change nothing).
    #[test]
    fn covdesc2t3_the_stand_in_kind_follows_the_instructions() {
        use super::super::images::{StandIn, unbound_words_of};
        let facts = |dims: &[u8]| translate::MimgFacts { dims: dims.iter().copied().collect(), ..Default::default() };
        for (dim, ty, depth) in [(0u8, 8u32, 1u32), (1, 9, 1), (2, 10, 1), (3, 11, 6), (4, 12, 1), (5, 13, 1)] {
            for (class, kind) in [(NumClass::Uint, StandIn::Uint), (NumClass::Sint, StandIn::Sint)] {
                for written in [false, true] {
                    let f = translate::MimgFacts { atomic: Some(class), ..facts(&[dim]) };
                    let got = bound_image_words([0; 8], Some(&f), written, false);
                    assert_eq!(got, unbound_words_of(kind, ty, depth, true), "atomic dim {dim}");
                    assert!(super::super::images::is_unbound_scratch(Tsharp::decode(&got).base));
                    assert_eq!(Tsharp::decode(&got).format, if kind == StandIn::Uint { 20 } else { 21 });
                }
            }
            if dim != 2 {
                let f = translate::MimgFacts { compared: true, ..facts(&[dim]) };
                assert_eq!(bound_image_words([0; 8], Some(&f), false, false), unbound_words_of(StandIn::Depth, ty, depth, false), "compare dim {dim}");
                assert_eq!(Tsharp::decode(&unbound_words_of(StandIn::Depth, ty, depth, false)).format, 22);
            }
        }
        // A signed min or max makes the whole resource the signed class (`mimg_facts`).
        let mixed = translate::MimgFacts { atomic: Some(NumClass::Sint), ..facts(&[1]) };
        assert_eq!(Tsharp::decode(&bound_image_words([0; 8], Some(&mixed), false, false)).format, 21);
        // The multisampled dimensions (6 plain, 7 array): the 8-sample stand-in, a read and (named later, `texture_msaa_store`) a scratch.
        for (dim, ty) in [(6u8, 14u32), (7, 15)] {
            for written in [false, true] {
                let got = bound_image_words([0; 8], Some(&facts(&[dim])), written, false);
                assert_eq!(got, unbound_words_of(StandIn::Colour, ty, 1, written), "dim {dim}");
                let t = Tsharp::decode(&got);
                assert_eq!((t.ty, t.base_level, t.last_level, t.max_mip, t.sw_mode), (ty, 0, 3, 3, 24));
            }
        }
        // No MIMG DIM names the resource: the T#'s own TYPE, else the 2D one; the kind is the colour one.
        for (ty, want, depth) in [(8u32, 8u32, 1u32), (9, 9, 1), (10, 10, 1), (11, 11, 6), (12, 12, 1), (13, 13, 1), (14, 14, 1), (15, 15, 1), (0, 9, 1), (3, 9, 1), (7, 9, 1)] {
            for f in [None, Some(facts(&[]))] {
                let w = [0, 0, 0, ty << 28, 0, 0, 0, 0];
                assert_eq!(bound_image_words(w, f.as_ref(), false, false), unbound_words_of(StandIn::Colour, want, depth, false), "type {ty}");
            }
        }
        // The code's DIM wins over the T#'s own TYPE.
        assert_eq!(bound_image_words([0, 0, 0, 10 << 28, 0, 0, 0, 0], Some(&facts(&[1])), false, false), unbound_words_of(StandIn::Colour, 9, 1, false));
        // Must change nothing: a bound T# is its own words for every kind of facts.
        let bound = [0x0010_0000u32, 56 << 20, 15 | (1 << 31), 9 << 28, 0, 0, 0, 0];
        for f in [translate::MimgFacts { atomic: Some(NumClass::Uint), ..facts(&[1]) }, translate::MimgFacts { compared: true, ..facts(&[1]) }, facts(&[6]), facts(&[])] {
            assert_eq!(bound_image_words(bound, Some(&f), true, false), bound);
        }
        // Every kind has its own slots: no two (kind, TYPE, written) share a base, none is unbound itself.
        let mut bases = std::collections::BTreeSet::new();
        for kind in [StandIn::Colour, StandIn::Depth, StandIn::Uint, StandIn::Sint] {
            for ty in 8..16u32 {
                for written in [false, true] {
                    let w = unbound_words_of(kind, ty, 1, written);
                    assert!(!super::super::images::is_unbound(&w));
                    assert!(bases.insert(Tsharp::decode(&w).base));
                    assert_eq!(StandIn::of_base(Tsharp::decode(&w).base), Some(kind));
                    assert_eq!(super::super::images::is_unbound_scratch(Tsharp::decode(&w).base), written);
                }
            }
        }
        assert_eq!(bases.len(), 64);
        assert_eq!(StandIn::of_base(0x10_0000_0000), None);
    }

    /// covdesc2t4 R3c (COVDESC-0003e, 0003f, 0003g): the forms a scratch or depth-twin image cannot give are the NULL stand-ins (robustness2 null descriptor: reads return zero, stores and
    /// atomics are discarded). A returning atomic (any dimension, the integer kind of its class), a multisampled atomic, an atomic beside a load, a store beside a load or a sample, and
    /// a depth comparison of a 3D or multisampled DIM are null; the forms of covdesc2t3 (a non-returning atomic, a store alone, a load alone, a 2D-like compare) keep their stand-ins; a bound
    /// T# is its own words (must change nothing).
    #[test]
    fn covdesc2t4_the_null_stand_in_is_every_use_a_scratch_image_cannot_give() {
        use super::super::images::{StandIn, is_null_stand_in, is_unbound, is_unbound_scratch, unbound_null_words_of, unbound_words_of};
        let facts = |dims: &[u8]| translate::MimgFacts { dims: dims.iter().copied().collect(), ..Default::default() };
        let dims = [(0u8, 8u32, 1u32), (1, 9, 1), (2, 10, 1), (3, 11, 6), (4, 12, 1), (5, 13, 1), (6, 14, 1), (7, 15, 1)];
        for (dim, ty, depth) in dims {
            let msaa = dim >= 6;
            for (class, kind) in [(NumClass::Uint, StandIn::Uint), (NumClass::Sint, StandIn::Sint)] {
                for (written, read) in [(false, false), (true, false), (true, true), (false, true)] {
                    // A returning atomic: the unbound resource returns zero, the scratch what earlier atomics wrote.
                    let f = translate::MimgFacts { atomic: Some(class), atomic_returns: true, ..facts(&[dim]) };
                    assert_eq!(bound_image_words([0; 8], Some(&f), written, read), unbound_null_words_of(kind, ty, depth), "returning atomic dim {dim}");
                    // A non-returning atomic keeps its scratch unless the resource is loaded too, or is multisampled (no scratch of it).
                    let f = translate::MimgFacts { atomic: Some(class), ..facts(&[dim]) };
                    let got = bound_image_words([0; 8], Some(&f), written, read);
                    if msaa || (written && read) {
                        assert_eq!(got, unbound_null_words_of(kind, ty, depth), "atomic dim {dim} {written} {read}");
                    } else {
                        assert_eq!(got, unbound_words_of(kind, ty, depth, true), "atomic dim {dim} {written} {read}");
                    }
                }
            }
            // A depth comparison: the depth twin where there is one, else the null stand-in (Vulkan: no depth image of a 3D or multisampled one).
            let f = translate::MimgFacts { compared: true, ..facts(&[dim]) };
            for (written, read) in [(false, true), (false, false), (true, true)] {
                let got = bound_image_words([0; 8], Some(&f), written, read);
                if matches!(dim, 2 | 6 | 7) {
                    assert_eq!(got, unbound_null_words_of(StandIn::Depth, ty, depth), "compare dim {dim}");
                    assert!(is_null_stand_in(Tsharp::decode(&got).base));
                } else {
                    assert_eq!(got, unbound_words_of(StandIn::Depth, ty, depth, written), "compare dim {dim}");
                }
            }
            // A store beside a load: the load reads zero whatever the store wrote. A store alone and a load alone keep their images.
            let f = facts(&[dim]);
            assert_eq!(bound_image_words([0; 8], Some(&f), true, true), unbound_null_words_of(StandIn::Colour, ty, depth), "store and load dim {dim}");
            assert_eq!(bound_image_words([0; 8], Some(&f), true, false), unbound_words_of(StandIn::Colour, ty, depth, true), "store dim {dim}");
            assert_eq!(bound_image_words([0; 8], Some(&f), false, true), unbound_words_of(StandIn::Colour, ty, depth, false), "load dim {dim}");
            // No MIMG facts at all (nothing names the resource): the store beside a load is null as well.
            let w = [0, 0, 0, ty << 28, 0, 0, 0, 0];
            assert_eq!(bound_image_words(w, None, true, true), unbound_null_words_of(StandIn::Colour, ty, if ty == 11 { 6 } else { 1 }));
        }
        // The null stand-in is an ordinary T# of its kind (so the spec, the class and the translation are the kind's), at a base of its own range, never itself unbound.
        let mut bases = std::collections::BTreeSet::new();
        for kind in [StandIn::Colour, StandIn::Depth, StandIn::Uint, StandIn::Sint] {
            for ty in 8..16u32 {
                let w = unbound_null_words_of(kind, ty, 1);
                let t = Tsharp::decode(&w);
                assert!(!is_unbound(&w) && is_null_stand_in(t.base) && !is_unbound_scratch(t.base) && !super::super::images::is_unbound_base(t.base));
                assert_eq!(StandIn::of_base(t.base), Some(kind));
                assert_eq!(t.format, Tsharp::decode(&unbound_words_of(kind, ty, 1, false)).format);
                assert!(bases.insert(t.base), "{kind:?} {ty}");
                // The words of the scratch twin differ in the base alone.
                let twin = unbound_words_of(kind, ty, 1, false);
                assert_eq!(w[2..], twin[2..]);
            }
        }
        assert_eq!(bases.len(), 32);
        assert!(!is_null_stand_in(0x10_0000_0000));
        // Must change nothing: a bound T# is its own words for every kind of facts, written or read.
        let bound = [0x0010_0000u32, 56 << 20, 15 | (1 << 31), 9 << 28, 0, 0, 0, 0];
        let returning = translate::MimgFacts { atomic: Some(NumClass::Uint), atomic_returns: true, ..facts(&[1]) };
        let compared = translate::MimgFacts { compared: true, ..facts(&[2]) };
        for f in [&returning, &compared] {
            for (written, read) in [(false, false), (true, true), (true, false)] {
                assert_eq!(bound_image_words(bound, Some(f), written, read), bound);
            }
        }
    }

    /// desc-0079: every (T# dimension, MIMG DIM) pair is agreed where the instruction's DIM names the T#'s dimension (the 2D T# read as the
    /// 2D array aside, `a_2d_t_sharp_read_with_the_2d_array_dim_agrees_whatever_its_slices`), and every other pair is
    /// `image_type_not_dim`.
    #[test]
    fn r8_every_other_type_and_dim_pair_is_image_type_not_dim() {
        use ImageDim::*;
        let dims = [D1, D2, D3, Cube, D1Array, D2Array, D2Msaa, D2MsaaArray, CubeArray];
        for dim in dims {
            for mimg in 0..8u8 {
                let facts = translate::MimgFacts { dims: [mimg].into_iter().collect(), filtered: true, compared: false, slice_clamped: 0, atomic: None, atomic_returns: false, stored: false };
                let mut res = vec![ResSpec::Image { dim, class: NumClass::Float, depth: false }];
                let out = one_form_images(&mut res, &[(0, facts)], 0);
                let names = translate::dims_of_mimg(mimg).contains(&dim);
                let two_d_as_array = dim == D2 && mimg == 5;
                if names || two_d_as_array {
                    assert_eq!(out, Ok(()), "{dim:?} {mimg}");
                } else {
                    assert_eq!(out, Err("image_type_not_dim"), "{dim:?} {mimg}");
                }
            }
        }
    }

    /// Every field the decode takes only some values of (`Rule::Only`), on every register instance a production state holds a value of
    /// (a console default, Mesa's clear-state value, AMD's reset value), holds a value the decode takes when the field's value is not 0. A
    /// nonzero default that met a refusing field would refuse the first draw of a queue that never wrote the register (the SH defaults of the
    /// draw stages: RSRC3 and RSRC4 of the PS, GS and HS, CHKSUM_HS, and the context defaults). A field that holds 0 is the state the file held
    /// before the console defaults (every register 0): the fields whose rule takes only another value (the float mode and DX10 clamp of RSRC1,
    /// FRONT_FACE_ALL_BITS, the console's zero RSRC words) are the ones the game writes with each program or pass, and a draw that does not is
    /// refused by the field's own name, as it was.
    #[test]
    fn every_default_of_the_production_states_meets_the_stage_field_rules() {
        let mut cleared = Regs::fresh();
        cleared.clear_context();
        let mut reset = Regs::fresh();
        reset.clear_sh();
        let mut bad = Vec::new();
        let mut checked = 0;
        for (state, regs) in [("fresh", Regs::fresh()), ("cleared", cleared), ("acb reset", reset)] {
            for f in FIELDS {
                let Rule::Only(values) = f.rule else { continue };
                for k in 0..u32::from(f.inst) {
                    let addr = f.addr + k * u32::from(f.stride);
                    let (space, index) = match f.sp {
                        Sp::Ctx => (crate::gpu::native_frame::regs::Space::Ctx, (addr - 0x28000) / 4),
                        Sp::Sh => (crate::gpu::native_frame::regs::Space::Sh, (addr - 0xB000) / 4),
                    };
                    if !regs.proven(space, index) {
                        continue;
                    }
                    checked += 1;
                    let x = (regs.get(space, index) >> f.lo) & (((1u64 << f.w) - 1) as u32);
                    if x != 0 && !values.contains(&x) {
                        bad.push(format!("{state}: {} [{addr:#x}] bits {}..{} = {x:#x}, the decode takes {values:?}", f.row, f.lo, u32::from(f.lo) + u32::from(f.w) - 1));
                    }
                }
            }
        }
        assert!(checked > 100, "{checked}");
        assert!(bad.is_empty(), "{bad:#?}");
    }
}

/// The pixel stage's input words (SPI_BARYC_CNTL POS_FLOAT_ULC, FRONT_FACE_ALL_BITS and the four CNTL bits, SPI_PS_INPUT_CNTL CYL_WRAP).
#[cfg(test)]
mod psinputs_tests {
    use super::*;

    fn pixel(device: DeviceFacts, regs: &Regs) -> Result<Spec, &'static str> {
        NativeStages::with_device(false, device).pixel_spec(regs).map_err(|e| e.detail)
    }

    fn set_row(regs: &mut Regs, row: &str, x: u32) {
        let f = FIELDS.iter().find(|f| f.row == row).unwrap();
        iface_write(regs, f, 0, x);
    }

    fn input_word(n: usize) -> usize {
        ((SPI_PS_INPUT_CNTL_0 - 0x28000) / 4) as usize + n
    }

    fn with_inputs(addr: u32) -> Regs {
        let mut regs = iface_baseline();
        regs.ctx[((SPI_PS_INPUT_ENA - 0x28000) / 4) as usize] = addr;
        regs.ctx[((SPI_PS_INPUT_ADDR - 0x28000) / 4) as usize] = addr;
        regs
    }

    /// covspips5 (rows COVSPIPS-0055 to COVSPIPS-0058): the four SPI_BARYC_CNTL CNTL bits are taken at both values on every layout of the pairs, counted by name
    /// when set, and change nothing of the spec (`baryc_cntl_native_way`); POS_FLOAT_LOCATION still refuses its other values. Must change nothing: 0 counts nothing.
    #[test]
    fn covspips5_baryc_cntl_bits_are_taken_counted_and_change_nothing() {
        let dev = DeviceFacts::default();
        let names = ["SPI_BARYC_CNTL.PERSP_CENTER_CNTL", "SPI_BARYC_CNTL.PERSP_CENTROID_CNTL", "SPI_BARYC_CNTL.LINEAR_CENTER_CNTL", "SPI_BARYC_CNTL.LINEAR_CENTROID_CNTL"];
        for addr in [0x2u32, 0x7, 0x70, 0x77, 0x1302] {
            let mut regs = with_inputs(addr);
            baryc_set(&mut regs, 0);
            let zero = pixel(dev, &regs).unwrap();
            assert!(counted_nonzero(&regs).iter().all(|n| !n.starts_with("SPI_BARYC_CNTL.")), "{addr:#x}");
            for (n, (row, name)) in ["ctx-0372", "ctx-0373", "ctx-0374", "ctx-0375"].into_iter().zip(names).enumerate() {
                baryc_set(&mut regs, 1 << (4 * n));
                assert_eq!(pixel(dev, &regs).unwrap(), zero, "{addr:#x} {row}");
                assert_eq!(counted_nonzero(&regs).into_iter().filter(|c| c.starts_with("SPI_BARYC_CNTL.")).collect::<Vec<_>>(), vec![name], "{addr:#x} {row}");
            }
            baryc_set(&mut regs, 0x1111);
            assert_eq!(pixel(dev, &regs).unwrap(), zero, "{addr:#x} all four");
            baryc_set(&mut regs, 0x1 | (1 << 17));
            assert_eq!(pixel(dev, &regs).err(), Some("ps_baryc_cntl"), "{addr:#x}: POS_FLOAT_LOCATION 1 stays refused beside a CNTL bit");
        }
    }

    /// ctx-0377: POS_FLOAT_ULC 0 and 1 are both taken. 1 is a word of the spec for a program that has POS_X or POS_Y in its input
    /// address (bits 8 and 9) and changes nothing for one that has neither (must change nothing: the same spec as 0).
    #[test]
    fn pos_float_ulc_is_a_spec_word_only_for_a_program_that_reads_the_position() {
        let dev = DeviceFacts::default();
        for addr in [0x2u32, 0x102, 0x202, 0x302, 0x402, 0x702] {
            let regs = with_inputs(addr);
            let off = pixel(dev, &regs).unwrap();
            assert!(!off.ps_words.pos_ulc && off.ps_words.is_default(), "{addr:#x}");
            let mut on_regs = regs.clone();
            set_row(&mut on_regs, "ctx-0377", 1);
            let on = pixel(dev, &on_regs).unwrap();
            let reads_xy = addr & 0x300 != 0;
            assert_eq!(on.ps_words.pos_ulc, reads_xy, "{addr:#x}");
            if !reads_xy {
                assert_eq!(on, off, "{addr:#x}: a program that reads no x or y keeps its spec");
            } else {
                assert_ne!(on.to_words(), off.to_words());
                assert_ne!(spec_hash_of(&on), spec_hash_of(&off));
            }
        }
    }

    fn spec_hash_of(s: &Spec) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        s.hash(&mut h);
        h.finish()
    }

    fn baryc_set(regs: &mut Regs, word: u32) {
        regs.ctx[((SPI_BARYC_CNTL - 0x28000) / 4) as usize] = word;
    }

    /// ctx-0378: FRONT_FACE_ALL_BITS 0 and 1 are both taken, each as its own form (`PsWords::front_all_bits`: 1 is a word of the spec for a
    /// program that has the front face VGPR, bit 12 of its input address, and changes nothing for one that has not; 0 is the default words
    /// the saves' spec has); ctx-0372 to 0375: the CNTL bits are refused by the name that says their meaning has not been read, 0 taken.
    #[test]
    fn front_face_all_bits_is_taken_at_both_values_and_the_cntl_bits_are_refused_by_name() {
        let dev = DeviceFacts::default();
        for addr in [0x2u32, 0x1002, 0x1302, 0x1000, 0x302] {
            let mut regs = with_inputs(addr);
            baryc_set(&mut regs, 0);
            let zero = pixel(dev, &regs).unwrap();
            assert!(zero.ps_words.is_default() && !zero.ps_words.front_all_bits, "{addr:#x}");
            baryc_set(&mut regs, 0x0100_0000);
            let one = pixel(dev, &regs).unwrap();
            let reads_face = addr & 0x1000 != 0;
            assert_eq!(one.ps_words.front_all_bits, reads_face, "{addr:#x}");
            if reads_face {
                assert_ne!(one.to_words(), zero.to_words(), "{addr:#x}");
                assert_ne!(spec_hash_of(&one), spec_hash_of(&zero), "{addr:#x}");
                let mut same = one.clone();
                same.ps_words = translate::PsWords::default();
                assert_eq!(same, zero, "{addr:#x}: the form is the only difference");
            } else {
                assert_eq!(one, zero, "{addr:#x}: a program without the front face keeps its spec");
            }
        }
        // covspips5: the four CNTL bits are taken at both values (the native way, `src::CNTLS`) and change nothing of the spec.
        for row in ["ctx-0372", "ctx-0373", "ctx-0374", "ctx-0375"] {
            let mut regs = with_inputs(0x2);
            let base = pixel(dev, &regs).unwrap();
            set_row(&mut regs, row, 1);
            assert_eq!(pixel(dev, &regs).unwrap(), base, "{row}");
            assert!(counted_nonzero(&regs).iter().any(|n| n.starts_with("SPI_BARYC_CNTL.")), "{row}: counted by name");
            set_row(&mut regs, row, 0);
            assert!(pixel(dev, &regs).is_ok() && counted_nonzero(&regs).iter().all(|n| !n.starts_with("SPI_BARYC_CNTL.")), "{row}");
        }
        // The census rows: POS_FLOAT_ULC counted when set, FRONT_FACE_ALL_BITS by value, CYL_WRAP by mask.
        let mut counts = std::collections::BTreeMap::new();
        note_ps_words(&mut counts, 0x0110_0000, &translate::PsWords { pos_ulc: true, cyl_wrap: vec![0, 5], ..translate::PsWords::default() });
        note_ps_words(&mut counts, 0, &translate::PsWords::default());
        let line = counts.into_iter().map(|(k, v)| format!("{k}={v}")).collect::<Vec<_>>().join(" ");
        assert_eq!(line, "ps_cyl_wrap:5=1 ps_front_face_bits:0=1 ps_front_face_bits:1=1 ps_pos_ulc=1", "{line}");
    }

    /// `ps_words_of` (the draw's and the whole-game store's one rule): every combination of the three words, on programs that do and do
    /// not read what the word changes.
    #[test]
    fn ps_words_of_takes_every_value_where_the_program_reads_it() {
        for baryc in [0u32, 1 << 20, 1 << 24, 1 << 20 | 1 << 24, 0x11] {
            for addr in [0u32, 0x2, 0x100, 0x200, 0x300, 0x1000, 0x1300, 0x1302] {
                let w = ps_words_of(baryc, addr, &[]);
                assert_eq!(w.pos_ulc, baryc >> 20 & 1 != 0 && addr & 0x300 != 0, "{baryc:#x} {addr:#x}");
                assert_eq!(w.front_all_bits, baryc >> 24 & 1 != 0 && addr & 0x1000 != 0, "{baryc:#x} {addr:#x}");
                assert!(w.cyl_wrap.is_empty());
            }
        }
        assert!(ps_words_of(0x01_10_00_11, 0, &[]).is_default(), "the CNTL bits and a program with no input are not words");
        // A wrapped smooth channel counts, a flat or constant one and a zero mask do not.
        let w = ps_words_of(0, 2, &[1 | 0xA << 13, 2 | 1 << 10 | 0xF << 13, 0x20 | 0xF << 13, 0]);
        assert_eq!(w.cyl_wrap, vec![0xA, 0, 0, 0]);
        assert!(ps_words_of(0, 2, &[1, 2 | 1 << 10 | 0xF << 13, 0x20 | 0xF << 13]).is_default());
    }

    fn pairs_header(pairs: &[(u32, u32)]) -> Vec<u8> {
        let mut header = vec![0u8; 0x1e];
        header[0x1b] = pairs.len() as u8;
        header.extend(pairs.iter().flat_map(|(reg, value)| reg.to_le_bytes().into_iter().chain(value.to_le_bytes())));
        header
    }

    /// The whole-game builder's words (`wholeset::file_ps_words`, from the shader object's own register pairs) equal the draw's
    /// (`pixel_spec`, from the draw's registers) for the default words and every non-default value of each word, and a stage with none
    /// has the default words (its key is unchanged). A header with no SPI_BARYC_CNTL pair is the register's reset value.
    #[test]
    fn whole_game_words_equal_the_draws_for_default_and_non_default_words() {
        use crate::gpu::native_pass::direct::store::wholeset::file_ps_words;
        let offered = DeviceFacts { barycentric: true, ..DeviceFacts::default() };
        for addr in [0x2u32, 0x302, 0x1002, 0x1302] {
            for baryc in [0u32, 1 << 20, 1 << 24, 1 << 20 | 1 << 24] {
                for mask in [0u32, 5, 0xF] {
                    // Interpolant 0 smooth, 1 flat, 2 a constant (OFFSET 0x20): only the first wraps.
                    let controls = [1 | mask << 13, 2 | 1 << 10 | mask << 13, 0x20 | 1 << 8 | mask << 13];
                    let mut regs = with_inputs(addr);
                    regs.ctx[((SPI_PS_IN_CONTROL - 0x28000) / 4) as usize] = 3;
                    baryc_set(&mut regs, baryc);
                    for (n, c) in controls.iter().enumerate() {
                        regs.ctx[input_word(n)] = *c;
                    }
                    let live = pixel(offered, &regs).unwrap();
                    let mut pairs = vec![(0x1b6u32, 3u32), (0x1b8, baryc)];
                    pairs.extend(controls.iter().enumerate().map(|(n, c)| (0x191 + n as u32, *c)));
                    let whole = file_ps_words(&offered, &pairs_header(&pairs), addr).unwrap();
                    assert_eq!(whole, live.ps_words, "{addr:#x} {baryc:#x} {mask}");
                    let reads_something = (baryc >> 20 & 1 != 0 && addr & 0x300 != 0) || (baryc >> 24 & 1 != 0 && addr & 0x1000 != 0) || mask != 0;
                    assert_eq!(whole.is_default(), !reads_something, "{addr:#x} {baryc:#x} {mask}");
                    // The same stage on a device without per-vertex values: both refuse a wrapped channel by name.
                    let refused = file_ps_words(&DeviceFacts::default(), &pairs_header(&pairs), addr);
                    assert_eq!(refused.err(), (mask != 0).then_some(translate::CYL_WRAP_UNOFFERED), "{addr:#x} {mask}");
                    assert_eq!(pixel(DeviceFacts::default(), &regs).err(), (mask != 0).then_some(translate::CYL_WRAP_UNOFFERED));
                }
            }
        }
        // No SPI_BARYC_CNTL pair: the reset value 0, the default words. A duplicated pair names no value: refused.
        let bare = pairs_header(&[(0x1b6, 1), (0x191, 1)]);
        assert!(file_ps_words(&offered, &bare, 0x1302).unwrap().is_default());
        let twice = pairs_header(&[(0x1b6, 1), (0x1b8, 0), (0x1b8, 1 << 24)]);
        assert_eq!(file_ps_words(&offered, &twice, 0x1302).err(), Some("pixel_input_differs"));
    }

    /// ctx-0304: CYL_WRAP, every mask of the four bits, on an interpolant read from a parameter. The device offers per-vertex values: the
    /// mask is the spec's word for that interpolant; a flat or constant interpolant keeps none. The device does not: refused by name.
    #[test]
    fn cyl_wrap_is_a_spec_word_with_per_vertex_values_and_refused_without() {
        let offered = DeviceFacts { barycentric: true, ..DeviceFacts::default() };
        let plain = pixel(offered, &with_inputs(0x2)).unwrap();
        assert!(plain.ps_words.is_default());
        for mask in 0..16u32 {
            let mut regs = with_inputs(0x2);
            regs.ctx[((SPI_PS_IN_CONTROL - 0x28000) / 4) as usize] = 3;
            // Interpolant 0 smooth, 1 flat, 2 a constant (OFFSET 0x20): only the first wraps.
            regs.ctx[input_word(0)] = 1 | mask << 13;
            regs.ctx[input_word(1)] = 2 | 1 << 10 | mask << 13;
            regs.ctx[input_word(2)] = 0x20 | 1 << 8 | mask << 13;
            let got = pixel(offered, &regs).unwrap();
            assert_eq!(got.ps_words.wrap_of(0), mask as u8, "{mask}");
            assert_eq!((got.ps_words.wrap_of(1), got.ps_words.wrap_of(2)), (0, 0), "{mask}");
            assert_eq!(got.ps_words.cyl_wrap.is_empty(), mask == 0, "{mask}");
            assert_eq!(got.ps_words.pos_ulc, false);
            // The same words without the feature.
            let refused = pixel(DeviceFacts::default(), &regs);
            assert_eq!(refused.err(), (mask != 0).then_some(translate::CYL_WRAP_UNOFFERED), "{mask}");
            // The words are part of the key only when a channel wraps.
            let mut same = got.clone();
            same.ps_words = translate::PsWords::default();
            assert_eq!(spec_hash_of(&same) == spec_hash_of(&got), mask == 0, "{mask}");
        }
        // A wrapped interpolant past the first twenty words (the second register run) counts too.
        let mut regs = with_inputs(0x2);
        regs.ctx[((SPI_PS_IN_CONTROL - 0x28000) / 4) as usize] = 32;
        regs.ctx[input_word(31)] = 0xF << 13;
        assert_eq!(pixel(offered, &regs).unwrap().ps_words.wrap_of(31), 0xF);
    }
}

/// The merged ES+GS wave's user data address (RDNA 2 ISA 3.12.2, Geometry Shader (ES+GS): SGPRs 0 and 1 come from SPI_SHADER_USER_DATA_ADDR_LO/HI_GS): the stage's
/// user words as the SGPR data holds them, and the registers that fill them.
#[cfg(test)]
mod esgs_user_tests {
    use super::*;
    use crate::gpu::native_frame::regs::Space;

    /// `s_load_dwordx2 s[8:9], s[0:1], 0; s_load_dwordx4 s[12:15], s[8:9], 0x10; s_waitcnt; buffer_load_dword v1, v0, s[12:15]; s_endpgm`, and the same
    /// program that loads through its own user words (`s[8:9]`) only.
    const PAIR: [u32; 8] = [0xf404_0200, 0xfa00_0000, 0xf408_0304, 0xfa00_0010, 0xbf8c_c07f, 0xe030_1000, 0x8003_0100, 0xbf81_0000];
    const OWN: [u32; 6] = [0xf408_0304, 0xfa00_0010, 0xbf8c_c07f, 0xe030_1000, 0x8003_0100, 0xbf81_0000];

    fn plan(words: &[u32], count: u16, base: u16) -> Plan {
        rdna::analysis::analyze_native(&rdna::decode_program(words).unwrap(), count, base, &Default::default())
    }

    #[test]
    fn esgs_user_words_take_the_address_registers() {
        let mut regs = Regs::unwritten();
        regs.set(Space::Sh, GS_USER_DATA, 0x1111);
        regs.set(Space::Sh, GS_USER_DATA + 1, 0x2222);
        regs.set(Space::Sh, GS_USER_ADDR, 0xAAAA_0000);
        regs.set(Space::Sh, GS_USER_ADDR + 1, 0xBBBB);
        let with_pair = plan(&PAIR, 2, NGG_USER_BASE);
        assert!(with_pair.user_addr, "{:?}", with_pair.errors);
        let mut buf = [0xFFFF_FFFF; 32];
        let user = stage_user_words(&regs, GS_USER_DATA, 2, &with_pair, &mut buf);
        assert_eq!(user.len(), 32);
        assert_eq!(&user[..2], &[0x1111, 0x2222]);
        assert!(user[2..30].iter().all(|&w| w == 0), "the area is zero padded");
        assert_eq!(&user[30..], &[0xAAAA_0000, 0xBBBB], "the pair is the address registers");
        // No pair in the plan: the registers' own words, borrowed, no copy.
        let own = plan(&OWN, 2, NGG_USER_BASE);
        assert!(!own.user_addr);
        let mut buf = [0xFFFF_FFFF; 32];
        let user = stage_user_words(&regs, GS_USER_DATA, 2, &own, &mut buf);
        assert_eq!(user, &[0x1111, 0x2222]);
        assert_eq!(user.as_ptr(), regs.sh[GS_USER_DATA as usize..].as_ptr());
        assert!(buf.iter().all(|&w| w == 0xFFFF_FFFF), "the buffer is not touched");
        // The pixel and the compute stages never take the pair: their user data starts at s0.
        for base in [PS_USER_DATA, compute::REG_USER_DATA] {
            let mut buf = [0; 32];
            assert_eq!(stage_user_words(&regs, base, 2, &with_pair, &mut buf).len(), 2, "base {base}");
        }
        // The registers: the two address dwords of the merged stage only.
        let addr = u32::from(rdna::analysis::USER_ADDR);
        assert_eq!((user_register(GS_USER_DATA, addr, true), user_register(GS_USER_DATA, addr + 1, true)), (GS_USER_ADDR, GS_USER_ADDR + 1));
        assert_eq!((user_register(GS_USER_DATA, 0, true), user_register(GS_USER_DATA, addr - 1, true)), (GS_USER_DATA, GS_USER_DATA + addr - 1));
        assert_eq!(user_register(GS_USER_DATA, addr + 2, true), GS_USER_DATA + addr + 2);
        assert_eq!((user_register(PS_USER_DATA, addr, false), user_register(PS_USER_DATA, addr + 1, false)), (PS_USER_DATA + addr, PS_USER_DATA + addr + 1));
        assert_eq!(GS_USER_DATA - GS_USER_ADDR, 10, "Mesa gfx103.json: ADDR_LO_GS 0xB208, USER_DATA_GS_0 0xB230, ten dwords later");
    }

    #[test]
    fn esgs_full_user_allocation_uses_the_actual_user_data_registers() {
        // s_load_dwordx4 s[12:15], s[38:39], 0x10; the pointer is real user words 30 and 31.
        let mut words = OWN;
        words[0] = 0xf408_0313;
        let count = user_count(1 << 27);
        assert_eq!(count, 32);
        let plan = plan(&words, count, NGG_USER_BASE);
        assert!(plan.errors.is_empty(), "{:?}", plan.errors);
        assert!(!plan.user_addr);

        let mut regs = Regs::unwritten();
        let first = u32::from(rdna::analysis::USER_ADDR);
        for index in first..32 {
            let reg = user_register(GS_USER_DATA, index, plan.user_addr);
            assert_eq!(reg, GS_USER_DATA + index);
            regs.set(Space::Sh, reg, index);
        }
        regs.set(Space::Sh, GS_USER_ADDR, 0xAAAA);
        regs.set(Space::Sh, GS_USER_ADDR + 1, 0xBBBB);
        let mut buf = [0u32; 32];
        let user = stage_user_words(&regs, GS_USER_DATA, count, &plan, &mut buf);
        assert_eq!(&user[30..], &[30, 31]);
        assert_eq!(user.as_ptr(), regs.sh[GS_USER_DATA as usize..].as_ptr());
    }

    /// The two registers' words are read raw as the hardware loads them: a draw that differs only in `SPI_SHADER_USER_DATA_ADDR_LO_GS` gets other words
    /// (the memo key of the facts copies all 32), a plan with 30 user words keeps its words, and the address pair of a stage that names it is the last
    /// two words however many user words it has.
    #[test]
    fn esgs_stage_user_words_follow_the_registers_at_every_count() {
        let with_pair = plan(&PAIR, 0, NGG_USER_BASE);
        let mut regs = Regs::unwritten();
        for count in [0u16, 1, 2, 21, 30] {
            for k in 0..u32::from(count) {
                regs.set(Space::Sh, GS_USER_DATA + k, 100 + k);
            }
            for lo in [0u32, 0x1234_0000, u32::MAX] {
                regs.set(Space::Sh, GS_USER_ADDR, lo);
                regs.set(Space::Sh, GS_USER_ADDR + 1, 7);
                let mut buf = [0; 32];
                let user = stage_user_words(&regs, GS_USER_DATA, count, &with_pair, &mut buf);
                assert_eq!(user.len(), 32);
                assert!((0..u32::from(count)).all(|k| user[k as usize] == 100 + k));
                assert_eq!((user[30], user[31]), (lo, 7), "count {count}");
            }
        }
    }
}
