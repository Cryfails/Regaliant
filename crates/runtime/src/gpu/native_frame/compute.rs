//! Stage 2, lane G: compute dispatch, the readback programs first.
//!
//! Part 1 (counts, no GPU work): the reader identifies the compute program of every dispatch by its
//! registered content hash (the same value the old core keys programs by: the hash of the program's
//! words up to its last decoded instruction; ported here, not called) and counts, per program,
//! direct and indirect dispatches. Rows: `NFRAME CS ...` (see `render_rows`). A program that is not in
//! the game's shader-object registry counts under `cs_pgm_unregistered`.
//!
//! Part 2 (coded against STAGE2-CONTRACTS.md, no boot yet): `ComputeConsumer` turns a dispatch into a
//! native dispatch: program lookup in the native store, descriptor and buffer resolution through the
//! memory contract, then recording through the submit seam. Everything it cannot prove refuses by name
//! and is counted (owner decision Q5); nothing is guessed (G230). The seams it calls (`ComputeStore`,
//! `GuestMem`, `Completion`, `ResourceResolver`, `DispatchRecorder`) are small traits shaped as the
//! contracts name them; lanes F, M and S implement them and the merge swaps in their real types.
//!
//! No old-core function runs in this file: no `exec`, no program cache of the old front end, no
//! `precompile`, no `gfx_key`, no native-pass hand-back. The only outside reads are the Agc shader
//! registry (the game's own object registrations, in the HLE port) and the guest's memory through
//! `Host`.

use super::issue::allwhy::what_if::{Outcome as RangeOutcome, wifrange::{RangeRule as R, Watch}};

#[cfg(test)]
thread_local! {
    pub(super) static TABLE_DECISION_AUDIT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Unit-audit evidence, separate from replay's symbolic checks. The calling
/// predicate supplies one stable decision ID for both of its exits.
#[inline(always)]
pub(super) fn decisive_table_visit(
    watch: impl Watch, rule: R, part: u8, branch: &'static str, passed: bool, value: Option<u64>,
) {
    #[cfg(test)]
    if watch.enabled() && TABLE_DECISION_AUDIT.get() {
        watch.record(rule, part, RangeOutcome::Selector { taken: passed, route: branch }, value, Some("decisive_table_visit"));
    }
    #[cfg(not(test))]
    let _ = (watch, rule, part, branch, passed, value);
}

use super::prtpics::policy::{Off as PicturesOff, Policy as PicturePolicy};
#[cfg(feature = "loop-watchdog")]
use crate::gpu::native_frame::hostlife::vk_lost;
use super::effects::Host;
use super::bindless::{Key, Purpose, TableExtent, TableLayout, TableRow};
use super::guest::{Addr, Guest, Val, Why, covered};
use super::issue::arena::DeviceRuns;
use super::resolve::{Chain, Job, Src};
use rdna::translate::ring as rc;
use super::regs::{PartialTail, Regs, Space};
use ash::vk;
use std::collections::{BTreeMap, HashMap};
use std::hash::{Hash, Hasher};
use std::num::NonZeroU64;
use std::sync::Arc;

// ---------------------------------------------------------------------------------------------
// Registers and names
// ---------------------------------------------------------------------------------------------

/// COMPUTE_PGM_LO (SH dword index; HI follows).
pub const REG_PGM_LO: u32 = 0x20C;
pub const REG_START_X: u32 = 0x204;
pub const REG_NUM_THREAD_X: u32 = 0x207;
pub const REG_RSRC1: u32 = 0x212;
pub const REG_RSRC2: u32 = 0x213;
/// COMPUTE_PGM_RSRC3 (SH dword index 0x228, byte 0xB8A0).
pub const REG_RSRC3: u32 = 0x228;
/// The bits of COMPUTE_PGM_RSRC2 the translation never reads while TRAP_PRESENT is clear: EXCP_EN_MSB [14:13] and EXCP_EN [30:24] (Mesa
/// gfx103.json). `rdna::translate` reads of `Spec::cs_rsrc2`: the user-SGPR count, the three group-id enables, TG_SIZE_EN, TIDIG_COMP_CNT, LDS_SIZE
/// and TRAP_PRESENT (mem.rs, alu.rs), so a program translated for one value of these bits is the same module for any other.
pub const RSRC2_EXCP_BITS: u32 = (3 << 13) | (0x7F << 24);
/// The bits of a stored program's header RSRC2 a dispatch's RSRC2 must equal: every bit, except the exception enables of a program
/// with no trap handler (RDNA2 ISA 3.10: with no trap handler present no trap or exception is taken, so EXCP_EN is unobservable).
#[inline(always)]
pub const fn rsrc2_compare_mask(header: u32) -> u32 {
    if header & rdna::translate::RSRC2_TRAP_PRESENT == 0 { !RSRC2_EXCP_BITS } else { u32::MAX }
}
/// Whether a dispatch's RSRC2 is the stored program's header RSRC2 under `rsrc2_compare_mask`. Cost: one xor, one and, one compare.
#[inline(always)]
pub const fn rsrc2_matches_header(dispatch: u32, header: u32) -> bool {
    (dispatch ^ header) & rsrc2_compare_mask(header) == 0
}
pub const REG_USER_DATA: u32 = 0x240;
/// The most user-data dwords a compute program takes.
pub const MAX_USER_SGPRS: u32 = 16;
/// COMPUTE_DISPATCH_INITIATOR bits (Mesa gfx103.json, the register's field list: COMPUTE_SHADER_EN 0, PARTIAL_TG_EN 1,
/// FORCE_START_AT_000 2, ORDERED_APPEND_ENBL 3, ORDERED_APPEND_MODE 4, USE_THREAD_DIMENSIONS 5, ORDER_MODE 6, SCALAR_L1_INV_VOL 10,
/// VECTOR_L1_INV_VOL 11, TUNNEL_ENABLE 13, RESTORE 14, CS_W32_EN 15) and what a dispatch does with each:
///
/// * COMPUTE_SHADER_EN (0): clear launches no waves, set is an ordinary launch (`shader_en_clear_noop`; census `compute_shader_en_clear_noop`).
/// * PARTIAL_TG_EN (1): taken as RADV uses it (radv_cmd_buffer.c `radv_get_dispatch_params`): it is set together with the
///   COMPUTE_NUM_THREAD_PARTIAL fields (the high halves of COMPUTE_NUM_THREAD_X/Y/Z) holding the thread counts of the last group. The
///   dispatch path reads those fields (`PARTIAL_GROUP`); set with all three zero, which RADV never writes, is named `partial_tg_en_without_counts`.
/// * FORCE_START_AT_000 (2): the launch starts at group (0, 0, 0) whatever COMPUTE_START_X/Y/Z hold (`direct_launch`).
/// * USE_THREAD_DIMENSIONS (5): DIM (and START) are in threads (`direct_launch`).
/// * ORDER_MODE (6), proven from AMD's own code: bit 6 = 1 is "unordered mode", set "to allow waves launch faster", and it "only applies
///   to asynchronous compute pipe and the graphics pipe simply ignores it" (PAL, src/core/hw/gfxip/gfx9/gfx9CmdUtil.cpp, lines
///   1228-1231, commit c5e800072a32f68b6ccc4422936d96167c6e0728). The ISA promises no wave launch order at all, so a program whose result
///   depends on the order its waves run in gets a valid result in any order: it runs as an ordinary dispatch on either queue
///   (`WaveOrder::AnyValid`, census `dispatch_order_any_valid`). The ordered-count and GWS forms, whose order the ISA does define (lines
///   703 and 11369 of the RDNA2 ISA text), keep their refusal on the graphics queue (`WaveOrder::Refused`, `gfx_dispatch_order_unproven`).
/// * SCALAR_L1_INV_VOL (10), VECTOR_L1_INV_VOL (11): no effect. They invalidate the volatile lines of an L1 cache; every ordering this engine
///   needs between one dispatch and the next is a Vulkan barrier (`issue/barrier.rs`), which makes the writes visible to the later reads.
/// * CS_W32_EN (15): the wave size, in the program's id.
///
/// * ORDERED_APPEND_ENBL (3), ORDERED_APPEND_MODE (4) (owner G391): Mesa gfx103.json and Linux gc_10_3_0_sh_mask.h name them and give them no meaning. The
///   RDNA2 ISA names what they are for: the GDS block holds "domain launch ordered append/consume" (section 2.3, line 703 of the text) and
///   DS_ORDERED_COUNT queues each wave's request in the GDS "ordered append module" until it is the oldest wave, the compute wave's launch-order id
///   arriving in M0 (DS_ORDERED_COUNT, line 11369). The only way a program sees the launch order is through a DS_ORDERED_COUNT (or a GWS)
///   instruction, which is GDS only; the store makes no program of one (`SRC_GDS`). So for a program with no such instruction the two bits change
///   nothing it can read: no effect, counted (`dispatch_ordered_append_noop`). For a program that has one (`WaveOrder::Refused`) the order is the
///   ISA's own and no unordered Vulkan dispatch gives it: refused `ordered_append_with_ordered_count`, on any queue.
/// * TUNNEL_ENABLE (13) (owner G391): PAL (src/core/hw/gfxip/gfx9/gfx9CmdUtil.cpp) sets it on every dispatch of a queue created with
///   `QueueCreateInfo::dispatchTunneling` ("This queue uses compute dispatch tunneling", palQueue.h; "Mask of QueuePrioritySupport flags indicating which queue
///   priority levels support dispatch tunneling on this engine", palDevice.h): a property of how the queue is scheduled against others, which
///   moves no data. Vulkan promises no order between queues' work beyond its barriers either. No effect, counted (`dispatch_tunnel_noop`).
/// * RESERVED (12), RESTORE (14) (covcomp2, best evidence, G391): taken as no effect and counted, see `INITIATOR_RESERVED`.
/// * RESTORE (14) and every bit above 15 (and 7 to 9, 12) stay refused `initiator_bits_unknown` with the bits as detail: Mesa and Linux name RESTORE, no
///   source read defines what a dispatch with it does (its place beside the COMPUTE_WAVE_RESTORE_ADDR registers points at relaunching saved
///   waves, which no title code does: the Agc dispatch writer keeps only the bits `0xA038`, bit 14 not among them), so there is nothing to carry out.
pub const INITIATOR_USE_THREAD_DIMENSIONS: u32 = 1 << 5;
pub const INITIATOR_W32: u32 = 1 << 15;
pub const INITIATOR_COMPUTE_SHADER_EN: u32 = 1;
pub const INITIATOR_PARTIAL_TG_EN: u32 = 1 << 1;
pub const INITIATOR_FORCE_START_AT_000: u32 = 1 << 2;
pub const INITIATOR_ORDER_MODE: u32 = 1 << 6;
pub const INITIATOR_ORDERED_APPEND_ENBL: u32 = 1 << 3;
pub const INITIATOR_ORDERED_APPEND_MODE: u32 = 1 << 4;
pub const INITIATOR_ORDERED_APPEND: u32 = INITIATOR_ORDERED_APPEND_ENBL | INITIATOR_ORDERED_APPEND_MODE;
pub const INITIATOR_TUNNEL_ENABLE: u32 = 1 << 13;
/// Bit 12 (Mesa gfx103.json `RESERVED`, Linux gc_10_3_0_sh_mask.h `COMPUTE_DISPATCH_INITIATOR__RESERVED`) and bit 14 (`RESTORE`): named by both and
/// given no meaning by any source read (best evidence, owner G391, covcomp2): the game's only dispatch writer keeps the bits `0xA038` of the
/// modifier (`hle/libs/agc_cmd.rs`), so it never sets them, and nothing a program can read depends on them, so they are taken as no effect and
/// counted (`dispatch_initiator_reserved_inert`, `dispatch_initiator_restore_inert`). A source that shows a result change for either makes them refuse again.
pub const INITIATOR_RESERVED: u32 = 1 << 12;
pub const INITIATOR_RESTORE: u32 = 1 << 14;
pub const INITIATOR_SCALAR_L1_INV_VOL: u32 = 1 << 10;
pub const INITIATOR_VECTOR_L1_INV_VOL: u32 = 1 << 11;
pub const INITIATOR_KNOWN: u32 = INITIATOR_USE_THREAD_DIMENSIONS
    | INITIATOR_W32
    | INITIATOR_COMPUTE_SHADER_EN
    | INITIATOR_ORDER_MODE
    | INITIATOR_PARTIAL_TG_EN
    | INITIATOR_FORCE_START_AT_000
    | INITIATOR_ORDERED_APPEND
    | INITIATOR_TUNNEL_ENABLE
    | INITIATOR_SCALAR_L1_INV_VOL
    | INITIATOR_VECTOR_L1_INV_VOL
    | INITIATOR_RESERVED
    | INITIATOR_RESTORE;

// ---------------------------------------------------------------------------------------------
// The compute registers in force at a dispatch: what each field is allowed to hold (round R11)
// ---------------------------------------------------------------------------------------------

/// What a dispatch does with one field of the registers in force (`Regs`, the SH space). The table `FIELDS` is the one place that
/// names every field the coverage rows of the compute registers list, with the row, the source and the rule; `registers_refusal`
/// runs it at each dispatch and the test `cs_every_compute_register_field_follows_its_rule` runs every entry with each class of value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FieldRule {
    /// Read and acted on by the launch itself (the `why` names where and the test that exercises it).
    Acted,
    /// No source we hold gives the field a meaning beyond its name. 0 passes; any other value is refused `cs_reg_field_undefined`.
    /// Nothing is guessed about what a nonzero value would do. The unwritten state of a register is the console's default where the
    /// console's table names the register (`Regs::fresh`, `Regs::clear_sh`: `regvalid::console`), else 0 and unproven: a register
    /// that has a nonzero console default and is rated here would refuse every dispatch of a queue that never wrote it, so such a
    /// register must be rated by what its default means (the test `every_nonzero_console_default_meets_the_compute_rules`).
    Undefined,
    /// The RDNA2 ISA defines the field's effect on the program's results or its launch and nothing here models it: only the value
    /// every dispatch of the saved frames carries passes (the program is the one the translator was proven on); any other value is
    /// refused `cs_reg_field_unmodeled`. The value passing is not a claim that the translation reproduces the effect.
    Unmodeled(u32),
    /// A source defines the values up to this one; a larger value is refused `cs_reg_field_undefined`.
    AtMost(u32),
    /// The expected value is the bound program's own record: the same field of the COMPUTE_PGM_RSRC1 in the program's object header
    /// (`CsProgram::rsrc1`), which the translation was made from (`Spec::float_mode`). A dispatch whose field differs is refused
    /// `float_mode_differs_from_program`.
    Program,
    /// COMPUTE_PGM_RSRC1.VGPRS, the allocation in granules: the program's highest named VGPR (`CsProgram::vgprs`, `rdna::vgprs`) must fit
    /// the allocation (`rdna::vgprs::Allocation`: the encoded count rounded up to the gfx10.3 allocation granule), else `vgpr_beyond_allocation` (`vgpr_fit`).
    VgprAlloc,
    /// No value of the field can reach the result of a dispatch that runs (the `why` gives the source and the code that proves it);
    /// the field is never read.
    NoEffect,
    /// A field whose only job is to size, place, pace or trace waves (a launch limit, a priority, a trace enable, a request-control
    /// weight, a scratch-ring size that only `SCRATCH_EN` reads): RDNA2 ISA 3.12 Initial Wave State lists none of them, so no result of
    /// a dispatch that runs depends on it. Every value is taken and the field is never read (the same as `NoEffect`), and the replay
    /// census counts the dispatches that carry a nonzero value, per field (`reg_field_no_effect:<name>`, `wave_only_nonzero`): a
    /// value the game sends is named, not silently dropped. No work per dispatch: the field leaves the zero-mask of `checks`.
    WaveOnly,
    /// RSRC2 EXCP_EN and EXCP_EN_MSB: the exception enables have no effect while COMPUTE_PGM_RSRC2.TRAP_PRESENT is 0 (RDNA2 ISA 3.10:
    /// with no trap handler present no trap or exception is taken, and every trap instruction is a nop). With TRAP_PRESENT set a nonzero
    /// value is refused `cs_reg_field_undefined` as before (a taken trap has no form here). Counted like `WaveOnly` while it passes.
    NoEffectWithoutTrap,
    /// The field changes the launch state a wave starts with (PRIV, FWD_PROGRESS, SCRATCH_EN, SHARED_VGPR_CNT) and what the program's own
    /// code does with that state decides whether the change is observable (`reguse`, `program_use_refusal`): 0 always passes, a nonzero
    /// value passes for a program whose code cannot see it and is refused by a name of its own (`priv_trap_handler_mode`,
    /// `fwd_progress_memory_read_loop`, `scratch_offset_read`, `shared_vgpr_reachable`) for a program that can. Checked beside `registers_refusal`'s mask
    /// tests, once per dispatch, only when one of the four fields is nonzero.
    ProgramUse,
    /// Not closed: the value is not checked and no rule claims it (the `why` says what the rule needs).
    Open,
}

/// One field of one register: the coverage row, the register (SH dword index, byte address `0xB000 + 4 * index`; `Space::Uc` for the
/// GDS registers), the bits, the rule and its source.
#[derive(Clone, Copy, Debug)]
pub struct Field {
    pub row: &'static str,
    pub name: &'static str,
    pub space: Space,
    pub index: u32,
    pub lo: u32,
    pub bits: u32,
    pub rule: FieldRule,
    pub why: &'static str,
}

impl Field {
    /// The field's bits in place.
    pub const fn mask(&self) -> u32 {
        (if self.bits >= 32 { u32::MAX } else { (1u32 << self.bits) - 1 }) << self.lo
    }
    /// The register's byte address.
    pub const fn address(&self) -> u32 {
        (match self.space {
            Space::Sh => 0xB000,
            Space::Uc => 0x30000,
            Space::Ctx => 0x28000,
        }) + 4 * self.index
    }
}

const SRC_NAME: &str = "Mesa src/amd/registers/gfx103.json and Linux gc_10_3_0_sh_mask.h name the field and give it no meaning; the RDNA2 ISA and the PAL PM4 headers do not mention it";
const SRC_WAVES: &str = "RDNA2 ISA 3.12 Initial Wave State (3.12.1 Table 6, 3.12.2 Compute Shader SGPR order, the three VGPRs) lists the complete state a launched compute wave starts with and none of this field is in it; the field only sizes, places, paces or traces waves (a launch limit, a priority, a request-control weight, a trace enable), so no result of a dispatch that runs reads it; Mesa src/amd/registers/gfx103.json and Linux gc_10_3_0_sh_mask.h name the field and give it no other meaning; the same fields of the pixel and NGG stages are already `Rule::Any` (stagedecode.rs src::SIZING)";
const SRC_SCRATCH_SIZE: &str = "RDNA2 ISA 3.12.2 Compute Shader: the scratch offset SGPR is built only with COMPUTE_PGM_RSRC2.scratch_en, and sh-0234 passes SCRATCH_EN 1 only for a program that names no scratch offset or private segment (`FieldRule::ProgramUse`), so the scratch ring's size and base (TMPRING_SIZE, DISPATCH_SCRATCH_BASE_HI) are read by no wave of a dispatch that runs; ISA 3.12 lists no other use";
const SRC_EXCP: &str = "RDNA2 ISA 3.12.1 Table 6 (EXCP_EN initialised from the stage's RSRC2 excp_en) and 3.5 Table 4 (EXCP_EN: 'Enabled means if the exception occurs and TRAP_EN==1, a trap is taken'), 3.10 (STATUS.TRAP_EN: 'When one [a trap handler] is not present, traps are not taken ... If trap_en == 0, all traps and exceptions are ignored, and s_trap is converted by hardware to NOP'); COMPUTE_PGM_RSRC2.TRAP_PRESENT (bit 6, rdna translate RSRC2_TRAP_PRESENT; Mesa radv_postprocess_config sets it when a trap handler shader exists) is the trap handler's presence, so with it clear no value of EXCP_EN is observable; with it set a nonzero EXCP_EN can take a trap, which nothing here models, and stays refused";
const SRC_MODE: &str = "RDNA2 ISA 3.5 Table 4 (MODE register: FP_ROUND, FP_DENORM, DX10_CLAMP, IEEE, FP16_OVFL) and 3.12.1 Table 6 (round and denorm modes, dx10_clamp initialised from the stage RSRC1); Mesa gfx103.json for the fields' bits; the translation is made from the program's own header RSRC1 (translate/floatmode.rs, Spec::float_mode), so the dispatch's fields must equal the program's (Program rule)";
const SRC_TUNNEL: &str = "COMPUTE_DISPATCH_TUNNEL (SH 0x27D, byte 0xB9F4: OFF_DELAY bits 9:0, IMMEDIATE bit 10; Mesa gfx103.json and Linux gc_10_3_0_sh_mask.h give the bits) is command state (Mesa ac_shadowed_regs.c Gfx10CsShShadowRange holds 0xB9F4) that tunnels a queue's dispatch waves ahead of the other queues, a scheduling control for the order the card runs waves of different queues in. The engine orders work across queues only by the game's own sync packets (a release, a wait, an event), and Vulkan gives no other cross-queue order; the PC way to say how urgent a queue is is the queue priority given at queue creation (VkDeviceQueueCreateInfo.pQueuePriorities), never a value per dispatch. So no value of either field reaches what a dispatch computes or writes, and the console's own default (0x4FF: OFF_DELAY 0xFF, IMMEDIATE 1, hle/libs/agc_defaults.rs, register type 0xBE7DCD73) is in force on every queue the game never wrote it on";
const SRC_PRIORITY: &str = "LLVM AMDGPUUsage compute_pgm_rsrc1 PRIORITY: 'Start executing wavefront at the specified priority. CP is responsible for filling in COMPUTE_PGM_RSRC1.PRIORITY'; RDNA2 ISA 4.1 S_SETPRIO and Table 3 (STATUS.SPI_PRIO bits 2:1, 'Wavefront priority set by the shader processor interpolator (SPI) when the wavefront is created'): a scheduling priority between waves (the translation takes s_setprio as a nop, rdna translate/alu.rs), so no value a dispatch computes depends on it; SRC_WAVES";
const SRC_BULKY: &str = "LLVM AMDGPUUsage compute_pgm_rsrc1 BULKY: 'Only one work-group allowed to execute on a compute unit. CP is responsible for filling in COMPUTE_PGM_RSRC1.BULKY': a limit on how many work-groups share a compute unit (placement, no value a wave reads); SRC_WAVES";
const SRC_PRIV: &str = "LLVM AMDGPUUsage compute_pgm_rsrc1 PRIV: 'Start executing wavefront in privilege trap handler mode.'; RDNA2 ISA 3.10: 'All Trap temporary SGPRs (TTMP*) are privileged for writes - they can be written only when in the trap handler (status.priv = 1). When not privileged, writes to these are ignored', Table 3 (STATUS.PRIV: 'Gives write access to the TTMP, TMA, and TBA registers'), 4.1 S_SETHALT ('The halt flag is ignored while PRIV == 1'), S_TRAP and S_RFE_B64 (they set and clear PRIV). So PRIV changes only what a program sees of TTMP, TMA, TBA, the halt flag and STATUS: a program whose code names none of them (`reguse::Uses`: no TTMP operand, no s_sethalt, s_rfe_b64 or s_getreg/s_setreg of a register other than MODE; s_trap is a nop without a trap handler, ISA 3.10) cannot see the field, and 0 and 1 give it the same result; a program that names one is refused `priv_trap_handler_mode` (the console's privileged trap state has no Vulkan form)";
const SRC_FWD: &str = "LLVM AMDGPUUsage compute_pgm_rsrc1 FWD_PROGRESS: 'If 0 execute SIMD wavefronts using oldest first policy. If 1 execute SIMD wavefronts to ensure wavefronts will make some forward progress.' It is the scheduler's choice between waves of one SIMD; the values a program computes do not depend on it unless a wave loops on memory another wave writes (a cross-wave wait), which Vulkan promises nothing for either (SPIR-V/Vulkan: invocations of different workgroups are unordered, and no forward progress between them is guaranteed). A program with no backward branch over a memory read (`reguse::Uses::memory_read_loop`) cannot wait on another wave, so 0 and 1 pass for it; a program with one is refused `fwd_progress_memory_read_loop` (the scan does not tell a wait from an ordinary loop over loads, so it keeps the refusal for both)";
const SRC_SCRATCH: &str = "RDNA2 ISA 3.12.2 (Compute Shader SGPR order: the user data, the enabled threadgroup ids, the thread group size word, then 'Scratch offset (in bytes)' enabled by COMPUTE_PGM_RSRC2.scratch_en: one more SGPR after all the others, so no other SGPR moves) and 9.8 (scratch space): the offset is a console scratch-ring byte offset that only a program that names that SGPR, or addresses a private segment (the SCRATCH and FLAT encodings), can read (`reguse::Uses::scratch_touched`); for any other program 0 and 1 give the same result, and the scratch ring's size and base (TMPRING_SIZE, DISPATCH_SCRATCH_BASE_HI) are read by no wave of such a dispatch; a program that reads it is refused `scratch_offset_read` (its value names console memory, and the private-segment form belongs to the shader translation, which refuses scratch instructions)";
const SRC_SHARED: &str = "RDNA2 ISA 3.6.5 (Wave Shared VGPRs): 'Shared VGPRs logically occupy the VGPR addresses immediately following the private VGPRs', and 3.6.1 (an out-of-range VGPR reads VGPR0, a destination write is dropped): a program whose named VGPRs all lie inside the private allocation (`CsProgram::vgprs` Ok, with no M0-relative access) cannot reach a shared VGPR, so any SHARED_VGPR_CNT gives it the same result; a program with an M0-relative VGPR access can index into the shared range and is refused `shared_vgpr_reachable` (the translation range checks that index against the private allocation, ISA 3.6.1, and has no shared file)";
const SRC_GDS: &str = "RDNA2 ISA: GDS is reached only by DS instructions with the GDS bit, DS_GWS_* and DS_ORDERED_COUNT; the store refuses every program that has one (direct/store/compute.rs binding_refusal: BindingKind::Gds is `compute_binding_unsupported:gds`, translate/mod.rs layout_fixed_unsupported:gds), so no dispatch that runs reads a GDS register";

macro_rules! fld {
    ($row:expr, $name:expr, $sp:ident, $idx:expr, $lo:expr, $bits:expr, $rule:expr, $why:expr) => {
        Field { row: $row, name: $name, space: Space::$sp, index: $idx, lo: $lo, bits: $bits, rule: $rule, why: $why }
    };
}

/// Every field of the compute registers the R11 rows list (COMPUTE_* at 0xB828..0xB9F4 and COMPUTE_PGM_RSRC1/2/3), and the GDS
/// registers (0x31028..0x31080). The fields of the same registers other rounds close (RSRC2 LDS_SIZE, TGID_*_EN, TG_SIZE_EN,
/// TRAP_PRESENT, the program address) are not here.
pub const FIELDS: &[Field] = &[
    fld!("sh-0211", "COMPUTE_PIPELINESTAT_ENABLE.PIPELINESTAT_ENABLE", Sh, 0x20A, 0, 1, FieldRule::WaveOnly, SRC_WAVES),
    fld!("sh-0212", "COMPUTE_PERFCOUNT_ENABLE.PERFCOUNT_ENABLE", Sh, 0x20B, 0, 1, FieldRule::WaveOnly, SRC_WAVES),
    fld!("sh-0216", "COMPUTE_DISPATCH_PKT_ADDR_HI.DATA", Sh, 0x20F, 0, 8, FieldRule::WaveOnly, SRC_WAVES),
    fld!("sh-0218", "COMPUTE_DISPATCH_SCRATCH_BASE_HI.DATA", Sh, 0x211, 0, 8, FieldRule::WaveOnly, SRC_SCRATCH_SIZE),
    fld!("sh-0229", "COMPUTE_PGM_RSRC1.VGPRS", Sh, 0x212, 0, 6, FieldRule::VgprAlloc, "LLVM AMDGPUUsage compute_pgm_rsrc1 GRANULATED_WORKITEM_VGPR_COUNT (GFX10-GFX12: max(0, ceil(vgprs_used / 4) - 1) wave64, / 8 wave32, vgprs_used the highest VGPR named plus one) and RDNA2 ISA 3.6.1 (a source VGPR out of the allocation reads VGPR0, a destination is dropped: the translation of an M0-relative access checks the index against the program's own allocation, Spec::vgprs), LLVM AMDGPUBaseInfo.cpp getVGPREncodingGranule (4 wave64, 8 wave32) and getVGPRAllocGranule with hasGFX10_3Insts (8 wave64, 16 wave32; RDNA2 ISA 3.6.4): the allocation is (VGPRS + 1) encoding granules rounded up to the allocation granule (rdna::vgprs::Allocation::of_field), and the program fits when its highest VGPR is inside it"),
    fld!("sh-0228", "COMPUTE_PGM_RSRC1.SGPRS", Sh, 0x212, 6, 4, FieldRule::NoEffect, "RDNA2 ISA 3.6.2: every wavefront is allocated a fixed number of SGPRs (106 + VCC + 16 trap temporaries) and SGPRs cannot be out of range (3.6.1), so the field sizes nothing a program can observe; LLVM AMDGPUUsage compute_pgm_rsrc1 GRANULATED_WAVEFRONT_SGPR_COUNT: 'GFX10-GFX12 Reserved, must be 0. (128 SGPRs always allocated.)'"),
    fld!("sh-0226", "COMPUTE_PGM_RSRC1.PRIORITY", Sh, 0x212, 10, 2, FieldRule::WaveOnly, SRC_PRIORITY),
    fld!("sh-0221", "COMPUTE_PGM_RSRC1.FLOAT_MODE", Sh, 0x212, 12, 8, FieldRule::Program, SRC_MODE),
    fld!("sh-0227", "COMPUTE_PGM_RSRC1.PRIV", Sh, 0x212, 20, 1, FieldRule::ProgramUse, SRC_PRIV),
    fld!("sh-0220", "COMPUTE_PGM_RSRC1.DX10_CLAMP", Sh, 0x212, 21, 1, FieldRule::Program, SRC_MODE),
    fld!("sh-0224", "COMPUTE_PGM_RSRC1.IEEE_MODE", Sh, 0x212, 23, 1, FieldRule::Program, SRC_MODE),
    fld!("sh-0219", "COMPUTE_PGM_RSRC1.BULKY", Sh, 0x212, 24, 1, FieldRule::WaveOnly, SRC_BULKY),
    fld!("sh-0222", "COMPUTE_PGM_RSRC1.FP16_OVFL", Sh, 0x212, 26, 1, FieldRule::Program, SRC_MODE),
    fld!("sh-0230", "COMPUTE_PGM_RSRC1.WGP_MODE", Sh, 0x212, 29, 1, FieldRule::WaveOnly, "LLVM AMDGPUUsage compute_pgm_rsrc1 WGP_MODE (GFX10-GFX12): 'If 0 execute work-groups in CU wavefront execution mode. If 1 execute work-groups on in WGP wavefront execution mode'; RDNA2 ISA 10.3 (the mode places a work-group's waves on one CU or across the two CUs of a WGP and chooses where its LDS is allocated) and 2.3.1 (a work-group's LDS is one array of up to 64 kB in either mode): where a work-group runs is placement and the translation's workgroup memory and barriers are Vulkan's, so no value a dispatch computes depends on the mode; both values are taken and counted when nonzero (`reg_field_no_effect`)"),
    fld!("sh-0225", "COMPUTE_PGM_RSRC1.MEM_ORDERED", Sh, 0x212, 30, 1, FieldRule::NoEffect, "LLVM AMDGPUUsage compute_pgm_rsrc1 MEM_ORDERED (GFX10-GFX12): 'Controls the behavior of the s_waitcnt's vmcnt and vscnt counters. If 0 vmcnt reports completion of load and atomic with return out of order with sample instructions ... If 1 vmcnt reports completion of load, atomic with return and sample instructions in order'; it changes only the order the wait counters report completions, and the translation runs every access in program order and takes s_waitcnt as no instruction (rdna translate/alu.rs; test `mem_ordered_changes_no_module`), so a result is used only after its access completed whichever order the counter reports: 0 and 1 give the same dispatch"),
    fld!("sh-0223", "COMPUTE_PGM_RSRC1.FWD_PROGRESS", Sh, 0x212, 31, 1, FieldRule::ProgramUse, SRC_FWD),
    fld!("sh-0234", "COMPUTE_PGM_RSRC2.SCRATCH_EN", Sh, 0x213, 0, 1, FieldRule::ProgramUse, SRC_SCRATCH),
    fld!("sh-0241", "COMPUTE_PGM_RSRC2.USER_SGPR", Sh, 0x213, 1, 5, FieldRule::Acted, "read at compute.rs `ComputeConsumer::run` and `SeamCompute::run` (the user-data count, over 16 refused user_sgpr_over_16); the word must equal the program object's RSRC2"),
    fld!("sh-0239", "COMPUTE_PGM_RSRC2.TIDIG_COMP_CNT", Sh, 0x213, 11, 2, FieldRule::AtMost(2), "RDNA2 ISA 3.12.2: compute shaders have up to 3 VGPRs initialised, and the LLVM AMDGPUUsage table of `ENABLE_VGPR_WORKITEM_ID` defines 0 (X), 1 (X, Y), 2 (X, Y, Z) (rdna/src/lanes.rs:44); 3 names no axes and is refused"),
    fld!("sh-0232", "COMPUTE_PGM_RSRC2.EXCP_EN_MSB", Sh, 0x213, 13, 2, FieldRule::NoEffectWithoutTrap, SRC_EXCP),
    fld!("sh-0231", "COMPUTE_PGM_RSRC2.EXCP_EN", Sh, 0x213, 24, 7, FieldRule::NoEffectWithoutTrap, SRC_EXCP),
    fld!("sh-0242", "COMPUTE_VMID.DATA", Sh, 0x214, 0, 4, FieldRule::WaveOnly, SRC_WAVES),
    fld!("sh-0248", "COMPUTE_RESOURCE_LIMITS.WAVES_PER_SH", Sh, 0x215, 0, 10, FieldRule::WaveOnly, SRC_WAVES),
    fld!("sh-0247", "COMPUTE_RESOURCE_LIMITS.TG_PER_CU", Sh, 0x215, 12, 4, FieldRule::WaveOnly, SRC_WAVES),
    fld!("sh-0245", "COMPUTE_RESOURCE_LIMITS.LOCK_THRESHOLD", Sh, 0x215, 16, 6, FieldRule::WaveOnly, SRC_WAVES),
    fld!("sh-0246", "COMPUTE_RESOURCE_LIMITS.SIMD_DEST_CNTL", Sh, 0x215, 22, 1, FieldRule::WaveOnly, SRC_WAVES),
    fld!("sh-0244", "COMPUTE_RESOURCE_LIMITS.FORCE_SIMD_DIST", Sh, 0x215, 23, 1, FieldRule::WaveOnly, SRC_WAVES),
    fld!("sh-0243", "COMPUTE_RESOURCE_LIMITS.CU_GROUP_COUNT", Sh, 0x215, 24, 3, FieldRule::WaveOnly, SRC_WAVES),
    fld!("sh-0251", "COMPUTE_TMPRING_SIZE.WAVES", Sh, 0x218, 0, 12, FieldRule::WaveOnly, SRC_SCRATCH_SIZE),
    fld!("sh-0252", "COMPUTE_TMPRING_SIZE.WAVESIZE", Sh, 0x218, 12, 13, FieldRule::WaveOnly, SRC_SCRATCH_SIZE),
    fld!("sh-0258", "COMPUTE_THREAD_TRACE_ENABLE.THREAD_TRACE_ENABLE", Sh, 0x21E, 0, 1, FieldRule::WaveOnly, SRC_WAVES),
    fld!("sh-0262", "COMPUTE_MISC_RESERVED.SEND_SEID", Sh, 0x21F, 0, 2, FieldRule::WaveOnly, SRC_WAVES),
    fld!("sh-0259", "COMPUTE_MISC_RESERVED.RESERVED2", Sh, 0x21F, 2, 1, FieldRule::WaveOnly, SRC_WAVES),
    fld!("sh-0260", "COMPUTE_MISC_RESERVED.RESERVED3", Sh, 0x21F, 3, 1, FieldRule::WaveOnly, SRC_WAVES),
    fld!("sh-0261", "COMPUTE_MISC_RESERVED.RESERVED4", Sh, 0x21F, 4, 1, FieldRule::WaveOnly, SRC_WAVES),
    fld!("sh-0263", "COMPUTE_MISC_RESERVED.WAVE_ID_BASE", Sh, 0x21F, 5, 12, FieldRule::WaveOnly, SRC_WAVES),
    fld!("sh-0274", "COMPUTE_REQ_CTRL.SOFT_GROUPING_EN", Sh, 0x222, 0, 1, FieldRule::WaveOnly, SRC_WAVES),
    fld!("sh-0271", "COMPUTE_REQ_CTRL.NUMBER_OF_REQUESTS_PER_CU", Sh, 0x222, 1, 4, FieldRule::WaveOnly, SRC_WAVES),
    fld!("sh-0273", "COMPUTE_REQ_CTRL.SOFT_GROUPING_ALLOCATION_TIMEOUT", Sh, 0x222, 5, 4, FieldRule::WaveOnly, SRC_WAVES),
    fld!("sh-0269", "COMPUTE_REQ_CTRL.HARD_LOCK_HYSTERESIS", Sh, 0x222, 9, 1, FieldRule::WaveOnly, SRC_WAVES),
    fld!("sh-0270", "COMPUTE_REQ_CTRL.HARD_LOCK_LOW_THRESHOLD", Sh, 0x222, 10, 5, FieldRule::WaveOnly, SRC_WAVES),
    fld!("sh-0272", "COMPUTE_REQ_CTRL.PRODUCER_REQUEST_LOCKOUT", Sh, 0x222, 15, 1, FieldRule::WaveOnly, SRC_WAVES),
    fld!("sh-0268", "COMPUTE_REQ_CTRL.GLOBAL_SCANNING_EN", Sh, 0x222, 16, 1, FieldRule::WaveOnly, SRC_WAVES),
    fld!("sh-0266", "COMPUTE_REQ_CTRL.ALLOCATION_RATE_THROTTLING_THRESHOLD", Sh, 0x222, 17, 3, FieldRule::WaveOnly, SRC_WAVES),
    fld!("sh-0267", "COMPUTE_REQ_CTRL.DEDICATED_PREALLOCATION_BUFFER_LIMIT", Sh, 0x222, 20, 7, FieldRule::WaveOnly, SRC_WAVES),
    fld!("sh-0275", "COMPUTE_USER_ACCUM_0.CONTRIBUTION", Sh, 0x224, 0, 7, FieldRule::WaveOnly, SRC_WAVES),
    fld!("sh-0275", "COMPUTE_USER_ACCUM_1.CONTRIBUTION", Sh, 0x225, 0, 7, FieldRule::WaveOnly, SRC_WAVES),
    fld!("sh-0275", "COMPUTE_USER_ACCUM_2.CONTRIBUTION", Sh, 0x226, 0, 7, FieldRule::WaveOnly, SRC_WAVES),
    fld!("sh-0275", "COMPUTE_USER_ACCUM_3.CONTRIBUTION", Sh, 0x227, 0, 7, FieldRule::WaveOnly, SRC_WAVES),
    fld!("sh-0276", "COMPUTE_PGM_RSRC3.SHARED_VGPR_CNT", Sh, 0x228, 0, 4, FieldRule::ProgramUse, SRC_SHARED),
    fld!("sh-0277", "COMPUTE_DDID_INDEX.INDEX", Sh, 0x229, 0, 11, FieldRule::WaveOnly, SRC_WAVES),
    fld!("sh-0281", "COMPUTE_RELAUNCH.PAYLOAD", Sh, 0x22B, 0, 30, FieldRule::WaveOnly, SRC_WAVES),
    fld!("sh-0279", "COMPUTE_RELAUNCH.IS_EVENT", Sh, 0x22B, 30, 1, FieldRule::WaveOnly, SRC_WAVES),
    fld!("sh-0280", "COMPUTE_RELAUNCH.IS_STATE", Sh, 0x22B, 31, 1, FieldRule::WaveOnly, SRC_WAVES),
    fld!("sh-0283", "COMPUTE_WAVE_RESTORE_ADDR_HI.ADDR", Sh, 0x22D, 0, 16, FieldRule::WaveOnly, SRC_WAVES),
    fld!("sh-0286", "COMPUTE_RELAUNCH2.PAYLOAD", Sh, 0x22E, 0, 30, FieldRule::WaveOnly, SRC_WAVES),
    fld!("sh-0284", "COMPUTE_RELAUNCH2.IS_EVENT", Sh, 0x22E, 30, 1, FieldRule::WaveOnly, SRC_WAVES),
    fld!("sh-0285", "COMPUTE_RELAUNCH2.IS_STATE", Sh, 0x22E, 31, 1, FieldRule::WaveOnly, SRC_WAVES),
    fld!("sh-0289", "COMPUTE_DISPATCH_TUNNEL.OFF_DELAY", Sh, 0x27D, 0, 10, FieldRule::WaveOnly, SRC_TUNNEL),
    fld!("sh-0288", "COMPUTE_DISPATCH_TUNNEL.IMMEDIATE", Sh, 0x27D, 10, 1, FieldRule::WaveOnly, SRC_TUNNEL),
    // The GDS registers (UCONFIG space, byte addresses 0x31028..0x31080): never read by a dispatch that runs.
    fld!("sh-0718", "GDS_ATOM_CNTL.AINC", Uc, 0x40A, 0, 6, FieldRule::NoEffect, SRC_GDS),
    fld!("sh-0720", "GDS_ATOM_CNTL.UNUSED1", Uc, 0x40A, 6, 2, FieldRule::NoEffect, SRC_GDS),
    fld!("sh-0719", "GDS_ATOM_CNTL.DMODE", Uc, 0x40A, 8, 2, FieldRule::NoEffect, SRC_GDS),
    fld!("sh-0721", "GDS_ATOM_CNTL.UNUSED2", Uc, 0x40A, 10, 22, FieldRule::NoEffect, SRC_GDS),
    fld!("sh-0722", "GDS_ATOM_COMPLETE.COMPLETE", Uc, 0x40B, 0, 1, FieldRule::NoEffect, SRC_GDS),
    fld!("sh-0723", "GDS_ATOM_COMPLETE.UNUSED", Uc, 0x40B, 1, 31, FieldRule::NoEffect, SRC_GDS),
    fld!("sh-0724", "GDS_ATOM_BASE.BASE", Uc, 0x40C, 0, 16, FieldRule::NoEffect, SRC_GDS),
    fld!("sh-0725", "GDS_ATOM_BASE.UNUSED", Uc, 0x40C, 16, 16, FieldRule::NoEffect, SRC_GDS),
    fld!("sh-0726", "GDS_ATOM_SIZE.SIZE", Uc, 0x40D, 0, 16, FieldRule::NoEffect, SRC_GDS),
    fld!("sh-0727", "GDS_ATOM_SIZE.UNUSED", Uc, 0x40D, 16, 16, FieldRule::NoEffect, SRC_GDS),
    fld!("sh-0728", "GDS_ATOM_OFFSET0.OFFSET0", Uc, 0x40E, 0, 8, FieldRule::NoEffect, SRC_GDS),
    fld!("sh-0729", "GDS_ATOM_OFFSET0.UNUSED", Uc, 0x40E, 8, 24, FieldRule::NoEffect, SRC_GDS),
    fld!("sh-0730", "GDS_ATOM_OFFSET1.OFFSET1", Uc, 0x40F, 0, 8, FieldRule::NoEffect, SRC_GDS),
    fld!("sh-0731", "GDS_ATOM_OFFSET1.UNUSED", Uc, 0x40F, 8, 24, FieldRule::NoEffect, SRC_GDS),
    fld!("sh-0733", "GDS_ATOM_OP.OP", Uc, 0x411, 0, 8, FieldRule::NoEffect, SRC_GDS),
    fld!("sh-0734", "GDS_ATOM_OP.UNUSED", Uc, 0x411, 8, 24, FieldRule::NoEffect, SRC_GDS),
    fld!("sh-0743", "GDS_GWS_RESOURCE_CNTL.INDEX", Uc, 0x41A, 0, 6, FieldRule::NoEffect, SRC_GDS),
    fld!("sh-0744", "GDS_GWS_RESOURCE_CNTL.UNUSED", Uc, 0x41A, 6, 26, FieldRule::NoEffect, SRC_GDS),
    fld!("sh-0747", "GDS_GWS_RESOURCE.FLAG", Uc, 0x41B, 0, 1, FieldRule::NoEffect, SRC_GDS),
    fld!("sh-0745", "GDS_GWS_RESOURCE.COUNTER", Uc, 0x41B, 1, 12, FieldRule::NoEffect, SRC_GDS),
    fld!("sh-0754", "GDS_GWS_RESOURCE.TYPE", Uc, 0x41B, 13, 1, FieldRule::NoEffect, SRC_GDS),
    fld!("sh-0746", "GDS_GWS_RESOURCE.DED", Uc, 0x41B, 14, 1, FieldRule::NoEffect, SRC_GDS),
    fld!("sh-0753", "GDS_GWS_RESOURCE.RELEASE_ALL", Uc, 0x41B, 15, 1, FieldRule::NoEffect, SRC_GDS),
    fld!("sh-0750", "GDS_GWS_RESOURCE.HEAD_QUEUE", Uc, 0x41B, 16, 11, FieldRule::NoEffect, SRC_GDS),
    fld!("sh-0752", "GDS_GWS_RESOURCE.HEAD_VALID", Uc, 0x41B, 27, 1, FieldRule::NoEffect, SRC_GDS),
    fld!("sh-0749", "GDS_GWS_RESOURCE.HEAD_FLAG", Uc, 0x41B, 28, 1, FieldRule::NoEffect, SRC_GDS),
    fld!("sh-0748", "GDS_GWS_RESOURCE.HALTED", Uc, 0x41B, 29, 1, FieldRule::NoEffect, SRC_GDS),
    fld!("sh-0751", "GDS_GWS_RESOURCE.HEAD_QUEUE1", Uc, 0x41B, 30, 1, FieldRule::NoEffect, SRC_GDS),
    fld!("sh-0755", "GDS_GWS_RESOURCE.UNUSED1", Uc, 0x41B, 31, 1, FieldRule::NoEffect, SRC_GDS),
    fld!("sh-0756", "GDS_GWS_RESOURCE_CNT.RESOURCE_CNT", Uc, 0x41C, 0, 16, FieldRule::NoEffect, SRC_GDS),
    fld!("sh-0757", "GDS_GWS_RESOURCE_CNT.UNUSED", Uc, 0x41C, 16, 16, FieldRule::NoEffect, SRC_GDS),
    fld!("sh-0758", "GDS_OA_CNTL.INDEX", Uc, 0x41D, 0, 4, FieldRule::NoEffect, SRC_GDS),
    fld!("sh-0759", "GDS_OA_CNTL.UNUSED", Uc, 0x41D, 4, 28, FieldRule::NoEffect, SRC_GDS),
    fld!("sh-0763", "GDS_OA_ADDRESS.DS_ADDRESS", Uc, 0x41F, 0, 16, FieldRule::NoEffect, SRC_GDS),
    fld!("sh-0762", "GDS_OA_ADDRESS.CRAWLER_TYPE", Uc, 0x41F, 16, 4, FieldRule::NoEffect, SRC_GDS),
    fld!("sh-0761", "GDS_OA_ADDRESS.CRAWLER", Uc, 0x41F, 20, 4, FieldRule::NoEffect, SRC_GDS),
    fld!("sh-0766", "GDS_OA_ADDRESS.UNUSED", Uc, 0x41F, 24, 6, FieldRule::NoEffect, SRC_GDS),
    fld!("sh-0765", "GDS_OA_ADDRESS.NO_ALLOC", Uc, 0x41F, 30, 1, FieldRule::NoEffect, SRC_GDS),
    fld!("sh-0764", "GDS_OA_ADDRESS.ENABLE", Uc, 0x41F, 31, 1, FieldRule::NoEffect, SRC_GDS),
    fld!("sh-0768", "GDS_OA_INCDEC.VALUE", Uc, 0x420, 0, 31, FieldRule::NoEffect, SRC_GDS),
    fld!("sh-0767", "GDS_OA_INCDEC.INCDEC", Uc, 0x420, 31, 1, FieldRule::NoEffect, SRC_GDS),
];

/// The per-dispatch form of `FIELDS`: the registers to read, grouped so one dispatch costs one read and one compare per register.
struct Checks {
    /// (SH index, mask of the fields that must be zero).
    zero: Vec<(u32, u32)>,
    /// (SH index, mask, the value the masked bits must equal).
    exact: Vec<(u32, u32, u32)>,
    /// (SH index, shift, mask, largest value).
    at_most: Vec<(u32, u32, u32, u32)>,
    /// The bits of COMPUTE_PGM_RSRC1 that must equal the bound program's own (`FieldRule::Program`).
    program_mask: u32,
    /// COMPUTE_PGM_RSRC1.VGPRS: the field's mask (`FieldRule::VgprAlloc`).
    vgpr_mask: u32,
    /// The bits of COMPUTE_PGM_RSRC2 that must be zero while TRAP_PRESENT is set (`FieldRule::NoEffectWithoutTrap`).
    trap_mask: u32,
    /// The bits of RSRC1, RSRC2 and RSRC3 whose meaning depends on the program's code (`FieldRule::ProgramUse`).
    use_rsrc1: u32,
    use_rsrc2: u32,
    use_rsrc3: u32,
}

fn checks() -> &'static Checks {
    static CHECKS: std::sync::OnceLock<Checks> = std::sync::OnceLock::new();
    CHECKS.get_or_init(|| {
        let mut zero: BTreeMap<u32, u32> = BTreeMap::new();
        let mut c = Checks { zero: Vec::new(), exact: Vec::new(), at_most: Vec::new(), program_mask: 0, vgpr_mask: 0, trap_mask: 0, use_rsrc1: 0, use_rsrc2: 0, use_rsrc3: 0 };
        for f in FIELDS.iter().filter(|f| f.space == Space::Sh) {
            match f.rule {
                FieldRule::Undefined => *zero.entry(f.index).or_insert(0) |= f.mask(),
                FieldRule::Unmodeled(v) => c.exact.push((f.index, f.mask(), v << f.lo)),
                FieldRule::AtMost(m) => c.at_most.push((f.index, f.lo, f.mask() >> f.lo, m)),
                FieldRule::Program => {
                    assert_eq!(f.index, REG_RSRC1, "the program record holds RSRC1 only");
                    c.program_mask |= f.mask();
                }
                FieldRule::VgprAlloc => {
                    assert_eq!((f.index, f.lo), (REG_RSRC1, 0), "the allocation is RSRC1[5:0]");
                    c.vgpr_mask |= f.mask();
                }
                FieldRule::NoEffectWithoutTrap => {
                    assert_eq!(f.index, REG_RSRC2, "the exception enables are COMPUTE_PGM_RSRC2 fields");
                    c.trap_mask |= f.mask();
                }
                FieldRule::ProgramUse => match f.index {
                    REG_RSRC1 => c.use_rsrc1 |= f.mask(),
                    REG_RSRC2 => c.use_rsrc2 |= f.mask(),
                    REG_RSRC3 => c.use_rsrc3 |= f.mask(),
                    _ => unreachable!("the program-use fields are RSRC1, RSRC2 and RSRC3 fields"),
                },
                FieldRule::Acted | FieldRule::NoEffect | FieldRule::WaveOnly | FieldRule::Open => {}
            }
        }
        c.zero = zero.into_iter().collect();
        c
    })
}

/// The first field of the compute registers in force that holds a value its rule refuses: the refusal name and the register's byte
/// address (the detail). `prog` is the bound program's record (its header's RSRC1 and its VGPR extent), `wave64` the dispatch's wave
/// size. Cost per dispatch: one read, one mask and one or per register of the rules (about 25 registers, no allocation, no branch until
/// the end; the wave-sizing fields left the zero-mask, so the registers only they used are no longer read: fewer loads than before), plus
/// one and, one shift and one subtract for the exception enables, plus for RSRC1 one xor against the program's own value and one multiply-compare for the VGPR allocation; the field lookup
/// that names the offender runs only for a refused dispatch.
pub fn registers_refusal(regs: &Regs, prog: &CsProgram, wave64: bool) -> Option<(&'static str, u32)> {
    registers_refusal_with(regs, prog, wave64, vgpr_refusal)
}

#[inline(always)]
fn registers_refusal_with(
    regs: &Regs, prog: &CsProgram, wave64: bool,
    vgpr: impl FnOnce(u32, &CsProgram, bool) -> Option<(&'static str, u32)>,
) -> Option<(&'static str, u32)> {
    let c = checks();
    let rsrc1 = regs.get(Space::Sh, REG_RSRC1);
    let mut bad = 0u32;
    for &(i, mask) in &c.zero {
        bad |= regs.get(Space::Sh, i) & mask;
    }
    for &(i, mask, want) in &c.exact {
        bad |= (regs.get(Space::Sh, i) & mask) ^ want;
    }
    for &(i, lo, mask, max) in &c.at_most {
        bad |= u32::from(((regs.get(Space::Sh, i) >> lo) & mask) > max);
    }
    bad |= (rsrc1 ^ prog.rsrc1) & c.program_mask;
    // EXCP_EN counts only with a trap handler present (RSRC2 TRAP_PRESENT set): the all-ones mask of the bit, no branch.
    let rsrc2 = regs.get(Space::Sh, REG_RSRC2);
    bad |= rsrc2 & c.trap_mask & 0u32.wrapping_sub(u32::from(rsrc2 & rdna::translate::RSRC2_TRAP_PRESENT != 0));
    if bad == 0 {
        if let Some(refused) = program_use_refusal(regs, prog) {
            return Some(refused);
        }
        if let Some(refused) = dispatch_seal::partial_tail_program(&mut Evaluation::off(), &regs.tail, prog) {
            return Some(refused);
        }
        return vgpr(rsrc1 & c.vgpr_mask, prog, wave64);
    }
    FIELDS.iter().filter(|f| f.space == Space::Sh).find_map(|f| field_refusal(regs, f, Some(prog)))
}

/// The `FieldRule::ProgramUse` fields (PRIV, FWD_PROGRESS, SCRATCH_EN, SHARED_VGPR_CNT): each nonzero value passes for a program whose
/// code cannot see it (`reguse`, the record's `uses`) and is refused by its own name for a program that can. Cost per dispatch: three
/// register reads, three ands and one compare while all four fields are zero (every dispatch of the saved frames); a nonzero field adds
/// one field test and one test of the program record's flags (no code is read at a dispatch).
pub fn program_use_refusal(regs: &Regs, prog: &CsProgram) -> Option<(&'static str, u32)> {
    dispatch_seal::program_use(&mut Evaluation::off(), regs, prog)
}

fn field_refusal(regs: &Regs, f: &Field, prog: Option<&CsProgram>) -> Option<(&'static str, u32)> {
    dispatch_seal::check_compute_field(&mut Evaluation::off(), regs, f, prog)

}

/// The fields of the compute registers in force that carry a value the dispatch takes without reading it: a nonzero `WaveOnly` field,
/// and a nonzero `NoEffectWithoutTrap` field while TRAP_PRESENT is clear (the replay census's rows `reg_field_no_effect:<name>`).
/// Census only: never called by a dispatch, so it costs the frame nothing.
pub fn wave_only_nonzero(regs: &Regs) -> Vec<&'static str> {
    let traps = regs.get(Space::Sh, REG_RSRC2) & rdna::translate::RSRC2_TRAP_PRESENT != 0;
    FIELDS
        .iter()
        .filter(|f| f.space == Space::Sh && (regs.get(Space::Sh, f.index) & f.mask()) != 0)
        .filter(|f| match f.rule {
            FieldRule::WaveOnly => true,
            FieldRule::NoEffectWithoutTrap => !traps,
            _ => false,
        })
        .map(|f| f.name)
        .collect()
}

/// The VGPR allocation rule (`FieldRule::VgprAlloc`): the allocation is `rdna::vgprs::Allocation::of_field`, the `(VGPRS + 1)` encoding
/// granules (4 dwords for wave64, 8 for wave32; LLVM `getVGPREncodingGranule`) rounded up to the gfx10.3 allocation granule (8 and 16;
/// LLVM `getVGPRAllocGranule`, RDNA2 ISA 3.6.4). A program passes when its highest VGPR plus one fits the allocation; else
/// `vgpr_beyond_allocation` (a static register outside the allocation: the hardware's answer is ISA 3.6.1's, and the translation of a plain
/// register access does not model it). A program whose extent could not be sized is refused by the pass's own name. A program with an
/// M0-relative access (`Extent::relative`) has its explicit base registers checked the same way; the reach past the base is bounded by
/// the allocation and by nothing the instructions name (see `CsProgram::vgprs`).
/// Cost per dispatch: one `of_field` (a shift, an add and a round-up) and one compare.
fn vgpr_refusal(vgprs_field: u32, prog: &CsProgram, wave64: bool) -> Option<(&'static str, u32)> {
    dispatch_seal::check_compute_vgpr(&mut Evaluation::off(), vgprs_field, prog, wave64)

}

#[inline(always)]
pub(crate) fn vgpr_allocation_refusal(
    vgprs_field: u32, program_rsrc1: u32, extent: Result<rdna::vgprs::Extent, &'static str>, wave64: bool,
) -> Option<(&'static str, u32)> {
    let extent = match extent {
        Ok(extent) => extent,
        Err(name) => return Some((name, 0xB848)),
    };
    if extent.fixed > rdna::vgprs::Allocation::of_field(vgprs_field, wave64).allocated {
        return Some((refusal::VGPR_BEYOND_ALLOCATION, 0xB848));
    }
    // A program with an M0-relative access was translated for its own allocation (`Spec::vgprs`: an index at or past it reads VGPR0 or is
    // dropped, RDNA2 ISA 3.6.1), so the dispatch's must be the same one. Other programs do not read their allocation.
    if extent.relative && vgprs_field != program_rsrc1 & rdna::vgprs::FIELD_MASK {
        return Some((refusal::VGPR_ALLOCATION_DIFFERS, 0xB848));
    }
    None
}

use crate::seal_audit::translation_replay::{Capture as TranslationCapture, StoreVgprInputs};

/// The real dispatch VGPRS guard has reached the selected store record.
/// Its bounded result (or the original sizing refusal) controls admission.
pub(crate) fn admit_vgpr_sizing(
    words: &[u32], field: u32, program_rsrc1: u32, wave64: bool,
    evaluation: &mut rdna::seal::Evaluation<'_, rdna::seal::On>,
) -> Option<(&'static str, u32)> {
    type P = rdna::seal::On;
    let extent = rdna::vgprs::vgpr_extent_bounded_sealed_words(words, evaluation).map_err(|r| r.name);
    let result = vgpr_allocation_refusal(field, program_rsrc1, extent, wave64);
    rdna::consume_decision!(P, evaluation, "vgpr.sizing.consume", result)
}

pub(crate) fn registers_refusal_what_if(
    regs: &Regs, prog: &CsProgram, wave64: bool, at: At, offer: impl FnOnce() -> u64,
    records: &StoreVgprInputs, capture: &mut TranslationCapture, batch: &mut rdna::seal::WitnessBatch,
) -> Option<(&'static str, u32)> {
    registers_refusal_with(regs, prog, wave64, |field, prog, wave64| {
        let Some(record) = records.get(prog.object.shader) else {
            return vgpr_refusal(field, prog, wave64);
        };
        let Some(inputs) = capture.store_vgpr_operands(at.cmd(), record.id, offer) else {
            return vgpr_refusal(field, prog, wave64);
        };
        let mut evaluation = rdna::seal::Evaluation::begin_routed(batch, inputs);
        admit_vgpr_sizing(
            &record.words, field, prog.rsrc1, wave64, &mut evaluation,
        )
    })
}

use super::issue::allwhy;
use allwhy::what_if::{Outcome as ShadowOutcome, Scope as ShadowScope, wifcomp::{self, Check as ShadowCheck, Domain as ShadowDomain, Trace as ShadowTrace}};
use allwhy::what_if::table_readback as shader_probe;

pub(super) mod dispatch_seal;
mod shape_probe;
mod pair_trace;
pub(super) mod indirect_seal;
pub(crate) mod reguse;

pub(super) const COMPUTE_SHAPE_ROWS: [rdna::seal::RowKey<'static>; 2] =
    [dispatch_seal::COPY_SHAPE, dispatch_seal::FILL_SHAPE];
#[cfg(test)]
pub(crate) mod fixcompb;

use rdna::seal::Evaluation;

/// Use the same decision in the native walk and the replay observer. An exact
/// replay operand is never relabelled as a missing premise or a varied input.
macro_rules! compute_decision {
    ($trace:expr, $epoch:expr, $row:ident, $function:ident($($arg:expr),* $(,)?)) => {{
        compute_decision!(@scope $trace.seal_scope(), $epoch, $row, $function($($arg),*))
    }};
    (@scope $scope:expr, $epoch:expr, $row:ident, $function:ident($($arg:expr),* $(,)?)) => {{
        if let Some((at, scope)) = $scope {
            let mut evaluation = scope.compute_evaluation(at, $epoch, dispatch_seal::$row);
            dispatch_seal::$function(&mut evaluation, $($arg),*)
        } else {
            dispatch_seal::$function(&mut Evaluation::off(), $($arg),*)
        }
    }};
}

const fn sh_address(index: u32) -> u32 {
    0xb000 + 4 * index
}

pub(super) fn observe_packet(_at: At, regs: &Regs, packet: &Result<DispatchPacket, &'static str>, evidence: &mut allwhy::Evidence) {
    let d = match packet {
        Ok(d) => d,
        Err(name) => {
            evidence.failure(*name);
            evidence.unevaluated("dispatch_initiator:packet");
            evidence.unevaluated("dispatch_arguments:packet");
            return;
        }
    };
    if d.predicated {
        evidence.failure(refusal::PREDICATION_UNPROVEN);
    }
    if shader_en_clear_noop(d.initiator) {
        return;
    }
    if let Some((name, detail)) = initiator_refusal(d.initiator) {
        evidence.failure(name);
        if let Some(bits) = detail {
            evidence.detail(name, format!("{bits:#x}"));
        }
    }
    let local = observe_local(regs, d.initiator, evidence);
    if d.indirect.is_some() && d.initiator & INITIATOR_FORCE_START_AT_000 == 0 {
        let start = start_of(regs);
        let proved: [bool; 3] = std::array::from_fn(|i| regs.proven_addr(sh_address(REG_START_X + i as u32)));
        if proved.into_iter().zip(start).any(|(known, value)| known && value != 0) {
            evidence.failure(refusal::INDIRECT_DISPATCH_START_OFFSET);
        } else if !proved.into_iter().all(|p| p) {
            evidence.unevaluated("dispatch_start:register_proof");
        }
    }
    if let Some((name, addr)) = (regs.proven_addr(sh_address(REG_RSRC2))
        && user_sgpr_count(regs.get(Space::Sh, REG_RSRC2)) > MAX_USER_SGPRS).then_some((refusal::USER_SGPR_OVER_16, sh_address(REG_RSRC2)))
    {
        evidence.failure(name);
        evidence.detail(name, format!("{addr:#x}"));
    }
    if local.is_none() && d.initiator & INITIATOR_USE_THREAD_DIMENSIONS != 0 {
        evidence.unevaluated("dispatch_workgroup_conversion:local_size");
    }
}

/// Pure packet facts are available before shader registration, store lookup or placement.
pub(super) fn what_if_packet(at: At, regs: &Regs, packet: &Result<DispatchPacket, &'static str>, max: Option<[u32; 3]>, shadow: &mut allwhy::what_if::Scope) {
    use allwhy::what_if::{Outcome, Rule};
    shadow.native_result(at, ShadowCheck::PacketDecode.rule(), 0, packet);
    let Ok(d) = packet else {
        shadow.check(at, Rule::DispatchInitiator, 0, Outcome::Unresolved("dispatch_packet_not_decoded"), None);
        return;
    };
    shadow.check(at, Rule::Predication, 0, Outcome::Exact(!d.predicated), None);
    if d.predicated {
        shadow.guarded(at, "predication_proved_and_passes", |scope| what_if_packet_launch(at, regs, d, max, scope));
    } else {
        what_if_packet_launch(at, regs, d, max, shadow);
    }
}

fn what_if_packet_launch(at: At, regs: &Regs, d: &DispatchPacket, max: Option<[u32; 3]>, shadow: &mut ShadowScope) {
    use allwhy::what_if::{Outcome, Rule};
    let executes = !shader_en_clear_noop(d.initiator);
    shadow.check(at, Rule::DispatchEnable, 0, Outcome::Selector { taken: executes, route: "dispatch_evaluated" }, Some(u64::from(d.initiator)));
    if !executes {
        shadow.check(at, Rule::DispatchInitiator, 0, Outcome::NotApplicable("shader_enable_clear"), None);
        return;
    }
    let initiator = initiator_refusal(d.initiator);
    shadow.check(at, Rule::DispatchInitiator, 0, Outcome::Exact(initiator.is_none()), initiator.and_then(|(_, bits)| bits).map(u64::from));
    let thread_words: [Option<u32>; 3] = std::array::from_fn(|axis| {
        let index = REG_NUM_THREAD_X + axis as u32;
        regs.proven_addr(sh_address(index)).then(|| regs.get(Space::Sh, index))
    });
    for (axis, word) in thread_words.into_iter().enumerate() {
        shadow.check(at, Rule::DispatchPartial, axis as u8,
            word.map_or(Outcome::MaskEqual { mask: 0xffff_0000, expected: 0 }, |w| Outcome::Exact(partial_count_clear(w))), word.map(u64::from));
    }
    let partial_enable = if d.initiator & INITIATOR_PARTIAL_TG_EN != 0
        && thread_words.iter().flatten().any(|&word| !partial_count_clear(word)) {
        Outcome::NotApplicable("nonzero_partial_count_refused")
    } else if d.initiator & INITIATOR_PARTIAL_TG_EN != 0 && thread_words.contains(&None) {
        Outcome::Assumed { pass: false, proof: "all_missing_partial_counts_are_zero" }
    } else {
        Outcome::Exact(!partial_tg_en_without_counts(d.initiator, regs))
    };
    shadow.native(at, ShadowCheck::PartialEnable.rule(), 0, partial_enable, None, Some(refusal::PARTIAL_TG_EN_WITHOUT_COUNTS));
    let user = regs.proven_addr(sh_address(REG_RSRC2)).then(|| user_sgpr_count(regs.get(Space::Sh, REG_RSRC2)));
    let users = user.map_or_else(
        || Outcome::Finite { encodings: 32, pass_bits: (1u64 << (MAX_USER_SGPRS + 1)) - 1 },
        |count| Outcome::Exact(count <= MAX_USER_SGPRS),
    );
    shadow.named(at, ShadowCheck::UserSgprs.rule(), 0, users, user.map(u64::from), Some(refusal::USER_SGPR_OVER_16));
    let (start, local) = what_if_launch_regs(d, regs);
    let thread = d.initiator & INITIATOR_USE_THREAD_DIMENSIONS != 0;
    let Some(dim) = d.groups else {
        if let (Some(range), Some(max_groups)) = (d.indirect, max)
            && indirect_extent_valid(range) {
            shadow.early_indirect(at, range, allwhy::what_if::Indirect {
                values: [None; 3], partial: [(0, 0); 3], local, max_groups, start, threads: thread, epoch: 0,
            });
        }
        return;
    };
    let mut all_aligned = true;
    let mut invalid_alignment = false;
    for axis in 0..3 {
        let origin = start[axis];
        let past_end = origin.map_or(Outcome::WifComp(ShadowDomain::StartAtMost(dim[axis])), |start| {
            Outcome::Selector { taken: dispatch_past_end(dim[axis], start), route: "start_past_end" }
        });
        wifcomp::note(shadow, at, ShadowCheck::DirectPastEnd, axis as u8, past_end, origin.map(u64::from));

        let alignment = if !thread {
            Outcome::NotApplicable("group_dimensions")
        } else {
            match (origin, local[axis]) {
                (Some(start), Some(local)) => {
                    let aligned = dispatch_start_aligned(start, local.max(1));
                    invalid_alignment |= !aligned;
                    all_aligned &= aligned;
                    Outcome::Exact(aligned)
                }
                (None, Some(local)) => {
                    let local = local.max(1);
                    all_aligned &= local == 1;
                    Outcome::WifComp(ShadowDomain::StartMultiple(local))
                }
                (Some(start), None) => {
                    all_aligned &= start == 0;
                    Outcome::WifComp(ShadowDomain::LocalDivides(start))
                }
                (None, None) => {
                    all_aligned = false;
                    Outcome::WifComp(ShadowDomain::StartAndLocal)
                }
            }
        };
        shadow.check(at, Rule::DirectAlignment, axis as u8, alignment, origin.map(u64::from));

        let whole = if !thread {
            Outcome::NotApplicable("group_dimensions")
        } else {
            local[axis].map_or(Outcome::WifComp(ShadowDomain::LocalDivides(dim[axis])), |local| {
                Outcome::Selector { taken: dispatch_start_aligned(dim[axis], local.max(1)), route: "whole_threads" }
            })
        };
        wifcomp::note(shadow, at, ShadowCheck::DirectWhole, axis as u8, whole, local[axis].map(u64::from));
    }

    // With aligned START, ceil(DIM/local) > START/local iff DIM > START.
    // This also holds for group dimensions when the divisor is 1.
    let empty = (0..3).any(|axis| dim[axis] == 0 || start[axis].is_some_and(|start| dim[axis] <= start));
    let missing = start.iter().enumerate().fold(0, |mask, (axis, start)| mask | (u8::from(start.is_none()) << axis));
    let can_be_empty = (0..3).any(|axis| {
        if start[axis].is_some() {
            return false;
        }
        let divisor = if thread { local[axis].unwrap_or(1).max(1) } else { 1 };
        u32::MAX - u32::MAX % divisor >= dim[axis]
    });
    let zero = if invalid_alignment {
        Outcome::NotApplicable("direct_start_alignment_refused")
    } else if empty || missing == 0 {
        Outcome::Selector { taken: empty, route: "zero_or_past_end" }
    } else {
        Outcome::WifComp(ShadowDomain::DirectEmpty { missing, dim, can_be_empty })
    };
    if all_aligned || invalid_alignment {
        shadow.check(at, Rule::DispatchZero, 0, zero, None);
    } else {
        shadow.guarded(at, "direct_start_aligned", |scope| scope.check(at, Rule::DispatchZero, 0, zero, None));
    }

    let no_base = start == [Some(0); 3];
    // Under the guard a missing START can always be zero. It can supply
    // the nonzero base iff the smallest possible aligned positive START
    // is below DIM. A proved START remains fixed.
    let can_supply_base: [bool; 3] = std::array::from_fn(|axis| {
        start[axis].map_or_else(
            || dim[axis] > if thread { local[axis].unwrap_or(1).max(1) } else { 1 },
            |start| start != 0,
        )
    });
    let can_have_base = can_supply_base.contains(&true);
    for axis in 0..3 {
        let record = |scope: &mut ShadowScope| {
            let outcome = if invalid_alignment || empty || no_base || !can_have_base {
                Outcome::NotApplicable(if invalid_alignment { "direct_start_alignment_refused" } else if empty { "zero_or_past_end" } else { "no_base" })
            } else if let Some(max) = max {
                // With nonempty work, base < end and count = end - base.
                // Both of Vulkan's base/count comparisons reduce to end <= max.
                let end = if thread { local[axis].map(|local| dim[axis].div_ceil(local.max(1))) } else { Some(dim[axis]) };
                match end {
                    Some(end) => Outcome::Exact(dispatch_base_fits(0, end, max[axis])),
                    None => Outcome::WifComp(ShadowDomain::DirectBaseLocals {
                        dim: dim[axis], limit: max[axis], start: start[axis],
                        needs_positive_start: !can_supply_base.iter().enumerate().any(|(other, &can)| other != axis && can),
                    }),
                }
            } else {
                Outcome::Unresolved("device_group_limits_unavailable")
            };
            scope.native(at, Rule::DirectBase, axis as u8, outcome, start[axis].map(u64::from), None);
        };
        if !invalid_alignment && !empty && !no_base && (!all_aligned || missing != 0) {
            shadow.guarded(at, "aligned_nonempty_direct_with_base", record);
        } else {
            record(shadow);
        }
    }
}

fn what_if_launch_regs(d: &DispatchPacket, regs: &Regs) -> ([Option<u32>; 3], [Option<u32>; 3]) {
    let sh = |index| regs.proven_addr(sh_address(index)).then(|| regs.get(Space::Sh, index));
    let start = if d.initiator & INITIATOR_FORCE_START_AT_000 != 0 { [Some(0); 3] }
        else { std::array::from_fn(|axis| sh(REG_START_X + axis as u32)) };
    let local = std::array::from_fn(|axis| sh(REG_NUM_THREAD_X + axis as u32).map(|word| word & 0xffff));
    (start, local)
}

#[inline]
pub(super) fn indirect_axis_at_origin(start: u32) -> bool {
    start == 0
}

#[inline]
fn indirect_start_zero(start: [u32; 3]) -> bool {
    start.into_iter().all(indirect_axis_at_origin)
}

fn indirect_extent_valid(range: GuestRange) -> bool {
    // VkDispatchIndirectCommand is three uint32_t members. Its half-open
    // range must be representable before any byte or version lookup.
    range.len == 12 && range.base.checked_add(range.len).is_some()
}

pub(super) fn what_if_arguments(
    at: At, d: &DispatchPacket, regs: &Regs, io: &super::issue::seam::Io<'_>, images: &dyn ImageStore,
    unrun: &Unrun, max: Option<[u32; 3]>, shadow: &mut allwhy::what_if::Scope,
) -> Option<allwhy::what_if::Indirect> {
    use allwhy::what_if::{Indirect, Outcome, Rule};
    let range = d.indirect?;
    if d.predicated || shader_en_clear_noop(d.initiator) {
        shadow.check(at, Rule::IndirectGroups, 0, Outcome::NotApplicable("dispatch_suppressed"), None);
        return None;
    }
    let extent_valid = indirect_extent_valid(range);
    shadow.check(at, ShadowCheck::IndirectExtent.rule(), 0, Outcome::Exact(extent_valid), Some(range.len));
    if !extent_valid {
        shadow.check(at, Rule::IndirectGroups, 0, Outcome::Unresolved("indirect_argument_extent_invalid"), None);
        return None;
    }
    let arena = io.arena;
    let placed = arena.locate(range);
    shadow.named(at, Rule::ArgumentPlacement, 0, Outcome::Exact(placed.is_ok()), None, placed.as_ref().err().copied());
    let Some(max_groups) = max else {
        shadow.check(at, Rule::IndirectGroups, 0, Outcome::Unresolved("device_group_limits_unavailable"), None);
        return None;
    };
    let (start, local) = what_if_launch_regs(d, regs);
    let image_sync_owed = images.guest_sync_owed(arena, range);
    let partial = std::array::from_fn(|axis| {
        let mut known = 0;
        let mut value = 0;
        if !image_sync_owed {
            for offset in 0..4 {
                let byte = GuestRange { base: range.base + 4 * axis as u64 + offset, len: 1 };
                if !unrun.covers(byte) && !arena.gpu_written(byte) && !arena.gpu_image_dirty(byte)
                    && arena.save_hole(byte).is_none() && let Some(bits) = arena.what_if_byte(byte.base) {
                    known |= 0xff << (8 * offset);
                    value |= u32::from(bits) << (8 * offset);
                }
            }
        }
        (known, value)
    });
    let values = partial.map(|(known, value)| (known == u32::MAX).then_some(value));
    let facts = Indirect {
        values, partial, local, start, max_groups, threads: d.initiator & INITIATOR_USE_THREAD_DIMENSIONS != 0, epoch: io.rec.write_epoch(),
    };
    shadow.indirect(at, range, unrun, facts);
    if unrun.covers(range) && arena.gpu_written(range) && values.contains(&None) {
        // Only capture an ordered buffer version. An image synchronization or
        // a page rewrite can replace the contents the canonical command sees.
        let source = placed.and_then(|src| {
            if image_sync_owed || arena.save_hole(range).is_some() || arena.gpu_image_dirty(range) {
                return Err("snapshot_source_version_unproved");
            }
            if src.offset % 4 != 0 || src.len != 12 {
                return Err("snapshot_source_extent_unproved");
            }
            Ok(src)
        });
        let writers = io.rec.writer_log().and_then(|log| log.read_view(unrun));
        shadow.snapshot(at, range, facts, source, &*io.rec, writers);
    }
    Some(facts)
}

fn observe_local(regs: &Regs, initiator: u32, evidence: &mut allwhy::Evidence) -> Option<[u32; 3]> {
    let mut all_proved = true;
    let mut any_partial = false;
    let local = std::array::from_fn(|axis| {
        let index = REG_NUM_THREAD_X + axis as u32;
        if !regs.proven_addr(sh_address(index)) {
            evidence.unevaluated(format!("dispatch_local_size:axis_{axis}"));
            all_proved = false;
            return 0;
        }
        let word = regs.get(Space::Sh, index);
        if !partial_count_clear(word) {
            evidence.failure(refusal::PARTIAL_GROUP);
            evidence.detail(refusal::PARTIAL_GROUP, format!("axis_{axis}"));
            any_partial = true;
        }
        word & 0xffff
    });
    if !any_partial && initiator & INITIATOR_PARTIAL_TG_EN != 0 {
        if !all_proved {
            evidence.unevaluated(refusal::PARTIAL_TG_EN_WITHOUT_COUNTS);
        } else if partial_tg_en_without_counts(initiator, regs) {
            evidence.failure(refusal::PARTIAL_TG_EN_WITHOUT_COUNTS);
        }
    }
    all_proved.then_some(local)
}

/// The dispatch initiator's own refusal: a bit no source defines (`INITIATOR_BITS_UNKNOWN`, the bits as the detail).
pub fn initiator_refusal(initiator: u32) -> Option<(&'static str, Option<u32>)> {
    dispatch_seal::check_initiator(&mut Evaluation::off(), initiator)
}

/// The census rows of the initiator bits that change nothing a program can read (`ORDERED_APPEND_*` here is only called for a program that
/// passed the ordered-count check): `dispatch_ordered_append_noop` once when either append bit is set, `dispatch_tunnel_noop` once when TUNNEL_ENABLE
/// is. Cost: two bit tests per dispatch that runs; the notes themselves cost nothing unless the census tool asked.
pub fn launch_rule_notes(initiator: u32, tail: &PartialTail, indirect: bool, mut note: impl FnMut(&'static str)) {
    use super::images::name;
    if initiator & INITIATOR_ORDERED_APPEND != 0 {
        note(name::DISPATCH_ORDERED_APPEND_NOOP);
    }
    if initiator & INITIATOR_TUNNEL_ENABLE != 0 {
        note(name::DISPATCH_TUNNEL_NOOP);
    }
    if initiator & INITIATOR_RESERVED != 0 {
        note(name::DISPATCH_INITIATOR_RESERVED_INERT);
    }
    if initiator & INITIATOR_RESTORE != 0 {
        note(name::DISPATCH_INITIATOR_RESTORE_INERT);
    }
    if tail.counts != [0; 3] {
        note(name::DISPATCH_PARTIAL_TAIL);
    }
    if tail.inert_count {
        note(name::DISPATCH_PARTIAL_COUNT_WITHOUT_ENABLE);
    }
    if tail.empty_last != [false; 3] {
        note(name::DISPATCH_PARTIAL_EMPTY_LAST);
    }
    // An indirect launch with thread dimensions is carried (`PartialTail::indirect_dims`: the device writes the counts, covcomp3); the line counts it.
    if indirect && initiator & INITIATOR_USE_THREAD_DIMENSIONS != 0 {
        note(name::DISPATCH_INDIRECT_THREAD_DIMS_TAIL);
    }
}

/// COMPUTE_SHADER_EN clear: the dispatch launches no waves (the bit is the enable of the dispatch itself; Linux gc_10_3_0_sh_mask.h and
/// Mesa gfx103.json name it). Only when no unknown bit is set: an unknown bit is refused first (`initiator_refusal`).
pub fn shader_en_clear_noop(initiator: u32) -> bool {
    !dispatch_seal::execute_shader(&mut Evaluation::off(), initiator)
}

/// The dispatch's last thread group, taken to the form the consumers read (covcomp2). `dispatch_seal::partial_tail_of` decides what the dispatch
/// initiator and COMPUTE_NUM_THREAD_X/Y/Z say (its doc has the sources and the cases: Mesa gfx103.json, RADV `radv_get_dispatch_params` and
/// `radv_emit_dispatch_packets`); a dispatch with a NUM_THREAD_PARTIAL half or a dimension in threads is handed on as a copy of the register file with
/// the partial halves cleared, PARTIAL_TG_EN dropped, and the last group's thread counts in `Regs::tail` (0 per axis: a whole last group). A real partial
/// last group (a count of 1 to the full count minus one) is the PC way: the dispatch's push word carries the counts, the translated compute program
/// starts the invocations past them with EXEC 0, and the launch is split so the last groups alone have the word set (`Launch::Tail`).
/// A launch the rule does not take (all three counts 0 with the bit set, a count above the full count, thread dimensions that disagree with the
/// counts) is left as it was and refused by the consumer (`partial_tg_en_without_counts`, `partial_group`). An indirect launch (covcomp3) carries its
/// counts too: PARTIAL_TG_EN counts apply to the launch's last group, and thread dimensions (GPU memory) give counts the arguments job makes on the device.
/// Cost per dispatch: three register reads, two ors and one compare for a dispatch in groups with no partial half (every dispatch of the saved frames);
/// a dimension in threads adds three remainders; a copy of the register file only for a dispatch that carries a half or thread dimensions.
pub fn whole_launch(packet: &Result<DispatchPacket, &'static str>, regs: &Regs) -> Option<(Result<DispatchPacket, &'static str>, Regs)> {
    let d = packet.as_ref().ok()?;
    let words = [0, 1, 2].map(|k| regs.get(Space::Sh, REG_NUM_THREAD_X + k));
    let halves = (words[0] | words[1] | words[2]) >> 16 != 0;
    // The dispatches of the saved frames: no partial half, dimensions in groups and no PARTIAL_TG_EN (PARTIAL_TG_EN with no count is a last group of 0
    // threads on every axis, covcomp4). A dimension in threads is cut into groups here (3 remainders).
    if !halves && d.initiator & (INITIATOR_USE_THREAD_DIMENSIONS | INITIATOR_PARTIAL_TG_EN) == 0 {
        return None;
    }
    let tail = dispatch_seal::partial_tail_of(&mut Evaluation::off(), d.initiator, words, d.groups).ok()?;
    if !halves && tail == PartialTail::default() && d.initiator & INITIATOR_PARTIAL_TG_EN == 0 {
        return None;
    }
    let mut canonical = regs.clone();
    for (k, &word) in words.iter().enumerate() {
        // Written in the file itself: the register keeps its proof bit (a clone, so the reader's own file is untouched).
        canonical.sh[(REG_NUM_THREAD_X as usize) + k] = word & 0xFFFF;
    }
    canonical.tail = tail;
    // An axis whose last group has no threads (PARTIAL_TG_EN with count 0) loses that group: the direct launch has one group less on it (an indirect
    // launch's job takes it off on the device, `ARGS_EMPTY_LAST`); the groups left are whole on the axis.
    let groups = d.groups.map(|g| std::array::from_fn(|k| if tail.empty_last[k] { g[k].saturating_sub(1) } else { g[k] }));
    Some((Ok(DispatchPacket { initiator: d.initiator & !INITIATOR_PARTIAL_TG_EN, groups, ..*d }), canonical))
}

/// PARTIAL_TG_EN is set and the COMPUTE_NUM_THREAD_PARTIAL fields (the high halves of COMPUTE_NUM_THREAD_X/Y/Z) are all zero. The dispatch path
/// refuses a nonzero partial field (`PARTIAL_GROUP`) before this is asked (`whole_launch` has already taken the counts that make no partial group).
pub fn partial_tg_en_without_counts(initiator: u32, regs: &Regs) -> bool {
    !dispatch_seal::check_partial_enable(&mut Evaluation::off(), initiator, regs)
}

#[inline(always)]
fn partial_count_clear(word: u32) -> bool {
    dispatch_seal::partial_count_is_clear(&mut Evaluation::off(), word)
}

#[inline(always)]
fn user_sgpr_count(rsrc2: u32) -> u32 {
    (rsrc2 >> 1) & 0x1f
}

#[inline(always)]
fn dispatch_past_end(dim: u32, start: u32) -> bool {
    !dispatch_seal::direct_axis_reaches_start(&mut Evaluation::off(), dim, start)
}

/// A direct dispatch's launch: where it starts and how many groups it runs (`direct_launch`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DirectLaunch {
    /// The first group (`vkCmdDispatchBase`'s base); all 0 when COMPUTE_START is zero or FORCE_START_AT_000 is set.
    pub base: [u32; 3],
    /// The packet's end value in groups (the group count itself when `base` is zero).
    pub end: [u32; 3],
    /// Groups to run per axis: `end - base`.
    pub count: [u32; 3],
    /// DIM is below START on some axis: the launch is empty (`dispatch_start_past_end`).
    pub past_end: bool,
    /// Every DIM is a whole number of groups (only meaningful with USE_THREAD_DIMENSIONS).
    pub whole_threads: bool,
}

/// A direct dispatch's groups from the packet's DIM, the COMPUTE_START registers and the initiator.
///
/// * FORCE_START_AT_000 (initiator bit 2) set, or START all zero: base (0, 0, 0), the DIM are group counts.
/// * START set and FORCE_START_AT_000 clear: `vkCmdDispatchBase(base = START, count = DIM - START)`. RADV (radv_cmd_buffer.c
///   `radv_get_dispatch_params`): "The blocks in the packet are not counts but end values", written as `dim[i] += start[i]` whenever a start is
///   set, and FORCE_START_AT_000 is set only when the start is zero. Vulkan (`vkCmdDispatchBase`): "WorkgroupId values ranging from
///   [baseGroup*, baseGroup* + groupCount*) in each component", so the launch the packet names is exactly START .. DIM.
/// * USE_THREAD_DIMENSIONS: START and DIM are in threads; the groups are `START / group` and `ceil(DIM / group)` as RADV makes them
///   (`params->start[i] /= cs_block_size[i]`, `DIV_ROUND_UP(dim, block)`). RADV asserts START is a whole number of groups there; a START
///   that is not is refused `dispatch_start_not_group_aligned` (no source defines it).
/// * DIM below START on any axis launches nothing (`past_end`).
/// * Vulkan's valid usage for `vkCmdDispatchBase`: baseGroup less than `maxComputeWorkGroupCount` and groupCount at most
///   `maxComputeWorkGroupCount` minus baseGroup, per axis (`max`, what the device reports); a launch past it is refused
///   `dispatch_base_over_limit`. A launch with no base keeps the checks it always had.
///
/// Cost: a handful of integer compares per direct dispatch; nothing per frame.
pub fn direct_launch(dim: [u32; 3], start: [u32; 3], initiator: u32, local: [u32; 3], max: [u32; 3]) -> Result<DirectLaunch, &'static str> {
    let mut trace = ShadowTrace::<false>::new(None, At { queue: 0, submit: 0, packet: 0, seq: 0 });
    direct_launch_with(dim, start, initiator, local, max, &mut trace, 0)
}

#[inline]
fn direct_launch_with<const WHAT_IF: bool>(
    dim: [u32; 3], start: [u32; 3], initiator: u32, local: [u32; 3], max: [u32; 3],
    trace: &mut ShadowTrace<'_, WHAT_IF>, epoch: u64,
) -> Result<DirectLaunch, &'static str> {
    let thread = initiator & INITIATOR_USE_THREAD_DIMENSIONS != 0;
    let start = if initiator & INITIATOR_FORCE_START_AT_000 != 0 { [0; 3] } else { start };
    let (mut base, mut end, mut whole_threads) = ([0u32; 3], [0u32; 3], true);
    for k in 0..3 {
        if thread {
            let l = local[k].max(1);
            if !compute_decision!(trace, epoch, ALIGNMENT, direct_start_aligned(start[k], l)) {
                return Err(refusal::DISPATCH_START_NOT_GROUP_ALIGNED);
            }
            whole_threads &= compute_decision!(trace, epoch, WHOLE_THREADS, direct_whole_threads(dim[k], l));
            base[k] = start[k] / l;
            end[k] = dim[k].div_ceil(l);
        } else {
            base[k] = start[k];
            end[k] = dim[k];
        }
    }
    let past_end = (0..3).any(|k| !compute_decision!(trace, epoch, PAST_END, direct_axis_reaches_start(dim[k], start[k])));
    let count = [end[0].saturating_sub(base[0]), end[1].saturating_sub(base[1]), end[2].saturating_sub(base[2])];
    if base != [0; 3] && !past_end && !count.contains(&0) && (0..3).any(|k| !compute_decision!(trace, epoch, BASE, direct_base_fits(base[k], count[k], max[k]))) {
        return Err(refusal::DISPATCH_BASE_OVER_LIMIT);
    }
    Ok(DirectLaunch { base, end, count, past_end, whole_threads })
}

#[inline(always)]
pub(super) fn dispatch_start_aligned(start: u32, local: u32) -> bool {
    start % local == 0
}

#[inline(always)]
pub(super) fn dispatch_base_fits(base: u32, count: u32, max: u32) -> bool {
    // VUID-vkCmdDispatchBase-baseGroupX-00421 (likewise Y/Z): "must be less
    // than" the corresponding maxComputeWorkGroupCount. The count is bounded
    // by the remaining groups from base (VUIDs 00424 through 00426).
    base < max && count <= max - base
}

#[inline(always)]
pub(super) fn indirect_start(start: [u32; 3]) -> Result<(), &'static str> {
    // VkDispatchIndirectCommand: "The members ... have the same meaning as
    // the corresponding parameters of vkCmdDispatch." All three are counts.
    dispatch_seal::check_indirect_start(&mut Evaluation::off(), start)
}

/// Refusal names of the dispatch path (stable: lane T's scorer matches them).
pub mod refusal {
    /// PARTIAL_TG_EN is set and COMPUTE_NUM_THREAD_PARTIAL_X/Y/Z are all zero: RADV sets the bit only together with the thread counts of the
    /// last group (1 to the group size), so no source defines this launch.
    pub const PARTIAL_TG_EN_WITHOUT_COUNTS: &str = "partial_tg_en_without_counts";
    /// A field of the compute registers in force that no source we hold gives a meaning beyond its name (`FieldRule::Undefined`) is not
    /// zero, or a field holds a value the sources do not define (`FieldRule::AtMost`). Detail: the register's byte address.
    pub const REG_FIELD_UNDEFINED: &str = "cs_reg_field_undefined";
    /// A field of the compute registers whose effect on the program's results or launch the RDNA2 ISA defines, and which nothing here
    /// models (`FieldRule::Unmodeled`), holds a value other than the one every dispatch of the saved frames carries. Detail: the
    /// register's byte address.
    pub const REG_FIELD_UNMODELED: &str = "cs_reg_field_unmodeled";
    /// A float-mode field of COMPUTE_PGM_RSRC1 (FLOAT_MODE, DX10_CLAMP, IEEE_MODE, FP16_OVFL) in force differs from the same field of the
    /// bound program's own header: the program was translated for its own mode (`Spec::float_mode`), not the one in force. Detail: the
    /// register's byte address.
    pub const FLOAT_MODE_DIFFERS: &str = "float_mode_differs_from_program";
    /// The program names a VGPR outside the allocation COMPUTE_PGM_RSRC1.VGPRS gives it (the encoded count rounded up to the allocation granule,
    /// `vgpr_refusal`). Detail: the register's byte address.
    pub const VGPR_BEYOND_ALLOCATION: &str = "vgpr_beyond_allocation";
    /// The program has an M0-relative VGPR access, which its translation range checks against the allocation of its own header
    /// (`Spec::vgprs`), and COMPUTE_PGM_RSRC1.VGPRS in force differs from it. Detail: the register's byte address.
    pub const VGPR_ALLOCATION_DIFFERS: &str = "vgpr_allocation_differs_from_program";

    /// COMPUTE_PGM_RSRC1.PRIV is set and the program's code names a trap temporary, `s_sethalt`, `s_rfe_b64` or a hardware register other than
    /// MODE (`reguse::Uses`): the privileged trap state of the console has no form here. Without those PRIV changes nothing the program reads.
    pub const PRIV_TRAP_HANDLER_MODE: &str = "priv_trap_handler_mode";
    /// COMPUTE_PGM_RSRC1.FWD_PROGRESS is set and the program has a backward branch over a memory read: a wave that waits on another wave's
    /// write needs the scheduler's forward progress, which Vulkan does not promise between invocations.
    /// Census (covcomp2): 0 of the game's programs have FWD_PROGRESS set, so the combination does not occur and keeps its named refusal (a cross-wave spin
    /// has no Vulkan form: no forward progress is promised between invocations).
    pub const FWD_PROGRESS_MEMORY_READ_LOOP: &str = "fwd_progress_memory_read_loop";
    /// COMPUTE_PGM_RSRC2.SCRATCH_EN is set and the program reads the scratch offset SGPR or addresses a private segment.
    pub const SCRATCH_OFFSET_READ: &str = "scratch_offset_read";
    /// COMPUTE_PGM_RSRC3.SHARED_VGPR_CNT is nonzero and the program can index past its private VGPRs (an M0-relative VGPR access), or its
    /// VGPR extent is unknown.
    pub const SHARED_VGPR_REACHABLE: &str = "shared_vgpr_reachable";
    /// The program address is not a registered shader object.
    pub const PGM_UNREGISTERED: &str = "cs_pgm_unregistered";
    /// Registered, but its code is not mapped.
    pub const PGM_UNREADABLE: &str = "cs_pgm_unreadable";
    pub const PGM_UNDECODABLE: &str = "cs_pgm_undecodable";
    /// A dispatch on the graphics queue whose program has a GWS or ordered-count instruction (the ISA defines the launch order of those, so
    /// no unordered launch gives their result) or an instruction of a memory encoding the decoder cannot name (`WaveOrder::Refused`). Every
    /// other program whose result can depend on the order of its waves runs as an ordinary dispatch (`WaveOrder::AnyValid`).
    pub const GFX_DISPATCH_ORDER_UNPROVEN: &str = "gfx_dispatch_order_unproven";
    /// A dispatch with ORDERED_APPEND_ENBL or ORDERED_APPEND_MODE set whose program has a GWS or ordered-count instruction (or one of a memory encoding the
    /// decoder cannot name, `WaveOrder::Refused`): the ISA gives those the launch order of the waves (lines 703 and 11369 of the RDNA2 ISA text) and Vulkan's
    /// dispatch promises none. Any queue. Without such an instruction the two bits change nothing a program can read (`dispatch_ordered_append_noop`).
    /// Census (covcomp2): 0 of the game's programs have a ds_ordered_count, GWS instruction or a DS instruction with the GDS bit, so the refusal does not
    /// occur in the game and keeps its named refusal (the launch order of the waves has no unordered-dispatch form).
    pub const ORDERED_APPEND_WITH_ORDERED_COUNT: &str = "ordered_append_with_ordered_count";
    /// The consumer that has no program code to read (`ComputeConsumer`) takes ORDERED_APPEND_ENBL or ORDERED_APPEND_MODE as refused: whether the program
    /// has an ordered-count instruction is not known to it (`SeamCompute` knows, and counts the dispatch instead).
    pub const ORDERED_APPEND_PROGRAM_UNREAD: &str = "ordered_append_program_unread";
    pub const PGM_EMPTY: &str = "cs_pgm_empty";
    /// The registration changed twice while it was read.
    pub const PGM_REGISTRATION_MOVED: &str = "cs_pgm_registration_moved";
    pub const PACKET_SHORT: &str = "dispatch_packet_short";
    pub const PREDICATION_UNPROVEN: &str = "predication_unproven";
    pub const STORE_MISS: &str = "store_miss";
    /// More than one stored program of one id matches the dispatch's own resource specs (`ComputeStore::compute_for`).
    pub const STORE_SPEC_AMBIGUOUS: &str = "store_resource_spec_ambiguous";
    /// The id has stored programs but the dispatch's own resource specs match none of them: the store holds no
    /// translation for those specs.
    pub const STORE_SPEC_UNMATCHED: &str = "store_resource_spec_unmatched";
    /// More than one stored header (RSRC2, thread counts) for one id: the dispatch's own registers choose
    /// (`ComputeStore::compute_by_header`).
    pub const STORE_HEADER_AMBIGUOUS: &str = "store_header_ambiguous";
    /// The id has stored programs but none has the dispatch's own RSRC2 and thread counts.
    pub const STORE_HEADER_UNMATCHED: &str = "store_header_unmatched";
    /// A dispatch with a V# a shader of the frame wrote, and no dyn_buffers variant of its program in the store.
    pub const INITIATOR_BITS_UNKNOWN: &str = "initiator_bits_unknown";
    pub const PARTIAL_GROUP: &str = "partial_group";
    /// A dispatch with a partial last thread group whose stored program does not take it (`CsProgram::partial_tail`: a module made without the
    /// per-dispatch partial-group word): every invocation of the last group would run. Since covcomp3 every bindless compute module of a group of more
    /// than one thread takes the word (lane-layout programs, thread-group size words, wave-mask and subgroup-wave modules included; the
    /// partial-group lane layout refusal of covcomp2 is retired), so this stays only for the plain, non-bindless form, which has no fixed push range to
    /// read the word from (the game's stored programs are all bindless: census line `COVCOMP3 bindless_records`).
    pub const PARTIAL_TAIL_MODULE_UNMASKED: &str = "partial_tail_module_unmasked";
    /// The program reads a trap temporary (TTMP0..15) as a source operand: a launch gives them no value (RDNA2 ISA 3.10, 3.12) and nothing here holds a
    /// trap handler's values. Census (covcomp2, the whole game's 8981 compute programs in 6430 files): 0 programs read a TTMP as a source, so the refusal
    /// is unreachable for the game and no kind of it is built; 479 programs write a TTMP only, which is a no-op without PRIV (ISA 3.10, the translation drops
    /// the write) and is not refused.
    pub const TTMP_READ_UNPRIVILEGED: &str = "ttmp_read_unprivileged";
    pub const REGS_DIFFER_HEADER: &str = "cs_regs_differ_header";
    pub const USER_SGPR_OVER_16: &str = "user_sgpr_over_16";
    /// A word a shader of the frame wrote that the command reads where it takes no hint (a launch argument, what a skipped
    /// command would have written): refused by name.
    pub const DESC_GPU_WRITTEN_LOAD: &str = "desc_gpu_written_load";
    /// A store, a Global pointer or a storage image reached through descriptor words a shader of the frame wrote: the CPU
    /// must know the written range when it records the command (barriers, the ledgers).
    pub const DESC_GPU_WRITTEN_STORE: &str = "desc_gpu_written_store";
    /// A formatted buffer access through a V# a shader wrote: the unit that converts needs the format on the CPU (a vertex attribute or a texel buffer view is made from it), and the device-resolved V# has none.
    pub const DESC_GPU_FORMATTED_BUFFER_WRITTEN: &str = "desc_gpu_formatted_buffer_written";
    /// A Global pointer a shader of the frame wrote the words of: the resolver has no pointer job (a V# or a T# only).
    pub const DESC_GPU_GLOBAL_POINTER: &str = "desc_gpu_global_pointer";
    /// A store through an image table (or an entry of one) a shader of the frame wrote: its entries are resolved for sampling only.
    pub const DESC_GPU_WRITTEN_TABLE_STORE: &str = "desc_gpu_written_table_store";
    pub const BUFFER_UNRESOLVED: &str = "buffer_unresolved";
    pub const IMAGE_UNRESOLVED: &str = "image_unresolved";
    pub const SAMPLER_UNRESOLVED: &str = "sampler_unresolved";
    /// The memory contract's answer while CPU writes are not found (contracts section 3).
    pub const CPU_WRITE_UNKNOWN: &str = "cpu_write_unknown";
    // M1 (the seam consumer, `SeamCompute`): what a dispatch on a saved frame refuses by.
    /// The words at the program address do not hash to the registered content hash the walk named.
    pub const PGM_HASH_DIFFERS: &str = "cs_pgm_hash_differs";
    /// The program's analysis plan has errors (an unresolvable descriptor or load).
    pub const PLAN_ERRORS: &str = "cs_plan_errors";
    /// The plan the dispatch derives from the program's code differs from the resources the store lowered.
    pub const PLAN_DIFFERS_STORE: &str = "cs_plan_differs_store";
    /// The store names no descriptor binding for a resource of the plan.
    pub const SLOT_MISSING: &str = "cs_slot_missing";
    /// The dispatch's descriptor differs from the specialization the stored program was lowered with.
    pub const SPEC_DIFFERS: &str = "resource_spec_differs";
    /// A resource or scalar load whose descriptor dwords the plan cannot name (a run-time table entry).
    pub const DESC_UNRESOLVED: &str = "descriptor_unresolved";
    /// A pointer a command reads or fetches through whose bits 63:48 are not zero (a V# in the user data where the program's
    /// load expects a pointer, its stride and swizzle fields lie there): the RDNA 2 ISA defines no address for `s_load` there
    /// (`Guest::ptr_addr`), so nothing is read and nothing is masked.
    pub const POINTER_HIGH_BITS: &str = "pointer_bits_63_48_undefined";
    /// A descriptor or scalar-load word lies in guest memory the save does not prove (the hole's name is the save kind).
    pub const DESC_NOT_PROVEN: &str = "desc_not_proven";
    /// No descriptor, arena buffer range or shader offset proves how many image table entries may be read.
    pub const IMAGE_TABLE_EXTENT: &str = "image_table_extent_unknown";
    pub const IMAGE_TABLE_GRID: &str = "image_table_index_unrepresentable";
    pub const IMAGE_TABLE_OUTSIDE_BINDING: &str = "image_table_access_outside_binding";
    /// A V# table with no range check (OOB_SELECT 2): its record count bounds nothing.
    pub const IMAGE_TABLE_UNCHECKED: &str = "image_table_extent_unknown:v_sharp_unchecked";
    /// An image table of no entry.
    pub const IMAGE_TABLE_EMPTY: &str = "image_table_entries_out_of_range:none";
    /// An image table of more than the `IMAGE_TABLE_MAX` entries a command's block holds (or, in a program of its own descriptor set, more than the
    /// `IMAGE_TABLE_LEN` of its array).
    pub const IMAGE_TABLE_OVER: &str = "image_table_entries_out_of_range:over_limit";
    /// An image table the program writes (a table is read only).
    pub const IMAGE_TABLE_WRITTEN: &str = "image_table_written";
    /// A storage image with per-mip views that the dispatch cannot bind: a read of it, a view range over `MIP_VIEWS`, or
    /// levels the program's stores do not prove (`mipproof.rs`).
    pub const STORAGE_MIPS: &str = "storage_mips_unbindable";
    pub const IMAGE_TABLE: &str = "image_table_unsupported";
    /// A dispatch with an image table needs the GPU refusal ring's address (the shader appends to it); the context has none.
    pub const RING_UNAVAILABLE: &str = "ring_unavailable";
    /// The store lowered a binding the dispatch cannot bind (a second image view, a comparing sampler, per-mip views).
    pub const BINDING_UNSUPPORTED: &str = "compute_binding_unsupported";
    pub const SGPR_BLOCK_TOO_LARGE: &str = "sgpr_block_too_large";
    /// The per-frame ring of SGPR blocks is full.
    pub const SGPR_RING_FULL: &str = "sgpr_ring_full";
    /// A program whose descriptor set is not a push set (more descriptors than `maxPushDescriptors` guarantees): no set
    /// could be allocated for the dispatch.
    pub const DESCRIPTOR_SET_UNAVAILABLE: &str = "descriptor_set_unavailable";
    /// The descriptors the dispatch pushes are not as many as the program's layout has bindings: a binding the
    /// shader uses would be left without a resource.
    pub const BINDING_UNFILLED: &str = "binding_unfilled";
    /// Every slot of the frame's loop-watchdog buffer is taken.
    #[cfg(feature = "loop-watchdog")]
    pub const WATCHDOG_SLOTS_FULL: &str = "watchdog_slots_full";
    /// The device could not make the loop-watchdog buffer.
    #[cfg(feature = "loop-watchdog")]
    pub const WATCHDOG_UNAVAILABLE: &str = "watchdog_unavailable";
    /// The program's translation carries a loop-watchdog binding, which only a build with the `loop-watchdog` feature
    /// binds (the default build never translates one; a store from a test build is not found by its hash).
    #[cfg(not(feature = "loop-watchdog"))]
    pub const LOOP_WATCHDOG_NOT_BUILT: &str = "loop_watchdog_not_built";
    /// A T# whose TYPE names no image dimension (`ImageDim::from_type`).
    pub const IMAGE_TYPE_UNKNOWN: &str = "image_type_unknown";
    /// A skipped command may have written memory the dispatch reads (a buffer it binds, a descriptor or scalar-load
    /// word), or one may have written anywhere.
    pub const UNRUN_WRITER_READ: &str = "unrun_writer_read";
    /// A skipped command may have written the indirect arguments the dispatch launches by.
    pub const INDIRECT_ARGS_UNRUN_WRITER: &str = "indirect_args_unrun_writer";
    /// An indirect dispatch whose argument words a shader of the frame wrote, and the dispatch needs them on the CPU (thread
    /// dimensions, a start offset, or the replay's count check): the CPU reads no word a shader wrote. A native engine passes
    /// the buffer to `vkCmdDispatchIndirect`, which reads the counts when it executes; the arguments that need arithmetic
    /// (thread dimensions, a start) are the compute dispatch part's (the group counts are computed on the device).
    pub const INDIRECT_ARGS_GPU_WRITTEN: &str = "indirect_args_gpu_written";
    /// An indirect launch names a group count beyond the device's `maxComputeWorkGroupCount` (Vulkan's valid usage for
    /// vkCmdDispatchIndirect): the args job (`resolve.rs`) launches nothing and the device names it after the fence, never clamped.
    pub const INDIRECT_GROUPS_OVER_LIMIT: &str = "indirect_groups_over_limit";
    /// An indirect dispatch with USE_THREAD_DIMENSIONS and PARTIAL_TG_EN whose GPU-written thread dimensions leave last-group counts (the dimension
    /// modulo the local size, per axis) that differ from the registers' NUM_THREAD_PARTIAL counts (covcomp3): the args job launches nothing and the
    /// device names it after the fence. No source says which of the two the console takes (RADV writes both from one dimension, so they agree
    /// there), so neither is guessed (the direct form, whose dimensions the CPU knows, refuses the same case: `partial_group`).
    /// An indirect dispatch with a start offset (COMPUTE_START_X/Y/Z not 0) and FORCE_START_AT_000 clear (owner G391: kept as a name, the sources read).
    /// What the packet asks is `vkCmdDispatchBase(START, args - START)` with the arguments in memory: RADV (`radv_get_dispatch_params`) and PAL
    /// (`BuildDispatchIndirectGfx`, `BuildDispatchIndirectMec`: FORCE_START_AT_000 = 1) both force the start to 0 on every indirect dispatch, and RADV says why:
    /// "Indirect CS does not support offsets in the API. Must program this in case there have been preceding 1D RT dispatch or vkCmdDispatchBase", so a
    /// stale start is honoured by the hardware on an indirect launch. The Vulkan specification has `vkCmdDispatchIndirect` (counts from memory, base 0) and
    /// `vkCmdDispatchBase` (base given by the CPU, counts too): no call, and no token of VK_EXT_device_generated_commands (`VkDispatchIndirectCommand`),
    /// takes both from the GPU. The one native route is a base the shader adds to its workgroup id, read from the dispatch's own SGPR block with the
    /// arguments adjusted by one small GPU pass (a PC engine's push-constant base): that changes the SPIR-V prolog of every compute program and so
    /// every stored program's key, which is the translator part's, not a launch rule (G274: no variant). The game never asks for it: no SET packet of any
    /// saved frame (7 saves, `cmdscan` regs.tsv) writes COMPUTE_START_X/Y/Z, the Agc dispatch writer (`sceAgcCbDispatch`, `sceAgcAcbDispatchIndirect`)
    /// has no start parameter, and its indirect initiators never carry FORCE_START_AT_000 off a zero start. Indirect with FORCE_START_AT_000 set or START
    /// all zero launches by its arguments as before.
    pub const INDIRECT_DISPATCH_START_OFFSET: &str = "indirect_dispatch_start_offset";
    /// USE_THREAD_DIMENSIONS with a COMPUTE_START that is not a whole number of groups: RADV asserts it is (`params->start[i] /= block`) and no source
    /// defines what the hardware does otherwise.
    pub const DISPATCH_START_NOT_GROUP_ALIGNED: &str = "dispatch_start_not_group_aligned";
    /// A launch with a base group whose base or end is past `maxComputeWorkGroupCount` (Vulkan valid usage of `vkCmdDispatchBase`), per axis.
    pub const DISPATCH_BASE_OVER_LIMIT: &str = "dispatch_base_over_limit";
    /// A SET_BASE the reader does not decode came since the last one that set the base this dispatch reads (`reader.rs`).
    pub const SET_BASE_UNKNOWN: &str = "set_base_unknown";
}

/// COMPUTE_START_X/Y/Z as the registers hold them (three words).
fn start_of(regs: &Regs) -> [u32; 3] {
    [regs.get(Space::Sh, REG_START_X), regs.get(Space::Sh, REG_START_X + 1), regs.get(Space::Sh, REG_START_X + 2)]
}

/// How many entries an image table has, from its base's bytes (a V#'s range check, or the length the analysis proved for a
/// pointer: `ptr_form`), or the refusal that names why there is no count the translation can index.
pub fn table_entries(ptr_form: bool, written: bool, bytes: Option<u64>) -> Result<u64, &'static str> {
    if written {
        return Err(refusal::IMAGE_TABLE_WRITTEN);
    }
    let bytes = bytes.ok_or(if ptr_form { refusal::IMAGE_TABLE_EXTENT } else { refusal::IMAGE_TABLE_UNCHECKED })?;
    table_rows_in_extent(bytes, &mut rdna::seal::Evaluation::off())
}

/// The detail of a refusal name that has none.
pub const NO_DETAIL: u32 = u32::MAX;

// ---------------------------------------------------------------------------------------------
// The seven readback programs (DRAFT-S2-READBACK-COMPUTE section 1)
// ---------------------------------------------------------------------------------------------

/// P1 to P7: (mark, registered content hash, what the title's CPU reads from it). The hashes are the old
/// core's `shaders::program_hash` values, from the draft's table.
pub const READBACK: [(&str, u64, &str); 7] = [
    ("P1", 0x6825_ea61_efbc_0222, "copy kernel and cs_memset32: clears the count records"),
    ("P2", 0x4c2d_4165_2859_5ddd, "index cull: count dword"),
    ("P3", 0x2081_01c0_dbff_7558, "index cull, 16-bit indices"),
    ("P4", 0x7770_c704_a05d_223d, "index cull, larger box pad"),
    ("P5", 0xb6fd_993a_465b_22d9, "in CULL_CS, not disassembled"),
    ("P6", 0xd07c_c984_c342_6d63, "paired view masks, likely"),
    ("P7", 0x2e65_fac8_abdc_055b, "decal mask, likely"),
];

/// The readback mark (`P1` to `P7`) of a registered content hash.
pub fn readback_mark(hash: u64) -> Option<&'static str> {
    READBACK.iter().find(|r| r.1 == hash).map(|r| r.0)
}

// ---------------------------------------------------------------------------------------------
// The content hash (ported from shaders.rs: hash_words, program_checked)
// ---------------------------------------------------------------------------------------------

/// The hash of program words (the old core's `hash_words`: std's default hasher over the slice).
pub fn content_hash(words: &[u32]) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    words.hash(&mut h);
    h.finish()
}

/// How many leading words of `code` the program covers: up to its last decoded instruction.
pub fn program_extent(code: &[u32]) -> Result<usize, &'static str> {
    let insts = rdna::decode_native_program(code).map_err(|error| error.native_refusal().unwrap_or(refusal::PGM_UNDECODABLE))?;
    let last = insts.last().ok_or(refusal::PGM_EMPTY)?;
    if insts.iter().filter_map(rdna::Inst::branch_target).any(|pc| insts.binary_search_by_key(&pc, |i| i.pc).is_err()) {
        return Err(refusal::PGM_UNDECODABLE);
    }
    let words = (last.pc / 4 + last.len as u32) as usize;
    Ok(words.min(code.len()))
}

/// The longest prefix of `[addr, addr + len)` the arena reads (a multiple of 4 bytes), or None when not even 4 bytes
/// read. A read that works makes every shorter one work, so the length is found by halving.
pub(super) fn read_prefix(arena: &dyn Arena, addr: u64, len: u64) -> Option<Vec<u8>> {
    let (mut ok, mut bad) = (0u64, len / 4);
    let mut best = Vec::new();
    while bad - ok > 1 {
        let mid = (ok + bad) / 2;
        let mut bytes = vec![0u8; 4 * mid as usize];
        if arena.read(GuestRange { base: addr, len: 4 * mid }, &mut bytes).is_ok() {
            (ok, best) = (mid, bytes);
        } else {
            bad = mid;
        }
    }
    (ok > 0).then_some(best)
}

/// The program address the compute registers name: COMPUTE_PGM_LO << 8 | (HI & 0xFF) << 40.
pub fn program_address(regs: &Regs) -> u64 {
    let lo = regs.get(Space::Sh, REG_PGM_LO) as u64;
    let hi = regs.get(Space::Sh, REG_PGM_LO + 1) as u64;
    (lo << 8) | ((hi & 0xFF) << 40)
}

// ---------------------------------------------------------------------------------------------
// The registry of the game's shader objects
// ---------------------------------------------------------------------------------------------

/// What the registry knows of one program address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lookup {
    /// Registered: the registration number and the code size in bytes.
    Registered { number: u64, size: usize },
    Absent,
    /// The entry changed while it was read.
    Moving,
    /// A shader object names the program but the game's registry would not register it: the refusal's name
    /// (`draw::refusal::SHADER_PROGRAM_SIZE_OUT_OF_RANGE`, `SHADER_STAGE_WITHOUT_PROGRAM_REGISTER`).
    Refused(&'static str),
}

pub trait ProgramRegistry: Send + Sync {
    /// Changes whenever any shader object is registered (a cheap read).
    fn epoch(&self) -> u64;
    fn lookup(&self, addr: u64) -> Lookup;
}

/// The Agc shader-object registry of the HLE port: the game's own `sceAgcCreateShader` calls.
pub struct AgcRegistry;

impl ProgramRegistry for AgcRegistry {
    fn epoch(&self) -> u64 {
        crate::hle::libs::agc::shader_registrations()
    }

    fn lookup(&self, addr: u64) -> Lookup {
        use crate::hle::libs::agc;
        for _ in 0..2 {
            let Some(number) = agc::shader_registration(addr) else { return Lookup::Absent };
            let Some(size) = agc::shader_code_size(addr) else { return Lookup::Absent };
            if agc::shader_registration(addr) == Some(number) {
                return Lookup::Registered { number, size };
            }
        }
        Lookup::Moving
    }
}

// ---------------------------------------------------------------------------------------------
// Counts
// ---------------------------------------------------------------------------------------------

/// Dispatch counts by program (cumulative once published), and what the consumer did with them.
#[derive(Clone, Default, Debug, PartialEq, Eq)]
pub struct CsCounts {
    /// Registered content hash -> (direct, indirect).
    pub programs: HashMap<u64, (u64, u64)>,
    /// Dispatches whose program could not be identified, by refusal name -> (direct, indirect).
    pub unhashed: BTreeMap<&'static str, (u64, u64)>,
    /// Dispatches the consumer recorded.
    pub recorded: u64,
    /// Dispatches the consumer refused, by (name, detail).
    pub refused: BTreeMap<(&'static str, u32), u64>,
}

impl CsCounts {
    pub fn note(&mut self, id: Result<u64, &'static str>, indirect: bool) {
        let slot = match id {
            Ok(h) => self.programs.entry(h).or_insert((0, 0)),
            Err(n) => {
                super::rejection_keys::observe("identification", n, NO_DETAIL);
                self.unhashed.entry(n).or_insert((0, 0))
            }
        };
        if indirect {
            slot.1 += 1;
        } else {
            slot.0 += 1;
        }
    }

    pub fn verdict(&mut self, v: Verdict) {
        match v {
            Verdict::Done => self.recorded += 1,
            Verdict::Skip(n) => {
                super::rejection_keys::observe("dispatch", n, NO_DETAIL);
                *self.refused.entry((n, NO_DETAIL)).or_insert(0) += 1;
            }
            Verdict::SkipDetail(n, d) => {
                super::rejection_keys::observe("dispatch", n, d);
                *self.refused.entry((n, d)).or_insert(0) += 1;
            }
        }
    }

    pub fn is_empty(&self) -> bool {
        self.programs.is_empty() && self.unhashed.is_empty()
    }

    pub fn add(&mut self, o: &CsCounts) {
        for (k, v) in &o.programs {
            let s = self.programs.entry(*k).or_insert((0, 0));
            s.0 += v.0;
            s.1 += v.1;
        }
        for (k, v) in &o.unhashed {
            let s = self.unhashed.entry(*k).or_insert((0, 0));
            s.0 += v.0;
            s.1 += v.1;
        }
        self.recorded += o.recorded;
        for (k, v) in &o.refused {
            *self.refused.entry(*k).or_insert(0) += *v;
        }
    }

    /// (direct, indirect) over everything counted.
    pub fn totals(&self) -> (u64, u64) {
        let all = self.programs.values().chain(self.unhashed.values());
        all.fold((0, 0), |a, v| (a.0 + v.0, a.1 + v.1))
    }

    /// (direct, indirect) of one program.
    pub fn of(&self, hash: u64) -> (u64, u64) {
        self.programs.get(&hash).copied().unwrap_or((0, 0))
    }

    /// The rows of the counts, CUMULATIVE since the readers started (all queues added):
    ///
    /// `NFRAME CS total decoded= direct= indirect= programs= unhashed= recorded= refused=`
    /// `NFRAME CS program=<16 hex> readback=<P1..P7 or -> direct= indirect=`: P1 to P7 first, always (zero
    /// when not seen), then `program=cs_pgm_unregistered` always, then any other unidentified-program name
    /// seen, then the other programs, most dispatches first.
    /// `NFRAME SKIP class=dispatch by=compute name=<name>[:<detail>] count=` per consumer refusal.
    ///
    /// Empty when no dispatch was counted.
    pub fn rows(&self) -> Vec<String> {
        if self.is_empty() {
            return Vec::new();
        }
        let (direct, indirect) = self.totals();
        let unhashed: u64 = self.unhashed.values().map(|v| v.0 + v.1).sum();
        let refused: u64 = self.refused.values().sum();
        let mut rows = vec![format!(
            "NFRAME CS total decoded={} direct={direct} indirect={indirect} programs={} unhashed={unhashed} recorded={} refused={refused}",
            direct + indirect,
            self.programs.len(),
            self.recorded
        )];
        for (mark, hash, _) in READBACK {
            let (d, i) = self.of(hash);
            rows.push(format!("NFRAME CS program={hash:016x} readback={mark} direct={d} indirect={i}"));
        }
        let un = self.unhashed.get(refusal::PGM_UNREGISTERED).copied().unwrap_or((0, 0));
        rows.push(format!("NFRAME CS program={} readback=- direct={} indirect={}", refusal::PGM_UNREGISTERED, un.0, un.1));
        for (n, v) in &self.unhashed {
            if *n != refusal::PGM_UNREGISTERED {
                rows.push(format!("NFRAME CS program={n} readback=- direct={} indirect={}", v.0, v.1));
            }
        }
        let mut others: Vec<(&u64, &(u64, u64))> = self.programs.iter().filter(|(h, _)| readback_mark(**h).is_none()).collect();
        others.sort_by_key(|(h, v)| (std::cmp::Reverse(v.0 + v.1), **h));
        for (h, v) in others {
            rows.push(format!("NFRAME CS program={h:016x} readback=- direct={} indirect={}", v.0, v.1));
        }
        for ((n, d), c) in &self.refused {
            let name = if *d == NO_DETAIL { n.to_string() } else { format!("{n}:{d:#x}") };
            rows.push(format!("NFRAME SKIP class=dispatch by=compute name={name} count={c}"));
        }
        rows
    }
}

// ---------------------------------------------------------------------------------------------
// The book one reader keeps
// ---------------------------------------------------------------------------------------------

/// What the reader hands a consumer for each dispatch (contracts section 1, `At`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct At {
    pub queue: u32,
    /// The queue's title submission number.
    pub submit: u64,
    /// The packet's guest address.
    pub packet: u64,
    /// The queue's packet number.
    pub seq: u64,
}

/// The bits of a command key (`At::cmd`) that hold the queue's packet number.
pub const CMD_SEQ_BITS: u32 = 40;

impl At {
    /// The command's key in the books (the unrun book's log, the taint book, the image store's ledger, the roots of a refusal):
    /// the packet number is the queue's own, so two queues number their commands alike and the number alone names none.
    pub fn cmd(&self) -> u64 {
        (u64::from(self.queue & 0xFFFF) << CMD_SEQ_BITS) | (self.seq & ((1 << CMD_SEQ_BITS) - 1))
    }
}

/// `DS_HEAP_PROBE` (research only): where the words of a descriptor pointer came from, in the engine's own terms. A user-data
/// pointer is the dispatch's register file (`Regs`, which persists across command buffers: it is the value of the last SET_SH_REG
/// of that register, named by the packet that wrote it); a pointer read from memory is read through the arena (`LiveArena::read`: the
/// game's memory as it is now, with the CP words not yet published laid over it).
fn probe_ptr_text(guest: &super::guest::GuestReader<'_, false, impl Watch>, p: &rdna::analysis::Ptr, user: &[u32], code_base: u64, depth: u8) -> String {
    use rdna::analysis::Ptr;
    if depth > 4 {
        return "...".to_string();
    }
    match p {
        Ptr::User(i) => {
            let v = match (user.get(*i as usize), user.get(*i as usize + 1)) {
                (Some(&lo), Some(&hi)) => format!("{:#x}", u64::from(lo) | u64::from(hi) << 32),
                _ => "unset".to_string(),
            };
            format!("user data SGPR {i}/{} = {v} (Regs SH register {:#x}, {})", *i + 1, REG_USER_DATA + u32::from(*i), probe_writer(REG_USER_DATA + u32::from(*i)))
        }
        Ptr::Mem(inner, off) => match guest.ptr(inner, user, code_base) {
            Ok(base) => format!("qword at {:#x} [{} + {off:#x}]{}", base + u64::from(*off), probe_ptr_text(guest, inner, user, code_base, depth + 1), probe_word_how(guest, base + u64::from(*off))),
            Err(_) => format!("qword at [{} + {off:#x}] (the pointer is not readable now)", probe_ptr_text(guest, inner, user, code_base, depth + 1)),
        },
        Ptr::Pc(o) => format!("program code + {o:#x} = {:#x}", code_base + *o),
        Ptr::Buffer(_, off) => format!("pointer loaded through V# at +{off:#x}"),
    }
}

fn probe_writer(reg: u32) -> String {
    match crate::heapprobe::sh_writer(reg) {
        Some((packet, flip)) => format!("last set by the packet at guest {packet:#x} in flip {flip}"),
        None => "not set since the probe started: older register state".to_string(),
    }
}

/// How a dword at `addr` is read by `Guest::word`: through the arena as it stands, a copy's source (`forward_source`), or not read
/// at all because a pending GPU write covers it (the device resolves it).
fn probe_word_how(guest: &super::guest::GuestReader<'_, false, impl Watch>, addr: u64) -> String {
    if guest.gpu_written_raw_probe(addr) {
        match guest.arena.forward_source(addr) {
            Some(src) => format!(" [read from the source of a proven copy, guest {src:#x} (arena.forward_source)]"),
            None => " [a pending GPU write covers it: the device resolves it, not read]".to_string(),
        }
    } else {
        " [read now through the arena: the game's memory in this submission plus unpublished CP words, no cache]".to_string()
    }
}

/// The descriptor of written buffer resource `res` of the running dispatch (`words` are the dwords the engine used): where each of its
/// dwords came from.
#[allow(clippy::too_many_arguments)]
fn probe_desc(guest: &super::guest::GuestReader<'_, false, impl Watch>, dwords: &[rdna::analysis::Prov], res: u32, binding: u32, user: &[u32], code_base: u64, range: GuestRange, words: &[u32; 8]) -> crate::heapprobe::Desc {
    use rdna::analysis::Prov;
    let mut how: Vec<String> = Vec::new();
    let mut addr = 0u64;
    for (k, p) in dwords.iter().take(4).enumerate() {
        let t = match p {
            Prov::User(i) => format!("w{k}: user data SGPR {i} ({})", probe_writer(REG_USER_DATA + u32::from(*i))),
            Prov::Const(c) => format!("w{k}: constant {c:#x} in the shader"),
            Prov::Mem(ptr, off) => {
                let at = guest.ptr(ptr, user, code_base).ok().map(|b| b + u64::from(*off));
                if k == 0 {
                    addr = at.unwrap_or(0);
                }
                format!("w{k}: dword at {} via [{}]{}", at.map_or("(unreadable)".to_string(), |a| format!("{a:#x}")), probe_ptr_text(guest, ptr, user, code_base, 0), at.map_or(String::new(), |a| probe_word_how(guest, a)))
            }
            Prov::PtrLo(ptr, b) => format!("w{k}: low half of pointer [{}] + {b:#x}", probe_ptr_text(guest, ptr, user, code_base, 0)),
            Prov::PtrHi(ptr, b) => format!("w{k}: high half of pointer [{}] + {b:#x}", probe_ptr_text(guest, ptr, user, code_base, 0)),
            Prov::Unknown | Prov::Table(..) => format!("w{k}: unresolved"),
        };
        // Four dwords of one descriptor usually share a pointer: print the pointer once and the rest short.
        how.push(if k == 0 { t } else { t.split(" via [").next().unwrap_or(&t).to_string() });
    }
    crate::heapprobe::Desc { range: (range.base, range.len), res, binding, words: *words, n: 4, addr, how: how.join("; ") }
}

/// The packet number a command key (`At::cmd`) holds.
pub fn cmd_seq(key: u64) -> u64 {
    key & ((1 << CMD_SEQ_BITS) - 1)
}

/// A command key as the reports print it: `q<queue>#<packet number>` (`gfx` for the graphics queue), `cp` for none (`Unrun::NO_CMD`).
pub fn cmd_name(key: u64) -> String {
    if key == u64::MAX {
        return "cp".to_string();
    }
    match key >> CMD_SEQ_BITS {
        0xFFFF => format!("gfx#{}", cmd_seq(key)),
        q => format!("q{q}#{}", cmd_seq(key)),
    }
}

/// The bytes a dispatch wrote through a written buffer binding `placed`: the whole of its range, unless the dataflow proved the
/// dispatch a fill (`fill`, `fillproof`: its one store lands exactly on the filled range), which then is as far as it wrote
/// when it starts where the binding does and stays inside it.
pub(super) fn bytes_written(placed: GuestRange, fill: Option<GuestRange>) -> GuestRange {
    match fill {
        Some(f) if f.base == placed.base && f.len <= placed.len => f,
        _ => placed,
    }
}

/// A range of guest memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GuestRange {
    pub base: u64,
    pub len: u64,
}

/// A dispatch packet (contracts section 1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DispatchPacket {
    /// Direct dispatches: the groups (or threads, with USE_THREAD_DIMENSIONS) the packet names.
    pub groups: Option<[u32; 3]>,
    /// Indirect dispatches: the 12 bytes of arguments the game (or its GPU work) wrote. Never read by the reader.
    pub indirect: Option<GuestRange>,
    pub initiator: u32,
    /// The packet carries the predicate bit and a SET_PREDICATION is active.
    pub predicated: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    Done,
    Skip(&'static str),
    /// A refusal with a detail (the unknown bits, a register).
    SkipDetail(&'static str, u32),
}

/// What the reader calls for each dispatch once its program is known (contracts section 1, `Consumer`,
/// narrowed to dispatches). On the reader's thread, inline.
pub trait DispatchSink: Send {
    /// `program`: the registered content hash. `regs`: the state after the packet's own writes.
    fn dispatch(&mut self, at: &At, d: &DispatchPacket, program: u64, regs: &Regs) -> Verdict;
    /// A dispatch the book skipped before the sink (the program is not identified, or the packet is short): `addr` is
    /// the program's address, `why` the book's name. The sink notes what the dispatch may have written.
    fn skipped(&mut self, _at: &At, _addr: Option<u64>, _regs: &Regs, _why: &'static str) {}
    /// `skipped` for a dispatch whose program identified (`program`: the registered content hash) and whose packet did not
    /// decode: the sink names it (it has no verdict of its own).
    fn packet_refused(&mut self, at: &At, addr: u64, _program: u64, regs: &Regs, why: &'static str) {
        self.skipped(at, Some(addr), regs, why);
    }
}

struct Cached {
    number: u64,
    /// The registry epoch this entry was last checked at.
    checked: u64,
    id: Result<u64, &'static str>,
}

/// One reader's compute state: the program-hash cache, the counts since the last publish, and the
/// consumer (if one is installed).
pub struct ComputeBook {
    registry: Arc<dyn ProgramRegistry>,
    cache: HashMap<u64, Cached>,
    pub(super) spine: Option<(Arc<super::submit::Spine>, usize)>,
    /// Counted since the last `take_pending` (the reader's window step publishes and clears it).
    pub pending: CsCounts,
    pub sink: Option<Box<dyn DispatchSink>>,
    /// Programs hashed (a cache miss: the words read and decoded).
    pub hashed: u64,
}

impl ComputeBook {
    pub fn new(registry: Arc<dyn ProgramRegistry>) -> ComputeBook {
        ComputeBook { registry, cache: HashMap::new(), spine: None, pending: CsCounts::default(), sink: None, hashed: 0 }
    }

    /// The book of a native boot: the game's own shader registry.
    pub fn live() -> ComputeBook {
        Self::new(Arc::new(AgcRegistry))
    }

    pub fn take_pending(&mut self) -> CsCounts {
        std::mem::take(&mut self.pending)
    }

    /// The registered content hash of the program at `addr`, or the name of why it has none. Cost: one
    /// atomic read and one map lookup while no shader object is registered; the registry's lock and a
    /// comparison after one is; the program's words read and decoded once per registration.
    pub fn identify(&mut self, host: &dyn Host, addr: u64) -> Result<u64, &'static str> {
        let epoch = self.registry.epoch();
        if let Some(e) = self.cache.get(&addr) {
            if e.checked == epoch {
                return e.id;
            }
        }
        match self.registry.lookup(addr) {
            Lookup::Absent => {
                self.cache.remove(&addr);
                Err(refusal::PGM_UNREGISTERED)
            }
            Lookup::Moving => Err(refusal::PGM_REGISTRATION_MOVED),
            Lookup::Refused(name) => {
                self.cache.remove(&addr);
                Err(name)
            }
            Lookup::Registered { number, size } => {
                if let Some(e) = self.cache.get_mut(&addr) {
                    if e.number == number {
                        e.checked = epoch;
                        return e.id;
                    }
                }
                if let Some((spine, slot)) = &self.spine {
                    spine.before_cpu_read(*slot, addr, (size / 4 * 4) as u64).map_err(|s| s.0)?;
                }
                let id = hash_program(host, addr, size);
                self.hashed += 1;
                // A read failure may pass (the mapping can change); a decode failure is the code's own.
                if !matches!(id, Err(refusal::PGM_UNREADABLE)) {
                    self.cache.insert(addr, Cached { number, checked: epoch, id });
                }
                id
            }
        }
    }

    /// A register proof failure precedes shader identification. The refusal-side consumer
    /// must treat the dispatch's write set as unknown and never inspect an unproven address.
    pub fn register_refused(&mut self, at: &At, regs: &Regs, indirect: bool, why: &'static str) -> Option<Verdict> {
        self.pending.note(Err(why), indirect);
        self.sink.as_mut()?.skipped(at, None, regs, why);
        let verdict = Verdict::Skip(why);
        self.pending.verdict(verdict);
        Some(verdict)
    }

    /// Counts one dispatch under its program, and offers it to the consumer. The consumer's verdict (None: no consumer).
    pub fn dispatch(&mut self, host: &dyn Host, at: &At, packet: Result<DispatchPacket, &'static str>, addr: u64, regs: &Regs, indirect: bool) -> Option<Verdict> {
        let id = self.identify(host, addr);
        self.pending.note(id, indirect);
        let sink = self.sink.as_mut()?;
        let verdict = match (id, packet) {
            (Err(n), _) => {
                sink.skipped(at, Some(addr), regs, n);
                Verdict::Skip(n)
            }
            (Ok(h), Err(n)) => {
                sink.packet_refused(at, addr, h, regs, n);
                Verdict::Skip(n)
            }
            (Ok(h), Ok(d)) => sink.dispatch(at, &d, h, regs),
        };
        self.pending.verdict(verdict);
        Some(verdict)
    }
}

/// Reads the program's words through the host and hashes them as the old core does.
fn hash_program(host: &dyn Host, addr: u64, size: usize) -> Result<u64, &'static str> {
    let n = size / 4;
    if n == 0 || !host.mapped(addr, 4 * n as u64) {
        return Err(refusal::PGM_UNREADABLE);
    }
    if !host.check_read(addr, 4 * n as u64, super::name::CPU_READ_SHADER_WRITTEN) {
        return Err(super::name::CPU_READ_SHADER_WRITTEN);
    }
    let code: Vec<u32> = (0..n as u64).map(|i| host.rd32(addr + 4 * i)).collect();
    let words = program_extent(&code)?;
    Ok(content_hash(&code[..words]))
}

// ---------------------------------------------------------------------------------------------
// Part 2: the dispatch consumer, against the contracts
// ---------------------------------------------------------------------------------------------

/// Contracts section 2: a tick of a queue's timeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Tick(pub u64);

/// Contracts section 3: the writer generation of a range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Gen(pub u64);

/// Contracts section 3: whether a range's writers are known and done.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Settle {
    Proven(Gen),
    Pending { q: u32, tick: Tick },
    Unknown(&'static str),
}

/// Contracts section 3, the part a dispatch uses (lane M implements the whole).
pub trait GuestMem: Send {
    fn read(&mut self, r: GuestRange, out: &mut [u8]) -> Result<Gen, &'static str>;
    fn settled(&self, r: GuestRange) -> Settle;
    /// A recorder declares a GPU write.
    fn gpu_write(&mut self, q: u32, tick: Tick, r: GuestRange);
}

/// Until lane M lands: nothing is readable and nothing is known.
pub struct NoGuestMem;

impl GuestMem for NoGuestMem {
    fn read(&mut self, _r: GuestRange, _out: &mut [u8]) -> Result<Gen, &'static str> {
        Err(refusal::BUFFER_UNRESOLVED)
    }

    fn settled(&self, _r: GuestRange) -> Settle {
        Settle::Unknown(refusal::CPU_WRITE_UNKNOWN)
    }

    fn gpu_write(&mut self, _q: u32, _tick: Tick, _r: GuestRange) {}
}

/// Contracts section 2, the part a dispatch uses (lane S implements the whole).
pub trait Completion: Send + Sync {
    /// The newest tick of queue `q` proven done; 0 = none.
    fn complete_through(&self, q: u32) -> u64;
}

/// Evidence available to a saved replay when no header follows the code. Neither form
/// supplies a dispatch key. Wave, registers and resource checks still use the actual packet.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ReplayKey {
    Registers(u64),
    ReadOnlyModule { hash: u64, bytes: usize },
}

/// Contracts section 5: a compute program's key. Until lanes M and D land, the spec is the wave size only
/// (DRAFT-S2-COMPUTE-STORE section 3).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ComputeSpec {
    pub wave64: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ComputeId {
    pub cs: NonZeroU64,
    pub spec: ComputeSpec,
}

/// Contracts section 5.
#[derive(Clone, Copy, Debug)]
pub struct ComputeObject {
    pub shader: vk::ShaderEXT,
    pub set_layout: vk::DescriptorSetLayout,
    pub pipeline_layout: vk::PipelineLayout,
    pub push: bool,
    pub sgpr_pc: bool,
    /// Images and samplers are in the bindless set (set 0, the program's own set is 1; `bindless.rs`).
    pub bindless: bool,
    /// The dyn_buffers variant (`Spec::addresses`, with `bindless`): the program reads its buffers through device addresses the
    /// SGPR block holds (the address block), so none is a descriptor of its own set.
    pub addresses: bool,
    /// The program was translated with the LOD feedback of the fixed layout (`Spec::lod_stats`, `lodfeed`): its explicit-LOD samples of a counted
    /// T# add to the frame's feedback buffer, whose address and the counted images' info words the dispatch writes into its SGPR block.
    pub lod_stats: bool,
    pub local_size: [u32; 3],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BindKind {
    Buffer,
    Image,
    Sampler,
    /// An image table (a bindless program's only: its entries' indices are in the SGPR block's table block).
    ImageTable,
}

/// One resource of a stored program (DRAFT-S2-COMPUTE-STORE section 5: `bindings`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CsBinding {
    /// The program's resource index (as the translator's plan numbers them).
    pub res: u32,
    pub kind: BindKind,
    /// The program stores to it.
    pub writes: bool,
}

/// What the store holds for a program: the object plus what the dispatch must check and bind. The header
/// fields are the ones captured from the game's own shader object (not from a dispatch's registers).
#[derive(Clone, Debug)]
pub struct CsProgram {
    pub object: ComputeObject,
    pub bindings: Vec<CsBinding>,
    /// COMPUTE_PGM_RSRC2 of the header (its user-SGPR count is bits 1 to 5).
    pub rsrc2: u32,
    /// COMPUTE_PGM_RSRC1 of the header: the program's own float mode (FLOAT_MODE, DX10_CLAMP, IEEE_MODE, FP16_OVFL), which its
    /// translation was made from. The dispatch's fields must equal it (`FieldRule::Program`).
    pub rsrc1: u32,
    /// The program's highest named VGPR plus one, from its stored code (`rdna::vgprs::vgpr_extent_bounded`, made once at store load),
    /// or the name the pass refused it by. For a program with an M0-relative VGPR access (`Extent::relative`, v_movrels_b32 and the like)
    /// `fixed` holds the explicit base registers only; the register the offset reaches is bounded by the allocation, not by the code.
    /// The translation keeps all 256 VGPRs in an array and range checks the index against the program's own allocation (`Spec::vgprs`,
    /// translate/alu.rs `relative_index`: outside it a source reads VGPR0 and a destination is dropped, RDNA2 ISA 3.6.1), and is refused
    /// by name never for the allocation (the allocation is one value, `rdna::vgprs::Allocation`). The dispatch's allocation
    /// must be the header's (`vgpr_allocation_differs_from_program`).
    pub vgprs: Result<rdna::vgprs::Extent, &'static str>,
    /// What the program's code does with the launch state PRIV, FWD_PROGRESS, SCRATCH_EN and SHARED_VGPR_CNT set up (`reguse`, made once
    /// at store load from the stored code and the header's RSRC2), or the name of why it could not be scanned (`FieldRule::ProgramUse`).
    pub uses: Result<reguse::Uses, &'static str>,
    /// The module leaves its f32 denormals to the device (`spirv_code::denorm32_left`): the dispatch tells the image store the module it ran
    /// by its handle, for the replay census's row `float_denorm32_device_choice` (`ImageStore::note_float_module`).
    pub denorm32_left: bool,
    /// The module masks a partial last thread group (`Spec::partial_tail` honoured by the translation: it reads the partial-group push word). A launch
    /// with a partial last group runs only a program with it (`partial_tail_module_unmasked`).
    pub partial_tail: bool,
}

/// G487: the reasons a carrying command (a live call, or a `--run-all` replay) runs on inputs nothing proved: each word it read as the
/// arena holds it (`lax`: address and the name it would have been refused by) and each unproven read it took (`taints`: name, address,
/// the commands that may have written it), one reason per name. A `--run-all` replay also names its stand-ins (a word read as zero); a
/// live call never has one. The roots of a live call's words are asked for the first [`LIVE_LAX_ROOTS`] only: the reason is one per name,
/// and a blanket writer names the same roots for every word.
fn note_carried(
    unrun: &mut super::issue::seam::UnrunBook<'_>, run_all: bool, lax: Vec<(u64, &'static str)>,
    taints: &[(&'static str, u64, Vec<u64>)],
) {
    for (n, (addr, kind)) in lax.into_iter().enumerate() {
        let roots = if kind == refusal::UNRUN_WRITER_READ && (run_all || n < LIVE_LAX_ROOTS) {
            unrun.roots_or_unknown(GuestRange { base: addr, len: 4 })
        } else { Vec::new() };
        unrun.taint_note(kind, addr, &roots);
        if run_all && let Some(s) = super::issue::taint::stand_in_of_lax(kind) {
            unrun.taint_stand_in(super::issue::taint::StandIn { addr, ..s });
        }
    }
    for (name, addr, roots) in taints {
        unrun.taint_note(name, *addr, roots);
    }
}

/// How many words of a live call's carried words are asked for their roots (the reason is one per name; a blanket writer has the same
/// roots for every word).
const LIVE_LAX_ROOTS: usize = 16;

type LiveWordLog = std::cell::RefCell<Vec<(u64, &'static str)>>;

/// Extra readers opt in only for a live call. Giving a log to a replay reader would enable its stand-ins.
fn live_word_log<'a>(
    unrun: &super::issue::seam::UnrunBook<'_>, log: &'a LiveWordLog,
) -> Option<&'a LiveWordLog> {
    unrun.is_live().then_some(log)
}

/// What the lax store gives a dispatch the strict store has no program for (`--run-all` only, `ShaderStore::lax_compute`): the
/// program and slots as the strict store gives them, and the forms the program was translated with taken one stated way
/// (`direct/store/lax.rs`). The dispatch is tainted `stand_in:lax_<form>` for each.
#[derive(Clone, Debug)]
pub struct LaxProgram {
    pub program: CsProgram,
    pub slots: ComputeSlots,
    pub forms: Vec<&'static str>,
}

/// Contracts section 5, `ShaderStore::compute`. Lookup only: nothing compiles in a frame.
#[derive(Clone, Copy)]
pub(crate) enum ComputeLookup<'a> {
    Id,
    Header(&'a DispatchHeader),
    Specs(&'a DispatchSpecs, bool),
}

impl ComputeLookup<'_> {
    /// Call only for a strict selection and the analysis of that same game
    /// executable. The store must recognize the selected object and variant.
    #[allow(dead_code)] // Opt-in temporal observer wiring follows phase A.
    pub(crate) fn temporal_program(
        self, store: &dyn ComputeStore, id: ComputeId, selected: &CsProgram, plan: &Plan,
    ) -> Result<temporal::TaaProgram, &'static str> {
        let (header, specs) = match self {
            Self::Id => (None, None),
            Self::Header(header) => (Some(header), None),
            Self::Specs(specs, addresses) => (None, Some((specs, addresses))),
        };
        let shader = selected.object.shader;
        if shader == vk::ShaderEXT::null() {
            return Err("temporal_program_selection_unproved");
        }
        let store_key = store.selected_compute_store_key(&id, header, specs, shader)
            .ok_or("temporal_program_selection_unproved")?;
        temporal::TaaProgram::identify(id, store_key, plan)
    }
}

#[derive(Clone)]
pub(crate) struct ReplayTableShader {
    pub(crate) shader: vk::ShaderEXT,
    pub(crate) seal: rdna::seal::TableProbeSeal,
    pub(crate) sites: std::sync::Arc<[tr::TableLookupSite]>,
}

pub(crate) struct SelectedComputeReceipt {
    id: ComputeId,
    shader: vk::ShaderEXT,
    header: Option<DispatchHeader>,
    specs: Option<(Vec<Option<ResSpec>>, bool)>,
    substitute: Option<&'static str>,
}

impl SelectedComputeReceipt {
    fn form(&self) -> ComputeLookup<'_> {
        match (&self.specs, &self.header) {
            (Some((specs, addresses)), _) => ComputeLookup::Specs(specs, *addresses),
            (None, Some(header)) => ComputeLookup::Header(header),
            _ => ComputeLookup::Id,
        }
    }
}

pub trait ComputeStore: Send + Sync {
    fn compute(&self, id: &ComputeId) -> Result<CsProgram, &'static str>;

    /// Diagnostic identity of the selected in-memory object, verified against its handle.
    fn selected_compute_store_key(
        &self, _id: &ComputeId, _header: Option<&DispatchHeader>,
        _specs: Option<(&DispatchSpecs, bool)>, _shader: vk::ShaderEXT,
    ) -> Option<u64> {
        None
    }

    /// Request an ephemeral diagnostic form of the already selected store variant.
    fn what_if_table_shader(&self, _id: &ComputeId, _shader: vk::ShaderEXT, _code: &[rdna::Inst]) -> Result<crate::gpu::native_frame::compute::ReplayTableShader, &'static str> {
        Err("table_probe_stored_spec_unavailable")
    }

    /// `compute`, choosing among several stored programs of one id by the dispatch's own resource specs. The default
    /// ignores them. A store that holds one id under several resource specs overrides it: exactly one match, else a
    /// named refusal (`STORE_SPEC_UNMATCHED`, `STORE_SPEC_AMBIGUOUS`). `addresses`: a buffer's V# is written by a shader of
    /// the frame, so only the dyn_buffers variants (`ComputeObject::addresses`) can serve the dispatch; otherwise only the
    /// others can.
    fn compute_for(&self, id: &ComputeId, specs: &DispatchSpecs, addresses: bool) -> Result<CsProgram, &'static str> {
        let _ = (specs, addresses);
        self.compute(id)
    }

    /// `compute` for an id the store holds under more than one header (`STORE_HEADER_AMBIGUOUS`): the stored program whose RSRC2
    /// and thread counts are the dispatch's own (`DispatchHeader`). One compare per stored program of the id, only for an id that
    /// is ambiguous; no stored header equal is `STORE_HEADER_UNMATCHED`. The default ignores the header.
    fn compute_by_header(&self, id: &ComputeId, header: &DispatchHeader) -> Result<CsProgram, &'static str> {
        let _ = header;
        self.compute(id)
    }
}

/// The registers a dispatch carries that the registered object also holds: COMPUTE_PGM_RSRC2 and COMPUTE_NUM_THREAD_X/Y/Z (low 16
/// bits each). The consumer reads them from its own register file (`regs.get`), no memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DispatchHeader {
    pub rsrc2: u32,
    pub local: [u32; 3],
}

impl DispatchHeader {
    /// The header of a dispatch's registers, or \`PARTIAL_GROUP\` when a thread count has bits above 16 (a partial group).
    pub fn read(regs: &Regs) -> Result<Self, &'static str> {
        dispatch_seal::decode_store_header(&mut Evaluation::off(), regs)
    }
}

/// The resource specs a dispatch's own descriptors give, by the plan's resource index: `Some` for a buffer and an
/// image (by `buffer_spec` and `image_spec`, the rule the store builds its programs' resource facts by), `None` for
/// a global and a sampler, and for a resource whose descriptor words a shader of the frame wrote (the CPU cannot give
/// its spec: the stored variant's is taken, and the device checks the descriptor against it).
pub type DispatchSpecs = [Option<ResSpec>];

#[derive(Debug, PartialEq, Eq)]
pub enum WhatIfComputeInputError {
    Absent(&'static str),
    Refused(&'static str),
}

#[derive(Default)]
pub struct WhatIfComputeResources {
    pub specs: Vec<Option<ResSpec>>,
    pub needs_addresses: bool,
    /// Plain 2D images the native shader accesses through a one-layer array view.
    pub arrayed_2d: Vec<usize>,
}

/// The native store has no compute form yet (lane F, after g181 merges): every lookup misses.
pub struct NoComputeStore;

impl ComputeStore for NoComputeStore {
    fn compute(&self, _id: &ComputeId) -> Result<CsProgram, &'static str> {
        Err(refusal::STORE_MISS)
    }
}

/// A resolved resource, ready to bind (handles are the device's; `range` is the guest range a buffer
/// stands for, so a write can be declared to the memory contract).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Resolved {
    pub res: u32,
    pub kind: BindKind,
    pub handle: u64,
    pub offset: u64,
    pub size: u64,
    pub range: Option<GuestRange>,
}

/// Turns a program's binding into a device resource: buffers through the memory contract (lane M), images
/// through the image store (lane D). Reads the descriptor from the registers and guest memory; refuses by name.
pub trait ResourceResolver: Send {
    fn resolve(&mut self, at: &At, regs: &Regs, program: &CsProgram, b: &CsBinding) -> Result<Resolved, &'static str>;
}

/// Until lanes M and D land: nothing resolves.
pub struct Unresolved;

impl ResourceResolver for Unresolved {
    fn resolve(&mut self, _at: &At, _regs: &Regs, _program: &CsProgram, b: &CsBinding) -> Result<Resolved, &'static str> {
        Err(match b.kind {
            BindKind::Buffer => refusal::BUFFER_UNRESOLVED,
            BindKind::Image => refusal::IMAGE_UNRESOLVED,
            BindKind::Sampler => refusal::SAMPLER_UNRESOLVED,
            BindKind::ImageTable => refusal::IMAGE_TABLE,
        })
    }
}

/// Everything the recorder is given for one dispatch.
pub struct Recording<'a> {
    pub at: &'a At,
    pub program: &'a CsProgram,
    pub id: ComputeId,
    /// The user-data dwords (COMPUTE_USER_DATA_0 up to the program's count).
    pub user_data: &'a [u32],
    pub bindings: &'a [Resolved],
    /// Thread groups to run from `start` (USE_THREAD_DIMENSIONS already converted, the start already taken off the packet's end values).
    pub groups: [u32; 3],
    /// The first group (`vkCmdDispatchBase`'s base): COMPUTE_START_X/Y/Z, in groups, or 0 with FORCE_START_AT_000 (`direct_launch`).
    pub start: [u32; 3],
}

/// Lane S's side: records the dispatch into the queue's command buffer and returns the tick the queue
/// reaches when it is done (`Completion::mark`). The contracts name no record call, so this seam is the
/// one place the consumer meets S; the merge decides its final shape.
pub trait DispatchRecorder: Send {
    fn record(&mut self, r: &Recording<'_>) -> Result<Tick, &'static str>;
}

/// The consumer: one per reader. Checks run in this order, the first failure refuses the dispatch:
/// predication, store lookup, initiator bits, NUM_THREAD against the header, RSRC2 against the header,
/// user-SGPR count, Hi-Z (P2 to P5), group counts (indirect arguments by the memory contract), the other
/// resources, then recording.
pub struct ComputeConsumer {
    pub store: Arc<dyn ComputeStore>,
    pub mem: Box<dyn GuestMem>,
    pub completion: Arc<dyn Completion>,
    pub resolver: Box<dyn ResourceResolver>,
    pub recorder: Box<dyn DispatchRecorder>,
}

impl ComputeConsumer {
    /// The first group and the groups to run. A direct launch is `direct_launch` (this consumer has no device: no group-count limit); an
    /// indirect one reads the arguments, and a start offset cannot be launched by them (`INDIRECT_DISPATCH_START_OFFSET`).
    fn groups(&mut self, d: &DispatchPacket, regs: &Regs, local: [u32; 3]) -> Result<([u32; 3], [u32; 3]), Verdict> {
        let mut g = match (d.groups, d.indirect) {
            (Some(g), None) => {
                let l = direct_launch(g, start_of(regs), d.initiator, local, [u32::MAX; 3]).map_err(Verdict::Skip)?;
                return Ok((l.base, if l.past_end { [0; 3] } else { l.count }));
            }
            (None, Some(r)) => {
                // Arguments the GPU wrote are read only when their writer is complete.
                match self.mem.settled(r) {
                    Settle::Proven(_) => {}
                    Settle::Pending { q, tick } => {
                        if self.completion.complete_through(q) < tick.0 {
                            return Err(Verdict::Skip(refusal::DESC_GPU_WRITTEN_LOAD));
                        }
                    }
                    Settle::Unknown(n) => return Err(Verdict::Skip(n)),
                }
                let mut raw = [0u8; 12];
                self.mem.read(r, &mut raw).map_err(Verdict::Skip)?;
                let w = |i: usize| u32::from_le_bytes([raw[4 * i], raw[4 * i + 1], raw[4 * i + 2], raw[4 * i + 3]]);
                [w(0), w(1), w(2)]
            }
            // The reader builds exactly one of them.
            _ => return Err(Verdict::Skip(refusal::PACKET_SHORT)),
        };
        if d.initiator & INITIATOR_FORCE_START_AT_000 == 0 {
            indirect_start(start_of(regs)).map_err(Verdict::Skip)?;
        }
        if d.initiator & INITIATOR_USE_THREAD_DIMENSIONS != 0 {
            // The sizes are threads: groups are their quotient, rounded up.
            for k in 0..3 {
                g[k] = g[k].div_ceil(local[k].max(1));
            }
        }
        Ok(([0; 3], g))
    }
}

impl DispatchSink for ComputeConsumer {
    fn dispatch(&mut self, at: &At, d: &DispatchPacket, program: u64, regs: &Regs) -> Verdict {
        match self.run(at, d, program, regs) {
            Ok(()) => Verdict::Done,
            Err(v) => v,
        }
    }
}

impl ComputeConsumer {
    fn run(&mut self, at: &At, d: &DispatchPacket, program: u64, regs: &Regs) -> Result<(), Verdict> {
        if d.predicated {
            return Err(Verdict::Skip(refusal::PREDICATION_UNPROVEN));
        }
        let cs = NonZeroU64::new(program).ok_or(Verdict::Skip(refusal::PGM_EMPTY))?;
        let wave64 = d.initiator & INITIATOR_W32 == 0;
        let id = ComputeId { cs, spec: ComputeSpec { wave64 } };
        let prog = match self.store.compute(&id) {
            Ok(p) => p,
            // One id under several stored headers: the dispatch's own RSRC2 and thread counts choose.
            Err(refusal::STORE_HEADER_AMBIGUOUS) => {
                let header = DispatchHeader::read(regs).map_err(Verdict::Skip)?;
                self.store.compute_by_header(&id, &header).map_err(Verdict::Skip)?
            }
            Err(n) => return Err(Verdict::Skip(n)),
        };
        match initiator_refusal(d.initiator) {
            Some((n, Some(detail))) => return Err(Verdict::SkipDetail(n, detail)),
            Some((n, None)) => return Err(Verdict::Skip(n)),
            None => {}
        }
        // This consumer reads no program code: ORDERED_APPEND_* (no effect unless the program has an ordered-count instruction) is refused here.
        if d.initiator & INITIATOR_ORDERED_APPEND != 0 {
            return Err(Verdict::Skip(refusal::ORDERED_APPEND_PROGRAM_UNREAD));
        }
        // COMPUTE_SHADER_EN clear launches no waves.
        if shader_en_clear_noop(d.initiator) {
            return Ok(());
        }
        // The dispatch must run the object as the game created it: the old core masks the high half of
        // NUM_THREAD and takes RSRC2 from the registers; native refuses what differs (counted, not guessed).
        let mut local = [0u32; 3];
        for (k, l) in local.iter_mut().enumerate() {
            let w = regs.get(Space::Sh, REG_NUM_THREAD_X + k as u32);
            if w >> 16 != 0 {
                return Err(Verdict::Skip(refusal::PARTIAL_GROUP));
            }
            *l = w & 0xFFFF;
        }
        if partial_tg_en_without_counts(d.initiator, regs) {
            return Err(Verdict::Skip(refusal::PARTIAL_TG_EN_WITHOUT_COUNTS));
        }
        // This consumer (the M1 seam's, parked) builds no launch: a partial last group (`whole_launch`) stays refused here.
        if regs.tail.counts != [0; 3] || regs.tail.indirect_dims {
            return Err(Verdict::Skip(refusal::PARTIAL_GROUP));
        }
        if local != prog.object.local_size || !rsrc2_matches_header(regs.get(Space::Sh, REG_RSRC2), prog.rsrc2) {
            return Err(Verdict::Skip(refusal::REGS_DIFFER_HEADER));
        }
        if let Some((n, a)) = registers_refusal(regs, &prog, wave64) {
            return Err(Verdict::SkipDetail(n, a));
        }
        let user_sgprs = user_sgpr_count(prog.rsrc2);
        if user_sgprs > MAX_USER_SGPRS {
            return Err(Verdict::Skip(refusal::USER_SGPR_OVER_16));
        }
        // This consumer keeps no record of what wrote an image: nothing proves its contents, so a dispatch with an image
        // binding refuses before any argument or resource is read (the seam consumer's ledger is the proof).
        if prog.bindings.iter().any(|b| b.kind == BindKind::Image) {
            return Err(Verdict::Skip(hole::IMAGE_CONTENTS_UNPROVEN));
        }
        let (start, groups) = self.groups(d, regs, local)?;
        let mut resolved = Vec::with_capacity(prog.bindings.len());
        for b in &prog.bindings {
            resolved.push(self.resolver.resolve(at, regs, &prog, b).map_err(Verdict::Skip)?);
        }
        if groups.contains(&0) {
            // Nothing to run (the old core counts a no-op too; a DIM below START launches nothing).
            return Ok(());
        }
        let user_data: Vec<u32> = (0..user_sgprs).map(|i| regs.get(Space::Sh, REG_USER_DATA + i)).collect();
        let tick = self
            .recorder
            .record(&Recording { at, program: &prog, id, user_data: &user_data, bindings: &resolved, groups, start })
            .map_err(Verdict::Skip)?;
        // What the program wrote, declared to the memory contract at the tick the queue reaches.
        for (b, r) in prog.bindings.iter().zip(&resolved) {
            if b.writes {
                if let Some(range) = r.range {
                    self.mem.gpu_write(at.queue, tick, range);
                }
            }
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------------
// M1: the dispatch consumer on the seam (`issue::seam`)
// ---------------------------------------------------------------------------------------------
//
// `SeamCompute` is lane G of the M1 plan: at each dispatch of a saved frame it takes the program from the
// store (`ComputeStore`, unchanged), proves the program's words and descriptors from the arena, binds the
// storage images and buffers through the arena and the image store, and records the dispatch through the
// recorder. Nothing here runs a guess: a dispatch it cannot prove is skipped with a named hole (the verdict's
// name and the hole's name are the same, except where the hole carries a save kind or a store's own reason).
//
// What the store's `CsProgram` does not carry, the dispatch derives from the program itself:
// * the resource list is the analysis plan of the program's code (`rdna::analysis::analyze_opts` with the
//   header's user-SGPR count, as the store lowers it); `CsProgram::bindings` is checked against it;
// * the SGPR block (user data, resolved scalar loads, resource info, code address) is built as the old
//   core builds it (`shaders.rs` prepare, `exec.rs` bind) and bound as the uniform buffer the translation reads.
// What only the lowering knows (the descriptor binding of each resource and the specialization it was lowered
// with) comes through `ComputeSlotSource`, which lane F's store implements next to `ComputeStore`.

use super::issue::arena::RangeSet;
use super::issue::seam::{Arena, BufRef, Ctx, DispatchConsumer, Hole, ImageStore, Io, RangeMark, Surface, Unrun, Use, hole};
use crate::gpu::desc::{Tsharp, Vsharp};
use compare::SampleUses;
use rdna::analysis::{Plan, ResKind};
use rdna::translate::{self as tr, ImageDim, NumClass, ResSpec};

/// The layouts a dispatch's descriptors carry: the recorder's `image_use` moves an image to the layout of its
/// `Use` (`Read`: sampled, `Write`: storage).
pub const LAYOUT_READ: vk::ImageLayout = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
/// The layout a read of a depth or stencil image is in (`issue/barrier.rs` `layout_of`).
pub const LAYOUT_DEPTH_READ: vk::ImageLayout = vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL;
pub const LAYOUT_WRITE: vk::ImageLayout = vk::ImageLayout::GENERAL;

/// Match the recorder's image use, including depth or stencil reads.
fn sampled_descriptor_layout(surface: &Surface, written: bool) -> (vk::ImageLayout, Purpose) {
    let usage = if written { Use::Write } else { Use::Read };
    let layout = super::issue::barrier::layout_of(usage, surface.image_aspect);
    let purpose = match layout {
        LAYOUT_WRITE => Purpose::Sampled,
        LAYOUT_DEPTH_READ => Purpose::DepthRead,
        LAYOUT_READ => Purpose::SampledReadOnly,
        _ => unreachable!("compute image reads and writes use only the sampled or storage layouts"),
    };
    (layout, purpose)
}

/// An unknown writer taints this conservative window for hazard tracking.
pub const UNBOUNDED_MAX: u64 = 256 << 20;

/// Before a buffer reader of `r` (an indirect argument, a V#, a texel buffer, a pointer, an index or a vertex fetch): the guest-layout
/// bytes of every image whose newest copy meets `r` are put into the arena's device copy (`ImageStore::sync_to_arena`, recorded into the
/// open command buffer, so not inside a rendering instance). Nothing is recorded, and nothing costs more than one sorted lookup, when no
/// image meets `r` with newer bytes than the arena's. Err: the name the reader is refused by.
pub(super) fn serve_images_in(images: &mut dyn ImageStore, io: &mut super::issue::seam::Io<'_>, r: GuestRange) -> Result<(), &'static str> {
    if r.len == 0 || !images.guest_sync_owed(io.arena, r) {
        return Ok(());
    }
    images.sync_to_arena(io, r).map(|_| ())
}

/// [`serve_images_in`] for a reader that holds no borrow of the context: a carrying reader (`--run-all`, and a live call: G487) taints it by
/// the refusal instead and goes on with what the arena holds.
pub(super) fn serve_images(cx: &mut Ctx<'_>, r: GuestRange) -> Result<(), &'static str> {
    match serve_images_in(&mut *cx.images, &mut cx.io, r) {
        Err(n) if cx.unrun.carry() => {
            cx.unrun.taint_note(n, r.base, &[]);
            Ok(())
        }
        other => other,
    }
}

/// The span from the global base that contains every access of it.
pub(super) fn global_extent(res: &rdna::analysis::Resource) -> Option<u64> {
    res.proven_extent.map(u64::from)
}

/// Size of a validated V# in the layout the selected translation implements.
pub(super) fn buffer_range(v: &Vsharp, res: &rdna::analysis::Resource, addressed: bool, wave64: bool) -> Result<Option<u64>, &'static str> {
    buffer_range_watched(v, res, addressed, wave64, ())
}

pub(super) fn buffer_range_watched(v: &Vsharp, res: &rdna::analysis::Resource, addressed: bool, wave64: bool, watch: impl Watch) -> Result<Option<u64>, &'static str> {
    let check = if addressed { "descriptor.vsharp.byte_extent" } else { "descriptor.vsharp.swizzled_addressed" };
    super::issue::allwhy::what_if::wifrange::evaluate_range!(
        watch, "compute.rs::buffer_range", check, "the selected shader and actual buffer descriptor",
        buffer_range_ranges, v, res, addressed, wave64, watch)
}
#[inline(always)]
pub(in crate::gpu::native_frame) fn buffer_range_ranges<Q: rdna::seal::EvaluationPolicy>(
    v: &Vsharp, res: &rdna::analysis::Resource, addressed: bool, wave64: bool, watch: impl Watch,
    ranges: &mut Evaluation<'_, Q>,
) -> Result<Option<u64>, &'static str> {
    let result = decide_buffer_range(v, res, addressed, wave64, watch, &mut Evaluation::off(), ranges);
    adopt_swizzled_bytes(result, ranges)
}

#[inline(always)]
pub(super) fn buffer_range_evaluated<P: rdna::seal::EvaluationPolicy>(
    v: &Vsharp, res: &rdna::analysis::Resource, addressed: bool, wave64: bool, watch: impl Watch,
    evaluation: &mut Evaluation<'_, P>,
) -> Result<Option<u64>, &'static str> {
    let check = if addressed { "descriptor.vsharp.byte_extent" } else { "descriptor.vsharp.swizzled_addressed" };
    let result = watch.seal_range_call("compute.rs::buffer_range", check,
        "the selected shader and actual buffer descriptor", |context| {
            if let Some((batch, input)) = context {
                let mut ranges = super::issue::allwhy::what_if::wifrange::command_evaluation(batch, input);
                let result = decide_buffer_range(v, res, addressed, wave64, watch, evaluation, &mut ranges);
                adopt_swizzled_bytes(result, &mut ranges)
            } else {
                decide_buffer_range(v, res, addressed, wave64, watch, evaluation, &mut Evaluation::off())
            }
        });
    rdna::consume_decision!(P, evaluation, "wifcomp.vsharp.range.use", result)
}

#[inline(always)]
fn decide_buffer_range<P: rdna::seal::EvaluationPolicy, Q: rdna::seal::EvaluationPolicy>(
    v: &Vsharp, res: &rdna::analysis::Resource, addressed: bool, wave64: bool, watch: impl Watch,
    evaluation: &mut Evaluation<'_, P>, ranges: &mut Evaluation<'_, Q>,
) -> Result<Option<u64>, &'static str> {
    // (A scalar memory read does not read TYPE or the unlisted bits, ISA 7.2.1 "Other fields are ignored": it refuses nothing here, covdesc2v2.)
    if let Err(reason) = super::fmtbuf::v_sharp_fields_watched(v, watch) && !res.scalar {
        return rdna::decide!(P, evaluation, "wifcomp.vsharp.range.fields_refused", Err(reason));
    }
    let linear = !super::fmtbuf::swizzled(v);
    // A scalar memory read is linear whatever the layout bits say: "Buffer constant fields used: base_address, stride, num_records. Other
    // fields are ignored. Scalar memory read does not support swizzled buffers. Stride is used only for memory address bounds checking"
    // (RDNA2 ISA 7.2.1). A swizzled V# read by scalar loads binds `scalar_span`, the same bytes as a linear one.
    if watch.enabled() {
        if res.scalar {
            watch.exact(R::BufferScalar, true, Some(u64::from(v.raw[1])));
        }
        if !linear && !res.scalar {
            watch.under_predicate("compute.rs::buffer_range", || {
                watch.exact(R::BufferAddressed, addressed, None);
            });
        }
    }
    if res.scalar {
        return rdna::decide!(P, evaluation, "wifcomp.vsharp.range.linear_scalar",
            Ok(Some(super::ranges::scalar_span(v).len)));
    }
    if linear {
        return rdna::decide!(P, evaluation, "wifcomp.vsharp.range.linear_vector",
            Ok(super::ranges::linear_bytes_with(v, || super::ranges::vector_access_with(res, watch), watch)));
    }
    if watch.enabled() {
        watch.under_predicate("compute.rs::buffer_range", || {
            decisive_table_visit(watch, R::BufferAddressed, 0, "swizzled_buffer_has_device_address", addressed, None);
        });
    }
    if !swizzled_binding_addressed(addressed, ranges) {
        return rdna::decide!(P, evaluation, "wifcomp.vsharp.range.addressing_refused",
            Err(super::fmtbuf::refusal::SWIZZLED_ADDRESSING));
    }
    let result = super::fmtbuf::swizzled_bytes_evaluated(v, super::fmtbuf::SwzUse::of(res).reach,
        if wave64 { 64 } else { 32 }, ranges);
    if watch.enabled() {
        watch.under_predicate("compute.rs::buffer_range", || {
            watch.result(R::BufferRange, &result);
            decisive_table_visit(watch, R::BufferRange, 0, "swizzled_bytes_result", result.is_ok(), None);
            // AMD RDNA2 ISA Tables 33, 35 and 37, section 8.1.5. The native byte
            // extent for select 3 is the ISA's rule alone (the program's reach
            // proven inside it); swizzled_bytes is the production check.
            watch.record(R::BufferRange, 1, RangeOutcome::Relation {
                domain: "Table 37 stride[14],records[32],SWIZZLE_ENABLE,ADD_TID,OOB_SELECT[2],INDEX_STRIDE[2]; shader reach or absent; wave32/64",
                passes_if: "records == 0 || oob != 3 || (reach_present && isa_bound)",
            }, None, None);
        });
    }
    // (`swizzled_bytes` refuses only a V# whose TYPE or reserved bits make it no buffer's, which `v_sharp_fields_watched` has already refused at the
    // top: since covdesc2v2 an OOB_SELECT 3 access the reach does not prove is `Ok(None)`, bound by the shader's own end check, so the swizzled
    // bound has no refusal of its own and no `swizzled_refused` branch.)
    match result {
        Ok(bytes) => rdna::decide!(P, evaluation, "wifcomp.vsharp.range.swizzled_accepted", Ok(bytes)),
        Err(reason) => Err(reason),
    }
}

#[inline(always)]
fn swizzled_binding_addressed<P: rdna::seal::EvaluationPolicy>(
    addressed: bool, evaluation: &mut rdna::seal::Evaluation<'_, P>,
) -> bool {
    if addressed {
        rdna::decide!(P, evaluation, "range.swizzled_address.accept", true)
    } else {
        rdna::decide!(P, evaluation, "range.swizzled_address.refuse", false)
    }
}

#[inline(always)]
fn adopt_swizzled_bytes<P: rdna::seal::EvaluationPolicy>(
    result: Result<Option<u64>, &'static str>, evaluation: &mut rdna::seal::Evaluation<'_, P>,
) -> Result<Option<u64>, &'static str> {
    rdna::consume_decision!(P, evaluation, "descriptor.byte_extent.use", result)
}

#[inline(always)]
fn compute_empty_binding<P: rdna::seal::EvaluationPolicy>(storage: bool, supported: impl FnOnce() -> bool, evaluation: &mut rdna::seal::Evaluation<'_, P>) -> bool {
    if !storage || supported() {
        rdna::decide!(P, evaluation, "range.compute_place.null.accept", true)
    } else {
        rdna::decide!(P, evaluation, "range.compute_place.null.refuse", false)
    }
}

#[inline(always)]
fn compute_storage_length<P: rdna::seal::EvaluationPolicy>(storage: bool, len: u64, limit: impl FnOnce() -> u64, evaluation: &mut rdna::seal::Evaluation<'_, P>) -> bool {
    if !storage || len <= limit() {
        rdna::decide!(P, evaluation, "range.compute_place.storage_length.accept", true)
    } else {
        rdna::decide!(P, evaluation, "range.compute_place.storage_length.refuse", false)
    }
}

#[inline(always)]
fn compute_shader_length<P: rdna::seal::EvaluationPolicy>(len: u64, evaluation: &mut rdna::seal::Evaluation<'_, P>) -> bool {
    if u32::try_from(len).is_ok() {
        rdna::decide!(P, evaluation, "range.compute_place.shader_length.accept", true)
    } else {
        rdna::decide!(P, evaluation, "range.compute_place.shader_length.refuse", false)
    }
}

#[inline(always)]
fn compute_locate<P: rdna::seal::EvaluationPolicy>(
    arena: &dyn Arena, range: GuestRange, evaluation: &mut rdna::seal::Evaluation<'_, P>,
) -> Result<BufRef, &'static str> {
    match arena.locate_dispatch_buffer(range) {
        Ok(buf) => rdna::decide!(P, evaluation, "range.compute_place.arena.accept", Ok(buf)),
        Err(name) => rdna::decide!(P, evaluation, "range.compute_place.arena.refuse", Err(name)),
    }
}

fn buffer_range_with<const WHAT_IF: bool>(
    v: &Vsharp, res: &rdna::analysis::Resource, addressed: bool, wave64: bool,
    resource: u64, trace: &mut ShadowTrace<'_, WHAT_IF>,
) -> Result<Option<u64>, &'static str> {
    buffer_range_with_watch(v, res, addressed, wave64, resource, trace, ())
}

fn buffer_range_with_watch<const WHAT_IF: bool>(
    v: &Vsharp, res: &rdna::analysis::Resource, addressed: bool, wave64: bool,
    resource: u64, trace: &mut ShadowTrace<'_, WHAT_IF>, watch: impl Watch,
) -> Result<Option<u64>, &'static str> {
    let range = buffer_range_watched(v, res, addressed, wave64, watch);
    if WHAT_IF {
        let (taken, route, reason) = match range {
            Ok(_) => (true, "buffer_range_accepted", None),
            Err(reason) => (false, "buffer_range_refused", Some(reason)),
        };
        trace.native(ShadowCheck::BufferRange, resource, 0, ShadowOutcome::Selector { taken, route }, reason);
    }
    range
}

/// V# NUM_RECORDS is free, with its other words and the program held.
/// For a nonzero count only the swizzled select-3 route can change whether
/// the range predicate accepts. Its two upper-bound comparisons are
/// monotone in NUM_RECORDS (RDNA2 ISA 8.1.5, Mesa GFX10 buffer word 3).
/// Test zero separately and find the first accepted nonzero value through
/// the real range producer. The largest search performs 35 predicate calls.
pub(super) fn buffer_record_domain(v: &Vsharp, res: &rdna::analysis::Resource, addressed: bool, wave64: bool) -> ShadowDomain {
    let accepts = |count| {
        let mut words = v.raw;
        words[2] = count;
        buffer_range(&Vsharp::decode(&words), res, addressed, wave64).is_ok()
    };
    let zero = accepts(0);
    let first = if accepts(1) {
        Some(1)
    } else if accepts(u32::MAX) {
        let mut lo = 2;
        let mut hi = u32::MAX;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if accepts(mid) {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        Some(lo)
    } else {
        None
    };
    ShadowDomain::BufferRecords { zero, first }
}

/// The most ranges a consumer asks the walk to read back for one dispatch.
pub const MAX_ASKS: usize = 16;
/// The largest range one ask names: the 1 MiB window of the refused word.
pub const READ_BACK_MAX: u64 = 1 << 20;
/// The words of the SGPR block a uniform binding holds (`translate::SGPR_UBO_MAX_DWORDS`).
const SGPR_BLOCK_MAX: u32 = tr::SGPR_UBO_MAX_DWORDS;
// The per-frame ring the SGPR blocks are copied into (one block per dispatch, 256-byte aligned): `sgprring.rs`.
use super::sgprring::{SGPR_ALIGN, SGPR_RING_BYTES, SGPR_WINDOW_BYTES};
/// The loop watchdog's scratch buffer: one slot of `WATCHDOG_SLOT_BYTES` for each dispatch of a program with a loop
/// (the translation's record is `WATCHDOG_DWORDS` dwords at the start of its slot; the slot's offset is aligned to
/// what a storage-buffer offset may be, at most 256 bytes by the Vulkan limits).
#[cfg(feature = "loop-watchdog")]
pub const WATCHDOG_SLOTS: u64 = 1024;
#[cfg(any(test, feature = "loop-watchdog"))]
pub const WATCHDOG_SLOT_BYTES: u64 = 256;
#[cfg(feature = "loop-watchdog")]
const WATCHDOG_RANGE: u64 = tr::WATCHDOG_DWORDS as u64 * 4;
/// The hole a stopped loop is named by (its address: the program's, from the record).
#[cfg(any(test, feature = "loop-watchdog"))]
pub const LOOP_WATCHDOG_STOPPED: &str = "loop_watchdog_stopped";
/// The hole when the slots could not be read back.
#[cfg(any(test, feature = "loop-watchdog"))]
pub const LOOP_WATCHDOG_UNREAD: &str = "loop_watchdog_unread";

/// Where one resource of a stored program sits in its descriptor set, and what it was lowered with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResSlot {
    /// The plan's resource index (`CsBinding::res`).
    pub res: u32,
    pub binding: u32,
    /// The specialization the program was lowered with.
    pub spec: ResSpec,
    /// A binding the lowering made that a dispatch cannot fill (`image_alt`, `compare_sampler`, `storage_mips`).
    pub unsupported: Option<&'static str>,
    /// The binding is the per-mip array of a storage image (`BindingKind::StorageImageMips`): `MIP_VIEWS` storage views.
    pub mips: bool,
    /// A buffer read through its device address (the dyn_buffers variant): no descriptor, `binding` means nothing.
    pub address: bool,
}

/// What the lowering knows of a stored program's descriptor set, beyond `CsProgram`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ComputeSlots {
    /// The binding of the SGPR block (a uniform buffer).
    pub sgpr: u32,
    pub res: Vec<ResSlot>,
    /// The binding of the loop watchdog's scratch buffer, if the program has one (not one of the game's inputs).
    pub watchdog: Option<u32>,
    /// How many bindings the program's descriptor layout has (the SGPR block, the resources, the watchdog): a
    /// dispatch pushes exactly this many descriptors or refuses `binding_unfilled`.
    pub bindings: u32,
}

/// Lane F's side of the lookup: `slots` of the program `compute` returned for `id`.
pub trait ComputeSlotSource: Send + Sync {
    fn slots(&self, id: &ComputeId) -> Result<ComputeSlots, &'static str>;

    /// `slots` of the program `ComputeStore::compute_for` returned for `id` and `specs`. The default ignores them.
    fn slots_for(&self, id: &ComputeId, specs: &DispatchSpecs, addresses: bool) -> Result<ComputeSlots, &'static str> {
        let _ = (specs, addresses);
        self.slots(id)
    }

    /// `slots` of the program `ComputeStore::compute_by_header` returned for `id` and `header`. The default ignores the header.
    fn slots_by_header(&self, id: &ComputeId, header: &DispatchHeader) -> Result<ComputeSlots, &'static str> {
        let _ = header;
        self.slots(id)
    }
}

/// One descriptor of a dispatch's push set.
#[derive(Clone, Debug, PartialEq)]
pub enum Desc {
    Uniform { binding: u32, buffer: vk::Buffer, offset: u64, range: u64 },
    Storage { binding: u32, buffer: vk::Buffer, offset: u64, range: u64 },
    Sampled { binding: u32, view: vk::ImageView, layout: vk::ImageLayout },
    StorageImage { binding: u32, view: vk::ImageView },
    /// The sampled images of an image table, each in its layout; a view past the table's entries is null.
    SampledTable { binding: u32, views: [vk::ImageView; tr::IMAGE_TABLE_LEN as usize], layouts: [vk::ImageLayout; tr::IMAGE_TABLE_LEN as usize] },
    /// The storage views of a mip-selecting storage image, one per level from the T#'s base level.
    StorageMips { binding: u32, views: [vk::ImageView; tr::MIP_VIEWS as usize] },
    Sampler { binding: u32, sampler: vk::Sampler },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Launch {
    Direct([u32; 3]),
    /// `vkCmdDispatchBase`: the first group and the group count.
    Base { start: [u32; 3], count: [u32; 3] },
    /// A launch with a partial last thread group: the groups `start` to `start + count` as `Base`, with the thread counts of the last group of each
    /// axis in `partial` (0: that axis' last group is whole). Recorded as up to eight `vkCmdDispatchBase` (`tail_split`), the partial-group push word
    /// set for the sub-launches that hold last groups.
    Tail { start: [u32; 3], count: [u32; 3], partial: [u32; 3] },
    /// `vkCmdDispatchIndirect`, with the partial-group push word (`ring::PUSH_CS_PARTIAL`) pushed first when it is not 0 (covcomp3): an indirect launch with
    /// thread dimensions or PARTIAL_TG_EN counts is one launch whose last groups the module finds itself (`ring::CS_PARTIAL_BY_LAST_GROUP`, and
    /// `ring::CS_PARTIAL_FROM_BLOCK` for the counts the arguments job wrote), so the launch is not split.
    Indirect { buffer: vk::Buffer, offset: u64, word: u32 },
}

/// The sub-launches of a `Launch::Tail`: (first group, group count, partial-group push word) for each subset of the partial axes, the groups with
/// no last group first (word 0, the one `push_fixed` wrote). On each axis `k` with a count the last group is `start + count - 1`; a sub-launch holds
/// the last group on the axes of its subset and the other groups on the other partial axes, so the sub-launches partition the launch exactly, and
/// the word of one holds the counts of its subset's axes only (every group of it is a last group on those axes and a whole one on the rest).
/// Vulkan (`vkCmdDispatchBase`): "WorkgroupId values ranging from [baseGroup*, baseGroup* + groupCount*) in each component", so each sub-launch's
/// groups keep the ids they have in the whole launch; groups of one dispatch have no order the program can see (`WaveOrder::AnyValid`), so the split
/// changes no result. At most 8 entries; an empty sub-launch (a partial axis of one group has no other groups) is left out.
pub fn tail_split(start: [u32; 3], count: [u32; 3], partial: [u32; 3]) -> Vec<([u32; 3], [u32; 3], u32)> {
    let axes: Vec<usize> = (0..3).filter(|&k| partial[k] != 0).collect();
    let mut out = Vec::with_capacity(1 << axes.len());
    for subset in 0..(1u32 << axes.len()) {
        let (mut base, mut n, mut word) = (start, count, 0u32);
        for (bit, &k) in axes.iter().enumerate() {
            if subset >> bit & 1 != 0 {
                base[k] = start[k] + count[k] - 1;
                n[k] = 1;
                word |= partial[k] << (rc::CS_PARTIAL_BITS * k as u32);
            } else {
                n[k] = count[k] - 1;
            }
        }
        if !n.contains(&0) {
            out.push((base, n, word));
        }
    }
    out
}

/// The registers' partial counts of an indirect dispatch as the push word's fields (`ring::PUSH_CS_PARTIAL`: 10 bits an axis).
pub fn indirect_registers_word(tail: &PartialTail) -> u32 {
    tail.counts.iter().enumerate().fold(0, |w, (k, &c)| w | c << (rc::CS_PARTIAL_BITS * k as u32))
}

/// The push word of an indirect launch with a partial last group (covcomp3): PARTIAL_TG_EN counts apply in the launch's last group on each axis
/// (`ring::CS_PARTIAL_BY_LAST_GROUP`, a launch with a count of 0 on every axis has none: the word 0); thread dimensions give the counts on the device
/// (`ring::CS_PARTIAL_FROM_BLOCK`, with the last-group bit). A launch of whole groups: 0, which changes nothing.
pub fn indirect_tail_word(tail: &PartialTail) -> u32 {
    if tail.indirect_dims {
        rc::CS_PARTIAL_FROM_BLOCK | rc::CS_PARTIAL_BY_LAST_GROUP
    } else if tail.counts != [0; 3] {
        indirect_registers_word(tail) | rc::CS_PARTIAL_BY_LAST_GROUP
    } else {
        0
    }
}

/// The device side of a dispatch (a fake in the tests).
pub trait CsGpu {
    /// `minStorageBufferOffsetAlignment`, at least 4.
    fn storage_align(&self) -> u64;
    /// The largest storage-buffer range one binding may hold.
    fn max_range(&self) -> u64;
    fn null_storage(&self) -> bool { true }
    /// Where a dispatch of this lane stands to the LOD_STATS packet (`lodfeed`): None for the graphics queue's own stream (the packet is in
    /// its order); `Some((queue slot, the batch value the dispatch completes at))` for work that is ordered against the packet only by
    /// the game's own waits.
    fn lod_point(&self) -> Option<(usize, u64)> {
        None
    }
    /// The LOD feedback's device side for a dispatch of a program stored with it (`lodfeed::ComputeLod`): the feedback buffer's address (0:
    /// none) and whether the device offers the feedback to a compute stage. Asked only by a dispatch of such a program.
    fn lod_feed(&self) -> (u64, bool) {
        (super::lodfeed::feed_address(), super::lodfeed::compute_offered(crate::gpu::offer_modes::current()))
    }
    /// A taint of the interval the next LOD_STATS packet reports (`lodfeed::taint_at`), for the dispatch at `at` (`lod_point`).
    fn lod_note(&self, why: &'static str, at: Option<(usize, u64)>) {
        super::lodfeed::taint_at(why, at);
    }
    /// Called once per dispatch before anything of it is recorded (before the first command buffer use): a ring that must
    /// wait for earlier work to be done before it reuses a region does that here, since a wait must not sit between a
    /// command buffer being begun and used. `bytes` is the block's size. The default has nothing to do (a replay's ring
    /// starts over at each frame).
    fn reserve(&mut self, bytes: u64) -> Result<(), &'static str> {
        let _ = bytes;
        Ok(())
    }
    /// Copies `words` into the frame's SGPR ring, ordered before the next dispatch; the block's buffer and offset.
    fn upload(&mut self, cb: vk::CommandBuffer, words: &[u32]) -> Result<(vk::Buffer, u64), &'static str>;
    /// Binds the object, pushes the descriptors (a program whose layout is not a push layout gets a set of its own,
    /// allocated for the dispatch and written) and dispatches. Refused by name when no descriptor set can be had.
    fn dispatch(&mut self, cb: vk::CommandBuffer, object: &ComputeObject, descs: &[Desc], launch: Launch) -> Result<(), &'static str>;
    /// The loop watchdog's buffer, `WATCHDOG_SLOTS` slots of `WATCHDOG_SLOT_BYTES` (made at the first call).
    #[cfg(feature = "loop-watchdog")]
    fn watchdog(&mut self) -> Result<vk::Buffer, &'static str>;
    #[cfg(all(test, not(feature = "loop-watchdog")))]
    fn watchdog(&mut self) -> Result<vk::Buffer, &'static str> {
        Err("loop_watchdog_disabled")
    }
    /// A new frame: the ring starts over (the earlier frame is complete).
    fn reset(&mut self);
    /// Records the check of the descriptor words a command stands on that a shader of the frame wrote (`resolve.rs`), after
    /// `upload` copied the command's block (each job's `block`) and before the dispatch. Nothing by default.
    /// Ok(true): it recorded the batch's dispatch; Ok(false): it joined the open batch (or had no job), nothing recorded.
    #[allow(clippy::too_many_arguments)]
    fn resolve(&mut self, cb: vk::CommandBuffer, jobs: &[Job], stamp: super::resolve::Stamp, seq: u32, queue: u32, ring: u64, runs: &DeviceRuns, uses: bool) -> Result<bool, &'static str> {
        let _ = (cb, jobs, stamp, seq, queue, ring, runs, uses);
        Ok(false)
    }

    fn guard_dispatch_bindings(
        &mut self, _io: &mut Io<'_>, _cb: vk::CommandBuffer, _resolver: super::resource::Operation,
        _consumer: super::resource::Operation, _groups: [u32; 3], _inputs: &[super::resource::Input],
        _jobs: &[Job], _runs: &DeviceRuns, _ring: u64,
    ) -> Result<super::resolve::validation::GuardedWork, &'static str> {
        Err("gpu_lookup_validation_unavailable")
    }

    fn dispatch_guarded(
        &mut self, _cb: vk::CommandBuffer, _object: &ComputeObject, _guard: super::resolve::validation::GuardedWork,
    ) -> Result<(), &'static str> {
        Err("gpu_lookup_validation_unavailable")
    }

    fn resolve_pictures(&mut self, _cb: vk::CommandBuffer, _jobs: &[Job], _stamp: super::resolve::Stamp, _seq: u32, _queue: u32, _ring: u64, _runs: &DeviceRuns, _picture_ring: u64, _evidence: Option<super::resolve::PictureJobEvidence<'_>>) -> Result<bool, &'static str> {
        unreachable!("picture resolution requires the replay compute device")
    }
    fn resolve_table_probe(&mut self, _cb: vk::CommandBuffer, _jobs: &[Job], _stamp: super::resolve::Stamp, _seq: u32, _queue: u32, _ring: u64, _runs: &DeviceRuns, _uses: bool, _picture_ring: Option<u64>, _outputs: &[(usize, u64)], _marker: u64, _evidence: Option<super::resolve::PictureJobEvidence<'_>>) -> Result<(bool, Option<super::resolve::TexturePublication>), &'static str> {
        Err("table_probe_resolver_unavailable")
    }

    fn resolve_joins(&self, _cb: vk::CommandBuffer, _stamp: super::resolve::Stamp, _jobs: usize, _ring: u64, _runs: &DeviceRuns, _uses: bool) -> bool { false }

    fn push_table_probe(&mut self, _cb: vk::CommandBuffer, _object: &ComputeObject, _address: u64) {}
    /// Like `upload`, for a block the resolver kernel completes: in host-visible memory, written by the CPU before the submit and
    /// by the kernel when its batch's dispatch executes (possibly before this command's place in the stream: an update recorded
    /// in the stream would overwrite what the kernel wrote).
    fn upload_resolved(&mut self, cb: vk::CommandBuffer, words: &[u32]) -> Result<(vk::Buffer, u64), &'static str> {
        self.upload(cb, words)
    }

    fn upload_replay(
        &mut self, cb: vk::CommandBuffer, words: &[u32], resolved: bool,
        _: &mut Evaluation<'_, rdna::seal::On>,
    ) -> Result<(vk::Buffer, u64), &'static str> {
        if resolved { self.upload_resolved(cb, words) } else { self.upload(cb, words) }
    }
    /// The device address of `buffer` (a program that reads its buffers by address, `ComputeObject::addresses`).
    fn address_of(&mut self, buffer: vk::Buffer) -> Result<u64, &'static str> {
        let _ = buffer;
        Err(refusal::BUFFER_UNRESOLVED)
    }
    /// The device address of the zero page (4 KiB of zeros: what an access outside a range reads), made at the first call and zeroed in a
    /// submission of its own that has finished when this returns (`cb` takes no part: it may never be submitted).
    fn zero_page(&mut self, cb: vk::CommandBuffer) -> Result<u64, &'static str> {
        let _ = cb;
        Err(refusal::BUFFER_UNRESOLVED)
    }
    /// A bindless program (`ComputeObject::bindless`): binds the bindless table as set 0 of `cb`, once for each recording of it
    /// (`recording` is another number when the command buffer is begun again after a submit). Nothing by default.
    fn bind_table(&mut self, cb: vk::CommandBuffer, object: &ComputeObject, recording: u64) {
        let _ = (cb, object, recording);
    }
    /// A bindless program: the fixed push range's sequence number, the refusal ring's address, the address of its gate block (0: none) and the device address of the
    /// dispatch's SGPR block (`bindless::PUSH_RANGE`, the two stage bases stay 0). Nothing by default.
    fn push_fixed(&mut self, cb: vk::CommandBuffer, object: &ComputeObject, seq: u32, queue: u32, ring: u64, gate: u64, sgpr: u64) {
        let _ = (cb, object, seq, queue, ring, gate, sgpr);
    }
    /// The slot of a sampled view in `layout` in the bindless table's array `binding` (made at the first request; a later
    /// request of the view is no descriptor write), and of a storage view and a sampler; `key` is the C4 entry of the
    /// CPU's decode of the descriptor words.
    fn slot_sampled(&mut self, view: vk::ImageView, layout: vk::ImageLayout, binding: u32, key: super::bindless::Key) -> Result<super::bindless::Slot, &'static str> {
        let _ = (view, layout, binding, key);
        Err(super::bindless::UNAVAILABLE)
    }
    /// A private read-only copy must never replace the GPU resolver's ordinary T# entry.
    fn slot_snapshot(&mut self, _view: vk::ImageView, _layout: vk::ImageLayout, _binding: u32) -> Result<super::bindless::Slot, &'static str> {
        Err(super::bindless::UNAVAILABLE)
    }
    fn slot_storage(&mut self, view: vk::ImageView, binding: u32, key: super::bindless::Key) -> Result<super::bindless::Slot, &'static str> {
        let _ = (view, binding, key);
        Err(super::bindless::UNAVAILABLE)
    }
    fn slot_sampler(&mut self, sampler: vk::Sampler, key: super::bindless::Key) -> Result<super::bindless::Slot, &'static str> {
        let _ = (sampler, key);
        Err(super::bindless::UNAVAILABLE)
    }
    /// The slot of a texel buffer view of `range` bytes at `offset` of `buffer` in `format` in the table's array `binding`.
    fn slot_texel(&mut self, buffer: vk::Buffer, offset: u64, range: u64, format: vk::Format, binding: u32) -> Result<super::bindless::Slot, &'static str> {
        let _ = (buffer, offset, range, format, binding);
        Err(super::bindless::UNAVAILABLE)
    }

    fn slot_texel_replay(
        &mut self, buffer: vk::Buffer, offset: u64, range: u64, format: vk::Format, binding: u32,
        _: &mut rdna::seal::Evaluation<'_, rdna::seal::On>,
    ) -> Result<super::bindless::Slot, &'static str> {
        self.slot_texel(buffer, offset, range, format, binding)
    }
    /// Report for replay diagnostics. Test devices can provide their own.
    fn sgpr_offer(&self) -> Option<&crate::gpu::offer::Offer> {
        None
    }
    /// The device limits the texel buffer view checks read (`fmtbuf`), and the buffer features of a format.
    fn fmt_limits(&self) -> super::fmtbuf::Limits {
        super::fmtbuf::Limits::GUARANTEED
    }
    fn buffer_format_supports(&self, format: vk::Format, features: vk::FormatFeatureFlags) -> bool {
        let _ = (format, features);
        false
    }
    /// A place for `bytes` of indirect arguments in the frame's ring (`Resolver::args_alloc`): (buffer, offset, device address).
    fn args_alloc(&mut self, _bytes: u64) -> Result<(vk::Buffer, u64, u64), &'static str> {
        Err(super::resolve::refusal::RESOLVER_UNAVAILABLE)
    }
    fn args_alloc_readback(&mut self, bytes: u64) -> Result<(vk::Buffer, u64, u64), &'static str> {
        self.args_alloc(bytes)
    }
    /// `maxComputeWorkGroupCount`: the most groups one dispatch may launch in each dimension. A stand-in device without a
    /// limit says so (no limit).
    fn max_group_count(&self) -> [u32; 3] {
        [u32::MAX; 3]
    }
    /// The lane's ring of staged CPU bytes (`Resolver::staging`), for an upload into an engine-owned copy (`upload_scope`). None: a
    /// lane with no device ring (a stand-in).
    fn staging_ring(&mut self) -> Option<&mut super::resolve::StagingRing> {
        None
    }
    /// What the queue says about a CPU upload: whether a CP effect of any queue is still to be written over a range, and whether the
    /// device wrote the game's own window in place (`UploadGate`). None: a lane that cannot say (a replay lane has no queue), so no
    /// upload is made and the read keeps its refusal.
    fn upload_gate(&self) -> Option<UploadGate> {
        None
    }
    /// Runs `f` with the uploader of the command buffer `cb` (the one being recorded: `StagedCopy`): the CPU bytes of a read that the
    /// device sees through an engine-owned copy are staged and copied before the read is recorded. Returns whether `f` ran: false
    /// when the lane has no ring or no gate, and the caller then takes the pin with no upload (the old refusal).
    /// Cost: nothing but the two answers above; the caller asks only after a pin was refused.
    fn upload_scope(&mut self, cb: vk::CommandBuffer, f: &mut dyn FnMut(&mut dyn super::resolve::RunUploader)) -> bool {
        let Some(gate) = self.upload_gate() else { return false };
        let Some(ring) = self.staging_ring() else { return false };
        let mut up = super::resolve::StagedCopy { cb, cp_pending: &*gate.cp_pending, in_place: &gate.in_place, ring };
        f(&mut up);
        true
    }
}

/// A pin refused with `refused` is taken once more with the uploader of the lane when the lane has one (`CsGpu::upload_scope`): `staged`
/// runs `resolve::pin_buffer_input_with` / `pin_copy_source_with`, which upload the CPU's bytes only where the refusal is the three names
/// memory can answer and every guard holds, and answers the original refusal otherwise. A lane with no uploader answers `refused`.
fn stage_after_refusal<T>(
    refused: &'static str,
    scope: impl FnOnce(&mut dyn FnMut(&mut dyn super::resolve::RunUploader)) -> bool,
    staged: impl FnOnce(&mut dyn super::resolve::RunUploader) -> Result<T, &'static str>,
) -> Result<T, &'static str> {
    let (mut staged, mut out) = (Some(staged), None);
    scope(&mut |up| {
        if let Some(staged) = staged.take() {
            out = Some(staged(up));
        }
    });
    out.unwrap_or(Err(refused))
}

/// The queue's side of an upload of CPU bytes (`CsGpu::upload_gate`). Both answers are read with no history lock held.
#[derive(Clone)]
pub struct UploadGate {
    /// A CP effect (a RELEASE_MEM label, a stamp, a deferred word) of any queue is still to be written over `start..end` and the read
    /// being recorded is not ordered after it (`Spine::gpu_read_hits_cp_effect` for the recording slot).
    pub cp_pending: Arc<dyn Fn(u64, u64) -> bool + Send + Sync>,
    /// The device wrote the game's own window in place, so memory holds a finished write (`RecordedWrite::host_destination`).
    pub in_place: fn(&super::resource::RecordedWrite) -> bool,
}

fn class_of(kind: rdna::format::Num) -> NumClass {
    match kind {
        rdna::format::Num::Uint => NumClass::Uint,
        rdna::format::Num::Sint => NumClass::Sint,
        _ => NumClass::Float,
    }
}

/// The historical class contract used by the old C2W path.
pub fn num_class(format: u16) -> NumClass {
    super::images::format_table::guest(format).map_or(NumClass::Float, |row| class_of(row.num))
}

/// The shader number class of a T# with an admitted image encoding.
pub(super) fn image_num_class(format: u16) -> Result<NumClass, &'static str> {
    super::images::vkformat::kind(format).map(class_of)
}

/// The spec of a buffer resource: the one rule the store builds a program's resource facts by and this consumer
/// checks a dispatch against. A raw buffer (the program does not read its format) gives (0, 0), a formatted one is converted by
/// the card's own units (`FORMAT_NATIVE`, `rdna::translate::fmtplan`: a texel buffer view the dispatch gives the V#'s format).
/// One spec for every V# of a program (no variants), and no shader decodes a format or a swizzle.
pub fn buffer_spec(formatted: bool, _v: &Vsharp) -> ResSpec {
    buffer_spec_of_form(formatted)
}

#[inline]
pub(super) fn buffer_spec_of_form(formatted: bool) -> ResSpec {
    if formatted {
        ResSpec::Buffer { format: rdna::translate::FORMAT_NATIVE, dst_sel: 0 }
    } else {
        ResSpec::Buffer { format: 0, dst_sel: 0 }
    }
}

#[inline]
fn plain_sgpr_block_fits(dwords: u32) -> bool {
    dispatch_seal::plain_sgpr_block_fits(&mut Evaluation::off(), dwords)
}

#[inline]
pub(super) fn sgpr_block_fits<const WHAT_IF: bool>(
    plan: &Plan, bindless: bool, trace: &mut ShadowTrace<'_, WHAT_IF>,
) -> bool {
    let dwords = tr::sgpr_data_dwords(plan);
    let fits = plain_sgpr_block_fits(dwords);
    if WHAT_IF {
        let outcome = if bindless { ShadowOutcome::NotApplicable("bindless_program") } else { ShadowOutcome::Exact(fits) };
        trace.native(ShadowCheck::SgprBlock, u64::from(dwords), 0, outcome, Some(refusal::SGPR_BLOCK_TOO_LARGE));
    }
    fits
}

#[inline]
fn storage_mips_write_only(res: &rdna::analysis::Resource) -> bool {
    dispatch_seal::storage_mips_write_only(&mut Evaluation::off(), res)
}

#[inline]
fn storage_mips_span_fits(t: &Tsharp) -> bool {
    // RDNA2 ISA Table 45 defines BASE_LEVEL and LAST_LEVEL in the T#.
    // The translation has MIP_VIEWS per-level storage image bindings.
    dispatch_seal::storage_mips_span_fits(&mut Evaluation::off(), t)
}

/// AMD RDNA2 ISA Â§8.2.6, Table 45, "Image Resource Definition". The
/// replay and dispatch lookup read the same descriptor before specializing
/// its TYPE and format. A device-owned word cannot prove a CPU spec.
#[inline]
fn dispatch_descriptor<const OBSERVE: bool>(
    guest: &super::guest::GuestReader<'_, OBSERVE>,
    resource: &rdna::analysis::Resource,
    user: &[u32],
    code_base: u64,
) -> Result<Option<[u32; 8]>, Why> {
    let mut words = [0; 8];
    let mut gpu = false;
    for (word, prov) in words.iter_mut().zip(&resource.dwords) {
        match guest.chain_prov(prov, user, code_base)? {
            Val::Known(value) => *word = value,
            Val::Gpu(_) => gpu = true,
        }
    }
    Ok((!gpu).then_some(words))
}

type DescriptorWords = ([u32; 8], Vec<Src>, bool);

// Only name a word location we can recover from the dispatch itself. Never walk a pointer through guest memory for a log.
fn spec_word_location(source: &rdna::analysis::Prov, user: &[u32], code_base: u64) -> Option<u64> {
    use rdna::analysis::{Prov, Ptr};
    let Prov::Mem(ptr, offset) = source else { return None };
    let raw = match ptr {
        Ptr::User(i) => u64::from(*user.get(*i as usize)?) | (u64::from(*user.get(*i as usize + 1)?) << 32),
        Ptr::Pc(pc) => code_base.checked_add(*pc)?,
        Ptr::Mem(..) | Ptr::Buffer(..) => return None,
    };
    rdna::kernels::pointer_decode(raw)?.0.checked_add(u64::from(*offset))
}

#[cfg(test)]
#[test]
fn spec_word_location_never_follows_memory_or_invents_a_descriptor_address() {
    use rdna::analysis::{Prov, Ptr};
    let source = Prov::Mem(Ptr::User(1), 32);
    assert_eq!(spec_word_location(&source, &[0, 0x1000, 1], 0), Some(0x100001020));
    assert_eq!(spec_word_location(&source, &[0, 0x1000], 0), None);
    assert_eq!(spec_word_location(&Prov::Mem(Ptr::Pc(16), 4), &[], 0x800), Some(0x814));
    assert_eq!(spec_word_location(&Prov::Mem(Ptr::Mem(Box::new(Ptr::User(0)), 8), 4), &[0x1000, 0], 0), None);
    assert_eq!(spec_word_location(&Prov::User(0), &[0x1000], 0), None);
}

/// A binding refused with the bare SPEC_DIFFERS hole. The address names a resource base or a device chain.
/// Use only the already resolved words. Never print placeholders for device words.
#[cold]
#[allow(clippy::too_many_arguments)]
fn spec_refusal(
    at: &At, program: u64, code_base: u64, analysed: &Analysed, slot: &ResSlot, user: &[u32],
    raw: Option<&[u32; 8]>, base: u64, check: &'static str, actual: ResSpec, bound: Option<[u32; 8]>,
) -> Why {
    use std::sync::{OnceLock, atomic::{AtomicUsize, Ordering::Relaxed}};
    static ENABLED: OnceLock<bool> = OnceLock::new();
    static LINES: AtomicUsize = AtomicUsize::new(0);
    if *ENABLED.get_or_init(|| std::env::var("DS_LIVE_WRITER_PROBE").as_deref() == Ok("1"))
        && LINES.load(Relaxed) < 64 && LINES.fetch_add(1, Relaxed) < 64
    {
        let i = slot.res as usize;
        let res = &analysed.plan.resources[i];
        let first_pc = analysed.plan.inst_res.iter().filter_map(|(&pc, &(r, _))| (r == i).then_some(pc)).min();
        let word0 = res.dwords.first().and_then(|p| spec_word_location(p, user, code_base));
        crate::info!(
            "NFRAME LIVE compute_spec q{} #{} packet={:#x} program={program:016x} code_base={code_base:#x} first_pc={first_pc:x?} resource={i} binding={} check={check} addr={base:#x} stored={:?} actual={actual:?} mimg={:?} word0_addr={word0:x?} origin={:?} raw={raw:08x?} bound={bound:08x?}",
            at.queue, at.seq, at.packet, slot.binding, slot.spec, analysed.mimg.get(&i), res.dwords
        );
    }
    Why::at(refusal::SPEC_DIFFERS, base)
}

#[inline]
fn read_compute_binding<const WHAT_IF: bool>(
    guest: &super::guest::GuestReader<'_, false, impl Watch>, sources: &[rdna::analysis::Prov], user: &[u32], code_base: u64,
    trace: &mut ShadowTrace<'_, WHAT_IF>, version: u64, watch: impl Watch,
) -> Result<DescriptorWords, Why> {
    let mut words = [0u32; 8];
    let mut device_sources = Vec::new();
    let mut device_reads = false;
    for (word, source) in words.iter_mut().zip(sources) {
        let value = super::issue::allwhy::what_if::wifrange::evaluate_range!(
            watch, "compute/survey.rs::survey_resources", "binding.resource.word",
            "resource provenance and recorded user data at the original dword",
            resource_word_evaluated,
            || compute_decision!(trace, version, DESCRIPTOR_WORD, read_descriptor_word(guest, source, user, code_base)))?;
        if let Val::Known(value) = value {
            *word = value;
        }
        device_reads |= matches!(value, Val::Gpu(_));
        device_sources.push(value.src());
    }
    Ok((words, device_sources, device_reads))
}

/// Only the proof of a user word can supply a descriptor operand. Follow
/// the same provenance tree as GuestReader, including both pointer halves.
fn descriptor_user_proved(prov: &rdna::analysis::Prov, mask: u32) -> bool {
    use rdna::analysis::{Prov, Ptr};
    fn ptr_proved(ptr: &Ptr, mask: u32) -> bool {
        match ptr {
            Ptr::User(i) => mask.checked_shr(u32::from(*i)).is_some_and(|bits| bits & 3 == 3),
            Ptr::Mem(ptr, _) => ptr_proved(ptr, mask),
            Ptr::Buffer(desc, _) => desc.iter().all(|prov| descriptor_user_proved(prov, mask)),
            Ptr::Pc(_) => true,
        }
    }
    match prov {
        Prov::User(i) => mask.checked_shr(u32::from(*i)).is_some_and(|bits| bits & 1 == 1),
        Prov::Mem(ptr, _) | Prov::PtrLo(ptr, _) | Prov::PtrHi(ptr, _) => ptr_proved(ptr, mask),
        Prov::Unknown | Prov::Const(_) | Prov::Table(..) => true,
    }
}

/// The spec of an image resource, by the same single rule: the dimension of the T#'s TYPE (`ImageDim::from_type`,
/// never the run-time `D3OrD2` pair or a dimension the instructions name), the number class of its format, not a
/// depth view. A TYPE that names no dimension refuses `image_type_unknown`.
pub fn image_spec(t: &Tsharp) -> Result<ResSpec, &'static str> {
    let dim = ImageDim::from_type(t.ty, t.depth).ok_or(refusal::IMAGE_TYPE_UNKNOWN)?;
    Ok(ResSpec::Image { dim, class: image_num_class(t.format)?, depth: false })
}

/// The same T# compatibility check for dispatch preparation and replay's row report.
#[inline]
pub(super) fn table_entry_spec(t: &Tsharp, desired: ResSpec, watch: impl Watch) -> Result<(), &'static str> {
    super::issue::allwhy::what_if::wifrange::evaluate_range!(
        watch, "compute.rs::read_table", "table.read.row_spec", "the decoded table row and selected stored spec",
        table_entry_spec_evaluated, t, desired, watch)
}

#[inline(always)]
pub(super) fn table_entry_spec_evaluated<P: rdna::seal::EvaluationPolicy>(
    t: &Tsharp, desired: ResSpec, watch: impl Watch, evaluation: &mut rdna::seal::Evaluation<'_, P>,
) -> Result<(), &'static str> {
    let result = decide_table_entry_spec(t, desired, evaluation);
    decisive_table_visit(watch, R::TableRowSpec, 0, "table_row_matches_stored_image_spec", result.is_ok(), Some(u64::from(t.format)));
    rdna::consume_decision!(P, evaluation, "range.table_entry_spec.use", result)
}

#[inline(always)]
fn decide_table_entry_spec<P: rdna::seal::EvaluationPolicy>(
    t: &Tsharp, desired: ResSpec, evaluation: &mut rdna::seal::Evaluation<'_, P>,
) -> Result<(), &'static str> {
    let have = image_spec(t)?;
    if spec_fits(desired, have) {
        rdna::decide!(P, evaluation, "range.table_entry_spec.accept", Ok(()))
    } else {
        rdna::decide!(P, evaluation, "range.table_entry_spec.refuse", Err(refusal::SPEC_DIFFERS))
    }
}

/// The spec of an image table resource: the dimension and number class of its first usable entry (the rule the store
/// builds a table's one view kind by, and this consumer checks every entry's T# against: `image_spec` of the entry).
/// None when no entry is usable.
pub fn table_spec(entries: &[Option<Tsharp>]) -> Option<ResSpec> {
    let t = entries.iter().flatten().next()?;
    Some(ResSpec::Image { dim: ImageDim::from_type(t.ty, t.depth)?, class: image_num_class(t.format).ok()?, depth: false })
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ReplayResourceSpec {
    Known(ResSpec),
    Missing(&'static str),
    Refused(&'static str),
    // The native descriptor walk proved the sources. WhatIf takes their
    // command-time value before the canonical dispatch can overwrite them.
    Device(Vec<ReplayImageSources>),
    Captured(Vec<CapturedImageWords>),
    Unavailable(&'static str),
    EmptyTable,
}

pub type ReplayImageSources = [Result<Src, &'static str>; 8];
pub type CapturedImageWords = [Result<u32, &'static str>; 8];

fn replay_resource_specs(
    guest: &super::guest::GuestReader<'_, true>, plan: &Plan, user: &[u32], known: u32, code_base: u64,
) -> Vec<ReplayResourceSpec> {
    use ReplayResourceSpec::{Device, Known, Missing, Refused};
    use std::borrow::Cow;

    // A missing SGPR cannot contribute a table's source or an independent
    // V# that bounds it. Keep the other captured descriptors available.
    let missing: Vec<_> = plan.resources.iter().map(|r| {
        matches!(r.kind, ResKind::Buffer | ResKind::Image | ResKind::ImageTable)
            && !r.dwords.iter().all(|p| descriptor_user_proved(p, known))
    }).collect();
    let mut readable = Cow::Borrowed(plan);
    if missing.iter().any(|&m| m) && plan.resources.iter().any(|r| r.kind == ResKind::ImageTable) {
        for (resource, &missing) in readable.to_mut().resources.iter_mut().zip(&missing) {
            if missing {
                resource.dwords.fill(rdna::analysis::Prov::Unknown);
            }
        }
    }
    let bindings = super::ranges::RecordedBindings::new(&readable);
    plan.resources.iter().enumerate().map(|(i, res)| match res.kind {
        // No descriptor bits enter these shader specializations. Binding
        // validity and the concrete V# format remain dispatch checks.
        ResKind::Buffer => Known(buffer_spec_of_form(res.formatted)),
        ResKind::Global => Known(ResSpec::Global),
        ResKind::Sampler => Known(ResSpec::Sampler),
        ResKind::Image => {
            if res.dwords.len() != 8 {
                return Missing("compute_image_descriptor_extent_unproved");
            }
            let sources = std::array::from_fn(|word| {
                let prov = &res.dwords[word];
                if !descriptor_user_proved(prov, known) {
                    return Err("compute_descriptor_user_sgpr_unproved");
                }
                guest.chain_prov(prov, user, code_base).map(|v| v.src()).map_err(|why| why.verdict)
            });
            replay_image_words(&sources)
                .map_or_else(|| Device(vec![sources]), |words| {
                    image_spec(&Tsharp::decode(&words)).map_or_else(Refused, Known)
                })
        }
        ResKind::ImageTable => {
            if missing[i] {
                return Missing("compute_descriptor_user_sgpr_unproved");
            }
            let source = prove_table_source::<true, ()>(guest, &readable, i, &bindings, user, code_base);
            let source = match source {
                Ok(source) => source,
                Err(why) => return Missing(why.verdict),
            };
            replay_table(guest, &source)
        }
    }).collect()
}

fn replay_table(guest: &super::guest::GuestReader<'_, true>, source: &TableSource) -> ReplayResourceSpec {
    use ReplayResourceSpec::{Device, EmptyTable, Known, Unavailable};
    if let Err(reason) = super::bindless::table_gate(source.entries) {
        return Unavailable(reason);
    }
    let limit = super::issue::allwhy::what_if::shader_probe::MAX_DESCRIPTOR_ROWS;
    let mut prefix = Vec::new();
    let mut device_rows = 0;
    for k in 0..source.entries {
        // An indirect address requires the device for every word. Beyond
        // the budget all remaining entries have the same unread domain.
        if matches!(&source.addr, Addr::Gpu(_)) && device_rows == limit {
            prefix.push(std::array::from_fn(|_| Err("descriptor_snapshot_table_budget")));
            break;
        }
        let mut words = std::array::from_fn(|j| {
            source.entry_word_source(guest, k, j as u64).map_err(|why| why.verdict)
        });
        if words.iter().any(|word| matches!(word, Ok(Src::Chain(_)))) {
            if device_rows == limit {
                for word in &mut words {
                    if matches!(word, Ok(Src::Chain(_))) {
                        *word = Err("descriptor_snapshot_table_budget");
                    }
                }
            } else {
                device_rows += 1;
            }
        }
        let Some(known) = replay_image_words(&words) else {
            prefix.push(words);
            continue;
        };
        match replay_table_entry(known) {
            Ok(Some(spec)) if prefix.is_empty() => return Known(spec),
            Ok(Some(_)) => {
                // Whatever earlier candidates contain, the first usable
                // entry lies in this prefix.
                prefix.push(words);
                return Device(prefix);
            }
            Ok(None) => {}
            Err(_) => prefix.push(words),
        }
    }
    if prefix.is_empty() { EmptyTable } else { Device(prefix) }
}

fn replay_image_words(sources: &ReplayImageSources) -> Option<[u32; 8]> {
    let mut words = [0; 8];
    for (word, source) in words.iter_mut().zip(sources) {
        let Ok(Src::Known(value)) = source else { return None };
        *word = *value;
    }
    Some(words)
}

/// A fully observed table selects the first usable T#, by the same checks
/// read_table uses in the CPU path. Earlier unobserved entries cannot be
/// skipped in favor of later entries.
pub(super) fn replay_table_entry(words: [u32; 8]) -> Result<Option<ResSpec>, &'static str> {
    let t = Tsharp::decode(&words);
    if replay_table_usable(&t)? {
        return image_spec(&t).map(Some);
    }
    Ok(None)
}

fn replay_table_usable(t: &Tsharp) -> Result<bool, &'static str> {
    Ok(t.base != 0 && match super::images::vkformat::observe_resolve(t.format) {
        Ok(Some(_)) => true,
        Ok(None) => return Err("unknown:image_table_format:device_offer"),
        Err(_) => false,
    } && ImageDim::from_type(t.ty, t.depth).is_some())
}

/// A table specialization proved by every resolved T# (RDNA2 ISA Table
/// 45). The store capture and the replay observation use the same rule.
pub(crate) fn common_table_spec(entries: &[Option<Tsharp>]) -> Result<ResSpec, &'static str> {
    let mut entries = entries.iter().flatten();
    let spec = image_spec(entries.next().ok_or("image_table_no_entry")?)?;
    for entry in entries {
        if image_spec(entry)? != spec {
            return Err("image_table_specs_differ");
        }
    }
    Ok(spec)
}

#[inline(always)]
fn decide_range_plan<Q: rdna::seal::EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, Q>, plan: impl FnOnce() -> Result<Arc<Analysed>, Why>,
) -> Result<Arc<Analysed>, Why> {
    match plan() {
            Ok(plan) => rdna::decide!(Q, evaluation, "range.compute_plan.accept", Ok(plan)),
            Err(reason) => rdna::decide!(Q, evaluation, "range.compute_plan.refuse", Err(reason)),
        }
}

#[inline(always)]
fn adopt_range_plan<Q: rdna::seal::EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, Q>, plan: impl FnOnce() -> Result<Arc<Analysed>, Why>,
) -> Result<Arc<Analysed>, Why> {
    let plan = decide_range_plan(evaluation, plan);
    rdna::consume_decision!(Q, evaluation, "range.compute_plan.use", plan)
}

#[inline(always)]
pub(super) fn resource_slot_evaluated<'a, P: rdna::seal::EvaluationPolicy>(
    slots: &'a ComputeSlots, index: usize, evaluation: &mut rdna::seal::Evaluation<'_, P>,
) -> Option<&'a ResSlot> {
    adopt_resource_slot(|| slots.res.iter().find(|slot| slot.res as usize == index), evaluation)
}

#[inline(always)]
fn adopt_resource_slot<'a, P: rdna::seal::EvaluationPolicy>(
    find: impl FnOnce() -> Option<&'a ResSlot>, evaluation: &mut Evaluation<'_, P>,
) -> Option<&'a ResSlot> {
    let slot = decide_resource_slot(find, evaluation);
    rdna::consume_decision!(P, evaluation, "range.compute_slot.use", slot)
}

#[inline(always)]
fn decide_resource_slot<'a, P: rdna::seal::EvaluationPolicy>(
    find: impl FnOnce() -> Option<&'a ResSlot>, evaluation: &mut Evaluation<'_, P>,
) -> Option<&'a ResSlot> {
    match find() {
        Some(slot) => rdna::decide!(P, evaluation, "range.compute_slot.accept", Some(slot)),
        None => rdna::decide!(P, evaluation, "range.compute_slot.refuse", None),
    }
}

#[inline(always)]
pub(super) fn buffer_spec_evaluated<P: rdna::seal::EvaluationPolicy>(
    formatted: bool, v: &Vsharp, stored: ResSpec, evaluation: &mut rdna::seal::Evaluation<'_, P>,
) -> bool {
    adopt_buffer_spec(|| buffer_spec(formatted, v) == stored, evaluation)
}

#[inline(always)]
fn adopt_buffer_spec<P: rdna::seal::EvaluationPolicy>(
    matches: impl FnOnce() -> bool, evaluation: &mut Evaluation<'_, P>,
) -> bool {
    let matches = decide_buffer_spec(matches, evaluation);
    rdna::consume_decision!(P, evaluation, "range.compute_buffer_spec.use", matches)
}

#[inline(always)]
fn decide_buffer_spec<P: rdna::seal::EvaluationPolicy>(
    matches: impl FnOnce() -> bool, evaluation: &mut Evaluation<'_, P>,
) -> bool {
    if matches() {
        rdna::decide!(P, evaluation, "range.compute_buffer_spec.accept", true)
    } else {
        rdna::decide!(P, evaluation, "range.compute_buffer_spec.refuse", false)
    }
}

#[inline(always)]
pub(super) fn resource_word_evaluated<T, P: rdna::seal::EvaluationPolicy>(
    read: impl FnOnce() -> Result<T, Why>, evaluation: &mut rdna::seal::Evaluation<'_, P>,
) -> Result<T, Why> {
    let word = decide_resource_word(read(), evaluation);
    rdna::consume_decision!(P, evaluation, "range.compute_resource_word.use", word)
}

#[inline(always)]
fn decide_resource_word<T, P: rdna::seal::EvaluationPolicy>(
    read: Result<T, Why>, evaluation: &mut rdna::seal::Evaluation<'_, P>,
) -> Result<T, Why> {
    match read {
        Ok(word) => rdna::decide!(P, evaluation, "range.compute_resource_word.accept", Ok(word)),
        Err(name) => rdna::decide!(P, evaluation, "range.compute_resource_word.refuse", Err(name)),
    }
}

#[inline(always)]
pub(super) fn sgpr_source_evaluated<P: rdna::seal::EvaluationPolicy>(
    pointer: &Addr, device: impl FnOnce(u64) -> bool, evaluation: &mut rdna::seal::Evaluation<'_, P>,
) -> Option<Chain> {
    let chain = decide_sgpr_source(pointer, device, evaluation);
    rdna::consume_decision!(P, evaluation, "range.compute_sgpr.use", chain)
}

#[inline(always)]
fn decide_sgpr_source<P: rdna::seal::EvaluationPolicy>(
    pointer: &Addr, device: impl FnOnce(u64) -> bool, evaluation: &mut rdna::seal::Evaluation<'_, P>,
) -> Option<Chain> {
    match pointer {
        Addr::Gpu(chain) => rdna::decide!(P, evaluation, "range.compute_sgpr.chain", Some(chain.clone())),
        Addr::Known(base) if device(*base) => rdna::decide!(P, evaluation, "range.compute_sgpr.device", Some(Chain { base: *base, ops: Vec::new() })),
        Addr::Known(_) => rdna::decide!(P, evaluation, "range.compute_sgpr.cpu", None),
    }
}

#[inline(always)]
pub(super) fn texel_route_evaluated<P: rdna::seal::EvaluationPolicy>(
    bind: super::fmtbuf::TexelBind, addressed: bool, evaluation: &mut rdna::seal::Evaluation<'_, P>,
) -> Result<super::fmtbuf::TexelBind, &'static str> {
    let result = decide_texel_route(bind, addressed, evaluation);
    rdna::consume_decision!(P, evaluation, "range.compute_texel_route.use", result)
}

#[inline(always)]
fn decide_texel_route<P: rdna::seal::EvaluationPolicy>(
    bind: super::fmtbuf::TexelBind, addressed: bool, evaluation: &mut rdna::seal::Evaluation<'_, P>,
) -> Result<super::fmtbuf::TexelBind, &'static str> {
    use super::fmtbuf::TexelBind;
    match bind {
        TexelBind::View { .. } => rdna::decide!(P, evaluation, "range.compute_texel_route.view", Ok(bind)),
        TexelBind::Raw { .. } if addressed => rdna::decide!(P, evaluation, "range.compute_texel_route.raw", Ok(bind)),
        TexelBind::Raw { view_refusal, .. } => rdna::decide!(P, evaluation, "range.compute_texel_route.refuse", Err(view_refusal)),
    }
}

/// A buffer resource placed on the device.
pub(super) struct Placed {
    /// None: an empty range, bound null.
    pub(super) buf: Option<BufRef>,
    pub(super) range: GuestRange,
    /// The descriptor's offset (aligned) and range, and the block's `bias` of the base inside it.
    offset: u64,
    pub(super) vk_range: u64,
    pub(super) bias: u64,
}

pub(super) enum Bound {
    /// `texel`: a formatted buffer read or written through a texel buffer view of the bindless table (its Vulkan format and the
    /// view's range in bytes); it has no descriptor and no address entry.
    Buffer { res: usize, binding: u32, placed: Placed, stride: u32, limit: u32, count: u32, back: u64, written: bool, texel: Option<(Option<(vk::Format, u64)>, u32)> },
    /// A paired image writes only its active bind dword. Other images always use dword zero.
    Image { res: usize, binding: u32, surface: Surface, written: bool, words: [u32; 8], runtime_word: Option<u8> },
    /// A storage image bound one view per level from the T#'s base: the view of each level (the last repeats past the T#'s
    /// last level) and the levels, counted from the base, the program's stores are proven to write.
    Mips { res: usize, binding: u32, surfaces: Vec<Surface>, levels: Vec<u32>, words: [u32; 8] },
    /// `border`: the border colour mapping the sampler object carries (`images::border_map`). `compare`: the row of the comparing
    /// form of the S# (`compare.rs`): the sampler has `compareEnable` and the S# DEPTH_COMPARE_FUNC as its `compareOp`.
    Sampler { res: usize, binding: u32, sampler: vk::Sampler, words: [u32; 4], border: Option<(u16, bool)>, compare: bool, perf_mod: Option<u8>, table: super::bordertable::BorderTable, lod_floor: u16 },
    /// An image table of a bindless program: `binding` is the array its entries are elements of; each usable entry has
    /// its surface, the others their reason (index, why, T# base) for the refusal ring's notes.
    Table { res: usize, binding: u32, spec: ResSpec, entries: Vec<(u32, [u32; 8], Surface)>, failed: Vec<(u32, String, u64)>, len: u32, classed: Option<[u32; 3]> },
}

#[derive(Clone, Copy)]
enum ExactBufferWrite {
    Fill(super::fillproof::Filled),
    Copy { destination: GuestRange, source: super::resource::VersionId },
}

impl ExactBufferWrite {
    fn range(self) -> GuestRange {
        match self {
            Self::Fill(fill) => fill.range,
            Self::Copy { destination, .. } => destination,
        }
    }

    fn content(self) -> super::resource::Content {
        use super::resource::{ClearValue, Content};
        match self {
            Self::Fill(fill) => Content::Clear(ClearValue::Fill(fill.word)),
            Self::Copy { .. } => Content::Plain,
        }
    }

    fn origin(self) -> Option<super::resource::VersionId> {
        match self {
            Self::Fill(_) => None,
            Self::Copy { source, .. } => Some(source),
        }
    }
}

/// Record every independently bound output in one history transaction.
struct DispatchWrites {
    claims: Vec<(super::resource::Claim, Vec<super::resource::Store>, Vec<super::resource::Backing>)>,
    /// Beside `claims`: the layers of the bound view an image claim's cell was cut from (`None` for a buffer).
    views: Vec<Option<(u32, u32)>>,
    indirect_image_cover: Vec<(Surface, super::issue::seam::Span, super::images::Must)>,
    append_buffer_cover: Vec<(usize, Vec<GuestRange>)>,
}

/// Command evidence from the native owners of metadata and frame history.
/// The producer still determines the actual store and proves its coverage.
pub(super) trait DispatchEvidence: Send + Sync {
    fn metadata_fill(&self, op: super::resource::Operation, output: u32, range: GuestRange, buffer: BufRef) -> bool;
    fn previous_image(&self, op: super::resource::Operation, input: u32, surface: Surface, span: super::issue::seam::Span)
        -> Result<Option<Vec<super::resource::VersionId>>, &'static str>;
    fn published(&self, op: super::resource::Operation, output: u32, region: super::resource::Region, version: super::resource::VersionId);

    /// These bounds require command-time evidence for the complete append.
    /// A counter increment by itself does not prove that any entry was stored.
    fn append_stores(&self, _op: super::resource::Operation, _output: usize, _list: GuestRange, _buffer: BufRef)
        -> Result<Option<AppendStores>, &'static str> { Ok(None) }

    /// Supply the indices the bound shader can actually read, from the
    /// same ordered counter/list generation and any selector inputs.
    fn append_reads(&self, _op: super::resource::Operation, _input: usize, _list: GuestRange, _buffer: BufRef)
        -> Result<Option<AppendReads>, &'static str> { Ok(None) }

    /// Extra store coverage proven from the actual indirect arguments,
    /// shader index inputs and selected image. The result names absolute
    /// layer and mip coordinates of this operation's stores.
    fn indirect_image_stores(
        &self, _op: super::resource::Operation, _output: usize, _surface: Surface, _words: &[u32; 8],
    ) -> Result<Vec<(u32, u32, super::images::CoverRect)>, &'static str> { Ok(Vec::new()) }
}

pub(super) struct AppendStores {
    pub counter_output: usize,
    pub counter_before: super::resource::VersionId,
    pub begin: u32,
    pub end: u32,
    pub initialized: Vec<(u32, u32)>,
}

pub(super) struct AppendReads {
    pub writer: super::resource::Operation,
    pub counter: GuestRange,
    pub counter_buffer: BufRef,
    pub counter_version: super::resource::VersionId,
    pub begin: u32,
    pub end: u32,
    pub initialized: Vec<(u32, u32)>,
    pub reachable: Vec<(u32, u32)>,
}

fn fixed_buffer_descriptor(v: Vsharp) -> bool {
    !v.unbound() && v.deferred == 0 && v.num_records != 0 && !v.add_tid && !v.swizzle_en()
}

fn fixed_buffer_span(v: Vsharp, bound: GuestRange) -> Option<GuestRange> {
    if !fixed_buffer_descriptor(v) { return None; }
    // These instructions use record index zero. The structured offset check
    // in select 0 limits a fixed payload to the first record.
    let len = if v.oob_select == 0 && v.stride != 0 {
        bound.len.min(u64::from(v.stride))
    } else {
        bound.len
    };
    Some(GuestRange { len, ..bound })
}

fn inspect_dispatch_buffer(
    cx: &mut Ctx<'_>, op: super::resource::Operation, bytes: GuestRange, buf: BufRef,
    mut accepts: impl FnMut(&super::resource::ResourceVersion) -> bool,
) -> Result<(), &'static str> {
    use super::resource::{Access, Evidence, Region, Resource, checked_end};
    let region = Region { resource: Resource::Buffer(buf), bytes, rect: None, z: None, samples: None };
    let backing = super::resolve::resident_runs(cx.io.arena, &*cx.images, region)?;
    super::resolve::check_dispatch_input(cx.io.arena, op, region, &backing)?;
    let mut next = bytes.base;
    cx.images.with_history(&mut |history| history.inspect(region, &backing, Access::Gpu { op, usage: Use::Read },
        &mut |clip, evidence| {
            let Evidence::Version(version) = evidence else { return Err("dispatch_indexed_version_unproven") };
            if clip.bytes.base != next || !accepts(version) {
                return Err("dispatch_indexed_version_changed");
            }
            next = checked_end(clip.bytes)?;
            Ok(())
        }))?;
    if next != checked_end(bytes)? { return Err("dispatch_indexed_version_unproven"); }
    Ok(())
}

impl AppendReads {
    fn pin(
        &self, cx: &mut Ctx<'_>, op: super::resource::Operation, list: GuestRange, buffer: BufRef,
        reads: &[GuestRange],
    ) -> Result<(), &'static str> {
        use super::resource::{ClearValue, Content, Coverage, Producer};
        if self.counter.len != 4 || self.counter.base % 4 != 0 {
            return Err("dispatch_append_counter_unproven");
        }
        inspect_dispatch_buffer(cx, op, self.counter, self.counter_buffer,
            |version| version.id == self.counter_version
                && matches!(&version.producer, Producer::Gpu { write, .. } if write.declaration().op == self.writer)
                && (version.content == Content::Plain || version.content == Content::Clear(ClearValue::Fill(self.end))))?;
        for &clip in reads {
            let device = super::ranges::command_buffer_clip(list, buffer, clip).ok_or("dispatch_buffer_store_bounds")?;
            inspect_dispatch_buffer(cx, op, clip, device, |version|
                matches!(&version.producer, Producer::Gpu { write, .. }
                    if write.declaration().op == self.writer && write.store().overwrite == Coverage::Whole))?;
        }
        Ok(())
    }
}

impl AppendStores {
    fn clips(
        &self, cx: &mut Ctx<'_>, op: super::resource::Operation, bound: &[Bound],
        list: GuestRange, descriptor: Vsharp,
    ) -> Result<Vec<(GuestRange, bool)>, &'static str> {
        use super::resource::{ClearValue, Content};
        let (counter, buffer) = bound.iter().find_map(|binding| {
            let Bound::Buffer { res, placed, written: true, .. } = binding else { return None };
            (*res == self.counter_output && placed.range.len == 4 && placed.range.base % 4 == 0)
                .then(|| placed.buf.map(|buf| (placed.range, buf))).flatten()
        }).ok_or("dispatch_append_counter_unproven")?;
        inspect_dispatch_buffer(cx, op, counter, buffer, |version|
            version.id == self.counter_before && version.content == Content::Clear(ClearValue::Fill(self.begin)))?;
        let clips = super::storeproof::append_read_clips(list, descriptor, self.begin, self.end,
            &self.initialized, &self.initialized).ok_or("dispatch_append_store_unproven")?;
        Ok(clips.into_iter().map(|clip| (clip, true)).collect())
    }
}

/// The old contents a dispatch store keeps over a region (`preserve_dispatch_stores`), and the taint to note for them: `content` is what the history said of the region
/// (None: blocked, no contents), `check` the region's own visibility check (run only where the contents are not already unknown). Under carry (G487) a check that
/// fails by a name `carries()` knows, and a region with no contents, keep `Content::Unknown` of that name and the dispatch goes on, the name returned as the taint; any
/// other failure, and every failure without carry, is the refusal as before. Pure over `check`; cost: one match.
fn carried_store_content(
    carry: bool, content: Option<super::resource::Content>, check: impl FnOnce() -> Result<(), &'static str>,
) -> Result<(super::resource::Content, Option<&'static str>), &'static str> {
    use super::resource::Content;
    const UNPROVEN: &str = "dispatch_previous_contents_unproven";
    let mut content = content;
    let mut taint = None;
    if !content.is_some_and(|content| matches!(content, Content::Unknown(_))) {
        match check() {
            Ok(()) => {}
            Err(why) if carry && super::resolve::carries(why) => {
                taint = Some(why);
                content = Some(Content::Unknown(why));
            }
            Err(why) => return Err(why),
        }
    }
    if content.is_none() && carry {
        taint = Some(UNPROVEN);
        content = Some(Content::Unknown(UNPROVEN));
    }
    content.map(|content| (content, taint)).ok_or("dispatch_previous_contents_unproven")
}

/// Unit N20-DC2 (VB lead line): every case of `carried_store_content`. Must change nothing: known contents that pass the check, and unknown contents (the check is not
/// asked), are as they were; without carry every failure is the refusal (and no contents is `dispatch_previous_contents_unproven`).
#[cfg(test)]
#[test]
fn a_store_over_blocked_old_contents_carries_the_readers_name_and_only_under_carry() {
    use super::resource::Content;
    let ok = || Ok(());
    let carried = || Err("read_before_write");
    let other = || Err("never_carried_name");
    for carry in [false, true] {
        // Known contents that pass: unchanged. Unknown contents: the check is not asked (it would panic if it were).
        assert_eq!(carried_store_content(carry, Some(Content::Plain), ok), Ok((Content::Plain, None)));
        assert_eq!(carried_store_content(carry, Some(Content::Unknown("resource_alias_unproven")), || panic!("not asked")),
            Ok((Content::Unknown("resource_alias_unproven"), None)));
        // A failure that no carry rule knows is the refusal, carry or not.
        assert_eq!(carried_store_content(carry, Some(Content::Plain), other), Err("never_carried_name"));
        assert_eq!(carried_store_content(carry, None, other), Err("never_carried_name"));
        // A passing check with no contents.
        assert_eq!(carried_store_content(carry, None, ok),
            if carry { Ok((Content::Unknown("dispatch_previous_contents_unproven"), Some("dispatch_previous_contents_unproven"))) } else { Err("dispatch_previous_contents_unproven") });
    }
    // The reader's own carried name: the refusal outside carry, the unknown contents and the taint under it (known contents, or none).
    assert_eq!(carried_store_content(false, Some(Content::Plain), carried), Err("read_before_write"));
    assert_eq!(carried_store_content(false, None, carried), Err("read_before_write"));
    assert_eq!(carried_store_content(true, Some(Content::Plain), carried), Ok((Content::Unknown("read_before_write"), Some("read_before_write"))));
    assert_eq!(carried_store_content(true, None, carried), Ok((Content::Unknown("read_before_write"), Some("read_before_write"))));
}

/// A possibly written piece retains known contents only in the same
/// current binding. An absent initializer is recorded as missing and
/// refuses a later read of that piece. Real shader reads are pinned before
/// this point even when the same dispatch will overwrite their destination.
fn preserve_dispatch_stores(
    cx: &mut Ctx<'_>, op: super::resource::Operation, reach: super::resource::Region,
    runs: &[super::resource::Backing], out: &mut Vec<super::resource::Store>,
) -> Result<(), &'static str> {
    use super::resource::{Access, Content, Coverage, Evidence, Store};
    let mut previous = Vec::new();
    cx.images.with_history(&mut |history| history.inspect(reach, runs, Access::Gpu { op, usage: Use::Read },
        &mut |region, evidence| {
            let content = match evidence {
                Evidence::Version(version) => preserved_dispatch_content(region.resource, version.region.resource)?,
                Evidence::Missing(why) if matches!(why, "read_before_write" | "resource_missing_contents") => Content::Unknown(why),
                // An unresolved writer or an unfinished transfer still needs
                // its original visibility decision. Keep that refusal.
                Evidence::Missing(why) => return Err(why),
                Evidence::Blocked(_) => {
                    previous.push((region, None));
                    return Ok(());
                }
            };
            previous.push((region, Some(content)));
            Ok(())
        }))?;
    if previous.is_empty() { return Err("resource_missing_backing"); }
    // G487 carry: an old content of a store that has no proof (a blocked region whose reader's own name `carries()`, or no contents at all) is
    // `Content::Unknown` and the dispatch goes on, counted as a taint. A call that does not carry keeps every refusal (`carried_store_content`).
    let carry = cx.unrun.carry();
    for (region, content) in previous {
        let backing = runs.iter().find_map(|run| run.clip(region.bytes).ok()).ok_or("resource_missing_backing")?;
        let (content, taint) = carried_store_content(carry, content, || super::resolve::check_dispatch_input(cx.io.arena, op, region, &[backing]))?;
        if let Some(why) = taint {
            cx.unrun.taint_note(why, region.bytes.base, &[]);
        }
        out.push(Store { region, overwrite: Coverage::None, content, origin: None });
    }
    Ok(())
}

/// The refusal of runs on two maps, as `resolve::resident_runs` names it (the one name, kept as a constant so this file adds no second inventory row).
const MAP_CHANGED: &str = "resource_map_changed";

/// The backing of a compute image store can cover the whole reach, a subset of its runs, or none of it.
#[derive(Debug, PartialEq)]
enum StoreRuns {
    /// Every byte has a run (the answer `resolve::resident_runs` gives).
    Whole(Vec<super::resource::Backing>),
    /// Publish the writes over these runs only. The rest is a device-value gap or a carried gap.
    Partly(Vec<super::resource::Backing>),
    /// The whole reach is the device's value.
    Dropped,
    /// The whole reach has no run and includes a carried gap.
    DroppedUnproven,
}

/// Compute stores publish the runs that exist. Strict and replay stores only accept gaps that are the device's value
/// (Vulkan `residencyNonResidentStrict`). Live carry also counts an ordinary gap as unproven. A retake stays a retake.
fn store_runs(
    aliases: &dyn super::resource::AliasInvalidation, arena: &dyn Arena, reach: super::resource::Region,
    carry: bool, mut unproven: impl FnMut(GuestRange),
) -> Result<StoreRuns, &'static str> {
    use super::resource::{Region, checked_end};
    let end = checked_end(reach.bytes)?;
    let mut next = reach.bytes.base;
    let mut runs = Vec::new();
    let mut gaps = Vec::new();
    let mut mapping = None;
    aliases.resident(arena, reach, &mut |piece, backing| {
        let end_piece = checked_end(piece.bytes)?;
        if piece.bytes.base < next || end_piece > end {
            return Err("resource_missing_backing");
        }
        if piece.bytes.base > next {
            gaps.push(GuestRange { base: next, len: piece.bytes.base - next });
        }
        if mapping.is_some_and(|map| map != backing.mark.map) {
            return Err(MAP_CHANGED);
        }
        mapping = Some(backing.mark.map);
        next = end_piece;
        runs.push(backing.clip(piece.bytes)?);
        Ok(())
    })?;
    if next < end {
        gaps.push(GuestRange { base: next, len: end - next });
    }
    if gaps.is_empty() {
        return Ok(StoreRuns::Whole(runs));
    }
    // Check every gap before publishing taints. A map retake must not count the discarded attempt.
    let mut unproven_gaps = Vec::new();
    for gap in gaps {
        if !aliases.device_value(arena, Region { bytes: gap, ..reach })? {
            if !carry {
                return Err("resource_missing_backing");
            }
            unproven_gaps.push(gap);
        }
    }
    let has_unproven_gap = !unproven_gaps.is_empty();
    for gap in unproven_gaps {
        super::images::sparse::host::note_range_gap_carried("compute.store_runs", "store_gap", gap);
        unproven(gap);
    }
    Ok(if !runs.is_empty() {
        StoreRuns::Partly(runs)
    } else if has_unproven_gap {
        StoreRuns::DroppedUnproven
    } else {
        StoreRuns::Dropped
    })
}

/// Preserve the whole reach for a covered store, or just the bytes of each run for a store over a gap.
fn preserve_parts(
    reach: super::resource::Region, runs: &[super::resource::Backing], gapped: bool,
) -> Vec<(super::resource::Region, &[super::resource::Backing])> {
    if !gapped {
        return vec![(reach, runs)];
    }
    runs.iter().map(|run| (super::resource::Region { bytes: super::resolve::backing_bytes(*run), ..reach }, std::slice::from_ref(run))).collect()
}

/// `preserve_dispatch_stores` over `preserve_parts`. A reach with no gap makes the one call it always made.
fn preserve_over_runs(
    cx: &mut Ctx<'_>, op: super::resource::Operation, reach: super::resource::Region,
    runs: &[super::resource::Backing], gapped: bool, out: &mut Vec<super::resource::Store>,
) -> Result<(), &'static str> {
    for (part, part_runs) in preserve_parts(reach, runs, gapped) {
        preserve_dispatch_stores(cx, op, part, part_runs, out)?;
    }
    Ok(())
}

/// The runs of a compute image store's reach (`store_runs`), asked after a map change is applied (`retake_after_map_work`).
fn image_store_runs(cx: &mut Ctx<'_>, reach: super::resource::Region) -> Result<StoreRuns, &'static str> {
    retake_after_map_work(cx, "dispatch_image_store", |cx| {
        let mut answer = None;
        let arena = cx.io.arena;
        let unrun = &mut cx.unrun;
        let carry = unrun.is_live() && unrun.carry();
        cx.images.with_aliases(&mut |aliases| {
            answer = Some(store_runs(aliases, arena, reach, carry, |gap| {
                unrun.taint_note(hole::ARENA_GAP, gap.base, &[]);
            })?);
            Ok(())
        })?;
        answer.ok_or("resource_missing_backing")
    })
}

/// One capped line per dropped compute write: which bytes, so a run shows how often a shader writes blocks the game holds no memory for.
fn note_dropped_compute_write(reach: super::resource::Region) {
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
    static LINES: AtomicUsize = AtomicUsize::new(0);
    if LINES.fetch_add(1, Relaxed) < 8 {
        crate::info!("NFRAME LIVE write_dropped_device_value site=dispatch_image_store reach={:#x}+{:#x} (every byte is a block of a sparse image with no memory bound)",
            reach.bytes.base, reach.bytes.len);
    }
}

/// What a partial store keeps of the bytes it does not overwrite, when the version that held them is through another view of the same bytes
/// (another image, lifetime, format, level or buffer): the other view can meet the bytes, so the write cuts it, and what the store leaves is
/// contents no version of THIS view speaks for. A PC engine tracks aliased memory conservatively; it does not refuse the write. The
/// preserved part is `Content::Unknown`, so a read of it is refused by name (the same contents a store over a never-written part keeps), and
/// the store itself runs (n20rq item 4). The same view keeps its contents exactly as before.
fn preserved_dispatch_content(
    request: super::resource::Resource, previous: super::resource::Resource,
) -> Result<super::resource::Content, &'static str> {
    use super::resource::{Content, Resource};
    match (request, previous) {
        (Resource::Image { id, surface, span }, Resource::Image { id: old, surface: source, span: saved })
            if id == old && surface.image == source.image && surface.aspect == source.aspect
                && surface.format == source.format && saved.covers(&span) => Ok(Content::Native),
        (Resource::Buffer(buffer), Resource::Buffer(source)) if buffer.buffer == source.buffer => Ok(Content::Plain),
        _ => Ok(Content::Unknown(ALIAS_VIEW_CONTENT)),
    }
}

/// The reason of the unknown contents a partial store keeps over bytes another view held (see `preserved_dispatch_content`): the name the
/// store was refused by before, so a read that meets it is told the same thing.
const ALIAS_VIEW_CONTENT: &str = "resource_alias_unproven";

#[test]
fn n16e_partial_output_requires_the_same_image_lifetime_and_mip() {
    use ash::vk::Handle;
    use super::resource::{Content, ImageId, Resource};
    let id = ImageId { logical: 8, incarnation: 1 };
    let span = super::issue::seam::Span { base: 8192, lo: 0, hi: 0, first: 0, count: 1 };
    let surface = Surface { base: span.base, image: vk::Image::from_raw(9), view: vk::ImageView::from_raw(11),
        format: vk::Format::R8G8B8A8_UNORM, aspect: vk::ImageAspectFlags::COLOR,
        image_aspect: vk::ImageAspectFlags::COLOR, extent: vk::Extent3D { width: 8, height: 4, depth: 1 } };
    let image = |id, surface, span| Resource::Image { id, surface, span };
    let target = image(id, surface, span);
    assert_eq!(preserved_dispatch_content(target, target), Ok(Content::Native));
    assert_eq!(preserved_dispatch_content(target, image(id, Surface { view: vk::ImageView::from_raw(12), ..surface }, span)),
        Ok(Content::Native));
    for prior in [
        image(ImageId { incarnation: 2, ..id }, surface, span),
        image(id, Surface { format: vk::Format::R16G16B16A16_SFLOAT, ..surface }, span),
        image(id, Surface { image: vk::Image::from_raw(10), ..surface }, span),
        image(id, surface, super::issue::seam::Span { lo: 1, hi: 1, ..span }),
    ] {
        // Another view of the same bytes (n20rq): the store is no longer refused; what it preserves is unknown contents, never native ones.
        assert_eq!(preserved_dispatch_content(target, prior), Ok(Content::Unknown("resource_alias_unproven")));
    }
    // A buffer through another buffer, and an image against a buffer, are other views of the bytes too.
    let buffer = |raw| Resource::Buffer(BufRef { buffer: vk::Buffer::from_raw(raw), offset: 0, len: 16 });
    assert_eq!(preserved_dispatch_content(buffer(1), buffer(1)), Ok(Content::Plain));
    assert_eq!(preserved_dispatch_content(buffer(1), buffer(2)), Ok(Content::Unknown("resource_alias_unproven")));
    assert_eq!(preserved_dispatch_content(target, buffer(1)), Ok(Content::Unknown("resource_alias_unproven")));
}

/// The cell a storage-image claim asks the image ledger to stamp: (surface, layer, the layers of the bound view). The view is what names
/// the image, so an image or view that is null cannot be stamped and refuses. A claim stamps only the level 0 cell it overwrites whole and
/// proves (no rectangle, no refused store): the cell index of the ledger holds level 0, and a deeper level or a partial write is published
/// by the resource history alone (it carries no stamps and needs none). `None` for a buffer claim. Cost: a few comparisons a claim.
fn storage_stamp_ask(
    stores: &[super::resource::Store], view: Option<(u32, u32)>,
) -> Result<Option<(Surface, u32, (u32, u32))>, &'static str> {
    use super::resource::{Content, Resource};
    let Some(Resource::Image { surface, span, .. }) = stores.first().map(|store| store.region.resource) else { return Ok(None) };
    if surface.image == vk::Image::null() || surface.view == vk::ImageView::null() {
        return Err("write_image_stamp_unproven");
    }
    if span.lo != 0 || span.hi != 0 || span.count != 1
        || stores.iter().any(|store| store.region.rect.is_some() || matches!(store.content, Content::Unknown(_)))
    {
        return Ok(None);
    }
    let layers = view.unwrap_or((span.first, 1));
    if span.first < layers.0 || span.first - layers.0 >= layers.1 {
        return Err("write_image_stamp_unproven");
    }
    Ok(Some((surface, span.first, layers)))
}

#[test]
fn storage_stamp_asks_name_the_bound_view_of_every_view_type() {
    use ash::vk::Handle;
    use super::resource::{Content, Coverage, ImageId, Region, Resource, Store};
    use super::issue::seam::Span;
    let surface = Surface { base: 0x10000, image: vk::Image::from_raw(9), view: vk::ImageView::from_raw(11),
        format: vk::Format::R8G8B8A8_UNORM, aspect: vk::ImageAspectFlags::COLOR,
        image_aspect: vk::ImageAspectFlags::COLOR, extent: vk::Extent3D { width: 8, height: 4, depth: 1 } };
    let store = |surface: Surface, lo: u32, first: u32, rect: Option<(u32, u32, u32, u32)>, content| Store {
        region: Region {
            resource: Resource::Image { id: ImageId { logical: 8, incarnation: 1 }, surface,
                span: Span { base: surface.base, lo, hi: lo, first, count: 1 } },
            bytes: GuestRange { base: surface.base + 0x1000 * u64::from(first), len: 0x1000 },
            rect, z: None, samples: None,
        },
        overwrite: Coverage::Whole, content, origin: None,
    };
    // 2D: the view is layer 0 of one.
    assert_eq!(storage_stamp_ask(&[store(surface, 0, 0, None, Content::Native)], Some((0, 1))), Ok(Some((surface, 0, (0, 1)))));
    // A slice of a 2D array: the cell is the slice, the layers are the whole bound view. The view (1, 3) names slice 2.
    for slice in 1..4 {
        assert_eq!(storage_stamp_ask(&[store(surface, 0, slice, None, Content::Native)], Some((1, 3))),
            Ok(Some((surface, slice, (1, 3)))));
    }
    // A slice outside the bound view is not that view's.
    assert_eq!(storage_stamp_ask(&[store(surface, 0, 4, None, Content::Native)], Some((1, 3))), Err("write_image_stamp_unproven"));
    assert_eq!(storage_stamp_ask(&[store(surface, 0, 0, None, Content::Native)], Some((1, 3))), Err("write_image_stamp_unproven"));
    // 3D: the volume is one cell, layer 0 of a view of one layer.
    assert_eq!(storage_stamp_ask(&[store(surface, 0, 0, None, Content::Plain)], Some((0, 1))), Ok(Some((surface, 0, (0, 1)))));
    // A mip level above 0 is no cell of the level 0 index, and a partial or refused write proves no whole cell: no ask, no refusal.
    assert_eq!(storage_stamp_ask(&[store(surface, 1, 0, None, Content::Native)], Some((0, 1))), Ok(None));
    assert_eq!(storage_stamp_ask(&[store(surface, 0, 0, Some((0, 0, 4, 4)), Content::Native)], Some((0, 1))), Ok(None));
    assert_eq!(storage_stamp_ask(&[store(surface, 0, 0, None, Content::Unknown("image_unresolved"))], Some((0, 1))), Ok(None));
    // A claim without a recorded view layer asks for its own layer.
    assert_eq!(storage_stamp_ask(&[store(surface, 0, 2, None, Content::Native)], None), Ok(Some((surface, 2, (2, 1)))));
    // A view that cannot name its image refuses.
    for unnamed in [Surface { view: vk::ImageView::null(), ..surface }, Surface { image: vk::Image::null(), ..surface }] {
        assert_eq!(storage_stamp_ask(&[store(unnamed, 0, 0, None, Content::Native)], Some((0, 1))), Err("write_image_stamp_unproven"));
    }
    // Changes nothing: no store, and a buffer claim, ask for nothing.
    assert_eq!(storage_stamp_ask(&[], None), Ok(None));
    let buffer = Store { region: Region { resource: Resource::Buffer(super::issue::seam::BufRef { buffer: vk::Buffer::from_raw(1),
        offset: 0x10000, len: 0x40 }), bytes: GuestRange { base: 0x10000, len: 0x40 }, rect: None, z: None, samples: None },
        overwrite: Coverage::Whole, content: Content::Plain, origin: None };
    assert_eq!(storage_stamp_ask(&[buffer], Some((0, 1))), Ok(None));
}

/// A thick volume interleaves mip bytes by slab. The plane is a
/// conservative physical envelope, with an exact logical level and Z window.
fn shadow_output_region(
    id: super::resource::ImageId, layout: &super::resource::ImageLayout, surface: Surface,
    mip: u32, layer: u32, slices: (u32, u32),
) -> Result<super::resource::Region, &'static str> {
    use super::resource::{Region, Resource};
    use super::issue::seam::Span;
    let depth = layout.layout.thick.as_ref().and_then(|thick| thick.mip_depth.get(mip as usize)).copied();
    if let Some(depth) = depth {
        if layout.samples != 1 || layer != 0 || surface.base != layout.plane.base || surface.aspect != layout.aspect
            || slices.0 >= slices.1 || slices.1 > depth
        {
            return Err("dispatch_image_cell_layout");
        }
        let span = Span { base: surface.base, lo: mip, hi: mip, first: 0, count: 1 };
        return Ok(Region { resource: Resource::Image { id, surface, span }, bytes: layout.plane, rect: None, z: Some(slices), samples: None });
    }
    let region = super::ranges::image_cell(id, layout, surface, mip, layer)?;
    Ok(super::resource::Region { z: Some(slices), ..region })
}

impl DispatchWrites {
    fn prepare(
        cx: &mut Ctx<'_>, at: At, cb: vk::CommandBuffer, bound: &[Bound],
        shadow_writes: &[super::images::shadow::WriteBack], exact: Option<(usize, ExactBufferWrite)>, volume: Option<(usize, overwrite::VolumeCell)>,
        analysed: &Analysed, launch: &overwrite::Launch<'_>, wave64: bool, scalar_block: Option<&[u32]>,
        whole_volume: bool, indirect: bool, descriptors: &[Option<Vsharp>], evidence: Option<&dyn DispatchEvidence>,
        proof: super::resource::BindingProof,
    ) -> Result<Self, &'static str> {
        use super::resource::{Coverage, Region, Resource, Store, Content, WriteDeclaration};
        let mut prepared = Self { claims: Vec::new(), views: Vec::new(), indirect_image_cover: Vec::new(), append_buffer_cover: Vec::new() };
        let op = match &proof {
            super::resource::BindingProof::Prepared(op) => *op,
            super::resource::BindingProof::Dynamic(ticket) => ticket.consumer,
        };
        if op.at != at { return Err("write_stale_operation"); }
        let mut outputs = Vec::new();
        for binding in bound {
            let Bound::Buffer { placed, res, written: true, .. } = binding else { continue };
            let Some(buffer) = placed.buf else {
                if placed.range.len == 0 { continue; }
                return Err("resource_missing_backing");
            };
            let complete = exact.and_then(|(index, write)| {
                (index == *res && super::ranges::command_buffer_clip(placed.range, buffer, write.range()).is_some()).then_some(write)
            });
            let singleton = launch.whole_groups && launch.groups == [1; 3] && launch.local == [1; 3];
            let descriptor = descriptors[*res].filter(|&v| fixed_buffer_descriptor(v));
            let grid_prefix = descriptor.and_then(|v| {
                let accesses = &analysed.buffer_accesses[*res];
                if scalar_block.is_some_and(|block| accesses.group_grids.iter().any(|grid| {
                    grid.initializes(v, placed.range.len, block, launch.groups, launch.local, wave64, launch.whole_groups)
                })) {
                    Some(placed.range.len)
                } else {
                    accesses.grids.iter().filter_map(|grid|
                        grid.initialized_prefix(v, placed.range.len, launch.user, launch.groups, launch.local, launch.whole_groups)
                    ).max()
                }
            });
            let append = if complete.is_none() && !analysed.plan.resources[*res].read
                && let Some(descriptor) = descriptor && descriptor.stride == 4
                && let Some(evidence) = evidence
                && let Some(append) = evidence.append_stores(op, *res, placed.range, buffer)?
            {
                if append.counter_output == *res || !analysed.plan.resources.get(append.counter_output)
                    .is_some_and(|counter| counter.kind == ResKind::Buffer && counter.atomic && counter.written)
                {
                    return Err("dispatch_append_counter_unproven");
                }
                Some(append.clips(cx, op, bound, placed.range, descriptor)?)
            } else { None };
            let clips = if let Some(clips) = append {
                prepared.append_buffer_cover.push((*res, clips.iter().map(|&(clip, _)| clip).collect()));
                if clips.is_empty() { continue; }
                clips
            } else if let Some(write) = complete {
                vec![(write.range(), true)]
            } else if let Some(prefix) = grid_prefix {
                super::ranges::buffer_clips(placed.range, [(0, placed.range.len, false), (0, prefix, true)].into_iter())
                    .ok_or("dispatch_buffer_store_bounds")?
            } else {
                descriptor.and_then(|v| {
                    let limit = fixed_buffer_span(v, placed.range)?;
                    let writes = analysed.buffer_accesses[*res].writes.as_ref().filter(|writes| !writes.is_empty())?;
                    super::ranges::fixed_buffer_clips(limit,
                        writes.iter().map(|&(offset, len, must)| (offset, len, must && singleton)))
                })
                    .unwrap_or_else(|| vec![(placed.range, false)])
            };
            let bytes = super::ranges::clip_envelope(&clips).ok_or("dispatch_buffer_store_bounds")?;
            let device = super::ranges::command_buffer_clip(placed.range, buffer, bytes).ok_or("resource_missing_backing")?;
            let metadata = matches!(complete, Some(ExactBufferWrite::Fill(_)))
                && evidence.is_some_and(|evidence| evidence.metadata_fill(op, *res as u32, bytes, device));
            let region_for = |clip| -> Result<Region, &'static str> {
                let buffer = super::ranges::command_buffer_clip(bytes, device, clip).ok_or("resource_physical_overflow")?;
                let resource = if metadata { Resource::Metadata(buffer) } else { Resource::Buffer(buffer) };
                Ok(Region { resource, bytes: clip, rect: None, z: None, samples: None })
            };
            let reach = region_for(bytes)?;
            let pieces = retake_after_map_work(cx, "dispatch_buffer_store",
                |cx| super::resolve::resident_runs(cx.io.arena, &*cx.images, reach))?;
            let initialized = clips.iter().filter_map(|&(clip, proven)| proven.then_some(clip)).max_by_key(|clip| clip.len);
            let overwrite = initialized.map_or(Coverage::None, |clip|
                if clip == bytes { Coverage::Whole } else { Coverage::Bytes(clip) });
            let declaration = if metadata {
                super::metaclear::metadata_write(op, *res as u32, Use::Write, bytes, device, overwrite)?
            } else {
                WriteDeclaration { op, output: *res as u32, usage: Use::Write, reach, load: Coverage::None, overwrite }
            };
            let mut stores = Vec::new();
            for (clip, _) in clips {
                let region = region_for(clip)?;
                let clipped;
                let runs = if clip == bytes { pieces.as_slice() } else {
                    clipped = pieces.iter().filter_map(|&piece| {
                        let span = super::resolve::backing_bytes(piece);
                        let base = span.base.max(clip.base);
                        let end = (span.base + span.len).min(clip.base + clip.len);
                        (base < end).then(|| piece.clip(GuestRange { base, len: end - base }))
                    }).collect::<Result<Vec<_>, _>>()?;
                    clipped.as_slice()
                };
                if initialized == Some(clip) {
                    for &run in runs {
                        stores.push(Store { region: region_for(super::resolve::backing_bytes(run))?,
                            overwrite: Coverage::Whole, content: complete.map_or(Content::Plain, ExactBufferWrite::content),
                            origin: complete.and_then(ExactBufferWrite::origin) });
                    }
                } else {
                    preserve_dispatch_stores(cx, op, region, runs, &mut stores)?;
                }
            }
            outputs.push((declaration, stores, pieces, None));
        }
        let mut cells = Vec::new();
        dispatch_seal::image_outputs(bound, |res, surface, mip, layers, words| {
            let shadow = dispatch_image_write_back(surface, shadow_writes);
            let surface = shadow.map_or(surface, |write| write.own);
            let mip = shadow.map_or(mip, |write| write.level());
            if surface.is_null() || super::images::is_null_stand_in(surface.base) {
                return Ok(());
            }
            if surface.view == vk::ImageView::null() || surface.image == vk::Image::null() {
                return Err("dispatch_output_view_unavailable");
            }
            let t = Tsharp::decode(words);
            let mut rectangles = if shadow.is_some() { Vec::new() }
                else { overwrite::history_rects(analysed, res, &t, layers, launch, wave64) };
            if indirect && t.ty == 9 && let Some(evidence) = evidence {
                for (layer, mip, rect) in evidence.indirect_image_stores(op, res, surface, words)? {
                    let level = mip.checked_sub(t.base_level).filter(|_| mip <= t.last_level)
                        .ok_or("dispatch_image_store_bounds")?;
                    if layer < layers.0 || layer - layers.0 >= layers.1
                        || rect.0 >= rect.2 || rect.1 >= rect.3
                    {
                        return Err("dispatch_image_store_bounds");
                    }
                    rectangles.push((layer, level, rect));
                }
            }
            cells.push((res, surface, mip, layers, t.base_level, rectangles, shadow.map(|write| write.slices())));
            Ok(())
        })?;
        if !cells.is_empty() {
            let mut regions = Vec::new();
            cx.images.with_history(&mut |history| {
                for (res, surface, mip, (first, count), base_level, rectangles, slices) in &cells {
                    let (res, surface, mip, first, count) = (*res, *surface, *mip, *first, *count);
                    let id = history.identity(surface)?;
                    let layout = history.layout(id, surface.aspect)?;
                    let full_volume = slices.is_none() && ((whole_volume && layout.layout.thick.is_some())
                        || volume.is_some_and(|(index, proof)| res == index && proof.matches(surface)));
                    for layer in first..first.checked_add(count).ok_or("dispatch_image_cell_layout")? {
                        let reach = match slices {
                            Some(slices) => shadow_output_region(id, layout, surface, mip, layer, *slices)?,
                            None => super::ranges::image_cell(id, layout, surface, mip, layer)?,
                        };
                        let size = &layout.layout.mips[mip as usize];
                        let coverage = overwrite::cell_stores((size.texel_w, size.texel_h),
                            rectangles.iter().filter_map(|&(slice, level, rect)| {
                                (slice == layer && base_level.checked_add(level) == Some(mip)).then_some(rect)
                            }), full_volume);
                        regions.push((res, reach, coverage, (size.texel_w, size.texel_h), (first, count)));
                    }
                }
                Ok(())
            })?;
            for (res, reach, coverage, extent, view) in regions {
                // A store wholly into blocks of a sparse image with no memory is dropped, as the device drops it: no claim, no version, and a
                // later read of those blocks is the device's value. A store partly into them stores over its bound runs only.
                let (pieces, gapped) = match image_store_runs(cx, reach)? {
                    StoreRuns::Whole(runs) => (runs, false),
                    StoreRuns::Partly(runs) => (runs, true),
                    StoreRuns::Dropped => {
                        note_dropped_compute_write(reach);
                        continue;
                    }
                    StoreRuns::DroppedUnproven => continue,
                };
                let mut stores = Vec::new();
                let overwrite = match coverage {
                    overwrite::CellStores::Whole => Coverage::Whole,
                    overwrite::CellStores::Partial { overwrite: Some(rect), prior } => {
                        for rect in prior {
                            preserve_over_runs(cx, op, Region { rect: Some(rect), ..reach }, &pieces, gapped, &mut stores)?;
                        }
                        Coverage::Texels { rect, extent }
                    }
                    overwrite::CellStores::Partial { overwrite: None, .. } => {
                        preserve_over_runs(cx, op, reach, &pieces, gapped, &mut stores)?;
                        Coverage::None
                    }
                };
                if overwrite != Coverage::None {
                    let rect = match overwrite { Coverage::Texels { rect, .. } => Some(rect), _ => None };
                    stores.extend(pieces.iter().map(|&backing| Store {
                        region: Region { bytes: super::resolve::backing_bytes(backing), rect, ..reach },
                        overwrite: Coverage::Whole, content: Content::Native, origin: None,
                    }));
                    if indirect && let Resource::Image { surface, span, .. } = reach.resource {
                        let cover = rect.map_or(super::images::Must::Whole, |rect|
                            super::images::Must::Rect { rect, extent });
                        prepared.indirect_image_cover.push((surface, span, cover));
                    }
                }
                let declaration = WriteDeclaration { op, output: res as u32, usage: Use::Write,
                    reach, load: Coverage::None, overwrite };
                outputs.push((declaration, stores, pieces, Some(view)));
            }
        }
        let recorder = cx.io.rec.write_claims()?;
        for (declaration, stores, pieces, view) in outputs {
            let claim = match recorder.declare(declaration, &proof) {
                Ok(claim) => claim,
                Err(why) => {
                    for (claim, ..) in prepared.claims {
                        let _ = recorder.cancel(claim);
                    }
                    return Err(why);
                }
            };
            if let Err(why) = recorder.reserve(claim, cb, &pieces) {
                let _ = recorder.cancel(claim);
                for (claim, ..) in prepared.claims {
                    let _ = recorder.cancel(claim);
                }
                return Err(why);
            }
            prepared.claims.push((claim, stores, pieces));
            prepared.views.push(view);
        }
        let current = recorder.operation(at, 0);
        if current != Ok(op) {
            for (claim, ..) in prepared.claims {
                let _ = recorder.cancel(claim);
            }
            return Err(current.err().unwrap_or("write_recording_changed"));
        }
        Ok(prepared)
    }

    fn finish(
        self, cx: &mut Ctx<'_>, cb: vk::CommandBuffer,
        validation: Option<&dyn super::resource::LookupValidation>,
        temporal: Option<temporal::TaaProgram>, evidence: Option<&dyn DispatchEvidence>,
        ordered_temporal: Option<(&parking_lot::Mutex<temporal::TemporalChain>, temporal::TemporalDispatch)>,
        lookup: Option<(super::resolve::validation::SharedLookup, super::resource::LookupTicket)>,
    ) -> Result<(), &'static str> {
        let mut pieces = Vec::new();
        let mut failure = None;
        for (index, (claim, stores, _)) in self.claims.iter().enumerate() {
            // Every storage-image cell is named by the bound view it was cut from: its layers are the view's, whatever its type.
            match storage_stamp_ask(stores, self.views.get(index).copied().flatten()) {
                Err(why) => { failure.get_or_insert(why); }
                Ok(Some((surface, layer, layers))) => {
                    if let Some((range, stamp, home)) = cx.images.live_complete_stamps(surface, layer, layers)
                        && let (Some(first), Some(last)) = (stores.first(), stores.last())
                        && first.region.bytes.base == range.base
                        && super::resource::checked_end(last.region.bytes) == super::resource::checked_end(range)
                        && let Err(why) = cx.io.rec.write_image_stamps(*claim, home, stamp)
                    {
                        failure.get_or_insert(why);
                    }
                }
                Ok(None) => {}
            }
            let recorder = cx.io.rec.write_claims()?;
            if let Err(why) = recorder.recorded(*claim, cb, stores, &mut pieces) {
                failure.get_or_insert(why);
            }
        }
        if let Some(why) = failure {
            return Err(why);
        }
        if self.claims.is_empty() {
            return Ok(());
        }
        for piece in &pieces {
            if matches!(piece.store().region.resource, super::resource::Resource::Metadata(_)) {
                super::images::NativeImages::<super::images::NoDiag>::check_recorded_metadata(piece)?;
            }
        }
        if let Some((storage, ticket)) = lookup {
            return cx.io.rec.defer_lookup(super::resolve::validation::DeferredLookup { storage, ticket, writes: pieces });
        }
        let output = temporal.and_then(|program| program.recorded_output(&pieces));
        let ordered_temporal = ordered_temporal.map(|(chain, dispatch)| {
            dispatch.recorded(&pieces).map(|recorded| (chain, recorded))
        }).transpose()?;
        let published = evidence.map(|_| pieces.iter().map(|write| {
            let declaration = write.declaration();
            (declaration.op, declaration.output, write.store().region)
        }).collect::<Vec<_>>());
        let mut ids = Vec::new();
        cx.io.rec.publish_resource_writes(&mut pieces, validation, &mut ids)?;
        for (surface, span, cover) in self.indirect_image_cover {
            cx.images.mark_written_cover(surface.base, span.lo, span.hi, (span.first, span.count), cover);
        }
        if let Some((chain, recorded)) = ordered_temporal {
            chain.lock().published(recorded, &ids)?;
        }
        if let (Some(evidence), Some(published)) = (evidence, published) {
            if published.len() != ids.len() { return Err("dispatch_publication_receipt_count"); }
            for ((op, output, region), &version) in published.into_iter().zip(&ids) {
                evidence.published(op, output, region, version);
            }
        }
        if let (Some(program), Some((writer, positions))) = (temporal, output) {
            let versions: Vec<_> = positions.into_iter().filter_map(|position| ids.get(position)).collect();
            if !versions.is_empty() {
                crate::info!("native temporal candidate: cmd={} store={:#x} versions={:?} camera=unproved",
                    cmd_name(writer.at.cmd()), program.store_key, versions);
            }
        }
        Ok(())
    }
}

/// How an image table's entries are had: read by the CPU (every word of them in the save, or written by a command the CPU has the
/// result of), or resolved on the device before the command (a word of an entry, or the table's own address, is one a shader of
/// the frame wrote: each entry is a job of the resolver, `Job::table_entry`).
pub(super) enum TableRead {
    /// The entries (None: no usable T#) and the entries whose words could not be read, with the name of why.
    Cpu(Vec<Option<Tsharp>>, Vec<(u32, &'static str)>),
    /// The eight words of each entry: known, or the chain the device follows to them.
    Device(Vec<[Src; 8]>),
}

#[derive(Clone, Copy)]
pub enum TableProof {
    Descriptor,
    Resource,
    Shader,
}

/// Replay census of the bounds used by draws and dispatches and of tables refused for lack of one.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TableExtentCounts([u64; 4]);

impl TableExtentCounts {
    const NAMES: [&'static str; 4] = [
        "image_table_extent_descriptor",
        "image_table_extent_resource",
        "image_table_extent_shader",
        "image_table_extent_refused",
    ];

    pub(super) fn merge(&mut self, counts: Self) {
        for (dst, src) in self.0.iter_mut().zip(counts.0) {
            *dst += src;
        }
    }

    pub(super) fn rows(self) -> impl Iterator<Item = (&'static str, u64)> {
        Self::NAMES.into_iter().zip(self.0)
    }
}

pub trait TableCounter: Copy + Default {
    const ENABLED: bool;
    const EMPTY: Self;
    type Proof;

    fn proof(value: impl FnOnce() -> TableProof) -> Self::Proof;
    fn note(&mut self, proof: Result<&Self::Proof, &'static str>);
    fn add(&mut self, other: Self);
    fn take(&mut self) -> Option<TableExtentCounts>;
}

impl TableCounter for () {
    const ENABLED: bool = false;
    const EMPTY: Self = ();
    type Proof = ();

    #[inline(always)]
    fn proof(_: impl FnOnce() -> TableProof) {}

    #[inline(always)]
    fn note(&mut self, _: Result<&(), &'static str>) {}

    #[inline(always)]
    fn add(&mut self, _: Self) {}

    fn take(&mut self) -> Option<TableExtentCounts> { None }
}

impl TableCounter for TableExtentCounts {
    const ENABLED: bool = true;
    const EMPTY: Self = Self([0; 4]);
    type Proof = TableProof;

    #[inline(always)]
    fn proof(value: impl FnOnce() -> TableProof) -> TableProof { value() }

    #[inline(always)]
    fn note(&mut self, proof: Result<&TableProof, &'static str>) {
        match proof {
            Ok(proof) => self.0[*proof as usize] += 1,
            Err(reason) if table_can_be_empty(reason) => self.0[3] += 1,
            Err(_) => {}
        }
    }

    fn add(&mut self, other: Self) { self.merge(other); }

    fn take(&mut self) -> Option<TableExtentCounts> { Some(std::mem::take(self)) }
}

pub(super) fn empty_image_table(addr: u64, hole: &'static str) -> super::issue::taint::StandIn {
    super::issue::taint::StandIn { name: "image_table_empty", hole, addr }
}

pub(super) struct TableSource<P = ()> {
    addr: Addr,
    bias: u64,
    proof: P,
    pub(super) base: u64,
    pub(super) entries: u64,
    residue: u32,
    resource: Option<super::ranges::RecordedBuffer>,
}

/// Whether the descriptor words the spec lookup reads (`dispatch_specs_of`) are read as the arena holds them where an unknown or skipped writer may have
/// touched them, not refused: the reader's `lax` log then keeps each such word, and the dispatch's end counts them unproven as `unrun_writer_read`
/// (`run_observation`, the carry arm that notes taints). G487 (unit N21-DC, fixlist L7): the same rule the dispatch's own reader has
/// (`lax = carry.then_some(..)`): every live call and a `--run-all` replay. A strict replay and a call with no book keep the refusal. Pure.
pub(super) fn spec_reads_carry(unrun: Option<super::issue::seam::BookRef<'_>>) -> bool {
    unrun.is_some_and(|u| u.carry())
}

pub(super) fn table_can_be_empty(reason: &'static str) -> bool {
    matches!(reason, refusal::IMAGE_TABLE_EXTENT | refusal::IMAGE_TABLE_GRID | refusal::IMAGE_TABLE_OUTSIDE_BINDING)
}

pub(super) fn table_source<'a, const OBSERVE: bool, S: TableCounter>(
    guest: &super::guest::GuestReader<'_, OBSERVE, impl Watch>, plan: &'a rdna::analysis::Plan, index: usize, bindings: &super::ranges::RecordedBindings<'a>,
    user: &[u32], code_base: u64, counts: &mut S,
) -> Result<TableSource<S::Proof>, Why> {
    super::issue::allwhy::what_if::wifrange::evaluate_range!(
        guest.watch, "compute.rs::prove_table_source", "table.source.proof",
        "the actual command's table provenance, register values and shader reach", table_source_evaluated,
        guest, plan, index, bindings, user, code_base, counts)
}

#[inline(always)]
pub(super) fn table_source_evaluated<'a, const OBSERVE: bool, S: TableCounter, P: rdna::seal::EvaluationPolicy>(
    guest: &super::guest::GuestReader<'_, OBSERVE, impl Watch>, plan: &'a rdna::analysis::Plan, index: usize, bindings: &super::ranges::RecordedBindings<'a>,
    user: &[u32], code_base: u64, counts: &mut S, evaluation: &mut rdna::seal::Evaluation<'_, P>,
) -> Result<TableSource<S::Proof>, Why> {
    let result = prove_table_source_evaluated::<OBSERVE, S, P>(guest, plan, index, bindings, user, code_base, evaluation);
    if guest.watch.enabled() && result.as_ref().is_err_and(|why| matches!(why.verdict,
        refusal::IMAGE_TABLE_EXTENT | refusal::IMAGE_TABLE_GRID | refusal::DESC_GPU_WRITTEN_TABLE_STORE
        | refusal::DESC_GPU_WRITTEN_LOAD | refusal::UNRUN_WRITER_READ | refusal::DESC_NOT_PROVEN | hole::ARENA_GAP))
        && plan.table_backings.iter().any(|row| row.0 == index)
    {
        super::ranges::observe_missing_backing(guest.watch);
    }
    if S::ENABLED {
        counts.note(result.as_ref().map(|source| &source.proof).map_err(|why| why.verdict));
    }
    rdna::consume_decision!(P, evaluation, "range.table_source.use", result)
}

/// The same guest extent proof, without the native stage's descriptor limit.
pub(super) fn saved_table_source<'a>(
    guest: &super::guest::Guest<'_>, plan: &'a rdna::analysis::Plan, index: usize,
    bindings: &super::ranges::RecordedBindings<'a>, user: &[u32], code_base: u64, backing_sources_known: bool,
) -> Result<TableSource, Why> {
    prove_table_source_with_limit::<false, (), false, _>(guest, plan, index, bindings, user, code_base, backing_sources_known, &mut Evaluation::off())
}

impl<P> TableSource<P> {
    fn device_owned<const OBSERVE: bool>(&self, guest: &super::guest::GuestReader<'_, OBSERVE>) -> bool {
        match &self.addr {
            Addr::Gpu(_) => true,
            Addr::Known(_) => guest.gpu_written(self.base, 32 * self.entries),
        }
    }

    fn entry_sources<const OBSERVE: bool>(
        &self, guest: &super::guest::GuestReader<'_, OBSERVE>, k: u64,
    ) -> Result<[Src; 8], Why> {
        let mut words = [const { Src::Known(0) }; 8];
        for (j, word) in words.iter_mut().enumerate() {
            *word = self.entry_word_source(guest, k, j as u64)?;
        }
        Ok(words)
    }

    #[inline]
    fn entry_word_source<const OBSERVE: bool>(
        &self, guest: &super::guest::GuestReader<'_, OBSERVE>, k: u64, j: u64,
    ) -> Result<Src, Why> {
        let off = 32 * k + 4 * j;
        match &self.addr {
            Addr::Known(_) => guest.word_src(self.base + off),
            Addr::Gpu(c) => {
                if c.ops.len() >= rdna::kernels::RESOLVE_MAX_OPS {
                    return Err(Why::at(super::resolve::refusal::REFUSED, c.base));
                }
                let mut c = c.clone();
                c.ops.push(super::resolve::Op::AlignedDeref32(u32::try_from(self.bias + off)
                    .map_err(|_| Why::at(super::resolve::refusal::REFUSED, c.base))?));
                Ok(Src::Chain(c))
            }
        }
    }

    /// The guest byte range of a table whose pointer is known on the CPU.
    /// A device chain's base is the first pointer read, not the table base.
    pub(super) fn saved_base(&self) -> Option<u64> {
        matches!(self.addr, Addr::Known(_)).then_some(self.base)
    }

    pub(super) fn include_backing(&self, fold: &mut super::ranges::TableBackings, plan: &rdna::analysis::Plan, index: usize) {
        self.include_backing_with(fold, plan, index, ());
    }

    pub(super) fn include_backing_with(&self, fold: &mut super::ranges::TableBackings, plan: &rdna::analysis::Plan, index: usize, watch: impl Watch) {
        super::issue::allwhy::what_if::wifrange::evaluate_range!(watch,
            "compute.rs::TableSource::include_backing", "table.backing.residue_bias",
            "the adopted image table and its declared buffer backing", Self::include_backing_evaluated,
            self, fold, plan, index, watch);
    }

    #[inline(always)]
    pub(super) fn include_backing_evaluated<Q: rdna::seal::EvaluationPolicy>(
        &self, fold: &mut super::ranges::TableBackings, plan: &rdna::analysis::Plan, index: usize,
        watch: impl Watch, evaluation: &mut rdna::seal::Evaluation<'_, Q>,
    ) {
        for &(_, backing, bias) in plan.table_backings.iter().filter(|row| row.0 == index) {
            let delta = backing_bias(bias, self.residue, evaluation);
            if watch.enabled() {
                watch.under_predicate("compute.rs::TableSource::include_backing", || {
                    watch.exact(R::TableBackingBias, delta.is_some(), Some(u64::from(bias)));
                    decisive_table_visit(watch, R::TableBackingBias, 0, "table_backing_bias_checked_add", delta.is_some(), Some(u64::from(bias)));
                    watch.record(R::TableBackingBias, 1, RangeOutcome::Interval {
                        pass_through: u32::MAX - self.residue,
                    }, Some(u64::from(self.residue)), Some("translated_table_residue"));
                });
            }
            if let Some(delta) = delta {
                fold.include_with(backing, delta, self.entries, watch);
                watch.under_predicate("compute.rs::TableSource::include_backing", || {
                    watch.route(R::TableBackingView, self.resource.is_some(), "independent_backing_declaration");
                    decisive_table_visit(watch, R::TableBackingView, 0, "table_backing_has_declaration", self.resource.is_some(), None);
                });
                if let Some(view) = backing_declaration(self.resource, evaluation) {
                    fold.declare_with(backing, self.base, u64::from(delta), view, watch);
                }
            } else {
                fold.include_with(backing, bias, u64::MAX, watch);
            }
        }
        rdna::consume_decision!(Q, evaluation, "range.table_backing.use", ())
    }
}

#[inline(always)]
fn backing_bias<P: rdna::seal::EvaluationPolicy>(
    bias: u32, residue: u32, evaluation: &mut rdna::seal::Evaluation<'_, P>,
) -> Option<u32> {
    match bias.checked_add(residue) {
        Some(delta) => rdna::decide!(P, evaluation, "range.table_backing.bias.accept", Some(delta)),
        None => rdna::decide!(P, evaluation, "range.table_backing.bias.refuse", None),
    }
}

#[inline(always)]
fn backing_declaration<P: rdna::seal::EvaluationPolicy>(
    resource: Option<super::ranges::RecordedBuffer>, evaluation: &mut rdna::seal::Evaluation<'_, P>,
) -> Option<super::ranges::RecordedBuffer> {
    match resource {
        Some(view) => rdna::decide!(P, evaluation, "range.table_backing.view.declared", Some(view)),
        None => rdna::decide!(P, evaluation, "range.table_backing.view.undeclared", None),
    }
}

#[inline]
fn prove_table_source<'a, const OBSERVE: bool, S: TableCounter>(
    guest: &super::guest::GuestReader<'_, OBSERVE, impl Watch>, plan: &'a rdna::analysis::Plan, index: usize, bindings: &super::ranges::RecordedBindings<'a>,
    user: &[u32], code_base: u64,
) -> Result<TableSource<S::Proof>, Why> {
    prove_table_source_evaluated::<OBSERVE, S, rdna::seal::Off>(
        guest, plan, index, bindings, user, code_base, &mut rdna::seal::Evaluation::off(),
    )
}

#[inline(always)]
fn prove_table_source_evaluated<'a, const OBSERVE: bool, S: TableCounter, P: rdna::seal::EvaluationPolicy>(
    guest: &super::guest::GuestReader<'_, OBSERVE, impl Watch>, plan: &'a rdna::analysis::Plan, index: usize, bindings: &super::ranges::RecordedBindings<'a>,
    user: &[u32], code_base: u64, evaluation: &mut rdna::seal::Evaluation<'_, P>,
) -> Result<TableSource<S::Proof>, Why> {
    let watch = guest.watch;
    watch.under_predicate("compute.rs::prove_table_source", || {
        let result = check_table_source::<OBSERVE, S, P>(guest, plan, index, bindings, user, code_base, evaluation);
        if watch.enabled() {
            let (value, reason) = match &result {
                Ok(source) => (Some(source.entries), None),
                Err(why) => (why.addr, Some(why.verdict)),
            };
            watch.record(R::TableProof, 0, RangeOutcome::Exact(result.is_ok()), value, reason);
            decisive_table_visit(watch, R::TableProof, 0, "table_source_proof_result", result.is_ok(), value);
        }
        result
    })
}

fn check_table_source<'a, const OBSERVE: bool, S: TableCounter, P: rdna::seal::EvaluationPolicy>(
    guest: &super::guest::GuestReader<'_, OBSERVE, impl Watch>, plan: &'a rdna::analysis::Plan, index: usize, bindings: &super::ranges::RecordedBindings<'a>,
    user: &[u32], code_base: u64, evaluation: &mut rdna::seal::Evaluation<'_, P>,
) -> Result<TableSource<S::Proof>, Why> {
    prove_table_source_with_limit::<OBSERVE, S, true, P>(guest, plan, index, bindings, user, code_base, true, evaluation)
}

fn prove_table_source_with_limit<'a, const OBSERVE: bool, S: TableCounter, const STAGE_LIMIT: bool, P: rdna::seal::EvaluationPolicy>(
    guest: &super::guest::GuestReader<'_, OBSERVE, impl Watch>, plan: &'a rdna::analysis::Plan, index: usize, bindings: &super::ranges::RecordedBindings<'a>,
    user: &[u32], code_base: u64, backing_sources_known: bool, evaluation: &mut Evaluation<'_, P>,
) -> Result<TableSource<S::Proof>, Why> {
    let res = &plan.resources[index];
    let watch = guest.watch;
    let form = table_source_form(&res.dwords, evaluation);
    let ptr_form = matches!(form, TableForm::Pointer);
    let grid = || res.table.and_then(|pc| plan.table_grids.get(&pc)).copied();
    if watch.enabled() {
        watch.exact(R::TableForm, matches!(res.dwords.len(), 2 | 4), Some(res.dwords.len() as u64));
        watch.exact(R::TableWritten, !res.written, None);
        watch.exact(R::TableGrid, grid().is_some(), grid().map(u64::from));
    }
    let lax_before = guest.lax.map(|l| l.borrow().len());
    let visit_form = |pass| {
        decisive_table_visit(watch, R::TableForm, 0, "table_source_selects_pointer_or_vsharp", pass, Some(res.dwords.len() as u64));
    };
    let (addr, bias, descriptor) = if ptr_form {
        visit_form(true);
        let (addr, bias) = bindings.pointer(guest, &res.dwords, user, code_base)?;
        (addr, u64::from(bias), None)
    } else if let TableForm::Descriptor(prov) = form {
        visit_form(true);
        // A V# whose declared span passes the guest space (`ScalarSpan::Unbounded`) gives no extent of its own: the shader's analysed reach
        // (`proven_extent`) bounds the table (`declared` is None below), and the reach is checked against the space.
        let span = guest.scalar_extent(prov, user, code_base).map_err(|e| {
            if STAGE_LIMIT && e.verdict == refusal::IMAGE_TABLE_EXTENT && res.written {
                Why::at(refusal::DESC_GPU_WRITTEN_TABLE_STORE, e.addr.unwrap_or(0))
            } else {
                e
            }
        })?;
        match span {
            super::guest::ScalarSpan::Bounded(range) => (Addr::Known(range.base), 0, Some(range)),
            super::guest::ScalarSpan::Unbounded { base } => (Addr::Known(base), 0, None),
        }
    } else {
        visit_form(false);
        return Err(Why::new(refusal::IMAGE_TABLE_EXTENT));
    };
    let base = match &addr {
        Addr::Known(a) => {
            let base = biased_table_base(*a, bias, evaluation);
            if watch.enabled() {
                watch.exact(R::TablePointer, base.is_some(), Some(bias));
                decisive_table_visit(watch, R::TablePointer, 0, "biased_table_base_in_guest_space", base.is_some(), Some(bias));
                let max_bias = (super::ranges::GUEST_END - 1).checked_sub(*a);
                watch.record(R::TablePointer, 1, RangeOutcome::UnsignedWindow {
                    lo: u64::from(max_bias.is_none()),
                    hi: max_bias.unwrap_or(0),
                    max: u64::from(u32::MAX),
                }, Some(*a), Some("pointer_base_before_bias"));
            }
            base.ok_or_else(|| Why::at(refusal::IMAGE_TABLE_EXTENT, *a))?
        }
        Addr::Gpu(c) => c.base,
    };
    decisive_table_visit(watch, R::TableWritten, 0, "table_source_is_read_only", !res.written, None);
    // A shader store through the resolved entries forbids the stage's table
    // binding. Saved evidence can still read the descriptor words themselves.
    if STAGE_LIMIT && !table_read_only(res.written, evaluation) {
        let name = if matches!(addr, Addr::Gpu(_)) { refusal::DESC_GPU_WRITTEN_TABLE_STORE } else { refusal::IMAGE_TABLE_WRITTEN };
        return Err(Why::at(name, base));
    }
    let untouched = authoritative_table_source(lax_before, guest.lax.map(|l| l.borrow().len()), evaluation);
    watch.exact(R::TableUntainted, untouched, Some(base));
    decisive_table_visit(watch, R::TableUntainted, 0, "table_source_uses_authoritative_words", untouched, Some(base));
    // (A live call's table words that a skipped writer covers are the game's own memory: carried, counted by the dispatch.)
    if !untouched && !guest.is_live() {
        return Err(Why::at(refusal::IMAGE_TABLE_EXTENT, base));
    }
    let resource = ((STAGE_LIMIT || backing_sources_known) && ptr_form && matches!(addr, Addr::Known(_)))
        .then(|| bindings.target(guest, &res.dwords, user, code_base, base)).flatten();
    let declared = descriptor.map(|r| r.len).or_else(|| resource.and_then(|r| r.remaining(base)));
    let shader = res.proven_extent.map(u64::from);
    if watch.enabled() {
        watch.exact(R::TableExtent, declared.is_some() || shader.is_some(), declared.or(shader));
        let eligible = declared.is_none_or(|len| len >= 32);
        if let Some(len) = declared {
            watch.exact(R::TableNonempty, eligible, Some(len));
        }
        if let Some(residue) = grid() {
            if let Some(len) = declared {
                let rest = len.saturating_sub(u64::from(residue));
                if ptr_form && let Some(reach) = shader {
                    watch.exact(R::TableFits, reach <= rest, Some(reach));
                    watch.record(R::TableFits, 1, RangeOutcome::UnsignedWindow {
                        lo: 0, hi: rest, max: u64::from(u32::MAX),
                    }, Some(rest), Some("remaining_independent_view_bytes"));
                }
            }
        }
    }
    let has_extent = table_source_has_extent(declared, shader, evaluation);
    decisive_table_visit(watch, R::TableExtent, 0, "table_source_has_finite_extent", has_extent, declared.or(shader));
    if !has_extent {
        if watch.enabled() {
            observe_table_source_domain(None, watch);
        }
        return rdna::decide!(P, evaluation, "range.table_source.proof.no_extent", Err(Why::at(refusal::IMAGE_TABLE_EXTENT, base)));
    }
    if let Some(len) = declared {
        decisive_table_visit(watch, R::TableNonempty, 0, "declared_table_view_contains_a_row", len >= 32, Some(len));
    }
    if let Some(len) = declared && !table_has_complete_row(len, evaluation) {
        return Err(Why::at(refusal::IMAGE_TABLE_EMPTY, base));
    }
    let residue = analysed_table_residue(grid(), evaluation);
    decisive_table_visit(watch, R::TableGrid, 0, "table_source_has_analysed_grid", residue.is_some(), residue.map(u64::from));
    let residue = residue.ok_or_else(|| {
        if watch.enabled() {
            observe_table_source_domain(None, watch);
        }
        Why::at(refusal::IMAGE_TABLE_GRID, base)
    })?;
    let base = if matches!(addr, Addr::Known(_)) {
        base + u64::from(residue)
    } else {
        base
    };
    let bias = bias + u64::from(residue);
    let bytes = match declared {
        Some(len) => {
            let remaining = len.saturating_sub(u64::from(residue));
            if ptr_form && let Some(reach) = shader {
                let fits = shader_inside_table_view(reach, remaining, evaluation);
                decisive_table_visit(watch, R::TableFits, 0, "shader_reach_inside_table_view", fits, Some(reach));
                if !fits {
                    return Err(Why::at(refusal::IMAGE_TABLE_OUTSIDE_BINDING, base));
                }
            }
            if ptr_form { shader.unwrap_or(remaining) } else { remaining }
        }
        None => shader.ok_or_else(|| Why::at(refusal::IMAGE_TABLE_EXTENT, base))?,
    };
    if matches!(addr, Addr::Known(_)) {
        super::ranges::guest_range_with(base, bytes, watch).map_err(|_| Why::at(refusal::IMAGE_TABLE_EXTENT, base))?;
    }
    let entries = if STAGE_LIMIT {
        let entries = table_rows_in_extent(bytes, evaluation);
        let whole_rows = bytes / 32;
        decisive_table_visit(watch, R::TableNonempty, 0, "remaining_table_span_contains_a_row", whole_rows != 0, Some(bytes));
        if whole_rows != 0 {
            decisive_table_visit(watch, R::TableCapacity, 0, "nonempty_table_fits_selector_capacity", entries.is_ok(), Some(bytes));
        }
        if watch.enabled() {
            observe_table_source_domain(Some(whole_rows), watch);
        }
        entries.map_err(|name| Why::at(name, base))?
    } else {
        let entries = bytes / 32;
        if !table_has_complete_row(bytes, evaluation) {
            return Err(Why::at(refusal::IMAGE_TABLE_EMPTY, base));
        }
        entries
    };
    let proof = S::proof(|| match (declared, ptr_form) {
        (Some(_), false) => TableProof::Descriptor,
        (Some(_), true) => TableProof::Resource,
        (None, _) => TableProof::Shader,
    });
    rdna::decide!(P, evaluation, "range.table_source.proof.proved",
        Ok(TableSource { addr, bias, proof, base, entries, residue: u32::from(residue), resource }))
}

enum TableForm<'a> {
    Pointer,
    Descriptor(&'a [rdna::analysis::Prov; 4]),
    Unsupported,
}

#[inline(always)]
fn table_source_form<'a, P: rdna::seal::EvaluationPolicy>(
    words: &'a [rdna::analysis::Prov], evaluation: &mut rdna::seal::Evaluation<'_, P>,
) -> TableForm<'a> {
    if words.len() == 2 {
        return rdna::decide!(P, evaluation, "range.table_source.form.pointer", TableForm::Pointer);
    }
    match <&[rdna::analysis::Prov; 4]>::try_from(words) {
        Ok(words) => rdna::decide!(P, evaluation, "range.table_source.form.descriptor", TableForm::Descriptor(words)),
        Err(_) => rdna::decide!(P, evaluation, "range.table_source.form.refuse", TableForm::Unsupported),
    }
}

#[inline(always)]
fn biased_table_base<P: rdna::seal::EvaluationPolicy>(
    base: u64, bias: u64, evaluation: &mut rdna::seal::Evaluation<'_, P>,
) -> Option<u64> {
    match base.checked_add(bias).filter(|&base| base < super::ranges::GUEST_END) {
        Some(base) => rdna::decide!(P, evaluation, "range.table_source.pointer.accept", Some(base & !3)),
        None => rdna::decide!(P, evaluation, "range.table_source.pointer.refuse", None),
    }
}

#[inline(always)]
fn table_read_only<P: rdna::seal::EvaluationPolicy>(written: bool, evaluation: &mut rdna::seal::Evaluation<'_, P>) -> bool {
    if !written {
        rdna::decide!(P, evaluation, "range.table_source.written.accept", true)
    } else {
        rdna::decide!(P, evaluation, "range.table_source.written.refuse", false)
    }
}

#[inline(always)]
fn authoritative_table_source<P: rdna::seal::EvaluationPolicy>(before: Option<usize>, after: Option<usize>, evaluation: &mut rdna::seal::Evaluation<'_, P>) -> bool {
    if before == after {
        rdna::decide!(P, evaluation, "range.table_source.no_substitution.accept", true)
    } else {
        rdna::decide!(P, evaluation, "range.table_source.no_substitution.refuse", false)
    }
}

#[inline(always)]
fn table_source_has_extent<P: rdna::seal::EvaluationPolicy>(declared: Option<u64>, shader: Option<u64>, evaluation: &mut rdna::seal::Evaluation<'_, P>) -> bool {
    if declared.is_some() || shader.is_some() {
        rdna::decide!(P, evaluation, "range.table_source.extent.accept", true)
    } else {
        rdna::decide!(P, evaluation, "range.table_source.extent.refuse", false)
    }
}

#[inline(always)]
fn table_has_complete_row<P: rdna::seal::EvaluationPolicy>(len: u64, evaluation: &mut rdna::seal::Evaluation<'_, P>) -> bool {
    if len >= 32 {
        rdna::decide!(P, evaluation, "range.table_source.nonempty.accept", true)
    } else {
        rdna::decide!(P, evaluation, "range.table_source.nonempty.refuse", false)
    }
}

#[inline(always)]
fn shader_inside_table_view<P: rdna::seal::EvaluationPolicy>(reach: u64, remaining: u64, evaluation: &mut rdna::seal::Evaluation<'_, P>) -> bool {
    if reach <= remaining {
        rdna::decide!(P, evaluation, "range.table_source.inside_binding.accept", true)
    } else {
        rdna::decide!(P, evaluation, "range.table_source.inside_binding.refuse", false)
    }
}

#[inline(always)]
fn analysed_table_residue<P: rdna::seal::EvaluationPolicy>(
    residue: Option<u8>, evaluation: &mut rdna::seal::Evaluation<'_, P>,
) -> Option<u8> {
    match residue {
        Some(value) => rdna::decide!(P, evaluation, "range.table_source.grid.accept", Some(value)),
        None => rdna::decide!(P, evaluation, "range.table_source.grid.refuse", None),
    }
}

#[inline(always)]
fn table_rows_in_extent<P: rdna::seal::EvaluationPolicy>(
    bytes: u64, evaluation: &mut rdna::seal::Evaluation<'_, P>,
) -> Result<u64, &'static str> {
    if !table_has_complete_row(bytes, evaluation) {
        return Err(refusal::IMAGE_TABLE_EMPTY);
    }
    let rows = bytes / 32;
    if rows > u64::from(tr::IMAGE_TABLE_MAX) {
        rdna::decide!(P, evaluation, "range.table_source.rows.capacity", Err(refusal::IMAGE_TABLE_OVER))
    } else {
        rdna::decide!(P, evaluation, "range.table_source.rows.fit", Ok(rows))
    }
}

pub(super) fn table_chain_word(chain: &super::resolve::Chain, offset: u64, watch: impl Watch) -> Result<Src, Why> {
    super::issue::allwhy::what_if::wifrange::evaluate_range!(
        watch, "compute.rs::read_table", "table.read.chain_offset", "the current resolver chain and row word offset",
        table_chain_word_evaluated, chain, offset, watch)
}

#[inline(always)]
pub(super) fn table_chain_word_evaluated<P: rdna::seal::EvaluationPolicy>(
    chain: &super::resolve::Chain, offset: u64, watch: impl Watch, evaluation: &mut rdna::seal::Evaluation<'_, P>,
) -> Result<Src, Why> {
    let result = decide_table_chain_word(chain, offset, watch, evaluation);
    rdna::consume_decision!(P, evaluation, "range.table_chain.use", result)
}

#[inline(always)]
fn table_chain_has_room<P: rdna::seal::EvaluationPolicy>(depth: usize, evaluation: &mut rdna::seal::Evaluation<'_, P>) -> bool {
    if depth < rdna::kernels::RESOLVE_MAX_OPS {
        rdna::decide!(P, evaluation, "range.table_chain.depth.accept", true)
    } else {
        rdna::decide!(P, evaluation, "range.table_chain.depth.refuse", false)
    }
}

#[inline(always)]
fn table_chain_offset<P: rdna::seal::EvaluationPolicy>(
    converted: Result<u32, std::num::TryFromIntError>, evaluation: &mut rdna::seal::Evaluation<'_, P>,
) -> Result<u32, std::num::TryFromIntError> {
    match converted {
        Ok(offset) => rdna::decide!(P, evaluation, "range.table_chain.offset.accept", Ok(offset)),
        Err(error) => rdna::decide!(P, evaluation, "range.table_chain.offset.refuse", Err(error)),
    }
}

#[inline(always)]
fn decide_table_chain_word<P: rdna::seal::EvaluationPolicy>(
    chain: &super::resolve::Chain, offset: u64, watch: impl Watch, evaluation: &mut rdna::seal::Evaluation<'_, P>,
) -> Result<Src, Why> {
    let depth = table_chain_has_room(chain.ops.len(), evaluation);
    let offset_word = u32::try_from(offset);
    if watch.enabled() {
        watch.under_predicate("compute.rs::read_table", || {
            watch.exact(R::TableChain, depth, Some(chain.ops.len() as u64));
            watch.exact(R::TableOffset, offset_word.is_ok(), Some(offset));
            decisive_table_visit(watch, R::TableChain, 0, "table_chain_has_room_for_dereference", depth, Some(chain.ops.len() as u64));
            if depth {
                decisive_table_visit(watch, R::TableOffset, 0, "table_chain_offset_fits_dword", offset_word.is_ok(), Some(offset));
            }
            watch.record(R::TableOffset, 1, RangeOutcome::UnsignedWindow {
                lo: 0, hi: u64::from(u32::MAX), max: u64::MAX,
            }, None, Some("resolver_offset_dword"));
        });
    }
    let refuse = || Why::at(super::resolve::refusal::REFUSED, chain.base);
    if !depth {
        return Err(refuse());
    }
    let mut chain = chain.clone();
    chain.ops.push(super::resolve::Op::AlignedDeref32(table_chain_offset(offset_word, evaluation).map_err(|_| refuse())?));
    Ok(Src::Chain(chain))
}

fn observe_table_source_domain(entry_count: Option<u64>, watch: impl Watch) {
    // RDNA2 ISA Table 45: an image row is a 256-bit T#. table_entries
    // floors the remaining byte count to whole 32-byte rows first.
    let max = u64::from(tr::IMAGE_TABLE_MAX);
    if let Some(entries) = entry_count {
        watch.exact(R::TableNonempty, entries != 0, Some(entries));
        watch.exact(R::TableCapacity, entries <= max, Some(entries));
    }
    watch.record(R::TableNonempty, 1, RangeOutcome::UnsignedWindow { lo: 32, hi: u64::MAX, max: u64::MAX }, None, Some("remaining_bytes"));
    watch.record(R::TableCapacity, 1, RangeOutcome::UnsignedWindow { lo: 0, hi: 32 * (max + 1) - 1, max: u64::MAX }, None, Some("remaining_bytes"));
}

fn observe_table_row_shape(
    words: &[Option<u32>; 8], first: Option<ImageDim>, first_format_unproved: bool,
    desired: Option<ResSpec>, watch: impl Watch,
) {
    let ty = words[3].map(|word| word >> 28);
    let layers = words[4].map(|word| (word & 0x1fff) + 1);
    let format = words[1].map(|word| ((word >> 20) & 0x1ff) as u16);
    // Table 45 TYPE, and the translator's only layer-dependent branch:
    // ImageDim::from_type distinguishes cube from cube array at six faces.
    // Choose exactly one domain per known field; number class is independent.
    let shape = |ty, array| ImageDim::from_type(ty, if array { 7 } else { 6 });
    let dim_pass = |ty, array| shape(ty, array).is_some_and(|dim| first.is_none_or(|first| dim == first));
    let known_shape = ty.zip(layers.map(|layers| layers > 6).or_else(|| ty.filter(|ty| *ty != 11).map(|_| false)));
    if first_format_unproved {
        watch.unknown(R::TableRowDim, "earlier_table_row_format_unproved");
    } else if let Some((ty, array)) = known_shape {
        watch.exact(R::TableRowDim, dim_pass(ty, array), Some(u64::from(ty)));
    } else {
        for (part, array) in [(0, false), (1, true)] {
            if layers.is_some_and(|layers| (layers > 6) != array) { continue; }
            let (encodings, bits, value) = if let Some(ty) = ty {
                (1, u64::from(dim_pass(ty, array)), Some(u64::from(ty)))
            } else {
                let bits = (0..16).filter(|&ty| dim_pass(ty, array)).fold(0, |mask, ty| mask | (1 << ty));
                (16, bits, None)
            };
            watch.record(R::TableRowDim, part, RangeOutcome::Finite { encodings, pass_bits: bits }, value,
                Some(if array { "depth_above_six" } else { "depth_at_most_six" }));
        }
    }
    let Some(desired) = desired else {
        watch.unknown(R::TableRowSpec, "table_store_slot_unproved");
        return;
    };
    let class_match = |dim, format| image_num_class(format).is_ok_and(|class| {
        spec_fits(desired, ResSpec::Image { dim, class, depth: false })
    });
    if let Some(((ty, array), format)) = known_shape.zip(format) {
        let pass = shape(ty, array).is_some_and(|dim| class_match(dim, format));
        watch.exact(R::TableRowSpec, pass, Some(u64::from(format)));
        return;
    }
    // The compatibility guard is a conjunction of dimension and number
    // class. Project each independently so a missing word does not multiply
    // work or erase the known sibling.
    let Some((have_dim, have_class)) = (match desired {
        ResSpec::Image { dim, class, .. } => Some((dim, class)),
        _ => None,
    }) else {
        watch.record(R::TableRowSpec, 0, RangeOutcome::Finite { encodings: 1, pass_bits: 0 }, None, None);
        return;
    };
    for type_code in ty.map_or(0..16, |ty| ty..ty + 1) {
        for (array, depth) in [(false, 6), (true, 7)] {
            if (type_code != 11 && array) || (type_code == 11 && layers.is_some_and(|layers| (layers > 6) != array)) { continue; }
            let dim = ImageDim::from_type(type_code, depth);
            let pass = dim.is_some_and(|dim| dim == have_dim || (dim == ImageDim::Cube && have_dim == ImageDim::CubeArray));
            let part = 1 + u8::from(array);
            watch.record(R::TableRowSpec, part, RangeOutcome::Finite { encodings: 1, pass_bits: u64::from(pass) },
                Some(u64::from(type_code)), Some("table_spec_dimension"));
        }
    }
    let class_pass = |class| have_class == NumClass::Any || have_class == class;
    if let Some(format) = format {
        watch.exact(R::TableRowSpec, image_num_class(format).is_ok_and(class_pass), Some(u64::from(format)));
    } else {
        static CLASSES: std::sync::OnceLock<[[u64; 8]; 4]> = std::sync::OnceLock::new();
        let classes = CLASSES.get_or_init(|| {
            let mut classes = [[0; 8]; 4];
            for format in 0..512u16 {
                if let Ok(class) = image_num_class(format) {
                    let block = usize::from(format / 64);
                    let bit = 1u64 << (format % 64);
                    classes[class.code() as usize][block] |= bit;
                    classes[3][block] |= bit;
                }
            }
            classes
        });
        let class = if have_class == NumClass::Any { 3 } else { have_class.code() as usize };
        for (block, pass_bits) in classes[class].into_iter().enumerate() {
            watch.record(R::TableRowSpec, 3 + block as u8, RangeOutcome::Finite { encodings: 64, pass_bits },
                Some((block * 64) as u64), Some("table_spec_numeric_class"));
        }
    }
}

// AMD RDNA 2 ISA Table 45: FORMAT is the unsigned field at bits 60:52.
// The admission predicate takes one FORMAT and the fixed device offer.
// Every encoding is its own class, including reserved encodings the native
// resolver refuses. No other bits of a T# can change this decision.
const TABLE_FORMAT_BLOCKS: usize = (1 << 9) / u64::BITS as usize;

fn table_format_domain(watch: impl Watch) -> Option<[u64; TABLE_FORMAT_BLOCKS]> {
    let mut blocks = [0; TABLE_FORMAT_BLOCKS];
    for (block, pass_bits) in blocks.iter_mut().enumerate() {
        for bit in 0..u64::BITS {
            let format = block as u16 * u64::BITS as u16 + bit as u16;
            let result = super::images::vkformat::what_if_resolve(format).transpose()?;
            if table_row_format_usable(result, format, watch) {
                *pass_bits |= 1 << bit;
            }
        }
    }
    Some(blocks)
}

fn observe_table_format_domain(watch: impl Watch) {
    #[cfg(test)]
    let blocks = table_format_domain(watch);
    #[cfg(not(test))]
    let blocks = super::super::vk::try_ctx().and_then(|_| {
        // Replay uses one logical device. Reuse the partition once its offer
        // has been observed, and retry if there is no context yet.
        static BLOCKS: std::sync::OnceLock<Option<[u64; TABLE_FORMAT_BLOCKS]>> = std::sync::OnceLock::new();
        *BLOCKS.get_or_init(|| table_format_domain(()))
    });
    if let Some(blocks) = blocks {
        for (block, pass_bits) in blocks.into_iter().enumerate() {
            watch.record(R::TableRowFormat, block as u8, RangeOutcome::Finite { encodings: u64::BITS as u8, pass_bits },
                Some(u64::BITS as u64 * block as u64), None);
        }
    } else {
        watch.unknown(R::TableRowFormat, "table_format_device_offer_unobserved");
    }
}

fn observe_table_format(
    format: Option<u16>, missing_writer: bool, watch: impl Watch,
) -> Option<Result<Option<super::images::vkformat::NativeFormat>, &'static str>> {
    if missing_writer || format.is_none() {
        observe_table_format_domain(watch);
    }
    let format = format?;
    let record = || {
        let result = super::images::vkformat::what_if_resolve(format);
        match result {
            Ok(Some(_)) => watch.exact(R::TableRowFormat, true, Some(u64::from(format))),
            Ok(None) => watch.unknown(R::TableRowFormat, "table_format_device_offer_unobserved"),
            Err(name) => watch.record(R::TableRowFormat, 0, RangeOutcome::Exact(false), Some(u64::from(format)), Some(name)),
        }
        result
    };
    Some(if missing_writer {
        watch.under_proof("skipped_writers_leave_this_dword_unchanged", record)
    } else {
        record()
    })
}

#[inline(always)]
fn read_table_word<const OBSERVE: bool, T>(
    guest: &super::guest::GuestReader<'_, OBSERVE, impl Watch>, dword: usize,
    missing_format_writer: &mut bool, read: impl FnOnce() -> T,
) -> T {
    // Run-all may supply the saved word after an unrun writer. Keep using
    // that sample for replay, and partition the missing writer's FORMAT.
    if guest.watch.enabled() && dword == 1 && let Some(taint) = guest.lax {
        let before = taint.borrow().len();
        let result = read();
        *missing_format_writer = taint.borrow()[before..].iter().any(|&(_, reason)| reason == refusal::UNRUN_WRITER_READ);
        return result;
    }
    read()
}

fn observe_device_table_candidate(
    row: u64, words: &[Option<u32>; 8], format: Option<bool>, watch: impl Watch,
) -> bool {
    // Table 45: T# BASE_ADDRESS is bits 39:0. Any known set bit
    // proves nonzero; both contributing words must prove a null base.
    let lo = words[0];
    let hi = words[1].map(|word| word & 0xff);
    let base = if lo.is_some_and(|word| word != 0) || hi.is_some_and(|word| word != 0) {
        Some(true)
    } else {
        lo.zip(hi).map(|_| false)
    };
    // Every depth encoding of a valid TYPE has a dimension; for cube it
    // selects Cube or CubeArray. The equality with the first usable row
    // still depends on the earlier rows' device bytes.
    let dimensional = words[3].map(|word| ImageDim::from_type(word >> 28, 6).is_some());
    if [base, format, dimensional].contains(&Some(false)) {
        watch.assumed(R::TableRowUsable, 0, false, "device_resolver_reads_dwords", Some(row), Some("image_table_entry"));
        return false;
    }
    watch.under_proof("device_resolver_reads_dwords", || {
        watch.record(R::TableRowUsable, 1, RangeOutcome::Relation {
            domain: "Table 45 BASE_ADDRESS[40],FORMAT[9],TYPE[4],DEPTH[13]; observed earlier row dimension or no earlier view",
            passes_if: "base != 0 && device_offers_format(format) && legal_type(type) && (first_view_absent || dimension(type, depth) == first_view_dimension)",
        }, Some(row), Some("table_row_view_inputs"));
    });
    true
}

pub(super) fn read_table<const OBSERVE: bool, P>(guest: &super::guest::GuestReader<'_, OBSERVE, impl Watch>, source: TableSource<P>, strict: bool) -> Result<TableRead, Why> {
    read_table_with_spec(guest, source, strict, None)
}

fn read_table_with_spec<const OBSERVE: bool, P>(
    guest: &super::guest::GuestReader<'_, OBSERVE, impl Watch>, source: TableSource<P>, strict: bool, spec: Option<ResSpec>,
) -> Result<TableRead, Why> {
    read_table_with_offer(guest, source, strict, spec, super::bindless::observed_table_facts)
}

pub(super) fn read_table_with_offer<const OBSERVE: bool, P>(
    guest: &super::guest::GuestReader<'_, OBSERVE, impl Watch>, source: TableSource<P>, strict: bool, spec: Option<ResSpec>,
    device_offer: impl FnOnce() -> Option<super::bindless::TableFacts>,
) -> Result<TableRead, Why> {
    super::issue::allwhy::what_if::wifrange::evaluate_range!(
        guest.watch, "compute.rs::read_table", "table.read.device", "the consumed table source and its ownership",
        read_table_evaluated, guest, source, strict, spec, device_offer)
}

#[inline(always)]
pub(super) fn read_table_evaluated<const OBSERVE: bool, P, Q: rdna::seal::EvaluationPolicy>(
    guest: &super::guest::GuestReader<'_, OBSERVE, impl Watch>, source: TableSource<P>, strict: bool, spec: Option<ResSpec>,
    device_offer: impl FnOnce() -> Option<super::bindless::TableFacts>, evaluation: &mut rdna::seal::Evaluation<'_, Q>,
) -> Result<TableRead, Why> {
    let watch = guest.watch;
    let result = watch.under_predicate("compute.rs::read_table", || check_table_rows::<OBSERVE, false, _, Q>(guest, source, strict, spec, device_offer, None, evaluation));
    rdna::consume_decision!(Q, evaluation, "range.table_read.use", result)
}

/// Both table readers use this result to admit or reject a complete CPU row.
/// An unobserved offer cannot decide either way.
#[inline(always)]
fn table_row_format_usable(
    result: Result<super::images::vkformat::NativeFormat, &'static str>,
    format: u16,
    watch: impl Watch,
) -> bool {
    table_row_format_evaluated(result, format, watch, &mut rdna::seal::Evaluation::off())
}

#[inline(always)]
fn table_row_format_evaluated<P: rdna::seal::EvaluationPolicy>(
    result: Result<super::images::vkformat::NativeFormat, &'static str>, format: u16, watch: impl Watch,
    evaluation: &mut rdna::seal::Evaluation<'_, P>,
) -> bool {
    let usable = valid_table_row_format(result, evaluation);
    #[cfg(test)]
    decisive_table_visit(watch, R::TableRowFormat, 0, "table_format_resolves_under_device_offer", usable, Some(u64::from(format)));
    #[cfg(not(test))]
    let _ = (format, watch);
    usable
}

#[inline(always)]
fn table_read_route<P: rdna::seal::EvaluationPolicy>(address: &Addr, device_owned: impl FnOnce() -> bool, evaluation: &mut rdna::seal::Evaluation<'_, P>) -> bool {
    if match address { Addr::Gpu(_) => true, Addr::Known(_) => device_owned() } {
        rdna::decide!(P, evaluation, "range.table_read.device.accept", true)
    } else {
        rdna::decide!(P, evaluation, "range.table_read.device.refuse", false)
    }
}

#[inline(always)]
fn valid_table_row_format<P: rdna::seal::EvaluationPolicy>(format: Result<super::images::vkformat::NativeFormat, &'static str>, evaluation: &mut rdna::seal::Evaluation<'_, P>) -> bool {
    if format.is_ok() {
        rdna::decide!(P, evaluation, "range.table_read.format.accept", true)
    } else {
        rdna::decide!(P, evaluation, "range.table_read.format.refuse", false)
    }
}

#[inline(always)]
fn table_row_dimension<P: rdna::seal::EvaluationPolicy>(dim: Option<ImageDim>, first: Option<ImageDim>, evaluation: &mut rdna::seal::Evaluation<'_, P>) -> bool {
    if dim.is_some() && first.is_none_or(|f| Some(f) == dim) {
        rdna::decide!(P, evaluation, "range.table_read.dimension.accept", true)
    } else {
        rdna::decide!(P, evaluation, "range.table_read.dimension.refuse", false)
    }
}

#[inline(always)]
fn table_word_result<T, P: rdna::seal::EvaluationPolicy>(
    word: Result<T, Why>, evaluation: &mut rdna::seal::Evaluation<'_, P>,
) -> Result<T, Why> {
    match word {
        Ok(value) => rdna::decide!(P, evaluation, "range.table_read.word.accept", Ok(value)),
        Err(name) => rdna::decide!(P, evaluation, "range.table_read.word.refuse", Err(name)),
    }
}

#[inline(always)]
fn complete_table_row<T, P: rdna::seal::EvaluationPolicy>(
    row: Option<T>, evaluation: &mut rdna::seal::Evaluation<'_, P>,
) -> Option<T> {
    match row {
        Some(row) => rdna::decide!(P, evaluation, "range.table_read.row.accept", Some(row)),
        None => rdna::decide!(P, evaluation, "range.table_read.row.refuse", None),
    }
}

#[inline(always)]
fn usable_table_row<P: rdna::seal::EvaluationPolicy>(
    t: Tsharp, usable: bool, evaluation: &mut rdna::seal::Evaluation<'_, P>,
) -> Option<Tsharp> {
    if usable {
        rdna::decide!(P, evaluation, "range.table_read.usable.accept", Some(t))
    } else {
        rdna::decide!(P, evaluation, "range.table_read.usable.refuse", None)
    }
}

fn check_table_rows<const OBSERVE: bool, const SEALED: bool, P, Q: rdna::seal::EvaluationPolicy>(
    guest: &super::guest::GuestReader<'_, OBSERVE, impl Watch>, source: TableSource<P>, strict: bool, spec: Option<ResSpec>,
    device_offer: impl FnOnce() -> Option<super::bindless::TableFacts>,
    mut seal: Option<(At, u64, &mut ShadowScope)>,
    evaluation: &mut rdna::seal::Evaluation<'_, Q>,
) -> Result<TableRead, Why> {
    use super::issue::allwhy::what_if::wifrange::selection;
    let watch = guest.watch;
    let survey = watch.surveys_operands();
    let TableSource { addr, bias, base, entries: n, .. } = source;
    // The device's own limits for a table of this many entries (`nonuniform_indexing_missing`, `table_over_update_after_bind_limit`).
    let observed_gate = if survey {
        let offer = device_offer();
        let gate = super::bindless::record_table_gate(n, 0, offer, watch);
        if let Some(offer) = offer {
            // Vulkan Descriptor Indexing. With no sampler slots requested,
            // the two feature bits and maxSampledImages decide all counts.
            let available = offer.nonuniform_sampled && offer.update_after_bind_sampled;
            watch.record(R::TableGate, 1, RangeOutcome::UnsignedWindow {
                lo: u64::from(!available),
                hi: if available { u64::from(offer.max_sampled) } else { 0 },
                max: u64::MAX,
            }, None, Some("sampled_image_descriptor_count"));
        }
        selection::index_domain(n, watch);
        gate.and_then(Result::err)
    } else {
        if SEALED {
            let epoch = seal.as_ref().map_or(0, |(_, epoch, _)| *epoch);
            compute_decision!(@scope seal.as_mut().map(|(at, _, scope)| (*at, &mut **scope)),
                epoch, TABLE_EXTENT, table_extent_allowed_watched(n, watch))
        } else {
            super::bindless::table_gate_watched(n, watch)
        }.map_err(|name| Why::at(name, base))?;
        None
    };
    let on_device = table_read_route(&addr, || guest.gpu_written(base, 32 * n), evaluation);
    watch.route(R::TableDevice, on_device, "device_table_read");
    decisive_table_visit(watch, R::TableDevice, 0, "table_read_uses_device_resolver", on_device, Some(base));
    if on_device {
        let mut entries = Vec::with_capacity(n as usize);
        let mut first_error = observed_gate.map(|name| Why::at(name, base));
        for k in 0..n {
            watch.row(k);
            let mut words: Vec<Src> = Vec::with_capacity(8);
            let mut known = [None; 8];
            let mut missing_format_writer = false;
            for j in 0..8u64 {
                let off = bias + 32 * k + 4 * j;
                let result = read_table_word(guest, j as usize, &mut missing_format_writer, || match &addr {
                    Addr::Known(_) => guest.word_src(base + 32 * k + 4 * j),
                    Addr::Gpu(chain) => table_chain_word(chain, off, watch),
                });
                let result = table_word_result(result, evaluation);
                if survey {
                    let (outcome, value, reason) = match &result {
                        Ok(Src::Known(word)) => {
                            known[j as usize] = Some(*word);
                            (RangeOutcome::Exact(true), Some(u64::from(*word)), None)
                        }
                        Ok(Src::Chain(chain)) => {
                            watch.unknown_payload(R::TableWord, j as u8, Some(chain.base));
                            // Chain construction has succeeded. The payload is
                            // available only to the ordered device reader.
                            (RangeOutcome::Assumed { pass: true, proof: "device_resolver_reads_dword" }, Some(chain.base), None)
                        }
                        Err(why) => (RangeOutcome::Exact(false), why.addr, Some(why.verdict)),
                    };
                    watch.record(R::TableWord, j as u8, outcome, value, reason);
                }
                match result {
                    Ok(word) => words.push(word),
                    Err(why) if survey => { first_error.get_or_insert(why); }
                    Err(why) => return Err(why),
                }
            }
            if survey {
                let format_word = known[1];
                super::images::observe_texture_fields_in(known, None, false, None, watch);
                if missing_format_writer { known[1] = None; }
                observe_table_row_shape(&known, None, false, spec, watch);
                let observed = observe_table_format(format_word.map(|word| ((word >> 20) & 0x1ff) as u16), missing_format_writer, watch);
                let format = match (missing_format_writer, observed) {
                    (false, Some(Ok(Some(_)))) => Some(true),
                    (false, Some(Err(_))) => Some(false),
                    _ => None,
                };
                watch.assumed(R::TableRow, 0, words.len() == 8, "device_resolver_reads_dwords", Some(k), None);
                let candidate = observe_device_table_candidate(k, &known, format, watch);
                selection::slot(k, if candidate { selection::Slot::Unknown } else { selection::Slot::Null }, watch);
            }
            if let Some(row) = complete_table_row(<[Src; 8]>::try_from(words).ok(), evaluation) {
                entries.push(row);
            }
        }
        if let Some(why) = first_error {
            return Err(why);
        }
        return Ok(TableRead::Device(entries));
    }
    let TableSource { base, entries: n, .. } = source;
    let mut entries = Vec::with_capacity(n as usize);
    let mut unread = Vec::new();
    let mut first: Option<ImageDim> = None;
    let mut first_format_unproved = false;
    let mut first_error = observed_gate.map(|name| Why::at(name, base));
    for k in 0..n {
        watch.row(k);
        let a = base + 32 * k;
        let mut d = [0u32; 8];
        let mut known = [None; 8];
        let mut why: Option<&'static str> = None;
        let mut missing_format_writer = false;
        for (j, dw) in d.iter_mut().enumerate() {
            let result = read_table_word(guest, j, &mut missing_format_writer, || {
                let address = a + 4 * j as u64;
                if SEALED {
                    let epoch = seal.as_ref().map_or(0, |(_, epoch, _)| *epoch);
                    compute_decision!(@scope seal.as_mut().map(|(at, _, scope)| (*at, &mut **scope)),
                        epoch, TABLE_WORD, read_cpu_table_word(guest, j as u8, address))
                } else {
                    dispatch_seal::read_cpu_table_word(&mut Evaluation::off(), guest, j as u8, address)
                }
            });
            match table_word_result(result, evaluation) {
                Ok(v) => {
                    *dw = v;
                    if survey { known[j] = Some(v); }
                }
                Err(e) if survey => {
                    why.get_or_insert(e.verdict);
                    if strict || e.verdict == refusal::DESC_NOT_PROVEN { first_error.get_or_insert(e); }
                }
                Err(e) if strict || e.verdict == refusal::DESC_NOT_PROVEN => return Err(e),
                Err(e) => {
                    why = Some(e.verdict);
                    break;
                }
            }
        }
        let t = Tsharp::decode(&d);
        let dim = ImageDim::from_type(t.ty, t.depth);
        let complete = complete_table_row(why.is_none().then_some(()), evaluation).is_some();
        let format_word = known[1];
        let format_unproved = survey && (missing_format_writer || format_word.is_none());
        if survey {
            super::images::observe_texture_fields_in(known, None, false, None, watch);
            watch.exact(R::TableRow, complete, Some(k));
            decisive_table_visit(watch, R::TableRow, 0, "cpu_table_row_has_all_words", complete, Some(k));
            if missing_format_writer { known[1] = None; }
            observe_table_row_shape(&known, first, first_format_unproved, spec, watch);
        }
        // (A T# format the old table maps, or one the native map offers on this device: `vkformat::resolve`, the map the view is made by,
        // so the entry's view carries the format's channel order. Nothing is asked of the device for a format the old table maps.)
        let observed_format = survey.then(|| observe_table_format(format_word.map(|_| t.format), missing_format_writer, watch)).flatten();
        let compatible_dim = |evaluation: &mut rdna::seal::Evaluation<'_, Q>| {
            let matches = table_row_dimension(dim, first, evaluation);
            if !first_format_unproved {
                decisive_table_visit(watch, R::TableRowDim, 0, "table_row_dimension_matches_first_usable_row", matches, Some(u64::from(t.ty)));
            }
            matches
        };
        let usable = if complete && t.base != 0 {
            let resolved = if OBSERVE {
                observed_format.unwrap_or_else(|| super::images::vkformat::observe_resolve(t.format)).transpose()
            } else {
                Some(super::images::vkformat::resolve(t.format))
            };
            match resolved {
                Some(result) => table_row_format_evaluated(result, t.format, watch, evaluation) && compatible_dim(evaluation),
                None if survey => {
                    first_error.get_or_insert_with(|| Why::at("unknown:image_table_format:device_offer", a));
                    false
                }
                None => return Err(Why::at("unknown:image_table_format:device_offer", a)),
            }
        } else {
            false
        };
        if survey {
            let incomplete = !complete || format_unproved || first_format_unproved || matches!(observed_format, Some(Ok(None)));
            if incomplete {
                watch.unknown(R::TableRowUsable, "table_row_inputs_unproved");
            } else {
                watch.exact(R::TableRowUsable, usable, Some(k));
                decisive_table_visit(watch, R::TableRowUsable, 0, "table_row_is_usable_candidate", usable, Some(k));
            }
            let wrong_spec = complete && !format_unproved && spec.is_some_and(|want| {
                // Dispatch only checks the stored spec for candidate rows.
                let verdict = if usable {
                    table_entry_spec(&t, want, watch)
                } else {
                    table_entry_spec(&t, want, ())
                };
                verdict.is_err()
            });
            let slot = if wrong_spec {
                selection::Slot::Null
            } else if incomplete {
                selection::Slot::Unknown
            } else if usable {
                selection::Slot::Candidate
            } else {
                selection::Slot::Null
            };
            selection::slot(k, slot, watch);
            // An earlier row with unresolved admission can determine the
            // first view's dimension even when the saved sample rejects it.
            if first.is_none() && format_unproved && dim.is_some() {
                first_format_unproved = true;
            }
        }
        if usable && first.is_none() {
            first = dim;
        }
        if let Some(why) = why {
            unread.push((k as u32, why));
        }
        entries.push(usable_table_row(t, usable, evaluation));
    }
    if let Some(error) = first_error { return Err(error); }
    Ok(TableRead::Cpu(entries, unread))
}

#[cfg(test)]
pub(super) fn witness_checks(watch: impl Watch) {
    use rdna::analysis::{Plan, Prov, Resource};
    use super::{issue::{allwhy::what_if::wifrange::witnesses::{Memory, WORDS}, arena::RangeSet}, ranges::RecordedBindings};
    let regs = [WORDS as u32, 0, 96, 3 << 28];
    let base = WORDS;
    let mut memory = Memory::new();
    memory.put(base, &[1, 56 << 20, 0, 9 << 28, 0, 0, 0, 0]);
    memory.put(base + 32, &[2, 511 << 20, 0, 9 << 28, 0, 0, 0, 0]);
    memory.put(base + 64, &[3, 48 << 20, 0, 10 << 28, 0, 0, 0, 0]);
    let stale = RangeSet::default();
    let guest = super::guest::GuestReader::<true, _> { arena: &memory, stale: &stale, unrun: None, blanket: false,
        log: None, sub: None, lax: None, watch };
    let table = Resource { kind: ResKind::ImageTable, dwords: (0..4).map(Prov::User).collect(), scalar: true,
        read: true, written: false, formatted: false, atomic: false, table: Some(16), extent: None,
        proven_extent: None, proven_index: 0, proven_voffset: 0, proven_soffset: 0 };
    for (use_grid, written, bytes) in [(true, false, 96), (false, false, 96), (true, true, 96), (true, false, 31), (true, false, u32::MAX)] {
        let mut plan = Plan { resources: vec![Resource { written, ..table.clone() }], ..Default::default() };
        if use_grid { plan.table_grids.insert(16, 0); }
        let bindings = RecordedBindings::new(&plan);
        let source = table_source(&guest, &plan, 0, &bindings, &[regs[0], regs[1], bytes, regs[3]], 0, &mut ());
        assert_eq!(source.is_ok(), use_grid && !written && bytes == 96);
        if let Ok(source) = source {
            let spec = ResSpec::Image { dim: ImageDim::D2, class: NumClass::Float, depth: false };
            let read = read_table_with_spec(&guest, source, true, Some(spec)).unwrap();
            let TableRead::Cpu(entries, _) = read else { panic!("CPU table") };
            assert_eq!(entries.iter().map(Option::is_some).collect::<Vec<_>>(), vec![true, false, false]);
        }
    }
    let mut stale = RangeSet::default();
    stale.add(base + 28, base + 32);
    let device = super::guest::GuestReader::<true, _> { stale: &stale, ..guest };
    let table = TableSource { addr: Addr::Known(base), base, bias: 0, entries: 3, proof: (), resource: None, residue: 0 };
    assert!(matches!(read_table(&device, table, false), Ok(TableRead::Device(_))));
    for (ops, offset, pass) in [(0, 7, true), (0, u64::from(u32::MAX) + 1, false), (rdna::kernels::RESOLVE_MAX_OPS, 0, false)] {
        let chain = super::resolve::Chain { base, ops: vec![super::resolve::Op::Deref32(0); ops] };
        assert_eq!(table_chain_word(&chain, offset, watch).is_ok(), pass);
    }
}

/// Shared by offline enumeration and the cached dispatch analysis. The store separately checks
/// the original 3D float spec. Every use must be a plain, unpacked, non-comparing level-zero
/// sample. A mixed use of one image does not disqualify a different image in the same program.
pub(crate) fn runtime_sampled_images(insts: &[rdna::Inst], plan: &Plan) -> Vec<usize> {
    use rdna::analysis::Prov;
    let known = |p: &Prov| !matches!(p, Prov::Unknown | Prov::Table(..));
    let candidate = |r: &rdna::analysis::Resource| {
        r.kind == ResKind::Image && r.read && !r.written && !r.atomic && r.table.is_none()
            && r.dwords.len() == 8 && r.dwords.iter().all(known)
            && matches!(r.dwords[3], Prov::User(_) | Prov::Mem(..) | Prov::Const(_))
    };
    if !plan.errors.is_empty() || !plan.resources.iter().any(candidate) {
        return Vec::new();
    }
    let mut reads = vec![None::<bool>; plan.resources.len()];
    for ins in insts.iter().filter(|ins| ins.enc == rdna::Enc::Mimg) {
        let Some(&(i, sampler)) = plan.inst_res.get(&ins.pc) else { return Vec::new() };
        let Some(state) = reads.get_mut(i) else { return Vec::new() };
        let valid = ins.name() == Some("image_sample_lz") && ins.mimg_dim() == 2
            && !ins.mimg_a16() && !ins.mimg_d16()
            && sampler.and_then(|s| plan.resources.get(s)).is_some_and(|s| {
                s.kind == ResKind::Sampler && !s.written && s.dwords.len() == 4 && s.dwords.iter().all(known)
            });
        *state = Some(valid && state.unwrap_or(true));
    }
    plan.resources.iter().enumerate().filter_map(|(i, r)| (reads[i] == Some(true) && candidate(r)).then_some(i)).collect()
}

const RUNTIME_IMAGE: ResSpec = ResSpec::Image { dim: ImageDim::D3OrD2, class: NumClass::Float, depth: false };

fn sampled_array(dim: ImageDim) -> u32 {
    tr::bindless_sampled_binding(tr::bindless_dim(dim), NumClass::Float)
}

/// Exactly the two declarations emitted by the bindless translator, in its order. The
/// alternate marker is retained by recipe::dispatch_slots. Neither row works by itself.
fn runtime_rows(analysed: &Analysed, bindless: bool, slots: &ComputeSlots, i: usize) -> bool {
    if !bindless || analysed.runtime_images.binary_search(&i).is_err() {
        return false;
    }
    let main = ResSlot {
        res: i as u32, binding: sampled_array(ImageDim::D3), spec: RUNTIME_IMAGE,
        unsupported: None, address: false, mips: false,
    };
    let alternate = ResSlot { binding: sampled_array(ImageDim::D2), unsupported: Some("image_alt"), ..main };
    slots.res.iter().filter(|s| s.res as usize == i).copied().eq([main, alternate])
}

/// The shader sees the original SGPR TYPE. Never let an unbound substitute or a
/// descriptor of another class/dimension choose the index of a different variable.
fn runtime_dimension(raw: &[u32; 8], t: &Tsharp, actual: ResSpec) -> Option<ImageDim> {
    if raw != &t.raw || t.base == 0 || super::images::is_unbound(raw)
        || super::images::is_unbound_base(t.base) || super::images::is_null_stand_in(t.base)
    {
        return None;
    }
    let dim = match raw[3] >> 28 {
        9 => ImageDim::D2,
        10 => ImageDim::D3,
        _ => return None,
    };
    let expected = ResSpec::Image { dim, class: NumClass::Float, depth: false };
    (actual == expected).then_some(dim)
}

/// Only this subset can be bound without an image-specific sampler object.
/// The image half of the same contract excludes a nonidentity border mapping,
/// nonzero sampler floor and LOD counters. Test once per key insertion.
fn independent_sampler(s: [u32; 4]) -> bool {
    !compare::reads_uses(s) && !super::images::uses_border(&s) && s[3] >> 30 != 3
}

pub(super) fn runtime_pair_key(key: &Key, binding: u32) -> bool {
    match key.purpose {
        Purpose::Sampler => binding == tr::BINDLESS_SAMPLERS
            && key.words[4..] == [0; 4]
            && independent_sampler(key.words[..4].try_into().unwrap()),
        Purpose::Sampled | Purpose::SampledReadOnly => {
            let w = &key.words;
            if !matches!(w[3] >> 28, 9 | 10) || super::images::lod_counter(w).is_some() {
                return false;
            }
            let t = Tsharp::decode(w);
            image_spec(&t).ok().and_then(|want| runtime_dimension(w, &t, want))
                .is_some_and(|dim| sampled_array(dim) == binding)
                && super::images::sampler_lod_floor(w) == 0
                && super::images::vkformat::view_dst_sel(&t) == 0xfac
        }
        _ => false,
    }
}

/// A scalar job can become unnecessary while earlier resources are being bound.
/// Give the ordered reader one opportunity to supply *all* scalar data. Recheck
/// the known portion too, so a changed pointer or payload cannot splice versions.
/// No device waits, raw host reads, or reindexing of other resource jobs.
fn published_pair_loads(
    guest: &super::guest::GuestReader<'_, false, impl Watch>, plan: &Plan, user: &[u32],
    code_base: u64, block: &mut [u32], jobs: &mut Vec<Job>,
) -> bool {
    published_pair_loads_why(guest, plan, user, code_base, block, jobs).is_ok()
}

/// The step a scalar-load publication or a pair retry stopped at, and the index it stopped on (a load, a word or a job).
/// Nothing is accepted or relaxed by naming it: it only says which proof was missing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PairStop {
    step: &'static str,
    at: u32,
}

fn pair_stop(step: &'static str, at: usize) -> PairStop {
    PairStop { step, at: u32::try_from(at).unwrap_or(u32::MAX) }
}

/// `published_pair_loads`, naming the first proof that was missing. The block and the jobs change only on `Ok`.
fn published_pair_loads_why(
    guest: &super::guest::GuestReader<'_, false, impl Watch>, plan: &Plan, user: &[u32],
    code_base: u64, block: &mut [u32], jobs: &mut Vec<Job>,
) -> Result<(), PairStop> {
    use super::resolve::Kind;
    if jobs.is_empty() { return Err(pair_stop("published_no_jobs", 0)); }
    if let Some(i) = jobs.iter().position(|j| j.kind != Kind::Load) { return Err(pair_stop("published_job_not_load", i)); }
    // (A replay's stand-in reader never publishes. A live reader carries a word a skipped writer covers, which is no published word: one
    // carried read inside this proof refuses it by the same name, so a clean command is decided exactly as before.)
    if guest.stands_in() { return Err(pair_stop("published_lax_reader", 0)); }
    let carried = guest.carried_len();
    let mut pending = jobs.iter().peekable();
    let mut values = Vec::new();
    let first = tr::SGPR_DATA_USER as usize;
    for (n, l) in plan.loads.iter().enumerate() {
        let Ok(Addr::Known(ptr)) = guest.chain_ptr(&l.ptr, user, code_base) else {
            return Err(pair_stop("published_load_ptr_unresolved", n));
        };
        let Some(base) = ptr.checked_add(u64::from(l.offset)) else { return Err(pair_stop("published_load_addr_overflow", n)) };
        let start = first + values.len();
        let queued = pending.next_if(|j| j.out as usize == start);
        if queued.is_some_and(|j| j.out2 != l.dwords || j.load_off != l.offset) {
            return Err(pair_stop("published_load_job_shape", n));
        }
        if guest.gpu_written(base, 4 * u64::from(l.dwords)) { return Err(pair_stop("published_load_gpu_written", n)); }
        for i in 0..l.dwords {
            let Some(at) = base.checked_add(4 * u64::from(i)) else { return Err(pair_stop("published_load_addr_overflow", n)) };
            let Ok(word) = guest.word(at) else { return Err(pair_stop("published_load_word_unreadable", n)) };
            if queued.is_none() && block.get(first + values.len()) != Some(&word) {
                return Err(pair_stop("published_load_block_differs", n));
            }
            values.push(word);
        }
    }
    if guest.carried_len() != carried { return Err(pair_stop("published_lax_reader", 0)); }
    let left = pending.count();
    if left > 0 { return Err(pair_stop("published_job_unmatched", left)); }
    let Some(dst) = block.get_mut(first..first + values.len()) else { return Err(pair_stop("published_block_short", values.len())) };
    dst.copy_from_slice(&values);
    jobs.clear();
    Ok(())
}

/// A late retry belongs to this call alone. Live clip epochs cover deferred CP
/// effects, mapping and CPU changes. The arena sequence also counts ordinary
/// and arena-wide GPU writes, even if they retire during the retry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PairReadEpoch {
    recording: u64,
    writes: u64,
    arena: u64,
    clip: (u64, u64, u64),
}

impl PairReadEpoch {
    fn read(cx: &Ctx<'_>, start: u64) -> Option<Self> {
        let writes = cx.io.rec.write_epoch();
        if writes != start { return None; }
        Some(Self { recording: cx.io.rec.recording(), writes,
            arena: cx.io.arena.stencil_copy_stamp(), clip: cx.io.arena.clip_epoch()? })
    }
}

/// Submitting a producer may start another command buffer. Its source
/// memory must still be from the same issue, even after a real GPU wait.
fn pair_source_same_memory(start: PairReadEpoch, now: PairReadEpoch) -> bool {
    now.writes == start.writes && now.arena == start.arena && now.clip == start.clip
}

#[test]
fn pair_source_allows_command_buffer_rollover_but_no_memory_version_change() {
    let before = PairReadEpoch { recording: 4, writes: 3, arena: 2, clip: (5, 6, 7) };
    let next = PairReadEpoch { recording: 5, ..before };
    assert!(pair_source_same_memory(before, next));
    for changed in [PairReadEpoch { arena: 9, ..next }, PairReadEpoch { writes: 4, ..next },
        PairReadEpoch { clip: (8, 6, 7), ..next }, PairReadEpoch { clip: (5, 8, 7), ..next },
        PairReadEpoch { clip: (5, 6, 8), ..next }]
    {
        assert!(!pair_source_same_memory(before, changed));
    }
}

/// Whether the memory of a pending pair source is still the producer's across a wait on it. The recorder wrote nothing meanwhile,
/// and the durable range history proves that no event of any route touched the source bytes, retired or not
/// (`Arena::range_unchanged`): traffic elsewhere in the guest does not count. Without that proof (no history, or one that lost
/// the mark) only an unchanged whole-guest version is accepted (`pair_source_same_memory`).
fn pair_source_stable(start: PairReadEpoch, now: PairReadEpoch, ranged: Option<bool>) -> bool {
    match ranged {
        Some(unchanged) => now.writes == start.writes && unchanged,
        None => pair_source_same_memory(start, now),
    }
}

/// The durable range proof of a pending pair source. None: no mark was taken, or a history lost it.
fn pair_range_unchanged(arena: &dyn Arena, range: GuestRange, mark: Option<RangeMark>) -> Option<bool> {
    arena.range_unchanged(range, mark?)
}

/// The last thing observed of a pending pair source (the producer of the scalar-loaded T#). Attempts are not successes: only
/// `Published` means the producer retired with the source bytes still its alone and the descriptor words read after it agreed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PairLast {
    /// A producer was submitted (or none was) and no wait observed it.
    Unobserved,
    /// The wait observed the producer still unretired or its effects unpublished (the path says which).
    Pending(&'static str),
    /// The producer retired, then an event touched the source bytes.
    Changed,
    /// The producer retired and the bytes held, but the words read after it do not match the selectors the shader branches on.
    Mismatch,
    Published,
}

/// The refusal of a pair whose descriptor could not be read from published data. A producer that is not published is the pending
/// effect of another job (`gpu_read_of_pending_cp_effect`), not a spec of the stored binding that differs.
fn pair_refusal(last: PairLast, base: Option<u64>) -> Why {
    let (verdict, hole) = match last {
        PairLast::Pending(path) => (super::submit::pending::GPU_READ_OF_PENDING_CP_EFFECT, format!("pair_producer_unpublished:{path}")),
        PairLast::Unobserved => (refusal::SPEC_DIFFERS, "pair_producer_unobserved".to_string()),
        PairLast::Changed => (refusal::SPEC_DIFFERS, "pair_source_changed_after_publication".to_string()),
        PairLast::Mismatch => (refusal::SPEC_DIFFERS, "pair_words_differ_after_publication".to_string()),
        PairLast::Published => return Why::new(refusal::SPEC_DIFFERS),
    };
    match base {
        Some(base) => Why::named(verdict, hole, base),
        None => Why { verdict, detail: None, hole, addr: None, span: None },
    }
}

/// A pair source still unpublished at its last observation can only be published later while its bytes and the recorder stay as
/// they were: the poll of the late retry is refused otherwise (`unstable_no_poll`). Say so before the next binding creates more
/// images for a command that cannot be read: None while the wait may still pay off, else the name of what moved.
fn pair_pending_moved(start: PairReadEpoch, now: Option<PairReadEpoch>, ranged: Option<bool>) -> Option<&'static str> {
    match now {
        None => Some("recorder_moved"),
        Some(now) if !pair_source_stable(start, now, ranged) => Some("source_moved"),
        Some(_) => None,
    }
}

#[test]
fn pair_unpublished_producer_is_not_reported_as_a_spec_difference() {
    let pending = pair_refusal(PairLast::Pending("effects"), Some(0x1000));
    assert_eq!(pending.verdict, super::submit::pending::GPU_READ_OF_PENDING_CP_EFFECT);
    assert_eq!(pending.hole, "pair_producer_unpublished:effects");
    assert_eq!(pending.addr, Some(0x1000));
    // Every other end state keeps the spec verdict but names its own cause; none is a success.
    for last in [PairLast::Unobserved, PairLast::Changed, PairLast::Mismatch] {
        let why = pair_refusal(last, None);
        assert_eq!(why.verdict, refusal::SPEC_DIFFERS);
        assert_ne!(why.hole, refusal::SPEC_DIFFERS);
    }
    assert_ne!(PairLast::Pending("effects"), PairLast::Published);
}

#[test]
fn pending_pair_source_is_refused_early_only_when_it_can_no_longer_be_polled() {
    let start = PairReadEpoch { recording: 1, writes: 2, arena: 3, clip: (4, 5, 6) };
    // Untouched source bytes, traffic elsewhere: the late poll may still succeed.
    let busy = PairReadEpoch { recording: 2, arena: 90, clip: (40, 50, 60), ..start };
    assert_eq!(pair_pending_moved(start, Some(start), Some(true)), None);
    assert_eq!(pair_pending_moved(start, Some(busy), Some(true)), None);
    // An image claim by an earlier binding moved the guest-wide epoch (no ranged proof): never polled.
    assert_eq!(pair_pending_moved(start, Some(busy), None), Some("source_moved"));
    assert_eq!(pair_pending_moved(start, Some(start), Some(false)), Some("source_moved"));
    // The recorder wrote since: the producer is not known to be the last writer.
    assert_eq!(pair_pending_moved(start, None, Some(true)), Some("recorder_moved"));
}

#[test]
fn pair_source_wait_ignores_unrelated_traffic_and_refuses_source_events() {
    let start = PairReadEpoch { recording: 1, writes: 2, arena: 3, clip: (4, 5, 6) };
    // Traffic elsewhere moved every whole-guest version; the source bytes were proven untouched: the wait may proceed.
    let busy = PairReadEpoch { recording: 2, writes: 2, arena: 90, clip: (40, 50, 60) };
    assert!(pair_source_stable(start, busy, Some(true)));
    // An event on the source bytes refuses, however quiet the rest of the guest is.
    assert!(!pair_source_stable(start, start, Some(false)));
    assert!(!pair_source_stable(start, busy, Some(false)));
    // The recorder wrote since the producer was submitted: the producer is not known to be the last writer.
    assert!(!pair_source_stable(start, PairReadEpoch { writes: 3, ..busy }, Some(true)));
    // No history: only the unchanged whole-guest version is accepted, as before.
    assert!(!pair_source_stable(start, busy, None));
    assert!(pair_source_stable(start, PairReadEpoch { recording: 9, ..start }, None));
    // An arena without a durable history gives no mark and so no proof.
    use super::issue::allwhy::what_if::wifrange::witnesses::{Memory, WORDS};
    let memory = Memory::new();
    let r = GuestRange { base: WORDS, len: 8 };
    assert!(memory.range_mark().is_none());
    assert_eq!(pair_range_unchanged(&memory, r, None), None);
    assert_eq!(pair_range_unchanged(&memory, r, Some(RangeMark { touched: 1, image: 1, cp: 1, map: 1, copies: 1 })), None);
}

/// Which cursors of a pending pair source's mark are unchanged at `now`, by the names the pair trace gives them. Diagnostic only:
/// a moved range-log, CP, map or CPU cursor need not be an event on the source bytes (those are asked per range), but a moved image
/// epoch refuses guest-wide (`Arena::range_unchanged`: an image write may have no address row yet).
fn pair_mark_same(mark: RangeMark, now: RangeMark) -> [(&'static str, bool); 5] {
    [
        ("pair_source_mark_touched_same", mark.touched == now.touched),
        ("pair_source_mark_image_same", mark.image == now.image),
        ("pair_source_mark_cp_same", mark.cp == now.cp),
        ("pair_source_mark_map_same", mark.map == now.map),
        ("pair_source_mark_copies_same", mark.copies == now.copies),
    ]
}

#[test]
fn pair_mark_names_only_the_cursor_that_moved() {
    let mark = RangeMark { touched: 1, image: 2, cp: 3, map: 4, copies: 5 };
    // Nothing moved: every cursor is reported the same.
    assert!(pair_mark_same(mark, mark).iter().all(|&(_, same)| same));
    // Only an image claim elsewhere: the guest-wide image epoch alone is named.
    let image = pair_mark_same(mark, RangeMark { image: 9, ..mark });
    assert_eq!(image.iter().filter(|(_, same)| !same).map(|(n, _)| *n).collect::<Vec<_>>(), ["pair_source_mark_image_same"]);
    // A range-log event is not mistaken for an image claim.
    let touched = pair_mark_same(mark, RangeMark { touched: 7, ..mark });
    assert_eq!(touched.iter().filter(|(_, same)| !same).map(|(n, _)| *n).collect::<Vec<_>>(), ["pair_source_mark_touched_same"]);
}

/// Find the pending scalar load of the complete paired image. Only the
/// first unresolved hop has an address. Do not infer the table from host bytes.
fn pair_source_range(plan: &Plan, sources: &[rdna::analysis::Prov], jobs: &[Job]) -> Option<GuestRange> {
    use rdna::analysis::Prov;
    use super::resolve::{Kind, Op};
    let Prov::Mem(ptr, first) = sources.first()? else { return None };
    if sources.len() != 8 || !sources.iter().enumerate().all(|(i, src)| {
        matches!(src, Prov::Mem(p, off) if p == ptr && first.checked_add(4 * i as u32) == Some(*off))
    }) { return None; }
    let (_, out) = plan.loads.iter().zip(tr::load_offsets(plan))
        .find(|(l, _)| l.ptr == *ptr && l.offset == *first && l.dwords == 8)?;
    let job = jobs.iter().find(|j| j.kind == Kind::Load && j.out == out && j.out2 == 8 && j.load_off == *first)?;
    let [Src::Chain(chain)] = job.words.as_slice() else { return None };
    let (offset, len) = match chain.ops.first() {
        None => (*first, 32),
        Some(Op::Deref64(at)) => (*at, 8),
        _ => return None,
    };
    let base = chain.base.checked_add(u64::from(offset))?;
    base.checked_add(len)?;
    Some(GuestRange { base, len })
}

/// The GPU chain starts at the first unresolved hop, not necessarily at the
/// user's pointer. Strip the exact suffix and re-read its known prefix.
fn pair_chain_matches(
    guest: &super::guest::GuestReader<'_, false, impl Watch>, mut ptr: &rdna::analysis::Ptr,
    user: &[u32], code_base: u64, base: u64, ops: &[super::resolve::Op],
) -> bool {
    for op in ops.iter().rev() {
        let rdna::analysis::Ptr::Mem(inner, offset) = ptr else { return false };
        if *op != super::resolve::Op::Deref64(*offset) { return false; }
        ptr = inner;
    }
    matches!(guest.chain_ptr(ptr, user, code_base), Ok(Addr::Known(a)) if a == base)
}

/// A producer can retire while the descriptor is being read, after the
/// ordinary scalar retry. Only a complete ordered CPU snapshot can replace
/// the jobs. No resolver, probe receipt or previous dispatch supplies data.
#[cfg(test)]
fn retry_pair_writer(
    guest: &super::guest::GuestReader<'_, false, impl Watch>, plan: &Plan, user: &[u32], code_base: u64,
    sources: &[rdna::analysis::Prov], prior: &[Src], block: &mut [u32], jobs: &mut Vec<Job>,
    start: PairReadEpoch, current: impl FnOnce() -> Option<PairReadEpoch>,
) -> Option<[u32; 8]> {
    retry_pair_writer_why(guest, plan, user, code_base, sources, prior, block, jobs, start, current).ok()
}

/// `retry_pair_writer`, naming the first proof that was missing. The block and the jobs change only on `Ok`.
#[cold]
fn retry_pair_writer_why(
    guest: &super::guest::GuestReader<'_, false, impl Watch>, plan: &Plan, user: &[u32], code_base: u64,
    sources: &[rdna::analysis::Prov], prior: &[Src], block: &mut [u32], jobs: &mut Vec<Job>,
    start: PairReadEpoch, current: impl FnOnce() -> Option<PairReadEpoch>,
) -> Result<[u32; 8], PairStop> {
    use super::resolve::{Kind, Op};
    if guest.stands_in() || !guest.blanket || guest.log.is_some() { return Err(pair_stop("retry_reader_unordered", 0)); }
    let carried = guest.carried_len();
    if jobs.is_empty() { return Err(pair_stop("retry_no_jobs", 0)); }
    if let Some(i) = jobs.iter().position(|j| j.kind != Kind::Load) { return Err(pair_stop("retry_job_not_load", i)); }
    if sources.len() != prior.len() || !matches!(sources.len(), 4 | 8) { return Err(pair_stop("retry_word_count", sources.len())); }
    let mut words = [0; 8];
    for (i, ((src, old), dst)) in sources.iter().zip(prior).zip(&mut words).enumerate() {
        let word = match guest.chain_prov(src, user, code_base) {
            Ok(Val::Known(word)) => word,
            Ok(_) => return Err(pair_stop("retry_word_gpu_written", i)),
            Err(_) => return Err(pair_stop("retry_word_unreadable", i)),
        };
        match old {
            Src::Known(v) if *v == word => {}
            Src::Known(_) => return Err(pair_stop("retry_word_changed", i)),
            Src::Chain(chain) => {
                let rdna::analysis::Prov::Mem(ptr, offset) = src else { return Err(pair_stop("retry_chain_not_memory", i)) };
                let Some((last, ops)) = chain.ops.split_last() else { return Err(pair_stop("retry_chain_empty", i)) };
                if *last != Op::Deref32(*offset) { return Err(pair_stop("retry_chain_other_word", i)); }
                if !pair_chain_matches(guest, ptr, user, code_base, chain.base, ops) { return Err(pair_stop("retry_chain_moved", i)); }
            }
            _ => return Err(pair_stop("retry_word_source_kind", i)),
        }
        *dst = word;
    }
    let mut pending = jobs.iter().peekable();
    for (n, (load, out)) in plan.loads.iter().zip(tr::load_offsets(plan)).enumerate() {
        if let Some(job) = pending.next_if(|j| j.out == out) {
            let [Src::Chain(chain)] = job.words.as_slice() else { return Err(pair_stop("retry_job_not_chain", n)) };
            if !pair_chain_matches(guest, &load.ptr, user, code_base, chain.base, &chain.ops) {
                return Err(pair_stop("retry_job_chain_moved", n));
            }
        }
    }
    let left = pending.count();
    if left > 0 { return Err(pair_stop("retry_job_unmatched", left)); }
    let mut scratch = block.to_vec();
    let mut queued = jobs.clone();
    published_pair_loads_why(guest, plan, user, code_base, &mut scratch, &mut queued)?;
    if guest.carried_len() != carried { return Err(pair_stop("retry_reader_unordered", 0)); }
    if let Some(i) = sources.iter().zip(words).position(|(src, w)| !selector_matches(plan, src, w, &scratch, &queued)) {
        return Err(pair_stop("retry_selector_unproven", i));
    }
    if current() != Some(start) { return Err(pair_stop("retry_epoch_moved", 0)); }
    block.copy_from_slice(&scratch);
    jobs.clear();
    Ok(words)
}

/// Each word must be supplied by the very same full-width scalar load, with
/// no overlapping load that could install a different selector in the shader.
/// The jobs run in the same resolver batch, reading the same memory epoch.
fn paired_device_load(plan: &Plan, sources: &[rdna::analysis::Prov], words: &[Src], jobs: &[Job]) -> bool {
    use rdna::analysis::Prov;
    use super::resolve::{Kind, Op};
    let Some(Prov::Mem(ptr, off)) = sources.first() else { return false };
    if !matches!(sources.len(), 4 | 8) || words.len() != sources.len() { return false; }
    let mut found = false;
    let mut start = tr::SGPR_DATA_USER;
    for l in &plan.loads {
        let n = sources.len() as u32;
        if l.ptr == *ptr && u64::from(*off) < u64::from(l.offset) + 4 * u64::from(l.dwords)
            && u64::from(l.offset) < u64::from(*off) + 4 * u64::from(n)
        {
            if l.offset != *off || l.dwords != n { return false; }
            let Some(job) = jobs.iter().find(|j| j.kind == Kind::Load && j.out == start) else { return false };
            let [Src::Chain(prefix)] = job.words.as_slice() else { return false };
            if job.load_off != *off || job.out2 != n { return false; }
            for (i, (source, word)) in sources.iter().zip(words).enumerate() {
                let Some(at) = off.checked_add(i as u32 * 4) else { return false };
                let Src::Chain(chain) = word else { return false };
                if !matches!(source, Prov::Mem(p, o) if p == ptr && *o == at)
                    || chain.base != prefix.base
                    || chain.ops.split_last() != Some((&Op::Deref32(at), prefix.ops.as_slice()))
                {
                    return false;
                }
            }
            found = true;
        }
        start += l.dwords;
    }
    found
}

/// Word 3 of the T# also controls the shader's branch. For a scalar load, compare
/// every possible copy in the block, including overlapping loads. A queued GPU
/// load cannot prove this value even if the CPU's copy happens to agree.
fn selector_matches(plan: &Plan, source: &rdna::analysis::Prov, word: u32, block: &[u32], jobs: &[Job]) -> bool {
    use rdna::analysis::Prov;
    match source {
        Prov::User(n) => block.get(usize::from(*n)) == Some(&word),
        Prov::Const(x) => *x == word,
        Prov::Mem(ptr, offset) => {
            let mut start = tr::SGPR_DATA_USER;
            let mut found = false;
            for load in &plan.loads {
                if let Some(bytes) = offset.checked_sub(load.offset)
                    && bytes % 4 == 0 && bytes / 4 < load.dwords && load.ptr == *ptr
                {
                    if block.get((start + bytes / 4) as usize) != Some(&word)
                        || jobs.iter().any(|j| j.kind == super::resolve::Kind::Load && j.out == start)
                    {
                        return false;
                    }
                    found = true;
                }
                start += load.dwords;
            }
            found
        }
        _ => false,
    }
}

#[test]
fn runtime_pair_key_requires_the_exact_view_and_plain_sampler() {
    let mut t = [0x1000, 56 << 20, 0, 9 << 28 | 0xfac, 0, 0, 0, 0];
    let d2 = sampled_array(ImageDim::D2);
    let d3 = sampled_array(ImageDim::D3);
    let ok = |t, binding| runtime_pair_key(&Key::tsharp(&t, Purpose::Sampled), binding);
    assert!(ok(t, d2));
    assert!(!ok(t, d3));
    t[3] = 10 << 28 | 0xfac;
    assert!(ok(t, d3));
    assert!(!ok(t, d2));
    assert!(!runtime_pair_key(&Key::tsharp(&t, Purpose::DepthRead), d3));
    for (i, bad) in [(0, 0), (1, 0), (3, 8 << 28 | 0xfac), (3, 10 << 28 | 0x1a4), (5, 1 << 25)] {
        let mut s = t;
        s[i] = bad;
        assert!(!ok(s, d3));
    }
    let s = [0x08007492, 0x00fff000, 0x0af00000, 0x40000000];
    let plain = |s| runtime_pair_key(&Key::ssharp(&s, false, None), tr::BINDLESS_SAMPLERS);
    assert!(plain(s));
    assert!(!plain([s[0] | 4, s[1], s[2], s[3]]));
    assert!(!plain([s[0] | 1 << 20, s[1], s[2], s[3]]));
    assert!(!runtime_pair_key(&Key::ssharp(&s, true, None), tr::BINDLESS_SAMPLERS));
}

#[test]
fn runtime_pair_device_selector_needs_the_same_scalar_chain_and_load() {
    use rdna::analysis::{Prov, Ptr, ScalarLoad};
    use super::resolve::Op;
    let mut plan = Plan::default();
    let ptr = Ptr::Mem(Box::new(Ptr::User(0)), 16);
    plan.loads.push(ScalarLoad { ptr: ptr.clone(), offset: 128, dwords: 8 });
    let sources: Vec<_> = (0..8).map(|i| Prov::Mem(ptr.clone(), 128 + 4 * i)).collect();
    let mut words: Vec<_> = (0..8).map(|i| Src::Chain(Chain { base: 4096, ops: vec![Op::Deref64(16), Op::Deref32(128 + 4 * i)] })).collect();
    let jobs = [Job::load(Src::Chain(Chain { base: 4096, ops: vec![Op::Deref64(16)] }), 128, tr::SGPR_DATA_USER, 8)];
    assert!(paired_device_load(&plan, &sources, &words, &jobs));
    assert!(!paired_device_load(&plan, &sources, &words, &[]));
    words.swap(3, 4);
    assert!(!paired_device_load(&plan, &sources, &words, &jobs));
    words.swap(3, 4);
    plan.loads.push(ScalarLoad { ptr, offset: 140, dwords: 1 });
    assert!(!paired_device_load(&plan, &sources, &words, &jobs));
}

#[test]
fn runtime_pair_published_loads_commit_all_or_nothing() {
    use rdna::analysis::{Ptr, ScalarLoad};
    use super::issue::{allwhy::what_if::wifrange::witnesses::{Memory, WORDS}, arena::RangeSet};
    let mut memory = Memory::new();
    memory.put(WORDS, &[1, 2, 3, 4, 5, 6, 7, 8]);
    let mut stale = RangeSet::default();
    stale.add(WORDS + 28, WORDS + 32);
    let mut plan = Plan::default();
    plan.loads.push(ScalarLoad { ptr: Ptr::User(0), offset: 0, dwords: 8 });
    let offset = tr::SGPR_DATA_USER;
    let mut jobs = vec![Job::load(Src::Chain(Chain { base: WORDS, ops: vec![] }), 0, offset, 8)];
    let mut block = vec![0; offset as usize + 8];
    let guest = super::guest::GuestReader::<false, _> { arena: &memory, stale: &stale, unrun: None, blanket: true,
        log: None, sub: None, lax: None, watch: () };
    let user = [WORDS as u32, 0];
    assert!(!published_pair_loads(&guest, &plan, &user, 0, &mut block, &mut jobs));
    assert_eq!(jobs.len(), 1);
    assert!(block.iter().all(|&w| w == 0));
    let clear = RangeSet::default();
    let guest = super::guest::GuestReader::<false, _> { stale: &clear, ..guest };
    assert!(published_pair_loads(&guest, &plan, &user, 0, &mut block, &mut jobs));
    assert!(jobs.is_empty());
    assert_eq!(&block[offset as usize..], &[1, 2, 3, 4, 5, 6, 7, 8]);
    assert!(!published_pair_loads(&guest, &plan, &user, 0, &mut block, &mut jobs));
}

#[test]
fn runtime_pair_writer_source_names_only_the_pending_hop() {
    use rdna::analysis::{Prov, Ptr, ScalarLoad};
    use super::resolve::Op;
    let ptr = Ptr::Mem(Box::new(Ptr::User(0)), 16);
    let mut plan = Plan::default();
    plan.loads.push(ScalarLoad { ptr: ptr.clone(), offset: 64, dwords: 8 });
    let mut sources: Vec<_> = (0..8).map(|i| Prov::Mem(ptr.clone(), 64 + 4 * i)).collect();
    let job = |base, ops| Job::load(Src::Chain(Chain { base, ops }), 64, tr::SGPR_DATA_USER, 8);
    assert_eq!(pair_source_range(&plan, &sources, &[job(4096, vec![Op::Deref64(16)])]),
        Some(GuestRange { base: 4112, len: 8 }));
    assert_eq!(pair_source_range(&plan, &sources, &[job(8192, vec![])]),
        Some(GuestRange { base: 8256, len: 32 }));
    assert_eq!(pair_source_range(&plan, &sources, &[]), None);
    assert_eq!(pair_source_range(&plan, &sources, &[job(u64::MAX - 64, vec![])]), None);
    assert_eq!(pair_source_range(&plan, &sources, &[job(4096, vec![Op::Deref32(16)])]), None);
    sources.swap(2, 3);
    assert_eq!(pair_source_range(&plan, &sources, &[job(8192, vec![])]), None);
}

#[test]
fn runtime_pair_writer_retry_requires_complete_unchanged_issue() {
    use rdna::analysis::{Prov, Ptr, ScalarLoad};
    use super::issue::{allwhy::what_if::wifrange::witnesses::{Memory, WORDS}, arena::RangeSet};
    use super::resolve::Op;
    let mut memory = Memory::new();
    let data = [1, 2, 3, 9 << 28, 5, 6, 7, 8];
    memory.put(WORDS, &data);
    let root = WORDS + 256;
    memory.put(root + 16, &[WORDS as u32, 0]);
    let user = [root as u32, 0];
    let ptr = Ptr::Mem(Box::new(Ptr::User(0)), 16);
    let mut plan = Plan::default();
    plan.loads.push(ScalarLoad { ptr: ptr.clone(), offset: 0, dwords: 8 });
    let sources: Vec<_> = (0..8).map(|i| Prov::Mem(ptr.clone(), 4 * i)).collect();
    let offset = tr::SGPR_DATA_USER;
    let job = Job::load(Src::Chain(Chain { base: root, ops: vec![Op::Deref64(16)] }), 0, offset, 8);
    let epoch = PairReadEpoch { recording: 1, writes: 2, arena: 3, clip: (4, 5, 6) };
    let clear = RangeSet::default();
    let mut blocked = RangeSet::default();
    blocked.add(WORDS, WORDS + 12);
    let guest = super::guest::GuestReader::<false, _> { arena: &memory, stale: &blocked, unrun: None,
        blanket: true, log: None, sub: None, lax: None, watch: () };
    let mut jobs = vec![job.clone()];
    let mut block = vec![0; offset as usize + 8];
    assert!(!published_pair_loads(&guest, &plan, &user, 0, &mut block, &mut jobs));
    let prior: Vec<_> = sources.iter().map(|p| guest.chain_prov(p, &user, 0).unwrap().src()).collect();
    assert!(matches!(prior[0], Src::Chain(_)) && matches!(prior[3], Src::Known(_)));
    assert!(!selector_matches(&plan, &sources[3], data[3], &block, &jobs));
    let attempt = |stale: &RangeSet, prior: &[Src], mut jobs: Vec<Job>, end: Option<PairReadEpoch>| {
        let guest = super::guest::GuestReader::<false, _> { arena: &memory, stale, unrun: None,
            blanket: true, log: None, sub: None, lax: None, watch: () };
        let before = jobs.clone();
        let mut block = vec![0; offset as usize + 8];
        let result = retry_pair_writer(&guest, &plan, &user, 0, &sources, prior,
            &mut block, &mut jobs, epoch, || end);
        if result.is_none() {
            assert_eq!(jobs, before);
            assert!(block.iter().all(|&w| w == 0));
        } else {
            assert!(jobs.is_empty());
            assert_eq!(&block[offset as usize..], &data);
            assert!(selector_matches(&plan, &sources[3], data[3], &block, &jobs));
        }
        result
    };
    assert_eq!(attempt(&clear, &prior, jobs.clone(), Some(epoch)), Some(data));
    assert_eq!(attempt(&clear, &data.map(Src::Known), jobs.clone(), Some(epoch)), Some(data));
    assert!(attempt(&blocked, &prior, jobs.clone(), Some(epoch)).is_none());
    for end in [None, Some(PairReadEpoch { recording: 2, ..epoch }), Some(PairReadEpoch { writes: 3, ..epoch }),
        Some(PairReadEpoch { arena: 4, ..epoch }), Some(PairReadEpoch { clip: (4, 5, 7), ..epoch })]
    {
        assert!(attempt(&clear, &prior, jobs.clone(), end).is_none());
    }
    let mut altered = prior.clone();
    altered.swap(0, 1);
    assert!(attempt(&clear, &altered, jobs.clone(), Some(epoch)).is_none());
    altered = prior.clone();
    altered[3] = Src::Known(10 << 28);
    assert!(attempt(&clear, &altered, jobs.clone(), Some(epoch)).is_none());
    let mut other = job;
    other.words = vec![Src::Chain(Chain { base: root + 4, ops: vec![Op::Deref64(16)] })];
    assert!(attempt(&clear, &prior, vec![other], Some(epoch)).is_none());
    jobs.push(Job::sampler(vec![Src::Known(0); 4], 64, 1));
    assert!(attempt(&clear, &prior, jobs, Some(epoch)).is_none());
}

#[test]
fn runtime_pair_writer_retry_names_the_missing_proof_and_changes_nothing_on_refusal() {
    use rdna::analysis::{Prov, Ptr, ScalarLoad};
    use super::issue::{allwhy::what_if::wifrange::witnesses::{Memory, WORDS}, arena::RangeSet};
    use super::resolve::Op;
    let mut memory = Memory::new();
    let data = [1, 2, 3, 9 << 28, 5, 6, 7, 8];
    memory.put(WORDS, &data);
    let root = WORDS + 256;
    memory.put(root + 16, &[WORDS as u32, 0]);
    let user = [root as u32, 0];
    let ptr = Ptr::Mem(Box::new(Ptr::User(0)), 16);
    let mut plan = Plan::default();
    plan.loads.push(ScalarLoad { ptr: ptr.clone(), offset: 0, dwords: 8 });
    let sources: Vec<_> = (0..8).map(|i| Prov::Mem(ptr.clone(), 4 * i)).collect();
    let offset = tr::SGPR_DATA_USER;
    let job = Job::load(Src::Chain(Chain { base: root, ops: vec![Op::Deref64(16)] }), 0, offset, 8);
    let epoch = PairReadEpoch { recording: 1, writes: 2, arena: 3, clip: (4, 5, 6) };
    let clear = RangeSet::default();
    let mut blocked = RangeSet::default();
    blocked.add(WORDS + 12, WORDS + 16);
    fn reader<'a>(arena: &'a Memory, stale: &'a RangeSet) -> super::guest::GuestReader<'a, false, ()> {
        super::guest::GuestReader::<false, _> { arena, stale, unrun: None, blanket: true, log: None, sub: None, lax: None, watch: () }
    }
    let guest = reader(&memory, &clear);
    let prior: Vec<_> = sources.iter().map(|p| guest.chain_prov(p, &user, 0).unwrap().src()).collect();
    let attempt = |stale: &RangeSet, prior: &[Src], jobs: Vec<Job>, end: Option<PairReadEpoch>| {
        let guest = reader(&memory, stale);
        let mut jobs = jobs;
        let before = jobs.clone();
        let mut block = vec![0; offset as usize + 8];
        let result = retry_pair_writer_why(&guest, &plan, &user, 0, &sources, prior, &mut block, &mut jobs, epoch, || end);
        if result.is_err() {
            assert_eq!(jobs, before);
            assert!(block.iter().all(|&w| w == 0));
        }
        result
    };
    // Positive: every proof holds.
    assert_eq!(attempt(&clear, &prior, vec![job.clone()], Some(epoch)), Ok(data));
    // Negative controls: each missing proof is named and nothing is accepted.
    assert_eq!(attempt(&blocked, &prior, vec![job.clone()], Some(epoch)), Err(pair_stop("retry_word_gpu_written", 3)));
    assert_eq!(attempt(&clear, &prior, vec![job.clone()], None), Err(pair_stop("retry_epoch_moved", 0)));
    let mut altered = prior.clone();
    altered[3] = Src::Known(10 << 28);
    assert_eq!(attempt(&clear, &altered, vec![job.clone()], Some(epoch)), Err(pair_stop("retry_word_changed", 3)));
    assert_eq!(attempt(&clear, &prior, Vec::new(), Some(epoch)), Err(pair_stop("retry_no_jobs", 0)));
    let sampler = Job::sampler(vec![Src::Known(0); 4], 64, 1);
    assert_eq!(attempt(&clear, &prior, vec![job.clone(), sampler], Some(epoch)), Err(pair_stop("retry_job_not_load", 1)));
    let mut other = job.clone();
    other.words = vec![Src::Chain(Chain { base: root + 4, ops: vec![Op::Deref64(16)] })];
    assert_eq!(attempt(&clear, &prior, vec![other], Some(epoch)), Err(pair_stop("retry_job_chain_moved", 0)));
    // The publication step names the load whose bytes the device still owns, and leaves the block alone.
    let mut jobs = vec![job];
    let mut block = vec![0; offset as usize + 8];
    let stale = { let mut s = RangeSet::default(); s.add(WORDS + 28, WORDS + 32); s };
    let held = reader(&memory, &stale);
    assert_eq!(published_pair_loads_why(&held, &plan, &user, 0, &mut block, &mut jobs), Err(pair_stop("published_load_gpu_written", 0)));
    assert!(block.iter().all(|&w| w == 0) && jobs.len() == 1);
}

#[test]
fn runtime_pair_images_reject_changed_descriptor_and_device_selector() {
    use rdna::analysis::{Prov, Ptr, ScalarLoad};
    let mut raw = [0x1000, 56 << 20, 0, 9 << 28, 0, 0, 0, 0];
    let t = Tsharp::decode(&raw);
    let spec = image_spec(&t).unwrap();
    assert_eq!(runtime_dimension(&raw, &t, spec), Some(ImageDim::D2));
    raw[3] = 10 << 28;
    assert_eq!(runtime_dimension(&raw, &t, spec), None);

    let mut plan = Plan::default();
    plan.loads.push(ScalarLoad { ptr: Ptr::User(0), offset: 128, dwords: 8 });
    let source = Prov::Mem(Ptr::User(0), 140);
    let start = tr::SGPR_DATA_USER;
    let mut block = vec![0; start as usize + 8];
    block[start as usize + 3] = raw[3];
    assert!(selector_matches(&plan, &source, raw[3], &block, &[]));
    assert!(!selector_matches(&plan, &source, t.raw[3], &block, &[]));
    let pending = Job::load(Src::Known(0), 128, start, 8);
    assert!(!selector_matches(&plan, &source, raw[3], &block, &[pending]));
}

/// Whether an image of spec `have` (the T#'s own, `image_spec`) is one the stored translation's spec `want` takes: the same spec, or a
/// spec of no one class (`NumClass::Any`) of the same dimension (the shader picks the variable of the view's class).
pub fn spec_fits(want: ResSpec, have: ResSpec) -> bool {
    // A cube T# is read through the cube array the one form names (the view of a cube is a cube array view: one layer of six faces).
    let have = match (want, have) {
        (ResSpec::Image { dim: ImageDim::CubeArray, .. }, ResSpec::Image { dim: ImageDim::Cube, class, depth }) => ResSpec::Image { dim: ImageDim::CubeArray, class, depth },
        _ => have,
    };
    // The depth flag is the code's: a program that samples the image with a depth comparison has it set (`wholeset::image_choices`),
    // and a T#'s own spec (`image_spec`) never does, since no field of a T# says how the code samples it. A dispatch whose program
    // compares through a sampler binds the comparing form of its S# (`compare.rs`), and the image store reads the image as a depth
    // format for the use (`ImageUses::compared`).
    let depth_ok = |want: bool, have: bool| want == have || (want && !have);
    match (want, have) {
        (ResSpec::Image { dim, class: NumClass::Any, depth }, ResSpec::Image { dim: d, depth: dp, .. }) => dim == d && depth_ok(depth, dp),
        (ResSpec::Image { dim, class, depth }, ResSpec::Image { dim: d, class: c, depth: dp }) => dim == d && class == c && depth_ok(depth, dp),
        _ => want == have,
    }
}

/// How a plain image resource's T# fits the spec the stored program has for it (`plain_image_fit`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PlainFit {
    /// The T#'s own spec is the stored one, or one it fits (`spec_fits`).
    Fits,
    /// A 2D T# read by a stored 2D-array form: the one-layer 2D-array view of its layer (`ImageUses::array_form`).
    ArrayOf2D,
    /// A 2D T# the stored form reads as a 2D array where a slice of the code is neither proven 0 nor checked: `image_type_not_dim`.
    Unguarded,
    No,
}

/// Whether the T# of a plain image resource (`have`, `image_spec`) is one the stored program's spec `slot` takes. The same rule as an
/// image table's entries (`spec_fits`: the same spec, a spec of no one class of the same dimension, a cube read as the cube array),
/// and a 2D T# the stored program reads as a 2D array is the one-layer 2D-array view of its layer where the code names only DIM 5
/// (`rdna::translate::array_view_of_2d`; every slice the code does not prove is 0 takes Vulkan's layer clamp, `translate::mem::slice_clamp`). Any other pair is a different spec. Cost: a compare per image; the code's facts only for a
/// 2D T# on a 2D-array spec.
pub fn plain_image_fit(slot: ResSpec, have: ResSpec, facts: Option<&rdna::translate::MimgFacts>) -> PlainFit {
    if spec_fits(slot, have) {
        return PlainFit::Fits;
    }
    match (slot, have) {
        (ResSpec::Image { dim: ImageDim::D2Array, .. }, ResSpec::Image { dim: ImageDim::D2, class, depth }) if spec_fits(slot, ResSpec::Image { dim: ImageDim::D2Array, class, depth }) => {
            match facts {
                Some(f) if rdna::translate::array_view_of_2d(ImageDim::D2, f) => PlainFit::ArrayOf2D,
                _ => PlainFit::Unguarded,
            }
        }
        _ => PlainFit::No,
    }
}

/// The dimension a T# of another dimension than the stored form is viewed as (a `PlainFit::No` of `plain_image_fit` that is a view): the stored form's, where its
/// spec takes the T#'s image as that dimension (the same class and depth rule, `spec_fits`), the code's facts name that dimension, Vulkan makes the view
/// (`translate::declared_view_offered`) and the engine builds it (`images::view_form_built`). The form is then `ViewForm::As(dim)` of the dispatch's use of the T#
/// (`tsharp::viewform::form_view` makes the view). Pure over the device's `offer` (`images::view_offer`): the same answer on every device that offers the same, a
/// made-up report in a test. A separate answer from `PlainFit` so the shader store's enumeration (`wholecover`) keeps the fits it has.
pub fn plain_image_view(slot: ResSpec, have: ResSpec, facts: Option<&rdna::translate::MimgFacts>, offer: &rdna::translate::ViewOffer) -> Option<ImageDim> {
    let (ResSpec::Image { dim: want, .. }, ResSpec::Image { dim: own, class, depth }) = (slot, have) else { return None };
    if want == own || !spec_fits(slot, ResSpec::Image { dim: want, class, depth }) {
        return None;
    }
    match rdna::translate::declared_view_offered(own, facts?, offer) {
        Ok(declared) if declared == want && super::images::view_form_built(own, want) => Some(want),
        _ => None,
    }
}

/// G487 carry (units N21-DC and N20-DC2, fixlist L13d): the view of the T#'s image as the stored form's dimension where `plain_image_view` made none for want of the
/// code's facts (`MimgFacts`), and the pair is one Vulkan has a view for and THE DEVICE OFFERS for this use (`view_need`, then `offer`, a made-up report in a test):
/// a plain pair always, a cube-compatible pair (2D array as a cube or cube array) with `imageCubeArray` (`offer.cube_array`, as `declared_view_offered` asks), a 3D
/// image as 2D with `sampler2DViewOf3D` for a sampled read or `image2DViewOf3D` for a stored one (`stored`: some use of the resource writes it). The stored program's
/// own spec is the code's declared dimension, so the facts only confirm what the spec says; the view's own refusals stay with the bind (`viewform::form_view`: a layer
/// count that is no multiple of 6, one level of a 3D read as 2D). The class and depth rule is `plain_image_view`'s (`spec_fits`). A view of the same image, never a copy.
/// The caller counts the dispatch unproven (`resource_spec_differs`). None where no view exists or the device does not offer it: the pair is then `volume_shadow_needed`'s
/// (3D as 2D or 2D array) or a different spec (Vulkan Table 2). Pure; a compare per image of a different dimension. Cost: nothing per frame.
pub fn plain_image_view_carried(slot: ResSpec, have: ResSpec, stored: bool, offer: &rdna::translate::ViewOffer) -> Option<ImageDim> {
    use rdna::translate::ViewNeed;
    let (ResSpec::Image { dim: want, .. }, ResSpec::Image { dim: own, class, depth }) = (slot, have) else { return None };
    if want == own || !spec_fits(slot, ResSpec::Image { dim: want, class, depth }) {
        return None;
    }
    let offered = match rdna::translate::view_need(own, want) {
        Some(ViewNeed::Plain) => true,
        Some(ViewNeed::CubeCompatible) => offer.cube_array,
        Some(ViewNeed::TwoDOfThreeD) => if stored { offer.storage_2d_of_3d } else { offer.sampled_2d_of_3d },
        None => false,
    };
    (offered && super::images::view_form_built(own, want)).then_some(want)
}

/// Fixlist L13d (unit N20-DC2): a 3D image the stored program reads as 2D or as a 2D array where Vulkan has no descriptor view of the volume, so the engine's own
/// image in the declared type is the PC way. The dimension of that image (`D2`, or `D2Array` with one layer per slice) where:
/// * the read is as a 2D array (`D3` as `D2Array`): Vulkan forbids a 2D-array view of a 3D image in any descriptor (VUID-VkDescriptorImageInfo-imageView-06712), whatever the
///   device offers; or
/// * the read is as 2D and the device does not offer the descriptor the use asks (`sampler2DViewOf3D` for a sampled read, `image2DViewOf3D` for a stored one), or the T# has
///   more than one level (a 2D view of a 3D image has one level: `plain_image_view_carried` would answer a view that `form_view` refuses).
/// The class and depth rule is `plain_image_view`'s (`spec_fits`). None for every other pair and for a 2D read the device offers one level of (that is the view). Pure over the
/// device report in `offer`. The copy is `vkCmdCopyImage` between the volume and the shadow (Vulkan 1.1 maintenance1: depth slices map to layers, `extent.depth` the
/// layer count), again only when the volume changed.
pub fn volume_shadow_needed(slot: ResSpec, have: ResSpec, stored: bool, levels: u32, offer: &rdna::translate::ViewOffer) -> Option<ImageDim> {
    let (ResSpec::Image { dim: want, .. }, ResSpec::Image { dim: ImageDim::D3, class, depth }) = (slot, have) else { return None };
    if !matches!(want, ImageDim::D2 | ImageDim::D2Array) || !spec_fits(slot, ResSpec::Image { dim: want, class, depth }) {
        return None;
    }
    let viewable = want == ImageDim::D2 && levels <= 1 && if stored { offer.storage_2d_of_3d } else { offer.sampled_2d_of_3d };
    (!viewable).then_some(want)
}

/// How a number-class mismatch between the stored program's image spec and the bound T# (`spec_fits` said no on the class alone, dimension and depth equal) is
/// given the PS5's result the PC way (unit N20-DC2, fixlist L13d, diagnosis section 3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClassRoute {
    /// Not a class mismatch the engine can serve: another dimension, a class that fits, or an atomic on a format RDNA2 defines no atomic for.
    None,
    /// A 32-bit atomic on a one-channel 32-bit T# of another class: a view of the same image in this format (R32_UINT or R32_SINT, STORAGE_IMAGE_ATOMIC in Vulkan's required
    /// format tables), the image made with MUTABLE_FORMAT and `VkImageFormatListCreateInfo { R32_SFLOAT, R32_UINT, R32_SINT }` (keeps driver compression). The atomic works on
    /// the 32-bit word, as the hardware's does: exact.
    AtomicView(vk::Format),
    /// A filtered sample (float program) of an integer T#: a UNORM or FLOAT view would change the values (255 as R8_UINT is not 1.0), so the form is the store form of the T#'s
    /// own class with a NEAREST filter (Vulkan has no linear filter for integer formats). No source says what the PS5 returns for it: best evidence (G391), counted.
    FilteredInteger(NumClass),
}

/// The 32-bit one-channel formats a 32-bit atomic can address in another class.
fn is_r32_one_channel(format: vk::Format) -> bool {
    matches!(format, vk::Format::R32_SFLOAT | vk::Format::R32_UINT | vk::Format::R32_SINT)
}

/// Which `ClassRoute` the stored spec `slot` gives the T# of spec `have` and Vulkan format `format` (None: the format is none the engine knows), by the code's
/// `atomic` class (`MimgFacts::atomic`). Pure; cost: a compare per image whose class differs. The class of every value: a spec of no one class fits (`spec_fits`);
/// Float, Uint, Sint (and Any) against each other are every pair.
pub fn class_route(slot: ResSpec, have: ResSpec, atomic: Option<NumClass>, format: Option<vk::Format>) -> ClassRoute {
    let (ResSpec::Image { dim, class: wanted, depth }, ResSpec::Image { dim: d, class: held, depth: dp }) = (slot, have) else { return ClassRoute::None };
    if dim != d || depth != dp || wanted == held || wanted == NumClass::Any {
        return ClassRoute::None;
    }
    match (wanted, atomic) {
        (NumClass::Uint | NumClass::Sint, Some(class)) if class == wanted && format.is_some_and(is_r32_one_channel) => {
            ClassRoute::AtomicView(if wanted == NumClass::Uint { vk::Format::R32_UINT } else { vk::Format::R32_SINT })
        }
        (NumClass::Uint | NumClass::Sint, Some(_)) => ClassRoute::None,
        (NumClass::Float, None) if matches!(held, NumClass::Uint | NumClass::Sint) => ClassRoute::FilteredInteger(held),
        _ => ClassRoute::None,
    }
}

/// Native binding for a stored image spec that differs from its T#.
pub fn served_form(volume: Option<ImageDim>, class: ClassRoute, view_built: bool) -> Result<Option<super::issue::seam::ViewForm>, &'static str> {
    use super::issue::seam::ViewForm;
    if let Some(dim) = volume {
        return Ok(Some(match class {
            ClassRoute::AtomicView(format) => ViewForm::ShadowClass(dim, format),
            ClassRoute::FilteredInteger(_) => return Err("class_view_unbuilt"),
            ClassRoute::None => ViewForm::Shadow(dim),
        }));
    }
    if view_built {
        return Ok(None);
    }
    match class {
        ClassRoute::None => Ok(None),
        ClassRoute::AtomicView(format) => Ok(Some(ViewForm::Class(format))),
        ClassRoute::FilteredInteger(_) => Err("class_view_unbuilt"),
    }
}

/// Evaluate the class of a volume atomic in the 2D shape it declares.
fn dispatch_class_form(slot: ResSpec, have: ResSpec, atomic: Option<NumClass>, format: Option<vk::Format>) -> (ClassRoute, Option<ImageDim>) {
    if let (ResSpec::Image { dim: dim @ (ImageDim::D2 | ImageDim::D2Array), .. },
        ResSpec::Image { dim: ImageDim::D3, class, depth }) = (slot, have)
    {
        let class = class_route(slot, ResSpec::Image { dim, class, depth }, atomic, format);
        (class, (!matches!(class, ClassRoute::None)).then_some(dim))
    } else {
        (class_route(slot, have, atomic, format), None)
    }
}

// Existing sampler floor values are unsigned 4.8 LODs (12 bits). The high bit
// distinguishes a lower bound from the existing clamp to one exact mip.
const SHADOW_SAMPLER_LOWER_BOUND: u16 = 1 << 15;

fn shadow_sampler_words(mut words: [u32; 4], floor: u16) -> ([u32; 4], u16) {
    if floor & SHADOW_SAMPLER_LOWER_BOUND == 0 {
        return (words, floor);
    }
    let floor = u32::from(floor & !SHADOW_SAMPLER_LOWER_BOUND);
    let min = (words[1] & 0xfff).max(floor);
    let max = ((words[1] >> 12) & 0xfff).max(min);
    words[1] = (words[1] & !0xff_ffff) | (max << 12) | min;
    (words, 0)
}

#[cfg(test)]
#[test]
fn volume_shadow_sampler_floor_keeps_other_sampler_bits_and_the_existing_maximum() {
    let words = [19, 0x5a00_0000 | (0x400 << 12) | 0x80, 128, 256];
    let floor = SHADOW_SAMPLER_LOWER_BOUND | 0x100;
    assert_eq!(shadow_sampler_words(words, 0), (words, 0));
    assert_eq!(shadow_sampler_words(words, 0x200), (words, 0x200));
    assert_eq!(shadow_sampler_words(words, floor), ([19, 0x5a00_0000 | (0x400 << 12) | 0x100, 128, 256], 0));
    assert_eq!(shadow_sampler_words(words, SHADOW_SAMPLER_LOWER_BOUND | 0x600),
        ([19, 0x5a00_0000 | (0x600 << 12) | 0x600, 128, 256], 0));
}

fn writes_shadow_home(home: vk::Image, bindings: &[(Surface, bool)]) -> bool {
    bindings.iter().any(|(surface, write)| *write && surface.image == home)
}

#[cfg(test)]
#[test]
fn volume_shadow_write_refuses_a_second_writer_of_the_original_image() {
    use ash::vk::Handle;
    let home = Surface {
        base: 0x5000,
        image: vk::Image::from_raw(1),
        view: vk::ImageView::from_raw(10),
        format: vk::Format::R32_UINT,
        extent: vk::Extent3D { width: 16, height: 16, depth: 4 },
        aspect: vk::ImageAspectFlags::COLOR,
        image_aspect: vk::ImageAspectFlags::COLOR,
    };
    let shadow = Surface { image: vk::Image::from_raw(2), view: vk::ImageView::from_raw(11), ..home };
    assert!(!writes_shadow_home(home.image, &[(shadow, true)]));
    assert!(!writes_shadow_home(home.image, &[(home, false), (shadow, true)]));
    assert!(writes_shadow_home(home.image, &[(home, true), (shadow, true)]));
}

fn dispatch_image_write_back(surface: Surface, writes: &[super::images::shadow::WriteBack]) -> Option<super::images::shadow::WriteBack> {
    writes.iter().copied().find(|write| write.shadow.view == surface.view)
}

/// Unit N20-DC3, item 5 (G398): `class_route` over EVERY T# format the store admits, against an oracle of the rule from the facts alone (the class of the T#'s format, the code's atomic
/// class, the format's size). Every pair of (stored class, atomic class) is asked for each. The invariants every route must keep: an atomic view only on a 32-bit one-channel
/// format, in the atomic's own class and a format of the T#'s compatibility class (a legal `MUTABLE_FORMAT` view); a filtered integer only for a float program on an integer T#
/// with no atomic. Must change nothing: the same class, and a program of no one class, are never a route, for any format. Coverage: formats with no admitted image encoding are
/// skipped by name (`image_num_class` refuses them before a bind); the three 32-bit one-channel formats are all met.
#[cfg(test)]
#[test]
fn class_route_over_every_t_sharp_format_keeps_the_rules_of_the_routes() {
    use ImageDim::*;
    let r32 = |f: Option<vk::Format>| f.is_some_and(|f| matches!(f, vk::Format::R32_SFLOAT | vk::Format::R32_UINT | vk::Format::R32_SINT));
    let classes = [NumClass::Float, NumClass::Uint, NumClass::Sint, NumClass::Any];
    let (mut met, mut skipped) = (0u32, 0u32);
    let mut r32_formats = std::collections::BTreeSet::new();
    for id in 0u16..512 {
        let Ok(held) = image_num_class(id) else { skipped += 1; continue };
        let format = super::images::vkformat::kind_format(id);
        met += 1;
        if r32(format) {
            r32_formats.insert(format.map(|f| f.as_raw()));
        }
        let have = ResSpec::Image { dim: D2, class: held, depth: false };
        for wanted in classes {
            for atomic in [None, Some(NumClass::Uint), Some(NumClass::Sint)] {
                let slot = ResSpec::Image { dim: D2, class: wanted, depth: false };
                let got = class_route(slot, have, atomic, format);
                let integer_held = matches!(held, NumClass::Uint | NumClass::Sint);
                let expected = if wanted == held || wanted == NumClass::Any {
                    ClassRoute::None
                } else if matches!(wanted, NumClass::Uint | NumClass::Sint) {
                    match atomic {
                        Some(c) if c == wanted && r32(format) => ClassRoute::AtomicView(if wanted == NumClass::Uint { vk::Format::R32_UINT } else { vk::Format::R32_SINT }),
                        _ => ClassRoute::None,
                    }
                } else if atomic.is_none() && integer_held {
                    ClassRoute::FilteredInteger(held)
                } else {
                    ClassRoute::None
                };
                assert_eq!(got, expected, "T# format {id} ({format:?}) held {held:?}, program {wanted:?}, atomic {atomic:?}");
                if let ClassRoute::AtomicView(to) = got {
                    assert!(super::images::format_table::view_compatible(format.unwrap(), to), "{id}: the view format is of the T#'s compatibility class");
                }
                // Another dimension or another depth flag is never a class route (the pair is a different spec, not a class).
                let other = ResSpec::Image { dim: D2Array, class: wanted, depth: false };
                assert_eq!(class_route(other, have, atomic, format), ClassRoute::None, "{id}: dimension");
                let depth = ResSpec::Image { dim: D2, class: wanted, depth: true };
                assert_eq!(class_route(depth, have, atomic, format), ClassRoute::None, "{id}: depth flag");
            }
        }
    }
    assert!(met > 0 && skipped < 512, "the table is walked: {met} met, {skipped} skipped");
    assert_eq!(r32_formats.len(), 3, "R32 float, uint and sint all appear among the T# formats: {r32_formats:?}");
}

#[cfg(test)]
#[test]
fn served_form_names_each_route_and_changes_nothing_otherwise() {
    use super::issue::seam::ViewForm;
    for dim in [ImageDim::D2, ImageDim::D2Array] {
        assert_eq!(served_form(Some(dim), ClassRoute::None, false), Ok(Some(ViewForm::Shadow(dim))));
        assert_eq!(served_form(Some(dim), ClassRoute::AtomicView(vk::Format::R32_UINT), false),
            Ok(Some(ViewForm::ShadowClass(dim, vk::Format::R32_UINT))));
    }
    for f in [vk::Format::R32_UINT, vk::Format::R32_SINT] {
        assert_eq!(served_form(None, ClassRoute::AtomicView(f), false), Ok(Some(ViewForm::Class(f))));
        assert_eq!(served_form(None, ClassRoute::AtomicView(f), true), Ok(None));
    }
    assert_eq!(served_form(None, ClassRoute::FilteredInteger(NumClass::Uint), false), Err("class_view_unbuilt"));
    assert_eq!(served_form(None, ClassRoute::FilteredInteger(NumClass::Sint), true), Ok(None));
    assert_eq!(served_form(None, ClassRoute::None, false), Ok(None));
    assert_eq!(served_form(None, ClassRoute::None, true), Ok(None));
}

#[cfg(test)]
#[test]
fn volume_class_form_uses_the_declared_atomic_class() {
    let image = |dim, class| ResSpec::Image { dim, class, depth: false };
    let volume = image(ImageDim::D3, NumClass::Float);
    for dim in [ImageDim::D2, ImageDim::D2Array] {
        assert_eq!(dispatch_class_form(image(dim, NumClass::Sint), volume, Some(NumClass::Sint), Some(vk::Format::R32_SFLOAT)),
            (ClassRoute::AtomicView(vk::Format::R32_SINT), Some(dim)));
        assert_eq!(dispatch_class_form(image(dim, NumClass::Float), volume, None, Some(vk::Format::R32_SFLOAT)),
            (ClassRoute::None, None));
    }
    assert_eq!(dispatch_class_form(image(ImageDim::D3, NumClass::Uint), volume, Some(NumClass::Uint), Some(vk::Format::R32_SFLOAT)),
        (ClassRoute::AtomicView(vk::Format::R32_UINT), None));
}

/// What a plain image resource's fit and view decide at the bind (the `match fit` of `run_observation`, lifted so every `PlainFit` by mips by carry is a test).
#[derive(Debug, PartialEq, Eq)]
pub struct PlainBind {
    /// The stage reads the image as a 2D array (`ImageUses::array_form`).
    pub array_form: bool,
    /// The view of the T#'s image as another dimension (`ViewForm::As`), None: the T#'s own view.
    pub form: Option<ImageDim>,
    /// The dispatch's unproven names (each noted with the T# base as a taint), in order.
    pub taints: Vec<&'static str>,
}

/// Why a plain image's fit is no bind: `ImageTypeNotDim` (a slice the code neither proves 0 nor checks, or a per-level storage binding, outside carry), or `Differs`
/// (a different spec: no fit and no view).
#[derive(Debug, PartialEq, Eq)]
pub enum PlainRefusal {
    ImageTypeNotDim,
    Differs,
}

/// The bind decision of a plain image resource. `fit` is `plain_image_fit`, `mips` the per-level storage binding (`slot.mips`), `carry` G487 carry, `view` the view
/// dimension (`plain_image_view`, else `plain_image_view_carried` under carry), `view_owed` that this view came from the carry fallback. Strict (no carry) refuses every
/// case that has no proof (`ArrayOf2D` with mips, `Unguarded`, a view with mips); carry binds them and counts each (`image_type_not_dim`, `resource_spec_differs`).
/// Pure; no allocation beyond the names.
pub fn plain_fit_bind(fit: PlainFit, mips: bool, carry: bool, view: Option<ImageDim>, view_owed: bool) -> Result<PlainBind, PlainRefusal> {
    let mut bind = PlainBind { array_form: false, form: None, taints: Vec::new() };
    match fit {
        PlainFit::Fits => {}
        PlainFit::ArrayOf2D if mips && !carry => return Err(PlainRefusal::ImageTypeNotDim),
        PlainFit::ArrayOf2D => {
            bind.array_form = true;
            if mips {
                bind.taints.push("image_type_not_dim");
            }
        }
        PlainFit::Unguarded if carry => {
            bind.array_form = true;
            bind.taints.push("image_type_not_dim");
        }
        PlainFit::Unguarded => return Err(PlainRefusal::ImageTypeNotDim),
        PlainFit::No => {
            let Some(dim) = view else { return Err(PlainRefusal::Differs) };
            if mips && !carry {
                return Err(PlainRefusal::ImageTypeNotDim);
            }
            if mips {
                bind.taints.push("image_type_not_dim");
            }
            if view_owed {
                bind.taints.push(refusal::SPEC_DIFFERS);
            }
            bind.form = Some(dim);
            bind.array_form = dim == ImageDim::D2Array;
        }
    }
    Ok(bind)
}

/// A stored form of another dimension than the T#'s is the T#'s image viewed as it, where the code's facts name that dimension, Vulkan makes the view,
/// the device offers what it asks and the engine builds it (`view_form_built`); every other pair stays a different spec. Made-up devices (the offer is a
/// parameter): a card with no cube array, and one with everything. Where it must change nothing: the pairs `plain_image_fit` answers.
#[cfg(test)]
#[test]
fn a_plain_image_of_another_dimension_is_its_view_where_vulkan_and_the_device_make_it() {
    use rdna::translate::ViewOffer;
    let img = |dim, class| ResSpec::Image { dim, class, depth: false };
    let facts = |dim: u8, stored: bool| rdna::translate::MimgFacts { dims: [dim].into_iter().collect(), stored, ..Default::default() };
    let all = ViewOffer { cube_array: true, sampled_2d_of_3d: true, storage_2d_of_3d: true };
    let none = ViewOffer::default();
    let view = |slot, have, f: Option<&rdna::translate::MimgFacts>, o: &ViewOffer| plain_image_view(slot, have, f, o);
    use ImageDim::*;
    let f = NumClass::Float;
    // (T# own, the stored form, the code's DIM): the engine builds each of these with a device that offers everything.
    for (own, form, dim) in [(D1, D1Array, 4u8), (D2Msaa, D2MsaaArray, 7), (D1Array, D1, 0), (D2Array, D2, 1), (D2MsaaArray, D2Msaa, 6), (Cube, D2, 1), (Cube, D2Array, 5), (CubeArray, D2Array, 5)] {
        assert_eq!(view(img(form, NumClass::Any), img(own, f), Some(&facts(dim, false)), &none), Some(form), "{own:?} as {form:?}");
        assert_eq!(view(img(form, f), img(own, f), Some(&facts(dim, false)), &all), Some(form), "{own:?} as {form:?}");
        // The facts and the class still decide: no facts, another class.
        assert_eq!(view(img(form, NumClass::Any), img(own, f), None, &all), None, "{own:?} as {form:?}: no facts");
        assert_eq!(view(img(form, f), img(own, NumClass::Uint), Some(&facts(dim, false)), &all), None, "{own:?} as {form:?}: class");
    }
    // A 2D-array T# as a cube array needs the device's `imageCubeArray`; as 2D it needs nothing.
    assert_eq!(view(img(CubeArray, NumClass::Any), img(D2Array, f), Some(&facts(3, false)), &all), Some(CubeArray));
    assert_eq!(view(img(CubeArray, NumClass::Any), img(D2Array, f), Some(&facts(3, false)), &none), None);
    assert_eq!(view(img(D2, NumClass::Any), img(D2Array, f), Some(&facts(1, false)), &none), Some(D2));
    // A volume as 2D is a view the device offers by descriptor kind, and the engine keeps it closed (`view_form_built`): a different spec.
    assert_eq!(view(img(D2, NumClass::Any), img(D3, f), Some(&facts(1, false)), &all), None);
    // A volume as a 2D array, a 2D T# as a cube, a 1D T# as 2D: Vulkan has no view.
    assert_eq!(view(img(D2Array, NumClass::Any), img(D3, f), Some(&facts(5, false)), &all), None);
    assert_eq!(view(img(Cube, NumClass::Any), img(D2, f), Some(&facts(3, false)), &all), None);
    assert_eq!(view(img(D2, NumClass::Any), img(D1, f), Some(&facts(1, false)), &all), None);
    // Must change nothing: the same spec is no view, and a 2D T# on a 2D-array form is still `plain_image_fit`'s `ArrayOf2D` (this answers its D2Array too, the
    // one the dispatch asks only after a fit of No).
    assert_eq!(view(img(D2, f), img(D2, f), None, &none), None);
    assert_eq!(plain_image_fit(img(D2Array, NumClass::Any), img(D2, f), Some(&facts(5, false))), PlainFit::ArrayOf2D);
    assert_eq!(plain_image_fit(img(D2Array, NumClass::Any), img(Cube, f), Some(&facts(5, false))), PlainFit::No);
}

/// Fixlist L13d (units N21-DC and N20-DC2): the carry fallback makes the view of the declared dimension where the code's facts are missing, by the same class rule,
/// only for a pair the engine builds, and only where the device offers it for the use. Made-up device reports: none, sampled only, storage only, both. Must change
/// nothing: the same dimension, another class, and a pair with no Vulkan view answer None (`plain_image_view`'s own answers are untouched: its test is above).
#[cfg(test)]
#[test]
fn the_carry_view_fallback_names_the_declared_dimension_only_where_the_engine_builds_the_view_and_the_device_offers_it() {
    use rdna::translate::ViewOffer;
    let img = |dim, class| ResSpec::Image { dim, class, depth: false };
    use ImageDim::*;
    let f = NumClass::Float;
    let none = ViewOffer::default();
    let sampled = ViewOffer { sampled_2d_of_3d: true, ..none };
    let storage = ViewOffer { storage_2d_of_3d: true, ..none };
    let cube = ViewOffer { cube_array: true, ..none };
    let all = ViewOffer { cube_array: true, sampled_2d_of_3d: true, storage_2d_of_3d: true };
    // A 2D-array T# read through a 2D form: the T#'s first layer, a view `form_view` builds; no facts and no device feature needed (a plain pair).
    for offer in [none, sampled, storage, cube, all] {
        for stored in [false, true] {
            assert_eq!(plain_image_view_carried(img(D2, NumClass::Any), img(D2Array, f), stored, &offer), Some(D2));
            assert_eq!(plain_image_view_carried(img(D2, f), img(D2Array, f), stored, &offer), Some(D2));
            // A cube read as 2D, a 2D array as 1 layer plain: plain pairs.
            assert_eq!(plain_image_view_carried(img(D2, f), img(Cube, f), stored, &offer), Some(D2));
            // The same dimension is no view; another class is a different spec, not a view.
            assert_eq!(plain_image_view_carried(img(D2, f), img(D2, f), stored, &offer), None);
            assert_eq!(plain_image_view_carried(img(D2, f), img(D2Array, NumClass::Uint), stored, &offer), None);
            // A pair Vulkan has no view for stays a different spec: a 2D T# as a cube, a 1D T# as 2D, a volume as a 2D array.
            assert_eq!(plain_image_view_carried(img(Cube, NumClass::Any), img(D2, f), stored, &offer), None);
            assert_eq!(plain_image_view_carried(img(D2, NumClass::Any), img(D1, f), stored, &offer), None);
            assert_eq!(plain_image_view_carried(img(D2Array, NumClass::Any), img(D3, f), stored, &offer), None);
        }
    }
    // A 2D array as a cube array needs the device's `imageCubeArray`.
    assert_eq!(plain_image_view_carried(img(CubeArray, NumClass::Any), img(D2Array, f), false, &none), None);
    assert_eq!(plain_image_view_carried(img(CubeArray, NumClass::Any), img(D2Array, f), false, &cube), Some(CubeArray));
    assert_eq!(plain_image_view_carried(img(Cube, NumClass::Any), img(D2Array, f), true, &all), Some(Cube));
    // A volume as 2D needs the descriptor the use asks: sampled for a read, storage for a store.
    for (offer, sampled_ok, stored_ok) in [(none, false, false), (sampled, true, false), (storage, false, true), (all, true, true)] {
        assert_eq!(plain_image_view_carried(img(D2, NumClass::Any), img(D3, f), false, &offer), sampled_ok.then_some(D2), "sampled read, {offer:?}");
        assert_eq!(plain_image_view_carried(img(D2, f), img(D3, f), true, &offer), stored_ok.then_some(D2), "stored use, {offer:?}");
    }
}

/// Fixlist L13d (unit N20-DC2): a volume the stored program reads as a 2D array always takes the engine's own image of the declared type (Vulkan forbids the view), and a
/// volume read as 2D takes it where the device offers no descriptor for the use or the T# has more than one level. Made-up device reports. Must change nothing: a 2D read
/// the device offers one level of is the view (None here), another dimension and another class are none.
#[cfg(test)]
#[test]
fn a_volume_read_as_a_2d_array_or_as_2d_without_the_descriptor_takes_the_engines_own_image() {
    use rdna::translate::ViewOffer;
    let img = |dim, class| ResSpec::Image { dim, class, depth: false };
    use ImageDim::*;
    let f = NumClass::Float;
    let none = ViewOffer::default();
    let sampled = ViewOffer { sampled_2d_of_3d: true, ..none };
    let storage = ViewOffer { storage_2d_of_3d: true, ..none };
    let all = ViewOffer { cube_array: true, sampled_2d_of_3d: true, storage_2d_of_3d: true };
    for offer in [none, sampled, storage, all] {
        for stored in [false, true] {
            for levels in [1, 3] {
                assert_eq!(volume_shadow_needed(img(D2Array, NumClass::Any), img(D3, f), stored, levels, &offer), Some(D2Array), "{offer:?} {stored} {levels}");
                assert_eq!(volume_shadow_needed(img(D2Array, f), img(D3, f), stored, levels, &offer), Some(D2Array));
            }
        }
    }
    for (offer, sampled_ok, stored_ok) in [(none, false, false), (sampled, true, false), (storage, false, true), (all, true, true)] {
        assert_eq!(volume_shadow_needed(img(D2, NumClass::Any), img(D3, f), false, 1, &offer), (!sampled_ok).then_some(D2), "sampled, one level, {offer:?}");
        assert_eq!(volume_shadow_needed(img(D2, f), img(D3, f), true, 1, &offer), (!stored_ok).then_some(D2), "stored, one level, {offer:?}");
        // Several levels: the 2D view of a 3D image has one, so the shadow whatever is offered.
        assert_eq!(volume_shadow_needed(img(D2, NumClass::Any), img(D3, f), false, 4, &offer), Some(D2));
        assert_eq!(volume_shadow_needed(img(D2, f), img(D3, f), true, 4, &offer), Some(D2));
    }
    // Must change nothing: another class, another dimension, a cube read of a volume, a volume read as itself and a 2D array read as 2D.
    assert_eq!(volume_shadow_needed(img(D2, f), img(D3, NumClass::Uint), false, 1, &none), None);
    assert_eq!(volume_shadow_needed(img(D2, NumClass::Any), img(D2Array, f), false, 1, &none), None);
    assert_eq!(volume_shadow_needed(img(Cube, NumClass::Any), img(D3, f), false, 1, &none), None);
    assert_eq!(volume_shadow_needed(img(D3, f), img(D3, f), false, 1, &none), None);
    assert_eq!(volume_shadow_needed(img(D2, f), img(D2, f), false, 1, &none), None);
}

/// Fixlist L13d (unit N20-DC2): a number-class mismatch is the atomic's R32 view for a 32-bit one-channel T#, the T#'s own class for a filtered integer read, and
/// nothing else. Every class pair, every R32 format, a format that is no R32 one channel, and the dimensions. Must change nothing: a class that fits and another
/// dimension.
#[cfg(test)]
#[test]
fn a_class_mismatch_is_the_atomics_r32_view_or_the_t_sharps_own_class_and_nothing_else() {
    let img = |dim, class| ResSpec::Image { dim, class, depth: false };
    use ImageDim::*;
    use NumClass::*;
    let (r32f, r32u, r32i) = (Some(vk::Format::R32_SFLOAT), Some(vk::Format::R32_UINT), Some(vk::Format::R32_SINT));
    // Atomics: umax on R32_SFLOAT or R32_SINT, smax on R32_SFLOAT or R32_UINT.
    for held_format in [r32f, r32i] {
        let held = if held_format == r32f { Float } else { Sint };
        assert_eq!(class_route(img(D2, Uint), img(D2, held), Some(Uint), held_format), ClassRoute::AtomicView(vk::Format::R32_UINT), "{held:?}");
    }
    for held_format in [r32f, r32u] {
        let held = if held_format == r32f { Float } else { Uint };
        assert_eq!(class_route(img(D3, Sint), img(D3, held), Some(Sint), held_format), ClassRoute::AtomicView(vk::Format::R32_SINT), "{held:?}");
    }
    // No atomic on a format that is not 32-bit one channel (RDNA2 defines none), or one the engine does not know.
    for format in [Some(vk::Format::R8_UINT), Some(vk::Format::R16_UINT), Some(vk::Format::R32G32_UINT), Some(vk::Format::R8G8B8A8_UNORM), None] {
        assert_eq!(class_route(img(D2, Uint), img(D2, Float), Some(Uint), format), ClassRoute::None, "{format:?}");
    }
    // The atomic names the class the program wants: a Uint spec with an Sint atomic fact, or no atomic fact, is no route.
    assert_eq!(class_route(img(D2, Uint), img(D2, Float), Some(Sint), r32f), ClassRoute::None);
    assert_eq!(class_route(img(D2, Uint), img(D2, Float), None, r32f), ClassRoute::None);
    // A filtered sample (a float program) of an integer T#: the T#'s own class, whatever the format.
    for held in [Uint, Sint] {
        assert_eq!(class_route(img(D2, Float), img(D2, held), None, Some(vk::Format::R8_UINT)), ClassRoute::FilteredInteger(held));
        assert_eq!(class_route(img(D2Array, Float), img(D2Array, held), None, r32u), ClassRoute::FilteredInteger(held));
    }
    // Every class pair outside the two routes: none. (Any fits everything; Float over Float and the like are no mismatch; an integer program over an integer T# of the
    // other signedness has no filtered form and, on a format that is no R32 one channel, no atomic either.)
    for (wanted, held) in [(Float, Float), (Uint, Uint), (Sint, Sint), (Any, Float), (Any, Uint), (Any, Sint), (Uint, Sint), (Sint, Uint), (Float, Any)] {
        for atomic in [None, Some(Uint), Some(Sint)] {
            assert_eq!(class_route(img(D2, wanted), img(D2, held), atomic, Some(vk::Format::R8_UINT)), ClassRoute::None, "{wanted:?} over {held:?}, atomic {atomic:?}");
        }
    }
    // A Float program over a Float T# with an atomic fact is no route either; another dimension or depth flag is not a class mismatch.
    assert_eq!(class_route(img(D2, Uint), img(D3, Float), Some(Uint), r32f), ClassRoute::None);
    assert_eq!(class_route(ResSpec::Image { dim: D2, class: Uint, depth: true }, img(D2, Float), Some(Uint), r32f), ClassRoute::None);
    assert_eq!(class_route(ResSpec::Buffer { format: 0, dst_sel: 0 }, img(D2, Float), Some(Uint), r32f), ClassRoute::None);
}

/// Fixlist L13d (unit N20-DC2): the bind decision of a plain image resource for every `PlainFit` by per-level storage by carry, with its view and whether the view came
/// from the carry fallback. Strict refuses every case that has no proof; carry binds each and counts it by the names the dispatch notes. Must change nothing: `Fits` binds
/// with nothing in every combination, and the strict answers are the refusals the bind always made.
#[cfg(test)]
#[test]
fn the_plain_image_bind_decision_covers_every_fit_by_mips_by_carry() {
    use ImageDim::*;
    let bound = |array_form, form, taints: &[&'static str]| Ok(PlainBind { array_form, form, taints: taints.to_vec() });
    for mips in [false, true] {
        for carry in [false, true] {
            for (view, owed) in [(None, false), (Some(D2), false), (Some(D2), true), (Some(D2Array), true)] {
                assert_eq!(plain_fit_bind(PlainFit::Fits, mips, carry, view, owed), bound(false, None, &[]), "Fits {mips} {carry}");
            }
        }
    }
    // ArrayOf2D: a one-layer array of a 2D T#; with a per-level storage binding it is refused outside carry and counted under it.
    assert_eq!(plain_fit_bind(PlainFit::ArrayOf2D, false, false, None, false), bound(true, None, &[]));
    assert_eq!(plain_fit_bind(PlainFit::ArrayOf2D, false, true, None, false), bound(true, None, &[]));
    assert_eq!(plain_fit_bind(PlainFit::ArrayOf2D, true, false, None, false), Err(PlainRefusal::ImageTypeNotDim));
    assert_eq!(plain_fit_bind(PlainFit::ArrayOf2D, true, true, None, false), bound(true, None, &["image_type_not_dim"]));
    // Unguarded: a slice neither proven 0 nor checked: refused outside carry, the same array counted under it, with or without mips.
    for mips in [false, true] {
        assert_eq!(plain_fit_bind(PlainFit::Unguarded, mips, false, None, false), Err(PlainRefusal::ImageTypeNotDim));
        assert_eq!(plain_fit_bind(PlainFit::Unguarded, mips, true, None, false), bound(true, None, &["image_type_not_dim"]));
    }
    // No fit and no view: a different spec, carry or not.
    for mips in [false, true] {
        for carry in [false, true] {
            assert_eq!(plain_fit_bind(PlainFit::No, mips, carry, None, false), Err(PlainRefusal::Differs), "No {mips} {carry}");
        }
    }
    // No fit and a view (the facts' own, or the carry fallback's): the form is the view's dimension; a 2D array form is the array form.
    assert_eq!(plain_fit_bind(PlainFit::No, false, false, Some(D2), false), bound(false, Some(D2), &[]));
    assert_eq!(plain_fit_bind(PlainFit::No, false, false, Some(D2Array), false), bound(true, Some(D2Array), &[]));
    assert_eq!(plain_fit_bind(PlainFit::No, false, true, Some(D2), true), bound(false, Some(D2), &[refusal::SPEC_DIFFERS]));
    assert_eq!(plain_fit_bind(PlainFit::No, true, false, Some(D2), false), Err(PlainRefusal::ImageTypeNotDim));
    assert_eq!(plain_fit_bind(PlainFit::No, true, true, Some(D2), false), bound(false, Some(D2), &["image_type_not_dim"]));
    assert_eq!(plain_fit_bind(PlainFit::No, true, true, Some(D2Array), true), bound(true, Some(D2Array), &["image_type_not_dim", refusal::SPEC_DIFFERS]));
}

/// The jobs of a device-resolved image table: one per entry, each writing the bindless index of its T# into its entry of the
/// command's table block (`bindless::table_block` writes the entries the CPU knows). An entry the device cannot have is the null
/// slot and no hole (`Job::table_entry`): the shader's own refusal names the entry when a lane selects it.
fn table_jobs(row: TableRow, binding: u32, spec: ResSpec, entries: Vec<[Src; 8]>) -> impl Iterator<Item = Job> {
    let classed = matches!(spec, ResSpec::Image { class: NumClass::Any, .. });
    entries
        .into_iter()
        .enumerate()
        .map(move |(k, w)| {
            let out = row.at(k) as u32;
            if classed { Job::table_entry_classed(w.to_vec(), out, binding) } else { Job::table_entry(w.to_vec(), out, binding) }
        })
}

fn table_probe_requests<const WHAT_IF: bool>(
    trace: &mut ShadowTrace<'_, WHAT_IF>, requests: &mut Vec<shader_probe::Request>, capacity: usize,
    table: usize, entries: usize, first_job: Option<usize>, known_base: Option<u64>, block_word: impl Fn(usize) -> usize,
) {
    // A zero-length row can still be selected out of range. Its fixed
    // column 0 provides an identity for that refusal, never a read of a T#.
    let wanted = entries.max(1);
    let captured = wanted.min(capacity - requests.len());
    for entry in 0..captured {
        requests.push(shader_probe::Request {
            table, entry, block_word: block_word(entry), resolver_job: first_job.map(|first| first + entry), known_base,
        });
    }
    if captured < wanted {
        let outcome = ShadowOutcome::Unresolved(shader_probe::OVERFLOW);
        let first_omitted = (table as u64) << 32 | captured as u64;
        trace.indexed(ShadowCheck::TableSelection, first_omitted, 0, outcome, None);
        if first_job.is_some() {
            trace.indexed(ShadowCheck::TableWords, first_omitted, 0, outcome, None);
            if captured == 0 && known_base.is_none() {
                trace.indexed(ShadowCheck::TableAddress, table as u64, 0, outcome, None);
            }
        }
    }
}

/// The mip block row of one storage image bound per level (`rdna::translate::mip_block_offset`): the bindless index of the storage view
/// of each level from the T#'s base level, `views` in level order (the views past the T#'s last level repeat the last; the
/// translation clamps the level to the row). Each view's entry is keyed by the T# words of its level (the T#'s base level field set to
/// the level), as the CPU's decode of that level's descriptor makes it. Cost: one slot lookup per level, a descriptor write once per view.
pub(super) fn mip_block_row(
    words: &[u32; 8], views: &[vk::ImageView], binding: u32,
    slot_of: &mut dyn FnMut(vk::ImageView, Key) -> Result<super::bindless::Slot, &'static str>,
) -> Result<[u32; tr::MIP_VIEWS as usize], &'static str> {
    let base_level = super::images::view_base_level(&Tsharp::decode(words));
    let mut row = [0u32; tr::MIP_VIEWS as usize];
    let mut last = 0;
    for (k, at) in row.iter_mut().enumerate() {
        if let Some(&view) = views.get(k) {
            if view == vk::ImageView::null() {
                // An unreachable slot must not register another mip's
                // view under the key of this level.
                continue;
            }
            let mut wk = *words;
            wk[3] = (wk[3] & !(0xf << 12)) | ((base_level + k as u32) << 12);
            let slot = slot_of(view, Key::tsharp(&wk, Purpose::Storage))?;
            if slot.binding != binding {
                return Err(super::bindless::BINDING_DIFFERS);
            }
            last = slot.index;
        }
        *at = last;
    }
    Ok(row)
}

impl Bound {
    fn holds_image_base(&self, base: u64) -> bool {
        match self {
            Self::Image { surface, .. } => surface.base == base,
            Self::Mips { surfaces, .. } => surfaces.iter().any(|surface| surface.base == base),
            Self::Table { entries, .. } => entries.iter().any(|(_, _, surface)| surface.base == base),
            _ => false,
        }
    }
}

impl Bound {
    /// The surfaces an image binding holds.
    fn surfaces(&self) -> &[Surface] {
        match self {
            Bound::Image { surface, .. } => std::slice::from_ref(surface),
            Bound::Mips { surfaces, .. } => surfaces,
            Bound::Buffer { .. } | Bound::Sampler { .. } | Bound::Table { .. } => &[],
        }
    }
}

/// Whether the result of the program can depend on the order its waves run in.
///
/// What a program does with atomics is the same set of results natively as on the console, so these do not count:
/// a 32-bit integer atomic of a buffer or global instruction whose operation the translator maps (`atomic_op` in
/// `rdna/src/translate/mem.rs`: swap, cmpswap, add, sub, smin, umin, smax, umax, and, or, xor), with or without a
/// return value (GLC), and any mix of those kinds in one program.
///
/// AMD's RDNA2 ISA (`rdna2.txt`, the RDNA 2 instruction set architecture reference guide): the memory path has "a
/// read/write cache with atomic units that lets each processing element complete unordered atomic accesses that return
/// the initial value" (line 717); "For GLC == 1 Returns previous value in memory (before the atomic operation)" (lines
/// 3522-3523); BUFFER_ATOMIC_ADD and GLOBAL_ATOMIC_ADD (32 bit) are "tmp = MEM[ADDR]; MEM[ADDR] += DATA; RETURN_DATA =
/// tmp" (lines 12157-12160, 13464-13467), per lane. So the console promises no order of the returned values across
/// lanes or waves, and a program is written for that.
///
/// Khronos' SPIR-V specification (`OpAtomicIAdd`, the instruction the translator emits for the add; `OpAtomicISub`,
/// `OpAtomicExchange`, `OpAtomicCompareExchange`, `OpAtomicSMin` and the others are defined the same way): "Perform the
/// following steps atomically with respect to any other atomic accesses within Memory to the same location: load
/// through Pointer to get an Original Value, get a New Value by integer addition of Original Value and Value, and store
/// the New Value back through Pointer. The instruction's result is the Original Value." The Vulkan specification
/// (chapter Shaders, section Shader Execution): "The relative execution order of invocations of the same shader type is
/// undefined. Shader invocations may complete in a different order than that in which the primitives they originated
/// from were drawn or dispatched by the application." So the native result of such an atomic is the same set of
/// original values the console gives, in an order neither promises.
///
/// Anything else can depend on the order and is `WaveOrder::AnyValid`: `_x2` (64-bit) atomics, inc, dec, csub, compare-swap of floats and
/// every float atomic (no equal SPIR-V operation), a global-data-share instruction, a scalar-memory atomic, an atomic of the flat or image
/// encodings unless it returns nothing and the program has only one kind of them (the rule before this one). A GWS or ordered-count
/// instruction (the ISA defines the launch order for ordered count and ordered append: lines 703 and 11369) and any instruction of a memory
/// encoding the decoder cannot name are `WaveOrder::Refused`. The local data share is the work-group's own. Only decoded words are read.
///
/// `wave_order_can_matter`: the program is not `Free`.
pub fn wave_order_can_matter(insts: &[rdna::Inst]) -> bool {
    wave_order(insts) != WaveOrder::Free
}

/// Whether the order a program's waves run in can reach its result, and what a dispatch does about it (`wave_order`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WaveOrder {
    /// Nothing in the program depends on the order of its waves.
    Free,
    /// The result can depend on the order, and any order is a valid one: the RDNA2 ISA promises no wave launch order, so a console result is
    /// one of the orders too, and Vulkan's unordered dispatch gives another. The dispatch runs as an ordinary one (census `dispatch_order_any_valid`).
    AnyValid,
    /// A GWS or ordered-count instruction (the ISA defines the order those give) or a memory instruction the decoder cannot name: the
    /// graphics queue refuses it (`gfx_dispatch_order_unproven`).
    Refused,
}

/// The program's `WaveOrder`. The atomics the translator maps to a SPIR-V atomic (the 32-bit add, sub, min, max, and, or, xor, swap and
/// compare-swap) leave the order free (see the paragraph above); every other atomic, the global data share and a scalar-memory atomic are
/// `AnyValid`; GWS, ordered count and an instruction of a memory encoding the decoder cannot name are `Refused`. Only decoded words are read.
pub fn wave_order(insts: &[rdna::Inst]) -> WaveOrder {
    use rdna::Enc;
    let mut order = WaveOrder::Free;
    // The kind (the operation) of the flat and image atomics, which keep the rule that did not look at the order of
    // returns: no return value and one kind in the program.
    let mut other_kind: Option<&str> = None;
    for i in insts {
        let memory = matches!(i.enc, Enc::Smem | Enc::Mubuf | Enc::Mtbuf | Enc::Mimg | Enc::Flat | Enc::Global | Enc::Scratch);
        let Some(name) = i.name() else {
            if memory || i.enc == Enc::Ds {
                return WaveOrder::Refused;
            }
            continue;
        };
        if i.enc == Enc::Ds {
            if name.contains("gws") || name.contains("ordered") {
                return WaveOrder::Refused;
            }
            if i.ds_gds() {
                order = WaveOrder::AnyValid;
            }
            continue;
        }
        if !memory {
            continue;
        }
        if !name.contains("atomic") {
            continue;
        }
        // A scalar-memory atomic is not one of the four the rule names: not classified.
        let Some((_, op)) = name.split_once("_atomic_") else {
            order = WaveOrder::AnyValid;
            continue;
        };
        if i.enc == Enc::Smem || op.ends_with("_x2") {
            order = WaveOrder::AnyValid;
            continue;
        }
        if matches!(i.enc, Enc::Mubuf | Enc::Global) {
            if !matches!(op, "swap" | "cmpswap" | "add" | "sub" | "smin" | "umin" | "smax" | "umax" | "and" | "or" | "xor") {
                order = WaveOrder::AnyValid;
            }
            continue;
        }
        if i.glc() || !matches!(op, "add" | "sub" | "smin" | "umin" | "smax" | "umax" | "and" | "or" | "xor") {
            order = WaveOrder::AnyValid;
            continue;
        }
        match other_kind {
            None => other_kind = Some(op),
            Some(k) if k == op => {}
            Some(_) => order = WaveOrder::AnyValid,
        }
    }
    order
}

/// The name of a resolver ring code (`ring::code_name`).
fn ring_name(code: u32) -> &'static str {
    super::ring::code_name(code).unwrap_or("ring_code_unknown")
}

/// The program's plan, the one its dispatches share.
type Facts = Result<Arc<Analysed>, &'static str>;

/// The plan, what its instructions do with each image resource (`images::image_uses`), and whether its result can
/// depend on the order its waves run in (`wave_order_can_matter`).
pub struct Analysed {
    pub plan: Plan,
    pub image_uses: Vec<super::issue::seam::ImageUses>,
    /// By resource: the image resource with its `read` flag cleared when the code reads no texel of it (`dispatch_seal::texel_free_view`), for the
    /// store-only gates that take a `Resource` (the overwrite arm and done, the volume proof). None: the plan's own resource is right.
    texel_free: Vec<Option<rdna::analysis::Resource>>,
    /// The texel fetches of each image resource (`images::fetches`): with the S# words a dispatch resolves they give the levels a read
    /// reaches (`ImageUses::reach`, per dispatch).
    pub fetches: Vec<Vec<super::images::Fetch>>,
    pub order: WaveOrder,
    /// What the program stores when it fills memory with its user data (`fillproof.rs`), or why it is not proven to.
    pub fill: Result<super::fillproof::FillShape, &'static str>,
    /// What the program stores when it fills a 2D image with one constant word (`fillproof_image.rs`, ALIAS-07c-image), or why it is not proven to.
    pub image_fill: Result<super::fillproof_image::ImageFillShape, &'static str>,
    /// What the program stores when it copies dwords from one buffer to another by a rule of its user data (`copyproof.rs`), or
    /// why it is not proven to.
    pub copy: Result<super::copyproof::CopyShape, &'static str>,
    /// A write of the code that no descriptor bounds (`rdna::analysis::unbounded_store`), by name.
    pub unbounded_store: Option<&'static str>,
    /// For each image resource the program writes: the levels its stores write, counted from the T#'s base level
    /// (`mipproof.rs`), or why they are not proven.
    pub store_levels: Vec<Result<Vec<u32>, &'static str>>,
    /// For each image resource the program writes: the stores that overwrite a rectangle of the launch (`storeproof.rs`), or why
    /// the control flow could not be followed. The ledger proves only these texels written.
    pub stores: Vec<Result<Vec<super::storeproof::StoreShape>, &'static str>>,
    buffer_accesses: Vec<super::storeproof::BufferAccess>,
    /// Resource and exact single-lane stores at workgroup coordinates.
    group_stores: Vec<(usize, super::storeproof::GroupStoreShape)>,
    volume: Option<volume::Proof>,
    bounded_volume: Option<super::storeproof::BoundedVolume>,
    immediate_dword: Option<(usize, u32)>,
    /// How the program's formatted buffers reach the card's own units (`rdna::translate::fmtplan`), or the name of why they cannot.
    pub fmt: Result<rdna::translate::fmtplan::FormatPlan, &'static str>,
    /// What the program's image instructions say of each image resource (`rdna::translate::mimg_facts`): the dimensions they name and
    /// whether a slice of a 2D-array instruction is checked or proven (`plain_image_fit`).
    pub mimg: std::collections::BTreeMap<usize, rdna::translate::MimgFacts>,
    /// The plain image resources that take the class of their bound T# (`rdna::translate::class_agnostic_images`), ascending.
    pub class_agnostic: Vec<usize>,
    /// Eligible resources for a stored bindless pair, in resource order.
    runtime_images: Vec<usize>,
    /// What the program's sampling instructions do with each plan resource, for the LOD feedback (`lodfeed::forms_by_resource`): one entry per
    /// resource, made once for the program.
    pub lod_forms: Vec<super::lodfeed::ResForm>,
    /// The address slot of a program stored with feedback, found once per analysed program when needed.
    lod_feed_slot: std::sync::OnceLock<super::lodfeed::FeedSlot>,
    /// The (image, sampler) resource pairs of the program's depth-comparing samples (`compare::compare_pairs`), ascending.
    pub compare_pairs: Vec<(usize, usize)>,
    nonzero_comparison: Option<dispatch_seal::NonzeroComparison>,
    /// How the program's sampling instructions use each sampler (`compare::sample_forms`), for the proofs of a min or max FILTER_MODE and of
    /// FORCE_UNNORMALIZED.
    pub sample_forms: Vec<(usize, usize, super::images::minmax::SampleForms)>,
}

/// The most jobs of one command (one for each of its resources and loads).
const MAX_JOBS: usize = super::resolve::MAX_JOBS;

/// Selected driver-store keys for one strict replay frame. The loader supplies
/// the key of each installed object, so a dispatch can name the exact selected
/// record even when multiple stored forms have the same guest program hash.
pub(super) struct ReplayKeyTrace {
    frame: usize,
    keys: Vec<u64>,
    shaders: Vec<(vk::ShaderEXT, u64)>,
}

#[derive(Clone, Copy)]
struct TracedDispatch {
    key: u64,
    recorded: bool,
}

impl ReplayKeyTrace {
    pub(super) const ENV: &str = "RPERF_REPLAY_TRACE_COMPUTE_KEYS";

    pub(super) fn parse(value: &std::ffi::OsStr, frame: Option<usize>) -> Result<Self, &'static str> {
        const FORMAT: &str = "RPERF_REPLAY_TRACE_COMPUTE_KEYS expects 1 to 16 distinct, comma-separated 16-digit hex store keys";
        let frame = frame.ok_or("RPERF_REPLAY_TRACE_COMPUTE_KEYS requires --frame")?;
        let mut keys = Vec::new();
        for text in value.to_str().ok_or(FORMAT)?.split(',') {
            if keys.len() >= 16 || text.len() != 16 || !text.bytes().all(|b| b.is_ascii_hexdigit()) {
                return Err(FORMAT);
            }
            let key = u64::from_str_radix(text, 16).map_err(|_| FORMAT)?;
            if keys.contains(&key) {
                return Err(FORMAT);
            }
            keys.push(key);
        }
        Ok(Self { frame, keys, shaders: Vec::new() })
    }

    pub(super) fn loaded(&mut self, key: u64, shader: vk::ShaderEXT) {
        // The strict loader creates a separate live object per record and
        // calls this once after that object is installed in the compute index.
        if self.keys.contains(&key) {
            self.shaders.push((shader, key));
        }
    }

    pub(super) fn report_load(&self) {
        for key in &self.keys {
            let loaded = self.shaders.iter().any(|&(_, id)| id == *key);
            println!("compute-key-trace frame={} key={key:016x} loaded={loaded}", self.frame);
        }
    }

    fn select(&self, shader: vk::ShaderEXT) -> Option<TracedDispatch> {
        self.shaders.iter().find_map(|&(handle, key)| {
            (handle == shader).then_some(TracedDispatch { key, recorded: false })
        })
    }

    fn report(&self, at: &At, program: u64, selected: TracedDispatch, result: &Result<(), Why>) {
        let (recorded, outcome) = match result {
            Ok(()) if selected.recorded => ("true", "recorded"),
            Ok(()) => ("false", "no_work"),
            Err(why) => (if selected.recorded { "true" } else { "false" }, why.verdict),
        };
        println!(
            "compute-key-dispatch frame={} key={:016x} command={} queue={} seq={} submit={} packet={:#x} cs={program:016x} recorded={recorded} outcome={outcome}",
            self.frame, selected.key, cmd_name(at.cmd()), at.queue, at.seq, at.submit, at.packet,
        );
    }
}

#[cfg(test)]
mod replay_key_trace_tests {
    use super::*;
    use ash::vk::Handle;

    #[test]
    fn replay_compute_keys_require_exact_bounded_selection_and_one_frame() {
        let parse = |value: &str| ReplayKeyTrace::parse(std::ffi::OsStr::new(value), Some(2));
        let first = "257f11ab6b560913";
        let second = "6D69DC19B9386B03";
        assert_eq!(parse(&format!("{first},{second}")).unwrap().keys,
            [0x257f11ab6b560913, 0x6d69dc19b9386b03]);
        for invalid in ["", "garbage", "0x00000000000000", "000000000000000g", " 257f11ab6b560913"] {
            assert!(parse(invalid).is_err(), "{invalid}");
        }
        assert!(parse(&format!("{first},")).is_err());
        assert!(parse(&format!("{first},{first}")).is_err());
        let too_many = (0..17).map(|n| format!("{n:016x}")).collect::<Vec<_>>().join(",");
        assert!(parse(&too_many).is_err());
        assert!(ReplayKeyTrace::parse(std::ffi::OsStr::new(first), None).is_err());
    }

    #[test]
    fn replay_compute_keys_follow_the_loaded_object() {
        let mut trace = ReplayKeyTrace::parse(std::ffi::OsStr::new("257f11ab6b560913"), Some(2)).unwrap();
        let wanted = vk::ShaderEXT::from_raw(11);
        let other = vk::ShaderEXT::from_raw(12);
        trace.loaded(0x257f11ab6b560913, wanted);
        trace.loaded(0x6d69dc19b9386b03, other);
        let selected = trace.select(wanted).unwrap();
        assert_eq!(selected.key, 0x257f11ab6b560913);
        assert!(!selected.recorded);
        assert!(trace.select(other).is_none());
    }
}

/// The consumer lane G adds to the M1 walk: one per frame replay, on the walk's thread.
pub struct SeamCompute<C: allwhy::Census = super::images::NoDiag, P: PicturePolicy = PicturesOff, W: allwhy::what_if::Policy = allwhy::what_if::Off> {
    picture_policy: std::marker::PhantomData<(P, W)>,
    table_census: C::Tables,
    store_vgprs: W::StoreVgprs,
    replay_keys: Option<Box<ReplayKeyTrace>>,
    slots: Arc<dyn ComputeSlotSource>,
    gpu: Box<dyn CsGpu>,
    facts: HashMap<(u64, u64, u32, rdna::analysis::Seeds), Facts>,
    /// Guest ranges the frame's dispatches wrote so far.
    written: Vec<GuestRange>,
    /// The dispatch that holds each watchdog slot of the frame in use, by slot (the frame's first one filled them all with 0).
    #[cfg(any(test, feature = "loop-watchdog"))]
    pub(super) watchdog: Vec<At>,
    /// The part of `written` the CPU view does not hold (its bytes are the device's: a descriptor read from it is a hint the
    /// device checks, `resolve.rs`).
    stale: RangeSet,
    /// `--run-all`: the words the guest reads of this command took as the arena holds them (address, what they would have
    /// been refused by).
    lax: std::cell::RefCell<Vec<(u64, &'static str)>>,
    /// The texel buffer refusals logged so far, once per key (`fmtbuf::RefusalLog`); the repeats are reported at the end of the frame.
    texel_log: std::cell::RefCell<super::fmtbuf::RefusalLog>,
    /// A live engine's consumer (`live.rs`): the arena is the guard of what a dispatch wrote (its pending-write table), so
    /// the written and stale sets of a replay are not kept.
    live: bool,
    live_pair_trace: Option<&'static pair_trace::Config>,
    dispatch_evidence: Option<Arc<dyn DispatchEvidence>>,
    temporal_chain: Option<Arc<parking_lot::Mutex<temporal::TemporalChain>>>,
    picture: u64,
}

/// What the dispatch's own registers give the program's entry state: the largest thread id of each axis its launch initialises (the
/// group size minus one, `Seeds`). RDNA2 ISA 3.12.2: "Compute shaders have up to 3 VGPRs initialized as well: VGPR0 = thread ID in
/// group, X dimension; VGPR1 = ... Y; VGPR2 = ... Z". COMPUTE_PGM_RSRC2 bits 12:11 say how many (AMD, LLVM AMDGPUUsage,
/// compute_pgm_rsrc2 `ENABLE_VGPR_WORKITEM_ID` bits 12:11, "set up COMPUTE_PGM_RSRC2.TIDIG_CMP_CNT": 0 `SYSTEM_VGPR_WORKITEM_ID_X`,
/// 1 `..._X_Y`, 2 `..._X_Y_Z`). A value above 2 names no axes beyond X; a partial group (a NUM_THREAD word above 16 bits) gives none.
/// `plan` refuses a dispatch whose registers differ from the program object's (`REGS_DIFFER_HEADER`), so these are the program's.
/// Cost: one `Seeds` per plan lookup (a key word); the analysis seeds at most three pieces.
pub(super) fn tid_seeds(regs: &Regs) -> rdna::analysis::Seeds {
    let num_thread = [0, 1, 2].map(|k| regs.get(Space::Sh, REG_NUM_THREAD_X + k));
    rdna::analysis::Seeds::of_launch(num_thread, regs.get(Space::Sh, REG_RSRC2))
}

/// A refusal name as the `&'static str` the taint book names it by (the names are a small fixed set: interned once each).
fn intern_name(name: &str) -> &'static str {
    super::savedstore::intern(name)
}

/// Program words are read in these sizes, the smallest first: a program ends at its own s_endpgm.
pub(super) const CODE_READS: [u64; 5] = [512, 2048, 8192, 32768, 131072];

impl SeamCompute {
    pub fn new(slots: Arc<dyn ComputeSlotSource>, gpu: Box<dyn CsGpu>) -> SeamCompute {
        Self::with_census(slots, gpu)
    }

    /// A live engine's consumer: as [`SeamCompute::new`], with the arena as the guard of dispatch writes.
    pub fn new_live(slots: Arc<dyn ComputeSlotSource>, gpu: Box<dyn CsGpu>) -> SeamCompute {
        SeamCompute { live: true, live_pair_trace: pair_trace::Config::current(), ..Self::new(slots, gpu) }
    }

    pub(super) fn conditional_analysis(
        code: &[rdna::Inst], plan: Plan, rsrc2: u32,
    ) -> Result<Arc<Analysed>, &'static str> {
        Self::analyse_decoded(code, plan, rsrc2, &mut super::fixcompc::Trace::off(&mut ()), super::copyproof::prove)
    }

}

impl<C: allwhy::Census, P: PicturePolicy, W: allwhy::what_if::Policy> SeamCompute<C, P, W> {
    pub(super) fn set_dispatch_evidence(&mut self, evidence: Arc<dyn DispatchEvidence>) {
        self.dispatch_evidence = Some(evidence);
    }

    pub(super) fn set_temporal_chain(&mut self, chain: Arc<parking_lot::Mutex<temporal::TemporalChain>>) {
        self.temporal_chain = Some(chain);
    }

    pub(super) fn set_picture(&mut self, picture: u64) {
        self.picture = picture;
    }

    pub(super) fn with_census(slots: Arc<dyn ComputeSlotSource>, gpu: Box<dyn CsGpu>) -> Self {
        Self { picture_policy: std::marker::PhantomData, table_census: Default::default(), store_vgprs: Default::default(), replay_keys: None, slots, gpu, facts: HashMap::new(), written: Vec::new(), #[cfg(any(test, feature = "loop-watchdog"))] watchdog: Vec::new(), stale: RangeSet::default(), lax: std::cell::RefCell::new(Vec::new()), texel_log: Default::default(), live: false, live_pair_trace: None, dispatch_evidence: None, temporal_chain: None, picture: 0 }
    }

    /// On the process's Vulkan device.
    pub(super) fn on_device(
        slots: Arc<dyn ComputeSlotSource>, store_vgprs: W::StoreVgprs, replay_keys: Option<ReplayKeyTrace>,
    ) -> Self {
        Self { store_vgprs, replay_keys: replay_keys.map(Box::new), ..Self::with_census(slots, Box::new(VkGpu::new())) }
    }

    /// A new frame: nothing was written yet; the SGPR ring starts over.
    pub fn new_frame(&mut self) {
        self.written.clear();
        #[cfg(feature = "loop-watchdog")]
        self.watchdog.clear();
        self.stale = RangeSet::default();
        self.gpu.reset();
        // An analysis that failed was judged on the memory of its frame: the next frame judges its own. (One that
        // succeeded is of code that hashed to its key: it holds for any frame.)
        self.facts.retain(|_, f| f.is_ok());
    }

    /// The analysis plan of the program at `addr`, proven to be the program the walk named by its hash, with its image
    /// uses and whether its result can depend on the order its waves run in.
    #[inline(always)]
    fn plan(&mut self, arena: &dyn Arena, program: u64, addr: u64, rsrc2: u32, seeds: rdna::analysis::Seeds) -> Result<Arc<Analysed>, Why> {
        dispatch_seal::adopt_compute_plan(&mut Evaluation::off(), self, arena, program, addr, rsrc2, seeds)
    }

    fn plan_with_copy_proof(
        &mut self, arena: &dyn Arena, program: u64, addr: u64, rsrc2: u32, seeds: rdna::analysis::Seeds,
        prove_copy: impl FnOnce(&[rdna::Inst], u16) -> Result<super::copyproof::CopyShape, &'static str>,
    ) -> Result<Arc<Analysed>, Why> {
        let key = (program, addr, rsrc2, seeds);
        if let Some(f) = self.facts.get(&key) {
            return f.clone().map_err(|n| Why::at(n, addr));
        }
        let made = Self::analyse_with_copy_proof(arena, program, addr, rsrc2, seeds, &mut super::fixcompc::Trace::off(&mut ()), prove_copy);
        self.facts.insert(key, made.clone());
        made.map_err(|n| Why::at(n, addr))
    }

    #[inline(always)]
    pub(super) fn plan_evaluated<Q: rdna::seal::EvaluationPolicy>(
        &mut self, arena: &dyn Arena, program: u64, addr: u64, rsrc2: u32, seeds: rdna::analysis::Seeds,
        evaluation: &mut rdna::seal::Evaluation<'_, Q>,
    ) -> Result<Arc<Analysed>, Why> {
        adopt_range_plan(evaluation, || self.plan(arena, program, addr, rsrc2, seeds))
    }



    fn observed_plan(&self, arena: &dyn Arena, program: u64, addr: u64, rsrc2: u32, seeds: rdna::analysis::Seeds) -> Result<Arc<Analysed>, Why> {
        let key = (program, addr, rsrc2, seeds);
        self.facts.get(&key).cloned().unwrap_or_else(|| Self::analyse(arena, program, addr, rsrc2, seeds))
            .map_err(|name| Why::at(name, addr))
    }

    fn decode_program(arena: &dyn Arena, program: u64, addr: u64) -> Result<Vec<rdna::Inst>, &'static str> {
        Self::read_program(arena, program, addr, |words, n| {
            rdna::decode_native_program(&words[..n]).map_err(|error| error.native_refusal().unwrap_or(refusal::PGM_UNDECODABLE))
        })
    }

    fn read_program<T>(arena: &dyn Arena, program: u64, addr: u64,
        consume: impl FnOnce(Vec<u32>, usize) -> Result<T, &'static str>,
    ) -> Result<T, &'static str> {
        let mut refusal = refusal::PGM_UNREADABLE;
        // The longest read tried so far, in bytes.
        let mut tried = 0u64;
        for len in CODE_READS {
            let mut bytes = vec![0u8; len as usize];
            if arena.read(GuestRange { base: addr, len }, &mut bytes).is_err() {
                // A program that ends near the end of what the save holds (or of what a shader wrote): the longest
                // prefix that reads, when it is longer than the read before.
                match read_prefix(arena, addr, len) {
                    Some(b) if b.len() as u64 > tried => bytes = b,
                    _ => continue,
                }
            }
            tried = bytes.len() as u64;
            let words: Vec<u32> = bytes.chunks_exact(4).map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]])).collect();
            let n = match program_extent(&words) {
                Ok(n) => n,
                Err(name @ (refusal::PGM_UNDECODABLE | refusal::PGM_EMPTY)) => {
                    if refusal != refusal::PGM_HASH_DIFFERS {
                        refusal = name;
                    }
                    continue;
                }
                Err(name) => return Err(name),
            };
            // `program` 0: a program no registration names (the code at the address is what runs).
            if program != 0 && content_hash(&words[..n]) != program {
                refusal = refusal::PGM_HASH_DIFFERS;
                continue;
            }
            return consume(words, n);
        }
        Err(refusal)
    }

    #[inline(always)]
    fn analyse(arena: &dyn Arena, program: u64, addr: u64, rsrc2: u32, seeds: rdna::analysis::Seeds) -> Facts {
        Self::analyse_evaluated(arena, program, addr, rsrc2, seeds, &mut super::fixcompc::Trace::off(&mut ()))
    }

    fn analyse_evaluated<F: super::fixcompc::TracePolicy>(
        arena: &dyn Arena, program: u64, addr: u64, rsrc2: u32, seeds: rdna::analysis::Seeds,
        fill_trace: &mut super::fixcompc::Trace<'_, F>,
    ) -> Facts {
        Self::analyse_with_copy_proof(arena, program, addr, rsrc2, seeds, fill_trace, super::copyproof::prove)
    }

    fn analyse_with_copy_proof<F: super::fixcompc::TracePolicy>(
        arena: &dyn Arena, program: u64, addr: u64, rsrc2: u32, seeds: rdna::analysis::Seeds,
        fill_trace: &mut super::fixcompc::Trace<'_, F>,
        prove_copy: impl FnOnce(&[rdna::Inst], u16) -> Result<super::copyproof::CopyShape, &'static str>,
    ) -> Facts {
        let user_sgprs = (rsrc2 >> 1) & 0x1F;
        let insts = Self::decode_program(arena, program, addr)?;
        let plan = rdna::analysis::analyze_native(&insts, user_sgprs as u16, 0, &seeds);
        Self::analyse_decoded(&insts, plan, rsrc2, fill_trace, prove_copy)
    }

    fn analyse_decoded<F: super::fixcompc::TracePolicy>(
        insts: &[rdna::Inst], plan: Plan, rsrc2: u32,
        fill_trace: &mut super::fixcompc::Trace<'_, F>,
        prove_copy: impl FnOnce(&[rdna::Inst], u16) -> Result<super::copyproof::CopyShape, &'static str>,
    ) -> Facts {
        let user_sgprs = (rsrc2 >> 1) & 0x1F;
        if !plan.errors.is_empty() {
            return Err(refusal::PLAN_ERRORS);
        }
        let order = wave_order(&insts);
        let image_uses = super::images::image_uses(&insts, &plan);
        let fetches = super::images::fetches(&insts, &plan);
        let fill = super::fillproof::prove_evaluated(
            &insts, user_sgprs as u16, &mut wifcomp::ProofTrace::<false>(None), fill_trace,
        );
        let image_fill = if plan.resources.iter().any(|r| r.kind == ResKind::Image && r.written) {
            super::fillproof_image::prove_image(&insts, user_sgprs as u16)
        } else {
            Err(super::fillproof_image::why::NO_STORE)
        };
        let copy = prove_copy(&insts, user_sgprs as u16);
        let unbounded_store = rdna::analysis::unbounded_store(&insts);
        let store_levels = plan.resources.iter().enumerate().map(|(i, r)| {
            if r.kind == ResKind::Image && r.written { super::mipproof::written_levels(&insts, &plan, i) } else { Ok(Vec::new()) }
        }).collect();
        let volume = volume::prove(&insts, &plan, rsrc2);
        let immediate_dword = dispatch_seal::immediate_dword(&insts, &plan);
        // A size or LOD query is no texel read: an image the code only stores to and asks the size of is a store-only image (`reads_texels_of`).
        let texel_free: Vec<Option<rdna::analysis::Resource>> = plan.resources.iter().enumerate()
            .map(|(i, res)| dispatch_seal::texel_free_view(res, &image_uses.get(i).copied().unwrap_or_default())).collect();
        let bounded_volume = plan.resources.iter().enumerate()
            .any(|(i, res)| res.kind == ResKind::Image && res.written
                && !dispatch_seal::reads_texels_of(res, &image_uses.get(i).copied().unwrap_or_default()))
            .then(|| super::storeproof::prove_bounded_volume(&insts, &plan, rsrc2)).flatten();
        let mut group_stores = Vec::new();
        let group_candidate = plan.resources.iter().any(|r| r.kind == ResKind::Image && r.written)
            && super::storeproof::may_select_local_origin(&insts);
        let stores = plan.resources.iter().enumerate().map(|(i, r)| {
            if r.kind != ResKind::Image || !r.written {
                return Ok(Vec::new());
            }
            if group_candidate {
                let mut shapes = Vec::new();
                if super::storeproof::prove_with_groups(&insts, &plan, i, rsrc2, Some(&mut shapes)).is_ok() {
                    group_stores.extend(shapes.into_iter().map(|shape| (i, shape)));
                }
            }
            super::storeproof::prove(&insts, &plan, i, rsrc2)
        }).collect();
        let fmt = rdna::translate::fmtplan::format_plan(&insts, &plan, false);
        let mimg = rdna::translate::mimg_facts(&insts, &plan);
        let class_agnostic = rdna::translate::class_agnostic_images(&insts, &plan);
        let runtime_images = runtime_sampled_images(&insts, &plan);
        let lod_forms = super::lodfeed::forms_by_resource(&insts, &plan, rdna::translate::Stage::Compute);
        let compare_pairs = compare::compare_pairs(&insts, &plan);
        let nonzero_comparison = compare_pairs.first().filter(|_| compare_pairs.len() == 1)
            .and_then(|&pair| dispatch_seal::nonzero_comparison(&insts, &plan, rsrc2, pair));
        let sample_forms = compare::sample_forms(&insts, &plan);
        let buffer_accesses = super::storeproof::buffer_accesses(&insts, &plan, rsrc2);
        Ok(Arc::new(Analysed { plan, image_uses, texel_free, fetches, order, fill, image_fill, copy, unbounded_store, store_levels, stores, buffer_accesses, group_stores, volume, bounded_volume, immediate_dword, fmt, mimg, class_agnostic, runtime_images, lod_forms, lod_feed_slot: std::sync::OnceLock::new(), compare_pairs, nonzero_comparison, sample_forms }))
    }

    pub(super) fn place(&self, arena: &dyn Arena, range: GuestRange, storage: bool) -> Result<Placed, Why> {
        self.place_with::<false>(arena, range, storage, None, (), ())
    }

    pub(super) fn place_watched(&self, arena: &dyn Arena, range: GuestRange, storage: bool, watch: impl Watch) -> Result<Placed, Why> {
        watch.under_predicate("compute.rs::SeamCompute::place", || self.place_with::<false>(arena, range, storage, None, watch, ()))
    }

    fn place_with<const WHAT_IF: bool>(
        &self, arena: &dyn Arena, range: GuestRange, storage: bool,
        mut diagnostics: Option<(&mut ShadowTrace<'_, WHAT_IF>, u64, bool, Option<u64>)>, watch: impl Watch, window: impl Watch,
    ) -> Result<Placed, Why> {
        self.place_sealed_with(arena, range, storage, diagnostics, watch, window, watch)
    }

    #[inline(always)]
    fn place_sealed_with<const WHAT_IF: bool>(
        &self, arena: &dyn Arena, range: GuestRange, storage: bool,
        diagnostics: Option<(&mut ShadowTrace<'_, WHAT_IF>, u64, bool, Option<u64>)>, watch: impl Watch, window: impl Watch, seal: impl Watch,
    ) -> Result<Placed, Why> {
        let check = if range.len == 0 { "binding.resource.null" } else { "binding.resource.placement" };
        seal.seal_range_call("compute.rs::SeamCompute::place", check, "native placement of the requested guest range", |context| {
            if let Some((batch, input)) = context {
                let mut evaluation = super::issue::allwhy::what_if::wifrange::command_evaluation(batch, input);
                self.place_evaluated(arena, range, storage, diagnostics, watch, window, &mut evaluation)
            } else {
                self.place_evaluated(arena, range, storage, diagnostics, watch, window, &mut rdna::seal::Evaluation::off())
            }
        })
    }

    #[inline(always)]
    pub(super) fn place_evaluated<const WHAT_IF: bool, Q: rdna::seal::EvaluationPolicy>(
        &self, arena: &dyn Arena, range: GuestRange, storage: bool,
        diagnostics: Option<(&mut ShadowTrace<'_, WHAT_IF>, u64, bool, Option<u64>)>, watch: impl Watch, window: impl Watch,
        evaluation: &mut rdna::seal::Evaluation<'_, Q>,
    ) -> Result<Placed, Why> {
        let result = self.decide_place(arena, range, storage, diagnostics, watch, window, evaluation);
        rdna::consume_decision!(Q, evaluation, "range.compute_place.use", result)
    }

    #[inline(always)]
    fn decide_place<const WHAT_IF: bool, Q: rdna::seal::EvaluationPolicy>(
        &self, arena: &dyn Arena, range: GuestRange, storage: bool,
        mut diagnostics: Option<(&mut ShadowTrace<'_, WHAT_IF>, u64, bool, Option<u64>)>, watch: impl Watch, window: impl Watch,
        evaluation: &mut rdna::seal::Evaluation<'_, Q>,
    ) -> Result<Placed, Why> {
        let epoch = diagnostics.as_ref().and_then(|(_, _, _, epoch)| *epoch);
        let base = range.base;
        let len = range.len;
        let validated = super::ranges::guest_range_with(base, len, watch);
        if watch.enabled() {
            if len == 0 {
                watch.exact(R::ResourceNull, !storage || self.gpu.null_storage(), Some(base));
            } else {
                let storage_fits = !storage || len <= self.gpu.max_range();
                let shader_fits = u32::try_from(len).is_ok();
                watch.exact(R::ResourceStorageLength, storage_fits, Some(len));
                watch.exact(R::ResourceShaderLength, shader_fits, Some(len));
                // VUID-VkWriteDescriptorSet-descriptorType-00333 applies without
                // shader64BitIndexing. The range "must be less than or equal to
                // VkPhysicalDeviceLimits::maxStorageBufferRange".
                // Encode the domain of nonempty spans as bytes minus one.
                let cap = if storage { self.gpu.max_range() } else { u64::MAX };
                watch.record(R::ResourceStorageLength, 1, RangeOutcome::UnsignedWindow {
                    lo: u64::from(cap == 0), hi: cap.saturating_sub(1), max: u64::MAX - 1,
                }, None, Some("nonempty_range_bytes_minus_one"));
                watch.record(R::ResourceShaderLength, 1, RangeOutcome::UnsignedWindow {
                    lo: 0, hi: u64::from(u32::MAX) - 1, max: u64::MAX - 1,
                }, None, Some("nonempty_range_bytes_minus_one"));
                if !(storage_fits && shader_fits) && validated.is_ok() {
                    watch.under_proof("resource_size_limits_allow_placement", || {
                        let placed = arena.locate(range);
                        watch.result(R::ResourcePlace, &placed);
                    });
                }
            }
        }
        validated.map_err(|name| Why::at(name, base))?;
        if len == 0 {
            let allowed = compute_decision!(@scope epoch.and_then(|_| diagnostics.as_mut().and_then(|(t, ..)| t.seal_scope())), epoch.unwrap_or_default(),
                STORAGE_NULL, storage_null_available_with(|| compute_empty_binding(storage, || self.gpu.null_storage(), evaluation)));
            decisive_table_visit(watch, R::ResourceNull, 0, "empty_resource_has_valid_storage_route", allowed, Some(base));
            if !allowed {
                return Err(Why::at("buffer_null_descriptor_unavailable", base));
            }
            return Ok(Placed { buf: None, range, offset: 0, vk_range: 0, bias: 0 });
        }
        let storage_fits = compute_decision!(@scope epoch.and_then(|_| diagnostics.as_mut().and_then(|(t, ..)| t.seal_scope())), epoch.unwrap_or_default(),
            STORAGE_EXTENT, storage_range_fits_with(|| compute_storage_length(storage, len, || self.gpu.max_range(), evaluation)));
        decisive_table_visit(watch, R::ResourceStorageLength, 0, "nonempty_storage_range_fits_device_limit", storage_fits, Some(len));
        if !storage_fits {
            return Err(Why::named(refusal::BUFFER_UNRESOLVED, "buffer_over_device_range", base));
        }
        let shader_fits = compute_shader_length(len, evaluation);
        decisive_table_visit(watch, R::ResourceShaderLength, 0, "nonempty_buffer_length_fits_shader_dword", shader_fits, Some(len));
        if !shader_fits {
            return Err(Why::at("buffer_over_shader_range", base));
        }
        let located = compute_decision!(@scope epoch.and_then(|_| diagnostics.as_mut().and_then(|(t, ..)| t.seal_scope())), epoch.unwrap_or_default(),
            BUFFER_PLACE, locate_compute_buffer_with(|| compute_locate(arena, range, evaluation)));
        if WHAT_IF && let Some((trace, resource, true, _)) = diagnostics.as_mut() {
            let (taken, route) = match located {
                Ok(_) => (true, "global_pointer_mapped"),
                Err(_) => (false, "global_pointer_unmapped"),
            };
            trace.indexed(ShadowCheck::BufferPlace, *resource, 1, ShadowOutcome::Selector { taken, route },
                located.as_ref().err().copied());
        }
        watch.result(R::ResourcePlace, &located);
        decisive_table_visit(watch, R::ResourcePlace, 0, "arena_places_proved_guest_range", located.is_ok(), Some(base));
        if watch.enabled() && storage && located.is_err() {
            watch.under_proof("storage_descriptor_has_placed_buffer", || {
                super::ranges::observe_unplaced_storage(Some(len), self.gpu.storage_align().max(4), self.gpu.max_range(), watch);
            });
        }
        let buf = located.map_err(|n| Why::named(refusal::BUFFER_UNRESOLVED, n, base))?;
        let (offset, vk_range, bias) = if storage {
            let max = self.gpu.max_range();
            compute_decision!(@scope epoch.and_then(|_| diagnostics.as_mut().and_then(|(t, ..)| t.seal_scope())), epoch.unwrap_or_default(),
                STORAGE_WINDOW, place_storage_window(buf.offset, len, self.gpu.storage_align().max(4), max, window))
                .map_err(|n| Why::named(refusal::BUFFER_UNRESOLVED, n, base))?
        } else {
            (buf.offset, len, 0)
        };
        Ok(Placed { buf: Some(buf), range, offset, vk_range, bias: u64::from(bias) })
    }

    /// The next free watchdog slot for the dispatch at `at`: its range of the frame's buffer. The first slot of the
    /// frame zeroes the whole buffer, so each slot's own range needs no barrier against the others.
    #[cfg(feature = "loop-watchdog")]
    fn take_watchdog(&mut self, at: &At, cx: &mut Ctx<'_>) -> Result<BufRef, Why> {
        let buffer = self.gpu.watchdog().map_err(Why::new)?;
        let n = self.watchdog.len() as u64;
        if n >= WATCHDOG_SLOTS {
            return Err(Why::new(refusal::WATCHDOG_SLOTS_FULL));
        }
        if n == 0 {
            cx.io.rec.cp_fill(BufRef { buffer, offset: 0, len: WATCHDOG_SLOTS * WATCHDOG_SLOT_BYTES }, 0).map_err(Why::new)?;
        }
        self.watchdog.push(*at);
        Ok(BufRef { buffer, offset: n * WATCHDOG_SLOT_BYTES, len: WATCHDOG_RANGE })
    }

    /// The resource specs the dispatch's own descriptors give, by the plan's resource index (`DispatchSpecs`): the rule
    /// the loop in `run` checks each Buffer and Image against the stored program's. Reads descriptor words only; records
    /// nothing. The user data is the dispatch's own, its user-SGPR count from the dispatch's own RSRC2.
    #[inline(always)]
    fn dispatch_specs(&mut self, arena: &dyn Arena, unrun: Option<super::issue::seam::BookRef<'_>>, at: &At, regs: &Regs, program: u64) -> Result<(Vec<Option<ResSpec>>, bool), Why> {
        self.dispatch_specs_with_copy_proof(arena, unrun, at, regs, program, super::copyproof::prove)
    }

    fn dispatch_specs_with_copy_proof(
        &mut self, arena: &dyn Arena, unrun: Option<super::issue::seam::BookRef<'_>>, at: &At, regs: &Regs, program: u64,
        prove_copy: impl FnOnce(&[rdna::Inst], u16) -> Result<super::copyproof::CopyShape, &'static str>,
    ) -> Result<(Vec<Option<ResSpec>>, bool), Why> {
        let user_sgprs = (regs.get(Space::Sh, REG_RSRC2) >> 1) & 0x1F;
        if user_sgprs > MAX_USER_SGPRS {
            return Err(Why::new(refusal::USER_SGPR_OVER_16));
        }
        let code_base = program_address(regs);
        let analysed = self.plan_with_copy_proof(arena, program, code_base, regs.get(Space::Sh, REG_RSRC2), tid_seeds(regs), prove_copy)?;
        self.dispatch_specs_of::<false>(arena, unrun, at, regs, &analysed, spec_reads_carry(unrun))
    }

    fn dispatch_specs_of<const OBSERVE: bool>(&self, arena: &dyn Arena, unrun: Option<super::issue::seam::BookRef<'_>>, at: &At, regs: &Regs, analysed: &Analysed, allow_lax: bool) -> Result<(Vec<Option<ResSpec>>, bool), Why> {
        let user_sgprs = (regs.get(Space::Sh, REG_RSRC2) >> 1) & 0x1f;
        let code_base = program_address(regs);
        let user: Vec<u32> = (0..user_sgprs).map(|i| regs.get(Space::Sh, REG_USER_DATA + i)).collect();
        let plan = &analysed.plan;
        let lax = allow_lax.then_some(&self.lax);
        let guest = super::guest::GuestReader::<OBSERVE> { arena, stale: &self.stale, unrun, blanket: true, log: None, sub: arena.submission(at.queue, at.submit), lax, watch: () };
        let bindings = super::ranges::RecordedBindings::new(plan);
        let mut addresses = false;
        let specs = plan.resources.iter().enumerate().map(|(i, res)| {
            if !matches!(res.kind, ResKind::Buffer | ResKind::Image | ResKind::ImageTable) {
                return Ok(None);
            }
            if res.kind == ResKind::ImageTable {
                let source = match prove_table_source::<OBSERVE, ()>(&guest, plan, i, &bindings, &user, code_base) {
                    Ok(source) => source,
                    // (The empty-table form is a `--run-all` stand-in only: carry changes the descriptor words' reads, not what an unreadable table is.)
                    Err(e) if lax.is_some() && unrun.is_some_and(|u| u.run_all()) && table_can_be_empty(e.verdict) => {
                        // The capture stores this same instruction-defined form for an empty table.
                        return analysed.mimg.get(&i).map(super::stagedecode::table_form).transpose().map_err(Why::new);
                    }
                    Err(e) => return Err(e),
                };
                return match read_table(&guest, source, OBSERVE)? {
                    TableRead::Cpu(entries, _) => {
                        let spec = table_spec(&entries);
                        if OBSERVE && spec.is_none() {
                            return Err(Why::new("image_table_no_entry"));
                        }
                        Ok(spec)
                    }
                    TableRead::Device(_) => Ok(None),
                };
            }
            let Some(w) = dispatch_descriptor(&guest, res, &user, code_base)? else {
                // A descriptor a shader of the frame wrote: its spec is the stored variant's, never decoded here.
                addresses = true;
                return Ok(None);
            };
            if res.kind == ResKind::Buffer {
                return Ok(Some(buffer_spec(res.formatted, &Vsharp::decode(&w))));
            }
            // (An unbound T# is its zero stand-in's, as the bind below takes it: `stagedecode::bound_image_words`, covdesc2t2 R3.)
            let t = Tsharp::decode(&super::stagedecode::bound_image_words(w, analysed.mimg.get(&i), res.written, res.read));
            image_spec(&t).map(Some).map_err(|n| Why::named(refusal::SPEC_DIFFERS, n, t.base))
        }).collect::<Result<Vec<_>, Why>>()?;
        Ok((specs, addresses))
    }

    fn what_if_specs(&self, at: &At, regs: &Regs, cx: &Ctx<'_>, plan: &Plan) -> Vec<ReplayResourceSpec> {
        if plan.resources.is_empty() {
            return Vec::new();
        }
        let count = ((regs.get(Space::Sh, REG_RSRC2) >> 1) & 0x1f).min(MAX_USER_SGPRS);
        let mut mask = 0;
        let mut user = [0; MAX_USER_SGPRS as usize];
        for i in 0..count {
            let reg = REG_USER_DATA + i;
            if regs.proven(Space::Sh, reg) {
                user[i as usize] = regs.get(Space::Sh, reg);
                mask |= 1 << i;
            }
        }
        // This report has a read-only context. GuestReader counts its gaps at the read site.
        let carried = LiveWordLog::default();
        let guest = super::guest::GuestReader::<true> {
            arena: cx.io.arena, stale: &self.stale, unrun: cx.unrun.book(),
            blanket: true, log: None, sub: cx.io.arena.submission(at.queue, at.submit),
            lax: live_word_log(&cx.unrun, &carried), watch: (),
        };
        replay_resource_specs(&guest, plan, &user[..count as usize], mask, program_address(regs))
    }

    fn stopped_receipt_selector(&self, at: &At, id: &ComputeId, regs: &Regs, cx: &Ctx<'_>) -> Option<u64> {
        if cx.unrun.tainted_now() || [REG_RSRC1, REG_RSRC2, REG_NUM_THREAD_X, REG_NUM_THREAD_X + 1, REG_NUM_THREAD_X + 2]
            .into_iter().any(|reg| !regs.proven(Space::Sh, reg))
        {
            return None;
        }
        let header = DispatchHeader::read(regs).ok()?;
        let resources = self.what_if_compute_specs(at, id.cs.get(), regs, cx).ok()?;
        let specs = resources.specs.into_iter().collect::<Option<_>>()?;
        Some(super::savedstore::compute_receipt_selector(
            regs.get(Space::Sh, REG_RSRC1), header, id.spec.wave64, specs, resources.needs_addresses,
        ))
    }

    fn run_observation<const ALL_WHY: bool, const WHAT_IF: bool>(
        &mut self, at: &At, d: &DispatchPacket, program: u64, regs: &Regs, cx: &mut Ctx<'_>,
        notes: &mut Vec<Hole>, mut evidence: Option<&mut allwhy::Evidence>, trace: &mut ShadowTrace<'_, WHAT_IF>,
        watch: impl Watch, key_use: &mut Option<TracedDispatch>, pair_trace: &mut Option<Box<pair_trace::Dispatch>>,
    ) -> Result<(), Why> {
        // (`DS_HEAP_PROBE`: names the program of the command whose writes follow; one relaxed flag read when off.)
        crate::heapprobe::set_program(program);
        // The recorder's write epoch before this command declares anything (`resolve::Stamp`).
        let epoch0 = cx.io.rec.write_epoch();
        trace.overwrite_epoch(epoch0);
        let run_all = cx.unrun.run_all();
        // G487: `carry` is true for a live call and for `--run-all`. A missing input proof of a carrying command is a counted taint reason,
        // never a skip; `run_all` alone keeps the replay's stand-ins and its transitive taint.
        let carry = cx.unrun.carry();
        self.lax.borrow_mut().clear();
        if carry {
            // The image store's owed-read notes (`--run-all` also its stand-ins) of an earlier command are not this command's.
            let _ = cx.images.take_stand_ins();
        }
        if !compute_decision!(trace, epoch0, PREDICATION, predication_allows(d.predicated)) {
            return Err(Why::new(refusal::PREDICATION_UNPROVEN));
        }
        // COMPUTE_SHADER_EN clear: no waves launch, so there is nothing to look up, bind or record (an unknown initiator bit is refused first,
        // below). Counted: `compute_shader_en_clear_noop`.
        if !compute_decision!(trace, epoch0, ENABLE, execute_shader(d.initiator)) {
            if C::ENABLED { cx.images.note_compute_launch(super::images::name::COMPUTE_SHADER_EN_CLEAR_NOOP); }
            if WHAT_IF && run_all && let Some(scope) = trace.scope() {
                scope.shader_probe.no_work(*at, 0, tr::Stage::Compute, "compute_shader_en_clear_noop");
            }
            return Ok(());
        }
        if ALL_WHY && d.groups.is_none_or(|groups| !groups.contains(&0)) {
            let evidence = evidence.as_deref_mut().expect("run-all evidence");
            evidence.unevaluated("dispatch_recording:command_buffer");
            evidence.unevaluated("dispatch_recording:sgpr_upload");
            evidence.unevaluated("dispatch_recording:descriptor_and_launch_record");
        }
        let cs = NonZeroU64::new(program).ok_or(Why::new(refusal::PGM_EMPTY))?;
        let wave64 = d.initiator & INITIATOR_W32 == 0;
        let id = ComputeId { cs, spec: ComputeSpec { wave64 } };
        // One id under several stored programs of different resource facts (`STORE_SPEC_AMBIGUOUS`): the store's lookup
        // chooses by the dispatch's own descriptors, by the equality the loop below checks again against what it chose.
        // A store with no program for it (`STORE_MISS`) is the store input's own refusal of this dispatch, when it recorded one.
        let missed = |cx: &Ctx<'_>, name: &'static str| match name {
            refusal::STORE_MISS => Why::new(cx.shaders.compute_refusal(at.packet).unwrap_or(name)),
            _ => Why::new(name),
        };
        // `--run-all`: a program the strict store lacks comes from the lax store, if there is one (`lax`: its forms and slots, the
        // refusal it covers); the dispatch is tainted `stand_in:lax_<form>` below. Never outside `--run-all`.
        let mut stand_in: Option<(LaxProgram, &'static str)> = None;
        macro_rules! stop_lookup {
            ($name:expr, $lookup:expr) => {
                if WHAT_IF && let Some(scope) = trace.scope() {
                    allwhy::what_if::translation_seal::stopped_compute(
                        scope, *at, cx.shaders, &id, $name, $lookup,
                        self.stopped_receipt_selector(at, &id, regs, cx),
                    );
                }
            };
        }
        // One program of an id serves every dispatch of it (no variants): `compute` answers it; only the resource facts the program
        // could not name alone (an image's dimension and class) choose among several, by the dispatch's own specs.
        let mut by_header: Option<DispatchHeader> = None;
        // Either native lookup may populate the shared analysis cache. Seal
        // the copy analysis where it is built, without walking cached code again.
        let mut copy_recording = if WHAT_IF {
            trace.scope().and_then(|scope| scope.native_seal_capture)
                .map(|capture| (capture, rdna::seal::WitnessBatch::default()))
        } else {
            None
        };
        let mut prove_copy = |insts: &[rdna::Inst], user_sgprs| {
            if let Some((capture, batch)) = &mut copy_recording {
                let mut recording = ShadowTrace::<false, true>::with_copy_replay(batch, *capture, *at, epoch0);
                super::copyproof::prove_recorded(insts, user_sgprs, &mut recording)
            } else {
                super::copyproof::prove(insts, user_sgprs)
            }
        };
        let (prog, specs) = {
            match compute_decision!(trace, epoch0, STORE_ID, lookup_store_id(cx.shaders, &id)) {
                Ok(p) => (p, None),
                // One id under several stored headers: the dispatch's own RSRC2 and thread counts choose (one compare per stored
                // program of the id, only for such an id).
                Err(refusal::STORE_HEADER_AMBIGUOUS) => {
                    let header = compute_decision!(trace, epoch0, HEADER_DECODE, decode_store_header(regs));
                    let header = match header {
                        Ok(header) => header,
                        Err(name) => {
                            stop_lookup!(name, name);
                            return Err(Why::new(name));
                        }
                    };
                    match compute_decision!(trace, epoch0, STORE_HEADER, lookup_store_header(cx.shaders, &id, &header)) {
                        Ok(p) => {
                            by_header = Some(header);
                            (p, None)
                        }
                        Err(n) => match run_all.then(|| cx.shaders.lax_compute(&id, None)).flatten() {
                            Some(l) => {
                                let covers = missed(cx, n).hole;
                                stand_in = Some((l.clone(), intern_name(&covers)));
                                (l.program, None)
                            }
                            None => {
                                let why = missed(cx, n);
                                stop_lookup!(why.verdict, n);
                                return Err(why);
                            },
                        },
                    }
                }
                Err(refusal::STORE_SPEC_AMBIGUOUS) => {
                    // A descriptor a shader of the frame wrote has no spec here (`None`): it is checked on the device against the stored one.
                    let (specs, addresses) = match compute_decision!(trace, epoch0, STORE_SPECS,
                        adopt_dispatch_specs_from(|| {
                            self.dispatch_specs_with_copy_proof(cx.io.arena, cx.unrun.book(), at, regs, program, &mut prove_copy)
                        }))
                    {                        Ok(specs) => specs,
                        Err(why) => {
                            if C::ENABLED {
                                self.table_census.note(Err(why.verdict));
                            }
                            stop_lookup!(why.verdict, why.verdict);
                            return Err(why);
                        }
                    };
                    match compute_decision!(trace, epoch0, STORE_SPEC_LOOKUP, lookup_store_specs(cx.shaders, &id, &specs, addresses)) {
                        Ok(p) => (p, Some((specs, addresses))),
                        Err(n) => match run_all.then(|| cx.shaders.lax_compute(&id, Some(&specs[..]))).flatten() {
                            Some(l) => {
                                let covers = missed(cx, n).hole;
                                stand_in = Some((l.clone(), intern_name(&covers)));
                                (l.program, Some((specs, addresses)))
                            }
                            None => {
                                let why = missed(cx, n);
                                stop_lookup!(why.verdict, n);
                                return Err(why);
                            }
                        },
                    }
                }
                Err(n) => match run_all.then(|| cx.shaders.lax_compute(&id, None)).flatten() {
                    Some(l) => {
                        let covers = missed(cx, n).hole;
                        stand_in = Some((l.clone(), intern_name(&covers)));
                        (l.program, None)
                    }
                    None => {
                        let why = missed(cx, n);
                        stop_lookup!(why.verdict, n);
                        return Err(why);
                    },
                },
            }
        };
        if C::ENABLED && !ALL_WHY && !WHAT_IF && let Some(trace_keys) = &self.replay_keys {
            *key_use = trace_keys.select(prog.object.shader);
        }
        let trace_store = cx.shaders;
        let selected_for_pair_trace = |pair: &mut pair_trace::Dispatch| {
            let specs = specs.as_ref().map(|(specs, addresses)| (specs.as_slice(), *addresses));
            let lookup = if specs.is_some() { "specs" } else if by_header.is_some() { "header" } else { "id" };
            let key = trace_store.selected_compute_store_key(&id, by_header.as_ref(), specs, prog.object.shader);
            pair.selected(lookup, prog.object.shader, key);
        };
        if let Some(pair) = pair_trace.as_deref_mut() {
            selected_for_pair_trace(pair);
        }
        if WHAT_IF && let Some(scope) = trace.scope() {
            scope.translation_compute = Some(SelectedComputeReceipt {
                id, shader: prog.object.shader, header: by_header, specs: specs.clone(),
                substitute: stand_in.as_ref().map(|(_, name)| *name),
            });
        }
        if ALL_WHY {
            if let Some((lax, refusal)) = &stand_in {
                let evidence = evidence.as_mut().expect("run-all evidence");
                for form in &lax.forms {
                    evidence.stand_in(refusal, &format!("{}{}", super::issue::taint::STAND_IN_LAX, form));
                }
            }
        }
        #[cfg(feature = "live5-timing")]
        super::live5time::mark(super::live5time::Part::DPlan);
        if C::ENABLED && prog.denorm32_left {
            cx.images.note_float_module(ash::vk::Handle::as_raw(prog.object.shader));
        }
        if let Some((n, detail)) = compute_decision!(trace, epoch0, INITIATOR, check_initiator(d.initiator)) {
            return Err(Why { detail, ..Why::new(n) });
        }
        let mut local = [0u32; 3];
        for (k, l) in local.iter_mut().enumerate() {
            let w = regs.get(Space::Sh, REG_NUM_THREAD_X + k as u32);
            if !compute_decision!(trace, epoch0, PARTIAL, partial_count_is_clear(w)) {
                return Err(Why::new(refusal::PARTIAL_GROUP));
            }
            *l = w & 0xFFFF;
        }
        if !compute_decision!(trace, epoch0, PARTIAL_ENABLE, check_partial_enable(d.initiator, regs)) {
            return Err(Why::new(refusal::PARTIAL_TG_EN_WITHOUT_COUNTS));
        }
        if !compute_decision!(trace, epoch0, HEADER_MATCH, check_store_header_match(local, regs, &prog)) {
            return Err(Why::new(refusal::REGS_DIFFER_HEADER));
        }
        let register_refusal = if WHAT_IF && trace.scope().is_some() {
            // The fast mask check and the detailed checks share FIELDS.
            // Replay consumes the detailed decisions in their native
            // refusal order. Strict and live keep the mask fast path.
            FIELDS.iter().filter(|f| f.space == Space::Sh).find_map(|f| {
                compute_decision!(trace, epoch0, REGISTER_FIELD, check_compute_field(regs, f, Some(&prog)))
            }).or_else(|| compute_decision!(trace, epoch0, PROGRAM_USE, program_use(regs, &prog))).or_else(|| {
                compute_decision!(trace, epoch0, PARTIAL_PROGRAM, partial_tail_program(&regs.tail, &prog))
            }).or_else(|| {
                let field = regs.get(Space::Sh, REG_RSRC1) & checks().vgpr_mask;
                let recorded = compute_decision!(trace, epoch0, REGISTER_VGPR, check_compute_vgpr(field, &prog, wave64));
                if W::ENABLED && let Some(scope) = trace.scope() {
                    let _ = registers_refusal_what_if(
                        regs, &prog, wave64, *at, || crate::gpu::offer_modes::current().digest_bits(),
                        W::store_vgpr_inputs(&self.store_vgprs), &mut scope.translation_seal, &mut scope.sealed,
                    );
                }
                recorded
            })
        } else {
            registers_refusal(regs, &prog, wave64)
        };
        if let Some((n, a)) = register_refusal {
            return Err(Why { detail: Some(a), ..Why::new(n) });
        }
        let user_sgprs = user_sgpr_count(prog.rsrc2);
        if !compute_decision!(trace, epoch0, USER_SGPRS, user_sgprs_fit(user_sgprs)) {
            return Err(Why::new(refusal::USER_SGPR_OVER_16));
        }

        // The launch: direct groups, or the arguments. Arguments the device cannot use as they are (thread
        // dimensions) are read as guest words: the CPU view, or what the walk read back of a range a shader wrote.
        // The first group: COMPUTE_START unless FORCE_START_AT_000 is set (`direct_launch`; the direct form's own, below).
        let mut start = if d.initiator & INITIATOR_FORCE_START_AT_000 != 0 { [0; 3] } else { start_of(regs) };
        let thread_dims = d.initiator & INITIATOR_USE_THREAD_DIMENSIONS != 0;
        let mut args: Option<BufRef> = None;
        let ordered_arguments = d.indirect.is_some() && cx.unrun.is_live() && !run_all
            && cx.io.arena.visibility().is_ok();
        // Pages of the arguments the CPU rewrote between reads: this submission's version goes on the device before the launch.
        let mut args_pages: Vec<(u64, u32)> = Vec::new();
        let mut whole_threads = true;
        // `groups` is the end value of the launch in groups (the count itself without a start); `count` is what runs.
        let mut count = [0u32; 3];
        let mut past_end = false;
        let groups = match (d.groups, d.indirect) {
            (Some(g), None) => {
                let l = direct_launch_with(g, start_of(regs), d.initiator, local, self.gpu.max_group_count(), trace, epoch0).map_err(Why::new)?;
                (start, count, past_end, whole_threads) = (l.base, l.count, l.past_end, l.whole_threads);
                l.end
            }
            (None, Some(r)) => {
                // An image's bytes the arguments lie in are put in the arena first (the args job reads them there).
                serve_images(cx, r).map_err(|n| Why::at(n, r.base))?;
                let buf = compute_decision!(trace, epoch0, INDIRECT_PLACEMENT, place_indirect(cx.io.arena, r))
                    .map_err(|n| Why::named(refusal::BUFFER_UNRESOLVED, n, r.base))?;
                // The arguments a skipped command may have written are not what the device holds.
                if !ordered_arguments && compute_decision!(trace, epoch0, INDIRECT_WRITER, check_indirect_writer(&cx.unrun, r)) {
                    if !carry {
                        return Err(Why { detail: Some(cx.unrun.refusal_count(true)), ..Why::at(refusal::INDIRECT_ARGS_UNRUN_WRITER, r.base) });
                    }
                    // `--run-all` and a live call (G487): the device reads them as they stand, and the args job checks the counts it launches by.
                    let roots = cx.unrun.roots_or_unknown(r);
                    cx.unrun.taint_note(refusal::INDIRECT_ARGS_UNRUN_WRITER, r.base, &roots);
                }
                // Bytes the save does not hold (a hole under the arguments) are not what the device should launch by: refused by the
                // hole's kind (`--run-all`: tainted, as any read of what the save does not prove), unless the hole is a page the CPU
                // rewrote between reads and the save holds this submission's version of it (swapped in below).
                if let Some(kind) = cx.io.arena.save_hole(r) {
                    match super::guest::rewrote_pages(cx.io.arena, &self.written, cx.io.arena.submission(at.queue, at.submit), r) {
                        Some(pages) => args_pages.extend(pages),
                        None if run_all => cx.unrun.taint_note(super::draw::save_kind_name(kind), r.base, &[]),
                        None => return Err(Why::named(refusal::DESC_NOT_PROVEN, kind, r.base)),
                    }
                }
                // Vulkan has no indirect form of vkCmdDispatchBase: a start offset cannot be launched by the arguments.
                compute_decision!(trace, epoch0, INDIRECT_START, check_indirect_start(start)).map_err(|name| Why::at(name, r.base))?;
                // No word of the arguments is read here: the args job copies them to the engine's ring (thread dimensions turned
                // into groups, counts checked against `maxComputeWorkGroupCount`) and the launch reads them from there.
                args = Some(compute_decision!(trace, epoch0, INDIRECT_EXTENT, adopt_indirect_arguments(buf)));
                [0; 3]
            }
            _ => return Err(Why::new(refusal::PACKET_SHORT)),
        };
        if args.is_none() {
            if past_end {
                // DIM is below START: the launch is empty (`dispatch_start_past_end`).
                if C::ENABLED { cx.images.note_compute_launch(super::images::name::DISPATCH_START_PAST_END); }
                if WHAT_IF && run_all && let Some(scope) = trace.scope() {
                    scope.shader_probe.no_work(*at, 0, tr::Stage::Compute, "dispatch_start_past_end");
                }
                return Ok(());
            }
            if !compute_decision!(trace, epoch0, ZERO_WORK, direct_count_nonzero(count)) {
                // Nothing to run (the old core counts a no-op too).
                if WHAT_IF && run_all && let Some(scope) = trace.scope() {
                    scope.shader_probe.no_work(*at, 0, tr::Stage::Compute, "group_count");
                }
                return Ok(());
            }
        }
        // The launch is whole groups from the origin (a fill proof needs it): no start offset, no arguments, and a
        // thread count that is not rounded up to a group.
        let whole_groups = overwrite::whole_groups(start, args.is_some(), whole_threads);

        // The program's resources, as its own code names them.
        let code_base = program_address(regs);
        #[cfg(feature = "live5-timing")]
        super::live5time::mark(super::live5time::Part::DSetup);
        let analyse_without_comp = |this: &mut Self| watch.seal_range_call(
            "compute/survey.rs::binding_ranges_for_dispatch",
            "binding.plan",
            "selected dispatch program, RSRC2 and launch registers",
            |context| match context {
                Some((batch, input)) => {
                    let mut evaluation = rdna::seal::Evaluation::<rdna::seal::On>::begin(batch, || input);
                    this.plan_evaluated(cx.io.arena, program, code_base, prog.rsrc2, tid_seeds(regs), &mut evaluation)
                }
                None => this.plan(cx.io.arena, program, code_base, prog.rsrc2, tid_seeds(regs)),
            },
        );
        let analysed = if let Some((at, scope)) = trace.seal_scope() {
            let (mut plan, mut fill) = scope.compute_plan_evaluations(at, epoch0, dispatch_seal::STORE_PLAN);
            watch.seal_range_call(
                "compute/survey.rs::binding_ranges_for_dispatch", "binding.plan",
                "selected dispatch program, RSRC2 and launch registers",
                |context| {
                    let mut native = || dispatch_seal::adopt_compute_plan_with_copy(
                        &mut plan, self, cx.io.arena, program, code_base, prog.rsrc2, tid_seeds(regs), &mut fill, &mut prove_copy,
                    );
                    if let Some((batch, input)) = context {
                        let mut evaluation = Evaluation::<rdna::seal::On>::begin(batch, || input);
                        self::adopt_range_plan(&mut evaluation, native)
                    } else {
                        native()
                    }
                },
            )
        } else {
            analyse_without_comp(self)
        };
        let analysed = analysed?;
        let user: Vec<u32> = (0..user_sgprs).map(|i| regs.get(Space::Sh, REG_USER_DATA + i)).collect();
        let conditional = if self.live && !ALL_WHY && !WHAT_IF && !run_all && prog.object.bindless
            && !d.predicated && whole_groups && !cx.unrun.tainted_now()
            && let Some(guard) = &analysed.nonzero_comparison && guard.local == local
            && let Some(source) = analysed.plan.resources.get(guard.source)
            && source.dwords.iter().all(|word| survey::prov_registers_proved(word, regs))
        {
            let carried = LiveWordLog::default();
            let conditional = (|| {
                let guest = Guest { arena: cx.io.arena, stale: &self.stale, unrun: cx.unrun.book(), blanket: true,
                    log: None, sub: cx.io.arena.submission(at.queue, at.submit),
                    lax: live_word_log(&cx.unrun, &carried), watch: () };
                let mut words = [0; 8];
                if source.dwords.len() != words.len() { return None; }
                for (word, prov) in words.iter_mut().zip(&source.dwords) {
                    let Val::Known(value) = dispatch_seal::read_descriptor_word(&mut Evaluation::off(), &guest, prov, &user, code_base).ok()? else { return None };
                    *word = value;
                }
                if guest.carried_len() != 0 { return None; }
                let texture = Tsharp::decode(&words);
                let span = super::issue::seam::Span { base: texture.base, lo: 0, hi: 0, first: 0, count: 1 };
                if texture.ty != 9 || texture.dst_sel & 7 != 4
                    || super::images::view_range(&texture) != (0, 0) || super::images::texture_layers(&words) != (0, 1)
                    || cx.io.arena.visibility().is_err()
                {
                    return None;
                }
                let surface = cx.images.held(texture.base)?;
                let spec = super::images::texture_spec(&words).ok()?;
                if spec.format != surface.format || surface.extent.depth != 1
                    || (spec.t.width, spec.t.height) != (surface.extent.width, surface.extent.height)
                    || groups[0].checked_mul(local[0])? > surface.extent.width
                    || groups[1].checked_mul(local[1])? > surface.extent.height
                {
                    return None;
                }
                let operation = cx.io.rec.begin_resource_operation(*at, 0).ok()?;
                let pin = super::resolve::pin_selected_images(cx.io.arena, &mut *cx.images, operation,
                    std::iter::once(super::resolve::ImageInput { surface, span, depth_compare: false, expected: None })).ok()?;
                if !pin.zero { return None; }
                let evidence = super::native_shader::DispatchInputEvidence {
                    user: &[], plan: &analysed.plan, scalar: &|_, _| None,
                    image: &|pc, res, component| ((pc, res, component) == (guard.pc, guard.source, 0)).then_some(0),
                };
                let form = cx.shaders.conditional_compute(id, prog.object.shader, &evidence)?;
                Some((form, (surface, span), pin.versions))
            })();
            note_carried(&mut cx.unrun, false, carried.into_inner(), &[]);
            conditional
        } else { None };
        let prog = conditional.as_ref().map_or_else(|| prog.clone(), |(form, _, _)| form.program.clone());
        let analysed = conditional.as_ref().map_or(analysed, |(form, _, _)| form.analysis.clone());
        let plan = &analysed.plan;
        // The graphics pipe ignores ORDER_MODE and the ISA promises no launch order, so a program whose result depends on the order of its
        // waves gets a valid result in any order (`WaveOrder::AnyValid`, counted); the forms whose order the ISA defines keep the refusal.
        if !compute_decision!(trace, epoch0, GFX_ORDER, gfx_order_allowed(analysed.order, at.queue)) {
            return Err(Why::at(refusal::GFX_DISPATCH_ORDER_UNPROVEN, code_base));
        }
        if !compute_decision!(trace, epoch0, APPEND_ORDER, append_order_allowed(analysed.order, d.initiator)) {
            return Err(Why::at(refusal::ORDERED_APPEND_WITH_ORDERED_COUNT, code_base));
        }
        if C::ENABLED && analysed.order == WaveOrder::AnyValid {
            cx.images.note_compute_launch(super::images::name::DISPATCH_ORDER_ANY_VALID);
        }
        // ORDERED_APPEND_* with no ordered-count instruction in the program, and TUNNEL_ENABLE: no effect, counted (`launch_rule_notes`).
        if C::ENABLED { launch_rule_notes(d.initiator, &regs.tail, d.groups.is_none(), |row| cx.images.note_compute_launch(row)); }
        if !compute_decision!(trace, epoch0, BINDING_COUNT, program_bindings_match(plan, &prog)) {
            // A table is stored only in the bindless form: a plain program of the id has none.
            if !prog.object.bindless && plan.resources.iter().any(|r| r.kind == ResKind::ImageTable) {
                return Err(Why::new(refusal::IMAGE_TABLE));
            }
            return Err(Why::new(refusal::PLAN_DIFFERS_STORE));
        }
        let bindless = prog.object.bindless;
        let pairs = if bindless { tr::sampler_pairs(plan) } else { Vec::new() };
        // The LOD feedback (`lodfeed`): a program stored with it counts the explicit-LOD samples of the counted T# it reads, into the frame's
        // feedback buffer; one stored without it is named for each counted T# (`FORM_NOT_FIXED`). Nothing more for a program of neither.
        let has_table = plan.resources.iter().any(|r| r.kind == ResKind::ImageTable);
        let slots = compute_decision!(trace, epoch0, STORE_SLOTS, lookup_store_slots(
            &*self.slots,
            stand_in.as_ref().map(|(lax, _)| lax),
            specs.as_ref().map(|(specs, addresses)| (specs.as_slice(), *addresses)),
            by_header.as_ref(),
            &id,
        ));
        let slots = match &conditional {
            Some((form, _, _)) => form.slots.clone(),
            None => slots.map_err(Why::new)?,
        };
        if pair_trace.is_none() && !ALL_WHY && !WHAT_IF && !run_all && let Some(config) = self.live_pair_trace {
            *pair_trace = config.paired(&slots);
            if let Some(pair) = pair_trace.as_deref_mut() {
                selected_for_pair_trace(pair);
            }
        }
        if let Some(pair) = pair_trace.as_deref_mut() {
            pair.resources(&slots, &analysed.fetches, &analysed.runtime_images);
            pair.compare_resources(plan, &slots, &analysed.compare_pairs);
        }
        let addressed = prog.object.addresses;
        // A bindless program's block also has the bind block (the bindless index of each image and sampler) and the table
        // block (the index of each entry of each image table): after the block the plain form ends with.
        let block_dwords = if bindless { tr::sgpr_data_dwords_bindless(&plan) } else { tr::sgpr_data_dwords(&plan) };
        // The fixed layout reads the block by its device address: no uniform buffer limit.
        if !bindless && !compute_decision!(trace, epoch0, SGPR_BLOCK, plain_sgpr_block_fits(block_dwords)) {
            return Err(Why::new(refusal::SGPR_BLOCK_TOO_LARGE));
        }
        // G487: a carrying command (a live call too) reads a word a skipped writer covers as the arena holds it and notes it here.
        let lax = carry.then_some(&self.lax);
        let guest = super::guest::GuestReader::<false, _> {
            arena: cx.io.arena, stale: &self.stale, unrun: cx.unrun.book(), blanket: true,
            log: None, sub: cx.io.arena.submission(at.queue, at.submit), lax, watch,
        };

        // Prove all table bounds before placing its bindings or recording the dispatch.
        let mut table_sources = Vec::new();
        let mut empty_tables = Vec::new();
        let mut table_backings = super::ranges::TableBackings::new(plan);
        let bindings = super::ranges::RecordedBindings::new(plan);
        if has_table {
            let mut counts = C::Tables::EMPTY;
            for (i, _) in plan.resources.iter().enumerate().filter(|(_, r)| r.kind == ResKind::ImageTable) {
                watch.resource(i);
                match table_source(&guest, plan, i, &bindings, &user, code_base, &mut counts) {
                    Ok(source) => {
                        source.include_backing_with(&mut table_backings, plan, i, watch);
                        table_sources.push(Some(source));
                    }
                    Err(e) if run_all && table_can_be_empty(e.verdict) => {
                        table_sources.push(None);
                        empty_tables.push((i, empty_image_table(e.addr.unwrap_or(at.packet), e.verdict)));
                    }
                    Err(e) => {
                        if C::ENABLED {
                            self.table_census.add(counts);
                        }
                        return Err(e);
                    }
                }
            }
            if C::ENABLED {
                self.table_census.add(counts);
            }
            if !bindless || cx.ring == 0 {
                return Err(Why::new(if bindless { refusal::RING_UNAVAILABLE } else { refusal::IMAGE_TABLE }));
            }
        }
        let mut table_sources = table_sources.into_iter();
        let empty_table = |img| empty_tables.iter().any(|(res, _)| *res == img);
        let lod_feed = if prog.object.lod_stats && bindless { Some(self.gpu.lod_feed()) } else { None };
        let lod = super::lodfeed::ComputeLod::of(lod_feed.is_some(), lod_feed.map_or(0, |f| f.0), lod_feed.is_some_and(|f| f.1), at.queue == crate::gpu::GFX);
        let lod_at = self.gpu.lod_point();

        // The SGPR block: user data, scalar loads the CPU resolves, resource info, the program's address.
        let feed_slot = lod.translated.then(|| *analysed.lod_feed_slot.get_or_init(|| super::lodfeed::FeedSlot::at(tr::lod_feed_offset(plan))));
        let dwords = block_dwords as usize;
        let dwords = feed_slot.map_or(dwords, |slot| slot.block_dwords(dwords));
        let mut block = vec![0u32; dwords.next_multiple_of(4).max(tr::SGPR_DATA_USER as usize)];
        block[..user.len()].copy_from_slice(&user);
        if let Some(slot) = feed_slot {
            slot.write(&mut block, lod.feed(lod_feed.map_or(0, |f| f.0)));
        }
        // A program that reads its buffers by address has the zero page's address in the address block's header (an engine
        // buffer: reads outside a range land there).
        let zero_page = if addressed {
            let cb = cx.io.rec.cmd();
            let z = self.gpu.zero_page(cb).map_err(Why::new)?;
            let at = tr::addr_info_offset(plan) as usize;
            block[at] = z as u32;
            block[at + 1] = (z >> 32) as u32;
            z
        } else {
            0
        };
        // What the command stands on that a shader of the frame wrote is never read here: the resolver kernel follows the chain
        // of pointers on the device and writes the block's words (`resolve.rs`). One job for each resource or load.
        let mut jobs: Vec<Job> = Vec::new();
        for (l, off) in plan.loads.iter().zip(tr::load_offsets(&plan)) {
            let ptr = compute_decision!(trace, epoch0, SCALAR_POINTER, read_scalar_pointer(&guest, &l.ptr, &user, code_base))?;
            let chain = super::issue::allwhy::what_if::wifrange::evaluate_range!(
                watch, "compute/survey.rs::observe_dispatch_sgpr", "binding.sgpr.device",
                "the resolved scalar pointer and ownership of its complete load span",
                sgpr_source_evaluated, &ptr, |base| guest.gpu_written(base + u64::from(l.offset), 4 * u64::from(l.dwords)));
            if let Some(c) = chain {
                jobs.push(Job::load(Src::Chain(c), l.offset, off, l.dwords));
                continue;
            }
            let Addr::Known(base) = ptr else { unreachable!("the other arms are above") };
            let base = base + l.offset as u64;
            for k in 0..l.dwords as u64 {
                block[off as usize + k as usize] = compute_decision!(trace, epoch0, SCALAR_WORD, read_scalar_word(&guest, base + 4 * k))?;
            }
        }
        // Finish a dependent scalar upload before preparing unrelated bindings.
        // These can themselves record transfers and invalidate the input epoch.
        // Publish only after a real completion and the same all-word proof used
        // by the late path. The work is still refused if either check fails.
        let mut early_pair = false;
        let mut pair_source = None;
        let mut pair_finish_attempted = false;
        let mut pair_last = PairLast::Unobserved;
        if self.live && !jobs.is_empty() && !run_all && !WHAT_IF && !ALL_WHY && !has_table
            && d.groups.is_some() && d.indirect.is_none() && !d.predicated
            && analysed.unbounded_store.is_none() && !analysed.runtime_images.is_empty()
            && cx.unrun.is_live() && !cx.unrun.tainted_now() && plan.resources.iter().any(|r| r.written)
        {
            for &i in &analysed.runtime_images {
                let Some(res) = plan.resources.get(i) else { continue };
                // Taken before the producer is chosen: a later event on the source bytes refuses, retired or not.
                let mark = cx.io.arena.range_mark();
                if runtime_rows(&analysed, bindless, &slots, i)
                    && res.dwords.iter().all(|p| survey::prov_registers_proved(p, regs))
                    && let Some(range) = pair_source_range(plan, &res.dwords, &jobs)
                    && let Some(start) = PairReadEpoch::read(cx, epoch0)
                    && let Some(batch) = cx.io.rec.submit_pair_source(range).map_err(Why::new)?
                {
                    pair_source = Some((batch, start, range, mark));
                    if let Some(pair) = pair_trace.as_deref_mut() {
                        pair.decision("pair_source_target", true);
                    }
                    if let Some(issued) = PairReadEpoch::read(cx, epoch0)
                        && pair_source_stable(start, issued, pair_range_unchanged(cx.io.arena, range, mark))
                        && let Ok((_, prior, _)) =
                            read_compute_binding(&guest, &res.dwords, &user, code_base, trace, epoch0, watch)
                    {
                        pair_finish_attempted = true;
                        let (complete, path) = cx.io.rec.finish_pair_observed(batch).map_err(Why::new)?;
                        // The read window starts at this version. The producer retired, perhaps long after the mark: the source
                        // bytes must still be its alone, by the history that keeps retired writes.
                        let settled = PairReadEpoch::read(cx, epoch0);
                        let unchanged = pair_range_unchanged(cx.io.arena, range, mark);
                        let held = settled.is_some_and(|v| pair_source_stable(start, v, unchanged));
                        pair_last = if !complete { PairLast::Pending(path) } else if !held { PairLast::Changed } else { PairLast::Mismatch };
                        if let Some(pair) = pair_trace.as_deref_mut() {
                            pair.producer(batch, path, complete);
                            pair.decision("pair_before_bind_complete", complete);
                            pair.decision("pair_before_bind_range_history", unchanged.is_some());
                            pair.decision("pair_before_bind_memory", held);
                            if !held && let (Some(mark), Some(now)) = (mark, cx.io.arena.range_mark()) {
                                for (name, same) in pair_mark_same(mark, now) { pair.decision(name, same); }
                            }
                        }
                        if complete && held && let Some(fresh) = settled {
                            match retry_pair_writer_why(&guest, plan, &user, code_base, &res.dwords, &prior,
                                &mut block, &mut jobs, fresh, || PairReadEpoch::read(cx, epoch0)
                                    .filter(|_| pair_range_unchanged(cx.io.arena, range, mark) != Some(false)))
                            {
                                Ok(_) => {
                                    early_pair = true;
                                    pair_last = PairLast::Published;
                                }
                                Err(stop) => if let Some(pair) = pair_trace.as_deref_mut() {
                                    pair.retry_stopped("before_bind", stop.step, stop.at);
                                },
                            }
                        }
                    }
                    if let Some(pair) = pair_trace.as_deref_mut() {
                        pair.decision("pair_before_bind_verified", early_pair);
                    }
                    break;
                }
            }
        }
        let cb_at = tr::code_base_offset(&plan) as usize;
        block[cb_at] = code_base as u32;
        block[cb_at + 1] = (code_base >> 32) as u32;
        let ri = tr::res_info_offset(&plan) as usize;
        for k in 0..plan.resources.len() {
            block[ri + tr::RES_INFO_DWORDS as usize * k + 3] = u32::MAX;
        }

        let mut bound: Vec<Bound> = Vec::with_capacity(plan.resources.len());
        let mut shadow_writes = Vec::new();
        let mut shadow_sampler_floors = Vec::new();
        let pin_image_inputs = cx.unrun.is_live() && !run_all && cx.io.arena.visibility().is_ok();
        let mut buffer_descriptors = if pin_image_inputs { vec![None; plan.resources.len()] } else { Vec::new() };
        let mut append_inputs = Vec::new();
        let mut image_inputs = Vec::new();
        let mut zero_comparison_input = conditional.as_ref().map(|(_, input, ids)| (*input, ids.clone()));
        let mut storage_windows = Vec::new();
        // What the store proof is asked about (`overwrite.rs`): the cells a stored-only storage image owes the arena no bytes of.
        let ovw = overwrite::Launch { user: &user, groups, local, whole_groups };
        let volume_launch_proved = analysed.bounded_volume.is_some() && !run_all && !WHAT_IF && !ALL_WHY
            && !d.predicated && whole_groups && regs.tail.counts == [0; 3]
            && [REG_PGM_LO, REG_PGM_LO + 1, REG_RSRC2, REG_NUM_THREAD_X, REG_NUM_THREAD_X + 1, REG_NUM_THREAD_X + 2]
                .into_iter().all(|r| regs.proven(Space::Sh, r))
            && (d.initiator & INITIATOR_FORCE_START_AT_000 != 0
                || (0..3).all(|axis| regs.proven(Space::Sh, REG_START_X + axis)))
            && (0..user_sgprs).all(|k| regs.proven(Space::Sh, REG_USER_DATA + k));
        let mut volume_cell = None;
        let mut scalar_fill = None;
        let mut probe_requests = Vec::new();
        let mut device_probe_requests = Vec::new();
        let probe_capacity = if WHAT_IF && run_all && bindless {
            trace.scope().map(|scope| scope.shader_probe.remaining())
        } else {
            None
        };
        // The image resources whose view is the sRGB twin of the format (`ImageUses::srgb_view`, a force-degamma S# reads them alone): the
        // key purpose of their views (`Purpose::srgb_of`) and the proof a force-degamma sampler needs (`sampler_uses`).
        let mut srgb_res = vec![false; plan.resources.len()];
        // The image resources whose view is the UNORM couple of an sRGB format (`ImageUses::unorm_view`, a skip-degamma S# reads them alone).
        let mut unorm_res = vec![false; plan.resources.len()];
        // The sampler resources the device reads that have pair rows (`sampler_pairs`).
        // The pair rows of the samplers the device reads: (the job's place in `jobs`, the S# resource, the image resource, the pair).
        let mut device_images = Vec::new();
        let mut device_samplers = Vec::new();
        let mut retried_pair = early_pair;
        let mut published_pair = early_pair;
        let mut writer_epoch = None;
        let mut late_writer = early_pair;
        let mut gpu_pair_jobs: Vec<(usize, usize, usize, usize)> = Vec::new();
        // The bind rows of the samplers the device reads that have one: (the job's place in `jobs`, the S# resource).
        let mut gpu_bind_jobs: Vec<(usize, usize)> = Vec::new();
        // The pages of this submission's version to put on the device before the dispatch reads them (`swap_pages`).
        let mut swaps: Vec<(u64, u32)> = std::mem::take(&mut args_pages);
        let mut grown = cx.images.grown();
        // The first read of memory a skipped command may have written (named after the loop, so that the refusals
        // the resources have of their own keep their names).
        let mut unrun_read: Option<(&'static str, u64, Option<u32>, Option<super::issue::seam::Span>)> = None;
        // What the census is told of the refusal that `unrun_read` becomes (a live call only): the image, the commands that may have written it
        // and its memory range (`take_image`, `note_roots_of_read`).
        let mut read_roots: ImageRootsNote = None;
        // A store through a descriptor a shader of the frame wrote: where it writes is on the device only.
        let mut device_ranged = false;
        // `--run-all`: every such read, with the commands it comes from (the dispatch runs and is tainted by each).
        let mut taints: Vec<(&'static str, u64, Vec<u64>)> = Vec::new();
        // The resources bound by their map extent (`ptrext`), for the census row `buffer_unbounded_arena_run`.
        let mut map_bound = 0u32;
        for (i, res) in plan.resources.iter().enumerate() {
            if zero_comparison_input.is_some() && analysed.nonzero_comparison.as_ref()
                .is_some_and(|g| i == g.pair.0 || i == g.pair.1)
            {
                continue;
            }
            if let Some(pair) = pair_trace.as_deref_mut() {
                pair.resource(i, "descriptor");
            }
            watch.resource(i);
            // A producer still unpublished at the pre-bind wait can be published later only while its source bytes and the recorder
            // stay as they were. Binding an earlier resource may claim an image (a guest-wide epoch the source range cannot be
            // proved against): once that happened, the late poll is refused (`unstable_no_poll`) and the dependent descriptor can
            // never be read from published data. Stop here, before more images are made for it, naming the unpublished producer.
            if let PairLast::Pending(path) = pair_last
                && !early_pair
                && let Some((_, start, range, mark)) = pair_source
                && let Some(moved) = pair_pending_moved(start, PairReadEpoch::read(cx, epoch0), pair_range_unchanged(cx.io.arena, range, mark))
            {
                if let Some(pair) = pair_trace.as_deref_mut() {
                    pair.decision("pair_pending_source_stable_at_bind", false);
                    if let (Some(mark), Some(now)) = (mark, cx.io.arena.range_mark()) {
                        for (name, same) in pair_mark_same(mark, now) { pair.decision(name, same); }
                    }
                }
                let mut why = pair_refusal(PairLast::Pending(path), Some(range.base));
                why.hole.push_str(&format!(":{moved}"));
                return Err(why);
            }
            #[cfg(feature = "live5-timing")]
            super::live5time::mark(super::live5time::Part::DResDesc);
            let slot = super::issue::allwhy::what_if::wifrange::evaluate_range!(
                watch, "compute/survey.rs::survey_resources", "binding.resource.slot", "the selected resource and stored binding list",
                adopt_resource_slot, || compute_decision!(trace, epoch0, RESOURCE_SLOT, lookup_resource_slot(&slots, i))).ok_or(Why::new(refusal::SLOT_MISSING))?;
            // A binding the lowering made that a dispatch cannot fill is refused by its name. The comparing form of a sampler
            // (`compare_sampler`) is bound where the program has a depth-comparing sample through it (`compare.rs`).
            if let Some(n) = compare::unsupported(&slots, i, &analysed.compare_pairs) {
                return Err(Why::named(refusal::BINDING_UNSUPPORTED, n, at.packet));
            }
            if res.kind == ResKind::Sampler && !empty_tables.is_empty() && pairs.iter().any(|&(img, smp)| smp == i && empty_table(img))
                && !plan.inst_res.values().any(|&(img, smp)| smp == Some(i) && !empty_table(img))
            {
                // Only empty table pairs read this sampler. The null rows below take care of them.
                continue;
            }
            let runtime_sampler = res.kind == ResKind::Sampler && !analysed.runtime_images.is_empty()
                && plan.inst_res.values().any(|&(image, sampler)| sampler == Some(i)
                    && slots.res.iter().any(|s| s.res as usize == image && s.spec == RUNTIME_IMAGE));
            if self.live && !run_all && !WHAT_IF && !ALL_WHY && !retried_pair
                && (slot.spec == RUNTIME_IMAGE || runtime_sampler) && !jobs.is_empty()
            {
                retried_pair = true;
                if !has_table && d.groups.is_some() && d.indirect.is_none() && !d.predicated
                    && analysed.unbounded_store.is_none() && plan.resources.iter().any(|r| r.written)
                    && jobs.iter().all(|j| j.kind == super::resolve::Kind::Load)
                {
                    writer_epoch = PairReadEpoch::read(cx, epoch0);
                }
                if pair_source.is_none() {
                    published_pair = published_pair_loads(&guest, plan, &user, code_base, &mut block, &mut jobs);
                }
                // With a pair source the ordered retry owns the publication: this decision names a call that was never made.
                if pair_source.is_none() && let Some(pair) = pair_trace.as_deref_mut() {
                    pair.decision("published_pair_loads", published_pair);
                }
            }
            let (mut w, gpu_words, mut any_gpu) = if !matches!(res.kind, ResKind::Global | ResKind::ImageTable) {
                let words = read_compute_binding(&guest, &res.dwords, &user, code_base, trace, epoch0, watch);
                compute_decision!(trace, epoch0, DESCRIPTOR_BIND, adopt_descriptor_binding(words))?
            } else {
                ([0; 8], Vec::new(), false)
            };
            // One last ordered read on the refusal path only. A completed
            // descriptor can still have a pending SGPR selector from earlier.
            if (slot.spec == RUNTIME_IMAGE || runtime_sampler)
                && let Some(epoch) = writer_epoch
                && !published_pair && !cx.unrun.tainted_now()
                && (pair_source.is_some() || any_gpu || (slot.spec == RUNTIME_IMAGE && res.dwords.get(3)
                    .is_some_and(|p| !selector_matches(plan, p, w[3], &block, &jobs))))
                && res.dwords.iter().all(|p| survey::prov_registers_proved(p, regs))
            {
                writer_epoch = None;
                let mut retry_epoch = Some(epoch);
                let can_retry = if let Some((batch, start, range, mark)) = pair_source {
                    // Recording can advance at the split. The source bytes
                    // cannot. retry_pair_writer separately pins this recording.
                    let stable = pair_source_stable(start, epoch, pair_range_unchanged(cx.io.arena, range, mark));
                    let (ready, path) = if !stable { (false, "unstable_no_poll") } else if pair_finish_attempted {
                        (cx.io.rec.poll_pair_source(batch).map_err(Why::new)?, "recheck")
                    } else {
                        pair_finish_attempted = true;
                        cx.io.rec.finish_pair_observed(batch).map_err(Why::new)?
                    };
                    // Traffic elsewhere during the wait does not stale the read: its window starts at a version taken after
                    // the wait. The source bytes are checked again, retired writes included.
                    let settled = if ready { PairReadEpoch::read(cx, epoch0) } else { None };
                    let unchanged = pair_range_unchanged(cx.io.arena, range, mark);
                    let held = settled.is_some_and(|v| pair_source_stable(start, v, unchanged));
                    retry_epoch = settled;
                    // An unpolled source says nothing new of the producer: the last real observation (if any) stands.
                    if stable {
                        pair_last = if !ready { PairLast::Pending(path) } else if !held { PairLast::Changed } else { PairLast::Mismatch };
                    }
                    if let Some(pair) = pair_trace.as_deref_mut() {
                        pair.producer(batch, path, ready);
                        pair.decision("pair_source_epoch_stable", stable);
                        // (An unstable source is never polled: its `complete` is no observation of the producer.)
                        pair.decision("pair_source_polled", stable);
                        pair.decision("pair_source_complete", ready);
                        pair.decision("pair_source_range_history", unchanged.is_some());
                        pair.decision("pair_source_range_unchanged", held);
                        if !held && let (Some(mark), Some(now)) = (mark, cx.io.arena.range_mark()) {
                            for (name, same) in pair_mark_same(mark, now) { pair.decision(name, same); }
                        }
                    }
                    ready && held
                } else { true };
                let source = pair_source.map(|(_, _, range, mark)| (range, mark));
                if can_retry && let Some(epoch) = retry_epoch {
                    match retry_pair_writer_why(&guest, plan, &user, code_base,
                        &res.dwords, &gpu_words, &mut block, &mut jobs, epoch, || PairReadEpoch::read(cx, epoch0)
                            .filter(|_| source.is_none_or(|(range, mark)| pair_range_unchanged(cx.io.arena, range, mark) != Some(false))))
                    {
                        Ok(ready) => {
                            w = ready;
                            any_gpu = false;
                            published_pair = true;
                            late_writer = true;
                            pair_last = PairLast::Published;
                        }
                        Err(stop) => if let Some(pair) = pair_trace.as_deref_mut() {
                            pair.retry_stopped("late", stop.step, stop.at);
                        },
                    }
                }
                if let Some(pair) = pair_trace.as_deref_mut() {
                    pair.decision("ordered_pair_writer", late_writer);
                }
            }
            if !any_gpu && pair_source.is_some() && (slot.spec == RUNTIME_IMAGE || runtime_sampler) && !late_writer {
                // Neither attempt published the producer's data. What the last attempt saw names the refusal.
                return Err(pair_refusal(pair_last, pair_source.map(|(_, _, range, _)| range.base)));
            }
            if let Some(pair) = pair_trace.as_deref_mut() {
                pair.descriptor(i, &w, any_gpu);
            }
            #[cfg(feature = "live5-timing")]
            super::live5time::mark(super::live5time::Part::DResRest);
            let differs = |base, check, actual, bound| spec_refusal(
                at, program, code_base, &analysed, slot, &user, (!any_gpu).then_some(&w), base, check, actual, bound,
            );
            if matches!(slot.spec, ResSpec::Image { dim: ImageDim::D3OrD2, .. })
                && (!pair_trace::decision(pair_trace, "image_no_lax_words", !guest.substituted())
                    || !pair_trace::decision(pair_trace, "image_resource", res.kind == ResKind::Image)
                    || !pair_trace::decision(pair_trace, "image_float_pair_spec", slot.spec == RUNTIME_IMAGE)
                    || !pair_trace::decision(pair_trace, "typed_rows", runtime_rows(&analysed, bindless, &slots, i)))
            {
                return Err(Why::new(refusal::SPEC_DIFFERS));
            }
            if published_pair && !any_gpu && (slot.spec == RUNTIME_IMAGE || runtime_sampler)
                && !pair_trace::decision(pair_trace, "published_pair_words", res.dwords.iter().zip(w)
                    .all(|(source, value)| selector_matches(plan, source, value, &block, &jobs)))
            {
                return Err(Why::new(refusal::SPEC_DIFFERS));
            }
            if any_gpu && (slot.spec == RUNTIME_IMAGE || runtime_sampler) {
                if let Some(pair) = pair_trace.as_deref_mut() {
                    pair.device_sources(i, &gpu_words);
                }
                if run_all || WHAT_IF || ALL_WHY
                    || !pair_trace::decision(pair_trace, "paired_device_registers",
                        res.dwords.iter().all(|p| survey::prov_registers_proved(p, regs)))
                {
                    return Err(Why::new(refusal::SPEC_DIFFERS));
                }
                // Live reports resolver failures only after this command's outputs
                // would already have been booked. A trace may resolve the T# alone
                // into private scratch. It never launches or publishes the writer.
                if self.live && (analysed.unbounded_store.is_some() || plan.resources.iter().any(|r| r.written)) {
                    if !runtime_sampler && pair_trace.is_some() && cx.ring != 0 && pair_trace::reserve_resolve() {
                        let probe = (|| -> Result<bool, &'static str> {
                            let runs = cx.io.arena.device_runs().ok_or(super::resolve::refusal::NO_RING)?;
                            let cb = cx.io.rec.cmd();
                            let mut probe = Job::runtime_image(gpu_words, 0, slot.binding, sampled_array(ImageDim::D2));
                            probe.block = self.gpu.upload_resolved(cb, &[0; 2])?;
                            let stamp = super::resolve::Stamp { recording: cx.io.rec.recording(),
                                start: epoch0, now: cx.io.rec.write_epoch() };
                            let result = self.gpu.resolve(cb, &[probe], stamp, at.seq as u32, at.queue, cx.ring, &runs, true)?;
                            cx.io.rec.read_unbounded();
                            Ok(result)
                        })();
                        crate::info!("NFRAME LIVE pair_resolve queue={} seq={} code={program:016x} resource={i} resolver_new_batch={probe:?} writer_recorded=false",
                            at.queue, at.seq);
                    }
                    if let Some(pair) = pair_trace.as_deref_mut() {
                        pair.decision("paired_live_writer_proof", false);
                    }
                    return Err(Why::new(refusal::SPEC_DIFFERS));
                }
                if !pair_trace::decision(pair_trace, "paired_device_load",
                    paired_device_load(plan, &res.dwords, &gpu_words, &jobs)) {
                    return Err(Why::new(refusal::SPEC_DIFFERS));
                }
                if runtime_sampler { device_samplers.push(i); } else { device_images.push(i); }
            }
            if runtime_sampler && (guest.substituted()
                    || !res.dwords.iter().all(|p| survey::prov_registers_proved(p, regs)))
            {
                if let Some(pair) = pair_trace.as_deref_mut() {
                    pair.decision("paired_sampler_cpu_proof", false);
                }
                return Err(Why::new(refusal::SPEC_DIFFERS));
            }
            if any_gpu {
                // A descriptor a shader of the frame wrote: the device resolves it before the dispatch, and the CPU knows no more
                // of it than the chain. A store through it runs: the device writes where the descriptor says (a buffer by its
                // address, an image through its storage view), the CPU cannot bound it, and the dispatch is booked as a device-ranged
                // writer below (`Recorder::write_unbounded`). A Global pointer has no resolver job (it is no V# or T#).
                let first = gpu_words.iter().find_map(|s| if let Src::Chain(c) = s { Some(c.base) } else { None }).unwrap_or(0);
                if res.kind == ResKind::Global {
                    return Err(Why::at(refusal::DESC_GPU_GLOBAL_POINTER, first));
                }
                // The resolver looks an S# up for the plain use; its comparing form has no job (`compare.rs`).
                if empty_tables.is_empty() || analysed.compare_pairs.iter().any(|&(img, smp)| smp == i && !empty_table(img)) {
                    if let Some(n) = compare::gpu_refusal(&slots, i) {
                        return Err(Why::named(refusal::BINDING_UNSUPPORTED, n, first));
                    }
                }
                let unpacked_offset = if res.formatted {
                    let offset = analysed.fmt.as_ref().ok().and_then(|fmt| fmt.device_unpack_offset(i));
                    if offset.is_none() {
                        return Err(Why::at(refusal::DESC_GPU_FORMATTED_BUFFER_WRITTEN, first));
                    }
                    offset
                } else {
                    None
                };
                device_ranged |= res.written;
                {
                    let form = analysed.lod_forms.get(i).copied().unwrap_or_default();
                    match res.kind {
                        ResKind::Image => super::lodfeed::compute_gpu_resolved(false, &form, &lod, &mut |why| self.gpu.lod_note(why, lod_at)),
                        _ => {}
                    }
                }
                match res.kind {
                    ResKind::Buffer => {
                        // The fixed layout reads every buffer by address (`Spec::addresses`).
                        if !addressed {
                            return Err(differs(first, "device_buffer_not_addressed", buffer_spec_of_form(res.formatted), None));
                        }
                        let ResSpec::Buffer { format, dst_sel } = slot.spec else { return Err(differs(first, "device_buffer_slot", buffer_spec_of_form(res.formatted), None)) };
                        let info = ri + tr::RES_INFO_DWORDS as usize * i;
                        let entry = (tr::addr_info_offset(plan) + tr::ADDR_HEADER_DWORDS + tr::ADDR_INFO_DWORDS * i as u32) as u32;
                        let job = Job::addressed_buffer(gpu_words, info as u32, entry, (format, dst_sel), res.formatted, unpacked_offset)
                            .map_err(|name| Why::at(name, first))?;
                        jobs.push(job.with_buffer_proof(super::resolve::BufferProof { scalar: res.scalar, access: super::ranges::vector_access(res) }));
                    }
                    ResKind::Image | ResKind::Sampler => {
                        if !bindless {
                            return Err(Why::at(super::resolve::refusal::NOT_BINDLESS, first));
                        }
                        // One index for the whole image: the per-level views of a mip-selecting storage image are not looked up by the device.
                        if slot.mips {
                            return Err(Why::named(refusal::STORAGE_MIPS, "storage_mips_gpu_words", first));
                        }
                        let out = (tr::bind_info_offset(plan) as usize + tr::BIND_INFO_DWORDS as usize * i) as u32;
                        // A sampler the device reads that the program holds per pair: the resolver writes the pair's row too, under the mapping
                        // its image's view needs: the job is made with the image's T# below (`Job::sampler_mapped`; for an image table one job for
                        // each entry), and an image whose T# the device reads gives none (`sampler_border_map_gpu_resolved`).
                        if res.kind == ResKind::Sampler && bindless {
                            for (pk, &(img, _)) in pairs.iter().enumerate().filter(|(_, p)| p.1 == i) {
                                if empty_table(img) {
                                    continue;
                                }
                                gpu_pair_jobs.push((jobs.len(), i, img, pk));
                                jobs.push(Job::sampler(gpu_words.clone(), tr::pair_row_offset(plan, &pairs, pk), slot.binding));
                            }
                        }
                        if res.kind == ResKind::Sampler && !pairs.iter().any(|p| p.1 == i) {
                            gpu_bind_jobs.push((jobs.len(), i));
                        }
                        if WHAT_IF && probe_capacity.is_some() && res.kind == ResKind::Image {
                            device_probe_requests.push(shader_probe::DeviceRequest { resource: i, table_entry: None, job: jobs.len() });
                        }
                        jobs.push(match (res.kind, res.written) {
                            (ResKind::Image, true) => Job::storage_image(gpu_words, out, slot.binding),
                            (ResKind::Image, false) if slot.spec == RUNTIME_IMAGE =>
                                Job::runtime_image(gpu_words, out, slot.binding, sampled_array(ImageDim::D2)),
                            (ResKind::Sampler, _) if runtime_sampler => {
                                let mut job = Job::sampler(gpu_words, out, slot.binding);
                                job.runtime_sampler();
                                job
                            }
                            (ResKind::Image, false) => Job::image(gpu_words, out, slot.binding),
                            _ => Job::sampler(gpu_words, out, slot.binding),
                        });
                    }
                    ResKind::Global | ResKind::ImageTable => unreachable!("handled separately"),
                }
                continue;
            }
            match res.kind {
                ResKind::Buffer | ResKind::Global => {
                    let mut vsharp = None;
                    let (base, size, stride, limit) = if res.kind == ResKind::Buffer {
                        // (FORMAT 0 is an unbound resource for the vector accesses: `Vsharp::decode_bound`.)
                        let v = if res.scalar { Vsharp::decode(&w) } else { Vsharp::decode_bound(&w) };
                        vsharp = Some(v);
                        let spec_matches = super::issue::allwhy::what_if::wifrange::evaluate_range!(
                            watch, "compute/survey.rs::survey_resources", "binding.resource.spec",
                            "the buffer form of the selected translation and its stored resource spec",
                            adopt_buffer_spec, || compute_decision!(trace, epoch0, BUFFER_SPEC, buffer_spec_matches(res.formatted, &v, slot.spec)));
                        if !spec_matches {
                            return Err(differs(v.base, "buffer", buffer_spec_of_form(res.formatted), None));
                        }
                        let size = if let Some((at, scope)) = trace.seal_scope() {
                            let mut evaluation = scope.compute_evaluation(at, epoch0, dispatch_seal::VSHARP_RANGE);
                            buffer_range_evaluated(&v, res, addressed, wave64, watch, &mut evaluation)
                        } else {
                            buffer_range_watched(&v, res, addressed, wave64, watch)
                        };
                        // A field no source gives a result (TYPE, an unlisted bit, a FORMAT no source names) refuses only an access that RUNS
                        // (covdesc2v2, `fmtbuf::executed_only_range`): a dispatch has no vertex attribute, and the stage must name a lane.
                        let mubuf_format = analysed.fmt.as_ref().is_ok_and(|f| f.texels.iter().any(|t| t.res == i && t.own_format.is_none()));
                        let eligible = !res.scalar && bindless && addressed && cx.ring != 0 && super::fmtbuf::undecided_nameable(plan);
                        let (v, size) = super::fmtbuf::executed_only_range(&v, size, eligible, mubuf_format).map_err(|n| Why::at(n, v.base))?;
                        vsharp = Some(v);
                        if res.scalar {
                            (v.base & !3, size, 0, u32::MAX)
                        } else {
                            (v.base, size, v.stride, v.index_limit())
                        }
                    } else {
                        let table_bytes = compute_decision!(trace, epoch0, RESOURCE_BACKING, require_resource_backing_with(|| table_backings.bytes_with(i, watch))).map_err(Why::new)?;
                        let (base, bytes) = bindings.global_range(&guest, res, &user, code_base, table_bytes)?;
                        (base, bytes, 0, u32::MAX)
                    };
                    // A pointer (or a V# that checks no offset) whose extent no proof gives, read by address in a stage translated with the
                    // refusal ring, whose shader compares every lane with the bound length and names a lane past it: bound by the game's own
                    // GPU-visible mapping that holds its base (`ptrext::pointer_extent`; written ones too, with PROT_GPU_WRITE). Read by address,
                    // the VkBuffer behind it (the arena run) is the device's limit, so no storage limit applies. A base the rule refuses keeps
                    // the refusal, with the rule's name as its detail. A stage whose globals are all proven never takes this path.
                    let (size, extent_refused) = match size {
                        None if addressed && cx.ring != 0 && !res.formatted => {
                            match super::ptrext::dispatch_pointer_extent(cx.io.arena, &*cx.images, base, res.written) {
                                Ok(bound) => {
                                    map_bound += 1;
                                    (Some(bound.len), None)
                                }
                                Err(name @ super::submit::pending::GPU_READ_OF_PENDING_CP_EFFECT) =>
                                    return Err(Why::named(refusal::BUFFER_UNRESOLVED, name, base)),
                                Err(name) => (None, Some(name)),
                            }
                        }
                        size => (size, None),
                    };
                    let len = match compute_decision!(trace, epoch0, BUFFER_SIZE, require_buffer_size_with(|| super::ranges::require_bytes_with(size, res.kind, watch))) {
                        Ok(len) => len,
                        Err(name) if run_all && addressed && cx.ring != 0 && !res.written => {
                            taints.push((extent_refused.unwrap_or(name), base, Vec::new()));
                            0
                        }
                        Err(name) => return Err(match extent_refused {
                            Some(rule) => Why::named(name, rule, base),
                            None => Why::at(name, base),
                        }),
                    };
                    let range = GuestRange { base, len };
                    let window = (watch.enabled() && !addressed).then(|| super::ranges::StorageWindowVisits::new(watch));
                    let pointer = WHAT_IF.then_some((&mut *trace, i as u64, res.kind == ResKind::Global, Some(epoch0)));
                    let placed = if let Some(window) = window.as_ref() {
                        self.place_sealed_with::<WHAT_IF>(cx.io.arena, range, true, pointer, (), window, watch)
                    } else {
                        self.place_sealed_with::<WHAT_IF>(cx.io.arena, range, !addressed, pointer, (), (), watch)
                    };
                    let placed = match placed {
                        Ok(placed) => placed,
                        Err(why) => {
                            if let Some(window) = window {
                                watch.resource(i);
                                let _ = window.adopt(Err::<(), _>(why.verdict));
                            }
                            return Err(why);
                        }
                    };
                    if res.written && placed.range.len > 0 && crate::heapprobe::on() {
                        // (`DS_HEAP_PROBE`, research: the descriptor this written range came from, with where its words came from.)
                        crate::heapprobe::note_desc(probe_desc(&guest, &res.dwords, i as u32, slot.binding, &user, code_base, placed.range, &w));
                    }
                    let indexed = if pin_image_inputs && !WHAT_IF && !ALL_WHY && res.read && !res.written
                        && analysed.buffer_accesses[i].reads.is_none()
                        && let Some(v) = vsharp.filter(|&v| fixed_buffer_descriptor(v) && v.stride == 4)
                        && let Some(buffer) = placed.buf
                        && let Some(evidence) = self.dispatch_evidence.as_deref()
                    {
                        let op = cx.io.rec.write_claims().and_then(|claims| claims.operation(*at, 0)).map_err(Why::new)?;
                        // (G487: a read whose append proof is missing reads the range as bound, counted as unproven.)
                        let proof = match evidence.append_reads(op, i, placed.range, buffer) {
                            Ok(proof) => proof,
                            Err(why) if carry && super::resolve::carries(why) => {
                                taints.push((why, base, Vec::new()));
                                None
                            }
                            Err(why) => return Err(Why::at(why, base)),
                        };
                        if let Some(proof) = proof {
                            let clips = super::storeproof::append_read_clips(placed.range, v, proof.begin, proof.end,
                                &proof.initialized, &proof.reachable);
                            match clips {
                                Some(clips) => {
                                    append_inputs.push((i, op, proof, clips));
                                    append_inputs.last().map(|entry| entry.3.as_slice())
                                }
                                None if carry => {
                                    taints.push(("dispatch_append_read_unproven", base, Vec::new()));
                                    None
                                }
                                None => return Err(Why::at("dispatch_append_read_unproven", base)),
                            }
                        } else { None }
                    } else { None };
                    // A buffer the program reads over an image's memory reads the image's bytes: put in the arena first.
                    if res.read {
                        for &clip in indexed.unwrap_or(std::slice::from_ref(&placed.range)) {
                            if let Err(n) = serve_images_in(&mut *cx.images, &mut cx.io, clip) {
                                if !carry {
                                    return Err(Why::at(n, clip.base));
                                }
                                taints.push((n, clip.base, Vec::new()));
                            }
                        }
                    }
                    let info = ri + tr::RES_INFO_DWORDS as usize * i;
                    // Read by address, the range starts at the address itself: no bias.
                    block[info] = if addressed { 0 } else { placed.bias as u32 };
                    block[info + 1] = stride;
                    block[info + 2] = placed.range.len as u32;
                    block[info + 3] = limit;
                    let shared_record = ordered_arguments && placed.buf.is_some_and(|buffer| {
                        dispatch_seal::shares_indirect_record(d.indirect.zip(args), placed.range, buffer)
                    });
                    let read_clips = vsharp.filter(|_| pin_image_inputs && !WHAT_IF && !ALL_WHY).and_then(|v| {
                        let limit = fixed_buffer_span(v, placed.range)?;
                        let reads = analysed.buffer_accesses[i].reads.as_ref().filter(|reads| !reads.is_empty())?;
                        super::ranges::fixed_buffer_clips(limit, reads.iter().map(|&(offset, len)| (offset, len, false)))
                    });
                    let mut reads = read_clips.as_deref().into_iter().flatten().map(|&(clip, _)| clip);
                    let blocked = if res.read && placed.range.len > 0 && !shared_record {
                        if let Some(indexed) = indexed {
                            indexed.iter().copied().find(|&clip| compute_decision!(trace, epoch0, BUFFER_WRITER, check_buffer_writer(&cx.unrun, clip)))
                        } else if read_clips.is_some() {
                            reads.find(|&clip| compute_decision!(trace, epoch0, BUFFER_WRITER, check_buffer_writer(&cx.unrun, clip)))
                        } else {
                            compute_decision!(trace, epoch0, BUFFER_WRITER, check_buffer_writer(&cx.unrun, placed.range)).then_some(placed.range)
                        }
                    } else {
                        None
                    };
                    if let Some(blocked) = blocked {
                        // The detail is the first command that noted a write of the range (none: an unknown writer).
                        unrun_read.get_or_insert((refusal::UNRUN_WRITER_READ, blocked.base, cx.unrun.writer(blocked).map(|c| cmd_seq(c).min(u64::from(u32::MAX - 1)) as u32), None));
                        if carry {
                            taints.push((refusal::UNRUN_WRITER_READ, blocked.base, cx.unrun.roots_or_unknown(blocked)));
                        }
                    }
                    if !res.written && placed.range.len > 0 && indexed.is_none() {
                        if let Some(kind) = cx.io.arena.save_hole(placed.range) {
                            if !covered(&self.written, placed.range) {
                                // A page the CPU rewrote between reads, with the version this submission sees in the save: the
                                // device holds that version when the dispatch runs (swapped below), so no hole is noted.
                                match super::guest::rewrote_pages(cx.io.arena, &self.written, cx.io.arena.submission(at.queue, at.submit), placed.range) {
                                    Some(pages) => swaps.extend(pages),
                                    None => {
                                        // (Once per refused dispatch: the program and what bound the range, for the census.)
                                        crate::warn!(
                                            "native_frame: dispatch save hole {kind} at {base:#x} q{} #{} program {program:016x} resource {i} {:?} bound {} bytes ({})",
                                            at.queue, at.seq, res.kind, placed.range.len, "the program's own address math or the V#'s range"
                                        );
                                        notes.push(Hole { name: kind.to_string(), addr: base, at: Some(*at), area: None, detail: None, span: None });
                                        // (Run, with the hole named; under `--run-all` it is also a taint, as any read of what the save does not prove.)
                                        if run_all {
                                            taints.push((super::draw::save_kind_name(kind), base, Vec::new()));
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if addressed {
                        // The range as an address and a size (an empty one: the zero page, nothing in range).
                        let ai = (tr::addr_info_offset(plan) + tr::ADDR_HEADER_DWORDS + tr::ADDR_INFO_DWORDS * i as u32) as usize;
                        let (va, len) = match placed.buf {
                            Some(b) => (self.gpu.address_of(b.buffer).map_err(Why::new)?.checked_add(b.offset).ok_or_else(|| Why::at("buffer_device_address_overflow", base))?, placed.range.len),
                            None => (zero_page, 0),
                        };
                        if let Some(pair) = pair_trace.as_deref_mut() {
                            if res.kind == ResKind::Global {
                                pair.global_range(i, va, len, res.proven_extent);
                            }
                        }
                        block[ai] = va as u32;
                        block[ai + 1] = (va >> 32) as u32;
                        block[ai + 2] = len as u32;
                        block[ai + 3] = u32::MAX;
                        block[ai + 4] = vsharp.map_or(0, |v| (if !res.scalar && v.unchecked() { tr::ADDR_RANGE_UNCHECKED } else { 0 }) | super::fmtbuf::swizzle_kind(&v) | super::fmtbuf::not_decided_kind(&v));
                    }
                    // A formatted buffer is a texel buffer view (`fmtplan::Form::Texel`; a dispatch has no vertex input): the V#'s range in
                    // the V#'s format, checked by name before any view is made.
                    // (An MTBUF load with a standard unpack reads the range by address: the V#'s layout and swizzle are checked.)
                    if let (Ok(f), Some(v), true) = (&analysed.fmt, vsharp.as_ref(), res.formatted) {
                        if f.has_form(i, rdna::translate::fmtplan::Form::Unpacked) {
                            let mine: Vec<_> = f.unpacked.iter().filter(|u| u.res == i).collect();
                            super::fmtbuf::unpacked_ok(v, &mine).map_err(|n| Why::at(n, base))?;
                        }
                    }
                    let mut texel_binding = None;
                    let mut texel_words = None;
                    let mut texel_back = 0u64;
                    let texel = match (&analysed.fmt, vsharp, res.formatted) {
                        (_, _, false) => None,
                        (Err(n), _, true) => return Err(Why::at(n, base)),
                        (Ok(f), Some(v), true) if f.has_form(i, rdna::translate::fmtplan::Form::Texel) => {
                            let (class, _) = f.texel_of(i).ok_or_else(|| differs(base, "missing_texel", buffer_spec_of_form(res.formatted), None))?;
                            // (Storage when the code stores through the resource: the translator's rule, `fmtplan::FormatPlan::texel_of`; every row
                            // of the resource is of that kind, which the row of the view's class is checked against below.)
                            let (_, storage) = f.texel_of(i).ok_or_else(|| differs(base, "missing_texel", buffer_spec_of_form(res.formatted), None))?;
                            // (An empty range has no buffer: no view is made, the table's null slot is bound, `texel_view`.)
                            let buf_offset = placed.buf.map_or(0, |b| b.offset);
                            let mine: Vec<_> = f.texels.iter().filter(|t| t.res == i).collect();
                            let limits = self.gpu.fmt_limits();
                            let gpu = &*self.gpu;
                            let supports = |fm, ft| gpu.buffer_format_supports(fm, ft);
                            let view = if WHAT_IF {
                                let tainted = stand_in.is_some() || cx.unrun.tainted_now();
                                let mut checks = None;
                                let result = if let Some(mut native) = (!tainted).then(|| trace.native_decision_trace()).flatten() {
                                    super::fmtbuf::texel_view_sealed_watched(
                                        &limits, &supports, &v, &mine, class, storage, stride, placed.range.len,
                                        buf_offset, watch, &mut native, |result| checks = Some(result),
                                    )
                                } else {
                                    super::fmtbuf::texel_view_with_watch_and_observe(
                                        &limits, &supports, &v, &mine, class, storage, stride, placed.range.len,
                                        buf_offset, watch, |result| checks = Some(result),
                                    )
                                };
                                if let Some(checks) = checks {
                                    trace.texel_view(i as u64, checks, tainted);
                                }
                                result
                            } else {
                                super::fmtbuf::texel_view(&limits, &supports, &v, &mine, class, storage, stride, placed.range.len, buf_offset)
                            };
                            let (bind, view_class, info) = view.map_err(|n| {
                                // (A texel buffer refusal names its V# and accesses once per key, the first time it is refused: the repeats are
                                // counted and reported at the end of the frame, `frame_end`; the census gives the name only.)
                                let accesses = mine.iter().map(|t| format!("{}{}{}{}", if t.store { "store" } else { "load" }, t.comps, t.own_format.map_or(String::new(), |f| format!("@fmt{f}")), if t.idxen { "" } else { "@noidx" })).collect::<Vec<_>>().join(",");
                                let key = format!("{n}|{}|{:#05x}|{}|{accesses}", v.format, v.dst_sel, v.stride);
                                let detail = format!("({n}): V# format {} dst_sel {:#05x} stride {}; accesses {accesses}", v.format, v.dst_sel, v.stride);
                                if self.texel_log.borrow_mut().note(key, &detail) {
                                    crate::info!("DISPATCH texel buffer refused ({n}): V# format {} dst_sel {:#05x} stride {} num_records {} swz {} tid {} is {} oob {}; accesses {accesses}", v.format, v.dst_sel, v.stride, v.num_records, v.swizzle_en(), v.add_tid, (v.raw[3] >> 21) & 3, v.oob_select);
                                }
                                Why::at(n, base)
                            })?;
                            // (The info block's stride and index limit words, as the shader's texel access reads them.)
                            texel_words = Some((info.stride, info.index_scale, info.count, info.bound));
                            texel_back = info.back;
                            // The array of the view's class (a class the code says is the stored translation's only one); a class the code does
                            // not say is picked in the shader by the word the dispatch writes in the resource's bind block.
                            texel_binding = slots.res.iter().filter(|s| s.res as usize == i).map(|s| s.binding).find(|&b| super::bindless::array_dim_class(b).is_some_and(|(_, k)| k == view_class.code()));
                            let bind = super::issue::allwhy::what_if::wifrange::evaluate_range!(
                                watch, "compute/survey.rs::observe_texel_binding", "binding.texel.route",
                                "the selected texel binding and translation's addressed route",
                                texel_route_evaluated, bind, addressed).map_err(|name| Why::at(name, base))?;
                            match bind {
                                super::fmtbuf::TexelBind::View { format, range } => {
                                    // The row of the view's class is of the kind the view is made for (a mismatch is the store's own).
                                    if texel_binding.is_some_and(|b| super::bindless::array_kind(b) != Some(if storage { super::bindless::ArrayKind::Storage } else { super::bindless::ArrayKind::Sampled })) {
                                        return Err(Why::at(super::draw::refusal::STORE_BINDINGS_DIFFER, base));
                                    }
                                    Some((Some((format, range)), super::fmtbuf::bind_word((class == NumClass::Any).then(|| view_class.code()), info.swizzle, info.lead, v.unchecked())))
                                }
                                // A raw texel buffer is read by the resource's device address: a program that reads its buffers through
                                // descriptors has no such access.
                                super::fmtbuf::TexelBind::Raw { layout, .. } => {
                                    // A module that stores a scaled format here is counted once a frame by the census tool (`texel_scaled_store_cvt_rule`);
                                    // else this is a flag test and a shift per raw resource.
                                    if C::ENABLED && super::fmtbuf::raw_is_scaled(layout) && mine.iter().any(|t| t.store) {
                                        cx.images.note_scaled_store_module(ash::vk::Handle::as_raw(prog.object.shader));
                                    }
                                    Some((None, super::fmtbuf::bind_word_raw((class == NumClass::Any).then(|| view_class.code()), info.swizzle, layout, v.unchecked())))
                                }
                            }
                        }
                        (Ok(_), _, true) => None,
                    };
                    let (stride, limit, count, held) = texel_words.map_or((stride, limit, placed.range.len as u32, 0), |(a, b, c, d)| (a, b, c, d));
                    // A texel buffer's info block: the elements an unchecked V# holds (`rdna::translate::FMT_UNCHECKED`, else 0), the element's
                    // size, the count of elements, the index scale (`fmtbuf::TexelInfo`).
                    if texel_words.is_some() {
                        block[info] = held;
                        block[info + 1] = stride;
                        block[info + 2] = count;
                        block[info + 3] = limit;
                    }
                    // Keep the window until the storage binding builds its descriptor.
                    if texel.is_none() && let Some(window) = window {
                        storage_windows.push(window);
                    }
                    if let Some((resource, word)) = analysed.immediate_dword && resource == i
                        && whole_groups && groups == [1; 3] && local == [1; 3] && !d.predicated
                        && vsharp.is_some_and(|v| !v.unbound() && !v.add_tid && !super::fmtbuf::swizzled(&v))
                        && placed.buf.is_some_and(|buf| placed.range.len >= 4 && buf.len >= 4)
                    {
                        scalar_fill = Some(super::fillproof::Filled { range: GuestRange { base: placed.range.base, len: 4 }, word });
                    }
                    if let Some(descriptor) = buffer_descriptors.get_mut(i) {
                        *descriptor = vsharp;
                    }
                    bound.push(Bound::Buffer { res: i, binding: texel_binding.unwrap_or(slot.binding), placed, stride, limit, count, back: texel_back, written: res.written, texel });
                }
                ResKind::Image => {
                    // An unbound T# (FORMAT INVALID or in no AMD table) is bound as its zero stand-in image (covdesc2t2 R3, R4).
                    let raw = w;
                    let w = super::stagedecode::bound_image_words(raw, analysed.mimg.get(&i), res.written, res.read);
                    let t = Tsharp::decode(&w);
                    let lod_form = analysed.lod_forms.get(i).copied().unwrap_or_default();
                    let info = super::lodfeed::compute_image_info(&t, &lod_form, &lod, &mut |why| self.gpu.lod_note(why, lod_at));
                    if info != 0 {
                        block[ri + tr::RES_INFO_DWORDS as usize * i] = info;
                    }
                    // The store builds its image specs by this rule (`image_spec`): the T#'s own type and format.
                    let want = image_spec(&t).map_err(|n| Why::named(refusal::SPEC_DIFFERS, n, t.base))?;
                    let mut uses = analysed.image_uses.get(i).copied().unwrap_or_default();
                    let mut image_binding = slot.binding;
                    let mut runtime_word = None;
                    let fit = if slot.spec == RUNTIME_IMAGE {
                        let dimension = runtime_dimension(&raw, &t, want);
                        if let Some(pair) = pair_trace.as_deref_mut() {
                            pair.image_decision(i, t.base, want, dimension);
                        }
                        let dim = dimension
                            .filter(|_| pair_trace::decision(pair_trace, "image_register_proof",
                                    res.dwords.iter().all(|p| survey::prov_registers_proved(p, regs)))
                                && pair_trace::decision(pair_trace, "sgpr_selector_proof",
                                    selector_matches(plan, &res.dwords[3], raw[3], &block, &jobs)))
                            .ok_or_else(|| differs(t.base, "image", want, Some(w)))?;
                        image_binding = sampled_array(dim);
                        let word = u8::from(dim == ImageDim::D2);
                        runtime_word = Some(word);
                        if let Some(pair) = pair_trace.as_deref_mut() {
                            pair.image_selected(i, image_binding, dim, word);
                        }
                        PlainFit::Fits
                    } else {
                        let fit = plain_image_fit(slot.spec, want, analysed.mimg.get(&i));
                        if let Some(pair) = pair_trace.as_deref_mut() {
                            pair.plain_fit(i, want, fit);
                        }
                        fit
                    };
                    // The stored shader's declared form is carried by a native view
                    // or a 2D shadow when the device cannot provide the view of a volume.
                    let mut view_owed = false;
                    let offer = super::images::view_offer();
                    let stored = analysed.mimg.get(&i).map_or(res.written, |f| f.stored);
                    let view = if fit == PlainFit::No {
                        match plain_image_view(slot.spec, want, analysed.mimg.get(&i), &offer) {
                            Some(dim) => Some(dim),
                            None if carry => {
                                let dim = plain_image_view_carried(slot.spec, want, stored, &offer);
                                view_owed = dim.is_some();
                                dim
                            }
                            None => None,
                        }
                    } else { None };
                    let mut served = None;
                    if fit == PlainFit::No {
                        let levels = if slot.mips { 1 } else { t.last_level.saturating_sub(t.base_level) + 1 };
                        let volume = volume_shadow_needed(slot.spec, want, stored, levels, &offer);
                        let atomic = analysed.mimg.get(&i).and_then(|f| f.atomic);
                        let (class, class_shadow) = dispatch_class_form(slot.spec, want, atomic, super::images::vkformat::kind_format(t.format));
                        if carry || !matches!(class, ClassRoute::FilteredInteger(_)) {
                            served = served_form(volume.or(class_shadow), class, view.is_some())
                                .map_err(|name| Why::named(refusal::SPEC_DIFFERS, name, t.base))?;
                        }
                    }
                    let bind = match served {
                        Some(form) => Ok(PlainBind {
                            array_form: false, form: None,
                            taints: if form.volume_shadow() { vec![refusal::SPEC_DIFFERS] } else { Vec::new() },
                        }),
                        None => plain_fit_bind(fit, slot.mips, carry, view, view_owed),
                    };
                    match bind {
                        Ok(bind) => {
                            for name in bind.taints {
                                taints.push((name, t.base, Vec::new()));
                            }
                            if let Some(dim) = bind.form {
                                uses = uses.with_form(super::issue::seam::ViewForm::As(dim));
                                uses.array_form = bind.array_form;
                            } else if bind.array_form {
                                uses.array_form = true;
                            }
                        }
                        Err(PlainRefusal::ImageTypeNotDim) => return Err(Why::named(refusal::SPEC_DIFFERS, "image_type_not_dim", t.base)),
                        Err(PlainRefusal::Differs) => {
                            if self.live && !ALL_WHY && !WHAT_IF && !run_all && cx.unrun.is_live() && !cx.unrun.tainted_now() {
                                shape_probe::observe(at, &id, &prog, regs, plan, slot, &guest, &user, w, want);
                            }
                            return Err(differs(t.base, "image", want, Some(w)));
                        }
                    }
                    // A program of no one class for this image (`NumClass::Any`) reads the class of the bound T# from the resource's info block
                    // (`tr::IMAGE_CLASS_INFO`, as a draw writes it, `draw::put_image_class`): one dword per such image.
                    if let ResSpec::Image { dim, class: NumClass::Any, .. } = slot.spec
                        && analysed.class_agnostic.binary_search(&i).is_ok()
                        && let ResSpec::Image { class, .. } = want
                    {
                        block[ri + tr::RES_INFO_DWORDS as usize * i + tr::IMAGE_CLASS_INFO as usize] = class.code();
                        // Bindless translations declare a separate array for each class. Use the stored dimension
                        // (a 2D view may be promoted to an array) and exactly the row for the class sent above.
                        if bindless {
                            let dim = tr::bindless_dim(dim);
                            image_binding = if res.written { tr::bindless_storage_binding(dim, class) } else { tr::bindless_sampled_binding(dim, class) };
                            if image_binding != slot.binding && !slots.res.contains(&ResSlot { binding: image_binding, ..*slot }) {
                                return Err(Why::new(super::bindless::BINDING_DIFFERS));
                            }
                        }
                    }
                    if let Some(form) = served {
                        uses = uses.with_form(form);
                    }
                    uses.reach = dispatch_reach(analysed.fetches.get(i), plan, |p| match guest.chain_prov(p, &user, code_base) { Ok(Val::Known(x)) => Some(x), _ => None });
                    (uses.degamma, uses.no_degamma) = dispatch_degamma(analysed.fetches.get(i), plan, |p| match guest.chain_prov(p, &user, code_base) { Ok(Val::Known(x)) => Some(x), _ => None });
                    (uses.skip, uses.no_skip) = dispatch_skip(analysed.fetches.get(i), plan, |p| match guest.chain_prov(p, &user, code_base) { Ok(Val::Known(x)) => Some(x), _ => None });
                    srgb_res[i] = uses.srgb_view();
                    unorm_res[i] = uses.unorm_view();
                    if uses.form.0.volume_shadow() && !res.written {
                        let (first, last) = super::images::view_range(&t);
                        let (_, floor) = super::images::shadow::min_lod(&t, last - first + 1, false, crate::gpu::vk::image_view_min_lod(), uses)
                            .map_err(|n| Why::named(refusal::IMAGE_UNRESOLVED, n, t.base))?;
                        if floor != 0 {
                            shadow_sampler_floors.push((i, SHADOW_SAMPLER_LOWER_BOUND | floor));
                        }
                    }
                    if slot.mips {
                        // A storage image the program stores to at levels its stores name: one view per level from the T#'s base.
                        // A read of it, more levels than views, or levels no proof names are refused by name (the dispatch's
                        // writes would not be known).
                        let named = |n: &'static str| Why::named(refusal::STORAGE_MIPS, n, t.base);
                        let store_res = analysed.texel_free.get(i).and_then(Option::as_ref).unwrap_or(res);
                        let adapted_mips = served.is_some();
                        let reads_contents = adapted_mips && dispatch_seal::reads_texels_of(res, &uses);
                        if (!compute_decision!(trace, epoch0, MIP_READ, storage_mips_write_only(store_res)) || res.atomic) && !adapted_mips {
                            return Err(named("storage_mips_read"));
                        }
                        if !compute_decision!(trace, epoch0, MIP_SPAN, storage_mips_span_fits(&t)) {
                            return Err(named("storage_mips_views"));
                        }
                        let levels = if adapted_mips && (reads_contents || res.atomic) {
                            // Keep the base-level atomic and every level its
                            // companion mip stores can select in the table.
                            (0..=t.last_level - t.base_level).collect()
                        } else {
                            let proof = analysed.store_levels.get(i).cloned().unwrap_or(Err("storage_mips_levels_absent"));
                            match proof {
                                Ok(levels) => levels,
                                Err(why) if adapted_mips => {
                                    taints.push((why, t.base, Vec::new()));
                                    (0..=t.last_level - t.base_level).collect()
                                }
                                Err(why) => return Err(named(why)),
                            }
                        };
                        let mut views = Vec::new();
                        for (relative, level) in dispatch_seal::storage_mip_levels(&t, &levels) {
                            // The view of level `level`: the T# with its base level there (the store's one-level storage view).
                            let mut wk = w;
                            wk[3] = (wk[3] & !(0xf << 12)) | (level << 12);
                            if !uses.form.0.volume_shadow() && !super::images::is_null_stand_in(t.base) {
                                overwrite::arm_with(&mut *cx.images, store_res, analysed.stores.get(i), &wk, relative, &ovw, i, Some(&mut *trace));
                            }
                            views.push((relative, take_image(&mut *cx.images, &mut cx.io, &cx.unrun, i, &wk, true, reads_contents, None, uses, run_all, &mut grown, &bound, &mut unrun_read, &mut read_roots, &mut taints, &mut shadow_writes, watch)?));
                        }
                        // The immutable mip plan proves that a store cannot
                        // select an unused slot. Keep its descriptor valid
                        // without binding or refilling that unused level.
                        let fallback = if let Some(&(_, surface)) = views.first() {
                            surface
                        } else {
                            take_image(&mut *cx.images, &mut cx.io, &cx.unrun, i, &w, true, reads_contents, None, uses, run_all, &mut grown, &bound, &mut unrun_read, &mut read_roots, &mut taints, &mut shadow_writes, watch)?
                        };
                        let mut surfaces = vec![fallback; (t.last_level - t.base_level + 1) as usize];
                        for (relative, surface) in views {
                            if surface.image != fallback.image {
                                return Err(named(super::images::name::SURFACE_GROWN_IN_FETCH));
                            }
                            surfaces[relative as usize] = surface;
                        }
                        bound.push(Bound::Mips { res: i, binding: image_binding, surfaces, levels, words: w });
                    } else {
                        if res.read {
                            // (Replay test tool: the fields behind the levels this read asks; nothing is built unless the dump is on.)
                            cx.images.log_read(t.base, &|| {
                                let mut smps: Vec<[u32; 4]> = Vec::new();
                                for f in analysed.fetches.get(i).into_iter().flatten() {
                                    if let super::images::Fetch::Sample(j) | super::images::Fetch::SampleLz(j) = *f {
                                        let words = plan.resources.get(j).filter(|r| r.kind == ResKind::Sampler).and_then(|r| {
                                            let mut sw = [0u32; 4];
                                            for (k, p) in r.dwords.iter().take(4).enumerate() {
                                                match guest.chain_prov(p, &user, code_base) { Ok(Val::Known(x)) => sw[k] = x, _ => return None }
                                            }
                                            Some(sw)
                                        });
                                        if let Some(sw) = words.filter(|sw| !smps.contains(sw)) {
                                            smps.push(sw);
                                        }
                                    }
                                }
                                super::images::describe_read(&t, uses, { let view = super::images::view_range(&t); uses.reach.levels(view.0, view.1, t.min_lod) }, &smps)
                            });
                        }
                        // The store-only gates see the resource as the texels it reads (`Analysed::texel_free`).
                        let store_res = analysed.texel_free.get(i).and_then(Option::as_ref).unwrap_or(res);
                        if !uses.form.0.volume_shadow() && volume_launch_proved && jobs.is_empty() && !cx.unrun.tainted_now()
                            && let Some(cell) = analysed.bounded_volume.as_ref()
                                .and_then(|proof| overwrite::VolumeCell::prove(proof, store_res, i, &w, &ovw, &block))
                        {
                            cell.arm(&mut *cx.images, &w);
                            volume_cell = Some((i, cell));
                        } else if !uses.form.0.volume_shadow() && !super::images::is_null_stand_in(t.base) {
                            overwrite::arm_with(&mut *cx.images, store_res, analysed.stores.get(i), &w, 0, &ovw, i, Some(&mut *trace));
                        }
                        if let Some(pair) = pair_trace.as_deref_mut() {
                            pair.resource(i, "image_surface");
                        }
                        // The contents are an input only when the code reads texels (`reads_texels_of`): a size query reads none.
                        let reads_contents = dispatch_seal::reads_texels_of(res, &analysed.image_uses.get(i).copied().unwrap_or_default());
                        let surface = take_image(&mut *cx.images, &mut cx.io, &cx.unrun, i, &w, res.written, reads_contents, volume_cell.filter(|(index, _)| *index == i).map(|(_, cell)| cell), uses, run_all, &mut grown, &bound, &mut unrun_read, &mut read_roots, &mut taints, &mut shadow_writes, watch)?;
                        // Class views stay on the original image and use the normal input pin. A volume shadow is a separate copy.
                        if pin_image_inputs && reads_contents && !uses.form.0.volume_shadow() && !surface.is_null() && !super::images::is_null_stand_in(t.base) {
                            let (lo, hi) = if res.written {
                                let level = super::images::view_base_level(&t);
                                (level, level)
                            } else {
                                let (base, last) = super::images::view_range(&t);
                                uses.reach.levels(base, last, t.min_lod)
                            };
                            let (first, count) = super::images::texture_layers(&w);
                            let input = (surface, super::issue::seam::Span { base: surface.base, lo, hi, first, count });
                            image_inputs.push((i, input));
                            if bindless && !WHAT_IF && !ALL_WHY && whole_groups && !d.predicated
                                && let Some(guard) = &analysed.nonzero_comparison && guard.source == i
                                && guard.local == local && t.ty == 9 && t.dst_sel & 7 == 4
                                && (lo, hi, first, count) == (0, 0, 0, 1)
                                && groups[0].checked_mul(local[0]).is_some_and(|x| x <= surface.extent.width)
                                && groups[1].checked_mul(local[1]).is_some_and(|y| y <= surface.extent.height)
                                && let Ok(op) = cx.io.rec.write_claims().and_then(|claims| claims.operation(*at, 0))
                                && let Ok(pin) = super::resolve::pin_selected_images(cx.io.arena, &mut *cx.images, op,
                                    std::iter::once(super::resolve::ImageInput {
                                        surface, span: input.1, depth_compare: false, expected: None,
                                    }))
                                && pin.zero
                            {
                                zero_comparison_input = Some((input, pin.versions));
                            }
                        }
                        if runtime_word.is_some() && !pair_trace::decision(pair_trace, "non_null_view",
                            !surface.is_null() && surface.view != vk::ImageView::null())
                        {
                            return Err(Why::new(super::bindless::BINDING_DIFFERS));
                        }
                        bound.push(Bound::Image { res: i, binding: image_binding, surface, written: res.written, words: w, runtime_word });
                    }
                }
                ResKind::Sampler => {
                    let s = [w[0], w[1], w[2], w[3]];
                    if let Some(words) = super::lodfeed::compute_sampler_info(&s, &analysed.lod_forms.get(i).copied().unwrap_or_default(), &lod) {
                        block[ri + tr::RES_INFO_DWORDS as usize * i..][..4].copy_from_slice(&words);
                    }
                    // One bound sampler for each row of the S# the program has: the plain form, the comparing form, or both.
                    for row in compare::sampler_rows(&slots, i) {
                        // An S# whose decode reads what the dispatch proves of its images (`compare::reads_uses`: a z filter apart from the xy
                        // request, a secondary LOD bias) is made below, once every image is bound.
                        let sampler = if compare::reads_uses(s) {
                            vk::Sampler::null()
                        } else {
                            compute_decision!(trace, epoch0, SAMPLER_BINDING, make_sampler_binding(&mut *cx.images, &s, row.compare, SampleUses::default()))
                                .map_err(|n| Why::named(refusal::SAMPLER_UNRESOLVED, n, at.packet))?
                        };
                        bound.push(Bound::Sampler { res: i, binding: row.binding, sampler, words: s, border: None, compare: row.compare, perf_mod: None, table: Default::default(), lod_floor: 0 });
                    }
                }
                ResKind::ImageTable => {
                    let layout = TableLayout::of(plan, &pairs, i);
                    // The entries of the table, each a view of the table's one kind (the stored program's spec) or the null
                    // slot with its reason: the shader's own refusal names an entry only when a lane selects it.
                    let source = table_sources.next().expect("one source per image table");
                    let probe_base = if probe_capacity.is_some() {
                        source.as_ref().and_then(|s| matches!(s.addr, Addr::Known(_)).then_some(s.base))
                    } else { None };
                    let read = match source {
                        Some(source) => {
                            let seal = trace.seal_scope().map(|(at, scope)| (at, epoch0, scope));
                            check_table_rows::<false, WHAT_IF, _, _>(&guest, source, false, None, super::bindless::observed_table_facts, seal, &mut Evaluation::off())?
                        }
                        // Run-all exposes a zero-length table. The translated bounds check sends
                        // every access to the existing null descriptor without reading guest T#s.
                        None => TableRead::Cpu(Vec::new(), Vec::new()),
                    };
                    let (read, unread) = match read {
                        TableRead::Cpu(read, unread) => (read, unread),
                        // A table a shader of the frame wrote words of: each entry is resolved on the device.
                        TableRead::Device(entries) => {
                            if !bindless {
                                return Err(Why::at(super::resolve::refusal::NOT_BINDLESS, at.packet));
                            }
                            super::lodfeed::compute_gpu_resolved(false, &analysed.lod_forms.get(i).copied().unwrap_or_default(), &lod, &mut |why| self.gpu.lod_note(why, lod_at));
                            let extent = layout.reserve(&mut block, entries.len());
                            if let Some(capacity) = probe_capacity {
                                let row = layout.entries(extent);
                                table_probe_requests(trace, &mut probe_requests, capacity, i, entries.len(),
                                    (!entries.is_empty()).then_some(jobs.len()), probe_base, |k| row.at(k));
                                device_probe_requests.extend((0..entries.len()).map(|entry| shader_probe::DeviceRequest {
                                    resource: i, table_entry: Some(entry), job: jobs.len() + entry,
                                }));
                            }
                            jobs.extend(table_jobs(layout.entries(extent), slot.binding, slot.spec, entries));
                            continue;
                        }
                    };
                    let (degamma, no_degamma) = dispatch_degamma(analysed.fetches.get(i), plan, |p| match guest.chain_prov(p, &user, code_base) { Ok(Val::Known(x)) => Some(x), _ => None });
                    let (skip, no_skip) = dispatch_skip(analysed.fetches.get(i), plan, |p| match guest.chain_prov(p, &user, code_base) { Ok(Val::Known(x)) => Some(x), _ => None });
                    let uses = super::issue::seam::ImageUses { reach: dispatch_reach(analysed.fetches.get(i), plan, |p| match guest.chain_prov(p, &user, code_base) { Ok(Val::Known(x)) => Some(x), _ => None }), degamma, no_degamma, skip, no_skip, ..analysed.image_uses.get(i).copied().unwrap_or_default() };
                    srgb_res[i] = uses.srgb_view();
                    unorm_res[i] = uses.unorm_view();
                    let mut entries = Vec::new();
                    let mut failed: Vec<(u32, String, u64)> = Vec::new();
                    let table_form = analysed.lod_forms.get(i).copied().unwrap_or_default();
                    let table_lod_at = layout.lod_info;
                    for (k, entry) in read.iter().enumerate() {
                        let k = k as u32;
                        let Some(t) = entry else {
                            let why = unread.iter().find(|u| u.0 == k).map_or("unusable_in_prepare", |u| u.1);
                            failed.push((k, why.to_string(), 0));
                            continue;
                        };
                        if let Some(info) = super::lodfeed::compute_table_entry(t, k as usize, &table_form, &lod, &mut |why| self.gpu.lod_note(why, lod_at)) {
                            if info != 0 {
                                block[table_lod_at + k as usize] = info;
                            }
                        }
                        // An entry that is not the stored program's kind of view is never bound as another kind.
                        watch.row(u64::from(k));
                        let bound_as = table_entry_spec(t, slot.spec, watch).and_then(|()| {
                            match super::draw::table_entry_unproven(&cx.unrun, &*cx.images, &t.raw, uses.reach) {
                                Some(name) => Err(name),
                                None => super::images::texture_used_watched(&mut *cx.images, &mut cx.io, &t.raw, false, uses, watch),
                            }
                        });
                        match bound_as {
                            Ok(surface) => {
                                if ALL_WHY && run_all && res.read && cx.images.replay_map_order_unproven(surface.base, Some(surface.image)) {
                                    taints.push((super::images::name::PRT_REPLAY_MAP_ORDER_UNPROVEN, surface.base, Vec::new()));
                                }
                                entries.push((k, t.raw, surface));
                            }
                            Err(name) => failed.push((k, name.to_string(), t.base)),
                        }
                    }
                    // A table of no one class (`NumClass::Any`): the stored translation has the table's array of each class (three rows of the
                    // resource), and each entry goes in the array of its own T#'s class.
                    let classed = matches!(slot.spec, ResSpec::Image { class: NumClass::Any, .. }).then(|| {
                        let mut by_class = [0u32; 3];
                        for row in slots.res.iter().filter(|r| r.res as usize == i) {
                            if let Some((_, class)) = super::bindless::array_dim_class(row.binding) {
                                by_class[class as usize] = row.binding;
                            }
                        }
                        by_class
                    });
                    // The table of a program with a descriptor set of its own is the set's array of `IMAGE_TABLE_LEN` elements; the fixed layout's
                    // is as long as the table (`TableLayout::reserve`).
                    if bindless {
                        let extent = layout.reserve(&mut block, read.len());
                        if let Some(capacity) = probe_capacity {
                            let row = layout.entries(extent);
                            table_probe_requests(trace, &mut probe_requests, capacity, i, read.len(),
                                None, probe_base, |k| row.at(k));
                        }
                    } else if read.len() > tr::IMAGE_TABLE_LEN as usize {
                        return Err(Why::at(refusal::IMAGE_TABLE_OVER, at.packet));
                    }
                    bound.push(Bound::Table { res: i, binding: slot.binding, spec: slot.spec, entries, failed, len: read.len() as u32, classed });
                }
            }
        }
        // The late publication covers the whole scalar batch only. Never
        // launch its writer with an additional unconfirmed resolver job.
        if late_writer && (!jobs.is_empty() || device_ranged || cx.unrun.tainted_now()) {
            return Err(Why::new(refusal::SPEC_DIFFERS));
        }
        if !device_images.is_empty() || !device_samplers.is_empty() {
            for &(img, smp) in plan.inst_res.values() {
                let Some(smp) = smp else { continue };
                if device_samplers.contains(&smp) {
                    if !device_images.contains(&img) { return Err(Why::new(refusal::SPEC_DIFFERS)); }
                } else if device_images.contains(&img) && !bound.iter().any(|b| matches!(b,
                    Bound::Sampler { res, words, compare: false, .. } if *res == smp && independent_sampler(*words)))
                {
                    return Err(Why::new(refusal::SPEC_DIFFERS));
                }
            }
        }
        if lod.translated {
            // All CPU image descriptors are now bound. A device-resolved image
            // has no Bound row, so its sampler retains the original refusal.
            let mut previous = None;
            for sampler in gpu_pair_jobs.iter().map(|&(_, sampler, _, _)| sampler)
                .chain(gpu_bind_jobs.iter().map(|&(_, sampler)| sampler))
            {
                // Pair jobs are grouped by sampler; bind rows are disjoint.
                if previous.replace(sampler) == Some(sampler) {
                    continue;
                }
                let form = analysed.lod_forms.get(sampler).copied().unwrap_or_default();
                if !form.chain {
                    continue;
                }
                let images = plan.inst_res.values().filter_map(|&(img, smp)| (smp == Some(sampler)).then_some(img));
                if run_all || super::lodfeed::gpu_sampler_needs_lod(images, |img| {
                    bound.iter().any(|b| match b {
                        Bound::Image { res, words, .. } if *res == img => super::images::lod_counter(words).is_none(),
                        Bound::Table { res, entries, len, .. } if *res == img => entries.len() == *len as usize
                            && entries.iter().all(|(_, words, _)| super::images::lod_counter(words).is_none()),
                        _ => false,
                    })
                }) {
                    super::lodfeed::compute_gpu_resolved(true, &form, &lod, &mut |why| self.gpu.lod_note(why, lod_at));
                }
            }
        }
        if map_bound > 0 {
            cx.images.note_arena_runs(map_bound);
        }

        #[cfg(feature = "live5-timing")]
        super::live5time::mark(super::live5time::Part::DPost);
        // The border colour mapping each sampler needs (`images::border_map`: an opaque black S# under a T# whose DST_SEL is not the
        // identity), the sampler objects that carry them, and the pair rows of the samplers the program holds per pair
        // (`rdna::translate::sampler_pairs`). One S# resource with one image resource has its bind row's sampler made with that image's
        // mapping; a pair's row holds the sampler of its own image (an image table: of each entry's T#). A use whose T# the device
        // reads is a mapping nothing here can choose: the named refusal when the S# border is opaque black.
        if let Some(pair) = pair_trace.as_deref_mut() {
            pair.phase("sampler_views");
        }
        let mut pair_samplers: Vec<(u32, vk::Sampler, Key)> = Vec::new();
        let mut pair_fills: Vec<(usize, usize)> = Vec::new();
        {
            if !empty_tables.is_empty() {
                let mut null_compare = None;
                for (pk, &(img, smp)) in pairs.iter().enumerate() {
                    if !empty_table(img) || !analysed.compare_pairs.contains(&(img, smp)) || !compare::has_compare_row(&slots, smp) {
                        continue;
                    }
                    let slot = match null_compare {
                        Some(slot) => slot,
                        None => {
                            let words = super::bindless::EMPTY_TABLE_COMPARE_SAMPLER;
                            let sampler = cx.images.sampler_compare(&words, true, SampleUses::default()).map_err(Why::new)?;
                            let slot = pair_samplers.len();
                            pair_samplers.push((tr::BINDLESS_SAMPLERS, sampler, Key::ssharp_perf(&words, true, None, None)));
                            null_compare = Some(slot);
                            slot
                        }
                    };
                    let row = tr::pair_row_offset(plan, &pairs, pk) as usize + compare::pair_row_shift(true, true);
                    pair_fills.push((row, slot));
                }
            }
            let image_t = |bound: &[Bound], res: usize| bound.iter().find_map(|b| match b {
                Bound::Image { res: r, words, .. } if *r == res => Some(*words),
                _ => None,
            });
            // The samplers the device reads, under the mapping their image's view needs (`Job::sampler_mapped`: the kernel applies it only to an
            // S# whose border colour is opaque black). A pair row of an image table takes one job for each entry (an entry with no T# none);
            // an image, or a table, whose T# the device reads has no mapping to give.
            for (ji, _res, img, pk) in gpu_pair_jobs.iter().copied() {
                if device_samplers.contains(&_res) {
                    jobs[ji].runtime_sampler();
                    continue;
                }
                let (words, binding, row) = (jobs[ji].words.clone(), jobs[ji].expect, jobs[ji].out as usize);
                if plan.resources.get(img).is_some_and(|r| r.kind == ResKind::ImageTable) {
                    let Some(entries) = bound.iter().find_map(|b| match b {
                        Bound::Table { res: r, entries, .. } if *r == img => Some(entries),
                        _ => None,
                    }) else {
                        return Err(Why::at(super::draw::refusal::SAMPLER_BORDER_MAP_GPU_RESOLVED, at.packet));
                    };
                    let trow = tr::bind_info_offset(plan) as usize + tr::BIND_INFO_DWORDS as usize * img;
                    let extent = TableExtent::read(&block, trow);
                    let row = extent.column(row, tr::table_pair_over_column(&pairs, pk, false) as usize);
                    // The first entry's job takes the pair row's place, the rest follow.
                    if entries.iter().any(|(_, t, _)| super::images::has_n_bc_1(t)) {
                        return Err(Why::at(super::images::name::TEXTURE_DST_SEL_N_BC_1_BORDER, at.packet));
                    }
                    let mut made = super::resolve::sampler_table_jobs(&words, binding, (0..extent.len).map(|e| (row.at(e) as u32, entries.iter().find(|(x, _, _)| *x as usize == e).map(|(_, t, _)| t)))).into_iter();
                    if let Some(first) = made.next() {
                        jobs[ji] = first;
                        jobs.extend(made);
                    }
                } else {
                    let Some(t) = image_t(&bound, img) else { return Err(Why::at(super::draw::refusal::SAMPLER_BORDER_MAP_GPU_RESOLVED, at.packet)) };
                    // A sampler the device reads: its border is unknown, so a DST_SEL 2 (`SQ_SEL_N_BC_1`, 1 except a border texel) cannot be proven (covdesc2t2; the draw's `border_for`).
                    if super::images::has_n_bc_1(&t) {
                        return Err(Why::at(super::images::name::TEXTURE_DST_SEL_N_BC_1_BORDER, at.packet));
                    }
                    jobs[ji] = Job::sampler_mapped(words, row as u32, binding, Some(&t));
                }
            }
            for (ji, res) in gpu_bind_jobs.iter().copied() {
                if device_samplers.contains(&res) { continue; }
                let imgs: Vec<usize> = plan.inst_res.values().filter(|(_, smp)| *smp == Some(res)).map(|(img, _)| *img).collect();
                let t = super::resolve::sampler_view(imgs, |img| image_t(&bound, img)).map_err(|n| Why::at(n, at.packet))?;
                if t.as_ref().is_some_and(super::images::has_n_bc_1) {
                    return Err(Why::at(super::images::name::TEXTURE_DST_SEL_N_BC_1_BORDER, at.packet));
                }
                let (words, binding, out) = (jobs[ji].words.clone(), jobs[ji].expect, jobs[ji].out);
                jobs[ji] = Job::sampler_mapped(words, out, binding, t.as_ref());
            }
            for k in 0..bound.len() {
                let (res, words, binding, compare) = match &bound[k] {
                    Bound::Sampler { res, words, binding, compare, .. } => (*res, *words, *binding, *compare),
                    _ => continue,
                };
                let named = |n: &'static str| Why::named(refusal::SAMPLER_UNRESOLVED, n, at.packet);
                // What the dispatch proves of the views this S# samples (the images are all bound by now): the proof that none is a volume
                // and the one perf_mod of their T#s, which the decode reads for the z filter count and the secondary LOD bias. The S#
                // words that read neither are not looked at (one `reads_uses` test); their sampler was made above, as before.
                let reads = compare::reads_uses(words);
                let paired = pairs.iter().any(|p| p.1 == res);
                let base = if reads {
                    let uses = compare::sampler_uses(plan, &analysed.mimg, &analysed.sample_forms, &bound, res, words, empty_table);
                    let proof = compare::sampler_row_proof_with(plan, &bound, &srgb_res, res, words, paired, uses, empty_table, compare, trace).map_err(named)?;
                    let mut proof = compare::with_unorm_proof(plan, &unorm_res, res, words, proof, empty_table);
                    // The border colour table of a type 3 S# that clamps to its border (TA_CS_BC_BASE_ADDR, `bordertable.rs`): read once per such S# of the dispatch.
                    if words[3] >> 30 == 3 {
                        proof.border_table = if !super::images::uses_border(&words) {
                            super::bordertable::BorderTable::Unneeded
                        } else {
                            let entry = super::bordertable::base_registers(regs, super::bordertable::Table::Compute)
                                .and_then(|b| super::bordertable::read_entry(&guest, b, words));
                            let formats: Vec<Option<vk::Format>> = plan.inst_res.values().filter(|(img, smp)| *smp == Some(res) && !empty_table(*img)).map(|(img, _)| *img)
                                .map(|img| image_t(&bound, img).and_then(|t| super::images::vkformat::resolve(Tsharp::decode(&t).format).ok().map(|nf| nf.format))).collect();
                            let one = formats.first().copied().flatten().filter(|f| formats.iter().all(|g| *g == Some(*f)));
                            super::bordertable::border_table_proof(entry, one, crate::gpu::vk::custom_border_offer())
                        };
                    }
                    proof
                } else {
                    SampleUses::default()
                };
                // The mapping an S# needs with a view: the named refusal for a custom border under a view that remaps it, and for a view
                // whose T# the device reads when the S# border is opaque black or addresses with its border (the view's format is unknown).
                let unresolved = |t: Option<[u32; 8]>| -> Result<Option<(u16, bool)>, Why> {
                    // A custom border (type 3) whose colour the dispatch read, or that never clamps to its border, is mapped as the opaque black one is.
                    let proven = words[3] >> 30 == 3 && (matches!(base.border_table, super::bordertable::BorderTable::Colour(_)) || !super::images::uses_border(&words));
                    match t {
                        // (A DST_SEL 2 under a clamp to the border stays refused whatever the table holds: `border_check`.)
                        Some(t) if proven && super::images::has_n_bc_1(&t) && super::images::uses_border(&words) => Err(Why::at(super::images::name::TEXTURE_DST_SEL_N_BC_1_BORDER, at.packet)),
                        Some(t) if proven => Ok(super::images::border_check_proven(&words, &t)),
                        Some(t) => super::images::border_check(&words, &t).map_err(|n| Why::at(n, at.packet)),
                        None if words[3] >> 30 == 1 || (super::images::uses_border(&words) && (words[3] >> 30 != 3 || matches!(base.border_table, super::bordertable::BorderTable::Colour(_)))) => Err(Why::at(super::draw::refusal::SAMPLER_BORDER_MAP_GPU_RESOLVED, at.packet)),
                        None => Ok(None),
                    }
                };
                let image_floor = |image, words: Option<&[u32; 8]>| {
                    shadow_sampler_floors.iter().find(|&&(res, _)| res == image)
                        .map_or_else(|| words.map_or(0, super::images::sampler_lod_floor), |&(_, floor)| floor)
                };
                if !pairs.iter().any(|p| p.1 == res) {
                    let mut maps: Vec<Option<(u16, bool)>> = Vec::new();
                    let mut floors: Vec<u16> = Vec::new();
                    for &(img, smp) in plan.inst_res.values() {
                        if smp != Some(res) {
                            continue;
                        }
                        let t = image_t(&bound, img);
                        // The sampler's clamp of the T# MIN_LOD past the view (`images::sampler_lod_floor`, covdesc2t6 R1; a T# the device reads has none the CPU knows: 0).
                        let f = image_floor(img, t.as_ref());
                        if !floors.contains(&f) {
                            floors.push(f);
                        }
                        let m = if device_images.contains(&img) { None } else { unresolved(t)? };
                        if !maps.contains(&m) {
                            maps.push(m);
                        }
                    }
                    // One sampler object holds one clamp (the fixed layout has no pair rows): images that need different ones of this S# are `sampler_min_lod_fixed_layout`.
                    let floor = match floors.as_slice() {
                        [] => 0,
                        [f] => *f,
                        _ => return Err(Why::at(super::draw::refusal::SAMPLER_MIN_LOD_FIXED_LAYOUT, at.packet)),
                    };
                    let map = match maps.as_slice() {
                        [] => None,
                        [m] => *m,
                        _ => return Err(Why::at(super::draw::refusal::SAMPLER_BORDER_FIXED_LAYOUT, at.packet)),
                    };
                    if map.is_some() || reads || floor != 0 {
                        let (sampler_words, exact) = shadow_sampler_words(words, floor);
                        let made = compare::sampler_of(&mut *cx.images, &sampler_words, compare, SampleUses { border_dst_sel: map, lod_floor: exact, ..base }).map_err(named)?;
                        if let Bound::Sampler { sampler, border, perf_mod, table, lod_floor, .. } = &mut bound[k] {
                            *sampler = made;
                            *border = map;
                            *perf_mod = base.perf_mod;
                            *table = base.border_table;
                            *lod_floor = floor;
                        }
                    }
                    continue;
                }
                // The bind row of a sampler held per pair: made here when its decode reads the proof (above, otherwise).
                if reads {
                    let made = compare::sampler_of(&mut *cx.images, &words, compare, base).map_err(named)?;
                    if let Bound::Sampler { sampler, perf_mod, table, .. } = &mut bound[k] {
                        *sampler = made;
                        *perf_mod = base.perf_mod;
                        *table = base.border_table;
                    }
                }
                // The pair rows of this sampler: the sampler objects made once for each distinct (mapping, perf_mod). The perf_mod is the one of
                // the pair's own image (`rres_sampler::perf_mod_of_use`: the secondary LOD bias of the S# is scaled by the T# perf_mod), so one S#
                // used with images of different perf_mod has an object for each.
                let mut made: Vec<((Option<(u16, bool)>, Option<u8>, u16), usize)> = Vec::new();
                let mut sampler_for = |images: &mut dyn super::issue::seam::ImageStore, key: (Option<(u16, bool)>, Option<u8>, u16), pair_samplers: &mut Vec<(u32, vk::Sampler, Key)>| -> Result<usize, Why> {
                    if let Some(&(_, s)) = made.iter().find(|(x, _)| *x == key) {
                        return Ok(s);
                    }
                    let (sampler_words, exact) = shadow_sampler_words(words, key.2);
                    let s = compare::sampler_of(images, &sampler_words, compare, SampleUses { border_dst_sel: key.0, perf_mod: key.1, lod_floor: exact, ..base }).map_err(named)?;
                    pair_samplers.push((binding, s, Key::ssharp_full(&words, compare, key.0, key.1, base.border_table, key.2)));
                    made.push((key, pair_samplers.len() - 1));
                    Ok(pair_samplers.len() - 1)
                };
                let perf_of = |t: Option<&[u32; 8]>| compare::perf_mod_of_use(words, t);
                // The sampler's clamp of the pair's own image (`images::sampler_lod_floor`, covdesc2t6 R1): one object for each image of a sampler held per pair.
                let floor_of = |t: Option<&[u32; 8]>| t.map_or(0, super::images::sampler_lod_floor);
                for (pk, &(img, _)) in pairs.iter().enumerate().filter(|(_, p)| p.1 == res) {
                    if empty_table(img) {
                        continue;
                    }
                    // The comparing form's dwords of a pair are the second half of its row (`pair_block_offset`); a pair no depth-comparing
                    // sample uses has none to fill.
                    if compare && !analysed.compare_pairs.contains(&(img, res)) {
                        continue;
                    }
                    let table = plan.resources.get(img).is_some_and(|r| r.kind == ResKind::ImageTable);
                    let row = tr::pair_row_offset(plan, &pairs, pk) as usize + compare::pair_row_shift(compare, table);
                    if table {
                        // One dword for each entry of the table: the unmapped sampler for an entry with no T# (its image is the null slot),
                        // the entry's own mapping otherwise. A table the device resolves has no T# the CPU knows: the border must need none.
                        let trow = tr::bind_info_offset(plan) as usize + tr::BIND_INFO_DWORDS as usize * img;
                        let extent = TableExtent::read(&block, trow);
                        let row = extent.column(row, tr::table_pair_over_column(&pairs, pk, compare) as usize);
                        let entries = bound.iter().find_map(|b| match b {
                            Bound::Table { res: r, entries, .. } if *r == img => Some(entries),
                            _ => None,
                        });
                        let none_map = if entries.is_some() { None } else { unresolved(None)? };
                        // (The null slot's image is read by nothing a bias scales: it takes the perf_mod of the table's first entry, as the draw's.)
                        let none_perf = entries.and_then(|e| e.first()).and_then(|(_, t, _)| perf_of(Some(t)));
                        let none = sampler_for(&mut *cx.images, (none_map, none_perf, 0), &mut pair_samplers)?;
                        for e in 0..extent.len {
                            pair_fills.push((row.at(e), none));
                        }
                        for (e, t, _) in entries.into_iter().flatten() {
                            let key = (unresolved(Some(*t))?, perf_of(Some(t)), floor_of(Some(t)));
                            if key != (none_map, none_perf, 0) {
                                let s = sampler_for(&mut *cx.images, key, &mut pair_samplers)?;
                                pair_fills.push((row.at(*e as usize), s));
                            }
                        }
                    } else {
                        let t = image_t(&bound, img);
                        let map = if device_images.contains(&img) { None } else { unresolved(t)? };
                        let key = (map, perf_of(t.as_ref()), image_floor(img, t.as_ref()));
                        let s = sampler_for(&mut *cx.images, key, &mut pair_samplers)?;
                        pair_fills.push((row, s));
                    }
                }
            }
        }
        let active_compare_pairs = if zero_comparison_input.is_some() { &[][..] } else { &analysed.compare_pairs };
        // (G487: a live call takes the snapshots whether or not a skipped writer covers the image: it carries that read as unproven.)
        let snapshots = if !active_compare_pairs.is_empty() && !run_all && (unrun_read.is_none() || cx.unrun.is_live()) {
            compare::prepare_snapshots_for(active_compare_pairs, &slots, &mut bound, &mut *cx.images, &mut cx.io,
                cx.unrun.is_live().then_some((at, program, pair_trace.as_deref_mut())),
                &|img| compare::plain_image_use(&analysed.plan, &analysed.sample_forms, img))?
        } else { Vec::new() };
        // The views a depth-comparing sample reads (`compare.rs`): the draw lane's checks, per dispatch a few compares for each pair.
        compute_decision!(trace, epoch0, SAMPLER_VIEW, prove_sampler_view(active_compare_pairs, &slots, &bound, &mut *cx.images))
            .map_err(|why| {
                if why.verdict == super::draw::refusal::COMPARE_ON_COLOR_FORMAT && cx.unrun.is_live() {
                    compare::probe_color(&why, at, program, &analysed.compare_pairs, &slots, &bound, &mut *cx.images, run_all, unrun_read);
                    // The pending writer barred snapshot recording. Keep the writer edge
                    // when that dispatch still carries the original color binding.
                    if !carry && let Some((name, addr, level, span)) = unrun_read {
                        return Why { detail: level, span, ..Why::at(name, addr) };
                    }
                }
                why
            })?;
        // A default build binds no watchdog: a program whose translation has one is refused by name.
        #[cfg(not(feature = "loop-watchdog"))]
        if slots.watchdog.is_some() {
            return Err(Why::new(refusal::LOOP_WATCHDOG_NOT_BUILT));
        }
        // The set pushed is the whole layout: a binding the shader uses is never left unwritten. A bindless program's
        // images and samplers are elements of the bindless table, not bindings of its own set.
        // A program that reads its buffers by address has no descriptor for them either.
        let pushed = bound.iter().filter(|b| match b { Bound::Buffer { texel, .. } => !addressed && texel.is_none(), _ => !bindless }).count();
        // The fixed layout has no descriptor for the SGPR block either (its device address is a push constant).
        if usize::from(!bindless) + pushed + usize::from(slots.watchdog.is_some()) != slots.bindings as usize {
            return Err(Why::at(refusal::BINDING_UNFILLED, at.packet));
        }
        if let Some(pair) = pair_trace.as_deref_mut() {
            pair.phase("writer_proof");
        }
        let empty_table_substitute = WHAT_IF && !empty_tables.is_empty();
        if carry {
            // Stand-ins (`--run-all` only, never a live call): the empty tables.
            if run_all {
                for (_, stand_in) in empty_tables {
                    cx.unrun.taint_stand_in(stand_in);
                }
            }
            // Words the guest read as the arena holds them, and every read of unproven data: the dispatch runs, tainted. A live call
            // (G487) runs on the game's own memory in queue order and counts each name as unproven.
            let lax: Vec<(u64, &'static str)> = self.lax.borrow_mut().drain(..).collect();
            note_carried(&mut cx.unrun, run_all, lax, &taints);
            // The image store's owed-read notes (`--run-all`: and its stand-ins) for this dispatch's fetches (`images/standin.rs`).
            // (An owed read carries the roots of its writers: `images::note_stand_ins`.)
            super::images::note_stand_ins(&mut cx.unrun, cx.images.take_stand_ins());
            // A stand-in names itself, beside the refusal it covers (the lax store's program; its forms).
            if let Some((l, covers)) = &stand_in {
                for form in &l.forms {
                    cx.unrun.taint_note(&format!("{}{form}", super::issue::taint::STAND_IN_LAX), at.packet, &[]);
                }
                cx.unrun.taint_note(covers, at.packet, &[]);
            }
            if cx.unrun.unknown() > 0 {
                let roots = cx.unrun.unknown_roots();
                cx.unrun.taint_note(refusal::UNRUN_WRITER_READ, at.packet, &roots);
            }
        } else {
            let unknown_count = cx.unrun.refusal_count(false);
            if unknown_count > 0 {
                // A command whose writes are not known precedes this one: nothing it reads is proven.
                return Err(Why { detail: Some(unknown_count), ..Why::new(refusal::UNRUN_WRITER_READ) });
            }
            if let Some((name, addr, level, span)) = unrun_read {
                note_roots_of_read(cx.unrun.is_live(), at, name, addr, read_roots.take());
                return Err(Why { detail: level, span, ..Why::at(name, addr) });
            }
        }
        // A program with a loop gets a slot of the frame's watchdog buffer, zeroed once at the frame's first use.
        #[cfg(feature = "loop-watchdog")]
        let watchdog = match slots.watchdog {
            Some(binding) => Some((binding, self.take_watchdog(at, cx)?)),
            None => None,
        };

        // (A ring that must wait for earlier work does it here, before any use of the command buffer is declared.)
        self.gpu.reserve(block.len() as u64 * 4).map_err(Why::new)?;
        if let Some(sub) = cx.io.arena.submission(at.queue, at.submit) {
            swaps.sort_unstable();
            swaps.dedup();
            super::guest::swap_pages(cx.io.arena, cx.io.rec, sub, &swaps).map_err(Why::new)?;
        }
        // Snapshot before buffer_use reserves any range. Only a successful launch can certify it.
        let fill_start = if self.live && !run_all && !WHAT_IF && !ALL_WHY && !d.predicated && whole_groups
            && (analysed.fill.is_ok() || scalar_fill.is_some()) && analysed.unbounded_store.is_none() && !device_ranged
        {
            cx.io.rec.fill_start()
        } else {
            None
        };
        // Every use is declared before the first command of the dispatch; an image bound twice is declared once,
        // as a write if any of its bindings writes.
        let mut images: Vec<(Surface, bool)> = Vec::new();
        for b in &bound {
            match b {
                Bound::Buffer { placed, written, .. } => {
                    if let Some(buf) = placed.buf {
                        cx.io.rec.buffer_use(buf, if *written { Use::Write } else { Use::Read });
                    }
                }
                // A NULL stand-in has no image: no use is declared for it (covdesc2t4).
                Bound::Image { surface, .. } if surface.is_null() => {}
                Bound::Image { surface, written, .. } => match images.iter_mut().find(|(s, _)| s.image == surface.image) {
                    Some(e) => e.1 |= *written,
                    None => images.push((*surface, *written)),
                },
                // A storage image's per-level views are written.
                Bound::Mips { surfaces, .. } => {
                    for surface in surfaces.iter().filter(|s| !s.is_null()) {
                        match images.iter_mut().find(|(s, _)| s.image == surface.image) {
                            Some(e) => e.1 = true,
                            None => images.push((*surface, true)),
                        }
                    }
                }
                // A table's entries are read; an entry's image that another binding writes is declared as a write.
                Bound::Table { entries, .. } => {
                    for (_, _, surface) in entries.iter().filter(|(_, _, s)| !s.is_null()) {
                        if !images.iter().any(|(s, _)| s.image == surface.image) {
                            images.push((*surface, false));
                        }
                    }
                }
                Bound::Sampler { .. } => {}
            }
        }
        // Two storage bindings of the same guest volume must share a
        // VkImage. A 3D binding of the home cannot alias the 2D shadow;
        // copying it back could otherwise overwrite the shader's 3D stores.
        for write in &shadow_writes {
            if writes_shadow_home(write.own.image, &images) {
                return Err(Why::named(refusal::SPEC_DIFFERS, "image_shadow_simultaneous_home_write", write.own.base));
            }
        }
        if let Some(pair) = pair_trace.as_deref_mut() {
            pair.phase("descriptor_slots");
        }
        // A bindless program: the index of each view and sampler goes in the SGPR block's bind block (and each table entry's in
        // its table block); no descriptor of the program's own set is written for them. A view already in the table is no
        // descriptor write at all. A resource that cannot have its slot refuses the dispatch by the table's name; an entry of
        // a table is the null slot with that name (the shader's refusal ring names it when a lane selects the entry).
        if bindless {
            let bind_at = tr::bind_info_offset(plan) as usize;
            // The pair rows: the slot of each sampler object once, written to every dword that takes it.
            let mut pair_slots = Vec::with_capacity(pair_samplers.len());
            for (binding, sampler, key) in &pair_samplers {
                let slot = self.gpu.slot_sampler(*sampler, *key).map_err(Why::new)?;
                if slot.binding != *binding {
                    return Err(Why::new(super::bindless::BINDING_DIFFERS));
                }
                pair_slots.push(slot.index);
            }
            for &(at_dword, s) in &pair_fills {
                block[at_dword] = pair_slots[s];
            }
            let write_of = |image: vk::Image| images.iter().any(|(s, w)| s.image == image && *w);
            let sampled = |gpu: &mut dyn CsGpu, surface: &Surface, binding: u32, words: &[u32; 8], srgb: bool, unorm: bool| {
                let (layout, purpose) = sampled_descriptor_layout(surface, write_of(surface.image));
                // The sRGB view of a force-degamma use and the UNORM view of a skip-degamma use are views of their own, so keys of their own.
                if !snapshots.is_empty() && snapshots.contains(&surface.view) {
                    return (gpu.slot_snapshot(surface.view, LAYOUT_DEPTH_READ, binding), Some(LAYOUT_DEPTH_READ));
                }
                (gpu.slot_sampled(surface.view, layout, binding, Key::tsharp(words, if unorm { purpose.unorm_of() } else if srgb { purpose.srgb_of() } else { purpose })), Some(layout))
            };
            for b in &bound {
                match b {
                    Bound::Image { res, binding, surface, written, words, runtime_word } => {
                        if let Some(pair) = pair_trace.as_deref_mut() {
                            pair.resource(*res, "image_slot");
                        }
                        // A NULL stand-in is element 0 of the array, the table's null descriptor (reads 0, stores and atomics are discarded; covdesc2t4).
                        let (slot, layout) = if surface.is_null() {
                            (Ok(super::bindless::Slot { binding: *binding, index: 0 }), None)
                        } else if *written {
                            (self.gpu.slot_storage(surface.view, *binding, Key::tsharp(words, Purpose::Storage)), Some(LAYOUT_WRITE))
                        } else {
                            sampled(&mut *self.gpu, surface, *binding, words, srgb_res[*res], unorm_res[*res])
                        };
                        let slot = slot.map_err(Why::new)?;
                        if slot.binding != *binding || (runtime_word.is_some() && slot.index == 0) {
                            return Err(Why::new(super::bindless::BINDING_DIFFERS));
                        }
                        let offset = usize::from(runtime_word.unwrap_or(0));
                        let row = bind_at + tr::BIND_INFO_DWORDS as usize * res;
                        block[row + offset] = slot.index;
                        if let Some(pair) = pair_trace.as_deref_mut() {
                            pair.image_index(*res, surface, slot.binding, *runtime_word, row,
                                &block[row..row + tr::BIND_INFO_DWORDS as usize]);
                            pair.compare_image_binding(*res, surface, slot.binding, layout, Some((row + offset, slot.index)));
                        }
                    }
                    Bound::Sampler { res, binding, sampler, words, border, compare, perf_mod, table, lod_floor } => {
                        if let Some(pair) = pair_trace.as_deref_mut() {
                            pair.resource(*res, "sampler_slot");
                        }
                        let slot = self.gpu.slot_sampler(*sampler, Key::ssharp_full(words, *compare, *border, *perf_mod, *table, *lod_floor)).map_err(Why::new)?;
                        if slot.binding != *binding {
                            return Err(Why::new(super::bindless::BINDING_DIFFERS));
                        }
                        // The comparing form's index is the bind row's second dword (`Translator::sampler_value`).
                        block[bind_at + tr::BIND_INFO_DWORDS as usize * res + usize::from(*compare)] = slot.index;
                    }
                    Bound::Table { res, binding, entries, failed, len, classed, .. } => {
                        let layout = TableLayout::of(plan, &pairs, *res);
                        let mut failed = failed.clone();
                        let known: Vec<super::bindless::TableEntry> = entries
                            .iter()
                            .map(|(k, words, surface)| {
                                let (layout, purpose) = sampled_descriptor_layout(surface, write_of(surface.image));
                                super::bindless::TableEntry { index: *k, words: *words, view: surface.view, layout, purpose: if unorm_res[*res] { purpose.unorm_of() } else if srgb_res[*res] { purpose.srgb_of() } else { purpose }, base: surface.base }
                            })
                            .collect();
                        let (indices, slot_failed) = match classed {
                            Some(by_class) => super::bindless::table_block_classed(by_class, &known, &mut |view, layout, binding, key| self.gpu.slot_sampled(view, layout, binding, key)),
                            None => super::bindless::table_block_with(*binding, &known, &mut |view, layout, binding, key| self.gpu.slot_sampled(view, layout, binding, key)),
                        };
                        layout.entries(TableExtent::read(&block, layout.bind)).write(&mut block, &indices);
                        failed.extend(slot_failed);
                        if !failed.is_empty() || *len < tr::IMAGE_TABLE_LEN {
                            if let Some(notes) = &cx.notes {
                                notes.add(super::ring::TableNote { at: *at, entries: *len, failed });
                            }
                        }
                    }
                    Bound::Buffer { res, binding, placed, back, texel: Some((view, class_word)), .. } => {
                        watch.resource(*res);
                        // A texel buffer view: the view of the V#'s range in the table (a request of a view already made is no descriptor write).
                        // A raw texel buffer has none: its bind word says so and the shader reads the range by its address.
                        // (An empty range, `range` 0: slot 0 of the array, the null descriptor: reads 0, stores are dropped.)
                        if let Some((format, range)) = view {
                            let index = if *range == 0 {
                                0
                            } else {
                                let buf = placed.buf.ok_or(Why::new(super::bindless::BINDING_DIFFERS))?;
                                let slot = watch.seal_range_call("bindless.rs::observe_texel_registration", "binding.register.allocation",
                                    "the actual texel buffer, descriptor range, format and table binding", |context| {
                                        let offset = buf.offset - *back;
                                        if let Some((batch, input)) = context {
                                            let mut evaluation = rdna::seal::Evaluation::begin(batch, || input);
                                            self.gpu.slot_texel_replay(buf.buffer, offset, *range, *format, *binding, &mut evaluation)
                                        } else {
                                            self.gpu.slot_texel(buf.buffer, offset, *range, *format, *binding)
                                        }
                                    }).map_err(Why::new)?;
                                if slot.binding != *binding {
                                    return Err(Why::new(super::bindless::BINDING_DIFFERS));
                                }
                                slot.index
                            };
                            block[bind_at + tr::BIND_INFO_DWORDS as usize * res] = index;
                        }
                        block[bind_at + tr::BIND_INFO_DWORDS as usize * res + 1] = *class_word;
                    }
                    // A storage image bound per mip level: each level's view is an element of the table's storage array, and the mip block
                    // holds their indices (`rdna::translate::mip_block_offset`: the shader's `image_store_mip` reads its level's
                    // dword). The views past the T#'s last level repeat the last (the translation clamps the level to the block).
                    // Each view's entry is keyed by the T# words of its level (the T#'s base level field set to the level), as the
                    // CPU's decode of that level's descriptor makes it. Cost: one slot lookup per level, a descriptor write once per view.
                    Bound::Mips { res, binding, surfaces, words, levels } => {
                        let at_mips = (tr::mip_block_offset(plan) + tr::MIP_VIEWS * tr::mip_slot(plan, *res)) as usize;
                        let views: Vec<vk::ImageView> = surfaces.iter().enumerate().map(|(index, surface)| {
                            if levels.contains(&(index as u32)) { surface.view } else { vk::ImageView::null() }
                        }).collect();
                        // (A NULL stand-in's levels are all the null slot, 0: covdesc2t4.)
                        let row = if surfaces.iter().all(Surface::is_null) { [0; tr::MIP_VIEWS as usize] }
                            else { mip_block_row(words, &views, *binding, &mut |view, key| self.gpu.slot_storage(view, *binding, key)).map_err(Why::new)? };
                        block[at_mips..at_mips + row.len()].copy_from_slice(&row);
                    }
                    Bound::Buffer { .. } => {}
                }
            }
            if let Some(pair) = pair_trace.as_deref_mut() {
                pair.sampler_slots(plan, &pairs, &block, &bound, &pair_fills, &pair_samplers);
            }
        }
        if let Some(pair) = pair_trace.as_deref_mut() {
            pair.phase("record_preparation");
        }
        // An image whose descriptor a shader wrote is reached with no use declared: the images written before are made visible and the
        // images a descriptor can name are put in the layout it names (`Recorder::sync_unbounded_images`), before this command's own
        // uses are declared (so the layouts it declares are the ones it ends in).
        if jobs.iter().any(|j| j.kind == super::resolve::Kind::Image) {
            if ALL_WHY {
                cx.images.observe_refill_slots(cx.io.arena, evidence.as_deref_mut().expect("run-all evidence"));
            }
            // The device picks the slot: every image a slot views has its owed cells refilled first (no rendering instance is open here: the
            // draw lane's group ends before a dispatch), or the dispatch is refused by the name of what cannot be given.
            cx.images.refill_for_slots(&mut cx.io).map_err(|n| Why::named(refusal::IMAGE_UNRESOLVED, n, at.packet))?;
            cx.io.rec.sync_unbounded_images(jobs.iter().any(Job::is_storage_image));
        }
        for (surface, write) in &images {
            cx.io.rec.image_use(surface.image, surface.image_aspect, if *write { Use::Write } else { Use::Read });
        }
        // Book the original image's copy destination before taking the
        // dispatch recording. A descriptor that also uses the original
        // already has its own requirement for the launch's image layout.
        for write in &shadow_writes {
            if !images.iter().any(|(surface, _)| surface.image == write.own.image) {
                cx.io.rec.image_use(write.own.image, write.own.image_aspect, Use::TransferDst);
            }
        }
        #[cfg(feature = "loop-watchdog")]
        if let Some((_, slot)) = watchdog {
            cx.io.rec.buffer_use(slot, Use::Write);
        }
        let mut launch_args: Option<(vk::Buffer, u64)> = None;
        let mut indirect_probe = None;
        if let (Some(mut a), Some(arg_range)) = (args, d.indirect) {
            if ordered_arguments {
                let reads: Vec<_> = bound.iter().filter_map(|binding| {
                    let Bound::Buffer { res, placed, .. } = binding else { return None };
                    let buffer = placed.buf?;
                    (plan.resources[*res].read && dispatch_seal::shares_indirect_record(Some((arg_range, a)), placed.range, buffer))
                        .then_some((placed.range, buffer))
                }).collect();
                // The record the resolver kernel reads is a GPU read of bytes: where its check is refused only because the CPU's bytes have
                // no version and the device reads an engine-owned copy, they are staged and copied into the copy on the command being
                // recorded (the lane's ring), and the record is checked once more. A lane with no uploader keeps the refusal.
                let recording = cx.io.rec.cmd();
                a = match super::resolve::ordered_indirect(cx, *at, arg_range, a, &reads) {
                    Err(refused) if super::resolve::cpu_bytes_answer(refused) => stage_after_refusal(refused, |f| self.gpu.upload_scope(recording, f), |up| {
                        super::resolve::ordered_indirect_with(cx, *at, arg_range, a, &reads, Some(up))
                    }),
                    done => done,
                }.map_err(|name| Why::at(name, arg_range.base))?;
                // The resolver kernel reads the original record as storage.
                // The ring copy is the source of the native indirect launch.
                cx.io.rec.buffer_use(a, Use::Read);
            }
            cx.io.rec.buffer_use(a, Use::Indirect);
            // The arguments are copied to the engine's indirect ring by the resolver kernel, just before this dispatch.
            let guest = d.indirect.map_or(0, |r| r.base);
            let (rb, ro, _) = if WHAT_IF { self.gpu.args_alloc_readback(12) } else { self.gpu.args_alloc(12) }
                .map_err(|n| Why::at(n, guest))?;
            let src = self.gpu.address_of(a.buffer).map_err(|n| Why::at(n, guest))?
                .checked_add(a.offset).ok_or_else(|| Why::at(super::resolve::refusal::LOAD_ADDRESS_UNPROVEN, guest))?;
            let job = super::resolve::ArgsJob {
                src,
                guest,
                form: rdna::kernels::ARGS_FORM_DISPATCH,
                count: 1,
                // A launch with a partial last group (covcomp3): the device writes the thread-dimension remainders where the module reads them
                // (`ring::CS_TAIL_DWORD`, the address patched below once the block has its place), after the registers' counts when PARTIAL_TG_EN gave some.
                flags: if thread_dims { rdna::kernels::ARGS_THREAD_DIMS } else { 0 }
                    | if regs.tail.indirect_dims { rdna::kernels::ARGS_TAIL_WORD } else { 0 },
                src_stride: 12,
                dst_stride: 12,
                index_elems: 0,
                count_src: 0,
                count_dst: 0, tail_dst: 0, empty_last: regs.tail.empty_last.iter().enumerate().fold(0, |m, (k, &e)| m | u32::from(e) << k),
                limits: self.gpu.max_group_count(),
                local,
            };
            if WHAT_IF && let (Some(range), Some(writers)) = (d.indirect,
                cx.io.rec.writer_log().and_then(|log| log.read_view(cx.unrun.what_if_replay_book())))
            {
                indirect_probe = Some(shader_probe::ArgsRequest {
                    job: jobs.len(), range, limits: job.limits, local: thread_dims.then_some(local), writers,
                });
            }
            if let Some(pair) = pair_trace.as_deref_mut() {
                pair.compare_indirect_arguments(a, &job);
            }
            jobs.push(Job::args(job, (rb, ro)));
            launch_args = Some((rb, ro));
        }
        // What the command stands on that a shader of the frame wrote is resolved on the device just before it (`resolve.rs`):
        // the kernel writes the block's words, so the block is given its place first.
        let needs_guard = cx.unrun.is_live() && cx.io.arena.visibility().is_ok()
            && jobs.iter().any(|job| job.kind != super::resolve::Kind::Args)
            && (device_ranged || analysed.unbounded_store.is_some() || bound.iter().any(|binding| {
                matches!(binding, Bound::Image { written: true, .. } | Bound::Buffer { written: true, .. } | Bound::Mips { .. })
            }));
        if needs_guard && (!bindless || run_all || d.predicated || !whole_groups || has_table
            || regs.tail.counts != [0; 3] || device_ranged || analysed.unbounded_store.is_some()
            || jobs.iter().any(|job| job.kind != super::resolve::Kind::Load)
            || temporal::HistoryPass::identify(plan).is_some())
        {
            // A legacy resolver ring has no validity result for the whole
            // operation. Leave its possible outputs protected until W can
            // supply the guarded launch and B can attach the exact ticket.
            return Err(Why::at(super::resolve::refusal::REFUSED, at.packet));
        }
        let runs = if jobs.is_empty() {
            None
        } else {
            if cx.ring == 0 {
                return Err(Why::at(refusal::RING_UNAVAILABLE, jobs[0].first_addr()));
            }
            if jobs.len() > MAX_JOBS {
                return Err(Why::at(super::resolve::refusal::TOO_MANY, jobs[0].first_addr()));
            }
            Some(cx.io.arena.device_runs().ok_or(Why::at(super::resolve::refusal::NO_RING, jobs[0].first_addr()))?)
        };
        let mut cb = cx.io.rec.cmd();
        // The legacy cell path keeps one reservation per eligible output.
        // The history transaction below also accounts for buffers and mips.
        if self.live && !run_all && !WHAT_IF && !ALL_WHY {
            let gate = [
                ("predicated", !d.predicated), ("partial_groups", whole_groups), ("indirect", launch_args.is_none()),
                ("start", start == [0; 3]), ("tail", regs.tail.counts == [0; 3]), ("empty_axis", !groups.contains(&0)),
                ("device_ranged", !device_ranged), ("unbounded_store", analysed.unbounded_store.is_none()), ("jobs", jobs.is_empty()),
            ];
            let mut outputs = bound.iter().filter(|b| matches!(b, Bound::Image { written: true, .. }
                | Bound::Mips { .. } | Bound::Buffer { written: true, .. }));
            if let Some(exit) = gate.iter().find(|g| !g.1).map(|g| g.0) {
                let count = outputs.count();
                // An array output left unreserved misses every layer's receipt downstream: name the gate.
                for b in &bound {
                    let Bound::Image { written: true, surface, words, .. } = b else { continue };
                    let layers = super::images::texture_layers(words);
                    if !surface.is_null() && super::live::array_reserve_trace(layers.1) {
                        crate::info!("NFRAME LIVE cell_reserve exit={exit} cmd={} image={:#x} layers={layers:?} outputs={}",
                            cmd_name(at.cmd()), surface.base, count);
                    }
                }
            } else {
                for output in &mut outputs {
                    if let Bound::Image { surface, words, .. } = output && !surface.is_null()
                        && super::images::view_base_level(&Tsharp::decode(words)) == 0
                    {
                        cx.images.reserve_dispatch_cell(&mut cx.io, cb, *surface, super::images::texture_layers(words));
                    }
                }
            }
        }
        if ALL_WHY {
            evidence.as_deref_mut().expect("run-all evidence").evaluated("dispatch_recording:command_buffer");
        }
        let recording = if let Some((at, scope)) = trace.seal_scope() {
            let mut evaluation = scope.compute_device_evaluation(at, epoch0, dispatch_seal::COMMAND_BUFFER);
            dispatch_seal::recording_command_buffer(&mut evaluation, &*cx.io.rec)
        } else {
            dispatch_seal::recording_command_buffer(&mut Evaluation::off(), &*cx.io.rec)
        };
        if WHAT_IF { trace.record(0, &recording); }
        recording.map_err(Why::new)?;
        let upload = if let Some((at, scope)) = trace.seal_scope() {
            let result = self.gpu.upload_replay(
                cb, &block, !jobs.is_empty(), &mut scope.compute_evaluation(at, epoch0, dispatch_seal::SGPR_WINDOW),
            );
            let mut evaluation = scope.compute_device_evaluation(at, epoch0, dispatch_seal::SGPR_UPLOAD);
            dispatch_seal::use_sgpr_upload(&mut evaluation, result)
        } else {
            dispatch_seal::upload_dispatch_sgpr(&mut Evaluation::off(), &mut *self.gpu, cb, &block, !jobs.is_empty())
        };
        if WHAT_IF { trace.record(1, &upload); }
        let (ring, ring_at) = upload.map_err(Why::new)?;
        if ALL_WHY {
            evidence.as_deref_mut().expect("run-all evidence").evaluated("dispatch_recording:sgpr_upload");
        }
        for j in jobs.iter_mut().filter(|j| j.kind != super::resolve::Kind::Args) {
            j.block = (ring, ring_at);
        }
        // The partial-group push word of an indirect launch (covcomp3): the counts and where they apply, or where the device wrote them.
        let indirect_word = indirect_tail_word(&regs.tail);
        if regs.tail.indirect_dims && let Some(args) = jobs.iter_mut().find(|j| j.kind == super::resolve::Kind::Args).and_then(|j| j.args.as_mut()) {
            // The dword of the command's SGPR block the module reads (`ring::CS_TAIL_DWORD`): written by the arguments job, never read by the CPU.
            args.tail_dst = self.gpu.address_of(ring).map_err(Why::new)? + ring_at + 4 * u64::from(rc::CS_TAIL_DWORD);
        }
        let launch = match launch_args {
            Some((buffer, offset)) => Launch::Indirect { buffer, offset, word: indirect_word },
            // A partial last group (`whole_launch`): the module masks the invocations past its counts and the last groups carry them.
            None if regs.tail.counts != [0; 3] && !count.contains(&0) => Launch::Tail { start, count, partial: regs.tail.counts },
            None if start != [0, 0, 0] => Launch::Base { start, count },
            None => Launch::Direct(groups),
        };
        if let Some(pair) = pair_trace.as_deref_mut() {
            pair.launch(launch);
        }
        let guarded = if needs_guard {
            let Launch::Direct(groups) = launch else { return Err(Why::new("lookup_launch_unproved")) };
            let resolve_at = cx.io.rec.write_claims().and_then(|claims| claims.operation(*at, 0)).map_err(Why::new)?;
            let consumer = cx.io.rec.write_claims().and_then(|claims| claims.operation(*at, 1)).map_err(Why::new)?;
            let inputs = jobs.iter().map(|job| super::resolve::guarded_scalar_input(cx, job, resolve_at))
                .collect::<Result<Vec<_>, _>>().map_err(Why::new)?;
            Some(self.gpu.guard_dispatch_bindings(&mut cx.io, cb, resolve_at, consumer, groups,
                &inputs, &jobs, runs.as_ref().ok_or(Why::new("lookup_input_unproven"))?, cx.ring).map_err(Why::new)?)
        } else { None };
        let (mut probe_ticket, probe_shader, shader_gap, resolver_output_gap) = if WHAT_IF && run_all
            && (indirect_probe.is_some() || has_table || !device_probe_requests.is_empty()) && let Some(scope) = trace.scope()
        {
            // Extents come from the command's bound block. Lookup sites
            // come from the exact instrumented module selected below.
            let lookups: Vec<_> = plan.resources.iter().enumerate()
                .filter(|(_, resource)| bindless && resource.kind == ResKind::ImageTable)
                .map(|(table, _)| {
                    let layout = TableLayout::of(plan, &pairs, table);
                    let entries = TableExtent::read(&block, layout.bind).len;
                    shader_probe::Lookup { table, entries }
                }).collect();
            let shader = if has_table && !bindless {
                Err("table_probe_layout_unavailable")
            } else if has_table {
                scope.shader_probe.shader(prog.object.shader, || {
                    let insts = Self::decode_program(cx.io.arena, program, code_base)?;
                    cx.shaders.what_if_table_shader(&id, prog.object.shader, &insts)
                })
            } else {
                Err("table_probe_no_shader_lookup")
            };
            let shader = shader.and_then(|shader| {
                if shader.sites.is_empty() { Err("table_probe_shader_sites_unavailable") } else { Ok(shader) }
            });
            let selection = shader.as_ref().map(|shader| (shader.sites.as_ref(), shader.seal)).map_err(|&name| name);
            let want_outputs = indirect_probe.is_some() || !device_probe_requests.is_empty()
                || probe_requests.iter().any(|request| request.resolver_job.is_some());
            let prepared = if selection.is_err() && probe_requests.is_empty() && !want_outputs {
                Err(selection.err().expect("failed probe selection"))
            } else {
                scope.shader_probe.begin(*at, cb, probe_requests, &block, cx.io.rec.write_epoch(), &lookups,
                device_probe_requests, indirect_probe, launch.into(), selection)
            };
            match prepared {
                Ok(ticket) => (Some(ticket), shader.clone().ok(), if has_table { shader.err() } else { None }, None),
                Err(name) => {
                    for check in [ShadowCheck::TableAddress, ShadowCheck::TableWords, ShadowCheck::TableSelection] {
                        scope.check(*at, check.rule(), 0, ShadowOutcome::Unresolved(name), None);
                    }
                    (None, None, if has_table { shader.err().or(Some(name)) } else { None }, want_outputs.then_some(name))
                }
            }
        } else { (None, None, None, None) };
        let probe_outputs = probe_ticket.as_ref().map_or_else(Vec::new, shader_probe::Ticket::resolver_outputs);
        let mut resolver_launches = 0;
        if let Some(runs) = &runs && guarded.is_none() {
            let uses = cx.unrun.records_uses();
            let picture_limit = if P::ENABLED && uses && jobs.iter().any(|job| job.kind == super::resolve::Kind::Image) {
                cx.io.rec.picture_resolve_jobs()
            } else {
                None
            };
            if P::ENABLED && picture_limit.is_some() {
                let limit = picture_limit.expect("selected picture job budget");
                cx.images.note_prt_resolver_reads();
                let ring = cx.ring;
                let mut first = 0;
                super::resolve::record_picture_batches::<W>(cx.io.rec, limit, &jobs, epoch0, cx.images, |cb, chunk, stamp, picture_ring, mut evidence| {
                    if WHAT_IF && run_all && let Some(scope) = trace.scope() {
                        let end = first + chunk.len();
                        let outputs: Vec<_> = probe_outputs.iter().filter(|&&(i, _)| (first..end).contains(&i))
                            .map(|&(i, addr)| (i - first, addr)).collect();
                        first = end;
                        let ordinal = resolver_launches;
                        let emitter = shader_probe::Emitter::ComputeResolver;
                        let (recorded, publication) = scope.shader_probe.record_resolver(cb, *at, &mut resolver_launches, emitter, |marker| {
                            if let Some(marker) = marker {
                                self.gpu.resolve_table_probe(cb, chunk, stamp, at.seq as u32, at.queue, ring, runs, uses,
                                    Some(picture_ring), &outputs, marker, evidence.take())
                            } else {
                                self.gpu.resolve_pictures(cb, chunk, stamp, at.seq as u32, at.queue, ring, runs, picture_ring, evidence.take())
                                    .map(|recorded| (recorded, None))
                            }
                        })?;
                        if let (true, Some(ticket), Some(publication)) = (recorded, &mut probe_ticket, publication) {
                            ticket.resolver_recorded(ordinal, &outputs, publication);
                        }
                        if recorded && chunk.iter().any(|job| job.kind == super::resolve::Kind::Image)
                            && let Some(reason) = resolver_output_gap
                        {
                            scope.shader_probe.resolver_output_unavailable(*at, ordinal, emitter, reason);
                        }
                        return Ok(recorded);
                    }
                    self.gpu.resolve_pictures(cb, chunk, stamp, at.seq as u32, at.queue, ring, runs, picture_ring, evidence)
                }).map_err(Why::new)?;
                cb = cx.io.rec.cmd();
            } else {
                let stamp = super::resolve::Stamp { recording: cx.io.rec.recording(), start: epoch0, now: cx.io.rec.write_epoch() };
                if WHAT_IF && run_all
                    && (!probe_outputs.is_empty() || resolver_output_gap.is_some()
                        || !self.gpu.resolve_joins(cb, stamp, jobs.len(), cx.ring, runs, uses))
                    && let Some(scope) = trace.scope()
                {
                    let ordinal = resolver_launches;
                    let emitter = shader_probe::Emitter::ComputeResolver;
                    let (recorded, publication) = scope.shader_probe.record_resolver(cb, *at, &mut resolver_launches, emitter, |marker| {
                        if let Some(marker) = marker {
                            self.gpu.resolve_table_probe(cb, &jobs, stamp, at.seq as u32, at.queue, cx.ring, runs, uses, None, &probe_outputs, marker, None)
                        } else {
                            self.gpu.resolve(cb, &jobs, stamp, at.seq as u32, at.queue, cx.ring, runs, uses).map(|recorded| (recorded, None))
                        }
                    }).map_err(Why::new)?;
                    if let (true, Some(ticket), Some(publication)) = (recorded, &mut probe_ticket, publication) {
                        ticket.resolver_recorded(ordinal, &probe_outputs, publication);
                    }
                    if let Some(reason) = resolver_output_gap {
                        scope.shader_probe.resolver_output_unavailable(*at, ordinal, emitter, reason);
                    } else if !recorded && !probe_outputs.is_empty() {
                        scope.shader_probe.resolver_output_unavailable(*at, ordinal, emitter, "table_probe_resolver_batch_joined_without_outputs");
                    }
                } else {
                    self.gpu.resolve(cb, &jobs, stamp, at.seq as u32, at.queue, cx.ring, runs, uses).map_err(Why::new)?;
                }
            }
            // Memory no range names was read by address: a later write waits for it.
            cx.io.rec.read_unbounded();
            if uses {
                if WHAT_IF {
                    use crate::hle::libs::agc_cmd::op;
                    let opcode = if d.groups.is_none() { op::DISPATCH_INDIRECT } else { op::DISPATCH_DIRECT };
                    super::resolve::note_writer_prefix(cx, at, opcode, evidence.as_deref());
                }
                super::resolve::note_proofs::<ALL_WHY>(cx, at, &jobs, evidence.as_deref());
            }
        }
        // The fixed layout (`bindless`) has no descriptor of the program's own: the SGPR block is read by its device address (push
        // constants, below) and every other resource is a bindless element or read by address.
        let mut descs = if bindless { Vec::new() } else { vec![Desc::Uniform { binding: slots.sgpr, buffer: ring, offset: ring_at, range: block.len() as u64 * 4 }] };
        let mut storage_windows = storage_windows.into_iter();
        for b in &bound {
            descs.push(match b {
                // Read by address: no descriptor.
                Bound::Buffer { .. } if addressed => continue,
                // A texel buffer view is an element of the bindless table.
                Bound::Buffer { texel: Some(_), .. } => continue,
                Bound::Buffer { res, binding, placed, .. } => {
                    let desc = Desc::Storage {
                        binding: *binding,
                        buffer: placed.buf.map_or(vk::Buffer::null(), |b| b.buffer),
                        offset: placed.offset,
                        range: if placed.buf.is_some() { placed.vk_range } else { vk::WHOLE_SIZE },
                    };
                    if watch.enabled() {
                        watch.resource(*res);
                        storage_windows.next().expect("visit for each storage binding in resource order")
                            .adopt(Ok(desc)).map_err(Why::new)?
                    } else {
                        desc
                    }
                }
                // Their indices are in the SGPR block.
                Bound::Image { .. } | Bound::Sampler { .. } | Bound::Table { .. } if bindless => continue,
                Bound::Table { .. } => continue,
                Bound::Image { res, binding, surface, written, .. } => {
                    let write = images.iter().any(|(s, w)| s.image == surface.image && *w);
                    if *written {
                        Desc::StorageImage { binding: *binding, view: surface.view }
                    } else {
                        let (layout, _) = sampled_descriptor_layout(surface, write);
                        if let Some(pair) = pair_trace.as_deref_mut() {
                            pair.compare_image_binding(*res, surface, *binding, Some(layout), None);
                        }
                        Desc::Sampled { binding: *binding, view: surface.view, layout }
                    }
                }
                // Their indices are in the SGPR block's mip block.
                Bound::Mips { .. } if bindless => continue,
                Bound::Mips { binding, surfaces, .. } => {
                    // The views past the T#'s last level repeat the last (`BindingKind::StorageImageMips`).
                    let mut views = [vk::ImageView::null(); tr::MIP_VIEWS as usize];
                    for (k, view) in views.iter_mut().enumerate() {
                        *view = surfaces[k.min(surfaces.len() - 1)].view;
                    }
                    Desc::StorageMips { binding: *binding, views }
                }
                Bound::Sampler { res, binding, sampler, compare, .. } => {
                    if *compare && let Some(pair) = pair_trace.as_deref_mut() {
                        pair.compare_sampler_descriptor(*res, *binding, *sampler);
                    }
                    Desc::Sampler { binding: *binding, sampler: *sampler }
                }
            });
        }
        #[cfg(feature = "loop-watchdog")]
        if let Some((binding, slot)) = watchdog {
            descs.push(Desc::Storage { binding, buffer: slot.buffer, offset: slot.offset, range: slot.len });
        }
        let direct = launch_args.is_none();
        if bindless {
            if !descs.is_empty() {
                return Err(Why::new("layout_fixed_descriptor"));
            }
            let recording = cx.io.rec.recording();
            self.gpu.bind_table(cb, &prog.object, recording);
            let block_at = self.gpu.address_of(ring).map_err(Why::new)? + ring_at;
            // The command's gate block (`ring::Gates`): the refusal sites of the program name a refusal once, not once for each lane.
            let gate = if cx.ring != 0 { cx.gates.take(1) } else { 0 };
            self.gpu.push_fixed(cb, &prog.object, at.seq as u32, at.queue, cx.ring, gate, block_at);
        }
        let object = if WHAT_IF && let (Some(shader), Some(ticket)) = (probe_shader.as_ref(), probe_ticket.as_ref()) {
            self.gpu.push_table_probe(cb, &prog.object, ticket.address());
            ComputeObject { shader: shader.shader, ..prog.object }
        } else {
            prog.object
        };
        if let Some(pair) = pair_trace.as_deref_mut() {
            pair.phase("record_launch");
            pair.compare_recording(cb, cx.io.rec.recording());
        }
        if pin_image_inputs && (!image_inputs.is_empty() || bound.iter().any(|binding| matches!(binding,
            Bound::Buffer { res, placed, .. } if placed.range.len != 0 && plan.resources[*res].read)
            || matches!(binding, Bound::Table { entries, .. } if !entries.is_empty())))
        {
            let consumer = cx.io.rec.write_claims().and_then(|claims| claims.operation(*at, 0)).map_err(Why::new)?;
            for (res, (surface, span)) in &mut image_inputs {
                if let Some(selected) = bound.iter().find_map(|binding| match binding {
                    Bound::Image { res: index, surface, .. } if *index == *res => Some(*surface),
                    _ => None,
                }) {
                    *surface = selected;
                    span.base = selected.base;
                }
            }
            for binding in &bound {
                let Bound::Table { res, entries, .. } = binding else { continue };
                for &(_, words, surface) in entries {
                    if surface.is_null() || super::images::is_null_stand_in(surface.base) { continue; }
                    let (lo, hi) = super::images::view_range(&Tsharp::decode(&words));
                    let (first, count) = super::images::texture_layers(&words);
                    image_inputs.push((*res, (surface, super::issue::seam::Span { base: surface.base, lo, hi, first, count })));
                }
            }
            let mut expected = Vec::new();
            if let Some(evidence) = self.dispatch_evidence.as_deref() {
                for &(res, (surface, span)) in &image_inputs {
                    expected.push(evidence.previous_image(consumer, res as u32, surface, span).map_err(Why::new)?);
                }
            }
            if !image_inputs.is_empty() {
                let selected = image_inputs.iter().enumerate().map(|(index, &(res, (surface, span)))| {
                    let zero_proof = zero_comparison_input.as_ref().and_then(|((source, source_span), ids)| {
                        (surface.image == source.image && surface.format == source.format
                            && surface.aspect == source.aspect && span == *source_span).then_some(ids.as_slice())
                    });
                    let previous = expected.get(index).and_then(Option::as_deref);
                    super::resolve::ImageInput {
                        surface, span, depth_compare: compare::is_depth_read(res, surface, active_compare_pairs),
                        expected: previous.or(zero_proof),
                    }
                });
                if let Some(((source, span), ids)) = zero_comparison_input.as_ref() {
                    if !image_inputs.iter().any(|(_, (bound, range))| {
                        bound.image == source.image && bound.format == source.format
                            && bound.aspect == source.aspect && range == span
                    }) {
                        return Err(Why::new("compute_comparison_input_changed"));
                    }
                    let pin = super::resolve::pin_selected_images_applying(cx.io.arena, &mut *cx.images, consumer,
                        std::iter::once(super::resolve::ImageInput { surface: *source, span: *span,
                            depth_compare: false, expected: Some(ids.as_slice()) }),
                        Some(&mut |images: &mut dyn super::issue::seam::ImageStore| images.map_work(&mut cx.io))).map_err(Why::new)?;
                    if !pin.zero || pin.versions != *ids {
                        return Err(Why::new("compute_comparison_input_changed"));
                    }
                }
                if carry {
                    // G487: a region whose pin fails by a name of a missing proof runs on the engine's contents and is counted unproven
                    // (a taint reason of this command); the next region still pins. Any other name refuses as before.
                    let unrun = &mut cx.unrun;
                    super::resolve::pin_selected_images_carrying(cx.io.arena, &mut *cx.images, consumer, selected,
                        Some(&mut |images: &mut dyn super::issue::seam::ImageStore| images.map_work(&mut cx.io)),
                        &mut |region: super::resource::Region, why: &'static str| unrun.taint_note(why, region.bytes.base, &[]))
                        .map_err(Why::new)?;
                } else {
                    super::resolve::pin_selected_images_applying(cx.io.arena, &mut *cx.images, consumer, selected,
                        Some(&mut |images: &mut dyn super::issue::seam::ImageStore| images.map_work(&mut cx.io))).map_err(Why::new)?;
                }
            }
            for binding in &bound {
                let Bound::Buffer { res, placed, .. } = binding else { continue };
                let Some(buffer) = placed.buf else { continue };
                if let Some((_, operation, proof, clips)) = append_inputs.iter().find(|(index, ..)| index == res) {
                    if *operation != consumer { return Err(Why::new("write_recording_changed")); }
                    match proof.pin(cx, consumer, placed.range, buffer, clips) {
                        Ok(()) => {}
                        Err(why) if carry && super::resolve::carries(why) => cx.unrun.taint_note(why, placed.range.base, &[]),
                        Err(why) => return Err(Why::at(why, placed.range.base)),
                    }
                    continue;
                }
                if !plan.resources[*res].read || placed.range.len == 0 || (ordered_arguments
                    && dispatch_seal::shares_indirect_record(d.indirect.zip(args), placed.range, buffer))
                {
                    continue;
                }
                let clips = buffer_descriptors[*res].and_then(|v| {
                    let limit = fixed_buffer_span(v, placed.range)?;
                    let reads = analysed.buffer_accesses[*res].reads.as_ref().filter(|reads| !reads.is_empty())?;
                    super::ranges::fixed_buffer_clips(limit, reads.iter().map(|&(offset, len)| (offset, len, false)))
                });
                let all = [(placed.range, false)];
                for &(bytes, _) in clips.as_deref().unwrap_or(&all) {
                    let device = super::ranges::command_buffer_clip(placed.range, buffer, bytes)
                        .ok_or_else(|| Why::at("resource_missing_backing", bytes.base))?;
                    // A read refused only because the CPU's bytes have no version, over an engine-owned copy, is staged and copied
                    // into the copy on this command buffer (outside any rendering instance: a dispatch has none) and pinned once more.
                    match super::resolve::pin_buffer_input(cx.io.arena, &*cx.images, consumer, bytes, device) {
                        Ok(()) => {}
                        Err(refused) => match stage_after_refusal(refused, |f| self.gpu.upload_scope(cb, f), |up| {
                            super::resolve::pin_buffer_input_with(cx.io.arena, &mut *cx.images, &mut *cx.io.rec, up, consumer, bytes, device)
                        }) {
                            Ok(()) => {}
                            // G487: the read runs on the buffer as it is (no version retained, no edge) and is counted unproven.
                            Err(why) if carry && super::resolve::carries(why) => cx.unrun.taint_note(why, bytes.base, &[]),
                            Err(why) => return Err(Why::at(why, bytes.base)),
                        },
                    }
                }
            }
            if cx.io.rec.write_claims().and_then(|claims| claims.operation(*at, 0)) != Ok(consumer)
            {
                return Err(Why::new("write_recording_changed"));
            }
        }
        let whole_volume = analysed.volume.as_ref().is_some_and(|proof| {
            !cx.unrun.tainted_now() && !device_ranged && !run_all && !WHAT_IF && !ALL_WHY && !d.predicated && jobs.is_empty()
                && d.indirect.is_none() && regs.tail.counts == [0; 3] && analysed.unbounded_store.is_none()
                && [REG_PGM_LO, REG_PGM_LO + 1, REG_RSRC1, REG_RSRC2, REG_NUM_THREAD_X,
                    REG_NUM_THREAD_X + 1, REG_NUM_THREAD_X + 2].into_iter().all(|r| regs.proven(Space::Sh, r))
                && (d.initiator & INITIATOR_FORCE_START_AT_000 != 0
                    || (0..3).all(|axis| regs.proven(Space::Sh, REG_START_X + axis)))
                && (0..user_sgprs).all(|k| regs.proven(Space::Sh, REG_USER_DATA + k))
                && proof.covers(launch, local, whole_groups, &block, &bound, plan)
        });
        let mut ordered_temporal = None;
        // (G487: a live command that ran with an unproven input publishes its writes like any command that ran: its readers find a version.)
        let dispatch_writes = if cx.unrun.is_live() && !run_all && (!cx.unrun.tainted_now() || cx.unrun.publishes_tainted())
            && !device_ranged && analysed.unbounded_store.is_none()
            && (guarded.is_some() || jobs.iter().all(|job| job.kind == super::resolve::Kind::Args))
            && bound.iter().any(|b| matches!(b, Bound::Buffer { written: true, .. }
                | Bound::Image { written: true, .. } | Bound::Mips { .. }))
            && cx.io.arena.visibility().is_ok()
            && !matches!(launch, Launch::Direct(count) | Launch::Base { count, .. } | Launch::Tail { count, .. } if count.contains(&0))
        {
            let mut outputs = bound.iter().filter_map(|binding| match binding {
                Bound::Buffer { written: true, res, placed, .. } if placed.buf.is_some() => Some(*res),
                _ => None,
            });
            let op = cx.io.rec.write_claims().and_then(|claims| claims.operation(*at, 0)).map_err(Why::new)?;
            #[cfg(test)]
            {
                use super::resource::fixtures::joined::proof::{Event, collecting, observe};
                if collecting() {
                    for binding in &bound {
                        let Bound::Buffer { res, placed, written: true, .. } = binding else { continue };
                        let Some(buffer) = placed.buf else { continue };
                        let region = super::resource::Region { resource: super::resource::Resource::Buffer(buffer),
                            bytes: placed.range, rect: None, z: None, samples: None };
                        if let Ok(backing) = super::resolve::resident_runs(cx.io.arena, cx.images, region) {
                            observe(|| Event::BufferBinding { at: *at, program, output: *res as u32, bytes: placed.range, backing });
                        }
                    }
                }
            }
            if let Some(chain) = self.temporal_chain.as_deref()
                && let Some(dispatch) = chain.lock().begin(cx, plan, &bound, op, self.picture).map_err(Why::new)?
            {
                ordered_temporal = Some((chain, dispatch));
            }
            let only_output = outputs.next().filter(|&res| !plan.resources[res].read && outputs.next().is_none());
            let mut exact = scalar_fill.zip(analysed.immediate_dword).map(|(fill, (index, _))| (index, ExactBufferWrite::Fill(fill)));
            if exact.is_none() && direct && whole_groups && let Some(index) = only_output {
                if let Ok(shape) = &analysed.fill {
                    exact = super::fillproof::dispatch_fill(shape, &user, prog.rsrc2, groups, local, whole_groups)
                        .ok().map(|fill| (index, ExactBufferWrite::Fill(fill)));
                }
                if exact.is_none() && let Ok(shape) = &analysed.copy {
                    let carried = LiveWordLog::default();
                    let guest = Guest { arena: cx.io.arena, stale: &self.stale, unrun: cx.unrun.book(),
                        blanket: true, log: None, sub: cx.io.arena.submission(at.queue, at.submit),
                        lax: live_word_log(&cx.unrun, &carried), watch: () };
                    let copy = super::copyproof::dispatch_copy(shape, &user, prog.rsrc2, groups, local, whole_groups,
                        &|addr| guest.word(addr).map_err(|why| why.verdict));
                    let carried = carried.into_inner();
                    let proved = carried.is_empty();
                    note_carried(&mut cx.unrun, false, carried, &[]);
                    if proved && let Ok(copy) = copy {
                        let source = bound.iter().find_map(|binding| match binding {
                            Bound::Buffer { res, placed, .. } if plan.resources[*res].read => placed.buf.and_then(|buf| {
                                super::ranges::command_buffer_clip(placed.range, buf, copy.src)
                            }),
                            _ => None,
                        });
                        let pinned = source.map(|buffer| match super::resolve::pin_copy_source(cx, op, copy.src, buffer) {
                            Ok(origin) => Ok(origin),
                            Err(refused) => stage_after_refusal(refused, |f| self.gpu.upload_scope(cb, f), |up| {
                                super::resolve::pin_copy_source_with(cx, Some(up), op, copy.src, buffer)
                            }),
                        });
                        if let Some(Ok(origin)) = pinned {
                            exact = Some((index, ExactBufferWrite::Copy { destination: copy.dst, source: origin }));
                        }
                    }
                }
            }
            let proof = guarded.as_ref().map_or(super::resource::BindingProof::Prepared(op), |guard| guard.proof.clone());
            // Deferred scalar loads have no proved CPU words in this block.
            let scalar_block = (jobs.is_empty() && !run_all).then_some(block.as_slice());
            Some(DispatchWrites::prepare(cx, *at, cb, &bound, &shadow_writes, exact, volume_cell, &analysed, &ovw, wave64, scalar_block,
                whole_volume, !direct, &buffer_descriptors, self.dispatch_evidence.as_deref(), proof).map_err(Why::new)?)
        } else {
            None
        };
        let lookup = guarded.as_ref().and_then(|guard| match &guard.proof {
            super::resource::BindingProof::Dynamic(ticket) => Some((guard.storage.clone(), ticket.clone())),
            _ => None,
        });
        let recorded = if let Some(guard) = guarded {
            if !descs.is_empty() || dispatch_writes.is_none() {
                Err("lookup_binding_layout_unproved")
            } else {
                self.gpu.dispatch_guarded(cb, &object, guard)
            }
        } else if let Some((at, scope)) = trace.seal_scope() {
            let mut evaluation = scope.compute_device_evaluation(at, epoch0, dispatch_seal::RECORD_LAUNCH);
            dispatch_seal::record_dispatch_launch(&mut evaluation, &mut *self.gpu, cb, &object, &descs, launch)
        } else {
            dispatch_seal::record_dispatch_launch(&mut Evaluation::off(), &mut *self.gpu, cb, &object, &descs, launch)
        };
        if recorded.is_ok() {
            super::gputime::note_program(cb, program);
        }
        if WHAT_IF {
            trace.record(2, &recorded);
            if let Some(scope) = trace.scope() && let Some(selected) = scope.translation_compute.as_mut() {
                if let (Some(shader), Some(_)) = (probe_shader.as_ref(), probe_ticket.as_ref()) {
                    selected.shader = shader.shader;
                    selected.substitute = Some("table_probe_shader");
                } else if empty_table_substitute {
                    selected.substitute = Some("image_table_empty");
                }
            }
        }
        // Record write-back after the launch and before publishing any store.
        let recorded = recorded.and_then(|()| {
            for write in &shadow_writes {
                write.record(cx.io.rec, cb)?;
            }
            Ok(())
        });
        if let Err(why) = recorded {
            if let Some(writes) = dispatch_writes {
                let claims = cx.io.rec.write_claims().map_err(Why::new)?;
                for (claim, ..) in writes.claims { let _ = claims.cancel(claim); }
            }
            return Err(Why::new(why));
        }
        #[cfg(test)]
        super::resource::fixtures::joined::proof::observe(|| {
            super::resource::fixtures::joined::proof::Event::Issued { at: *at, program }
        });
        if let Some(pair) = pair_trace.as_deref_mut() {
            pair.recorded();
        }
        if C::ENABLED && !ALL_WHY && !WHAT_IF && let Some(selected) = key_use {
            selected.recorded = true;
        }
        if WHAT_IF && let Some(scope) = trace.scope() {
            if let Some(selected) = scope.translation_compute.take() {
                let substitute = selected.substitute.or_else(|| cx.unrun.tainted_now().then_some("compute_resource_substitute"));
                allwhy::what_if::translation_seal::admitted_compute(scope, *at, cx.shaders, &selected.id,
                    selected.form(), substitute, selected.shader);
            }
            if let Some(reason) = shader_gap {
                scope.shader_probe.queue_unavailable(*at, resolver_launches, tr::Stage::Compute, launch.into(), reason);
            }
            if let Some(ticket) = probe_ticket {
                scope.shader_probe.queue_compute(ticket, resolver_launches);
            }
        }
        if ALL_WHY {
            evidence.as_deref_mut().expect("run-all evidence").evaluated("dispatch_recording:descriptor_and_launch_record");
        }
        // A store through a descriptor the device decoded: the dispatch may have written any byte of the arena. The next use of
        // anything waits for it (one global barrier), the CPU view of the arena is stale everywhere (`--run-all`: an unknown
        // writer, as before), and no fill proof holds.
        if device_ranged {
            cx.io.rec.write_unbounded(!run_all);
            cx.unrun.device_ranged(refusal::DESC_GPU_WRITTEN_STORE);
        }
        // Recorded: only now do the images it writes count as written, level by level (the storage view's level). Every
        // image it read had its contents proven above, so what it wrote rests on proven contents all the way down.
        let clean = !cx.unrun.tainted_now() && !device_ranged;
        if ALL_WHY {
            let evidence = evidence.as_deref_mut().expect("run-all evidence");
            if evidence.observe_table_slots && bindless && clean && jobs.is_empty() {
                use super::issue::allwhy::what_if::wifrange::{selection, table_probe};
                for b in &bound {
                    let Bound::Table { res, .. } = b else { continue };
                    let layout = TableLayout::of(plan, &pairs, *res);
                    let extent = TableExtent::read(&block, layout.bind);
                    let row = layout.entries(extent);
                    let mut domain = selection::Domain::default();
                    for index in 0..extent.len {
                        domain.known(block[row.at(index)]);
                    }
                    evidence.table_slot_domains.push((*res, domain.outcome()));
                    if evidence.table_probe.is_some() { continue; }
                    let Some(table_spec) = slots.res.iter().find(|slot| slot.res as usize == *res).map(|slot| slot.spec) else { continue };
                    evidence.table_probe = Some(if !evidence.want_table_probe {
                        Err("probe_table_frame_budget")
                    } else if !whole_groups || !direct || (0..user_sgprs).any(|i| !regs.proven(Space::Sh, REG_USER_DATA + i)) {
                        Err("probe_table_launch_or_sgprs_unproved")
                    } else {
                        table_probe::Job::capture(cx.io.arena, code_base, program, plan, [prog.rsrc1, prog.rsrc2],
                            wave64, local, groups, &block, table_spec)
                    });
                }
            }
        }
        // ALIAS-07c-image: a program proved to store one constant word in every texel of the 2D image its T# names, launched over exactly that
        // image, over an image that is the HTILE words of a depth partner: the word is armed for the writes reported next (`images/alias/psword.rs`,
        // the route of a colour draw's constant export). A refusal is counted by its `image_fill_*` name. Cost: nothing for an image with no depth
        // partner (one `is_empty` check of the overlap map); otherwise a few comparisons.
        let mut image_word_armed = false;
        if clean {
            for b in &bound {
                let Bound::Image { written: true, words, surface, .. } = b else { continue };
                if !cx.images.image_word_partner(surface.base) {
                    continue;
                }
                let proved = match &analysed.image_fill {
                    Ok(shape) if direct => super::fillproof_image::dispatch_image_fill(shape, &user, prog.rsrc2, groups, local, whole_groups)
                        .and_then(|f| {
                            let t = usize::from(shape.tsharp);
                            if user.get(t..t + 8) == Some(&words[..8]) { Ok(f) } else { Err(super::fillproof_image::why::STORE_DESC) }
                        }),
                    Ok(_) => Err(super::fillproof_image::why::LAUNCH),
                    Err(why) => Err(*why),
                };
                match proved {
                    Ok(f) => {
                        cx.images.arm_image_word(surface.base, f.word);
                        image_word_armed = true;
                    }
                    Err(why) => cx.images.image_fill_refused(why),
                }
            }
        }
        let group_rectangles = !analysed.group_stores.is_empty() && direct && clean && !run_all
            && regs.tail.counts == [0; 3]
            && (d.initiator & INITIATOR_FORCE_START_AT_000 != 0
                || (0..3).all(|axis| regs.proven(Space::Sh, REG_START_X + axis)));
        for b in &bound {
            if let Bound::Image { res, written: true, words, surface, .. } = b && !surface.is_null() {
                if let Some(write) = dispatch_image_write_back(*surface, &shadow_writes) {
                    let level = write.level();
                    cx.images.mark_written_cover(write.own.base, level, level, (0, 1), super::images::Must::Nothing);
                    continue;
                }
                let t = Tsharp::decode(words);
                let (level, layers) = (super::images::view_base_level(&t), super::images::texture_layers(words));
                // The level and layers are recorded as touched; the texels the stores are proven to overwrite (`storeproof.rs`,
                // for a direct launch of whole groups) are the ones the write proves.
                let rects = if direct && clean {
                    analysed.stores.get(*res).and_then(|s| s.as_ref().ok())
                        .map(|shapes| super::storeproof::dispatch_rects(shapes, &user, groups, local, whole_groups, layers))
                        .unwrap_or_default()
                } else { Vec::new() };
                let checked_volume = volume_cell.filter(|&(index, cell)|
                    index == *res && clean && jobs.is_empty() && cell.matches(*surface));
                if let Some((_, cell)) = checked_volume {
                    cx.images.mark_dispatch_volume(&mut cx.io, cb, *surface);
                    cell.done(&mut *cx.images);
                } else if whole_volume && level == 0 && layers == (0, 1) && t.ty == 10 {
                    cx.images.mark_dispatch_volume(&mut cx.io, cb, *surface);
                } else if self.live && direct && clean && !whole_volume && level == 0
                    && !run_all && !WHAT_IF && !ALL_WHY && !d.predicated && !device_ranged
                    && !(group_rectangles && layers.1 == 1 && t.ty == 9)
                    && !rects.iter().any(|r| r.1 == 0)
                {
                    cx.images.mark_dispatch_update(&mut cx.io, cb, *surface, layers);
                } else {
                    let cover = if whole_volume { super::images::Must::Whole } else { super::images::Must::Nothing };
                    cx.images.mark_written_cover(surface.base, level, level, layers, cover);
                }
                // T# TYPE 9 is a plain 2D view. Each group writes one whole texel of its base level.
                if group_rectangles && layers.1 == 1 && t.ty == 9 {
                    for &(_, shape) in analysed.group_stores.iter().filter(|(i, _)| i == res) {
                        if let Some(rect) = shape.rect(groups, local, wave64, whole_groups) {
                            cx.images.mark_dispatch_rect(&mut cx.io, cb, *surface, level, layers.0, layers, rect);
                        }
                    }
                }
                if direct && clean {
                    // A plain storage view is the base level. No mip write travels through it.
                    for (layer, _, rect) in rects.into_iter().filter(|r| r.1 == 0) {
                        cx.images.mark_dispatch_rect(&mut cx.io, cb, *surface, level, layer, layers, rect);
                    }
                    let store_res = analysed.texel_free.get(*res).and_then(Option::as_ref).unwrap_or(&plan.resources[*res]);
                    overwrite::done_with(&mut *cx.images, store_res, analysed.stores.get(*res), surface.base, level, words, 0, &ovw, *res, Some(&mut *trace));
                }
            }
            if let Bound::Mips { res, words, surfaces, levels, .. } = b && !surfaces[0].is_null() {
                // The levels the stores are proven to name that the T# has (a level past its last is not written: the
                // translation guards each mip store by it). The texels of them the stores overwrite are the rectangles
                // `storeproof.rs` proves for a direct launch of whole groups, at the level each store names.
                let t = Tsharp::decode(words);
                let layers = super::images::texture_layers(words);
                let mut has_shadow_write = false;
                for (relative, mip) in dispatch_seal::storage_mip_levels(&t, levels) {
                    let surface = surfaces[relative as usize];
                    if let Some(write) = dispatch_image_write_back(surface, &shadow_writes) {
                        let level = write.level();
                        cx.images.mark_written_cover(write.own.base, level, level, (0, 1), super::images::Must::Nothing);
                        has_shadow_write = true;
                    } else {
                        cx.images.mark_written_cover(surface.base, mip, mip, layers, super::images::Must::Nothing);
                    }
                }
                if direct && clean && !has_shadow_write {
                    if let Some(Ok(shapes)) = analysed.stores.get(*res) {
                        for (layer, level, rect) in super::storeproof::dispatch_rects(shapes, &user, groups, local, whole_groups, layers) {
                            if t.base_level + level <= t.last_level && levels.contains(&level) {
                                cx.images.mark_written_cover(surfaces[0].base, t.base_level + level, t.base_level + level, (layer, 1), super::images::Must::Rect { rect, extent: (0, 0) });
                            }
                        }
                    }
                    for (level, mip) in dispatch_seal::storage_mip_levels(&t, levels) {
                        overwrite::done_with(&mut *cx.images, analysed.texel_free.get(*res).and_then(Option::as_ref).unwrap_or(&plan.resources[*res]), analysed.stores.get(*res), surfaces[0].base, mip, words, level, &ovw, *res, Some(&mut *trace));
                    }
                }
            }
        }
        if image_word_armed {
            // The words armed above are for the writes of this dispatch only.
            cx.images.disarm_color_words();
        }
        let mut append_buffer_cover = Vec::new();
        if let Some(mut writes) = dispatch_writes {
            let temporal = if super::output_settings::observe_temporal() && !run_all && !WHAT_IF && !ALL_WHY {
                let lookup = match (specs.as_ref(), by_header.as_ref()) {
                    (Some((specs, addresses)), _) => ComputeLookup::Specs(specs, *addresses),
                    (None, Some(header)) => ComputeLookup::Header(header),
                    _ => ComputeLookup::Id,
                };
                lookup.temporal_program(cx.shaders, id, &prog, plan).ok()
            } else {
                None
            };
            append_buffer_cover = std::mem::take(&mut writes.append_buffer_cover);
            writes.finish(cx, cb, None, temporal, self.dispatch_evidence.as_deref(), ordered_temporal, lookup).map_err(Why::new)?;
        }
        // A dispatch the dataflow proves fills memory with one word of its user data (`fillproof`: a straight-line program whose
        // only memory effect is one formatted store at the linear thread index): its bytes are exactly `filled.range`, which is
        // as far as the launch reaches into the descriptor's range. (The proof is run once; the fill below uses its answer.)
        let fill_shape = compute_decision!(trace, epoch0, FILL_SHAPE, use_fill_shape(&analysed.fill));
        let filled = match fill_shape {
            Some(shape) if whole_groups && clean => {
                let result = if let Some((at, scope)) = trace.seal_scope() {
                    super::fillproof::dispatch_fill_evaluated(
                        shape, &user, prog.rsrc2, groups, local, whole_groups, &mut scope.fixcompc_trace(Some(at)),
                    )
                } else {
                    super::fillproof::dispatch_fill(shape, &user, prog.rsrc2, groups, local, whole_groups)
                };
                Some(compute_decision!(trace, epoch0, FILL_LAUNCH, use_fill_launch(result)))
            }
            _ => clean.then_some(scalar_fill).flatten().map(Ok),
        };
        // The proof has one destination. Keep other writes and failed proofs on the ordinary path.
        let destination = filled.as_ref().filter(|_| self.live).and_then(|f| f.as_ref().ok()).and_then(|f| {
            let mut outputs = bound.iter().filter_map(|b| match b {
                Bound::Buffer { placed, written: true, .. } if placed.range.len != 0 => Some(placed),
                _ => None,
            });
            let p = outputs.next()?;
            (outputs.next().is_none() && p.range.base == f.range.base && f.range.len != 0
                && f.range.len <= p.range.len && p.range.base.checked_add(p.range.len).is_some()).then_some(p)
        });
        for b in &bound {
            if let Bound::Buffer { res, placed, written: true, .. } = b {
                if placed.range.len > 0 {
                    // (A live engine keeps neither set: its arena's pending-write table is what guards a later read.)
                    if !self.live {
                        self.written.push(placed.range);
                        self.stale.add(placed.range.base, placed.range.base + placed.range.len);
                    }
                    // A fill proven earlier no longer holds where this dispatch wrote. The bytes a proven fill dispatch wrote are
                    // its range, not the whole of its descriptor's range: an earlier proven fill of the rest stands.
                    if let Some((_, clips)) = append_buffer_cover.iter().find(|(index, _)| index == res) {
                        for &clip in clips { cx.images.memory_written(clip); }
                    } else if destination.is_none() {
                        cx.images.memory_written(bytes_written(placed.range, filled.as_ref().and_then(|f| f.as_ref().ok()).map(|f| f.range)));
                    }
                }
            }
        }
        // A dispatch the dataflow proves copies dwords of memory the walk holds (a descriptor table built from a staging table): its
        // destination is, from here on, the words of its source (`Arena::forward_source`), so a descriptor read from it is a
        // descriptor the CPU holds. Only words the walk proves are used: a constant buffer or a source it does not hold keeps
        // the destination GPU-written.
        let mut writer_copy = None;
        if let Some(shape) = compute_decision!(trace, epoch0, COPY_SHAPE, use_copy_shape(&analysed.copy)) {
            let carried = LiveWordLog::default();
            let guest = Guest { arena: cx.io.arena, stale: &self.stale, unrun: cx.unrun.book(), blanket: true,
                log: None, sub: cx.io.arena.submission(at.queue, at.submit), lax: live_word_log(&cx.unrun, &carried), watch: () };
            // The first word the walk would not hold, with why: a refusal names it.
            let unread: std::cell::RefCell<Option<(u64, String)>> = std::cell::RefCell::new(None);
            let word = |a: u64| {
                guest.word(a).map_err(|e| {
                    unread.borrow_mut().get_or_insert((e.addr.unwrap_or(a), e.hole.clone()));
                    e.verdict
                })
            };
            let result = if let Some(mut native) = clean.then(|| trace.native_decision_trace()).flatten() {
                super::copyproof::dispatch_copy_with(
                    shape, &user, prog.rsrc2, groups, local, whole_groups, &word, &mut native,
                )
            } else {
                super::copyproof::dispatch_copy(shape, &user, prog.rsrc2, groups, local, whole_groups, &word)
            };
            let carried = carried.into_inner();
            let result = carried.first().map_or(result, |&(_, why)| Err(why));
            note_carried(&mut cx.unrun, false, carried, &[]);
            let proof = compute_decision!(trace, epoch0, COPY_LAUNCH, use_copy_launch(result));
            match proof {
                Ok(c) => {
                    if WHAT_IF { writer_copy = Some((c.dst, c.src)); }
                    cx.io.arena.set_forward(&c);
                    if WHAT_IF && let Some((_, batch)) = copy_recording && let Some(scope) = trace.scope() {
                        scope.sealed.append(batch);
                    }
                    cx.images.note_fill(format!("copy {:#x}+{:#x} from {:#x}+{:#x}: forwarded", c.dst.base, c.dst.len, c.src.base, c.src.len));
                }
                Err(why) => cx.images.note_fill(format!("copy proof refused for cs {code_base:#x} #{}: {why}{}", at.seq, unread.borrow().as_ref().map_or(String::new(), |(a, v)| format!(" (word {a:#x}: {v})")))),
            }
        }
        if WHAT_IF && let Some(mut log) = cx.io.rec.writer_log().and_then(|w| w.recorded(Some(cx.unrun.what_if_replay_book()))) {
            let unranged = device_ranged || analysed.unbounded_store.is_some();
            let exact = if clean && whole_groups {
                filled.as_ref().and_then(|result| result.as_ref().ok()).map(|f| (f.range, None))
                    .or_else(|| writer_copy.map(|(dst, src)| (dst, Some(src))))
            } else {
                None
            };
            publish_dispatch_writes(&mut log, &bound, launch, unranged, exact, |log, surface, mut write| {
                if let Some(copy) = dispatch_image_write_back(surface, &shadow_writes) {
                    write.range.base_mip_level = copy.level();
                    cx.images.publish_image_write(log, copy.own, write);
                } else {
                    cx.images.publish_image_write(log, surface, write);
                }
            });
        }
        // A dispatch the dataflow proves fills memory with one word of its user data: the surfaces that memory holds are
        // that value (a clear), when the word is one repeated byte.
        if !clean {
            return Ok(());
        }
        match (fill_shape, filled) {
            (_, Some(proof)) => match proof {
                Ok(f) => {
                    // The game's DB_DEPTH_CLEAR and DB_STENCIL_CLEAR as the command processor holds them at this dispatch: an HTILE word of this
                    // fill is the fast-clear word of that value (`metaclear::ClearRegs`). Two register reads.
                    let clear_regs = super::metaclear::ClearRegs::of(regs);
                    // A target that binds this memory as its DCC or HTILE may be cleared by the word (`metaclear.rs`); the
                    // word need not be one repeated byte for that (an HTILE clear word is not).
                    let uniform = if let Some((at, scope)) = trace.seal_scope() {
                        let mut fill = scope.fixcompc_trace(Some(at));
                        super::fillproof::uniform_byte_with(f.word, &mut fill.entry(&super::fixcompc::UNIFORM_BYTE, || epoch0))
                    } else {
                        super::fillproof::uniform_byte(f.word)
                    };
                    if let Some(p) = destination {
                        let receipt = fill_start.zip(p.buf).and_then(|(start, buf)| {
                            if !matches!(launch, Launch::Direct(groups) if !groups.contains(&0)) {
                                return None;
                            }
                            let buf = super::ranges::command_buffer_clip(p.range, buf, f.range)?;
                            let point = cx.io.rec.recorded_fill(start, cb, buf, f.range)?;
                            Some(super::issue::seam::RecordedFill { at: *at, range: f.range, word: f.word, point })
                        });
                        if fill_start.is_some() && receipt.is_none() {
                            // The launch was recorded, but the recorder could not isolate its
                            // version. Invalidate older copies without granting clear contents.
                            cx.images.memory_written(f.range);
                        } else {
                            cx.images.dispatch_fill(&mut cx.io, f.range, f.word, uniform, receipt, clear_regs);
                        }
                    } else if !self.live {
                        cx.images.meta_filled_with(f.range, f.word, clear_regs);
                        if let Some(byte) = uniform { cx.images.memory_filled(&mut cx.io, f.range, byte); }
                    }
                    if uniform.is_none() {
                        cx.images.note_fill(format!("fill {:#x}+{:#x} word {:#010x}: {}", f.range.base, f.range.len, f.word, super::images::name::FILL_VALUE_UNPROVEN));
                    }
                }
                Err(why) => cx.images.note_fill(format!("fill proof refused for cs {code_base:#x}: {why}")),
            },
            (Some(_), None) => cx.images.note_fill(format!("fill proof refused for cs {code_base:#x}: fill_launch_not_one_dimensional_whole_groups")),
            (None, _) => {}
        }
        Ok(())
    }
}

fn publish_dispatch_writes(
    log: &mut allwhy::writer_log::RecordedWrites<'_>, bound: &[Bound], launch: Launch, unranged: bool,
    exact: Option<(GuestRange, Option<GuestRange>)>,
    mut image: impl FnMut(&mut allwhy::writer_log::RecordedWrites<'_>, Surface, super::images::ImageWrite),
) {
    use allwhy::writer_log::{Origin, ReadVersion, Resource, Strength};
    use super::images::ImageWrite;
    if matches!(launch, Launch::Direct(count) | Launch::Base { count, .. } | Launch::Tail { count, .. } if count.contains(&0)) {
        return;
    }
    let exact = exact.filter(|_| matches!(launch, Launch::Direct(_)) && !unranged && log.unconditionally_launched());
    let exact = exact.map(|(dst, src)| (dst, src.map(|source| Origin {
        prefix: log.prefix(), read: ReadVersion::Ordered(Resource::Buffer), source,
    })));
    if unranged {
        log.unknown();
    }
    let mut buffers = Vec::new();
    let mut tight = false;
    let mut stores = Vec::new();
    for binding in bound {
        match binding {
            Bound::Buffer { placed, written: true, .. } if placed.buf.is_some_and(|b| b.buffer != vk::Buffer::null()) => {
                if exact.is_some_and(|(dst, _)| placed.range.base <= dst.base
                    && dst.base.checked_add(dst.len).zip(placed.range.base.checked_add(placed.range.len)).is_some_and(|(end, limit)| end <= limit))
                {
                    tight = true;
                } else {
                    buffers.push(placed.range);
                }
            }
            Bound::Image { surface, words, written: true, .. } if surface.view != vk::ImageView::null() => {
                let mip = super::images::view_base_level(&Tsharp::decode(words));
                stores.push((*surface, mip, super::images::texture_layers(words)));
            }
            Bound::Mips { words, levels, surfaces, .. } => {
                let t = Tsharp::decode(words);
                for &level in levels {
                    if let Some(mip) = t.base_level.checked_add(level).filter(|&mip| mip <= t.last_level)
                        && let Some(surface) = surfaces.get(level as usize).filter(|s| s.view != vk::ImageView::null())
                    {
                        stores.push((*surface, mip, super::images::texture_layers(words)));
                    }
                }
            }
            _ => {}
        }
    }
    log.may_buffers(buffers);
    if tight && let Some((dst, origin)) = exact {
        log.buffer(dst, Strength::Definite, origin);
    }
    for (i, &(surface, mip, layers)) in stores.iter().enumerate() {
        if !stores[..i].contains(&(surface, mip, layers)) {
            image(log, surface, ImageWrite::new(surface.aspect, mip, layers, Strength::May));
        }
    }
}

#[cfg(test)]
#[test]
fn writer_log_dispatch_bound_mips_null_views_and_launch_proofs() {
    use allwhy::{CollectWithWhatIf, ReplayDiagnostics};
    use allwhy::writer_log::{Attribution, Predication, ReadVersion, Resource, Strength, Unrecorded, WriterFence, WriterFences, WriterOwner};
    use ash::vk::Handle;

    let range = |base, len| GuestRange { base, len };
    let same_image = |raw_view| Surface {
        base: 0x3000, view: vk::ImageView::from_raw(raw_view), image: vk::Image::from_raw(1),
        format: vk::Format::R8_UINT, extent: vk::Extent3D { width: 16, height: 16, depth: 1 },
        aspect: vk::ImageAspectFlags::COLOR, image_aspect: vk::ImageAspectFlags::COLOR,
    };
    let buffer = |base, written, raw| Bound::Buffer {
        res: 0, binding: 0, written, stride: 1, limit: 0, count: 16, back: 0, texel: None,
        placed: Placed { buf: Some(BufRef { buffer: vk::Buffer::from_raw(raw), offset: 0, len: 16 }),
            range: range(base, 16), offset: 0, vk_range: 16, bias: 0 },
    };
    // T# base mip 1, last mip 3. The device is actually given one view at
    // each level. A null middle view and a store past the last mip add none.
    let words = [0, 0, 0, (9 << 28) | (3 << 16) | (1 << 12), 0, 0, 0, 0];
    let bound = [
        buffer(0x1000, true, 1), buffer(0x1000, true, 1), buffer(0x2000, false, 1), buffer(0x2100, true, 0),
        Bound::Image { res: 1, binding: 1, surface: same_image(7), written: false, words, runtime_word: None },
        Bound::Mips { res: 2, binding: 2, surfaces: vec![same_image(10), same_image(0), same_image(12)], levels: vec![0, 1, 2, 3], words },
    ];
    let at = |seq| WriterOwner { at: At { queue: 1, submit: 2, packet: 4 * seq, seq }, opcode: 0x15 };
    let unrun = super::issue::seam::Unrun::default();
    let mut frame = CollectWithWhatIf::start(&Default::default(), 0);
    let frame = CollectWithWhatIf::collecting(&mut frame);
    let mut fence = WriterFences::default();
    fence.attach(frame);
    for (seq, launch, unranged, provenance, proof) in [
        (1, Launch::Direct([1, 1, 1]), false, Predication::Unconditional, Some((range(0x1004, 4), None))),
        (2, Launch::Base { start: [1, 0, 0], count: [1, 1, 1] }, false, Predication::Unconditional, Some((range(0x1004, 4), None))),
        (3, Launch::Indirect { buffer: vk::Buffer::from_raw(5), offset: 0, word: 0 }, false, Predication::Unconditional, None),
        (4, Launch::Direct([1, 1, 1]), true, Predication::Unconditional, Some((range(0x1004, 4), None))),
        (5, Launch::Direct([1, 0, 1]), false, Predication::Unconditional, None),
        (6, Launch::Direct([1, 1, 1]), false, Predication::Unproved, Some((range(0x1004, 4), None))),
        (7, Launch::Direct([1, 1, 1]), false, Predication::Unconditional, Some((range(0x1008, 4), Some(range(0x4000, 4))))),
    ] {
        fence.command(Some(at(seq)), provenance, &unrun);
        let mut views = Vec::new();
        publish_dispatch_writes(&mut fence.recorded(None).unwrap(), &bound, launch, unranged, proof, |_, s, w| {
            assert_eq!(w.strength, Strength::May);
            views.push((s.view.as_raw(), w.range.base_mip_level, w.range.layer_count));
        });
        if seq == 5 { assert!(views.is_empty()); } else { assert_eq!(views, [(10, 1, 1), (12, 3, 1)]); }
    }
    fence.finish(true);
    let view = frame.writer_read_view(&unrun, None);
    view.visit_attribution(0x1004..0x1008, ReadVersion::Ordered(Resource::Buffer), |part| {
        let Attribution::Candidates { base: Some(base), later } = part.result else { panic!("{part:?}") };
        assert_eq!(base.owner, Some(at(1)));
        assert_eq!(later.iter().map(|p| p.owner.unwrap().at.seq).collect::<Vec<_>>(), [2, 3, 4, 4, 6]);
    }).unwrap();
    view.visit_attribution(0x1008..0x100c, ReadVersion::Ordered(Resource::Buffer), |part| {
        let Attribution::Known(owner, _) = part.result else { panic!("{part:?}") };
        assert_eq!(owner, at(7));
        assert_eq!(part.base.unwrap().origin.unwrap().source, range(0x4000, 4));
    }).unwrap();
    for base in [0x2000, 0x2100, 0x4000] {
        view.visit_attribution(base..base + 4, ReadVersion::Ordered(Resource::Buffer), |part| {
            let Attribution::Candidates { base: None, later } = part.result else { panic!("{part:?}") };
            assert_eq!(later.len(), 1, "only the device-ranged dispatch can write {base:#x}");
            assert_eq!(later[0].owner, Some(at(4)));
            assert_eq!(later[0].resource, Resource::Unknown);
            assert_ne!(part.result, Attribution::Unrecorded(Unrecorded::NoWriter));
        }).unwrap();
    }
}

/// Whether the words a skipped store's reach was read from are still the words it was read from (item 5, n20cq). A store with no
/// descriptor snapshot has its base and extent from words of guest memory read before the reach was decided; if those words changed,
/// the reach is a guess and the store is unbounded. The whole mark (`Arena::range_mark`: any CPU-touched clip, the image epoch, any CP
/// word of any queue, the map generation, any copy) moves on almost every command of a live engine, so it proves too little: it is
/// the first test, and only when it moved is each guest range the words were read from asked of the history
/// (`Arena::range_unchanged`), which counts only the events that touched that range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SourceStable {
    /// The whole mark is equal, or the store has no source words of its own to ask about (a descriptor snapshot or no base at all).
    Whole,
    /// The mark moved, and the history proves that no event touched any range the words were read from (there may be none: the words
    /// came from registers).
    Own,
    /// The mark moved, and an event touched one of the ranges.
    Changed,
    /// The mark moved, and the ranges were not recorded or the history proves nothing over one (a lost history, a writable alias).
    Unproven,
}

impl SourceStable {
    fn holds(self) -> bool {
        matches!(self, Self::Whole | Self::Own)
    }
}

/// `SourceStable` of one store. `ranges` records, only when the whole mark moved, the guest ranges the store's descriptor words are
/// read from again (None: they cannot be recorded). No mark (an arena that keeps no history) proves nothing.
fn source_stable(arena: &dyn Arena, mark: Option<RangeMark>, ranges: impl FnOnce() -> Option<Vec<(u64, u64)>>) -> SourceStable {
    let Some(mark) = mark else { return SourceStable::Unproven };
    if arena.range_mark() == Some(mark) {
        return SourceStable::Whole;
    }
    let Some(ranges) = ranges() else { return SourceStable::Unproven };
    for (base, len) in ranges {
        match arena.range_unchanged(GuestRange { base, len }, mark) {
            Some(true) => {}
            Some(false) => return SourceStable::Changed,
            None => return SourceStable::Unproven,
        }
    }
    SourceStable::Own
}

/// The detail of an `unchanged_false_no_descriptor` line: which fields of the mark moved (`touched`: a CPU-touched clip, `image`: the image
/// epoch, `cp`: a CP word, `map`: the map generation, `copies`: a copy), and what the store's own ranges said.
fn unchanged_detail(then: Option<RangeMark>, now: Option<RangeMark>, stable: SourceStable) -> String {
    let moved = match (then, now) {
        (Some(then), Some(now)) => {
            let fields: Vec<&str> = [
                ("touched", then.touched != now.touched), ("image", then.image != now.image), ("cp", then.cp != now.cp),
                ("map", then.map != now.map), ("copies", then.copies != now.copies),
            ].into_iter().filter(|&(_, moved)| moved).map(|(name, _)| name).collect();
            if fields.is_empty() { "none".to_string() } else { fields.join("+") }
        }
        _ => "mark_unavailable".to_string(),
    };
    let own = match stable {
        SourceStable::Whole => "whole",
        SourceStable::Own => "own_unchanged",
        SourceStable::Changed => "own_changed",
        SourceStable::Unproven => "own_unproven",
    };
    format!("moved={moved} {own}")
}

/// Which branch of `note_writes` left one output of a skipped dispatch with `Destination::Unbounded`, and why. The history treats one
/// unbounded blocker as a block on every GPU read (`History::inspect_without`), so the next stop has to name the branch that made it.
/// `Ok` is a bounded reach (no blocker change). `Err((branch, detail))` is the unbounded case:
/// - `classify_failed` / `classify_unbounded`: the store has a descriptor and `ComputeDestinations::classify` refused, or answered
///   `Unbounded` (its `detail` is the first case `probe_classify_unbounded` finds);
/// - `store_unknown`: the store has no descriptor and no base at all (`Store::Unknown`);
/// - `unchanged_false_no_descriptor`: no descriptor, and the map or a CP word moved since the first descriptor read;
/// - `pointer_extent_unknown` / `no_reach`: no descriptor, nothing bounds the range;
/// - `buffer_or_allocation_failed` / `buffer_or_allocation_unbounded`: the range has no resident, direct backing; the unbounded one carries
///   the test that failed (`probe_backing`: the `resident_runs` error name, or the alias walk's case).
/// Each closure runs only on its branch, so a bounded store pays for no probe.
fn decide_reach(
    has_descriptor: bool, unchanged: bool, kind: &'static str,
    classify: impl FnOnce() -> Result<super::resource::Destination, &'static str>,
    probe: impl FnOnce() -> &'static str,
    allocation: impl FnOnce() -> Option<Result<super::resource::Destination, &'static str>>,
) -> Result<super::resource::Destination, (&'static str, &'static str)> {
    use super::resource::Destination::Unbounded;
    if has_descriptor {
        return match classify() {
            Ok(Unbounded) => Err(("classify_unbounded", probe())),
            Ok(reach) => Ok(reach),
            Err(name) => Err(("classify_failed", name)),
        };
    }
    if kind == "unknown" {
        return Err(("store_unknown", ""));
    }
    if !unchanged {
        return Err(("unchanged_false_no_descriptor", ""));
    }
    match allocation() {
        None => Err((if kind == "unknown_at" { "pointer_extent_unknown" } else { "no_reach" }, "")),
        Some(Ok(Unbounded)) => Err(("buffer_or_allocation_unbounded", probe())),
        Some(Ok(reach)) => Ok(reach),
        Some(Err(name)) => Err(("buffer_or_allocation_failed", name)),
    }
}

/// What `decide_reach` answered: a bounded reach, or the branch and detail that made the store unbounded.
type Decided = Result<super::resource::Destination, (&'static str, &'static str)>;

/// The game map moved under the snapshot while the reach was decided, or the image store still owes the map work of a change it took
/// (`ComputeDestinations` answers them by the names `cpu_write_mapping_changed` and `resource_maps_pending`, `resolve::map_work_owed`,
/// which `decide_reach` carries as the detail of the branch that asked; `classify_unbounded` carries one when the map moved between
/// `classify` and the probe that names the case). That is not an unbounded store: it is a retake once the map work is applied. Any other
/// answer, bounded or not, is final.
fn moved_map(decided: &Decided) -> bool {
    matches!(decided, Err((branch, detail))
        if super::resolve::map_work_owed(detail)
            && matches!(*branch, "classify_failed" | "classify_unbounded" | "buffer_or_allocation_failed" | "buffer_or_allocation_unbounded"))
}

/// One try of a skipped dispatch's reach, for `retake_after_map_work`: a moved map is kept in `moved` and given back as the refusal that
/// asks for the retake; every other answer passes through.
fn settle_reach(decided: Decided, moved: &mut Option<(&'static str, &'static str)>) -> Result<Decided, &'static str> {
    if moved_map(&decided) {
        *moved = decided.err();
        return Err("cpu_write_mapping_changed");
    }
    Ok(decided)
}

/// The answer after the retake. A second moved map is the unbounded branch the last try named (a skipped command must book what it
/// cannot prove, and no PC way proves a reach under a map that keeps moving); any other refusal of the retake cannot come from
/// `settle_reach`.
fn unsettle_reach(result: Result<Decided, &'static str>, moved: Option<(&'static str, &'static str)>) -> Decided {
    match result {
        Ok(decided) => decided,
        Err(_) => Err(moved.unwrap_or(("classify_failed", "cpu_write_mapping_changed"))),
    }
}

/// The first case inside `ComputeDestinations::classify` that answers `Ok(Unbounded)` for a descriptor, found again by the same steps
/// (refusal path only; nothing here changes the answer). A reach with a backing the probe cannot fault names the alias walk's case
/// (`resolve::alias_walk_case`): `map_moved` (the map moved after `classify` looked), or `alias_walk_direct`, `alias_walk_owned`,
/// `alias_walk_mixed` by the storage kind of the runs the walk could not prove.
#[cold]
fn probe_classify_unbounded(
    descriptor: &super::resource::Descriptor, arena: &dyn Arena, images: &dyn ImageStore,
) -> &'static str {
    let words = descriptor.captured.as_ref();
    let (base, size) = match (descriptor.source.kind, words.len()) {
        (ResKind::Buffer, 4) => {
            let (base, span) = super::ranges::store_buffer_span(&descriptor.source, words);
            match span {
                Ok(span) => (base, span.map(|span| span.len)),
                Err(name) => return name,
            }
        }
        (ResKind::Global, 2) => (u64::from(words[0]) | u64::from(words[1]) << 32, global_extent(&descriptor.source)),
        (ResKind::Image, 8) => {
            let Ok(words): Result<&[u32; 8], _> = words.try_into() else { return "kind_not_modelled" };
            return match super::images::texture_write_span(images, words) {
                Ok(bytes) => probe_backing(arena, images, bytes),
                Err(name) => name,
            };
        }
        _ => return "kind_not_modelled",
    };
    let len = match size {
        Some(len) => len,
        None => match arena.pointer_extent(base, true) {
            Ok(len) => len,
            Err(_) => return "pointer_extent_unknown",
        },
    };
    probe_backing(arena, images, GuestRange { base, len })
}

#[cold]
fn probe_backing(arena: &dyn Arena, images: &dyn ImageStore, bytes: GuestRange) -> &'static str {
    use super::resource::{Region, Resource};
    let reach = Region { resource: Resource::Host, bytes, rect: None, z: None, samples: None };
    match super::resolve::resident_runs(arena, images, reach) {
        Ok(runs) => super::resolve::alias_walk_case(arena, &runs),
        Err(name) => name,
    }
}

/// Why the entries of an image table cannot name the set of images a store may reach (n20xq item 3). Reasons, not refusals: the store stays
/// `store_unknown` (unbounded) with this as its line's detail, and the PC way each has is named.
/// The table pointer is produced on the device (a chain the CPU cannot run without the shader): no CPU read of the entries exists.
const TABLE_DEVICE_POINTER: &str = "table_pointer_on_device";
/// The table has more entries than a table the translator makes (`IMAGE_TABLE_MAX`): the proof of the extent is the engine's own limit.
const TABLE_TOO_LARGE: &str = "table_entries_over_image_table_max";
/// The table has no entry: nothing it names can be the store's target, and a store the game made through one is its own fault.
const TABLE_EMPTY: &str = "table_has_no_entries";
/// An entry that names a resource (its format is not unbound) at base 0: no memory address, so no reach the CPU can name.
const TABLE_ENTRY_BASE_ZERO: &str = "table_entry_base_zero";

/// The T# words of every entry of the image table the dispatch stores through (n20xq item 3): the table's extent by `saved_table_source`
/// (the proof the saved-image readers use), read as the entries are, one word at a time (`Guest::word` proves each dword and its version).
/// Err is why the set cannot be named. Cost: at most `IMAGE_TABLE_MAX` entries of 8 reads, once for each skipped table-store command.
fn table_store_entries<'a>(
    guest: &Guest<'_>, plan: &'a Plan, index: usize, bindings: &super::ranges::RecordedBindings<'a>,
    user: &[u32], code_base: u64, backing_known: bool,
) -> Result<Vec<[u32; 8]>, &'static str> {
    let source = saved_table_source(guest, plan, index, bindings, user, code_base, backing_known).map_err(|why| why.verdict)?;
    let base = source.saved_base().ok_or(TABLE_DEVICE_POINTER)?;
    if source.entries == 0 {
        return Err(TABLE_EMPTY);
    }
    if source.entries > u64::from(tr::IMAGE_TABLE_MAX) {
        return Err(TABLE_TOO_LARGE);
    }
    let mut entries = Vec::with_capacity(source.entries as usize);
    for k in 0..source.entries {
        let mut words = [0u32; 8];
        for (i, word) in words.iter_mut().enumerate() {
            *word = guest.word(base + 32 * k + 4 * i as u64).map_err(|why| why.verdict)?;
        }
        entries.push(words);
    }
    Ok(entries)
}

/// The memory a store through an image table may reach: the span of every entry (`span_of`), sorted and joined (`resolve::merged_spans`).
/// An unbound entry (`is_unbound`: no format, or an id no table defines) is a resource the console drops the store for, so it names nothing;
/// an empty span names nothing; a bound entry at base 0 cannot be named, and a span `span_of` cannot give is its own reason. Pure.
fn table_spans(
    entries: &[[u32; 8]], mut span_of: impl FnMut(&[u32; 8]) -> Result<GuestRange, &'static str>,
) -> Result<Vec<GuestRange>, &'static str> {
    let mut spans = Vec::new();
    for w in entries {
        if super::images::is_unbound(w) {
            continue;
        }
        if Tsharp::decode(w).base == 0 {
            return Err(TABLE_ENTRY_BASE_ZERO);
        }
        let span = span_of(w)?;
        if span.len != 0 {
            spans.push(span);
        }
    }
    Ok(super::resolve::merged_spans(&spans))
}

/// The destinations of a skipped store through an image table (n20xq item 3): one for each image-memory span its entries name, so the
/// history blocks that set and not every read. A span the engine cannot bound, or an entry it cannot name, leaves the store unbounded and
/// the line says why. A retake after map work is the one the other skipped stores take. An empty set is a table whose every entry is
/// dropped: no blocker. Refusal path only.
fn skipped_table_reaches(
    cx: &mut Ctx<'_>, at: &At, program: u64, output: usize, entries: &[[u32; 8]], why: &str,
) -> Vec<super::resource::Destination> {
    use super::resource::Destination::Unbounded;
    let decided = retake_after_map_work(cx, "skipped_table", |cx| {
        let resolver = super::resolve::ComputeDestinations {
            arena: cx.io.arena, images: &*cx.images, verify_input: None, completed: None,
        };
        let spans = match table_spans(entries, |w| super::images::texture_write_span(&*cx.images, w)) {
            Ok(spans) => spans,
            Err(name) if super::resolve::map_work_owed(name) => return Err(name),
            Err(name) => return Ok(Err(name)),
        };
        match resolver.reach_spans(&spans) {
            Err(name) if super::resolve::map_work_owed(name) => Err(name),
            answer => Ok(answer),
        }
    });
    match decided {
        Ok(Ok(set)) if set.iter().any(|reach| matches!(reach, Unbounded)) => {
            unbounded_blocker_line(at, program, output as u32, "table", "table_unbounded", "reach=an_image_the_table_names_has_no_bounded_backing", why);
            vec![Unbounded]
        }
        Ok(Ok(set)) => set,
        Ok(Err(name)) | Err(name) => {
            unbounded_blocker_line(at, program, output as u32, "table", "table_unnamed", name, why);
            vec![Unbounded]
        }
    }
}

/// The parts a store bounded to several parts reaches (n20xq item 2), when the first answer was `Unbounded` only because its snapshot had
/// holes the images' own records call the device's value: `classify` or `buffer_or_allocation` named `resource_missing_backing`, and
/// `ComputeDestinations::reach_set` keeps each bound part. `None` is the first answer (one part, a retake that stayed, or any other
/// reason): the caller books the unbounded line it always did. Refusal path only.
fn bounded_parts(
    cx: &mut Ctx<'_>, branch: &str, detail: &str, maybe_reach: Option<(GuestRange, bool)>,
) -> Option<Vec<super::resource::Destination>> {
    if !matches!(branch, "classify_unbounded" | "buffer_or_allocation_unbounded") || detail != "resource_missing_backing" {
        return None;
    }
    let (reach, exact) = maybe_reach?;
    let decided = retake_after_map_work(cx, "skipped_parts", |cx| {
        let resolver = super::resolve::ComputeDestinations {
            arena: cx.io.arena, images: &*cx.images, verify_input: None, completed: None,
        };
        match resolver.reach_set(reach, exact) {
            Err(name) if super::resolve::map_work_owed(name) => Err(name),
            answer => Ok(answer),
        }
    });
    match decided {
        Ok(Ok(set)) if set.len() > 1 && set.iter().all(|part| !matches!(part, super::resource::Destination::Unbounded)) => Some(set),
        _ => None,
    }
}

/// The history key of part `part` of the store of output `slot` (n20xq item 2): part 0 is the slot itself (the key a one-destination store
/// has always had), and each further part its own key above the slot's 16 bits, so one command's blockers never share a `(at, output)`.
fn part_output(slot: u32, part: usize) -> u32 {
    slot | (part as u32) << 16
}

/// One `Blocker::Possible` for each destination of a skipped store, in the order given (the history unions the runs of every blocker of one
/// command, and `track_destinations` counts them). The descriptor goes with a store of one destination only: it names the store's whole
/// binding, and the parts are bounds the engine found from the map. No destination (the device drops the store) pushes nothing.
fn store_blockers(
    at: &At, slot: u32, descriptor: Option<super::resource::Descriptor>, reaches: Vec<super::resource::Destination>, why: &'static str,
    out: &mut Vec<super::resource::Blocker>,
) {
    let several = reaches.len() > 1;
    let mut descriptor = descriptor;
    for (part, reach) in reaches.into_iter().enumerate() {
        out.push(super::resource::Blocker::Possible(super::resource::UnresolvedDestination {
            at: *at, output: part_output(slot, part), descriptor: if several { None } else { descriptor.take() },
            reach, inputs: Arc::from([]), why,
        }));
    }
}

/// What a skipped store with no base at all (`store_unknown`) can reach, by the cause that left it without one (n20rq item 5), as the detail
/// of its `unbounded_blocker` line. The conservative PC answer is the one the history already gets: an unbounded blocker, which holds every
/// GPU read until the store is bounded, because the address (or the table) the shader stores through is produced on the device or by
/// words the registers do not prove, and the CPU cannot name a range without running the shader. An image table is the one cause whose
/// reach is a set the code could name: the images its entries name (`prove_table_source`, one T# read for each of its entries). A
/// destination is one range whose runs cover every byte (`resource/visibility.rs`), and a set of images is not one range, so it stays
/// unbounded with this detail until a destination can hold a set.
fn store_unknown_reach(why: &str) -> &'static str {
    match why {
        "dispatch_store_image_table" => "reach=images_its_table_names(entries_not_read)",
        refusal::DESC_GPU_WRITTEN_STORE => "reach=any_gpu_writable_memory(descriptor_written_by_the_gpu)",
        "dispatch_store_unproven_descriptor_input" => "reach=any_gpu_writable_memory(descriptor_words_not_proved)",
        _ => "reach=any_gpu_writable_memory(descriptor_words_unreadable)",
    }
}

/// One capped line per skipped store the device drops (refusal path only, 16 per run).
#[cold]
fn device_value_store_line(at: &At, program: u64, output: u32, kind: &str) {
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
    static LINES: AtomicUsize = AtomicUsize::new(0);
    if LINES.load(Relaxed) < 16 && LINES.fetch_add(1, Relaxed) < 16 {
        crate::info!(
            "NFRAME LIVE write_dropped_device_value site=skipped_store q{} #{} packet={:#x} program={program:016x} output={output} store={kind}",
            at.queue, at.seq, at.packet
        );
    }
}

/// The text of one `unbounded_blocker` line. `output` is `u32::MAX` for a blocker that is not one store of the plan.
fn unbounded_blocker_text(at: &At, program: u64, output: u32, store: &str, branch: &str, detail: &str, why: &str) -> String {
    let output = if output == u32::MAX { "none".to_string() } else { output.to_string() };
    format!(
        "NFRAME LIVE unbounded_blocker q{} #{} packet={:#x} program={program:016x} output={output} store={store} branch={branch} detail={} why={why}",
        at.queue, at.seq, at.packet, if detail.is_empty() { "-" } else { detail }
    )
}

/// One capped line per unbounded blocker a skipped dispatch hands the history (refusal path only, 256 lines per run).
#[cold]
fn unbounded_blocker_line(at: &At, program: u64, output: u32, store: &str, branch: &str, detail: &str, why: &str) {
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
    static LINES: AtomicUsize = AtomicUsize::new(0);
    if LINES.load(Relaxed) < 256 && LINES.fetch_add(1, Relaxed) < 256 {
        crate::info!("{}", unbounded_blocker_text(at, program, output, store, branch, detail, why));
    }
}

/// What `retake_until_stable` did: how many retakes it made, and the map clock at the start and at the last look (`resolve::map_clock`,
/// one tick for each map event the feed hands over).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Retaken {
    pub retakes: u32,
    pub first: u64,
    pub last: u64,
    /// The attempt that ended it was still refused by a moved map (the game's map was still moving when the retakes ran out).
    pub refused: bool,
}

impl Retaken {
    /// The map events seen from the first attempt to the last look.
    pub(super) fn events(&self) -> u64 {
        self.last.saturating_sub(self.first)
    }
}

/// `attempt`, taken again after `apply` for as long as it is refused by a moved map (`owed`), until the game's map generation is the
/// same before and after an attempt, as a PC engine re-reads a table that changed under it. The map is read on other threads while a
/// command is recorded: the change feed may hold map changes the images have not applied, so each retake follows `apply`
/// (`ImageStore::map_work`), as the pins do (`resolve::pin_selected_images_applying`).
///
/// The loop is bounded by the map events the feed has handed over, never by a fixed count: the first retake is owed to the work the feed
/// already held when the attempt began, and each retake after it is owed to one more map event (`clock`, the map generation, ticks once
/// for each event) seen since the first attempt began. An attempt that is refused again with no new event since the last retake is not a
/// map that is still moving: nothing new can change its answer, so it is the answer. Any other answer is returned as it is with no
/// retake. Cost: nothing for an attempt that is not refused; per retake one `apply` and one more attempt.
pub(super) fn retake_until_stable<S, T>(
    site: &'static str, state: &mut S, mut attempt: impl FnMut(&mut S) -> Result<T, &'static str>, mut apply: impl FnMut(&mut S),
    owed: impl Fn(&'static str) -> bool, mut clock: impl FnMut() -> u64,
) -> (Result<T, &'static str>, Retaken) {
    let first = clock();
    let mut tally = Retaken { retakes: 0, first, last: first, refused: false };
    loop {
        let result = attempt(state);
        let Err(why) = result else { return (result, tally) };
        if !owed(why) {
            return (result, tally);
        }
        tally.last = clock();
        if u64::from(tally.retakes) > tally.events() {
            tally.refused = true;
            retake_stop_line(site, &tally, why);
            return (result, tally);
        }
        apply(state);
        tally.retakes += 1;
    }
}

/// The one capped line of a retake that ran out (refusal path only, 32 lines per run): which site, how many retakes, and the map events seen,
/// so a map that keeps moving is named with its counts.
#[cold]
fn retake_stop_line(site: &str, tally: &Retaken, why: &str) {
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
    static LINES: AtomicUsize = AtomicUsize::new(0);
    if LINES.load(Relaxed) < 32 && LINES.fetch_add(1, Relaxed) < 32 {
        crate::info!("{}", retake_stop_text(site, tally, why));
    }
}

fn retake_stop_text(site: &str, tally: &Retaken, why: &str) -> String {
    format!(
        "NFRAME LIVE map_retake_stop site={site} retakes={} events={} first_gen={} last_gen={} why={why}",
        tally.retakes, tally.events(), tally.first, tally.last
    )
}

/// `retake_until_stable` for a pair of attempt and apply with no site (the tests' form), over the game's own map clock and the two names
/// `resolve::map_work_owed` says.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn retake_on_map_change<S, T>(
    state: &mut S, attempt: impl FnMut(&mut S) -> Result<T, &'static str>, apply: impl FnMut(&mut S),
) -> Result<T, &'static str> {
    retake_until_stable("map_change", state, attempt, apply, super::resolve::map_work_owed, super::resolve::map_clock).0
}

/// `retake_until_stable` for a command being recorded. `site` names the caller in the lines a retake prints.
pub(super) fn retake_after_map_work<T>(
    cx: &mut Ctx<'_>, site: &'static str, attempt: impl FnMut(&mut Ctx<'_>) -> Result<T, &'static str>,
) -> Result<T, &'static str> {
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
    static LINES: AtomicUsize = AtomicUsize::new(0);
    let note = |what: &str| {
        if LINES.load(Relaxed) < 64 && LINES.fetch_add(1, Relaxed) < 64 {
            crate::info!("NFRAME LIVE map_retake site={site} {what}");
        }
    };
    retake_until_stable(site, cx, attempt, |cx| {
        note("applied");
        cx.images.map_work(&mut cx.io);
    }, super::resolve::map_work_owed, super::resolve::map_clock).0
}

#[cfg(test)]
fn made_up_bounded() -> super::resource::Destination {
    super::resource::Destination::Allocation {
        bounds: GuestRange { base: 0x1000, len: 0x40 }, runs: Arc::from([]), aliases: Arc::from([]),
    }
}

/// Each way a skipped dispatch's output can end unbounded names its own branch; a resolved reach stays bounded and runs no probe
/// (the must-change-nothing case).
#[cfg(test)]
#[test]
fn an_unbounded_blocker_names_the_branch_that_made_it() {
    use super::resource::Destination::Unbounded;
    let never = || -> Result<super::resource::Destination, &'static str> { panic!("classify must not run") };
    let no_probe = || -> &'static str { panic!("the probe runs only for an unbounded classify") };
    let no_alloc = || -> Option<Result<super::resource::Destination, &'static str>> { panic!("allocation must not run") };
    // A descriptor: classify decides, whatever the mark did.
    for unchanged in [true, false] {
        assert!(matches!(decide_reach(true, unchanged, "image", || Ok(made_up_bounded()), no_probe, no_alloc), Ok(_)));
        assert_eq!(decide_reach(true, unchanged, "buffer", || Err("destination_descriptor_stale"), no_probe, no_alloc).err(),
            Some(("classify_failed", "destination_descriptor_stale")));
        assert_eq!(decide_reach(true, unchanged, "buffer", || Ok(Unbounded), || "resource_missing_backing", no_alloc).err(),
            Some(("classify_unbounded", "resource_missing_backing")));
    }
    // No descriptor: a store with no base at all.
    assert_eq!(decide_reach(false, true, "unknown", never, no_probe, no_alloc).err(), Some(("store_unknown", "")));
    // No descriptor and the map or a CP word moved since the first descriptor read: unbounded even for a known range.
    assert_eq!(decide_reach(false, false, "buffer", never, no_probe, no_alloc).err(), Some(("unchanged_false_no_descriptor", "")));
    // No descriptor, unchanged: the range decides.
    assert!(matches!(decide_reach(false, true, "buffer", never, no_probe, || Some(Ok(made_up_bounded()))), Ok(_)));
    assert!(matches!(decide_reach(false, true, "unknown_at", never, no_probe, || Some(Ok(made_up_bounded()))), Ok(_)));
    assert_eq!(decide_reach(false, true, "unknown_at", never, no_probe, || None).err(), Some(("pointer_extent_unknown", "")));
    assert_eq!(decide_reach(false, true, "image", never, no_probe, || None).err(), Some(("no_reach", "")));
    // An unbounded allocation names the test that failed (`probe_backing`); a bounded one runs no probe.
    assert_eq!(decide_reach(false, true, "buffer", never, || "alias_walk_direct", || Some(Ok(Unbounded))).err(),
        Some(("buffer_or_allocation_unbounded", "alias_walk_direct")));
    assert_eq!(decide_reach(false, true, "buffer", never, no_probe, || Some(Err("resource_missing_backing"))).err(),
        Some(("buffer_or_allocation_failed", "resource_missing_backing")));
}

/// Item 1 (n20cs): a skipped dispatch whose reach meets a moved map is retaken once after the map work; only a second change leaves the store
/// unbounded, with the branch the last try named. Must change nothing: a bounded reach, any other refusal and any other unbounded branch
/// are answered at once with no map work.
#[cfg(test)]
#[test]
fn n20cs_a_skipped_reach_under_a_moved_map_is_retaken_once_and_a_second_change_stays_unbounded() {
    struct Run { moves: u32, attempts: u32, applied: u32 }
    let moved_by = |branch: &'static str, detail: &'static str| move |run: &mut Run| -> Decided {
        run.attempts += 1;
        if run.moves > 0 { run.moves -= 1; Err((branch, detail)) } else { Ok(made_up_bounded()) }
    };
    let go = |moves: u32, mut decide: Box<dyn FnMut(&mut Run) -> Decided>| {
        let (mut run, mut moved) = (Run { moves, attempts: 0, applied: 0 }, None);
        let result = retake_on_map_change(&mut run, |run| settle_reach(decide(run), &mut moved), |run| run.applied += 1);
        (unsettle_reach(result, moved).map(|_| ()), run.attempts, run.applied)
    };
    let moved = "cpu_write_mapping_changed";
    for branch in ["classify_failed", "classify_unbounded", "buffer_or_allocation_failed"] {
        assert_eq!(go(0, Box::new(moved_by(branch, moved))), (Ok(()), 1, 0), "{branch}: no change, no map work");
        assert_eq!(go(1, Box::new(moved_by(branch, moved))), (Ok(()), 2, 1), "{branch}: one change, one retake, bounded");
        assert_eq!(go(2, Box::new(moved_by(branch, moved))), (Err((branch, moved)), 2, 1), "{branch}: a second change stays unbounded and says so");
    }
    // Must change nothing: every other answer is final at once.
    for (branch, detail) in [
        ("classify_failed", "destination_descriptor_stale"), ("classify_unbounded", "resource_missing_backing"),
        ("buffer_or_allocation_failed", "resource_missing_backing"), ("buffer_or_allocation_unbounded", ""),
        ("store_unknown", ""), ("unchanged_false_no_descriptor", ""), ("pointer_extent_unknown", ""), ("no_reach", ""),
        ("store_unknown", moved),
    ] {
        assert_eq!(go(1, Box::new(moved_by(branch, detail))), (Err((branch, detail)), 1, 0), "{branch} {detail}");
    }
}

/// Item 2 (n20cs): a pin refused for the CPU's bytes is taken once more with the lane's uploader; a lane with none keeps the refusal.
/// The gate of the lane (a pending CP effect over the bytes) reaches the uploader unchanged, and a lane that cannot give both never runs
/// the closure (the old refusal).
#[cfg(test)]
#[test]
fn n20cs_a_refused_pin_is_taken_again_through_the_lane_uploader_and_a_lane_without_one_keeps_the_refusal() {
    use super::resolve::{RunUploader, StagingRing};
    struct Lane { ring: Option<StagingRing>, gate: Option<UploadGate> }
    impl CsGpu for Lane {
        fn storage_align(&self) -> u64 { 4 }
        fn max_range(&self) -> u64 { u64::MAX }
        fn upload(&mut self, _: vk::CommandBuffer, _: &[u32]) -> Result<(vk::Buffer, u64), &'static str> { Err("fake") }
        fn dispatch(&mut self, _: vk::CommandBuffer, _: &ComputeObject, _: &[Desc], _: Launch) -> Result<(), &'static str> { Err("fake") }
        fn reset(&mut self) {}
        fn staging_ring(&mut self) -> Option<&mut StagingRing> { self.ring.as_mut() }
        fn upload_gate(&self) -> Option<UploadGate> { self.gate.clone() }
    }
    let gate = |pending: bool| UploadGate { cp_pending: Arc::new(move |start, end| pending && start < end), in_place: |_| false };
    // What the uploader of a lane says about a range: Some(pending) when the closure ran.
    let ask = |lane: &mut Lane| {
        let mut said = None;
        let ran = lane.upload_scope(vk::CommandBuffer::null(), &mut |up: &mut dyn RunUploader| said = Some(up.cp_pending(0x1000, 0x1100)));
        (ran, said)
    };
    assert_eq!(ask(&mut Lane { ring: Some(StagingRing::default()), gate: Some(gate(false)) }), (true, Some(false)));
    assert_eq!(ask(&mut Lane { ring: Some(StagingRing::default()), gate: Some(gate(true)) }), (true, Some(true)), "a pending CP effect reaches the guards");
    // A lane with no ring, or that cannot say what the queue holds, never runs the closure.
    assert_eq!(ask(&mut Lane { ring: None, gate: Some(gate(false)) }), (false, None));
    assert_eq!(ask(&mut Lane { ring: Some(StagingRing::default()), gate: None }), (false, None));

    // The routing around it: no uploader keeps the refusal and runs nothing; one runs the staged pin once and its answer stands.
    let run = |scope: bool, answer: Result<u32, &'static str>| {
        let mut staged = 0u32;
        let result = stage_after_refusal("read_before_write", |f| {
            if scope {
                f(&mut Nothing);
            }
            scope
        }, |_up| { staged += 1; answer });
        (result, staged)
    };
    struct Nothing;
    impl RunUploader for Nothing {
        fn cp_pending(&self, _: u64, _: u64) -> bool { false }
        fn copy_into(&mut self, _: &mut dyn super::issue::seam::Recorder, _: super::issue::seam::BufRef, _: &[u8]) -> Result<(), &'static str> { Ok(()) }
    }
    assert_eq!(run(false, Ok(1)), (Err("read_before_write"), 0), "no uploader: the old refusal, nothing run");
    assert_eq!(run(true, Ok(7)), (Ok(7), 1), "an uploader: the staged pin runs once");
    assert_eq!(run(true, Err("resource_missing_backing")), (Err("resource_missing_backing"), 1), "its refusal stands");
    assert_eq!(run(true, Err("read_before_write")), (Err("read_before_write"), 1));
}

#[cfg(test)]
#[test]
fn the_unbounded_blocker_line_names_command_program_output_and_branch() {
    let at = At { queue: 4, submit: 9, packet: 0x2a0, seq: 71 };
    assert_eq!(
        unbounded_blocker_text(&at, 0xc4a28e545897d1a0, 2, "image", "classify_failed", "destination_descriptor_stale", "dispatch_store_unproven_descriptor_input"),
        "NFRAME LIVE unbounded_blocker q4 #71 packet=0x2a0 program=c4a28e545897d1a0 output=2 store=image branch=classify_failed detail=destination_descriptor_stale why=dispatch_store_unproven_descriptor_input"
    );
    let line = unbounded_blocker_text(&at, 0, u32::MAX, "code", "analysed_unbounded_store", "", "flat_store");
    assert!(line.contains("output=none") && line.contains("program=0000000000000000") && line.contains("detail=-"), "{line}");
}

/// One retake after the map work, and no more: the map moved once, the second try passes; it moved again, the refusal stands; a
/// control and any other refusal run the map work never.
#[cfg(test)]
#[test]
fn a_map_change_between_declaration_and_check_takes_one_retake() {
    #[derive(Default)]
    struct Run { attempts: u32, applied: u32, moves: u32 }
    let run = |moves: u32, why: &'static str| {
        let mut state = Run { moves, ..Run::default() };
        let result = retake_on_map_change(&mut state, |s| {
            s.attempts += 1;
            if s.moves > 0 { s.moves -= 1; Err(why) } else { Ok(7u32) }
        }, |s| s.applied += 1);
        (result, state.attempts, state.applied)
    };
    assert_eq!(run(0, "cpu_write_mapping_changed"), (Ok(7), 1, 0));
    assert_eq!(run(1, "cpu_write_mapping_changed"), (Ok(7), 2, 1));
    assert_eq!(run(2, "cpu_write_mapping_changed"), (Err("cpu_write_mapping_changed"), 2, 1));
    assert_eq!(run(1, "resource_missing_backing"), (Err("resource_missing_backing"), 1, 0));
}

/// Item 1 (n20cq): `resource_maps_pending` (the image store still owes map work) is a retake like a moved map, at every retake of a command
/// being recorded and in a skipped dispatch's reach; a second answer refuses with the name it was given. Must change nothing: any other
/// refusal is final at once, and a bounded reach runs no map work.
#[cfg(test)]
#[test]
fn n20cq_maps_pending_is_a_retake_like_a_moved_map() {
    #[derive(Default)]
    struct Run { attempts: u32, applied: u32, moves: u32 }
    let run = |moves: u32, why: &'static str| {
        let mut state = Run { moves, ..Run::default() };
        let result = retake_on_map_change(&mut state, |s| {
            s.attempts += 1;
            if s.moves > 0 { s.moves -= 1; Err(why) } else { Ok(7u32) }
        }, |s| s.applied += 1);
        (result, state.attempts, state.applied)
    };
    for name in ["cpu_write_mapping_changed", "resource_maps_pending"] {
        assert_eq!(run(0, name), (Ok(7), 1, 0), "{name}: no change, no map work");
        assert_eq!(run(1, name), (Ok(7), 2, 1), "{name}: one retake");
        assert_eq!(run(2, name), (Err(name), 2, 1), "{name}: a second answer refuses with its own name");
    }
    for name in ["resource_missing_backing", "resource_map_changed", "resource_alias_unproven", "dispatch_resource_input_pending"] {
        assert_eq!(run(1, name), (Err(name), 1, 0), "{name} is final");
    }

    // The skipped dispatch's reach: the same four branches that retake for a moved map retake for pending map work.
    struct Reach { moves: u32, attempts: u32, applied: u32 }
    let go = |moves: u32, branch: &'static str, detail: &'static str| {
        let (mut reach, mut moved) = (Reach { moves, attempts: 0, applied: 0 }, None);
        let result = retake_on_map_change(&mut reach, |reach| {
            reach.attempts += 1;
            let decided: Decided = if reach.moves > 0 { reach.moves -= 1; Err((branch, detail)) } else { Ok(made_up_bounded()) };
            settle_reach(decided, &mut moved)
        }, |reach| reach.applied += 1);
        (unsettle_reach(result, moved).map(|_| ()), reach.attempts, reach.applied)
    };
    let pending = "resource_maps_pending";
    for branch in ["classify_failed", "classify_unbounded", "buffer_or_allocation_failed", "buffer_or_allocation_unbounded"] {
        assert_eq!(go(0, branch, pending), (Ok(()), 1, 0), "{branch}");
        assert_eq!(go(1, branch, pending), (Ok(()), 2, 1), "{branch}: one retake");
        assert_eq!(go(2, branch, pending), (Err((branch, pending)), 2, 1), "{branch}: a second one stays unbounded and says so");
    }
    // Must change nothing: a pending-looking detail on a branch that is not about a reach, and any other detail, are final.
    for (branch, detail) in [
        ("store_unknown", pending), ("unchanged_false_no_descriptor", pending), ("pointer_extent_unknown", pending), ("no_reach", pending),
        ("classify_failed", "resource_missing_backing"), ("buffer_or_allocation_unbounded", "alias_walk_owned"),
    ] {
        assert_eq!(go(1, branch, detail), (Err((branch, detail)), 1, 0), "{branch} {detail}");
    }
}

/// Item 1 (n20rq): a map that keeps moving is retaken once for each map event the feed handed over (the game's map generation ticks once
/// for each), never a fixed count; with a quiet map it is the one retake it always was. Must change nothing: an answer that is not a moved
/// map is final at once, and a pass makes no retake.
#[cfg(test)]
#[test]
fn n20rq_a_moving_map_is_retaken_for_each_event_and_a_quiet_one_once() {
    use std::cell::Cell;
    #[derive(Default)]
    struct Run { attempts: u32, applied: u32 }
    const MOVED: &str = "cpu_write_mapping_changed";
    // `fail` attempts are refused with `why`; `ticks` says whether each refusal is a map event (the clock ticks) or not.
    let run = |fail: u32, ticks: bool, why: &'static str| {
        let clock = Cell::new(7u64);
        let mut state = Run::default();
        let (result, tally) = retake_until_stable(
            "test", &mut state,
            |s| {
                s.attempts += 1;
                if s.attempts <= fail {
                    if ticks { clock.set(clock.get() + 1); }
                    Err(why)
                } else {
                    Ok(s.attempts)
                }
            },
            |s| s.applied += 1,
            super::resolve::map_work_owed,
            || clock.get(),
        );
        (result, state.attempts, state.applied, tally)
    };
    // The map moves five times, each one an event: five retakes, the sixth attempt passes. No fixed count stops it.
    let (result, attempts, applied, tally) = run(5, true, MOVED);
    assert_eq!((result, attempts, applied), (Ok(6), 6, 5));
    assert_eq!((tally.retakes, tally.events(), tally.refused), (5, 5, false));
    // The map moves a hundred times: still no fixed count.
    assert_eq!(run(100, true, MOVED).0, Ok(101));
    // A quiet map (no new event) is the one retake it always was, and the stop names the counts.
    let (result, attempts, applied, tally) = run(2, false, MOVED);
    assert_eq!((result, attempts, applied), (Err(MOVED), 2, 1));
    assert_eq!((tally.retakes, tally.events(), tally.refused, tally.first, tally.last), (1, 0, true, 7, 7));
    assert_eq!(retake_stop_text("site", &tally, MOVED),
        "NFRAME LIVE map_retake_stop site=site retakes=1 events=0 first_gen=7 last_gen=7 why=cpu_write_mapping_changed");
    // The pending-work name retakes the same way.
    assert_eq!(run(3, true, "resource_maps_pending").0, Ok(4));
    // Must change nothing: a pass with no refusal makes no retake, and another refusal is final with no apply.
    let (result, attempts, applied, tally) = run(0, true, MOVED);
    assert_eq!((result, attempts, applied, tally.retakes), (Ok(1), 1, 0, 0));
    for why in ["resource_missing_backing", "resource_alias_unproven", "dispatch_resource_input_pending"] {
        let (result, attempts, applied, tally) = run(3, true, why);
        assert_eq!((result, attempts, applied, tally.refused), (Err(why), 1, 0, false), "{why}");
    }
}

/// Item 1 (n20rq), through the resolver's own clock: with the thread's map clock rising on each snapshot, `buffer_or_allocation` hands up a
/// moved map as the retake whatever name the snapshot failed with, and the loop around it follows the events.
#[cfg(test)]
#[test]
fn n20rq_the_loop_follows_the_resolvers_own_map_clock() {
    use super::resolve::clock_override;
    use std::cell::Cell;
    use std::rc::Rc;
    let ticks = Rc::new(Cell::new(0u64));
    let moved = Rc::clone(&ticks);
    let mut attempts = 0u32;
    let result = clock_override::with(move || moved.get(), || {
        retake_on_map_change(&mut attempts, |attempts| {
            *attempts += 1;
            if *attempts <= 4 { ticks.set(ticks.get() + 1); Err("cpu_write_mapping_changed") } else { Ok(*attempts) }
        }, |_| {})
    });
    assert_eq!(result, Ok(5));
    // Outside the closure the thread's clock is back to 0: a quiet map is one retake.
    let mut attempts = 0u32;
    let result = retake_on_map_change(&mut attempts, |attempts| { *attempts += 1; Err::<u32, _>("cpu_write_mapping_changed") }, |_| {});
    assert_eq!((result, attempts), (Err("cpu_write_mapping_changed"), 2));
}

/// Item 5 (n20rq): what a store with no base can reach, by the cause that left it without one. Every cause is conservative (unbounded), and
/// the line names which.
#[cfg(test)]
#[test]
fn n20rq_a_store_with_no_base_names_what_it_can_reach() {
    assert!(store_unknown_reach("dispatch_store_image_table").starts_with("reach=images_its_table_names"));
    assert!(store_unknown_reach(refusal::DESC_GPU_WRITTEN_STORE).contains("written_by_the_gpu"));
    assert!(store_unknown_reach("dispatch_store_unproven_descriptor_input").contains("words_not_proved"));
    // Must change nothing: any other cause is the general case, still every GPU-writable byte.
    assert!(store_unknown_reach("anything_else").starts_with("reach=any_gpu_writable_memory"));
}

/// Item 5 (n20cq): a store with no descriptor snapshot is unchanged when the whole mark is equal, or when the history proves that nothing
/// touched any guest range its descriptor words were read from. A CP word moving elsewhere leaves the store bounded; a change of its own source words,
/// a lost history and ranges that were not recorded leave it unbounded.
#[cfg(test)]
#[test]
fn n20cq_a_store_is_unchanged_when_its_own_source_ranges_are() {
    use std::cell::{Cell, RefCell};
    struct Marked {
        now: Cell<RangeMark>,
        /// The answer of `range_unchanged` for a range, by base; absent: no proof.
        ranges: RefCell<Vec<(u64, Option<bool>)>>,
        asked: RefCell<Vec<(u64, u64)>>,
    }
    impl Arena for Marked {
        fn locate(&self, _: GuestRange) -> Result<BufRef, &'static str> { Err("resource_visibility_unavailable") }
        fn read(&self, _: GuestRange, _: &mut [u8]) -> Result<(), &'static str> { Err("desc_block_gpu_written") }
        fn save_hole(&self, _: GuestRange) -> Option<&str> { None }
        fn range_mark(&self) -> Option<RangeMark> { Some(self.now.get()) }
        fn range_unchanged(&self, r: GuestRange, since: RangeMark) -> Option<bool> {
            assert_eq!(since, MARK, "asked since the mark of the first read");
            self.asked.borrow_mut().push((r.base, r.len));
            self.ranges.borrow().iter().find(|&&(base, _)| base == r.base).and_then(|&(_, answer)| answer)
        }
    }
    const MARK: RangeMark = RangeMark { touched: 1, image: 2, cp: 3, map: 4, copies: 5 };
    let arena = |now: RangeMark, ranges: &[(u64, Option<bool>)]| Marked {
        now: Cell::new(now), ranges: RefCell::new(ranges.to_vec()), asked: RefCell::new(Vec::new()),
    };
    let moved = RangeMark { cp: 9, ..MARK };
    let boom = || -> Option<Vec<(u64, u64)>> { panic!("the ranges are recorded only when the whole mark moved") };
    // The whole mark is equal: the old rule, nothing recorded, nothing asked.
    let quiet = arena(MARK, &[]);
    assert_eq!(source_stable(&quiet, Some(MARK), boom), SourceStable::Whole);
    assert!(quiet.asked.borrow().is_empty());
    // A CP word moved elsewhere: the store's own ranges are quiet, so it is unchanged (and bounded).
    let own = [(0x1000, 8), (0x2000, 4)];
    let elsewhere = arena(moved, &[(0x1000, Some(true)), (0x2000, Some(true))]);
    assert_eq!(source_stable(&elsewhere, Some(MARK), || Some(own.to_vec())), SourceStable::Own);
    assert_eq!(*elsewhere.asked.borrow(), own);
    // Descriptor words that came from registers record no range: nothing in memory can have changed them.
    assert_eq!(source_stable(&arena(moved, &[]), Some(MARK), || Some(Vec::new())), SourceStable::Own);
    // One of its own ranges changed: unbounded, and the walk ends there.
    let changed = arena(moved, &[(0x1000, Some(false)), (0x2000, Some(true))]);
    assert_eq!(source_stable(&changed, Some(MARK), || Some(own.to_vec())), SourceStable::Changed);
    assert_eq!(*changed.asked.borrow(), [(0x1000, 8)]);
    // A lost history or a writable alias proves nothing; so do ranges that could not be recorded and an arena with no mark.
    assert_eq!(source_stable(&arena(moved, &[(0x1000, Some(true)), (0x2000, None)]), Some(MARK), || Some(own.to_vec())), SourceStable::Unproven);
    assert_eq!(source_stable(&arena(moved, &[]), Some(MARK), || None), SourceStable::Unproven);
    assert_eq!(source_stable(&arena(MARK, &[]), None, boom), SourceStable::Unproven);
    // What each answer does to the reach: bounded for `Whole` and `Own`, the old unbounded branch for the others.
    for (stable, bounded) in [(SourceStable::Whole, true), (SourceStable::Own, true), (SourceStable::Changed, false), (SourceStable::Unproven, false)] {
        let decided = decide_reach(false, stable.holds(), "buffer", || panic!("no descriptor"), || panic!("no probe"),
            || Some(Ok(made_up_bounded())));
        assert_eq!(decided.is_ok(), bounded, "{stable:?}");
        if !bounded {
            assert_eq!(decided.err(), Some(("unchanged_false_no_descriptor", "")));
        }
    }
    // The line says which fields of the mark moved and what the ranges said.
    assert_eq!(unchanged_detail(Some(MARK), Some(moved), SourceStable::Changed), "moved=cp own_changed");
    assert_eq!(unchanged_detail(Some(MARK), Some(RangeMark { touched: 8, image: 8, cp: 8, map: 8, copies: 8 }), SourceStable::Unproven),
        "moved=touched+image+cp+map+copies own_unproven");
    assert_eq!(unchanged_detail(Some(MARK), Some(MARK), SourceStable::Whole), "moved=none whole");
    assert_eq!(unchanged_detail(Some(MARK), None, SourceStable::Unproven), "moved=mark_unavailable own_unproven");
    assert_eq!(unchanged_detail(None, Some(MARK), SourceStable::Unproven), "moved=mark_unavailable own_unproven");
}

impl<C: allwhy::Census, P: PicturePolicy, W: allwhy::what_if::Policy> SeamCompute<C, P, W> {
    fn note_unknown_dispatch(at: &At, program: u64, cx: &mut Ctx<'_>, why: &'static str) {
        cx.unrun.raise(why);
        if cx.unrun.is_live() && cx.io.arena.visibility().is_ok() {
            unbounded_blocker_line(at, program, u32::MAX, "dispatch", "note_unknown_dispatch", why, why);
            match cx.images.with_history(&mut |history| {
                history.block(super::resource::Blocker::Possible(super::resource::UnresolvedDestination {
                    at: *at, output: u32::MAX, descriptor: None,
                    reach: super::resource::Destination::Unbounded, inputs: Arc::from([]), why,
                }))
            }) {
                Err(name) => cx.unrun.raise(name),
                // The history holds the one blocker of this command: that is its complete output list.
                Ok(()) => cx.unrun.track_destinations(*at, 1),
            }
        }
    }

    /// What a dispatch that was not recorded would have written, from its program's code and the registers (the
    /// plan names each resource and whether the code stores to it; the descriptor words are read as a dispatch reads
    /// them; nothing runs). `program` is the registered hash, 0 for a program no registration names (the code at
    /// `addr` is what the dispatch runs). A buffer is its V# range, an image its T# extent (and is named to the image
    /// store); what cannot be bounded (a pointer store, an unbounded V#, a descriptor that cannot be read, a code
    /// that does not analyse, an image whose extent is not modelled) raises `unknown`, with its cause.
    fn note_writes(&mut self, at: &At, addr: u64, program: u64, regs: &Regs, cx: &mut Ctx<'_>, cause: &'static str) {
        let user_sgprs = (regs.get(Space::Sh, REG_RSRC2) >> 1) & 0x1F;
        if user_sgprs > MAX_USER_SGPRS {
            return Self::note_unknown_dispatch(at, program, cx, "dispatch_user_sgprs");
        }
        let analysed = match self.plan(cx.io.arena, program, addr, regs.get(Space::Sh, REG_RSRC2), tid_seeds(regs)) {
            Ok(a) => a,
            Err(e) => return Self::note_unknown_dispatch(at, program, cx, e.verdict),
        };
        let plan = &analysed.plan;
        let user: Vec<u32> = (0..user_sgprs).map(|i| regs.get(Space::Sh, REG_USER_DATA + i)).collect();
        let user_proof = (0..user_sgprs).fold(0u32, |mask, i| {
            mask | (u32::from(regs.proven(Space::Sh, REG_USER_DATA + i)) << i)
        });
        enum Store {
            Buffer(GuestRange),
            Image([u32; 8], bool),
            Unknown(&'static str),
            /// A store whose base is known and whose extent no proof gives (a pointer, an unchecked V#): fixlive5b bounds its reach by the game's own mapping.
            UnknownAt(&'static str, u64),
            /// A store through an image table whose entries were read (`table_store_entries`): the T# words of every entry. The store may reach
            /// the memory of any of the images they name (n20xq item 3).
            Table(Vec<[u32; 8]>),
        }
        // Capture the map before reading any descriptor word. No second read of a
        // descriptor after another queue (or this command's first note) may change it.
        let group_generation = cx.unrun.is_live().then(|| crate::mem::MAP_GEN.load(std::sync::atomic::Ordering::Acquire));
        let use_history = cx.unrun.is_live() && cx.io.arena.visibility().is_ok();
        let mark = use_history.then(|| cx.io.arena.range_mark()).flatten();
        let descriptor = |slot: usize, res: &rdna::analysis::Resource, words: &[u32]| {
            let mark = mark?;
            let generation = at.seq.checked_add(1)?;
            if program == 0 || !res.dwords.iter().all(|prov| match prov {
                rdna::analysis::Prov::Const(_) => true,
                rdna::analysis::Prov::User(i) => regs.proven(Space::Sh, REG_USER_DATA + u32::from(*i)),
                _ => false,
            }) {
                return None;
            }
            // These values come from the register snapshot of this exact
            // queue occurrence. Reusing a packet address never reuses it.
            Some(super::resource::Descriptor {
                program, binding: slot as u32, source: Arc::new(res.clone()),
                words: None, captured: Arc::from(words), generation, mark,
            })
        };
        let mut stores = Vec::new();
        let mut blocked_store = None;
        // The stores through an image table whose entries could not be named, and the reason (the detail of their `unbounded_blocker` line).
        let mut table_unnamed: Vec<(usize, &'static str)> = Vec::new();
        let carried = LiveWordLog::default();
        {
            let guest = Guest { arena: cx.io.arena, stale: &self.stale, unrun: cx.unrun.book(), blanket: false,
                log: None, sub: cx.io.arena.submission(at.queue, at.submit), lax: live_word_log(&cx.unrun, &carried), watch: () };
            let bindings = super::ranges::RecordedBindings::new(plan);
            for (slot, res) in plan.resources.iter().enumerate().filter(|(_, r)| r.written) {
                if !res.dwords.iter().all(|p| descriptor_user_proved(p, user_proof)) {
                    stores.push((slot, Store::Unknown("dispatch_store_unproven_descriptor_input"), None));
                    continue;
                }
                let before = guest.carried_len();
                let unproven = |blocked: &mut Option<u64>| {
                    let log = guest.lax?.borrow();
                    let words = &log[before..];
                    if let Some(&(addr, _)) = words.iter().find(|&&(_, why)| why == refusal::UNRUN_WRITER_READ) {
                        blocked.get_or_insert(addr);
                    }
                    words.first().map(|&(_, why)| why)
                };
                if res.kind == ResKind::Global {
                    let range = bindings.global_range(&guest, res, &user, addr, None);
                    if let Some(why) = unproven(&mut blocked_store) {
                        stores.push((slot, Store::Unknown(why), None));
                        continue;
                    }
                    let store = match range {
                        Ok((base, Some(len))) => match super::ranges::guest_range(base, len) {
                            Ok(r) if r.len == 0 => continue,
                            Ok(r) => Store::Buffer(r),
                            Err(name) => Store::Unknown(name),
                        },
                        Ok((base, None)) => Store::UnknownAt("dispatch_store_pointer", base),
                        Err(e) if e.verdict == refusal::DESC_NOT_PROVEN => Store::Unknown(super::draw::save_kind_name(&e.hole)),
                        Err(e) if matches!(e.verdict, refusal::DESC_GPU_WRITTEN_LOAD | refusal::DESC_GPU_GLOBAL_POINTER) => {
                            Store::Unknown(refusal::DESC_GPU_WRITTEN_STORE)
                        }
                        Err(e) => {
                            if e.verdict == refusal::UNRUN_WRITER_READ {
                                blocked_store = blocked_store.or(e.addr);
                            }
                            Store::Unknown(e.verdict)
                        }
                    };
                    stores.push((slot, store, None));
                    continue;
                }
                if matches!(res.kind, ResKind::Buffer) && res.dwords.len() != 4
                    || matches!(res.kind, ResKind::Image) && res.dwords.len() != 8
                {
                    stores.push((slot, Store::Unknown("destination_descriptor_unproven"), None));
                    continue;
                }
                let mut w = [0u32; 8];
                let mut unread: Option<&'static str> = None;
                for (k, p) in res.dwords.iter().take(8).enumerate() {
                    match guest.prov(p, &user, addr) {
                        Ok(v) => w[k] = v,
                        Err(e) => {
                            if e.verdict == refusal::UNRUN_WRITER_READ {
                                blocked_store = blocked_store.or(e.addr);
                            }
                            // The cause by its own name (the descriptor words the program names are not readable).
                            // A word the save does not prove is named by the save's own kind of hole.
                            // A store's descriptor word a shader of the frame wrote: the write goes where the device resolves, which the CPU cannot bound.
                            unread.get_or_insert(if e.verdict == refusal::DESC_NOT_PROVEN {
                                super::draw::save_kind_name(&e.hole)
                            } else if e.verdict == refusal::DESC_GPU_WRITTEN_LOAD {
                                refusal::DESC_GPU_WRITTEN_STORE
                            } else {
                                e.verdict
                            });
                        }
                    }
                }
                let carried_reason = unproven(&mut blocked_store);
                if let Some(e) = unread.or(carried_reason) {
                    stores.push((slot, Store::Unknown(e), None));
                    continue;
                }
                let store = match res.kind {
                    ResKind::Buffer => {
                        let (base, span) = super::ranges::store_buffer_span(res, &w);
                        match span {
                            Ok(Some(r)) if r.len == 0 => continue,
                            Ok(Some(r)) => Store::Buffer(r),
                            _ => Store::UnknownAt("dispatch_store_buffer_unbounded", base),
                        }
                    }
                    ResKind::Global => unreachable!("global stores use the resolved pointer range"),
                    ResKind::Image => Store::Image(w, res.dwords.len() == w.len()),
                    ResKind::ImageTable => {
                        // The store may reach any image the table names: read its entries as a dispatch that was not recorded reads them. A table
                        // whose entries cannot be read keeps the one name it always had, and says why in the line (`table_unnamed`).
                        // Only a pointer table borrows a byte extent from a separate V# (`stagedecode/saved_images.rs`): its provenance words must be known.
                        let backing_known = res.dwords.len() != 2 || plan.resources.iter()
                            .filter(|r| matches!(r.kind, ResKind::Buffer | ResKind::ImageTable) && r.dwords.len() == 4)
                            .all(|r| r.dwords.iter().all(|p| descriptor_user_proved(p, user_proof)));
                        let entries = table_store_entries(&guest, plan, slot, &bindings, &user, addr, backing_known);
                        match unproven(&mut blocked_store).map_or(entries, Err) {
                            Ok(entries) => Store::Table(entries),
                            Err(why) => {
                                table_unnamed.push((slot, why));
                                Store::Unknown("dispatch_store_image_table")
                            }
                        }
                    }
                    ResKind::Sampler => continue,
                };
                let snapshot = descriptor(slot, res, &w[..res.dwords.len().min(w.len())]);
                stores.push((slot, store, snapshot));
            }
        }
        note_carried(&mut cx.unrun, false, carried.into_inner(), &[]);
        if let Some(addr) = blocked_store {
            cx.unrun.blocked_store_word(addr);
        }
        // A flat, scratch, global-by-VGPR or GDS write has no descriptor in the plan: nothing bounds it.
        let mut unknown = super::issue::seam::Unknowns::default();
        if let Some(why) = analysed.unbounded_store {
            unknown.get_or_insert(why);
        }
        // Only a single, completely resolved output can bound the skipped dispatch on its own.
        let sole = stores.len() == 1 && analysed.unbounded_store.is_none();
        // Count the original plan too: a dropped V#, implicit store, or missing
        // descriptor must never turn the remaining images into a complete group.
        let group = group_generation.filter(|_| (2..=4).contains(&stores.len())
            && stores.iter().any(|(_, s, _)| matches!(s, Store::Image(..)))).map(|generation| {
            let mut veto = analysed.unbounded_store.or_else(|| cx.unrun.storage_group_veto());
            if program == 0 || !plan.errors.is_empty() || [REG_PGM_LO, REG_PGM_LO + 1, REG_RSRC1, REG_RSRC2,
                REG_NUM_THREAD_X, REG_NUM_THREAD_X + 1, REG_NUM_THREAD_X + 2].into_iter().any(|r| !regs.proven(Space::Sh, r))
            { veto.get_or_insert("program_or_registers"); }
            let written = plan.resources.iter().enumerate().filter(|(_, r)| r.written);
            let complete = written.clone().count() == stores.len();
            if !complete { veto.get_or_insert("omitted_store"); }
            let outputs = written.take(4).enumerate().map(|(index, (slot, res))| {
                if !complete { return (slot, None); }
                let words = match &stores[index].1 {
                    Store::Image(w, true) if res.kind == ResKind::Image && res.dwords.len() == 8 => {
                        if !res.dwords.iter().all(|p| descriptor_user_proved(p, user_proof)) {
                            veto.get_or_insert("unproven_descriptor_input");
                        }
                        Some(*w)
                    }
                    Store::Unknown(why) | Store::UnknownAt(why, _) => { veto.get_or_insert(*why); None }
                    _ => { veto.get_or_insert("not_complete_image"); None }
                };
                (slot, words)
            }).collect();
            super::issue::seam::SkippedStorageGroup { generation, outputs, veto }
        });
        let mut blockers = use_history.then(Vec::new);
        for (output, s, descriptor) in stores {
            if let Some(blockers) = &mut blockers {
                use super::resource::DestinationResolver;
                let (maybe_reach, why) = match &s {
                    Store::Buffer(r) => (Some((*r, true)), cause),
                    Store::Image(w, _) => (super::images::texture_write_span(&*cx.images, w).ok().map(|r| (r, false)),
                        cause),
                    Store::Unknown(why) => (None, *why),
                    Store::UnknownAt(why, base) => (cx.io.arena.pointer_extent(*base, true).ok()
                        .map(|len| (GuestRange { base: *base, len }, false)), *why),
                    // The set of images the table names has its own reach below (`reach_spans`), not one range.
                    Store::Table(_) => (None, "dispatch_store_image_table"),
                };
                let kind = match &s {
                    Store::Buffer(_) => "buffer",
                    Store::Image(..) => "image",
                    Store::Unknown(_) => "unknown",
                    Store::UnknownAt(..) => "unknown_at",
                    Store::Table(_) => "table",
                };
                let reaches: Vec<super::resource::Destination> = if let Store::Table(entries) = &s {
                    skipped_table_reaches(cx, at, program, output, entries, why)
                } else {
                // A store with a descriptor snapshot is decided by `classify`, and one with no base at all is unknown whatever the mark did:
                // only a store with no snapshot asks whether its own source words are unchanged (`source_stable`).
                let stable = if descriptor.is_some() || kind == "unknown" {
                    SourceStable::Whole
                } else {
                    source_stable(cx.io.arena, mark, || {
                        let res = plan.resources.get(output)?;
                        let log = std::cell::RefCell::new(Vec::new());
                        let guest = Guest { arena: cx.io.arena, stale: &self.stale, unrun: None, blanket: false, log: Some(&log), sub: cx.io.arena.submission(at.queue, at.submit), lax: None, watch: () };
                        match res.kind {
                            ResKind::Global => {
                                super::ranges::RecordedBindings::new(plan).global_range(&guest, res, &user, addr, None).ok()?;
                            }
                            ResKind::Buffer | ResKind::Image => {
                                for p in res.dwords.iter().take(8) {
                                    guest.prov(p, &user, addr).ok()?;
                                }
                            }
                            _ => return None,
                        }
                        let read = log.borrow().clone();
                        Some(read)
                    })
                };
                let unchanged = stable.holds();
                // A game map that moved under the snapshot is one retake after the map work, as the pins do (`resolve.rs`
                // `buffer_or_allocation` answers it by name); only a second change leaves the store unbounded, and the line names it.
                let mut moved = None;
                let decided = retake_after_map_work(cx, "skipped_reach", |cx| {
                    let resolver = super::resolve::ComputeDestinations {
                        arena: cx.io.arena, images: &*cx.images, verify_input: None, completed: None,
                    };
                    let decided = decide_reach(
                        descriptor.is_some(), unchanged, kind,
                        || resolver.classify(*at, descriptor.as_ref().expect("a descriptor is present when classify runs")),
                        || match &descriptor {
                            Some(descriptor) => probe_classify_unbounded(descriptor, cx.io.arena, &*cx.images),
                            None => maybe_reach.map_or("no_reach", |(r, _)| probe_backing(cx.io.arena, &*cx.images, r)),
                        },
                        || maybe_reach.map(|(r, exact)| resolver.buffer_or_allocation(r, exact)),
                    );
                    settle_reach(decided, &mut moved)
                });
                match unsettle_reach(decided, moved) {
                    Ok(reach) => vec![reach],
                    // A store wholly into bytes of a partially resident texture that hold no memory: the device drops it (the same rule as
                    // `store_runs` for a dispatch that runs), so it reaches nothing and the history is given no blocker for it.
                    Err((_, detail)) if detail == super::resolve::DEVICE_VALUE_STORE => {
                        device_value_store_line(at, program, output as u32, kind);
                        Vec::new()
                    }
                    Err((branch, detail)) => {
                        // A store bounded to several parts (a partially resident texture's aperture with the device's value between them)
                        // blocks exactly those parts, not every read (n20xq item 2).
                        if let Some(parts) = bounded_parts(cx, branch, detail, maybe_reach) {
                            parts
                        } else {
                            let moved_fields;
                            // An image table whose entries could not be read says why (its descriptor snapshot has no extent of its own).
                            let detail = if let Some(&(_, reason)) = table_unnamed.iter().find(|(slot, _)| *slot == output) {
                                reason
                            } else if branch == "unchanged_false_no_descriptor" {
                                moved_fields = unchanged_detail(mark, cx.io.arena.range_mark(), stable);
                                moved_fields.as_str()
                            } else if branch == "store_unknown" {
                                store_unknown_reach(why)
                            } else {
                                detail
                            };
                            unbounded_blocker_line(at, program, output as u32, kind, branch, detail, why);
                            vec![super::resource::Destination::Unbounded]
                        }
                    }
                }
                };
                // The snapshot of a table's pointer words names no one image: its set is the reach (`skipped_table_reaches`).
                let descriptor = if kind == "table" { None } else { descriptor };
                store_blockers(at, output as u32, descriptor, reaches, why, blockers);
            }
            match s {
                Store::Buffer(r) => cx.unrun.note(r),
                Store::Image(w, complete) => {
                    let t = Tsharp::decode(&w);
                    if sole && complete {
                        cx.images.refused_storage_write(&t);
                    } else if let Some(group) = &group {
                        cx.images.refused_storage_group(&t, group);
                    } else {
                        cx.images.refused_write_levels(t.base, super::images::view_range(&t).0, super::images::view_range(&t).1, super::images::texture_layers(&w));
                    }
                    cx.images.unrun_texture_write(&w);
                    cx.unrun.taint_image(t.base, super::issue::taint::ALL);
                    match super::images::texture_write_span(&*cx.images, &w) {
                        Ok(r) => cx.unrun.note_image(r),
                        Err(why) => {
                            unknown.get_or_insert(why);
                        }
                    }
                }
                // The images an image table names (n20xq item 3): each is a store of that image, as an image store through one T# is.
                Store::Table(entries) => {
                    for w in &entries {
                        if super::images::is_unbound(w) {
                            continue;
                        }
                        let t = Tsharp::decode(w);
                        if t.base == 0 {
                            unknown.get_or_insert("dispatch_store_image_table");
                            continue;
                        }
                        cx.images.refused_write_levels(t.base, super::images::view_range(&t).0, super::images::view_range(&t).1, super::images::texture_layers(w));
                        cx.images.unrun_texture_write(w);
                        cx.unrun.taint_image(t.base, super::issue::taint::ALL);
                        match super::images::texture_write_span(&*cx.images, w) {
                            Ok(r) => cx.unrun.note_image(r),
                            Err(why) => {
                                unknown.get_or_insert(why);
                            }
                        }
                    }
                }
                Store::Unknown(why) => {
                    unknown.get_or_insert(why);
                }
                // Bound possible game writes by the live mapping. Host binding
                // limits and pending labels give no proof of a smaller reach.
                Store::UnknownAt(why, base) => {
                    let arena = cx.io.arena;
                    unknown.bounded(&mut cx.unrun, why, base, || arena.pointer_extent(base, true));
                }
            }
        }
        if let Some(mut blockers) = blockers {
            if let Some(why) = analysed.unbounded_store {
                unbounded_blocker_line(at, program, u32::MAX, "code", "analysed_unbounded_store", why, why);
                blockers.push(super::resource::Blocker::Possible(super::resource::UnresolvedDestination {
                    at: *at, output: u32::MAX, descriptor: None,
                    reach: super::resource::Destination::Unbounded, inputs: Arc::from([]), why,
                }));
            }
            // The history must accept every possible output of this command before the book may narrow by destination:
            // the count of blockers registered for `at` is the count the book expects (`UnrunBook::track_destinations`).
            let outputs = blockers.len();
            if !blockers.is_empty() {
                match cx.images.with_history(&mut |history| {
                    for blocker in blockers.drain(..) {
                        history.block(blocker)?;
                    }
                    Ok(())
                }) {
                    Err(why) => { unknown.get_or_insert(why); }
                    Ok(()) => cx.unrun.track_destinations(*at, outputs),
                }
            }
        }
        // One command, one unknown: the first thing about it that cannot be bounded.
        unknown.raise_on(&mut cx.unrun);
    }
}

impl<C: allwhy::Census, P: PicturePolicy, W: allwhy::what_if::Policy> SeamCompute<C, P, W> {
    fn dispatch_with<const ALL_WHY: bool, const WHAT_IF: bool>(&mut self, at: &At, d: &DispatchPacket, program: u64, regs: &Regs, cx: &mut Ctx<'_>, mut evidence: Option<&mut allwhy::Evidence>, shadow: Option<&mut ShadowScope>, watch: impl Watch) -> Verdict {
        let mut trace = ShadowTrace::<WHAT_IF>::new(shadow, *at);
        if ALL_WHY {
            self.observe(at, d, program, regs, cx, evidence.as_deref_mut().expect("run-all evidence"), &mut trace);
        }
        let mut notes = Vec::new();
        cx.unrun.taint_begin();
        let mut key_use = None;
        let mut pair_trace = if !ALL_WHY && !WHAT_IF {
            self.live_pair_trace.filter(|_| !cx.unrun.run_all()).and_then(|config| config.explicit(at, program))
        } else {
            None
        };
        let result = self.run_observation::<ALL_WHY, WHAT_IF>(
            at, d, program, regs, cx, &mut notes, evidence.as_deref_mut(), &mut trace, watch, &mut key_use, &mut pair_trace,
        );
        if let Some(pair) = pair_trace {
            pair.report(at, d, program, &result);
        }
        if C::ENABLED && !ALL_WHY && !WHAT_IF && let (Some(selected), Some(trace_keys)) = (key_use, &self.replay_keys) {
            trace_keys.report(at, program, selected, &result);
        }
        if WHAT_IF {
            if let Some(scope) = trace.scope() && let Some(selected) = scope.translation_compute.take() {
                let substitute = selected.substitute.or_else(|| cx.unrun.tainted_now().then_some("compute_resource_substitute"));
                match &result {
                    // Recording already took its selection. A successful selection still here was accepted as zero work.
                    Ok(()) => allwhy::what_if::translation_seal::admitted_compute(
                        scope, *at, cx.shaders, &selected.id, selected.form(), substitute, selected.shader,
                    ),
                    Err(why) => allwhy::what_if::translation_seal::stopped_selected_compute(
                        scope, *at, cx.shaders, &selected.id, why.verdict, selected.form(), selected.shader, substitute,
                    ),
                }
            }
            let route = if shader_en_clear_noop(d.initiator) && !d.predicated {
                Some("shader_enable_clear")
            } else if result.is_ok() {
                Some("zero_work")
            } else {
                None
            };
            trace.close_recording(route);
        }
        if ALL_WHY {
            let evidence = evidence.as_mut().expect("run-all evidence");
            if let Some(taint) = cx.unrun.taint() {
                evidence.taints(&taint.cur);
            }
            if result.is_err() && cx.unrun.run_all() {
                // The later bind or record refused before these word reads reached the taint log.
                for &(_, kind) in self.lax.borrow().iter() {
                    evidence.taint_name(kind, kind == refusal::UNRUN_WRITER_READ);
                    if let Some(s) = super::issue::taint::stand_in_of_lax(kind) {
                        evidence.stand_in(s.hole, &format!("{}{name}", super::issue::taint::STAND_IN, name = s.name));
                    }
                }
            }
        }
        match result {
            Ok(()) => {
                // `--run-all`: it ran; with a reason found it is tainted, and what it wrote is tainted for later readers (as the
                // book keeps what a skipped dispatch would have written).
                if cx.unrun.tainted_now() {
                    cx.unrun.taint_finish(at.cmd());
                    // (Only the replay books a tainted command as if it was skipped. A live command ran, and publishes its writes.)
                    if cx.unrun.run_all() {
                        self.note_writes(at, program_address(regs), program, regs, cx, "dispatch_store_tainted");
                    }
                }
                for h in notes {
                    cx.io.holes.hole(h);
                }
                Verdict::Done
            }
            Err(why) => {
                // What was found for it as tainted is dropped: it does not run (the survey names its reasons).
                cx.unrun.taint_discard();
                // Report only, before its own unknown writes are booked: every other reason it fails for.
                let reasons = (cx.unrun.is_replay() && cx.io.holes.wants_reasons()).then(|| self.survey(at, d, program, regs, cx, &why));
                cx.io.holes.hole(Hole { name: why.hole.clone(), addr: why.addr.unwrap_or(at.packet), at: Some(*at), area: None, detail: why.detail, span: why.span });
                if let Some(r) = reasons {
                    cx.io.holes.also(r);
                }
                // Nothing of it was recorded: what it would have written goes on the walk's book.
                self.note_writes(at, program_address(regs), program, regs, cx, why.verdict);
                why.verdict()
            }
        }
    }
}

impl<C: allwhy::Census, P: PicturePolicy, W: allwhy::what_if::Policy> DispatchConsumer for SeamCompute<C, P, W> {
    fn take_table_census(&mut self) -> Option<TableExtentCounts> { self.table_census.take() }

    fn what_if_group_limits(&self) -> Option<[u32; 3]> { Some(self.gpu.max_group_count()) }

    fn what_if_resource_specs(&self, at: &At, regs: &Regs, cx: &Ctx<'_>, plan: &Plan) -> Vec<ReplayResourceSpec> {
        self.what_if_specs(at, regs, cx, plan)
    }

    fn what_if_compute_specs(
        &self, at: &At, program: u64, regs: &Regs, cx: &Ctx<'_>,
    ) -> Result<WhatIfComputeResources, WhatIfComputeInputError> {
        use WhatIfComputeInputError::{Absent, Refused};
        let rsrc2 = regs.get(Space::Sh, REG_RSRC2);
        let users = (rsrc2 >> 1) & 0x1f;
        if users > MAX_USER_SGPRS {
            return Err(Refused(refusal::USER_SGPR_OVER_16));
        }
        if (0..users).any(|i| !regs.proven(Space::Sh, REG_USER_DATA + i)) {
            return Err(Absent("compute_store_user_sgprs_unproved"));
        }
        let input_error = |why: Why| {
            let name = intern_name(&why.hole);
            match why.verdict {
                refusal::PGM_UNREADABLE | refusal::DESC_NOT_PROVEN | refusal::DESC_UNRESOLVED
                | refusal::DESC_GPU_WRITTEN_LOAD | refusal::UNRUN_WRITER_READ | hole::ARENA_GAP
                | "unknown:image_table_format:device_offer" => Absent(name),
                _ => Refused(name),
            }
        };
        let arena = cx.io.arena;
        let analysed = self.observed_plan(arena, program, program_address(regs), rsrc2, tid_seeds(regs))
            .map_err(input_error)?;
        let (mut specs, needs_addresses) = self.dispatch_specs_of::<true>(arena, cx.unrun.book(), at, regs, &analysed, false)
            .map_err(input_error)?;
        let mut arrayed_2d = Vec::new();
        for (i, (spec, res)) in specs.iter_mut().zip(&analysed.plan.resources).enumerate() {
            match res.kind {
                ResKind::Global => *spec = Some(ResSpec::Global),
                ResKind::Sampler => *spec = Some(ResSpec::Sampler),
                ResKind::Image if matches!(spec, Some(ResSpec::Image { dim: ImageDim::D2, .. }))
                    && analysed.mimg.get(&i).is_some_and(|f| rdna::translate::array_view_of_2d(ImageDim::D2, f)) => arrayed_2d.push(i),
                _ => {}
            }
        }
        Ok(WhatIfComputeResources { specs, needs_addresses, arrayed_2d })
    }

    fn what_if_image_specs(&self, at: &At, regs: &Regs, cx: &Ctx<'_>, plan: &Plan, user_sgprs: u32) -> Result<Vec<Option<ResSpec>>, super::issue::seam::WhatIfImageSpecError> {
        use super::issue::seam::WhatIfImageSpecError::{Refused, Unavailable};

        let user: Vec<_> = (0..user_sgprs).map(|index| {
            let reg = REG_USER_DATA + index;
            regs.proven(Space::Sh, reg).then(|| regs.get(Space::Sh, reg))
                .ok_or(Unavailable("compute_specialization_user_sgpr_unproved"))
        }).collect::<Result<_, _>>()?;
        let code_base = program_address(regs);
        let arena = cx.io.arena;
        let guest = super::guest::GuestReader::<true> {
            arena, stale: &self.stale, unrun: cx.unrun.book(), blanket: true, log: None,
            sub: arena.submission(at.queue, at.submit), lax: None, watch: (),
        };
        let bindings = super::ranges::RecordedBindings::new(plan);
        let unread = |why: Why| Unavailable(intern_name(&why.hole));
        plan.resources.iter().enumerate().map(|(i, res)| {
            match res.kind {
                ResKind::ImageTable => {
                    let source = prove_table_source::<true, ()>(&guest, plan, i, &bindings, &user, code_base)
                        .map_err(unread)?;
                    match read_table(&guest, source, true).map_err(unread)? {
                        TableRead::Cpu(entries, _) => common_table_spec(&entries)
                            .map(Some).map_err(|name| if name == "image_table_no_entry" { Unavailable(name) } else { Refused(name) }),
                        TableRead::Device(_) => Err(Unavailable("compute_specialization_device_image_table_unobserved")),
                    }
                }
                ResKind::Image if res.dwords.len() != 8 => Err(Unavailable("compute_specialization_image_descriptor_dwords_unproved")),
                ResKind::Image => {
                    let words = dispatch_descriptor(&guest, res, &user, code_base).map_err(unread)?
                        .ok_or(Unavailable("compute_specialization_device_image_descriptor_unobserved"))?;
                    image_spec(&Tsharp::decode(&words)).map(Some).map_err(Refused)
                }
                _ => Ok(None),
            }
        }).collect()
    }

    fn begin_frame(&mut self) {
        self.new_frame();
    }

    fn dispatch(&mut self, at: &At, d: &DispatchPacket, program: u64, regs: &Regs, cx: &mut Ctx<'_>) -> Verdict {
        self.dispatch_with::<false, false>(at, d, program, regs, cx, None, None, ())
    }

    fn dispatch_observed(&mut self, at: &At, d: &DispatchPacket, program: u64, regs: &Regs, cx: &mut Ctx<'_>, evidence: &mut allwhy::Evidence) -> Verdict {
        self.dispatch_with::<true, false>(at, d, program, regs, cx, Some(evidence), None, ())
    }

    fn dispatch_what_if(&mut self, at: &At, d: &DispatchPacket, program: u64, regs: &Regs, cx: &mut Ctx<'_>, evidence: &mut allwhy::Evidence, shadow: &mut ShadowScope) -> Verdict {
        let mut range_scope = shadow.range_call_scope();
        let capture = allwhy::what_if::wifrange::Capture::native(*at, &mut range_scope, cx.io.rec.write_epoch());
        capture.stage("compute");
        let verdict = self.dispatch_with::<true, true>(at, d, program, regs, cx, Some(evidence), Some(shadow), &capture);
        shadow.append_range_checks(*at, range_scope);
        verdict
    }

    fn what_if_binding_ranges(&mut self, at: &At, d: &DispatchPacket, program: u64, regs: &Regs, cx: &mut Ctx<'_>, capture: &allwhy::what_if::wifrange::Capture<'_>) {
        self.binding_ranges_for_dispatch(at, d, program, regs, cx, capture);
    }

    fn skipped_before(&mut self, at: &At, addr: u64, regs: &Regs, why: &'static str, cx: &mut Ctx<'_>) {
        self.note_writes(at, addr, 0, regs, cx, why);
    }

    /// A dispatch whose program identified and whose packet did not decode writes what that program writes: its plan is the
    /// registered program's (`program`: the content hash a code read must match), not the shortest prefix of the code at the address
    /// that decodes (`program` 0, which cuts a longer program at its first end and so notes fewer writes than it makes).
    fn packet_refused_before(&mut self, at: &At, addr: u64, program: u64, regs: &Regs, why: &'static str, cx: &mut Ctx<'_>) {
        self.note_writes(at, addr, program, regs, cx, why);
    }

    /// Reads the frame's watchdog slots back once. A slot whose first dword is not 0 holds a stopped loop: the
    /// translation counts each stopped invocation there and stores its program address (`LOOP_LIMIT`'s record).
    /// (Only in a build with the `loop-watchdog` feature: a default build reads nothing back.)
    /// Also reports, once, how many more times each texel buffer refusal already logged this frame was refused (`fmtbuf::RefusalLog`).
    #[cfg_attr(not(feature = "loop-watchdog"), allow(unused_variables))]
    fn frame_end(&mut self, cx: &mut Ctx<'_>) {
        self.log_texel_repeats();
        #[cfg(feature = "loop-watchdog")]
        let _ = self.read_watchdog(cx);
    }

    #[cfg(feature = "loop-watchdog")]
    fn frame_end_with_fence(&mut self, cx: &mut Ctx<'_>, shadow: &mut ShadowScope) -> Option<(At, Result<(), &'static str>)> {
        self.log_texel_repeats();
        self.read_watchdog_replay(cx, Some(shadow))
    }
}

impl<C: allwhy::Census, P: PicturePolicy, W: allwhy::what_if::Policy> SeamCompute<C, P, W> {
    fn log_texel_repeats(&self) {
        for (detail, n) in self.texel_log.borrow_mut().repeats() {
            crate::info!("DISPATCH texel buffer refused again {n} times this frame {detail}");
        }
    }
}

#[cfg(any(test, feature = "loop-watchdog"))]
impl<C: allwhy::Census, P: PicturePolicy, W: allwhy::what_if::Policy> SeamCompute<C, P, W> {
    pub(super) fn read_watchdog(&mut self, cx: &mut Ctx<'_>) -> Option<(At, Result<(), &'static str>)> {
        self.read_watchdog_replay(cx, None)
    }

    pub(super) fn read_watchdog_replay(&mut self, cx: &mut Ctx<'_>, shadow: Option<&mut ShadowScope>) -> Option<(At, Result<(), &'static str>)> {
        let first = *self.watchdog.first()?;
        let mut bytes = vec![0u8; self.watchdog.len() * WATCHDOG_SLOT_BYTES as usize];
        let read = self.gpu.watchdog().and_then(|buffer| {
            let source = BufRef { buffer, offset: 0, len: bytes.len() as u64 };
            if let Some(shadow) = shadow {
                let mut evaluation = shadow.compute_device_evaluation(first, cx.io.rec.write_epoch(), dispatch_seal::WATCHDOG_FENCE);
                dispatch_seal::read_watchdog_fence(&mut evaluation, cx.io.rec, source, &mut bytes)
            } else {
                dispatch_seal::read_watchdog_fence(&mut Evaluation::off(), cx.io.rec, source, &mut bytes)
            }
        });
        if read.is_err() {
            cx.io.holes.hole(Hole::new(LOOP_WATCHDOG_UNREAD, 0));
            return Some((first, read));
        }
        for (at, slot) in self.watchdog.iter().zip(bytes.chunks_exact(WATCHDOG_SLOT_BYTES as usize)) {
            let word = |i: usize| u32::from_le_bytes([slot[4 * i], slot[4 * i + 1], slot[4 * i + 2], slot[4 * i + 3]]);
            if word(0) != 0 {
                cx.io.holes.hole(Hole { name: LOOP_WATCHDOG_STOPPED.to_string(), addr: word(1) as u64 | (word(2) as u64) << 32, at: Some(*at), area: None, detail: None, span: None });
            }
        }
        Some((first, read))
    }
}

// ---------------------------------------------------------------------------------------------
// The device side
// ---------------------------------------------------------------------------------------------

/// `CsGpu` on the process's Vulkan device: shader objects, push descriptors, and one buffer the SGPR blocks of
/// the frame are copied into (`vkCmdUpdateBuffer`, in the command stream's own order).
pub struct VkGpu {
    shaders: ash::ext::shader_object::Device,
    ring: Option<(vk::Buffer, vk::DeviceMemory)>,
    at: u64,
    /// The frame's ordinary (non-push) descriptor sets (`setpool`).
    sets: super::setpool::SetPool,
    /// The loop watchdog's buffer (`WATCHDOG_SLOTS` slots), made once.
    #[cfg(feature = "loop-watchdog")]
    watchdog: Option<(vk::Buffer, vk::DeviceMemory)>,
    /// The command buffer and recording the bindless table is bound as set 0 of, for the compute bind point.
    table_in: Option<(vk::CommandBuffer, u64)>,
    /// The descriptor resolver of the dispatches' GPU-written descriptor words.
    resolver: super::resolve::Resolver,
    lookup: Option<super::resolve::validation::SharedLookup>,
    /// The host-visible ring of the blocks the resolver completes (made at the first use), its mapping and fill.
    host_ring: Option<(vk::Buffer, vk::DeviceMemory, HostMap)>,
    host_at: u64,
    /// The zero page of the programs that read their buffers by address (made at the first use, zeroed in the stream).
    zero: Option<(vk::Buffer, vk::DeviceMemory, u64)>,
}

/// A pointer to a mapping the lane owns (written by the one thread that records).
struct HostMap(*mut u8);
// SAFETY: the mapping belongs to the lane's ring; only the recording thread writes through it.
unsafe impl Send for HostMap {}

/// Bytes of the zero page: covers the widest access (16 bytes) and then some.
const ZERO_PAGE_BYTES: u64 = 4096;

impl VkGpu {
    pub fn new() -> VkGpu {
        let c = crate::gpu::vk::ctx();
        VkGpu { shaders: ash::ext::shader_object::Device::new(&c.instance, &c.device), ring: None, at: 0, sets: Default::default(), #[cfg(feature = "loop-watchdog")] watchdog: None, table_in: None, resolver: super::resolve::Resolver::new(), lookup: None, host_ring: None, host_at: 0, zero: None }
    }

    /// Whether a block of `bytes` fits in what is left of the rings a dispatch fills: the device ring (`upload`), the host ring of
    /// the blocks the resolver completes (`upload_resolved`) and, below half full, the resolver's job and argument rings.
    pub(super) fn fits(&self, bytes: u64) -> bool {
        self.at.next_multiple_of(SGPR_ALIGN) + bytes <= SGPR_RING_BYTES && self.host_at.next_multiple_of(SGPR_ALIGN) + bytes <= SGPR_RING_BYTES && !self.resolver.pressed()
    }

    #[inline]
    fn ring<P: rdna::seal::EvaluationPolicy>(&mut self, evaluation: &mut Evaluation<'_, P>) -> Result<vk::Buffer, &'static str> {
        if let Some((b, _)) = self.ring {
            return Ok(b);
        }
        // Addressable and a storage buffer: the descriptor check (`resolve.rs`) zeroes words of a block through its address.
        let c = crate::gpu::vk::ctx();
        // A device that cannot bind the block window is stopped by name here, once, never given a clipped window.
        if let Some(name) = crate::gpu::offer::current().and_then(|o| o.sgpr_window_with(evaluation)) {
            return Err(name);
        }
        let (buffer, memory, _) = c
            .device_buffer_addressed(SGPR_RING_BYTES, vk::BufferUsageFlags::UNIFORM_BUFFER | vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST)
            .map_err(|_| refusal::SGPR_RING_FULL)?;
        self.ring = Some((buffer, memory));
        Ok(buffer)
    }
}

impl VkGpu {
    fn upload_device<P: rdna::seal::EvaluationPolicy>(&mut self, cb: vk::CommandBuffer, words: &[u32], evaluation: &mut Evaluation<'_, P>) -> Result<(vk::Buffer, u64), &'static str> {
        let buffer = self.ring(evaluation)?;
        let bytes = words.len() as u64 * 4;
        let at = super::sgprring::place(self.at, bytes, SGPR_RING_BYTES, Some(SGPR_WINDOW_BYTES))?;
        let c = crate::gpu::vk::ctx();
        unsafe {
            let data = std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), words.len() * 4);
            c.device.cmd_update_buffer(cb, buffer, at, data);
            let barrier = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::UNIFORM_READ | vk::AccessFlags::SHADER_READ);
            c.device.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::COMPUTE_SHADER, vk::DependencyFlags::empty(), &[barrier], &[], &[]);
        }
        self.at = at + bytes;
        Ok((buffer, at))
    }

    fn upload_host<P: rdna::seal::EvaluationPolicy>(&mut self, words: &[u32], evaluation: &mut Evaluation<'_, P>) -> Result<(vk::Buffer, u64), &'static str> {
        let c = crate::gpu::vk::ctx();
        if self.host_ring.is_none() {
            if let Some(name) = crate::gpu::offer::current().and_then(|o| o.sgpr_window_with(evaluation)) {
                return Err(name);
            }
            // Addressable (the kernel writes the block through its address), uniform and storage like the device ring.
            let (b, m, p) = c.host_buffer(SGPR_RING_BYTES, vk::BufferUsageFlags::UNIFORM_BUFFER | vk::BufferUsageFlags::STORAGE_BUFFER).map_err(|_| refusal::SGPR_RING_FULL)?;
            self.host_ring = Some((b, m, HostMap(p)));
        }
        let (buffer, _, map) = self.host_ring.as_ref().expect("made above");
        let bytes = words.len() as u64 * 4;
        let at = super::sgprring::place(self.host_at, bytes, SGPR_RING_BYTES, None)?;
        // SAFETY: `[at, at + bytes)` is inside the mapping (checked above) and no earlier block of the frame overlaps it.
        unsafe { std::ptr::copy_nonoverlapping(words.as_ptr().cast::<u8>(), map.0.add(at as usize), bytes as usize) };
        self.host_at = at + bytes;
        Ok((*buffer, at))
    }
}

impl Default for VkGpu {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for VkGpu {
    fn drop(&mut self) {
        #[cfg(feature = "loop-watchdog")]
        let held = [self.ring.take(), self.watchdog.take(), self.host_ring.take().map(|(b, m, _)| (b, m)), self.zero.take().map(|(b, m, _)| (b, m))];
        #[cfg(not(feature = "loop-watchdog"))]
        let held = [self.ring.take(), self.host_ring.take().map(|(b, m, _)| (b, m)), self.zero.take().map(|(b, m, _)| (b, m))];
        // The device must be idle before any destroy (Vulkan, vkDestroyBuffer valid usage; `compute/teardown.rs`); the `sets` and
        // `resolver` fields drop after this body, so this one wait covers them too.
        let c = crate::gpu::vk::ctx();
        teardown::teardown(|| c.wait_idle(), held, |b, m| unsafe {
            c.device.destroy_buffer(b, None);
            c.device.free_memory(m, None);
        });
    }
}

/// Zeroes the zero page (`ZERO_PAGE_BYTES` of `buffer`) in a submission of its own and waits for it, once, when the page is made. A page whose
/// fill sat in the first command buffer that asked for it would stay unfilled if that buffer were never submitted (a recorder torn down, a frame
/// given up) and would not be ordered before a batch of another queue that reads it first. Here the page is complete before any command buffer
/// can name its address, so every later read, on any queue, finds zeros (Vulkan, `vkCmdFillBuffer`: a transfer write; the barrier makes it
/// visible to every later read, synchronization2 `VkMemoryBarrier2` TRANSFER_WRITE to MEMORY_READ, and the fence wait orders the submissions that
/// follow). Cost: once per `VkGpu`, one small submission and a wait; nothing per frame, per dispatch or per submission after it.
fn fill_zero_once(buffer: vk::Buffer) -> Result<(), String> {
    use crate::gpu::native_frame::hostlife::vk_lost;
    let c = crate::gpu::vk::ctx();
    unsafe {
        let pool = c.device.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(c.queue_family).flags(vk::CommandPoolCreateFlags::TRANSIENT), None).map_err(vk_lost("vkCreateCommandPool")).map_err(|e| e.to_string())?;
        let done = (|| -> Result<(), String> {
            let cb = c.device.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1)).map_err(vk_lost("vkAllocateCommandBuffers")).map_err(|e| e.to_string())?[0];
            c.device.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).map_err(vk_lost("vkBeginCommandBuffer")).map_err(|e| e.to_string())?;
            let mb = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .dst_access_mask(vk::AccessFlags2::MEMORY_READ)];
            c.device.cmd_fill_buffer(cb, buffer, 0, ZERO_PAGE_BYTES, 0);
            c.device.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&mb));
            c.device.end_command_buffer(cb).map_err(vk_lost("vkEndCommandBuffer")).map_err(|e| e.to_string())?;
            let fence = c.device.create_fence(&vk::FenceCreateInfo::default(), None).map_err(vk_lost("vkCreateFence")).map_err(|e| e.to_string())?;
            let waited = c.submit(cb, &[], &[], fence).and_then(|()| c.device.wait_for_fences(&[fence], true, 120_000_000_000).map_err(vk_lost("vkWaitForFences")).map_err(|e| e.to_string()));
            c.device.destroy_fence(fence, None);
            waited
        })();
        c.device.destroy_command_pool(pool, None);
        done
    }
}

/// The storage-binding ceiling `place` refuses over (`buffer_over_device_range`): `VkPhysicalDeviceLimits.maxStorageBufferRange`
/// as the device reports it, read through the window seam (`WinDevice::max_storage_range`) so the compute lane and the windows act on
/// one device fact. Vulkan spec, `maxStorageBufferRange`: "the maximum value that can be specified in the range member of any
/// VkDescriptorBufferInfo structures passed to a call to vkUpdateDescriptorSets for descriptors of type
/// VK_DESCRIPTOR_TYPE_STORAGE_BUFFER or VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC". Nothing is keyed to a card, a vendor or a driver.
/// Cost: one limit read per fixed storage binding (a field of the cached limits), no allocation, no device call.
pub(super) fn device_max_range(dev: &dyn super::live::winhost::WinDevice) -> u64 {
    dev.max_storage_range()
}

/// SAFETY: the caller supplies a recording compute command buffer, the
/// bound shader or pipeline, and a validated launch and indirect buffer.
#[inline(always)]
unsafe fn record_vulkan_launch(device: &ash::Device, cb: vk::CommandBuffer, layout: vk::PipelineLayout, launch: Launch) {
    unsafe {
        match launch {
            Launch::Direct(groups) => device.cmd_dispatch(cb, groups[0], groups[1], groups[2]),
            Launch::Base { start, count } => device.cmd_dispatch_base(cb, start[0], start[1], start[2], count[0], count[1], count[2]),
            Launch::Tail { start, count, partial } => {
                // The word is at byte 4 of the fixed push range (`ring::PUSH_CS_PARTIAL`); `push_fixed` wrote 0 there, and the sub-launches without
                // a last group come first, so a push is made only to change it. Every stage of the range (vkCmdPushConstants).
                let mut current = 0u32;
                for (base, n, word) in tail_split(start, count, partial) {
                    if word != current {
                        device.cmd_push_constants(cb, layout, super::bindless::push_range()[0].stage_flags, rc::PUSH_CS_PARTIAL, &word.to_le_bytes());
                        current = word;
                    }
                    device.cmd_dispatch_base(cb, base[0], base[1], base[2], n[0], n[1], n[2]);
                }
            }
            Launch::Indirect { buffer, offset, word } => {
                if word != 0 {
                    device.cmd_push_constants(cb, layout, super::bindless::push_range()[0].stage_flags, rc::PUSH_CS_PARTIAL, &word.to_le_bytes());
                }
                device.cmd_dispatch_indirect(cb, buffer, offset)
            }
        }
    }
}

impl CsGpu for VkGpu {
    fn guard_dispatch_bindings(
        &mut self, io: &mut Io<'_>, cb: vk::CommandBuffer, resolver: super::resource::Operation,
        consumer: super::resource::Operation, groups: [u32; 3], inputs: &[super::resource::Input],
        jobs: &[Job], runs: &DeviceRuns, ring: u64,
    ) -> Result<super::resolve::validation::GuardedWork, &'static str> {
        use super::resolve::validation::{GuardArgs, guard_work};
        let result = guard_work(&mut self.lookup, &mut self.resolver, io, cb, resolver, consumer,
            GuardArgs::Dispatch(groups), inputs, &[], jobs, runs, ring);
        self.table_in = None;
        result
    }

    fn dispatch_guarded(
        &mut self, cb: vk::CommandBuffer, object: &ComputeObject, guard: super::resolve::validation::GuardedWork,
    ) -> Result<(), &'static str> {
        let super::resource::BindingProof::Dynamic(ticket) = guard.proof else { return Err("lookup_wrong_consumer") };
        if !object.bindless { return Err("lookup_binding_layout_unproved"); }
        // The fixed bind table and push constants were rebound after the guard.
        unsafe {
            crate::gpu::vk::defer::bind_shaders(cb, self.shaders.fp(), &[vk::ShaderStageFlags::COMPUTE], &[object.shader]);
            guard.indirect.record(&mut guard.storage.lock(), cb, ticket.consumer)
        }
    }

    fn max_group_count(&self) -> [u32; 3] {
        crate::gpu::vk::ctx().limits.max_compute_work_group_count
    }

    fn storage_align(&self) -> u64 {
        crate::gpu::vk::ctx().limits.min_storage_buffer_offset_alignment.max(4)
    }

    fn null_storage(&self) -> bool {
        crate::gpu::vk::ctx().null_descriptor
    }

    fn max_range(&self) -> u64 {
        device_max_range(&super::live::winhost::VkDevice)
    }

    fn upload(&mut self, cb: vk::CommandBuffer, words: &[u32]) -> Result<(vk::Buffer, u64), &'static str> {
        self.upload_device(cb, words, &mut Evaluation::off())
    }

    fn upload_replay(
        &mut self, cb: vk::CommandBuffer, words: &[u32], resolved: bool,
        evaluation: &mut Evaluation<'_, rdna::seal::On>,
    ) -> Result<(vk::Buffer, u64), &'static str> {
        if resolved { self.upload_host(words, evaluation) } else { self.upload_device(cb, words, evaluation) }
    }

    fn dispatch(&mut self, cb: vk::CommandBuffer, object: &ComputeObject, descs: &[Desc], launch: Launch) -> Result<(), &'static str> {
        let c = crate::gpu::vk::ctx();
        let mut buffers = vec![vk::DescriptorBufferInfo::default(); descs.len()];
        let mut images = vec![vk::DescriptorImageInfo::default(); descs.len()];
        // The arrays of an image table and a per-mip storage image: their descriptors, by the descriptor's index.
        let mut arrays: Vec<Vec<vk::DescriptorImageInfo>> = vec![Vec::new(); descs.len()];
        for (i, d) in descs.iter().enumerate() {
            match *d {
                Desc::Uniform { buffer, offset, range, .. } | Desc::Storage { buffer, offset, range, .. } => {
                    buffers[i] = vk::DescriptorBufferInfo { buffer, offset, range };
                }
                Desc::Sampled { view, layout, .. } => images[i] = vk::DescriptorImageInfo { sampler: vk::Sampler::null(), image_view: view, image_layout: layout },
                Desc::StorageImage { view, .. } => images[i] = vk::DescriptorImageInfo { sampler: vk::Sampler::null(), image_view: view, image_layout: LAYOUT_WRITE },
                Desc::SampledTable { views, layouts, .. } => {
                    arrays[i] = views.iter().zip(layouts.iter()).map(|(&image_view, &image_layout)| vk::DescriptorImageInfo { sampler: vk::Sampler::null(), image_view, image_layout }).collect();
                }
                Desc::StorageMips { views, .. } => {
                    arrays[i] = views.iter().map(|&image_view| vk::DescriptorImageInfo { sampler: vk::Sampler::null(), image_view, image_layout: LAYOUT_WRITE }).collect();
                }
                Desc::Sampler { sampler, .. } => images[i] = vk::DescriptorImageInfo { sampler, image_view: vk::ImageView::null(), image_layout: vk::ImageLayout::UNDEFINED },
            }
        }
        let writes: Vec<vk::WriteDescriptorSet> = descs
            .iter()
            .enumerate()
            .map(|(i, d)| {
                let w = vk::WriteDescriptorSet::default().descriptor_count(1);
                match *d {
                    Desc::Uniform { binding, .. } => w.dst_binding(binding).descriptor_type(vk::DescriptorType::UNIFORM_BUFFER).buffer_info(std::slice::from_ref(&buffers[i])),
                    Desc::Storage { binding, .. } => w.dst_binding(binding).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(std::slice::from_ref(&buffers[i])),
                    Desc::Sampled { binding, .. } => w.dst_binding(binding).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).image_info(std::slice::from_ref(&images[i])),
                    Desc::StorageImage { binding, .. } => w.dst_binding(binding).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(std::slice::from_ref(&images[i])),
                    Desc::SampledTable { binding, .. } => w.dst_binding(binding).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).image_info(&arrays[i]),
                    Desc::StorageMips { binding, .. } => w.dst_binding(binding).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&arrays[i]),
                    Desc::Sampler { binding, .. } => w.dst_binding(binding).descriptor_type(vk::DescriptorType::SAMPLER).image_info(std::slice::from_ref(&images[i])),
                }
            })
            .collect();
        // A push layout takes the writes as they are; any other is written into a set allocated for this dispatch (a table's
        // 64 sampled images and a storage image's 16 views do not fit the push limit).
        let set = if object.push || object.bindless { None } else { Some(self.sets.set_for(object.set_layout)?) };
        unsafe {
            crate::gpu::vk::defer::bind_shaders(cb, self.shaders.fp(), &[vk::ShaderStageFlags::COMPUTE], &[object.shader]);
            // A bindless program's own set is set 1 (set 0 is the table). A plain program's push set 0 is no table: the set
            // bound there before is disturbed (Vulkan, "Pipeline Layout Compatibility").
            let at_set = if object.bindless { tr::PUSH_SET } else { 0 };
            if !object.bindless {
                self.table_in = None;
            }
            match set {
                // The fixed layout has no set 1: nothing to push.
                None if object.bindless => {}
                None => c.push_descriptors(cb, vk::PipelineBindPoint::COMPUTE, object.pipeline_layout, at_set, &writes),
                Some(set) => {
                    let writes: Vec<vk::WriteDescriptorSet> = writes.into_iter().map(|w| w.dst_set(set)).collect();
                    c.device.update_descriptor_sets(&writes, &[]);
                    c.device.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, object.pipeline_layout, at_set, &[set], &[]);
                }
            }
            record_vulkan_launch(&c.device, cb, object.pipeline_layout, launch);
        }
        Ok(())
    }

    #[cfg(feature = "loop-watchdog")]
    fn watchdog(&mut self) -> Result<vk::Buffer, &'static str> {
        if let Some((b, _)) = self.watchdog {
            return Ok(b);
        }
        let c = crate::gpu::vk::ctx();
        // A slot's offset must be a valid storage-buffer offset: the Vulkan limit is at most 256 bytes.
        if self.storage_align() > WATCHDOG_SLOT_BYTES {
            return Err(refusal::WATCHDOG_UNAVAILABLE);
        }
        unsafe {
            let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC;
            let info = vk::BufferCreateInfo::default().size(WATCHDOG_SLOTS * WATCHDOG_SLOT_BYTES).usage(usage);
            let buffer = c.device.create_buffer(&info, None).map_err(vk_lost("vkCreateBuffer")).map_err(|_| refusal::WATCHDOG_UNAVAILABLE)?;
            let memory = match c.alloc_buffer_mem(c.device.get_buffer_memory_requirements(buffer), vk::MemoryPropertyFlags::DEVICE_LOCAL) {
                Ok(m) => m,
                Err(_) => {
                    c.device.destroy_buffer(buffer, None);
                    return Err(refusal::WATCHDOG_UNAVAILABLE);
                }
            };
            if c.device.bind_buffer_memory(buffer, memory, 0).map_err(vk_lost("vkBindBufferMemory")).is_err() {
                c.device.destroy_buffer(buffer, None);
                c.device.free_memory(memory, None);
                return Err(refusal::WATCHDOG_UNAVAILABLE);
            }
            self.watchdog = Some((buffer, memory));
            Ok(buffer)
        }
    }

    fn reset(&mut self) {
        self.at = 0;
        // The earlier frame is complete: every ordinary set it used is free again, all at once.
        self.sets.reset();
        self.host_at = 0;
        self.resolver.reset();
    }

    fn staging_ring(&mut self) -> Option<&mut super::resolve::StagingRing> {
        Some(self.resolver.staging())
    }

    fn resolve(&mut self, cb: vk::CommandBuffer, jobs: &[Job], stamp: super::resolve::Stamp, seq: u32, queue: u32, ring: u64, runs: &DeviceRuns, uses: bool) -> Result<bool, &'static str> {
        let recorded = self.resolver.record(cb, jobs, stamp, seq, queue, ring, runs, uses)?;
        if recorded {
            // The pipeline bound here has no set 0: the next bindless dispatch binds the table again.
            self.table_in = None;
        }
        Ok(recorded)
    }

    fn resolve_pictures(&mut self, cb: vk::CommandBuffer, jobs: &[Job], stamp: super::resolve::Stamp, seq: u32, queue: u32, ring: u64, runs: &DeviceRuns, picture_ring: u64, evidence: Option<super::resolve::PictureJobEvidence<'_>>) -> Result<bool, &'static str> {
        let recorded = self.resolver.record_pictures_with(cb, jobs, stamp, seq, queue, ring, runs, picture_ring, evidence)?;
        if recorded {
            self.table_in = None;
        }
        Ok(recorded)
    }

    fn resolve_table_probe(&mut self, cb: vk::CommandBuffer, jobs: &[Job], stamp: super::resolve::Stamp, seq: u32, queue: u32, ring: u64, runs: &DeviceRuns, uses: bool, picture_ring: Option<u64>, outputs: &[(usize, u64)], marker: u64, evidence: Option<super::resolve::PictureJobEvidence<'_>>) -> Result<(bool, Option<super::resolve::TexturePublication>), &'static str> {
        let (recorded, publication) = self.resolver.record_table_probe(cb, jobs, stamp, seq, queue, ring, runs, uses, picture_ring, outputs, marker, evidence)?;
        if recorded {
            self.table_in = None;
        }
        Ok((recorded, publication))
    }

    fn resolve_joins(&self, cb: vk::CommandBuffer, stamp: super::resolve::Stamp, jobs: usize, ring: u64, runs: &DeviceRuns, uses: bool) -> bool {
        self.resolver.joins(cb, stamp, jobs, ring, runs, uses)
    }

    fn upload_resolved(&mut self, _cb: vk::CommandBuffer, words: &[u32]) -> Result<(vk::Buffer, u64), &'static str> {
        self.upload_host(words, &mut Evaluation::off())
    }

    fn args_alloc(&mut self, bytes: u64) -> Result<(vk::Buffer, u64, u64), &'static str> {
        self.resolver.args_alloc(bytes)
    }

    fn args_alloc_readback(&mut self, bytes: u64) -> Result<(vk::Buffer, u64, u64), &'static str> {
        self.resolver.args_alloc_for::<true>(bytes)
    }

    fn address_of(&mut self, buffer: vk::Buffer) -> Result<u64, &'static str> {
        let a = crate::gpu::vk::ctx().buffer_address(buffer);
        if a == 0 { Err(refusal::BUFFER_UNRESOLVED) } else { Ok(a) }
    }

    fn zero_page(&mut self, cb: vk::CommandBuffer) -> Result<u64, &'static str> {
        // (The caller's command buffer takes no part: it may never be submitted, or be submitted after another queue's batch that reads.)
        let _ = cb;
        if let Some((_, _, a)) = self.zero {
            return Ok(a);
        }
        let c = crate::gpu::vk::ctx();
        let (b, m, a) = c.device_buffer_addressed(ZERO_PAGE_BYTES, vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST).map_err(|_| refusal::BUFFER_UNRESOLVED)?;
        let filled = a != 0 && fill_zero_once(b).is_ok();
        if !filled {
            unsafe {
                c.device.destroy_buffer(b, None);
                c.device.free_memory(m, None);
            }
            return Err(refusal::BUFFER_UNRESOLVED);
        }
        self.zero = Some((b, m, a));
        Ok(a)
    }

    fn bind_table(&mut self, cb: vk::CommandBuffer, object: &ComputeObject, recording: u64) {
        if self.table_in == Some((cb, recording)) {
            return;
        }
        if let Ok(t) = super::bindless::table() {
            unsafe { crate::gpu::vk::ctx().device.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, object.pipeline_layout, tr::BINDLESS_SET, &[t.set], &[]) };
            self.table_in = Some((cb, recording));
        }
    }

    fn push_fixed(&mut self, cb: vk::CommandBuffer, object: &ComputeObject, seq: u32, queue: u32, ring: u64, gate: u64, sgpr: u64) {
        let mut bytes = [0u8; super::bindless::PUSH_BYTES as usize];
        bytes[8..12].copy_from_slice(&seq.to_le_bytes());
        bytes[12..16].copy_from_slice(&queue.to_le_bytes());
        bytes[16..24].copy_from_slice(&ring.to_le_bytes());
        bytes[24..32].copy_from_slice(&sgpr.to_le_bytes());
        bytes[40..48].copy_from_slice(&gate.to_le_bytes());
        // Every stage of the range (Vulkan, vkCmdPushConstants: stageFlags names all stages of each range the bytes meet).
        unsafe { crate::gpu::vk::ctx().device.cmd_push_constants(cb, object.pipeline_layout, super::bindless::push_range()[0].stage_flags, 0, &bytes) };
    }

    fn push_table_probe(&mut self, cb: vk::CommandBuffer, object: &ComputeObject, address: u64) {
        unsafe {
            crate::gpu::vk::ctx().device.cmd_push_constants(cb, object.pipeline_layout,
                super::bindless::push_range()[0].stage_flags, 32, &address.to_le_bytes());
        }
    }

    fn slot_sampled(&mut self, view: vk::ImageView, layout: vk::ImageLayout, binding: u32, key: Key) -> Result<super::bindless::Slot, &'static str> {
        super::bindless::table().map_err(|_| super::bindless::UNAVAILABLE)?.sampled(view, layout, binding, Some(key))
    }

    fn slot_snapshot(&mut self, view: vk::ImageView, layout: vk::ImageLayout, binding: u32) -> Result<super::bindless::Slot, &'static str> {
        super::bindless::table().map_err(|_| super::bindless::UNAVAILABLE)?.sampled(view, layout, binding, None)
    }

    fn slot_storage(&mut self, view: vk::ImageView, binding: u32, key: Key) -> Result<super::bindless::Slot, &'static str> {
        super::bindless::table().map_err(|_| super::bindless::UNAVAILABLE)?.storage(view, binding, Some(key))
    }

    fn slot_sampler(&mut self, sampler: vk::Sampler, key: Key) -> Result<super::bindless::Slot, &'static str> {
        super::bindless::table().map_err(|_| super::bindless::UNAVAILABLE)?.sampler(sampler, Some(key))
    }

    fn slot_texel(&mut self, buffer: vk::Buffer, offset: u64, range: u64, format: vk::Format, binding: u32) -> Result<super::bindless::Slot, &'static str> {
        super::bindless::table().map_err(|_| super::bindless::UNAVAILABLE)?.texel(buffer, offset, range, format, binding)
    }

    fn slot_texel_replay(
        &mut self, buffer: vk::Buffer, offset: u64, range: u64, format: vk::Format, binding: u32,
        evaluation: &mut rdna::seal::Evaluation<'_, rdna::seal::On>,
    ) -> Result<super::bindless::Slot, &'static str> {
        super::bindless::table().map_err(|_| super::bindless::UNAVAILABLE)?
            .texel_evaluated(buffer, offset, range, format, binding, evaluation)
    }

    fn sgpr_offer(&self) -> Option<&crate::gpu::offer::Offer> {
        crate::gpu::offer::current()
    }

    fn fmt_limits(&self) -> super::fmtbuf::Limits {
        super::fmtbuf::device_limits()
    }

    fn buffer_format_supports(&self, format: vk::Format, features: vk::FormatFeatureFlags) -> bool {
        let c = crate::gpu::vk::ctx();
        super::fmtbuf::log_card_buffer_formats();
        let p = unsafe { c.instance.get_physical_device_format_properties(c.pdev, format) };
        // A texel buffer view has the usage of its buffer unless it names its own (VK_KHR_maintenance5), and the arena's buffers have
        // both texel usages: without maintenance5 the format must serve both (VUID-VkBufferViewCreateInfo-format-08779, see `bindless::texel`).
        p.buffer_features.contains(super::bindless::texel_features_for(c.maintenance5, features))
    }
}

/// What a dispatch's refused image read tells the census (n20xq item 4): the image's base, the commands that may have written it
/// (`draw::image_roots`' rule, `At::cmd` keys) and the image's memory range when the T#'s footprint is known.
type ImageRootsNote = Option<(u64, Vec<u64>, Option<GuestRange>)>;

/// Hand the census the roots of the refusal a live dispatch returns, as `draw::check_unrun_reads` does for a draw (`roots_wanted` says
/// when). The note is used once by the booking of this refusal on this thread (`live::note_image_roots`). One thread-local store, on the
/// refusal path.
fn note_roots_of_read(live: bool, at: &At, name: &str, addr: u64, note: ImageRootsNote) {
    if let Some((base, roots, bytes)) = roots_wanted(live, name, addr, note) {
        super::live::note_image_roots(*at, base, &roots, bytes);
    }
}

/// The note the census gets for a refusal named `name` at `addr`: only for an image read refusal (`read_before_write`,
/// `image_contents_unproven`), only for the image the refusal names, and only on a live call (a replay's report is its own). Pure.
fn roots_wanted(live: bool, name: &str, addr: u64, note: ImageRootsNote) -> ImageRootsNote {
    if !live || !matches!(name, hole::READ_BEFORE_WRITE | hole::IMAGE_CONTENTS_UNPROVEN) {
        return None;
    }
    note.filter(|(base, _, _)| *base == addr)
}

#[cfg(test)]
#[test]
fn n20xq_a_live_dispatchs_refused_image_read_hands_the_census_its_roots_and_nothing_else_does() {
    let range = GuestRange { base: 0x4000, len: 0x100 };
    let note = || Some((0x4000, vec![7, 9], Some(range)));
    // A live read refusal of the image the note is for: the note.
    for name in [hole::READ_BEFORE_WRITE, hole::IMAGE_CONTENTS_UNPROVEN] {
        assert_eq!(roots_wanted(true, name, 0x4000, note()), note(), "{name}");
    }
    // Must change nothing: a replay, another refusal name, another image, and no note give nothing.
    assert_eq!(roots_wanted(false, hole::READ_BEFORE_WRITE, 0x4000, note()), None);
    assert_eq!(roots_wanted(true, refusal::UNRUN_WRITER_READ, 0x4000, note()), None);
    assert_eq!(roots_wanted(true, hole::READ_BEFORE_WRITE, 0x5000, note()), None);
    assert_eq!(roots_wanted(true, hole::READ_BEFORE_WRITE, 0x4000, None), None);
}

/// n20xq item 3: the images an image table names, as memory spans. Unbound and empty entries name nothing, the rest are sorted and joined,
/// a bound entry at base 0 and a span the translator cannot give are their own reasons. Must change nothing: a table of one entry is that
/// entry's span.
#[cfg(test)]
#[test]
fn n20xq_a_table_names_the_spans_of_its_bound_entries_and_only_those() {
    // FORMAT 10 is defined; FORMAT 0 is unbound. The base is the T#'s own decode of word 0 (256-byte units).
    let entry = |base256: u32, format: u32| [base256, format << 20, 0, 0, 0, 0, 0, 0];
    let base_of = |w: &[u32; 8]| Tsharp::decode(w).base;
    let span = |w: &[u32; 8]| Ok(GuestRange { base: base_of(w), len: 0x100 });
    let (a, b, c) = (entry(0x100, 10), entry(0x101, 10), entry(0x200, 10));
    let (ba, bc) = (base_of(&a), base_of(&c));
    // Sorted and joined where they touch (a and b are adjacent 0x100-byte spans), duplicates once, a gap kept.
    assert_eq!(table_spans(&[c, a, b, a], span), Ok(vec![GuestRange { base: ba, len: 0x200 }, GuestRange { base: bc, len: 0x100 }]));
    // One entry is its own span.
    assert_eq!(table_spans(&[a], span), Ok(vec![GuestRange { base: ba, len: 0x100 }]));
    // An unbound entry (no format) names nothing, even at base 0: the console drops the store.
    assert_eq!(table_spans(&[entry(0, 0), a, entry(0x300, 0)], span), Ok(vec![GuestRange { base: ba, len: 0x100 }]));
    assert_eq!(table_spans(&[[0; 8]], span), Ok(Vec::new()));
    // An entry with a format and no base cannot be named.
    assert_eq!(table_spans(&[a, entry(0, 10)], span), Err(TABLE_ENTRY_BASE_ZERO));
    // An empty span names nothing; a span the translator cannot give is its own reason.
    assert_eq!(table_spans(&[a], |_| Ok(GuestRange { base: ba, len: 0 })), Ok(Vec::new()));
    assert_eq!(table_spans(&[a, b], |w| if base_of(w) == ba { Ok(GuestRange { base: ba, len: 0x100 }) } else { Err(refusal::IMAGE_TYPE_UNKNOWN) }), Err(refusal::IMAGE_TYPE_UNKNOWN));
    assert_eq!(table_spans(&[], span), Ok(Vec::new()));
}

/// n20xq item 2: one blocker for each destination of a store, each with its own key, so the history blocks exactly those parts. Must change
/// nothing: a store of one destination keeps its slot as the key, and a store the device drops books nothing.
#[cfg(test)]
#[test]
fn n20xq_a_store_of_several_destinations_is_several_blockers_with_their_own_keys() {
    use super::resource::{Blocker, Destination};
    let at = At { queue: 48, submit: 1, packet: 0x1000, seq: 17 };
    let part = |base: u64| Destination::Allocation { bounds: GuestRange { base, len: 0x40 }, runs: Arc::from([]), aliases: Arc::from([]) };
    // Part 0 is the slot's own key, every other part another, and no part of one slot is the key of another slot or of a code blocker.
    assert_eq!(part_output(3, 0), 3);
    let keys: std::collections::BTreeSet<u32> = (0..4).flat_map(|slot| (0..MAX_STORE_PARTS_TEST).map(move |p| part_output(slot, p))).collect();
    assert_eq!(keys.len(), 4 * MAX_STORE_PARTS_TEST);
    assert!(!keys.contains(&u32::MAX));
    let keys_of = |reaches: Vec<Destination>| {
        let mut out = Vec::new();
        store_blockers(&at, 2, None, reaches, "why", &mut out);
        out.iter().map(|blocker| match blocker {
            Blocker::Possible(store) => (store.output, store.at, store.descriptor.is_some(), store.why),
            _ => panic!("a store books a possible destination"),
        }).collect::<Vec<_>>()
    };
    assert_eq!(keys_of(vec![part(0x1000)]), [(2, at, false, "why")]);
    assert_eq!(keys_of(vec![part(0x1000), part(0x2000), part(0x3000)]), [
        (2, at, false, "why"), (2 | 1 << 16, at, false, "why"), (2 | 2 << 16, at, false, "why"),
    ]);
    assert!(keys_of(Vec::new()).is_empty());
}

/// More parts than this make `part_output` keys a test checks as distinct; the engine's own cap is `resolve::MAX_REACH_PARTS`.
#[cfg(test)]
const MAX_STORE_PARTS_TEST: usize = super::resolve::MAX_REACH_PARTS + 1;

/// The surface a dispatch binds for the T# `w` (the words of its descriptor or table entry), with the checks every bound
/// image meets: the image store makes it (refusing by its own names), a handle an earlier binding of this dispatch holds
/// on its base is not stale (`grown`), what a skipped command may have written over its memory is named (`unrun_read`,
/// `--run-all` also `taints`), and the contents it reads are proven (the save, or a command that ran wrote them; a store-only
/// image reads nothing).
#[allow(clippy::too_many_arguments)]
fn take_image(
    images: &mut dyn super::issue::seam::ImageStore, io: &mut super::issue::seam::Io<'_>, unrun: &super::issue::seam::UnrunBook<'_>, index: usize, w: &[u32; 8], written: bool, read: bool, replace_volume: Option<overwrite::VolumeCell>, uses: super::issue::seam::ImageUses, run_all: bool, grown: &mut u64,
    bound: &[Bound], unrun_read: &mut Option<(&'static str, u64, Option<u32>, Option<super::issue::seam::Span>)>, roots_note: &mut ImageRootsNote,
    taints: &mut Vec<(&'static str, u64, Vec<u64>)>, shadow_writes: &mut Vec<super::images::shadow::WriteBack>, watch: impl Watch,
) -> Result<Surface, Why> {
    let t = Tsharp::decode(w);
    // Keep the registered home for a writable shadow. Only its descriptor
    // binds the shadow itself. The claims use the surface from the own bind.
    let own = if written && uses.form.0.volume_shadow() {
        let named = |n| Why::named(refusal::IMAGE_UNRESOLVED, n, t.base);
        let backing = super::images::shadow::backing_words(images, w).map_err(named)?;
        Some(images.texture_used(io, &backing, true, uses.with_form(super::issue::seam::ViewForm::Unset)).map_err(named)?)
    } else {
        None
    };
    let surface = super::images::texture_used_watched(images, io, w, written, uses, watch)
        .inspect_err(|&why| super::live::trace_dispatch_bind(why, index, w, uses, read, written))
        .map_err(|n| Why::named(refusal::IMAGE_UNRESOLVED, n, t.base))?;
    if let Some(own) = own && !surface.is_null() && surface.image != own.image
        && !shadow_writes.iter().any(|write| write.shadow.view == surface.view)
    {
        if images.held(own.base).is_some_and(|held| held.image != own.image) {
            return Err(Why::named(refusal::IMAGE_UNRESOLVED, super::images::name::SURFACE_GROWN_IN_FETCH, t.base));
        }
        shadow_writes.push(super::images::shadow::WriteBack::new(own, surface)
            .map_err(|n| Why::named(refusal::IMAGE_UNRESOLVED, n, t.base))?);
    }
    // A NULL stand-in of an unbound resource names no image: it has no contents to prove, no growth, no writer and no reader (covdesc2t4).
    if surface.is_null() {
        return Ok(surface);
    }
    // This read made a surface's image larger (more layers than an earlier bind named): a handle an earlier
    // binding of this dispatch holds on that base is the image that was replaced.
    if images.grown() != *grown {
        *grown = images.grown();
        if bound.iter().any(|b| b.surfaces().iter().any(|s| s.base == surface.base)) {
            super::live::trace_dispatch_bind(super::images::name::SURFACE_GROWN_IN_FETCH, index, w, uses, read, written);
            return Err(Why::named(refusal::IMAGE_UNRESOLVED, super::images::name::SURFACE_GROWN_IN_FETCH, t.base));
        }
    }
    // A texture a skipped buffer write may have overwritten (an image a skipped command would have
    // written is the image store's: `read_before_write` by the surface's base).
    // (A 3D UAV T# of a level above 0 spans the memory of the volume the store holds, as a draw's storage image does: `images::texture_span`, covdesc2t4, covdesc2t5.)
    let bytes = super::images::texture_span(&*images, w, written).ok();
    // (The roots of a taint: the commands that wrote the image or the memory.)
    let roots = |base: u64, range: Option<GuestRange>| {
        let mut v = unrun.image_taint_roots(base).unwrap_or_default();
        if let Some(r) = range {
            v.extend(unrun.roots(r));
        }
        v.sort_unstable();
        v.dedup();
        v
    };
    // The levels and layers the dispatch reads of the image (a storage view is its base level only): what a refused writer is matched against.
    let view_levels = super::images::view_range(&t);
    let (lo, hi) = if written { (view_levels.0, view_levels.0) } else { uses.reach.levels(view_levels.0, view_levels.1, t.min_lod) };
    let (first_layer, layer_count) = super::images::texture_layers(w);
    let view = super::issue::seam::Span { base: t.base, lo, hi, first: first_layer, count: layer_count };
    if !replace_volume.is_some_and(|proof| proof.matches(surface)) && bytes.is_some_and(|r| unrun.covers_memory(r)) {
        if unrun_read.is_none() && unrun.is_live() {
            *roots_note = Some((t.base, roots(t.base, bytes), bytes));
        }
        unrun_read.get_or_insert((hole::READ_BEFORE_WRITE, t.base, None, Some(view)));
        // (G487: a live call carries it too; the image's own contents are read as the engine holds them.)
        if run_all || unrun.carry() {
            taints.push((hole::READ_BEFORE_WRITE, t.base, roots(t.base, bytes)));
        }
    }
    // The image's own contents, level by level (the view's levels; a storage view is its base level only,
    // as the surface's view is): the save proves them, or a command that ran wrote them this frame with no
    // refused or skipped writer since (a replay's record; a live engine runs every command and has none).
    // A read of anything else is refused by name with the first level.
    if read && unrun.is_replay() {
        if let Some((name, level)) = images.unproven_contents(t.base, lo, hi, super::images::texture_layers(w)) {
            // Contents unproven because a writer of them was refused or skipped link the reader to that writer; the save's own gaps have none.
            if unrun_read.is_none() && unrun.is_live()
                && images.unproven_contents_why(t.base, lo, hi, super::images::texture_layers(w)).is_some_and(|(_, _, refused)| refused)
            {
                *roots_note = Some((t.base, roots(t.base, bytes), bytes));
            }
            unrun_read.get_or_insert((name, t.base, Some(level), Some(view)));
        }
        if run_all {
            if images.replay_map_order_unproven(surface.base, Some(surface.image)) {
                taints.push((super::images::name::PRT_REPLAY_MAP_ORDER_UNPROVEN, surface.base, Vec::new()));
            }
            if let Some((name, _, refused)) = images.unproven_contents_why(t.base, lo, hi, super::images::texture_layers(w)) {
                taints.push((name, t.base, if refused { roots(t.base, bytes) } else { Vec::new() }));
            }
            // Something tainted or refused wrote the surface, whatever the ledger says of it now.
            if let Some(r) = unrun.image_taint_roots(t.base) {
                taints.push((hole::READ_BEFORE_WRITE, t.base, r));
            }
        }
    }
    Ok(surface)
}

/// The levels the `fetches` of one image resource can reach in this dispatch (`LevelReach`): the program's fetches (`Analysed::fetches`)
/// with the S# words of the samplers they use, each word read as `word` reads it (None: a descriptor a shader wrote, or one that does not
/// read, which leaves the sampler unresolved and the whole view).
/// The `force_degamma` flags of `ImageUses` (`degamma`, `no_degamma`) of an image resource of the program, from its fetches and the S# words
/// the dispatch reads (`images::degamma_of_fetches`; the words are known when every dword of the sampler resource is a proven value).
pub(super) fn dispatch_degamma(fetches: Option<&Vec<super::images::Fetch>>, plan: &Plan, word: impl Fn(&rdna::analysis::Prov) -> Option<u32>) -> (bool, bool) {
    let Some(fetches) = fetches else { return (false, false) };
    super::images::degamma_of_fetches(fetches, |j| {
        let r = plan.resources.get(j).filter(|r| r.kind == ResKind::Sampler)?;
        let mut w = [0u32; 4];
        for (k, p) in r.dwords.iter().take(4).enumerate() {
            w[k] = word(p)?;
        }
        Some(w)
    })
}

/// The `skip_degamma` flags of `ImageUses` (`skip`, `no_skip`) of an image resource of the program, from its fetches and the S# words the dispatch reads
/// (`images::skip_of_fetches`), as `dispatch_degamma` is for `force_degamma`.
pub(super) fn dispatch_skip(fetches: Option<&Vec<super::images::Fetch>>, plan: &Plan, word: impl Fn(&rdna::analysis::Prov) -> Option<u32>) -> (bool, bool) {
    let Some(fetches) = fetches else { return (false, false) };
    super::images::skip_of_fetches(fetches, |j| {
        let r = plan.resources.get(j).filter(|r| r.kind == ResKind::Sampler)?;
        let mut w = [0u32; 4];
        for (k, p) in r.dwords.iter().take(4).enumerate() {
            w[k] = word(p)?;
        }
        Some(w)
    })
}

fn dispatch_reach(fetches: Option<&Vec<super::images::Fetch>>, plan: &Plan, word: impl Fn(&rdna::analysis::Prov) -> Option<u32>) -> super::issue::seam::LevelReach {
    let Some(fetches) = fetches else { return Default::default() };
    super::images::reach_of_fetches(fetches, |j| {
        let r = plan.resources.get(j).filter(|r| r.kind == ResKind::Sampler)?;
        let mut w = [0u32; 4];
        for (k, p) in r.dwords.iter().take(4).enumerate() {
            w[k] = word(p)?;
        }
        Some(w)
    })
}

pub(super) mod compare;
pub(crate) mod temporal;
#[cfg(test)]
mod compare_tests;
pub(super) mod overwrite;
mod volume;
pub(super) mod survey;
mod teardown;

/// Unit SX: a compute write wholly into blocks of a sparse image with no memory is dropped, one partly into them stores over its bound runs, and every
/// other reach gives the answer `resolve::resident_runs` gives.
#[cfg(test)]
mod n20sx_tests {
    use super::*;
    use super::super::issue::seam::{RangeMark, fakes::OneRun};
    use super::super::resource::{AliasInvalidation, Backing, Invalidation, Region, Resource, Storage};
    use std::cell::RefCell;

    const BASE: u64 = 0x4_0000;
    const BLOCK: u64 = 0x1000;

    fn reach() -> Region {
        Region { resource: Resource::Host, bytes: GuestRange { base: BASE, len: 4 * BLOCK }, rect: None, z: None, samples: None }
    }

    fn run_in(map: u64, block: u64, blocks: u64) -> Backing {
        let bytes = GuestRange { base: BASE + block * BLOCK, len: blocks * BLOCK };
        let mark = RangeMark { map, touched: 0, image: 0, cp: 0, copies: 0 };
        Backing { allocation: 1, storage: Storage::Owned { bytes, offset: 0, lifetime: 1 }, mark, watch: 0 }
    }

    fn run(block: u64, blocks: u64) -> Backing {
        run_in(1, block, blocks)
    }

    /// A plan whose runs are given and whose device answer is the set of blocks that are the device's value; every question is recorded.
    struct Plan {
        runs: Vec<Backing>,
        device_blocks: Vec<u64>,
        retake: bool,
        asked: RefCell<Vec<GuestRange>>,
    }

    impl Plan {
        fn new(runs: Vec<Backing>, device_blocks: Vec<u64>) -> Self {
            Self { runs, device_blocks, retake: false, asked: RefCell::new(Vec::new()) }
        }
    }

    impl AliasInvalidation for Plan {
        fn resident(&self, _: &dyn Arena, reach: Region, visit: &mut dyn FnMut(Region, Backing) -> Result<(), &'static str>) -> Result<(), &'static str> {
            for &run in &self.runs {
                visit(Region { bytes: super::super::resolve::backing_bytes(run), ..reach }, run)?;
            }
            Ok(())
        }
        fn device_value(&self, _: &dyn Arena, reach: Region) -> Result<bool, &'static str> {
            self.asked.borrow_mut().push(reach.bytes);
            if self.retake {
                return Err("cpu_write_mapping_changed");
            }
            let first = (reach.bytes.base - BASE) / BLOCK;
            let last = (reach.bytes.base + reach.bytes.len - BASE).div_ceil(BLOCK);
            Ok((first..last).all(|block| self.device_blocks.contains(&block)))
        }
        fn cuts(&self, _: Region, _: &[Backing], _: &mut Vec<Invalidation>) -> Result<(), &'static str> { unreachable!() }
        fn remap(&self, _: GuestRange, _: &[Backing], _: &[Backing], _: &mut Vec<Invalidation>) -> Result<(), &'static str> { unreachable!() }
    }

    fn ask(plan: &Plan) -> Result<StoreRuns, &'static str> {
        let arena = OneRun { base: BASE, bytes: vec![0; 4 * BLOCK as usize], save_holes: Vec::new() };
        store_runs(plan, &arena, reach(), false, |_| unreachable!("strict store records no carry"))
    }

    /// Every block has a run: `Whole`, the runs as given, and the device is never asked (the must-change-nothing case).
    #[test]
    fn a_reach_with_a_run_over_every_byte_keeps_its_runs_and_asks_the_device_nothing() {
        let plan = Plan::new(vec![run(0, 2), run(2, 2)], vec![0, 1, 2, 3]);
        assert_eq!(ask(&plan), Ok(StoreRuns::Whole(vec![run(0, 2), run(2, 2)])));
        assert!(plan.asked.borrow().is_empty());
        // An empty reach is refused by `checked_end` as `resolve::resident_runs` refuses it, and the device is not asked.
        let arena = OneRun { base: BASE, bytes: vec![0; 4 * BLOCK as usize], save_holes: Vec::new() };
        let empty = Region { bytes: GuestRange { base: BASE, len: 0 }, ..reach() };
        let none = Plan::new(Vec::new(), vec![0, 1, 2, 3]);
        assert!(store_runs(&none, &arena, empty, false, |_| unreachable!()).is_err());
        assert!(none.asked.borrow().is_empty());
    }

    /// No run and every block the device's value: dropped, after one question over the whole reach.
    #[test]
    fn a_write_wholly_into_unbound_blocks_is_dropped() {
        let plan = Plan::new(Vec::new(), vec![0, 1, 2, 3]);
        assert_eq!(ask(&plan), Ok(StoreRuns::Dropped));
        assert_eq!(*plan.asked.borrow(), vec![reach().bytes]);
    }

    /// No run and the plan cannot say the reach is the device's value (a plan with no provider, a block that holds memory the engine has no run for):
    /// the refusal stays.
    #[test]
    fn a_reach_with_no_run_that_is_not_the_devices_value_keeps_resource_missing_backing() {
        assert_eq!(ask(&Plan::new(Vec::new(), Vec::new())), Err("resource_missing_backing"));
        assert_eq!(ask(&Plan::new(Vec::new(), vec![0, 1, 2])), Err("resource_missing_backing"), "one block short");
    }

    /// A reach partly bound stores over its bound runs: a gap at the end, at the start and between two runs, each asked alone.
    #[test]
    fn a_write_partly_into_unbound_blocks_stores_over_its_bound_runs_only() {
        let end = Plan::new(vec![run(0, 2)], vec![2, 3]);
        assert_eq!(ask(&end), Ok(StoreRuns::Partly(vec![run(0, 2)])));
        assert_eq!(*end.asked.borrow(), vec![GuestRange { base: BASE + 2 * BLOCK, len: 2 * BLOCK }]);
        let start = Plan::new(vec![run(2, 2)], vec![0, 1]);
        assert_eq!(ask(&start), Ok(StoreRuns::Partly(vec![run(2, 2)])));
        assert_eq!(*start.asked.borrow(), vec![GuestRange { base: BASE, len: 2 * BLOCK }]);
        let between = Plan::new(vec![run(0, 1), run(3, 1)], vec![1, 2]);
        assert_eq!(ask(&between), Ok(StoreRuns::Partly(vec![run(0, 1), run(3, 1)])));
        assert_eq!(*between.asked.borrow(), vec![GuestRange { base: BASE + BLOCK, len: 2 * BLOCK }]);
    }

    /// A gap that is not wholly the device's value refuses, whichever gap it is; so does a gap the plan cannot say anything of.
    #[test]
    fn a_gap_that_is_not_the_devices_value_refuses_the_write() {
        assert_eq!(ask(&Plan::new(vec![run(0, 1), run(3, 1)], vec![1])), Err("resource_missing_backing"), "block 2 is a real gap");
        assert_eq!(ask(&Plan::new(vec![run(0, 2)], Vec::new())), Err("resource_missing_backing"));
    }

    /// A retake from the plan is a retake and never a drop; a run outside the reach, runs going backwards and runs of two maps keep their names.
    #[test]
    fn a_retake_is_never_a_drop_and_the_other_refusals_keep_their_names() {
        let mut plan = Plan::new(Vec::new(), vec![0, 1, 2, 3]);
        plan.retake = true;
        assert_eq!(ask(&plan), Err("cpu_write_mapping_changed"));
        assert_eq!(ask(&Plan::new(vec![run(3, 2)], vec![0, 1, 2])), Err("resource_missing_backing"), "a run past the end");
        assert_eq!(ask(&Plan::new(vec![run(2, 1), run(0, 1)], vec![1, 3])), Err("resource_missing_backing"), "backwards");
        assert_eq!(ask(&Plan::new(vec![run_in(1, 0, 1), run_in(2, 1, 3)], Vec::new())), Err(MAP_CHANGED));
    }

    #[test]
    fn n23kc3_live_image_stores_publish_only_resident_runs_and_taint_other_gaps() {
        let arena = OneRun { base: BASE, bytes: vec![0; 4 * BLOCK as usize], save_holes: Vec::new() };
        let span = |block, count| GuestRange { base: BASE + block * BLOCK, len: count * BLOCK };
        let mut covered = Vec::new();
        let plan = Plan::new(vec![run(1, 1), run(3, 1)], vec![0]);
        let before = super::super::images::sparse::host::arena_gap_carried();
        assert_eq!(store_runs(&plan, &arena, reach(), true, |gap| covered.push(gap)),
            Ok(StoreRuns::Partly(vec![run(1, 1), run(3, 1)])));
        assert_eq!(covered, [span(2, 1)], "a device-value gap leaves no command taint");
        assert_eq!(*plan.asked.borrow(), [span(0, 1), span(2, 1)]);
        assert!(super::super::images::sparse::host::arena_gap_carried() > before);
        assert_eq!(ask(&plan), Err("resource_missing_backing"));

        let mut covered = Vec::new();
        let tail = Plan::new(vec![run(0, 2)], Vec::new());
        assert_eq!(store_runs(&tail, &arena, reach(), true, |gap| covered.push(gap)),
            Ok(StoreRuns::Partly(vec![run(0, 2)])));
        assert_eq!(covered, [span(2, 2)]);
        let none = Plan::new(Vec::new(), Vec::new());
        covered.clear();
        assert_eq!(store_runs(&none, &arena, reach(), true, |gap| covered.push(gap)), Ok(StoreRuns::DroppedUnproven));
        assert_eq!(covered, [reach().bytes]);

        let whole = Plan::new(vec![run(0, 4)], Vec::new());
        assert_eq!(store_runs(&whole, &arena, reach(), true, |_| unreachable!()), ask(&whole));
        assert!(whole.asked.borrow().is_empty());
        let device_value = Plan::new(Vec::new(), vec![0, 1, 2, 3]);
        assert_eq!(store_runs(&device_value, &arena, reach(), true, |_| unreachable!()), ask(&device_value));
        let mut retake = none;
        retake.retake = true;
        assert_eq!(store_runs(&retake, &arena, reach(), true, |_| unreachable!()), Err("cpu_write_mapping_changed"));
        for invalid in [
            Plan::new(vec![run(3, 2)], Vec::new()),
            Plan::new(vec![run(2, 1), run(0, 1)], Vec::new()),
            Plan::new(vec![run_in(1, 0, 1), run_in(2, 1, 3)], Vec::new()),
        ] {
            assert_eq!(store_runs(&invalid, &arena, reach(), true, |_| unreachable!()), ask(&invalid));
        }
    }

    /// The parts a partial overwrite preserves: the whole reach where there is no gap, each run's own bytes where there is one.
    #[test]
    fn a_partial_overwrite_preserves_the_whole_reach_or_each_bound_run() {
        let runs = [run(0, 1), run(3, 1)];
        let whole = preserve_parts(reach(), &runs, false);
        assert_eq!(whole.len(), 1);
        assert_eq!((whole[0].0.bytes, whole[0].1), (reach().bytes, &runs[..]));
        let parts = preserve_parts(reach(), &runs, true);
        assert_eq!(parts.len(), 2);
        for (index, (region, part_runs)) in parts.iter().enumerate() {
            assert_eq!(region.bytes, super::super::resolve::backing_bytes(runs[index]));
            assert_eq!(*part_runs, &runs[index..=index]);
            assert_eq!(region.resource, reach().resource);
        }
        assert!(preserve_parts(reach(), &[], true).is_empty());
    }
}

/// G487 (unit C, `compute.rs`): a dispatch whose input has no proof carries it. These tests hold what is decidable without a device: the
/// reasons a carrying command takes (`note_carried`) and the two guards of the published pair loads, which a carried word must refuse.
#[cfg(test)]
mod carry_tests {
    use super::*;
    use super::super::issue::seam::{BookRef, LiveBook, UnrunBook};
    use super::super::issue::taint::{STAND_IN, TaintReason};

    fn kinds(book: &UnrunBook<'_>) -> Vec<String> {
        book.taint().expect("a book").cur.iter().map(|r| r.kind.clone()).collect()
    }

    fn reason<'a>(book: &'a UnrunBook<'_>, kind: &str) -> &'a TaintReason {
        book.taint().expect("a book").cur.iter().find(|r| r.kind == kind).expect("the reason")
    }

    /// A shared live book on which the skipped command 11 wrote `0x100..0x140`.
    fn skipped() -> LiveBook {
        let shared = LiveBook::default();
        {
            let mut book = shared.write();
            book.cmd = 11;
            book.note(GuestRange { base: 0x100, len: 0x40 });
        }
        shared.mark();
        shared
    }

    /// A live call that read words a skipped writer covers and took an unproven image read: the command is tainted (it runs), one reason per
    /// name, the words' reason names the skipped writer as its root, and the live book publishes what a tainted call wrote. Each reason of the
    /// live call is a carry: no stand-in is ever named, whatever name the log holds.
    #[test]
    fn a_live_call_notes_its_carried_words_and_reads_as_reasons_with_their_roots_and_no_stand_in() {
        let shared = skipped();
        let mut delta = Unrun::default();
        let mut book = UnrunBook::live_call(&shared, &mut delta);
        assert!(book.carry() && book.publishes_tainted() && !book.run_all());
        assert!(!book.tainted_now());
        note_carried(&mut book, false,
            vec![(0x110, refusal::UNRUN_WRITER_READ), (0x114, refusal::UNRUN_WRITER_READ), (0x5000, hole::ARENA_GAP)],
            &[(hole::READ_BEFORE_WRITE, 0x120, vec![11])]);
        assert!(book.tainted_now());
        assert_eq!(kinds(&book), vec![refusal::UNRUN_WRITER_READ.to_string(), hole::ARENA_GAP.to_string(), hole::READ_BEFORE_WRITE.to_string()]);
        let words = reason(&book, refusal::UNRUN_WRITER_READ);
        assert_eq!((words.addr, words.roots.contains(&11)), (0x110, true));
        assert_eq!(reason(&book, hole::READ_BEFORE_WRITE).roots, vec![11]);
        assert!(!kinds(&book).iter().any(|k| k.starts_with(STAND_IN)), "a live call has no stand-in");
        // It ran: the reasons stay with its command.
        assert!(book.taint_finish(42));
        assert!(book.taint().unwrap().cmds.contains_key(&42));
    }

    /// A call with nothing carried notes nothing (the must-change-nothing case): it stays clean, and `taint_finish` says so.
    #[test]
    fn a_call_with_nothing_carried_stays_clean() {
        let shared = skipped();
        let mut delta = Unrun::default();
        let mut book = UnrunBook::live_call(&shared, &mut delta);
        note_carried(&mut book, false, Vec::new(), &[]);
        assert!(!book.tainted_now());
        assert!(!book.taint_finish(42));
    }

    /// A `--run-all` replay names its stand-ins besides the hole they cover (a word read as zero), as before, and carries too.
    #[test]
    fn a_run_all_replay_still_names_its_stand_ins() {
        let mut replay = Unrun { run_all: true, ..Default::default() };
        let mut book = UnrunBook::replay(&mut replay);
        assert!(book.carry() && book.run_all() && !book.publishes_tainted());
        note_carried(&mut book, true, vec![(0x5000, hole::ARENA_GAP)], &[]);
        let kinds = kinds(&book);
        assert!(kinds.contains(&hole::ARENA_GAP.to_string()), "{kinds:?}");
        assert!(kinds.contains(&format!("{STAND_IN}arena_gap_zero_word")), "{kinds:?}");
    }

    /// A strict replay (no `--run-all`) and a plain call carry nothing and publish nothing tainted.
    #[test]
    fn a_strict_replay_does_not_carry() {
        let mut strict = Unrun::default();
        let book = UnrunBook::replay(&mut strict);
        assert!(!book.carry() && !book.publishes_tainted() && !book.run_all());
    }

    /// Fixlist L7 (unit N21-DC), the site pinned: a descriptor word the dispatch's spec lookup reads (`dispatch_specs_of`) that an unknown or skipped
    /// writer covers is refused `unrun_writer_read` by a reader with no `lax` log (the reader a live call had there before), and is read as the arena holds it
    /// and logged for the taint at the dispatch's end by a reader with one (what a carrying call now has: `spec_reads_carry`). A word no writer covers reads
    /// the same either way (the must-change-nothing word).
    #[test]
    fn a_descriptor_word_under_an_unknown_writer_is_refused_without_the_lax_log_and_logged_with_it() {
        use super::super::issue::allwhy::what_if::wifrange::witnesses::{Memory, WORDS};
        let mut memory = Memory::new();
        memory.put(WORDS, &[1, 2, 3, 4]);
        let stale = RangeSet::default();
        let covering = LiveBook::default();
        {
            let mut book = covering.write();
            book.cmd = 5;
            book.note(GuestRange { base: WORDS + 4, len: 4 });
        }
        covering.mark();
        let delta = Unrun::default();
        let word = |addr: u64, lax: Option<&std::cell::RefCell<Vec<(u64, &'static str)>>>| {
            let guest: super::super::guest::Guest<'_> = super::super::guest::GuestReader {
                arena: &memory, stale: &stale, unrun: Some(BookRef::Live(&covering, &delta)), blanket: true, log: None, sub: None, lax, watch: (),
            };
            guest.word(addr)
        };
        let log = std::cell::RefCell::new(Vec::new());
        assert_eq!(word(WORDS + 4, None).err().map(|e| e.verdict), Some(refusal::UNRUN_WRITER_READ));
        assert!(word(WORDS + 4, Some(&log)).is_ok());
        assert_eq!(log.borrow().iter().map(|&(addr, kind)| (addr, kind)).collect::<Vec<_>>(), vec![(WORDS + 4, refusal::UNRUN_WRITER_READ)]);
        log.borrow_mut().clear();
        assert!(word(WORDS, None).is_ok() && word(WORDS, Some(&log)).is_ok());
        assert!(log.borrow().is_empty(), "a word no unknown writer covers is not logged");
    }

    #[test]
    fn n23kc3_extra_readers_carry_a_live_gap_and_preserve_strict_and_replay_words() {
        use super::super::issue::allwhy::what_if::wifrange::witnesses::{Memory, WORDS};
        let mut arena = Memory::new();
        arena.put(WORDS, &[u32::MAX]);
        let stale = RangeSet::default();
        let read = |book: &UnrunBook<'_>, log: &LiveWordLog, addr| {
            let reader = Guest { arena: &arena, stale: &stale, unrun: book.book(), blanket: true,
                log: None, sub: None, lax: live_word_log(book, log), watch: () };
            reader.word(addr).map_err(|why| why.verdict)
        };
        let shared = LiveBook::default();
        let mut delta = Unrun::default();
        let mut book = UnrunBook::live_call(&shared, &mut delta);
        let log = LiveWordLog::default();
        assert_eq!(read(&book, &log, WORDS), Ok(u32::MAX));
        assert!(log.borrow().is_empty());
        assert_eq!(read(&book, &log, WORDS + 4), Ok(0));
        assert_eq!(log.borrow().as_slice(), [(WORDS + 4, hole::ARENA_GAP)]);
        note_carried(&mut book, false, log.into_inner(), &[]);
        assert!(book.taint_finish(42));
        assert!(book.taint().unwrap().cmds.contains_key(&42));

        for run_all in [false, true] {
            let mut replay = Unrun { run_all, ..Default::default() };
            let book = UnrunBook::replay(&mut replay);
            let log = LiveWordLog::default();
            assert_eq!(read(&book, &log, WORDS), Ok(u32::MAX));
            assert_eq!(read(&book, &log, WORDS + 4), Err(hole::ARENA_GAP));
            assert!(log.borrow().is_empty());
        }
    }

    /// The spec lookup's reads are lax exactly where the dispatch's own reader is (`lax = carry.then_some(..)`): a live call and a `--run-all` replay. A strict
    /// replay and a call with no book keep the refusal (the must-change-nothing cases).
    #[test]
    fn the_spec_lookup_reads_lax_for_a_live_call_and_a_run_all_replay_only() {
        let shared = LiveBook::default();
        let delta = Unrun::default();
        assert!(spec_reads_carry(Some(BookRef::Live(&shared, &delta))));
        let run_all = Unrun { run_all: true, ..Default::default() };
        assert!(spec_reads_carry(Some(BookRef::Plain(&run_all))));
        let strict = Unrun::default();
        assert!(!spec_reads_carry(Some(BookRef::Plain(&strict))));
        assert!(!spec_reads_carry(None));
    }

    fn pair_rig(memory: &super::super::issue::allwhy::what_if::wifrange::witnesses::Memory) -> (Plan, Vec<u32>, Vec<Job>, u32) {
        use rdna::analysis::{Ptr, ScalarLoad};
        use super::super::issue::allwhy::what_if::wifrange::witnesses::WORDS;
        let _ = memory;
        let mut plan = Plan::default();
        plan.loads.push(ScalarLoad { ptr: Ptr::User(0), offset: 0, dwords: 8 });
        let offset = tr::SGPR_DATA_USER;
        let jobs = vec![Job::load(Src::Chain(Chain { base: WORDS, ops: vec![] }), 0, offset, 8)];
        (plan, vec![0; offset as usize + 8], jobs, offset)
    }

    /// The published pair loads are a proof that every word was published. A live reader that carried a word a skipped writer covers
    /// refuses it by the name a replay's stand-in reader does, changing nothing; a live reader that carried nothing publishes as a reader
    /// with no log does (the must-change-nothing case).
    #[test]
    fn the_published_pair_loads_refuse_a_carried_word_and_publish_for_a_clean_live_reader() {
        use super::super::issue::allwhy::what_if::wifrange::witnesses::{Memory, WORDS};
        let mut memory = Memory::new();
        memory.put(WORDS, &[1, 2, 3, 4, 5, 6, 7, 8]);
        let stale = RangeSet::default();
        let user = [WORDS as u32, 0];
        let log = std::cell::RefCell::new(Vec::new());
        fn reader<'a>(
            memory: &'a super::super::issue::allwhy::what_if::wifrange::witnesses::Memory, stale: &'a RangeSet,
            log: &'a std::cell::RefCell<Vec<(u64, &'static str)>>, book: BookRef<'a>,
        ) -> super::super::guest::Guest<'a> {
            super::super::guest::GuestReader { arena: memory, stale, unrun: Some(book), blanket: true, log: None, sub: None, lax: Some(log), watch: () }
        }
        // A skipped writer over the third word.
        let covering = LiveBook::default();
        {
            let mut book = covering.write();
            book.cmd = 5;
            book.note(GuestRange { base: WORDS + 8, len: 4 });
        }
        covering.mark();
        let delta = Unrun::default();
        let (plan, mut block, mut jobs, offset) = pair_rig(&memory);
        let carried = reader(&memory, &stale, &log, BookRef::Live(&covering, &delta));
        assert_eq!(published_pair_loads_why(&carried, &plan, &user, 0, &mut block, &mut jobs), Err(pair_stop("published_lax_reader", 0)));
        assert_eq!(jobs.len(), 1, "nothing is committed");
        assert!(block.iter().all(|&w| w == 0));
        assert_eq!(log.borrow().len(), 1, "the word was carried and noted");
        log.borrow_mut().clear();
        // A replay's stand-in reader is refused at its entry, as before.
        let replay_book = Unrun { run_all: true, ..Default::default() };
        let stand_in = reader(&memory, &stale, &log, BookRef::Plain(&replay_book));
        assert_eq!(published_pair_loads_why(&stand_in, &plan, &user, 0, &mut block, &mut jobs), Err(pair_stop("published_lax_reader", 0)));
        assert!(log.borrow().is_empty());
        // A live reader whose book covers nothing it reads publishes all the words.
        let clean = LiveBook::default();
        let clean_reader = reader(&memory, &stale, &log, BookRef::Live(&clean, &delta));
        assert_eq!(published_pair_loads_why(&clean_reader, &plan, &user, 0, &mut block, &mut jobs), Ok(()));
        assert!(jobs.is_empty());
        assert_eq!(&block[offset as usize..], &[1, 2, 3, 4, 5, 6, 7, 8]);
        assert!(log.borrow().is_empty());
    }
}
