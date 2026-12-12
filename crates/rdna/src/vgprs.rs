//! `vgpr_extent`: the highest VGPR a decoded program names, plus one.
//!
//! One linear walk over the decoded instructions. Every VGPR operand is sized in dwords from the instruction's own encoding and
//! name, and the walk keeps the largest `first + width`. An operand the pass cannot size gives a named refusal (`VgprRefusal`),
//! never a guess; an M0-relative VGPR index has no static bound and gives `vgpr_index_dynamic`.
//!
//! The width rules cite the AMD RDNA2 ISA guide ("RDNA 2" Instruction Set Architecture, section numbers as in that guide; the
//! RDNA1 guide agrees where it has the same text) or the decoder's own tables. The pass reads nothing but the instructions:
//! a loop or a branch does not change which registers a program names.
//!
//! Cost: one pass per program at store build, a few integer tests per instruction (names come from `Inst::name`, a table lookup
//! made once). None per frame. Not measured here; `vgprs::tests::r_probe` (ignored) runs it over the game's programs.

use crate::{bits, Enc, Ext, Inst, Vop3Kind, OP_VGPR0};

/// A named refusal: the pass could not size an operand of the instruction at byte offset `pc`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VgprRefusal {
    pub name: &'static str,
    pub pc: u32,
}

/// RSRC1's VGPRS field, bits [5:0] of COMPUTE_PGM_RSRC1 and of SPI_SHADER_PGM_RSRC1_{PS,GS} (GRANULATED_WORKITEM_VGPR_COUNT; the same
/// field the float-mode fields of those registers sit beside, Mesa gfx10 / gfx103 register tables).
pub const FIELD_MASK: u32 = 0x3F;

/// The architectural VGPR file a program can index: the register fields are 8 bits (RDNA2 ISA, 13: VADDR, VDATA, VSRC `[7:0]`), and
/// RDNA2 ISA 3.6.1 calls an index at or past the allocation out of range, so nothing past v255 is in range whatever the allocation says.
pub const FILE: u32 = 256;

/// What RSRC1's `VGPRS` field gives a program, in dwords before the file's cap: the count it encodes and the count the hardware
/// allocates for it.
///
/// `encoded` is `(VGPRS + 1)` encoding granules, the granule being 4 for wave64 and 8 for wave32 (LLVM AMDGPUBaseInfo.cpp
/// `getVGPREncodingGranule`: `return IsWave32 ? 8 : 4;`; AMDGPUUsage GFX10-GFX12 `GRANULATED_WORKITEM_VGPR_COUNT`, `max(0, ceil(vgprs_used / g) - 1)`).
/// `allocated` is that count rounded up to the allocation granule, 8 for wave64 and 16 for wave32 on gfx10.3 (LLVM `getVGPRAllocGranule`:
/// `if (hasGFX10_3Insts(STI)) return IsWave32 ? 16 : 8;`; RDNA2 ISA 3.6.4 "groups of 8 Dwords for wave64, and 16 Dwords for wave32", and
/// its change list "VGPR & LDS allocation-unit size doubled"; the RDNA1 text, 4 and 8, is the encoding granule). So an odd `VGPRS + 1`
/// allocates one granule more than the field encodes: the registers in `[encoded, allocated)` exist, and RDNA2 ISA 3.6.1 calls an index out of
/// range only at or past the allocation ("Out-of-range = (vgpr < 0 || (vgpr >= vgpr_size))").
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Allocation {
    pub encoded: u32,
    pub allocated: u32,
    /// RSRC2's SHARED_VGPR_CNT (the stage's SPI_SHADER_PGM_RSRC2_*, [31:28], Mesa gfx103.json; RDNA 2 ISA 3.6.5): the wave-shared VGPRs a wave64 holds, which
    /// "logically occupy the VGPR addresses immediately following the private VGPRs". The field's count, 0..15; 0 for every program that has none
    /// (the hash and the spec's words of such an allocation are as they were).
    pub shared: u32,
}

/// The tag hashed before a nonzero `shared` (ASCII "SHVG"): an allocation without shared VGPRs hashes exactly as the earlier two-field one did.
const SHARED_TAG: u32 = 0x5348_5647;

impl std::hash::Hash for Allocation {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        use std::hash::Hash as _;
        self.encoded.hash(state);
        self.allocated.hash(state);
        if self.shared != 0 {
            SHARED_TAG.hash(state);
            self.shared.hash(state);
        }
    }
}

impl Allocation {
    /// The allocation for a program's own `VGPRS` field (bits [5:0] of its RSRC1) and wave size.
    /// Cost: a few integer operations, once per program (stage or dispatch), nothing per draw.
    pub fn of_field(field: u32, wave64: bool) -> Allocation {
        let (enc, alloc) = if wave64 { (4, 8) } else { (8, 16) };
        let encoded = ((field & FIELD_MASK) + 1) * enc;
        Allocation { encoded, allocated: encoded.next_multiple_of(alloc), shared: 0 }
    }

    /// The same allocation with the stage's SHARED_VGPR_CNT (the four bits [31:28] of its RSRC2, `rsrc2 >> 28`). Only a wave64 holds shared VGPRs (RDNA 2 ISA
    /// 3.6.5, "Wave64's can be allocated wave-private and wave-shared VGPRs"); the count of a wave32 stage is kept as the register holds it.
    /// Cost: a shift and a mask, once per stage per draw.
    pub fn with_shared(self, rsrc2: u32) -> Allocation {
        Allocation { shared: rsrc2 >> 28 & 0xF, ..self }
    }

    /// Whether a program of this allocation can name a shared VGPR: the count is nonzero and the wave is wave64.
    pub fn has_shared(&self, wave64: bool) -> bool {
        self.shared != 0 && wave64
    }

    /// The bound an M0-relative access is range-checked against: the allocation, capped at the file (nothing past v255 is in range
    /// whatever the allocation says, see `FILE`).
    pub fn range(&self) -> u32 {
        self.allocated.min(FILE)
    }

    /// The registers in `[encoded, allocated)` inside the file: allocated, but past the count the field encodes. An M0-relative access
    /// whose index falls there is in range (and reads or writes a real register); none of a program's explicit registers need be there.
    pub fn has_gap(&self) -> bool {
        self.range() > self.encoded.min(FILE)
    }
}

/// Whether a program's M0-relative access can fall in the gap `[encoded, allocated)` of its allocation: it has an M0-relative VGPR access
/// (its reach is `VGPR[base + M0]`, bounded by nothing in the code) and the allocation has a gap. The census row `vgpr_gap_access`
/// counts these programs. Cost: one walk of the program's instructions per program in the census only; nothing in the frame path.
pub fn gap_access(code: &[Inst], allocation: Allocation) -> bool {
    allocation.has_gap() && has_relative(code)
}

/// Whether the program has an M0-relative VGPR access (`v_movrel*`, `v_swaprel_b32`): the only instructions whose VGPR index is not in
/// the instruction. The same names `vgpr_extent_bounded` walks (`Extent::relative`).
pub fn has_relative(code: &[Inst]) -> bool {
    code.iter().any(|i| i.base_name().is_some_and(relative_name))
}

/// M0-relative VGPR indexing (v_movrels, v_movreld, v_movrelsd, v_movrelsd_2, v_swaprel): RDNA2 ISA, 12.8 VOP1, "VGPR Indexing"
/// table: the register is `VGPR[S0 + M0]` or `VGPR[D + M0]`, so the instruction names no static bound.
pub const DYNAMIC: &str = "vgpr_index_dynamic";

fn relative_name(name: &str) -> bool {
    name.starts_with("v_movrel") || name == "v_swaprel_b32"
}

// The native callers specialize this pass with a zero-sized visitor. The
// replay collector also walks later instructions after a refused extent.
trait Observe {
    const CONTINUE_SPANS: bool = false;
    #[inline(always)]
    fn decide<A, R>(&mut self, operand: A, off: NativeCheck<Off, A, R>, _on: NativeCheck<On, A, R>) -> R {
        off(&mut Evaluation::off(), operand)
    }
    fn check(&mut self, _site: &'static Site, _pass: bool) {}
    fn opcode(&mut self, _site: &'static Site, _check: NativePredicate) {}
}

struct Silent;
impl Observe for Silent {}

struct Replay<V> {
    visit: V,
    span_refused: bool,
}

impl<V> Replay<V> {
    fn new(visit: V) -> Self {
        Self { visit, span_refused: false }
    }
}

impl<V: FnMut(&'static Site, Verdict)> Observe for Replay<V> {
    const CONTINUE_SPANS: bool = true;

    fn check(&mut self, site: &'static Site, pass: bool) {
        self.span_refused |= site == VGPR_SPAN && !pass;
        (self.visit)(site, Verdict::Exact(pass));
    }

    fn opcode(&mut self, site: &'static Site, check: NativePredicate) {
        let check = if self.span_refused {
            NativePredicate::with_proof(check.passed(), "preceding_VGPR_spans_fit_the_register_file")
        } else {
            check
        };
        (self.visit)(site, Verdict::Native(check));
    }
}

use crate::seal::{Evaluation, EvaluationPolicy, Off, On};
use crate::translate::what_if::{NativePredicate, Site, Verdict, Visit, wave_checks};

const fn check(id: &'static str, refusal: &'static str, source: &'static str) -> Site {
    Site { id, refusal, source, stand_in: "V" }
}

const VGPR_SPAN: &Site = &check("site.2dd2021d1ad2.1", "vgpr_operand_past_v255", "AMD RDNA2 ISA §3.6.1 Out of Range Behavior and §§13.5–13.8 VGPR operands");
const UNKNOWN_OPCODE: &Site = &check("site.0f7ce1a1b1b7.1", "vgpr_unknown_opcode", "AMD RDNA2 ISA §§13.3–13.9, per-format OPCODE fields");
const RELATIVE_SIG: &Site = &wave_checks::vgpr_site("site.3d99c27cb0e9.1", DYNAMIC, "AMD RDNA2 ISA §12.8 VGPR Indexing");
const RELATIVE_EXTENT: &Site = &wave_checks::vgpr_site("site.3d26b2ab649d.1", DYNAMIC, "AMD RDNA2 ISA §12.8 VGPR Indexing");
const INTERP_SIG: &Site = &wave_checks::vgpr_site("site.d380fe77ee5b.1", "vgpr_vop3_interp_unsized", "AMD RDNA2 ISA §12.11.1, parameter interpolation on 16-bit data");
const CMP_SIG: &Site = &wave_checks::vgpr_site("site.ab02181e8cd7.1", "vgpr_width_unlisted", "AMD RDNA2 ISA §12.9, VOPC operand widths");
const WIDE_SIG: &Site = &wave_checks::vgpr_site("site.ab02181e8cd7.2", "vgpr_width_unlisted", "AMD RDNA2 ISA §§12.8, 12.12, wide VALU operand widths");
const EXT_WIDE: &Site = &check("site.a4430e65efc1.1", "vgpr_ext_on_wide_operand", "AMD RDNA2 ISA §§13.3.7–13.3.10 SDWA and DPP; §§12.8–12.10 operand widths");
const SCALAR_SLOT: &Site = &check("site.b1b7a7cb47fb.1", "vgpr_scalar_slot_names_vgpr", "AMD RDNA2 ISA Table 20 operand codes, §§12.8 and 12.12 scalar lane/mask operands");
const INTERP_OPCODE: &Site = &check("site.79b8bda6975c.1", "vgpr_unknown_opcode", "AMD RDNA2 ISA §12.11, VINTRP OPCODE");
const EXPORT_EN: &Site = &check("site.74701f8b45c7.1", "vgpr_export_en_invalid", "AMD RDNA2 ISA Table 106, EXP EN and COMPR");
const DS_GDS: &Site = &check("site.69e1d9f82e55.1", "vgpr_ds_gds_op_unsized", "AMD RDNA2 ISA §12.13, DS GWS and ordered-count opcodes");
const DS_SRC2: &Site = &check("site.096eac01cd38.1", "vgpr_ds_src2_unsized", "AMD RDNA2 ISA §12.13.1, DS SRC2 opcodes");
const DS_CMPXCHG: &Site = &check("site.f822bd4e367f.1", "vgpr_ds_condxchg32_unsized", "AMD RDNA2 ISA §12.13, DS_CONDXCHG32_RTN_B64");
const DS_WIDTH: &Site = &check("site.0ac46615da12.1", "vgpr_ds_op_unlisted", "AMD RDNA2 ISA §12.13, DS operand shapes");
const DS_FORM: &Site = &check("site.81385fb5b887.1", "vgpr_ds_op_unlisted", "AMD RDNA2 ISA §12.13, DS operand shapes");
const BUFFER_LDS_TFE: &Site = &check("site.016a649f2dcf.1", "vgpr_buffer_lds_tfe", "AMD RDNA2 ISA §8.1.9 Buffer Load to LDS and §8.2.1 TFE");
const BUFFER_STORE_TFE: &Site = &check("site.0fd8298355ca.1", "vgpr_tfe_on_store_unsized", "AMD RDNA2 ISA §8.2.1 TFE and §§13.6.1–13.6.2 buffer encodings");
const SCRATCH_SADDR: &Site = &check("site.8b43c4ef213f.1", "vgpr_scratch_address_unsized", "AMD RDNA2 ISA Table 102, SCRATCH SADDR");
const IMAGE_MSAA: &Site = &check("site.381769417d0b.1", "vgpr_mimg_msaa_sampler_unsized", "AMD RDNA2 ISA Tables 42–43, MIMG DIM by sampler use");
const IMAGE_BVH: &Site = &check("site.123b35a142c1.1", "vgpr_mimg_bvh_unsized", "AMD RDNA2 ISA §§12.16, 13.7.1, MIMG BVH opcodes");
const IMAGE_LWE: &Site = &check("site.b3403763f4d0.1", "vgpr_mimg_lwe_unsized", "AMD RDNA2 ISA §13.7.1, MIMG LWE");
const IMAGE_A16: &Site = &check("site.11a7a82b1ebb.1", "vgpr_mimg_a16_unsized", "AMD RDNA2 ISA §13.7.1, MIMG A16");
const IMAGE_CD: &Site = &check("site.a422903c4ac6.1", "vgpr_mimg_cd_unsized", "AMD RDNA2 ISA §§8.2.5, 12.16, MIMG coarse derivatives");
const IMAGE_G16: &Site = &check("site.ef8fc371eaa4.1", "vgpr_mimg_g16_unsized", "AMD RDNA2 ISA §§8.2.5, 12.16, MIMG 16-bit derivatives");
const IMAGE_MODIFIER: &Site = &check("site.c897b02be7d6.1", "vgpr_mimg_op_unlisted", "AMD RDNA2 ISA §12.16, MIMG instruction modifiers");
const IMAGE_DERIVATIVE: &Site = &check("site.ed5ef1620d6d.1", "vgpr_mimg_cube_derivative_unsized", "AMD RDNA2 ISA §8.2.5, MIMG derivative coordinates");
const SAMPLE_DMASK: &Site = &check("site.09d8aca50e68.1", "vgpr_mimg_dmask_zero", "AMD RDNA2 ISA §13.7.1, MIMG DMASK");
const LOAD_STORE_DMASK: &Site = &check("site.09d8aca50e68.2", "vgpr_mimg_dmask_zero", "AMD RDNA2 ISA §13.7.1, MIMG DMASK");
const ATOMIC_DMASK: &Site = &check("site.09d8aca50e68.3", "vgpr_mimg_dmask_zero", "AMD RDNA2 ISA §13.7.1, MIMG DMASK");
const RESINFO_DMASK: &Site = &check("site.09d8aca50e68.4", "vgpr_mimg_dmask_zero", "AMD RDNA2 ISA §13.7.1, MIMG DMASK");
const IMAGE_D16: &Site = &check("site.982b18a41b0a.1", "vgpr_mimg_d16_op_not_allowed", "AMD RDNA2 ISA §13.7.1, MIMG D16 opcode list");
const IMAGE_STORE_TFE: &Site = &check("site.0d0c269c28ee.1", "vgpr_tfe_on_store_unsized", "AMD RDNA2 ISA §8.2.1 TFE and §13.7.1 MIMG encoding");
const IMAGE_NSA: &Site = &check("site.e31674f7bc95.1", "vgpr_mimg_nsa_short", "AMD RDNA2 ISA §8.2.2 Non-Sequential Addresses, §13.7.1 MIMG NSA");

const MEMORY_KIND: &Site = &check("site.90abde098a42.1", "vgpr_mem_op_unlisted", "AMD RDNA2 ISA §§12.14–12.15 and 13.8, VMEM load/store/atomic opcodes");
const MEMORY_FORMAT: &Site = &check("site.5e0dc25434ee.1", "vgpr_mem_op_unlisted", "AMD RDNA2 ISA §12.14, formatted buffer data components");
const MEMORY_DWORDS: &Site = &check("site.5e0dc25434ee.2", "vgpr_mem_op_unlisted", "AMD RDNA2 ISA §§12.14–12.15, dword vector VMEM opcodes");
const MEMORY_WIDTH: &Site = &check("site.90abde098a42.2", "vgpr_mem_op_unlisted", "AMD RDNA2 ISA §§12.14–12.15 and 13.8, VMEM data widths");
const IMAGE_OPCODE: &Site = &check("site.a9abe47d929b.1", "vgpr_mimg_op_unlisted", "AMD RDNA2 ISA §§12.16, 13.7.1, MIMG opcodes");

struct SealedSizing<'a, 'batch>(&'a mut Evaluation<'batch, On>);

impl Observe for SealedSizing<'_, '_> {
    #[inline(always)]
    fn decide<A, R>(&mut self, operand: A, _off: NativeCheck<Off, A, R>, on: NativeCheck<On, A, R>) -> R {
        on(self.0, operand)
    }
}

type NativeCheck<P, A, R> = fn(&mut Evaluation<'_, P>, A) -> R;

#[inline(always)]
fn require<V: Observe, A>(
    visit: &mut V,
    site: &'static Site,
    operand: A,
    off: NativeCheck<Off, A, bool>,
    on: NativeCheck<On, A, bool>,
) -> Result<(), &'static str> {
    let admitted = visit.decide(operand, off, on);
    visit.check(site, admitted);
    admitted.then_some(()).ok_or(site.refusal)
}

#[inline(always)]
fn require_opcode<V: Observe, A>(
    visit: &mut V,
    site: &'static Site,
    operand: A,
    off: NativeCheck<Off, A, bool>,
    on: NativeCheck<On, A, bool>,
) -> Result<(), &'static str> {
    let admitted = visit.decide(operand, off, on);
    visit.opcode(site, NativePredicate::evaluated(admitted));
    admitted.then_some(()).ok_or(site.refusal)
}

#[inline(always)]
fn unknown_opcode_decision<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, name: Option<&str>) -> bool {
    if name.is_some() {
        crate::decide!(P, evaluation, "vgpr.unknown_opcode.pass", true)
    } else {
        crate::decide!(P, evaluation, "vgpr.unknown_opcode.fail", false)
    }
}

#[inline(always)]
fn relative_sig_decision<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, name: &str) -> bool {
    if !relative_name(name) {
        crate::decide!(P, evaluation, "vgpr.relative_sig.pass", true)
    } else {
        false
    }
}

/// The 16-bit interpolation forms of VOP3 (RDNA 2 ISA 10.4.3 and 12.12): SRC0 holds the attribute bit-fields (no register), SRC1 the I or J
/// VGPR, SRC2 a VGPR for `v_interp_p1lv_f16` and `v_interp_p2_f16`, VDST one VGPR (the f32 result of p1ll and p1lv, the f16 half of p2).
/// Sized (`interp16_sig`) except where op_sel is set where the ISA gives it no meaning: any bit of op_sel on p1ll or p1lv, and op_sel[0..2] on p2
/// (op_sel[3] picks the half of the destination, 12.12 `V_INTERP_P2_F16`); those forms are this site's refusal.
#[inline(always)]
fn interp_sig_decision<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, name: &str) -> bool {
    if !matches!(name, "v_interp_p1ll_f16" | "v_interp_p1lv_f16" | "v_interp_p2_f16") {
        crate::decide!(P, evaluation, "vgpr.interp_sig.pass", true)
    } else {
        crate::decide!(P, evaluation, "vgpr.interp_sig.fail", false)
    }
}

#[inline(always)]
fn cmp_sig_decision<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, (wide, name): (bool, &str)) -> bool {
    if wide || !name.contains("64") {
        crate::decide!(P, evaluation, "vgpr.cmp_sig.pass", true)
    } else {
        false
    }
}

#[inline(always)]
fn wide_sig_decision<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, name: &str) -> bool {
    if !name.contains("64") && !name.contains("qsad") {
        crate::decide!(P, evaluation, "vgpr.wide_sig.pass", true)
    } else {
        false
    }
}

#[inline(always)]
fn relative_extent_decision<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, allow_relative: bool) -> bool {
    if allow_relative {
        crate::decide!(P, evaluation, "vgpr.relative_extent.pass", true)
    } else {
        false
    }
}

#[inline(always)]
fn ext_wide_decision<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, (wide, ext): (bool, Ext)) -> bool {
    if !wide || ext == Ext::None {
        crate::decide!(P, evaluation, "vgpr.ext_wide.pass", true)
    } else {
        crate::decide!(P, evaluation, "vgpr.ext_wide.fail", false)
    }
}

#[inline(always)]
fn scalar_slot_decision<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, f: u16) -> bool {
    if f < OP_VGPR0 {
        crate::decide!(P, evaluation, "vgpr.scalar_slot.pass", true)
    } else {
        crate::decide!(P, evaluation, "vgpr.scalar_slot.fail", false)
    }
}

#[inline(always)]
fn interp_opcode_decision<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, op: u16) -> bool {
    if op <= 2 {
        crate::decide!(P, evaluation, "vgpr.interp_opcode.pass", true)
    } else {
        false
    }
}

#[inline(always)]
fn export_en_decision<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, en: u32) -> bool {
    if matches!(en, 0 | 3 | 0xC | 0xF) {
        crate::decide!(P, evaluation, "vgpr.export_en.pass", true)
    } else {
        crate::decide!(P, evaluation, "vgpr.export_en.fail", false)
    }
}

#[inline(always)]
fn ds_gds_decision<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, first_token: &str) -> bool {
    if !matches!(first_token, "gws" | "ordered") {
        crate::decide!(P, evaluation, "vgpr.ds_gds.pass", true)
    } else {
        crate::decide!(P, evaluation, "vgpr.ds_gds.fail", false)
    }
}

#[inline(always)]
fn ds_src2_decision<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, name: &str) -> bool {
    if !name.contains("src2") {
        crate::decide!(P, evaluation, "vgpr.ds_src2.pass", true)
    } else {
        crate::decide!(P, evaluation, "vgpr.ds_src2.fail", false)
    }
}

#[inline(always)]
fn ds_cmpxchg_decision<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, first_token: &str) -> bool {
    if first_token != "condxchg32" {
        crate::decide!(P, evaluation, "vgpr.ds_cmpxchg.pass", true)
    } else {
        crate::decide!(P, evaluation, "vgpr.ds_cmpxchg.fail", false)
    }
}

#[inline(always)]
fn ds_width_decision<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, width: Option<u32>) -> bool {
    if width.is_some() {
        crate::decide!(P, evaluation, "vgpr.ds_width.pass", true)
    } else {
        false
    }
}

#[inline(always)]
fn buffer_lds_tfe_decision<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, tfe: u32) -> bool {
    if tfe == 0 {
        crate::decide!(P, evaluation, "vgpr.buffer_lds_tfe.pass", true)
    } else {
        crate::decide!(P, evaluation, "vgpr.buffer_lds_tfe.fail", false)
    }
}

#[inline(always)]
fn buffer_store_tfe_decision<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, (tfe, kind): (u32, Kind)) -> bool {
    if tfe == 0 || kind == Kind::Load {
        crate::decide!(P, evaluation, "vgpr.buffer_store_tfe.pass", true)
    } else {
        crate::decide!(P, evaluation, "vgpr.buffer_store_tfe.fail", false)
    }
}

#[inline(always)]
fn scratch_saddr_decision<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, saddr: u16) -> bool {
    if !matches!(saddr, 125 | 127) {
        crate::decide!(P, evaluation, "vgpr.scratch_saddr.pass", true)
    } else {
        crate::decide!(P, evaluation, "vgpr.scratch_saddr.fail", false)
    }
}

#[inline(always)]
fn image_msaa_decision<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, (dim, sampler): (u32, bool)) -> bool {
    if dim < 6 || (!sampler && dim < 8) {
        crate::decide!(P, evaluation, "vgpr.image_msaa.pass", true)
    } else {
        crate::decide!(P, evaluation, "vgpr.image_msaa.fail", false)
    }
}

#[inline(always)]
fn image_bvh_decision<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, name: &str) -> bool {
    if !name.starts_with("image_bvh") {
        crate::decide!(P, evaluation, "vgpr.image_bvh.pass", true)
    } else {
        crate::decide!(P, evaluation, "vgpr.image_bvh.fail", false)
    }
}

#[inline(always)]
fn image_lwe_decision<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, lo: u32) -> bool {
    if bits(lo, 17, 1) == 0 {
        crate::decide!(P, evaluation, "vgpr.image_lwe.pass", true)
    } else {
        crate::decide!(P, evaluation, "vgpr.image_lwe.fail", false)
    }
}

#[inline(always)]
fn image_a16_decision<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, inst: &Inst) -> bool {
    if !inst.mimg_a16() {
        crate::decide!(P, evaluation, "vgpr.image_a16.pass", true)
    } else {
        crate::decide!(P, evaluation, "vgpr.image_a16.fail", false)
    }
}

#[inline(always)]
fn image_opcode_decision<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, (sampler, load, store, atomic, resinfo): (bool, bool, bool, bool, bool)) -> bool {
    if sampler || load || store || atomic || resinfo {
        crate::decide!(P, evaluation, "vgpr.image_opcode.pass", true)
    } else {
        crate::decide!(P, evaluation, "vgpr.image_opcode.fail", false)
    }
}

#[inline(always)]
fn image_cd_decision<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, modifier: &str) -> bool {
    if modifier != "cd" {
        crate::decide!(P, evaluation, "vgpr.image_cd.pass", true)
    } else {
        crate::decide!(P, evaluation, "vgpr.image_cd.fail", false)
    }
}

#[inline(always)]
fn image_g16_decision<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, modifier: &str) -> bool {
    if modifier != "g16" {
        crate::decide!(P, evaluation, "vgpr.image_g16.pass", true)
    } else {
        crate::decide!(P, evaluation, "vgpr.image_g16.fail", false)
    }
}

#[inline(always)]
fn image_derivative_decision<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, width: Option<u32>) -> bool {
    if width.is_some() {
        crate::decide!(P, evaluation, "vgpr.image_derivative.pass", true)
    } else {
        crate::decide!(P, evaluation, "vgpr.image_derivative.fail", false)
    }
}

#[inline(always)]
fn sample_dmask_decision<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, components: u32) -> bool {
    if components != 0 {
        crate::decide!(P, evaluation, "vgpr.sample_dmask.pass", true)
    } else {
        crate::decide!(P, evaluation, "vgpr.sample_dmask.fail", false)
    }
}

#[inline(always)]
fn load_store_dmask_decision<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, components: u32) -> bool {
    if components != 0 {
        crate::decide!(P, evaluation, "vgpr.load_store_dmask.pass", true)
    } else {
        crate::decide!(P, evaluation, "vgpr.load_store_dmask.fail", false)
    }
}

#[inline(always)]
fn atomic_dmask_decision<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, components: u32) -> bool {
    if components != 0 {
        crate::decide!(P, evaluation, "vgpr.atomic_dmask.pass", true)
    } else {
        crate::decide!(P, evaluation, "vgpr.atomic_dmask.fail", false)
    }
}

#[inline(always)]
fn resinfo_dmask_decision<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, components: u32) -> bool {
    if components != 0 {
        crate::decide!(P, evaluation, "vgpr.resinfo_dmask.pass", true)
    } else {
        crate::decide!(P, evaluation, "vgpr.resinfo_dmask.fail", false)
    }
}

#[inline(always)]
fn image_d16_decision<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, (d16, allowed): (bool, bool)) -> bool {
    if !d16 || allowed {
        crate::decide!(P, evaluation, "vgpr.image_d16.pass", true)
    } else {
        crate::decide!(P, evaluation, "vgpr.image_d16.fail", false)
    }
}

#[inline(always)]
fn image_store_tfe_decision<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, (tfe, is_load): (u32, bool)) -> bool {
    if tfe == 0 || is_load {
        crate::decide!(P, evaluation, "vgpr.image_store_tfe.pass", true)
    } else {
        crate::decide!(P, evaluation, "vgpr.image_store_tfe.fail", false)
    }
}

#[inline(always)]
fn image_nsa_decision<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, (addr_n, nsa): (u32, u32)) -> bool {
    if addr_n <= 1 + 4 * nsa {
        crate::decide!(P, evaluation, "vgpr.image_nsa.pass", true)
    } else {
        crate::decide!(P, evaluation, "vgpr.image_nsa.fail", false)
    }
}

#[inline(always)]
fn vgpr_span_decision<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, (first, width): (u32, u32)) -> bool {
    if first + width <= 256 {
        crate::decide!(P, evaluation, "vgpr.vgpr_span.pass", true)
    } else {
        crate::decide!(P, evaluation, "vgpr.vgpr_span.fail", false)
    }
}

struct Acc<V> {
    visit: V,
    extent: u32,
    /// `vgpr_extent_bounded`: an M0-relative instruction is walked (its explicit D and S0 registers named) instead of refused.
    allow_relative: bool,
    /// An M0-relative instruction was walked.
    relative: bool,
    /// The VGPRs named, one bit each (`names_vgpr`).
    named: [u64; 4],
}

impl<V: Observe> Acc<V> {
    /// VGPRs `first .. first + width` are named. The register fields are 8 bits (RDNA2 ISA, 13: VADDR, VDATA, VSRC `[7:0]`), so
    /// a run past v255 cannot be encoded: it is refused.
    fn name(&mut self, first: u32, width: u32) -> Result<(), &'static str> {
        if width == 0 {
            return Ok(());
        }
        let pass = self.visit.decide((first, width),
            vgpr_span_decision::<Off>, vgpr_span_decision::<On>);
        self.visit.check(VGPR_SPAN, pass);
        if !pass {
            return if V::CONTINUE_SPANS { Ok(()) } else { Err(VGPR_SPAN.refusal) };
        }
        self.extent = self.extent.max(first + width);
        for r in first..first + width {
            self.named[(r / 64) as usize] |= 1 << (r % 64);
        }
        Ok(())
    }
}

/// The highest VGPR index the program names plus one (0 when it names none), or the refusal.
pub fn vgpr_extent(code: &[Inst]) -> Result<u32, VgprRefusal> {
    Ok(extent_with(code, false, Silent)?.fixed)
}

/// What `vgpr_extent_bounded` found: the highest VGPR the instructions name explicitly plus one, and whether the program has an
/// M0-relative VGPR access (`v_movrel*`, `v_swaprel_b32`) whose reach no instruction bounds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Extent {
    /// The explicit registers: for an M0-relative instruction its D and S0 fields (the base the offset M0 is added to).
    pub fixed: u32,
    /// An M0-relative access is in the program: its reach is `VGPR[base + M0]`, bounded only by the allocation (RDNA2 ISA 3.6.1:
    /// out of the allocation a source reads VGPR0 and a destination is dropped).
    pub relative: bool,
}

/// `vgpr_extent`, except that an M0-relative instruction is not refused: its explicit D and S0 registers (the bases, RDNA2 ISA 12.8
/// "VGPR Indexing" table: `VGPR[D+M0]`, `VGPR[S0+M0]`) are named as for any VOP1 and `relative` is set. The caller bounds the
/// relative reach by the allocation (it cannot be bounded by the instructions).
pub fn vgpr_extent_bounded(code: &[Inst]) -> Result<Extent, VgprRefusal> {
    extent_with(code, true, Silent)
}

/// Stage decisions from the store's bounded sizing pass. The dispatch gate
/// consumes the result, including the first refusal, after its prior checks.
pub fn vgpr_extent_bounded_sealed_words(
    words: &[u32], evaluation: &mut Evaluation<'_, On>,
) -> Result<Extent, VgprRefusal> {
    extent_with(&decode_sizing(words)?, true, SealedSizing(evaluation))
}

#[inline]
fn extent_with<V: Observe>(code: &[Inst], allow_relative: bool, visit: V) -> Result<Extent, VgprRefusal> {
    let mut acc = Acc { visit, extent: 0, allow_relative, relative: false, named: [0; 4] };
    for i in code {
        inst_extent(i, &mut acc).map_err(|name| VgprRefusal { name, pc: i.pc })?;
    }
    Ok(Extent { fixed: acc.extent, relative: acc.relative })
}

/// Whether the program names VGPR `reg` in any operand (a source or a destination, at its sized width: a pair names both registers).
/// A program that does not name a register cannot read the value the hardware started it with in that register. An M0-relative access
/// (`v_movrel*`, `v_swaprel_b32`) reaches `VGPR[base + M0]` (RDNA2 ISA 12.8, "VGPR Indexing"), any register, so a program with one names
/// every register. An operand the pass cannot size gives its named refusal (`VgprRefusal`). Cost: the one pass `vgpr_extent` makes, once
/// per program by the caller; none per frame.
pub fn names_vgpr(code: &[Inst], reg: u32) -> Result<bool, VgprRefusal> {
    let mut acc = Acc { visit: Silent, extent: 0, allow_relative: true, relative: false, named: [0; 4] };
    for i in code {
        inst_extent(i, &mut acc).map_err(|name| VgprRefusal { name, pc: i.pc })?;
    }
    Ok(acc.relative || (reg < 256 && acc.named[(reg / 64) as usize] >> (reg % 64) & 1 != 0))
}

/// `vgpr_extent_bounded` of program words (decoded with the crate's decoder).
pub fn vgpr_extent_bounded_words(words: &[u32]) -> Result<Extent, VgprRefusal> {
    vgpr_extent_bounded(&decode_sizing(words)?)
}

/// `vgpr_extent` of program words (decoded with the crate's decoder).
pub fn vgpr_extent_words(words: &[u32]) -> Result<u32, VgprRefusal> {
    vgpr_extent(&decode_sizing(words)?)
}

fn decode_sizing(words: &[u32]) -> Result<Vec<Inst>, VgprRefusal> {
    crate::decode_program(words).map_err(|_| VgprRefusal { name: "vgpr_decode_failed", pc: 0 })
}

fn inst_extent(i: &Inst, acc: &mut Acc<impl Observe>) -> Result<(), &'static str> {
    match i.enc {
        // Scalar and program-flow encodings name no VGPR (RDNA2 ISA, SOP1/SOP2/SOPK/SOPC/SOPP/SMEM fields are SGPR or constants).
        Enc::Sop1 | Enc::Sop2 | Enc::Sopk | Enc::Sopc | Enc::Sopp | Enc::Smem => Ok(()),
        _ => {
            let name = i.base_name();
            require(&mut acc.visit, UNKNOWN_OPCODE, name, unknown_opcode_decision::<Off>, unknown_opcode_decision::<On>)?;
            let name = name.unwrap();
            match i.enc {
                Enc::Vop1 | Enc::Vop2 | Enc::Vopc | Enc::Vop3 | Enc::Vop3p => valu(i, name, acc),
                Enc::Vintrp => vintrp(i, acc),
                Enc::Exp => exp(i, acc),
                Enc::Ds => ds(i, name, acc),
                Enc::Mubuf | Enc::Mtbuf => buffer(i, name, acc),
                Enc::Mimg => mimg(i, name, acc),
                Enc::Flat | Enc::Global | Enc::Scratch => flat(i, name, acc),
                _ => Ok(()),
            }
        }
    }
}

// ---- VALU ----

/// What one VALU source slot holds.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Src {
    /// The slot is not used by the instruction (its field is ignored).
    Unused,
    /// A 9-bit source: a VGPR of this many dwords when the field is 256 or more.
    Vec(u8),
    /// A slot that is scalar by the ISA (a lane select, a carry or condition mask): a VGPR code in it is refused.
    Scalar,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Dst {
    /// No VGPR destination (compares, v_readlane, v_readfirstlane write an SGPR or a mask; v_nop writes nothing).
    None,
    Vgpr(u8),
}

struct Sig {
    dst: Dst,
    src: [Src; 3],
}

const fn sig(dst: Dst, a: Src, b: Src, c: Src) -> Sig {
    Sig { dst, src: [a, b, c] }
}

use Dst::Vgpr as Dv;
use Src::{Scalar as Sc, Unused as Un, Vec as Vc};

/// Operand widths of the VALU forms that have a 64-bit or 128-bit operand, by name (every other name has 32-bit or 16-bit
/// operands, one VGPR each: RDNA2 ISA 12.1, "double-precision" operands are the `_F64`/`_I64`/`_U64`/`_B64` names, VGPR pairs).
/// Sources: the instruction pages of RDNA2 ISA 12.8 (VOP1) and 12.12 (VOP3A/B): D, S0, S1, S2 types in each description.
fn wide_sig(name: &str) -> Option<Sig> {
    Some(match name {
        // VOP1: `D.d = f(S0.d)` and the conversions between 32-bit and 64-bit (12.8: V_CVT_F64_F32, V_CVT_F32_F64, ...).
        "v_trunc_f64" | "v_ceil_f64" | "v_rndne_f64" | "v_floor_f64" | "v_fract_f64" | "v_rcp_f64" | "v_rsq_f64" | "v_sqrt_f64" | "v_frexp_mant_f64" => sig(Dv(2), Vc(2), Un, Un),
        "v_cvt_f64_f32" | "v_cvt_f64_i32" | "v_cvt_f64_u32" => sig(Dv(2), Vc(1), Un, Un),
        "v_cvt_f32_f64" | "v_cvt_i32_f64" | "v_cvt_u32_f64" | "v_frexp_exp_i32_f64" => sig(Dv(1), Vc(2), Un, Un),
        // VOP3: double-precision arithmetic (12.12), `D.d = S0.d op S1.d (op S2.d)`.
        "v_add_f64" | "v_mul_f64" | "v_min_f64" | "v_max_f64" => sig(Dv(2), Vc(2), Vc(2), Un),
        "v_fma_f64" | "v_div_fixup_f64" | "v_div_scale_f64" | "v_div_fmas_f64" => sig(Dv(2), Vc(2), Vc(2), Vc(2)),
        // V_LDEXP_F64 `D.d = S0.d * 2^S1.i`; V_TRIG_PREOP_F64 "segment select S1.u[4:0]": S1 is 32-bit.
        "v_ldexp_f64" | "v_trig_preop_f64" => sig(Dv(2), Vc(2), Vc(1), Un),
        // `{vcc_out,D.u64} = S0.u32 * S1.u32 + S2.u64` (V_MAD_U64_U32, V_MAD_I64_I32).
        "v_mad_u64_u32" | "v_mad_i64_i32" => sig(Dv(2), Vc(1), Vc(1), Vc(2)),
        // `D.u64 = S1.u64 << S0.u[5:0]` (V_LSHLREV_B64, V_LSHRREV_B64, V_ASHRREV_I64): the count is S0, 32-bit.
        "v_lshlrev_b64" | "v_lshrrev_b64" | "v_ashrrev_i64" => sig(Dv(2), Vc(1), Vc(2), Un),
        // V_QSAD_PK_U16_U8, V_MQSAD_PK_U16_U8: `D[63:0]`, S0 `[55:0]`, S1 `[31:0]`, S2 `[63:0]`.
        "v_qsad_pk_u16_u8" | "v_mqsad_pk_u16_u8" => sig(Dv(2), Vc(2), Vc(1), Vc(2)),
        // V_MQSAD_U32_U8: `D[127:0]`, S0 `[55:0]`, S1 `[31:0]`, S2 `[127:0]`.
        "v_mqsad_u32_u8" => sig(Dv(4), Vc(2), Vc(1), Vc(4)),
        _ => return None,
    })
}

/// VOP3 ops (native encodings) that read two sources; every other native VOP3 op reads three (RDNA2 ISA 12.12).
fn vop3_two_src(name: &str) -> bool {
    matches!(
        name,
        "v_add_f64"
            | "v_mul_f64"
            | "v_min_f64"
            | "v_max_f64"
            | "v_ldexp_f64"
            | "v_ldexp_f32"
            | "v_trig_preop_f64"
            | "v_mul_lo_u32"
            | "v_mul_hi_u32"
            | "v_mul_lo_i32"
            | "v_mul_hi_i32"
            | "v_lshlrev_b64"
            | "v_lshrrev_b64"
            | "v_ashrrev_i64"
            | "v_add_u16"
            | "v_sub_u16"
            | "v_mul_lo_u16"
            | "v_lshrrev_b16"
            | "v_ashrrev_i16"
            | "v_lshlrev_b16"
            | "v_max_u16"
            | "v_max_i16"
            | "v_min_u16"
            | "v_min_i16"
            | "v_add_i16"
            | "v_sub_i16"
            | "v_add_i32"
            | "v_sub_i32"
            | "v_add_co_u32"
            | "v_sub_co_u32"
            | "v_subrev_co_u32"
            | "v_pack_b32_f16"
            | "v_cvt_pknorm_i16_f16"
            | "v_cvt_pknorm_u16_f16"
            | "v_cvt_pknorm_i16_f32"
            | "v_cvt_pknorm_u16_f32"
            | "v_cvt_pk_u16_u32"
            | "v_cvt_pk_i16_i32"
            | "v_bfm_b32"
            | "v_bcnt_u32_b32"
            | "v_mbcnt_lo_u32_b32"
            | "v_mbcnt_hi_u32_b32"
            | "v_readlane_b32"
            | "v_writelane_b32"
    )
}

/// VOP3P ops that read three sources (the mads, fmas and dots); the other packed ops read two.
fn vop3p_three_src(name: &str) -> bool {
    matches!(name, "v_pk_mad_i16" | "v_pk_mad_u16" | "v_pk_fma_f16" | "v_fma_mix_f32" | "v_fma_mixlo_f16" | "v_fma_mixhi_f16") || name.starts_with("v_dot")
}

/// The operands of the 16-bit parameter interpolation forms whose op_sel the ISA gives a meaning (12.12): VDST one VGPR, SRC1 the I/J VGPR, SRC2 a VGPR
/// for p1lv and p2 (SRC0 holds the attribute bit-fields, no register). `None` for any other instruction and for a form with an op_sel it does not define.
fn interp16_sig(i: &Inst, name: &str) -> Option<Sig> {
    let opsel = i.vop3_opsel();
    match name {
        "v_interp_p1ll_f16" if opsel == 0 => Some(sig(Dv(1), Un, Vc(1), Un)),
        "v_interp_p1lv_f16" if opsel == 0 => Some(sig(Dv(1), Un, Vc(1), Vc(1))),
        "v_interp_p2_f16" if opsel & 7 == 0 => Some(sig(Dv(1), Un, Vc(1), Vc(1))),
        _ => None,
    }
}

fn valu_sig(i: &Inst, name: &str, visit: &mut impl Observe) -> Result<Sig, &'static str> {
    // M0-relative indexing: RDNA2 ISA 12.8, VGPR Indexing table.
    require_opcode(visit, RELATIVE_SIG, name, relative_sig_decision::<Off>, relative_sig_decision::<On>)?;
    // No operands (RDNA2 ISA 12.8: V_NOP "do nothing", V_PIPEFLUSH, V_CLREXCP).
    if matches!(name, "v_nop" | "v_pipeflush" | "v_clrexcp") {
        return Ok(sig(Dst::None, Un, Un, Un));
    }
    // 16-bit interpolation in VOP3 overloads SRC0 (attr bit-fields) and SRC1 (the I/J VGPR, a 9-bit VGPR operand like any VOP3 source:
    // 10.4 "Parameter Interpolation on 16-bit data", the LLVM MC tests encode src1 0x102 as v2): sized (`interp_sig_decision`).
    if let Some(s) = interp16_sig(i, name) {
        return Ok(s);
    }
    require_opcode(visit, INTERP_SIG, name, interp_sig_decision::<Off>, interp_sig_decision::<On>)?;
    let kind = (i.enc == Enc::Vop3).then(|| crate::vop3_kind(i.op));
    let is_cmp = i.enc == Enc::Vopc || kind == Some(Vop3Kind::FromVopc);
    if is_cmp {
        // Compares write a mask (VCC, an SGPR pair or EXEC), never a VGPR. The operand type is the name's last token (12.9).
        let wide = name.ends_with("_f64") || name.ends_with("_i64") || name.ends_with("_u64");
        require_opcode(visit, CMP_SIG, (wide, name), cmp_sig_decision::<Off>, cmp_sig_decision::<On>)?;
        let w = if wide { 2 } else { 1 };
        // V_CMP_CLASS_F64: S0 is the double, S1 is the 32-bit class mask.
        return Ok(if name.contains("_class_") { sig(Dst::None, Vc(w), Vc(1), Un) } else { sig(Dst::None, Vc(w), Vc(w), Un) });
    }
    if let Some(s) = wide_sig(name) {
        return Ok(s);
    }
    require_opcode(visit, WIDE_SIG, name, wide_sig_decision::<Off>, wide_sig_decision::<On>)?;
    let one = Vc(1);
    // Scalar-slot forms. V_READLANE_B32 (D is an SGPR, S1 the lane select), V_READFIRSTLANE_B32, V_WRITELANE_B32 (S0 the scalar
    // value, S1 the lane select), V_PERMLANE16/X16 (S1, S2 the lane selects): RDNA2 ISA 12.12 and 12.8.
    match name {
        "v_readlane_b32" => return Ok(sig(Dst::None, one, Sc, Un)),
        "v_readfirstlane_b32" => return Ok(sig(Dst::None, one, Un, Un)),
        "v_writelane_b32" => return Ok(sig(Dv(1), Sc, Sc, Un)),
        "v_permlane16_b32" | "v_permlanex16_b32" => return Ok(sig(Dv(1), one, Sc, Sc)),
        // V_SWAP_B32 exchanges two VGPRs: VDST and SRC0 (12.8).
        "v_swap_b32" => return Ok(sig(Dv(1), one, Un, Un)),
        _ => {}
    }
    // The condition or carry-in of a VOP3 form is a mask in SGPRs (12.12: V_CNDMASK_B32 "VCC source may be an SGPR pair",
    // V_ADDC_CO_U32 carry-in).
    let mask3 = matches!(name, "v_cndmask_b32" | "v_addc_co_u32" | "v_subb_co_u32" | "v_subbrev_co_u32");
    Ok(match i.enc {
        Enc::Vop1 => sig(Dv(1), one, Un, Un),
        Enc::Vop2 | Enc::Vopc => sig(Dv(1), one, one, Un),
        Enc::Vop3p => sig(Dv(1), one, one, if vop3p_three_src(name) { one } else { Un }),
        _ => match kind {
            Some(Vop3Kind::FromVop1) => sig(Dv(1), one, Un, Un),
            Some(Vop3Kind::FromVop2) => sig(Dv(1), one, one, if mask3 { Sc } else { Un }),
            _ if vop3_two_src(name) => sig(Dv(1), one, one, Un),
            _ => sig(Dv(1), one, one, one),
        },
    })
}

/// Scalar source consumers share VALU instruction signatures with VGPR extent analysis.
pub(crate) fn valu_source_widths(i: &Inst) -> Option<[u16; 3]> {
    source_widths(i, &mut Silent)
}

fn source_widths(i: &Inst, visit: &mut impl Observe) -> Option<[u16; 3]> {
    Some(valu_sig(i, i.base_name()?, visit).ok()?.src.map(|src| match src {
        Src::Unused => 0,
        Src::Scalar => 1,
        Src::Vec(width) => u16::from(width),
    }))
}

fn valu(i: &Inst, name: &str, acc: &mut Acc<impl Observe>) -> Result<(), &'static str> {
    let s = if relative_name(name) {
        // The explicit fields of the relative forms are one VGPR each (the base registers), RDNA2 ISA 12.8.
        require_opcode(&mut acc.visit, RELATIVE_EXTENT, acc.allow_relative, relative_extent_decision::<Off>, relative_extent_decision::<On>)?;
        acc.relative = true;
        sig(Dv(1), Vc(1), Un, Un)
    } else {
        valu_sig(i, name, &mut acc.visit)?
    };
    let wide = matches!(s.dst, Dst::Vgpr(w) if w > 1) || s.src.iter().any(|x| matches!(x, Src::Vec(w) if *w > 1));
    // Destination VGPR (VOP1/VOP2/VOP3/VOP3P/VOP3-derived: `Inst::vdst`).
    if let Dst::Vgpr(w) = s.dst {
        acc.name(u32::from(i.vdst()), u32::from(w))?;
    }
    match i.enc {
        Enc::Vop1 | Enc::Vop2 | Enc::Vopc => {
            // SDWA and DPP operand sizing is known for 16 and 32 bits.
            require(&mut acc.visit, EXT_WIDE, (wide, i.ext), ext_wide_decision::<Off>, ext_wide_decision::<On>)?;
            // SRC0: a VGPR when the field is 256 or more; a DPP source is the VGPR in the extension dword [7:0]; an SDWA source is
            // the register in [7:0] unless S0 [23] says SGPR or constant.
            let src0 = match i.ext {
                Ext::None => (i.src(0) >= OP_VGPR0).then(|| u32::from(i.src(0) - OP_VGPR0)),
                Ext::Dpp16(d) | Ext::Dpp8(d, _) => Some(bits(d, 0, 8)),
                Ext::Sdwa(d) => (bits(d, 23, 1) == 0).then(|| bits(d, 0, 8)),
            };
            if let (Src::Vec(w), Some(r)) = (s.src[0], src0) {
                acc.name(r, u32::from(w))?;
            }
            // SRC1 (VOP2, VOPC): always a VGPR, `VSRC1 [16:9]`, unless an SDWA S1 [31] says SGPR or constant.
            if i.enc != Enc::Vop1 {
                let s1_sgpr = matches!(i.ext, Ext::Sdwa(d) if bits(d, 31, 1) != 0);
                if let (Src::Vec(w), false) = (s.src[1], s1_sgpr) {
                    acc.name(bits(i.w0, 9, 8), u32::from(w))?;
                }
            }
            Ok(())
        }
        _ => {
            // VOP3, VOP3P: three 9-bit source fields, only the ones the instruction reads.
            for (k, slot) in s.src.iter().enumerate() {
                let f = i.src(k);
                match slot {
                    Src::Unused => {}
                    Src::Vec(w) => {
                        if f >= OP_VGPR0 {
                            acc.name(u32::from(f - OP_VGPR0), u32::from(*w))?;
                        }
                    }
                    Src::Scalar => {
                        require(&mut acc.visit, SCALAR_SLOT, f, scalar_slot_decision::<Off>, scalar_slot_decision::<On>)?;
                    }
                }
            }
            Ok(())
        }
    }
}

/// VINTRP (RDNA2 ISA 10.4, Table 53): VDST (also a source of v_interp_p2_f32); VSRC is the I or J VGPR, except for
/// v_interp_mov_f32 where it selects P0/P10/P20.
fn vintrp(i: &Inst, acc: &mut Acc<impl Observe>) -> Result<(), &'static str> {
    require_opcode(&mut acc.visit, INTERP_OPCODE, i.op, interp_opcode_decision::<Off>, interp_opcode_decision::<On>)?;
    match i.op {
        0 | 1 => {
            acc.name(u32::from(i.vdst()), 1)?;
            acc.name(u32::from(i.intrp_vsrc()), 1)
        }
        2 => acc.name(u32::from(i.vdst()), 1),
        _ => unreachable!("checked VINTRP opcode"),
    }
}

/// EXP (RDNA2 ISA 11.1, Table 106): COMPR=0: EN[k] enables VSRCk; COMPR=1: EN[0] enables VSRC0 (R,G in one VGPR) and EN[2]
/// enables VSRC1 (B,A in one VGPR), valid values 0, 3, C, F.
fn exp(i: &Inst, acc: &mut Acc<impl Observe>) -> Result<(), &'static str> {
    let en = i.exp_en();
    if i.exp_compr() {
        require(&mut acc.visit, EXPORT_EN, en, export_en_decision::<Off>, export_en_decision::<On>)?;
        for k in 0..2usize {
            if en >> (2 * k) & 3 != 0 {
                acc.name(u32::from(i.exp_src(k)), 1)?;
            }
        }
    } else {
        for k in 0..4usize {
            if en >> k & 1 != 0 {
                acc.name(u32::from(i.exp_src(k)), 1)?;
            }
        }
    }
    Ok(())
}

// ---- DS ----

/// The dword count of a DS data type token (RDNA2 ISA 10.4.3 and 12.13: B32/U32/I32/F32 one dword, the 8- and 16-bit forms one
/// VGPR, B64/U64/I64/F64 two, B96 three, B128 four).
fn ds_width(tok: &str) -> Option<u32> {
    Some(match tok {
        "b8" | "u8" | "i8" | "b16" | "u16" | "i16" | "b32" | "u32" | "i32" | "f32" => 1,
        "b64" | "u64" | "i64" | "f64" => 2,
        "b96" => 3,
        "b128" => 4,
        _ => return None,
    })
}

fn ds(i: &Inst, name: &str, acc: &mut Acc<impl Observe>) -> Result<(), &'static str> {
    let n = name.strip_prefix("ds_").unwrap_or(name);
    let toks: Vec<&str> = n.split('_').collect();
    // GDS-only operations (12.13.2) and the forms whose operand rules the ISA does not spell out are refused.
    require(&mut acc.visit, DS_GDS, toks[0], ds_gds_decision::<Off>, ds_gds_decision::<On>)?;
    require(&mut acc.visit, DS_SRC2, n, ds_src2_decision::<Off>, ds_src2_decision::<On>)?;
    // DS_{READ,WRITE}_ADDTID_B32: "no part of the address comes from a VGPR" (RDNA2 ISA 10.4.3, DS_{READ,WRITE}_ADD_TID
    // Addressing): the write names DATA0, the read VDST, one dword each.
    if n == "write_addtid_b32" {
        return acc.name(u32::from(i.ds_data0()), 1);
    }
    if n == "read_addtid_b32" {
        return acc.name(u32::from(i.vdst()), 1);
    }
    require(&mut acc.visit, DS_CMPXCHG, toks[0], ds_cmpxchg_decision::<Off>, ds_cmpxchg_decision::<On>)?;
    let (vdst, addr, d0, d1) = (u32::from(i.vdst()), u32::from(i.ds_addr()), u32::from(i.ds_data0()), u32::from(i.ds_data1()));
    match toks[0] {
        "nop" => return Ok(()),
        // DS_APPEND and DS_CONSUME use M0 for the address and return the value (12.13).
        "append" | "consume" => return acc.name(vdst, 1),
        // DS_SWIZZLE_B32: the data is in ADDR ("Dword swizzle"); DS_PERMUTE/BPERMUTE: ADDR is the lane index, DATA0 the value.
        "swizzle" => {
            acc.name(addr, 1)?;
            return acc.name(vdst, 1);
        }
        "permute" | "bpermute" => {
            acc.name(addr, 1)?;
            acc.name(d0, 1)?;
            return acc.name(vdst, 1);
        }
        _ => {}
    }
    let width = toks.iter().find_map(|t| ds_width(t));
    require_opcode(&mut acc.visit, DS_WIDTH, width, ds_width_decision::<Off>, ds_width_decision::<On>)?;
    let w = width.unwrap();
    let rtn = toks.contains(&"rtn");
    acc.name(addr, 1)?;
    let form = acc.visit.decide(toks[0], ds_form_decision::<Off>, ds_form_decision::<On>);
    acc.visit.opcode(DS_FORM, NativePredicate::evaluated(form.is_ok()));
    match form? {
        // DS_READ_*: RETURN_DATA is W dwords; DS_READ2_*: two values (RETURN_DATA[0], [1]).
        DsForm::Read => acc.name(vdst, w),
        DsForm::Read2 => acc.name(vdst, 2 * w),
        DsForm::Write => acc.name(d0, w),
        DsForm::Write2 => {
            acc.name(d0, w)?;
            acc.name(d1, w)
        }
        // Two-data atomics: DATA0 and DATA1 (DS_CMPST `src = DATA2; cmp = DATA`, DS_MSKOR, DS_WRAP); DS_WRXCHG2 two values
        // exchanged, two results.
        DsForm::TwoData => {
            acc.name(d0, w)?;
            acc.name(d1, w)?;
            if rtn {
                acc.name(vdst, w)?;
            }
            Ok(())
        }
        DsForm::Exchange2 => {
            acc.name(d0, w)?;
            acc.name(d1, w)?;
            if rtn {
                acc.name(vdst, 2 * w)?;
            }
            Ok(())
        }
        DsForm::Atomic => {
            acc.name(d0, w)?;
            if rtn {
                acc.name(vdst, w)?;
            }
            Ok(())
        }
    }
}

enum DsForm {
    Read, Read2, Write, Write2, TwoData, Exchange2, Atomic,
}

#[inline]
fn ds_form_decision<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, op: &str,
) -> Result<DsForm, &'static str> {
    let form = match op {
        "read" => DsForm::Read,
        "read2" | "read2st64" => DsForm::Read2,
        "write" => DsForm::Write,
        "write2" | "write2st64" => DsForm::Write2,
        "mskor" | "cmpst" | "wrap" => DsForm::TwoData,
        "wrxchg2" | "wrxchg2st64" => DsForm::Exchange2,
        "add" | "sub" | "rsub" | "inc" | "dec" | "min" | "max" | "and" | "or" | "xor" | "wrxchg" => DsForm::Atomic,
        _ => return Err(DS_FORM.refusal),
    };
    crate::decide!(P, evaluation, "vgpr.ds_form.pass", Ok(form))
}

// ---- memory data widths (MUBUF, MTBUF, FLAT, GLOBAL, SCRATCH) ----

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Load,
    Store,
    Atomic,
}

/// The data width of a buffer or flat memory op in dwords, from its name (RDNA2 ISA 8.1 and 8.3, 12.14, 12.15):
/// `dword` 1, `dwordx2..x4` 2..4, the byte and short forms one VGPR, `format_x..xyzw` 1..4 components (D16: two per VGPR),
/// atomics one dword (`_x2`: two), a compare-swap two data dwords (`DATA[0]` is the source, `DATA[1]` the compare). Unlisted
/// names are refused.
fn mem_width(name: &str, visit: &mut impl Observe) -> Result<(Kind, u32), &'static str> {
    let toks: Vec<&str> = name.split('_').collect();
    let kind = visit.decide(toks.as_slice(), memory_kind_decision::<Off>, memory_kind_decision::<On>);
    visit.opcode(MEMORY_KIND, NativePredicate::evaluated(kind.is_ok()));
    let kind = kind?;
    let w = memory_width(visit, kind, &toks)?;
    Ok((kind, w))
}

#[inline]
fn memory_kind_decision<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, toks: &[&str],
) -> Result<Kind, &'static str> {
    let kind = if toks.contains(&"atomic") {
        Kind::Atomic
    } else if toks.contains(&"load") {
        Kind::Load
    } else if toks.contains(&"store") {
        Kind::Store
    } else {
        return Err(MEMORY_KIND.refusal);
    };
    crate::decide!(P, evaluation, "vgpr.memory_kind.pass", Ok(kind))
}

#[inline]
fn memory_format_decision<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, last: Option<&str>,
) -> Result<u32, &'static str> {
    let count = match last {
        Some("x") => 1,
        Some("xy") => 2,
        Some("xyz") => 3,
        Some("xyzw") => 4,
        _ => return Err(MEMORY_FORMAT.refusal),
    };
    crate::decide!(P, evaluation, "vgpr.memory_format.pass", Ok(count))
}

#[inline]
fn memory_dwords_decision<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, token: &str,
) -> Result<u32, &'static str> {
    let count = match token {
        "dword" => 1,
        "dwordx2" => 2,
        "dwordx3" => 3,
        "dwordx4" => 4,
        _ => return Err(MEMORY_DWORDS.refusal),
    };
    crate::decide!(P, evaluation, "vgpr.memory_dwords.pass", Ok(count))
}

enum WidthRoute<'a> {
    Atomic(u32),
    Formatted { last: Option<&'a str>, d16: bool },
    Narrow,
    Dwords(&'a str),
}

#[inline]
fn memory_width_decision<'a, P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, (kind, toks): (Kind, &[&'a str]),
) -> Result<WidthRoute<'a>, &'static str> {
    let route = if kind == Kind::Atomic {
        let cmp = toks.contains(&"cmpswap") || toks.contains(&"fcmpswap");
        let x2 = toks.last() == Some(&"x2");
        WidthRoute::Atomic((if cmp { 2 } else { 1 }) * (if x2 { 2 } else { 1 }))
    } else if toks.contains(&"format") {
        WidthRoute::Formatted { last: toks.last().copied(), d16: toks.contains(&"d16") }
    } else if toks.iter().any(|t| matches!(*t, "ubyte" | "sbyte" | "ushort" | "sshort" | "byte" | "short")) {
        WidthRoute::Narrow
    } else if let Some(&token) = toks.iter().find(|t| t.starts_with("dword")) {
        WidthRoute::Dwords(token)
    } else {
        return Err(MEMORY_WIDTH.refusal);
    };
    crate::decide!(P, evaluation, "vgpr.memory_width.pass", Ok(route))
}

#[inline]
fn memory_width(
    visit: &mut impl Observe, kind: Kind, toks: &[&str],
) -> Result<u32, &'static str> {
    let route = visit.decide((kind, toks), memory_width_decision::<Off>, memory_width_decision::<On>);
    let result = match route {
        Ok(WidthRoute::Atomic(count)) => count,
        Ok(WidthRoute::Formatted { last, d16 }) => {
            let count = visit.decide(last, memory_format_decision::<Off>, memory_format_decision::<On>);
            visit.opcode(MEMORY_FORMAT, NativePredicate::evaluated(count.is_ok()));
            let count = count?;
            if d16 { count.div_ceil(2) } else { count }
        }
        Ok(WidthRoute::Narrow) => 1,
        Ok(WidthRoute::Dwords(token)) => {
            let count = visit.decide(token, memory_dwords_decision::<Off>, memory_dwords_decision::<On>);
            visit.opcode(MEMORY_DWORDS, NativePredicate::evaluated(count.is_ok()));
            count?
        }
        Err(reason) => {
            visit.opcode(MEMORY_WIDTH, NativePredicate::evaluated(false));
            return Err(reason);
        }
    };
    visit.opcode(MEMORY_WIDTH, NativePredicate::evaluated(true));
    Ok(result)
}


/// MUBUF / MTBUF (RDNA2 ISA 8.1, 13.6): VADDR holds the index (IDXEN) and the offset (OFFEN), in that order, one VGPR each;
/// VDATA is the first data VGPR; TFE [55] adds the status dword after the last data VGPR (8.2.1 TFE, "DST+1"); with LDS=1
/// (MUBUF [16]) the data goes to LDS and VDATA names M0, not a VGPR (8.1.9).
fn buffer(i: &Inst, name: &str, acc: &mut Acc<impl Observe>) -> Result<(), &'static str> {
    if matches!(name, "buffer_gl0_inv" | "buffer_gl1_inv") {
        return Ok(());
    }
    let (kind, w) = mem_width(name, &mut acc.visit)?;
    let addr_n = u32::from(i.buf_offen()) + u32::from(i.buf_idxen());
    acc.name(u32::from(i.buf_vaddr()), addr_n)?;
    let tfe = bits(i.w1, 23, 1);
    let lds = i.enc == Enc::Mubuf && bits(i.w0, 16, 1) != 0;
    if lds {
        return require(&mut acc.visit, BUFFER_LDS_TFE, tfe, buffer_lds_tfe_decision::<Off>, buffer_lds_tfe_decision::<On>);
    }
    // TFE is defined for fetches only ("a fetch returning a NACK").
    require(&mut acc.visit, BUFFER_STORE_TFE, (tfe, kind), buffer_store_tfe_decision::<Off>, buffer_store_tfe_decision::<On>)?;
    acc.name(u32::from(i.vdst()), w + tfe)
}

/// FLAT / GLOBAL / SCRATCH (RDNA2 ISA 13.8, Table 102): ADDR is a VGPR pair for FLAT, and for GLOBAL when SADDR is NULL (125) or
/// 0x7F; with SADDR set GLOBAL and SCRATCH take one 32-bit offset VGPR; SCRATCH with SADDR off is not sized. DATA is the store
/// or atomic data, VDST the load result or the atomic's return (only with GLC); LDS [13]=1 moves the data to LDS instead of
/// VGPRs.
fn flat(i: &Inst, name: &str, acc: &mut Acc<impl Observe>) -> Result<(), &'static str> {
    let (kind, w) = mem_width(name, &mut acc.visit)?;
    let saddr_off = matches!(i.flat_saddr(), 125 | 127);
    let addr = u32::from(i.flat_addr());
    // GLOBAL_{LOAD,STORE}_DWORD_ADDTID: "No VGPR address is supplied in this instruction" (13.8.2): the address is the SGPR pair
    // plus the thread id times four.
    let addtid = name.ends_with("_addtid");
    match i.enc {
        _ if addtid => {}
        Enc::Flat => acc.name(addr, 2)?,
        Enc::Global => acc.name(addr, if saddr_off { 2 } else { 1 })?,
        _ => {
            require(&mut acc.visit, SCRATCH_SADDR, i.flat_saddr(), scratch_saddr_decision::<Off>, scratch_saddr_decision::<On>)?;
            acc.name(addr, 1)?
        }
    }
    if bits(i.w0, 13, 1) != 0 {
        return Ok(());
    }
    match kind {
        Kind::Load => acc.name(u32::from(i.vdst()), w),
        Kind::Store => acc.name(u32::from(i.flat_data()), w),
        Kind::Atomic => {
            acc.name(u32::from(i.flat_data()), w)?;
            if i.glc() {
                // The returned value is one operand wide: half the data of a compare-swap.
                let ret = if name.contains("cmpswap") { w / 2 } else { w };
                acc.name(u32::from(i.vdst()), ret)?;
            }
            Ok(())
        }
    }
}

// ---- MIMG ----

/// The coordinate dwords of a dimension (RDNA2 ISA 8.2.3 Table 42, 8.2.4 Table 43): 1D 1, 2D 2, 3D 3, cube 3 (x, y, face),
/// 1D array 2, 2D array 3; with no sampler 2D MSAA 3 (x, y, fragid) and 2D MSAA array 4. A sampler op on an MSAA dimension is
/// not sized.
fn mimg_coords(dim: u32, sampler: bool, visit: &mut impl Observe) -> Result<u32, &'static str> {
    require(visit, IMAGE_MSAA, (dim, sampler), image_msaa_decision::<Off>, image_msaa_decision::<On>)?;
    Ok(match dim {
        0 => 1,
        1 | 4 => 2,
        2 | 3 | 5 => 3,
        6 if !sampler => 3,
        7 if !sampler => 4,
        _ => unreachable!("checked MIMG dimension"),
    })
}

enum ImageModifier {
    ExtraWord,
    LevelZero,
    Derivatives,
}

#[inline]
fn image_modifier_decision<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, token: &str,
) -> Result<ImageModifier, &'static str> {
    let modifier = match token {
        "o" | "b" | "c" | "l" | "cl" => ImageModifier::ExtraWord,
        "lz" => ImageModifier::LevelZero,
        "d" => ImageModifier::Derivatives,
        _ => return Err(IMAGE_MODIFIER.refusal),
    };
    crate::decide!(P, evaluation, "vgpr.image_modifier.pass", Ok(modifier))
}

/// MIMG (RDNA2 ISA 8.2, 13.7). Data: DMASK counts the components (a gather returns four elements, image_get_lod two lod values;
/// a D16 op packs two per VGPR; atomics send DMASK-many dwords); TFE [16] adds the status dword after the data (8.2.1). The
/// address: `{offset}{bias}{z-compare}{derivatives}{body}` one dword each (8.2.5), with 2, 4 or 6 derivative dwords for 1D, 2D
/// and 3D; contiguous from VADDR, or named one by one in the NSA form (8.2.2). A16, G16, LWE (no status location in the
/// ISA), the BVH ops, and the forms the ISA gives no table for are refused.
fn mimg(i: &Inst, name: &str, acc: &mut Acc<impl Observe>) -> Result<(), &'static str> {
    require(&mut acc.visit, IMAGE_BVH, name, image_bvh_decision::<Off>, image_bvh_decision::<On>)?;
    require(&mut acc.visit, IMAGE_LWE, i.w0, image_lwe_decision::<Off>, image_lwe_decision::<On>)?;
    require(&mut acc.visit, IMAGE_A16, i, image_a16_decision::<Off>, image_a16_decision::<On>)?;
    let dmask = i.mimg_dmask();
    let n_dmask = dmask.count_ones();
    let d16 = i.mimg_d16();
    let tfe = bits(i.w0, 16, 1);
    let dim = i.mimg_dim();
    let sampler_op = name.starts_with("image_sample") || name.starts_with("image_gather4") || name == "image_get_lod";
    let load = name.starts_with("image_load");
    let store = name.starts_with("image_store");
    let atomic = name.starts_with("image_atomic_");
    let resinfo = name == "image_get_resinfo";
    require(&mut acc.visit, IMAGE_OPCODE, (sampler_op, load, store, atomic, resinfo), image_opcode_decision::<Off>, image_opcode_decision::<On>)?;
    // (data components returned or sent, whether the data is read (store/atomic) or written, whether the op may carry D16)
    let (comps, d16_ok, addr_n): (u32, bool, u32) = if sampler_op {
        let mods = name.strip_prefix("image_sample").or_else(|| name.strip_prefix("image_gather4")).unwrap_or("");
        let mut extra = 0;
        let mut deriv = false;
        for m in mods.split('_').filter(|m| !m.is_empty()) {
            require(&mut acc.visit, IMAGE_CD, m, image_cd_decision::<Off>, image_cd_decision::<On>)?;
            require(&mut acc.visit, IMAGE_G16, m, image_g16_decision::<Off>, image_g16_decision::<On>)?;
            let modifier = acc.visit.decide(m, image_modifier_decision::<Off>, image_modifier_decision::<On>);
            acc.visit.opcode(IMAGE_MODIFIER, NativePredicate::evaluated(modifier.is_ok()));
            match modifier? {
                ImageModifier::ExtraWord => extra += 1,
                ImageModifier::LevelZero => {}
                ImageModifier::Derivatives => deriv = true,
            }
        }
        let coords = mimg_coords(dim, true, &mut acc.visit)?;
        if deriv {
            // 8.2.5 Derivatives: 1D 2 dwords (DX/DH, DX/DV), 2D 4, 3D 6; an array adds only its slice to the body. Cube
            // derivatives are not in the table.
            let extra_dwords = match dim {
                0 | 4 => Some(2),
                1 | 5 => Some(4),
                2 => Some(6),
                _ => None,
            };
            require(&mut acc.visit, IMAGE_DERIVATIVE, extra_dwords, image_derivative_decision::<Off>, image_derivative_decision::<On>)?;
            extra += extra_dwords.unwrap();
        }
        let comps = if name == "image_get_lod" {
            2
        } else if name.starts_with("image_gather4") {
            4
        } else {
            require(&mut acc.visit, SAMPLE_DMASK, n_dmask, sample_dmask_decision::<Off>, sample_dmask_decision::<On>)?;
            n_dmask
        };
        (comps, name != "image_get_lod", coords + extra)
    } else if load || store {
        require(&mut acc.visit, LOAD_STORE_DMASK, n_dmask, load_store_dmask_decision::<Off>, load_store_dmask_decision::<On>)?;
        // 8.2.3 Table 42: load_mip and store_mip add the mip level; the pck forms are not D16 ops (13.7 D16 list).
        let mip = name.contains("_mip");
        let d16_ok = matches!(name, "image_load" | "image_load_mip" | "image_store" | "image_store_mip");
        (n_dmask, d16_ok, mimg_coords(dim, false, &mut acc.visit)? + u32::from(mip))
    } else if atomic {
        require(&mut acc.visit, ATOMIC_DMASK, n_dmask, atomic_dmask_decision::<Off>, atomic_dmask_decision::<On>)?;
        (n_dmask, false, mimg_coords(dim, false, &mut acc.visit)?)
    } else {
        debug_assert!(resinfo);
        require(&mut acc.visit, RESINFO_DMASK, n_dmask, resinfo_dmask_decision::<Off>, resinfo_dmask_decision::<On>)?;
        (n_dmask, false, 1)
    };
    require(&mut acc.visit, IMAGE_D16, (d16, d16_ok), image_d16_decision::<Off>, image_d16_decision::<On>)?;
    let is_load = load || sampler_op || resinfo;
    require(&mut acc.visit, IMAGE_STORE_TFE, (tfe, is_load), image_store_tfe_decision::<Off>, image_store_tfe_decision::<On>)?;
    // Address VGPRs.
    let nsa = bits(i.w0, 1, 2);
    if nsa == 0 {
        acc.name(bits(i.w1, 0, 8), addr_n)?;
    } else {
        require(&mut acc.visit, IMAGE_NSA, (addr_n, nsa), image_nsa_decision::<Off>, image_nsa_decision::<On>)?;
        for k in 0..addr_n {
            acc.name(i.mimg_addr_vgpr(k), 1)?;
        }
    }
    let vgprs = if d16 { comps.div_ceil(2) } else { comps };
    acc.name(u32::from(i.vdst()), vgprs + tfe)
}

/// Run the exact bounded VGPR checks at each decoded instruction. A failed
/// span does not stop its siblings: extent and name bits are irrelevant to
/// the replay report, so the failing span is never written into the scratch
/// accumulator. A refused shape still prevents dependent widths from being
/// inferred. Later instructions have their own independent operand fields.
pub fn what_if_bounded(code: &[Inst], mut visit: impl FnMut(Visit)) {
    for i in code {
        let mut acc = Acc {
            visit: Replay::new(|site, verdict| visit(Visit {
                site,
                operand: Some(u64::from(i.pc)),
                verdict,
            })),
            extent: 0,
            allow_relative: true,
            relative: false,
            named: [0; 4],
        };
        let _ = inst_extent(i, &mut acc);
    }
}

/// Opcode projection runs the same native sizing functions as the extent and
/// source signature callers. Their relative-index policies are independent.
pub(crate) fn observe_opcode(i: &Inst, mut visit: impl FnMut(&'static Site, &'static str, NativePredicate)) {
    for allow_relative in [true, false] {
        let path = if allow_relative { "bounded_extent" } else { "fixed_extent" };
        let mut acc = Acc {
            visit: Replay::new(|site, verdict| {
                if let Verdict::Native(check) = verdict {
                    if allow_relative || site == RELATIVE_EXTENT {
                        visit(site, path, check);
                    }
                }
            }),
            extent: 0,
            allow_relative,
            relative: false,
            named: [0; 4],
        };
        let _ = inst_extent(i, &mut acc);
    }
    if matches!(i.enc, Enc::Vop1 | Enc::Vop2 | Enc::Vopc | Enc::Vop3 | Enc::Vop3p) {
        if let Some(name) = i.base_name() {
            let _ = valu_sig(i, name, &mut Replay::new(|site, verdict| {
                if let Verdict::Native(check) = verdict {
                    if site == RELATIVE_SIG {
                        visit(site, "source_signature", check);
                    }
                }
            }));
        }
    }
}

pub fn what_if_opcodes(code: &[Inst], visit: impl FnMut(Visit)) {
    wave_checks::vgpr_opcodes(code, visit);
}

#[cfg(test)]
mod tests;
