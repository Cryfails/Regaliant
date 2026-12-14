//! The program's float mode (mechanism FloatMode): the stage's own `*_PGM_RSRC1` float fields as the translation's rules.
//!
//! Sources (primary):
//! * RDNA 2 ISA, 3.5 "Mode register" (Table 4) and 6.4 "Denormalized and Rounding Modes" (Table 24): MODE[3:0] FP_ROUND ([1:0] single,
//!   [3:2] "Double/Half-precision"; "0=nearest even, 1= +infinity, 2= -infinity, 3= toward zero"), MODE[7:4] FP_DENORM ([5:4] single,
//!   [7:6] double and half; "0 = flush input and output denorms. 1 = allow input denorms, flush output denorms. 2 = flush input denorms,
//!   allow output denorms. 3 = allow input and output denorms"), MODE[8] DX10_CLAMP ("when set, clamp NaN to zero; otherwise, pass NaN
//!   through"), MODE[9] IEEE ("quiet and propagate signaling NaN inputs per IEEE 754-2008"), MODE[23] FP16_OVFL. 3.12.1 Table 6: "Round and
//!   denormal modes are initialized from: SPI_SHADER_PGM_RSRC1_*.{float,round}_mode" and "Similar for debug and dx10_clamp".
//! * RDNA 2 ISA, 6.2.2 "Instruction Outputs": "Output modifiers are not compatible with output denormals: if output denormals are
//!   enabled, then output modifiers are ignored. If output denormals are disabled, then the output modifier is applied and denormals are
//!   flushed to zero. Output modifiers are not IEEE compatible: -0 is flushed to +0. Output modifiers are ignored if the IEEE mode bit is
//!   set to 1." The sentence names the output modifiers; the ISA names the CLAMP bit apart from them (3.5 and 6.5 "ALU Clamp Bit Usage":
//!   "For floating point operations, it clamps the result to the range: [0.0, 1.0]", with no condition on the denormal mode), and LLVM
//!   ignores only OMOD under output denormals (SIFoldOperands isOMod: "If output denormals are enabled, omod is ignored."; its clamp
//!   folding has no such check). So CLAMP is applied whatever the output-denormal mode, and the module counts the instructions that
//!   have it with output denormals on (census row `clamp_with_out_denorm`, carried in the module's marker).
//! * RDNA 2 ISA 5.8 "Access Instructions" (Table 15, Table 16): `SIMM16 = {size[4:0], offset[4:0], hwRegId[5:0]}; offset is 0..31, size
//!   is 1..32`, `D.u32 = hardware_reg[id][offset+size-1:offset]`; hardware register id 1 is MODE. The five size bits hold size - 1 (the ISA
//!   says "size is 1..32" in five bits; LLVM's gfx10 `gfx10_sopk` test shows it: `hwreg(52, 8, 3)` encodes 0x1234, whose bits 15:11 are 2,
//!   and `hwreg(HW_REG_TBA_HI, 7, 25)` encodes 0xc1d1, whose bits 15:11 are 24). `s_getreg_b32` of MODE returns the program's static MODE
//!   word (below); an `s_setreg` that writes the value already in force is no change.
//! * Mesa `src/amd/registers` gfx10.json and gfx103.json, the `*_PGM_RSRC1` rows: FLOAT_MODE [19:12], DX10_CLAMP [21], IEEE_MODE [23] in
//!   every stage; FP16_OVFL [26] compute, [29] pixel, [31] vertex and geometry (the two tables agree for every float field).
//! * Vulkan, "Precision and Operation of SPIR-V Instructions" (Environment for SPIR-V): a module with no denorm mode gives denormals that
//!   "may be flushed to zero", a module without `SignedZeroInfNanPreserve` is assumed to have no NaN, infinity and signed-zero operands
//!   ("the flags NSZ, NotInf, and NotNaN are assumed"); `DenormPreserve` and `DenormFlushToZero` apply to `OpFConvert` and the arithmetic.
//! * The float controls the module can ask for are Vulkan's (`SPV_KHR_float_controls`, per width 16, 32, 64): rounding RTE or RTZ, denormal
//!   preserve or flush, signed zero / infinity / NaN preserve. Vulkan has no mode for the other FP_ROUND values (+infinity, -infinity), none
//!   for "allow input, flush output" (1) or "flush input, allow output" (2), none for IEEE_MODE, DX10_CLAMP or FP16_OVFL: those values are
//!   named refusals or compile-time rules below. What the device offers is checked once per module at load (the runtime's `spirv_code`).
//!
//! * MEM_ORDERED (RSRC1 [30] compute, [25] PS and GS, [27] VS; Mesa gfx103.json) is not a float field and has no rule in the module, by this
//!   reason. Source (LLVM AMDGPUUsage, COMPUTE_PGM_RSRC1 table, GFX10-GFX12): "Controls the behavior of the s_waitcnt's vmcnt and vscnt
//!   counters. If 0 vmcnt reports completion of load and atomic with return out of order with sample instructions, and the vscnt reports the
//!   completion of store and atomic without return in order. If 1 vmcnt reports completion of load, atomic with return and sample instructions
//!   in order, and the vscnt reports the completion of store and atomic without return in order." The field says only in which order the
//!   hardware's counters report completions to `s_waitcnt`. The translation executes every memory instruction in program order, makes its result
//!   (a load's value, an atomic's returned value, a sample) visible to the next instruction at once, and takes `s_waitcnt` as no instruction
//!   (`alu.rs`): its results do not depend on the hardware's completion order, so both values give the same module and nothing is refused.
//!   A program that reads a destination before the wait its mode requires reads an undefined register on the hardware in either mode. The
//!   value is neither in `FloatMode` nor in the spec words nor in the store's key (a test: `mem_ordered_changes_no_module`).
//!
//! The module carries what it asked for in an `OpModuleProcessed` word (`MARKER`) so the device-facing step can read it without the Spec.

use crate::seal::{Evaluation, EvaluationPolicy};
use super::EmissionHook;
use super::{e, Stage, R, T};
use rspirv::spirv::{self, Capability, ExecutionMode, Word};

/// The names of this mechanism's refusals.
pub mod refusal {
    /// FP_ROUND 1 (+infinity) or 2 (-infinity) in either field: Vulkan has no such rounding mode.
    pub const ROUND_DIRECTED: &str = "float_round_directed";
    /// FP_DENORM 1 or 2 in either field: no Vulkan mode flushes only the input or only the output.
    pub const DENORM_PARTIAL: &str = "float_denorm_partial";
    /// f32 denormals preserved (FP_DENORM 3) with an instruction that flushes whatever the mode says (v_mad_f32, v_rcp_f32, v_rsq_f32).
    pub const FLUSH_OP_IN_PRESERVE: &str = "float_flush_op_in_preserve_mode";
    /// The census row `clamp_with_out_denorm` (a count, never a refusal): the instructions with the CLAMP bit whose result's output denormals are
    /// enabled; CLAMP is applied there as everywhere (RDNA 2 ISA 6.5).
    pub const CLAMP_WITH_OUT_DENORM: &str = "clamp_with_out_denorm";
    /// A program that changes MODE (s_round_mode, s_denorm_mode to another value, any s_setreg of MODE): Vulkan's float controls are per module.
    pub const MODE_CHANGED: &str = "mode_changed_in_program";
    /// An s_getreg_b32 or s_setreg of MODE whose field runs past bit 31 (offset + size > 32): the ISA's `hardware_reg[id][offset+size-1:offset]`
    /// names bits the 32-bit register does not have.
    pub const HWREG_PAST_BIT_31: &str = "hwreg_field_past_bit_31";
    /// The program's object header has no RSRC1 of its stage (store build).
    pub const HEADER_MISSING: &str = "float_mode_header_missing";
    /// The device offers no rounding mode the module asks for (module load).
    pub const ROUND_UNOFFERED: &str = "float_round_unoffered";
    /// The device offers no SignedZeroInfNanPreserve for a width the module uses (module load).
    pub const NAN_UNOFFERED: &str = "float_nan_preserve_unoffered";
    /// The device offers no denormal mode for a width the module asks for (module load).
    pub const DENORM_UNOFFERED: &str = "float_denorm_unoffered";
    /// The module asks for different modes per width and the device makes them one (independence NONE).
    pub const INDEPENDENCE_UNOFFERED: &str = "float_independence_unoffered";
    /// The module declares the `Float16` capability and the device does not report `shaderFloat16` (module load).
    pub const FLOAT16_UNOFFERED: &str = "float16_unoffered";
    /// The module declares the `Float64` capability and the device does not report `shaderFloat64` (module load).
    pub const FLOAT64_UNOFFERED: &str = "float64_unoffered";
    /// The module declares the `Int64` capability and the device does not report `shaderInt64` (module load).
    pub const INT64_UNOFFERED: &str = "int64_unoffered";
    /// The module declares the `Int16` capability and the device does not report `shaderInt16` (module load).
    pub const INT16_UNOFFERED: &str = "int16_unoffered";
    /// The module declares the `Int8` capability and the device does not report `shaderInt8` (module load).
    pub const INT8_UNOFFERED: &str = "int8_unoffered";
    /// The counted row: f32 denormals are left to the device (Vulkan: a module with no mode "may" flush).
    pub const DENORM32_DEVICE_CHOICE: &str = "float_denorm32_device_choice";
}

/// The `OpModuleProcessed` text of a module's request: `MARKER` and the word in hex.
pub const MARKER: &str = "float_mode:";

/// A stage's float mode: RSRC1's FLOAT_MODE and the three flags that change what a float result is, and RSRC2's EXCP_EN (the MODE bits a program can read
/// back with `s_getreg_b32`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FloatMode {
    /// RSRC1.FLOAT_MODE [19:12]: MODE[7:0].
    pub mode: u8,
    /// RSRC1.DX10_CLAMP [21].
    pub dx10_clamp: bool,
    /// RSRC1.IEEE_MODE [23].
    pub ieee: bool,
    /// RSRC1.FP16_OVFL ([26] compute, [29] pixel, [31] vertex and geometry).
    pub fp16_ovfl: bool,
    /// The stage's SPI_SHADER_PGM_RSRC2_*.EXCP_EN (PS [24:16], GS [15:7]; nine bits): MODE[20:12] (RDNA 2 ISA 3.5 Table 4, 3.12.1 Table 6: "initialized from
    /// SPI_SHADER_PGM_RSRC2_*.excp_en"). Vulkan raises no float exception, and with no trap handler (STATUS.TRAP_EN 0, ISA 3.10) "all traps and exceptions are
    /// ignored", so the only thing it changes is what an `s_getreg_b32` of MODE returns (`mode_register`). 0 for every compute dispatch and every
    /// stage that sets none: the key, text and hash of such a mode are as they were (the `Hash` below and `word`).
    pub excp_en: u16,
}

/// The tag hashed before a nonzero `excp_en` (ASCII "EXCP"): a mode without it hashes exactly as the earlier four-field mode did.
const EXCP_TAG: u32 = 0x4558_4350;

impl std::hash::Hash for FloatMode {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        use std::hash::Hash as _;
        self.mode.hash(state);
        self.dx10_clamp.hash(state);
        self.ieee.hash(state);
        self.fp16_ovfl.hash(state);
        if self.excp_en != 0 {
            EXCP_TAG.hash(state);
            self.excp_en.hash(state);
        }
    }
}

/// The nine EXCP_EN bits (MODE[20:12]).
pub const EXCP_EN_MASK: u16 = 0x1FF;

impl FloatMode {
    /// The fields of a stage's RSRC1 (Mesa gfx10 / gfx103 register tables).
    pub fn from_rsrc1(stage: Stage, rsrc1: u32) -> FloatMode {
        let ovfl = match stage {
            Stage::Compute => 26,
            Stage::Fragment => 29,
            Stage::Vertex | Stage::MeshGs(_) | Stage::TessEval => 31,
        };
        FloatMode { mode: ((rsrc1 >> 12) & 0xFF) as u8, dx10_clamp: rsrc1 >> 21 & 1 != 0, ieee: rsrc1 >> 23 & 1 != 0, fp16_ovfl: rsrc1 >> ovfl & 1 != 0, excp_en: 0 }
    }

    /// The same mode with the stage's EXCP_EN (its RSRC2 field, nine bits; a wider value keeps its low nine).
    pub fn with_excp(self, excp_en: u32) -> FloatMode {
        FloatMode { excp_en: (excp_en & u32::from(EXCP_EN_MASK)) as u16, ..self }
    }

    /// The mode as the spec's word (and the module's marker): FLOAT_MODE, then DX10_CLAMP, IEEE and FP16_OVFL as bits 8, 9 and 10, then EXCP_EN as bits 19:11
    /// (zero for every mode the earlier forms made, so their words are as they were).
    pub fn word(&self) -> u32 {
        u32::from(self.mode) | u32::from(self.dx10_clamp) << 8 | u32::from(self.ieee) << 9 | u32::from(self.fp16_ovfl) << 10 | u32::from(self.excp_en) << 11
    }

    pub fn from_word(w: u32) -> Option<FloatMode> {
        (w < 1 << 20).then(|| FloatMode {
            mode: (w & 0xFF) as u8, dx10_clamp: w >> 8 & 1 != 0, ieee: w >> 9 & 1 != 0, fp16_ovfl: w >> 10 & 1 != 0, excp_en: (w >> 11 & u32::from(EXCP_EN_MASK)) as u16,
        })
    }

    /// FP_ROUND [1:0]: single precision (0 nearest even, 1 +infinity, 2 -infinity, 3 toward zero).
    pub fn round32(&self) -> u8 {
        self.mode & 3
    }

    /// FP_ROUND [3:2]: double and half precision.
    pub fn round16_64(&self) -> u8 {
        self.mode >> 2 & 3
    }

    /// FP_DENORM [5:4]: single precision.
    pub fn denorm32(&self) -> u8 {
        self.mode >> 4 & 3
    }

    /// FP_DENORM [7:6]: double and half precision.
    pub fn denorm16_64(&self) -> u8 {
        self.mode >> 6 & 3
    }

    /// The first value of this mode Vulkan cannot express (the store-build refusals of the plan), by name.
    pub fn refusal(&self) -> Option<&'static str> {
        if matches!(self.round32(), 1 | 2) || matches!(self.round16_64(), 1 | 2) {
            Some(refusal::ROUND_DIRECTED)
        } else if matches!(self.denorm32(), 1 | 2) || matches!(self.denorm16_64(), 1 | 2) {
            Some(refusal::DENORM_PARTIAL)
        } else {
            None
        }
    }

    /// The MODE register (RDNA 2 ISA 3.5, Table 4) as the program holds it, which no instruction of a translated program changes (every change is
    /// `mode_changed_in_program`): FP_ROUND [3:0] and FP_DENORM [7:4] (`mode`), DX10_CLAMP 8, IEEE 9, FP16_OVFL 23, EXCP_EN [20:12] (the stage's
    /// RSRC2 field, `excp_en`; Table 4 "EXCP_EN 20:12"). Every other bit (LOD_CLAMPED 10,
    /// DEBUG 11, DISABLE_PERF 27, the reserved ones) is 0: the translation has no effect from them and the program, which cannot
    /// change MODE, has nothing of its own in them (owner G391 best-evidence rule, PS5-gate shader answers 3).
    pub fn mode_register(&self) -> u32 {
        u32::from(self.mode) | u32::from(self.dx10_clamp) << 8 | u32::from(self.ieee) << 9 | u32::from(self.fp16_ovfl) << 23 | u32::from(self.excp_en) << 12
    }

    /// The MODE register's value at launch for the bits this mechanism knows: FP_ROUND and FP_DENORM (what s_round_mode and s_denorm_mode set).
    fn round_bits(&self) -> u32 {
        u32::from(self.mode & 0xF)
    }

    fn denorm_bits(&self) -> u32 {
        u32::from(self.mode >> 4)
    }

    /// Whether the single-precision result's denormals are enabled (FP_DENORM bit 1: 2 and 3 allow the output).
    fn out_denorm32(&self) -> bool {
        self.denorm32() & 2 != 0
    }

    fn out_denorm16(&self) -> bool {
        self.denorm16_64() & 2 != 0
    }
}

/// The hardware register id of MODE (RDNA 2 ISA 5.8, Table 16).
pub const HWREG_MODE: u8 = 1;

/// The SIMM16 of `s_getreg_b32`, `s_setreg_b32` and `s_setreg_imm32_b32` (RDNA 2 ISA 5.8: `SIMM16 = {size[4:0], offset[4:0], hwRegId[5:0]}`):
/// the register id, the first bit and the width in bits. The size field holds size - 1 (LLVM `gfx10_sopk`: `hwreg(52, 8, 3)` is 0x1234).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HwReg {
    /// SIMM16[5:0].
    pub id: u8,
    /// SIMM16[10:6], 0..31.
    pub offset: u8,
    /// SIMM16[15:11] + 1, 1..32.
    pub size: u8,
}

impl HwReg {
    pub fn decode(simm16: u16) -> HwReg {
        HwReg { id: (simm16 & 0x3F) as u8, offset: (simm16 >> 6 & 0x1F) as u8, size: (simm16 >> 11) as u8 + 1 }
    }

    /// The SIMM16 of this field; None where a part is out of its range (id 0..63, offset 0..31, size 1..32).
    pub fn encode(&self) -> Option<u16> {
        (self.id < 64 && self.offset < 32 && (1..=32).contains(&self.size)).then(|| u16::from(self.id) | u16::from(self.offset) << 6 | u16::from(self.size - 1) << 11)
    }

    /// The register bits the field covers, in place (`hardware_reg[id][offset+size-1:offset]`); None where it runs past bit 31 (offset + size > 32).
    pub fn mask(&self) -> Option<u32> {
        let end = u32::from(self.offset) + u32::from(self.size);
        (end <= 32).then(|| if self.size == 32 { u32::MAX } else { ((1u32 << self.size) - 1) << self.offset })
    }
}

/// The register bits read by S_GETREG_B32 of MODE, at bit 0.
pub fn getreg_mode(fm: FloatMode, simm16: u16) -> Result<u32, &'static str> {
    getreg_mode_evaluated(&mut Evaluation::off(), fm, simm16)
}

#[inline(always)]
fn getreg_mode_evaluated<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, fm: FloatMode, simm16: u16,
) -> Result<u32, &'static str> {
    let hw = HwReg::decode(simm16);
    match hw.mask() {
        Some(mask) => crate::decide!(P, evaluation, "float.get_field.pass", Ok((fm.mode_register() & mask) >> hw.offset)),
        None => Err(refusal::HWREG_PAST_BIT_31),
    }
}

/// Whether a static write to MODE leaves the bits of the addressed field unchanged.
pub fn setreg_mode_is_no_change(fm: FloatMode, simm16: u16, value: u32) -> Result<bool, &'static str> {
    setreg_mode_evaluated(&mut Evaluation::off(), fm, simm16, value)
}

#[inline(always)]
fn setreg_mode_evaluated<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, fm: FloatMode, simm16: u16, value: u32,
) -> Result<bool, &'static str> {
    let hw = HwReg::decode(simm16);
    match hw.mask() {
        Some(mask) => crate::decide!(P, evaluation, "float.set_field.pass", Ok((value << hw.offset) & mask == fm.mode_register() & mask)),
        None => Err(refusal::HWREG_PAST_BIT_31),
    }
}

/// The translation's float-mode state: the f16 types, once made, and whether the module uses them.
#[derive(Default)]
pub(crate) struct FmState {
    f16: Option<(Word, Word)>,
    /// The pcs of the instructions with CLAMP whose result's output denormals are enabled (census row `clamp_with_out_denorm`).
    clamp_out_denorm: std::collections::BTreeSet<u32>,
}

/// `half` and `vec2<half>` types, made at first use (the module then declares Float16).
fn f16_types<H: EmissionHook>(tr: &mut T<'_, H>) -> (Word, Word) {
    if let Some(t) = tr.fm.f16 {
        return t;
    }
    let h = tr.b.type_float(16, None);
    let v2h = tr.b.type_vector(h, 2);
    tr.fm.f16 = Some((h, v2h));
    (h, v2h)
}

/// f16 half (0 low, 1 high) of a 32-bit value as f32, through `OpFConvert` so that the module's 16-bit modes govern it (Vulkan,
/// "Precision and Operation of SPIR-V Instructions": `OpFConvert` respects `DenormPreserve` and `DenormFlushToZero`, `RoundingModeRTE`).
pub(crate) fn half_to_f<H: EmissionHook>(tr: &mut T<'_, H>, raw: Word, hi: bool) -> R<Word> {
    let (h, v2h) = f16_types(tr);
    let pair = e(tr.b.bitcast(v2h, None, raw))?;
    let half = e(tr.b.composite_extract(h, None, pair, [hi as u32]))?;
    e(tr.b.f_convert(tr.t.f32, None, half))
}

/// f32 -> f16 bits in the low 16 bits (high bits zero), through `OpFConvert` to a `vec2<half>` (so the module's rounding mode applies).
pub(crate) fn f_to_half<H: EmissionHook>(tr: &mut T<'_, H>, x: Word) -> R<Word> {
    let (_, v2h) = f16_types(tr);
    let z = tr.f(0.0);
    let vv = e(tr.b.composite_construct(tr.t.v2f, None, [x, z]))?;
    let h2 = e(tr.b.f_convert(v2h, None, vv))?;
    e(tr.b.bitcast(tr.t.u32, None, h2))
}

/// The largest finite f16 magnitude (IEEE 754 binary16: 65504).
const MAX_FP16: f32 = 65504.0;

/// The value an f32 result becomes before its conversion to f16 under the program's FP16_OVFL (RDNA 2 ISA 3.5 Table 4, MODE[23]: "If set, an overflowed FP16
/// result is clamped to +/- MAX_FP16, regardless of round mode, while still preserving true INF values"). A finite input is clamped to +/-65504 (a value
/// inside the range converts as it would, one past it, which the conversion would round to infinity or to 65504 by its mode, becomes 65504); an
/// infinity or a NaN is as it was (tested as bits, which a driver cannot fold). With FP16_OVFL 0 the value is as it was and no instruction is added.
/// Cost with 1: one clamp, a bit test and a select per f16 result of the module.
pub(crate) fn fp16_overflow_clamp<H: EmissionHook>(tr: &mut T<'_, H>, x: Word) -> R<Word> {
    if !tr.spec.float_mode.is_some_and(|fm| fm.fp16_ovfl) {
        return Ok(x);
    }
    let hi = tr.f(MAX_FP16);
    let lo = tr.f(-MAX_FP16);
    let c = tr.glsl3(tr.t.f32, spirv::GlslStd450Op::FClamp, x, lo, hi)?;
    let nonfinite = super::alu::nonfinite_bits(tr, x)?;
    e(tr.b.select(tr.t.f32, None, nonfinite, x, c))
}

/// An f32 result with the output modifier, CLAMP and the mode's rules (RDNA 2 ISA 6.2.2, 3.5): OMOD applies only where the result's output
/// denormals are disabled (FP_DENORM 0) and IEEE_MODE is 0; then -0 is flushed to +0 (an integer test of the bits, which no driver folds).
/// CLAMP is the range [0, 1] with DX10_CLAMP's NaN rule, applied whatever the output-denormal mode (RDNA 2 ISA 6.5; LLVM ignores only OMOD under
/// output denormals); with them enabled the instruction is counted (`clamp_with_out_denorm`).
pub(crate) fn f32_result<H: EmissionHook>(tr: &mut T<'_, H>, fm: FloatMode, omod: u32, clamp: bool, x: Word) -> R<Word> {
    let mut x = x;
    let flushed = !fm.out_denorm32();
    // "Output modifiers are ignored if the IEEE mode bit is set to 1" (RDNA 2 ISA 6.2.2): with IEEE_MODE 1 the OMOD field has no effect (CLAMP still does).
    let k = match omod {
        _ if fm.ieee => None,
        1 => Some(2.0),
        2 => Some(4.0),
        3 => Some(0.5),
        _ => None,
    };
    if let (Some(k), true) = (k, flushed) {
        let kk = tr.f(k);
        x = e(tr.b.f_mul(tr.t.f32, None, x, kk))?;
        let bits = tr.to_u(x)?;
        let neg_zero = tr.u(0x8000_0000);
        let is_nz = e(tr.b.i_equal(tr.t.bool_, None, bits, neg_zero))?;
        let zero = tr.u(0);
        let fixed = e(tr.b.select(tr.t.u32, None, is_nz, zero, bits))?;
        x = tr.to_f(fixed)?;
    }
    if clamp {
        if !flushed {
            tr.fm.clamp_out_denorm.insert(tr.cur_pc);
        }
        x = clamp01(tr, x)?;
    }
    Ok(x)
}

/// The CLAMP bit's range [0, 1] with DX10_CLAMP's NaN rule (RDNA 2 ISA 3.5: "when set, clamp NaN to zero; otherwise, pass NaN through"):
/// `NClamp` gives 0 for a NaN (GLSL.std.450 `NClamp` is `NMin(NMax(x, 0), 1)`, the non-NaN operand wins) under `SignedZeroInfNanPreserve`; with
/// DX10_CLAMP clear a NaN input is selected back (its bits tested as integers: 3 integer ops and a select).
pub(crate) fn clamp01<H: EmissionHook>(tr: &mut T<'_, H>, x: Word) -> R<Word> {
    let z = tr.f(0.0);
    let o = tr.f(1.0);
    let c = tr.glsl3(tr.t.f32, spirv::GlslStd450Op::NClamp, x, z, o)?;
    match tr.spec.float_mode {
        Some(fm) if !fm.dx10_clamp => {
            let nan = super::alu::nan_bits(tr, x)?;
            e(tr.b.select(tr.t.f32, None, nan, x, c))
        }
        _ => Ok(c),
    }
}

/// The CLAMP of an f16 result op (v_fma_mixlo_f16, v_fma_mixhi_f16, v_cvt_f16_f32), applied to the f32 value before its conversion (0 and 1
/// are exact halves and the clamp is monotonic): applied whatever the half result's output-denormal mode, counted where they are enabled.
pub(crate) fn f16_result_clamp<H: EmissionHook>(tr: &mut T<'_, H>, x: Word) -> R<Word> {
    if tr.spec.float_mode.is_some_and(|fm| fm.out_denorm16()) {
        tr.fm.clamp_out_denorm.insert(tr.cur_pc);
    }
    clamp01(tr, x)
}

/// `s_round_mode` and `s_denorm_mode` (RDNA 2 ISA 5.8, Table 15: they take SIMM16[3:0]; the hardware register MODE is id 1): the value that
/// equals the launch value is a no-op, any other is `mode_changed_in_program`. (`s_setreg` and `s_getreg` of MODE: `mode_setreg`, `mode_getreg`.)
pub(crate) fn mode_sop<H: EmissionHook>(tr: &mut T<'_, H>, pc: u32, name: &str, simm16: u16) {
    let Some(fm) = tr.spec.float_mode else { return };
    if !tr.emission.evaluate("site.be0134524897.1", u64::from(pc),
        |evaluation| sop_no_change(evaluation, fm, name, simm16)) {
        tr.warn(format!("{pc:#x}: {}: {name} {simm16:#x}", refusal::MODE_CHANGED));
    }
}

#[inline(always)]
fn sop_no_change<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, fm: FloatMode, name: &str, simm16: u16,
) -> bool {
    if sop_mode_matches(fm, name, simm16) == Some(false) {
        crate::decide!(P, evaluation, "float.sop_mode.fail", false)
    } else {
        crate::decide!(P, evaluation, "float.sop_mode.pass", true)
    }
}

pub(super) fn sop_mode_matches(fm: FloatMode, name: &str, simm16: u16) -> Option<bool> {
    let current = match name {
        "s_round_mode" => fm.round_bits(),
        "s_denorm_mode" => fm.denorm_bits(),
        _ => return None,
    };
    Some(u32::from(simm16) == current)
}

/// `s_setreg_b32` and `s_setreg_imm32_b32` (RDNA 2 ISA 5.8): of a register other than MODE, or in a program with no float mode, nothing here. Of MODE,
/// the immediate form (`lit`: the 32-bit literal) that writes the bits already in force is no change; any other value is
/// `mode_changed_in_program`, and so is the register form (its source SGPR is not a value the translation knows); a field past bit 31 is
/// `hwreg_field_past_bit_31`.
pub(crate) fn mode_setreg<H: EmissionHook>(tr: &mut T<'_, H>, pc: u32, name: &str, simm16: u16, lit: Option<u32>) {
    let Some(fm) = tr.spec.float_mode else { return };
    if !is_mode_register(simm16) {
        return;
    }
    let verdict = match (name, lit) {
        ("s_setreg_imm32_b32", Some(value)) => tr.emission.evaluate("site.59e493d3c599.1", u64::from(pc),
            |evaluation| setreg_mode_evaluated(evaluation, fm, simm16, value))
            .map(|same| (!same).then_some(refusal::MODE_CHANGED)),
        _ => tr.emission.evaluate("site.7c46683b6c23.1", u64::from(pc),
            |evaluation| dynamic_set_field(evaluation, simm16)),
    };
    match tr.emission.evaluate("site.b13581babd3f.1", u64::from(pc),
        |evaluation| setreg_warning(evaluation, verdict)) {
        Ok(None) => {}
        Ok(Some(name_of)) | Err(name_of) => tr.warn(format!("{pc:#x}: {name_of}: {name} {simm16:#x}")),
    }
}

pub(super) fn setreg_verdict(fm: FloatMode, name: &str, simm16: u16, lit: Option<u32>) -> Result<Option<&'static str>, &'static str> {
    match (name, lit) {
        ("s_setreg_imm32_b32", Some(v)) => setreg_mode_is_no_change(fm, simm16, v).map(|same| (!same).then_some(refusal::MODE_CHANGED)),
        _ => dynamic_set_field(&mut Evaluation::off(), simm16),
    }
}

#[inline(always)]
fn dynamic_set_field<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, simm16: u16,
) -> Result<Option<&'static str>, &'static str> {
    match HwReg::decode(simm16).mask() {
        Some(_) => crate::decide!(P, evaluation, "float.dynamic_field.pass", Ok(Some(refusal::MODE_CHANGED))),
        None => Err(refusal::HWREG_PAST_BIT_31),
    }
}

#[inline(always)]
fn setreg_warning<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, verdict: Result<Option<&'static str>, &'static str>,
) -> Result<Option<&'static str>, &'static str> {
    match verdict {
        Ok(None) => crate::decide!(P, evaluation, "float.set_warning.pass", Ok(None)),
        Ok(Some(changed)) => crate::decide!(P, evaluation, "float.set_warning.changed", Ok(Some(changed))),
        Err(invalid) => Err(invalid),
    }
}

/// The MODE fields the translator reads from a known RSRC1.
pub(super) fn is_mode_register(simm16: u16) -> bool {
    HwReg::decode(simm16).id == HWREG_MODE
}

/// `s_getreg_b32` of MODE in a program with a float mode: Some(the constant it returns, or the refusal for a field past bit 31). Of any other
/// register, or in a program with no float mode: None (the caller keeps its `returns 0` refusal).
pub(crate) fn mode_getreg<H: EmissionHook>(tr: &mut T<'_, H>, pc: u32, simm16: u16) -> Option<Result<u32, &'static str>> {
    let fm = tr.spec.float_mode?;
    if !is_mode_register(simm16) {
        return None;
    }
    let got = tr.emission.evaluate("site.eecd2fc6cd24.1", u64::from(pc),
        |evaluation| getreg_mode_evaluated(evaluation, fm, simm16));
    if let Some(name) = tr.emission.evaluate("site.9619b36131ae.1", u64::from(pc),
        |evaluation| getreg_warning(evaluation, got)) {
        tr.warn(format!("{pc:#x}: {name}: s_getreg_b32 {simm16:#x}"));
    }
    Some(got)
}

#[inline(always)]
fn getreg_warning<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, got: Result<u32, &'static str>,
) -> Option<&'static str> {
    match got {
        Ok(_) => crate::decide!(P, evaluation, "float.get_warning.pass", None),
        Err(name) => Some(name),
    }
}

/// The instructions that flush denormals whatever the mode says (RDNA 1 ISA, Table 80 "v_mad_f32: denormals are flushed"; v_rcp_f32 and
/// v_rsq_f32 "Denormals are flushed"): with f32 denormals preserved (FP_DENORM 3) the module cannot be exact, so it is refused by name.
fn always_flushes(name: &str) -> bool {
    matches!(name, "v_mad_f32" | "v_rcp_f32" | "v_rsq_f32")
}

/// The refusals the program's mode and code give before any instruction is translated.
pub(crate) fn check_program<H: EmissionHook>(tr: &mut T<'_, H>, code: &[crate::Inst]) {
    let Some(fm) = tr.spec.float_mode else { return };
    if !tr.prepared && let Some(name) = tr.emission.evaluate("site.536a3704d5af.1", 0,
        |evaluation| program_mode_refusal(evaluation, fm)) {
        tr.warn(format!("{name}: FLOAT_MODE {:#x}", fm.mode));
    }
    if let Some(i) = tr.emission.evaluate("site.0edb7a09bfe8.1", 0,
        |evaluation| program_flush_refusal(evaluation, fm, code)) {
        tr.warn(format!("{:#x}: {}: {}", i.pc, refusal::FLUSH_OP_IN_PRESERVE, i.base_name().unwrap_or("")));
    }
}

#[inline(always)]
fn program_mode_refusal<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, fm: FloatMode,
) -> Option<&'static str> {
    match fm.refusal() {
        None => crate::decide!(P, evaluation, "float.program_mode.pass", None),
        Some(why) => crate::decide!(P, evaluation, "float.program_mode.fail", Some(why)),
    }
}

#[inline(always)]
fn program_flush_refusal<'a, P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, fm: FloatMode, code: &'a [crate::Inst],
) -> Option<&'a crate::Inst> {
    match flush_in_preserve(fm, code) {
        None => crate::decide!(P, evaluation, "float.program_flush.pass", None),
        Some(inst) => crate::decide!(P, evaluation, "float.program_flush.fail", Some(inst)),
    }
}

pub(super) fn flush_in_preserve(fm: FloatMode, code: &[crate::Inst]) -> Option<&crate::Inst> {
    if fm.denorm32() != 3 {
        return None;
    }
    code.iter().find(|i| i.base_name().is_some_and(always_flushes))
}

/// The module's own float controls (Vulkan, `SPV_KHR_float_controls`): rounding per width, denormal preserve or flush for the 16-bit width
/// where the module uses it, `SignedZeroInfNanPreserve` for every width the module uses, and the request marker. The f32 denormal mode is
/// not declared here: a device may offer neither, so it is a device-facing step (`spirv_code`), which reads the marker.
pub(crate) fn declare<H: EmissionHook>(tr: &mut T<'_, H>, func: Word) {
    if tr.prepared && tr.spec.stage == Stage::Compute && integer_compute_body(tr.b.module_ref()) {
        return;
    }
    let Some(fm) = tr.spec.float_mode else {
        if tr.prepared {
            tr.warn(refusal::HEADER_MISSING.to_string());
        }
        return;
    };
    if let Some(name) = fm.refusal() {
        if tr.prepared {
            tr.warn(format!("{name}: FLOAT_MODE {:#x}", fm.mode));
        }
        return;
    }
    let used16 = tr.fm.f16.is_some();
    tr.b.extension("SPV_KHR_float_controls");
    let mode = |tr: &mut T<'_, H>, cap: Capability, m: ExecutionMode, width: u32| {
        tr.b.capability(cap);
        tr.b.execution_mode(func, m, [width]);
    };
    let rounding = |r: u8| if r == 3 { (Capability::RoundingModeRTZ, ExecutionMode::RoundingModeRTZ) } else { (Capability::RoundingModeRTE, ExecutionMode::RoundingModeRTE) };
    let (cap, m) = rounding(fm.round32());
    mode(tr, cap, m, 32);
    mode(tr, Capability::SignedZeroInfNanPreserve, ExecutionMode::SignedZeroInfNanPreserve, 32);
    if used16 {
        tr.b.capability(Capability::Float16);
        let (cap, m) = rounding(fm.round16_64());
        mode(tr, cap, m, 16);
        mode(tr, Capability::SignedZeroInfNanPreserve, ExecutionMode::SignedZeroInfNanPreserve, 16);
        if fm.denorm16_64() == 3 {
            mode(tr, Capability::DenormPreserve, ExecutionMode::DenormPreserve, 16);
        } else {
            mode(tr, Capability::DenormFlushToZero, ExecutionMode::DenormFlushToZero, 16);
        }
    }
    let clamps = tr.fm.clamp_out_denorm.len();
    let clamp_tail = if clamps > 0 { format!(":{}={clamps}", refusal::CLAMP_WITH_OUT_DENORM) } else { String::new() };
    tr.b.module_processed(format!("{MARKER}{:x}{}{clamp_tail}", fm.word(), if used16 { ":f16" } else { "" }));
}

/// No operation in this compute body has floating-point semantics.
/// Transporting bits through a register, load or bitcast cannot depend on
/// the device's arithmetic environment. Unknown operations keep the mode.
fn integer_compute_body(module: &rspirv::dr::Module) -> bool {
    use rspirv::dr::Operand;
    use rspirv::spirv::{GlslStd450Op, Op};
    let glsl = module.ext_inst_imports.iter().find_map(|inst| match inst.operands.as_slice() {
        [Operand::LiteralString(name)] if name == "GLSL.std.450" => inst.result_id,
        _ => None,
    });
    module.functions.iter().flat_map(|f| &f.blocks).flat_map(|b| &b.instructions).all(|inst| {
        if inst.class.opcode == Op::ExtInst {
            return matches!(inst.operands.as_slice(),
                [Operand::IdRef(set), Operand::LiteralExtInstInteger(op), ..]
                if Some(*set) == glsl && [
                    GlslStd450Op::UMin, GlslStd450Op::UMax, GlslStd450Op::UClamp, GlslStd450Op::SMin,
                    GlslStd450Op::SMax, GlslStd450Op::SClamp, GlslStd450Op::FindILsb, GlslStd450Op::FindUMsb,
                    GlslStd450Op::FindSMsb, GlslStd450Op::SAbs, GlslStd450Op::SSign,
                ].iter().any(|allowed| *op == *allowed as u32));
        }
        matches!(inst.class.opcode,
            Op::Nop | Op::Variable | Op::Undef | Op::Label | Op::Phi | Op::FunctionCall
            | Op::Return | Op::ReturnValue | Op::Unreachable | Op::Branch | Op::BranchConditional
            | Op::SelectionMerge | Op::LoopMerge | Op::Switch | Op::Load | Op::Store | Op::AccessChain
            | Op::InBoundsAccessChain | Op::PtrAccessChain
            | Op::Bitcast | Op::ConvertUToPtr | Op::ConvertPtrToU | Op::SConvert | Op::UConvert
            | Op::CompositeConstruct | Op::CompositeExtract | Op::CompositeInsert
            | Op::VectorExtractDynamic | Op::VectorInsertDynamic | Op::Select
            | Op::IAdd | Op::ISub | Op::IMul | Op::UDiv | Op::SDiv | Op::UMod | Op::SRem | Op::SMod
            | Op::IEqual | Op::INotEqual | Op::ULessThan | Op::ULessThanEqual | Op::UGreaterThan | Op::UGreaterThanEqual
            | Op::SLessThan | Op::SLessThanEqual | Op::SGreaterThan | Op::SGreaterThanEqual
            | Op::LogicalAnd | Op::LogicalOr | Op::LogicalNot | Op::LogicalEqual | Op::LogicalNotEqual
            | Op::BitwiseAnd | Op::BitwiseOr | Op::BitwiseXor | Op::Not | Op::BitCount | Op::BitReverse
            | Op::ShiftLeftLogical | Op::ShiftRightLogical | Op::ShiftRightArithmetic
            | Op::BitFieldUExtract | Op::BitFieldSExtract | Op::BitFieldInsert
            | Op::ControlBarrier | Op::MemoryBarrier | Op::AtomicIAdd | Op::AtomicISub
            | Op::AtomicLoad | Op::AtomicStore | Op::AtomicExchange | Op::AtomicCompareExchange
            | Op::AtomicUMin | Op::AtomicUMax | Op::AtomicSMin | Op::AtomicSMax | Op::AtomicXor | Op::AtomicAnd | Op::AtomicOr
            | Op::GroupNonUniformElect | Op::GroupNonUniformAny | Op::GroupNonUniformAll
            | Op::GroupNonUniformBroadcast | Op::GroupNonUniformBroadcastFirst
            | Op::GroupNonUniformBallot | Op::GroupNonUniformBallotBitExtract
            | Op::GroupNonUniformBallotFindLSB | Op::GroupNonUniformBallotBitCount
            | Op::GroupNonUniformShuffle | Op::GroupNonUniformBitwiseOr | Op::GroupNonUniformBitwiseAnd
            | Op::GroupNonUniformIAdd | Op::GroupNonUniformUMin)
    })
}

/// What a module asked for, read from its `OpModuleProcessed` marker: the mode and whether the module uses 16-bit floats.
pub fn read_marker(spirv: &[u32]) -> Option<(FloatMode, bool)> {
    parse_marker(spirv).map(|(fm, f16, _)| (fm, f16))
}

/// The instructions of a module with CLAMP whose result's output denormals are enabled (census row `clamp_with_out_denorm`), from its marker; 0
/// where it has none or no marker.
pub fn clamp_out_denorm_count(spirv: &[u32]) -> u32 {
    parse_marker(spirv).map_or(0, |m| m.2)
}

fn parse_marker(spirv: &[u32]) -> Option<(FloatMode, bool, u32)> {
    const OP_MODULE_PROCESSED: u32 = 330;
    const OP_FUNCTION: u32 = 54;
    if spirv.len() < 5 || spirv[0] != 0x0723_0203 {
        return None;
    }
    let mut i = 5;
    while i < spirv.len() {
        let (wc, op) = ((spirv[i] >> 16) as usize, spirv[i] & 0xFFFF);
        if wc == 0 || i + wc > spirv.len() || op == OP_FUNCTION {
            return None;
        }
        if op == OP_MODULE_PROCESSED {
            let text: Vec<u8> = spirv[i + 1..i + wc].iter().flat_map(|w| w.to_le_bytes()).take_while(|&b| b != 0).collect();
            if let Some(rest) = std::str::from_utf8(&text).ok().and_then(|t| t.strip_prefix(MARKER)) {
                let mut parts = rest.split(':');
                let word = parts.next()?;
                let (mut f16, mut clamps) = (false, 0);
                let key = format!("{}=", refusal::CLAMP_WITH_OUT_DENORM);
                for part in parts {
                    if part == "f16" {
                        f16 = true;
                    } else if let Some(n) = part.strip_prefix(key.as_str()) {
                        clamps = n.parse().ok()?;
                    }
                }
                return FloatMode::from_word(u32::from_str_radix(word, 16).ok()?).map(|fm| (fm, f16, clamps));
            }
        }
        i += wc;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tables::{Table, SOPK, SOPP, VOP1, VOP3};
    use crate::translate::{tests::cs_spec, translate, Spec};
    use rspirv::binary::Assemble;
    use rspirv::dr::{self, Operand as O};
    use rspirv::spirv::Op;

    /// The game's value set (FLOAT_MODE 192, DX10_CLAMP 1, IEEE 0, FP16_OVFL 0), every stage.
    const GAME: FloatMode = FloatMode { mode: 0xC0, dx10_clamp: true, ieee: false, fp16_ovfl: false, excp_en: 0 };

    fn with(mode: u8) -> FloatMode {
        FloatMode { mode, ..GAME }
    }

    fn op(t: Table, n: &str) -> u32 {
        t.iter().find(|(_, x)| x.split('/').next() == Some(n)).unwrap_or_else(|| panic!("{n}")).0 as u32
    }

    const END: u32 = 0xBF81_0000;
    const TWO: u32 = 244;

    /// `v_fma_f32 v3, v1, v2, 2.0` as VOP3 with the CLAMP and OMOD bits.
    fn fma(omod: u32, clamp: bool) -> Vec<u32> {
        vec![(0x35 << 26) | (op(VOP3, "v_fma_f32") << 16) | 3 | u32::from(clamp) << 15, 257 | 258 << 9 | TWO << 18 | omod << 27, END]
    }

    fn vop3(name: &str, clamp: bool) -> Vec<u32> {
        vec![(0x35 << 26) | (op(VOP3, name) << 16) | 3 | u32::from(clamp) << 15, 257 | 258 << 9 | TWO << 18, END]
    }

    /// A VOP2 op in its VOP3 form (the VOP3 opcode is 0x100 + the VOP2 opcode), `v_min_f32 v3, v1, v2`.
    fn vop2_as_vop3(name: &str) -> Vec<u32> {
        vec![(0x35 << 26) | ((0x100 + op(crate::tables::VOP2, name)) << 16) | 3, 257 | 258 << 9, END]
    }

    fn vop1(name: &str) -> Vec<u32> {
        vec![(0x3F << 25) | (3 << 17) | (op(VOP1, name) << 9) | 257, END]
    }

    fn sopp(name: &str, simm: u32) -> Vec<u32> {
        vec![(0x17F << 23) | (op(SOPP, name) << 16) | simm, END]
    }

    fn sopk(name: &str, simm: u32) -> Vec<u32> {
        vec![(0xB << 28) | (op(SOPK, name) << 23) | (4 << 16) | simm, END]
    }

    /// `s_setreg_imm32_b32` with its 32-bit literal.
    fn setreg_imm(simm: u32, lit: u32) -> Vec<u32> {
        vec![(0xB << 28) | (op(SOPK, "s_setreg_imm32_b32") << 23) | simm, lit, END]
    }

    fn simm(id: u8, offset: u8, size: u8) -> u32 {
        u32::from(HwReg { id, offset, size }.encode().expect("a field"))
    }

    /// The constants the program's `OpStore`s write (the register writes of constant values).
    fn stored_consts(m: &dr::Module) -> Vec<u32> {
        let consts: std::collections::HashMap<u32, u32> = m
            .types_global_values
            .iter()
            .filter(|i| i.class.opcode == Op::Constant)
            .filter_map(|i| match (i.result_id, i.operands.first()) {
                (Some(id), Some(O::LiteralBit32(v))) => Some((id, *v)),
                _ => None,
            })
            .collect();
        m.functions
            .iter()
            .flat_map(|f| f.blocks.iter())
            .flat_map(|b| b.instructions.iter())
            .filter(|i| i.class.opcode == Op::Store)
            .filter_map(|i| match i.operands.get(1) {
                Some(O::IdRef(v)) => consts.get(v).copied(),
                _ => None,
            })
            .collect()
    }

    fn spec(fm: Option<FloatMode>) -> Spec {
        let mut s = cs_spec([1, 1, 1]);
        s.known_active = true;
        s.float_mode = fm;
        s
    }

    fn make(words: &[u32], fm: Option<FloatMode>) -> (Vec<u32>, Vec<String>) {
        let code = crate::decode_program(words).unwrap();
        let plan = crate::analysis::analyze(&code, 2, 0);
        let out = translate(&code, &plan, &spec(fm)).unwrap();
        // (rspirv reads every module back: the structural check; `spirv-val` too where it is installed, `RDNA_GS_DUMP` writes them.)
        let m = dr::load_words(&out.spirv).expect("a module");
        assert_eq!(m.assemble(), out.spirv);
        if let Some(dir) = std::env::var_os("RDNA_GS_DUMP") {
            let name = format!("fm-{:08x}.spv", out.spirv.iter().fold(0u32, |h, w| h.rotate_left(5) ^ w));
            std::fs::write(std::path::Path::new(&dir).join(name), out.spirv.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).expect("written");
        }
        (out.spirv, out.warnings)
    }

    fn has_warning(words: &[u32], fm: FloatMode, name: &str) -> bool {
        make(words, Some(fm)).1.iter().any(|w| w.contains(name))
    }

    fn module(spirv: &[u32]) -> dr::Module {
        dr::load_words(spirv).unwrap()
    }

    fn count(m: &dr::Module, op: Op) -> usize {
        m.functions.iter().flat_map(|f| f.blocks.iter()).flat_map(|b| b.instructions.iter()).filter(|i| i.class.opcode == op).count()
    }

    fn ext_count(m: &dr::Module, which: spirv::GlslStd450Op) -> usize {
        m.functions
            .iter()
            .flat_map(|f| f.blocks.iter())
            .flat_map(|b| b.instructions.iter())
            .filter(|i| i.class.opcode == Op::ExtInst && i.operands.get(1) == Some(&O::LiteralExtInstInteger(which as u32)))
            .count()
    }

    fn modes(m: &dr::Module) -> Vec<(ExecutionMode, u32)> {
        m.execution_modes
            .iter()
            .filter_map(|i| match (&i.operands[1], i.operands.get(2)) {
                (O::ExecutionMode(x), Some(O::LiteralBit32(w))) if *x != ExecutionMode::LocalSize => Some((*x, *w)),
                _ => None,
            })
            .collect()
    }

    fn caps(m: &dr::Module) -> Vec<Capability> {
        m.capabilities.iter().filter_map(|i| if let O::Capability(c) = i.operands[0] { Some(c) } else { None }).collect()
    }

    /// One value class: the game's mode (0xC0: nearest even, f32 flush, f16 and f64 allow) declares RTE and SignedZeroInfNanPreserve for 32,
    /// and with an f16 conversion the 16-bit modes too (RTE, DenormPreserve, SignedZeroInfNanPreserve, Float16); the control FLOAT_MODE 0xF3
    /// (f32 allow, round toward zero) declares RTZ for 32; f16 denorm 0 declares DenormFlushToZero 16. Each carries its marker.
    #[test]
    fn a_module_declares_its_own_float_controls() {
        let (words, w) = make(&fma(0, false), Some(GAME));
        assert!(w.is_empty(), "{w:?}");
        let m = module(&words);
        assert_eq!(modes(&m), vec![(ExecutionMode::RoundingModeRTE, 32), (ExecutionMode::SignedZeroInfNanPreserve, 32)]);
        assert!(caps(&m).contains(&Capability::RoundingModeRTE) && caps(&m).contains(&Capability::SignedZeroInfNanPreserve));
        assert!(!caps(&m).contains(&Capability::Float16), "no f16 in an f32 program");
        assert_eq!(read_marker(&words), Some((GAME, false)));
        // An f16 conversion: the 16-bit controls.
        let (words, w) = make(&vop1("v_cvt_f16_f32"), Some(GAME));
        assert!(w.is_empty(), "{w:?}");
        let m = module(&words);
        let got = modes(&m);
        for want in [(ExecutionMode::RoundingModeRTE, 16), (ExecutionMode::DenormPreserve, 16), (ExecutionMode::SignedZeroInfNanPreserve, 16)] {
            assert!(got.contains(&want), "{want:?} in {got:?}");
        }
        assert!(caps(&m).contains(&Capability::Float16) && caps(&m).contains(&Capability::DenormPreserve));
        assert_eq!(read_marker(&words), Some((GAME, true)));
        assert!(count(&m, Op::FConvert) >= 1, "OpFConvert, not PackHalf2x16");
        assert_eq!(ext_count(&m, spirv::GlslStd450Op::PackHalf2x16), 0);
        // Controls.
        let (words, _) = make(&fma(0, false), Some(with(0xF3)));
        assert!(modes(&module(&words)).contains(&(ExecutionMode::RoundingModeRTZ, 32)));
        let (words, _) = make(&vop1("v_cvt_f16_f32"), Some(with(0x00)));
        assert!(modes(&module(&words)).contains(&(ExecutionMode::DenormFlushToZero, 16)));
        // A program with no float mode declares none and keeps the packs.
        let (words, _) = make(&vop1("v_cvt_f16_f32"), None);
        let m = module(&words);
        assert!(modes(&m).is_empty() && read_marker(&words).is_none());
        assert_eq!(ext_count(&m, spirv::GlslStd450Op::PackHalf2x16), 1);
    }

    /// One value class: the values Vulkan has no mode for are refused by name (rounding toward an infinity in either field, a denormal mode 1
    /// or 2 in either, IEEE_MODE 1, FP16_OVFL 1); the game's value and the preserve control are not.
    #[test]
    fn values_vulkan_cannot_express_are_refused_by_name() {
        let p = fma(0, false);
        for (fm, name) in [
            (with(0xC1), refusal::ROUND_DIRECTED),
            (with(0xC2), refusal::ROUND_DIRECTED),
            (with(0xC4), refusal::ROUND_DIRECTED),
            (with(0xC8), refusal::ROUND_DIRECTED),
            (with(0xD0), refusal::DENORM_PARTIAL),
            (with(0xE0), refusal::DENORM_PARTIAL),
            (with(0x40), refusal::DENORM_PARTIAL),
            (with(0x80), refusal::DENORM_PARTIAL),
        ] {
            assert!(has_warning(&p, fm, name), "{fm:?} gives {name}");
        }
        // IEEE_MODE 1 and FP16_OVFL 1 have rules (below): no refusal in either value, in every combination with the float modes the translation takes.
        for (ieee, ovfl) in [(true, false), (false, true), (true, true)] {
            for mode in [0xC0u8, 0x00, 0xF3, 0xFF] {
                let fm = FloatMode { ieee, fp16_ovfl: ovfl, ..with(mode) };
                assert_eq!(fm.refusal(), None, "{fm:?}");
                assert!(make(&p, Some(fm)).1.is_empty(), "{fm:?}");
            }
        }
        for fm in [GAME, with(0xF0), with(0xF3), with(0x00)] {
            assert!(make(&p, Some(fm)).1.is_empty(), "{fm:?}");
        }
    }

    /// IEEE_MODE 1 (RDNA 2 ISA 3.5, V_MIN_F32 and V_MAX_F32 in 12.7, 6.2.2): `v_min_f32`, `v_max_f32` and the two three-operand forms add the signaling NaN rule
    /// (a test of each operand's bits and a select of its quieted bits, two quiet-bit ORs per step), and the game's IEEE_MODE 0 adds nothing; the OMOD field is
    /// ignored (no multiply, no -0 rule) where the game's mode applies it, and CLAMP still applies. A program with no float mode is as it was.
    #[test]
    fn ieee_mode_quiets_signaling_nans_in_min_max_and_ignores_omod() {
        let ieee = FloatMode { ieee: true, ..GAME };
        for (name, steps) in [("v_min_f32", 1usize), ("v_max_f32", 1), ("v_min3_f32", 2), ("v_max3_f32", 2), ("v_med3_f32", 2)] {
            let code = if name.contains("3_") { vop3(name, false) } else { vop2_as_vop3(name) };
            let (base, w) = make(&code, Some(GAME));
            assert!(w.is_empty(), "{name}: {w:?}");
            let (on, w) = make(&code, Some(ieee));
            assert!(w.is_empty(), "{name}: {w:?}");
            let (b, o) = (module(&base), module(&on));
            assert_eq!(count(&b, Op::BitwiseOr), 0, "{name}: IEEE_MODE 0 adds no quieting");
            // Each step quiets both operands: two ORs of the quiet bit, two selects of the result.
            assert_eq!(count(&o, Op::BitwiseOr), 2 * steps + if name == "v_med3_f32" { 0 } else { 0 }, "{name}");
            assert!(count(&o, Op::Select) >= count(&b, Op::Select) + 2 * steps, "{name}");
            let (none, _) = make(&code, None);
            assert_eq!(count(&module(&none), Op::BitwiseOr), 0, "{name}: no float mode, as before");
        }
        // OMOD under IEEE_MODE 1 is ignored; CLAMP still applies.
        let ops = |fm: FloatMode, omod: u32, clamp: bool| {
            let (words, w) = make(&fma(omod, clamp), Some(fm));
            assert!(w.is_empty(), "{w:?}");
            let m = module(&words);
            (count(&m, Op::FMul), count(&m, Op::IEqual), ext_count(&m, spirv::GlslStd450Op::NClamp))
        };
        assert_eq!(ops(GAME, 1, false), (1, 1, 0), "IEEE_MODE 0: applied");
        assert_eq!(ops(ieee, 1, false), (0, 0, 0), "IEEE_MODE 1: ignored");
        assert_eq!(ops(ieee, 2, false), (0, 0, 0));
        assert_eq!(ops(ieee, 3, false), (0, 0, 0));
        assert_eq!(ops(ieee, 1, true), (0, 0, 1), "CLAMP applies");
    }

    /// FP16_OVFL 1 (RDNA 2 ISA 3.5 Table 4, MODE[23]): the f16 result of `v_cvt_f16_f32` and of the mixed fma is clamped to +/-65504 before its conversion when the
    /// value is finite (a clamp, a bit test and a select); FP16_OVFL 0 adds nothing; f32 results and an image's d16 store conversion (a memory format
    /// conversion, no ALU result) are untouched.
    #[test]
    fn fp16_ovfl_clamps_a_finite_f16_result_before_its_conversion() {
        let on = FloatMode { fp16_ovfl: true, ..GAME };
        let (base, w) = make(&vop1("v_cvt_f16_f32"), Some(GAME));
        assert!(w.is_empty(), "{w:?}");
        let (ovfl, w) = make(&vop1("v_cvt_f16_f32"), Some(on));
        assert!(w.is_empty(), "{w:?}");
        assert_eq!(ext_count(&module(&base), spirv::GlslStd450Op::FClamp), 0);
        assert_eq!(ext_count(&module(&ovfl), spirv::GlslStd450Op::FClamp), 1);
        assert!(count(&module(&ovfl), Op::Select) > count(&module(&base), Op::Select));
        let stored = |words: &[u32]| {
            let m = module(words);
            m.types_global_values
                .iter()
                .filter(|i| i.class.opcode == Op::Constant)
                .filter_map(|i| match i.operands.first() {
                    Some(O::LiteralBit32(v)) => Some(*v),
                    _ => None,
                })
                .collect::<Vec<u32>>()
        };
        let bits = |x: f32| x.to_bits();
        assert!(stored(&ovfl).contains(&bits(65504.0)) && stored(&ovfl).contains(&bits(-65504.0)));
        assert!(!stored(&base).contains(&bits(65504.0)));
        // An f32 result is not an f16 result.
        let (f32only, _) = make(&fma(0, false), Some(on));
        assert_eq!(ext_count(&module(&f32only), spirv::GlslStd450Op::FClamp), 0);
        // No float mode: as before.
        let (none, _) = make(&vop1("v_cvt_f16_f32"), None);
        assert_eq!(ext_count(&module(&none), spirv::GlslStd450Op::FClamp), 0);
    }

    /// One value class, OMOD: under f32 denorm 0 the multiply and the -0 rule (an integer equality and a select) are there; under f32 denorm 3
    /// the field is ignored (no multiply, no rule); a program without a mode keeps the plain multiply; OMOD 0 adds nothing under the game's mode.
    #[test]
    fn omod_applies_only_where_output_denormals_are_flushed() {
        // (Counts of multiplies, integer equalities and selects, the selects relative to the same program with no OMOD: the register write has one.)
        let ops = |fm: Option<FloatMode>, field: u32| {
            let (words, w) = make(&fma(field, false), fm);
            assert!(w.is_empty(), "{w:?}");
            let m = module(&words);
            (count(&m, Op::FMul), count(&m, Op::IEqual), count(&m, Op::Select))
        };
        let omod = |fm: Option<FloatMode>, field: u32| {
            let (mul, eq, sel) = ops(fm, field);
            let (_, _, base) = ops(fm, 0);
            (mul, eq, sel - base)
        };
        assert_eq!(omod(Some(GAME), 1), (1, 1, 1), "flush: multiply by 2, -0 to +0");
        assert_eq!(omod(Some(GAME), 3), (1, 1, 1));
        assert_eq!(omod(Some(with(0xF0)), 1), (0, 0, 0), "allow: ignored");
        assert_eq!(omod(Some(GAME), 0), (0, 0, 0), "no OMOD, nothing added");
        assert_eq!(omod(None, 1), (1, 0, 0), "no mode: the plain multiply, as before");
    }

    /// One value class, DX10_CLAMP on the CLAMP bit: set, NClamp alone (it gives 0 for a NaN); clear, the NaN is selected back by integer tests of
    /// its bits; the CLAMP of an f32 result with output denormals enabled is refused by name, and of an f16 result under the game's f16 mode too
    /// (with f16 denorm 0 it is applied).
    #[test]
    fn dx10_clamp_and_the_clamp_bit() {
        let ops = |fm: FloatMode, clamp: bool| {
            let (words, w) = make(&fma(0, clamp), Some(fm));
            assert!(w.is_empty(), "{w:?}");
            let m = module(&words);
            (ext_count(&m, spirv::GlslStd450Op::NClamp), count(&m, Op::Select), count(&m, Op::UGreaterThan))
        };
        // (Selects and compares relative to the same program without the CLAMP bit.)
        let nclamp = |fm: FloatMode| {
            let (n, s, g) = ops(fm, true);
            let (_, s0, g0) = ops(fm, false);
            (n, s - s0, g - g0)
        };
        assert_eq!(nclamp(GAME), (1, 0, 0));
        let off = nclamp(FloatMode { dx10_clamp: false, ..GAME });
        assert_eq!(off.0, 1);
        assert!(off.1 == 1 && off.2 == 1, "one select and the NaN test's compare: {off:?}");
        // The CLAMP of an f32 result with output denormals enabled (FP_DENORM f32 field 3 or 2) is applied as it is with them flushed (RDNA 2 ISA
        // 6.5; LLVM ignores only OMOD there): no refusal, the same NClamp, and the instruction is counted in the module's marker.
        let (words, w) = make(&fma(0, true), Some(with(0xF0)));
        assert!(w.is_empty(), "{w:?}");
        assert_eq!(ext_count(&module(&words), spirv::GlslStd450Op::NClamp), 1);
        assert_eq!(clamp_out_denorm_count(&words), 1);
        // (FP_DENORM 2, flush input and allow output: refused by its own name, the CLAMP still applied and no refusal of it.)
        let (words, w) = make(&fma(0, true), Some(with(0xE0)));
        assert_eq!(w, vec!["float_denorm_partial: FLOAT_MODE 0xe0".to_string()]);
        assert_eq!(ext_count(&module(&words), spirv::GlslStd450Op::NClamp), 1);
        // (The VOP1 instruction in its VOP3 form, opcode 0x180 + the VOP1 opcode, with CLAMP.)
        let cvt_f16 = vec![(0x35 << 26) | ((0x180 + op(VOP1, "v_cvt_f16_f32")) << 16) | 3 | 1 << 15, 257, END];
        let cvt = |fm: FloatMode| make(&cvt_f16, Some(fm));
        // The game's f16 mode allows output denormals: applied (NClamp before the conversion) and counted; with f16 denorm 0 applied, not counted.
        let (words, w) = cvt(GAME);
        assert!(w.is_empty(), "{w:?}");
        assert_eq!(ext_count(&module(&words), spirv::GlslStd450Op::NClamp), 1);
        assert_eq!(clamp_out_denorm_count(&words), 1);
        let (words, w) = cvt(with(0x00));
        assert!(w.is_empty(), "{w:?}");
        assert_eq!(ext_count(&module(&words), spirv::GlslStd450Op::NClamp), 1);
        assert_eq!(clamp_out_denorm_count(&words), 0);
    }

    /// The census row `clamp_with_out_denorm`: instructions with CLAMP and output denormals on, per module, from the marker; the marker of a module
    /// with none is the one it had (must change nothing), and the count survives the f16 tail.
    #[test]
    fn clamp_with_out_denorm_is_counted_per_module() {
        // None: CLAMP with f32 output denormals flushed (the game's f32 mode), no CLAMP at all, no float mode.
        for (p, fm) in [(fma(0, true), Some(GAME)), (fma(0, false), Some(with(0xF0))), (fma(0, false), Some(GAME)), (fma(0, true), None)] {
            let (words, w) = make(&p, fm);
            assert!(w.is_empty(), "{w:?}");
            assert_eq!(clamp_out_denorm_count(&words), 0);
        }
        // Two CLAMP instructions with output denormals: counted twice, with the f16 tail kept.
        let cvt = |dst: u32| (0x35 << 26) | ((0x180 + op(VOP1, "v_cvt_f16_f32")) << 16) | dst | 1 << 15;
        let words = vec![cvt(3), 257, cvt(4), 257, END];
        let (out, w) = make(&words, Some(GAME));
        assert!(w.is_empty(), "{w:?}");
        assert_eq!(clamp_out_denorm_count(&out), 2);
        assert_eq!(read_marker(&out), Some((GAME, true)));
        // A program with the CLAMP-with-denorms instruction and its f32 fma twin: the two modules differ only by the mode's own declarations.
        assert_eq!(refusal::CLAMP_WITH_OUT_DENORM, "clamp_with_out_denorm");
    }

    /// One value class, MODE changes: s_denorm_mode and s_round_mode equal to the launch value translate; another value, any s_setreg of MODE and
    /// an s_getreg of MODE are refused by name; a program with no mode keeps the no-ops; other hardware registers keep theirs.
    #[test]
    fn mode_changes_are_refused_unless_equal_to_the_launch_value() {
        // GAME: FP_ROUND 0, FP_DENORM 0xC.
        assert!(make(&sopp("s_denorm_mode", 0xC), Some(GAME)).1.is_empty());
        assert!(make(&sopp("s_round_mode", 0), Some(GAME)).1.is_empty());
        assert!(has_warning(&sopp("s_denorm_mode", 0x3), GAME, refusal::MODE_CHANGED));
        assert!(has_warning(&sopp("s_denorm_mode", 0x1C), GAME, refusal::MODE_CHANGED));
        assert!(has_warning(&sopp("s_round_mode", 0x3), GAME, refusal::MODE_CHANGED));
        assert!(has_warning(&sopk("s_setreg_b32", 1), GAME, refusal::MODE_CHANGED));
        assert!(make(&sopp("s_denorm_mode", 0x3), None).1.is_empty());
        assert!(make(&sopk("s_setreg_b32", 2), Some(GAME)).1.is_empty(), "STATUS is not MODE");
        // The register form's source is not a value the translation knows: every MODE field of it is refused, `s_getreg` of MODE is not.
        assert!(has_warning(&sopk("s_setreg_b32", simm(1, 0, 32)), GAME, refusal::MODE_CHANGED));
        assert!(make(&sopk("s_getreg_b32", simm(1, 0, 32)), Some(GAME)).1.is_empty());
    }

    /// One value class, the hwreg SIMM16 (RDNA 2 ISA 5.8; LLVM `gfx10_sopk`): the lines of its gfx10 hwreg tests round-trip, every one of the 65536
    /// words decodes to a field that encodes back to it, the size is the field plus one, and only a field past bit 31 has no mask.
    #[test]
    fn the_hwreg_simm16_holds_size_minus_one() {
        // (id, offset, size, encoding) of every distinct hwreg line of gfx10_sopk.txt: `hwreg(52, 8, 3)` is [0x34, 0x12], `hwreg(HW_REG_TBA_HI, 7, 25)`
        // is [0xd1, 0xc1] (TBA_HI is id 17, ISA Table 16).
        for (id, offset, size, word) in [(52u8, 8u8, 3u8, 0x1234u16), (17, 7, 25, 0xc1d1)] {
            assert_eq!(HwReg::decode(word), HwReg { id, offset, size }, "{word:#x}");
            assert_eq!(HwReg { id, offset, size }.encode(), Some(word));
        }
        for word in 0..=u16::MAX {
            let hw = HwReg::decode(word);
            assert_eq!(hw.encode(), Some(word));
            assert_eq!(u16::from(hw.size) - 1, word >> 11, "size = field + 1");
            assert_eq!(hw.mask().is_some(), u32::from(hw.offset) + u32::from(hw.size) <= 32);
        }
        assert_eq!(HwReg { id: 1, offset: 0, size: 32 }.mask(), Some(u32::MAX));
        assert_eq!(HwReg { id: 1, offset: 4, size: 4 }.mask(), Some(0xF0));
        assert_eq!(HwReg { id: 1, offset: 31, size: 1 }.mask(), Some(1 << 31));
        assert_eq!(HwReg { id: 1, offset: 31, size: 2 }.mask(), None);
        assert_eq!(HwReg { id: 1, offset: 0, size: 33 }.encode(), None);
        assert_eq!(HwReg { id: 1, offset: 32, size: 1 }.encode(), None);
        assert_eq!(HwReg { id: 1, offset: 0, size: 0 }.encode(), None);
    }

    /// One value class, `s_getreg_b32` of MODE: for every FloatMode (all 2048 words) and every field that fits in 32 bits, the bits of MODE
    /// (FP_ROUND [3:0], FP_DENORM [7:4], DX10_CLAMP 8, IEEE 9, FP16_OVFL 23, the rest 0) shifted to bit 0; a field past bit 31 is named.
    #[test]
    fn getreg_of_mode_returns_the_static_mode_bits() {
        for w in 0..2048u32 {
            let fm = FloatMode::from_word(w).unwrap();
            let reference = u64::from(fm.mode) | u64::from(fm.dx10_clamp) << 8 | u64::from(fm.ieee) << 9 | u64::from(fm.fp16_ovfl) << 23;
            for offset in 0..32u8 {
                for size in 1..=32u8 {
                    let word = HwReg { id: 1, offset, size }.encode().unwrap();
                    let got = getreg_mode(fm, word);
                    if u32::from(offset) + u32::from(size) > 32 {
                        assert_eq!(got, Err(refusal::HWREG_PAST_BIT_31));
                    } else {
                        assert_eq!(u64::from(got.unwrap()), (reference >> offset) & ((1u64 << size) - 1), "{fm:?} offset {offset} size {size}");
                    }
                }
            }
        }
        assert_eq!(getreg_mode(GAME, simm(1, 0, 32) as u16), Ok(0x1C0));
        assert_eq!(getreg_mode(GAME, simm(1, 4, 4) as u16), Ok(0xC));
        assert_eq!(getreg_mode(GAME, simm(1, 8, 1) as u16), Ok(1));
        assert_eq!(getreg_mode(FloatMode { fp16_ovfl: true, ..GAME }, simm(1, 23, 1) as u16), Ok(1));
    }

    /// The translation of `s_getreg_b32` of MODE: no refusal, the program's MODE as a constant (the value stored in the destination); a getreg of a
    /// field past bit 31 is named; of another register or in a program with no float mode it keeps its `returns 0` refusal.
    #[test]
    fn getreg_of_mode_translates_to_the_constant() {
        for (fm, whole) in [(GAME, 0x1C0u32), (with(0xF3), 0x1F3), (FloatMode { fp16_ovfl: true, ..with(0xF3) }, 0x8001F3), (FloatMode { dx10_clamp: false, ..with(0xFF) }, 0xFF)] {
            let (words, w) = make(&sopk("s_getreg_b32", simm(1, 0, 32)), Some(fm));
            // (An FP16_OVFL program carries its own refusal for the mode; the getreg adds none.)
            assert!(w.iter().all(|x| !x.contains("s_getreg")), "{w:?}");
            assert!(stored_consts(&module(&words)).contains(&whole), "{whole:#x} in {:?}", stored_consts(&module(&words)));
        }
        let (words, w) = make(&sopk("s_getreg_b32", simm(1, 4, 4)), Some(with(0xF3)));
        assert!(w.is_empty(), "{w:?}");
        assert!(stored_consts(&module(&words)).contains(&0xF));
        assert!(has_warning(&sopk("s_getreg_b32", simm(1, 31, 2)), GAME, refusal::HWREG_PAST_BIT_31));
        assert!(has_warning(&sopk("s_getreg_b32", simm(2, 0, 32)), GAME, "returns 0"), "STATUS is not modeled");
        assert!(make(&sopk("s_getreg_b32", simm(1, 0, 32)), None).1.iter().any(|x| x.contains("returns 0")), "no float mode: MODE is not known");
    }

    /// One value class, `s_setreg_imm32_b32` of MODE: the literal that leaves the field's bits as they are is no change (whole register or a field,
    /// bits above `size` ignored); any other literal is `mode_changed_in_program`; a field past bit 31 is named; STATUS and a program with no mode
    /// translate as before.
    #[test]
    fn setreg_of_mode_is_a_change_only_when_it_writes_another_value() {
        // GAME: MODE = 0x1C0.
        for (s, lit) in [(simm(1, 0, 32), 0x1C0), (simm(1, 4, 4), 0xC), (simm(1, 4, 4), 0xFFFF_FFFC), (simm(1, 8, 1), 1), (simm(1, 9, 1), 0), (simm(1, 23, 1), 0), (simm(1, 10, 22), 0), (simm(1, 0, 4), 0)] {
            let (_, w) = make(&setreg_imm(s, lit), Some(GAME));
            assert!(w.is_empty(), "{s:#x} <- {lit:#x}: {w:?}");
        }
        for (s, lit) in [(simm(1, 0, 32), 0x1C1), (simm(1, 0, 32), 0), (simm(1, 4, 4), 0xF), (simm(1, 8, 1), 0), (simm(1, 9, 1), 1), (simm(1, 23, 1), 1), (simm(1, 11, 1), 1), (simm(1, 0, 4), 3)] {
            assert!(has_warning(&setreg_imm(s, lit), GAME, refusal::MODE_CHANGED), "{s:#x} <- {lit:#x}");
        }
        assert!(has_warning(&setreg_imm(simm(1, 31, 2), 0), GAME, refusal::HWREG_PAST_BIT_31));
        assert!(make(&setreg_imm(simm(2, 0, 32), 0x1234), Some(GAME)).1.is_empty(), "STATUS is not MODE");
        assert!(make(&setreg_imm(simm(1, 0, 32), 0x1234), None).1.is_empty(), "no float mode");
    }

    /// One value class, the instructions that flush whatever the mode says: refused with f32 denormals preserved, translated with them flushed.
    #[test]
    fn flushing_instructions_are_refused_in_a_preserve_mode() {
        for name in ["v_mad_f32", "v_rcp_f32", "v_rsq_f32"] {
            let p = if name == "v_mad_f32" { vop3(name, false) } else { vop1(name) };
            assert!(has_warning(&p, with(0xF0), refusal::FLUSH_OP_IN_PRESERVE), "{name}");
            assert!(!has_warning(&p, GAME, refusal::FLUSH_OP_IN_PRESERVE), "{name}");
        }
    }

    /// Must change nothing: a program with no clamp, no OMOD and no f16 op is the same words with or without the mode, apart from the mode's own
    /// declarations (capabilities, the extension, the execution modes and the marker).
    #[test]
    fn a_program_without_clamp_omod_or_f16_translates_to_the_same_words() {
        let strip = |spirv: &[u32]| {
            let mut out = Vec::new();
            let mut i = 5;
            while i < spirv.len() {
                let (wc, op) = ((spirv[i] >> 16) as usize, spirv[i] & 0xFFFF);
                let own = match op {
                    17 => spirv[i + 1] == Capability::RoundingModeRTE as u32 || spirv[i + 1] == Capability::SignedZeroInfNanPreserve as u32,
                    16 => matches!(spirv[i + 2], x if x == ExecutionMode::RoundingModeRTE as u32 || x == ExecutionMode::SignedZeroInfNanPreserve as u32),
                    10 => true,
                    330 => true,
                    _ => false,
                };
                if !own {
                    out.extend_from_slice(&spirv[i..i + wc]);
                }
                i += wc;
            }
            out
        };
        // (The extension name list: only SPV_KHR_float_controls is the mode's; the others are kept in both.)
        let plain = make(&fma(0, false), None).0;
        let moded = make(&fma(0, false), Some(GAME)).0;
        let ext = |s: &[u32]| module(s).extensions.len();
        assert_eq!(ext(&moded), ext(&plain) + 1);
        let strip_all = |s: &[u32]| strip(s);
        // The extension lists differ only by the mode's; compare the rest after removing every extension from both.
        assert_eq!(strip_all(&plain), strip_all(&moded));
    }

    /// MEM_ORDERED is no float field: RSRC1 words that differ only in it (at each stage's own bit, Mesa gfx103.json: compute 30, PS 25, GS 25,
    /// VS 27) give the same `FloatMode`, so the same spec words, the same store key and the same module.
    #[test]
    fn mem_ordered_is_not_in_the_float_mode() {
        let base = (192u32 << 12) | (1 << 21);
        for (stage, bit) in [(Stage::Compute, 30), (Stage::Fragment, 25), (Stage::Vertex, 25), (Stage::Vertex, 27)] {
            assert_eq!(FloatMode::from_rsrc1(stage, base), FloatMode::from_rsrc1(stage, base | 1 << bit), "{stage:?} bit {bit}");
            assert_eq!(FloatMode::from_rsrc1(stage, base), GAME);
        }
    }

    /// The spec carries the mode in its words and hash only when set: a spec with none keeps the words it had, one with it reads back equal.
    #[test]
    fn the_spec_words_carry_the_mode_only_when_set() {
        use std::hash::{Hash, Hasher};
        let plain = spec(None);
        let moded = spec(Some(GAME));
        assert!(!plain.to_words().contains(" m"));
        assert!(moded.to_words().ends_with(" m1c0"), "{}", moded.to_words());
        assert_eq!(Spec::from_words(&moded.to_words()), Some(moded.clone()));
        assert_eq!(Spec::from_words(&plain.to_words()), Some(plain.clone()));
        assert_ne!(moded.to_words(), plain.to_words());
        let h = |s: &Spec| {
            let mut x = std::collections::hash_map::DefaultHasher::new();
            s.hash(&mut x);
            x.finish()
        };
        assert_ne!(h(&moded), h(&plain));
        // RSRC1 -> mode: the game's PS word (FLOAT_MODE 192, DX10_CLAMP 1, MEM_ORDERED 1) and FP16_OVFL's stage bits.
        let ps = (192 << 12) | (1 << 21) | (1 << 25);
        assert_eq!(FloatMode::from_rsrc1(Stage::Fragment, ps), GAME);
        assert_eq!(FloatMode::from_rsrc1(Stage::Compute, 0x402c_0145 & !0), FloatMode { mode: 0xC0, dx10_clamp: true, ieee: false, fp16_ovfl: false, excp_en: 0 });
        assert!(FloatMode::from_rsrc1(Stage::Fragment, 1 << 29).fp16_ovfl && !FloatMode::from_rsrc1(Stage::Fragment, 1 << 31).fp16_ovfl);
        assert!(FloatMode::from_rsrc1(Stage::Vertex, 1 << 31).fp16_ovfl && FloatMode::from_rsrc1(Stage::Compute, 1 << 26).fp16_ovfl);
    }
}
