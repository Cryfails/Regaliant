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
//!   set to 1." Whether "output modifiers" includes the CLAMP bit is not stated there (it names CLAMP after OMOD, "Optionally"): a CLAMP
//!   where the result's output denormals are enabled is refused by name (`CLAMP_UNSTATED`).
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

use super::{e, Stage, R, T};
use rspirv::spirv::{self, Capability, ExecutionMode, Word};

/// The names of this mechanism's refusals.
pub mod refusal {
    /// FP_ROUND 1 (+infinity) or 2 (-infinity) in either field: Vulkan has no such rounding mode.
    pub const ROUND_DIRECTED: &str = "float_round_directed";
    /// FP_DENORM 1 or 2 in either field: no Vulkan mode flushes only the input or only the output.
    pub const DENORM_PARTIAL: &str = "float_denorm_partial";
    /// IEEE_MODE 1: the quieting of signaling NaNs by arithmetic has no definition in Vulkan.
    pub const IEEE_MODE_1: &str = "ieee_mode_1";
    /// FP16_OVFL 1: an overflowed f16 result clamped to the largest finite value has no Vulkan mode.
    pub const FP16_OVFL_1: &str = "fp16_ovfl_1";
    /// f32 denormals preserved (FP_DENORM 3) with an instruction that flushes whatever the mode says (v_mad_f32, v_rcp_f32, v_rsq_f32).
    pub const FLUSH_OP_IN_PRESERVE: &str = "float_flush_op_in_preserve_mode";
    /// A CLAMP on a result whose output denormals are enabled: the ISA does not say whether the clamp is then ignored.
    pub const CLAMP_UNSTATED: &str = "clamp_mode_unstated";
    /// A program that changes MODE (s_round_mode, s_denorm_mode to another value, any s_setreg of MODE): Vulkan's float controls are per module.
    pub const MODE_CHANGED: &str = "mode_changed_in_program";
    /// An s_getreg_b32 of MODE: the SIMM16 size field's encoding is not proven by the guides (they print "size is 1..32" in five bits).
    pub const MODE_GETREG: &str = "mode_getreg_unproven";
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

/// A stage's float mode: RSRC1's FLOAT_MODE and the three flags that change what a float result is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FloatMode {
    /// RSRC1.FLOAT_MODE [19:12]: MODE[7:0].
    pub mode: u8,
    /// RSRC1.DX10_CLAMP [21].
    pub dx10_clamp: bool,
    /// RSRC1.IEEE_MODE [23].
    pub ieee: bool,
    /// RSRC1.FP16_OVFL ([26] compute, [29] pixel, [31] vertex and geometry).
    pub fp16_ovfl: bool,
}

impl FloatMode {
    /// The fields of a stage's RSRC1 (Mesa gfx10 / gfx103 register tables).
    pub fn from_rsrc1(stage: Stage, rsrc1: u32) -> FloatMode {
        let ovfl = match stage {
            Stage::Compute => 26,
            Stage::Fragment => 29,
            Stage::Vertex => 31,
        };
        FloatMode { mode: ((rsrc1 >> 12) & 0xFF) as u8, dx10_clamp: rsrc1 >> 21 & 1 != 0, ieee: rsrc1 >> 23 & 1 != 0, fp16_ovfl: rsrc1 >> ovfl & 1 != 0 }
    }

    /// The mode as the spec's word (and the module's marker): FLOAT_MODE, then DX10_CLAMP, IEEE and FP16_OVFL as bits 8, 9 and 10.
    pub fn word(&self) -> u32 {
        u32::from(self.mode) | u32::from(self.dx10_clamp) << 8 | u32::from(self.ieee) << 9 | u32::from(self.fp16_ovfl) << 10
    }

    pub fn from_word(w: u32) -> Option<FloatMode> {
        (w < 1 << 11).then(|| FloatMode { mode: (w & 0xFF) as u8, dx10_clamp: w >> 8 & 1 != 0, ieee: w >> 9 & 1 != 0, fp16_ovfl: w >> 10 & 1 != 0 })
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
        } else if self.ieee {
            Some(refusal::IEEE_MODE_1)
        } else if self.fp16_ovfl {
            Some(refusal::FP16_OVFL_1)
        } else {
            None
        }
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

/// The translation's float-mode state: the f16 types, once made, and whether the module uses them.
#[derive(Default)]
pub(crate) struct FmState {
    f16: Option<(Word, Word)>,
}

/// `half` and `vec2<half>` types, made at first use (the module then declares Float16).
fn f16_types(tr: &mut T) -> (Word, Word) {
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
pub(crate) fn half_to_f(tr: &mut T, raw: Word, hi: bool) -> R<Word> {
    let (h, v2h) = f16_types(tr);
    let pair = e(tr.b.bitcast(v2h, None, raw))?;
    let half = e(tr.b.composite_extract(h, None, pair, [hi as u32]))?;
    e(tr.b.f_convert(tr.t.f32, None, half))
}

/// f32 -> f16 bits in the low 16 bits (high bits zero), through `OpFConvert` to a `vec2<half>` (so the module's rounding mode applies).
pub(crate) fn f_to_half(tr: &mut T, x: Word) -> R<Word> {
    let (_, v2h) = f16_types(tr);
    let z = tr.f(0.0);
    let vv = e(tr.b.composite_construct(tr.t.v2f, None, [x, z]))?;
    let h2 = e(tr.b.f_convert(v2h, None, vv))?;
    e(tr.b.bitcast(tr.t.u32, None, h2))
}

/// An f32 result with the output modifier, CLAMP and the mode's rules (RDNA 2 ISA 6.2.2, 3.5): OMOD applies only where the result's output
/// denormals are disabled (FP_DENORM 0) and IEEE_MODE is 0; then -0 is flushed to +0 (an integer test of the bits, which no driver folds).
/// CLAMP is the range [0, 1] with DX10_CLAMP's NaN rule; where output denormals are enabled it is refused by name.
pub(crate) fn f32_result(tr: &mut T, fm: FloatMode, omod: u32, clamp: bool, x: Word) -> R<Word> {
    let mut x = x;
    let flushed = !fm.out_denorm32();
    let k = match omod {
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
            tr.warn(format!("{}: CLAMP on an f32 result with output denormals enabled", refusal::CLAMP_UNSTATED));
        }
        x = clamp01(tr, x)?;
    }
    Ok(x)
}

/// The CLAMP bit's range [0, 1] with DX10_CLAMP's NaN rule (RDNA 2 ISA 3.5: "when set, clamp NaN to zero; otherwise, pass NaN through"):
/// `NClamp` gives 0 for a NaN (GLSL.std.450 `NClamp` is `NMin(NMax(x, 0), 1)`, the non-NaN operand wins) under `SignedZeroInfNanPreserve`; with
/// DX10_CLAMP clear a NaN input is selected back (its bits tested as integers: 3 integer ops and a select).
pub(crate) fn clamp01(tr: &mut T, x: Word) -> R<Word> {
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
/// are exact halves and the clamp is monotonic): refused by name where the half result's output denormals are enabled.
pub(crate) fn f16_result_clamp(tr: &mut T, x: Word) -> R<Word> {
    if tr.spec.float_mode.is_some_and(|fm| fm.out_denorm16()) {
        tr.warn(format!("{}: CLAMP on an f16 result with output denormals enabled", refusal::CLAMP_UNSTATED));
    }
    clamp01(tr, x)
}

/// A scalar instruction that sets MODE (RDNA 2 ISA 5.8, Table 15 and 16: `s_round_mode` and `s_denorm_mode` take SIMM16[3:0], the hardware
/// register MODE is id 1): the value that equals the launch value is a no-op, any other is `mode_changed_in_program`. `s_setreg_b32` and
/// `s_setreg_imm32_b32` of MODE are refused whatever their value (the size and offset encoding is not proven, `MODE_GETREG`).
pub(crate) fn mode_sop(tr: &mut T, pc: u32, name: &str, simm16: u16) {
    let Some(fm) = tr.spec.float_mode else { return };
    let (writes, same) = match name {
        "s_round_mode" => (true, u32::from(simm16) & 0xF == fm.round_bits() && simm16 >> 4 == 0),
        "s_denorm_mode" => (true, u32::from(simm16) & 0xF == fm.denorm_bits() && simm16 >> 4 == 0),
        "s_setreg_b32" | "s_setreg_imm32_b32" => (simm16 & 0x3F == 1, false),
        "s_getreg_b32" => {
            if simm16 & 0x3F == 1 {
                tr.warn(format!("{pc:#x}: {}: {name} {simm16:#x}", refusal::MODE_GETREG));
            }
            return;
        }
        _ => return,
    };
    if writes && !same {
        tr.warn(format!("{pc:#x}: {}: {name} {simm16:#x}", refusal::MODE_CHANGED));
    }
}

/// The instructions that flush denormals whatever the mode says (RDNA 1 ISA, Table 80 "v_mad_f32: denormals are flushed"; v_rcp_f32 and
/// v_rsq_f32 "Denormals are flushed"): with f32 denormals preserved (FP_DENORM 3) the module cannot be exact, so it is refused by name.
fn always_flushes(name: &str) -> bool {
    matches!(name, "v_mad_f32" | "v_rcp_f32" | "v_rsq_f32")
}

/// The refusals the program's mode and code give before any instruction is translated.
pub(crate) fn check_program(tr: &mut T, code: &[crate::Inst]) {
    let Some(fm) = tr.spec.float_mode else { return };
    if let Some(name) = fm.refusal() {
        tr.warn(format!("{name}: FLOAT_MODE {:#x}", fm.mode));
    }
    if fm.denorm32() == 3 {
        if let Some(i) = code.iter().find(|i| i.base_name().is_some_and(always_flushes)) {
            tr.warn(format!("{:#x}: {}: {}", i.pc, refusal::FLUSH_OP_IN_PRESERVE, i.base_name().unwrap_or("")));
        }
    }
}

/// The module's own float controls (Vulkan, `SPV_KHR_float_controls`): rounding per width, denormal preserve or flush for the 16-bit width
/// where the module uses it, `SignedZeroInfNanPreserve` for every width the module uses, and the request marker. The f32 denormal mode is
/// not declared here: a device may offer neither, so it is a device-facing step (`spirv_code`), which reads the marker.
pub(crate) fn declare(tr: &mut T, func: Word) {
    let Some(fm) = tr.spec.float_mode else { return };
    if fm.refusal().is_some() {
        return;
    }
    let used16 = tr.fm.f16.is_some();
    tr.b.extension("SPV_KHR_float_controls");
    let mode = |tr: &mut T, cap: Capability, m: ExecutionMode, width: u32| {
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
    tr.b.module_processed(format!("{MARKER}{:x}{}", fm.word(), if used16 { ":f16" } else { "" }));
}

/// What a module asked for, read from its `OpModuleProcessed` marker: the mode and whether the module uses 16-bit floats.
pub fn read_marker(spirv: &[u32]) -> Option<(FloatMode, bool)> {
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
                let (word, f16) = match rest.split_once(':') {
                    Some((w, tail)) => (w, tail == "f16"),
                    None => (rest, false),
                };
                return FloatMode::from_word(u32::from_str_radix(word, 16).ok()?).map(|fm| (fm, f16));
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
    const GAME: FloatMode = FloatMode { mode: 0xC0, dx10_clamp: true, ieee: false, fp16_ovfl: false };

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

    fn vop1(name: &str) -> Vec<u32> {
        vec![(0x3F << 25) | (3 << 17) | (op(VOP1, name) << 9) | 257, END]
    }

    fn sopp(name: &str, simm: u32) -> Vec<u32> {
        vec![(0x17F << 23) | (op(SOPP, name) << 16) | simm, END]
    }

    fn sopk(name: &str, simm: u32) -> Vec<u32> {
        vec![(0xB << 28) | (op(SOPK, name) << 23) | (4 << 16) | simm, END]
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
            (FloatMode { ieee: true, ..GAME }, refusal::IEEE_MODE_1),
            (FloatMode { fp16_ovfl: true, ..GAME }, refusal::FP16_OVFL_1),
        ] {
            assert!(has_warning(&p, fm, name), "{fm:?} gives {name}");
        }
        for fm in [GAME, with(0xF0), with(0xF3), with(0x00)] {
            assert!(make(&p, Some(fm)).1.is_empty(), "{fm:?}");
        }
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
        assert!(has_warning(&fma(0, true), with(0xF0), refusal::CLAMP_UNSTATED));
        // (The VOP1 instruction in its VOP3 form, opcode 0x180 + the VOP1 opcode, with CLAMP.)
        let cvt_f16 = vec![(0x35 << 26) | ((0x180 + op(VOP1, "v_cvt_f16_f32")) << 16) | 3 | 1 << 15, 257, END];
        let cvt = |fm: FloatMode| make(&cvt_f16, Some(fm)).1;
        assert!(cvt(GAME).iter().any(|w| w.contains(refusal::CLAMP_UNSTATED)));
        assert!(cvt(with(0x00)).is_empty());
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
        assert!(has_warning(&sopk("s_getreg_b32", 1), GAME, refusal::MODE_GETREG));
        assert!(make(&sopk("s_setreg_b32", 2), Some(GAME)).1.is_empty(), "STATUS is not MODE");
        assert!(make(&sopp("s_denorm_mode", 0x3), None).1.is_empty());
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
        assert_eq!(FloatMode::from_rsrc1(Stage::Compute, 0x402c_0145 & !0), FloatMode { mode: 0xC0, dx10_clamp: true, ieee: false, fp16_ovfl: false });
        assert!(FloatMode::from_rsrc1(Stage::Fragment, 1 << 29).fp16_ovfl && !FloatMode::from_rsrc1(Stage::Fragment, 1 << 31).fp16_ovfl);
        assert!(FloatMode::from_rsrc1(Stage::Vertex, 1 << 31).fp16_ovfl && FloatMode::from_rsrc1(Stage::Compute, 1 << 26).fp16_ovfl);
    }
}
