//! A translation's SPIR-V as the driver gets it: the maximal-reconvergence and float-controls
//! declarations the device asks for (`module_modes`) and the session nonce (`DS_SPIRV_NONCE`,
//! `FORCE_NONCE`). `module_code_for_objects` is what the shader-object store hashes into a
//! record's `spirv_hash`. Moved out of `exec` unchanged (the store must not call the old core's
//! module); `exec::module_code` calls the same functions.

use std::sync::atomic::Ordering;

pub(in crate::gpu) fn module_code_for_objects(spirv: &[u32]) -> std::borrow::Cow<'_, [u32]> {
    apply_module_nonce(module_modes(spirv), module_nonce())
}

pub(in crate::gpu) fn module_modes(spirv: &[u32]) -> std::borrow::Cow<'_, [u32]> {
    let mut code = match super::vk::max_reconvergence().then(|| declare_max_reconvergence(spirv)).flatten() {
        Some(v) => std::borrow::Cow::Owned(v),
        None => std::borrow::Cow::Borrowed(spirv),
    };
    // A module that carries its own float mode (`rdna::translate::floatmode`) declares its own controls: the device-facing step adds only the
    // single-precision denormal mode, where the device offers it. A module without one (the old core's) takes the global declaration as before.
    if let Some((fm, used16)) = rdna::translate::floatmode::read_marker(&code) {
        if let Some(mode) = float_plan(fm, used16, &super::vk::float_facts()).ok().and_then(|p| p.denorm32) {
            if let Some(v) = declare_float_modes(&code, &[(mode as u32, 32)], 2) {
                code = std::borrow::Cow::Owned(v);
            }
        }
    } else if super::vk::nan_preserve() {
        if let Some(v) = declare_float_modes(&code, NAN_PRESERVE_MODES, super::vk::nan_preserve_widths()) {
            code = std::borrow::Cow::Owned(v);
        }
    }
    code
}

/// How independently a device lets a module set the denormal or rounding mode of each width (`VkShaderFloatControlsIndependence`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) enum Independence {
    /// Only the 32-bit width may differ from the others.
    Only32,
    All,
    /// All widths take one mode.
    None,
}

/// What a device offers (`VkPhysicalDeviceFloatControlsProperties`): per mode a mask of widths (bit 0: 16, bit 1: 32, bit 2: 64).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) struct FloatFacts {
    pub snz: u32,
    pub preserve: u32,
    pub flush: u32,
    pub rte: u32,
    pub rtz: u32,
    pub denorm_independence: Independence,
    pub rounding_independence: Independence,
}

impl FloatFacts {
    /// The facts as one number for a store's key: the widths each mode is offered at (3 bits each: signed zero / infinity / NaN preserve,
    /// denormal preserve, flush, RTE, RTZ) and the two independence members (2 bits each).
    pub(in crate::gpu) fn key(&self) -> u32 {
        let i = |x: Independence| match x {
            Independence::Only32 => 0,
            Independence::All => 1,
            Independence::None => 2,
        };
        self.snz | self.preserve << 3 | self.flush << 6 | self.rte << 9 | self.rtz << 12 | i(self.denorm_independence) << 15 | i(self.rounding_independence) << 17
    }

    /// Nothing offered (before a device is made, a unit test without one).
    pub(in crate::gpu) const NONE: FloatFacts =
        FloatFacts { snz: 0, preserve: 0, flush: 0, rte: 0, rtz: 0, denorm_independence: Independence::None, rounding_independence: Independence::None };
}

/// What a float-mode module needs of the device, and what the device-facing step adds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) struct FloatPlan {
    /// The single-precision denormal mode the module can declare on this device (flush for FP_DENORM 0, preserve for 3), None where the device
    /// offers neither: then the module's f32 denormals are left to the device (Vulkan: a module with no mode "may" flush them).
    pub denorm32: Option<rspirv::spirv::ExecutionMode>,
    /// The module asked for an f32 denormal mode the device does not offer.
    pub left_to_device: bool,
}

/// The modules whose f32 denormals were left to the device (the named row `float_denorm32_device_choice`: the owner's choice (c), 12-09), counted at
/// module load and printed in every census.
pub(in crate::gpu) static DENORM32_LEFT_TO_DEVICE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A float-mode module's requests against the device (Vulkan, `VkPhysicalDeviceFloatControlsProperties`: each `shader*` member says which widths
/// a module may declare for that mode; the independence members say whether widths may differ). The refusals are by name.
pub(in crate::gpu) fn float_plan(fm: rdna::translate::floatmode::FloatMode, used16: bool, d: &FloatFacts) -> Result<FloatPlan, &'static str> {
    use rdna::translate::floatmode::refusal;
    use rspirv::spirv::ExecutionMode as M;
    let rounding = |r: u8, bit: u32| if r == 3 { d.rtz & bit != 0 } else { d.rte & bit != 0 };
    if !rounding(fm.round32(), 2) || (used16 && !rounding(fm.round16_64(), 1)) {
        return Err(refusal::ROUND_UNOFFERED);
    }
    if d.snz & 2 == 0 || (used16 && d.snz & 1 == 0) {
        return Err(refusal::NAN_UNOFFERED);
    }
    if used16 {
        let ok = if fm.denorm16_64() == 3 { d.preserve & 1 != 0 } else { d.flush & 1 != 0 };
        if !ok {
            return Err(refusal::DENORM_UNOFFERED);
        }
        // 32-bit only independence lets f32 differ from f16; NONE makes every width one mode.
        if (fm.round32() != fm.round16_64() && d.rounding_independence == Independence::None)
            || (fm.denorm32() != fm.denorm16_64() && d.denorm_independence == Independence::None)
        {
            return Err(refusal::INDEPENDENCE_UNOFFERED);
        }
    }
    let (want, offered) = if fm.denorm32() == 3 { (M::DenormPreserve, d.preserve & 2 != 0) } else { (M::DenormFlushToZero, d.flush & 2 != 0) };
    // (FP_DENORM 1 and 2 never reach here: the translation refuses them.)
    Ok(FloatPlan { denorm32: offered.then_some(want), left_to_device: !offered })
}

/// The once-per-module device check of a float-mode module (`float_plan` over what the device reports it offers), at load. A module with no
/// float mode passes. Where the device offers no f32 denormal mode the module declares none and its f32 denormals are the device's: not a
/// refusal but the named row `float_denorm32_device_choice`, counted here and printed in every census (the owner's choice (c), 12-09). The
/// decision comes only from the device's own report, never from a vendor, id, name or driver version. Load time only: nothing per frame.
pub(in crate::gpu) fn float_check(spirv: &[u32]) -> Result<(), &'static str> {
    float_check_with(spirv, &super::vk::float_facts())
}

pub(in crate::gpu) fn float_check_with(spirv: &[u32], d: &FloatFacts) -> Result<(), &'static str> {
    let Some((fm, used16)) = rdna::translate::floatmode::read_marker(spirv) else { return Ok(()) };
    if float_plan(fm, used16, d)?.left_to_device {
        if DENORM32_LEFT_TO_DEVICE.fetch_add(1, Ordering::Relaxed) == 0 {
            crate::info!("float_denorm32_device_choice: this device offers neither f32 flush nor f32 preserve: modules declare no f32 denormal mode and their f32 denormals are the device's (counted per module loaded)");
        }
    }
    Ok(())
}

pub(in crate::gpu) fn fresh_module_nonce() -> u32 {
    let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(1, |d| d.as_nanos() as u64);
    (t ^ (t >> 32)) as u32 | 1
}

pub(in crate::gpu) fn module_nonce() -> Option<u32> {
    static NONCE: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    *NONCE.get_or_init(|| {
        // (`DS_SPIRV_NONCE=<hex>`: that nonce, so two sessions share one no
        // earlier session used: `--precompile-all` and the run after it.)
        let set = std::env::var("DS_SPIRV_NONCE").ok();
        if let Some(n) = set.as_deref().filter(|v| v.starts_with("0x")).and_then(|v| u32::from_str_radix(&v[2..], 16).ok()) {
            crate::warn!("gpu: DS_SPIRV_NONCE={n:#x}: shader modules carry that nonce (the driver's shader cache serves only sessions with it)");
            return Some(n | 1);
        }
        (FORCE_NONCE.load(Ordering::Relaxed) || set.as_deref() == Some("1")).then(|| {
            crate::warn!("gpu: DS_SPIRV_NONCE=1: shader modules carry a session nonce (the driver's shader cache misses)");
            fresh_module_nonce()
        })
    })
}

pub(in crate::gpu) fn apply_module_nonce(code: std::borrow::Cow<'_, [u32]>, nonce: Option<u32>) -> std::borrow::Cow<'_, [u32]> {
    match nonce {
        Some(n) if code.len() > 2 => {
            let mut v = code.into_owned();
            v[2] = n;
            std::borrow::Cow::Owned(v)
        }
        _ => code,
    }
}

/// The SPIR-V extension and execution mode of maximal reconvergence (`vk::max_reconvergence`).
const MAX_RECONV_EXT: &str = "SPV_KHR_maximal_reconvergence";
const EXEC_MODE_MAXIMALLY_RECONVERGES: u32 = 6023;

/// `spirv` with every entry point declaring `MaximallyReconvergesKHR` (and the extension), for
/// `vk::max_reconvergence`; None when it is not a module this can read or already declares it.
pub(in crate::gpu) fn declare_max_reconvergence(spirv: &[u32]) -> Option<Vec<u32>> {
    const OP_EXTENSION: u32 = 10;
    const OP_MEMORY_MODEL: u32 = 14;
    const OP_ENTRY_POINT: u32 = 15;
    const OP_EXECUTION_MODE: u32 = 16;
    const OP_CAPABILITY: u32 = 17;
    const OP_EXECUTION_MODE_ID: u32 = 331;
    if spirv.len() < 5 || spirv[0] != 0x0723_0203 {
        return None;
    }
    // (Where the extension goes: after the capabilities and extensions; the modes: after the
    // entry points and the modes already declared.)
    let (mut ext_at, mut mode_at) = (None, None);
    let mut entries = Vec::new();
    let mut i = 5;
    while i < spirv.len() {
        let (wc, op) = ((spirv[i] >> 16) as usize, spirv[i] & 0xffff);
        if wc == 0 || i + wc > spirv.len() {
            return None;
        }
        match op {
            OP_CAPABILITY => ext_at = Some(i + wc),
            OP_EXTENSION => {
                let s: Vec<u8> = spirv[i + 1..i + wc].iter().flat_map(|w| w.to_le_bytes()).take_while(|&b| b != 0).collect();
                if s == MAX_RECONV_EXT.as_bytes() {
                    return None;
                }
                ext_at = Some(i + wc);
            }
            OP_MEMORY_MODEL => mode_at = Some(i + wc),
            OP_ENTRY_POINT => {
                if wc < 3 {
                    return None;
                }
                entries.push(spirv[i + 2]);
                mode_at = Some(i + wc);
            }
            OP_EXECUTION_MODE | OP_EXECUTION_MODE_ID => {
                if wc >= 3 && spirv[i + 2] == EXEC_MODE_MAXIMALLY_RECONVERGES {
                    return None;
                }
                mode_at = Some(i + wc);
            }
            // (The debug, annotation and type sections follow: nothing more to find.)
            _ if mode_at.is_some() => break,
            _ => {}
        }
        i += wc;
    }
    let (ext_at, mode_at) = (ext_at?, mode_at?);
    if entries.is_empty() || ext_at > mode_at {
        return None;
    }
    let mut name: Vec<u8> = MAX_RECONV_EXT.as_bytes().to_vec();
    name.push(0);
    while name.len() % 4 != 0 {
        name.push(0);
    }
    let words: Vec<u32> = name.chunks(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let mut out = Vec::with_capacity(spirv.len() + 1 + words.len() + 3 * entries.len());
    out.extend_from_slice(&spirv[..ext_at]);
    out.push(((1 + words.len() as u32) << 16) | OP_EXTENSION);
    out.extend_from_slice(&words);
    out.extend_from_slice(&spirv[ext_at..mode_at]);
    for f in entries {
        out.extend_from_slice(&[(3 << 16) | OP_EXECUTION_MODE, f, EXEC_MODE_MAXIMALLY_RECONVERGES]);
    }
    out.extend_from_slice(&spirv[mode_at..]);
    Some(out)
}

/// `SignedZeroInfNanPreserve` for 16-, 32- and 64-bit floats (`vk::nan_preserve`).
pub(in crate::gpu) const NAN_PRESERVE_MODES: &[(u32, u32)] = &[
    (rspirv::spirv::ExecutionMode::SignedZeroInfNanPreserve as u32, 16),
    (rspirv::spirv::ExecutionMode::SignedZeroInfNanPreserve as u32, 32),
    (rspirv::spirv::ExecutionMode::SignedZeroInfNanPreserve as u32, 64),
];

/// The module with the float-controls modes declared for each entry point (the capabilities, the
/// extension and the execution modes), or None when it does not parse as expected. `widths` (bit 0:
/// 16, bit 1: 32, bit 2: 64) are the widths the device lets a module declare; a 16- or 64-bit mode
/// is also left out of a module without that float type.
pub(in crate::gpu) fn declare_float_modes(spirv: &[u32], modes: &[(u32, u32)], widths: u32) -> Option<Vec<u32>> {
    use rspirv::spirv::{Capability as C, ExecutionMode as M};
    const OP_EXTENSION: u32 = 10;
    const OP_MEMORY_MODEL: u32 = 14;
    const OP_ENTRY_POINT: u32 = 15;
    const OP_EXECUTION_MODE: u32 = 16;
    const OP_CAPABILITY: u32 = 17;
    const OP_EXECUTION_MODE_ID: u32 = 331;
    const EXT: &str = "SPV_KHR_float_controls";
    if spirv.len() < 5 || spirv[0] != 0x0723_0203 {
        return None;
    }
    let (mut cap_at, mut ext_at, mut mode_at) = (None, None, None);
    let mut caps = Vec::new();
    let mut has_ext = false;
    let mut entries = Vec::new();
    let mut i = 5;
    while i < spirv.len() {
        let (wc, op) = ((spirv[i] >> 16) as usize, spirv[i] & 0xffff);
        if wc == 0 || i + wc > spirv.len() {
            return None;
        }
        match op {
            OP_CAPABILITY => {
                caps.push(spirv[i + 1]);
                cap_at = Some(i + wc);
                ext_at = Some(i + wc);
            }
            OP_EXTENSION => {
                let s: Vec<u8> = spirv[i + 1..i + wc].iter().flat_map(|w| w.to_le_bytes()).take_while(|&b| b != 0).collect();
                has_ext |= s == EXT.as_bytes();
                ext_at = Some(i + wc);
            }
            OP_MEMORY_MODEL => mode_at = Some(i + wc),
            OP_ENTRY_POINT => {
                if wc < 3 {
                    return None;
                }
                entries.push(spirv[i + 2]);
                mode_at = Some(i + wc);
            }
            OP_EXECUTION_MODE | OP_EXECUTION_MODE_ID => mode_at = Some(i + wc),
            _ if mode_at.is_some() => break,
            _ => {}
        }
        i += wc;
    }
    let (cap_at, ext_at, mode_at) = (cap_at?, ext_at?, mode_at?);
    if entries.is_empty() || !(cap_at <= ext_at && ext_at <= mode_at) {
        return None;
    }
    let width_bit = |w: u32| match w {
        16 => 1,
        32 => 2,
        _ => 4,
    };
    let typed = |w: u32| match w {
        16 => caps.contains(&(C::Float16 as u32)),
        64 => caps.contains(&(C::Float64 as u32)),
        _ => true,
    };
    let modes: Vec<(u32, u32)> = modes.iter().copied().filter(|&(_, w)| widths & width_bit(w) != 0 && typed(w)).collect();
    if modes.is_empty() {
        return None;
    }
    let modes = &modes[..];
    let cap_of = |m: u32| -> u32 {
        match m {
            x if x == M::DenormPreserve as u32 => C::DenormPreserve as u32,
            x if x == M::DenormFlushToZero as u32 => C::DenormFlushToZero as u32,
            x if x == M::SignedZeroInfNanPreserve as u32 => C::SignedZeroInfNanPreserve as u32,
            x if x == M::RoundingModeRTE as u32 => C::RoundingModeRTE as u32,
            _ => C::RoundingModeRTZ as u32,
        }
    };
    let mut new_caps: Vec<u32> = Vec::new();
    for &(m, _) in modes {
        let c = cap_of(m);
        if !caps.contains(&c) && !new_caps.contains(&c) {
            new_caps.push(c);
        }
    }
    let version = ((spirv[1] >> 16) & 0xff, (spirv[1] >> 8) & 0xff);
    let need_ext = !has_ext && version < (1, 4);
    let mut out = Vec::with_capacity(spirv.len() + 2 * new_caps.len() + 8 + 4 * modes.len() * entries.len());
    out.extend_from_slice(&spirv[..cap_at]);
    for c in &new_caps {
        out.extend_from_slice(&[(2 << 16) | OP_CAPABILITY, *c]);
    }
    out.extend_from_slice(&spirv[cap_at..ext_at]);
    if need_ext {
        let mut name: Vec<u8> = EXT.as_bytes().to_vec();
        name.push(0);
        while name.len() % 4 != 0 {
            name.push(0);
        }
        let words: Vec<u32> = name.chunks(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        out.push(((1 + words.len() as u32) << 16) | OP_EXTENSION);
        out.extend_from_slice(&words);
    }
    out.extend_from_slice(&spirv[ext_at..mode_at]);
    for &f in &entries {
        for &(m, w) in modes {
            out.extend_from_slice(&[(4 << 16) | OP_EXECUTION_MODE, f, m, w]);
        }
    }
    out.extend_from_slice(&spirv[mode_at..]);
    Some(out)
}

/// Modules carry the session nonce whatever `DS_SPIRV_NONCE` says
/// (`--compile-bench`; set before the first module is made).
pub(in crate::gpu) static FORCE_NONCE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[cfg(test)]
mod float_tests {
    use super::*;
    use rdna::translate::floatmode::{refusal, FloatMode};
    use rspirv::spirv::ExecutionMode as M;

    /// A made-up report of a device that offers f32 flush: signed zero, infinity and NaN preserve, denormal preserve and flush and RTE at every
    /// width, RTZ at 32 and 64 only, every width independent.
    const OFFERS_FLUSH: FloatFacts = FloatFacts { snz: 7, preserve: 7, flush: 7, rte: 7, rtz: 6, denorm_independence: Independence::All, rounding_independence: Independence::All };

    /// A made-up report of a device that offers neither f32 flush nor f32 preserve: denormal preserve at 16 only, no flush, RTE at every
    /// width, RTZ at 32 and 64, every width independent.
    const OFFERS_NEITHER: FloatFacts = FloatFacts { snz: 7, preserve: 1, flush: 0, rte: 7, rtz: 6, denorm_independence: Independence::All, rounding_independence: Independence::All };

    /// The second device report of the vulkaninfo file (the one with the integrated graphics, lines 3125 to 3141): every mode at every width,
    /// denormBehaviorIndependence and roundingModeIndependence 32_BIT_ONLY.
    const OFFERS_EVERYTHING_32_BIT_ONLY: FloatFacts =
        FloatFacts { snz: 7, preserve: 7, flush: 7, rte: 7, rtz: 7, denorm_independence: Independence::Only32, rounding_independence: Independence::Only32 };

    /// The game's value (FLOAT_MODE 192, DX10_CLAMP 1).
    const GAME: FloatMode = FloatMode { mode: 0xC0, dx10_clamp: true, ieee: false, fp16_ovfl: false };

    /// A module of a float-mode program, as the store lowers a compute program (`native_spec` with the header's RSRC1).
    fn module(mode: FloatMode, f16: bool) -> Vec<u32> {
        use crate::gpu::native_pass::direct::store::compute::{native_spec, ComputeRegs};
        let regs = ComputeRegs { rsrc1: 0, rsrc2: 0, num_thread: [64, 1, 1] };
        let mut spec = native_spec(&regs, true, Vec::new());
        spec.float_mode = Some(mode);
        // v_cvt_f16_f32 v3, v1 (an f16 conversion makes the module use 16-bit floats) or s_endpgm alone.
        let words: Vec<u32> = if f16 { vec![(0x3F << 25) | (3 << 17) | (0xa << 9) | 257, 0xBF81_0000] } else { vec![0xBF81_0000] };
        let code = rdna::decode_program(&words).unwrap();
        let plan = rdna::analysis::analyze(&code, 0, 0);
        let out = rdna::translate::translate(&code, &plan, &spec).unwrap();
        assert!(out.warnings.is_empty(), "{:?}", out.warnings);
        out.spirv
    }

    /// The device check over made-up reports: each decision comes from what the report offers. A request the report does not offer is refused
    /// by name (no RTZ at 16, no signed zero / infinity / NaN preserve, no 16-bit preserve, widths that cannot differ); where it offers f32 flush
    /// the module's f32 mode is declared, where it offers neither the module declares none and the row is counted, not refused.
    #[test]
    fn the_device_check_follows_what_the_device_reports_it_offers() {
        let left = FloatPlan { denorm32: None, left_to_device: true };
        // A device that offers neither: the game's mode (f32 flush, f16 preserve) is declared at 16 only and the f32 row is the device's.
        assert_eq!(float_plan(GAME, true, &OFFERS_NEITHER), Ok(left));
        assert_eq!(float_plan(GAME, false, &OFFERS_NEITHER), Ok(left));
        // A device that offers flush: f32 flush declared, no row.
        assert_eq!(float_plan(GAME, true, &OFFERS_FLUSH), Ok(FloatPlan { denorm32: Some(M::DenormFlushToZero), left_to_device: false }));
        // The AMD report: flush offered, f32 differing from f16 allowed by 32_BIT_ONLY.
        assert_eq!(
            float_plan(GAME, true, &OFFERS_EVERYTHING_32_BIT_ONLY),
            Ok(FloatPlan { denorm32: Some(M::DenormFlushToZero), left_to_device: false })
        );
        // f32 preserve (FP_DENORM 3): declared where offered, the device's row where not.
        let preserve = FloatMode { mode: 0xF0, ..GAME };
        assert_eq!(float_plan(preserve, true, &OFFERS_EVERYTHING_32_BIT_ONLY), Ok(FloatPlan { denorm32: Some(M::DenormPreserve), left_to_device: false }));
        assert_eq!(float_plan(preserve, false, &OFFERS_FLUSH), Ok(FloatPlan { denorm32: Some(M::DenormPreserve), left_to_device: false }));
        assert_eq!(float_plan(preserve, true, &OFFERS_NEITHER), Ok(left));
        // RTZ at 16 (round16_64 = 3) is not offered by two of the reports and is by the third; an f32-only module does not ask for it.
        let rtz16 = FloatMode { mode: 0xCC, ..GAME };
        assert_eq!(float_plan(rtz16, true, &OFFERS_NEITHER), Err(refusal::ROUND_UNOFFERED));
        assert_eq!(float_plan(rtz16, true, &OFFERS_FLUSH), Err(refusal::ROUND_UNOFFERED));
        assert!(float_plan(rtz16, true, &OFFERS_EVERYTHING_32_BIT_ONLY).is_ok());
        assert!(float_plan(rtz16, false, &OFFERS_NEITHER).is_ok());
        assert!(float_plan(FloatMode { mode: 0xC3, ..GAME }, false, &OFFERS_NEITHER).is_ok(), "RTZ at 32 is offered");
        // Signed zero, infinity and NaN preserve at a width the module uses.
        assert_eq!(float_plan(GAME, true, &FloatFacts { snz: 5, ..OFFERS_NEITHER }), Err(refusal::NAN_UNOFFERED));
        assert_eq!(float_plan(GAME, false, &FloatFacts { snz: 0, ..OFFERS_NEITHER }), Err(refusal::NAN_UNOFFERED));
        // Denormal preserve at 16 for the game's f16 mode.
        assert_eq!(float_plan(GAME, true, &FloatFacts { preserve: 0, ..OFFERS_NEITHER }), Err(refusal::DENORM_UNOFFERED));
        // f32 flush differing from f16 preserve needs independent widths.
        assert_eq!(float_plan(GAME, true, &FloatFacts { denorm_independence: Independence::None, ..OFFERS_FLUSH }), Err(refusal::INDEPENDENCE_UNOFFERED));
        assert_eq!(float_plan(GAME, false, &FloatFacts { denorm_independence: Independence::None, ..OFFERS_FLUSH }).map(|p| p.left_to_device), Ok(false));
        // The key of a store: two reports that offer different things have different keys; one report, one key.
        let keys = [OFFERS_FLUSH.key(), OFFERS_NEITHER.key(), OFFERS_EVERYTHING_32_BIT_ONLY.key()];
        assert!(keys[0] != keys[1] && keys[1] != keys[2] && keys[0] != keys[2], "{keys:?}");
        assert_eq!(OFFERS_FLUSH.key(), FloatFacts { ..OFFERS_FLUSH }.key());
    }

    /// The module's own check: a request read back from the module is refused by name where the report does not offer it, and where the
    /// report offers no f32 denormal mode the named row is counted and the module passes; where it offers one nothing is counted.
    #[test]
    fn the_f32_denormal_row_is_counted_not_refused() {
        let f16 = module(GAME, true);
        assert_eq!(float_check_with(&f16, &FloatFacts { snz: 5, ..OFFERS_NEITHER }), Err(refusal::NAN_UNOFFERED));
        let m = module(GAME, false);
        let before = DENORM32_LEFT_TO_DEVICE.load(Ordering::Relaxed);
        assert_eq!(float_check_with(&m, &OFFERS_NEITHER), Ok(()));
        assert!(DENORM32_LEFT_TO_DEVICE.load(Ordering::Relaxed) > before, "counted");
        let after = DENORM32_LEFT_TO_DEVICE.load(Ordering::Relaxed);
        assert_eq!(float_check_with(&m, &OFFERS_FLUSH), Ok(()));
        assert_eq!(float_check_with(&m, &OFFERS_EVERYTHING_32_BIT_ONLY), Ok(()));
        assert!(DENORM32_LEFT_TO_DEVICE.load(Ordering::Relaxed) >= after, "no row where the device offers the mode");
        // A module with no float mode (the old core's) is not checked.
        let words = [0xBF81_0000u32];
        let code = rdna::decode_program(&words).unwrap();
        let plan = rdna::analysis::analyze(&code, 0, 0);
        let regs = crate::gpu::native_pass::direct::store::compute::ComputeRegs { rsrc1: 0, rsrc2: 0, num_thread: [64, 1, 1] };
        let mut spec = crate::gpu::native_pass::direct::store::compute::native_spec(&regs, true, Vec::new());
        spec.float_mode = None;
        let plain = rdna::translate::translate(&code, &plan, &spec).unwrap().spirv;
        assert_eq!(float_check_with(&plain, &FloatFacts::NONE), Ok(()));
    }

    /// The device-facing step adds only the f32 denormal mode, where the device offers it, to the module's own declarations (no duplicate of what
    /// the module declares; the module still loads and keeps its request).
    #[test]
    fn a_device_that_offers_f32_flush_gets_it_declared_once() {
        let m = module(GAME, true);
        let out = declare_float_modes(&m, &[(M::DenormFlushToZero as u32, 32)], 2).expect("declared");
        let loaded = rspirv::dr::load_words(&out).expect("a module");
        let modes: Vec<(M, u32)> = loaded
            .execution_modes
            .iter()
            .filter_map(|i| match (&i.operands[1], i.operands.get(2)) {
                (rspirv::dr::Operand::ExecutionMode(x), Some(rspirv::dr::Operand::LiteralBit32(w))) if *x != M::LocalSize => Some((*x, *w)),
                _ => None,
            })
            .collect();
        assert_eq!(modes.iter().filter(|m| **m == (M::DenormFlushToZero, 32)).count(), 1, "{modes:?}");
        assert!(modes.contains(&(M::RoundingModeRTE, 32)) && modes.contains(&(M::SignedZeroInfNanPreserve, 32)) && modes.contains(&(M::DenormPreserve, 16)));
        assert!(rdna::translate::floatmode::read_marker(&out).is_some(), "the request stays readable");
    }
}
