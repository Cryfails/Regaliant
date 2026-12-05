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
    if super::vk::nan_preserve() {
        if let Some(v) = declare_float_modes(&code, NAN_PRESERVE_MODES, super::vk::nan_preserve_widths()) {
            code = std::borrow::Cow::Owned(v);
        }
    }
    code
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
