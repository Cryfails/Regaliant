//! The float-mode census of a store build (mechanism FloatMode): each stage RSRC1 value over every program the build sees, printed in the
//! build's output, and the programs whose recorded float mode (the translation's own) differs from the header's RSRC1 or whose f32 denormal
//! mode the device does not offer (the named row `float_denorm32_device_choice`). Read-only, once per build; nothing here runs per frame.

use super::{compute::ComputeRegs, Program, StageRecord};
use rdna::translate::floatmode::{refusal, FloatMode};
use rdna::translate::Stage;
use std::collections::BTreeMap;
use std::sync::Mutex;

#[derive(Default)]
struct Census {
    /// (stage, RSRC1) -> programs.
    by_value: BTreeMap<(&'static str, u32), u32>,
    /// Stages whose header has no RSRC1 of its stage.
    missing: u32,
    /// Stages whose spec's float mode is not the header's RSRC1.
    differs: u32,
    /// Stages whose request for f32 denormals the device offers no mode for.
    left_to_device: u32,
    stages: u32,
    /// The translated modules with at least one CLAMP instruction whose result's output denormals are enabled (by a hash of the module's
    /// words, so a module the build translates twice counts once): the module's count of such instructions.
    clamp_modules: BTreeMap<u64, u32>,
}

static CENSUS: Mutex<Option<Census>> = Mutex::new(None);

/// The RSRC1 pair of a record header: SH pairs follow the CX pairs after the 0x1e fixed bytes (`ComputeRegs::sh_pairs`' layout, the one
/// `wholeset::file_header` makes for every stage); `pair` is the SH dword index of the stage's RSRC1.
fn header_rsrc1(header: &[u8], pair: u32) -> Option<u32> {
    let cx = usize::from(*header.get(0x1b)?);
    let sh = usize::from(*header.get(0x1c)?);
    let pairs = header.get(0x1e + 8 * cx..0x1e + 8 * cx + 8 * sh)?;
    let mut found = pairs
        .chunks_exact(8)
        .filter(|p| u32::from_le_bytes(p[..4].try_into().unwrap()) == pair)
        .map(|p| u32::from_le_bytes(p[4..].try_into().unwrap()));
    match (found.next(), found.next()) {
        (Some(v), None) => Some(v),
        _ => None,
    }
}

fn note(c: &mut Census, label: &'static str, stage: Stage, rsrc1: Option<u32>, spec_mode: Option<FloatMode>) {
    c.stages += 1;
    let Some(v) = rsrc1 else {
        c.missing += 1;
        return;
    };
    *c.by_value.entry((label, v)).or_default() += 1;
    let from_header = FloatMode::from_rsrc1(stage, v);
    // The spec's mode also carries the stage's RSRC2 EXCP_EN (`FloatMode::excp_en`), which RSRC1 does not hold: the fields of RSRC1 are compared.
    if spec_mode.is_some_and(|m| (FloatMode { excp_en: 0, ..m }) != from_header) {
        c.differs += 1;
    }
    if crate::gpu::spirv_code::denorm32_left(from_header, &crate::gpu::vk::float_facts()) {
        c.left_to_device += 1;
    }
}

fn stage_note(label: &'static str, stage: Stage, pair: u32, rec: &StageRecord) {
    let spec_mode = rec.key_spec().ok().and_then(|s| s.float_mode);
    let rsrc1 = header_rsrc1(&rec.header, pair);
    let mut g = CENSUS.lock().unwrap_or_else(|e| e.into_inner());
    note(g.get_or_insert_with(Census::default), label, stage, rsrc1, spec_mode);
}

/// A module the build translated (any stage): the census row `clamp_with_out_denorm`, from the count its marker carries. A module with none
/// costs one scan of its leading words; nothing here runs per frame.
pub(super) fn note_module(spirv: &[u32]) {
    let n = rdna::translate::floatmode::clamp_out_denorm_count(spirv);
    if n == 0 {
        return;
    }
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    spirv.hash(&mut h);
    let mut g = CENSUS.lock().unwrap_or_else(|e| e.into_inner());
    g.get_or_insert_with(Census::default).clamp_modules.insert(h.finish(), n);
}

/// A graphics program as the build reads it: its vertex (NGG, RSRC1_GS) and pixel (RSRC1_PS) stage.
pub(super) fn note_graphics(p: &Program) {
    stage_note("rsrc1_gs", Stage::Vertex, 0x8a, &p.vs);
    if let Some(ps) = &p.ps {
        stage_note("rsrc1_ps", Stage::Fragment, 0x0a, ps);
    }
}

/// A compute program as the build reads it (COMPUTE_PGM_RSRC1).
pub(super) fn note_compute(header: &[u8]) {
    let regs = ComputeRegs::read(header);
    let mut g = CENSUS.lock().unwrap_or_else(|e| e.into_inner());
    let c = g.get_or_insert_with(Census::default);
    match regs {
        Ok(r) => note(c, "compute_pgm_rsrc1", Stage::Compute, Some(r.rsrc1), Some(r.float_mode())),
        Err(_) => note(c, "compute_pgm_rsrc1", Stage::Compute, None, None),
    }
}

/// The census as lines for the build's output: every RSRC1 value with its fields and count, the header-missing and differs counts (a header
/// without its stage's RSRC1 is the refusal `float_mode_header_missing`), and the f32 denormal row.
pub(super) fn lines() -> Vec<String> {
    let g = CENSUS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(c) = g.as_ref() else {
        return vec!["A7 FLOAT_MODE_CENSUS stages=0".into(), format!("A7 FLOAT_CLAMP {}=0 modules=0", refusal::CLAMP_WITH_OUT_DENORM)];
    };
    let stage_of = |label: &str| match label {
        "rsrc1_ps" => Stage::Fragment,
        "compute_pgm_rsrc1" => Stage::Compute,
        _ => Stage::Vertex,
    };
    let mut out = vec![format!("A7 FLOAT_MODE_CENSUS stages={} {}={} header_differs_from_spec={}", c.stages, refusal::HEADER_MISSING, c.missing, c.differs)];
    for (&(label, v), n) in &c.by_value {
        let m = FloatMode::from_rsrc1(stage_of(label), v);
        out.push(format!(
            "A7 FLOAT_MODE_VALUE {label}={v:#010x} stages={n} FLOAT_MODE={} DX10_CLAMP={} IEEE_MODE={} FP16_OVFL={}",
            m.mode,
            u8::from(m.dx10_clamp),
            u8::from(m.ieee),
            u8::from(m.fp16_ovfl)
        ));
    }
    let d = crate::gpu::vk::float_facts();
    out.push(format!(
        "A7 FLOAT_DENORM32 {}={} (stages asking for an f32 denormal mode this device offers none for; device offers f32 flush={} preserve={})",
        refusal::DENORM32_DEVICE_CHOICE,
        c.left_to_device,
        d.flush & 2 != 0,
        d.preserve & 2 != 0
    ));
    out.push(format!(
        "A7 FLOAT_CLAMP {}={} modules={} (instructions with CLAMP whose result's output denormals are enabled; applied as everywhere, RDNA 2 ISA 6.5)",
        refusal::CLAMP_WITH_OUT_DENORM,
        c.clamp_modules.values().sum::<u32>(),
        c.clamp_modules.len()
    ));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A module header and one `OpModuleProcessed` word run carrying `text` (the marker the translation writes).
    fn module_with_marker(text: &str) -> Vec<u32> {
        let mut bytes = text.as_bytes().to_vec();
        bytes.push(0);
        while bytes.len() % 4 != 0 {
            bytes.push(0);
        }
        let mut words = vec![0x0723_0203, 0x0001_0500, 0, 1, 0];
        words.push((1 + bytes.len() as u32 / 4) << 16 | 330);
        words.extend(bytes.chunks(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])));
        words
    }

    fn clamp_row() -> (u32, u32) {
        let line = lines().into_iter().find(|l| l.starts_with("A7 FLOAT_CLAMP")).expect("the clamp row is always printed");
        let field = |key: &str| line.split_whitespace().find_map(|t| t.strip_prefix(key)).and_then(|v| v.parse().ok()).unwrap();
        (field("clamp_with_out_denorm="), field("modules="))
    }

    /// The census row `clamp_with_out_denorm`: a module whose marker carries a count adds it once (a module translated twice counts once); a module
    /// with none, with a marker without the count, or with no marker adds nothing.
    #[test]
    fn the_clamp_row_counts_each_module_once() {
        let (n0, m0) = clamp_row();
        note_module(&module_with_marker("float_mode:1c0:f16"));
        note_module(&module_with_marker("float_mode:1c0"));
        note_module(&[0x0723_0203, 0x0001_0500, 0, 1, 0]);
        assert_eq!(clamp_row(), (n0, m0));
        let two = module_with_marker("float_mode:1c0:f16:clamp_with_out_denorm=2");
        note_module(&two);
        note_module(&two);
        assert_eq!(clamp_row(), (n0 + 2, m0 + 1));
    }
}
