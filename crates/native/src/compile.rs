//! The program compiler's first form (N3 v0, docs/NATIVE-DESIGN.md): each
//! title program translated once for the native binding model
//! (`rdna::translate::native`), with a spec made from the program and its
//! shader object alone, so one module serves every command of the program.
//!
//! What the spec takes from where:
//! - the stage, user-data count, wave size, compute group size and RSRC2:
//!   the shader object's registers and the code;
//! - pixel inputs: the object's SPI_PS_INPUT_ADDR and SPI_PS_IN_CONTROL;
//!   the interpolant mapping is the pipeline's (made with the vertex stage),
//!   so this first form maps input n to parameter n;
//! - pixel outputs: the object's SPI_SHADER_COL_FORMAT, render targets of
//!   float class (the pipeline's targets decide it later);
//! - buffers: device addresses, typed accesses with run-time formats
//!   (`FORMAT_RT`);
//! - images: the dimension of the program's first instruction on each, float
//!   class, colour views (classes and depth views the commands need come as
//!   per-program variants later, never per command).

use crate::shaderlib::{Kind, Object, Program};
use rdna::analysis::{Plan, ResKind};
use rdna::translate::{native, ImageDim, MrtSpec, NumClass, PsInput, ResSpec, Spec, Stage, FORMAT_RT};

/// Context registers the pixel spec reads, as dword indices from 0xA000.
const SPI_PS_INPUT_ADDR: u32 = 0x1B4;
const SPI_PS_IN_CONTROL: u32 = 0x1B6;
const SPI_SHADER_COL_FORMAT: u32 = 0x1C5;
const DB_SHADER_CONTROL: u32 = 0x203;

/// A program ready for its translation: decoded, analysed and specified.
pub struct Prepared {
    pub kind: Kind,
    pub insts: Vec<rdna::Inst>,
    pub plan: Plan,
    pub spec: Spec,
}

/// Program `pp`'s compared images (the 1D and 2D images its `image_sample*_c*` and
/// `image_gather4*_c*` instructions read) bound to depth views, as the executor's variants for
/// depth surfaces have them (`DEPTH_TAG`, compares on the GPU's sampler): the tools' form of
/// the runtime's code (`native-gpu pipe-stats` form `depth`, `native-compile --inspect --depth`).
pub fn compare_on_depth(pp: &mut Prepared) {
    use rdna::translate::{ImageDim as D, ResSpec};
    for i in &pp.insts {
        let Some(n) = i.name() else { continue };
        let Some(rest) = n.strip_prefix("image_sample").or_else(|| n.strip_prefix("image_gather4")) else { continue };
        if !rest.split('_').any(|x| x == "c") {
            continue;
        }
        if let Some(&(r, _)) = pp.plan.inst_res.get(&i.pc) {
            if let Some(ResSpec::Image { dim: D::D1 | D::D1Array | D::D2 | D::D2Array, depth, .. }) = pp.spec.resources.get_mut(r) {
                *depth = true;
            }
        }
    }
}

/// The dimension the program's instructions use on image resource `r`.
fn image_dim(insts: &[rdna::Inst], plan: &Plan, r: usize) -> ImageDim {
    for i in insts {
        if i.enc != rdna::Enc::Mimg {
            continue;
        }
        if plan.inst_res.get(&i.pc).is_some_and(|&(ri, _)| ri == r) {
            return match i.mimg_dim() {
                0 => ImageDim::D1,
                1 => ImageDim::D2,
                2 => ImageDim::D3,
                3 => ImageDim::Cube,
                4 => ImageDim::D1Array,
                5 => ImageDim::D2Array,
                6 => ImageDim::D2Msaa,
                7 => ImageDim::D2MsaaArray,
                _ => ImageDim::D2,
            };
        }
    }
    ImageDim::D2
}

/// The resources' specs of a program for the native binding model: typed
/// buffers with run-time formats, images by their instructions' dimension,
/// float class, colour views.
pub fn resources_for(insts: &[rdna::Inst], plan: &Plan) -> Vec<ResSpec> {
    plan.resources
        .iter()
        .enumerate()
        .map(|(i, r)| match r.kind {
            ResKind::Buffer => ResSpec::Buffer { format: if r.formatted { FORMAT_RT } else { 0 }, dst_sel: 0 },
            ResKind::Global => ResSpec::Global,
            ResKind::Sampler => ResSpec::Sampler,
            ResKind::Image | ResKind::ImageTable => {
                let dim = image_dim(insts, plan, i);
                // (A sampled image its instructions address in 3D: its 3D view when the T# is 3D,
                // else its 2D one, as main binds them (`ImageDim::D3OrD2`, main's `key_learned`).
                // The sky's scattering volumes' program (cf53a94883143a2c) samples a 4x4 2D
                // texture so: with a 3D variable alone it read a dummy's zeros and wrote NaN in
                // every texel, and the sky grew colour glows, run -223917.)
                let dim = if dim == ImageDim::D3 && r.kind == ResKind::Image && !r.written { ImageDim::D3OrD2 } else { dim };
                // (And one addressed as a cube: cube or 2D. The sky's scattering program samples a
                // 4x4 2D texture with cube addressing, and the depth pyramid is read so too: a
                // cube variable alone made dummies of zeros there, and the scattering volumes came
                // out NaN, the seed of the fog's NaN that spread, run -012545.)
                let dim = if dim == ImageDim::Cube && r.kind == ResKind::Image && !r.written { ImageDim::CubeOr2D } else { dim };
                ResSpec::Image { dim, class: NumClass::Float, depth: false }
            }
        })
        .collect()
}

/// The spec of a program for the native binding model.
pub fn native_spec(kind: Kind, obj: &Object, insts: &[rdna::Inst], plan: &Plan, code_base: u64) -> Result<Spec, String> {
    let stage = match kind {
        Kind::Compute => Stage::Compute,
        Kind::Pixel => Stage::Fragment,
        Kind::Ngg => Stage::Vertex,
        k => return Err(format!("stage {} is not compiled natively yet", k.name())),
    };
    let wave64 = !insts.iter().any(|i| i.name().is_some_and(|n| n.ends_with("_saveexec_b32") || n.ends_with("_wrexec_b32")));
    let cx = obj.cx_regs();
    let ctx = |r: u32| cx.iter().find(|&&(i, _)| i == r).map(|&(_, v)| v).unwrap_or(0);
    let resources = resources_for(insts, plan);
    let mut ps_inputs = Vec::new();
    let mut mrt = [MrtSpec::default(); 8];
    let mut ps_input_addr = 0;
    let mut early_tests = false;
    if stage == Stage::Fragment {
        ps_input_addr = ctx(SPI_PS_INPUT_ADDR);
        let n = (ctx(SPI_PS_IN_CONTROL) & 0x3F).min(32);
        for k in 0..n {
            ps_inputs.push(PsInput { param: k as u8, flat: false, default: None });
        }
        let col = ctx(SPI_SHADER_COL_FORMAT);
        for (m, slot) in mrt.iter_mut().enumerate() {
            let export = ((col >> (4 * m)) & 0xF) as u8;
            // (Integer exports go to integer targets; the 32-bit ones' class is the bound target's, float until the pipeline says.)
            *slot = MrtSpec { export_format: export, class: match export { 7 => 2, 8 => 1, _ => 0 } };
        }
        early_tests = ctx(DB_SHADER_CONTROL) & (1 << 12) != 0;
    }
    let mut s = native_spec_plain(stage);
    s.user_sgprs = obj.user_sgprs();
    s.user_base = kind.user_base();
    s.code_base = code_base;
    s.wave64 = wave64;
    s.ps_input_addr = ps_input_addr;
    s.ps_inputs = ps_inputs;
    s.mrt = mrt;
    if stage == Stage::Compute {
        s.cs_local_size = obj.threads();
        s.cs_rsrc2 = obj.rsrc2().unwrap_or(0);
    }
    s.resources = resources;
    s.early_tests = early_tests;
    // (The texture-streaming statistics measured where a program samples: only those programs'
    // translations change with it.)
    s.lod_stats = lod_stats_on() && insts.iter().any(|i| i.name().is_some_and(|n| n.starts_with("image_sample")));
    // (Stages share set 0: the pixel stage's bindings start where the runtime's do.)
    if stage == Stage::Fragment {
        s.binding_base = 32;
    }
    Ok(s)
}

/// The native modules measure the texture-streaming statistics the title reads (GetLodStats):
/// on unless `DS_NATIVE_LOD_STATS=0` (every bank then reported sampled at mip 0, which streams
/// every mip: the title's texture pool and the caches grew until memory ran short at the first
/// teleport or level load, 2026-11-30).
pub fn lod_stats_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_LOD_STATS").ok().as_deref() != Some("0"))
}

/// Whether the device made takes fragment barycentrics (`Gpu::new` sets it; true until a device
/// is made, the offline tools' form). A device without them (Intel's Arc A580 in main's issue
/// #58) refused every pixel program declaring them: their per-vertex reads then take the
/// interpolated inputs, a stand-in (NATIVE-HARDWARE.md 2; main drew them through a generated
/// geometry stage).
static BARYCENTRIC: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// Sets whether the device takes fragment barycentrics (`BARYCENTRIC`).
pub fn set_barycentric(on: bool) {
    BARYCENTRIC.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// The native binding model's spec of a stage before any program's facts:
/// structured control flow, registers as variables, buffers by device
/// address, the SGPR data's offset in the push constants, no write marks or
/// LOD statistics.
pub fn native_spec_plain(stage: Stage) -> Spec {
    Spec {
        stage,
        user_sgprs: 0,
        user_base: 0,
        code_base: 0,
        wave64: true,
        ps_input_addr: 0,
        ps_inputs: Vec::new(),
        barycentric: BARYCENTRIC.load(std::sync::atomic::Ordering::Relaxed),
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
        dom_nest: false,
        reg_vars: true,
        lane_guards: true,
        mip_views: true,
        lod_stats: false,
        lod_lean: false,
        early_tests: false,
        early_ok: false,
        per_lane: false,
        lane_votes: false,
        lockstep_off: false,
        sg_waves: false,
        wave_sg: false,
        sg_appends: false,
        known_active: true,
        smem_wide: false,
        lean_loads: false,
        exec_counts: false,
        smem_groups: false,
        hw_bounds: false,
        base_instance_sgpr: None,
        sgpr_pc: Some(rdna::translate::sgpr_pc_offset(stage)),
        addresses: true,
        batched: false,
        write_marks: false,
        marks_untouched: false,
        touch_test: false,
        mark_twice: false,
        touch_twice: false,
        part_twice: false,
        dep_loads: false,
        marks_part: false,
        marks_held: false,
        marks_call: false,
        sgpr_ubo: 0,
        gpu_loads: 0,
        gpu_res: 0,
        pt_linear: false,
        outlier: None,
        dyn_classes: false,
        dyn_sampled: false,
    }
}


/// Decodes, analyses and specifies a program of the library.
pub fn prepare(p: &Program) -> Result<Prepared, String> {
    let obj = Object::parse(&p.object).ok_or("no shader object")?;
    let kind = obj.kind();
    let start = obj.program_offset().unwrap_or(0) as usize / 4;
    let code = p.code.get(start..).ok_or("program offset past its code")?;
    let insts = rdna::decode_program(code).map_err(|e| e.0)?;
    let plan = rdna::analysis::analyze(&insts, obj.user_sgprs(), kind.user_base());
    let spec = native_spec(kind, &obj, &insts, &plan, 0)?;
    Ok(Prepared { kind, insts, plan, spec })
}

/// Translates a prepared program for the native binding model.
pub fn compile(p: &Prepared) -> Result<(rdna::translate::Output, native::Layout), String> {
    native::translate_native(&p.insts, &p.plan, &p.spec)
}
