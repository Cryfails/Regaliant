//! `Modes`: the translation modes the engine declares, decided only by what the device offers (owner G372, G374, G375 a).
//!
//! One translation runs on every device. Nothing here reads a vendor id, a device id, a device name, a driver id or version, or one
//! program's hash: [`modes`] is a pure function of the device's report ([`Offer`]) and the float controls it reports
//! ([`FloatFacts`], which `offer::Report` does not carry yet). A device that offers a mode gets it declared; a device that does
//! not gets a named fallback or a named refusal for the modules that need it ([`reconvergence_refusal`]). The modes' digest
//! ([`Modes::digest`]) is part of every store's key, so a store built where a device offered other modes is never used on this
//! one (G374 c).
//!
//! The lane modes of the old core (per lane, lane votes, lockstep off, subgroup waves, per-subgroup appends) are gone on every
//! device: they read lanes a subgroup has masked off and rely on invocations coming back together, which no device report can
//! promise (the native compute spec never took them).
//!
//! A module with a cross-lane operation (or a subgroup-size built-in) is written for 32-lane subgroups: where the device's default
//! size is not 32, its stage must be one the device can give 32 ([`Modes::subgroup32`]); otherwise the module is refused by name
//! ([`REFUSAL_SUBGROUP_SIZE`]), never run in subgroups of the device's choice.
//!
//! Tests on made-up reports: a device that offers everything, one that offers nothing, the second device of the reference
//! machine's report and its first, the withhold names, and the subgroup size rule (a device that offers 32 for graphics, one for
//! compute only, one with no size control, and one whose default is 32 where nothing changes).
//!
//! Cost: [`modes`] runs once at device creation. [`current`] is one `OnceLock` read. [`Modes::needs_reconvergence_declared`] and
//! [`reconvergence_refusal`] scan one module's words once per translation or shader object creation (never per draw or
//! dispatch); the withhold names are read once per process.

use super::offer::{Offer, Report};
use super::spirv_code::FloatFacts;
use ash::vk;
use std::sync::OnceLock;

/// The refusal for a module whose subgroup operations run after its invocations may have diverged, on a device that does not offer
/// maximal reconvergence (`VK_KHR_shader_maximal_reconvergence` with `shaderMaximalReconvergence` and, which the extension
/// requires, `shaderSubgroupUniformControlFlow`): Vulkan's "Shader Execution" promises such a module's subgroup operations that
/// the invocations of a subgroup are together at a structured merge only to a module that declares `MaximallyReconvergesKHR`.
pub const REFUSAL_RECONVERGENCE: &str = "reconvergence_not_offered";

/// The refusal for a module with a cross-lane operation (or a subgroup-size dependent built-in) written for 32-lane subgroups, in a
/// stage the device cannot run in 32-lane subgroups: its default subgroup size (`subgroupSize`) is not 32 and the stage is not one
/// that `requiredSubgroupSizeStages` lists with `subgroupSizeControl` and 32 within `minSubgroupSize..=maxSubgroupSize`
/// ([`Modes::subgroup32`]). Where the device can give the stage 32, the pipeline requires it (the existing required-size path) and
/// nothing is refused. Vulkan, `VkPhysicalDeviceSubgroupProperties::subgroupSize`: "the default number of invocations in each
/// subgroup"; `VkPhysicalDeviceSubgroupSizeControlProperties::requiredSubgroupSizeStages`: "the shader stages that support
/// specifying a subgroup size" (specification text as the registry's property descriptions give it).
pub const REFUSAL_SUBGROUP_SIZE: &str = "subgroup_size_not_offered_for_stage";

/// What the translation declares on this device, from what the device offers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Modes {
    /// Modules whose subgroup operations run after a divergence declare `MaximallyReconvergesKHR` (the device offers the
    /// extension and both features it needs).
    pub max_reconv: bool,
    /// The widths a module without its own float mode (the old core's, the engine's kernels) declares `SignedZeroInfNanPreserve`
    /// for (bit 0: 16, bit 1: 32, bit 2: 64): every width the device offers, when it offers 32.
    pub nan_preserve: u32,
    /// The stages whose pipelines require a 32-lane subgroup: where the device's default is not 32 and it lets a pipeline require
    /// 32 (`subgroupSizeControl`, 32 within its minimum and maximum), the stages it lists in `requiredSubgroupSizeStages`.
    pub subgroup32: vk::ShaderStageFlags,
    /// Compute pipelines can require full 32-lane subgroups (lane identity programs need it).
    pub compute_full32: bool,
    /// The device's default subgroup size (`subgroupSize`) is not 32: a stage not in [`Modes::subgroup32`] then runs in subgroups of
    /// the device's choice, and a module with a cross-lane operation in such a stage is refused ([`REFUSAL_SUBGROUP_SIZE`]). False
    /// where the default is 32 (nothing to require) and for [`Modes::NONE`].
    pub subgroup_default_not_32: bool,
    /// What the device offers for float controls and shader types (`FloatFacts::key`).
    pub float_controls: u32,
    /// Pixel stages whose program writes memory under a Z_ORDER that tests early and late declare `EarlyAndLateFragmentTestsAMD` (the
    /// device offers VK_AMD_shader_early_and_late_fragment_tests and its feature `shaderEarlyAndLateFragmentTests`). Where it does not
    /// the named fallback is `EarlyFragmentTests` when the program cannot change the late test, else the late tests, counted
    /// (`ps_store_late_fallback`; `targets::ps_order`).
    pub early_and_late: bool,
    /// Primitive ordered pixel shading (DB_SHADER_CONTROL.PRIMITIVE_ORDERED_PIXEL_SHADER) is declared as Vulkan's pixel interlock
    /// (`PixelInterlockOrderedEXT` with begin and end around the program): the device offers VK_EXT_fragment_shader_interlock and its
    /// feature `fragmentShaderPixelInterlock`. Where it does not the named fallback is the plain order, counted
    /// (`ps_overlap_order_unoffered`; `targets::pops_form`), owner G391.
    pub pixel_interlock: bool,
    /// The LOD feedback of the fixed layout, offered to each stage kind (vertex, fragment, compute): `LodOffer::stages` of what the report
    /// gives (`lod_stages`: reported features and properties only). A translation takes the feedback for a stage kind only where this says
    /// so (`lodfeed::stage_wants`), so it is in the digest, and a store made where a stage kind was offered it is not used on a device that
    /// does not offer it.
    pub lod: [bool; 3],
    /// The device offers VK_EXT_shader_stencil_export (the extension; it has no feature structure, as `offer.rs`'s capability table
    /// has it for `StencilExportEXT`): a pixel program whose registers say it exports a stencil value (`DB_SHADER_CONTROL`
    /// `STENCIL_TEST_VAL_EXPORT_ENABLE` bit 1, `STENCIL_OP_VAL_EXPORT_ENABLE` bit 2) keeps the export in its module
    /// (`StencilExportEXT`, `FragStencilRefEXT`). Where it does not, every such module drops the export (the named fallback,
    /// `Spec::stencil_dropped`), whatever the draw's state: one module per program on a device. The draw that consumes the exported
    /// reference runs where this is true and only the test value is exported (bit 1 alone: `FragStencilRefEXT`, exact when no operation that can
    /// run stores the reference, else `targets::refusal::STENCIL_EXPORT_REPLACE_OPVAL`); it is refused by name where the device does not offer
    /// it or the op value is exported (`targets::refusal::STENCIL_EXPORT_UNSUPPORTED`). True for [`Modes::NONE`] (no device: nothing is
    /// left out, the program is translated as it writes).
    pub stencil_export: bool,
}

/// `DB_SHADER_CONTROL` bits 1 and 2 (`STENCIL_TEST_VAL_EXPORT_ENABLE`, `STENCIL_OP_VAL_EXPORT_ENABLE`; AMD's register description, Mesa
/// `gfx103.json` type `DB_SHADER_CONTROL`): the pixel program exports a stencil value.
pub const STENCIL_EXPORT_BITS: u32 = 6;

impl Modes {
    /// Whether a pixel program whose `DB_SHADER_CONTROL` is `shader_control` has its stencil export left out of its module
    /// (`rdna::translate::Spec::stencil_dropped`): the registers say it exports a stencil value ([`STENCIL_EXPORT_BITS`]) and the device
    /// does not offer the export. The one decision of the store build and of the live decode, from the device's offer alone (never the
    /// draw's stencil state), so a program has one module on a device and the store's key and the live key agree. A program with no
    /// stencil export is never touched. A few ANDs; once per stage decode or record.
    pub fn drops_stencil_export(&self, shader_control: u32) -> bool {
        shader_control & STENCIL_EXPORT_BITS != 0 && !self.stencil_export
    }

    /// No device (a unit test that builds none): nothing declared, nothing required.
    pub const NONE: Modes = Modes { max_reconv: false, nan_preserve: 0, subgroup32: vk::ShaderStageFlags::empty(), compute_full32: false, subgroup_default_not_32: false, float_controls: 0, early_and_late: false, pixel_interlock: false, lod: [false; 3], stencil_export: true };

    /// The modes as one 64-bit FNV-1a over every field, in 16 hex digits: the key part of every store (`direct::store` identity and
    /// folder, the stored translation fingerprint, the pipeline cache's) that a translation's modes decide.
    pub fn digest(&self) -> String {
        format!("{:016x}", self.digest_bits())
    }

    /// The digest as a number (`digest`'s 16 hex digits).
    pub fn digest_bits(&self) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        let mut fold = |w: u32| {
            for b in w.to_le_bytes() {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
        };
        for w in [u32::from(self.max_reconv), self.nan_preserve, self.subgroup32.as_raw(), u32::from(self.compute_full32), self.float_controls] {
            fold(w);
        }
        // The early and late and the pixel interlock words are part of the digest only where the device offers them: a device that does not keeps
        // the digest it had.
        if self.early_and_late {
            fold(0x4541_4C54);
        }
        if self.pixel_interlock {
            fold(0x5049_4C4B);
        }
        // Folded only where the default is not 32, so a device whose default is 32 keeps the digest (and the stores) it had, and a
        // device whose default is not 32 never shares one with it: its stages left out of `subgroup32` refuse what needs 32 lanes.
        if self.subgroup_default_not_32 {
            fold(1);
        }
        // Folded only where the device does not offer the stencil export (every module with the export then drops it, so its words
        // differ), so a device that offers it keeps the digest (and the stores) it had.
        if !self.stencil_export {
            fold(0x5354_4558);
        }
        // Folded only where a stage kind is offered the LOD feedback (`lod_words`), so a device without the offer keeps its digest.
        if let Some(words) = self.lod_words() {
            for w in words {
                fold(w);
            }
        }
        h
    }

    /// The words the LOD offer adds to the digest: none where no stage kind is offered the feedback (the default, so a store made on a
    /// device without the offer keeps the digest it had), else a tag and the stage bits (bit 0 vertex, 1 fragment, 2 compute).
    fn lod_words(&self) -> Option<[u32; 2]> {
        const TAG: u32 = 0x4c4f_4446;
        self.lod.iter().any(|&b| b).then(|| [TAG, self.lod.iter().enumerate().fold(0, |m, (k, &b)| m | u32::from(b) << k)])
    }

    /// The offer of the LOD feedback a translation takes (`lodfeed::stage_wants`, `direct::store::compute::lower_offered`): what these modes
    /// say for each stage kind, never the process's device.
    pub fn lod_offer(&self) -> rdna::translate::lodfeed::LodOffer {
        rdna::translate::lodfeed::LodOffer::of_stages(self.lod)
    }

    /// One census row per mode, then the digest (printed once at device creation and in every census).
    pub fn rows(&self) -> Vec<String> {
        vec![
            format!("mode max_reconv {}", if self.max_reconv { "declared where a module's subgroup operations run after a divergence" } else { "not offered: those modules are refused (reconvergence_not_offered)" }),
            format!("mode nan_preserve widths {:#05b}", self.nan_preserve),
            format!("mode subgroup32 stages {:?}", self.subgroup32),
            format!("mode compute_full32 {}", self.compute_full32),
            format!(
                "mode subgroup_size {}",
                if self.subgroup_default_not_32 {
                    format!("default is not 32: modules with cross-lane operations run only in {:?} (32 required there), else refused ({REFUSAL_SUBGROUP_SIZE})", self.subgroup32)
                } else {
                    "default is 32: nothing to require".to_string()
                }
            ),
            format!("mode float_controls {:#x}", self.float_controls),
            format!("mode early_and_late {}", if self.early_and_late { "offered: EarlyAndLateFragmentTests declared for programs that write memory under an early-then-late Z_ORDER" } else { "not offered: EarlyFragmentTests where the program cannot change the late test, else late tests (ps_store_late_fallback)" }),
            format!("mode pixel_interlock {}", if self.pixel_interlock { "offered: primitive ordered pixel shading declares PixelInterlockOrderedEXT" } else { "not offered: primitive ordered pixel shading draws in the plain order (ps_overlap_order_unoffered)" }),
            format!("mode lod_feedback stages (vertex, fragment, compute) {:?}", self.lod),
            format!(
                "mode stencil_export {}",
                if self.stencil_export {
                    "offered: a pixel program that exports a stencil value keeps the export in its module"
                } else {
                    "not offered: every pixel module drops the stencil export; a draw that consumes the exported reference is refused (stencil_export_unsupported)"
                }
            ),
            format!("modes digest {}", self.digest()),
        ]
    }

    /// Whether this module declares `MaximallyReconvergesKHR`: the device offers it and the module has a subgroup operation that
    /// runs after its invocations may have diverged (`rdna::translate::after_divergence`). A module without one is left as it is
    /// (declaring it changes nothing a module without such an operation can observe).
    pub fn needs_reconvergence_declared(&self, spirv: &[u32]) -> bool {
        self.max_reconv && rdna::translate::after_divergence(spirv)
    }
}

/// The modes this device takes from what it offers. `offer` is the device's report; `float` its float controls and shader types
/// (`VkPhysicalDeviceFloatControlsProperties` and the shader type features).
pub(in crate::gpu) fn modes(offer: &Offer, float: &FloatFacts) -> Modes {
    let r = &offer.report;
    let f = &r.features;
    // VK_KHR_shader_maximal_reconvergence needs VK_KHR_shader_subgroup_uniform_control_flow and its feature (the extension's
    // "Extension Dependencies"); both extensions and both features must be reported.
    let max_reconv = f.maximal_reconvergence
        && f.subgroup_uniform_control_flow
        && r.extensions.contains("VK_KHR_shader_maximal_reconvergence")
        && r.extensions.contains("VK_KHR_shader_subgroup_uniform_control_flow");
    let nan_preserve = if float.snz & 2 != 0 { float.snz } else { 0 };
    // The translation's cross-lane code is written for 32 lanes. A pipeline can require a subgroup size only with
    // `subgroupSizeControl`, and 32 only within `minSubgroupSize..=maxSubgroupSize`; the stages are `requiredSubgroupSizeStages`.
    let l = &r.limits;
    let control = f.subgroup_size_control && l.min_subgroup_size <= 32 && l.max_subgroup_size >= 32;
    let subgroup32 = if control && l.subgroup_size != 32 { l.required_subgroup_size_stages } else { vk::ShaderStageFlags::empty() };
    let compute_full32 = control && f.compute_full_subgroups && l.required_subgroup_size_stages.contains(vk::ShaderStageFlags::COMPUTE);
    // VK_AMD_shader_early_and_late_fragment_tests: the extension and its feature (a feature of an extension the device does not offer
    // reads false in the report, so the extension is named here as well, as for reconvergence).
    let early_and_late = f.shader_early_and_late_fragment_tests && r.extensions.contains("VK_AMD_shader_early_and_late_fragment_tests");
    // VK_EXT_fragment_shader_interlock: the extension and its feature `fragmentShaderPixelInterlock` (named in both places, as above).
    let pixel_interlock = f.fragment_shader_pixel_interlock && r.extensions.contains("VK_EXT_fragment_shader_interlock");
    // VK_EXT_shader_stencil_export has no feature structure: the extension listed is the offer (`offer.rs`, `StencilExportEXT`).
    let stencil_export = r.extensions.contains("VK_EXT_shader_stencil_export");
    Modes { max_reconv, nan_preserve, subgroup32, compute_full32, subgroup_default_not_32: l.subgroup_size != 32, float_controls: float.key(), early_and_late, pixel_interlock, lod: lod_stages(r), stencil_export }
}

/// What the report offers the LOD feedback of the fixed layout, per stage kind (`native_frame::lodfeed::offer` of the report's facts):
/// the subgroup operations BASIC, BALLOT and ARITHMETIC, the stage kind in `supportedStages`, `vertexPipelineStoresAndAtomics` and
/// `fragmentStoresAndAtomics` (a compute stage has stores always), `shaderInt64` and `bufferDeviceAddress`. One pure function of the
/// report, run once at device creation (or in a test on a made-up report); no Vulkan call.
pub(in crate::gpu) fn lod_stages(r: &Report) -> [bool; 3] {
    use crate::gpu::native_frame::lodfeed::{offer, DeviceReport};
    let (ops, stages) = (r.limits.subgroup_supported_operations, r.limits.subgroup_supported_stages);
    offer(&DeviceReport {
        subgroup_basic: ops.contains(vk::SubgroupFeatureFlags::BASIC),
        subgroup_ballot: ops.contains(vk::SubgroupFeatureFlags::BALLOT),
        subgroup_arithmetic: ops.contains(vk::SubgroupFeatureFlags::ARITHMETIC),
        subgroup_stages: [vk::ShaderStageFlags::VERTEX, vk::ShaderStageFlags::FRAGMENT, vk::ShaderStageFlags::COMPUTE].map(|s| stages.contains(s)),
        vertex_stores: r.features.vertex_pipeline_stores_and_atomics,
        fragment_stores: r.features.fragment_stores_and_atomics,
        int64: r.features.shader_int64,
        addresses: r.features.buffer_device_address,
    })
    .stages()
}

static MODES: OnceLock<Modes> = OnceLock::new();

/// Records the device's modes (device creation; the first call wins).
pub fn set(m: Modes) -> &'static Modes {
    let _ = MODES.set(m);
    MODES.get().expect("set above")
}

/// The device's modes, once the device exists; [`Modes::NONE`] before it.
pub fn current() -> &'static Modes {
    static NONE: Modes = Modes::NONE;
    MODES.get().unwrap_or(&NONE)
}

/// Whether the device's modes are known (a device exists): the refusals below apply only then, as `offer::current` does.
pub fn known() -> bool {
    MODES.get().is_some()
}

/// The named refusal of a module (its SPIR-V `spirv`) on this device, from the modes alone: its subgroup operations run after a
/// divergence and the device does not offer maximal reconvergence ([`REFUSAL_RECONVERGENCE`]), or it has a cross-lane operation
/// and the device cannot run its stage in 32-lane subgroups ([`REFUSAL_SUBGROUP_SIZE`]). One scan of the words per check, once per
/// module load (never per draw or dispatch; none where the device's default is 32). None where no device exists (unit tests that build
/// none).
pub fn reconvergence_refusal(spirv: &[u32]) -> Option<&'static str> {
    let m = known().then(current);
    reconvergence_refusal_with(m, spirv).or_else(|| subgroup_size_refusal_with(m, spirv))
}

fn reconvergence_refusal_with(m: Option<&Modes>, spirv: &[u32]) -> Option<&'static str> {
    let m = m?;
    (!m.max_reconv && rdna::translate::after_divergence(spirv)).then_some(REFUSAL_RECONVERGENCE)
}

/// What a module uses that depends on the subgroup's size: its entry points' stages, and whether it uses any.
struct SizeUse {
    stages: vk::ShaderStageFlags,
    /// An entry point whose execution model is not one of the six classic stages (or no entry point): no size can be given there.
    other_stage: bool,
}

/// The cross-lane operations and built-ins a module takes from the subgroup, or None if it has none. Cross-lane operations:
/// `OpGroupNonUniformElect` to `OpGroupNonUniformLogicalXor` (333..=364), `OpSubgroupBallotKHR` to `OpSubgroupReadInvocationKHR`
/// (4421..=4432) and `OpGroupNonUniformPartitionNV` (5296). The quad operations (`OpGroupNonUniformQuadBroadcast`, `...QuadSwap`) are
/// left out: SPIR-V defines a quad as four invocations of a subgroup whatever its size. Built-ins whose value is the subgroup's size
/// or an index in it: `SubgroupSize`, `NumSubgroups`, `SubgroupId`, `SubgroupLocalInvocationId` and the five lane masks
/// (`SubgroupEqMask` to `SubgroupLtMask`), decorated by `OpDecorate ... BuiltIn` (they are never members of a block). The entry
/// points are declared before the functions, so one pass sees them first.
fn subgroup_size_use(spirv: &[u32]) -> Option<SizeUse> {
    use rspirv::spirv::{BuiltIn as B, Decoration, ExecutionModel as M};
    const OP_ENTRY_POINT: u32 = 15;
    const OP_DECORATE: u32 = 71;
    if spirv.len() < 5 || spirv[0] != 0x0723_0203 {
        return None;
    }
    let is_cross_lane = |op: u32| (333..=364).contains(&op) || (4421..=4432).contains(&op) || op == 5296;
    let is_size_builtin = |b: u32| {
        [B::SubgroupSize, B::NumSubgroups, B::SubgroupId, B::SubgroupLocalInvocationId, B::SubgroupEqMask, B::SubgroupGeMask, B::SubgroupGtMask, B::SubgroupLeMask, B::SubgroupLtMask]
            .iter()
            .any(|&x| x as u32 == b)
    };
    let (mut stages, mut other_stage, mut entries, mut uses) = (vk::ShaderStageFlags::empty(), false, 0, false);
    let mut i = 5;
    while i < spirv.len() {
        let (wc, op) = ((spirv[i] >> 16) as usize, spirv[i] & 0xffff);
        if wc == 0 || i + wc > spirv.len() {
            return None;
        }
        if op == OP_ENTRY_POINT && wc >= 2 {
            entries += 1;
            match spirv[i + 1] {
                m if m == M::Vertex as u32 => stages |= vk::ShaderStageFlags::VERTEX,
                m if m == M::TessellationControl as u32 => stages |= vk::ShaderStageFlags::TESSELLATION_CONTROL,
                m if m == M::TessellationEvaluation as u32 => stages |= vk::ShaderStageFlags::TESSELLATION_EVALUATION,
                m if m == M::Geometry as u32 => stages |= vk::ShaderStageFlags::GEOMETRY,
                m if m == M::Fragment as u32 => stages |= vk::ShaderStageFlags::FRAGMENT,
                m if m == M::GLCompute as u32 => stages |= vk::ShaderStageFlags::COMPUTE,
                _ => other_stage = true,
            }
        } else if is_cross_lane(op) || (op == OP_DECORATE && wc >= 4 && spirv[i + 2] == Decoration::BuiltIn as u32 && is_size_builtin(spirv[i + 3])) {
            uses = true;
        }
        i += wc;
    }
    uses.then_some(SizeUse { stages, other_stage: other_stage || entries == 0 })
}

fn subgroup_size_refusal_with(m: Option<&Modes>, spirv: &[u32]) -> Option<&'static str> {
    let m = m?;
    if !m.subgroup_default_not_32 {
        return None;
    }
    let u = subgroup_size_use(spirv)?;
    (u.other_stage || !m.subgroup32.contains(u.stages)).then_some(REFUSAL_SUBGROUP_SIZE)
}

/// The names `DS_OFFER_WITHHOLD` takes (comma separated): each clears one thing a device reports before any decision reads it, so
/// the decisions run on the same code as on a device that does not report it (a test of the fallbacks on this machine; never a way
/// to turn on what the device does not offer).
pub const WITHHOLD_NAMES: &[&str] = &[
    "maximal_reconvergence",
    "subgroup_size_control",
    "required_size_graphics",
    "compute_full_subgroups",
    "fragment_barycentric",
    "subgroup_partitioned",
    "nan_preserve",
    "denorm_flush",
    "denorm_preserve",
    "early_and_late_tests",
    "pixel_interlock",
    "stencil_export",
];

/// The `DS_OFFER_WITHHOLD` names set for this process (read once).
pub fn withheld() -> &'static [String] {
    static W: OnceLock<Vec<String>> = OnceLock::new();
    W.get_or_init(|| {
        let v = std::env::var("DS_OFFER_WITHHOLD").unwrap_or_default();
        let mut out = Vec::new();
        for n in v.split(',').map(str::trim).filter(|n| !n.is_empty()) {
            if WITHHOLD_NAMES.contains(&n) {
                out.push(n.to_string());
            } else {
                crate::warn!("DS_OFFER_WITHHOLD={n}: not a name ({}); ignored", WITHHOLD_NAMES.join(", "));
            }
        }
        out
    })
}

/// Clears from a report what `names` withhold (the names of the report's own facts; the float controls' are [`withhold_float`]).
/// Returns the names that were applied.
pub fn withhold(report: &mut Report, names: &[String]) -> Vec<String> {
    let mut applied = Vec::new();
    for n in names {
        match n.as_str() {
            "maximal_reconvergence" => report.features.maximal_reconvergence = false,
            "subgroup_size_control" => report.features.subgroup_size_control = false,
            "required_size_graphics" => report.limits.required_subgroup_size_stages &= vk::ShaderStageFlags::COMPUTE,
            "compute_full_subgroups" => report.features.compute_full_subgroups = false,
            "fragment_barycentric" => {
                report.extensions.remove("VK_KHR_fragment_shader_barycentric");
                report.features.fragment_shader_barycentric = false;
            }
            "early_and_late_tests" => {
                report.extensions.remove("VK_AMD_shader_early_and_late_fragment_tests");
                report.features.shader_early_and_late_fragment_tests = false;
            }
            "pixel_interlock" => {
                report.extensions.remove("VK_EXT_fragment_shader_interlock");
                report.features.fragment_shader_pixel_interlock = false;
            }
            "stencil_export" => {
                report.extensions.remove("VK_EXT_shader_stencil_export");
            }
            "subgroup_partitioned" => {
                report.extensions.remove("VK_NV_shader_subgroup_partitioned");
                // VK_SUBGROUP_FEATURE_PARTITIONED_BIT_NV (0x100): `module_missing` then refuses a module that declares it.
                report.limits.subgroup_supported_operations = vk::SubgroupFeatureFlags::from_raw(report.limits.subgroup_supported_operations.as_raw() & !0x100);
            }
            _ => continue,
        }
        applied.push(n.clone());
    }
    applied
}

/// Clears from the float controls what `names` withhold. Returns the names that were applied.
pub(in crate::gpu) fn withhold_float(float: &mut FloatFacts, names: &[String]) -> Vec<String> {
    let mut applied = Vec::new();
    for n in names {
        match n.as_str() {
            "nan_preserve" => float.snz = 0,
            "denorm_flush" => float.flush = 0,
            "denorm_preserve" => float.preserve = 0,
            _ => continue,
        }
        applied.push(n.clone());
    }
    applied
}

/// A float-controls report with nothing offered and no shader types (a made-up device that offers nothing).
#[cfg(test)]
fn nothing_float() -> FloatFacts {
    FloatFacts::NONE
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::spirv_code::Independence;
    use rspirv::dr::Builder;
    use rspirv::spirv::{self, Capability};

    fn uuid(s: &str) -> [u8; 16] {
        let h: Vec<u8> = s.replace('-', "").as_bytes().chunks(2).map(|c| u8::from_str_radix(std::str::from_utf8(c).unwrap(), 16).unwrap()).collect();
        h.try_into().unwrap()
    }

    /// The first device of the reference machine's Vulkan report (values copied as numbers; nothing here reads a name, a vendor
    /// or a driver): maximal reconvergence offered, 32-lane subgroups of exactly 32, every stage can require a size.
    fn owner_report() -> Report {
        let mut r = Report::everything();
        r.name = "owner".into();
        r.pipeline_cache_uuid = uuid("234d00ca-f7fd-8b6c-ea9f-3748a65de4d2");
        r.limits.subgroup_size = 32;
        r.limits.min_subgroup_size = 32;
        r.limits.max_subgroup_size = 32;
        r
    }

    /// The owner device's float controls (vulkaninfo lines 1127-1141 of the reference report): NaN preserve at every width, f16
    /// denormal preserve only, no denormal flush, RTE at every width, RTZ at 32 and 64; independence ALL (so `Only32` is not
    /// used); shader types float16, float64, int64, int16, int8 offered.
    fn owner_float() -> FloatFacts {
        FloatFacts {
            snz: 7,
            preserve: 1,
            flush: 0,
            rte: 7,
            rtz: 6,
            denorm_independence: Independence::All,
            rounding_independence: Independence::All,
            shader: FloatFacts::FLOAT16 | FloatFacts::FLOAT64 | FloatFacts::INT64 | FloatFacts::INT16 | FloatFacts::INT8,
        }
    }

    /// The second device of the reference report (values copied as numbers): maximal reconvergence offered, 64-lane default
    /// subgroups of 32 to 64, only compute can require a size, subgroup size control and full compute subgroups offered.
    fn second_report() -> Report {
        let mut r = Report::everything();
        r.name = "second".into();
        r.pipeline_cache_uuid = uuid("ccc2cf55-95d7-53d6-8e09-7f2ef91e59b6");
        r.limits.subgroup_size = 64;
        r.limits.min_subgroup_size = 32;
        r.limits.max_subgroup_size = 64;
        r.limits.required_subgroup_size_stages = vk::ShaderStageFlags::COMPUTE;
        r
    }

    /// The second device's float controls (lines 3127-3141): every mode at every width, independence 32-bit only.
    fn second_float() -> FloatFacts {
        FloatFacts {
            snz: 7,
            preserve: 7,
            flush: 7,
            rte: 7,
            rtz: 7,
            denorm_independence: Independence::Only32,
            rounding_independence: Independence::Only32,
            shader: FloatFacts::FLOAT16 | FloatFacts::FLOAT64 | FloatFacts::INT64 | FloatFacts::INT16 | FloatFacts::INT8,
        }
    }

    fn everything_float() -> FloatFacts {
        FloatFacts { snz: 7, preserve: 7, flush: 7, rte: 7, rtz: 7, denorm_independence: Independence::All, rounding_independence: Independence::All, shader: 31 }
    }

    /// A module with one entry point: `ballot_after_if` puts a subgroup ballot after a selection's merge, else before any branch.
    fn module(ballot_after_if: bool, with_ballot: bool) -> Vec<u32> {
        let mut b = Builder::new();
        b.set_version(1, 3);
        b.capability(Capability::Shader);
        b.capability(Capability::GroupNonUniform);
        b.capability(Capability::GroupNonUniformBallot);
        b.memory_model(spirv::AddressingModel::Logical, spirv::MemoryModel::GLSL450);
        let void = b.type_void();
        let bool_ = b.type_bool();
        let u32t = b.type_int(32, 0);
        let v4u = b.type_vector(u32t, 4);
        let fnty = b.type_function(void, []);
        let f = b.begin_function(void, None, spirv::FunctionControl::NONE, fnty).unwrap();
        b.entry_point(spirv::ExecutionModel::GLCompute, f, "main", []);
        b.execution_mode(f, spirv::ExecutionMode::LocalSize, [1, 1, 1]);
        b.begin_block(None).unwrap();
        let t = b.constant_true(bool_);
        let sg = b.constant_bit32(u32t, spirv::Scope::Subgroup as u32);
        if with_ballot && !ballot_after_if {
            b.group_non_uniform_ballot(v4u, None, sg, t).unwrap();
        }
        let (then_b, merge_b) = (b.id(), b.id());
        b.selection_merge(merge_b, spirv::SelectionControl::NONE).unwrap();
        b.branch_conditional(t, then_b, merge_b, []).unwrap();
        b.begin_block(Some(then_b)).unwrap();
        b.branch(merge_b).unwrap();
        b.begin_block(Some(merge_b)).unwrap();
        if with_ballot && ballot_after_if {
            b.group_non_uniform_ballot(v4u, None, sg, t).unwrap();
        }
        b.ret().unwrap();
        b.end_function().unwrap();
        rspirv::binary::Assemble::assemble(&b.module())
    }

    #[test]
    fn a_device_that_offers_everything_declares_everything() {
        let o = Offer::from_report(Report::everything());
        let m = modes(&o, &everything_float());
        assert!(m.max_reconv);
        assert_eq!(m.nan_preserve, 7);
        // (`everything` has subgroups of 32 exactly: a device whose default is 32 requires no size.)
        assert_eq!(m.subgroup32, vk::ShaderStageFlags::empty());
        assert!(m.compute_full32);
    }

    #[test]
    fn a_device_that_offers_nothing_declares_nothing_and_refuses_what_needs_reconvergence() {
        let o = Offer::from_report(Report::nothing());
        let m = modes(&o, &nothing_float());
        assert_eq!(m, Modes { float_controls: FloatFacts::NONE.key(), subgroup_default_not_32: true, stencil_export: false, ..Modes::NONE });
        assert!(!m.needs_reconvergence_declared(&module(true, true)));
        // A subgroup operation after a divergent `if` is refused by name; one before any branch, and a module without one, run.
        assert_eq!(reconvergence_refusal_with(Some(&m), &module(true, true)), Some("reconvergence_not_offered"));
        assert_eq!(reconvergence_refusal_with(Some(&m), &module(false, true)), None);
        assert_eq!(reconvergence_refusal_with(Some(&m), &module(true, false)), None);
        // (No device: nothing is refused.)
        assert_eq!(reconvergence_refusal_with(None, &module(true, true)), None);
    }

    #[test]
    fn the_second_device_requires_32_lanes_in_compute_only() {
        let m = modes(&Offer::from_report(second_report()), &second_float());
        assert!(m.max_reconv);
        assert_eq!(m.subgroup32, vk::ShaderStageFlags::COMPUTE);
        assert!(m.compute_full32);
        assert_eq!(m.nan_preserve, 7);
        assert_eq!(reconvergence_refusal_with(Some(&m), &module(true, true)), None);
    }

    #[test]
    fn the_owner_device_differs_from_the_nothing_report_in_what_it_offers_only() {
        let m = modes(&Offer::from_report(owner_report()), &owner_float());
        // Subgroups of exactly 32: no size is required; maximal reconvergence offered; NaN preserve at every width it reports.
        assert!(m.max_reconv);
        assert_eq!(m.subgroup32, vk::ShaderStageFlags::empty());
        assert!(m.compute_full32);
        assert_eq!(m.nan_preserve, 7);
        assert_eq!(m.float_controls, owner_float().key());
    }

    #[test]
    fn the_digests_of_the_reports_differ_where_their_modes_differ() {
        let a = modes(&Offer::from_report(Report::everything()), &everything_float());
        let b = modes(&Offer::from_report(Report::nothing()), &nothing_float());
        let c = modes(&Offer::from_report(second_report()), &second_float());
        let d = modes(&Offer::from_report(owner_report()), &owner_float());
        let all = [a.digest(), b.digest(), c.digest(), d.digest()];
        for (i, x) in all.iter().enumerate() {
            assert_eq!(x.len(), 16);
            for y in &all[i + 1..] {
                assert_ne!(x, y);
            }
        }
        // The digest is one function of the modes: the same modes, the same digest.
        assert_eq!(a.digest(), modes(&Offer::from_report(Report::everything()), &everything_float()).digest());
    }

    #[test]
    fn no_decision_reads_the_name_the_vendor_or_the_cache_ids() {
        let mut r = owner_report();
        let before = modes(&Offer::from_report(r.clone()), &owner_float());
        r.name = "another".into();
        r.pipeline_cache_uuid = [9; 16];
        r.shader_binary_uuid = None;
        r.api_version = vk::make_api_version(0, 1, 4, 0);
        assert_eq!(modes(&Offer::from_report(r), &owner_float()), before);
    }

    #[test]
    fn a_module_without_a_subgroup_operation_is_left_as_it_is_where_the_device_offers_reconvergence() {
        // The must-change-nothing case: on a device that offers maximal reconvergence, the module text of a program with no
        // subgroup operation (and of one whose operation is before any branch) is what it was.
        // (Without the NaN preservation the module-without-a-float-mode rule adds: this test is about reconvergence alone.)
        let m = Modes { nan_preserve: 0, ..modes(&Offer::from_report(owner_report()), &owner_float()) };
        let plain = module(true, false);
        let early = module(false, true);
        assert!(!m.needs_reconvergence_declared(&plain));
        assert!(!m.needs_reconvergence_declared(&early));
        assert_eq!(crate::gpu::spirv_code::module_modes_with(&m, &plain).as_ref(), plain.as_slice());
        assert_eq!(crate::gpu::spirv_code::module_modes_with(&m, &early).as_ref(), early.as_slice());
        // A subgroup operation after a divergent `if` is declared where offered.
        let late = module(true, true);
        assert!(m.needs_reconvergence_declared(&late));
        let declared = crate::gpu::spirv_code::module_modes_with(&m, &late);
        assert_eq!(declared.len(), late.len() + 1 + 8 + 3);
        // A device that does not offer it leaves it as it is (the refusal is the store's).
        let none = modes(&Offer::from_report(Report::nothing()), &nothing_float());
        assert_eq!(crate::gpu::spirv_code::module_modes_with(&none, &late).as_ref(), late.as_slice());
        // A module without a float mode takes the NaN preservation the device offers for it (the old core's modules, the kernels).
        let with_nan = modes(&Offer::from_report(owner_report()), &owner_float());
        assert!(crate::gpu::spirv_code::module_modes_with(&with_nan, &plain).len() > plain.len());
    }

    #[test]
    fn withhold_clears_what_the_names_say_and_the_modes_follow() {
        let mut r = owner_report();
        let mut f = owner_float();
        let names: Vec<String> = ["maximal_reconvergence", "required_size_graphics", "subgroup_partitioned", "fragment_barycentric", "nan_preserve", "bogus"].iter().map(|s| s.to_string()).collect();
        assert_eq!(withhold(&mut r, &names).len(), 4);
        assert_eq!(withhold_float(&mut f, &names), vec!["nan_preserve".to_string()]);
        let m = modes(&Offer::from_report(r.clone()), &f);
        assert!(!m.max_reconv);
        assert_eq!(m.nan_preserve, 0);
        assert!(!r.extensions.contains("VK_NV_shader_subgroup_partitioned"));
        assert!(!r.extensions.contains("VK_KHR_fragment_shader_barycentric") && !r.features.fragment_shader_barycentric);
        assert_eq!(r.limits.required_subgroup_size_stages, vk::ShaderStageFlags::COMPUTE);
        // The reconvergence withhold gives the "offers nothing" result for reconvergence: the module that needs it is refused.
        assert_eq!(reconvergence_refusal_with(Some(&m), &module(true, true)), Some("reconvergence_not_offered"));
        // A withheld subgroup size control leaves the second device with no 32-lane requirement at all.
        let mut s = second_report();
        let sf = second_float();
        withhold(&mut s, &["subgroup_size_control".to_string()]);
        let m = modes(&Offer::from_report(s), &sf);
        assert_eq!(m.subgroup32, vk::ShaderStageFlags::empty());
        assert!(!m.compute_full32);
        // Every name the env var takes is one this function applies.
        for n in WITHHOLD_NAMES {
            let names = [n.to_string()];
            assert_eq!(withhold(&mut Report::everything(), &names).len() + withhold_float(&mut everything_float(), &names).len(), 1, "{n}");
        }
    }

    /// The device fact of the early and late tests, on made-up reports both ways (owner G372): offered (the extension and its feature)
    /// declares it, a report with the feature but not the extension, with the extension but not the feature, or with neither does
    /// not; the digest changes only where it is offered, so a device that does not offer it keeps the digest it had.
    #[test]
    fn the_early_and_late_tests_follow_the_report_alone() {
        let float = everything_float();
        let offered = modes(&Offer::from_report(Report::everything()), &float);
        assert!(offered.early_and_late);
        let mut no_ext = Report::everything();
        no_ext.extensions.remove("VK_AMD_shader_early_and_late_fragment_tests");
        let mut no_feature = Report::everything();
        no_feature.features.shader_early_and_late_fragment_tests = false;
        for r in [no_ext, no_feature, Report::nothing()] {
            assert!(!modes(&Offer::from_report(r), &float).early_and_late);
        }
        // Withheld by name: the same as a device that does not report it.
        let mut r = Report::everything();
        assert_eq!(withhold(&mut r, &["early_and_late_tests".to_string()]), vec!["early_and_late_tests".to_string()]);
        let withheld = modes(&Offer::from_report(r), &float);
        assert!(!withheld.early_and_late);
        assert_ne!(withheld.digest(), offered.digest());
        // The word is in the digest only where offered: clearing the fact gives the digest of the modes without the field.
        assert_eq!(withheld.digest_bits(), Modes { early_and_late: false, ..offered }.digest_bits());
        assert_eq!(Modes::NONE.digest_bits(), Modes { early_and_late: false, ..Modes::NONE }.digest_bits());
        assert!(offered.rows().iter().any(|r| r.starts_with("mode early_and_late offered")));
        assert!(withheld.rows().iter().any(|r| r.starts_with("mode early_and_late not offered")));
        // No decision reads the name, the vendor or the driver.
        let mut named = Report::everything();
        named.name = "another".into();
        named.api_version = vk::make_api_version(0, 1, 4, 0);
        assert_eq!(modes(&Offer::from_report(named), &float).early_and_late, offered.early_and_late);
    }

    #[test]
    fn the_rows_end_with_the_digest() {
        let m = modes(&Offer::from_report(owner_report()), &owner_float());
        let rows = m.rows();
        assert_eq!(rows.len(), 11);
        assert!(rows.iter().any(|r| r.starts_with("mode lod_feedback ")));
        assert_eq!(rows[10], format!("modes digest {}", m.digest()));
    }

    /// The digest as it was before the LOD offer was a mode: the FNV-1a over the five words, written out here on its own.
    fn digest_without_lod(m: &Modes) -> String {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        let mut fold = |w: u32| {
            for b in w.to_le_bytes() {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
        };
        for w in [u32::from(m.max_reconv), m.nan_preserve, m.subgroup32.as_raw(), u32::from(m.compute_full32), m.float_controls] {
            fold(w);
        }
        // (The early and late and the pixel interlock words follow the five, only where offered.)
        if m.early_and_late {
            fold(0x4541_4C54);
        }
        if m.pixel_interlock {
            fold(0x5049_4C4B);
        }
        if m.subgroup_default_not_32 {
            fold(1);
        }
        if !m.stencil_export {
            fold(0x5354_4558);
        }
        format!("{h:016x}")
    }

    /// Row fl3lodcs2: two made-up reports (one offers the feedback, one does not) give two digests and the matching offer; a device without the
    /// offer keeps its digest (must change nothing); each stage kind and each fact the offer rests on is in the result.
    #[test]
    fn the_lod_offer_is_a_mode_that_changes_the_digest_only_where_a_device_offers_it() {
        let on = modes(&Offer::from_report(Report::everything()), &everything_float());
        let off = modes(&Offer::from_report(Report::nothing()), &nothing_float());
        assert_eq!(on.lod, [true; 3], "everything offered: every stage kind");
        assert_eq!(off.lod, [false; 3], "nothing offered: no stage kind (compute's own stores do not make an offer)");
        assert_eq!(off.lod_offer().stages(), [false; 3]);
        assert_eq!(on.lod_offer().stages(), [true; 3]);
        assert_ne!(on.digest(), off.digest());
        // The device without the offer keeps the digest it had before the offer was a mode, and so does a device whose other modes differ.
        assert_eq!(off.digest(), digest_without_lod(&off));
        assert_eq!(Modes::NONE.digest(), digest_without_lod(&Modes::NONE));
        for rep in [owner_report(), second_report()] {
            let mut r = rep.clone();
            r.limits.subgroup_supported_operations = vk::SubgroupFeatureFlags::empty();
            let m = modes(&Offer::from_report(r), &owner_float());
            assert_eq!(m.lod, [false; 3]);
            assert_eq!(m.digest(), digest_without_lod(&m));
        }
        // The same offer is the same digest; every value of the three stage kinds is its own digest.
        let mut seen = std::collections::BTreeSet::new();
        for bits in 0..8u32 {
            let m = Modes { lod: [bits & 1 != 0, bits & 2 != 0, bits & 4 != 0], ..on };
            assert!(seen.insert(m.digest()), "{bits}");
            assert_eq!(m.digest(), Modes { lod: m.lod, ..on }.digest());
            assert_eq!(m.lod_offer().stages(), m.lod);
        }
        assert_eq!(seen.len(), 8);
        // Each fact the offer rests on, taken away from a device that offers it, takes the stage kinds it decides.
        let take = |f: &dyn Fn(&mut Report)| {
            let mut r = Report::everything();
            f(&mut r);
            lod_stages(&r)
        };
        assert_eq!(take(&|r| r.limits.subgroup_supported_operations &= !vk::SubgroupFeatureFlags::BALLOT), [false; 3]);
        assert_eq!(take(&|r| r.limits.subgroup_supported_operations &= !vk::SubgroupFeatureFlags::ARITHMETIC), [false; 3]);
        assert_eq!(take(&|r| r.limits.subgroup_supported_operations &= !vk::SubgroupFeatureFlags::BASIC), [false; 3]);
        assert_eq!(take(&|r| r.features.shader_int64 = false), [false; 3]);
        assert_eq!(take(&|r| r.features.buffer_device_address = false), [false; 3]);
        assert_eq!(take(&|r| r.features.vertex_pipeline_stores_and_atomics = false), [false, true, true]);
        assert_eq!(take(&|r| r.features.fragment_stores_and_atomics = false), [true, false, true]);
        assert_eq!(take(&|r| r.limits.subgroup_supported_stages &= !vk::ShaderStageFlags::VERTEX), [false, true, true]);
        assert_eq!(take(&|r| r.limits.subgroup_supported_stages &= !vk::ShaderStageFlags::FRAGMENT), [true, false, true]);
        assert_eq!(take(&|r| r.limits.subgroup_supported_stages &= !vk::ShaderStageFlags::COMPUTE), [true, true, false]);
        // Nothing but the report decides it (no name, vendor, driver): the made-up report's ids change nothing.
        let mut r = Report::everything();
        r.name = "another".into();
        r.pipeline_cache_uuid = [7; 16];
        r.api_version = vk::make_api_version(0, 1, 4, 0);
        assert_eq!(lod_stages(&r), lod_stages(&Report::everything()));
    }

    /// The device fact of the stencil export, on made-up reports both ways (owner G372): the extension listed offers it; a report without
    /// it, the nothing report and the withhold name do not; the decision reads the register word and the offer only, so one module form
    /// per program per device; the digest changes only where it is not offered, so a device that offers it keeps the digest it had.
    #[test]
    fn the_stencil_export_follows_the_report_alone() {
        let float = everything_float();
        let offered = modes(&Offer::from_report(Report::everything()), &float);
        assert!(offered.stencil_export);
        let mut no_ext = Report::everything();
        no_ext.extensions.remove("VK_EXT_shader_stencil_export");
        for r in [no_ext, Report::nothing()] {
            assert!(!modes(&Offer::from_report(r), &float).stencil_export);
        }
        // Withheld by name: the same as a device that does not report it.
        let mut r = Report::everything();
        assert_eq!(withhold(&mut r, &["stencil_export".to_string()]), vec!["stencil_export".to_string()]);
        assert!(!r.extensions.contains("VK_EXT_shader_stencil_export"));
        let withheld = modes(&Offer::from_report(r), &float);
        assert!(!withheld.stencil_export);
        assert_ne!(withheld.digest(), offered.digest());
        // The word is in the digest only where it is not offered: setting the fact gives the digest of the modes without the field.
        assert_eq!(Modes { stencil_export: true, ..withheld }.digest_bits(), offered.digest_bits());
        assert_eq!(Modes::NONE.digest_bits(), Modes { stencil_export: true, ..Modes::NONE }.digest_bits());
        assert_ne!(Modes { stencil_export: false, ..Modes::NONE }.digest_bits(), Modes::NONE.digest_bits());
        // A made-up report with and without the extension (the second device's made-up report): the modes differ in that field only.
        assert!(modes(&Offer::from_report(owner_report()), &owner_float()).stencil_export);
        let mut second = second_report();
        let second_with = modes(&Offer::from_report(second.clone()), &second_float());
        second.extensions.remove("VK_EXT_shader_stencil_export");
        let second_without = modes(&Offer::from_report(second), &second_float());
        assert_eq!(Modes { stencil_export: true, ..second_without }, second_with);
        assert!(offered.rows().iter().any(|r| r.starts_with("mode stencil_export offered")));
        assert!(withheld.rows().iter().any(|r| r.starts_with("mode stencil_export not offered")));
        // The decision: every value of DB_SHADER_CONTROL's two export bits, and the bits around them, on both devices.
        for word in [0u32, 1 << 0, 1 << 1, 1 << 2, 6, 3, 5, 7, 0x10, 0x50, 0x52, 0x54, 0x56, 0x810, 0x1410, 0x2_0600, u32::MAX & !6] {
            let exports = word & 6 != 0;
            assert!(!offered.drops_stencil_export(word), "{word:#x}");
            assert_eq!(withheld.drops_stencil_export(word), exports, "{word:#x}");
            assert!(!Modes::NONE.drops_stencil_export(word), "{word:#x}");
        }
        // No decision reads the name, the vendor or the driver.
        let mut named = Report::everything();
        named.name = "another".into();
        named.api_version = vk::make_api_version(0, 1, 4, 0);
        assert_eq!(modes(&Offer::from_report(named), &float).stencil_export, offered.stencil_export);
    }

    /// What a made-up module has: nothing cross-lane, a ballot, only a quad operation, or the lane index built-in.
    #[derive(Clone, Copy)]
    enum Uses {
        Nothing,
        Ballot,
        QuadOnly,
        LaneIndex,
    }

    /// A module with one entry point of `model` and the `uses` (the words are not validated: only what the scan reads is real).
    fn staged(model: spirv::ExecutionModel, uses: Uses) -> Vec<u32> {
        let mut b = Builder::new();
        b.set_version(1, 3);
        b.capability(Capability::Shader);
        b.capability(Capability::GroupNonUniform);
        b.capability(Capability::GroupNonUniformBallot);
        b.capability(Capability::GroupNonUniformQuad);
        b.memory_model(spirv::AddressingModel::Logical, spirv::MemoryModel::GLSL450);
        let void = b.type_void();
        let bool_ = b.type_bool();
        let u32t = b.type_int(32, 0);
        let v4u = b.type_vector(u32t, 4);
        let p_in = b.type_pointer(None, spirv::StorageClass::Input, u32t);
        let lane = b.variable(p_in, None, spirv::StorageClass::Input, None);
        if let Uses::LaneIndex = uses {
            b.decorate(lane, spirv::Decoration::BuiltIn, [rspirv::dr::Operand::BuiltIn(spirv::BuiltIn::SubgroupLocalInvocationId)]);
        }
        let fnty = b.type_function(void, []);
        let f = b.begin_function(void, None, spirv::FunctionControl::NONE, fnty).unwrap();
        b.entry_point(model, f, "main", []);
        b.begin_block(None).unwrap();
        let t = b.constant_true(bool_);
        let sg = b.constant_bit32(u32t, spirv::Scope::Subgroup as u32);
        match uses {
            Uses::Ballot => {
                b.group_non_uniform_ballot(v4u, None, sg, t).unwrap();
            }
            Uses::QuadOnly => {
                let idx = b.constant_bit32(u32t, 1);
                b.group_non_uniform_quad_broadcast(u32t, None, sg, idx, idx).unwrap();
            }
            Uses::Nothing | Uses::LaneIndex => {}
        }
        b.ret().unwrap();
        b.end_function().unwrap();
        rspirv::binary::Assemble::assemble(&b.module())
    }

    fn graphics_and_compute() -> vk::ShaderStageFlags {
        vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::GEOMETRY | vk::ShaderStageFlags::FRAGMENT | vk::ShaderStageFlags::COMPUTE
    }

    const NAME: &str = "subgroup_size_not_offered_for_stage";

    #[test]
    fn a_device_that_offers_the_size_for_graphics_runs_every_stage_in_32_lanes_and_refuses_nothing() {
        let mut r = second_report();
        r.limits.required_subgroup_size_stages = graphics_and_compute();
        let m = modes(&Offer::from_report(r), &second_float());
        assert!(m.subgroup_default_not_32);
        assert_eq!(m.subgroup32, graphics_and_compute());
        for model in [spirv::ExecutionModel::Vertex, spirv::ExecutionModel::Geometry, spirv::ExecutionModel::Fragment, spirv::ExecutionModel::GLCompute] {
            for u in [Uses::Ballot, Uses::LaneIndex, Uses::QuadOnly, Uses::Nothing] {
                assert_eq!(subgroup_size_refusal_with(Some(&m), &staged(model, u)), None);
            }
        }
        // A stage the device does not list a size for (here tessellation, not in the report) is refused by name.
        assert_eq!(subgroup_size_refusal_with(Some(&m), &staged(spirv::ExecutionModel::TessellationControl, Uses::Ballot)), Some(NAME));
    }

    #[test]
    fn a_device_that_offers_the_size_for_compute_only_refuses_the_graphics_modules_that_need_it() {
        let m = modes(&Offer::from_report(second_report()), &second_float());
        assert_eq!(m.subgroup32, vk::ShaderStageFlags::COMPUTE);
        assert!(m.subgroup_default_not_32);
        // Compute is given 32 (its pipeline requires it); a graphics stage with a cross-lane operation or a lane index is refused.
        assert_eq!(subgroup_size_refusal_with(Some(&m), &staged(spirv::ExecutionModel::GLCompute, Uses::Ballot)), None);
        assert_eq!(subgroup_size_refusal_with(Some(&m), &staged(spirv::ExecutionModel::Fragment, Uses::Ballot)), Some(NAME));
        assert_eq!(subgroup_size_refusal_with(Some(&m), &staged(spirv::ExecutionModel::Vertex, Uses::Ballot)), Some(NAME));
        assert_eq!(subgroup_size_refusal_with(Some(&m), &staged(spirv::ExecutionModel::Geometry, Uses::LaneIndex)), Some(NAME));
        // No cross-lane operation (and a quad operation, which has no subgroup size in it): unchanged.
        assert_eq!(subgroup_size_refusal_with(Some(&m), &staged(spirv::ExecutionModel::Fragment, Uses::Nothing)), None);
        assert_eq!(subgroup_size_refusal_with(Some(&m), &staged(spirv::ExecutionModel::Fragment, Uses::QuadOnly)), None);
        // A mesh stage (no size can be given there) is refused.
        assert_eq!(subgroup_size_refusal_with(Some(&m), &staged(spirv::ExecutionModel::MeshEXT, Uses::Ballot)), Some(NAME));
    }

    #[test]
    fn a_device_with_no_size_control_refuses_every_stage_that_needs_it() {
        let mut r = second_report();
        withhold(&mut r, &["subgroup_size_control".to_string()]);
        let m = modes(&Offer::from_report(r), &second_float());
        assert_eq!(m.subgroup32, vk::ShaderStageFlags::empty());
        assert!(m.subgroup_default_not_32);
        for model in [spirv::ExecutionModel::Vertex, spirv::ExecutionModel::Fragment, spirv::ExecutionModel::GLCompute] {
            assert_eq!(subgroup_size_refusal_with(Some(&m), &staged(model, Uses::Ballot)), Some(NAME));
            assert_eq!(subgroup_size_refusal_with(Some(&m), &staged(model, Uses::Nothing)), None);
        }
        // The nothing report (size 0) is not 32 either.
        let none = modes(&Offer::from_report(Report::nothing()), &nothing_float());
        assert_eq!(subgroup_size_refusal_with(Some(&none), &staged(spirv::ExecutionModel::Fragment, Uses::LaneIndex)), Some(NAME));
    }

    #[test]
    fn a_device_whose_default_is_32_changes_nothing() {
        // The must-change-nothing case: default 32 (everything, the owner's device): no refusal for any stage, no scan, and the digest is
        // the five-word digest it was before the field existed; no device: nothing is refused.
        for r in [Report::everything(), owner_report()] {
            let m = modes(&Offer::from_report(r), &everything_float());
            assert!(!m.subgroup_default_not_32);
            for model in [spirv::ExecutionModel::Vertex, spirv::ExecutionModel::Fragment, spirv::ExecutionModel::GLCompute, spirv::ExecutionModel::MeshEXT] {
                assert_eq!(subgroup_size_refusal_with(Some(&m), &staged(model, Uses::Ballot)), None);
            }
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for w in [u32::from(m.max_reconv), m.nan_preserve, m.subgroup32.as_raw(), u32::from(m.compute_full32), m.float_controls] {
                for b in w.to_le_bytes() {
                    h ^= u64::from(b);
                    h = h.wrapping_mul(0x0000_0100_0000_01b3);
                }
            }
            // (The digest of the modes without the LOD offer, which adds its own words only where a stage kind is offered the feedback, and without the early and late and the pixel interlock offers, which add theirs only where offered.)
            assert_eq!(Modes { lod: [false; 3], early_and_late: false, pixel_interlock: false, ..m }.digest_bits(), h);
        }
        let m = modes(&Offer::from_report(second_report()), &second_float());
        assert_eq!(subgroup_size_refusal_with(None, &staged(spirv::ExecutionModel::Fragment, Uses::Ballot)), None);
        // Words that are not a module are not refused here (the driver refuses them).
        assert_eq!(subgroup_size_refusal_with(Some(&m), &[1, 2, 3]), None);
        // Two devices that both require nothing but differ in the default never share a digest.
        let mut a = Report::everything();
        withhold(&mut a, &["subgroup_size_control".to_string(), "compute_full_subgroups".to_string()]);
        let mut b = a.clone();
        b.limits.subgroup_size = 64;
        b.limits.max_subgroup_size = 64;
        assert_ne!(modes(&Offer::from_report(a), &everything_float()).digest(), modes(&Offer::from_report(b), &everything_float()).digest());
    }

    /// The device fact of the pixel interlock, on made-up reports both ways (owner G372, G391): offered (the extension and its feature)
    /// declares it; the feature without the extension, the extension without the feature, or neither does not; the digest changes only where
    /// it is offered; withheld by name it reads as a device that does not report it; no decision reads the device's name or version.
    #[test]
    fn the_pixel_interlock_follows_the_report_alone() {
        let float = everything_float();
        let offered = modes(&Offer::from_report(Report::everything()), &float);
        assert!(offered.pixel_interlock);
        let mut no_ext = Report::everything();
        no_ext.extensions.remove("VK_EXT_fragment_shader_interlock");
        let mut no_feature = Report::everything();
        no_feature.features.fragment_shader_pixel_interlock = false;
        for r in [no_ext, no_feature, Report::nothing()] {
            assert!(!modes(&Offer::from_report(r), &float).pixel_interlock);
        }
        let mut r = Report::everything();
        assert_eq!(withhold(&mut r, &["pixel_interlock".to_string()]), vec!["pixel_interlock".to_string()]);
        let withheld = modes(&Offer::from_report(r), &float);
        assert!(!withheld.pixel_interlock);
        // Everything else is unchanged by it, and the digest is the one of the modes without the word.
        assert_eq!(withheld, Modes { pixel_interlock: false, ..offered });
        assert_ne!(withheld.digest(), offered.digest());
        assert_eq!(Modes::NONE.digest_bits(), Modes { pixel_interlock: false, ..Modes::NONE }.digest_bits());
        assert!(offered.rows().iter().any(|r| r.starts_with("mode pixel_interlock offered")));
        assert!(withheld.rows().iter().any(|r| r.starts_with("mode pixel_interlock not offered")));
        let mut named = Report::everything();
        named.name = "another".into();
        named.api_version = vk::make_api_version(0, 1, 4, 0);
        assert_eq!(modes(&Offer::from_report(named), &float).pixel_interlock, offered.pixel_interlock);
    }
}
