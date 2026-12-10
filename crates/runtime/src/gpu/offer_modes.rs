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
//! Tests on made-up reports: a device that offers everything, one that offers nothing, the second device of the reference
//! machine's report and its first, and the withhold names.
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
}

impl Modes {
    /// No device (a unit test that builds none): nothing declared, nothing required.
    pub const NONE: Modes = Modes { max_reconv: false, nan_preserve: 0, subgroup32: vk::ShaderStageFlags::empty(), compute_full32: false, float_controls: 0, early_and_late: false, pixel_interlock: false };

    /// The modes as one 64-bit FNV-1a over every field, in 16 hex digits: the key part of every store (`direct::store` identity and
    /// folder, the stored translation fingerprint, the pipeline cache's) that a translation's modes decide.
    pub fn digest(&self) -> String {
        format!("{:016x}", self.digest_bits())
    }

    /// The digest as a number (`digest`'s 16 hex digits).
    pub fn digest_bits(&self) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        let early_and_late = if self.early_and_late { Some(0x4541_4C54u32) } else { None };
        let pixel_interlock = if self.pixel_interlock { Some(0x5049_4C4Bu32) } else { None };
        // (The early and late and the pixel interlock words are part of the digest only where the device offers them: a device that does not keeps the digest it had.)
        for w in [u32::from(self.max_reconv), self.nan_preserve, self.subgroup32.as_raw(), u32::from(self.compute_full32), self.float_controls].into_iter().chain(early_and_late).chain(pixel_interlock) {
            for b in w.to_le_bytes() {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
        h
    }

    /// One census row per mode, then the digest (printed once at device creation and in every census).
    pub fn rows(&self) -> Vec<String> {
        vec![
            format!("mode max_reconv {}", if self.max_reconv { "declared where a module's subgroup operations run after a divergence" } else { "not offered: those modules are refused (reconvergence_not_offered)" }),
            format!("mode nan_preserve widths {:#05b}", self.nan_preserve),
            format!("mode subgroup32 stages {:?}", self.subgroup32),
            format!("mode compute_full32 {}", self.compute_full32),
            format!("mode float_controls {:#x}", self.float_controls),
            format!("mode early_and_late {}", if self.early_and_late { "offered: EarlyAndLateFragmentTests declared for programs that write memory under an early-then-late Z_ORDER" } else { "not offered: EarlyFragmentTests where the program cannot change the late test, else late tests (ps_store_late_fallback)" }),
            format!("mode pixel_interlock {}", if self.pixel_interlock { "offered: primitive ordered pixel shading declares PixelInterlockOrderedEXT" } else { "not offered: primitive ordered pixel shading draws in the plain order (ps_overlap_order_unoffered)" }),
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
    Modes { max_reconv, nan_preserve, subgroup32, compute_full32, float_controls: float.key(), early_and_late, pixel_interlock }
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

/// The named refusal of a module (its SPIR-V `spirv`) on this device: its subgroup operations run after a divergence and the device
/// does not offer maximal reconvergence. None where no device exists (unit tests that build none).
pub fn reconvergence_refusal(spirv: &[u32]) -> Option<&'static str> {
    reconvergence_refusal_with(known().then(current), spirv)
}

fn reconvergence_refusal_with(m: Option<&Modes>, spirv: &[u32]) -> Option<&'static str> {
    let m = m?;
    (!m.max_reconv && rdna::translate::after_divergence(spirv)).then_some(REFUSAL_RECONVERGENCE)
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
        assert_eq!(m, Modes { float_controls: FloatFacts::NONE.key(), ..Modes::NONE });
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
        assert_eq!(rows.len(), 8);
        assert_eq!(rows[7], format!("modes digest {}", m.digest()));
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
