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
//! The guest's cross-lane code runs on the subgroup size the device gives a stage ([`Modes::frame`], `rdna::translate::sgframe`): a
//! stage in [`Modes::subgroup32`] (the pipeline requires 32 lanes) and any stage of a device whose default is 32 is `Exact32`, the
//! translation made before frames existed; a stage of 64 or 128 lanes is `Wide`, the guest wave a window of the subgroup; a size that
//! cannot hold a guest wave (below 32, above 128, not a power of two) is `Refused`, and the translator names it at the first guest
//! cross-lane form. A compute stage requires [`Modes::compute_lanes`] lanes (full subgroups) where the device allows it.
//!
//! Tests on made-up reports: a device that offers everything, one that offers nothing, the second device of the reference
//! machine's report and its first, the withhold names, and the subgroup size rule (default 32, a second device that can require a
//! size for compute only, one with no size control, defaults of 16, 48 and 256, and a compute stage that can only run 128 lanes).
//!
//! Cost: [`modes`] runs once at device creation. [`current`] is one `OnceLock` read. [`Modes::frame`] is a few comparisons, once per
//! translation (never per draw or dispatch). [`Modes::needs_reconvergence_declared`] and [`reconvergence_refusal`] scan one module's
//! words once per translation or shader object creation; the withhold names are read once per process.

use super::offer::{Offer, Report};
use super::spirv_code::FloatFacts;
use ash::vk;
use rdna::translate::SgFrame;
use std::sync::OnceLock;

/// The refusal for a module whose subgroup operations run after its invocations may have diverged, on a device that does not offer
/// maximal reconvergence (`VK_KHR_shader_maximal_reconvergence` with `shaderMaximalReconvergence` and, which the extension
/// requires, `shaderSubgroupUniformControlFlow`): Vulkan's "Shader Execution" promises such a module's subgroup operations that
/// the invocations of a subgroup are together at a structured merge only to a module that declares `MaximallyReconvergesKHR`.
pub const REFUSAL_RECONVERGENCE: &str = "reconvergence_not_offered";

/// The word the digest takes in when push descriptors are not offered (the set-layout mode).
const PUSH_NOT_OFFERED_WORD: u32 = 0x5055_5345;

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
    /// the device's choice, and the guest's cross-lane code is translated for that size ([`Modes::frame`]). False
    /// where the default is 32 (nothing to require) and for [`Modes::NONE`].
    pub subgroup_default_not_32: bool,
    /// The default subgroup size (`subgroupSize`) a stage without a required size runs in: the lanes of its [`SgFrame`] (`frame`). 0 for
    /// [`Modes::NONE`] and a report that gives none.
    pub gfx_lanes: u32,
    /// The subgroup size a compute pipeline requires with full subgroups (`subgroupSizeControl`, `computeFullSubgroups`, COMPUTE in
    /// `requiredSubgroupSizeStages`): 32 where `compute_full32`, else the smallest power of two from 32 within the device's minimum and
    /// maximum; 0 where none can be required (the lane identity programs are refused, `lane_identity_device`).
    pub compute_lanes: u32,
    /// What the device offers for float controls and shader types (`FloatFacts::key`).
    pub float_controls: u32,
    /// Pixel stages whose program writes memory under a Z_ORDER that tests early and late declare `EarlyAndLateFragmentTestsAMD` (the
    /// device offers VK_AMD_shader_early_and_late_fragment_tests and its feature `shaderEarlyAndLateFragmentTests`). Where it does not
    /// the named fallback is `EarlyFragmentTests` when the program cannot change the late test, else the late tests, counted
    /// (`ps_store_late_fallback`; `targets::ps_order`).
    pub early_and_late: bool,
    /// Primitive ordered pixel shading (DB_SHADER_CONTROL.PRIMITIVE_ORDERED_PIXEL_SHADER) is declared as Vulkan's pixel interlock
    /// (`PixelInterlockOrderedEXT` with begin and end around the program): the device offers VK_EXT_fragment_shader_interlock and its
    /// feature `fragmentShaderPixelInterlock`. Without that offer a draw requesting ordered pixels stops
    /// with `ps_overlap_order_unoffered` (`targets::pops_form`).
    pub pixel_interlock: bool,
    /// Vulkan memory model with Device scope for availability and visibility in a POPS region.
    pub pops_memory_model: bool,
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
    /// Programs may take the push layout: the device offers VK_KHR_push_descriptor with `maxPushDescriptors` of at least 32
    /// (`native_frame::setpool::push_offered`). Where it does not, every program takes an ordinary set layout
    /// (`native_frame::setpool::push_switch`).
    pub push_descriptors: bool,
    /// The device offers VK_EXT_post_depth_coverage (the extension; no feature structure, `offer.rs` `SampleMaskPostDepthCoverage`): a pixel
    /// program whose draw asks for the coverage after the depth and stencil tests (DB_SHADER_CONTROL.PRE_SHADER_DEPTH_COVERAGE_ENABLE) gets the
    /// second form that declares `PostDepthCoverage` (`rdna::translate::Spec::post_depth_coverage`); where it is not offered the draw is the named
    /// stop `post_depth_coverage_unoffered`. Not part of the digest (no stored module depends on it: the form is session-only, `forms`).
    pub post_depth_coverage: bool,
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

    /// No device (a unit test that builds none): nothing declared, nothing required; the push layout stays what the engine's stores
    /// are made with (so a tool or test that builds no device keys its store as every store was keyed before the mode existed).
    pub const NONE: Modes = Modes { max_reconv: false, nan_preserve: 0, subgroup32: vk::ShaderStageFlags::empty(), compute_full32: false, subgroup_default_not_32: false, gfx_lanes: 0, compute_lanes: 0, float_controls: 0, stencil_export: true, push_descriptors: true, early_and_late: false, pixel_interlock: false, pops_memory_model: false, lod: [false; 3], post_depth_coverage: false };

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
            if self.pops_memory_model {
                fold(0x504D_454D);
            }
        }
        // Store keys for the original push layout keep their digest. Ordinary sets use a distinct key.
        if !self.push_descriptors {
            fold(PUSH_NOT_OFFERED_WORD);
        }
        // Folded only where the default is not 32, so a device whose default is 32 keeps the digest (and the stores) it had, and a
        // device whose default is not 32 never shares one with it: its stages left out of `subgroup32` refuse what needs 32 lanes.
        // The sizes the guest's cross-lane code is translated for (`frame`) are folded there too, for the same reason.
        if self.subgroup_default_not_32 {
            fold(1);
            fold(self.gfx_lanes);
            fold(self.compute_lanes);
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

    /// What the translation does about the subgroup size of `stage` on this device (`rdna::translate::sgframe`), from what the device
    /// offers only. A stage the pipeline gives 32 lanes ([`Modes::subgroup32`]) is `Exact32`. A compute stage runs in the subgroups its
    /// pipeline requires ([`Modes::compute_lanes`]; none required: `Exact32`, the translation's own lane identity refusals apply). Any
    /// other stage runs in the default size: `Exact32` where it is 32, else the frame of that size (`SgFrame::for_size`).
    pub fn frame(&self, stage: vk::ShaderStageFlags) -> SgFrame {
        if self.subgroup32.contains(stage) {
            return SgFrame::Exact32;
        }
        if stage == vk::ShaderStageFlags::COMPUTE {
            return if self.compute_lanes == 0 { SgFrame::Exact32 } else { SgFrame::for_size(self.compute_lanes) };
        }
        if !self.subgroup_default_not_32 {
            return SgFrame::Exact32;
        }
        SgFrame::for_size(self.gfx_lanes)
    }

    /// The subgroup size the translation is told for `stage` (`rdna::translate::translate_for_stage`), from what the device offers only:
    /// 32 for a stage whose pipeline requires 32 lanes ([`Modes::subgroup32`]); the size a compute pipeline requires with full subgroups
    /// ([`Modes::compute_lanes`]) where it can; otherwise the device's reported default (`subgroupSize`, [`Modes::gfx_lanes`]: Vulkan
    /// gives a stage with no required size, no `ALLOW_VARYING_SUBGROUP_SIZE` and SPIR-V below 1.6 that size). 0 where the device gave
    /// none (no device, a report without one): the not-told route, with its named warning. It is a function of the fields the digest
    /// holds: where the default is 32 (`gfx_lanes` is not folded) it is 32 for every stage that has a size at all.
    pub fn stage_lanes(&self, stage: vk::ShaderStageFlags) -> u32 {
        if self.subgroup32.contains(stage) {
            return 32;
        }
        if stage == vk::ShaderStageFlags::COMPUTE && self.compute_lanes != 0 {
            return self.compute_lanes;
        }
        self.gfx_lanes
    }

    /// The translation of a guest program for `stage` on this device: the frame ([`Modes::frame`]) and the size ([`Modes::stage_lanes`])
    /// reach `rdna::translate::translate_for_stage`, so the guest's cross-lane code takes the route the device's subgroup gives it (the
    /// exchange, one shuffle in a window of the subgroup, or a named refusal). Once per translation; nothing per draw or dispatch.
    pub fn translate(&self, code: &[rdna::Inst], plan: &rdna::analysis::Plan, spec: &rdna::translate::Spec) -> Result<rdna::translate::Output, String> {
        let flags = stage_flags(spec.stage);
        rdna::translate::translate_for_stage(code, plan, spec, self.frame(flags), self.stage_lanes(flags), self.pops_memory_model)
    }

    pub(in crate::gpu) fn lowering_profile(&self, offer: &Offer, stage: rdna::translate::Stage) -> rdna::native_lowering::Profile {
        let stage = stage_flags(stage);
        let report = &offer.report;
        let limits = &report.limits;
        let subgroup_stages = limits.subgroup_supported_stages;
        let ops = limits.subgroup_supported_operations;
        let subgroup = subgroup_stages.contains(stage) && ops.contains(vk::SubgroupFeatureFlags::BASIC);
        rdna::native_lowering::Profile {
            subgroup_lanes: if subgroup { self.stage_lanes(stage) } else { 0 },
            full_compute_subgroups: subgroup && stage == vk::ShaderStageFlags::COMPUTE
                && self.compute_lanes != 0 && report.features.compute_full_subgroups,
            subgroup_ballot: subgroup && ops.contains(vk::SubgroupFeatureFlags::BALLOT),
            subgroup_shuffle: subgroup && ops.contains(vk::SubgroupFeatureFlags::SHUFFLE),
            subgroup_aggregation: subgroup && self.max_reconv
                && ops.contains(vk::SubgroupFeatureFlags::BALLOT | vk::SubgroupFeatureFlags::ARITHMETIC),
            pops_memory_model: self.pops_memory_model,
        }
    }

    pub(crate) fn translate_replay_observed(
        &self, code: &[rdna::Inst], plan: &rdna::analysis::Plan, spec: &rdna::translate::Spec,
        visit: impl FnMut(rdna::translate::what_if::Visit),
    ) -> Result<rdna::translate::Output, String> {
        let flags = stage_flags(spec.stage);
        rdna::translate::what_if::pops_checks::translate(
            code, plan, spec, self.frame(flags), self.stage_lanes(flags), self.pops_memory_model, visit,
        )
    }

    pub(crate) fn translate_sealed<const REPLAY: bool>(
        &self, code: &[rdna::Inst], plan: &rdna::analysis::Plan, spec: &rdna::translate::Spec,
        batch: &mut rdna::seal::WitnessBatch,
        source: crate::seal_audit::translation_replay::Operands,
        visit: impl FnMut(rdna::translate::what_if::Visit),
    ) -> Result<rdna::translate::Output, String> {
        let flags = stage_flags(spec.stage);
        rdna::translate::translate_lowering_inputs_sealed::<REPLAY>(
            code, plan, spec, self.frame(flags), self.stage_lanes(flags), self.pops_memory_model, batch,
            |check, pc| source.check(check, pc.map_or(u64::from(u32::MAX) + 1, u64::from)),
            crate::seal_audit::translation_replay::related_input,
            |pc| source.wave(pc), visit,
        )
    }

    pub(super) fn translate_observed(
        &self,
        code: &[rdna::Inst],
        plan: &rdna::analysis::Plan,
        spec: &rdna::translate::Spec,
        visits: &mut Vec<rdna::translate::what_if::Visit>,
    ) -> Result<rdna::translate::Output, String> {
        let flags = stage_flags(spec.stage);
        rdna::translate::what_if::translate_observed(
            code, plan, spec, self.frame(flags), self.stage_lanes(flags), self.pops_memory_model, visits,
        )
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
                    format!(
                        "default is {} lanes: 32 required in {:?} (compute requires {}); other stages run the guest wave as a window of the subgroup, or refuse by name (frame {:?})",
                        self.gfx_lanes, self.subgroup32, self.compute_lanes, self.frame(vk::ShaderStageFlags::FRAGMENT)
                    )
                } else {
                    "default is 32: nothing to require".to_string()
                }
            ),
            format!("mode float_controls {:#x}", self.float_controls),
            format!("mode early_and_late {}", if self.early_and_late { "offered: EarlyAndLateFragmentTests declared for programs that write memory under an early-then-late Z_ORDER" } else { "not offered: EarlyFragmentTests where the program cannot change the late test, else late tests (ps_store_late_fallback)" }),
            format!("mode pixel_interlock {}", if self.pixel_interlock { "offered: primitive ordered pixel shading declares PixelInterlockOrderedEXT" } else { "not offered: primitive ordered pixel shading refuses with ps_overlap_order_unoffered" }),
            format!("mode lod_feedback stages (vertex, fragment, compute) {:?}", self.lod),
            format!(
                "mode stencil_export {}",
                if self.stencil_export {
                    "offered: a pixel program that exports a stencil value keeps the export in its module"
                } else {
                    "not offered: every pixel module drops the stencil export; a draw that consumes the exported reference is refused (stencil_export_unsupported)"
                }
            ),
            format!("mode push_descriptors {}", if self.push_descriptors { "offered: programs of at most 32 descriptors take the push layout" } else { "not offered: every program takes an ordinary set layout" }),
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
    // The size a compute pipeline requires: 32 where it can; else the smallest power of two from 32 within the device's range (a device
    // whose smallest size is above 32), where size control, full subgroups and the compute stage are all offered.
    let size_for_compute = f.subgroup_size_control && f.compute_full_subgroups && l.required_subgroup_size_stages.contains(vk::ShaderStageFlags::COMPUTE);
    let wide = 32u32.max(l.min_subgroup_size.max(1).next_power_of_two());
    let compute_lanes = if compute_full32 {
        32
    } else if size_for_compute && wide <= l.max_subgroup_size {
        wide
    } else {
        0
    };
    // VK_EXT_shader_stencil_export has no feature structure: the extension listed is the offer (`offer.rs`, `StencilExportEXT`).
    let stencil_export = r.extensions.contains("VK_EXT_shader_stencil_export");
    let post_depth_coverage = r.extensions.contains("VK_EXT_post_depth_coverage");
    let push_descriptors = crate::gpu::native_frame::setpool::push_offered(r);
    // VK_AMD_shader_early_and_late_fragment_tests: the extension and its feature (a feature of an extension the device does not offer
    // reads false in the report, so the extension is named here as well, as for reconvergence).
    let early_and_late = f.shader_early_and_late_fragment_tests && r.extensions.contains("VK_AMD_shader_early_and_late_fragment_tests");
    // VK_EXT_fragment_shader_interlock: the extension and its feature `fragmentShaderPixelInterlock` (named in both places, as above).
    let pixel_interlock = f.fragment_shader_pixel_interlock && r.extensions.contains("VK_EXT_fragment_shader_interlock");
    let pops_memory_model = pixel_interlock && f.vulkan_memory_model && f.vulkan_memory_model_device_scope;
    Modes { max_reconv, nan_preserve, subgroup32, compute_full32, subgroup_default_not_32: l.subgroup_size != 32, gfx_lanes: l.subgroup_size, compute_lanes, float_controls: float.key(), stencil_export, push_descriptors, early_and_late, pixel_interlock, pops_memory_model, lod: lod_stages(r), post_depth_coverage }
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
    #[cfg(test)]
    if test_scope::no_device() {
        return &NONE;
    }
    MODES.get().unwrap_or(&NONE)
}

/// The Vulkan stage a guest stage runs as.
fn stage_flags(stage: rdna::translate::Stage) -> vk::ShaderStageFlags {
    use rdna::translate::Stage;
    match stage {
        Stage::Vertex => vk::ShaderStageFlags::VERTEX,
        Stage::Fragment => vk::ShaderStageFlags::FRAGMENT,
        Stage::Compute => vk::ShaderStageFlags::COMPUTE,
        Stage::MeshGs(_) => vk::ShaderStageFlags::MESH_EXT,
        Stage::TessEval => vk::ShaderStageFlags::TESSELLATION_EVALUATION,
    }
}

/// The translation every native store build and live decode site makes (`shaders::translate_code_unkept`, `stagedecode`'s translation,
/// `forms::translate_form`): the current device's frame and subgroup size for the spec's stage ([`Modes::translate`]; no device, as in
/// a unit test that builds none: the 32-lane frame and a size not told, `rdna::translate::translate`'s own words).
pub fn translate_stage(code: &[rdna::Inst], plan: &rdna::analysis::Plan, spec: &rdna::translate::Spec) -> Result<rdna::translate::Output, String> {
    current().translate(code, plan, spec)
}

/// The frame of a stage of the guest's program on this device (`Modes::frame` of the current modes; `Exact32` where no device exists,
/// as in a unit test that builds none).
pub fn frame_of(stage: rdna::translate::Stage) -> SgFrame {
    current().frame(stage_flags(stage))
}

/// Whether the device's modes are known (a device exists): the refusals below apply only then, as `offer::current` does.
pub fn known() -> bool {
    #[cfg(test)]
    if test_scope::no_device() {
        return false;
    }
    MODES.get().is_some()
}

/// Test builds only (no code in the shipping build): the device modes are one process-wide value that the first test to make a device
/// sets for good, so a test whose result is a golden (a hash of translated words, a store key) must not read them as they happen to
/// stand. [`test_scope::without_device`] makes this thread read none (as before any device exists) until the guard drops, whatever
/// any device test did before or does meanwhile on its own thread; the device tests keep the process value they need.
#[cfg(test)]
pub(in crate::gpu) mod test_scope {
    use std::cell::Cell;

    thread_local! {
        /// True: this thread reads no device modes; false: the process value.
        static NO_DEVICE: Cell<bool> = const { Cell::new(false) };
    }

    pub(super) fn no_device() -> bool {
        NO_DEVICE.with(|c| c.get())
    }

    /// Restores what the thread read before (a guard inside a guard keeps the outer one on drop).
    pub struct Guard(bool);

    impl Drop for Guard {
        fn drop(&mut self) {
            NO_DEVICE.with(|c| c.set(self.0));
        }
    }

    /// This thread reads [`super::Modes::NONE`] and an unknown device until the guard drops.
    #[must_use = "the guard restores the modes when it drops"]
    pub fn without_device() -> Guard {
        Guard(NO_DEVICE.with(|c| c.replace(true)))
    }
}

/// The named refusal of a module (its SPIR-V `spirv`) on this device, from the modes alone: its subgroup operations run after a
/// divergence and the device does not offer maximal reconvergence ([`REFUSAL_RECONVERGENCE`]). The subgroup size is not decided here:
/// the translator names it at the first guest cross-lane form of a stage whose size cannot hold a guest wave ([`Modes::frame`]). One
/// scan of the words per check, once per module load (never per draw or dispatch). None where no device exists (unit tests that build
/// none).
pub fn reconvergence_refusal(spirv: &[u32]) -> Option<&'static str> {
    reconvergence_refusal_with(known().then(current), spirv)
}

pub(in crate::gpu) fn reconvergence_refusal_with(m: Option<&Modes>, spirv: &[u32]) -> Option<&'static str> {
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
mod off_spirv_base;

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
        assert_eq!(m, Modes { float_controls: FloatFacts::NONE.key(), subgroup_default_not_32: true, stencil_export: false, push_descriptors: false, ..Modes::NONE });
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
        assert_eq!(m.compute_lanes, 0);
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
        assert_eq!(rows.len(), 12);
        assert!(rows.iter().any(|r| r.starts_with("mode lod_feedback ")));
        assert_eq!(rows[11], format!("modes digest {}", m.digest()));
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
            if m.pops_memory_model {
                fold(0x504D_454D);
            }
        }
        if !m.push_descriptors {
            fold(PUSH_NOT_OFFERED_WORD);
        }
        if m.subgroup_default_not_32 {
            fold(1);
            fold(m.gfx_lanes);
            fold(m.compute_lanes);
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

    /// A made-up report: default subgroup size `default`, sizes `min..=max`, `stages` able to require a size, everything else offered.
    fn sized(default: u32, min: u32, max: u32, stages: vk::ShaderStageFlags) -> Report {
        let mut r = Report::everything();
        r.limits.subgroup_size = default;
        r.limits.min_subgroup_size = min;
        r.limits.max_subgroup_size = max;
        r.limits.required_subgroup_size_stages = stages;
        r
    }

    fn modes_of(r: Report) -> Modes {
        modes(&Offer::from_report(r), &everything_float())
    }

    const STAGES: [vk::ShaderStageFlags; 4] =
        [vk::ShaderStageFlags::VERTEX, vk::ShaderStageFlags::GEOMETRY, vk::ShaderStageFlags::FRAGMENT, vk::ShaderStageFlags::COMPUTE];

    /// The warnings of a compute program (`words`, a group of `threads` threads, wave32) translated in `frame`.
    fn cs_warnings(words: &[u32], threads: u32, frame: SgFrame) -> Vec<String> {
        use crate::gpu::native_pass::direct::store::compute::{native_spec, ComputeRegs};
        let regs = ComputeRegs { rsrc1: 0, rsrc2: 0, num_thread: [threads, 1, 1] };
        let spec = native_spec(&regs, false, Vec::new());
        let code = rdna::decode_program(words).unwrap();
        let plan = rdna::analysis::analyze(&code, 0, 0);
        rdna::translate::translate_in_frame(&code, &plan, &spec, frame).unwrap().warnings
    }

    /// `v_or_b32 v1, v1, v1` with DPP row_shr 1 (a guest cross-lane form), then the end of the program.
    fn dpp_program() -> Vec<u32> {
        let mut p = crate::gpu::lane_probe::asm::vop2_dpp("v_or_b32", 1, 1, 1, 0x111, 0, 0, 0xF, 0xF);
        p.push(0xBF81_0000);
        p
    }

    /// (a) The must-change-nothing case: a default of 32 (the owner's device, `everything`): every stage is `Exact32`, no field of the
    /// frame is in the digest, which is the five-word digest it was before the fields existed.
    #[test]
    fn a_device_whose_default_is_32_changes_nothing() {
        for r in [Report::everything(), owner_report()] {
            let m = modes_of(r);
            assert!(!m.subgroup_default_not_32);
            assert_eq!(m.compute_lanes, 32);
            for stage in STAGES {
                assert_eq!(m.frame(stage), SgFrame::Exact32);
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
        // No device: Exact32 and the program's words are those of `translate`.
        assert_eq!(frame_of(rdna::translate::Stage::Fragment), SgFrame::Exact32);
        assert_eq!(Modes::NONE.frame(vk::ShaderStageFlags::VERTEX), SgFrame::Exact32);
        // Two devices that both require nothing but differ in the default never share a digest.
        let mut a = Report::everything();
        withhold(&mut a, &["subgroup_size_control".to_string(), "compute_full_subgroups".to_string()]);
        let mut b = a.clone();
        b.limits.subgroup_size = 64;
        b.limits.max_subgroup_size = 64;
        assert_ne!(modes_of(a).digest(), modes_of(b).digest());
    }

    /// (b) The second device (default 64, sizes 32 to 64, only compute can require one): compute keeps 32 required lanes and its frame
    /// (`Exact32`); vertex and fragment are `Wide(64)` and a guest cross-lane form in them is not refused (no refusal by size).
    #[test]
    fn the_second_device_runs_graphics_as_a_window_of_64_lanes_and_compute_in_32() {
        let m = modes_of(second_report());
        assert_eq!((m.gfx_lanes, m.compute_lanes), (64, 32));
        assert_eq!(m.subgroup32, vk::ShaderStageFlags::COMPUTE);
        assert_eq!(m.frame(vk::ShaderStageFlags::COMPUTE), SgFrame::Exact32);
        for stage in [vk::ShaderStageFlags::VERTEX, vk::ShaderStageFlags::GEOMETRY, vk::ShaderStageFlags::FRAGMENT] {
            assert_eq!(m.frame(stage), SgFrame::Wide(64));
        }
        // A compute program with a DPP form: unchanged by the frame it is built in (`Exact32`), and not refused where it is `Wide(64)` (a
        // group of 64 threads is whole subgroups of 64).
        assert!(cs_warnings(&dpp_program(), 64, m.frame(vk::ShaderStageFlags::COMPUTE)).is_empty());
        assert!(cs_warnings(&dpp_program(), 64, SgFrame::Wide(64)).is_empty());
        // The digest holds the sizes: the same device with another default is another digest.
        let mut r = second_report();
        r.limits.subgroup_size = 128;
        r.limits.max_subgroup_size = 128;
        assert_ne!(modes_of(r).digest(), m.digest());
    }

    /// (c) No size control, default 64: graphics `Wide(64)`; compute can require nothing: no required lanes and the translation's
    /// frame is the 32-lane one (the pipeline refuses a lane identity program by name, `lane_identity_device`).
    #[test]
    fn a_device_with_no_size_control_runs_graphics_wide_and_cannot_require_compute_lanes() {
        let mut r = second_report();
        withhold(&mut r, &["subgroup_size_control".to_string()]);
        let m = modes_of(r);
        assert!(m.subgroup_default_not_32);
        assert_eq!((m.subgroup32, m.compute_full32, m.compute_lanes), (vk::ShaderStageFlags::empty(), false, 0));
        for stage in [vk::ShaderStageFlags::VERTEX, vk::ShaderStageFlags::FRAGMENT] {
            assert_eq!(m.frame(stage), SgFrame::Wide(64));
        }
        assert_eq!(m.frame(vk::ShaderStageFlags::COMPUTE), SgFrame::Exact32);
        // The nothing report (size 0) is a size no subgroup has: refused by name where it matters.
        let none = modes(&Offer::from_report(Report::nothing()), &nothing_float());
        assert_eq!(none.frame(vk::ShaderStageFlags::FRAGMENT), SgFrame::Refused("subgroup_size_not_power_of_two"));
    }

    /// (d) A default of 16, no size control: the guest forms are refused by name at the form; a program with none is not refused.
    #[test]
    fn a_default_of_16_refuses_the_guest_forms_by_name_and_nothing_else() {
        let m = modes_of(sized(16, 16, 16, vk::ShaderStageFlags::empty()));
        let frame = m.frame(vk::ShaderStageFlags::FRAGMENT);
        assert_eq!(frame, SgFrame::Refused("subgroup_below_guest_wave"));
        let w = cs_warnings(&dpp_program(), 64, frame);
        assert!(w.iter().any(|x| x.starts_with("subgroup_below_guest_wave: ") && x.contains("DPP")), "{w:?}");
        // A module with no guest cross-lane form (only the end of the program) is not refused.
        assert!(cs_warnings(&[0xBF81_0000], 64, frame).is_empty());
    }

    /// (e) A default of 256 (a ballot is four 32-bit words): `subgroup_over_ballot_width`.
    #[test]
    fn a_default_of_256_is_over_the_ballot_width() {
        let m = modes_of(sized(256, 256, 256, vk::ShaderStageFlags::empty()));
        assert_eq!(m.frame(vk::ShaderStageFlags::FRAGMENT), SgFrame::Refused("subgroup_over_ballot_width"));
        let w = cs_warnings(&dpp_program(), 64, m.frame(vk::ShaderStageFlags::FRAGMENT));
        assert!(w.iter().any(|x| x.starts_with("subgroup_over_ballot_width: ")), "{w:?}");
        // 128 is the last size a ballot holds.
        assert_eq!(modes_of(sized(128, 128, 128, vk::ShaderStageFlags::empty())).frame(vk::ShaderStageFlags::FRAGMENT), SgFrame::Wide(128));
    }

    /// (f) A default of 48 is not a power of two (Vulkan: it is one): a broken report is refused by name.
    #[test]
    fn a_default_of_48_is_not_a_power_of_two() {
        let m = modes_of(sized(48, 48, 48, vk::ShaderStageFlags::empty()));
        assert_eq!(m.frame(vk::ShaderStageFlags::VERTEX), SgFrame::Refused("subgroup_size_not_power_of_two"));
    }

    /// (g) A device whose only subgroup size is 128 and that lets compute require it: compute requires 128 lanes with full subgroups, a
    /// group of 32 threads is not whole subgroups (a guest cross-lane form is refused), a group of 128 is.
    #[test]
    fn a_compute_stage_that_can_only_run_128_lanes_requires_them() {
        let m = modes_of(sized(128, 128, 128, vk::ShaderStageFlags::COMPUTE));
        assert!(!m.compute_full32 && m.subgroup32.is_empty());
        assert_eq!(m.compute_lanes, 128);
        assert_eq!(m.frame(vk::ShaderStageFlags::COMPUTE), SgFrame::Wide(128));
        let w = cs_warnings(&dpp_program(), 32, m.frame(vk::ShaderStageFlags::COMPUTE));
        assert!(w.iter().any(|x| x.starts_with("lane identity:") && x.contains("128-lane")), "{w:?}");
        assert!(cs_warnings(&dpp_program(), 128, m.frame(vk::ShaderStageFlags::COMPUTE)).is_empty());
        // Size control without computeFullSubgroups requires nothing.
        let mut r = sized(128, 128, 128, vk::ShaderStageFlags::COMPUTE);
        withhold(&mut r, &["compute_full_subgroups".to_string()]);
        assert_eq!(modes_of(r).compute_lanes, 0);
        // A device whose sizes run from 64 to 128 requires 64.
        assert_eq!(modes_of(sized(64, 64, 128, vk::ShaderStageFlags::COMPUTE)).compute_lanes, 64);
    }

    // ---- the size reaches the translation (fsgwave64) ----

    /// The wave64 `v_readlane_b32 s2, v1, 33` (a lane the 32-lane window does not hold) and the end of the program.
    fn readlane33() -> Vec<u32> {
        let mut p = crate::gpu::lane_probe::asm::vop3("v_readlane_b32_e64", 2, 257, 128 + 33, 0, 0);
        p.push(0xBF81_0000);
        p
    }

    /// Opcode counts of a SPIR-V module: (subgroup shuffles, control barriers).
    fn shuffles_and_barriers(spirv: &[u32]) -> (usize, usize) {
        let (mut i, mut sh, mut ba) = (5, 0, 0);
        while i < spirv.len() {
            match spirv[i] & 0xFFFF {
                345 => sh += 1,
                224 => ba += 1,
                _ => {}
            }
            i += ((spirv[i] >> 16) as usize).max(1);
        }
        (sh, ba)
    }

    /// The translation `m` makes of the lane-33 read for `stage` (wave64, a group of whole subgroups, 64 threads at least, for compute): its (shuffles, barriers) and
    /// warnings.
    fn lane33(m: &Modes, stage: rdna::translate::Stage) -> ((usize, usize), Vec<String>) {
        use crate::gpu::native_pass::direct::store::compute::{native_spec, ComputeRegs};
        let mut spec = native_spec(&ComputeRegs { rsrc1: 0, rsrc2: 0, num_thread: [m.stage_lanes(vk::ShaderStageFlags::COMPUTE).max(64), 1, 1] }, true, Vec::new());
        if stage != rdna::translate::Stage::Compute {
            spec.stage = stage;
            spec.lane_identity = false;
            spec.barycentric = true;
            spec.ps_input_addr = 0x2;
        }
        let code = rdna::decode_program(&readlane33()).unwrap();
        let plan = rdna::analysis::analyze(&code, spec.user_sgprs, 0);
        let out = m.translate(&code, &plan, &spec).unwrap();
        (shuffles_and_barriers(&out.spirv), out.warnings)
    }

    /// The size every stage's translation is told, for made-up reports of every kind: the device's default where a stage has no required
    /// size, 32 where the pipeline requires 32, the required size of compute, 0 where no size was reported.
    #[test]
    fn the_size_a_stage_is_translated_for_comes_from_what_the_device_offers() {
        let none = vk::ShaderStageFlags::empty();
        let gfx = [vk::ShaderStageFlags::VERTEX, vk::ShaderStageFlags::GEOMETRY, vk::ShaderStageFlags::FRAGMENT];
        let c = vk::ShaderStageFlags::COMPUTE;
        // Default 32: every stage is 32 lanes (the owner's report and one with everything on).
        for r in [Report::everything(), owner_report()] {
            let m = modes_of(r);
            for stage in STAGES {
                assert_eq!(m.stage_lanes(stage), 32, "{stage:?}");
            }
        }
        // Default 32 and no size control at all: the default is still the size.
        let mut r = Report::everything();
        withhold(&mut r, &["subgroup_size_control".to_string(), "compute_full_subgroups".to_string()]);
        let m = modes_of(r);
        assert_eq!(m.compute_lanes, 0);
        for stage in STAGES {
            assert_eq!(m.stage_lanes(stage), 32, "{stage:?}");
        }
        // The second device (default 64; only compute can require a size, 32): graphics 64, compute 32.
        let m = modes_of(second_report());
        for stage in gfx {
            assert_eq!(m.stage_lanes(stage), 64, "{stage:?}");
        }
        assert_eq!(m.stage_lanes(c), 32);
        // No size control, default 64: every stage runs the default; compute has no required size and is told the default.
        let mut r = second_report();
        withhold(&mut r, &["subgroup_size_control".to_string()]);
        let m = modes_of(r);
        for stage in STAGES {
            assert_eq!(m.stage_lanes(stage), 64, "{stage:?}");
        }
        // A required compute size is the size compute is told (64 of sizes 64 to 128, 128 of a device that has only 128).
        assert_eq!(modes_of(sized(64, 64, 128, c)).stage_lanes(c), 64);
        assert_eq!(modes_of(sized(64, 64, 128, c)).stage_lanes(vk::ShaderStageFlags::FRAGMENT), 64);
        assert_eq!(modes_of(sized(128, 128, 128, c)).stage_lanes(c), 128);
        // Sizes no wave fits in are still told as they are (the frame refuses them by name).
        for n in [16u32, 48, 256] {
            assert_eq!(modes_of(sized(n, n, n, none)).stage_lanes(vk::ShaderStageFlags::FRAGMENT), n);
        }
        // Not told: no device, and a report that gives no size.
        for stage in STAGES {
            assert_eq!(Modes::NONE.stage_lanes(stage), 0);
        }
        assert_eq!(modes(&Offer::from_report(Report::nothing()), &nothing_float()).stage_lanes(vk::ShaderStageFlags::FRAGMENT), 0);
    }

    /// The size is told only through fields the store key holds: two reports that tell a stage different sizes have different digests
    /// (where the default is 32 the size of every stage is 32 and the digest is the five-word one it was).
    #[test]
    fn the_store_key_changes_only_where_the_told_size_changes_the_module() {
        let all = |m: &Modes| STAGES.map(|s| m.stage_lanes(s));
        let reports = [
            Report::everything(),
            owner_report(),
            second_report(),
            sized(64, 64, 128, vk::ShaderStageFlags::COMPUTE),
            sized(128, 128, 128, vk::ShaderStageFlags::COMPUTE),
            sized(16, 16, 16, vk::ShaderStageFlags::empty()),
            sized(64, 64, 64, vk::ShaderStageFlags::empty()),
        ];
        let ms: Vec<Modes> = reports.into_iter().map(modes_of).collect();
        for (i, a) in ms.iter().enumerate() {
            for b in &ms[i + 1..] {
                // Told sizes differ: the key differs.
                if all(a) != all(b) {
                    assert_ne!(a.digest(), b.digest(), "{:?} and {:?} are told different sizes", all(a), all(b));
                }
            }
            // A default of 32 keeps the digest it had (no field of the size is folded), and tells 32 everywhere.
            if !a.subgroup_default_not_32 {
                assert_eq!(all(a), [32; 4]);
            }
        }
        // The fields of the size beside the digest's own are not folded where the default is 32: two such modes that differ only in
        // `gfx_lanes` (a report that gave no size) have one digest.
        let m = modes_of(owner_report());
        let mut other = m;
        other.gfx_lanes = 0;
        assert_eq!(m.digest(), other.digest());
    }

    /// The lane-33 read of a wave64 program, translated for the made-up reports: the exchange where the stage's subgroup is 32 lanes, one
    /// shuffle in the window where it is 64 or 128, a named refusal where no wave fits, and the frame's own words where no size was told.
    #[test]
    fn the_size_reaches_the_translation_of_a_wave64_lane_read() {
        use rdna::translate::Stage;
        let c = vk::ShaderStageFlags::COMPUTE;
        // A 32-lane report (default 32): compute takes the exchange (barriers, no shuffle, no warning); a pixel stage refuses by name.
        let m32 = modes_of(owner_report());
        let (counts, warn) = lane33(&m32, Stage::Compute);
        assert!(warn.is_empty() && counts.0 == 0 && counts.1 > 0, "{counts:?} {warn:?}");
        let (counts, warn) = lane33(&m32, Stage::Fragment);
        assert!(warn.first().is_some_and(|w| w.starts_with("wave64_lane_read_unexchanged:")), "{warn:?}");
        assert_eq!(counts.0, 1);
        // The second device (default 64, compute requires 32): compute the exchange; a pixel stage one shuffle in its 64-lane window.
        let m = modes_of(second_report());
        assert!(lane33(&m, Stage::Compute).1.is_empty() && lane33(&m, Stage::Compute).0 .1 > 0 && lane33(&m, Stage::Compute).0 .0 == 0);
        assert_eq!(lane33(&m, Stage::Fragment), ((1, 0), Vec::new()));
        assert_eq!(lane33(&m, Stage::Vertex), ((1, 0), Vec::new()));
        // 128 lanes in every stage (compute requires 128): one shuffle in the window, in compute too.
        let m = modes_of(sized(128, 128, 128, c));
        for stage in [Stage::Vertex, Stage::Fragment, Stage::Compute] {
            assert_eq!(lane33(&m, stage), ((1, 0), Vec::new()), "{stage:?}");
        }
        // 64 lanes with no size control: graphics a window; compute (no required size, told the default) still takes the exchange in a
        // uniform block.
        let mut r = second_report();
        withhold(&mut r, &["subgroup_size_control".to_string()]);
        let m = modes_of(r);
        assert_eq!(lane33(&m, Stage::Fragment), ((1, 0), Vec::new()));
        let (counts, warn) = lane33(&m, Stage::Compute);
        assert!(warn.is_empty() && counts.0 == 0 && counts.1 > 0, "{counts:?} {warn:?}");
        // 16 lanes: refused once, by the frame's name, in graphics.
        let m = modes_of(sized(16, 16, 16, vk::ShaderStageFlags::empty()));
        let (_, warn) = lane33(&m, Stage::Fragment);
        assert!(warn.len() == 1 && warn[0].starts_with("subgroup_below_guest_wave:"), "{warn:?}");
        // No device: the translation not told (the earlier warning, word for word).
        let (counts, warn) = lane33(&Modes::NONE, Stage::Fragment);
        assert!(warn.iter().any(|w| w.contains("wave64 lane read within the 32-lane subgroup")), "{warn:?}");
        assert_eq!(counts.0, 1);
    }

    /// Must change nothing: a wave32 program and a program with no cross-lane form translate to the same words with the size told or not,
    /// on a default of 32 and on a report without size control.
    #[test]
    fn a_wave32_program_and_a_device_without_size_control_translate_as_before() {
        use crate::gpu::native_pass::direct::store::compute::{native_spec, ComputeRegs};
        let mut no_control = Report::everything();
        withhold(&mut no_control, &["subgroup_size_control".to_string(), "compute_full_subgroups".to_string()]);
        let programs = [readlane33(), dpp_program(), vec![0xBF81_0000]];
        for r in [Report::everything(), owner_report(), no_control] {
            let m = modes_of(r);
            for words in &programs {
                let code = rdna::decode_program(words).unwrap();
                let plan = rdna::analysis::analyze(&code, 0, 0);
                let spec = native_spec(&ComputeRegs { rsrc1: 0, rsrc2: 0, num_thread: [64, 1, 1] }, false, Vec::new());
                let told = m.translate(&code, &plan, &spec).unwrap();
                let before = rdna::translate::translate(&code, &plan, &spec).unwrap();
                assert_eq!(told.spirv, before.spirv);
                assert_eq!(told.warnings, before.warnings);
            }
        }
    }

    /// Every native store build and live decode site translates through `offer_modes::translate_stage`, so the size reaches the
    /// translator at all of them: none calls the translator with a frame alone (`translate_in_frame`) or not told (`translate`) outside the
    /// old core's own path and the tests.
    #[test]
    fn the_size_reaches_every_translate_site() {
        let src = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        // The three sites: the store build (`translate_code_unkept`, which every store tool, compute store and loader goes through), the
        // live decode (`stagedecode`'s `translation`, every stage including compute) and the second form of a pixel program.
        for (file, what) in [("gpu/shaders.rs", "store build"), ("gpu/native_frame/stagedecode.rs", "live decode"), ("gpu/native_frame/forms.rs", "second form")] {
            let text = std::fs::read_to_string(src.join(file)).unwrap();
            assert!(text.contains("offer_modes::translate_stage("), "{what} ({file}) does not translate through offer_modes::translate_stage");
        }
        // No file of the runtime calls the frame-only or not-told translation outside tests and the old core's path (`shaders.rs`, which
        // keeps `translate::translate` for the old pipeline).
        fn walk(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
            for e in std::fs::read_dir(dir).unwrap() {
                let p = e.unwrap().path();
                if p.is_dir() {
                    walk(&p, out);
                } else if p.extension().is_some_and(|x| x == "rs") {
                    out.push(p);
                }
            }
        }
        let mut files = Vec::new();
        walk(&src, &mut files);
        for f in files {
            let text = std::fs::read_to_string(&f).unwrap();
            // Production text only: what is before the file's test module.
            let prod = text.split("#[cfg(test)]").next().unwrap();
            let name = f.file_name().unwrap().to_string_lossy().to_string();
            for call in ["translate::translate_in_frame(", "translate::translate_for_subgroup("] {
                assert!(!prod.contains(call), "{name} calls {call} (the size is not passed)");
            }
            if name != "shaders.rs" {
                assert!(!prod.contains("translate::translate(&"), "{name} calls translate::translate (the size is not passed)");
            }
        }
    }

    #[test]
    fn a_test_guard_reads_no_device_modes_on_its_thread_and_gives_back_what_it_found() {
        // (The process value is whatever a test that made a device left, if one ran: the guard never touches it, only what this thread reads.)
        assert!(!test_scope::no_device());
        {
            let _outer = test_scope::without_device();
            assert!(test_scope::no_device() && !super::known());
            assert_eq!(*super::current(), Modes::NONE);
            {
                let _inner = test_scope::without_device();
                assert!(!super::known());
            }
            assert!(test_scope::no_device() && !super::known(), "the inner guard leaves the outer one in force");
            // Another thread has its own state: it reads the process value.
            assert!(!std::thread::spawn(test_scope::no_device).join().unwrap());
        }
        assert!(!test_scope::no_device(), "the outer guard gives the process value back");
    }

    #[test]
    fn pops_memory_capability_and_cache_key_follow_the_report() {
        let float = everything_float();
        let get = |memory_model, device_scope| {
            let mut r = Report::everything();
            r.features.vulkan_memory_model = memory_model;
            r.features.vulkan_memory_model_device_scope = device_scope;
            modes(&Offer::from_report(r), &float)
        };
        let off = get(false, false);
        let on = get(true, true);
        assert!(off.pixel_interlock && on.pixel_interlock);
        assert!(on.pops_memory_model);
        assert_ne!(on.digest_bits(), off.digest_bits());
        assert_eq!(get(true, false).digest_bits(), off.digest_bits());
        assert_eq!(get(false, true).digest_bits(), off.digest_bits());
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
        assert_eq!(withheld, Modes { pixel_interlock: false, pops_memory_model: false, ..offered });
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
