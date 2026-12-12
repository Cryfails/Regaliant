//! The device side of the native compute store (lane F2): shape to program record to driver binary, and the
//! loader that gives `ComputeIndex` its device objects.
//!
//! `build` lowers every shape of an input folder's `compute` directory (`compute::ComputeShape`), writes the
//! program record beside the store (`compute/<id>.a7cp`), has the driver create the program's compute shader
//! object from the SPIR-V, saves the driver's binary in the compatible device's folder (`<id>-cs-<driver>.bin`, the
//! graphics binary envelope with the recipe rows), and proves it: the binary is read back, its recipe is
//! checked against the record, and the driver creates the object again from the binary alone. A shape the
//! lowering, the record or the driver cannot take is a named refusal; nothing is guessed.
//!
//! `load` is what a boot does: the records, each lowered again as a check, then the binaries, then the
//! objects handed to `ComputeIndex` (`ComputeStore::compute` answers from them). No compile happens.
//!
//! Layout: one push-descriptor set (the program's bindings, all compute stage) and a pipeline layout with no
//! push range (the native compute form takes a uniform SGPR block: `sgpr_pc` is false or the program is
//! refused `compute_sgpr_push`).

use crate::gpu::native_frame::hostlife::vk_lost;
use super::compute::{self, Census, ComputeIndex, ComputeProgram, Lowered, Refusal, contract::ComputeObject};
use super::tool::Folder;
use super::vulkan::Aligned;
use super::{BinaryHeader, PsFacts, bindings_hash, read_binary, recipe, write_binary};
use crate::gpu::native_pass::direct::device::Device;
use crate::gpu::native_pass::direct::shaders::Interface;
use crate::gpu::vk as runtime_vk;
use ash::vk;
use std::collections::BTreeSet;
use std::path::Path;
use std::time::Instant;

pub(crate) mod refusal {
    pub const SGPR_PUSH: &str = "compute_sgpr_push";
    pub const LAYOUT: &str = "compute_layout_refused";
    pub const CREATE: &str = "compute_create_failed";
    /// The device cannot give compute pipelines 32-lane full subgroups, which the lane identity of a whole-subgroup group needs.
    pub const LANE_IDENTITY_DEVICE: &str = "lane_identity_device";
    pub const BINARY: &str = "compute_binary_failed";
    pub const BINARY_UNREADABLE: &str = "compute_binary_unreadable";
    pub const RECIPE_DIFFERS: &str = "compute_recipe_differs";
    pub const RELOAD: &str = "compute_reload_failed";
    pub const RECORD_WRITE: &str = "compute_record_write_failed";
}

/// What one shape became.
#[derive(Clone, Debug)]
pub(crate) struct BuildRow {
    pub shape: u64,
    /// The registered content hash.
    pub cs: u64,
    pub wave64: bool,
    /// The program record's id (None: the shape was refused before a record existed).
    pub program: Option<u64>,
    /// `Ok(note)`: built and proven (the note names a caveat, or is empty); `Err`: the refusal.
    pub result: Result<String, Refusal>,
    pub create_us: u128,
}

impl BuildRow {
    pub(crate) fn text(&self) -> String {
        let program = self.program.map_or("-".to_string(), |p| format!("{p:016x}"));
        let (verdict, name, detail) = match &self.result {
            Ok(note) => ("built", note.as_str(), ""),
            Err(r) => ("refused", r.name.as_str(), r.detail.as_str()),
        };
        format!("shape {:016x} cs {:016x} wave64 {} program {program} {verdict} {} [{detail}] create_us {}",
            self.shape, self.cs, u8::from(self.wave64), if name.is_empty() { "-" } else { name }, self.create_us)
    }
}

/// The subgroup size a compute pipeline requires with full subgroups on this device (`Modes::compute_lanes`: 32 where the device can
/// give it, else its smallest size from 32; 0 where it cannot require one).
fn required_lanes() -> u32 {
    crate::gpu::offer_modes::current().compute_lanes
}

/// Whether the program's group is a whole number of the required subgroups (32 lanes, or `Modes::compute_lanes` where the device can
/// give only more), which its lane identity (`Spec::lane_identity`) is built on: the object is then made with that required subgroup
/// size and full subgroups (Vulkan spec, VkPipelineShaderStageCreateFlagBits REQUIRE_FULL_SUBGROUPS,
/// VkPipelineShaderStageRequiredSubgroupSizeCreateInfo; the local size in X, one row of all the threads (`T::identity`), a multiple
/// of the size). Where no size can be required the group is measured in 32 lanes, as the translation's identity is.
fn whole_subgroups_for(program: &ComputeProgram, lanes: u32) -> bool {
    program.regs().map_or(false, |regs| {
        full_group(regs.num_thread.map(|x| x & 0xFFFF), lanes) || program.cs.key_spec().is_ok_and(|s| s.lane_pad)
    })
}

fn full_group(local: [u32; 3], lanes: u32) -> bool {
    let threads: u64 = local.into_iter().map(|x| u64::from(x.max(1))).product();
    threads % u64::from(lanes.max(32)) == 0
}

/// Create an ephemeral form of the same bindless compute shader. It uses
/// the stored interface and the canonical subgroup creation rules.
pub(crate) fn replay_table_shader(
    code: &[rdna::Inst], spec: &rdna::translate::Spec,
) -> Result<crate::gpu::native_frame::compute::ReplayTableShader, &'static str> {
    let c = runtime_vk::ctx();
    let direct = c.direct.as_ref().ok_or("table_probe_shader_objects_disabled")?;
    let (words, seal, sites) = table_probe_words(code, spec)?;
    let stage = vk::ShaderStageFlags::COMPUTE;
    let layouts = [crate::gpu::native_frame::bindless::set_layout().map_err(|_| "table_probe_layout_unavailable")?];
    let interface = Interface { set_layouts: &layouts, push_ranges: &crate::gpu::native_frame::bindless::PUSH_RANGE, layout_generation: 0 };
    let required = required_lanes();
    let full = full_group(spec.cs_local_size, required) || spec.lane_pad;
    if full && required == 0 {
        return Err(refusal::LANE_IDENTITY_DEVICE);
    }
    let size = if full { Some(required) } else { c.wants_subgroup32(stage).then_some(32) };
    let shader = unsafe { direct.create_stage_full(&interface, stage, vk::ShaderStageFlags::empty(),
        vk::ShaderCodeTypeEXT::SPIRV, words_as_bytes(&words), size, full) }.map_err(|_| "table_probe_shader_unavailable")?;
    Ok(crate::gpu::native_frame::compute::ReplayTableShader { shader, seal, sites: sites.into() })
}

pub(crate) fn replay_graphics_table_shader(
    objects: &super::vulkan::PreparedObjects, code: &[rdna::Inst], spec: &rdna::translate::Spec,
    draw_index: rdna::translate::TableProbeDrawIndex,
) -> Result<crate::gpu::native_frame::compute::ReplayTableShader, &'static str> {
    create_replay_graphics_table_shader(&objects.interface(), objects.shaders.fragment != vk::ShaderEXT::null(), code, spec, draw_index)
}

pub(crate) fn create_replay_graphics_table_shader(
    interface: &Interface<'_>, fragment_bound: bool, code: &[rdna::Inst], spec: &rdna::translate::Spec,
    draw_index: rdna::translate::TableProbeDrawIndex,
) -> Result<crate::gpu::native_frame::compute::ReplayTableShader, &'static str> {
    use rdna::translate::Stage;
    let c = runtime_vk::ctx();
    let direct = c.direct.as_ref().ok_or("table_probe_shader_objects_disabled")?;
    let stage = table_probe_stage(spec.stage);
    let next = if spec.stage == Stage::Vertex && fragment_bound {
        vk::ShaderStageFlags::FRAGMENT
    } else {
        vk::ShaderStageFlags::empty()
    };
    let (words, seal, sites) = table_probe_words_for_draw(code, spec, draw_index)?;
    let shader = unsafe { direct.create_stage(interface, stage, next, vk::ShaderCodeTypeEXT::SPIRV,
        words_as_bytes(&words), c.wants_subgroup32(stage).then_some(32)) }
        .map_err(|_| "table_probe_shader_unavailable")?;
    Ok(crate::gpu::native_frame::compute::ReplayTableShader { shader, seal, sites: sites.into() })
}

fn table_probe_stage(stage: rdna::translate::Stage) -> vk::ShaderStageFlags {
    use rdna::translate::Stage;
    match stage {
        Stage::Vertex => vk::ShaderStageFlags::VERTEX,
        Stage::Fragment => vk::ShaderStageFlags::FRAGMENT,
        Stage::Compute => vk::ShaderStageFlags::COMPUTE,
        Stage::TessEval => vk::ShaderStageFlags::TESSELLATION_EVALUATION,
    }
}

pub(crate) fn graphics_table_probe_offer(
    stage: rdna::translate::Stage, offer: Option<&crate::gpu::offer::Offer>,
) -> Result<(), &'static str> {
    use rdna::translate::Stage;
    // Vulkan "Features": fragmentStoresAndAtomics "specifies whether storage
    // buffers and images support stores and atomic operations in the fragment
    // shader stage". vertexPipelineStoresAndAtomics covers the vertex stage.
    let offer = offer.ok_or("table_probe_graphics_device_offer_unavailable")?;
    if offer.stage_stores_refusal(stage == Stage::Vertex, stage == Stage::Fragment, true).is_some() {
        return Err("table_probe_graphics_stage_atomics_unavailable");
    }
    Ok(())
}

pub(crate) fn table_probe_draw_index_offer(
    offer: Option<&crate::gpu::offer::Offer>, draw_index: rdna::translate::TableProbeDrawIndex,
) -> Result<(), &'static str> {
    use rdna::translate::TableProbeDrawIndex;
    if draw_index == TableProbeDrawIndex::Single {
        return Ok(());
    }
    if !offer.is_some_and(|offer| offer.report.features.shader_draw_parameters) {
        return Err("table_probe_draw_index_unavailable");
    }
    Ok(())
}

pub(crate) fn table_probe_words(
    code: &[rdna::Inst], spec: &rdna::translate::Spec,
) -> Result<(Vec<u32>, rdna::seal::TableProbeSeal, Vec<rdna::translate::TableLookupSite>), &'static str> {
    table_probe_words_for_draw(code, spec, rdna::translate::TableProbeDrawIndex::Single)
}

pub(crate) fn table_probe_words_for_draw(
    code: &[rdna::Inst], spec: &rdna::translate::Spec, draw_index: rdna::translate::TableProbeDrawIndex,
) -> Result<(Vec<u32>, rdna::seal::TableProbeSeal, Vec<rdna::translate::TableLookupSite>), &'static str> {
    use rdna::translate::{TableProbeDrawIndex, TABLE_PROBE_DRAW_INDEX_GEOMETRY, TABLE_PROBE_VARYING_CONFLICT, TABLE_PROBE_VARYING_LIMIT};

    let modes = crate::gpu::offer_modes::current();
    let stage = table_probe_stage(spec.stage);
    let offer = crate::gpu::offer::shader_current();
    if draw_index != TableProbeDrawIndex::Single {
        table_probe_draw_index_offer(offer, draw_index)?;
    }
    let plan = rdna::analysis::analyze_native(code, spec.user_sgprs, spec.user_base, &Default::default());
    if !plan.errors.is_empty() {
        return Err("table_probe_analysis_failed");
    }
    let components = if matches!(draw_index, TableProbeDrawIndex::Varying(_)) {
        let limits = &runtime_vk::ctx().limits;
        match spec.stage {
            rdna::translate::Stage::Vertex => limits.max_vertex_output_components,
            rdna::translate::Stage::Fragment => limits.max_fragment_input_components,
            rdna::translate::Stage::Compute => 0,
            rdna::translate::Stage::TessEval => limits.max_tessellation_evaluation_output_components,
        }
    } else {
        0
    };
    let (out, seal, sites) = rdna::translate::translate_table_probe_draw(code, &plan, spec, modes.frame(stage),
        modes.stage_lanes(stage), modes.pops_memory_model, draw_index, components)
        .map_err(|name| match name.as_str() {
            TABLE_PROBE_VARYING_CONFLICT => TABLE_PROBE_VARYING_CONFLICT,
            TABLE_PROBE_VARYING_LIMIT => TABLE_PROBE_VARYING_LIMIT,
            TABLE_PROBE_DRAW_INDEX_GEOMETRY => TABLE_PROBE_DRAW_INDEX_GEOMETRY,
            _ => "table_probe_translation_failed",
        })?;
    if stage != vk::ShaderStageFlags::COMPUTE && !sites.is_empty() {
        graphics_table_probe_offer(spec.stage, offer)?;
    }
    if !out.warnings.is_empty() {
        return Err("table_probe_translation_warning");
    }
    if let Some(reason) = crate::gpu::offer_modes::reconvergence_refusal(&out.spirv) {
        return Err(reason);
    }
    let words = crate::gpu::spirv_code::module_code_for_objects(&out.spirv);
    crate::gpu::spirv_code::float_check(&words)?;
    if let Some(missing) = crate::gpu::offer::shader_current().and_then(|offer| offer.module_missing(&words)) {
        return Err(missing.name);
    }
    Ok((words.into_owned(), seal, sites))
}

#[cfg(test)]
pub(super) fn whole_subgroups(program: &ComputeProgram) -> bool {
    whole_subgroups_for(program, 32)
}

/// Whether the program's pipeline is made with 32-lane full subgroups, given what the device offers (`Ctx::compute_full32`, the reported
/// computeFullSubgroups and requiredSubgroupSize 32 for compute): a whole-subgroup or padded program needs them, and a device that does not
/// offer them refuses it by name (`lane_identity_device`), the one named fallback. Any other program needs neither.
#[cfg(test)]
pub(super) fn full_subgroups(program: &ComputeProgram, compute_full32: bool) -> Result<bool, Refusal> {
    let whole = whole_subgroups(program);
    if whole && !compute_full32 {
        return Err(Refusal::new(refusal::LANE_IDENTITY_DEVICE));
    }
    Ok(whole)
}

fn header(c: &runtime_vk::Ctx, program: &ComputeProgram) -> BinaryHeader {
    BinaryHeader {
        stage: vk::ShaderStageFlags::COMPUTE.as_raw(),
        next_stage: 0,
        spirv_hash: program.cs.spirv_hash,
        bindings_hash: bindings_hash(program.flags, &program.bindings),
        subgroup_size: if required_lanes() != 0 && whole_subgroups_for(program, required_lanes()) { required_lanes() } else if c.wants_subgroup32(vk::ShaderStageFlags::COMPUTE) { 32 } else { 0 },
        ps_facts: PsFacts::default(),
    }
}

/// The program's own set layout and the pipeline layout; a bindless program's pipeline layout is `[the bindless set, its own
/// set]` and the fixed push range (`native_frame::bindless`, contract C2).
fn layouts(c: &runtime_vk::Ctx, program: &ComputeProgram) -> Result<(vk::DescriptorSetLayout, vk::PipelineLayout), Refusal> {
    let bad = |why: &str| Refusal::with(refusal::LAYOUT, why);
    let mut slots = BTreeSet::new();
    let mut total = 0u32;
    let mut bindings = Vec::with_capacity(program.bindings.len());
    for b in &program.bindings {
        let kind = vk::DescriptorType::from_raw(b.kind as i32);
        if b.count == 0 || !slots.insert(b.slot) || b.stages != vk::ShaderStageFlags::COMPUTE.as_raw()
            || !matches!(kind, vk::DescriptorType::STORAGE_BUFFER | vk::DescriptorType::UNIFORM_BUFFER
                | vk::DescriptorType::SAMPLED_IMAGE | vk::DescriptorType::STORAGE_IMAGE | vk::DescriptorType::SAMPLER)
        {
            return Err(bad("binding"));
        }
        total = total.checked_add(b.count).ok_or_else(|| bad("count"))?;
        bindings.push(vk::DescriptorSetLayoutBinding::default()
            .binding(b.slot).descriptor_type(kind).descriptor_count(b.count).stage_flags(vk::ShaderStageFlags::COMPUTE));
    }
    if program.push && total > c.max_push {
        return Err(bad("push_descriptors_over_limit"));
    }
    let flags = vk::DescriptorSetLayoutCreateFlags::from_raw(program.flags);
    let bindless = program.cs.key_spec().is_ok_and(|s| s.bindless);
    // The fixed layout is the bindless set and the one push range: no set of the program's own.
    let set_layout = if bindless {
        vk::DescriptorSetLayout::null()
    } else {
        unsafe { c.device.create_descriptor_set_layout(
            &vk::DescriptorSetLayoutCreateInfo::default().flags(flags).bindings(&bindings), None,
        ).map_err(vk_lost("vkCreateDescriptorSetLayout")) }.map_err(|e| Refusal::with(refusal::LAYOUT, format!("{e:?}")))?
    };
    let table = if bindless {
        match crate::gpu::native_frame::bindless::set_layout() {
            Ok(l) => l,
            Err(e) => {
                unsafe { c.device.destroy_descriptor_set_layout(set_layout, None) };
                return Err(Refusal::with(refusal::LAYOUT, e));
            }
        }
    } else {
        vk::DescriptorSetLayout::null()
    };
    let both = [table, set_layout];
    let own = [set_layout];
    let info = vk::PipelineLayoutCreateInfo::default()
        .set_layouts(if bindless { &both[..1] } else { &own })
        .push_constant_ranges(if bindless { &crate::gpu::native_frame::bindless::PUSH_RANGE } else { &[] });
    match unsafe { c.device.create_pipeline_layout(&info, None).map_err(vk_lost("vkCreatePipelineLayout")) } {
        Ok(layout) => Ok((set_layout, layout)),
        Err(e) => {
            unsafe { c.device.destroy_descriptor_set_layout(set_layout, None) };
            Err(Refusal::with(refusal::LAYOUT, format!("{e:?}")))
        }
    }
}

/// The program's compute shader object, from SPIR-V or from the driver's binary (16-byte aligned bytes).
fn create(c: &runtime_vk::Ctx, d: &Device, program: &ComputeProgram, code_type: vk::ShaderCodeTypeEXT, bytes: &[u8]) -> Result<ComputeObject, Refusal> {
    if program.sgpr_pc {
        return Err(Refusal::new(refusal::SGPR_PUSH));
    }
    // The module's float controls against the device, once at load (`spirv_code::float_check`); a driver binary was checked when it was made.
    if code_type == vk::ShaderCodeTypeEXT::SPIRV {
        let words: Vec<u32> = bytes.chunks_exact(4).map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]])).collect();
        crate::gpu::spirv_code::float_check(&words).map_err(Refusal::new)?;
    }
    let regs = program.regs()?;
    // The device's own limits, before either kind of object is made.
    compute::device_workgroup_fits([regs.num_thread[0] & 0xFFFF, regs.num_thread[1] & 0xFFFF, regs.num_thread[2] & 0xFFFF], regs.lds_dwords())?;
    let (set_layout, pipeline_layout) = layouts(c, program)?;
    let (bindless, addresses, lod_stats) = program.cs.key_spec().map_or((false, false, false), |s| (s.bindless, s.addresses, s.lod_stats));
    let table = if bindless { crate::gpu::native_frame::bindless::set_layout().unwrap_or_default() } else { vk::DescriptorSetLayout::null() };
    let both = [table, set_layout];
    let interface = Interface {
        set_layouts: if bindless { &both[..1] } else { &both[1..] },
        push_ranges: if bindless { &crate::gpu::native_frame::bindless::PUSH_RANGE } else { &[] },
        layout_generation: 0,
    };
    let whole = whole_subgroups_for(program, required_lanes());
    if whole && required_lanes() == 0 {
        destroy_layouts(c, set_layout, pipeline_layout);
        return Err(Refusal::new(refusal::LANE_IDENTITY_DEVICE));
    }
    let full = whole && required_lanes() != 0;
    let subgroup = if full { Some(required_lanes()) } else { c.wants_subgroup32(vk::ShaderStageFlags::COMPUTE).then_some(32) };
    match unsafe { d.create_stage_full(&interface, vk::ShaderStageFlags::COMPUTE, vk::ShaderStageFlags::empty(), code_type, bytes, subgroup, full) } {
        Ok(shader) => Ok(ComputeObject {
            shader, set_layout, pipeline_layout, push: program.push, sgpr_pc: program.sgpr_pc, bindless, addresses, lod_stats,
            local_size: [regs.num_thread[0] & 0xFFFF, regs.num_thread[1] & 0xFFFF, regs.num_thread[2] & 0xFFFF],
        }),
        Err(e) => {
            destroy_layouts(c, set_layout, pipeline_layout);
            Err(Refusal::with(refusal::CREATE, format!("{e:?}")))
        }
    }
}

fn destroy_layouts(c: &runtime_vk::Ctx, set_layout: vk::DescriptorSetLayout, pipeline_layout: vk::PipelineLayout) {
    unsafe {
        c.device.destroy_pipeline_layout(pipeline_layout, None);
        c.device.destroy_descriptor_set_layout(set_layout, None);
    }
}

pub(crate) fn destroy(c: &runtime_vk::Ctx, d: &Device, object: ComputeObject) {
    unsafe { d.shaders.destroy_shader(object.shader, None) };
    destroy_layouts(c, object.set_layout, object.pipeline_layout);
}

fn binary_of(c: &runtime_vk::Ctx, d: &Device, shader: vk::ShaderEXT) -> Result<Vec<u8>, vk::Result> {
    let f = d.shaders.fp().get_shader_binary_data_ext;
    let device = c.device.handle();
    let mut size = 0;
    let rc = unsafe { f(device, shader, &mut size, std::ptr::null_mut()) };
    if rc != vk::Result::SUCCESS {
        return Err(rc);
    }
    if size == 0 || size > super::MAX_BINARY_BYTES {
        return Err(vk::Result::ERROR_UNKNOWN);
    }
    let mut data = Aligned::new(size);
    let rc = unsafe { f(device, shader, &mut size, data.bytes_mut().as_mut_ptr().cast()) };
    if rc != vk::Result::SUCCESS {
        return Err(rc);
    }
    if size != data.bytes().len() {
        return Err(vk::Result::ERROR_UNKNOWN);
    }
    Ok(data.bytes().into())
}

fn words_as_bytes(words: &[u32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(words.as_ptr().cast(), std::mem::size_of_val(words)) }
}

/// The `.dri` bytes (`reuse::dri`) of a program's compute stage: everything `create` gives `vkCreateShadersEXT` except the SPIR-V,
/// decided as `create` decides it (the one fixed layout of a bindless program, else the program's own set; 32-lane full subgroups
/// of a whole-subgroup group). None when `create` would refuse the program (it then fails as before, by name) or the device cannot
/// be stated (no key, nothing reused).
fn driver_input(c: &runtime_vk::Ctx, program: &ComputeProgram) -> Option<Vec<u8>> {
    if program.sgpr_pc || program.regs().is_err() {
        return None;
    }
    let whole = whole_subgroups_for(program, required_lanes());
    if whole && required_lanes() == 0 {
        return None;
    }
    let full = whole && required_lanes() != 0;
    let bindless = program.cs.key_spec().is_ok_and(|s| s.bindless);
    let sets = if bindless {
        vec![super::reuse::SetShape::table()]
    } else {
        vec![super::reuse::SetShape {
            flags: program.flags,
            bindings: program.bindings.iter().map(|b| (b.slot, b.kind as i32, b.count, b.stages, None)).collect(),
        }]
    };
    let push: &[vk::PushConstantRange] = if bindless { &crate::gpu::native_frame::bindless::PUSH_RANGE } else { &[] };
    super::reuse::dri(c, &super::reuse::StageInput {
        stage: vk::ShaderStageFlags::COMPUTE.as_raw(), next_stage: 0, full,
        subgroup: if full { Some(required_lanes()) } else { c.wants_subgroup32(vk::ShaderStageFlags::COMPUTE).then_some(32) }, sets: &sets, push,
    })
}

/// Saves `lowered`'s driver binary under the card's folder and proves it by reading it back and having the
/// driver create the object from it. Returns the microseconds the first creation took. With a reuse source
/// (`reuse`) a stage whose driver input and SPIR-V an old store holds takes its payload from there instead of the driver's compile.
pub(super) fn make_binary(c: &runtime_vk::Ctx, d: &Device, folder: &Folder, lowered: &Lowered,
    receipt: Option<&crate::gpu::native_frame::issue::allwhy::what_if::translation_seal::Adopted>,
) -> Result<u128, Refusal> {
    let program = &lowered.program;
    let spirv = words_as_bytes(&lowered.spirv);
    if let Some(missing) = crate::gpu::offer::shader_current().and_then(|offer| offer.module_missing(&lowered.spirv)) {
        return Err(Refusal::with(missing.name, missing.what));
    }
    let input = driver_input(c, program);
    let span = super::timer::begin();
    let reused = super::reuse::source().zip(input.as_deref()).and_then(|(source, dri)| source.payload(dri, spirv));
    span.end(super::timer::Phase::Reused);
    let path = folder.binary_path(program.id(), "cs").map_err(|e| Refusal::with(refusal::BINARY, e))?;
    std::fs::create_dir_all(&folder.dir).map_err(|e| Refusal::with(refusal::BINARY, e.to_string()))?;
    // Every binary has a SPIR-V witness for load. The optional driver input also lets a later build reuse the payload.
    let spv = folder.module_path(program.id(), "cs").map_err(|e| Refusal::with(refusal::BINARY, e))?;
    super::atomic_write(&spv, spirv).map_err(|e| Refusal::with(refusal::BINARY, format!("spv: {e}")))?;
    if let Some(receipt) = receipt {
        folder.write_lowering_receipt(program.id(), rdna::translate::Stage::Compute, &program.cs,
            program.cs.spirv_hash, receipt).map_err(|e| Refusal::with(refusal::BINARY, e))?;
    }
    if let Some(dri) = &input {
        folder.write_dri(program.id(), "cs", dri).map_err(|e| Refusal::with(refusal::BINARY, format!("dri: {e}")))?;
    }
    let write = |binary: &[u8]| {
        write_binary(&path, &folder.identity, header(c, program), program.id(), &lowered.recipe, binary)
            .map_err(|e| Refusal::with(refusal::BINARY, e))
    };
    let verify = || {
        let span = super::timer::begin();
        let again = reload(c, d, folder, program);
        span.end(super::timer::Phase::CmpVerify);
        again.map(|object| destroy(c, d, object))
    };
    if let Some(binary) = reused {
        write(&binary)?;
        if verify_reused(verify())? {
            super::timer::note_payloads(true, true, 1);
            return Ok(0);
        }
    }

    super::timer::note_payloads(true, false, 1);
    let start = Instant::now();
    let span = super::timer::begin();
    let object = create_spirv(c, d, program, &lowered.spirv)?;
    let create_us = start.elapsed().as_micros();
    span.end(super::timer::Phase::CmpDriver);
    let span = super::timer::begin();
    let binary = binary_of(c, d, object.shader);
    span.end_more(super::timer::Phase::CmpDriver);
    destroy(c, d, object);
    write(&binary.map_err(|e| Refusal::with(refusal::BINARY, format!("{e:?}")))?)?;
    verify().map_err(|r| Refusal::with(refusal::RELOAD, r.to_string()))?;
    Ok(create_us)
}

/// Vulkan's "Binary Shader Compatibility": an unusable binary returns
/// `VK_INCOMPATIBLE_SHADER_BINARY_EXT`. Only that rejection retries from SPIR-V.
fn verify_reused(result: Result<(), Refusal>) -> Result<bool, Refusal> {
    match result {
        Ok(()) => Ok(true),
        Err(r) if binary_incompatible(&r) => Ok(false),
        Err(r) => Err(Refusal::with(refusal::RELOAD, r.to_string())),
    }
}

fn binary_incompatible(r: &Refusal) -> bool {
    r.name == refusal::CREATE && r.detail == "INCOMPATIBLE_SHADER_BINARY_EXT"
}

fn create_spirv(c: &runtime_vk::Ctx, d: &Device, program: &ComputeProgram, words: &[u32]) -> Result<ComputeObject, Refusal> {
    create(c, d, program, vk::ShaderCodeTypeEXT::SPIRV, words_as_bytes(words))
}

fn rebuild_rejected_compute<T>(
    result: Result<T, Refusal>, enabled: bool, rebuild: impl FnOnce() -> Result<T, Refusal>,
) -> Result<T, Refusal> {
    result.or_else(|error| if enabled && binary_incompatible(&error) { rebuild() } else { Err(error) })
}

/// A compute key with no entry and no stored refusal is named absent; a key with an entry or a stored refusal is not.
#[cfg(test)]
#[test]
fn compute_keys_with_no_entry_and_no_refusal_are_reported_absent() {
    use super::tests::Temp;
    let temp = Temp::new();
    let identity = super::vulkan::Identity { uuid: [0xab; 16], binary_version: 27, pipeline_cache_uuid: [0; 16], modes: 0 };
    let root = super::shared::SharedRoot::open(&temp.0, &identity, true).unwrap();
    super::shared::publish_refusal(&root, 2, "compute_record_unreadable").unwrap();
    std::fs::create_dir_all(root.entry_dir(3).unwrap()).unwrap();
    let (paths, absent) = entry_paths(&root, &[1, 2, 3, 4].into()).unwrap();
    assert_eq!(absent, vec![1, 4], "key 2 has a stored refusal and key 3 an entry");
    assert_eq!(paths.len(), 1);
    assert!(paths[0].ends_with("0000000000000003.a7cp"));
    // Nothing absent: every key decided.
    assert!(entry_paths(&root, &[2, 3].into()).unwrap().1.is_empty());
}

#[cfg(test)]
#[test]
fn reused_compute_shader_rebuilds_only_after_binary_incompatibility() {
    assert!(verify_reused(Ok(())).unwrap());
    let incompatible = Refusal::with(refusal::CREATE, format!("{:?}", vk::Result::INCOMPATIBLE_SHADER_BINARY_EXT));
    assert!(!verify_reused(Err(incompatible)).unwrap());
    for error in [
        Refusal::with(refusal::CREATE, format!("{:?}", vk::Result::ERROR_DEVICE_LOST)),
        Refusal::new(refusal::RECIPE_DIFFERS),
    ] {
        assert_eq!(verify_reused(Err(error)).unwrap_err().name, refusal::RELOAD);
    }
}

#[cfg(test)]
#[test]
fn live_compute_rebuilds_only_a_rejected_binary() {
    let error = || Refusal::with(refusal::CREATE, format!("{:?}", vk::Result::INCOMPATIBLE_SHADER_BINARY_EXT));
    assert_eq!(rebuild_rejected_compute(Err(error()), true, || Ok(42)), Ok(42));
    assert_eq!(rebuild_rejected_compute(Ok(12), true, || panic!("accepted binary")), Ok(12));
    assert_eq!(rebuild_rejected_compute::<()>(Err(error()), false, || panic!("saved loader")), Err(error()));
    for failure in [Refusal::new(refusal::RECIPE_DIFFERS),
        Refusal::with(refusal::CREATE, format!("{:?}", vk::Result::ERROR_DEVICE_LOST))] {
        assert_eq!(rebuild_rejected_compute::<()>(Err(failure.clone()), true, || panic!("unrelated failure")), Err(failure));
    }
    let bad_source = Refusal::new("shader_store_spirv_differs");
    assert_eq!(rebuild_rejected_compute::<()>(Err(error()), true, || Err(bad_source.clone())), Err(bad_source));
}

/// The object of a stored program from its saved binary (checked against the record).
fn reload(c: &runtime_vk::Ctx, d: &Device, folder: &Folder, program: &ComputeProgram) -> Result<ComputeObject, Refusal> {
    reload_with_rows_timed(c, d, folder, program, &mut [0; 3], false).map(|(object, _)| object)
}

/// `reload`, and the recipe rows the binary holds (read, and validated against the record by `recipe::validate`), with its time
/// split into `us`: the binary file read, the recipe check, the driver's object creation.
fn reload_with_rows_timed(
    c: &runtime_vk::Ctx, d: &Device, folder: &Folder, program: &ComputeProgram, us: &mut [u128; 3], rebuild_rejected: bool,
) -> Result<(ComputeObject, Vec<recipe::RecipeRow>), Refusal> {
    let t = Instant::now();
    let path = folder.binary_path(program.id(), "cs").map_err(|e| Refusal::with(refusal::BINARY_UNREADABLE, e))?;
    let (rows, binary) = read_binary(&path, &folder.identity, header(c, program), program.id())
        .map_err(|e| Refusal::with(refusal::BINARY_UNREADABLE, match e {
            super::BinaryReadError::Version => "version".to_string(),
            super::BinaryReadError::Record(why) => why,
        }))?;
    us[0] = t.elapsed().as_micros();
    let t = Instant::now();
    let spec = program.cs.key_spec().map_err(|e| Refusal::with(refusal::RECIPE_DIFFERS, e))?;
    recipe::validate(&rows, &spec, &program.cs, &program.recipe_bindings()).map_err(|e| Refusal::with(refusal::RECIPE_DIFFERS, e))?;
    let offer = crate::gpu::offer::shader_current();
    if let Some(offer) = offer {
        folder.check_module(program.id(), "cs", program.cs.spirv_hash, offer).map_err(Refusal::new)?;
    }
    us[1] = t.elapsed().as_micros();
    let t = Instant::now();
    let aligned = Aligned::from_bytes(&binary);
    let made = create(c, d, program, vk::ShaderCodeTypeEXT::BINARY, aligned.bytes());
    let made = rebuild_rejected_compute(made, rebuild_rejected, || {
        let words = folder.spirv_words(program.id(), "cs", program.cs.spirv_hash, offer).map_err(Refusal::new)?;
        create_spirv(c, d, program, &words)
    });
    us[2] = t.elapsed().as_micros();
    made.map(|object| (object, rows))
}

/// Builds every shape of `input`'s `compute` directory into `store` (records) and `folder` (binaries). One
/// row per shape. A program two shapes share is built once.
pub(crate) fn build(c: &runtime_vk::Ctx, d: &Device, folder: &Folder, input: &Path, store: &Path) -> Result<Vec<BuildRow>, String> {
    let shapes = compute::read_shapes(input)?;
    build_shapes(folder, &shapes, |lowered, receipt| {
        lowered.program.write(store).map_err(|e| Refusal::with(refusal::RECORD_WRITE, e))
            .and_then(|()| make_binary(c, d, folder, lowered, receipt))
    })
}

pub(super) fn build_shapes(
    folder: &Folder, shapes: &[compute::ComputeShape],
    mut make: impl FnMut(&Lowered, Option<&crate::gpu::native_frame::issue::allwhy::what_if::translation_seal::Adopted>) -> Result<u128, Refusal>,
) -> Result<Vec<BuildRow>, String> {
    let mut census = Census::default();
    let mut rows = Vec::with_capacity(shapes.len());
    let mut done: std::collections::HashMap<u64, Result<u128, Refusal>> = std::collections::HashMap::new();
    let mut stops = super::receipts::ComputeStops::new(None);
    for shape in shapes {
        let mut row = BuildRow { shape: shape.id(), cs: shape.capture.code_hash, wave64: shape.wave64, program: None, result: Ok(String::new()), create_us: 0 };
        let (lowered, receipt) = shape.lower_for_store();
        census.note(&lowered);
        row.result = match lowered {
            Err(r) => {
                stops.note(&shape.capture, shape.wave64, &shape.resources, shape.addresses, &r.name, receipt.as_ref())?;
                Err(r)
            }
            Ok(lowered) => {
                let id = lowered.program.id();
                row.program = Some(id);
                let made = done.entry(id).or_insert_with(|| make(&lowered, receipt.as_ref())).clone();
                match made {
                    Ok(us) => {
                        row.create_us = us;
                        Ok(String::new())
                    }
                    Err(r) => Err(r),
                }
            }
        };
        rows.push(row);
    }
    stops.publish_flat(folder)?;
    Ok(rows)
}

/// What `load` found.
#[derive(Debug, Default)]
pub(crate) struct LoadReport {
    pub census: Census,
    pub loaded: usize,
    pub failed: Vec<(u64, Refusal)>,
    /// The shared store's keys with neither an entry nor a stored refusal (`store_entry_absent`), in key order.
    pub absent: Vec<u64>,
    pub create_us: u128,
    /// Programs loaded from a verified record with no lowering again (`load_shared` with `trusted`).
    pub trusted: usize,
    /// The wall time of the threaded read, check and create pass (`create_us` is the sum over threads).
    pub wall_us: u128,
    /// Where the rest of the compute half went (the live store line prints every phase): the store root opened, the record
    /// paths found (one stat per key), the records read and lowered again (`RecordPhases`), the objects' file read, recipe check
    /// and creation summed over threads, the index filled in order.
    pub root_us: u128,
    pub paths_us: u128,
    pub records: compute::RecordPhases,
    pub binary_read_us: u128,
    pub recipe_us: u128,
    pub driver_us: u128,
    pub index_us: u128,
}

/// The store's compute programs with their device objects (no compile): the records lowered again, the
/// binaries read and checked, the objects created and given to the index.
pub(crate) fn load(c: &runtime_vk::Ctx, d: &Device, folder: &Folder, store: &Path) -> Result<(ComputeIndex, LoadReport), String> {
    load_observing(c, d, folder, store, |_, _, _| {})
}

pub(super) fn load_observing(
    c: &runtime_vk::Ctx, d: &Device, folder: &Folder, store: &Path,
    loaded: impl FnMut(u64, vk::ShaderEXT, &[u32]),
) -> Result<(ComputeIndex, LoadReport), String> {
    let (programs, census) = compute::load_programs(store)?;
    load_with(c, d, programs, census, false, &|_| Ok(Folder { dir: folder.dir.clone(), identity: folder.identity.clone() }), loaded)
}

/// The shared store's compute programs for the keys of a save: each entry's record and binary sit in a folder
/// of their own (`entries/<K>`), so the folder of a program is asked for by its id.
///
/// `trusted`: the set's completion record is valid for this card and driver (`startup::whole_set_record`), so each record is read,
/// its binary checked against it (`reload_with_rows_timed`: the card's identity, the SPIR-V and bindings hashes, the program id, the
/// recipe against the record) and its resource list read from the binary's own recipe rows; nothing is lowered again. A record or
/// binary that fails validation is a named miss. Live startup retries driver incompatibility with the checked SPIR-V.
/// Without a trusted completion record, each record is lowered again as a load check.
pub(super) fn load_shared(
    c: &runtime_vk::Ctx, d: &Device, root: &super::shared::SharedRoot, keys: &BTreeSet<u64>, trusted: bool, rebuild_rejected: bool,
) -> Result<(ComputeIndex, LoadReport), String> {
    load_shared_observing(c, d, root, keys, trusted, rebuild_rejected, |_, _, _| {})
}

pub(super) fn load_shared_observing(
    c: &runtime_vk::Ctx, d: &Device, root: &super::shared::SharedRoot, keys: &BTreeSet<u64>, trusted: bool, rebuild_rejected: bool,
    loaded: impl FnMut(u64, vk::ShaderEXT, &[u32]),
) -> Result<(ComputeIndex, LoadReport), String> {
    let start = Instant::now();
    let (paths, absent) = entry_paths(root, keys)?;
    let paths_us = start.elapsed().as_micros();
    let (mut out, records) = if trusted {
        (load_trusted(c, d, paths, rebuild_rejected, &|id| root.entry_folder(id), loaded)?, compute::RecordPhases::default())
    } else {
        let (programs, census, records) = compute::load_programs_timed(paths, super::startup::load_threads())?;
        (load_with(c, d, programs, census, rebuild_rejected, &|id| root.entry_folder(id), loaded)?, records)
    };
    out.1.paths_us = paths_us;
    out.1.absent = absent;
    out.1.records = records;
    crate::info!(
        "compute load: {} records ({} trusted), paths {} ms; records read {} ms + lowered again {} ms + compared {} ms of work, {} ms wall on {} threads; objects: file {} ms + recipe {} ms + driver {} ms of work, {} ms wall; index {} ms",
        out.1.loaded + out.1.failed.len(), out.1.trusted, paths_us / 1000, records.read_us / 1000, records.lower_us / 1000, records.compare_us / 1000,
        records.wall_us / 1000, records.threads, out.1.binary_read_us / 1000, out.1.recipe_us / 1000, out.1.driver_us / 1000, out.1.wall_us / 1000, out.1.index_us / 1000
    );
    Ok(out)
}

/// The record path of each key that has an entry, and the keys with neither an entry nor a stored refusal (`store_entry_absent`).
/// Cost: one `stat` per key, and a second for a key without an entry.
fn entry_paths(root: &super::shared::SharedRoot, keys: &BTreeSet<u64>) -> Result<(Vec<std::path::PathBuf>, Vec<u64>), String> {
    let (mut paths, mut absent) = (Vec::new(), Vec::new());
    for &k in keys {
        if root.has_entry(k) {
            paths.push(super::child(&root.entry_dir(k)?, format!("{k:016x}.a7cp"))?);
        } else if !root.has_refusal(k) {
            absent.push(k);
        }
    }
    Ok((paths, absent))
}

type FolderOf<'a> = &'a (dyn Fn(u64) -> Result<Folder, String> + Sync);

/// A progress line a screen can show (RPERF-G006): the phase, how many of how many.
fn progress(phase: &str, done: usize, total: usize) {
    crate::info!("STORE LOAD {phase} done={done} total={total}");
}

/// The step of the progress lines: about twenty per phase.
fn progress_step(total: usize) -> usize {
    (total / 20).max(64)
}

fn load_trusted(c: &runtime_vk::Ctx, d: &Device, paths: Vec<std::path::PathBuf>, rebuild_rejected: bool, folder_of: FolderOf<'_>,
    mut loaded: impl FnMut(u64, vk::ShaderEXT, &[u32]),
) -> Result<(ComputeIndex, LoadReport), String> {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let mut report = LoadReport::default();
    let total = paths.len();
    let (done, step) = (AtomicUsize::new(0), progress_step(total));
    let wall = Instant::now();
    let made = super::wholetool::parallel(&paths, super::startup::load_threads(), |path| {
        let start = Instant::now();
        let mut parts = [0u128; 3];
        let out = (|| -> Result<(ComputeProgram, ComputeObject, Vec<compute::Resource>, Vec<recipe::RecipeRow>), (u64, Refusal)> {
            let program = ComputeProgram::read(path).map_err(|e| (0, Refusal::with("compute_record_unreadable", e)))?;
            let id = program.id();
            let folder = folder_of(id).map_err(|e| (id, Refusal::with(refusal::BINARY_UNREADABLE, e)))?;
            let (object, rows) = reload_with_rows_timed(c, d, &folder, &program, &mut parts, rebuild_rejected).map_err(|r| (id, r))?;
            match compute::resources_of_recipe(&rows) {
                Some(resources) => Ok((program, object, resources, rows)),
                None => {
                    destroy(c, d, object);
                    Err((id, Refusal::new("compute_recipe_resources_unordered")))
                }
            }
        })();
        let n = done.fetch_add(1, Ordering::Relaxed) + 1;
        if n % step == 0 || n == total {
            progress("compute", n, total);
        }
        (out, start.elapsed().as_micros(), parts)
    });
    report.wall_us = wall.elapsed().as_micros();
    let fill = Instant::now();
    let mut index = ComputeIndex::new();
    for (out, us, parts) in made {
        report.binary_read_us += parts[0];
        report.recipe_us += parts[1];
        report.driver_us += parts[2];
        match out {
            Ok((program, object, resources, rows)) => {
                report.create_us += us;
                report.census.items += 1;
                match index.insert(&program, &resources).and_then(|()| index.set_recipe(program.id(), &rows).map_err(String::from)) {
                    Ok(()) => {
                        let id = program.id();
                        index.set_object(id, object);
                        loaded(id, object.shader, &program.cs.code);
                        report.loaded += 1;
                        report.trusted += 1;
                    }
                    Err(e) => {
                        destroy(c, d, object);
                        report.failed.push((program.id(), Refusal::with("compute_index_refused", e)));
                    }
                }
            }
            Err((0, refusal)) => report.census.note(&Err(refusal)),
            Err((id, refusal)) => {
                report.census.items += 1;
                report.failed.push((id, refusal));
            }
        }
    }
    report.index_us = fill.elapsed().as_micros();
    Ok((index, report))
}

fn load_with(
    c: &runtime_vk::Ctx, d: &Device, programs: Vec<Lowered>, census: Census, rebuild_rejected: bool, folder_of: FolderOf<'_>,
    mut loaded: impl FnMut(u64, vk::ShaderEXT, &[u32]),
) -> Result<(ComputeIndex, LoadReport), String> {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let mut report = LoadReport { census, ..Default::default() };
    let mut index = ComputeIndex::new();
    // The objects are made on the threads (the driver creates them side by side, as the graphics load does); the index is filled
    // here in program order, so it is what a serial load made.
    let total = programs.len();
    let (done, step) = (AtomicUsize::new(0), progress_step(total));
    let wall = Instant::now();
    let made = super::wholetool::parallel(&programs, super::startup::load_threads(), |lowered| {
        let start = Instant::now();
        let mut parts = [0u128; 3];
        let out = folder_of(lowered.program.id()).map_err(|e| e.to_string())
            .map(|folder| reload_with_rows_timed(c, d, &folder, &lowered.program, &mut parts, rebuild_rejected).map(|(object, _)| object));
        let n = done.fetch_add(1, Ordering::Relaxed) + 1;
        if n % step == 0 || n == total {
            progress("compute", n, total);
        }
        (out, start.elapsed().as_micros(), parts)
    });
    report.wall_us = wall.elapsed().as_micros();
    let fill = Instant::now();
    for (lowered, (out, us, parts)) in programs.iter().zip(made) {
        let program = &lowered.program;
        report.binary_read_us += parts[0];
        report.recipe_us += parts[1];
        report.driver_us += parts[2];
        match out? {
            Ok(object) => {
                report.create_us += us;
                match index.insert(program, &lowered.resources).and_then(|()| index.set_recipe(program.id(), &lowered.recipe).map_err(String::from)) {
                    Ok(()) => {
                        let id = program.id();
                        index.set_object(id, object);
                        loaded(id, object.shader, &program.cs.code);
                        report.loaded += 1;
                    }
                    Err(e) => {
                        destroy(c, d, object);
                        report.failed.push((program.id(), Refusal::with("compute_index_refused", e)));
                    }
                }
            }
            Err(r) => report.failed.push((program.id(), r)),
        }
    }
    report.index_us = fill.elapsed().as_micros();
    Ok((index, report))
}
