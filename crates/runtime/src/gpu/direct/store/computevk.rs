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
use super::{BinaryHeader, PsFacts, bindings_hash, read_store_binary, recipe, write_binary};
use crate::gpu::native_pass::direct::device::Device;
use crate::gpu::native_pass::direct::shaders::Interface;
use crate::gpu::native_pass::direct::work;
use crate::gpu::vk as runtime_vk;
use ash::vk;
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Instant;

#[path = "computevk/build_cache.rs"]
mod build_cache;

#[path = "computevk/batch.rs"]
mod batch;

#[cfg(test)]
#[path = "computevk/sgpr_trial.rs"]
mod sgpr_trial;

#[cfg(test)]
#[path = "computevk/dual_trial.rs"]
mod dual_trial;

#[derive(Clone, Copy)]
#[repr(usize)]
enum LoadPhase {
    // Key and path discovery, summed over the workers.
    EntryMetadata,
    RecordPath,
    // Non-overlapping intervals within each worker job, in aggregate.
    RecordFile,
    RecordDecode,
    RecordId,
    EntryFolder,
    BinaryPath,
    BinaryFile,
    Recipe,
    ModuleCheck,
    Layouts,
    BinaryShader,
    RetryModule,
    RetryShader,
}

#[derive(Default)]
struct LoadTimings {
    us: [u128; LoadPhase::RetryShader as usize + 1],
    worker_us: u128,
    retries: usize,
}

impl LoadPhase {
    fn measure<T>(self, timings: Option<&mut LoadTimings>, work: impl FnOnce() -> T) -> T {
        let Some(timings) = timings else { return work() };
        let start = Instant::now();
        let output = work();
        timings.us[self as usize] += start.elapsed().as_micros();
        output
    }
}

impl LoadTimings {
    fn add_worker(&mut self, timings: Self, elapsed_us: u128) {
        for (total, time) in self.us.iter_mut().zip(timings.us) {
            *total += time;
        }
        self.worker_us += elapsed_us;
        self.retries += timings.retries;
    }

    fn log(&self, paths_us: u128) {
        use LoadPhase::*;
        let us = |phase: LoadPhase| self.us[phase as usize];
        let worker_other = self.worker_us.saturating_sub(self.us[RecordFile as usize..].iter().sum::<u128>());
        crate::info!(
            "compute load detail (us): paths wall={paths_us} entry_metadata_sum={} record_path_sum={}; \
            worker sum={} record_file={} record_decode={} record_id={} entry_folder={} binary_path={} binary_read_verify={} \
            recipe={} module_check={} layouts={} binary_shader={} retry_module={} retry_shader={} other={worker_other} retries={}",
            us(EntryMetadata), us(RecordPath), self.worker_us, us(RecordFile), us(RecordDecode), us(RecordId),
            us(EntryFolder), us(BinaryPath), us(BinaryFile), us(Recipe), us(ModuleCheck), us(Layouts), us(BinaryShader),
            us(RetryModule), us(RetryShader), self.retries
        );
    }
}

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
    let interface = Interface { set_layouts: &layouts, push_ranges: crate::gpu::native_frame::bindless::push_range(), layout_generation: 0 };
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
        Stage::MeshGs(_) => vk::ShaderStageFlags::MESH_EXT,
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
            rdna::translate::Stage::Compute | rdna::translate::Stage::MeshGs(_) => 0,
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

type TableLayouts = (vk::DescriptorSetLayout, vk::PipelineLayout);

#[derive(Clone, Copy, Eq, PartialEq)]
struct FixedLayoutKey {
    device: vk::Device,
    stages: vk::ShaderStageFlags,
    offset: u32,
    size: u32,
}

impl FixedLayoutKey {
    fn new(device: vk::Device, range: vk::PushConstantRange) -> Self {
        Self { device, stages: range.stage_flags, offset: range.offset, size: range.size }
    }
}

struct FixedLayouts(Mutex<Vec<(FixedLayoutKey, TableLayouts)>>);

impl FixedLayouts {
    const fn new() -> Self {
        Self(Mutex::new(Vec::new()))
    }

    fn get_or_create(&self, key: FixedLayoutKey, create: impl FnOnce() -> Result<TableLayouts, Refusal>) -> Result<TableLayouts, Refusal> {
        let mut layouts = self.0.lock().unwrap();
        if let Some((_, layouts)) = layouts.iter().find(|(stored, _)| *stored == key) {
            return Ok(*layouts);
        }
        let made = create()?;
        layouts.push((key, made));
        Ok(made)
    }
}

/// The fixed set belongs to the process's bindless table. Its compatible pipeline layouts
/// live with the one Vulkan device, including when an individual shader fails to load.
static FIXED_LAYOUTS: FixedLayouts = FixedLayouts::new();

/// The per-program descriptor set (if any), pipeline layout, and shader's set 0.
fn layouts(
    c: &runtime_vk::Ctx, program: &ComputeProgram, fixed_range: Option<&[vk::PushConstantRange; 1]>,
) -> Result<(vk::DescriptorSetLayout, vk::PipelineLayout, vk::DescriptorSetLayout), Refusal> {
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
    if let Some(range) = fixed_range {
        // Even a program with a fixed layout must pass all its own binding checks above.
        let key = FixedLayoutKey::new(c.device.handle(), range[0]);
        let (table, pipeline) = FIXED_LAYOUTS.get_or_create(key, || {
            let table = crate::gpu::native_frame::bindless::set_layout().map_err(|e| Refusal::with(refusal::LAYOUT, e))?;
            let sets = [table];
            let info = vk::PipelineLayoutCreateInfo::default().set_layouts(&sets).push_constant_ranges(range);
            let pipeline = unsafe { c.device.create_pipeline_layout(&info, None).map_err(vk_lost("vkCreatePipelineLayout")) }
                .map_err(|e| Refusal::with(refusal::LAYOUT, format!("{e:?}")))?;
            Ok((table, pipeline))
        })?;
        return Ok((vk::DescriptorSetLayout::null(), pipeline, table));
    }
    let flags = vk::DescriptorSetLayoutCreateFlags::from_raw(program.flags);
    let set_layout = unsafe { c.device.create_descriptor_set_layout(
        &vk::DescriptorSetLayoutCreateInfo::default().flags(flags).bindings(&bindings), None,
    ).map_err(vk_lost("vkCreateDescriptorSetLayout")) }.map_err(|e| Refusal::with(refusal::LAYOUT, format!("{e:?}")))?;
    let sets = [set_layout];
    let info = vk::PipelineLayoutCreateInfo::default().set_layouts(&sets);
    match unsafe { c.device.create_pipeline_layout(&info, None).map_err(vk_lost("vkCreatePipelineLayout")) } {
        Ok(layout) => Ok((set_layout, layout, set_layout)),
        Err(e) => {
            unsafe { c.device.destroy_descriptor_set_layout(set_layout, None) };
            Err(Refusal::with(refusal::LAYOUT, format!("{e:?}")))
        }
    }
}

/// What `create` settles before the driver call: the layouts it made, the subgroup form, and the facts the object carries. A holder that does
/// not make the object from it gives the layouts back with `release`.
struct CreateParts {
    set_layout: vk::DescriptorSetLayout,
    pipeline_layout: vk::PipelineLayout,
    sets: [vk::DescriptorSetLayout; 1],
    fixed_range: Option<&'static [vk::PushConstantRange; 1]>,
    subgroup: Option<u32>,
    full: bool,
    bindless: bool,
    addresses: bool,
    lod_stats: bool,
    local_size: [u32; 3],
}

impl CreateParts {
    fn interface(&self) -> Interface<'_> {
        Interface { set_layouts: &self.sets, push_ranges: self.fixed_range.map_or(&[][..], |range| &range[..]), layout_generation: 0 }
    }

    fn release(&self, c: &runtime_vk::Ctx) {
        destroy_private_layouts(c, self.set_layout, self.pipeline_layout, self.bindless);
    }

    fn object(self, program: &ComputeProgram, shader: vk::ShaderEXT) -> ComputeObject {
        ComputeObject {
            shader, set_layout: self.set_layout, pipeline_layout: self.pipeline_layout, push: program.push, sgpr_pc: program.sgpr_pc,
            bindless: self.bindless, addresses: self.addresses, lod_stats: self.lod_stats, local_size: self.local_size,
        }
    }
}

/// The program's compute shader object, from SPIR-V or from the driver's binary (16-byte aligned bytes).
fn create(
    c: &runtime_vk::Ctx, d: &Device, program: &ComputeProgram, code_type: vk::ShaderCodeTypeEXT, bytes: &[u8],
    mut timings: Option<&mut LoadTimings>,
) -> Result<ComputeObject, Refusal> {
    let parts = create_parts(c, program, code_type, bytes, timings.as_deref_mut())?;
    let phase = if code_type == vk::ShaderCodeTypeEXT::BINARY { LoadPhase::BinaryShader } else { LoadPhase::RetryShader };
    let shader = phase.measure(timings, || unsafe {
        d.create_stage_full(&parts.interface(), vk::ShaderStageFlags::COMPUTE, vk::ShaderStageFlags::empty(), code_type, bytes, parts.subgroup, parts.full)
    });
    match shader {
        Ok(shader) => Ok(parts.object(program, shader)),
        Err(e) => {
            parts.release(c);
            Err(Refusal::with(refusal::CREATE, format!("{e:?}")))
        }
    }
}

/// Everything `create` decides before the driver call: the refusals it makes without one, the layouts and the subgroup form.
fn create_parts(
    c: &runtime_vk::Ctx, program: &ComputeProgram, code_type: vk::ShaderCodeTypeEXT, bytes: &[u8],
    mut timings: Option<&mut LoadTimings>,
) -> Result<CreateParts, Refusal> {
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
    let (bindless, addresses, lod_stats) = program.cs.key_spec().map_or((false, false, false), |s| (s.bindless, s.addresses, s.lod_stats));
    let fixed_range = bindless.then(crate::gpu::native_frame::bindless::push_range);
    let (set_layout, pipeline_layout, shader_set) = LoadPhase::Layouts.measure(timings.as_deref_mut(), || layouts(c, program, fixed_range))?;
    let whole = whole_subgroups_for(program, required_lanes());
    if whole && required_lanes() == 0 {
        destroy_private_layouts(c, set_layout, pipeline_layout, bindless);
        return Err(Refusal::new(refusal::LANE_IDENTITY_DEVICE));
    }
    let full = whole && required_lanes() != 0;
    let subgroup = if full { Some(required_lanes()) } else { c.wants_subgroup32(vk::ShaderStageFlags::COMPUTE).then_some(32) };
    Ok(CreateParts {
        set_layout, pipeline_layout, sets: [shader_set], fixed_range, subgroup, full, bindless, addresses, lod_stats,
        local_size: [regs.num_thread[0] & 0xFFFF, regs.num_thread[1] & 0xFFFF, regs.num_thread[2] & 0xFFFF],
    })
}

fn destroy_private_layouts(c: &runtime_vk::Ctx, set_layout: vk::DescriptorSetLayout, pipeline_layout: vk::PipelineLayout, bindless: bool) {
    if bindless {
        return;
    }
    unsafe {
        c.device.destroy_pipeline_layout(pipeline_layout, None);
        c.device.destroy_descriptor_set_layout(set_layout, None);
    }
}

pub(crate) fn destroy(c: &runtime_vk::Ctx, d: &Device, object: ComputeObject) {
    unsafe { d.shaders.destroy_shader(object.shader, None) };
    destroy_private_layouts(c, object.set_layout, object.pipeline_layout, object.bindless);
}

#[cfg(test)]
#[test]
fn fixed_compute_layout_reuses_the_exact_device_and_range_after_success() {
    use ash::vk::Handle;

    let layouts = FixedLayouts::new();
    let device = vk::Device::from_raw(1);
    let range = vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).size(48);
    let key = FixedLayoutKey::new(device, range);
    let fake = |handle| (vk::DescriptorSetLayout::from_raw(handle), vk::PipelineLayout::from_raw(handle));
    let refused = layouts.get_or_create(key, || Err(Refusal::new(refusal::LAYOUT))).unwrap_err();
    assert_eq!(refused.name, refusal::LAYOUT);
    let creates = std::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for _ in 0..4 {
            scope.spawn(|| {
                let outcome = layouts.get_or_create(key, || {
                    creates.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    Ok(fake(1))
                });
                assert_eq!(outcome.unwrap(), fake(1));
            });
        }
    });
    assert_eq!(creates.into_inner(), 1);

    let other = [
        FixedLayoutKey::new(vk::Device::from_raw(2), range),
        FixedLayoutKey::new(device, range.stage_flags(vk::ShaderStageFlags::ALL_GRAPHICS)),
        FixedLayoutKey::new(device, range.offset(4)),
        FixedLayoutKey::new(device, range.size(32)),
    ];
    for (index, key) in other.into_iter().enumerate() {
        let expected = fake(index as u64 + 2);
        assert_eq!(layouts.get_or_create(key, || Ok(expected)).unwrap(), expected);
    }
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
    let push: &[vk::PushConstantRange] = if bindless { crate::gpu::native_frame::bindless::push_range() } else { &[] };
    super::reuse::dri(c, &super::reuse::StageInput {
        stage: vk::ShaderStageFlags::COMPUTE.as_raw(), next_stage: 0, full,
        subgroup: if full { Some(required_lanes()) } else { c.wants_subgroup32(vk::ShaderStageFlags::COMPUTE).then_some(32) }, sets: &sets, push,
    })
}

/// Saves `lowered`'s driver binary under the card's folder and proves it by reading it back and having the
/// driver create the object from it. Returns the microseconds the first creation took. Prefer exact driver inputs from
/// an external reuse source, then from a verified compute stage in this build when same-build reuse is enabled.
pub(super) fn make_binary(c: &runtime_vk::Ctx, d: &Device, folder: &Folder, lowered: &Lowered,
    receipt: Option<&crate::gpu::native_frame::issue::allwhy::what_if::translation_seal::Adopted>,
) -> Result<u128, Refusal> {
    let program = &lowered.program;
    let spirv = words_as_bytes(&lowered.spirv);
    if let Some(missing) = crate::gpu::offer::shader_current().and_then(|offer| offer.module_missing(&lowered.spirv)) {
        return Err(Refusal::with(missing.name, missing.what));
    }
    let input = driver_input(c, program);
    let key = program.id();
    let binary_header = header(c, program);
    let span = super::timer::begin();
    let reused = super::reuse::source().zip(input.as_deref())
        .and_then(|(source, dri)| source.compute_payload(dri, spirv, program, binary_header));
    let build_stage = input.as_deref()
        .and_then(|dri| build_cache::Stage::new(c.device.handle(), folder, key, binary_header, dri, spirv.len()));
    let reused = reused.or_else(|| build_stage.as_ref().zip(input.as_deref())
        .and_then(|(stage, dri)| stage.payload(dri, spirv)));
    span.end(super::timer::Phase::Reused);
    let path = folder.binary_path(key, "cs").map_err(|e| Refusal::with(refusal::BINARY, e))?;
    std::fs::create_dir_all(&folder.dir).map_err(|e| Refusal::with(refusal::BINARY, e.to_string()))?;
    // Every binary has a SPIR-V witness for load. The optional driver input also lets a later build reuse the payload.
    let spv = folder.module_path(key, "cs").map_err(|e| Refusal::with(refusal::BINARY, e))?;
    super::atomic_write(&spv, spirv).map_err(|e| Refusal::with(refusal::BINARY, format!("spv: {e}")))?;
    if let Some(receipt) = receipt {
        folder.write_lowering_receipt(key, rdna::translate::Stage::Compute, &program.cs,
            program.cs.spirv_hash, receipt).map_err(|e| Refusal::with(refusal::BINARY, e))?;
    }
    if let Some(dri) = &input {
        folder.write_dri(key, "cs", dri).map_err(|e| Refusal::with(refusal::BINARY, format!("dri: {e}")))?;
    }
    let write = |binary: &[u8]| {
        write_binary(&path, &folder.identity, binary_header, key, &lowered.recipe, binary)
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
    if let Some(stage) = build_stage {
        stage.verified();
    }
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
    create(c, d, program, vk::ShaderCodeTypeEXT::SPIRV, words_as_bytes(words), None)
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
    let (paths, absent) = entry_paths(&root, &[1, 2, 3, 4].into(), false, 4, None).unwrap();
    assert_eq!(absent, vec![1, 4], "key 2 has a stored refusal and key 3 an entry");
    assert_eq!(paths.len(), 1);
    assert_eq!(paths[0].0, 3);
    assert!(paths[0].1.ends_with("0000000000000003.a7cp"));
    let mut timings = LoadTimings::default();
    let (timed_paths, timed_absent) = entry_paths(&root, &[1, 2, 3, 4].into(), true, 4, Some(&mut timings)).unwrap();
    assert_eq!(timed_paths, paths);
    assert_eq!(timed_absent, absent);
    // A stored refusal is neither a load attempt nor a successful load.
    let (paths, none_absent) = entry_paths(&root, &[2, 3].into(), false, 4, None).unwrap();
    assert_eq!(paths.len(), 1);
    let mut report = LoadReport { loaded: 1, trusted: 1, absent: none_absent, ..Default::default() };
    report.census.items = 1; // Trusted loads count records here without lowering.
    assert_eq!((report.loaded, report.failure_count()), (1, 0));

    report.loaded = 100;
    report.trusted = 0;
    report.census.items = 109;
    report.census.lowered = 100;
    report.census.refused.insert("compute_record_differs".into(), 9);
    assert_eq!((report.loaded, report.failure_count()), (100, 9));

    report.absent = absent;
    report.loaded -= 1;
    report.failed.push((3, Refusal::new(refusal::CREATE)));
    assert_eq!((report.loaded, report.failure_count()), (99, 12));
}

#[cfg(test)]
#[test]
fn trusted_entry_paths_keep_key_order_and_timing_tallies_across_threads() {
    let keys = (1..=80).rev().collect();
    let caller = std::thread::current().id();
    let fixture = |key, timings: Option<&mut LoadTimings>| {
        let entry = match key {
            2 | 65 => EntryPath::Absent,
            3 | 69 => EntryPath::Checked(PathBuf::from(format!("{key}.a7cp"))),
            _ => EntryPath::Refused,
        };
        if let Some(timings) = timings {
            timings.us[LoadPhase::EntryMetadata as usize] += 1;
            if matches!(entry, EntryPath::Checked(_)) {
                timings.us[LoadPhase::RecordPath as usize] += 2;
            }
        }
        Ok(entry)
    };
    let mut serial_time = LoadTimings::default();
    let serial = entry_paths_with(&keys, true, || 1, Some(&mut serial_time), |key, timings| {
        assert_eq!(std::thread::current().id(), caller);
        fixture(key, timings)
    }).unwrap();
    let mut parallel_time = LoadTimings::default();
    let parallel = entry_paths_with(&keys, true, || 4, Some(&mut parallel_time), |key, timings| {
        assert_ne!(std::thread::current().id(), caller);
        fixture(key, timings)
    }).unwrap();

    assert_eq!(parallel, serial);
    assert_eq!(parallel.0, vec![(3, PathBuf::from("3.a7cp")), (69, PathBuf::from("69.a7cp"))]);
    assert_eq!(parallel.1, vec![2, 65]);
    assert_eq!(parallel_time.us, serial_time.us);
    assert_eq!(parallel_time.us[LoadPhase::EntryMetadata as usize], 80);
    assert_eq!(parallel_time.us[LoadPhase::RecordPath as usize], 4);
}

#[cfg(test)]
#[test]
fn entry_paths_report_the_first_error_and_keep_small_or_untrusted_sets_serial() {
    let keys = (1..=80).collect();
    let fixture = |key, _: Option<&mut LoadTimings>| match key {
        4 => Err("first checked path error".to_owned()),
        70 => Err("later checked path error".to_owned()),
        _ => Ok(EntryPath::Absent),
    };
    let serial = entry_paths_with(&keys, true, || 1, None, fixture).unwrap_err();
    assert_eq!(serial, "first checked path error");
    let parallel = entry_paths_with(&keys, true, || 4, None, fixture).unwrap_err();
    assert_eq!(parallel, serial);
    let caller = std::thread::current().id();
    let must_skip_threads = || panic!("small and untrusted sets use the caller");
    let untrusted = entry_paths_with(&keys, false, must_skip_threads, None, |key, timings| {
        assert_eq!(std::thread::current().id(), caller);
        assert!(key <= 4);
        fixture(key, timings)
    }).unwrap_err();
    assert_eq!(untrusted, serial);
    let tiny = entry_paths_with(&[1].into(), true, must_skip_threads, None, fixture).unwrap();
    assert_eq!(tiny, (vec![], vec![1]));
}

#[cfg(test)]
#[test]
fn shared_reload_counts_every_record_beyond_the_read_limit() {
    let mut report = LoadReport::default();
    report.loaded = compute::MAX_COMPUTE_PROGRAMS;
    report.census.items = report.loaded as u64 + 1;
    report.census.lowered = report.loaded as u64;
    report.census.refused.insert("compute_bound".into(), 1);
    report.count_unread_records(report.loaded + 1);
    assert_eq!(report.failure_count(), 1);
    report.count_unread_records(report.loaded + 4);
    assert_eq!(report.failure_count(), 4);
    assert_eq!(report.census.refused["compute_bound"], 4);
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
    reload_with_rows_timed(c, d, folder, program, &mut [0; 3], false, false, None).map(|(object, _)| object)
}

/// `reload`, and the recipe rows the binary holds (read, and validated against the record by `recipe::validate`), with its time
/// split into `us`: the binary file read, the recipe check, the driver's object creation.
fn reload_with_rows_timed(
    c: &runtime_vk::Ctx, d: &Device, folder: &Folder, program: &ComputeProgram, us: &mut [u128; 3], rebuild_rejected: bool, spirv: bool,
    mut timings: Option<&mut LoadTimings>,
) -> Result<(ComputeObject, Vec<recipe::RecipeRow>), Refusal> {
    let (rows, binary) = reload_checked(c, folder, program, us, timings.as_deref_mut(), !spirv)?;
    let t = Instant::now();
    let made = if spirv {
        drop(binary);
        reload_spirv(c, d, folder, program, timings)
    } else {
        let aligned = Aligned::from_bytes(&binary);
        // Only the aligned copy is read from here on; free the payload before the long driver call.
        drop(binary);
        reload_create(c, d, folder, program, &aligned, rebuild_rejected, timings)
    };
    us[2] = t.elapsed().as_micros();
    made.map(|object| (object, rows))
}

/// The checks of a stored binary before any object is made (`reload_with_rows_timed` without its driver call): the file read, the recipe check and
/// the module check, the first two intervals going into `us`. Returns the recipe rows and the binary.
fn reload_checked(
    c: &runtime_vk::Ctx, folder: &Folder, program: &ComputeProgram, us: &mut [u128; 3], mut timings: Option<&mut LoadTimings>, check_module: bool,
) -> Result<(Vec<recipe::RecipeRow>, Vec<u8>), Refusal> {
    let t = Instant::now();
    let leaf = LoadPhase::BinaryPath.measure(timings.as_deref_mut(), || folder.stage_file(program.id(), "cs", "bin"));
    let (rows, binary) = LoadPhase::BinaryFile.measure(timings.as_deref_mut(), || {
        read_store_binary(&folder.dir, &leaf, &folder.identity, header(c, program), program.id())
    }).map_err(|e| Refusal::with(refusal::BINARY_UNREADABLE, match e {
        super::BinaryReadError::Version(_) => "version".to_string(),
        super::BinaryReadError::Missing(why) | super::BinaryReadError::Record(why) => why,
    }))?;
    us[0] = t.elapsed().as_micros();
    let t = Instant::now();
    LoadPhase::Recipe.measure(timings.as_deref_mut(), || {
        let spec = program.cs.key_spec().map_err(|e| Refusal::with(refusal::RECIPE_DIFFERS, e))?;
        recipe::validate(&rows, &spec, &program.cs, &program.recipe_bindings()).map_err(|e| Refusal::with(refusal::RECIPE_DIFFERS, e))
    })?;
    if check_module && let Some(offer) = crate::gpu::offer::shader_current() {
        LoadPhase::ModuleCheck.measure(timings.as_deref_mut(), || folder.check_module(program.id(), "cs", program.cs.spirv_hash, offer))
            .map_err(Refusal::new)?;
    }
    us[1] = t.elapsed().as_micros();
    Ok((rows, binary))
}

/// The object of a checked binary: the driver creates it from the binary, and from the checked SPIR-V only after `INCOMPATIBLE_SHADER_BINARY_EXT`
/// when `rebuild_rejected`.
fn reload_create(
    c: &runtime_vk::Ctx, d: &Device, folder: &Folder, program: &ComputeProgram, aligned: &Aligned, rebuild_rejected: bool,
    mut timings: Option<&mut LoadTimings>,
) -> Result<ComputeObject, Refusal> {
    let made = create(c, d, program, vk::ShaderCodeTypeEXT::BINARY, aligned.bytes(), timings.as_deref_mut())
        .inspect(|object| note_loaded_shader(object, vk::ShaderCodeTypeEXT::BINARY));
    rebuild_rejected_compute(made, rebuild_rejected, || {
        if let Some(timings) = timings.as_deref_mut() {
            timings.retries += 1;
        }
        reload_spirv(c, d, folder, program, timings)
    })
}

/// Both the diagnostic load and the existing incompatibility retry consume the
/// recipient's checked module, even when its recipe shipped with a donor binary.
fn reload_spirv(
    c: &runtime_vk::Ctx, d: &Device, folder: &Folder, program: &ComputeProgram, mut timings: Option<&mut LoadTimings>,
) -> Result<ComputeObject, Refusal> {
    let offer = crate::gpu::offer::shader_current();
    let words = LoadPhase::RetryModule.measure(timings.as_deref_mut(), || folder.spirv_words(program.id(), "cs", program.cs.spirv_hash, offer))
        .map_err(Refusal::new)?;
    create(c, d, program, vk::ShaderCodeTypeEXT::SPIRV, words_as_bytes(&words), timings)
        .inspect(|object| note_loaded_shader(object, vk::ShaderCodeTypeEXT::SPIRV))
}

fn note_loaded_shader(object: &ComputeObject, code: vk::ShaderCodeTypeEXT) {
    if object.shader != vk::ShaderEXT::null() {
        work::store_shaders_created(vk::ShaderStageFlags::COMPUTE, code, 1);
    }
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
    /// Number of workers spawned for binary read, validation and object creation.
    pub object_threads: usize,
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

#[cfg(test)]
#[test]
fn whole_compute_reload_requires_every_usable_key() {
    let report = LoadReport { loaded: 2, trusted: 2, ..Default::default() };
    assert!(report.check_whole(2).is_ok());
    assert!(report.check_whole(3).is_err());
    let missing = LoadReport { absent: vec![5], ..report };
    assert!(missing.check_whole(2).unwrap_err().contains("0000000000000005"));
    let failed = LoadReport { absent: Vec::new(), failed: vec![(6, Refusal::new("compute_record_unreadable"))], ..missing };
    assert!(failed.check_whole(2).unwrap_err().contains("compute_record_unreadable"));
}

impl LoadReport {
    /// The bounded reader visits at most MAX_COMPUTE_PROGRAMS + 1 paths. Include any
    /// remaining entries in the report without reading or translating those files.
    fn count_unread_records(&mut self, paths: usize) {
        let unread = (paths as u64).saturating_sub(self.census.items);
        if unread != 0 {
            *self.census.refused.entry("compute_bound".into()).or_default() += unread;
            self.census.items += unread;
        }
    }

    /// Absent keys, records refused before object creation, and later object or index failures.
    /// A stored build refusal reaches none of these groups.
    pub(crate) fn failure_count(&self) -> u64 {
        self.absent.len() as u64 + self.census.refused.values().sum::<u64>() + self.failed.len() as u64
    }

    pub(super) fn check_whole(&self, expected: usize) -> Result<(), String> {
        if let Some(&key) = self.absent.first() {
            return Err(format!("whole compute {key:016x}: {}", super::shared::STORE_ENTRY_ABSENT));
        }
        if let Some((key, why)) = self.failed.first() {
            return Err(format!("whole compute {key:016x}: {} {}", why.name, why.detail));
        }
        if self.loaded != expected || self.trusted != expected {
            return Err(format!("whole compute loaded {} trusted {} expected {expected}", self.loaded, self.trusted));
        }
        Ok(())
    }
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
    load_with(c, d, programs, census, false, false, super::startup::load_threads(),
        &|_| Ok(Folder { dir: folder.dir.clone(), identity: folder.identity.clone() }), loaded)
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
    load_shared_observing(c, d, root, keys, trusted, rebuild_rejected, super::startup::load_threads(), |_, _, _| {})
}

pub(super) fn load_shared_observing(
    c: &runtime_vk::Ctx, d: &Device, root: &super::shared::SharedRoot, keys: &BTreeSet<u64>, trusted: bool, rebuild_rejected: bool, threads: usize,
    loaded: impl FnMut(u64, vk::ShaderEXT, &[u32]),
) -> Result<(ComputeIndex, LoadReport), String> {
    let spirv = super::startup::store_spirv();
    let mut timings = (trusted && std::env::var_os("DS_COMPUTE_LOAD_TIMING").is_some_and(|value| value == "1"))
        .then(|| Mutex::new(LoadTimings::default()));
    let start = Instant::now();
    let (paths, absent) = entry_paths(root, keys, trusted, threads, timings.as_mut().map(|timings| timings.get_mut().unwrap()))?;
    let paths_us = start.elapsed().as_micros();
    let path_count = paths.len();
    let (mut out, records) = if trusted {
        let batching = batch::BatchStats::new(batch::load_batch_size(spirv));
        let out = load_trusted(c, d, paths, rebuild_rejected, spirv, threads, &|id| root.entry_folder(id), loaded, timings.as_ref(), batching.enabled().then_some(&batching))?;
        batching.log();
        (out, compute::RecordPhases::default())
    } else {
        let (programs, census, records) = compute::load_programs_timed(paths.into_iter().map(|(_, path)| path).collect(), threads)?;
        (load_with(c, d, programs, census, rebuild_rejected, spirv, threads, &|id| root.entry_folder(id), loaded)?, records)
    };
    if !trusted {
        out.1.count_unread_records(path_count);
    }
    out.1.paths_us = paths_us;
    out.1.absent = absent;
    out.1.records = records;
    crate::info!(
        "compute load: {} records ({} trusted), paths {} ms; records read {} ms + lowered again {} ms + compared {} ms of work, {} ms wall on {} threads; objects: file {} ms + recipe {} ms + driver {} ms of work, {} ms wall; index {} ms",
        out.1.loaded + out.1.failed.len(), out.1.trusted, paths_us / 1000, records.read_us / 1000, records.lower_us / 1000, records.compare_us / 1000,
        records.wall_us / 1000, records.threads, out.1.binary_read_us / 1000, out.1.recipe_us / 1000, out.1.driver_us / 1000, out.1.wall_us / 1000, out.1.index_us / 1000
    );
    if let Some(timings) = timings {
        timings.into_inner().unwrap().log(paths_us);
    }
    Ok(out)
}

enum EntryPath {
    Checked(PathBuf),
    Refused,
    Absent,
}

type EntryPaths = (Vec<(u64, PathBuf)>, Vec<u64>);

/// The checked record path of each entry and the keys with neither an entry nor a stored refusal.
fn entry_paths(
    root: &super::shared::SharedRoot, keys: &BTreeSet<u64>, trusted: bool, threads: usize, timings: Option<&mut LoadTimings>,
) -> Result<EntryPaths, String> {
    entry_paths_with(keys, trusted, || threads, timings, |key, mut timings| {
        if LoadPhase::EntryMetadata.measure(timings.as_deref_mut(), || root.has_entry(key)) {
            LoadPhase::RecordPath.measure(timings, || {
                super::child(&root.entry_dir(key)?, format!("{key:016x}.a7cp"))
            }).map(EntryPath::Checked)
        } else if LoadPhase::EntryMetadata.measure(timings, || root.has_refusal(key)) {
            Ok(EntryPath::Refused)
        } else {
            Ok(EntryPath::Absent)
        }
    })
}

fn entry_paths_with(
    keys: &BTreeSet<u64>, trusted: bool, load_threads: impl FnOnce() -> usize, mut timings: Option<&mut LoadTimings>,
    check: impl Fn(u64, Option<&mut LoadTimings>) -> Result<EntryPath, String> + Sync,
) -> Result<EntryPaths, String> {
    let threads = if trusted && keys.len() >= 64 { load_threads().min(keys.len()) } else { 1 };
    if threads < 2 {
        return scan_entry_paths(keys.iter().copied(), timings, &check);
    }

    let ordered: Vec<_> = keys.iter().copied().collect();
    // Give workers several batches to balance I/O times. Each batch reduces its own timings without a shared lock.
    let batch_size = ordered.len().div_ceil(threads.saturating_mul(4)).max(16);
    let batches: Vec<_> = ordered.chunks(batch_size).collect();
    let may_time = timings.is_some();
    let scanned = super::wholetool::parallel(&batches, threads.min(batches.len()), |batch| {
        let mut local = may_time.then(LoadTimings::default);
        let result = scan_entry_paths(batch.iter().copied(), local.as_mut(), &check);
        (result, local)
    });

    // Parallel returns batches in input order, so the first error and both output lists follow key order.
    let (mut paths, mut absent) = (Vec::new(), Vec::new());
    for (result, local) in scanned {
        let (found, missing) = result?;
        paths.extend(found);
        absent.extend(missing);
        if let (Some(totals), Some(local)) = (timings.as_deref_mut(), local) {
            for phase in [LoadPhase::EntryMetadata, LoadPhase::RecordPath] {
                totals.us[phase as usize] += local.us[phase as usize];
            }
        }
    }
    Ok((paths, absent))
}

fn scan_entry_paths(
    keys: impl Iterator<Item = u64>, mut timings: Option<&mut LoadTimings>,
    check: &impl Fn(u64, Option<&mut LoadTimings>) -> Result<EntryPath, String>,
) -> Result<EntryPaths, String> {
    let (mut paths, mut absent) = (Vec::new(), Vec::new());
    for key in keys {
        match check(key, timings.as_deref_mut())? {
            EntryPath::Checked(path) => paths.push((key, path)),
            EntryPath::Refused => {}
            EntryPath::Absent => absent.push(key),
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

type Loaded = (u64, ComputeProgram, ComputeObject, Vec<compute::Resource>, Vec<recipe::RecipeRow>);
/// One trusted entry's outcome, its time in microseconds and its `[binary read, recipe, driver]` split.
type Made = (Result<Loaded, (u64, Refusal)>, u128, [u128; 3]);

/// A trusted entry's record, read and checked against its key, and the folder of its binary.
fn trusted_record(
    expected: u64, path: &Path, folder_of: FolderOf<'_>, mut timings: Option<&mut LoadTimings>,
) -> Result<(u64, ComputeProgram, Folder), (u64, Refusal)> {
    let program = match timings.as_deref_mut() {
        Some(timing) => LoadPhase::RecordFile.measure(Some(&mut *timing), || ComputeProgram::read_bytes(path))
            .and_then(|bytes| LoadPhase::RecordDecode.measure(Some(timing), || ComputeProgram::decode(&bytes))),
        None => ComputeProgram::read(path),
    }.map_err(|e| (expected, Refusal::with("compute_record_unreadable", e)))?;
    let id = LoadPhase::RecordId.measure(timings.as_deref_mut(), || program.id());
    if id != expected {
        let why = Refusal::with(super::shared::STORE_KEY_MISMATCH, format!("record {id:016x}"));
        return Err((expected, why));
    }
    let folder = LoadPhase::EntryFolder.measure(timings, || folder_of(id))
        .map_err(|e| (id, Refusal::with(refusal::BINARY_UNREADABLE, e)))?;
    Ok((id, program, folder))
}

/// The resource list of a made object from its recipe rows; an unordered recipe destroys the object.
fn finish_entry(
    c: &runtime_vk::Ctx, d: &Device, id: u64, program: ComputeProgram, object: ComputeObject, rows: Vec<recipe::RecipeRow>,
) -> Result<Loaded, (u64, Refusal)> {
    match compute::resources_of_recipe(&rows) {
        Some(resources) => Ok((id, program, object, resources, rows)),
        None => {
            destroy(c, d, object);
            Err((id, Refusal::new("compute_recipe_resources_unordered")))
        }
    }
}

fn load_trusted(c: &runtime_vk::Ctx, d: &Device, paths: Vec<(u64, std::path::PathBuf)>, rebuild_rejected: bool, spirv: bool, threads: usize, folder_of: FolderOf<'_>,
    mut loaded: impl FnMut(u64, vk::ShaderEXT, &[u32]),
    totals: Option<&Mutex<LoadTimings>>,
    batching: Option<&batch::BatchStats>,
) -> Result<(ComputeIndex, LoadReport), String> {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let mut report = LoadReport { object_threads: threads.max(1), ..Default::default() };
    let total = paths.len();
    let (done, step) = (AtomicUsize::new(0), progress_step(total));
    let wall = Instant::now();
    let single = |(expected, path): &(u64, std::path::PathBuf)| -> Made {
        let start = Instant::now();
        let mut parts = [0u128; 3];
        let mut timings = totals.map(|_| LoadTimings::default());
        let out = (|| -> Result<Loaded, (u64, Refusal)> {
            let (id, program, folder) = trusted_record(*expected, path, folder_of, timings.as_mut())?;
            let (object, rows) = reload_with_rows_timed(c, d, &folder, &program, &mut parts, rebuild_rejected, spirv, timings.as_mut())
                .map_err(|r| (id, r))?;
            finish_entry(c, d, id, program, object, rows)
        })();
        let n = done.fetch_add(1, Ordering::Relaxed) + 1;
        if n % step == 0 || n == total {
            progress("compute", n, total);
        }
        let elapsed_us = start.elapsed().as_micros();
        if let (Some(totals), Some(timings)) = (totals, timings) {
            // Do not hold the reduction lock across path checks, reads or Vulkan calls.
            totals.lock().unwrap().add_worker(timings, elapsed_us);
        }
        (out, elapsed_us, parts)
    };
    let made: Vec<Made> = match batching {
        Some(stats) if stats.enabled() => {
            let chunks: Vec<&[(u64, std::path::PathBuf)]> = paths.chunks(stats.size()).collect();
            super::wholetool::parallel(&chunks, threads, |chunk| {
                batch::load_chunk(c, d, chunk, rebuild_rejected, folder_of, stats, &single, (&done, step, total), totals)
            }).into_iter().flatten().collect()
        }
        _ => super::wholetool::parallel(&paths, threads, &single),
    };
    report.wall_us = wall.elapsed().as_micros();
    let private_made = crate::gpu::compbench::private_bytes() >> 20;
    let held_code_mib = made.iter().filter_map(|(out, _, _)| out.as_ref().ok()).map(|(_, program, ..)| program.cs.code.len() * 4).sum::<usize>() >> 20;
    let fill = Instant::now();
    // Keep instruction scans inside index time. Parallel returns one slot per input (including
    // refusals) in order. Only this thread mutates the index, invokes callbacks or destroys objects.
    let mut prepared = if total >= 64 && threads > 1 {
        super::wholetool::parallel(&made, threads.min(total), |(out, _, _)| {
            out.as_ref().ok().map(|(id, program, _, resources, _)| ComputeIndex::prepare(program, resources, *id))
        })
    } else {
        Vec::new()
    }.into_iter();
    let mut index = ComputeIndex::new();
    for (out, us, parts) in made {
        report.binary_read_us += parts[0];
        report.recipe_us += parts[1];
        report.driver_us += parts[2];
        let entry = prepared.next().flatten();
        match out {
            Ok((id, program, object, resources, rows)) => {
                report.create_us += us;
                report.census.items += 1;
                let entry = entry.unwrap_or_else(|| ComputeIndex::prepare(&program, &resources, id));
                match entry.and_then(|facts| {
                    index.insert_prepared(facts);
                    index.set_recipe(id, &rows).map_err(String::from)
                }) {
                    Ok(()) => {
                        index.set_object(id, object);
                        loaded(id, object.shader, &program.cs.code);
                        report.loaded += 1;
                        report.trusted += 1;
                    }
                    Err(e) => {
                        destroy(c, d, object);
                        report.failed.push((id, Refusal::with("compute_index_refused", e)));
                    }
                }
            }
            Err((id, refusal)) => {
                report.census.items += 1;
                report.failed.push((id, refusal));
            }
        }
    }
    report.index_us = fill.elapsed().as_micros();
    crate::info!("compute load memory: private_mib after_objects={private_made} after_index={}; {total} entries, {held_code_mib} MiB of program code held by the worker results until the index fill", crate::gpu::compbench::private_bytes() >> 20);
    Ok((index, report))
}

fn load_with(
    c: &runtime_vk::Ctx, d: &Device, programs: Vec<Lowered>, census: Census, rebuild_rejected: bool, spirv: bool, threads: usize, folder_of: FolderOf<'_>,
    mut loaded: impl FnMut(u64, vk::ShaderEXT, &[u32]),
) -> Result<(ComputeIndex, LoadReport), String> {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let mut report = LoadReport { census, object_threads: threads.max(1), ..Default::default() };
    let mut index = ComputeIndex::new();
    // The objects are made on the threads (the driver creates them side by side, as the graphics load does); the index is filled
    // here in program order, so it is what a serial load made.
    let total = programs.len();
    let (done, step) = (AtomicUsize::new(0), progress_step(total));
    let wall = Instant::now();
    let made = super::wholetool::parallel(&programs, threads, |lowered| {
        let start = Instant::now();
        let mut parts = [0u128; 3];
        let out = folder_of(lowered.program.id()).map_err(|e| e.to_string())
            .map(|folder| reload_with_rows_timed(c, d, &folder, &lowered.program, &mut parts, rebuild_rejected, spirv, None).map(|(object, _)| object));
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

/// Compare two already verified shader modules with a fresh generator word.
/// This isolated timing probe never publishes a module or a driver binary.
#[cfg(test)]
#[test]
#[ignore = "requires matched offline modules and a shader object device"]
fn measure_paired_shader_creation_in_memory() {
    use std::borrow::Cow;
    use crate::gpu::spirv_code::{apply_module_nonce, fresh_module_nonce};
    let _guard = crate::mem::test_state::DEVICE.lock();
    let path = |key| PathBuf::from(std::env::var_os(key).unwrap());
    assert!(std::env::var_os("DS_SPIRV_NONCE").is_none());
    let program = ComputeProgram::decode(&std::fs::read(path("DS_PAIR_PROGRAM")).unwrap()).unwrap();
    let key = program.id();
    let (old_hash, new_hash) = match key {
        0xc35d26c56581147b => (0xc6cb69aa87208563, 0x4cae03387a4fd366),
        0xfdb19ce585279c0c => (0x9f8e39c8e27f86bb, 0x9f8e39c8e27f86bb),
        _ => panic!("unexpected timing fixture"),
    };
    assert_eq!(program.cs.spirv_hash, new_hash);
    let read = |name, expected| {
        let bytes = std::fs::read(path(name)).unwrap();
        assert_eq!(bytes.len() % 4, 0);
        let words = bytes.chunks_exact(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect::<Vec<_>>();
        assert_eq!(super::words_hash(&words), expected);
        assert_eq!(words[0], 0x07230203);
        words
    };
    let old = read("DS_PAIR_ORIGINAL", old_hash);
    let new = read("DS_PAIR_CANDIDATE", new_hash);
    crate::gpu::native_pass::direct::device::enable_tool();
    runtime_vk::init().unwrap();
    let c = runtime_vk::ctx();
    let d = c.direct.as_ref().unwrap();
    assert_eq!(super::vulkan::Identity::query(c).unwrap().folder_name(), std::env::var("DS_PAIR_DEVICE").unwrap());
    super::tool::set_bindless_records(true);
    for (arm, words) in [("new", &new), ("old", &old)] {
        let nonce = fresh_module_nonce();
        assert_ne!(nonce, words[2]);
        let module = apply_module_nonce(Cow::Borrowed(words.as_slice()), Some(nonce));
        assert_eq!(&module[..2], &words[..2]);
        assert_eq!(&module[3..], &words[3..]);
        let start = Instant::now();
        let shader = create_spirv(c, d, &program, &module).unwrap();
        let driver_us = start.elapsed().as_micros();
        let bytes = binary_of(c, d, shader.shader).unwrap();
        destroy(c, d, shader);
        let aligned = Aligned::from_bytes(&bytes);
        let start = Instant::now();
        let checked = create(c, d, &program, vk::ShaderCodeTypeEXT::BINARY, aligned.bytes(), None).unwrap();
        let reload_us = start.elapsed().as_micros();
        destroy(c, d, checked);
        println!("DRIVER_PAIR {key:016x} arm={arm} words={} generator={nonce:08x} driver_us={driver_us} bytes={} reload_us={reload_us}", module.len(), bytes.len());
    }
}
