//! Device-facing A7 operations. All shader creation happens outside recording.

use crate::gpu::native_frame::issue::allwhy::what_if::translation_seal::{Adopted, stored};
use crate::gpu::native_frame::hostlife::vk_lost;
use super::{BinaryHeader, Program, PsFacts, MAX_BINARY_BYTES, bindings_hash, words_hash};
use super::recipe::{self, Recipes};
use super::timer::{self, Phase};
use crate::gpu::native_pass::direct::device::Device;
use crate::gpu::native_pass::direct::shaders::{GraphicsShaders, Interface};
use crate::gpu::native_pass::direct::store_id::MrtClass;
use crate::gpu::native_pass::direct::work;
use crate::gpu::{shaders, spirv_code, vk as runtime_vk};
use ash::vk;
use std::time::Instant;

pub(in crate::gpu::native_pass::direct) use crate::gpu::native_frame::resource::StoreIdentity as Identity;

impl Identity {
    pub fn query(c: &runtime_vk::Ctx) -> Result<Self, &'static str> {
        let profile = runtime_vk::device_profile()?;
        if c.device_digest.as_deref() != Some(&*profile.enabled) {
            return Err("store_device_features_unreadable");
        }
        if !matches!(profile.shaders, crate::gpu::native_frame::resource::ShaderBackend::Objects { .. }) {
            return Err("store_shader_binary_uuid_unavailable");
        }
        profile.identity()
    }

    #[cfg(test)]
    fn from_properties(
        props: &vk::PhysicalDeviceProperties,
        object: &vk::PhysicalDeviceShaderObjectPropertiesEXT<'_>,
        modes: u64,
        offer: &crate::gpu::offer::Offer,
        enabled: &[u8],
    ) -> Self {
        // Vulkan "Binary Shader Compatibility": "the same shaderBinaryUUID and the same or
        // higher shaderBinaryVersion". The store deliberately namespaces exact versions.
        // VkPipelineCacheHeaderVersionOne uses the implementation's pipelineCacheUUID.
        Self::derive(object.shader_binary_uuid, object.shader_binary_version, props.pipeline_cache_uuid, modes, offer, enabled)
    }

    pub(crate) fn derive(
        uuid: [u8; vk::UUID_SIZE], binary_version: u32, pipeline_cache_uuid: [u8; vk::UUID_SIZE],
        modes: u64, offer: &crate::gpu::offer::Offer, enabled: &[u8],
    ) -> Self {
        Self {
            uuid, binary_version, pipeline_cache_uuid,
            modes: super::super::store_id::device_key(modes, offer, enabled),
        }
    }

    pub fn uuid_hex(&self) -> String {
        hex(&self.uuid)
    }

    /// Namespaces the store by Vulkan compatibility and the enabled device and translation modes.
    pub fn folder_name(&self) -> String {
        format!("{}-{}-{:016x}-{}", self.uuid_hex(), self.binary_version, self.modes, hex(&self.pipeline_cache_uuid))
    }

    pub fn text(&self) -> String {
        format!(
            "shaderBinaryUUID={}\nshaderBinaryVersion={}\npipelineCacheUUID={}\nSOURCE_HASH={}\nmodes={:016x}\n",
            self.uuid_hex(), self.binary_version, hex(&self.pipeline_cache_uuid), rdna::SOURCE_HASH, self.modes,
        )
    }
}

impl Identity {
    /// The readiness key also prefixes every reusable shader input. An all-zero shader binary
    /// UUID keeps the existing live_identity_unreadable / reuse_key_unavailable refusal.
    pub fn key_text(&self) -> Option<String> {
        if self.uuid == [0; vk::UUID_SIZE] {
            return None;
        }
        Some(format!(
            "{}\npipelineCacheUUID={}\nshaderBinaryUUID={}\nshaderBinaryVersion={}\nmodes={:016x}\n",
            super::ready::KEY_MAGIC, hex(&self.pipeline_cache_uuid), self.uuid_hex(), self.binary_version, self.modes,
        ))
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct PreparedObjects {
    pub(crate) shaders: GraphicsShaders,
    /// The program's own (push-descriptor) set.
    pub(crate) set_layout: vk::DescriptorSetLayout,
    pub(crate) pipeline_layout: vk::PipelineLayout,
    pub(crate) layout_generation: u64,
    pub(crate) push: bool,
    pub(crate) sgpr_pc: bool,
    /// Its images and samplers are in the bindless set: the pipeline layout is `[bindless set, set_layout]` and has the one
    /// fixed push range (`native_frame::bindless`, contract C2).
    pub(crate) bindless: bool,
    /// The bindless set's layout where `bindless` (else null), and the layouts in set order.
    pub(crate) bindless_layout: vk::DescriptorSetLayout,
    /// `[bindless set, set_layout]`; a program that is not bindless has the second only.
    layouts: [vk::DescriptorSetLayout; 2],
    /// The exact ranges used to create `pipeline_layout`.
    push_ranges: &'static [vk::PushConstantRange],
}

impl PreparedObjects {
    /// Objects of a program that is not bindless: its own layout is the whole pipeline layout.
    pub(crate) fn plain(
        shaders: GraphicsShaders, set_layout: vk::DescriptorSetLayout, pipeline_layout: vk::PipelineLayout, layout_generation: u64,
        push: bool, sgpr_pc: bool,
    ) -> Self {
        let none = vk::DescriptorSetLayout::null();
        let push_ranges = super::layout::push_ranges_of(sgpr_pc, false);
        Self { shaders, set_layout, pipeline_layout, layout_generation, push, sgpr_pc, bindless: false, bindless_layout: none, layouts: [none, set_layout], push_ranges }
    }

    pub(crate) fn interface<'a>(&'a self) -> Interface<'a> {
        Interface {
            set_layouts: if self.bindless { &self.layouts[..1] } else { &self.layouts[1..] },
            push_ranges: self.push_ranges,
            layout_generation: self.layout_generation,
        }
    }
}

pub(in crate::gpu::native_pass::direct) struct Objects<'a> {
    ctx: &'a runtime_vk::Ctx,
    direct: &'a Device,
    prepared: PreparedObjects,
}

impl Objects<'_> {
    pub fn keep(self) -> PreparedObjects {
        let prepared = self.prepared;
        // Startup hands these handles to the device's store for its lifetime.
        std::mem::forget(self);
        prepared
    }
}

impl Drop for Objects<'_> {
    fn drop(&mut self) {
        let prepared = self.prepared;
        unsafe {
            for handle in [prepared.shaders.vertex, prepared.shaders.fragment] {
                if handle != vk::ShaderEXT::null() {
                    self.direct.shaders.destroy_shader(handle, None);
                }
            }
            self.ctx.device.destroy_pipeline_layout(prepared.pipeline_layout, None);
            self.ctx.device.destroy_descriptor_set_layout(prepared.set_layout, None);
        }
    }
}

type StageFlags = vk::ShaderStageFlags;

/// Reject a stored stage before trying to create an object for a disabled feature.
fn unoffered(first: StageFlags, mesh: bool, tessellation: bool) -> Option<&'static str> {
    if !mesh && first == StageFlags::MESH_EXT {
        Some(crate::gpu::offer_mesh::NO_FEATURE)
    } else if !tessellation && first == StageFlags::TESSELLATION_EVALUATION {
        Some(crate::gpu::native_frame::draw::tess_form::STAGE_NOT_OFFERED)
    } else {
        None
    }
}

fn ranges(sgpr_pc: bool) -> &'static [vk::PushConstantRange] {
    super::layout::push_ranges(sgpr_pc)
}

/// The first slot holds the stored vertex, mesh, or tessellation evaluation stage.
fn first_stage(program: &Program) -> StageFlags {
    use rdna::translate::Stage;
    match program.vs.key_spec().map(|spec| spec.stage) {
        Ok(Stage::MeshGs(_)) => StageFlags::MESH_EXT,
        Ok(Stage::TessEval) => StageFlags::TESSELLATION_EVALUATION,
        _ => StageFlags::VERTEX,
    }
}

fn create_layout(c: &runtime_vk::Ctx, program: &Program) -> Result<PreparedObjects, vk::Result> {
    let mut slots = std::collections::BTreeSet::new();
    let mut total = 0u32;
    let mut bindings = Vec::with_capacity(program.bindings.len());
    let first = first_stage(program);
    for b in &program.bindings {
        let kind = vk::DescriptorType::from_raw(b.kind as i32);
        let stages = StageFlags::from_raw(b.stages);
        if b.count == 0 || !slots.insert(b.slot)
            || !matches!(kind, vk::DescriptorType::STORAGE_BUFFER | vk::DescriptorType::UNIFORM_BUFFER
                | vk::DescriptorType::SAMPLED_IMAGE | vk::DescriptorType::STORAGE_IMAGE | vk::DescriptorType::SAMPLER)
            || !(stages == first || (stages == StageFlags::FRAGMENT && program.ps.is_some()))
        {
            return Err(vk::Result::ERROR_INITIALIZATION_FAILED);
        }
        total = total.checked_add(b.count).ok_or(vk::Result::ERROR_INITIALIZATION_FAILED)?;
        bindings.push(vk::DescriptorSetLayoutBinding::default()
            .binding(b.slot).descriptor_type(kind).descriptor_count(b.count).stage_flags(stages));
    }
    if program.push && total > c.max_push {
        return Err(vk::Result::ERROR_FEATURE_NOT_PRESENT);
    }

    let flags = vk::DescriptorSetLayoutCreateFlags::from_raw(program.flags);
    let bindless = program.bindless();
    // A bindless program's layout is the table's set (0) and the program's own set (1), and the one fixed push range.
    let bindless_layout = if bindless {
        crate::gpu::native_frame::bindless::set_layout().map_err(|_| vk::Result::ERROR_FEATURE_NOT_PRESENT)?
    } else {
        vk::DescriptorSetLayout::null()
    };
    // The fixed layout is the bindless set and the one push range: no set of the program's own.
    let set_layout = if bindless {
        vk::DescriptorSetLayout::null()
    } else {
        unsafe { c.device.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().flags(flags).bindings(&bindings), None).map_err(vk_lost("vkCreateDescriptorSetLayout"))? }
    };
    let both = [bindless_layout, set_layout];
    let own = [set_layout];
    let push_ranges = if bindless { crate::gpu::native_frame::bindless::push_range() } else { ranges(program.sgpr_pc) };
    let info = vk::PipelineLayoutCreateInfo::default()
        .set_layouts(if bindless { &both[..1] } else { &own })
        .push_constant_ranges(push_ranges);
    let pipeline_layout = match unsafe { c.device.create_pipeline_layout(&info, None).map_err(vk_lost("vkCreatePipelineLayout")) } {
        Ok(layout) => layout,
        Err(e) => {
            unsafe { c.device.destroy_descriptor_set_layout(set_layout, None) };
            return Err(e);
        }
    };
    Ok(PreparedObjects {
        shaders: GraphicsShaders { vertex: vk::ShaderEXT::null(), geometry: vk::ShaderEXT::null(), fragment: vk::ShaderEXT::null() },
        set_layout, pipeline_layout, layout_generation: 0, push: program.push, sgpr_pc: program.sgpr_pc,
        bindless, bindless_layout, layouts: both, push_ranges,
    })
}

/// The set layouts a program's stages are created against, as their create infos state them (`reuse::SetShape`): the bindless
/// table's, or the program's own (built from the same bindings `create_layout` gives the driver).
fn set_shapes(program: &Program) -> Vec<super::reuse::SetShape> {
    if program.bindless() {
        return vec![super::reuse::SetShape::table()];
    }
    vec![super::reuse::SetShape {
        flags: program.flags,
        bindings: program.bindings.iter().map(|b| (b.slot, b.kind as i32, b.count, b.stages, None)).collect(),
    }]
}

/// The `.dri` bytes (`reuse::dri`) of a program's vertex stage and of its pixel stage: everything `create_objects` gives
/// `vkCreateShadersEXT` for them except the SPIR-V. None when the device cannot be stated (no key, nothing reused). The
/// stage fields are `headers`', the layouts and push ranges are those of `create_layout`.
pub(super) fn driver_inputs(c: &runtime_vk::Ctx, program: &Program, headers: Headers) -> Option<(Vec<u8>, Option<Vec<u8>>)> {
    let sets = set_shapes(program);
    let push: &[vk::PushConstantRange] = if program.bindless() { crate::gpu::native_frame::bindless::push_range() } else { ranges(program.sgpr_pc) };
    let one = |head: BinaryHeader| super::reuse::dri(c, &super::reuse::StageInput {
        stage: head.stage, next_stage: head.next_stage, full: false,
        subgroup: (head.subgroup_size != 0).then_some(head.subgroup_size), sets: &sets, push,
    });
    let vs = one(headers.vs)?;
    let fs = match headers.fs {
        Some(head) => Some(one(head)?),
        None => None,
    };
    Some((vs, fs))
}

#[derive(Clone, Copy)]
pub(in crate::gpu::native_pass::direct) struct Headers {
    pub vs: BinaryHeader,
    pub fs: Option<BinaryHeader>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct Modules {
    pub vs_hash: u64,
    pub fs: Option<(u64, PsFacts)>,
}

impl Headers {
    pub fn new(c: &runtime_vk::Ctx, program: &Program, modules: Modules) -> Self {
        let hash = bindings_hash(program.flags, &program.bindings);
        let header = |stage, next: StageFlags, spirv_hash, ps_facts| BinaryHeader {
            stage: StageFlags::as_raw(stage),
            next_stage: next.as_raw(),
            spirv_hash,
            ps_facts,
            bindings_hash: hash,
            subgroup_size: if c.wants_subgroup32(stage) { 32 } else { 0 },
        };
        let ps = program.ps.as_ref();
        let next = if ps.is_some() { StageFlags::FRAGMENT } else { StageFlags::empty() };
        let first = first_stage(program);
        Self {
            vs: header(first, next, modules.vs_hash, PsFacts::default()),
            fs: modules.fs.map(|(hash, facts)| header(StageFlags::FRAGMENT, StageFlags::empty(), hash, facts)),
        }
    }
}

fn create_stage(
    d: &Device, interface: &Interface<'_>, head: BinaryHeader, code_type: vk::ShaderCodeTypeEXT, bytes: &[u8],
) -> Result<vk::ShaderEXT, vk::Result> {
    unsafe {
        d.create_stage(
            interface, StageFlags::from_raw(head.stage), StageFlags::from_raw(head.next_stage),
            code_type, bytes, (head.subgroup_size != 0).then_some(head.subgroup_size),
        )
    }
}

fn create_objects<'a, const STORE_LOAD: bool>(
    c: &'a runtime_vk::Ctx, d: &'a Device, program: &Program, headers: Headers,
    code_type: vk::ShaderCodeTypeEXT, vs: &[u8], fs: Option<&[u8]>,
) -> Result<(Objects<'a>, u128), (vk::Result, u128)> {
    create_objects_with(c, d, program, headers, vs, fs, |interface, head, _, bytes| {
        let shader = create_stage(d, interface, head, code_type, bytes)?;
        if STORE_LOAD && shader != vk::ShaderEXT::null() {
            work::store_shaders_created(StageFlags::from_raw(head.stage), code_type, 1);
        }
        Ok(shader)
    })
}

fn create_objects_with<'a>(
    c: &'a runtime_vk::Ctx, d: &'a Device, program: &Program, headers: Headers, vs: &[u8], fs: Option<&[u8]>,
    mut create: impl FnMut(&Interface<'_>, BinaryHeader, bool, &[u8]) -> Result<vk::ShaderEXT, vk::Result>,
) -> Result<(Objects<'a>, u128), (vk::Result, u128)> {
    if unoffered(StageFlags::from_raw(headers.vs.stage), d.capabilities.mesh.offered(), d.capabilities.tessellation).is_some() {
        return Err((vk::Result::ERROR_FEATURE_NOT_PRESENT, 0));
    }
    let prepared = create_layout(c, program).map_err(|error| (error, 0))?;
    let mut objects = Objects { ctx: c, direct: d, prepared };
    let (layouts, bindless) = (objects.prepared.layouts, objects.prepared.bindless);
    let interface = Interface {
        set_layouts: if bindless { &layouts[..1] } else { &layouts[1..] },
        push_ranges: if bindless { crate::gpu::native_frame::bindless::push_range() } else { ranges(program.sgpr_pc) },
        layout_generation: 0,
    };
    let start = Instant::now();
    let timed_error = |error| (error, start.elapsed().as_micros());
    objects.prepared.shaders.vertex = create(&interface, headers.vs, false, vs).map_err(timed_error)?;
    if let Some((head, bytes)) = headers.fs.zip(fs) {
        objects.prepared.shaders.fragment = create(&interface, head, true, bytes).map_err(timed_error)?;
    }
    Ok((objects, start.elapsed().as_micros()))
}

#[repr(C, align(16))]
#[derive(Clone)]
pub(super) struct Block([u8; 16]);

pub(super) struct Aligned {
    blocks: Vec<Block>,
    len: usize,
}

impl Aligned {
    pub(super) fn new(len: usize) -> Self {
        Self { blocks: vec![Block([0; 16]); len.div_ceil(16)], len }
    }

    pub(super) fn from_bytes(bytes: &[u8]) -> Self {
        let mut buffer = Self::new(bytes.len());
        buffer.bytes_mut().copy_from_slice(bytes);
        buffer
    }

    pub(super) fn bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.blocks.as_ptr().cast(), self.len) }
    }

    pub(super) fn bytes_mut(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.blocks.as_mut_ptr().cast(), self.len) }
    }
}

pub(in crate::gpu::native_pass::direct) fn load<'a>(
    c: &'a runtime_vk::Ctx, d: &'a Device, program: &Program, headers: Headers,
    vs: &[u8], fs: Option<&[u8]>,
) -> Result<(Objects<'a>, u128), (vk::Result, u128)> {
    load_binary::<false>(c, d, program, headers, vs, fs)
}

pub(super) fn load_binary<'a, const STORE_LOAD: bool>(
    c: &'a runtime_vk::Ctx, d: &'a Device, program: &Program, headers: Headers,
    vs: &[u8], fs: Option<&[u8]>,
) -> Result<(Objects<'a>, u128), (vk::Result, u128)> {
    // Vulkan requires 16-byte alignment for both binary calls.
    let vs = Aligned::from_bytes(vs);
    let fs = fs.map(Aligned::from_bytes);
    create_objects::<STORE_LOAD>(c, d, program, headers, vk::ShaderCodeTypeEXT::BINARY, vs.bytes(), fs.as_ref().map(Aligned::bytes))
}

/// The SPIR-V creation path for preparation, diagnostic startup and live shared-store recovery.
pub(super) fn create_spirv<'a, const STORE_LOAD: bool>(
    c: &'a runtime_vk::Ctx, d: &'a Device, program: &Program, headers: Headers, vs: &[u32], fs: Option<&[u32]>,
) -> Result<(Objects<'a>, u128), vk::Result> {
    create_objects::<STORE_LOAD>(c, d, program, headers, vk::ShaderCodeTypeEXT::SPIRV, word_bytes(vs), fs.map(word_bytes))
        .map_err(|(error, _)| error)
}

fn word_bytes(words: &[u32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(words.as_ptr().cast(), std::mem::size_of_val(words)) }
}

fn build_stage<T>(
    donor: &mut Option<Vec<u8>>, load: impl FnOnce(&[u8]) -> Result<T, vk::Result>,
    compile: impl FnOnce() -> Result<T, vk::Result>,
) -> Result<T, vk::Result> {
    if let Some(bytes) = donor {
        match load(bytes) {
            Err(vk::Result::INCOMPATIBLE_SHADER_BINARY_EXT) => *donor = None,
            result => return result,
        }
    }
    compile()
}

/// Each graphics stage is an unlinked object. Load a matching payload with the recipient's exact
/// layout and stage flags, then retry that stage from its own SPIR-V on binary incompatibility.
pub(super) fn prepare_reused(
    c: &runtime_vk::Ctx, d: &Device, program: &Program, headers: Headers, source: &Sources,
    mut vs: Option<Vec<u8>>, mut fs: Option<Vec<u8>>,
) -> Result<(Binaries, u128), String> {
    let id = program.id();
    let (objects, create_us) = create_objects_with(c, d, program, headers, word_bytes(&source.vs),
        source.fs.as_deref().map(word_bytes), |interface, head, fragment, spirv| {
            let donor = if fragment { &mut fs } else { &mut vs };
            build_stage(donor, |binary| {
                let binary = Aligned::from_bytes(binary);
                timer::time(Phase::GfxVerify,
                    || create_stage(d, interface, head, vk::ShaderCodeTypeEXT::BINARY, binary.bytes()))
            }, || timer::time(Phase::GfxDriver,
                || create_stage(d, interface, head, vk::ShaderCodeTypeEXT::SPIRV, spirv)))
        }).map_err(|(e, _)| format!("shader create {id:016x}: {e}"))?;
    let hits = u64::from(vs.is_some()) + u64::from(fs.is_some());
    let payload = |donor: Option<Vec<u8>>, shader| {
        if let Some(bytes) = donor {
            return Ok(bytes);
        }
        let span = timer::begin();
        let result = objects.binary(shader);
        span.end_more(Phase::GfxDriver);
        result
    };
    let binaries = (|| {
        let vs = payload(vs, objects.prepared.shaders.vertex)?;
        let fs = if headers.fs.is_some() { Some(payload(fs, objects.prepared.shaders.fragment)?) } else { None };
        Ok::<_, vk::Result>(Binaries { vs, fs, recipes: source.recipes.clone() })
    })().map_err(|e| format!("shader binary {id:016x}: {e}"))?;
    let stages = 1 + u64::from(binaries.fs.is_some());
    timer::note_payloads(false, true, hits);
    timer::note_payloads(false, false, stages - hits);
    Ok((binaries, create_us))
}

pub(in crate::gpu::native_pass::direct) struct Sources {
    pub vs: Vec<u32>,
    pub fs: Option<Vec<u32>>,
    pub translate_us: u128,
    pub(super) recipes: Recipes,
    pub(super) ps_facts: Option<PsFacts>,
    pub(super) receipts: [Option<Adopted>; 2],
}

pub(super) struct CheckedSources {
    pub hashes_match: bool,
    pub input_hashes_match: bool,
    pub sources: Result<Sources, &'static str>,
    /// The translation's own wall nanoseconds and calling-thread cycles (the span `translate_us` is made from; `timer`).
    pub translate_ns: u64,
    pub translate_cycles: u64,
}

impl Sources {
    pub(super) fn modules(&self) -> Modules {
        Modules {
            vs_hash: words_hash(&self.vs),
            fs: self.fs.as_deref().zip(self.ps_facts).map(|(words, facts)| (words_hash(words), facts)),
        }
    }

    pub(super) fn check(program: &Program) -> Result<CheckedSources, String> {
        Self::check_with::<false>(program, &mut [None, None])
    }

    pub(super) fn check_for_store(
        program: &Program, receipts: &mut super::receipts::GraphicsBatch,
    ) -> Result<CheckedSources, String> {
        Self::check_with::<true>(program, receipts)
    }

    fn check_with<const RECEIPTS: bool>(
        program: &Program, receipts: &mut super::receipts::GraphicsBatch,
    ) -> Result<CheckedSources, String> {
        let start = Instant::now();
        let cycles_before = super::timer::now_cycles();
        let translate = |p: &super::StageRecord, receipt: &mut Option<Adopted>| {
            let spec = p.key_spec()?;
            if RECEIPTS {
                stored::translate(&p.code, p.code_hash, spec, receipt)
            } else {
                shaders::translate_native_code_unkept(&p.code, p.code_hash, spec)
            }
        };
        let vs = translate(&program.vs, &mut receipts[0])?;
        let fs = program.ps.as_ref().map(|p| translate(p, &mut receipts[1])).transpose()?;
        let (flags, sgpr_pc, bindings) = super::layout::layout(&vs, fs.as_ref(), program.push);
        let module = |t: &shaders::Translated| spirv_code::module_code_for_objects(&t.out.spirv).into_owned();
        let vs_words = module(&vs);
        let fs_words = fs.as_ref().map(module);
        let ps_facts = program.ps.as_ref().zip(fs.as_ref()).map(|(stage, t)| pixel_facts(stage, t, program.classes_explicit())).transpose()?;
        let translate_us = start.elapsed().as_micros();
        let (translate_ns, translate_cycles) = (start.elapsed().as_nanos() as u64, super::timer::now_cycles().wrapping_sub(cycles_before));
        let vs_hash = words_hash(&vs_words);
        let fs_hash = fs_words.as_deref().map(words_hash);
        let hashes_match = vs_hash == program.vs.spirv_hash && fs_hash == program.ps.as_ref().map(|p| p.spirv_hash);
        let input_hashes_match = verify_original(&program.vs, vs_hash)?
            && program.ps.as_ref().zip(fs_hash).map(|(stage, hash)| verify_original(stage, hash)).transpose()?.unwrap_or(true);
        let sources = (|| {
            if (flags, sgpr_pc, &bindings) != (program.flags, program.sgpr_pc, &program.bindings) {
                return Err("translated layout differs from the capture");
            }
            // The device check of each module's float controls, once at load (`spirv_code::float_check`): a request the device does not offer is
            // refused by name.
            spirv_code::float_check(&vs.out.spirv)?;
            if let Some(fs) = &fs {
                spirv_code::float_check(&fs.out.spirv)?;
            }
            let recipes = Recipes {
                vs: recipe::project(&vs, &program.vs, &bindings)?,
                fs: fs.as_ref().zip(program.ps.as_ref()).map(|(t, p)| recipe::project(t, p, &bindings)).transpose()?,
            };
            Ok(Self { vs: vs_words, fs: fs_words, recipes, translate_us, ps_facts, receipts: std::mem::take(receipts) })
        })();
        Ok(CheckedSources { hashes_match, input_hashes_match, sources, translate_ns, translate_cycles })
    }

    pub fn create<'a>(
        &self, c: &'a runtime_vk::Ctx, d: &'a Device, program: &Program, headers: Headers,
    ) -> Result<(Objects<'a>, u128), vk::Result> {
        create_spirv::<false>(c, d, program, headers, &self.vs, self.fs.as_deref())
    }

    pub fn nonce(&mut self, value: u32) {
        self.vs[2] = value;
        if let Some(fs) = &mut self.fs {
            fs[2] = value;
        }
    }
}

fn verify_original(stage: &super::StageRecord, rebuilt_hash: u64) -> Result<bool, String> {
    if stage.original_modules.is_empty() {
        return Ok(stage.spirv_hash == rebuilt_hash);
    }
    for (original, saved) in &stage.original_modules {
        let hash = if *original == stage.spec {
            rebuilt_hash
        } else {
            let spec = rdna::translate::Spec::from_words(original).ok_or("invalid original shader spec")?;
            let translated = shaders::translate_native_code_unkept(&stage.code, stage.code_hash, spec)?;
            words_hash(&spirv_code::module_code_for_objects(&translated.out.spirv))
        };
        if hash != *saved { return Ok(false); }
    }
    Ok(true)
}

fn pixel_facts(stage: &super::StageRecord, t: &shaders::Translated, saved: bool) -> Result<PsFacts, String> {
    let mrt_mask = u8::try_from(t.out.mrt_mask).map_err(|_| "mrt_export_class_unknown")?;
    for (slot, mrt) in t.spec.mrt.iter().enumerate() {
        if mrt_mask & (1 << slot) != 0 && !rdna::translate::mrt_multi(mrt) && MrtClass::of_slot(*mrt, true).is_none() {
            return Err(format!("mrt_export_class_unknown slot={slot} format={}", mrt.export_format));
        }
    }
    let code = rdna::decode_native_program(&stage.code).map_err(|e| format!("pixel code: {e:?}"))?;
    Ok(PsFacts {
        writes_memory: rdna::translate::writes_memory(&code),
        lod_atomics: lod_atomics(&t.out)?,
        mrt_mask,
    })
}

/// A declared LOD binding can survive translation without any sampling that updates it.
fn lod_atomics(out: &rdna::translate::Output) -> Result<bool, String> {
    use rdna::translate::BindingKind;
    use rspirv::{dr::{self, Operand}, spirv::{Decoration, Op}};

    let Some(binding) = out.bindings.iter().find(|b| b.kind == BindingKind::LodStats) else {
        return Ok(false);
    };
    let module = dr::load_words(&out.spirv).map_err(|e| e.to_string())?;
    let base = module.annotations.iter().find_map(|ins| match ins.operands.as_slice() {
        [Operand::IdRef(id), Operand::Decoration(Decoration::Binding), Operand::LiteralBit32(n)]
            if ins.class.opcode == Op::Decorate && *n == binding.binding => Some(*id),
        _ => None,
    }).ok_or("translated LOD binding has no SPIR-V variable")?;
    let mut pointers = std::collections::BTreeSet::new();
    for ins in module.functions.iter().flat_map(|f| f.blocks.iter()).flat_map(|b| &b.instructions) {
        match ins.class.opcode {
            Op::AccessChain if ins.operands.first() == Some(&Operand::IdRef(base)) => {
                pointers.extend(ins.result_id);
            }
            Op::AtomicUMin | Op::AtomicIAdd => {
                if matches!(ins.operands.first(), Some(Operand::IdRef(p)) if pointers.contains(p)) {
                    return Ok(true);
                }
            }
            _ => {}
        }
    }
    Ok(false)
}

pub(in crate::gpu::native_pass::direct) struct Binaries {
    pub vs: Vec<u8>,
    pub fs: Option<Vec<u8>>,
    pub(super) recipes: Recipes,
}

impl Binaries {
    pub(super) fn validate(&self, program: &Program) -> Result<(), String> {
        let tessellation = crate::gpu::native_frame::bindless::tessellation_enabled();
        if let Some(name) = unoffered(first_stage(program), crate::gpu::offer_mesh::is_enabled(), tessellation) {
            return Err(name.into());
        }
        let vs = program.vs.key_spec()?;
        recipe::validate(&self.recipes.vs, &vs, &program.vs, &program.bindings)?;
        match (&self.recipes.fs, &program.ps) {
            (Some(rows), Some(ps)) => recipe::validate(rows, &ps.key_spec()?, ps, &program.bindings)?,
            (None, None) => {}
            _ => return Err("recipe_missing".into()),
        }
        Ok(())
    }
}

impl Objects<'_> {
    pub(super) fn binaries(&self, recipes: &Recipes) -> Result<Binaries, vk::Result> {
        let vs = self.binary(self.prepared.shaders.vertex)?;
        let fs = (self.prepared.shaders.fragment != vk::ShaderEXT::null())
            .then(|| self.binary(self.prepared.shaders.fragment)).transpose()?;
        Ok(Binaries { vs, fs, recipes: recipes.clone() })
    }

    fn binary(&self, shader: vk::ShaderEXT) -> Result<Vec<u8>, vk::Result> {
        let f = self.direct.shaders.fp().get_shader_binary_data_ext;
        let device = self.ctx.device.handle();
        let mut size = 0;
        let rc = unsafe { f(device, shader, &mut size, std::ptr::null_mut()) };
        if rc != vk::Result::SUCCESS {
            return Err(rc);
        }
        if size == 0 || size > MAX_BINARY_BYTES {
            return Err(vk::Result::ERROR_UNKNOWN);
        }
        let mut data = Aligned::new(size);
        let rc = unsafe { f(device, shader, &mut size, data.bytes_mut().as_mut_ptr().cast()) };
        if rc != vk::Result::SUCCESS {
            return Err(rc);
        }
        if size != data.len {
            return Err(vk::Result::ERROR_UNKNOWN);
        }
        Ok(data.bytes().into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_stage_reuses_or_retries_its_binary_and_device_loss_is_terminal() {
        let counts = std::cell::Cell::new((0, 0));
        let calls = &counts;
        let compile = || {
            let (loads, compiles) = calls.get();
            calls.set((loads, compiles + 1));
            Ok(2)
        };
        let load = |result| move |bytes: &[u8]| {
            let (loads, compiles) = calls.get();
            calls.set((loads + 1, compiles));
            assert_eq!(bytes, [7]);
            result
        };

        let mut donor = Some(vec![7]);
        assert_eq!(build_stage(&mut donor, load(Ok(1)), compile), Ok(1));
        assert_eq!(calls.get(), (1, 0));
        assert_eq!(donor, Some(vec![7]));
        assert_eq!(build_stage(&mut donor, load(Err(vk::Result::INCOMPATIBLE_SHADER_BINARY_EXT)), compile), Ok(2));
        assert_eq!(calls.get(), (2, 1));
        assert_eq!(donor, None);
        let mut donor = Some(vec![7]);
        assert_eq!(build_stage(&mut donor, load(Err(vk::Result::ERROR_DEVICE_LOST)), compile), Err(vk::Result::ERROR_DEVICE_LOST));
        assert_eq!(calls.get(), (3, 1));
        assert_eq!(build_stage(&mut None, load(Ok(1)), compile), Ok(2));
        assert_eq!(calls.get(), (3, 2));
    }

    pub(super) fn identity() -> Identity {
        Identity {
            uuid: [0xab; 16], binary_version: 27, pipeline_cache_uuid: [0; 16], modes: 0,
        }
    }

    /// The identity folder follows the enabled device digest (`device_digest`): the same digest is one folder for the store tool and the
    /// replay, another digest (VK_KHR_maintenance8 enabled by one and not the other, the cause of the pm3dra `store_miss` on every key) another.
    #[test]
    fn the_identity_folder_follows_the_enabled_device_digest() {
        let offer = crate::gpu::offer::Offer::from_report(crate::gpu::offer::Report::everything());
        let (props, object) = (vk::PhysicalDeviceProperties::default(), vk::PhysicalDeviceShaderObjectPropertiesEXT::default());
        let folder = |digest: &[u8]| Identity::from_properties(&props, &object, 5, &offer, digest).folder_name();
        let (without, with) = (b"digest without maintenance8".as_slice(), b"digest with maintenance8".as_slice());
        assert_eq!(folder(with), folder(with));
        assert_ne!(folder(with), folder(without));
    }

    /// A stored program whose first stage is the geometry set's mesh form on a device that does not enable the mesh stage is stopped by name before any shader
    /// object is made (`ngg_gs_mesh_shader_unoffered`, the device's own report: a made-up one here), in the store's validation too; the same program on a device
    /// that offers it, and a vertex program on either, are not stopped.
    #[test]
    fn a_stored_mesh_program_on_a_device_without_it_is_named() {
        let mut program = super::super::tests::sample();
        use rdna::translate::{MeshOut, Stage};
        let mut spec = program.vs.key_spec().unwrap();
        for (stage, flags, stop) in [
            (Stage::Vertex, StageFlags::VERTEX, None),
            (Stage::MeshGs(MeshOut::Triangles), StageFlags::MESH_EXT, Some(crate::gpu::offer_mesh::NO_FEATURE)),
            (Stage::TessEval, StageFlags::TESSELLATION_EVALUATION, Some(crate::gpu::native_frame::draw::tess_form::STAGE_NOT_OFFERED)),
        ] {
            spec.stage = stage;
            program.vs.spec = spec.to_words();
            assert_eq!(first_stage(&program), flags);
            assert_eq!(unoffered(flags, false, false), stop);
            assert_eq!(unoffered(flags, true, true), None);
        }
        assert_eq!(crate::gpu::offer_mesh::NO_FEATURE, "ngg_gs_mesh_shader_unoffered");
    }

    #[test]
    fn pixel_memory_facts_distinguish_game_stores_from_emitted_lod_atomics() {
        use rdna::translate::{ImageDim, NumClass, ResSpec};
        let op = |table: rdna::tables::Table, name: &str| {
            table.iter().find(|(_, n)| n.split('/').next() == Some(name)).unwrap().0 as u32
        };
        let sample = |name| [(0x3c << 26) | (op(rdna::tables::MIMG, name) << 18) | (0xf << 8) | (1 << 3), 4 << 8 | 2 << 21];
        let mut stage = super::super::tests::sample().vs;
        stage.spec = stage.spec.replacen("s2 v ", "s2 f ", 1);
        let base = stage.key_spec().unwrap();
        for (words, lod, writes, atomics) in [
            (sample("image_sample_lz").to_vec(), true, false, true),
            (sample("image_sample_lz").to_vec(), false, false, false),
            (sample("image_sample_c").to_vec(), true, false, false),
            (vec![0xe0702000, 0x80000100], false, true, false),
        ] {
            stage.code = words;
            let game_store = writes;
            stage.code.extend([0xf8000890, 0, 0xbf810000]);
            stage.code_hash = shaders::hash_words(&stage.code);
            let mut spec = base.clone();
            spec.user_sgprs = if game_store { 4 } else { 12 };
            spec.resources = if game_store {
                vec![ResSpec::Buffer { format: 0, dst_sel: 0 }]
            } else {
                vec![ResSpec::Image { dim: ImageDim::D2, class: NumClass::Float, depth: false }, ResSpec::Sampler]
            };
            spec.lod_stats = lod;
            let translated = shaders::translate_code_unkept(&stage.code, stage.code_hash, spec).unwrap();
            assert_eq!(pixel_facts(&stage, &translated, false).unwrap(),
                PsFacts { writes_memory: writes, lod_atomics: atomics, mrt_mask: 0 });
        }
    }

    #[test]
    fn readiness_and_reuse_keys_follow_binary_compatibility_and_enabled_capabilities() {
        use crate::gpu::offer::{Offer, Report};

        let props = vk::PhysicalDeviceProperties {
            vendor_id: 11,
            device_id: 31,
            driver_version: 8,
            pipeline_cache_uuid: [0x11; vk::UUID_SIZE],
            ..Default::default()
        };
        let object = vk::PhysicalDeviceShaderObjectPropertiesEXT::default()
            .shader_binary_uuid([0xab; vk::UUID_SIZE]).shader_binary_version(27);
        let card = vk::PhysicalDeviceIDProperties::default()
            .device_uuid([0x12; vk::UUID_SIZE]).driver_uuid([0x34; vk::UUID_SIZE]);
        let report = Report::everything();
        let enabled = b"enabled features";
        let make_keys = |props, card: vk::PhysicalDeviceIDProperties<'_>, object: vk::PhysicalDeviceShaderObjectPropertiesEXT<'_>, report, enabled: &[u8]| {
            let mut card = card;
            let mut object = object;
            let queried = vk::PhysicalDeviceProperties2::default()
                .properties(props).push_next(&mut card).push_next(&mut object).properties;
            let id = Identity::from_properties(&queried, &object, 17, &Offer::from_report(report), enabled);
            (id.folder_name(), id.key_text().unwrap(), super::super::reuse::compatibility_prefix(&id, enabled).unwrap())
        };
        let base = make_keys(props, card, object, report.clone(), enabled);
        let mut other_props = props;
        other_props.vendor_id = 22;
        other_props.device_id = 32;
        other_props.driver_version = 9;
        let mut other_report = report.clone();
        other_report.name = "another card".into();
        let other_card = card.device_uuid([0x56; vk::UUID_SIZE]).driver_uuid([0x78; vk::UUID_SIZE]);
        assert_eq!(base, make_keys(other_props, other_card, object, other_report, enabled));

        other_props.pipeline_cache_uuid[0] ^= 1;
        let mut other_report = report.clone();
        other_report.features.sample_rate_shading = false;
        for changed in [
            make_keys(props, card, object.shader_binary_uuid([0xcd; vk::UUID_SIZE]), report.clone(), enabled),
            make_keys(props, card, object.shader_binary_version(28), report.clone(), enabled),
            make_keys(other_props, other_card, object, report.clone(), enabled),
            make_keys(props, card, object, other_report, enabled),
            make_keys(props, card, object, report, b"changed features"),
        ] {
            assert_ne!(base.0, changed.0, "folder");
            assert_ne!(base.1, changed.1, "readiness");
            assert_ne!(base.2, changed.2, "reuse");
        }
    }

    #[test]
    fn readiness_key_schema_and_missing_shader_uuid() {
        let mut id = identity();
        id.pipeline_cache_uuid = [0x11; vk::UUID_SIZE];
        id.modes = 0xabc;
        assert_eq!(id.folder_name(), format!("{}-27-0000000000000abc-{}", "ab".repeat(16), "11".repeat(16)));
        assert_eq!(id.key_text().unwrap(), format!(
            "DSA7K002\npipelineCacheUUID={}\nshaderBinaryUUID={}\nshaderBinaryVersion=27\nmodes=0000000000000abc\n",
            "11".repeat(16), "ab".repeat(16)));
        id.uuid = [0; vk::UUID_SIZE];
        assert_eq!(id.key_text(), None);
        assert_eq!(super::super::reuse::compatibility_prefix(&id, b"features"), None);
    }

    #[test]
    fn binary_buffer_has_vulkan_alignment() {
        let bytes = [3u8; 517];
        let buf = Aligned::from_bytes(&bytes);
        assert_eq!(buf.bytes(), &bytes);
        assert_eq!(buf.bytes().as_ptr() as usize % 16, 0);
    }
}
