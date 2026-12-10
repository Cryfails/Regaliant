//! Device-facing A7 operations. All shader creation happens outside recording.

use crate::gpu::native_frame::hostlife::vk_lost;
use super::{BinaryHeader, Program, PsFacts, MAX_BINARY_BYTES, bindings_hash, words_hash};
use super::recipe::{self, Recipes};
use crate::gpu::native_pass::direct::device::Device;
use crate::gpu::native_pass::direct::shaders::{GraphicsShaders, Interface};
use crate::gpu::native_pass::direct::store_id::MrtClass;
use crate::gpu::{shaders, spirv_code, vk as runtime_vk};
use ash::vk;
use std::time::Instant;

pub(in crate::gpu::native_pass::direct) struct Identity {
    pub device_uuid: [u8; vk::UUID_SIZE],
    pub uuid: [u8; vk::UUID_SIZE],
    pub binary_version: u32,
    pub vendor: u32,
    pub device: u32,
    pub driver_version: u32,
    pub driver_id: i32,
    pub driver_info: String,
    pub pipeline_cache_uuid: [u8; vk::UUID_SIZE],
    pub max_reconvergence: bool,
    pub nan_preserve: bool,
    pub nan_preserve_widths: u32,
    /// What the device offers for float controls (`spirv_code::FloatFacts::key`): the modes a module may declare, so a store built where a
    /// device offered other modes is never used on this one.
    pub float_controls: u32,
}

impl Identity {
    pub fn query(c: &runtime_vk::Ctx) -> Self {
        let mut object = vk::PhysicalDeviceShaderObjectPropertiesEXT::default();
        let mut driver = vk::PhysicalDeviceDriverProperties::default();
        let mut card = vk::PhysicalDeviceIDProperties::default();
        let props = {
            let mut all = vk::PhysicalDeviceProperties2::default()
                .push_next(&mut object).push_next(&mut driver).push_next(&mut card);
            unsafe { c.instance.get_physical_device_properties2(c.pdev, &mut all) };
            all.properties
        };
        Self {
            device_uuid: card.device_uuid,
            uuid: object.shader_binary_uuid,
            binary_version: object.shader_binary_version,
            vendor: props.vendor_id,
            device: props.device_id,
            driver_version: props.driver_version,
            driver_id: driver.driver_id.as_raw(),
            driver_info: driver.driver_info_as_c_str().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default(),
            pipeline_cache_uuid: props.pipeline_cache_uuid,
            max_reconvergence: runtime_vk::max_reconvergence(),
            nan_preserve: runtime_vk::nan_preserve(),
            nan_preserve_widths: runtime_vk::nan_preserve_widths(),
            float_controls: runtime_vk::float_facts().key(),
        }
    }

    pub fn uuid_hex(&self) -> String {
        hex(&self.uuid)
    }

    pub fn folder_name(&self) -> String {
        format!("{}-{}", self.uuid_hex(), self.binary_version)
    }

    pub fn text(&self) -> String {
        format!(
            "shaderBinaryUUID={}\nshaderBinaryVersion={}\nvendorID={:x}\ndeviceID={:x}\ndriverVersion={:x}\ndriverID={}\ndriverInfo={}\npipelineCacheUUID={}\nSOURCE_HASH={}\nmax_reconvergence={}\nnan_preserve={}\nnan_preserve_widths={}\nfloat_controls={:x}\n",
            self.uuid_hex(), self.binary_version, self.vendor, self.device, self.driver_version, self.driver_id,
            self.driver_info.escape_default(), hex(&self.pipeline_cache_uuid), rdna::SOURCE_HASH,
            self.max_reconvergence, self.nan_preserve, self.nan_preserve_widths, self.float_controls,
        )
    }
}

impl Identity {
    /// The driver key file (`DSA7K001`): the card id and the driver fields, one `name=value` per line.
    /// None when the card id or the shader binary id reads all zero, so the key proves nothing.
    pub fn key_text(&self) -> Option<String> {
        if self.device_uuid == [0; vk::UUID_SIZE] || self.uuid == [0; vk::UUID_SIZE] {
            return None;
        }
        Some(format!(
            "DSA7K001
deviceUUID={}
vendorID={:x}
deviceID={:x}
driverID={}
driverVersion={:x}
pipelineCacheUUID={}
shaderBinaryUUID={}
shaderBinaryVersion={}
",
            hex(&self.device_uuid), self.vendor, self.device, self.driver_id, self.driver_version,
            hex(&self.pipeline_cache_uuid), self.uuid_hex(), self.binary_version,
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
}

impl PreparedObjects {
    /// Objects of a program that is not bindless: its own layout is the whole pipeline layout.
    pub(crate) fn plain(
        shaders: GraphicsShaders, set_layout: vk::DescriptorSetLayout, pipeline_layout: vk::PipelineLayout, layout_generation: u64,
        push: bool, sgpr_pc: bool,
    ) -> Self {
        let none = vk::DescriptorSetLayout::null();
        Self { shaders, set_layout, pipeline_layout, layout_generation, push, sgpr_pc, bindless: false, bindless_layout: none, layouts: [none, set_layout] }
    }

    pub(crate) fn interface<'a>(&'a self) -> Interface<'a> {
        Interface {
            set_layouts: if self.bindless { &self.layouts[..1] } else { &self.layouts[1..] },
            push_ranges: if self.bindless { &crate::gpu::native_frame::bindless::PUSH_RANGE } else { ranges(self.sgpr_pc) },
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

fn ranges(sgpr_pc: bool) -> &'static [vk::PushConstantRange] {
    super::layout::push_ranges(sgpr_pc)
}

fn create_layout(c: &runtime_vk::Ctx, program: &Program) -> Result<PreparedObjects, vk::Result> {
    let mut slots = std::collections::BTreeSet::new();
    let mut total = 0u32;
    let mut bindings = Vec::with_capacity(program.bindings.len());
    for b in &program.bindings {
        let kind = vk::DescriptorType::from_raw(b.kind as i32);
        let stages = StageFlags::from_raw(b.stages);
        if b.count == 0 || !slots.insert(b.slot)
            || !matches!(kind, vk::DescriptorType::STORAGE_BUFFER | vk::DescriptorType::UNIFORM_BUFFER
                | vk::DescriptorType::SAMPLED_IMAGE | vk::DescriptorType::STORAGE_IMAGE | vk::DescriptorType::SAMPLER)
            || !(stages == StageFlags::VERTEX || (stages == StageFlags::FRAGMENT && program.ps.is_some()))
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
    let info = vk::PipelineLayoutCreateInfo::default()
        .set_layouts(if bindless { &both[..1] } else { &own })
        .push_constant_ranges(if bindless { &crate::gpu::native_frame::bindless::PUSH_RANGE } else { ranges(program.sgpr_pc) });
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
        bindless, bindless_layout, layouts: both,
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
    let push: &[vk::PushConstantRange] = if program.bindless() { &crate::gpu::native_frame::bindless::PUSH_RANGE } else { ranges(program.sgpr_pc) };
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
        Self {
            vs: header(StageFlags::VERTEX, next, modules.vs_hash, PsFacts::default()),
            fs: modules.fs.map(|(hash, facts)| header(StageFlags::FRAGMENT, StageFlags::empty(), hash, facts)),
        }
    }
}

fn create_objects<'a>(
    c: &'a runtime_vk::Ctx, d: &'a Device, program: &Program, headers: Headers,
    code_type: vk::ShaderCodeTypeEXT, vs: &[u8], fs: Option<&[u8]>,
) -> Result<(Objects<'a>, u128), (vk::Result, u128)> {
    let prepared = create_layout(c, program).map_err(|error| (error, 0))?;
    let mut objects = Objects { ctx: c, direct: d, prepared };
    let (layouts, bindless) = (objects.prepared.layouts, objects.prepared.bindless);
    let interface = Interface {
        set_layouts: if bindless { &layouts[..1] } else { &layouts[1..] },
        push_ranges: if bindless { &crate::gpu::native_frame::bindless::PUSH_RANGE } else { ranges(program.sgpr_pc) },
        layout_generation: 0,
    };
    let create = |head: BinaryHeader, bytes| unsafe {
        d.create_stage(
            &interface, StageFlags::from_raw(head.stage), StageFlags::from_raw(head.next_stage),
            code_type, bytes, (head.subgroup_size != 0).then_some(head.subgroup_size),
        )
    };
    let start = Instant::now();
    let timed_error = |error| (error, start.elapsed().as_micros());
    objects.prepared.shaders.vertex = create(headers.vs, vs).map_err(timed_error)?;
    if let Some((head, bytes)) = headers.fs.zip(fs) {
        objects.prepared.shaders.fragment = create(head, bytes).map_err(timed_error)?;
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
    // Vulkan requires 16-byte alignment for both binary calls.
    let vs = Aligned::from_bytes(vs);
    let fs = fs.map(Aligned::from_bytes);
    create_objects(c, d, program, headers, vk::ShaderCodeTypeEXT::BINARY, vs.bytes(), fs.as_ref().map(Aligned::bytes))
}

pub(in crate::gpu::native_pass::direct) struct Sources {
    pub vs: Vec<u32>,
    pub fs: Option<Vec<u32>>,
    pub translate_us: u128,
    pub(super) recipes: Recipes,
    pub(super) ps_facts: Option<PsFacts>,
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
        let start = Instant::now();
        let cycles_before = super::timer::now_cycles();
        let translate = |p: &super::StageRecord| shaders::translate_code_unkept(&p.code, p.code_hash, p.key_spec()?);
        let vs = translate(&program.vs)?;
        let fs = program.ps.as_ref().map(translate).transpose()?;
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
            Ok(Self { vs: vs_words, fs: fs_words, recipes, translate_us, ps_facts })
        })();
        Ok(CheckedSources { hashes_match, input_hashes_match, sources, translate_ns, translate_cycles })
    }

    pub fn create<'a>(
        &self, c: &'a runtime_vk::Ctx, d: &'a Device, program: &Program, headers: Headers,
    ) -> Result<(Objects<'a>, u128), vk::Result> {
        fn bytes(words: &[u32]) -> &[u8] {
            unsafe { std::slice::from_raw_parts(words.as_ptr().cast(), std::mem::size_of_val(words)) }
        }
        create_objects(c, d, program, headers, vk::ShaderCodeTypeEXT::SPIRV, bytes(&self.vs), self.fs.as_deref().map(bytes))
            .map_err(|(error, _)| error)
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
            let translated = shaders::translate_code_unkept(&stage.code, stage.code_hash, spec)?;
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
    let code = rdna::decode_program(&stage.code).map_err(|e| format!("pixel code: {e:?}"))?;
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

    pub(super) fn identity() -> Identity {
        Identity {
            device_uuid: [0xcd; 16], uuid: [0xab; 16], binary_version: 27,
            vendor: 1, device: 2, driver_version: 3, driver_id: 4, driver_info: "driver".into(),
            pipeline_cache_uuid: [0; 16], max_reconvergence: false, nan_preserve: false, nan_preserve_widths: 0, float_controls: 0,
        }
    }

    #[test]
    fn pixel_memory_facts_distinguish_game_stores_from_emitted_lod_atomics() {
        use rdna::translate::{ImageDim, NumClass, ResSpec};
        let op = |table: rdna::tables::Table, name: &str| {
            table.iter().find(|(_, n)| n.split('/').next() == Some(name)).unwrap().0 as u32
        };
        let sample = |name| [(0x3c << 26) | (op(rdna::tables::MIMG, name) << 18) | (0xf << 8) | (1 << 3), 4 << 8 | 2 << 21];
        let mut stage = super::super::tests::sample().vs;
        stage.spec = stage.spec.replacen("s1 v ", "s1 f ", 1);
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
    fn binary_uuid_and_version_name_the_folder() {
        let id = identity();
        assert_eq!(id.folder_name(), "abababababababababababababababab-27");
    }

    #[test]
    fn key_text_has_the_card_id_and_every_driver_field() {
        let mut id = identity();
        id.pipeline_cache_uuid = [0x11; 16];
        assert_eq!(id.key_text().unwrap(), format!(
            "DSA7K001
deviceUUID={}
vendorID=1
deviceID=2
driverID=4
driverVersion=3
pipelineCacheUUID={}
shaderBinaryUUID={}
shaderBinaryVersion=27
",
            "cd".repeat(16), "11".repeat(16), "ab".repeat(16)));
        // The old identity text and with it every file name stay as they were.
        assert!(!id.text().contains("deviceUUID"));
        id.device_uuid = [0; 16];
        assert_eq!(id.key_text(), None);
        id.device_uuid = [1; 16];
        id.uuid = [0; 16];
        assert_eq!(id.key_text(), None);
    }

    #[test]
    fn binary_buffer_has_vulkan_alignment() {
        let bytes = [3u8; 517];
        let buf = Aligned::from_bytes(&bytes);
        assert_eq!(buf.bytes(), &bytes);
        assert_eq!(buf.bytes().as_ptr() as usize % 16, 0);
    }
}
