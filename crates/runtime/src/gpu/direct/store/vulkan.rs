//! Device-facing A7 operations. All shader creation happens outside recording.

use super::{BinaryHeader, Program, MAX_BINARY_BYTES, bindings_hash, words_hash};
use super::recipe::{self, Recipes};
use crate::gpu::native_pass::direct::device::Device;
use crate::gpu::native_pass::direct::shaders::{GraphicsShaders, Interface};
use crate::gpu::{exec, shaders, vk as runtime_vk};
use ash::vk;
use std::time::Instant;

pub(in crate::gpu::native_pass::direct) struct Identity {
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
}

impl Identity {
    pub fn query(c: &runtime_vk::Ctx) -> Self {
        let mut object = vk::PhysicalDeviceShaderObjectPropertiesEXT::default();
        let mut driver = vk::PhysicalDeviceDriverProperties::default();
        let props = {
            let mut all = vk::PhysicalDeviceProperties2::default().push_next(&mut object).push_next(&mut driver);
            unsafe { c.instance.get_physical_device_properties2(c.pdev, &mut all) };
            all.properties
        };
        Self {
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
            "shaderBinaryUUID={}\nshaderBinaryVersion={}\nvendorID={:x}\ndeviceID={:x}\ndriverVersion={:x}\ndriverID={}\ndriverInfo={}\npipelineCacheUUID={}\nSOURCE_HASH={}\nmax_reconvergence={}\nnan_preserve={}\nnan_preserve_widths={}\n",
            self.uuid_hex(), self.binary_version, self.vendor, self.device, self.driver_version, self.driver_id,
            self.driver_info.escape_default(), hex(&self.pipeline_cache_uuid), rdna::SOURCE_HASH,
            self.max_reconvergence, self.nan_preserve, self.nan_preserve_widths,
        )
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

#[derive(Clone, Copy)]
pub(crate) struct PreparedObjects {
    pub(crate) shaders: GraphicsShaders,
    pub(crate) set_layout: vk::DescriptorSetLayout,
    pub(crate) pipeline_layout: vk::PipelineLayout,
    pub(crate) layout_generation: u64,
    pub(crate) push: bool,
    pub(crate) sgpr_pc: bool,
}

impl PreparedObjects {
    pub(crate) fn interface<'a>(&'a self) -> Interface<'a> {
        Interface {
            set_layouts: std::slice::from_ref(&self.set_layout),
            push_ranges: ranges(self.sgpr_pc),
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
    exec::sgpr_pc_ranges(StageFlags::VERTEX, sgpr_pc)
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
    let set_layout = unsafe { c.device.create_descriptor_set_layout(
        &vk::DescriptorSetLayoutCreateInfo::default().flags(flags).bindings(&bindings), None,
    )? };
    let layouts = [set_layout];
    let info = vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts).push_constant_ranges(ranges(program.sgpr_pc));
    let pipeline_layout = match unsafe { c.device.create_pipeline_layout(&info, None) } {
        Ok(layout) => layout,
        Err(e) => {
            unsafe { c.device.destroy_descriptor_set_layout(set_layout, None) };
            return Err(e);
        }
    };
    Ok(PreparedObjects {
        shaders: GraphicsShaders { vertex: vk::ShaderEXT::null(), geometry: vk::ShaderEXT::null(), fragment: vk::ShaderEXT::null() },
        set_layout, pipeline_layout, layout_generation: 0, push: program.push, sgpr_pc: program.sgpr_pc,
    })
}

#[derive(Clone, Copy)]
pub(in crate::gpu::native_pass::direct) struct Headers {
    pub vs: BinaryHeader,
    pub fs: Option<BinaryHeader>,
}

impl Headers {
    pub fn new(c: &runtime_vk::Ctx, program: &Program) -> Self {
        let hash = bindings_hash(program.flags, &program.bindings);
        let header = |stage, next: StageFlags, spirv_hash| BinaryHeader {
            stage: StageFlags::as_raw(stage),
            next_stage: next.as_raw(),
            spirv_hash,
            bindings_hash: hash,
            subgroup_size: if c.wants_subgroup32(stage) { 32 } else { 0 },
        };
        let ps = program.ps.as_ref();
        let next = if ps.is_some() { StageFlags::FRAGMENT } else { StageFlags::empty() };
        Self {
            vs: header(StageFlags::VERTEX, next, program.vs.spirv_hash),
            fs: ps.map(|p| header(StageFlags::FRAGMENT, StageFlags::empty(), p.spirv_hash)),
        }
    }
}

fn create_objects<'a>(
    c: &'a runtime_vk::Ctx, d: &'a Device, program: &Program, headers: Headers,
    code_type: vk::ShaderCodeTypeEXT, vs: &[u8], fs: Option<&[u8]>,
) -> Result<(Objects<'a>, u128), (vk::Result, u128)> {
    let prepared = create_layout(c, program).map_err(|error| (error, 0))?;
    let mut objects = Objects { ctx: c, direct: d, prepared };
    let set_layout = objects.prepared.set_layout;
    let interface = Interface {
        set_layouts: std::slice::from_ref(&set_layout),
        push_ranges: ranges(program.sgpr_pc),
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
struct Block([u8; 16]);

struct Aligned {
    blocks: Vec<Block>,
    len: usize,
}

impl Aligned {
    fn new(len: usize) -> Self {
        Self { blocks: vec![Block([0; 16]); len.div_ceil(16)], len }
    }

    fn from_bytes(bytes: &[u8]) -> Self {
        let mut buffer = Self::new(bytes.len());
        buffer.bytes_mut().copy_from_slice(bytes);
        buffer
    }

    fn bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.blocks.as_ptr().cast(), self.len) }
    }

    fn bytes_mut(&mut self) -> &mut [u8] {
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
}

pub(super) struct CheckedSources {
    pub hashes_match: bool,
    pub sources: Result<Sources, &'static str>,
}

impl Sources {
    pub(super) fn check(program: &Program) -> Result<CheckedSources, String> {
        let start = Instant::now();
        let translate = |p: &super::StageRecord| shaders::translate_code_unkept(&p.code, p.code_hash, p.key_spec()?);
        let vs = translate(&program.vs)?;
        let fs = program.ps.as_ref().map(translate).transpose()?;
        let (flags, sgpr_pc, bindings) = exec::draw::a7_layout(&vs, fs.as_ref(), program.push);
        let module = |t: &shaders::Translated| exec::module_code_for_objects(&t.out.spirv).into_owned();
        let vs_words = module(&vs);
        let fs_words = fs.as_ref().map(module);
        let translate_us = start.elapsed().as_micros();
        let hashes_match = words_hash(&vs_words) == program.vs.spirv_hash
            && fs_words.as_deref().map(words_hash) == program.ps.as_ref().map(|p| p.spirv_hash);
        let sources = (|| {
            if (flags, sgpr_pc, &bindings) != (program.flags, program.sgpr_pc, &program.bindings) {
                return Err("translated layout differs from the capture");
            }
            let recipes = Recipes {
                vs: recipe::project(&vs, &program.vs, &bindings)?,
                fs: fs.as_ref().zip(program.ps.as_ref()).map(|(t, p)| recipe::project(t, p, &bindings)).transpose()?,
            };
            Ok(Self { vs: vs_words, fs: fs_words, recipes, translate_us })
        })();
        Ok(CheckedSources { hashes_match, sources })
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
            uuid: [0xab; 16], binary_version: 27,
            vendor: 1, device: 2, driver_version: 3, driver_id: 4, driver_info: "driver".into(),
            pipeline_cache_uuid: [0; 16], max_reconvergence: false, nan_preserve: false, nan_preserve_widths: 0,
        }
    }

    #[test]
    fn binary_uuid_and_version_name_the_folder() {
        let id = identity();
        assert_eq!(id.folder_name(), "abababababababababababababababab-27");
    }

    #[test]
    fn binary_buffer_has_vulkan_alignment() {
        let bytes = [3u8; 517];
        let buf = Aligned::from_bytes(&bytes);
        assert_eq!(buf.bytes(), &bytes);
        assert_eq!(buf.bytes().as_ptr() as usize % 16, 0);
    }
}
