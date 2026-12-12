//! Preparation of unlinked stage objects from final SPIR-V.

use super::device::Device;
use super::work::{self, Site};
use ash::vk;
use std::collections::HashMap;
use std::hash::{DefaultHasher, Hash, Hasher};

/// The interface shared by every active graphics stage.
pub(crate) struct Interface<'a> {
    pub set_layouts: &'a [vk::DescriptorSetLayout],
    pub push_ranges: &'a [vk::PushConstantRange],
    /// A new generation is needed if any set-layout handle is recycled.
    pub layout_generation: u64,
}

#[derive(Clone, Copy)]
pub(crate) struct Spirv<'a> {
    pub words: &'a [u32],
    pub required_subgroup_size: Option<u32>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct GraphicsShaders {
    pub vertex: vk::ShaderEXT,
    pub geometry: vk::ShaderEXT,
    pub fragment: vk::ShaderEXT,
}

#[derive(Hash, PartialEq, Eq)]
struct Key {
    digest: u64,
    stage: vk::ShaderStageFlags,
    next_stage: vk::ShaderStageFlags,
    subgroup_size: Option<u32>,
    set_layouts: Box<[vk::DescriptorSetLayout]>,
    push_ranges: Box<[(vk::ShaderStageFlags, u32, u32)]>,
    layout_generation: u64,
}

struct Cached {
    words: Box<[u32]>,
    shader: vk::ShaderEXT,
}

/// The cache lives with the Vulkan context. Objects remain live through replay
/// and GPU completion. Preparation is the only user of this cache.
#[derive(Default)]
pub(super) struct ShaderCache {
    entries: HashMap<Key, Vec<Cached>>,
    count: usize,
}

impl ShaderCache {
    unsafe fn prepare(
        &mut self,
        device: &Device,
        interface: &Interface<'_>,
        stage: vk::ShaderStageFlags,
        next_stage: vk::ShaderStageFlags,
        spirv: Spirv<'_>,
    ) -> Result<vk::ShaderEXT, vk::Result> {
        let mut hash = DefaultHasher::new();
        spirv.words.hash(&mut hash);
        let key = Key {
            digest: hash.finish(),
            stage,
            next_stage,
            subgroup_size: spirv.required_subgroup_size,
            set_layouts: interface.set_layouts.into(),
            push_ranges: interface.push_ranges.iter().map(|r| (r.stage_flags, r.offset, r.size)).collect(),
            layout_generation: interface.layout_generation,
        };
        super::counts::note_key(super::counts::key::SHADER_CACHE);
        if let Some(cached) = self.entries.get(&key).and_then(|bucket| bucket.iter().find(|e| &*e.words == spirv.words)) {
            return Ok(cached.shader);
        }
        const MAX_OBJECTS: usize = 1024;
        if self.count >= MAX_OBJECTS {
            return Err(vk::Result::ERROR_TOO_MANY_OBJECTS);
        }
        // The byte view keeps the original u32 pointer alignment and exact words.
        let bytes = unsafe { std::slice::from_raw_parts(spirv.words.as_ptr().cast::<u8>(), std::mem::size_of_val(spirv.words)) };
        let shader = unsafe { device.create_stage(interface, stage, next_stage, vk::ShaderCodeTypeEXT::SPIRV, bytes, spirv.required_subgroup_size)? };
        self.entries.entry(key).or_default().push(Cached { words: spirv.words.into(), shader });
        self.count += 1;
        Ok(shader)
    }
}

/// `VkShaderCreateInfoEXT::flags` of a stage this port creates: REQUIRE_FULL_SUBGROUPS when `full`, and for every compute stage
/// DISPATCH_BASE. VK_EXT_shader_object: DISPATCH_BASE "specifies that a shader can be used with vkCmdDispatchBase"; vkCmdDispatchBase's valid
/// usage (VUID-vkCmdDispatchBase-baseGroupX-00427): with any base group not zero "the bound compute shader object must have been created with the
/// VK_SHADER_CREATE_DISPATCH_BASE_BIT_EXT flag". A dispatch with COMPUTE_START set is launched that way (`native_frame::compute::direct_launch`),
/// so every compute object carries the flag and there is no second form of a program. The one function also decides the store's driver key
/// (`store::reuse`), so a key and the object it names cannot disagree.
pub(in crate::gpu) fn create_flags(stage: vk::ShaderStageFlags, full: bool) -> vk::ShaderCreateFlagsEXT {
    let mut flags = vk::ShaderCreateFlagsEXT::empty();
    if full {
        flags |= vk::ShaderCreateFlagsEXT::REQUIRE_FULL_SUBGROUPS;
    }
    if stage == vk::ShaderStageFlags::COMPUTE {
        flags |= vk::ShaderCreateFlagsEXT::DISPATCH_BASE;
    }
    flags
}

impl Device {
    /// Shared unlinked shader create info. The caller supplies aligned code.
    pub(super) unsafe fn create_stage(
        &self,
        interface: &Interface<'_>,
        stage: vk::ShaderStageFlags,
        next_stage: vk::ShaderStageFlags,
        code_type: vk::ShaderCodeTypeEXT,
        bytes: &[u8],
        required_subgroup_size: Option<u32>,
    ) -> Result<vk::ShaderEXT, vk::Result> {
        unsafe { self.create_stage_full(interface, stage, next_stage, code_type, bytes, required_subgroup_size, false) }
    }

    /// `create_stage` with `full`: every subgroup of the stage is launched full (REQUIRE_FULL_SUBGROUPS, needs a required
    /// subgroup size and a local size in X that is a multiple of it).
    pub(super) unsafe fn create_stage_full(
        &self,
        interface: &Interface<'_>,
        stage: vk::ShaderStageFlags,
        next_stage: vk::ShaderStageFlags,
        code_type: vk::ShaderCodeTypeEXT,
        bytes: &[u8],
        required_subgroup_size: Option<u32>,
        full: bool,
    ) -> Result<vk::ShaderEXT, vk::Result> {
        // Every shader object passes here: a module that declares what the device does not offer (`Offer::module_missing`) is not
        // handed to the driver. The named refusal is made where the translation is (`stagedecode`, the compute store); this stop is
        // for a module that came from a store another device made. Once per object creation (never per draw).
        if code_type == vk::ShaderCodeTypeEXT::SPIRV {
            if let Some(missing) = crate::gpu::offer::shader_current().and_then(|o| o.module_missing_bytes(bytes)) {
                static NOTED: std::sync::Mutex<Vec<(&str, &str)>> = std::sync::Mutex::new(Vec::new());
                if let Ok(mut noted) = NOTED.lock() {
                    if !noted.contains(&(missing.name, missing.what)) {
                        noted.push((missing.name, missing.what));
                        crate::warn!("shader object not made: {missing} (the device's report)");
                    }
                }
                return Err(vk::Result::ERROR_FEATURE_NOT_PRESENT);
            }
        }
        let mut info = vk::ShaderCreateInfoEXT::default()
            .stage(stage)
            .next_stage(next_stage)
            .code_type(code_type)
            .code(bytes)
            .name(c"main")
            .set_layouts(interface.set_layouts)
            .push_constant_ranges(interface.push_ranges);
        let flags = create_flags(stage, full);
        if !flags.is_empty() {
            info = info.flags(flags);
        }
        let mut subgroup = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default();
        if let Some(size) = required_subgroup_size {
            subgroup.required_subgroup_size = size;
            info = info.push_next(&mut subgroup);
        }
        match unsafe { work::shader_objects(&self.shaders, &[info], None, Site::Direct) } {
            Ok(shaders) => Ok(shaders[0]),
            Err((shaders, reason)) => {
                for shader in shaders.into_iter().filter(|&h| h != vk::ShaderEXT::null()) {
                    unsafe { self.shaders.destroy_shader(shader, None) };
                }
                Err(reason)
            }
        }
    }

    /// A fragment shader object from SPIR-V `words`, created against `interface` (the set layouts and push ranges of a stored program
    /// the object is to be bound next to: a second form of its pixel stage, `native_frame::forms`). Unlinked, like every stored
    /// stage object, so it binds beside the stored vertex object. `vkCreateShadersEXT` has no host synchronization requirement
    /// (its Host Synchronization block is empty), so the form worker calls it while the frame thread records.
    pub(crate) unsafe fn create_fragment_form(&self, interface: &Interface<'_>, words: &[u32], required_subgroup_size: Option<u32>) -> Result<vk::ShaderEXT, vk::Result> {
        // The byte view keeps the original u32 pointer alignment and exact words.
        let bytes = unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), std::mem::size_of_val(words)) };
        unsafe { self.create_stage(interface, vk::ShaderStageFlags::FRAGMENT, vk::ShaderStageFlags::empty(), vk::ShaderCodeTypeEXT::SPIRV, bytes, required_subgroup_size) }
    }

    /// A vertex shader object from SPIR-V `words`, created against `interface` like the stored program's own vertex object, with the same next stage (`next_stage`: the
    /// fragment stage when the program has one): a second form of its vertex stage (`native_frame::forms`, `covpa2v2`). Unlinked, so it binds beside the stored pixel object.
    /// Like `create_fragment_form`, safe to call from the form worker while the frame thread records.
    pub(crate) unsafe fn create_vertex_form(&self, interface: &Interface<'_>, words: &[u32], next_stage: vk::ShaderStageFlags, required_subgroup_size: Option<u32>) -> Result<vk::ShaderEXT, vk::Result> {
        let bytes = unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), std::mem::size_of_val(words)) };
        unsafe { self.create_stage(interface, vk::ShaderStageFlags::VERTEX, next_stage, vk::ShaderCodeTypeEXT::SPIRV, bytes, required_subgroup_size) }
    }

    /// Destroys a shader object `create_fragment_form` or `create_vertex_form` made (at teardown of the service that holds it).
    pub(crate) unsafe fn destroy_form(&self, shader: vk::ShaderEXT) {
        unsafe { self.shaders.destroy_shader(shader, None) };
    }

    /// Whether the device offers the geometry stage (`Capabilities::geometry_shader`, the device's own report): a rect-list form needs it.
    pub(crate) fn offers_geometry(&self) -> bool {
        self.capabilities.geometry_shader
    }

    /// The two stage objects of a rect-list form (`native_frame::forms`): a vertex object made again from the stored program's module with the
    /// geometry stage as its next stage (VK_EXT_shader_object: `nextStage` names the stages that may be bound after it), and the geometry object
    /// (`rdna::translate::gs::rect_list_gs`) whose next stage is the fragment stage when the draw has one. Both are unlinked against the stored
    /// program's `interface`, like every stored stage object, and `vkCreateShadersEXT` needs no host synchronization, so the form worker calls it
    /// while the frame thread records. A device without the geometry stage is refused (`ERROR_FEATURE_NOT_PRESENT`, named by the caller).
    pub(crate) unsafe fn create_rect_form(
        &self, interface: &Interface<'_>, vertex: &[u32], vertex_subgroup: Option<u32>, geometry: &[u32], pixel: bool,
    ) -> Result<(vk::ShaderEXT, vk::ShaderEXT), vk::Result> {
        use vk::ShaderStageFlags as Stage;
        if !self.capabilities.geometry_shader {
            return Err(vk::Result::ERROR_FEATURE_NOT_PRESENT);
        }
        // The byte view keeps the original u32 pointer alignment and exact words.
        let bytes = |words: &[u32]| unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), std::mem::size_of_val(words)) };
        let v = unsafe { self.create_stage(interface, Stage::VERTEX, Stage::GEOMETRY, vk::ShaderCodeTypeEXT::SPIRV, bytes(vertex), vertex_subgroup) }?;
        let after = if pixel { Stage::FRAGMENT } else { Stage::empty() };
        match unsafe { self.create_stage(interface, Stage::GEOMETRY, after, vk::ShaderCodeTypeEXT::SPIRV, bytes(geometry), None) } {
            Ok(g) => Ok((v, g)),
            Err(e) => {
                unsafe { self.shaders.destroy_shader(v, None) };
                Err(e)
            }
        }
    }

    /// The stage objects of a depth or stencil copy form (`native_frame::forms_copy`, covdbs4): the program's vertex stage made again, the rect geometry stage when
    /// the draw is a rect list, and the plane-fetch fragment stage, all created against the one `interface` (the program's set 0 and the plane's set 1 with the
    /// program's push ranges), so that every bound object is "identically defined" in its set layouts and push ranges (VUID-vkCmdDraw-None-08878 and 08879).
    /// Unlinked like every stored stage object; `vkCreateShadersEXT` needs no host synchronization, so the form worker calls it while the frame thread records.
    /// A device without the geometry stage is refused when `geometry` is given (`ERROR_FEATURE_NOT_PRESENT`, named by the caller). On a failure nothing is left made.
    pub(crate) unsafe fn create_copy_form(
        &self, interface: &Interface<'_>, vertex: &[u32], vertex_subgroup: Option<u32>, geometry: Option<&[u32]>, fragment: &[u32],
    ) -> Result<(vk::ShaderEXT, Option<vk::ShaderEXT>, vk::ShaderEXT), vk::Result> {
        use vk::ShaderStageFlags as Stage;
        if geometry.is_some() && !self.capabilities.geometry_shader {
            return Err(vk::Result::ERROR_FEATURE_NOT_PRESENT);
        }
        let bytes = |words: &[u32]| unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), std::mem::size_of_val(words)) };
        let after_vertex = if geometry.is_some() { Stage::GEOMETRY } else { Stage::FRAGMENT };
        let v = unsafe { self.create_stage(interface, Stage::VERTEX, after_vertex, vk::ShaderCodeTypeEXT::SPIRV, bytes(vertex), vertex_subgroup) }?;
        let g = match geometry {
            Some(words) => match unsafe { self.create_stage(interface, Stage::GEOMETRY, Stage::FRAGMENT, vk::ShaderCodeTypeEXT::SPIRV, bytes(words), None) } {
                Ok(g) => Some(g),
                Err(e) => {
                    unsafe { self.shaders.destroy_shader(v, None) };
                    return Err(e);
                }
            },
            None => None,
        };
        match unsafe { self.create_stage(interface, Stage::FRAGMENT, Stage::empty(), vk::ShaderCodeTypeEXT::SPIRV, bytes(fragment), None) } {
            Ok(f) => Ok((v, g, f)),
            Err(e) => {
                unsafe { self.shaders.destroy_shader(v, None) };
                if let Some(g) = g {
                    unsafe { self.shaders.destroy_shader(g, None) };
                }
                Err(e)
            }
        }
    }

    /// Prepare stages before entering a timed window. The caller supplies the
    /// final module words, live layouts and the same subgroup request used for
    /// the corresponding stage. These inputs must be valid for this device.
    pub(crate) unsafe fn prepare_graphics(
        &self,
        interface: &Interface<'_>,
        vertex: Spirv<'_>,
        geometry: Option<Spirv<'_>>,
        fragment: Option<Spirv<'_>>,
    ) -> Result<GraphicsShaders, vk::Result> {
        use vk::ShaderStageFlags as Stage;

        if let Some(cached) = self.store.as_ref().and_then(|store| store.cached(interface, vertex, geometry, fragment)) {
            return cached;
        }
        if geometry.is_some() && !self.capabilities.geometry_shader {
            return Err(vk::Result::ERROR_FEATURE_NOT_PRESENT);
        }
        let pixel_stage = if fragment.is_some() { Stage::FRAGMENT } else { Stage::empty() };
        let after_vertex = if geometry.is_some() { Stage::GEOMETRY } else { pixel_stage };
        let mut cache = self.cache.lock();
        let vertex = unsafe { cache.prepare(self, interface, Stage::VERTEX, after_vertex, vertex)? };
        let geometry = match geometry {
            Some(code) => unsafe { cache.prepare(self, interface, Stage::GEOMETRY, pixel_stage, code)? },
            None => vk::ShaderEXT::null(),
        };
        let fragment = match fragment {
            Some(code) => unsafe { cache.prepare(self, interface, Stage::FRAGMENT, Stage::empty(), code)? },
            None => vk::ShaderEXT::null(),
        };
        Ok(GraphicsShaders { vertex, geometry, fragment })
    }
}
