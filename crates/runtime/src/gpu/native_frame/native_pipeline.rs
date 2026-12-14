//! Conventional Vulkan pipelines built from the same validated SPIR-V used
//! by shader objects. The prepared interface and the draw state remain inputs.

use super::{
    hostlife::{vk_lost, vk_lost_pair},
    resource::{DeviceProfile, StoreIdentity},
};
use crate::gpu::spirv_code;
use ash::vk;

pub(crate) struct StageCode<'a> {
    pub identity: StoreIdentity,
    pub words: &'a [u32],
}

struct Module<'a>(&'a ash::Device, vk::ShaderModule);

impl Drop for Module<'_> {
    fn drop(&mut self) {
        unsafe { self.0.destroy_shader_module(self.1, None) };
    }
}

fn module<'a>(
    device: &'a ash::Device,
    profile: &DeviceProfile,
    code: &StageCode<'_>,
) -> Result<Module<'a>, &'static str> {
    profile.require_store(&code.identity)?;
    if let Some(missing) = profile.offer.module_missing(code.words) {
        return Err(missing.name);
    }
    spirv_code::float_check(code.words)?;
    let info = vk::ShaderModuleCreateInfo::default().code(code.words);
    let handle = unsafe {
        device
            .create_shader_module(&info, None)
            .map_err(vk_lost("vkCreateShaderModule"))
    }
    .map_err(|_| "native_pipeline_shader_module_failed")?;
    Ok(Module(device, handle))
}

fn created(
    device: &ash::Device,
    result: Result<Vec<vk::Pipeline>, (Vec<vk::Pipeline>, vk::Result)>,
) -> Result<vk::Pipeline, &'static str> {
    let handles = match result {
        Ok(handles) if handles.len() == 1 && handles[0] != vk::Pipeline::null() => {
            return Ok(handles[0]);
        }
        Ok(handles) | Err((handles, _)) => handles,
    };
    for handle in handles
        .into_iter()
        .filter(|handle| *handle != vk::Pipeline::null())
    {
        unsafe { device.destroy_pipeline(handle, None) };
    }
    Err("native_pipeline_unavailable")
}

/// Prepare one compute pipeline. The create info supplies the exact layout,
/// entry point, specialization and subgroup state. The caller owns the pipeline.
///
/// # Safety
/// All handles and pointers in `info` and `cache` must be valid for `device`.
/// The profile belongs to this device and code matches the prepared interface.
pub(crate) unsafe fn compute(
    device: &ash::Device,
    profile: &DeviceProfile,
    cache: vk::PipelineCache,
    info: vk::ComputePipelineCreateInfo<'_>,
    code: StageCode<'_>,
) -> Result<vk::Pipeline, &'static str> {
    if info.stage.stage != vk::ShaderStageFlags::COMPUTE
        || info.layout == vk::PipelineLayout::null()
    {
        return Err("native_pipeline_interface_invalid");
    }
    let module = module(device, profile, &code)?;
    let stage = info.stage.module(module.1);
    created(device, unsafe {
        device
            .create_compute_pipelines(cache, &[info.stage(stage)], None)
            .map_err(vk_lost_pair("vkCreateComputePipelines"))
    })
}

/// Prepare a graphics pipeline for the draw's declared framebuffer and fixed
/// state. Each stage keeps its specialization and required subgroup chain.
/// The caller owns the pipeline and caches it by the complete draw state.
///
/// # Safety
/// All handles and pointers in `info`, `stages` and `cache` must be valid for
/// `device`. The profile belongs to this device and code matches the interface.
pub(crate) unsafe fn graphics(
    device: &ash::Device,
    profile: &DeviceProfile,
    cache: vk::PipelineCache,
    info: vk::GraphicsPipelineCreateInfo<'_>,
    stages: &[vk::PipelineShaderStageCreateInfo<'_>],
    codes: &[StageCode<'_>],
) -> Result<vk::Pipeline, &'static str> {
    if stages.is_empty() || stages.len() != codes.len() || info.layout == vk::PipelineLayout::null()
    {
        return Err("native_pipeline_interface_invalid");
    }
    let modules = codes
        .iter()
        .map(|code| module(device, profile, code))
        .collect::<Result<Vec<_>, _>>()?;
    let stages: Vec<_> = stages
        .iter()
        .zip(&modules)
        .map(|(stage, module)| stage.module(module.1))
        .collect();
    created(device, unsafe {
        device
            .create_graphics_pipelines(cache, &[info.stages(&stages)], None)
            .map_err(vk_lost_pair("vkCreateGraphicsPipelines"))
    })
}
