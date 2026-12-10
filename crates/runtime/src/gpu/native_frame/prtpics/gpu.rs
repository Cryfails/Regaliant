//! The device decodes both images through their Vulkan image formats. The reference image contains
//! only bytes read from a save. The engine's own image is fetched directly, including dense PRT holes.
use super::{Format, SampleKind};
use crate::gpu::native_frame::hostlife::{vk_lost, vk_lost_pair};
use crate::gpu::native_frame::issue::barrier::{VkRecorder, layout_of};
use crate::gpu::native_frame::issue::seam::{Recorder, Use};
use crate::gpu::vk::ctx;
use ash::vk;
use std::collections::BTreeMap;

const LOCAL: u32 = 8;

#[derive(Clone, Copy)]
pub(super) struct Source {
    pub image: vk::Image,
    pub format: vk::Format,
    pub aspects: vk::ImageAspectFlags,
    pub aspect: vk::ImageAspectFlags,
    pub volume: bool,
    pub mip: u32,
    pub first: u32,
}

#[derive(Default)]
pub(super) struct Decoder {
    pipelines: BTreeMap<(SampleKind, bool), Pipeline>,
}

impl Decoder {
    /// A pair of full-resolution batches, ready for host access after one fence. A view of a
    /// 3D image keeps all its slices. A 2D-array view begins at the first layer of the batch.
    pub fn read(
        &mut self,
        rec: &mut VkRecorder,
        source: Source,
        format: Format,
        size: [u32; 3],
        reference: Option<&[u8]>,
    ) -> Result<(Vec<[f32; 4]>, Option<Vec<[f32; 4]>>), String> {
        let [w, h, count] = size;
        let device = &ctx().device;
        let native_view = View::new(source, count)?;
        let reference = reference
            .map(|raw| Reference::new(format.reference, size, raw))
            .transpose()?;
        let reference_view = reference
            .as_ref()
            .map(|r| View::new(r.source(), count))
            .transpose()?;
        let pixel_bytes = u64::from(w) * u64::from(h) * u64::from(count) * 16;
        if pixel_bytes == 0 || pixel_bytes > u64::from(ctx().limits.max_storage_buffer_range) {
            return Err("prt_picture_storage_range_unserved".into());
        }
        let native_bytes = Buffer::new(pixel_bytes, vk::BufferUsageFlags::STORAGE_BUFFER)?;
        let reference_bytes = reference
            .as_ref()
            .map(|_| Buffer::new(pixel_bytes, vk::BufferUsageFlags::STORAGE_BUFFER))
            .transpose()?;
        for mode in [(format.kind, source.volume), (format.kind, false)] {
            if !self.pipelines.contains_key(&mode) {
                self.pipelines.insert(mode, Pipeline::new(mode.0, mode.1)?);
            }
        }
        let native_pipeline = &self.pipelines[&(format.kind, source.volume)];
        let reference_pipeline = &self.pipelines[&(format.kind, false)];
        let pool = Sets::new()?;
        let native_layout = layout_of(Use::Read, source.aspects);
        let native_set = pool.bind(native_pipeline, &native_view, native_layout, &native_bytes)?;
        let old_set = match (&reference_view, &reference_bytes) {
            (Some(view), Some(buffer)) => Some(pool.bind(
                reference_pipeline,
                view,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                buffer,
            )?),
            _ => None,
        };
        // Vulkan, Image Operations: "For a texel fetch operation, a single texel at the
        // integer coordinates is returned." No filtering or sampler state is injected.
        rec.image_use(source.image, source.aspects, Use::Read);
        let cmd = rec.cmd();
        unsafe {
            if let Some(r) = &reference {
                r.upload(cmd, size);
            }
            native_pipeline.record(
                cmd,
                native_set,
                [w, h, if source.volume { source.first } else { 0 }],
                count,
            );
            if let Some(set) = old_set {
                reference_pipeline.record(cmd, set, [w, h, 0], count);
            }
            // Vulkan, Synchronization Examples, "CPU read back of data written by a compute shader":
            // "host coherent" memory needs the device-to-host memory dependency and a fence wait.
            let host = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                .dst_access_mask(vk::AccessFlags2::HOST_READ)];
            device
                .cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&host));
        }
        if let Err(reason) = rec.submit_wait() {
            // A fence timeout does not grant permission to destroy the objects in
            // the submission. Use the same idle path as the replay recorder's drop.
            ctx().wait_idle();
            return Err(reason.into());
        }
        Ok((
            native_bytes.pixels(),
            reference_bytes.as_ref().map(Buffer::pixels),
        ))
    }
}

/// One host-coherent upload or readback buffer.
struct Buffer {
    handle: vk::Buffer,
    memory: vk::DeviceMemory,
    ptr: *mut u8,
    bytes: u64,
}

impl Buffer {
    fn new(bytes: u64, usage: vk::BufferUsageFlags) -> Result<Self, String> {
        let (handle, memory, ptr) = ctx().host_buffer(bytes, usage)?;
        Ok(Self {
            handle,
            memory,
            ptr,
            bytes,
        })
    }

    fn pixels(&self) -> Vec<[f32; 4]> {
        unsafe {
            std::slice::from_raw_parts(self.ptr.cast::<[f32; 4]>(), self.bytes as usize / 16)
                .to_vec()
        }
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        unsafe {
            let device = &ctx().device;
            device.unmap_memory(self.memory);
            device.destroy_buffer(self.handle, None);
            device.free_memory(self.memory, None);
        }
    }
}

struct View(vk::ImageView);

impl View {
    fn new(source: Source, count: u32) -> Result<Self, String> {
        let range = vk::ImageSubresourceRange::default()
            .aspect_mask(source.aspect)
            .base_mip_level(source.mip)
            .level_count(1)
            .base_array_layer(if source.volume { 0 } else { source.first })
            .layer_count(if source.volume { 1 } else { count });
        let info = vk::ImageViewCreateInfo::default()
            .image(source.image)
            .format(source.format)
            .view_type(if source.volume {
                vk::ImageViewType::TYPE_3D
            } else {
                vk::ImageViewType::TYPE_2D_ARRAY
            })
            .subresource_range(range);
        unsafe {
            ctx()
                .device
                .create_image_view(&info, None)
                .map(Self)
                .map_err(vk_lost("vkCreateImageView"))
                .map_err(|e| format!("prt_picture_vulkan: vkCreateImageView: {e:?}"))
        }
    }
}

impl Drop for View {
    fn drop(&mut self) {
        unsafe { ctx().device.destroy_image_view(self.0, None) };
    }
}

struct Reference {
    image: vk::Image,
    memory: vk::DeviceMemory,
    format: vk::Format,
    buffer: Buffer,
}

impl Reference {
    fn new(format: vk::Format, size: [u32; 3], raw: &[u8]) -> Result<Self, String> {
        let [w, h, count] = size;
        let c = ctx();
        let usage = vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST;
        // Vulkan, VkImageCreateInfo: "The format, imageType, tiling, usage, and flags
        // parameters must be supported as reported by vkGetPhysicalDeviceImageFormatProperties."
        let offer = unsafe {
            c.instance
                .get_physical_device_image_format_properties(
                    c.pdev,
                    format,
                    vk::ImageType::TYPE_2D,
                    vk::ImageTiling::OPTIMAL,
                    usage,
                    vk::ImageCreateFlags::empty(),
                )
                .map_err(vk_lost("vkGetPhysicalDeviceImageFormatProperties"))
        }
        .map_err(|e| {
            format!("prt_picture_vulkan: vkGetPhysicalDeviceImageFormatProperties: {e:?}")
        })?;
        if count > offer.max_array_layers
            || w > offer.max_extent.width
            || h > offer.max_extent.height
        {
            return Err("prt_picture_reference_extent_unserved".into());
        }
        let buffer = Buffer::new(raw.len() as u64, vk::BufferUsageFlags::TRANSFER_SRC)?;
        unsafe { std::ptr::copy_nonoverlapping(raw.as_ptr(), buffer.ptr, raw.len()) };
        let info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D {
                width: w,
                height: h,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(count)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage);
        let image = unsafe {
            c.device
                .create_image(&info, None)
                .map_err(vk_lost("vkCreateImage"))
                .map_err(|e| format!("prt_picture_vulkan: vkCreateImage: {e:?}"))?
        };
        let mut reference = Self {
            image,
            memory: vk::DeviceMemory::null(),
            format,
            buffer,
        };
        let req = unsafe { c.device.get_image_memory_requirements(image) };
        reference.memory = c.alloc(req, vk::MemoryPropertyFlags::DEVICE_LOCAL)?;
        unsafe {
            c.device
                .bind_image_memory(image, reference.memory, 0)
                .map_err(vk_lost("vkBindImageMemory"))
                .map_err(|e| format!("prt_picture_vulkan: vkBindImageMemory: {e:?}"))?
        };
        Ok(reference)
    }

    fn source(&self) -> Source {
        let color = vk::ImageAspectFlags::COLOR;
        Source {
            image: self.image,
            format: self.format,
            aspects: color,
            aspect: color,
            volume: false,
            mip: 0,
            first: 0,
        }
    }

    /// Copies the packed reference slices and makes the transfer writes visible to the fetch.
    unsafe fn upload(&self, cmd: vk::CommandBuffer, size: [u32; 3]) {
        let [w, h, count] = size;
        let color = vk::ImageAspectFlags::COLOR;
        let range = vk::ImageSubresourceRange::default()
            .aspect_mask(color)
            .level_count(1)
            .layer_count(count);
        let barrier = vk::ImageMemoryBarrier2::default()
            .image(self.image)
            .subresource_range(range)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED);
        let to_copy = [barrier
            .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .dst_stage_mask(vk::PipelineStageFlags2::TRANSFER)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)];
        let copy = [vk::BufferImageCopy::default()
            .image_subresource(
                vk::ImageSubresourceLayers::default()
                    .aspect_mask(color)
                    .layer_count(count),
            )
            .image_extent(vk::Extent3D {
                width: w,
                height: h,
                depth: 1,
            })];
        let to_shader = [barrier
            .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
            .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ)];
        let device = &ctx().device;
        unsafe {
            device.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().image_memory_barriers(&to_copy),
            );
            device.cmd_copy_buffer_to_image(
                cmd,
                self.buffer.handle,
                self.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &copy,
            );
            device.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().image_memory_barriers(&to_shader),
            );
        }
    }
}

impl Drop for Reference {
    fn drop(&mut self) {
        unsafe {
            let device = &ctx().device;
            device.destroy_image(self.image, None);
            device.free_memory(self.memory, None);
        }
    }
}

struct Sets(vk::DescriptorPool);

impl Sets {
    fn new() -> Result<Self, String> {
        let bindings = [
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::SAMPLED_IMAGE,
                descriptor_count: 2,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_BUFFER,
                descriptor_count: 2,
            },
        ];
        let info = vk::DescriptorPoolCreateInfo::default()
            .pool_sizes(&bindings)
            .max_sets(2);
        unsafe {
            ctx()
                .device
                .create_descriptor_pool(&info, None)
                .map(Self)
                .map_err(vk_lost("vkCreateDescriptorPool"))
                .map_err(|e| format!("prt_picture_vulkan: vkCreateDescriptorPool: {e:?}"))
        }
    }

    fn bind(
        &self,
        pipeline: &Pipeline,
        view: &View,
        layout: vk::ImageLayout,
        buffer: &Buffer,
    ) -> Result<vk::DescriptorSet, String> {
        let device = &ctx().device;
        let layouts = [pipeline.set];
        let info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(self.0)
            .set_layouts(&layouts);
        let set = unsafe {
            device
                .allocate_descriptor_sets(&info)
                .map_err(vk_lost("vkAllocateDescriptorSets"))
                .map_err(|e| format!("prt_picture_vulkan: vkAllocateDescriptorSets: {e:?}"))?[0]
        };
        let image = [vk::DescriptorImageInfo::default()
            .image_view(view.0)
            .image_layout(layout)];
        let output = [vk::DescriptorBufferInfo::default()
            .buffer(buffer.handle)
            .range(buffer.bytes)];
        let write = [
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .image_info(&image),
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&output),
        ];
        unsafe { device.update_descriptor_sets(&write, &[]) };
        Ok(set)
    }
}

impl Drop for Sets {
    fn drop(&mut self) {
        unsafe { ctx().device.destroy_descriptor_pool(self.0, None) };
    }
}

#[derive(Default)]
struct Pipeline {
    set: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    shader: vk::Pipeline,
}

impl Pipeline {
    fn new(kind: SampleKind, volume: bool) -> Result<Self, String> {
        let stage = vk::ShaderStageFlags::COMPUTE;
        let bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_count(1)
                .stage_flags(stage)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_count(1)
                .stage_flags(stage)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER),
        ];
        let constants = [vk::PushConstantRange::default().stage_flags(stage).size(12)];
        let code = shader(kind, volume).map_err(|e| format!("prt_picture_shader: {e:?}"))?;
        let device = &ctx().device;
        let mut pipe = Self::default();
        unsafe {
            pipe.set = device
                .create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                    None,
                )
                .map_err(vk_lost("vkCreateDescriptorSetLayout"))
                .map_err(|e| format!("prt_picture_vulkan: vkCreateDescriptorSetLayout: {e:?}"))?;
            pipe.layout = device
                .create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default()
                        .set_layouts(&[pipe.set])
                        .push_constant_ranges(&constants),
                    None,
                )
                .map_err(vk_lost("vkCreatePipelineLayout"))
                .map_err(|e| format!("prt_picture_vulkan: vkCreatePipelineLayout: {e:?}"))?;
            let module = device
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None)
                .map_err(vk_lost("vkCreateShaderModule"))
                .map_err(|e| format!("prt_picture_vulkan: vkCreateShaderModule: {e:?}"))?;
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(stage)
                .module(module)
                .name(c"main");
            let info = vk::ComputePipelineCreateInfo::default()
                .layout(pipe.layout)
                .stage(stage);
            let made = device
                .create_compute_pipelines(vk::PipelineCache::null(), &[info], None)
                .map_err(vk_lost_pair("vkCreateComputePipelines"));
            device.destroy_shader_module(module, None);
            match made {
                Ok(pipelines) => pipe.shader = pipelines[0],
                Err((pipelines, result)) => {
                    for pipeline in pipelines {
                        device.destroy_pipeline(pipeline, None);
                    }
                    return Err(format!(
                        "prt_picture_vulkan: vkCreateComputePipelines: {result:?}"
                    ));
                }
            }
        }
        Ok(pipe)
    }

    unsafe fn record(
        &self,
        cmd: vk::CommandBuffer,
        set: vk::DescriptorSet,
        constants: [u32; 3],
        count: u32,
    ) {
        let bytes = unsafe { std::slice::from_raw_parts(constants.as_ptr().cast::<u8>(), 12) };
        let device = &ctx().device;
        unsafe {
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.shader);
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.layout,
                0,
                &[set],
                &[],
            );
            device.cmd_push_constants(cmd, self.layout, vk::ShaderStageFlags::COMPUTE, 0, bytes);
            device.cmd_dispatch(
                cmd,
                constants[0].div_ceil(LOCAL),
                constants[1].div_ceil(LOCAL),
                count,
            );
        }
    }
}

impl Drop for Pipeline {
    fn drop(&mut self) {
        unsafe {
            let device = &ctx().device;
            device.destroy_pipeline(self.shader, None);
            device.destroy_pipeline_layout(self.layout, None);
            device.destroy_descriptor_set_layout(self.set, None);
        }
    }
}

fn shader(kind: SampleKind, volume: bool) -> Result<Vec<u32>, rspirv::dr::Error> {
    use rspirv::binary::Assemble;
    use rspirv::dr::{Builder, Operand as O};
    use rspirv::spirv::*;
    let mut b = Builder::new();
    b.set_version(1, 3);
    b.capability(Capability::Shader);
    b.memory_model(AddressingModel::Logical, MemoryModel::GLSL450);
    let void = b.type_void();
    let boolean = b.type_bool();
    let uint = b.type_int(32, 0);
    let sint = b.type_int(32, 1);
    let float = b.type_float(32, None);
    let v3u = b.type_vector(uint, 3);
    let v3i = b.type_vector(sint, 3);
    let v4f = b.type_vector(float, 4);
    let scalar = match kind {
        SampleKind::Float => float,
        SampleKind::Uint => uint,
        SampleKind::Sint => sint,
    };
    let sampled = if scalar == float {
        v4f
    } else {
        b.type_vector(scalar, 4)
    };
    let image = b.type_image(
        scalar,
        if volume { Dim::Dim3D } else { Dim::Dim2D },
        0,
        u32::from(!volume),
        0,
        1,
        ImageFormat::Unknown,
        None,
    );
    let image_ptr = b.type_pointer(None, StorageClass::UniformConstant, image);
    let input_ptr = b.type_pointer(None, StorageClass::Input, v3u);
    let pixels = b.type_runtime_array(v4f);
    b.decorate(pixels, Decoration::ArrayStride, [O::LiteralBit32(16)]);
    let storage = b.type_struct([pixels]);
    b.decorate(storage, Decoration::Block, []);
    b.member_decorate(storage, 0, Decoration::Offset, [O::LiteralBit32(0)]);
    let storage_ptr = b.type_pointer(None, StorageClass::StorageBuffer, storage);
    let pixel_ptr = b.type_pointer(None, StorageClass::StorageBuffer, v4f);
    let constants = b.type_struct([uint; 3]);
    b.decorate(constants, Decoration::Block, []);
    for i in 0..3 {
        b.member_decorate(constants, i, Decoration::Offset, [O::LiteralBit32(4 * i)]);
    }
    let push_ptr = b.type_pointer(None, StorageClass::PushConstant, constants);
    let word_ptr = b.type_pointer(None, StorageClass::PushConstant, uint);
    let src = b.variable(image_ptr, None, StorageClass::UniformConstant, None);
    let dst = b.variable(storage_ptr, None, StorageClass::StorageBuffer, None);
    let push = b.variable(push_ptr, None, StorageClass::PushConstant, None);
    let gid = b.variable(input_ptr, None, StorageClass::Input, None);
    b.decorate(
        gid,
        Decoration::BuiltIn,
        [O::BuiltIn(BuiltIn::GlobalInvocationId)],
    );
    for (i, id) in [(0, src), (1, dst)] {
        b.decorate(id, Decoration::DescriptorSet, [O::LiteralBit32(0)]);
        b.decorate(id, Decoration::Binding, [O::LiteralBit32(i)]);
    }
    let [u0, u1, u2] = [0, 1, 2].map(|i| b.constant_bit32(uint, i));
    let lod = b.constant_bit32(sint, 0);
    let fty = b.type_function(void, []);
    let f = b.begin_function(void, None, FunctionControl::NONE, fty)?;
    b.begin_block(None)?;
    let g = b.load(v3u, None, gid, None, [])?;
    let x = b.composite_extract(uint, None, g, [0])?;
    let y = b.composite_extract(uint, None, g, [1])?;
    let layer = b.composite_extract(uint, None, g, [2])?;
    let wptr = b.access_chain(word_ptr, None, push, [u0])?;
    let hptr = b.access_chain(word_ptr, None, push, [u1])?;
    let first_ptr = b.access_chain(word_ptr, None, push, [u2])?;
    let w = b.load(uint, None, wptr, None, [])?;
    let h = b.load(uint, None, hptr, None, [])?;
    let first = b.load(uint, None, first_ptr, None, [])?;
    let in_x = b.u_less_than(boolean, None, x, w)?;
    let in_y = b.u_less_than(boolean, None, y, h)?;
    let inside = b.logical_and(boolean, None, in_x, in_y)?;
    let (body, end) = (b.id(), b.id());
    b.selection_merge(end, SelectionControl::NONE)?;
    b.branch_conditional(inside, body, end, [])?;
    b.begin_block(Some(body))?;
    let z = b.i_add(uint, None, layer, first)?;
    let coord_u = b.composite_construct(v3u, None, [x, y, z])?;
    let coord = b.bitcast(v3i, None, coord_u)?;
    let tex = b.load(image, None, src, None, [])?;
    let pixel = b.image_fetch(
        sampled,
        None,
        tex,
        coord,
        Some(ImageOperands::LOD),
        [O::IdRef(lod)],
    )?;
    let pixel = match kind {
        SampleKind::Float => pixel,
        SampleKind::Uint => b.convert_u_to_f(v4f, None, pixel)?,
        SampleKind::Sint => b.convert_s_to_f(v4f, None, pixel)?,
    };
    let rows = b.i_mul(uint, None, layer, h)?;
    let row = b.i_add(uint, None, rows, y)?;
    let offset = b.i_mul(uint, None, row, w)?;
    let index = b.i_add(uint, None, offset, x)?;
    let out = b.access_chain(pixel_ptr, None, dst, [u0, index])?;
    b.store(out, pixel, None, [])?;
    b.branch(end)?;
    b.begin_block(Some(end))?;
    b.ret()?;
    b.end_function()?;
    b.entry_point(ExecutionModel::GLCompute, f, "main", [gid]);
    b.execution_mode(f, ExecutionMode::LocalSize, [LOCAL, LOCAL, 1]);
    Ok(b.module().assemble())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::native_frame::issue::arena::Written;
    use std::sync::Arc;

    #[test]
    fn decode_bc1_opaque_transparent_and_resident_control_on_device() {
        let _one = crate::mem::test_state::DEVICE.lock();
        if let Err(e) = crate::gpu::vk::init() {
            eprintln!("PRT picture decode device unavailable: {e}");
            return;
        }
        let format =
            Format::of(vk::Format::BC1_RGBA_SRGB_BLOCK, vk::ImageAspectFlags::COLOR).unwrap();
        // Khronos Data Format, BC1 with alpha, Table 106: index 3 with equal
        // endpoints is transparent. Index 0 names RGB0 and is opaque.
        let red = [0, 0xf8, 0, 0, 0, 0, 0, 0];
        let opaque_black = [0; 8];
        let transparent_black = [0, 0, 0, 0, 0xff, 0xff, 0xff, 0xff];
        let size = [4, 4, 2];
        let native = [red, opaque_black].concat();
        let old = [red, transparent_black].concat();
        let source = match Reference::new(format.reference, size, &native) {
            Ok(source) => source,
            Err(e) if e.contains("ERROR_FORMAT_NOT_SUPPORTED") => {
                eprintln!("PRT picture BC1 decode device unavailable: {e}");
                return;
            }
            Err(e) => panic!("{e}"),
        };
        let mut rec = VkRecorder::new(Vec::new(), Arc::new(Written::default())).unwrap();
        rec.image_use(source.image, vk::ImageAspectFlags::COLOR, Use::TransferDst);
        let copy = [vk::BufferImageCopy::default()
            .image_subresource(
                vk::ImageSubresourceLayers::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .layer_count(2),
            )
            .image_extent(vk::Extent3D {
                width: 4,
                height: 4,
                depth: 1,
            })];
        unsafe {
            ctx().device.cmd_copy_buffer_to_image(
                rec.cmd(),
                source.buffer.handle,
                source.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &copy,
            );
        }
        let (a, b) = Decoder::default()
            .read(&mut rec, source.source(), format, size, Some(&old))
            .unwrap();
        let b = b.unwrap();
        assert_eq!(a[..16], [[1.0, 0.0, 0.0, 1.0]; 16]);
        assert_eq!(a[..16], b[..16]);
        assert_eq!(a[16..], [[0.0, 0.0, 0.0, 1.0]; 16]);
        assert_eq!(b[16..], [[0.0, 0.0, 0.0, 0.0]; 16]);
    }
}
