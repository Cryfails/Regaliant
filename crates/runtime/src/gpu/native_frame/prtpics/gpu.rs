//! The device decodes both images through their Vulkan image formats. The reference image contains
//! only bytes read from a save. The engine's own image is fetched directly, including dense PRT holes.
use super::{
    Format, SampleKind,
    region::{LOCAL, Limits, PIXEL_BYTES, Rect},
};
use crate::gpu::native_frame::hostlife::vk_lost;
use crate::gpu::native_frame::images::SharedPlacer;
use crate::gpu::native_frame::issue::barrier::{VkRecorder, layout_of};
use crate::gpu::native_frame::issue::seam::{Recorder, Use};
use crate::gpu::native_pass::direct::work::{DeviceWork, Site};
use crate::gpu::vk::ctx;
use ash::vk;
use std::collections::BTreeMap;

pub(super) fn limits(format: vk::Format) -> (Limits, u64, Option<String>) {
    let c = ctx();
    let mut buffers = vk::PhysicalDeviceMaintenance4Properties::default();
    let mut allocations = vk::PhysicalDeviceMaintenance3Properties::default();
    let mut props = vk::PhysicalDeviceProperties2::default()
        .push_next(&mut allocations)
        .push_next(&mut buffers);
    unsafe {
        c.instance
            .get_physical_device_properties2(c.pdev, &mut props)
    };
    let (reference, issue) = match reference_offer(format) {
        Ok(offer) => (Some(offer), None),
        Err(reason) => (
            None,
            Some(format!("prt_picture_saved_decode_unavailable:{reason}")),
        ),
    };
    (
        Limits {
            buffer: buffers.max_buffer_size,
            storage: c.limits.max_storage_buffer_range,
            dimension: c.limits.max_image_dimension2_d,
            groups: c.limits.max_compute_work_group_count,
            reference,
        },
        allocations.max_memory_allocation_size,
        issue,
    )
}

fn reference_offer(format: vk::Format) -> Result<vk::ImageFormatProperties, String> {
    let c = ctx();
    // Vulkan, VkImageCreateInfo: "The format, imageType, tiling, usage, and flags
    // parameters must be supported as reported by vkGetPhysicalDeviceImageFormatProperties."
    unsafe {
        c.instance
            .get_physical_device_image_format_properties(
                c.pdev,
                format,
                vk::ImageType::TYPE_2D,
                vk::ImageTiling::OPTIMAL,
                vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
                vk::ImageCreateFlags::empty(),
            )
            .map_err(vk_lost("vkGetPhysicalDeviceImageFormatProperties"))
    }
    .map_err(|e| format!("prt_picture_vulkan: vkGetPhysicalDeviceImageFormatProperties: {e:?}"))
}

#[derive(Clone, Copy)]
pub(super) struct Source {
    pub image: vk::Image,
    pub format: vk::Format,
    pub aspects: vk::ImageAspectFlags,
    pub aspect: vk::ImageAspectFlags,
    pub volume: bool,
    pub mip: u32,
    pub first: u32,
    pub samples: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Shape {
    Array,
    Volume,
    Multisampled,
}

impl Source {
    fn shape(self) -> Shape {
        if self.volume {
            Shape::Volume
        } else if self.samples > 1 {
            Shape::Multisampled
        } else {
            Shape::Array
        }
    }
}

#[derive(Default)]
pub(super) struct Decoder {
    pipelines: BTreeMap<(SampleKind, Shape), Pipeline>,
}

pub(super) struct Decoded {
    pub native: Vec<[f32; 4]>,
    pub reference: Option<Vec<[f32; 4]>>,
    pub reference_issue: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Allocation {
    Native,
    Reference,
    Staging,
}

impl Allocation {
    pub fn limit_reason(self) -> &'static str {
        match self {
            Self::Native => "prt_picture_native_readback_allocation_limit",
            Self::Reference => "prt_picture_saved_readback_allocation_limit",
            Self::Staging => "prt_picture_saved_staging_allocation_limit",
        }
    }

    fn usage(self) -> vk::BufferUsageFlags {
        match self {
            Self::Native | Self::Reference => vk::BufferUsageFlags::STORAGE_BUFFER,
            Self::Staging => vk::BufferUsageFlags::TRANSFER_SRC,
        }
    }
}

#[derive(Debug)]
pub(super) enum ReadError {
    AllocationLimit(Allocation),
    Failed(String),
}

impl ReadError {
    pub fn reason(self) -> String {
        match self {
            Self::AllocationLimit(role) => role.limit_reason().into(),
            Self::Failed(reason) => reason,
        }
    }
}

impl From<String> for ReadError {
    fn from(reason: String) -> Self {
        Self::Failed(reason)
    }
}

use super::super::fixcompc as seal;
use crate::gpu::native_frame::issue::seam::Recorder as _;

impl Decoder {
    /// A pair of texel regions, ready for host access after one fence. A view
    /// of a 3D image keeps all its slices. Array views begin at the first layer.
    #[cfg(test)]
    pub fn read<P: super::policy::Policy, F: crate::gpu::native_frame::issue::allwhy::writer_log::WriterFence>(
        &mut self,
        rec: &mut VkRecorder<P, F>,
        source: Source,
        format: Format,
        rect: Rect,
        planes: u32,
        first_sample: u32,
        reference: Option<&[u8]>,
        max_allocation: u64,
    ) -> Result<Decoded, ReadError> {
        self.read_with_fence(rec, source, format, rect, planes, first_sample, reference, max_allocation, |_, _| {})
    }

    pub(super) fn read_with_fence<P: super::policy::Policy, F: crate::gpu::native_frame::issue::allwhy::writer_log::WriterFence>(
        &mut self,
        rec: &mut VkRecorder<P, F>,
        source: Source,
        format: Format,
        rect: Rect,
        planes: u32,
        first_sample: u32,
        reference: Option<&[u8]>,
        max_allocation: u64,
        observe: impl FnOnce(Result<(), &'static str>, crate::gpu::native_frame::issue::allwhy::what_if::wifcomp::NativePredicate),
    ) -> Result<Decoded, ReadError> {
        self.read_with_fence_evaluated(rec, source, format, rect, planes, first_sample, reference,
            max_allocation, &mut seal::Trace::off(&mut ()), |result| {
                let (value, diagnostic) = crate::gpu::native_frame::issue::allwhy::what_if::wifcomp::NativePredicate::evaluate(|| result);
                observe(value, diagnostic);
            })
    }

    pub(super) fn read_with_fence_evaluated<P: super::policy::Policy, Q: seal::TracePolicy, F: crate::gpu::native_frame::issue::allwhy::writer_log::WriterFence>(
        &mut self,
        rec: &mut VkRecorder<P, F>,
        source: Source,
        format: Format,
        rect: Rect,
        planes: u32,
        first_sample: u32,
        reference: Option<&[u8]>,
        max_allocation: u64,
        trace: &mut seal::Trace<'_, Q>,
        observe: impl FnOnce(Result<(), &'static str>),
    ) -> Result<Decoded, ReadError> {
        let [w, h] = rect.size;
        let [x, y] = rect.origin;
        let count = if source.samples > 1 { 1 } else { planes };
        let device = &ctx().device;
        let pixel_bytes = u64::from(w) * u64::from(h) * u64::from(planes) * PIXEL_BYTES;
        if pixel_bytes == 0 || pixel_bytes > u64::from(ctx().limits.max_storage_buffer_range) {
            return Err(ReadError::Failed(
                "prt_picture_storage_range_unserved".into(),
            ));
        }
        // Check the actual buffers before binding memory or recording any
        // commands. A rejected region can be retried with smaller buffers.
        let native = Buffer::prepare(pixel_bytes, Allocation::Native, max_allocation)?;
        let saved = reference.map(|raw| -> Result<_, ReadError> {
            let upload = Buffer::prepare(raw.len() as u64, Allocation::Staging, max_allocation)?;
            let output = Buffer::prepare(pixel_bytes, Allocation::Reference, max_allocation)?;
            Ok((raw, upload, output))
        });
        if let Some(Err(ReadError::AllocationLimit(role))) = &saved {
            return Err(ReadError::AllocationLimit(*role));
        }
        let native_bytes = native.allocate()?;
        let native_view = View::new(source, count)?;
        let shape = source.shape();
        self.ensure_pipeline(format.kind, shape)?;
        let pool = Sets::new()?;
        let prepare = |decoder: &mut Self,
                       (raw, upload, output): (&[u8], PendingBuffer, PendingBuffer)|
         -> Result<_, ReadError> {
            let buffer = output.allocate()?;
            decoder.ensure_pipeline(format.kind, Shape::Array)?;
            let pipeline = &decoder.pipelines[&(format.kind, Shape::Array)];
            let image = Reference::new(format.reference, [w, h, planes], raw, upload.allocate()?)?;
            let view = View::new(image.source(), planes)?;
            let set = pool.bind(
                pipeline,
                &view,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                &buffer,
            )?;
            Ok((view, image, buffer, set))
        };
        let (reference, reference_issue) =
            match saved.map(|saved| saved.and_then(|saved| prepare(self, saved))) {
                Some(Ok(objects)) => (Some(objects), None),
                Some(Err(e @ ReadError::AllocationLimit(_))) => return Err(e),
                Some(Err(ReadError::Failed(reason))) => (
                    None,
                    Some(format!("prt_picture_saved_decode_unavailable:{reason}")),
                ),
                None => (None, None),
            };
        let native_pipeline = &self.pipelines[&(format.kind, shape)];
        let native_layout = layout_of(Use::Read, source.aspects);
        let native_set = pool.bind(native_pipeline, &native_view, native_layout, &native_bytes)?;
        // Vulkan, Image Operations: "For a texel fetch operation, a single texel at the
        // integer coordinates is returned." No filtering or sampler state is injected.
        rec.image_use(source.image, source.aspects, Use::Read);
        let cmd = rec.cmd();
        unsafe {
            if let Some((_, r, _, _)) = &reference {
                r.upload(cmd, [w, h, planes]);
            }
            let first = if source.volume {
                source.first
            } else {
                first_sample
            };
            native_pipeline.record(cmd, native_set, [w, h, first, x, y], planes);
            if let Some((_, _, _, set)) = &reference {
                self.pipelines[&(format.kind, Shape::Array)].record(
                    cmd,
                    *set,
                    [w, h, 0, 0, 0],
                    planes,
                );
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
        let mut evaluation = trace.entry(&seal::PICTURE_FENCE, || rec.recording());
        let fence = rec.submit_wait_evaluated(&mut evaluation);
        observe(fence);
        if let Err(reason) = fence {
            // A fence timeout does not grant permission to destroy the objects in
            // the submission. Use the same idle path as the replay recorder's drop.
            ctx().wait_idle();
            return Err(ReadError::Failed(reason.into()));
        }
        Ok(Decoded {
            native: native_bytes.pixels(),
            reference: reference.as_ref().map(|(_, _, buffer, _)| buffer.pixels()),
            reference_issue,
        })
    }

    fn ensure_pipeline(&mut self, kind: SampleKind, shape: Shape) -> Result<(), String> {
        if let std::collections::btree_map::Entry::Vacant(entry) =
            self.pipelines.entry((kind, shape))
        {
            entry.insert(Pipeline::new(kind, shape)?);
        }
        Ok(())
    }
}

/// One host-coherent upload or readback buffer.
struct Buffer {
    handle: vk::Buffer,
    memory: vk::DeviceMemory,
    ptr: *mut u8,
    bytes: u64,
}

struct PendingBuffer {
    buffer: Buffer,
    allocation_size: u64,
    ty: u32,
}

impl Buffer {
    fn prepare(
        bytes: u64,
        role: Allocation,
        max_allocation: u64,
    ) -> Result<PendingBuffer, ReadError> {
        let c = ctx();
        let device = &c.device;
        let info = vk::BufferCreateInfo::default()
            .size(bytes)
            .usage(role.usage());
        let handle = unsafe {
            device
                .create_buffer(&info, None)
                .map_err(vk_lost("vkCreateBuffer"))
        }
        .map_err(|e| format!("prt_picture_vulkan: vkCreateBuffer: {e:?}"))?;
        let buffer = Self {
            handle,
            memory: vk::DeviceMemory::null(),
            ptr: std::ptr::null_mut(),
            bytes,
        };
        let req = unsafe { device.get_buffer_memory_requirements(handle) };
        let ty = allocation_type(&c.mem_props, req, role, max_allocation)?;
        Ok(PendingBuffer {
            buffer,
            allocation_size: req.size,
            ty,
        })
    }

    fn pixels(&self) -> Vec<[f32; 4]> {
        unsafe {
            std::slice::from_raw_parts(self.ptr.cast::<[f32; 4]>(), self.bytes as usize / 16)
                .to_vec()
        }
    }
}

impl PendingBuffer {
    fn allocate(self) -> Result<Buffer, String> {
        let Self {
            mut buffer,
            allocation_size,
            ty,
        } = self;
        let device = &ctx().device;
        let handle = buffer.handle;
        // Vulkan, vkBindBufferMemory: a buffer that requires dedicated memory
        // must be named in VkMemoryDedicatedAllocateInfo. These are single-buffer
        // allocations bound at offset zero.
        let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().buffer(handle);
        let info = vk::MemoryAllocateInfo::default()
            .allocation_size(allocation_size)
            .memory_type_index(ty)
            .push_next(&mut dedicated);
        unsafe {
            buffer.memory = device
                .allocate_memory(&info, None)
                .map_err(vk_lost("vkAllocateMemory"))
                .map_err(|e| {
                    format!("prt_picture_vulkan: vkAllocateMemory({allocation_size}): {e:?}")
                })?;
            device
                .bind_buffer_memory(handle, buffer.memory, 0)
                .map_err(vk_lost("vkBindBufferMemory"))
                .map_err(|e| format!("prt_picture_vulkan: vkBindBufferMemory: {e:?}"))?;
            buffer.ptr = device
                .map_memory(buffer.memory, 0, buffer.bytes, vk::MemoryMapFlags::empty())
                .map_err(vk_lost("vkMapMemory"))
                .map_err(|e| format!("prt_picture_vulkan: vkMapMemory: {e:?}"))?
                .cast();
        }
        Ok(buffer)
    }
}

fn allocation_type(
    memory: &vk::PhysicalDeviceMemoryProperties,
    req: vk::MemoryRequirements,
    role: Allocation,
    max_allocation: u64,
) -> Result<u32, ReadError> {
    // Vulkan, VkMemoryRequirements: size is "the size, in bytes, of the memory
    // allocation required for the resource." VkPhysicalDeviceMaintenance3Properties
    // defines a maximum for a single allocation "even if there is more space
    // available in the heap."
    if req.size > max_allocation {
        return Err(ReadError::AllocationLimit(role));
    }
    let coherent = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    let mut compatible = (0..memory.memory_type_count).filter(|&i| {
        let flags = memory.memory_types[i as usize].property_flags;
        req.memory_type_bits & (1 << i) != 0
            && flags.contains(coherent)
            // vkAllocateMemory VUID-deviceCoherentMemory-02790: the device
            // does not enable this optional memory feature.
            && !flags.contains(vk::MemoryPropertyFlags::DEVICE_COHERENT_AMD)
    });
    // vkAllocateMemory VUID-pAllocateInfo-01713: allocationSize must be at
    // most memoryHeaps[memoryTypes[memoryTypeIndex].heapIndex].size.
    if let Some(ty) = compatible
        .clone()
        .filter(|&i| {
            let ty = memory.memory_types[i as usize];
            req.size <= memory.memory_heaps[ty.heap_index as usize].size
        })
        .min_by_key(|&i| {
            !memory.memory_types[i as usize]
                .property_flags
                .contains(vk::MemoryPropertyFlags::HOST_CACHED)
        })
    {
        return Ok(ty);
    }
    if compatible.next().is_some() {
        Err(ReadError::AllocationLimit(role))
    } else {
        Err(ReadError::Failed(
            "prt_picture_host_coherent_memory_unavailable".into(),
        ))
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        unsafe {
            let device = &ctx().device;
            if !self.ptr.is_null() {
                device.unmap_memory(self.memory);
            }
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
        // The view only needs SAMPLED; an image using EXTENDED_USAGE may have
        // storage or attachment usages that its sampled format does not offer.
        let mut usage = vk::ImageViewUsageCreateInfo::default().usage(vk::ImageUsageFlags::SAMPLED);
        let info = vk::ImageViewCreateInfo::default()
            .image(source.image)
            .format(source.format)
            .view_type(match source.shape() {
                Shape::Volume => vk::ImageViewType::TYPE_3D,
                Shape::Array => vk::ImageViewType::TYPE_2D_ARRAY,
                // Vulkan SPIR-V environment: ImageMSArray requires
                // shaderStorageImageMultisample. A sampled 2D view of one layer
                // fetches the same samples without requiring that storage feature.
                Shape::Multisampled => vk::ImageViewType::TYPE_2D,
            })
            .subresource_range(range)
            .push_next(&mut usage);
        unsafe {
            ctx()
                .device
                .create_image_view(&info, None)
                .map_err(vk_lost("vkCreateImageView"))
                .map(Self)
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
    placer: Option<SharedPlacer>,
    format: vk::Format,
    buffer: Buffer,
}

impl Reference {
    fn new(format: vk::Format, size: [u32; 3], raw: &[u8], buffer: Buffer) -> Result<Self, String> {
        let [w, h, count] = size;
        let c = ctx();
        let usage = vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST;
        if raw.len() as u64 != buffer.bytes {
            return Err("prt_picture_saved_staging_size_mismatch".into());
        }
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
            placer: None,
            format,
            buffer,
        };
        let placer = SharedPlacer::default();
        placer.bind_on(c, image)?;
        reference.placer = Some(placer);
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
            samples: 1,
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
        let c = ctx();
        unsafe { c.device.destroy_image(self.image, None) };
        if let Some(placer) = &self.placer {
            placer.release_on(c, self.image);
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
                .map_err(vk_lost("vkCreateDescriptorPool"))
                .map(Self)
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
    fn new(kind: SampleKind, shape: Shape) -> Result<Self, String> {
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
        let constants = [vk::PushConstantRange::default().stage_flags(stage).size(20)];
        let code = shader(kind, shape).map_err(|e| format!("prt_picture_shader: {e:?}"))?;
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
                .work_shader_module(
                    &vk::ShaderModuleCreateInfo::default().code(&code),
                    None,
                    Site::PrtPictures,
                )
                .map_err(|e| format!("prt_picture_vulkan: vkCreateShaderModule: {e:?}"))?;
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(stage)
                .module(module)
                .name(c"main");
            let info = vk::ComputePipelineCreateInfo::default()
                .layout(pipe.layout)
                .stage(stage);
            let made = device.work_compute_pipelines(
                vk::PipelineCache::null(),
                &[info],
                None,
                Site::PrtPictures,
            );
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
        constants: [u32; 5],
        count: u32,
    ) {
        let bytes = unsafe {
            std::slice::from_raw_parts(
                constants.as_ptr().cast::<u8>(),
                std::mem::size_of_val(&constants),
            )
        };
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

fn shader(kind: SampleKind, shape: Shape) -> Result<Vec<u32>, rspirv::dr::Error> {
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
        if shape == Shape::Volume {
            Dim::Dim3D
        } else {
            Dim::Dim2D
        },
        0,
        u32::from(shape == Shape::Array),
        u32::from(shape == Shape::Multisampled),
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
    let constants = b.type_struct([uint; 5]);
    b.decorate(constants, Decoration::Block, []);
    for i in 0..5 {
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
    let [u0, u1, u2, u3, u4] = [0, 1, 2, 3, 4].map(|i| b.constant_bit32(uint, i));
    let lod = b.constant_bit32(sint, 0);
    let fty = b.type_function(void, []);
    let f = b.begin_function(void, None, FunctionControl::NONE, fty)?;
    b.begin_block(None)?;
    let g = b.load(v3u, None, gid, None, [])?;
    let x = b.composite_extract(uint, None, g, [0])?;
    let y = b.composite_extract(uint, None, g, [1])?;
    let plane = b.composite_extract(uint, None, g, [2])?;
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
    // Vulkan Sampling, Integer Sampling Coordinates: "n: Index of the sample
    // within the texel." The index comes from the SPIR-V Sample image operand.
    // For a multisampled layer, Z enumerates its samples in one dispatch.
    let xptr = b.access_chain(word_ptr, None, push, [u3])?;
    let yptr = b.access_chain(word_ptr, None, push, [u4])?;
    let ox = b.load(uint, None, xptr, None, [])?;
    let oy = b.load(uint, None, yptr, None, [])?;
    let tx = b.i_add(uint, None, x, ox)?;
    let ty = b.i_add(uint, None, y, oy)?;
    let z = b.i_add(uint, None, plane, first)?;
    let (coord, operand, index) = if shape == Shape::Multisampled {
        let v2u = b.type_vector(uint, 2);
        let v2i = b.type_vector(sint, 2);
        let coord = b.composite_construct(v2u, None, [tx, ty])?;
        (b.bitcast(v2i, None, coord)?, ImageOperands::SAMPLE, z)
    } else {
        let coord = b.composite_construct(v3u, None, [tx, ty, z])?;
        (b.bitcast(v3i, None, coord)?, ImageOperands::LOD, lod)
    };
    let tex = b.load(image, None, src, None, [])?;
    let pixel = b.image_fetch(sampled, None, tex, coord, Some(operand), [O::IdRef(index)])?;
    let pixel = match kind {
        SampleKind::Float => pixel,
        SampleKind::Uint => b.convert_u_to_f(v4f, None, pixel)?,
        SampleKind::Sint => b.convert_s_to_f(v4f, None, pixel)?,
    };
    let rows = b.i_mul(uint, None, plane, h)?;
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
pub(in crate::gpu::native_frame) use tests::{picture_fence_sealed, picture_fence_witness};

#[cfg(test)]
mod tests {
    use super::super::{
        Block,
        region::{Plan, ReadbackRegion},
    };
    use super::*;
    use crate::gpu::native_frame::issue::arena::Written;
    use std::sync::Arc;

    fn upload_reference(
        format: vk::Format,
        size: [u32; 3],
        raw: &[u8],
        max_allocation: u64,
    ) -> Reference {
        let staging = Buffer::prepare(raw.len() as u64, Allocation::Staging, max_allocation)
            .unwrap()
            .allocate()
            .unwrap();
        Reference::new(format, size, raw, staging).unwrap()
    }

    pub(in crate::gpu::native_frame) fn picture_fence_witness(
        fail: bool,
        observe: impl FnOnce(Result<(), &'static str>, crate::gpu::native_frame::issue::allwhy::what_if::wifcomp::NativePredicate),
    ) -> Result<(), String> {
        picture_fence_sealed(fail, &mut seal::Trace::off(&mut ()), |result| {
            let (value, diagnostic) = crate::gpu::native_frame::issue::allwhy::what_if::wifcomp::NativePredicate::evaluate(|| result);
            observe(value, diagnostic);
        })
    }

    pub(in crate::gpu::native_frame) fn picture_fence_sealed<Q: seal::TracePolicy>(
        fail: bool,
        trace: &mut seal::Trace<'_, Q>,
        observe: impl FnOnce(Result<(), &'static str>),
    ) -> Result<(), String> {
        let format = Format::of(vk::Format::R8G8B8A8_UNORM, vk::ImageAspectFlags::COLOR).unwrap();
        let (_, max_allocation, issue) = limits(format.reference);
        assert_eq!(issue, None);
        let raw = [3, 5, 7, 255];
        let source = upload_reference(format.reference, [1, 1, 1], &raw, max_allocation);
        let mut recorder = VkRecorder::new(Vec::new(), Arc::new(Written::default())).unwrap();
        recorder.image_use(source.image, vk::ImageAspectFlags::COLOR, Use::TransferDst);
        let copy = [vk::BufferImageCopy::default()
            .image_subresource(vk::ImageSubresourceLayers::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .layer_count(1))
            .image_extent(vk::Extent3D { width: 1, height: 1, depth: 1 })];
        unsafe {
            ctx().device.cmd_copy_buffer_to_image(
                recorder.cmd(), source.buffer.handle, source.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &copy,
            );
        }
        if fail {
            recorder.fail_next_cp_wait();
        }
        let decoded = Decoder::default().read_with_fence_evaluated(
            &mut recorder, source.source(), format, Rect { origin: [0, 0], size: [1, 1] },
            1, 0, Some(&raw), max_allocation, trace, observe,
        ).map_err(ReadError::reason)?;
        assert_eq!(decoded.native, decoded.reference.unwrap());
        Ok(())
    }

    #[test]
    fn reported_allocation_and_staging_heap_limits_split_without_losing_texels_or_planes() {
        let full = [19, 17];
        let block = Block {
            width: 4,
            height: 4,
            bytes: 16,
        };
        let generous = 1 << 20;
        let limits = Limits {
            buffer: generous,
            storage: generous as u32,
            dimension: 128,
            groups: [128; 3],
            reference: None,
        };
        let plan = Plan::new(full, block, limits).unwrap();
        let rects = plan.regions().collect::<Vec<_>>();
        assert_eq!(
            rects,
            [Rect {
                origin: [0, 0],
                size: full
            }]
        );
        assert_eq!(plan.plane_batches(3, 1).collect::<Vec<_>>(), [(0, 3)]);
        let original = ReadbackRegion {
            rect: rects[0],
            first_plane: 0,
            planes: 3,
        };
        let coherent =
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let mut memory = vk::PhysicalDeviceMemoryProperties::default();
        memory.memory_type_count = 2;
        memory.memory_heap_count = 2;
        memory.memory_types[0] = vk::MemoryType::default().property_flags(coherent);
        memory.memory_types[1] = vk::MemoryType::default()
            .property_flags(coherent)
            .heap_index(1);
        memory.memory_heaps[0].size = generous;

        for (cap, staging_heap, first_limit) in [
            (generous, generous, None),
            (5200, generous, Some(Allocation::Native)),
            (512, generous, Some(Allocation::Native)),
            (generous, 256, Some(Allocation::Staging)),
        ] {
            memory.memory_heaps[1].size = staging_heap;
            let mut pending = vec![original];
            let mut accepted = Vec::new();
            let mut observed_limit = None;
            let mut seen = [[[0; 19]; 17]; 3];
            while let Some(region) = pending.pop() {
                let [w, h] = region.rect.size;
                let [x, y] = region.rect.origin;
                let pixels = u64::from(w * h * region.planes) * PIXEL_BYTES;
                assert!(pixels <= limits.buffer && pixels <= u64::from(limits.storage));
                let packed = block.area_bytes(w, h).unwrap() * u64::from(region.planes);
                let check = [
                    (Allocation::Native, pixels, 1),
                    (Allocation::Reference, pixels, 1),
                    (Allocation::Staging, packed, 2),
                ]
                .into_iter()
                .try_for_each(|(role, bytes, bits)| {
                    let req = vk::MemoryRequirements::default()
                        .size(bytes.next_multiple_of(256))
                        .alignment(256)
                        .memory_type_bits(bits);
                    allocation_type(&memory, req, role, cap).map(|_| ())
                });
                if let Err(ReadError::AllocationLimit(role)) = check {
                    observed_limit.get_or_insert(role);
                    let [first, second] = region.split(block).unwrap();
                    pending.extend([second, first]);
                    continue;
                }
                check.unwrap();
                assert_eq!((x % 4, y % 4), (0, 0));
                assert!(w % 4 == 0 || x + w == full[0]);
                assert!(h % 4 == 0 || y + h == full[1]);
                for plane in &mut seen[region.first_plane as usize..][..region.planes as usize] {
                    for row in &mut plane[y as usize..(y + h) as usize] {
                        for texel in &mut row[x as usize..(x + w) as usize] {
                            *texel += 1;
                        }
                    }
                }
                accepted.push(region);
            }
            assert_eq!(observed_limit, first_limit);
            assert_eq!(seen, [[[1; 19]; 17]; 3]);
            if first_limit.is_none() {
                assert_eq!(accepted, [original]);
            } else {
                assert!(accepted.iter().any(|region| region.rect != original.rect));
                assert!(
                    accepted
                        .iter()
                        .all(|region| region.planes < original.planes)
                );
            }
        }
    }

    #[test]
    fn padded_requirement_uses_only_compatible_heaps_and_names_the_minimum_failure() {
        let coherent =
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let mut memory = vk::PhysicalDeviceMemoryProperties::default();
        memory.memory_type_count = 2;
        memory.memory_heap_count = 2;
        memory.memory_types[0] = vk::MemoryType::default()
            .property_flags(coherent | vk::MemoryPropertyFlags::HOST_CACHED);
        memory.memory_types[1] = vk::MemoryType::default()
            .property_flags(coherent)
            .heap_index(1);
        memory.memory_heaps[0].size = 128;
        memory.memory_heaps[1].size = 256;
        let req = vk::MemoryRequirements::default()
            .size(256)
            .memory_type_bits(3);
        assert_eq!(
            allocation_type(&memory, req, Allocation::Native, 256).unwrap(),
            1
        );
        let limited = req.memory_type_bits(1);
        for role in [
            Allocation::Native,
            Allocation::Reference,
            Allocation::Staging,
        ] {
            let heap_error = allocation_type(&memory, limited, role, 256).unwrap_err();
            let cap_error = allocation_type(&memory, req, role, 255).unwrap_err();
            for error in [heap_error, cap_error] {
                assert!(matches!(error, ReadError::AllocationLimit(found) if found == role));
                assert_eq!(error.reason(), role.limit_reason());
            }
        }
        let smallest = ReadbackRegion {
            rect: Rect {
                origin: [0, 0],
                size: [4, 3],
            },
            first_plane: 0,
            planes: 1,
        };
        assert!(
            smallest
                .split(Block {
                    width: 4,
                    height: 4,
                    bytes: 16
                })
                .is_none()
        );
    }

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
        let (_, max_allocation, issue) = limits(format.reference);
        if let Some(e) = issue {
            eprintln!("PRT picture BC1 decode device unavailable: {e}");
            return;
        }
        let source = upload_reference(format.reference, size, &native, max_allocation);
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
        let mut fences = Vec::new();
        let decoded = Decoder::default()
            .read_with_fence(
                &mut rec,
                source.source(),
                format,
                Rect {
                    origin: [0, 0],
                    size: [4, 4],
                },
                2,
                0,
                Some(&old),
                max_allocation,
                |result, _| fences.push(result),
            )
            .unwrap();
        assert_eq!(fences, [Ok(())]);
        assert_eq!(decoded.reference_issue, None);
        let a = decoded.native;
        let b = decoded.reference.unwrap();
        assert_eq!(a[..16], [[1.0, 0.0, 0.0, 1.0]; 16]);
        assert_eq!(a[..16], b[..16]);
        assert_eq!(a[16..], [[0.0, 0.0, 0.0, 1.0]; 16]);
        assert_eq!(b[16..], [[0.0, 0.0, 0.0, 0.0]; 16]);
    }

    #[test]
    fn bounded_device_tiles_decode_and_stitch_both_planes_without_seams() {
        use super::super::{Sheet, preview, region::Plan};

        let _one = crate::mem::test_state::DEVICE.lock();
        if let Err(e) = crate::gpu::vk::init() {
            eprintln!("PRT picture tiling device unavailable: {e}");
            return;
        }
        let fmt = vk::Format::R8G8B8A8_UNORM;
        let color = vk::ImageAspectFlags::COLOR;
        let format = Format::of(fmt, color).unwrap();
        let full = [11, 7];
        let [w, h] = full;
        let pattern =
            |layer: u32, x: u32, y: u32| [17 * x as u8, 23 * y as u8, 128 * layer as u8, 255];
        let mut raw = Vec::new();
        for layer in 0..2 {
            for y in 0..h {
                for x in 0..w {
                    raw.extend(pattern(layer, x, y));
                }
            }
        }
        let (device_limits, max_allocation, issue) = limits(fmt);
        assert_eq!(issue, None);
        let source = upload_reference(fmt, [w, h, 2], &raw, max_allocation);
        let mut rec = VkRecorder::new(Vec::new(), Arc::new(Written::default())).unwrap();
        rec.image_use(source.image, color, Use::TransferDst);
        let region = vk::BufferImageCopy::default()
            .image_subresource(
                vk::ImageSubresourceLayers::default()
                    .aspect_mask(color)
                    .layer_count(2),
            )
            .image_extent(vk::Extent3D {
                width: w,
                height: h,
                depth: 1,
            });
        unsafe {
            ctx().device.cmd_copy_buffer_to_image(
                rec.cmd(),
                source.buffer.handle,
                source.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[region],
            );
        }

        let small = Limits {
            buffer: 16 * 6 * 4,
            storage: 16 * 6 * 4,
            dimension: 6,
            ..device_limits
        };
        let plan = Plan::new(full, format.block, small).unwrap();
        assert!(plan.regions().count() > 1);
        let mut stitched = Sheet::new(w, h, 2);
        let mut decoder = Decoder::default();
        for rect in plan.regions() {
            let [left, top] = rect.origin;
            let [rw, rh] = rect.size;
            for (layer, planes) in plan.plane_batches(2, 1) {
                let mut saved = Vec::new();
                for z in layer..layer + planes {
                    for y in top..top + rh {
                        for x in left..left + rw {
                            saved.extend(pattern(z, x, y));
                        }
                    }
                }
                let src = Source {
                    first: layer,
                    ..source.source()
                };
                let pixels = decoder
                    .read(
                        &mut rec,
                        src,
                        format,
                        rect,
                        planes,
                        0,
                        Some(&saved),
                        max_allocation,
                    )
                    .unwrap();
                assert_eq!(pixels.reference_issue, None);
                assert_eq!(pixels.reference.as_ref().unwrap(), &pixels.native);
                for p in 0..planes {
                    stitched.fill_region(layer + p, full, rect, |x, y| {
                        preview(pixels.native[((p * rh + y) * rw + x) as usize], format)
                    });
                }
            }
        }

        let mut expected = Sheet::new(w, h, 2);
        for layer in 0..2 {
            expected.fill_region(
                layer,
                full,
                Rect {
                    origin: [0, 0],
                    size: full,
                },
                |x, y| pattern(layer, x, y),
            );
        }
        assert_eq!(stitched.rgba, expected.rgba);
    }

    #[test]
    fn each_numeric_kind_uses_a_sample_operand_only_for_multisample() {
        use rspirv::dr::{Operand, load_words};
        use rspirv::spirv::{ImageOperands, Op};

        for kind in [SampleKind::Float, SampleKind::Uint, SampleKind::Sint] {
            for shape in [Shape::Array, Shape::Volume, Shape::Multisampled] {
                let words = shader(kind, shape).unwrap();
                let module = load_words(&words).unwrap();
                let ty = module
                    .types_global_values
                    .iter()
                    .find(|i| i.class.opcode == Op::TypeImage)
                    .unwrap();
                assert_eq!(
                    ty.operands[4],
                    Operand::LiteralBit32(u32::from(shape == Shape::Multisampled))
                );
                assert_eq!(
                    ty.operands[3],
                    Operand::LiteralBit32(u32::from(shape == Shape::Array))
                );
                let fetch = module.functions[0]
                    .blocks
                    .iter()
                    .flat_map(|b| &b.instructions)
                    .find(|i| i.class.opcode == Op::ImageFetch)
                    .unwrap();
                let mode = if shape == Shape::Multisampled {
                    ImageOperands::SAMPLE
                } else {
                    ImageOperands::LOD
                };
                assert_eq!(fetch.operands[2], Operand::ImageOperands(mode));
                if shape == Shape::Multisampled {
                    let sample = module.functions[0]
                        .blocks
                        .iter()
                        .flat_map(|b| &b.instructions)
                        .find(|i| {
                            i.class.opcode == Op::CompositeExtract
                                && i.operands[1] == Operand::LiteralBit32(2)
                        })
                        .unwrap();
                    let index = module.functions[0]
                        .blocks
                        .iter()
                        .flat_map(|b| &b.instructions)
                        .find(|i| {
                            i.result_id.map(Operand::IdRef) == Some(fetch.operands[3].clone())
                        })
                        .unwrap();
                    assert_eq!(index.class.opcode, Op::IAdd);
                    assert_eq!(index.operands[0], Operand::IdRef(sample.result_id.unwrap()));
                }
            }
        }
    }

    #[test]
    fn multisample_fetch_reads_every_sample_of_each_layer_on_the_device() {
        let _one = crate::mem::test_state::DEVICE.lock();
        if let Err(e) = crate::gpu::vk::init() {
            eprintln!("PRT multisample decode device unavailable: {e}");
            return;
        }
        let c = ctx();
        let format = vk::Format::R8G8B8A8_UNORM;
        let aspect = vk::ImageAspectFlags::COLOR;
        let usage = vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST;
        let offer = unsafe {
            c.instance.get_physical_device_image_format_properties(
                c.pdev,
                format,
                vk::ImageType::TYPE_2D,
                vk::ImageTiling::OPTIMAL,
                usage,
                vk::ImageCreateFlags::empty(),
            )
        };
        let Ok(offer) = offer else { return };
        let mut decoder = Decoder::default();
        let fmt = Format::of(format, aspect).unwrap();
        let (_, max_allocation, _) = limits(format);
        for samples in [2, 4, 8, 16, 32, 64] {
            let flag = vk::SampleCountFlags::from_raw(samples);
            if !offer.sample_counts.contains(flag) || offer.max_array_layers < 2 {
                continue;
            }
            let info = vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(format)
                .extent(vk::Extent3D {
                    width: 2,
                    height: 2,
                    depth: 1,
                })
                .mip_levels(1)
                .array_layers(2)
                .samples(flag)
                .tiling(vk::ImageTiling::OPTIMAL)
                .usage(usage);
            let image = unsafe {
                c.device
                    .create_image(&info, None)
                    .map_err(vk_lost("vkCreateImage"))
                    .unwrap()
            };
            let placer = SharedPlacer::default();
            placer.bind_on(c, image).unwrap();
            let mut rec = VkRecorder::new(Vec::new(), Arc::new(Written::default())).unwrap();
            rec.image_use(image, aspect, Use::TransferDst);
            let colors = [[1.0, 0.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0]];
            for (layer, color) in colors.into_iter().enumerate() {
                let range = vk::ImageSubresourceRange::default()
                    .aspect_mask(aspect)
                    .level_count(1)
                    .base_array_layer(layer as u32)
                    .layer_count(1);
                unsafe {
                    c.device.cmd_clear_color_image(
                        rec.cmd(),
                        image,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &vk::ClearColorValue { float32: color },
                        &[range],
                    );
                }
            }
            for (layer, color) in colors.into_iter().enumerate() {
                let source = Source {
                    image,
                    format,
                    aspects: aspect,
                    aspect,
                    volume: false,
                    mip: 0,
                    first: layer as u32,
                    samples,
                };
                let decoded = decoder
                    .read(
                        &mut rec,
                        source,
                        fmt,
                        Rect {
                            origin: [0, 0],
                            size: [2, 2],
                        },
                        samples,
                        0,
                        None,
                        max_allocation,
                    )
                    .unwrap();
                assert_eq!(
                    decoded.native,
                    vec![color; (4 * samples) as usize],
                    "layer {layer}, {samples} samples"
                );
                assert!(decoded.reference.is_none());
            }
            drop(rec);
            unsafe { crate::gpu::native_frame::bindless::destroy_owned_image(&c.device, image) };
            placer.release_on(c, image);
        }
    }
}
