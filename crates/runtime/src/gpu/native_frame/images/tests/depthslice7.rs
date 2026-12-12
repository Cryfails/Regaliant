use super::*;
use crate::gpu::native_pass::direct::work::{DeviceWork, Site};
use crate::gpu::native_frame::issue::{arena::Written, barrier::VkRecorder, seam::fakes::{HoleList, OneRun}};
use crate::gpu::native_frame::msaa;
use std::sync::Arc;

const BASE: u64 = 0x30_0000;
const STENCIL: u64 = BASE + 0x20_0000;
const W: u32 = 65;
const H: u32 = 67;

pub(in crate::gpu::native_frame::images) fn target_regs(log_samples: u32, z: u32, stencil: bool, mode: u32) -> Regs {
    let mut regs = Regs::new();
    for (address, value) in [
        (0x28008, 1 << 13), (0x2801c, ((H - 1) << 16) | (W - 1)),
        (0x28040, z | (log_samples << 2) | (mode << 4)),
        (0x28044, u32::from(stencil) | (mode << 4)),
        (0x28048, (BASE >> 8) as u32), (0x28050, (BASE >> 8) as u32),
        (0x2804c, (STENCIL >> 8) as u32), (0x28054, (STENCIL >> 8) as u32),
    ] {
        set(&mut regs, address, value);
    }
    regs
}

pub(in crate::gpu::native_frame::images) fn plan(t: TargetSpec, d: DepthLayout) -> Plan {
    let desc = target_desc(&t, true).unwrap();
    Plan {
        base: t.base, format: t.format, width: t.width, height: t.height, levels: 1, layers: t.layers,
        sw_mode: t.sw_mode, cube: false, volume: false, depth: 1, made: Made::Depth,
        layout: if t.samples == 1 { NativeLayout::for_game(&desc) } else { NativeLayout::for_game_msaa(&desc, t.samples) },
        slice_extent: None, start_hole: None, stencil_hole: t.stencil,
        depth_layout: Some(d), stencil_plane: t.stencil.then_some((t.stencil_base, t.stencil_sw_mode)),
        view: None, dcc_saved: false, dcc_clear: None, skip_layers: 0, samples: t.samples, locations: false,
    }
}

pub(in crate::gpu::native_frame::images) fn proof(t: &TargetSpec, regs: &Regs) -> DepthLayout {
    let s = t.stencil.then(|| stencil_bytes(t, ctx_reg(regs, 0x28044), t.stencil_base).unwrap());
    DepthLayout::for_target(t, None, s).unwrap()
}

struct Packed(SavedTexels);

impl Arena for Packed {
    fn locate(&self, _: GuestRange) -> Result<BufRef, &'static str> { Err(hole::ARENA_GAP) }
    fn read(&self, _: GuestRange, _: &mut [u8]) -> Result<(), &'static str> { Err(hole::ARENA_GAP) }
    fn save_hole(&self, r: GuestRange) -> Option<&str> { (r.base == BASE).then_some(GPU_IMAGE_HOLE) }
    fn gpu_plane_records<'a>(&'a self, _: u64, visit: &mut dyn FnMut(&'a SavedTexels, savefmt::SavedPlaneLayouts)) {
        visit(&self.0, savefmt::SavedPlaneLayouts { allow_consumer_layout: true, ..Default::default() });
    }
}

#[test]
fn depthslice7_sample_sources() {
    for code in 0..4 {
        for z in 0..4 {
            for stencil in [false, true] {
                let regs = target_regs(code, z, stencil, 24);
                let result = depth_target_spec(&regs);
                if !matches!((z, stencil), (1, false) | (3, _)) {
                    // Every other pair with a depth format maps (covdbz2, covdbz3); the stencil-only and the unbound pair are named.
                    if z == 0 {
                        assert_eq!(result.err(), Some(if stencil { name::TARGET_ZS_FORMAT } else { name::TARGET_UNBOUND }));
                    } else {
                        assert!(result.is_ok(), "z {z} stencil {stencil}");
                    }
                    continue;
                }
                let t = result.unwrap();
                assert_eq!(t.samples, 1 << code);
                let p = plan(t, proof(&t, &regs));
                let (format, bytes) = if z == 1 { (vk::Format::R16_UNORM, 2) } else { (vk::Format::R32_SFLOAT, 4) };
                let saved = Packed(SavedTexels { base: BASE, vkformat: format.as_raw(), width: W, height: H, layers: 2,
                    depth: 1, levels: 1, data: vec![0; (W * H * 2 * bytes) as usize] });
                let packed = depth_layout::select_saved_plane(&saved, &p, DsPlane::Depth, &TransferCaps::default, None).unwrap();
                assert_eq!(packed.is_some(), code == 0);
            }
        }
    }
    for code in 1..4 {
        for mode in [24, 27] {
            let regs = target_regs(code, 3, true, mode);
            let t = depth_target_spec(&regs).unwrap();
            let d = proof(&t, &regs);
            for plane in [DsPlane::Depth, DsPlane::Stencil] {
                let ms = d.plane(plane).unwrap().raw_msaa_layout(plane);
                assert_eq!(ms.is_ok(), mode == 24);
                if let Ok(ms) = ms {
                    let ms = ms.msaa.unwrap();
                    assert_eq!(ms.frags, 1 << code);
                    assert!(ms.offset(1, 64, 66, ms.frags - 1) < ms.slice_size * 2);
                }
            }
        }
    }
}

pub(super) fn pattern(layer: u32, x: u32, y: u32, sample: u32) -> (u32, u8) {
    let n = layer * 23 + x * 5 + y * 7 + sample * 31;
    (((n % 251 + 1) as f32 / 256.0).to_bits(), n as u8)
}

pub(in crate::gpu::native_frame::images) fn sample_arena(d: DepthLayout, samples: u32) -> OneRun {
    let stencil = d.stencil.unwrap().range();
    let mut arena = OneRun { base: BASE, bytes: vec![0; (stencil.base + stencil.len - BASE) as usize], save_holes: Vec::new() };
    for plane in [DsPlane::Depth, DsPlane::Stencil] {
        let p = d.plane(plane).unwrap();
        let ms = p.raw_msaa_layout(plane).unwrap().msaa.unwrap();
        for layer in 0..2 {
            for sample in 0..samples {
                for y in 0..H {
                    for x in 0..W {
                        let (z, s) = pattern(layer, x, y, sample);
                        let at = (p.range().base - BASE + ms.offset(layer, x, y, sample)) as usize;
                        if plane == DsPlane::Depth { arena.bytes[at..at + 4].copy_from_slice(&z.to_le_bytes()) }
                        else { arena.bytes[at] = s }
                    }
                }
            }
        }
    }
    arena
}

#[test]
fn depthslice7_restore_samples_on_device() {
    let _device = crate::mem::test_state::DEVICE.lock();
    if let Err(why) = crate::gpu::vk::init() {
        eprintln!("depthslice7 device test skipped: {why}");
        return;
    }
    let c = ctx();
    if !c.device_addresses || c.limits.standard_sample_locations == vk::FALSE {
        eprintln!("depthslice7 device test skipped: device addresses or standard sample locations unavailable");
        return;
    }
    let counts = msaaimg::sample_counts(vk::Format::D32_SFLOAT_S8_UINT, msaaimg::usage_ms(true, false, false), vk::ImageCreateFlags::empty());
    let Some(samples) = [4u32, 2, 8].into_iter().find(|&n| counts.contains(vk::SampleCountFlags::from_raw(n))) else {
        eprintln!("depthslice7 device test skipped: no multisampled D32/S8 attachment with transfer and sampling usage");
        return;
    };
    depth_restore::prepare();
    let regs = target_regs(samples.trailing_zeros(), 3, true, 24);
    let t = depth_target_spec(&regs).unwrap();
    let d = proof(&t, &regs);
    let arena = sample_arena(d, samples);
    let mut images = NativeImages::new();
    images.depth_bindings.depth_pattern = Some((msaa::depth_pattern(samples, &msaa::Locations::Standard).unwrap(), false));
    let mut holes = HoleList::default();
    let mut rec = VkRecorder::new(Vec::new(), Arc::new(Written::default())).unwrap();
    let mut io = Io { arena: &arena, rec: &mut rec, holes: &mut holes };
    images.create(&mut io, plan(t, d)).unwrap();
    let e = &images.active.surfaces[&BASE];
    assert!(!e.created_holes, "{:?}", e.pending);
    let patch_rect = vk::Rect2D { offset: vk::Offset2D { x: 63, y: 63 }, extent: vk::Extent2D { width: 2, height: 2 } };
    let mut patch = vec![0; (16 * samples) as usize];
    for sample in 0..samples as usize {
        let new = ((sample + 1) as f32 / 16.0).to_le_bytes();
        for texel in patch[16 * sample..16 * (sample + 1)].chunks_exact_mut(4) {
            texel.copy_from_slice(&new);
        }
    }
    images.restore_samples_to_held(&mut io, BASE, &patch, &[depth_restore::Samples {
        plane: DsPlane::Depth, layer: 0, rect: patch_rect, offset: 0, stride: 16, mask: None,
    }]).unwrap();
    let image = images.active.surfaces[&BASE].image;
    io.rec.image_use(image, vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL, Use::Read);
    for plane in [DsPlane::Depth, DsPlane::Stencil] {
        let read = Probe::new(image, plane, samples);
        read.record(io.rec.cmd(), samples);
        // Only the device test reads back tagged logical samples.
        io.rec.settle().unwrap();
        let values = read.words();
        for layer in 0..2 {
            for sample in 0..samples {
                for y in 0..H {
                    for x in 0..W {
                        let (z, s) = pattern(layer, x, y, sample);
                        let expect = if plane == DsPlane::Stencil { u32::from(s) }
                            else if layer == 0 && (63..65).contains(&x) && (63..65).contains(&y) {
                                ((sample + 1) as f32 / 16.0).to_bits()
                            } else { z };
                        let at = (((layer * samples + sample) * H + y) * W + x) as usize;
                        assert_eq!(values[at], expect, "{plane:?}, x={x} y={y} sample={sample} layer={layer}");
                    }
                }
            }
        }
    }
}

pub(super) struct Probe {
    size_xy: (u32, u32),
    layers: u32,
    view: vk::ImageView,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    ptr: *mut u8,
    size: usize,
    pool: vk::DescriptorPool,
    set_layout: vk::DescriptorSetLayout,
    set: vk::DescriptorSet,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
}

impl Probe {
    fn new(image: vk::Image, plane: DsPlane, samples: u32) -> Self {
        let aspect = if plane == DsPlane::Stencil { vk::ImageAspectFlags::STENCIL } else { vk::ImageAspectFlags::DEPTH };
        Self::of(image, vk::Format::D32_SFLOAT_S8_UINT, aspect, (W, H), 2, samples)
    }

    pub(super) fn of(image: vk::Image, format: vk::Format, aspect: vk::ImageAspectFlags, size_xy: (u32, u32), layers: u32, samples: u32) -> Self {
        let c = ctx();
        let d = &c.device;
        let uint = aspect != vk::ImageAspectFlags::DEPTH;
        let layout = if aspect == vk::ImageAspectFlags::COLOR { vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL }
            else { vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL };
        let size = (size_xy.0 * size_xy.1 * samples * layers * 4) as usize;
        unsafe {
            let view = d.create_image_view(&vk::ImageViewCreateInfo::default().image(image)
                .view_type(vk::ImageViewType::TYPE_2D_ARRAY).format(format)
                .subresource_range(full_range(aspect, 1, layers)), None).unwrap();
            let (buffer, memory, ptr) = c.host_buffer(size as u64, vk::BufferUsageFlags::STORAGE_BUFFER).unwrap();
            let types = [vk::DescriptorType::SAMPLED_IMAGE, vk::DescriptorType::STORAGE_BUFFER];
            let bindings = std::array::from_fn::<_, 2, _>(|i| vk::DescriptorSetLayoutBinding::default().binding(i as u32)
                .descriptor_type(types[i]).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE));
            let set_layout = d.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings), None).unwrap();
            let sets = [set_layout];
            let sizes = types.map(|ty| vk::DescriptorPoolSize { ty, descriptor_count: 1 });
            let pool = d.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(&sizes), None).unwrap();
            let set = d.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&sets)).unwrap()[0];
            let sampled = [vk::DescriptorImageInfo::default().image_view(view).image_layout(layout)];
            let storage = [vk::DescriptorBufferInfo::default().buffer(buffer).range(size as u64)];
            d.update_descriptor_sets(&[
                vk::WriteDescriptorSet::default().dst_set(set).dst_binding(0).descriptor_type(types[0]).image_info(&sampled),
                vk::WriteDescriptorSet::default().dst_set(set).dst_binding(1).descriptor_type(types[1]).buffer_info(&storage),
            ], &[]);
            let layout = d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&sets), None).unwrap();
            let words = probe_shader(uint, samples, size_xy);
            let module = d.work_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None, Site::Test).unwrap();
            let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
            let pipeline = d.work_compute_pipelines(vk::PipelineCache::null(),
                &[vk::ComputePipelineCreateInfo::default().layout(layout).stage(stage)], None, Site::Test).unwrap()[0];
            d.destroy_shader_module(module, None);
            Self { size_xy, layers, view, buffer, memory, ptr, size, pool, set_layout, set, layout, pipeline }
        }
    }

    pub(super) fn record(&self, cmd: vk::CommandBuffer, samples: u32) {
        let d = &ctx().device;
        unsafe {
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipeline);
            d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, self.layout, 0, &[self.set], &[]);
            d.cmd_dispatch(cmd, self.size_xy.0, self.size_xy.1, self.layers * samples);
            let host = [vk::MemoryBarrier2::default().src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE).dst_stage_mask(vk::PipelineStageFlags2::HOST)
                .dst_access_mask(vk::AccessFlags2::HOST_READ)];
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&host));
        }
    }

    pub(super) fn words(&self) -> &[u32] {
        unsafe { std::slice::from_raw_parts(self.ptr.cast(), self.size / 4) }
    }
}

impl Drop for Probe {
    fn drop(&mut self) {
        let d = &ctx().device;
        unsafe {
            d.destroy_pipeline(self.pipeline, None);
            d.destroy_pipeline_layout(self.layout, None);
            d.destroy_descriptor_pool(self.pool, None);
            d.destroy_descriptor_set_layout(self.set_layout, None);
            d.destroy_image_view(self.view, None);
            d.unmap_memory(self.memory);
            d.destroy_buffer(self.buffer, None);
            d.free_memory(self.memory, None);
        }
    }
}

fn probe_shader(uint: bool, samples: u32, size: (u32, u32)) -> Vec<u32> {
    use rspirv::binary::Assemble;
    use rspirv::dr::{Builder, Operand};
    use rspirv::spirv::{AddressingModel, BuiltIn, Capability, Decoration, Dim, ExecutionMode,
        ExecutionModel, FunctionControl, ImageFormat, ImageOperands, MemoryModel, StorageClass};
    let lit = Operand::LiteralBit32;
    let mut b = Builder::new();
    b.set_version(1, 3);
    b.capability(Capability::Shader);
    b.capability(Capability::ImageMSArray);
    b.memory_model(AddressingModel::Logical, MemoryModel::GLSL450);
    let void = b.type_void();
    let u = b.type_int(32, 0);
    let f32t = b.type_float(32, None);
    let elem = if uint { u } else { f32t };
    let v3 = b.type_vector(u, 3);
    let v4 = b.type_vector(elem, 4);
    let pt = b.type_pointer(None, StorageClass::Input, v3);
    let id = b.variable(pt, None, StorageClass::Input, None);
    b.decorate(id, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::GlobalInvocationId)]);
    let img = b.type_image(elem, Dim::Dim2D, 0, 1, 1, 1, ImageFormat::Unknown, None);
    let image_ptr = b.type_pointer(None, StorageClass::UniformConstant, img);
    let sampled = b.variable(image_ptr, None, StorageClass::UniformConstant, None);
    let data = b.type_runtime_array(u);
    b.decorate(data, Decoration::ArrayStride, [lit(4)]);
    let block = b.type_struct([data]);
    b.decorate(block, Decoration::Block, []);
    b.member_decorate(block, 0, Decoration::Offset, [lit(0)]);
    let buf_ptr = b.type_pointer(None, StorageClass::StorageBuffer, block);
    let word = b.type_pointer(None, StorageClass::StorageBuffer, u);
    let buf = b.variable(buf_ptr, None, StorageClass::StorageBuffer, None);
    for (binding, v) in [(0, sampled), (1, buf)] {
        b.decorate(v, Decoration::DescriptorSet, [lit(0)]);
        b.decorate(v, Decoration::Binding, [lit(binding)]);
    }
    let k0 = b.constant_bit32(u, 0);
    let width = b.constant_bit32(u, size.0);
    let height = b.constant_bit32(u, size.1);
    let samples = b.constant_bit32(u, samples);
    let ty = b.type_function(void, []);
    let f = b.begin_function(void, None, FunctionControl::NONE, ty).unwrap();
    b.begin_block(None).unwrap();
    let gid = b.load(v3, None, id, None, []).unwrap();
    let x = b.composite_extract(u, None, gid, [0]).unwrap();
    let y = b.composite_extract(u, None, gid, [1]).unwrap();
    let z = b.composite_extract(u, None, gid, [2]).unwrap();
    let sample = b.u_mod(u, None, z, samples).unwrap();
    let layer = b.u_div(u, None, z, samples).unwrap();
    let coord = b.composite_construct(v3, None, [x, y, layer]).unwrap();
    let image = b.load(img, None, sampled, None, []).unwrap();
    let value = b.image_fetch(v4, None, image, coord, Some(ImageOperands::SAMPLE), [Operand::IdRef(sample)]).unwrap();
    let value = b.composite_extract(elem, None, value, [0]).unwrap();
    let value = if uint { value } else { b.bitcast(u, None, value).unwrap() };
    let row = b.i_mul(u, None, z, height).unwrap();
    let row = b.i_add(u, None, row, y).unwrap();
    let row = b.i_mul(u, None, row, width).unwrap();
    let at = b.i_add(u, None, row, x).unwrap();
    let out = b.access_chain(word, None, buf, [k0, at]).unwrap();
    b.store(out, value, None, []).unwrap();
    b.ret().unwrap();
    b.end_function().unwrap();
    b.entry_point(ExecutionModel::GLCompute, f, "main", [id]);
    b.execution_mode(f, ExecutionMode::LocalSize, [1, 1, 1]);
    b.module().assemble()
}
