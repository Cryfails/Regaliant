use crate::gpu::{
    native_frame::{
        bindless::{Key, Purpose, Value},
        bordertable::BorderSwizzle,
        compute::compare::{active_depth_version, selected_sampler},
        images::{
            native_conversion,
            native_sampler::{self, SamplerSlots, SamplingView, TextureFiltering},
        },
        issue::seam::Surface,
        resource::{BindingBackend, Comparison, DeviceProfile, Evidence, ImageId, NativeSamplers, ShaderBackend},
    },
    native_pass::{
        direct::work::{DeviceWork, Site},
        rres_sampler::{self, SampleUses, SamplerCaps},
    },
    vk as gvk,
};
use ash::vk::{self, Handle};

#[test]
fn q_asset_rows_preserve_direct_upload_and_convert_channel_order() {
    use vk::Format as F;
    let bytes = [1, 2, 3, 4, 99, 99, 11, 12, 13, 14];
    let plan = native_conversion::asset_format(F::R8G8B8A8_UNORM, F::R8G8B8A8_SRGB, |_| true).unwrap();
    assert_eq!(plan.storage, F::R8G8B8A8_SRGB);
    let direct = native_conversion::pack_rows(&bytes[..4], 1, 1, 4, plan).unwrap();
    assert!(matches!(direct, std::borrow::Cow::Borrowed(_)));
    assert_eq!(&*direct, &bytes[..4]);
    let mips = native_conversion::pack_mips(1, 2, &[(&bytes, 6), (&bytes[6..], 4)], plan).unwrap();
    assert_eq!(&*mips[0], &[1, 2, 3, 4, 11, 12, 13, 14]);
    assert_eq!(&*mips[1], &bytes[6..]);
    assert_eq!(
        native_conversion::pack_mips(1, 2, &[(&bytes, 6), (&bytes[7..], 4)], plan),
        Err("conversion_asset_range")
    );

    let plan =
        native_conversion::asset_format(F::R8G8B8A8_UNORM, F::R8G8B8A8_SRGB, |f| f == F::B8G8R8A8_SRGB)
            .unwrap();
    assert_eq!(plan.storage, F::B8G8R8A8_SRGB);
    assert_eq!(&*native_conversion::pack_rows(&bytes, 1, 2, 6, plan).unwrap(), &[3, 2, 1, 4, 13, 12, 11, 14]);
    assert_eq!(native_conversion::pack_rows(&bytes[..9], 1, 2, 6, plan), Err("conversion_asset_range"));
    assert_eq!(
        native_conversion::asset_format(F::UNDEFINED, F::R8G8B8A8_SRGB, |_| true),
        Err("conversion_unknown_format")
    );
}

#[test]
fn q_texture_filtering_follows_game_or_the_enabled_device_limit() {
    let caps = SamplerCaps {
        mirror_once: false,
        max_lod_bias: 4.0,
        max_anisotropy: 16.0,
        anisotropy: true,
        non_seamless: false,
    };
    let words = [2 << 9, 0, (2 << 26) | (3 << 22) | (3 << 20), 0];
    let state = native_sampler::state_for(words, false, caps, SampleUses::default()).unwrap();
    assert_eq!(native_sampler::create_info(state, caps, TextureFiltering::Game).max_anisotropy, 4.0);
    let reduced = SamplerCaps { max_anisotropy: 6.5, ..caps };
    let adjusted = native_sampler::create_info(state, reduced, TextureFiltering::Anisotropic16x);
    assert_eq!((adjusted.anisotropy_enable, adjusted.max_anisotropy), (vk::TRUE, 6.5));
    let disabled = native_sampler::create_info(
        state,
        SamplerCaps { anisotropy: false, ..caps },
        TextureFiltering::Anisotropic8x,
    );
    assert_eq!((disabled.anisotropy_enable, disabled.max_anisotropy), (vk::FALSE, 1.0));
    let shadow = native_sampler::state_for(words, true, caps, SampleUses::default()).unwrap();
    assert_eq!(
        native_sampler::create_info(shadow, caps, TextureFiltering::Anisotropic16x).max_anisotropy,
        4.0
    );

    let opaque_black = [6, 0, 0, 1 << 30];
    let state = native_sampler::state_for(opaque_black, false, caps, SampleUses::default()).unwrap();
    let mapped =
        [vk::ComponentSwizzle::A, vk::ComponentSwizzle::G, vk::ComponentSwizzle::B, vk::ComponentSwizzle::R];
    let choose = crate::gpu::native_frame::bordertable::shader_border_mapping;
    assert_eq!(choose(state, mapped, false), Some(mapped));
    assert_eq!(choose(state, mapped, true), None);
    assert_eq!(choose(state, MAP, false), None);
}

const TEST_FORMAT: vk::Format = vk::Format::D32_SFLOAT;
const DEPTH_LAYOUT: vk::ImageLayout = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
const MAP: [vk::ComponentSwizzle; 4] = [vk::ComponentSwizzle::IDENTITY; 4];
const LESS: u32 = 1 << 12;
const ALWAYS: u32 = 7 << 12;
const LAYERS: u32 = 4;
const SAMPLE_CASES: usize = 6;

#[test]
fn q_streaming_feedback_uses_selected_image_and_sampler() {
    use crate::gpu::{
        desc::Tsharp,
        native_frame::lodfeed::{ResForm, StageLod, tsharp_info},
    };
    use rdna::translate::lodfeed::info_word;
    use vk::ComponentSwizzle as C;

    let caps = SamplerCaps {
        mirror_once: false,
        max_lod_bias: 4.0,
        max_anisotropy: 1.0,
        anisotropy: false,
        non_seamless: false,
    };
    let texture = |address: u32, base: u32, last: u32, min: u32, perf: u32, dst: u32, bank: Option<u32>| [
        address >> 8,
        (min << 8) | (3 << 30),
        (31 << 14) | 15,
        (9 << 28) | (last << 16) | (base << 12) | dst,
        0,
        (last << 4) | (perf << 20) | (u32::from(bank.is_some()) << 25),
        bank.unwrap_or(0),
        0,
    ];
    let view = |id: u64, format, mapping| SamplingView {
        image: ImageId { logical: id << 12, incarnation: 1 },
        surface: Surface {
            base: id << 12,
            image: vk::Image::from_raw(id),
            view: vk::ImageView::from_raw(id),
            format,
            extent: vk::Extent3D { width: 64, height: 32, depth: 1 },
            aspect: vk::ImageAspectFlags::COLOR,
            image_aspect: vk::ImageAspectFlags::COLOR,
        },
        mapping,
        ty: vk::ImageViewType::TYPE_2D,
        samples: vk::SampleCountFlags::TYPE_1,
        features: vk::FormatFeatureFlags2::SAMPLED_IMAGE,
        border_swizzle: true,
    };
    let image_a = texture(0x1000, 1, 3, 0x100, 0, 0xf2e, Some(19));
    let image_b = texture(0x2000, 2, 5, 0x620, 7, 0xb27, Some(47));
    let uncounted = texture(0x3000, 0, 0, 0, 0, 0xfac, None);
    let view_a = view(1, vk::Format::R8G8B8A8_SRGB, [C::B, C::G, C::R, C::A]);
    let view_b = view(2, vk::Format::R8G8B8A8_UINT, [C::A, C::R, C::R, C::G]);
    let ordinary = view(3, vk::Format::R8G8B8A8_UNORM, MAP);

    let form = ResForm { handled: true, chain: true, image_used: true };
    let select = |image: &[u32; 8], words, view, swizzle| {
        (
            tsharp_info(&Tsharp::decode(image), &form, StageLod::On),
            native_sampler::prepare_selected_sampler(
                image, words, view, false, caps, SampleUses::default(), swizzle,
            ).unwrap(),
        )
    };
    let sampler_a = [6, 0xf00 << 12, (1 << 26) | (8 << 14), 1 << 30];
    let sampler_b = [6, 0xf00 << 12, (1 << 26) | (4 << 14), 1 << 30];
    let old = select(&uncounted, [0, 0, 1 << 26, 0], ordinary, BorderSwizzle::Sampler);
    let (info_a, a) = select(&image_a, sampler_a, view_a, BorderSwizzle::Sampler);
    let (info_b, b) = select(&image_b, sampler_b, view_b, BorderSwizzle::Sampler);

    assert_eq!(info_a, (info_word(19, 1, 3, 0x100), None));
    assert_eq!(info_b, (info_word(47, 2, 4, 0x620), None));
    assert_eq!(a.border, Some((0xf2e, true)));
    assert_eq!(b.border, Some((0x1b27, false)));
    assert_eq!((a.key.words[5], b.key.words[5]), (1, 8));
    assert_eq!((a.key.words[7], b.key.words[7]), (0, 3 * 256));
    assert_eq!(a.feedback[0], 0.0f32.to_bits());
    assert_eq!(b.feedback[0], 0.25f32.to_bits());
    assert_eq!(b.feedback[1..3], [3.0f32.to_bits(); 2]);

    let (_, shader) = select(&image_b, sampler_b, view_b, BorderSwizzle::Unsupported);
    assert_eq!(shader.shader_mapping, Some(view_b.mapping));
    assert_eq!(shader.border, Some((0x1fac, false)));
    assert_eq!(shader.feedback, b.feedback);
    let (_, from_image) = select(&image_b, sampler_b, view_b, BorderSwizzle::Image);
    assert_eq!(from_image.border, shader.border);
    assert_eq!(from_image.shader_mapping, None);
    assert_eq!(old.0, (0, None));
    assert_eq!(old.1.key, Key::ssharp(&[0, 0, 1 << 26, 0], false, None));
    assert_eq!(select(&uncounted, [0, 0, 1 << 26, 0], ordinary, BorderSwizzle::Sampler), old);
}

struct DepthView {
    surface: Surface,
    memory: vk::DeviceMemory,
}

impl DepthView {
    fn new(base: u64) -> Self {
        let c = gvk::ctx();
        let extent = vk::Extent3D { width: 1, height: 1, depth: 1 };
        let aspect = vk::ImageAspectFlags::DEPTH;
        let usage = vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED;
        unsafe {
            let image = c
                .device
                .create_image(
                    &vk::ImageCreateInfo::default()
                        .image_type(vk::ImageType::TYPE_2D)
                        .format(TEST_FORMAT)
                        .extent(extent)
                        .mip_levels(1)
                        .array_layers(LAYERS)
                        .samples(vk::SampleCountFlags::TYPE_1)
                        .usage(usage),
                    None,
                )
                .unwrap();
            let req = c.device.get_image_memory_requirements(image);
            let ty = c.memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL).unwrap();
            let memory = c
                .device
                .allocate_memory(
                    &vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(ty),
                    None,
                )
                .unwrap();
            c.device.bind_image_memory(image, memory, 0).unwrap();
            let view = c
                .device
                .create_image_view(
                    &vk::ImageViewCreateInfo::default()
                        .image(image)
                        .view_type(vk::ImageViewType::TYPE_2D_ARRAY)
                        .format(TEST_FORMAT)
                        .subresource_range(depth_range()),
                    None,
                )
                .unwrap();
            Self {
                surface: Surface {
                    base,
                    image,
                    view,
                    format: TEST_FORMAT,
                    extent,
                    aspect,
                    image_aspect: aspect,
                },
                memory,
            }
        }
    }
}

impl Drop for DepthView {
    fn drop(&mut self) {
        let d = &gvk::ctx().device;
        unsafe {
            d.destroy_image_view(self.surface.view, None);
            d.destroy_image(self.surface.image, None);
            d.free_memory(self.memory, None);
        }
    }
}

fn depth_range() -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange::default()
        .aspect_mask(vk::ImageAspectFlags::DEPTH)
        .level_count(1)
        .layer_count(LAYERS)
}

/// Gather all four layers using Q's ordinary and comparison forms. The writer
/// also varies comparison mode and image selection. I/S add the original mask
/// and companion shaders and their ordered inputs. I/T/W add dynamic lookup.
#[test]
fn gap_gpu_comparison_sampler() {
    let _device = crate::mem::test_state::DEVICE.lock();
    gvk::init().expect("Vulkan device for Package Q");
    let errors = gvk::VALIDATION_ERRORS.load(std::sync::atomic::Ordering::Relaxed);
    let c = gvk::ctx();
    let d = &c.device;
    let caps = rres_sampler::native_caps(c);
    let mut feature = vk::FormatProperties3::default();
    unsafe {
        c.instance.get_physical_device_format_properties2(
            c.pdev,
            TEST_FORMAT,
            &mut vk::FormatProperties2::default().push_next(&mut feature),
        );
    }
    let report = (*crate::gpu::offer::shader_current().or_else(crate::gpu::offer::current).unwrap()).clone();
    let profile = DeviceProfile {
        offer: report,
        modes: crate::gpu::offer_modes::Modes::NONE,
        enabled: [1].as_slice().into(),
        upscaler: Default::default(),
        shaders: ShaderBackend::Pipelines,
        bindings: BindingBackend::Sets,
    };
    let first = DepthView::new(0x1000);
    let second = DepthView::new(0x2000);
    let id = |surface: Surface| ImageId { logical: surface.base, incarnation: 1 };
    assert_eq!(
        active_depth_version(id(first.surface), first.surface, Evidence::Missing("read_before_write"))
            .err(),
        Some("read_before_write"),
    );
    let mut samplers = Vec::new();
    let cases = [(LESS, first.surface), (ALWAYS, first.surface), (LESS, second.surface)];
    let bindings_for_case = cases.map(|(compare, surface)| {
        let words = [compare | 0x92, 0, 1 << 26, 0];
        let state = native_sampler::state_for(words, false, caps, SampleUses::default()).unwrap();
        let key = Key::ssharp(&words, false, None);
        let cache = std::cell::RefCell::new(&mut samplers);
        let slots = SamplerSlots {
            caps,
            uses: SampleUses::default(),
            prepared: None,
            selected: SamplingView {
                image: id(surface),
                surface,
                mapping: MAP,
                ty: vk::ImageViewType::TYPE_2D_ARRAY,
                samples: vk::SampleCountFlags::TYPE_1,
                features: feature.optimal_tiling_features,
                border_swizzle: false,
            },
            slot: |_: Key, state| {
                let mut cache = cache.borrow_mut();
                let sampler = native_sampler::with_create_info(
                    state,
                    caps,
                    TextureFiltering::Game,
                    None,
                    false,
                    |info| unsafe { d.create_sampler(info, None) }.map_err(|_| "fixture_sampler_create"),
                )?;
                cache.push(sampler);
                Ok(Value { index: cache.len() as u32, binding: 0, class: 0, dim: 0, layout_ok: 1 })
            },
        };
        let pair = slots.pair(&profile, id(surface), surface, MAP, key, state).unwrap();
        let comparison = Key { purpose: Purpose::CompareSampler, ..key };
        let wrong = if surface == first.surface { second.surface } else { first.surface };
        assert_eq!(
            selected_sampler(&pair, comparison, id(wrong), wrong, MAP),
            Err("compare_sampler_view_unresolved")
        );
        assert_eq!(
            selected_sampler(&pair, key, id(surface), surface, MAP),
            Ok(Comparison::Native(pair.ordinary))
        );
        let Comparison::Native(value) =
            selected_sampler(&pair, comparison, id(surface), surface, MAP).unwrap()
        else {
            panic!("expected a native depth sampler");
        };
        let cache = cache.borrow();
        (cache[pair.ordinary.index as usize - 1], cache[value.index as usize - 1], surface.view)
    });
    let (ordinary, _, view) = bindings_for_case[0];
    let images = [
        (ordinary, view),
        (bindings_for_case[0].1, view),
        (bindings_for_case[1].1, view),
        (bindings_for_case[2].1, bindings_for_case[2].2),
    ];
    let result = sample_on_device(c, &images, [&first, &second]);
    for sampler in samplers {
        unsafe { d.destroy_sampler(sampler, None) };
    }
    drop((first, second));
    assert_eq!(gvk::VALIDATION_ERRORS.load(std::sync::atomic::Ordering::Relaxed), errors);
    assert_eq!(result, [[0.0, 0.25], [4.0, 0.25], [0.0, 0.25], [4.0, 0.25], [4.0, 0.25], [4.0, 0.25]]);
}

fn sample_on_device(
    c: &gvk::Ctx,
    images: &[(vk::Sampler, vk::ImageView); 4],
    depths: [&DepthView; 2],
) -> [[f32; 2]; SAMPLE_CASES] {
    use vk::{AccessFlags2 as Access, PipelineStageFlags2 as Stage};
    const INPUT_WORDS: usize = SAMPLE_CASES * 2;
    const SIZE: u64 = (INPUT_WORDS * 2 * size_of::<u32>()) as u64;
    let d = &c.device;
    unsafe {
        let (buffer, memory, pointer) = c.host_buffer(SIZE, vk::BufferUsageFlags::STORAGE_BUFFER).unwrap();
        std::ptr::write_bytes(pointer, 0xff, SIZE as usize);
        let types = [vk::DescriptorType::COMBINED_IMAGE_SAMPLER; 4]
            .into_iter()
            .chain([vk::DescriptorType::STORAGE_BUFFER]);
        let bindings: Vec<_> = types
            .enumerate()
            .map(|(binding, ty)| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(binding as u32)
                    .descriptor_type(ty)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();
        let set_layouts = [d
            .create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )
            .unwrap()];
        let sizes = [
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(4),
            vk::DescriptorPoolSize::default().ty(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1),
        ];
        let pool = d
            .create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(&sizes),
                None,
            )
            .unwrap();
        let sets = d
            .allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&set_layouts),
            )
            .unwrap();
        let info = images.map(|(sampler, view)| {
            [vk::DescriptorImageInfo::default().sampler(sampler).image_view(view).image_layout(DEPTH_LAYOUT)]
        });
        let buf_info = [vk::DescriptorBufferInfo::default().buffer(buffer).range(SIZE)];
        let mut writes: Vec<_> = info
            .iter()
            .enumerate()
            .map(|(binding, image)| {
                vk::WriteDescriptorSet::default()
                    .dst_set(sets[0])
                    .dst_binding(binding as u32)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(image)
            })
            .collect();
        writes.push(
            vk::WriteDescriptorSet::default()
                .dst_set(sets[0])
                .dst_binding(4)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&buf_info),
        );
        d.update_descriptor_sets(&writes, &[]);
        let layout = d
            .create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts), None)
            .unwrap();
        let module = d
            .work_shader_module(
                &vk::ShaderModuleCreateInfo::default().code(&sample_shader()),
                None,
                Site::Test,
            )
            .unwrap();
        let recipes = [c"write_inputs", c"main"].map(|name| {
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(module)
                .name(name);
            vk::ComputePipelineCreateInfo::default().layout(layout).stage(stage)
        });
        let pipelines =
            d.work_compute_pipelines(vk::PipelineCache::null(), &recipes, None, Site::Test).unwrap();

        let commands = d
            .create_command_pool(
                &vk::CommandPoolCreateInfo::default().queue_family_index(c.queue_family),
                None,
            )
            .unwrap();
        let cbs = d
            .allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default().command_pool(commands).command_buffer_count(1),
            )
            .unwrap();
        let cmd = cbs[0];
        d.begin_command_buffer(
            cmd,
            &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
        )
        .unwrap();
        for (depth, values) in depths.into_iter().zip([[0.25, 0.75, 0.25, 0.75], [0.75; 4]]) {
            let image = depth.surface.image;
            let transition = vk::ImageMemoryBarrier2::default()
                .image(image)
                .subresource_range(depth_range())
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED);
            let clear = [transition
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                .dst_stage_mask(Stage::CLEAR)
                .dst_access_mask(Access::TRANSFER_WRITE)];
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&clear));
            for (layer, depth) in values.into_iter().enumerate() {
                d.cmd_clear_depth_stencil_image(
                    cmd,
                    image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &vk::ClearDepthStencilValue { depth, stencil: 0 },
                    &[depth_range().base_array_layer(layer as u32).layer_count(1)],
                );
            }
            let sample = [transition
                .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                .new_layout(DEPTH_LAYOUT)
                .src_stage_mask(Stage::CLEAR)
                .src_access_mask(Access::TRANSFER_WRITE)
                .dst_stage_mask(Stage::COMPUTE_SHADER)
                .dst_access_mask(Access::SHADER_SAMPLED_READ)];
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&sample));
        }
        d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, layout, 0, &sets, &[]);
        d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipelines[0]);
        d.cmd_dispatch(cmd, SAMPLE_CASES as u32, 1, 1);
        let ready = [vk::MemoryBarrier2::default()
            .src_stage_mask(Stage::COMPUTE_SHADER)
            .src_access_mask(Access::SHADER_STORAGE_WRITE)
            .dst_stage_mask(Stage::COMPUTE_SHADER)
            .dst_access_mask(Access::SHADER_STORAGE_READ | Access::SHADER_STORAGE_WRITE)];
        d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&ready));
        d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipelines[1]);
        d.cmd_dispatch(cmd, SAMPLE_CASES as u32, 1, 1);
        let done = [vk::MemoryBarrier2::default()
            .src_stage_mask(Stage::COMPUTE_SHADER)
            .src_access_mask(Access::SHADER_STORAGE_WRITE)
            .dst_stage_mask(Stage::HOST)
            .dst_access_mask(Access::HOST_READ)];
        d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&done));
        d.end_command_buffer(cmd).unwrap();
        {
            let queue = c.queue.lock();
            d.queue_submit(*queue, &[vk::SubmitInfo::default().command_buffers(&cbs)], vk::Fence::null())
                .unwrap();
            d.queue_wait_idle(*queue).unwrap();
        }
        let values = std::slice::from_raw_parts(pointer.cast::<f32>().add(INPUT_WORDS), INPUT_WORDS);
        let result = std::array::from_fn(|i| [values[2 * i], values[2 * i + 1]]);
        d.destroy_command_pool(commands, None);
        for pipeline in pipelines {
            d.destroy_pipeline(pipeline, None);
        }
        d.destroy_shader_module(module, None);
        d.destroy_pipeline_layout(layout, None);
        d.destroy_descriptor_pool(pool, None);
        d.destroy_descriptor_set_layout(set_layouts[0], None);
        d.unmap_memory(memory);
        d.destroy_buffer(buffer, None);
        d.free_memory(memory, None);
        result
    }
}

fn sample_shader() -> Vec<u32> {
    use rspirv::{
        binary::Assemble,
        dr::{Builder, Operand as O},
        spirv::*,
    };
    let mut b = Builder::new();
    b.set_version(1, 3);
    b.capability(Capability::Shader);
    b.memory_model(AddressingModel::Logical, MemoryModel::GLSL450);
    let void = b.type_void();
    let boolean = b.type_bool();
    let uint = b.type_int(32, 0);
    let float = b.type_float(32, None);
    let v3 = b.type_vector(float, 3);
    let v4 = b.type_vector(float, 4);
    let v3u = b.type_vector(uint, 3);
    let pointer = b.type_pointer(None, StorageClass::Input, v3u);
    let gid = b.variable(pointer, None, StorageClass::Input, None);
    b.decorate(gid, Decoration::BuiltIn, [O::BuiltIn(BuiltIn::GlobalInvocationId)]);
    let array = b.type_runtime_array(uint);
    b.decorate(array, Decoration::ArrayStride, [O::LiteralBit32(4)]);
    let block = b.type_struct([array]);
    b.decorate(block, Decoration::Block, []);
    b.member_decorate(block, 0, Decoration::Offset, [O::LiteralBit32(0)]);
    let block_ptr = b.type_pointer(None, StorageClass::StorageBuffer, block);
    let word_ptr = b.type_pointer(None, StorageClass::StorageBuffer, uint);
    let buffer = b.variable(block_ptr, None, StorageClass::StorageBuffer, None);
    b.decorate(buffer, Decoration::DescriptorSet, [O::LiteralBit32(0)]);
    b.decorate(buffer, Decoration::Binding, [O::LiteralBit32(4)]);
    let textures = [0, 1, 1, 1].map(|depth| {
        let image = b.type_image(float, Dim::Dim2D, depth, 1, 0, 1, ImageFormat::Unknown, None);
        let sampled = b.type_sampled_image(image);
        let ptr = b.type_pointer(None, StorageClass::UniformConstant, sampled);
        (sampled, b.variable(ptr, None, StorageClass::UniformConstant, None))
    });
    for (binding, &(_, var)) in textures.iter().enumerate() {
        b.decorate(var, Decoration::DescriptorSet, [O::LiteralBit32(0)]);
        b.decorate(var, Decoration::Binding, [O::LiteralBit32(binding as u32)]);
    }
    let [zero, one, two, four, five, output_base, invalid] =
        [0, 1, 2, LAYERS, LAYERS + 1, (SAMPLE_CASES * 2) as u32, u32::MAX].map(|n| b.constant_bit32(uint, n));
    let half = b.constant_bit32(float, 0.5f32.to_bits());
    let lod = b.constant_bit32(float, 0);
    let fone = b.constant_bit32(float, 1.0f32.to_bits());
    let ones = b.constant_composite(v4, [fone; 4]);
    let fty = b.type_function(void, []);
    let less_word = b.constant_bit32(uint, LESS);
    let always_word = b.constant_bit32(uint, ALWAYS);
    let writer = b.begin_function(void, None, FunctionControl::NONE, fty).unwrap();
    b.begin_block(None).unwrap();
    let lane = b.load(v3u, None, gid, None, []).unwrap();
    let x = b.composite_extract(uint, None, lane, [0]).unwrap();
    let input = b.i_mul(uint, None, x, two).unwrap();
    let next = b.i_add(uint, None, input, one).unwrap();
    let destination = b.access_chain(word_ptr, None, buffer, [zero, input]).unwrap();
    let image = b.access_chain(word_ptr, None, buffer, [zero, next]).unwrap();
    let change_function = b.i_equal(boolean, None, x, four).unwrap();
    let change_view = b.i_equal(boolean, None, x, five).unwrap();
    let word = b.select(uint, None, change_function, always_word, less_word).unwrap();
    let selected_view = b.select(uint, None, change_view, one, zero).unwrap();
    b.store(destination, word, None, []).unwrap();
    b.store(image, selected_view, None, []).unwrap();
    b.ret().unwrap();
    b.end_function().unwrap();
    b.entry_point(ExecutionModel::GLCompute, writer, "write_inputs", [gid]);
    b.execution_mode(writer, ExecutionMode::LocalSize, [1, 1, 1]);
    let entry = b.begin_function(void, None, FunctionControl::NONE, fty).unwrap();
    b.begin_block(None).unwrap();
    let lane = b.load(v3u, None, gid, None, []).unwrap();
    let x = b.composite_extract(uint, None, lane, [0]).unwrap();
    let input = b.i_mul(uint, None, x, two).unwrap();
    let next = b.i_add(uint, None, input, one).unwrap();
    let source = b.access_chain(word_ptr, None, buffer, [zero, input]).unwrap();
    let view = b.access_chain(word_ptr, None, buffer, [zero, next]).unwrap();
    let compare = b.load(uint, None, source, None, []).unwrap();
    let view = b.load(uint, None, view, None, []).unwrap();
    let selection = b.bitwise_or(uint, None, compare, view).unwrap();
    let layer = b.u_mod(uint, None, x, four).unwrap();
    let layer = b.convert_u_to_f(float, None, layer).unwrap();
    let coord = b.composite_construct(v3, None, [half, half, layer]).unwrap();
    let ordinary_coord = b.composite_construct(v3, None, [half, half, lod]).unwrap();
    let output = b.i_add(uint, None, input, output_base).unwrap();
    let compared = b.access_chain(word_ptr, None, buffer, [zero, output]).unwrap();
    let [merge, unexpected, less, always, other_view] = std::array::from_fn(|_| b.id());
    b.selection_merge(merge, SelectionControl::NONE).unwrap();
    b.switch(
        selection,
        unexpected,
        [
            (O::LiteralBit32(LESS), less),
            (O::LiteralBit32(ALWAYS), always),
            (O::LiteralBit32(LESS | 1), other_view),
        ],
    )
    .unwrap();
    b.begin_block(Some(unexpected)).unwrap();
    b.store(compared, invalid, None, []).unwrap();
    b.branch(merge).unwrap();
    for ((ty, texture), branch) in textures[1..].iter().copied().zip([less, always, other_view]) {
        b.begin_block(Some(branch)).unwrap();
        let sampler = b.load(ty, None, texture, None, []).unwrap();
        let gather = b.image_dref_gather(v4, None, sampler, coord, half, None, []).unwrap();
        let result = b.dot(float, None, gather, ones).unwrap();
        let bits = b.bitcast(uint, None, result).unwrap();
        b.store(compared, bits, None, []).unwrap();
        b.branch(merge).unwrap();
    }
    b.begin_block(Some(merge)).unwrap();
    let (ty, texture) = textures[0];
    let sampler = b.load(ty, None, texture, None, []).unwrap();
    let ordinary =
        b.image_sample_explicit_lod(v4, None, sampler, ordinary_coord, ImageOperands::LOD, [O::IdRef(lod)]).unwrap();
    let value = b.composite_extract(float, None, ordinary, [0]).unwrap();
    let bits = b.bitcast(uint, None, value).unwrap();
    let output = b.i_add(uint, None, output, one).unwrap();
    let ordinary = b.access_chain(word_ptr, None, buffer, [zero, output]).unwrap();
    b.store(ordinary, bits, None, []).unwrap();
    b.ret().unwrap();
    b.end_function().unwrap();
    b.entry_point(ExecutionModel::GLCompute, entry, "main", [gid]);
    b.execution_mode(entry, ExecutionMode::LocalSize, [1, 1, 1]);
    b.module().assemble()
}
