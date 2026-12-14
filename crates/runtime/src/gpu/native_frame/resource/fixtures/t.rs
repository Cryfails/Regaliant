use super::super::{
    Batch, Comparison, DescriptorTables, DeviceNeeds, ImageId, Operation, SamplerPair,
    ShaderBackend, TableChange, Timeline, VersionId,
};
use crate::gpu::native_frame::{
    bindless::{self, Key, KeyIndex, Purpose, Slot, Value, VersionedTables},
    compute::{At, GuestRange},
    issue::seam::Surface,
    native_device, native_pipeline, resource_bindings,
    setpool::SetPool,
};
use crate::gpu::native_pass::rres_sampler::{SampleUses, SamplerCaps, decode_for};
use crate::gpu::{
    offer::{Offer, Report},
    offer_modes::Modes,
    vk as runtime_vk,
};
use ash::vk::{self, Handle};

fn operation(queue: usize, value: u64) -> Operation {
    Operation {
        at: At {
            queue: queue as u32,
            submit: value,
            packet: 16,
            seq: value,
        },
        batch: Batch {
            timeline: Timeline::Queue(queue),
            value,
        },
        recording: value,
        ordinal: 1,
    }
}

#[test]
fn gap_concurrent_table_versions() {
    if !crate::mem::test_state::isolated(concat!(module_path!(), "::gap_concurrent_table_versions")) {
        return;
    }
    let mut tables = VersionedTables::new().unwrap();
    let key = Key::tsharp(&[1; 8], Purpose::Sampled);
    let untouched = Key::tsharp(&[2; 8], Purpose::Sampled);
    let binding =
        bindless::binding_of_view(vk::ImageViewType::TYPE_2D, vk::Format::R8_UNORM, false).unwrap();
    let (dim, class) = bindless::array_dim_class(binding).unwrap();
    let value = |index| Value {
        index,
        binding,
        dim,
        class,
        layout_ok: 1,
    };
    let view = |key, index| TableChange::View {
        key,
        value: value(index),
        source: VersionId(index.into()),
    };
    let old_owner = operation(0, 1);
    let new_owner = operation(1, 1);
    let control_owner = operation(0, 2);
    let old = tables.publish_changes(old_owner, &[view(key, 1)]).unwrap();
    let control = tables
        .publish_changes(control_owner, &[view(untouched, 2)])
        .unwrap();
    let prior_reader = operation(1, 2).batch;
    let final_consumer = operation(0, 4).batch;
    tables.pin(key, old, prior_reader).unwrap();
    let new = tables.publish_changes(new_owner, &[view(key, 3)]).unwrap();
    assert_eq!((old.owner, new.owner), (old_owner, new_owner));
    assert_eq!(tables.current(untouched), Some(control));
    assert_eq!(tables.current(key), Some(new));
    assert_eq!(tables.view_source(key, old), Some(VersionId(1)));
    assert_eq!(tables.view_source(key, new), Some(VersionId(3)));

    // Record the second version first. The earlier reader uses the version
    // it pinned, even after a later version was recorded on another timeline.
    let mut second = tables
        .prepare_lookup(&[(key, new)], operation(0, 3).batch, operation(0, 3).batch)
        .unwrap();
    let mut first = tables
        .prepare_lookup(&[(key, old), (untouched, control)], prior_reader, final_consumer)
        .unwrap();
    assert_eq!((KeyIndex { mem: &mut second }).get(&key), Some(value(3)));
    assert_eq!((KeyIndex { mem: &mut second }).get(&untouched), None);
    assert_eq!((KeyIndex { mem: &mut first }).get(&key), Some(value(1)));
    assert_eq!(
        (KeyIndex { mem: &mut first }).get(&untouched),
        Some(value(2))
    );
    assert_eq!(
        tables.lookup_words(&[(key, old), (key, new)]),
        Err("descriptor_table_conflicting_versions")
    );

    verify_uploaded_versions(&first, &second);

    let old_slot = Slot { binding, index: 1 };
    tables.completed(operation(0, 3).batch).unwrap();
    tables.completed(new_owner.batch).unwrap();
    assert!(tables.retains(old_slot, Some(VersionId(1))));
    tables.completed(prior_reader).unwrap();
    assert!(tables.retains(old_slot, Some(VersionId(1))));
    tables.completed(final_consumer).unwrap();
    assert!(!tables.retains(old_slot, Some(VersionId(1))));
    assert_eq!(
        tables.lookup_words(&[(key, old)]),
        Err("descriptor_table_version_unavailable")
    );
    assert!(tables.retains(Slot { binding, index: 2 }, None));

    let pair = compare_pair();
    let [ordinary, comparison] = pair.keys().unwrap();
    let owner = operation(0, 5);
    assert_eq!(
        tables.publish_changes(
            owner,
            &[TableChange::Samplers(pair), TableChange::Samplers(pair)]
        ),
        Err("descriptor_table_duplicate_change")
    );
    assert_eq!(tables.current(ordinary), None);
    let paired = tables
        .publish_changes(owner, &[TableChange::Samplers(pair)])
        .unwrap();
    assert_eq!(tables.current(ordinary), Some(paired));
    assert_eq!(tables.current(comparison), Some(paired));
    assert_eq!(tables.sampler_pair(comparison, paired), Some(&pair));
    let resolver = operation(1, 3).batch;
    let consumer = operation(0, 7).batch;
    assert_eq!(
        tables.prepare_lookup(&[(comparison, paired)], operation(2, 1).batch, prior_reader),
        Err("descriptor_table_reader_invalid")
    );
    tables
        .prepare_lookup(&[(comparison, paired)], resolver, consumer)
        .unwrap();
    tables
        .publish_changes(
            operation(0, 6),
            &[TableChange::RemoveSamplers {
                ordinary,
                comparison,
            }],
        )
        .unwrap();
    assert_eq!(
        (tables.current(ordinary), tables.current(comparison)),
        (None, None)
    );
    tables.completed(owner.batch).unwrap();
    assert_eq!(tables.sampler_pair(comparison, paired), Some(&pair));
    assert_eq!(tables.sampler_pair(ordinary, paired), Some(&pair));
    tables.completed(resolver).unwrap();
    assert_eq!(tables.sampler_pair(comparison, paired), Some(&pair));
    assert_eq!(tables.sampler_pair(ordinary, paired), Some(&pair));
    tables.completed(consumer).unwrap();
    assert_eq!(tables.sampler_pair(comparison, paired), None);
    assert_eq!(tables.sampler_pair(ordinary, paired), None);
}

#[test]
fn ordered_stage_capture_keeps_geometry_declarations() {
    use crate::gpu::native_pass::direct::capture::{MemRead, StageRegistrationCapture, saved_header_with};

    const HEADER: u64 = 0x4000;
    const SH: u64 = HEADER + 0x60;
    const SEMANTICS: u64 = HEADER + 0x80;
    const PROGRAM: u64 = 0x10_1234_5600;
    struct Object([u8; 0xa0]);
    impl MemRead for Object {
        fn read(&mut self, addr: u64, out: &mut [u8]) -> Option<()> {
            let at = usize::try_from(addr.checked_sub(HEADER)?).ok()?;
            out.copy_from_slice(self.0.get(at..at.checked_add(out.len())?)?);
            Some(())
        }
    }

    let stage = |kind, program_lo: u32, output: Option<u32>| {
        let mut header = [0; 0xa0];
        let count = u16::from(output.is_some());
        header[0x40..0x44].copy_from_slice(&0xa0u32.to_le_bytes());
        header[0x56..0x58].copy_from_slice(&count.to_le_bytes());
        header[0x5a] = kind;
        header[0x5c] = 2;
        header[0x20..0x28].copy_from_slice(&SH.to_le_bytes());
        header[0x38..0x40].copy_from_slice(&SEMANTICS.to_le_bytes());
        let registers = [program_lo, (PROGRAM >> 8) as u32, program_lo + 1, (PROGRAM >> 40) as u32];
        for (bytes, word) in header[0x60..0x70].chunks_exact_mut(4).zip(registers) {
            bytes.copy_from_slice(&word.to_le_bytes());
        }
        if let Some(output) = output {
            header[0x80..0x84].copy_from_slice(&output.to_le_bytes());
        }
        Object(header)
    };
    let mut object = stage(2, 0xc8, None);
    let clip = StageRegistrationCapture::read(PROGRAM, 2, HEADER, &mut object).unwrap();
    assert_eq!(clip.clone().publish(0), Err("stage_registration_unproven"));
    let earlier = clip.publish(8).unwrap();
    assert_eq!(earlier.stage.header.len(), 0x1e + 16);

    // Reuse the address. The earlier draw keeps the header it reached.
    object = stage(6, 0x88, Some(0x0596));
    let later = StageRegistrationCapture::read(PROGRAM, 6, HEADER, &mut object).unwrap().publish(10).unwrap();
    assert_eq!((earlier.number, later.number), (8, 10));
    assert_eq!((earlier.stage.object, later.stage.object), (HEADER, HEADER));
    assert_eq!(&later.stage.header[0x1e + 16..], &0x0596u32.to_le_bytes());
    assert_eq!(&*later.stage.header, saved_header_with(HEADER, 0x88, &mut object).unwrap());
    assert_eq!(earlier.stage.header.len(), 0x1e + 16);
    assert_eq!(StageRegistrationCapture::read(PROGRAM, 2, HEADER, &mut object), Err("stage_registration_kind_differs"));
    assert_eq!(StageRegistrationCapture::read(PROGRAM + 256, 6, HEADER, &mut object), Err("shader_header_program_differs"));

    object.0[0x38..0x40].copy_from_slice(&(HEADER + 0xa0).to_le_bytes());
    assert_eq!(StageRegistrationCapture::read(PROGRAM, 6, HEADER, &mut object), Err("stage_registration_header_unreadable"));
    assert_eq!(&later.stage.header[0x1e + 16..], &0x0596u32.to_le_bytes());
}

#[test]
fn prepared_forms_use_the_selected_linked_specs() {
    use crate::gpu::native_frame::{forms, savedstore::SavedStore};
    use crate::gpu::native_pass::direct::store::startup::NativeStore;
    use rdna::translate::{MeshOut, Stage};

    let (store, [parameter, constant], vs_hash, ps_hash) = NativeStore::linked_form_fixture();
    let store = SavedStore::for_draw_test(store);
    let mut base = (*forms::tests::base()).clone();
    base.objects = Some(parameter);
    assert_eq!(store.linked_form_spec(&base, Stage::Fragment, ps_hash).unwrap().ps_inputs[0].constant(), None);
    let mesh = Stage::MeshGs(MeshOut::Triangles);
    assert_eq!(store.linked_form_spec(&base, mesh, vs_hash).unwrap().stage, mesh);
    assert!(store.linked_form_spec(&base, Stage::Vertex, vs_hash).is_none());

    base.objects = Some(constant);
    // First-stage and fragment handles may be reused. A derived form may
    // replace its fragment object while retaining the same prepared pair.
    base.pixel = Some(vk::ShaderEXT::from_raw(99));
    assert_eq!(store.linked_form_spec(&base, Stage::Fragment, ps_hash).unwrap().ps_inputs[0].constant(), Some(2));
    assert!(store.linked_form_spec(&base, Stage::Fragment, ps_hash + 1).is_none());

    base.objects.as_mut().unwrap().layout_generation += 1;
    assert!(store.linked_form_spec(&base, Stage::Fragment, ps_hash).is_none());
}

fn compare_pair() -> SamplerPair {
    let words = [3 << 12, 0, 0, 0];
    let caps = SamplerCaps {
        mirror_once: true,
        max_lod_bias: 16.,
        max_anisotropy: 16.,
        anisotropy: true,
        non_seamless: true,
    };
    let state = decode_for(words, false, caps, SampleUses::default()).unwrap();
    let aspect = vk::ImageAspectFlags::DEPTH;
    let ordinary = Value {
        index: 1,
        binding: rdna::translate::BINDLESS_SAMPLERS,
        dim: 0,
        class: 0,
        layout_ok: 1,
    };
    SamplerPair {
        key: Key::ssharp(&words, false, None),
        state,
        ordinary,
        comparison: Comparison::Native(Value {
            index: 2,
            ..ordinary
        }),
        image: ImageId {
            logical: 1,
            incarnation: 1,
        },
        view: Surface {
            base: 128,
            image: vk::Image::from_raw(1),
            view: vk::ImageView::from_raw(2),
            format: vk::Format::D32_SFLOAT,
            extent: vk::Extent3D {
                width: 2,
                height: 2,
                depth: 1,
            },
            aspect,
            image_aspect: aspect,
        },
        mapping: [vk::ComponentSwizzle::IDENTITY; 4],
    }
}

fn verify_uploaded_versions(first: &[u32], second: &[u32]) {
    let _lock = crate::mem::test_state::DEVICE.lock();
    runtime_vk::init_native(&DeviceNeeds::default())
        .expect("Vulkan device for the table publication fixture");
    let c = runtime_vk::ctx();
    let next = c
        .compute
        .as_ref()
        .map(|q| (q.family, &q.queue))
        .or_else(|| c.present_queue.as_ref().map(|q| (c.queue_family, q)));
    if next.is_none() {
        eprintln!("descriptor table fixture: one physical queue, checking both recordings on it");
    }
    let (next_family, next_queue) = next.unwrap_or((c.queue_family, &c.queue));
    let uses = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST;
    unsafe {
        let d = &c.device;
        let record = |family, words: &[u32]| {
            let size = std::mem::size_of_val(words) as u64;
            let (buffer, memory, ptr) = c.host_buffer(size, uses).unwrap();
            let pool = d
                .create_command_pool(
                    &vk::CommandPoolCreateInfo::default().queue_family_index(family),
                    None,
                )
                .unwrap();
            let command = d
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(pool)
                        .command_buffer_count(1),
                )
                .unwrap()[0];
            d.begin_command_buffer(
                command,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
            .unwrap();
            let (address, cap) =
                bindless::record_lookup(d, command, buffer, 0, size, words).unwrap();
            assert_eq!(address, c.buffer_address(buffer));
            assert_eq!(cap as u64 * bindless::KEY_ENTRY_DWORDS as u64 * 4, size);
            let barriers = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                .dst_access_mask(vk::AccessFlags2::HOST_READ)];
            d.cmd_pipeline_barrier2(
                command,
                &vk::DependencyInfo::default().memory_barriers(&barriers),
            );
            d.end_command_buffer(command).unwrap();
            (pool, command, buffer, memory, ptr)
        };
        let later = record(c.queue_family, second);
        let earlier = record(next_family, first);
        let fences = [
            d.create_fence(&vk::FenceCreateInfo::default(), None)
                .unwrap(),
            d.create_fence(&vk::FenceCreateInfo::default(), None)
                .unwrap(),
        ];
        let submit = |queue, command, fence| {
            let commands = [vk::CommandBufferSubmitInfo::default().command_buffer(command)];
            d.queue_submit2(
                queue,
                &[vk::SubmitInfo2::default().command_buffer_infos(&commands)],
                fence,
            )
            .unwrap();
        };
        submit(*next_queue.lock(), earlier.1, fences[0]);
        submit(*c.queue.lock(), later.1, fences[1]);
        d.wait_for_fences(&fences, true, 5_000_000_000).unwrap();
        for ((pool, _, buffer, memory, ptr), expected) in [(earlier, first), (later, second)] {
            let words = std::slice::from_raw_parts(ptr.cast::<u32>(), expected.len()).to_vec();
            d.destroy_command_pool(pool, None);
            d.unmap_memory(memory);
            d.destroy_buffer(buffer, None);
            d.free_memory(memory, None);
            assert_eq!(words, expected);
        }
        for fence in fences {
            d.destroy_fence(fence, None);
        }
    }
}

#[test]
fn wave3_optional_feature_absent() {
    if !crate::mem::test_state::isolated(concat!(module_path!(), "::wave3_optional_feature_absent")) {
        return;
    }
    let report = Report::everything();
    let objects = report.shader_binary_uuid.map(|uuid| (uuid, 1));
    let profile = |objects, indexed| {
        native_device::profile(
            Offer::from_report(report.clone()),
            Modes::NONE,
            vec![1].into(),
            DeviceNeeds::default(),
            objects,
            indexed,
        )
    };
    let all = profile(objects, true);
    let no_objects = profile(None, true);
    let no_indexing = profile(objects, false);
    let fallback = profile(None, false);
    assert!(matches!(all.shaders, ShaderBackend::Objects { .. }));
    assert_eq!(no_objects.shaders, ShaderBackend::Pipelines);
    assert_eq!(no_indexing.shaders, all.shaders);
    assert_eq!(
        resource_bindings::backend(no_indexing.bindings, true),
        Err("bindless_unavailable")
    );
    assert_eq!(
        resource_bindings::backend(all.bindings, false),
        resource_bindings::backend(fallback.bindings, false)
    );
    assert_eq!(
        fallback.require_store(&all.identity().unwrap()),
        Err("store_device_identity_mismatch")
    );

    let _lock = crate::mem::test_state::DEVICE.lock();
    runtime_vk::init_native(&DeviceNeeds::default())
        .expect("Vulkan device for the conventional pipeline fixture");
    let c = runtime_vk::ctx();
    let actual = runtime_vk::device_profile().unwrap();
    let identity = actual.identity().unwrap();
    let words = storage_write(0x12ab_34cd);
    unsafe {
        let d = &c.device;
        let bindings = [vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::COMPUTE)];
        let set_layout = d
            .create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )
            .unwrap();
        let layouts = [set_layout];
        let layout = d
            .create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts),
                None,
            )
            .unwrap();
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .name(c"main");
        let info = vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(layout);
        assert_eq!(
            native_pipeline::compute(
                d,
                actual,
                vk::PipelineCache::null(),
                info,
                native_pipeline::StageCode {
                    identity: fallback.identity().unwrap(),
                    words: &words
                }
            ),
            Err("store_device_identity_mismatch")
        );
        let pipeline = native_pipeline::compute(
            d,
            actual,
            vk::PipelineCache::null(),
            info,
            native_pipeline::StageCode {
                identity,
                words: &words,
            },
        )
        .unwrap();
        let (buffer, memory, ptr) = c
            .host_buffer(4, vk::BufferUsageFlags::STORAGE_BUFFER)
            .unwrap();
        ptr.cast::<u32>().write(0);
        let mut pool = SetPool::default();
        let buffer_info = [vk::DescriptorBufferInfo::default().buffer(buffer).range(4)];
        let mut writes = [vk::WriteDescriptorSet::default()
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(&buffer_info)];
        let set = resource_bindings::material_set(&mut pool, set_layout, &mut writes).unwrap();
        dispatch(c, layout, set, |command| {
            d.cmd_bind_pipeline(command, vk::PipelineBindPoint::COMPUTE, pipeline)
        });
        let result = ptr.cast::<u32>().read();
        let same_material = c.direct.as_ref().map(|objects| {
            let bytes = std::slice::from_raw_parts(
                words.as_ptr().cast::<u8>(),
                std::mem::size_of_val(words.as_slice()),
            );
            let info = vk::ShaderCreateInfoEXT::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .code_type(vk::ShaderCodeTypeEXT::SPIRV)
                .code(bytes)
                .name(c"main")
                .set_layouts(&layouts);
            let shader = objects.shaders.create_shaders(&[info], None).unwrap()[0];
            ptr.cast::<u32>().write(0);
            dispatch(c, layout, set, |command| {
                objects.shaders.cmd_bind_shaders(
                    command,
                    &[vk::ShaderStageFlags::COMPUTE],
                    &[shader],
                );
            });
            objects.shaders.destroy_shader(shader, None);
            ptr.cast::<u32>().read()
        });
        d.destroy_pipeline(pipeline, None);
        drop(pool);
        d.destroy_pipeline_layout(layout, None);
        d.destroy_descriptor_set_layout(set_layout, None);
        d.unmap_memory(memory);
        d.destroy_buffer(buffer, None);
        d.free_memory(memory, None);
        assert_eq!(result, 0x12ab_34cd);
        if let Some(same_material) = same_material {
            assert_eq!(same_material, result);
        }
    }
}

unsafe fn dispatch(
    c: &runtime_vk::Ctx,
    layout: vk::PipelineLayout,
    set: vk::DescriptorSet,
    bind: impl FnOnce(vk::CommandBuffer),
) {
    let d = &c.device;
    unsafe {
        let pool = d
            .create_command_pool(
                &vk::CommandPoolCreateInfo::default().queue_family_index(c.queue_family),
                None,
            )
            .unwrap();
        let command = d
            .allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .command_buffer_count(1),
            )
            .unwrap()[0];
        let fence = d
            .create_fence(&vk::FenceCreateInfo::default(), None)
            .unwrap();
        d.begin_command_buffer(
            command,
            &vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
        )
        .unwrap();
        bind(command);
        d.cmd_bind_descriptor_sets(
            command,
            vk::PipelineBindPoint::COMPUTE,
            layout,
            0,
            &[set],
            &[],
        );
        d.cmd_dispatch(command, 1, 1, 1);
        let barriers = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::HOST)
            .dst_access_mask(vk::AccessFlags2::HOST_READ)];
        d.cmd_pipeline_barrier2(
            command,
            &vk::DependencyInfo::default().memory_barriers(&barriers),
        );
        d.end_command_buffer(command).unwrap();
        let commands = [vk::CommandBufferSubmitInfo::default().command_buffer(command)];
        d.queue_submit2(
            *c.queue.lock(),
            &[vk::SubmitInfo2::default().command_buffer_infos(&commands)],
            fence,
        )
        .unwrap();
        d.wait_for_fences(&[fence], true, 5_000_000_000).unwrap();
        d.destroy_fence(fence, None);
        d.destroy_command_pool(pool, None);
    }
}

fn storage_write(value: u32) -> Vec<u32> {
    use rspirv::{
        binary::Assemble,
        dr::{Builder, Operand},
        spirv::*,
    };
    let mut b = Builder::new();
    b.set_version(1, 4);
    b.capability(Capability::Shader);
    b.memory_model(AddressingModel::Logical, MemoryModel::GLSL450);
    let void = b.type_void();
    let uint = b.type_int(32, 0);
    let data = b.type_struct([uint]);
    b.decorate(data, Decoration::Block, []);
    b.member_decorate(data, 0, Decoration::Offset, [Operand::LiteralBit32(0)]);
    let data_ptr = b.type_pointer(None, StorageClass::StorageBuffer, data);
    let uint_ptr = b.type_pointer(None, StorageClass::StorageBuffer, uint);
    let output = b.variable(data_ptr, None, StorageClass::StorageBuffer, None);
    b.decorate(
        output,
        Decoration::DescriptorSet,
        [Operand::LiteralBit32(0)],
    );
    b.decorate(output, Decoration::Binding, [Operand::LiteralBit32(0)]);
    let zero = b.constant_bit32(uint, 0);
    let value = b.constant_bit32(uint, value);
    let ty = b.type_function(void, []);
    let main = b
        .begin_function(void, None, FunctionControl::NONE, ty)
        .unwrap();
    b.begin_block(None).unwrap();
    let location = b.access_chain(uint_ptr, None, output, [zero]).unwrap();
    b.store(location, value, None, []).unwrap();
    b.ret().unwrap();
    b.end_function().unwrap();
    b.entry_point(ExecutionModel::GLCompute, main, "main", [output]);
    b.execution_mode(main, ExecutionMode::LocalSize, [1, 1, 1]);
    b.module().assemble()
}

#[test]
fn ordered_binding_splits_only_at_real_mapped_boundaries() {
    use resource_bindings::{BufferRun, buffer_runs};
    let a = BufferRun {
        guest: GuestRange { base: 8, len: 4 },
        buffer: vk::Buffer::from_raw(1),
        offset: 20,
    };
    let b = BufferRun {
        guest: GuestRange { base: 12, len: 8 },
        buffer: vk::Buffer::from_raw(2),
        offset: 32,
    };
    let runs = [a, b];
    let split: Vec<_> = buffer_runs(GuestRange { base: 10, len: 6 }, &runs)
        .unwrap()
        .collect();
    assert_eq!(
        split,
        [
            BufferRun {
                guest: GuestRange { base: 10, len: 2 },
                offset: 22,
                ..a
            },
            BufferRun {
                guest: GuestRange { base: 12, len: 4 },
                ..b
            },
        ]
    );
    let unchanged = buffer_runs(a.guest, &runs).unwrap().collect::<Vec<_>>();
    assert_eq!(unchanged, [a]);
    assert_eq!(
        buffer_runs(GuestRange { base: 10, len: 6 }, &runs[..1]).err(),
        Some("arena_gap")
    );
}
