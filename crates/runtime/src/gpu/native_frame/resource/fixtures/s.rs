use super::super::{
    BindingBackend, DeviceProfile, PreparedShader, ShaderBackend, ShaderPreparation,
};
use crate::gpu::native_frame::{bindless, native_shader::NativeShaderPreparation};
use crate::gpu::native_pass::direct::store::compute::{ComputeRegs, native_spec};
use crate::gpu::{
    offer::{Offer, Report},
    offer_modes, shaders,
    spirv_code::FloatFacts,
    vk as gvk,
};
use ash::vk;
use rdna::translate::{self as tr, Spec};

const POISON: u32 = 0xa5a5_a5a5;
const OUTPUT_WORDS: usize = 96;

fn profile(lanes: u32) -> DeviceProfile {
    let mut report = Report::everything();
    report.limits.subgroup_size = lanes;
    report.limits.min_subgroup_size = lanes;
    report.limits.max_subgroup_size = lanes;
    report.features.maximal_reconvergence = false;
    if lanes == 0 {
        report.limits.subgroup_supported_stages = vk::ShaderStageFlags::empty();
        report.limits.subgroup_supported_operations = vk::SubgroupFeatureFlags::empty();
    }
    let offer = Offer::from_report(report);
    let facts = FloatFacts {
        shader: FloatFacts::INT64,
        ..FloatFacts::NONE
    };
    DeviceProfile {
        modes: offer_modes::modes(&offer, &facts),
        offer,
        enabled: vec![1].into(),
        upscaler: Default::default(),
        shaders: ShaderBackend::Pipelines,
        bindings: BindingBackend::Indexed,
    }
}

fn spec() -> Spec {
    let regs = ComputeRegs {
        num_thread: [8, 8, 1],
        rsrc1: 0,
        rsrc2: (4 << 1) | (1 << 11),
    };
    let mut spec = native_spec(
        &regs,
        true,
        vec![tr::ResSpec::Buffer {
            format: 0,
            dst_sel: 0,
        }],
    );
    spec.addresses = true;
    spec.bindless = true;
    spec.sgpr_ubo = 0;
    spec.partial_tail = true;
    spec.float_mode = None; // The fixture has integer instructions only.
    spec
}

fn lane_program() -> Vec<u32> {
    let store = rdna::tables::MUBUF
        .iter()
        .find(|(_, name)| *name == "buffer_store_dword")
        .unwrap()
        .0 as u32;
    vec![
        // Give lane zero a distinguishable value for the empty-EXEC read.
        0x25 << 25 | 5 << 17 | 1 << 9 | 130, // v5 = v1 + 2
        // EXEC keeps y >= 5. In both launch shapes its first bit is
        // above lane 31. Lane 32 still exists but is outside EXEC.
        0x7c00_0000 | 0xd3 << 17 | 1 << 9 | 133,
        // v_readlane_b32 s4, v0, 32 reads the inactive invocation.
        0xd400_0000 | 0x360 << 16 | 4,
        256 | 160 << 9,
        // v_readfirstlane_b32 s5, v1 reads 5 from the upper half.
        0x7e00_0000 | 5 << 17 | 2 << 9 | 257,
        // Empty EXEC: v_readfirstlane_b32 s6, v5 reads 2 from lane zero.
        0xbe80_0000 | 126 << 16 | 4 << 8 | 128,
        0x7e00_0000 | 6 << 17 | 2 << 9 | 261,
        // Re-enable EXEC to prove that tail work items remain absent.
        0xbe80_0000 | 126 << 16 | 4 << 8 | 193,
        // v_mov_b32_dpp v6, v0, quad_perm:[0,0,0,0], fetch-inactive.
        0x7e00_0000 | 6 << 17 | 1 << 9 | 250,
        1 << 18 | 0xf << 24 | 0xf << 28,
        // v3 = 4 * (8 * v1 + v0); v4 = s4 + s5 + s6 + v6.
        0x1a << 25 | 3 << 17 | 1 << 9 | 131,
        0x25 << 25 | 3 << 17 | 259,
        0x1a << 25 | 3 << 17 | 3 << 9 | 130,
        0x7e00_0000 | 4 << 17 | 1 << 9 | 5,
        0x25 << 25 | 4 << 17 | 4 << 9 | 4,
        0x25 << 25 | 4 << 17 | 4 << 9 | 6,
        0x25 << 25 | 4 << 17 | 4 << 9 | 262,
        // buffer_store_dword v4, v3, s[0:3], 0 offen.
        0x38 << 26 | store << 18 | 1 << 12,
        3 | 4 << 8 | 128 << 24,
        0xbf81_0000,
    ]
}

#[test]
fn native_lowering_prepared_lanes_and_identity() {
    let words = lane_program();
    let code = rdna::decode_native_program(&words).unwrap();
    let spec = spec();
    let plan = std::sync::Arc::new(rdna::analysis::analyze_native(
        &code,
        spec.user_sgprs,
        spec.user_base,
        &tr::spec_seeds(&spec),
    ));
    assert!(plan.errors.is_empty(), "{:?}", plan.errors);
    let legacy = tr::translate_for_subgroup(&code, &plan, &spec, 16).unwrap();
    assert!(
        legacy
            .warnings
            .iter()
            .any(|warning| warning.contains("subgroup_below_guest_wave"))
    );
    let preparation = NativeShaderPreparation;
    let narrow = preparation
        .prepare(&profile(16), &code, plan.clone(), spec.clone())
        .unwrap();
    let no_subgroups = preparation
        .prepare(&profile(0), &code, plan.clone(), spec.clone())
        .unwrap();
    assert_ne!(narrow.device, no_subgroups.device);
    assert_eq!(narrow.out.spirv, no_subgroups.out.spirv);
    let half_wave = preparation
        .prepare(&profile(32), &code, plan.clone(), spec.clone())
        .unwrap();
    assert_eq!(half_wave.out.spirv, narrow.out.spirv);
    for lanes in [64, 128] {
        let device = profile(lanes);
        let route = device.modes.lowering_profile(&device.offer, spec.stage);
        let native = rdna::native_lowering::lower(&code, &plan, spec.clone(), route).unwrap();
        assert_eq!(native.output.group_padded_lanes, lanes - 64);
        assert_eq!(
            rdna::native_lowering::shared_bytes(&native.output.spirv),
            Ok(0)
        );
    }
    assert!(narrow.out.partial_tail);
    assert_eq!(
        rdna::native_lowering::shared_bytes(&narrow.out.spirv),
        Ok((65 + 64) * 4)
    );
    let hash = shaders::hash_words(&words);
    let prepared =
        NativeShaderPreparation::prepare_words(&profile(16), &words, hash, spec.clone()).unwrap();
    assert_eq!(prepared.key, narrow.key);
    assert_eq!(
        NativeShaderPreparation::prepare_words(&profile(16), &words, hash ^ 1, spec.clone())
            .err()
            .unwrap()
            .name,
        "native_shader_code_hash_mismatch",
    );
    let mut instrumented = spec;
    instrumented.write_marks = true;
    assert_eq!(
        preparation
            .prepare(&profile(16), &code, plan, instrumented)
            .err(),
        Some("native_shader_instrumented_spec"),
    );
}

#[test]
fn native_lowering_checks_numeric_modes_only_where_the_module_uses_them() {
    let mut spec = spec();
    spec.cs_local_size = [1; 3];
    spec.partial_tail = false;
    spec.resources.clear();
    let integer = [0x7e00_0281, 0xbf81_0000]; // v_mov_b32 v0, 1
    let floats = [0x06_04_00f2, 0xbf81_0000]; // v_add_f32 v2, 1.0, v0
    let device = profile(0);
    assert_eq!(
        NativeShaderPreparation::prepare_words(
            &device,
            &floats,
            shaders::hash_words(&floats),
            spec.clone()
        )
        .err()
        .unwrap()
        .name,
        tr::floatmode::refusal::HEADER_MISSING,
    );
    spec.float_mode = tr::floatmode::FloatMode::from_word(1);
    let module = NativeShaderPreparation::prepare_words(
        &device,
        &integer,
        shaders::hash_words(&integer),
        spec.clone(),
    )
    .unwrap();
    assert!(tr::floatmode::read_marker(&module.out.spirv).is_none());
    spec.float_mode = tr::floatmode::FloatMode::from_word(0);

    let mut device = device;
    let facts = FloatFacts {
        snz: 2,
        rte: 2,
        shader: FloatFacts::INT64,
        ..FloatFacts::NONE
    };
    device.modes = offer_modes::modes(&device.offer, &facts);
    assert_eq!(
        NativeShaderPreparation::prepare_words(
            &device,
            &floats,
            shaders::hash_words(&floats),
            spec.clone()
        )
        .err()
        .unwrap()
        .name,
        tr::floatmode::refusal::DENORM_UNOFFERED,
    );
    let facts = FloatFacts { flush: 2, ..facts };
    device.modes = offer_modes::modes(&device.offer, &facts);
    let module = NativeShaderPreparation::prepare_words(
        &device,
        &floats,
        shaders::hash_words(&floats),
        spec,
    )
    .unwrap();
    assert_eq!(
        tr::floatmode::read_marker(&module.out.spirv)
            .unwrap()
            .0
            .denorm32(),
        0
    );
    let module = rspirv::dr::load_words(&module.out.spirv).unwrap();
    assert!(module.execution_modes.iter().any(|instruction| {
        instruction.operands.get(1)
            == Some(&rspirv::dr::Operand::ExecutionMode(
                rspirv::spirv::ExecutionMode::DenormFlushToZero,
            ))
    }));
}

#[test]
fn native_lowering_proves_the_reachable_instruction_extent() {
    // Jump over the first end to the only reachable end.
    let words = [0xbf82_0001, 0xbf81_0000, 0xbf81_0000];
    let mut spec = spec();
    spec.cs_local_size = [1; 3];
    spec.partial_tail = false;
    spec.resources.clear();
    let device = profile(0);
    NativeShaderPreparation::prepare_words(
        &device,
        &words,
        shaders::hash_words(&words),
        spec.clone(),
    )
    .unwrap();
    let prefix = &words[..2];
    let refused =
        NativeShaderPreparation::prepare_words(&device, prefix, shaders::hash_words(prefix), spec)
            .err()
            .unwrap();
    assert_eq!(refused.name, "native_shader_program_extent_unproved");
    assert!(refused.detail.contains("0x8"), "{}", refused.detail);
}

/// Exercise the prepared module in one dispatch per launch shape. Read back
/// every output word, including the columns and rows with no work item.
#[test]
fn wave3_partial_group() {
    let words = lane_program();
    let prepared = NativeShaderPreparation::prepare_words(
        &profile(16),
        &words,
        shaders::hash_words(&words),
        spec(),
    )
    .unwrap();
    gvk::init().expect("partial workgroup fixture requires Vulkan");
    let c = gvk::ctx();
    assert!(c.device_addresses);
    for (partial, width, fill) in [(0, 8, 7), (7, 7, 11)] {
        let output = dispatch(c, &prepared, partial);
        let expected = std::array::from_fn(|i| {
            let (x, y) = (i % 8, i / 8);
            if y >= 8 || x >= width {
                return POISON;
            }
            let packed = y * width + x;
            fill + ((packed / 4 * 4) % width) as u32
        });
        assert_eq!(output, expected, "partial-count word {partial}");
    }
}

fn dispatch(c: &gvk::Ctx, shader: &PreparedShader, partial: u32) -> [u32; OUTPUT_WORDS] {
    let output = AddressBuffer::new(c, OUTPUT_WORDS);
    let zero = AddressBuffer::new(c, 1024);
    let ring = AddressBuffer::new(c, 16 * 1024);
    let sgprs = AddressBuffer::new(c, tr::sgpr_data_dwords_bindless(&shader.plan) as usize + 64);
    let info = tr::res_info_offset(&shader.plan) as usize;
    let address = tr::addr_info_offset(&shader.plan) as usize;
    let base = address + tr::ADDR_HEADER_DWORDS as usize;
    output.write(0, &[POISON; OUTPUT_WORDS]);
    sgprs.write(info, &[0, 4, 0, u32::MAX]);
    sgprs.write(address, &[zero.address as u32, (zero.address >> 32) as u32]);
    sgprs.write(
        base,
        &[
            output.address as u32,
            (output.address >> 32) as u32,
            (OUTPUT_WORDS * 4) as u32,
            u32::MAX,
            0,
        ],
    );

    let table = bindless::table().expect("bindless table");
    let layouts = [table.layout];
    let sets = [table.set];
    let mut push = [0u8; bindless::PUSH_BYTES as usize];
    push[4..8].copy_from_slice(&partial.to_le_bytes());
    push[16..24].copy_from_slice(&ring.address.to_le_bytes());
    push[24..32].copy_from_slice(&sgprs.address.to_le_bytes());
    let dev = &c.device;
    // SAFETY: the host ranges are coherent. Submit, make the writes visible
    // to the host, then wait before reading or freeing the buffers.
    unsafe {
        let module = dev
            .create_shader_module(
                &vk::ShaderModuleCreateInfo::default().code(&shader.out.spirv),
                None,
            )
            .unwrap();
        let layout = dev
            .create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&layouts)
                    .push_constant_ranges(&bindless::PUSH_RANGE),
                None,
            )
            .unwrap();
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(c"main");
        let info = vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(layout);
        let pipeline = dev
            .create_compute_pipelines(vk::PipelineCache::null(), &[info], None)
            .map_err(|(_, err)| err)
            .unwrap()[0];
        let pool = dev
            .create_command_pool(
                &vk::CommandPoolCreateInfo::default().queue_family_index(c.queue_family),
                None,
            )
            .unwrap();
        let cb = dev
            .allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .command_buffer_count(1),
            )
            .unwrap()[0];
        dev.begin_command_buffer(
            cb,
            &vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
        )
        .unwrap();
        dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipeline);
        dev.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, layout, 0, &sets, &[]);
        dev.cmd_push_constants(cb, layout, bindless::PUSH_RANGE[0].stage_flags, 0, &push);
        dev.cmd_dispatch(cb, 1, 1, 1);
        let barrier = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags::HOST_READ);
        dev.cmd_pipeline_barrier(
            cb,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::PipelineStageFlags::HOST,
            vk::DependencyFlags::empty(),
            &[barrier],
            &[],
            &[],
        );
        dev.end_command_buffer(cb).unwrap();
        let buffers = [cb];
        let queue = c.queue.lock();
        dev.queue_submit(
            *queue,
            &[vk::SubmitInfo::default().command_buffers(&buffers)],
            vk::Fence::null(),
        )
        .unwrap();
        dev.queue_wait_idle(*queue).unwrap();
        drop(queue);
        dev.destroy_command_pool(pool, None);
        dev.destroy_pipeline(pipeline, None);
        dev.destroy_pipeline_layout(layout, None);
        dev.destroy_shader_module(module, None);
        std::array::from_fn(|i| output.ptr.add(i).read())
    }
}

struct AddressBuffer<'a> {
    context: &'a gvk::Ctx,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    ptr: *mut u32,
    words: usize,
    address: u64,
}

impl<'a> AddressBuffer<'a> {
    fn new(context: &'a gvk::Ctx, words: usize) -> Self {
        let (buffer, memory, ptr) = context
            .host_buffer((words * 4) as u64, vk::BufferUsageFlags::STORAGE_BUFFER)
            .unwrap();
        let address = context.buffer_address(buffer);
        assert_ne!(address, 0);
        unsafe { std::ptr::write_bytes(ptr, 0, 4 * words) };
        Self {
            context,
            buffer,
            memory,
            ptr: ptr.cast(),
            words,
            address,
        }
    }

    fn write(&self, at: usize, words: &[u32]) {
        assert!(at + words.len() <= self.words);
        unsafe { std::ptr::copy_nonoverlapping(words.as_ptr(), self.ptr.add(at), words.len()) };
    }
}

impl Drop for AddressBuffer<'_> {
    fn drop(&mut self) {
        unsafe {
            self.context.device.unmap_memory(self.memory);
            self.context.device.destroy_buffer(self.buffer, None);
            self.context.device.free_memory(self.memory, None);
        }
    }
}
