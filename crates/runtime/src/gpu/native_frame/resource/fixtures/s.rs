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

fn image_inst(name: &str, dim: u32, mask: u32, image: u32, sampler: u32, dst: u32) -> [u32; 2] {
    let opcode = rdna::tables::MIMG
        .iter()
        .find(|(_, op)| *op == name)
        .unwrap()
        .0 as u32;
    [
        0xf000_0000 | (opcode & 0x7f) << 18 | opcode >> 7 | mask << 8 | dim << 3,
        dst << 8 | (image / 4) << 16 | (sampler / 4) << 21,
    ]
}

fn image_spec(depth: bool, dim: tr::ImageDim) -> tr::ResSpec {
    tr::ResSpec::Image {
        dim,
        class: tr::NumClass::Float,
        depth,
    }
}

fn image_fixture_spec() -> Spec {
    let mut spec = spec();
    spec.user_sgprs = 28;
    spec.cs_local_size = [1; 3];
    spec.partial_tail = false;
    spec.float_mode = tr::floatmode::FloatMode::from_word(0);
    spec
}

fn analyze_fixture(code: &[rdna::Inst], spec: &Spec) -> std::sync::Arc<rdna::analysis::Plan> {
    let plan = rdna::analysis::analyze_native(
        code,
        spec.user_sgprs,
        spec.user_base,
        &tr::spec_seeds(spec),
    );
    assert!(plan.errors.is_empty(), "{:?}", plan.errors);
    plan.into()
}

fn image_profile() -> DeviceProfile {
    let mut profile = profile(0);
    let facts = FloatFacts {
        snz: 2,
        rte: 2,
        flush: 2,
        shader: FloatFacts::INT64,
        ..FloatFacts::NONE
    };
    profile.modes = offer_modes::modes(&profile.offer, &facts);
    profile
}

fn spirv_ops(shader: &PreparedShader, op: rspirv::spirv::Op) -> usize {
    let module = rspirv::dr::load_words(&shader.out.spirv).unwrap();
    module
        .functions
        .iter()
        .flat_map(|f| &f.blocks)
        .flat_map(|b| &b.instructions)
        .filter(|inst| inst.class.opcode == op)
        .count()
}

#[test]
fn package_s_shadow_reach_keeps_required_depth_and_store() {
    use rdna::native_lowering::{CommandInputs, specialize_image_accesses};
    use rspirv::spirv::Op;

    // The opening trace's depth-load, compare-to-zero, EXEC branch and
    // independent output store. The four saved split words are controls.
    let words = [
        vec![0x7e00_02f2, 0x7e02_02f2], // Mask defaults to (1, 1).
        image_inst("image_load", 1, 1, 0, 0, 2).to_vec(),
        vec![0x7c3a_0480, 0xbf88_000a], // v_cmpx_neq_f32, s_cbranch_execz.
        vec![
            0xbf04_8018,
            0xbf85_0008, // s_cmp_lt_i32 s24, 0; s_cbranch_scc1.
            0xbf04_8019,
            0xbf85_0006,
            0xbf04_801a,
            0xbf85_0004,
            0xbf04_801b,
            0xbf85_0002,
        ],
        image_inst("image_gather4_c", 5, 1, 8, 28, 0).to_vec(),
        vec![0xbefe_04c1], // Restore EXEC for the independent mask store.
        image_inst("image_store", 1, 3, 16, 0, 0).to_vec(),
        vec![0xbf81_0000],
    ]
    .concat();
    let code = rdna::decode_native_program(&words).unwrap();
    let mut spec = image_fixture_spec();
    spec.user_sgprs = 32;
    let plan = analyze_fixture(&code, &spec);
    let gather_pc = code
        .iter()
        .find(|inst| inst.base_name() == Some("image_gather4_c"))
        .unwrap()
        .pc;
    let compared = plan.inst_res[&gather_pc].0;
    spec.resources = plan
        .resources
        .iter()
        .enumerate()
        .map(|(index, resource)| match resource.kind {
            rdna::analysis::ResKind::Sampler => tr::ResSpec::Sampler,
            _ if index == compared => image_spec(true, tr::ImageDim::D2Array),
            _ => image_spec(false, tr::ImageDim::D2),
        })
        .collect();
    struct Inputs {
        depth: Option<f32>,
        splits: [f32; 4],
    }
    impl CommandInputs for Inputs {
        fn user_word(&self, word: u16) -> Option<u32> {
            self.splits
                .get(usize::from(word.checked_sub(24)?))
                .map(|v| v.to_bits())
        }
        fn uniform_image_load(&self, _: u32, _: usize, _: u32) -> Option<u32> {
            self.depth.map(f32::to_bits)
        }
    }
    let title = [-10000.0; 4];
    let gameplay = [
        f32::from_bits(0x40a6_c623),
        f32::from_bits(0x41a3_661f),
        f32::from_bits(0x4279_fe3d),
        f32::from_bits(0x4375_4428),
    ];
    let device = image_profile();
    let normal =
        NativeShaderPreparation::prepare_decoded(&device, &code, plan.clone(), spec.clone())
            .unwrap();
    assert_eq!(spirv_ops(&normal, Op::ImageDrefGather), 1);
    let inactive = NativeShaderPreparation::prepare_for_command(
        &device,
        &code,
        &plan,
        &spec,
        &Inputs {
            depth: Some(0.0),
            splits: title,
        },
    )
    .unwrap()
    .unwrap();
    assert_eq!(spirv_ops(&inactive, Op::ImageDrefGather), 0);
    assert_eq!(spirv_ops(&inactive, Op::ImageFetch), 1);
    assert_eq!(spirv_ops(&inactive, Op::ImageWrite), 1);
    assert_eq!(inactive.plan.resources.len(), 2);
    assert_ne!(inactive.key, normal.key);
    for depth in [None, Some(0.25), Some(f32::NAN)] {
        assert!(
            specialize_image_accesses(
                &code,
                &plan,
                &spec,
                &Inputs {
                    depth,
                    splits: gameplay
                }
            )
            .is_none()
        );
    }
    assert!(
        specialize_image_accesses(
            &code,
            &plan,
            &spec,
            &Inputs {
                depth: None,
                splits: title
            }
        )
        .is_none()
    );
}

#[test]
fn package_s_selected_feedback_uses_both_bindings_and_preserves_ordinary_samples() {
    use tr::lodfeed as lod;

    let words = [
        vec![0x7e00_02f0, 0x7e02_02f0, 0x7e04_02f0], // Coordinates and explicit LOD = 0.5.
        image_inst("image_sample_l", 1, 1, 0, 8, 4).to_vec(),
        image_inst("image_sample_l", 1, 1, 12, 20, 5).to_vec(),
        vec![0xbf81_0000],
    ]
    .concat();
    let code = rdna::decode_native_program(&words).unwrap();
    let mut spec = image_fixture_spec();
    spec.lod_stats = true;
    let plan = analyze_fixture(&code, &spec);
    let (selected, sampler) = plan.inst_res[&12];
    let sampler = sampler.unwrap();
    let (ordinary, ordinary_sampler) = plan.inst_res[&20];
    let ordinary_sampler = ordinary_sampler.unwrap();
    spec.resources = plan
        .resources
        .iter()
        .map(|resource| {
            if resource.kind == rdna::analysis::ResKind::Sampler {
                tr::ResSpec::Sampler
            } else {
                image_spec(false, tr::ImageDim::D2)
            }
        })
        .collect();
    let device = image_profile();
    let (shader, layout) = NativeShaderPreparation::prepare_selected_feedback(
        &device,
        &code,
        plan,
        spec,
        &[(selected, sampler)],
    )
    .unwrap();
    assert_eq!(
        layout.rows,
        [lod::SelectedPair {
            image: selected,
            sampler,
            comparison: false
        }]
    );
    assert_eq!(
        spirv_ops(&shader, rspirv::spirv::Op::ImageSampleExplicitLod),
        2
    );

    gvk::init().expect("selected feedback fixture requires Vulkan");
    let c = gvk::ctx();
    let images = FeedbackViews::new(c);
    let feed = AddressBuffer::new(c, lod::FEED_DWORDS as usize);
    let records = AddressBuffer::new(
        c,
        (lod::SELECTED_ROW_DWORDS + lod::SELECTED_RECORD_DWORDS) as usize,
    );
    let ring = AddressBuffer::new(c, 16 * 1024);
    let selected_at = lod::selected_feed_offset(&shader.plan) as usize;
    let sgprs = AddressBuffer::new(c, selected_at + lod::SELECTED_FEED_DWORDS as usize);
    let bind = tr::bind_info_offset(&shader.plan) as usize;
    let info = tr::res_info_offset(&shader.plan) as usize;
    let sampler_info = [
        lod::sampler_info(0.0, 0.0, 0.0, 1.0, true),
        lod::sampler_info(0.0, 1.0, 1.0, 1.0, true),
    ];
    let initialize = || {
        let mut data = [0; lod::FEED_DWORDS as usize];
        data[..lod::FEED_BANKS as usize].fill(lod::NO_MIP);
        feed.write(0, &data);
    };
    let select = |choice: usize, record_choice: usize| {
        sgprs.write(bind + 2 * selected, &[images.slots[choice]]);
        sgprs.write(bind + 2 * sampler, &[images.sampler_slots[choice]]);
        records.write(
            2,
            &lod::selected_record(
                images.slots[record_choice],
                images.sampler_slots[record_choice],
                lod::info_word(
                    11 + record_choice as u32,
                    record_choice as u32,
                    3 - record_choice as u32,
                    0,
                ),
                sampler_info[record_choice],
            ),
        );
    };
    records.write(0, &[0, 1]);
    sgprs.write(
        selected_at,
        &[records.address as u32, (records.address >> 32) as u32, 1],
    );
    sgprs.write(
        selected_at - 2,
        &[feed.address as u32, (feed.address >> 32) as u32],
    );
    sgprs.write(bind + 2 * ordinary, &[images.slots[0]]);
    sgprs.write(bind + 2 * ordinary_sampler, &[images.sampler_slots[0]]);
    sgprs.write(info + 4 * ordinary, &[lod::info_word(9, 0, 3, 0)]);
    sgprs.write(info + 4 * ordinary_sampler, &sampler_info[0]);

    for (choice, record_choice) in [(0, 0), (1, 1), (1, 0)] {
        initialize();
        select(choice, record_choice);
        dispatch_sgprs(c, &shader, &sgprs, &ring, 0, |cb| {
            if choice == 0 {
                images.initialize(cb);
            }
        });
        let read = |word| unsafe { feed.ptr.add(word as usize).read() };
        assert_eq!(read(9), 0);
        assert_eq!(read(lod::FEED_COUNTS_AT + 9), 1);
        for (index, level) in [(0, 0), (1, 2)] {
            let bank = 11 + index as u32;
            let valid = choice == index && choice == record_choice;
            assert_eq!(read(bank), if valid { level } else { lod::NO_MIP });
            assert_eq!(read(lod::FEED_COUNTS_AT + bank), u32::from(valid));
        }
        assert_eq!(
            read(lod::FEED_TAINT_AT),
            if choice == record_choice {
                0
            } else {
                lod::TAINT_DEVICE
            }
        );
    }
}

struct FeedbackViews<'a> {
    c: &'a gvk::Ctx,
    image: vk::Image,
    memory: vk::DeviceMemory,
    views: [vk::ImageView; 2],
    slots: [u32; 2],
    sampler_slots: [u32; 2],
}

impl<'a> FeedbackViews<'a> {
    fn new(c: &'a gvk::Ctx) -> Self {
        let dev = &c.device;
        let format = vk::Format::R8G8B8A8_UNORM;
        let info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .extent(vk::Extent3D {
                width: 4,
                height: 4,
                depth: 1,
            })
            .format(format)
            .mip_levels(3)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .usage(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST);
        unsafe {
            let image = dev.create_image(&info, None).unwrap();
            let memory = c
                .alloc(
                    dev.get_image_memory_requirements(image),
                    vk::MemoryPropertyFlags::DEVICE_LOCAL,
                )
                .unwrap();
            dev.bind_image_memory(image, memory, 0).unwrap();
            let views = std::array::from_fn(|base| {
                dev.create_image_view(
                    &vk::ImageViewCreateInfo::default()
                        .image(image)
                        .view_type(vk::ImageViewType::TYPE_2D)
                        .format(format)
                        .subresource_range(Self::range(base as u32)),
                    None,
                )
                .unwrap()
            });
            let mut table = bindless::table().unwrap();
            let binding = tr::bindless_sampled_binding(0, tr::NumClass::Float);
            let slots = views.map(|view| {
                table
                    .sampled(
                        view,
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                        binding,
                        None,
                    )
                    .unwrap()
                    .index
            });
            // The bindless sampler cache retains sampler slots for the test
            // device's lifetime. Reuse these two handles across fixture runs.
            static SAMPLERS: std::sync::OnceLock<[vk::Sampler; 2]> = std::sync::OnceLock::new();
            let samplers = SAMPLERS.get_or_init(|| {
                std::array::from_fn(|level| {
                    let level = level as f32;
                    dev.create_sampler(
                        &vk::SamplerCreateInfo::default()
                            .min_lod(level)
                            .max_lod(level),
                        None,
                    )
                    .unwrap()
                })
            });
            let sampler_slots = samplers.map(|sampler| table.sampler(sampler, None).unwrap().index);
            Self {
                c,
                image,
                memory,
                views,
                slots,
                sampler_slots,
            }
        }
    }

    fn range(base: u32) -> vk::ImageSubresourceRange {
        vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .base_mip_level(base)
            .level_count(3 - base)
            .layer_count(1)
    }

    fn initialize(&self, cb: vk::CommandBuffer) {
        let dev = &self.c.device;
        let range = Self::range(0);
        let barrier = |old, new, src, dst| {
            vk::ImageMemoryBarrier::default()
                .image(self.image)
                .subresource_range(range)
                .old_layout(old)
                .new_layout(new)
                .src_access_mask(src)
                .dst_access_mask(dst)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        };
        let transfer = vk::ImageLayout::TRANSFER_DST_OPTIMAL;
        unsafe {
            dev.cmd_pipeline_barrier(
                cb,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[barrier(
                    vk::ImageLayout::UNDEFINED,
                    transfer,
                    vk::AccessFlags::empty(),
                    vk::AccessFlags::TRANSFER_WRITE,
                )],
            );
            dev.cmd_clear_color_image(
                cb,
                self.image,
                transfer,
                &vk::ClearColorValue { float32: [0.25; 4] },
                &[range],
            );
            dev.cmd_pipeline_barrier(
                cb,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[barrier(
                    transfer,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::AccessFlags::SHADER_READ,
                )],
            );
        }
    }
}

impl Drop for FeedbackViews<'_> {
    fn drop(&mut self) {
        let mut table = bindless::table().unwrap();
        let dev = &self.c.device;
        for view in self.views {
            table.release_view(view);
            unsafe {
                dev.destroy_image_view(view, None);
            }
        }
        unsafe {
            dev.destroy_image(self.image, None);
            dev.free_memory(self.memory, None);
        }
    }
}

/// Exercise the prepared module in one dispatch per launch shape. Read back
/// every output word, including the columns and rows with no work item.
#[test]
fn wave3_partial_group() {
    let _device = crate::mem::test_state::DEVICE.lock();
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

    dispatch_sgprs(c, shader, &sgprs, &ring, partial, |_| {});
    std::array::from_fn(|i| unsafe { output.ptr.add(i).read() })
}

fn dispatch_sgprs(
    c: &gvk::Ctx,
    shader: &PreparedShader,
    sgprs: &AddressBuffer<'_>,
    ring: &AddressBuffer<'_>,
    partial: u32,
    before: impl FnOnce(vk::CommandBuffer),
) {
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
        before(cb);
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
