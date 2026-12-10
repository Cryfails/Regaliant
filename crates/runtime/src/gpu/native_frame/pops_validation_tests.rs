//! Device test of primitive ordered pixel shading as the pixel interlock (`Spec::pops_interlock`, cgshdspecpops): the game's own POPS begin
//! sequence and end translate to a pixel module that declares `PixelInterlockOrderedEXT` (SPV_EXT_fragment_shader_interlock), and the graphics
//! pipeline made of it (with a translated vertex stage, the engine's bindless layout and push range, the process's own device with the
//! interlock feature enabled where it is offered) is created with the Khronos validation layer loaded and reports no error.
//!
//! The test is `#[ignore]`d: it needs a Vulkan device that offers `fragmentShaderPixelInterlock` and the validation layer. Run it alone
//! (the device context is the process's):
//!
//! `VK_ADD_LAYER_PATH=<folder of VkLayer_khronos_validation.json> DS_VK_VALIDATION=1 cargo test -p dsport pops_validation -- --ignored`
//!
//! A machine without the layer, without a device or without the interlock fails (never passes empty): the point of the test is the layer's
//! answer, so "no layer" is not "no error".

use crate::gpu::native_frame::bindless;
use crate::gpu::native_frame::stagedecode::{common_spec_of, DeviceFacts};
use crate::gpu::native_pass::direct::work::{DeviceWork, Site};
use crate::gpu::vk as gvk;
use ash::vk;
use rdna::tables::{Table, SOP1, SOP2, SOPC, SOPK, SOPP};
use rdna::translate::{self as tr, Stage};
use std::sync::atomic::Ordering;

/// The game's primitive ordered pixel code (Mesa's POPS documentation: test the "did overlap" bit, write the POPS packer register, remap the
/// wave ids, poll `src_pops_exiting_wave_id` with `s_sleep`, the section, the ORDERED_PS_DONE message, the end), as `rdna`'s own translation
/// test builds it.
fn pops_program() -> Vec<u32> {
    let op = |t: Table, n: &str| t.iter().find(|(_, x)| x.split('/').next() == Some(n)).unwrap().0 as u32;
    let sopc = |o: &str, a: u32, b: u32| (0x17E << 23) | (op(SOPC, o) << 16) | (b << 8) | a;
    let sopp = |o: &str, imm: u32| (0x17F << 23) | (op(SOPP, o) << 16) | (imm & 0xFFFF);
    let sop1 = |o: &str, d: u32, a: u32| (0x17D << 23) | (d << 16) | (op(SOP1, o) << 8) | a;
    let sop2 = |o: &str, d: u32, a: u32, b: u32| (2 << 30) | (op(SOP2, o) << 23) | (d << 16) | (b << 8) | a;
    let sopk = |o: &str, d: u32, imm: u32| (0xB << 28) | (op(SOPK, o) << 23) | (d << 16) | imm;
    // User data 0: s0 = prim_mask, s1 = the collision wave id, s2 = the quad overlap word.
    let (coll, quad) = (1, 2);
    vec![
        sopc("s_bitcmp1_b32", coll, 128 + 31),
        sopp("s_cbranch_scc0", 8),
        sopk("s_setreg_b32", coll, 25 | (2 << 11)),
        sop1("s_not_b32", 10, coll),
        sop2("s_lshr_b32", 11, coll, 128 + 16),
        sop2("s_add_i32", 11, 11, 10),
        sopp("s_sleep", 0xFFFF),
        sop2("s_add_i32", 12, 239, 10),
        sopc("s_cmp_gt_u32", 12, 11),
        sopp("s_cbranch_scc0", 0xFFFC),
        sop1("s_mov_b32", 13, quad),
        sopp("s_sendmsg", 7),
        0xbf81_0000,
    ]
}

/// The translated module of `words` as the stage `stage` (bindless, by address; the engine's own option set).
fn module(words: &[u32], stage: Stage, pops: bool) -> Vec<u32> {
    let code = rdna::decode_program(words).expect("program decodes");
    let plan = rdna::analysis::analyze(&code, 0, 0);
    let mut spec = common_spec_of(&DeviceFacts::default(), stage);
    spec.bindless = true;
    spec.addresses = true;
    spec.pops_interlock = pops;
    if stage == Stage::Fragment {
        spec.cs_rsrc2 = tr::RSRC2_LOAD_COLLISION_WAVEID | tr::RSRC2_LOAD_INTRAWAVE_COLLISION;
    }
    let out = tr::translate(&code, &plan, &spec).expect("the program translates");
    assert!(out.warnings.is_empty(), "{stage:?}: {:?}", out.warnings);
    out.spirv
}

/// The pipeline of a vertex stage and a pixel stage under the engine's bindless layout, no attachments (the pixel stage writes none).
fn pipeline(c: &gvk::Ctx, vertex: &[u32], pixel: &[u32]) -> vk::Pipeline {
    let table = bindless::table().expect("the bindless table");
    unsafe {
        let vm = c.device.work_shader_module(&vk::ShaderModuleCreateInfo::default().code(vertex), None, Site::Test).expect("vertex module");
        let fm = c.device.work_shader_module(&vk::ShaderModuleCreateInfo::default().code(pixel), None, Site::Test).expect("pixel module");
        let layouts = [table.layout];
        let layout = c.device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts).push_constant_ranges(&bindless::PUSH_RANGE), None).expect("pipeline layout");
        let mut sg = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default().required_subgroup_size(32);
        let mut sg2 = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default().required_subgroup_size(32);
        let mut vs = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::VERTEX).module(vm).name(c"main");
        if c.wants_subgroup32(vk::ShaderStageFlags::VERTEX) {
            vs = vs.push_next(&mut sg);
        }
        let mut fs = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::FRAGMENT).module(fm).name(c"main");
        if c.wants_subgroup32(vk::ShaderStageFlags::FRAGMENT) {
            fs = fs.push_next(&mut sg2);
        }
        let stages = [vs, fs];
        let vin = vk::PipelineVertexInputStateCreateInfo::default();
        let asm = vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let vp = vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissor_count(1);
        let rs = vk::PipelineRasterizationStateCreateInfo::default().polygon_mode(vk::PolygonMode::FILL).cull_mode(vk::CullModeFlags::NONE).line_width(1.0);
        let ms = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let dynamic = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        let dy = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic);
        let mut rendering = vk::PipelineRenderingCreateInfo::default();
        let info = vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vin)
            .input_assembly_state(&asm)
            .viewport_state(&vp)
            .rasterization_state(&rs)
            .multisample_state(&ms)
            .dynamic_state(&dy)
            .layout(layout)
            .push_next(&mut rendering);
        let pipe = c.device.work_graphics_pipelines(vk::PipelineCache::null(), &[info], None, Site::Test).map_err(|(_, e)| e).expect("graphics pipeline")[0];
        c.device.destroy_shader_module(vm, None);
        c.device.destroy_shader_module(fm, None);
        c.device.destroy_pipeline_layout(layout, None);
        pipe
    }
}

/// The pixel module of the game's POPS code under the pixel interlock creates its pipeline with the validation layer loaded and no error
/// reported; the plain-order module of the same code (the form where the device does not offer the interlock) is the control.
#[test]
#[ignore = "device test: needs the validation layer (VK_ADD_LAYER_PATH, DS_VK_VALIDATION=1) and a device with the pixel interlock; run alone with --ignored"]
fn a_pops_pixel_module_under_the_pixel_interlock_creates_its_pipeline_with_no_validation_error() {
    let _device = crate::mem::test_state::DEVICE.lock();
    // The layer is loaded by the engine's own instance creation (`DS_VK_VALIDATION`), before the process's first Vulkan call.
    if std::env::var_os("DS_VK_VALIDATION").is_none() {
        // SAFETY: set before the first Vulkan call of the test process (this test is run alone) and before any thread reads it.
        unsafe { std::env::set_var("DS_VK_VALIDATION", "1") };
    }
    gvk::init().expect("a Vulkan device");
    assert!(gvk::VALIDATION_ON.load(Ordering::Relaxed), "the Khronos validation layer is not loaded: set VK_ADD_LAYER_PATH to the folder of VkLayer_khronos_validation.json");
    let modes = crate::gpu::offer_modes::current();
    assert!(modes.pixel_interlock, "this device does not offer fragmentShaderPixelInterlock: nothing to validate");
    let c = gvk::ctx();
    let vertex = module(&[0xF800_0000 | (12 << 4) | 0xF | (1 << 11), 0x0302_0100, 0xBF81_0000], Stage::Vertex, false);
    let plain = module(&pops_program(), Stage::Fragment, false);
    let interlock = module(&pops_program(), Stage::Fragment, true);
    // (SPIR-V: execution mode 5366 PixelInterlockOrderedEXT, OpBeginInvocationInterlockEXT 5364, OpEndInvocationInterlockEXT 5365.)
    let count = |spirv: &[u32], op: u32| {
        let (mut n, mut i) = (0, 5);
        while i < spirv.len() {
            let (w, o) = ((spirv[i] >> 16) as usize, spirv[i] & 0xFFFF);
            n += usize::from(o == op);
            i += w.max(1);
        }
        n
    };
    assert_eq!((count(&interlock, 5364), count(&interlock, 5365)), (1, 1), "one critical section");
    assert_eq!((count(&plain, 5364), count(&plain, 5365)), (0, 0), "the plain order has none");
    let before = gvk::VALIDATION_ERRORS.load(Ordering::Relaxed);
    let control = pipeline(c, &vertex, &plain);
    assert_eq!(gvk::VALIDATION_ERRORS.load(Ordering::Relaxed), before, "the plain-order pipeline: the validation layer reported an error");
    let ordered = pipeline(c, &vertex, &interlock);
    assert_eq!(gvk::VALIDATION_ERRORS.load(Ordering::Relaxed), before, "the pixel interlock pipeline: the validation layer reported an error");
    unsafe {
        c.device.destroy_pipeline(control, None);
        c.device.destroy_pipeline(ordered, None);
    }
}
