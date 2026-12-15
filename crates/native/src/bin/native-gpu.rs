//! `native-gpu <command>`: the native GPU layer's checks (N1).
//!
//! - `compile-time [--every N] [--kind cs] [<game folder>]`: makes the
//!   compute pipelines of every Nth distinct compute program of the game's
//!   shader library (native modules, `native::compile`) on one thread, with
//!   the NVIDIA driver's disk cache off, and reports the driver's times:
//!   the preparation's cost per program. Written to local-data/native/.
//! - `exec-check [--every N] [--max N] [<game folder>]`: runs every Nth
//!   distinct compute program that binds buffers only, one workgroup on
//!   synthetic memory (`native::check`), on the GPU through its native module
//!   and the record writer, and in the reference interpreter; compares the
//!   memory after both. Written to local-data/native/exec-check.txt.
//! - `exec-test [--every N] [--max N] [--hash <h,...>] [<game folder>]`: the
//!   executor's GPU side (`native::exec`) on the same synthetic memory: each
//!   program dispatched through the executor's mirror and record ring,
//!   directly and indirectly, against the interpreter.
//! - `replay-check <job file> [<game folder>]` (diagnosis): a dispatch the runtime's `native
//!   replay` wrote as a job file run again, every workgroup, on the GPU and in the interpreter
//!   (`native::check::replay_check`; `NATIVE_REPLAY_SPEC` changes its spec's switches).
//! - `mirror-test`: N1's sparse mirror, written and read back at scattered
//!   pages.
//! - `queue-overlap [groups]`: whether two Vulkan queues run compute work beside each other on
//!   this device (NATIVE-DESIGN.md 7m): a spin dispatch of a few workgroups timed alone, two one
//!   after the other on one queue, and two at once on two queues of the graphics family and on the
//!   graphics and the compute-only families.
//! - `gpu-load <percent> <seconds> [groups] [period ms] [dispatch ms] [MiB held]` (diagnosis):
//!   another process's work on the GPU, as a desktop program's would be: spin dispatches of ~1 ms
//!   (or `dispatch ms`) filling `percent` of each 16.7 ms (or `period ms`), for `seconds`, then
//!   it ends; with `MiB held`, that much video memory held and written once (the rainbow fault
//!   came in boots with the GPU ~25% busy from the user's programs, ~1.1 GB of video memory
//!   theirs, NATIVE-FINDINGS.md 2026-12-04 evening).
//! - `gather-bw [pages] [reps]` (diagnosis): the write-back gather's speed into imported host
//!   memory (`rdna::kernels::native_wb_gather`, every dword of `pages` pages marked), against a
//!   copy by the transfer path of the same bytes, whole and page by page, and the gather into a
//!   write-combined buffer: what the turn's ~26 MB of write-backs a flip could take (NATIVE-
//!   FINDINGS.md 2026-12-05).
//! - `mem-types` (diagnosis): the device's memory heaps and types, and the types each kind of
//!   the executor's resources may be put in (one in system memory when video memory is full needs
//!   a type without DEVICE_LOCAL among its bits).
//! - `image-test`: the executor's images: several formats, levels, layers
//!   and a 3D image written level by level and read back.
//! - `mark-time --hash <h> [--limit <s>] [--forms a,b] [<game folder>]`: the compute program
//!   with that hash (`shaderlib::hash_words`, the executor's names) translated plain and with
//!   each store-mark form (alone mode's exact write-backs), each in a child process: the
//!   module's words, blocks and capability lines and the driver's time to make its pipeline
//!   (the disk cache off), a form over the limit (60 s) ended. Modules written to
//!   local-data/native/marks/.
//! - `pipe-bench [--every N] [--max N] [--threads T] [<game folder>]` (NATIVE-DESIGN.md 9 step
//!   3): the ways a pipeline can be made, on every Nth distinct compute program of the library
//!   (native modules, at most `--max`): compiled with its binaries captured, then made from them
//!   on one thread and on T at once, then through a pipeline cache's data (a cache filled by
//!   compiling, its data given to a new cache); for each, the driver's time a pipeline and the
//!   host memory the process holds for each pipeline kept alive (its private bytes). Run with
//!   `DS_NATIVE_PBIN=1` (binaries on), and `DS_NATIVE_PBIN_INTERNAL=0` for the driver's own cache
//!   off; the driver's disk cache is off as for every command here.
//! - `pipe-stats --hash <h,...> [--forms plain,nolock,noguards,wavesg,nest,depth,smemwide,lean,groups,nogroups,perlane,votes,counts] [--spec <file>] [--local x,y,z] [--rsrc2 <hex>] [<game folder>]`
//!   (diagnosis): the compute programs with those hashes translated in each form (`nolock`:
//!   without lockstep mode, `noguards`: without lane-guard branches, `wavesg`: the wave as one
//!   subgroup, `nest`: blocks nested by dominators as the runtime has them, `lean`: the lean
//!   loads, `perlane`: translated per lane as main's list has the tiled lighting passes (the
//!   run's log names them, "translated per lane"), `votes`: per lane with EXEC branches per
//!   subgroup; the runtime's form `wavesg,nest,depth,lean`, with `perlane` or `votes` for the
//!   programs the log names; a comma list combines them, `+` between forms), each pipeline made with the
//!   driver's statistics captured
//!   (VK_KHR_pipeline_executable_properties): its registers, instructions and memory as the driver
//!   reports them, beside the module's words. The translator's forms judged without the game.
//!   `--ir`: the driver's internal representations of each pipeline too, as it gives them (on
//!   NVIDIA's driver its machine code), written to local-data/native/<hash>-<form>-ir<k>.txt.
//!   `--lines`: the modules with an `OpLine` before each instruction's operations (the line its
//!   address, the column its half). NVIDIA's driver gives no representations, but a pipeline made
//!   under Nsight Graphics leaves its machine code in `ucode.elf` (local-data/native-tools/
//!   sass.sh), whose line table then names each machine instruction's guest instruction.

use native::shaderlib;
use std::collections::HashSet;

fn main() {
    // (Before the driver loads: its pipeline cache on disk would hide compiles.)
    unsafe { std::env::set_var("__GL_SHADER_DISK_CACHE", "0") };
    let mut args = std::env::args().skip(1);
    let cmd = args.next().unwrap_or_default();
    let cwd = std::env::current_dir().expect("current directory");
    match cmd.as_str() {
        "compile-time" => compile_time(args.collect(), &cwd),
        "pipe-stats" => pipe_stats(args.collect(), &cwd),
        "exec-check" => native::check::exec_check(args.collect(), &cwd),
        "exec-test" => native::check::exec_test(args.collect(), &cwd),
        "replay-check" => native::check::replay_check(args.collect(), &cwd),
        "image-test" => native::check::image_test(),
        "emu-check" => native::check::emu_check(args.collect(), &cwd),
        "gfx-compile-time" => gfx_compile_time(args.collect(), &cwd),
        "mirror-test" => mirror_test(),
        "rop-test" => rop_test(),
        "mem-types" => mem_types(),
        "import-race" => import_race(args.next().and_then(|v| v.parse().ok()).unwrap_or(10.0), &args.next().unwrap_or_default(), args.next().and_then(|v| v.parse().ok()).unwrap_or(1024)),
        "host-mirror-test" => host_mirror_test(),
        "translate-prog" => translate_prog(args.collect()),
        "cross-lane-census" => cross_lane_census(args.collect()),
        "queue-overlap" => queue_overlap(args.next().and_then(|v| v.parse().ok()).unwrap_or(16)),
        "gpu-load" => {
            let pct: f64 = args.next().and_then(|v| v.parse().ok()).unwrap_or(25.0);
            let secs: f64 = args.next().and_then(|v| v.parse().ok()).unwrap_or(60.0);
            let groups: u32 = args.next().and_then(|v| v.parse().ok()).unwrap_or(128);
            let period: f64 = args.next().and_then(|v| v.parse().ok()).unwrap_or(1000.0 / 60.0);
            let each: f64 = args.next().and_then(|v| v.parse().ok()).unwrap_or(1.0);
            let hold: u64 = args.next().and_then(|v| v.parse().ok()).unwrap_or(0);
            gpu_load(pct, secs, groups, period, each, hold)
        }
        "mark-time" => mark_time(args.collect(), &cwd),
        "pipe-bench" => pipe_bench(args.collect(), &cwd),
        "gather-bw" => gather_bw(args.next().and_then(|v| v.parse().ok()).unwrap_or(1024), args.next().and_then(|v| v.parse().ok()).unwrap_or(20)),
        _ => {
            eprintln!("native-gpu compile-time [--every N] [<game folder>]");
            std::process::exit(2);
        }
    }
}

/// `rop-test`: how this device's colour output converts a value past a target format's largest
/// finite one (the bright lights' coloured noise, NATIVE-FINDINGS.md 2026-12-12): a pixel stage
/// writes a constant into a 4x1 R16G16B16A16_SFLOAT and B10G11R11_UFLOAT_PACK32 target, alone and
/// added (ONE, ONE) over a cleared value; the first texel's channels printed as read back.
fn rop_test() {
    use ash::vk;
    let entry = unsafe { ash::Entry::load() }.expect("Vulkan loader");
    let app = vk::ApplicationInfo::default().application_name(c"regaliant-native-test").api_version(vk::API_VERSION_1_3);
    let instance = unsafe { entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None) }.expect("instance");
    let pdevs = unsafe { instance.enumerate_physical_devices() }.expect("devices");
    let pick = pdevs.iter().copied().max_by_key(|&p| (unsafe { instance.get_physical_device_properties(p) }.device_type == vk::PhysicalDeviceType::DISCRETE_GPU) as u32).expect("a Vulkan device");
    let props = unsafe { instance.get_physical_device_properties(pick) };
    println!("device: {:?}, driver version {:#x}", unsafe { std::ffi::CStr::from_ptr(props.device_name.as_ptr()) }, props.driver_version);
    let fams = unsafe { instance.get_physical_device_queue_family_properties(pick) };
    let gfam = fams.iter().position(|f| f.queue_flags.contains(vk::QueueFlags::GRAPHICS)).expect("a graphics family") as u32;
    let prio = [1.0f32];
    let qinfo = [vk::DeviceQueueCreateInfo::default().queue_family_index(gfam).queue_priorities(&prio)];
    let mut f13 = vk::PhysicalDeviceVulkan13Features::default().dynamic_rendering(true).synchronization2(true);
    let device = unsafe { instance.create_device(pick, &vk::DeviceCreateInfo::default().queue_create_infos(&qinfo).push_next(&mut f13), None) }.expect("device");
    let queue = unsafe { device.get_device_queue(gfam, 0) };
    let mprops = unsafe { instance.get_physical_device_memory_properties(pick) };
    let memory = |req: vk::MemoryRequirements, want: vk::MemoryPropertyFlags| -> vk::DeviceMemory {
        let mt = (0..mprops.memory_type_count).find(|&i| req.memory_type_bits & (1 << i) != 0 && mprops.memory_types[i as usize].property_flags.contains(want)).expect("a memory type");
        unsafe { device.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(mt), None) }.expect("memory")
    };
    let buf = unsafe { device.create_buffer(&vk::BufferCreateInfo::default().size(4096).usage(vk::BufferUsageFlags::TRANSFER_DST), None) }.expect("buffer");
    let bmem = memory(unsafe { device.get_buffer_memory_requirements(buf) }, vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT);
    unsafe { device.bind_buffer_memory(buf, bmem, 0) }.expect("bind");
    let mapped = unsafe { device.map_memory(bmem, 0, 4096, vk::MemoryMapFlags::empty()) }.expect("map") as *const u8;
    let (vsw, fsw) = (rdna::kernels::rop_test_vs(), rdna::kernels::rop_test_fs());
    let vsm = unsafe { device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&vsw), None) }.expect("vertex module");
    let fsm = unsafe { device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&fsw), None) }.expect("pixel module");
    let pcr = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::FRAGMENT).offset(0).size(16)];
    let layout = unsafe { device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&pcr), None) }.expect("layout");
    let pool = unsafe { device.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(gfam).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER), None) }.expect("pool");
    let cb = unsafe { device.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1)) }.expect("command buffer")[0];
    let fence = unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }.expect("fence");
    let half = |h: u16| -> f32 {
        let (s, e, m) = ((h >> 15) as u32, ((h >> 10) & 31) as i32, (h & 0x3FF) as f32);
        let v = if e == 31 { if m == 0.0 { f32::INFINITY } else { f32::NAN } } else if e == 0 { m * 2f32.powi(-24) } else { (1.0 + m / 1024.0) * 2f32.powi(e - 15) };
        if s == 1 { -v } else { v }
    };
    let small = |bits: u32, mb: u32| -> f32 {
        let (e, m) = (((bits >> mb) & 31) as i32, (bits & ((1 << mb) - 1)) as f32);
        if e == 31 { if m == 0.0 { f32::INFINITY } else { f32::NAN } } else if e == 0 { m * 2f32.powi(-14 - mb as i32) } else { (1.0 + m / (1u32 << mb) as f32) * 2f32.powi(e - 15) }
    };
    // (Past the largest finite value, and in range between two values: 1 - 2^-13 lies between
    // the half below 1 and 1 (to nearest: 1, toward zero: 0.99951), 1 + 3 * 2^-12 between
    // 1.00049... and 1.00098 (to nearest: 1.00098, toward zero: 1); for the 11/10-bit floats
    // 0.999 (to nearest 1, toward zero 0.9922 and 0.9844) and 1.0117 (to nearest 1.0156, toward
    // zero 1.0078 and 1).)
    let formats = [
        (vk::Format::R16G16B16A16_SFLOAT, vec![65504.0f32, 65519.0, 65520.0, 66000.0, 70000.0, 1.0e6, f32::INFINITY, 1.0 - 2f32.powi(-13), 1.0 + 3.0 * 2f32.powi(-12), 2049.5, -0.99988]),
        (vk::Format::B10G11R11_UFLOAT_PACK32, vec![65024.0, 65200.0, 65279.0, 65281.0, 65504.0, 70000.0, f32::INFINITY, 0.999, 1.0117, 2049.5]),
    ];
    for (fmt, alone) in formats.iter().cloned() {
        let storage_ok = unsafe { instance.get_physical_device_format_properties(pick, fmt) }.optimal_tiling_features.contains(vk::FormatFeatureFlags::STORAGE_IMAGE);
        let img = unsafe {
            device.create_image(
                &vk::ImageCreateInfo::default().image_type(vk::ImageType::TYPE_2D).format(fmt).extent(vk::Extent3D { width: 4, height: 1, depth: 1 }).mip_levels(1).array_layers(1).samples(vk::SampleCountFlags::TYPE_1).tiling(vk::ImageTiling::OPTIMAL).usage(vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST | if storage_ok { vk::ImageUsageFlags::STORAGE } else { vk::ImageUsageFlags::empty() }),
                None,
            )
        }
        .expect("image");
        let imem = memory(unsafe { device.get_image_memory_requirements(img) }, vk::MemoryPropertyFlags::DEVICE_LOCAL);
        unsafe { device.bind_image_memory(img, imem, 0) }.expect("bind");
        let range = vk::ImageSubresourceRange::default().aspect_mask(vk::ImageAspectFlags::COLOR).level_count(1).layer_count(1);
        let view = unsafe { device.create_image_view(&vk::ImageViewCreateInfo::default().image(img).view_type(vk::ImageViewType::TYPE_2D).format(fmt).subresource_range(range), None) }.expect("view");
        let pipe = |blend: bool| -> vk::Pipeline {
            let stages = [native::gpu::stage_info(vk::ShaderStageFlags::VERTEX, vsm), native::gpu::stage_info(vk::ShaderStageFlags::FRAGMENT, fsm)];
            let vi = vk::PipelineVertexInputStateCreateInfo::default();
            let ia = vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk::PrimitiveTopology::TRIANGLE_LIST);
            let vp = [vk::Viewport { x: 0.0, y: 0.0, width: 4.0, height: 1.0, min_depth: 0.0, max_depth: 1.0 }];
            let sc = [vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: 4, height: 1 } }];
            let vps = vk::PipelineViewportStateCreateInfo::default().viewports(&vp).scissors(&sc);
            let rs = vk::PipelineRasterizationStateCreateInfo::default().polygon_mode(vk::PolygonMode::FILL).cull_mode(vk::CullModeFlags::NONE).line_width(1.0);
            let ms = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1);
            let att = [vk::PipelineColorBlendAttachmentState::default().blend_enable(blend).src_color_blend_factor(vk::BlendFactor::ONE).dst_color_blend_factor(vk::BlendFactor::ONE).color_blend_op(vk::BlendOp::ADD).src_alpha_blend_factor(vk::BlendFactor::ONE).dst_alpha_blend_factor(vk::BlendFactor::ONE).alpha_blend_op(vk::BlendOp::ADD).color_write_mask(vk::ColorComponentFlags::RGBA)];
            let cbs = vk::PipelineColorBlendStateCreateInfo::default().attachments(&att);
            let fmts = [fmt];
            let mut rinfo = vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&fmts);
            let info = vk::GraphicsPipelineCreateInfo::default().stages(&stages).vertex_input_state(&vi).input_assembly_state(&ia).viewport_state(&vps).rasterization_state(&rs).multisample_state(&ms).color_blend_state(&cbs).layout(layout).push_next(&mut rinfo);
            unsafe { device.create_graphics_pipelines(vk::PipelineCache::null(), &[info], None) }.map_err(|e| e.1).expect("pipeline")[0]
        };
        let (p_alone, p_add) = (pipe(false), pipe(true));
        // (One case: the target cleared to `dst`, then the constant `src` drawn with `p` (none: the
        // clear alone); the first texel's channels.)
        let run = |dst: f32, p: Option<vk::Pipeline>, src: f32| -> [f32; 4] {
            unsafe {
                device.reset_command_buffer(cb, vk::CommandBufferResetFlags::empty()).expect("reset");
                device.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).expect("begin");
                let bar = |old: vk::ImageLayout, new: vk::ImageLayout| vk::ImageMemoryBarrier::default().old_layout(old).new_layout(new).src_access_mask(vk::AccessFlags::MEMORY_WRITE).dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE).image(img).subresource_range(range);
                device.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::ALL_COMMANDS, vk::DependencyFlags::empty(), &[], &[], &[bar(vk::ImageLayout::UNDEFINED, vk::ImageLayout::TRANSFER_DST_OPTIMAL)]);
                device.cmd_clear_color_image(cb, img, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &vk::ClearColorValue { float32: [dst; 4] }, &[range]);
                device.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::ALL_COMMANDS, vk::DependencyFlags::empty(), &[], &[], &[bar(vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)]);
                if let Some(p) = p {
                    let att = [vk::RenderingAttachmentInfo::default().image_view(view).image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL).load_op(vk::AttachmentLoadOp::LOAD).store_op(vk::AttachmentStoreOp::STORE)];
                    let ri = vk::RenderingInfo::default().render_area(vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: 4, height: 1 } }).layer_count(1).color_attachments(&att);
                    device.cmd_begin_rendering(cb, &ri);
                    device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, p);
                    let pc: Vec<u8> = [src; 4].iter().flat_map(|v| v.to_le_bytes()).collect();
                    device.cmd_push_constants(cb, layout, vk::ShaderStageFlags::FRAGMENT, 0, &pc);
                    device.cmd_draw(cb, 3, 1, 0, 0);
                    device.cmd_end_rendering(cb);
                }
                device.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::ALL_COMMANDS, vk::DependencyFlags::empty(), &[], &[], &[bar(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL, vk::ImageLayout::TRANSFER_SRC_OPTIMAL)]);
                let region = vk::BufferImageCopy::default().image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1)).image_extent(vk::Extent3D { width: 4, height: 1, depth: 1 });
                device.cmd_copy_image_to_buffer(cb, img, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, buf, &[region]);
                device.end_command_buffer(cb).expect("end");
                device.reset_fences(&[fence]).expect("reset fence");
                let cbs = [cb];
                device.queue_submit(queue, &[vk::SubmitInfo::default().command_buffers(&cbs)], fence).expect("submit");
                device.wait_for_fences(&[fence], true, u64::MAX).expect("wait");
                let b = std::slice::from_raw_parts(mapped, 8);
                if fmt == vk::Format::R16G16B16A16_SFLOAT {
                    let h = |k: usize| half(u16::from_le_bytes([b[2 * k], b[2 * k + 1]]));
                    [h(0), h(1), h(2), h(3)]
                } else {
                    let w = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                    [small(w & 0x7FF, 6), small((w >> 11) & 0x7FF, 6), small(w >> 22, 5), 1.0]
                }
            }
        };
        println!("{fmt:?}:");
        for &v in &alone {
            println!("  clear {v}: {:?}; drawn {v} over 0: {:?}", run(v, None, 0.0), run(0.0, Some(p_alone), v));
        }
        // (A compute stage's image store of the same values.)
        let fprops = unsafe { instance.get_physical_device_format_properties(pick, fmt) };
        if fprops.optimal_tiling_features.contains(vk::FormatFeatureFlags::STORAGE_IMAGE) {
            let sw = rdna::kernels::rop_test_store(fmt == vk::Format::R16G16B16A16_SFLOAT);
            let sm = unsafe { device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&sw), None) }.expect("store module");
            let binds = [vk::DescriptorSetLayoutBinding::default().binding(0).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE)];
            let dsl = unsafe { device.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&binds), None) }.expect("set layout");
            let dsls = [dsl];
            let spcr = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).offset(0).size(16)];
            let slayout = unsafe { device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&dsls).push_constant_ranges(&spcr), None) }.expect("layout");
            let stage = native::gpu::stage_info(vk::ShaderStageFlags::COMPUTE, sm);
            let spipe = unsafe { device.create_compute_pipelines(vk::PipelineCache::null(), &[vk::ComputePipelineCreateInfo::default().stage(stage).layout(slayout)], None) }.map_err(|e| e.1).expect("store pipeline")[0];
            let sizes = [vk::DescriptorPoolSize::default().ty(vk::DescriptorType::STORAGE_IMAGE).descriptor_count(1)];
            let dpool = unsafe { device.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(&sizes), None) }.expect("descriptor pool");
            let set = unsafe { device.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(dpool).set_layouts(&dsls)) }.expect("set")[0];
            let ii = [vk::DescriptorImageInfo::default().image_view(view).image_layout(vk::ImageLayout::GENERAL)];
            unsafe { device.update_descriptor_sets(&[vk::WriteDescriptorSet::default().dst_set(set).dst_binding(0).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&ii)], &[]) };
            for &v in &alone {
                let got = unsafe {
                    device.reset_command_buffer(cb, vk::CommandBufferResetFlags::empty()).expect("reset");
                    device.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).expect("begin");
                    let bar = |old: vk::ImageLayout, new: vk::ImageLayout| vk::ImageMemoryBarrier::default().old_layout(old).new_layout(new).src_access_mask(vk::AccessFlags::MEMORY_WRITE).dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE).image(img).subresource_range(range);
                    device.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::ALL_COMMANDS, vk::DependencyFlags::empty(), &[], &[], &[bar(vk::ImageLayout::UNDEFINED, vk::ImageLayout::GENERAL)]);
                    device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, spipe);
                    device.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, slayout, 0, &[set], &[]);
                    let pc: Vec<u8> = [v; 4].iter().flat_map(|x| x.to_le_bytes()).collect();
                    device.cmd_push_constants(cb, slayout, vk::ShaderStageFlags::COMPUTE, 0, &pc);
                    device.cmd_dispatch(cb, 1, 1, 1);
                    device.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::ALL_COMMANDS, vk::DependencyFlags::empty(), &[], &[], &[bar(vk::ImageLayout::GENERAL, vk::ImageLayout::TRANSFER_SRC_OPTIMAL)]);
                    let region = vk::BufferImageCopy::default().image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1)).image_extent(vk::Extent3D { width: 4, height: 1, depth: 1 });
                    device.cmd_copy_image_to_buffer(cb, img, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, buf, &[region]);
                    device.end_command_buffer(cb).expect("end");
                    device.reset_fences(&[fence]).expect("reset fence");
                    let cbs = [cb];
                    device.queue_submit(queue, &[vk::SubmitInfo::default().command_buffers(&cbs)], fence).expect("submit");
                    device.wait_for_fences(&[fence], true, u64::MAX).expect("wait");
                    let b = std::slice::from_raw_parts(mapped, 8);
                    if fmt == vk::Format::R16G16B16A16_SFLOAT {
                        let h = |k: usize| half(u16::from_le_bytes([b[2 * k], b[2 * k + 1]]));
                        [h(0), h(1), h(2), h(3)]
                    } else {
                        let w = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                        [small(w & 0x7FF, 6), small((w >> 11) & 0x7FF, 6), small(w >> 22, 5), 1.0]
                    }
                };
                println!("  stored {v}: {got:?}");
            }
        } else {
            println!("  (no storage image support)");
        }
        let max = if fmt == vk::Format::R16G16B16A16_SFLOAT { 65504.0 } else { 65024.0 };
        for (dst, src) in [(40000.0f32, 40000.0f32), (max, 1.0), (max, 100.0), (max, 1000.0), (60000.0, 10000.0), (32768.0, 32768.0)] {
            println!("  {src} added over {dst}: {:?}", run(dst, Some(p_add), src));
        }
    }
    unsafe { device.device_wait_idle() }.ok();
}

/// `gfx-compile-time [--every N]`: the graphics pipelines of every Nth
/// (vertex, pixel) pair of the materials' bundles (their passes), made from
/// native modules on one thread, the driver's disk cache off; colour formats
/// from the pixel program's exports, a 32-bit depth target.
fn gfx_compile_time(args: Vec<String>, cwd: &std::path::Path) {
    let mut every = 100usize;
    let mut root = None;
    let mut it = args.into_iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--every" => every = it.next().and_then(|v| v.parse().ok()).unwrap_or(100).max(1),
            _ => root = Some(std::path::PathBuf::from(a)),
        }
    }
    let Some(root) = root.or_else(|| native::game_dir_from(cwd)) else {
        eprintln!("no game folder");
        std::process::exit(2);
    };
    let gpu = match native::gpu::Gpu::new() {
        Ok(g) => g,
        Err(e) => {
            eprintln!("native-gpu: {e}");
            std::process::exit(1);
        }
    };
    println!("device: {}", gpu.name);
    let (bundles, _) = shaderlib::read_game(&root);
    let mut pairs = Vec::new();
    for b in bundles.iter().filter(|b| b.origin == shaderlib::Origin::Material) {
        for w in b.programs.windows(2) {
            let (Some(a), Some(c)) = (shaderlib::Object::parse(&w[0].object), shaderlib::Object::parse(&w[1].object)) else { continue };
            if a.kind() == shaderlib::Kind::Ngg && c.kind() == shaderlib::Kind::Pixel {
                pairs.push((&w[0], &w[1]));
            }
        }
    }
    let mut rows = Vec::new();
    let mut fails = std::collections::BTreeMap::<String, u32>::new();
    for (n, &(v, p)) in pairs.iter().enumerate() {
        if n % every != 0 {
            continue;
        }
        let (Ok(vp), Ok(pp)) = (native::compile::prepare(v), native::compile::prepare(p)) else {
            *fails.entry("prepare".into()).or_insert(0) += 1;
            continue;
        };
        let (Ok((vo, _)), Ok((po, _))) = (native::compile::compile(&vp), native::compile::compile(&pp)) else {
            *fails.entry("compile".into()).or_insert(0) += 1;
            continue;
        };
        let mut bindings = vo.bindings.clone();
        bindings.extend(po.bindings.iter().cloned());
        let (set0, layout) = match gpu.module_layout(&bindings) {
            Ok(x) => x,
            Err(e) => {
                *fails.entry(e).or_insert(0) += 1;
                continue;
            }
        };
        let colors: Vec<ash::vk::Format> = pp.spec.mrt.iter().enumerate().filter(|(m, _)| po.mrt_mask & (1 << m) != 0).map(|(_, s)| native::gpu::Gpu::export_format(s.export_format, s.class).unwrap_or(ash::vk::Format::R16G16B16A16_SFLOAT)).collect();
        match gpu.graphics_pipeline(&vo.spirv, &po.spirv, layout, &colors, Some(ash::vk::Format::D32_SFLOAT)) {
            Ok((pipe, dt)) => {
                rows.push((vp.insts.len() + pp.insts.len(), vo.spirv.len() + po.spirv.len(), dt.as_secs_f64(), colors.len()));
                unsafe { gpu.device.destroy_pipeline(pipe, None) };
            }
            Err(e) => *fails.entry(e).or_insert(0) += 1,
        }
        unsafe {
            gpu.device.destroy_pipeline_layout(layout, None);
            gpu.device.destroy_descriptor_set_layout(set0, None);
        }
    }
    let mut t: Vec<f64> = rows.iter().map(|r| r.2).collect();
    t.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let q = |f: f64| t.get(((t.len() as f64 - 1.0) * f).round() as usize).copied().unwrap_or(0.0);
    let total: f64 = t.iter().sum();
    let words: f64 = rows.iter().map(|r| r.1 as f64).sum();
    let mean = total / rows.len().max(1) as f64;
    let summary = format!(
        "native graphics pipelines on {}: {} of {} material (vertex, pixel) pairs (every {every}th), compile p50 {:.3} s, p90 {:.3} s, max {:.3} s, mean {:.3} s ({:.3} s per 10k words); all {} at the mean: {:.0} s on one thread; not made: {}",
        gpu.name,
        rows.len(),
        pairs.len(),
        q(0.5),
        q(0.9),
        q(1.0),
        mean,
        total / (words / 10_000.0).max(1e-9),
        pairs.len(),
        mean * pairs.len() as f64,
        if fails.is_empty() { "none".to_string() } else { fails.iter().map(|(k, v)| format!("{k} {v}")).collect::<Vec<_>>().join(", ") }
    );
    println!("{summary}");
    let out = cwd.join("local-data").join("native");
    if std::fs::create_dir_all(&out).is_ok() {
        let lines: Vec<String> = rows.iter().map(|r| format!("{} {} {:.4} {}", r.0, r.1, r.2, r.3)).collect();
        let _ = std::fs::write(out.join("gfx-compile-time.txt"), format!("{summary}\n{}\n", lines.join("\n")));
    }
}

/// `mirror-test`: a mirror over the GPU span (32 GiB of guest addresses
/// from 0x10_0000_0000), three scattered 64 KiB patterns uploaded, read back
/// and compared; the pages and memory it took.
/// `queue-overlap [groups]`: see the module's notes. Each case's wall time from its submissions to
/// both fences (the best of three).
fn queue_overlap(groups: u32) {
    use ash::vk;
    let entry = unsafe { ash::Entry::load() }.expect("Vulkan loader");
    let app = vk::ApplicationInfo::default().application_name(c"regaliant-native-test").api_version(vk::API_VERSION_1_3);
    let instance = unsafe { entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None) }.expect("instance");
    let pdevs = unsafe { instance.enumerate_physical_devices() }.expect("devices");
    let pick = pdevs.iter().copied().max_by_key(|&p| (unsafe { instance.get_physical_device_properties(p) }.device_type == vk::PhysicalDeviceType::DISCRETE_GPU) as u32).expect("a Vulkan device");
    let fams = unsafe { instance.get_physical_device_queue_family_properties(pick) };
    for (i, f) in fams.iter().enumerate() {
        println!("queue family {i}: {:?}, {} queues", f.queue_flags, f.queue_count);
    }
    let gfam = fams.iter().position(|f| f.queue_flags.contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE)).expect("a graphics family") as u32;
    let cfam = fams.iter().position(|f| f.queue_flags.contains(vk::QueueFlags::COMPUTE) && !f.queue_flags.contains(vk::QueueFlags::GRAPHICS)).map(|i| i as u32);
    let gcount = fams[gfam as usize].queue_count.min(2);
    let prio = [1.0f32, 1.0];
    let mut qinfo = vec![vk::DeviceQueueCreateInfo::default().queue_family_index(gfam).queue_priorities(&prio[..gcount as usize])];
    if let Some(c) = cfam {
        qinfo.push(vk::DeviceQueueCreateInfo::default().queue_family_index(c).queue_priorities(&prio[..1]));
    }
    let device = unsafe { instance.create_device(pick, &vk::DeviceCreateInfo::default().queue_create_infos(&qinfo), None) }.expect("device");
    let qg0 = unsafe { device.get_device_queue(gfam, 0) };
    let qg1 = (gcount > 1).then(|| unsafe { device.get_device_queue(gfam, 1) });
    let qc = cfam.map(|c| unsafe { device.get_device_queue(c, 0) });
    // (The output: two regions, one a dispatch; shared by both families.)
    let bytes = 2 * groups as u64 * rdna::kernels::LATENCY_LOCAL_SIZE as u64 * 4;
    let fam_list: Vec<u32> = std::iter::once(gfam).chain(cfam).collect();
    let mut binfo = vk::BufferCreateInfo::default().size(bytes).usage(vk::BufferUsageFlags::STORAGE_BUFFER);
    binfo = if fam_list.len() > 1 { binfo.sharing_mode(vk::SharingMode::CONCURRENT).queue_family_indices(&fam_list) } else { binfo.sharing_mode(vk::SharingMode::EXCLUSIVE) };
    let buf = unsafe { device.create_buffer(&binfo, None) }.expect("buffer");
    let req = unsafe { device.get_buffer_memory_requirements(buf) };
    let mprops = unsafe { instance.get_physical_device_memory_properties(pick) };
    let mt = (0..mprops.memory_type_count).find(|&i| req.memory_type_bits & (1 << i) != 0 && mprops.memory_types[i as usize].property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)).expect("device-local memory");
    let mem = unsafe { device.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(mt), None) }.expect("memory");
    unsafe { device.bind_buffer_memory(buf, mem, 0) }.expect("bind");
    let words = rdna::kernels::latency_test(0);
    let module = unsafe { device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None) }.expect("module");
    let binds = [vk::DescriptorSetLayoutBinding::default().binding(0).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE)];
    let dsl = unsafe { device.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&binds), None) }.expect("set layout");
    let pcr = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).offset(0).size(8)];
    let dsls = [dsl];
    let layout = unsafe { device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&dsls).push_constant_ranges(&pcr), None) }.expect("layout");
    let stage = native::gpu::stage_info(vk::ShaderStageFlags::COMPUTE, module);
    let pipe = unsafe { device.create_compute_pipelines(vk::PipelineCache::null(), &[vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)], None) }.map_err(|e| e.1).expect("pipeline")[0];
    let sizes = [vk::DescriptorPoolSize::default().ty(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1)];
    let dpool = unsafe { device.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(&sizes), None) }.expect("descriptor pool");
    let set = unsafe { device.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(dpool).set_layouts(&dsls)) }.expect("set")[0];
    let bi = [vk::DescriptorBufferInfo::default().buffer(buf).offset(0).range(bytes)];
    unsafe { device.update_descriptor_sets(&[vk::WriteDescriptorSet::default().dst_set(set).dst_binding(0).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&bi)], &[]) };
    let pool_g = unsafe { device.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(gfam).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER), None) }.expect("pool");
    let pool_c = cfam.map(|c| unsafe { device.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(c).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER), None) }.expect("pool"));
    let fence = |d: &ash::Device| unsafe { d.create_fence(&vk::FenceCreateInfo::default(), None) }.expect("fence");
    let (f0, f1) = (fence(&device), fence(&device));
    // (A command buffer of `n` dispatches of `iters` steps, a barrier between them, writing region `r`.)
    let record = |pool: vk::CommandPool, n: u32, iters: u32, r: u32| -> vk::CommandBuffer {
        let cb = unsafe { device.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1)) }.expect("command buffer")[0];
        unsafe {
            device.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).expect("begin");
            device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe);
            device.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, layout, 0, &[set], &[]);
            for k in 0..n {
                if k > 0 {
                    let mb = [vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::SHADER_WRITE).dst_access_mask(vk::AccessFlags::SHADER_WRITE)];
                    device.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::COMPUTE_SHADER, vk::DependencyFlags::empty(), &mb, &[], &[]);
                }
                let base = (r + k) % 2 * groups * rdna::kernels::LATENCY_LOCAL_SIZE;
                let pc: Vec<u8> = [iters, base].iter().flat_map(|w| w.to_le_bytes()).collect();
                device.cmd_push_constants(cb, layout, vk::ShaderStageFlags::COMPUTE, 0, &pc);
                device.cmd_dispatch(cb, groups, 1, 1);
            }
            device.end_command_buffer(cb).expect("end");
        }
        cb
    };
    // (Submits each (queue, command buffer) with its fence at once and waits for all: the wall time.)
    let run = |jobs: &[(vk::Queue, vk::CommandBuffer)]| -> f64 {
        let fences = [f0, f1];
        unsafe { device.reset_fences(&fences[..jobs.len()]) }.expect("reset");
        let t = std::time::Instant::now();
        for (k, &(q, cb)) in jobs.iter().enumerate() {
            let cbs = [cb];
            unsafe { device.queue_submit(q, &[vk::SubmitInfo::default().command_buffers(&cbs)], fences[k]) }.expect("submit");
        }
        unsafe { device.wait_for_fences(&fences[..jobs.len()], true, u64::MAX) }.expect("wait");
        t.elapsed().as_secs_f64() * 1e3
    };
    let best = |f: &dyn Fn() -> f64| -> f64 { (0..3).map(|_| f()).fold(f64::MAX, f64::min) };
    // (Calibrated: one dispatch ~100 ms.)
    let mut iters = 1u32 << 18;
    loop {
        let cb = record(pool_g, 1, iters, 0);
        let t = run(&[(qg0, cb)]);
        unsafe { device.free_command_buffers(pool_g, &[cb]) };
        if t >= 60.0 || iters >= 1 << 30 {
            iters = ((iters as f64) * 100.0 / t.max(0.001)).min(u32::MAX as f64) as u32;
            break;
        }
        iters = iters.saturating_mul(4);
    }
    let cb_a = record(pool_g, 1, iters, 0);
    let alone = best(&|| run(&[(qg0, cb_a)]));
    let cb_seq = record(pool_g, 2, iters, 0);
    let seq = best(&|| run(&[(qg0, cb_seq)]));
    println!("{groups} workgroups of {}, {iters} steps: one dispatch {alone:.1} ms; two on one queue, a barrier between, {seq:.1} ms", rdna::kernels::LATENCY_LOCAL_SIZE);
    let cb_b = record(pool_g, 1, iters, 1);
    if let Some(q1) = qg1 {
        let both = best(&|| run(&[(qg0, cb_a), (q1, cb_b)]));
        println!("two at once on two queues of the graphics family: {both:.1} ms (overlap {:.0}% of one)", (seq - both) / alone * 100.0);
    }
    if let (Some(qc), Some(pc)) = (qc, pool_c) {
        let cb_c = record(pc, 1, iters, 1);
        let both = best(&|| run(&[(qg0, cb_a), (qc, cb_c)]));
        println!("two at once on the graphics and the compute-only families: {both:.1} ms (overlap {:.0}% of one)", (seq - both) / alone * 100.0);
    }
    unsafe { device.device_wait_idle() }.ok();
}

/// `gpu-load <percent> <seconds> [groups] [period ms] [dispatch ms] [MiB held]`: see the module's
/// notes. (A desktop program drawing at the display's rate: a short period, short dispatches.)
fn gpu_load(pct: f64, secs: f64, groups: u32, period: f64, each: f64, hold: u64) {
    use ash::vk;
    let entry = unsafe { ash::Entry::load() }.expect("Vulkan loader");
    let app = vk::ApplicationInfo::default().application_name(c"regaliant-native-load").api_version(vk::API_VERSION_1_3);
    let instance = unsafe { entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None) }.expect("instance");
    let pdevs = unsafe { instance.enumerate_physical_devices() }.expect("devices");
    let pick = pdevs.iter().copied().max_by_key(|&p| (unsafe { instance.get_physical_device_properties(p) }.device_type == vk::PhysicalDeviceType::DISCRETE_GPU) as u32).expect("a Vulkan device");
    let fams = unsafe { instance.get_physical_device_queue_family_properties(pick) };
    let gfam = fams.iter().position(|f| f.queue_flags.contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE)).expect("a graphics family") as u32;
    let prio = [1.0f32];
    let qinfo = [vk::DeviceQueueCreateInfo::default().queue_family_index(gfam).queue_priorities(&prio)];
    let device = unsafe { instance.create_device(pick, &vk::DeviceCreateInfo::default().queue_create_infos(&qinfo), None) }.expect("device");
    let q = unsafe { device.get_device_queue(gfam, 0) };
    let bytes = 2 * groups as u64 * rdna::kernels::LATENCY_LOCAL_SIZE as u64 * 4;
    let buf = unsafe { device.create_buffer(&vk::BufferCreateInfo::default().size(bytes).usage(vk::BufferUsageFlags::STORAGE_BUFFER), None) }.expect("buffer");
    let req = unsafe { device.get_buffer_memory_requirements(buf) };
    let mprops = unsafe { instance.get_physical_device_memory_properties(pick) };
    let mt = (0..mprops.memory_type_count).find(|&i| req.memory_type_bits & (1 << i) != 0 && mprops.memory_types[i as usize].property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)).expect("device-local memory");
    let mem = unsafe { device.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(mt), None) }.expect("memory");
    unsafe { device.bind_buffer_memory(buf, mem, 0) }.expect("bind");
    let words = rdna::kernels::latency_test(0);
    let module = unsafe { device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None) }.expect("module");
    let binds = [vk::DescriptorSetLayoutBinding::default().binding(0).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE)];
    let dsl = unsafe { device.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&binds), None) }.expect("set layout");
    let pcr = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).offset(0).size(8)];
    let dsls = [dsl];
    let layout = unsafe { device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&dsls).push_constant_ranges(&pcr), None) }.expect("layout");
    let stage = native::gpu::stage_info(vk::ShaderStageFlags::COMPUTE, module);
    let pipe = unsafe { device.create_compute_pipelines(vk::PipelineCache::null(), &[vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)], None) }.map_err(|e| e.1).expect("pipeline")[0];
    let sizes = [vk::DescriptorPoolSize::default().ty(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1)];
    let dpool = unsafe { device.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(&sizes), None) }.expect("descriptor pool");
    let set = unsafe { device.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(dpool).set_layouts(&dsls)) }.expect("set")[0];
    let bi = [vk::DescriptorBufferInfo::default().buffer(buf).offset(0).range(bytes)];
    unsafe { device.update_descriptor_sets(&[vk::WriteDescriptorSet::default().dst_set(set).dst_binding(0).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&bi)], &[]) };
    let pool = unsafe { device.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(gfam).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER), None) }.expect("pool");
    let fence = unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }.expect("fence");
    let cb = unsafe { device.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1)) }.expect("command buffer")[0];
    // (A submission of `n` dispatches of `iters` steps, a barrier between them; its wall time.)
    let run = |n: u32, iters: u32| -> f64 {
        unsafe {
            device.reset_command_buffer(cb, vk::CommandBufferResetFlags::empty()).expect("reset");
            device.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).expect("begin");
            device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe);
            device.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, layout, 0, &[set], &[]);
            for k in 0..n {
                if k > 0 {
                    let mb = [vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::SHADER_WRITE).dst_access_mask(vk::AccessFlags::SHADER_WRITE)];
                    device.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::COMPUTE_SHADER, vk::DependencyFlags::empty(), &mb, &[], &[]);
                }
                let base = k % 2 * groups * rdna::kernels::LATENCY_LOCAL_SIZE;
                let pc: Vec<u8> = [iters, base].iter().flat_map(|w| w.to_le_bytes()).collect();
                device.cmd_push_constants(cb, layout, vk::ShaderStageFlags::COMPUTE, 0, &pc);
                device.cmd_dispatch(cb, groups, 1, 1);
            }
            device.end_command_buffer(cb).expect("end");
            device.reset_fences(&[fence]).expect("reset fence");
            let t = std::time::Instant::now();
            let cbs = [cb];
            device.queue_submit(q, &[vk::SubmitInfo::default().command_buffers(&cbs)], fence).expect("submit");
            device.wait_for_fences(&[fence], true, u64::MAX).expect("wait");
            t.elapsed().as_secs_f64() * 1e3
        }
    };
    // (The video memory held: buffers of up to 256 MiB, each filled once so that it is resident.)
    let mut held: Vec<(vk::Buffer, vk::DeviceMemory)> = Vec::new();
    let (mut left, mut held_bytes) = (hold << 20, 0u64);
    while left > 0 {
        let size = left.min(256 << 20);
        left -= size;
        let b = unsafe { device.create_buffer(&vk::BufferCreateInfo::default().size(size).usage(vk::BufferUsageFlags::TRANSFER_DST), None) }.expect("held buffer");
        let r = unsafe { device.get_buffer_memory_requirements(b) };
        let Some(t) = (0..mprops.memory_type_count).find(|&i| r.memory_type_bits & (1 << i) != 0 && mprops.memory_types[i as usize].property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)) else { break };
        let Ok(m) = (unsafe { device.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(r.size).memory_type_index(t), None) }) else {
            println!("gpu-load: video memory held stopped at {} MiB (allocation refused)", held_bytes >> 20);
            unsafe { device.destroy_buffer(b, None) };
            break;
        };
        unsafe {
            device.bind_buffer_memory(b, m, 0).expect("bind held");
            device.reset_command_buffer(cb, vk::CommandBufferResetFlags::empty()).expect("reset");
            device.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).expect("begin");
            device.cmd_fill_buffer(cb, b, 0, vk::WHOLE_SIZE, 0x5a5a_5a5a);
            device.end_command_buffer(cb).expect("end");
            device.reset_fences(&[fence]).expect("reset fence");
            let cbs = [cb];
            device.queue_submit(q, &[vk::SubmitInfo::default().command_buffers(&cbs)], fence).expect("submit");
            device.wait_for_fences(&[fence], true, u64::MAX).expect("wait");
        }
        held.push((b, m));
        held_bytes += size;
    }
    if hold > 0 {
        println!("gpu-load: {} MiB of video memory held", held_bytes >> 20);
    }
    // (Calibrated: one dispatch ~`each` ms, the best of three.)
    let mut iters = 1u32 << 12;
    loop {
        let t = (0..3).map(|_| run(1, iters)).fold(f64::MAX, f64::min);
        if t >= 0.6 * each || iters >= 1 << 30 {
            iters = ((iters as f64) * each / t.max(0.001)).clamp(1.0, u32::MAX as f64) as u32;
            break;
        }
        iters = iters.saturating_mul(2);
    }
    let n = ((pct / 100.0 * period / each).round() as u32).max(1);
    println!("gpu-load: {groups} workgroups of {}, {iters} steps a dispatch (~{each} ms), {n} a period of {period:.1} ms ({pct}%), for {secs} s", rdna::kernels::LATENCY_LOCAL_SIZE);
    let start = std::time::Instant::now();
    let (mut busy, mut periods) = (0.0f64, 0u64);
    while start.elapsed().as_secs_f64() < secs {
        let t0 = std::time::Instant::now();
        busy += run(n, iters);
        periods += 1;
        let left = period - t0.elapsed().as_secs_f64() * 1e3;
        if left > 0.0 {
            std::thread::sleep(std::time::Duration::from_secs_f64(left / 1e3));
        }
    }
    println!("gpu-load: {periods} periods, busy {:.2} ms a period on average ({:.0}%)", busy / periods.max(1) as f64, busy / periods.max(1) as f64 / period * 100.0);
    unsafe {
        device.device_wait_idle().ok();
        for (b, m) in held {
            device.destroy_buffer(b, None);
            device.free_memory(m, None);
        }
    }
}

/// `mem-types`: the heaps, the types and each resource kind's types (the module's head).
/// `import-race [seconds] [held]`: whether importing host memory loses writes other threads make to
/// it meanwhile. Writers store counting words at each page's start and in its middle and read them
/// back while another thread imports and frees the range over and over; a word not read back as
/// written was changed by the import. (2026-12-15: the game's words changed so at pages' first
/// bytes, GitHub and Discord crashes.) `held`: the writers wait while an import is made; `paused`: their
/// threads are suspended for it, as the game's are (`imports::worker`). The pages an import: 1,024.
fn import_race(secs: f64, how: &str, pages: usize) {
    use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
    use windows_sys::Win32::System::Diagnostics::Debug::{CONTEXT, GetThreadContext};
    use windows_sys::Win32::System::Threading::{GetCurrentThreadId, OpenThread, ResumeThread, SuspendThread, THREAD_GET_CONTEXT, THREAD_SUSPEND_RESUME};
    const PAGES: usize = 1024;
    let (held, paused) = (how == "held", how == "paused" || how == "flushed" || how == "unwaited");
    let tids = std::sync::Mutex::new(Vec::<u32>::new());
    let gpu = match native::gpu::Gpu::new() {
        Ok(g) => g,
        Err(e) => {
            eprintln!("native-gpu: {e}");
            std::process::exit(1);
        }
    };
    let imp = gpu.host_importer().expect("host memory imports");
    let layout = std::alloc::Layout::from_size_align(PAGES * 4096, 1 << 22).unwrap();
    let mem = unsafe { std::alloc::alloc_zeroed(layout) } as usize;
    let (stop, importing) = (AtomicBool::new(false), AtomicU32::new(0));
    let (lost_start, lost_mid, writes, imports) = (AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0));
    let first = std::sync::Mutex::new(Vec::<String>::new());
    std::thread::scope(|s| {
        for t in 0..8usize {
            let (stop, importing, lost_start, lost_mid, writes, first, tids) = (&stop, &importing, &lost_start, &lost_mid, &writes, &first, &tids);
            s.spawn(move || {
                tids.lock().unwrap().push(unsafe { GetCurrentThreadId() });
                let mut n = t as u32;
                while !stop.load(Ordering::Relaxed) {
                    for p in (t..PAGES).step_by(8) {
                        while held && importing.load(Ordering::Acquire) != 0 {
                            std::hint::spin_loop();
                        }
                        n = n.wrapping_add(0x0107_0905);
                        let at = |o: usize| (mem + p * 4096 + o) as *mut u32;
                        unsafe {
                            at(0).write_volatile(n);
                            at(2048).write_volatile(n);
                            for _ in 0..40 {
                                std::hint::spin_loop();
                            }
                            let (a, b) = (at(0).read_volatile(), at(2048).read_volatile());
                            if a != n {
                                lost_start.fetch_add(1, Ordering::Relaxed);
                                let mut f = first.lock().unwrap();
                                if f.len() < 6 {
                                    f.push(format!("page {p}: wrote {n:#010x}, read {a:#010x}"));
                                }
                            }
                            if b != n {
                                lost_mid.fetch_add(1, Ordering::Relaxed);
                            }
                        }
                        writes.fetch_add(1, Ordering::Relaxed);
                    }
                }
            });
        }
        let t = std::time::Instant::now();
        let (mut alloc_ns, mut pause_ns) = (0u64, 0u64);
        while t.elapsed().as_secs_f64() < secs {
            importing.store(1, Ordering::SeqCst);
            if held {
                std::thread::sleep(std::time::Duration::from_micros(50));
            }
            let t0 = std::time::Instant::now();
            let stopped: Vec<_> = if paused { tids.lock().unwrap().iter().map(|&t| unsafe { OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT, 0, t) }).collect() } else { Vec::new() };
            #[repr(align(16))]
            struct Ctx(CONTEXT);
            for &h in &stopped {
                unsafe { SuspendThread(h) };
            }
            if how == "paused" {
                for &h in &stopped {
                    let mut c: Ctx = unsafe { std::mem::zeroed() };
                    c.0.ContextFlags = 0x10_0001;
                    unsafe { GetThreadContext(h, &mut c.0) };
                }
            } else if how == "flushed" {
                unsafe { windows_sys::Win32::System::Threading::FlushProcessWriteBuffers() };
            }
            let t1 = std::time::Instant::now();
            let b = imp.import(mem as u64, (pages * 4096) as u64).expect("import");
            alloc_ns += t1.elapsed().as_nanos() as u64;
            for &h in &stopped {
                unsafe {
                    ResumeThread(h);
                    windows_sys::Win32::Foundation::CloseHandle(h);
                }
            }
            pause_ns += t0.elapsed().as_nanos() as u64;
            importing.store(0, Ordering::SeqCst);
            imp.free(b);
            imports.fetch_add(1, Ordering::Relaxed);
        }
        stop.store(true, Ordering::Relaxed);
        let n = imports.load(Ordering::Relaxed).max(1) as f64 * 1e3;
        println!("an import {:.0} us, {:.0} us with the threads' pause", alloc_ns as f64 / n, pause_ns as f64 / n);
    });
    let g = |a: &AtomicU64| a.load(Ordering::Relaxed);
    println!("{}: {} imports of {pages} pages beside {} writes a place: words lost at a page's start {}, in its middle {}", gpu.name, g(&imports), g(&writes), g(&lost_start), g(&lost_mid));
    for l in first.lock().unwrap().iter() {
        println!("  {l}");
    }
}

fn mem_types() {
    use ash::vk;
    let gpu = match native::gpu::Gpu::new() {
        Ok(g) => g,
        Err(e) => {
            eprintln!("native-gpu: {e}");
            std::process::exit(1);
        }
    };
    let mp = unsafe { gpu.instance.get_physical_device_memory_properties(gpu.pdev) };
    println!("{}: {} heaps, {} memory types", gpu.name, mp.memory_heap_count, mp.memory_type_count);
    for h in 0..mp.memory_heap_count as usize {
        let heap = mp.memory_heaps[h];
        println!("heap {h}: {} MiB {:?}", heap.size >> 20, heap.flags);
    }
    for t in 0..mp.memory_type_count as usize {
        let ty = mp.memory_types[t];
        println!("type {t}: heap {} {:?}", ty.heap_index, ty.property_flags);
    }
    let kind = |bits: u32| -> String {
        (0..mp.memory_type_count)
            .filter(|i| bits & (1 << i) != 0)
            .map(|i| {
                let f = mp.memory_types[i as usize].property_flags;
                format!("{i} ({}{})", if f.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL) { "video" } else { "system" }, if f.contains(vk::MemoryPropertyFlags::HOST_VISIBLE) { ", mapped" } else { "" })
            })
            .collect::<Vec<_>>()
            .join(", ")
    };
    let d = &gpu.device;
    let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST;
    for (what, flags) in [("a buffer", vk::BufferCreateFlags::empty()), ("a sparse buffer (the mirror's)", vk::BufferCreateFlags::SPARSE_BINDING | vk::BufferCreateFlags::SPARSE_RESIDENCY)] {
        let ci = vk::BufferCreateInfo::default().size(1 << 30).usage(usage).flags(flags);
        match unsafe { d.create_buffer(&ci, None) } {
            Ok(b) => {
                let req = unsafe { d.get_buffer_memory_requirements(b) };
                println!("{what}: types {}; alignment {:#x}", kind(req.memory_type_bits), req.alignment);
                unsafe { d.destroy_buffer(b, None) };
            }
            Err(e) => println!("{what}: not made ({e})"),
        }
    }
    let sampled = vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC;
    let images = [
        ("a texture (BC7 2048x2048, 12 levels)", vk::Format::BC7_UNORM_BLOCK, 2048, 12, sampled, vk::ImageCreateFlags::empty()),
        ("a sparse texture (BC7 2048x2048, 12 levels)", vk::Format::BC7_UNORM_BLOCK, 2048, 12, sampled, vk::ImageCreateFlags::SPARSE_BINDING | vk::ImageCreateFlags::SPARSE_RESIDENCY),
        ("a colour target (RGBA16F 1920x1080)", vk::Format::R16G16B16A16_SFLOAT, 1920, 1, sampled | vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::STORAGE, vk::ImageCreateFlags::MUTABLE_FORMAT),
        ("a depth target (D32 1920x1080)", vk::Format::D32_SFLOAT, 1920, 1, sampled | vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT, vk::ImageCreateFlags::empty()),
    ];
    for (what, format, w, levels, u, flags) in images {
        let h = if w == 1920 { 1080 } else { w };
        let ci = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D { width: w, height: h, depth: 1 })
            .mip_levels(levels)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(u)
            .flags(flags)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        match unsafe { d.create_image(&ci, None) } {
            Ok(i) => {
                let req = unsafe { d.get_image_memory_requirements(i) };
                println!("{what}: types {}; {} KiB, alignment {:#x}", kind(req.memory_type_bits), req.size >> 10, req.alignment);
                unsafe { d.destroy_image(i, None) };
            }
            Err(e) => println!("{what}: not made ({e})"),
        }
    }
}

fn mirror_test() {
    let gpu = match native::gpu::Gpu::new() {
        Ok(g) => g,
        Err(e) => {
            eprintln!("native-gpu: {e}");
            std::process::exit(1);
        }
    };
    let mut m = match gpu.mirror(0x10_0000_0000, 32 << 30) {
        Ok(m) => m,
        Err(e) => {
            println!("mirror: {e}");
            std::process::exit(1);
        }
    };
    println!("mirror on {}: {} GiB, sparse pages of {} KiB, at device address {:#x}", gpu.name, m.size >> 30, m.page >> 10, m.address);
    let mut ok = true;
    for (k, &at) in [0x10_0000_1000u64, 0x14_2600_0000, 0x17_FFFF_0000].iter().enumerate() {
        let bytes: Vec<u8> = (0..65536u32).map(|i| (i.wrapping_mul(2654435761).wrapping_add(k as u32 * 77) >> 13) as u8).collect();
        if let Err(e) = m.upload(&gpu, at, &bytes) {
            println!("upload at {at:#x}: {e}");
            ok = false;
            continue;
        }
        let mut back = vec![0u8; bytes.len()];
        match m.read(&gpu, at, &mut back) {
            Ok(()) if back == bytes => println!("{at:#x}: 64 KiB written and read back equal"),
            Ok(()) => {
                println!("{at:#x}: read back differs");
                ok = false;
            }
            Err(e) => {
                println!("read at {at:#x}: {e}");
                ok = false;
            }
        }
    }
    println!("pages bound: {} ({} KiB of device memory blocks)", m.pages, (m.pages * m.page) >> 10);
    m.free(&gpu);
    println!("mirror test: {}", if ok { "passed" } else { "FAILED" });
}

/// The mirror's pages bound to host memory in place (`Mirror::bind_host`): the GPU reads what the
/// CPU wrote with no upload, the CPU sees what the GPU wrote, and the GPU's copy rate from it
/// against device-local pages.
fn host_mirror_test() {
    use ash::vk;
    let gpu = match native::gpu::Gpu::new() {
        Ok(g) => g,
        Err(e) => {
            eprintln!("native-gpu: {e}");
            std::process::exit(1);
        }
    };
    let mut m = match gpu.mirror(0x10_0000_0000, 32 << 30) {
        Ok(m) => m,
        Err(e) => {
            println!("mirror: {e}");
            std::process::exit(1);
        }
    };
    println!("mirror on {}: sparse pages of {} KiB, import alignment {} KiB", gpu.name, m.page >> 10, gpu.import_align >> 10);
    const LEN: usize = 16 << 20;
    let layout = std::alloc::Layout::from_size_align(LEN, 1 << 16).unwrap();
    let host = unsafe { std::alloc::alloc_zeroed(layout) };
    let hs = unsafe { std::slice::from_raw_parts_mut(host, LEN) };
    let pat = |k: u32, n: usize| -> Vec<u8> { (0..n as u32).map(|i| (i.wrapping_mul(2654435761).wrapping_add(k * 77) >> 13) as u8).collect() };
    hs[..LEN].copy_from_slice(&pat(1, LEN));
    let guest = 0x10_0040_0000u64;
    let mut ok = true;
    let mem = match m.bind_host(&gpu, guest, host as u64, LEN as u64) {
        Ok(mem) => mem,
        Err(e) => {
            println!("bind_host: {e}");
            println!("host mirror test: FAILED");
            std::process::exit(1);
        }
    };
    println!("bound {} MiB of host memory over the mirror at {guest:#x}", LEN >> 20);
    let mut back = vec![0u8; 65536];
    let at = guest + (1 << 20);
    match m.read(&gpu, at, &mut back) {
        Ok(()) if back[..] == hs[1 << 20..(1 << 20) + 65536] => println!("the GPU read the CPU's first bytes through the mirror"),
        r => {
            println!("first read: {r:?}, equal {}", back[..] == hs[1 << 20..(1 << 20) + 65536]);
            ok = false;
        }
    }
    let b = pat(2, 65536);
    hs[1 << 20..(1 << 20) + 65536].copy_from_slice(&b);
    match m.read(&gpu, at, &mut back) {
        Ok(()) if back == b => println!("the CPU's later write read by the GPU with no upload"),
        r => {
            println!("second read: {r:?}, equal {}", back == b);
            ok = false;
        }
    }
    let c = pat(3, 65536);
    match m.upload(&gpu, guest + (2 << 20), &c) {
        Ok(()) if hs[2 << 20..(2 << 20) + 65536] == c[..] => println!("the GPU's write seen by the CPU in host memory"),
        r => {
            println!("GPU write: {r:?}, equal {}", hs[2 << 20..(2 << 20) + 65536] == c[..]);
            ok = false;
        }
    }
    // (The GPU's copy rate: 16 MiB from the host-bound pages and from device-local ones into a
    // device-local buffer, timed with the fence.)
    let dl = guest + (64 << 20);
    let _ = m.claim(&gpu, dl, LEN as u64).and_then(|_| m.bind(&gpu));
    let dst = gpu.buffer_usage(LEN as u64, false, vk::BufferUsageFlags::empty()).expect("buffer");
    for (what, src) in [("host-bound", guest), ("device-local", dl)] {
        let mut best = f64::MAX;
        for _ in 0..5 {
            let t = std::time::Instant::now();
            let (mb, off) = (m.buffer, src - m.base);
            let r = gpu.run(|d, cb| unsafe { d.cmd_copy_buffer(cb, mb, dst.buffer, &[vk::BufferCopy { src_offset: off, dst_offset: 0, size: LEN as u64 }]) });
            if r.is_err() {
                ok = false;
            }
            best = best.min(t.elapsed().as_secs_f64());
        }
        println!("{what}: 16 MiB copied in {:.2} ms at best ({:.1} GB/s, the submission's round trip included)", best * 1e3, LEN as f64 / best / 1e9);
    }
    gpu.free_buffer(dst);
    // (Unbound before the import is freed.)
    let binds = [vk::SparseMemoryBind { resource_offset: guest - m.base, size: LEN as u64, memory: vk::DeviceMemory::null(), memory_offset: 0, flags: vk::SparseMemoryBindFlags::empty() }];
    let bi = [vk::SparseBufferMemoryBindInfo::default().buffer(m.buffer).binds(&binds)];
    let info = [vk::BindSparseInfo::default().buffer_binds(&bi)];
    unsafe {
        let _ = gpu.device.queue_bind_sparse(gpu.queue, &info, vk::Fence::null());
        let _ = gpu.device.device_wait_idle();
        gpu.device.free_memory(mem, None);
    }
    m.free(&gpu);
    unsafe { std::alloc::dealloc(host, layout) };
    println!("host mirror test: {}", if ok { "passed" } else { "FAILED" });
}

/// A kept program (local-data/native-prep/programs/<id>.prog: the game's code, local-data only)
/// translated as the runtime's specs have it before main's per-program modes, flat and with
/// nested blocks (`Spec::dom_nest`): both modules written to `<out dir>` (flat.spv, nested.spv),
/// validated, with their sizes. `NATIVE_TP_FMT=<res>:<word3>[,...]` gives typed buffers' formats
/// as the executor's format variants do.
fn translate_prog(args: Vec<String>) {
    use spirv_tools::val::Validator;
    let (Some(file), Some(out)) = (args.first(), args.get(1)) else {
        eprintln!("usage: native-gpu translate-prog <file.prog> <out dir>");
        std::process::exit(2);
    };
    let b = std::fs::read(file).expect("read the program");
    let w: Vec<u32> = b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let (kind, user_sgprs, n) = (w[1] as u8, w[2] as u16, w[3] as usize);
    let words = &w[4..4 + n];
    let insts = rdna::decode_program(words).expect("decode");
    let (stage, base) = match kind {
        0 => (rdna::translate::Stage::Compute, 0),
        1 => (rdna::translate::Stage::Fragment, 0),
        _ => (rdna::translate::Stage::Vertex, 8),
    };
    let plan = rdna::analysis::analyze(&insts, user_sgprs, base);
    let mut spec = native::compile::native_spec_plain(stage);
    spec.user_sgprs = user_sgprs;
    spec.user_base = base;
    spec.wave64 = !insts.iter().any(|i| i.name().is_some_and(|n| n.ends_with("_saveexec_b32") || n.ends_with("_wrexec_b32")));
    spec.resources = native::compile::resources_for(&insts, &plan);
    spec.lod_stats = native::compile::lod_stats_on() && insts.iter().any(|i| i.name().is_some_and(|n| n.starts_with("image_sample")));
    for e in std::env::var("NATIVE_TP_FMT").unwrap_or_default().split(',').filter(|x| !x.is_empty()) {
        let Some((r, w3)) = e.split_once(':') else { continue };
        let (Ok(r), Ok(w3)) = (r.parse::<usize>(), u32::from_str_radix(w3.trim_start_matches("0x"), 16)) else { continue };
        if let Some(rdna::translate::ResSpec::Buffer { format, dst_sel, .. }) = spec.resources.get_mut(r) {
            *format = ((w3 >> 12) & 0x7F) as u8;
            *dst_sel = (w3 & 0xFFF) as u16;
        }
    }
    println!("{} instructions, kind {kind}, {user_sgprs} user SGPRs, wave64 {}, {} resources", insts.len(), spec.wave64, spec.resources.len());
    std::fs::create_dir_all(out).expect("out dir");
    let val = spirv_tools::val::create(Some(spirv_tools::TargetEnv::Vulkan_1_2));
    for (name, dom) in [("flat", false), ("nested", true)] {
        spec.dom_nest = dom;
        match rdna::translate::native::translate_native(&insts, &plan, &spec) {
            Ok((o, _)) => {
                let bytes: Vec<u8> = o.spirv.iter().flat_map(|x| x.to_le_bytes()).collect();
                std::fs::write(std::path::Path::new(out).join(format!("{name}.spv")), &bytes).expect("write");
                let v = val.validate(&o.spirv, None).map_or_else(|e| format!("invalid: {e}"), |_| "valid".to_string());
                println!("{name}: {} words, {} warnings, {v} (lockstep {}, wave masks {}, masked skips {}, known active {})", o.spirv.len(), o.warnings.len(), o.lockstep, o.wave_masks, o.masked_skips, o.known_active);
                for w in &o.warnings {
                    println!("  warning: {w}");
                }
            }
            Err(e) => println!("{name}: not translated: {e:?}"),
        }
    }
}

/// `pipe-stats --ir`: executable `index` of `pipe`'s internal representations, each written to
/// `<stem><k>.txt` (text as the driver gives it, else its bytes).
fn internal_reps(ep: &ash::khr::pipeline_executable_properties::Device, pipe: ash::vk::Pipeline, index: u32, stem: &std::path::Path, form: &str) {
    use ash::vk;
    let info = vk::PipelineExecutableInfoKHR::default().pipeline(pipe).executable_index(index);
    let get = ep.fp().get_pipeline_executable_internal_representations_khr;
    let mut n = 0u32;
    // SAFETY: a pipeline made with its internal representations captured; the counts' query.
    if unsafe { get(ep.device(), &info, &mut n, std::ptr::null_mut()) } != vk::Result::SUCCESS || n == 0 {
        println!("  [{form}] no internal representations");
        return;
    }
    let mut reps = vec![vk::PipelineExecutableInternalRepresentationKHR::default(); n as usize];
    // SAFETY: n entries; their sizes asked first (no data pointers).
    let _ = unsafe { get(ep.device(), &info, &mut n, reps.as_mut_ptr()) };
    let mut bufs: Vec<Vec<u8>> = reps.iter().map(|r| vec![0u8; r.data_size]).collect();
    for (r, b) in reps.iter_mut().zip(bufs.iter_mut()) {
        r.p_data = b.as_mut_ptr().cast();
    }
    // SAFETY: each entry's buffer of its size.
    let _ = unsafe { get(ep.device(), &info, &mut n, reps.as_mut_ptr()) };
    for (k, (r, b)) in reps.iter().zip(&bufs).enumerate() {
        let name = r.name_as_c_str().map(|c| c.to_string_lossy().into_owned()).unwrap_or_default();
        let data: &[u8] = if r.is_text != 0 { &b[..b.iter().position(|&c| c == 0).unwrap_or(b.len())] } else { b };
        let path = std::path::PathBuf::from(format!("{}{index}_{k}.txt", stem.display()));
        let ok = std::fs::write(&path, data).is_ok();
        println!("  [{form}] internal representation {index}.{k}: {name} ({} bytes{}){}", data.len(), if r.is_text != 0 { ", text" } else { "" }, if ok { format!(" -> {}", path.display()) } else { String::new() });
    }
}

/// `pipe-stats` (see the module documentation).
fn pipe_stats(args: Vec<String>, cwd: &std::path::Path) {
    use ash::vk;
    let mut hashes: Vec<u64> = Vec::new();
    let mut forms: Vec<String> = vec!["plain".to_string()];
    let mut root = None;
    let mut ir = false;
    let mut spec_file: Option<String> = None;
    // (`--local x,y,z` and `--rsrc2 <hex>`: the shape a dispatch's registers gave, as the
    // runtime's `cs_spec` sets it, in place of the program's own.)
    let mut local: Option<[u32; 3]> = None;
    let mut rsrc2: Option<u32> = None;
    let mut it = args.into_iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--hash" => hashes = it.next().unwrap_or_default().split(',').filter_map(|h| u64::from_str_radix(h.trim(), 16).ok()).collect(),
            "--local" => {
                let v: Vec<u32> = it.next().unwrap_or_default().split(',').filter_map(|x| x.trim().parse().ok()).collect();
                if v.len() == 3 {
                    local = Some([v[0], v[1], v[2]]);
                }
            }
            "--rsrc2" => rsrc2 = it.next().and_then(|v| u32::from_str_radix(v.trim().trim_start_matches("0x"), 16).ok()),
            "--forms" => forms = it.next().unwrap_or_default().split('+').map(|s| s.trim().to_string()).collect(),
            "--ir" => ir = true,
            // (`--spec <file>`: the forms start from the spec a counting run wrote,
            // `count-spec-<hash>-<n>.txt`, the runtime's module with its blocks in its order.)
            "--spec" => spec_file = it.next(),
            // (`--lines`: each instruction's operations after an `OpLine` naming it, so that a
            // pipeline's machine code taken under Nsight Graphics (its `ucode.elf`, read with
            // nvdisasm --print-line-info) names the instruction each machine instruction is of.)
            "--lines" => rdna::translate::DEBUG_LINES.store(true, std::sync::atomic::Ordering::Relaxed),
            _ => root = Some(std::path::PathBuf::from(a)),
        }
    }
    let Some(root) = root.or_else(|| native::game_dir_from(cwd)) else {
        eprintln!("no game folder");
        std::process::exit(2);
    };
    // (Before the device is made: the extension is asked for by this switch.)
    unsafe { std::env::set_var("DS_NATIVE_PIPE_STATS", "1") };
    let gpu = match native::gpu::Gpu::new() {
        Ok(g) => g,
        Err(e) => {
            eprintln!("native-gpu: {e}");
            std::process::exit(1);
        }
    };
    let Some(ep) = gpu.exec_props.as_ref() else {
        eprintln!("native-gpu: the device has no VK_KHR_pipeline_executable_properties");
        std::process::exit(1);
    };
    println!("device: {} (subgroups of {})", gpu.name, gpu.subgroup_size);
    let (bundles, _) = shaderlib::read_game(&root);
    for &want in &hashes {
        let mut found = false;
        'lib: for b in &bundles {
            for p in &b.programs {
                let Some(o) = shaderlib::Object::parse(&p.object) else { continue };
                if o.kind() != shaderlib::Kind::Compute {
                    continue;
                }
                let start = o.program_offset().unwrap_or(0) as usize / 4;
                let code = p.code.get(start..).unwrap_or(&[]);
                let end = rdna::decode_program(code).ok().and_then(|v| v.last().map(|l| (l.pc / 4 + l.len as u32) as usize)).unwrap_or(code.len()).min(code.len());
                if shaderlib::hash_words(&code[..end]) != want {
                    continue;
                }
                found = true;
                let pp = match native::compile::prepare(p) {
                    Ok(x) => x,
                    Err(e) => {
                        println!("{want:016x}: prepare: {e}");
                        break 'lib;
                    }
                };
                println!("{want:016x} {}: {} instructions, wave64 {}, local {:?}", b.path, pp.insts.len(), pp.spec.wave64, pp.spec.cs_local_size);
                for f in &forms {
                    let mut q = native::compile::Prepared { kind: pp.kind, insts: pp.insts.clone(), plan: pp.plan.clone(), spec: pp.spec.clone() };
                    if let Some(f) = &spec_file {
                        match std::fs::read_to_string(f).ok().and_then(|t| rdna::translate::Spec::from_words(t.trim())) {
                            Some(s) => q.spec = s,
                            None => {
                                println!("no spec read from {f}");
                                break 'lib;
                            }
                        }
                    }
                    if let Some(l) = local {
                        q.spec.cs_local_size = l;
                    }
                    if let Some(r) = rsrc2 {
                        q.spec.cs_rsrc2 = r;
                    }
                    let has = |t: &str| f.split(',').any(|x| x.trim() == t);
                    if has("nolock") {
                        q.spec.lockstep_off = true;
                    }
                    if has("noguards") {
                        q.spec.lane_guards = false;
                    }
                    if has("wavesg") {
                        q.spec.wave_sg = true;
                    }
                    // (`nest`: the blocks nested by dominators, as the runtime translates them.)
                    if has("nest") {
                        q.spec.dom_nest = true;
                    }
                    // (`smemwide`: scalar buffer loads read whole, `Spec::smem_wide`.)
                    if has("smemwide") {
                        q.spec.smem_wide = true;
                    }
                    // (`lean`: the lean loads, `Spec::lean_loads`, as the runtime sets them.)
                    if has("lean") {
                        q.spec.lean_loads = true;
                    }
                    // (`groups`: scalar loads in groups, `Spec::smem_groups`, as the runtime sets
                    // them; `nogroups` off, for a spec read with `--spec`.)
                    if has("groups") {
                        q.spec.smem_groups = true;
                    }
                    if has("nogroups") {
                        q.spec.smem_groups = false;
                    }
                    // (`perlane` / `votes`: translated per lane, `Spec::per_lane` (with
                    // `Spec::lane_votes`), as main's list has the runtime translate some programs.)
                    if has("perlane") || has("votes") {
                        q.spec.per_lane = true;
                        q.spec.lane_votes = has("votes");
                    }
                    // (`depth`: compared images bound to depth views, the runtime's variant there.)
                    if has("depth") {
                        native::compile::compare_on_depth(&mut q);
                    }
                    // (`counts`: the blocks' executions counted, `Spec::exec_counts`, the
                    // runtime's `DS_NATIVE_COUNT_PROGS`.)
                    q.spec.exec_counts = has("counts");
                    let (out, _) = match native::compile::compile(&q) {
                        Ok(x) => x,
                        Err(e) => {
                            println!("  [{f}] compile: {e}");
                            continue;
                        }
                    };
                    let Ok((set0, layout)) = gpu.module_layout(&out.bindings) else {
                        println!("  [{f}] no layout");
                        continue;
                    };
                    let code = native::gpu::device_code(&out.spirv);
                    let made = unsafe { gpu.device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None) };
                    let Ok(sm) = made else {
                        println!("  [{f}] no module");
                        continue;
                    };
                    let stage = native::gpu::stage_info(vk::ShaderStageFlags::COMPUTE, sm);
                    let flags = if ir { vk::PipelineCreateFlags::CAPTURE_STATISTICS_KHR | vk::PipelineCreateFlags::CAPTURE_INTERNAL_REPRESENTATIONS_KHR } else { vk::PipelineCreateFlags::CAPTURE_STATISTICS_KHR };
                    let info = [vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout).flags(flags)];
                    let t0 = std::time::Instant::now();
                    let r = unsafe { gpu.device.create_compute_pipelines(vk::PipelineCache::null(), &info, None) };
                    let dt = t0.elapsed();
                    unsafe { gpu.device.destroy_shader_module(sm, None) };
                    match r {
                        Ok(v) => {
                            let pipe = v[0];
                            let mut parts = vec![format!("{} words", out.spirv.len()), format!("lockstep {}", out.lockstep), format!("one subgroup {}", out.wave_sg), format!("made in {:.2} s", dt.as_secs_f64())];
                            let execs = unsafe { ep.get_pipeline_executable_properties(&vk::PipelineInfoKHR::default().pipeline(pipe)) }.unwrap_or_default();
                            for (i, x) in execs.iter().enumerate() {
                                let stats = unsafe { ep.get_pipeline_executable_statistics(&vk::PipelineExecutableInfoKHR::default().pipeline(pipe).executable_index(i as u32)) }.unwrap_or_default();
                                for s in &stats {
                                    let name = s.name_as_c_str().map(|c| c.to_string_lossy().into_owned()).unwrap_or_default();
                                    let v = unsafe {
                                        match s.format {
                                            vk::PipelineExecutableStatisticFormatKHR::BOOL32 => format!("{}", s.value.b32),
                                            vk::PipelineExecutableStatisticFormatKHR::INT64 => format!("{}", s.value.i64),
                                            vk::PipelineExecutableStatisticFormatKHR::UINT64 => format!("{}", s.value.u64),
                                            vk::PipelineExecutableStatisticFormatKHR::FLOAT64 => format!("{:.2}", s.value.f64),
                                            _ => "?".to_string(),
                                        }
                                    };
                                    parts.push(format!("{}{name} {v}", if execs.len() > 1 { format!("{}:", x.name_as_c_str().map(|c| c.to_string_lossy().into_owned()).unwrap_or_default()) } else { String::new() }));
                                }
                            }
                            println!("  [{f}] {}", parts.join(", "));
                            if ir {
                                for i in 0..execs.len() {
                                    internal_reps(ep, pipe, i as u32, &cwd.join("local-data").join("native").join(format!("{want:016x}-{}-ir", f.replace([',', ' '], "_"))), f);
                                }
                            }
                            unsafe { gpu.device.destroy_pipeline(pipe, None) };
                        }
                        Err(e) => println!("  [{f}] no pipeline: {e:?}"),
                    }
                    unsafe {
                        gpu.device.destroy_pipeline_layout(layout, None);
                        gpu.device.destroy_descriptor_set_layout(set0, None);
                    }
                }
                break 'lib;
            }
        }
        if !found {
            println!("{want:016x}: not in the library");
        }
    }
}

fn compile_time(args: Vec<String>, cwd: &std::path::Path) {
    let mut every = 150usize;
    let mut root = None;
    // (`--marked`: only the programs that store, each made plain and with alone mode's store marks
    // in the runtime's form (the touch test, held pages, partitioned lanes where the device has
    // them), the order alternated, both timed with their blocks. Run with `DS_NATIVE_COLD=1` so
    // the driver's caches miss.)
    // (`--pair <a> <b>`: two forms of each such program, each a comma list of `marks` and
    // `noguards` (no lane-guard branches, `Spec::lane_guards` off: each VALU result selected by
    // the lane's active bit); `--marked` is `--pair "" marks`.)
    let mut marked = false;
    let mut forms: [String; 2] = [String::new(), "marks".to_string()];
    let mut it = args.into_iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--every" => every = it.next().and_then(|v| v.parse().ok()).unwrap_or(150).max(1),
            "--marked" => marked = true,
            "--pair" => {
                marked = true;
                forms = [it.next().unwrap_or_default(), it.next().unwrap_or_default()];
            }
            _ => root = Some(std::path::PathBuf::from(a)),
        }
    }
    let Some(root) = root.or_else(|| native::game_dir_from(cwd)) else {
        eprintln!("no game folder");
        std::process::exit(2);
    };
    let gpu = match native::gpu::Gpu::new() {
        Ok(g) => g,
        Err(e) => {
            eprintln!("native-gpu: {e}");
            std::process::exit(1);
        }
    };
    println!("device: {} (subgroups of {})", gpu.name, gpu.subgroup_size);
    let (bundles, _) = shaderlib::read_game(&root);
    let mut seen = HashSet::new();
    let mut progs = Vec::new();
    for b in &bundles {
        for p in &b.programs {
            let Some(o) = shaderlib::Object::parse(&p.object) else { continue };
            if o.kind() != shaderlib::Kind::Compute {
                continue;
            }
            let start = o.program_offset().unwrap_or(0) as usize / 4;
            let code = p.code.get(start..).unwrap_or(&[]);
            let end = rdna::decode_program(code).ok().and_then(|v| v.last().map(|l| (l.pc / 4 + l.len as u32) as usize)).unwrap_or(code.len()).min(code.len());
            if seen.insert(shaderlib::hash_words(&code[..end])) {
                progs.push((b.origin.name(), p));
            }
        }
    }
    let mut rows = Vec::new();
    // (`--marked`: plain seconds, marked seconds, plain blocks, marked blocks.)
    let mut pairs: Vec<(f64, f64, usize, usize)> = Vec::new();
    let mut overs = 0usize;
    for (n, &(origin, p)) in progs.iter().enumerate() {
        if n % every != 0 {
            continue;
        }
        let pp = match native::compile::prepare(p) {
            Ok(x) => x,
            Err(e) => {
                println!("prepare: {e}");
                continue;
            }
        };
        if marked {
            if !pp.plan.resources.iter().any(|r| r.written) {
                continue;
            }
            // (Each side's form; a marked one over the limit made unmarked, as the runtime does.)
            let form = |f: &str, marks: bool| {
                let mut p = native::compile::Prepared { kind: pp.kind, insts: pp.insts.clone(), plan: pp.plan.clone(), spec: pp.spec.clone() };
                let has = |t: &str| f.split(',').any(|x| x.trim() == t);
                if marks && has("marks") {
                    p.spec.write_marks = true;
                    p.spec.touch_test = true;
                    p.spec.marks_held = true;
                    p.spec.marks_part = gpu.partitioned;
                }
                if marks && has("marks") && has("call") {
                    p.spec.marks_call = true;
                }
                // (The marks' parts left out, for their share of the time: the page touches, the
                // held pages' test.)
                if marks && has("marks") && has("untouched") {
                    p.spec.marks_untouched = true;
                }
                if marks && has("marks") && has("noheld") {
                    p.spec.marks_held = false;
                }
                if has("noguards") {
                    p.spec.lane_guards = false;
                }
                p
            };
            let mut outs = Vec::with_capacity(2);
            let mut blocks = [0usize; 2];
            let mut over = false;
            for (k, f) in forms.iter().enumerate() {
                let Ok((mut out, _)) = native::compile::compile(&form(f, true)) else { break };
                if native::exec::spv_blocks(&out.spirv) > native::exec::MARKED_BLOCKS_MAX && f.split(',').any(|x| x.trim() == "marks") {
                    over = true;
                    let Ok((o, _)) = native::compile::compile(&form(f, false)) else { break };
                    out = o;
                }
                blocks[k] = native::exec::spv_blocks(&out.spirv);
                outs.push(out);
            }
            if outs.len() < 2 {
                continue;
            }
            if over {
                overs += 1;
            }
            let mut times = [None, None];
            let order: [usize; 2] = if pairs.len() % 2 == 0 { [0, 1] } else { [1, 0] };
            for &which in &order {
                let out = &outs[which];
                let Ok((set0, layout)) = gpu.module_layout(&out.bindings) else { continue };
                let code = native::gpu::cold_code(&out.spirv);
                if let Ok((pipe, dt)) = gpu.compute_pipeline(&code, layout) {
                    times[which] = Some(dt.as_secs_f64());
                    unsafe { gpu.device.destroy_pipeline(pipe, None) };
                }
                unsafe {
                    gpu.device.destroy_pipeline_layout(layout, None);
                    gpu.device.destroy_descriptor_set_layout(set0, None);
                }
            }
            if let [Some(a), Some(b)] = times {
                println!("{origin} cs: {} instructions: [{}] {:.3} s ({} blocks), [{}] {:.3} s ({} blocks){}", pp.insts.len(), forms[0], a, blocks[0], forms[1], b, blocks[1], if over { ", a marked form over the limit: made unmarked" } else { "" });
                pairs.push((a, b, blocks[0], blocks[1]));
            }
            continue;
        }
        let (out, _) = match native::compile::compile(&pp) {
            Ok(x) => x,
            Err(e) => {
                println!("compile: {e}");
                continue;
            }
        };
        let (set0, layout) = match gpu.module_layout(&out.bindings) {
            Ok(x) => x,
            Err(e) => {
                println!("layout: {e}");
                continue;
            }
        };
        match gpu.compute_pipeline(&out.spirv, layout) {
            Ok((pipe, dt)) => {
                rows.push((origin, pp.insts.len(), out.spirv.len(), dt.as_secs_f64()));
                println!("{origin} cs: {} instructions, {} words: {:.3} s", pp.insts.len(), out.spirv.len(), dt.as_secs_f64());
                unsafe { gpu.device.destroy_pipeline(pipe, None) };
            }
            Err(e) => println!("{origin} cs: {} words: {e}", out.spirv.len()),
        }
        unsafe {
            gpu.device.destroy_pipeline_layout(layout, None);
            gpu.device.destroy_descriptor_set_layout(set0, None);
        }
    }
    if marked {
        let (a, b): (f64, f64) = pairs.iter().fold((0.0, 0.0), |(x, y), p| (x + p.0, y + p.1));
        let (ba, bb): (usize, usize) = pairs.iter().fold((0, 0), |(x, y), p| (x + p.2, y + p.3));
        let mut r: Vec<f64> = pairs.iter().map(|p| p.1 / p.0.max(1e-9)).collect();
        r.sort_by(|x, y| x.partial_cmp(y).unwrap());
        let q = |f: f64| r.get(((r.len() as f64 - 1.0) * f).round() as usize).copied().unwrap_or(0.0);
        println!(
            "[{}] against [{}] on {} (cold: {}): {} programs that store ({} with a marked form over the limit, made unmarked), of {} distinct (every {every}th): {:.2} s against {:.2} s ({:.0}%), blocks {} against {} ({:.0}%), the ratio p10 {:.2} p50 {:.2} p90 {:.2} max {:.2}",
            forms[1],
            forms[0],
            gpu.name,
            native::gpu::cold().is_some(),
            pairs.len(),
            overs,
            progs.len(),
            b,
            a,
            100.0 * b / a.max(1e-9),
            bb,
            ba,
            100.0 * bb as f64 / (ba as f64).max(1.0),
            q(0.1),
            q(0.5),
            q(0.9),
            q(1.0)
        );
        return;
    }
    let mut t: Vec<f64> = rows.iter().map(|r| r.3).collect();
    t.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let q = |f: f64| t.get(((t.len() as f64 - 1.0) * f).round() as usize).copied().unwrap_or(0.0);
    let total: f64 = t.iter().sum();
    let words: f64 = rows.iter().map(|r| r.2 as f64).sum();
    let summary = format!(
        "native compute pipelines on {}: {} of {} distinct programs (every {every}th), compile p50 {:.3} s, p90 {:.3} s, max {:.3} s, mean {:.3} s ({:.3} s per 10k words); all {} at the mean: {:.0} s on one thread",
        gpu.name,
        rows.len(),
        progs.len(),
        q(0.5),
        q(0.9),
        q(1.0),
        total / rows.len().max(1) as f64,
        total / (words / 10_000.0).max(1e-9),
        progs.len(),
        total / rows.len().max(1) as f64 * progs.len() as f64
    );
    println!("{summary}");
    let out = cwd.join("local-data").join("native");
    if std::fs::create_dir_all(&out).is_ok() {
        let lines: Vec<String> = rows.iter().map(|r| format!("{} {} {} {:.4}", r.0, r.1, r.2, r.3)).collect();
        let _ = std::fs::write(out.join("compile-time.txt"), format!("{summary}\n{}\n", lines.join("\n")));
    }
}

/// `mark-time`'s forms: (name, write marks, touch test, partitioned, capability lines deduplicated).
const MARK_FORMS: [(&str, bool, bool, bool, bool); 6] = [
    ("plain", false, false, false, false),
    ("ballot", true, false, false, false),
    ("touch", true, true, false, false),
    ("fe2", true, true, true, false),
    ("fe2-dedup", true, true, true, true),
    ("ballot-dedup", true, false, false, true),
];

/// A module's blocks (OpLabel) and capability and extension lines.
fn spv_counts(w: &[u32]) -> (usize, usize) {
    let (mut labels, mut caps) = (0, 0);
    let mut i = 5;
    while i < w.len() {
        let n = (w[i] >> 16) as usize;
        if n == 0 {
            break;
        }
        match w[i] & 0xffff {
            248 => labels += 1,
            10 | 17 => caps += 1,
            _ => {}
        }
        i += n;
    }
    (labels, caps)
}

/// The module with its repeated OpCapability and OpExtension lines left out.
fn spv_dedup(w: &[u32]) -> Vec<u32> {
    let mut out = w[..5.min(w.len())].to_vec();
    let mut seen = HashSet::new();
    let mut i = 5;
    while i < w.len() {
        let n = (w[i] >> 16) as usize;
        if n == 0 || i + n > w.len() {
            out.extend_from_slice(&w[i..]);
            break;
        }
        let ins = &w[i..i + n];
        if matches!(w[i] & 0xffff, 10 | 17) && !seen.insert(ins.to_vec()) {
            i += n;
            continue;
        }
        out.extend_from_slice(ins);
        i += n;
    }
    out
}

fn mark_time(args: Vec<String>, cwd: &std::path::Path) {
    let (mut hash, mut limit, mut form, mut forms, mut root) = (None, 60u64, None, None, None);
    let mut it = args.into_iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--hash" => hash = it.next().and_then(|v| u64::from_str_radix(v.trim_start_matches("0x"), 16).ok()),
            "--limit" => limit = it.next().and_then(|v| v.parse().ok()).unwrap_or(60),
            "--form" => form = it.next(),
            "--forms" => forms = it.next(),
            _ => root = Some(std::path::PathBuf::from(a)),
        }
    }
    let Some(hash) = hash else {
        eprintln!("mark-time --hash <h>");
        std::process::exit(2);
    };
    let Some(root) = root.or_else(|| native::game_dir_from(cwd)) else {
        eprintln!("no game folder");
        std::process::exit(2);
    };
    let Some(form) = form else {
        // (The parent: each form in a child, ended past the limit.)
        let exe = std::env::current_exe().expect("the tool");
        for f in MARK_FORMS.iter().map(|f| f.0) {
            if forms.as_ref().is_some_and(|l: &String| !l.split(',').any(|x| x == f)) {
                continue;
            }
            let mut c = match std::process::Command::new(&exe).args(["mark-time", "--hash", &format!("{hash:016x}"), "--form", f]).arg(&root).spawn() {
                Ok(c) => c,
                Err(e) => {
                    println!("{f}: not started: {e}");
                    continue;
                }
            };
            let t = std::time::Instant::now();
            loop {
                match c.try_wait() {
                    Ok(Some(_)) => break,
                    Ok(None) if t.elapsed().as_secs() >= limit => {
                        let _ = c.kill();
                        let _ = c.wait();
                        println!("{f}: the driver still making the pipeline after {limit} s: ended");
                        break;
                    }
                    Ok(None) => std::thread::sleep(std::time::Duration::from_millis(100)),
                    Err(e) => {
                        println!("{f}: {e}");
                        break;
                    }
                }
            }
        }
        return;
    };
    let Some(&(name, marks, touch, part, dedup)) = MARK_FORMS.iter().find(|f| f.0 == form) else {
        eprintln!("no form {form}");
        std::process::exit(2);
    };
    let gpu = match native::gpu::Gpu::new() {
        Ok(g) => g,
        Err(e) => {
            eprintln!("native-gpu: {e}");
            std::process::exit(1);
        }
    };
    let (bundles, _) = shaderlib::read_game(&root);
    let mut found = None;
    'find: for b in &bundles {
        for p in &b.programs {
            let Some(o) = shaderlib::Object::parse(&p.object) else { continue };
            let start = o.program_offset().unwrap_or(0) as usize / 4;
            let code = p.code.get(start..).unwrap_or(&[]);
            let end = rdna::decode_program(code).ok().and_then(|v| v.last().map(|l| (l.pc / 4 + l.len as u32) as usize)).unwrap_or(code.len()).min(code.len());
            if shaderlib::hash_words(&code[..end]) == hash {
                found = Some(p);
                break 'find;
            }
        }
    }
    let Some(p) = found else {
        println!("{name}: no program {hash:016x} in the library");
        std::process::exit(1);
    };
    let mut pp = match native::compile::prepare(p) {
        Ok(x) => x,
        Err(e) => {
            println!("{name}: prepare: {e}");
            std::process::exit(1);
        }
    };
    pp.spec.write_marks = marks;
    pp.spec.touch_test = touch;
    pp.spec.marks_part = part && gpu.partitioned;
    let (out, _) = match native::compile::compile(&pp) {
        Ok(x) => x,
        Err(e) => {
            println!("{name}: compile: {e}");
            std::process::exit(1);
        }
    };
    let spirv = if dedup { spv_dedup(&out.spirv) } else { out.spirv.clone() };
    let (blocks, caps) = spv_counts(&spirv);
    let dir = std::path::Path::new("local-data").join("native").join("marks");
    let _ = std::fs::create_dir_all(&dir);
    let bytes: Vec<u8> = spirv.iter().flat_map(|w| w.to_le_bytes()).collect();
    let _ = std::fs::write(dir.join(format!("{hash:016x}-{name}.spv")), bytes);
    println!("{name}: {} instructions, {} words, {blocks} blocks, {caps} capability and extension lines; making the pipeline...", pp.insts.len(), spirv.len());
    let (set0, layout) = match gpu.module_layout(&out.bindings) {
        Ok(x) => x,
        Err(e) => {
            println!("{name}: layout: {e}");
            std::process::exit(1);
        }
    };
    match gpu.compute_pipeline(&spirv, layout) {
        Ok((pipe, dt)) => {
            println!("{name}: made in {:.3} s", dt.as_secs_f64());
            unsafe { gpu.device.destroy_pipeline(pipe, None) };
        }
        Err(e) => println!("{name}: {e}"),
    }
    unsafe {
        gpu.device.destroy_pipeline_layout(layout, None);
        gpu.device.destroy_descriptor_set_layout(set0, None);
    }
}

/// `cross-lane-census <programs dir>` (diagnosis): of the kept programs (`.prog`, the preparation's),
/// those with cross-lane instructions (DPP, lane reads, permutes, `rdna::cross_lane`) by stage.
fn cross_lane_census(args: Vec<String>) {
    let Some(dir) = args.first() else {
        eprintln!("usage: native-gpu cross-lane-census <programs dir>");
        std::process::exit(2);
    };
    let mut by: std::collections::BTreeMap<u8, (u32, u32, u32)> = std::collections::BTreeMap::new();
    for e in std::fs::read_dir(dir).expect("read the programs folder").flatten() {
        let Ok(b) = std::fs::read(e.path()) else { continue };
        let w: Vec<u32> = b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        if w.len() < 4 || w.len() < 4 + w[3] as usize {
            continue;
        }
        let (kind, n) = (w[1] as u8, w[3] as usize);
        let Ok(insts) = rdna::decode_program(&w[4..4 + n]) else { continue };
        let lanes = insts.iter().filter(|i| rdna::cross_lane(i)).count() as u32;
        let x = by.entry(kind).or_insert((0, 0, 0));
        x.0 += 1;
        if lanes > 0 {
            x.1 += 1;
            x.2 += lanes;
        }
    }
    for (kind, (all, with, n)) in by {
        println!("kind {kind}: {all} programs, {with} with cross-lane instructions ({n} instructions)");
    }
}

/// `gather-bw`: see the module's comment. Each form `reps` times in one command buffer (the marks
/// set again before each gather), timed by the wall clock around the submission, an empty one's
/// time taken off.
fn gather_bw(pages: u32, reps: u32) {
    use ash::vk;
    use rdna::kernels as k;
    let gpu = match native::gpu::Gpu::new() {
        Ok(g) => g,
        Err(e) => {
            eprintln!("native-gpu: {e}");
            std::process::exit(1);
        }
    };
    println!("device: {}; {pages} pages ({} MiB), {reps} times a form", gpu.name, pages as u64 * 4096 >> 20);
    let bytes = pages as u64 * 4096;
    let src = gpu.buffer(bytes, false).expect("source");
    // (The destination: host memory imported, as guest memory is.)
    let layout = std::alloc::Layout::from_size_align(bytes as usize, 1 << 16).expect("layout");
    let host = unsafe { std::alloc::alloc_zeroed(layout) };
    let dst = gpu.import_host(host as u64, bytes).expect("import");
    let wc = gpu.buffer(bytes, true).expect("write-combined buffer");
    let marks_bytes = k::MARK_TOTAL_WORDS as u64 * 4;
    let marks = gpu.buffer_usage(marks_bytes, false, vk::BufferUsageFlags::INDIRECT_BUFFER).expect("marks");
    let records = 1024u32;
    let ring_bytes = (k::WB_GATHER_HEADER_DWORDS as u64 + records as u64 * k::WB_GATHER_RECORD_DWORDS as u64 + k::WB_LANDED_N as u64) * 4;
    let (ring, _) = gpu.buffer_cached(ring_bytes).expect("ring");
    let wanted_bytes = k::MARK_SPAN_BYTES / 4096 / 8;
    let wanted = gpu.buffer(wanted_bytes, true).expect("wanted");
    let table_bytes = k::MARK_SPAN_BYTES / (16 << 10) * 8;
    let table = gpu.buffer(table_bytes, true).expect("table");
    let list = gpu.buffer(4 * (4 + pages as u64), true).expect("list");
    unsafe {
        std::ptr::write_bytes(ring.ptr, 0, ring_bytes as usize);
        std::ptr::write_bytes(wanted.ptr, 0, wanted_bytes as usize);
        std::ptr::write_bytes(table.ptr, 0, table_bytes as usize);
        let l = list.ptr as *mut u32;
        l.write(pages);
        l.add(1).write(1);
        l.add(2).write(1);
        l.add(3).write(0);
        for i in 0..pages {
            l.add(4 + i as usize).write(i);
        }
    }
    let set_table = |base: u64| unsafe {
        let t = table.ptr as *mut u64;
        for b in 0..(pages as usize).div_ceil(4) {
            t.add(b).write(base + 16384 * b as u64);
        }
    };
    let binds = [
        rdna::translate::Binding { binding: 0, kind: rdna::translate::BindingKind::Marks },
        rdna::translate::Binding { binding: 1, kind: rdna::translate::BindingKind::Debug },
        rdna::translate::Binding { binding: 2, kind: rdna::translate::BindingKind::Gds },
        rdna::translate::Binding { binding: 3, kind: rdna::translate::BindingKind::Watchdog },
    ];
    let (set_layout, pl) = gpu.module_layout(&binds).expect("layout");
    let (_pool, set) = gpu.buffer_set(set_layout, &[(0, vk::DescriptorType::STORAGE_BUFFER, marks.buffer, marks.size), (1, vk::DescriptorType::STORAGE_BUFFER, ring.buffer, ring.size), (2, vk::DescriptorType::STORAGE_BUFFER, wanted.buffer, wanted.size), (3, vk::DescriptorType::STORAGE_BUFFER, table.buffer, table.size)]).expect("set");
    let (pipe, _) = gpu.compute_pipeline(&k::native_wb_gather(), pl).expect("pipeline");
    let full = |d: &ash::Device, cb: vk::CommandBuffer| unsafe {
        let mb = [vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::MEMORY_WRITE).dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)];
        d.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::ALL_COMMANDS, vk::DependencyFlags::empty(), &mb, &[], &[]);
    };
    // (The source filled, the marks zeroed and the list set.)
    gpu.run(|d, cb| unsafe {
        d.cmd_fill_buffer(cb, src.buffer, 0, vk::WHOLE_SIZE, 0x3f80_0001);
        d.cmd_fill_buffer(cb, marks.buffer, 0, vk::WHOLE_SIZE, 0);
        full(d, cb);
        d.cmd_copy_buffer(cb, list.buffer, marks.buffer, &[vk::BufferCopy { src_offset: 0, dst_offset: k::MARK_LIST_AT as u64 * 4, size: 4 * (4 + pages as u64) }]);
        full(d, cb);
    }).expect("setup");
    let time = |f: &dyn Fn(&ash::Device, vk::CommandBuffer)| -> f64 {
        let mut best = f64::MAX;
        for _ in 0..3 {
            let t = std::time::Instant::now();
            gpu.run(|d, cb| f(d, cb)).expect("run");
            best = best.min(t.elapsed().as_secs_f64());
        }
        best
    };
    let empty = time(&|d, cb| {
        for _ in 0..reps {
            full(d, cb);
        }
    });
    let report = |what: &str, t: f64| {
        let each = (t - empty).max(0.0) / reps as f64;
        println!("{what}: {:.1} us each, {:.2} GB/s", each * 1e6, bytes as f64 / each / 1e9);
    };
    let marks_words = pages as u64 * 32 * 4;
    let gather = |d: &ash::Device, cb: vk::CommandBuffer| unsafe {
        d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe);
        d.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, pl, 0, &[set, gpu.heap_set], &[]);
        let pc: Vec<u8> = [records - 1, src.address as u32, (src.address >> 32) as u32, 0].iter().flat_map(|w| w.to_le_bytes()).collect();
        d.cmd_push_constants(cb, pl, vk::ShaderStageFlags::COMPUTE, 0, &pc);
        for _ in 0..reps {
            d.cmd_fill_buffer(cb, marks.buffer, 0, marks_words, u32::MAX);
            full(d, cb);
            d.cmd_dispatch(cb, pages, 1, 1);
            full(d, cb);
        }
    };
    set_table(dst.address);
    let marks_only = time(&|d, cb| unsafe {
        for _ in 0..reps {
            d.cmd_fill_buffer(cb, marks.buffer, 0, marks_words, u32::MAX);
            full(d, cb);
            full(d, cb);
        }
    });
    let t = time(&gather);
    let each = (t - marks_only).max(0.0) / reps as f64;
    println!("gather into imported host memory: {:.1} us each, {:.2} GB/s (the marks' refill taken off: {:.1} us)", each * 1e6, bytes as f64 / each / 1e9, (marks_only - empty) / reps as f64 * 1e6);
    let ok = unsafe { std::slice::from_raw_parts(host as *const u32, (bytes / 4) as usize) }.iter().all(|&w| w == 0x3f80_0001);
    println!("  the destination holds the source: {ok}");
    set_table(wc.address);
    let t = time(&gather);
    let each = (t - marks_only).max(0.0) / reps as f64;
    println!("gather into a write-combined buffer: {:.1} us each, {:.2} GB/s", each * 1e6, bytes as f64 / each / 1e9);
    let t = time(&|d, cb| unsafe {
        for _ in 0..reps {
            d.cmd_copy_buffer(cb, src.buffer, dst.buffer, &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: bytes }]);
            full(d, cb);
        }
    });
    report("copy into imported host memory, whole", t);
    let regions: Vec<vk::BufferCopy> = (0..pages as u64).map(|p| vk::BufferCopy { src_offset: p * 4096, dst_offset: p * 4096, size: 4096 }).collect();
    let t = time(&|d, cb| unsafe {
        for _ in 0..reps {
            d.cmd_copy_buffer(cb, src.buffer, dst.buffer, &regions);
            full(d, cb);
        }
    });
    report("copy into imported host memory, page by page", t);
    let t = time(&|d, cb| unsafe {
        for _ in 0..reps {
            d.cmd_copy_buffer(cb, src.buffer, wc.buffer, &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: bytes }]);
            full(d, cb);
        }
    });
    report("copy into a write-combined buffer, whole", t);
    unsafe {
        gpu.device.destroy_pipeline(pipe, None);
    }
    gpu.free_buffer(dst);
    unsafe { std::alloc::dealloc(host, layout) };
}

/// This process's private bytes (its commit charge).
fn private_bytes() -> u64 {
    use windows_sys::Win32::System::ProcessStatus::{GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS, PROCESS_MEMORY_COUNTERS_EX};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut c: PROCESS_MEMORY_COUNTERS_EX = unsafe { std::mem::zeroed() };
    c.cb = std::mem::size_of::<PROCESS_MEMORY_COUNTERS_EX>() as u32;
    let ok = unsafe { GetProcessMemoryInfo(GetCurrentProcess(), &mut c as *mut PROCESS_MEMORY_COUNTERS_EX as *mut PROCESS_MEMORY_COUNTERS, c.cb) };
    if ok == 0 { 0 } else { c.PrivateUsage as u64 }
}

/// `pipe-bench`: see the module's notes.
fn pipe_bench(args: Vec<String>, cwd: &std::path::Path) {
    use ash::vk;
    use native::pbin;
    let mut every = 8usize;
    let mut max = 400usize;
    let mut threads = 6usize;
    let mut root = None;
    // (`--cross <dir>`: the cache data and per-pipeline caches across processes: the first run
    // saves them there, a later one only makes the pipelines from what it finds.)
    let mut cross: Option<std::path::PathBuf> = None;
    let mut it = args.into_iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--every" => every = it.next().and_then(|v| v.parse().ok()).unwrap_or(8).max(1),
            "--max" => max = it.next().and_then(|v| v.parse().ok()).unwrap_or(400).max(1),
            "--threads" => threads = it.next().and_then(|v| v.parse().ok()).unwrap_or(6).max(1),
            "--cross" => cross = it.next().map(std::path::PathBuf::from),
            _ => root = Some(std::path::PathBuf::from(a)),
        }
    }
    let Some(root) = root.or_else(|| native::game_dir_from(cwd)) else {
        eprintln!("no game folder");
        std::process::exit(2);
    };
    let gpu = match native::gpu::Gpu::new() {
        Ok(g) => g,
        Err(e) => {
            eprintln!("native-gpu: {e}");
            std::process::exit(1);
        }
    };
    println!("device: {}; pipeline binaries: {} ({}), the driver's own cache {}", gpu.name, if gpu.pbin.is_some() { "on" } else { "off" }, gpu.pbin_said, if gpu.pbin_internal_off { "off" } else { "on" });
    let Some(pb) = gpu.pbin.as_ref() else {
        eprintln!("pipe-bench: no pipeline binaries (DS_NATIVE_PBIN=1, and a device with VK_KHR_pipeline_binary and VK_KHR_maintenance5)");
        std::process::exit(1);
    };
    // The modules: every Nth distinct compute program, translated (N3's native modules).
    let (bundles, _) = shaderlib::read_game(&root);
    let mut seen = HashSet::new();
    let mut progs = Vec::new();
    for b in &bundles {
        for p in &b.programs {
            let Some(o) = shaderlib::Object::parse(&p.object) else { continue };
            if o.kind() != shaderlib::Kind::Compute {
                continue;
            }
            let start = o.program_offset().unwrap_or(0) as usize / 4;
            let code = p.code.get(start..).unwrap_or(&[]);
            let end = rdna::decode_program(code).ok().and_then(|v| v.last().map(|l| (l.pc / 4 + l.len as u32) as usize)).unwrap_or(code.len()).min(code.len());
            if seen.insert(shaderlib::hash_words(&code[..end])) {
                progs.push(p);
            }
        }
    }
    let t0 = std::time::Instant::now();
    let mut mods: Vec<(Vec<u32>, vk::DescriptorSetLayout, vk::PipelineLayout)> = Vec::new();
    for (n, p) in progs.iter().enumerate() {
        if n % every != 0 || mods.len() >= max {
            continue;
        }
        let Ok(pp) = native::compile::prepare(p) else { continue };
        let Ok((out, _)) = native::compile::compile(&pp) else { continue };
        let Ok((set0, layout)) = gpu.module_layout(&out.bindings) else { continue };
        mods.push((native::gpu::device_code(&out.spirv).into_owned(), set0, layout));
    }
    println!("{} modules translated in {:.1} s (every {every}th of {} compute programs)", mods.len(), t0.elapsed().as_secs_f64(), progs.len());
    let d = &gpu.device;
    let cross_read = cross.as_ref().is_some_and(|c| c.join("cache.bin").exists());
    // One pipeline: its module, then the create info with the chain `via` asks for (0 plain,
    // 1 the capture flag, 2 binaries), through `cache`.
    let make = |m: &(Vec<u32>, vk::DescriptorSetLayout, vk::PipelineLayout), via: u8, bins: &[pbin::Binary], cache: vk::PipelineCache| -> Result<(vk::Pipeline, f64), String> {
        let sm = unsafe { d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&m.0), None) }.map_err(|e| format!("module: {e:?}"))?;
        let stage = native::gpu::stage_info(vk::ShaderStageFlags::COMPUTE, sm);
        let mut ci = vk::ComputePipelineCreateInfo::default().stage(stage).layout(m.2);
        let mut f2 = vk::PipelineCreateFlags2CreateInfoKHR::default().flags(vk::PipelineCreateFlags2KHR::from_raw(pbin::CAPTURE_DATA));
        if via == 1 {
            ci = ci.push_next(&mut f2);
        }
        let bi;
        if via == 2 {
            bi = pbin::BinaryInfo { s_type: pbin::ST_BINARY_INFO, p_next: ci.p_next, binary_count: bins.len() as u32, p_binaries: bins.as_ptr() };
            ci.p_next = &bi as *const pbin::BinaryInfo as *const std::ffi::c_void;
        }
        let t = std::time::Instant::now();
        let r = unsafe { d.create_compute_pipelines(cache, &[ci], None) };
        let dt = t.elapsed().as_secs_f64();
        unsafe { d.destroy_shader_module(sm, None) };
        r.map(|v| (v[0], dt)).map_err(|(_, e)| format!("pipeline: {e:?}"))
    };
    let mib = |b: i64| b as f64 / (1u64 << 20) as f64;
    let stats = |v: &mut Vec<f64>| -> String {
        if v.is_empty() {
            return "none".to_string();
        }
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let sum: f64 = v.iter().sum();
        format!("{} made, mean {:.2} ms, median {:.2}, 90th {:.2}, max {:.2}, {:.2} s in all", v.len(), 1e3 * sum / v.len() as f64, 1e3 * v[v.len() / 2], 1e3 * v[v.len() * 9 / 10], 1e3 * v[v.len() - 1], sum)
    };
    if cross_read {
        let dir = cross.as_ref().unwrap();
        let mut alive = Vec::new();
        // X1. The whole cache's data saved by another process: each pipeline through one cache.
        let data = std::fs::read(dir.join("cache.bin")).unwrap_or_default();
        let base = private_bytes() as i64;
        let Ok(c) = (unsafe { d.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default().initial_data(&data), None) }) else { return };
        let mut times = Vec::new();
        for m in &mods {
            if let Ok((p, dt)) = make(m, 0, &[], c) {
                times.push(dt);
                alive.push(p);
            }
        }
        let mem = private_bytes() as i64 - base;
        println!("X1. another process's cache data ({:.1} MiB), one cache: {}; {:.2} MiB held a pipeline alive with the cache ({:.0} MiB)", mib(data.len() as i64), stats(&mut times), mib(mem) / alive.len().max(1) as f64, mib(mem));
        for p in alive.drain(..) {
            unsafe { d.destroy_pipeline(p, None) };
        }
        unsafe { d.destroy_pipeline_cache(c, None) };
        // X2. Each pipeline's own data saved by another process: a cache a pipeline, destroyed
        // once the pipeline is made.
        let base = private_bytes() as i64;
        let mut times = Vec::new();
        let mut caches = 0.0f64;
        for (i, m) in mods.iter().enumerate() {
            let Ok(data) = std::fs::read(dir.join(format!("p{i:04}.bin"))) else { continue };
            let t = std::time::Instant::now();
            let Ok(c) = (unsafe { d.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default().initial_data(&data), None) }) else { continue };
            caches += t.elapsed().as_secs_f64();
            if let Ok((p, dt)) = make(m, 0, &[], c) {
                times.push(dt);
                alive.push(p);
            }
            let t = std::time::Instant::now();
            unsafe { d.destroy_pipeline_cache(c, None) };
            caches += t.elapsed().as_secs_f64();
        }
        let mem = private_bytes() as i64 - base;
        println!("X2. another process's per-pipeline data, a cache each: {}; the caches made and destroyed {:.2} s; {:.2} MiB held a pipeline alive ({:.0} MiB)", stats(&mut times), caches, mib(mem) / alive.len().max(1) as f64, mib(mem));
        for p in alive.drain(..) {
            unsafe { d.destroy_pipeline(p, None) };
        }
        // X3. The binaries saved by another process.
        let base = private_bytes() as i64;
        let mut times = Vec::new();
        if let Ok(sh) = std::fs::read(dir.join("shared.bin")) {
            if sh.len() > 1 {
                let kl = sh[0] as usize;
                let _ = pb.share(&sh[1..1 + kl], &sh[1 + kl..]);
            }
        }
        for (i, m) in mods.iter().enumerate() {
            let Ok(b) = std::fs::read(dir.join(format!("b{i:04}.bin"))) else { continue };
            // (Parts: a kind byte (0 own, 1 shared), the key's length and key, then an own
            // part's data length (u32) and data.)
            let mut parts = Vec::new();
            let mut at = 0usize;
            while at + 2 <= b.len() {
                let (kind, kl) = (b[at], b[at + 1] as usize);
                let k = b[at + 2..at + 2 + kl].to_vec();
                at += 2 + kl;
                if kind == 1 {
                    parts.push(pbin::Part::Shared(k));
                    continue;
                }
                let n = u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]]) as usize;
                parts.push(pbin::Part::Own(k, b[at + 4..at + 4 + n].to_vec()));
                at += 4 + n;
            }
            let Ok((handles, own)) = pb.from_parts(&parts) else { continue };
            if let Ok((p, dt)) = make(m, 2, &handles, vk::PipelineCache::null()) {
                times.push(dt);
                alive.push(p);
            }
            pb.destroy(&own);
        }
        let mem = private_bytes() as i64 - base;
        println!("X3. another process's binaries: {}; {:.2} MiB held a pipeline alive ({:.0} MiB)", stats(&mut times), mib(mem) / alive.len().max(1) as f64, mib(mem));
        for p in alive.drain(..) {
            unsafe { d.destroy_pipeline(p, None) };
        }
        println!("pipe-bench done");
        return;
    }
    // A. Compiled with the capture flag, no cache: the binaries captured (big ones, the driver's
    // shared dictionary, kept once), the pipelines kept alive for their memory.
    let base = private_bytes() as i64;
    let mut times = Vec::new();
    let mut alive = Vec::new();
    let mut parts: Vec<Option<Vec<pbin::Part>>> = Vec::new();
    let mut shared: Vec<(Vec<u8>, Vec<u8>)> = Vec::new();
    let (mut own_bytes, mut capture_s) = (0u64, 0.0f64);
    for m in &mods {
        match make(m, 1, &[], vk::PipelineCache::null()) {
            Ok((p, dt)) => {
                times.push(dt);
                let tc = std::time::Instant::now();
                let got = pb.capture(p, &|k| shared.iter().any(|s| s.0 == k));
                capture_s += tc.elapsed().as_secs_f64();
                match got {
                    Ok(bins) => {
                        let mut v = Vec::new();
                        for (k, data) in bins {
                            if data.is_empty() || data.len() >= 1 << 20 {
                                if !data.is_empty() && !shared.iter().any(|s| s.0 == k) {
                                    shared.push((k.clone(), data));
                                }
                                v.push(pbin::Part::Shared(k));
                            } else {
                                own_bytes += data.len() as u64;
                                v.push(pbin::Part::Own(k, data));
                            }
                        }
                        parts.push(Some(v));
                    }
                    Err(e) => {
                        println!("capture: {e:?}");
                        parts.push(None);
                    }
                }
                alive.push(p);
            }
            Err(e) => {
                println!("compile: {e}");
                parts.push(None);
            }
        }
    }
    let a_mem = private_bytes() as i64 - base;
    println!("A. compiled (capture flag, no cache): {}; binaries captured in {:.2} s, own {:.1} KiB a pipeline, {} shared of {:.1} MiB; {:.2} MiB held a pipeline alive ({:.0} MiB for {})", stats(&mut times), capture_s, own_bytes as f64 / 1024.0 / parts.iter().flatten().count().max(1) as f64, shared.len(), mib(shared.iter().map(|s| s.1.len() as i64).sum()), mib(a_mem) / alive.len().max(1) as f64, mib(a_mem), alive.len());
    for p in alive.drain(..) {
        unsafe { d.destroy_pipeline(p, None) };
    }
    println!("   after destroying them: {:.0} MiB held over the start", mib(private_bytes() as i64 - base));
    for (k, data) in &shared {
        if let Err(e) = pb.share(k, data) {
            println!("shared binary: {e:?}");
        }
    }
    // B. From the binaries, one thread, kept alive.
    let base_b = private_bytes() as i64;
    let mut times = Vec::new();
    let mut objects = 0.0f64;
    for (m, pv) in mods.iter().zip(&parts) {
        let Some(pv) = pv else { continue };
        let to = std::time::Instant::now();
        let Ok((handles, own)) = pb.from_parts(pv) else {
            println!("binaries from their data failed");
            continue;
        };
        objects += to.elapsed().as_secs_f64();
        match make(m, 2, &handles, vk::PipelineCache::null()) {
            Ok((p, dt)) => {
                times.push(dt);
                alive.push(p);
            }
            Err(e) => println!("from binaries: {e}"),
        }
        pb.destroy(&own);
    }
    let b_mem = private_bytes() as i64 - base_b;
    println!("B. from binaries, one thread: {}; the binary objects {:.2} s; {:.2} MiB held a pipeline alive ({:.0} MiB for {})", stats(&mut times), objects, mib(b_mem) / alive.len().max(1) as f64, mib(b_mem), alive.len());
    for p in alive.drain(..) {
        unsafe { d.destroy_pipeline(p, None) };
    }
    println!("   after destroying them: {:.0} MiB held over B's start", mib(private_bytes() as i64 - base_b));
    // C. From the binaries, T threads at once (destroyed as made).
    let next = std::sync::atomic::AtomicUsize::new(0);
    let all = std::sync::Mutex::new(Vec::new());
    let tw = std::time::Instant::now();
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| loop {
                let n = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let (Some(m), Some(Some(pv))) = (mods.get(n), parts.get(n)) else {
                    if n >= mods.len() {
                        break;
                    }
                    continue;
                };
                let Ok((handles, own)) = pb.from_parts(pv) else { continue };
                if let Ok((p, dt)) = make(m, 2, &handles, vk::PipelineCache::null()) {
                    all.lock().unwrap().push(dt);
                    unsafe { d.destroy_pipeline(p, None) };
                }
                pb.destroy(&own);
            });
        }
    });
    let wall = tw.elapsed().as_secs_f64();
    let mut times = all.into_inner().unwrap();
    let n = times.len().max(1);
    println!("C. from binaries, {threads} threads at once: {}; {:.2} s of wall time ({:.2} ms a pipeline)", stats(&mut times), wall, 1e3 * wall / n as f64);
    // D. Through a pipeline cache: filled by making each pipeline through it (compiled, or what
    // the driver's own cache gives), its data given to a new cache, each made again through that.
    let Ok(c1) = (unsafe { d.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None) }) else { return };
    let mut times = Vec::new();
    let base_d0 = private_bytes() as i64;
    for m in &mods {
        if let Ok((p, dt)) = make(m, 0, &[], c1) {
            times.push(dt);
            alive.push(p);
        }
    }
    let d0_mem = private_bytes() as i64 - base_d0;
    let n_alive = alive.len().max(1);
    for p in alive.drain(..) {
        unsafe { d.destroy_pipeline(p, None) };
    }
    let data = unsafe { d.get_pipeline_cache_data(c1) }.unwrap_or_default();
    unsafe { d.destroy_pipeline_cache(c1, None) };
    println!("D. through an empty cache (compiled, no capture flag): {}; its data {:.1} MiB; {:.2} MiB held a pipeline alive with the cache ({:.0} MiB)", stats(&mut times), mib(data.len() as i64), mib(d0_mem) / n_alive as f64, mib(d0_mem));
    // (`--cross`: the cache's data, each pipeline's own (compiled again into a cache of its own)
    // and each one's binaries saved for a later process.)
    if let Some(dir) = &cross {
        let _ = std::fs::create_dir_all(dir);
        let _ = std::fs::write(dir.join("cache.bin"), &data);
        let mut sizes = Vec::new();
        let mut hit = Vec::new();
        for (i, m) in mods.iter().enumerate() {
            // (Its own cache, compiled into, read back after: what a store of each pipeline's
            // cache data would keep.)
            let Ok(own) = (unsafe { d.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None) }) else { continue };
            if let Ok((p, dt)) = make(m, 0, &[], own) {
                hit.push(dt);
                unsafe { d.destroy_pipeline(p, None) };
                if let Ok(pd) = unsafe { d.get_pipeline_cache_data(own) } {
                    sizes.push(pd.len() as f64);
                    let _ = std::fs::write(dir.join(format!("p{i:04}.bin")), &pd);
                }
            }
            unsafe { d.destroy_pipeline_cache(own, None) };
        }
        sizes.sort_by(|a, b| a.partial_cmp(b).unwrap());
        if !sizes.is_empty() {
            println!("   saved for another process: the cache's data, {} pipelines' own caches' data (median {:.0} KiB, max {:.0} KiB; compiled again: {}), and their binaries", sizes.len(), sizes[sizes.len() / 2] / 1024.0, sizes[sizes.len() - 1] / 1024.0, stats(&mut hit));
        }
        if let Some((k, v)) = shared.first() {
            let mut b = vec![k.len() as u8];
            b.extend_from_slice(k);
            b.extend_from_slice(v);
            let _ = std::fs::write(dir.join("shared.bin"), b);
        }
        for (i, pv) in parts.iter().enumerate() {
            let Some(pv) = pv else { continue };
            let mut b = Vec::new();
            for part in pv {
                match part {
                    pbin::Part::Shared(k) => {
                        b.push(1);
                        b.push(k.len() as u8);
                        b.extend_from_slice(k);
                    }
                    pbin::Part::Own(k, v) => {
                        b.push(0);
                        b.push(k.len() as u8);
                        b.extend_from_slice(k);
                        b.extend_from_slice(&(v.len() as u32).to_le_bytes());
                        b.extend_from_slice(v);
                    }
                }
            }
            let _ = std::fs::write(dir.join(format!("b{i:04}.bin")), b);
        }
    }
    let Ok(c2) = (unsafe { d.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default().initial_data(&data), None) }) else { return };
    let base_d = private_bytes() as i64;
    let mut times = Vec::new();
    for m in &mods {
        if let Ok((p, dt)) = make(m, 0, &[], c2) {
            times.push(dt);
            alive.push(p);
        }
    }
    let d_mem = private_bytes() as i64 - base_d;
    println!("   through a cache made from that data: {}; {:.2} MiB held a pipeline alive ({:.0} MiB for {})", stats(&mut times), mib(d_mem) / alive.len().max(1) as f64, mib(d_mem), alive.len());
    for p in alive.drain(..) {
        unsafe { d.destroy_pipeline(p, None) };
    }
    unsafe { d.destroy_pipeline_cache(c2, None) };
    for (_, set0, layout) in &mods {
        unsafe {
            d.destroy_pipeline_layout(*layout, None);
            d.destroy_descriptor_set_layout(*set0, None);
        }
    }
    println!("pipe-bench done");
}
