//! Device tests of the raw formatted-buffer route (lane vtx, round 8): the translated shader of a formatted load and a formatted store runs
//! on the card, over a buffer whose bytes the test chose, and every lane's result is compared with the CPU bytes the game's address math
//! names (RDNA 2 ISA 8.1: `stride * index + offset` in bytes; Table 35: an element is in range when it is entirely in, and its index passes
//! the V#'s check). The route is chosen by `fmtbuf::texel_view` exactly as a draw or a dispatch chooses it, the info and bind words are the
//! ones it returns (`fmtbuf::bind_word_raw`), and the program is the translator's own, so the test runs the engine's whole chain from the
//! V# to the bytes. A machine with no Vulkan device skips every test (they print why).
//!
//! The harness: `Rig` makes the device context once, `Run` one dispatch of 32 lanes of one program (lane `i` is index `i`), with the SGPR
//! data written the way `compute.rs` writes it (resource info, address block, bind block) and the bindless table's set bound.

use super::fmtbuf::{self, Limits, TexelBind, IDENTITY, refusal};
use super::issue::{arena::Written, barrier::VkRecorder, seam::Recorder};
use super::prtpics::policy::{Off, Policy as PicturePolicy};
use crate::gpu::desc::Vsharp;
use crate::gpu::native_pass::direct::work::{DeviceWork, Site};
use crate::gpu::native_frame::bindless;
use crate::gpu::vk as gvk;
use ash::vk;
use rdna::analysis::{self, ResKind};
use rdna::format::{self, Num};
use rdna::translate::fmtplan::TexelAccess;
use rdna::translate::{self as tr, MrtSpec, NumClass, ResSpec, Spec, Stage};

/// A host-visible buffer with a device address.
struct Buf {
    buf: vk::Buffer,
    mem: vk::DeviceMemory,
    ptr: *mut u8,
    addr: u64,
    size: usize,
}

impl Buf {
    fn new(size: usize) -> Buf {
        Self::with_usage(size, vk::BufferUsageFlags::STORAGE_BUFFER)
    }

    fn with_usage(size: usize, usage: vk::BufferUsageFlags) -> Buf {
        let c = gvk::ctx();
        let (buf, mem, ptr) = c.host_buffer(size as u64, usage).expect("host buffer");
        let b = Buf { buf, mem, ptr, addr: c.buffer_address(buf), size };
        b.write(&vec![0u8; size]);
        b
    }

    fn write(&self, bytes: &[u8]) {
        assert!(bytes.len() <= self.size);
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.ptr, bytes.len()) };
    }

    fn read(&self) -> Vec<u8> {
        let mut v = vec![0u8; self.size];
        unsafe { std::ptr::copy_nonoverlapping(self.ptr, v.as_mut_ptr(), self.size) };
        v
    }
}

impl Drop for Buf {
    fn drop(&mut self) {
        let c = gvk::ctx();
        unsafe {
            c.device.unmap_memory(self.mem);
            c.device.destroy_buffer(self.buf, None);
            c.device.free_memory(self.mem, None);
        }
    }
}

/// The device, or why not.
fn device() -> Option<&'static gvk::Ctx> {
    if let Err(e) = gvk::init() {
        eprintln!("fmtbuf device test skipped: no Vulkan device ({e})");
        return None;
    }
    if let Err(e) = bindless::table().map(|_| ()) {
        eprintln!("fmtbuf device test skipped: no bindless table ({e})");
        return None;
    }
    Some(gvk::ctx())
}

/// `MUBUF` word pair: opcode, address VGPR, data VGPR, resource SGPR (a multiple of 4), IDXEN, the VGPR offset flag, the constant offset and the
/// SOFFSET operand (128: the inline 0).
fn mubuf(opc: u32, vaddr: u32, vdata: u32, srsrc: u32, offset: u32, offen: bool, soffset: u32) -> [u32; 2] {
    [(0x38 << 26) | (opc << 18) | (1 << 13) | u32::from(offen) << 12 | offset, vaddr | vdata << 8 | (srsrc / 4) << 16 | soffset << 24]
}

fn op(name: &str) -> u32 {
    rdna::tables::MUBUF.iter().find(|(_, x)| x.split('/').next() == Some(name)).unwrap_or_else(|| panic!("no op {name}")).0 as u32
}

/// A translated program: a formatted access of resource `fmt` and the plain buffer `plain` (the lanes' values out of a load, into a
/// store).
struct Prog {
    spirv: Vec<u32>,
    plan: analysis::Plan,
    fmt: usize,
    plain: usize,
}

/// The program of one formatted access at constant `offset` (and, when the case has them, a VGPR offset of `voff` bytes, v1, and the SGPR
/// offset s8): a load puts v[4:7] of the formatted buffer's element `v0` into the plain buffer at `v0`; a store takes v[4:7] from the plain
/// buffer at `v0` into the formatted buffer's element `v0`.
fn program(store: bool, case: &Case) -> Prog {
    program_in(store, case, false)
}

/// `program`, or (`vertex`) the vertex stage's: the load is the vertex attribute fetch of the vertex id (v5, `fmtplan::AttrFetch`), the
/// store of its value puts it in the plain buffer at the vertex id.
fn program_in(store: bool, case: &Case, vertex: bool) -> Prog {
    let mut words = Vec::new();
    // (The vertex stage's fetch is indexed by v5, the vertex id: its data goes to v[8:11], clear of v5.)
    let (vid, vdat) = if vertex { (5, 8) } else { (0, 4) };
    let (offset, offen) = (case.offset, case.voff > 0);
    let soffset = if case.soff.is_some() { 8 } else { 128 };
    if offen {
        // v_mov_b32 v1, <inline constant voff> (VOP1: op 1, vdst 1, src0 128 + the constant)
        words.push(0x7E00_0000 | 1 << 17 | 1 << 9 | (128 + case.voff));
    }
    if store {
        words.extend(mubuf(op("buffer_load_dwordx4"), 0, 4, 4, 0, false, 128));
        words.extend(mubuf(op("buffer_store_format_xyzw"), 0, 4, 0, offset, offen, soffset));
    } else {
        words.extend(mubuf(op("buffer_load_format_xyzw"), vid, vdat, 0, offset, offen, soffset));
        words.extend(mubuf(op("buffer_store_dwordx4"), vid, vdat, 4, 0, false, 128));
    }
    words.push(0xBF81_0000);
    let code = rdna::decode_program(&words).expect("program decodes");
    let plan = analysis::analyze(&code, 10, 0);
    let fmt = plan.resources.iter().position(|r| r.formatted).expect("a formatted resource");
    let plain = plan.resources.iter().position(|r| r.kind == ResKind::Buffer && !r.formatted).expect("a plain buffer");
    if vertex {
        // The fetch is a vertex attribute (the plan's form), not a texel access.
        let fp = rdna::translate::fmtplan::format_plan(&code, &plan, true).expect("a format plan");
        assert_eq!((fp.attrs.len(), fp.texels.len()), (1, 0), "{fp:?}");
    }
    let resources = plan
        .resources
        .iter()
        .map(|r| match r.kind {
            ResKind::Buffer if r.formatted => ResSpec::Buffer { format: tr::FORMAT_NATIVE, dst_sel: 0xFAC },
            _ => ResSpec::Buffer { format: 0, dst_sel: 0 },
        })
        .collect();
    let spec = base_spec(vertex, resources);
    let out = tr::translate(&code, &plan, &spec).expect("the program translates");
    assert!(out.warnings.is_empty(), "{:?}", out.warnings);
    Prog { spirv: out.spirv, plan, fmt, plain }
}

/// The spec every test program is translated with (bindless, by address; the stage is the vertex stage or compute, 32 lanes).
fn base_spec(vertex: bool, resources: Vec<ResSpec>) -> Spec {
    Spec {
        stage: if vertex { Stage::Vertex } else { Stage::Compute },
        user_sgprs: 10,
        user_base: 0,
        code_base: 0x1000,
        wave64: false,
        ps_input_addr: 0,
        ps_inputs: Vec::new(),
        sample_mode: Default::default(),
        barycentric: false,
        bary_gs: false,
        mrt: [MrtSpec::default(); 8],
        cs_local_size: [32, 1, 1],
        cs_rsrc2: 0,
        resources,
        binding_base: 0,
        probe: None,
        dump: None,
        force_dispatcher: false,
        dispatcher_for_loops: false,
        dom_nest: false,
        reg_vars: true,
        lane_guards: true,
        mip_views: true,
        lod_stats: false,
        lod_lean: false,
        early_tests: false,
        early_ok: false,
        per_lane: false,
        lane_votes: false,
        lockstep_off: false,
        sg_waves: false,
        sg_appends: false,
        known_active: false,
        hw_bounds: false,
        base_instance_sgpr: None,
        sgpr_pc: None,
        addresses: true,
        batched: false,
        write_marks: false,
        marks_untouched: false,
        touch_test: false,
        mark_twice: false,
        touch_twice: false,
        part_twice: false,
        dep_loads: false,
        marks_part: false,
        marks_held: false,
        sgpr_ubo: 0,
        gpu_loads: 0,
        gpu_res: 0,
        pt_linear: false,
        outlier: None,
        pkrtz_rtz: false,
        bindless: true,
        clip_planes: false,
        out_semantics: Vec::new(),
        lane_identity: false,
        lane_pad: false,
        partial_tail: false,
        stencil_dropped: false,
        vertex_input_limit: None,
        float_mode: None,
        vgprs: None,
        tests_declare: rdna::translate::TestsDeclare::Nothing,
        pops_interlock: false,
        smask_dropped: false,
        mrtz_alpha_color0: false,
        post_depth_coverage: false,
        ps_words: rdna::translate::PsWords::default(),
        vs_out: None,
        ps_out: rdna::translate::psout::PsOut::default(),
        pa_form: Default::default(),
        alpha_fold: None,
    }
}

/// What one dispatch is given.
struct Run<'a> {
    prog: &'a Prog,
    /// The formatted buffer: the whole device buffer, the V# range at `base` for `len` bytes.
    data: &'a Buf,
    base: u64,
    len: u64,
    /// The plain buffer (a load's output, a store's input): 32 lanes of 16 bytes.
    plain: &'a Buf,
    /// The info words (`fmtbuf::TexelInfo`: bound, stride, count, index_scale) and the formatted resource's bind word.
    info: [u32; 4],
    bind_word: u32,
    /// The value of user SGPR 8 (the SOFFSET of a case that has one).
    soff: u32,
    /// The formatted resource's address entry kind word (`fmtbuf::swizzle_kind`: 0 for a V# in the linear layout).
    kind: u32,
}

/// Runs 32 lanes of the program once.
fn dispatch(c: &gvk::Ctx, r: &Run) {
    run(c, r, false)
}

/// Draws 32 vertices of the vertex stage program once (no attachments, rasterizer discard): vertex `i` is the lane `i` of a dispatch.
fn draw_vertices(c: &gvk::Ctx, r: &Run) {
    run(c, r, true)
}

fn run(c: &gvk::Ctx, r: &Run, vertex: bool) {
    run_with_recorder::<Off>(c, r, vertex, None);
}

fn run_with_recorder<P: PicturePolicy>(c: &gvk::Ctx, r: &Run, vertex: bool, rec: Option<&mut VkRecorder<P>>) {
    let table = bindless::table().expect("table");
    run_with_table(c, r, vertex, rec, &table, 0, None);
}

struct RingPush<'a> {
    ring: &'a Buf,
    gate: Option<&'a Buf>,
    seq: u32,
    queue: u32,
}

fn run_with_table<P: PicturePolicy>(
    c: &gvk::Ctx, r: &Run, vertex: bool, mut rec: Option<&mut VkRecorder<P>>, table: &bindless::Table, texel_index: u32,
    refusal: Option<RingPush<'_>>,
) {
    let plan = &r.prog.plan;
    // The SGPR data: the user SGPRs (unused by the formatted access), the resources' info blocks, the address block, the bind block.
    let dwords = tr::sgpr_data_dwords_bindless(plan) as usize + 64;
    let mut d = vec![0u32; dwords];
    d[8] = r.soff;
    let zero = Buf::new(4096);
    let ri = |res: usize| (tr::res_info_offset(plan) + tr::RES_INFO_DWORDS * res as u32) as usize;
    d[ri(r.prog.fmt)..ri(r.prog.fmt) + 4].copy_from_slice(&r.info);
    // A plain buffer's info: its bias, its stride (16: a lane's four dwords), and the index limit.
    d[ri(r.prog.plain)..ri(r.prog.plain) + 4].copy_from_slice(&[0, 16, 0, u32::MAX]);
    let ai = tr::addr_info_offset(plan) as usize;
    d[ai] = zero.addr as u32;
    d[ai + 1] = (zero.addr >> 32) as u32;
    let entry = |res: usize| ai + tr::ADDR_HEADER_DWORDS as usize + tr::ADDR_INFO_DWORDS as usize * res;
    let (fa, pa) = (r.data.addr + r.base, r.plain.addr);
    d[entry(r.prog.fmt)..entry(r.prog.fmt) + 5].copy_from_slice(&[fa as u32, (fa >> 32) as u32, r.len as u32, u32::MAX, r.kind]);
    d[entry(r.prog.plain)..entry(r.prog.plain) + 5].copy_from_slice(&[pa as u32, (pa >> 32) as u32, r.plain.size as u32, u32::MAX, 0]);
    let bind = (tr::bind_info_offset(plan) + tr::BIND_INFO_DWORDS * r.prog.fmt as u32) as usize;
    d[bind] = texel_index;
    d[bind + 1] = r.bind_word;
    let sgpr = Buf::new(dwords * 4);
    sgpr.write(&d.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>());
    // Tests of refusal entries supply their own initialized ring. Other standalone runs have a zeroed scratch ring.
    let private_ring = (rec.is_none() && refusal.is_none()).then(|| Buf::new(1 << 16));
    let ring = match (refusal.as_ref(), rec.as_ref()) {
        (Some(push), _) => push.ring.addr,
        (None, Some(rec)) => rec.ring().address(),
        (None, None) => private_ring.as_ref().unwrap().addr,
    };
    let mut push = [0u8; bindless::PUSH_BYTES as usize];
    push[16..24].copy_from_slice(&ring.to_le_bytes());
    push[24..32].copy_from_slice(&sgpr.addr.to_le_bytes());
    if let Some(refusal) = refusal {
        use tr::ring::{PUSH_GATE, PUSH_QUEUE, PUSH_SEQ};
        let (seq, queue, gate) = (PUSH_SEQ as usize, PUSH_QUEUE as usize, PUSH_GATE as usize);
        push[seq..seq + 4].copy_from_slice(&refusal.seq.to_le_bytes());
        push[queue..queue + 4].copy_from_slice(&refusal.queue.to_le_bytes());
        push[gate..gate + 8].copy_from_slice(&refusal.gate.map_or(0, |buf| buf.addr).to_le_bytes());
    }
    unsafe {
        let module = c.device.work_shader_module(&vk::ShaderModuleCreateInfo::default().code(&r.prog.spirv), None, Site::Test).expect("shader module");
        let layouts = [table.layout];
        let layout = c.device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts).push_constant_ranges(&bindless::PUSH_RANGE), None).expect("pipeline layout");
        let mut sg = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default().required_subgroup_size(32);
        let kind = if vertex { vk::ShaderStageFlags::VERTEX } else { vk::ShaderStageFlags::COMPUTE };
        let mut stage = vk::PipelineShaderStageCreateInfo::default().stage(kind).module(module).name(c"main");
        if c.wants_subgroup32(kind) {
            stage = stage.push_next(&mut sg);
        }
        let pipe = if vertex {
            let stages = [stage];
            let vin = vk::PipelineVertexInputStateCreateInfo::default();
            let asm = vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk::PrimitiveTopology::POINT_LIST);
            let vp = vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissor_count(1);
            let rs = vk::PipelineRasterizationStateCreateInfo::default().rasterizer_discard_enable(true).polygon_mode(vk::PolygonMode::FILL).cull_mode(vk::CullModeFlags::NONE).line_width(1.0);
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
            c.device.work_graphics_pipelines(vk::PipelineCache::null(), &[info], None, Site::Test).map_err(|(_, e)| e).expect("graphics pipeline")[0]
        } else {
            let info = vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout);
            c.device.work_compute_pipelines(vk::PipelineCache::null(), &[info], None, Site::Test).map_err(|(_, e)| e).expect("compute pipeline")[0]
        };
        let (cb, pool) = if let Some(rec) = &mut rec {
            (rec.cmd(), None)
        } else {
            let pool = c.device.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(c.queue_family), None).expect("pool");
            let cb = c.device.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1)).expect("cb")[0];
            c.device.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).expect("begin");
            (cb, Some(pool))
        };
        let point = if vertex { vk::PipelineBindPoint::GRAPHICS } else { vk::PipelineBindPoint::COMPUTE };
        c.device.cmd_bind_pipeline(cb, point, pipe);
        c.device.cmd_bind_descriptor_sets(cb, point, layout, 0, &[table.set], &[]);
        c.device.cmd_push_constants(cb, layout, bindless::PUSH_RANGE[0].stage_flags, 0, &push);
        if vertex {
            let area = vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: 1, height: 1 } };
            c.device.cmd_set_viewport(cb, 0, &[vk::Viewport { x: 0.0, y: 0.0, width: 1.0, height: 1.0, min_depth: 0.0, max_depth: 1.0 }]);
            c.device.cmd_set_scissor(cb, 0, &[area]);
            c.device.cmd_begin_rendering(cb, &vk::RenderingInfo::default().render_area(area).layer_count(1));
            c.device.cmd_draw(cb, 32, 1, 0, 0);
            c.device.cmd_end_rendering(cb);
        } else {
            c.device.cmd_dispatch(cb, 1, 1, 1);
        }
        let barrier = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::SHADER_WRITE).dst_access_mask(vk::AccessFlags::HOST_READ);
        let from = if vertex { vk::PipelineStageFlags::VERTEX_SHADER } else { vk::PipelineStageFlags::COMPUTE_SHADER };
        c.device.cmd_pipeline_barrier(cb, from, vk::PipelineStageFlags::HOST, vk::DependencyFlags::empty(), &[barrier], &[], &[]);
        if let Some(rec) = &mut rec {
            rec.submit_wait().expect("fenced draw or dispatch");
        } else if let Some(pool) = pool {
            c.device.end_command_buffer(cb).expect("end");
            let cbs = [cb];
            let queue = c.queue.lock();
            c.device.queue_submit(*queue, &[vk::SubmitInfo::default().command_buffers(&cbs)], vk::Fence::null()).expect("submit");
            c.device.queue_wait_idle(*queue).expect("wait");
            drop(queue);
            c.device.destroy_command_pool(pool, None);
        }
        c.device.destroy_pipeline(pipe, None);
        c.device.destroy_pipeline_layout(layout, None);
        c.device.destroy_shader_module(module, None);
    }
}

const FIELD_TRIAL_EXTRA_SITES: u32 = 28;
const FIELD_TRIAL_SENTINEL: u32 = 0xabcd_0123;

fn undecided_field_program(extra_sites: u32) -> Prog {
    // Only lane zero appends, so ring order has no ambiguity between invocations.
    let mut words = vec![0xbefe_03ff, 1]; // s_mov_b32 exec_lo, 1
    words.extend([0x7e00_02ff | 7 << 17, FIELD_TRIAL_SENTINEL]); // v_mov_b32 v7, literal
    let load = op("buffer_load_dword");
    words.extend(mubuf(load, 0, 4, 0, 4, false, 128));
    words.extend(mubuf(op("buffer_load_format_x"), 0, 5, 0, 16, false, 128));
    for n in 0..extra_sites {
        // Each real access has its own byte offset and can append its own refusals.
        words.extend(mubuf(load, 0, 8, 0, 32 + 4 * n, false, 128));
    }
    words.extend(mubuf(load, 0, 6, 4, 16, false, 128));
    words.extend(mubuf(op("buffer_store_dwordx4"), 0, 4, 4, 0, false, 128));
    words.push(0xBF81_0000);

    let code = rdna::decode_program(&words).expect("the field test program decodes");
    let plan = analysis::analyze(&code, 10, 0);
    let buffer_sites = plan.inst_res.values().filter(|&&(r, _)| plan.resources[r].kind == ResKind::Buffer).count();
    assert_eq!(buffer_sites, (4 + extra_sites) as usize);
    assert_eq!(plan.resources.len(), 2);
    let fmt = plan.resources.iter().position(|r| r.formatted).expect("a formatted resource");
    let plain = plan.resources.iter().position(|r| !r.formatted).expect("a plain resource");
    let resources = plan.resources.iter().map(|r| ResSpec::Buffer {
        format: if r.formatted { tr::FORMAT_NATIVE } else { 0 }, dst_sel: IDENTITY,
    }).collect();
    let spec = base_spec(false, resources);
    assert!(tr::buffer_ring(&plan, &spec));
    let out = tr::translate(&code, &plan, &spec).expect("the field test program translates");
    assert!(out.warnings.is_empty(), "{:?}", out.warnings);

    // Check the helper itself. The compute pass can also introduce loops in main.
    let module = rspirv::dr::load_words(&out.spirv).expect("translated module parses");
    let looped_helpers = module.functions.iter().filter(|f| {
        f.parameters.len() == 7 && f.blocks.iter().flat_map(|b| &b.instructions)
            .any(|i| i.class.opcode == rspirv::spirv::Op::LoopMerge)
    }).count();
    assert_eq!(looped_helpers, (buffer_sites >= 32) as usize);
    Prog { spirv: out.spirv, plan, fmt, plain }
}

#[test]
#[ignore = "run by name on a Vulkan device with the native bindless layout"]
fn compute_undecided_field_loop_preserves_ring_and_output() {
    use tr::ring::{ENTRY_BYTES, GATE_BYTES, HEADER_BYTES, KIND_HOLE};
    use tr::{ADDR_NOT_DECIDED_FORMAT as FORMAT, ADDR_NOT_DECIDED_TYPE as TYPE, ADDR_NOT_DECIDED_WORDS as WORDS};

    let control = undecided_field_program(0);
    let candidate = undecided_field_program(FIELD_TRIAL_EXTRA_SITES);
    let _device = crate::mem::test_state::DEVICE.lock();
    gvk::init().expect("Vulkan compute device");
    let c = gvk::ctx();
    let table = bindless::table().expect("bindless table");
    let data = Buf::new(160);
    data.write(&[0xff; 160]);
    let plain = Buf::new(32 * 16);
    let ring_cap = 64u32;
    let ring = Buf::new((HEADER_BYTES + ring_cap * ENTRY_BYTES) as usize);
    let gate = Buf::new(GATE_BYTES as usize);
    let queue = 2u32;
    let mut seq = 0x401u32;
    let mut dispatch = |prog: &Prog, kind, gated: bool, entries: &[(u32, u32)]| {
        seq += 1;
        let mut input = [0xee; 32 * 16];
        input[16..20].copy_from_slice(&0x7856_3412u32.to_le_bytes());
        plain.write(&input);
        let mut ring_input = vec![0; ring.size];
        ring_input[4..8].copy_from_slice(&ring_cap.to_le_bytes());
        ring.write(&ring_input);
        gate.write(&[0; GATE_BYTES as usize]);
        let run = Run {
            prog, data: &data, base: 0, len: 0, plain: &plain, info: [0, 4, 0, 1],
            bind_word: 0, soff: 0, kind,
        };
        run_with_table::<Off>(c, &run, false, None, &table, 0, Some(RingPush {
            ring: &ring, gate: gated.then_some(&gate), seq, queue,
        }));

        // Absent data reads zero. A valid load and a register sentinel show the active store ran.
        // Every other lane retains its original bytes, including the valid input at byte 16.
        let output = [0, 0, 0x7856_3412, FIELD_TRIAL_SENTINEL];
        for (dst, w) in input[..16].chunks_exact_mut(4).zip(output) {
            dst.copy_from_slice(&w.to_le_bytes());
        }
        assert_eq!(plain.read().as_slice(), &input, "output for kind {kind:#x}, gate {gated}");
        assert!(data.read().iter().all(|&value| value == 0xff));

        let bytes = ring.read();
        ring_input[..4].copy_from_slice(&(entries.len() as u32).to_le_bytes());
        assert_eq!(&bytes[..HEADER_BYTES as usize], &ring_input[..HEADER_BYTES as usize],
            "ring header for kind {kind:#x}, gate {gated}");
        let mut records = bytes[HEADER_BYTES as usize..].chunks_exact(ENTRY_BYTES as usize);
        for (index, &(code, address)) in entries.iter().enumerate() {
            let want = [seq, code, address, 0, queue, KIND_HOLE, prog.fmt as u32, 0];
            let want = want.into_iter().flat_map(u32::to_le_bytes).collect::<Vec<_>>();
            assert_eq!(records.next().unwrap(), want.as_slice(), "entry {index}, kind {kind:#x}, gate {gated}");
        }
        assert!(records.flatten().all(|&value| value == 0), "unwritten ring records");
        let mut gate_output = [0; GATE_BYTES as usize];
        if gated && !entries.is_empty() {
            gate_output[..4].copy_from_slice(&(1u32 << prog.fmt).to_le_bytes());
        }
        assert_eq!(gate.read().as_slice(), &gate_output, "gate for kind {kind:#x}, gate {gated}");
    };

    let with_extra_sites = |first: &[(u32, u32)], raw_codes: &[u32]| {
        let mut entries = first.to_vec();
        for n in 0..FIELD_TRIAL_EXTRA_SITES {
            entries.extend(raw_codes.iter().map(|&code| (code, 32 + 4 * n)));
        }
        entries
    };
    // Format is tested only at the formatted site (byte 16). Raw sites name TYPE and WORDS.
    let all = [(30, 4), (31, 4), (30, 16), (31, 16), (32, 16)];
    dispatch(&control, TYPE | WORDS | FORMAT, false, &all);
    dispatch(&candidate, TYPE | WORDS | FORMAT, false, &with_extra_sites(&all, &[30, 31]));
    dispatch(&candidate, WORDS | FORMAT, false, &with_extra_sites(&[(31, 4), (31, 16), (32, 16)], &[31]));
    // The gate shares one bit per resource across all three codes. The first applicable site wins.
    dispatch(&candidate, TYPE | WORDS | FORMAT, true, &[(30, 4)]);
    dispatch(&candidate, FORMAT, true, &[(32, 16)]);
    dispatch(&candidate, 0, false, &[]);
}

/// One compute shader, three descriptor classes. Mask alternate lanes only during the
/// load, so the same store reports both the loaded values and the preserved VGPRs.
#[test]
#[ignore = "requires a Vulkan device with the native bindless texel arrays"]
fn compute_bindless_typed_load_preserves_class_bounds_and_exec() {
    const SENTINEL: u32 = 0xa5a5_5a5a;
    const DST_SEL: u16 = 5 | 1 << 3 | 4 << 6; // Y, one, X, zero
    const RECORDS: u32 = 5;
    const STRIDE: u32 = 8;
    let mut words = Vec::new();
    for reg in 4..8 {
        words.extend([0x7e00_02ff | reg << 17, SENTINEL]); // v_mov_b32 v[reg], literal
    }
    words.extend([0xbefe_03ff, 0x5555_5555]); // s_mov_b32 exec_lo, even lanes
    words.extend(mubuf(op("buffer_load_format_xyzw"), 0, 4, 0, STRIDE, false, 128));
    words.push(0xbefe_04c1); // s_mov_b64 exec, -1
    words.extend(mubuf(op("buffer_store_dwordx4"), 0, 4, 4, 0, false, 128));
    words.push(0xbf81_0000); // s_endpgm

    let code = rdna::decode_program(&words).expect("compute program");
    let plan = analysis::analyze(&code, 10, 0);
    let fmt = plan.resources.iter().position(|r| r.formatted).expect("formatted input");
    let plain = plan.resources.iter().position(|r| r.written).expect("plain output");
    assert_ne!(fmt, plain);
    let formats = tr::fmtplan::format_plan(&code, &plan, false).expect("format plan");
    assert_eq!(formats.texel_of(fmt), Some((NumClass::Any, false)));
    let access = &formats.texels[0];
    assert_eq!((formats.texels.len(), access.res, access.own_format), (1, fmt, None));
    let mut resources = vec![ResSpec::Buffer { format: 0, dst_sel: 0 }; plan.resources.len()];
    resources[fmt] = ResSpec::Buffer { format: tr::FORMAT_NATIVE, dst_sel: 0 };
    let out = tr::translate(&code, &plan, &base_spec(false, resources)).expect("translated compute");
    assert!(out.warnings.is_empty(), "{:?}", out.warnings);
    let binding = |class| tr::bindless_sampled_binding(tr::BINDLESS_DIM_TEXEL, class);
    for class in [NumClass::Float, NumClass::Sint, NumClass::Uint] {
        assert!(out.bindings.iter().any(|b| b.binding == binding(class)
            && matches!(b.kind, tr::BindingKind::TexelBuffer(r) if r == fmt)));
    }
    let prog = Prog { spirv: out.spirv, plan, fmt, plain };

    let _device = crate::mem::test_state::DEVICE.lock();
    gvk::init().expect("Vulkan compute device");
    let c = gvk::ctx();
    let usage = vk::BufferUsageFlags::UNIFORM_TEXEL_BUFFER | vk::BufferUsageFlags::STORAGE_TEXEL_BUFFER;
    let len = u64::from(RECORDS * STRIDE);
    let data = Buf::with_usage(len as usize, usage);
    let plain = Buf::new(32 * 16);
    let mut table = bindless::PrivateTestTable::create().expect("private native bindless table");
    let limits = fmtbuf::device_limits();
    let supports = |format, feature| bindless::what_if_texel_support(format, feature).expect("physical device");
    for (id, class, vk_format, first, step, one) in [
        (64, NumClass::Float, vk::Format::R32G32_SFLOAT, 0.25f32.to_bits(), 1 << 20, 1.0f32.to_bits()),
        (63, NumClass::Sint, vk::Format::R32G32_SINT, (-128i32) as u32, 13, 1),
        (62, NumClass::Uint, vk::Format::R32G32_UINT, 0x8123_0000, 17, 1),
    ] {
        let case = Case::new(id, STRIDE, STRIDE, 0, RECORDS).with_dst_sel(DST_SEL);
        let v = case.vsharp();
        assert_eq!(v.extent(), len);
        let (bind, view_class, info) = fmtbuf::texel_view(
            &limits, &supports, &v, &[access], NumClass::Any, false, STRIDE, len, 0,
        ).expect("formatted input binding");
        let TexelBind::View { format, range } = bind else {
            panic!("{vk_format:?} needs a real texel view for this test");
        };
        assert_eq!((format, range, view_class), (vk_format, len, class));
        let slot = table.0.texel(data.buf, 0, range, format, binding(class)).expect("texel descriptor");
        assert_ne!(slot.index, 0);
        let bind_word = fmtbuf::bind_word(Some(view_class.code()), info.swizzle, info.lead, v.unchecked());
        assert_eq!(bind_word & tr::FMT_RAW, 0);
        assert_ne!(info.swizzle, 0, "shader applies DST_SEL");

        let record = |i| [first + 2 * i * step, first + (2 * i + 1) * step];
        let bytes: Vec<_> = (0..RECORDS).flat_map(record).flat_map(u32::to_le_bytes).collect();
        data.write(&bytes);
        plain.write(&[0xee; 32 * 16]);
        let run = Run { prog: &prog, data: &data, base: 0, len, plain: &plain, info: [info.bound, info.stride, info.count, info.index_scale],
            bind_word, soff: 0, kind: 0 };
        run_with_table::<Off>(c, &run, false, None, &table.0, slot.index, None);
        for (lane, bytes) in plain.read().chunks_exact(16).enumerate() {
            let lane = lane as u32;
            let want = if lane % 2 == 1 {
                [SENTINEL; 4]
            } else if lane + 1 < RECORDS {
                let [x, y] = record(lane + 1);
                [y, one, x, 0]
            } else {
                [0, one, 0, 0]
            };
            let got: [u32; 4] = std::array::from_fn(|i| u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap()));
            assert_eq!(got, want, "{class:?}, lane {lane}");
        }
    }
}

// --- the CPU side: the bytes the game's address math names ---

/// A deterministic byte pattern.
fn pattern(n: usize, seed: u64) -> Vec<u8> {
    let mut x = seed | 1;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 24) as u8
        })
        .collect()
}

/// The element's bits from the bytes at `ps` (positions from `base`), little endian.
fn gather(bytes: &[u8], base: usize, ps: &[usize]) -> u128 {
    ps.iter().enumerate().fold(0u128, |v, (i, p)| v | u128::from(bytes[base + p]) << (8 * i))
}

/// The registers a load of a format gives from an element's bits: each component's bit field from the sum of the widths before it,
/// the converted value (a normalized integer divided by its maximum, an integer as its bits, extended), 0, 0, 0 and 1 for the components
/// the format lacks. Only the number formats the tests use.
fn decode(id: u16, bits: u128) -> [u32; 4] {
    let f = format::gfx10(id).expect("format");
    let float_valued = !matches!(f.num, Num::Uint | Num::Sint);
    let (mut out, mut at) = ([0u32; 4], 0u32);
    for k in 0..4 {
        let w = u32::from(f.bits[k]);
        if w == 0 {
            out[k] = if k == 3 { if float_valued { 1.0f32.to_bits() } else { 1 } } else { 0 };
            continue;
        }
        let raw = ((bits >> at) & ((1u128 << w) - 1)) as u32;
        at += w;
        out[k] = match f.num {
            Num::Uint => raw,
            Num::Sint => (((raw << (32 - w)) as i32) >> (32 - w)) as u32,
            Num::Unorm => (raw as f32 / ((1u64 << w) - 1) as f32).to_bits(),
            Num::Snorm => {
                let sv = ((raw << (32 - w)) as i32) >> (32 - w);
                (sv as f32 / ((1u32 << (w - 1)) - 1) as f32).max(-1.0).to_bits()
            }
            Num::Uscaled => (raw as f32).to_bits(),
            Num::Sscaled => ((((raw << (32 - w)) as i32) >> (32 - w)) as f32).to_bits(),
            Num::Float if w == 32 => raw,
            // The unsigned 11-bit and 10-bit floats (Khronos Data Format Specification, "Unsigned 11-bit floating-point numbers" and
            // "Unsigned 10-bit floating-point numbers": 5 exponent bits, 6 or 5 mantissa bits, no sign).
            Num::Float if w == 10 || w == 11 => {
                let mbits = w - 5;
                let (e, m) = (raw >> mbits, raw & ((1 << mbits) - 1));
                match e {
                    0 => (2f32.powi(-14) * (m as f32 / (1u32 << mbits) as f32)).to_bits(),
                    31 if m == 0 => f32::INFINITY.to_bits(),
                    31 => f32::NAN.to_bits(),
                    _ => (2f32.powi(e as i32 - 15) * (1.0 + m as f32 / (1u32 << mbits) as f32)).to_bits(),
                }
            }
            _ => panic!("the test does not use this number format"),
        };
    }
    out
}

/// The bits a store of registers makes of a format (the inverse of `decode` for the values the tests store: integers inside their width, and
/// normalized values that are a whole number over the maximum).
fn encode(id: u16, regs: [u32; 4]) -> u128 {
    let f = format::gfx10(id).expect("format");
    let (mut bits, mut at) = (0u128, 0u32);
    for k in 0..4 {
        let w = u32::from(f.bits[k]);
        if w == 0 {
            continue;
        }
        let mask = (1u128 << w) - 1;
        let field = match f.num {
            Num::Uint | Num::Sint => u128::from(regs[k]) & mask,
            Num::Unorm => (f32::from_bits(regs[k]).clamp(0.0, 1.0) * ((1u64 << w) - 1) as f32).round() as u128,
            Num::Float if w == 32 => u128::from(regs[k]),
            _ => panic!("the test does not use this number format"),
        };
        bits |= field << at;
        at += w;
    }
    bits
}

/// The registers a formatted store takes through the V#'s DST_SEL (a value of 2 or 3 reads as 1): channel `k` is the constant 0, the constant
/// 1 of the format's class, or the register of the R, G, B or A the position selects. The identity is the registers.
fn store_gather(id: u16, dst_sel: u16, regs: [u32; 4]) -> [u32; 4] {
    let f = format::gfx10(id).expect("format");
    let one = if matches!(f.num, Num::Uint | Num::Sint) { 1 } else { 1.0f32.to_bits() };
    let eff = crate::gpu::desc::effective_dst_sel(dst_sel);
    let mut out = [0u32; 4];
    for (k, o) in out.iter_mut().enumerate() {
        *o = match (eff >> (3 * k)) & 7 {
            0 => 0,
            1 => one,
            s @ 4..=7 => regs[(s - 4) as usize],
            _ => unreachable!("effective_dst_sel reads 2 and 3 as 1"),
        };
    }
    out
}

/// One case: a format, a V#'s stride and a constant offset, where the V#'s range starts in the buffer and how many records it has.
#[derive(Clone, Copy)]
struct Case {
    id: u16,
    stride: u32,
    offset: u32,
    base: u64,
    records: u32,
    /// The class the code uses the value as.
    class: NumClass,
    /// A VGPR offset of this many bytes (0: none) and an SGPR offset of this many bytes (None: the inline 0).
    voff: u32,
    soff: Option<u32>,
    /// A V# in AMD's swizzled layout: the index stride code (word 3 bits 22:21), ADD_TID and OOB_SELECT (round 9). None: the linear layout.
    swz: Option<(u32, bool, u32)>,
    /// The V#'s DST_SEL (`IDENTITY` unless a test names another).
    dst_sel: u16,
}

impl Case {
    fn new(id: u16, stride: u32, offset: u32, base: u64, records: u32) -> Case {
        Case { id, stride, offset, base, records, class: NumClass::Any, voff: 0, soff: None, swz: None, dst_sel: IDENTITY }
    }

    fn swizzled(mut self, is_code: u32, add_tid: bool, oob: u32) -> Case {
        self.swz = Some((is_code, add_tid, oob));
        self
    }

    fn with_dst_sel(mut self, dst_sel: u16) -> Case {
        self.dst_sel = dst_sel;
        self
    }

    fn with_regs(mut self, voff: u32, soff: Option<u32>) -> Case {
        self.voff = voff;
        self.soff = soff;
        self
    }

    fn vsharp(&self) -> Vsharp {
        // OOB_SELECT 0 (index and offset) for a V# with a stride, 3 (raw, the bytes) for a stride of 0; DST_SEL the identity.
        if let Some((is_code, add_tid, oob)) = self.swz {
            return Vsharp::decode(&[0, self.stride << 16 | 1 << 31, self.records, u32::from(self.dst_sel) | u32::from(self.id) << 12 | is_code << 21 | u32::from(add_tid) << 23 | oob << 28]);
        }
        let oob = if self.stride == 0 { 3 } else { 0 };
        Vsharp::decode(&[0, self.stride << 16, self.records, u32::from(self.dst_sel) | u32::from(self.id) << 12 | oob << 28])
    }

    /// The bytes bound for the V#: its extent, or (a swizzled V#) `fmtbuf::swizzled_bytes` with no reach proof (the whole rest of the
    /// buffer where the V# does not check the byte offset).
    fn range(&self) -> Result<u64, &'static str> {
        let v = self.vsharp();
        if self.swz.is_none() {
            return Ok(v.extent());
        }
        Ok(fmtbuf::swizzled_bytes(&v, None, 32)?.unwrap_or(4096 - self.base))
    }

    /// The byte of the V#'s range (from its base) of each byte of lane `lane`'s element, None where the access is out of range: the linear
    /// address, or the swizzled one of RDNA 2 ISA 8.1.5 for each byte of the offset space (the dwords interleaved by the index stride, the bytes
    /// of a dword together), the whole element inside the bound ("all or nothing", Table 35 note 3), the V#'s own index and offset checks.
    fn positions(&self, lane: u32) -> Option<Vec<usize>> {
        let n = self.bytes() as usize;
        let Some((is_code, add_tid, oob)) = self.swz else {
            return self.in_range(lane).map(|p| (p..p + n).collect());
        };
        let v = self.vsharp();
        let idx = lane + if add_tid { lane } else { 0 };
        let off = self.offset + self.voff;
        let soff = u64::from(self.soff.unwrap_or(0));
        if idx >= v.index_limit() || (oob == 0 && off >= self.stride) || soff % 4 != 0 {
            return None;
        }
        let is = 8u64 << is_code;
        let (msb, lsb) = (u64::from(idx) / is, u64::from(idx) % is);
        let at = |b: u32| soff + (msb * u64::from(self.stride) + u64::from((off + b) / 4) * 4) * is + lsb * 4 + u64::from((off + b) % 4);
        let last = at(n as u32 - 1);
        (last / 4 * 4 + 4 <= self.range().ok()?).then(|| (0..n as u32).map(|b| at(b) as usize).collect())
    }

    fn bytes(&self) -> u32 {
        format::gfx10(self.id).expect("format").bytes()
    }

    /// The game's own address math, in bytes (RDNA 2 ISA 8.1, Table 37 "Stride": `stride * index + offset`; Table 35, note 3: the element is
    /// in range only entirely: the V#'s index check (`index >= NumRecords` is out) and the whole element inside the V#'s bytes).
    fn in_range(&self, idx: u32) -> Option<usize> {
        let len = self.vsharp().extent();
        let pos = u64::from(self.stride) * u64::from(idx) + u64::from(self.offset) + u64::from(self.voff) + u64::from(self.soff.unwrap_or(0));
        let index_ok = self.stride == 0 || idx < self.records;
        (index_ok && pos + u64::from(self.bytes()) <= len).then_some(pos as usize)
    }
}

/// What the translated access is given for a case: the route `texel_view` chose and the words it wrote.
struct Chosen {
    bind: TexelBind,
    info: [u32; 4],
    bind_word: u32,
}

fn choose(case: &Case, store: bool, l: &Limits, supports: &dyn Fn(vk::Format, vk::FormatFeatureFlags) -> bool) -> Result<Chosen, &'static str> {
    let v = case.vsharp();
    let access = TexelAccess { pc: 0, res: 0, store, class: NumClass::Any, comps: 4, idxen: true, offset: case.offset, dynamic: case.voff > 0 || case.soff.is_some(), own_format: None };
    let (bind, view_class, info) = fmtbuf::texel_view(l, supports, &v, &[&access], case.class, store, case.stride, case.range()?, case.base)?;
    let class_word = (case.class == NumClass::Any).then(|| view_class.code());
    let bind_word = match bind {
        TexelBind::Raw { layout, .. } => fmtbuf::bind_word_raw(class_word, info.swizzle, layout, false),
        TexelBind::View { .. } => panic!("the device test runs the raw route: {case_id} is a view", case_id = case.id),
    };
    Ok(Chosen { bind, info: [info.bound, info.stride, info.count, info.index_scale], bind_word })
}

/// A load of 32 lanes against the CPU bytes: every lane's four registers.
fn check_load(c: &gvk::Ctx, case: Case, l: &Limits, supports: &dyn Fn(vk::Format, vk::FormatFeatureFlags) -> bool, why: Option<&'static str>) {
    let ch = choose(&case, false, l, supports).unwrap_or_else(|e| panic!("format {} stride {} offset {}: {e}", case.id, case.stride, case.offset));
    if let (TexelBind::Raw { view_refusal, .. }, Some(w)) = (ch.bind, why) {
        assert_eq!(view_refusal, w, "the view's reason");
    }
    let prog = program(false, &case);
    let data = Buf::new(4096);
    let bytes = pattern(4096, 0x9E37_79B9 ^ u64::from(case.id) ^ u64::from(case.stride) << 8 ^ u64::from(case.offset) << 20);
    data.write(&bytes);
    let plain = Buf::new(32 * 16);
    plain.write(&vec![0xEEu8; 32 * 16]);
    dispatch(c, &Run { prog: &prog, data: &data, base: case.base, len: case.range().unwrap(), plain: &plain, info: ch.info, bind_word: ch.bind_word, soff: case.soff.unwrap_or(0), kind: fmtbuf::swizzle_kind(&case.vsharp()) });
    let got = plain.read();
    for lane in 0..32u32 {
        let want = match case.positions(lane) {
            Some(ps) => decode(case.id, gather(&bytes, case.base as usize, &ps)),
            None => [0; 4],
        };
        let at = lane as usize * 16;
        let regs: Vec<u32> = (0..4).map(|k| u32::from_le_bytes(got[at + 4 * k..at + 4 * k + 4].try_into().unwrap())).collect();
        // (A normalized value is an integer over the maximum: the card's division may differ from the CPU's in the last bit.)
        let unorm = format::gfx10(case.id).is_some_and(|f| f.num == Num::Unorm);
        // (Every other float-valued format is exact but for the card's division by the maximum, or an unsigned small float's NaN payload.)
        let float_valued = format::gfx10(case.id).is_some_and(|f| !matches!(f.num, Num::Uint | Num::Sint));
        for k in 0..4 {
            let (g, w) = (f32::from_bits(regs[k]), f32::from_bits(want[k]));
            let same = regs[k] == want[k] || (unorm && (g - w).abs() <= 1e-6) || (float_valued && ((g.is_nan() && w.is_nan()) || (g - w).abs() <= 1e-6 * w.abs().max(1e-3)));
            assert!(same, "load: format {} stride {} offset {} base {} lane {lane} component {k}: {:?} against {:?}", case.id, case.stride, case.offset, case.base, regs, want);
        }
    }
}

/// A store of 32 lanes against the CPU bytes: the whole buffer afterwards (an element outside the V#'s range, and every byte around an
/// element, is as it was).
fn check_store(c: &gvk::Ctx, case: Case, l: &Limits, supports: &dyn Fn(vk::Format, vk::FormatFeatureFlags) -> bool, why: Option<&'static str>) {
    let ch = choose(&case, true, l, supports).unwrap_or_else(|e| panic!("format {} stride {} offset {}: {e}", case.id, case.stride, case.offset));
    if let (TexelBind::Raw { view_refusal, .. }, Some(w)) = (ch.bind, why) {
        assert_eq!(view_refusal, w, "the view's reason");
    }
    let prog = program(true, &case);
    let data = Buf::new(4096);
    let before = pattern(4096, 0xC2B2_AE35 ^ u64::from(case.id) ^ u64::from(case.stride) << 8 ^ u64::from(case.offset) << 20);
    data.write(&before);
    // The lanes' registers: values inside the format's widths (small integers; normalized values that are a whole number over the maximum).
    let f = format::gfx10(case.id).expect("format");
    let mut regs = [[0u32; 4]; 32];
    for (lane, r) in regs.iter_mut().enumerate() {
        for k in 0..4 {
            let w = u32::from(f.bits[k]).max(1);
            let m = if w >= 8 { 0xFF } else { (1u32 << w) - 1 };
            let v = ((lane as u32 * 37 + k as u32 * 11 + 5).wrapping_mul(2654435761u32) >> 7) & m;
            r[k] = match f.num {
                Num::Unorm => (v.min(((1u64 << w) - 1).min(255) as u32) as f32 / ((1u64 << w) - 1) as f32).to_bits(),
                _ => v,
            };
        }
    }
    // (A normalized value is `v` over the maximum only when `v` is below it: `min` above keeps it so.)
    let plain = Buf::new(32 * 16);
    plain.write(&regs.iter().flatten().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>());
    dispatch(c, &Run { prog: &prog, data: &data, base: case.base, len: case.range().unwrap(), plain: &plain, info: ch.info, bind_word: ch.bind_word, soff: case.soff.unwrap_or(0), kind: fmtbuf::swizzle_kind(&case.vsharp()) });
    let mut want = before.clone();
    for lane in 0..32u32 {
        if let Some(ps) = case.positions(lane) {
            // (The V#'s DST_SEL: channel k of the element is the source position k names, `rdna::translate` `store_sources`.)
            let bits = encode(case.id, store_gather(case.id, case.dst_sel, regs[lane as usize]));
            for (i, p) in ps.iter().enumerate() {
                want[case.base as usize + p] = (bits >> (8 * i)) as u8;
            }
        }
    }
    let got = data.read();
    for i in 0..got.len() {
        assert_eq!(got[i], want[i], "store: format {} stride {} offset {} base {}: byte {i} (V# range {}..{})", case.id, case.stride, case.offset, case.base, case.base, case.base + case.vsharp().extent());
    }
}

/// Exercise repeated packing for both legal one-channel and four-channel stores.
/// The final full-width site gives every returned dword distinct data. Leave a gap between
/// elements, start off a dword boundary, and keep 13 lanes outside the descriptor.
#[test]
fn repeated_raw_store_packs_match_cpu_bytes() {
    let _g = crate::mem::test_state::DEVICE.lock();
    let Some(c) = device() else { return };
    check_repeated_packs(c, true, &[(20, IDENTITY), (20, 1 | 5 << 3 | 6 << 6 | 7 << 9)]);
    check_repeated_packs(c, false, &[(75, IDENTITY), (75, 7 | 4 << 3 | 1 << 6 | 6 << 9), (54, 4 | 1 << 3 | 6 << 6 | 5 << 9)]);
}

fn check_repeated_packs(c: &gvk::Ctx, narrow: bool, cases: &[(u16, u16)]) {
    let mut words = Vec::from(mubuf(op("buffer_load_dwordx4"), 0, 4, 4, 0, false, 128));
    for j in 0..9 {
        let name = if narrow && j < 8 { "buffer_store_format_x" } else { "buffer_store_format_xyzw" };
        words.extend(mubuf(op(name), 0, 4, 0, 1 + 20 * j, false, 128));
    }
    words.push(0xBF81_0000);
    let code = rdna::decode_program(&words).unwrap();
    let plan = analysis::analyze(&code, 10, 0);
    let fmt = plan.resources.iter().position(|r| r.formatted).unwrap();
    let plain = plan.resources.iter().position(|r| r.kind == ResKind::Buffer && !r.formatted).unwrap();
    let fp = tr::fmtplan::format_plan(&code, &plan, false).unwrap();
    let sites: Vec<_> = fp.texels.iter().filter(|a| a.res == fmt).collect();
    assert_eq!(sites.len(), 9);
    let resources = plan.resources.iter().map(|r| ResSpec::Buffer {
        format: if r.formatted { tr::FORMAT_NATIVE } else { 0 }, dst_sel: 0xFAC,
    }).collect();
    let out = tr::translate(&code, &plan, &base_spec(false, resources)).unwrap();
    assert!(out.warnings.is_empty(), "{:?}", out.warnings);
    let prog = Prog { spirv: out.spirv, plan, fmt, plain };
    let plain = Buf::new(32 * 16);
    let data = Buf::new(32 * 192);
    let before = pattern(32 * 192, 0xcafe);
    for &(id, dst) in cases {
        let case = Case::new(id, 192, 1, 0, 19).with_dst_sel(dst);
        let len = case.range().unwrap();
        let (bind, class, info) = fmtbuf::texel_view(
            &Limits::GUARANTEED, &no_view, &case.vsharp(), &sites, case.class, true, case.stride, len, 0,
        ).unwrap();
        let TexelBind::Raw { layout, .. } = bind else { panic!("expected raw store") };
        assert_eq!(info.swizzle == 0, dst == IDENTITY);
        let bind_word = fmtbuf::bind_word_raw(Some(class.code()), info.swizzle, layout, false);
        let info = [info.bound, info.stride, info.count, info.index_scale];
        let mut want = before.clone();
        let mut input = Vec::new();
        for lane in 0..32u32 {
            let v = 1 + lane * 7;
            let regs = [v, v + 1, v + 2, v + 3];
            input.extend(regs.into_iter().flat_map(u32::to_le_bytes));
            for j in 0..9 {
                let site = Case { offset: 1 + 20 * j, ..case };
                let Some(ps) = site.positions(lane) else { continue };
                let supplied = if narrow && j < 8 { [v, 0, 0, 0] } else { regs };
                let bits = encode(id, store_gather(id, dst, supplied)).to_le_bytes();
                for (p, byte) in ps.into_iter().zip(bits) {
                    want[p] = byte;
                }
            }
        }
        plain.write(&input);
        data.write(&before);
        dispatch(c, &Run { prog: &prog, data: &data, base: 0, len, plain: &plain, info, bind_word, soff: 0, kind: fmtbuf::swizzle_kind(&case.vsharp()) });
        for (i, (byte, expected)) in data.read().into_iter().zip(want).enumerate() {
            assert_eq!(byte, expected, "format {id} DST_SEL {dst:#x} byte {i}");
        }
    }
}

/// A card with no texel buffer support of any format: every access is the raw route (what `fmtbuf` does when the view cannot serve it).
fn no_view(_: vk::Format, _: vk::FormatFeatureFlags) -> bool {
    false
}


#[derive(Debug, PartialEq, Eq)]
struct BindingParity {
    legacy_report: String,
    outputs: Vec<Vec<u8>>,
    ring: Vec<u8>,
    submits: usize,
    picture_uses: usize,
}

fn binding_parity<D: super::issue::allwhy::ReplayDiagnostics, P: PicturePolicy>(c: &gvk::Ctx) -> BindingParity {
    use super::compute::{At, Verdict};
    use super::issue::allwhy::what_if::{Policy, wifrange::{Capture, Watch}};
    use crate::hle::libs::agc_cmd::op::{DISPATCH_DIRECT, DRAW_INDEX_AUTO};
    use rdna::translate::fmtplan::AttrFetch;

    let mut rec = VkRecorder::<P>::with_pictures(Vec::new(), std::sync::Arc::new(Written::default())).unwrap();
    rec.reset_picture_descriptors();
    let mut totals = D::Totals::default();
    let mut frame = D::start(&totals, 0);
    let mut outputs = Vec::new();
    for (seq, opcode, vertex) in [(1, DISPATCH_DIRECT, false), (2, DRAW_INDEX_AUTO, true)] {
        let at = At { queue: 0, seq, submit: 1, packet: 0x1000 + 4 * seq };
        let case = Case::new(60, 6, 3, 0, 6);
        let v = case.vsharp();
        let lim = Limits::GUARANTEED;
        let prog = program_in(false, &case, vertex);
        let (info, bind_word) = if vertex {
            let attr = AttrFetch { pc: 0, res: 0, location: 0, class: NumClass::Any, comps: 4, instance: false, base: None, offset: case.offset, own_format: None };
            let (layout, info) = fmtbuf::raw_attribute(&lim, &v, &[&attr], case.stride, case.range().unwrap(), case.base).unwrap();
            ([info.bound, info.stride, info.count, info.index_scale], fmtbuf::bind_word_raw(None, info.swizzle, layout, false))
        } else {
            let chosen = choose(&case, false, &lim, &no_view).unwrap();
            (chosen.info, chosen.bind_word)
        };
        if <D::WhatIf as Policy>::ENABLED {
            let scope = D::what_if(&mut frame);
            scope.packet(at, opcode, 0, 4, false);
            let capture = Capture::new(at, scope, seq);
            (&capture).stage(if vertex { "vertex" } else { "compute" });
            (&capture).resource(prog.fmt);
            fmtbuf::observe_vsharp_fields(Some(v.raw[3]), &capture);
            fmtbuf::observe_vsharp_format(Some(v.raw[3]), &capture);
            fmtbuf::observe_vsharp_oob(Some(v.num_records), Some(v.raw[3]), &capture);
        }
        let data = Buf::new(4096);
        data.write(&pattern(4096, 73));
        let plain = Buf::new(32 * 16);
        plain.write(&[0xee; 32 * 16]);
        run_with_recorder(c, &Run { prog: &prog, data: &data, base: case.base, len: case.range().unwrap(),
            plain: &plain, info, bind_word, soff: 0, kind: fmtbuf::swizzle_kind(&v) }, vertex, Some(&mut rec));
        let bytes = plain.read();
        assert_ne!(&bytes[..16], &[0xee; 16], "a shader wrote the output");
        assert_ne!(&bytes[..16], &[0; 16], "the in-range access returned data");
        assert_eq!(&bytes[5 * 16..6 * 16], &[0; 16], "the last element is clipped");
        outputs.push(bytes);
        D::collecting(&mut frame).finish(at, opcode, Verdict::Done, None, false, false);
    }
    if <D::WhatIf as Policy>::ENABLED {
        D::what_if(&mut frame).fence();
    }
    let report = D::finish(frame, &mut totals).unwrap();
    let legacy_report = if <D::WhatIf as Policy>::ENABLED {
        let (legacy, shadow) = report.split_once("# WHATIF v1").expect("shadow report");
        for stage in ["compute", "vertex"] {
            assert!(shadow.lines().any(|line| line.starts_with("check=descriptor.vsharp.type ") && line.contains(stage)));
        }
        legacy.to_owned()
    } else {
        report
    };
    let picture_uses = rec.picture_descriptors().map_or(0, |ring| {
        let (uses, overflow) = ring.uses_after_fence(&mut 0);
        assert!(!overflow);
        uses.len()
    });
    BindingParity { legacy_report, outputs, ring: rec.ring().bytes(), submits: rec.submits as usize, picture_uses }
}

#[test]
fn wifrange_real_draw_and_dispatch_keep_native_bytes_across_four_what_if_cells() {
    use super::images::{ImageAllWhyOnly, NoDiag};
    use super::issue::allwhy::{Collect, CollectWithWhatIf, Collector, what_if};
    use super::prtpics::policy::Record;

    let _device = crate::mem::test_state::DEVICE.lock();
    let Some(c) = device() else { return };
    type Bare = Collector<NoDiag, ImageAllWhyOnly>;
    type Shadow = Collector<NoDiag, ImageAllWhyOnly, what_if::On>;
    let a = binding_parity::<Bare, Off>(c);
    assert_eq!(a.submits, 2);
    assert_eq!(a.picture_uses, 0);
    assert_eq!(a, binding_parity::<Shadow, Off>(c));
    let b = binding_parity::<Bare, Record>(c);
    assert_eq!(b.picture_uses, 0);
    assert_eq!(b, binding_parity::<Shadow, Record>(c));
    assert_eq!(binding_parity::<Collect, Off>(c), binding_parity::<CollectWithWhatIf, Off>(c));
    assert_eq!(binding_parity::<Collect, Record>(c), binding_parity::<CollectWithWhatIf, Record>(c));
}

/// The stride and the constant offset of an access in bytes (round 8): loads by byte position for every element size, at every byte of a
/// dword, with the all-or-nothing end check.
#[test]
fn a_load_by_byte_position_reads_the_element_the_address_math_names() {
    let _g = crate::mem::test_state::DEVICE.lock();
    let Some(c) = device() else { return };
    let l = Limits::GUARANTEED;
    let cases = [
        // (a stride that is not the element's, an offset that is not a multiple of it, both; each element size)
        Case::new(60, 6, 0, 0, 20),      // R8G8B8A8 UINT, 4-byte element, stride 6
        Case::new(56, 8, 2, 4, 16),      // R8G8B8A8 UNORM, offset 2
        Case::new(75, 20, 4, 0, 10),     // R32G32B32A32 UINT, 16 bytes at stride 20
        Case::new(75, 20, 6, 8, 10),     // 16 bytes at a byte that is not a dword boundary: five dwords
        Case::new(75, 17, 3, 0, 12),     // 16 bytes at stride 17, offset 3: every lane at another byte of a dword
        Case::new(72, 14, 3, 0, 20),     // R32G32B32 UINT, 12 bytes at stride 14
        Case::new(69, 10, 2, 0, 20),     // R16G16B16A16 UINT, 8 bytes
        Case::new(69, 13, 1, 4, 16),     // 8 bytes at stride 13
        Case::new(11, 3, 1, 0, 20),      // R16 UINT at an odd byte: a component that crosses a dword
        Case::new(5, 3, 1, 0, 20),       // R8 UINT
        Case::new(54, 7, 1, 0, 20),      // 2_10_10_10 UINT at an odd byte
        Case::new(62, 12, 2, 0, 10),     // R32G32 UINT, 8 bytes at offset 2
        // a byte offset with a register part: a VGPR offset (OFFEN), an SGPR offset, both, with the instruction's own
        Case::new(60, 8, 1, 0, 16).with_regs(3, None),
        Case::new(75, 20, 0, 0, 10).with_regs(0, Some(6)),
        Case::new(69, 12, 2, 4, 16).with_regs(5, Some(1)),
        // a stride of 0: every lane reads the element at the constant offset, whatever the index
        Case::new(60, 0, 2, 0, 16),
        // all or nothing: the element at index 5 starts inside the V#'s 36 bytes and ends outside them (30 + 3 + 4 > 36)
        Case::new(60, 6, 3, 0, 6),
        // the element ends exactly at the range's end: in
        Case::new(60, 6, 2, 0, 6),
    ];
    for case in cases {
        check_load(c, case, &l, &no_view, None);
    }
}

/// The same for stores: the element's own bytes change and no byte around it, each element size, at every byte of a dword.
#[test]
fn a_store_by_byte_position_writes_only_the_element_the_address_math_names() {
    let _g = crate::mem::test_state::DEVICE.lock();
    let Some(c) = device() else { return };
    let l = Limits::GUARANTEED;
    let cases = [
        Case::new(60, 6, 0, 0, 20),
        Case::new(56, 8, 2, 4, 16),
        Case::new(75, 20, 6, 8, 10),
        Case::new(75, 17, 3, 0, 12),
        Case::new(72, 14, 3, 0, 20),
        Case::new(69, 13, 1, 4, 16),
        Case::new(11, 3, 1, 0, 20),
        Case::new(5, 3, 1, 0, 20),
        Case::new(54, 7, 1, 0, 20),
        Case::new(60, 6, 3, 0, 6),
        Case::new(60, 6, 2, 0, 6),
        Case::new(60, 8, 1, 0, 16).with_regs(3, None),
        Case::new(75, 20, 0, 0, 10).with_regs(0, Some(6)),
        Case::new(69, 12, 2, 4, 16).with_regs(5, Some(1)),
    ];
    for case in cases {
        check_store(c, case, &l, &no_view, None);
    }
}

/// The access the card's own view serves is unchanged where the raw route is forced: a whole number of elements at an aligned stride and
/// offset is the same bytes by position as by element.
#[test]
fn an_aligned_access_is_the_same_by_byte_position() {
    let _g = crate::mem::test_state::DEVICE.lock();
    let Some(c) = device() else { return };
    let l = Limits::GUARANTEED;
    for case in [Case::new(60, 4, 0, 0, 32), Case::new(75, 16, 0, 0, 20), Case::new(75, 32, 16, 0, 12), Case::new(69, 8, 0, 16, 20), Case::new(56, 4, 0, 0, 32)] {
        check_load(c, case, &l, &no_view, None);
        check_store(c, case, &l, &no_view, None);
    }
    // The access a view serves is a view (nothing raw): the route is the card's, as before.
    let supports = |_: vk::Format, _: vk::FormatFeatureFlags| true;
    let v = Case::new(60, 4, 0, 64, 32);
    let access = TexelAccess { pc: 0, res: 0, store: false, class: NumClass::Any, comps: 4, idxen: true, offset: 0, dynamic: false, own_format: None };
    let (bind, _, info) = fmtbuf::texel_view(&l, &supports, &v.vsharp(), &[&access], NumClass::Any, false, 4, v.vsharp().extent(), 64).unwrap();
    assert!(matches!(bind, TexelBind::View { range: 128, .. }), "{bind:?}");
    assert_eq!((info.stride, info.index_scale, info.count), (4, 1, 32));
}

/// Round 7's route choices, each on the device: what the card's view cannot serve is the raw route, and its bytes are the CPU's.
#[test]
fn what_a_view_cannot_serve_reads_and_writes_the_cpu_bytes() {
    let _g = crate::mem::test_state::DEVICE.lock();
    let Some(c) = device() else { return };
    let all = |_: vk::Format, _: vk::FormatFeatureFlags| true;
    // A class that is not the format's: R8G8B8A8 UNORM (float) used as an unsigned integer. The raw route moves the converted bits untyped.
    let mut by_class = Case::new(56, 4, 0, 0, 32);
    by_class.class = NumClass::Uint;
    let l = Limits::GUARANTEED;
    check_load(c, by_class, &l, &all, Some(refusal::TEXEL_CLASS_MISMATCH));
    check_store(c, by_class, &l, &all, Some(refusal::TEXEL_CLASS_MISMATCH));
    // A range over maxTexelBufferElements (a card that allows 8 elements: 32 are used).
    let small = Limits { max_texel_elements: 8, ..Limits::GUARANTEED };
    let over = Case::new(60, 4, 0, 0, 32);
    check_load(c, over, &small, &all, Some(refusal::TEXEL_RANGE_OVER_LIMIT));
    check_store(c, over, &small, &all, Some(refusal::TEXEL_RANGE_OVER_LIMIT));
    // An offset that is a multiple of 4 but not of the element (12-byte elements, the range at 4: no whole number of elements before it is
    // aligned to 16 inside the buffer), and an offset a view cannot have for 8-byte elements.
    let off = Case::new(72, 12, 0, 4, 20);
    check_load(c, off, &l, &all, Some(refusal::TEXEL_OFFSET_ALIGNMENT));
    check_store(c, off, &l, &all, Some(refusal::TEXEL_OFFSET_ALIGNMENT));
    let off8 = Case::new(69, 8, 0, 12, 20);
    check_load(c, off8, &l, &all, Some(refusal::TEXEL_OFFSET_ALIGNMENT));
    check_store(c, off8, &l, &all, Some(refusal::TEXEL_OFFSET_ALIGNMENT));
    // A stride and an offset that are not the element's, with a card that offers the view of the format: the raw route says why.
    check_load(c, Case::new(60, 6, 0, 0, 20), &l, &all, Some(refusal::TEXEL_STRIDE_NOT_ELEMENT));
    check_load(c, Case::new(60, 8, 2, 0, 16), &l, &all, Some(refusal::TEXEL_OFFSET_NOT_ELEMENT));
}

/// covdesc2v2 (COVDESC-0039 and 0040): every packed 10/11-bit format Vulkan has no texel buffer format of (10_11_11 of the six integer number
/// formats, ids 30 to 35; 11_11_10, 37 to 43; 10_10_10_2, 44 to 49: ISA Table 47) is unpacked by the translated program on the card, the raw route
/// of its layout (`fmtplan::RawPacked`), whatever the device offers (a made-up report each: one that offers every texel format, one that offers none).
/// Every lane's four registers are the CPU's decode of the element's bits; a store of the integer and normalized formats writes only its own bytes.
#[test]
fn a_packed_format_with_no_vulkan_texel_format_is_unpacked_by_the_raw_route_on_the_device() {
    let _g = crate::mem::test_state::DEVICE.lock();
    let Some(c) = device() else { return };
    let l = Limits::GUARANTEED;
    let all = |_: vk::Format, _: vk::FormatFeatureFlags| true;
    let cards: [&dyn Fn(vk::Format, vk::FormatFeatureFlags) -> bool; 2] = [&all, &no_view];
    for id in (30u16..=35).chain(37..=49) {
        for card in cards {
            // (An element per record, and a stride that is not the element's at a byte that is not a dword boundary.)
            check_load(c, Case::new(id, 4, 0, 0, 24), &l, card, None);
            check_load(c, Case::new(id, 6, 2, 4, 20), &l, card, None);
            if format::gfx10(id).is_some_and(|f| matches!(f.num, Num::Uint | Num::Sint | Num::Unorm)) {
                check_store(c, Case::new(id, 4, 0, 0, 24), &l, card, None);
                check_store(c, Case::new(id, 6, 2, 4, 20), &l, card, None);
            }
        }
    }
}

/// A vertex attribute load the card's vertex input unit cannot serve, pulled by device address (vertex pulling, `vtxin`): the translated
/// vertex stage runs on the card with the bind word the draw writes for a raw attribute resource (`fmtbuf::raw_attribute`,
/// `fmtbuf::bind_word_raw`) over a buffer whose bytes the test chose, and each vertex's four registers are the CPU's: the element the
/// vertex id names at `stride * id + offset` bytes, in range only entirely (RDNA 2 ISA 8.1, Table 37 and Table 35 note 3). The
/// cases are what Vulkan's vertex input cannot do: a stride over the limit, an address that is not a multiple of the component size, an
/// element at a byte that is not a dword boundary.
#[test]
fn a_vertex_attribute_the_unit_cannot_serve_is_pulled_by_address() {
    use rdna::translate::fmtplan::AttrFetch;
    let _g = crate::mem::test_state::DEVICE.lock();
    let Some(c) = device() else { return };
    // The limits the cases are over: a stride of 24 and an offset of 2 are over a device that allows a stride of 16 and no unaligned fetch.
    let l = Limits { max_binding_stride: 16, max_attr_offset: 1, ..Limits::GUARANTEED };
    let cases = [
        Case::new(60, 24, 0, 0, 20),   // R32G32B32A32 UINT at stride 24 (over the limit of 16)
        Case::new(56, 20, 2, 4, 16),   // R8G8B8A8 UNORM at stride 20, offset 2
        Case::new(75, 17, 3, 0, 12),   // 16 bytes at stride 17, offset 3: every lane at another byte of a dword
        Case::new(22, 12, 2, 0, 20),   // R32 FLOAT at offset 2 (not a multiple of its component size)
        Case::new(69, 13, 1, 4, 16),   // 8 bytes at stride 13
        Case::new(60, 6, 3, 0, 6),     // all or nothing: the element of lane 5 ends past the range
        Case::new(60, 0, 2, 0, 16),    // stride 0
    ];
    for case in cases {
        let v = case.vsharp();
        let a = AttrFetch { pc: 0, res: 0, location: 0, class: NumClass::Any, comps: 4, instance: false, base: None, offset: case.offset, own_format: None };
        let (layout, info) = fmtbuf::raw_attribute(&l, &v, &[&a], case.stride, case.range().unwrap(), case.base).unwrap_or_else(|e| panic!("format {} stride {} offset {}: {e}", case.id, case.stride, case.offset));
        let bind_word = fmtbuf::bind_word_raw(None, info.swizzle, layout, false);
        let prog = program_in(false, &case, true);
        let data = Buf::new(4096);
        let bytes = pattern(4096, 0x51ED_270B ^ u64::from(case.id) ^ u64::from(case.stride) << 8 ^ u64::from(case.offset) << 20);
        data.write(&bytes);
        let plain = Buf::new(32 * 16);
        plain.write(&vec![0xEEu8; 32 * 16]);
        draw_vertices(c, &Run { prog: &prog, data: &data, base: case.base, len: case.range().unwrap(), plain: &plain, info: [info.bound, info.stride, info.count, info.index_scale], bind_word, soff: 0, kind: fmtbuf::swizzle_kind(&v) });
        let got = plain.read();
        for lane in 0..32u32 {
            let want = match case.positions(lane) {
                Some(ps) => decode(case.id, gather(&bytes, case.base as usize, &ps)),
                None => [0; 4],
            };
            let at = lane as usize * 16;
            let regs: Vec<u32> = (0..4).map(|k| u32::from_le_bytes(got[at + 4 * k..at + 4 * k + 4].try_into().unwrap())).collect();
            let unorm = format::gfx10(case.id).is_some_and(|f| f.num == Num::Unorm);
            for k in 0..4 {
                let same = regs[k] == want[k] || (unorm && (f32::from_bits(regs[k]) - f32::from_bits(want[k])).abs() <= 1e-6);
                assert!(same, "attribute: format {} stride {} offset {} base {} vertex {lane} component {k}: {:?} against {:?}", case.id, case.stride, case.offset, case.base, regs, want);
            }
        }
    }
}

// --- swizzled buffer addressing (round 9): plain dword loads, stores and atomics over a V# in AMD's swizzled layout ---

/// A MUBUF word pair with the IDXEN and OFFEN flags as the case has them (`mubuf` always sets IDXEN).
fn mubuf_x(opc: u32, vaddr: u32, vdata: u32, srsrc: u32, offset: u32, idxen: bool, offen: bool, soffset: u32) -> [u32; 2] {
    [(0x38 << 26) | (opc << 18) | u32::from(idxen) << 13 | u32::from(offen) << 12 | offset, vaddr | vdata << 8 | (srsrc / 4) << 16 | soffset << 24]
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum SwzOp {
    Load,
    Store,
    /// `buffer_atomic_add` of the lane's dword (no return).
    Atomic,
}

/// One swizzled case: the V#'s fields, the access (its dword count, whether it has an index and a VGPR offset, its constant offset and its
/// SGPR offset).
#[derive(Clone, Copy, Debug)]
struct SwzCase {
    stride: u32,
    records: u32,
    /// Word 3 bits 22:21: the index stride is `8 << is_code`.
    is_code: u32,
    swizzle: bool,
    add_tid: bool,
    oob: u32,
    dwords: u32,
    idxen: bool,
    voff: u32,
    offset: u32,
    soff: Option<u32>,
}

impl SwzCase {
    fn new(stride: u32, records: u32, is_code: u32, swizzle: bool, add_tid: bool, oob: u32) -> SwzCase {
        SwzCase { stride, records, is_code, swizzle, add_tid, oob, dwords: 1, idxen: true, voff: 0, offset: 0, soff: None }
    }

    fn access(mut self, dwords: u32, voff: u32, offset: u32, soff: Option<u32>) -> SwzCase {
        self.dwords = dwords;
        self.voff = voff;
        self.offset = offset;
        self.soff = soff;
        self
    }

    fn vsharp(&self) -> Vsharp {
        Vsharp::decode(&[0, self.stride << 16 | u32::from(self.swizzle) << 31, self.records, u32::from(IDENTITY) | self.is_code << 21 | u32::from(self.add_tid) << 23 | self.oob << 28])
    }

    /// RDNA 2 ISA 8.1.5, "Swizzled Buffer Addressing", and Table 35: the byte of dword `j` of lane `lane`'s access, None where the V#'s own checks
    /// (the index against NumRecords under OOB_SELECT 0 and 1, and 3 with swizzle; the offset against the stride under 0) call it out of range
    /// or a swizzled access does not start on a dword.
    fn byte(&self, lane: u32, j: u32) -> Option<u64> {
        let v = self.vsharp();
        let idx = if self.idxen { lane } else { 0 } + if self.add_tid { lane } else { 0 };
        let off = self.offset + self.voff;
        let soff = u64::from(self.soff.unwrap_or(0));
        // OOB_SELECT 3 on a swizzled or ADD_TID V# (ISA Table 35, `Vsharp::oob3_end_checked`): rule A checks the index against NumRecords, rule B
        // checks no index; both check the end of the dword (note 4: dword ops per component) against the stride (A) or NumRecords less the SGPR
        // offset (B).
        let limit = if v.oob3_end_checked() && !v.oob3_rule_a() { u32::MAX } else { v.index_limit() };
        if idx >= limit || (self.oob == 0 && off >= self.stride) {
            return None;
        }
        if v.oob3_end_checked() {
            let end = u64::from(off) + 4 * u64::from(j) + 4;
            let lim = if v.oob3_rule_a() { u64::from(self.stride) } else { u64::from(self.records).saturating_sub(soff) };
            if end > lim {
                return None;
            }
        }
        if self.swizzle {
            if off % 4 != 0 {
                return None;
            }
            let is = 8u64 << self.is_code;
            let (msb, lsb) = (u64::from(idx) / is, u64::from(idx) % is);
            let off_msb = u64::from(off / 4 + j);
            Some(soff + (msb * u64::from(self.stride) + off_msb * 4) * is + lsb * 4)
        } else {
            Some(u64::from(off) + u64::from(idx) * u64::from(self.stride) + soff + u64::from(j) * 4)
        }
    }
}

/// The program of a case: the swizzled access on resource s[0:3] and the plain buffer on s[4:7] (the lane's `dwords` dwords at `v0 * 16`).
fn swz_program(op: SwzOp, case: &SwzCase) -> Prog {
    swz_program_with(op, case, &|_| {}).0
}

/// `swz_program` with `edit` applied to the spec, and the translation's bindings.
fn swz_program_with(op: SwzOp, case: &SwzCase, edit: &dyn Fn(&mut Spec)) -> (Prog, Vec<tr::Binding>) {
    let n = case.dwords;
    let name = |what: &str| match n {
        1 => format!("buffer_{what}_dword"),
        2 => format!("buffer_{what}_dwordx2"),
        3 => format!("buffer_{what}_dwordx3"),
        _ => format!("buffer_{what}_dwordx4"),
    };
    let offen = case.voff > 0;
    let vaddr = if case.idxen { 0 } else { 1 };
    let soffset = if case.soff.is_some() { 8 } else { 128 };
    let mut words = Vec::new();
    if offen {
        words.push(0x7E00_0000 | 1 << 17 | 1 << 9 | (128 + case.voff));
    }
    match op {
        SwzOp::Load => {
            words.extend(mubuf_x(op_of(&name("load")), vaddr, 4, 0, case.offset, case.idxen, offen, soffset));
            words.extend(mubuf_x(op_of(&name("store")), 0, 4, 4, 0, true, false, 128));
        }
        SwzOp::Store => {
            words.extend(mubuf_x(op_of(&name("load")), 0, 4, 4, 0, true, false, 128));
            words.extend(mubuf_x(op_of(&name("store")), vaddr, 4, 0, case.offset, case.idxen, offen, soffset));
        }
        SwzOp::Atomic => {
            words.extend(mubuf_x(op_of("buffer_load_dword"), 0, 4, 4, 0, true, false, 128));
            words.extend(mubuf_x(op_of("buffer_atomic_add"), vaddr, 4, 0, case.offset, case.idxen, offen, soffset));
        }
    }
    words.push(0xBF81_0000);
    let code = rdna::decode_program(&words).expect("program decodes");
    let plan = analysis::analyze(&code, 10, 0);
    assert_eq!(plan.resources.len(), 2, "{:?}", plan.resources);
    // The swizzled resource is the one the program writes (a store, an atomic) or the one it only reads (a load) beside the plain buffer.
    let swz = match op {
        SwzOp::Load => plan.resources.iter().position(|r| !r.written),
        _ => plan.resources.iter().position(|r| r.written && (op == SwzOp::Store || r.atomic)),
    }
    .expect("the swizzled resource");
    let plain = 1 - swz;
    let resources = plan.resources.iter().map(|_| ResSpec::Buffer { format: 0, dst_sel: 0 }).collect();
    let mut spec = base_spec(false, resources);
    edit(&mut spec);
    let out = tr::translate(&code, &plan, &spec).expect("the program translates");
    assert!(out.warnings.is_empty(), "{:?}", out.warnings);
    (Prog { spirv: out.spirv, plan, fmt: swz, plain }, out.bindings)
}

fn op_of(name: &str) -> u32 {
    op(name)
}

/// What a swizzled case did: the bound `fmtbuf::swizzled_bytes` gave, or the refusal.
fn run_swizzled(c: &gvk::Ctx, op: SwzOp, case: SwzCase) -> Result<(), &'static str> {
    const BASE: u64 = 16;
    let prog = swz_program(op, &case);
    let v = case.vsharp();
    let reach = fmtbuf::SwzUse::of(&prog.plan.resources[prog.fmt]).reach;
    let data_len = 8192usize;
    let range = if fmtbuf::swizzled(&v) {
        match fmtbuf::swizzled_bytes(&v, reach, 32)? {
            Some(n) => n,
            None => data_len as u64 - BASE,
        }
    } else {
        v.extent()
    };
    assert!(range + BASE <= data_len as u64, "{case:?}: the bound {range} is more than the test buffer holds");
    let data = Buf::new(data_len);
    let before = pattern(data_len, 0x2545_F491 ^ u64::from(case.stride) << 8 ^ u64::from(case.records) << 20 ^ u64::from(case.is_code));
    data.write(&before);
    let plain = Buf::new(32 * 16);
    let lanes: Vec<[u32; 4]> = (0..32u32).map(|l| [l * 4 + 1, l * 4 + 2, l * 4 + 3, l * 4 + 4]).collect();
    let init: Vec<u8> = if op == SwzOp::Load { vec![0xEEu8; 32 * 16] } else { lanes.iter().flatten().flat_map(|w| w.to_le_bytes()).collect() };
    plain.write(&init);
    let info = [0, case.stride, range as u32, v.index_limit()];
    dispatch(c, &Run { prog: &prog, data: &data, base: BASE, len: range, plain: &plain, info, bind_word: 0, soff: case.soff.unwrap_or(0), kind: fmtbuf::swizzle_kind(&v) });
    let linear_range = !fmtbuf::swizzled(&v);
    let mut want = before.clone();
    let mut want_plain = init.clone();
    for lane in 0..32u32 {
        for j in 0..case.dwords {
            let pos = case.byte(lane, j).filter(|p| {
                // (A V# in the linear layout is bound as its extent, an access past it is out of range; a swizzled one's bound covers every access
                // the checks pass: a byte past it is the bound's fault, and the assert says so.)
                if linear_range {
                    *p + 4 <= range
                } else {
                    assert!(*p + 4 <= range, "{case:?}: lane {lane} dword {j} at byte {p} is past the bound {range}");
                    true
                }
            });
            let at = BASE as usize + pos.unwrap_or(0) as usize;
            let word = |b: &[u8], at: usize| u32::from_le_bytes(b[at..at + 4].try_into().unwrap());
            match op {
                SwzOp::Load => {
                    let w = if pos.is_some() { word(&before, at) } else { 0 };
                    let o = lane as usize * 16 + 4 * j as usize;
                    want_plain[o..o + 4].copy_from_slice(&w.to_le_bytes());
                }
                SwzOp::Store => {
                    if pos.is_some() {
                        want[at..at + 4].copy_from_slice(&lanes[lane as usize][j as usize].to_le_bytes());
                    }
                }
                SwzOp::Atomic => {
                    if pos.is_some() {
                        let w = word(&want, at).wrapping_add(lanes[lane as usize][0]);
                        want[at..at + 4].copy_from_slice(&w.to_le_bytes());
                    }
                }
            }
        }
    }
    let got = data.read();
    for i in 0..got.len() {
        assert_eq!(got[i], want[i], "{op:?} {case:?}: byte {i} of the buffer (the V# range is {BASE}..{})", BASE + range);
    }
    if op == SwzOp::Load {
        assert_eq!(plain.read(), want_plain, "{op:?} {case:?}: the lanes' registers");
    }
    Ok(())
}

/// Round 9: a swizzled V# is read, written and atomically added to at the byte the ISA's swizzled formula names (8.1.5), for every index stride,
/// every dword count, with and without ADD_TID, a VGPR offset, an SGPR offset and a constant offset, under the four OOB selects (the cases
/// the bound cannot decide are the refusal, never a read).
#[test]
fn a_swizzled_buffer_is_accessed_at_the_byte_the_swizzle_formula_names() {
    let _g = crate::mem::test_state::DEVICE.lock();
    let Some(c) = device() else { return };
    let mut served = 0;
    let mut cases = Vec::new();
    for is_code in 0..4 {
        for stride in [4u32, 16, 48] {
            for oob in 0..4 {
                for add_tid in [false, true] {
                    cases.push(SwzCase::new(stride, 64, is_code, true, add_tid, oob).access(1, 0, 0, None));
                    cases.push(SwzCase::new(stride, 64, is_code, true, add_tid, oob).access(4, 0, 0, None));
                }
            }
        }
    }
    // A constant offset, a VGPR offset and an SGPR offset (each a multiple of 4, an element-aligned start), x2 and x3 accesses, a stride whose
    // records are cut by a small NumRecords, an index stride that does not divide the lanes.
    for is_code in 0..4 {
        cases.push(SwzCase::new(48, 64, is_code, true, false, 0).access(2, 0, 8, None));
        cases.push(SwzCase::new(48, 64, is_code, true, false, 0).access(3, 8, 4, Some(64)));
        cases.push(SwzCase::new(48, 24, is_code, true, false, 0).access(1, 0, 0, None));
        cases.push(SwzCase::new(48, 24, is_code, true, true, 1).access(1, 0, 4, Some(16)));
        cases.push(SwzCase::new(32, 200, is_code, true, false, 2).access(4, 4, 0, Some(32)));
        // the offset against the stride (OOB_SELECT 0): 44 + 16 bytes reaches past a stride of 48
        cases.push(SwzCase::new(48, 64, is_code, true, false, 0).access(4, 0, 36, None));
    }
    // ADD_TID with no SWIZZLE_ENABLE: the linear layout, the thread id in the index
    for oob in 0..3 {
        cases.push(SwzCase::new(16, 64, 0, false, true, oob).access(4, 0, 0, None));
        cases.push(SwzCase::new(48, 40, 0, false, true, oob).access(2, 0, 4, Some(8)));
    }
    // an access with no index (IDXEN off): every lane is index 0 (plus the thread id)
    for add_tid in [false, true] {
        let mut k = SwzCase::new(48, 64, 1, true, add_tid, 1).access(1, 8, 0, None);
        k.idxen = false;
        cases.push(k);
    }
    let (mut refused, mut ran) = (std::collections::BTreeMap::<&str, u32>::new(), 0);
    for case in &cases {
        for op in [SwzOp::Load, SwzOp::Store, SwzOp::Atomic] {
            if op == SwzOp::Atomic && case.dwords > 1 {
                continue;
            }
            // (Where a stride is shorter than the access, one lane's later dwords are another lane's first: the layout aliases, and the order of
            // the writes is the card's, not the formula's. Loads read the same bytes whatever the order.)
            if op != SwzOp::Load && case.swizzle && case.stride < case.offset + case.voff + 4 * case.dwords {
                continue;
            }
            // (An access with no index and no thread id is every lane's, at one address: a store there is a race.)
            if op != SwzOp::Load && !case.idxen && !case.add_tid {
                continue;
            }
            match run_swizzled(c, op, *case) {
                Ok(()) => {
                    served += 1;
                    ran += 1;
                }
                Err(why) => *refused.entry(why).or_default() += 1,
            }
        }
    }
    eprintln!("swizzled device cases: {ran} served, refused by name: {refused:?}");
    assert!(served >= 100, "too few cases were served: {served}; refused {refused:?}");
    // What may be refused is only the bound the program's own address math does not decide (OOB_SELECT 3).
    for why in refused.keys() {
        assert!(matches!(*why, refusal::SWIZZLED_BOUNDS_UNDECIDED), "{why}");
    }
}

/// A V# in the linear layout is the same as it was: the kind word is 0, the access the linear address, the bound its extent.
#[test]
fn an_unswizzled_buffer_is_accessed_as_before() {
    let _g = crate::mem::test_state::DEVICE.lock();
    let Some(c) = device() else { return };
    for case in [
        SwzCase::new(16, 20, 0, false, false, 0).access(4, 0, 0, None),
        SwzCase::new(12, 32, 0, false, false, 0).access(2, 0, 4, Some(8)),
        SwzCase::new(8, 40, 0, false, false, 1).access(1, 0, 0, None),
    ] {
        assert_eq!(fmtbuf::swizzle_kind(&case.vsharp()), 0);
        for op in [SwzOp::Load, SwzOp::Store, SwzOp::Atomic] {
            if op == SwzOp::Atomic && case.dwords > 1 {
                continue;
            }
            run_swizzled(c, op, case).unwrap_or_else(|e| panic!("{case:?}: {e}"));
        }
    }
}

/// The swizzled cases of a formatted access: each element size, index strides, ADD_TID, a VGPR and an SGPR offset (a multiple of 4), the OOB
/// selects whose bound the stage needs no reach for (0, 1, 2). The model is `Case::positions`: the ISA's swizzled formula for each byte of the
/// element's offset space.
fn swizzled_format_cases() -> Vec<Case> {
    vec![
        Case::new(60, 16, 0, 0, 24).swizzled(0, false, 0),
        Case::new(75, 32, 0, 16, 20).swizzled(1, false, 0),
        Case::new(69, 16, 4, 0, 24).swizzled(2, true, 0),
        Case::new(72, 48, 0, 0, 40).swizzled(3, false, 1),
        Case::new(11, 8, 2, 0, 40).swizzled(0, false, 0),
        Case::new(5, 8, 3, 0, 40).swizzled(1, false, 2),
        Case::new(60, 16, 0, 0, 24).swizzled(0, false, 0).with_regs(8, Some(4)),
        Case::new(75, 32, 4, 8, 20).swizzled(1, true, 1).with_regs(0, Some(8)),
        // the lanes past NumRecords (index check)
        Case::new(60, 16, 0, 0, 12).swizzled(1, false, 0),
    ]
}

#[test]
fn a_swizzled_formatted_buffer_is_loaded_and_stored_at_the_swizzled_bytes() {
    let _g = crate::mem::test_state::DEVICE.lock();
    let Some(c) = device() else { return };
    let l = Limits::GUARANTEED;
    for case in swizzled_format_cases() {
        check_load(c, case, &l, &no_view, Some(refusal::SWIZZLED_ADDRESSING));
        check_store(c, case, &l, &no_view, Some(refusal::SWIZZLED_ADDRESSING));
    }
}

/// The live title's store (`fixlive7`): BUFFER_STORE_FORMAT_XYZW over a 32_32_UINT V# (format 62) whose DST_SEL is 0x02c (X, Y, 0, 0: the
/// ISA's identity for a two-component format, RDNA 2 ISA 8.1.4), stride 256. The store writes the format's two components and nothing
/// else, on the linear layout and on AMD's swizzled one (the live V# is one of them), by the raw route (a card with no view).
#[test]
fn a_formatted_store_of_the_isa_identity_writes_the_two_components() {
    let _g = crate::mem::test_state::DEVICE.lock();
    let Some(c) = device() else { return };
    let l = Limits::GUARANTEED;
    let xy00: u16 = 4 | 5 << 3;
    for case in [
        Case::new(62, 256, 0, 0, 16).with_dst_sel(xy00),
        Case::new(62, 256, 0, 0, 16).with_dst_sel(xy00).swizzled(0, false, 0),
        Case::new(62, 256, 0, 0, 16).with_dst_sel(xy00).swizzled(0, true, 0),
        Case::new(62, 256, 0, 0, 16).with_dst_sel(xy00).swizzled(0, false, 3),
        Case::new(62, 256, 8, 0, 16).with_dst_sel(4 | 5 << 3 | 1 << 6 | 1 << 9),
    ] {
        check_store(c, case, &l, &no_view, None);
    }
}

/// `fixlive7b`: the three DST_SEL shapes of a typed buffer store that `fixlive7` refused, by the raw route (a card with no view), on the linear
/// layout and on AMD's swizzled one: a component the format has selecting a constant (FL7-R1), a permutation of the format's own channels other
/// than the BGRA twin (FL7-R2), a selector for a component past the format (FL7-R3). The oracle is the one gather (`store_gather`); the bytes
/// around the element are as they were. The BGRA twin and the identity (must change nothing) are in the list.
#[test]
fn a_formatted_store_gathers_its_channels_by_the_v_sharps_dst_sel() {
    let _g = crate::mem::test_state::DEVICE.lock();
    let Some(c) = device() else { return };
    let l = Limits::GUARANTEED;
    let (r, g, b, a) = (4u16, 5u16, 6u16, 7u16);
    let word = |x: u16, y: u16, z: u16, w: u16| x | y << 3 | z << 6 | w << 9;
    let two = [
        word(r, g, 0, 0),            // the identity (X, Y, 0, 0)
        word(r, 0, 0, 0),            // R1: Y constant 0
        word(r, 1, 0, 0),            // R1: Y constant 1
        word(0, g, 0, 0),            // R1: X constant 0
        word(g, r, 0, 0),            // R2: swapped
        word(g, r, 0, 1),            // R2 with the constant 1 past the format
        word(r, g, r, a),            // past the format selecting channels: the identity
        word(b, g, 0, 0),            // R3: X takes the component B the format has no channel for
        word(a, 1, 0, 0),            // R3: X takes A, Y constant 1
        word(2, 3, 0, 0),            // 2 and 3 read as the constant 1
    ];
    let four = [
        word(r, g, b, a),            // the identity
        word(g, b, r, a),            // R2: a 3-cycle
        word(a, b, g, r),            // R2: reversed
        word(r, g, 0, 1),            // R1: Z constant 0, W constant 1
        word(r, 1, b, 0),            // R1: Y constant 1, W constant 0
        word(b, g, r, a),            // the BGRA twin on an 8-bit format, a permutation otherwise
    ];
    for (format, words) in [(62u16, &two[..]), (75, &four[..]), (56, &four[..])] {
        for &dst in words {
            for case in [
                Case::new(format, 64, 0, 0, 16).with_dst_sel(dst),
                Case::new(format, 64, 0, 0, 16).with_dst_sel(dst).swizzled(0, false, 0),
                Case::new(format, 64, 0, 0, 16).with_dst_sel(dst).swizzled(1, true, 0),
            ] {
                check_store(c, case, &l, &no_view, None);
            }
        }
    }
}

/// A vertex attribute of a swizzled V#, pulled by device address (`vtxin`: `SWIZZLED_ADDRESSING` is served by the raw route).
#[test]
fn a_vertex_attribute_of_a_swizzled_buffer_is_pulled_at_the_swizzled_bytes() {
    use rdna::translate::fmtplan::AttrFetch;
    let _g = crate::mem::test_state::DEVICE.lock();
    let Some(c) = device() else { return };
    let l = Limits::GUARANTEED;
    for case in swizzled_format_cases().into_iter().filter(|k| k.voff == 0 && k.soff.is_none()) {
        let v = case.vsharp();
        let a = AttrFetch { pc: 0, res: 0, location: 0, class: NumClass::Any, comps: 4, instance: false, base: None, offset: case.offset, own_format: None };
        let (layout, info) = fmtbuf::raw_attribute(&l, &v, &[&a], case.stride, case.range().unwrap(), case.base).unwrap_or_else(|e| panic!("format {} stride {}: {e}", case.id, case.stride));
        let bind_word = fmtbuf::bind_word_raw(None, info.swizzle, layout, false);
        let prog = program_in(false, &case, true);
        let data = Buf::new(4096);
        let bytes = pattern(4096, 0x7A3B_91C5 ^ u64::from(case.id) ^ u64::from(case.stride) << 8);
        data.write(&bytes);
        let plain = Buf::new(32 * 16);
        plain.write(&vec![0xEEu8; 32 * 16]);
        draw_vertices(c, &Run { prog: &prog, data: &data, base: case.base, len: case.range().unwrap(), plain: &plain, info: [info.bound, info.stride, info.count, info.index_scale], bind_word, soff: 0, kind: fmtbuf::swizzle_kind(&v) });
        let got = plain.read();
        for lane in 0..32u32 {
            let want = match case.positions(lane) {
                Some(ps) => decode(case.id, gather(&bytes, case.base as usize, &ps)),
                None => [0; 4],
            };
            let at = lane as usize * 16;
            let regs: Vec<u32> = (0..4).map(|k| u32::from_le_bytes(got[at + 4 * k..at + 4 * k + 4].try_into().unwrap())).collect();
            let unorm = format::gfx10(case.id).is_some_and(|f| f.num == Num::Unorm);
            for k in 0..4 {
                let same = regs[k] == want[k] || (unorm && (f32::from_bits(regs[k]) - f32::from_bits(want[k])).abs() <= 1e-6);
                assert!(same, "swizzled attribute: format {} stride {} offset {} {:?} vertex {lane} component {k}: {:?} against {:?}", case.id, case.stride, case.offset, case.swz, regs, want);
            }
        }
    }
}

// --- the attribute-count limit (round 10): attributes past the device's vertex input Locations are pulled by device address ---

/// The vertex stage of two attribute fetches of the one V# (the vertex id's elements at byte offsets `o0` and `o1`, v[8:11] and v[12:15]), with
/// no use of either value but a store into the plain buffer: the first at the vertex id, the second 32 elements on (a 512-byte offset). The fetches carry no class,
/// so each takes three Locations (`fmtplan::AttrFetch::span`): the first Locations 0 to 2, the second 3 to 5. `limit` is
/// `Spec::vertex_input_limit`.
fn program_two_attrs(o0: u32, o1: u32, limit: Option<u32>, bindless: bool) -> Result<Prog, String> {
    let mut words = Vec::new();
    words.extend(mubuf(op("buffer_load_format_xyzw"), 5, 8, 0, o0, false, 128));
    words.extend(mubuf(op("buffer_load_format_xyzw"), 5, 12, 0, o1, false, 128));
    words.extend(mubuf(op("buffer_store_dwordx4"), 5, 8, 4, 0, false, 128));
    // (The second store is 512 bytes on: the plain buffer's 16-byte records, element `id + 32`.)
    words.extend(mubuf(op("buffer_store_dwordx4"), 5, 12, 4, 512, false, 128));
    words.push(0xBF81_0000);
    let code = rdna::decode_program(&words).expect("program decodes");
    let plan = analysis::analyze(&code, 10, 0);
    let fmt = plan.resources.iter().position(|r| r.formatted).expect("a formatted resource");
    let plain = plan.resources.iter().position(|r| r.kind == ResKind::Buffer && !r.formatted).expect("a plain buffer");
    let fp = rdna::translate::fmtplan::format_plan(&code, &plan, true).expect("a format plan");
    assert_eq!((fp.attrs.len(), fp.texels.len()), (2, 0), "{fp:?}");
    assert_eq!(fp.attrs.iter().map(|a| (a.location, a.span())).collect::<Vec<_>>(), vec![(0, 3), (3, 3)]);
    let resources = plan
        .resources
        .iter()
        .map(|r| match r.kind {
            ResKind::Buffer if r.formatted => ResSpec::Buffer { format: tr::FORMAT_NATIVE, dst_sel: 0xFAC },
            _ => ResSpec::Buffer { format: 0, dst_sel: 0 },
        })
        .collect();
    let mut spec = base_spec(true, resources);
    spec.vertex_input_limit = limit;
    if !bindless {
        (spec.bindless, spec.addresses) = (false, false);
    }
    let out = tr::translate(&code, &plan, &spec)?;
    assert!(out.warnings.is_empty(), "{:?}", out.warnings);
    Ok(Prog { spirv: out.spirv, plan, fmt, plain })
}

/// A vertex stage with more attributes than the device's vertex input Locations (the test limit 3: the second fetch takes Locations 3 to 5):
/// the second has no input variable in the translation and both are read by device address (the one resource is raw), each vertex's registers
/// the CPU's bytes at `stride * id + offset`, for each fetch. And: a limit the attributes all fit is the same translation as none (the
/// stage as it was); a stage with no address block and bind block is refused by name.
#[test]
fn a_vertex_stage_with_more_attributes_than_the_device_takes_is_pulled_by_address() {
    use rdna::translate::fmtplan::AttrFetch;
    let _g = crate::mem::test_state::DEVICE.lock();
    // (No device needed: the translation alone.)
    let same = (program_two_attrs(0, 4, None, true).unwrap().spirv, program_two_attrs(0, 4, Some(6), true).unwrap().spirv);
    assert!(same.0 == same.1, "a limit every attribute fits changes the translation");
    let narrowed = program_two_attrs(0, 4, Some(3), true).unwrap().spirv;
    assert!(narrowed != same.0, "the translation does not take the input variables out");
    assert_eq!(program_two_attrs(0, 4, Some(3), false).err().as_deref(), Some("vertex_input_over_limit"));
    let Some(c) = device() else { return };
    let l = Limits::GUARANTEED;
    let cases = [Case::new(56, 24, 0, 0, 20), Case::new(60, 40, 2, 4, 16), Case::new(22, 12, 1, 0, 20)];
    let mut failed = Vec::new();
    // (The limit 6 is the stage as it was: both attributes keep their input variables.)
    for limit in [Some(3), Some(6)] {
        for case in cases {
            if let Err(why) = two_attrs_against_cpu(c, &l, case, limit) {
                failed.push(format!("limit {limit:?}: {why}"));
            }
        }
    }
    assert!(failed.is_empty(), "{failed:#?}");
}

fn two_attrs_against_cpu(c: &gvk::Ctx, l: &Limits, case: Case, limit: Option<u32>) -> Result<(), String> {
    use rdna::translate::fmtplan::AttrFetch;
    {
        let (o0, o1) = (case.offset, case.offset + 4);
        let v = case.vsharp();
        let a = |location: u32, offset: u32| AttrFetch { pc: 0, res: 0, location, class: NumClass::Any, comps: 4, instance: false, base: None, offset, own_format: None };
        let (a0, a1) = (a(0, o0), a(3, o1));
        let (layout, info) = fmtbuf::raw_attribute(l, &v, &[&a0, &a1], case.stride, case.range().unwrap(), case.base).unwrap_or_else(|e| panic!("format {} stride {}: {e}", case.id, case.stride));
        let bind_word = fmtbuf::bind_word_raw(None, info.swizzle, layout, false);
        let prog = program_two_attrs(o0, o1, limit, true).unwrap();
        let data = Buf::new(4096);
        let bytes = pattern(4096, 0x3C1D_E5A7 ^ u64::from(case.id) ^ u64::from(case.stride) << 8);
        data.write(&bytes);
        let plain = Buf::new(64 * 16);
        plain.write(&vec![0xEEu8; 64 * 16]);
        draw_vertices(c, &Run { prog: &prog, data: &data, base: case.base, len: case.range().unwrap(), plain: &plain, info: [info.bound, info.stride, info.count, info.index_scale], bind_word, soff: 0, kind: fmtbuf::swizzle_kind(&v) });
        let got = plain.read();
        for (k_attr, offset) in [o0, o1].into_iter().enumerate() {
            let here = Case { offset, ..case };
            for lane in 0..32u32 {
                let want = match here.positions(lane) {
                    Some(ps) => decode(case.id, gather(&bytes, case.base as usize, &ps)),
                    None => [0; 4],
                };
                let at = (k_attr * 32 + lane as usize) * 16;
                let regs: Vec<u32> = (0..4).map(|k| u32::from_le_bytes(got[at + 4 * k..at + 4 * k + 4].try_into().unwrap())).collect();
                let unorm = format::gfx10(case.id).is_some_and(|f| f.num == Num::Unorm);
                for k in 0..4 {
                    let same = regs[k] == want[k] || (unorm && (f32::from_bits(regs[k]) - f32::from_bits(want[k])).abs() <= 1e-6);
                    if !same {
                        return Err(format!("attribute {k_attr}: format {} stride {} offset {offset} base {} vertex {lane} component {k}: {:?} against {:?}; plain dwords at 0, 32, 33: {:?} {:?} {:?}", case.id, case.stride, case.base, regs, want, &got[0..16], &got[32 * 16..32 * 16 + 16], &got[33 * 16..33 * 16 + 16]));
                    }
                }
            }
        }
    }
    Ok(())
}

// --- the written-bit marks of a swizzled store (`rdna::translate::mem::mark_dwords`: one counted loop per store) ---
//
// RDNA 2 ISA 8.1.5 (swizzled buffer addressing) names the byte each dword of an access is stored at; the map of written bits
// (`Spec::write_marks`) has one bit per dword of the binding's range, so the bits a store sets are the dwords at those bytes (`SwzCase::byte`),
// whatever form the translation marks them in. The test runs the translated store on the card in both forms (the loop, and in a test build the
// one body per dword of before) and compares each map with the one the formula names, and the two maps with each other.

/// A zeroed buffer's `words` u32 words as bits.
fn map_words(b: &Buf, words: usize) -> Vec<u32> {
    b.read()[..words * 4].chunks(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect()
}

/// One dispatch of 32 lanes of the marked store program of `case` (the per-program descriptor set: the SGPR data and the written-bit map; no
/// bindless table), over `data` at `BASE`: returns the map's first `MAP_WORDS` words and the data buffer's bytes after the run.
fn run_marked(c: &gvk::Ctx, case: SwzCase, unrolled: bool) -> Result<(Vec<u32>, Vec<u8>, u64), &'static str> {
    const BASE: u64 = 16;
    const MAP_WORDS: usize = 64;
    rdna::translate::set_swz_marks_unrolled(unrolled);
    let (prog, bindings) = swz_program_with(SwzOp::Store, &case, &|s| {
        s.bindless = false;
        s.write_marks = true;
        // (The page list lies past the first gigabyte of the map: the touch of pages is left out, the bits are what this test reads.)
        s.marks_untouched = true;
    });
    rdna::translate::set_swz_marks_unrolled(false);
    let v = case.vsharp();
    let reach = fmtbuf::SwzUse::of(&prog.plan.resources[prog.fmt]).reach;
    let data_len = 8192usize;
    let range = if fmtbuf::swizzled(&v) {
        match fmtbuf::swizzled_bytes(&v, reach, 32)? {
            Some(n) => n,
            None => data_len as u64 - BASE,
        }
    } else {
        v.extent()
    };
    assert!(range + BASE <= data_len as u64, "{case:?}: the bound {range} is more than the test buffer holds");
    let data = Buf::new(data_len);
    data.write(&pattern(data_len, 0x51D3_77A1 ^ u64::from(case.stride) << 8 ^ u64::from(case.is_code)));
    let plain = Buf::new(32 * 16);
    let lanes: Vec<u8> = (0..32u32).flat_map(|l| [l * 4 + 1, l * 4 + 2, l * 4 + 3, l * 4 + 4]).flat_map(|w| w.to_le_bytes()).collect();
    plain.write(&lanes);
    let map = Buf::new(MAP_WORDS * 4);
    let plan = &prog.plan;
    let dwords = tr::sgpr_data_dwords(plan) as usize + 64;
    let mut d = vec![0u32; dwords];
    d[8] = case.soff.unwrap_or(0);
    let zero = Buf::new(4096);
    let ri = |res: usize| (tr::res_info_offset(plan) + tr::RES_INFO_DWORDS * res as u32) as usize;
    d[ri(prog.fmt)..ri(prog.fmt) + 4].copy_from_slice(&[0, case.stride, range as u32, v.index_limit()]);
    d[ri(prog.plain)..ri(prog.plain) + 4].copy_from_slice(&[0, 16, 0, u32::MAX]);
    let ai = tr::addr_info_offset(plan) as usize;
    d[ai] = zero.addr as u32;
    d[ai + 1] = (zero.addr >> 32) as u32;
    let entry = |res: usize| ai + tr::ADDR_HEADER_DWORDS as usize + tr::ADDR_INFO_DWORDS as usize * res;
    let (fa, pa) = (data.addr + BASE, plain.addr);
    // (Dword 3 of an entry: the resource's first map word, 0 here; u32::MAX would be a binding that is not marked.)
    d[entry(prog.fmt)..entry(prog.fmt) + 5].copy_from_slice(&[fa as u32, (fa >> 32) as u32, range as u32, 0, fmtbuf::swizzle_kind(&v)]);
    d[entry(prog.plain)..entry(prog.plain) + 5].copy_from_slice(&[pa as u32, (pa >> 32) as u32, plain.size as u32, u32::MAX, 0]);
    let sgpr = Buf::new(dwords * 4);
    sgpr.write(&d.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>());
    // The ring the translation may report holes in (zeroed: no lane of the program names one) and its push constants.
    let ring = Buf::new(1 << 16);
    let mut push = [0u8; 64];
    push[16..24].copy_from_slice(&ring.addr.to_le_bytes());
    // (A buffer read through its device address has no descriptor: `BindingKind::Address`.)
    let slots: Vec<(u32, vk::Buffer)> = bindings
        .iter()
        .filter(|b| !matches!(b.kind, tr::BindingKind::Address(_)))
        .map(|b| match b.kind {
            tr::BindingKind::SgprData => (b.binding, sgpr.buf),
            tr::BindingKind::Marks => (b.binding, map.buf),
            ref other => panic!("a binding the test does not serve: {other:?}"),
        })
        .collect();
    unsafe {
        let module = c.device.work_shader_module(&vk::ShaderModuleCreateInfo::default().code(&prog.spirv), None, Site::Test).expect("shader module");
        let dsl: Vec<vk::DescriptorSetLayoutBinding> = slots
            .iter()
            .map(|(b, _)| vk::DescriptorSetLayoutBinding::default().binding(*b).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE))
            .collect();
        let set_layout = c.device.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&dsl), None).expect("set layout");
        let sizes = [vk::DescriptorPoolSize::default().ty(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(slots.len() as u32)];
        let dpool = c.device.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(&sizes), None).expect("descriptor pool");
        let layouts = [set_layout];
        let set = c.device.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(dpool).set_layouts(&layouts)).expect("set")[0];
        let infos: Vec<[vk::DescriptorBufferInfo; 1]> = slots.iter().map(|(_, b)| [vk::DescriptorBufferInfo::default().buffer(*b).range(vk::WHOLE_SIZE)]).collect();
        let writes: Vec<vk::WriteDescriptorSet> = slots
            .iter()
            .zip(&infos)
            .map(|((b, _), i)| vk::WriteDescriptorSet::default().dst_set(set).dst_binding(*b).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(i))
            .collect();
        c.device.update_descriptor_sets(&writes, &[]);
        let push_range = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).offset(0).size(64)];
        let layout = c.device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts).push_constant_ranges(&push_range), None).expect("pipeline layout");
        let mut sg = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default().required_subgroup_size(32);
        let mut stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
        if c.wants_subgroup32(vk::ShaderStageFlags::COMPUTE) {
            stage = stage.push_next(&mut sg);
        }
        let info = vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout);
        let pipe = c.device.work_compute_pipelines(vk::PipelineCache::null(), &[info], None, Site::Test).map_err(|(_, e)| e).expect("compute pipeline")[0];
        let pool = c.device.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(c.queue_family), None).expect("pool");
        let cb = c.device.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1)).expect("cb")[0];
        c.device.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).expect("begin");
        c.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe);
        c.device.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, layout, 0, &[set], &[]);
        c.device.cmd_push_constants(cb, layout, vk::ShaderStageFlags::COMPUTE, 0, &push);
        c.device.cmd_dispatch(cb, 1, 1, 1);
        let barrier = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::SHADER_WRITE).dst_access_mask(vk::AccessFlags::HOST_READ);
        c.device.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::HOST, vk::DependencyFlags::empty(), &[barrier], &[], &[]);
        c.device.end_command_buffer(cb).expect("end");
        let cbs = [cb];
        let queue = c.queue.lock();
        c.device.queue_submit(*queue, &[vk::SubmitInfo::default().command_buffers(&cbs)], vk::Fence::null()).expect("submit");
        c.device.queue_wait_idle(*queue).expect("wait");
        drop(queue);
        c.device.destroy_command_pool(pool, None);
        c.device.destroy_pipeline(pipe, None);
        c.device.destroy_pipeline_layout(layout, None);
        c.device.destroy_descriptor_pool(dpool, None);
        c.device.destroy_descriptor_set_layout(set_layout, None);
        c.device.destroy_shader_module(module, None);
    }
    Ok((map_words(&map, MAP_WORDS), data.read(), range))
}

/// The map the ISA's formula names for a store of `case`: bit `byte / 4` of the binding for every dword a lane stores inside the bound.
fn marks_expected(case: &SwzCase, range: u64) -> Vec<u32> {
    let mut map = vec![0u32; 64];
    for lane in 0..32u32 {
        for j in 0..case.dwords {
            let Some(p) = case.byte(lane, j).filter(|p| *p + 4 <= range) else { continue };
            let bit = (p / 4) as usize;
            map[bit / 32] |= 1 << (bit % 32);
        }
    }
    map
}

/// The marks a swizzled store sets: the loop form and the one body per dword of before set the same bits, the bits the ISA's swizzled formula
/// names (RDNA 2 ISA 8.1.5), for each index stride, 2, 3 and 4 dwords, ADD_TID, an SGPR and a constant offset, lanes past NumRecords, and a linear
/// V# (the plain lane's body). Run on the lane's cycle (`--ignored`), the device holds the machine.
#[test]
#[ignore = "device test: runs the translated store on the card"]
fn the_marks_of_a_swizzled_store_are_the_same_in_the_counted_loop_as_in_one_body_per_dword() {
    let _g = crate::mem::test_state::DEVICE.lock();
    if let Err(e) = gvk::init() {
        eprintln!("swizzled marks device test skipped: no Vulkan device ({e})");
        return;
    }
    let c = gvk::ctx();
    let mut cases = Vec::new();
    for is_code in 0..4 {
        for dwords in [2, 3, 4] {
            cases.push(SwzCase::new(16, 64, is_code, true, false, 1).access(dwords, 0, 0, None));
        }
        cases.push(SwzCase::new(16, 64, is_code, true, true, 1).access(4, 0, 0, None));
        cases.push(SwzCase::new(48, 64, is_code, true, false, 0).access(3, 0, 8, Some(64)));
        cases.push(SwzCase::new(16, 24, is_code, true, false, 1).access(4, 0, 0, None));
    }
    cases.push(SwzCase::new(16, 20, 0, false, false, 0).access(4, 0, 0, None));
    cases.push(SwzCase::new(16, 20, 0, false, false, 0).access(2, 0, 0, None));
    let (mut ran, mut bits) = (0, 0u32);
    for case in cases {
        let (looped, range) = match run_marked(c, case, false) {
            Ok((m, d, r)) => ((m, d), r),
            Err(why) => {
                eprintln!("{case:?}: refused by name: {why}");
                continue;
            }
        };
        let (copies, _) = (run_marked(c, case, true).map(|(m, d, _)| (m, d)).expect("the same case is served in both forms"), 0);
        let want = marks_expected(&case, range);
        assert_eq!(looped.0, want, "{case:?}: the loop form's map is the ISA formula's");
        assert_eq!(copies.0, want, "{case:?}: the form before's map is the ISA formula's");
        assert_eq!(looped.0, copies.0, "{case:?}: the two forms' maps are bit for bit the same");
        assert_eq!(looped.1, copies.1, "{case:?}: the two forms store the same bytes");
        bits += want.iter().map(|w| w.count_ones()).sum::<u32>();
        ran += 1;
    }
    eprintln!("swizzled marks device cases: {ran} run in both forms, {bits} bits set in all");
    assert!(ran >= 20 && bits > 0, "too few cases ran: {ran}");
}

/// covdesc2t5 (COVDESC-0003e, 0003g at device level): a draw of an unbound T# that is stored beside a load binds element 0 of the bindless array, the table's null descriptor (VK_EXT_robustness2
/// `nullDescriptor`: "Accesses to null descriptors have well-defined behavior"; a load gives zero, a store writes nothing). The vertex stage of one real draw (32 points, rasterizer discard) stores
/// 7s through the resource and loads it back (RDNA2 ISA 8.1.4: an unbound resource returns 0,0,0,0 and drops writes): every lane's loaded value is 0,0,0,0 in an output buffer the test
/// filled with 0xAB, and the validation layer reports nothing for the whole draw. (The vertex stage stands for the draw: the descriptor set, the arrays, the push block and the null element are
/// the pixel stage's.) Run alone with the layer: `VK_ADD_LAYER_PATH=<folder of VkLayer_khronos_validation.json> DS_VK_VALIDATION=1 cargo test -p dsport covdesc2t5_a_draw_reads -- --ignored`.
/// A machine without the layer, the device or the feature fails (it never passes empty).
#[test]
#[ignore = "device test: needs the validation layer (VK_ADD_LAYER_PATH, DS_VK_VALIDATION=1) and a device with robustness2 nullDescriptor; run alone with --ignored"]
fn covdesc2t5_a_draw_reads_zeros_from_and_writes_nothing_to_a_null_image_descriptor_under_the_validation_layer() {
    use std::sync::atomic::Ordering;
    let _g = crate::mem::test_state::DEVICE.lock();
    if std::env::var_os("DS_VK_VALIDATION").is_none() {
        // SAFETY: set before the first Vulkan call of this test process (the test is run alone) and before any thread reads it.
        unsafe { std::env::set_var("DS_VK_VALIDATION", "1") };
    }
    gvk::init().expect("a Vulkan device");
    assert!(gvk::VALIDATION_ON.load(Ordering::Relaxed), "the Khronos validation layer is not loaded: set VK_ADD_LAYER_PATH to the folder of VkLayer_khronos_validation.json");
    assert!(gvk::null_descriptor(), "this device does not offer robustness2 nullDescriptor: nothing to run");
    bindless::table().expect("the bindless table");
    let c = gvk::ctx();
    let mop = |t: &[(u16, &str)], n: &str| t.iter().find(|(_, x)| x.split('/').next() == Some(n)).unwrap_or_else(|| panic!("no op {n}")).0 as u32;
    let mimg = |name: &str, vdata: u32| [(0x3C << 26) | (mop(rdna::tables::MIMG, name) << 18) | (0xF << 8) | (1 << 3), vdata << 8];
    let mut words = Vec::new();
    // v8..v11 = 7 (v_mov_b32 with the inline constant 7), image_store them, image_load v[12:15], store those to the output buffer at the vertex id (v5).
    for v in 8..12u32 {
        words.push(0x7E00_0000 | v << 17 | 1 << 9 | (128 + 7));
    }
    words.extend(mimg("image_store", 8));
    words.extend(mimg("image_load", 12));
    words.extend(mubuf(op("buffer_store_dwordx4"), 5, 12, 8, 0, false, 128));
    words.push(0xBF81_0000);
    let code = rdna::decode_program(&words).expect("program decodes");
    let plan = analysis::analyze(&code, 12, 0);
    let image = plan.resources.iter().position(|r| r.kind == ResKind::Image).expect("an image resource");
    let out = plan.resources.iter().position(|r| r.kind == ResKind::Buffer).expect("the output buffer");
    assert!(plan.resources[image].written && plan.resources[image].read, "a store beside a load of one resource");
    let resources = plan.resources.iter().map(|r| match r.kind {
        ResKind::Image => ResSpec::Image { dim: tr::ImageDim::D2, class: NumClass::Float, depth: false },
        _ => ResSpec::Buffer { format: 0, dst_sel: 0 },
    }).collect();
    let spec = Spec { user_sgprs: 12, ..base_spec(true, resources) };
    let translated = tr::translate(&code, &plan, &spec).expect("the program translates");
    assert!(translated.warnings.is_empty(), "{:?}", translated.warnings);
    let prog = Prog { spirv: translated.spirv, plan, fmt: image, plain: out };
    let plain = Buf::new(32 * 16);
    plain.write(&[0xAB; 32 * 16]);
    let data = Buf::new(4096);
    let before = gvk::VALIDATION_ERRORS.load(Ordering::Relaxed);
    // The bind row of the image is 0: element 0 of the array, the null descriptor (`bindless_index` of `Bound::Null`).
    draw_vertices(c, &Run { prog: &prog, data: &data, base: 0, len: 0, plain: &plain, info: [0; 4], bind_word: 0, soff: 0, kind: 0 });
    assert_eq!(gvk::VALIDATION_ERRORS.load(Ordering::Relaxed), before, "the draw through a null image descriptor: the validation layer reported an error");
    let got = plain.read();
    assert!(got.iter().all(|b| *b == 0), "every lane read 0,0,0,0 though 7s were stored through the same resource: {:?}", &got[..16]);
    assert!(data.read().iter().all(|b| *b == 0), "the draw wrote no other memory");
}
