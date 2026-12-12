//! Buffer atomics on a window of the game's memory imported in place (piece ex3livewindow, live-window-atomics).
//!
//! A live buffer is a window of the game's memory imported with VK_EXT_external_memory_host (`Ctx::import_host_coherent`,
//! `VkImportMemoryHostPointerInfoEXT`: importing "shares ownership of the memory between the host and the Vulkan implementation"). A shader's
//! 32-bit buffer atomic (RDNA 2 ISA 12.14, Table 99, `BUFFER_ATOMIC_*`: `tmp = MEM[ADDR]; MEM[ADDR] op= DATA; RETURN_DATA = tmp`, GLC 1
//! returns the previous value, ISA 8.1.10) runs on it in place, as on any storage buffer: SPIR-V `OpAtomic*` at Device scope, which the
//! translator test `crates/rdna/tests/buffer_atomic_scope.rs` pins. Vulkan's memory model (appendix, scopes): "the scope determines which
//! other agents it is atomic with respect to"; Device scope is the whole dispatch, so the atomics of 32 work-groups on one dword are atomic
//! against each other.
//!
//! The device tests dispatch 32 work-groups of 32 lanes (1024 invocations) of the translator's own program over the window and check the
//! dword the CPU reads back from the same memory (a barrier to the HOST stage makes the writes available; the type is host-coherent, so
//! no invalidate is needed, Vulkan 1.3 "Host Write Ordering Guarantees"). The same program runs over an ordinary host buffer: the result
//! must be the same (the must-change-nothing case). A device that offers no host-coherent type for the window refuses it by the name
//! `import_not_coherent` (`Ctx::import_host_coherent`), and the atomics are then not run on a window. The choice of the type is the pure rule
//! `vk::import_type::import_memory_type` over the reported memory types and the import bits (piece fuex3window); a refusal on the device
//! is accepted only when that rule, given the device's own report, also refuses (a refusal where the device lists a host-coherent import
//! type FAILS the test, it does not pass it), and the rule is tested over made-up reports.
//! No device id, vendor or driver is read. A machine with no Vulkan device skips the device tests (they print why).
//!
//! Cost of the rule: nothing per draw or dispatch (the Device scope is a constant of the translated module, the refusal an existing branch
//! of the window import).

use super::bindless;
use super::live::name;
use crate::gpu::vk as gvk;
use crate::gpu::vk::import_type::{import_memory_type, ImportTypeRefusal, IMPORT_NOT_COHERENT};
use ash::vk;
use rdna::analysis::{self, ResKind};
use rdna::translate::{self as tr, MrtSpec, ResSpec, Spec, Stage};

/// Work-groups and lanes of the dispatch: 32 x 32 = 1024 invocations over 32 work-groups.
const GROUPS: u32 = 32;
const LANES: u32 = 32;
const N: u32 = GROUPS * LANES;

/// Byte offsets in the atomic buffer. The 32-bit dwords of the operations, then the table of slots (`SLOTS`).
const COUNTER: u32 = 0;
const SLOTS: u32 = 64;
/// The buffer's size: the slots after the operation dwords, rounded up to the import alignment by the caller.
const USED: usize = SLOTS as usize + 4 * N as usize;

fn mubuf_op(n: &str) -> u32 {
    rdna::tables::MUBUF.iter().find(|(_, x)| x.split('/').next() == Some(n)).unwrap_or_else(|| panic!("no op {n}")).0 as u32
}

/// `buffer_<op>` on resource s[0:3] with data v4 (and v5 for a compare-swap): the address is the constant `offset` alone, or
/// `offset + v<vaddr>` with `vaddr` (OFFEN); GLC as asked.
fn mubuf(op: &str, vdata: u32, vaddr: Option<u32>, offset: u32, glc: bool) -> [u32; 2] {
    let w0 = (0x38 << 26) | (mubuf_op(op) << 18) | u32::from(glc) << 14 | u32::from(vaddr.is_some()) << 12 | offset;
    [w0, vaddr.unwrap_or(0) | vdata << 8 | 128 << 24]
}

/// v_mov_b32 v<d>, <inline constant c> (VOP1 op 1; 128 + c is the inline integer c, 0..=64).
fn v_mov(d: u32, c: u32) -> u32 {
    0x7E00_0000 | d << 17 | 1 << 9 | (128 + c)
}

/// v_lshlrev_b32 v<d>, <inline constant c>, v<s> (VOP2 op 0x1a).
fn v_shl(d: u32, c: u32, s: u32) -> u32 {
    (0x1A << 25) | d << 17 | s << 9 | (128 + c)
}

/// The `Spec` of a compute program of 32 lanes with every resource a plain buffer, by device address (bindless).
fn spec(resources: Vec<ResSpec>) -> Spec {
    Spec {
        stage: Stage::Compute,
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
        cs_local_size: [LANES, 1, 1],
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
        tests_declare: rdna::translate::TestsDeclare::Nothing,
        pops_interlock: false,
        smask_dropped: false,
        mrtz_alpha_color0: false,
        post_depth_coverage: false,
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
        ps_words: rdna::translate::PsWords::default(),
        vs_out: None,
        ps_out: rdna::translate::psout::PsOut::default(),
        pa_form: Default::default(),
        alpha_fold: None,
    }
}

struct Prog {
    spirv: Vec<u32>,
    plan: analysis::Plan,
}

fn program(words: &[u32]) -> Prog {
    let code = rdna::decode_program(words).expect("program decodes");
    let plan = analysis::analyze(&code, 10, 0);
    assert_eq!(plan.resources.len(), 1, "one buffer: {:?}", plan.resources);
    assert!(plan.resources[0].kind == ResKind::Buffer && plan.resources[0].atomic && plan.resources[0].written, "{:?}", plan.resources[0]);
    let resources = plan.resources.iter().map(|_| ResSpec::Buffer { format: 0, dst_sel: 0 }).collect();
    let out = tr::translate(&code, &plan, &spec(resources)).expect("the program translates");
    assert!(out.warnings.is_empty(), "{:?}", out.warnings);
    Prog { spirv: out.spirv, plan }
}

/// Every invocation: takes a ticket (`add` 1, returns the old value, so the tickets are 0..N-1 exactly when the adds are atomic across the
/// work-groups), folds the ticket into the other dwords by every mapped 32-bit operation without a compare, and marks its ticket's slot.
///
/// Dwords (initial value, result by RDNA 2 ISA Table 99 `BUFFER_ATOMIC_*`, ticket t = 0..1023):
/// +0 add 1 (0, 1024); +4 umax t (0, 1023); +8 umin t (0xFFFFFFFF, 0); +12 or t (0, 1023); +16 xor t (0, 0: the xor of 0..1023);
/// +20 sub t (0, -sum(t) = -523776); +24 smin t (0x7FFFFFFF, 0); +28 smax t (0x80000000, 1023); +32 and (t | 0xFFFFFC00) (0xFFFFFFFF,
/// 0xFFFFFC00); +64+4t store 1 (0).
fn ticket_program() -> Prog {
    let mut w = vec![v_mov(4, 1)];
    w.extend(mubuf("buffer_atomic_add", 4, None, COUNTER, true));
    for (op, off) in [("umax", 4), ("umin", 8), ("or", 12), ("xor", 16), ("sub", 20), ("smin", 24), ("smax", 28)] {
        w.extend(mubuf(&format!("buffer_atomic_{op}"), 4, None, off, false));
    }
    // v6 = t | 0xFFFFFC00: v_or_b32 v6, literal, v4 (VOP2 op 0x1c, src0 = 255: a literal dword follows)
    w.extend([(0x1C << 25) | 6 << 17 | 4 << 9 | 255, 0xFFFF_FC00]);
    w.extend(mubuf("buffer_atomic_and", 6, None, 32, false));
    w.push(v_mov(5, 1));
    w.push(v_shl(4, 2, 4));
    w.extend(mubuf("buffer_store_dword", 5, Some(4), SLOTS, false));
    w.push(0xBF81_0000);
    program(&w)
}

/// Every invocation tries a compare-swap of 1 over a dword that holds 0 (`MEM = (tmp == cmp) ? src : tmp`, src = v4, cmp = v5): exactly
/// one wins and gets the old 0, the other 1023 get 1 back, so the dword ends 1 and the sum of the returned values, added atomically at
/// +4, is 1023. A second compare-swap at +8 swaps in 9 where the dword is 7: it ends 9 whatever the order.
fn cmpswap_program() -> Prog {
    let mut w = vec![v_mov(4, 1), v_mov(5, 0)];
    w.extend(mubuf("buffer_atomic_cmpswap", 4, None, 0, true));
    w.extend(mubuf("buffer_atomic_add", 4, None, 4, false));
    w.extend([v_mov(4, 9), v_mov(5, 7)]);
    w.extend(mubuf("buffer_atomic_cmpswap", 4, None, 8, false));
    w.push(0xBF81_0000);
    program(&w)
}

/// A buffer the shader's atomics run on: a window imported in place, or an ordinary host-visible buffer. Memory the CPU reads back.
struct Target {
    ptr: *mut u8,
    size: usize,
    addr: u64,
    kind: Kind,
}

enum Kind {
    Window { buf: vk::Buffer, mem: vk::DeviceMemory, layout: std::alloc::Layout },
    Plain { buf: vk::Buffer, mem: vk::DeviceMemory },
}

impl Target {
    fn dword(&self, off: usize) -> u32 {
        assert!(off + 4 <= self.size);
        unsafe { (self.ptr.add(off) as *const u32).read_volatile() }
    }

    fn set(&self, off: usize, v: u32) {
        assert!(off + 4 <= self.size);
        unsafe { (self.ptr.add(off) as *mut u32).write_volatile(v) };
    }

    fn reset(&self, init: &[(usize, u32)]) {
        unsafe { std::ptr::write_bytes(self.ptr, 0, self.size) };
        for &(o, v) in init {
            self.set(o, v);
        }
    }
}

impl Drop for Target {
    fn drop(&mut self) {
        let c = gvk::ctx();
        unsafe {
            match &self.kind {
                Kind::Window { buf, mem, layout } => {
                    c.device.destroy_buffer(*buf, None);
                    c.device.free_memory(*mem, None);
                    std::alloc::dealloc(self.ptr, *layout);
                }
                Kind::Plain { buf, mem } => {
                    c.device.unmap_memory(*mem);
                    c.device.destroy_buffer(*buf, None);
                    c.device.free_memory(*mem, None);
                }
            }
        }
    }
}

/// The device, or why not.
fn device() -> Option<&'static gvk::Ctx> {
    if let Err(e) = gvk::init() {
        eprintln!("live window device test skipped: no Vulkan device ({e})");
        return None;
    }
    if let Err(e) = bindless::table().map(|_| ()) {
        eprintln!("live window device test skipped: no bindless table ({e})");
        return None;
    }
    Some(gvk::ctx())
}

/// The import alignment the device reports (`minImportedHostPointerAlignment`, at least a page, as the engine's `VkWindows` takes it).
fn import_align(c: &gvk::Ctx) -> usize {
    let mut host = vk::PhysicalDeviceExternalMemoryHostPropertiesEXT::default();
    let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut host);
    unsafe { c.instance.get_physical_device_properties2(c.pdev, &mut p2) };
    (host.min_imported_host_pointer_alignment as usize).max(4096)
}

enum Window {
    Ok(Target),
    /// The device's own refusal, by name, with the import bits the device gave for the window (None when it gave none), and the test's stop.
    Refused(String, Option<u32>),
}

/// A refusal of the window is accepted only where the device offers no coherent import type: without VK_EXT_external_memory_host, or
/// where the rule over the device's own report and the window's import bits refuses too. Where the device lists a host-visible,
/// host-coherent import type and the window was refused, the import was not used: that fails.
fn assert_refusal_is_the_devices(c: &gvk::Ctx, e: &str, bits: Option<u32>) {
    if c.ext_host.is_none() {
        assert!(e.contains("not available"), "no host import on the device, yet the refusal is: {e}");
        return;
    }
    let bits = bits.unwrap_or_else(|| panic!("the device has the host import, the window was refused ({e}) and no import bits could be read"));
    match import_memory_type(&c.mem_props, bits, true) {
        Ok(ty) => panic!("the device lists a host-coherent import type {ty} (bits {bits:#x}) and the window was refused: {e}"),
        Err(r) => {
            assert_eq!(r, ImportTypeRefusal::NotCoherent);
            assert_eq!(e, IMPORT_NOT_COHERENT, "the refusal's name where no coherent import type exists");
        }
    }
}

/// A window: host memory of the game's kind (aligned and sized to the import alignment) imported by the engine's own call.
fn window(c: &gvk::Ctx) -> Window {
    let align = import_align(c);
    let size = USED.next_multiple_of(align);
    let layout = std::alloc::Layout::from_size_align(size, align).expect("layout");
    let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
    assert!(!ptr.is_null());
    let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST;
    let bits = c.import_memory_bits(ptr as u64, size as u64, usage).ok();
    match c.import_host_coherent(ptr as u64, size as u64, usage) {
        Ok((buf, mem, addr)) => {
            assert_ne!(addr, 0, "the engine's address mode needs a device address for the window");
            Window::Ok(Target { ptr, size, addr, kind: Kind::Window { buf, mem, layout } })
        }
        Err(e) => {
            unsafe { std::alloc::dealloc(ptr, layout) };
            Window::Refused(e, bits)
        }
    }
}

fn plain(c: &gvk::Ctx) -> Target {
    let size = USED.next_multiple_of(4096);
    let (buf, mem, ptr) = c.host_buffer(size as u64, vk::BufferUsageFlags::STORAGE_BUFFER).expect("host buffer");
    Target { ptr, size, addr: c.buffer_address(buf), kind: Kind::Plain { buf, mem } }
}

/// Runs the program once: `GROUPS` work-groups of `LANES` lanes, the target as the program's one buffer, and waits for the queue.
fn dispatch(c: &gvk::Ctx, prog: &Prog, t: &Target) {
    let plan = &prog.plan;
    // The SGPR data the way `compute.rs` writes it: the resource's info words (bias, stride, 0, index limit), the address block (a zero
    // page the translation may name, then the resource's address, its range, the index limit and the layout kind).
    let dwords = tr::sgpr_data_dwords_bindless(plan) as usize + 64;
    let mut d = vec![0u32; dwords];
    let ri = tr::res_info_offset(plan) as usize;
    d[ri..ri + 4].copy_from_slice(&[0, 4, 0, u32::MAX]);
    let zero = Raw::new(c, 4096);
    let ai = tr::addr_info_offset(plan) as usize;
    d[ai] = zero.addr as u32;
    d[ai + 1] = (zero.addr >> 32) as u32;
    let entry = ai + tr::ADDR_HEADER_DWORDS as usize;
    d[entry..entry + 5].copy_from_slice(&[t.addr as u32, (t.addr >> 32) as u32, t.size as u32, u32::MAX, 0]);
    let sgpr = Raw::new(c, dwords * 4);
    sgpr.write(&d.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>());
    // The ring the translation may report holes in: zeroed memory (nothing here names one).
    let ring = Raw::new(c, 1 << 16);
    let mut push = [0u8; bindless::PUSH_BYTES as usize];
    push[16..24].copy_from_slice(&ring.addr.to_le_bytes());
    push[24..32].copy_from_slice(&sgpr.addr.to_le_bytes());
    let table = bindless::table().expect("table");
    unsafe {
        let module = c.device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&prog.spirv), None).expect("shader module");
        let layouts = [table.layout];
        let layout = c
            .device
            .create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts).push_constant_ranges(&bindless::PUSH_RANGE), None)
            .expect("pipeline layout");
        let mut sg = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default().required_subgroup_size(32);
        let mut stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
        if c.wants_subgroup32(vk::ShaderStageFlags::COMPUTE) {
            stage = stage.push_next(&mut sg);
        }
        let info = vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout);
        let pipe = c.device.create_compute_pipelines(vk::PipelineCache::null(), &[info], None).map_err(|(_, e)| e).expect("compute pipeline")[0];
        let pool = c.device.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(c.queue_family), None).expect("pool");
        let cb = c.device.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1)).expect("cb")[0];
        c.device.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).expect("begin");
        c.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe);
        c.device.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, layout, 0, &[table.set], &[]);
        c.device.cmd_push_constants(cb, layout, bindless::PUSH_RANGE[0].stage_flags, 0, &push);
        c.device.cmd_dispatch(cb, GROUPS, 1, 1);
        // The writes available to the host (the window is host-coherent: no invalidate).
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
        c.device.destroy_shader_module(module, None);
    }
}

/// A small host-visible buffer with a device address (the SGPR data, the zero page, the ring).
struct Raw {
    buf: vk::Buffer,
    mem: vk::DeviceMemory,
    ptr: *mut u8,
    addr: u64,
    size: usize,
}

impl Raw {
    fn new(c: &gvk::Ctx, size: usize) -> Raw {
        let (buf, mem, ptr) = c.host_buffer(size as u64, vk::BufferUsageFlags::STORAGE_BUFFER).expect("host buffer");
        let r = Raw { buf, mem, ptr, addr: c.buffer_address(buf), size };
        unsafe { std::ptr::write_bytes(ptr, 0, size) };
        r
    }

    fn write(&self, bytes: &[u8]) {
        assert!(bytes.len() <= self.size);
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.ptr, bytes.len()) };
    }
}

impl Drop for Raw {
    fn drop(&mut self) {
        let c = gvk::ctx();
        unsafe {
            c.device.unmap_memory(self.mem);
            c.device.destroy_buffer(self.buf, None);
            c.device.free_memory(self.mem, None);
        }
    }
}

/// The ticket program's expected dwords after the dispatch (ISA Table 99; see `ticket_program`).
fn check_tickets(t: &Target, what: &str) {
    let sum: u32 = (0..N).sum();
    let expect = [(0, N), (4, N - 1), (8, 0), (12, N - 1), (16, 0), (20, 0u32.wrapping_sub(sum)), (24, 0), (28, N - 1), (32, 0xFFFF_FC00)];
    for (o, v) in expect {
        assert_eq!(t.dword(o), v, "{what}: dword at +{o}");
    }
    // Every ticket 0..N-1 was taken by exactly one invocation: each slot is marked once (a repeated ticket would leave another unmarked).
    for k in 0..N as usize {
        assert_eq!(t.dword(SLOTS as usize + 4 * k), 1, "{what}: slot of ticket {k}");
    }
}

const TICKET_INIT: [(usize, u32); 4] = [(8, u32::MAX), (24, 0x7FFF_FFFF), (28, 0x8000_0000), (32, u32::MAX)];

#[test]
#[ignore = "needs the device (stage exam)"]
fn atomics_over_an_imported_window_are_atomic_across_work_groups_and_equal_an_ordinary_buffer() {
    let _g = crate::mem::test_state::DEVICE.lock();
    let Some(c) = device() else { return };
    let ticket = ticket_program();
    let cas = cmpswap_program();
    let w = match window(c) {
        Window::Ok(w) => w,
        Window::Refused(e, bits) => {
            // No host-coherent import type (or no host import): the window is refused by name and the atomics are not run on it,
            // but only where the device's own report offers none.
            assert_refusal_is_the_devices(c, &e, bits);
            eprintln!("live window atomics: the device refuses the window: {e}");
            return;
        }
    };
    // Four rounds, so an ordering that was right once by luck shows.
    for round in 0..4 {
        w.reset(&TICKET_INIT);
        dispatch(c, &ticket, &w);
        check_tickets(&w, &format!("window, ticket round {round}"));
        w.reset(&[(8, 7)]);
        dispatch(c, &cas, &w);
        assert_eq!(w.dword(0), 1, "window: the compare-swap winner's value, round {round}");
        assert_eq!(w.dword(4), N - 1, "window: exactly one winner got the old 0 back, round {round}");
        assert_eq!(w.dword(8), 9, "window: a compare-swap where the compare holds, round {round}");
    }
    // Must change nothing: the same programs over an ordinary host buffer give the same dwords.
    let p = plain(c);
    p.reset(&TICKET_INIT);
    dispatch(c, &ticket, &p);
    check_tickets(&p, "ordinary buffer, ticket");
    p.reset(&[(8, 7)]);
    dispatch(c, &cas, &p);
    assert_eq!((p.dword(0), p.dword(4), p.dword(8)), (1, N - 1, 9), "ordinary buffer, compare-swap");
}

#[test]
#[ignore = "needs the device (stage exam)"]
fn a_compare_swap_that_does_not_hold_leaves_the_window_unchanged() {
    // Must change nothing: where the compare fails (`tmp != cmp`) the dword keeps its value (ISA: `MEM[ADDR] = (tmp == cmp) ? src : tmp`).
    let _g = crate::mem::test_state::DEVICE.lock();
    let Some(c) = device() else { return };
    let mut words = vec![v_mov(4, 9), v_mov(5, 7)];
    words.extend(mubuf("buffer_atomic_cmpswap", 4, None, 8, false));
    words.push(0xBF81_0000);
    let prog = program(&words);
    let w = match window(c) {
        Window::Ok(w) => w,
        Window::Refused(e, bits) => {
            assert_refusal_is_the_devices(c, &e, bits);
            eprintln!("live window atomics: the device refuses the window: {e}");
            return;
        }
    };
    w.reset(&[(8, 5)]);
    dispatch(c, &prog, &w);
    assert_eq!(w.dword(8), 5);
}

#[test]
fn the_not_coherent_refusal_keeps_its_name_from_the_device_import_to_the_window_book() {
    // The names are the ones the boot's scorer matches. A device whose host-pointer memory types are not host-coherent makes
    // `Ctx::import_host_coherent` return exactly `import_not_coherent` (no buffer is made), and `VkWindows` passes that name on, so a
    // dispatch whose atomic buffer is such a window is refused by it and not run on a copy.
    assert_eq!(name::IMPORT_NOT_COHERENT, "import_not_coherent");
    assert_eq!(IMPORT_NOT_COHERENT, name::IMPORT_NOT_COHERENT, "the rule's name is the scorer's name");
    let vk = include_str!("../vk/mod.rs");
    // The window book (the `VkWindows` import and its name mapping) lives in winhost.rs since the host seam (piece ex2livewinsea).
    let book = include_str!("winhost.rs");
    // The import asks the pure rule (tested below over made-up reports) for its type and passes its refusal text on.
    assert!(vk.contains("import_type::import_memory_type(&self.mem_props, bits, coherent_only)"), "the import calls the pure rule");
    assert!(vk.contains("return Err(refusal.text(bits));"), "the refusal's text is the rule's");
    // The window book keeps that name apart from the other import failures.
    assert!(book.contains("if e == name::IMPORT_NOT_COHERENT { name::IMPORT_NOT_COHERENT } else { name::IMPORT_FAILED }"));
    // And no device id, vendor or driver decides it: the import code names none.
    let import = &vk[vk.find("fn import_host_mode").unwrap()..];
    let import = &import[..import.find("pub fn bar_buffer").unwrap()];
    let rule = include_str!("../vk/import_type.rs");
    let rule = &rule[..rule.find("#[cfg(test)]").unwrap()];
    for word in ["vendor_id", "device_id", "driver_version", "device_name"] {
        assert!(!import.contains(word), "the import reads {word}");
        assert!(!rule.contains(word), "the rule reads {word}");
    }
}

// ---- The memory type of the import as a pure rule over made-up device reports (piece fuex3window) ----

type F = vk::MemoryPropertyFlags;

/// A made-up device report: the flags of each type in order (the heap index is not read by the rule).
fn report(types: &[F]) -> vk::PhysicalDeviceMemoryProperties {
    let mut p = vk::PhysicalDeviceMemoryProperties::default();
    p.memory_type_count = types.len() as u32;
    for (i, f) in types.iter().enumerate() {
        p.memory_types[i].property_flags = *f;
    }
    p
}

const HV: F = F::from_raw(F::HOST_VISIBLE.as_raw() | F::HOST_COHERENT.as_raw());
const HVC: F = F::from_raw(F::HOST_VISIBLE.as_raw() | F::HOST_COHERENT.as_raw() | F::HOST_CACHED.as_raw());
const ALL: u32 = u32::MAX;

#[test]
fn a_report_with_a_coherent_import_type_gives_its_index_cached_first() {
    // A device-local type, a coherent type, a coherent cached type: the cached one is chosen (the engine's order), in both modes.
    let p = report(&[F::DEVICE_LOCAL, HV, HVC]);
    for coherent_only in [true, false] {
        assert_eq!(import_memory_type(&p, ALL, coherent_only), Ok(2));
        // Within the bits only the plain coherent type: that one.
        assert_eq!(import_memory_type(&p, 0b010, coherent_only), Ok(1));
        // The cached type outside the bits: the coherent one inside.
        assert_eq!(import_memory_type(&p, 0b011, coherent_only), Ok(1));
    }
    // Two coherent types and no cached one: the first.
    let p = report(&[F::DEVICE_LOCAL, HV, HV]);
    assert_eq!(import_memory_type(&p, ALL, true), Ok(1));
    assert_eq!(import_memory_type(&p, 0b100, true), Ok(2));
    // A coherent type that is also device-local (a BAR type) is host-visible and coherent: chosen.
    let p = report(&[F::DEVICE_LOCAL | HV]);
    assert_eq!(import_memory_type(&p, ALL, true), Ok(0));
}

#[test]
fn a_report_with_only_a_non_coherent_host_visible_type_is_the_named_refusal_for_a_window_and_a_fallback_for_the_plain_import() {
    let p = report(&[F::DEVICE_LOCAL, F::HOST_VISIBLE, F::HOST_VISIBLE | F::HOST_CACHED]);
    assert_eq!(import_memory_type(&p, ALL, true), Err(ImportTypeRefusal::NotCoherent));
    assert_eq!(ImportTypeRefusal::NotCoherent.text(ALL), name::IMPORT_NOT_COHERENT);
    // The plain import (nothing reads the result on the CPU) takes the first type within the bits, as before.
    assert_eq!(import_memory_type(&p, ALL, false), Ok(0));
    assert_eq!(import_memory_type(&p, 0b110, false), Ok(1));
    // A coherent type outside the bits does not count.
    let p = report(&[F::HOST_VISIBLE, HV]);
    assert_eq!(import_memory_type(&p, 0b01, true), Err(ImportTypeRefusal::NotCoherent));
    assert_eq!(import_memory_type(&p, 0b10, true), Ok(1));
    // COHERENT without HOST_VISIBLE is not a host-coherent type (it cannot be mapped).
    let p = report(&[F::HOST_COHERENT, F::DEVICE_LOCAL | F::HOST_COHERENT]);
    assert_eq!(import_memory_type(&p, ALL, true), Err(ImportTypeRefusal::NotCoherent));
}

#[test]
fn a_report_with_no_host_visible_type_or_no_bits_refuses() {
    let p = report(&[F::DEVICE_LOCAL, F::DEVICE_LOCAL | F::LAZILY_ALLOCATED]);
    assert_eq!(import_memory_type(&p, ALL, true), Err(ImportTypeRefusal::NotCoherent));
    assert_eq!(import_memory_type(&p, ALL, false), Ok(0));
    // No bits at all: the window refuses by name, the plain import by the count text.
    let q = report(&[HV, HVC]);
    assert_eq!(import_memory_type(&q, 0, true), Err(ImportTypeRefusal::NotCoherent));
    assert_eq!(import_memory_type(&q, 0, false), Err(ImportTypeRefusal::NoType));
    assert_eq!(ImportTypeRefusal::NoType.text(0), "no memory type for imported host memory (bits 0x0)");
    // An empty report.
    let e = report(&[]);
    assert_eq!(import_memory_type(&e, ALL, true), Err(ImportTypeRefusal::NotCoherent));
    assert_eq!(import_memory_type(&e, ALL, false), Err(ImportTypeRefusal::NoType));
}

#[test]
fn only_types_within_the_reported_count_are_read_and_the_32_type_limit_holds() {
    // A stale entry beyond memory_type_count is not a type, whatever its flags and bit.
    let mut p = report(&[F::DEVICE_LOCAL]);
    p.memory_types[1].property_flags = HVC;
    assert_eq!(import_memory_type(&p, ALL, true), Err(ImportTypeRefusal::NotCoherent));
    // All 32 types: the last one is reachable, a count above 32 does not index past the table.
    let mut types = vec![F::DEVICE_LOCAL; 31];
    types.push(HV);
    let mut p = report(&types);
    assert_eq!(import_memory_type(&p, ALL, true), Ok(31));
    assert_eq!(import_memory_type(&p, 1 << 31, true), Ok(31));
    assert_eq!(import_memory_type(&p, !(1 << 31), true), Err(ImportTypeRefusal::NotCoherent));
    p.memory_type_count = 40;
    assert_eq!(import_memory_type(&p, ALL, true), Ok(31));
}

#[test]
fn every_flag_combination_of_a_type_is_chosen_exactly_when_it_is_host_visible_and_coherent() {
    // Every value of the four flags the rule's order reads (and device-local), one type, in the bits: chosen by a window only when
    // host-visible and host-coherent; the plain import takes any type in the bits.
    for m in 0..16u32 {
        let mut f = F::empty();
        for (k, b) in [F::HOST_VISIBLE, F::HOST_COHERENT, F::HOST_CACHED, F::DEVICE_LOCAL].into_iter().enumerate() {
            if m & (1 << k) != 0 {
                f |= b;
            }
        }
        let p = report(&[f]);
        let want = f.contains(HV);
        assert_eq!(import_memory_type(&p, 1, true).is_ok(), want, "window, flags {f:?}");
        assert_eq!(import_memory_type(&p, 1, false), Ok(0), "plain, flags {f:?}");
        assert_eq!(import_memory_type(&p, 0, false).is_ok(), false, "plain, no bits, flags {f:?}");
    }
}

/// The choice the engine made before the rule was a function: `Ctx::memory_type` over the same report, in the same order.
fn before(p: &vk::PhysicalDeviceMemoryProperties, bits: u32, coherent_only: bool) -> Option<u32> {
    let mt = |want: F| (0..p.memory_type_count).find(|&i| bits & (1 << i) != 0 && p.memory_types[i as usize].property_flags.contains(want));
    let ty = mt(HV | F::HOST_CACHED).or_else(|| mt(HV));
    if coherent_only { ty } else { ty.or_else(|| mt(F::empty())) }
}

#[test]
fn the_rule_picks_what_the_engine_picked_before_on_every_report_of_a_sweep() {
    // Must change nothing: a deterministic sweep of made-up reports (types of every flag combination, counts 0..=32, bit sets of every
    // density) gives the same index, or no index, as the choice before it was a function.
    let mut x = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = move || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    };
    let flags = [F::HOST_VISIBLE, F::HOST_COHERENT, F::HOST_CACHED, F::DEVICE_LOCAL, F::LAZILY_ALLOCATED];
    for _ in 0..4000 {
        let n = (next() % 33) as usize;
        let types: Vec<F> = (0..n)
            .map(|_| {
                let m = next();
                flags.iter().enumerate().fold(F::empty(), |a, (k, b)| if m & (1 << k) != 0 { a | *b } else { a })
            })
            .collect();
        let p = report(&types);
        let bits = (next() as u32) & (next() as u32 | (next() as u32));
        for coherent_only in [true, false] {
            assert_eq!(import_memory_type(&p, bits, coherent_only).ok(), before(&p, bits, coherent_only), "{types:?} bits {bits:#x} coherent_only {coherent_only}");
        }
    }
}

#[test]
#[ignore = "needs the device (stage exam)"]
fn the_real_device_gets_the_same_type_index_as_before_and_the_window_is_imported_when_it_lists_a_coherent_type() {
    let _g = crate::mem::test_state::DEVICE.lock();
    let Some(c) = device() else { return };
    // The device's own report and the import bits for a window of the engine's kind.
    let align = import_align(c);
    let size = USED.next_multiple_of(align);
    let layout = std::alloc::Layout::from_size_align(size, align).expect("layout");
    let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
    assert!(!ptr.is_null());
    let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST;
    let bits = c.import_memory_bits(ptr as u64, size as u64, usage);
    unsafe { std::alloc::dealloc(ptr, layout) };
    let Ok(bits) = bits else {
        assert!(c.ext_host.is_none(), "the device has the host import and gave no import bits: {bits:?}");
        eprintln!("live window atomics: no host import on the device");
        return;
    };
    for coherent_only in [true, false] {
        assert_eq!(import_memory_type(&c.mem_props, bits, coherent_only).ok(), before(&c.mem_props, bits, coherent_only), "coherent_only {coherent_only}");
    }
    // The engine's own `Ctx::memory_type` agrees with the rule's scan on the device's report.
    let via_ctx = c.memory_type(bits, HV | F::HOST_CACHED).or_else(|| c.memory_type(bits, HV));
    assert_eq!(import_memory_type(&c.mem_props, bits, true).ok(), via_ctx);
    // The import was used where the device lists a coherent import type: the window is not refused.
    match window(c) {
        Window::Ok(_) => assert!(via_ctx.is_some(), "a window was imported on a device that lists no coherent import type"),
        Window::Refused(e, b) => {
            assert_refusal_is_the_devices(c, &e, b);
            assert!(via_ctx.is_none(), "the device lists a coherent import type {via_ctx:?} and the window was refused: {e}");
        }
    }
}
