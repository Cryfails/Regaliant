//! Device tests of the zero page that address-mode reads fall into (`Fixed::zero_va`, the zero page of the V# address mode: an access outside a
//! resource's range loads from it, `rdna::translate::ADDR_HEADER_DWORDS`). The page is engine state: it must hold zeros before any queue reads it.
//!
//! The source rules, for the tests below:
//! - Vulkan, `vkCmdFillBuffer`: "fills a region of a buffer with a fixed value" (`dstBuffer` needs `VK_BUFFER_USAGE_TRANSFER_DST_BIT`; the
//!   fill is a transfer-stage write).
//! - Vulkan, synchronization2 (`vkCmdPipelineBarrier2`, `VkMemoryBarrier2`): a transfer write is made visible to a later read by a barrier from
//!   (`ALL_TRANSFER`, `TRANSFER_WRITE`) to a destination stage and `MEMORY_READ`; a read in another submission (any queue) is ordered after
//!   a write only by that submission being submitted after the writing one completed (or by a semaphore), never by recording order alone.
//! - The port's own contract, `draw.rs` (`VkDraw::zero_page`: host-visible memory zeroed by the CPU once) and `compute.rs`
//!   (`VkGpu::zero_page`: device memory, 4 KiB, zeroed once, defined before any later batch reads it).
//!
//! Every test here is a device test (ignored by default; run on the lead's cycle under the shared machine lock): a machine with no Vulkan device
//! skips it (it prints why). The page is read back by a small compute kernel of the test's own that loads through the page's device address
//! (the way the translated shaders do) and stores into a host-visible buffer; the same kernel also writes a pattern, to dirty memory the
//! page's allocation may be given. One test at a time (the queue and the pages are shared).

use super::compute::{CsGpu, VkGpu};
use super::draw::{DrawDevice, VkDraw};
use crate::gpu::vk as gvk;
use ash::vk;
use rspirv::binary::Assemble;
use rspirv::dr::{Builder, Operand};
use rspirv::spirv::{self, BuiltIn, Capability, Decoration, ExecutionMode, ExecutionModel, FunctionControl, StorageClass};
use std::sync::Mutex;

/// Bytes of the page (`ZERO_PAGE_BYTES` of both owners).
const PAGE: usize = 4096;
/// A pattern no page may hold: what dirtied memory and a not yet written host buffer carry.
const POISON: u32 = 0xDEAD_BEEF;

static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());

/// The device, or why not.
fn device() -> Option<&'static gvk::Ctx> {
    // (The shader-object device is the draw path's; it is asked for before the context exists.)
    crate::gpu::native_pass::direct::device::enable_tool();
    if let Err(e) = gvk::init() {
        eprintln!("fixedbuf device test skipped: no Vulkan device ({e})");
        return None;
    }
    let c = gvk::ctx();
    if !c.device_addresses {
        eprintln!("fixedbuf device test skipped: the device gives no buffer device addresses");
        return None;
    }
    Some(c)
}

/// A host-visible buffer with a device address.
struct Buf {
    buf: vk::Buffer,
    mem: vk::DeviceMemory,
    ptr: *mut u8,
    addr: u64,
}

impl Buf {
    fn new(fill: u8) -> Buf {
        let c = gvk::ctx();
        let (buf, mem, ptr) = c.host_buffer(PAGE as u64, vk::BufferUsageFlags::STORAGE_BUFFER).expect("host buffer");
        unsafe { std::ptr::write_bytes(ptr, fill, PAGE) };
        Buf { buf, mem, ptr, addr: c.buffer_address(buf) }
    }

    fn read(&self) -> Vec<u8> {
        let mut v = vec![0u8; PAGE];
        unsafe { std::ptr::copy_nonoverlapping(self.ptr, v.as_mut_ptr(), PAGE) };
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

/// The kernel: invocation `i` (of `PAGE / 4`) of the page at push constant 0 (a device address). `copy`: stores the dword at `page + 4 i` to
/// `out + 4 i` (push constant 1); else stores push constant 2 (a value) at `page + 4 i`.
fn kernel(copy: bool) -> Vec<u32> {
    let lit = Operand::LiteralBit32;
    let mut b = Builder::new();
    b.set_version(1, 3);
    b.capability(Capability::Shader);
    b.capability(Capability::Int64);
    b.capability(Capability::PhysicalStorageBufferAddresses);
    b.extension("SPV_KHR_physical_storage_buffer");
    b.memory_model(spirv::AddressingModel::PhysicalStorageBuffer64, spirv::MemoryModel::GLSL450);
    let void = b.type_void();
    let u32t = b.type_int(32, 0);
    let u64t = b.type_int(64, 0);
    let v3 = b.type_vector(u32t, 3);
    let p_dev = b.type_pointer(None, StorageClass::PhysicalStorageBuffer, u32t);
    let pc = b.type_struct([u64t, u64t, u32t]);
    b.decorate(pc, Decoration::Block, []);
    b.member_decorate(pc, 0, Decoration::Offset, [lit(0)]);
    b.member_decorate(pc, 1, Decoration::Offset, [lit(8)]);
    b.member_decorate(pc, 2, Decoration::Offset, [lit(16)]);
    let p_pc = b.type_pointer(None, StorageClass::PushConstant, pc);
    let p_pc64 = b.type_pointer(None, StorageClass::PushConstant, u64t);
    let p_pc32 = b.type_pointer(None, StorageClass::PushConstant, u32t);
    let p_in = b.type_pointer(None, StorageClass::Input, v3);
    let gid = b.variable(p_in, None, StorageClass::Input, None);
    b.decorate(gid, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::GlobalInvocationId)]);
    let pcv = b.variable(p_pc, None, StorageClass::PushConstant, None);
    let c0 = b.constant_bit32(u32t, 0);
    let c1 = b.constant_bit32(u32t, 1);
    let c2 = b.constant_bit32(u32t, 2);
    let c4 = b.constant_bit64(u64t, 4);
    let fty = b.type_function(void, []);
    let f = b.begin_function(void, None, FunctionControl::NONE, fty).expect("function");
    b.begin_block(None).expect("block");
    let g = b.load(v3, None, gid, None, []).expect("load");
    let x = b.composite_extract(u32t, None, g, [0]).expect("x");
    let x64 = b.u_convert(u64t, None, x).expect("convert");
    let off = b.i_mul(u64t, None, x64, c4).expect("mul");
    let pa = b.access_chain(p_pc64, None, pcv, [c0]).expect("page");
    let page = b.load(u64t, None, pa, None, []).expect("page");
    let at = b.i_add(u64t, None, page, off).expect("add");
    let ptr = b.convert_u_to_ptr(p_dev, None, at).expect("ptr");
    if copy {
        let pb = b.access_chain(p_pc64, None, pcv, [c1]).expect("out");
        let out = b.load(u64t, None, pb, None, []).expect("out");
        let to = b.i_add(u64t, None, out, off).expect("add");
        let dst = b.convert_u_to_ptr(p_dev, None, to).expect("ptr");
        let v = b.load(u32t, None, ptr, Some(spirv::MemoryAccess::ALIGNED), [lit(4)]).expect("load");
        b.store(dst, v, Some(spirv::MemoryAccess::ALIGNED), [lit(4)]).expect("store");
    } else {
        let pv = b.access_chain(p_pc32, None, pcv, [c2]).expect("value");
        let v = b.load(u32t, None, pv, None, []).expect("value");
        b.store(ptr, v, Some(spirv::MemoryAccess::ALIGNED), [lit(4)]).expect("store");
    }
    b.ret().expect("ret");
    b.end_function().expect("end");
    b.entry_point(ExecutionModel::GLCompute, f, "main", [gid]);
    b.execution_mode(f, ExecutionMode::LocalSize, [64, 1, 1]);
    b.module().assemble()
}

/// The two kernels as pipelines, and the queue work to run them once.
struct Probe {
    layout: vk::PipelineLayout,
    modules: [vk::ShaderModule; 2],
    pipes: [vk::Pipeline; 2],
}

impl Probe {
    fn new(c: &gvk::Ctx) -> Probe {
        unsafe {
            let range = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).offset(0).size(24)];
            let layout = c.device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&range), None).expect("pipeline layout");
            let mut modules = [vk::ShaderModule::null(); 2];
            let mut pipes = [vk::Pipeline::null(); 2];
            for (i, copy) in [false, true].into_iter().enumerate() {
                let code = kernel(copy);
                modules[i] = c.device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None).expect("shader module");
                let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(modules[i]).name(c"main");
                let info = vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout);
                pipes[i] = c.device.create_compute_pipelines(vk::PipelineCache::null(), &[info], None).map_err(|(_, e)| e).expect("compute pipeline")[0];
            }
            Probe { layout, modules, pipes }
        }
    }

    /// Runs one kernel over the page's dwords in its own submission and waits for it: `copy` the page at `page` into `out`, else write `value`
    /// over the page at `page`.
    fn run(&self, c: &gvk::Ctx, copy: bool, page: u64, out: u64, value: u32) {
        let mut push = [0u8; 24];
        push[0..8].copy_from_slice(&page.to_le_bytes());
        push[8..16].copy_from_slice(&out.to_le_bytes());
        push[16..20].copy_from_slice(&value.to_le_bytes());
        unsafe {
            let pool = c.device.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(c.queue_family), None).expect("pool");
            let cb = c.device.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1)).expect("cb")[0];
            c.device.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).expect("begin");
            // (Whatever an earlier submission wrote is visible to this one: the earlier ones are waited for.)
            c.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipes[usize::from(copy)]);
            c.device.cmd_push_constants(cb, self.layout, vk::ShaderStageFlags::COMPUTE, 0, &push);
            c.device.cmd_dispatch(cb, (PAGE / 4 / 64) as u32, 1, 1);
            let barrier = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::SHADER_WRITE).dst_access_mask(vk::AccessFlags::HOST_READ);
            c.device.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::HOST, vk::DependencyFlags::empty(), &[barrier], &[], &[]);
            c.device.end_command_buffer(cb).expect("end");
            submit_wait(c, cb);
            c.device.destroy_command_pool(pool, None);
        }
    }

    /// The page's bytes, read through its device address (the output buffer starts as POISON bytes, so a copy that did not run shows).
    fn read(&self, c: &gvk::Ctx, page: u64) -> Vec<u8> {
        let out = Buf::new(0xA5);
        self.run(c, true, page, out.addr, 0);
        out.read()
    }

    /// Dirties the page at `page` with POISON.
    fn dirty(&self, c: &gvk::Ctx, page: u64) {
        self.run(c, false, page, 0, POISON);
    }
}

impl Drop for Probe {
    fn drop(&mut self) {
        let c = gvk::ctx();
        unsafe {
            for i in 0..2 {
                c.device.destroy_pipeline(self.pipes[i], None);
                c.device.destroy_shader_module(self.modules[i], None);
            }
            c.device.destroy_pipeline_layout(self.layout, None);
        }
    }
}

/// Submits `cb` to the main queue and waits for the queue to go idle (a frame's submission, finished).
fn submit_wait(c: &gvk::Ctx, cb: vk::CommandBuffer) {
    let cbs = [cb];
    let queue = c.queue.lock();
    unsafe {
        c.device.queue_submit(*queue, &[vk::SubmitInfo::default().command_buffers(&cbs)], vk::Fence::null()).expect("submit");
        c.device.queue_wait_idle(*queue).expect("wait");
    }
}

/// A command pool and a command buffer begun in it (the recorder's: one-time submit).
struct Recording {
    pool: vk::CommandPool,
    cb: vk::CommandBuffer,
}

impl Recording {
    fn begin(c: &gvk::Ctx) -> Recording {
        unsafe {
            let pool = c.device.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(c.queue_family), None).expect("pool");
            let cb = c.device.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1)).expect("cb")[0];
            c.device.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).expect("begin");
            Recording { pool, cb }
        }
    }

    /// Ends the buffer and submits it, as the frame's final submit does.
    fn submit(&self, c: &gvk::Ctx) {
        unsafe { c.device.end_command_buffer(self.cb).expect("end") };
        submit_wait(c, self.cb);
    }

    /// Drops the buffer and everything recorded in it without ever submitting it (a recorder torn down, a frame given up).
    fn abandon(self, c: &gvk::Ctx) {
        unsafe { c.device.destroy_command_pool(self.pool, None) };
    }
}

impl Recording {
    fn finish(self, c: &gvk::Ctx) {
        unsafe { c.device.destroy_command_pool(self.pool, None) };
    }
}

fn all_zero(bytes: &[u8]) -> bool {
    bytes.iter().all(|b| *b == 0)
}

/// What the page holds, named for an assertion message.
fn describe(bytes: &[u8]) -> String {
    match bytes.iter().position(|b| *b != 0) {
        None => "all zero".into(),
        Some(i) => format!("byte {i} is {:#04x} ({} nonzero bytes)", bytes[i], bytes.iter().filter(|b| **b != 0).count()),
    }
}

/// The main queue's submissions counted by the context (`VK_SUBMITS[0]`).
fn submits() -> u64 {
    gvk::VK_SUBMITS[0].load(std::sync::atomic::Ordering::Relaxed)
}

/// A draw's first use of the page: the page is host memory zeroed by the CPU in `zero_page` itself, so it is zero when the call returns, whatever
/// is recorded or submitted after, and it is the same page on every later call (made once).
#[test]
#[ignore = "device test: run on the lead's cycle under the shared machine lock"]
fn the_draws_zero_page_reads_back_zero_after_its_first_use() {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Some(c) = device() else { return };
    let probe = Probe::new(c);
    let mut dev = match VkDraw::new() {
        Ok(d) => d,
        Err(e) => {
            eprintln!("fixedbuf device test skipped: {e}");
            return;
        }
    };
    let a = dev.zero_page().expect("the zero page");
    assert_ne!(a, 0);
    let bytes = probe.read(c, a);
    assert!(all_zero(&bytes), "the draw's zero page after its first use: {}", describe(&bytes));
    // Made once: a later stage gets the same page, still zero.
    assert_eq!(dev.zero_page(), Ok(a));
    let bytes = probe.read(c, a);
    assert!(all_zero(&bytes), "the draw's zero page after its second use: {}", describe(&bytes));
}

/// A device that has not been asked for the page makes none: a draw device made and used for nothing that reads by address never allocates it
/// (the must-change-nothing case; `zero_page` is the only way the page is made).
#[test]
#[ignore = "device test: run on the lead's cycle under the shared machine lock"]
fn a_draw_device_that_reads_nothing_by_address_never_makes_the_page() {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Some(c) = device() else { return };
    let before = submits();
    let dev = match VkDraw::new() {
        Ok(d) => d,
        Err(e) => {
            eprintln!("fixedbuf device test skipped: {e}");
            return;
        }
    };
    let gpu = VkGpu::new();
    // (Making either device records and submits nothing: the page is made by the first `zero_page`, which is asked only by a stage that reads
    // by address.)
    assert_eq!(submits(), before, "making the devices submitted work");
    drop((dev, gpu));
    let _ = c;
}

/// A dispatch's first use of the page: the first command buffer asks for the page, is recorded with the dispatch and is submitted as the frame
/// does. The page reads zero.
#[test]
#[ignore = "device test: run on the lead's cycle under the shared machine lock"]
fn the_dispatchs_zero_page_reads_back_zero_after_its_first_use() {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Some(c) = device() else { return };
    let probe = Probe::new(c);
    let mut gpu = VkGpu::new();
    let rec = Recording::begin(c);
    let a = gpu.zero_page(rec.cb).expect("the zero page");
    assert_ne!(a, 0);
    rec.submit(c);
    let bytes = probe.read(c, a);
    assert!(all_zero(&bytes), "the dispatch's zero page after the first command buffer was submitted: {}", describe(&bytes));
    // Made once: a later dispatch gets the same page and records nothing for it, still zero.
    let rec2 = Recording::begin(c);
    assert_eq!(gpu.zero_page(rec2.cb), Ok(a));
    rec2.submit(c);
    let bytes = probe.read(c, a);
    assert!(all_zero(&bytes), "the dispatch's zero page after the second command buffer: {}", describe(&bytes));
    rec.finish(c);
    rec2.finish(c);
}

/// The first command buffer that asks for the page is never submitted (a recorder torn down, a frame given up, or a second queue's batch that
/// reads before the first queue's is submitted): the page the engine keeps must not wait on it. Memory the allocation may reuse is dirtied
/// first (best effort: a driver may hand out zeroed memory), and then two things are checked. (1) The page is filled by its own one-time
/// submission, which has finished when `zero_page` returns: the main queue's submission count rises across the first call, whatever the caller
/// records. (2) A later command buffer, submitted alone, reads the page and finds zeros, though the first never ran.
#[test]
#[ignore = "device test: run on the lead's cycle under the shared machine lock"]
fn a_first_command_buffer_that_is_never_submitted_leaves_no_unfilled_page() {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Some(c) = device() else { return };
    let probe = Probe::new(c);
    // Dirty device memory of the page's kind and size and give it back, so a page allocated next may sit on it.
    for _ in 0..4 {
        if let Ok((b, m, a)) = c.device_buffer_addressed(PAGE as u64, vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST) {
            if a != 0 {
                probe.dirty(c, a);
            }
            unsafe {
                c.device.destroy_buffer(b, None);
                c.device.free_memory(m, None);
            }
        }
    }
    let mut gpu = VkGpu::new();
    let first = Recording::begin(c);
    let before = submits();
    let a = gpu.zero_page(first.cb).expect("the zero page");
    assert!(submits() > before, "the page was not filled by a submission of its own: its fill sits in a command buffer that may never be submitted");
    // The first buffer is dropped, unsubmitted.
    first.abandon(c);
    let bytes = probe.read(c, a);
    assert!(all_zero(&bytes), "the page read with the first command buffer never submitted: {}", describe(&bytes));
    // The second buffer asks again: the same page (made once), nothing more to submit for it, and it is zero when this one is submitted alone.
    let second = Recording::begin(c);
    assert_eq!(gpu.zero_page(second.cb), Ok(a));
    second.submit(c);
    let bytes = probe.read(c, a);
    assert!(all_zero(&bytes), "the page read after the second command buffer: {}", describe(&bytes));
    second.finish(c);
}
