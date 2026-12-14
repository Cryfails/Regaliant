//! The hull pass on the device (rows COVVGT-0007, COVVGT-0008, COVVGT-0012): a made-up first stage and a made-up hull program, joined, translated as the
//! engine's hull compute pass and dispatched over a chunk of patches, write the engine's rings where the hardware's slot offsets (`s2`, `s4`) put them.
//! The hull program stores the patch id it was given in `v0` at `s2 + rel_patch * 4` (the off-chip ring) and at `s4 + rel_patch * 4` (the factor ring);
//! the test reads the rings back and compares them with the values the front end's wave state names (AMD RDNA 2 ISA 3.12.2, "Front End Shader
//! (LS+HS)": s2 the off-chip LDS base, s4 the TF buffer base, v0 the patch id, v1 `rel_ids`). The words, the blocks and the ring plan are the
//! engine's own (`hull.rs`, `rdna::translate::tess`). A machine with no Vulkan device skips the test (it prints why). Run in a process of its own.

use super::bindless;
use super::hull::{self, Chunk, HullIn, Ids};
use crate::gpu::native_pass::direct::work::{DeviceWork, Site};
use crate::gpu::vk as gvk;
use ash::vk;
use rdna::translate::tess::{self, Domain, LsHsConfig};
use rdna::translate::{self as tr};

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
        let c = gvk::ctx();
        let (buf, mem, ptr) = c.host_buffer(size as u64, vk::BufferUsageFlags::STORAGE_BUFFER).expect("host buffer");
        let b = Buf { buf, mem, ptr, addr: c.buffer_address(buf), size };
        b.write(&vec![0u8; size]);
        b
    }

    fn write(&self, bytes: &[u8]) {
        assert!(bytes.len() <= self.size);
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.ptr, bytes.len()) };
    }

    fn words(&self) -> Vec<u32> {
        let mut v = vec![0u32; self.size / 4];
        unsafe { std::ptr::copy_nonoverlapping(self.ptr, v.as_mut_ptr() as *mut u8, self.size / 4 * 4) };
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

fn device() -> Option<&'static gvk::Ctx> {
    // (One device for every test of the process, whichever runs first: the shader-object device the draw path uses.)
    crate::gpu::native_pass::direct::device::enable_tool();
    if let Err(e) = gvk::init() {
        eprintln!("hull device test skipped: no Vulkan device ({e})");
        return None;
    }
    if let Err(e) = bindless::table().map(|_| ()) {
        eprintln!("hull device test skipped: no bindless table ({e})");
        return None;
    }
    Some(gvk::ctx())
}

fn op(name: &str) -> u32 {
    rdna::tables::MUBUF.iter().find(|(_, x)| x.split('/').next() == Some(name)).unwrap_or_else(|| panic!("no op {name}")).0 as u32
}

/// `buffer_store_dword vdata, vaddr (offen), s[srsrc..], soffset`: no index, no format, no LDS.
fn store(vaddr: u32, vdata: u32, srsrc: u32, soffset: u32) -> [u32; 2] {
    [(0x38 << 26) | (op("buffer_store_dword") << 18) | (1 << 12), vaddr | vdata << 8 | (srsrc / 4) << 16 | soffset << 24]
}

const SETPC_S6: u32 = 0xBE80_2006;
const ENDPGM: u32 = 0xBF81_0000;

/// The made-up hull program: `v10 = (v1 & 0xFF) << 2` (the patch's index in its group, as a byte offset), then the patch id `v0` stored at `s2 + v10` of
/// the off-chip ring and at `s4 + v10` of the factor ring through the V# in s[8:11] (the user data; no program reads the ring V#'s bytes here, the access
/// is the engine's ring access).
fn hull_words() -> Vec<u32> {
    let mut w = vec![0x1B << 25 | 10 << 17 | 1 << 9 | 255, 0xFF, 0x1A << 25 | 10 << 17 | 10 << 9 | 128 + 2];
    w.extend(store(10, 0, 8, 2));
    w.extend(store(10, 0, 8, 4));
    w.push(ENDPGM);
    w
}

#[test]
fn hull_seeds_write_the_rings_on_the_device() {
    let _device = crate::mem::test_state::DEVICE.lock();
    let Some(c) = device() else { return };
    // 8 patches of 4 control points a group, 32 threads: one wave 32.
    let config = LsHsConfig { patches: 8, input_cp: 4, output_cp: 4 };
    let input = HullIn { ls: &[SETPC_S6], hs: &hull_words(), hs_rsrc1: 0, hs_rsrc2: 4 << 1, config, wave32: true };
    let hull = hull::hull_of(&Default::default(), 1024, &input).expect("the made-up pair is a hull pass");
    assert_eq!((hull.threads, hull.local), (32, 32));
    let insts = rdna::decode_native_program(&hull.code).expect("decodes");
    let plan = rdna::analysis::analyze_native(&insts, hull.spec.user_sgprs, hull.spec.user_base, &tr::spec_seeds(&hull.spec));
    assert!(plan.errors.is_empty(), "{:?}", plan.errors);
    assert!(plan.resources.is_empty(), "both stores are ring accesses: no resource");
    let [oc, tf] = tess::ring_reaches(&plan).expect("the reach is proven");
    assert_eq!((oc, tf), (0xFF * 4 + 4, 0xFF * 4 + 4));
    let rings = tess::ring_plan(config, Domain::Triangles, oc, tf).expect("a ring plan");
    assert_eq!((rings.oc_slot_bytes, rings.tf_group_bytes), (1024, 1024));
    assert!(rings.groups >= 3, "{rings:?}");
    let out = tr::translate(&insts, &plan, &hull.spec).expect("the pass translates");
    assert!(out.warnings.is_empty(), "{:?}", out.warnings);

    // A chunk of 20 patches (patches 100..120 of the draw): thread groups of 8, 8 and 4 patches.
    let chunk = Chunk { first: 100, patches: 20, per_instance: 0 };
    let groups = hull::groups(config, chunk);
    assert_eq!(groups, 3);
    let ring = Buf::new(tess::RING_BYTES as usize);
    let ext = Buf::new(64);
    let words = hull::ext_block(ring.addr, Ids::Direct { first_vertex: 0 });
    ext.write(&words.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>());
    let block = hull::hull_block(rings, config, chunk, ext.addr);
    let data = hull::sgpr_data(&plan, hull.user, &[0; 4], &block).expect("the SGPR data");
    let sgpr = Buf::new(data.len() * 4);
    sgpr.write(&data.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>());
    // The translation's own ring (holes it may report): zeroed memory.
    let holes = Buf::new(1 << 16);
    let push = hull::push_bytes(holes.addr, sgpr.addr);
    let table = bindless::table().expect("table");
    unsafe {
        let module = c.device.work_shader_module(&vk::ShaderModuleCreateInfo::default().code(&out.spirv), None, Site::Test).expect("shader module");
        let layouts = [table.layout];
        let layout = c.device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts).push_constant_ranges(bindless::push_range()), None).expect("pipeline layout");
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
        c.device.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, layout, 0, &[table.set], &[]);
        c.device.cmd_push_constants(cb, layout, bindless::push_range()[0].stage_flags, 0, &push);
        c.device.cmd_dispatch(cb, groups, 1, 1);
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
    // Group g, slot g (the chunk has fewer groups than the rings hold), patch p of the group: the patch id of the draw, `first + g * 8 + p`, in the
    // off-chip ring at `g * oc_slot + p * 4` and in the factor ring after the off-chip ring at `g * tf_group + p * 4`. (The lanes of the last group
    // past its 4 patches run the program too: it has no thread count guard, so their patch ids follow the same formula.)
    let mem = ring.words();
    let tf_at = tess::OC_RING_BYTES as usize / 4;
    let mut stored = 0;
    for g in 0..3u32 {
        for p in 0..8u32 {
            let want = chunk.first + g * 8 + p;
            let oc = (g * rings.oc_slot_bytes + p * 4) as usize / 4;
            let tfw = tf_at + (g * rings.tf_group_bytes + p * 4) as usize / 4;
            assert_eq!(mem[oc], want, "off-chip ring, group {g} patch {p}");
            assert_eq!(mem[tfw], want, "factor ring, group {g} patch {p}");
            stored += 2;
        }
    }
    // Nothing else was written: the rest of both rings is still zero.
    let nonzero = mem.iter().filter(|&&w| w != 0).count();
    assert_eq!(nonzero, stored, "only the slots of the chunk's groups are written");
    println!("COVVGT4T hull seeds: {stored} ring dwords written by {groups} groups over a {}-byte ring", tess::RING_BYTES);
}
