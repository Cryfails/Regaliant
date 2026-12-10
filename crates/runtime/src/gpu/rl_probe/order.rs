//! M2 H-rlprobe round 4, probe (d) (test only, no product code): does in-order launch on the graphics queue fix the
//! order of returned atomics?
//!
//! The graphics pipe ignores the dispatch's ORDER_MODE bit (PAL `gfx9CmdUtil.cpp`, cited at `compute.rs`
//! `INITIATOR_KNOWN`), so its launch is the same for every dispatch. What is not proven by that is whether the order a
//! wave's returned atomic add gets follows the launch order. The probe is the game's shape: wave size 64 (the P2
//! dispatches of the 4-2 frame have CS_W32_EN clear, initiator 0x41), 64 threads a group, 41 groups (the first P2
//! dispatch of the 4-2 save, `DISPATCH_DIRECT` with dimensions 41 1 1), every lane does a returned `atomicAdd` on one
//! buffer counter and writes its (group, lane) id to `out[old]`. 200 runs on the AMD iGPU's graphics queue family
//! (the family that has GRAPHICS, COMPUTE and TRANSFER). Proven (the order is NOT fixed by launch order) only if the
//! slot-to-id map differs between runs; if every run gives the same map it is not proven.
//!
//! Run: `cargo test --release -p dsport rl_probe4_order -- --ignored --nocapture`.
#![allow(clippy::all)]
#![allow(dead_code)]

use super::*;

const GROUPS: u32 = 41;
const LANES: u32 = 64;
const RUNS: usize = 200;

fn build_order_shader() -> Vec<u32> {
    let mut b = Builder::new();
    b.set_version(1, 3);
    b.capability(spirv::Capability::Shader);
    b.memory_model(spirv::AddressingModel::Logical, spirv::MemoryModel::GLSL450);
    let t_void = b.type_void();
    let t_fn = b.type_function(t_void, []);
    let t_u32 = b.type_int(32, 0);
    let t_v3u = b.type_vector(t_u32, 3);
    let t_rt = b.type_runtime_array(t_u32);
    b.decorate(t_rt, spirv::Decoration::ArrayStride, [Operand::LiteralBit32(4)]);
    let t_buf = b.type_struct([t_u32, t_rt]);
    b.decorate(t_buf, spirv::Decoration::Block, []);
    b.member_decorate(t_buf, 0, spirv::Decoration::Offset, [Operand::LiteralBit32(0)]);
    b.member_decorate(t_buf, 1, spirv::Decoration::Offset, [Operand::LiteralBit32(4)]);
    let t_p_buf = b.type_pointer(None, spirv::StorageClass::StorageBuffer, t_buf);
    let t_p_u32 = b.type_pointer(None, spirv::StorageClass::StorageBuffer, t_u32);
    let v_buf = b.variable(t_p_buf, None, spirv::StorageClass::StorageBuffer, None);
    b.decorate(v_buf, spirv::Decoration::DescriptorSet, [Operand::LiteralBit32(0)]);
    b.decorate(v_buf, spirv::Decoration::Binding, [Operand::LiteralBit32(0)]);
    let t_p_in_v3u = b.type_pointer(None, spirv::StorageClass::Input, t_v3u);
    let t_p_in_u32 = b.type_pointer(None, spirv::StorageClass::Input, t_u32);
    let v_wid = b.variable(t_p_in_v3u, None, spirv::StorageClass::Input, None);
    let v_lix = b.variable(t_p_in_u32, None, spirv::StorageClass::Input, None);
    b.decorate(v_wid, spirv::Decoration::BuiltIn, [Operand::BuiltIn(spirv::BuiltIn::WorkgroupId)]);
    b.decorate(v_lix, spirv::Decoration::BuiltIn, [Operand::BuiltIn(spirv::BuiltIn::LocalInvocationIndex)]);
    let c0 = b.constant_bit32(t_u32, 0);
    let c1 = b.constant_bit32(t_u32, 1);
    let c8 = b.constant_bit32(t_u32, 8);
    let f = b.begin_function(t_void, None, spirv::FunctionControl::NONE, t_fn).unwrap();
    b.begin_block(None).unwrap();
    let wid = b.load(t_v3u, None, v_wid, None, []).unwrap();
    let group = b.composite_extract(t_u32, None, wid, [0]).unwrap();
    let lane = b.load(t_u32, None, v_lix, None, []).unwrap();
    let p_ctr = b.access_chain(t_p_u32, None, v_buf, [c0]).unwrap();
    // The returned atomic add: scope Device (1), semantics relaxed (0).
    let old = b.atomic_i_add(t_u32, None, p_ctr, c1, c0, c1).unwrap();
    let id = {
        let g = b.shift_left_logical(t_u32, None, group, c8).unwrap();
        b.bitwise_or(t_u32, None, g, lane).unwrap()
    };
    let p_out = b.access_chain(t_p_u32, None, v_buf, [c1, old]).unwrap();
    b.store(p_out, id, None, []).unwrap();
    b.ret().unwrap();
    b.end_function().unwrap();
    b.entry_point(spirv::ExecutionModel::GLCompute, f, "main", [v_buf, v_wid, v_lix]);
    b.execution_mode(f, spirv::ExecutionMode::LocalSize, [LANES, 1, 1]);
    b.module().assemble()
}

#[test]
#[ignore]
fn rl_probe4_order() {
    let root = probe_output_root(ROUND4_OUTPUT_ROOT_DEFAULT, std::env::var_os(OUTPUT_ROOT_ENV));
    std::fs::create_dir_all(&root).unwrap();
    let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs();
    let dir = root.join(format!("order-{stamp}"));
    std::fs::create_dir(&dir).unwrap();
    let r = unsafe { run_order(&dir) };
    match r {
        Ok(()) => {}
        Err(e) => println!("ORDER4 FAILED: {e} (the order is not proven)"),
    }
}

unsafe fn run_order(dir: &Path) -> R<()> {
    let cx = Ctx::new()?;
    println!("order probe: {}", cx.info);
    let Some((smin, smax)) = cx.subgroup else { return Err("VK_EXT_subgroup_size_control with full subgroups is not available: wave 64 cannot be required".into()) };
    println!("subgroup sizes {smin}..{smax}; required: 64, full subgroups, local size {LANES}, {GROUPS} groups");
    if !(smin <= 64 && 64 <= smax) {
        return Err(format!("wave 64 is not offered ({smin}..{smax})"));
    }
    let dev = &cx.dev;
    let stages = vk::ShaderStageFlags::COMPUTE;
    let l0 = [vk::DescriptorSetLayoutBinding::default().binding(0).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1).stage_flags(stages)];
    let sl0 = ve(dev.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().flags(vk::DescriptorSetLayoutCreateFlags::DESCRIPTOR_BUFFER_EXT).bindings(&l0), None), "dsl")?;
    let sls = [sl0];
    let pl = ve(dev.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&sls), None), "pipeline layout")?;
    let code = build_order_shader();
    if let Ok(val) = std::env::var("RL_SPIRV_VAL") {
        let p = std::env::temp_dir().join(format!("rlprobe4-order-{}.spv", std::process::id()));
        std::fs::write(&p, words_bytes(&code)).ok();
        let o = std::process::Command::new(&val).args(["--target-env", "vulkan1.3"]).arg(&p).output();
        let _ = std::fs::remove_file(&p);
        println!("spirv-val order shader: {:?}", o.map(|o| (o.status.code(), String::from_utf8_lossy(&o.stderr).to_string())));
    }
    let sm = ve(dev.work_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None, Site::Test), "shader module")?;
    let mut req = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default().required_subgroup_size(64);
    let stage = vk::PipelineShaderStageCreateInfo::default().stage(stages).module(sm).name(c"main").flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS).push_next(&mut req);
    let ci = [vk::ComputePipelineCreateInfo::default().flags(vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT).stage(stage).layout(pl)];
    let pipe = dev.work_compute_pipelines(vk::PipelineCache::null(), &ci, None, Site::Test).map_err(|(_, e)| format!("create_compute_pipelines: {e:?}"))?[0];
    dev.destroy_shader_module(sm, None);
    let n = (GROUPS * LANES) as usize;
    let sbuf = cx.buf(((1 + n) * 4) as u64, vk::BufferUsageFlags::STORAGE_BUFFER, true)?;
    let set_size = align_up(cx.db.get_descriptor_set_layout_size(sl0), cx.desc_align);
    let set_off = cx.db.get_descriptor_set_layout_binding_offset(sl0, 0);
    let dbuf = cx.buf(set_size.max(4096), vk::BufferUsageFlags::RESOURCE_DESCRIPTOR_BUFFER_EXT, true)?;
    let ai = vk::DescriptorAddressInfoEXT::default().address(sbuf.addr).range(sbuf.size).format(vk::Format::UNDEFINED);
    let gi = vk::DescriptorGetInfoEXT::default().ty(vk::DescriptorType::STORAGE_BUFFER).data(vk::DescriptorDataEXT { p_storage_buffer: &ai });
    let mut sb = vec![0u8; cx.sz_sbuf];
    cx.db.get_descriptor(&gi, &mut sb);
    std::ptr::copy_nonoverlapping(sb.as_ptr(), dbuf.ptr.add(set_off as usize), sb.len());
    let mut maps: Vec<Vec<u32>> = Vec::new();
    for run in 0..RUNS {
        std::ptr::write_bytes(sbuf.ptr, 0xFF, sbuf.size as usize);
        std::ptr::write_bytes(sbuf.ptr, 0, 4);
        cx.submit(|cb| {
            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe);
            let bi = [vk::DescriptorBufferBindingInfoEXT::default().address(dbuf.addr).usage(vk::BufferUsageFlags::RESOURCE_DESCRIPTOR_BUFFER_EXT)];
            cx.db.cmd_bind_descriptor_buffers(cb, &bi);
            cx.db.cmd_set_descriptor_buffer_offsets(cb, vk::PipelineBindPoint::COMPUTE, pl, 0, &[0], &[0]);
            dev.cmd_dispatch(cb, GROUPS, 1, 1);
        })?;
        let w: &[u32] = std::slice::from_raw_parts(sbuf.ptr as *const u32, 1 + n);
        if w[0] != n as u32 {
            return Err(format!("run {run}: the counter ended at {} of {n}", w[0]));
        }
        let m: Vec<u32> = w[1..].to_vec();
        let mut seen = vec![false; (GROUPS << 8 | 0xFF) as usize + 1];
        for &id in &m {
            if id == u32::MAX || (id >> 8) >= GROUPS || (id & 0xFF) >= LANES || std::mem::replace(&mut seen[id as usize], true) {
                return Err(format!("run {run}: slot map is not a permutation of (group, lane)"));
            }
        }
        maps.push(m);
    }
    let mut distinct: Vec<(Vec<u32>, usize)> = Vec::new();
    for m in &maps {
        match distinct.iter_mut().find(|(d, _)| d == m) {
            Some((_, c)) => *c += 1,
            None => distinct.push((m.clone(), 1)),
        }
    }
    // The wave order of each distinct map: the group of each block of 64 slots (lanes of one wave are consecutive when
    // the adds of a wave are issued together).
    let wave_order = |m: &Vec<u32>| -> Vec<u32> { (0..GROUPS as usize).map(|k| m[k * LANES as usize] >> 8).collect() };
    let blocks_whole = |m: &Vec<u32>| (0..GROUPS as usize).all(|k| (0..LANES as usize).all(|j| m[k * LANES as usize + j] >> 8 == m[k * LANES as usize] >> 8));
    println!("ORDER4 runs {RUNS}, groups {GROUPS}, lanes {LANES}: {} distinct slot-to-id maps", distinct.len());
    for (i, (m, c)) in distinct.iter().take(8).enumerate() {
        println!("  map {i}: {c} runs, waves whole in slot blocks {}, group of each slot block {:?}, first lanes {:?}", blocks_whole(m), wave_order(m), &m[..8].iter().map(|x| x & 0xFF).collect::<Vec<_>>());
    }
    let first: &Vec<u32> = &maps[0];
    let differ_from_first = maps.iter().filter(|m| *m != first).count();
    println!("ORDER4 runs whose map differs from run 0: {differ_from_first} of {RUNS}");
    println!("ORDER4 PROVEN (the slot-to-id map differs between runs, so launch order does not fix the order of returned atomics): {}", distinct.len() > 1);
    let mut text = String::new();
    for (i, (m, c)) in distinct.iter().enumerate() {
        text.push_str(&format!("map {i} runs {c}: {}\n", m.iter().map(|x| format!("{:x}.{:x}", x >> 8, x & 0xFF)).collect::<Vec<_>>().join(" ")));
    }
    std::fs::write(dir.join("distinct-maps.txt"), text).ok();
    dev.destroy_pipeline(pipe, None);
    dev.destroy_pipeline_layout(pl, None);
    dev.destroy_descriptor_set_layout(sl0, None);
    cx.free_buf(sbuf);
    cx.free_buf(dbuf);
    dev.destroy_command_pool(cx.pool, None);
    dev.destroy_device(None);
    cx.inst.destroy_instance(None);
    Ok(())
}
