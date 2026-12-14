//! Exercise the same compute transformation on the device and read each invocation's output.

#[path = "../../../../rdna/src/translate/roll.rs"]
mod roll;

use super::{Buf, PAGE, Recording, device, gvk, vk};
use rspirv::binary::Assemble;
use rspirv::dr::{Builder, Module, Operand};
use rspirv::spirv::*;

const COPIES: u32 = 9;
const BODY_ADDS: u32 = 1024;
const LANES: u32 = 32;
const GROUPS: u32 = 2;
const POISON: u8 = 0xa5;

fn fixture() -> (Module, Word, Word, Word) {
    let lit = Operand::LiteralBit32;
    let mut b = Builder::new();
    b.set_version(1, 3);
    b.capability(Capability::Shader);
    b.capability(Capability::Int64);
    b.capability(Capability::PhysicalStorageBufferAddresses);
    b.extension("SPV_KHR_physical_storage_buffer");
    b.memory_model(AddressingModel::PhysicalStorageBuffer64, MemoryModel::GLSL450);
    let void = b.type_void();
    let uint = b.type_int(32, 0);
    let u64t = b.type_int(64, 0);
    let boolean = b.type_bool();
    let v3 = b.type_vector(uint, 3);
    let reg_ptr = b.type_pointer(None, StorageClass::Function, uint);
    let output_ptr = b.type_pointer(None, StorageClass::PhysicalStorageBuffer, uint);
    let pc = b.type_struct([u64t]);
    b.decorate(pc, Decoration::Block, []);
    b.member_decorate(pc, 0, Decoration::Offset, [lit(0)]);
    let p_pc = b.type_pointer(None, StorageClass::PushConstant, pc);
    let p_pc64 = b.type_pointer(None, StorageClass::PushConstant, u64t);
    let p_in = b.type_pointer(None, StorageClass::Input, v3);
    let gid = b.variable(p_in, None, StorageClass::Input, None);
    b.decorate(gid, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::GlobalInvocationId)]);
    let pcv = b.variable(p_pc, None, StorageClass::PushConstant, None);
    let zero = b.constant_bit32(uint, 0);
    let one = b.constant_bit32(uint, 1);
    let three = b.constant_bit32(uint, 3);
    let stride = b.constant_bit64(u64t, 4);
    let ft = b.type_function(void, []);
    let entry = b.begin_function(void, None, FunctionControl::NONE, ft).unwrap();
    b.entry_point(ExecutionModel::GLCompute, entry, "main", [gid]);
    b.execution_mode(entry, ExecutionMode::LocalSize, [LANES, 1, 1]);
    b.begin_block(None).unwrap();
    let acc = b.variable(reg_ptr, None, StorageClass::Function, None);
    let iteration = b.variable(reg_ptr, None, StorageClass::Function, None);
    let parameter = b.variable(reg_ptr, None, StorageClass::Function, None);
    let ids = b.load(v3, None, gid, None, []).unwrap();
    let lane = b.composite_extract(uint, None, ids, [0]).unwrap();
    let remainder = b.bitwise_and(uint, None, lane, three).unwrap();
    let trips = b.i_add(uint, None, remainder, one).unwrap();
    b.store(acc, lane, None, []).unwrap();
    b.store(iteration, zero, None, []).unwrap();

    for n in 0..COPIES {
        let (head, body, cont, done) = (b.id(), b.id(), b.id(), b.id());
        let change = b.constant_bit32(uint, 100 + 7 * n);
        b.branch(head).unwrap();
        b.begin_block(Some(head)).unwrap();
        b.loop_merge(done, cont, LoopControl::NONE, []).unwrap();
        b.branch(body).unwrap();
        b.begin_block(Some(body)).unwrap();
        // The literal changes between copies. Read it through a simulated scalar register.
        b.store(parameter, change, None, []).unwrap();
        let delta = b.load(uint, None, parameter, None, []).unwrap();
        let old = b.load(uint, None, acc, None, []).unwrap();
        let mut result = b.i_mul(uint, None, old, three).unwrap();
        for _ in 0..BODY_ADDS {
            result = b.i_add(uint, None, result, one).unwrap();
        }
        let result = b.i_add(uint, None, result, delta).unwrap();
        b.store(acc, result, None, []).unwrap();
        b.branch(cont).unwrap();
        b.begin_block(Some(cont)).unwrap();
        let i = b.load(uint, None, iteration, None, []).unwrap();
        let next = b.i_add(uint, None, i, one).unwrap();
        b.store(iteration, next, None, []).unwrap();
        let again = b.u_less_than(boolean, None, next, trips).unwrap();
        b.branch_conditional(again, head, done, []).unwrap();
        b.begin_block(Some(done)).unwrap();
        b.store(iteration, zero, None, []).unwrap();
    }

    let field = b.access_chain(p_pc64, None, pcv, [zero]).unwrap();
    let base = b.load(u64t, None, field, None, []).unwrap();
    let index = b.u_convert(u64t, None, lane).unwrap();
    let offset = b.i_mul(u64t, None, index, stride).unwrap();
    let addr = b.i_add(u64t, None, base, offset).unwrap();
    let output = b.convert_u_to_ptr(output_ptr, None, addr).unwrap();
    let result = b.load(uint, None, acc, None, []).unwrap();
    b.store(output, result, Some(MemoryAccess::ALIGNED), [lit(4)]).unwrap();
    b.ret().unwrap();
    b.end_function().unwrap();

    let mut module = b.module();
    // Unused IDs are allowed. Cover the production threshold with a small module.
    module.header.as_mut().unwrap().bound = 65_536;
    (module, entry, uint, boolean)
}

fn dispatch(c: &gvk::Ctx, words: &[u32]) -> Vec<u8> {
    let out = Buf::new(POISON);
    let record = Recording::begin(c);
    let d = &c.device;
    unsafe {
        let ranges = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).size(8)];
        let layout = d
            .create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&ranges), None)
            .expect("roll test layout");
        let module = d
            .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(words), None)
            .expect("roll test shader module");
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(c"main");
        let info = vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout);
        let pipe = d
            .create_compute_pipelines(vk::PipelineCache::null(), &[info], None)
            .map_err(|(_, e)| e)
            .expect("roll test compute pipeline")[0];
        d.cmd_bind_pipeline(record.cb, vk::PipelineBindPoint::COMPUTE, pipe);
        d.cmd_push_constants(record.cb, layout, vk::ShaderStageFlags::COMPUTE, 0, &out.addr.to_le_bytes());
        d.cmd_dispatch(record.cb, GROUPS, 1, 1);
        let barrier = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags::HOST_READ);
        d.cmd_pipeline_barrier(
            record.cb,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::PipelineStageFlags::HOST,
            vk::DependencyFlags::empty(),
            &[barrier],
            &[],
            &[],
        );
        record.submit(c);
        record.finish(c);
        d.destroy_pipeline(pipe, None);
        d.destroy_shader_module(module, None);
        d.destroy_pipeline_layout(layout, None);
    }
    out.read()
}

#[test]
#[ignore = "requires a Vulkan device with buffer device addresses"]
fn rolled_compute_matches_unrolled_device_output() {
    let _device = crate::mem::test_state::DEVICE.lock();
    let c = device().expect("Vulkan device with buffer device addresses");
    let (mut module, entry, uint, boolean) = fixture();
    let baseline = module.assemble();
    roll::compute(&mut module, entry, uint, boolean, 0, [None; 3]);
    let candidate = module.assemble();
    assert!(candidate.len() * 2 < baseline.len());
    let loops: Vec<_> = module.all_inst_iter().filter(|i| i.class.opcode == Op::LoopMerge).collect();
    assert_eq!(loops.len(), 3, "outer loop, retained inner loop and unrolled tail");
    assert_eq!(loops[0].operands[2], Operand::LoopControl(LoopControl::DONT_UNROLL));

    let before = dispatch(c, &baseline);
    let after = dispatch(c, &candidate);
    let mut expected = vec![POISON; PAGE];
    for lane in 0..LANES * GROUPS {
        let mut acc = lane;
        for n in 0..COPIES {
            for _ in 0..1 + lane % 4 {
                acc = acc.wrapping_mul(3).wrapping_add(BODY_ADDS + 100 + 7 * n);
            }
        }
        let offset = lane as usize * 4;
        expected[offset..offset + 4].copy_from_slice(&acc.to_le_bytes());
    }
    assert_eq!(before, expected, "unrolled output versus CPU reference");
    assert_eq!(after, before, "rolled output versus unrolled device output");
    println!(
        "rolled {} to {} SPIR-V words, {} lane results match",
        baseline.len(),
        candidate.len(),
        LANES * GROUPS
    );
}

const GUARD_COPIES: u32 = 9;
const GUARD_BASE: u32 = 200;
const GUARD_STEP: u32 = 11;
const ARM_MASK: u32 = 0x1000;
const SUCCESS_TAIL: u32 = 0x2345_6789;

fn nested_guard_fixture() -> (Module, Word, Word, Word) {
    let lit = Operand::LiteralBit32;
    let mut b = Builder::new();
    b.set_version(1, 3);
    b.capability(Capability::Shader);
    b.capability(Capability::Int64);
    b.capability(Capability::PhysicalStorageBufferAddresses);
    b.extension("SPV_KHR_physical_storage_buffer");
    b.memory_model(AddressingModel::PhysicalStorageBuffer64, MemoryModel::GLSL450);
    let void = b.type_void();
    let uint = b.type_int(32, 0);
    let u64t = b.type_int(64, 0);
    let boolean = b.type_bool();
    let v3 = b.type_vector(uint, 3);
    let reg_ptr = b.type_pointer(None, StorageClass::Function, uint);
    let output_ptr = b.type_pointer(None, StorageClass::PhysicalStorageBuffer, uint);
    let pc = b.type_struct([u64t]);
    b.decorate(pc, Decoration::Block, []);
    b.member_decorate(pc, 0, Decoration::Offset, [lit(0)]);
    let p_pc = b.type_pointer(None, StorageClass::PushConstant, pc);
    let p_pc64 = b.type_pointer(None, StorageClass::PushConstant, u64t);
    let p_in = b.type_pointer(None, StorageClass::Input, v3);
    let gid = b.variable(p_in, None, StorageClass::Input, None);
    b.decorate(
        gid,
        Decoration::BuiltIn,
        [Operand::BuiltIn(BuiltIn::GlobalInvocationId)],
    );
    let pcv = b.variable(p_pc, None, StorageClass::PushConstant, None);
    let zero = b.constant_bit32(uint, 0);
    let one = b.constant_bit32(uint, 1);
    let two = b.constant_bit32(uint, 2);
    let three = b.constant_bit32(uint, 3);
    let four = b.constant_bit32(uint, 4);
    let eight = b.constant_bit32(uint, 8);
    let sixteen = b.constant_bit32(uint, 16);
    let prefix_count = b.constant_bit32(uint, GUARD_COPIES);
    let guard_base = b.constant_bit32(uint, GUARD_BASE);
    let guard_step = b.constant_bit32(uint, GUARD_STEP);
    let arm_mask = b.constant_bit32(uint, ARM_MASK);
    let tail_value = b.constant_bit32(uint, SUCCESS_TAIL);
    let tail_literal = b.constant_bit32(uint, GUARD_BASE + GUARD_STEP * GUARD_COPIES);
    let stride = b.constant_bit64(u64t, 4);
    let ft = b.type_function(void, []);
    let entry = b.begin_function(void, None, FunctionControl::NONE, ft).unwrap();
    b.entry_point(ExecutionModel::GLCompute, entry, "main", [gid]);
    b.execution_mode(entry, ExecutionMode::LocalSize, [LANES, 1, 1]);
    b.begin_block(None).unwrap();
    let acc = b.variable(reg_ptr, None, StorageClass::Function, None);
    let iteration = b.variable(reg_ptr, None, StorageClass::Function, None);
    let parameter = b.variable(reg_ptr, None, StorageClass::Function, None);
    let guard_value = b.variable(reg_ptr, None, StorageClass::Function, None);
    let completed = b.variable(reg_ptr, None, StorageClass::Function, None);
    let tail_guard = b.variable(reg_ptr, None, StorageClass::Function, None);
    let ids = b.load(v3, None, gid, None, []).unwrap();
    let lane = b.composite_extract(uint, None, ids, [0]).unwrap();

    // Mix first, middle and last prefix failures with both outcomes of the tail.
    let kind = b.bitwise_and(uint, None, lane, three).unwrap();
    let fail_first = b.i_equal(boolean, None, kind, zero).unwrap();
    let fail_middle = b.i_equal(boolean, None, kind, one).unwrap();
    let fail_last = b.i_equal(boolean, None, kind, two).unwrap();
    let tail_bit = b.bitwise_and(uint, None, lane, four).unwrap();
    let pass_tail = b.i_not_equal(boolean, None, tail_bit, zero).unwrap();
    let stop = b.select(uint, None, fail_last, eight, prefix_count).unwrap();
    let stop = b.select(uint, None, fail_middle, four, stop).unwrap();
    let stop = b.select(uint, None, fail_first, zero, stop).unwrap();

    let group_of_eight = b.shift_right_logical(uint, None, lane, three).unwrap();
    let extra_trips = b.bitwise_and(uint, None, group_of_eight, three).unwrap();
    let trips = b.i_add(uint, None, extra_trips, one).unwrap();
    let arm_bit = b.bitwise_and(uint, None, lane, eight).unwrap();
    let take_arm = b.i_not_equal(boolean, None, arm_bit, zero).unwrap();
    let seed_bit = b.bitwise_and(uint, None, lane, sixteen).unwrap();
    let change_seed = b.i_not_equal(boolean, None, seed_bit, zero).unwrap();
    let initial_guard = b.select(uint, None, fail_first, zero, guard_base).unwrap();
    // Independent of prefix state so a failed guard incorrectly reaching the tail can leave a mark.
    let tail_selector = b.select(uint, None, pass_tail, tail_literal, zero).unwrap();
    b.store(tail_guard, tail_selector, None, []).unwrap();
    b.store(guard_value, initial_guard, None, []).unwrap();
    b.store(completed, zero, None, []).unwrap();
    b.store(iteration, zero, None, []).unwrap();
    b.store(acc, lane, None, []).unwrap();

    let guards: Vec<_> = (0..=GUARD_COPIES).map(|_| b.id()).collect();
    let exits: Vec<_> = (0..=GUARD_COPIES).map(|_| b.id()).collect();
    let (seed_block, output_block) = (b.id(), b.id());
    b.selection_merge(guards[0], SelectionControl::NONE).unwrap();
    b.branch_conditional(change_seed, seed_block, guards[0], []).unwrap();
    b.begin_block(Some(seed_block)).unwrap();
    let seeded = b.i_add(uint, None, lane, one).unwrap();
    b.store(acc, seeded, None, []).unwrap();
    b.branch(guards[0]).unwrap();

    for n in 0..GUARD_COPIES {
        let index = n as usize;
        let (enter, head, body, cont, done, arm) = (b.id(), b.id(), b.id(), b.id(), b.id(), b.id());
        let guard_literal = b.constant_bit32(uint, GUARD_BASE + GUARD_STEP * n);
        let change = b.constant_bit32(uint, 100 + 7 * n);
        b.begin_block(Some(guards[index])).unwrap();
        let live_guard = b.load(uint, None, guard_value, None, []).unwrap();
        let passes = b.i_equal(boolean, None, live_guard, guard_literal).unwrap();
        b.selection_merge(exits[index], SelectionControl::NONE).unwrap();
        b.branch_conditional(passes, enter, exits[index], []).unwrap();
        b.begin_block(Some(enter)).unwrap();
        b.branch(head).unwrap();

        b.begin_block(Some(head)).unwrap();
        b.loop_merge(done, cont, LoopControl::NONE, []).unwrap();
        b.branch(body).unwrap();
        b.begin_block(Some(body)).unwrap();
        b.store(parameter, change, None, []).unwrap();
        let delta = b.load(uint, None, parameter, None, []).unwrap();
        let old = b.load(uint, None, acc, None, []).unwrap();
        let mut result = b.i_mul(uint, None, old, three).unwrap();
        for _ in 0..BODY_ADDS {
            result = b.i_add(uint, None, result, one).unwrap();
        }
        let result = b.i_add(uint, None, result, delta).unwrap();
        b.store(acc, result, None, []).unwrap();
        b.branch(cont).unwrap();
        b.begin_block(Some(cont)).unwrap();
        let i = b.load(uint, None, iteration, None, []).unwrap();
        let next = b.i_add(uint, None, i, one).unwrap();
        b.store(iteration, next, None, []).unwrap();
        let again = b.u_less_than(boolean, None, next, trips).unwrap();
        b.branch_conditional(again, head, done, []).unwrap();

        b.begin_block(Some(done)).unwrap();
        b.store(iteration, zero, None, []).unwrap();
        let count = b.load(uint, None, completed, None, []).unwrap();
        let count = b.i_add(uint, None, count, one).unwrap();
        b.store(completed, count, None, []).unwrap();
        let pass_next = b.u_less_than(boolean, None, count, stop).unwrap();
        let next_guard = b.i_add(uint, None, live_guard, guard_step).unwrap();
        let next_guard = b.select(uint, None, pass_next, next_guard, zero).unwrap();
        b.store(guard_value, next_guard, None, []).unwrap();
        let next_guard_label = guards[index + 1];
        b.selection_merge(next_guard_label, SelectionControl::NONE).unwrap();
        b.branch_conditional(take_arm, arm, next_guard_label, []).unwrap();
        b.begin_block(Some(arm)).unwrap();
        let old = b.load(uint, None, acc, None, []).unwrap();
        let marked = b.bitwise_xor(uint, None, old, arm_mask).unwrap();
        b.store(acc, marked, None, []).unwrap();
        b.branch(next_guard_label).unwrap();
    }

    // The retained tail has its own guard and a distinct effect when it runs.
    let tail = GUARD_COPIES as usize;
    let tail_block = b.id();
    b.begin_block(Some(guards[tail])).unwrap();
    let live_guard = b.load(uint, None, tail_guard, None, []).unwrap();
    let takes_tail = b.i_equal(boolean, None, live_guard, tail_literal).unwrap();
    b.selection_merge(exits[tail], SelectionControl::NONE).unwrap();
    b.branch_conditional(takes_tail, tail_block, exits[tail], []).unwrap();
    b.begin_block(Some(tail_block)).unwrap();
    let old = b.load(uint, None, acc, None, []).unwrap();
    let with_tail = b.bitwise_xor(uint, None, old, tail_value).unwrap();
    b.store(acc, with_tail, None, []).unwrap();
    b.branch(exits[tail]).unwrap();
    for n in (0..=tail).rev() {
        b.begin_block(Some(exits[n])).unwrap();
        b.branch(if n == 0 { output_block } else { exits[n - 1] }).unwrap();
    }

    b.begin_block(Some(output_block)).unwrap();
    let field = b.access_chain(p_pc64, None, pcv, [zero]).unwrap();
    let base = b.load(u64t, None, field, None, []).unwrap();
    let index = b.u_convert(u64t, None, lane).unwrap();
    let offset = b.i_mul(u64t, None, index, stride).unwrap();
    let addr = b.i_add(u64t, None, base, offset).unwrap();
    let output = b.convert_u_to_ptr(output_ptr, None, addr).unwrap();
    let result = b.load(uint, None, acc, None, []).unwrap();
    b.store(output, result, Some(MemoryAccess::ALIGNED), [lit(4)]).unwrap();
    b.ret().unwrap();
    b.end_function().unwrap();

    let mut module = b.module();
    module.header.as_mut().unwrap().bound = 65_536;
    (module, entry, uint, boolean)
}

#[test]
#[ignore = "requires a Vulkan device with buffer device addresses"]
fn rolled_nested_guards_match_device_output() {
    let _device = crate::mem::test_state::DEVICE.lock();
    let (mut module, entry, uint, boolean) = nested_guard_fixture();
    let baseline = module.assemble();
    roll::compute(&mut module, entry, uint, boolean, 0, [None; 3]);
    let candidate = module.assemble();
    assert!(
        candidate.len() * 2 < baseline.len(),
        "{} to {} words",
        baseline.len(),
        candidate.len()
    );
    let loops: Vec<_> = module
        .all_inst_iter()
        .filter(|i| i.class.opcode == Op::LoopMerge)
        .collect();
    assert_eq!(loops.len(), 2, "outer guard loop and one retained inner loop");
    assert_eq!(loops[0].operands[2], Operand::LoopControl(LoopControl::DONT_UNROLL));

    let c = device().expect("Vulkan device with buffer device addresses");
    let before = dispatch(c, &baseline);
    let after = dispatch(c, &candidate);
    for lane in 0..LANES * GROUPS {
        let (prefix, tail) = match lane % 8 {
            0 | 4 => (0, false),
            1 | 5 => (4, false),
            2 | 6 => (8, false),
            3 => (GUARD_COPIES, false),
            7 => (GUARD_COPIES, true),
            _ => unreachable!(),
        };
        let mut acc = lane + (lane / 16) % 2;
        for n in 0..prefix {
            for _ in 0..1 + (lane / 8) % 4 {
                acc = acc.wrapping_mul(3).wrapping_add(BODY_ADDS + 100 + 7 * n);
            }
            if (lane / 8) % 2 == 1 {
                acc ^= ARM_MASK;
            }
        }
        if tail {
            acc ^= SUCCESS_TAIL;
        }
        let offset = lane as usize * 4;
        let original_lane = &before[offset..offset + 4];
        let rolled_lane = &after[offset..offset + 4];
        let expected_lane = acc.to_le_bytes();
        assert_eq!(
            original_lane,
            &expected_lane[..],
            "original guard result for lane {lane}"
        );
        assert_eq!(rolled_lane, original_lane, "rolled guard result for lane {lane}");
    }
    let sentinel_start = (LANES * GROUPS) as usize * 4;
    assert!(
        before[sentinel_start..].iter().all(|&byte| byte == POISON),
        "original sentinel"
    );
    assert!(
        after[sentinel_start..].iter().all(|&byte| byte == POISON),
        "rolled sentinel"
    );
    println!(
        "rolled nested guards from {} to {} SPIR-V words, {} lane results and sentinel match",
        baseline.len(),
        candidate.len(),
        LANES * GROUPS
    );
}

const VOTE_SLOTS: u32 = 3;
const VOTE_MODES: u32 = 5;
const VOTE_SCALE: u32 = 97;

fn workgroup_vote_fixture() -> (Module, Word, Word, Word) {
    let lit = Operand::LiteralBit32;
    let mut b = Builder::new();
    b.set_version(1, 3);
    b.capability(Capability::Shader);
    b.capability(Capability::Int64);
    b.capability(Capability::PhysicalStorageBufferAddresses);
    b.extension("SPV_KHR_physical_storage_buffer");
    b.memory_model(
        AddressingModel::PhysicalStorageBuffer64,
        MemoryModel::GLSL450,
    );
    let void = b.type_void();
    let uint = b.type_int(32, 0);
    let u64t = b.type_int(64, 0);
    let boolean = b.type_bool();
    let v3 = b.type_vector(uint, 3);
    let reg_ptr = b.type_pointer(None, StorageClass::Function, uint);
    let output_ptr = b.type_pointer(None, StorageClass::PhysicalStorageBuffer, uint);
    let pc = b.type_struct([u64t]);
    b.decorate(pc, Decoration::Block, []);
    b.member_decorate(pc, 0, Decoration::Offset, [lit(0)]);
    let p_pc = b.type_pointer(None, StorageClass::PushConstant, pc);
    let p_pc64 = b.type_pointer(None, StorageClass::PushConstant, u64t);
    let p_in = b.type_pointer(None, StorageClass::Input, v3);
    let gid = b.variable(p_in, None, StorageClass::Input, None);
    b.decorate(
        gid,
        Decoration::BuiltIn,
        [Operand::BuiltIn(BuiltIn::GlobalInvocationId)],
    );
    let pcv = b.variable(p_pc, None, StorageClass::PushConstant, None);
    let zero = b.constant_bit32(uint, 0);
    let one = b.constant_bit32(uint, 1);
    let two = b.constant_bit32(uint, 2);
    let slot_count = b.constant_bit32(uint, VOTE_SLOTS);
    let mode_count = b.constant_bit32(uint, VOTE_MODES);
    let scale = b.constant_bit32(uint, VOTE_SCALE);
    let lane_count = b.constant_bit32(uint, LANES);
    let stride = b.constant_bit64(u64t, 4);
    let wg = b.constant_bit32(uint, Scope::Workgroup as u32);
    let order = b.constant_bit32(
        uint,
        (MemorySemantics::ACQUIRE_RELEASE | MemorySemantics::WORKGROUP_MEMORY).bits(),
    );
    let slots_type = b.type_array(uint, slot_count);
    let p_slots = b.type_pointer(None, StorageClass::Workgroup, slots_type);
    let p_vote = b.type_pointer(None, StorageClass::Workgroup, uint);
    let slots = b.variable(p_slots, None, StorageClass::Workgroup, None);
    let ft = b.type_function(void, []);
    let entry = b
        .begin_function(void, None, FunctionControl::NONE, ft)
        .unwrap();
    b.entry_point(ExecutionModel::GLCompute, entry, "main", [gid]);
    b.execution_mode(entry, ExecutionMode::LocalSize, [LANES, 1, 1]);
    b.begin_block(None).unwrap();
    let acc = b.variable(reg_ptr, None, StorageClass::Function, None);
    let iteration = b.variable(reg_ptr, None, StorageClass::Function, None);
    let parameter = b.variable(reg_ptr, None, StorageClass::Function, None);
    let counter = b.variable(reg_ptr, None, StorageClass::Function, None);
    let ids = b.load(v3, None, gid, None, []).unwrap();
    let lane = b.composite_extract(uint, None, ids, [0]).unwrap();
    let local = b.u_mod(uint, None, lane, lane_count).unwrap();
    let group = b.u_div(uint, None, lane, lane_count).unwrap();
    let first = b.i_equal(boolean, None, local, zero).unwrap();
    let low_bit = b.bitwise_and(uint, None, local, one).unwrap();
    let odd = b.i_not_equal(boolean, None, low_bit, zero).unwrap();
    b.store(acc, lane, None, []).unwrap();
    b.store(iteration, zero, None, []).unwrap();
    b.store(counter, zero, None, []).unwrap();

    let (init, ready) = (b.id(), b.id());
    b.selection_merge(ready, SelectionControl::NONE).unwrap();
    b.branch_conditional(first, init, ready, []).unwrap();
    b.begin_block(Some(init)).unwrap();
    for index in [zero, one, two] {
        let p = b.access_chain(p_vote, None, slots, [index]).unwrap();
        b.store(p, zero, None, []).unwrap();
    }
    b.branch(ready).unwrap();
    b.begin_block(Some(ready)).unwrap();
    b.control_barrier(wg, wg, order).unwrap();

    for n in 0..COPIES {
        let (head, body, cont, done) = (b.id(), b.id(), b.id(), b.id());
        let copy = b.constant_bit32(uint, n);
        b.branch(head).unwrap();
        b.begin_block(Some(head)).unwrap();
        b.loop_merge(done, cont, LoopControl::NONE, []).unwrap();
        b.branch(body).unwrap();
        b.begin_block(Some(body)).unwrap();
        b.store(parameter, copy, None, []).unwrap();
        let copy = b.load(uint, None, parameter, None, []).unwrap();
        let i = b.load(uint, None, iteration, None, []).unwrap();
        let group_copy = b.i_add(uint, None, group, copy).unwrap();
        let round = b.i_add(uint, None, group_copy, i).unwrap();
        let mode = b.u_mod(uint, None, round, mode_count).unwrap();
        let enabled = b.i_not_equal(boolean, None, mode, zero).unwrap();
        let all = b.i_equal(boolean, None, mode, one).unwrap();
        let selected = b.logical_or(boolean, None, all, odd).unwrap();
        let wants_vote = b.logical_and(boolean, None, enabled, selected).unwrap();

        let slot = b.load(uint, None, counter, None, []).unwrap();
        let next_slot = b.i_add(uint, None, slot, one).unwrap();
        let next_slot = b.u_mod(uint, None, next_slot, slot_count).unwrap();
        b.store(counter, next_slot, None, []).unwrap();
        let (set, join) = (b.id(), b.id());
        b.selection_merge(join, SelectionControl::NONE).unwrap();
        b.branch_conditional(wants_vote, set, join, []).unwrap();
        b.begin_block(Some(set)).unwrap();
        let p = b.access_chain(p_vote, None, slots, [slot]).unwrap();
        b.atomic_or(uint, None, p, wg, zero, one).unwrap();
        b.branch(join).unwrap();
        b.begin_block(Some(join)).unwrap();
        b.control_barrier(wg, wg, order).unwrap();
        let p = b.access_chain(p_vote, None, slots, [slot]).unwrap();
        let vote = b.load(uint, None, p, None, []).unwrap();

        // Clear the previous slot after the barrier orders its readers. A
        // subsequent round passes another barrier before that slot is reused.
        let previous = b.i_add(uint, None, slot, two).unwrap();
        let previous = b.u_mod(uint, None, previous, slot_count).unwrap();
        let (clear, cleared) = (b.id(), b.id());
        b.selection_merge(cleared, SelectionControl::NONE).unwrap();
        b.branch_conditional(first, clear, cleared, []).unwrap();
        b.begin_block(Some(clear)).unwrap();
        let p = b.access_chain(p_vote, None, slots, [previous]).unwrap();
        b.store(p, zero, None, []).unwrap();
        b.branch(cleared).unwrap();
        b.begin_block(Some(cleared)).unwrap();

        let old = b.load(uint, None, acc, None, []).unwrap();
        let mut result = b.i_mul(uint, None, old, slot_count).unwrap();
        for _ in 0..BODY_ADDS {
            result = b.i_add(uint, None, result, one).unwrap();
        }
        let encoded = b.i_mul(uint, None, vote, slot_count).unwrap();
        let encoded = b.i_add(uint, None, encoded, slot).unwrap();
        let encoded = b.i_mul(uint, None, encoded, scale).unwrap();
        let result = b.i_add(uint, None, result, encoded).unwrap();
        let result = b.i_add(uint, None, result, copy).unwrap();
        b.store(acc, result, None, []).unwrap();
        b.branch(cont).unwrap();
        b.begin_block(Some(cont)).unwrap();
        let next = b.i_add(uint, None, i, one).unwrap();
        b.store(iteration, next, None, []).unwrap();
        // The inner back edge is uniform within each workgroup.
        let extra = b.u_mod(uint, None, group_copy, slot_count).unwrap();
        let trips = b.i_add(uint, None, extra, two).unwrap();
        let again = b.u_less_than(boolean, None, next, trips).unwrap();
        b.branch_conditional(again, head, done, []).unwrap();
        b.begin_block(Some(done)).unwrap();
        b.store(iteration, zero, None, []).unwrap();
    }

    let field = b.access_chain(p_pc64, None, pcv, [zero]).unwrap();
    let base = b.load(u64t, None, field, None, []).unwrap();
    let index = b.u_convert(u64t, None, lane).unwrap();
    let offset = b.i_mul(u64t, None, index, stride).unwrap();
    let addr = b.i_add(u64t, None, base, offset).unwrap();
    let output = b.convert_u_to_ptr(output_ptr, None, addr).unwrap();
    let result = b.load(uint, None, acc, None, []).unwrap();
    b.store(output, result, Some(MemoryAccess::ALIGNED), [lit(4)])
        .unwrap();
    b.ret().unwrap();
    b.end_function().unwrap();
    (b.module(), entry, uint, boolean)
}

#[test]
#[ignore = "requires a Vulkan device with buffer device addresses"]
fn rolled_workgroup_votes_match_unrolled_device_output() {
    let _device = crate::mem::test_state::DEVICE.lock();
    let (mut module, entry, uint, boolean) = workgroup_vote_fixture();
    let cold = module.assemble();
    assert!(module.header.as_ref().unwrap().bound < 65_536);
    roll::compute(&mut module, entry, uint, boolean, 0, [None; 3]);
    assert_eq!(module.assemble(), cold, "small shaders skip rolling");

    module.header.as_mut().unwrap().bound = 65_536;
    let baseline = module.assemble();
    let count = |m: &Module, op| m.all_inst_iter().filter(|i| i.class.opcode == op).count();
    assert_eq!(count(&module, Op::AtomicOr), COPIES as usize);
    assert_eq!(count(&module, Op::ControlBarrier), COPIES as usize + 1);
    roll::compute(&mut module, entry, uint, boolean, 0, [None; 3]);
    let candidate = module.assemble();
    assert!(candidate.len() * 2 < baseline.len());
    assert_eq!(
        count(&module, Op::AtomicOr),
        2,
        "rolled vote and retained tail vote"
    );
    assert_eq!(
        count(&module, Op::ControlBarrier),
        3,
        "initialization, rolled vote and tail vote"
    );
    let loops: Vec<_> = module
        .all_inst_iter()
        .filter(|i| i.class.opcode == Op::LoopMerge)
        .collect();
    assert_eq!(
        loops.len(),
        3,
        "outer loop, retained inner loop and unrolled tail"
    );
    assert_eq!(
        loops[0].operands[2],
        Operand::LoopControl(LoopControl::DONT_UNROLL)
    );

    let mut expected = vec![POISON; PAGE];
    for lane in 0..LANES * GROUPS {
        let group = lane / LANES;
        let mut acc = lane;
        let mut rounds = 0;
        for copy in 0..COPIES {
            for i in 0..2 + (group + copy) % VOTE_SLOTS {
                let voters = match (copy + i + group) % VOTE_MODES {
                    0 => 0,
                    1 => LANES,
                    _ => LANES / 2,
                };
                let slot = rounds % VOTE_SLOTS;
                let vote = u32::from(voters != 0);
                let encoded = (slot + VOTE_SLOTS * vote) * VOTE_SCALE;
                acc = acc
                    .wrapping_mul(VOTE_SLOTS)
                    .wrapping_add(BODY_ADDS + encoded + copy);
                rounds += 1;
            }
        }
        let offset = lane as usize * 4;
        expected[offset..offset + 4].copy_from_slice(&acc.to_le_bytes());
    }

    let c = device().expect("Vulkan device with buffer device addresses");
    let before = dispatch(c, &baseline);
    let after = dispatch(c, &candidate);
    assert_eq!(
        before, expected,
        "unrolled workgroup votes versus CPU reference"
    );
    assert_eq!(after, before, "rolled versus unrolled workgroup votes");
    println!(
        "rolled workgroup votes from {} to {} SPIR-V words, {} lane results and sentinel match",
        baseline.len(),
        candidate.len(),
        LANES * GROUPS
    );
}
