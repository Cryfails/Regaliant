//! The indirect arguments' guard on the executor's GPU (`Exec::guard_args`):
//! an indirect command's records copied into a scratch ring by a small
//! compute pass, those whose work is past a limit (groups for a dispatch,
//! vertices times instances for a draw) zeroed there and counted, and the
//! command then reading the copy. It replaces reading every indirect
//! command's records back to the CPU, a submit and a wait each: ~6,500 a
//! frame in the gate once every frame was drawn (NATIVE-FINDINGS.md
//! 2026-11-28 ~08:52).

use super::Exec;
use crate::gpu::Buffer;
use super::defer::Cmds;
use ash::vk;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use rspirv::binary::Assemble;
use rspirv::dr::{Builder, Instruction, Operand};
use rspirv::spirv::{self, BuiltIn, Capability, Decoration, ExecutionMode, ExecutionModel, FunctionControl, MemoryAccess, Op, Scope, SelectionControl, StorageClass, Word};

/// Workgroup size of the guard pass (a record per invocation).
pub const GUARD_LOCAL: u32 = 64;
/// The scratch ring the guarded copies go to, in video memory: 64 MiB until 2026-12-07, when at
/// most 0.2 MiB of it was in flight in a walk (NATIVE-FINDINGS.md 2026-12-07). Its laps wait
/// only for the submissions that read the bytes written again (`RingMarks`).
pub fn guard_bytes() -> u64 {
    8 << 20
}
/// The push constants' dwords: the records' device address (low, high), the
/// copy's, the record count, the stride in dwords, the dwords a record has
/// (3 a dispatch's, 4 a draw's, 5 an indexed draw's), the limit (low,
/// high), the counter's device address (low, high), a gather table's device
/// address (low, high; 0 none, `Exec::guard_gather`): record x then read at
/// the address in its entry x (16 bytes: the address, low and high, and the
/// rebase added to the record's third dword, an indexed draw's first index),
/// the copies still `stride` dwords apart.
const PC_DWORDS: u32 = 13;
// A packed push has a common scratch base, limit and counter (three u64s),
// then one row per workgroup: source or gather address, byte displacement
// from the base, and count:7, words:3, gathered:1, stride in dwords:21.
const PACK_MAX: usize = 6;
const PACK_WORDS: usize = 6 + 4 * PACK_MAX;
type Pack = [u32; PACK_WORDS];
type Pipe = (vk::Pipeline, vk::PipelineLayout);
static BEFORE: AtomicU64 = AtomicU64::new(0);
static AFTER: AtomicU64 = AtomicU64::new(0);
static LC_GATHER: AtomicBool = AtomicBool::new(false);

pub(super) fn init_lc_gather() {
    static INIT: std::sync::Once = std::sync::Once::new();
    INIT.call_once(|| LC_GATHER.store(std::env::var("DS_NATIVE_LC_GATHER").as_deref() == Ok("1"), Ordering::Relaxed));
}

pub fn set_lc_gather(on: bool) {
    init_lc_gather();
    LC_GATHER.store(on, Ordering::Relaxed);
}

pub fn lc_gather_enabled() -> bool {
    init_lc_gather();
    LC_GATHER.load(Ordering::Relaxed)
}

/// The counters: dispatches and draw records zeroed (`Exec::guard_counts`).
pub const GUARD_DISPATCH: u32 = 0;
pub const GUARD_DRAW: u32 = 1;

pub(super) struct Guard {
    pipeline: vk::Pipeline,
    layout: vk::PipelineLayout,
    packed: Option<Pipe>,
    scratch: Buffer,
    counts: Buffer,
    /// The current lane's region of the ring: the whole ring without the lanes, with them each
    /// lane's half (`Exec::switch_lane` swaps the other lane's in, NATIVE-DESIGN.md 10 step 5).
    pub(super) lane: GuardLane,
}

/// A lane's region of the guard's ring (`Guard::lane`): its start and bytes, its head, the last
/// allocation's records' end and stride (`guard_alloc`'s `follow`), and the submissions that read
/// its bytes, with its own timeline's values. Until 2026-12-09 the lanes shared the whole ring
/// unmarked and waited for all the work at each lap.
#[derive(Default)]
pub(super) struct GuardLane {
    base: u64,
    size: u64,
    head: u64,
    last: Option<(u64, u32)>,
    marks: super::RingMarks,
}

/// A guard pass not yet recorded (`Exec::guard_alloc`): its push constants and groups.
#[derive(Clone, Copy)]
pub(crate) struct GuardJob {
    pc: [u32; PC_DWORDS as usize],
    groups: u32,
    // Also carried by batches sent to the recording worker, like the scalar pipeline.
    packed: Option<Pipe>,
}

fn packing_supported(l: &vk::PhysicalDeviceLimits) -> bool {
    l.max_push_constants_size >= PACK_WORDS as u32 * 4
        && l.max_compute_work_group_invocations >= GUARD_LOCAL
        && l.max_compute_work_group_size[0] >= GUARD_LOCAL
        && l.max_compute_work_group_count[0] >= 1
        && l.max_compute_work_group_count[1] >= PACK_MAX as u32
        && l.max_compute_work_group_count[2] >= 1
}

fn wide(w: &[u32]) -> u64 {
    u64::from(w[0]) | (u64::from(w[1]) << 32)
}

// Only for dispatch_stretch's single-record jobs. Keep the original
// allocations and indirect offsets. With follow=false each 12-byte output
// starts at a new 64-byte slot. The scalar gather kernel indexes the table
// by invocation and uses stride ONLY for the destination when gathering.
fn stretch_job(jobs: &[GuardJob], table: u64) -> Option<GuardJob> {
    if jobs.len() <= PACK_MAX || jobs.len() > super::STRETCH_MAX || table == 0 {
        return None;
    }
    let mut pc = jobs[0].pc;
    let base = wide(&pc[2..]);
    for (i, j) in jobs.iter().enumerate() {
        let p = &j.pc;
        if j.groups != 1 || p[4..7] != [1, 3, 3] || p[7..11] != pc[7..11]
            || wide(&p[11..]) != 0 || wide(&p[2..]) != base.checked_add(64 * i as u64)?
        {
            return None;
        }
    }
    pc[0..2].fill(0);
    pc[4] = jobs.len() as u32;
    pc[5] = 64 / 4;
    pc[11] = table as u32;
    pc[12] = (table >> 32) as u32;
    Some(GuardJob { pc, groups: pc[4].div_ceil(GUARD_LOCAL), packed: None })
}

fn stretch_room(head: u64, size: u64, bytes: u64, marks: &super::RingMarks, done: u64) -> bool {
    head.checked_add(bytes.next_multiple_of(256))
        .is_some_and(|hi| hi <= size && marks.need(hi).is_none_or(|v| v <= done))
}

fn stretch_row(j: &GuardJob) -> [u32; 4] {
    [j.pc[0], j.pc[1], 0, 0] // original address, no rebase, padding
}

/// The existing stretch boundary, before a job can join a packed dispatch.
pub(super) fn previous_writer(reads: &[(u64, u64)], writes: &[(u64, u64)]) -> bool {
    reads.iter().any(|&(x, n)| writes.iter().any(|&(y, m)| x < y + m && y < x + n))
}

/// Only a prefix of one already independent stretch or batch. Sources and gather
/// tables are read-only in this pass and live outside guard scratch. Ascending
/// disjoint output spans exclude wrap, even with tightly followed draw records.
fn pack_prefix(jobs: &[GuardJob], out: &mut Pack) -> usize {
    let Some(first) = jobs.first() else { return 0 };
    if jobs.len() < 2 || first.packed.is_none() {
        return 0;
    }
    let base = wide(&first.pc[2..]);
    out[..2].copy_from_slice(&first.pc[2..4]);
    out[2..6].copy_from_slice(&first.pc[7..11]);
    let mut end = base;
    let mut used = 0;
    for (job, row) in jobs.iter().zip(out[6..].chunks_exact_mut(4)) {
        let p = &job.pc;
        let (n, stride, words) = (p[4], p[5], p[6]);
        let dst = wide(&p[2..]);
        if job.packed != first.packed || job.groups != 1 || !(1..=GUARD_LOCAL).contains(&n)
            || !(3..=5).contains(&words) || stride < words || stride >= 1 << 21
            || p[7..11] != first.pc[7..11] || dst < end || dst - base > u32::MAX as u64
        {
            break;
        }
        let span = 4 * (u64::from(n - 1) * u64::from(stride) + u64::from(words));
        let Some(next) = dst.checked_add(span) else { break };
        let gathered = wide(&p[11..]) != 0;
        let src = if gathered { &p[11..13] } else { &p[..2] };
        if wide(src).checked_add(if gathered { 16 * u64::from(n) } else { span }).is_none() {
            break;
        }
        row[..2].copy_from_slice(src);
        row[2] = (dst - base) as u32;
        row[3] = n | (words << 7) | (u32::from(gathered) << 10) | (stride << 11);
        end = next;
        used += 1;
    }
    used
}

fn global(b: &mut Builder, ptr_ty: Word, sc: StorageClass) -> Word {
    let id = b.id();
    b.module_mut().types_global_values.push(Instruction::new(Op::Variable, Some(ptr_ty), Some(id), vec![Operand::StorageClass(sc)]));
    id
}

/// The guard kernel's SPIR-V.
pub fn guard_spirv() -> Vec<u32> {
    build(false).expect("the indirect arguments' guard kernel")
}

struct K {
    u32t: Word,
    u64t: Word,
    p_dev: Word,
    p_pcu: Word,
    pcv: Word,
}

impl K {
    fn pc(&self, b: &mut Builder, idx: Word) -> Result<Word, rspirv::dr::Error> {
        let p = b.access_chain(self.p_pcu, None, self.pcv, [idx])?;
        b.load(self.u32t, None, p, None, [])
    }

    /// A 64-bit value of two dwords.
    fn wide(&self, b: &mut Builder, lo: Word, hi: Word, c32: Word) -> Result<Word, rspirv::dr::Error> {
        let l = b.u_convert(self.u64t, None, lo)?;
        let h = b.u_convert(self.u64t, None, hi)?;
        let s = b.shift_left_logical(self.u64t, None, h, c32)?;
        b.bitwise_or(self.u64t, None, l, s)
    }

    fn at(&self, b: &mut Builder, base: Word, off: Word) -> Result<Word, rspirv::dr::Error> {
        let a = b.i_add(self.u64t, None, base, off)?;
        b.convert_u_to_ptr(self.p_dev, None, a)
    }

    fn load(&self, b: &mut Builder, base: Word, off: Word) -> Result<Word, rspirv::dr::Error> {
        let p = self.at(b, base, off)?;
        b.load(self.u32t, None, p, Some(MemoryAccess::ALIGNED), [Operand::LiteralBit32(4)])
    }

    fn store(&self, b: &mut Builder, base: Word, off: Word, v: Word) -> Result<(), rspirv::dr::Error> {
        let p = self.at(b, base, off)?;
        b.store(p, v, Some(MemoryAccess::ALIGNED), [Operand::LiteralBit32(4)])
    }
}

fn build(packed: bool) -> Result<Vec<u32>, rspirv::dr::Error> {
    let lit = Operand::LiteralBit32;
    let mut b = Builder::new();
    b.set_version(1, 3);
    b.capability(Capability::Shader);
    b.capability(Capability::Int64);
    b.capability(Capability::PhysicalStorageBufferAddresses);
    b.extension("SPV_KHR_physical_storage_buffer");
    b.memory_model(spirv::AddressingModel::PhysicalStorageBuffer64, spirv::MemoryModel::GLSL450);
    let void = b.type_void();
    let bool_ = b.type_bool();
    let u32t = b.type_int(32, 0);
    let u64t = b.type_int(64, 0);
    let v3 = b.type_vector(u32t, 3);
    let members = if packed {
        let n = b.constant_bit32(u32t, PACK_WORDS as u32);
        let a = b.type_array(u32t, n);
        b.decorate(a, Decoration::ArrayStride, [lit(4)]);
        vec![a]
    } else {
        vec![u32t; PC_DWORDS as usize]
    };
    let member_count = members.len() as u32;
    let pc = b.type_struct(members);
    b.decorate(pc, Decoration::Block, []);
    for k in 0..member_count {
        b.member_decorate(pc, k, Decoration::Offset, [lit(4 * k)]);
    }
    let p_pc = b.type_pointer(None, StorageClass::PushConstant, pc);
    let p_pcu = b.type_pointer(None, StorageClass::PushConstant, u32t);
    let p_in = b.type_pointer(None, StorageClass::Input, v3);
    let p_dev = b.type_pointer(None, StorageClass::PhysicalStorageBuffer, u32t);
    let p_fn = b.type_pointer(None, StorageClass::Function, u32t);
    let p_fn64 = b.type_pointer(None, StorageClass::Function, u64t);
    let gid = global(&mut b, p_in, StorageClass::Input);
    b.decorate(gid, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::GlobalInvocationId)]);
    let pcv = global(&mut b, p_pc, StorageClass::PushConstant);
    let k = K { u32t, u64t, p_dev, p_pcu, pcv };
    let c: Vec<Word> = (0..=16u32).map(|v| b.constant_bit32(u32t, v)).collect();
    let device = b.constant_bit32(u32t, Scope::Device as u32);
    let c32 = b.constant_bit64(u64t, 32);
    let one64 = b.constant_bit64(u64t, 1);
    let four64 = b.constant_bit64(u64t, 4);
    let sixteen64 = b.constant_bit64(u64t, 16);
    let max32 = b.constant_bit64(u64t, u32::MAX as u64);
    let o: Vec<Word> = (0..5u64).map(|i| b.constant_bit64(u64t, 4 * i)).collect();
    let fty = b.type_function(void, []);
    let f = b.begin_function(void, None, FunctionControl::NONE, fty)?;
    b.begin_block(None)?;
    let w3v = b.variable(p_fn, None, StorageClass::Function, None);
    let w4v = b.variable(p_fn, None, StorageClass::Function, None);
    let av = b.variable(p_fn64, None, StorageClass::Function, None);
    let dv = b.variable(p_fn, None, StorageClass::Function, None);
    b.store(w3v, c[0], None, [])?;
    b.store(w4v, c[0], None, [])?;
    b.store(dv, c[0], None, [])?;
    let g = b.load(v3, None, gid, None, [])?;
    let x = b.composite_extract(u32t, None, g, [0])?;
    // One group in X per packed job, one job per Y. LocalSize.y is one.
    let push = |b: &mut Builder, i: Word| -> Result<Word, rspirv::dr::Error> {
        let p = b.access_chain(p_pcu, None, pcv, [c[0], i])?;
        b.load(u32t, None, p, None, [])
    };
    let (n, row, meta) = if packed {
        let y = b.composite_extract(u32t, None, g, [1])?;
        let off = b.i_mul(u32t, None, y, c[4])?;
        let row = b.i_add(u32t, None, off, c[6])?;
        let i = b.i_add(u32t, None, row, c[3])?;
        let meta = push(&mut b, i)?;
        (b.bit_field_u_extract(u32t, None, meta, c[0], c[7])?, row, meta)
    } else {
        (k.pc(&mut b, c[4])?, c[0], c[0])
    };
    let inside = b.u_less_than(bool_, None, x, n)?;
    let (l_body, l_end) = (b.id(), b.id());
    b.selection_merge(l_end, SelectionControl::NONE)?;
    b.branch_conditional(inside, l_body, l_end, [])?;
    b.begin_block(Some(l_body))?;
    let (src, dst, stride, words, limit, counter, table) = if packed {
        let pair = |b: &mut Builder, i: Word| -> Result<Word, rspirv::dr::Error> {
            let j = b.i_add(u32t, None, i, c[1])?;
            let lo = push(b, i)?;
            let hi = push(b, j)?;
            k.wide(b, lo, hi, c32)
        };
        let addr = pair(&mut b, row)?;
        let i = b.i_add(u32t, None, row, c[2])?;
        let delta = push(&mut b, i)?;
        let delta = b.u_convert(u64t, None, delta)?;
        let base = pair(&mut b, c[0])?;
        let dst = b.i_add(u64t, None, base, delta)?;
        let stride = b.shift_right_logical(u32t, None, meta, c[11])?;
        let words = b.bit_field_u_extract(u32t, None, meta, c[7], c[3])?;
        let flag = b.bit_field_u_extract(u32t, None, meta, c[10], c[1])?;
        let gather = b.i_not_equal(bool_, None, flag, c[0])?;
        let table = b.select(u64t, None, gather, addr, o[0])?;
        let src = b.select(u64t, None, gather, o[0], addr)?;
        (src, dst, stride, words, pair(&mut b, c[2])?, pair(&mut b, c[4])?, table)
    } else {
        let mut pcw = Vec::new();
        for i in 0..PC_DWORDS as usize {
            pcw.push(k.pc(&mut b, c[i])?);
        }
        let src = k.wide(&mut b, pcw[0], pcw[1], c32)?;
        let dst = k.wide(&mut b, pcw[2], pcw[3], c32)?;
        let limit = k.wide(&mut b, pcw[7], pcw[8], c32)?;
        let counter = k.wide(&mut b, pcw[9], pcw[10], c32)?;
        let table = k.wide(&mut b, pcw[11], pcw[12], c32)?;
        (src, dst, pcw[5], pcw[6], limit, counter, table)
    };
    let xs = b.i_mul(u32t, None, x, stride)?;
    let xs64 = b.u_convert(u64t, None, xs)?;
    let off = b.i_mul(u64t, None, xs64, four64)?;
    let a0 = b.i_add(u64t, None, src, off)?;
    b.store(av, a0, None, [])?;
    // (A gather table: record x's address and its rebase from the table's entry x.)
    let gathered = b.i_not_equal(bool_, None, table, o[0])?;
    let (l_g, l_gd) = (b.id(), b.id());
    b.selection_merge(l_gd, SelectionControl::NONE)?;
    b.branch_conditional(gathered, l_g, l_gd, [])?;
    b.begin_block(Some(l_g))?;
    let x64 = b.u_convert(u64t, None, x)?;
    let eo = b.i_mul(u64t, None, x64, sixteen64)?;
    let e = b.i_add(u64t, None, table, eo)?;
    let alo = k.load(&mut b, e, o[0])?;
    let ahi = k.load(&mut b, e, o[1])?;
    let ag = k.wide(&mut b, alo, ahi, c32)?;
    b.store(av, ag, None, [])?;
    let dg = k.load(&mut b, e, o[2])?;
    b.store(dv, dg, None, [])?;
    b.branch(l_gd)?;
    b.begin_block(Some(l_gd))?;
    let a = b.load(u64t, None, av, None, [])?;
    let delta = b.load(u32t, None, dv, None, [])?;
    let d = b.i_add(u64t, None, dst, off)?;
    let w0 = k.load(&mut b, a, o[0])?;
    let w1 = k.load(&mut b, a, o[1])?;
    let w2 = k.load(&mut b, a, o[2])?;
    // (The fourth and fifth dwords only where the record has them: a dispatch's
    // three may end at the edge of the mirror's bound pages.)
    let has4 = b.u_greater_than(bool_, None, words, c[3])?;
    let has5 = b.u_greater_than(bool_, None, words, c[4])?;
    for (has, at, var) in [(has4, o[3], w3v), (has5, o[4], w4v)] {
        let (l_do, l_after) = (b.id(), b.id());
        b.selection_merge(l_after, SelectionControl::NONE)?;
        b.branch_conditional(has, l_do, l_after, [])?;
        b.begin_block(Some(l_do))?;
        let v = k.load(&mut b, a, at)?;
        b.store(var, v, None, [])?;
        b.branch(l_after)?;
        b.begin_block(Some(l_after))?;
    }
    let w3 = b.load(u32t, None, w3v, None, [])?;
    let w4 = b.load(u32t, None, w4v, None, [])?;
    // The work: groups x * y * z, or count * instances (each product checked
    // before it could overflow).
    let w0l = b.u_convert(u64t, None, w0)?;
    let w1l = b.u_convert(u64t, None, w1)?;
    let w2l = b.u_convert(u64t, None, w2)?;
    let p01 = b.i_mul(u64t, None, w0l, w1l)?;
    let is3 = b.i_equal(bool_, None, words, c[3])?;
    let third = b.select(u64t, None, is3, w2l, one64)?;
    let p = b.i_mul(u64t, None, p01, third)?;
    let bad01 = b.u_greater_than(bool_, None, p01, limit)?;
    let badp = b.u_greater_than(bool_, None, p, limit)?;
    let bad0 = b.logical_or(bool_, None, bad01, badp)?;
    // (The rebased third dword: a record whose sum passes 32 bits zeroed as a huge one.)
    let deltal = b.u_convert(u64t, None, delta)?;
    let w2r = b.i_add(u64t, None, w2l, deltal)?;
    let badr = b.u_greater_than(bool_, None, w2r, max32)?;
    let bad = b.logical_or(bool_, None, bad0, badr)?;
    let w2n = b.i_add(u32t, None, w2, delta)?;
    let mut r = Vec::new();
    for w in [w0, w1, w2n, w3, w4] {
        r.push(b.select(u32t, None, bad, c[0], w)?);
    }
    k.store(&mut b, d, o[0], r[0])?;
    k.store(&mut b, d, o[1], r[1])?;
    k.store(&mut b, d, o[2], r[2])?;
    for (has, at, v) in [(has4, o[3], r[3]), (has5, o[4], r[4])] {
        let (l_do, l_after) = (b.id(), b.id());
        b.selection_merge(l_after, SelectionControl::NONE)?;
        b.branch_conditional(has, l_do, l_after, [])?;
        b.begin_block(Some(l_do))?;
        k.store(&mut b, d, at, v)?;
        b.branch(l_after)?;
        b.begin_block(Some(l_after))?;
    }
    let (l_count, l_counted) = (b.id(), b.id());
    b.selection_merge(l_counted, SelectionControl::NONE)?;
    b.branch_conditional(bad, l_count, l_counted, [])?;
    b.begin_block(Some(l_count))?;
    let cp = b.convert_u_to_ptr(p_dev, None, counter)?;
    b.atomic_i_add(u32t, None, cp, device, c[0], c[1])?;
    b.branch(l_counted)?;
    b.begin_block(Some(l_counted))?;
    b.branch(l_end)?;
    b.begin_block(Some(l_end))?;
    b.ret()?;
    b.end_function()?;
    b.entry_point(ExecutionModel::GLCompute, f, "main", [gid]);
    b.execution_mode(f, ExecutionMode::LocalSize, [GUARD_LOCAL, 1, 1]);
    Ok(b.module().assemble())
}

fn packed_pipeline(gpu: &crate::gpu::Gpu) -> Option<Pipe> {
    let props = unsafe { gpu.instance.get_physical_device_properties(gpu.pdev) };
    if !packing_supported(&props.limits) {
        return None;
    }
    let code = build(true).ok()?;
    let range = [vk::PushConstantRange { stage_flags: vk::ShaderStageFlags::COMPUTE, offset: 0, size: PACK_WORDS as u32 * 4 }];
    let info = vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&range);
    let layout = unsafe { gpu.device.create_pipeline_layout(&info, None) }.ok()?;
    match gpu.compute_pipeline(&code, layout) {
        Ok((pipe, _)) => Some((pipe, layout)),
        Err(_) => {
            unsafe { gpu.device.destroy_pipeline_layout(layout, None) };
            None
        }
    }
}

impl Exec {
    pub(super) fn make_guard(&mut self) -> Result<Guard, String> {
        let d = &self.gpu.device;
        let range = [vk::PushConstantRange { stage_flags: vk::ShaderStageFlags::COMPUTE, offset: 0, size: 4 * PC_DWORDS }];
        let layout = unsafe { d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&range), None) }.map_err(|e| format!("the guard's layout: {e:?}"))?;
        let (pipeline, _) = self.gpu.compute_pipeline(&guard_spirv(), layout)?;
        let scratch = self.gpu.buffer_usage(guard_bytes(), false, vk::BufferUsageFlags::INDIRECT_BUFFER)?;
        let counts = self.gpu.buffer(64, true)?;
        unsafe { std::ptr::write_bytes(counts.ptr, 0, 64) };
        let packed = packed_pipeline(&self.gpu);
        Ok(Guard { pipeline, layout, packed, scratch, counts, lane: GuardLane { size: guard_bytes(), ..Default::default() } })
    }

    /// The guard's ring split for the lanes (`set_lane`'s first, with nothing in flight): lane 0
    /// keeps the first half from its start, lane 1's half given back (`LaneParts::guard`).
    pub(super) fn guard_split(&mut self) -> Result<GuardLane, String> {
        if self.guard.is_none() {
            let g = self.make_guard()?;
            self.guard = Some(g);
        }
        let h = guard_bytes() / 2;
        if let Some(g) = self.guard.as_mut() {
            g.lane = GuardLane { base: 0, size: h, ..Default::default() };
        }
        Ok(GuardLane { base: h, size: h, head: h, ..Default::default() })
    }

    /// The guard pass over `n` records of `stride` bytes at guest address
    /// `src` (`words` dwords of each read), recorded before the next command:
    /// the copy's buffer and offset, for the indirect command to read.
    pub(crate) fn guard_args(&mut self, src: u64, n: u32, stride: u32, words: u32, limit: u64, counter: u32) -> Result<(vk::Buffer, u64), String> {
        let r = self.guard_alloc(src, n, stride, words, limit, counter, false)?;
        self.guard_now(r)
    }

    /// `guard_args` for records gathered from guest addresses (`guard_gather`).
    pub(crate) fn guard_args_gather(&mut self, gather: &[(u64, u32)], words: u32, limit: u64, counter: u32) -> Result<(vk::Buffer, u64), String> {
        let r = self.guard_gather(gather, words, limit, counter)?;
        self.guard_now(r)
    }

    /// A guard pass recorded at once, and the barrier before the commands reading its copies.
    fn guard_now(&mut self, (buf, off, job): (vk::Buffer, u64, GuardJob)) -> Result<(vk::Buffer, u64), String> {
        let cb = self.cb()?;
        self.record_guards(cb, &[job]);
        self.gmark(cb, super::GK_GUARD, 0);
        let mb = [vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::SHADER_WRITE).dst_access_mask(vk::AccessFlags::INDIRECT_COMMAND_READ | vk::AccessFlags::SHADER_READ)];
        unsafe { self.rc.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::DRAW_INDIRECT | vk::PipelineStageFlags::COMPUTE_SHADER, vk::DependencyFlags::empty(), &mb, &[], &[]) };
        Ok((buf, off))
    }

    /// The scratch for a guard pass over `n` records of `stride` bytes at guest address `src` and
    /// the pass's job, not yet recorded (`record_guards`): the copy's buffer and offset. May wait
    /// for all the work so far (the scratch ring wrapping), which records an open batch first.
    /// `follow`: the records go right after the last allocation's when it had the same stride (a
    /// draw of the same run as the open batch's last: a run's records end to end, for one
    /// multi-draw, NATIVE-DESIGN.md 8.3; indirect records need 4-byte alignment only).
    pub(crate) fn guard_alloc(&mut self, src: u64, n: u32, stride: u32, words: u32, limit: u64, counter: u32, follow: bool) -> Result<(vk::Buffer, u64, GuardJob), String> {
        self.guard_alloc_in(Some(src), n, stride, words, limit, counter, follow, 0)
    }

    /// The scratch for a guard pass over records gathered from guest addresses (`gather`: each
    /// record's address and the rebase added to its third dword, an indexed draw's first index),
    /// their copies `words` dwords each end to end, and the pass's job: the copies' buffer and
    /// offset. The table goes to the records' ring (copied to video memory with the submission's
    /// records, `ring_dev`). For the draws joined from records anywhere (`Exec::draw_items`).
    pub(crate) fn guard_gather(&mut self, gather: &[(u64, u32)], words: u32, limit: u64, counter: u32) -> Result<(vk::Buffer, u64, GuardJob), String> {
        let n = gather.len();
        let at = self.ring_alloc(16 * n as u64)?;
        // SAFETY: the ring's `16 * n` bytes at `at`, ours until the work reading them has run.
        unsafe {
            let w = self.rec_ptr().add(at as usize) as *mut u32;
            for (j, &(g, delta)) in gather.iter().enumerate() {
                let a = self.mirror.device_address(g);
                std::ptr::write_unaligned(w.add(4 * j), a as u32);
                std::ptr::write_unaligned(w.add(4 * j + 1), (a >> 32) as u32);
                std::ptr::write_unaligned(w.add(4 * j + 2), delta);
                std::ptr::write_unaligned(w.add(4 * j + 3), 0);
            }
        }
        let table = self.ring_dev.as_ref().map_or(self.ring.address, |b| b.address) + at;
        self.stats.guard_gathers += 1;
        self.guard_alloc_in(None, n as u32, 4 * words, words, limit, counter, false, table)
    }

    /// `guard_alloc` from `src` (none: gathered through the table at device address `table`).
    #[allow(clippy::too_many_arguments)]
    fn guard_alloc_in(&mut self, src: Option<u64>, n: u32, stride: u32, words: u32, limit: u64, counter: u32, follow: bool, table: u64) -> Result<(vk::Buffer, u64, GuardJob), String> {
        if self.guard.is_none() {
            let g = self.make_guard()?;
            self.guard = Some(g);
        }
        let exact = n as u64 * stride as u64;
        // (Only where a record's `words` dwords fit in its stride: the kernel writes each record's
        // words at `x * stride`, so with a smaller stride a run's last record wrote past `n *
        // stride`, into the first dwords of the records placed right after it by the next draw's
        // guard pass, which runs beside it: a candidate for the garbage over the courtyard while
        // `follow` was on, NATIVE-FINDINGS.md 2026-12-01; the 64-byte rounding had hidden it.)
        let at = if follow && stride % 4 == 0 && stride as u64 >= 4 * words as u64 && exact >= 4 * words as u64 { self.guard.as_ref().and_then(|g| g.lane.last.filter(|&(e, s)| s == stride && e + exact <= g.lane.base + g.lane.size).map(|(e, _)| e)) } else { None };
        let bytes = if at.is_some() { exact } else { exact.max(4 * words as u64).next_multiple_of(64) };
        if self.guard.as_ref().is_some_and(|g| bytes > g.lane.size) {
            return Err(format!("indirect records of {bytes} bytes for the guard"));
        }
        // (The lane's region wraps: its lap's last copies submitted, then each of its bytes
        // written again once the submission that read them is done (`RingMarks`, its lane's
        // timeline's values), as the records' ring.)
        if at.is_none() && self.guard.as_ref().is_some_and(|g| g.lane.head.next_multiple_of(64) + bytes > g.lane.base + g.lane.size) {
            self.flush()?;
            if let Some(g) = self.guard.as_mut() {
                g.lane.marks.wrap();
                g.lane.head = g.lane.base;
                g.lane.last = None;
            }
            self.stats.guard_laps += 1;
        }
        let off = match self.guard.as_ref() {
            Some(g) => at.unwrap_or(g.lane.head.next_multiple_of(64)),
            None => return Err("no guard".into()),
        };
        if let Some(v) = self.guard.as_ref().and_then(|g| g.lane.marks.need(off + bytes)) {
            self.wait_ring(v)?;
            if let Some(g) = self.guard.as_mut() {
                g.lane.marks.passed(v);
            }
        }
        let src_a = src.map_or(0, |s| self.mirror.device_address(s));
        let Some(g) = self.guard.as_mut() else { return Err("no guard".into()) };
        g.lane.head = g.lane.head.max(off + bytes);
        g.lane.last = Some((off + exact, stride));
        let dst_a = g.scratch.address + off;
        let cnt_a = g.counts.address + 4 * counter as u64;
        let pc: [u32; PC_DWORDS as usize] = [src_a as u32, (src_a >> 32) as u32, dst_a as u32, (dst_a >> 32) as u32, n, stride / 4, words, limit as u32, (limit >> 32) as u32, cnt_a as u32, (cnt_a >> 32) as u32, table as u32, (table >> 32) as u32];
        self.stats.guarded += 1;
        let packed = if stride % 4 == 0 { g.packed } else { None };
        Ok((g.scratch.buffer, off, GuardJob { pc, groups: n.div_ceil(GUARD_LOCAL), packed }))
    }

    /// A submission of the current lane (its timeline's value `value`) read the lane's region of
    /// the guard's ring up to its head.
    pub(crate) fn guard_submitted(&mut self, value: u64) {
        if let Some(g) = self.guard.as_mut() {
            g.lane.marks.submitted(g.lane.head, value);
        }
    }

    /// The guard's ring's bytes in flight by timeline value `done` (`RingMarks::in_flight`).
    pub(crate) fn guard_in_flight(&self, done: u64) -> u64 {
        match self.guard.as_ref() {
            Some(g) if self.lane_other.is_none() => g.lane.marks.in_flight(g.lane.head, g.lane.size, done),
            _ => 0,
        }
    }

    /// Records guard passes (`guard_alloc`'s jobs), without the barrier after them (the caller's).
    pub(crate) fn record_guards(&mut self, cb: vk::CommandBuffer, jobs: &[GuardJob]) {
        self.cbind = None;
        let Some(g) = self.guard_pipe() else { return };
        record_guards_with(&self.rc, cb, g, jobs, true);
    }

    // Called inside end_pass, possibly while flushing. Never wrap (which
    // would recursively flush), poll or wait for space. take_ring_copy runs
    // after end_pass, so it includes this table just like guard_gather's.
    fn stretch_table(&mut self, jobs: &[GuardJob]) -> Option<GuardJob> {
        let bytes = 16 * jobs.len() as u64;
        let done = self.tl_done[(self.lane == 1) as usize];
        if !stretch_room(self.ring_head, self.ring_size, bytes, &self.ring_marks, done) {
            return None;
        }
        let ring = self.ring_dev.as_ref().map_or(self.ring.address, |b| b.address);
        let job = stretch_job(jobs, ring + self.ring_base + self.ring_head)?;
        let at = self.ring_alloc(bytes).ok()?;
        // SAFETY: the allocation grants exactly one 16-byte row per job.
        // No table entry aliases the mirror or the separate guard scratch.
        unsafe {
            let rows = self.rec_ptr().add(at as usize).cast::<[u32; 4]>();
            for (i, j) in jobs.iter().enumerate() {
                rows.add(i).write_unaligned(stretch_row(j));
            }
        }
        // guard_gathers counts joined draws only.
        Some(job)
    }

    pub(super) fn record_stretch_guards(&mut self, cb: vk::CommandBuffer, jobs: &[GuardJob]) {
        if jobs.len() > PACK_MAX && LC_GATHER.load(Ordering::Relaxed) {
            if let Some(job) = self.stretch_table(jobs) {
                self.cbind = None;
                if let Some(g) = self.guard_pipe() {
                    record_counted(&self.rc, cb, g, &[job], false, jobs.len() as u64);
                    return;
                }
            }
        }
        self.record_guards(cb, jobs);
    }

    /// Recorded launches across the executor and recording worker, before and after packing.
    pub fn guard_dispatch_counts(&self) -> [u64; 2] {
        [BEFORE.load(Ordering::Relaxed), AFTER.load(Ordering::Relaxed)]
    }

    /// The guard pass's pipeline and layout, once made.
    pub(crate) fn guard_pipe(&self) -> Option<(vk::Pipeline, vk::PipelineLayout)> {
        self.guard.as_ref().map(|g| (g.pipeline, g.layout))
    }

    /// Indirect dispatches and draw records the guard has zeroed so far (its
    /// counters as the GPU last wrote them).
    pub fn guard_counts(&self) -> [u32; 2] {
        match self.guard.as_ref() {
            Some(g) => unsafe { [std::ptr::read_volatile(g.counts.ptr as *const u32), std::ptr::read_volatile((g.counts.ptr as *const u32).add(1))] },
            None => [0, 0],
        }
    }

    pub(super) fn drop_guard(&mut self) {
        if let Some(g) = self.guard.take() {
            let d = &self.gpu.device;
            unsafe {
                if let Some((pipeline, layout)) = g.packed {
                    d.destroy_pipeline(pipeline, None);
                    d.destroy_pipeline_layout(layout, None);
                }
                d.destroy_pipeline(g.pipeline, None);
                d.destroy_pipeline_layout(g.layout, None);
            }
            self.gpu.free_buffer(g.scratch);
            self.gpu.free_buffer(g.counts);
        }
    }
}

/// Records guard passes into `cb` with the guard's pipeline and layout `g` (`Exec::record_guards`,
/// and the recording worker's batches).
pub(crate) fn record_guards_with<D: super::defer::Cmds + ?Sized>(d: &D, cb: vk::CommandBuffer, g: Pipe, jobs: &[GuardJob], independent: bool) {
    record_counted(d, cb, g, jobs, independent, jobs.len() as u64);
}

fn record_counted<D: super::defer::Cmds + ?Sized>(d: &D, cb: vk::CommandBuffer, g: Pipe, mut jobs: &[GuardJob], independent: bool, before: u64) {
    let mut launches = 0;
    let mut bound = vk::Pipeline::null();
    while let Some(j) = jobs.first() {
        let mut table = [0; PACK_WORDS];
        let n = if independent { pack_prefix(jobs, &mut table) } else { 0 };
        let (pipe, words, x, y): (Pipe, &[u32], u32, u32) = match j.packed {
            Some(p) if n >= 2 => (p, &table, 1, n as u32),
            _ => (g, &j.pc, j.groups, 1),
        };
        let mut bytes = [0u8; PACK_WORDS * 4];
        for (dst, w) in bytes.chunks_exact_mut(4).zip(words) {
            dst.copy_from_slice(&w.to_le_bytes());
        }
        unsafe {
            if bound != pipe.0 {
                d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe.0);
                bound = pipe.0;
            }
            d.cmd_push_constants(cb, pipe.1, vk::ShaderStageFlags::COMPUTE, 0, &bytes[..4 * words.len()]);
            d.cmd_dispatch(cb, x, y, 1);
        }
        jobs = &jobs[y as usize..];
        launches += 1;
    }
    BEFORE.fetch_add(before, Ordering::Relaxed);
    AFTER.fetch_add(launches, Ordering::Relaxed);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn job(src: u64, dst: u64, count: u32, stride: u32, words: u32, counter: u64, table: u64) -> GuardJob {
        let pc = [src as u32, (src >> 32) as u32, dst as u32, (dst >> 32) as u32,
            count, stride, words, 100, 0, counter as u32, (counter >> 32) as u32, table as u32, (table >> 32) as u32];
        GuardJob { pc, groups: count.div_ceil(GUARD_LOCAL), packed: Some((vk::Pipeline::null(), vk::PipelineLayout::null())) }
    }

    #[test]
    fn lc_gather_cpu_preserves_sources_outputs_and_counter() {
        let table = (1u64 << 40) + 256;
        let jobs: Vec<_> = (0..super::super::STRETCH_MAX as u64)
            .map(|i| job((1 << 39) + (i % 17) * 28, 0xffff_ffc0 + i * 64, 1, 3, 3, 1 << 38, 0))
            .collect();
        for n in [PACK_MAX + 1, 64, 65, jobs.len()] {
            let g = stretch_job(&jobs[..n], table).unwrap();
            assert_eq!(g.groups, (n as u32).div_ceil(GUARD_LOCAL));
            assert_eq!(g.pc[4], n as u32);
            assert_eq!(wide(&g.pc[11..]), table);
            assert!(g.packed.is_none());
            for (i, old) in jobs[..n].iter().enumerate() {
                let row = stretch_row(old);
                assert_eq!(wide(&row), wide(&old.pc));
                assert_eq!(row[2..], [0, 0]);
                assert_eq!(wide(&g.pc[2..]) + i as u64 * 4 * u64::from(g.pc[5]), wide(&old.pc[2..]));
                assert_eq!(g.pc[6..11], old.pc[6..11]);
            }
        }
    }

    #[test]
    fn lc_gather_cpu_keeps_short_or_incompatible_jobs() {
        let jobs: Vec<_> = (0..8).map(|i| job(256, 4096 + 64 * i, 1, 3, 3, 8192, 0)).collect();
        assert!(stretch_job(&jobs[..PACK_MAX], 128).is_none());
        assert!(stretch_job(&jobs, 0).is_none());
        for field in 2..13 {
            let mut changed = jobs.clone();
            changed[3].pc[field] ^= 1;
            assert!(stretch_job(&changed, 128).is_none());
        }
    }

    #[test]
    fn lc_gather_cpu_never_wraps_or_waits() {
        let mut marks = super::super::RingMarks::default();
        assert!(stretch_room(768, 1024, 256, &marks, 0));
        assert!(!stretch_room(768, 1024, 272, &marks, 0));
        marks.submitted(1024, 7);
        marks.wrap();
        assert!(!stretch_room(0, 1024, 128, &marks, 6));
        assert!(stretch_room(0, 1024, 128, &marks, 7));
    }

    #[test]
    fn packed_limits_and_previous_writes() {
        let mut l = vk::PhysicalDeviceLimits {
            max_push_constants_size: 128, max_compute_work_group_count: [1, 6, 1],
            max_compute_work_group_size: [64, 1, 1], max_compute_work_group_invocations: 64,
            ..Default::default()
        };
        assert!(packing_supported(&l));
        l.max_push_constants_size = 116;
        assert!(!packing_supported(&l));
        l.max_push_constants_size = 128;
        l.max_compute_work_group_count[1] = 5;
        assert!(!packing_supported(&l));
        l.max_compute_work_group_count[1] = 6;
        l.max_compute_work_group_invocations = 32;
        assert!(!packing_supported(&l));
        let reads = [(128, 12), (512, 16)];
        assert!(previous_writer(&reads, &[(136, 4)]));
        assert!(previous_writer(&reads, &[(508, 8)]));
        assert!(previous_writer(&reads, &[(128, 12), (512, 16)]));
        assert!(!previous_writer(&reads, &[(124, 4), (140, 372), (528, 4)]));
    }

    #[test]
    fn packed_rows_round_trip_and_stop_before_wrap_or_overlap() {
        let mut buf = [0; PACK_WORDS];
        let first = job(1 << 37, 0xffff_fff4, 1, 3, 3, 1 << 38, 0);
        let second = job(0, 1 << 32, 64, 8, 5, 1 << 38, 1 << 39);
        assert_eq!(pack_prefix(&[first, second], &mut buf), 2);
        assert_eq!(wide(&buf), 0xffff_fff4);
        assert_eq!(wide(&buf[4..]), 1 << 38);
        assert_eq!(wide(&buf[6..]), 1 << 37);
        assert_eq!(wide(&buf[10..]), 1 << 39);
        assert_eq!(buf[12], 12);
        assert_eq!(buf[13], 64 | (5 << 7) | (1 << 10) | (8 << 11));
        assert_eq!(pack_prefix(&[second, first], &mut buf), 1);
        for (index, value) in [(4, 0), (4, 65), (5, 4), (5, 1 << 21), (7, 99), (10, 0)] {
            let mut other = second;
            other.pc[index] = value;
            assert_eq!(pack_prefix(&[first, other], &mut buf), 1);
        }
        let mut unsupported = first;
        unsupported.packed = None;
        assert_eq!(pack_prefix(&[unsupported, second], &mut buf), 0);
        assert_eq!(pack_prefix(&[first, first], &mut buf), 1);
        for count in [0, 1, 2, 5, 6, 7, 8, 9, 1024] {
            let jobs: Vec<_> = (0..count).map(|i| job(4096, 64 * i as u64, 1, 3, 3, 32, 0)).collect();
            let mut left = jobs.as_slice();
            let mut launches = 0;
            while !left.is_empty() {
                left = &left[pack_prefix(left, &mut buf).max(1)..];
                launches += 1;
            }
            assert_eq!(launches, jobs.len().div_ceil(PACK_MAX));
        }
    }

    #[test]
    #[ignore = "requires a Vulkan device with the native executor features"]
    fn packed_guard_gpu_matches_scalar_bytes() {
        let gpu = crate::gpu::Gpu::new().unwrap();
        let packed = packed_pipeline(&gpu).unwrap();
        let range = [vk::PushConstantRange { stage_flags: vk::ShaderStageFlags::COMPUTE, offset: 0, size: 4 * PC_DWORDS }];
        let layout = unsafe { gpu.device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&range), None) }.unwrap();
        let scalar = gpu.compute_pipeline(&guard_spirv(), layout).unwrap().0;
        let src = gpu.buffer(128, true).unwrap();
        let dst = gpu.buffer(256, true).unwrap();
        let s = src.address;
        let d = dst.address;
        let counter = d + 240;
        let mut jobs = [
            job(s, d, 2, 4, 3, counter, 0),
            job(s + 32, d + 32, 1, 4, 4, counter, 0),
            job(0, d + 48, 2, 5, 5, counter, s + 80),
            job(s + 116, d + 88, 1, 3, 3, counter, 0),
        ];
        for j in &mut jobs {
            j.packed = Some(packed);
        }
        assert_eq!(pack_prefix(&jobs, &mut [0; PACK_WORDS]), jobs.len());
        let run = |pack| {
            let mut input = [0u32; 32];
            input[..8].copy_from_slice(&[0, 5, 2, 7, 11, 5, 2, 8]);
            input[8..12].copy_from_slice(&[10, 10, 33, 44]);
            input[12..17].copy_from_slice(&[3, 2, 7, u32::MAX, 41]);
            input[20..28].copy_from_slice(&[(s + 48) as u32, ((s + 48) >> 32) as u32, 4, 0,
                (s + 48) as u32, ((s + 48) >> 32) as u32, u32::MAX, 0]);
            input[29..].copy_from_slice(&[u32::MAX, u32::MAX, u32::MAX]);
            unsafe {
                std::ptr::copy_nonoverlapping(input.as_ptr(), src.ptr.cast::<u32>(), input.len());
                std::ptr::write_bytes(dst.ptr, 0xcd, 256);
                dst.ptr.add(240).cast::<u32>().write(0);
            }
            gpu.run(|dev, cb| unsafe {
                // A previous writer changes the first record to exactly the limit.
                dev.cmd_fill_buffer(cb, src.buffer, 0, 4, 10);
                super::super::full_barrier_on(dev, cb);
                record_guards_with(dev, cb, (scalar, layout), &jobs, pack);
                host_barrier(dev, cb);
            }).unwrap();
            unsafe { std::slice::from_raw_parts(dst.ptr.cast::<u32>(), 64).to_vec() }
        };
        let expected = run(false);
        let actual = run(true);
        assert_eq!(actual, expected);
        assert_eq!(&actual[..8], &[10, 5, 2, 0xcdcd_cdcd, 0, 0, 0, 0xcdcd_cdcd]);
        assert_eq!(&actual[8..17], &[10, 10, 33, 44, 3, 2, 11, u32::MAX, 41]);
        assert_eq!(&actual[17..25], &[0; 8]);
        assert_eq!(actual[60], 3);
        unsafe {
            for (pipeline, layout) in [(scalar, layout), packed] {
                gpu.device.destroy_pipeline(pipeline, None);
                gpu.device.destroy_pipeline_layout(layout, None);
            }
        }
        gpu.free_buffer(src);
        gpu.free_buffer(dst);
    }

    #[test]
    #[ignore = "requires Vulkan with 32-lane compute ballots and the full native mark map"]
    fn dense_gather_gpu_matches_original_bytes_and_heads() {
        use rdna::kernels as k;
        use rdna::translate::{Binding, BindingKind};
        let gpu = crate::gpu::Gpu::new().unwrap();
        let mut sg = vk::PhysicalDeviceSubgroupProperties::default();
        let mut props = vk::PhysicalDeviceProperties2::default().push_next(&mut sg);
        unsafe { gpu.instance.get_physical_device_properties2(gpu.pdev, &mut props) };
        let bytes = u64::from(k::MARK_TOTAL_WORDS) * 4;
        assert!(u64::from(props.properties.limits.max_storage_buffer_range) >= bytes);
        assert!(sg.subgroup_size >= 32 && sg.supported_stages.contains(vk::ShaderStageFlags::COMPUTE));
        assert!(sg.supported_operations.contains(vk::SubgroupFeatureFlags::VOTE | vk::SubgroupFeatureFlags::BALLOT));
        let marks = gpu.buffer_cached(bytes).unwrap().0;
        let ring_words = k::WB_GATHER_HEADER_DWORDS + 2 * k::WB_GATHER_RECORD_DWORDS + k::WB_LANDED_N;
        let ring = gpu.buffer_cached(u64::from(ring_words) * 4).unwrap().0;
        let wanted = gpu.buffer(4, true).unwrap();
        let table = gpu.buffer(8, true).unwrap();
        // Leave space to offset either base by one dword in the alignment cases.
        let src = gpu.buffer(16400, true).unwrap();
        let dst = gpu.buffer_cached(16400).unwrap().0;
        let bindings = [
            Binding { binding: 0, kind: BindingKind::Marks },
            Binding { binding: 1, kind: BindingKind::Debug },
            Binding { binding: 2, kind: BindingKind::Gds },
            Binding { binding: 3, kind: BindingKind::Watchdog },
        ];
        let (sl, layout) = gpu.module_layout(&bindings).unwrap();
        let buffers = [&marks, &ring, &wanted, &table];
        let binds: Vec<_> = buffers.iter().enumerate().map(|(i, b)| (i as u32, vk::DescriptorType::STORAGE_BUFFER, b.buffer, b.size)).collect();
        let (pool, set) = gpu.buffer_set(sl, &binds).unwrap();
        let scalar = gpu.compute_pipeline(&k::native_wb_gather(), layout).unwrap().0;
        let dense = gpu.compute_pipeline(&k::native_wb_gather_for(sg.subgroup_size, true), layout).unwrap().0;
        let wide = k::wb_vec4_for(sg.subgroup_size, true).map(|code| gpu.compute_pipeline(&code, layout).unwrap().0);
        for i in 0..4100 {
            unsafe { src.ptr.cast::<u32>().add(i).write(0x4200_0000 + i as u32) };
        }
        let run = |pipe, mask: &[u32; 32], imported: bool, want: bool, count: u32, full: bool, offsets: (u64, u64)| {
            let base = src.address + offsets.0;
            let pc: Vec<_> = [1u32, base as u32, (base >> 32) as u32, 0].into_iter().flat_map(u32::to_le_bytes).collect();
            let m = marks.ptr.cast::<u32>();
            let at = |i: u32| unsafe { m.add(i as usize) };
            let list = [count, 1, 1, u32::MAX, 3];
            let counters = [0u32, 2, 0, 0];
            unsafe {
                std::ptr::copy_nonoverlapping(mask.as_ptr(), at(96), 32);
                at(k::MARK_PAGE_BITS_AT).write(0x18);
                std::ptr::copy_nonoverlapping(list.as_ptr(), at(k::MARK_LIST_AT), 5);
                std::ptr::copy_nonoverlapping(counters.as_ptr(), at(k::MARK_COUNTS_AT), 4);
                std::ptr::write_bytes(ring.ptr, 0, ring.size as usize);
                ring.ptr.cast::<u32>().add(1).write(if full { 0 } else { 1 });
                wanted.ptr.cast::<u32>().write(if want { 8 } else { 0 });
                table.ptr.cast::<u64>().write(if imported { dst.address + offsets.1 } else { 0 });
                std::ptr::write_bytes(dst.ptr, 0xcd, 16400);
            }
            gpu.run(|dev, cb| unsafe {
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe);
                dev.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, layout, 0, &[set, gpu.heap_set], &[]);
                dev.cmd_push_constants(cb, layout, vk::ShaderStageFlags::ALL, 0, &pc);
                dev.cmd_dispatch(cb, 2, 1, 1); // Also exercise a group past the list.
                host_barrier(dev, cb);
            }).unwrap();
            unsafe {
                let mut heads = std::slice::from_raw_parts(at(k::MARK_COUNTS_AT), 3).to_vec();
                heads.extend_from_slice(std::slice::from_raw_parts(at(k::MARK_LIST_AT), 5));
                heads.push(at(k::MARK_PAGE_BITS_AT).read());
                heads.extend_from_slice(std::slice::from_raw_parts(at(96), 32));
                let direct = std::slice::from_raw_parts(dst.ptr.cast::<u32>(), 4100).to_vec();
                let records = std::slice::from_raw_parts(ring.ptr, ring.size as usize).to_vec();
                ((direct, records, heads), at(k::MARK_DENSE_AT).read())
            }
        };
        let all = [u32::MAX; 32];
        let mut missing = all;
        missing[31] ^= 1 << 31;
        let mut sparse = [0; 32];
        sparse[17] = 1 << 9;
        let mut mixed = all;
        mixed[3] = 0x7fff_ffff;
        mixed[4] = 0xffff_fffe;
        mixed[18] = 0;
        mixed[24] = 0x5555_aaaa;
        for (mask, imported, want, count, full, hits) in [
            (mixed, true, true, 1, false, 0), (mixed, false, true, 1, false, 0),
            (all, true, false, 1, false, 1), (missing, true, true, 1, false, 0),
            (sparse, true, true, 1, false, 0), ([0; 32], true, true, 1, false, 0),
            (all, true, true, 0, false, 0), (all, false, true, 1, false, 0),
            (sparse, false, true, 1, true, 0), (all, false, false, 1, false, 0),
        ] {
            let (expected, zero) = run(scalar, &mask, imported, want, count, full, (0, 0));
            let (actual, seen) = run(dense, &mask, imported, want, count, full, (0, 0));
            if let Some(pipe) = wide {
                let (vector, fast) = run(pipe, &mask, imported, want, count, full, (0, 0));
                assert!(vector == expected, "WB_VEC4 bytes, records, heads or marks differ");
                assert_eq!(fast, hits);
            }
            assert_eq!((zero, seen), (0, hits));
            assert_eq!(actual.0, expected.0);
            assert!(actual.1 == expected.1, "ring or landed list differs");
            assert_eq!(actual.2, expected.2);
            if imported && count == 1 {
                for i in 0..1024 {
                    let marked = mask[i / 32] & (1 << (i % 32)) != 0;
                    assert_eq!(actual.0[3072 + i], if marked { 0x4200_0c00 + i as u32 } else { 0xcdcd_cdcd });
                }
            }
        }
        if let Some(pipe) = wide {
            for offsets in [(4, 0), (0, 4), (4, 4)] {
                for mask in [&all, &mixed] {
                    let (expected, _) = run(scalar, mask, true, false, 1, false, offsets);
                    let (actual, fast) = run(pipe, mask, true, false, 1, false, offsets);
                    assert!(actual == expected, "WB_VEC4 differs at {offsets:?}");
                    assert_eq!(fast, 0);
                }
            }
            unsafe { gpu.device.destroy_pipeline(pipe, None) };
        }
        unsafe {
            gpu.device.destroy_pipeline(scalar, None);
            gpu.device.destroy_pipeline(dense, None);
            gpu.device.destroy_descriptor_pool(pool, None);
            gpu.device.destroy_pipeline_layout(layout, None);
            gpu.device.destroy_descriptor_set_layout(sl, None);
        }
        for b in [marks, ring, wanted, table, src, dst] {
            gpu.free_buffer(b);
        }
    }

    fn host_barrier(dev: &ash::Device, cb: vk::CommandBuffer) {
        let edge = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags::HOST_READ);
        unsafe {
            dev.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(), &[edge], &[], &[]);
        }
    }

    #[test]
    fn the_guard_kernel_assembles() {
        let w = super::guard_spirv();
        assert_eq!(w[0], 0x0723_0203);
        assert!(w.len() > 100);
        assert_eq!(build(true).unwrap()[0], w[0]);
    }

    #[cfg(feature = "tools")]
    #[test]
    fn the_guard_kernel_validates() {
        use spirv_tools::val::Validator;
        let val = spirv_tools::val::create(Some(spirv_tools::TargetEnv::Vulkan_1_2));
        for module in [guard_spirv(), build(true).unwrap(), rdna::kernels::native_wb_gather_for(32, true),
                       rdna::kernels::wb_vec4_for(32, true).unwrap()] {
            if let Err(e) = val.validate(module, None) {
                panic!("executor kernel does not validate: {e}");
            }
        }
    }
}
