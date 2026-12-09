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
/// The counters: dispatches and draw records zeroed (`Exec::guard_counts`).
pub const GUARD_DISPATCH: u32 = 0;
pub const GUARD_DRAW: u32 = 1;

pub(super) struct Guard {
    pipeline: vk::Pipeline,
    layout: vk::PipelineLayout,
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
}

fn global(b: &mut Builder, ptr_ty: Word, sc: StorageClass) -> Word {
    let id = b.id();
    b.module_mut().types_global_values.push(Instruction::new(Op::Variable, Some(ptr_ty), Some(id), vec![Operand::StorageClass(sc)]));
    id
}

/// The guard kernel's SPIR-V.
pub fn guard_spirv() -> Vec<u32> {
    build().expect("the indirect arguments' guard kernel")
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

fn build() -> Result<Vec<u32>, rspirv::dr::Error> {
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
    let members: Vec<Word> = (0..PC_DWORDS).map(|_| u32t).collect();
    let pc = b.type_struct(members);
    b.decorate(pc, Decoration::Block, []);
    for k in 0..PC_DWORDS {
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
    let n = k.pc(&mut b, c[4])?;
    let inside = b.u_less_than(bool_, None, x, n)?;
    let (l_body, l_end) = (b.id(), b.id());
    b.selection_merge(l_end, SelectionControl::NONE)?;
    b.branch_conditional(inside, l_body, l_end, [])?;
    b.begin_block(Some(l_body))?;
    let mut pcw = Vec::new();
    for i in 0..PC_DWORDS as usize {
        pcw.push(k.pc(&mut b, c[i])?);
    }
    let src = k.wide(&mut b, pcw[0], pcw[1], c32)?;
    let dst = k.wide(&mut b, pcw[2], pcw[3], c32)?;
    let (stride, words) = (pcw[5], pcw[6]);
    let limit = k.wide(&mut b, pcw[7], pcw[8], c32)?;
    let counter = k.wide(&mut b, pcw[9], pcw[10], c32)?;
    let table = k.wide(&mut b, pcw[11], pcw[12], c32)?;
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

impl Exec {
    pub(super) fn make_guard(&mut self) -> Result<Guard, String> {
        let d = &self.gpu.device;
        let range = [vk::PushConstantRange { stage_flags: vk::ShaderStageFlags::COMPUTE, offset: 0, size: 4 * PC_DWORDS }];
        let layout = unsafe { d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&range), None) }.map_err(|e| format!("the guard's layout: {e:?}"))?;
        let (pipeline, _) = self.gpu.compute_pipeline(&guard_spirv(), layout)?;
        let scratch = self.gpu.buffer_usage(guard_bytes(), false, vk::BufferUsageFlags::INDIRECT_BUFFER)?;
        let counts = self.gpu.buffer(64, true)?;
        unsafe { std::ptr::write_bytes(counts.ptr, 0, 64) };
        Ok(Guard { pipeline, layout, scratch, counts, lane: GuardLane { size: guard_bytes(), ..Default::default() } })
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
            let w = self.ring.ptr.add(at as usize) as *mut u32;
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
        Ok((g.scratch.buffer, off, GuardJob { pc, groups: n.div_ceil(GUARD_LOCAL) }))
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
        record_guards_with(&self.rc, cb, g, jobs);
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
pub(crate) fn record_guards_with<D: super::defer::Cmds + ?Sized>(d: &D, cb: vk::CommandBuffer, g: (vk::Pipeline, vk::PipelineLayout), jobs: &[GuardJob]) {
    unsafe {
        d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, g.0);
        for j in jobs {
            let pcb: Vec<u8> = j.pc.iter().flat_map(|w| w.to_le_bytes()).collect();
            d.cmd_push_constants(cb, g.1, vk::ShaderStageFlags::COMPUTE, 0, &pcb);
            d.cmd_dispatch(cb, j.groups, 1, 1);
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_guard_kernel_assembles() {
        let w = super::guard_spirv();
        assert_eq!(w[0], 0x0723_0203);
        assert!(w.len() > 100);
    }

    #[cfg(feature = "tools")]
    #[test]
    fn the_guard_kernel_validates() {
        use spirv_tools::val::Validator;
        let val = spirv_tools::val::create(Some(spirv_tools::TargetEnv::Vulkan_1_2));
        if let Err(e) = val.validate(super::guard_spirv(), None) {
            panic!("the guard kernel does not validate: {e}");
        }
    }
}
