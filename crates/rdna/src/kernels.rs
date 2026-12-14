//! Compute kernels the runtime runs on its own behalf (not translated from a
//! title's shaders), built here because this crate owns the SPIR-V builder.

use rspirv::binary::Assemble;
use rspirv::dr::{Builder, Instruction, Operand};
use rspirv::spirv::{self, BuiltIn, Capability, Decoration, ExecutionMode, ExecutionModel, FunctionControl, Op, SelectionControl, StorageClass, Word};

pub mod depth_restore;
pub mod plane_copy;
pub mod plane_samples;
pub mod word_map;

/// Workgroup size of `shadow_merge`.
pub const MERGE_LOCAL_SIZE: u32 = 64;

fn global(b: &mut Builder, ptr_ty: Word, sc: StorageClass) -> Word {
    let id = b.id();
    b.module_mut().types_global_values.push(Instruction::new(Op::Variable, Some(ptr_ty), Some(id), vec![Operand::StorageClass(sc)]));
    id
}

/// Write-back of a dispatch's device-local buffer copy (a "shadow"): every
/// dword of binding 0 (the copy after the dispatch) that differs from
/// binding 1 (the copy taken before it) is stored to binding 2 (guest
/// memory), for dword indices `first..end` (push constants `{first, end}`).
/// Dwords the dispatch did not change are left alone: the CPU may have
/// written them meanwhile, and a whole-range copy would revert that.
pub fn shadow_merge() -> Vec<u32> {
    build_merge().expect("shadow merge kernel")
}

fn build_merge() -> Result<Vec<u32>, rspirv::dr::Error> {
    let lit = Operand::LiteralBit32;
    let mut b = Builder::new();
    b.set_version(1, 3);
    b.capability(Capability::Shader);
    b.extension("SPV_KHR_storage_buffer_storage_class");
    b.memory_model(spirv::AddressingModel::Logical, spirv::MemoryModel::GLSL450);
    let void = b.type_void();
    let bool_ = b.type_bool();
    let u32t = b.type_int(32, 0);
    let v3 = b.type_vector(u32t, 3);
    let rta = b.type_runtime_array(u32t);
    b.decorate(rta, Decoration::ArrayStride, [lit(4)]);
    let st = b.type_struct([rta]);
    b.decorate(st, Decoration::Block, []);
    b.member_decorate(st, 0, Decoration::Offset, [lit(0)]);
    let p_st = b.type_pointer(None, StorageClass::StorageBuffer, st);
    let p_u = b.type_pointer(None, StorageClass::StorageBuffer, u32t);
    let pc = b.type_struct([u32t, u32t]);
    b.decorate(pc, Decoration::Block, []);
    b.member_decorate(pc, 0, Decoration::Offset, [lit(0)]);
    b.member_decorate(pc, 1, Decoration::Offset, [lit(4)]);
    let p_pc = b.type_pointer(None, StorageClass::PushConstant, pc);
    let p_pcu = b.type_pointer(None, StorageClass::PushConstant, u32t);
    let p_in = b.type_pointer(None, StorageClass::Input, v3);
    let gid = global(&mut b, p_in, StorageClass::Input);
    b.decorate(gid, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::GlobalInvocationId)]);
    let mut bufs = [0; 3];
    for (i, v) in bufs.iter_mut().enumerate() {
        *v = global(&mut b, p_st, StorageClass::StorageBuffer);
        b.decorate(*v, Decoration::DescriptorSet, [lit(0)]);
        b.decorate(*v, Decoration::Binding, [lit(i as u32)]);
    }
    b.decorate(bufs[0], Decoration::NonWritable, []);
    b.decorate(bufs[1], Decoration::NonWritable, []);
    let pcv = global(&mut b, p_pc, StorageClass::PushConstant);
    let c0 = b.constant_bit32(u32t, 0);
    let c1 = b.constant_bit32(u32t, 1);
    let fty = b.type_function(void, []);
    let f = b.begin_function(void, None, FunctionControl::NONE, fty)?;
    b.begin_block(None)?;
    let g = b.load(v3, None, gid, None, [])?;
    let x = b.composite_extract(u32t, None, g, [0])?;
    let pf = b.access_chain(p_pcu, None, pcv, [c0])?;
    let first = b.load(u32t, None, pf, None, [])?;
    let pe = b.access_chain(p_pcu, None, pcv, [c1])?;
    let end = b.load(u32t, None, pe, None, [])?;
    let i = b.i_add(u32t, None, x, first)?;
    let inside = b.u_less_than(bool_, None, i, end)?;
    let (l_body, l_store, l_join, l_end) = (b.id(), b.id(), b.id(), b.id());
    b.selection_merge(l_end, SelectionControl::NONE)?;
    b.branch_conditional(inside, l_body, l_end, [])?;
    b.begin_block(Some(l_body))?;
    let pw = b.access_chain(p_u, None, bufs[0], [c0, i])?;
    let w = b.load(u32t, None, pw, None, [])?;
    let pp = b.access_chain(p_u, None, bufs[1], [c0, i])?;
    let old = b.load(u32t, None, pp, None, [])?;
    let changed = b.i_not_equal(bool_, None, w, old)?;
    b.selection_merge(l_join, SelectionControl::NONE)?;
    b.branch_conditional(changed, l_store, l_join, [])?;
    b.begin_block(Some(l_store))?;
    let ph = b.access_chain(p_u, None, bufs[2], [c0, i])?;
    b.store(ph, w, None, [])?;
    b.branch(l_join)?;
    b.begin_block(Some(l_join))?;
    b.branch(l_end)?;
    b.begin_block(Some(l_end))?;
    b.ret()?;
    b.end_function()?;
    b.entry_point(ExecutionModel::GLCompute, f, "main", [gid]);
    b.execution_mode(f, ExecutionMode::LocalSize, [MERGE_LOCAL_SIZE, 1, 1]);
    Ok(finish(b))
}

/// Dwords per entry of `shadow_merge_many`'s table.
pub const MERGE_ENTRY_DWORDS: u32 = 8;
/// Entries one `shadow_merge_many` dispatch takes (its search's reach).
pub const MERGE_MANY_MAX: u32 = 256;

/// The write-back of several shadows in one dispatch (`shadow_merge` for
/// each): binding 0 holds their working and pristine copies, binding 1 the
/// table: `n` entries (push constant 1, at most MERGE_MANY_MAX) from dword
/// `at` (push constant 0), MERGE_ENTRY_DWORDS each: [first workgroup, the
/// working copy's dword offset in binding 0, the pristine copy's, first
/// dword, end dword, the destination's device address (low, high: guest
/// memory at the copy's start), 0], in increasing first-workgroup order from
/// 0. Workgroup g takes the last entry whose first workgroup is at most g
/// (an unrolled binary search) and its dwords first + (g - first workgroup)
/// * MERGE_LOCAL_SIZE + local x below end: one that differs from its
/// pristine copy is stored to the destination + 4 * index.
pub fn shadow_merge_many() -> Vec<u32> {
    build_merge_many().expect("shadow merge (many) kernel")
}

fn build_merge_many() -> Result<Vec<u32>, rspirv::dr::Error> {
    let lit = Operand::LiteralBit32;
    let mut b = Builder::new();
    b.set_version(1, 3);
    b.capability(Capability::Shader);
    b.capability(Capability::Int64);
    b.capability(Capability::PhysicalStorageBufferAddresses);
    b.extension("SPV_KHR_storage_buffer_storage_class");
    b.extension("SPV_KHR_physical_storage_buffer");
    b.memory_model(spirv::AddressingModel::PhysicalStorageBuffer64, spirv::MemoryModel::GLSL450);
    let void = b.type_void();
    let bool_ = b.type_bool();
    let u32t = b.type_int(32, 0);
    let u64t = b.type_int(64, 0);
    let v3 = b.type_vector(u32t, 3);
    let rta = b.type_runtime_array(u32t);
    b.decorate(rta, Decoration::ArrayStride, [lit(4)]);
    let st = b.type_struct([rta]);
    b.decorate(st, Decoration::Block, []);
    b.member_decorate(st, 0, Decoration::Offset, [lit(0)]);
    let p_st = b.type_pointer(None, StorageClass::StorageBuffer, st);
    let p_u = b.type_pointer(None, StorageClass::StorageBuffer, u32t);
    let p_dev = b.type_pointer(None, StorageClass::PhysicalStorageBuffer, u32t);
    let pc = b.type_struct([u32t, u32t]);
    b.decorate(pc, Decoration::Block, []);
    b.member_decorate(pc, 0, Decoration::Offset, [lit(0)]);
    b.member_decorate(pc, 1, Decoration::Offset, [lit(4)]);
    let p_pc = b.type_pointer(None, StorageClass::PushConstant, pc);
    let p_pcu = b.type_pointer(None, StorageClass::PushConstant, u32t);
    let p_in = b.type_pointer(None, StorageClass::Input, v3);
    let lid_v = global(&mut b, p_in, StorageClass::Input);
    b.decorate(lid_v, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::LocalInvocationId)]);
    let wid_v = global(&mut b, p_in, StorageClass::Input);
    b.decorate(wid_v, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::WorkgroupId)]);
    let mut bufs = [0; 2];
    for (i, v) in bufs.iter_mut().enumerate() {
        *v = global(&mut b, p_st, StorageClass::StorageBuffer);
        b.decorate(*v, Decoration::DescriptorSet, [lit(0)]);
        b.decorate(*v, Decoration::Binding, [lit(i as u32)]);
        b.decorate(*v, Decoration::NonWritable, []);
    }
    let (copies, table) = (bufs[0], bufs[1]);
    let pcv = global(&mut b, p_pc, StorageClass::PushConstant);
    let c = |b: &mut Builder, v: u32| b.constant_bit32(u32t, v);
    let (c0, c1, c4) = (c(&mut b, 0), c(&mut b, 1), c(&mut b, 4));
    let c32_64 = b.constant_bit64(u64t, 32);
    let ced = c(&mut b, MERGE_ENTRY_DWORDS);
    let cls = c(&mut b, MERGE_LOCAL_SIZE);
    let fty = b.type_function(void, []);
    let f = b.begin_function(void, None, FunctionControl::NONE, fty)?;
    b.begin_block(None)?;
    let l = b.load(v3, None, lid_v, None, [])?;
    let lx = b.composite_extract(u32t, None, l, [0])?;
    let w = b.load(v3, None, wid_v, None, [])?;
    let g = b.composite_extract(u32t, None, w, [0])?;
    let pa = b.access_chain(p_pcu, None, pcv, [c0])?;
    let at = b.load(u32t, None, pa, None, [])?;
    let pn = b.access_chain(p_pcu, None, pcv, [c1])?;
    let n = b.load(u32t, None, pn, None, [])?;
    let word = |b: &mut Builder, e: Word, k: u32| -> Result<Word, rspirv::dr::Error> {
        let ck = b.constant_bit32(u32t, k);
        let base = b.i_mul(u32t, None, e, ced)?;
        let i = b.i_add(u32t, None, at, base)?;
        let i = b.i_add(u32t, None, i, ck)?;
        let p = b.access_chain(p_u, None, table, [c0, i])?;
        b.load(u32t, None, p, None, [])
    };
    // The last entry whose first workgroup is at most g.
    let mut lo = c0;
    let mut step = MERGE_MANY_MAX / 2;
    while step > 0 {
        let cs = b.constant_bit32(u32t, step);
        let cand = b.i_add(u32t, None, lo, cs)?;
        let inr = b.u_less_than(bool_, None, cand, n)?;
        // Entries past n are not read (their index is clamped to 0).
        let safe = b.select(u32t, None, inr, cand, c0)?;
        let wg = word(&mut b, safe, 0)?;
        let le = b.u_less_than_equal(bool_, None, wg, g)?;
        let take = b.logical_and(bool_, None, inr, le)?;
        lo = b.select(u32t, None, take, cand, lo)?;
        step /= 2;
    }
    let wg0 = word(&mut b, lo, 0)?;
    let wdw = word(&mut b, lo, 1)?;
    let pdw = word(&mut b, lo, 2)?;
    let first = word(&mut b, lo, 3)?;
    let end = word(&mut b, lo, 4)?;
    let dlo = word(&mut b, lo, 5)?;
    let dhi = word(&mut b, lo, 6)?;
    let rel = b.i_sub(u32t, None, g, wg0)?;
    let rel = b.i_mul(u32t, None, rel, cls)?;
    let i = b.i_add(u32t, None, first, rel)?;
    let i = b.i_add(u32t, None, i, lx)?;
    let inside = b.u_less_than(bool_, None, i, end)?;
    let (l_body, l_store, l_join, l_end) = (b.id(), b.id(), b.id(), b.id());
    b.selection_merge(l_end, SelectionControl::NONE)?;
    b.branch_conditional(inside, l_body, l_end, [])?;
    b.begin_block(Some(l_body))?;
    let wi = b.i_add(u32t, None, wdw, i)?;
    let pw = b.access_chain(p_u, None, copies, [c0, wi])?;
    let wv = b.load(u32t, None, pw, None, [])?;
    let pi = b.i_add(u32t, None, pdw, i)?;
    let pp = b.access_chain(p_u, None, copies, [c0, pi])?;
    let old = b.load(u32t, None, pp, None, [])?;
    let changed = b.i_not_equal(bool_, None, wv, old)?;
    b.selection_merge(l_join, SelectionControl::NONE)?;
    b.branch_conditional(changed, l_store, l_join, [])?;
    b.begin_block(Some(l_store))?;
    let lo64 = b.u_convert(u64t, None, dlo)?;
    let hi64 = b.u_convert(u64t, None, dhi)?;
    let hi64 = b.shift_left_logical(u64t, None, hi64, c32_64)?;
    let base = b.bitwise_or(u64t, None, lo64, hi64)?;
    let i4 = b.i_mul(u32t, None, i, c4)?;
    let i64_ = b.u_convert(u64t, None, i4)?;
    let a = b.i_add(u64t, None, base, i64_)?;
    let ptr = b.convert_u_to_ptr(p_dev, None, a)?;
    b.store(ptr, wv, Some(spirv::MemoryAccess::ALIGNED), [lit(4)])?;
    b.branch(l_join)?;
    b.begin_block(Some(l_join))?;
    b.branch(l_end)?;
    b.begin_block(Some(l_end))?;
    b.ret()?;
    b.end_function()?;
    b.entry_point(ExecutionModel::GLCompute, f, "main", [lid_v, wid_v]);
    b.execution_mode(f, ExecutionMode::LocalSize, [MERGE_LOCAL_SIZE, 1, 1]);
    Ok(finish(b))
}

/// The written-bit map's layout (`Spec::write_marks`), in u32 words of its
/// buffer: one bit per dword of the mirror's span (MARK_SPAN_BYTES), then
/// one bit per 4 KiB page of it (pages with marks in the batch running),
/// then the batch's touched-page list: [count, 1, 1, 0] (an indirect
/// dispatch's arguments) and up to MARK_LIST_CAP page indices.
pub const MARK_SPAN_BYTES: u64 = 32 << 30;
pub const MARK_WORDS: u32 = (MARK_SPAN_BYTES / 128) as u32;
pub const MARK_PAGE_BITS_AT: u32 = MARK_WORDS;
pub const MARK_LIST_AT: u32 = MARK_PAGE_BITS_AT + (MARK_SPAN_BYTES / 4096 / 32) as u32;
pub const MARK_LIST_CAP: u32 = 1 << 20;
/// Then one bit per page: the counting write-back's buckets
/// (`mirror_scatter_counting`: WB_BUCKETS dword counts, then WB_BUCKETS
/// page counts), else unused.
pub const MARK_AUX_AT: u32 = MARK_LIST_AT + 4 + MARK_LIST_CAP;
pub const MARK_AUX_WORDS: u32 = (MARK_SPAN_BYTES / 4096 / 32) as u32;
/// Then one bit per page: front end 4's held pages as the GPU sees them
/// (C5, `Spec::marks_held`: stores into them set no marks; the runtime
/// copies its held map here, a held bit set only after the host holds the
/// page and cleared before a batch that may write it again is pushed).
pub const MARK_HELD_AT: u32 = MARK_AUX_AT + MARK_AUX_WORDS;
pub const MARK_HELD_WORDS: u32 = (MARK_SPAN_BYTES / 4096 / 32) as u32;
pub const MARK_TOTAL_WORDS: u32 = MARK_HELD_AT + MARK_HELD_WORDS;
/// `mirror_scatter_counting`'s buckets: 2^WB_BUCKET_SHIFT pages (1 MiB).
pub const WB_BUCKET_SHIFT: u32 = 8;
pub const WB_BUCKETS: u32 = (MARK_SPAN_BYTES / 4096 >> WB_BUCKET_SHIFT) as u32;
/// Then a bit per bucket: its pages' dwords are left out of the counting
/// write-back's stores (diagnosis, the runtime's `wbb lazy`).
pub const WB_LAZY_AT: u32 = MARK_AUX_AT + 2 * WB_BUCKETS;
const _: () = assert!(2 * WB_BUCKETS + WB_BUCKETS / 32 <= MARK_AUX_WORDS);

/// Workgroup size of `mirror_gather`: one invocation per mark word of a
/// page.
pub const GATHER_LOCAL_SIZE: u32 = 32;
/// Dwords per record of `mirror_gather`: the page's index and its 32 mask
/// words.
pub const GATHER_MASK_RECORD_DWORDS: u32 = 1 + 32;
/// Dwords before the first record: the record count, the touched-page
/// list's count (list mode), two unused.
pub const GATHER_HEADER_DWORDS: u32 = 4;

/// Mirror mode's write-back gather: workgroup g takes a page of the mirror,
/// with flags bit 0 the g-th of the touched-page list (MARK_LIST_AT; past
/// its count or MARK_LIST_CAP it does nothing; workgroup 0 copies the
/// list's count to output dword 1), else page `first_page + g` for g below
/// `pages`. Binding 0 is the whole written-bit map, binding 1 the host
/// output: dword 0 counts records, records start at dword
/// GATHER_HEADER_DWORDS. A page with marked dwords takes a record (while
/// fewer than `cap` were taken): its index and its 32 mask words, whose
/// bits it clears; a page over the capacity keeps its bits (a later range
/// gather takes them). Every page taken gets its touched bit cleared. Push
/// constants `{pages, cap, first_page, flags}`.
pub fn mirror_gather() -> Vec<u32> {
    build_gather().expect("mirror gather kernel")
}

fn build_gather() -> Result<Vec<u32>, rspirv::dr::Error> {
    let lit = Operand::LiteralBit32;
    let mut b = Builder::new();
    b.set_version(1, 3);
    b.capability(Capability::Shader);
    b.capability(Capability::GroupNonUniform);
    b.capability(Capability::GroupNonUniformVote);
    b.capability(Capability::GroupNonUniformBallot);
    b.extension("SPV_KHR_storage_buffer_storage_class");
    b.memory_model(spirv::AddressingModel::Logical, spirv::MemoryModel::GLSL450);
    let void = b.type_void();
    let bool_ = b.type_bool();
    let u32t = b.type_int(32, 0);
    let v3 = b.type_vector(u32t, 3);
    let rta = b.type_runtime_array(u32t);
    b.decorate(rta, Decoration::ArrayStride, [lit(4)]);
    let st = b.type_struct([rta]);
    b.decorate(st, Decoration::Block, []);
    b.member_decorate(st, 0, Decoration::Offset, [lit(0)]);
    let p_st = b.type_pointer(None, StorageClass::StorageBuffer, st);
    let p_u = b.type_pointer(None, StorageClass::StorageBuffer, u32t);
    let pc = b.type_struct([u32t, u32t, u32t, u32t]);
    b.decorate(pc, Decoration::Block, []);
    for (k, off) in [0u32, 4, 8, 12].into_iter().enumerate() {
        b.member_decorate(pc, k as u32, Decoration::Offset, [lit(off)]);
    }
    let p_pc = b.type_pointer(None, StorageClass::PushConstant, pc);
    let p_pcu = b.type_pointer(None, StorageClass::PushConstant, u32t);
    let p_in = b.type_pointer(None, StorageClass::Input, v3);
    let lid_v = global(&mut b, p_in, StorageClass::Input);
    b.decorate(lid_v, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::LocalInvocationId)]);
    let wid_v = global(&mut b, p_in, StorageClass::Input);
    b.decorate(wid_v, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::WorkgroupId)]);
    let mut bufs = [0; 2];
    for (i, v) in bufs.iter_mut().enumerate() {
        *v = global(&mut b, p_st, StorageClass::StorageBuffer);
        b.decorate(*v, Decoration::DescriptorSet, [lit(0)]);
        b.decorate(*v, Decoration::Binding, [lit(i as u32)]);
    }
    let (marks, out) = (bufs[0], bufs[1]);
    let pcv = global(&mut b, p_pc, StorageClass::PushConstant);
    let c = |b: &mut Builder, v: u32| b.constant_bit32(u32t, v);
    let (c0, c1, c2, c3, c5, c31, c32) = (c(&mut b, 0), c(&mut b, 1), c(&mut b, 2), c(&mut b, 3), c(&mut b, 5), c(&mut b, 31), c(&mut b, 32));
    let list_at = c(&mut b, MARK_LIST_AT);
    let list_first = c(&mut b, MARK_LIST_AT + 4);
    let list_cap = c(&mut b, MARK_LIST_CAP);
    let bits_at = c(&mut b, MARK_PAGE_BITS_AT);
    let rec_dw = c(&mut b, GATHER_MASK_RECORD_DWORDS);
    let hdr = c(&mut b, GATHER_HEADER_DWORDS);
    let scope_sg = c(&mut b, 3);
    let scope_dev = c(&mut b, 1);
    let sem_none = c0;
    let fty = b.type_function(void, []);
    let f = b.begin_function(void, None, FunctionControl::NONE, fty)?;
    b.begin_block(None)?;
    let l = b.load(v3, None, lid_v, None, [])?;
    let lid = b.composite_extract(u32t, None, l, [0])?;
    let w = b.load(v3, None, wid_v, None, [])?;
    let g = b.composite_extract(u32t, None, w, [0])?;
    let pc_at = |b: &mut Builder, k: Word| -> Result<Word, rspirv::dr::Error> {
        let p = b.access_chain(p_pcu, None, pcv, [k])?;
        b.load(u32t, None, p, None, [])
    };
    let pages = pc_at(&mut b, c0)?;
    let cap = pc_at(&mut b, c1)?;
    let first_page = pc_at(&mut b, c2)?;
    let flags = pc_at(&mut b, c3)?;
    let lb = b.bitwise_and(u32t, None, flags, c1)?;
    let list = b.i_not_equal(bool_, None, lb, c0)?;
    let is0 = b.i_equal(bool_, None, lid, c0)?;
    // List mode: the list's count (workgroup 0 copies it out).
    let pcount = b.access_chain(p_u, None, marks, [c0, list_at])?;
    let lcount = b.load(u32t, None, pcount, None, [])?;
    let g0 = b.i_equal(bool_, None, g, c0)?;
    let copy_count = b.logical_and(bool_, None, list, g0)?;
    let copy_count = b.logical_and(bool_, None, copy_count, is0)?;
    let (l_cc, l_ccd) = (b.id(), b.id());
    b.selection_merge(l_ccd, SelectionControl::NONE)?;
    b.branch_conditional(copy_count, l_cc, l_ccd, [])?;
    b.begin_block(Some(l_cc))?;
    let po1 = b.access_chain(p_u, None, out, [c0, c1])?;
    b.store(po1, lcount, None, [])?;
    b.branch(l_ccd)?;
    b.begin_block(Some(l_ccd))?;
    let under = b.u_less_than(bool_, None, lcount, list_cap)?;
    let lim_list = b.select(u32t, None, under, lcount, list_cap)?;
    let limit = b.select(u32t, None, list, lim_list, pages)?;
    let inside = b.u_less_than(bool_, None, g, limit)?;
    let (l_in, l_end) = (b.id(), b.id());
    b.selection_merge(l_end, SelectionControl::NONE)?;
    b.branch_conditional(inside, l_in, l_end, [])?;
    b.begin_block(Some(l_in))?;
    let li = b.i_add(u32t, None, list_first, g)?;
    let pli = b.access_chain(p_u, None, marks, [c0, li])?;
    let from_list = b.load(u32t, None, pli, None, [])?;
    let from_range = b.i_add(u32t, None, first_page, g)?;
    let page = b.select(u32t, None, list, from_list, from_range)?;
    let p32 = b.i_mul(u32t, None, page, c32)?;
    let wi = b.i_add(u32t, None, p32, lid)?;
    let pm = b.access_chain(p_u, None, marks, [c0, wi])?;
    let mw = b.load(u32t, None, pm, None, [])?;
    let nz = b.i_not_equal(bool_, None, mw, c0)?;
    let any = b.group_non_uniform_any(bool_, None, scope_sg, nz)?;
    // The page's touched bit, cleared.
    let (l_pb, l_pbd) = (b.id(), b.id());
    b.selection_merge(l_pbd, SelectionControl::NONE)?;
    b.branch_conditional(is0, l_pb, l_pbd, [])?;
    b.begin_block(Some(l_pb))?;
    let pw = b.shift_right_logical(u32t, None, page, c5)?;
    let pwi = b.i_add(u32t, None, bits_at, pw)?;
    let pbit = b.bitwise_and(u32t, None, page, c31)?;
    let pmask = b.shift_left_logical(u32t, None, c1, pbit)?;
    let pinv = b.not(u32t, None, pmask)?;
    let ppb = b.access_chain(p_u, None, marks, [c0, pwi])?;
    b.atomic_and(u32t, None, ppb, scope_dev, sem_none, pinv)?;
    b.branch(l_pbd)?;
    b.begin_block(Some(l_pbd))?;
    let (l_rec, l_recd) = (b.id(), b.id());
    b.selection_merge(l_recd, SelectionControl::NONE)?;
    b.branch_conditional(any, l_rec, l_recd, [])?;
    b.begin_block(Some(l_rec))?;
    // Lane 0 takes a record; the others learn its slot.
    let (l_t, l_td) = (b.id(), b.id());
    b.selection_merge(l_td, SelectionControl::NONE)?;
    b.branch_conditional(is0, l_t, l_td, [])?;
    b.begin_block(Some(l_t))?;
    let pcnt = b.access_chain(p_u, None, out, [c0, c0])?;
    let s_taken = b.atomic_i_add(u32t, None, pcnt, scope_dev, sem_none, c1)?;
    b.branch(l_td)?;
    b.begin_block(Some(l_td))?;
    let s_phi = b.phi(u32t, None, [(s_taken, l_t), (c0, l_rec)])?;
    let slot = b.group_non_uniform_broadcast_first(u32t, None, scope_sg, s_phi)?;
    let room = b.u_less_than(bool_, None, slot, cap)?;
    let (l_r, l_rd) = (b.id(), b.id());
    b.selection_merge(l_rd, SelectionControl::NONE)?;
    b.branch_conditional(room, l_r, l_rd, [])?;
    b.begin_block(Some(l_r))?;
    let sr = b.i_mul(u32t, None, slot, rec_dw)?;
    let rec = b.i_add(u32t, None, hdr, sr)?;
    let (l_h, l_hd) = (b.id(), b.id());
    b.selection_merge(l_hd, SelectionControl::NONE)?;
    b.branch_conditional(is0, l_h, l_hd, [])?;
    b.begin_block(Some(l_h))?;
    let ph = b.access_chain(p_u, None, out, [c0, rec])?;
    b.store(ph, page, None, [])?;
    b.branch(l_hd)?;
    b.begin_block(Some(l_hd))?;
    let r1 = b.i_add(u32t, None, rec, c1)?;
    let ri = b.i_add(u32t, None, r1, lid)?;
    let pr = b.access_chain(p_u, None, out, [c0, ri])?;
    b.store(pr, mw, None, [])?;
    let inv = b.not(u32t, None, mw)?;
    let pm2 = b.access_chain(p_u, None, marks, [c0, wi])?;
    b.atomic_and(u32t, None, pm2, scope_dev, sem_none, inv)?;
    b.branch(l_rd)?;
    b.begin_block(Some(l_rd))?;
    b.branch(l_recd)?;
    b.begin_block(Some(l_recd))?;
    b.branch(l_end)?;
    b.begin_block(Some(l_end))?;
    b.ret()?;
    b.end_function()?;
    b.entry_point(ExecutionModel::GLCompute, f, "main", [lid_v, wid_v]);
    b.execution_mode(f, ExecutionMode::LocalSize, [GATHER_LOCAL_SIZE, 1, 1]);
    Ok(finish(b))
}

/// Counters of `mirror_scatter` (binding 1): pages written back, dwords,
/// pages with marks but no guest page-table entry (their dwords are lost to
/// guest memory), scatters that found the touched-page list past
/// MARK_LIST_CAP; four more unused (the lazy write-back study's census,
/// FINDINGS.md 2026-10-31 night).
pub const SCATTER_COUNTERS: u32 = 8;

/// Workgroup size of `mirror_scatter`: invocation t copies dwords t, t +
/// 256, t + 512 and t + 768 of its page, so that a subgroup's stores are
/// consecutive dwords (one transfer across PCIe rather than one per dword).
pub const SCATTER_LOCAL_SIZE: u32 = 256;

/// Front end 2's write-back (docs/FRONTEND2.md "Coherence"): workgroup g
/// takes the g-th page of the touched-page list (MARK_LIST_AT; past its
/// count or MARK_LIST_CAP it does nothing) and stores every dword its
/// written-bit map marks from the mirror into guest memory, then clears the
/// page's mask words and its touched bit. The mirror's span starts at
/// device address `mirror`; guest memory is where the guest page table
/// (`table`: one u64 device address per 4 KiB page of the span, 0 where
/// nothing is mapped) puts the page. Binding 0 is the whole written-bit
/// map, binding 1 the SCATTER_COUNTERS counters. Push constants `{mirror
/// (low, high), table (low, high)}`.
pub fn mirror_scatter() -> Vec<u32> {
    build_scatter(false, false, false, 0, false, false).expect("mirror scatter kernel")
}

/// `mirror_scatter` emptying the touched-page list itself: workgroup 0's
/// first invocation takes the list's count and stores 0 there (an atomic
/// exchange; the indirect dispatch read the count already), and the other
/// workgroups never read it (they are bounded by MARK_LIST_CAP alone: the
/// dispatch made as many as the count), so the write-back needs no fill of
/// the count and no barrier before one.
pub fn mirror_scatter_reset() -> Vec<u32> {
    build_scatter(true, false, false, 0, false, false).expect("mirror scatter kernel (emptying the list)")
}

/// `mirror_scatter_reset` that also adds, per bucket of 2^WB_BUCKET_SHIFT
/// pages of the span, the dwords it writes back and the pages with any into
/// the map's aux region ([dwords by bucket, then pages by bucket];
/// diagnosis, the runtime's `DS_WB_BUCKETS`), and stores nothing for pages
/// of buckets whose bit at WB_LAZY_AT is set (their marks cleared, their
/// dwords counted as if stored).
pub fn mirror_scatter_counting() -> Vec<u32> {
    build_scatter(true, true, false, 0, false, false).expect("mirror scatter kernel (counting buckets)")
}

/// `mirror_scatter_reset` that also counts what holding pages would leave
/// out (diagnosis, the runtime's `DS_FE2_HOLD=1`; FRONTEND2.md "GPU-held
/// pages"): a bitmap of held pages (a bit per page of the span, bit i of
/// word i / 32) at the device address in push constants 4-5 (non-zero), and
/// for each listed page whose bit is set its marked dwords are added to
/// counter 4 and the page to counter 5 (as stored or not); stores unchanged.
/// A page with marked dwords also gets its bit in the map's aux region (bit
/// i of word MARK_AUX_AT + i / 32: written back since the runtime last read
/// and cleared them).
pub fn mirror_scatter_hold_census() -> Vec<u32> {
    build_scatter(true, false, true, 0, false, false).expect("mirror scatter kernel (hold census)")
}

/// `mirror_scatter_reset` that also counts the pages it stores unchanged
/// (diagnosis, the runtime's `DS_WB_SAME=1`): before each store the dword's
/// copy in guest memory is read and compared; a page whose marked dwords
/// all equal it adds them to counter 4 and itself to counter 5 (stores
/// unchanged).
pub fn mirror_scatter_same_census() -> Vec<u32> {
    build_scatter(true, false, false, 1, false, false).expect("mirror scatter kernel (same-page census)")
}

/// `mirror_scatter_reset` that leaves out pages it would store unchanged (the
/// runtime's default write-back since 2026-11-05): a 64-bit hash of the page's whole mirror copy
/// (video memory alone) is compared with the one kept at its last store in
/// a table at the device address in push constants 4-5 (8 bytes a page of
/// the span; 0: none, as the runtime clears it wherever an upload or a
/// mapping change may have changed guest memory); equal: the page is left
/// out (guest memory holds those words), else its marked dwords are stored
/// and the hash kept. Marks and touched bit are cleared either way. A false
/// match needs a 64-bit hash collision. Counters 4 and 5 add the dwords and
/// pages left out (counter 1 counts those stored).
pub fn mirror_scatter_same_skip() -> Vec<u32> {
    build_scatter(true, false, false, 2, false, false).expect("mirror scatter kernel (skipping unchanged pages)")
}

/// `mirror_scatter_reset` storing the dwords of 32-byte sectors whose marks
/// form two runs or more one dword per line in each store instruction
/// (invocation l of a subgroup takes line l, the subgroups the line's dwords
/// in turn), sectors with one run (full ones too) as before: a store instruction whose marked dwords leave holes in
/// one line runs ~100x slower into host memory on the RTX 4090 than one
/// that writes single dwords of different lines (FINDINGS.md 2026-11-09:
/// 2 of every 3 dwords marked 66 ms for 2,048 pages, 32 isolated dwords a
/// page 0.42 ms). The same dwords are stored.
pub fn mirror_scatter_split() -> Vec<u32> {
    build_scatter(true, false, false, 0, true, false).expect("mirror scatter kernel (split lines)")
}

/// `mirror_scatter_split` leaving held pages in the mirror (the runtime's
/// front end 4 holds, FRONTEND4.md C4): a bitmap of held pages (a bit per
/// page of the span, bit i of word i / 32) at the device address in push
/// constants 4-5; a listed page whose bit is set stores nothing and keeps
/// its mask words (its marked dwords stay pending in the mirror until the
/// runtime takes them), its touched bit cleared as ever (a later mark lists
/// it again); its marked dwords add to counter 4 and the page to counter 5.
/// A page stored with marked dwords gets its bit in the map's aux region
/// (bit i of word MARK_AUX_AT + i / 32: written back since the runtime last
/// read and cleared them).
pub fn mirror_scatter_held() -> Vec<u32> {
    build_scatter(true, false, false, 0, true, true).expect("mirror scatter kernel (held pages left out)")
}

fn build_scatter(reset: bool, count: bool, hold: bool, same: u8, split: bool, skip_held: bool) -> Result<Vec<u32>, rspirv::dr::Error> {
    let lit = Operand::LiteralBit32;
    let mut b = Builder::new();
    b.set_version(1, 3);
    b.capability(Capability::Shader);
    b.capability(Capability::Int64);
    b.capability(Capability::PhysicalStorageBufferAddresses);
    b.extension("SPV_KHR_storage_buffer_storage_class");
    b.extension("SPV_KHR_physical_storage_buffer");
    b.memory_model(spirv::AddressingModel::PhysicalStorageBuffer64, spirv::MemoryModel::GLSL450);
    let void = b.type_void();
    let bool_ = b.type_bool();
    let u32t = b.type_int(32, 0);
    let u64t = b.type_int(64, 0);
    let v3 = b.type_vector(u32t, 3);
    let rta = b.type_runtime_array(u32t);
    b.decorate(rta, Decoration::ArrayStride, [lit(4)]);
    let st = b.type_struct([rta]);
    b.decorate(st, Decoration::Block, []);
    b.member_decorate(st, 0, Decoration::Offset, [lit(0)]);
    let p_st = b.type_pointer(None, StorageClass::StorageBuffer, st);
    let p_u = b.type_pointer(None, StorageClass::StorageBuffer, u32t);
    let p_dev = b.type_pointer(None, StorageClass::PhysicalStorageBuffer, u32t);
    let p_dev64 = b.type_pointer(None, StorageClass::PhysicalStorageBuffer, u64t);
    // (The skipping write-back: 6-7 the other family's table, whose entry
    // of a page this one stores is cleared. 8-9: the zero-known bitmap,
    // every variant.)
    let pc_members = 10;
    let pc = b.type_struct(vec![u32t; pc_members]);
    b.decorate(pc, Decoration::Block, []);
    for k in 0..pc_members as u32 {
        b.member_decorate(pc, k, Decoration::Offset, [lit(4 * k)]);
    }
    let p_pc = b.type_pointer(None, StorageClass::PushConstant, pc);
    let p_pcu = b.type_pointer(None, StorageClass::PushConstant, u32t);
    let p_in = b.type_pointer(None, StorageClass::Input, v3);
    let lid_v = global(&mut b, p_in, StorageClass::Input);
    b.decorate(lid_v, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::LocalInvocationId)]);
    let wid_v = global(&mut b, p_in, StorageClass::Input);
    b.decorate(wid_v, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::WorkgroupId)]);
    let mut bufs = [0; 2];
    for (i, v) in bufs.iter_mut().enumerate() {
        *v = global(&mut b, p_st, StorageClass::StorageBuffer);
        b.decorate(*v, Decoration::DescriptorSet, [lit(0)]);
        b.decorate(*v, Decoration::Binding, [lit(i as u32)]);
    }
    let (marks, counters) = (bufs[0], bufs[1]);
    let pcv = global(&mut b, p_pc, StorageClass::PushConstant);
    let c = |b: &mut Builder, v: u32| b.constant_bit32(u32t, v);
    let (c0, c1, c2, c3, c5, c31, c32) = (c(&mut b, 0), c(&mut b, 1), c(&mut b, 2), c(&mut b, 3), c(&mut b, 5), c(&mut b, 31), c(&mut b, 32));
    let c32_64 = b.constant_bit64(u64t, 32);
    let c0_64 = b.constant_bit64(u64t, 0);
    let c8_64 = b.constant_bit64(u64t, 8);
    let c4096_64 = b.constant_bit64(u64t, 4096);
    let list_at = c(&mut b, MARK_LIST_AT);
    let list_first = c(&mut b, MARK_LIST_AT + 4);
    let list_cap = c(&mut b, MARK_LIST_CAP);
    let bits_at = c(&mut b, MARK_PAGE_BITS_AT);
    let scope_dev = c(&mut b, 1);
    let scope_wg = c(&mut b, 2);
    // AcquireRelease | UniformMemory: the mask words read before any is cleared.
    let sem_wg = c(&mut b, 0x8 | 0x40);
    let sem_none = c0;
    let fty = b.type_function(void, []);
    let f = b.begin_function(void, None, FunctionControl::NONE, fty)?;
    b.begin_block(None)?;
    let l = b.load(v3, None, lid_v, None, [])?;
    let lid = b.composite_extract(u32t, None, l, [0])?;
    let w = b.load(v3, None, wid_v, None, [])?;
    let g = b.composite_extract(u32t, None, w, [0])?;
    let pc_at = |b: &mut Builder, k: Word| -> Result<Word, rspirv::dr::Error> {
        let p = b.access_chain(p_pcu, None, pcv, [k])?;
        b.load(u32t, None, p, None, [])
    };
    let addr64 = |b: &mut Builder, lo: Word, hi: Word| -> Result<Word, rspirv::dr::Error> {
        let lo64 = b.u_convert(u64t, None, lo)?;
        let hi64 = b.u_convert(u64t, None, hi)?;
        let hi64 = b.shift_left_logical(u64t, None, hi64, c32_64)?;
        b.bitwise_or(u64t, None, lo64, hi64)
    };
    let mlo = pc_at(&mut b, c0)?;
    let mhi = pc_at(&mut b, c1)?;
    let tlo = pc_at(&mut b, c2)?;
    let thi = pc_at(&mut b, c3)?;
    let mirror = addr64(&mut b, mlo, mhi)?;
    let table = addr64(&mut b, tlo, thi)?;
    let is0 = b.i_equal(bool_, None, lid, c0)?;
    let pcount = b.access_chain(p_u, None, marks, [c0, list_at])?;
    let inside = if reset {
        // Workgroup 0's first invocation takes the count, empties the list
        // and counts a list past its capacity.
        let g0 = b.i_equal(bool_, None, g, c0)?;
        let first = b.logical_and(bool_, None, g0, is0)?;
        let (l_rs, l_rsd) = (b.id(), b.id());
        b.selection_merge(l_rsd, SelectionControl::NONE)?;
        b.branch_conditional(first, l_rs, l_rsd, [])?;
        b.begin_block(Some(l_rs))?;
        let lcount = b.atomic_exchange(u32t, None, pcount, scope_dev, sem_none, c0)?;
        let over = b.u_greater_than(bool_, None, lcount, list_cap)?;
        let (l_ov, l_ovd) = (b.id(), b.id());
        b.selection_merge(l_ovd, SelectionControl::NONE)?;
        b.branch_conditional(over, l_ov, l_ovd, [])?;
        b.begin_block(Some(l_ov))?;
        let pov = b.access_chain(p_u, None, counters, [c0, c3])?;
        b.atomic_i_add(u32t, None, pov, scope_dev, sem_none, c1)?;
        b.branch(l_ovd)?;
        b.begin_block(Some(l_ovd))?;
        b.branch(l_rsd)?;
        b.begin_block(Some(l_rsd))?;
        // (Uniform in the workgroup: the barrier below is inside it.)
        b.u_less_than(bool_, None, g, list_cap)?
    } else {
        let lcount = b.load(u32t, None, pcount, None, [])?;
        // Workgroup 0 counts a list past its capacity.
        let g0 = b.i_equal(bool_, None, g, c0)?;
        let over = b.u_greater_than(bool_, None, lcount, list_cap)?;
        let note_over = b.logical_and(bool_, None, g0, is0)?;
        let note_over = b.logical_and(bool_, None, note_over, over)?;
        let (l_ov, l_ovd) = (b.id(), b.id());
        b.selection_merge(l_ovd, SelectionControl::NONE)?;
        b.branch_conditional(note_over, l_ov, l_ovd, [])?;
        b.begin_block(Some(l_ov))?;
        let pov = b.access_chain(p_u, None, counters, [c0, c3])?;
        b.atomic_i_add(u32t, None, pov, scope_dev, sem_none, c1)?;
        b.branch(l_ovd)?;
        b.begin_block(Some(l_ovd))?;
        let under = b.u_less_than(bool_, None, lcount, list_cap)?;
        let limit = b.select(u32t, None, under, lcount, list_cap)?;
        // (Uniform in the workgroup: the barrier below is inside it.)
        b.u_less_than(bool_, None, g, limit)?
    };
    let (l_in, l_end) = (b.id(), b.id());
    b.selection_merge(l_end, SelectionControl::NONE)?;
    b.branch_conditional(inside, l_in, l_end, [])?;
    b.begin_block(Some(l_in))?;
    let page = {
        let li = b.i_add(u32t, None, list_first, g)?;
        let pli = b.access_chain(p_u, None, marks, [c0, li])?;
        b.load(u32t, None, pli, None, [])?
    };
    // (A page past the guest page table is never read there or in the map:
    // stored as unmapped, counted lost. Front end 3's C6 met one: a page
    // number no store's mark gives.)
    let c_pages = c(&mut b, ((crate::translate::PT_END - crate::translate::PT_BASE) >> crate::translate::PT_PAGE_SHIFT) as u32);
    let page_in = b.u_less_than(bool_, None, page, c_pages)?;
    let page = b.select(u32t, None, page_in, page, c0)?;
    // The page's bit in the zero-known bitmap (push constants 8-9: a bit per
    // page of the span, bit i of word i / 32; 0: none) cleared by the first
    // invocation: once the write-back stores into the page, guest memory's
    // copy may hold other words than zeros (`zero_store`; the runtime's
    // `gpu::zk`). Every listed page, stored now or held: a held page's words
    // reach guest memory later.
    {
        let c8 = c(&mut b, 8);
        let c9 = c(&mut b, 9);
        let zlo = pc_at(&mut b, c8)?;
        let zhi = pc_at(&mut b, c9)?;
        let zmap = addr64(&mut b, zlo, zhi)?;
        let has = b.i_not_equal(bool_, None, zmap, c0_64)?;
        let go = b.logical_and(bool_, None, is0, page_in)?;
        let go = b.logical_and(bool_, None, go, has)?;
        let (l_z, l_zd) = (b.id(), b.id());
        b.selection_merge(l_zd, SelectionControl::NONE)?;
        b.branch_conditional(go, l_z, l_zd, [])?;
        b.begin_block(Some(l_z))?;
        let zw = b.shift_right_logical(u32t, None, page, c5)?;
        let zw64 = b.u_convert(u64t, None, zw)?;
        let c4_64z = b.constant_bit64(u64t, 4);
        let zoff = b.i_mul(u64t, None, zw64, c4_64z)?;
        let za = b.i_add(u64t, None, zmap, zoff)?;
        let zp = b.convert_u_to_ptr(p_dev, None, za)?;
        let zbit = b.bitwise_and(u32t, None, page, c31)?;
        let one = b.shift_left_logical(u32t, None, c1, zbit)?;
        let mask = b.not(u32t, None, one)?;
        b.atomic_and(u32t, None, zp, scope_dev, sem_none, mask)?;
        b.branch(l_zd)?;
        b.begin_block(Some(l_zd))?;
    }
    // (`same`: whether any stored dword differs from guest memory's copy,
    // workgroup memory set to 0 by invocation 0 first.)
    let shared2 = if same != 0 {
        let p_wg_u = b.type_pointer(None, StorageClass::Workgroup, u32t);
        let v = global(&mut b, p_wg_u, StorageClass::Workgroup);
        let v2 = global(&mut b, p_wg_u, StorageClass::Workgroup);
        let (l_z, l_zd) = (b.id(), b.id());
        b.selection_merge(l_zd, SelectionControl::NONE)?;
        b.branch_conditional(is0, l_z, l_zd, [])?;
        b.begin_block(Some(l_z))?;
        b.store(v, c0, None, [])?;
        b.store(v2, c0, None, [])?;
        b.branch(l_zd)?;
        b.begin_block(Some(l_zd))?;
        let sem_sh = c(&mut b, 0x8 | 0x100);
        b.control_barrier(scope_wg, scope_wg, sem_sh)?;
        Some((v, v2))
    } else {
        None
    };
    let diff_sh = shared2.map(|(v, _)| v);
    let first_word = b.i_mul(u32t, None, page, c32)?;
    // The page's k-th mask word.
    let mask_word = |b: &mut Builder, k: Word| -> Result<Word, rspirv::dr::Error> {
        let wi = b.i_add(u32t, None, first_word, k)?;
        let pm = b.access_chain(p_u, None, marks, [c0, wi])?;
        b.load(u32t, None, pm, None, [])
    };
    // The page's entry in the guest page table, its first byte in the mirror.
    let page64 = b.u_convert(u64t, None, page)?;
    let toff = b.i_mul(u64t, None, page64, c8_64)?;
    let ta = b.i_add(u64t, None, table, toff)?;
    let tp = b.convert_u_to_ptr(p_dev64, None, ta)?;
    let dest = b.load(u64t, None, tp, Some(spirv::MemoryAccess::ALIGNED), [lit(8)])?;
    let mapped = b.i_not_equal(bool_, None, dest, c0_64)?;
    let mapped = b.logical_and(bool_, None, mapped, page_in)?;
    let moff = b.i_mul(u64t, None, page64, c4096_64)?;
    let msrc = b.i_add(u64t, None, mirror, moff)?;
    // (`count`: a page of a lazy bucket stores nothing; its dwords are
    // counted as stored.)
    let store_ok = if count {
        let shift = c(&mut b, WB_BUCKET_SHIFT);
        let bucket = b.shift_right_logical(u32t, None, page, shift)?;
        let lw = b.shift_right_logical(u32t, None, bucket, c5)?;
        let lazy_at = c(&mut b, WB_LAZY_AT);
        let lwi = b.i_add(u32t, None, lazy_at, lw)?;
        let plw = b.access_chain(p_u, None, marks, [c0, lwi])?;
        let lword = b.load(u32t, None, plw, None, [])?;
        let lbit = b.bitwise_and(u32t, None, bucket, c31)?;
        let lsh = b.shift_right_logical(u32t, None, lword, lbit)?;
        let lone = b.bitwise_and(u32t, None, lsh, c1)?;
        let eager = b.i_equal(bool_, None, lone, c0)?;
        b.logical_and(bool_, None, mapped, eager)?
    } else {
        mapped
    };
    // (`skip_held`: the page's bit in the held-page bitmap; a held page
    // stores nothing.)
    let held_one = if skip_held {
        let c4 = c(&mut b, 4);
        let hlo = pc_at(&mut b, c4)?;
        let hhi = pc_at(&mut b, c5)?;
        let hmap = addr64(&mut b, hlo, hhi)?;
        let hw = b.shift_right_logical(u32t, None, page, c5)?;
        let hw64 = b.u_convert(u64t, None, hw)?;
        let c4_64 = b.constant_bit64(u64t, 4);
        let hoff = b.i_mul(u64t, None, hw64, c4_64)?;
        let ha = b.i_add(u64t, None, hmap, hoff)?;
        let hp = b.convert_u_to_ptr(p_dev, None, ha)?;
        let hword = b.load(u32t, None, hp, Some(spirv::MemoryAccess::ALIGNED), [lit(4)])?;
        let hbit = b.bitwise_and(u32t, None, page, c31)?;
        let hsh = b.shift_right_logical(u32t, None, hword, hbit)?;
        Some(b.bitwise_and(u32t, None, hsh, c1)?)
    } else {
        None
    };
    let held = match held_one {
        Some(h) => Some(b.i_not_equal(bool_, None, h, c0)?),
        None => None,
    };
    let store_ok = match held {
        Some(h) => {
            let not_held = b.logical_not(bool_, None, h)?;
            b.logical_and(bool_, None, store_ok, not_held)?
        }
        None => store_ok,
    };
    let bit_of = b.bitwise_and(u32t, None, lid, c31)?;
    // (`same` 2: the page's hash over its whole mirror copy against the one
    // stored at its last store; equal and non-zero: left out.)
    let mut hashed: Option<(Word, Word, Word, Word, Word, Word, Word, Word)> = None;
    let store_ok = if same == 2 {
        let (sh_lo, sh_hi) = shared2.expect("same");
        let k1 = c(&mut b, 0x9E37_79B1);
        let k2 = c(&mut b, 0x85EB_CA77);
        let k3 = c(&mut b, 0xC2B2_AE3D);
        let k4 = c(&mut b, 0x27D4_EB2F);
        let k5 = c(&mut b, 0x1656_67B1);
        let c13 = c(&mut b, 13);
        let c15 = c(&mut b, 15);
        let c16 = c(&mut b, 16);
        let mut acc_lo = c0;
        let mut acc_hi = c0;
        for r in 0..4u32 {
            let cr = b.constant_bit32(u32t, r * SCATTER_LOCAL_SIZE);
            let d = b.i_add(u32t, None, lid, cr)?;
            let d4 = b.shift_left_logical(u32t, None, d, c2)?;
            let d64 = b.u_convert(u64t, None, d4)?;
            let sa = b.i_add(u64t, None, msrc, d64)?;
            let sp = b.convert_u_to_ptr(p_dev, None, sa)?;
            let v = b.load(u32t, None, sp, Some(spirv::MemoryAccess::ALIGNED), [lit(4)])?;
            // (Two mixes of the dword and its place, XORed over the page.)
            let x = b.i_mul(u32t, None, v, k1)?;
            let y = b.i_mul(u32t, None, d, k2)?;
            let x = b.i_add(u32t, None, x, y)?;
            let s = b.shift_right_logical(u32t, None, x, c15)?;
            let x = b.bitwise_xor(u32t, None, x, s)?;
            let x = b.i_mul(u32t, None, x, k3)?;
            let s = b.shift_right_logical(u32t, None, x, c13)?;
            let x = b.bitwise_xor(u32t, None, x, s)?;
            acc_lo = b.bitwise_xor(u32t, None, acc_lo, x)?;
            let z = b.i_mul(u32t, None, v, k4)?;
            let w = b.i_mul(u32t, None, d, k5)?;
            let z = b.bitwise_xor(u32t, None, z, w)?;
            let z = b.i_add(u32t, None, z, k1)?;
            let s = b.shift_right_logical(u32t, None, z, c16)?;
            let z = b.bitwise_xor(u32t, None, z, s)?;
            let z = b.i_mul(u32t, None, z, k2)?;
            let s = b.shift_right_logical(u32t, None, z, c13)?;
            let z = b.bitwise_xor(u32t, None, z, s)?;
            acc_hi = b.bitwise_xor(u32t, None, acc_hi, z)?;
        }
        b.atomic_xor(u32t, None, sh_lo, scope_wg, sem_none, acc_lo)?;
        b.atomic_xor(u32t, None, sh_hi, scope_wg, sem_none, acc_hi)?;
        let sem_sh = c(&mut b, 0x8 | 0x100);
        b.control_barrier(scope_wg, scope_wg, sem_sh)?;
        let h_lo = b.load(u32t, None, sh_lo, None, [])?;
        let h_hi = b.load(u32t, None, sh_hi, None, [])?;
        // The table's entry (push constants 4-5: the table; 8 bytes a page).
        let c4 = c(&mut b, 4);
        let tlo_ = pc_at(&mut b, c4)?;
        let thi_ = pc_at(&mut b, c5)?;
        let tab = addr64(&mut b, tlo_, thi_)?;
        let c8_64b = b.constant_bit64(u64t, 8);
        let toff2 = b.i_mul(u64t, None, page64, c8_64b)?;
        let te = b.i_add(u64t, None, tab, toff2)?;
        let te_lo = b.convert_u_to_ptr(p_dev, None, te)?;
        let c4_64 = b.constant_bit64(u64t, 4);
        let te4 = b.i_add(u64t, None, te, c4_64)?;
        let te_hi = b.convert_u_to_ptr(p_dev, None, te4)?;
        let t_lo = b.load(u32t, None, te_lo, Some(spirv::MemoryAccess::ALIGNED), [lit(4)])?;
        let t_hi = b.load(u32t, None, te_hi, Some(spirv::MemoryAccess::ALIGNED), [lit(4)])?;
        let eq_lo = b.i_equal(bool_, None, h_lo, t_lo)?;
        let eq_hi = b.i_equal(bool_, None, h_hi, t_hi)?;
        let tor = b.bitwise_or(u32t, None, t_lo, t_hi)?;
        let nz = b.i_not_equal(bool_, None, tor, c0)?;
        let eq = b.logical_and(bool_, None, eq_lo, eq_hi)?;
        let unchanged = b.logical_and(bool_, None, eq, nz)?;
        // The other family's entry of the page (push constants 6-7; 0: no
        // other table): cleared when this family stores the page, so that the
        // other's next write-back of it cannot be left out on a hash its store
        // made before this one changed guest memory's copy (a dword both
        // families write).
        let c6 = c(&mut b, 6);
        let c7 = c(&mut b, 7);
        let olo_ = pc_at(&mut b, c6)?;
        let ohi_ = pc_at(&mut b, c7)?;
        let otab = addr64(&mut b, olo_, ohi_)?;
        let c0_64 = b.constant_bit64(u64t, 0);
        let has_other = b.i_not_equal(bool_, None, otab, c0_64)?;
        let oe = b.i_add(u64t, None, otab, toff2)?;
        let oe_lo = b.convert_u_to_ptr(p_dev, None, oe)?;
        let oe4 = b.i_add(u64t, None, oe, c4_64)?;
        let oe_hi = b.convert_u_to_ptr(p_dev, None, oe4)?;
        hashed = Some((unchanged, te_lo, te_hi, h_lo, h_hi, has_other, oe_lo, oe_hi));
        let changed = b.logical_not(bool_, None, unchanged)?;
        b.logical_and(bool_, None, store_ok, changed)?
    } else {
        store_ok
    };
    // Dwords lid + 256 r, r = 0..3: marked ones copied (`split`: those of
    // lines whose marks form at most one run; the rest below).
    // Whether the 32-byte sector `sec` (0-3) of a line's mask word holds
    // two runs of marked dwords or more (a hole between marked ones): its
    // run starts within the sector (bits set whose lower neighbour in the
    // sector is clear) number two or more. Such sectors go out of one store
    // instruction slowly; one run (a full sector too) fast.
    let c_fe = c(&mut b, 0xFEFE_FEFE);
    let c_ff = c(&mut b, 0xFF);
    let c2b = c(&mut b, 2);
    let c3b = c(&mut b, 3);
    let multi = |b: &mut Builder, mw: Word, sec: Word| -> Result<Word, rspirv::dr::Error> {
        let sh = b.shift_left_logical(u32t, None, mw, c1)?;
        let shm = b.bitwise_and(u32t, None, sh, c_fe)?;
        let nsh = b.not(u32t, None, shm)?;
        let starts = b.bitwise_and(u32t, None, mw, nsh)?;
        let s8 = b.shift_left_logical(u32t, None, sec, c3b)?;
        let x = b.shift_right_logical(u32t, None, starts, s8)?;
        let x = b.bitwise_and(u32t, None, x, c_ff)?;
        let n = b.bit_count(u32t, None, x)?;
        b.u_greater_than_equal(bool_, None, n, c2b)
    };
    for r in 0..4u32 {
        let cr = b.constant_bit32(u32t, r * SCATTER_LOCAL_SIZE);
        let d = b.i_add(u32t, None, lid, cr)?;
        let wd = b.shift_right_logical(u32t, None, d, c5)?;
        let mw = mask_word(&mut b, wd)?;
        let sh = b.shift_right_logical(u32t, None, mw, bit_of)?;
        let bit = b.bitwise_and(u32t, None, sh, c1)?;
        let set = b.i_not_equal(bool_, None, bit, c0)?;
        let go = b.logical_and(bool_, None, set, store_ok)?;
        let go = if split {
            // (A dword of a sector with one run: as before, fast; of one
            // with two or more: below.)
            let sec = b.shift_right_logical(u32t, None, bit_of, c3b)?;
            let m = multi(&mut b, mw, sec)?;
            let single = b.logical_not(bool_, None, m)?;
            b.logical_and(bool_, None, go, single)?
        } else {
            go
        };
        let (l_cp, l_cpd) = (b.id(), b.id());
        b.selection_merge(l_cpd, SelectionControl::NONE)?;
        b.branch_conditional(go, l_cp, l_cpd, [])?;
        b.begin_block(Some(l_cp))?;
        let d4 = b.shift_left_logical(u32t, None, d, c2)?;
        let d64 = b.u_convert(u64t, None, d4)?;
        let sa = b.i_add(u64t, None, msrc, d64)?;
        let sp = b.convert_u_to_ptr(p_dev, None, sa)?;
        let v = b.load(u32t, None, sp, Some(spirv::MemoryAccess::ALIGNED), [lit(4)])?;
        let da = b.i_add(u64t, None, dest, d64)?;
        let dp = b.convert_u_to_ptr(p_dev, None, da)?;
        if let Some(sh_) = diff_sh.filter(|_| same == 1) {
            // (Guest memory's copy first: differs?)
            let old = b.load(u32t, None, dp, Some(spirv::MemoryAccess::ALIGNED), [lit(4)])?;
            let ne = b.i_not_equal(bool_, None, v, old)?;
            let one = b.select(u32t, None, ne, c1, c0)?;
            b.atomic_or(u32t, None, sh_, scope_wg, sem_none, one)?;
        }
        b.store(dp, v, Some(spirv::MemoryAccess::ALIGNED), [lit(4)])?;
        b.branch(l_cpd)?;
        b.begin_block(Some(l_cpd))?;
    }
    if split {
        // Partly marked lines: invocation l of each subgroup takes line
        // l % 32 (its mask word), subgroup w its dwords w, w + 8, w + 16,
        // w + 24: each store instruction writes single dwords of different
        // lines.
        let line = bit_of;
        let mwl = mask_word(&mut b, line)?;
        let warp = b.shift_right_logical(u32t, None, lid, c5)?;
        let line32 = b.shift_left_logical(u32t, None, line, c5)?;
        for k in 0..4u32 {
            let ck = b.constant_bit32(u32t, 8 * k);
            let j = b.i_add(u32t, None, warp, ck)?;
            let sh = b.shift_right_logical(u32t, None, mwl, j)?;
            let bit = b.bitwise_and(u32t, None, sh, c1)?;
            let set = b.i_not_equal(bool_, None, bit, c0)?;
            let sec = b.shift_right_logical(u32t, None, j, c3b)?;
            let m = multi(&mut b, mwl, sec)?;
            let go = b.logical_and(bool_, None, set, m)?;
            let go = b.logical_and(bool_, None, go, store_ok)?;
            let (l_sp, l_spd) = (b.id(), b.id());
            b.selection_merge(l_spd, SelectionControl::NONE)?;
            b.branch_conditional(go, l_sp, l_spd, [])?;
            b.begin_block(Some(l_sp))?;
            let d = b.i_add(u32t, None, line32, j)?;
            let d4 = b.shift_left_logical(u32t, None, d, c2)?;
            let d64 = b.u_convert(u64t, None, d4)?;
            let sa = b.i_add(u64t, None, msrc, d64)?;
            let sp = b.convert_u_to_ptr(p_dev, None, sa)?;
            let v = b.load(u32t, None, sp, Some(spirv::MemoryAccess::ALIGNED), [lit(4)])?;
            let da = b.i_add(u64t, None, dest, d64)?;
            let dp = b.convert_u_to_ptr(p_dev, None, da)?;
            b.store(dp, v, Some(spirv::MemoryAccess::ALIGNED), [lit(4)])?;
            b.branch(l_spd)?;
            b.begin_block(Some(l_spd))?;
        }
    }
    if diff_sh.is_some() && same == 1 {
        // (Every invocation's comparisons in before invocation 0 counts.)
        let sem_sh = c(&mut b, 0x8 | 0x100);
        b.control_barrier(scope_wg, scope_wg, sem_sh)?;
    }
    // Invocation 0 counts the page's marked dwords (before they are cleared).
    let (l_cnt, l_cntd) = (b.id(), b.id());
    b.selection_merge(l_cntd, SelectionControl::NONE)?;
    b.branch_conditional(is0, l_cnt, l_cntd, [])?;
    b.begin_block(Some(l_cnt))?;
    let mut total = c0;
    for k in 0..32u32 {
        let ck = b.constant_bit32(u32t, k);
        let mw = mask_word(&mut b, ck)?;
        let n = b.bit_count(u32t, None, mw)?;
        total = b.i_add(u32t, None, total, n)?;
    }
    let which_dw = b.select(u32t, None, mapped, c1, c0)?;
    let which_dw = match held {
        Some(h) => b.select(u32t, None, h, c0, which_dw)?,
        None => which_dw,
    };
    let pdw = b.access_chain(p_u, None, counters, [c0, c1])?;
    let add = b.i_mul(u32t, None, total, which_dw)?;
    let add = match hashed {
        Some((unchanged, te_lo, te_hi, h_lo, h_hi, has_other, oe_lo, oe_hi)) => {
            // (A page stored keeps its hash for the next time, and the other
            // family's entry of it is cleared.)
            let changed = b.logical_not(bool_, None, unchanged)?;
            let keep = b.logical_and(bool_, None, changed, mapped)?;
            let (l_hk, l_hkd) = (b.id(), b.id());
            b.selection_merge(l_hkd, SelectionControl::NONE)?;
            b.branch_conditional(keep, l_hk, l_hkd, [])?;
            b.begin_block(Some(l_hk))?;
            b.store(te_lo, h_lo, Some(spirv::MemoryAccess::ALIGNED), [lit(4)])?;
            b.store(te_hi, h_hi, Some(spirv::MemoryAccess::ALIGNED), [lit(4)])?;
            let (l_oc, l_ocd) = (b.id(), b.id());
            b.selection_merge(l_ocd, SelectionControl::NONE)?;
            b.branch_conditional(has_other, l_oc, l_ocd, [])?;
            b.begin_block(Some(l_oc))?;
            b.store(oe_lo, c0, Some(spirv::MemoryAccess::ALIGNED), [lit(4)])?;
            b.store(oe_hi, c0, Some(spirv::MemoryAccess::ALIGNED), [lit(4)])?;
            b.branch(l_ocd)?;
            b.begin_block(Some(l_ocd))?;
            b.branch(l_hkd)?;
            b.begin_block(Some(l_hkd))?;
            // (A page left out: its dwords and the page in counters 4 and 5.)
            let c4 = c(&mut b, 4);
            let ud = b.select(u32t, None, unchanged, add, c0)?;
            let pd4 = b.access_chain(p_u, None, counters, [c0, c4])?;
            b.atomic_i_add(u32t, None, pd4, scope_dev, sem_none, ud)?;
            let any = b.u_greater_than(bool_, None, add, c0)?;
            let both = b.logical_and(bool_, None, unchanged, any)?;
            let up = b.select(u32t, None, both, c1, c0)?;
            let pd5 = b.access_chain(p_u, None, counters, [c0, c5])?;
            b.atomic_i_add(u32t, None, pd5, scope_dev, sem_none, up)?;
            b.select(u32t, None, unchanged, c0, add)?
        }
        None => add,
    };
    b.atomic_i_add(u32t, None, pdw, scope_dev, sem_none, add)?;
    if let Some(sh_) = diff_sh.filter(|_| same == 1) {
        // (A page stored unchanged: its dwords and the page counted.)
        let c4 = c(&mut b, 4);
        let sv = b.load(u32t, None, sh_, None, [])?;
        let unchanged = b.i_equal(bool_, None, sv, c0)?;
        let ud = b.select(u32t, None, unchanged, add, c0)?;
        let pd4 = b.access_chain(p_u, None, counters, [c0, c4])?;
        b.atomic_i_add(u32t, None, pd4, scope_dev, sem_none, ud)?;
        let any = b.u_greater_than(bool_, None, add, c0)?;
        let both = b.logical_and(bool_, None, unchanged, any)?;
        let up = b.select(u32t, None, both, c1, c0)?;
        let pd5 = b.access_chain(p_u, None, counters, [c0, c5])?;
        b.atomic_i_add(u32t, None, pd5, scope_dev, sem_none, up)?;
    }
    if hold {
        // (The page's bit in the held-page bitmap: its dwords and the page
        // counted when set.)
        let c4 = c(&mut b, 4);
        let hlo = pc_at(&mut b, c4)?;
        let hhi = pc_at(&mut b, c5)?;
        let hmap = addr64(&mut b, hlo, hhi)?;
        let hw = b.shift_right_logical(u32t, None, page, c5)?;
        let hw64 = b.u_convert(u64t, None, hw)?;
        let c4_64 = b.constant_bit64(u64t, 4);
        let hoff = b.i_mul(u64t, None, hw64, c4_64)?;
        let ha = b.i_add(u64t, None, hmap, hoff)?;
        let hp = b.convert_u_to_ptr(p_dev, None, ha)?;
        let hword = b.load(u32t, None, hp, Some(spirv::MemoryAccess::ALIGNED), [lit(4)])?;
        let hbit = b.bitwise_and(u32t, None, page, c31)?;
        let hsh = b.shift_right_logical(u32t, None, hword, hbit)?;
        let hone = b.bitwise_and(u32t, None, hsh, c1)?;
        let held_dw = b.i_mul(u32t, None, total, hone)?;
        let phd = b.access_chain(p_u, None, counters, [c0, c4])?;
        b.atomic_i_add(u32t, None, phd, scope_dev, sem_none, held_dw)?;
        let php = b.access_chain(p_u, None, counters, [c0, c5])?;
        b.atomic_i_add(u32t, None, php, scope_dev, sem_none, hone)?;
        // (Written back: the page's bit in the aux region.)
        let any = b.u_greater_than(bool_, None, total, c0)?;
        let one_at = b.shift_left_logical(u32t, None, c1, hbit)?;
        let wbit = b.select(u32t, None, any, one_at, c0)?;
        let aux_at = c(&mut b, MARK_AUX_AT);
        let awi = b.i_add(u32t, None, aux_at, hw)?;
        let paw = b.access_chain(p_u, None, marks, [c0, awi])?;
        b.atomic_or(u32t, None, paw, scope_dev, sem_none, wbit)?;
    }
    if let Some(hone) = held_one {
        // (A held page: its pending dwords and the page in counters 4 and 5;
        // a page stored with marked dwords: its bit in the aux region.)
        let c4 = c(&mut b, 4);
        let held_dw = b.i_mul(u32t, None, total, hone)?;
        let phd = b.access_chain(p_u, None, counters, [c0, c4])?;
        b.atomic_i_add(u32t, None, phd, scope_dev, sem_none, held_dw)?;
        let php = b.access_chain(p_u, None, counters, [c0, c5])?;
        b.atomic_i_add(u32t, None, php, scope_dev, sem_none, hone)?;
        let any = b.u_greater_than(bool_, None, total, c0)?;
        let not_held = b.i_equal(bool_, None, hone, c0)?;
        let stored = b.logical_and(bool_, None, any, not_held)?;
        let stored = b.logical_and(bool_, None, stored, mapped)?;
        let hw = b.shift_right_logical(u32t, None, page, c5)?;
        let hbit = b.bitwise_and(u32t, None, page, c31)?;
        let one_at = b.shift_left_logical(u32t, None, c1, hbit)?;
        let wbit = b.select(u32t, None, stored, one_at, c0)?;
        let aux_at = c(&mut b, MARK_AUX_AT);
        let awi = b.i_add(u32t, None, aux_at, hw)?;
        let paw = b.access_chain(p_u, None, marks, [c0, awi])?;
        b.atomic_or(u32t, None, paw, scope_dev, sem_none, wbit)?;
    }
    if count {
        // (The page's bucket: its dwords, and the page once when any.)
        let shift = c(&mut b, WB_BUCKET_SHIFT);
        let bucket = b.shift_right_logical(u32t, None, page, shift)?;
        let dw_at = c(&mut b, MARK_AUX_AT);
        let bi = b.i_add(u32t, None, dw_at, bucket)?;
        let pb = b.access_chain(p_u, None, marks, [c0, bi])?;
        b.atomic_i_add(u32t, None, pb, scope_dev, sem_none, add)?;
        let any = b.u_greater_than(bool_, None, add, c0)?;
        let one = b.select(u32t, None, any, c1, c0)?;
        let pg_at = c(&mut b, MARK_AUX_AT + WB_BUCKETS);
        let pi = b.i_add(u32t, None, pg_at, bucket)?;
        let pp = b.access_chain(p_u, None, marks, [c0, pi])?;
        b.atomic_i_add(u32t, None, pp, scope_dev, sem_none, one)?;
    }
    b.branch(l_cntd)?;
    b.begin_block(Some(l_cntd))?;
    // Every mask word read before any is cleared.
    b.control_barrier(scope_wg, scope_wg, sem_wg)?;
    let first32 = b.u_less_than(bool_, None, lid, c32)?;
    // (A page with no table entry keeps its mask words too: its dwords are pending, stored by
    // the CPU after the batch (the runtime's `fe2::release_unimported`) or by a later write-back
    // once the page is mapped; until 2026-11-22 night they were cleared, the dwords lost.)
    let first32 = b.logical_and(bool_, None, first32, mapped)?;
    // (A held page keeps its mask words: its dwords are pending.)
    let first32 = match held {
        Some(h) => {
            let not_held = b.logical_not(bool_, None, h)?;
            b.logical_and(bool_, None, first32, not_held)?
        }
        None => first32,
    };
    let (l_clr, l_clrd) = (b.id(), b.id());
    b.selection_merge(l_clrd, SelectionControl::NONE)?;
    b.branch_conditional(first32, l_clr, l_clrd, [])?;
    b.begin_block(Some(l_clr))?;
    let wi = b.i_add(u32t, None, first_word, lid)?;
    let pm = b.access_chain(p_u, None, marks, [c0, wi])?;
    b.store(pm, c0, None, [])?;
    b.branch(l_clrd)?;
    b.begin_block(Some(l_clrd))?;
    // Invocation 0: the page's touched bit cleared, the page counted.
    let (l_pb, l_pbd) = (b.id(), b.id());
    b.selection_merge(l_pbd, SelectionControl::NONE)?;
    b.branch_conditional(is0, l_pb, l_pbd, [])?;
    b.begin_block(Some(l_pb))?;
    {
        let pw = b.shift_right_logical(u32t, None, page, c5)?;
        let pwi = b.i_add(u32t, None, bits_at, pw)?;
        let pbit = b.bitwise_and(u32t, None, page, c31)?;
        let pmask = b.shift_left_logical(u32t, None, c1, pbit)?;
        let pinv = b.not(u32t, None, pmask)?;
        let ppb = b.access_chain(p_u, None, marks, [c0, pwi])?;
        b.atomic_and(u32t, None, ppb, scope_dev, sem_none, pinv)?;
    }
    let which = b.select(u32t, None, mapped, c0, c2)?;
    let pcnt = b.access_chain(p_u, None, counters, [c0, which])?;
    let one_page = match held {
        Some(h) => b.select(u32t, None, h, c0, c1)?,
        None => c1,
    };
    b.atomic_i_add(u32t, None, pcnt, scope_dev, sem_none, one_page)?;
    // (The last page counted lost, its number + 1 in counter 7: the runtime's status names its
    // address. Counters 6 and 7 are written by no variant otherwise.)
    {
        let lost = b.logical_not(bool_, None, mapped)?;
        let lost = match held {
            Some(h) => {
                let not_held = b.logical_not(bool_, None, h)?;
                b.logical_and(bool_, None, lost, not_held)?
            }
            None => lost,
        };
        let (l_lost, l_lostd) = (b.id(), b.id());
        b.selection_merge(l_lostd, SelectionControl::NONE)?;
        b.branch_conditional(lost, l_lost, l_lostd, [])?;
        b.begin_block(Some(l_lost))?;
        let c7l = c(&mut b, 7);
        let p7 = b.access_chain(p_u, None, counters, [c0, c7l])?;
        let v = b.i_add(u32t, None, page, c1)?;
        b.atomic_exchange(u32t, None, p7, scope_dev, sem_none, v)?;
        b.branch(l_lostd)?;
        b.begin_block(Some(l_lostd))?;
    }
    b.branch(l_pbd)?;
    b.begin_block(Some(l_pbd))?;
    b.branch(l_end)?;
    b.begin_block(Some(l_end))?;
    b.ret()?;
    b.end_function()?;
    b.entry_point(ExecutionModel::GLCompute, f, "main", [lid_v, wid_v]);
    b.execution_mode(f, ExecutionMode::LocalSize, [SCATTER_LOCAL_SIZE, 1, 1]);
    Ok(finish(b))
}

/// Workgroup size of `zero_store`: invocation t stores dwords t, t + 256,
/// t + 512 and t + 768 of its page (a subgroup's stores consecutive dwords:
/// one transfer across PCIe).
pub const ZERO_STORE_LOCAL_SIZE: u32 = 256;

/// Counters of `zero_store` (at the device address in push constants 4-5):
/// pages stored, pages left out as known zero, dwords found non-zero in pages
/// left out (`flags` bit 0, audit), one unused.
pub const ZERO_STORE_COUNTERS: u32 = 4;

/// A zero fill's stores into guest memory (the runtime's `gpu::zk`):
/// workgroup g takes the g-th 4 KiB page of the fill (its first page at
/// index `first` of the span), whose bytes [lead, lead + len) relative to
/// that first page's start are zeroed; guest memory's copy of the fill's
/// first byte is at device address `dst`. A page whose bit in the
/// zero-known bitmap (`zk`: a bit per page of the span, bit i of word
/// i / 32) is set holds zeros in guest memory already (stored by an earlier
/// zero store, nothing stored into it since: every other writer of guest
/// memory clears the bit first, the write-back in its kernel) and is left
/// out; any other page has its part of the fill stored, and a page the
/// fill covers whole gets its bit. With `flags` bit 0 (audit) the dwords of
/// pages left out are read and those found non-zero counted (counter 2): a
/// writer that left the bit set. Push constants `{dst (low, high), zk (low,
/// high), counters (low, high), first, lead, len, flags}`; no bindings.
pub fn zero_store() -> Vec<u32> {
    build_zero_store().expect("zero store kernel")
}

fn build_zero_store() -> Result<Vec<u32>, rspirv::dr::Error> {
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
    let p_dev = b.type_pointer(None, StorageClass::PhysicalStorageBuffer, u32t);
    let pc = b.type_struct(vec![u32t; 10]);
    b.decorate(pc, Decoration::Block, []);
    for k in 0..10u32 {
        b.member_decorate(pc, k, Decoration::Offset, [lit(4 * k)]);
    }
    let p_pc = b.type_pointer(None, StorageClass::PushConstant, pc);
    let p_pcu = b.type_pointer(None, StorageClass::PushConstant, u32t);
    let p_in = b.type_pointer(None, StorageClass::Input, v3);
    let lid_v = global(&mut b, p_in, StorageClass::Input);
    b.decorate(lid_v, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::LocalInvocationId)]);
    let wid_v = global(&mut b, p_in, StorageClass::Input);
    b.decorate(wid_v, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::WorkgroupId)]);
    let p_wg = b.type_pointer(None, StorageClass::Workgroup, u32t);
    let known_sh = global(&mut b, p_wg, StorageClass::Workgroup);
    let pcv = global(&mut b, p_pc, StorageClass::PushConstant);
    let c = |b: &mut Builder, v: u32| b.constant_bit32(u32t, v);
    let (c0, c1, c2, c5, c31) = (c(&mut b, 0), c(&mut b, 1), c(&mut b, 2), c(&mut b, 5), c(&mut b, 31));
    let c4096 = c(&mut b, 4096);
    let c12 = c(&mut b, 12);
    let c32_64 = b.constant_bit64(u64t, 32);
    let c4_64 = b.constant_bit64(u64t, 4);
    let c8_64 = b.constant_bit64(u64t, 8);
    let scope_dev = c1;
    let scope_wg = c2;
    let sem_none = c0;
    // AcquireRelease | WorkgroupMemory: invocation 0's store seen by all.
    let sem_sh = c(&mut b, 0x8 | 0x100);
    let fty = b.type_function(void, []);
    let f = b.begin_function(void, None, FunctionControl::NONE, fty)?;
    b.begin_block(None)?;
    let l = b.load(v3, None, lid_v, None, [])?;
    let lid = b.composite_extract(u32t, None, l, [0])?;
    let w = b.load(v3, None, wid_v, None, [])?;
    let g = b.composite_extract(u32t, None, w, [0])?;
    let pc_at = |b: &mut Builder, k: u32| -> Result<Word, rspirv::dr::Error> {
        let kc = b.constant_bit32(u32t, k);
        let p = b.access_chain(p_pcu, None, pcv, [kc])?;
        b.load(u32t, None, p, None, [])
    };
    let addr64 = |b: &mut Builder, lo: Word, hi: Word| -> Result<Word, rspirv::dr::Error> {
        let lo64 = b.u_convert(u64t, None, lo)?;
        let hi64 = b.u_convert(u64t, None, hi)?;
        let hi64 = b.shift_left_logical(u64t, None, hi64, c32_64)?;
        b.bitwise_or(u64t, None, lo64, hi64)
    };
    let (dlo, dhi) = (pc_at(&mut b, 0)?, pc_at(&mut b, 1)?);
    let dst = addr64(&mut b, dlo, dhi)?;
    let (zlo, zhi) = (pc_at(&mut b, 2)?, pc_at(&mut b, 3)?);
    let zk = addr64(&mut b, zlo, zhi)?;
    let (klo, khi) = (pc_at(&mut b, 4)?, pc_at(&mut b, 5)?);
    let cnt = addr64(&mut b, klo, khi)?;
    let first = pc_at(&mut b, 6)?;
    let lead = pc_at(&mut b, 7)?;
    let len = pc_at(&mut b, 8)?;
    let flags = pc_at(&mut b, 9)?;
    // The page and the fill's bytes in it, relative to the first page.
    let page = b.i_add(u32t, None, first, g)?;
    let pstart = b.shift_left_logical(u32t, None, g, c12)?;
    let pend = b.i_add(u32t, None, pstart, c4096)?;
    let end = b.i_add(u32t, None, lead, len)?;
    let lo_ge = b.u_greater_than_equal(bool_, None, lead, pstart)?;
    let lo = b.select(u32t, None, lo_ge, lead, pstart)?;
    let hi_le = b.u_less_than_equal(bool_, None, end, pend)?;
    let hi = b.select(u32t, None, hi_le, end, pend)?;
    let full_lo = b.i_equal(bool_, None, lo, pstart)?;
    let full_hi = b.i_equal(bool_, None, hi, pend)?;
    let full = b.logical_and(bool_, None, full_lo, full_hi)?;
    let is0 = b.i_equal(bool_, None, lid, c0)?;
    // The page's bitmap word and bit.
    let zw = b.shift_right_logical(u32t, None, page, c5)?;
    let zw64 = b.u_convert(u64t, None, zw)?;
    let zoff = b.i_mul(u64t, None, zw64, c4_64)?;
    let za = b.i_add(u64t, None, zk, zoff)?;
    let zbit = b.bitwise_and(u32t, None, page, c31)?;
    let one = b.shift_left_logical(u32t, None, c1, zbit)?;
    // Invocation 0 reads the bit for the workgroup.
    let (l_r, l_rd) = (b.id(), b.id());
    b.selection_merge(l_rd, SelectionControl::NONE)?;
    b.branch_conditional(is0, l_r, l_rd, [])?;
    b.begin_block(Some(l_r))?;
    let zp = b.convert_u_to_ptr(p_dev, None, za)?;
    let word = b.load(u32t, None, zp, Some(spirv::MemoryAccess::ALIGNED), [lit(4)])?;
    let kb = b.bitwise_and(u32t, None, word, one)?;
    b.store(known_sh, kb, None, [])?;
    b.branch(l_rd)?;
    b.begin_block(Some(l_rd))?;
    b.control_barrier(scope_wg, scope_wg, sem_sh)?;
    let kv = b.load(u32t, None, known_sh, None, [])?;
    let known = b.i_not_equal(bool_, None, kv, c0)?;
    let fa = b.bitwise_and(u32t, None, flags, c1)?;
    let audit = b.i_not_equal(bool_, None, fa, c0)?;
    // A dword of the page this invocation takes (r: its round): whether the
    // fill covers it, its address in guest memory.
    let dword = |b: &mut Builder, r: u32| -> Result<(Word, Word), rspirv::dr::Error> {
        let cr = b.constant_bit32(u32t, r * ZERO_STORE_LOCAL_SIZE);
        let d = b.i_add(u32t, None, lid, cr)?;
        let d4 = b.shift_left_logical(u32t, None, d, c2)?;
        let byte = b.i_add(u32t, None, pstart, d4)?;
        let ge = b.u_greater_than_equal(bool_, None, byte, lo)?;
        let lt = b.u_less_than(bool_, None, byte, hi)?;
        let inside = b.logical_and(bool_, None, ge, lt)?;
        let rel = b.i_sub(u32t, None, byte, lead)?;
        let rel64 = b.u_convert(u64t, None, rel)?;
        let a = b.i_add(u64t, None, dst, rel64)?;
        Ok((inside, a))
    };
    let (l_known, l_store, l_done) = (b.id(), b.id(), b.id());
    b.selection_merge(l_done, SelectionControl::NONE)?;
    b.branch_conditional(known, l_known, l_store, [])?;
    // Known zero: left out (counted; the audit reads the page).
    b.begin_block(Some(l_known))?;
    {
        let (l_a, l_ad) = (b.id(), b.id());
        b.selection_merge(l_ad, SelectionControl::NONE)?;
        b.branch_conditional(audit, l_a, l_ad, [])?;
        b.begin_block(Some(l_a))?;
        for r in 0..4u32 {
            let (inside, a) = dword(&mut b, r)?;
            let (l_i, l_id) = (b.id(), b.id());
            b.selection_merge(l_id, SelectionControl::NONE)?;
            b.branch_conditional(inside, l_i, l_id, [])?;
            b.begin_block(Some(l_i))?;
            let p = b.convert_u_to_ptr(p_dev, None, a)?;
            let v = b.load(u32t, None, p, Some(spirv::MemoryAccess::ALIGNED), [lit(4)])?;
            let nz = b.i_not_equal(bool_, None, v, c0)?;
            let (l_n, l_nd) = (b.id(), b.id());
            b.selection_merge(l_nd, SelectionControl::NONE)?;
            b.branch_conditional(nz, l_n, l_nd, [])?;
            b.begin_block(Some(l_n))?;
            let ca = b.i_add(u64t, None, cnt, c8_64)?;
            let cp = b.convert_u_to_ptr(p_dev, None, ca)?;
            b.atomic_i_add(u32t, None, cp, scope_dev, sem_none, c1)?;
            b.branch(l_nd)?;
            b.begin_block(Some(l_nd))?;
            b.branch(l_id)?;
            b.begin_block(Some(l_id))?;
        }
        b.branch(l_ad)?;
        b.begin_block(Some(l_ad))?;
        let (l_c, l_cd) = (b.id(), b.id());
        b.selection_merge(l_cd, SelectionControl::NONE)?;
        b.branch_conditional(is0, l_c, l_cd, [])?;
        b.begin_block(Some(l_c))?;
        let ca = b.i_add(u64t, None, cnt, c4_64)?;
        let cp = b.convert_u_to_ptr(p_dev, None, ca)?;
        b.atomic_i_add(u32t, None, cp, scope_dev, sem_none, c1)?;
        b.branch(l_cd)?;
        b.begin_block(Some(l_cd))?;
        b.branch(l_done)?;
    }
    // Not known zero: the page's part of the fill stored; a whole page gets
    // its bit.
    b.begin_block(Some(l_store))?;
    {
        for r in 0..4u32 {
            let (inside, a) = dword(&mut b, r)?;
            let (l_i, l_id) = (b.id(), b.id());
            b.selection_merge(l_id, SelectionControl::NONE)?;
            b.branch_conditional(inside, l_i, l_id, [])?;
            b.begin_block(Some(l_i))?;
            let p = b.convert_u_to_ptr(p_dev, None, a)?;
            b.store(p, c0, Some(spirv::MemoryAccess::ALIGNED), [lit(4)])?;
            b.branch(l_id)?;
            b.begin_block(Some(l_id))?;
        }
        let (l_c, l_cd) = (b.id(), b.id());
        b.selection_merge(l_cd, SelectionControl::NONE)?;
        b.branch_conditional(is0, l_c, l_cd, [])?;
        b.begin_block(Some(l_c))?;
        let cp = b.convert_u_to_ptr(p_dev, None, cnt)?;
        b.atomic_i_add(u32t, None, cp, scope_dev, sem_none, c1)?;
        let (l_f, l_fd) = (b.id(), b.id());
        b.selection_merge(l_fd, SelectionControl::NONE)?;
        b.branch_conditional(full, l_f, l_fd, [])?;
        b.begin_block(Some(l_f))?;
        let zp2 = b.convert_u_to_ptr(p_dev, None, za)?;
        b.atomic_or(u32t, None, zp2, scope_dev, sem_none, one)?;
        b.branch(l_fd)?;
        b.begin_block(Some(l_fd))?;
        b.branch(l_cd)?;
        b.begin_block(Some(l_cd))?;
        b.branch(l_done)?;
    }
    b.begin_block(Some(l_done))?;
    b.ret()?;
    b.end_function()?;
    b.entry_point(ExecutionModel::GLCompute, f, "main", [lid_v, wid_v]);
    b.execution_mode(f, ExecutionMode::LocalSize, [ZERO_STORE_LOCAL_SIZE, 1, 1]);
    Ok(finish(b))
}

/// A GPU timestamp stored in the title's GPU clock (an end-of-pipe
/// RELEASE_MEM timestamp performed by the GPU): one invocation reads the
/// 64-bit timestamp at index `query` of binding 0 (copied from a query pool,
/// nanoseconds) and stores (t + k) / 10 (100 MHz ticks) as two dwords at
/// dword `dst` of binding 1 (push constants `{query, dst, k_lo, k_hi}`; `k`
/// wraps, so it may stand for a negative offset).
pub fn timestamp_store() -> Vec<u32> {
    build_timestamp().expect("timestamp kernel")
}

fn build_timestamp() -> Result<Vec<u32>, rspirv::dr::Error> {
    let lit = Operand::LiteralBit32;
    let mut b = Builder::new();
    b.set_version(1, 3);
    b.capability(Capability::Shader);
    b.capability(Capability::Int64);
    b.extension("SPV_KHR_storage_buffer_storage_class");
    b.memory_model(spirv::AddressingModel::Logical, spirv::MemoryModel::GLSL450);
    let void = b.type_void();
    let u32t = b.type_int(32, 0);
    let u64t = b.type_int(64, 0);
    let rta64 = b.type_runtime_array(u64t);
    b.decorate(rta64, Decoration::ArrayStride, [lit(8)]);
    let st64 = b.type_struct([rta64]);
    b.decorate(st64, Decoration::Block, []);
    b.member_decorate(st64, 0, Decoration::Offset, [lit(0)]);
    let p_st64 = b.type_pointer(None, StorageClass::StorageBuffer, st64);
    let p_u64 = b.type_pointer(None, StorageClass::StorageBuffer, u64t);
    let rta = b.type_runtime_array(u32t);
    b.decorate(rta, Decoration::ArrayStride, [lit(4)]);
    let st = b.type_struct([rta]);
    b.decorate(st, Decoration::Block, []);
    b.member_decorate(st, 0, Decoration::Offset, [lit(0)]);
    let p_st = b.type_pointer(None, StorageClass::StorageBuffer, st);
    let p_u = b.type_pointer(None, StorageClass::StorageBuffer, u32t);
    let pc = b.type_struct([u32t, u32t, u32t, u32t]);
    b.decorate(pc, Decoration::Block, []);
    for i in 0..4 {
        b.member_decorate(pc, i, Decoration::Offset, [lit(4 * i)]);
    }
    let p_pc = b.type_pointer(None, StorageClass::PushConstant, pc);
    let p_pcu = b.type_pointer(None, StorageClass::PushConstant, u32t);
    let src = global(&mut b, p_st64, StorageClass::StorageBuffer);
    b.decorate(src, Decoration::DescriptorSet, [lit(0)]);
    b.decorate(src, Decoration::Binding, [lit(0)]);
    b.decorate(src, Decoration::NonWritable, []);
    let dst = global(&mut b, p_st, StorageClass::StorageBuffer);
    b.decorate(dst, Decoration::DescriptorSet, [lit(0)]);
    b.decorate(dst, Decoration::Binding, [lit(1)]);
    let pcv = global(&mut b, p_pc, StorageClass::PushConstant);
    let c: Vec<Word> = (0..4).map(|i| b.constant_bit32(u32t, i)).collect();
    let c32 = b.constant_bit64(u64t, 32);
    let c10 = b.constant_bit64(u64t, 10);
    let fty = b.type_function(void, []);
    let f = b.begin_function(void, None, FunctionControl::NONE, fty)?;
    b.begin_block(None)?;
    let mut pcs = [0; 4];
    for (i, v) in pcs.iter_mut().enumerate() {
        let p = b.access_chain(p_pcu, None, pcv, [c[i]])?;
        *v = b.load(u32t, None, p, None, [])?;
    }
    let pt = b.access_chain(p_u64, None, src, [c[0], pcs[0]])?;
    let t = b.load(u64t, None, pt, None, [])?;
    let klo = b.u_convert(u64t, None, pcs[2])?;
    let khi = b.u_convert(u64t, None, pcs[3])?;
    let khi = b.shift_left_logical(u64t, None, khi, c32)?;
    let k = b.bitwise_or(u64t, None, khi, klo)?;
    let sum = b.i_add(u64t, None, t, k)?;
    let v = b.u_div(u64t, None, sum, c10)?;
    let lo = b.u_convert(u32t, None, v)?;
    let vh = b.shift_right_logical(u64t, None, v, c32)?;
    let hi = b.u_convert(u32t, None, vh)?;
    let p0 = b.access_chain(p_u, None, dst, [c[0], pcs[1]])?;
    b.store(p0, lo, None, [])?;
    let d1 = b.i_add(u32t, None, pcs[1], c[1])?;
    let p1 = b.access_chain(p_u, None, dst, [c[0], d1])?;
    b.store(p1, hi, None, [])?;
    b.ret()?;
    b.end_function()?;
    b.entry_point(ExecutionModel::GLCompute, f, "main", []);
    b.execution_mode(f, ExecutionMode::LocalSize, [1, 1, 1]);
    Ok(finish(b))
}

/// Timestamps `timestamp_store_many` stores per dispatch (its push
/// constants: 128 bytes, the guaranteed minimum).
pub const TS_MANY: u32 = 14;

/// Up to `TS_MANY` GPU timestamps stored in the title's GPU clock by one
/// dispatch (`timestamp_store` stores one): invocation i < count reads the
/// 64-bit timestamp at index q_i of binding 0 and stores (t + k) / 10 as two
/// dwords at dword d_i of binding 1 (push constants
/// `{k_lo, k_hi, count, 0, q_0, d_0, ..., q_13, d_13}`).
pub fn timestamp_store_many() -> Vec<u32> {
    build_timestamp_many().expect("timestamp kernel (many)")
}

fn build_timestamp_many() -> Result<Vec<u32>, rspirv::dr::Error> {
    let lit = Operand::LiteralBit32;
    let mut b = Builder::new();
    b.set_version(1, 3);
    b.capability(Capability::Shader);
    b.capability(Capability::Int64);
    b.extension("SPV_KHR_storage_buffer_storage_class");
    b.memory_model(spirv::AddressingModel::Logical, spirv::MemoryModel::GLSL450);
    let void = b.type_void();
    let bool_ = b.type_bool();
    let u32t = b.type_int(32, 0);
    let u64t = b.type_int(64, 0);
    let v3 = b.type_vector(u32t, 3);
    let rta64 = b.type_runtime_array(u64t);
    b.decorate(rta64, Decoration::ArrayStride, [lit(8)]);
    let st64 = b.type_struct([rta64]);
    b.decorate(st64, Decoration::Block, []);
    b.member_decorate(st64, 0, Decoration::Offset, [lit(0)]);
    let p_st64 = b.type_pointer(None, StorageClass::StorageBuffer, st64);
    let p_u64 = b.type_pointer(None, StorageClass::StorageBuffer, u64t);
    let rta = b.type_runtime_array(u32t);
    b.decorate(rta, Decoration::ArrayStride, [lit(4)]);
    let st = b.type_struct([rta]);
    b.decorate(st, Decoration::Block, []);
    b.member_decorate(st, 0, Decoration::Offset, [lit(0)]);
    let p_st = b.type_pointer(None, StorageClass::StorageBuffer, st);
    let p_u = b.type_pointer(None, StorageClass::StorageBuffer, u32t);
    let n_words = b.constant_bit32(u32t, 4 + 2 * TS_MANY);
    let arr = b.type_array(u32t, n_words);
    b.decorate(arr, Decoration::ArrayStride, [lit(4)]);
    let pc = b.type_struct([arr]);
    b.decorate(pc, Decoration::Block, []);
    b.member_decorate(pc, 0, Decoration::Offset, [lit(0)]);
    let p_pc = b.type_pointer(None, StorageClass::PushConstant, pc);
    let p_pcu = b.type_pointer(None, StorageClass::PushConstant, u32t);
    let p_in = b.type_pointer(None, StorageClass::Input, v3);
    let lid = global(&mut b, p_in, StorageClass::Input);
    b.decorate(lid, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::LocalInvocationId)]);
    let src = global(&mut b, p_st64, StorageClass::StorageBuffer);
    b.decorate(src, Decoration::DescriptorSet, [lit(0)]);
    b.decorate(src, Decoration::Binding, [lit(0)]);
    b.decorate(src, Decoration::NonWritable, []);
    let dst = global(&mut b, p_st, StorageClass::StorageBuffer);
    b.decorate(dst, Decoration::DescriptorSet, [lit(0)]);
    b.decorate(dst, Decoration::Binding, [lit(1)]);
    let pcv = global(&mut b, p_pc, StorageClass::PushConstant);
    let c: Vec<Word> = (0..6).map(|i| b.constant_bit32(u32t, i)).collect();
    let c32 = b.constant_bit64(u64t, 32);
    let c10 = b.constant_bit64(u64t, 10);
    let fty = b.type_function(void, []);
    let f = b.begin_function(void, None, FunctionControl::NONE, fty)?;
    b.begin_block(None)?;
    let l = b.load(v3, None, lid, None, [])?;
    let x = b.composite_extract(u32t, None, l, [0])?;
    let pn = b.access_chain(p_pcu, None, pcv, [c[0], c[2]])?;
    let count = b.load(u32t, None, pn, None, [])?;
    let inside = b.u_less_than(bool_, None, x, count)?;
    let (l_body, l_end) = (b.id(), b.id());
    b.selection_merge(l_end, SelectionControl::NONE)?;
    b.branch_conditional(inside, l_body, l_end, [])?;
    b.begin_block(Some(l_body))?;
    let x2 = b.i_mul(u32t, None, x, c[2])?;
    let iq = b.i_add(u32t, None, x2, c[4])?;
    let id_ = b.i_add(u32t, None, x2, c[5])?;
    let pq = b.access_chain(p_pcu, None, pcv, [c[0], iq])?;
    let q = b.load(u32t, None, pq, None, [])?;
    let pd = b.access_chain(p_pcu, None, pcv, [c[0], id_])?;
    let d = b.load(u32t, None, pd, None, [])?;
    let pklo = b.access_chain(p_pcu, None, pcv, [c[0], c[0]])?;
    let klo = b.load(u32t, None, pklo, None, [])?;
    let pkhi = b.access_chain(p_pcu, None, pcv, [c[0], c[1]])?;
    let khi = b.load(u32t, None, pkhi, None, [])?;
    let klo = b.u_convert(u64t, None, klo)?;
    let khi = b.u_convert(u64t, None, khi)?;
    let khi = b.shift_left_logical(u64t, None, khi, c32)?;
    let k = b.bitwise_or(u64t, None, khi, klo)?;
    let pt = b.access_chain(p_u64, None, src, [c[0], q])?;
    let t = b.load(u64t, None, pt, None, [])?;
    let sum = b.i_add(u64t, None, t, k)?;
    let v = b.u_div(u64t, None, sum, c10)?;
    let lo = b.u_convert(u32t, None, v)?;
    let vh = b.shift_right_logical(u64t, None, v, c32)?;
    let hi = b.u_convert(u32t, None, vh)?;
    let p0 = b.access_chain(p_u, None, dst, [c[0], d])?;
    b.store(p0, lo, None, [])?;
    let d1 = b.i_add(u32t, None, d, c[1])?;
    let p1 = b.access_chain(p_u, None, dst, [c[0], d1])?;
    b.store(p1, hi, None, [])?;
    b.branch(l_end)?;
    b.begin_block(Some(l_end))?;
    b.ret()?;
    b.end_function()?;
    b.entry_point(ExecutionModel::GLCompute, f, "main", [lid]);
    b.execution_mode(f, ExecutionMode::LocalSize, [16, 1, 1]);
    Ok(finish(b))
}

#[cfg(test)]
mod tests {
    /// The one address rule for a pointer (`pointer_decode`), over every value of bits 63:48 with bit 47 clear and set: 0 is the address as it is
    /// (any bit 47: a plain 48-bit address), 0xFFFF with bit 47 set is its low 48 bits and counted, every other value (0xFFFF with bit 47 clear
    /// included) is no address. The low bits are carried through unchanged.
    #[test]
    fn a_pointer_is_an_address_for_zero_or_canonical_high_bits_and_no_other_for_every_value_of_bits_63_to_48() {
        let low = 0x0000_1234_5678u64;
        for h in 0..=0xFFFFu64 {
            for b47 in [0u64, 1] {
                let v = h << 48 | b47 << 47 | low;
                let want = match (h, b47) {
                    (0, _) => Some((v, false)),
                    (0xFFFF, 1) => Some((1 << 47 | low, true)),
                    _ => None,
                };
                assert_eq!(super::pointer_decode(v), want, "{v:#x}");
            }
        }
        assert_eq!(super::pointer_decode(0xFFFF_8000_0000_1000), Some((0x8000_0000_1000, true)));
        assert_eq!(super::pointer_decode(0xFFFF_FFFF_FFFF_FFFF), Some((0xFFFF_FFFF_FFFF, true)));
        assert_eq!(super::pointer_decode(0x0000_7FFF_FFFF_FFFF), Some((0x7FFF_FFFF_FFFF, false)));
        assert_eq!(super::pointer_decode(0x0001_0000_0000_0000), None);
        assert_eq!(super::pointer_decode(0xFFFF_0000_0000_1000), None);
        assert_eq!(super::pointer_decode(0xFFFE_8000_0000_1000), None);
    }

    /// The resolver kernel carries the rule: it builds with the ring codes of the refusal and the count named by the runtime (the SPIR-V is
    /// checked by `every_kernel_passes_the_logical_instruction_type_rules`, the behaviour by the device test `a_chain_through_a_pointer_on_the_device`).
    #[test]
    fn the_pointer_rule_codes_do_not_meet_another_resolver_code() {
        let taken = [1, 2, 3, 16, 17, 18, 19, 20, 22, 23, 24, 25, 26, 27, 28, 29, 40, super::CODE_DESC_GPU_TYPE_NOT_BUFFER, super::CODE_DESC_GPU_WORDS_UNMAPPED, 43];
        assert!(!taken.contains(&super::CODE_POINTER_HIGH_BITS));
        assert!(![1, 2, 3, 100].contains(&super::USE_POINTER_CANONICAL));
    }

    #[test]
    fn sharpen_kernel_assembles() {
        let w = super::sharpen();
        assert_eq!(w[0], 0x0723_0203);
        if let Ok(dir) = std::env::var("RDNA_KERNEL_DUMP") {
            let bytes: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
            std::fs::write(std::path::Path::new(&dir).join("sharpen.spv"), bytes).unwrap();
        }
    }

    /// The display output kernel: it assembles, its push constants and flags are the ones the present sets, and the constants of the sRGB
    /// transfer function (IEC 61966-2-1: 12.92, 1.055, 0.055, 1/2.4, the knee 0.0031308) are the module's own words.
    #[test]
    fn display_output_kernel_assembles_with_the_srgb_constants_and_the_flags_the_present_sets() {
        let w = super::display_output();
        assert_eq!(w[0], 0x0723_0203);
        assert_eq!((super::DISPLAY_OUTPUT_ENCODE_SRGB, super::DISPLAY_OUTPUT_SWAP_RB, super::DISPLAY_OUTPUT_LOCAL), (1, 2, 8));
        for c in [12.92f32, 1.055, 0.055, 1.0 / 2.4, 0.003_130_8] {
            assert!(w.contains(&c.to_bits()), "{c}");
        }
        // The kernel is a pure function of the pixel: the reference of what it computes, checked at the transfer's own anchor points.
        let encode = |l: f32| if l <= 0.003_130_8 { 12.92 * l } else { 1.055 * l.powf(1.0 / 2.4) - 0.055 };
        assert_eq!(encode(0.0), 0.0);
        assert!((encode(1.0) - 1.0).abs() < 1e-6);
        assert!((encode(0.003_130_8) - 0.040_449_9).abs() < 1e-5, "continuous at the knee");
        assert!((encode(0.214_041_14) - 0.5).abs() < 1e-4, "the 50 % anchor of the transfer: 0.2140 linear is 0.5 encoded");
    }

    #[test]
    fn detile_native_kernel_assembles() {
        let w = super::detile_native();
        assert_eq!(w[0], 0x0723_0203);
        if let Ok(dir) = std::env::var("RDNA_KERNEL_DUMP") {
            let bytes: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
            std::fs::write(std::path::Path::new(&dir).join("detile_native.spv"), bytes).unwrap();
        }
    }

    #[test]
    fn tile_native_kernel_assembles() {
        let w = super::tile_native();
        assert_eq!(w[0], 0x0723_0203);
        if let Ok(dir) = std::env::var("RDNA_KERNEL_DUMP") {
            let bytes: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
            std::fs::write(std::path::Path::new(&dir).join("tile_native.spv"), bytes).unwrap();
        }
    }

    #[test]
    fn msaa_image_kernels_assemble() {
        for (name, w) in [("msaa_image_store", super::msaa_image_store()), ("msaa_image_load", super::msaa_image_load()), ("msaa_sample_gather", super::msaa_sample_gather()), ("msaa_sample_gather_masked", super::msaa_sample_gather_masked())] {
            assert_eq!(w[0], 0x0723_0203, "{name}");
            if let Ok(dir) = std::env::var("RDNA_KERNEL_DUMP") {
                let bytes: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
                std::fs::write(std::path::Path::new(&dir).join(format!("{name}.spv")), bytes).unwrap();
            }
        }
    }

    /// covcb2m5: the masked sample gather parses, declares exactly the gather's capabilities (a read only storage buffer is core in SPIR-V 1.3: no new capability or extension), is a
    /// compute kernel of local size 64, and binds the mask as binding 1 beside the image's binding 0 (the plain gather has the one binding); its push constants are the gather's nine words and three more.
    #[test]
    fn covcb2m5_the_masked_gather_declares_the_gathers_capabilities_and_a_mask_binding() {
        use rspirv::spirv::{Capability as C, Decoration};
        use super::{ExecutionMode, ExecutionModel, Operand};
        let caps = |w: &[u32]| -> Vec<C> {
            let m = rspirv::dr::load_words(w).expect("the kernel parses");
            m.capabilities.iter().map(|i| match i.operands[0] { Operand::Capability(c) => c, ref o => panic!("{o:?}") }).collect()
        };
        let bindings = |w: &[u32]| -> Vec<u32> {
            let m = rspirv::dr::load_words(w).expect("the kernel parses");
            let mut v: Vec<u32> = m.annotations.iter().filter(|i| matches!(i.operands.get(1), Some(Operand::Decoration(Decoration::Binding))))
                .map(|i| match i.operands[2] { Operand::LiteralBit32(n) => n, ref o => panic!("{o:?}") }).collect();
            v.sort_unstable();
            v
        };
        let (plain, masked) = (super::msaa_sample_gather(), super::msaa_sample_gather_masked());
        assert_eq!(caps(&plain), caps(&masked), "no capability beyond the gather's");
        assert_eq!((bindings(&plain), bindings(&masked)), (vec![0], vec![0, 1]));
        let m = rspirv::dr::load_words(&masked[..]).unwrap();
        assert_eq!(m.entry_points.len(), 1);
        assert!(matches!(m.entry_points[0].operands[0], Operand::ExecutionModel(ExecutionModel::GLCompute)));
        let local = m.execution_modes.iter().find(|i| matches!(i.operands.get(1), Some(Operand::ExecutionMode(ExecutionMode::LocalSize)))).expect("a local size");
        assert!(matches!(local.operands[2], Operand::LiteralBit32(64)));
        assert_eq!((super::MSAA_GATHER_PC_WORDS, super::MSAA_GATHER_MASKED_PC_WORDS), (9, 12));
        assert!(super::MSAA_GATHER_MASKED_PC_WORDS <= super::MSAA_IMAGE_PC_WORDS);
    }

    /// The four fused multisample kernels parse, declare exactly the capabilities their route needs (the storage multisample ones only for the
    /// two storage kernels, no sample-rate shading anywhere: the sample is chosen by the sample mask, not by `SampleId`), and the compute ones are
    /// 8 by 8 groups.
    #[test]
    fn msaa_guest_kernels_declare_their_capabilities() {
        use rspirv::spirv::Capability as C;
        use super::{ExecutionMode, ExecutionModel, Operand};
        let caps = |w: &[u32]| -> Vec<C> {
            assert_eq!(w[0], 0x0723_0203);
            let m = rspirv::dr::load_words(w).expect("the kernel parses");
            m.capabilities.iter().map(|i| match i.operands[0] { Operand::Capability(c) => c, ref o => panic!("{o:?}") }).collect()
        };
        let (store, load, fetch, frag) = (super::msaa_guest_store(), super::msaa_guest_load(), super::msaa_guest_fetch(), super::msaa_guest_fragment());
        for (name, w, storage_ms, int8, read_wf, write_wf) in [("store", &store, true, false, false, true), ("load", &load, true, true, true, false), ("fetch", &fetch, false, true, false, false), ("fragment", &frag, false, false, false, false)] {
            let c = caps(w);
            assert_eq!(c.contains(&C::StorageImageMultisample) && c.contains(&C::ImageMSArray), storage_ms, "{name}");
            assert_eq!(c.contains(&C::Int8) && c.contains(&C::StorageBuffer8BitAccess), int8, "{name}");
            assert_eq!(c.contains(&C::StorageImageReadWithoutFormat), read_wf, "{name}");
            assert_eq!(c.contains(&C::StorageImageWriteWithoutFormat), write_wf, "{name}");
            assert!(!c.contains(&C::SampleRateShading) && !c.contains(&C::SampleRateShading), "{name}: the sample is chosen by the sample mask");
            assert!(c.contains(&C::PhysicalStorageBufferAddresses) && c.contains(&C::Int64), "{name}");
        }
        let model = |w: &[u32]| rspirv::dr::load_words(w).unwrap().entry_points[0].operands[0].clone();
        assert_eq!(model(&frag), Operand::ExecutionModel(ExecutionModel::Fragment));
        for w in [&store, &load, &fetch] {
            let m = rspirv::dr::load_words(w).unwrap();
            assert_eq!(m.entry_points[0].operands[0], Operand::ExecutionModel(ExecutionModel::GLCompute));
            let mode = &m.execution_modes[0];
            assert_eq!(mode.operands[1], Operand::ExecutionMode(ExecutionMode::LocalSize));
            assert_eq!((mode.operands[2].clone(), mode.operands[3].clone()), (Operand::LiteralBit32(8), Operand::LiteralBit32(8)));
        }
        assert_eq!((super::MSAA_GUEST_PC_WORDS, super::MSAA_GUEST_LOCAL), (32, [8, 8]));
        if let Ok(dir) = std::env::var("RDNA_KERNEL_DUMP") {
            for (name, w) in [("msaa_guest_store", &store), ("msaa_guest_load", &load), ("msaa_guest_fetch", &fetch), ("msaa_guest_fragment", &frag)] {
                let bytes: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
                std::fs::write(std::path::Path::new(&dir).join(format!("{name}.spv")), bytes).unwrap();
            }
        }
    }

    #[test]
    fn detile_kernel_assembles() {
        let w = super::detile();
        assert_eq!(w[0], 0x0723_0203);
        if let Ok(dir) = std::env::var("RDNA_KERNEL_DUMP") {
            let bytes: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
            std::fs::write(std::path::Path::new(&dir).join("detile.spv"), bytes).unwrap();
        }
    }

    #[test]
    fn timestamp_many_kernel_assembles() {
        let w = super::timestamp_store_many();
        assert_eq!(w[0], 0x0723_0203);
        if let Ok(dir) = std::env::var("RDNA_KERNEL_DUMP") {
            let bytes: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
            std::fs::write(std::path::Path::new(&dir).join("timestamp_store_many.spv"), bytes).unwrap();
        }
    }

    #[test]
    fn timestamp_kernel_assembles() {
        let w = super::timestamp_store();
        assert_eq!(w[0], 0x0723_0203);
        if let Ok(dir) = std::env::var("RDNA_KERNEL_DUMP") {
            let bytes: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
            std::fs::write(std::path::Path::new(&dir).join("timestamp_store.spv"), bytes).unwrap();
        }
    }

    #[test]
    fn gather_kernel_assembles() {
        let w = super::mirror_gather();
        assert_eq!(w[0], 0x0723_0203);
        if let Ok(dir) = std::env::var("RDNA_KERNEL_DUMP") {
            let bytes: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
            std::fs::write(std::path::Path::new(&dir).join("mirror_gather.spv"), bytes).unwrap();
        }
    }

    #[test]
    fn zero_store_kernel_assembles() {
        let w = super::zero_store();
        assert_eq!(w[0], 0x0723_0203);
        if let Ok(dir) = std::env::var("RDNA_KERNEL_DUMP") {
            let bytes: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
            std::fs::write(std::path::Path::new(&dir).join("zero_store.spv"), bytes).unwrap();
        }
    }

    #[test]
    fn scatter_kernel_assembles() {
        let w = super::mirror_scatter();
        assert_eq!(w[0], 0x0723_0203);
        if let Ok(dir) = std::env::var("RDNA_KERNEL_DUMP") {
            let bytes: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
            std::fs::write(std::path::Path::new(&dir).join("mirror_scatter.spv"), bytes).unwrap();
        }
    }

    #[test]
    fn scatter_variants_assemble() {
        let all = [
            ("mirror_scatter_reset", super::mirror_scatter_reset()),
            ("mirror_scatter_counting", super::mirror_scatter_counting()),
            ("mirror_scatter_hold_census", super::mirror_scatter_hold_census()),
            ("mirror_scatter_split", super::mirror_scatter_split()),
            ("mirror_scatter_held", super::mirror_scatter_held()),
        ];
        // (No RDNA_KERNEL_DUMP here: each of these five has its own `scatter_*_kernel_assembles` test, which dumps the file of that name.
        // A dump name is written by one test only, so two threads never write one file at once.)
        for (_name, w) in all {
            assert_eq!(w[0], 0x0723_0203);
        }
    }

    #[test]
    fn scatter_same_skip_kernel_assembles() {
        let w = super::mirror_scatter_same_skip();
        assert_eq!(w[0], 0x0723_0203);
        assert_ne!(w, super::mirror_scatter_same_census());
        if let Ok(dir) = std::env::var("RDNA_KERNEL_DUMP") {
            let bytes: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
            std::fs::write(std::path::Path::new(&dir).join("mirror_scatter_same_skip.spv"), bytes).unwrap();
        }
    }

    #[test]
    fn scatter_same_census_kernel_assembles() {
        let w = super::mirror_scatter_same_census();
        assert_eq!(w[0], 0x0723_0203);
        assert_ne!(w, super::mirror_scatter_reset());
        if let Ok(dir) = std::env::var("RDNA_KERNEL_DUMP") {
            let bytes: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
            std::fs::write(std::path::Path::new(&dir).join("mirror_scatter_same_census.spv"), bytes).unwrap();
        }
    }

    #[test]
    fn scatter_held_kernel_assembles() {
        let w = super::mirror_scatter_held();
        assert_eq!(w[0], 0x0723_0203);
        assert_ne!(w, super::mirror_scatter_split());
        if let Ok(dir) = std::env::var("RDNA_KERNEL_DUMP") {
            let bytes: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
            std::fs::write(std::path::Path::new(&dir).join("mirror_scatter_held.spv"), bytes).unwrap();
        }
    }

    #[test]
    fn scatter_hold_census_kernel_assembles() {
        let w = super::mirror_scatter_hold_census();
        assert_eq!(w[0], 0x0723_0203);
        assert_ne!(w, super::mirror_scatter_reset());
        if let Ok(dir) = std::env::var("RDNA_KERNEL_DUMP") {
            let bytes: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
            std::fs::write(std::path::Path::new(&dir).join("mirror_scatter_hold_census.spv"), bytes).unwrap();
        }
    }

    #[test]
    fn scatter_reset_kernel_assembles() {
        let w = super::mirror_scatter_reset();
        assert_eq!(w[0], 0x0723_0203);
        assert_ne!(w, super::mirror_scatter());
        if let Ok(dir) = std::env::var("RDNA_KERNEL_DUMP") {
            let bytes: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
            std::fs::write(std::path::Path::new(&dir).join("mirror_scatter_reset.spv"), bytes).unwrap();
        }
    }

    #[test]
    fn scatter_split_kernel_assembles() {
        let w = super::mirror_scatter_split();
        assert_eq!(w[0], 0x0723_0203);
        assert_ne!(w, super::mirror_scatter_reset());
        if let Ok(dir) = std::env::var("RDNA_KERNEL_DUMP") {
            let bytes: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
            std::fs::write(std::path::Path::new(&dir).join("mirror_scatter_split.spv"), bytes).unwrap();
        }
    }

    #[test]
    fn scatter_counting_kernel_assembles() {
        let w = super::mirror_scatter_counting();
        assert_eq!(w[0], 0x0723_0203);
        assert_ne!(w, super::mirror_scatter_reset());
        if let Ok(dir) = std::env::var("RDNA_KERNEL_DUMP") {
            let bytes: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
            std::fs::write(std::path::Path::new(&dir).join("mirror_scatter_counting.spv"), bytes).unwrap();
        }
    }

    #[test]
    fn merge_kernel_assembles() {
        let w = super::shadow_merge();
        assert_eq!(w[0], 0x0723_0203);
        if let Ok(dir) = std::env::var("RDNA_KERNEL_DUMP") {
            let bytes: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
            std::fs::write(std::path::Path::new(&dir).join("shadow_merge.spv"), bytes).unwrap();
        }
    }
    #[test]
    fn rgb_merge_kernel_assembles() {
        let w = super::rgb_merge();
        assert_eq!(w[0], 0x0723_0203);
        if let Ok(dir) = std::env::var("RDNA_KERNEL_DUMP") {
            let bytes: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
            std::fs::write(std::path::Path::new(&dir).join("rgb_merge.spv"), bytes).unwrap();
        }
    }
    #[test]
    fn rgb_merge_up_kernel_assembles() {
        let w = super::rgb_merge_up();
        assert_eq!(w[0], 0x0723_0203);
        if let Ok(dir) = std::env::var("RDNA_KERNEL_DUMP") {
            let bytes: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
            std::fs::write(std::path::Path::new(&dir).join("rgb_merge_up.spv"), bytes).unwrap();
        }
    }
    #[test]
    fn exposure_copy_kernel_assembles() {
        let w = super::exposure_copy();
        assert_eq!(w[0], 0x0723_0203);
    }
    #[test]
    fn upscale_mask_kernel_assembles() {
        let w = super::upscale_mask();
        assert_eq!(w[0], 0x0723_0203);
    }
    /// The SPIR-V logical-instruction type rule the validation layer applies to every module (SPIR-V 1.6, "Logical Instructions":
    /// OpLogicalOr, OpLogicalAnd, OpLogicalEqual and OpLogicalNotEqual take two operands of the Result Type, a boolean scalar or
    /// vector; OpLogicalNot one; "Select" and OpBranchConditional take a boolean condition): the type errors found in `w`.
    fn logic_errors(w: &[u32]) -> Vec<String> {
        use std::collections::HashMap;
        let mut bool_types: Vec<u32> = Vec::new();
        let mut of: HashMap<u32, u32> = HashMap::new();
        let mut errors = Vec::new();
        let mut at = 5;
        while at < w.len() {
            let (wc, op) = ((w[at] >> 16) as usize, w[at] & 0xFFFF);
            assert!(wc != 0 && at + wc <= w.len(), "malformed instruction at word {at}");
            let i = &w[at..at + wc];
            if op == 20 {
                bool_types.push(i[1]);
            }
            if op == 23 && bool_types.contains(&i[2]) {
                bool_types.push(i[1]);
            }
            // Instructions that carry a result type and a result id (not the types, labels, decorations, branches, stores).
            let typed = !matches!(op, 0 | 2..=8 | 10 | 11 | 14..=17 | 19..=39 | 56 | 62..=64 | 71..=76 | 246..=255);
            if typed && wc >= 3 {
                of.insert(i[2], i[1]);
            }
            let ty = |id: u32| of.get(&id).copied();
            match op {
                164..=167 if wc == 5 && (!bool_types.contains(&i[1]) || ty(i[3]) != Some(i[1]) || ty(i[4]) != Some(i[1])) => {
                    errors.push(format!("op {op} %{}: operands %{} and %{} are not both of Result Type %{}", i[2], i[3], i[4], i[1]));
                }
                168 if wc == 4 && (!bool_types.contains(&i[1]) || ty(i[3]) != Some(i[1])) => {
                    errors.push(format!("OpLogicalNot %{}: operand %{} is not of Result Type %{}", i[2], i[3], i[1]));
                }
                169 if wc == 6 && !ty(i[3]).is_some_and(|t| bool_types.contains(&t)) => {
                    errors.push(format!("OpSelect %{}: condition %{} is not a boolean", i[2], i[3]));
                }
                250 if wc >= 4 && !ty(i[1]).is_some_and(|t| bool_types.contains(&t)) => {
                    errors.push(format!("OpBranchConditional: condition %{} is not a boolean", i[1]));
                }
                _ => {}
            }
            at += wc;
        }
        errors
    }

    /// SPIR-V (spirv-val): inside a function every OpVariable is among the first instructions of the first block, only OpVariable
    /// before it (after the block's OpLabel). Returns one line per OpVariable that is not.
    fn variable_errors(w: &[u32]) -> Vec<String> {
        let (mut errors, mut at) = (Vec::new(), 5);
        let (mut in_fn, mut first_block, mut head) = (false, false, true);
        while at < w.len() {
            let (wc, op) = ((w[at] >> 16) as usize, w[at] & 0xFFFF);
            assert!(wc != 0 && at + wc <= w.len(), "malformed instruction at word {at}");
            match op {
                54 => (in_fn, first_block, head) = (true, false, true),
                56 => in_fn = false,
                248 if in_fn => {
                    // The function's first label opens the first block; any later label closes the head.
                    if !first_block { first_block = true } else { head = false }
                }
                59 if in_fn => {
                    if !(first_block && head) {
                        errors.push(format!("OpVariable %{} is not at the head of its function's first block", w[at + 2]));
                    }
                }
                55 | 0 => {}
                _ if in_fn && first_block && op != 248 => head = false,
                _ => {}
            }
            at += wc;
        }
        errors
    }

    /// SPIR-V (spirv-val): OpLoopMerge and OpSelectionMerge must immediately precede the block's terminating branch ("OpLoopMerge must
    /// immediately precede either an OpBranch or OpBranchConditional instruction. OpLoopMerge must be the second-to-last instruction
    /// in its block"). Returns one line per merge instruction followed by anything else.
    fn merge_errors(w: &[u32]) -> Vec<String> {
        let (mut errors, mut at) = (Vec::new(), 5);
        let mut pending: Option<u32> = None;
        while at < w.len() {
            let (wc, op) = ((w[at] >> 16) as usize, w[at] & 0xFFFF);
            assert!(wc != 0 && at + wc <= w.len(), "malformed instruction at word {at}");
            if let Some(m) = pending.take() {
                // OpBranch, OpBranchConditional, OpSwitch
                if !matches!(op, 249..=251) {
                    errors.push(format!("merge op {m} at word {at} is followed by op {op}, not a branch"));
                }
            }
            if op == 246 || op == 247 {
                pending = Some(op);
            }
            at += wc;
        }
        errors
    }

    /// The checker names the shape that broke: an OpLogicalOr whose operands are integers.
    #[test]
    fn the_logic_check_names_a_logical_or_of_integers() {
        let ins = |op: u32, a: &[u32]| {
            let mut v = vec![(((a.len() + 1) as u32) << 16) | op];
            v.extend_from_slice(a);
            v
        };
        let mut m = vec![0x0723_0203, 0x0001_0600, 0, 100, 0];
        for i in [ins(20, &[1]), ins(21, &[2, 32, 0]), ins(43, &[2, 3, 1]), ins(43, &[2, 4, 2]), ins(166, &[1, 5, 3, 4])] {
            m.extend(i);
        }
        let errors = logic_errors(&m);
        assert_eq!(errors.len(), 1, "{errors:?}");
        assert!(errors[0].contains("op 166 %5"), "{errors:?}");
    }

    #[test]
    fn resolver_probe_leaves_ordinary_spirv_unchanged() {
        let ordinary = super::desc_resolve();
        let pictures = super::desc_resolve_pictures();
        let (probe, _) = super::desc_resolve_table_probe::<false>();
        let (picture_probe, _) = super::desc_resolve_table_probe::<true>();
        assert_eq!(super::desc_resolve(), ordinary);
        assert_eq!(super::desc_resolve_pictures(), pictures);
        assert_ne!(probe, ordinary);
        assert_ne!(picture_probe, pictures);
        assert!(logic_errors(&probe).is_empty());
        assert!(logic_errors(&picture_probe).is_empty());
    }

    /// Every kernel the runtime builds passes the logical-instruction type rules, the descriptor resolver (whose class-tagged slot
    /// was an OpLogicalOr of two integers) included.
    #[test]
    fn every_kernel_passes_the_logical_instruction_type_rules() {
        let kernels: Vec<(&str, Vec<u32>)> = vec![
            ("desc_resolve", super::desc_resolve()),
            ("shadow_merge", super::shadow_merge()),
            ("shadow_merge_many", super::shadow_merge_many()),
            ("mirror_gather", super::mirror_gather()),
            ("mirror_scatter", super::mirror_scatter()),
            ("mirror_scatter_reset", super::mirror_scatter_reset()),
            ("mirror_scatter_counting", super::mirror_scatter_counting()),
            ("mirror_scatter_hold_census", super::mirror_scatter_hold_census()),
            ("mirror_scatter_same_census", super::mirror_scatter_same_census()),
            ("mirror_scatter_same_skip", super::mirror_scatter_same_skip()),
            ("mirror_scatter_split", super::mirror_scatter_split()),
            ("mirror_scatter_held", super::mirror_scatter_held()),
            ("zero_store", super::zero_store()),
            ("timestamp_store", super::timestamp_store()),
            ("timestamp_store_many", super::timestamp_store_many()),
            ("detile", super::detile()),
            ("rgb_merge", super::rgb_merge()),
            ("rgb_merge_up", super::rgb_merge_up()),
            ("exposure_copy", super::exposure_copy()),
            ("upscale_mask", super::upscale_mask()),
            ("sharpen", super::sharpen()),
            ("display_output", super::display_output()),
            ("latency_test", super::latency_test(0)),
        ];
        for (name, w) in &kernels {
            let errors = logic_errors(w);
            assert!(errors.is_empty(), "{name}: {errors:?}");
            let errors = variable_errors(w);
            assert!(errors.is_empty(), "{name}: {errors:?}");
            let errors = merge_errors(w);
            assert!(errors.is_empty(), "{name}: {errors:?}");
        }
    }

    #[test]
    fn merge_many_kernel_assembles() {
        let w = super::shadow_merge_many();
        assert_eq!(w[0], 0x0723_0203);
        if let Ok(dir) = std::env::var("RDNA_KERNEL_DUMP") {
            let bytes: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
            std::fs::write(std::path::Path::new(&dir).join("shadow_merge_many.spv"), bytes).unwrap();
        }
    }
}

/// Workgroup size of `detile`.
pub const DETILE_LOCAL_SIZE: u32 = 64;
/// Push-constant words of `detile` (112 bytes, under the guaranteed 128).
pub const DETILE_PC_WORDS: usize = 28;

/// Texture detiling on the GPU (front end 2 stage F4): one (mip, layer) of a
/// gfx10 thin surface, tiled in binding 0 (u32 words from the part's start
/// at byte `src_off`), written to binding 1 as tightly packed rows of
/// elements from dword `dst_off`. Invocation o (row `gid.y` of `stride`
/// invocations) writes output dword o < `count`. An element's byte offset
/// is `src_off` + its block's ((y >> lh) * pitch_blocks + (x >> lw)) <<
/// block_log2 + the XOR over address bits i of the parities of x mask_i &
/// (x % bw) and y mask_i & (y % bh) (the CPU detiler's `xs[x] ^ ys[y]`),
/// with (x, y) the element's coordinates plus the mip-tail offsets (tx,
/// ty); bytes from `src_len` (a multiple of 4) on read as zero. Push constants: {src_off,
/// dst_off, w, h, tx, ty, pitch_blocks, block_log2 | lw << 8 | lh << 16 |
/// elem_log2 << 24, count, stride, src_len, a word XORed into every element's
/// in-block offset (0 for a 2D part; a thick 3D slice's depth term, its slab's
/// offset in `src_off`), then per address bit i < 16 x mask | y mask << 16}.
pub fn detile() -> Vec<u32> {
    build_detile().expect("detile kernel")
}

fn build_detile() -> Result<Vec<u32>, rspirv::dr::Error> {
    let lit = Operand::LiteralBit32;
    let mut b = Builder::new();
    b.set_version(1, 3);
    b.capability(Capability::Shader);
    b.extension("SPV_KHR_storage_buffer_storage_class");
    b.memory_model(spirv::AddressingModel::Logical, spirv::MemoryModel::GLSL450);
    let void = b.type_void();
    let bool_ = b.type_bool();
    let u32t = b.type_int(32, 0);
    let v3 = b.type_vector(u32t, 3);
    let rta = b.type_runtime_array(u32t);
    b.decorate(rta, Decoration::ArrayStride, [lit(4)]);
    let st = b.type_struct([rta]);
    b.decorate(st, Decoration::Block, []);
    b.member_decorate(st, 0, Decoration::Offset, [lit(0)]);
    let p_st = b.type_pointer(None, StorageClass::StorageBuffer, st);
    let p_u = b.type_pointer(None, StorageClass::StorageBuffer, u32t);
    let pc = b.type_struct(vec![u32t; DETILE_PC_WORDS]);
    b.decorate(pc, Decoration::Block, []);
    for i in 0..DETILE_PC_WORDS as u32 {
        b.member_decorate(pc, i, Decoration::Offset, [lit(4 * i)]);
    }
    let p_pc = b.type_pointer(None, StorageClass::PushConstant, pc);
    let p_pcu = b.type_pointer(None, StorageClass::PushConstant, u32t);
    let p_in = b.type_pointer(None, StorageClass::Input, v3);
    let gid = global(&mut b, p_in, StorageClass::Input);
    b.decorate(gid, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::GlobalInvocationId)]);
    let src = global(&mut b, p_st, StorageClass::StorageBuffer);
    b.decorate(src, Decoration::DescriptorSet, [lit(0)]);
    b.decorate(src, Decoration::Binding, [lit(0)]);
    b.decorate(src, Decoration::NonWritable, []);
    let dst = global(&mut b, p_st, StorageClass::StorageBuffer);
    b.decorate(dst, Decoration::DescriptorSet, [lit(0)]);
    b.decorate(dst, Decoration::Binding, [lit(1)]);
    let pcv = global(&mut b, p_pc, StorageClass::PushConstant);
    let k: Vec<Word> = (0..=32).map(|i| b.constant_bit32(u32t, i)).collect();
    let kff = b.constant_bit32(u32t, 0xFF);
    let kffff = b.constant_bit32(u32t, 0xFFFF);
    let fty = b.type_function(void, []);
    let f = b.begin_function(void, None, FunctionControl::NONE, fty)?;
    b.begin_block(None)?;
    let mut pcw = Vec::with_capacity(DETILE_PC_WORDS);
    for i in 0..DETILE_PC_WORDS {
        let p = b.access_chain(p_pcu, None, pcv, [k[i]])?;
        pcw.push(b.load(u32t, None, p, None, [])?);
    }
    let (src_off, dst_off, w, h, tx, ty, pitch, shifts, count, stride, src_len) = (pcw[0], pcw[1], pcw[2], pcw[3], pcw[4], pcw[5], pcw[6], pcw[7], pcw[8], pcw[9], pcw[10]);
    let g = b.load(v3, None, gid, None, [])?;
    let gx = b.composite_extract(u32t, None, g, [0])?;
    let gy = b.composite_extract(u32t, None, g, [1])?;
    let row = b.i_mul(u32t, None, gy, stride)?;
    let o = b.i_add(u32t, None, row, gx)?;
    let inside = b.u_less_than(bool_, None, o, count)?;
    let (l_body, l_end) = (b.id(), b.id());
    b.selection_merge(l_end, SelectionControl::NONE)?;
    b.branch_conditional(inside, l_body, l_end, [])?;
    b.begin_block(Some(l_body))?;
    let bl = b.bitwise_and(u32t, None, shifts, kff)?;
    let s8 = b.shift_right_logical(u32t, None, shifts, k[8])?;
    let lw = b.bitwise_and(u32t, None, s8, kff)?;
    let s16 = b.shift_right_logical(u32t, None, shifts, k[16])?;
    let lh = b.bitwise_and(u32t, None, s16, kff)?;
    let e = b.shift_right_logical(u32t, None, shifts, k[24])?;
    let bw = b.shift_left_logical(u32t, None, k[1], lw)?;
    let mw = b.i_sub(u32t, None, bw, k[1])?;
    let bh = b.shift_left_logical(u32t, None, k[1], lh)?;
    let mh = b.i_sub(u32t, None, bh, k[1])?;
    let total = b.i_mul(u32t, None, w, h)?;
    // Byte offset of element `el` in binding 0.
    let offset = |b: &mut Builder, el: Word| -> Result<Word, rspirv::dr::Error> {
        let x = b.u_mod(u32t, None, el, w)?;
        let y = b.u_div(u32t, None, el, w)?;
        let x = b.i_add(u32t, None, x, tx)?;
        let y = b.i_add(u32t, None, y, ty)?;
        let by = b.shift_right_logical(u32t, None, y, lh)?;
        let bx = b.shift_right_logical(u32t, None, x, lw)?;
        let r = b.i_mul(u32t, None, by, pitch)?;
        let blk = b.i_add(u32t, None, r, bx)?;
        let blk = b.shift_left_logical(u32t, None, blk, bl)?;
        let xm = b.bitwise_and(u32t, None, x, mw)?;
        let ym = b.bitwise_and(u32t, None, y, mh)?;
        let mut inner = k[0];
        for i in 0..16 {
            let m = pcw[12 + i];
            let mx = b.bitwise_and(u32t, None, m, kffff)?;
            let my = b.shift_right_logical(u32t, None, m, k[16])?;
            let ax = b.bitwise_and(u32t, None, mx, xm)?;
            let ay = b.bitwise_and(u32t, None, my, ym)?;
            let cx = b.bit_count(u32t, None, ax)?;
            let cy = b.bit_count(u32t, None, ay)?;
            let c = b.i_add(u32t, None, cx, cy)?;
            let p = b.bitwise_and(u32t, None, c, k[1])?;
            let p = b.shift_left_logical(u32t, None, p, k[i])?;
            inner = b.bitwise_or(u32t, None, inner, p)?;
        }
        let inner = b.bitwise_xor(u32t, None, inner, pcw[11])?;
        let off = b.i_add(u32t, None, src_off, blk)?;
        b.i_add(u32t, None, off, inner)
    };
    // The dword holding byte `off` (0 when that dword is not below
    // `src_len`, a multiple of 4, or when `ok` is false).
    let src_words = b.shift_right_logical(u32t, None, src_len, k[2])?;
    let word_at = |b: &mut Builder, off: Word, ok: Word| -> Result<Word, rspirv::dr::Error> {
        let idx = b.shift_right_logical(u32t, None, off, k[2])?;
        let inb = b.u_less_than(bool_, None, idx, src_words)?;
        let inb = b.logical_and(bool_, None, inb, ok)?;
        let idx = b.select(u32t, None, inb, idx, k[0])?;
        let p = b.access_chain(p_u, None, src, [k[0], idx])?;
        let v = b.load(u32t, None, p, None, [])?;
        b.select(u32t, None, inb, v, k[0])
    };
    let wide = b.u_greater_than_equal(bool_, None, e, k[2])?;
    let (l_wide, l_narrow, l_join) = (b.id(), b.id(), b.id());
    b.selection_merge(l_join, SelectionControl::NONE)?;
    b.branch_conditional(wide, l_wide, l_narrow, [])?;
    // Elements of 4, 8 or 16 bytes: dword (o mod n) of element o / n, n
    // their dwords.
    b.begin_block(Some(l_wide))?;
    let q = b.i_sub(u32t, None, e, k[2])?;
    let el = b.shift_right_logical(u32t, None, o, q)?;
    let n = b.shift_left_logical(u32t, None, k[1], q)?;
    let nm = b.i_sub(u32t, None, n, k[1])?;
    let kd = b.bitwise_and(u32t, None, o, nm)?;
    let kb = b.shift_left_logical(u32t, None, kd, k[2])?;
    let base = offset(&mut b, el)?;
    let off = b.i_add(u32t, None, base, kb)?;
    let ok = b.u_less_than(bool_, None, el, total)?;
    let v_wide = word_at(&mut b, off, ok)?;
    b.branch(l_join)?;
    // Elements of 1 or 2 bytes: the 4 >> e elements from o << (2 - e).
    b.begin_block(Some(l_narrow))?;
    let per = b.shift_right_logical(u32t, None, k[4], e)?;
    let sh = b.i_sub(u32t, None, k[2], e)?;
    let first = b.shift_left_logical(u32t, None, o, sh)?;
    let bits = b.shift_left_logical(u32t, None, k[8], e)?;
    let one_bits = b.shift_left_logical(u32t, None, k[1], bits)?;
    let emask = b.i_sub(u32t, None, one_bits, k[1])?;
    let e3 = b.i_add(u32t, None, e, k[3])?;
    let mut acc = k[0];
    for j in 0..4 {
        let el = b.i_add(u32t, None, first, k[j])?;
        let in_word = b.u_less_than(bool_, None, k[j], per)?;
        let in_part = b.u_less_than(bool_, None, el, total)?;
        let ok = b.logical_and(bool_, None, in_word, in_part)?;
        let off = offset(&mut b, el)?;
        let wd = word_at(&mut b, off, ok)?;
        let lo = b.bitwise_and(u32t, None, off, k[3])?;
        let lo = b.shift_left_logical(u32t, None, lo, k[3])?;
        let v = b.shift_right_logical(u32t, None, wd, lo)?;
        let v = b.bitwise_and(u32t, None, v, emask)?;
        // (An element past the word's `per` shifts by 0: 2-byte elements 2 and 3 would shift by
        // 32 and 48, which SPIR-V leaves undefined; their value is 0 either way.)
        let at = b.shift_left_logical(u32t, None, k[j], e3)?;
        let at = b.select(u32t, None, in_word, at, k[0])?;
        let v = b.shift_left_logical(u32t, None, v, at)?;
        acc = b.bitwise_or(u32t, None, acc, v)?;
    }
    let v_narrow = acc;
    b.branch(l_join)?;
    b.begin_block(Some(l_join))?;
    let v = b.phi(u32t, None, [(v_wide, l_wide), (v_narrow, l_narrow)])?;
    let di = b.i_add(u32t, None, dst_off, o)?;
    let pd = b.access_chain(p_u, None, dst, [k[0], di])?;
    b.store(pd, v, None, [])?;
    b.branch(l_end)?;
    b.begin_block(Some(l_end))?;
    b.ret()?;
    b.end_function()?;
    b.entry_point(ExecutionModel::GLCompute, f, "main", [gid]);
    b.execution_mode(f, ExecutionMode::LocalSize, [DETILE_LOCAL_SIZE, 1, 1]);
    Ok(finish(b))
}

/// Workgroup size of `detile_native`. (The constants of this kernel are `static`s: a `const` line of this file is part of the translator source hash, see
/// `RESOLVE_HEADER_DWORDS`.)
pub static DETILE_NATIVE_LOCAL_SIZE: u32 = 64;
/// Push-constant dwords of `detile_native` (128 bytes, the guaranteed limit).
pub static DETILE_NATIVE_PC_WORDS: usize = 32;
/// Output dwords one row of the dispatch covers (a dispatch of `groups_x` of at most 65535 groups, then `groups_y` rows).
pub static DETILE_NATIVE_ROW: u32 = 65535 * 64;
/// Bit of the shifts word that makes the layout a thick 3D volume.
pub static DETILE_NATIVE_THICK: u32 = 1 << 31;
/// Bit of the shifts word that makes a 4-byte element the repacked 10_10_10_2 texel (`detile_native` rotates each output dword right by two
/// bits, `tile_native` rotates each tight dword left by two bits before it stores it). This is `vkformat::repack_texel` and `unpack_texel`
/// (the CPU detile and tile apply the same rotation): Vulkan formats.txt, `VK_FORMAT_A2B10G10R10_UNORM_PACK32` holds A in bits 30-31, and
/// the guest layout keeps its 2-bit channel in bits 0-1. Bit 30 is free (the shifts word uses bits 0-26 and 31). Only a layout whose
/// elements are 4 bytes may set it. (A `static`, never a `const`: see above.)
pub static DETILE_NATIVE_ROTATE: u32 = 1 << 30;

/// The engine's own device detiler: one (mip, layer) of a surface laid out in the console's address order (linear, a thin
/// patterned mode with mip tails and slice XOR, or a thick 3D volume), read from guest memory as the device holds it (a buffer
/// device address) and written as the tightly packed rows (volume: slices one after another) `NativeLayout::detile_mip_into` and
/// `detile_volume_into` write, to a buffer device address. Bytes are moved, never converted.
///
/// The address of an element is the CPU detiler's full-coordinate rule, which is XOR-linear in the coordinates: block base `((y >> lh)
/// * pitch_blocks + (x >> lw)) << block_log2` (plus a volume's slab `(z >> bd_log2) * slab_bytes`), then the XOR over address bits i
/// of the parities of `x & mask_x[i]`, `y & mask_y[i]` and `z & mask_z[i]`, then the slice word, with x and y the element's
/// coordinates plus the mip tail's (the masks are the whole coordinate, not the in-block part, so a pattern bit that takes a
/// coordinate bit above the block is the same as on the CPU). A linear surface is the block of one element (`block_log2` =
/// `elem_log2`, `pitch_blocks` = the pitch, masks 0). An element of 4, 8 or 16 bytes is one invocation (its element address is worked out once, then its 1, 2 or 4 output dwords
/// are read and written); an element of 1 or 2 bytes shares its dword with others, so one invocation writes one output dword and they pack exactly.
/// The dispatch is `ceil(count / n)` invocations, n the element's dwords (`gpudetile::Job::invocations`).
/// Bytes outside [lo, hi) of the layer read as zero (the CPU path reads only that interval).
///
/// Push constants: {src (low, high): the address of byte 0 of the layer, dst (low, high): the output, src_off: the mip's byte
/// offset in the layer, w, h: the mip's size in elements, tx | depth, ty | log2 block depth: the mip tail's coordinates (a volume: its
/// depth and its block depth's log2), pitch_blocks, block_log2 | lw << 8 | lh << 16 | elem_log2 << 24 | ROTATE << 30 | THICK << 31, count: output
/// dwords, slice word (the pattern's slice bits XORed into every offset), lo, hi, slab_bytes, then per address bit i < 16 one mask
/// word: x | y << 16 (a volume: x | y << 8 | z << 16)}. `src` is a multiple of 4.
pub fn detile_native() -> Vec<u32> {
    build_native(false).expect("native detile kernel")
}

/// The inverse of [`detile_native`]: one (mip, layer) of tightly packed rows (volume: slices one after another) written into the
/// console's address order, at the same addresses `detile_native` reads them from. It takes the same 32 push-constant words with the
/// two addresses exchanged: `src` is the tight rows, `dst` is byte 0 of the layer; `count` is the tight rows' dwords, `lo`, `hi` the
/// bytes of the layer it may write. The address rule is one function of the element's coordinates and is injective over the elements
/// (a block swizzle is a bijection, the mip tails' coordinates are distinct, the slice XOR is one constant of the layer), so every
/// element's bytes are written by exactly one invocation: the scatter is the exact inverse of the gather. Bytes of the layer that
/// are no element's (padding, the other mips) and bytes outside [lo, hi) are never written. Elements of 4, 8 or 16 bytes are one invocation
/// each (the dispatch is the same `ceil(count / n)`), stored a dword at a time when the dword is aligned and inside [lo, hi), else byte by byte; elements of 1 or 2 bytes are stored byte by byte
/// (8-bit storage through a physical storage buffer pointer: a memory location is 8 bits in the Vulkan memory model, so two
/// invocations that write neighbouring bytes of a dword do not race). Bytes are moved, never converted.
pub fn tile_native() -> Vec<u32> {
    build_native(true).expect("native tile kernel")
}

fn build_native(tile: bool) -> Result<Vec<u32>, rspirv::dr::Error> {
    let lit = Operand::LiteralBit32;
    let mut b = Builder::new();
    b.set_version(1, 3);
    b.capability(Capability::Shader);
    b.capability(Capability::Int64);
    b.capability(Capability::PhysicalStorageBufferAddresses);
    b.extension("SPV_KHR_physical_storage_buffer");
    if tile {
        b.capability(Capability::Int8);
        b.capability(Capability::StorageBuffer8BitAccess);
        b.extension("SPV_KHR_8bit_storage");
    }
    b.memory_model(spirv::AddressingModel::PhysicalStorageBuffer64, spirv::MemoryModel::GLSL450);
    let void = b.type_void();
    let bool_ = b.type_bool();
    let u32t = b.type_int(32, 0);
    let u64t = b.type_int(64, 0);
    let v3 = b.type_vector(u32t, 3);
    let p_dev = b.type_pointer(None, StorageClass::PhysicalStorageBuffer, u32t);
    let (u8t, p_dev8) = if tile {
        let t = b.type_int(8, 0);
        (t, b.type_pointer(None, StorageClass::PhysicalStorageBuffer, t))
    } else {
        (0, 0)
    };
    let p_fn = b.type_pointer(None, StorageClass::Function, u32t);
    let pc = b.type_struct(vec![u32t; DETILE_NATIVE_PC_WORDS]);
    b.decorate(pc, Decoration::Block, []);
    for i in 0..DETILE_NATIVE_PC_WORDS as u32 {
        b.member_decorate(pc, i, Decoration::Offset, [lit(4 * i)]);
    }
    let p_pc = b.type_pointer(None, StorageClass::PushConstant, pc);
    let p_pcu = b.type_pointer(None, StorageClass::PushConstant, u32t);
    let p_in = b.type_pointer(None, StorageClass::Input, v3);
    let gid = global(&mut b, p_in, StorageClass::Input);
    b.decorate(gid, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::GlobalInvocationId)]);
    let pcv = global(&mut b, p_pc, StorageClass::PushConstant);
    let k: Vec<Word> = (0..=32).map(|i| b.constant_bit32(u32t, i)).collect();
    let k_row = b.constant_bit32(u32t, DETILE_NATIVE_ROW);
    let k_ff = b.constant_bit32(u32t, 0xFF);
    let k_ffff = b.constant_bit32(u32t, 0xFFFF);
    let k_all = b.constant_bit32(u32t, 0xFFFF_FFFF);
    let k_not3 = b.constant_bit32(u32t, !3);
    let k32_64 = b.constant_bit64(u64t, 32);
    let k2_64 = b.constant_bit64(u64t, 2);
    let fty = b.type_function(void, []);
    let f = b.begin_function(void, None, FunctionControl::NONE, fty)?;
    b.begin_block(None)?;
    let mut pcw = Vec::with_capacity(DETILE_NATIVE_PC_WORDS);
    for i in 0..DETILE_NATIVE_PC_WORDS {
        let p = b.access_chain(p_pcu, None, pcv, [k[i]])?;
        pcw.push(b.load(u32t, None, p, None, [])?);
    }
    let addr64 = |b: &mut Builder, lo: Word, hi: Word| -> Result<Word, rspirv::dr::Error> {
        let l = b.u_convert(u64t, None, lo)?;
        let h = b.u_convert(u64t, None, hi)?;
        let h = b.shift_left_logical(u64t, None, h, k32_64)?;
        b.bitwise_or(u64t, None, l, h)
    };
    let src = addr64(&mut b, pcw[0], pcw[1])?;
    let dst = addr64(&mut b, pcw[2], pcw[3])?;
    let (src_off, w, h, tx, ty, pitch, shifts, count, zxor, lo_b, hi_b, slab) = (pcw[4], pcw[5], pcw[6], pcw[7], pcw[8], pcw[9], pcw[10], pcw[11], pcw[12], pcw[13], pcw[14], pcw[15]);
    let g = b.load(v3, None, gid, None, [])?;
    let gx = b.composite_extract(u32t, None, g, [0])?;
    let gy = b.composite_extract(u32t, None, g, [1])?;
    let row = b.i_mul(u32t, None, gy, k_row)?;
    let o = b.i_add(u32t, None, row, gx)?;
    // The element size: elements of 4, 8 or 16 bytes are one invocation each (its n = 1 << q output dwords, so the address of the element is
    // worked out once, not once a dword), elements of 1 or 2 bytes one invocation a dword. `ninv` is the invocations of the dispatch.
    let s24 = b.shift_right_logical(u32t, None, shifts, k[24])?;
    let e = b.bitwise_and(u32t, None, s24, k[7])?;
    let wide = b.u_greater_than_equal(bool_, None, e, k[2])?;
    let q_raw = b.i_sub(u32t, None, e, k[2])?;
    let q = b.select(u32t, None, wide, q_raw, k[0])?;
    let n = b.shift_left_logical(u32t, None, k[1], q)?;
    let n_less = b.i_sub(u32t, None, n, k[1])?;
    let count_up = b.i_add(u32t, None, count, n_less)?;
    let ninv = b.shift_right_logical(u32t, None, count_up, q)?;
    let inside = b.u_less_than(bool_, None, o, ninv)?;
    let (l_body, l_end) = (b.id(), b.id());
    b.selection_merge(l_end, SelectionControl::NONE)?;
    b.branch_conditional(inside, l_body, l_end, [])?;
    b.begin_block(Some(l_body))?;
    let bl = b.bitwise_and(u32t, None, shifts, k_ff)?;
    let s8 = b.shift_right_logical(u32t, None, shifts, k[8])?;
    let lw = b.bitwise_and(u32t, None, s8, k_ff)?;
    let s16 = b.shift_right_logical(u32t, None, shifts, k[16])?;
    let lh = b.bitwise_and(u32t, None, s16, k_ff)?;
    let thick_bit = b.shift_right_logical(u32t, None, shifts, k[31])?;
    let thick = b.i_not_equal(bool_, None, thick_bit, k[0])?;
    // The repack bit (bit 30 of the shifts word): the element's 10_10_10_2 rotation, applied to the dword the kernel moves.
    let rot_sh = b.shift_right_logical(u32t, None, shifts, k[30])?;
    let rot_bit = b.bitwise_and(u32t, None, rot_sh, k[1])?;
    let rot_on = b.i_not_equal(bool_, None, rot_bit, k[0])?;
    // The elements of the part: w * h (* depth of a volume).
    let depth = b.select(u32t, None, thick, tx, k[1])?;
    let wh = b.i_mul(u32t, None, w, h)?;
    let total = b.i_mul(u32t, None, wh, depth)?;
    // The pattern's masks of each address bit: a layer (x 16 bits, y 16 bits) or a volume (x, y, z 8 bits each).
    let (mxs, mys, mzs) = {
        let (mut mxs, mut mys, mut mzs) = (Vec::new(), Vec::new(), Vec::new());
        for i in 0..16 {
            let m = pcw[16 + i];
            let thin_x = b.bitwise_and(u32t, None, m, k_ffff)?;
            let thick_x = b.bitwise_and(u32t, None, m, k_ff)?;
            mxs.push(b.select(u32t, None, thick, thick_x, thin_x)?);
            let thin_y = b.shift_right_logical(u32t, None, m, k[16])?;
            let m8 = b.shift_right_logical(u32t, None, m, k[8])?;
            let thick_y = b.bitwise_and(u32t, None, m8, k_ff)?;
            mys.push(b.select(u32t, None, thick, thick_y, thin_y)?);
            let m16 = b.shift_right_logical(u32t, None, m, k[16])?;
            let thick_z = b.bitwise_and(u32t, None, m16, k_ff)?;
            mzs.push(b.select(u32t, None, thick, thick_z, k[0])?);
        }
        (mxs, mys, mzs)
    };
    // The byte offset in the layer of element `el` of the part.
    let offset = |b: &mut Builder, el: Word| -> Result<Word, rspirv::dr::Error> {
        let t = b.u_div(u32t, None, el, w)?;
        let tw = b.i_mul(u32t, None, t, w)?;
        let x = b.i_sub(u32t, None, el, tw)?;
        let z = b.u_div(u32t, None, t, h)?;
        let zh = b.i_mul(u32t, None, z, h)?;
        let y = b.i_sub(u32t, None, t, zh)?;
        let tx_e = b.select(u32t, None, thick, k[0], tx)?;
        let ty_e = b.select(u32t, None, thick, k[0], ty)?;
        let x = b.i_add(u32t, None, x, tx_e)?;
        let y = b.i_add(u32t, None, y, ty_e)?;
        let by = b.shift_right_logical(u32t, None, y, lh)?;
        let bx = b.shift_right_logical(u32t, None, x, lw)?;
        let r = b.i_mul(u32t, None, by, pitch)?;
        let blk = b.i_add(u32t, None, r, bx)?;
        let blk = b.shift_left_logical(u32t, None, blk, bl)?;
        let bd = b.select(u32t, None, thick, ty, k[0])?;
        let zs = b.shift_right_logical(u32t, None, z, bd)?;
        let slabs = b.i_mul(u32t, None, zs, slab)?;
        let slabs = b.select(u32t, None, thick, slabs, k[0])?;
        let mut inner = k[0];
        for i in 0..16 {
            let ax = b.bitwise_and(u32t, None, mxs[i], x)?;
            let ay = b.bitwise_and(u32t, None, mys[i], y)?;
            let az = b.bitwise_and(u32t, None, mzs[i], z)?;
            // (The parity of the three counts is the parity of the count of the xor of the three.)
            let axy = b.bitwise_xor(u32t, None, ax, ay)?;
            let axyz = b.bitwise_xor(u32t, None, axy, az)?;
            let c = b.bit_count(u32t, None, axyz)?;
            let p = b.bitwise_and(u32t, None, c, k[1])?;
            let p = b.shift_left_logical(u32t, None, p, k[i])?;
            inner = b.bitwise_or(u32t, None, inner, p)?;
        }
        let inner = b.bitwise_xor(u32t, None, inner, zxor)?;
        let off = b.i_add(u32t, None, src_off, blk)?;
        let off = b.i_add(u32t, None, off, slabs)?;
        b.i_add(u32t, None, off, inner)
    };
    // The dword at byte `off` (a multiple of 4) of the layer, its bytes outside [lo, hi) zero, 0 when `ok` is false.
    let word_at = |b: &mut Builder, off: Word, ok: Word| -> Result<Word, rspirv::dr::Error> {
        let w0 = b.bitwise_and(u32t, None, off, k_not3)?;
        let lo_gt = b.u_greater_than(bool_, None, lo_b, w0)?;
        let lo_d = b.i_sub(u32t, None, lo_b, w0)?;
        let a = b.select(u32t, None, lo_gt, lo_d, k[0])?;
        let a_lt = b.u_less_than(bool_, None, a, k[4])?;
        let vl = b.select(u32t, None, a_lt, a, k[4])?;
        let hi_gt = b.u_greater_than(bool_, None, hi_b, w0)?;
        let hi_d = b.i_sub(u32t, None, hi_b, w0)?;
        let hh = b.select(u32t, None, hi_gt, hi_d, k[0])?;
        let hh_lt = b.u_less_than(bool_, None, hh, k[4])?;
        let vh = b.select(u32t, None, hh_lt, hh, k[4])?;
        let some = b.u_less_than(bool_, None, vl, vh)?;
        let inr = b.logical_and(bool_, None, some, ok)?;
        // The bytes vl..vh of the dword.
        let vh_full = b.u_greater_than_equal(bool_, None, vh, k[4])?;
        let vh8 = b.shift_left_logical(u32t, None, vh, k[3])?;
        let vh_sh = b.select(u32t, None, vh_full, k[0], vh8)?;
        let one_h = b.shift_left_logical(u32t, None, k[1], vh_sh)?;
        let mh = b.i_sub(u32t, None, one_h, k[1])?;
        let mh = b.select(u32t, None, vh_full, k_all, mh)?;
        let vl_full = b.u_greater_than_equal(bool_, None, vl, k[4])?;
        let vl8 = b.shift_left_logical(u32t, None, vl, k[3])?;
        let vl_sh = b.select(u32t, None, vl_full, k[0], vl8)?;
        let one_l = b.shift_left_logical(u32t, None, k[1], vl_sh)?;
        let ml = b.i_sub(u32t, None, one_l, k[1])?;
        let ml = b.select(u32t, None, vl_full, k_all, ml)?;
        let nml = b.not(u32t, None, ml)?;
        let m = b.bitwise_and(u32t, None, mh, nml)?;
        let res = b.variable(p_fn, None, StorageClass::Function, None);
        b.store(res, k[0], None, [])?;
        let (l_t, l_m) = (b.id(), b.id());
        b.selection_merge(l_m, SelectionControl::NONE)?;
        b.branch_conditional(inr, l_t, l_m, [])?;
        b.begin_block(Some(l_t))?;
        let w64 = b.u_convert(u64t, None, w0)?;
        let at = b.i_add(u64t, None, src, w64)?;
        let p = b.convert_u_to_ptr(p_dev, None, at)?;
        let v = b.load(u32t, None, p, Some(spirv::MemoryAccess::ALIGNED), [lit(4)])?;
        let v = b.bitwise_and(u32t, None, v, m)?;
        b.store(res, v, None, [])?;
        b.branch(l_m)?;
        b.begin_block(Some(l_m))?;
        b.load(u32t, None, res, None, [])
    };
    if tile {
        // One byte `val` (low 8 bits) of the layer at byte `off`, when `cond`.
        let store_byte = |b: &mut Builder, off: Word, val: Word, cond: Word| -> Result<(), rspirv::dr::Error> {
            let (l_t, l_m) = (b.id(), b.id());
            b.selection_merge(l_m, SelectionControl::NONE)?;
            b.branch_conditional(cond, l_t, l_m, [])?;
            b.begin_block(Some(l_t))?;
            let off64 = b.u_convert(u64t, None, off)?;
            let at = b.i_add(u64t, None, dst, off64)?;
            let p = b.convert_u_to_ptr(p_dev8, None, at)?;
            let v8 = b.u_convert(u8t, None, val)?;
            b.store(p, v8, Some(spirv::MemoryAccess::ALIGNED), [lit(1)])?;
            b.branch(l_m)?;
            b.begin_block(Some(l_m))?;
            Ok(())
        };
        // Whether byte `off` of the layer is inside [lo, hi).
        let in_range = |b: &mut Builder, off: Word| -> Result<Word, rspirv::dr::Error> {
            let a = b.u_greater_than_equal(bool_, None, off, lo_b)?;
            let c = b.u_less_than(bool_, None, off, hi_b)?;
            b.logical_and(bool_, None, a, c)
        };
        let (l_wide, l_narrow, l_join) = (b.id(), b.id(), b.id());
        b.selection_merge(l_join, SelectionControl::NONE)?;
        b.branch_conditional(wide, l_wide, l_narrow, [])?;
        // Elements of 4, 8 or 16 bytes: invocation o is element o, its n tight dwords (o * n + j) go to the element's address plus 4 * j.
        b.begin_block(Some(l_wide))?;
        {
            let base = offset(&mut b, o)?;
            let ok = b.u_less_than(bool_, None, o, total)?;
            let o_n = b.shift_left_logical(u32t, None, o, q)?;
            for j in 0..4 {
                let in_el = b.u_less_than(bool_, None, k[j], n)?;
                let di = b.i_add(u32t, None, o_n, k[j])?;
                let in_out = b.u_less_than(bool_, None, di, count)?;
                let have = b.logical_and(bool_, None, in_el, in_out)?;
                let (l_dw, l_dw_end) = (b.id(), b.id());
                b.selection_merge(l_dw_end, SelectionControl::NONE)?;
                b.branch_conditional(have, l_dw, l_dw_end, [])?;
                b.begin_block(Some(l_dw))?;
                let di64 = b.u_convert(u64t, None, di)?;
                let di4 = b.shift_left_logical(u64t, None, di64, k2_64)?;
                let tat = b.i_add(u64t, None, src, di4)?;
                let tp = b.convert_u_to_ptr(p_dev, None, tat)?;
                let tv_raw = b.load(u32t, None, tp, Some(spirv::MemoryAccess::ALIGNED), [lit(4)])?;
                // The repacked texel goes back to the guest's order: rotate left by two (`vkformat::unpack_texel`). Only a 4-byte element has the bit.
                let tv = {
                    let hi = b.shift_left_logical(u32t, None, tv_raw, k[2])?;
                    let lo = b.shift_right_logical(u32t, None, tv_raw, k[30])?;
                    let rotated = b.bitwise_or(u32t, None, hi, lo)?;
                    b.select(u32t, None, rot_on, rotated, tv_raw)?
                };
                let off = b.i_add(u32t, None, base, k[4 * j])?;
                // A whole dword: aligned, and [off, off + 4) inside [lo, hi).
                let low2 = b.bitwise_and(u32t, None, off, k[3])?;
                let aligned = b.i_equal(bool_, None, low2, k[0])?;
                let end = b.i_add(u32t, None, off, k[4])?;
                let a = b.u_greater_than_equal(bool_, None, off, lo_b)?;
                let c = b.u_less_than_equal(bool_, None, end, hi_b)?;
                let inside = b.logical_and(bool_, None, a, c)?;
                let whole = b.logical_and(bool_, None, aligned, inside)?;
                let whole = b.logical_and(bool_, None, whole, ok)?;
                let (l_fast, l_slow, l_done) = (b.id(), b.id(), b.id());
                b.selection_merge(l_done, SelectionControl::NONE)?;
                b.branch_conditional(whole, l_fast, l_slow, [])?;
                b.begin_block(Some(l_fast))?;
                let off64 = b.u_convert(u64t, None, off)?;
                let at = b.i_add(u64t, None, dst, off64)?;
                let p = b.convert_u_to_ptr(p_dev, None, at)?;
                b.store(p, tv, Some(spirv::MemoryAccess::ALIGNED), [lit(4)])?;
                b.branch(l_done)?;
                b.begin_block(Some(l_slow))?;
                for jj in 0..4 {
                    let a = b.i_add(u32t, None, off, k[jj])?;
                    let inr = in_range(&mut b, a)?;
                    let cond = b.logical_and(bool_, None, inr, ok)?;
                    let sh = b.shift_right_logical(u32t, None, tv, k[8 * jj])?;
                    store_byte(&mut b, a, sh, cond)?;
                }
                b.branch(l_done)?;
                b.begin_block(Some(l_done))?;
                b.branch(l_dw_end)?;
                b.begin_block(Some(l_dw_end))?;
            }
        }
        b.branch(l_join)?;
        // Elements of 1 or 2 bytes: the 4 >> e elements of dword o, each stored byte by byte.
        b.begin_block(Some(l_narrow))?;
        {
            // The tight dword `o`.
            let o64 = b.u_convert(u64t, None, o)?;
            let o4 = b.shift_left_logical(u64t, None, o64, k2_64)?;
            let at = b.i_add(u64t, None, src, o4)?;
            let p = b.convert_u_to_ptr(p_dev, None, at)?;
            let tv = b.load(u32t, None, p, Some(spirv::MemoryAccess::ALIGNED), [lit(4)])?;
            let per = b.shift_right_logical(u32t, None, k[4], e)?;
            let sh = b.i_sub(u32t, None, k[2], e)?;
            let first = b.shift_left_logical(u32t, None, o, sh)?;
            let bits = b.shift_left_logical(u32t, None, k[8], e)?;
            let one_bits = b.shift_left_logical(u32t, None, k[1], bits)?;
            let emask = b.i_sub(u32t, None, one_bits, k[1])?;
            let e3 = b.i_add(u32t, None, e, k[3])?;
            let esz = b.shift_left_logical(u32t, None, k[1], e)?;
            for j in 0..4 {
                let el = b.i_add(u32t, None, first, k[j])?;
                let in_word = b.u_less_than(bool_, None, k[j], per)?;
                let in_part = b.u_less_than(bool_, None, el, total)?;
                let ok = b.logical_and(bool_, None, in_word, in_part)?;
                let off = offset(&mut b, el)?;
                let at = b.shift_left_logical(u32t, None, k[j], e3)?;
                let at = b.select(u32t, None, in_word, at, k[0])?;
                let v = b.shift_right_logical(u32t, None, tv, at)?;
                let v = b.bitwise_and(u32t, None, v, emask)?;
                for bi in 0..2 {
                    let in_el = b.u_less_than(bool_, None, k[bi], esz)?;
                    let a = b.i_add(u32t, None, off, k[bi])?;
                    let inr = in_range(&mut b, a)?;
                    let cond = b.logical_and(bool_, None, inr, ok)?;
                    let cond = b.logical_and(bool_, None, cond, in_el)?;
                    let byte = b.shift_right_logical(u32t, None, v, k[8 * bi])?;
                    store_byte(&mut b, a, byte, cond)?;
                }
            }
        }
        b.branch(l_join)?;
        b.begin_block(Some(l_join))?;
        b.branch(l_end)?;
    } else {
    let (l_wide, l_narrow, l_join) = (b.id(), b.id(), b.id());
    b.selection_merge(l_join, SelectionControl::NONE)?;
    b.branch_conditional(wide, l_wide, l_narrow, [])?;
    // Elements of 4, 8 or 16 bytes: invocation o is element o, its n dwords (o * n + j) are written from the element's address plus 4 * j.
    b.begin_block(Some(l_wide))?;
    {
        let base = offset(&mut b, o)?;
        let ok = b.u_less_than(bool_, None, o, total)?;
        let o_n = b.shift_left_logical(u32t, None, o, q)?;
        for j in 0..4 {
            let in_el = b.u_less_than(bool_, None, k[j], n)?;
            let di = b.i_add(u32t, None, o_n, k[j])?;
            let in_out = b.u_less_than(bool_, None, di, count)?;
            let have = b.logical_and(bool_, None, in_el, in_out)?;
            let (l_dw, l_dw_end) = (b.id(), b.id());
            b.selection_merge(l_dw_end, SelectionControl::NONE)?;
            b.branch_conditional(have, l_dw, l_dw_end, [])?;
            b.begin_block(Some(l_dw))?;
            let off = b.i_add(u32t, None, base, k[4 * j])?;
            let v = word_at(&mut b, off, ok)?;
            // The guest's 10_10_10_2 texel into the Vulkan image's order: rotate right by two (`vkformat::repack_texel`). Only a 4-byte element has the bit.
            let v = {
                let lo = b.shift_right_logical(u32t, None, v, k[2])?;
                let hi = b.shift_left_logical(u32t, None, v, k[30])?;
                let rotated = b.bitwise_or(u32t, None, lo, hi)?;
                b.select(u32t, None, rot_on, rotated, v)?
            };
            let di64 = b.u_convert(u64t, None, di)?;
            let di4 = b.shift_left_logical(u64t, None, di64, k2_64)?;
            let at = b.i_add(u64t, None, dst, di4)?;
            let p = b.convert_u_to_ptr(p_dev, None, at)?;
            b.store(p, v, Some(spirv::MemoryAccess::ALIGNED), [lit(4)])?;
            b.branch(l_dw_end)?;
            b.begin_block(Some(l_dw_end))?;
        }
    }
    b.branch(l_join)?;
    // Elements of 1 or 2 bytes: the 4 >> e elements from o << (2 - e).
    b.begin_block(Some(l_narrow))?;
    {
        let per = b.shift_right_logical(u32t, None, k[4], e)?;
        let sh = b.i_sub(u32t, None, k[2], e)?;
        let first = b.shift_left_logical(u32t, None, o, sh)?;
        let bits = b.shift_left_logical(u32t, None, k[8], e)?;
        let one_bits = b.shift_left_logical(u32t, None, k[1], bits)?;
        let emask = b.i_sub(u32t, None, one_bits, k[1])?;
        let e3 = b.i_add(u32t, None, e, k[3])?;
        let mut acc = k[0];
        for j in 0..4 {
            let el = b.i_add(u32t, None, first, k[j])?;
            let in_word = b.u_less_than(bool_, None, k[j], per)?;
            let in_part = b.u_less_than(bool_, None, el, total)?;
            let ok = b.logical_and(bool_, None, in_word, in_part)?;
            let off = offset(&mut b, el)?;
            let wd = word_at(&mut b, off, ok)?;
            let lo = b.bitwise_and(u32t, None, off, k[3])?;
            let lo = b.shift_left_logical(u32t, None, lo, k[3])?;
            let v = b.shift_right_logical(u32t, None, wd, lo)?;
            let v = b.bitwise_and(u32t, None, v, emask)?;
            let at = b.shift_left_logical(u32t, None, k[j], e3)?;
            let at = b.select(u32t, None, in_word, at, k[0])?;
            let v = b.shift_left_logical(u32t, None, v, at)?;
            acc = b.bitwise_or(u32t, None, acc, v)?;
        }
        let o64 = b.u_convert(u64t, None, o)?;
        let o4 = b.shift_left_logical(u64t, None, o64, k2_64)?;
        let at = b.i_add(u64t, None, dst, o4)?;
        let p = b.convert_u_to_ptr(p_dev, None, at)?;
        b.store(p, acc, Some(spirv::MemoryAccess::ALIGNED), [lit(4)])?;
    }
    b.branch(l_join)?;
    b.begin_block(Some(l_join))?;
    b.branch(l_end)?;
    }
    b.begin_block(Some(l_end))?;
    b.ret()?;
    b.end_function()?;
    b.entry_point(ExecutionModel::GLCompute, f, "main", [gid]);
    b.execution_mode(f, ExecutionMode::LocalSize, [DETILE_NATIVE_LOCAL_SIZE, 1, 1]);
    Ok(finish(b))
}

/// Workgroup size of `latency_test`.
pub const LATENCY_LOCAL_SIZE: u32 = 64;

/// A test kernel (`dsport --dispatch-bench`): each invocation runs `iters`
/// (push constant 0) steps of a dependent integer chain seeded by its index
/// and stores the result at dword `base + index` of binding 0 (push constant
/// 1). `salt` is baked into the code: kernels with different salts are
/// different programs (and pipelines).
pub fn latency_test(salt: u32) -> Vec<u32> {
    build_latency(salt).expect("latency test kernel")
}

fn build_latency(salt: u32) -> Result<Vec<u32>, rspirv::dr::Error> {
    let lit = Operand::LiteralBit32;
    let mut b = Builder::new();
    b.set_version(1, 3);
    b.capability(Capability::Shader);
    b.extension("SPV_KHR_storage_buffer_storage_class");
    b.memory_model(spirv::AddressingModel::Logical, spirv::MemoryModel::GLSL450);
    let void = b.type_void();
    let bool_ = b.type_bool();
    let u32t = b.type_int(32, 0);
    let v3 = b.type_vector(u32t, 3);
    let rta = b.type_runtime_array(u32t);
    b.decorate(rta, Decoration::ArrayStride, [lit(4)]);
    let st = b.type_struct([rta]);
    b.decorate(st, Decoration::Block, []);
    b.member_decorate(st, 0, Decoration::Offset, [lit(0)]);
    let p_st = b.type_pointer(None, StorageClass::StorageBuffer, st);
    let p_u = b.type_pointer(None, StorageClass::StorageBuffer, u32t);
    let pc = b.type_struct([u32t, u32t]);
    b.decorate(pc, Decoration::Block, []);
    b.member_decorate(pc, 0, Decoration::Offset, [lit(0)]);
    b.member_decorate(pc, 1, Decoration::Offset, [lit(4)]);
    let p_pc = b.type_pointer(None, StorageClass::PushConstant, pc);
    let p_pcu = b.type_pointer(None, StorageClass::PushConstant, u32t);
    let p_in = b.type_pointer(None, StorageClass::Input, v3);
    let gid = global(&mut b, p_in, StorageClass::Input);
    b.decorate(gid, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::GlobalInvocationId)]);
    let buf = global(&mut b, p_st, StorageClass::StorageBuffer);
    b.decorate(buf, Decoration::DescriptorSet, [lit(0)]);
    b.decorate(buf, Decoration::Binding, [lit(0)]);
    let pcv = global(&mut b, p_pc, StorageClass::PushConstant);
    let c0 = b.constant_bit32(u32t, 0);
    let c1 = b.constant_bit32(u32t, 1);
    let cm = b.constant_bit32(u32t, 1664525);
    let ca = b.constant_bit32(u32t, 1013904223u32.wrapping_add(salt.wrapping_mul(2)));
    let fty = b.type_function(void, []);
    let f = b.begin_function(void, None, FunctionControl::NONE, fty)?;
    let l_entry = b.begin_block(None)?;
    let g = b.load(v3, None, gid, None, [])?;
    let x0 = b.composite_extract(u32t, None, g, [0])?;
    let p_it = b.access_chain(p_pcu, None, pcv, [c0])?;
    let iters = b.load(u32t, None, p_it, None, [])?;
    let p_base = b.access_chain(p_pcu, None, pcv, [c1])?;
    let base = b.load(u32t, None, p_base, None, [])?;
    let (l_head, l_body, l_cont, l_merge) = (b.id(), b.id(), b.id(), b.id());
    let (x_next, i_next) = (b.id(), b.id());
    b.branch(l_head)?;
    b.begin_block(Some(l_head))?;
    let i = b.phi(u32t, None, [(c0, l_entry), (i_next, l_cont)])?;
    let x = b.phi(u32t, None, [(x0, l_entry), (x_next, l_cont)])?;
    // OpLoopMerge is the second-to-last instruction of its block (spirv-val): the condition comes first.
    let more = b.u_less_than(bool_, None, i, iters)?;
    b.loop_merge(l_merge, l_cont, spirv::LoopControl::NONE, [])?;
    b.branch_conditional(more, l_body, l_merge, [])?;
    b.begin_block(Some(l_body))?;
    let m = b.i_mul(u32t, None, x, cm)?;
    b.i_add(u32t, Some(x_next), m, ca)?;
    b.branch(l_cont)?;
    b.begin_block(Some(l_cont))?;
    b.i_add(u32t, Some(i_next), i, c1)?;
    b.branch(l_head)?;
    b.begin_block(Some(l_merge))?;
    let idx = b.i_add(u32t, None, base, x0)?;
    let p = b.access_chain(p_u, None, buf, [c0, idx])?;
    b.store(p, x, None, [])?;
    b.ret()?;
    b.end_function()?;
    b.entry_point(ExecutionModel::GLCompute, f, "main", [gid]);
    b.execution_mode(f, ExecutionMode::LocalSize, [LATENCY_LOCAL_SIZE, 1, 1]);
    Ok(finish(b))
}

/// Workgroup size (each axis) of `sharpen`.
pub const SHARPEN_LOCAL: u32 = 8;

/// The PC settings' sharpening of the presented image: binding 0 the image to sharpen, binding
/// 1 the result (storage images, rgba16f), push constants {width, height, amount}. Each pixel
/// moves away from the mean of its four neighbours by `amount` times the difference, kept within
/// the range of its 3x3 neighbourhood (so edges get no halo); alpha 1.
/// The upscalers' merge (`gpu::upscale`): each pixel of the title's TAA output (binding 1,
/// RGBA16F storage image) takes the upscaler's colour times the exposure the TAA applies to its
/// input (the first float of binding 2, a storage buffer: the TAA's output is pre-exposed) and
/// keeps its own alpha, which the TAA packs with per-pixel data later passes read. The
/// upscaler's output at the TAA output's size is read pixel for pixel (binding 0, a storage
/// image); at a smaller size (the screen's, below the title's output) it is sampled at each
/// pixel's place with the linear sampler of binding 3 (a combined image sampler of the same
/// image). Push constants: the TAA output's width and height, the upscaler output's width and
/// height.
pub fn rgb_merge() -> Vec<u32> {
    build_rgb_merge().expect("rgb merge kernel")
}

/// The merge kernel's workgroup side.
pub const RGB_MERGE_LOCAL: u32 = 8;

/// The merge kernel's push constants (bytes).
pub const RGB_MERGE_PC_BYTES: u32 = 16;

fn build_rgb_merge() -> Result<Vec<u32>, rspirv::dr::Error> {
    use rspirv::spirv::{Dim, ImageFormat, ImageOperands};
    let lit = Operand::LiteralBit32;
    let mut b = Builder::new();
    b.set_version(1, 3);
    b.capability(Capability::Shader);
    b.memory_model(spirv::AddressingModel::Logical, spirv::MemoryModel::GLSL450);
    let void = b.type_void();
    let bool_ = b.type_bool();
    let u32t = b.type_int(32, 0);
    let i32t = b.type_int(32, 1);
    let f32t = b.type_float(32, None);
    let v3u = b.type_vector(u32t, 3);
    let v2i = b.type_vector(i32t, 2);
    let v2f = b.type_vector(f32t, 2);
    let v4f = b.type_vector(f32t, 4);
    let img = b.type_image(f32t, Dim::Dim2D, 0, 0, 0, 2, ImageFormat::Rgba16f, None);
    let p_img = b.type_pointer(None, StorageClass::UniformConstant, img);
    let simg = b.type_image(f32t, Dim::Dim2D, 0, 0, 0, 1, ImageFormat::Unknown, None);
    let sampled = b.type_sampled_image(simg);
    let p_sampled = b.type_pointer(None, StorageClass::UniformConstant, sampled);
    let pc = b.type_struct([u32t, u32t, u32t, u32t]);
    b.decorate(pc, Decoration::Block, []);
    for (m, off) in [(0, 0), (1, 4), (2, 8), (3, 12)] {
        b.member_decorate(pc, m, Decoration::Offset, [lit(off)]);
    }
    let rta = b.type_runtime_array(f32t);
    b.decorate(rta, Decoration::ArrayStride, [lit(4)]);
    let sb = b.type_struct([rta]);
    b.decorate(sb, Decoration::Block, []);
    b.member_decorate(sb, 0, Decoration::Offset, [lit(0)]);
    let p_sb = b.type_pointer(None, StorageClass::StorageBuffer, sb);
    let p_sbf = b.type_pointer(None, StorageClass::StorageBuffer, f32t);
    let p_pc = b.type_pointer(None, StorageClass::PushConstant, pc);
    let p_pcu = b.type_pointer(None, StorageClass::PushConstant, u32t);
    let p_in = b.type_pointer(None, StorageClass::Input, v3u);
    let gid = global(&mut b, p_in, StorageClass::Input);
    b.decorate(gid, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::GlobalInvocationId)]);
    let src = global(&mut b, p_img, StorageClass::UniformConstant);
    b.decorate(src, Decoration::DescriptorSet, [lit(0)]);
    b.decorate(src, Decoration::Binding, [lit(0)]);
    b.decorate(src, Decoration::NonWritable, []);
    let dst = global(&mut b, p_img, StorageClass::UniformConstant);
    b.decorate(dst, Decoration::DescriptorSet, [lit(0)]);
    b.decorate(dst, Decoration::Binding, [lit(1)]);
    let expo = global(&mut b, p_sb, StorageClass::StorageBuffer);
    b.decorate(expo, Decoration::DescriptorSet, [lit(0)]);
    b.decorate(expo, Decoration::Binding, [lit(2)]);
    b.decorate(expo, Decoration::NonWritable, []);
    let src_s = global(&mut b, p_sampled, StorageClass::UniformConstant);
    b.decorate(src_s, Decoration::DescriptorSet, [lit(0)]);
    b.decorate(src_s, Decoration::Binding, [lit(3)]);
    let pcv = global(&mut b, p_pc, StorageClass::PushConstant);
    let (u0, u1, u2, u3) = (b.constant_bit32(u32t, 0), b.constant_bit32(u32t, 1), b.constant_bit32(u32t, 2), b.constant_bit32(u32t, 3));
    let (f0, fhalf) = (b.constant_bit32(f32t, 0f32.to_bits()), b.constant_bit32(f32t, 0.5f32.to_bits()));
    let fty = b.type_function(void, []);
    let f = b.begin_function(void, None, FunctionControl::NONE, fty)?;
    b.begin_block(None)?;
    let g = b.load(v3u, None, gid, None, [])?;
    let gx = b.composite_extract(u32t, None, g, [0])?;
    let gy = b.composite_extract(u32t, None, g, [1])?;
    let pcload = |b: &mut Builder, i: Word| -> Result<Word, rspirv::dr::Error> {
        let p = b.access_chain(p_pcu, None, pcv, [i])?;
        b.load(u32t, None, p, None, [])
    };
    let w = pcload(&mut b, u0)?;
    let h = pcload(&mut b, u1)?;
    let sw = pcload(&mut b, u2)?;
    let sh = pcload(&mut b, u3)?;
    let in_x = b.u_less_than(bool_, None, gx, w)?;
    let in_y = b.u_less_than(bool_, None, gy, h)?;
    let inside = b.logical_and(bool_, None, in_x, in_y)?;
    let (l_body, l_end) = (b.id(), b.id());
    b.selection_merge(l_end, SelectionControl::NONE)?;
    b.branch_conditional(inside, l_body, l_end, [])?;
    b.begin_block(Some(l_body))?;
    let x = b.bitcast(i32t, None, gx)?;
    let y = b.bitcast(i32t, None, gy)?;
    let at = b.composite_construct(v2i, None, [x, y])?;
    // (The same size: the pixel itself; a smaller one: sampled where the pixel's centre falls.)
    let same_w = b.i_equal(bool_, None, sw, w)?;
    let same_h = b.i_equal(bool_, None, sh, h)?;
    let same = b.logical_and(bool_, None, same_w, same_h)?;
    let (l_same, l_scaled, l_join) = (b.id(), b.id(), b.id());
    b.selection_merge(l_join, SelectionControl::NONE)?;
    b.branch_conditional(same, l_same, l_scaled, [])?;
    b.begin_block(Some(l_same))?;
    let si = b.load(img, None, src, None, [])?;
    let s_same = b.image_read(v4f, None, si, at, None, [])?;
    b.branch(l_join)?;
    b.begin_block(Some(l_scaled))?;
    let fx = b.convert_u_to_f(f32t, None, gx)?;
    let fy = b.convert_u_to_f(f32t, None, gy)?;
    let fw = b.convert_u_to_f(f32t, None, w)?;
    let fh = b.convert_u_to_f(f32t, None, h)?;
    let fx = b.f_add(f32t, None, fx, fhalf)?;
    let fy = b.f_add(f32t, None, fy, fhalf)?;
    let u = b.f_div(f32t, None, fx, fw)?;
    let v = b.f_div(f32t, None, fy, fh)?;
    let uv = b.composite_construct(v2f, None, [u, v])?;
    let ss = b.load(sampled, None, src_s, None, [])?;
    let s_scaled = b.image_sample_explicit_lod(v4f, None, ss, uv, ImageOperands::LOD, [Operand::IdRef(f0)])?;
    b.branch(l_join)?;
    b.begin_block(Some(l_join))?;
    let s = b.phi(v4f, None, [(s_same, l_same), (s_scaled, l_scaled)])?;
    let dimg = b.load(img, None, dst, None, [])?;
    let d = b.image_read(v4f, None, dimg, at, None, [])?;
    let p_e = b.access_chain(p_sbf, None, expo, [u0, u0])?;
    let e = b.load(f32t, None, p_e, None, [])?;
    let r = b.composite_extract(f32t, None, s, [0])?;
    let gg = b.composite_extract(f32t, None, s, [1])?;
    let bb = b.composite_extract(f32t, None, s, [2])?;
    let r = b.f_mul(f32t, None, r, e)?;
    let gg = b.f_mul(f32t, None, gg, e)?;
    let bb = b.f_mul(f32t, None, bb, e)?;
    let a = b.composite_extract(f32t, None, d, [3])?;
    let out = b.composite_construct(v4f, None, [r, gg, bb, a])?;
    b.image_write(dimg, at, out, None, [])?;
    b.branch(l_end)?;
    b.begin_block(Some(l_end))?;
    b.ret()?;
    b.end_function()?;
    b.entry_point(ExecutionModel::GLCompute, f, "main", [gid]);
    b.execution_mode(f, ExecutionMode::LocalSize, [RGB_MERGE_LOCAL, RGB_MERGE_LOCAL, 1]);
    Ok(finish(b))
}

/// The upscalers' output made ready for the title's composite at the output's size
/// (`gpu::upcomp`): in place in the upscaler's image (binding 0, RGBA16F storage, the output's
/// size), the colour times the exposure the TAA applies to its input (the first float of binding
/// 2, a storage buffer) and the alpha of the TAA output's pixel under it (binding 1, RGBA16F
/// storage, the render size: the TAA packs per-pixel data there that the composite reads). Push
/// constants: the output's width and height, the render size's width and height.
pub fn rgb_merge_up() -> Vec<u32> {
    build_rgb_merge_up().expect("rgb merge-up kernel")
}

fn build_rgb_merge_up() -> Result<Vec<u32>, rspirv::dr::Error> {
    use rspirv::spirv::{Dim, ImageFormat};
    let lit = Operand::LiteralBit32;
    let mut b = Builder::new();
    b.set_version(1, 3);
    b.capability(Capability::Shader);
    b.memory_model(spirv::AddressingModel::Logical, spirv::MemoryModel::GLSL450);
    let void = b.type_void();
    let bool_ = b.type_bool();
    let u32t = b.type_int(32, 0);
    let i32t = b.type_int(32, 1);
    let f32t = b.type_float(32, None);
    let v3u = b.type_vector(u32t, 3);
    let v2i = b.type_vector(i32t, 2);
    let v4f = b.type_vector(f32t, 4);
    let img = b.type_image(f32t, Dim::Dim2D, 0, 0, 0, 2, ImageFormat::Rgba16f, None);
    let p_img = b.type_pointer(None, StorageClass::UniformConstant, img);
    let pc = b.type_struct([u32t, u32t, u32t, u32t]);
    b.decorate(pc, Decoration::Block, []);
    for (m, off) in [(0, 0), (1, 4), (2, 8), (3, 12)] {
        b.member_decorate(pc, m, Decoration::Offset, [lit(off)]);
    }
    let rta = b.type_runtime_array(f32t);
    b.decorate(rta, Decoration::ArrayStride, [lit(4)]);
    let sb = b.type_struct([rta]);
    b.decorate(sb, Decoration::Block, []);
    b.member_decorate(sb, 0, Decoration::Offset, [lit(0)]);
    let p_sb = b.type_pointer(None, StorageClass::StorageBuffer, sb);
    let p_sbf = b.type_pointer(None, StorageClass::StorageBuffer, f32t);
    let p_pc = b.type_pointer(None, StorageClass::PushConstant, pc);
    let p_pcu = b.type_pointer(None, StorageClass::PushConstant, u32t);
    let p_in = b.type_pointer(None, StorageClass::Input, v3u);
    let gid = global(&mut b, p_in, StorageClass::Input);
    b.decorate(gid, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::GlobalInvocationId)]);
    let io = global(&mut b, p_img, StorageClass::UniformConstant);
    b.decorate(io, Decoration::DescriptorSet, [lit(0)]);
    b.decorate(io, Decoration::Binding, [lit(0)]);
    let taa = global(&mut b, p_img, StorageClass::UniformConstant);
    b.decorate(taa, Decoration::DescriptorSet, [lit(0)]);
    b.decorate(taa, Decoration::Binding, [lit(1)]);
    b.decorate(taa, Decoration::NonWritable, []);
    let expo = global(&mut b, p_sb, StorageClass::StorageBuffer);
    b.decorate(expo, Decoration::DescriptorSet, [lit(0)]);
    b.decorate(expo, Decoration::Binding, [lit(2)]);
    b.decorate(expo, Decoration::NonWritable, []);
    let pcv = global(&mut b, p_pc, StorageClass::PushConstant);
    let (u0, u1, u2, u3) = (b.constant_bit32(u32t, 0), b.constant_bit32(u32t, 1), b.constant_bit32(u32t, 2), b.constant_bit32(u32t, 3));
    let fty = b.type_function(void, []);
    let f = b.begin_function(void, None, FunctionControl::NONE, fty)?;
    b.begin_block(None)?;
    let g = b.load(v3u, None, gid, None, [])?;
    let gx = b.composite_extract(u32t, None, g, [0])?;
    let gy = b.composite_extract(u32t, None, g, [1])?;
    let pcload = |b: &mut Builder, i: Word| -> Result<Word, rspirv::dr::Error> {
        let p = b.access_chain(p_pcu, None, pcv, [i])?;
        b.load(u32t, None, p, None, [])
    };
    let ow = pcload(&mut b, u0)?;
    let oh = pcload(&mut b, u1)?;
    let rw = pcload(&mut b, u2)?;
    let rh = pcload(&mut b, u3)?;
    let in_x = b.u_less_than(bool_, None, gx, ow)?;
    let in_y = b.u_less_than(bool_, None, gy, oh)?;
    let inside = b.logical_and(bool_, None, in_x, in_y)?;
    let (l_body, l_end) = (b.id(), b.id());
    b.selection_merge(l_end, SelectionControl::NONE)?;
    b.branch_conditional(inside, l_body, l_end, [])?;
    b.begin_block(Some(l_body))?;
    let x = b.bitcast(i32t, None, gx)?;
    let y = b.bitcast(i32t, None, gy)?;
    let at = b.composite_construct(v2i, None, [x, y])?;
    // The render-size pixel whose area holds this one's centre: ((2x + 1) * rw) / (2 * ow).
    let two = b.constant_bit32(u32t, 2);
    let x2 = b.i_mul(u32t, None, gx, two)?;
    let x2 = b.i_add(u32t, None, x2, u1)?;
    let xn = b.i_mul(u32t, None, x2, rw)?;
    let ow2 = b.i_mul(u32t, None, ow, two)?;
    let xr = b.u_div(u32t, None, xn, ow2)?;
    let y2 = b.i_mul(u32t, None, gy, two)?;
    let y2 = b.i_add(u32t, None, y2, u1)?;
    let yn = b.i_mul(u32t, None, y2, rh)?;
    let oh2 = b.i_mul(u32t, None, oh, two)?;
    let yr = b.u_div(u32t, None, yn, oh2)?;
    let xr = b.bitcast(i32t, None, xr)?;
    let yr = b.bitcast(i32t, None, yr)?;
    let at_r = b.composite_construct(v2i, None, [xr, yr])?;
    let iimg = b.load(img, None, io, None, [])?;
    let c = b.image_read(v4f, None, iimg, at, None, [])?;
    let timg = b.load(img, None, taa, None, [])?;
    let t = b.image_read(v4f, None, timg, at_r, None, [])?;
    let p_e = b.access_chain(p_sbf, None, expo, [u0, u0])?;
    let e = b.load(f32t, None, p_e, None, [])?;
    let r = b.composite_extract(f32t, None, c, [0])?;
    let gg = b.composite_extract(f32t, None, c, [1])?;
    let bb = b.composite_extract(f32t, None, c, [2])?;
    let r = b.f_mul(f32t, None, r, e)?;
    let gg = b.f_mul(f32t, None, gg, e)?;
    let bb = b.f_mul(f32t, None, bb, e)?;
    let a = b.composite_extract(f32t, None, t, [3])?;
    let out = b.composite_construct(v4f, None, [r, gg, bb, a])?;
    b.image_write(iimg, at, out, None, [])?;
    b.branch(l_end)?;
    b.begin_block(Some(l_end))?;
    b.ret()?;
    b.end_function()?;
    b.entry_point(ExecutionModel::GLCompute, f, "main", [gid]);
    b.execution_mode(f, ExecutionMode::LocalSize, [RGB_MERGE_LOCAL, RGB_MERGE_LOCAL, 1]);
    Ok(finish(b))
}

/// The game's exposure for the upscalers (`gpu::upmerge::exposure`): the first float of binding 0
/// (a storage buffer: the TAA's constant buffer) written to the one texel of binding 1 (a 1x1
/// R32F storage image). One invocation.
pub fn exposure_copy() -> Vec<u32> {
    build_exposure_copy().expect("exposure copy kernel")
}

fn build_exposure_copy() -> Result<Vec<u32>, rspirv::dr::Error> {
    use rspirv::spirv::{Dim, ImageFormat};
    let lit = Operand::LiteralBit32;
    let mut b = Builder::new();
    b.set_version(1, 3);
    b.capability(Capability::Shader);
    b.memory_model(spirv::AddressingModel::Logical, spirv::MemoryModel::GLSL450);
    let void = b.type_void();
    let u32t = b.type_int(32, 0);
    let i32t = b.type_int(32, 1);
    let f32t = b.type_float(32, None);
    let v2i = b.type_vector(i32t, 2);
    let v4f = b.type_vector(f32t, 4);
    let img = b.type_image(f32t, Dim::Dim2D, 0, 0, 0, 2, ImageFormat::R32f, None);
    let p_img = b.type_pointer(None, StorageClass::UniformConstant, img);
    let rta = b.type_runtime_array(f32t);
    b.decorate(rta, Decoration::ArrayStride, [lit(4)]);
    let sb = b.type_struct([rta]);
    b.decorate(sb, Decoration::Block, []);
    b.member_decorate(sb, 0, Decoration::Offset, [lit(0)]);
    let p_sb = b.type_pointer(None, StorageClass::StorageBuffer, sb);
    let p_sbf = b.type_pointer(None, StorageClass::StorageBuffer, f32t);
    let expo = global(&mut b, p_sb, StorageClass::StorageBuffer);
    b.decorate(expo, Decoration::DescriptorSet, [lit(0)]);
    b.decorate(expo, Decoration::Binding, [lit(0)]);
    b.decorate(expo, Decoration::NonWritable, []);
    let io = global(&mut b, p_img, StorageClass::UniformConstant);
    b.decorate(io, Decoration::DescriptorSet, [lit(0)]);
    b.decorate(io, Decoration::Binding, [lit(1)]);
    b.decorate(io, Decoration::NonReadable, []);
    let u0 = b.constant_bit32(u32t, 0);
    let i0 = b.constant_bit32(i32t, 0);
    let zero = b.constant_bit32(f32t, 0);
    let fty = b.type_function(void, []);
    let f = b.begin_function(void, None, FunctionControl::NONE, fty)?;
    b.begin_block(None)?;
    let p_e = b.access_chain(p_sbf, None, expo, [u0, u0])?;
    let e = b.load(f32t, None, p_e, None, [])?;
    let iimg = b.load(img, None, io, None, [])?;
    let at = b.composite_construct(v2i, None, [i0, i0])?;
    let out = b.composite_construct(v4f, None, [e, zero, zero, zero])?;
    b.image_write(iimg, at, out, None, [])?;
    b.ret()?;
    b.end_function()?;
    b.entry_point(ExecutionModel::GLCompute, f, "main", []);
    b.execution_mode(f, ExecutionMode::LocalSize, [1, 1, 1]);
    Ok(finish(b))
}

/// Push-constant bytes of `upscale_mask` (w, h: u32; gain, cap: f32).
pub const UPSCALE_MASK_PC_BYTES: u32 = 16;

/// The upscalers' particle / transparency hint (`gpu::upmerge::record_mask`): from the title's
/// TAA mask (binding 0, a sampled RGBA8 image read with OpImageFetch: R = sparks, B = particle
/// coverage) an R8 image (binding 1, a storage image of unknown format, write only) of
/// `min(cap, max(B, R) * gain)`. Push constants {w, h, gain, cap}; 8x8 groups; inside the image only.
pub fn upscale_mask() -> Vec<u32> {
    build_upscale_mask().expect("upscale mask kernel")
}

fn build_upscale_mask() -> Result<Vec<u32>, rspirv::dr::Error> {
    use rspirv::spirv::{Dim, GlslStd450Op as G, ImageFormat, ImageOperands};
    let lit = Operand::LiteralBit32;
    let mut b = Builder::new();
    b.set_version(1, 3);
    b.capability(Capability::Shader);
    b.capability(Capability::StorageImageWriteWithoutFormat);
    let glsl = b.ext_inst_import("GLSL.std.450");
    b.memory_model(spirv::AddressingModel::Logical, spirv::MemoryModel::GLSL450);
    let void = b.type_void();
    let bool_ = b.type_bool();
    let u32t = b.type_int(32, 0);
    let i32t = b.type_int(32, 1);
    let f32t = b.type_float(32, None);
    let v3u = b.type_vector(u32t, 3);
    let v2i = b.type_vector(i32t, 2);
    let v4f = b.type_vector(f32t, 4);
    let simg = b.type_image(f32t, Dim::Dim2D, 0, 0, 0, 1, ImageFormat::Unknown, None);
    let p_simg = b.type_pointer(None, StorageClass::UniformConstant, simg);
    let dimg_t = b.type_image(f32t, Dim::Dim2D, 0, 0, 0, 2, ImageFormat::Unknown, None);
    let p_dimg = b.type_pointer(None, StorageClass::UniformConstant, dimg_t);
    let pc = b.type_struct([u32t, u32t, f32t, f32t]);
    b.decorate(pc, Decoration::Block, []);
    for (m, off) in [(0, 0), (1, 4), (2, 8), (3, 12)] {
        b.member_decorate(pc, m, Decoration::Offset, [lit(off)]);
    }
    let p_pc = b.type_pointer(None, StorageClass::PushConstant, pc);
    let p_pcu = b.type_pointer(None, StorageClass::PushConstant, u32t);
    let p_pcf = b.type_pointer(None, StorageClass::PushConstant, f32t);
    let p_in = b.type_pointer(None, StorageClass::Input, v3u);
    let gid = global(&mut b, p_in, StorageClass::Input);
    b.decorate(gid, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::GlobalInvocationId)]);
    let src = global(&mut b, p_simg, StorageClass::UniformConstant);
    b.decorate(src, Decoration::DescriptorSet, [lit(0)]);
    b.decorate(src, Decoration::Binding, [lit(0)]);
    let dst = global(&mut b, p_dimg, StorageClass::UniformConstant);
    b.decorate(dst, Decoration::DescriptorSet, [lit(0)]);
    b.decorate(dst, Decoration::Binding, [lit(1)]);
    b.decorate(dst, Decoration::NonReadable, []);
    let pcv = global(&mut b, p_pc, StorageClass::PushConstant);
    let (u0, u1, u2, u3) = (b.constant_bit32(u32t, 0), b.constant_bit32(u32t, 1), b.constant_bit32(u32t, 2), b.constant_bit32(u32t, 3));
    let f0 = b.constant_bit32(f32t, 0f32.to_bits());
    let i0 = b.constant_bit32(i32t, 0);
    let fty = b.type_function(void, []);
    let f = b.begin_function(void, None, FunctionControl::NONE, fty)?;
    b.begin_block(None)?;
    let g = b.load(v3u, None, gid, None, [])?;
    let gx = b.composite_extract(u32t, None, g, [0])?;
    let gy = b.composite_extract(u32t, None, g, [1])?;
    let p_w = b.access_chain(p_pcu, None, pcv, [u0])?;
    let w = b.load(u32t, None, p_w, None, [])?;
    let p_h = b.access_chain(p_pcu, None, pcv, [u1])?;
    let h = b.load(u32t, None, p_h, None, [])?;
    let p_g = b.access_chain(p_pcf, None, pcv, [u2])?;
    let gain = b.load(f32t, None, p_g, None, [])?;
    let p_c = b.access_chain(p_pcf, None, pcv, [u3])?;
    let cap = b.load(f32t, None, p_c, None, [])?;
    let in_x = b.u_less_than(bool_, None, gx, w)?;
    let in_y = b.u_less_than(bool_, None, gy, h)?;
    let inside = b.logical_and(bool_, None, in_x, in_y)?;
    let (l_body, l_end) = (b.id(), b.id());
    b.selection_merge(l_end, SelectionControl::NONE)?;
    b.branch_conditional(inside, l_body, l_end, [])?;
    b.begin_block(Some(l_body))?;
    let x = b.bitcast(i32t, None, gx)?;
    let y = b.bitcast(i32t, None, gy)?;
    let at = b.composite_construct(v2i, None, [x, y])?;
    let si = b.load(simg, None, src, None, [])?;
    // (Lod 0 named, as the translator's fetches do: some compilers want it.)
    let t = b.image_fetch(v4f, None, si, at, Some(ImageOperands::LOD), [Operand::IdRef(i0)])?;
    let r = b.composite_extract(f32t, None, t, [0])?;
    let bl = b.composite_extract(f32t, None, t, [2])?;
    let m = b.ext_inst(f32t, None, glsl, G::FMax as u32, [Operand::IdRef(bl), Operand::IdRef(r)])?;
    let m = b.f_mul(f32t, None, m, gain)?;
    let m = b.ext_inst(f32t, None, glsl, G::FMin as u32, [Operand::IdRef(m), Operand::IdRef(cap)])?;
    let out = b.composite_construct(v4f, None, [m, f0, f0, f0])?;
    let di = b.load(dimg_t, None, dst, None, [])?;
    b.image_write(di, at, out, None, [])?;
    b.branch(l_end)?;
    b.begin_block(Some(l_end))?;
    b.ret()?;
    b.end_function()?;
    b.entry_point(ExecutionModel::GLCompute, f, "main", [gid]);
    b.execution_mode(f, ExecutionMode::LocalSize, [RGB_MERGE_LOCAL, RGB_MERGE_LOCAL, 1]);
    Ok(finish(b))
}

pub fn sharpen() -> Vec<u32> {
    build_sharpen().expect("sharpen kernel")
}

fn build_sharpen() -> Result<Vec<u32>, rspirv::dr::Error> {
    use rspirv::spirv::{Dim, GlslStd450Op as G, ImageFormat};
    let lit = Operand::LiteralBit32;
    let mut b = Builder::new();
    b.set_version(1, 3);
    b.capability(Capability::Shader);
    let glsl = b.ext_inst_import("GLSL.std.450");
    b.memory_model(spirv::AddressingModel::Logical, spirv::MemoryModel::GLSL450);
    let void = b.type_void();
    let bool_ = b.type_bool();
    let u32t = b.type_int(32, 0);
    let i32t = b.type_int(32, 1);
    let f32t = b.type_float(32, None);
    let v3u = b.type_vector(u32t, 3);
    let v2i = b.type_vector(i32t, 2);
    let v4f = b.type_vector(f32t, 4);
    let img = b.type_image(f32t, Dim::Dim2D, 0, 0, 0, 2, ImageFormat::Rgba16f, None);
    let p_img = b.type_pointer(None, StorageClass::UniformConstant, img);
    let pc = b.type_struct([u32t, u32t, f32t]);
    b.decorate(pc, Decoration::Block, []);
    b.member_decorate(pc, 0, Decoration::Offset, [lit(0)]);
    b.member_decorate(pc, 1, Decoration::Offset, [lit(4)]);
    b.member_decorate(pc, 2, Decoration::Offset, [lit(8)]);
    let p_pc = b.type_pointer(None, StorageClass::PushConstant, pc);
    let p_pcu = b.type_pointer(None, StorageClass::PushConstant, u32t);
    let p_pcf = b.type_pointer(None, StorageClass::PushConstant, f32t);
    let p_in = b.type_pointer(None, StorageClass::Input, v3u);
    let gid = global(&mut b, p_in, StorageClass::Input);
    b.decorate(gid, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::GlobalInvocationId)]);
    let src = global(&mut b, p_img, StorageClass::UniformConstant);
    b.decorate(src, Decoration::DescriptorSet, [lit(0)]);
    b.decorate(src, Decoration::Binding, [lit(0)]);
    b.decorate(src, Decoration::NonWritable, []);
    let dst = global(&mut b, p_img, StorageClass::UniformConstant);
    b.decorate(dst, Decoration::DescriptorSet, [lit(0)]);
    b.decorate(dst, Decoration::Binding, [lit(1)]);
    b.decorate(dst, Decoration::NonReadable, []);
    let pcv = global(&mut b, p_pc, StorageClass::PushConstant);
    let (u0, u1, u2) = (b.constant_bit32(u32t, 0), b.constant_bit32(u32t, 1), b.constant_bit32(u32t, 2));
    let (i0, i1) = (b.constant_bit32(i32t, 0), b.constant_bit32(i32t, 1));
    let f_quarter = b.constant_bit32(f32t, 0.25f32.to_bits());
    let f_one = b.constant_bit32(f32t, 1.0f32.to_bits());
    let fty = b.type_function(void, []);
    let f = b.begin_function(void, None, FunctionControl::NONE, fty)?;
    b.begin_block(None)?;
    let g = b.load(v3u, None, gid, None, [])?;
    let gx = b.composite_extract(u32t, None, g, [0])?;
    let gy = b.composite_extract(u32t, None, g, [1])?;
    let p_w = b.access_chain(p_pcu, None, pcv, [u0])?;
    let w = b.load(u32t, None, p_w, None, [])?;
    let p_h = b.access_chain(p_pcu, None, pcv, [u1])?;
    let h = b.load(u32t, None, p_h, None, [])?;
    let p_k = b.access_chain(p_pcf, None, pcv, [u2])?;
    let k = b.load(f32t, None, p_k, None, [])?;
    let in_x = b.u_less_than(bool_, None, gx, w)?;
    let in_y = b.u_less_than(bool_, None, gy, h)?;
    let inside = b.logical_and(bool_, None, in_x, in_y)?;
    let (l_body, l_end) = (b.id(), b.id());
    b.selection_merge(l_end, SelectionControl::NONE)?;
    b.branch_conditional(inside, l_body, l_end, [])?;
    b.begin_block(Some(l_body))?;
    let x = b.bitcast(i32t, None, gx)?;
    let y = b.bitcast(i32t, None, gy)?;
    let wi = b.bitcast(i32t, None, w)?;
    let hi = b.bitcast(i32t, None, h)?;
    let xmax = b.i_sub(i32t, None, wi, i1)?;
    let ymax = b.i_sub(i32t, None, hi, i1)?;
    let xm = b.i_sub(i32t, None, x, i1)?;
    let xm = b.ext_inst(i32t, None, glsl, G::SMax as u32, [Operand::IdRef(xm), Operand::IdRef(i0)])?;
    let xp = b.i_add(i32t, None, x, i1)?;
    let xp = b.ext_inst(i32t, None, glsl, G::SMin as u32, [Operand::IdRef(xp), Operand::IdRef(xmax)])?;
    let ym = b.i_sub(i32t, None, y, i1)?;
    let ym = b.ext_inst(i32t, None, glsl, G::SMax as u32, [Operand::IdRef(ym), Operand::IdRef(i0)])?;
    let yp = b.i_add(i32t, None, y, i1)?;
    let yp = b.ext_inst(i32t, None, glsl, G::SMin as u32, [Operand::IdRef(yp), Operand::IdRef(ymax)])?;
    let simg = b.load(img, None, src, None, [])?;
    let mut fetch = |b: &mut Builder, px: Word, py: Word| -> Result<Word, rspirv::dr::Error> {
        let at = b.composite_construct(v2i, None, [px, py])?;
        b.image_read(v4f, None, simg, at, None, [])
    };
    let c = fetch(&mut b, x, y)?;
    let n = fetch(&mut b, x, ym)?;
    let s = fetch(&mut b, x, yp)?;
    let e = fetch(&mut b, xp, y)?;
    let wv = fetch(&mut b, xm, y)?;
    let nw = fetch(&mut b, xm, ym)?;
    let ne = fetch(&mut b, xp, ym)?;
    let sw = fetch(&mut b, xm, yp)?;
    let se = fetch(&mut b, xp, yp)?;
    let mut lo = c;
    let mut hi4 = c;
    for v in [n, s, e, wv, nw, ne, sw, se] {
        lo = b.ext_inst(v4f, None, glsl, G::FMin as u32, [Operand::IdRef(lo), Operand::IdRef(v)])?;
        hi4 = b.ext_inst(v4f, None, glsl, G::FMax as u32, [Operand::IdRef(hi4), Operand::IdRef(v)])?;
    }
    let sum = b.f_add(v4f, None, n, s)?;
    let sum = b.f_add(v4f, None, sum, e)?;
    let sum = b.f_add(v4f, None, sum, wv)?;
    let quarter = b.composite_construct(v4f, None, [f_quarter, f_quarter, f_quarter, f_quarter])?;
    let mean = b.f_mul(v4f, None, sum, quarter)?;
    let detail = b.f_sub(v4f, None, c, mean)?;
    let kv = b.composite_construct(v4f, None, [k, k, k, k])?;
    let add = b.f_mul(v4f, None, detail, kv)?;
    let out = b.f_add(v4f, None, c, add)?;
    let out = b.ext_inst(v4f, None, glsl, G::FClamp as u32, [Operand::IdRef(out), Operand::IdRef(lo), Operand::IdRef(hi4)])?;
    let r = b.composite_extract(f32t, None, out, [0])?;
    let gg = b.composite_extract(f32t, None, out, [1])?;
    let bb = b.composite_extract(f32t, None, out, [2])?;
    let out = b.composite_construct(v4f, None, [r, gg, bb, f_one])?;
    let at = b.composite_construct(v2i, None, [x, y])?;
    let dimg = b.load(img, None, dst, None, [])?;
    b.image_write(dimg, at, out, None, [])?;
    b.branch(l_end)?;
    b.begin_block(Some(l_end))?;
    b.ret()?;
    b.end_function()?;
    b.entry_point(ExecutionModel::GLCompute, f, "main", [gid]);
    b.execution_mode(f, ExecutionMode::LocalSize, [SHARPEN_LOCAL, SHARPEN_LOCAL, 1]);
    Ok(finish(b))
}


/// Workgroup size (each axis) of `display_output`. (A `static`: a `const` line of this file is part of the translator source hash.)
pub static DISPLAY_OUTPUT_LOCAL: u32 = 8;
/// `display_output` flags (push constant dword 2). (`static`s: see `DISPLAY_OUTPUT_LOCAL`.)
pub static DISPLAY_OUTPUT_ENCODE_SRGB: u32 = 1;
pub static DISPLAY_OUTPUT_SWAP_RB: u32 = 2;

/// The live present's output pass (`vk::output`): binding 0 is the frame, an `Rgba16f` storage image, read and written in place (each
/// invocation owns its pixel). Push constants `{width, height, flags}`. With `DISPLAY_OUTPUT_SWAP_RB` the red and blue channels
/// trade places (a B-first float display word, whose image is the R-first format); with `DISPLAY_OUTPUT_ENCODE_SRGB` the red, green
/// and blue channels are clamped to [0, 1] (NaN is 0) and encoded with the sRGB transfer function (IEC 61966-2-1: `12.92 l` up to
/// `0.0031308`, else `1.055 l^(1/2.4) - 0.055`); alpha is left as it is. The swap is made before the encode, and neither is made
/// when its flag is clear.
pub fn display_output() -> Vec<u32> {
    build_display_output().expect("display output kernel")
}

fn build_display_output() -> Result<Vec<u32>, rspirv::dr::Error> {
    use rspirv::spirv::{Dim, GlslStd450Op as G, ImageFormat};
    let lit = Operand::LiteralBit32;
    let mut b = Builder::new();
    b.set_version(1, 3);
    b.capability(Capability::Shader);
    let glsl = b.ext_inst_import("GLSL.std.450");
    b.memory_model(spirv::AddressingModel::Logical, spirv::MemoryModel::GLSL450);
    let void = b.type_void();
    let bool_ = b.type_bool();
    let u32t = b.type_int(32, 0);
    let i32t = b.type_int(32, 1);
    let f32t = b.type_float(32, None);
    let v3u = b.type_vector(u32t, 3);
    let v2i = b.type_vector(i32t, 2);
    let v4f = b.type_vector(f32t, 4);
    let img = b.type_image(f32t, Dim::Dim2D, 0, 0, 0, 2, ImageFormat::Rgba16f, None);
    let p_img = b.type_pointer(None, StorageClass::UniformConstant, img);
    let pc = b.type_struct([u32t, u32t, u32t]);
    b.decorate(pc, Decoration::Block, []);
    for i in 0..3u32 {
        b.member_decorate(pc, i, Decoration::Offset, [lit(4 * i)]);
    }
    let p_pc = b.type_pointer(None, StorageClass::PushConstant, pc);
    let p_pcu = b.type_pointer(None, StorageClass::PushConstant, u32t);
    let p_in = b.type_pointer(None, StorageClass::Input, v3u);
    let gid = global(&mut b, p_in, StorageClass::Input);
    b.decorate(gid, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::GlobalInvocationId)]);
    let frame = global(&mut b, p_img, StorageClass::UniformConstant);
    b.decorate(frame, Decoration::DescriptorSet, [lit(0)]);
    b.decorate(frame, Decoration::Binding, [lit(0)]);
    let pcv = global(&mut b, p_pc, StorageClass::PushConstant);
    let (u0, u1, u2) = (b.constant_bit32(u32t, 0), b.constant_bit32(u32t, 1), b.constant_bit32(u32t, 2));
    let (u_encode, u_swap) = (u1, u2);
    let f0 = b.constant_bit32(f32t, 0.0f32.to_bits());
    let f1 = b.constant_bit32(f32t, 1.0f32.to_bits());
    let f_knee = b.constant_bit32(f32t, 0.003_130_8f32.to_bits());
    let f_lin = b.constant_bit32(f32t, 12.92f32.to_bits());
    let f_a = b.constant_bit32(f32t, 1.055f32.to_bits());
    let f_off = b.constant_bit32(f32t, 0.055f32.to_bits());
    let f_inv = b.constant_bit32(f32t, (1.0f32 / 2.4).to_bits());
    let fty = b.type_function(void, []);
    let f = b.begin_function(void, None, FunctionControl::NONE, fty)?;
    b.begin_block(None)?;
    let g = b.load(v3u, None, gid, None, [])?;
    let gx = b.composite_extract(u32t, None, g, [0])?;
    let gy = b.composite_extract(u32t, None, g, [1])?;
    let p_w = b.access_chain(p_pcu, None, pcv, [u0])?;
    let w = b.load(u32t, None, p_w, None, [])?;
    let p_h = b.access_chain(p_pcu, None, pcv, [u1])?;
    let h = b.load(u32t, None, p_h, None, [])?;
    let p_f = b.access_chain(p_pcu, None, pcv, [u2])?;
    let flags = b.load(u32t, None, p_f, None, [])?;
    let in_x = b.u_less_than(bool_, None, gx, w)?;
    let in_y = b.u_less_than(bool_, None, gy, h)?;
    let inside = b.logical_and(bool_, None, in_x, in_y)?;
    let (l_body, l_end) = (b.id(), b.id());
    b.selection_merge(l_end, SelectionControl::NONE)?;
    b.branch_conditional(inside, l_body, l_end, [])?;
    b.begin_block(Some(l_body))?;
    let x = b.bitcast(i32t, None, gx)?;
    let y = b.bitcast(i32t, None, gy)?;
    let at = b.composite_construct(v2i, None, [x, y])?;
    let si = b.load(img, None, frame, None, [])?;
    let t = b.image_read(v4f, None, si, at, None, [])?;
    let r = b.composite_extract(f32t, None, t, [0])?;
    let gr = b.composite_extract(f32t, None, t, [1])?;
    let bl = b.composite_extract(f32t, None, t, [2])?;
    let a = b.composite_extract(f32t, None, t, [3])?;
    // The swap, made before the encode.
    let swap_bits = b.bitwise_and(u32t, None, flags, u_swap)?;
    let swap = b.i_not_equal(bool_, None, swap_bits, u0)?;
    let r2 = b.select(f32t, None, swap, bl, r)?;
    let b2 = b.select(f32t, None, swap, r, bl)?;
    let enc_bits = b.bitwise_and(u32t, None, flags, u_encode)?;
    let encode = b.i_not_equal(bool_, None, enc_bits, u0)?;
    let mut out = [r2, gr, b2];
    for c in out.iter_mut() {
        // NaN is 0, then clamped to [0, 1]; the encode is `12.92 l` at or below the knee, else `1.055 l^(1/2.4) - 0.055`.
        let nan = b.is_nan(bool_, None, *c)?;
        let v = b.select(f32t, None, nan, f0, *c)?;
        let v = b.ext_inst(f32t, None, glsl, G::FClamp as u32, [Operand::IdRef(v), Operand::IdRef(f0), Operand::IdRef(f1)])?;
        let low = b.f_mul(f32t, None, v, f_lin)?;
        let pw = b.ext_inst(f32t, None, glsl, G::Pow as u32, [Operand::IdRef(v), Operand::IdRef(f_inv)])?;
        let hi = b.f_mul(f32t, None, pw, f_a)?;
        let hi = b.f_sub(f32t, None, hi, f_off)?;
        let at_knee = b.f_ord_less_than_equal(bool_, None, v, f_knee)?;
        let enc = b.select(f32t, None, at_knee, low, hi)?;
        *c = b.select(f32t, None, encode, enc, *c)?;
    }
    let res = b.composite_construct(v4f, None, [out[0], out[1], out[2], a])?;
    let di = b.load(img, None, frame, None, [])?;
    b.image_write(di, at, res, None, [])?;
    b.branch(l_end)?;
    b.begin_block(Some(l_end))?;
    b.ret()?;
    b.end_function()?;
    b.entry_point(ExecutionModel::GLCompute, f, "main", [gid]);
    b.execution_mode(f, ExecutionMode::LocalSize, [DISPLAY_OUTPUT_LOCAL, DISPLAY_OUTPUT_LOCAL, 1]);
    Ok(finish(b))
}


// ---------------------------------------------------------------------------------------------
// desc_resolve: the GPU descriptor resolver (GPU-data plan, step 7)
// ---------------------------------------------------------------------------------------------

/// Invocations per workgroup of `desc_resolve`.
pub const RESOLVE_LOCAL_SIZE: u32 = 64;
/// Dwords of one job record: a header of [`RESOLVE_WORDS_AT`] dwords, then up to 8 word records of [`RESOLVE_WORD_DWORDS`].
pub const RESOLVE_JOB_DWORDS: u32 = 80;
pub const RESOLVE_WORDS_AT: u32 = 16;
/// Dwords of a batch's header (see [`RESOLVE_PC_DWORDS`]).
/// (A `static`: a constant line of this file would be part of the translator source hash, which the stored translations are keyed by;
/// the resolver kernel is not a stored translation.)
pub static RESOLVE_HEADER_DWORDS: u32 = 4;
pub const RESOLVE_WORD_DWORDS: u32 = 8;
/// The most chain ops a word record holds.
pub const RESOLVE_MAX_OPS: usize = 5;
/// Push constant dwords: `{batch header (low, high), unused, ring (low, high), unused, unused, runs (low, high), run count,
/// keys (low, high), key entries, flags}`; bit 0 of the flags: write USE entries. The batch header is [`RESOLVE_HEADER_DWORDS`]
/// dwords `{groups, 1, 1, job count}` (the dispatch's indirect arguments and the count), then the job records.
pub const RESOLVE_PC_DWORDS: u32 = 14;
/// Dwords of one run record `{guest start (low, high), guest end (low, high), device address (low, high), pad, pad}`.
pub const RESOLVE_RUN_DWORDS: u32 = 8;
/// Dwords of one key table entry (`bindless.rs`): `[0..8)` the key words, `[8]` tag, `[9]` index, `[10]` dim, `[11]` class,
/// `[12]` binding, `[13]` layout_ok, `[14]` independent sampled pair proof.
pub const RESOLVE_KEY_DWORDS: u32 = 16;
/// The tag's live bit (the low bits are the key's purpose).
pub const RESOLVE_KEY_LIVE: u32 = 1 << 31;
/// Job kinds (dword 0 of a job record).
pub const JOB_BUFFER: u32 = 0;
pub const JOB_IMAGE: u32 = 1;
pub const JOB_SAMPLER: u32 = 2;
pub const JOB_LOAD: u32 = 3;
/// Positive result written by a guarded resolver job. Zero is unwritten.
pub static RESOLVE_LOOKUP_SUCCESS: u32 = u32::MAX;
// These pairs are unused in the corresponding native job layouts. The
// replay table probe uses 14:15 for a different purpose in its own pipeline.
static RESOLVE_BINDING_OUTCOME: usize = 14;
static RESOLVE_ARGUMENT_OUTCOME: usize = 78;

/// Attach one aligned, reserved device dword to an encoded native job.
/// Submit the job through `desc_resolve_guarded` and keep the address alive
/// until completion. Arguments use a different pair of unused job words.
pub fn set_resolve_lookup_outcome(job: &mut [u32], address: u64) -> Result<(), &'static str> {
    if job.len() != RESOLVE_JOB_DWORDS as usize || address == 0 || address % 4 != 0 {
        return Err("lookup_invalid_job");
    }
    let field = match job[0] {
        JOB_BUFFER | JOB_IMAGE | JOB_SAMPLER | JOB_LOAD => RESOLVE_BINDING_OUTCOME,
        kind if kind == JOB_ARGS => RESOLVE_ARGUMENT_OUTCOME,
        _ => return Err("lookup_invalid_job"),
    };
    if job[field] != 0 || job[field + 1] != 0 {
        return Err("lookup_outcome_already_encoded");
    }
    job[field] = address as u32;
    job[field + 1] = (address >> 32) as u32;
    Ok(())
}

/// Job flag (dword 8 of an image job): the job fills one entry of an image table. (A `static`: see `RESOLVE_HEADER_DWORDS`.)
pub static JOB_FLAG_TABLE_ENTRY: u32 = 2;
/// Job flag: the entry is of a table of no one class (`translate::TABLE_CLASS_SHIFT`): the view found need only be of the dimension
/// the job's `out2` names (any array of it), and the written word is its index with its class above the class shift.
pub static JOB_FLAG_TABLE_CLASSED: u32 = 4;
/// Job flag (a sampler job): the job's `out2` is the component mapping word of the sampler key (`bindless::Key::ssharp`); an S# whose
/// border colour type is opaque black is looked up under it. (A `static`: see `RESOLVE_HEADER_DWORDS`.)
pub static JOB_FLAG_BORDER_MAP: u32 = 8;
/// Job flag (a sampler job): the view is an integer format, so the S#'s border colour takes its INT form when the S# addresses with its border
/// (see `JOB_FLAG_BORDER_MAP`). (A `static`: see `RESOLVE_HEADER_DWORDS`.)
pub static JOB_FLAG_BORDER_INT: u32 = 16;
/// A single strict job for a D3-or-D2 image or its independent plain sampler.
/// The image writes two adjacent dwords. Its second binding is in out2.
pub static JOB_FLAG_RUNTIME_PAIR: u32 = 32;
/// Chain op codes (the top two bits of an op dword; the low 30 bits are the operand).
pub const OP_DEREF64: u32 = 0;
pub const OP_DEREF32: u32 = 1;
pub const OP_LO: u32 = 2;
pub const OP_HI: u32 = 3;
/// Buffer-job flags distinct from bit 0 (formatted).
pub const JOB_BUFFER_SCALAR: u32 = 2;
pub const JOB_BUFFER_ACCESS: u32 = 4;
/// MTBUF with an instruction-owned single dword format; job word 9 is the highest aligned instruction offset.
pub const JOB_BUFFER_UNPACKED: u32 = 8;
/// Invalid structured indices lower to this offset. The span must end at or before it.
pub const UNPACKED_BUFFER_MAX_BYTES: u32 = 0xffff_fff0;
/// The V# supplies no byte bound, and the job had no complete access proof.
pub const CODE_DESC_GPU_BUFFER_UNBOUNDED: u32 = 45;
/// The ring codes of a V# the kernel refuses for a field that makes it no buffer's or that no source lists (RDNA2 ISA 8.1.8, Table 37, and Mesa
/// `gfx10-rsrc.json`; the CPU's rule is `Vsharp::unmapped_field`): TYPE (word 3 bits 31:30) not 0, and a set bit among word 3 bits 20:19 and 25
/// ([`RESOLVE_V_UNLISTED_WORD3`]). (`static`s, not `const`s: see `RESOLVE_HEADER_DWORDS`.)
pub static CODE_DESC_GPU_TYPE_NOT_BUFFER: u32 = 41;
pub static CODE_DESC_GPU_WORDS_UNMAPPED: u32 = 42;
/// The ring code of a pointer the chain read from memory whose bits 63:48 the address rule gives no address ([`pointer_decode`]): named
/// `pointer_bits_63_48_undefined` (`native_frame::compute::refusal::POINTER_HIGH_BITS`), the host walk's own refusal. The job's null
/// outcome and a HOLE at the job's first address (the value read is not carried: the entry's `extra` is 0).
pub static CODE_POINTER_HIGH_BITS: u32 = 44;
/// The USE code (replay and test builds, `use_flag`) of a pointer the chain read that was the canonical high form and was taken at its low 48
/// bits: `addr` is the 64-bit value read. One entry for each evaluation of a chain through it (a word of a job evaluates its chain on its own).
/// The host counts them as the census row `pointer_canonical_high`, with its own walk's.
pub static USE_POINTER_CANONICAL: u32 = 4;
/// Bits of a guest address (the 48-bit GPU virtual address of the Linux amdgpu GMC, sign-extended from bit 47 into bits 63:48 when it is
/// canonical; RDNA 2 ISA 3.12 and 8.1.8 Table 37 give the 48-bit PC and V# base). (`static`s: see `RESOLVE_HEADER_DWORDS`.)
pub static POINTER_ADDR_BITS: u32 = 48;
/// Bits 63:48 of the canonical form of an address with bit 47 set (all 16 set).
pub static POINTER_CANONICAL_HIGH: u64 = 0xFFFF;

/// The one address rule for a 64-bit pointer value, shared by the host's walk (`native_frame::guest::pointer_address`) and the resolver
/// kernel's chain (`desc_resolve`, which emits these same steps after each pointer it reads): bits 63:48 all 0: the value is the address;
/// bits 63:47 all 1 (the canonical, sign-extended form): the address is bits 47:0, and the second item is true (counted); any other bits
/// 63:48 (and 0xFFFF with bit 47 clear is no sign extension of anything): `None`, the named refusal, never a masked or guessed address.
/// Cost on the device: one shift, one compare, one equality, one mask and one select (64-bit) for each pointer read.
pub fn pointer_decode(value: u64) -> Option<(u64, bool)> {
    let top = value >> (POINTER_ADDR_BITS - 1);
    if top < 2 {
        Some((value, false))
    } else if top == (POINTER_CANONICAL_HIGH << 1 | 1) {
        Some((value & ((1u64 << POINTER_ADDR_BITS) - 1), true))
    } else {
        None
    }
}
/// Word 3 bits of a V# that neither Table 37 nor Mesa lists: bits 20:19 (V# 116:115) and bit 25 (V# 121). (A `static`: see `RESOLVE_HEADER_DWORDS`.)
pub static RESOLVE_V_UNLISTED_WORD3: u32 = 0b11 << 19 | 1 << 25;

// The indirect-arguments job (`JOB_ARGS`). All of these are `static`s, not `const`s: a constant line of this file is part of the
// translator source hash (see `RESOLVE_HEADER_DWORDS`), and the engine's own kernels are not stored translations.
/// A job that copies the argument records of an indirect draw or dispatch (written by the game or by a shader of the frame) into the
/// engine's indirect ring, checking Vulkan's rules on the device.
pub static JOB_ARGS: u32 = 4;
/// Job dwords of an args job: source device address (low, high); form; record count (the packet's, the most the job copies);
/// flags; source stride in bytes; (10 and 11 are the command's sequence number and queue, as for every job); destination stride
/// in bytes; elements of the bound index buffer (indexed form); count word's device address (low, high; flag COUNT_WORD);
/// the guest address of the arguments (17, 18: the ring entry's address); group limits (x, y, z); local size (x, y, z; flag
/// THREAD_DIMS); the destination count word's device address (low, high). The destination records start at the job's block
/// address (dwords 2 and 3).
pub static ARGS_SRC: u32 = 4;
pub static ARGS_FORM: u32 = 6;
pub static ARGS_COUNT: u32 = 7;
pub static ARGS_FLAGS: u32 = 8;
pub static ARGS_SRC_STRIDE: u32 = 9;
pub static ARGS_DST_STRIDE: u32 = 12;
pub static ARGS_INDEX_ELEMS: u32 = 13;
pub static ARGS_COUNT_SRC: u32 = 14;
pub static ARGS_GUEST: u32 = 17;
pub static ARGS_LIMITS: u32 = 19;
pub static ARGS_LOCAL: u32 = 22;
pub static ARGS_COUNT_DST: u32 = 25;
/// Job dwords 27 and 28 (low, high): the device address of the dword the job writes the last thread group's counts to (flag `ARGS_TAIL_WORD`;
/// covcomp3), and dword 29: the axes (bit `k`, X first) whose last group has no threads (PARTIAL_TG_EN with a count of 0, covcomp4): the job writes one
/// group less on each (never below 0).
pub static ARGS_TAIL_DST: u32 = 27;
pub static ARGS_EMPTY_LAST: u32 = 29;
/// Forms: `VkDrawIndirectCommand` (16 bytes), `VkDrawIndexedIndirectCommand` (20), `VkDispatchIndirectCommand` (12).
pub static ARGS_FORM_DRAW: u32 = 0;
pub static ARGS_FORM_INDEXED: u32 = 1;
pub static ARGS_FORM_DISPATCH: u32 = 2;
/// The ids form (the private multi-instanced draw): `count` records of `VkDrawIndexedIndirectCommand` (20 bytes) made from a table of
/// one dword per instance (`src_stride` 4), record `i` = (indexCount, 1, 0, 0, firstInstance = table[i]). The index count is the job's
/// dword [`ARGS_IDS_INDEX_COUNT`]. Nothing is refused: the draw's index range is the whole of its own count.
pub static ARGS_FORM_IDS: u32 = 3;
/// The ids form's index count shares the dword of the group limit x (a dispatch's; the ids form is a draw, so the limits are unused).
pub static ARGS_IDS_INDEX_COUNT: u32 = ARGS_LIMITS;
/// The index form: `count` output indices of 32 bits, copied from the draw's index range (device address `src`, elements `src_stride` bytes apart: 1, 2 or
/// 4) into the job's block, `dst_stride` 4. With flag [`ARGS_INDEX_RESTART`] an element equal to the compare value (dword [`ARGS_INDEX_RESET`]) becomes
/// 0xFFFFFFFF, Vulkan's restart index of a 32-bit index type; every other element is zero extended. With [`ARGS_INDEX_APPEND_FIRST`] the output whose
/// ordinal (the job's first output ordinal, dword [`ARGS_INDEX_FIRST`], plus its place in the job) equals the number of source elements (dword
/// [`ARGS_INDEX_SRC_ELEMS`]) is element 0 of the source again (a line loop closed by its first index). With [`ARGS_INDEX_GENERATE`] there is no source:
/// output `k` is the ordinal `k` (a draw that is not indexed, as a line loop needs it). `src` is the job's own first element (the base plus the
/// first ordinal's bytes). Nothing is refused: the draw's own range is the whole of it.
pub static ARGS_FORM_INDEX: u32 = 4;
pub static ARGS_INDEX_RESET: u32 = ARGS_LIMITS;
pub static ARGS_INDEX_SRC_ELEMS: u32 = ARGS_LIMITS + 1;
pub static ARGS_INDEX_FIRST: u32 = ARGS_LIMITS + 2;
pub static ARGS_INDEX_RESTART: u32 = 16;
pub static ARGS_INDEX_APPEND_FIRST: u32 = 32;
pub static ARGS_INDEX_GENERATE: u32 = 64;
/// The most output indices one index-form job makes (the job is one invocation that loops over them).
pub static ARGS_INDEX_PER_JOB: u32 = 256;
/// The rebase of the index form (dword [`ARGS_INDEX_DELTA`], the index form's otherwise unused index-elements dword): every output that is not the
/// restart index is the element minus this (wrapping, 32 bits). With it a 32-bit range whose compare value `C` is not all ones is exact: the
/// element equal to `C` becomes 0xFFFFFFFF (Vulkan's restart) and every other element maps to a different non-restart value, because
/// `element - (C + 1)` is 0xFFFFFFFF only for `C`; the draw adds `C + 1` back with its `vertexOffset` (Vulkan: `vertexOffset` is "the value added to
/// the vertex index before indexing into the vertex buffer", a 32-bit two's complement sum).
pub static ARGS_INDEX_DELTA: u32 = ARGS_INDEX_ELEMS;
/// The walking index form (one job, one invocation, `count` output slots): the source elements (dword [`ARGS_INDEX_SRC_ELEMS`] of them, `src_stride`
/// bytes apart) are read in order and written compacted, so a restart can change what comes after it. Flag [`ARGS_INDEX_WALK_LOOP`]: a line loop
/// with the primitive restart: each restart-delimited segment of two or more elements is followed by its own first element (the closing line)
/// and every restart element stays a restart (0xFFFFFFFF), the rest of the slots are restarts (a strip ends at a restart and a trailing restart
/// draws nothing). Flag [`ARGS_INDEX_WALK_RECT`]: a rectangle list with the primitive restart: a restart ends the current rectangle, so only
/// the complete groups of three elements of a segment are written and every other slot is a group of three zeros (a rectangle with three equal
/// corners has no area). The compare value is dword [`ARGS_INDEX_RESET`] (a restart element is one equal to it), the rebase [`ARGS_INDEX_DELTA`].
pub static ARGS_INDEX_WALK_LOOP: u32 = 128;
pub static ARGS_INDEX_WALK_RECT: u32 = 256;
/// Flag of the record forms (`ARGS_FORM_DRAW`, `ARGS_FORM_INDEXED`, `ARGS_FORM_IDS`): dword [`ARGS_ADD_VALUE`] (the group limit y, unused by the draw forms) is added
/// to every output record's vertex word (the first vertex of a draw, the vertex offset of an indexed one), 32 bit wrapping. The record's own vertex word
/// is still checked as before (it is the packet's word that reaches no shader).
pub static ARGS_ADD_VERTEX: u32 = 512;
pub static ARGS_ADD_VALUE: u32 = ARGS_LIMITS + 1;
/// Flag of the record forms `ARGS_FORM_DRAW` and `ARGS_FORM_INDEXED`: the closing lines of an indirect line loop. Each source record (count, instances,
/// first, ..) makes ONE output record of the indexed form that draws the line from the record's last index to its first (`indexCount` 2, `firstIndex`
/// 2 * the record's ordinal, `vertexOffset` the value of [`ARGS_ADD_VERTEX`]), and two 32-bit indices at the dst + 20 * `count` + 8 * ordinal
/// (`pair`: the last index of the record, then the first). An indexed record's indices are read from the bound range (its base address is the job's
/// local dwords 0 and 1 [`ARGS_LOCAL`], its element width in bytes dword 2); a record of a draw that is not indexed has the vertex numbers themselves.
/// A record of fewer than two indices (or one the draw's own record checks refuse) draws no instance.
pub static ARGS_CLOSE_LOOP: u32 = 1024;
/// The scanning index form: the walking forms ([`ARGS_INDEX_WALK_LOOP`], [`ARGS_INDEX_WALK_RECT`]) over a range of any length, made by many jobs (a prefix
/// sum over the restarts) in two phases that the resolver runs in two dispatches with a barrier between them, and, with [`ARGS_SCAN_RECORDS`], over the
/// ranges that the records of an indirect draw (written by the GPU) name, one range per record.
/// A range of `n` elements (the job's [`ARGS_INDEX_SRC_ELEMS`], or the record's index count) is `B` blocks of `L = ceil(n / B)` elements; a *cell* is
/// (record `r`, block `b`), cell number `r * B + b`; one job handles the cells `job, job + jobs, ..` ([`ARGS_SCAN_JOB`], [`ARGS_SCAN_JOBS`], so any number
/// of cells needs at most as many jobs as the resolver batch takes). A segment is the elements between two restarts (the range's start and end end one
/// too); its closing contribution `c(len)` is 1 for a loop segment of two or more elements (the closing line) and `len / 3` complete rectangles for a
/// rectangle list.
/// * [`ARGS_SCAN_COUNT`] (phase A): the cell's summary `{first restart, last restart, sum of c over the segments that end at its later restarts}`
///   (16 bytes at [`ARGS_SCAN_SUMMARY`] + 16 * cell; no restart: 0xFFFFFFFF twice), read from the range's elements only.
/// * [`ARGS_SCAN_WRITE`] (phase B): the cell folds the summaries of the record's blocks (`B` of them: the segment start and the contributions so far, a
///   prefix sum), then writes its block's output at the positions the fold gives: element `p` of a loop is slot `p + total`, a restart that ends a
///   segment of two or more is the segment's first element then the restart, and a rectangle list's complete group number `g` is slots `3g .. 3g + 2`.
///   The record's region of the output is [`ARGS_SCAN_CAP`] elements at [`ARGS_SCAN_OUT`] + 4 * cap * record. The last block also writes the open
///   segment's closing line. A direct draw's output ends in padding (restarts for a loop, zero groups for a rectangle list), written by every block
///   in turn; an indirect draw's record is the exact output count instead: with [`ARGS_SCAN_RECORDS`] the last block writes the record's index count
///   and first index (words 0 and 2 of the output record at [`ARGS_SCAN_DST_RECORDS`] + `dst_stride` * record) as `T` and `cap * record`.
/// Without [`ARGS_SCAN_RECORDS`] the range is the one job range: first element 0, [`ARGS_INDEX_SRC_ELEMS`] elements, one record. With it each record
/// is read from [`ARGS_SCAN_RECORD_SRC`] + [`ARGS_SCAN_RECORD_STRIDE`] * r (an indexed record: count, instances, first index, vertex offset, first
/// instance), a record the draw's own checks refuse (a vertex or instance word the packet cannot carry, a range past [`ARGS_SCAN_INDEX_ELEMS`]
/// elements) has no elements, as do the records past the count word's value. The element width is [`ARGS_SRC_STRIDE`], the compare value
/// [`ARGS_INDEX_RESET`], the rebase [`ARGS_INDEX_DELTA`].
pub static ARGS_FORM_SCAN: u32 = 5;
pub static ARGS_SCAN_COUNT: u32 = 2048;
pub static ARGS_SCAN_WRITE: u32 = 4096;
pub static ARGS_SCAN_RECORDS: u32 = 8192;
/// From dword 30: dwords 27 to 29 are the dispatch's tail words ([`ARGS_TAIL_DST`], [`ARGS_EMPTY_LAST`]).
pub static ARGS_SCAN: u32 = 30;
pub static ARGS_SCAN_JOB: u32 = ARGS_SCAN;
pub static ARGS_SCAN_JOBS: u32 = ARGS_SCAN + 1;
pub static ARGS_SCAN_CELLS: u32 = ARGS_SCAN + 2;
pub static ARGS_SCAN_BLOCKS: u32 = ARGS_SCAN + 3;
/// Device addresses (two dwords each): the block summaries, the output indices, the GPU-written source records and the output records.
pub static ARGS_SCAN_SUMMARY: u32 = ARGS_SCAN + 4;
pub static ARGS_SCAN_OUT: u32 = ARGS_SCAN + 6;
pub static ARGS_SCAN_CAP: u32 = ARGS_SCAN + 8;
pub static ARGS_SCAN_RECORD_SRC: u32 = ARGS_SCAN + 9;
pub static ARGS_SCAN_RECORD_STRIDE: u32 = ARGS_SCAN + 11;
pub static ARGS_SCAN_DST_RECORDS: u32 = ARGS_SCAN + 12;
pub static ARGS_SCAN_INDEX_ELEMS: u32 = ARGS_SCAN + 14;
/// Dwords of the scan words of a job (from [`ARGS_SCAN`]).
pub static ARGS_SCAN_WORDS: u32 = 15;
/// The summary of a cell with no restart, in both its restart words.
pub static ARGS_SCAN_NONE: u32 = u32::MAX;
/// Flags: the record's vertex word (first vertex, or the vertex offset of an indexed record) and its first instance word reach no
/// shader (the packet's location for it is 0), so a nonzero one is refused; the dispatch's sizes are threads; the count word.
pub static ARGS_ZERO_VERTEX: u32 = 1;
pub static ARGS_ZERO_INSTANCE: u32 = 2;
pub static ARGS_THREAD_DIMS: u32 = 4;
pub static ARGS_COUNT_WORD: u32 = 8;
/// A dispatch with thread dimensions (`ARGS_THREAD_DIMS`): write the last group's thread counts (the dimension in threads modulo the local size, per
/// axis, 10 bits each: the word `ring::CS_PARTIAL_FROM_BLOCK` names) to the dword at `ARGS_TAIL_DST`; 0 when the record is refused. Hardware: the
/// groups are the threads cut by the local size and the last group has the remainder (Mesa gfx103 COMPUTE_DISPATCH_INITIATOR.USE_THREAD_DIMENSIONS and
/// COMPUTE_NUM_THREAD_X/Y/Z.NUM_THREAD_PARTIAL; RADV `radv_get_dispatch_params`).
pub static ARGS_TAIL_WORD: u32 = 16;
/// Ring codes of the args job's refusals (`native_frame::ring` names them): a nonzero vertex word, a nonzero first instance word with
/// no slot for it, an indexed record that reaches past the bound index buffer, a dispatch beyond `maxComputeWorkGroupCount`.
pub static CODE_ARGS_VERTEX_WORD: u32 = 22;
pub static CODE_ARGS_INSTANCE_WORD: u32 = 23;
pub static CODE_ARGS_PAST_INDEX: u32 = 24;
pub static CODE_ARGS_GROUPS_OVER_LIMIT: u32 = 25;

/// The bits of one axis' count in the partial-group word (`translate::ring::CS_PARTIAL_BITS`; a function so no constant line is added here).
fn ring_partial_bits() -> u32 {
    crate::translate::ring::CS_PARTIAL_BITS
}

type Rr<T> = Result<T, rspirv::dr::Error>;

struct K {
    b: Builder,
    void: Word,
    bool_: Word,
    u32t: Word,
    u64t: Word,
    p_dev: Word,
    p_pcu: Word,
    pcv: Word,
    p_priv: Word,
    g_fail: Word,
    g_w: Word,
    /// The command (sequence number, queue) of the job the invocation resolves: the ring entries carry them.
    g_seq: Word,
    g_queue: Word,
    c32: std::collections::HashMap<u32, Word>,
    c64: std::collections::HashMap<u64, Word>,
    f_dev: Word,
    f_rd32: Word,
    f_rd64: Word,
    f_eval: Word,
    f_put: Word,
    f_lookup: Word,
}

impl K {
    fn c(&mut self, v: u32) -> Word {
        if let Some(w) = self.c32.get(&v) {
            return *w;
        }
        let w = self.b.constant_bit32(self.u32t, v);
        self.c32.insert(v, w);
        w
    }

    fn k64(&mut self, v: u64) -> Word {
        if let Some(w) = self.c64.get(&v) {
            return *w;
        }
        let w = self.b.constant_bit64(self.u64t, v);
        self.c64.insert(v, w);
        w
    }

    fn pc(&mut self, k: u32) -> Rr<Word> {
        let kc = self.c(k);
        let p = self.b.access_chain(self.p_pcu, None, self.pcv, [kc])?;
        self.b.load(self.u32t, None, p, None, [])
    }

    fn join(&mut self, lo: Word, hi: Word) -> Rr<Word> {
        let l = self.b.u_convert(self.u64t, None, lo)?;
        let h = self.b.u_convert(self.u64t, None, hi)?;
        let s = self.k64(32);
        let h = self.b.shift_left_logical(self.u64t, None, h, s)?;
        self.b.bitwise_or(self.u64t, None, l, h)
    }

    fn lo(&mut self, a: Word) -> Rr<Word> {
        self.b.u_convert(self.u32t, None, a)
    }

    fn hi(&mut self, a: Word) -> Rr<Word> {
        let s = self.k64(32);
        let h = self.b.shift_right_logical(self.u64t, None, a, s)?;
        self.b.u_convert(self.u32t, None, h)
    }

    fn at(&mut self, a: Word, off: u64) -> Rr<Word> {
        let o = self.k64(off);
        self.b.i_add(self.u64t, None, a, o)
    }

    fn ld(&mut self, a: Word) -> Rr<Word> {
        let p = self.b.convert_u_to_ptr(self.p_dev, None, a)?;
        self.b.load(self.u32t, None, p, Some(spirv::MemoryAccess::ALIGNED), [Operand::LiteralBit32(4)])
    }

    fn ld_at(&mut self, a: Word, off: u64) -> Rr<Word> {
        let x = self.at(a, off)?;
        self.ld(x)
    }

    fn ld64(&mut self, a: Word) -> Rr<Word> {
        let lo = self.ld(a)?;
        let a4 = self.at(a, 4)?;
        let hi = self.ld(a4)?;
        self.join(lo, hi)
    }

    fn st(&mut self, a: Word, v: Word) -> Rr<()> {
        let p = self.b.convert_u_to_ptr(self.p_dev, None, a)?;
        self.b.store(p, v, Some(spirv::MemoryAccess::ALIGNED), [Operand::LiteralBit32(4)])
    }

    /// `base + 4 * dword` as a device address.
    fn dw(&mut self, base: Word, dword: Word) -> Rr<Word> {
        let d = self.b.u_convert(self.u64t, None, dword)?;
        let f = self.k64(4);
        let o = self.b.i_mul(self.u64t, None, d, f)?;
        self.b.i_add(self.u64t, None, base, o)
    }

    fn fail(&mut self) -> Rr<Word> {
        self.b.load(self.u32t, None, self.g_fail, None, [])
    }

    /// Whether no failure is set.
    fn clean(&mut self) -> Rr<Word> {
        let f = self.fail()?;
        let z = self.c(0);
        self.b.i_equal(self.bool_, None, f, z)
    }

    /// Sets the failure only when none is set yet (the first cause stays).
    fn set_fail_first(&mut self, code: u32) -> Rr<()> {
        let ok = self.clean()?;
        self.if_(ok, |k| {
            let c = k.c(code);
            k.b.store(k.g_fail, c, None, [])
        })
    }

    fn if_(&mut self, cond: Word, then: impl FnOnce(&mut K) -> Rr<()>) -> Rr<()> {
        let (t, m) = (self.b.id(), self.b.id());
        self.b.selection_merge(m, SelectionControl::NONE)?;
        self.b.branch_conditional(cond, t, m, [])?;
        self.b.begin_block(Some(t))?;
        then(self)?;
        self.b.branch(m)?;
        self.b.begin_block(Some(m))?;
        Ok(())
    }

    fn if_else(&mut self, cond: Word, then: impl FnOnce(&mut K) -> Rr<()>, els: impl FnOnce(&mut K) -> Rr<()>) -> Rr<()> {
        let (t, e, m) = (self.b.id(), self.b.id(), self.b.id());
        self.b.selection_merge(m, SelectionControl::NONE)?;
        self.b.branch_conditional(cond, t, e, [])?;
        self.b.begin_block(Some(t))?;
        then(self)?;
        self.b.branch(m)?;
        self.b.begin_block(Some(e))?;
        els(self)?;
        self.b.branch(m)?;
        self.b.begin_block(Some(m))?;
        Ok(())
    }

    fn while_(&mut self, cond: impl FnOnce(&mut K) -> Rr<Word>, body: impl FnOnce(&mut K) -> Rr<()>) -> Rr<()> {
        let (h, bd, ct, m) = (self.b.id(), self.b.id(), self.b.id(), self.b.id());
        self.b.branch(h)?;
        self.b.begin_block(Some(h))?;
        // SPIR-V: "OpLoopMerge must immediately precede either an OpBranch or OpBranchConditional instruction" (spirv-val; Vulkan
        // VUID-VkShaderModuleCreateInfo-pCode-08737). The condition is computed in a block of its own, so the header is the merge
        // and one branch.
        let cb = self.b.id();
        self.b.loop_merge(m, ct, spirv::LoopControl::NONE, [])?;
        self.b.branch(cb)?;
        self.b.begin_block(Some(cb))?;
        let c = cond(self)?;
        self.b.branch_conditional(c, bd, m, [])?;
        self.b.begin_block(Some(bd))?;
        body(self)?;
        self.b.branch(ct)?;
        self.b.begin_block(Some(ct))?;
        self.b.branch(h)?;
        self.b.begin_block(Some(m))?;
        Ok(())
    }

    /// A function-scope u32 variable (declared where the function's first block is open; set at once).
    fn var32(&mut self, init: Word) -> Rr<Word> {
        let pt = self.b.type_pointer(None, StorageClass::Function, self.u32t);
        let v = self.b.variable(pt, None, StorageClass::Function, None);
        self.b.store(v, init, None, [])?;
        Ok(v)
    }

    fn var64(&mut self, init: Word) -> Rr<Word> {
        let pt = self.b.type_pointer(None, StorageClass::Function, self.u64t);
        let v = self.b.variable(pt, None, StorageClass::Function, None);
        self.b.store(v, init, None, [])?;
        Ok(v)
    }

    fn get32(&mut self, v: Word) -> Rr<Word> {
        self.b.load(self.u32t, None, v, None, [])
    }

    fn get64(&mut self, v: Word) -> Rr<Word> {
        self.b.load(self.u64t, None, v, None, [])
    }

    fn put32(&mut self, v: Word, x: Word) -> Rr<()> {
        self.b.store(v, x, None, [])
    }

    fn w(&mut self, k: Word) -> Rr<Word> {
        let p = self.b.access_chain(self.p_priv, None, self.g_w, [k])?;
        self.b.load(self.u32t, None, p, None, [])
    }

    fn set_w(&mut self, k: Word, v: Word) -> Rr<()> {
        let p = self.b.access_chain(self.p_priv, None, self.g_w, [k])?;
        self.b.store(p, v, None, [])
    }

    fn eq(&mut self, a: Word, b: Word) -> Rr<Word> {
        self.b.i_equal(self.bool_, None, a, b)
    }

    fn ne(&mut self, a: Word, b: Word) -> Rr<Word> {
        self.b.i_not_equal(self.bool_, None, a, b)
    }

    fn and(&mut self, a: Word, b: Word) -> Rr<Word> {
        self.b.logical_and(self.bool_, None, a, b)
    }

    fn or(&mut self, a: Word, b: Word) -> Rr<Word> {
        self.b.logical_or(self.bool_, None, a, b)
    }

    fn shr(&mut self, a: Word, n: u32) -> Rr<Word> {
        let s = self.c(n);
        self.b.shift_right_logical(self.u32t, None, a, s)
    }

    fn mask(&mut self, a: Word, m: u32) -> Rr<Word> {
        let c = self.c(m);
        self.b.bitwise_and(self.u32t, None, a, c)
    }

    fn add(&mut self, a: Word, b: Word) -> Rr<Word> {
        self.b.i_add(self.u32t, None, a, b)
    }

    fn bump(&mut self, v: Word) -> Rr<()> {
        let x = self.get32(v)?;
        let one = self.c(1);
        let n = self.add(x, one)?;
        self.put32(v, n)
    }

    /// [`pointer_decode`] on the device, for a 64-bit pointer `r` the chain read: `(address, canonical, refused)`. The address is `r` when
    /// bits 63:48 are 0, its low 48 bits when bits 63:47 are all 1, and (refused) `r` untouched otherwise: the caller names the refusal
    /// and the chain stops, so the untouched value is never an address read through.
    fn pointer_decode(&mut self, r: Word) -> Rr<(Word, Word, Word)> {
        let sign = self.k64(u64::from(POINTER_ADDR_BITS - 1));
        let top = self.b.shift_right_logical(self.u64t, None, r, sign)?;
        let two = self.k64(2);
        let plain = self.b.u_less_than(self.bool_, None, top, two)?;
        let want = self.k64(POINTER_CANONICAL_HIGH << 1 | 1);
        let canon = self.b.i_equal(self.bool_, None, top, want)?;
        let low = self.k64((1u64 << POINTER_ADDR_BITS) - 1);
        let masked = self.b.bitwise_and(self.u64t, None, r, low)?;
        let addr = self.b.select(self.u64t, None, canon, masked, r)?;
        let known = self.or(plain, canon)?;
        let refused = self.b.logical_not(self.bool_, None, known)?;
        Ok((addr, canon, refused))
    }
}

/// The descriptor resolver of the GPU-data plan (step 7): one invocation per job, no descriptors. A job names one resource of
/// a command (a V#, a T#, an S#) or one scalar load whose words a shader of the frame wrote, by the chain of pointers the
/// program followed to reach them; the invocation follows the chain through the arena's run table (a guest address to a device
/// address, as `RunTable::find` does for the CPU), and
/// * a V#: decodes it exactly as `desc.rs` `Vsharp::decode` and `buffer_address` do (Mesa gfx10-rsrc.json bit positions), the
///   range by ISA Table 35 per OOB_SELECT, and writes the command's resource info block and address entry;
/// * a T# or S#: looks the exact words up in the key table (C4: FNV-1a over the words and the purpose, linear probing, the
///   words matched exactly) and takes the slot only if the entry's binding is the stored program's and its layout is ok;
/// * a scalar load: copies the words from the device into the command's SGPR block.
/// A failure writes the null outcome (bindless slot 0, size 0) and appends one HOLE entry to the refusal ring; with the USE flag a
/// success appends a USE entry (what the read bound), for the replay's strict check after the frame's fence.
///
/// Push constants: [`RESOLVE_PC_DWORDS`] dwords. The job records are at the jobs address, [`RESOLVE_JOB_DWORDS`] each:
/// `{kind, word count, block (low, high), out dword, out2 dword, expected, purposes, flags, load offset, ..}` then, from
/// [`RESOLVE_WORDS_AT`], the word records `{tag (0 known, 1 chain | op count << 8), base (low, high), ops 0..4}`.
pub fn desc_resolve() -> Vec<u32> {
    build_desc_resolve::<false, false, false, false>(None).expect("descriptor resolver kernel")
}

/// Native resolver with per-job outcome stores for a following launch guard.
/// Requires the same layout and push constants as `desc_resolve`.
pub fn desc_resolve_guarded() -> Vec<u32> {
    build_desc_resolve::<false, false, false, true>(None).expect("guarded descriptor resolver kernel")
}

/// Replay-only output. The extra address is in the host-written batch header.
pub const RESOLVE_PICTURE_HEADER_DWORDS: u32 = 6;
/// The WhatIf resolver header appends one device address for the dispatch.
pub const RESOLVE_PROBE_HEADER_DWORDS: u32 = 2;
/// Written by the first invocation after finishing its native resolver job.
pub const RESOLVE_PROBE_COMPLETED: u32 = 1;
/// The readback consumer fills this word with its lookup result after fencing.
/// The resolver uses it first to distinguish an absent output from status zero.
pub const RESOLVE_PROBE_JOB_COMPLETION_BYTE: u64 = 8;

pub fn desc_resolve_pictures() -> Vec<u32> {
    build_desc_resolve::<true, false, false, false>(None).expect("descriptor resolver picture kernel")
}

/// Replay-only resolver. Job words 14:15 point to that job's private
/// observation record, or contain zero for an unobserved job.
pub fn desc_resolve_table_probe<const PICTURES: bool>() -> (Vec<u32>, crate::seal::TableProbeSeal) {
    use crate::seal::{Evaluation, TableProbeEmission};
    let mut schema = crate::seal::TableProbeSeal::default();
    let mut evaluation = Evaluation::<TableProbeEmission>::begin(&mut schema,
        || unreachable!("resolver probe translation takes no replay input"));
    let bits = [
        accepted_texture_marker(&mut evaluation),
        mismatched_texture_marker(&mut evaluation),
        wrong_layout_texture_marker(&mut evaluation),
        table_address_resolved_marker(&mut evaluation),
        table_address_refused_marker(&mut evaluation),
        table_words_read_marker(&mut evaluation),
        table_words_refused_marker(&mut evaluation),
        dispatch_group_accepted_marker(&mut evaluation),
        dispatch_group_refused_marker(&mut evaluation),
    ];
    assert_eq!(bits, [1, 2, 4, 8, 16, 32, 64, 128, 256]);
    let code = build_desc_resolve::<PICTURES, true, false, false>(Some(bits)).expect("descriptor resolver table probe kernel");
    (code, schema)
}

pub const TEXTURE_PROBE_ACCEPTED: u32 = 1;
pub const TEXTURE_PROBE_MISMATCHED: u32 = 2;
pub const TEXTURE_PROBE_WRONG_LAYOUT: u32 = 4;

fn accepted_texture_marker(evaluation: &mut crate::seal::Evaluation<'_, crate::seal::TableProbeEmission>) -> u32 {
    crate::decide!(crate::seal::TableProbeEmission, evaluation, "range.texture_spec.bound", TEXTURE_PROBE_ACCEPTED)
}

fn mismatched_texture_marker(evaluation: &mut crate::seal::Evaluation<'_, crate::seal::TableProbeEmission>) -> u32 {
    crate::decide!(crate::seal::TableProbeEmission, evaluation, "range.texture_spec.mismatched", TEXTURE_PROBE_MISMATCHED)
}

fn wrong_layout_texture_marker(evaluation: &mut crate::seal::Evaluation<'_, crate::seal::TableProbeEmission>) -> u32 {
    crate::decide!(crate::seal::TableProbeEmission, evaluation, "range.texture_spec.wrong_layout", TEXTURE_PROBE_WRONG_LAYOUT)
}


pub const TABLE_ADDRESS_RESOLVED: u32 = 8;
pub const TABLE_ADDRESS_REFUSED: u32 = 16;
pub const TABLE_WORDS_READ: u32 = 32;
pub const TABLE_WORDS_REFUSED: u32 = 64;
pub const TABLE_RESOLVER_MARK_OFFSET: u64 = 84;
pub const DISPATCH_GROUP_ACCEPTED: u32 = 128;
pub const DISPATCH_GROUP_REFUSED: u32 = 256;

fn dispatch_group_accepted_marker(evaluation: &mut crate::seal::Evaluation<'_, crate::seal::TableProbeEmission>) -> u32 {
    crate::decide!(crate::seal::TableProbeEmission, evaluation, "wifcomp.indirect.groups.accepted", DISPATCH_GROUP_ACCEPTED)
}

fn dispatch_group_refused_marker(evaluation: &mut crate::seal::Evaluation<'_, crate::seal::TableProbeEmission>) -> u32 {
    crate::decide!(crate::seal::TableProbeEmission, evaluation, "wifcomp.indirect.groups.refused", DISPATCH_GROUP_REFUSED)
}

fn table_address_resolved_marker(evaluation: &mut crate::seal::Evaluation<'_, crate::seal::TableProbeEmission>) -> u32 {
    crate::decide!(crate::seal::TableProbeEmission, evaluation, "wifcomp.table.address.resolved", TABLE_ADDRESS_RESOLVED)
}

fn table_address_refused_marker(evaluation: &mut crate::seal::Evaluation<'_, crate::seal::TableProbeEmission>) -> u32 {
    crate::decide!(crate::seal::TableProbeEmission, evaluation, "wifcomp.table.address.refused", TABLE_ADDRESS_REFUSED)
}

fn table_words_read_marker(evaluation: &mut crate::seal::Evaluation<'_, crate::seal::TableProbeEmission>) -> u32 {
    crate::decide!(crate::seal::TableProbeEmission, evaluation, "wifcomp.table.words.read", TABLE_WORDS_READ)
}

fn table_words_refused_marker(evaluation: &mut crate::seal::Evaluation<'_, crate::seal::TableProbeEmission>) -> u32 {
    crate::decide!(crate::seal::TableProbeEmission, evaluation, "wifcomp.table.words.refused", TABLE_WORDS_REFUSED)
}


// Vulkan VkDrawIndexedIndirectCommand and AMD PAL DrawIndexedIndirectArgs.
// Generate the production SPIR-V and evaluate the CPU replay mirror from the same rules.
trait DrawArgOps {
    type Word: Copy;
    type Flag: Copy;
    type Error;

    fn nonzero(&mut self, word: Self::Word) -> Result<Self::Flag, Self::Error>;
    fn sum_above(&mut self, first: Self::Word, count: Self::Word, limit: Self::Word) -> Result<Self::Flag, Self::Error>;
    fn both(&mut self, a: Self::Flag, b: Self::Flag) -> Result<Self::Flag, Self::Error>;

    fn finish(&mut self, _field: DrawArgField, failed: Self::Flag) -> Self::Flag {
        failed
    }
}

struct DrawArgDecision<B> {
    failed: B,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DrawArgField {
    Vertex,
    Instance,
    IndexEnd,
}

/// Created only from the predicates used to generate the production args job.
#[derive(Clone, Copy, Debug)]
pub struct DrawArgWitness {
    field: DrawArgField,
    pass: bool,
}

impl DrawArgWitness {
    pub fn field(self) -> DrawArgField { self.field }
    pub fn passed(self) -> bool { self.pass }
}

fn draw_arg_zero<O: DrawArgOps>(ops: &mut O, field: DrawArgField, require_zero: O::Flag, word: O::Word) -> Result<DrawArgDecision<O::Flag>, O::Error> {
    let nonzero = ops.nonzero(word)?;
    let failed = ops.both(require_zero, nonzero)?;
    Ok(DrawArgDecision { failed: ops.finish(field, failed) })
}

fn draw_arg_index<O: DrawArgOps>(ops: &mut O, indexed: O::Flag, first: O::Word, count: O::Word, limit: O::Word) -> Result<DrawArgDecision<O::Flag>, O::Error> {
    let past = ops.sum_above(first, count, limit)?;
    let has_indices = ops.nonzero(count)?;
    let past = ops.both(past, has_indices)?;
    let failed = ops.both(past, indexed)?;
    Ok(DrawArgDecision { failed: ops.finish(DrawArgField::IndexEnd, failed) })
}

struct SpirvDrawArgs<'a> {
    kernel: &'a mut K,
    zero: Word,
}

impl DrawArgOps for SpirvDrawArgs<'_> {
    type Word = Word;
    type Flag = Word;
    type Error = rspirv::dr::Error;

    fn nonzero(&mut self, word: Word) -> Rr<Word> {
        self.kernel.ne(word, self.zero)
    }

    fn sum_above(&mut self, first: Word, count: Word, limit: Word) -> Rr<Word> {
        let k = &mut self.kernel;
        let a = k.b.u_convert(k.u64t, None, first)?;
        let b = k.b.u_convert(k.u64t, None, count)?;
        let end = k.b.i_add(k.u64t, None, a, b)?;
        let have = k.b.u_convert(k.u64t, None, limit)?;
        k.b.u_greater_than(k.bool_, None, end, have)
    }

    fn both(&mut self, a: Word, b: Word) -> Rr<Word> {
        self.kernel.and(a, b)
    }
}

struct CpuDrawArgs<'borrow, 'batch, P: crate::seal::EvaluationPolicy> {
    evaluation: &'borrow mut crate::seal::Evaluation<'batch, P>,
}

impl<P: crate::seal::EvaluationPolicy> DrawArgOps for CpuDrawArgs<'_, '_, P> {
    type Word = u32;
    type Flag = bool;
    type Error = std::convert::Infallible;

    fn nonzero(&mut self, word: u32) -> Result<bool, Self::Error> {
        Ok(word != 0)
    }

    fn sum_above(&mut self, first: u32, count: u32, limit: u32) -> Result<bool, Self::Error> {
        Ok(u64::from(first) + u64::from(count) > u64::from(limit))
    }

    fn both(&mut self, a: bool, b: bool) -> Result<bool, Self::Error> {
        Ok(a && b)
    }

    fn finish(&mut self, field: DrawArgField, failed: bool) -> bool {
        match (field, failed) {
            (DrawArgField::Vertex, false) => crate::decide!(P, self.evaluation, "draw.indirect.vertex.accepted", false),
            (DrawArgField::Vertex, true) => crate::decide!(P, self.evaluation, "draw.indirect.vertex.refused", true),
            (DrawArgField::Instance, false) => crate::decide!(P, self.evaluation, "draw.indirect.instance.accepted", false),
            (DrawArgField::Instance, true) => crate::decide!(P, self.evaluation, "draw.indirect.instance.refused", true),
            (DrawArgField::IndexEnd, false) => crate::decide!(P, self.evaluation, "draw.indirect.index_end.accepted", false),
            (DrawArgField::IndexEnd, true) => crate::decide!(P, self.evaluation, "draw.indirect.index_end.refused", true),
        }
    }
}

fn consume_draw_argument<P: crate::seal::EvaluationPolicy>(evaluation: &mut crate::seal::Evaluation<'_, P>,
    decision: DrawArgDecision<bool>, field: DrawArgField,
) -> DrawArgWitness {
    let failed = consume_draw_argument_failure(evaluation, decision.failed);
    DrawArgWitness { field, pass: !failed }
}

fn consume_draw_argument_failure<P: crate::seal::EvaluationPolicy>(evaluation: &mut crate::seal::Evaluation<'_, P>,
    failed: bool,
) -> bool {
    crate::consume_decision!(P, evaluation, "draw.indirect.argument.apply", failed)
}

pub fn evaluate_draw_arg_word<P: crate::seal::EvaluationPolicy>(evaluation: &mut crate::seal::Evaluation<'_, P>,
    field: DrawArgField, required: bool, word: u32,
) -> DrawArgWitness {
    assert!(matches!(field, DrawArgField::Vertex | DrawArgField::Instance));
    let decision = draw_arg_zero(&mut CpuDrawArgs { evaluation }, field, required, word).unwrap();
    consume_draw_argument(evaluation, decision, field)
}

pub fn evaluate_draw_arg_index<P: crate::seal::EvaluationPolicy>(evaluation: &mut crate::seal::Evaluation<'_, P>,
    first: u32, count: u32, limit: u32,
) -> DrawArgWitness {
    let decision = draw_arg_index(&mut CpuDrawArgs { evaluation }, true, first, count, limit).unwrap();
    consume_draw_argument(evaluation, decision, DrawArgField::IndexEnd)
}

pub fn draw_arg_vertex(word: u32) -> DrawArgWitness {
    evaluate_draw_arg_word(&mut crate::seal::Evaluation::off(), DrawArgField::Vertex, true, word)
}

pub fn draw_arg_instance(required: bool, word: u32) -> DrawArgWitness {
    evaluate_draw_arg_word(&mut crate::seal::Evaluation::off(), DrawArgField::Instance, required, word)
}

pub fn draw_arg_index_end(first: u32, count: u32, limit: u32) -> DrawArgWitness {
    evaluate_draw_arg_index(&mut crate::seal::Evaluation::off(), first, count, limit)
}

// Keep the CPU replay evaluator and the SPIR-V resolver on the same count
// clamp and loop-entry comparison. Both operations use unsigned dwords.
#[inline]
fn select_draw_argument_count<T, E>(word: T, count: T, unsigned_min: impl FnOnce(T, T) -> Result<T, E>) -> Result<T, E> {
    unsigned_min(word, count)
}

#[inline]
fn draw_argument_ordinal_selected<T, F, E>(ordinal: T, count: T, unsigned_less: impl FnOnce(T, T) -> Result<F, E>) -> Result<F, E> {
    unsigned_less(ordinal, count)
}

#[derive(Clone, Copy, Debug)]
pub struct SelectedDrawArguments {
    count: u32,
    branch: DrawArgumentOrdinalBranch,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DrawArgumentOrdinalBranch {
    Enter,
    Exit,
}

impl SelectedDrawArguments {
    pub fn count(self) -> u32 { self.count }
    pub fn branch(self) -> DrawArgumentOrdinalBranch { self.branch }
}

#[inline]
fn draw_argument_ordinal_predicate<P: crate::seal::EvaluationPolicy>(
    evaluation: &mut crate::seal::Evaluation<'_, P>, ordinal: u32, count: u32,
) -> bool {
    let selected = draw_argument_ordinal_selected(ordinal, count, |ordinal, count| {
        Ok::<_, std::convert::Infallible>(ordinal < count)
    }).unwrap();
    if selected {
        crate::decide!(P, evaluation, "draw.indirect.ordinal.selected", true)
    } else {
        crate::decide!(P, evaluation, "draw.indirect.ordinal.unselected", false)
    }
}

#[inline]
pub fn admit_draw_argument_ordinal<P: crate::seal::EvaluationPolicy>(
    evaluation: &mut crate::seal::Evaluation<'_, P>, ordinal: u32, count: u32,
) -> bool {
    let selected = draw_argument_ordinal_predicate(evaluation, ordinal, count);
    crate::consume_decision!(P, evaluation, "draw.indirect.ordinal.consume", selected)
}

pub fn selected_draw_arguments(count: u32, word: Option<u32>) -> SelectedDrawArguments {
    use std::convert::Infallible;
    let count = word.map_or(count, |word| select_draw_argument_count(word, count, |a, b| Ok::<_, Infallible>(a.min(b))).unwrap());
    let branch = if admit_draw_argument_ordinal(&mut crate::seal::Evaluation::off(), 0, count) {
        DrawArgumentOrdinalBranch::Enter
    } else {
        DrawArgumentOrdinalBranch::Exit
    };
    SelectedDrawArguments { count, branch }
}

/// The index form's output for every width and every compare: only the element equal to the compare value becomes the 32-bit restart index; an element
/// that is all ones of its own width but not the compare value stays its zero extended self (it is a vertex on the console and must not restart in
/// Vulkan); with no restart nothing changes; a generated output is its ordinal.
#[test]
fn index_form_output_maps_only_the_compare_value_and_widens_every_other_element() {
    for width in [1u32, 2, 4] {
        let ones = match width { 1 => 0xFF, 2 => 0xFFFF, _ => u32::MAX };
        for addr_low in [0u32, 1, 2, 3].into_iter().filter(|a| a % width == 0 && a + width <= 4) {
            for element in [0u32, 1, 0x7F, 0x80, 0xFE, 0xFF, 0x1234, 0xFFFE, 0xFFFF, 0x1234_5678, 0xFFFF_FFFE, u32::MAX] {
                let element = element & ones;
                // The element at the place of the word, the other bytes of the word set to a value that would show a wrong shift.
                let word = (0xA5A5_A5A5u32 & !(ones.checked_shl(addr_low * 8).unwrap_or(0))) | element << (addr_low * 8);
                for reset in [0u32, 1, 0x80, 0xFE, 0xFF, 0x1234, 0xFFFE, 0xFFFF, 0x1234_5678, u32::MAX] {
                    let reset = reset & ones;
                    let off = index_form_output(word, addr_low, width, false, reset, None);
                    assert_eq!(off, element, "width {width} at {addr_low}: no restart widens");
                    let on = index_form_output(word, addr_low, width, true, reset, None);
                    assert_eq!(on, if element == reset { u32::MAX } else { element }, "width {width} at {addr_low} element {element:#x} reset {reset:#x}");
                }
            }
        }
    }
    for ordinal in [0u32, 1, 5, 255, 256, 70000] {
        assert_eq!(index_form_output(0xDEAD_BEEF, 0, 4, false, 0, Some(ordinal)), ordinal);
        assert_eq!(index_form_output(0xDEAD_BEEF, 0, 4, true, ordinal, Some(ordinal)), u32::MAX);
    }
}

/// The 32-bit custom compare (`ARGS_INDEX_DELTA`): with the rebase `C + 1` the element equal to the compare value `C` is the restart index, every other
/// element (the all-ones one included) is a different non-restart value, and the draw's vertex offset `C + 1` gives back the element exactly (the sum
/// wraps in 32 bits like Vulkan's `vertexOffset`).
#[test]
fn index_form_rebase_keeps_every_32_bit_element_exact_and_makes_only_the_compare_value_a_restart() {
    for compare in [0u32, 1, 0x1234_5678, 0x7FFF_FFFF, 0x8000_0000, 0xFFFF_FFFD, 0xFFFF_FFFE] {
        let delta = compare.wrapping_add(1);
        for element in [0u32, 1, 2, compare.wrapping_sub(1), compare, compare.wrapping_add(1), 0x7FFF_FFFF, 0x8000_0000, 0xFFFF_FFFE, u32::MAX] {
            let out = index_form_output_rebased(element, 0, 4, true, compare, None, delta);
            if element == compare {
                assert_eq!(out, u32::MAX, "compare {compare:#x}");
            } else {
                assert_ne!(out, u32::MAX, "compare {compare:#x} element {element:#x}");
                assert_eq!(out.wrapping_add(delta), element, "compare {compare:#x} element {element:#x}");
            }
        }
    }
    // Must change nothing: no rebase is the plain form.
    for element in [0u32, 5, u32::MAX] {
        assert_eq!(index_form_output_rebased(element, 0, 4, true, 9, None, 0), index_form_output(element, 0, 4, true, 9, None));
    }
}

/// The walking forms on the CPU: a line loop closes every restart-delimited segment of two or more elements on its own first element (the last one
/// too), a segment of one element has no line, a restart stays a restart and the rest is padding; a rectangle list keeps the complete groups of
/// three of a segment and drops the incomplete one at a restart.
#[test]
fn index_walk_closes_each_loop_segment_and_keeps_only_complete_rectangles() {
    let r: u32 = 0xFF;
    let m = u32::MAX;
    // 5 6 7 | 8 | 9 10 -> (5 6 7 5) r (8) r (9 10 9)
    assert_eq!(index_walk_cpu(&[5, 6, 7, r, 8, r, 9, 10], r, 0, 13, true), vec![5, 6, 7, 5, m, 8, m, 9, 10, 9, m, m, m]);
    // Two elements make the shortest loop; a lone element and an empty segment make nothing but the restart.
    assert_eq!(index_walk_cpu(&[1, 2], r, 0, 3, true), vec![1, 2, 1]);
    assert_eq!(index_walk_cpu(&[r, r, 3, r], r, 0, 6, true), vec![m, m, 3, m, m, m]);
    // The rebase applies to every element and the closing one.
    assert_eq!(index_walk_cpu(&[10, 11, 12], r, 10, 4, true), vec![0, 1, 2, 0]);
    // Rectangles: 1 2 3 4 | 5 6 7 8 9 -> (1 2 3) (5 6 7), padded with zero groups; nothing of an incomplete one.
    assert_eq!(index_walk_cpu(&[1, 2, 3, 4, r, 5, 6, 7, 8, 9], r, 0, 9, false), vec![1, 2, 3, 5, 6, 7, 0, 0, 0]);
    assert_eq!(index_walk_cpu(&[1, 2, r, 3, 4, 5], r, 0, 6, false), vec![3, 4, 5, 0, 0, 0]);
    assert_eq!(index_walk_cpu(&[1, 2, 3], r, 0, 3, false), vec![1, 2, 3]);
}

/// The scanning form (many jobs, a prefix sum over the restarts) writes exactly what the serial walk writes, for every length, every restart pattern and
/// every block count: the same output slot for slot (a direct draw, with its padding), and, for an indirect record (no padding), the same first `T` slots and
/// the count `T`; the blocks may be more than the elements and a range may be empty.
#[test]
fn index_scan_is_the_serial_walk_for_every_block_count() {
    let mut seed = 0x1234_5678_9ABC_DEF1u64;
    let mut next = move |m: u32| {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((seed >> 33) as u32) % m
    };
    let r = 0xFFFF_u32;
    for lines in [true, false] {
        for case in 0..400u32 {
            let n = (next(70) + u32::from(case % 7 == 0) * next(300)) as usize;
            let density = 1 + next(6);
            let elems: Vec<u32> = (0..n).map(|_| if next(density + 1) == 0 { r } else { next(1000) }).collect();
            let delta = if case % 3 == 0 { 0 } else { next(50) };
            let cap = if lines { n + n / 2 } else { n / 3 * 3 };
            let walk = index_walk_cpu(&elems, r, delta, cap, lines);
            for blocks in [1u32, 2, 3, 5, 8, 17, 64, 100] {
                let (padded, t) = index_scan_cpu(&elems, r, delta, blocks, cap, lines, true, 0xDEAD);
                assert_eq!(padded, walk, "lines {lines} n {n} blocks {blocks} elems {elems:?}");
                let (record, t2) = index_scan_cpu(&elems, r, delta, blocks, cap, lines, false, 0xDEAD);
                assert_eq!(t, t2);
                assert_eq!(&record[..t as usize], &walk[..t as usize]);
                assert!(record[t as usize..].iter().all(|&x| x == 0xDEAD), "no slot past T is written");
                assert!(walk[t as usize..].iter().all(|&x| x == if lines { u32::MAX } else { 0 }), "the serial walk pads after T");
            }
        }
    }
    // An empty range: nothing, with any blocks.
    assert_eq!(index_scan_cpu(&[], r, 0, 4, 0, true, true, 0), (vec![], 0));
}

#[test]
fn draw_argument_selection_retains_each_count_boundary() {
    for count in [0, 1, 20, u32::MAX] {
        for runtime in [None, Some(0), Some(1), Some(19), Some(20), Some(21), Some(u32::MAX)] {
            let selected = selected_draw_arguments(count, runtime);
            let want = runtime.map_or(count, |word| word.min(count));
            assert_eq!(selected.count(), want);
            let branch = if want == 0 { DrawArgumentOrdinalBranch::Exit } else { DrawArgumentOrdinalBranch::Enter };
            assert_eq!(selected.branch(), branch);
        }
    }
}

/// WhatIf's command-time descriptor snapshot. It uses the native chain
/// evaluator with the supplied proved run table, and writes only private
/// raw words and one status per word. It has no binding-key or refusal-ring use.
pub fn desc_resolve_probe() -> Vec<u32> {
    build_desc_resolve::<false, false, true, false>(None).expect("descriptor readback kernel")
}

/// The value of one index-form output (`ARGS_FORM_INDEX`), on the CPU: the same arithmetic the kernel does, for the tests. `word` is the aligned
/// 32-bit word that holds the element, `addr_low` the low bits of the element's byte address, `width` its width in bytes (1, 2 or 4), `restart` and
/// `reset` the compare, `generated` the ordinal of a generated index (no source).
pub fn index_form_output(word: u32, addr_low: u32, width: u32, restart: bool, reset: u32, generated: Option<u32>) -> u32 {
    index_form_output_rebased(word, addr_low, width, restart, reset, generated, 0)
}

/// [`index_form_output`] with the rebase: an output that is not the restart index is the element minus `delta` (wrapping).
pub fn index_form_output_rebased(word: u32, addr_low: u32, width: u32, restart: bool, reset: u32, generated: Option<u32>, delta: u32) -> u32 {
    let raw = match generated {
        Some(ordinal) => ordinal,
        None => {
            let mask = match width {
                1 => 0xFF,
                2 => 0xFFFF,
                _ => u32::MAX,
            };
            (word >> ((addr_low & 3) * 8)) & mask
        }
    };
    if restart && raw == reset { u32::MAX } else { raw.wrapping_sub(delta) }
}

/// One output of the index form (`ARGS_FORM_INDEX`): `i` is the output's place in the job, `d` its address, `s` the address of source element `i`
/// (`src` + `i` * width), `scratch` a function variable. See [`index_form_output`] for what it computes.
#[allow(clippy::too_many_arguments)]
fn index_record(k: &mut K, job: Word, flags: Word, src: Word, sstride: Word, s: Word, d: Word, i: Word, scratch: Word) -> Rr<()> {
    let zero = k.c(0);
    let reset = k.ld_at(job, 4 * u64::from(ARGS_INDEX_RESET))?;
    let elems = k.ld_at(job, 4 * u64::from(ARGS_INDEX_SRC_ELEMS))?;
    let first = k.ld_at(job, 4 * u64::from(ARGS_INDEX_FIRST))?;
    let ordinal = k.add(first, i)?;
    let f_gen = k.mask(flags, ARGS_INDEX_GENERATE)?;
    let generate = k.ne(f_gen, zero)?;
    let f_restart = k.mask(flags, ARGS_INDEX_RESTART)?;
    let restart = k.ne(f_restart, zero)?;
    let f_append = k.mask(flags, ARGS_INDEX_APPEND_FIRST)?;
    let append = k.ne(f_append, zero)?;
    let at_end = k.eq(ordinal, elems)?;
    let closing = k.and(append, at_end)?;
    k.if_else(
        generate,
        |k| {
            // A generated closing output (a line loop of a draw that is not indexed) is vertex 0 again; every other one is its own ordinal.
            let z = k.c(0);
            let g = k.b.select(k.u32t, None, closing, z, ordinal)?;
            k.put32(scratch, g)
        },
        |k| {
            // The closing output reads element 0: the base is `src` less the first ordinal's bytes (the job's `src` is element `first`).
            let first64 = k.b.u_convert(k.u64t, None, first)?;
            let w64 = k.b.u_convert(k.u64t, None, sstride)?;
            let back = k.b.i_mul(k.u64t, None, first64, w64)?;
            let base = k.b.i_sub(k.u64t, None, src, back)?;
            let from = k.b.select(k.u64t, None, closing, base, s)?;
            let not3 = k.k64(!3u64);
            let word_at = k.b.bitwise_and(k.u64t, None, from, not3)?;
            let word = k.ld(word_at)?;
            let low = k.lo(from)?;
            let low = k.mask(low, 3)?;
            let eight = k.c(8);
            let shift = k.b.i_mul(k.u32t, None, low, eight)?;
            let raw = k.b.shift_right_logical(k.u32t, None, word, shift)?;
            let (one, two) = (k.c(1), k.c(2));
            let (m8, m16, m32) = (k.c(0xFF), k.c(0xFFFF), k.c(u32::MAX));
            let is1 = k.eq(sstride, one)?;
            let is2 = k.eq(sstride, two)?;
            let wide = k.b.select(k.u32t, None, is2, m16, m32)?;
            let mask = k.b.select(k.u32t, None, is1, m8, wide)?;
            let v = k.b.bitwise_and(k.u32t, None, raw, mask)?;
            k.put32(scratch, v)
        },
    )?;
    let v = k.get32(scratch)?;
    let same = k.eq(v, reset)?;
    let hit = k.and(restart, same)?;
    let ones = k.c(u32::MAX);
    // The rebase (`ARGS_INDEX_DELTA`): 0 for an 8 or 16-bit range, the compare value plus one for a 32-bit custom compare.
    let delta = k.ld_at(job, 4 * u64::from(ARGS_INDEX_DELTA))?;
    let moved = k.b.i_sub(k.u32t, None, v, delta)?;
    let out = k.b.select(k.u32t, None, hit, ones, moved)?;
    k.st(d, out)
}

/// The element at byte address `from` (a 64-bit value) of width `sstride` (1, 2 or 4), zero extended: the word that holds it, shifted and masked.
fn index_element(k: &mut K, from: Word, sstride: Word) -> Rr<Word> {
    let not3 = k.k64(!3u64);
    let word_at = k.b.bitwise_and(k.u64t, None, from, not3)?;
    let word = k.ld(word_at)?;
    let low = k.lo(from)?;
    let low = k.mask(low, 3)?;
    let eight = k.c(8);
    let shift = k.b.i_mul(k.u32t, None, low, eight)?;
    let raw = k.b.shift_right_logical(k.u32t, None, word, shift)?;
    let (one, two) = (k.c(1), k.c(2));
    let (m8, m16, m32) = (k.c(0xFF), k.c(0xFFFF), k.c(u32::MAX));
    let is1 = k.eq(sstride, one)?;
    let is2 = k.eq(sstride, two)?;
    let wide = k.b.select(k.u32t, None, is2, m16, m32)?;
    let mask = k.b.select(k.u32t, None, is1, m8, wide)?;
    k.b.bitwise_and(k.u32t, None, raw, mask)
}

/// One output slot of the walking index form: `value` goes to slot `w` of the block when the slot is inside the job's `count` slots (a slot past it is
/// never written), and the write position moves on.
fn walk_put(k: &mut K, blk: Word, count: Word, v_w: Word, value: Word) -> Rr<()> {
    let w = k.get32(v_w)?;
    let fits = k.b.u_less_than(k.bool_, None, w, count)?;
    k.if_(fits, |k| {
        let a = k.dw(blk, w)?;
        k.st(a, value)
    })?;
    let one = k.c(1);
    let next = k.add(w, one)?;
    k.put32(v_w, next)
}

/// The walking index form (`ARGS_INDEX_WALK_LOOP`, `ARGS_INDEX_WALK_RECT`): one invocation reads the source elements in order and writes the output
/// compacted, `count` slots (the rest of them padded). Every step reads one element and writes at most three words; the slots written never pass `count`.
/// `vars`: six function variables (write position, elements in the segment, the segment's first output, the two pending corners of a group, the source
/// ordinal). The line loop of a restart-delimited segment of two or more elements ends with the segment's first output again; the rectangle list drops
/// the incomplete group at a restart. See [`index_walk_cpu`] for the same arithmetic on the CPU.
#[allow(clippy::too_many_arguments)]
fn index_walk(k: &mut K, job: Word, flags: Word, src: Word, sstride: Word, blk: Word, count: Word, vars: [Word; 6]) -> Rr<()> {
    let [v_w, v_seg, v_first, v_p0, v_p1, v_i] = vars;
    let zero = k.c(0);
    let one = k.c(1);
    let two = k.c(2);
    let three = k.c(3);
    let ones = k.c(u32::MAX);
    let reset = k.ld_at(job, 4 * u64::from(ARGS_INDEX_RESET))?;
    let n = k.ld_at(job, 4 * u64::from(ARGS_INDEX_SRC_ELEMS))?;
    let delta = k.ld_at(job, 4 * u64::from(ARGS_INDEX_DELTA))?;
    let f_loop = k.mask(flags, ARGS_INDEX_WALK_LOOP)?;
    let is_loop = k.ne(f_loop, zero)?;
    for v in vars {
        k.put32(v, zero)?;
    }
    k.while_(
        |k| {
            let i = k.get32(v_i)?;
            k.b.u_less_than(k.bool_, None, i, n)
        },
        |k| {
            let i = k.get32(v_i)?;
            let i64_ = k.b.u_convert(k.u64t, None, i)?;
            let ss = k.b.u_convert(k.u64t, None, sstride)?;
            let off = k.b.i_mul(k.u64t, None, i64_, ss)?;
            let from = k.b.i_add(k.u64t, None, src, off)?;
            let e = index_element(k, from, sstride)?;
            let hit = k.eq(e, reset)?;
            k.if_else(
                hit,
                |k| {
                    k.if_(is_loop, |k| {
                        let seg = k.get32(v_seg)?;
                        let long = k.b.u_greater_than_equal(k.bool_, None, seg, two)?;
                        k.if_(long, |k| {
                            let f = k.get32(v_first)?;
                            walk_put(k, blk, count, v_w, f)
                        })?;
                        walk_put(k, blk, count, v_w, ones)
                    })?;
                    k.put32(v_seg, zero)
                },
                |k| {
                    let m = k.b.i_sub(k.u32t, None, e, delta)?;
                    let seg = k.get32(v_seg)?;
                    k.if_else(
                        is_loop,
                        |k| {
                            walk_put(k, blk, count, v_w, m)?;
                            let first_of_segment = k.eq(seg, zero)?;
                            k.if_(first_of_segment, |k| k.put32(v_first, m))
                        },
                        |k| {
                            let phase = k.b.u_mod(k.u32t, None, seg, three)?;
                            let is0 = k.eq(phase, zero)?;
                            let is1 = k.eq(phase, one)?;
                            k.if_else(is0, |k| k.put32(v_p0, m), |k| {
                                k.if_else(is1, |k| k.put32(v_p1, m), |k| {
                                    let p0 = k.get32(v_p0)?;
                                    let p1 = k.get32(v_p1)?;
                                    walk_put(k, blk, count, v_w, p0)?;
                                    walk_put(k, blk, count, v_w, p1)?;
                                    walk_put(k, blk, count, v_w, m)
                                })
                            })
                        },
                    )?;
                    let next = k.add(seg, one)?;
                    k.put32(v_seg, next)
                },
            )?;
            k.bump(v_i)
        },
    )?;
    // The last segment of a loop that no restart ended closes on its own first output too.
    k.if_(is_loop, |k| {
        let seg = k.get32(v_seg)?;
        let long = k.b.u_greater_than_equal(k.bool_, None, seg, two)?;
        k.if_(long, |k| {
            let f = k.get32(v_first)?;
            walk_put(k, blk, count, v_w, f)
        })
    })?;
    // The slots after the last output: restarts for the loop (a strip ends at a restart and a trailing restart draws nothing), zeros for the
    // rectangle list (a group of three equal corners has no area).
    k.while_(
        |k| {
            let w = k.get32(v_w)?;
            k.b.u_less_than(k.bool_, None, w, count)
        },
        |k| {
            let pad = k.b.select(k.u32t, None, is_loop, ones, zero)?;
            walk_put(k, blk, count, v_w, pad)
        },
    )
}

/// What [`index_walk`] writes, on the CPU, for the tests: `elems` are the source elements (already zero extended), `reset` the compare value,
/// `delta` the rebase, `slots` the output length, `lines` true for a line loop and false for a rectangle list.
pub fn index_walk_cpu(elems: &[u32], reset: u32, delta: u32, slots: usize, lines: bool) -> Vec<u32> {
    let mut out: Vec<u32> = Vec::new();
    let (mut seg, mut first, mut p0, mut p1) = (0u32, 0u32, 0u32, 0u32);
    for &e in elems {
        if e == reset {
            if lines {
                if seg >= 2 {
                    out.push(first);
                }
                out.push(u32::MAX);
            }
            seg = 0;
        } else {
            let m = e.wrapping_sub(delta);
            if lines {
                out.push(m);
                if seg == 0 {
                    first = m;
                }
            } else {
                match seg % 3 {
                    0 => p0 = m,
                    1 => p1 = m,
                    _ => out.extend([p0, p1, m]),
                }
            }
            seg += 1;
        }
    }
    if lines && seg >= 2 {
        out.push(first);
    }
    out.resize(slots.max(out.len()), if lines { u32::MAX } else { 0 });
    out.truncate(slots);
    out
}

/// The closing contribution `c(len)` of a segment of `len` elements that a restart ends (see [`ARGS_FORM_SCAN`]): a loop segment of two or more
/// elements is closed by one more index, a rectangle list segment makes `len / 3` complete rectangles. `is_loop` is a bool.
fn scan_contrib(k: &mut K, len: Word, is_loop: Word) -> Rr<Word> {
    let (zero, one, two, three) = (k.c(0), k.c(1), k.c(2), k.c(3));
    let long = k.b.u_greater_than_equal(k.bool_, None, len, two)?;
    let closing = k.b.select(k.u32t, None, long, one, zero)?;
    let groups = k.b.u_div(k.u32t, None, len, three)?;
    k.b.select(k.u32t, None, is_loop, closing, groups)
}

/// Element number `at` (absolute, in the draw's index range) of width `sstride` bytes, zero extended.
fn scan_elem(k: &mut K, src: Word, sstride: Word, at: Word) -> Rr<Word> {
    let a64 = k.b.u_convert(k.u64t, None, at)?;
    let w64 = k.b.u_convert(k.u64t, None, sstride)?;
    let off = k.b.i_mul(k.u64t, None, a64, w64)?;
    let from = k.b.i_add(k.u64t, None, src, off)?;
    index_element(k, from, sstride)
}

/// Writes `value` to slot `slot` of the record's region (`base` elements in, `cap` elements long) of the output at `out`; a slot past the region is
/// never written (it cannot be reached: the positions are proved below `cap`, this keeps a wrong range from writing outside its region).
fn scan_put(k: &mut K, out: Word, base: Word, cap: Word, slot: Word, value: Word) -> Rr<()> {
    let inside = k.b.u_less_than(k.bool_, None, slot, cap)?;
    k.if_(inside, |k| {
        let at = k.add(base, slot)?;
        let a = k.dw(out, at)?;
        k.st(a, value)
    })
}

/// The scanning index form ([`ARGS_FORM_SCAN`]): one job's cells of phase A (the block summaries) or phase B (the fold, then the block's output).
/// `v`: function variables. See [`index_scan_cpu`] for the same arithmetic on the CPU.
#[allow(clippy::too_many_arguments)]
fn index_scan(k: &mut K, job: Word, flags: Word, src: Word, sstride: Word, v: [Word; 24]) -> Rr<()> {
    let [v_cell, v_r, v_b, v_n, v_first, v_p0, v_p1, v_p, v_fr, v_lr, v_sa, v_seg, v_tot, v_j, v_sbseg, v_sbtot, v_sfseg, v_sftot, v_t, v_nrec, _v_bad, v_q, _v_x, _v_y] = v;
    let (zero, one, three) = (k.c(0), k.c(1), k.c(3));
    let none = k.c(ARGS_SCAN_NONE);
    let ones = k.c(u32::MAX);
    let reset = k.ld_at(job, 4 * u64::from(ARGS_INDEX_RESET))?;
    let delta = k.ld_at(job, 4 * u64::from(ARGS_INDEX_DELTA))?;
    let flag = |k: &mut K, bit: u32| -> Rr<Word> {
        let m = k.mask(flags, bit)?;
        k.ne(m, zero)
    };
    let is_loop = flag(k, ARGS_INDEX_WALK_LOOP)?;
    let write = flag(k, ARGS_SCAN_WRITE)?;
    let records = flag(k, ARGS_SCAN_RECORDS)?;
    let has_count = flag(k, ARGS_COUNT_WORD)?;
    let zero_vertex = flag(k, ARGS_ZERO_VERTEX)?;
    let zero_instance = flag(k, ARGS_ZERO_INSTANCE)?;
    let ld = |k: &mut K, d: u32| k.ld_at(job, 4 * u64::from(d));
    let (job_no, jobs, cells, blocks) = (ld(k, ARGS_SCAN_JOB)?, ld(k, ARGS_SCAN_JOBS)?, ld(k, ARGS_SCAN_CELLS)?, ld(k, ARGS_SCAN_BLOCKS)?);
    let (lo, hi) = (ld(k, ARGS_SCAN_SUMMARY)?, ld(k, ARGS_SCAN_SUMMARY + 1)?);
    let scratch = k.join(lo, hi)?;
    let (lo, hi) = (ld(k, ARGS_SCAN_OUT)?, ld(k, ARGS_SCAN_OUT + 1)?);
    let outb = k.join(lo, hi)?;
    let cap = ld(k, ARGS_SCAN_CAP)?;
    let (lo, hi) = (ld(k, ARGS_SCAN_RECORD_SRC)?, ld(k, ARGS_SCAN_RECORD_SRC + 1)?);
    let recs = k.join(lo, hi)?;
    let rstride = ld(k, ARGS_SCAN_RECORD_STRIDE)?;
    let (lo, hi) = (ld(k, ARGS_SCAN_DST_RECORDS)?, ld(k, ARGS_SCAN_DST_RECORDS + 1)?);
    let dstrec = k.join(lo, hi)?;
    let dstride = ld(k, ARGS_DST_STRIDE)?;
    let bound_elems = ld(k, ARGS_SCAN_INDEX_ELEMS)?;
    let direct_n = ld(k, ARGS_INDEX_SRC_ELEMS)?;
    // The records the draw uses: the packet's count, or the count word's value where that is less (the same selection as the record copy).
    let rcount = ld(k, ARGS_COUNT)?;
    k.put32(v_nrec, rcount)?;
    k.if_(has_count, |k| {
        let (cl, ch) = (k.ld_at(job, 4 * u64::from(ARGS_COUNT_SRC))?, k.ld_at(job, 4 * u64::from(ARGS_COUNT_SRC) + 4)?);
        let ca = k.join(cl, ch)?;
        let word = k.ld(ca)?;
        let n = select_draw_argument_count(word, rcount, |word, count| {
            let less = k.b.u_less_than(k.bool_, None, word, count)?;
            k.b.select(k.u32t, None, less, word, count)
        })?;
        k.put32(v_nrec, n)
    })?;
    k.put32(v_cell, job_no)?;
    k.while_(
        |k| {
            let c = k.get32(v_cell)?;
            k.b.u_less_than(k.bool_, None, c, cells)
        },
        |k| {
            let cell = k.get32(v_cell)?;
            let r = k.b.u_div(k.u32t, None, cell, blocks)?;
            let b = k.b.u_mod(k.u32t, None, cell, blocks)?;
            k.put32(v_r, r)?;
            k.put32(v_b, b)?;
            k.put32(v_n, zero)?;
            k.put32(v_first, zero)?;
            let nrec = k.get32(v_nrec)?;
            let valid = k.b.u_less_than(k.bool_, None, r, nrec)?;
            k.if_(valid, |k| {
                k.if_else(
                    records,
                    |k| {
                        let r64 = k.b.u_convert(k.u64t, None, r)?;
                        let s64 = k.b.u_convert(k.u64t, None, rstride)?;
                        let off = k.b.i_mul(k.u64t, None, r64, s64)?;
                        let a = k.b.i_add(k.u64t, None, recs, off)?;
                        let (w0, w2, w3, w4) = (k.ld_at(a, 0)?, k.ld_at(a, 8)?, k.ld_at(a, 12)?, k.ld_at(a, 16)?);
                        let indexed = k.eq(one, one)?;
                        // The record copy's own checks (a vertex or instance word the packet cannot carry, a range past the bound index buffer): such a
                        // record draws nothing, so it has no elements.
                        let mut checks = SpirvDrawArgs { kernel: k, zero };
                        let bad_v = draw_arg_zero(&mut checks, DrawArgField::Vertex, zero_vertex, w3)?.failed;
                        let bad_i = draw_arg_zero(&mut checks, DrawArgField::Instance, zero_instance, w4)?.failed;
                        let past = draw_arg_index(&mut checks, indexed, w2, w0, bound_elems)?.failed;
                        let bad = k.or(bad_v, bad_i)?;
                        let bad = k.or(bad, past)?;
                        let fine = k.b.logical_not(k.bool_, None, bad)?;
                        k.if_(fine, |k| {
                            k.put32(v_n, w0)?;
                            k.put32(v_first, w2)
                        })
                    },
                    |k| k.put32(v_n, direct_n),
                )
            })?;
            let n = k.get32(v_n)?;
            let first = k.get32(v_first)?;
            // The block: elements [p0, p1) of the range, L = ceil(n / B) of them.
            let bm1 = k.b.i_sub(k.u32t, None, blocks, one)?;
            let nb = k.add(n, bm1)?;
            let len_b = k.b.u_div(k.u32t, None, nb, blocks)?;
            let start = k.b.i_mul(k.u32t, None, b, len_b)?;
            let before_n = k.b.u_less_than(k.bool_, None, start, n)?;
            let p0 = k.b.select(k.u32t, None, before_n, start, n)?;
            let end = k.add(p0, len_b)?;
            let before_e = k.b.u_less_than(k.bool_, None, end, n)?;
            let p1 = k.b.select(k.u32t, None, before_e, end, n)?;
            k.put32(v_p0, p0)?;
            k.put32(v_p1, p1)?;
            let cell64 = k.b.u_convert(k.u64t, None, cell)?;
            let sixteen = k.k64(16);
            let soff = k.b.i_mul(k.u64t, None, cell64, sixteen)?;
            let slot = k.b.i_add(k.u64t, None, scratch, soff)?;
            k.if_else(
                write,
                |k| {
                    // Phase B. The fold over the record's blocks: segment start and contributions so far, the state before this block and after the last.
                    k.put32(v_seg, zero)?;
                    k.put32(v_tot, zero)?;
                    k.put32(v_sbseg, zero)?;
                    k.put32(v_sbtot, zero)?;
                    k.put32(v_j, zero)?;
                    let row = k.b.i_mul(k.u32t, None, r, blocks)?;
                    k.while_(
                        |k| {
                            let j = k.get32(v_j)?;
                            k.b.u_less_than(k.bool_, None, j, blocks)
                        },
                        |k| {
                            let j = k.get32(v_j)?;
                            let mine = k.eq(j, b)?;
                            k.if_(mine, |k| {
                                let (seg, tot) = (k.get32(v_seg)?, k.get32(v_tot)?);
                                k.put32(v_sbseg, seg)?;
                                k.put32(v_sbtot, tot)
                            })?;
                            let at = k.add(row, j)?;
                            let at64 = k.b.u_convert(k.u64t, None, at)?;
                            let sx = k.b.i_mul(k.u64t, None, at64, sixteen)?;
                            let sa_ = k.b.i_add(k.u64t, None, scratch, sx)?;
                            let (fr, lr, sa) = (k.ld_at(sa_, 0)?, k.ld_at(sa_, 4)?, k.ld_at(sa_, 8)?);
                            let some = k.ne(fr, none)?;
                            k.if_(some, |k| {
                                let seg = k.get32(v_seg)?;
                                let len = k.b.i_sub(k.u32t, None, fr, seg)?;
                                let c = scan_contrib(k, len, is_loop)?;
                                let tot = k.get32(v_tot)?;
                                let tot = k.add(tot, c)?;
                                let tot = k.add(tot, sa)?;
                                k.put32(v_tot, tot)?;
                                let next = k.add(lr, one)?;
                                k.put32(v_seg, next)
                            })?;
                            k.bump(v_j)
                        },
                    )?;
                    let (seg, tot) = (k.get32(v_seg)?, k.get32(v_tot)?);
                    k.put32(v_sfseg, seg)?;
                    k.put32(v_sftot, tot)?;
                    // The block's output.
                    let (sbseg, sbtot) = (k.get32(v_sbseg)?, k.get32(v_sbtot)?);
                    k.put32(v_seg, sbseg)?;
                    k.put32(v_tot, sbtot)?;
                    k.put32(v_p, p0)?;
                    let base = k.b.i_mul(k.u32t, None, r, cap)?;
                    k.while_(
                        |k| {
                            let p = k.get32(v_p)?;
                            k.b.u_less_than(k.bool_, None, p, p1)
                        },
                        |k| {
                            let p = k.get32(v_p)?;
                            let at = k.add(first, p)?;
                            let e = scan_elem(k, src, sstride, at)?;
                            let hit = k.eq(e, reset)?;
                            k.if_else(
                                hit,
                                |k| {
                                    let (seg, tot) = (k.get32(v_seg)?, k.get32(v_tot)?);
                                    let len = k.b.i_sub(k.u32t, None, p, seg)?;
                                    let c = scan_contrib(k, len, is_loop)?;
                                    k.if_(is_loop, |k| {
                                        let slot = k.add(p, tot)?;
                                        let closes = k.ne(c, zero)?;
                                        k.if_else(
                                            closes,
                                            |k| {
                                                let at = k.add(first, seg)?;
                                                let f = scan_elem(k, src, sstride, at)?;
                                                let f = k.b.i_sub(k.u32t, None, f, delta)?;
                                                scan_put(k, outb, base, cap, slot, f)?;
                                                let next = k.add(slot, one)?;
                                                scan_put(k, outb, base, cap, next, ones)
                                            },
                                            |k| scan_put(k, outb, base, cap, slot, ones),
                                        )
                                    })?;
                                    let tot = k.add(tot, c)?;
                                    k.put32(v_tot, tot)?;
                                    let next = k.add(p, one)?;
                                    k.put32(v_seg, next)
                                },
                                |k| {
                                    let (seg, tot) = (k.get32(v_seg)?, k.get32(v_tot)?);
                                    let m = k.b.i_sub(k.u32t, None, e, delta)?;
                                    k.if_else(
                                        is_loop,
                                        |k| {
                                            let slot = k.add(p, tot)?;
                                            scan_put(k, outb, base, cap, slot, m)
                                        },
                                        |k| {
                                            let off = k.b.i_sub(k.u32t, None, p, seg)?;
                                            let phase = k.b.u_mod(k.u32t, None, off, three)?;
                                            let two = k.c(2);
                                            let completes = k.eq(phase, two)?;
                                            k.if_(completes, |k| {
                                                let groups = k.b.u_div(k.u32t, None, off, three)?;
                                                let g = k.add(tot, groups)?;
                                                let at3 = k.b.i_mul(k.u32t, None, g, three)?;
                                                let prev = k.b.i_sub(k.u32t, None, at, one)?;
                                                let prev2 = k.b.i_sub(k.u32t, None, prev, one)?;
                                                let e1 = scan_elem(k, src, sstride, prev)?;
                                                let e2 = scan_elem(k, src, sstride, prev2)?;
                                                let e1 = k.b.i_sub(k.u32t, None, e1, delta)?;
                                                let e2 = k.b.i_sub(k.u32t, None, e2, delta)?;
                                                scan_put(k, outb, base, cap, at3, e2)?;
                                                let at3b = k.add(at3, one)?;
                                                scan_put(k, outb, base, cap, at3b, e1)?;
                                                let at3c = k.add(at3b, one)?;
                                                scan_put(k, outb, base, cap, at3c, m)
                                            })
                                        },
                                    )
                                },
                            )?;
                            k.bump(v_p)
                        },
                    )?;
                    // The output count T (every cell has it), the open segment's closing line (the last block), the record (the last block) and the
                    // padding of a direct draw's fixed count (every block, a share each).
                    let (sfseg, sftot) = (k.get32(v_sfseg)?, k.get32(v_sftot)?);
                    let open = k.b.i_sub(k.u32t, None, n, sfseg)?;
                    let tail = scan_contrib(k, open, is_loop)?;
                    let loop_total = {
                        let t = k.add(n, sftot)?;
                        k.add(t, tail)?
                    };
                    let rect_total = {
                        let g = k.add(sftot, tail)?;
                        k.b.i_mul(k.u32t, None, g, three)?
                    };
                    let total = k.b.select(k.u32t, None, is_loop, loop_total, rect_total)?;
                    k.put32(v_t, total)?;
                    let last = k.eq(b, bm1)?;
                    k.if_(last, |k| {
                        let closing = k.ne(tail, zero)?;
                        let wants = k.and(closing, is_loop)?;
                        k.if_(wants, |k| {
                            let at = k.add(first, sfseg)?;
                            let f = scan_elem(k, src, sstride, at)?;
                            let f = k.b.i_sub(k.u32t, None, f, delta)?;
                            let slot = k.add(n, sftot)?;
                            scan_put(k, outb, base, cap, slot, f)
                        })?;
                        k.if_(records, |k| {
                            let r64 = k.b.u_convert(k.u64t, None, r)?;
                            let d64 = k.b.u_convert(k.u64t, None, dstride)?;
                            let off = k.b.i_mul(k.u64t, None, r64, d64)?;
                            let rec = k.b.i_add(k.u64t, None, dstrec, off)?;
                            k.st(rec, total)?;
                            let at2 = k.at(rec, 8)?;
                            k.st(at2, base)
                        })
                    })?;
                    let direct = k.b.logical_not(k.bool_, None, records)?;
                    k.if_(direct, |k| {
                        let total = k.get32(v_t)?;
                        let first_pad = k.add(total, b)?;
                        k.put32(v_q, first_pad)?;
                        let pad = k.b.select(k.u32t, None, is_loop, ones, zero)?;
                        k.while_(
                            |k| {
                                let q = k.get32(v_q)?;
                                k.b.u_less_than(k.bool_, None, q, cap)
                            },
                            |k| {
                                let q = k.get32(v_q)?;
                                scan_put(k, outb, base, cap, q, pad)?;
                                let next = k.add(q, blocks)?;
                                k.put32(v_q, next)
                            },
                        )
                    })
                },
                |k| {
                    // Phase A: the block's summary.
                    k.put32(v_fr, none)?;
                    k.put32(v_lr, none)?;
                    k.put32(v_sa, zero)?;
                    k.put32(v_p, p0)?;
                    k.while_(
                        |k| {
                            let p = k.get32(v_p)?;
                            k.b.u_less_than(k.bool_, None, p, p1)
                        },
                        |k| {
                            let p = k.get32(v_p)?;
                            let at = k.add(first, p)?;
                            let e = scan_elem(k, src, sstride, at)?;
                            let hit = k.eq(e, reset)?;
                            k.if_(hit, |k| {
                                let fr = k.get32(v_fr)?;
                                let is_first = k.eq(fr, none)?;
                                k.if_else(
                                    is_first,
                                    |k| k.put32(v_fr, p),
                                    |k| {
                                        let lr = k.get32(v_lr)?;
                                        let gap = k.b.i_sub(k.u32t, None, p, lr)?;
                                        let len = k.b.i_sub(k.u32t, None, gap, one)?;
                                        let c = scan_contrib(k, len, is_loop)?;
                                        let sa = k.get32(v_sa)?;
                                        let sa = k.add(sa, c)?;
                                        k.put32(v_sa, sa)
                                    },
                                )?;
                                k.put32(v_lr, p)
                            })?;
                            k.bump(v_p)
                        },
                    )?;
                    let (fr, lr, sa) = (k.get32(v_fr)?, k.get32(v_lr)?, k.get32(v_sa)?);
                    k.st(slot, fr)?;
                    let a4 = k.at(slot, 4)?;
                    k.st(a4, lr)?;
                    let a8 = k.at(slot, 8)?;
                    k.st(a8, sa)?;
                    let a12 = k.at(slot, 12)?;
                    k.st(a12, zero)
                },
            )?;
            let cell = k.get32(v_cell)?;
            let next = k.add(cell, jobs)?;
            k.put32(v_cell, next)
        },
    )
}

/// The scanning form on the CPU, for the tests: the output of cell (`record`, `block`) of phase B for a range of `elems` split into `blocks` blocks, applied
/// over a whole output of `cap` slots (every slot the cell writes), after the phase A summaries of every block. Returns `(output, total)`; slots no
/// cell writes keep `fill` (a direct draw's padding is written when `pad` is set, a record's is not).
pub fn index_scan_cpu(elems: &[u32], reset: u32, delta: u32, blocks: u32, cap: usize, lines: bool, pad: bool, fill: u32) -> (Vec<u32>, u32) {
    let n = elems.len() as u32;
    let contrib = |len: u32| if lines { u32::from(len >= 2) } else { len / 3 };
    let len_b = n.div_ceil(blocks);
    let block = |b: u32| {
        let p0 = (b * len_b).min(n);
        (p0, (p0 + len_b).min(n))
    };
    // Phase A.
    let summaries: Vec<(u32, u32, u32)> = (0..blocks)
        .map(|b| {
            let (p0, p1) = block(b);
            let (mut fr, mut lr, mut sa) = (u32::MAX, u32::MAX, 0);
            for p in p0..p1 {
                if elems[p as usize] == reset {
                    if fr == u32::MAX {
                        fr = p;
                    } else {
                        sa += contrib(p - lr - 1);
                    }
                    lr = p;
                }
            }
            (fr, lr, sa)
        })
        .collect();
    let mut out = vec![fill; cap];
    let mut put = |slot: u32, v: u32| {
        if (slot as usize) < cap {
            out[slot as usize] = v;
        }
    };
    let mut total_all = 0;
    for b in 0..blocks {
        // The fold.
        let (mut seg, mut tot) = (0u32, 0u32);
        let (mut sb_seg, mut sb_tot) = (0, 0);
        for (j, &(fr, lr, sa)) in summaries.iter().enumerate() {
            if j as u32 == b {
                (sb_seg, sb_tot) = (seg, tot);
            }
            if fr != u32::MAX {
                tot += contrib(fr - seg) + sa;
                seg = lr + 1;
            }
        }
        let (sf_seg, sf_tot) = (seg, tot);
        let (mut seg, mut tot) = (sb_seg, sb_tot);
        let (p0, p1) = block(b);
        for p in p0..p1 {
            let e = elems[p as usize];
            if e == reset {
                let c = contrib(p - seg);
                if lines {
                    if c != 0 {
                        put(p + tot, elems[seg as usize].wrapping_sub(delta));
                        put(p + tot + 1, u32::MAX);
                    } else {
                        put(p + tot, u32::MAX);
                    }
                }
                tot += c;
                seg = p + 1;
            } else {
                let m = e.wrapping_sub(delta);
                if lines {
                    put(p + tot, m);
                } else {
                    let off = p - seg;
                    if off % 3 == 2 {
                        let at = 3 * (tot + off / 3);
                        put(at, elems[p as usize - 2].wrapping_sub(delta));
                        put(at + 1, elems[p as usize - 1].wrapping_sub(delta));
                        put(at + 2, m);
                    }
                }
            }
        }
        let tail = contrib(n - sf_seg);
        let total = if lines { n + sf_tot + tail } else { 3 * (sf_tot + tail) };
        total_all = total;
        if b == blocks - 1 && lines && tail != 0 {
            put(n + sf_tot, elems[sf_seg as usize].wrapping_sub(delta));
        }
        if pad {
            let mut q = total + b;
            while (q as usize) < cap {
                put(q, if lines { u32::MAX } else { 0 });
                q += blocks;
            }
        }
    }
    (out, total_all)
}

/// The args job's body (one invocation, the records of one command in a loop): copies each record to the engine ring and refuses,
/// by writing a record that draws or launches nothing, a record Vulkan would not accept or the game's packet says nothing for:
/// * a draw: `instanceCount` 0 for a record whose vertex word or first instance word is nonzero where the packet's location for
///   it is 0 (the word reaches no shader on the hardware: it is not a request the game made, so it is refused, never dropped),
///   and for an indexed record with `firstIndex + indexCount` past the elements of the index buffer the draw binds (Vulkan's
///   valid usage for vkCmdDrawIndexedIndirect);
/// * a dispatch: groups (x, y, z) 0 for a count above `maxComputeWorkGroupCount` (Vulkan's valid usage for
///   vkCmdDispatchIndirect); with thread dimensions the counts are the threads divided by the local size, rounded up.
/// The first failing record's code is the invocation's failure (the caller appends one HOLE entry); every failing record is zeroed.
/// With a count word the records copied are the first `min(count word, count)` and that number is written to the ring.
fn args_body(
    k: &mut K, job: Word, blk: Word, ai_v: Word, an_v: Word, w4v: Word, walk: [Word; 6], scan: [Word; 24], probe: Option<(Word, Word, [u32; 2])>,
) -> Rr<()> {
    let zero = k.c(0);
    let one = k.c(1);
    let form = k.ld_at(job, 4 * u64::from(ARGS_FORM))?;
    let count = k.ld_at(job, 4 * u64::from(ARGS_COUNT))?;
    let flags = k.ld_at(job, 4 * u64::from(ARGS_FLAGS))?;
    let (sl, sh) = (k.ld_at(job, 4 * u64::from(ARGS_SRC))?, k.ld_at(job, 4 * u64::from(ARGS_SRC) + 4)?);
    let src = k.join(sl, sh)?;
    let sstride = k.ld_at(job, 4 * u64::from(ARGS_SRC_STRIDE))?;
    let dstride = k.ld_at(job, 4 * u64::from(ARGS_DST_STRIDE))?;
    let index_elems = k.ld_at(job, 4 * u64::from(ARGS_INDEX_ELEMS))?;
    let f_count = k.mask(flags, ARGS_COUNT_WORD)?;
    let has_count = k.ne(f_count, zero)?;
    // A scanning job (`ARGS_FORM_SCAN`) reads the count word as the record copy does but never writes the destination count word: the copy job of the same
    // draw wrote it, and the scan job's destination word is 0 (a store there would be a device fault).
    let f_scan_flags = k.mask(flags, ARGS_SCAN_COUNT | ARGS_SCAN_WRITE)?;
    let is_scan = k.ne(f_scan_flags, zero)?;
    k.put32(an_v, count)?;
    k.if_(has_count, |k| {
        let (cl, ch) = (k.ld_at(job, 4 * u64::from(ARGS_COUNT_SRC))?, k.ld_at(job, 4 * u64::from(ARGS_COUNT_SRC) + 4)?);
        let ca = k.join(cl, ch)?;
        let word = k.ld(ca)?;
        let n = select_draw_argument_count(word, count, |word, count| {
            let less = k.b.u_less_than(k.bool_, None, word, count)?;
            k.b.select(k.u32t, None, less, word, count)
        })?;
        k.put32(an_v, n)?;
        let writes = k.b.logical_not(k.bool_, None, is_scan)?;
        k.if_(writes, |k| {
            let (dl, dh) = (k.ld_at(job, 4 * u64::from(ARGS_COUNT_DST))?, k.ld_at(job, 4 * u64::from(ARGS_COUNT_DST) + 4)?);
            let da = k.join(dl, dh)?;
            k.st(da, n)
        })
    })?;
    let f_zv = k.mask(flags, ARGS_ZERO_VERTEX)?;
    let zero_vertex = k.ne(f_zv, zero)?;
    let f_zi = k.mask(flags, ARGS_ZERO_INSTANCE)?;
    let zero_instance = k.ne(f_zi, zero)?;
    let f_td = k.mask(flags, ARGS_THREAD_DIMS)?;
    let thread_dims = k.ne(f_td, zero)?;
    let f_tw = k.mask(flags, ARGS_TAIL_WORD)?;
    let want_tail = k.ne(f_tw, zero)?;
    let empty_last = k.ld_at(job, 4 * u64::from(ARGS_EMPTY_LAST))?;
    let is_dispatch = {
        let c = k.c(ARGS_FORM_DISPATCH);
        k.eq(form, c)?
    };
    let is_indexed = {
        let c = k.c(ARGS_FORM_INDEXED);
        k.eq(form, c)?
    };
    // The vertex word every output record adds (`ARGS_ADD_VERTEX`): GE_INDX_OFFSET and the rebase of a 32-bit custom compare; 0 without the flag.
    let f_add = k.mask(flags, ARGS_ADD_VERTEX)?;
    let add_on = k.ne(f_add, zero)?;
    let add_v = k.ld_at(job, 4 * u64::from(ARGS_ADD_VALUE))?;
    let add_amt = k.b.select(k.u32t, None, add_on, add_v, zero)?;
    let f_close = k.mask(flags, ARGS_CLOSE_LOOP)?;
    let close = k.ne(f_close, zero)?;
    // The walking index forms are one invocation over their own slots: the record loop below then has nothing to do.
    let f_scan = k.mask(flags, ARGS_SCAN_COUNT | ARGS_SCAN_WRITE)?;
    let scanning = k.ne(f_scan, zero)?;
    let f_walk = k.mask(flags, ARGS_INDEX_WALK_LOOP | ARGS_INDEX_WALK_RECT)?;
    let walk_only = k.ne(f_walk, zero)?;
    let not_scanning = k.b.logical_not(k.bool_, None, scanning)?;
    let walking = k.and(walk_only, not_scanning)?;
    k.if_(walking, |k| {
        index_walk(k, job, flags, src, sstride, blk, count, walk)?;
        k.put32(an_v, zero)
    })?;
    // The scanning form: many jobs over a range of any length (and over the ranges of an indirect draw's records), in two phases.
    k.if_(scanning, |k| {
        index_scan(k, job, flags, src, sstride, scan)?;
        k.put32(an_v, zero)
    })?;
    k.put32(ai_v, zero)?;
    k.while_(
        |k| {
            let (i, n) = (k.get32(ai_v)?, k.get32(an_v)?);
            draw_argument_ordinal_selected(i, n, |i, n| k.b.u_less_than(k.bool_, None, i, n))
        },
        |k| {
            let i = k.get32(ai_v)?;
            let i64_ = k.b.u_convert(k.u64t, None, i)?;
            let ss = k.b.u_convert(k.u64t, None, sstride)?;
            let ds = k.b.u_convert(k.u64t, None, dstride)?;
            let so = k.b.i_mul(k.u64t, None, i64_, ss)?;
            let doff = k.b.i_mul(k.u64t, None, i64_, ds)?;
            let s = k.b.i_add(k.u64t, None, src, so)?;
            let d = k.b.i_add(k.u64t, None, blk, doff)?;
            k.if_else(
                is_dispatch,
                |k| {
                    let mut over = k.eq(zero, one)?;
                    let mut outs = Vec::new();
                    let mut tail_word = zero;
                    for j in 0..3u64 {
                        let w = k.ld_at(s, 4 * j)?;
                        let local = k.ld_at(job, 4 * (u64::from(ARGS_LOCAL) + j))?;
                        let limit = k.ld_at(job, 4 * (u64::from(ARGS_LIMITS) + j))?;
                        // Thread dimensions: (threads + local - 1) / local in 64 bits, as `ceil(threads / local)`.
                        let w64 = k.b.u_convert(k.u64t, None, w)?;
                        let l64 = k.b.u_convert(k.u64t, None, local)?;
                        let one64 = k.k64(1);
                        let lm1 = k.b.i_sub(k.u64t, None, l64, one64)?;
                        let num = k.b.i_add(k.u64t, None, w64, lm1)?;
                        let q = k.b.u_div(k.u64t, None, num, l64)?;
                        let q = k.lo(q)?;
                        let g = k.b.select(k.u32t, None, thread_dims, q, w)?;
                        // An axis whose last group has no threads (PARTIAL_TG_EN with a count of 0): one group less, never below 0.
                        let em = k.shr(empty_last, j as u32)?;
                        let em = k.mask(em, 1)?;
                        let em = k.ne(em, zero)?;
                        let (one_c, positive) = (k.c(1), { let z = zero; k.b.u_greater_than(k.bool_, None, g, z)? });
                        let em = k.and(em, positive)?;
                        let less = k.b.i_sub(k.u32t, None, g, one_c)?;
                        let g = k.b.select(k.u32t, None, em, less, g)?;
                        // VkDispatchIndirectCommand: "x must be less than or equal to"
                        // maxComputeWorkGroupCount[0], and likewise for y and z
                        // (VUIDs x-00417, y-00418, z-00419).
                        let o = k.b.u_greater_than(k.bool_, None, g, limit)?;
                        if let Some((record, enabled, bits)) = probe {
                            k.if_(enabled, |k| {
                                let raw_at = k.at(record, 32 + 4 * j)?;
                                let groups_at = k.at(record, 44 + 4 * j)?;
                                let arm_at = k.at(record, 72 + 4 * j)?;
                                let pass = k.c(bits[0]);
                                let fail = k.c(bits[1]);
                                let arm = k.b.select(k.u32t, None, o, fail, pass)?;
                                k.st(raw_at, w)?;
                                k.st(groups_at, g)?;
                                k.st(arm_at, arm)
                            })?;
                        }
                        over = k.or(over, o)?;
                        outs.push(g);
                        // The last group's thread count on this axis: the dimension in threads modulo the local size (10 bits, as the push word).
                        let rem = k.b.u_mod(k.u32t, None, w, local)?;
                        let at = k.c(ring_partial_bits() * j as u32);
                        let placed = k.b.shift_left_logical(k.u32t, None, rem, at)?;
                        tail_word = k.b.bitwise_or(k.u32t, None, tail_word, placed)?;
                    }
                    k.if_(over, |k| k.set_fail_first(CODE_ARGS_GROUPS_OVER_LIMIT))?;
                    // (With USE_THREAD_DIMENSIONS the dimension decides the last group: the registers' counts are not read, covcomp4.)
                    let refused = over;
                    for (j, g) in outs.into_iter().enumerate() {
                        let v = k.b.select(k.u32t, None, refused, zero, g)?;
                        let a = k.at(d, 4 * j as u64)?;
                        k.st(a, v)?;
                    }
                    k.if_(want_tail, |k| {
                        let (tl, th) = (k.ld_at(job, 4 * u64::from(ARGS_TAIL_DST))?, k.ld_at(job, 4 * u64::from(ARGS_TAIL_DST) + 4)?);
                        let ta = k.join(tl, th)?;
                        let v = k.b.select(k.u32t, None, refused, zero, tail_word)?;
                        k.st(ta, v)
                    })?;
                    Ok(())
                },
                |k| {
                    let index_form = {
                        let c = k.c(ARGS_FORM_INDEX);
                        k.eq(form, c)?
                    };
                    k.if_else(index_form, |k| index_record(k, job, flags, src, sstride, s, d, i, w4v), |k| {
                    let ids_form = {
                        let c = k.c(ARGS_FORM_IDS);
                        k.eq(form, c)?
                    };
                    k.if_else(
                        ids_form,
                        |k| {
                            // The multi-instanced draw's ids table: one record per instance, drawn alone with that instance id as its first
                            // instance (Vulkan, `VkDrawIndexedIndirectCommand`: indexCount, instanceCount, firstIndex, vertexOffset,
                            // firstInstance).
                            let id = k.ld_at(s, 0)?;
                            let index_count = k.ld_at(job, 4 * u64::from(ARGS_IDS_INDEX_COUNT))?;
                            for (j, v) in [index_count, one, zero, add_amt, id].into_iter().enumerate() {
                                let a = k.at(d, 4 * j as u64)?;
                                k.st(a, v)?;
                            }
                            Ok(())
                        },
                        |k| {
                    // The words of the record: (count, instances, first, [vertex offset,] first instance).
                    let w0 = k.ld_at(s, 0)?;
                    let w1 = k.ld_at(s, 4)?;
                    let w2 = k.ld_at(s, 8)?;
                    let w3 = k.ld_at(s, 12)?;
                    k.put32(w4v, zero)?;
                    k.if_(is_indexed, |k| {
                        let w4 = k.ld_at(s, 16)?;
                        k.put32(w4v, w4)
                    })?;
                    let w4 = k.get32(w4v)?;
                    let vertex_word = k.b.select(k.u32t, None, is_indexed, w3, w2)?;
                    let inst_word = k.b.select(k.u32t, None, is_indexed, w4, w3)?;
                    let mut predicates = SpirvDrawArgs { kernel: k, zero };
                    let bad_v = draw_arg_zero(&mut predicates, DrawArgField::Vertex, zero_vertex, vertex_word)?.failed;
                    let bad_i = draw_arg_zero(&mut predicates, DrawArgField::Instance, zero_instance, inst_word)?.failed;
                    let past = draw_arg_index(&mut predicates, is_indexed, w2, w0, index_elems)?.failed;
                    let (c_v, c_i, c_p) = (k.c(CODE_ARGS_VERTEX_WORD), k.c(CODE_ARGS_INSTANCE_WORD), k.c(CODE_ARGS_PAST_INDEX));
                    let code = k.b.select(k.u32t, None, past, c_p, zero)?;
                    let code = k.b.select(k.u32t, None, bad_i, c_i, code)?;
                    let code = k.b.select(k.u32t, None, bad_v, c_v, code)?;
                    let bad = k.ne(code, zero)?;
                    k.if_(bad, |k| {
                        let ok = k.clean()?;
                        k.if_(ok, |k| k.b.store(k.g_fail, code, None, []))
                    })?;
                    let inst = k.b.select(k.u32t, None, bad, zero, w1)?;
                    // The vertex word of the output: an indexed record's vertex offset (word 3) or a draw's first vertex (word 2) plus `add_amt`.
                    let w2a = k.add(w2, add_amt)?;
                    let w3a = k.add(w3, add_amt)?;
                    let o2 = k.b.select(k.u32t, None, is_indexed, w2, w2a)?;
                    let o3 = k.b.select(k.u32t, None, is_indexed, w3a, w3)?;
                    k.if_else(
                        close,
                        |k| {
                            // The closing line of an indirect line loop (`ARGS_CLOSE_LOOP`): an indexed record of the two indices (last, first) of this record.
                            let two = k.c(2);
                            let more = k.b.u_greater_than(k.bool_, None, w0, one)?;
                            let fine = k.b.logical_not(k.bool_, None, bad)?;
                            let live = k.and(more, fine)?;
                            let inst2 = k.b.select(k.u32t, None, live, w1, zero)?;
                            let first_index = k.b.i_mul(k.u32t, None, i, two)?;
                            for (j, v) in [two, inst2, first_index, add_amt, inst_word].into_iter().enumerate() {
                                let a = k.at(d, 4 * j as u64)?;
                                k.st(a, v)?;
                            }
                            let rec64 = k.b.u_convert(k.u64t, None, count)?;
                            let twenty = k.k64(20);
                            let eight = k.k64(8);
                            let past_records = k.b.i_mul(k.u64t, None, rec64, twenty)?;
                            let pair_base = k.b.i_add(k.u64t, None, blk, past_records)?;
                            let pair_off = k.b.i_mul(k.u64t, None, i64_, eight)?;
                            let pair = k.b.i_add(k.u64t, None, pair_base, pair_off)?;
                            let (p0, p1) = (k.at(pair, 0)?, k.at(pair, 4)?);
                            k.if_else(
                                live,
                                |k| {
                                    let one_ = k.c(1);
                                    let last = k.add(w2, w0)?;
                                    let last = k.b.i_sub(k.u32t, None, last, one_)?;
                                    k.if_else(
                                        is_indexed,
                                        |k| {
                                            let (bl, bh) = (k.ld_at(job, 4 * u64::from(ARGS_LOCAL))?, k.ld_at(job, 4 * u64::from(ARGS_LOCAL) + 4)?);
                                            let base = k.join(bl, bh)?;
                                            let width = k.ld_at(job, 4 * (u64::from(ARGS_LOCAL) + 2))?;
                                            let w64 = k.b.u_convert(k.u64t, None, width)?;
                                            let f64_ = k.b.u_convert(k.u64t, None, w2)?;
                                            let l64 = k.b.u_convert(k.u64t, None, last)?;
                                            let fo = k.b.i_mul(k.u64t, None, f64_, w64)?;
                                            let lo_ = k.b.i_mul(k.u64t, None, l64, w64)?;
                                            let fa = k.b.i_add(k.u64t, None, base, fo)?;
                                            let la = k.b.i_add(k.u64t, None, base, lo_)?;
                                            let vf = index_element(k, fa, width)?;
                                            let vl = index_element(k, la, width)?;
                                            k.st(p0, vl)?;
                                            k.st(p1, vf)
                                        },
                                        |k| {
                                            k.st(p0, last)?;
                                            k.st(p1, w2)
                                        },
                                    )
                                },
                                |k| {
                                    k.st(p0, zero)?;
                                    k.st(p1, zero)
                                },
                            )
                        },
                        |k| {
                            for (j, v) in [w0, inst, o2, o3].into_iter().enumerate() {
                                let a = k.at(d, 4 * j as u64)?;
                                k.st(a, v)?;
                            }
                            k.if_(is_indexed, |k| {
                                let a = k.at(d, 16)?;
                                k.st(a, w4)
                            })
                        },
                    )
                        },
                    )
                    })
                },
            )?;
            k.bump(ai_v)
        },
    )
}

/// Generate the same bounded append for either stream. A full canonical ring
/// has no bearing on the replay picture stream.
fn append_resolve_entry(k: &mut K, ring: Word, ps: [Word; 6]) -> Rr<()> {
    let (seq, queue) = (k.get32(k.g_seq)?, k.get32(k.g_queue)?);
    let cp = k.b.convert_u_to_ptr(k.p_dev, None, ring)?;
    let (scope, none) = (k.c(1), k.c(0));
    let one = k.c(1);
    let slot = k.b.atomic_i_add(k.u32t, None, cp, scope, none, one)?;
    let cap = k.ld_at(ring, 4)?;
    let room = k.b.u_less_than(k.bool_, None, slot, cap)?;
    let full = k.b.logical_not(k.bool_, None, room)?;
    k.if_(full, |k| {
        let a = k.at(ring, 8)?;
        let one = k.c(1);
        k.st(a, one)
    })?;
    k.if_(room, |k| {
        let s64 = k.b.u_convert(k.u64t, None, slot)?;
        let eb = k.k64(u64::from(crate::translate::ring::ENTRY_BYTES));
        let off = k.b.i_mul(k.u64t, None, s64, eb)?;
        let hb = k.k64(u64::from(crate::translate::ring::HEADER_BYTES));
        let off = k.b.i_add(k.u64t, None, off, hb)?;
        let entry = k.b.i_add(k.u64t, None, ring, off)?;
        // {seq, code, addr (low, high), detail (queue), kind, extra (low, high)}.
        for (i, v) in [seq, ps[1], ps[2], ps[3], queue, ps[0], ps[4], ps[5]].into_iter().enumerate() {
            let a = k.at(entry, 4 * i as u64)?;
            k.st(a, v)?;
        }
        Ok(())
    })?;
    Ok(())
}

fn build_desc_resolve<const PICTURES: bool, const TABLE_PROBE: bool, const PROBE: bool, const GUARDED: bool>(
    texture_bits: Option<[u32; 9]>,
) -> Rr<Vec<u32>> {
    use crate::translate::ring::{CODE_DESC_GPU_DST_SEL_ONE, CODE_DESC_GPU_IMAGE_UNREGISTERED, CODE_DESC_GPU_LAYOUT, CODE_DESC_GPU_REFUSED, CODE_DESC_GPU_SAMPLER_UNREGISTERED, CODE_DESC_GPU_SPEC_DIFFERS, CODE_DESC_GPU_UNMAPPED};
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
    let p_dev = b.type_pointer(None, StorageClass::PhysicalStorageBuffer, u32t);
    let n = RESOLVE_PC_DWORDS;
    let pc = b.type_struct(vec![u32t; n as usize]);
    b.decorate(pc, Decoration::Block, []);
    for k in 0..n {
        b.member_decorate(pc, k, Decoration::Offset, [Operand::LiteralBit32(4 * k)]);
    }
    let p_pc = b.type_pointer(None, StorageClass::PushConstant, pc);
    let p_pcu = b.type_pointer(None, StorageClass::PushConstant, u32t);
    let p_in = b.type_pointer(None, StorageClass::Input, v3);
    let p_priv = b.type_pointer(None, StorageClass::Private, u32t);
    let p_priv_arr_elem = p_priv;
    let eight = b.constant_bit32(u32t, 8);
    let arr = b.type_array(u32t, eight);
    let p_priv_arr = b.type_pointer(None, StorageClass::Private, arr);
    let gid_v = global(&mut b, p_in, StorageClass::Input);
    b.decorate(gid_v, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::GlobalInvocationId)]);
    let pcv = global(&mut b, p_pc, StorageClass::PushConstant);
    let g_fail = global(&mut b, p_priv, StorageClass::Private);
    let g_w = global(&mut b, p_priv_arr, StorageClass::Private);
    let (g_seq, g_queue) = (global(&mut b, p_priv, StorageClass::Private), global(&mut b, p_priv, StorageClass::Private));
    let (f_dev, f_rd32, f_rd64, f_eval, f_put, f_lookup) = (b.id(), b.id(), b.id(), b.id(), b.id(), b.id());
    let probe_address = if TABLE_PROBE {
        let ty = b.type_pointer(None, StorageClass::Private, u64t);
        Some(global(&mut b, ty, StorageClass::Private))
    } else {
        None
    };
    let mut k = K {
        b, void, bool_, u32t, u64t, p_dev, p_pcu, pcv, p_priv: p_priv_arr_elem, g_fail, g_w, g_seq, g_queue,
        c32: Default::default(), c64: Default::default(), f_dev, f_rd32, f_rd64, f_eval, f_put, f_lookup,
    };

    // ---- dev(g: u64, len: u64) -> u64: the device address of guest range [g, g + len), or 0 and the failure UNMAPPED.
    {
        let fty = k.b.type_function(u64t, [u64t, u64t]);
        k.b.begin_function(u64t, Some(f_dev), FunctionControl::NONE, fty)?;
        let g = k.b.function_parameter(u64t)?;
        let len = k.b.function_parameter(u64t)?;
        k.b.begin_block(None)?;
        let z64 = k.k64(0);
        let z = k.c(0);
        let res = k.var64(z64)?;
        let (lo_v, hi_v, ok) = (k.var32(z)?, k.var32(z)?, k.var32(z)?);
        let nruns = k.pc(9)?;
        k.put32(hi_v, nruns)?;
        let (rlo, rhi) = (k.pc(7)?, k.pc(8)?);
        let runs = k.join(rlo, rhi)?;
        // lo = the number of runs that start at or before g (a binary search over the sorted table).
        k.while_(
            |k| {
                let (l, h) = (k.get32(lo_v)?, k.get32(hi_v)?);
                k.b.u_less_than(k.bool_, None, l, h)
            },
            |k| {
                let (l, h) = (k.get32(lo_v)?, k.get32(hi_v)?);
                let s = k.add(l, h)?;
                let mid = k.shr(s, 1)?;
                let m64 = k.b.u_convert(k.u64t, None, mid)?;
                let rb = k.k64(u64::from(RESOLVE_RUN_DWORDS) * 4);
                let off = k.b.i_mul(k.u64t, None, m64, rb)?;
                let rec = k.b.i_add(k.u64t, None, runs, off)?;
                let start = k.ld64(rec)?;
                let le = k.b.u_less_than_equal(k.bool_, None, start, g)?;
                let one = k.c(1);
                let m1 = k.add(mid, one)?;
                let nl = k.b.select(k.u32t, None, le, m1, l)?;
                let nh = k.b.select(k.u32t, None, le, h, mid)?;
                k.put32(lo_v, nl)?;
                k.put32(hi_v, nh)
            },
        )?;
        let l = k.get32(lo_v)?;
        let zero = k.c(0);
        let some = k.b.u_greater_than(k.bool_, None, l, zero)?;
        k.if_(some, |k| {
            let one = k.c(1);
            let idx = k.b.i_sub(k.u32t, None, l, one)?;
            let i64_ = k.b.u_convert(k.u64t, None, idx)?;
            let rb = k.k64(u64::from(RESOLVE_RUN_DWORDS) * 4);
            let off = k.b.i_mul(k.u64t, None, i64_, rb)?;
            let rec = k.b.i_add(k.u64t, None, runs, off)?;
            let start = k.ld64(rec)?;
            let r8 = k.at(rec, 8)?;
            let end = k.ld64(r8)?;
            let r16 = k.at(rec, 16)?;
            let dev = k.ld64(r16)?;
            let want = k.b.i_add(k.u64t, None, g, len)?;
            let no_wrap = k.b.u_greater_than_equal(k.bool_, None, want, g)?;
            let fits = k.b.u_less_than_equal(k.bool_, None, want, end)?;
            let end48 = k.k64(1 << 48);
            let guest_address = k.b.u_less_than(k.bool_, None, g, end48)?;
            let guest_limit = k.b.u_less_than_equal(k.bool_, None, want, end48)?;
            let d = k.b.i_sub(k.u64t, None, g, start)?;
            let a = k.b.i_add(k.u64t, None, dev, d)?;
            let dev_end = k.b.i_add(k.u64t, None, a, len)?;
            let dev_base_ok = k.b.u_greater_than_equal(k.bool_, None, a, dev)?;
            let dev_end_ok = k.b.u_greater_than_equal(k.bool_, None, dev_end, a)?;
            let good = k.and(no_wrap, fits)?;
            let good = k.and(good, guest_address)?;
            let good = k.and(good, guest_limit)?;
            let good = k.and(good, dev_base_ok)?;
            let good = k.and(good, dev_end_ok)?;
            k.if_(good, |k| {
                k.b.store(res, a, None, [])?;
                let one = k.c(1);
                k.put32(ok, one)
            })
        })?;
        let okv = k.get32(ok)?;
        let z = k.c(0);
        let bad = k.eq(okv, z)?;
        k.if_(bad, |k| k.set_fail_first(CODE_DESC_GPU_UNMAPPED))?;
        let r = k.get64(res)?;
        k.b.ret_value(r)?;
        k.b.end_function()?;
    }

    // ---- rd32(g: u64) -> u32 and rd64(g: u64) -> u64: a guest word (or two) read through the run table.
    for (f, wide) in [(f_rd32, false), (f_rd64, true)] {
        let rty = if wide { u64t } else { u32t };
        let fty = k.b.type_function(rty, [u64t]);
        k.b.begin_function(rty, Some(f), FunctionControl::NONE, fty)?;
        let g = k.b.function_parameter(u64t)?;
        k.b.begin_block(None)?;
        let res = if wide {
            let z = k.k64(0);
            k.var64(z)?
        } else {
            let z = k.c(0);
            k.var32(z)?
        };
        let three = k.k64(3);
        let low = k.b.bitwise_and(k.u64t, None, g, three)?;
        let z64 = k.k64(0);
        let unaligned = k.b.i_not_equal(k.bool_, None, low, z64)?;
        k.if_else(
            unaligned,
            |k| k.set_fail_first(CODE_DESC_GPU_REFUSED),
            |k| {
                let len = k.k64(if wide { 8 } else { 4 });
                let d = k.b.function_call(k.u64t, None, k.f_dev, [g, len])?;
                let ok = k.clean()?;
                k.if_(ok, |k| {
                    let v = if wide { k.ld64(d)? } else { k.ld(d)? };
                    k.b.store(res, v, None, [])
                })
            },
        )?;
        let r = k.b.load(rty, None, res, None, [])?;
        k.b.ret_value(r)?;
        k.b.end_function()?;
    }

    // ---- eval(rec: u64) -> u64: one word record's value.
    {
        let fty = k.b.type_function(u64t, [u64t]);
        k.b.begin_function(u64t, Some(f_eval), FunctionControl::NONE, fty)?;
        let rec = k.b.function_parameter(u64t)?;
        k.b.begin_block(None)?;
        let z64 = k.k64(0);
        let zero = k.c(0);
        let acc = k.var64(z64)?;
        let i_v = k.var32(zero)?;
        let tag = k.ld(rec)?;
        let kind = k.mask(tag, 0xff)?;
        let nops = k.shr(tag, 8)?;
        let nops = k.mask(nops, 0xff)?;
        let align_ops = k.shr(tag, 16)?;
        let (blo, bhi) = (k.ld_at(rec, 4)?, k.ld_at(rec, 8)?);
        let base = k.join(blo, bhi)?;
        k.b.store(acc, base, None, [])?;
        let known = k.eq(kind, zero)?;
        k.if_else(
            known,
            |k| {
                let v = k.b.u_convert(k.u64t, None, blo)?;
                k.b.store(acc, v, None, [])
            },
            |k| {
                k.while_(
                    |k| {
                        let i = k.get32(i_v)?;
                        let more = k.b.u_less_than(k.bool_, None, i, nops)?;
                        let ok = k.clean()?;
                        k.and(more, ok)
                    },
                    |k| {
                        let i = k.get32(i_v)?;
                        let three = k.c(3);
                        let at = k.add(i, three)?;
                        let a = k.dw(rec, at)?;
                        let op = k.ld(a)?;
                        let code = k.shr(op, 30)?;
                        let v = k.mask(op, 0x3fff_ffff)?;
                        let v64 = k.b.u_convert(k.u64t, None, v)?;
                        let cur = k.get64(acc)?;
                        let sum = k.b.i_add(k.u64t, None, cur, v64)?;
                        let (c0, c1, c2) = (k.c(OP_DEREF64), k.c(OP_DEREF32), k.c(OP_LO));
                        let is0 = k.eq(code, c0)?;
                        let is1 = k.eq(code, c1)?;
                        let is2 = k.eq(code, c2)?;
                        k.if_else(
                            is0,
                            |k| {
                                // A pointer read from memory is an address the next op reads through (the host's `Guest::chain_ptr`): the one
                                // address rule of `pointer_decode`; bits 63:48 it gives no address stop the chain with the named refusal.
                                let r = k.b.function_call(k.u64t, None, k.f_rd64, [sum])?;
                                let (addr, canon, refused) = k.pointer_decode(r)?;
                                k.if_(refused, |k| k.set_fail_first(CODE_POINTER_HIGH_BITS))?;
                                let pcf = k.pc(13)?;
                                let bit = k.mask(pcf, 1)?;
                                let z = k.c(0);
                                let uses = k.ne(bit, z)?;
                                let counted = k.and(canon, uses)?;
                                k.if_(counted, |k| {
                                    let (kd, cd) = (k.c(crate::translate::ring::KIND_USE), k.c(USE_POINTER_CANONICAL));
                                    let (rl, rh) = (k.lo(r)?, k.hi(r)?);
                                    let z = k.c(0);
                                    k.b.function_call(k.void, None, k.f_put, [kd, cd, rl, rh, z, z])?;
                                    Ok(())
                                })?;
                                k.b.store(acc, addr, None, [])
                            },
                            |k| {
                                k.if_else(
                                    is1,
                                    |k| {
                                        let shifted = k.b.shift_right_logical(k.u32t, None, align_ops, i)?;
                                        let flag = k.mask(shifted, 1)?;
                                        let z = k.c(0);
                                        let align = k.ne(flag, z)?;
                                        let mask = k.k64(!3);
                                        let floor = k.b.bitwise_and(k.u64t, None, sum, mask)?;
                                        let at = k.b.select(k.u64t, None, align, floor, sum)?;
                                        let r = k.b.function_call(k.u32t, None, k.f_rd32, [at])?;
                                        if let Some(address) = probe_address {
                                            let clean = k.clean()?;
                                            k.if_(clean, |k| k.b.store(address, at, None, []))?;
                                        }
                                        let r = k.b.u_convert(k.u64t, None, r)?;
                                        k.b.store(acc, r, None, [])
                                    },
                                    |k| {
                                        k.if_else(
                                            is2,
                                            |k| {
                                                let m = k.k64(0xffff_ffff);
                                                let r = k.b.bitwise_and(k.u64t, None, sum, m)?;
                                                k.b.store(acc, r, None, [])
                                            },
                                            |k| {
                                                let s = k.k64(32);
                                                let r = k.b.shift_right_logical(k.u64t, None, sum, s)?;
                                                k.b.store(acc, r, None, [])
                                            },
                                        )
                                    },
                                )
                            },
                        )?;
                        k.bump(i_v)
                    },
                )
            },
        )?;
        let r = k.get64(acc)?;
        k.b.ret_value(r)?;
        k.b.end_function()?;
    }

    // ---- put(kind, code, addr (low, high), extra (low, high)): one entry in the refusal ring.
    {
        let fty = k.b.type_function(void, [u32t; 6]);
        k.b.begin_function(void, Some(f_put), FunctionControl::NONE, fty)?;
        let mut ps: Vec<Word> = Vec::new();
        for _ in 0..6 {
            ps.push(k.b.function_parameter(u32t)?);
        }
        k.b.begin_block(None)?;
        let (rlo, rhi) = (k.pc(3)?, k.pc(4)?);
        let ring = k.join(rlo, rhi)?;
        append_resolve_entry(&mut k, ring, [ps[0], ps[1], ps[2], ps[3], ps[4], ps[5]])?;
        k.b.ret()?;
        k.b.end_function()?;
    }

    if PROBE {
        let fty = k.b.type_function(void, []);
        let f = k.b.begin_function(void, None, FunctionControl::NONE, fty)?;
        k.b.begin_block(None)?;
        let g = k.b.load(v3, None, gid_v, None, [])?;
        let gx = k.b.composite_extract(u32t, None, g, [0])?;
        let (lo, hi) = (k.pc(0)?, k.pc(1)?);
        let header = k.join(lo, hi)?;
        let count = k.ld_at(header, 12)?;
        let inside = k.b.u_less_than(k.bool_, None, gx, count)?;
        k.if_(inside, |k| {
            let jobs = k.at(header, u64::from(RESOLVE_HEADER_DWORDS) * 4)?;
            let gx = k.b.u_convert(k.u64t, None, gx)?;
            let stride = k.k64(u64::from(RESOLVE_JOB_DWORDS) * 4);
            let off = k.b.i_mul(k.u64t, None, gx, stride)?;
            let job = k.b.i_add(k.u64t, None, jobs, off)?;
            let (lo, hi) = (k.ld_at(job, 8)?, k.ld_at(job, 12)?);
            let dst = k.join(lo, hi)?;
            let zero = k.c(0);
            let ready = k.c(1);
            for i in 0..8u64 {
                k.put32(k.g_fail, zero)?;
                let rec = k.at(job, 4 * (u64::from(RESOLVE_WORDS_AT) + i * u64::from(RESOLVE_WORD_DWORDS)))?;
                let bits = k.b.function_call(k.u64t, None, k.f_eval, [rec])?;
                let bits = k.lo(bits)?;
                let failure = k.get32(k.g_fail)?;
                let ok = k.eq(failure, zero)?;
                let status = k.b.select(k.u32t, None, ok, ready, failure)?;
                let marker = k.at(dst, 8 * i)?;
                k.st(marker, status)?;
                let word = k.at(dst, 8 * i + 4)?;
                k.st(word, bits)?;
            }
            Ok(())
        })?;
        k.b.ret()?;
        k.b.end_function()?;
        k.b.entry_point(ExecutionModel::GLCompute, f, "main", [gid_v]);
        k.b.execution_mode(f, ExecutionMode::LocalSize, [RESOLVE_LOCAL_SIZE, 1, 1]);
        return Ok(finish(k.b));
    }

    // ---- lookup(purpose) -> u64: the key table entry of the words in g_w and the purpose (0: none).
    {
        let fty = k.b.type_function(u64t, [u32t]);
        k.b.begin_function(u64t, Some(f_lookup), FunctionControl::NONE, fty)?;
        let purpose = k.b.function_parameter(u32t)?;
        k.b.begin_block(None)?;
        let init = k.c(0x811C_9DC5);
        let zero = k.c(0);
        let z64 = k.k64(0);
        let h_v = k.var32(init)?;
        let wi_v = k.var32(zero)?;
        let res = k.var64(z64)?;
        let n_v = k.var32(zero)?;
        let done_v = k.var32(zero)?;
        let pos_v = k.var32(zero)?;
        k.while_(
            |k| {
                let wi = k.get32(wi_v)?;
                let nine = k.c(9);
                k.b.u_less_than(k.bool_, None, wi, nine)
            },
            |k| {
                let wi = k.get32(wi_v)?;
                let seven = k.c(7);
                let lt8 = k.b.u_less_than_equal(k.bool_, None, wi, seven)?;
                let idx = k.b.select(k.u32t, None, lt8, wi, seven)?;
                let w = k.w(idx)?;
                let w = k.b.select(k.u32t, None, lt8, w, purpose)?;
                let mut h = k.get32(h_v)?;
                for j in 0..4u32 {
                    let byte = k.shr(w, 8 * j)?;
                    let byte = k.mask(byte, 0xff)?;
                    h = k.b.bitwise_xor(k.u32t, None, h, byte)?;
                    let prime = k.c(0x0100_0193);
                    h = k.b.i_mul(k.u32t, None, h, prime)?;
                }
                k.put32(h_v, h)?;
                k.bump(wi_v)
            },
        )?;
        let (klo, khi) = (k.pc(10)?, k.pc(11)?);
        let keys = k.join(klo, khi)?;
        let cap = k.pc(12)?;
        let one = k.c(1);
        let mask = k.b.i_sub(k.u32t, None, cap, one)?;
        let h = k.get32(h_v)?;
        let pos0 = k.b.bitwise_and(k.u32t, None, h, mask)?;
        k.put32(pos_v, pos0)?;
        let live = k.c(RESOLVE_KEY_LIVE);
        let want_tag = k.b.bitwise_or(k.u32t, None, live, purpose)?;
        k.while_(
            |k| {
                let n = k.get32(n_v)?;
                let more = k.b.u_less_than(k.bool_, None, n, cap)?;
                let d = k.get32(done_v)?;
                let z = k.c(0);
                let go = k.eq(d, z)?;
                k.and(more, go)
            },
            |k| {
                let pos = k.get32(pos_v)?;
                let p64 = k.b.u_convert(k.u64t, None, pos)?;
                let eb = k.k64(u64::from(RESOLVE_KEY_DWORDS) * 4);
                let off = k.b.i_mul(k.u64t, None, p64, eb)?;
                let e = k.b.i_add(k.u64t, None, keys, off)?;
                let tag = k.ld_at(e, 32)?;
                let mut all = k.eq(tag, want_tag)?;
                for j in 0..8u32 {
                    let kw = k.c(j);
                    let have = k.ld_at(e, 4 * u64::from(j))?;
                    let mine = k.w(kw)?;
                    let same = k.eq(have, mine)?;
                    all = k.and(all, same)?;
                }
                k.if_else(
                    all,
                    |k| {
                        k.b.store(res, e, None, [])?;
                        let one = k.c(1);
                        k.put32(done_v, one)
                    },
                    |k| {
                        let z = k.c(0);
                        let empty = k.eq(tag, z)?;
                        k.if_(empty, |k| {
                            let one = k.c(1);
                            k.put32(done_v, one)
                        })
                    },
                )?;
                let one = k.c(1);
                let np = k.add(pos, one)?;
                let np = k.b.bitwise_and(k.u32t, None, np, mask)?;
                k.put32(pos_v, np)?;
                k.bump(n_v)
            },
        )?;
        let r = k.get64(res)?;
        k.b.ret_value(r)?;
        k.b.end_function()?;
    }

    // ---- main
    let fty = k.b.type_function(void, []);
    let f = k.b.begin_function(void, None, FunctionControl::NONE, fty)?;
    k.b.begin_block(None)?;
    let zero = k.c(0);
    let z64 = k.k64(0);
    // Every function-scope variable of main is declared here, in the first block.
    let (ptr_v, dev_v, base_v) = (k.var64(z64)?, k.var64(z64)?, k.var64(z64)?);
    let (kv, kv2, size_v, lim_v, stride_v, slot_v, bind_v, i_v) = (k.var32(zero)?, k.var32(zero)?, k.var32(zero)?, k.var32(zero)?, k.var32(zero)?, k.var32(zero)?, k.var32(zero)?, k.var32(zero)?);
    let (entry_v, found_v) = (k.var64(z64)?, k.var64(z64)?);
    let (ai_v, an_v, w4_v) = (k.var32(zero)?, k.var32(zero)?, k.var32(zero)?);
    let walk_v = [k.var32(zero)?, k.var32(zero)?, k.var32(zero)?, k.var32(zero)?, k.var32(zero)?, k.var32(zero)?];
    let mut scan_vars = Vec::with_capacity(24);
    for _ in 0..24 {
        scan_vars.push(k.var32(zero)?);
    }
    let scan_v: [Word; 24] = scan_vars.try_into().expect("24 scan variables");
    // The address entry's range kind (`translate::ADDR_RANGE_UNCHECKED`): 1 for a V# that does not check the byte offset.
    let kind_v = k.var32(zero)?;
    let g = k.b.load(v3, None, gid_v, None, [])?;
    let gx = k.b.composite_extract(u32t, None, g, [0])?;
    // The batch header (written by the host before the submit, the count grows while the batch is open): `{groups, 1, 1, jobs}`;
    // the job records follow it.
    let (jlo, jhi) = (k.pc(0)?, k.pc(1)?);
    let header = k.join(jlo, jhi)?;
    let njobs = k.ld_at(header, 12)?;
    let inside = k.b.u_less_than(k.bool_, None, gx, njobs)?;
    k.if_(inside, |k| {
        let header_words = if PICTURES { RESOLVE_PICTURE_HEADER_DWORDS } else { RESOLVE_HEADER_DWORDS };
        let probe_words = if TABLE_PROBE { RESOLVE_PROBE_HEADER_DWORDS } else { 0 };
        let jobs = k.at(header, u64::from(header_words + probe_words) * 4)?;
        let gx64 = k.b.u_convert(k.u64t, None, gx)?;
        let jb = k.k64(u64::from(RESOLVE_JOB_DWORDS) * 4);
        let off = k.b.i_mul(k.u64t, None, gx64, jb)?;
        let job = k.b.i_add(k.u64t, None, jobs, off)?;
        let kind = k.ld(job)?;
        let nw = k.ld_at(job, 4)?;
        let (blo, bhi) = (k.ld_at(job, 8)?, k.ld_at(job, 12)?);
        let blk = k.join(blo, bhi)?;
        let out = k.ld_at(job, 16)?;
        let out2 = k.ld_at(job, 20)?;
        let expect = k.ld_at(job, 24)?;
        let purp = k.ld_at(job, 28)?;
        let flags = k.ld_at(job, 32)?;
        let ldoff = k.ld_at(job, 36)?;
        let (jseq, jqueue) = (k.ld_at(job, 40)?, k.ld_at(job, 44)?);
        let probe = if TABLE_PROBE {
            let (lo, hi) = (k.ld_at(job, 56)?, k.ld_at(job, 60)?);
            let address = k.join(lo, hi)?;
            let zero = k.k64(0);
            let enabled = k.b.i_not_equal(k.bool_, None, address, zero)?;
            Some((address, enabled))
        } else {
            None
        };
        k.put32(k.g_seq, jseq)?;
        k.put32(k.g_queue, jqueue)?;
        let zero = k.c(0);
        let z64 = k.k64(0);
        k.put32(k.g_fail, zero)?;
        let wbytes = u64::from(RESOLVE_WORDS_AT) * 4;
        let (fa_lo, fa_hi) = (k.ld_at(job, wbytes + 4)?, k.ld_at(job, wbytes + 8)?);
        let (kc_buf, kc_img, kc_smp, kc_load) = (k.c(JOB_BUFFER), k.c(JOB_IMAGE), k.c(JOB_SAMPLER), k.c(JOB_LOAD));
        let is_load = k.eq(kind, kc_load)?;
        let is_buf = k.eq(kind, kc_buf)?;
        let is_img = k.eq(kind, kc_img)?;
        let is_smp = k.eq(kind, kc_smp)?;
        let outcome = if GUARDED {
            let args_kind = k.c(JOB_ARGS);
            let is_args = k.eq(kind, args_kind)?;
            let binding = k.c(RESOLVE_BINDING_OUTCOME as u32);
            let arguments = k.c(RESOLVE_ARGUMENT_OUTCOME as u32);
            let offset = k.b.select(k.u32t, None, is_args, arguments, binding)?;
            let at = k.dw(job, offset)?;
            let (lo, hi) = (k.ld(at)?, k.ld_at(at, 4)?);
            let address = k.join(lo, hi)?;
            Some((address, k.ne(address, z64)?))
        } else {
            None
        };
        let use_flag = {
            let pcf = k.pc(13)?;
            let b = k.mask(pcf, 1)?;
            k.ne(b, zero)?
        };
        // The words (a load's pointer is a 64-bit value).
        k.put32(kv, zero)?;
        k.if_else(
            is_load,
            |k| {
                let rec = k.at(job, wbytes)?;
                let p = k.b.function_call(k.u64t, None, k.f_eval, [rec])?;
                k.b.store(ptr_v, p, None, [])
            },
            |k| {
                k.while_(
                    |k| {
                        let i = k.get32(kv)?;
                        let more = k.b.u_less_than(k.bool_, None, i, nw)?;
                        let ok = k.clean()?;
                        k.and(more, ok)
                    },
                    |k| {
                        let i = k.get32(kv)?;
                        let i64_ = k.b.u_convert(k.u64t, None, i)?;
                        let wb = k.k64(u64::from(RESOLVE_WORD_DWORDS) * 4);
                        let o = k.b.i_mul(k.u64t, None, i64_, wb)?;
                        let o = k.at(o, wbytes)?;
                        let rec = k.b.i_add(k.u64t, None, job, o)?;
                        if let Some(address) = probe_address {
                            let zero = k.k64(0);
                            k.b.store(address, zero, None, [])?;
                        }
                        let v = k.b.function_call(k.u64t, None, k.f_eval, [rec])?;
                        let v = k.lo(v)?;
                        k.set_w(i, v)?;
                        if let Some((record, enabled)) = probe {
                            let clean = k.clean()?;
                            let observed = k.and(enabled, clean)?;
                            k.if_(observed, |k| {
                                let data = k.at(record, 32)?;
                                let dst = k.dw(data, i)?;
                                k.st(dst, v)?;
                                let one = k.c(1);
                                let count = k.add(i, one)?;
                                let count_at = k.at(record, 12)?;
                                k.st(count_at, count)?;
                                let zero = k.c(0);
                                let first = k.eq(i, zero)?;
                                k.if_(first, |k| {
                                    let guest = k.get64(probe_address.expect("probe variant"))?;
                                    let (lo, hi) = (k.lo(guest)?, k.hi(guest)?);
                                    let lo_at = k.at(record, 24)?;
                                    let hi_at = k.at(record, 28)?;
                                    k.st(lo_at, lo)?;
                                    k.st(hi_at, hi)
                                })
                            })?;
                        }
                        k.bump(kv)
                    },
                )
            },
        )?;
        if let (Some(bits), Some((record, enabled))) = (texture_bits, probe) {
            let observed = k.and(is_img, enabled)?;
            k.if_(observed, |k| {
                // The successful native f_eval branches above advance the captured count.
                // A first word proves the dereference. A complete T# needs all eight words
                // (AMD RDNA2 ISA Table 45), even if the binding lookup later refuses it.
                let count = k.ld_at(record, 12)?;
                let reached = k.ne(count, zero)?;
                let eight = k.c(8);
                let complete = k.eq(count, eight)?;
                let address_ok = k.c(bits[3]);
                let address_fail = k.c(bits[4]);
                let words_ok = k.c(bits[5]);
                let words_fail = k.c(bits[6]);
                let address = k.b.select(k.u32t, None, reached, address_ok, address_fail)?;
                let words = k.b.select(k.u32t, None, complete, words_ok, words_fail)?;
                let mask = k.b.bitwise_or(k.u32t, None, address, words)?;
                let target = k.at(record, TABLE_RESOLVER_MARK_OFFSET)?;
                k.st(target, mask)
            })?;
        }
        // ---- the arguments of an indirect draw or dispatch: copied to the engine's ring, checked on the device
        let args_kind = k.c(JOB_ARGS);
        let is_args = k.eq(kind, args_kind)?;
        let args_probe = probe.zip(texture_bits).map(|((record, enabled), bits)| (record, enabled, [bits[7], bits[8]]));
        k.if_(is_args, |k| args_body(k, job, blk, ai_v, an_v, w4_v, walk_v, scan_v, args_probe))?;
        // ---- a buffer
        let ok = k.clean()?;
        let do_buf = k.and(is_buf, ok)?;
        k.if_(do_buf, |k| {
            let (c0, c1, c2, c3) = (k.c(0), k.c(1), k.c(2), k.c(3));
            let (w0, w1, w2, w3) = (k.w(c0)?, k.w(c1)?, k.w(c2)?, k.w(c3)?);
            let hi16 = k.mask(w1, 0xffff)?;
            let scalar_flag = k.mask(flags, JOB_BUFFER_SCALAR)?;
            let scalar = k.ne(scalar_flag, c0)?;
            let aligned_lo = k.mask(w0, !3)?;
            let lo = k.b.select(k.u32t, None, scalar, aligned_lo, w0)?;
            let base = k.join(lo, hi16)?;
            k.b.store(base_v, base, None, [])?;
            let st = k.shr(w1, 16)?;
            let stride = k.mask(st, 0x3fff)?;
            let shader_stride = k.b.select(k.u32t, None, scalar, c0, stride)?;
            k.put32(stride_v, shader_stride)?;
            let dsel = k.mask(w3, 0xfff)?;
            let fm = k.shr(w3, 12)?;
            let fmt = k.mask(fm, 0x7f)?;
            let at_ = k.shr(w3, 23)?;
            let add_tid = k.mask(at_, 1)?;
            let ob = k.shr(w3, 28)?;
            let oob = k.mask(ob, 3)?;
            // SWIZZLE_ENABLE is word 1 bit 31 (RDNA2 ISA 8.1.8, Table 37); bit 30, CACHE_SWIZZLE, "Optionally, swizzle texture cache TC L0 cache
            // banks" (the same table): a cache-bank choice that changes no address and no data, so it is read and not used.
            let sw = k.shr(w1, 31)?;
            let z = k.c(0);
            let one = k.c(1);
            let r_tid = k.ne(add_tid, z)?;
            let r_sw = k.ne(sw, z)?;
            let strided = k.ne(stride, z)?;
            // TYPE (word 3 bits 31:30, ISA Table 37 "Value == 0 for buffer") and the bits no source lists (word 3 bits 20:19 and 25): a V# the kernel
            // does not read as a buffer's. The first failure keeps its name (`set_fail_first`): TYPE, then the unlisted bits, then the fields refused above.
            let ty = k.shr(w3, 30)?;
            let r_type = k.ne(ty, z)?;
            let unl_mask = k.c(RESOLVE_V_UNLISTED_WORD3);
            let unl = k.b.bitwise_and(k.u32t, None, w3, unl_mask)?;
            let r_unl = k.ne(unl, z)?;
            // (covdesc2v2, COVDESC-0045, "decide only what executes": a scalar memory read reads base, stride and NUM_RECORDS only, "Other fields are
            // ignored" (RDNA2 ISA 7.2.1), so it refuses nothing here; a vector access to a V# whose TYPE or unlisted bits no source gives a result
            // binds an unbound resource (no records, like FORMAT 0 below) and marks the address entry's kind word (`ADDR_NOT_DECIDED_TYPE` and
            // `_WORDS`): the lane that runs an access through it names the refusal (`mem::name_undecided`). `resolve::buffer_record` is the CPU twin.)
            let vector0 = k.eq(scalar_flag, z)?;
            let und_type = k.and(r_type, vector0)?;
            let no_type = k.b.logical_not(k.bool_, None, r_type)?;
            let und_words = k.and(r_unl, no_type)?;
            let und_words = k.and(und_words, vector0)?;
            let undecided = k.or(und_type, und_words)?;
            if let Some((_, required)) = outcome {
                let bad_type = k.and(required, und_type)?;
                k.if_(bad_type, |k| k.set_fail_first(CODE_DESC_GPU_TYPE_NOT_BUFFER))?;
                let bad_words = k.and(required, und_words)?;
                k.if_(bad_words, |k| k.set_fail_first(CODE_DESC_GPU_WORDS_UNMAPPED))?;
            }
            // ADD_TID_ENABLE and SWIZZLE_ENABLE: a vector access reads them (RDNA2 ISA 8.1.5 "Swizzled Buffer Addressing"; the swizzled record below,
            // `fmtbuf::swizzled_bytes` is its CPU twin); a scalar read has no swizzled form and reads the linear bytes (ISA 7.2.1: "Scalar memory read
            // does not support swizzled buffers", other fields ignored).
            let swz = k.or(r_tid, r_sw)?;
            // FORMAT 0 (INVALID) is an unbound resource for the vector memory accesses (RDNA2 ISA 8.1.4, under Table 31: "that format has specific
            // meaning (unbound resource), and for that case the data format is not replaced by the instruction's implied data format"; 8.1.8:
            // "A resource set to all zeros acts as an unbound texture or buffer"): it holds no records, so every access is out of range (reads 0,
            // writes dropped) whatever spec the stored program was made for. NUM_RECORDS reads as 0 below, and the spec test is skipped. A scalar
            // read does not read the format. (`resolve::buffer_record` is the same rule on the CPU, `Vsharp::decode_bound`.)
            let fmt_zero = k.eq(fmt, z)?;
            let vector_read = k.eq(scalar_flag, z)?;
            let fmt_zero_or_undecided = k.or(fmt_zero, undecided)?;
            let unbound = k.and(fmt_zero_or_undecided, vector_read)?;
            let w2 = k.b.select(k.u32t, None, unbound, z, w2)?;
            let unpack_bit = k.mask(flags, JOB_BUFFER_UNPACKED)?;
            let unpack = k.ne(unpack_bit, z)?;
            k.if_(unpack, |k| {
                k.if_(scalar, |k| k.set_fail_first(CODE_DESC_GPU_REFUSED))?;
                k.if_(und_type, |k| k.set_fail_first(CODE_DESC_GPU_TYPE_NOT_BUFFER))?;
                k.if_(und_words, |k| k.set_fail_first(CODE_DESC_GPU_WORDS_UNMAPPED))?;
                // The shader already has the format. The device must prove its dword address and the
                // structured record's offset check. Other layouts still require a different proof.
                let occupied = k.ne(w2, z)?;
                k.if_(occupied, |k| {
                    let base_low = k.mask(lo, 3)?;
                    let stride_low = k.mask(stride, 3)?;
                    let misaligned = k.b.bitwise_or(k.u32t, None, base_low, stride_low)?;
                    let misaligned = k.ne(misaligned, z)?;
                    let not_structured = k.ne(oob, z)?;
                    let offset_past = k.b.u_greater_than_equal(k.bool_, None, ldoff, stride)?;
                    let bad_layout = k.or(swz, not_structured)?;
                    let bad_dword = k.or(misaligned, offset_past)?;
                    let bad = k.or(bad_layout, bad_dword)?;
                    k.if_(bad, |k| k.set_fail_first(CODE_DESC_GPU_REFUSED))
                })
            })?;
            // The spec the stored program was made for (the raw form is (0, 0)).
            let formatted = k.mask(flags, 1)?;
            let formatted = k.ne(formatted, z)?;
            let got_fmt = k.b.select(k.u32t, None, formatted, fmt, z)?;
            let got_sel = k.b.select(k.u32t, None, formatted, dsel, z)?;
            let exp_fmt = k.mask(expect, 0xff)?;
            let es = k.shr(expect, 8)?;
            let exp_sel = k.mask(es, 0xfff)?;
            let d1 = k.ne(got_fmt, exp_fmt)?;
            let d2 = k.ne(got_sel, exp_sel)?;
            let differs = k.or(d1, d2)?;
            let bound = k.b.logical_not(k.bool_, None, unbound)?;
            let differs = k.and(differs, bound)?;
            k.if_(differs, |k| k.set_fail_first(CODE_DESC_GPU_SPEC_DIFFERS))?;
            // A SEL_1 component reads 1 out of range (ISA Table 35 note 1); the translator's out-of-range read is 0: refused. The
            // resource's destination select is read only by BUFFER_LOAD_FORMAT_* and BUFFER_STORE_FORMAT_*; every other buffer
            // instruction takes the identity select (ISA 8.1.4, Table 31: "Dst_sel comes from the resource, but is ignored for
            // many operations"), so a program that does not read the V#'s format (`formatted` clear) is never refused for it.
            let mut any_one = k.eq(z, one)?;
            for j in 0..4u32 {
                let c = k.shr(dsel, 3 * j)?;
                let c = k.mask(c, 7)?;
                let is1 = k.eq(c, one)?;
                any_one = k.or(any_one, is1)?;
            }
            let any_one = k.and(any_one, formatted)?;
            k.if_(any_one, |k| k.set_fail_first(CODE_DESC_GPU_DST_SEL_ONE))?;
            // RDNA2 ISA §7.2.1 and Table 37: SMEM uses base, stride and
            // NUM_RECORDS. In Table 35, vector selects 1 and 2 require a
            // shader access proof unless NUM_RECORDS is zero.
            let index_only = k.eq(oob, one)?;
            let no_check = k.eq(oob, c2)?;
            let unchecked = k.or(index_only, no_check)?;
            // A swizzled or ADD_TID V# of select 3 has no byte bound from its count either (rule A checks the index, rule B the offset: Table 35):
            // like select 1 and 2 its range is the shader's proven reach (`fmtbuf::swizzled_bytes`).
            let oob_nonzero = k.ne(oob, z)?;
            let unchecked = k.b.select(k.bool_, None, swz, oob_nonzero, unchecked)?;
            let nonempty = k.ne(w2, z)?;
            let vector = k.eq(scalar_flag, z)?;
            let needs_proof = k.and(unchecked, nonempty)?;
            let needs_proof = k.and(needs_proof, vector)?;
            let access_flag = k.mask(flags, JOB_BUFFER_ACCESS)?;
            let no_proof = k.eq(access_flag, z)?;
            let unbounded = k.and(needs_proof, no_proof)?;
            k.if_(unbounded, |k| k.set_fail_first(CODE_DESC_GPU_BUFFER_UNBOUNDED))?;

            let st64 = k.b.u_convert(k.u64t, None, stride)?;
            let nr64 = k.b.u_convert(k.u64t, None, w2)?;
            let prod = k.b.i_mul(k.u64t, None, nr64, st64)?;
            let zs = k.eq(stride, z)?;
            let raw = k.eq(oob, c3)?;
            let raw = k.and(raw, vector)?;
            let bytes = k.or(zs, raw)?;
            let declared = k.b.select(k.u64t, None, bytes, nr64, prod)?;
            let proof_end = k.ld_at(job, 48)?;
            let proof_index = k.ld_at(job, 52)?;
            let index64 = k.b.u_convert(k.u64t, None, proof_index)?;
            let end64 = k.b.u_convert(k.u64t, None, proof_end)?;
            let scaled = k.b.i_mul(k.u64t, None, index64, st64)?;
            let reach = k.b.i_add(k.u64t, None, scaled, end64)?;
            let extent = k.b.select(k.u64t, None, needs_proof, reach, declared)?;
            // The bytes of a swizzled or ADD_TID V# (`fmtbuf::swizzled_bytes` with the job's reach as the highest index, the highest offset plus the
            // SGPR offset as the VGPR offset and 64 lanes): RDNA2 ISA 8.1.5, `(index_msb * stride + offset_msb * 4) * index_stride + index_lsb * 4 +
            // offset_lsb` for SWIZZLE_ENABLE and `stride * index + offset` for ADD_TID alone, the thread id added to the index.
            let o0 = k.eq(oob, z)?;
            let o3 = k.eq(oob, c3)?;
            let (one64, k15, k63, z64s) = (k.k64(1), k.k64(15), k.k64(63), k.k64(0));
            let ic = k.shr(w3, 21)?;
            let ic = k.mask(ic, 3)?;
            let ic = k.b.u_convert(k.u64t, None, ic)?;
            let k3 = k.k64(3);
            let sh = k.b.i_add(k.u64t, None, ic, k3)?;
            let has = k.b.logical_not(k.bool_, None, no_proof)?;
            let tid64 = k.b.select(k.u64t, None, r_tid, k63, z64s)?;
            let nrm1 = k.b.i_sub(k.u64t, None, nr64, one64)?;
            let it = k.b.i_add(k.u64t, None, index64, tid64)?;
            let lt = k.b.u_less_than(k.bool_, None, it, nrm1)?;
            let i_cap = k.b.select(k.u64t, None, lt, it, nrm1)?;
            let rule_a = k.and(r_sw, strided)?;
            let rule_a = k.and(rule_a, o3)?;
            let o1 = k.eq(oob, one)?;
            let i3 = k.b.select(k.u64t, None, rule_a, i_cap, it)?;
            let i12 = k.b.select(k.u64t, None, o1, i_cap, it)?;
            let i0 = k.b.select(k.u64t, None, has, i_cap, nrm1)?;
            let o2 = k.eq(oob, c2)?;
            let is12 = k.or(o1, o2)?;
            let imax = k.b.select(k.u64t, None, is12, i12, i3)?;
            let imax = k.b.select(k.u64t, None, o0, i0, imax)?;
            let min64 = |k: &mut K, a: Word, b: Word| -> Rr<Word> {
                let lt = k.b.u_less_than(k.bool_, None, a, b)?;
                k.b.select(k.u64t, None, lt, a, b)
            };
            let st15 = k.b.i_add(k.u64t, None, st64, k15)?;
            let v_a = min64(k, end64, st64)?;
            let v_b = min64(k, end64, nr64)?;
            let vr3 = k.b.select(k.u64t, None, rule_a, v_a, v_b)?;
            let v0c = min64(k, end64, st15)?;
            let v0 = k.b.select(k.u64t, None, has, v0c, st15)?;
            let vmax = k.b.select(k.u64t, None, is12, end64, vr3)?;
            let vmax = k.b.select(k.u64t, None, o0, v0, vmax)?;
            // swizzled: the last dword of the highest offset, `(vmax.max(1) - 1) / 4 * 4`
            // Every arm of vmax is bounded by u32::MAX (proof_end, w2, or 14-bit stride + 15).
            // Do the saturating decrement there. The 64-bit select/subtract can acquire spurious
            // high bits on the device. Widen again before any address arithmetic.
            let v32 = k.b.u_convert(k.u32t, None, vmax)?;
            let vz = k.b.i_equal(k.bool_, None, v32, z)?;
            let vdec = k.b.i_sub(k.u32t, None, v32, one)?;
            let vm1 = k.b.select(k.u32t, None, vz, z, vdec)?;
            let vm1 = k.b.u_convert(k.u64t, None, vm1)?;
            let k2 = k.k64(2);
            let v4 = k.b.shift_right_logical(k.u64t, None, vm1, k2)?;
            let v4 = k.b.shift_left_logical(k.u64t, None, v4, k2)?;
            let msb = k.b.shift_right_logical(k.u64t, None, imax, sh)?;
            let ones = k.b.shift_left_logical(k.u64t, None, one64, sh)?;
            let lmask = k.b.i_sub(k.u64t, None, ones, one64)?;
            let lsb = k.b.bitwise_and(k.u64t, None, imax, lmask)?;
            let rec = k.b.i_mul(k.u64t, None, msb, st64)?;
            let rec = k.b.i_add(k.u64t, None, rec, v4)?;
            let rec = k.b.shift_left_logical(k.u64t, None, rec, sh)?;
            let lane4 = k.b.shift_left_logical(k.u64t, None, lsb, k2)?;
            let pos = k.b.i_add(k.u64t, None, rec, lane4)?;
            let k4 = k.k64(4);
            let pos = k.b.i_add(k.u64t, None, pos, k4)?;
            let lin = k.b.i_mul(k.u64t, None, imax, st64)?;
            let lin = k.b.i_add(k.u64t, None, lin, vmax)?;
            let sw_ext = k.b.select(k.u64t, None, r_sw, pos, lin)?;
            let empty_rec = k.and(o0, zs)?;
            let no_rec = k.eq(w2, z)?;
            let empty_rec = k.or(empty_rec, no_rec)?;
            let sw_ext = k.b.select(k.u64t, None, empty_rec, z64s, sw_ext)?;
            let sw_vec = k.and(swz, vector)?;
            let extent = k.b.select(k.u64t, None, sw_vec, sw_ext, extent)?;
            // The limit word: `Vsharp::index_limit`: the records where the index is checked (select 0 or 1 with a stride, rule A of select 3) and
            // where select 3 is checked at the end of the access (`ADDR_OFFSET_END_CHECKED`).
            let le1 = k.b.u_less_than_equal(k.bool_, None, oob, one)?;
            let lim_on = k.and(le1, strided)?;
            let sw_a = k.and(o3, r_sw)?;
            let sw_a = k.and(sw_a, strided)?;
            let lim_on = k.or(lim_on, sw_a)?;
            let sw_end = k.and(o3, swz)?;
            let lim_on = k.or(lim_on, sw_end)?;
            let lim_on = k.and(lim_on, vector)?;
            let none = k.c(u32::MAX);
            let limit = k.b.select(k.u32t, None, lim_on, w2, none)?;
            k.put32(lim_v, limit)?;
            // The kind word (`fmtbuf::swizzle_kind`): the range kind, then for a swizzled or ADD_TID V# the swizzle bits.
            let mark = k.b.select(k.u32t, None, needs_proof, one, z)?;
            let tid_bit = k.c(crate::translate::ADDR_ADD_TID);
            let sw_bit = k.c(crate::translate::ADDR_SWIZZLED);
            let z0 = k.c(0);
            let ic32 = k.shr(w3, 21)?;
            let ic32 = k.mask(ic32, 3)?;
            let ish = k.c(crate::translate::ADDR_INDEX_STRIDE_SHIFT);
            let ic32 = k.b.shift_left_logical(k.u32t, None, ic32, ish)?;
            let b_sw = k.b.select(k.u32t, None, r_sw, sw_bit, z0)?;
            let b_tid = k.b.select(k.u32t, None, r_tid, tid_bit, z0)?;
            let off_checked = k.c(crate::translate::ADDR_OFFSET_CHECKED);
            let b_off = k.b.select(k.u32t, None, o0, off_checked, z0)?;
            let end_checked = k.c(crate::translate::ADDR_OFFSET_END_CHECKED | crate::translate::ADDR_RANGE_UNCHECKED);
            let b_end = k.b.select(k.u32t, None, o3, end_checked, z0)?;
            let kb = k.b.bitwise_or(k.u32t, None, ic32, b_sw)?;
            let kb = k.b.bitwise_or(k.u32t, None, kb, b_tid)?;
            let kb = k.b.bitwise_or(k.u32t, None, kb, b_off)?;
            let kb = k.b.bitwise_or(k.u32t, None, kb, b_end)?;
            let kb = k.b.select(k.u32t, None, sw_vec, kb, z0)?;
            let mark = k.b.bitwise_or(k.u32t, None, mark, kb)?;
            let not_decided_type = k.c(crate::translate::ADDR_NOT_DECIDED_TYPE);
            let not_decided_words = k.c(crate::translate::ADDR_NOT_DECIDED_WORDS);
            let b_ty = k.b.select(k.u32t, None, und_type, not_decided_type, z0)?;
            let b_wd = k.b.select(k.u32t, None, und_words, not_decided_words, z0)?;
            let mark = k.b.bitwise_or(k.u32t, None, mark, b_ty)?;
            let mark = k.b.bitwise_or(k.u32t, None, mark, b_wd)?;
            k.put32(kind_v, mark)?;
            let max = k.k64(u64::from(u32::MAX));
            let unpack_max = k.k64(u64::from(UNPACKED_BUFFER_MAX_BYTES));
            let max = k.b.select(k.u64t, None, unpack, unpack_max, max)?;
            let too_big = k.b.u_greater_than(k.bool_, None, extent, max)?;
            k.if_(too_big, |k| k.set_fail_first(CODE_DESC_GPU_REFUSED))?;
            let ok = k.clean()?;
            let z64 = k.k64(0);
            let occupied = k.b.i_not_equal(k.bool_, None, extent, z64)?;
            let bind = k.and(ok, occupied)?;
            k.if_(bind, |k| {
                let d = k.b.function_call(k.u64t, None, k.f_dev, [base, extent])?;
                k.if_(unpack, |k| {
                    let low = k.lo(d)?;
                    let low = k.mask(low, 3)?;
                    let bad = k.ne(low, z)?;
                    k.if_(bad, |k| k.set_fail_first(CODE_DESC_GPU_REFUSED))
                })?;
                let ok = k.clean()?;
                k.if_(ok, |k| {
                    let sz = k.lo(extent)?;
                    k.put32(size_v, sz)?;
                    k.b.store(dev_v, d, None, [])
                })
            })
        })?;
        // ---- a T# or an S#: the key table
        let ok = k.clean()?;
        let img_or_smp = k.or(is_img, is_smp)?;
        let pair_flag = k.mask(flags, JOB_FLAG_RUNTIME_PAIR)?;
        let pair_job = k.ne(pair_flag, zero)?;
        let pair_image = k.and(is_img, pair_job)?;
        let do_key = k.and(img_or_smp, ok)?;
        k.if_(do_key, |k| {
            // An S# is 4 words: the key's other words are zero, except the border colour mapping word (`bindless::border_word`; the CPU's
            // `images::border_map`): with `JOB_FLAG_BORDER_MAP` an S# whose border colour type (word 3 bits 31:30) is opaque black (1) takes the
            // job's component mapping word (`out2`); with `JOB_FLAG_BORDER_INT` an S# that addresses with its border (a clamp mode of 4 to 7 on an
            // axis of word 0) and whose colour type is not the custom one (3) takes the integer class, bit 12 of the word (with the identity
            // mapping when it has no component mapping).
            k.if_(is_smp, |k| {
                for j in 4..8u32 {
                    let kj = k.c(j);
                    let z = k.c(0);
                    k.set_w(kj, z)?;
                }
                let (c0, c3, c4) = (k.c(0), k.c(3), k.c(4));
                let (w0, w3) = (k.w(c0)?, k.w(c3)?);
                let (z, one, three) = (k.c(0), k.c(1), k.c(3));
                let ty = k.shr(w3, 30)?;
                let opaque = k.eq(ty, one)?;
                let custom = k.eq(ty, three)?;
                let fmap = k.mask(flags, 8)?;
                let has_map = k.ne(fmap, z)?;
                let swz_on = k.and(has_map, opaque)?;
                let swz = k.b.select(k.u32t, None, swz_on, out2, z)?;
                let fint = k.mask(flags, 16)?;
                let has_int = k.ne(fint, z)?;
                // Modes 4 to 7 (ClampHalfBorder, MirrorOnceHalfBorder, ClampBorder, MirrorOnceBorder: RDNA2 ISA Table 46) all read the border
                // colour, and they are the modes with bit 2 set (`images::uses_border`).
                let mut any_border = k.eq(z, one)?;
                for axis in 0..3u32 {
                    let f = k.shr(w0, 3 * axis)?;
                    let f = k.mask(f, 4)?;
                    let reads = k.ne(f, z)?;
                    any_border = k.or(any_border, reads)?;
                }
                let uses = any_border;
                let not_custom = k.b.logical_not(k.bool_, None, custom)?;
                let int_on = k.and(has_int, uses)?;
                let int_on = k.and(int_on, not_custom)?;
                let identity_word = k.c(0x1_0000 | 0xfac);
                let has_swz = k.ne(swz, z)?;
                let base = k.b.select(k.u32t, None, has_swz, swz, identity_word)?;
                let int_bit = k.c(0x1000);
                let with_int = k.b.bitwise_or(k.u32t, None, base, int_bit)?;
                let w4 = k.b.select(k.u32t, None, int_on, with_int, swz)?;
                k.set_w(c4, w4)
            })?;
            let z64 = k.k64(0);
            k.b.store(entry_v, z64, None, [])?;
            k.b.store(found_v, z64, None, [])?;
            // The purposes in order: the first entry whose image is in its descriptor's layout now is the one taken (a view has a slot
            // in each layout a sampled read can be in, `bindless::Table::image`); when entries exist and none is in its layout, the
            // first one found is taken, and the check below refuses it by name (`desc_gpu_layout`).
            for j in 0..3u32 {
                let p = k.shr(purp, 8 * j)?;
                let p = k.mask(p, 0xff)?;
                let z = k.c(0);
                let have_p = k.ne(p, z)?;
                let cur = k.get64(entry_v)?;
                let none_yet = k.eq(cur, z64)?;
                let go = k.and(have_p, none_yet)?;
                k.if_(go, |k| {
                    let e = k.b.function_call(k.u64t, None, k.f_lookup, [p])?;
                    let hit = k.ne(e, z64)?;
                    k.if_(hit, |k| {
                        let f = k.get64(found_v)?;
                        let first = k.eq(f, z64)?;
                        k.if_(first, |k| k.b.store(found_v, e, None, []))?;
                        let lok = k.ld_at(e, 52)?;
                        let zero = k.c(0);
                        let in_layout = k.ne(lok, zero)?;
                        k.if_(in_layout, |k| k.b.store(entry_v, e, None, []))
                    })
                })?;
            }
            let cur = k.get64(entry_v)?;
            let none_in_layout = k.eq(cur, z64)?;
            k.if_(none_in_layout, |k| {
                let f = k.get64(found_v)?;
                k.b.store(entry_v, f, None, [])
            })?;
            let e = k.get64(entry_v)?;
            let miss = k.eq(e, z64)?;
            k.if_else(
                miss,
                |k| {
                    // RESEARCH PROBE (replay only, `use_flag`): the eight words of the descriptor that missed, one entry per two
                    // words (`USE_KEYMISS_WORDS`: extra = job * 8 + pair, purposes) and one with the job's own address (pair 7).
                    k.if_(use_flag, |k| {
                        let kd = k.c(crate::translate::ring::KIND_USE);
                        let cd = k.c(100); // the runtime's `USE_KEYMISS_WORDS` probe code (a literal: a constant here would change the translator's source hash)
                        let eight = k.c(8);
                        let job8 = k.b.i_mul(k.u32t, None, gx, eight)?;
                        for j in 0..4u32 {
                            let (c0, c1) = (k.c(2 * j), k.c(2 * j + 1));
                            let (w0, w1) = (k.w(c0)?, k.w(c1)?);
                            let jc = k.c(j);
                            let ex = k.add(job8, jc)?;
                            k.b.function_call(k.void, None, k.f_put, [kd, cd, w0, w1, ex, purp])?;
                        }
                        let seven = k.c(7);
                        let ex = k.add(job8, seven)?;
                        k.b.function_call(k.void, None, k.f_put, [kd, cd, fa_lo, fa_hi, ex, purp])?;
                        Ok(())
                    })?;
                    k.if_else(is_smp, |k| k.set_fail_first(CODE_DESC_GPU_SAMPLER_UNREGISTERED), |k| k.set_fail_first(CODE_DESC_GPU_IMAGE_UNREGISTERED))
                },
                |k| {
                    let binding = k.ld_at(e, 48)?;
                    let layout_ok = k.ld_at(e, 52)?;
                    let raw_index = k.ld_at(e, 36)?;
                    k.put32(bind_v, binding)?;
                    if let Some((record, enabled)) = probe {
                        k.if_(enabled, |k| {
                            let binding_at = k.at(record, 72)?;
                            let index_at = k.at(record, 76)?;
                            let layout_at = k.at(record, 80)?;
                            k.st(binding_at, binding)?;
                            k.st(index_at, raw_index)?;
                            k.st(layout_at, layout_ok)
                        })?;
                    }
                    // A table of no one class: the entry's dimension must be the program's (`out2`), its class is the entry's own and goes
                    // above the index in the word written.
                    let fclass = k.shr(flags, 2)?;
                    let fclass = k.mask(fclass, 1)?;
                    let classed = k.ne(fclass, zero)?;
                    let (vdim, vclass) = (k.ld_at(e, 40)?, k.ld_at(e, 44)?);
                    // The proof belongs to this exact eight-word key. Never resolve two
                    // independent table jobs: those suppress misses and mismatches.
                    k.if_(pair_job, |k| {
                        let proof = k.ld_at(e, 56)?;
                        let one = k.c(1);
                        let missing = k.ne(proof, one)?;
                        let null = k.eq(raw_index, zero)?;
                        let invalid = k.or(missing, null)?;
                        k.if_(invalid, |k| k.set_fail_first(CODE_DESC_GPU_SPEC_DIFFERS))
                    })?;
                    let three = k.c(3);
                    let selector = k.w(three)?;
                    let ty = k.shr(selector, 28)?;
                    let nine = k.c(9);
                    let d2 = k.eq(ty, nine)?;
                    let use_alt = k.and(pair_image, d2)?;
                    let expected = k.b.select(k.u32t, None, use_alt, out2, expect)?;
                    let bad_bind = k.ne(binding, expected)?;
                    let bad_dim = k.ne(vdim, out2)?;
                    let wrong = k.b.select(k.bool_, None, classed, bad_dim, bad_bind)?;
                    let cshift = k.c(30);
                    let cbits = k.b.shift_left_logical(k.u32t, None, vclass, cshift)?;
                    // The class bits above the index are an integer OR: SPIR-V OpLogicalOr takes boolean operands only
                    // (VUID-VkShaderModuleCreateInfo-pCode-08737: "Expected both operands to be of Result Type: LogicalOr").
                    let tagged = k.b.bitwise_or(k.u32t, None, raw_index, cbits)?;
                    let index = k.b.select(k.u32t, None, classed, tagged, raw_index)?;
                    let note = |k: &mut K, which: usize| -> Rr<()> {
                        if let (Some(bits), Some((record, enabled))) = (texture_bits, probe) {
                            k.if_(enabled, |k| {
                                let mark = k.c(bits[which]);
                                let dst = k.at(record, 68)?;
                                k.st(dst, mark)
                            })?;
                        }
                        Ok(())
                    };
                    k.if_else(
                        wrong,
                        |k| {
                            note(k, 1)?;
                            k.set_fail_first(CODE_DESC_GPU_SPEC_DIFFERS)
                        },
                        |k| {
                            let z = k.c(0);
                            let out_of_layout = k.eq(layout_ok, z)?;
                            k.if_else(out_of_layout,
                                |k| {
                                    note(k, 2)?;
                                    k.set_fail_first(CODE_DESC_GPU_LAYOUT)
                                },
                                |k| {
                                    note(k, 0)?;
                                    k.put32(slot_v, index)
                                })
                        },
                    )?;
                    if let Some((_, required)) = outcome {
                        let no_slot = k.eq(raw_index, zero)?;
                        let missing = k.and(required, no_slot)?;
                        k.if_(missing, |k| {
                            k.if_else(is_smp,
                                |k| k.set_fail_first(CODE_DESC_GPU_SAMPLER_UNREGISTERED),
                                |k| k.set_fail_first(CODE_DESC_GPU_IMAGE_UNREGISTERED))
                        })?;
                    }
                    Ok(())
                },
            )
        })?;
        // ---- a scalar load: the words copied from the device into the block
        let ok = k.clean()?;
        let do_load = k.and(is_load, ok)?;
        k.put32(kv2, zero)?;
        k.if_(do_load, |k| {
            let ptr = k.get64(ptr_v)?;
            let lo64 = k.b.u_convert(k.u64t, None, ldoff)?;
            let at = k.b.i_add(k.u64t, None, ptr, lo64)?;
            k.while_(
                |k| {
                    let i = k.get32(kv2)?;
                    let more = k.b.u_less_than(k.bool_, None, i, out2)?;
                    let ok = k.clean()?;
                    k.and(more, ok)
                },
                |k| {
                    let i = k.get32(kv2)?;
                    let i64_ = k.b.u_convert(k.u64t, None, i)?;
                    let four = k.k64(4);
                    let o = k.b.i_mul(k.u64t, None, i64_, four)?;
                    let a = k.b.i_add(k.u64t, None, at, o)?;
                    let v = k.b.function_call(k.u32t, None, k.f_rd32, [a])?;
                    let ok = k.clean()?;
                    k.if_(ok, |k| {
                        let d = k.add(out, i)?;
                        let da = k.dw(blk, d)?;
                        k.st(da, v)
                    })?;
                    k.bump(kv2)
                },
            )
        })?;
        // ---- the outcome: success writes the command's block (and a USE entry), a failure the null outcome and a HOLE
        let fcode = k.fail()?;
        let failed = k.ne(fcode, zero)?;
        k.if_else(
            failed,
            |k| {
                k.if_(is_buf, |k| {
                    let zero = k.c(0);
                    let two = k.c(2);
                    let d = k.add(out, two)?;
                    let a = k.dw(blk, d)?;
                    k.st(a, zero)?;
                    let d2 = k.add(out2, two)?;
                    let a2 = k.dw(blk, d2)?;
                    k.st(a2, zero)
                })?;
                k.if_(img_or_smp, |k| {
                    let zero = k.c(0);
                    let a = k.dw(blk, out)?;
                    k.st(a, zero)?;
                    k.if_(pair_image, |k| {
                        let alt = k.at(a, 4)?;
                        k.st(alt, zero)
                    })
                })?;
                k.if_(is_load, |k| {
                    let z = k.c(0);
                    k.put32(i_v, z)?;
                    k.while_(
                        |k| {
                            let i = k.get32(i_v)?;
                            k.b.u_less_than(k.bool_, None, i, out2)
                        },
                        |k| {
                            let i = k.get32(i_v)?;
                            let d = k.add(out, i)?;
                            let a = k.dw(blk, d)?;
                            let z = k.c(0);
                            k.st(a, z)?;
                            k.bump(i_v)
                        },
                    )
                })?;
                // An entry of an image table (`JOB_FLAG_TABLE_ENTRY`) that cannot be had is the null slot and no hole: the shader's own
                // refusal names the entry when a lane selects it (a table has entries no lane picks).
                let z = k.c(0);
                let one = k.c(1);
                let fshift = k.shr(flags, 1)?;
                let tbl_bit = k.b.bitwise_and(k.u32t, None, fshift, one)?;
                let not_table = k.eq(tbl_bit, z)?;
                let loud = k.and(not_table, is_img)?;
                let quiet_other = k.b.logical_not(k.bool_, None, is_img)?;
                let put_it = k.or(loud, quiet_other)?;
                k.if_(put_it, |k| {
                    let z = k.c(0);
                    k.b.function_call(k.void, None, k.f_put, [z, fcode, fa_lo, fa_hi, z, z])?;
                    Ok(())
                })
            },
            |k| {
                let z = k.c(0);
                k.if_(is_buf, |k| {
                    let (size, stride, lim) = (k.get32(size_v)?, k.get32(stride_v)?, k.get32(lim_v)?);
                    let dev = k.get64(dev_v)?;
                    for (i, v) in [z, stride, size, lim].into_iter().enumerate() {
                        let d = k.c(i as u32);
                        let d = k.add(out, d)?;
                        let a = k.dw(blk, d)?;
                        k.st(a, v)?;
                    }
                    let (dl, dh) = (k.lo(dev)?, k.hi(dev)?);
                    let none = k.c(u32::MAX);
                    let kind = k.get32(kind_v)?;
                    for (i, v) in [dl, dh, size, none, kind].into_iter().enumerate() {
                        let d = k.c(i as u32);
                        let d = k.add(out2, d)?;
                        let a = k.dw(blk, d)?;
                        k.st(a, v)?;
                    }
                    k.if_(use_flag, |k| {
                        let base = k.get64(base_v)?;
                        let (bl, bh) = (k.lo(base)?, k.hi(base)?);
                        let z = k.c(0);
                        let (kd, cd) = (k.c(crate::translate::ring::KIND_USE), k.c(crate::translate::ring::USE_BUFFER));
                        k.b.function_call(k.void, None, k.f_put, [kd, cd, bl, bh, size, z])?;
                        Ok(())
                    })
                })?;
                k.if_(img_or_smp, |k| {
                    let slot = k.get32(slot_v)?;
                    let a = k.dw(blk, out)?;
                    k.if_else(pair_image, |k| {
                        // Shader branch in translate/mem.rs uses this same TYPE.
                        let three = k.c(3);
                        let selector = k.w(three)?;
                        let ty = k.shr(selector, 28)?;
                        let ten = k.c(10);
                        let d3 = k.eq(ty, ten)?;
                        let main = k.b.select(k.u32t, None, d3, slot, zero)?;
                        let other = k.b.select(k.u32t, None, d3, zero, slot)?;
                        let alt = k.at(a, 4)?;
                        k.st(a, main)?;
                        k.st(alt, other)
                    }, |k| k.st(a, slot))?;
                    k.if_(use_flag, |k| {
                        let bind = k.get32(bind_v)?;
                        let z = k.c(0);
                        let (kd, cd) = (k.c(crate::translate::ring::KIND_USE), k.c(crate::translate::ring::USE_IMAGE));
                        k.b.function_call(k.void, None, k.f_put, [kd, cd, bind, z, slot, z])?;
                        if PICTURES {
                            let successful_image = k.ne(slot, z)?;
                            let successful_image = k.and(is_img, successful_image)?;
                            k.if_(successful_image, |k| {
                                let (lo, hi) = (k.ld_at(header, 16)?, k.ld_at(header, 20)?);
                                let picture_ring = k.join(lo, hi)?;
                                append_resolve_entry(k, picture_ring, [kd, cd, bind, z, slot, z])
                            })?;
                        }
                        Ok(())
                    })
                })?;
                k.if_(is_load, |k| {
                    k.if_(use_flag, |k| {
                        let ptr = k.get64(ptr_v)?;
                        let lo64 = k.b.u_convert(k.u64t, None, ldoff)?;
                        let at = k.b.i_add(k.u64t, None, ptr, lo64)?;
                        let (al, ah) = (k.lo(at)?, k.hi(at)?);
                        let z = k.c(0);
                        let two = k.c(2);
                        let bytes = k.b.shift_left_logical(k.u32t, None, out2, two)?;
                        let (kd, cd) = (k.c(crate::translate::ring::KIND_USE), k.c(crate::translate::ring::USE_LOAD));
                        k.b.function_call(k.void, None, k.f_put, [kd, cd, al, ah, bytes, z])?;
                        Ok(())
                    })
                })
            },
        )?;
        if let Some((address, enabled)) = outcome {
            k.if_(enabled, |k| {
                let success = k.c(RESOLVE_LOOKUP_SUCCESS);
                let code = k.b.select(k.u32t, None, failed, fcode, success)?;
                k.st(address, code)
            })?;
        }
        if let Some((record, enabled)) = probe {
            let enabled = k.and(is_img, enabled)?;
            k.if_(enabled, |k| {
                let slot_at = k.dw(blk, out)?;
                let slot = k.ld(slot_at)?;
                let dst = k.at(record, 16)?;
                k.st(dst, slot)?;
                let status = k.at(record, 20)?;
                k.st(status, fcode)?;
                let completed = k.at(record, RESOLVE_PROBE_JOB_COMPLETION_BYTE)?;
                let marker = k.c(RESOLVE_PROBE_COMPLETED);
                k.st(completed, marker)
            })?;
        }
        if TABLE_PROBE {
            // GlobalInvocationId identifies exactly one invocation at x=0
            // for this dispatch (the resolver always dispatches y=z=1).
            // Mark completion independently of its image job outputs.
            let first = k.eq(gx, zero)?;
            k.if_(first, |k| {
                let offset = 4 * u64::from(header_words);
                let (lo, hi) = (k.ld_at(header, offset)?, k.ld_at(header, offset + 4)?);
                let address = k.join(lo, hi)?;
                let zero = k.k64(0);
                let enabled = k.b.i_not_equal(k.bool_, None, address, zero)?;
                k.if_(enabled, |k| {
                    let complete = k.c(RESOLVE_PROBE_COMPLETED);
                    k.st(address, complete)
                })
            })?;
        }
        Ok(())
    })?;
    k.b.ret()?;
    k.b.end_function()?;
    k.b.entry_point(ExecutionModel::GLCompute, f, "main", [gid_v]);
    k.b.execution_mode(f, ExecutionMode::LocalSize, [RESOLVE_LOCAL_SIZE, 1, 1]);
    Ok(finish(k.b))
}

/// The one place every kernel is finished: the module is taken out of the builder, its function-scope variables are placed as the
/// SPIR-V rule requires, and it is assembled. Every kernel built now or later ends here.
/// Push-constant dwords of [`msaa_image_store`] and [`msaa_image_load`].
pub static MSAA_IMAGE_PC_WORDS: usize = 16;
/// Workgroup size of the multisampled image kernels (one invocation a fragment).
pub static MSAA_IMAGE_LOCAL_SIZE: u32 = 64;
/// Fragments one row of the dispatch covers (`groups_x` of at most 65535 groups, then `groups_y` rows).
pub static MSAA_IMAGE_ROW: u32 = 65535 * 64;

/// The engine's own writer of a multisampled image's contents: one invocation a fragment, from the tightly packed fragment planes
/// `MsaaLayout::detile_slice_into` makes (sample-major rows, `((s * height + y) * width + x) * element bytes`, a plane `plane_stride`
/// bytes after the one before it) at a buffer device address, to array layer `layer` of a multisampled 2D-array storage image. Vulkan cannot
/// copy a buffer into such an image (`vkCmdCopyBufferToImage`: "dstImage must have a sample count equal to VK_SAMPLE_COUNT_1_BIT"), and
/// a storage image of several samples is written by `OpImageWrite` with the `Sample` operand (`shaderStorageImageMultisample`,
/// VUID-VkImageCreateInfo-usage-00968). The image is bound through a view of the unsigned integer format of the element's size (R8, R16,
/// R32, R32G32 or R32G32B32A32 UINT, size-compatible with the image's own format: `VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT`), so a fragment's
/// bytes are written as they are and nothing is converted: the module is `Unknown` format (`shaderStorageImageWriteWithoutFormat`) and the
/// texel is the element's bytes as up to four dwords (an element of 1 or 2 bytes in the low bits of the first).
///
/// Push constants: {buffer address (low, high), width, height, fragments, log2 element bytes, layer, plane stride in bytes, count =
/// fragments * width * height}. The image is descriptor set 0, binding 0. Dispatch `count` invocations in groups of
/// [`MSAA_IMAGE_LOCAL_SIZE`], `MSAA_IMAGE_ROW` fragments a row of groups.
pub fn msaa_image_store() -> Vec<u32> {
    build_msaa_image(false).expect("multisampled image store kernel")
}

/// The inverse of [`msaa_image_store`]: the fragments of a multisampled 2D-array storage image (`OpImageRead` with the `Sample` operand,
/// `shaderStorageImageReadWithoutFormat`, a view of the size-compatible unsigned integer format) written as the same tightly packed
/// planes to the buffer (an element of 1 or 2 bytes by byte stores through the buffer address, as `tile_native` does). Vulkan cannot copy
/// such an image to a buffer either (`vkCmdCopyImageToBuffer`: "srcImage must have a sample count equal to VK_SAMPLE_COUNT_1_BIT").
/// The same push constants and binding.
pub fn msaa_image_load() -> Vec<u32> {
    build_msaa_image(true).expect("multisampled image load kernel")
}

/// Push-constant dwords the sample gather uses (the first of [`MSAA_IMAGE_PC_WORDS`]).
pub static MSAA_GATHER_PC_WORDS: usize = 9;

/// The engine's sample gather over a multisampled colour image: for every pixel of a rectangle of one array layer, logical sample `i` is given the contents
/// of physical sample `(map >> 4 * i) & 0xF` (the map an FMASK holds, `metaclear::SampleMap`; CMASK "FMASK cleared to 0" is the map of all zeros). One
/// invocation a pixel reads every sample (`OpImageRead` with the `Sample` operand on a storage image, `shaderStorageImageMultisample`) and then writes
/// every sample (`OpImageWrite`), so the pixel is gathered in place; pixels do not read each other, so no invocation sees a write of another. The image is
/// bound through the unsigned integer view of the element's size as [`msaa_image_store`]'s, and the bytes are moved, never converted.
///
/// Push constants: {x, y, width, height of the rectangle, array layer, fragments (2, 4 or 8), map, count = width * height, step}. The pixels gathered are
/// `(x + i * step, y + j * step)` for `i < width`, `j < height` (`step` 1 is every pixel of the rectangle; 2 is every second pixel of every second row, the
/// lane of an FMASK dword's four pixels that one byte of the word stands for, `metaclear::fmask_lane_maps`). The image is descriptor set 0,
/// binding 0. Dispatch `count` invocations in groups of [`MSAA_IMAGE_LOCAL_SIZE`], `MSAA_IMAGE_ROW` pixels a row of groups.
pub fn msaa_sample_gather() -> Vec<u32> {
    build_msaa_gather(false).expect("multisampled sample gather kernel")
}

/// Push-constant dwords the masked sample gather uses: the gather's 9 and the cell grid of its mask.
pub static MSAA_GATHER_MASKED_PC_WORDS: usize = 12;

/// [`msaa_sample_gather`] over a region the engine decided: the same gather of every pixel `(x + i * step, y + j * step)` of the bounding rectangle, but an invocation whose pixel's cell is not set in the
/// mask returns without reading or writing. The mask is the engine's own list of the cells (the regions of pixels the CPU decided from addrlib's tables, `metaclear`): a storage buffer of `u32` words, binding 1
/// of descriptor set 0 (the image is binding 0), bit `cell_y * cols + cell_x` (word `bit >> 5`, bit `bit & 31`) of the cell `(pixel_x >> cell_w_log2, pixel_y >> cell_h_log2)` of the picture. One dispatch
/// does what thousands of rectangle dispatches would. Push constants: the gather's {x, y, width, height, array layer, fragments, map, count, step} then {cell_w_log2, cell_h_log2, cols}.
pub fn msaa_sample_gather_masked() -> Vec<u32> {
    build_msaa_gather(true).expect("masked multisampled sample gather kernel")
}

fn build_msaa_gather(masked: bool) -> Result<Vec<u32>, rspirv::dr::Error> {
    let words = if masked { MSAA_GATHER_MASKED_PC_WORDS } else { MSAA_GATHER_PC_WORDS };
    use rspirv::spirv::{Dim, ImageFormat, ImageOperands};
    let lit = Operand::LiteralBit32;
    let mut b = Builder::new();
    b.set_version(1, 3);
    b.capability(Capability::Shader);
    b.capability(Capability::StorageImageMultisample);
    b.capability(Capability::ImageMSArray);
    b.capability(Capability::StorageImageReadWithoutFormat);
    b.capability(Capability::StorageImageWriteWithoutFormat);
    b.memory_model(spirv::AddressingModel::Logical, spirv::MemoryModel::GLSL450);
    let void = b.type_void();
    let bool_ = b.type_bool();
    let u32t = b.type_int(32, 0);
    let i32t = b.type_int(32, 1);
    let v3u = b.type_vector(u32t, 3);
    let v3i = b.type_vector(i32t, 3);
    let v4u = b.type_vector(u32t, 4);
    let img = b.type_image(u32t, Dim::Dim2D, 0, 1, 1, 2, ImageFormat::Unknown, None);
    let p_img = b.type_pointer(None, StorageClass::UniformConstant, img);
    let pc = b.type_struct(vec![u32t; words]);
    b.decorate(pc, Decoration::Block, []);
    for i in 0..words as u32 {
        b.member_decorate(pc, i, Decoration::Offset, [lit(4 * i)]);
    }
    let p_pc = b.type_pointer(None, StorageClass::PushConstant, pc);
    let p_pcu = b.type_pointer(None, StorageClass::PushConstant, u32t);
    let p_in = b.type_pointer(None, StorageClass::Input, v3u);
    let gid = global(&mut b, p_in, StorageClass::Input);
    b.decorate(gid, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::GlobalInvocationId)]);
    let pcv = global(&mut b, p_pc, StorageClass::PushConstant);
    let image = global(&mut b, p_img, StorageClass::UniformConstant);
    b.decorate(image, Decoration::DescriptorSet, [lit(0)]);
    b.decorate(image, Decoration::Binding, [lit(0)]);
    // The mask (binding 1): a read only storage buffer of u32 words (`StorageBuffer` is core in SPIR-V 1.3).
    let mask_var = masked.then(|| {
        let rt = b.type_runtime_array(u32t);
        b.decorate(rt, Decoration::ArrayStride, [lit(4)]);
        let block = b.type_struct(vec![rt]);
        b.decorate(block, Decoration::Block, []);
        b.member_decorate(block, 0, Decoration::Offset, [lit(0)]);
        b.member_decorate(block, 0, Decoration::NonWritable, []);
        let p_block = b.type_pointer(None, StorageClass::StorageBuffer, block);
        let var = global(&mut b, p_block, StorageClass::StorageBuffer);
        b.decorate(var, Decoration::DescriptorSet, [lit(0)]);
        b.decorate(var, Decoration::Binding, [lit(1)]);
        var
    });
    let k: Vec<Word> = (0..=if masked { 11 } else { 8 }).map(|i| b.constant_bit32(u32t, i)).collect();
    let k_row = b.constant_bit32(u32t, MSAA_IMAGE_ROW);
    let k_f = b.constant_bit32(u32t, 0xF);
    let k_four = b.constant_bit32(u32t, 4);
    let arr_t = b.type_array(v4u, k[8]);
    let p_fn_arr = b.type_pointer(None, StorageClass::Function, arr_t);
    let p_fn_v4u = b.type_pointer(None, StorageClass::Function, v4u);
    let fty = b.type_function(void, []);
    let f = b.begin_function(void, None, FunctionControl::NONE, fty)?;
    b.begin_block(None)?;
    let held = b.variable(p_fn_arr, None, StorageClass::Function, None);
    let mut pcw = Vec::with_capacity(words);
    for i in 0..words {
        let p = b.access_chain(p_pcu, None, pcv, [k[i]])?;
        pcw.push(b.load(u32t, None, p, None, [])?);
    }
    let (x0, y0, w, layer, frags, map, count, step) = (pcw[0], pcw[1], pcw[2], pcw[4], pcw[5], pcw[6], pcw[7], pcw[8]);
    let g = b.load(v3u, None, gid, None, [])?;
    let gx = b.composite_extract(u32t, None, g, [0])?;
    let gy = b.composite_extract(u32t, None, g, [1])?;
    let row = b.i_mul(u32t, None, gy, k_row)?;
    let o = b.i_add(u32t, None, row, gx)?;
    let inside = b.u_less_than(bool_, None, o, count)?;
    let (l_body, l_end) = (b.id(), b.id());
    b.selection_merge(l_end, SelectionControl::NONE)?;
    b.branch_conditional(inside, l_body, l_end, [])?;
    b.begin_block(Some(l_body))?;
    let px = b.u_mod(u32t, None, o, w)?;
    let py = b.u_div(u32t, None, o, w)?;
    let sx = b.i_mul(u32t, None, px, step)?;
    let sy = b.i_mul(u32t, None, py, step)?;
    let x = b.i_add(u32t, None, x0, sx)?;
    let y = b.i_add(u32t, None, y0, sy)?;
    // The masked form: an invocation whose cell is not in the region does nothing.
    let mut l_work_end = None;
    if let Some(mask_var) = mask_var {
        let (cwl, chl, cols) = (pcw[9], pcw[10], pcw[11]);
        let k_31 = b.constant_bit32(u32t, 31);
        let p_sb_u32 = b.type_pointer(None, StorageClass::StorageBuffer, u32t);
        let cx = b.shift_right_logical(u32t, None, x, cwl)?;
        let cy = b.shift_right_logical(u32t, None, y, chl)?;
        let row_bits = b.i_mul(u32t, None, cy, cols)?;
        let bit = b.i_add(u32t, None, row_bits, cx)?;
        let word_ix = b.shift_right_logical(u32t, None, bit, k[5])?;
        let p_word = b.access_chain(p_sb_u32, None, mask_var, [k[0], word_ix])?;
        let word_v = b.load(u32t, None, p_word, None, [])?;
        let sh = b.bitwise_and(u32t, None, bit, k_31)?;
        let shifted = b.shift_right_logical(u32t, None, word_v, sh)?;
        let set = b.bitwise_and(u32t, None, shifted, k[1])?;
        let on = b.i_not_equal(bool_, None, set, k[0])?;
        let (l_work, l_end2) = (b.id(), b.id());
        b.selection_merge(l_end2, SelectionControl::NONE)?;
        b.branch_conditional(on, l_work, l_end2, [])?;
        b.begin_block(Some(l_work))?;
        l_work_end = Some(l_end2);
    }
    let xi = b.bitcast(i32t, None, x)?;
    let yi = b.bitcast(i32t, None, y)?;
    let li = b.bitcast(i32t, None, layer)?;
    let coord = b.composite_construct(v3i, None, [xi, yi, li])?;
    let img_v = b.load(img, None, image, None, [])?;
    // Every sample the target has is read first.
    for s in 0..8usize {
        let has = b.u_less_than(bool_, None, k[s], frags)?;
        let (l_read, l_next) = (b.id(), b.id());
        b.selection_merge(l_next, SelectionControl::NONE)?;
        b.branch_conditional(has, l_read, l_next, [])?;
        b.begin_block(Some(l_read))?;
        let texel = b.image_read(v4u, None, img_v, coord, Some(ImageOperands::SAMPLE), [Operand::IdRef(k[s])])?;
        let slot = b.access_chain(p_fn_v4u, None, held, [k[s]])?;
        b.store(slot, texel, None, [])?;
        b.branch(l_next)?;
        b.begin_block(Some(l_next))?;
    }
    // Then each sample takes the one its map names.
    for s in 0..8usize {
        let has = b.u_less_than(bool_, None, k[s], frags)?;
        let (l_write, l_next) = (b.id(), b.id());
        b.selection_merge(l_next, SelectionControl::NONE)?;
        b.branch_conditional(has, l_write, l_next, [])?;
        b.begin_block(Some(l_write))?;
        let shift = b.i_mul(u32t, None, k[s], k_four)?;
        let sh = b.shift_right_logical(u32t, None, map, shift)?;
        let idx = b.bitwise_and(u32t, None, sh, k_f)?;
        let from = b.access_chain(p_fn_v4u, None, held, [idx])?;
        let texel = b.load(v4u, None, from, None, [])?;
        b.image_write(img_v, coord, texel, Some(ImageOperands::SAMPLE), [Operand::IdRef(k[s])])?;
        b.branch(l_next)?;
        b.begin_block(Some(l_next))?;
    }
    if let Some(l_end2) = l_work_end {
        b.branch(l_end2)?;
        b.begin_block(Some(l_end2))?;
    }
    b.branch(l_end)?;
    b.begin_block(Some(l_end))?;
    b.ret()?;
    b.end_function()?;
    b.entry_point(ExecutionModel::GLCompute, f, "main", [gid]);
    b.execution_mode(f, ExecutionMode::LocalSize, [MSAA_IMAGE_LOCAL_SIZE, 1, 1]);
    Ok(finish(b))
}

fn build_msaa_image(load: bool) -> Result<Vec<u32>, rspirv::dr::Error> {
    use rspirv::spirv::{Dim, ImageFormat, ImageOperands};
    let lit = Operand::LiteralBit32;
    let mut b = Builder::new();
    b.set_version(1, 3);
    b.capability(Capability::Shader);
    b.capability(Capability::Int64);
    b.capability(Capability::PhysicalStorageBufferAddresses);
    b.capability(Capability::StorageImageMultisample);
    b.capability(Capability::ImageMSArray);
    b.extension("SPV_KHR_physical_storage_buffer");
    if load {
        b.capability(Capability::StorageImageReadWithoutFormat);
        b.capability(Capability::Int8);
        b.capability(Capability::StorageBuffer8BitAccess);
        b.extension("SPV_KHR_8bit_storage");
    } else {
        b.capability(Capability::StorageImageWriteWithoutFormat);
    }
    b.memory_model(spirv::AddressingModel::PhysicalStorageBuffer64, spirv::MemoryModel::GLSL450);
    let void = b.type_void();
    let bool_ = b.type_bool();
    let u32t = b.type_int(32, 0);
    let i32t = b.type_int(32, 1);
    let u64t = b.type_int(64, 0);
    let v3u = b.type_vector(u32t, 3);
    let v3i = b.type_vector(i32t, 3);
    let v4u = b.type_vector(u32t, 4);
    let p_dev = b.type_pointer(None, StorageClass::PhysicalStorageBuffer, u32t);
    let (u8t, p_dev8) = if load {
        let t = b.type_int(8, 0);
        (t, b.type_pointer(None, StorageClass::PhysicalStorageBuffer, t))
    } else {
        (0, 0)
    };
    let img = b.type_image(u32t, Dim::Dim2D, 0, 1, 1, 2, ImageFormat::Unknown, None);
    let p_img = b.type_pointer(None, StorageClass::UniformConstant, img);
    let pc = b.type_struct(vec![u32t; MSAA_IMAGE_PC_WORDS]);
    b.decorate(pc, Decoration::Block, []);
    for i in 0..MSAA_IMAGE_PC_WORDS as u32 {
        b.member_decorate(pc, i, Decoration::Offset, [lit(4 * i)]);
    }
    let p_pc = b.type_pointer(None, StorageClass::PushConstant, pc);
    let p_pcu = b.type_pointer(None, StorageClass::PushConstant, u32t);
    let p_in = b.type_pointer(None, StorageClass::Input, v3u);
    let gid = global(&mut b, p_in, StorageClass::Input);
    b.decorate(gid, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::GlobalInvocationId)]);
    let pcv = global(&mut b, p_pc, StorageClass::PushConstant);
    let image = global(&mut b, p_img, StorageClass::UniformConstant);
    b.decorate(image, Decoration::DescriptorSet, [lit(0)]);
    b.decorate(image, Decoration::Binding, [lit(0)]);
    let k: Vec<Word> = (0..=16).map(|i| b.constant_bit32(u32t, i)).collect();
    let k_row = b.constant_bit32(u32t, MSAA_IMAGE_ROW);
    let k_not3 = b.constant_bit32(u32t, !3);
    let k_ff = b.constant_bit32(u32t, 0xFF);
    let k_ffff = b.constant_bit32(u32t, 0xFFFF);
    let k32_64 = b.constant_bit64(u64t, 32);
    let fty = b.type_function(void, []);
    let f = b.begin_function(void, None, FunctionControl::NONE, fty)?;
    b.begin_block(None)?;
    let mut pcw = Vec::with_capacity(MSAA_IMAGE_PC_WORDS);
    for i in 0..MSAA_IMAGE_PC_WORDS {
        let p = b.access_chain(p_pcu, None, pcv, [k[i]])?;
        pcw.push(b.load(u32t, None, p, None, [])?);
    }
    let (w, h, elog, layer, stride, count) = (pcw[2], pcw[3], pcw[5], pcw[6], pcw[7], pcw[8]);
    let lo = b.u_convert(u64t, None, pcw[0])?;
    let hi = b.u_convert(u64t, None, pcw[1])?;
    let hi = b.shift_left_logical(u64t, None, hi, k32_64)?;
    let base = b.bitwise_or(u64t, None, lo, hi)?;
    let g = b.load(v3u, None, gid, None, [])?;
    let gx = b.composite_extract(u32t, None, g, [0])?;
    let gy = b.composite_extract(u32t, None, g, [1])?;
    let row = b.i_mul(u32t, None, gy, k_row)?;
    let o = b.i_add(u32t, None, row, gx)?;
    let inside = b.u_less_than(bool_, None, o, count)?;
    let (l_body, l_end) = (b.id(), b.id());
    b.selection_merge(l_end, SelectionControl::NONE)?;
    b.branch_conditional(inside, l_body, l_end, [])?;
    b.begin_block(Some(l_body))?;
    // The fragment: x, y of its plane and its sample.
    let x = b.u_mod(u32t, None, o, w)?;
    let t = b.u_div(u32t, None, o, w)?;
    let y = b.u_mod(u32t, None, t, h)?;
    let s = b.u_div(u32t, None, t, h)?;
    // Its first byte in the buffer: `s * stride + ((y * w + x) << elog)`.
    let yw = b.i_mul(u32t, None, y, w)?;
    let el = b.i_add(u32t, None, yw, x)?;
    let eb = b.shift_left_logical(u32t, None, el, elog)?;
    let plane = b.i_mul(u32t, None, s, stride)?;
    let at32 = b.i_add(u32t, None, plane, eb)?;
    let at = b.u_convert(u64t, None, at32)?;
    let addr = b.i_add(u64t, None, base, at)?;
    let xi = b.bitcast(i32t, None, x)?;
    let yi = b.bitcast(i32t, None, y)?;
    let li = b.bitcast(i32t, None, layer)?;
    let coord = b.composite_construct(v3i, None, [xi, yi, li])?;
    let ptr_at = |b: &mut Builder, a: Word| -> Result<Word, rspirv::dr::Error> { b.convert_u_to_ptr(p_dev, None, a) };
    let dword = |b: &mut Builder, i: usize| -> Result<Word, rspirv::dr::Error> {
        let c = b.constant_bit64(u64t, 4 * i as u64);
        let a = b.i_add(u64t, None, addr, c)?;
        let p = ptr_at(b, a)?;
        b.load(u32t, None, p, Some(spirv::MemoryAccess::ALIGNED), [lit(4)])
    };
    let wide = |b: &mut Builder, n: u32| -> Result<Word, rspirv::dr::Error> { b.u_greater_than_equal(bool_, None, elog, k[n as usize]) };
    let img_v = b.load(img, None, image, None, [])?;
    if !load {
        // The element as up to four dwords; an element of 1 or 2 bytes is picked out of the dword it lies in.
        let aligned32 = b.bitwise_and(u32t, None, at32, k_not3)?;
        let a64 = b.u_convert(u64t, None, aligned32)?;
        let d0_at = b.i_add(u64t, None, base, a64)?;
        let p0 = ptr_at(&mut b, d0_at)?;
        let w0 = b.load(u32t, None, p0, Some(spirv::MemoryAccess::ALIGNED), [lit(4)])?;
        let low2 = b.bitwise_and(u32t, None, at32, k[3])?;
        let sh = b.shift_left_logical(u32t, None, low2, k[3])?;
        let byte = b.shift_right_logical(u32t, None, w0, sh)?;
        let byte = b.bitwise_and(u32t, None, byte, k_ff)?;
        let half = b.shift_right_logical(u32t, None, w0, sh)?;
        let half = b.bitwise_and(u32t, None, half, k_ffff)?;
        let is1 = b.i_equal(bool_, None, elog, k[0])?;
        let is2 = b.i_equal(bool_, None, elog, k[1])?;
        let v0 = b.select(u32t, None, is2, half, w0)?;
        let v0 = b.select(u32t, None, is1, byte, v0)?;
        // Dwords 1 to 3 are the element's own only where it has them (8 and 16 bytes): read under a branch, zero otherwise.
        let p_fn = b.type_pointer(None, StorageClass::Function, u32t);
        let vars = [b.variable(p_fn, None, StorageClass::Function, None), b.variable(p_fn, None, StorageClass::Function, None), b.variable(p_fn, None, StorageClass::Function, None)];
        for v in vars {
            b.store(v, k[0], None, [])?;
        }
        let cond8 = wide(&mut b, 3)?;
        let (l_a, l_a_end) = (b.id(), b.id());
        b.selection_merge(l_a_end, SelectionControl::NONE)?;
        b.branch_conditional(cond8, l_a, l_a_end, [])?;
        b.begin_block(Some(l_a))?;
        let d1 = dword(&mut b, 1)?;
        b.store(vars[0], d1, None, [])?;
        b.branch(l_a_end)?;
        b.begin_block(Some(l_a_end))?;
        let cond16 = wide(&mut b, 4)?;
        let (l_b, l_b_end) = (b.id(), b.id());
        b.selection_merge(l_b_end, SelectionControl::NONE)?;
        b.branch_conditional(cond16, l_b, l_b_end, [])?;
        b.begin_block(Some(l_b))?;
        let d2 = dword(&mut b, 2)?;
        let d3 = dword(&mut b, 3)?;
        b.store(vars[1], d2, None, [])?;
        b.store(vars[2], d3, None, [])?;
        b.branch(l_b_end)?;
        b.begin_block(Some(l_b_end))?;
        let v1 = b.load(u32t, None, vars[0], None, [])?;
        let v2 = b.load(u32t, None, vars[1], None, [])?;
        let v3 = b.load(u32t, None, vars[2], None, [])?;
        let texel = b.composite_construct(v4u, None, [v0, v1, v2, v3])?;
        b.image_write(img_v, coord, texel, Some(ImageOperands::SAMPLE), [Operand::IdRef(s)])?;
    } else {
        let texel = b.image_read(v4u, None, img_v, coord, Some(ImageOperands::SAMPLE), [Operand::IdRef(s)])?;
        let v0 = b.composite_extract(u32t, None, texel, [0])?;
        let store_byte = |b: &mut Builder, a: Word, val: Word| -> Result<(), rspirv::dr::Error> {
            let p = b.convert_u_to_ptr(p_dev8, None, a)?;
            let v8 = b.u_convert(u8t, None, val)?;
            b.store(p, v8, Some(spirv::MemoryAccess::ALIGNED), [lit(1)])
        };
        let (l_wide, l_narrow, l_end2) = (b.id(), b.id(), b.id());
        let is_wide = b.u_greater_than_equal(bool_, None, elog, k[2])?;
        b.selection_merge(l_end2, SelectionControl::NONE)?;
        b.branch_conditional(is_wide, l_wide, l_narrow, [])?;
        b.begin_block(Some(l_wide))?;
        {
            // 4, 8 or 16 bytes: dwords 0..n.
            // dword 0 always; dword 1 from 8 bytes; dwords 2, 3 from 16 bytes.
            let c = b.constant_bit64(u64t, 0);
            let a0 = b.i_add(u64t, None, addr, c)?;
            let p0 = ptr_at(&mut b, a0)?;
            b.store(p0, v0, Some(spirv::MemoryAccess::ALIGNED), [lit(4)])?;
            let v1 = b.composite_extract(u32t, None, texel, [1])?;
            let v2 = b.composite_extract(u32t, None, texel, [2])?;
            let v3 = b.composite_extract(u32t, None, texel, [3])?;
            let c8 = wide(&mut b, 3)?;
            let (l_c, l_c_end) = (b.id(), b.id());
            b.selection_merge(l_c_end, SelectionControl::NONE)?;
            b.branch_conditional(c8, l_c, l_c_end, [])?;
            b.begin_block(Some(l_c))?;
            let c4 = b.constant_bit64(u64t, 4);
            let a1 = b.i_add(u64t, None, addr, c4)?;
            let p1 = ptr_at(&mut b, a1)?;
            b.store(p1, v1, Some(spirv::MemoryAccess::ALIGNED), [lit(4)])?;
            b.branch(l_c_end)?;
            b.begin_block(Some(l_c_end))?;
            let c16 = wide(&mut b, 4)?;
            let (l_d, l_d_end) = (b.id(), b.id());
            b.selection_merge(l_d_end, SelectionControl::NONE)?;
            b.branch_conditional(c16, l_d, l_d_end, [])?;
            b.begin_block(Some(l_d))?;
            let c8b = b.constant_bit64(u64t, 8);
            let c12 = b.constant_bit64(u64t, 12);
            let a2 = b.i_add(u64t, None, addr, c8b)?;
            let a3 = b.i_add(u64t, None, addr, c12)?;
            let p2 = ptr_at(&mut b, a2)?;
            let p3 = ptr_at(&mut b, a3)?;
            b.store(p2, v2, Some(spirv::MemoryAccess::ALIGNED), [lit(4)])?;
            b.store(p3, v3, Some(spirv::MemoryAccess::ALIGNED), [lit(4)])?;
            b.branch(l_d_end)?;
            b.begin_block(Some(l_d_end))?;
        }
        b.branch(l_end2)?;
        b.begin_block(Some(l_narrow))?;
        {
            // 1 or 2 bytes: byte stores (two fragments of a dword are written by different invocations).
            store_byte(&mut b, addr, v0)?;
            let two = b.i_equal(bool_, None, elog, k[1])?;
            let (l_e, l_e_end) = (b.id(), b.id());
            b.selection_merge(l_e_end, SelectionControl::NONE)?;
            b.branch_conditional(two, l_e, l_e_end, [])?;
            b.begin_block(Some(l_e))?;
            let c1 = b.constant_bit64(u64t, 1);
            let a1 = b.i_add(u64t, None, addr, c1)?;
            let hi8 = b.shift_right_logical(u32t, None, v0, k[8])?;
            store_byte(&mut b, a1, hi8)?;
            b.branch(l_e_end)?;
            b.begin_block(Some(l_e_end))?;
        }
        b.branch(l_end2)?;
        b.begin_block(Some(l_end2))?;
    }
    b.branch(l_end)?;
    b.begin_block(Some(l_end))?;
    b.ret()?;
    b.end_function()?;
    b.entry_point(ExecutionModel::GLCompute, f, "main", [gid]);
    b.execution_mode(f, ExecutionMode::LocalSize, [MSAA_IMAGE_LOCAL_SIZE, 1, 1]);
    Ok(finish(b))
}

/// Push-constant dwords of [`msaa_guest_store`], [`msaa_guest_load`], [`msaa_guest_fetch`] and [`msaa_guest_fragment`] (128 bytes, the guaranteed limit).
pub static MSAA_GUEST_PC_WORDS: usize = 32;
/// Workgroup size of the fused multisample kernels: one invocation an element of the plane, 8 by 8 (a block of the guest layout is a square or a
/// two to one rectangle of elements, so a group reads and writes a compact part of the guest bytes).
pub static MSAA_GUEST_LOCAL: [u32; 2] = [8, 8];

/// What a fused multisample kernel does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GuestKind {
    /// The guest's bytes into one sample of a storage image (`OpImageWrite` with the `Sample` operand).
    Store,
    /// One sample of a storage image (`OpImageRead`) into the guest's bytes.
    Load,
    /// One sample of a sampled image (`OpImageFetch`) into the guest's bytes: the read for a device whose multisampled image has no storage use.
    Fetch,
    /// The guest's bytes into the sample selected by the sample mask of a colour attachment of unsigned integer format (a fragment shader).
    Fragment,
}

/// The fused multisample handoff, guest memory to a sample of a Vulkan image: one pass between the guest's swizzled bytes and a sample of an
/// image, where [`msaa_image_store`] and [`msaa_image_load`] need the guest bytes detiled into planes first (`detile_native` per sample) and tiled
/// again after (`tile_native`), four trips over the bytes instead of one. One invocation is one element (x, y) of one array layer, every sample of it
/// (the fragment kernel: the one sample its draw selects), and the address of its bytes is the guest layout's rule in `detile_native`'s arithmetic: block `((y >> lh) * pitch + (x >> lw))
/// << block_log2`, plus the XOR over address bits i of the parity of `(x | y << 16) & mask_i`, XOR the slice word (the pattern's slice and sample
/// terms, `MsaaLayout::plane_words`): AMD addrlib `ComputeOffsetFromSwizzlePattern`, the address of a multisampled surface is XOR-linear in the
/// coordinates, the sample and the slice. x and y are the invocation's own coordinates (no divide): the group is 8 by 8 elements.
///
/// The image is bound through the unsigned integer view of the element's size (R8, R16, R32, R32G32 or R32G32B32A32 UINT), so the element's bytes are
/// the texel and nothing is converted: the texel is the element as up to four dwords (an element of 1 or 2 bytes in the low bits of the first).
/// Bytes of the guest layer outside [lo, hi) read as zero in [`msaa_guest_store`] and are never written by the load kernels (the window of a
/// cell). A 4-byte element with the rotate bit of the shifts word (`DETILE_NATIVE_ROTATE`) is rotated as `detile_native` and `tile_native` do.
///
/// Push constants: {guest address of the layer's byte 0 (low, high), then 28 plane words (`MsaaLayout::plane_words_all` for the compute kernels, `plane_words` of
/// the sample for the fragment kernel: 0, 3 and 4 the address bits samples 1, 2 and 4 XOR in, 1 width, 2 height, 5 pitch in blocks, 6 shifts, 7 sample count,
/// 8 slice word, 9 lo, 10 hi, 11 unused, 12..28 masks), array layer, sample (fragment kernel only)}. Descriptor set 0, binding 0: the storage image
/// (store, load) or the sampled image (fetch). Dispatch (ceil(width / 8), ceil(height / 8), 1) per layer: every sample of the element in one invocation.
pub fn msaa_guest_store() -> Vec<u32> {
    build_msaa_guest(GuestKind::Store).expect("multisample guest store kernel")
}

/// The inverse of [`msaa_guest_store`] (`OpImageRead` with the `Sample` operand on the storage image, bytes stored to the guest layer as
/// `tile_native` does: a whole aligned dword inside [lo, hi) as a dword, every other byte inside [lo, hi) by itself). The same push constants.
pub fn msaa_guest_load() -> Vec<u32> {
    build_msaa_guest(GuestKind::Load).expect("multisample guest load kernel")
}

/// [`msaa_guest_load`] over a sampled multisampled image (`OpImageFetch` with the `Sample` operand), for an image made without a storage use.
pub fn msaa_guest_fetch() -> Vec<u32> {
    build_msaa_guest(GuestKind::Fetch).expect("multisample guest fetch kernel")
}

/// [`msaa_guest_store`] as a fragment shader for a device without `shaderStorageImageMultisample`: drawn over the image's render area with
/// `pSampleMask` = one sample and an unsigned integer colour attachment, it writes the element at `gl_FragCoord` to location 0 (Vulkan, Sample Mask
/// Test: a fragment's coverage is ANDed with the mask; integer outputs are written unconverted). The array layer is the attachment view's.
pub fn msaa_guest_fragment() -> Vec<u32> {
    build_msaa_guest(GuestKind::Fragment).expect("multisample guest fragment kernel")
}

fn build_msaa_guest(kind: GuestKind) -> Result<Vec<u32>, rspirv::dr::Error> {
    use rspirv::spirv::{Dim, ImageFormat, ImageOperands};
    let lit = Operand::LiteralBit32;
    let writes_guest = matches!(kind, GuestKind::Load | GuestKind::Fetch);
    let fragment = kind == GuestKind::Fragment;
    let mut b = Builder::new();
    b.set_version(1, 3);
    b.capability(Capability::Shader);
    b.capability(Capability::Int64);
    b.capability(Capability::PhysicalStorageBufferAddresses);
    b.extension("SPV_KHR_physical_storage_buffer");
    match kind {
        GuestKind::Store => {
            b.capability(Capability::StorageImageMultisample);
            b.capability(Capability::ImageMSArray);
            b.capability(Capability::StorageImageWriteWithoutFormat);
        }
        GuestKind::Load => {
            b.capability(Capability::StorageImageMultisample);
            b.capability(Capability::ImageMSArray);
            b.capability(Capability::StorageImageReadWithoutFormat);
        }
        GuestKind::Fetch | GuestKind::Fragment => {}
    }
    if writes_guest {
        b.capability(Capability::Int8);
        b.capability(Capability::StorageBuffer8BitAccess);
        b.extension("SPV_KHR_8bit_storage");
    }
    b.memory_model(spirv::AddressingModel::PhysicalStorageBuffer64, spirv::MemoryModel::GLSL450);
    let void = b.type_void();
    let bool_ = b.type_bool();
    let u32t = b.type_int(32, 0);
    let i32t = b.type_int(32, 1);
    let u64t = b.type_int(64, 0);
    let v3u = b.type_vector(u32t, 3);
    let v3i = b.type_vector(i32t, 3);
    let v4u = b.type_vector(u32t, 4);
    let p_dev = b.type_pointer(None, StorageClass::PhysicalStorageBuffer, u32t);
    let (u8t, p_dev8) = if writes_guest {
        let t = b.type_int(8, 0);
        (t, b.type_pointer(None, StorageClass::PhysicalStorageBuffer, t))
    } else {
        (0, 0)
    };
    let p_fn = b.type_pointer(None, StorageClass::Function, u32t);
    let pc = b.type_struct(vec![u32t; MSAA_GUEST_PC_WORDS]);
    b.decorate(pc, Decoration::Block, []);
    for i in 0..MSAA_GUEST_PC_WORDS as u32 {
        b.member_decorate(pc, i, Decoration::Offset, [lit(4 * i)]);
    }
    let p_pc = b.type_pointer(None, StorageClass::PushConstant, pc);
    let p_pcu = b.type_pointer(None, StorageClass::PushConstant, u32t);
    let pcv = global(&mut b, p_pc, StorageClass::PushConstant);
    let mut interface = Vec::new();
    // The invocation's element: the global invocation, or the fragment's coordinates.
    let (gid, frag_coord, out_v) = if fragment {
        let f32t = b.type_float(32, None);
        let v4f = b.type_vector(f32t, 4);
        let p_in = b.type_pointer(None, StorageClass::Input, v4f);
        let coord = global(&mut b, p_in, StorageClass::Input);
        b.decorate(coord, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::FragCoord)]);
        let p_out = b.type_pointer(None, StorageClass::Output, v4u);
        let out = global(&mut b, p_out, StorageClass::Output);
        b.decorate(out, Decoration::Location, [lit(0)]);
        interface.push(coord);
        interface.push(out);
        (0, Some((coord, v4f, f32t)), Some(out))
    } else {
        let p_in = b.type_pointer(None, StorageClass::Input, v3u);
        let gid = global(&mut b, p_in, StorageClass::Input);
        b.decorate(gid, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::GlobalInvocationId)]);
        interface.push(gid);
        (gid, None, None)
    };
    let (image, img) = match kind {
        GuestKind::Fragment => (0, 0),
        _ => {
            let sampled = if kind == GuestKind::Fetch { 1 } else { 2 };
            let img = b.type_image(u32t, Dim::Dim2D, 0, 1, 1, sampled, ImageFormat::Unknown, None);
            let p_img = b.type_pointer(None, StorageClass::UniformConstant, img);
            let image = global(&mut b, p_img, StorageClass::UniformConstant);
            b.decorate(image, Decoration::DescriptorSet, [lit(0)]);
            b.decorate(image, Decoration::Binding, [lit(0)]);
            (image, img)
        }
    };
    let k: Vec<Word> = (0..=32).map(|i| b.constant_bit32(u32t, i)).collect();
    let k_ff = b.constant_bit32(u32t, 0xFF);
    let k_ffff = b.constant_bit32(u32t, 0xFFFF);
    let k_all = b.constant_bit32(u32t, 0xFFFF_FFFF);
    let k_not3 = b.constant_bit32(u32t, !3);
    let k32_64 = b.constant_bit64(u64t, 32);
    let fty = b.type_function(void, []);
    let f = b.begin_function(void, None, FunctionControl::NONE, fty)?;
    b.begin_block(None)?;
    let mut pcw = Vec::with_capacity(MSAA_GUEST_PC_WORDS);
    for i in 0..MSAA_GUEST_PC_WORDS {
        let p = b.access_chain(p_pcu, None, pcv, [k[i]])?;
        pcw.push(b.load(u32t, None, p, None, [])?);
    }
    let (w, h, pitch, shifts, zxor, lo_b, hi_b, layer, sample) = (pcw[3], pcw[4], pcw[7], pcw[8], pcw[10], pcw[11], pcw[12], pcw[30], pcw[31]);
    let lo64 = b.u_convert(u64t, None, pcw[0])?;
    let hi64 = b.u_convert(u64t, None, pcw[1])?;
    let hi64 = b.shift_left_logical(u64t, None, hi64, k32_64)?;
    let base = b.bitwise_or(u64t, None, lo64, hi64)?;
    let (x, y) = if let Some((coord, v4f, f32t)) = frag_coord {
        let c = b.load(v4f, None, coord, None, [])?;
        let fx = b.composite_extract(f32t, None, c, [0])?;
        let fy = b.composite_extract(f32t, None, c, [1])?;
        (b.convert_f_to_u(u32t, None, fx)?, b.convert_f_to_u(u32t, None, fy)?)
    } else {
        let g = b.load(v3u, None, gid, None, [])?;
        (b.composite_extract(u32t, None, g, [0])?, b.composite_extract(u32t, None, g, [1])?)
    };
    let in_x = b.u_less_than(bool_, None, x, w)?;
    let in_y = b.u_less_than(bool_, None, y, h)?;
    let inside = b.logical_and(bool_, None, in_x, in_y)?;
    let (l_body, l_end) = (b.id(), b.id());
    b.selection_merge(l_end, SelectionControl::NONE)?;
    b.branch_conditional(inside, l_body, l_end, [])?;
    b.begin_block(Some(l_body))?;
    // The shifts word: block_log2 (8 bits), lw << 8, lh << 16, elem_log2 << 24, rotate << 30.
    let bl = b.bitwise_and(u32t, None, shifts, k_ff)?;
    let s8 = b.shift_right_logical(u32t, None, shifts, k[8])?;
    let lw = b.bitwise_and(u32t, None, s8, k_ff)?;
    let s16 = b.shift_right_logical(u32t, None, shifts, k[16])?;
    let lh = b.bitwise_and(u32t, None, s16, k_ff)?;
    let s24 = b.shift_right_logical(u32t, None, shifts, k[24])?;
    let elog = b.bitwise_and(u32t, None, s24, k[7])?;
    let rot_sh = b.shift_right_logical(u32t, None, shifts, k[30])?;
    let rot_bit = b.bitwise_and(u32t, None, rot_sh, k[1])?;
    let rot_on = b.i_not_equal(bool_, None, rot_bit, k[0])?;
    // The element's byte offset in the guest layer.
    let by = b.shift_right_logical(u32t, None, y, lh)?;
    let bx = b.shift_right_logical(u32t, None, x, lw)?;
    let r = b.i_mul(u32t, None, by, pitch)?;
    let blk = b.i_add(u32t, None, r, bx)?;
    let blk = b.shift_left_logical(u32t, None, blk, bl)?;
    let y16 = b.shift_left_logical(u32t, None, y, k[16])?;
    let xy = b.bitwise_or(u32t, None, x, y16)?;
    let mut inner = k[0];
    for i in 0..16 {
        let a = b.bitwise_and(u32t, None, pcw[14 + i], xy)?;
        let c = b.bit_count(u32t, None, a)?;
        let p = b.bitwise_and(u32t, None, c, k[1])?;
        let p = b.shift_left_logical(u32t, None, p, k[i])?;
        inner = b.bitwise_or(u32t, None, inner, p)?;
    }
    let inner = b.bitwise_xor(u32t, None, inner, zxor)?;
    let off0 = b.i_add(u32t, None, blk, inner)?;
    let at_guest = |b: &mut Builder, byte: Word| -> Result<Word, rspirv::dr::Error> {
        let b64 = b.u_convert(u64t, None, byte)?;
        b.i_add(u64t, None, base, b64)
    };
    // The dword at byte `d` (a multiple of 4) of the layer with the bytes outside [lo, hi) zero (a dword wholly outside is not read).
    let masked_word = |b: &mut Builder, d: Word| -> Result<Word, rspirv::dr::Error> {
        let lo_gt = b.u_greater_than(bool_, None, lo_b, d)?;
        let b0 = b.select(u32t, None, lo_gt, lo_b, d)?;
        let d4 = b.i_add(u32t, None, d, k[4])?;
        let hi_lt = b.u_less_than(bool_, None, hi_b, d4)?;
        let b1 = b.select(u32t, None, hi_lt, hi_b, d4)?;
        let some = b.u_less_than(bool_, None, b0, b1)?;
        let span = b.i_sub(u32t, None, b1, b0)?;
        let n = b.shift_left_logical(u32t, None, span, k[3])?;
        let n = b.select(u32t, None, some, n, k[8])?;
        let sh_down = b.i_sub(u32t, None, k[32], n)?;
        let m = b.shift_right_logical(u32t, None, k_all, sh_down)?;
        let from = b.i_sub(u32t, None, b0, d)?;
        let from = b.select(u32t, None, some, from, k[0])?;
        let sh_up = b.shift_left_logical(u32t, None, from, k[3])?;
        let m = b.shift_left_logical(u32t, None, m, sh_up)?;
        let res = b.variable(p_fn, None, StorageClass::Function, None);
        b.store(res, k[0], None, [])?;
        let (l_t, l_m) = (b.id(), b.id());
        b.selection_merge(l_m, SelectionControl::NONE)?;
        b.branch_conditional(some, l_t, l_m, [])?;
        b.begin_block(Some(l_t))?;
        let a = at_guest(b, d)?;
        let p = b.convert_u_to_ptr(p_dev, None, a)?;
        let v = b.load(u32t, None, p, Some(spirv::MemoryAccess::ALIGNED), [lit(4)])?;
        let v = b.bitwise_and(u32t, None, v, m)?;
        b.store(res, v, None, [])?;
        b.branch(l_m)?;
        b.begin_block(Some(l_m))?;
        b.load(u32t, None, res, None, [])
    };
    let wide = |b: &mut Builder, bytes: u32| -> Result<Word, rspirv::dr::Error> { b.u_greater_than_equal(bool_, None, elog, k[bytes as usize]) };
    let coord = {
        let xi = b.bitcast(i32t, None, x)?;
        let yi = b.bitcast(i32t, None, y)?;
        let li = b.bitcast(i32t, None, layer)?;
        b.composite_construct(v3i, None, [xi, yi, li])?
    };
    // The compute kernels serve every sample of the element in this one invocation (words 0, 3 and 4 of the plane words hold the address bits the sample index
    // XORs in, one word per bit of the index, and word 7 the sample count: the address of a multisampled surface is XOR-linear in the sample index), so the
    // address, the window and the setup are paid once and the fragments of an element, which lie together in the guest, are moved together. The fragment
    // kernel serves the one sample its draw's sample mask selects, with that sample's own slice word.
    let nsamp: usize = if fragment { 1 } else { 8 };
    let (frags_w, sample_cols) = (pcw[9], [pcw[2], pcw[5], pcw[6]]);
    let sample_arg = sample;
    for si in 0..nsamp {
        let guard = if si == 0 { None } else { Some(b.u_less_than(bool_, None, k[si], frags_w)?) };
        let (l_s, l_s_end) = (b.id(), b.id());
        if let Some(g) = guard {
            b.selection_merge(l_s_end, SelectionControl::NONE)?;
            b.branch_conditional(g, l_s, l_s_end, [])?;
            b.begin_block(Some(l_s))?;
        }
        let mut off = off0;
        for (j, c) in sample_cols.iter().enumerate() {
            if !fragment && si >> j & 1 == 1 {
                off = b.bitwise_xor(u32t, None, off, *c)?;
            }
        }
        let sample = if fragment { sample_arg } else { k[si] };
    if !writes_guest {
        // The element as up to four dwords; an element of 1 or 2 bytes is picked out of the dword it lies in.
        let d0 = b.bitwise_and(u32t, None, off, k_not3)?;
        let w0 = masked_word(&mut b, d0)?;
        let low2 = b.bitwise_and(u32t, None, off, k[3])?;
        let sh = b.shift_left_logical(u32t, None, low2, k[3])?;
        let part = b.shift_right_logical(u32t, None, w0, sh)?;
        let byte = b.bitwise_and(u32t, None, part, k_ff)?;
        let half = b.bitwise_and(u32t, None, part, k_ffff)?;
        let is1 = b.i_equal(bool_, None, elog, k[0])?;
        let is2 = b.i_equal(bool_, None, elog, k[1])?;
        let v0 = b.select(u32t, None, is2, half, w0)?;
        let v0 = b.select(u32t, None, is1, byte, v0)?;
        // The repacked 10_10_10_2 texel into the Vulkan image's order: rotate right by two.
        let v0 = {
            let a = b.shift_right_logical(u32t, None, v0, k[2])?;
            let c = b.shift_left_logical(u32t, None, v0, k[30])?;
            let rotated = b.bitwise_or(u32t, None, a, c)?;
            b.select(u32t, None, rot_on, rotated, v0)?
        };
        let vars = [b.variable(p_fn, None, StorageClass::Function, None), b.variable(p_fn, None, StorageClass::Function, None), b.variable(p_fn, None, StorageClass::Function, None)];
        for v in vars {
            b.store(v, k[0], None, [])?;
        }
        for (j, needs) in [(1u32, 3u32), (2, 4), (3, 4)] {
            let cond = wide(&mut b, needs)?;
            let (l_a, l_a_end) = (b.id(), b.id());
            b.selection_merge(l_a_end, SelectionControl::NONE)?;
            b.branch_conditional(cond, l_a, l_a_end, [])?;
            b.begin_block(Some(l_a))?;
            let c = b.constant_bit32(u32t, 4 * j);
            let d = b.i_add(u32t, None, off, c)?;
            let v = masked_word(&mut b, d)?;
            b.store(vars[j as usize - 1], v, None, [])?;
            b.branch(l_a_end)?;
            b.begin_block(Some(l_a_end))?;
        }
        let v1 = b.load(u32t, None, vars[0], None, [])?;
        let v2 = b.load(u32t, None, vars[1], None, [])?;
        let v3 = b.load(u32t, None, vars[2], None, [])?;
        let texel = b.composite_construct(v4u, None, [v0, v1, v2, v3])?;
        if let Some(out) = out_v {
            b.store(out, texel, None, [])?;
        } else {
            let img_v = b.load(img, None, image, None, [])?;
            b.image_write(img_v, coord, texel, Some(ImageOperands::SAMPLE), [Operand::IdRef(sample)])?;
        }
    } else {
        let img_v = b.load(img, None, image, None, [])?;
        let texel = if kind == GuestKind::Fetch {
            b.image_fetch(v4u, None, img_v, coord, Some(ImageOperands::SAMPLE), [Operand::IdRef(sample)])?
        } else {
            b.image_read(v4u, None, img_v, coord, Some(ImageOperands::SAMPLE), [Operand::IdRef(sample)])?
        };
        let in_range = |b: &mut Builder, a: Word| -> Result<Word, rspirv::dr::Error> {
            let g = b.u_greater_than_equal(bool_, None, a, lo_b)?;
            let l = b.u_less_than(bool_, None, a, hi_b)?;
            b.logical_and(bool_, None, g, l)
        };
        // One byte `val` (low 8 bits) of the layer at byte `a`, when `cond`.
        let store_byte = |b: &mut Builder, a: Word, val: Word, cond: Word| -> Result<(), rspirv::dr::Error> {
            let (l_t, l_m) = (b.id(), b.id());
            b.selection_merge(l_m, SelectionControl::NONE)?;
            b.branch_conditional(cond, l_t, l_m, [])?;
            b.begin_block(Some(l_t))?;
            let at = at_guest(b, a)?;
            let p = b.convert_u_to_ptr(p_dev8, None, at)?;
            let v8 = b.u_convert(u8t, None, val)?;
            b.store(p, v8, Some(spirv::MemoryAccess::ALIGNED), [lit(1)])?;
            b.branch(l_m)?;
            b.begin_block(Some(l_m))?;
            Ok(())
        };
        let v0_raw = b.composite_extract(u32t, None, texel, [0])?;
        // The Vulkan image's 10_10_10_2 texel back into the guest's order: rotate left by two.
        let v0 = {
            let a = b.shift_left_logical(u32t, None, v0_raw, k[2])?;
            let c = b.shift_right_logical(u32t, None, v0_raw, k[30])?;
            let rotated = b.bitwise_or(u32t, None, a, c)?;
            b.select(u32t, None, rot_on, rotated, v0_raw)?
        };
        let is_wide = wide(&mut b, 2)?;
        let (l_wide, l_narrow, l_join) = (b.id(), b.id(), b.id());
        b.selection_merge(l_join, SelectionControl::NONE)?;
        b.branch_conditional(is_wide, l_wide, l_narrow, [])?;
        b.begin_block(Some(l_wide))?;
        {
            // 4, 8 or 16 bytes: dword j goes to `off + 4 j` (a whole aligned dword inside [lo, hi) as a dword, else byte by byte).
            for (j, needs) in [(0u32, 2u32), (1, 3), (2, 4), (3, 4)] {
                let cond = if j == 0 { is_wide } else { wide(&mut b, needs)? };
                let (l_a, l_a_end) = (b.id(), b.id());
                b.selection_merge(l_a_end, SelectionControl::NONE)?;
                b.branch_conditional(cond, l_a, l_a_end, [])?;
                b.begin_block(Some(l_a))?;
                let val = if j == 0 { v0 } else { b.composite_extract(u32t, None, texel, [j])? };
                let c = b.constant_bit32(u32t, 4 * j);
                let a = b.i_add(u32t, None, off, c)?;
                let low2 = b.bitwise_and(u32t, None, a, k[3])?;
                let aligned = b.i_equal(bool_, None, low2, k[0])?;
                let end = b.i_add(u32t, None, a, k[4])?;
                let g = b.u_greater_than_equal(bool_, None, a, lo_b)?;
                let l = b.u_less_than_equal(bool_, None, end, hi_b)?;
                let inside_words = b.logical_and(bool_, None, g, l)?;
                let whole = b.logical_and(bool_, None, aligned, inside_words)?;
                let (l_fast, l_slow, l_done) = (b.id(), b.id(), b.id());
                b.selection_merge(l_done, SelectionControl::NONE)?;
                b.branch_conditional(whole, l_fast, l_slow, [])?;
                b.begin_block(Some(l_fast))?;
                let at = at_guest(&mut b, a)?;
                let p = b.convert_u_to_ptr(p_dev, None, at)?;
                b.store(p, val, Some(spirv::MemoryAccess::ALIGNED), [lit(4)])?;
                b.branch(l_done)?;
                b.begin_block(Some(l_slow))?;
                for bi in 0..4 {
                    let ab = b.i_add(u32t, None, a, k[bi])?;
                    let cond = in_range(&mut b, ab)?;
                    let byte = b.shift_right_logical(u32t, None, val, k[8 * bi])?;
                    store_byte(&mut b, ab, byte, cond)?;
                }
                b.branch(l_done)?;
                b.begin_block(Some(l_done))?;
                b.branch(l_a_end)?;
                b.begin_block(Some(l_a_end))?;
            }
        }
        b.branch(l_join)?;
        b.begin_block(Some(l_narrow))?;
        {
            // 1 or 2 bytes: byte stores (two elements of a dword are written by different invocations).
            let c0 = in_range(&mut b, off)?;
            store_byte(&mut b, off, v0, c0)?;
            let two = b.i_equal(bool_, None, elog, k[1])?;
            let a1 = b.i_add(u32t, None, off, k[1])?;
            let c1 = in_range(&mut b, a1)?;
            let c1 = b.logical_and(bool_, None, c1, two)?;
            let hi8 = b.shift_right_logical(u32t, None, v0, k[8])?;
            store_byte(&mut b, a1, hi8, c1)?;
        }
        b.branch(l_join)?;
        b.begin_block(Some(l_join))?;
    }
        if guard.is_some() {
            b.branch(l_s_end)?;
            b.begin_block(Some(l_s_end))?;
        }
    }
    b.branch(l_end)?;
    b.begin_block(Some(l_end))?;
    b.ret()?;
    b.end_function()?;
    if fragment {
        b.entry_point(ExecutionModel::Fragment, f, "main", interface);
        b.execution_mode(f, ExecutionMode::OriginUpperLeft, []);
    } else {
        b.entry_point(ExecutionModel::GLCompute, f, "main", interface);
        b.execution_mode(f, ExecutionMode::LocalSize, [MSAA_GUEST_LOCAL[0], MSAA_GUEST_LOCAL[1], 1]);
    }
    Ok(finish(b))
}

fn finish(b: Builder) -> Vec<u32> {
    let mut module = b.module();
    hoist_function_variables(&mut module);
    module.assemble()
}

/// Every function-scope OpVariable of every function goes to the head of its first block, as the SPIR-V rule requires (spirv-val:
/// "All OpVariable instructions in a function must be the first instructions in the first block", Vulkan
/// VUID-VkShaderModuleCreateInfo-pCode-08737). `Kern::var32` and `var64` declare a variable where the code needs one, after
/// stores and loads, so the declarations are gathered here once, when the kernel is finished: a variable has no initializer,
/// its first value is the store that follows the declaration, which stays where it is, and the storage of a Function variable
/// is one per invocation wherever the declaration stood. Cost: one pass over the kernel's instructions when it is built once.
fn hoist_function_variables(module: &mut rspirv::dr::Module) {
    for f in &mut module.functions {
        let mut vars = Vec::new();
        for block in &mut f.blocks {
            let (v, rest): (Vec<_>, Vec<_>) = std::mem::take(&mut block.instructions).into_iter().partition(|i| i.class.opcode == Op::Variable);
            vars.extend(v);
            block.instructions = rest;
        }
        if let Some(first) = f.blocks.first_mut() {
            vars.append(&mut first.instructions);
            first.instructions = vars;
        }
    }
}
