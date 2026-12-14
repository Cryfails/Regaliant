//! The partial last thread group of a compute dispatch (`Spec::partial_tail`, covcomp2 and covcomp3): the packed group.
//!
//! Sources. Mesa `gfx103.json`, COMPUTE_NUM_THREAD_X/Y/Z.NUM_THREAD_PARTIAL (bits 31:16) and RADV `radv_get_dispatch_params`: the partial count is the
//! thread count of the last group on that axis ("if aligned, these should be an entire block size"). RDNA 2 ISA, section 3.12 ("Initial Wave State",
//! compute shader table): the thread-group SGPR is `{first_wave, 6'h00, wave_id_in_group[4:0], 2'h0, ordered_append_term[11:0],
//! threadgroup_size_in_waves[5:0]}` and VGPR 0 to 2 are the "thread ID in group"; section 3.12.1, Table 6: EXEC is the "workitem valid mask".
//!
//! BEST EVIDENCE (G391), named `partial_group_packed`: no text read (the RDNA 2 and RDNA 1 ISA guides, `gfx103.json`, RADV, PAL's gfx10 headers) says
//! how the threads of a partial group are packed into waves. The partial group is a thread group of `(p0, p1, p2)` threads, `p_k` the count of axis `k`
//! (the whole axis where the count is 0), and it is packed the way the translation packs every group (`mem::stage_inputs`: "x-fastest, as the hardware
//! packs a group's threads into waves"). So in a tail group, with `idx` the invocation's index in its group (the subgroup id times the lanes plus the
//! lane, or `LocalInvocationIndex`):
//!
//! * `n = p0 * p1 * p2` threads, thread ids `x = idx % p0`, `y = (idx / p0) % p1`, `z = idx / (p0 * p1)`;
//! * valid: `idx < n`; the lane of an invocation in its wave is `idx % wave`, so the lanes the program sees (`v_mbcnt`, `v_readfirstlane`, DPP, the
//!   wave masks) are those of a group of `n` threads: the first `ceil(n / wave)` waves, full but the last;
//! * the thread-group SGPR holds `threadgroup_size_in_waves = ceil(n / wave)`, the wave id `idx / wave` and `first_wave` on wave 0 (the append term 0);
//! * an invocation past `n` is a lane with no work-item: EXEC 0 (per invocation modes), or outside the first-`n`-lanes mask (wave-mask modes).
//!
//! Where the module takes it. Every bindless compute module of a group of more than one thread loads the push word (`ring::PUSH_CS_PARTIAL`) once
//! and branches on `word != 0` (a push constant: uniform for the whole launch). The `word == 0` path is the module's own entry with nothing added
//! (the constant divisors, the constant EXEC, the constant size word); the `word != 0` path overwrites the thread ids, the size word and EXEC with the
//! packed group's. In the early-exit form (`early_exit_ok`: no instruction that needs another invocation of the group) an invalid invocation returns,
//! so a valid one runs the module exactly as in a whole launch (and `known_active` holds). Otherwise the invalid invocations stay in the flow with
//! EXEC 0 (barriers, subgroup operations, lane reads see all the invocations) and the module loses its entry shortcut.
//!
//! The word: bits 0 to 29 the counts (10 bits each), bit 30 `ring::CS_PARTIAL_BY_LAST_GROUP`, bit 31 `ring::CS_PARTIAL_FROM_BLOCK`.

use super::{e, ok, ring, EmissionHook, R, T};
use crate::{Enc, Inst};
use rspirv::spirv::{BuiltIn, Word};

const COUNT_MASK: u32 = (1 << ring::CS_PARTIAL_BITS) - 1;

/// Bound the number of raw/view pairs copied solely to specialize the whole launch.
/// A measured 511-site module grew from 7 to 16 MB when duplicated. Use a conservative
/// 128-site cutoff for that expansion. The plan counts instructions, excludes direct
/// unpacks and is already available to both the store and normal translation.
pub(super) const SHARE_TEXEL_SITES: usize = 128;

pub(super) fn large_texel_body<H: EmissionHook>(tr: &T<'_, H>) -> bool {
    tr.spec.addresses && tr.fmt_plan.as_ref().is_some_and(|p| p.texels.len() >= SHARE_TEXEL_SITES)
}

/// The counts of the word's three axes (0: the whole axis).
pub fn counts_of(word: u32) -> [u32; 3] {
    [word & COUNT_MASK, (word >> ring::CS_PARTIAL_BITS) & COUNT_MASK, (word >> (2 * ring::CS_PARTIAL_BITS)) & COUNT_MASK]
}

/// What a tail group gives one invocation (the model of what `entry` emits; the unit tests check it for every count).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Packed {
    /// Threads of the tail group.
    pub n: u32,
    pub ids: [u32; 3],
    pub valid: bool,
    /// `threadgroup_size_in_waves`.
    pub waves: u32,
    /// This invocation's wave in the group.
    pub wave_id: u32,
    /// The thread-group SGPR (`mem::tg_size_sgpr` form).
    pub size_word: u32,
}

/// The packed group of a tail launch: `local` the full group size (per axis, 1 or more), `counts` the per-axis counts of this launch's tail
/// group (0 or any of them on an axis of one thread: the whole axis), `wave` 32 or 64.
pub fn layout(idx: u32, local: [u32; 3], counts: [u32; 3], wave: u32) -> Packed {
    let p: [u32; 3] = std::array::from_fn(|k| if local[k] <= 1 { 1 } else if counts[k] == 0 { local[k] } else { counts[k] });
    let n = p[0] * p[1] * p[2];
    let ids = [idx % p[0], (idx / p[0]) % p[1], idx / (p[0] * p[1])];
    let waves = n.div_ceil(wave);
    let wave_id = idx / wave;
    let size_word = if wave_id == 0 { 1 << 31 } else { 0 } | (wave_id & 31) << 20 | (waves & 63);
    Packed { n, ids, valid: idx < n, waves, wave_id, size_word }
}

/// The first `n` lanes of a wave as a (lo, hi) mask pair (the wave-mask modes' entry EXEC in a tail group).
pub fn first_lanes(n: u32, wave64: bool) -> (u32, u32) {
    let lo = if n >= 32 { u32::MAX } else { (1u32 << n) - 1 };
    let hi = if !wave64 || n <= 32 { 0 } else if n >= 64 { u32::MAX } else { (1u32 << (n - 32)) - 1 };
    (lo, hi)
}

/// Whether the module may be built in the early-exit form (see the module documentation): no instruction of the program needs another
/// invocation of the group (no workgroup barrier, LDS access, lane read or lane-layout instruction, cross-lane operation or mask read as a value) and
/// the translation uses no subgroup operation of its own for it (no lockstep, wave-mask or subgroup-wave mode, no wave-aggregated append, vote,
/// election or atomic-result read, no probe; the refusal ring's one function has subgroup reductions of its own, see `convergent_ops`). Vulkan (SPIR-V `OpControlBarrier`): a barrier must be executed by all
/// invocations of the workgroup, which is why an invocation may leave early only where the module has none; the output is checked again at the end
/// of the build (`convergent_ops`).
pub(super) fn early_exit_ok<H: EmissionHook>(tr: &T<'_, H>, code: &[Inst]) -> bool {
    if tr.lockstep || tr.wave_masks || tr.sg_waves || tr.spec.probe.is_some() || tr.spec.lane_votes || tr.spec.batched {
        return false;
    }
    if !tr.sg.leaders.is_empty() || !tr.elections.is_empty() || !tr.own_lane_reads.is_empty() {
        return false;
    }
    let none = crate::HashSet::<u32>::default();
    if crate::wavemask::reads_mask_values_except(code, tr.spec.wave64, &none) {
        return false;
    }
    !code.iter().any(|i| {
        let name = i.base_name().unwrap_or("");
        crate::cross_lane(i)
            || i.enc == Enc::Ds
            || name == "s_barrier"
            || name.starts_with("v_mbcnt_")
            || name.starts_with("v_writelane_")
            || name.starts_with("v_permlane")
            || name.starts_with("v_readlane_")
            || name.starts_with("v_readfirstlane_")
            || implicit_derivative(i, name)
    })
}

/// An image sample whose level comes from the derivatives of the neighbouring invocations (implicit LOD: no explicit level `_l`, `_lz` or gradients
/// `_d` in its name; `image_get_lod` likewise): Vulkan defines those derivatives only while the neighbours of the derivative group execute it too, so an
/// invocation that left early would change a valid one's result.
fn implicit_derivative(i: &Inst, name: &str) -> bool {
    i.enc == Enc::Mimg && (name.starts_with("image_sample") && !name.contains("_l") && !name.contains("_d") || name == "image_get_lod")
}

/// Whether a module's words hold an operation that needs the other invocations of the workgroup or subgroup: `OpControlBarrier` (224: Vulkan,
/// SPIR-V "Control Barrier": all invocations of the workgroup must execute it) and the `SPV_KHR_shader_ballot` operations (4421, 4422). An early-exit
/// module holding one is a translation fault ([`EARLY_EXIT_CONVERGENT`]). The `OpGroupNonUniform*` operations are not in the list: the program's own
/// lane operations are kept out of the early-exit form by name (`early_exit_ok`), and the ones the translation adds itself (the refusal ring's
/// gate reductions, the sample statistics' reductions) are `NonUniform` operations, which combine the invocations that reach them, as they do
/// under any divergence, so an invocation that left changes nothing for the ones that remain (a measured case: the ring function's
/// `OpGroupNonUniformBitwiseOr`, opcode 360, is in nearly every module of the game with unchecked buffers).
pub fn convergent_ops(spirv: &[u32]) -> bool {
    first_convergent_op(spirv).is_some()
}

/// The opcode of the first operation [`convergent_ops`] names, if any.
pub fn first_convergent_op(spirv: &[u32]) -> Option<u32> {
    let mut i = 5;
    while i < spirv.len() {
        let (op, wc) = (spirv[i] & 0xFFFF, ((spirv[i] >> 16) as usize).max(1));
        if op == 224 || op == 4421 || op == 4422 {
            return Some(op);
        }
        i += wc;
    }
    None
}

/// The named fault of an early-exit module with a convergent operation (a bug of `early_exit_ok`, never a game's program).
pub const EARLY_EXIT_CONVERGENT: &str = "partial_tail_early_exit_convergent";

/// Emits the tail entry: `if word != 0 { overwrite the thread ids, the size word and EXEC with the packed group's }`. Called once from
/// `mem::stage_inputs`, after the module's own entry values are stored (the whole-launch path). `tg_sreg` is the SGPR of the thread-group word
/// when RSRC2.TG_SIZE_EN is set, `tid_cnt` the number of thread id VGPRs beyond the first (RSRC2.TIDIG_COMP_CNT).
/// Cost: one push load and one uniform compare per invocation in a whole launch; in a tail launch about 3 integer divisions and 25 ALU
/// operations per invocation (the block read only when bit 31 is set).
pub(super) fn entry<H: EmissionHook>(tr: &mut T<'_, H>, word: Word, idx: Word, tid_cnt: u32, tg_sreg: Option<u32>) -> R<()> {
    if tr.cs_two_bodies {
        // The two-body form: the word's test comes at the body ([`bodies`]); the entry values stored so far are those of a whole launch.
        tr.cs_tail_entry = Some((word, idx, tid_cnt, tg_sreg));
        return Ok(());
    }
    let zero = tr.u(0);
    let tail = e(tr.b.i_not_equal(tr.t.bool_, None, word, zero))?;
    tr.guarded(tail, &mut |tr| body(tr, word, idx, tid_cnt, tg_sreg))?;
    tr.reset_vcache();
    tr.active_cache = None;
    Ok(())
}

/// Emits the module's body: once (every module but the two-body form), or twice behind the uniform test of the push word (`Spec::partial_tail`, the
/// two-body form, covcomp4). The program's whole-group needs (barriers, LDS, lane reads) keep every invocation in the flow, so a tail launch cannot
/// leave its invalid invocations early; but the entry shortcut (`known_active`: EXEC bit 0 is 1 at the entry) holds only in a whole launch. Word 0 runs the
/// body the module had before the word, with `known_active`; word not 0 overwrites the entry values with the packed group's ([`body`]) and runs the body
/// without it. SPIR-V: `OpSelectionMerge` + `OpBranchConditional` on a push-constant compare (uniform for the launch), the merge block unreachable
/// (both bodies return). The cost is the module's size (the body twice, measured by the census probe), not the work of a launch: a launch runs one body.
pub(super) fn bodies<H: EmissionHook>(tr: &mut T<'_, H>, emit: &mut dyn FnMut(&mut T<'_, H>) -> R<()>) -> R<()> {
    let Some((word, idx, tid_cnt, tg_sreg)) = tr.cs_tail_entry.take() else { return emit(tr) };
    let zero = tr.u(0);
    let tail = e(tr.b.i_not_equal(tr.t.bool_, None, word, zero))?;
    let (whole_b, tail_b, merge) = (tr.b.id(), tr.b.id(), tr.b.id());
    ok(tr.b.selection_merge(merge, rspirv::spirv::SelectionControl::NONE))?;
    ok(tr.b.branch_conditional(tail, tail_b, whole_b, []))?;
    e(tr.b.begin_block(Some(whole_b)))?;
    tr.reset_vcache();
    tr.active_cache = None;
    emit(tr)?;
    e(tr.b.begin_block(Some(tail_b)))?;
    let whole = std::mem::take(&mut tr.known_active);
    tr.reset_vcache();
    tr.active_cache = None;
    body(tr, word, idx, tid_cnt, tg_sreg)?;
    tr.reset_vcache();
    tr.active_cache = None;
    emit(tr)?;
    tr.known_active = whole;
    e(tr.b.begin_block(Some(merge)))?;
    ok(tr.b.unreachable())
}

fn bit_set<H: EmissionHook>(tr: &mut T<'_, H>, word: Word, bit: u32) -> R<Word> {
    let k = tr.u(bit);
    let moved = e(tr.b.shift_right_logical(tr.t.u32, None, word, k))?;
    let one = tr.u(1);
    let b = e(tr.b.bitwise_and(tr.t.u32, None, moved, one))?;
    let zero = tr.u(0);
    e(tr.b.i_not_equal(tr.t.bool_, None, b, zero))
}

fn body<H: EmissionHook>(tr: &mut T<'_, H>, word: Word, idx: Word, tid_cnt: u32, tg_sreg: Option<u32>) -> R<()> {
    let (u, bt) = (tr.t.u32, tr.t.bool_);
    let local = tr.spec.cs_local_size.map(|x| x.max(1));
    let by_last = bit_set(tr, word, 30)?;
    let from_block = bit_set(tr, word, 31)?;
    // The counts: the word's bits 0 to 29, or (bit 31) the dword the arguments kernel wrote into the SGPR data block (an indirect launch's thread
    // dimensions are GPU-written; the CPU never reads them). The block is read only on that path.
    let head = tr.current_label()?;
    let (then_b, merge) = (tr.b.id(), tr.b.id());
    ok(tr.b.selection_merge(merge, rspirv::spirv::SelectionControl::NONE))?;
    ok(tr.b.branch_conditional(from_block, then_b, merge, []))?;
    e(tr.b.begin_block(Some(then_b)))?;
    let blk = tr.sgpr_data_read(ring::CS_TAIL_DWORD)?;
    let then_end = tr.current_label()?;
    ok(tr.b.branch(merge))?;
    e(tr.b.begin_block(Some(merge)))?;
    let counts_word = e(tr.b.phi(u, None, [(blk, then_end), (word, head)]))?;
    // An indirect launch (bit 31) whose dimensions leave no partial group wrote counts of 0: nothing to do, the whole entry stays.
    let kmask = tr.u((1 << (3 * ring::CS_PARTIAL_BITS)) - 1);
    let counted = e(tr.b.bitwise_and(u, None, counts_word, kmask))?;
    let z0 = tr.u(0);
    let any = e(tr.b.i_not_equal(bt, None, counted, z0))?;
    tr.guarded(any, &mut |tr| overwrite(tr, counts_word, by_last, idx, tid_cnt, tg_sreg))
}

fn overwrite<H: EmissionHook>(tr: &mut T<'_, H>, counts_word: Word, by_last: Word, idx: Word, tid_cnt: u32, tg_sreg: Option<u32>) -> R<()> {
    let (u, bt) = (tr.t.u32, tr.t.bool_);
    let local = tr.spec.cs_local_size.map(|x| x.max(1));
    // The group's id and the launch's group count, for CS_PARTIAL_BY_LAST_GROUP.
    let wg = match tr.wg_id {
        Some(w) => w,
        None => return Err("no workgroup id".into()),
    };
    let nwg_var = tr.input(tr.t.v3u, Some(BuiltIn::NumWorkgroups), None);
    let nwg = e(tr.b.load(tr.t.v3u, None, nwg_var, None, []))?;
    let one = tr.u(1);
    let zero = tr.u(0);
    let mut p = [one; 3];
    for k in 0..3usize {
        if local[k] == 1 {
            continue;
        }
        let shift = tr.u(k as u32 * ring::CS_PARTIAL_BITS);
        let moved = e(tr.b.shift_right_logical(u, None, counts_word, shift))?;
        let mask = tr.u(COUNT_MASK);
        let count = e(tr.b.bitwise_and(u, None, moved, mask))?;
        let whole = e(tr.b.i_equal(bt, None, count, zero))?;
        let wid = e(tr.b.composite_extract(u, None, wg, [k as u32]))?;
        let n_k = e(tr.b.composite_extract(u, None, nwg, [k as u32]))?;
        let next = e(tr.b.i_add(u, None, wid, one))?;
        let is_last = e(tr.b.i_equal(bt, None, next, n_k))?;
        let not_by = e(tr.b.logical_not(bt, None, by_last))?;
        let last_ok = e(tr.b.logical_or(bt, None, not_by, is_last))?;
        let not_whole = e(tr.b.logical_not(bt, None, whole))?;
        let uses = e(tr.b.logical_and(bt, None, not_whole, last_ok))?;
        let full = tr.u(local[k]);
        p[k] = e(tr.b.select(u, None, uses, count, full))?;
    }
    // Thread ids: x fastest, as the whole launch's entry cuts them (`mem::stage_inputs`).
    let q1 = if local[0] > 1 { e(tr.b.u_div(u, None, idx, p[0]))? } else { idx };
    let ids = [
        if local[0] > 1 { e(tr.b.u_mod(u, None, idx, p[0]))? } else { zero },
        if local[1] > 1 { e(tr.b.u_mod(u, None, q1, p[1]))? } else { zero },
        if local[2] > 1 {
            if local[1] > 1 { e(tr.b.u_div(u, None, q1, p[1]))? } else { q1 }
        } else {
            zero
        },
    ];
    for k in 0..=tid_cnt.min(2) {
        tr.set_vreg_raw(k, ids[k as usize])?;
    }
    let pxy = e(tr.b.i_mul(u, None, p[0], p[1]))?;
    let n = e(tr.b.i_mul(u, None, pxy, p[2]))?;
    let valid = e(tr.b.u_less_than(bt, None, idx, n))?;
    // The thread-group word: the waves of the tail group, this wave's id, `first_wave` on wave 0 (`mem::tg_size_sgpr`'s form).
    if let Some(s) = tg_sreg {
        let (wave, shift) = if tr.spec.wave64 { (64u32, 6u32) } else { (32, 5) };
        let kw = tr.u(wave - 1);
        let up = e(tr.b.i_add(u, None, n, kw))?;
        let ks = tr.u(shift);
        let waves = e(tr.b.shift_right_logical(u, None, up, ks))?;
        let wave_id = e(tr.b.shift_right_logical(u, None, idx, ks))?;
        let k20 = tr.u(20);
        let at = e(tr.b.shift_left_logical(u, None, wave_id, k20))?;
        let first = e(tr.b.i_equal(bt, None, wave_id, zero))?;
        let kf = tr.u(1 << 31);
        let top = e(tr.b.select(u, None, first, kf, zero))?;
        let low = e(tr.b.bitwise_or(u, None, at, waves))?;
        let v = e(tr.b.bitwise_or(u, None, top, low))?;
        tr.set_sreg(s, v)?;
    }
    // EXEC.
    if tr.sg_waves {
        let (lo, hi) = tr.subgroup_ballot(valid)?;
        tr.set_sreg(crate::OP_EXEC_LO as u32, lo)?;
        tr.set_sreg(crate::OP_EXEC_HI as u32, hi)?;
    } else if tr.wave_masks {
        // The first `n` lanes. No shift by 32 or more (SPIR-V: a shift by the width or more is undefined): each mask is shifted by a count of
        // 0 to 31 and selected.
        let (all, k31, k32, k64) = (tr.u(u32::MAX), tr.u(31), tr.u(32), tr.u(64));
        let ge32 = e(tr.b.u_greater_than_equal(bt, None, n, k32))?;
        let sh = e(tr.b.bitwise_and(u, None, n, k31))?;
        let bit = e(tr.b.shift_left_logical(u, None, one, sh))?;
        let m = e(tr.b.i_sub(u, None, bit, one))?;
        let lo = e(tr.b.select(u, None, ge32, all, m))?;
        tr.set_sreg(crate::OP_EXEC_LO as u32, lo)?;
        let hi = if tr.spec.wave64 {
            let rest = e(tr.b.i_sub(u, None, n, k32))?;
            let rest = e(tr.b.select(u, None, ge32, rest, zero))?;
            let sh2 = e(tr.b.bitwise_and(u, None, rest, k31))?;
            let bit2 = e(tr.b.shift_left_logical(u, None, one, sh2))?;
            let m2 = e(tr.b.i_sub(u, None, bit2, one))?;
            let ge64 = e(tr.b.u_greater_than_equal(bt, None, n, k64))?;
            e(tr.b.select(u, None, ge64, all, m2))?
        } else {
            zero
        };
        tr.set_sreg(crate::OP_EXEC_HI as u32, hi)?;
    } else if tr.cs_early_exit {
        // An invocation with no work-item leaves; a valid one goes on with the entry values of a whole launch.
        let (cont, ret, after) = (tr.b.id(), tr.b.id(), tr.b.id());
        ok(tr.b.selection_merge(after, rspirv::spirv::SelectionControl::NONE))?;
        ok(tr.b.branch_conditional(valid, cont, ret, []))?;
        e(tr.b.begin_block(Some(ret)))?;
        ok(tr.b.ret())?;
        e(tr.b.begin_block(Some(cont)))?;
        ok(tr.b.branch(after))?;
        e(tr.b.begin_block(Some(after)))?;
    } else {
        let lo = e(tr.b.select(u, None, valid, one, zero))?;
        tr.set_sreg(crate::OP_EXEC_LO as u32, lo)?;
    }
    Ok(())
}
