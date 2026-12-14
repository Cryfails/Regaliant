use super::*;
use crate::gpu::native_frame::issue::seam::Recorder;
use rdna::seal::{Evaluation, EvaluationPolicy, RowKey};

pub(super) const PREDICATION: RowKey<'static> = RowKey {
    family: "wifcomp",
    owner: "compute.rs::observe_packet",
    check: "dispatch.predication",
    part: "0",
    prerequisite: "packet decoded",
};

#[inline(always)]
fn decide_predication_allows<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    predicated: bool,
) -> bool {
    if !predicated {
        rdna::decide!(P, evaluation, "wifcomp.dispatch.predication.accepted", true)
    } else {
        rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.predication.predicated",
            false
        )
    }
}

#[inline(always)]
pub(super) fn predication_allows<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    predicated: bool,
) -> bool {
    let decision = decide_predication_allows(evaluation, predicated);
    rdna::consume_decision!(P, evaluation, "wifcomp.dispatch.predication.use", decision)
}

pub(super) const ENABLE: RowKey<'static> = RowKey {
    family: "wifcomp",
    owner: "compute.rs::observe_packet",
    check: "dispatch.shader_enable",
    part: "0",
    prerequisite: "packet decoded",
};

#[inline(always)]
fn decide_execute_shader<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    initiator: u32,
) -> bool {
    if initiator & INITIATOR_COMPUTE_SHADER_EN != 0 || initiator & !INITIATOR_KNOWN != 0 {
        rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.shader_enable.accepted",
            true
        )
    } else {
        rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.shader_enable.no_launch",
            false
        )
    }
}

#[inline(always)]
pub(super) fn execute_shader<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    initiator: u32,
) -> bool {
    let decision = decide_execute_shader(evaluation, initiator);
    rdna::consume_decision!(
        P,
        evaluation,
        "wifcomp.dispatch.shader_enable.use",
        decision
    )
}

pub(super) const USER_SGPRS: RowKey<'static> = RowKey {
    family: "wifcomp",
    owner: "compute.rs::observe_packet",
    check: "dispatch.user_sgpr_count",
    part: "0",
    prerequisite: "dispatch selected",
};

#[inline(always)]
fn decide_user_sgprs_fit<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    count: u32,
) -> bool {
    if count <= MAX_USER_SGPRS {
        rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.user_sgpr_count.accepted",
            true
        )
    } else {
        rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.user_sgpr_count.over_limit",
            false
        )
    }
}

#[inline(always)]
pub(super) fn user_sgprs_fit<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    count: u32,
) -> bool {
    let decision = decide_user_sgprs_fit(evaluation, count);
    rdna::consume_decision!(
        P,
        evaluation,
        "wifcomp.dispatch.user_sgpr_count.use",
        decision
    )
}

pub(super) const PARTIAL: RowKey<'static> = RowKey {
    family: "wifcomp",
    owner: "compute.rs::observe_local",
    check: "dispatch.partial",
    part: "0",
    prerequisite: "dispatch selected per axis",
};

#[inline(always)]
fn decide_partial_count_is_clear<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    word: u32,
) -> bool {
    if word >> 16 == 0 {
        rdna::decide!(P, evaluation, "wifcomp.dispatch.partial.accepted", true)
    } else {
        rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.partial.partial_count",
            false
        )
    }
}

#[inline(always)]
pub(super) fn partial_count_is_clear<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    word: u32,
) -> bool {
    let decision = decide_partial_count_is_clear(evaluation, word);
    rdna::consume_decision!(P, evaluation, "wifcomp.dispatch.partial.use", decision)
}

pub(super) const PAST_END: RowKey<'static> = RowKey {
    family: "wifcomp",
    owner: "compute.rs::direct_launch",
    check: "dispatch.direct.past_end",
    part: "0",
    prerequisite: "direct launch per axis",
};

#[inline(always)]
fn decide_direct_axis_reaches_start<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    dim: u32,
    start: u32,
) -> bool {
    if dim >= start {
        rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.direct.past_end.accepted",
            true
        )
    } else {
        rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.direct.past_end.past_end",
            false
        )
    }
}

#[inline(always)]
pub(super) fn direct_axis_reaches_start<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    dim: u32,
    start: u32,
) -> bool {
    let decision = decide_direct_axis_reaches_start(evaluation, dim, start);
    rdna::consume_decision!(
        P,
        evaluation,
        "wifcomp.dispatch.direct.past_end.use",
        decision
    )
}

pub(super) const ALIGNMENT: RowKey<'static> = RowKey {
    family: "wifcomp",
    owner: "compute.rs::direct_launch",
    check: "dispatch.direct.alignment",
    part: "0",
    prerequisite: "direct thread dimensions per axis",
};

#[inline(always)]
fn decide_direct_start_aligned<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    start: u32,
    local: u32,
) -> bool {
    if dispatch_start_aligned(start, local) {
        rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.direct.alignment.accepted",
            true
        )
    } else {
        rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.direct.alignment.unaligned",
            false
        )
    }
}

#[inline(always)]
pub(super) fn direct_start_aligned<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    start: u32,
    local: u32,
) -> bool {
    let decision = decide_direct_start_aligned(evaluation, start, local);
    rdna::consume_decision!(
        P,
        evaluation,
        "wifcomp.dispatch.direct.alignment.use",
        decision
    )
}

pub(super) const WHOLE_THREADS: RowKey<'static> = RowKey {
    family: "wifcomp",
    owner: "compute.rs::direct_launch",
    check: "dispatch.direct.whole_threads",
    part: "0",
    prerequisite: "thread dimensions per axis",
};

#[inline(always)]
fn decide_direct_whole_threads<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    dim: u32,
    local: u32,
) -> bool {
    if dispatch_start_aligned(dim, local) {
        rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.direct.whole_threads.accepted",
            true
        )
    } else {
        rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.direct.whole_threads.rounded",
            false
        )
    }
}

#[inline(always)]
pub(super) fn direct_whole_threads<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    dim: u32,
    local: u32,
) -> bool {
    let decision = decide_direct_whole_threads(evaluation, dim, local);
    rdna::consume_decision!(
        P,
        evaluation,
        "wifcomp.dispatch.direct.whole_threads.use",
        decision
    )
}

pub(super) const BASE: RowKey<'static> = RowKey {
    family: "wifcomp",
    owner: "compute.rs::direct_launch",
    check: "dispatch.direct.base",
    part: "0",
    prerequisite: "aligned nonempty direct dispatch with a base per axis",
};

#[inline(always)]
fn decide_direct_base_fits<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    base: u32,
    count: u32,
    max: u32,
) -> bool {
    if dispatch_base_fits(base, count, max) {
        rdna::decide!(P, evaluation, "wifcomp.dispatch.direct.base.accepted", true)
    } else {
        rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.direct.base.over_limit",
            false
        )
    }
}

#[inline(always)]
pub(super) fn direct_base_fits<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    base: u32,
    count: u32,
    max: u32,
) -> bool {
    let decision = decide_direct_base_fits(evaluation, base, count, max);
    rdna::consume_decision!(P, evaluation, "wifcomp.dispatch.direct.base.use", decision)
}

pub(super) const ZERO_WORK: RowKey<'static> = RowKey {
    family: "wifcomp",
    owner: "compute.rs::direct_launch",
    check: "dispatch.zero_work",
    part: "0",
    prerequisite: "dispatch dimensions",
};

#[inline(always)]
fn decide_direct_count_nonzero<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    count: [u32; 3],
) -> bool {
    if !count.contains(&0) {
        rdna::decide!(P, evaluation, "wifcomp.dispatch.zero_work.accepted", true)
    } else {
        rdna::decide!(P, evaluation, "wifcomp.dispatch.zero_work.empty", false)
    }
}

#[inline(always)]
pub(super) fn direct_count_nonzero<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    count: [u32; 3],
) -> bool {
    let decision = decide_direct_count_nonzero(evaluation, count);
    rdna::consume_decision!(P, evaluation, "wifcomp.dispatch.zero_work.use", decision)
}

pub(super) const INDIRECT_EXTENT: RowKey<'static> = RowKey {
    family: "wifcomp",
    owner: "compute.rs::what_if_arguments",
    check: "dispatch.indirect.extent",
    part: "0",
    prerequisite: "indirect launch",
};

#[inline(always)]
fn decide_indirect_arguments<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    buffer: BufRef,
) -> BufRef {
    // Vulkan VkDispatchIndirectCommand is exactly the three u32 group
    // counts. The preceding arena lookup supplies their placement.
    rdna::decide!(
        P,
        evaluation,
        "wifcomp.dispatch.indirect.extent.accepted",
        BufRef { len: 12, ..buffer }
    )
}

#[inline(always)]
pub(super) fn adopt_indirect_arguments<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    buffer: BufRef,
) -> BufRef {
    let arguments = decide_indirect_arguments(evaluation, buffer);
    rdna::consume_decision!(
        P,
        evaluation,
        "wifcomp.dispatch.indirect.extent.use",
        arguments
    )
}

pub(super) const SGPR_BLOCK: RowKey<'static> = RowKey {
    family: "wifcomp",
    owner: "compute/survey.rs::survey_into",
    check: "dispatch.store.sgpr_block",
    part: "0",
    prerequisite: "plain program and analysed plan",
};

#[inline(always)]
fn decide_plain_sgpr_block_fits<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    dwords: u32,
) -> bool {
    if dwords <= SGPR_BLOCK_MAX {
        rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.store.sgpr_block.accepted",
            true
        )
    } else {
        rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.store.sgpr_block.over_limit",
            false
        )
    }
}

#[inline(always)]
pub(super) fn plain_sgpr_block_fits<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    dwords: u32,
) -> bool {
    let decision = decide_plain_sgpr_block_fits(evaluation, dwords);
    rdna::consume_decision!(
        P,
        evaluation,
        "wifcomp.dispatch.store.sgpr_block.use",
        decision
    )
}

pub(super) const MIP_READ: RowKey<'static> = RowKey {
    family: "wifcomp",
    owner: "compute/survey.rs::survey_resources",
    check: "dispatch.resource.storage_mip_read",
    part: "0",
    prerequisite: "storage image uses per-level views",
};

#[inline(always)]
fn decide_storage_mips_write_only<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    res: &rdna::analysis::Resource,
) -> bool {
    if res.written && !res.read {
        rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.resource.storage_mip_read.accepted",
            true
        )
    } else {
        rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.resource.storage_mip_read.reads_or_no_write",
            false
        )
    }
}

#[inline(always)]
pub(super) fn storage_mips_write_only<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    res: &rdna::analysis::Resource,
) -> bool {
    let decision = decide_storage_mips_write_only(evaluation, res);
    rdna::consume_decision!(
        P,
        evaluation,
        "wifcomp.dispatch.resource.storage_mip_read.use",
        decision
    )
}

pub(super) const MIP_SPAN: RowKey<'static> = RowKey {
    family: "wifcomp",
    owner: "compute/survey.rs::survey_resources",
    check: "dispatch.resource.storage_mip_span",
    part: "0",
    prerequisite: "storage image uses per-level views",
};

#[inline(always)]
fn decide_storage_mips_span_fits<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    t: &Tsharp,
) -> bool {
    if t.last_level >= t.base_level && t.last_level - t.base_level < tr::MIP_VIEWS {
        rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.resource.storage_mip_span.accepted",
            true
        )
    } else {
        rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.resource.storage_mip_span.invalid_span",
            false
        )
    }
}

#[inline(always)]
pub(super) fn storage_mips_span_fits<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    t: &Tsharp,
) -> bool {
    let decision = decide_storage_mips_span_fits(evaluation, t);
    rdna::consume_decision!(
        P,
        evaluation,
        "wifcomp.dispatch.resource.storage_mip_span.use",
        decision
    )
}

pub(super) const BUFFER_SPEC: RowKey<'static> = RowKey {
    family: "wifcomp",
    owner: "compute/survey.rs::survey_resources",
    check: "dispatch.resource.buffer_spec",
    part: "0",
    prerequisite: "decoded V# and stored slot",
};

#[inline(always)]
fn decide_buffer_spec_matches<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    formatted: bool,
    v: &Vsharp,
    actual: ResSpec,
) -> bool {
    if buffer_spec(formatted, v) == actual {
        rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.resource.buffer_spec.accepted",
            true
        )
    } else {
        rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.resource.buffer_spec.differs",
            false
        )
    }
}

#[inline(always)]
pub(super) fn buffer_spec_matches<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    formatted: bool,
    v: &Vsharp,
    actual: ResSpec,
) -> bool {
    let decision = decide_buffer_spec_matches(evaluation, formatted, v, actual);
    rdna::consume_decision!(
        P,
        evaluation,
        "wifcomp.dispatch.resource.buffer_spec.use",
        decision
    )
}

pub(super) const INITIATOR: RowKey<'static> = RowKey {
    family: "wifcomp",
    owner: "compute.rs::observe_packet",
    check: "dispatch.initiator",
    part: "0",
    prerequisite: "dispatch selected",
};

#[inline(always)]
fn decide_check_initiator<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    initiator: u32,
) -> Option<(&'static str, Option<u32>)> {
    let unknown = initiator & !INITIATOR_KNOWN;
    if unknown != 0 {
        rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.initiator.unknown_bits",
            Some((refusal::INITIATOR_BITS_UNKNOWN, Some(unknown)))
        )
    } else {
        rdna::decide!(P, evaluation, "wifcomp.dispatch.initiator.accepted", None)
    }
}

#[inline(always)]
pub(super) fn check_initiator<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    initiator: u32,
) -> Option<(&'static str, Option<u32>)> {
    let decision = decide_check_initiator(evaluation, initiator);
    rdna::consume_decision!(P, evaluation, "wifcomp.dispatch.initiator.use", decision)
}

pub(super) const PARTIAL_ENABLE: RowKey<'static> = RowKey {
    family: "wifcomp",
    owner: "compute.rs::observe_local",
    check: "dispatch.partial_enable",
    part: "0",
    prerequisite: "dispatch selected",
};

#[inline(always)]
fn decide_check_partial_enable<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    initiator: u32,
    regs: &Regs,
) -> bool {
    if initiator & INITIATOR_PARTIAL_TG_EN == 0 {
        rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.partial_enable.disabled",
            true
        )
    } else if (0..3).all(|k| partial_count_clear(regs.get(Space::Sh, REG_NUM_THREAD_X + k))) {
        rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.partial_enable.no_counts",
            false
        )
    } else {
        true
    }
}

#[inline(always)]
pub(super) fn check_partial_enable<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    initiator: u32,
    regs: &Regs,
) -> bool {
    let decision = decide_check_partial_enable(evaluation, initiator, regs);
    rdna::consume_decision!(
        P,
        evaluation,
        "wifcomp.dispatch.partial_enable.use",
        decision
    )
}

pub(super) const PARTIAL_TAIL: RowKey<'static> = RowKey {
    family: "wifcomp",
    owner: "compute.rs::whole_launch",
    check: "dispatch.partial_tail",
    part: "0",
    prerequisite: "dispatch packet decoded",
};

/// The last-group thread counts of a direct or indirect dispatch (covcomp2): what the dispatch initiator and COMPUTE_NUM_THREAD_X/Y/Z say about
/// a last thread group with fewer threads than the group. `words` are the three COMPUTE_NUM_THREAD registers ([15:0] NUM_THREAD_FULL, [31:16]
/// NUM_THREAD_PARTIAL), `dim` the packet's direct dimensions (None for an indirect dispatch, whose dimensions are in GPU memory).
///
/// Sources: Mesa gfx103.json (COMPUTE_NUM_THREAD_X: NUM_THREAD_FULL [15:0], NUM_THREAD_PARTIAL [31:16]; COMPUTE_DISPATCH_INITIATOR.PARTIAL_TG_EN [1],
/// USE_THREAD_DIMENSIONS [5]) and RADV `radv_get_dispatch_params` / `radv_emit_dispatch_packets` (mesa-radv_cmd_buffer.c lines 15724-15848): an
/// unaligned launch writes per axis the thread count of the last group, "If aligned, these should be an entire block size, not 0", and sets
/// PARTIAL_TG_EN only when one count differs from the block size; with the bit clear NUM_THREAD_PARTIAL is 0 (`memset`, a launch that is not
/// unaligned) and with it set every axis holds 1 to the block size. Its async-compute path keeps the dimensions in threads (USE_THREAD_DIMENSIONS)
/// together with PARTIAL_TG_EN and the same counts, and an unaligned indirect dispatch sets USE_THREAD_DIMENSIONS alone (:15750-15752). So:
/// * PARTIAL_TG_EN set, no dimension in threads: each axis holds 1 to its full count; a count equal to the full count is a whole last group (count 0 in
///   the result), any other is the thread count of the last group. A count of 0 (covcomp4; RADV writes "an entire block size, not 0" for an aligned
///   axis, so 0 is not the whole group) is the thread count of the last group taken literally, best evidence `partial_count_zero_last_group_empty`
///   (G391; no text reads otherwise, see `PartialTail::empty_last`): that axis' last group has no threads and launches nothing. All three zero (the
///   old `partial_tg_en_without_counts`) is that rule on every axis. A count above the full count is the one value left refused, `partial_group`:
///   no text defines what the CP does with it (read: Mesa gfx103.json and Linux gc_10_3_0_sh_mask.h name the field and its 16 bits only, the RDNA 2 and
///   RDNA 1 ISA guides and PAL's gfx9 PM4 packet headers do not mention it, RADV never writes it), so the PS5 result is unknowable.
/// * USE_THREAD_DIMENSIONS with direct dimensions: the last group of an axis has `dim mod full` threads (0: a whole last group), as the hardware
///   cuts the dimension in threads into groups (RADV passes `ceil(dim / block)` groups and the remainder as the partial count). With
///   PARTIAL_TG_EN also set the dimension decides (covcomp4, best evidence `thread_dimensions_decide_the_last_group`, G391): the dimension in threads
///   is the only thing that says how many groups there are, RADV writes the counts together with it (`dim + block - ALIGN_NPOT(dim, block)`, which is
///   `dim mod block`, or `block` for an aligned axis: the same last group as the remainder) and for an indirect unaligned launch the bit alone with
///   the counts 0 (`radv_get_dispatch_params`, :15750-15752), so with the dimension in threads the counts are never what makes the last group. The
///   registers' counts are then not read at all (a disagreement is no refusal).
/// * PARTIAL_TG_EN clear: the NUM_THREAD_PARTIAL halves are not read (the bit is the enable, and RADV writes the full count there); counted
///   (`PartialTail::inert_count`) when one holds a count that is neither 0 nor the full count.
/// * An indirect dispatch has no CPU-known last group (covcomp3): the counts PARTIAL_TG_EN gives apply to the launch's last group on each axis
///   (`wifcomp.dispatch.partial_tail.indirect_counts`, push word bit `ring::CS_PARTIAL_BY_LAST_GROUP`); thread dimensions in GPU memory give
///   counts the arguments job makes on the device and the module reads from the SGPR block (`...indirect_dims`, `ring::CS_PARTIAL_FROM_BLOCK`).
///   An axis with an empty last group (count 0) has the job take one group off its count (`ARGS_EMPTY_LAST`). No CPU read of GPU memory.
/// A count is at most 1023 (a last group has fewer threads than the group, and a group has at most 1024), so the push word's 10-bit fields hold it.
/// Cost: a few compares per dispatch with a nonzero half or thread dimensions; the dispatches of the saved frames take the first compare.
#[inline(always)]
fn decide_partial_tail_of<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    initiator: u32,
    words: [u32; 3],
    dim: Option<[u32; 3]>,
) -> Result<PartialTail, &'static str> {
    let enable = initiator & INITIATOR_PARTIAL_TG_EN != 0;
    let thread = initiator & INITIATOR_USE_THREAD_DIMENSIONS != 0;
    let full = words.map(|w| (w & 0xFFFF).max(1));
    let half = words.map(|w| w >> 16);
    let mut counts = [0u32; 3];
    let mut empty_last = [false; 3];
    let mut inert_count = false;
    if enable && !thread {
        if (0..3).any(|k| half[k] > full[k]) {
            return rdna::decide!(P, evaluation, "wifcomp.dispatch.partial_tail.out_of_range", Err(refusal::PARTIAL_GROUP));
        }
        empty_last = std::array::from_fn(|k| half[k] == 0);
        counts = std::array::from_fn(|k| if half[k] == full[k] { 0 } else { half[k] });
    } else if !enable {
        inert_count = (0..3).any(|k| half[k] != 0 && half[k] != full[k]);
    }
    let tail = |counts: [u32; 3], indirect_dims: bool| PartialTail { counts, inert_count, indirect_dims, empty_last };
    if thread && dim.is_none() {
        // An indirect launch with thread dimensions: the dimensions are GPU-written, so the last group's counts are made on the device
        // (`ArgsJob::tail_dst`, `ring::CS_PARTIAL_FROM_BLOCK`); the registers' counts, when PARTIAL_TG_EN gave some, are not read.
        return rdna::decide!(P, evaluation, "wifcomp.dispatch.partial_tail.indirect_dims", Ok(tail([0; 3], true)));
    }
    if thread && let Some(dim) = dim {
        // The dimension in threads decides (see above): the registers' counts, if any, are not read.
        counts = std::array::from_fn(|k| dim[k] % full[k]);
        return if counts != [0; 3] {
            rdna::decide!(P, evaluation, "wifcomp.dispatch.partial_tail.thread_dims", Ok(tail(counts, false)))
        } else if inert_count {
            rdna::decide!(P, evaluation, "wifcomp.dispatch.partial_tail.thread_dims_inert_without_enable", Ok(tail(counts, false)))
        } else {
            rdna::decide!(P, evaluation, "wifcomp.dispatch.partial_tail.thread_dims_whole", Ok(PartialTail::default()))
        };
    }
    if counts != [0; 3] && dim.is_none() {
        // PARTIAL_TG_EN counts on an indirect launch: the groups are GPU-written, the counts apply to the launch's last group on each axis
        // (`ring::CS_PARTIAL_BY_LAST_GROUP`).
        rdna::decide!(P, evaluation, "wifcomp.dispatch.partial_tail.indirect_counts", Ok(tail(counts, false)))
    } else if counts != [0; 3] {
        rdna::decide!(P, evaluation, "wifcomp.dispatch.partial_tail.tail", Ok(tail(counts, false)))
    } else if empty_last != [false; 3] {
        rdna::decide!(P, evaluation, "wifcomp.dispatch.partial_tail.empty_last", Ok(tail(counts, false)))
    } else if inert_count {
        rdna::decide!(P, evaluation, "wifcomp.dispatch.partial_tail.inert_without_enable", Ok(tail(counts, false)))
    } else {
        rdna::decide!(P, evaluation, "wifcomp.dispatch.partial_tail.whole", Ok(PartialTail::default()))
    }
}

#[inline(always)]
pub(super) fn partial_tail_of<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    initiator: u32,
    words: [u32; 3],
    dim: Option<[u32; 3]>,
) -> Result<PartialTail, &'static str> {
    let decision = decide_partial_tail_of(evaluation, initiator, words, dim);
    rdna::consume_decision!(P, evaluation, "wifcomp.dispatch.partial_tail.use", decision)
}

pub(super) const PARTIAL_PROGRAM: RowKey<'static> = RowKey {
    family: "wifcomp",
    owner: "compute.rs::registers_refusal",
    check: "dispatch.partial_tail.program",
    part: "0",
    prerequisite: "dispatch selected",
};

/// COMPUTE_PGM_RSRC2.TG_SIZE_EN (bit 10): the launch gives the program the thread group size word (waves in the group, wave id), a count of waves that
/// a partial last group would change (RDNA 2 ISA, COMPUTE_PGM_RSRC2).
pub(in crate::gpu::native_frame) const RSRC2_TG_SIZE_EN: u32 = 1 << 10;

/// A launch with a partial last group (counts from the registers, or the device's, `PartialTail::indirect_dims`) runs a program whose module takes
/// the partial-group push word (`CsProgram::partial_tail`: every bindless compute module of a group of more than one thread, wave-mask and
/// subgroup-wave modes and lane-layout programs included: the module gives a tail group the packed layout of `rdna::translate::partial_tail`, whose
/// packing of the waves is best evidence, named `partial_group_packed`). A launch of whole groups takes any program. A program of one thread has no
/// partial group (its module has no word, and no launch of it can leave a last group short). `unmasked` stays for a stored program made without
/// the word (the plain, non-bindless form has no fixed push range to read it from; the stored programs of the game are bindless).
/// Cost: one compare of three words and two flags per dispatch; the program checks only for a partial launch.
#[inline(always)]
fn decide_partial_tail_program<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    tail: &PartialTail,
    prog: &CsProgram,
) -> Option<(&'static str, u32)> {
    if tail.counts == [0; 3] && !tail.indirect_dims {
        return rdna::decide!(P, evaluation, "wifcomp.dispatch.partial_tail.program.whole", None);
    }
    if !prog.partial_tail {
        if prog.object.local_size.iter().map(|&x| x.max(1)).product::<u32>() == 1 {
            return rdna::decide!(P, evaluation, "wifcomp.dispatch.partial_tail.program.one_thread", None);
        }
        return rdna::decide!(P, evaluation, "wifcomp.dispatch.partial_tail.program.unmasked", Some((refusal::PARTIAL_TAIL_MODULE_UNMASKED, 0)));
    }
    match prog.uses {
        Err(why) => rdna::decide!(P, evaluation, "wifcomp.dispatch.partial_tail.program.unscanned", Some((why, 0))),
        Ok(_) => rdna::decide!(P, evaluation, "wifcomp.dispatch.partial_tail.program.carried", None),
    }
}

#[inline(always)]
pub(super) fn partial_tail_program<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    tail: &PartialTail,
    prog: &CsProgram,
) -> Option<(&'static str, u32)> {
    let decision = decide_partial_tail_program(evaluation, tail, prog);
    rdna::consume_decision!(P, evaluation, "wifcomp.dispatch.partial_tail.program.use", decision)
}

pub(super) const PROGRAM_USE: RowKey<'static> = RowKey {
    family: "wifcomp",
    owner: "compute.rs::program_use_refusal",
    check: "dispatch.program_use",
    part: "0",
    prerequisite: "dispatch selected",
};

/// The `FieldRule::ProgramUse` fields (PRIV, FWD_PROGRESS, SCRATCH_EN, SHARED_VGPR_CNT) and a trap temporary read: each nonzero value passes for a
/// program whose code cannot see it (`reguse`, the record's `uses`) and is refused by its own name for a program that can.
/// * A source operand that is a trap temporary (TTMP0..15) holds the trap handler's values, which a launch does not give (RDNA2 ISA 3.10, 3.12):
///   refused whatever PRIV says (`ttmp_read_unprivileged`). Census (covcomp3, 8981 programs): 0 read a TTMP, 479 write one only; the PS5's
///   result is unknowable from any source read (the ISA gives a handler's values, a launch has none), so the named refusal stays.
/// * PRIV with a TTMP name or a hardware-state read: `priv_trap_handler_mode` (PRIV set in 0 headers).
/// * FWD_PROGRESS with a backward loop over a memory read: `fwd_progress_memory_read_loop` (0 headers set the bit: 0 programs reach it; Vulkan
///   gives no forward-progress guarantee between invocations of a dispatch, so no PC way makes a cross-wave spin run).
/// * SCRATCH_EN with a scratch-offset read: `scratch_offset_read`; SHARED_VGPR_CNT with a reachable shared VGPR: `shared_vgpr_reachable`.
/// Cost per dispatch: three register reads, three ands and one compare while all four fields are zero (every dispatch of the saved frames); a
/// nonzero field adds one field test and one test of the program record's flags (no code is read at a dispatch).
#[inline(always)]
fn decide_program_use<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    regs: &Regs,
    prog: &CsProgram,
) -> Option<(&'static str, u32)> {
    let c = checks();
    let rsrc1 = regs.get(Space::Sh, REG_RSRC1) & c.use_rsrc1;
    let rsrc2 = regs.get(Space::Sh, REG_RSRC2) & c.use_rsrc2;
    let rsrc3 = regs.get(Space::Sh, REG_RSRC3) & c.use_rsrc3;
    let field = |name: &str| FIELDS.iter().find(|f| f.name == name).map_or(0, Field::address);
    if prog.uses.is_ok_and(|u| u.ttmp_read) {
        return rdna::decide!(P, evaluation, "wifcomp.dispatch.program_use.ttmp_read", Some((refusal::TTMP_READ_UNPRIVILEGED, field("COMPUTE_PGM_RSRC1.PRIV"))));
    }
    if rsrc1 | rsrc2 | rsrc3 == 0 {
        return rdna::decide!(P, evaluation, "wifcomp.dispatch.program_use.none", None);
    }
    let on = |name: &str| {
        let f = FIELDS.iter().find(|f| f.name == name).expect("a ProgramUse field");
        regs.get(Space::Sh, f.index) & f.mask() != 0
    };
    // A program that could not be scanned is refused by the name of why, for the first field that needs the scan (PRIV, FWD_PROGRESS, SCRATCH_EN).
    let scanned = ["COMPUTE_PGM_RSRC1.PRIV", "COMPUTE_PGM_RSRC1.FWD_PROGRESS", "COMPUTE_PGM_RSRC2.SCRATCH_EN"].into_iter().find(|name| on(name));
    if let (Some(name), Err(why)) = (scanned, prog.uses) {
        return rdna::decide!(P, evaluation, "wifcomp.dispatch.program_use.unscanned", Some((why, field(name))));
    }
    if let Ok(uses) = prog.uses {
        if on("COMPUTE_PGM_RSRC1.PRIV") && (uses.names_ttmp || uses.reads_hw_state) {
            return rdna::decide!(P, evaluation, "wifcomp.dispatch.program_use.priv_trap_handler", Some((refusal::PRIV_TRAP_HANDLER_MODE, field("COMPUTE_PGM_RSRC1.PRIV"))));
        }
        if on("COMPUTE_PGM_RSRC1.FWD_PROGRESS") && uses.memory_read_loop {
            return rdna::decide!(P, evaluation, "wifcomp.dispatch.program_use.fwd_progress_loop", Some((refusal::FWD_PROGRESS_MEMORY_READ_LOOP, field("COMPUTE_PGM_RSRC1.FWD_PROGRESS"))));
        }
        if on("COMPUTE_PGM_RSRC2.SCRATCH_EN") && uses.scratch_touched {
            return rdna::decide!(P, evaluation, "wifcomp.dispatch.program_use.scratch_read", Some((refusal::SCRATCH_OFFSET_READ, field("COMPUTE_PGM_RSRC2.SCRATCH_EN"))));
        }
    }
    if on("COMPUTE_PGM_RSRC3.SHARED_VGPR_CNT") && !prog.vgprs.is_ok_and(|e| !e.relative) {
        return rdna::decide!(P, evaluation, "wifcomp.dispatch.program_use.shared_vgpr", Some((refusal::SHARED_VGPR_REACHABLE, field("COMPUTE_PGM_RSRC3.SHARED_VGPR_CNT"))));
    }
    rdna::decide!(P, evaluation, "wifcomp.dispatch.program_use.pass", None)
}

#[inline(always)]
pub(super) fn program_use<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    regs: &Regs,
    prog: &CsProgram,
) -> Option<(&'static str, u32)> {
    let decision = decide_program_use(evaluation, regs, prog);
    rdna::consume_decision!(P, evaluation, "wifcomp.dispatch.program_use.use", decision)
}

pub(super) const INDIRECT_START: RowKey<'static> = RowKey {
    family: "wifcomp",
    owner: "compute.rs::run_observation",
    check: "dispatch.indirect.start",
    part: "0",
    prerequisite: "indirect launch per axis",
};

#[inline(always)]
fn decide_check_indirect_start<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    start: [u32; 3],
) -> Result<(), &'static str> {
    if start == [0; 3] {
        rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.indirect.start.from_origin",
            Ok(())
        )
    } else {
        rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.indirect.start.offset",
            Err(refusal::INDIRECT_DISPATCH_START_OFFSET)
        )
    }
}

#[inline(always)]
pub(super) fn check_indirect_start<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    start: [u32; 3],
) -> Result<(), &'static str> {
    let decision = decide_check_indirect_start(evaluation, start);
    rdna::consume_decision!(
        P,
        evaluation,
        "wifcomp.dispatch.indirect.start.use",
        decision
    )
}

pub(super) const INDIRECT_WRITER: RowKey<'static> = RowKey {
    family: "wifcomp",
    owner: "compute.rs::run_observation",
    check: "dispatch.indirect.writer",
    part: "0",
    prerequisite: "indirect launch",
};

#[inline(always)]
fn decide_check_indirect_writer<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    unrun: &super::super::issue::seam::UnrunBook<'_>,
    range: GuestRange,
) -> bool {
    if unrun.covers_indirect(range) {
        rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.indirect.writer.unrun",
            true
        )
    } else {
        rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.indirect.writer.clear",
            false
        )
    }
}

#[inline(always)]
pub(super) fn check_indirect_writer<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    unrun: &super::super::issue::seam::UnrunBook<'_>,
    range: GuestRange,
) -> bool {
    let decision = decide_check_indirect_writer(evaluation, unrun, range);
    rdna::consume_decision!(
        P,
        evaluation,
        "wifcomp.dispatch.indirect.writer.use",
        decision
    )
}

/// Visit the exact storage views given to this dispatch. A mip outside the
/// bound view cannot be written by the prepared mip-selection code.
pub(in crate::gpu::native_frame) fn image_outputs(
    bound: &[super::Bound],
    mut visit: impl FnMut(usize, super::Surface, u32, (u32, u32), &[u32; 8]) -> Result<(), &'static str>,
) -> Result<(), &'static str> {
    use super::{Bound, Tsharp};
    use crate::gpu::native_frame::images;
    for binding in bound {
        match binding {
            Bound::Image { res, surface, words, written: true, .. } => {
                visit(*res, *surface, images::view_base_level(&Tsharp::decode(words)), images::texture_layers(words), words)?;
            }
            Bound::Mips { res, words, levels, surfaces, .. } => {
                let t = Tsharp::decode(words);
                let layers = images::texture_layers(words);
                for (level, mip) in storage_mip_levels(&t, levels) {
                    let surface = surfaces.get(level as usize).ok_or("dispatch_output_view_unavailable")?;
                    visit(*res, *surface, mip, layers, words)?;
                }
            }
            _ => {}
        }
    }
    Ok(())
}

pub(super) fn storage_mip_levels<'a>(
    texture: &'a super::Tsharp, levels: &'a [u32],
) -> impl Iterator<Item = (u32, u32)> + 'a {
    levels.iter().filter_map(|&relative| {
        texture.base_level.checked_add(relative).filter(|&mip| mip <= texture.last_level)
            .map(|mip| (relative, mip))
    })
}

/// One unconditional immediate DWORD store at byte zero of the bound V#.
/// The launch and descriptor are checked independently by the caller.
pub(in crate::gpu::native_frame) fn immediate_dword(code: &[rdna::Inst], plan: &rdna::analysis::Plan) -> Option<(usize, u32)> {
    let [value, store, end] = code else { return None };
    if value.name()? != "v_mov_b32" || value.ext != rdna::Ext::None
        || store.name()? != "buffer_store_dword" || store.enc != rdna::Enc::Mubuf
        || store.vdst() != value.vdst() || store.buf_offset() != 0 || store.buf_idxen() || store.buf_offen()
        || store.buf_soffset() != 128 || !end.is_endpgm()
    {
        return None;
    }
    let &(res, None) = plan.inst_res.get(&store.pc)? else { return None };
    let v = plan.resources.get(res)?;
    if v.kind != rdna::analysis::ResKind::Buffer || !v.written || v.read || v.atomic || v.formatted {
        return None;
    }
    let word = match value.src(0) {
        n @ 128..=192 => u32::from(n - 128),
        n @ 193..=208 => 0u32.wrapping_sub(u32::from(n - 192)),
        rdna::OP_LITERAL => value.lit?,
        _ => return None,
    };
    Some((res, word))
}

/// A sampled scene value can make a comparison pair unreachable before
/// any of its descriptors are used. Eligibility is per instruction and
/// independent of the values of the guarded comparison's own constants.
pub(in crate::gpu::native_frame) struct NonzeroComparison {
    pub pc: u32,
    pub source: usize,
    pub pair: (usize, usize),
    pub local: [u32; 3],
}

pub(in crate::gpu::native_frame) fn nonzero_comparison(
    code: &[rdna::Inst], plan: &rdna::analysis::Plan, rsrc2: u32, (image, sampler): (usize, usize),
) -> Option<NonzeroComparison> {
    use rdna::{Enc, Ext, OP_VGPR0};
    let entry = code.iter().take_while(|i| i.name() == Some("s_inst_prefetch")).count();
    let load = code[entry..].iter().position(|i| i.name() == Some("image_load"))? + entry;
    let [read, wait, cmp, skip] = code.get(load..load + 4)? else { return None };
    let &(source, None) = plan.inst_res.get(&read.pc)? else { return None };
    if source >= image.min(sampler) || !plan.resources.get(source).is_some_and(|r| r.read && !r.written)
        || read.mimg_dim() != 1 || read.mimg_dmask() != 1 || read.mimg_a16() || read.mimg_d16() || read.w0 & (3 << 16) != 0
        || read.mimg_addr_vgpr(0) == read.mimg_addr_vgpr(1)
        || wait.name()? != "s_waitcnt" || cmp.name()? != "v_cmpx_neq_f32" || cmp.ext != Ext::None
        || cmp.src(0) != 128 || cmp.src(1) != OP_VGPR0 + read.vdst() || skip.name()? != "s_cbranch_execz"
        || rsrc2 & (3 << 7) != 3 << 7 || (rsrc2 >> 11) & 3 != 1
    {
        return None;
    }
    let user = ((rsrc2 >> 1) & 31) as u16;
    let mut local = [1; 3];
    let mut seen = [false; 2];
    for i in code.get(entry..entry + 2)? {
        let axis = usize::from(i.src(0).checked_sub(user)?);
        if axis >= 2 || seen[axis] || i.enc != Enc::Vop3 || i.name()? != "v_lshl_add_u32"
            || i.src(2) != OP_VGPR0 + axis as u16 || i.ext != Ext::None || i.vop3_clamp()
            || i.vop3_abs() | i.vop3_neg() | i.vop3_omod() | i.vop3_opsel() != 0
            || !(128..=143).contains(&i.src(1)) || u32::from(i.vdst()) != read.mimg_addr_vgpr(axis as u32)
            || i.vdst() <= 1
        {
            return None;
        }
        seen[axis] = true;
        local[axis] = 1 << (i.src(1) - 128);
    }
    if !code.get(entry + 2..load)?.iter().all(|i| match i.enc {
        Enc::Smem => i.name().is_some_and(|name| name.starts_with("s_load_dword")
            && usize::from(i.sdst()) + super::super::storeproof::smem_width(name) <= 106),
        Enc::Sopp => i.name() == Some("s_waitcnt"),
        Enc::Vop1 => i.name() == Some("v_mov_b32")
            && (0..2).all(|axis| u32::from(i.vdst()) != read.mimg_addr_vgpr(axis)),
        _ => false,
    }) {
        return None;
    }
    let target = skip.branch_target()?;
    if target <= skip.pc || !code.iter().any(|i| i.pc == target) {
        return None;
    }
    let mut compares = false;
    for i in code {
        let name = i.name()?;
        if matches!(name, "s_setpc_b64" | "s_swappc_b64" | "s_call_b64" | "s_rfe_b64")
            || i.pc >= target && i.branch_target().is_some_and(|pc| pc < target)
        {
            return None;
        }
        if let Some(&(r, s)) = plan.inst_res.get(&i.pc)
            && (r == image || s == Some(sampler) || r == sampler)
        {
            if i.pc <= skip.pc || i.pc >= target || (r, s) != (image, Some(sampler))
                || !super::super::images::is_compare_sample(name)
            {
                return None;
            }
            compares = true;
        }
    }
    compares.then_some(NonzeroComparison { pc: read.pc, source, pair: (image, sampler), local })
}

/// Pair overlapping reads and a following field reached through a separate
/// view of the same backing, with the same byte coordinates in that buffer.
pub(super) fn shares_indirect_record(
    launch: Option<(GuestRange, BufRef)>, binding: GuestRange, buffer: BufRef,
) -> bool {
    let (Some((launch, args)), Ok(end)) = (launch, super::super::resource::checked_end(binding)) else {
        return false;
    };
    let shared = launch.base.max(binding.base);
    end > launch.base && super::super::resource::checked_end(launch).is_ok_and(|end| end >= binding.base)
        && args.buffer == buffer.buffer
        && args.offset.checked_add(shared - launch.base).is_some_and(|offset| {
            buffer.offset.checked_add(shared - binding.base) == Some(offset)
        })
}

#[test]
fn shared_argument_record_includes_the_next_field_on_the_same_backing() {
    use ash::vk::{self, Handle};
    let launch = GuestRange { base: 0x1000, len: 12 };
    let args = BufRef { buffer: vk::Buffer::from_raw(1), offset: 0x100, len: 12 };
    let field = GuestRange { base: launch.base + 12, len: 4 };
    let binding = BufRef { offset: args.offset + 12, len: 4, ..args };
    assert!(shares_indirect_record(Some((launch, args)), field, binding));
    assert!(!shares_indirect_record(Some((launch, args)), field, BufRef { buffer: vk::Buffer::from_raw(2), ..binding }));
    assert!(!shares_indirect_record(Some((launch, args)), field, BufRef { offset: 0, ..binding }));
}

#[test]
fn w3_saved_kernel_access() {
    use super::super::{file_host::Save, savefmt::BLOCK, storeproof};
    use std::path::PathBuf;

    let saves = PathBuf::from(std::env::var_os("RPERF_JOINED_SAVES").expect("path to the capture directory"));
    let save = Save::open(&saves.join("title-0e11cdec")).unwrap();
    let blocks = save.frame_blocks(3).unwrap();
    let read = |address: u64, size: usize| {
        let start = address & !(BLOCK - 1);
        let block = save.raw_block(blocks[&start]).unwrap();
        let offset = (address - start) as usize;
        block[offset..offset + size].chunks_exact(4)
            .map(|word| u32::from_le_bytes(word.try_into().unwrap())).collect::<Vec<_>>()
    };
    let analyse = |address, size, rsrc2: u32, local| {
        let words = read(address, size);
        let code = rdna::decode_native_program(&words).unwrap();
        let plan = rdna::analysis::analyze_native(&code, ((rsrc2 >> 1) & 31) as u16, 0,
            &rdna::analysis::Seeds::of_launch(local, rsrc2));
        assert!(plan.errors.is_empty(), "{:?}", plan.errors);
        (code, plan)
    };
    let (code, plan) = analyse(0x1008898d00, 0x7e0, 0x984, [8, 8, 1]);
    let pairs = super::compare::compare_pairs(&code, &plan);
    let guard = nonzero_comparison(&code, &plan, 0x984, pairs[0]).expect("recorded shadow branch");
    assert_eq!(guard.local, [8, 8, 1]);
    assert!(plan.resources[guard.source].read);
    assert!(plan.resources.iter().any(|resource| resource.kind == rdna::analysis::ResKind::Image && resource.written));

    let (code, plan) = analyse(0x100889a200, 0x480, 4, [1; 3]);
    let accesses = storeproof::buffer_accesses(&code, &plan, 4);
    let index = code.iter().find(|inst| inst.base_name() == Some("buffer_store_dword")).unwrap();
    let access = &accesses[plan.inst_res[&index.pc].0];
    assert_eq!(access.reads.as_deref(), Some(&[(0, 12)][..]));
    assert_eq!(access.writes.as_deref(), Some(&[(12, 4, true)][..]));
    assert!(!super::compare::compare_pairs(&code, &plan).is_empty());
    let descriptor = super::Vsharp::decode(&read(0x11e4700050, 16));
    assert_eq!((descriptor.stride, descriptor.oob_select, descriptor.extent()), (16, 0, 16));
    let placement = GuestRange { base: descriptor.base, len: descriptor.extent() };
    let span = super::fixed_buffer_span(descriptor, placement).unwrap();
    let receipts = super::super::ranges::fixed_buffer_clips(span, access.writes.as_ref().unwrap().iter().copied());
    assert_eq!(receipts, Some(vec![(GuestRange { base: placement.base + 12, len: 4 }, true)]));

    let (code, plan) = analyse(0x100889c300, 0x370, 0x40084, [512, 1, 1]);
    let accesses = storeproof::buffer_accesses(&code, &plan, 0x40084);
    let index = code.iter().find(|inst| inst.base_name() == Some("buffer_store_dword")).unwrap();
    let resource = plan.inst_res[&index.pc].0;
    assert!(plan.resources[resource].read && plan.resources[resource].written);
    assert!(accesses[resource].writes.is_none());

    for (address, size, additive) in [
        (0x1008939700, 0x200, false),
        (0x1008939c00, 0x3a0, false),
        (0x100893a300, 0x310, true),
    ] {
        let (code, plan) = analyse(address, size, 0x984, [8, 8, 1]);
        let store = code.iter().find(|inst| inst.base_name() == Some("image_store")).unwrap();
        let resource = plan.inst_res[&store.pc].0;
        assert_eq!(plan.resources[resource].read, additive);
        let shapes = storeproof::prove(&code, &plan, resource, 0x984).unwrap();
        let rects = storeproof::dispatch_rects(&shapes, &[], [8, 4, 1], [8, 8, 1], true, (0, 1));
        assert!(storeproof::rects_cover(rects.iter().map(|&(_, _, rect)| rect), 64, 32));
        assert!(!storeproof::rects_cover(rects.iter().map(|&(_, _, rect)| rect), 65, 32));
    }
    assert!(storeproof::rects_cover([(0, 0, 64, 16), (0, 16, 64, 32)].into_iter(), 64, 32));
    assert!(!storeproof::rects_cover([(0, 0, 64, 16), (0, 17, 64, 32)].into_iter(), 64, 32));
}

pub(super) const INDIRECT_PLACEMENT: RowKey<'static> = RowKey {
    family: "wifcomp",
    owner: "compute.rs::what_if_arguments",
    check: "dispatch.indirect.placement",
    part: "0",
    prerequisite: "indirect launch",
};

#[inline(always)]
fn decide_place_indirect<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    arena: &dyn Arena,
    range: GuestRange,
) -> Result<BufRef, &'static str> {
    match arena.locate(range) {
        result @ Ok(_) => rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.indirect.placement.mapped",
            result
        ),
        result @ Err(_) => rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.indirect.placement.unmapped",
            result
        ),
    }
}

#[inline(always)]
pub(super) fn place_indirect<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    arena: &dyn Arena,
    range: GuestRange,
) -> Result<BufRef, &'static str> {
    let decision = decide_place_indirect(evaluation, arena, range);
    rdna::consume_decision!(
        P,
        evaluation,
        "wifcomp.dispatch.indirect.placement.use",
        decision
    )
}

pub(super) const HEADER_MATCH: RowKey<'static> = RowKey {
    family: "wifcomp",
    owner: "compute/survey.rs::survey_into",
    check: "dispatch.store.header_match",
    part: "0",
    prerequisite: "store program and register operands",
};

#[inline(always)]
fn decide_check_store_header_match<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    local: [u32; 3],
    regs: &Regs,
    prog: &CsProgram,
) -> bool {
    if local == prog.object.local_size && rsrc2_matches_header(regs.get(Space::Sh, REG_RSRC2), prog.rsrc2) {
        rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.store.header_match.matches",
            true
        )
    } else {
        rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.store.header_match.differs",
            false
        )
    }
}

#[inline(always)]
pub(super) fn check_store_header_match<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    local: [u32; 3],
    regs: &Regs,
    prog: &CsProgram,
) -> bool {
    let decision = decide_check_store_header_match(evaluation, local, regs, prog);
    rdna::consume_decision!(
        P,
        evaluation,
        "wifcomp.dispatch.store.header_match.use",
        decision
    )
}

pub(super) const HEADER_DECODE: RowKey<'static> = RowKey {
    family: "wifcomp",
    owner: "compute/survey.rs::survey_into",
    check: "dispatch.store.header_decode",
    part: "0",
    prerequisite: "store id has multiple headers",
};

#[inline(always)]
fn decide_decode_store_header<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    regs: &Regs,
) -> Result<DispatchHeader, &'static str> {
    let mut local = [0u32; 3];
    for (k, l) in local.iter_mut().enumerate() {
        let w = regs.get(Space::Sh, REG_NUM_THREAD_X + k as u32);
        if w >> 16 != 0 {
            return rdna::decide!(
                P,
                evaluation,
                "wifcomp.dispatch.store.header_decode.partial",
                Err(refusal::PARTIAL_GROUP)
            );
        }
        *l = w & 0xffff;
    }
    rdna::decide!(
        P,
        evaluation,
        "wifcomp.dispatch.store.header_decode.decoded",
        Ok(DispatchHeader {
            rsrc2: regs.get(Space::Sh, REG_RSRC2),
            local
        })
    )
}

#[inline(always)]
pub(super) fn decode_store_header<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    regs: &Regs,
) -> Result<DispatchHeader, &'static str> {
    let decision = decide_decode_store_header(evaluation, regs);
    rdna::consume_decision!(
        P,
        evaluation,
        "wifcomp.dispatch.store.header_decode.use",
        decision
    )
}

pub(super) const GFX_ORDER: RowKey<'static> = RowKey {
    family: "wifcomp",
    owner: "compute/survey.rs::survey_into",
    check: "dispatch.store.gfx_order",
    part: "0",
    prerequisite: "analysed program on graphics queue",
};

#[inline(always)]
fn decide_gfx_order_allowed<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    order: WaveOrder,
    queue: u32,
) -> bool {
    if order == WaveOrder::Refused && queue == crate::gpu::GFX {
        rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.store.gfx_order.unproved",
            false
        )
    } else {
        rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.store.gfx_order.allowed",
            true
        )
    }
}

#[inline(always)]
pub(super) fn gfx_order_allowed<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    order: WaveOrder,
    queue: u32,
) -> bool {
    let decision = decide_gfx_order_allowed(evaluation, order, queue);
    rdna::consume_decision!(
        P,
        evaluation,
        "wifcomp.dispatch.store.gfx_order.use",
        decision
    )
}

pub(super) const APPEND_ORDER: RowKey<'static> = RowKey {
    family: "wifcomp",
    owner: "compute/survey.rs::survey_into",
    check: "dispatch.store.append_order",
    part: "0",
    prerequisite: "analysed program and ordered append set",
};

#[inline(always)]
fn decide_append_order_allowed<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    order: WaveOrder,
    initiator: u32,
) -> bool {
    if order == WaveOrder::Refused && initiator & INITIATOR_ORDERED_APPEND != 0 {
        rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.store.append_order.unproved",
            false
        )
    } else {
        rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.store.append_order.allowed",
            true
        )
    }
}

#[inline(always)]
pub(super) fn append_order_allowed<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    order: WaveOrder,
    initiator: u32,
) -> bool {
    let decision = decide_append_order_allowed(evaluation, order, initiator);
    rdna::consume_decision!(
        P,
        evaluation,
        "wifcomp.dispatch.store.append_order.use",
        decision
    )
}

pub(super) const BINDING_COUNT: RowKey<'static> = RowKey {
    family: "wifcomp",
    owner: "compute/survey.rs::survey_into",
    check: "dispatch.store.binding_count",
    part: "0",
    prerequisite: "analysed plan and strict stored bindings",
};

#[inline(always)]
fn decide_program_bindings_match<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    plan: &Plan,
    prog: &CsProgram,
) -> bool {
    let same = plan.resources.len() == prog.bindings.len()
        && plan
            .resources
            .iter()
            .zip(&prog.bindings)
            .enumerate()
            .all(|(i, (r, b))| {
                let kind = match r.kind {
                    ResKind::Buffer | ResKind::Global => BindKind::Buffer,
                    ResKind::Image => BindKind::Image,
                    ResKind::Sampler => BindKind::Sampler,
                    ResKind::ImageTable => BindKind::ImageTable,
                };
                b.res as usize == i && b.kind == kind && b.writes == r.written
            });
    if same {
        rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.store.binding_count.matches",
            true
        )
    } else {
        rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.store.binding_count.differs",
            false
        )
    }
}

#[inline(always)]
pub(super) fn program_bindings_match<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    plan: &Plan,
    prog: &CsProgram,
) -> bool {
    let decision = decide_program_bindings_match(evaluation, plan, prog);
    rdna::consume_decision!(
        P,
        evaluation,
        "wifcomp.dispatch.store.binding_count.use",
        decision
    )
}

pub(super) const SCALAR_POINTER: RowKey<'static> = RowKey {
    family: "wifcomp",
    owner: "compute/survey.rs::survey_resources",
    check: "dispatch.resource.scalar_pointer",
    part: "0",
    prerequisite: "scalar load uses a pointer",
};

#[inline(always)]
fn decide_read_scalar_pointer<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    guest: &super::super::guest::GuestReader<'_, false, impl Watch>,
    ptr: &rdna::analysis::Ptr,
    user: &[u32],
    code_base: u64,
) -> Result<Addr, Why> {
    match guest.chain_ptr(ptr, user, code_base) {
        result @ Ok(Addr::Known(_)) => rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.resource.scalar_pointer.host",
            result
        ),
        result @ Ok(Addr::Gpu(_)) => rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.resource.scalar_pointer.deferred",
            result
        ),
        result @ Err(_) => rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.resource.scalar_pointer.refused",
            result
        ),
    }
}

#[inline(always)]
pub(super) fn read_scalar_pointer<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    guest: &super::super::guest::GuestReader<'_, false, impl Watch>,
    ptr: &rdna::analysis::Ptr,
    user: &[u32],
    code_base: u64,
) -> Result<Addr, Why> {
    let decision = decide_read_scalar_pointer(evaluation, guest, ptr, user, code_base);
    rdna::consume_decision!(
        P,
        evaluation,
        "wifcomp.dispatch.resource.scalar_pointer.use",
        decision
    )
}

pub(super) const SCALAR_WORD: RowKey<'static> = RowKey {
    family: "wifcomp",
    owner: "compute/survey.rs::survey_resources",
    check: "dispatch.resource.scalar_word",
    part: "0",
    prerequisite: "scalar load pointer known",
};

#[inline(always)]
fn decide_read_scalar_word<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    guest: &super::super::guest::GuestReader<'_, false, impl Watch>,
    address: u64,
) -> Result<u32, Why> {
    match guest.word(address) {
        result @ Ok(_) => rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.resource.scalar_word.read",
            result
        ),
        result @ Err(_) => rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.resource.scalar_word.refused",
            result
        ),
    }
}

#[inline(always)]
pub(super) fn read_scalar_word<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    guest: &super::super::guest::GuestReader<'_, false, impl Watch>,
    address: u64,
) -> Result<u32, Why> {
    let decision = decide_read_scalar_word(evaluation, guest, address);
    rdna::consume_decision!(
        P,
        evaluation,
        "wifcomp.dispatch.resource.scalar_word.use",
        decision
    )
}

pub(super) const DESCRIPTOR_WORD: RowKey<'static> = RowKey {
    family: "wifcomp",
    owner: "compute/survey.rs::survey_resources",
    check: "dispatch.resource.descriptor_word",
    part: "0",
    prerequisite: "V# T# or S# operand word",
};

#[inline(always)]
fn decide_read_descriptor_word<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    guest: &super::super::guest::GuestReader<'_, false, impl Watch>,
    prov: &rdna::analysis::Prov,
    user: &[u32],
    code_base: u64,
) -> Result<Val, Why> {
    match guest.chain_prov(prov, user, code_base) {
        result @ Ok(Val::Known(_)) => rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.resource.descriptor_word.host",
            result
        ),
        result @ Ok(Val::Gpu(_)) => rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.resource.descriptor_word.deferred",
            result
        ),
        result @ Err(_) => rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.resource.descriptor_word.refused",
            result
        ),
    }
}

#[inline(always)]
pub(super) fn read_descriptor_word<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    guest: &super::super::guest::GuestReader<'_, false, impl Watch>,
    prov: &rdna::analysis::Prov,
    user: &[u32],
    code_base: u64,
) -> Result<Val, Why> {
    let decision = decide_read_descriptor_word(evaluation, guest, prov, user, code_base);
    rdna::consume_decision!(
        P,
        evaluation,
        "wifcomp.dispatch.resource.descriptor_word.use",
        decision
    )
}

pub(super) const RESOURCE_SLOT: RowKey<'static> = RowKey {
    family: "wifcomp",
    owner: "compute/survey.rs::survey_resources",
    check: "dispatch.resource.slot",
    part: "0",
    prerequisite: "analysed resource and store entries",
};

#[inline(always)]
fn decide_lookup_resource_slot<'a, P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    slots: &'a ComputeSlots,
    index: usize,
) -> Option<&'a ResSlot> {
    match slots.res.iter().find(|slot| slot.res as usize == index) {
        result @ Some(_) => rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.resource.slot.found",
            result
        ),
        None => rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.resource.slot.missing",
            None
        ),
    }
}

#[inline(always)]
pub(super) fn lookup_resource_slot<'a, P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    slots: &'a ComputeSlots,
    index: usize,
) -> Option<&'a ResSlot> {
    let decision = decide_lookup_resource_slot(evaluation, slots, index);
    rdna::consume_decision!(
        P,
        evaluation,
        "wifcomp.dispatch.resource.slot.use",
        decision
    )
}

pub(super) const BUFFER_SIZE: RowKey<'static> = RowKey {
    family: "wifcomp",
    owner: "compute/survey.rs::survey_resources",
    check: "dispatch.resource.buffer_size",
    part: "0",
    prerequisite: "access range proved",
};

#[inline(always)]
fn decide_require_buffer_size<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    require: impl FnOnce() -> Result<u64, &'static str>,
) -> Result<u64, &'static str> {
    match require() {
        result @ Ok(_) => rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.resource.buffer_size.proved",
            result
        ),
        result @ Err(_) => rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.resource.buffer_size.unproved",
            result
        ),
    }
}

#[inline(always)]
pub(super) fn require_buffer_size<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    size: Option<u64>,
    kind: ResKind,
) -> Result<u64, &'static str> {
    require_buffer_size_with(evaluation, || super::super::ranges::require_bytes(size, kind))
}

#[inline(always)]
pub(super) fn require_buffer_size_with<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    require: impl FnOnce() -> Result<u64, &'static str>,
) -> Result<u64, &'static str> {
    let decision = decide_require_buffer_size(evaluation, require);
    rdna::consume_decision!(
        P,
        evaluation,
        "wifcomp.dispatch.resource.buffer_size.use",
        decision
    )
}

pub(super) const RESOURCE_BACKING: RowKey<'static> = RowKey {
    family: "wifcomp",
    owner: "compute/survey.rs::survey_resources",
    check: "dispatch.resource.backing",
    part: "0",
    prerequisite: "analysed resource",
};

#[inline(always)]
fn decide_require_resource_backing<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    require: impl FnOnce() -> Result<Option<Option<u64>>, &'static str>,
) -> Result<Option<Option<u64>>, &'static str> {
    match require() {
        result @ Ok(_) => rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.resource.backing.proved",
            result
        ),
        result @ Err(_) => rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.resource.backing.conflict",
            result
        ),
    }
}

#[inline(always)]
pub(super) fn require_resource_backing<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    backings: &super::super::ranges::TableBackings,
    index: usize,
) -> Result<Option<Option<u64>>, &'static str> {
    require_resource_backing_with(evaluation, || backings.bytes(index))
}

#[inline(always)]
pub(super) fn require_resource_backing_with<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    require: impl FnOnce() -> Result<Option<Option<u64>>, &'static str>,
) -> Result<Option<Option<u64>>, &'static str> {
    let decision = decide_require_resource_backing(evaluation, require);
    rdna::consume_decision!(
        P,
        evaluation,
        "wifcomp.dispatch.resource.backing.use",
        decision
    )
}

pub(super) const STORAGE_NULL: RowKey<'static> = RowKey {
    family: "wifcomp",
    owner: "compute.rs::SeamCompute::place",
    check: "dispatch.device.storage_null",
    part: "0",
    prerequisite: "zero-byte storage binding",
};

#[inline(always)]
fn decide_storage_null_available<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    allowed: impl FnOnce() -> bool,
) -> bool {
    if allowed() {
        rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.device.storage_null.available",
            true
        )
    } else {
        rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.device.storage_null.unsupported",
            false
        )
    }
}

#[inline(always)]
pub(super) fn storage_null_available<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    storage: bool,
    gpu: &dyn CsGpu,
) -> bool {
    storage_null_available_with(evaluation, || !storage || gpu.null_storage())
}

#[inline(always)]
pub(super) fn storage_null_available_with<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    allowed: impl FnOnce() -> bool,
) -> bool {
    let decision = decide_storage_null_available(evaluation, allowed);
    rdna::consume_decision!(
        P,
        evaluation,
        "wifcomp.dispatch.device.storage_null.use",
        decision
    )
}

pub(super) const STORAGE_EXTENT: RowKey<'static> = RowKey {
    family: "wifcomp",
    owner: "compute.rs::SeamCompute::place",
    check: "dispatch.device.storage_extent",
    part: "0",
    prerequisite: "positive storage binding length",
};

#[inline(always)]
fn decide_storage_range_fits<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    fits: impl FnOnce() -> bool,
) -> bool {
    if fits() {
        rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.device.storage_extent.fits",
            true
        )
    } else {
        rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.device.storage_extent.over_limit",
            false
        )
    }
}

#[inline(always)]
pub(super) fn storage_range_fits<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    storage: bool,
    len: u64,
    gpu: &dyn CsGpu,
) -> bool {
    storage_range_fits_with(evaluation, || !storage || len <= gpu.max_range())
}

#[inline(always)]
pub(super) fn storage_range_fits_with<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    fits: impl FnOnce() -> bool,
) -> bool {
    let decision = decide_storage_range_fits(evaluation, fits);
    rdna::consume_decision!(
        P,
        evaluation,
        "wifcomp.dispatch.device.storage_extent.use",
        decision
    )
}

pub(super) const STORAGE_WINDOW: RowKey<'static> = RowKey {
    family: "wifcomp",
    owner: "compute.rs::SeamCompute::place",
    check: "dispatch.device.storage_window",
    part: "0",
    prerequisite: "storage buffer placement",
};

#[inline(always)]
fn decide_place_storage_window<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    offset: u64,
    len: u64,
    alignment: u64,
    max: u64,
    watch: impl Watch,
) -> Result<(u64, u64, u32), &'static str> {
    match super::super::ranges::storage_window_with(offset, len, alignment, max, watch) {
        result @ Ok(_) => rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.device.storage_window.placed",
            result
        ),
        result @ Err(_) => rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.device.storage_window.refused",
            result
        ),
    }
}

#[inline(always)]
pub(super) fn place_storage_window<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    offset: u64,
    len: u64,
    alignment: u64,
    max: u64,
    watch: impl Watch,
) -> Result<(u64, u64, u32), &'static str> {
    let decision = decide_place_storage_window(evaluation, offset, len, alignment, max, watch);
    rdna::consume_decision!(
        P,
        evaluation,
        "wifcomp.dispatch.device.storage_window.use",
        decision
    )
}

pub(super) const BUFFER_PLACE: RowKey<'static> = RowKey {
    family: "wifcomp",
    owner: "compute/survey.rs::survey_resources",
    check: "dispatch.resource.buffer_place",
    part: "0",
    prerequisite: "known range and size",
};

#[inline(always)]
fn decide_locate_compute_buffer<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    locate: impl FnOnce() -> Result<BufRef, &'static str>,
) -> Result<BufRef, &'static str> {
    match locate() {
        result @ Ok(_) => rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.resource.buffer_place.mapped",
            result
        ),
        result @ Err(_) => rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.resource.buffer_place.unmapped",
            result
        ),
    }
}

#[inline(always)]
pub(super) fn locate_compute_buffer<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    arena: &dyn Arena,
    range: GuestRange,
) -> Result<BufRef, &'static str> {
    locate_compute_buffer_with(evaluation, || arena.locate(range))
}

#[inline(always)]
pub(super) fn locate_compute_buffer_with<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    locate: impl FnOnce() -> Result<BufRef, &'static str>,
) -> Result<BufRef, &'static str> {
    let decision = decide_locate_compute_buffer(evaluation, locate);
    rdna::consume_decision!(
        P,
        evaluation,
        "wifcomp.dispatch.resource.buffer_place.use",
        decision
    )
}

pub(super) const STORE_ID: RowKey<'static> = RowKey {
    family: "wifcomp",
    owner: "compute/survey.rs::survey_into",
    check: "dispatch.store.id",
    part: "0",
    prerequisite: "registered compute program",
};

#[inline(always)]
fn decide_lookup_store_id<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    store: &dyn ComputeStore,
    id: &ComputeId,
) -> Result<CsProgram, &'static str> {
    match store.compute(id) {
        result @ Ok(_) => rdna::decide!(P, evaluation, "wifcomp.dispatch.store.id.unique", result),
        result @ Err(refusal::STORE_HEADER_AMBIGUOUS) => {
            rdna::decide!(P, evaluation, "wifcomp.dispatch.store.id.by_header", result)
        }
        result @ Err(refusal::STORE_SPEC_AMBIGUOUS) => {
            rdna::decide!(P, evaluation, "wifcomp.dispatch.store.id.by_specs", result)
        }
        result @ Err(_) => {
            rdna::decide!(P, evaluation, "wifcomp.dispatch.store.id.refused", result)
        }
    }
}

#[inline(always)]
pub(super) fn lookup_store_id<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    store: &dyn ComputeStore,
    id: &ComputeId,
) -> Result<CsProgram, &'static str> {
    let decision = decide_lookup_store_id(evaluation, store, id);
    rdna::consume_decision!(P, evaluation, "wifcomp.dispatch.store.id.use", decision)
}

pub(super) const STORE_HEADER: RowKey<'static> = RowKey {
    family: "wifcomp",
    owner: "compute/survey.rs::survey_into",
    check: "dispatch.store.header",
    part: "0",
    prerequisite: "store header decoded",
};

#[inline(always)]
fn decide_lookup_store_header<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    store: &dyn ComputeStore,
    id: &ComputeId,
    header: &DispatchHeader,
) -> Result<CsProgram, &'static str> {
    match store.compute_by_header(id, header) {
        result @ Ok(_) => {
            rdna::decide!(P, evaluation, "wifcomp.dispatch.store.header.found", result)
        }
        result @ Err(_) => rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.store.header.refused",
            result
        ),
    }
}

#[inline(always)]
pub(super) fn lookup_store_header<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    store: &dyn ComputeStore,
    id: &ComputeId,
    header: &DispatchHeader,
) -> Result<CsProgram, &'static str> {
    let decision = decide_lookup_store_header(evaluation, store, id, header);
    rdna::consume_decision!(P, evaluation, "wifcomp.dispatch.store.header.use", decision)
}

pub(super) const STORE_SPEC_LOOKUP: RowKey<'static> = RowKey {
    family: "wifcomp",
    owner: "compute/survey.rs::survey_into",
    check: "dispatch.store.spec_lookup",
    part: "0",
    prerequisite: "resource specs known",
};

#[inline(always)]
fn decide_lookup_store_specs<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    store: &dyn ComputeStore,
    id: &ComputeId,
    specs: &DispatchSpecs,
    addresses: bool,
) -> Result<CsProgram, &'static str> {
    match store.compute_for(id, specs, addresses) {
        result @ Ok(_) => rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.store.spec_lookup.found",
            result
        ),
        result @ Err(_) => rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.store.spec_lookup.refused",
            result
        ),
    }
}

#[inline(always)]
pub(super) fn lookup_store_specs<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    store: &dyn ComputeStore,
    id: &ComputeId,
    specs: &DispatchSpecs,
    addresses: bool,
) -> Result<CsProgram, &'static str> {
    let decision = decide_lookup_store_specs(evaluation, store, id, specs, addresses);
    rdna::consume_decision!(
        P,
        evaluation,
        "wifcomp.dispatch.store.spec_lookup.use",
        decision
    )
}

pub(super) const STORE_SLOTS: RowKey<'static> = RowKey {
    family: "wifcomp",
    owner: "compute/survey.rs::survey_into",
    check: "dispatch.store.slots",
    part: "0",
    prerequisite: "strict store program identified",
};

#[inline(always)]
fn decide_lookup_store_slots<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    slots: &dyn ComputeSlotSource,
    stand_in: Option<&LaxProgram>,
    specs: Option<(&DispatchSpecs, bool)>,
    by_header: Option<&DispatchHeader>,
    id: &ComputeId,
) -> Result<ComputeSlots, &'static str> {
    let result = match (stand_in, specs) {
        (Some(lax), _) => {
            return rdna::decide!(
                P,
                evaluation,
                "wifcomp.dispatch.store.slots.stand_in",
                Ok(lax.slots.clone())
            );
        }
        (None, Some((specs, addresses))) => slots.slots_for(id, specs, addresses),
        (None, None) => match by_header {
            Some(header) => slots.slots_by_header(id, header),
            None => slots.slots(id),
        },
    };
    match result {
        result @ Ok(_) => {
            rdna::decide!(P, evaluation, "wifcomp.dispatch.store.slots.found", result)
        }
        result @ Err(_) => rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.store.slots.refused",
            result
        ),
    }
}

#[inline(always)]
pub(super) fn lookup_store_slots<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    slots: &dyn ComputeSlotSource,
    stand_in: Option<&LaxProgram>,
    specs: Option<(&DispatchSpecs, bool)>,
    by_header: Option<&DispatchHeader>,
    id: &ComputeId,
) -> Result<ComputeSlots, &'static str> {
    let decision = decide_lookup_store_slots(evaluation, slots, stand_in, specs, by_header, id);
    rdna::consume_decision!(P, evaluation, "wifcomp.dispatch.store.slots.use", decision)
}

pub(super) const STORE_PLAN: RowKey<'static> = RowKey {
    family: "wifcomp",
    owner: "compute/survey.rs::survey_into",
    check: "dispatch.store.plan",
    part: "0",
    prerequisite: "code and input registers known",
};

#[inline(always)]
fn decide_adopt_compute_plan<
    P: EvaluationPolicy,
    C: allwhy::Census,
    Pic: PicturePolicy,
    W: allwhy::what_if::Policy,
    F: super::super::fixcompc::TracePolicy,
>(
    evaluation: &mut Evaluation<'_, P>,
    compute: &mut SeamCompute<C, Pic, W>,
    arena: &dyn Arena,
    program: u64,
    address: u64,
    rsrc2: u32,
    seeds: rdna::analysis::Seeds,
    fill_trace: &mut super::super::fixcompc::Trace<'_, F>,
    prove_copy: impl FnOnce(&[rdna::Inst], u16) -> Result<super::super::copyproof::CopyShape, &'static str>,
) -> Result<Arc<Analysed>, Why> {
    let key = (program, address, rsrc2, seeds);
    if let Some(cached) = compute.facts.get(&key) {
        // Do not issue a new origin for a cached plan without the original
        // evaluation identity.
        return cached.clone().map_err(|reason| Why::at(reason, address));
    }
    let analysed = SeamCompute::<C, Pic, W>::analyse_with_copy_proof(arena, program, address, rsrc2, seeds, fill_trace, prove_copy);
    compute.facts.insert(key, analysed.clone());
    match analysed.map_err(|reason| Why::at(reason, address)) {
        result @ Ok(_) => rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.store.plan.analysed",
            result
        ),
        result @ Err(_) => {
            rdna::decide!(P, evaluation, "wifcomp.dispatch.store.plan.refused", result)
        }
    }
}

#[inline(always)]
pub(super) fn adopt_compute_plan_with<
    P: EvaluationPolicy,
    C: allwhy::Census,
    Pic: PicturePolicy,
    W: allwhy::what_if::Policy,
    F: super::super::fixcompc::TracePolicy,
>(
    evaluation: &mut Evaluation<'_, P>,
    compute: &mut SeamCompute<C, Pic, W>,
    arena: &dyn Arena,
    program: u64,
    address: u64,
    rsrc2: u32,
    seeds: rdna::analysis::Seeds,
    fill_trace: &mut super::super::fixcompc::Trace<'_, F>,
) -> Result<Arc<Analysed>, Why> {
    adopt_compute_plan_with_copy(
        evaluation, compute, arena, program, address, rsrc2, seeds, fill_trace, super::super::copyproof::prove,
    )
}

#[inline(always)]
pub(super) fn adopt_compute_plan_with_copy<
    P: EvaluationPolicy,
    C: allwhy::Census,
    Pic: PicturePolicy,
    W: allwhy::what_if::Policy,
    F: super::super::fixcompc::TracePolicy,
>(
    evaluation: &mut Evaluation<'_, P>,
    compute: &mut SeamCompute<C, Pic, W>,
    arena: &dyn Arena,
    program: u64,
    address: u64,
    rsrc2: u32,
    seeds: rdna::analysis::Seeds,
    fill_trace: &mut super::super::fixcompc::Trace<'_, F>,
    prove_copy: impl FnOnce(&[rdna::Inst], u16) -> Result<super::super::copyproof::CopyShape, &'static str>,
) -> Result<Arc<Analysed>, Why> {
    let decision =
        decide_adopt_compute_plan(evaluation, compute, arena, program, address, rsrc2, seeds, fill_trace, prove_copy);
    rdna::consume_decision!(P, evaluation, "wifcomp.dispatch.store.plan.use", decision)
}


#[inline(always)]
pub(super) fn adopt_compute_plan<
    P: EvaluationPolicy,
    C: allwhy::Census,
    Pic: PicturePolicy,
    W: allwhy::what_if::Policy,
>(
    evaluation: &mut Evaluation<'_, P>,
    compute: &mut SeamCompute<C, Pic, W>,
    arena: &dyn Arena,
    program: u64,
    address: u64,
    rsrc2: u32,
    seeds: rdna::analysis::Seeds,
) -> Result<Arc<Analysed>, Why> {
    adopt_compute_plan_with(
        evaluation, compute, arena, program, address, rsrc2, seeds,
        &mut super::super::fixcompc::Trace::off(&mut ()),
    )
}

pub(super) const STORE_SPECS: RowKey<'static> = RowKey {
    family: "wifcomp",
    owner: "compute/survey.rs::survey_into",
    check: "dispatch.store.specs",
    part: "0",
    prerequisite: "store id has multiple specs",
};

#[inline(always)]
fn decide_adopt_dispatch_specs<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, specs: impl FnOnce() -> Result<(Vec<Option<ResSpec>>, bool), Why>,
) -> Result<(Vec<Option<ResSpec>>, bool), Why> {
    match specs() {
        result @ Ok(_) => rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.store.specs.decoded",
            result
        ),
        result @ Err(_) => rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.store.specs.refused",
            result
        ),
    }
}

#[inline(always)]
pub(super) fn adopt_dispatch_specs_from<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, specs: impl FnOnce() -> Result<(Vec<Option<ResSpec>>, bool), Why>,
) -> Result<(Vec<Option<ResSpec>>, bool), Why> {
    let decision = decide_adopt_dispatch_specs(evaluation, specs);
    rdna::consume_decision!(P, evaluation, "wifcomp.dispatch.store.specs.use", decision)
}

#[cfg(test)]
pub(super) fn adopt_dispatch_specs<
    P: EvaluationPolicy,
    C: allwhy::Census,
    Pic: PicturePolicy,
    W: allwhy::what_if::Policy,
>(
    evaluation: &mut Evaluation<'_, P>,
    compute: &mut SeamCompute<C, Pic, W>,
    arena: &dyn Arena,
    unrun: Option<super::super::issue::seam::BookRef<'_>>,
    at: &At,
    regs: &Regs,
    program: u64,
) -> Result<(Vec<Option<ResSpec>>, bool), Why> {
    adopt_dispatch_specs_from(evaluation, || compute.dispatch_specs(arena, unrun, at, regs, program))
}

pub(super) const BUFFER_WRITER: RowKey<'static> = RowKey {
    family: "wifcomp",
    owner: "compute/survey.rs::survey_resources",
    check: "dispatch.resource.buffer_writer",
    part: "0",
    prerequisite: "buffer range read",
};

#[inline(always)]
fn decide_check_buffer_writer<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    unrun: &super::super::issue::seam::UnrunBook<'_>,
    range: GuestRange,
) -> bool {
    if unrun.covers(range) {
        rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.resource.buffer_writer.unrun",
            true
        )
    } else {
        rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.resource.buffer_writer.clean",
            false
        )
    }
}

#[inline(always)]
pub(super) fn check_buffer_writer<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    unrun: &super::super::issue::seam::UnrunBook<'_>,
    range: GuestRange,
) -> bool {
    let decision = decide_check_buffer_writer(evaluation, unrun, range);
    rdna::consume_decision!(
        P,
        evaluation,
        "wifcomp.dispatch.resource.buffer_writer.use",
        decision
    )
}

pub(super) const VSHARP_RANGE: RowKey<'static> = RowKey {
    family: "wifcomp",
    owner: "compute/survey.rs::survey_resources",
    check: "dispatch.resource.buffer_range",
    part: "0",
    prerequisite: "decoded V# or known global access",
};

pub(super) const OVERWRITE_WRITE_ONLY: RowKey<'static> = RowKey {
    family: "wifcomp",
    owner: "compute/overwrite.rs::stores_only",
    check: "dispatch.overwrite.write_only",
    part: "0",
    prerequisite: "analysed resource per kind/write/read/atomic",
};

/// Whether the code reads TEXELS of this image resource (n20cq item 2): an atomic, or a read the program's own instructions on it make
/// (`ImageUses::reads_texels`: a sample, a gather, a fetch, a compare form, an unnamed opcode, or no declared use at all). The plan's
/// `read` flag is set by every MIMG op that is not a store (`rdna::analysis`), so a size query (`image_get_resinfo`), a LOD query
/// (`image_get_lod`) are `read` there although they return no texel (RDNA2 ISA 8.2 MIMG; the same rule `ImageUses::reads_texels` gives
/// the image store). The flag is waived only when a shape query explains it and no instruction names a texel read: a `read` flag that
/// no instruction explains stays a read (fails safe). The plan flag itself is left as it is: the translator reads it. A resource the
/// plan does not mark `read` is never a texel read, whatever `uses` says.
pub(in crate::gpu::native_frame) fn reads_texels_of(res: &rdna::analysis::Resource, uses: &super::super::issue::seam::ImageUses) -> bool {
    res.atomic || (res.read && (uses.reads_texels() || !uses.queries_shape()))
}

/// The resource as the store-only gates must see it (`decide_overwrite_write_only`, the volume proof, the mip-write gate): an image the
/// plan marks `read` only because the code asks its size or LOD is given with `read` cleared. None: the plan's own resource is already
/// right (not an image, not `read`, an atomic, or a real texel read), so nothing is copied.
pub(super) fn texel_free_view(res: &rdna::analysis::Resource, uses: &super::super::issue::seam::ImageUses) -> Option<rdna::analysis::Resource> {
    (res.kind == ResKind::Image && res.read && !reads_texels_of(res, uses)).then(|| {
        let mut view = res.clone();
        view.read = false;
        view
    })
}

#[inline(always)]
fn decide_overwrite_write_only<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    res: &rdna::analysis::Resource,
) -> bool {
    if res.kind == ResKind::Image && res.written && !res.read && !res.atomic {
        rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.overwrite.write_only.write_only",
            true
        )
    } else {
        rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.overwrite.write_only.ineligible",
            false
        )
    }
}

#[inline(always)]
pub(super) fn overwrite_write_only<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    res: &rdna::analysis::Resource,
) -> bool {
    let decision = decide_overwrite_write_only(evaluation, res);
    rdna::consume_decision!(
        P,
        evaluation,
        "wifcomp.dispatch.overwrite.write_only.use",
        decision
    )
}

pub(super) const OVERWRITE_SHAPE: RowKey<'static> = RowKey {
    family: "wifcomp",
    owner: "compute/overwrite.rs::stores_only",
    check: "dispatch.overwrite.shape",
    part: "0",
    prerequisite: "storage-only image resource",
};

#[inline(always)]
fn decide_overwrite_shapes<'a, P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    stores: Option<&'a Result<Vec<super::super::storeproof::StoreShape>, &'static str>>,
) -> Option<&'a [super::super::storeproof::StoreShape]> {
    match stores {
        Some(Ok(shapes)) => rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.overwrite.shape.proved",
            Some(shapes.as_slice())
        ),
        Some(Err(_)) => rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.overwrite.shape.refused",
            None
        ),
        None => rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.overwrite.shape.missing",
            None
        ),
    }
}

#[inline(always)]
pub(super) fn overwrite_shapes<'a, P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    stores: Option<&'a Result<Vec<super::super::storeproof::StoreShape>, &'static str>>,
) -> Option<&'a [super::super::storeproof::StoreShape]> {
    let decision = decide_overwrite_shapes(evaluation, stores);
    rdna::consume_decision!(
        P,
        evaluation,
        "wifcomp.dispatch.overwrite.shape.use",
        decision
    )
}

pub(super) const OVERWRITE_ELIGIBLE: RowKey<'static> = RowKey {
    family: "wifcomp",
    owner: "compute/overwrite.rs::stores_only",
    check: "dispatch.overwrite.eligible",
    part: "0",
    prerequisite: "analysed image resource",
};

#[inline(always)]
fn decide_overwrite_eligibility<'a, P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    shapes: Option<&'a [super::super::storeproof::StoreShape]>,
) -> Option<&'a [super::super::storeproof::StoreShape]> {
    match shapes {
        Some(shapes) => rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.overwrite.eligible.eligible",
            Some(shapes)
        ),
        None => rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.overwrite.eligible.ineligible",
            None
        ),
    }
}

#[inline(always)]
pub(super) fn overwrite_eligibility<'a, P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    shapes: Option<&'a [super::super::storeproof::StoreShape]>,
) -> Option<&'a [super::super::storeproof::StoreShape]> {
    let decision = decide_overwrite_eligibility(evaluation, shapes);
    rdna::consume_decision!(
        P,
        evaluation,
        "wifcomp.dispatch.overwrite.eligible.use",
        decision
    )
}

pub(super) const OVERWRITE_WHOLE: RowKey<'static> = RowKey {
    family: "wifcomp",
    owner: "compute/overwrite.rs::arm_with/done_with",
    check: "dispatch.overwrite.whole",
    part: "0",
    prerequisite: "proved storage-only image and launch",
};

#[inline(always)]
fn decide_overwrite_whole_launch<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    launch: &super::overwrite::Launch<'_>,
) -> bool {
    if launch.whole_groups {
        rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.overwrite.whole.whole",
            true
        )
    } else {
        rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.overwrite.whole.partial",
            false
        )
    }
}

#[inline(always)]
pub(super) fn overwrite_whole_launch<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    launch: &super::overwrite::Launch<'_>,
) -> bool {
    let decision = decide_overwrite_whole_launch(evaluation, launch);
    rdna::consume_decision!(
        P,
        evaluation,
        "wifcomp.dispatch.overwrite.whole.use",
        decision
    )
}

pub(super) const OVERWRITE_ARM: RowKey<'static> = RowKey {
    family: "wifcomp",
    owner: "compute/overwrite.rs::arm",
    check: "dispatch.overwrite.arm",
    part: "0",
    prerequisite: "write-only image before binding",
};

#[inline(always)]
fn decide_overwrite_notification<'a, P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    shapes: Option<&'a [super::super::storeproof::StoreShape]>,
    whole: bool,
) -> Option<&'a [super::super::storeproof::StoreShape]> {
    match shapes {
        Some(shapes) if whole => rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.overwrite.arm.notify",
            Some(shapes)
        ),
        _ => rdna::decide!(P, evaluation, "wifcomp.dispatch.overwrite.arm.skip", None),
    }
}

#[inline(always)]
pub(super) fn overwrite_notification<'a, P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    shapes: Option<&'a [super::super::storeproof::StoreShape]>,
    whole: bool,
) -> Option<&'a [super::super::storeproof::StoreShape]> {
    let decision = decide_overwrite_notification(evaluation, shapes, whole);
    rdna::consume_decision!(
        P,
        evaluation,
        "wifcomp.dispatch.overwrite.arm.use",
        decision
    )
}

pub(super) const OVERWRITE_RECTANGLES: RowKey<'static> = RowKey {
    family: "wifcomp",
    owner: "compute/overwrite.rs::rects_at",
    check: "dispatch.overwrite.rectangles",
    part: "0",
    prerequisite: "store shape and launch geometry",
};

#[inline(always)]
fn decide_overwrite_matches_level<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    store_level: u32,
    view_level: u32,
) -> bool {
    if store_level == view_level {
        rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.overwrite.rectangles.selected",
            true
        )
    } else {
        rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.overwrite.rectangles.other_level",
            false
        )
    }
}

#[inline(always)]
pub(super) fn overwrite_matches_level<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    store_level: u32,
    view_level: u32,
) -> bool {
    let decision = decide_overwrite_matches_level(evaluation, store_level, view_level);
    rdna::consume_decision!(
        P,
        evaluation,
        "wifcomp.dispatch.overwrite.rectangles.use",
        decision
    )
}

pub(super) const OVERWRITE_DONE: RowKey<'static> = RowKey {
    family: "wifcomp",
    owner: "compute/overwrite.rs::done",
    check: "dispatch.overwrite.done",
    part: "0",
    prerequisite: "write-only image after recording",
};

pub(super) const REGISTER_FIELD: RowKey<'static> = RowKey {
    family: "wifcomp",
    owner: "compute/survey.rs::observe_register_fields",
    check: "dispatch.register.field",
    part: "0",
    prerequisite: "strict compute register field",
};

#[inline(always)]
fn decide_check_compute_field<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    regs: &Regs,
    f: &Field,
    prog: Option<&CsProgram>,
) -> Option<(&'static str, u32)> {
    let v = regs.get(Space::Sh, f.index);
    let field = (v & f.mask()) >> f.lo;
    match f.rule {
        FieldRule::Undefined if field != 0 => rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.register.field.undefined",
            Some((refusal::REG_FIELD_UNDEFINED, f.address()))
        ),
        FieldRule::AtMost(m) if field > m => rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.register.field.above_limit",
            Some((refusal::REG_FIELD_UNDEFINED, f.address()))
        ),
        FieldRule::NoEffectWithoutTrap
            if field != 0
                && regs.get(Space::Sh, REG_RSRC2) & rdna::translate::RSRC2_TRAP_PRESENT != 0 =>
        {
            rdna::decide!(
                P,
                evaluation,
                "wifcomp.dispatch.register.field.exceptions",
                Some((refusal::REG_FIELD_UNDEFINED, f.address()))
            )
        }
        FieldRule::Unmodeled(want) if field != want => rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.register.field.unmodelled",
            Some((refusal::REG_FIELD_UNMODELED, f.address()))
        ),
        FieldRule::Program if prog.is_some_and(|p| (v ^ p.rsrc1) & f.mask() != 0) => rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.register.field.different_program",
            Some((refusal::FLOAT_MODE_DIFFERS, f.address()))
        ),
        _ => rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.register.field.allowed",
            None
        ),
    }
}

#[inline(always)]
pub(super) fn check_compute_field<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    regs: &Regs,
    f: &Field,
    prog: Option<&CsProgram>,
) -> Option<(&'static str, u32)> {
    let decision = decide_check_compute_field(evaluation, regs, f, prog);
    rdna::consume_decision!(
        P,
        evaluation,
        "wifcomp.dispatch.register.field.use",
        decision
    )
}

pub(super) const REGISTER_VGPR: RowKey<'static> = RowKey {
    family: "wifcomp",
    owner: "compute/survey.rs::observe_register_fields",
    check: "dispatch.register.vgpr",
    part: "0",
    prerequisite: "stored program extent and wave size",
};

#[inline(always)]
fn decide_check_compute_vgpr<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    vgprs_field: u32,
    prog: &CsProgram,
    wave64: bool,
) -> Option<(&'static str, u32)> {
    let need = match prog.vgprs {
        Ok(e) => e.fixed,
        Err(name) => {
            return rdna::decide!(
                P,
                evaluation,
                "wifcomp.dispatch.register.vgpr.unread_extent",
                Some((name, 0xB848))
            );
        }
    };
    if need > rdna::vgprs::Allocation::of_field(vgprs_field, wave64).allocated {
        return rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.register.vgpr.beyond",
            Some((refusal::VGPR_BEYOND_ALLOCATION, 0xB848))
        );
    }
    if prog.vgprs.is_ok_and(|e| e.relative) && vgprs_field != prog.rsrc1 & rdna::vgprs::FIELD_MASK {
        return rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.register.vgpr.differs",
            Some((refusal::VGPR_ALLOCATION_DIFFERS, 0xB848))
        );
    }
    rdna::decide!(P, evaluation, "wifcomp.dispatch.register.vgpr.fits", None)
}

#[inline(always)]
pub(super) fn check_compute_vgpr<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    vgprs_field: u32,
    prog: &CsProgram,
    wave64: bool,
) -> Option<(&'static str, u32)> {
    let decision = decide_check_compute_vgpr(evaluation, vgprs_field, prog, wave64);
    rdna::consume_decision!(
        P,
        evaluation,
        "wifcomp.dispatch.register.vgpr.use",
        decision
    )
}

pub(super) const FILL_SHAPE: RowKey<'static> = RowKey {
    family: "wifcomp",
    owner: "compute.rs::run_observation",
    check: "dispatch.proof.fill_shape",
    part: "0",
    prerequisite: "recorded launch",
};

#[inline(always)]
fn decide_use_fill_shape<'a, P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    proof: &'a Result<super::super::fillproof::FillShape, &'static str>,
) -> Option<&'a super::super::fillproof::FillShape> {
    match proof {
        Ok(shape) => rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.proof.fill_shape.proved",
            Some(shape)
        ),
        Err(_) => rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.proof.fill_shape.refused",
            None
        ),
    }
}

#[inline(always)]
pub(super) fn use_fill_shape<'a, P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    proof: &'a Result<super::super::fillproof::FillShape, &'static str>,
) -> Option<&'a super::super::fillproof::FillShape> {
    let decision = decide_use_fill_shape(evaluation, proof);
    rdna::consume_decision!(
        P,
        evaluation,
        "wifcomp.dispatch.proof.fill_shape.use",
        decision
    )
}

pub(super) const COPY_SHAPE: RowKey<'static> = RowKey {
    family: "wifcomp",
    owner: "compute.rs::run_observation",
    check: "dispatch.proof.copy_shape",
    part: "0",
    prerequisite: "recorded launch",
};

#[inline(always)]
fn decide_use_copy_shape<'a, P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    proof: &'a Result<super::super::copyproof::CopyShape, &'static str>,
) -> Option<&'a super::super::copyproof::CopyShape> {
    match proof {
        Ok(shape) => rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.proof.copy_shape.proved",
            Some(shape)
        ),
        Err(_) => rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.proof.copy_shape.refused",
            None
        ),
    }
}

#[inline(always)]
pub(super) fn use_copy_shape<'a, P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    proof: &'a Result<super::super::copyproof::CopyShape, &'static str>,
) -> Option<&'a super::super::copyproof::CopyShape> {
    let decision = decide_use_copy_shape(evaluation, proof);
    rdna::consume_decision!(
        P,
        evaluation,
        "wifcomp.dispatch.proof.copy_shape.use",
        decision
    )
}

pub(super) const FILL_LAUNCH: RowKey<'static> = RowKey {
    family: "wifcomp",
    owner: "compute.rs::run_observation",
    check: "dispatch.proof.fill_launch",
    part: "0",
    prerequisite: "fill shape and whole clean dispatch",
};

#[inline(always)]
fn decide_prove_fill_launch<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    proof: Result<super::super::fillproof::Filled, &'static str>,
) -> Result<super::super::fillproof::Filled, &'static str> {
    match proof {
        result @ Ok(_) => rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.proof.fill_launch.proved",
            result
        ),
        result @ Err(_) => rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.proof.fill_launch.refused",
            result
        ),
    }
}

#[cfg(test)]
#[inline(always)]
pub(super) fn prove_fill_launch<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    shape: &super::super::fillproof::FillShape,
    user: &[u32],
    rsrc2: u32,
    groups: [u32; 3],
    local: [u32; 3],
    whole: bool,
) -> Result<super::super::fillproof::Filled, &'static str> {
    use_fill_launch(
        evaluation, super::super::fillproof::dispatch_fill(shape, user, rsrc2, groups, local, whole),
    )
}

#[inline(always)]
pub(super) fn use_fill_launch<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    proof: Result<super::super::fillproof::Filled, &'static str>,
) -> Result<super::super::fillproof::Filled, &'static str> {
    let decision = decide_prove_fill_launch(evaluation, proof);
    rdna::consume_decision!(
        P,
        evaluation,
        "wifcomp.dispatch.proof.fill_launch.use",
        decision
    )
}

pub(super) const COPY_LAUNCH: RowKey<'static> = RowKey {
    family: "wifcomp",
    owner: "compute.rs::run_observation",
    check: "dispatch.proof.copy_launch",
    part: "0",
    prerequisite: "copy shape",
};

#[inline(always)]
fn decide_prove_copy_launch<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    proof: Result<super::super::copyproof::Copied, &'static str>,
) -> Result<super::super::copyproof::Copied, &'static str> {
    match proof {
        result @ Ok(_) => rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.proof.copy_launch.proved",
            result
        ),
        result @ Err(_) => rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.proof.copy_launch.refused",
            result
        ),
    }
}

#[cfg(test)]
#[inline(always)]
pub(super) fn prove_copy_launch<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    shape: &super::super::copyproof::CopyShape,
    user: &[u32],
    rsrc2: u32,
    groups: [u32; 3],
    local: [u32; 3],
    whole: bool,
    word: &dyn Fn(u64) -> Result<u32, &'static str>,
) -> Result<super::super::copyproof::Copied, &'static str> {
    use_copy_launch(
        evaluation, super::super::copyproof::dispatch_copy(shape, user, rsrc2, groups, local, whole, word),
    )
}

#[inline(always)]
pub(super) fn use_copy_launch<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    proof: Result<super::super::copyproof::Copied, &'static str>,
) -> Result<super::super::copyproof::Copied, &'static str> {
    let decision = decide_prove_copy_launch(evaluation, proof);
    rdna::consume_decision!(
        P,
        evaluation,
        "wifcomp.dispatch.proof.copy_launch.use",
        decision
    )
}

pub(super) const SAMPLER_VIEW: RowKey<'static> = RowKey {
    family: "wifcomp",
    owner: "compute/survey.rs::survey_resources",
    check: "dispatch.resource.sampler_view",
    part: "0",
    prerequisite: "sampler rules read view use",
};

#[inline(always)]
fn decide_prove_sampler_view<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    pairs: &[(usize, usize)],
    slots: &ComputeSlots,
    bound: &[Bound],
    images: &mut dyn ImageStore,
) -> Result<(), Why> {
    match super::compare::check_views(pairs, slots, bound, images) {
        Ok(()) => rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.resource.sampler_view.valid",
            Ok(())
        ),
        result @ Err(_) => rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.resource.sampler_view.refused",
            result
        ),
    }
}

#[inline(always)]
pub(super) fn prove_sampler_view<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    pairs: &[(usize, usize)],
    slots: &ComputeSlots,
    bound: &[Bound],
    images: &mut dyn ImageStore,
) -> Result<(), Why> {
    let decision = decide_prove_sampler_view(evaluation, pairs, slots, bound, images);
    rdna::consume_decision!(
        P,
        evaluation,
        "wifcomp.dispatch.resource.sampler_view.use",
        decision
    )
}

pub(super) const SAMPLER_BINDING: RowKey<'static> = RowKey {
    family: "wifcomp",
    owner: "compute/survey.rs::survey_resources",
    check: "dispatch.resource.sampler_binding",
    part: "0",
    prerequisite: "sampler rows known",
};

#[inline(always)]
fn decide_make_sampler_binding<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    images: &mut dyn ImageStore,
    words: &[u32; 4],
    compare: bool,
    uses: SampleUses,
) -> Result<vk::Sampler, &'static str> {
    match super::compare::sampler_of(images, words, compare, uses) {
        result @ Ok(_) => rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.resource.sampler_binding.made",
            result
        ),
        result @ Err(_) => rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.resource.sampler_binding.refused",
            result
        ),
    }
}

#[inline(always)]
pub(super) fn make_sampler_binding<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    images: &mut dyn ImageStore,
    words: &[u32; 4],
    compare: bool,
    uses: SampleUses,
) -> Result<vk::Sampler, &'static str> {
    let decision = decide_make_sampler_binding(evaluation, images, words, compare, uses);
    rdna::consume_decision!(
        P,
        evaluation,
        "wifcomp.dispatch.resource.sampler_binding.use",
        decision
    )
}

pub(super) const COMMAND_BUFFER: RowKey<'static> = RowKey {
    family: "wifcomp",
    owner: "compute.rs::run_observation",
    check: "dispatch.record.command_buffer",
    part: "0",
    prerequisite: "launch and resources prepared",
};

#[inline(always)]
fn decide_recording_command_buffer<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    recorder: &dyn super::super::issue::seam::Recorder,
) -> Result<(), &'static str> {
    match recorder.failed() {
        None => rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.record.command_buffer.acquired",
            Ok(())
        ),
        Some(reason) => Err(reason),
    }
}

#[inline(always)]
pub(super) fn recording_command_buffer<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    recorder: &dyn super::super::issue::seam::Recorder,
) -> Result<(), &'static str> {
    let decision = decide_recording_command_buffer(evaluation, recorder);
    rdna::consume_decision!(
        P,
        evaluation,
        "wifcomp.dispatch.record.command_buffer.use",
        decision
    )
}

pub(super) const SGPR_UPLOAD: RowKey<'static> = RowKey {
    family: "wifcomp",
    owner: "compute.rs::run_observation",
    check: "dispatch.record.sgpr_upload",
    part: "0",
    prerequisite: "command buffer acquired",
};

pub(super) const SGPR_WINDOW: RowKey<'static> = RowKey {
    family: "wifcomp",
    owner: "compute/survey.rs::survey_into",
    check: "dispatch.device.sgpr_window",
    part: "0",
    prerequisite: "replay dispatch candidate for a compute SGPR ring",
};

#[inline(always)]
fn decide_upload_dispatch_sgpr<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    upload: Result<(vk::Buffer, u64), &'static str>,
) -> Result<(vk::Buffer, u64), &'static str> {
    match upload {
        result @ Ok(_) => rdna::decide!(P, evaluation, "wifcomp.dispatch.record.sgpr_upload.uploaded", result),
        result @ Err(_) => rdna::decide!(P, evaluation, "wifcomp.dispatch.record.sgpr_upload.refused", result),
    }
}

#[inline(always)]
pub(super) fn use_sgpr_upload<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    upload: Result<(vk::Buffer, u64), &'static str>,
) -> Result<(vk::Buffer, u64), &'static str> {
    let decision = decide_upload_dispatch_sgpr(evaluation, upload);
    rdna::consume_decision!(P, evaluation, "wifcomp.dispatch.record.sgpr_upload.use", decision)
}

#[inline(always)]
pub(super) fn upload_dispatch_sgpr<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, gpu: &mut dyn CsGpu, cb: vk::CommandBuffer,
    block: &[u32], gpu_resolves: bool,
) -> Result<(vk::Buffer, u64), &'static str> {
    let result = if gpu_resolves { gpu.upload_resolved(cb, block) } else { gpu.upload(cb, block) };
    use_sgpr_upload(evaluation, result)
}

pub(super) const DESCRIPTOR_BIND: RowKey<'static> = RowKey {
    family: "wifcomp",
    owner: "compute/survey.rs::survey_resources",
    check: "dispatch.resource.descriptor_bind",
    part: "0",
    prerequisite: "descriptor word sources known",
};

#[inline(always)]
fn decide_descriptor_binding<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    words: Result<DescriptorWords, Why>,
) -> Result<DescriptorWords, Why> {
    // RDNA2 ISA descriptor definitions, Tables 33, 45 and 46. The native
    // dispatch can bind only after the guest reader resolves each source.
    match words {
        result @ Ok(_) => rdna::decide!(P, evaluation, "wifcomp.dispatch.descriptor_bind.ready", result),
        result @ Err(_) => rdna::decide!(P, evaluation, "wifcomp.dispatch.descriptor_bind.unreadable", result),
    }
}

#[inline(always)]
pub(super) fn adopt_descriptor_binding<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, words: Result<DescriptorWords, Why>,
) -> Result<DescriptorWords, Why> {
    let decision = decide_descriptor_binding(evaluation, words);
    rdna::consume_decision!(P, evaluation, "wifcomp.dispatch.descriptor_bind.use", decision)
}

pub(super) const TABLE_EXTENT: RowKey<'static> = RowKey {
    family: "wifcomp",
    owner: "compute/survey.rs::observe_table_rows",
    check: "dispatch.resource.table_extent",
    part: "0",
    prerequisite: "image table source has known extent",
};

#[inline(always)]
fn decide_table_extent_allowed<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    entries: u64, watch: impl Watch,
) -> Result<(), &'static str> {
    match super::super::bindless::table_gate_watched(entries, watch) {
        Ok(()) => rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.resource.table_extent.fits",
            Ok(())
        ),
        result @ Err(super::super::bindless::NONUNIFORM_MISSING) => rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.resource.table_extent.feature",
            result
        ),
        result @ Err(super::super::bindless::TABLE_OVER_LIMIT) => rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.resource.table_extent.over_limit",
            result
        ),
        other => other,
    }
}

#[inline(always)]
pub(super) fn table_extent_allowed<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    entries: u64,
) -> Result<(), &'static str> {
    table_extent_allowed_watched(evaluation, entries, ())
}

#[inline(always)]
pub(super) fn table_extent_allowed_watched<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    entries: u64, watch: impl Watch,
) -> Result<(), &'static str> {
    let decision = decide_table_extent_allowed(evaluation, entries, watch);
    rdna::consume_decision!(
        P,
        evaluation,
        "wifcomp.dispatch.resource.table_extent.use",
        decision
    )
}

pub(super) const TABLE_WORD: RowKey<'static> = RowKey {
    family: "wifcomp",
    owner: "compute/survey.rs::observe_table_rows",
    check: "dispatch.resource.table_word",
    part: "0",
    prerequisite: "CPU-visible table entry",
};

#[inline(always)]
fn decide_read_cpu_table_word<P: EvaluationPolicy, const OBSERVE: bool>(
    evaluation: &mut Evaluation<'_, P>,
    guest: &super::super::guest::GuestReader<'_, OBSERVE, impl Watch>,
    dword: u8,
    address: u64,
) -> Result<u32, Why> {
    match guest.word_with_evidence(R::TableWord, dword, || guest.word(address)) {
        result @ Ok(_) => rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.resource.table_word.held",
            result
        ),
        result @ Err(_) => rdna::decide!(
            P,
            evaluation,
            "wifcomp.dispatch.resource.table_word.unreadable",
            result
        ),
    }
}

#[inline(always)]
pub(super) fn read_cpu_table_word<P: EvaluationPolicy, const OBSERVE: bool>(
    evaluation: &mut Evaluation<'_, P>,
    guest: &super::super::guest::GuestReader<'_, OBSERVE, impl Watch>,
    dword: u8,
    address: u64,
) -> Result<u32, Why> {
    let decision = decide_read_cpu_table_word(evaluation, guest, dword, address);
    rdna::consume_decision!(
        P,
        evaluation,
        "wifcomp.dispatch.resource.table_word.use",
        decision
    )
}

pub(super) const RECORD_LAUNCH: RowKey<'static> = RowKey {
    family: "wifcomp",
    owner: "compute.rs::run_observation",
    check: "dispatch.record.launch",
    part: "0",
    prerequisite: "resources and SGPR upload ready",
};

#[inline(always)]
fn decide_record_dispatch_launch<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, gpu: &mut dyn CsGpu, cb: vk::CommandBuffer,
    object: &ComputeObject, descriptors: &[Desc], launch: Launch,
) -> Result<(), &'static str> {
    // VkGpu::dispatch records vkCmdDispatch, vkCmdDispatchBase or
    // vkCmdDispatchIndirect only after descriptor set acquisition succeeds.
    if let Err(reason) = gpu.dispatch(cb, object, descriptors, launch) {
        return rdna::decide!(P, evaluation, "wifcomp.dispatch.record.launch.refused", Err(reason));
    }
    rdna::decide!(P, evaluation, "wifcomp.dispatch.record.launch.recorded", Ok(()))
}

#[inline(always)]
pub(super) fn record_dispatch_launch<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, gpu: &mut dyn CsGpu, cb: vk::CommandBuffer,
    object: &ComputeObject, descriptors: &[Desc], launch: Launch,
) -> Result<(), &'static str> {
    let recorded = decide_record_dispatch_launch(evaluation, gpu, cb, object, descriptors, launch);
    rdna::consume_decision!(P, evaluation, "wifcomp.dispatch.record.launch.use", recorded)
}

pub(super) const WATCHDOG_FENCE: RowKey<'static> = RowKey {
    family: "wifcomp",
    owner: "compute.rs::read_watchdog",
    check: "cp.record.watchdog_fence",
    part: "0",
    prerequisite: "loop-watchdog build with a nonempty readback",
};

#[inline(always)]
fn decide_watchdog_fence<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, recorder: &mut dyn Recorder, source: BufRef, bytes: &mut [u8],
) -> Result<(), &'static str> {
    // VkRecorder::read_back returns successfully after vkWaitForFences
    // and the coherent host read. On refusal, the slots cannot be parsed.
    if let Err(reason) = recorder.read_back(source, bytes) {
        return rdna::decide!(P, evaluation, "wifcomp.dispatch.watchdog.unread", Err(reason));
    }
    rdna::decide!(P, evaluation, "wifcomp.dispatch.watchdog.completed", Ok(()))
}

#[inline(always)]
pub(super) fn read_watchdog_fence<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, recorder: &mut dyn Recorder, source: BufRef, bytes: &mut [u8],
) -> Result<(), &'static str> {
    let result = decide_watchdog_fence(evaluation, recorder, source, bytes);
    rdna::consume_decision!(P, evaluation, "wifcomp.dispatch.watchdog.use", result)
}

/// Unit CQ item 2: a size or LOD query of an image is no read of its texels. The plan marks it `read`; the store-only gates and the input
/// pin ask `reads_texels_of`.
#[cfg(test)]
mod n20cq_tests {
    use super::*;
    use super::super::super::images::image_uses;
    use rdna::analysis::{ResKind, Resource};

    fn mimg_words(name: &str, vaddr: u32, vdata: u32, srsrc_sgpr: u32) -> [u32; 2] {
        let op = u32::from(rdna::tables::MIMG.iter().find(|&&(_, n)| n == name).unwrap().0);
        [0xF000_0000 | (op & 0x7F) << 18 | (op >> 7) & 1 | 0xf << 8 | 1 << 3, vaddr | vdata << 8 | (srsrc_sgpr / 4) << 16]
    }

    /// The plan of a program that runs the listed image instructions on the T# of s[0:7] (user data) and ends. None: it does not decode
    /// or names no image.
    fn plan_of(names: &[&str]) -> Option<(Vec<rdna::Inst>, rdna::analysis::Plan)> {
        let mut words = Vec::new();
        for name in names {
            words.extend(mimg_words(name, 0, 4, 0));
        }
        words.push(0xbf810000);
        let code = rdna::decode_native_program(&words).ok()?;
        let named: Vec<_> = code.iter().filter(|i| i.enc == rdna::Enc::Mimg).map(|i| i.name()).collect();
        if named.len() != names.len() || named.iter().zip(names).any(|(got, want)| *got != Some(*want)) {
            return None;
        }
        let plan = rdna::analysis::analyze_native(&code, 8, 0, &rdna::analysis::Seeds::default());
        plan.resources.iter().any(|r| r.kind == ResKind::Image).then_some((code, plan))
    }

    /// (reads texels, the overwrite gate on the plan's own resource, the overwrite gate on the resource the gates see, the plan's resource)
    /// of the one image of the program.
    fn judged(names: &[&str]) -> Option<(bool, bool, bool, Resource)> {
        let (code, plan) = plan_of(names)?;
        assert_eq!(plan.resources.iter().filter(|r| r.kind == ResKind::Image).count(), 1);
        let at = plan.resources.iter().position(|r| r.kind == ResKind::Image)?;
        let res = &plan.resources[at];
        let uses = image_uses(&code, &plan)[at];
        let reads = reads_texels_of(res, &uses);
        let view = texel_free_view(res, &uses);
        let own = overwrite_write_only(&mut Evaluation::off(), res);
        let seen = overwrite_write_only(&mut Evaluation::off(), view.as_ref().unwrap_or(res));
        Some((reads, own, seen, res.clone()))
    }

    /// A generator that asks its own size and stores: the plan says `read` (the flag stays), no texel is read, and the overwrite gate holds
    /// on the resource the gates see. Must change nothing: a load, an atomic, a sample or a compare form with it is still a read; a plain
    /// store is as it was.
    #[test]
    fn a_size_query_and_a_store_make_a_store_only_image_and_every_texel_read_stays_one() {
        let (reads, own, seen, res) = judged(&["image_get_resinfo", "image_store"]).expect("decodes");
        assert!(res.written && res.read && !res.atomic, "the premise: the plan flags a size query as a read");
        assert!(!reads && !own && seen, "no input, and a write-only overwrite on the resource the gates see");
        let (reads, own, seen, _) = judged(&["image_get_lod", "image_store"]).expect("decodes");
        assert!(!reads && !own && seen, "a LOD query likewise");
        let (reads, own, seen, res) = judged(&["image_store"]).expect("decodes");
        assert!(!res.read && !reads && own && seen, "a plain store is as it was");
        let (reads, own, seen, _) = judged(&["image_store_pck"]).expect("decodes");
        assert!(!reads && own && seen, "a packed store likewise");
        // A size query of an image that is never stored to reads nothing either.
        let (reads, ..) = judged(&["image_get_resinfo"]).expect("decodes");
        assert!(!reads, "a size query alone");
        for read in ["image_load", "image_load_mip", "image_load_pck", "image_sample", "image_sample_c_lz", "image_gather4", "image_atomic_add", "image_atomic_swap"] {
            let (reads, own, seen, _) = judged(&["image_get_resinfo", "image_store", read]).expect(read);
            assert!(reads && !own && !seen, "{read}: a read of texels with it keeps the input and refuses the overwrite");
            let (reads, ..) = judged(&[read]).expect(read);
            assert!(reads, "{read} alone");
        }
    }

    /// Every MIMG opcode of the table, through the real plan: only the stores and the two queries read no texel, alone and with a store.
    #[test]
    fn every_image_opcode_agrees_with_the_texel_rule_through_the_plan() {
        let free = ["image_store", "image_store_mip", "image_store_pck", "image_store_mip_pck", "image_get_resinfo", "image_get_lod"];
        let mut tried = 0;
        for &(_, name) in rdna::tables::MIMG.iter() {
            let Some((reads, ..)) = judged(&[name]) else { continue };
            assert_eq!(reads, !free.contains(&name), "{name}");
            let (reads, ..) = judged(&[name, "image_store"]).expect(name);
            assert_eq!(reads, !free.contains(&name), "{name} with a store");
            tried += 1;
        }
        assert!(tried > 60, "the table's opcodes were judged: {tried}");
    }

    /// The helper over made-up flags and uses: a flag no instruction explains stays a read; no use at all stays a read; the view is made only
    /// for an image the plan flags and the code does not read.
    #[test]
    fn a_read_flag_no_instruction_explains_stays_a_read() {
        use super::super::super::issue::seam::ImageUses;
        let image = |read: bool, atomic: bool| Resource {
            kind: ResKind::Image, dwords: Vec::new(), written: true, read, formatted: false, atomic, table: None, extent: None,
            proven_extent: None, proven_index: 0, proven_voffset: 0, proven_soffset: 0, scalar: false,
        };
        let uses_of = |names: &[&str]| -> ImageUses {
            let (code, plan) = plan_of(names).expect("decodes");
            let at = plan.resources.iter().position(|r| r.kind == ResKind::Image).unwrap();
            image_uses(&code, &plan)[at]
        };
        let (store, query) = (uses_of(&["image_store"]), uses_of(&["image_get_resinfo"]));
        assert!(reads_texels_of(&image(true, false), &store), "a read flag with only a store: not explained");
        assert!(reads_texels_of(&image(true, false), &ImageUses::default()), "no use at all");
        assert!(!reads_texels_of(&image(true, false), &query), "a size query explains it");
        assert!(!reads_texels_of(&image(false, false), &query), "no flag, no read");
        assert!(reads_texels_of(&image(false, true), &store), "an atomic");
        assert!(texel_free_view(&image(true, false), &query).is_some_and(|v| !v.read && v.written));
        assert!(texel_free_view(&image(true, false), &store).is_none());
        assert!(texel_free_view(&image(false, false), &query).is_none());
        let buffer = Resource { kind: ResKind::Buffer, ..image(true, false) };
        assert!(texel_free_view(&buffer, &query).is_none(), "only an image");
    }
}
