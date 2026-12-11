//! Bounded execution witnesses for replay WhatIf. Only the original decoded
//! program goes to the translator. All bindings and submissions are private.

use super::{
    Indirect, Outcome, Scope,
    transfer::Buffer,
    wiftrans::{Check, Translation, TranslationRoute, record},
};
use crate::gpu::{
    native_frame::{
        compute::{
            self, At, CapturedImageWords, ComputeId, ComputeSpec, DispatchHeader, DispatchPacket, GuestRange, Lookup, ProgramRegistry, ReplayResourceSpec,
            WhatIfComputeInputError as StoredSpecError, WhatIfComputeResources,
        },
        hostlife::{self, vk_lost},
        issue::seam::{Ctx, DispatchConsumer, ShaderStore, WhatIfImageSpecError},
        regs::{Regs, Space},
    },
    offer_modes,
    native_pass::direct::{
        store::{
            compute::{self as native_store, ComputeRegs, lookup::STORE_RESOURCE_INPUTS_UNPROVED, native_spec},
            tool,
        },
        work,
    },
    vk as device,
};
use ash::vk;
use crate::gpu::desc::Tsharp;
use rdna::{
    Enc, Inst,
    analysis::{self, Plan, ResKind, Seeds},
    translate::{self, BindingKind, PrivateProbe, ResSpec, Spec, Stage, what_if::{ComputeMemoryInputs, EmissionInputs}},
};
use std::{
    sync::atomic::{AtomicBool, Ordering},
    time::Instant,
};

mod descriptor_snapshot;
mod readback;
#[cfg(test)]
pub(crate) mod fixtrreadc;
pub(in crate::gpu::native_frame) use readback::GraphicsInputs;
use readback::{Bound, Descriptor};

const COMPUTE: u8 = 2;
pub(in crate::gpu::native_frame) const MAX_DESCRIPTOR_ROWS: u64 = descriptor_snapshot::MAX_ROWS;
const MAX_JOBS: usize = 8;
const MAX_GRAPHICS_INPUT_CHECKS: usize = 32;
const MAX_GROUP_INVOCATIONS: u32 = 64;
const MAX_LOOP_TRIPS: u32 = 32;
const INPUT_WORDS: usize = 16;
const INPUT_BYTES: u64 = (INPUT_WORDS * 4) as u64;
const MAX_WORDS: usize = 64;
const MAX_PROGRAM_BYTES: usize = compute::CODE_READS[compute::CODE_READS.len() - 1] as usize;
const MAX_ALLOCATION: u64 = 64 << 10;
const RESULT_SLOTS: u32 = translate::PRIVATE_PROBE_MAX_SLOTS;
const RESULT_STRIDE: usize = translate::PRIVATE_PROBE_SLOT_WORDS as usize;
const RESULT_OVERFLOW: &str = "probe_result_slots_overflow";
const IN_FLIGHT_UNKNOWN: &str = "probe_completion_unconfirmed";
static UNCONFIRMED_BATCH: AtomicBool = AtomicBool::new(false);

#[derive(Default)]
pub(crate) struct Queue {
    jobs: Vec<(Job, Vec<At>)>,
    readback: descriptor_snapshot::Probe,
    descriptors: Vec<PendingEmission>,
    graphics_descriptor_requests: Vec<GraphicsDescriptorRequest>,
    graphics_descriptors: Vec<GraphicsDescriptorCapture>,
    graphics_input_checks: usize,
    sampler_count: Option<usize>,
}

struct GraphicsDescriptorRequest {
    at: At,
    part: u8,
    kind: ResKind,
    image_uses: crate::gpu::native_frame::issue::seam::ImageUses,
    index: usize,
    words: compute::ReplayImageSources,
}

struct GraphicsDescriptorCapture {
    at: At,
    part: u8,
    kind: ResKind,
    image_uses: crate::gpu::native_frame::issue::seam::ImageUses,
    index: usize,
    source: descriptor_snapshot::Resource,
}

fn validate_graphics_descriptor(
    kind: ResKind, uses: crate::gpu::native_frame::issue::seam::ImageUses, row: CapturedImageWords,
) -> Result<&'static str, &'static str> {
    let mut words = [0; 8];
    let dwords = match kind {
        ResKind::Image => 8,
        ResKind::Buffer | ResKind::ImageTable | ResKind::Sampler => 4,
        ResKind::Global => 2,
    };
    for (dst, word) in words.iter_mut().zip(row).take(dwords) {
        *dst = word?;
    }
    match kind {
        ResKind::Buffer | ResKind::ImageTable => {
            let view = crate::gpu::desc::Vsharp::decode(&words[..4]);
            if let Some(reason) = view.unmapped_field() {
                return Err(reason);
            }
            Ok(if kind == ResKind::Buffer { "vsharp_fields" } else { "table_vsharp_fields" })
        }
        ResKind::Image => {
            let spec = crate::gpu::native_frame::images::texture_spec_for(&words, uses)?;
            Ok(if spec.samples == 1 { "tsharp_single_sample_fields" } else { "tsharp_multisample_fields" })
        }
        ResKind::Sampler => Ok("ssharp_bytes"),
        ResKind::Global => Ok("global_address_words"),
    }
}

struct PendingEmission {
    at: At,
    words: Vec<u32>,
    code: Vec<Inst>,
    plan: Plan,
    regs: ComputeRegs,
    wave64: bool,
    resources: Vec<descriptor_snapshot::Resource>,
}

#[derive(Clone, Copy, Default)]
pub(super) struct Cost {
    pub jobs: usize,
    pub submits: usize,
    pub compute_invocations: u32,
    pub vertices: u32,
    pub covered_pixels: u32,
    pub bytes: u64,
    pub elapsed_us: u128,
    pub descriptor_batches: usize,
    pub descriptor_rows: usize,
    pub descriptor_allocation: u64,
}

struct Job {
    code: Vec<Inst>,
    words: Vec<u32>,
    plan: Plan,
    spec: Spec,
    user: [u32; translate::SGPR_DATA_USER as usize],
    probe: PrivateProbe,
    groups: [u32; 3],
    draw: Draw,
    missing_users: u32,
    graphics: Option<GraphicsInputs>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Draw {
    size: [u32; 2],
    instances: u32,
}

impl Draw {
    const SINGLE: Self = Self {
        size: [1, 1],
        instances: 1,
    };

    fn area(self) -> vk::Rect2D {
        let [width, height] = self.size;
        vk::Rect2D::default().extent(vk::Extent2D { width, height })
    }
}

fn result_bytes(slots: u32) -> u64 {
    (1 + u64::from(slots) * RESULT_STRIDE as u64) * 4
}

struct CapturedRegisters {
    rsrc1: Option<u32>,
    rsrc2: Option<u32>,
    num_thread: Option<[u32; 3]>,
}

impl CapturedRegisters {
    fn read(regs: &Regs) -> Self {
        let sh = |reg| regs.proven(Space::Sh, reg).then(|| regs.get(Space::Sh, reg));
        let threads = compute::REG_NUM_THREAD_X;
        Self {
            rsrc1: sh(compute::REG_RSRC1),
            rsrc2: sh(compute::REG_RSRC2),
            num_thread: sh(threads).zip(sh(threads + 1)).zip(sh(threads + 2)).map(|((x, y), z)| [x, y, z]),
        }
    }

    fn plan<P>(&self, analyze: impl FnOnce(u16, Seeds) -> P) -> Option<P> {
        let rsrc2 = self.rsrc2?;
        let num_thread = self.num_thread?;
        let users = ComputeRegs::user_sgpr_count(rsrc2) as u16;
        Some(analyze(users, Seeds::of_launch(num_thread, rsrc2)))
    }

    fn for_lowering(&self) -> Result<ComputeRegs, &'static str> {
        let rsrc2 = self.rsrc2.ok_or("compute_specialization_rsrc2_unproved")?;
        let num_thread = self.num_thread.ok_or("compute_specialization_thread_counts_unproved")?;
        let rsrc1 = self.rsrc1.ok_or("compute_specialization_rsrc1_unproved")?;
        Ok(ComputeRegs { rsrc1, rsrc2, num_thread })
    }
}

fn scenarios(args: &Indirect) -> Result<Vec<[u32; 3]>, &'static str> {
    if args.values.into_iter().all(|value| value.is_some()) {
        return Err("probe_no_missing_group_count");
    }
    match super::wiftrans::indirect_start_domain(args.start) {
        Outcome::Exact(true) => {}
        Outcome::Exact(false) => return Err(compute::refusal::INDIRECT_DISPATCH_START_OFFSET),
        _ => return Err("probe_indirect_start_requires_zero_class"),
    }
    let [Some(x), Some(y), Some(z)] = args.local else { return Err("probe_local_size_unproved") };
    let local = [x, y, z];
    let local_invocations = local.into_iter().try_fold(1, u32::checked_mul)
        .filter(|&n| n > 0 && n <= MAX_GROUP_INVOCATIONS)
        .ok_or("probe_local_size_outside_budget")?;
    let group_budget = MAX_GROUP_INVOCATIONS / local_invocations;
    // VkCmdDispatch limits each axis to maxComputeWorkGroupCount. AMD's
    // USE_THREAD_DIMENSIONS converts the raw end count by ceil(n/local),
    // exactly as compute::groups and the native JOB_ARGS kernel do.
    // For a nonzero group ordinal g the inverse interval is
    // ((g - 1) * local + 1)..=(g * local). A candidate must have a raw
    // argument matching every known bit. Zero stays an empty-launch class.
    let fits = |axis: usize, groups| {
        let (mask, value) = args.partial[axis];
        let (lo, hi) = if args.threads {
            ((groups - 1) * local[axis] + 1, groups * local[axis])
        } else {
            (groups, groups)
        };
        if let Some(word) = args.values[axis] {
            return (lo..=hi).contains(&word) && word & mask == value;
        }
        (lo..=hi).any(|word| word & mask == value)
    };
    let mut minimum = [1; 3];
    for axis in 0..3 {
        minimum[axis] = (1..=args.max_groups[axis].min(group_budget))
            .find(|&n| fits(axis, n))
            .ok_or("probe_nonzero_groups_outside_envelope")?;
    }
    let product = minimum.iter().product::<u32>();
    if product > group_budget {
        return Err("probe_invocation_budget");
    }
    let mut cases = vec![minimum];
    for axis in 0..3 {
        let cap = args.max_groups[axis].min(group_budget / (product / minimum[axis]));
        if let Some(n) = (minimum[axis] + 1..=cap).rev().find(|&n| fits(axis, n)) {
            let mut groups = minimum;
            groups[axis] = n;
            cases.push(groups);
        }
    }
    Ok(cases)
}

fn uint_constant(ins: &Inst, operand: u16) -> Option<u32> {
    match operand {
        128..=192 => Some(u32::from(operand - 128)),
        rdna::OP_LITERAL => ins.lit,
        _ => None,
    }
}

fn bounded_loop(code: &[Inst], branch: usize, header: usize) -> bool {
    // RDNA2 ISA SOP2/SOPC/SOPP: reset to 0 once, increment by 1, compare
    // unsigned against a literal, and branch on SCC=1. The loop body cannot
    // assign the counter or alter the induction control flow.
    let Some(init) = header.checked_sub(1).and_then(|i| code.get(i)) else {
        return false;
    };
    if branch < header + 2 || code[branch].name() != Some("s_cbranch_scc1") {
        return false;
    }
    let (step, cmp) = (&code[branch - 2], &code[branch - 1]);
    let reg = u16::from(init.sdst());
    if init.name() != Some("s_mov_b32")
        || uint_constant(init, init.ssrc0()) != Some(0)
        || step.name() != Some("s_add_u32")
        || u16::from(step.sdst()) != reg
        || step.ssrc0() != reg
        || uint_constant(step, step.ssrc1()) != Some(1)
        || cmp.name() != Some("s_cmp_lt_u32")
        || cmp.ssrc0() != reg
        || uint_constant(cmp, cmp.ssrc1()).is_none_or(|n| !(1..=MAX_LOOP_TRIPS).contains(&n))
    {
        return false;
    }
    let region = code[header].pc..=code[branch].pc;
    !code[header..branch - 2].iter().any(|ins| {
        ins.branch_target().is_some()
            || matches!(ins.enc, Enc::Sop1 | Enc::Sop2) && u16::from(ins.sdst()) == reg
    }) && !code
        .iter()
        .enumerate()
        .any(|(i, ins)| i != branch && ins.branch_target().is_some_and(|pc| region.contains(&pc)))
}

fn envelope(code: &[Inst], spec: &Spec, plan: &Plan) -> Result<PrivateProbe, &'static str> {
    execution_envelope(code, spec, plan, None)
}

fn execution_envelope(code: &[Inst], spec: &Spec, plan: &Plan, inputs: Option<&GraphicsInputs>) -> Result<PrivateProbe, &'static str> {
    let (last, body) = code.split_last().ok_or("probe_instruction_bytes_absent")?;
    if last.name() != Some("s_endpgm") || body.is_empty() {
        return Err("probe_ordinary_end_or_observation_point_absent");
    }
    if !plan.errors.is_empty() {
        return Err("probe_native_resource_plan_refused");
    }
    if !plan.loads.is_empty() {
        return Err("probe_scalar_load_payload_has_no_private_binding");
    }
    if inputs.is_none() && plan.resources.len() > 1 {
        return Err("probe_multiple_resources_have_no_private_bindings");
    }
    // Without captured resources the original synthetic envelope admits
    // only a single read-only raw V# (RDNA2 ISA §§7–9).
    if let Some(resource) = plan.resources.first().filter(|_| inputs.is_none()) {
        match resource.kind {
            ResKind::Image => return Err("probe_image_has_no_private_view"),
            ResKind::ImageTable => return Err("probe_image_table_has_no_private_extent"),
            ResKind::Sampler => return Err("probe_sampler_has_no_private_pair"),
            ResKind::Global => return Err("probe_global_address_has_no_private_range"),
            ResKind::Buffer => {}
        }
        if resource.written || resource.atomic {
            return Err("probe_buffer_write_or_atomic_has_no_private_backing");
        }
        if resource.formatted {
            return Err("probe_formatted_buffer_has_no_private_view");
        }
    }
    let users = spec.user_base..spec.user_base.checked_add(spec.user_sgprs)
        .ok_or("probe_user_sgpr_range_overflow")?;
    let read = |ins: &Inst, src: u16| {
        users.contains(&src)
            || (128..=208).contains(&src)
            || src == rdna::OP_LITERAL && ins.lit.is_some()
    };
    let mut back_edge = false;
    let mut result = None;
    for (i, ins) in body.iter().enumerate() {
        let dest = match (ins.enc, ins.name()) {
            (Enc::Sop1, Some("s_mov_b32"))
                if users.contains(&u16::from(ins.sdst())) && read(ins, ins.ssrc0()) =>
            {
                Some(256 + u32::from(ins.sdst()))
            }
            (Enc::Vop1, Some("v_mov_b32")) if (ins.vdst() == 0 || inputs.is_some()) && read(ins, ins.src(0)) => Some(u32::from(ins.vdst())),
            (Enc::Sop2, Some("s_add_u32"))
                if users.contains(&u16::from(ins.sdst()))
                    && read(ins, ins.ssrc0())
                    && read(ins, ins.ssrc1()) =>
            {
                Some(256 + u32::from(ins.sdst()))
            }
            (Enc::Sopc, Some("s_cmp_lt_u32" | "s_cmp_eq_u32" | "s_cmp_lg_u32"))
                if read(ins, ins.ssrc0()) && read(ins, ins.ssrc1()) =>
            {
                None
            }
            (Enc::Sopp, Some("s_branch" | "s_cbranch_scc0" | "s_cbranch_scc1")) => {
                let pc = ins.branch_target().ok_or("probe_branch_target_unproved")?;
                let target = code.binary_search_by_key(&pc, |ins| ins.pc)
                    .map_err(|_| "probe_branch_leaves_captured_program")?;
                if target <= i {
                    if back_edge || !bounded_loop(code, i, target) {
                        return Err("probe_loop_has_no_proven_execution_bound");
                    }
                    back_edge = true;
                }
                None
            }
            // RDNA2 ISA 8.1.5 and MUBUF opcode 12. In the plain native
            // translation, a descriptor-backed read with no index, VGPR
            // offset, or SOFFSET reads precisely this private byte offset.
            (Enc::Mubuf | Enc::Mtbuf | Enc::Mimg, _) if let Some(inputs) = inputs => {
                Some(inputs.instruction(ins, &body[..i], plan)?)
            }
            (Enc::Mubuf, Some("buffer_load_dword"))
                if !ins.buf_idxen()
                    && !ins.buf_offen()
                    && ins.buf_soffset() == 128
                    && ins.buf_offset() & 3 == 0
                    && u64::from(ins.buf_offset()) < INPUT_BYTES
                    && ins.vdst() == 0
                    && plan.inst_res.get(&ins.pc) == Some(&(0, None))
                    && !translate::preflight::buffer_lds_tfe(ins) =>
            {
                Some(0)
            }
            (Enc::Mubuf, _) => return Err("probe_buffer_access_has_no_private_byte_range"),
            (Enc::Sop1 | Enc::Sop2 | Enc::Sopc | Enc::Vop1, _) => {
                return Err("probe_instruction_operands_have_no_proven_private_source");
            }
            _ => return Err("probe_instruction_has_no_private_execution_proof"),
        };
        result = dest;
    }
    // The last ordinary instruction is outside any admitted back edge.
    // A path that bypasses it leaves the result marker absent.
    Ok(PrivateProbe {
        pc: body.last().expect("nonempty body checked above").pc,
        register_word: result.ok_or("probe_last_instruction_has_no_result_word")?,
        slots: RESULT_SLOTS,
    })
}

fn compute_memory_inputs(regs: &Regs, packet: &DispatchPacket, args: Option<&Indirect>) -> ComputeMemoryInputs {
    let sh = |reg| regs.proven(Space::Sh, reg).then(|| regs.get(Space::Sh, reg));
    let initiator = packet.initiator;
    let inputs = ComputeMemoryInputs {
        rsrc2: sh(compute::REG_RSRC2),
        // AMD gc_10_3_0_sh_mask.h: FULL[15:0], PARTIAL[31:16],
        // DISPATCH_INITIATOR.PARTIAL_TG_EN[1], FORCE_START_AT_000[2],
        // USE_THREAD_DIMENSIONS[5] and CS_W32_EN[15].
        num_thread: [0, 1, 2].map(|axis| sh(compute::REG_NUM_THREAD_X + axis)),
        partial_tg_en: initiator & compute::INITIATOR_PARTIAL_TG_EN != 0,
        thread_launch: None,
        wave64: initiator & compute::INITIATOR_W32 == 0,
    };
    if initiator & compute::INITIATOR_USE_THREAD_DIMENSIONS == 0 {
        return inputs;
    }
    let end = match (packet.groups, packet.indirect, args) {
        (Some(dim), None, _) => dim.map(Some),
        (None, Some(_), Some(args)) if args.threads => args.values,
        _ => [None; 3],
    };
    let start = if initiator & compute::INITIATOR_FORCE_START_AT_000 != 0 {
        [Some(0); 3]
    } else {
        [0, 1, 2].map(|axis| sh(compute::REG_START_X + axis))
    };
    inputs.with_thread_dimensions(end, start)
}

pub(in crate::gpu::native_frame) fn dispatch(
    scope: &mut Scope,
    at: At,
    packet: &DispatchPacket,
    args: Option<Indirect>,
    program: u64,
    regs: &Regs,
    cx: &Ctx<'_>,
    registry: &dyn ProgramRegistry,
    dispatch: &dyn DispatchConsumer,
) {
    if compute::shader_en_clear_noop(packet.initiator) {
        record(
            scope,
            at,
            Check::ProgramBytes,
            COMPUTE,
            Outcome::NotApplicable("shader_enable_clear"),
            None,
            "-",
        );
        record(scope, at, Check::Translation, COMPUTE, Outcome::NotApplicable("shader_enable_clear"), None, "-");
        return;
    }
    let memory_inputs = compute_memory_inputs(regs, packet, args.as_ref());
    super::wiftrans_rdna::lds_size(scope, at, COMPUTE, memory_inputs.rsrc2);
    let wave64 = packet.initiator & compute::INITIATOR_W32 == 0;
    let captured = CapturedRegisters::read(regs);
    let raw = current_words(program, regs, cx, registry);
    let code = raw.and_then(|mut words| {
        let extent = compute::program_extent(&words);
        if let Err(reason) = extent {
            super::wiftrans_rdna::program_words(scope, at, COMPUTE, &words);
            let mut prefix = Vec::new();
            let _ = rdna::visit_native_program(&words, |inst| {
                visit_inst(scope, at, &inst, None);
                prefix.push(inst);
            });
            super::wiftrans_rdna::compute_emission(scope, at, COMPUTE, &words, &prefix, None, EmissionInputs {
                stage: Stage::Compute, plan: None, spec: None, wave64: Some(wave64), local: None,
                pops_memory_model: offer_modes::current().pops_memory_model, prefix_only: true, spec_assumption: None,
            });
            return Err(reason);
        }
        words.truncate(extent.unwrap());
        if compute::content_hash(&words) != program {
            return Err("probe_program_hash_differs");
        }
        super::wiftrans_rdna::program_words(scope, at, COMPUTE, &words);
        let code = rdna::decode_native_program(&words).map_err(|_| "probe_program_undecodable")?;
        Ok((words, code))
    });
    let (words, code) = match code {
        Ok(code) => {
            record(
                scope,
                at,
                Check::ProgramBytes,
                COMPUTE,
                Outcome::Exact(true),
                None,
                "-",
            );
            code
        }
        Err(reason) => {
            record(
                scope,
                at,
                Check::ProgramBytes,
                COMPUTE,
                Outcome::Unresolved(reason),
                None,
                "-",
            );
            record(
                scope,
                at,
                Check::Instruction,
                COMPUTE,
                Outcome::Unresolved("compute_instruction_subtree_unavailable"),
                None,
                "-",
            );
            record(scope, at, Check::Translation, COMPUTE, Outcome::Unresolved(reason), None, reason);
            if args.is_some_and(|args| args.values.contains(&None)) {
                residual(scope, at, COMPUTE, reason);
            }
            return;
        }
    };
    super::wiftrans_rdna::pops_instructions(scope, at, COMPUTE, &words, &code, translate::Stage::Compute);
    let rsrc1 = captured.rsrc1;
    super::wiftrans_rdna::float_mode(scope, at, COMPUTE, &code, Stage::Compute, rsrc1);
    let plan = captured.plan(|users, seeds| {
        super::wiftrans_rdna::analysis(scope, at, COMPUTE, &words, &code, users, 0, seeds)
    });
    let compute_regs = captured.for_lowering();
    record(
        scope,
        at,
        Check::Plan,
        COMPUTE,
        plan.as_ref().map_or(
            Outcome::Unresolved("compute_plan_inputs_unproved"),
            |plan| Outcome::Exact(plan.errors.is_empty()),
        ),
        None,
        "plan_errors",
    );
    let usable = plan.as_deref().filter(|plan| plan.errors.is_empty());
    super::wiftrans_rdna::compute_memory_checks(scope, at, COMPUTE, &words, &code, usable, memory_inputs);
    // RSRC1 is required for full emission, independently of the plan's
    // narrower register read set. A missing RSRC1 cannot invent a float mode.
    super::wiftrans_rdna::sampler_checks(scope, at, COMPUTE, &code, translate::Stage::Compute, usable, None);
    if let Some(plan) = usable {
        super::wiftrans_rdna::resource_layout(scope, at, COMPUTE, &code, plan, None);
    }
    let mut resources = plan.as_ref().map(|plan| dispatch.what_if_resource_specs(&at, regs, cx, plan)).unwrap_or_default();
    let mut deferred = false;
    if let (Some(plan), Some(regs)) = (usable, compute_regs.as_ref().ok())
        && rsrc1.is_some()
        && regs.user_sgprs() <= compute::MAX_USER_SGPRS
        && emission_geometry(regs).is_some()
        && resources.iter().any(|r| matches!(r, ReplayResourceSpec::Device(rows) if rows.iter().any(descriptor_snapshot::has_chains)))
    {
        match scope.shader_probes.readback.record(cx, &resources) {
            Ok(resources) => {
                scope.shader_probes.descriptors.push(PendingEmission {
                    at, words: words.clone(), code: code.clone(), plan: plan.clone(),
                    regs: *regs, wave64, resources,
                });
                deferred = true;
            }
            Err(reason) => {
                for resource in &mut resources {
                    if let ReplayResourceSpec::Device(rows) = resource {
                        *resource = ReplayResourceSpec::Captured(rows.iter().map(|row| descriptor_snapshot::cpu_words(row, reason)).collect());
                    }
                }
            }
        }
    }
    if !deferred {
        observe_emission(scope, at, &words, &code, plan.as_deref(), compute_regs.as_ref().ok(), rsrc1.is_some(), wave64, &resources);
    }
    super::wiftrans_rdna::formatted_accesses(scope, at, COMPUTE, &code, usable);
    for inst in &code {
        visit_inst(scope, at, inst, usable);
    }
    if translate::lodfeed::has_handled_form(&code, translate::Stage::Compute) {
        let id = ComputeId {
            cs: std::num::NonZeroU64::new(program).expect("current_words requires a program hash"),
            spec: ComputeSpec { wave64: packet.initiator & compute::INITIATOR_W32 == 0 },
        };
        let specialized = stored_compute_spec(cx.shaders, &id, regs, || {
            dispatch.what_if_compute_specs(&at, program, regs, cx)
        });
        observe_stored_lod(scope, at, program, &words, specialized);
    }
    compute_lowering(scope, at, program, &words, &code, compute_regs, plan.as_deref(),
        wave64, tool::bindless_records(),
        |plan, users| dispatch.what_if_image_specs(&at, regs, cx, plan, users));
    let Some(args) = args.filter(|args| args.values.contains(&None)) else {
        return;
    };
    let job = match (compute_regs, plan) {
        (Ok(compute_regs), Some(plan)) => {
            capture(&args, packet, regs, compute_regs, words, code, std::sync::Arc::unwrap_or_clone(plan))
        }
        _ => Err("probe_compute_plan_unproved"),
    };
    match job {
        Ok(jobs) => {
            for job in jobs {
                if !scope.shader_probes.enqueue(job, at) {
                    residual(scope, at, COMPUTE, "probe_frame_budget");
                    break;
                }
            }
        }
        Err(reason) => residual(scope, at, COMPUTE, reason),
    }
}

/// A header selects the candidate programs. Resource facts can distinguish
/// variants within that header, including when the id has several headers.
/// A device-written descriptor may be absent if the remaining facts still
/// select one specialization.
fn stored_compute_spec(
    store: &dyn ShaderStore, id: &ComputeId, regs: &Regs,
    descriptors: impl FnOnce() -> Result<WhatIfComputeResources, StoredSpecError>,
) -> Result<Spec, StoredSpecError> {
    use compute::refusal::*;
    use StoredSpecError::{Absent, Refused};
    if [compute::REG_RSRC1, compute::REG_RSRC2, compute::REG_NUM_THREAD_X, compute::REG_NUM_THREAD_X + 1, compute::REG_NUM_THREAD_X + 2]
        .into_iter().any(|reg| !regs.proven(Space::Sh, reg))
    {
        return Err(Absent("compute_store_header_registers_unproved"));
    }
    let header = DispatchHeader::read(regs).map_err(Refused)?;
    let rsrc1 = regs.get(Space::Sh, compute::REG_RSRC1);
    match store.what_if_compute_spec(id, &header, rsrc1, None) {
        Ok(_) | Err(STORE_SPEC_AMBIGUOUS) => {}
        Err(STORE_MISS) => return Err(Absent("compute_store_specialization_record_absent")),
        Err(reason) => return Err(Refused(reason)),
    }
    let resources = descriptors()?;
    let text = store.what_if_compute_spec(id, &header, rsrc1, Some(&resources))
        .map_err(|reason| match reason {
            STORE_RESOURCE_INPUTS_UNPROVED => Absent(reason),
            _ => Refused(reason),
        })?;
    Spec::from_words(text)
        .filter(|spec| spec.stage == translate::Stage::Compute && spec.wave64 == id.spec.wave64)
        .ok_or(Refused("compute_store_specialization_record_invalid"))
}

fn observe_stored_lod(
    scope: &mut Scope, at: At, program: u64, words: &[u32],
    specialized: Result<Spec, StoredSpecError>,
) {
    use translate::what_if::{Verdict, Visit, pops_checks::{LOD_OFFSET, LOD_TABLE_WRITES}};
    let mut offset = |verdict| super::wiftrans_rdna::record(scope, at, COMPUTE, Visit {
        site: LOD_OFFSET, operand: None, verdict,
    });
    let spec = match specialized {
        Ok(spec) => spec,
        Err(StoredSpecError::Absent(input)) => {
            offset(Verdict::Residual(input));
            record(scope, at, Check::Translation, COMPUTE, Outcome::Unresolved(input), None, "-");
            return;
        }
        Err(StoredSpecError::Refused(reason)) => {
            offset(Verdict::NotApplicable(reason));
            record(scope, at, Check::Translation, COMPUTE, Outcome::Exact(false), None, reason);
            return;
        }
    };
    if !spec.lod_stats {
        offset(Verdict::NotApplicable("stored_compute_lod_disabled"));
        record(scope, at, Check::Translation, COMPUTE,
            Outcome::NotApplicable("stored_compute_lod_disabled"), None, "-");
        return;
    }
    // One native lowering per distinct captured program and stored spec. No
    // shader object creation, submission or access to GPU-produced payloads.
    let result = scope.shader_checks.translation(TranslationRoute::StoredComputeLod, program, words, spec, |spec| {
        let mut visits = Vec::new();
        let lowered = crate::gpu::shaders::observe_native_code_unkept(words, program, spec.clone(), |row| {
            if [LOD_OFFSET, LOD_TABLE_WRITES].contains(&row.site) {
                visits.push(row);
            }
        });
        if visits.iter().all(|row| row.site != LOD_OFFSET) {
            visits.push(Visit {
                site: LOD_OFFSET, operand: None,
                verdict: Verdict::NotApplicable(if lowered.is_ok() {
                    "no_table_operand_reaches_lod_feedback"
                } else {
                    "stored_compute_lod_predecessor_refused"
                }),
            });
        }
        Translation {
            translated: lowered.is_ok(), offer: None, visits: [None; 3], emission: visits,
            detail: lowered.err().into_iter().map(Into::into).collect(),
        }
    });
    scope.shader_checks.detail(at, COMPUTE, &result.detail);
    record(scope, at, Check::Translation, COMPUTE, Outcome::Exact(result.translated), None, "-");
    for &row in &result.emission {
        super::wiftrans_rdna::record(scope, at, COMPUTE, row);
    }
}

fn compute_lowering(
    scope: &mut Scope,
    at: At,
    hash: u64,
    words: &[u32],
    code: &[Inst],
    regs: Result<ComputeRegs, &'static str>,
    plan: Option<&Plan>,
    wave64: bool,
    bindless: bool,
    images: impl FnOnce(&Plan, u32) -> Result<Vec<Option<ResSpec>>, WhatIfImageSpecError>,
) {
    let missing = |scope: &mut Scope, reason| {
        record(scope, at, Check::Translation, COMPUTE, Outcome::Unresolved(reason), None, reason);
        translate::what_if::lowering_unavailable(code, reason, |row| super::wiftrans_rdna::record(scope, at, COMPUTE, row));
    };
    let refused = |scope: &mut Scope, reason, detail| {
        scope.shader_checks.detail(at, COMPUTE, &[detail]);
        record(scope, at, Check::Translation, COMPUTE, Outcome::Exact(false), None, reason);
        translate::what_if::lowering_skipped(code, reason, |row| super::wiftrans_rdna::record(scope, at, COMPUTE, row));
    };
    let regs = match regs {
        Ok(regs) => regs,
        Err(reason) => return missing(scope, reason),
    };
    let Some(plan) = plan else { return missing(scope, "compute_specialization_plan_unavailable") };
    let threads = match native_store::lowering_threads(&regs) {
        Ok(threads) => threads,
        Err(error) => return refused(scope, "compute_specialization_register_refused", error.to_string().into()),
    };
    if !plan.errors.is_empty() {
        return refused(scope, "compute_specialization_plan_refused", plan.errors.join("; ").into());
    }
    let has_table = plan.resources.iter().any(|r| r.kind == ResKind::ImageTable);
    if !bindless && has_table {
        let reason = native_store::refusal::IMAGE_TABLE;
        return refused(scope, reason, reason.into());
    }
    let image_specs = if has_table || plan.resources.iter().any(|r| r.kind == ResKind::Image) {
        match images(plan, regs.user_sgprs()) {
            Ok(specs) => specs,
            Err(WhatIfImageSpecError::Unavailable(reason)) => return missing(scope, reason),
            Err(WhatIfImageSpecError::Refused(reason)) => return refused(scope, reason, reason.into()),
        }
    } else {
        Vec::new()
    };
    let resources = plan.resources.iter().enumerate().map(|(i, resource)| match resource.kind {
        ResKind::Buffer => Some(compute::buffer_spec_of_form(resource.formatted)),
        ResKind::Global => Some(ResSpec::Global),
        ResKind::Sampler => Some(ResSpec::Sampler),
        ResKind::Image | ResKind::ImageTable => image_specs.get(i).copied().flatten(),
    }).collect::<Option<Vec<_>>>();
    let Some(resources) = resources else { return missing(scope, "compute_specialization_resource_spec_unproved") };

    // Compute lowering uses the native store form and the Vulkan device
    // modes. It only makes SPIR-V in memory, with no shader-object lookup,
    // dispatch, descriptor substitution or store writes.
    let modes = offer_modes::current();
    let spec = native_store::specialization_spec(&regs, wave64, resources, bindless, false, code, plan, &modes.lod_offer());
    let result = scope.shader_checks.translation(TranslationRoute::ComputeLowering, hash, words, spec, |spec| {
        let mut lowering = Vec::new();
        let mut evidence = rdna::seal::WitnessBatch::default();
        let result = native_store::lowering_lanes(code, &regs, wave64, threads, true).and_then(|_| {
            native_store::specialize(spec.clone(), |spec| {
                // A padded specialization replaces the preliminary module, its visits and its seal batch.
                lowering.clear();
                evidence = rdna::seal::WitnessBatch::default();
                let path = if spec.lane_pad { "captured padded compute specialization" } else { "captured compute specialization" };
                let source = scope.translation_seal.operands(at.cmd(), COMPUTE, modes.digest_bits(), path);
                crate::gpu::shaders::translate_code_unkept_with_plan(words, hash, spec, true, |code, plan, spec| {
                    modes.translate_sealed::<false>(code, plan, spec, &mut evidence, source, |row| lowering.push(row))
                })
            })
        });
        scope.translation_seal.adopt(evidence);
        match result {
            Ok((_, compiled)) => {
                Translation { translated: true, offer: None, detail: compiled.out.warnings.into_iter().map(Into::into).collect(), visits: [None; 3], emission: lowering }
            }
            Err(error) => {
                translate::what_if::lowering_skipped(code, "compute_native_lowering_refused", |row| lowering.push(row));
                Translation { translated: false, offer: None, detail: vec![error.to_string().into()], visits: [None; 3], emission: lowering }
            }
        }
    });
    scope.shader_checks.detail(at, COMPUTE, &result.detail);
    for &row in &result.emission {
        super::wiftrans_rdna::record(scope, at, COMPUTE, row);
    }
    let reason = if result.translated { "-" } else { "compute_native_lowering_refused" };
    record(scope, at, Check::Translation, COMPUTE, Outcome::Exact(result.translated), None, reason);
}

fn visit_inst(scope: &mut Scope, at: At, inst: &Inst, plan: Option<&Plan>) {
    translate::preflight::instruction(inst, plan, |guard| {
        super::wiftrans_rdna::preflight(scope, at, COMPUTE, guard, false);
        let outcome = guard.pass.map_or(
            Outcome::Unresolved("instruction_resource_plan_unproved"),
            Outcome::Exact,
        );
        record(
            scope,
            at,
            Check::Instruction,
            COMPUTE,
            outcome,
            guard.operand.map(u64::from),
            guard.name,
        );
    });
}

fn observe_emission(scope: &mut Scope, at: At, words: &[u32], code: &[Inst], plan: Option<&Plan>, regs: Option<&ComputeRegs>, rsrc1_proved: bool, wave64: bool, observed: &[ReplayResourceSpec]) {
    let modes = offer_modes::current();
    let resources = plan.map(|plan| replay_specialization(scope, at, code, plan, observed));
    let plan_key = regs.map(|regs| (regs.user_sgprs() as u16, regs.seeds()));
    let geometry = regs.and_then(emission_geometry);
    let regs = regs.filter(|regs| rsrc1_proved && regs.user_sgprs() <= compute::MAX_USER_SGPRS);
    let (Some(plan), Some(regs), Some(local), Some(resources)) = (plan, regs, geometry, resources.flatten()) else {
        super::wiftrans_rdna::compute_emission(scope, at, COMPUTE, words, code, plan_key, EmissionInputs {
            stage: Stage::Compute, plan, spec: None, wave64: Some(wave64), local: geometry,
            pops_memory_model: modes.pops_memory_model, prefix_only: false, spec_assumption: None,
        });
        super::wiftrans_rdna::sampler_checks(scope, at, COMPUTE, code, Stage::Compute, plan, None);
        if let Some(plan) = plan {
            super::wiftrans_rdna::resource_layout(scope, at, COMPUTE, code, plan, None);
        }
        return;
    };
    let base = native_spec(regs, wave64, Vec::new());
    let fixed_needs_addresses = plan.resources.iter().any(|r| matches!(r.kind, analysis::ResKind::Buffer | analysis::ResKind::Global));
    // Store form is not observed by this probe. Evaluate each feasible form
    // separately, while keeping the native dispatch's resolution untouched.
    for (bindless, addresses, proof) in [
        (false, false, "compute store selects the ordinary binding form before lane padding"),
        (true, false, "compute store selects the fixed form without physical buffer addresses before lane padding"),
        (true, true, "compute store selects the fixed form with physical buffer addresses before lane padding"),
    ] {
        if bindless && !addresses && fixed_needs_addresses { continue; }
        let mut spec = Spec { bindless, addresses, ..base.clone() };
        spec.lod_stats = crate::gpu::native_frame::lodfeed::stage_wants(&modes.lod_offer(), bindless, code, Stage::Compute);
        if resources.iter().any(|domain| domain.len() > 1) {
            let trials = super::wiftrans_rdna::compute_descriptor_classes(scope, words, code, plan, plan_key, spec, &resources);
            scope.guarded(at, proof, |scope| {
                match trials {
                    Ok(trials) => {
                        scope.shader_checks.detail(at, COMPUTE, &[format!(
                            "descriptor_class_trials order=first_resource_fastest M=translation.stage.lowering.module R=translation.stage.lowering.refusal branches={}",
                            trials.branches,
                        ).into()]);
                        record(scope, at, Check::Translation, COMPUTE,
                            Outcome::DescriptorClasses { passed: trials.passed, failed: trials.failed }, None, DESCRIPTOR_PARTITION);
                    }
                    Err(reason) => record(scope, at, Check::Translation, COMPUTE, Outcome::Unresolved(reason), None, reason),
                }
            });
            continue;
        }
        spec.resources = resources.iter().map(|domain| domain[0]).collect();
        let observe = |scope: &mut Scope| {
            super::wiftrans_rdna::compute_emission(scope, at, COMPUTE, words, code, plan_key, EmissionInputs {
                stage: Stage::Compute, plan: Some(plan), spec: Some(&spec), wave64: Some(wave64), local: Some(local),
                pops_memory_model: modes.pops_memory_model, prefix_only: false, spec_assumption: Some(proof),
            });
            scope.guarded(at, proof, |scope| {
                super::wiftrans_rdna::sampler_checks(scope, at, COMPUTE, code, Stage::Compute, Some(plan), Some(&spec));
                super::wiftrans_rdna::resource_layout(scope, at, COMPUTE, code, plan, Some(&spec));
            });
        };
        observe(scope);
    }
}

// The native compute store consumes only these ResSpec fields. Every
// table entry it can specialize from uses image_spec, the same as a plain
// T#. Source: AMD RDNA2 ISA §8.2.6 Table 45 and §13.7.1 Table 100,
// compute::{image_spec, table_spec} and translate's declaration match.
const DESCRIPTOR_PARTITION: &str = "captured T# words fixed; unread BASE zero/nonzero, FORMAT encodings, TYPE encodings and cube layer classes evaluated by native specialization; empty only without a proved usable entry; sampled/storage fixed by shader writes";

fn emission_geometry(regs: &ComputeRegs) -> Option<[u32; 3]> {
    let local = regs.num_thread;
    (local.iter().all(|&n| n != 0 && n >> 16 == 0)
        && local.iter().map(|&n| u64::from(n)).product::<u64>() <= native_store::MAX_WORKGROUP)
        .then_some(local)
}

fn replay_specialization(
    scope: &mut Scope, at: At, code: &[Inst], plan: &Plan, observed: &[ReplayResourceSpec],
) -> Option<Vec<Vec<ResSpec>>> {
    use ReplayResourceSpec::{Captured, Device, EmptyTable, Known, Missing, Refused, Unavailable};
    let mut facts = None;
    let mut complete = true;
    let mut domains = Vec::with_capacity(plan.resources.len());
    for (index, resource) in plan.resources.iter().enumerate() {
        let mut empty_table = || {
            facts.get_or_insert_with(|| translate::mimg_facts(code, plan)).get(&index)
                .ok_or("image_dim_unknown")
                .and_then(crate::gpu::native_frame::stagedecode::table_form)
        };
        let observed = observed.get(index).unwrap_or(&Missing("compute_descriptor_spec_unavailable"));
        let table = resource.kind == ResKind::ImageTable;
        let (mut outcome, mut reason, mut domain, can_be_empty) = match observed {
            Known(spec) => (Outcome::Exact(true), "compute_native_shader_specialization", vec![*spec], false),
            Refused(reason) => (Outcome::Exact(false), *reason, Vec::new(), false),
            Unavailable(reason) => (Outcome::Unresolved(reason), "compute_descriptor_readback", Vec::new(), false),
            Captured(rows) => captured_domain(table, rows),
            Device(rows) => captured_domain(table, &rows.iter()
                .map(|row| descriptor_snapshot::cpu_words(row, "descriptor_snapshot_not_evaluated")).collect::<Vec<_>>()),
            EmptyTable => (Outcome::Exact(true), "compute_image_table_empty", Vec::new(), true),
            Missing(reason) if table || resource.kind == ResKind::Image => captured_domain(table, &[[Err(reason); 8]]),
            Missing(reason) => (Outcome::Unresolved(reason), "compute_native_shader_specialization", Vec::new(), false),
        };
        if can_be_empty {
            let empty = empty_table();
            if matches!(outcome, Outcome::Exact(true)) && domain.is_empty() {
                (outcome, reason) = match empty {
                    Ok(_) => (Outcome::Assumed { pass: true, proof: "native compute store specializes the observed empty table from MIMG forms" }, "compute_image_table_empty"),
                    Err(reason) => (Outcome::Exact(false), reason),
                };
            }
            if let Ok(spec) = empty && !domain.contains(&spec) {
                domain.push(spec);
            }
        }
        record(scope, at, Check::Resources, COMPUTE, outcome, Some(index as u64), reason);
        complete &= !domain.is_empty();
        domains.push(domain);
    }
    complete.then_some(domains)
}

impl PendingEmission {
    fn finish(self, scope: &mut Scope, probe: &descriptor_snapshot::Probe, fenced: bool) {
        let resources: Vec<_> = self.resources.into_iter().map(|resource| {
            match resource {
                descriptor_snapshot::Resource::Observed(spec) => spec,
                descriptor_snapshot::Resource::Device(rows) => ReplayResourceSpec::Captured(rows.into_iter()
                    .map(|row| probe.words(fenced, row)).collect()),
            }
        }).collect();
        scope.guarded(self.at, "command-time descriptor snapshot from the recorded replay buffer", |scope| {
            observe_emission(scope, self.at, &self.words, &self.code, Some(&self.plan),
                Some(&self.regs), true, self.wave64, &resources);
        });
    }
}

#[derive(Default)]
struct DescriptorRow {
    admitted: Vec<ResSpec>,
    offer_unobserved: Vec<ResSpec>,
    rejected: Option<&'static str>,
    mixed_rejections: bool,
    can_skip: bool,
}

fn add_class(classes: &mut Vec<ResSpec>, spec: ResSpec) {
    if !classes.contains(&spec) {
        classes.push(spec);
    }
}

fn captured_domain(table: bool, rows: &[CapturedImageWords]) -> (Outcome, &'static str, Vec<ResSpec>, bool) {
    const RULE: &str = "compute_native_shader_specialization";
    let mut domains = std::collections::HashMap::new();
    let mut admitted = Vec::new();
    let mut offer_unobserved = Vec::new();
    let mut missing = None;
    let mut can_be_empty = table;
    for row in rows {
        if row.contains(&Err(compute::refusal::POINTER_HIGH_BITS)) {
            return (Outcome::Exact(false), compute::refusal::POINTER_HIGH_BITS, Vec::new(), false);
        }
        missing = missing.or_else(|| row.iter().find_map(|word| word.err()));
        // Only BASE (tables), FORMAT, TYPE and cube DEPTH affect these
        // predicates. Share the class calculation for equivalent rows.
        let key = [
            if table { row[0].ok().map(|word| u32::from(word != 0)) } else { Some(0) },
            row[1].ok().map(|word| word & (0x1ff0_0000 | if table { 0xff } else { 0 })),
            row[3].ok().map(|word| word >> 28),
            row[4].ok().map(|word| u32::from((word & 0x1fff) >= 6)),
        ];
        let cases = domains.entry(key).or_insert_with(|| descriptor_row(table, row));
        for &spec in &cases.admitted {
            add_class(&mut admitted, spec);
        }
        for &spec in &cases.offer_unobserved {
            add_class(&mut offer_unobserved, spec);
        }
        if !table && admitted.is_empty() && !cases.mixed_rejections && let Some(reason) = cases.rejected {
            return (Outcome::Exact(false), reason, admitted, false);
        }
        if !cases.can_skip {
            // This entry has a usable descriptor in every completion.
            // Earlier unread entries can win, but the table is never empty.
            can_be_empty = false;
            break;
        }
    }
    if offer_unobserved.iter().any(|spec| !admitted.contains(spec)) {
        return (Outcome::Unresolved("unknown:image_table_format:device_offer"), RULE, Vec::new(), false);
    }
    let outcome = missing.map_or(Outcome::Exact(true), Outcome::Unresolved);
    (outcome, RULE, admitted, can_be_empty)
}

fn descriptor_row(table: bool, row: &CapturedImageWords) -> DescriptorRow {
    // AMD RDNA2 ISA §8.2.6 Table 45: BASE is bits 39:0, FORMAT
    // 60:52, TYPE 127:124 and DEPTH 140:128. Only table admission
    // uses BASE, testing zero. image_spec uses FORMAT's number kind
    // and TYPE, with the only depth split at >6 faces for TYPE 11.
    // Other bits of unread dwords cannot affect either native predicate.
    let raw = row.map(|word| word.unwrap_or(0));
    let mut cases = DescriptorRow::default();
    for lo in 0..if table && row[0].is_err() { 2 } else { 1 } {
        for format in 0..if row[1].is_err() { 512 } else { 1 } {
            let vary_hi = table && row[1].is_err() && (raw[0] | lo) == 0;
            for hi in 0..if vary_hi { 2 } else { 1 } {
                for ty in 0..if row[3].is_err() { 16 } else { 1 } {
                    let cube = ((raw[3] >> 28) | ty) == 11;
                    for layers in 0..if cube && row[4].is_err() { 2 } else { 1 } {
                        let mut words = raw;
                        words[0] |= lo;
                        words[1] |= (format << 20) | hi;
                        words[3] |= ty << 28;
                        if row[4].is_err() {
                            words[4] = layers * 6;
                        }
                        let result = if table {
                            compute::replay_table_entry(words)
                        } else {
                            compute::image_spec(&Tsharp::decode(&words)).map(Some)
                        };
                        match result {
                            Ok(Some(spec)) => add_class(&mut cases.admitted, spec),
                            Ok(None) => cases.can_skip = true,
                            Err(_) if table => {
                                cases.can_skip = true;
                                if let Ok(spec) = compute::image_spec(&Tsharp::decode(&words)) {
                                    add_class(&mut cases.offer_unobserved, spec);
                                }
                            }
                            Err(reason) => cases.mixed_rejections |= *cases.rejected.get_or_insert(reason) != reason,
                        }
                    }
                }
            }
        }
    }
    cases
}

fn current_words(
    program: u64,
    regs: &Regs,
    cx: &Ctx<'_>,
    registry: &dyn ProgramRegistry,
) -> Result<Vec<u32>, &'static str> {
    if !regs.proven(Space::Sh, compute::REG_PGM_LO)
        || !regs.proven(Space::Sh, compute::REG_PGM_LO + 1)
    {
        return Err("compute_program_address_unproved");
    }
    let addr = compute::program_address(regs);
    let Lookup::Registered { size, .. } = registry.lookup(addr) else {
        return Err("probe_program_registration_unproved");
    };
    if program == 0 || !(4..=MAX_PROGRAM_BYTES).contains(&size) || size % 4 != 0 {
        return Err("probe_program_extent_unproved");
    }
    let range = GuestRange {
        base: addr,
        len: size as u64,
    };
    let arena = cx.io.arena;
    if addr.checked_add(size as u64).is_none()
        || arena.save_hole(range).is_some()
        || arena.gpu_written(range)
        || arena.gpu_image_dirty(range)
        || cx.images.guest_sync_owed(arena, range)
        || cx.unrun.book().is_some_and(|book| book.covers(range))
    {
        return Err("probe_program_version_unproved");
    }
    let mut bytes = vec![0; size];
    arena
        .read(range, &mut bytes)
        .map_err(|_| "probe_program_bytes_unavailable")?;
    Ok(bytes
        .chunks_exact(4)
        .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
        .collect())
}

fn capture(
    args: &Indirect,
    packet: &DispatchPacket,
    regs: &Regs,
    regs_of_code: ComputeRegs,
    words: Vec<u32>,
    code: Vec<Inst>,
    plan: Plan,
) -> Result<Vec<Job>, &'static str> {
    let candidates = scenarios(args)?;
    if packet.predicated
        || compute::initiator_refusal(packet.initiator).is_some()
        || compute::shader_en_clear_noop(packet.initiator)
        || crate::gpu::native_frame::regs::regvalid::dispatch(regs).is_err()
        || !regs.proven(Space::Sh, compute::REG_RSRC1)
    {
        return Err("probe_dispatch_registers_unproved");
    }
    let sh = |reg| regs.get(Space::Sh, reg);
    let users = regs_of_code.user_sgprs();
    if users > compute::MAX_USER_SGPRS {
        return Err("probe_user_sgpr_count_outside_envelope");
    }
    if regs_of_code.lds_dwords() != 0 {
        return Err("probe_workgroup_storage_not_private");
    }
    let mut user = [0; translate::SGPR_DATA_USER as usize];
    for index in 0..users {
        let reg = compute::REG_USER_DATA + index;
        if !regs.proven(Space::Sh, reg) {
            return Err("probe_user_SGPR_unproved");
        }
        user[index as usize] = sh(reg);
    }
    if words.len() > MAX_WORDS {
        return Err("probe_instruction_budget");
    }
    let wave64 = packet.initiator & compute::INITIATOR_W32 == 0;
    let resources = (0..plan.resources.len())
        .map(|_| ResSpec::Buffer {
            format: 0,
            dst_sel: 0xfac,
        })
        .collect();
    let spec = native_spec(&regs_of_code, wave64, resources);
    if args.local != spec.cs_local_size.map(Some) {
        return Err("probe_local_size_differs_from_translation");
    }
    let probe = envelope(&code, &spec, &plan)?;
    Ok(candidates
        .into_iter()
        .map(|groups| Job {
            code: code.clone(),
            words: words.clone(),
            plan: plan.clone(),
            spec: spec.clone(),
            user,
            probe,
            groups,
            draw: Draw::SINGLE,
            missing_users: 0,
            graphics: None,
        })
        .collect())
}

fn stage_part(stage: Stage) -> u8 {
    match stage {
        Stage::Vertex => 0,
        Stage::Fragment => 1,
        Stage::Compute => COMPUTE,
    }
}

fn residual(scope: &mut Scope, at: At, part: u8, reason: &'static str) {
    record(
        scope,
        at,
        Check::Probe,
        part,
        Outcome::Unresolved(reason),
        None,
        "private_shader_execution",
    );
}

/// Use the exact stage spec and known user words. Only missing words are
/// filled, independently of the canonical register book.
pub(in crate::gpu::native_frame) fn graphics(
    scope: &mut Scope,
    at: At,
    words: &[u32],
    code: &[Inst],
    plan: &Plan,
    spec: Spec,
    user: [u32; translate::SGPR_DATA_USER as usize],
    missing_users: u32,
    inputs: Option<GraphicsInputs>,
) {
    let part = stage_part(spec.stage);
    // Each exclusion identifies the missing private Vulkan state. The
    // stage survey separately evaluates the native format, POPS and sample
    // field partitions without issuing a replacement graphics pipeline.
    let unresolved = if words.len() > MAX_WORDS {
        Some("probe_instruction_budget")
    } else if spec.bindless || spec.addresses {
        Some("probe_fixed_or_addressed_bindings_have_no_private_graph")
    } else if spec.ps_input_addr != 0 || !spec.ps_inputs.is_empty() {
        Some("probe_pixel_inputs_have_no_matching_private_vertex_output")
    } else if spec.pops_interlock {
        Some("probe_ordered_pixels_have_no_private_interlock_scenario")
    } else if spec.bary_gs {
        Some("probe_geometry_barycentrics_have_no_matching_private_stage")
    } else if spec.sample_mode != translate::SampleMode::Single {
        Some("probe_sampled_pixels_have_no_private_multisample_state")
    } else {
        None
    };
    if let Some(reason) = unresolved {
        residual(scope, at, part, reason);
        return;
    }
    let probe = match execution_envelope(code, &spec, plan, inputs.as_ref()) {
        Ok(probe) => probe,
        Err(reason) => {
            residual(scope, at, part, reason);
            return;
        }
    };
    if !scope.shader_probes.enqueue(
        Job {
            code: code.to_vec(),
            words: words.to_vec(),
            plan: plan.clone(),
            spec,
            user,
            probe,
            groups: [1; 3],
            draw: Draw::SINGLE,
            missing_users,
            graphics: inputs,
        },
        at,
    ) {
        residual(scope, at, part, "probe_frame_budget");
    }
}

pub(in crate::gpu::native_frame) fn resource_candidate(words: &[u32], code: &[Inst], plan: &Plan) -> bool {
    words.len() <= MAX_WORDS && plan.loads.is_empty() && plan.errors.is_empty()
        && code.iter().all(|i| matches!(i.enc, Enc::Sop1 | Enc::Sop2 | Enc::Sopc | Enc::Sopp | Enc::Vop1 | Enc::Mubuf | Enc::Mtbuf | Enc::Mimg))
}

impl Queue {
    pub(in crate::gpu::native_frame) fn has_room(&self) -> bool {
        self.jobs.len() < MAX_JOBS
    }

    pub(in crate::gpu::native_frame) fn admit_graphics_inputs(&mut self) -> bool {
        if self.graphics_input_checks == MAX_GRAPHICS_INPUT_CHECKS { return false; }
        self.graphics_input_checks += 1;
        true
    }

    pub(in crate::gpu::native_frame) fn needs_capture(&self, at: At) -> bool {
        self.graphics_descriptor_requests.iter().any(|request| request.at == at)
            || self.jobs.iter().any(|(job, waiters)| {
            waiters.first() == Some(&at) && job.graphics.as_ref().is_some_and(GraphicsInputs::needs_capture)
        })
    }

    pub(in crate::gpu::native_frame) fn request_graphics_descriptor(
        &mut self, at: At, part: u8, index: usize, kind: ResKind,
        image_uses: crate::gpu::native_frame::issue::seam::ImageUses, words: compute::ReplayImageSources,
    ) -> bool {
        if self.readback.batches >= MAX_JOBS || self.graphics_descriptor_requests.len() >= MAX_DESCRIPTOR_ROWS as usize {
            return false;
        }
        self.graphics_descriptor_requests.push(GraphicsDescriptorRequest { at, part, index, kind, image_uses, words });
        true
    }

    pub(in crate::gpu::native_frame) fn capture_graphics_descriptors(scope: &mut Scope, at: At, cx: &Ctx<'_>) {
        let queue = &mut scope.shader_probes;
        let requests: Vec<_> = queue.graphics_descriptor_requests.extract_if(.., |request| request.at == at).collect();
        if requests.is_empty() {
            return;
        }
        let sources: Vec<_> = requests.iter().map(|request| ReplayResourceSpec::Device(vec![request.words.clone()])).collect();
        match queue.readback.record(cx, &sources) {
            Ok(snapshots) => {
                queue.graphics_descriptors.extend(requests.into_iter().zip(snapshots).map(|(request, source)| {
                    GraphicsDescriptorCapture {
                        at, part: request.part, kind: request.kind, image_uses: request.image_uses,
                        index: request.index, source,
                    }
                }));
            }
            Err(reason) => {
                for request in requests {
                    residual(scope, at, request.part, reason);
                }
            }
        }
    }

    pub(in crate::gpu::native_frame) fn capture_graphics(&mut self, at: At, rec: &mut dyn crate::gpu::native_frame::issue::seam::Recorder) {
        for (job, waiters) in &mut self.jobs {
            if waiters.first() == Some(&at) && let Some(inputs) = &mut job.graphics {
                inputs.record(rec);
            }
        }
    }

    pub(in crate::gpu::native_frame) fn uses_samplers(&self) -> bool {
        self.jobs.iter().any(|(job, _)| job.graphics.as_ref().is_some_and(GraphicsInputs::uses_samplers))
    }

    pub(in crate::gpu::native_frame) fn set_sampler_count(&mut self, count: Option<usize>) {
        self.sampler_count = count;
    }

    fn enqueue(&mut self, job: Job, at: At) -> bool {
        if let Some((_, entries)) = self.jobs.iter_mut().find(|(cached, _)| {
            cached.graphics.is_none()
                && job.graphics.is_none()
                && cached.words == job.words
                && cached.spec == job.spec
                && cached.user == job.user
                && cached.groups == job.groups
                && cached.probe == job.probe
                && cached.draw == job.draw
                && cached.missing_users == job.missing_users
        }) {
            entries.push(at);
            return true;
        }
        if self.jobs.len() == MAX_JOBS {
            return false;
        }
        self.jobs.push((job, vec![at]));
        true
    }

    pub(super) fn finish(mut self, fenced: bool, scope: &mut Scope) -> Cost {
        let mut cost = Cost {
            descriptor_batches: self.readback.batches,
            descriptor_rows: self.readback.rows,
            descriptor_allocation: self.readback.allocation(),
            ..Cost::default()
        };
        if self.jobs.is_empty() && self.descriptors.is_empty() && self.graphics_descriptors.is_empty() {
            return cost;
        }
        let start = Instant::now();
        for pending in self.descriptors {
            pending.finish(scope, &self.readback, fenced);
        }
        for captured in self.graphics_descriptors {
            let descriptor_snapshot::Resource::Device(rows) = captured.source else { continue; };
            for row in rows {
                match validate_graphics_descriptor(captured.kind, captured.image_uses, self.readback.words(fenced, row)) {
                    Ok(form) => {
                        scope.shader_checks.detail(captured.at, captured.part, &[format!(
                            "graphics_descriptor_snapshot resource={} validation={form}", captured.index,
                        ).into()]);
                        residual(scope, captured.at, captured.part, "probe_graphics_descriptor_capture_requires_command_time_bound_payload");
                    }
                    Err(reason) => residual(scope, captured.at, captured.part, reason),
                }
            }
        }
        self.readback.retire(fenced);
        let mut jobs = Vec::new();
        let mut samplers = readback::SamplerCache::new(self.sampler_count);
        for (mut job, waiters) in self.jobs {
            let part = stage_part(job.spec.stage);
            match if fenced {
                prepare(job, &mut samplers)
            } else {
                if let Some(inputs) = job.graphics.take() {
                    inputs.abandon_unfenced_copies();
                }
                Err("probe_canonical_fence_unobserved")
            } {
                Ok(prepared) => jobs.push((prepared, waiters)),
                Err(reason) => {
                    for at in waiters {
                        residual(scope, at, part, reason);
                    }
                }
            }
        }
        if !jobs.is_empty() {
            let c = device::ctx();
            let executed = Batch::create(c).and_then(|batch| batch.run(&jobs, &mut cost));
            for (job, waiters) in &jobs {
                let witness = executed.and_then(|()| job.witness());
                for &at in waiters {
                    match &witness {
                        Ok(Observations::Complete(rows)) => {
                            for (slot, row) in rows.iter().enumerate() {
                                use super::{On, Policy};
                                use crate::gpu::native_frame::probe_seal::{adopt_probe_slot, observed_probe_slot};
                                // A shared job ran once. Its sealed origin
                                // belongs to the command that enqueued it.
                                let run = scope.shader_checks.seal_run().filter(|_| {
                                    job.stage == Stage::Compute && waiters.first() == Some(&at)
                                });
                                let value = if let Some(run) = run {
                                    observed_probe_slot(On::seal_batch(scope), run, at, row.hits, row.value)
                                } else {
                                    adopt_probe_slot(&mut rdna::seal::Evaluation::off(), row.hits, row.value)
                                };
                                record(
                                    scope,
                                    at,
                                    Check::Probe,
                                    stage_part(job.stage),
                                    Outcome::ProbeObserved {
                                        groups: job.groups,
                                        pc: job.probe.pc,
                                        register: job.probe.register_word,
                                        missing_users: job.missing_users,
                                        slot: slot as u32,
                                        hits: row.hits,
                                        identity: row.identity,
                                    },
                                    value.map(u64::from),
                                    "private_shader_execution",
                                );
                            }
                            if rows.first().is_some_and(|row| row.hits != 0) {
                                for (range, bytes) in job.assets.iter().filter_map(Bound::written_bytes) {
                                    // Report the readback of the private binding,
                                    // including bytes outside the observed store.
                                    let digest = bytes.iter().fold(0xcbf29ce484222325u64, |hash, &byte| {
                                        (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3)
                                    });
                                    scope.shader_checks.detail(at, stage_part(job.stage), &[format!(
                                        "private_writable_buffer={:#x}+{:#x},fnv1a64={digest:016x}", range.base, range.len,
                                    ).into()]);
                                }
                            }
                            residual(
                                scope,
                                at,
                                stage_part(job.stage),
                                if job.stage == Stage::Compute {
                                    "probe_other_feasible_group_values_untested"
                                } else {
                                    "probe_other_legal_draw_and_user_inputs_untested"
                                },
                            );
                        }
                        Ok(Observations::Overflow { reserved, slots }) => record(
                            scope,
                            at,
                            Check::Probe,
                            stage_part(job.stage),
                            Outcome::ProbeOverflow {
                                reserved: *reserved,
                                slots: *slots,
                            },
                            None,
                            RESULT_OVERFLOW,
                        ),
                        Err(reason) => residual(scope, at, stage_part(job.stage), reason),
                    }
                }
            }
            if executed == Err(IN_FLIGHT_UNKNOWN) {
                // A driver failure left the submission in an unknown state.
                // Keep its few private allocations alive until process exit.
                std::mem::forget(jobs);
            }
        }
        cost.elapsed_us = start.elapsed().as_micros();
        cost
    }
}

fn offer_fits(
    limits: &vk::PhysicalDeviceLimits,
    stage: Stage,
    groups: [u32; 3],
    draw: Draw,
    sgpr_bytes: u64,
    storage: u32,
    result_bytes: u64,
) -> bool {
    // RuntimeSpirv-x-06432: LocalSize product is limited by
    // maxComputeWorkGroupInvocations. VkWriteDescriptorSet-00332/00333
    // cap the uniform and storage descriptor ranges.
    let launch = if stage == Stage::Compute {
        !limits.max_compute_work_group_size.contains(&0)
            && groups
                .into_iter()
                .try_fold(1u32, u32::checked_mul)
                .is_some_and(|count| count <= MAX_GROUP_INVOCATIONS)
            && groups
                .into_iter()
                .zip(limits.max_compute_work_group_count)
                .all(|(n, max)| n != 0 && n <= max)
            && limits.max_compute_work_group_invocations >= 1
    } else {
        let [width, height] = draw.size;
        (1..=4).contains(&width)
            && (1..=4).contains(&height)
            && (1..=4).contains(&draw.instances)
            && limits.max_framebuffer_width >= width
            && limits.max_framebuffer_height >= height
            && limits.max_framebuffer_layers >= 1
            && limits.max_viewports >= 1
            && limits.max_viewport_dimensions[0] >= width
            && limits.max_viewport_dimensions[1] >= height
            && limits
                .framebuffer_no_attachments_sample_counts
                .contains(vk::SampleCountFlags::TYPE_1)
    };
    launch
        && limits.max_bound_descriptor_sets >= 1
        && limits.max_per_stage_resources > storage
        && limits.max_per_stage_descriptor_uniform_buffers >= 1
        && limits.max_per_stage_descriptor_storage_buffers >= storage
        && limits.max_descriptor_set_uniform_buffers >= 1
        && limits.max_descriptor_set_storage_buffers >= storage
        && u64::from(limits.max_uniform_buffer_range) >= sgpr_bytes
        && u64::from(limits.max_storage_buffer_range) >= result_bytes
}

fn compute_probe_fits(local: [u32; 3], groups: [u32; 3], limits: &vk::PhysicalDeviceLimits) -> bool {
    // RuntimeSpirv-x-06432 and 06429..06431 bound the declared local size.
    // vkCmdDispatch group counts are checked separately by offer_fits.
    if !local.into_iter().zip(limits.max_compute_work_group_size)
        .all(|(size, limit)| size != 0 && size <= limit)
    {
        return false;
    }
    local.into_iter().try_fold(1, u32::checked_mul).is_some_and(|size| {
        size <= limits.max_compute_work_group_invocations
            && groups.into_iter().try_fold(size, u32::checked_mul)
                .is_some_and(|total| total != 0 && total <= MAX_GROUP_INVOCATIONS)
    })
}

fn descriptors_fit(limits: &vk::PhysicalDeviceLimits, bindings: &[(u32, Descriptor)]) -> bool {
    // Vulkan VkPhysicalDeviceLimits includes texel views in the sampled
    // image and storage image descriptor limits, respectively.
    let count = |types: &[vk::DescriptorType]| bindings.iter().filter(|(_, d)| types.contains(&d.ty())).count() as u32;
    use vk::DescriptorType as Ty;
    let samplers = count(&[Ty::SAMPLER]);
    let sampled = count(&[Ty::SAMPLED_IMAGE, Ty::UNIFORM_TEXEL_BUFFER]);
    let storage = count(&[Ty::STORAGE_IMAGE, Ty::STORAGE_TEXEL_BUFFER]);
    let buffers = count(&[Ty::STORAGE_BUFFER]);
    bindings.len() as u32 <= limits.max_per_stage_resources
        && samplers <= limits.max_per_stage_descriptor_samplers.min(limits.max_descriptor_set_samplers)
        && sampled <= limits.max_per_stage_descriptor_sampled_images.min(limits.max_descriptor_set_sampled_images)
        && storage <= limits.max_per_stage_descriptor_storage_images.min(limits.max_descriptor_set_storage_images)
        && buffers <= limits.max_per_stage_descriptor_storage_buffers.min(limits.max_descriptor_set_storage_buffers)
        && bindings.iter().all(|(_, d)| !matches!(d, Descriptor::Buffer(ty, b) if *ty == Ty::STORAGE_BUFFER && b.range > u64::from(limits.max_storage_buffer_range)))
}

fn storage_stage_offer(stage: Stage, offer: Option<&crate::gpu::offer::Offer>) -> Result<(), &'static str> {
    // Vulkan RuntimeSpirv: vertexPipelineStoresAndAtomics enables stores
    // and atomics in vertex stages, fragmentStoresAndAtomics in fragment.
    if stage != Stage::Compute
        && offer.is_none_or(|offer| offer.stage_stores_refusal(stage == Stage::Vertex, stage == Stage::Fragment, true).is_some())
    {
        return Err("probe_stage_storage_unoffered");
    }
    Ok(())
}

fn prepare(mut job: Job, samplers: &mut readback::SamplerCache) -> Result<Prepared, &'static str> {
    let c = device::try_ctx().ok_or("probe_device_unavailable")?;
    let stage = job.spec.stage;
    if stage == Stage::Compute {
        if job.spec.lane_pad {
            return Err("probe_workgroup_padding_unproved");
        }
        if !compute_probe_fits(job.spec.cs_local_size, job.groups, &c.limits) {
            return Err("probe_workgroup_limits_or_budget");
        }
    }
    let result_bytes = result_bytes(job.probe.slots);
    let (flags, queue) = match stage {
        Stage::Compute => (vk::ShaderStageFlags::COMPUTE, vk::QueueFlags::COMPUTE),
        Stage::Vertex => (vk::ShaderStageFlags::VERTEX, vk::QueueFlags::GRAPHICS),
        Stage::Fragment => (vk::ShaderStageFlags::FRAGMENT, vk::QueueFlags::GRAPHICS),
    };
    let storage = if job.graphics.is_none() { 1 + job.plan.resources.len() as u32 } else { 1 };
    let storage_bytes = if storage == 2 { result_bytes.max(INPUT_BYTES) } else { result_bytes };
    let sgpr_bytes = u64::from(translate::sgpr_data_dwords(&job.plan).next_multiple_of(4)) * 4;
    if hostlife::is_lost()
        || UNCONFIRMED_BATCH.load(Ordering::Acquire)
        || !offer_fits(
            &c.limits,
            stage,
            job.groups,
            job.draw,
            sgpr_bytes,
            storage,
            storage_bytes,
        )
        || !c.queue_family_properties[c.queue_family as usize]
            .queue_flags
            .contains(queue)
    {
        return Err("probe_stage_offer_unavailable");
    }
    storage_stage_offer(stage, crate::gpu::offer::current())?;
    let modes = offer_modes::current();
    let classes = job.graphics.as_ref().map(GraphicsInputs::texel_classes).unwrap_or_default();
    let out = translate::translate_private_probe_with_texels(
        &job.code,
        &job.plan,
        &job.spec,
        modes.frame(flags),
        modes.stage_lanes(flags),
        job.probe,
        &classes,
    )
    .map_err(|_| "probe_translation_refused")?;
    if !out.warnings.is_empty()
        || crate::gpu::offer::shader_current()
            .is_none_or(|offer| offer.module_missing(&out.spirv).is_some())
    {
        return Err("probe_translation_or_offer_refused");
    }
    let mut bindings = Vec::with_capacity(out.bindings.len());
    for binding in &out.bindings {
        if bindings.iter().any(|&(slot, _)| slot == binding.binding) {
            return Err("probe_private_bindings_unproved");
        }
        bindings.push((binding.binding, binding.kind));
    }
    if !bindings.iter().any(|&(_, kind)| kind == BindingKind::SgprUniform)
        || !bindings.iter().any(|&(_, kind)| kind == BindingKind::Debug) {
        return Err("probe_private_bindings_unproved");
    }
    let mut uniform = vec![0; sgpr_bytes as usize / 4];
    uniform[..job.user.len()].copy_from_slice(&job.user);
    let assets = job.graphics.take().map(|inputs| inputs.prepare(c, &mut uniform, &job.plan, samplers)).transpose()?.unwrap_or_default();
    Prepared::create(
        c,
        &out.spirv,
        &bindings,
        uniform,
        result_bytes,
        job,
        assets,
        storage == 2,
    )
}

struct Prepared {
    device: &'static ash::Device,
    uniform: Buffer,
    debug: Buffer,
    input: Option<Buffer>,
    assets: Vec<Bound>,
    layout: vk::DescriptorSetLayout,
    pipeline_layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    module: vk::ShaderModule,
    vertex: vk::ShaderModule,
    pool: vk::DescriptorPool,
    set: vk::DescriptorSet,
    probe: PrivateProbe,
    stage: Stage,
    groups: [u32; 3],
    local_invocations: u32,
    draw: Draw,
    missing_users: u32,
}

#[derive(Debug, PartialEq, Eq)]
struct Observation {
    hits: u32,
    value: u32,
    identity: [u32; 3],
}

#[derive(Debug, PartialEq, Eq)]
enum Observations {
    Complete(Vec<Observation>),
    Overflow { reserved: u32, slots: u32 },
}

impl Prepared {
    fn create(
        c: &'static device::Ctx,
        spirv: &[u32],
        slots: &[(u32, BindingKind)],
        data: Vec<u32>,
        result_bytes: u64,
        job: Job,
        assets: Vec<Bound>,
        synthetic_input: bool,
    ) -> Result<Self, &'static str> {
        let sgpr_bytes = (data.len() * 4) as u64;
        let uniform = Buffer::private(
            sgpr_bytes,
            vk::BufferUsageFlags::UNIFORM_BUFFER,
            MAX_ALLOCATION,
        )
        .map_err(|_| "probe_uniform_allocation_unavailable")?;
        let debug = Buffer::private(
            result_bytes,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            MAX_ALLOCATION,
        )
        .map_err(|_| "probe_result_allocation_unavailable")?;
        let input = synthetic_input
            .then(|| {
                Buffer::private(
                    INPUT_BYTES,
                    vk::BufferUsageFlags::STORAGE_BUFFER,
                    MAX_ALLOCATION,
                )
            })
            .transpose()
            .map_err(|_| "probe_input_allocation_unavailable")?;
        let mut made = Self {
            device: &c.device,
            uniform,
            debug,
            input,
            assets,
            layout: vk::DescriptorSetLayout::null(),
            pipeline_layout: vk::PipelineLayout::null(),
            pipeline: vk::Pipeline::null(),
            module: vk::ShaderModule::null(),
            vertex: vk::ShaderModule::null(),
            pool: vk::DescriptorPool::null(),
            set: vk::DescriptorSet::null(),
            probe: job.probe,
            stage: job.spec.stage,
            groups: job.groups,
            local_invocations: if job.spec.stage == Stage::Compute {
                // Checked by compute_probe_fits before construction.
                job.spec.cs_local_size.into_iter().product()
            } else {
                0
            },
            draw: job.draw,
            missing_users: job.missing_users,
        };
        let flags = match made.stage {
            Stage::Compute => vk::ShaderStageFlags::COMPUTE,
            Stage::Vertex => vk::ShaderStageFlags::VERTEX,
            Stage::Fragment => vk::ShaderStageFlags::FRAGMENT,
        };
        let descriptors = slots.iter().map(|&(slot, kind)| {
            let buffer = |ty, buffer: &Buffer, range| Descriptor::Buffer(ty, vk::DescriptorBufferInfo::default().buffer(buffer.handle()).range(range));
            let storage = vk::DescriptorType::STORAGE_BUFFER;
            let desc = match kind {
                BindingKind::SgprUniform => buffer(vk::DescriptorType::UNIFORM_BUFFER, &made.uniform, sgpr_bytes),
                BindingKind::Debug => buffer(storage, &made.debug, result_bytes),
                BindingKind::Buffer(0) if let Some(input) = &made.input => buffer(storage, input, INPUT_BYTES),
                BindingKind::Buffer(i) | BindingKind::TexelBuffer(i) | BindingKind::Image(i) | BindingKind::Sampler(i) => {
                    made.assets.get(i).ok_or("probe_private_resource_binding_absent")?.descriptor(kind)?
                }
                _ => return Err("probe_private_bindings_unproved"),
            };
            Ok((slot, desc))
        }).collect::<Result<Vec<_>, &'static str>>()?;
        if !descriptors_fit(&c.limits, &descriptors) { return Err("probe_private_descriptor_offer_unavailable"); }
        let mut pool_counts = std::collections::BTreeMap::new();
        let layouts = descriptors.iter().map(|(slot, desc)| {
            let ty = desc.ty();
            *pool_counts.entry(ty.as_raw()).or_insert(0) += 1;
            vk::DescriptorSetLayoutBinding::default().binding(*slot).descriptor_type(ty).descriptor_count(1).stage_flags(flags)
        }).collect::<Vec<_>>();
        let pools = pool_counts.into_iter().map(|(ty, count)| {
            vk::DescriptorPoolSize::default().ty(vk::DescriptorType::from_raw(ty)).descriptor_count(count)
        }).collect::<Vec<_>>();
        let d = made.device;
        unsafe {
            made.uniform
                .mapped()
                .cast::<u32>()
                .copy_from_nonoverlapping(data.as_ptr(), data.len());
            if let Some(input) = &made.input {
                for i in 0..INPUT_WORDS {
                    input.mapped().cast::<u32>().add(i).write(input_word(i));
                }
            }
            made.layout = d
                .create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default().bindings(&layouts),
                    None,
                )
                .map_err(vk_lost("vkCreateDescriptorSetLayout"))
                .map_err(|_| "probe_set_layout_failed")?;
            made.pool = d
                .create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .max_sets(1)
                        .pool_sizes(&pools),
                    None,
                )
                .map_err(vk_lost("vkCreateDescriptorPool"))
                .map_err(|_| "probe_descriptor_pool_failed")?;
            let sets = [made.layout];
            made.set = d
                .allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(made.pool)
                        .set_layouts(&sets),
                )
                .map_err(vk_lost("vkAllocateDescriptorSets"))
                .map_err(|_| "probe_descriptor_set_failed")?[0];
            let writes = descriptors.iter().map(|(slot, desc)| desc.write(made.set, *slot)).collect::<Vec<_>>();
            d.update_descriptor_sets(&writes, &[]);
            made.pipeline_layout = d
                .create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default().set_layouts(&sets),
                    None,
                )
                .map_err(vk_lost("vkCreatePipelineLayout"))
                .map_err(|_| "probe_pipeline_layout_failed")?;
            made.module =
                work::create_module(d, &vk::ShaderModuleCreateInfo::default().code(spirv), None)
                    .map_err(|_| "probe_module_create_failed")?;
            let mut required = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
                .required_subgroup_size(32);
            let mut shader = vk::PipelineShaderStageCreateInfo::default()
                .stage(flags)
                .module(made.module)
                .name(c"main");
            if c.wants_subgroup32(flags) {
                shader = shader.push_next(&mut required);
            }
            let pipelines = if made.stage == Stage::Compute {
                let ci = vk::ComputePipelineCreateInfo::default()
                    .stage(shader)
                    .layout(made.pipeline_layout);
                work::create_compute(d, vk::PipelineCache::null(), &[ci], None)
            } else {
                if made.stage == Stage::Fragment {
                    let fullscreen = fullscreen_triangle();
                    made.vertex = work::create_module(
                        d,
                        &vk::ShaderModuleCreateInfo::default().code(&fullscreen),
                        None,
                    )
                    .map_err(|_| "probe_private_vertex_module_failed")?;
                }
                made.graphics_pipeline(shader)
            }
            .map_err(|(pipelines, _)| {
                if hostlife::free_allowed() {
                    for pipe in pipelines {
                        d.destroy_pipeline(pipe, None);
                    }
                }
                "probe_pipeline_create_failed"
            })?;
            made.pipeline = pipelines[0];
        }
        Ok(made)
    }

    unsafe fn graphics_pipeline(
        &self,
        shader: vk::PipelineShaderStageCreateInfo<'_>,
    ) -> Result<Vec<vk::Pipeline>, (Vec<vk::Pipeline>, vk::Result)> {
        let vertex = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(self.vertex)
            .name(c"main");
        let stages = [shader, vertex];
        let stages = &stages[..if self.stage == Stage::Fragment { 2 } else { 1 }];
        let vi = vk::PipelineVertexInputStateCreateInfo::default();
        let ia = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let area = [self.draw.area()];
        let view = [vk::Viewport::default()
            .width(self.draw.size[0] as f32)
            .height(self.draw.size[1] as f32)
            .max_depth(1.0)];
        let viewport = vk::PipelineViewportStateCreateInfo::default()
            .viewports(&view)
            .scissors(&area);
        let raster = vk::PipelineRasterizationStateCreateInfo::default()
            .rasterizer_discard_enable(self.stage == Stage::Vertex)
            .line_width(1.0);
        let samples = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let blend = vk::PipelineColorBlendStateCreateInfo::default();
        // VkPipelineRenderingCreateInfo specifies "the view mask and
        // format of attachments" for a pipeline without a VkRenderPass.
        // Both the scope and the pipeline have no attachments.
        let mut rendering = vk::PipelineRenderingCreateInfo::default();
        let ci = vk::GraphicsPipelineCreateInfo::default()
            .stages(stages)
            .vertex_input_state(&vi)
            .input_assembly_state(&ia)
            .viewport_state(&viewport)
            .rasterization_state(&raster)
            .multisample_state(&samples)
            .color_blend_state(&blend)
            .layout(self.pipeline_layout)
            .push_next(&mut rendering);
        unsafe { work::create_graphics(self.device, vk::PipelineCache::null(), &[ci], None) }
    }

    fn witness(&self) -> Result<Observations, &'static str> {
        // Called only after the private fence and the shader-to-host
        // memory dependency over this coherent allocation.
        let ptr = self.debug.mapped().cast::<u32>();
        let reserved = unsafe { ptr.read() };
        if reserved > self.probe.slots {
            return Ok(Observations::Overflow {
                reserved,
                slots: self.probe.slots,
            });
        }
        if reserved == 0 {
            return Err("probe_no_invocations_reserved");
        }
        let rows = (0..reserved as usize)
            .map(|slot| {
                let record = unsafe { ptr.add(1 + slot * RESULT_STRIDE) };
                let [hits, value, x, y, z] =
                    unsafe { record.cast::<[u32; RESULT_STRIDE]>().read() };
                Observation {
                    hits,
                    value,
                    identity: [x, y, z],
                }
            })
            .collect();
        Ok(Observations::Complete(rows))
    }
}

impl Drop for Prepared {
    fn drop(&mut self) {
        if !hostlife::free_allowed() {
            return;
        }
        let d = self.device;
        unsafe {
            d.destroy_pipeline(self.pipeline, None);
            d.destroy_shader_module(self.module, None);
            d.destroy_shader_module(self.vertex, None);
            d.destroy_pipeline_layout(self.pipeline_layout, None);
            d.destroy_descriptor_pool(self.pool, None);
            d.destroy_descriptor_set_layout(self.layout, None);
        }
    }
}

fn fullscreen_triangle() -> Vec<u32> {
    use rspirv::{
        binary::Assemble,
        dr::{Builder, Operand},
        spirv,
    };

    let mut b = Builder::new();
    b.set_version(1, 3);
    b.capability(spirv::Capability::Shader);
    b.memory_model(spirv::AddressingModel::Logical, spirv::MemoryModel::GLSL450);
    let t_void = b.type_void();
    let t_fn = b.type_function(t_void, []);
    let t_u32 = b.type_int(32, 0);
    let t_f32 = b.type_float(32, None);
    let t_v4f = b.type_vector(t_f32, 4);
    let t_p_in_u = b.type_pointer(None, spirv::StorageClass::Input, t_u32);
    let t_p_out_v4 = b.type_pointer(None, spirv::StorageClass::Output, t_v4f);
    let v_vi = b.variable(t_p_in_u, None, spirv::StorageClass::Input, None);
    let v_pos = b.variable(t_p_out_v4, None, spirv::StorageClass::Output, None);
    b.decorate(
        v_vi,
        spirv::Decoration::BuiltIn,
        [Operand::BuiltIn(spirv::BuiltIn::VertexIndex)],
    );
    b.decorate(
        v_pos,
        spirv::Decoration::BuiltIn,
        [Operand::BuiltIn(spirv::BuiltIn::Position)],
    );
    let c1 = b.constant_bit32(t_u32, 1);
    let c2 = b.constant_bit32(t_u32, 2);
    let f2 = b.constant_bit32(t_f32, 2.0f32.to_bits());
    let fm1 = b.constant_bit32(t_f32, (-1.0f32).to_bits());
    let f0 = b.constant_bit32(t_f32, 0.0f32.to_bits());
    let f1 = b.constant_bit32(t_f32, 1.0f32.to_bits());
    let f = b
        .begin_function(t_void, None, spirv::FunctionControl::NONE, t_fn)
        .unwrap();
    b.begin_block(None).unwrap();
    let vi = b.load(t_u32, None, v_vi, None, []).unwrap();
    let sh = b.shift_left_logical(t_u32, None, vi, c1).unwrap();
    let xb = b.bitwise_and(t_u32, None, sh, c2).unwrap();
    let yb = b.bitwise_and(t_u32, None, vi, c2).unwrap();
    let xf = b.convert_u_to_f(t_f32, None, xb).unwrap();
    let yf = b.convert_u_to_f(t_f32, None, yb).unwrap();
    let x = b.f_mul(t_f32, None, xf, f2).unwrap();
    let x = b.f_add(t_f32, None, x, fm1).unwrap();
    let y = b.f_mul(t_f32, None, yf, f2).unwrap();
    let y = b.f_add(t_f32, None, y, fm1).unwrap();
    let pos = b.composite_construct(t_v4f, None, [x, y, f0, f1]).unwrap();
    b.store(v_pos, pos, None, []).unwrap();
    b.ret().unwrap();
    b.end_function().unwrap();
    b.entry_point(spirv::ExecutionModel::Vertex, f, "main", [v_vi, v_pos]);
    b.module().assemble()
}

/// Private fixture words, distinct across offsets. The probe never supplies
/// raw guest descriptors or binds an address from the guest arena.
fn input_word(index: usize) -> u32 {
    0xa71f_0000 | index as u32
}

struct Batch {
    context: &'static device::Ctx,
    pool: vk::CommandPool,
    fence: vk::Fence,
}

impl Batch {
    fn create(context: &'static device::Ctx) -> Result<Self, &'static str> {
        let device = &context.device;
        unsafe {
            let pool = device
                .create_command_pool(
                    &vk::CommandPoolCreateInfo::default()
                        .queue_family_index(context.queue_family)
                        .flags(vk::CommandPoolCreateFlags::TRANSIENT),
                    None,
                )
                .map_err(vk_lost("vkCreateCommandPool"))
                .map_err(|_| "probe_command_pool_failed")?;
            let mut batch = Self {
                context,
                pool,
                fence: vk::Fence::null(),
            };
            batch.fence = device
                .create_fence(&vk::FenceCreateInfo::default(), None)
                .map_err(vk_lost("vkCreateFence"))
                .map_err(|_| "probe_fence_create_failed")?;
            Ok(batch)
        }
    }

    fn run(self, jobs: &[(Prepared, Vec<At>)], cost: &mut Cost) -> Result<(), &'static str> {
        let d = &self.context.device;
        let cbi = vk::CommandBufferAllocateInfo::default()
            .command_pool(self.pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        unsafe {
            let cmd = d
                .allocate_command_buffers(&cbi)
                .map_err(vk_lost("vkAllocateCommandBuffers"))
                .map_err(|_| "probe_command_allocate_failed")?[0];
            d.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
            .map_err(vk_lost("vkBeginCommandBuffer"))
            .map_err(|_| "probe_begin_failed")?;
            let mut stages = vk::PipelineStageFlags2::empty();
            for (job, _) in jobs {
                if job.stage == Stage::Compute {
                    let point = vk::PipelineBindPoint::COMPUTE;
                    d.cmd_bind_pipeline(cmd, point, job.pipeline);
                    d.cmd_bind_descriptor_sets(cmd, point, job.pipeline_layout, 0, &[job.set], &[]);
                    let [x, y, z] = job.groups;
                    d.cmd_dispatch(cmd, x, y, z);
                    stages |= vk::PipelineStageFlags2::COMPUTE_SHADER;
                } else {
                    let point = vk::PipelineBindPoint::GRAPHICS;
                    let stage = if job.stage == Stage::Vertex { vk::PipelineStageFlags2::VERTEX_SHADER } else { vk::PipelineStageFlags2::FRAGMENT_SHADER };
                    for asset in &job.assets {
                        asset.record_upload(cmd, stage);
                    }
                    d.cmd_begin_rendering(
                        cmd,
                        &vk::RenderingInfo::default()
                            .render_area(job.draw.area())
                            .layer_count(1),
                    );
                    d.cmd_bind_pipeline(cmd, point, job.pipeline);
                    d.cmd_bind_descriptor_sets(cmd, point, job.pipeline_layout, 0, &[job.set], &[]);
                    d.cmd_draw(cmd, 3, job.draw.instances, 0, 0);
                    d.cmd_end_rendering(cmd);
                    stages |= stage;
                }
            }
            // Vulkan Synchronization and Cache Control: "A memory barrier or
            // other memory dependency must be used" for host visibility after
            // a fence. Only the result buffers and private writable bindings
            // can receive storage writes.
            let after = [vk::MemoryBarrier2::default()
                .src_stage_mask(stages)
                .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                .dst_access_mask(vk::AccessFlags2::HOST_READ)];
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&after));
            d.end_command_buffer(cmd)
                .map_err(vk_lost("vkEndCommandBuffer"))
                .map_err(|_| "probe_end_failed")?;
            let buffers = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
            let submit = [vk::SubmitInfo2::default().command_buffer_infos(&buffers)];
            let queue = self.context.queue.lock();
            d.queue_submit2(*queue, &submit, self.fence)
                .map_err(vk_lost("vkQueueSubmit2"))
                .map_err(|_| "probe_submit_failed")?;
            cost.submits = 1;
            cost.jobs = jobs.len();
            for (job, _) in jobs {
                match job.stage {
                    Stage::Compute => {
                        cost.compute_invocations += job.groups.into_iter().product::<u32>() * job.local_invocations
                    }
                    Stage::Vertex => cost.vertices += 3 * job.draw.instances,
                    Stage::Fragment => {
                        cost.vertices += 3 * job.draw.instances;
                        cost.covered_pixels +=
                            job.draw.size.into_iter().product::<u32>() * job.draw.instances;
                    }
                }
            }
            cost.bytes = jobs
                .iter()
                .map(|(job, _)| {
                    job.uniform.allocation
                        + job.debug.allocation
                        + job.input.as_ref().map_or(0, |b| b.allocation)
                        + job.assets.iter().map(Bound::bytes).sum::<u64>()
                })
                .sum();
            if d.wait_for_fences(&[self.fence], true, u64::MAX)
                .map_err(vk_lost("vkWaitForFences"))
                .is_err()
            {
                if d.queue_wait_idle(*queue)
                    .map_err(vk_lost("vkQueueWaitIdle"))
                    .is_err()
                    && hostlife::free_allowed()
                {
                    UNCONFIRMED_BATCH.store(true, Ordering::Release);
                    drop(queue);
                    std::mem::forget(self);
                    return Err(IN_FLIGHT_UNKNOWN);
                }
                return Err("probe_fence_failed");
            }
            Ok(())
        }
    }
}

impl Drop for Batch {
    fn drop(&mut self) {
        if !hostlife::free_allowed() {
            return;
        }
        unsafe {
            self.context.device.destroy_fence(self.fence, None);
            self.context.device.destroy_command_pool(self.pool, None);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::{Frame, Summary};

    #[test]
    fn captured_register_proof_keeps_compute_plan_and_specialization_inputs_distinct() {
        let thread = compute::REG_NUM_THREAD_X;
        let fields = [(compute::REG_RSRC2, 2), (thread, 1), (thread + 1, 2),
            (thread + 2, 3), (compute::REG_RSRC1, 0)];
        let code = rdna::decode_native_program(&[0xbf81_0000]).unwrap();
        for (omit, reason) in [
            (0, "compute_specialization_rsrc2_unproved"),
            (1, "compute_specialization_thread_counts_unproved"),
            (2, "compute_specialization_thread_counts_unproved"),
            (3, "compute_specialization_thread_counts_unproved"),
            (4, "compute_specialization_rsrc1_unproved"),
        ] {
            let mut regs = Regs::unwritten();
            for (i, (reg, value)) in fields.into_iter().enumerate() {
                if i != omit {
                    regs.set(Space::Sh, reg, value);
                }
            }
            let captured = CapturedRegisters::read(&regs);
            assert_eq!(captured.plan(|users, seeds| analysis::analyze_native(&code, users, 0, &seeds)).is_some(), omit == 4);
            assert_eq!(captured.for_lowering(), Err(reason));
            let (reg, value) = fields[omit];
            regs.set(Space::Sh, reg, value);
            let captured = CapturedRegisters::read(&regs);
            assert!(captured.plan(|users, seeds| analysis::analyze_native(&code, users, 0, &seeds)).unwrap().errors.is_empty());
            assert_eq!(captured.for_lowering(), Ok(ComputeRegs { rsrc1: 0, rsrc2: 2, num_thread: [1, 2, 3] }));
        }
    }

    #[test]
    fn compute_replay_lowering_records_completed_output_and_names_missing_inputs() {
        let _offer = offer_modes::test_scope::without_device();
        let mut scope = Scope::default();
        let at = At { queue: 0, submit: 1, seq: 1, packet: 4 };
        let regs = ComputeRegs { rsrc1: 0, rsrc2: 2, num_thread: [32, 1, 1] };
        // RDNA2 ISA §12.5: toggle between SOPP S_NOP and S_SETHALT.
        let clean = [0xbf80_0000, 0xbf81_0000];
        let warns = [0xbf8d_0001, 0xbf81_0000];
        let code = rdna::decode_native_program(&clean).unwrap();
        let plan = analysis::analyze_native(&code, 1, 0, &regs.seeds());
        let spec = native_store::specialization_spec(&regs, false, Vec::new(), false, false, &code, &plan, &offer_modes::current().lod_offer());
        let native = || native_store::translate_specialization(&clean, compute::content_hash(&clean), spec.clone()).unwrap().1.out;
        let before = native();
        assert!(before.warnings.is_empty());
        for (seq, words, wave64, bindless) in [(1, clean, false, false), (2, warns, true, true), (3, clean, false, false)] {
            let code = rdna::decode_native_program(&words).unwrap();
            let plan = analysis::analyze_native(&code, 1, 0, &regs.seeds());
            assert!(plan.errors.is_empty());
            let at = At { seq, ..at };
            compute_lowering(&mut scope, at, compute::content_hash(&words), &words, &code, Ok(regs), Some(&plan), wave64, bindless, |_, _| panic!("no image resources"));
            assert_eq!(scope.shader_test_rows(at, Check::Translation).next().unwrap().1, Outcome::Exact(true));
        }

        let missing = At { seq: 4, ..at };
        let reason = "compute_specialization_rsrc1_unproved";
        compute_lowering(&mut scope, missing, compute::content_hash(&clean), &clean, &code, Err(reason), Some(&plan), false, false, |_, _| unreachable!());
        assert_eq!(scope.shader_test_rows(missing, Check::Translation).next().unwrap().1, Outcome::Unresolved(reason));

        let invalid = At { seq: 5, ..at };
        let partial = ComputeRegs { num_thread: [0x1_0020, 1, 1], ..regs };
        compute_lowering(&mut scope, invalid, compute::content_hash(&clean), &clean, &code, Ok(partial), Some(&plan), false, false, |_, _| unreachable!());
        assert_eq!(scope.shader_test_rows(invalid, Check::Translation).next().unwrap().1, Outcome::Exact(false));
        let after = native();
        assert_eq!(before.spirv, after.spirv);
        assert_eq!(before.warnings, after.warnings);
        assert!(scope.shader_probes.jobs.is_empty());

        scope.canonical(&Frame::new(0));
        let mut text = String::new();
        scope.report(0, &mut text, &mut Summary::default());
        assert!(text.contains("seal_translation_check=site.bed5f3f65497.1 branch=alu.unsupported.fail outcome=Fail occurrences=1"), "{text}");
        assert!(text.contains("seal_translation_check=site.13ea251592b8.1 branch=wave.lane_mode.exact outcome=Pass occurrences=2"), "{text}");
        assert!(text.contains(reason), "{text}");
        assert!(text.contains(native_store::refusal::PARTIAL_GROUP), "{text}");
    }

    #[test]
    fn compute_replay_requires_the_image_form_from_the_dispatch() {
        use rdna::translate::{ImageDim, NumClass};

        let _offer = offer_modes::test_scope::without_device();
        // RDNA2 ISA §12.16: IMAGE_LOAD v[4:7], v[0:1], s[0:7], 2D, dmask 0xf.
        let words = [0xf000_0f08, 4 << 8, 0xbf81_0000];
        let code = rdna::decode_native_program(&words).unwrap();
        assert_eq!(code[0].base_name(), Some("image_load"));
        let regs = ComputeRegs { rsrc1: 1, rsrc2: 8 << 1, num_thread: [32, 1, 1] };
        let plan = analysis::analyze_native(&code, 8, 0, &regs.seeds());
        assert!(plan.errors.is_empty(), "{:?}", plan.errors);
        assert_eq!(plan.resources.len(), 1);
        assert_eq!(plan.resources[0].kind, ResKind::Image);
        let at = At { queue: 0, submit: 1, seq: 1, packet: 4 };
        let mut scope = Scope::default();
        let image = ResSpec::Image { dim: ImageDim::D2, class: NumClass::Float, depth: false };
        let absent = "compute_specialization_device_image_descriptor_unobserved";
        let invalid = "image_type_unknown";
        let cases = [
            (Ok(vec![Some(image)]), Outcome::Exact(true)),
            (Err(WhatIfImageSpecError::Unavailable(absent)), Outcome::Unresolved(absent)),
            (Err(WhatIfImageSpecError::Refused(invalid)), Outcome::Exact(false)),
            (Ok(vec![None]), Outcome::Unresolved("compute_specialization_resource_spec_unproved")),
        ];
        for (seq, (images, expected)) in cases.into_iter().enumerate() {
            let at = At { seq: seq as u64, ..at };
            compute_lowering(&mut scope, at, compute::content_hash(&words), &words, &code, Ok(regs), Some(&plan), false, true, |p, users| {
                assert!(std::ptr::eq(p, &plan));
                assert_eq!(users, 8);
                images
            });
            assert_eq!(scope.shader_test_rows(at, Check::Translation).next().unwrap().1, expected);
        }
    }

    #[test]
    fn compute_emission_checks_the_builder_when_specialization_is_known() {
        use super::super::{Frame, Summary};
        let _device = offer_modes::test_scope::without_device();
        let at = At { queue: 0, submit: 1, packet: 0x1000, seq: 0 };
        let words = [0xbe80_03aa, 0xbf81_0000];
        let code = rdna::decode_native_program(&words).unwrap();
        let regs = ComputeRegs { rsrc1: 0, rsrc2: 2, num_thread: [32, 1, 1] };
        let plan = analysis::analyze_native(&code, 1, 0, &regs.seeds());
        let mut scope = Scope::default();
        observe_emission(&mut scope, at, &words, &code, Some(&plan), Some(&regs), true, false, &[]);
        observe_emission(&mut scope, At { seq: 1, ..at }, &words, &code, Some(&plan), Some(&regs), false, false, &[]);
        scope.canonical(&Frame::new(0));
        let mut text = String::new();
        scope.report(0, &mut text, &mut Summary::default());
        let fixed = super::super::wiftrans_rdna::check_templates(&text, "site.5b6bf41f51eb.1");
        assert!(fixed.iter().any(|&(part, outcome)| part == COMPUTE && outcome.contains("outcome=PASS") && outcome.contains("compute store selects the fixed form")), "{fixed:?}");
        assert!(fixed.iter().any(|&(part, outcome)| part == COMPUTE && outcome.contains("stage_or_binding_specialization_unproved")), "{fixed:?}");
    }

    #[test]
    fn compute_emission_uses_captured_types_and_evaluates_the_missing_descriptor_partition() {
        use super::super::{Frame, Summary};
        let _device = offer_modes::test_scope::without_device();
        let at = At { queue: 0, submit: 1, packet: 0x1000, seq: 0 };
        let opcode = |table: rdna::tables::Table, op: &str| {
            table.iter().find(|(_, name)| name.split('/').next() == Some(op)).unwrap().0 as u32
        };
        let words = [
            0xf000_0108 | opcode(rdna::tables::MIMG, "image_load") << 18,
            0,
            0xe000_2000 | opcode(rdna::tables::MUBUF, "buffer_load_format_x") << 18,
            0x8002_0400,
            0xbf81_0000,
        ];
        let code = rdna::decode_native_program(&words).unwrap();
        let regs = ComputeRegs { rsrc1: 0, rsrc2: 24, num_thread: [32, 1, 1] };
        let plan = analysis::analyze_native(&code, regs.user_sgprs() as u16, 0, &regs.seeds());
        assert!(plan.errors.is_empty(), "{:?}", plan.errors);
        assert_eq!(plan.resources.len(), 2);
        assert_eq!(plan.resources[0].kind, analysis::ResKind::Image);
        assert!(plan.resources[1].formatted);
        let image = ResSpec::Image { dim: translate::ImageDim::D2, class: translate::NumClass::Uint, depth: false };
        let buffer = ResSpec::Buffer { format: translate::FORMAT_NATIVE, dst_sel: 0 };
        let mut scope = Scope::default();
        for (seq, image) in [
            ReplayResourceSpec::Known(image),
            ReplayResourceSpec::Missing("saved_tsharp_unavailable"),
            ReplayResourceSpec::Refused("image_type_unknown"),
        ].into_iter().enumerate() {
            observe_emission(&mut scope, At { seq: seq as u64, ..at }, &words, &code, Some(&plan), Some(&regs), true, false,
                &[image, ReplayResourceSpec::Known(buffer)]);
        }
        scope.canonical(&Frame::new(0));
        let mut report = String::new();
        scope.report(0, &mut report, &mut Summary::default());
        let checks = super::super::wiftrans_rdna::check_templates;
        for id in ["site.163f7da8ba85.1", "site.6655f9bcd4ff.1"] {
            let rows = checks(&report, id);
            assert!(rows.iter().any(|&(part, row)| part == COMPUTE && row.contains(&format!("branch={id}:pass"))), "{rows:?}");
        }
        let rows = checks(&report, "shader.translation.output");
        let summaries: Vec<_> = rows.iter().filter(|(_, row)| row.contains("domain=compute_descriptor_specializations")).collect();
        assert!(!summaries.is_empty(), "{report}");
        for (_, summary) in summaries {
            assert!(summary.contains("coverage=covering_partition") && summary.contains(DESCRIPTOR_PARTITION), "{summary}");
            let count = |name| summary.split_whitespace().find_map(|item| item.strip_prefix(name))
                .and_then(|n| n.parse::<u128>().ok()).unwrap();
            assert_eq!(count("pass=") + count("fail="), 27);
        }
        assert!(report.contains("saved_tsharp_unavailable"), "{report}");
        assert!(report.contains("image_type_unknown"), "{report}");

        let mut table_plan = plan.clone();
        table_plan.resources[0].kind = analysis::ResKind::ImageTable;
        assert_eq!(resource_class_count(&code, &table_plan, ReplayResourceSpec::EmptyTable), 1);
        assert_eq!(resource_class_count(&code, &table_plan, ReplayResourceSpec::Missing("table_not_captured")), 28);
        let known = [0x1000, 56 << 20, 0, 9 << 28, 0, 0, 0, 0].map(Ok);
        let mut partial = known;
        partial[4] = Err("saved_tsharp_word_unavailable");
        // Missing DEPTH cannot affect the known 2D entry or admit a null table.
        assert_eq!(resource_class_count(&code, &table_plan, ReplayResourceSpec::Captured(vec![[Err("table_entry_unread"); 8], known])), 27);
        assert_eq!(resource_class_count(&code, &table_plan, ReplayResourceSpec::Captured(vec![partial])), 1);
        table_plan.resources[0].written = true;
        assert_eq!(resource_class_count(&code, &table_plan, ReplayResourceSpec::Missing("table_not_captured")), 28);

        fn resource_class_count(code: &[Inst], plan: &Plan, table: ReplayResourceSpec) -> usize {
            let at = At { queue: 0, submit: 0, seq: 0, packet: 0 };
            let buffer = ResSpec::Buffer { format: translate::FORMAT_NATIVE, dst_sel: 0 };
            replay_specialization(&mut Scope::default(), at, code, plan, &[table, ReplayResourceSpec::Known(buffer)])
                .unwrap()[0].len()
        }
    }

    #[test]
    fn descriptor_partition_report_labels_use_the_whole_domain() {
        for (passed, failed, label) in [
            (27, 0, "PASSES-FOR-ALL"), (0, 27, "FAILS-FOR-ALL"), (1, 26, "DEPENDS"),
        ] {
            let text = super::super::template_for(Outcome::DescriptorClasses { passed, failed }, DESCRIPTOR_PARTITION);
            assert!(text.contains(&format!("outcome={label} ")), "{text}");
        }
    }

    #[test]
    fn descriptor_partition_covers_every_concrete_compute_tsharp_class() {
        let classes = descriptor_row(false, &[Err("saved_tsharp_unavailable"); 8]).admitted;
        assert_eq!(classes.len(), 27);
        for (ty, layers) in (0..16).flat_map(|ty| [6, 7].map(|layers| (ty, layers))) {
            for format in 0..512 {
                let words = [0x1000, format << 20, 0, ty << 28, layers - 1, 0, 0, 0];
                if let Ok(actual) = compute::image_spec(&Tsharp::decode(&words)) {
                    assert_eq!(classes.iter().filter(|&&class| class == actual).count(), 1,
                        "TYPE={ty}, FORMAT={format}, layers={layers}");
                }
            }
        }
    }

    #[test]
    fn stored_compute_lod_uses_both_header_and_resources() {
        use compute::refusal::*;
        use crate::gpu::native_frame::issue::seam::{GraphicsKey, GraphicsProgram};
        use crate::gpu::native_pass::direct::store::compute::{ComputeCapture, ComputeIndex, ComputeProgram, lower_offered};
        use translate::{ImageDim, NumClass, ResSpec, lodfeed::LodOffer};
        use translate::what_if::{Verdict, pops_checks::LOD_OFFSET};

        struct Store(ComputeIndex);
        impl compute::ComputeStore for Store {
            fn compute(&self, _: &ComputeId) -> Result<compute::CsProgram, &'static str> {
                panic!("the replay check does not need a shader object");
            }
        }
        impl ShaderStore for Store {
            fn graphics(&self, _: &GraphicsKey) -> Result<std::sync::Arc<GraphicsProgram>, &'static str> {
                panic!("compute has no graphics key");
            }
            fn what_if_compute_spec(
                &self, id: &ComputeId, header: &DispatchHeader, rsrc1: u32, resources: Option<&WhatIfComputeResources>,
            ) -> Result<&str, &'static str> {
                let facts = self.0.facts_for_dispatch(id, header, rsrc1, resources)?;
                Ok(&facts.spec)
            }
        }

        let _modes = offer_modes::test_scope::without_device();
        let op = |table: rdna::tables::Table, name| {
            let entry = table.iter().find(|(_, n)| n.split('/').next() == Some(name)).unwrap();
            u32::from(entry.0)
        };
        let words = [
            0xf40c_0200, 2 << 25, 0xbf8c_c07f, // s_load_dwordx8 s[8:15], s[0:1], s2
            0xf000_0f08 | op(rdna::tables::MIMG, "image_load") << 18, 4 << 8 | 2 << 16,
            0xe000_2000 | op(rdna::tables::MUBUF, "buffer_store_dwordx4") << 18, 4 << 8 | 1 << 16 | 0x80 << 24,
            0xbf81_0000,
        ];
        let hash = compute::content_hash(&words);
        let headers = [
            DispatchHeader { rsrc2: 8 << 1, local: [64, 1, 1] },
            DispatchHeader { rsrc2: 8 << 1, local: [32, 2, 1] },
            DispatchHeader { rsrc2: 9 << 1, local: [64, 1, 1] },
        ];
        let resources = |class| [
            ResSpec::Global,
            ResSpec::Image { dim: ImageDim::D2, class, depth: false },
            ResSpec::Buffer { format: 0, dst_sel: 0 },
        ];
        let regs_for = |header: DispatchHeader, rsrc1| {
            let mut regs = Regs::unwritten();
            assert!(regs.set(Space::Sh, compute::REG_RSRC1, rsrc1));
            assert!(regs.set(Space::Sh, compute::REG_RSRC2, header.rsrc2));
            for (i, count) in header.local.into_iter().enumerate() {
                assert!(regs.set(Space::Sh, compute::REG_NUM_THREAD_X + i as u32, count));
            }
            regs
        };
        let specs_for = |class, needs_addresses| WhatIfComputeResources {
            specs: resources(class).map(Some).into(),
            needs_addresses,
            ..Default::default()
        };
        let regs = regs_for(headers[0], 0);
        let at = At { queue: 0, submit: 0, packet: 0, seq: 0 };
        let offset = Check::Rdna(LOD_OFFSET);
        const ABSENT: &str = "compute_store_specialization_record_absent";
        for wave64 in [false, true] {
            let id = ComputeId { cs: std::num::NonZeroU64::new(hash).unwrap(), spec: ComputeSpec { wave64 } };
            let mut store = Store(ComputeIndex::new());
            assert!(matches!(
                stored_compute_spec(&store, &id, &regs, || unreachable!()),
                Err(StoredSpecError::Absent(ABSENT))
            ));
            let mut missing = Scope::default();
            observe_stored_lod(&mut missing, at, hash, &words, stored_compute_spec(&store, &id, &regs, || unreachable!()));
            assert!(matches!(missing.shader_test_rows(at, offset).next(), Some((COMPUTE, Outcome::Unresolved(ABSENT), _))));
            for enabled in [true, false] {
                let offer = LodOffer {
                    subgroup_ops: enabled, subgroup_stages: [enabled; 3],
                    stores: [enabled; 3], addresses: enabled,
                };
                store.0 = ComputeIndex::new();
                let classes = [NumClass::Float, NumClass::Uint];
                let mut expected = Vec::new();
                for header in headers {
                    let capture = ComputeCapture::from_dispatch_registers(&words, 0, header.rsrc2, header.local).unwrap();
                    for class in classes {
                        let lowered = lower_offered(&capture, wave64, Some(&resources(class)), true, false, true, &offer).unwrap();
                        store.0.insert(&lowered.program, &lowered.resources).unwrap();
                        expected.push((header, 0, class, lowered));
                    }
                }
                // Same content, RSRC2, local size and descriptors as the first record.
                // The VGPRS difference alone must select another stored translation.
                let header = headers[0];
                let capture = ComputeCapture::from_dispatch_registers(&words, 2, header.rsrc2, header.local).unwrap();
                let variant = lower_offered(&capture, wave64, Some(&resources(NumClass::Float)), true, false, true, &offer).unwrap();
                store.0.insert(&variant.program, &variant.resources).unwrap();
                assert_ne!(variant.program.id(), expected[0].3.program.id());
                expected.push((header, 2, NumClass::Float, variant));

                // PRIORITY does not affect lowering. Two records can carry the same
                // translation with different raw headers; retain both record IDs.
                let priority = 1 << 10;
                let capture = ComputeCapture::from_dispatch_registers(&words, priority, header.rsrc2, header.local).unwrap();
                let equivalent = lower_offered(&capture, wave64, Some(&resources(NumClass::Float)), true, false, true, &offer).unwrap();
                assert_ne!(equivalent.program.id(), expected[0].3.program.id());
                assert_eq!(equivalent.spirv, expected[0].3.spirv);
                store.0.insert(&equivalent.program, &equivalent.resources).unwrap();
                // The old lookup stopped at the second error, before it read
                // any resource facts for an id with more than one header.
                assert_eq!(store.0.facts(&id).err(), Some(STORE_HEADER_AMBIGUOUS));
                assert_eq!(store.0.facts_by_header(&id, &headers[0]).err(), Some(STORE_SPEC_AMBIGUOUS));
                for missing in [compute::REG_RSRC1, compute::REG_RSRC2, compute::REG_NUM_THREAD_X, compute::REG_NUM_THREAD_X + 1, compute::REG_NUM_THREAD_X + 2] {
                    let mut unproved = regs_for(headers[0], 0);
                    unproved.unprove_range(Space::Sh, missing, 1);
                    assert_eq!(stored_compute_spec(&store, &id, &unproved, || unreachable!()).err(),
                        Some(StoredSpecError::Absent("compute_store_header_registers_unproved")));
                }
                let wrong_header = regs_for(DispatchHeader { local: [1, 1, 64], ..headers[0] }, 0);
                assert_eq!(stored_compute_spec(&store, &id, &wrong_header, || unreachable!()).err(),
                    Some(StoredSpecError::Refused(STORE_HEADER_UNMATCHED)));
                for rsrc1 in [1, 1 << 12, 1 << 21, 1 << 23, 1 << 26] {
                    let wrong_rsrc1 = regs_for(headers[0], rsrc1);
                    assert_eq!(stored_compute_spec(&store, &id, &wrong_rsrc1, || unreachable!()).err(),
                        Some(StoredSpecError::Refused(STORE_HEADER_UNMATCHED)));
                }
                let partial = regs_for(DispatchHeader { local: [1 << 16 | 64, 1, 1], ..headers[0] }, 0);
                assert_eq!(stored_compute_spec(&store, &id, &partial, || unreachable!()).err(),
                    Some(StoredSpecError::Refused(PARTIAL_GROUP)));
                assert_eq!(stored_compute_spec(&store, &id, &regs, || Ok(specs_for(NumClass::Sint, false))).err(),
                    Some(StoredSpecError::Refused(STORE_SPEC_UNMATCHED)));
                let unknown = || {
                    let mut facts = specs_for(NumClass::Float, false);
                    facts.specs[1] = None;
                    Ok(facts)
                };
                assert_eq!(stored_compute_spec(&store, &id, &regs, unknown).err(),
                    Some(StoredSpecError::Absent(STORE_RESOURCE_INPUTS_UNPROVED)));
                let mut missing_resource = Scope::default();
                observe_stored_lod(&mut missing_resource, at, hash, &words, stored_compute_spec(&store, &id, &regs, unknown));
                assert!(matches!(missing_resource.shader_test_rows(at, offset).next(),
                    Some((COMPUTE, Outcome::Unresolved(STORE_RESOURCE_INPUTS_UNPROVED), _))));

                for (header, rsrc1, class, lowered) in expected {
                    let regs = regs_for(header, rsrc1);
                    let record_id = lowered.program.id();
                    let encoded = lowered.program.encode().unwrap();
                    let spec = stored_compute_spec(&store, &id, &regs, || Ok(specs_for(class, false))).unwrap();
                    let other_priority = regs_for(header, rsrc1 | priority);
                    assert_eq!(stored_compute_spec(&store, &id, &other_priority, || Ok(specs_for(class, false))).unwrap(), spec);
                    let facts = store.0.facts_for_dispatch(&id, &header, rsrc1, Some(&specs_for(class, false))).unwrap();
                    assert_eq!(facts.program_id, record_id);
                    assert_eq!(ComputeProgram::decode(&encoded).unwrap(), lowered.program);
                    assert_eq!(lowered.program.encode().unwrap(), encoded);
                    assert_eq!(spec.cs_rsrc2, header.rsrc2);
                    assert_eq!(spec.cs_local_size, header.local);
                    assert_eq!(spec.vgprs, Some(rdna::vgprs::Allocation::of_field(rsrc1, wave64)));
                    assert_eq!(spec.resources, resources(class));
                    assert_eq!(stored_compute_spec(&store, &id, &regs, || Ok(specs_for(class, true))).unwrap(), spec);
                    assert_eq!(spec.lod_stats, enabled);
                    assert!(spec.bindless && spec.addresses);
                    let normal = crate::gpu::shaders::translate_native_code_unkept(&words, hash, spec.clone()).unwrap();
                    assert_eq!(crate::gpu::spirv_code::module_code_for_objects(&normal.out.spirv).as_ref(), lowered.spirv.as_slice());
                    let mut visits = Vec::new();
                    let replay = crate::gpu::shaders::observe_native_code_unkept(&words, hash, spec.clone(), |row| {
                        if row.site == LOD_OFFSET {
                            visits.push(row);
                        }
                    }).unwrap();
                    assert_eq!(normal.out.spirv, replay.out.spirv);
                    assert_eq!(visits.len(), usize::from(enabled));
                    if let Some(row) = visits.first() {
                        assert_eq!(row.operand, Some(12u64 << 32));
                        let Verdict::Native(native) = row.verdict else { panic!("{row:?}") };
                        assert_eq!(native.branch_id(), Some(LOD_OFFSET.id));
                        assert!(native.passed() && native.uniform_domain());
                    }
                    let mut scope = Scope::default();
                    observe_stored_lod(&mut scope, at, hash, &words, Ok(spec));
                    let rows: Vec<_> = scope.shader_test_rows(at, offset).collect();
                    assert_eq!(rows.len(), 1);
                    if enabled {
                        assert!(matches!(rows[0], (COMPUTE, Outcome::RdnaNative(check), _)
                            if check.branch_id() == Some(LOD_OFFSET.id) && check.passed() && check.uniform_domain()));
                        assert!(matches!(scope.shader_test_rows(at, Check::Translation).next(),
                            Some((COMPUTE, Outcome::Exact(true), _))));
                    } else {
                        assert!(matches!(rows[0], (COMPUTE, Outcome::NotApplicable("stored_compute_lod_disabled"), _)));
                    }
                }

                let header = headers[0];
                let capture = ComputeCapture::from_dispatch_registers(&words, 0, header.rsrc2, header.local).unwrap();
                let generic = lower_offered(&capture, wave64, Some(&resources(NumClass::Any)), true, false, true, &offer).unwrap();
                store.0.insert(&generic.program, &generic.resources).unwrap();
                let select = |class| stored_compute_spec(&store, &id, &regs, || Ok(specs_for(class, false))).unwrap();
                assert_eq!(select(NumClass::Float).resources, resources(NumClass::Float));
                let selected_generic = select(NumClass::Sint);
                assert_eq!(selected_generic.resources, resources(NumClass::Any));
                let hidden_vsharp = || {
                    let mut facts = specs_for(NumClass::Float, true);
                    facts.specs[2] = None;
                    Ok(facts)
                };
                assert_eq!(stored_compute_spec(&store, &id, &regs, hidden_vsharp).unwrap(), select(NumClass::Float));

                let mut single = Store(ComputeIndex::new());
                single.0.insert(&generic.program, &generic.resources).unwrap();
                assert_eq!(stored_compute_spec(&single, &id, &regs, unknown).unwrap(), selected_generic);
                let mut collision = generic.program;
                collision.from_registers = !collision.from_registers;
                single.0.insert(&collision, &generic.resources).unwrap();
                assert_eq!(stored_compute_spec(&single, &id, &regs, || Ok(specs_for(NumClass::Any, false))).err(),
                    Some(StoredSpecError::Refused(STORE_SPEC_AMBIGUOUS)));
            }
        }
    }

    #[test]
    fn descriptor_partition_varies_each_missing_word_without_replacing_the_other_seven() {
        let words = [0x1000, (57 << 20) | 0x800, 0x1234, (11 << 28) | 0xfac, 6, 10, 20, 30];
        let exact = compute::image_spec(&Tsharp::decode(&words)).unwrap();
        assert_eq!(captured_domain(false, &[words.map(Ok)]).2, [exact]);
        for missing in 0..8 {
            let mut partial = words.map(Ok);
            partial[missing] = Err("saved_tsharp_word_unavailable");
            let expected = match missing {
                1 => (0..512).map(|format| format << 20).collect::<Vec<_>>(),
                3 => (0..16).map(|ty| ty << 28).collect(),
                4 => (0..8192).collect(),
                _ => vec![0, u32::MAX],
            };
            let mut specs = Vec::new();
            for value in expected {
                let mut completion = words;
                completion[missing] = value;
                if let Ok(spec) = compute::image_spec(&Tsharp::decode(&completion)) {
                    add_class(&mut specs, spec);
                }
            }
            let (outcome, _, domain, empty) = captured_domain(false, &[partial]);
            assert_eq!(outcome, Outcome::Unresolved("saved_tsharp_word_unavailable"));
            assert!(!empty);
            assert_eq!(domain.len(), specs.len(), "missing dword {missing}");
            assert!(specs.iter().all(|spec| domain.contains(spec)), "missing dword {missing}");
        }
        let mut invalid = words.map(Ok);
        invalid[1] = Err("saved_tsharp_word_unavailable");
        invalid[3] = Ok(7 << 28);
        let (outcome, reason, domain, _) = captured_domain(false, &[invalid]);
        assert_eq!(outcome, Outcome::Exact(false));
        assert_eq!(reason, compute::refusal::IMAGE_TYPE_UNKNOWN);
        assert!(domain.is_empty());
    }

    #[test]
    fn descriptor_partition_keeps_later_captured_table_entries_and_excludes_empty() {
        let _device = offer_modes::test_scope::without_device();
        let image = [0x1000, 56 << 20, 0, 9 << 28, 0, 0, 0, 0];
        let following = [0x1000, 56 << 20, 0, 10 << 28, 0, 0, 0, 0];
        let first = compute::replay_table_entry(image).unwrap().unwrap();
        let later = compute::replay_table_entry(following).unwrap().unwrap();
        let absent = [Ok(0); 8];
        let image = image.map(Ok);
        let following = following.map(Ok);
        let mut partial = image;
        partial[0] = Err("saved_tsharp_word_unavailable");
        let check = |rows: &[CapturedImageWords], want: &[ResSpec], empty| {
            let (_, _, domain, can_be_empty) = captured_domain(true, rows);
            assert_eq!(domain, want);
            assert_eq!(can_be_empty, empty);
        };
        check(&[absent, image, following], &[first], false);
        check(&[absent, partial, following], &[first, later], false);
        check(&[following, partial], &[later], false);
        check(&[absent, partial], &[first], true);
        check(&[absent], &[], true);
        // BASE shares word 1 with FORMAT. A captured upper base part
        // rules out zero even when word 0 is unavailable.
        partial[1] = Ok((56 << 20) | 1);
        check(&[partial, following], &[first], false);
        // A proved zero base in both words rules out every completion.
        partial[0] = Ok(0);
        partial[1] = Ok(56 << 20);
        partial[3] = Err("saved_tsharp_word_unavailable");
        check(&[partial, following], &[later], false);
    }

    fn indirect() -> Indirect {
        Indirect {
            values: [None, Some(1), Some(1)],
            partial: [(0, 0), (u32::MAX, 1), (u32::MAX, 1)],
            local: [Some(1); 3],
            max_groups: [1; 3],
            start: [Some(0); 3],
            threads: false,
            epoch: 1,
        }
    }

    #[test]
    fn dispatch_probe_partitions_thread_counts_before_enforcing_invocation_budget() {
        for local in 1..=8 {
            for mask in [0, 1, 3, 7, 0x8000_0000] {
                let args = Indirect {
                    threads: true,
                    local: [Some(local), Some(1), Some(1)],
                    max_groups: [64, 1, 1],
                    partial: [(mask, mask), (u32::MAX, 1), (u32::MAX, 1)],
                    ..indirect()
                };
                let candidates: Vec<_> = (1u32..=64)
                    .filter(|word| word & mask == mask)
                    .map(|word| word.div_ceil(local))
                    .filter(|groups| groups * local <= MAX_GROUP_INVOCATIONS)
                    .collect();
                if let (Some(&min), Some(&max)) = (candidates.first(), candidates.last()) {
                    let expected = if min == max { vec![[min, 1, 1]] } else { vec![[min, 1, 1], [max, 1, 1]] };
                    assert_eq!(scenarios(&args), Ok(expected));
                } else {
                    assert_eq!(scenarios(&args), Err("probe_nonzero_groups_outside_envelope"));
                }
            }
        }
    }

    #[test]
    fn probe_rejects_known_conflicting_bits_unknown_launch_and_each_tight_device_limit() {
        assert_eq!(scenarios(&indirect()), Ok(vec![[1; 3]]));
        assert_eq!(
            scenarios(&Indirect {
                partial: [(0x80, 0x80), (u32::MAX, 1), (u32::MAX, 1)],
                ..indirect()
            }),
            Err("probe_nonzero_groups_outside_envelope")
        );
        assert_eq!(
            scenarios(&Indirect {
                start: [None, Some(0), Some(0)],
                ..indirect()
            }),
            Err("probe_indirect_start_requires_zero_class")
        );
        assert_eq!(
            scenarios(&Indirect {
                max_groups: [1, 0, 1],
                ..indirect()
            }),
            Err("probe_nonzero_groups_outside_envelope")
        );
        assert_eq!(
            scenarios(&Indirect {
                partial: [(2, 2), (u32::MAX, 1), (u32::MAX, 1)],
                max_groups: [7, 1, 1],
                ..indirect()
            }),
            Ok(vec![[2, 1, 1], [7, 1, 1]])
        );
        assert_eq!(
            scenarios(&Indirect {
                values: [None, Some(8), Some(9)],
                partial: [(0, 0), (u32::MAX, 8), (u32::MAX, 9)],
                max_groups: [64, 64, 64],
                ..indirect()
            }),
            Err("probe_invocation_budget")
        );

        let good = vk::PhysicalDeviceLimits {
            max_compute_work_group_size: [1; 3],
            max_compute_work_group_count: [3, 1, 1],
            max_compute_work_group_invocations: 1,
            max_bound_descriptor_sets: 1,
            max_per_stage_resources: 2,
            max_per_stage_descriptor_uniform_buffers: 1,
            max_per_stage_descriptor_storage_buffers: 1,
            max_descriptor_set_uniform_buffers: 1,
            max_descriptor_set_storage_buffers: 1,
            max_uniform_buffer_range: 256,
            max_storage_buffer_range: result_bytes(RESULT_SLOTS) as u32,
            max_framebuffer_width: 1,
            max_framebuffer_height: 1,
            max_framebuffer_layers: 1,
            max_viewports: 1,
            max_viewport_dimensions: [1; 2],
            framebuffer_no_attachments_sample_counts: vk::SampleCountFlags::TYPE_1,
            ..Default::default()
        };
        let bytes = result_bytes(RESULT_SLOTS);
        let fits = |limits: &_, groups| {
            offer_fits(limits, Stage::Compute, groups, Draw::SINGLE, 256, 1, bytes)
        };
        assert!(fits(&good, [3, 1, 1]));
        assert!(!fits(&good, [4, 1, 1]));
        assert!(!fits(
            &vk::PhysicalDeviceLimits {
                max_storage_buffer_range: bytes as u32 - 1,
                ..good
            },
            [1; 3]
        ));
        assert!(!fits(
            &vk::PhysicalDeviceLimits {
                max_compute_work_group_invocations: 0,
                ..good
            },
            [1; 3]
        ));
        assert!(!fits(
            &vk::PhysicalDeviceLimits {
                max_per_stage_resources: 1,
                ..good
            },
            [1; 3]
        ));
        assert!(offer_fits(
            &good,
            Stage::Fragment,
            [1; 3],
            Draw::SINGLE,
            256,
            1,
            bytes
        ));
        assert!(!offer_fits(
            &vk::PhysicalDeviceLimits {
                framebuffer_no_attachments_sample_counts: vk::SampleCountFlags::TYPE_2,
                ..good
            },
            Stage::Fragment,
            [1; 3],
            Draw::SINGLE,
            256,
            1,
            bytes
        ));
    }

    #[test]
    fn dispatch_memory_capture_preserves_rsrc2_without_a_complete_specialization() {
        let mut regs = Regs::unwritten();
        let packet = |initiator| DispatchPacket {
            groups: Some([1; 3]), indirect: None, initiator, predicated: false,
        };
        let missing = compute_memory_inputs(&regs, &packet(0), None);
        assert_eq!(missing, ComputeMemoryInputs {
            rsrc2: None, num_thread: [None; 3], partial_tg_en: false, thread_launch: None, wave64: true,
        });
        regs.set(Space::Sh, compute::REG_RSRC2, (1 << 10) | (511 << 15));
        regs.set(Space::Sh, compute::REG_NUM_THREAD_X, 0x1234_0040);
        let partial = compute_memory_inputs(&regs, &packet(compute::INITIATOR_W32), None);
        assert_eq!(partial, ComputeMemoryInputs {
            rsrc2: Some((1 << 10) | (511 << 15)), num_thread: [Some(0x1234_0040), None, None],
            partial_tg_en: false, thread_launch: None, wave64: false,
        });
        regs.set(Space::Sh, compute::REG_NUM_THREAD_X + 1, 1);
        regs.set(Space::Sh, compute::REG_NUM_THREAD_X + 2, 1);
        assert_eq!(compute_memory_inputs(&regs, &packet(0), None).num_thread, [Some(0x1234_0040), Some(1), Some(1)]);
        assert!(!regs.proven(Space::Sh, compute::REG_RSRC1));

        // Captured and missing facts come through the same production bridge.
        let ds_read = rdna::tables::DS.iter().find(|(_, name)| *name == "ds_read_b32").unwrap().0;
        let words = [0xd800_0000 | u32::from(ds_read) << 18, 0, 0xbf81_0000];
        let code = rdna::decode_native_program(&words).unwrap();
        let report = |inputs: ComputeMemoryInputs| {
            let at = At { queue: 0, submit: 1, seq: 2, packet: 0x1000 };
            let mut scope = Scope::default();
            super::super::wiftrans_rdna::lds_size(&mut scope, at, COMPUTE, inputs.rsrc2);
            super::super::wiftrans_rdna::compute_memory_checks(&mut scope, at, COMPUTE, &words, &code, None, inputs);
            let mut text = String::new();
            scope.canonical(&super::super::Frame::new(0));
            scope.report(0, &mut text, &mut super::super::Summary::default());
            text
        };
        let exact = report(compute_memory_inputs(&regs, &packet(0), None));
        for expected in [
            "mode=EXACT outcome=PASS reason=tg_size_subgroup_waves",
            "mode=EXACT outcome=PASS reason=tg_size_waves_over_field",
            "mode=EXACT outcome=PASS reason=ds_lds_unemitted",
            "mode=EXACT outcome=FAIL reason=lds_size_over_limit",
        ] {
            assert!(exact.contains(expected), "missing {expected}: {exact}");
        }
        assert!(!exact.contains("domain=\"COMPUTE_PGM_RSRC2.LDS_SIZE"), "{exact}");
        let missing = report(missing);
        assert!(missing.contains("domain=\"COMPUTE_PGM_RSRC2.TG_SIZE_EN\""), "{missing}");
        assert!(missing.contains("domain=\"COMPUTE_PGM_RSRC2.LDS_SIZE"), "{missing}");
    }

    #[test]
    fn saved_partial_dispatch_reaches_the_subgroup_decision_with_all_three_counts() {
        let cmp = rdna::tables::VOPC.iter().find(|(_, name)| *name == "v_cmp_lt_f32").unwrap().0;
        let words = [0x7c00_0000 | u32::from(cmp) << 17 | 1 << 9 | 256, 0x7e00_026a, 0xbf81_0000];
        let code = rdna::decode_native_program(&words).unwrap();
        let render = |regs: &Regs, packet: &DispatchPacket, args: Option<&Indirect>| {
            let at = At { queue: 0, submit: 1, seq: 2, packet: 0x1000 };
            let mut scope = Scope::default();
            let inputs = compute_memory_inputs(regs, packet, args);
            super::super::wiftrans_rdna::compute_memory_checks(&mut scope, at, COMPUTE, &words, &code, None, inputs);
            let mut text = String::new();
            scope.canonical(&super::super::Frame::new(0));
            scope.report(0, &mut text, &mut super::super::Summary::default());
            text
        };
        for (width, flag) in [(32, compute::INITIATOR_W32), (64, 0)] {
            let direct = |groups, flags| DispatchPacket {
                groups: Some(groups),
                indirect: None,
                initiator: compute::INITIATOR_COMPUTE_SHADER_EN | flag | flags,
                predicated: false,
            };
            let mut regs = Regs::unwritten();
            regs.set(Space::Sh, compute::REG_RSRC2, 1 << 10);
            let partial_flags = compute::INITIATOR_PARTIAL_TG_EN;
            let missing = render(&regs, &direct([2; 3], partial_flags), None);
            assert!(missing.contains("mode=OVER-VALUES outcome=DEPENDS domain=COMPUTE_NUM_THREAD_X/Y/Z.NUM_THREAD_PARTIAL"), "{missing}");
            assert!(missing.contains("outcome=FAIL branch=compute.subgroup.last_group.incomplete counts=[1, 1, 1]"), "{missing}");
            assert!(missing.contains(&format!("outcome=PASS branch=compute.subgroup.last_group.full counts=[{width}, 1, 1]")), "{missing}");

            // Real edge along Y and Z. The X dimension fills a subgroup per
            // row even though the edge contains fewer rows than the regular group.
            let full = [width, 3, 4];
            let tail = [width, 2, 1];
            for (axis, (full, partial)) in full.into_iter().zip(tail).enumerate() {
                regs.set(Space::Sh, compute::REG_NUM_THREAD_X + axis as u32, full | partial << 16);
            }
            let regular = render(&regs, &direct([2; 3], 0), None);
            assert!(!regular.contains("predicate=compute.subgroup.last_group"), "{regular}");
            let aligned = render(&regs, &direct([2; 3], partial_flags), None);
            assert!(aligned.contains(&format!(
                "mode=EXACT outcome=PASS branch=compute.subgroup.last_group.full counts={tail:?} threads={} wave_width={width} waves=2",
                width * 2,
            )), "{aligned}");

            for (axis, partial) in [width - 1, 1, 1].into_iter().enumerate() {
                regs.set(Space::Sh, compute::REG_NUM_THREAD_X + axis as u32, full[axis] | partial << 16);
            }
            let short = render(&regs, &direct([2; 3], partial_flags), None);
            assert!(short.contains(&format!(
                "mode=EXACT outcome=FAIL branch=compute.subgroup.last_group.incomplete counts=[{}, 1, 1] threads={} wave_width={width} waves=1",
                width - 1, width - 1,
            )), "{short}");
            assert_eq!(regular, render(&regs, &direct([2; 3], 0), None));

            let threads = compute::INITIATOR_USE_THREAD_DIMENSIONS | compute::INITIATOR_FORCE_START_AT_000;
            assert_eq!(regular, render(&regs, &direct([width * 2, 6, 8], threads), None));
            let short_dims = [width * 2 - 1, 4, 5];
            for flags in [threads, threads | partial_flags] {
                let direct_short = direct(short_dims, flags);
                let direct_report = render(&regs, &direct_short, None);
                assert!(direct_report.contains(&format!(
                    "outcome=FAIL branch=compute.subgroup.last_group.incomplete counts=[{}, 1, 1]",
                    width - 1,
                )), "{direct_report}");
                assert!(direct_report.contains("field=saved_thread_dimensions"), "{direct_report}");

                let indirect = DispatchPacket {
                    groups: None,
                    indirect: Some(GuestRange { base: 0x2000, len: 12 }),
                    ..direct_short
                };
                let mut args = Indirect {
                    values: short_dims.map(Some), partial: short_dims.map(|value| (u32::MAX, value)),
                    local: full.map(Some), max_groups: [65535; 3], start: [Some(0); 3], threads: true, epoch: 0,
                };
                assert_eq!(direct_report, render(&regs, &indirect, Some(&args)));
                args.values[1] = None;
                for args in [None, Some(&args)] {
                    let missing = render(&regs, &indirect, args);
                    assert!(missing.contains("mode=REFUSED reason=compute_thread_dimensions_arguments_unproved"), "{missing}");
                    assert!(!missing.contains("branch=compute.subgroup.last_group"), "{missing}");
                }
            }
            let aligned_threads = render(&regs, &direct([width * 2, 5, 5], threads), None);
            assert!(aligned_threads.contains(&format!(
                "outcome=PASS branch=compute.subgroup.last_group.full counts={tail:?}",
            )), "{aligned_threads}");
            for (axis, count) in full.into_iter().enumerate() {
                regs.set(Space::Sh, compute::REG_START_X + axis as u32, count);
            }
            let based = render(&regs, &direct(short_dims, compute::INITIATOR_USE_THREAD_DIMENSIONS), None);
            assert_eq!(based, render(&regs, &direct(short_dims, threads), None));
        }
    }

    fn fixture(words: &[u32], stage: Stage, users: u16, groups: [u32; 3]) -> Option<Job> {
        let code = rdna::decode_native_program(words).unwrap();
        let regs = ComputeRegs {
            rsrc1: 0,
            rsrc2: u32::from(users) << 1,
            num_thread: [1; 3],
        };
        let plan = analysis::analyze_native(&code, users, 0, &regs.seeds());
        let resources = plan
            .resources
            .iter()
            .map(|_| ResSpec::Buffer {
                format: 0,
                dst_sel: 0xfac,
            })
            .collect();
        let mut spec = native_spec(&regs, false, resources);
        spec.stage = stage;
        let probe = envelope(&code, &spec, &plan).ok()?;
        Some(Job {
            code,
            words: words.to_vec(),
            plan,
            spec,
            user: [0; 32],
            probe,
            groups,
            draw: Draw::SINGLE,
            missing_users: 0,
            graphics: None,
        })
    }

    // AMD RDNA2 ISA SOP1: S_MOV_B32 s0, inline constant 42; S_ENDPGM.
    const MOVE: [u32; 2] = [0xbe80_03aa, 0xbf81_0000];
    // SOPP S_BRANCH jumps over the S_MOV_B32 to S_ENDPGM.
    const SKIP_MOVE: [u32; 3] = [0xbf82_0001, MOVE[0], MOVE[1]];

    // AMD RDNA2 ISA SOP2, SOPC and SOPP: initialize the counter; skip
    // an alternate add; add 1 until 5; copy to s1; end.
    const LOOP: [u32; 8] = [
        0xbe80_0380,
        0x8000_8100,
        0xbf0a_8500,
        0xbf85_fffd,
        0xbf82_0001,
        0x8000_8100,
        0xbe81_0300,
        0xbf81_0000,
    ];
    // AMD RDNA2 ISA MUBUF: load v0 from user s[0:3], immediate byte
    // offset 12, no vector address, SOFFSET inline zero.
    const LOAD: [u32; 3] = [0xe030_000c, 0x8000_0000, 0xbf81_0000];

    #[test]
    fn probe_requires_a_closed_shader_envelope_and_never_runs_an_unfenced_batch() {
        let good = fixture(&MOVE, Stage::Compute, 1, [1; 3]).unwrap();
        assert!(fixture(&MOVE, Stage::Compute, 0, [1; 3]).is_none());
        assert!(fixture(&[0xe000_0000, 0, 0xbf81_0000], Stage::Compute, 1, [1; 3]).is_none());
        assert!(fixture(&LOOP, Stage::Compute, 2, [5, 1, 1]).is_some());
        let mut infinite = LOOP;
        infinite[1] = 0x8000_8000; // add 0 instead of 1
        assert!(fixture(&infinite, Stage::Compute, 2, [1; 3]).is_none());
        let mut enter_mid_loop = LOOP;
        enter_mid_loop[4] = 0xbf82_fffc;
        assert!(fixture(&enter_mid_loop, Stage::Compute, 2, [1; 3]).is_none());
        let mut beyond = LOAD;
        beyond[0] = (beyond[0] & !0xfff) | INPUT_BYTES as u32;
        assert!(fixture(&beyond, Stage::Compute, 4, [1; 3]).is_none());

        let mut queue = Queue::default();
        let mut scope = Scope::default();
        let at = At {
            queue: 0,
            submit: 1,
            seq: 1,
            packet: 4,
        };
        assert!(queue.enqueue(good, at));
        assert_eq!(queue.finish(false, &mut scope).submits, 0);
        assert_eq!(
            scope.shader_test_rows(at, Check::Probe).next().unwrap().1,
            Outcome::Unresolved("probe_canonical_fence_unobserved")
        );
    }

    #[test]
    fn graphics_probe_names_every_resource_kind_outside_its_private_buffer_envelope() {
        let job = fixture(&LOAD, Stage::Fragment, 4, [1; 3]).unwrap();
        let mut plan = job.plan.clone();
        for (kind, reason) in [
            (ResKind::Image, "probe_image_has_no_private_view"),
            (ResKind::ImageTable, "probe_image_table_has_no_private_extent"),
            (ResKind::Sampler, "probe_sampler_has_no_private_pair"),
            (ResKind::Global, "probe_global_address_has_no_private_range"),
        ] {
            plan.resources[0].kind = kind;
            assert_eq!(envelope(&job.code, &job.spec, &plan).err(), Some(reason));
        }
        let mut plan = job.plan.clone();
        plan.resources[0].formatted = true;
        assert_eq!(envelope(&job.code, &job.spec, &plan).err(), Some("probe_formatted_buffer_has_no_private_view"));
        plan.resources[0].formatted = false;
        plan.resources[0].written = true;
        assert_eq!(envelope(&job.code, &job.spec, &plan).err(), Some("probe_buffer_write_or_atomic_has_no_private_backing"));
        plan.resources[0].written = false;
        assert!(envelope(&job.code, &job.spec, &plan).is_ok());
        plan.resources.push(plan.resources[0].clone());
        assert_eq!(envelope(&job.code, &job.spec, &plan).err(), Some("probe_multiple_resources_have_no_private_bindings"));
    }

    #[test]
    fn private_graphics_descriptor_limits_include_texel_buffer_views() {
        let image = |ty| Descriptor::Image(ty, vk::DescriptorImageInfo::default());
        let texel = |ty| Descriptor::Texel(ty, vk::BufferView::null());
        let bindings = [
            (0, image(vk::DescriptorType::SAMPLER)),
            (1, image(vk::DescriptorType::SAMPLED_IMAGE)),
            (2, texel(vk::DescriptorType::UNIFORM_TEXEL_BUFFER)),
            (3, texel(vk::DescriptorType::STORAGE_TEXEL_BUFFER)),
        ];
        let good = vk::PhysicalDeviceLimits {
            max_per_stage_resources: 4,
            max_per_stage_descriptor_samplers: 1,
            max_descriptor_set_samplers: 1,
            max_per_stage_descriptor_sampled_images: 2,
            max_descriptor_set_sampled_images: 2,
            max_per_stage_descriptor_storage_images: 1,
            max_descriptor_set_storage_images: 1,
            ..Default::default()
        };
        assert!(descriptors_fit(&good, &bindings));
        for limits in [
            vk::PhysicalDeviceLimits { max_per_stage_resources: 3, ..good },
            vk::PhysicalDeviceLimits { max_descriptor_set_sampled_images: 1, ..good },
            vk::PhysicalDeviceLimits { max_per_stage_descriptor_storage_images: 0, ..good },
            vk::PhysicalDeviceLimits { max_descriptor_set_samplers: 0, ..good },
        ] {
            assert!(!descriptors_fit(&limits, &bindings));
        }
    }

    #[test]
    fn private_graphics_uses_saved_texels_and_buffer_bytes_and_keeps_stores_private() {
        use crate::gpu::{desc::{Resolved, Tsharp, Vsharp}, native_frame::{
            draw::StageMem,
            images::NativeImages,
            issue::{arena::Written, barrier::VkRecorder, seam::{Arena, BufRef, ImageStore, ImageUses, Io, Recorder, Use, fakes::{HoleList, NoImages}}},
            savefmt::SavedTexels,
        }};
        use std::io::Write;

        const V_BASE: u64 = 0x10000;
        const T_BASE: u64 = 0x20000;
        const BEFORE: [u32; 4] = [0xbf40_0000, 2, 3, 4];
        const STORE: u32 = 0x8134_5678;
        struct Memory {
            held: Option<vk::Buffer>,
            image: SavedTexels,
        }
        impl Arena for Memory {
            fn locate(&self, r: GuestRange) -> Result<BufRef, &'static str> {
                if r.base != V_BASE || r.len != 16 { return Err("fixture_out_of_range"); }
                Ok(BufRef { buffer: self.held.unwrap_or_default(), offset: 0, len: r.len })
            }
            fn read(&self, r: GuestRange, out: &mut [u8]) -> Result<(), &'static str> {
                self.locate(r)?;
                for (out, word) in out.chunks_exact_mut(4).zip(BEFORE) { out.copy_from_slice(&word.to_le_bytes()); }
                Ok(())
            }
            fn save_hole(&self, _: GuestRange) -> Option<&str> { None }
            fn gpu_written(&self, r: GuestRange) -> bool { r.base == V_BASE && self.held.is_some() }
            fn gpu_image(&self, base: u64) -> Option<&SavedTexels> { (base == T_BASE).then_some(&self.image) }
        }

        let _lock = crate::gpu::native_frame::bindless::one_stream();
        if device::init().is_err() { eprintln!("private graphics fixture device unavailable"); return; }
        let image = SavedTexels { base: T_BASE, vkformat: vk::Format::R32_SFLOAT.as_raw(), width: 2, height: 1,
            layers: 1, depth: 1, levels: 1, data: [0.25f32, 0.75].into_iter().flat_map(f32::to_le_bytes).collect() };
        let buffers = |format: u32| Vsharp::decode(&[V_BASE as u32, 0, 16, (3 << 28) | (format << 12) | 0xfac]);
        let raw = ResSpec::Buffer { format: 0, dst_sel: 0 };
        let formatted = ResSpec::Buffer { format: translate::FORMAT_NATIVE, dst_sel: 0 };
        // RDNA2 ISA MUBUF stores/loads, and MIMG SAMPLE_LZ with v0/v1
        // holding x/y, v2 the result, s[0:7] T# and s[8:11] S#.
        let raw_store = [0x7e00_02ff, STORE, 0xe070_000c, 0x8000_0000, 0xbf81_0000];
        let typed_read = [0xe000_0000, 0x8000_0000, 0xbf81_0000];
        let typed_store = [0x7e00_02ff, STORE, 0xe010_000c, 0x8000_0000, 0xbf81_0000];
        let image_sample = [0x7e00_02ff, 0.5f32.to_bits(), 0x7e02_02ff, 0.5f32.to_bits(),
            (0x3c << 26) | (0x27 << 18) | (1 << 8) | (1 << 3), (2 << 21) | (2 << 8), 0xbf81_0000];
        let texture = Tsharp::decode(&[(T_BASE >> 8) as u32, (22 << 20) | (1 << 30), 0, (9 << 28) | 0xfac, 0, 0, 0, 0]);
        let image_spec = ResSpec::Image { dim: translate::ImageDim::D2, class: translate::NumClass::Float, depth: false };
        // RDNA2 ISA Table 46: XY_MAG_FILTER and XY_MIN_FILTER 1 are linear.
        let sampled = || vec![Resolved::Image(texture), Resolved::Sampler([0, 0, (1 << 20) | (1 << 22), 0])];
        let cases = [
            (&LOAD[..], vec![raw], vec![Resolved::Buffer(buffers(0))], Some(4), false),
            (&raw_store[..], vec![raw], vec![Resolved::Buffer(buffers(0))], Some(STORE), true),
            (&typed_read[..], vec![formatted], vec![Resolved::Buffer(buffers(20))], Some(BEFORE[0]), false),
            (&typed_store[..], vec![formatted], vec![Resolved::Buffer(buffers(20))], Some(STORE), true),
            (&image_sample[..], vec![image_spec, ResSpec::Sampler], sampled(), Some(0.5f32.to_bits()), false),
            (&typed_read[..], vec![formatted], vec![Resolved::Buffer(buffers(21))], Some(BEFORE[0]), false),
            (&typed_read[..], vec![formatted], vec![Resolved::Buffer(buffers(22))], Some(BEFORE[0]), false),
            (&image_sample[..], vec![image_spec, ResSpec::Sampler], sampled(), Some(0.625f32.to_bits()), false),
        ];
        let source = match Buffer::private(16, vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST, MAX_ALLOCATION) {
            Ok(source) => source,
            Err(why) => { eprintln!("private graphics fixture heap unavailable: {why}"); return; }
        };
        let mut rec = VkRecorder::new(vec![(source.handle(), V_BASE, 16)], std::sync::Arc::new(Written::default())).unwrap();
        let src = BufRef { buffer: source.handle(), offset: 0, len: 16 };
        rec.cp_write(src, &BEFORE).unwrap();
        let mut images = NativeImages::new();
        let mut holes = HoleList::default();
        let image_memory = Memory { held: None, image: image.clone() };
        let surface = images.texture_used(&mut Io { arena: &image_memory, rec: &mut rec, holes: &mut holes }, &texture.raw,
            false, ImageUses { sample: true, ..Default::default() }).expect("canonical test image");
        let clear_image = |rec: &mut VkRecorder, value| {
            let aspect = vk::ImageAspectFlags::COLOR;
            rec.image_use(surface.image, aspect, Use::TransferDst);
            let range = vk::ImageSubresourceRange::default().aspect_mask(aspect).level_count(1).layer_count(1);
            unsafe {
                device::ctx().device.cmd_clear_color_image(rec.cmd(), surface.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &vk::ClearColorValue { float32: [value; 4] }, &[range]);
            }
        };
        clear_image(&mut rec, 0.625);
        let mut scope = Scope::default();
        let mut expected = Vec::new();
        for (index, (words, resources, resolved, value, written)) in cases.into_iter().enumerate() {
            let at = At { queue: 0, submit: 0, seq: index as u64, packet: 0 };
            let code = rdna::decode_native_program(words).unwrap();
            let users = if resolved.len() == 2 { 12 } else { 4 };
            let regs = ComputeRegs { rsrc1: 0, rsrc2: users << 1, num_thread: [1; 3] };
            let plan = analysis::analyze_native(&code, users as u16, 0, &regs.seeds());
            let mut spec = native_spec(&regs, false, resources);
            spec.stage = Stage::Fragment;
            let memory = Memory { held: (index == 0).then_some(source.handle()), image: image.clone() };
            let store: &dyn ImageStore = if index == 7 { &images } else { &NoImages };
            let mem = StageMem { arena: &memory, images: store, sub: None, shaders: None };
            let input = match GraphicsInputs::inputs(&code, &plan, &spec, &resolved, &mem, None) {
                Ok(input) => input,
                Err(missing) if matches!(missing.reason, "probe_formatted_buffer_requires_addressed_view_fallback" | "probe_storage_texel_formatless_access_unoffered" | "probe_sampled_image_linear_filter_unoffered") => {
                    eprintln!("private graphics case {index} unavailable: {missing:?}");
                    continue;
                }
                Err(why) => panic!("private graphics case {index}: {why:?}"),
            };
            let count = scope.shader_probes.jobs.len();
            graphics(&mut scope, at, words, &code, &plan, spec, [0; 32], 0, Some(input));
            assert_eq!(scope.shader_probes.jobs.len(), count + 1, "{:?}", scope.shader_test_rows(at, Check::Probe).collect::<Vec<_>>());
            assert_eq!(scope.shader_probes.needs_capture(at), index == 0 || index == 7);
            scope.shader_probes.capture_graphics(at, &mut rec);
            expected.push((index, value, written));
        }
        rec.cp_write(src, &[8, 9, 10, 11]).unwrap();
        clear_image(&mut rec, 0.875);
        rec.submit_wait().unwrap();
        let mut jobs = Vec::new();
        let mut samplers = readback::SamplerCache::new(Some(usize::from(crate::gpu::native_frame::bindless::existing().is_some())));
        let mut observed = Vec::new();
        for ((job, waiters), expect) in scope.shader_probes.jobs.into_iter().zip(expected) {
            match prepare(job, &mut samplers) {
                Ok(job) => { jobs.push((job, waiters)); observed.push(expect); }
                Err(why @ ("probe_stage_storage_unoffered" | "probe_stage_offer_unavailable" | "probe_translation_or_offer_refused" | "probe_sampled_image_format_usage_unoffered" | "probe_sampled_image_offer_limits")) => {
                    eprintln!("private graphics case {} unavailable: {why}", expect.0);
                }
                Err(why) => panic!("private graphics case {}: {why}", expect.0),
            }
        }
        if jobs.is_empty() { return; }
        let mut cost = Cost::default();
        Batch::create(device::ctx()).unwrap().run(&jobs, &mut cost).unwrap();
        assert_eq!((cost.jobs, cost.submits), (jobs.len(), 1));
        for ((job, _), (index, value, written)) in jobs.iter().zip(&observed) {
            let Observations::Complete(rows) = job.witness().unwrap() else { panic!("fixture unexpectedly overflowed"); };
            assert_eq!(rows[0].hits, 1, "case {index}");
            assert_eq!(Some(rows[0].value), *value, "case {index}");
            let writes: Vec<_> = job.assets.iter().filter_map(Bound::written_bytes).collect();
            if *written {
                assert!(rows[1..].iter().all(|row| row.hits == 0));
                let [(_, out)] = writes.as_slice() else { panic!("missing writable readback"); };
                let mut expected = BEFORE;
                expected[3] = STORE;
                assert_eq!(*out, expected.into_iter().flat_map(u32::to_le_bytes).collect::<Vec<_>>(), "case {index}");
            } else {
                assert!(writes.is_empty());
            }
        }
        let mut original = [0u8; 16];
        rec.read_back(src, &mut original).unwrap();
        assert_eq!(original, [8u32, 9, 10, 11].into_iter().flat_map(u32::to_le_bytes).collect::<Vec<_>>().as_slice());
        let covered: Vec<_> = observed.iter().map(|case| case.0).collect();
        let _ = writeln!(std::io::stdout().lock(), "private graphics Vulkan cases (#0 GPU buffer, #1 raw write, #2 uint texel, #3 texel write, #4 saved image + linear sampler, #5 sint texel, #6 float texel, #7 GPU image): {covered:?}");
    }

    #[test]
    fn private_probe_reports_distinct_compute_vertex_and_pixel_invocations_and_overflow() {
        use std::io::Write;

        let _lock = crate::gpu::native_frame::bindless::one_stream();
        if device::init().is_err() {
            eprintln!("private shader witness not available: device initialization");
            return;
        }
        let cases = [
            (&MOVE[..], Stage::Compute, 1, [1; 3], Some(42)),
            (&LOOP[..], Stage::Compute, 2, [5, 1, 1], Some(5)),
            (&LOAD[..], Stage::Compute, 4, [3, 1, 1], Some(input_word(3))),
            (&MOVE[..], Stage::Compute, 1, [2, 1, 1], Some(42)),
            (&LOAD[..], Stage::Vertex, 4, [1; 3], Some(input_word(3))),
            (&LOAD[..], Stage::Fragment, 4, [1; 3], Some(input_word(3))),
            (&SKIP_MOVE[..], Stage::Fragment, 1, [1; 3], None),
            (&MOVE[..], Stage::Fragment, 1, [1; 3], Some(42)),
        ];
        let mut jobs = Vec::new();
        let mut samplers = readback::SamplerCache::new(Some(usize::from(crate::gpu::native_frame::bindless::existing().is_some())));
        let mut results = Vec::new();
        let overflow_case = cases.len() - 1;
        for (index, (words, stage, users, groups, value)) in cases.into_iter().enumerate() {
            let mut job = fixture(words, stage, users, groups).expect("closed fixture shader");
            if stage == Stage::Compute && groups == [2, 1, 1] {
                job.spec.cs_local_size = [2, 1, 1];
            }
            if stage == Stage::Fragment {
                job.draw = Draw {
                    size: [3, 2],
                    instances: 2,
                };
            }
            if stage != Stage::Compute && words == LOAD {
                let mut scope = Scope::default();
                let at = At { queue: 0, submit: 0, seq: 0, packet: 0 };
                graphics(&mut scope, at, words, &job.code, &job.plan, job.spec.clone(), job.user, 0, None);
                let [(mut admitted, _)] = scope.shader_probes.jobs.try_into().ok().expect("one admitted resource-backed probe");
                admitted.draw = job.draw;
                job = admitted;
            }
            if index == overflow_case {
                job.probe.slots = 3;
            }
            match prepare(job, &mut samplers) {
                Ok(prepared) => {
                    assert_eq!(prepared.witness(), Err("probe_no_invocations_reserved"));
                    jobs.push((prepared, Vec::new()));
                    results.push((value, index == overflow_case));
                }
                Err(
                    why @ ("probe_stage_offer_unavailable"
                    | "probe_stage_storage_unoffered"
                    | "probe_uniform_allocation_unavailable"
                    | "probe_result_allocation_unavailable"
                    | "probe_input_allocation_unavailable"),
                ) => eprintln!("private {stage:?} witness unavailable: {why}"),
                Err(why) => panic!("private {stage:?} probe: {why}"),
            }
        }
        if jobs.is_empty() {
            return;
        }
        let mut cost = Cost::default();
        Batch::create(device::ctx())
            .unwrap()
            .run(&jobs, &mut cost)
            .unwrap();
        assert_eq!((cost.submits, cost.jobs), (1, jobs.len()));
        let mut checked = [0; 3];
        let mut overflow_count = None;
        for ((job, _), (expected, overflow)) in jobs.iter().zip(results) {
            let observations = job.witness().expect("fenced observations");
            if overflow {
                let Observations::Overflow { reserved, slots } = observations else {
                    panic!("expected overflow, got {observations:?}");
                };
                assert_eq!(slots, 3);
                assert!(reserved >= 12);
                overflow_count = Some(reserved);
                let report = super::super::template_for(
                    Outcome::ProbeOverflow { reserved, slots },
                    RESULT_OVERFLOW,
                );
                assert!(report.contains("coverage=probe_result_slots_overflow"));
                continue;
            }
            let Observations::Complete(rows) = observations else {
                panic!("expected all reservations, got {observations:?}");
            };
            checked[usize::from(stage_part(job.stage))] += rows.len();
            assert!(
                rows.iter()
                    .all(|row| row.hits == u32::from(expected.is_some())
                        && (row.hits != 0).then_some(row.value) == expected)
            );
            match job.stage {
                Stage::Compute => {
                    let mut ids: Vec<_> = rows.into_iter().map(|row| row.identity).collect();
                    ids.sort_unstable();
                    assert_eq!(
                        ids,
                        (0..job.groups[0] * job.local_invocations).map(|x| [x, 0, 0]).collect::<Vec<_>>()
                    );
                }
                Stage::Vertex => {
                    let mut ids: Vec<_> = rows.into_iter().map(|row| row.identity).collect();
                    ids.sort_unstable();
                    assert_eq!(ids, [[0, 0, 0], [1, 0, 0], [2, 0, 0]]);
                }
                Stage::Fragment => {
                    let mut per_pixel = [[0; 3]; 2];
                    for row in rows {
                        let [x, y, _] = row.identity;
                        let x = f32::from_bits(x) as usize;
                        let y = f32::from_bits(y) as usize;
                        per_pixel[y][x] += 1;
                    }
                    assert!(
                        per_pixel.into_iter().flatten().all(|count| count >= 2),
                        "{per_pixel:?}"
                    );
                }
            }
        }
        // Emit only the coverage evidence, even under libtest output capture.
        let _ = writeln!(
            std::io::stdout().lock(),
            "private probe Vulkan observations: vertex={} fragment={} compute={} overflow_reservations={overflow_count:?}",
            checked[0],
            checked[1],
            checked[2]
        );
    }
}
