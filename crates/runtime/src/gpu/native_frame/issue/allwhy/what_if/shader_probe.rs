//! A small executable subset for a missing compute dispatch count. Jobs use
//! the saved program and exact user SGPRs. The only writable binding is the
//! translator's existing register dump, redirected to a private allocation.

use super::{
    Indirect, Outcome, Scope,
    transfer::Buffer,
    wiftrans::{Check, record},
};
use crate::gpu::{
    native_frame::{
        compute::{self, At, DispatchPacket, GuestRange, Lookup, ProgramRegistry, ReplayResourceSpec},
        hostlife::{self, vk_lost},
        issue::seam::{Ctx, DispatchConsumer},
        regs::{Regs, Space},
    },
    native_pass::direct::{
        store::compute::{ComputeRegs, MAX_WORKGROUP, native_spec},
        work,
    },
    offer_modes, vk as device,
};
use ash::vk;
use rdna::{
    Enc, Inst,
    analysis::{self, Plan},
    translate::{self, BindingKind, ResSpec, Spec, Stage, what_if::EmissionInputs},
};
use std::{
    sync::atomic::{AtomicBool, Ordering},
    time::Instant,
};

const COMPUTE: u8 = 2;
const MAX_JOBS: usize = 8;
const MAX_WORDS: usize = 64;
const MAX_PROGRAM_BYTES: usize = compute::CODE_READS[compute::CODE_READS.len() - 1] as usize;
const MAX_ALLOCATION: u64 = 64 << 10;
const DUMP_BYTES: u64 = (translate::DUMP_STRIDE * 4) as u64;
const DUMP_HIT_COUNT: usize = 385; // translate::emit_dump increments it at the recorded PC.
const IN_FLIGHT_UNKNOWN: &str = "probe_completion_unconfirmed";
static UNCONFIRMED_BATCH: AtomicBool = AtomicBool::new(false);

#[derive(Default)]
pub(crate) struct Queue(Vec<(Job, Vec<At>)>);

#[derive(Clone, Copy, Default)]
pub(super) struct Cost {
    pub jobs: usize,
    pub submits: usize,
    pub bytes: u64,
    pub elapsed_us: u128,
}

struct Job {
    code: Vec<Inst>,
    words: Vec<u32>,
    plan: Plan,
    spec: Spec,
    user: [u32; translate::SGPR_DATA_USER as usize],
    result_word: usize,
}

fn scenario(args: &Indirect) -> Result<(), &'static str> {
    if args.values.into_iter().all(|value| value.is_some()) {
        return Err("probe_no_missing_group_count");
    }
    if args.threads || args.start != [Some(0); 3] || args.local != [Some(1); 3] {
        return Err("probe_launch_not_proved_one_invocation");
    }
    // A candidate must satisfy all known bits, including partially observed
    // dwords, and the actual Vulkan maxComputeWorkGroupCount for each axis.
    if args.max_groups.contains(&0)
        || args
            .partial
            .into_iter()
            .any(|(mask, value)| 1 & mask != value)
    {
        return Err("probe_singleton_groups_not_feasible");
    }
    Ok(())
}

fn envelope(code: &[Inst], users: u32) -> Option<(u32, usize)> {
    let (last, body) = code.split_last()?;
    if last.name() != Some("s_endpgm") || body.is_empty() {
        return None;
    }
    // AMD RDNA2 ISA §§3.6 and 3.12.2. Only straight-line moves from
    // initialized user SGPRs, inline integer constants or decoded literals
    // can enter this probe. No guest instruction can address any memory,
    // write an execution mask, change control flow or use a subgroup.
    let mut result_word = 0;
    for ins in body {
        let src = match (ins.enc, ins.name()) {
            (Enc::Sop1, Some("s_mov_b32")) if u32::from(ins.sdst()) < users => {
                result_word = 256 + usize::from(ins.sdst());
                ins.ssrc0()
            }
            // The single work-item always has VGPR0 allocated and initialized.
            (Enc::Vop1, Some("v_mov_b32")) if ins.vdst() == 0 => {
                result_word = 0;
                ins.src(0)
            }
            _ => return None,
        };
        if !(u32::from(src) < users
            || (128..=208).contains(&src)
            || src == rdna::OP_LITERAL && ins.lit.is_some())
        {
            return None;
        }
    }
    body.last().map(|ins| (ins.pc, result_word))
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
        return;
    }
    let rsrc2 = regs.proven(Space::Sh, compute::REG_RSRC2).then(|| regs.get(Space::Sh, compute::REG_RSRC2));
    super::wiftrans_rdna::lds_size(scope, at, COMPUTE, rsrc2);
    let wave64 = packet.initiator & compute::INITIATOR_W32 == 0;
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
            if args.is_some_and(|args| args.values.contains(&None)) {
                residual(scope, at, reason);
            }
            return;
        }
    };
    super::wiftrans_rdna::vgprs(scope, at, COMPUTE, &words, &code);
    super::wiftrans_rdna::dpp(scope, at, COMPUTE, &code);
    super::wiftrans_rdna::pops_instructions(scope, at, COMPUTE, &words, &code, translate::Stage::Compute);
    let sh = |reg| regs.get(Space::Sh, reg);
    let rsrc1 = regs.proven(Space::Sh, compute::REG_RSRC1).then(|| sh(compute::REG_RSRC1));
    super::wiftrans_rdna::float_mode(scope, at, COMPUTE, &code, translate::Stage::Compute, rsrc1);
    let counts = [
        compute::REG_RSRC2,
        compute::REG_NUM_THREAD_X,
        compute::REG_NUM_THREAD_X + 1,
        compute::REG_NUM_THREAD_X + 2,
    ];
    let compute_regs = counts
        .into_iter()
        .all(|reg| regs.proven(Space::Sh, reg))
        .then(|| ComputeRegs {
            rsrc1: sh(compute::REG_RSRC1),
            rsrc2: sh(compute::REG_RSRC2),
            num_thread: std::array::from_fn(|axis| sh(compute::REG_NUM_THREAD_X + axis as u32)),
        });
    let plan = compute_regs
        .as_ref()
        .map(|regs| analysis::analyze_native(&code, regs.user_sgprs() as u16, 0, &regs.seeds()));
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
    let usable = plan.as_ref().filter(|plan| plan.errors.is_empty());
    // RSRC1 is required for full emission, independently of the plan's
    // narrower register read set. A missing RSRC1 cannot invent a float mode.
    let resources = plan.as_ref().map(|plan| dispatch.what_if_resource_specs(&at, regs, cx, plan));
    observe_emission(scope, at, &words, &code, plan.as_ref(), compute_regs.as_ref(), rsrc1.is_some(), wave64, resources.as_deref().unwrap_or(&[]));
    super::wiftrans_rdna::formatted_accesses(scope, at, COMPUTE, &code, usable);
    for inst in &code {
        visit_inst(scope, at, inst, usable);
    }
    // A dispatch has no graphics specialization. Read-only probe evidence
    // cannot close store lookup, device-produced descriptor or record checks.
    record(
        scope,
        at,
        Check::Translation,
        COMPUTE,
        Outcome::Unresolved("compute_store_specialization_unobserved"),
        None,
        "-",
    );
    let Some(args) = args.filter(|args| args.values.contains(&None)) else {
        return;
    };
    let job = match (compute_regs, plan) {
        (Some(compute_regs), Some(plan)) => {
            capture(&args, packet, regs, compute_regs, words, code, plan)
        }
        _ => Err("probe_compute_plan_unproved"),
    };
    match job {
        Ok(job) => {
            if !scope.shader_probes.enqueue(job, at) {
                residual(scope, at, "probe_frame_budget");
            }
        }
        Err(reason) => residual(scope, at, reason),
    }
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
    let geometry = regs.map(|regs| regs.num_thread).filter(|local| {
        local.iter().all(|&n| n != 0 && n >> 16 == 0)
            && local.iter().map(|&n| u64::from(n)).product::<u64>() <= MAX_WORKGROUP
    });
    let regs = regs.filter(|regs| rsrc1_proved && regs.user_sgprs() <= compute::MAX_USER_SGPRS);
    let (Some(plan), Some(regs), Some(local), Some((resources, premises))) = (plan, regs, geometry, resources) else {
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
    let base = native_spec(regs, wave64, resources);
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
        match premises {
            [true, true] => scope.guarded(at, TSHARP_PREMISE, |scope| scope.guarded(at, TABLE_PREMISE, observe)),
            [true, false] => scope.guarded(at, TSHARP_PREMISE, observe),
            [false, true] => scope.guarded(at, TABLE_PREMISE, observe),
            [false, false] => observe(scope),
        }
    }
}

const TSHARP_PREMISE: &str =
    "the unavailable T# has the tested TYPE and format class (AMD RDNA2 ISA Tables 45 and 100)";
const TABLE_PREMISE: &str =
    "the unavailable image table admits the instruction-defined empty-table form (stagedecode::table_form, AMD RDNA2 ISA Table 100)";

fn replay_specialization(
    scope: &mut Scope, at: At, code: &[Inst], plan: &Plan,
    observed: &[ReplayResourceSpec],
) -> (Vec<ResSpec>, [bool; 2]) {
    use ReplayResourceSpec::{Known, Missing, Refused};
    let mut facts = None;
    let mut premises = [false; 2];
    let resources = plan.resources.iter().enumerate().map(|(index, res)| {
        match observed.get(index).copied().unwrap_or(Missing("compute_descriptor_spec_unavailable")) {
            Known(spec) => {
                record(scope, at, Check::Resources, COMPUTE, Outcome::Exact(true), Some(index as u64), "compute_native_shader_specialization");
                spec
            }
            Refused(reason) => {
                record(scope, at, Check::Resources, COMPUTE, Outcome::Exact(false), Some(index as u64), reason);
                ResSpec::Global
            }
            Missing(reason) => {
                record(scope, at, Check::Resources, COMPUTE, Outcome::Unresolved(reason), Some(index as u64), "compute_native_shader_specialization");
                let candidate = matches!(res.kind, analysis::ResKind::Image | analysis::ResKind::ImageTable)
                    .then(|| facts.get_or_insert_with(|| translate::mimg_facts(code, plan)).get(&index))
                    .flatten()
                    .and_then(|form| crate::gpu::native_frame::stagedecode::table_form(form).ok());
                if let Some(ResSpec::Image { dim, mut class, depth }) = candidate {
                    let table = res.kind == analysis::ResKind::ImageTable;
                    if !table && class == translate::NumClass::Any {
                        // Unlike the empty-table fallback, the compute
                        // store uses a T#'s concrete class for a plain image.
                        // This is a float candidate under the T# premise.
                        class = translate::NumClass::Float;
                    }
                    let proof = if table { TABLE_PREMISE } else { TSHARP_PREMISE };
                    record(scope, at, Check::Resources, COMPUTE, Outcome::Assumed { pass: true, proof }, Some(index as u64), reason);
                    premises[usize::from(table)] = true;
                    ResSpec::Image { dim, class, depth }
                } else {
                    // No image type can be inferred from a source with
                    // unresolved or incompatible MIMG forms. Keep its slot
                    // unmatched so the native declaration refuses by name.
                    ResSpec::Global
                }
            }
        }
    }).collect();
    (resources, premises)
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
) -> Result<Job, &'static str> {
    scenario(args)?;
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
    if users == 0
        || users > compute::MAX_USER_SGPRS
        || regs_of_code.lds_dwords() != 0
        || regs_of_code.num_thread != [1; 3]
    {
        return Err("probe_SGPR_or_LDS_envelope");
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
    let (pc, result_word) =
        envelope(&code, users).ok_or("probe_shader_access_envelope_unproved")?;
    if !plan.resources.is_empty() || !plan.loads.is_empty() || !plan.errors.is_empty() {
        return Err("probe_shader_resource_envelope_unproved");
    }
    let wave64 = packet.initiator & compute::INITIATOR_W32 == 0;
    let mut spec = native_spec(&regs_of_code, wave64, Vec::new());
    spec.dump = Some((pc, [0; 3]));
    Ok(Job {
        code,
        words,
        plan,
        spec,
        user,
        result_word,
    })
}

fn residual(scope: &mut Scope, at: At, reason: &'static str) {
    record(
        scope,
        at,
        Check::Probe,
        COMPUTE,
        Outcome::Unresolved(reason),
        None,
        "private_compute_execution",
    );
}

impl Queue {
    fn enqueue(&mut self, job: Job, at: At) -> bool {
        if let Some((_, entries)) = self.0.iter_mut().find(|(cached, _)| {
            cached.words == job.words && cached.spec == job.spec && cached.user == job.user
        }) {
            entries.push(at);
            return true;
        }
        if self.0.len() == MAX_JOBS {
            return false;
        }
        self.0.push((job, vec![at]));
        true
    }

    pub(super) fn finish(self, fenced: bool, scope: &mut Scope) -> Cost {
        let mut cost = Cost::default();
        if self.0.is_empty() {
            return cost;
        }
        let start = Instant::now();
        let mut jobs = Vec::new();
        for (job, waiters) in self.0 {
            match if fenced {
                prepare(job)
            } else {
                Err("probe_canonical_fence_unobserved")
            } {
                Ok(prepared) => jobs.push((prepared, waiters)),
                Err(reason) => {
                    for at in waiters {
                        residual(scope, at, reason);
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
                    match witness {
                        Ok(value) => {
                            record(
                                scope,
                                at,
                                Check::Probe,
                                COMPUTE,
                                Outcome::ProbeObserved,
                                Some(u64::from(value)),
                                "private_compute_execution",
                            );
                            residual(scope, at, "probe_other_feasible_group_values_untested");
                        }
                        Err(reason) => residual(scope, at, reason),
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

fn offer_fits(limits: &vk::PhysicalDeviceLimits, sgpr_bytes: u64) -> bool {
    // RuntimeSpirv-x-06432: the local-size product must be at most
    // maxComputeWorkGroupInvocations. VkWriteDescriptorSet-00332/00333:
    // the descriptor ranges obey maxUniformBufferRange and maxStorageBufferRange.
    !limits.max_compute_work_group_size.contains(&0)
        && !limits.max_compute_work_group_count.contains(&0)
        && limits.max_compute_work_group_invocations >= 1
        && limits.max_bound_descriptor_sets >= 1
        && limits.max_per_stage_resources >= 2
        && limits.max_per_stage_descriptor_uniform_buffers >= 1
        && limits.max_per_stage_descriptor_storage_buffers >= 1
        && limits.max_descriptor_set_uniform_buffers >= 1
        && limits.max_descriptor_set_storage_buffers >= 1
        && u64::from(limits.max_uniform_buffer_range) >= sgpr_bytes
        && u64::from(limits.max_storage_buffer_range) >= DUMP_BYTES
}

fn prepare(job: Job) -> Result<Prepared, &'static str> {
    let c = device::try_ctx().ok_or("probe_device_unavailable")?;
    let sgpr_bytes = u64::from(translate::sgpr_data_dwords(&job.plan).next_multiple_of(4)) * 4;
    if hostlife::is_lost()
        || UNCONFIRMED_BATCH.load(Ordering::Acquire)
        || !offer_fits(&c.limits, sgpr_bytes)
        || !c.queue_family_properties[c.queue_family as usize]
            .queue_flags
            .contains(vk::QueueFlags::COMPUTE)
    {
        return Err("probe_compute_offer_unavailable");
    }
    let out = offer_modes::translate_stage(&job.code, &job.plan, &job.spec)
        .map_err(|_| "probe_translation_refused")?;
    if !out.warnings.is_empty()
        || crate::gpu::offer::shader_current()
            .is_none_or(|offer| offer.module_missing(&out.spirv).is_some())
    {
        return Err("probe_translation_or_offer_refused");
    }
    let [uniform, debug] = out.bindings.as_slice() else {
        return Err("probe_private_bindings_unproved");
    };
    if uniform.kind != BindingKind::SgprUniform || debug.kind != BindingKind::Debug {
        return Err("probe_private_bindings_unproved");
    }
    Prepared::create(
        c,
        &out.spirv,
        uniform.binding,
        debug.binding,
        &job.user,
        sgpr_bytes,
        job.result_word,
    )
}

struct Prepared {
    device: &'static ash::Device,
    uniform: Buffer,
    debug: Buffer,
    layout: vk::DescriptorSetLayout,
    pipeline_layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    module: vk::ShaderModule,
    pool: vk::DescriptorPool,
    set: vk::DescriptorSet,
    result_word: usize,
}

impl Prepared {
    fn create(
        c: &'static device::Ctx,
        spirv: &[u32],
        sgpr_binding: u32,
        debug_binding: u32,
        user: &[u32],
        sgpr_bytes: u64,
        result_word: usize,
    ) -> Result<Self, &'static str> {
        let uniform = Buffer::private(
            sgpr_bytes,
            vk::BufferUsageFlags::UNIFORM_BUFFER,
            MAX_ALLOCATION,
        )
        .map_err(|_| "probe_uniform_allocation_unavailable")?;
        let debug = Buffer::private(
            DUMP_BYTES,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            MAX_ALLOCATION,
        )
        .map_err(|_| "probe_result_allocation_unavailable")?;
        let mut made = Self {
            device: &c.device,
            uniform,
            debug,
            layout: vk::DescriptorSetLayout::null(),
            pipeline_layout: vk::PipelineLayout::null(),
            pipeline: vk::Pipeline::null(),
            module: vk::ShaderModule::null(),
            pool: vk::DescriptorPool::null(),
            set: vk::DescriptorSet::null(),
            result_word,
        };
        let stage = vk::ShaderStageFlags::COMPUTE;
        let bindings = [
            (sgpr_binding, vk::DescriptorType::UNIFORM_BUFFER),
            (debug_binding, vk::DescriptorType::STORAGE_BUFFER),
        ];
        let layouts = bindings.map(|(slot, ty)| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(slot)
                .descriptor_type(ty)
                .descriptor_count(1)
                .stage_flags(stage)
        });
        let pools =
            bindings.map(|(_, ty)| vk::DescriptorPoolSize::default().ty(ty).descriptor_count(1));
        let d = made.device;
        unsafe {
            made.uniform
                .mapped()
                .cast::<u32>()
                .copy_from_nonoverlapping(user.as_ptr(), user.len());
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
            let ranges = [
                [vk::DescriptorBufferInfo::default()
                    .buffer(made.uniform.handle())
                    .range(sgpr_bytes)],
                [vk::DescriptorBufferInfo::default()
                    .buffer(made.debug.handle())
                    .range(DUMP_BYTES)],
            ];
            let writes = std::array::from_fn::<_, 2, _>(|i| {
                vk::WriteDescriptorSet::default()
                    .dst_set(made.set)
                    .dst_binding(bindings[i].0)
                    .descriptor_type(bindings[i].1)
                    .buffer_info(&ranges[i])
            });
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
            let mut stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(stage)
                .module(made.module)
                .name(c"main");
            if c.wants_subgroup32(vk::ShaderStageFlags::COMPUTE) {
                stage = stage.push_next(&mut required);
            }
            let ci = vk::ComputePipelineCreateInfo::default()
                .stage(stage)
                .layout(made.pipeline_layout);
            let pipelines = work::create_compute(d, vk::PipelineCache::null(), &[ci], None)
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

    fn witness(&self) -> Result<u32, &'static str> {
        // Called only after the private fence and the COMPUTE_SHADER-to-HOST
        // memory dependency over this coherent allocation.
        let ptr = self.debug.mapped().cast::<u32>();
        let count = unsafe { ptr.add(DUMP_HIT_COUNT).read() };
        if count != 1 {
            return Err("probe_execution_marker_missing_or_repeated");
        }
        Ok(unsafe { ptr.add(self.result_word).read() })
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
            d.destroy_pipeline_layout(self.pipeline_layout, None);
            d.destroy_descriptor_pool(self.pool, None);
            d.destroy_descriptor_set_layout(self.layout, None);
        }
    }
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
            for (job, _) in jobs {
                let compute = vk::PipelineBindPoint::COMPUTE;
                d.cmd_bind_pipeline(cmd, compute, job.pipeline);
                d.cmd_bind_descriptor_sets(cmd, compute, job.pipeline_layout, 0, &[job.set], &[]);
                d.cmd_dispatch(cmd, 1, 1, 1);
            }
            // Vulkan Synchronization and Cache Control: "A memory barrier or
            // other memory dependency must be used" for host visibility after
            // a fence. The only storage writes target private result buffers.
            let after = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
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
            cost.bytes = jobs
                .iter()
                .map(|(job, _)| job.uniform.allocation + job.debug.allocation)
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
    fn compute_emission_uses_typed_image_and_texel_resources_or_a_named_descriptor_premise() {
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
        assert!(report.contains(TSHARP_PREMISE), "{report}");
        assert!(report.contains("saved_tsharp_unavailable"), "{report}");
        assert!(report.contains("image_type_unknown"), "{report}");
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
    fn probe_rejects_known_conflicting_bits_unknown_launch_and_each_tight_device_limit() {
        assert_eq!(scenario(&indirect()), Ok(()));
        assert_eq!(
            scenario(&Indirect {
                partial: [(0x80, 0x80), (u32::MAX, 1), (u32::MAX, 1)],
                ..indirect()
            }),
            Err("probe_singleton_groups_not_feasible")
        );
        assert_eq!(
            scenario(&Indirect {
                start: [None, Some(0), Some(0)],
                ..indirect()
            }),
            Err("probe_launch_not_proved_one_invocation")
        );
        assert_eq!(
            scenario(&Indirect {
                max_groups: [1, 0, 1],
                ..indirect()
            }),
            Err("probe_singleton_groups_not_feasible")
        );
        let good = vk::PhysicalDeviceLimits {
            max_compute_work_group_size: [1; 3],
            max_compute_work_group_count: [1; 3],
            max_compute_work_group_invocations: 1,
            max_bound_descriptor_sets: 1,
            max_per_stage_resources: 2,
            max_per_stage_descriptor_uniform_buffers: 1,
            max_per_stage_descriptor_storage_buffers: 1,
            max_descriptor_set_uniform_buffers: 1,
            max_descriptor_set_storage_buffers: 1,
            max_uniform_buffer_range: 256,
            max_storage_buffer_range: DUMP_BYTES as u32,
            ..Default::default()
        };
        assert!(offer_fits(&good, 256));
        assert!(!offer_fits(&good, 257));
        assert!(!offer_fits(
            &vk::PhysicalDeviceLimits {
                max_storage_buffer_range: DUMP_BYTES as u32 - 1,
                ..good
            },
            256
        ));
        assert!(!offer_fits(
            &vk::PhysicalDeviceLimits {
                max_compute_work_group_invocations: 0,
                ..good
            },
            256
        ));
        assert!(!offer_fits(
            &vk::PhysicalDeviceLimits {
                max_per_stage_resources: 1,
                ..good
            },
            256
        ));
    }

    fn job() -> Job {
        // AMD RDNA2 ISA SOP1: S_MOV_B32 s0, inline constant 42; S_ENDPGM.
        let words = vec![0xbe80_03aa, 0xbf81_0000];
        let code = rdna::decode_native_program(&words).unwrap();
        let regs = ComputeRegs {
            rsrc1: 0,
            rsrc2: 2,
            num_thread: [1; 3],
        };
        let plan = analysis::analyze_native(&code, 1, 0, &regs.seeds());
        let (pc, result_word) = envelope(&code, 1).unwrap();
        let mut spec = native_spec(&regs, false, Vec::new());
        spec.dump = Some((pc, [0; 3]));
        Job {
            code,
            words,
            plan,
            spec,
            user: [0; 32],
            result_word,
        }
    }

    #[test]
    fn probe_requires_a_closed_shader_envelope_and_never_runs_an_unfenced_batch() {
        let good = job();
        assert!(envelope(&good.code, 1).is_some());
        assert!(envelope(&good.code, 0).is_none());
        assert!(envelope(&good.code[..1], 1).is_none());
        let not_safe = rdna::decode_native_program(&[0xe000_0000, 0, 0xbf81_0000]).unwrap();
        assert!(envelope(&not_safe, 1).is_none());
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
    fn private_probe_reads_the_original_translated_move_after_its_own_fence() {
        let _lock = crate::gpu::native_frame::bindless::one_stream();
        if device::init().is_err() {
            eprintln!("private shader witness not available: device initialization");
            return;
        }
        let prepared = match prepare(job()) {
            Ok(prepared) => prepared,
            Err(
                why @ ("probe_compute_offer_unavailable"
                | "probe_uniform_allocation_unavailable"
                | "probe_result_allocation_unavailable"
                | "probe_translation_or_offer_refused"),
            ) => {
                eprintln!("private shader witness not available: {why}");
                return;
            }
            Err(why) => panic!("probe: {why}"),
        };
        assert_eq!(
            prepared.witness(),
            Err("probe_execution_marker_missing_or_repeated")
        );
        let jobs = [(prepared, Vec::new())];
        let mut cost = Cost::default();
        Batch::create(device::ctx())
            .unwrap()
            .run(&jobs, &mut cost)
            .unwrap();
        assert_eq!((cost.submits, cost.jobs), (1, 1));
        assert_eq!(jobs[0].0.witness(), Ok(42));
    }
}
