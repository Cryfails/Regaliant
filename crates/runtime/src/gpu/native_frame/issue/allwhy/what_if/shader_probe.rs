//! A small executable subset for a missing compute dispatch count. Jobs use
//! the saved program and exact user SGPRs. The only writable binding is the
//! translator's existing register dump, redirected to a private allocation.

use super::{
    Indirect, Outcome, Scope,
    transfer::Buffer,
    wiftrans::{Check, Translation, record},
};
use crate::gpu::{
    native_frame::{
        compute::{
            self, At, ComputeId, ComputeSpec, DispatchHeader, DispatchPacket, GuestRange, Lookup, ProgramRegistry,
            WhatIfComputeInputError as StoredSpecError, WhatIfComputeResources,
        },
        hostlife::{self, vk_lost},
        issue::seam::{Ctx, DispatchConsumer, ShaderStore},
        regs::{Regs, Space},
    },
    native_pass::direct::{
        store::compute::{ComputeRegs, lookup::STORE_RESOURCE_INPUTS_UNPROVED, native_spec},
        work,
    },
    offer_modes, vk as device,
};
use ash::vk;
use rdna::{
    Enc, Inst,
    analysis::Plan,
    translate::{self, BindingKind, Spec},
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
    let raw = current_words(program, regs, cx, registry);
    let code = raw.and_then(|mut words| {
        let extent = compute::program_extent(&words);
        if let Err(reason) = extent {
            super::wiftrans_rdna::program_words(scope, at, COMPUTE, &words);
            let _ = rdna::visit_native_program(&words, |inst| visit_inst(scope, at, &inst, None));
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
        .map(|regs| super::wiftrans_rdna::analysis(
            scope, at, COMPUTE, &words, &code, regs.user_sgprs() as u16, 0, regs.seeds(),
        ));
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
    super::wiftrans_rdna::sampler_checks(scope, at, COMPUTE, &code, translate::Stage::Compute, usable, None);
    super::wiftrans_rdna::formatted_accesses(scope, at, COMPUTE, &code, usable);
    if let Some(plan) = usable {
        super::wiftrans_rdna::resource_layout(scope, at, COMPUTE, &code, plan, None);
    }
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
    } else {
        record(scope, at, Check::Translation, COMPUTE,
            Outcome::Unresolved("compute_store_specialization_unobserved"), None, "-");
    }
    let Some(args) = args.filter(|args| args.values.contains(&None)) else {
        return;
    };
    let job = match (compute_regs, plan) {
        (Some(compute_regs), Some(plan)) => {
            capture(&args, packet, regs, compute_regs, words, code, std::sync::Arc::unwrap_or_clone(plan))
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
    let result = scope.shader_checks.translation(program, words, spec, |spec| {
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
            translated: lowered.is_ok(), offer: None, visits,
            detail: lowered.err().into_iter().map(Into::into).collect(),
        }
    });
    scope.shader_checks.detail(at, COMPUTE, &result.detail);
    record(scope, at, Check::Translation, COMPUTE, Outcome::Exact(result.translated), None, "-");
    for &row in &result.visits {
        super::wiftrans_rdna::record(scope, at, COMPUTE, row);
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
        let plan = rdna::analysis::analyze_native(&code, 1, 0, &regs.seeds());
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
