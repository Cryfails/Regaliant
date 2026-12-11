//! Private table-selection jobs, following the WhatIf shader probe's
//! bounded batch, atomic result reservations and fence publication.

use super::{Outcome, RangeRule as R, Watch};
use crate::gpu::{
    native_frame::{
        bindless,
        compute::{self, At, GuestRange},
        hostlife::{self, vk_lost},
        issue::seam::Arena,
    },
    native_pass::direct::store::compute::{ComputeRegs, native_spec},
    native_pass::direct::work::{DeviceWork, Site},
    vk as device,
};
use ash::vk;
use rdna::{
    Inst,
    analysis::{Plan, ResKind},
    translate::{self as tr, BindingKind, ResSpec, Spec},
};

pub(in crate::gpu::native_frame) const MAX_JOBS: usize = 8;
const MAX_BLOCK_WORDS: usize = 4096;
const MAX_CODE_WORDS: usize = 128;
const RESULT_WORDS: usize = (1 + tr::TABLE_PROBE_SLOTS * tr::TABLE_PROBE_WORDS) as usize;
const OVERFLOW: &str = "probe_result_slots_overflow";
const PARTIAL: &str = "probe_table_invocation_coverage_incomplete";
const NOT_FENCED: &str = "probe_canonical_fence_unobserved";

#[derive(Clone)]
pub(in crate::gpu::native_frame) struct Job {
    code: Vec<Inst>,
    plan: Plan,
    spec: Spec,
    block: Vec<u32>,
    groups: [u32; 3],
    invocations: u32,
    resource: usize,
}

impl Job {
    pub(in crate::gpu::native_frame) fn capture(
        arena: &dyn Arena, base: u64, program: u64, plan: &Plan, rsrc: [u32; 2],
        wave64: bool, local: [u32; 3], groups: [u32; 3], block: &[u32], spec: ResSpec,
    ) -> Result<Self, &'static str> {
        // The program is the same version that the canonical compute plan
        // used. Read only its bounded prefix and validate the complete extent.
        let span = GuestRange { base, len: (MAX_CODE_WORDS * 4) as u64 };
        let mut bytes = vec![0; span.len as usize];
        if arena.read(span, &mut bytes).is_err() {
            bytes = compute::read_prefix(arena, base, span.len).ok_or("probe_table_program_bytes_unproved")?;
        }
        let words: Vec<_> = bytes.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
        let end = compute::program_extent(&words).map_err(|_| "probe_table_program_extent_unproved")?;
        if program == 0 || compute::content_hash(&words[..end]) != program {
            return Err("probe_table_program_version_unproved");
        }
        let code = rdna::decode_native_program(&words[..end]).map_err(|_| "probe_table_program_undecodable")?;
        let regs = ComputeRegs { rsrc1: rsrc[0], rsrc2: rsrc[1], num_thread: local };
        Self::new(code, plan, regs, wave64, groups, block, spec)
    }

    fn new(
        code: Vec<Inst>, plan: &Plan, regs: ComputeRegs, wave64: bool,
        groups: [u32; 3], block: &[u32], table_spec: ResSpec,
    ) -> Result<Self, &'static str> {
        let mut resources = Vec::with_capacity(plan.resources.len());
        let mut resource = None;
        for (i, r) in plan.resources.iter().enumerate() {
            resources.push(match r.kind {
                ResKind::ImageTable if resource.replace(i).is_none() => table_spec,
                ResKind::Global => ResSpec::Global,
                ResKind::Buffer => ResSpec::Buffer { format: 0, dst_sel: 0xfac },
                _ => return Err("probe_table_resource_envelope_unproved"),
            });
        }
        let resource = resource.ok_or("probe_table_resource_unproved")?;
        let mut spec = native_spec(&regs, wave64, resources);
        spec.bindless = true;
        spec.addresses = true;
        let invocations = groups.into_iter().chain(spec.cs_local_size).try_fold(1u32, u32::checked_mul)
            .filter(|&n| (1..=tr::TABLE_PROBE_SLOTS).contains(&n)).ok_or("probe_table_invocation_budget")?;
        if block.len() > MAX_BLOCK_WORDS || block.len() < tr::sgpr_data_dwords_bindless(plan) as usize {
            return Err("probe_table_block_extent_unproved");
        }
        let row = tr::bind_info_offset(plan) + tr::BIND_INFO_DWORDS * resource as u32;
        let count = block[(row + tr::TABLE_ROW_LEN) as usize];
        let overflow = block[(row + tr::TABLE_ROW_OVERFLOW) as usize];
        let fixed = tr::table_block_offset(plan) + tr::IMAGE_TABLE_LEN * tr::table_slot(plan, resource);
        if count > tr::IMAGE_TABLE_MAX || fixed as usize + tr::IMAGE_TABLE_LEN as usize > block.len()
            || count > tr::IMAGE_TABLE_LEN && (overflow as usize).checked_add((count - tr::IMAGE_TABLE_LEN) as usize).is_none_or(|end| end > block.len())
        {
            return Err("probe_table_slot_extent_unproved");
        }
        Ok(Self { code, plan: plan.clone(), spec, block: block.to_vec(), groups, invocations, resource })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ResultRow {
    branch: u32,
    index: u32,
    slot: u32,
    passed: bool,
}

impl ResultRow {
    fn read(words: &[u32]) -> Result<Self, &'static str> {
        let &[branch, index, slot, pass] = words else { unreachable!("result stride") };
        let registered = match (branch, slot, pass) {
            (tr::TABLE_PROBE_OUTSIDE | tr::TABLE_PROBE_NULL, 0, 0) => false,
            (tr::TABLE_PROBE_BOUND, 1.., 1) => true,
            _ => return Err("probe_table_inconsistent_producer_branch"),
        };
        Ok(Self { branch, index, slot, passed: registered })
    }

    fn record(self, watch: impl Watch) {
        let in_range = self.branch != tr::TABLE_PROBE_OUTSIDE;
        watch.exact(R::TableIndexRejected, in_range, Some(self.index.into()));
        if in_range {
            watch.record(R::TableNullSelected, 1, Outcome::Exact(self.passed), Some(self.slot.into()),
                (!self.passed).then_some("image_table_entry"));
        } else {
            watch.record(R::TableNullSelected, 1, Outcome::NotApplicable("image_table_index_out_of_range"), None, None);
        }
    }
}

#[derive(Default)]
pub(in crate::gpu::native_frame) struct Queue {
    jobs: Vec<(At, Job)>,
    attempts: usize,
}

impl Queue {
    /// The commands whose job has not run (their checks stay unfolded until `finish`).
    pub(in crate::gpu::native_frame) fn pending(&self) -> impl Iterator<Item = At> + '_ {
        self.jobs.iter().map(|&(at, _)| at)
    }

    pub(in crate::gpu::native_frame) fn can_enqueue(&self) -> bool {
        self.attempts < MAX_JOBS
    }

    pub(in crate::gpu::native_frame) fn enqueue(&mut self, at: At, job: Result<Job, &'static str>) {
        if self.can_enqueue() {
            self.attempts += 1;
            if let Ok(job) = job {
                self.jobs.push((at, job));
            }
        }
    }

    pub(in crate::gpu::native_frame) fn finish(self, fenced: bool, scope: &mut super::Scope) {
        if self.jobs.is_empty() { return; }
        let results = if fenced {
            run(self.jobs.iter().map(|(_, job)| job))
        } else {
            vec![Err(NOT_FENCED); self.jobs.len()]
        };
        for ((at, job), result) in self.jobs.into_iter().zip(results) {
            match result {
                Ok(rows) => {
                    scope.table_probe_complete(at, job.resource);
                    let capture = super::Capture::new(at, scope, 0);
                    (&capture).stage("compute");
                    (&capture).resource(job.resource);
                    for row in rows {
                        (&capture).row(row.index.into());
                        row.record(&capture);
                    }
                }
                Err(why) => scope.table_probe_unavailable(at, why),
            }
        }
    }
}

struct Buffer<'a> {
    c: &'a device::Ctx,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    ptr: *mut u32,
}

impl<'a> Buffer<'a> {
    fn new(c: &'a device::Ctx, words: usize) -> Result<Self, &'static str> {
        let (buffer, memory, ptr) = c.host_buffer((words * 4) as u64, vk::BufferUsageFlags::STORAGE_BUFFER)
            .map_err(|_| "probe_table_host_buffer_failed")?;
        Ok(Self { c, buffer, memory, ptr: ptr.cast() })
    }
}

impl Drop for Buffer<'_> {
    fn drop(&mut self) {
        if !hostlife::free_allowed() { return; }
        unsafe {
            self.c.device.unmap_memory(self.memory);
            self.c.device.destroy_buffer(self.buffer, None);
            self.c.device.free_memory(self.memory, None);
        }
    }
}

struct Prepared<'a> {
    input: Buffer<'a>,
    output: Buffer<'a>,
    pipeline: vk::Pipeline,
    set: vk::DescriptorSet,
    groups: [u32; 3],
    invocations: u32,
}

impl Prepared<'_> {
    fn read(&self) -> Result<Vec<ResultRow>, &'static str> {
        let words = unsafe { std::slice::from_raw_parts(self.output.ptr, RESULT_WORDS) };
        let count = words[0];
        if count > tr::TABLE_PROBE_SLOTS { return Err(OVERFLOW); }
        if count != self.invocations { return Err(PARTIAL); }
        words[1..1 + (count * tr::TABLE_PROBE_WORDS) as usize].chunks_exact(tr::TABLE_PROBE_WORDS as usize)
            .map(ResultRow::read).collect()
    }
}

impl Drop for Prepared<'_> {
    fn drop(&mut self) {
        if hostlife::free_allowed() {
            unsafe { self.input.c.device.destroy_pipeline(self.pipeline, None) };
        }
    }
}

struct Batch<'a> {
    c: &'a device::Ctx,
    empty: vk::DescriptorSetLayout,
    output: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    descriptors: vk::DescriptorPool,
    commands: vk::CommandPool,
    fence: vk::Fence,
}

impl<'a> Batch<'a> {
    fn new(c: &'a device::Ctx) -> Result<Self, &'static str> {
        let mut b = Self { c, empty: vk::DescriptorSetLayout::null(), output: vk::DescriptorSetLayout::null(),
            layout: vk::PipelineLayout::null(), descriptors: vk::DescriptorPool::null(), commands: vk::CommandPool::null(),
            fence: vk::Fence::null() };
        let d = &c.device;
        let bindings = [vk::DescriptorSetLayoutBinding::default().binding(0).descriptor_count(1)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER).stage_flags(vk::ShaderStageFlags::COMPUTE)];
        let push = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).size(bindless::PUSH_BYTES)];
        let sizes = [vk::DescriptorPoolSize::default().ty(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(MAX_JOBS as u32)];
        unsafe {
            b.empty = d.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default(), None)
                .map_err(vk_lost("vkCreateDescriptorSetLayout")).map_err(|_| "probe_table_set_layout_failed")?;
            b.output = d.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings), None)
                .map_err(vk_lost("vkCreateDescriptorSetLayout")).map_err(|_| "probe_table_set_layout_failed")?;
            let sets = [b.empty, b.output];
            b.layout = d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&sets).push_constant_ranges(&push), None)
                .map_err(vk_lost("vkCreatePipelineLayout")).map_err(|_| "probe_table_pipeline_layout_failed")?;
            b.descriptors = d.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(MAX_JOBS as u32).pool_sizes(&sizes), None)
                .map_err(vk_lost("vkCreateDescriptorPool")).map_err(|_| "probe_table_descriptor_pool_failed")?;
            b.commands = d.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(c.queue_family)
                .flags(vk::CommandPoolCreateFlags::TRANSIENT), None)
                .map_err(vk_lost("vkCreateCommandPool")).map_err(|_| "probe_table_command_pool_failed")?;
            b.fence = d.create_fence(&vk::FenceCreateInfo::default(), None)
                .map_err(vk_lost("vkCreateFence")).map_err(|_| "probe_table_fence_create_failed")?;
        }
        Ok(b)
    }

    fn prepare(&self, job: &Job) -> Result<Prepared<'a>, &'static str> {
        let c = self.c;
        let d = &c.device;
        if (0..3).any(|axis| job.groups[axis] > c.limits.max_compute_work_group_count[axis]
            || job.spec.cs_local_size[axis] > c.limits.max_compute_work_group_size[axis])
            || job.spec.cs_local_size.iter().product::<u32>() > c.limits.max_compute_work_group_invocations
            || RESULT_WORDS as u32 * 4 > c.limits.max_storage_buffer_range
        {
            return Err("probe_table_launch_device_limit");
        }
        let compiled = tr::translate_private_table_probe(&job.code, &job.plan, &job.spec, c.subgroup_size)
            .map_err(|_| "probe_table_shader_envelope_unproved")?;
        if !compiled.bindings.iter().any(|b| matches!(b.kind, BindingKind::Debug) && b.binding == 0)
            || compiled.bindings.iter().any(|b| match b.kind {
                BindingKind::Debug => b.binding != 0,
                BindingKind::SgprData | BindingKind::Address(_) => b.binding != u32::MAX,
                BindingKind::ImageArray(_) => false,
                _ => true,
            })
        {
            return Err("probe_table_private_bindings_unproved");
        }
        let offer = crate::gpu::offer::shader_current().ok_or("probe_table_device_offer_unavailable")?;
        if offer.module_missing(&compiled.spirv).is_some() {
            return Err("probe_table_shader_capability_unavailable");
        }
        let input = Buffer::new(c, job.block.len())?;
        let output = Buffer::new(c, RESULT_WORDS)?;
        unsafe {
            std::ptr::copy_nonoverlapping(job.block.as_ptr(), input.ptr, job.block.len());
            output.ptr.write_bytes(0, RESULT_WORDS);
        }
        let sets = [self.output];
        let allocation = vk::DescriptorSetAllocateInfo::default().descriptor_pool(self.descriptors).set_layouts(&sets);
        let set = unsafe { d.allocate_descriptor_sets(&allocation).map_err(vk_lost("vkAllocateDescriptorSets")) }
            .map_err(|_| "probe_table_descriptor_set_failed")?[0];
        let info = [vk::DescriptorBufferInfo::default().buffer(output.buffer).range((RESULT_WORDS * 4) as u64)];
        let writes = [vk::WriteDescriptorSet::default().dst_set(set).dst_binding(0)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&info)];
        unsafe { d.update_descriptor_sets(&writes, &[]) };
        let module = unsafe { d.work_shader_module(&vk::ShaderModuleCreateInfo::default().code(&compiled.spirv), None, Site::Direct) }
            .map_err(|_| "probe_table_shader_module_failed")?;
        let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
        let info = [vk::ComputePipelineCreateInfo::default().layout(self.layout).stage(stage)];
        let pipelines = unsafe { d.work_compute_pipelines(vk::PipelineCache::null(), &info, None, Site::Direct) };
        unsafe { d.destroy_shader_module(module, None) };
        let pipeline = pipelines.map_err(|(partial, _)| {
            for pipeline in partial { unsafe { d.destroy_pipeline(pipeline, None) }; }
            "probe_table_pipeline_failed"
        })?[0];
        Ok(Prepared { input, output, pipeline, set, groups: job.groups, invocations: job.invocations })
    }

    fn run(&self, jobs: &[Result<Prepared<'a>, &'static str>]) -> Result<(), &'static str> {
        let d = &self.c.device;
        unsafe {
            let allocation = vk::CommandBufferAllocateInfo::default().command_pool(self.commands).command_buffer_count(1);
            let cmd = d.allocate_command_buffers(&allocation)
                .map_err(vk_lost("vkAllocateCommandBuffers")).map_err(|_| "probe_table_command_allocation_failed")?[0];
            d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))
                .map_err(vk_lost("vkBeginCommandBuffer")).map_err(|_| "probe_table_begin_failed")?;
            for job in jobs.iter().filter_map(|job| job.as_ref().ok()) {
                let point = vk::PipelineBindPoint::COMPUTE;
                d.cmd_bind_pipeline(cmd, point, job.pipeline);
                d.cmd_bind_descriptor_sets(cmd, point, self.layout, tr::PUSH_SET, &[job.set], &[]);
                let mut push = [0; bindless::PUSH_BYTES as usize];
                let at = tr::push_sgpr_addr_offset(tr::Stage::Compute) as usize;
                push[at..at + 8].copy_from_slice(&self.c.buffer_address(job.input.buffer).to_le_bytes());
                d.cmd_push_constants(cmd, self.layout, vk::ShaderStageFlags::COMPUTE, 0, &push);
                let [x, y, z] = job.groups;
                d.cmd_dispatch(cmd, x, y, z);
            }
            // Vulkan synchronization: the shader-write/host-read memory
            // dependency makes coherent result writes visible after the fence.
            let after = [vk::MemoryBarrier2::default().src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .src_access_mask(vk::AccessFlags2::SHADER_WRITE).dst_stage_mask(vk::PipelineStageFlags2::HOST)
                .dst_access_mask(vk::AccessFlags2::HOST_READ)];
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&after));
            d.end_command_buffer(cmd).map_err(vk_lost("vkEndCommandBuffer")).map_err(|_| "probe_table_end_failed")?;
            let buffers = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
            let submits = [vk::SubmitInfo2::default().command_buffer_infos(&buffers)];
            let queue = self.c.queue.lock();
            d.queue_submit2(*queue, &submits, self.fence)
                .map_err(vk_lost("vkQueueSubmit2")).map_err(|_| "probe_table_submit_failed")?;
            if d.wait_for_fences(&[self.fence], true, u64::MAX).map_err(vk_lost("vkWaitForFences")).is_err() {
                if d.queue_wait_idle(*queue).map_err(vk_lost("vkQueueWaitIdle")).is_err() && hostlife::free_allowed() {
                    return Err("probe_table_completion_unconfirmed");
                }
                return Err("probe_table_fence_failed");
            }
        }
        Ok(())
    }
}

impl Drop for Batch<'_> {
    fn drop(&mut self) {
        if !hostlife::free_allowed() { return; }
        let d = &self.c.device;
        unsafe {
            d.destroy_fence(self.fence, None);
            d.destroy_command_pool(self.commands, None);
            d.destroy_descriptor_pool(self.descriptors, None);
            d.destroy_pipeline_layout(self.layout, None);
            d.destroy_descriptor_set_layout(self.output, None);
            d.destroy_descriptor_set_layout(self.empty, None);
        }
    }
}

fn run<'a>(jobs: impl ExactSizeIterator<Item = &'a Job>) -> Vec<Result<Vec<ResultRow>, &'static str>> {
    use std::sync::atomic::{AtomicBool, Ordering};
    static UNCONFIRMED: AtomicBool = AtomicBool::new(false);
    let count = jobs.len();
    let Some(c) = device::try_ctx() else { return vec![Err("probe_table_device_unavailable"); count] };
    if !c.device_addresses || device::bindless_missing().is_some() {
        return vec![Err("probe_table_device_offer_unavailable"); count];
    }
    if UNCONFIRMED.load(Ordering::Acquire) {
        return vec![Err("probe_table_completion_unconfirmed"); count];
    }
    let batch = match Batch::new(c) {
        Ok(batch) => batch,
        Err(why) => return vec![Err(why); count],
    };
    let prepared: Vec<_> = jobs.map(|job| batch.prepare(job)).collect();
    if prepared.iter().any(Result::is_ok) && let Err(why) = batch.run(&prepared) {
        if why == "probe_table_completion_unconfirmed" {
            UNCONFIRMED.store(true, Ordering::Release);
            // Devices may still be using those private objects. Admit no
            // further batch while completion is unconfirmed.
            std::mem::forget(prepared);
            std::mem::forget(batch);
        }
        return vec![Err(why); count];
    }
    prepared.into_iter().map(|job| job.and_then(|job| job.read())).collect()
}

#[cfg(test)]
pub(in crate::gpu::native_frame) fn witness_table_entry(watch: impl Watch) -> (bool, bool) {
    use crate::gpu::native_frame::bindless::TableLayout;

    let op = |table: &[(u16, &str)], name| u32::from(table.iter().find(|(_, op)| op.split('/').next() == Some(name)).unwrap().0);
    // AMD RDNA2 ISA SMEM and MIMG. The native program shifts a user SGPR
    // by five to get the offset of a 32-byte T#. image_load is the only
    // consumer of the loaded T#. The private result comes from table_entry.
    let words = [
        (2 << 30) | (op(rdna::tables::SOP2, "s_lshl_b32") << 23) | (2 << 16) | (133 << 8) | 2,
        0xf40c_0200, 0x0400_0000, 0xbf8c_c07f,
        (0x3c << 26) | (op(rdna::tables::MIMG, "image_load") << 18) | (15 << 8) | (1 << 3),
        (4 << 8) | (2 << 16), 0xbf81_0000,
    ];
    let code = rdna::decode_native_program(&words).unwrap();
    let plan = rdna::analysis::analyze_native(&code, 8, 0, &Default::default());
    let res = plan.resources.iter().position(|r| r.kind == ResKind::ImageTable).expect("native table plan");
    let layout = TableLayout::of(&plan, &[], res);
    let fixed = tr::IMAGE_TABLE_LEN;
    let cases = [
        (0, 0, 0, tr::NumClass::Float, tr::TABLE_PROBE_OUTSIDE),
        (0, 1, 0, tr::NumClass::Float, tr::TABLE_PROBE_NULL),
        (0, 1, 1, tr::NumClass::Float, tr::TABLE_PROBE_BOUND),
        (fixed - 1, fixed, 37, tr::NumClass::Float, tr::TABLE_PROBE_BOUND),
        (fixed, fixed + 1, 0, tr::NumClass::Any, tr::TABLE_PROBE_NULL),
        (fixed, fixed + 1, 19, tr::NumClass::Any, tr::TABLE_PROBE_BOUND),
        (fixed + 1, fixed + 1, 0, tr::NumClass::Any, tr::TABLE_PROBE_OUTSIDE),
        (u32::MAX >> 5, fixed + 1, 0, tr::NumClass::Any, tr::TABLE_PROBE_OUTSIDE),
    ];
    let mut jobs = Vec::new();
    for (index, len, slot, class, _) in cases {
        let mut block = vec![0; tr::sgpr_data_dwords_bindless(&plan) as usize];
        block[2] = index;
        let extent = layout.reserve(&mut block, len as usize);
        if index < len {
            let class = if class == tr::NumClass::Any && slot != 0 { 2 << tr::TABLE_CLASS_SHIFT } else { 0 };
            block[layout.entries(extent).at(index as usize)] = class | slot;
        }
        let regs = ComputeRegs { rsrc1: 0, rsrc2: 8 << 1, num_thread: [8, 1, 1] };
        let spec = ResSpec::Image { dim: tr::ImageDim::D2, class, depth: false };
        jobs.push(Job::new(code.clone(), &plan, regs, false, [2, 1, 1], &block, spec).unwrap());
    }
    let mut seen = 0u32;
    let results = run(jobs.iter());
    for ((index, _, slot, _, branch), result) in cases.into_iter().zip(results) {
        let result = result.expect("fenced native table probe");
        assert_eq!(result.len(), 16);
        for row in result {
            assert_eq!((row.index, row.slot, row.branch), (index, slot, branch));
            seen |= 1 << row.branch;
            row.record(watch);
        }
    }
    let has = |branch| seen & (1u32 << branch) != 0;
    (has(tr::TABLE_PROBE_OUTSIDE) && has(tr::TABLE_PROBE_NULL),
     has(tr::TABLE_PROBE_NULL) && has(tr::TABLE_PROBE_BOUND))
}
