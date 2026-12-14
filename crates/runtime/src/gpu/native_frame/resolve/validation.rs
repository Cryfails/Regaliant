//! Positive evidence for a GPU-selected binding. The resolver writes one
//! outcome per required input. A bounded indirect command reads the resulting
//! launch record, and publication reads the same decision after completion.
//! Neither success path depends on the shared diagnostic ring.

use crate::gpu::native_frame::hostlife::{vk_lost, vk_lost_pair};
use ash::vk;
use rdna::kernels;
use rspirv::{
    binary::Assemble,
    dr::{self, Builder, Operand},
    spirv,
};
use std::{collections::HashMap, sync::OnceLock};

use super::{encode, guard_bindings, DeviceRuns, Job, Kind, Resolver, BUFFER_BYTES, MAX_JOBS};
use super::super::{
    bindless::{Key, LookupTable, Purpose, Table, KEY_ENTRY_DWORDS},
    live_ring::LookupResults,
    resource::{
        BindingProof, Input, LookupResult, LookupTicket, LookupValidation, Operation, QueueOrder,
        RecordedWrite, TableVersion,
    },
};
use crate::gpu::vk::ctx;

const HEADER_WORDS: usize = 5;
const ARG_WORDS: usize = 5; // Largest of the three Vulkan indirect argument records.
const ARGS_IN: usize = HEADER_WORDS;
const ARGS_OUT: usize = ARGS_IN + ARG_WORDS;
pub(crate) const SLOT_WORDS: usize = ARGS_OUT + ARG_WORDS;
/// Zero means unwritten. Other values use the existing resolver refusal codes.
pub(crate) use rdna::kernels::RESOLVE_LOOKUP_SUCCESS as SUCCESS;

pub(crate) fn result_header(words: &[u32]) -> Option<[u32; HEADER_WORDS]> {
    words.get(..HEADER_WORDS)?.try_into().ok()
}

#[derive(Clone, Copy)]
pub(crate) enum IndirectKind {
    Dispatch,
    Draw,
    DrawIndexed,
}

impl IndirectKind {
    fn work_words(self) -> usize {
        match self {
            Self::Dispatch => 3,
            Self::Draw | Self::DrawIndexed => 2,
        }
    }

    fn argument_record(self) -> (u32, u32, u32) {
        use kernels::*;
        let draw_flags = ARGS_ZERO_VERTEX | ARGS_ZERO_INSTANCE | ARGS_ADD_VERTEX;
        match self {
            Self::Dispatch => (ARGS_FORM_DISPATCH, 12, ARGS_THREAD_DIMS | ARGS_TAIL_WORD),
            Self::Draw => (ARGS_FORM_DRAW, 16, draw_flags),
            Self::DrawIndexed => (ARGS_FORM_INDEXED, 20, draw_flags),
        }
    }
}

pub(crate) enum GuardArgs {
    Dispatch([u32; 3]),
    Draw([u32; 4]),
    DrawIndexed([u32; 5]),
    /// I supplies the recorded, bounded argument-copy job and includes its
    /// outcome in the required inputs. G validates index and instance bounds.
    Resolved {
        kind: IndirectKind,
        binding: u32,
    },
}

impl GuardArgs {
    fn parts(&self) -> (IndirectKind, &[u32]) {
        match self {
            Self::Dispatch(words) => (IndirectKind::Dispatch, words),
            Self::Draw(words) => (IndirectKind::Draw, words),
            Self::DrawIndexed(words) => (IndirectKind::DrawIndexed, words),
            Self::Resolved { kind, .. } => (*kind, &[]),
        }
    }
}

/// Records one command's resolver jobs with private outcome destinations.
/// A missing job leaves zero. Reject two jobs targeting the same outcome.
pub(crate) struct GuardWrites {
    address: u64,
    written: Vec<bool>,
    args_binding: Option<u32>,
    kind: IndirectKind,
    max_dispatch: [u32; 3],
    first_instance: bool,
    recorded: bool,
    recording: Option<(vk::CommandBuffer, LookupTicket)>,
}

impl GuardWrites {
    pub(crate) fn new(
        address: u64,
        required: usize,
        args_binding: Option<u32>,
        kind: IndirectKind,
        max_dispatch: [u32; 3],
        first_instance: bool,
    ) -> Self {
        Self {
            address,
            written: vec![false; required],
            args_binding,
            kind,
            max_dispatch,
            first_instance,
            recorded: false,
            recording: None,
        }
    }

    pub(crate) fn encode_binding(
        &mut self,
        binding: u32,
        job: &mut [u32],
    ) -> Result<(), &'static str> {
        if Some(binding) == self.args_binding {
            return Err("lookup_arguments_require_own_outcome");
        }
        let valid = matches!(job.first_chunk::<6>(), Some([kind, words, _, _, _, out2]) if
            (*kind, *words) == (kernels::JOB_BUFFER, 4)
            || (*kind, *words) == (kernels::JOB_IMAGE, 8)
            || (*kind, *words) == (kernels::JOB_SAMPLER, 4)
            || ((*kind, *words) == (kernels::JOB_LOAD, 1) && *out2 != 0));
        if !valid {
            return Err("lookup_invalid_job");
        }
        if job[0] == kernels::JOB_SAMPLER
            && !job.get(7).is_some_and(|&purpose| {
                purpose == Purpose::Sampler as u32 || purpose == Purpose::CompareSampler as u32
            })
        {
            return Err("lookup_sampler_purpose_unproven");
        }
        self.encode(binding, job)
    }

    fn encode(&mut self, binding: u32, job: &mut [u32]) -> Result<(), &'static str> {
        let written = self
            .written
            .get_mut(binding as usize)
            .ok_or("lookup_binding_out_of_range")?;
        if *written {
            return Err("lookup_outcome_already_encoded");
        }
        let address = self.address + 4 * (SLOT_WORDS as u64 + u64::from(binding));
        kernels::set_resolve_lookup_outcome(job, address)?;
        *written = true;
        Ok(())
    }

    /// I supplies an ordered source and draw/index limits. The destination
    /// and its outcome are both assigned here. The kernel validates the
    /// record's words before its result can authorize indirect execution.
    pub(crate) fn encode_arguments(&mut self, job: &mut [u32]) -> Result<(), &'static str> {
        use kernels::*;
        let binding = self
            .args_binding
            .ok_or("lookup_unexpected_device_arguments")?;
        let (form, bytes, allowed_flags) = self.kind.argument_record();
        let at = |word| word as usize;
        if job.len() != at(RESOLVE_JOB_DWORDS)
            || job[0] != JOB_ARGS
            || job[1] != 0
            || job[at(ARGS_FORM)] != form
            || job[at(ARGS_COUNT)] != 1
            || job[at(ARGS_FLAGS)] & !allowed_flags != 0
        {
            return Err("lookup_unproven_device_arguments");
        }
        let source = u64::from(job[at(ARGS_SRC)]) | (u64::from(job[at(ARGS_SRC) + 1]) << 32);
        let valid_span =
            |addr: u64, len| addr != 0 && addr % 4 == 0 && addr.checked_add(len).is_some();
        if !valid_span(source, u64::from(bytes)) {
            return Err("lookup_unproven_device_arguments");
        }
        if form == ARGS_FORM_DISPATCH && job[at(ARGS_LOCAL)..][..3].contains(&0) {
            return Err("lookup_unproven_device_arguments");
        }
        if form == ARGS_FORM_DISPATCH && job[at(ARGS_FLAGS)] & ARGS_TAIL_WORD != 0 {
            let tail =
                u64::from(job[at(ARGS_TAIL_DST)]) | (u64::from(job[at(ARGS_TAIL_DST) + 1]) << 32);
            if !valid_span(tail, 4) {
                return Err("lookup_unproven_device_arguments");
            }
        }
        self.encode(binding, job)?;
        let address = self.address + 4 * ARGS_IN as u64;
        job[2] = address as u32;
        job[3] = (address >> 32) as u32;
        job[at(ARGS_DST_STRIDE)] = bytes;
        if form == ARGS_FORM_DISPATCH {
            for (limit, device_limit) in job[at(ARGS_LIMITS)..][..3]
                .iter_mut()
                .zip(self.max_dispatch)
            {
                *limit = (*limit).min(device_limit);
            }
        } else if !self.first_instance {
            job[at(ARGS_FLAGS)] |= ARGS_ZERO_INSTANCE;
        }
        Ok(())
    }

    /// Record one resolver dispatch with one job per required input in ticket
    /// order. Table jobs read only the entries pinned in this snapshot.
    /// The ordinary resolver's mutable table and job batching are bypassed.
    ///
    /// Safety: The caller has ordered and retained the job's source memory,
    /// destination blocks and table resources for this recording. The CB is
    /// recording outside rendering, and the resolver's arena is owned by it.
    pub(crate) unsafe fn record_jobs(
        &mut self,
        resolver: &mut Resolver,
        jobs: &[Job],
        runs: &DeviceRuns,
        table: Option<&LookupTable>,
        ring: u64,
    ) -> Result<(), &'static str> {
        if self.recorded || jobs.len() != self.written.len() || jobs.len() > MAX_JOBS || ring == 0 {
            return Err("lookup_job_set_unproven");
        }
        let (cb, ticket) = self.recording.as_ref().ok_or("lookup_guard_not_recorded")?;
        let cb = *cb;
        let seq = ticket.consumer.at.seq as u32;
        let queue = ticket.consumer.at.queue;
        let required = ticket.required;
        let table_words = match table {
            Some(table) => table.words_for(ticket.resolver, ticket.consumer, &ticket.tables)?,
            None if ticket.tables.is_empty() && jobs.iter().all(|job| !matches!(job.kind, Kind::Image | Kind::Sampler)) => &[],
            None => return Err("lookup_table_selection_changed"),
        };
        let c = ctx();
        let groups = required.div_ceil(kernels::RESOLVE_LOCAL_SIZE);
        if groups > self.max_dispatch[0] {
            return Err("lookup_capacity");
        }
        let words = kernels::RESOLVE_HEADER_DWORDS as usize + jobs.len() * kernels::RESOLVE_JOB_DWORDS as usize;
        let bytes = (words * 4) as u64;
        let header = resolver.at.next_multiple_of(16);
        let table_offset = (header + bytes).next_multiple_of(16);
        let end = table_offset + std::mem::size_of_val(table_words) as u64;
        if end > BUFFER_BYTES {
            return Err("lookup_capacity");
        }
        let mut encoded = Vec::with_capacity(words);
        encoded.extend([groups, 1, 1, required]);
        for (index, job) in jobs.iter().enumerate() {
            let block = if job.kind == Kind::Args {
                0 // encode_arguments assigns the private destination below.
            } else {
                if job.block.0 == vk::Buffer::null() {
                    return Err("lookup_block_unavailable");
                }
                let address = c.buffer_address(job.block.0);
                address.checked_add(job.block.1)
                    .filter(|end| address != 0 && end.is_multiple_of(4))
                    .ok_or("lookup_block_unavailable")?
            };
            let mut record = encode(job, block, seq, queue)?;
            if Some(index as u32) == self.args_binding {
                self.encode_arguments(&mut record)?;
            } else {
                self.encode_binding(index as u32, &mut record)?;
            }
            encoded.extend(record);
        }
        let (pipe, layout) = resolver_pipeline()?;
        let (buffer, base, mapped) = resolver.job_area()?;
        let runs_addr = resolver.upload_runs(cb, runs)?;
        let keys = if table_words.is_empty() { 0 } else { base + table_offset };
        let header_addr = base + header;
        let push = [
            header_addr as u32, (header_addr >> 32) as u32, 0, ring as u32, (ring >> 32) as u32,
            0, 0, runs_addr as u32, (runs_addr >> 32) as u32, resolver.runs_len,
            keys as u32, (keys >> 32) as u32, (table_words.len() / KEY_ENTRY_DWORDS) as u32, 0,
        ];
        let before = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_READ | vk::AccessFlags2::SHADER_STORAGE_WRITE)];
        unsafe {
            mapped.add(header as usize).cast::<u32>().copy_from_nonoverlapping(encoded.as_ptr(), encoded.len());
            mapped.add(table_offset as usize).cast::<u32>().copy_from_nonoverlapping(table_words.as_ptr(), table_words.len());
            let push = std::slice::from_raw_parts(push.as_ptr().cast(), std::mem::size_of_val(&push));
            c.device.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&before));
            c.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe);
            c.device.cmd_push_constants(cb, layout, vk::ShaderStageFlags::COMPUTE, 0, push);
            c.device.cmd_dispatch_indirect(cb, buffer, header);
        }
        resolver.at = end;
        resolver.close_batch();
        self.recorded = true;
        Ok(())
    }
}

pub(crate) struct GuardedIndirect {
    cb: vk::CommandBuffer,
    ticket: LookupTicket,
    buffer: vk::Buffer,
    offset: u64,
    kind: IndirectKind,
}

pub(crate) type SharedLookup = std::sync::Arc<parking_lot::Mutex<LookupBuffer>>;

pub(crate) struct GuardedWork {
    pub storage: SharedLookup,
    pub proof: BindingProof,
    pub indirect: GuardedIndirect,
}

pub(crate) struct DeferredLookup {
    pub storage: SharedLookup,
    pub ticket: LookupTicket,
    pub writes: Vec<RecordedWrite>,
}

/// Open a lookup on a lane's resolver and transfer its ticket to the batch
/// completion service, including a failed recording that may own GPU memory.
#[allow(clippy::too_many_arguments)]
pub(in crate::gpu::native_frame) fn guard_work(
    slot: &mut Option<SharedLookup>, resolver: &mut Resolver, io: &mut super::super::issue::seam::Io<'_>,
    cb: vk::CommandBuffer, resolver_op: Operation, consumer: Operation, args: GuardArgs,
    inputs: &[Input], bindings: &[(Key, TableVersion)], jobs: &[Job], runs: &DeviceRuns, ring: u64,
) -> Result<GuardedWork, &'static str> {
    if slot.is_none() {
        let shader_int64 = crate::gpu::vk::float_facts().shader & crate::gpu::spirv_code::FloatFacts::INT64 != 0;
        let features = vk::PhysicalDeviceFeatures::default().shader_int64(shader_int64);
        *slot = Some(std::sync::Arc::new(parking_lot::Mutex::new(unsafe { LookupBuffer::create(16384, &features)? })));
    }
    let storage = slot.as_ref().expect("lookup storage allocated").clone();
    let order = io.arena.queue_order()?;
    let result = {
        let mut tables = super::super::bindless::table().map_err(|_| "lookup_table_unavailable")?;
        unsafe {
            record_guarded_bindings(&mut storage.lock(), resolver, cb, resolver_op, consumer,
                args, inputs, bindings, &mut tables, order, jobs, runs, ring)
        }
    };
    match result {
        Ok((proof, indirect)) => {
            let BindingProof::Dynamic(ticket) = &proof else { return Err("lookup_wrong_consumer") };
            io.rec.defer_lookup(DeferredLookup { storage: storage.clone(), ticket: ticket.clone(), writes: Vec::new() })?;
            Ok(GuardedWork { storage, proof, indirect })
        }
        Err((why, ticket)) => {
            if let Some(ticket) = ticket {
                io.rec.defer_lookup(DeferredLookup { storage, ticket, writes: Vec::new() })?;
            }
            Err(why)
        }
    }
}

impl GuardedIndirect {
    /// Caller rebinds the consumer's compute state after the guard or
    /// opens the draw's rendering scope. An indirect draw does not guard
    /// attachment clears and resolves. G records those as separate effects.
    ///
    /// SAFETY: The caller must use the same recording and provide the valid
    /// pipeline, resource bindings, and rendering scope for this command.
    pub(crate) unsafe fn record(
        self,
        storage: &mut LookupBuffer,
        cb: vk::CommandBuffer,
        consumer: Operation,
    ) -> Result<(), &'static str> {
        if cb != self.cb || consumer != self.ticket.consumer || self.buffer != storage.buffer {
            return Err("lookup_wrong_consumer");
        }
        storage.result(&self.ticket)?;
        let device = &ctx().device;
        unsafe {
            match self.kind {
                IndirectKind::Dispatch => {
                    device.cmd_dispatch_indirect(cb, self.buffer, self.offset)
                }
                IndirectKind::Draw => device.cmd_draw_indirect(cb, self.buffer, self.offset, 1, 16),
                IndirectKind::DrawIndexed => {
                    device.cmd_draw_indexed_indirect(cb, self.buffer, self.offset, 1, 20)
                }
            }
        }
        storage.recorded.insert(self.ticket.generation, self.kind);
        Ok(())
    }
}

/// One bounded coherent buffer for a recording queue. B drains the exact
/// batch and cancels discarded command buffers before dropping this storage.
pub(crate) struct LookupBuffer {
    pipeline: vk::Pipeline,
    layout: vk::PipelineLayout,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    mapped: *mut u32,
    address: u64,
    max_dispatch: [u32; 3],
    first_instance: bool,
    results: LookupResults,
    recorded: HashMap<u64, IndirectKind>,
}

// SAFETY: the mapping is owned by this buffer. The sole recorder initializes
// disjoint reserved slots, and reads a slot only after its device batch ends.
unsafe impl Send for LookupBuffer {}

impl LookupBuffer {
    /// T supplies the features that were enabled for this device.
    ///
    /// SAFETY: the owner must drain submitted slots and discard all unsubmitted
    /// recordings using this buffer before dropping it.
    pub(crate) unsafe fn create(
        words: usize,
        enabled: &vk::PhysicalDeviceFeatures,
    ) -> Result<Self, &'static str> {
        let c = ctx();
        if !c.device_addresses || enabled.shader_int64 == 0 {
            return Err("gpu_lookup_validation_unavailable");
        }
        let bytes = words
            .checked_mul(4)
            .filter(|_| words > SLOT_WORDS)
            .ok_or("lookup_capacity")? as u64;
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::INDIRECT_BUFFER
            | vk::BufferUsageFlags::TRANSFER_DST;
        let (buffer, memory, mapped) = c
            .host_buffer(bytes, usage)
            .map_err(|_| "lookup_buffer_unavailable")?;
        let address = c.buffer_address(buffer);
        let create = if address == 0 || address.checked_add(bytes).is_none() {
            Err("lookup_buffer_unavailable")
        } else {
            let code = shader().map_err(|_| "lookup_guard_shader");
            code.and_then(|code| create_pipeline(&code, PUSH_BYTES))
        };
        match create {
            Ok((pipeline, layout)) => Ok(Self {
                pipeline,
                layout,
                buffer,
                memory,
                address,
                mapped: mapped.cast(),
                max_dispatch: c.limits.max_compute_work_group_count,
                first_instance: enabled.draw_indirect_first_instance != 0,
                results: LookupResults::new(words),
                recorded: HashMap::new(),
            }),
            Err(why) => {
                unsafe { destroy_buffer(buffer, memory) };
                Err(why)
            }
        }
    }

    /// Read only after the recorded resolver and guarded consumer batch
    /// completes. A flip, submission, or diagnostic drain is insufficient.
    pub(crate) fn collect(
        &mut self,
        ticket: &LookupTicket,
        order: &dyn QueueOrder,
    ) -> Result<(), &'static str> {
        let Some(words) = self.results.ready_words(ticket, order)? else {
            return Ok(());
        };
        let kind = self.recorded.get(&ticket.generation).ok_or("lookup_consumer_not_recorded")?;
        // SAFETY: the exact batch is complete and the guard recorded host
        // visibility. This slot stays reserved for this ticket.
        let slot = unsafe { std::slice::from_raw_parts(self.mapped.add(words.start), SLOT_WORDS) };
        if slot[HEADER_WORDS - 1] == SUCCESS && slot[ARGS_OUT..][..kind.work_words()].contains(&0) {
            return Err("lookup_consumer_no_work");
        }
        self.results.finish(ticket, slot)
    }

    pub(crate) fn result(&self, ticket: &LookupTicket) -> Result<&LookupResult, &'static str> {
        self.results.result(ticket)
    }

    /// Pass the retained receipts to the normal publisher only after this
    /// command's guarded consumer finished. Pending or refused writes stay
    /// with the recorder, which keeps its original blockers on failure.
    pub(crate) fn publish_completed<T>(
        &mut self,
        ticket: &LookupTicket,
        order: &dyn QueueOrder,
        writes: &mut Vec<RecordedWrite>,
        publish: impl FnOnce(&mut Vec<RecordedWrite>, &dyn LookupValidation) -> Result<T, &'static str>,
    ) -> Result<T, &'static str> {
        if writes.is_empty() || writes.iter().any(|write| write.lookup() != Some(ticket)) {
            return Err("lookup_publication_ticket_mismatch");
        }
        let result = self.completed_result(ticket, order)?;
        publish(writes, result)
    }

    pub(crate) fn completed_result(
        &mut self, ticket: &LookupTicket, order: &dyn QueueOrder,
    ) -> Result<&LookupResult, &'static str> {
        self.collect(ticket, order)?;
        let result = self.result(ticket)?;
        BindingProof::Dynamic(ticket.clone()).permit(Some(result))?.check(ticket.consumer)?;
        Ok(result)
    }

    /// Called even for an incomplete device result, but only after B has
    /// retained the blocker or published the verified transaction.
    pub(crate) fn retire(
        &mut self,
        ticket: &LookupTicket,
        order: &dyn QueueOrder,
    ) -> Result<(), &'static str> {
        self.results.retire_completed(ticket, order)?;
        self.recorded.remove(&ticket.generation);
        Ok(())
    }

    /// SAFETY: the recorder must have discarded the command buffer and ruled
    /// out any submission of it. A split with submitted work needs retire.
    pub(crate) unsafe fn discard(&mut self, ticket: &LookupTicket) -> Result<(), &'static str> {
        unsafe { self.results.discard(ticket)? };
        self.recorded.remove(&ticket.generation);
        Ok(())
    }
}

unsafe fn destroy_buffer(buffer: vk::Buffer, memory: vk::DeviceMemory) {
    let device = &ctx().device;
    unsafe {
        device.unmap_memory(memory);
        device.destroy_buffer(buffer, None);
        device.free_memory(memory, None);
    }
}

impl Drop for LookupBuffer {
    fn drop(&mut self) {
        let device = &ctx().device;
        unsafe {
            device.destroy_pipeline(self.pipeline, None);
            device.destroy_pipeline_layout(self.layout, None);
            destroy_buffer(self.buffer, self.memory);
        }
    }
}

/// One command's adapter to the shared contract. The caller establishes the
/// table and producer edges and calls GuardWrites::record_jobs in the callback.
pub(crate) struct ResolverValidation<'a, F> {
    storage: &'a mut LookupBuffer,
    cb: vk::CommandBuffer,
    resolver: Operation,
    args: GuardArgs,
    record_resolver: Option<F>,
    indirect: Option<GuardedIndirect>,
    failed_recording: Option<LookupTicket>,
}

impl<'a, F: FnOnce(&mut GuardWrites) -> Result<(), &'static str>> ResolverValidation<'a, F> {
    pub(crate) fn new(
        storage: &'a mut LookupBuffer,
        cb: vk::CommandBuffer,
        resolver: Operation,
        args: GuardArgs,
        record_resolver: F,
    ) -> Self {
        Self {
            storage,
            cb,
            resolver,
            args,
            record_resolver: Some(record_resolver),
            indirect: None,
            failed_recording: None,
        }
    }

    pub(crate) fn into_indirect(self) -> Result<GuardedIndirect, &'static str> {
        self.indirect.ok_or("lookup_guard_not_recorded")
    }

    /// On a recorder error B keeps the refusal and takes this ticket to
    /// retire or discard the slot. The callback may have enqueued writes
    /// before it failed, so the range cannot be recycled immediately.
    pub(crate) fn failed_recording(&mut self) -> Option<LookupTicket> {
        self.failed_recording.take().or_else(|| self.indirect.take().map(|indirect| indirect.ticket))
    }
}

/// Select, retain and record a command's actual GPU-resolved bindings. The
/// returned proof goes on every write claim for this consumer. On error, a
/// returned ticket still owns a slot until the batch is complete or discarded.
///
/// Safety: The ordered inputs and table selection must cover all reachable
/// sources. The recording owns the resolver arena, its job destinations and
/// resource lifetimes. See GuardWrites::record_jobs and GuardedIndirect::record.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn record_guarded_bindings(
    lookup: &mut LookupBuffer,
    resolver: &mut Resolver,
    cb: vk::CommandBuffer,
    resolver_op: Operation,
    consumer: Operation,
    args: GuardArgs,
    inputs: &[Input],
    bindings: &[(Key, TableVersion)],
    tables: &mut Table,
    order: &dyn QueueOrder,
    jobs: &[Job],
    runs: &DeviceRuns,
    ring: u64,
) -> Result<(BindingProof, GuardedIndirect), (&'static str, Option<LookupTicket>)> {
    let table = if bindings.is_empty() {
        None
    } else {
        Some(tables.prepare_guarded_lookup(bindings, resolver_op, consumer).map_err(|why| (why, None))?)
    };
    let mut validation = ResolverValidation::new(lookup, cb, resolver_op, args, |guard: &mut GuardWrites| {
        unsafe { guard.record_jobs(resolver, jobs, runs, table.as_ref(), ring) }
    });
    match guard_bindings(consumer, inputs, bindings, order, tables, &mut validation) {
        Ok(proof) => Ok((proof, validation.into_indirect().map_err(|why| (why, None))?)),
        Err(why) => Err((why, validation.failed_recording())),
    }
}

impl<F: FnOnce(&mut GuardWrites) -> Result<(), &'static str>> LookupValidation
    for ResolverValidation<'_, F>
{
    fn guard(
        &mut self,
        consumer: Operation,
        inputs: &[Input],
        tables: &[TableVersion],
    ) -> Result<LookupTicket, &'static str> {
        let (kind, args) = self.args.parts();
        if !args.is_empty() && args[..kind.work_words()].contains(&0) {
            return Err("lookup_consumer_no_work");
        }
        let args_binding = match self.args {
            GuardArgs::Dispatch(groups)
                if groups
                    .into_iter()
                    .zip(self.storage.max_dispatch)
                    .any(|(requested, max)| requested > max) =>
            {
                return Err("indirect_groups_over_limit");
            }
            GuardArgs::Draw([_, _, _, instance])
            | GuardArgs::DrawIndexed([_, _, _, _, instance])
                if instance != 0 && !self.storage.first_instance =>
            {
                return Err(super::super::draw::refusal::INDIRECT_FIRST_INSTANCE_UNAVAILABLE);
            }
            GuardArgs::Resolved { binding, .. } => {
                if binding as usize >= inputs.len() {
                    return Err("lookup_unproven_device_arguments");
                }
                Some(binding)
            }
            _ => None,
        };
        if self.record_resolver.is_none() {
            return Err("lookup_guard_already_recorded");
        }
        let (ticket, start) =
            self.storage
                .results
                .reserve(self.resolver, consumer, inputs, tables)?;
        let record = self.record_resolver.take().expect("checked above");
        let words = SLOT_WORDS + inputs.len();
        let offset = 4 * start as u64;
        let address = self.storage.address + offset;
        // SAFETY: this fresh slot is held exclusively until the batch ends.
        unsafe {
            let slot = self.storage.mapped.add(start);
            slot.write_bytes(0, words);
            std::ptr::copy_nonoverlapping(args.as_ptr(), slot.add(ARGS_IN), args.len());
        }
        let mut writes = GuardWrites::new(
            address,
            inputs.len(),
            args_binding,
            kind,
            self.storage.max_dispatch,
            self.storage.first_instance,
        );
        writes.recording = Some((self.cb, ticket.clone()));
        let recorded = record(&mut writes).and_then(|()| {
            writes.recorded.then_some(()).ok_or("lookup_guard_jobs_not_recorded")
        });
        if let Err(why) = recorded {
            self.failed_recording = Some(ticket);
            return Err(why);
        }
        record_guard(
            self.storage,
            self.cb,
            offset,
            words as u64 * 4,
            address,
            &ticket,
            kind,
        );
        self.indirect = Some(GuardedIndirect {
            cb: self.cb,
            ticket: ticket.clone(),
            buffer: self.storage.buffer,
            offset: offset + 4 * ARGS_OUT as u64,
            kind,
        });
        Ok(ticket)
    }

    fn result(&self, ticket: &LookupTicket) -> Result<&LookupResult, &'static str> {
        self.storage.result(ticket)
    }
}

const PUSH_BYTES: u32 = 20;

fn resolver_pipeline() -> Result<(vk::Pipeline, vk::PipelineLayout), &'static str> {
    static PIPELINE: OnceLock<Result<(vk::Pipeline, vk::PipelineLayout), &'static str>> = OnceLock::new();
    *PIPELINE.get_or_init(|| create_pipeline(&kernels::desc_resolve_guarded(), kernels::RESOLVE_PC_DWORDS * 4))
}

pub(super) fn create_pipeline(code: &[u32], push_bytes: u32) -> Result<(vk::Pipeline, vk::PipelineLayout), &'static str> {
    let device = &ctx().device;
    let range = [vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::COMPUTE)
        .size(push_bytes)];
    unsafe {
        let module = device
            .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(code), None)
            .map_err(vk_lost("vkCreateShaderModule"))
            .map_err(|_| "lookup_guard_shader")?;
        let layout = device.create_pipeline_layout(
            &vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&range),
            None,
        ).map_err(vk_lost("vkCreatePipelineLayout"));
        let Ok(layout) = layout else {
            device.destroy_shader_module(module, None);
            return Err("lookup_guard_pipeline");
        };
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(c"main");
        let info = vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(layout);
        let created = device.create_compute_pipelines(vk::PipelineCache::null(), &[info], None)
            .map_err(vk_lost_pair("vkCreateComputePipelines"));
        device.destroy_shader_module(module, None);
        match created {
            Ok(pipelines) => Ok((pipelines[0], layout)),
            Err((pipelines, _)) => {
                for pipeline in pipelines.into_iter().filter(|p| *p != vk::Pipeline::null()) {
                    device.destroy_pipeline(pipeline, None);
                }
                device.destroy_pipeline_layout(layout, None);
                Err("lookup_guard_pipeline")
            }
        }
    }
}

fn record_guard(
    storage: &LookupBuffer,
    cb: vk::CommandBuffer,
    offset: u64,
    size: u64,
    address: u64,
    ticket: &LookupTicket,
    kind: IndirectKind,
) {
    let device = &ctx().device;
    let barrier = vk::BufferMemoryBarrier::default()
        .buffer(storage.buffer)
        .offset(offset)
        .size(size)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED);
    // The resolver writes both the guard inputs and the consumer's binding
    // blocks. The latter are read by graphics as well as by compute.
    let resolved = vk::MemoryBarrier::default()
        .src_access_mask(vk::AccessFlags::SHADER_WRITE)
        .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE);
    let consume = barrier
        .src_access_mask(vk::AccessFlags::SHADER_WRITE)
        .dst_access_mask(vk::AccessFlags::INDIRECT_COMMAND_READ | vk::AccessFlags::HOST_READ);
    let consumers = match kind {
        IndirectKind::Dispatch => vk::PipelineStageFlags::COMPUTE_SHADER,
        IndirectKind::Draw | IndirectKind::DrawIndexed => {
            vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::ALL_GRAPHICS
        }
    };
    let mut push = [0; PUSH_BYTES as usize];
    push[..8].copy_from_slice(&address.to_le_bytes());
    push[8..16].copy_from_slice(&ticket.generation.to_le_bytes());
    push[16..].copy_from_slice(&ticket.required.to_le_bytes());
    unsafe {
        device.cmd_pipeline_barrier(
            cb,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            consumers,
            vk::DependencyFlags::empty(),
            &[resolved],
            &[],
            &[],
        );
        device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, storage.pipeline);
        device.cmd_push_constants(cb, storage.layout, vk::ShaderStageFlags::COMPUTE, 0, &push);
        device.cmd_dispatch(cb, 1, 1, 1);
        device.cmd_pipeline_barrier(
            cb,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::PipelineStageFlags::DRAW_INDIRECT | vk::PipelineStageFlags::HOST,
            vk::DependencyFlags::empty(),
            &[],
            &[consume],
            &[],
        );
    }
}

/// One invocation. Scan to the first failed or unwritten binding. Copy
/// the bounded arguments on success, otherwise write a zero-work record.
/// The same decision writes the generation, count, binding and outcome.
pub(crate) fn shader() -> Result<Vec<u32>, dr::Error> {
    use spirv::{Decoration, MemoryAccess, StorageClass};
    let literal = Operand::LiteralBit32;
    let mut b = Builder::new();
    b.set_version(1, 3);
    b.capability(spirv::Capability::Shader);
    b.capability(spirv::Capability::Int64);
    b.capability(spirv::Capability::PhysicalStorageBufferAddresses);
    b.extension("SPV_KHR_physical_storage_buffer");
    b.memory_model(
        spirv::AddressingModel::PhysicalStorageBuffer64,
        spirv::MemoryModel::GLSL450,
    );
    let void = b.type_void();
    let boolean = b.type_bool();
    let uint = b.type_int(32, 0);
    let ulong = b.type_int(64, 0);
    let raw = b.type_runtime_array(uint);
    b.decorate(raw, Decoration::ArrayStride, [literal(4)]);
    let slot = b.type_struct([raw]);
    b.decorate(slot, Decoration::Block, []);
    b.member_decorate(slot, 0, Decoration::Offset, [literal(0)]);
    let device_slot = b.type_pointer(None, StorageClass::PhysicalStorageBuffer, slot);
    let device_word = b.type_pointer(None, StorageClass::PhysicalStorageBuffer, uint);
    let push = b.type_struct([ulong, uint, uint, uint]);
    b.decorate(push, Decoration::Block, []);
    for (member, offset) in [0, 8, 12, 16].into_iter().enumerate() {
        b.member_decorate(push, member as u32, Decoration::Offset, [literal(offset)]);
    }
    let push_ptr = b.type_pointer(None, StorageClass::PushConstant, push);
    let push_word = b.type_pointer(None, StorageClass::PushConstant, uint);
    let push_addr = b.type_pointer(None, StorageClass::PushConstant, ulong);
    let pc = b.variable(push_ptr, None, StorageClass::PushConstant, None);
    let zero = b.constant_bit32(uint, 0);
    let one = b.constant_bit32(uint, 1);
    let two = b.constant_bit32(uint, 2);
    let three = b.constant_bit32(uint, 3);
    let statuses = b.constant_bit32(uint, SLOT_WORDS as u32);
    let success = b.constant_bit32(uint, SUCCESS);

    let ty = b.type_function(void, []);
    let function = b.begin_function(void, None, spirv::FunctionControl::NONE, ty)?;
    let entry = b.begin_block(None)?;
    let addr = b.access_chain(push_addr, None, pc, [zero])?;
    let addr = b.load(ulong, None, addr, None, [])?;
    let base = b.convert_u_to_ptr(device_slot, None, addr)?;
    let lo = b.access_chain(push_word, None, pc, [one])?;
    let lo = b.load(uint, None, lo, None, [])?;
    let hi = b.access_chain(push_word, None, pc, [two])?;
    let hi = b.load(uint, None, hi, None, [])?;
    let count = b.access_chain(push_word, None, pc, [three])?;
    let count = b.load(uint, None, count, None, [])?;
    let header = b.id();
    let body = b.id();
    let end = b.id();
    let next = b.id();
    let next_code = b.id();
    let next_failed = b.id();
    b.branch(header)?;
    b.begin_block(Some(header))?;
    let index = b.phi(uint, None, [(zero, entry), (next, body)])?;
    let outcome = b.phi(uint, None, [(success, entry), (next_code, body)])?;
    let failed = b.phi(uint, None, [(count, entry), (next_failed, body)])?;
    let more = b.u_less_than(boolean, None, index, count)?;
    b.loop_merge(end, body, spirv::LoopControl::NONE, [])?;
    b.branch_conditional(more, body, end, [])?;
    b.begin_block(Some(body))?;
    let word = b.i_add(uint, None, statuses, index)?;
    let ptr = b.access_chain(device_word, None, base, [zero, word])?;
    let code = b.load(uint, None, ptr, Some(MemoryAccess::ALIGNED), [literal(4)])?;
    let failure = b.i_not_equal(boolean, None, code, success)?;
    let no_failure_yet = b.i_equal(boolean, None, outcome, success)?;
    let take = b.logical_and(boolean, None, failure, no_failure_yet)?;
    b.select(uint, Some(next_code), take, code, outcome)?;
    b.select(uint, Some(next_failed), take, index, failed)?;
    b.i_add(uint, Some(next), index, one)?;
    b.branch(header)?;
    b.begin_block(Some(end))?;
    let passed = b.i_equal(boolean, None, outcome, success)?;
    for field in 0..ARG_WORDS {
        let input = b.constant_bit32(uint, (ARGS_IN + field) as u32);
        let output = b.constant_bit32(uint, (ARGS_OUT + field) as u32);
        let input = b.access_chain(device_word, None, base, [zero, input])?;
        let value = b.load(uint, None, input, Some(MemoryAccess::ALIGNED), [literal(4)])?;
        let value = b.select(uint, None, passed, value, zero)?;
        let output = b.access_chain(device_word, None, base, [zero, output])?;
        b.store(output, value, Some(MemoryAccess::ALIGNED), [literal(4)])?;
    }
    for (field, value) in [lo, hi, count, failed, outcome].into_iter().enumerate() {
        let field = b.constant_bit32(uint, field as u32);
        let ptr = b.access_chain(device_word, None, base, [zero, field])?;
        b.store(ptr, value, Some(MemoryAccess::ALIGNED), [literal(4)])?;
    }
    b.ret()?;
    b.end_function()?;
    b.entry_point(spirv::ExecutionModel::GLCompute, function, "main", []);
    b.execution_mode(function, spirv::ExecutionMode::LocalSize, [1, 1, 1]);
    Ok(b.module().assemble())
}

#[cfg(test)]
#[path = "validation_tests.rs"]
mod tests;
