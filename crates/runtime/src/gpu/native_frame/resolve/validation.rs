//! Positive evidence for a GPU-selected binding. The resolver writes one
//! outcome per required input. A bounded indirect command reads the resulting
//! launch record, and publication reads the same decision after completion.
//! Neither success path depends on the shared diagnostic ring.

use crate::gpu::native_frame::hostlife::vk_lost;
use crate::gpu::native_pass::direct::work::{DeviceWork, Site};
use ash::vk;
use rdna::kernels;
use rspirv::{
    binary::Assemble,
    dr::{self, Builder, Operand},
    spirv,
};
use std::{collections::{HashMap, HashSet}, sync::OnceLock};

use super::{encode, guard_bindings, DeviceRuns, Job, Kind, Resolver, BUFFER_BYTES, MAX_JOBS};
use super::super::{
    bindless::{Key, KeyIndex, LookupTable, Purpose, PublishedKeys, Table, Value, KEY_ENTRY_DWORDS},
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_frame) struct TableSelection {
    pub key: Key,
    pub version: TableVersion,
    pub value: Value,
}

/// Classed rows encode the class beside the array index.
pub(in crate::gpu::native_frame) fn binding_word(job: &Job, value: Value) -> Option<u32> {
    if value.index == 0 || value.layout_ok != 1 || job.flags & kernels::JOB_FLAG_RUNTIME_PAIR != 0 {
        return None;
    }
    if job.flags & kernels::JOB_FLAG_TABLE_CLASSED != 0 {
        (value.dim == job.out2 && value.class < 3 && value.index < 1 << 30)
            .then_some(value.index | (value.class << 30))
    } else {
        (value.binding == job.expect).then_some(value.index)
    }
}

/// A projected key must still pass the resolver's exact device comparison.
/// Known source words only prune candidates. They cannot authorize a draw.
pub(in crate::gpu::native_frame) fn matches_table_job(job: &Job, key: Key) -> bool {
    if !job.purposes.contains(&(key.purpose as u8))
        || !job.words.iter().zip(key.words).all(|(src, word)| {
            !matches!(src, super::Src::Known(expected) if *expected != word)
        })
    {
        return false;
    }
    match job.kind {
        Kind::Image => job.words.len() == 8 && job.flags & kernels::JOB_FLAG_RUNTIME_PAIR == 0,
        Kind::Sampler if job.words.len() == 4 && key.purpose == Purpose::Sampler => {
            let [s0, _, _, s3, border, perf, custom, lod] = key.words;
            let ty = s3 >> 30;
            let mut mapped = if ty == 1 && job.flags & kernels::JOB_FLAG_BORDER_MAP != 0 { job.out2 } else { 0 };
            if ty != 3 && job.flags & kernels::JOB_FLAG_BORDER_INT != 0 && (s0 & 0x124) != 0 {
                if mapped == 0 { mapped = super::super::bindless::border_word((0xfac, false)); }
                mapped |= 0x1000;
            }
            [perf, custom, lod] == [0; 3] && border == mapped
        }
        _ => false,
    }
}

#[derive(Default)]
pub(in crate::gpu::native_frame) struct DrawLookupTables {
    pub entries: Vec<(Key, TableVersion)>,
    pub jobs: Vec<Vec<TableSelection>>,
    /// The resolver reads the bindless table's resident key buffer in place (no projection is built or uploaded for the draw). Set by
    /// the caller only when every key of that buffer the device could select for these jobs is among `entries` (so each is pinned), and
    /// the buffer has a device address (`guarded_draw_tables`). False: `entries` are projected into the resolver's job area for the draw.
    pub resident: bool,
}

/// Whether the resolver, asked for a view of the T# words of `key`, would take the same words under an earlier purpose of the job
/// first (`IMAGE_PURPOSES` order): it does when the table holds that key in a layout its image is in, even if that entry then fails
/// the job's type check. A key such a twin shadows must never be a choice, or the projection would answer where the unprojected table
/// refuses.
fn earlier_layout_taken(job: &Job, key: Key, key_value: &mut dyn FnMut(&Key) -> Option<Value>) -> bool {
    [Purpose::SampledReadOnly, Purpose::Sampled, Purpose::DepthRead]
        .into_iter()
        .filter(|purpose| job.purposes.contains(&(*purpose as u8)))
        .take_while(|&purpose| purpose != key.purpose)
        .any(|purpose| key_value(&Key { purpose, ..key }).is_some_and(|value| value.layout_ok != 0))
}

/// R26 (G487): the table choices of a guarded draw from every key the bindless table has published (`Table::published_keys`), not only
/// the views its own CPU-decoded descriptors bound. A descriptor the GPU wrote can name any view the table holds; the candidate set of
/// each image or sampler job is every published key the job can read (`matches_table_job`, `binding_word`), so a published key matches
/// and a key the projection does not hold still misses on the device, as before.
/// * `ready`: whether a version's owner is ordered before the consumer (`TableVersion::dependency`). A key that is not ready is left out,
///   except a bound key, which stays so the lookup answers its pending dependency by name as it does today.
/// * `key_value`: the table's value of a key (the CPU key table), for the earlier-layout rule (`earlier_layout_taken`). A key such a
///   rule shadows for any job is left out of every job, so the per-job check of `selection_copies` stays consistent.
/// * A job of another kind has no choices and is not asked. An image or sampler job left with none is
///   `lookup_table_selection_unproven`: no published view of its form exists, so there is nothing to bind and the device cannot be asked.
///
/// The caller pins each chosen view's image (`PublishedKey::span`, its `source` version) before it calls this, and removes from
/// `published.keys` any key it could not pin, so no chosen key can later fail the lookup as a whole.
pub(in crate::gpu::native_frame) fn plan_published_tables(
    jobs: &[Job], published: &PublishedKeys,
    ready: &mut dyn FnMut(TableVersion) -> bool, key_value: &mut dyn FnMut(&Key) -> Option<Value>,
) -> Result<DrawLookupTables, &'static str> {
    let readable: Vec<_> = published.keys.iter().filter(|entry| entry.bound || ready(entry.version)).collect();
    let mut excluded = HashSet::new();
    let mut per_job = Vec::with_capacity(jobs.len());
    for job in jobs {
        let mut choices = Vec::new();
        if matches!(job.kind, Kind::Image | Kind::Sampler) {
            for entry in &readable {
                if !matches_table_job(job, entry.key) || binding_word(job, entry.value).is_none() {
                    continue;
                }
                if job.kind == Kind::Image && earlier_layout_taken(job, entry.key, key_value) {
                    excluded.insert(entry.key);
                    continue;
                }
                choices.push(TableSelection { key: entry.key, version: entry.version, value: entry.value });
            }
        }
        per_job.push(choices);
    }
    let mut planned = DrawLookupTables { entries: Vec::new(), jobs: Vec::with_capacity(jobs.len()), resident: false };
    let mut seen = HashSet::new();
    for (job, mut choices) in jobs.iter().zip(per_job) {
        choices.retain(|choice| !excluded.contains(&choice.key));
        if matches!(job.kind, Kind::Image | Kind::Sampler) && choices.is_empty() {
            return Err("lookup_table_selection_unproven");
        }
        for choice in &choices {
            if seen.insert(choice.key) {
                planned.entries.push((choice.key, choice.version));
            }
        }
        planned.jobs.push(choices);
    }
    Ok(planned)
}

struct SelectionCopy {
    source: vk::Buffer,
    source_offset: u64,
    choices: HashMap<u32, TableSelection>,
}

/// `selection_copies_with` over a projection of the keys (`words`, a key table block as `LookupTable::words_for` returns it): each choice
/// must be in it with the value the plan saw, and no readable key of the draw may be outside the job's choices.
fn selection_copies(
    jobs: &[Job], choices: &DrawLookupTables, words: &mut [u32], source_buffer: vk::Buffer,
) -> Result<Vec<Option<SelectionCopy>>, &'static str> {
    let table = KeyIndex { mem: words };
    selection_copies_with(jobs, choices, Some(&mut |key: &Key| table.get(key)), source_buffer)
}

/// The per-job selection maps of a guarded draw: for each image or sampler job, the binding word each of its choices names, so the word the
/// device selected (copied back after the draw's batch) is found again with the version the draw pinned.
/// * `value_of` Some: the keys the device sees are a projection (`LookupTable::words_for`) and `value_of` reads it. Each choice must hold
///   the value the plan saw, and every key of the draw's own set that the job could read must be one of the job's choices (else the
///   device could select a key the map cannot name: `lookup_table_selection_changed`).
/// * `value_of` None (a resident lookup): the device reads the table's own key buffer. Both checks are the plan's own construction there
///   (`plan_published_tables` chooses by the same tests for every key it holds and leaves a shadowed key out of every job), and a value the
///   table changed after the plan is caught when the result is read back (`LookupBuffer::collect`: a selected word the map does not hold).
///   Skipping them is what keeps the cost one pass over the choices per job.
/// * Two choices of one job with the same binding word are one descriptor slot (several T# word sets can name one view, and a binding
///   word is the slot's array and index, which fixes its dimension, class and layout flag: `publish_changes` accepts a view only when
///   its binding is the array of its kind, dimension and class). The first stands for both: the device's pick of that word is one slot,
///   and every choice behind it is among the draw's pinned entries, so the result check holds whichever key matched. There is no
///   ambiguity to refuse: two values behind one word cannot be published.
fn selection_copies_with(
    jobs: &[Job], choices: &DrawLookupTables, mut value_of: Option<&mut dyn FnMut(&Key) -> Option<Value>>, source_buffer: vk::Buffer,
) -> Result<Vec<Option<SelectionCopy>>, &'static str> {
    if jobs.len() != choices.jobs.len() { return Err("lookup_job_set_unproven"); }
    jobs.iter().zip(&choices.jobs).map(|(job, allowed)| {
        if !matches!(job.kind, Kind::Image | Kind::Sampler) {
            return if allowed.is_empty() { Ok(None) } else { Err("lookup_table_selection_changed") };
        }
        if allowed.is_empty() { return Err("lookup_table_selection_unproven"); }
        let mut values: HashMap<u32, TableSelection> = HashMap::with_capacity(allowed.len());
        let mut exact = HashMap::with_capacity(if value_of.is_some() { allowed.len() } else { 0 });
        for entry in allowed {
            if let Some(value_of) = value_of.as_deref_mut() {
                if value_of(&entry.key) != Some(entry.value) || !matches_table_job(job, entry.key) {
                    return Err("lookup_table_selection_changed");
                }
                exact.insert(entry.key, entry.version);
            }
            let word = binding_word(job, entry.value).ok_or("lookup_table_selection_changed")?;
            values.entry(word).or_insert(*entry);
        }
        if let Some(value_of) = value_of.as_deref_mut() {
            for &(key, version) in &choices.entries {
                if matches_table_job(job, key) && value_of(&key).and_then(|value| binding_word(job, value)).is_some()
                    && exact.get(&key) != Some(&version)
                {
                    return Err("lookup_table_selection_changed");
                }
            }
        }
        let (source, offset) = job.block;
        let source_offset = offset.checked_add(u64::from(job.out) * 4).ok_or("lookup_block_unavailable")?;
        if source == vk::Buffer::null() || source != source_buffer || !source_offset.is_multiple_of(4) {
            return Err("lookup_block_unavailable");
        }
        Ok(Some(SelectionCopy { source, source_offset, choices: values }))
    }).collect()
}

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
        // A resident lookup has no words: the kernel reads the table's own key buffer at its device address, as the ordinary resolver does
        // (the stream flushed the queued entry writes before this call, `Table::flush_for_resolver`).
        let resident = table.and_then(LookupTable::resident);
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
        let (keys, key_count) = match resident {
            Some((address, count)) => (address, count),
            None if table_words.is_empty() => (0, 0),
            None => (base + table_offset, (table_words.len() / KEY_ENTRY_DWORDS) as u32),
        };
        let header_addr = base + header;
        let push = [
            header_addr as u32, (header_addr >> 32) as u32, 0, ring as u32, (ring >> 32) as u32,
            0, 0, runs_addr as u32, (runs_addr >> 32) as u32, resolver.runs_len,
            keys as u32, (keys >> 32) as u32, key_count, 0,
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
    selection: Vec<Option<SelectionCopy>>,
    /// The lookup read the table's resident key buffer (`DrawLookupTables::resident`).
    resident: bool,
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
    guard_work_with_selection(slot, resolver, io, cb, resolver_op, consumer, args, inputs, bindings,
        jobs, runs, ring, None)
}

#[allow(clippy::too_many_arguments)]
pub(in crate::gpu::native_frame) fn guard_work_with_selection(
    slot: &mut Option<SharedLookup>, resolver: &mut Resolver, io: &mut super::super::issue::seam::Io<'_>,
    cb: vk::CommandBuffer, resolver_op: Operation, consumer: Operation, args: GuardArgs,
    inputs: &[Input], bindings: &[(Key, TableVersion)], jobs: &[Job], runs: &DeviceRuns, ring: u64,
    draw_tables: Option<(&DrawLookupTables, vk::Buffer)>,
) -> Result<GuardedWork, &'static str> {
    if slot.is_none() {
        let shader_int64 = crate::gpu::vk::float_facts().shader & crate::gpu::spirv_code::FloatFacts::INT64 != 0;
        let first_instance = crate::gpu::vk::ctx().direct.as_ref().is_some_and(|direct| direct.capabilities.draw_indirect_first_instance);
        let features = vk::PhysicalDeviceFeatures::default().shader_int64(shader_int64).draw_indirect_first_instance(first_instance);
        *slot = Some(std::sync::Arc::new(parking_lot::Mutex::new(unsafe {
            LookupBuffer::create_inner(16384, &features, draw_tables.is_some())?
        })));
    }
    let storage = slot.as_ref().expect("lookup storage allocated").clone();
    let order = io.arena.queue_order()?;
    let result = {
        let mut tables = super::super::bindless::table().map_err(|_| "lookup_table_unavailable")?;
        unsafe {
            record_guarded_bindings(&mut storage.lock(), resolver, cb, resolver_op, consumer,
                args, inputs, bindings, &mut tables, order, jobs, runs, ring, draw_tables)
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
        storage.recorded.insert(self.ticket.generation, RecordedLookup { kind: self.kind, selection: self.selection, resident: self.resident });
        Ok(())
    }
}

struct RecordedLookup {
    kind: IndirectKind,
    selection: Vec<Option<SelectionCopy>>,
    resident: bool,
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
    recorded: HashMap<u64, RecordedLookup>,
    selection_start: Option<usize>,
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
        unsafe { Self::create_inner(words, enabled, false) }
    }

    unsafe fn create_inner(words: usize, enabled: &vk::PhysicalDeviceFeatures, selection: bool) -> Result<Self, &'static str> {
        let c = ctx();
        if !c.device_addresses || enabled.shader_int64 == 0 {
            return Err("gpu_lookup_validation_unavailable");
        }
        let bytes = words
            .checked_mul(if selection { 8 } else { 4 })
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
                selection_start: selection.then_some(words),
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
        let recorded = self.recorded.get(&ticket.generation).ok_or("lookup_consumer_not_recorded")?;
        // SAFETY: the exact batch is complete and the guard recorded host
        // visibility. This slot stays reserved for this ticket.
        let slot = unsafe { std::slice::from_raw_parts(self.mapped.add(words.start), SLOT_WORDS) };
        if result_header(slot).is_some_and(|[_, _, _, _, code]| code == SUCCESS) {
            if slot[ARGS_OUT..][..recorded.kind.work_words()].contains(&0) {
                return Err("lookup_consumer_no_work");
            }
            if !recorded.selection.is_empty() {
                let start = self.selection_start.ok_or("lookup_table_selection_unproven")? + words.start;
                for (index, copy) in recorded.selection.iter().enumerate() {
                    let Some(copy) = copy else { continue };
                    let selected = unsafe { self.mapped.add(start + index).read() };
                    let entry = copy.choices.get(&selected).ok_or("lookup_table_selection_changed")?;
                    // A resident lookup's choices are built from the ticket's own entries, so the version is among them by construction;
                    // the scan over every pinned version is spent only on a projection.
                    if !recorded.resident && !ticket.tables.contains(&entry.version) { return Err("lookup_table_selection_changed"); }
                }
            }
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
    selection: Vec<Option<SelectionCopy>>,
    resident: bool,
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
            selection: Vec::new(),
            resident: false,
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
    draw_tables: Option<(&DrawLookupTables, vk::Buffer)>,
) -> Result<(BindingProof, GuardedIndirect), (&'static str, Option<LookupTicket>)> {
    if draw_tables.is_some() && jobs.iter().any(|job| matches!(job.kind, Kind::Image | Kind::Sampler)) && bindings.is_empty() {
        return Err(("lookup_table_selection_unproven", None));
    }
    // R26 (G487): a draw whose keys are all pinned reads the table's resident key buffer in place; the entry writes queued since the last
    // flush are recorded now, in this stream, before the resolver dispatch that reads them. Otherwise the keys are projected for the draw.
    let resident = draw_tables.is_some_and(|(choices, _)| choices.resident);
    let table = if bindings.is_empty() {
        None
    } else if resident {
        tables.flush_for_resolver(cb);
        Some(tables.prepare_resident_lookup(bindings, resolver_op, consumer).map_err(|why| (why, None))?)
    } else {
        Some(tables.prepare_guarded_lookup(bindings, resolver_op, consumer).map_err(|why| (why, None))?)
    };
    let mut validation = ResolverValidation::new(lookup, cb, resolver_op, args, |guard: &mut GuardWrites| {
        unsafe { guard.record_jobs(resolver, jobs, runs, table.as_ref(), ring) }
    });
    if let Some((choices, source_buffer)) = draw_tables && !bindings.is_empty() {
        if validation.storage.selection_start.is_none() {
            return Err(("lookup_table_selection_unproven", None));
        }
        let Some(table) = &table else { return Err(("lookup_table_selection_unproven", None)) };
        if resident {
            if table.resident().is_none() {
                return Err(("lookup_table_selection_unproven", None));
            }
            validation.resident = true;
            validation.selection = selection_copies_with(jobs, choices, None, source_buffer).map_err(|why| (why, None))?;
        } else {
            let versions: Vec<_> = bindings.iter().map(|&(_, version)| version).collect();
            let mut words = table.words_for(resolver_op, consumer, &versions).map_err(|why| (why, None))?.to_vec();
            validation.selection = selection_copies(jobs, choices, &mut words, source_buffer).map_err(|why| (why, None))?;
        }
    }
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
            if let Some(selection_start) = self.storage.selection_start && !self.selection.is_empty() {
                self.storage.mapped.add(selection_start + start).write_bytes(0, self.selection.len());
            }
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
        if let Some(selection_start) = self.storage.selection_start && !self.selection.is_empty() {
            record_selections(self.storage.buffer, self.cb, selection_start + start, &self.selection);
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
            selection: std::mem::take(&mut self.selection),
            resident: self.resident,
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
        // The work wrappers count the module and the pipeline with the rest of the shader work (`Site::Exec`) and map a lost device.
        let module = device
            .work_shader_module(&vk::ShaderModuleCreateInfo::default().code(code), None, Site::Exec)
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
        let created = device.work_compute_pipelines(vk::PipelineCache::null(), &[info], None, Site::Exec);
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

fn record_selections(buffer: vk::Buffer, cb: vk::CommandBuffer, start: usize, selection: &[Option<SelectionCopy>]) {
    let Some(source) = selection.iter().flatten().next().map(|copy| copy.source) else { return };
    let regions: Vec<_> = selection.iter().enumerate().filter_map(|(index, copy)| {
        Some(vk::BufferCopy {
            src_offset: copy.as_ref()?.source_offset,
            dst_offset: (start + index) as u64 * 4,
            size: 4,
        })
    }).collect();
    let ready = [vk::MemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
        .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags2::COPY)
        .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)];
    let readback = [vk::BufferMemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::COPY)
        .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags2::HOST)
        .dst_access_mask(vk::AccessFlags2::HOST_READ)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .buffer(buffer)
        .offset(start as u64 * 4)
        .size(selection.len() as u64 * 4)];
    let device = &ctx().device;
    unsafe {
        device.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&ready));
        device.cmd_copy_buffer(cb, source, buffer, &regions);
        device.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().buffer_memory_barriers(&readback));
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

#[cfg(test)]
#[test]
fn n16g_device_lookup_selects_exact_texture_and_sampler_versions() {
    use super::super::{
        bindless::{Slot, VersionedTables, array_dim_class, binding_of_view},
        issue::{arena::{DevRun, Written}, barrier::VkRecorder, seam::{Recorder, Surface}},
        resource::{Access, Batch, Comparison, Dependency, DescriptorTables, ImageId, Phase, SamplerPair, TableChange, Timeline, VersionId},
        submit::{Stop, pending::ReadRefusal},
    };
    use super::{Chain, Op, Src};
    use crate::gpu::native_pass::rres_sampler::{SampleUses, SamplerCaps, decode_for};
    use ash::vk::Handle;

    struct Order(Option<Batch>);
    impl QueueOrder for Order {
        fn phase(&self, batch: Batch) -> Result<Phase, Stop> {
            Ok(if self.0 == Some(batch) { Phase::Completed } else { Phase::Submitted })
        }
        fn dependency(&self, writer: Operation, access: Access) -> Result<Dependency, Stop> {
            let Access::Gpu { op, .. } = access else { unreachable!() };
            assert!(writer.batch.value < op.batch.value || writer.batch == op.batch && writer.ordinal < op.ordinal);
            Ok(Dependency::Ready)
        }
        fn advance(&self, _: Batch, _: Access) -> Result<Dependency, Stop> { panic!("wait in proof") }
        fn pending_word(&self, _: Access, _: super::GuestRange, _: ReadRefusal) -> Result<Dependency, Stop> {
            panic!("submit in proof")
        }
    }
    let _device = crate::mem::test_state::DEVICE.lock();
    crate::gpu::vk::init().unwrap();
    let c = ctx();
    let mut rec = VkRecorder::new(vec![], std::sync::Arc::new(Written::default())).unwrap();
    let operation = |batch, recording, ordinal| Operation {
        at: super::At { queue: 0, seq: batch, submit: batch, packet: 16 },
        batch: Batch { timeline: Timeline::Queue(0), value: batch }, recording, ordinal,
    };
    let mut order = Order(None);
    let mut resolver = Resolver::new();
    let features = vk::PhysicalDeviceFeatures::default().shader_int64(true);
    let mut lookup = unsafe { LookupBuffer::create_inner(64, &features, true).unwrap() };
    let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST;
    let (buffer, memory, _) = c.host_buffer(128, usage).unwrap();
    let address = c.buffer_address(buffer);
    let guest = 0x1000;
    let runs = DeviceRuns { version: 1, runs: std::sync::Arc::new(vec![DevRun { start: guest, end: guest + 48, dev: address }]) };
    let tex = [1, 2, 3, 9 << 28, 5, 6, 7, 8];
    let mut alternative = tex;
    alternative[0] = 9;
    let sampler = [3 << 12, 0, 0, 0];
    let tex_binding = binding_of_view(vk::ImageViewType::TYPE_2D, vk::Format::R8_UNORM, false).unwrap();
    let (dim, class) = array_dim_class(tex_binding).unwrap();
    let tex_value = Value { index: 7, binding: tex_binding, dim, class, layout_ok: 1 };
    let alternate_value = Value { index: 8, ..tex_value };
    let sampler_value = Value { index: 11, binding: rdna::translate::BINDLESS_SAMPLERS, dim: 0, class: 0, layout_ok: 1 };
    let caps = SamplerCaps { mirror_once: true, max_lod_bias: 16., max_anisotropy: 16., anisotropy: true, non_seamless: true };
    let aspect = vk::ImageAspectFlags::DEPTH;
    let pair = SamplerPair {
        key: Key::ssharp(&sampler, false, None),
        state: decode_for(sampler, false, caps, SampleUses::default()).unwrap(),
        ordinary: sampler_value,
        comparison: Comparison::Native(Value { index: 12, ..sampler_value }),
        image: ImageId { logical: 1, incarnation: 1 },
        view: Surface { base: 0x2000, image: vk::Image::from_raw(1), view: vk::ImageView::from_raw(2),
            format: vk::Format::D32_SFLOAT, extent: vk::Extent3D { width: 2, height: 2, depth: 1 }, aspect, image_aspect: aspect },
        mapping: [vk::ComponentSwizzle::IDENTITY; 4],
    };
    let key = Key::tsharp(&tex, Purpose::SampledReadOnly);
    let alt_key = Key::tsharp(&alternative, Purpose::SampledReadOnly);
    let owner = operation(1, 1, 0);
    let mut tables = VersionedTables::new().unwrap();
    let tex_version = tables.publish_changes(owner, &[TableChange::View { key, value: tex_value, source: VersionId(1) }]).unwrap();
    let alt_version = tables.publish_changes(owner, &[TableChange::View { key: alt_key, value: alternate_value, source: VersionId(2) }]).unwrap();
    let smp_version = tables.publish_changes(owner, &[TableChange::Samplers(pair)]).unwrap();
    let view = TableSelection { key, version: tex_version, value: tex_value };
    let alt = TableSelection { key: alt_key, version: alt_version, value: alternate_value };
    let smp = TableSelection { key: pair.key, version: smp_version, value: sampler_value };
    let selection = DrawLookupTables {
        entries: vec![(key, tex_version), (alt_key, alt_version), (smp.key, smp_version)],
        jobs: vec![vec![view, alt], vec![smp]],
        resident: false,
    };
    let source = |start: u32, words: u32| (0..words).map(|word| Src::Chain(Chain {
        base: guest, ops: vec![Op::Deref32(start + word * 4)],
    })).collect();
    let mut jobs = [Job::table_entry_classed(source(0, 8), 0, tex_binding), Job::sampler(source(32, 4), 1, sampler_value.binding)];
    for job in &mut jobs { job.block = (buffer, 64); }
    // The guarded consumer uses the same indirect record as production. A
    // compute consumer keeps this fixture independent of a window or shader store.
    let (pipe, layout) = create_pipeline(&shader().unwrap(), PUSH_BYTES).unwrap();

    for (batch, texture, sample, selected) in [
        (2, alternative, sampler, Some(alt)),
        (3, tex, [sampler[0], 0, 0, 1], None),
    ] {
        let cb = rec.cmd();
        let resolver_op = operation(batch, rec.recording(), 1);
        let consumer = operation(batch, rec.recording(), 2);
        let mut actual = texture.into_iter().chain(sample).flat_map(u32::to_le_bytes).collect::<Vec<_>>();
        unsafe { c.device.cmd_update_buffer(cb, buffer, 0, &actual) };
        actual.clear();
        let table = tables.prepare_guarded_lookup(&selection.entries, resolver_op, consumer).unwrap();
        let versions: Vec<_> = selection.entries.iter().map(|&(_, version)| version).collect();
        let mut projection = table.words_for(resolver_op, consumer, &versions).unwrap().to_vec();
        let copies = selection_copies(&jobs, &selection, &mut projection, buffer).unwrap();
        let ring = rec.ring().address();
        let mut guard = ResolverValidation::new(&mut lookup, cb, resolver_op, GuardArgs::Dispatch([1, 1, 1]),
            |guard: &mut GuardWrites| unsafe { guard.record_jobs(&mut resolver, &jobs, &runs, Some(&table), ring) });
        guard.selection = copies;
        let inputs = [super::GuestRange { base: guest, len: 32 }, super::GuestRange { base: guest + 32, len: 16 }]
            .map(|bytes| Input { producer: owner.at, bytes, op: Some(owner), version: Some(VersionId(3)) });
        let BindingProof::Dynamic(ticket) = guard_bindings(consumer, &inputs, &selection.entries, &order, &mut tables, &mut guard).unwrap()
        else { unreachable!() };
        let indirect = guard.into_indirect().unwrap();
        let words = lookup.results.pending_words(&ticket).unwrap().unwrap();
        // Run a harmless consumer using a distinct scratch slot in the same
        // backing allocation. It must never overwrite the proof slot.
        let mut push = [0u8; PUSH_BYTES as usize];
        let scratch_address = lookup.address + 4 * 32;
        push[..8].copy_from_slice(&scratch_address.to_le_bytes());
        unsafe {
            c.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe);
            c.device.cmd_push_constants(cb, layout, vk::ShaderStageFlags::COMPUTE, 0, &push);
            indirect.record(&mut lookup, cb, consumer).unwrap();
        }
        assert_eq!(lookup.completed_result(&ticket, &order).err(), Some("lookup_pending"));
        if selected.is_none() {
            let samplers = pair.keys().unwrap();
            tables.publish_changes(consumer, &[TableChange::RemoveView(key), TableChange::RemoveView(alt_key),
                TableChange::RemoveSamplers { ordinary: samplers[0], comparison: samplers[1] }]).unwrap();
            tables.completed(owner.batch).unwrap();
            assert!(tables.retains(Slot { binding: alternate_value.binding, index: alternate_value.index }, Some(VersionId(2))));
            assert!(tables.retains(Slot { binding: sampler_value.binding, index: sampler_value.index }, None));
        }
        rec.submit_wait().unwrap();
        order.0 = Some(consumer.batch);
        if let Some(selected) = selected {
            lookup.completed_result(&ticket, &order).unwrap();
            let recorded = &lookup.recorded[&ticket.generation];
            let start = lookup.selection_start.unwrap() + words.start;
            for (index, expected) in [selected, smp].into_iter().enumerate() {
                let word = unsafe { lookup.mapped.add(start + index).read() };
                assert_eq!(recorded.selection[index].as_ref().unwrap().choices.get(&word), Some(&expected));
            }
        } else {
            assert_eq!(lookup.completed_result(&ticket, &order).err(), Some("desc_gpu_sampler_unregistered"));
        }
        lookup.retire(&ticket, &order).unwrap();
        tables.completed(consumer.batch).unwrap();
    }
    assert!(!tables.retains(Slot { binding: alternate_value.binding, index: alternate_value.index }, Some(VersionId(2))));
    assert!(!tables.retains(Slot { binding: sampler_value.binding, index: sampler_value.index }, None));
    unsafe {
        c.device.destroy_pipeline(pipe, None);
        c.device.destroy_pipeline_layout(layout, None);
        destroy_buffer(buffer, memory);
    }
}

#[cfg(test)]
#[test]
fn n16g_projection_matches_only_exact_job_keys_and_refuses_changes() {
    use super::super::bindless::{array_dim_class, binding_of_view};
    use super::Src;

    let tex = [1, 2, 3, 9 << 28, 5, 6, 7, 8];
    let binding = binding_of_view(vk::ImageViewType::TYPE_2D, vk::Format::R8_UNORM, false).unwrap();
    let (dim, class) = array_dim_class(binding).unwrap();
    let value = Value { index: 7, binding, dim, class, layout_ok: 1 };
    let key = Key::tsharp(&tex, Purpose::SampledReadOnly);
    let mut job = Job::table_entry_classed((0..8).map(|_| Src::Known(0)).collect(), 0, binding);
    job.words = tex.iter().map(|&word| Src::Known(word)).collect();
    // A known word prunes. It never authorizes: the device compares the whole key.
    assert!(matches_table_job(&job, key));
    job.words[2] = Src::Known(4);
    assert!(!matches_table_job(&job, key));
    job.words[2] = Src::Known(3);
    // A layout the image is not in, a zero index and a wrong class all miss.
    assert!(binding_word(&job, Value { layout_ok: 0, ..value }).is_none());
    assert!(binding_word(&job, Value { index: 0, ..value }).is_none());
    assert!(binding_word(&job, Value { class: 3, ..value }).is_none());
    assert_eq!(binding_word(&job, value), Some(7 | (class << 30)));

    let owner = Operation {
        at: super::At { queue: 0, seq: 1, submit: 1, packet: 16 },
        batch: super::super::resource::Batch { timeline: super::super::resource::Timeline::Queue(0), value: 1 },
        recording: 1, ordinal: 0,
    };
    let allowed = TableSelection { key, version: TableVersion { table: 1, generation: 1, owner }, value };
    let mut mem = vec![0u32; KEY_ENTRY_DWORDS * 16];
    let mut live = 0;
    KeyIndex { mem: &mut mem }.insert(&key, value, &mut live).unwrap();
    let choices = DrawLookupTables { entries: vec![(key, allowed.version)], jobs: vec![vec![allowed]], resident: false };
    job.block = (vk::Buffer::null(), 0);
    // No block, so the selection cannot be read back: refused by name.
    assert_eq!(selection_copies(std::slice::from_ref(&job), &choices, &mut mem, vk::Buffer::null()).err(),
        Some("lookup_block_unavailable"));
    // The table no longer holds the projected value: the draw cannot issue.
    let mut changed = vec![0u32; KEY_ENTRY_DWORDS * 16];
    assert_eq!(selection_copies(std::slice::from_ref(&job), &choices, &mut changed, vk::Buffer::null()).err(),
        Some("lookup_table_selection_changed"));
    // Nothing projected for a texture job is an unproven selection.
    let none = DrawLookupTables { entries: vec![], jobs: vec![vec![]], resident: false };
    assert_eq!(selection_copies(std::slice::from_ref(&job), &none, &mut mem, vk::Buffer::null()).err(),
        Some("lookup_table_selection_unproven"));
}

#[cfg(test)]
mod n20nb_support {
    use super::super::super::bindless::{PublishedKey, PublishedKeys, Purpose, Value, array_dim_class, binding_of_view};
    use super::super::super::resource::{Batch, Operation, TableVersion, Timeline};
    use super::super::{Chain, Job, Op, Src, At};
    use super::Key;
    use ash::vk;

    pub fn owner() -> Operation {
        Operation {
            at: At { queue: 0, seq: 1, submit: 1, packet: 16 },
            batch: Batch { timeline: Timeline::Queue(0), value: 1 },
            recording: 1,
            ordinal: 0,
        }
    }

    pub fn version(generation: u64) -> TableVersion {
        TableVersion { table: 1, generation, owner: owner() }
    }

    pub fn tex_binding() -> (u32, u32, u32) {
        let binding = binding_of_view(vk::ImageViewType::TYPE_2D, vk::Format::R8_UNORM, false).unwrap();
        let (dim, class) = array_dim_class(binding).unwrap();
        (binding, dim, class)
    }

    pub fn image_value(index: u32) -> Value {
        let (binding, dim, class) = tex_binding();
        Value { index, dim, class, binding, layout_ok: 1 }
    }

    pub fn sampler_value(index: u32) -> Value {
        Value { index, dim: 0, class: 0, binding: rdna::translate::BINDLESS_SAMPLERS, layout_ok: 1 }
    }

    pub fn image_key(n: u32, purpose: Purpose) -> Key {
        Key::tsharp(&[n, n ^ 3, 3, 9 << 28, 5, 6, 7, 8], purpose)
    }

    pub fn sampler_key() -> Key {
        Key::ssharp(&[3 << 12, 0, 0, 0], false, None)
    }

    pub fn published(key: Key, generation: u64, value: Value, bound: bool) -> PublishedKey {
        PublishedKey { key, version: version(generation), value, source: None, view: None, bound }
    }

    pub fn keys(list: Vec<PublishedKey>) -> PublishedKeys {
        PublishedKeys { keys: list, capped: 0, stale: 0 }
    }

    /// Words the GPU wrote: the job knows none of them, so every published key is a candidate.
    pub fn device_words(count: u32, start: u32) -> Vec<Src> {
        (0..count).map(|word| Src::Chain(Chain { base: 0x1000, ops: vec![Op::Deref32(start + word * 4)] })).collect()
    }

    pub fn image_job() -> Job {
        Job::table_entry_classed(device_words(8, 0), 0, tex_binding().0)
    }

    pub fn sampler_job() -> Job {
        Job::sampler(device_words(4, 32), 1, rdna::translate::BINDLESS_SAMPLERS)
    }
}

#[cfg(test)]
#[test]
fn n20nb_a_descriptor_the_gpu_wrote_matches_every_published_key_its_job_can_read() {
    use ash::vk::Handle;
    use n20nb_support::*;
    let sro = |n| image_key(n, Purpose::SampledReadOnly);
    let all = keys(vec![
        published(sro(1), 3, image_value(1), false),
        published(sro(2), 2, image_value(2), false),
        published(image_key(3, Purpose::Sampled), 1, image_value(3), false),
        published(sampler_key(), 4, sampler_value(11), false),
    ]);
    let mut jobs = [image_job(), sampler_job()];
    let plan = plan_published_tables(&jobs, &all, &mut |_| true, &mut |_| None).unwrap();
    assert_eq!(plan.jobs[0].iter().map(|choice| choice.key).collect::<Vec<_>>(), vec![sro(1), sro(2), image_key(3, Purpose::Sampled)],
        "the image job can read all three views, in the order the table lists them");
    assert_eq!(plan.jobs[1].iter().map(|choice| choice.key).collect::<Vec<_>>(), vec![sampler_key()]);
    assert_eq!(plan.entries.len(), 4, "the projection holds each key once");
    assert!(plan.entries.contains(&(sro(2), version(2))));
    // The projection the resolver sees holds every chosen key, so the per-job selection check passes and names each binding word.
    let mut mem = vec![0u32; KEY_ENTRY_DWORDS * 16];
    let mut live = 0;
    for choice in plan.jobs.iter().flatten() {
        KeyIndex { mem: &mut mem }.insert(&choice.key, choice.value, &mut live).unwrap();
    }
    let buffer = vk::Buffer::from_raw(7);
    for job in &mut jobs { job.block = (buffer, 64); }
    let copies = selection_copies(&jobs, &plan, &mut mem, buffer).unwrap();
    assert_eq!(copies[0].as_ref().unwrap().choices.len(), 3);
    assert_eq!(copies[1].as_ref().unwrap().choices.len(), 1);
    // A key the job's known words rule out is not a choice: known words prune, the device compares the whole key.
    let mut known = image_job();
    known.words = sro(2).words.iter().map(|&word| super::Src::Known(word)).collect();
    let narrowed = plan_published_tables(std::slice::from_ref(&known), &all, &mut |_| true, &mut |_| None).unwrap();
    assert_eq!(narrowed.jobs[0].iter().map(|choice| choice.key).collect::<Vec<_>>(), vec![sro(2)]);
    assert_eq!(narrowed.entries, vec![(sro(2), version(2))]);
}

#[cfg(test)]
#[test]
fn n20nb_a_key_no_job_can_read_is_not_a_choice_and_an_empty_job_is_named() {
    use n20nb_support::*;
    // A depth read is another purpose than a sampler job asks; an image in the wrong layout has no binding word.
    let mut unreadable = image_value(5);
    unreadable.layout_ok = 0;
    let all = keys(vec![
        published(image_key(1, Purpose::SampledReadOnly), 1, unreadable, false),
        published(image_key(2, Purpose::SampledReadOnly), 2, Value { class: 3, ..image_value(2) }, false),
        published(sampler_key(), 3, sampler_value(11), false),
    ]);
    // The image job has no key it can read: nothing exists to bind, so the draw is named, not guessed.
    assert_eq!(plan_published_tables(&[image_job()], &all, &mut |_| true, &mut |_| None).err(), Some("lookup_table_selection_unproven"));
    // The sampler job is fed by its own key alone.
    let plan = plan_published_tables(&[sampler_job()], &all, &mut |_| true, &mut |_| None).unwrap();
    assert_eq!(plan.entries.len(), 1);
    // Nothing published at all.
    assert_eq!(plan_published_tables(&[image_job()], &keys(vec![]), &mut |_| true, &mut |_| None).err(), Some("lookup_table_selection_unproven"));
    assert_eq!(plan_published_tables(&[sampler_job()], &keys(vec![]), &mut |_| true, &mut |_| None).err(), Some("lookup_table_selection_unproven"));
    // No jobs, no choices, no error.
    let none = plan_published_tables(&[], &keys(vec![]), &mut |_| true, &mut |_| None).unwrap();
    assert!(none.entries.is_empty() && none.jobs.is_empty());
}

#[cfg(test)]
#[test]
fn n20nb_a_version_that_is_not_ready_is_left_out_unless_the_draw_binds_it() {
    use n20nb_support::*;
    let (a, b) = (image_key(1, Purpose::SampledReadOnly), image_key(2, Purpose::SampledReadOnly));
    let all = keys(vec![
        published(a, 1, image_value(1), true),
        published(b, 2, image_value(2), false),
    ]);
    // Neither is ready: the bound key stays (the lookup then answers its pending dependency by name), the other is dropped.
    let plan = plan_published_tables(&[image_job()], &all, &mut |_| false, &mut |_| None).unwrap();
    assert_eq!(plan.entries, vec![(a, version(1))]);
    // Only the unbound key is ready: both stay. Only generation 2 is asked about, since the bound key is never asked.
    let mut asked = Vec::new();
    let plan = plan_published_tables(&[image_job()], &all, &mut |v| { asked.push(v.generation); true }, &mut |_| None).unwrap();
    assert_eq!(plan.entries.len(), 2);
    assert_eq!(asked, vec![2]);
}

#[cfg(test)]
#[test]
fn n20nb_a_key_shadowed_by_an_earlier_layout_twin_is_a_choice_of_no_job() {
    use n20nb_support::*;
    let words = image_key(1, Purpose::Sampled).words;
    let read_only = Key::tsharp(&words, Purpose::SampledReadOnly);
    let general = Key::tsharp(&words, Purpose::Sampled);
    let other = image_key(2, Purpose::Sampled);
    let all = keys(vec![
        published(general, 1, image_value(1), false),
        published(other, 2, image_value(2), false),
    ]);
    // The table holds the twin in a layout its image is in (the twin itself is not in the projection): the resolver without a projection
    // takes the twin first, so the later layout is no choice for any job. The unrelated key is.
    let mut twin_value = |key: &Key| (*key == read_only).then(|| image_value(9));
    let plan = plan_published_tables(&[image_job()], &all, &mut |_| true, &mut twin_value).unwrap();
    assert_eq!(plan.entries, vec![(other, version(2))]);
    // With only the shadowed key published, the job has nothing and is named.
    let only = keys(vec![published(general, 1, image_value(1), false)]);
    let mut twin_value = |key: &Key| (*key == read_only).then(|| image_value(9));
    assert_eq!(plan_published_tables(&[image_job()], &only, &mut |_| true, &mut twin_value).err(), Some("lookup_table_selection_unproven"));
    // A twin whose layout flag is 0 does not shadow.
    let mut dead_twin = |key: &Key| (*key == read_only).then(|| Value { layout_ok: 0, ..image_value(9) });
    assert_eq!(plan_published_tables(&[image_job()], &only, &mut |_| true, &mut dead_twin).unwrap().entries, vec![(general, version(1))]);
    // The first purpose of the order has no earlier twin to ask.
    let mut asked = 0;
    let first = keys(vec![published(read_only, 1, image_value(1), false)]);
    let mut count = |_: &Key| { asked += 1; None };
    plan_published_tables(&[image_job()], &first, &mut |_| true, &mut count).unwrap();
    assert_eq!(asked, 0);
}

#[cfg(test)]
#[test]
fn n20nb_two_keys_of_one_descriptor_slot_are_one_binding_word_and_the_first_stands() {
    use ash::vk::Handle;
    use n20nb_support::*;
    let (a, b) = (image_key(1, Purpose::SampledReadOnly), image_key(2, Purpose::SampledReadOnly));
    let buffer = vk::Buffer::from_raw(7);
    let mut job = image_job();
    job.block = (buffer, 0);
    let build = |va: Value, vb: Value| {
        let all = keys(vec![published(a, 1, va, false), published(b, 2, vb, false)]);
        let plan = plan_published_tables(std::slice::from_ref(&job), &all, &mut |_| true, &mut |_| None).unwrap();
        let mut mem = vec![0u32; KEY_ENTRY_DWORDS * 16];
        let mut live = 0;
        KeyIndex { mem: &mut mem }.insert(&a, va, &mut live).unwrap();
        KeyIndex { mem: &mut mem }.insert(&b, vb, &mut live).unwrap();
        (plan, mem)
    };
    // Two T# word sets naming the one view (one slot): both are choices and one binding word names them.
    let (plan, mut mem) = build(image_value(4), image_value(4));
    assert_eq!(plan.jobs[0].len(), 2);
    let copies = selection_copies(std::slice::from_ref(&job), &plan, &mut mem, buffer).unwrap();
    let copy = copies[0].as_ref().unwrap();
    assert_eq!(copy.choices.len(), 1);
    assert_eq!(copy.choices.values().next().unwrap().key, a, "the first stands for both");
    // Item 3 (n20nw): the same index and class under two bindings is a state `publish_changes` cannot make (`descriptor_table_invalid_view`
    // unless the binding is the array of the key's kind, dimension and class), so no published key pair gives two values behind one word. The
    // selection map still answers it without a refusal: the word names one slot, and every key behind it is among the draw's pinned entries.
    let (binding, _, _) = tex_binding();
    let (plan, mut mem) = build(image_value(4), Value { binding: binding + 1, ..image_value(4) });
    assert_eq!(plan.jobs[0].len(), 2);
    let copies = selection_copies(std::slice::from_ref(&job), &plan, &mut mem, buffer).unwrap();
    let copy = copies[0].as_ref().unwrap();
    assert_eq!(copy.choices.len(), 1);
    assert_eq!(copy.choices.values().next().unwrap().key, a);
    assert!(plan.entries.iter().any(|&(key, _)| key == a) && plan.entries.iter().any(|&(key, _)| key == b), "both stay pinned");
}

/// The invariant behind the ambiguity answer: for every view the registry accepts, its binding word fixes its slot and so its value.
/// A classed job names (dimension, class) and the index; an unclassed job names the binding and the index. `publish_changes` accepts a view
/// only when its binding is the sampled array of its (dimension, class), so equal words are one binding and one index.
#[cfg(test)]
#[test]
fn n20nw_one_binding_word_is_one_slot_for_every_array_the_registry_accepts() {
    use super::super::bindless::{array_dim_class, array_kind, ArrayKind};
    use n20nb_support::*;
    let mut seen = std::collections::HashMap::new();
    for binding in 0..rdna::translate::BINDLESS_BINDINGS {
        let Some((dim, class)) = array_dim_class(binding) else { continue };
        if array_kind(binding) != Some(ArrayKind::Sampled) { continue }
        // The classed job's word names the index and the class; it also asks the dimension. (dim, class) is one array.
        let word = |index: u32, job: &Job| binding_word(job, Value { index, dim, class, binding, layout_ok: 1 });
        let classed = Job::table_entry_classed(device_words(8, 0), 0, binding);
        assert_eq!(word(5, &classed), Some(5 | (class << 30)), "binding {binding}");
        assert_eq!(seen.insert((dim, class), binding), None, "two sampled arrays hold dimension {dim} class {class}");
        // The unclassed job's word is the index in the array it expects.
        let plain = Job::image(device_words(8, 0), 0, binding);
        assert_eq!(word(5, &plain), Some(5));
        assert_eq!(binding_word(&plain, Value { index: 5, dim, class, binding: binding + 1, layout_ok: 1 }), None,
            "another array than the job's is no word of it");
    }
    assert!(!seen.is_empty());
    // A sampler job: one array, so one word per index.
    let sampler = sampler_job();
    assert_eq!(binding_word(&sampler, sampler_value(11)), Some(11));
}

/// A resident lookup (R26, item 2 of n20nw): the device reads the table's own key buffer, so the selection maps are built from the plan
/// alone. Every choice is named by its binding word; no key table is read; a projection of the same plan still checks each choice against
/// the projection and refuses a key of the draw's set that no choice of the job holds.
#[cfg(test)]
#[test]
fn n20nw_a_resident_selection_names_every_choice_and_reads_no_key_table() {
    use ash::vk::Handle;
    use n20nb_support::*;
    let (a, b, c) = (image_key(1, Purpose::SampledReadOnly), image_key(2, Purpose::SampledReadOnly), image_key(3, Purpose::SampledReadOnly));
    let buffer = vk::Buffer::from_raw(7);
    let mut job = image_job();
    job.block = (buffer, 16);
    job.out = 3;
    let all = keys(vec![published(a, 1, image_value(4), false), published(b, 2, image_value(5), false)]);
    let plan = plan_published_tables(std::slice::from_ref(&job), &all, &mut |_| true, &mut |_| None).unwrap();
    assert!(!plan.resident, "the caller decides that, once every selectable key is pinned");
    let copies = selection_copies_with(std::slice::from_ref(&job), &plan, None, buffer).unwrap();
    let copy = copies[0].as_ref().unwrap();
    assert_eq!(copy.choices.len(), 2);
    assert_eq!((copy.source, copy.source_offset), (buffer, 16 + 3 * 4));
    assert_eq!(copy.choices[&binding_word(&job, image_value(4)).unwrap()].key, a);
    assert_eq!(copy.choices[&binding_word(&job, image_value(5)).unwrap()].key, b);
    // A projection that lacks the plan's value refuses; a resident lookup has no projection to compare with.
    assert_eq!(selection_copies_with(std::slice::from_ref(&job), &plan, Some(&mut |_: &Key| None), buffer).err(),
        Some("lookup_table_selection_changed"));
    // A key of the draw's set that the job could read but that is no choice of the job: a projection refuses the draw (the device could
    // select a key the map cannot name); a resident plan is built so that never happens (`plan_published_tables` chooses every readable key).
    let stray = DrawLookupTables {
        entries: vec![(a, version(1)), (b, version(2)), (c, version(3))], jobs: plan.jobs.clone(), resident: true,
    };
    let mut value_of = |key: &Key| [(a, 4), (b, 5), (c, 6)].iter().find(|(k, _)| k == key).map(|&(_, n)| image_value(n));
    assert_eq!(selection_copies_with(std::slice::from_ref(&job), &stray, Some(&mut value_of), buffer).err(),
        Some("lookup_table_selection_changed"));
    assert!(selection_copies_with(std::slice::from_ref(&job), &stray, None, buffer).is_ok());
    // Must change nothing: no block, no choices and a job of another kind answer as they did.
    job.block = (vk::Buffer::null(), 0);
    assert_eq!(selection_copies_with(std::slice::from_ref(&job), &plan, None, buffer).err(), Some("lookup_block_unavailable"));
    let none = DrawLookupTables { entries: vec![], jobs: vec![vec![]], resident: true };
    assert_eq!(selection_copies_with(std::slice::from_ref(&job), &none, None, buffer).err(), Some("lookup_table_selection_unproven"));
    assert_eq!(selection_copies_with(&[], &DrawLookupTables::default(), None, buffer).unwrap().len(), 0);
}
