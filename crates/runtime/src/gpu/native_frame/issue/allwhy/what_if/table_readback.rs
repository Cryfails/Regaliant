//! Ordered command-time image table observations. The resolver writes
//! the words it actually read and the binding it published. The translated
//! lookup marks the slot branch reached by an active invocation.

use super::{At, Outcome, Scope, wifcomp::Check};
use crate::gpu::vk::ctx;
use ash::vk::{self, Handle};
use crate::gpu::native_frame::resolve::TexturePublication;
use std::sync::Arc;
use rdna::translate::{TABLE_PROBE_ENTRY_BYTES as ENTRY_BYTES, TABLE_PROBE_HEADER_BYTES as HEADER_BYTES,
    TABLE_PROBE_LOOKUP_BYTES as LOOKUP_BYTES, TABLE_PROBE_MAX_JOBS as MAX_JOBS,
    TABLE_PROBE_INSIDE_BIT, TABLE_PROBE_NULL_BIT, TABLE_PROBE_OUTSIDE_BIT, TABLE_PROBE_SUCCESS};
use rdna::kernels::{TABLE_ADDRESS_REFUSED, TABLE_ADDRESS_RESOLVED, TABLE_RESOLVER_MARK_OFFSET,
    TABLE_WORDS_READ, TABLE_WORDS_REFUSED, DISPATCH_GROUP_ACCEPTED, DISPATCH_GROUP_REFUSED};
use crate::gpu::native_frame::{compute::GuestRange, issue::allwhy::{WriterView, writer_log::ReadWriters}};
use rdna::seal::{Evaluation, Input, Occurrence, On, Provenance, RowKey, Run, TablePartition, TableProbeSeal};
use std::collections::HashMap;
use std::fmt::Write;

pub(in crate::gpu::native_frame) const OVERFLOW: &str = "table_probe_frame_budget";
const SLAB_BYTES: u64 = 4 * 1024 * 1024;
const ENTRY_WORDS: usize = ENTRY_BYTES as usize / 4;
const PENDING: u32 = u32::MAX;

const TABLE_ADDRESS: RowKey<'static> = RowKey {
    family: "wifcomp", owner: "compute/survey.rs::observe_table_rows", part: "0",
    check: "dispatch.resource.table_address", prerequisite: "actual resolver dereference for a table with proved extent",
};
const TABLE_WORDS: RowKey<'static> = RowKey {
    check: "dispatch.resource.table_words",
    prerequisite: "resolver consumed command-time T# words and published a binding or null",
    ..TABLE_ADDRESS
};
const TABLE_SELECTION: RowKey<'static> = RowKey {
    check: "dispatch.resource.table_selection",
    prerequisite: "active shader lookup selected a binding, null, or out-of-range index",
    ..TABLE_ADDRESS
};

fn resolver_input(
    row: RowKey<'static>, at: At, epoch: u64, run: Run, offer: u64, resource: usize, entry: usize,
    class: &'static str,
) -> Input {
    Input {
        row, scenario: "native", class, run,
        occurrence: Occurrence { command: at.cmd(), version: epoch, generation: 0 },
        provenance: Provenance::CommandOperand {
            facts: "fenced native table resolver record",
            resource: Some(resource), element: Some(entry as u64), operand: None,
        },
        device_offer: offer, specialization: "compute",
    }
}

fn lookup_input(
    at: At, epoch: u64, run: Run, offer: u64, class: &'static str,
    resource: usize, index: u32, entries: u32, slot: Option<u32>,
) -> Input {
    Input {
        row: TABLE_SELECTION, scenario: "native", class, run,
        occurrence: Occurrence { command: at.cmd(), version: epoch, generation: 0 },
        provenance: Provenance::DeviceTableLookup { resource, index, entries, slot },
        device_offer: offer, specialization: "compute",
    }
}

fn adopt(scope: &mut Scope, input: Input, selection: &FencedSelection, predicate: &'static str) {
    if matches!(input.run, Run::Replay { .. }) {
        scope.range_expected.push(input.clone());
    }
    let mut evaluation = Evaluation::<On>::begin(&mut scope.sealed, || input);
    crate::gpu::native_frame::compute::adopt_table_probe(selection, predicate, &mut evaluation);
}

#[derive(Clone, Copy, Debug)]
pub(in crate::gpu::native_frame) struct Request {
    pub table: usize,
    pub entry: usize,
    pub block_word: usize,
    pub resolver_job: Option<usize>,
    pub known_base: Option<u64>,
}

impl Request {
    fn instance(self) -> u64 {
        (self.table as u64) << 32 | self.entry as u64
    }
}

#[derive(Clone, Copy)]
pub(in crate::gpu::native_frame) struct Lookup {
    pub table: usize,
    pub entries: usize,
}

#[derive(Clone, Copy)]
pub(in crate::gpu::native_frame) struct DeviceRequest {
    pub resource: usize,
    pub table_entry: Option<usize>,
    pub job: usize,
}

pub(in crate::gpu::native_frame) struct ArgsRequest {
    pub job: usize,
    pub range: GuestRange,
    pub limits: [u32; 3],
    pub local: Option<[u32; 3]>,
    pub writers: WriterView,
}

const INDIRECT_GROUPS: RowKey<'static> = RowKey {
    family: "wifcomp", owner: "compute.rs::run_observation", part: "0",
    check: "dispatch.indirect.groups", prerequisite: "indirect launch per axis",
};

fn args_input(
    at: At, epoch: u64, run: Run, offer: u64, request: &ArgsRequest, axis: usize,
    raw: u32, groups: u32, refused: bool, writer: Option<rdna::seal::WriterInput>,
) -> Input {
    const CLASSES: [[&str; 2]; 3] = [["x-within", "x-over"], ["y-within", "y-over"], ["z-within", "z-over"]];
    Input {
        row: INDIRECT_GROUPS, scenario: "native", class: CLASSES[axis][usize::from(refused)], run,
        occurrence: Occurrence { command: at.cmd(), version: epoch, generation: at.submit },
        provenance: Provenance::DispatchIndirect {
            axis: axis as u8, raw, groups, limit: request.limits[axis],
            local_threads: request.local.map(|local| local[axis]),
            writer: writer.zip(request.writers.prefix().map(Into::into)),
        },
        device_offer: offer, specialization: "compute",
    }
}

fn record_args(
    scope: &mut Scope, at: At, epoch: u64, publication: &TexturePublication, record: &[u32; ENTRY_WORDS],
    request: &ArgsRequest, fixture: bool,
) {
    let Some((capture, offer)) = scope.range_replay_identity() else { return };
    let run = if fixture { Run::Fixture } else { Run::Replay { capture } };
    for axis in 0..3 {
        let mask = record[18 + axis];
        let refused = match mask {
            DISPATCH_GROUP_ACCEPTED => false,
            DISPATCH_GROUP_REFUSED => true,
            _ => continue,
        };
        let raw = record[8 + axis];
        let groups = record[11 + axis];
        let range = GuestRange { base: request.range.base + 4 * axis as u64, len: 4 };
        let attribution = ReadWriters::query(&request.writers, &[range], run);
        let writer = if attribution.refusal.is_none() && attribution.known.len() == 1 {
            attribution.known.into_iter().next()
        } else {
            None
        };
        let observed = FencedSelection { seal: publication.seal, mask };
        if let Some(writer) = writer {
            adopt(scope, args_input(at, epoch, run, offer, request, axis, raw, groups, refused, Some(writer)),
                &observed, "wifcomp.indirect.groups");
        }
        if fixture {
            adopt(scope, args_input(at, epoch, run, offer, request, axis, raw, groups, refused, None),
                &observed, "wifcomp.indirect.groups");
        }
    }
}

struct LookupRegion {
    lookup: Lookup,
    // Bytes from the start of this command's probe header.
    offset: u32,
    // All legal in-range indices get a cell, plus one cell for the
    // complementary class. Each in-range cell retains the adopted slot.
    partitions: [TablePartition; 2],
}

impl LookupRegion {
    fn mark(&self, words: &[u32], entry: usize) -> [u32; 2] {
        let start = self.offset as usize / 4 + entry * 2;
        [words[start], words[start + 1]]
    }
}

pub(in crate::gpu::native_frame) struct Ticket {
    at: At,
    slab: usize,
    offset: u64,
    bytes: u64,
    requests: Vec<Request>,
    device: Vec<DeviceRequest>,
    device_offset: u64,
    args: Option<ArgsRequest>,
    lookups: Vec<LookupRegion>,
    texture_publications: HashMap<u64, Arc<TexturePublication>>,
    #[cfg(test)]
    writer: Option<rdna::seal::WriterInput>,
    selection: Result<TableProbeSeal, &'static str>,
    epoch: u64,
    address: u64,
}

impl Ticket {
    pub fn address(&self) -> u64 { self.address }

    pub fn selection(&mut self, result: Result<TableProbeSeal, &'static str>) {
        self.selection = result;
    }

    pub(crate) fn publish_texture_views(&mut self, outputs: &[(usize, u64)], publication: TexturePublication) {
        let publication = Arc::new(publication);
        self.texture_publications.extend(outputs.iter().map(|&(_, address)| (address, Arc::clone(&publication))));
    }

    pub fn resolver_outputs(&self) -> Vec<(usize, u64)> {
        let sampled = self.requests.iter().enumerate().filter_map(|(i, request)| {
            Some((request.resolver_job?, self.address + HEADER_BYTES + i as u64 * ENTRY_BYTES))
        });
        let full = self.device.iter().enumerate().map(|(i, request)| {
            (request.job, self.address + self.device_offset + i as u64 * ENTRY_BYTES)
        });
        let args = self.args.iter().map(|request| {
            (request.job, self.address + self.device_offset + self.device.len() as u64 * ENTRY_BYTES)
        });
        sampled.chain(full).chain(args).collect()
    }
}

#[derive(Default)]
pub(in crate::gpu::native_frame) struct Probe {
    buffers: Vec<Buffers>,
    used: u64,
    allocation_refusal: Option<&'static str>,
    jobs: usize,
    queued: Vec<Ticket>,
    copies_recorded: bool,
    shaders: HashMap<vk::ShaderEXT, Result<crate::gpu::native_frame::compute::ReplayTableShader, &'static str>>,
    observations: Vec<Observation>,
    #[cfg(test)]
    fixture: bool,
}

impl Probe {
    pub fn remaining(&self) -> usize { MAX_JOBS - self.jobs }

    pub fn shader(
        &mut self, canonical: vk::ShaderEXT, create: impl FnOnce() -> Result<crate::gpu::native_frame::compute::ReplayTableShader, &'static str>,
    ) -> Result<crate::gpu::native_frame::compute::ReplayTableShader, &'static str> {
        *self.shaders.entry(canonical).or_insert_with(create)
    }

    pub fn begin(
        &mut self, at: At, cb: vk::CommandBuffer, requests: Vec<Request>, block: &[u32], epoch: u64,
        lookups: &[Lookup], mut device_requests: Vec<DeviceRequest>, args: Option<ArgsRequest>,
    ) -> Result<Ticket, &'static str> {
        if cb == vk::CommandBuffer::null() { return Err("table_probe_command_buffer_missing"); }
        if (requests.is_empty() && lookups.is_empty() && device_requests.is_empty() && args.is_none()) || requests.len() > self.remaining() {
            return Err(OVERFLOW);
        }
        if let Some(name) = self.allocation_refusal { return Err(name); }
        let header = HEADER_BYTES + requests.len() as u64 * ENTRY_BYTES + 4 * lookups.len() as u64;
        let mut bytes = header;
        let mut directory = Vec::with_capacity(lookups.len());
        for &lookup in lookups {
            if lookup.entries > rdna::translate::IMAGE_TABLE_MAX as usize {
                return Err("table_probe_extent_unregistered");
            }
            let offset = u32::try_from(bytes).map_err(|_| OVERFLOW)?;
            directory.push(LookupRegion { lookup, offset, partitions: [TablePartition::IndexExtent, TablePartition::SelectedSlot] });
            bytes += LOOKUP_BYTES * (lookup.entries as u64 + 1);
        }
        for sample in &requests {
            if let Some(job) = sample.resolver_job
                && let Ok(index) = device_requests.binary_search_by_key(&job, |request| request.job)
            {
                device_requests.remove(index);
            }
        }
        let device_offset = bytes;
        bytes += ENTRY_BYTES * (device_requests.len() as u64 + u64::from(args.is_some()));
        if header > 65536 || bytes > u64::from(u32::MAX) { return Err(OVERFLOW); }
        if self.buffers.last().is_none_or(|slab| bytes > slab.bytes - self.used) {
            match Buffers::new(bytes.max(SLAB_BYTES)) {
                Ok(buffer) => {
                    self.buffers.push(buffer);
                    self.used = 0;
                }
                Err(name) => {
                    self.allocation_refusal = Some(name);
                    return Err(name);
                }
            }
        }
        let slab = self.buffers.len() - 1;
        let buffers = &self.buffers[slab];
        let offset = self.used;
        self.used += bytes;
        self.jobs += requests.len();
        let mut initial = vec![0u32; header as usize / 4];
        initial[0] = requests.len() as u32;
        initial[1] = directory.len() as u32;
        for (i, request) in requests.iter().enumerate() {
            let start = HEADER_BYTES as usize / 4 + i * ENTRY_WORDS;
            initial[start] = request.table as u32;
            initial[start + 1] = request.entry as u32;
            initial[start + 4] = block[request.block_word];
            initial[start + 5] = PENDING;
        }
        let at_directory = HEADER_BYTES as usize / 4 + requests.len() * ENTRY_WORDS;
        for (word, lookup) in initial[at_directory..].iter_mut().zip(&directory) {
            *word = lookup.offset;
        }
        let raw = unsafe { std::slice::from_raw_parts(initial.as_ptr().cast::<u8>(), header as usize) };
        // Vulkan vkCmdUpdateBuffer requires a 4-byte aligned offset and
        // length. Each region is disjoint and belongs to this command.
        let initialized = vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER).src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_READ | vk::AccessFlags2::SHADER_STORAGE_WRITE);
        unsafe {
            let device = &ctx().device;
            device.cmd_update_buffer(cb, buffers.device.0, offset, raw);
            if bytes > header {
                device.cmd_fill_buffer(cb, buffers.device.0, offset + header, bytes - header, 0);
            }
            device.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&[initialized]));
        }
        Ok(Ticket {
            at, slab, offset, bytes, requests, lookups: directory, epoch,
            device: device_requests, device_offset, args, texture_publications: HashMap::new(),
            #[cfg(test)]
            writer: None,
            selection: Err("table_probe_shader_unavailable"), address: buffers.device.2 + offset,
        })
    }

    pub fn queue(&mut self, ticket: Ticket) {
        self.copies_recorded = false;
        self.queued.push(ticket);
    }

    pub(in crate::gpu::native_frame::issue) fn record_copies(&mut self, cmd: impl FnOnce() -> vk::CommandBuffer) {
        if self.queued.is_empty() || self.copies_recorded { return; }
        let cb = cmd();
        let mut ends = vec![0; self.buffers.len()];
        for ticket in &self.queued {
            ends[ticket.slab] = ends[ticket.slab].max(ticket.offset + ticket.bytes);
        }
        // Vulkan synchronization examples, "CPU read back of data written
        // by a compute shader": the dependency to HOST_READ is recorded
        // before the fence. The allocation is HOST_COHERENT.
        // VUID-vkCmdCopyBuffer-pRegions-00117: "Each memory location
        // accessed by this command must not be accessed by both a source
        // region and a destination region". The buffers own separate memory.
        let produced = vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::ALL_TRANSFER)
            .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE | vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COPY).dst_access_mask(vk::AccessFlags2::TRANSFER_READ);
        let copied = vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COPY).src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::HOST).dst_access_mask(vk::AccessFlags2::HOST_READ);
        unsafe {
            let device = &ctx().device;
            device.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&[produced]));
            for (buffers, copied) in self.buffers.iter().zip(ends) {
                if copied != 0 {
                    let region = vk::BufferCopy::default().size(copied);
                    device.cmd_copy_buffer(cb, buffers.device.0, buffers.host.0, &[region]);
                }
            }
            device.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&[copied]));
        }
        self.copies_recorded = true;
    }

    /// Read once after the replay's existing successful fence.
    pub(super) fn after_fence(&mut self, scope: &mut Scope) {
        if !std::mem::take(&mut self.copies_recorded) { return; }
        for ticket in self.queued.drain(..) {
            let buffers = &self.buffers[ticket.slab];
            // The mapping is aligned and host coherent. Ticket owns the
            // disjoint region, copied after this dispatch in the command stream.
            let base = unsafe { buffers.host.2.add(ticket.offset as usize) };
            let words = unsafe { std::slice::from_raw_parts(base.cast::<u32>(), ticket.bytes as usize / 4) };
            #[cfg(test)]
            let fixture = self.fixture;
            #[cfg(not(test))]
            let fixture = false;
            #[cfg(test)]
            let writer = ticket.writer;
            #[cfg(not(test))]
            let writer: Option<rdna::seal::WriterInput> = None;
            for (i, request) in ticket.requests.into_iter().enumerate() {
                let offset = HEADER_BYTES + i as u64 * ENTRY_BYTES;
                let address = unsafe { base.add(offset as usize).cast::<u32>() };
                let mut record = [0; ENTRY_WORDS];
                unsafe { std::ptr::copy_nonoverlapping(address, record.as_mut_ptr(), record.len()) };
                if ticket.selection.is_ok()
                    && let Ok(index) = ticket.lookups.binary_search_by_key(&request.table, |region| region.lookup.table)
                {
                    let region = &ticket.lookups[index];
                    if request.entry < region.lookup.entries {
                        [record[2], record[16]] = region.mark(words, request.entry);
                    }
                    if request.entry == 0 {
                        record[2] |= region.mark(words, region.lookup.entries)[0] & TABLE_PROBE_OUTSIDE_BIT;
                    }
                }
                let found = Observation { at: ticket.at, request, record, selection: ticket.selection };
                found.evaluate(scope);
                if let Some(publication) = ticket.texture_publications.get(&(ticket.address + offset))
                    && record[0] as usize == request.table && record[1] as usize == request.entry
                {
                    if request.resolver_job.is_some() && record[5] != PENDING {
                        record_resolver(scope, ticket.at, ticket.epoch, publication, &record, request.table,
                            request.entry, request.entry == 0 && request.known_base.is_none(), fixture);
                    }
                    if found.selection.is_ok() && record[2] & TABLE_PROBE_INSIDE_BIT != 0 {
                        record_texture(scope, ticket.at, ticket.epoch, publication, &record, record[16],
                            request.table, Some(request.entry), fixture, writer.clone());
                    }
                }
                self.observations.push(found);
            }
            let args_offset = ticket.device_offset + ticket.device.len() as u64 * ENTRY_BYTES;
            for (i, request) in ticket.device.into_iter().enumerate() {
                let offset = ticket.device_offset + i as u64 * ENTRY_BYTES;
                let Some(publication) = ticket.texture_publications.get(&(ticket.address + offset)) else { continue };
                let address = unsafe { base.add(offset as usize).cast::<u32>() };
                let mut record = [0; ENTRY_WORDS];
                unsafe { std::ptr::copy_nonoverlapping(address, record.as_mut_ptr(), record.len()) };
                let slot = if let Some(entry) = request.table_entry {
                    record_resolver(scope, ticket.at, ticket.epoch, publication, &record, request.resource,
                        entry, false, fixture);
                    if ticket.selection.is_err() { continue; }
                    let Ok(index) = ticket.lookups.binary_search_by_key(&request.resource, |region| region.lookup.table) else { continue };
                    let region = &ticket.lookups[index];
                    if entry >= region.lookup.entries { continue; }
                    let mark = region.mark(words, entry);
                    if mark[0] & TABLE_PROBE_INSIDE_BIT == 0 { continue; }
                    record[0] = request.resource as u32;
                    record[1] = entry as u32;
                    record[2] = mark[0];
                    record[16] = mark[1];
                    if fixture {
                        let request = Request { table: request.resource, entry, block_word: 0, resolver_job: Some(request.job), known_base: None };
                        self.observations.push(Observation { at: ticket.at, request, record, selection: ticket.selection });
                    }
                    mark[1]
                } else {
                    record[4]
                };
                record_texture(scope, ticket.at, ticket.epoch, publication, &record, slot,
                    request.resource, request.table_entry, fixture, writer.clone());
            }
            if let Some(request) = ticket.args.as_ref() {
                if let Some(publication) = ticket.texture_publications.get(&(ticket.address + args_offset)) {
                    let start = args_offset as usize / 4;
                    let record = words[start..start + ENTRY_WORDS].try_into().expect("checked ticket extent");
                    record_args(scope, ticket.at, ticket.epoch, publication, record, request, fixture);
                }
            }
            for region in ticket.lookups {
                let lookup = region.lookup;
                let row = super::wifrange::replay_row("compute.rs::read_table", "table.select.index_domain");
                let seal = match ticket.selection {
                    Ok(seal) => seal,
                    Err(source) => {
                        if !fixture {
                            scope.replay_finding(ticket.at, Some(row), "fenced_shader_lookup", "lookup_marker_missing",
                                format_args!("table={} epoch={} slab={} offset={} cause={source:?}",
                                    lookup.table, ticket.epoch, ticket.slab, ticket.offset + u64::from(region.offset)));
                        }
                        continue;
                    }
                };
                let mut reached = false;
                for entry in 0..=lookup.entries {
                    let [mask, payload] = region.mark(words, entry);
                    if mask == 0 { continue; }
                    reached = true;
                    let valid = FencedSelection { seal, mask }.record(
                        scope, ticket.at, ticket.epoch, &region, entry, payload, fixture,
                    );
                    if !fixture && !valid {
                        scope.replay_finding(ticket.at, Some(row), "fenced_shader_lookup", "lookup_marker_invalid",
                            format_args!("table={} epoch={} entry={entry} mask={mask:#x} payload={payload}",
                                lookup.table, ticket.epoch));
                    }
                }
                if !fixture && !reached {
                    // This capture does not establish that the shader reached
                    // the lookup site. An untouched cell cannot prove a loss.
                    scope.replay_finding(ticket.at, Some(row), "fenced_shader_lookup", "lookup_reach_unproved",
                        format_args!("table={} epoch={} slab={} offset={}",
                            lookup.table, ticket.epoch, ticket.slab, ticket.offset + u64::from(region.offset)));
                }
            }
        }
    }

    pub(super) fn report(&self, text: &mut String) {
        for found in &self.observations {
            let r = &found.record;
            let address = found.table_base();
            let binding = (found.request.resolver_job.is_none() || r[5] != PENDING).then_some(r[4]);
            let _ = write!(text, "table_probe queue={} seq={} table={} entry={} address={address:?} binding={binding:?} selection={:#x} selected_binding={}",
                found.at.queue, found.at.seq, found.request.table, found.request.entry, r[2], r[16]);
            if found.request.resolver_job.is_some() && r[5] != PENDING {
                let words = &r[8..8 + (r[3] as usize).min(8)];
                let _ = write!(text, " resolver_status={} tsharp={words:08x?}", r[5]);
            }
            text.push('\n');
        }
    }
}

impl Drop for Probe {
    fn drop(&mut self) {
        if !self.shaders.values().any(Result::is_ok) { return; }
        if let Some(direct) = &ctx().direct {
            for shader in self.shaders.values().filter_map(|result| result.as_ref().ok()) {
                unsafe { direct.shaders.destroy_shader(shader.shader, None) };
            }
        }
    }
}

struct Observation {
    at: At,
    request: Request,
    record: [u32; ENTRY_WORDS],
    selection: Result<TableProbeSeal, &'static str>,
}

/// Created only from the private slot after Probe::after_fence has read it.
pub(in crate::gpu::native_frame) struct FencedSelection {
    seal: TableProbeSeal,
    mask: u32,
}

impl FencedSelection {
    pub(in crate::gpu::native_frame) fn marker(&self) -> (&TableProbeSeal, u32) {
        (&self.seal, self.mask)
    }
    fn record(
        &self, scope: &mut Scope, at: At, epoch: u64, region: &LookupRegion, entry: usize, payload: u32, fixture: bool,
    ) -> bool {
        use super::wifrange::replay_row;
        let lookup = region.lookup;
        let [extent, selection] = region.partitions;
        let mask = self.mask;
        let bound = mask & TABLE_PROBE_SUCCESS != 0;
        let null = mask & TABLE_PROBE_NULL_BIT != 0;
        let inside = mask & TABLE_PROBE_INSIDE_BIT != 0;
        let outside = mask & TABLE_PROBE_OUTSIDE_BIT != 0;
        if (bound && null) || (bound || null) != inside || (inside && bound != (payload != 0))
            || outside == inside || outside != (entry == lookup.entries)
            || (outside && (payload as usize) < lookup.entries)
        {
            return false;
        }
        let Some((capture, device_offer)) = scope.range_replay_identity() else { return false };
        let occurrence = Occurrence { command: at.cmd(), version: epoch, generation: 0 };
        let index = if inside { entry as u32 } else { payload };
        let run = if fixture { Run::Fixture } else { Run::Replay { capture } };
        let mut adopt_lookup = |mask, class, predicate| adopt(scope,
            lookup_input(at, epoch, run, device_offer, class, lookup.table, index, lookup.entries as u32,
                inside.then_some(payload)), &FencedSelection { seal: self.seal, mask }, predicate);
        if inside {
            adopt_lookup(TABLE_PROBE_INSIDE_BIT, "inside", "table.select.index_domain");
            adopt_lookup(mask, if bound { "bound" } else { "null" }, "table.read.selected_slot");
        } else {
            adopt_lookup(TABLE_PROBE_OUTSIDE_BIT, "outside", "table.select.index_domain");
        }
        let rows = [
            ("compute.rs::read_table", "table.read.selected_slot", "table.read.selected_slot", Some(selection), inside),
            ("compute.rs::read_table", "table.select.index_domain", "table.select.index_domain", Some(extent), inside || outside),
            ("issue/allwhy/what_if.rs::Scope::fence", "table.select.index_rejected", "table.select.index_domain", None, inside || outside),
            ("issue/allwhy/what_if.rs::Scope::fence", "table.select.null_selected", "table.read.selected_slot", Some(selection), inside),
        ];
        for (owner, check, predicate, partition, reached) in rows {
            if !reached { continue; }
            let mut adopt = |mask, class| {
                let provenance = Provenance::TableLookup {
                    resource: lookup.table, index, entries: lookup.entries as u32,
                    slot: inside.then_some(payload), partition,
                };
                let input = Input {
                    row: replay_row(owner, check), scenario: "native",
                    class, occurrence, run, provenance, device_offer, specialization: "compute",
                };
                if !fixture {
                    scope.range_expected.push(input.clone());
                }
                let mut evaluation = Evaluation::<On>::begin(&mut scope.sealed, || input);
                crate::gpu::native_frame::compute::adopt_table_probe(&FencedSelection { seal: self.seal, mask }, predicate, &mut evaluation);
            };
            if predicate == "table.read.selected_slot" {
                adopt(mask, if bound { "bound" } else { "null" });
            } else {
                if inside { adopt(TABLE_PROBE_INSIDE_BIT, "inside"); }
                if outside { adopt(TABLE_PROBE_OUTSIDE_BIT, "outside"); }
            }
        }
        true
    }
}

fn record_resolver(
    scope: &mut Scope, at: At, epoch: u64, publication: &TexturePublication, record: &[u32; ENTRY_WORDS],
    table: usize, entry: usize, need_address: bool, fixture: bool,
) {
    let Some((capture, offer)) = scope.range_replay_identity() else { return };
    let run = if fixture { Run::Fixture } else { Run::Replay { capture } };
    let mask = record[TABLE_RESOLVER_MARK_OFFSET as usize / 4];
    let address = mask & (TABLE_ADDRESS_RESOLVED | TABLE_ADDRESS_REFUSED);
    let words = mask & (TABLE_WORDS_READ | TABLE_WORDS_REFUSED);
    let count = record[3];
    if count > 8 || address != if count > 0 { TABLE_ADDRESS_RESOLVED } else { TABLE_ADDRESS_REFUSED }
        || words != if count == 8 { TABLE_WORDS_READ } else { TABLE_WORDS_REFUSED }
    {
        return;
    }
    for (row, class, predicate) in [
        (TABLE_ADDRESS, if count > 0 { "resolved" } else { "refused" }, "wifcomp.table.address"),
        (TABLE_WORDS, if count == 8 { "complete" } else { "short" }, "wifcomp.table.words"),
    ] {
        if row == TABLE_ADDRESS && !need_address { continue; }
        adopt(scope, resolver_input(row, at, epoch, run, offer, table, entry, class),
            &FencedSelection { seal: publication.seal, mask }, predicate);
    }
}

fn record_texture(
    scope: &mut Scope, at: At, epoch: u64, publication: &TexturePublication, r: &[u32; ENTRY_WORDS],
    selected_slot: u32, resource: usize, element: Option<usize>, fixture: bool, writer: Option<rdna::seal::WriterInput>,
) {
    use rdna::kernels::{TEXTURE_PROBE_ACCEPTED, TEXTURE_PROBE_MISMATCHED, TEXTURE_PROBE_WRONG_LAYOUT};
    if r[3] != 8 || r[4] != selected_slot { return; }
    let Some(view) = publication.views.get(&(r[18], r[19])) else { return };
    if u32::from(view.layout_ok) != r[20] { return; }
    let class = match r[17] {
        TEXTURE_PROBE_ACCEPTED if r[5] == 0 && selected_slot != 0 => "bound",
        TEXTURE_PROBE_MISMATCHED if r[5] == rdna::translate::ring::CODE_DESC_GPU_SPEC_DIFFERS && selected_slot == 0 => "mismatched",
        TEXTURE_PROBE_WRONG_LAYOUT if r[5] == rdna::translate::ring::CODE_DESC_GPU_LAYOUT && selected_slot == 0 => "wrong-layout",
        _ => return,
    };
    let Some((capture, device_offer)) = scope.range_replay_identity() else { return };
    let key = "descriptor.tsharp.spec";
    let run = if fixture { Run::Fixture } else { Run::Replay { capture } };
    let address = u64::from(r[6]) | u64::from(r[7]) << 32;
    let writer = writer.filter(|writer| writer.bytes.start == address && writer.run == run);
    let mut evaluation = Evaluation::<On>::begin(&mut scope.sealed, || Input {
        row: super::wifrange::replay_row("images/tsharp.rs::texture_spec_mapped", key),
        scenario: if fixture { "native" } else { "observed" },
        class,
        occurrence: Occurrence { command: at.cmd(), version: epoch, generation: publication.version },
        run,
        provenance: Provenance::TextureBinding {
            resource, element, address: (address != 0).then_some(address), binding: r[18], slot: r[19],
            view: view.view.as_raw(), image: view.image.as_raw(), publication: publication.version,
            declared_layout: view.declared.as_raw(), actual_layout: view.actual.as_raw(),
            words: r[8..16].try_into().expect("T# occupies eight dwords"), writer,
        },
        device_offer,
        specialization: "compute",
    });
    let observed = FencedSelection { seal: publication.seal, mask: r[17] };
    crate::gpu::native_frame::compute::adopt_table_probe(&observed, key, &mut evaluation);
}

impl Observation {
    fn table_base(&self) -> Option<u64> {
        self.request.known_base.or_else(|| {
            let r = &self.record;
            let address = u64::from(r[6]) | u64::from(r[7]) << 32;
            (r[5] != PENDING && r[3] != 0 && address < (1 << rdna::kernels::POINTER_ADDR_BITS))
                .then(|| address.checked_sub(32 * self.request.entry as u64)).flatten()
        })
    }

    fn evaluate(&self, scope: &mut Scope) {
        let r = &self.record;
        let request = self.request;
        let instance = request.instance();
        if r[0] as usize != request.table || r[1] as usize != request.entry {
            for check in [Check::TableAddress, Check::TableWords, Check::TableSelection] {
                scope.check(self.at, check.rule(), 0, Outcome::Unresolved("table_probe_record_identity_mismatch"), Some(instance));
            }
            return;
        }
        if request.resolver_job.is_some() {
            forget(scope, self.at, Check::TableWords, request.table as u64);
            if request.entry == 0 && request.known_base.is_none() {
                forget(scope, self.at, Check::TableAddress, request.table as u64);
            }
            if r[5] == PENDING {
                scope.check(self.at, Check::TableWords.rule(), 0, Outcome::Unresolved("table_probe_resolver_unavailable"), Some(instance));
                if request.known_base.is_none() && request.entry == 0 {
                    scope.check(self.at, Check::TableAddress.rule(), 0, Outcome::Unresolved("table_probe_resolver_unavailable"), Some(instance));
                }
            } else {
                if request.known_base.is_none() && request.entry == 0 {
                    let address = self.table_base();
                    let route = if address.is_some() { "table_address_resolved" } else { "table_address_refused" };
                    scope.native(self.at, Check::TableAddress.rule(), 0,
                        Outcome::Selector { taken: address.is_some(), route }, address,
                        address.is_none().then(|| resolver_reason(r[5])));
                }
                let complete = r[3] == 8;
                let route = if complete { "table_words_read" } else { "table_word_read_refused" };
                scope.native(self.at, Check::TableWords.rule(), 0,
                    Outcome::Selector { taken: complete, route }, Some(instance),
                    (!complete).then(|| resolver_reason(r[5])));
                for k in 0..r[3].min(8) {
                    scope.native(self.at, Check::TableWord.rule(), k as u8,
                        Outcome::Exact(true), Some(u64::from(r[8 + k as usize])), None);
                }
            }
        }
        forget(scope, self.at, Check::TableSelection, instance);
        if let Err(name) = self.selection {
            scope.check(self.at, Check::TableSelection.rule(), 0, Outcome::Unresolved(name), Some(instance));
        } else {
            if r[2] & TABLE_PROBE_SUCCESS != 0 {
                scope.native(self.at, Check::TableSelection.rule(), 0,
                    Outcome::Selector { taken: true, route: "table_selected_binding" }, Some(u64::from(r[16])), None);
            }
            if r[2] & TABLE_PROBE_NULL_BIT != 0 {
                scope.native(self.at, Check::TableSelection.rule(), 0,
                    Outcome::Selector { taken: false, route: "table_selected_null" }, Some(instance), None);
            }
            if r[2] & TABLE_PROBE_OUTSIDE_BIT != 0 {
                scope.native(self.at, Check::TableSelection.rule(), 1,
                    Outcome::Selector { taken: false, route: "table_selected_outside_extent" }, Some(instance), None);
            }
            if r[2] == 0 {
                scope.check(self.at, Check::TableSelection.rule(), 0, Outcome::NotApplicable("table_slot_not_selected"), Some(instance));
            }
        }
    }
}

fn resolver_reason(code: u32) -> &'static str {
    crate::gpu::native_frame::ring::code_name(code).unwrap_or("table_probe_resolver_status_unrecognized")
}

fn forget(scope: &mut Scope, at: At, rule: Check, value: u64) {
    if let Some(checks) = scope.checks.get_mut(&at) {
        checks.retain(|check| check.rule != rule.rule() || check.value != Some(value) || !matches!(check.outcome,
            Outcome::Unresolved("device_table_address" | "device_table_words" | "null_slot_selection_on_device" | "unproved_slot_selection_on_device")
            | Outcome::NotApplicable("entry_not_null_or_unproved")));
    }
}

struct Buffers {
    device: (vk::Buffer, vk::DeviceMemory, u64),
    host: (vk::Buffer, vk::DeviceMemory, *mut u8),
    bytes: u64,
}

// Only the recording thread accesses the mapping and only after the fence.
unsafe impl Send for Buffers {}

impl Buffers {
    fn new(bytes: u64) -> Result<Self, &'static str> {
        let c = ctx();
        if !c.device_addresses { return Err("table_probe_device_address_unavailable"); }
        let device = c.device_buffer_addressed(bytes, vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST)
            .map_err(|_| "table_probe_device_buffer_unavailable")?;
        match c.host_buffer(bytes, vk::BufferUsageFlags::TRANSFER_DST) {
            Ok(host) => Ok(Self { device, host, bytes }),
            Err(_) => {
                unsafe {
                    c.device.destroy_buffer(device.0, None);
                    c.device.free_memory(device.1, None);
                }
                Err("table_probe_host_buffer_unavailable")
            }
        }
    }
}

impl Drop for Buffers {
    fn drop(&mut self) {
        let device = &ctx().device;
        unsafe {
            device.unmap_memory(self.host.1);
            device.destroy_buffer(self.host.0, None);
            device.free_memory(self.host.1, None);
            device.destroy_buffer(self.device.0, None);
            device.free_memory(self.device.1, None);
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::gpu::native_frame::{
        bindless::{self, Key, Purpose, TableLayout, ViewInfo},
        compute::{ComputeObject, CsGpu, VkGpu},
        issue::{arena::{DevRun, DeviceRuns, Written}, barrier::VkRecorder, seam::{BufRef, Recorder}},
        resolve::{Chain, Job, Op, Src, Stamp},
    };
    use crate::gpu::native_pass::direct::store::{
        compute::{ComputeRegs, native_spec}, computevk::table_probe_words,
    };
    use crate::gpu::native_pass::direct::work::{DeviceWork, Site};
    use rdna::{analysis::ResKind, translate as tr};
    use std::sync::Arc;

    pub(in crate::gpu::native_frame) fn table_readback_witnesses(visit: &mut impl FnMut(&Scope)) {
        visit(&capture_table_readback().0);
    }

    pub(crate) fn sealed_table_decisions() -> &'static (rdna::seal::WitnessBatch, Vec<Input>) {
        static CAPTURE: std::sync::OnceLock<(rdna::seal::WitnessBatch, Vec<Input>)> = std::sync::OnceLock::new();
        CAPTURE.get_or_init(|| {
            let (scope, expected) = capture_table_readback();
            (scope.sealed, expected)
        })
    }

    fn indirect_group_gpu_witnesses(
        scope: &mut Scope, gpu: &mut VkGpu, rec: &mut VkRecorder, guest: vk::Buffer, device: u64,
        guest_base: u64, runs: &DeviceRuns, expected: &mut Vec<Input>,
    ) {
        use crate::gpu::native_frame::issue::allwhy::{CollectWithWhatIf as D, ReplayDiagnostics};
        use crate::gpu::native_frame::issue::allwhy::writer_log::{
            ExecutedWrite, Extent, Predication, Resource, Strength, WriterFence, WriterFences, WriterOwner,
        };
        use crate::gpu::native_frame::issue::seam::Unrun;
        use crate::gpu::native_frame::resolve::ArgsJob;
        let mut collected = D::start(&Default::default(), 3);
        let frame = D::collecting(&mut collected);
        let mut fence = WriterFences::default();
        fence.attach(frame);
        let range = GuestRange { base: guest_base + 16, len: 12 };
        let placed = BufRef { buffer: guest, offset: 16, len: 12 };
        let at = |seq| At { queue: 0, submit: 1, seq, packet: 0 };
        let writer = |seq| WriterOwner { at: at(seq), opcode: 0 };
        let mut unrun = Unrun { cmd: at(19).cmd(), ..Unrun::default() };
        unrun.note(range);
        frame.import_writer_notes(&unrun, Some(writer(19)));

        let cases = [
            (21, [0, 65_536, u32::MAX], [0, 65_536, u32::MAX], None, [false, false, true]),
            (23, [65_536, 65_537, 0], [65_536, 65_537, 0], None, [true, true, false]),
            (25, [196_605, 262_145, u32::MAX], [65_535, 65_537, 536_870_912], Some([3, 4, 8]), [false, true, false]),
            (27, [196_606, 262_144, 0], [65_536, 65_536, 0], Some([3, 4, 8]), [true, false, false]),
        ];
        let limits = [65_535, 65_536, u32::MAX - 1];
        let missing_view = frame.writer_read_view(&unrun, None);
        rec.cp_write(placed, &[1, 1, 1]).unwrap();
        let snapshot_facts = |epoch| super::super::Indirect {
            values: [None; 3], partial: [(0, 0); 3], local: [Some(1); 3], max_groups: limits,
            start: [Some(0); 3], threads: false, epoch,
        };
        let mut pending_snapshot = Vec::new();
        let mut record_snapshot = |scope: &mut Scope, rec: &mut VkRecorder, seq, class, view: WriterView, owner| {
            let facts = snapshot_facts(rec.write_epoch());
            scope.snapshot(at(seq), range, facts, Ok(placed), rec, Some(view.clone()));
            pending_snapshot.push((seq, facts.epoch, class, view, owner));
        };
        record_snapshot(scope, rec, 20, "writer_unrecorded", missing_view, 19);
        let mut expected_groups = Vec::new();
        for (seq, raw, groups, local, refused) in cases {
            let reserve = frame.reserve_writer(&unrun, Extent::exact(range).unwrap(), ExecutedWrite {
                owner: Some(writer(seq - 1)), strength: Strength::Definite, resource: Resource::Buffer,
                predication: Predication::Unconditional, origin: None,
            }, false);
            rec.cp_write(placed, &raw).unwrap();
            frame.finish_writer(reserve, true);
            let writers = frame.writer_read_view(&unrun, None);
            if seq == 21 {
                record_snapshot(scope, rec, seq, "known", writers.clone(), seq - 1);
            }
            let (dst, offset, _) = gpu.args_alloc(12).unwrap();
            let job = Job::args(ArgsJob {
                src: device + 16, guest: range.base, form: rdna::kernels::ARGS_FORM_DISPATCH,
                count: 1, flags: if local.is_some() { rdna::kernels::ARGS_THREAD_DIMS } else { 0 },
                src_stride: 12, dst_stride: 12, index_elems: 0, count_src: 0, count_dst: 0,
                limits, local: local.unwrap_or([1; 3]),
            }, (dst, offset));
            let request = ArgsRequest { job: 0, range, limits, local, writers };
            let stamp = Stamp { recording: rec.recording(), start: rec.write_epoch(), now: rec.write_epoch() };
            let cb = rec.cmd();
            let ring = rec.ring().address();
            let mut ticket = scope.shader_probe.begin(at(seq), cb, Vec::new(), &[], stamp.now,
                &[], Vec::new(), Some(request)).unwrap();
            let outputs = ticket.resolver_outputs();
            let (recorded, publication) = gpu.resolve_table_probe(cb, &[job], stamp, seq as u32, 0, ring,
                runs, true, None, &outputs, None).unwrap();
            assert!(recorded);
            ticket.publish_texture_views(&outputs, publication.expect("indirect resolver ran with its observation slot"));
            let request = ticket.args.as_ref().unwrap();
            for axis in 0..3 {
                expected.push(args_input(at(seq), stamp.now, Run::Fixture, 1, request, axis,
                    raw[axis], groups[axis], refused[axis], None));
                expected_groups.push((seq, stamp.now, request.range, request.limits, request.local,
                    request.writers.clone(), axis, raw[axis], groups[axis], refused[axis]));
            }
            scope.shader_probe.queue(ticket);
            rec.read_unbounded();
        }
        // Model a conditional device writer over the previous definite argument write.
        // Its implementation may leave the old contents in place.
        let uncertain = frame.reserve_writer(&unrun, Extent::exact(range).unwrap(), ExecutedWrite {
            owner: Some(writer(28)), strength: Strength::May, resource: Resource::Buffer,
            predication: Predication::Unproved, origin: None,
        }, false);
        frame.finish_writer(uncertain, true);
        let view = frame.writer_read_view(&unrun, None);
        record_snapshot(scope, rec, 29, "writer_ambiguous", view, 19);

        scope.shader_probe.record_copies(|| rec.cmd());
        rec.submit_wait().unwrap();
        fence.finish(true);
        for (seq, epoch, range, limits, local, writers, axis, raw, groups, refused) in expected_groups {
            let axis_range = GuestRange { base: range.base + 4 * axis as u64, len: 4 };
            let exact = ReadWriters::query(&writers, &[axis_range], Run::Fixture);
            assert_eq!(exact.refusal, None);
            let known = exact.known.into_iter().next().unwrap();
            assert_eq!(known.writer.command, at(seq - 1).cmd());
            let request = ArgsRequest { job: 0, range, limits, local, writers };
            expected.push(args_input(at(seq), epoch, Run::Fixture, 1, &request, axis, raw, groups, refused, Some(known)));
        }
        for (seq, epoch, class, view, owner) in pending_snapshot {
            let state = ReadWriters::query(&view, &[range], Run::Fixture);
            let writer = if class == "known" { state.known.into_iter().next().unwrap() } else { state.tainted.unwrap() };
            assert_eq!(writer.writer.command, at(owner).cmd());
            expected.push(Input {
                row: crate::gpu::native_frame::compute::indirect_seal::SNAPSHOT, run: Run::Fixture,
                class, scenario: "snapshot", occurrence: Occurrence { command: at(seq).cmd(), version: epoch, generation: 1 },
                provenance: Provenance::OrderedWriter { writer, read: view.prefix().unwrap().into() },
                device_offer: 0, specialization: "indirect argument snapshot",
            });
        }
    }

    #[test]
    fn compute_table_and_indirect_readbacks_match_launch_expectations() {
        let (batch, expected) = sealed_table_decisions();
        let checked = expected.iter().filter(|input| input.row.family == "wifcomp");
        for input in checked {
            assert!(batch.events().any(|(_, _, seen)| seen == input), "{input:?}");
        }
    }

    fn capture_table_readback() -> (Scope, Vec<Input>) {
        let _device = crate::mem::test_state::DEVICE.lock();
        let _stream = bindless::one_stream();
        crate::gpu::vk::init().expect("device for table probe witness");
        let c = ctx();
        let mut scope = Scope::default();
        scope.range_seal_capture = Some((1, 1));
        scope.shader_probe.fixture = true;
        let mut gpu = VkGpu::new();
        let mut rec = VkRecorder::new(Vec::new(), Arc::new(Written::default())).unwrap();
        let format = vk::Format::R8G8B8A8_UNORM;
        let tex_range = vk::ImageSubresourceRange::default().aspect_mask(vk::ImageAspectFlags::COLOR)
            .level_count(1).layer_count(1);
        let (image, image_memory, view) = unsafe {
            let image = c.device.create_image(&vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D).format(format).mip_levels(1).array_layers(1)
                .extent(vk::Extent3D { width: 1, height: 1, depth: 1 }).samples(vk::SampleCountFlags::TYPE_1)
                .usage(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST), None).unwrap();
            let req = c.device.get_image_memory_requirements(image);
            let memory = c.alloc(req, vk::MemoryPropertyFlags::DEVICE_LOCAL).unwrap();
            c.device.bind_image_memory(image, memory, 0).unwrap();
            let view = c.device.create_image_view(&vk::ImageViewCreateInfo::default().image(image)
                .view_type(vk::ImageViewType::TYPE_2D).format(format).subresource_range(tex_range), None).unwrap();
            (image, memory, view)
        };
        let transition = |cb, from, to| {
            let barrier = vk::ImageMemoryBarrier2::default().image(image).subresource_range(tex_range)
                .old_layout(from).new_layout(to).src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS).src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE);
            unsafe { c.device.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(&[barrier])); }
            bindless::note_layout(image, to);
        };
        bindless::note_view(view, ViewInfo { image, base: 0x10000, levels: (0, 1), layers: (0, 1),
            aspect: vk::ImageAspectFlags::COLOR.as_raw() });
        transition(rec.cmd(), vk::ImageLayout::UNDEFINED, vk::ImageLayout::GENERAL);
        let (set_layout, binding, slot, t) = {
            let mut table = bindless::table().expect("bindless device for table probe witness");
            let binding = tr::bindless_sampled_binding(tr::bindless_dim(tr::ImageDim::D2), tr::NumClass::Float);
            // RDNA2 ISA Table 45, a 1x1 2D T# of the actual view's Vulkan format.
            let t = [0x100, 56 << 20, 0, 0x9000_0fac, 0, 0, 0, 0];
            let slot = table.sampled(view, vk::ImageLayout::GENERAL, binding, Some(Key::tsharp(&t, Purpose::Sampled))).unwrap();
            assert_eq!(slot.binding, binding);
            drop(table);
            (bindless::set_layout().unwrap(), binding, slot.index, t)
        };
        let op = rdna::tables::MIMG.iter().find(|(_, n)| n.split('/').next() == Some("image_load")).unwrap().0;
        // RDNA2 SMEM and MIMG: load the table T# with an SGPR byte
        // offset, then issue an image_load on the selected entry.
        let code = [0xf40c_0200, 0x0400_0000, 0xbf8c_c07f,
            (0x3c << 26) | (u32::from(op) << 18) | (0xf << 8) | (1 << 3),
            (4 << 8) | (2 << 16), 0xbf81_0000];
        let insts = rdna::decode_native_program(&code).unwrap();
        let regs = ComputeRegs { rsrc1: 0, rsrc2: (4 << 1) | (1 << 7), num_thread: [1; 3] };
        let plan = rdna::analysis::analyze_native(&insts, 4, 0, &Default::default());
        let resource = plan.resources.iter().position(|r| r.kind == ResKind::ImageTable).unwrap();
        let specs = plan.resources.iter().map(|res| match res.kind {
            ResKind::Global => tr::ResSpec::Global,
            ResKind::ImageTable => tr::ResSpec::Image { dim: tr::ImageDim::D2, class: tr::NumClass::Float, depth: false },
            kind => panic!("unexpected table witness resource {kind:?}"),
        }).collect();
        let mut spec = native_spec(&regs, false, specs);
        spec.bindless = true;
        spec.addresses = true;
        let layouts = [set_layout];
        let pipeline_layout = unsafe { c.device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default()
            .set_layouts(&layouts).push_constant_ranges(&bindless::PUSH_RANGE), None) }.unwrap();
        // The test's Vulkan context leaves the optional shader-object
        // feature disabled. A compute pipeline executes the exact replay
        // SPIR-V using the same bindless and push-constant interface.
        let (code, seal) = table_probe_words(&insts, &spec).unwrap();
        let shader = unsafe { c.device.work_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None, Site::Exec) }.unwrap();
        let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(shader).name(c"main");
        let pipeline = unsafe { c.device.work_compute_pipelines(vk::PipelineCache::null(),
            &[vk::ComputePipelineCreateInfo::default().stage(stage).layout(pipeline_layout)], None, Site::Exec) }.unwrap()[0];
        unsafe { c.device.destroy_shader_module(shader, None) };
        let object = ComputeObject { shader: vk::ShaderEXT::null(), set_layout, pipeline_layout, push: false, sgpr_pc: false, bindless: true,
            addresses: true, lod_stats: false, local_size: [1; 3] };
        let usage = vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::STORAGE_BUFFER;
        let (guest, guest_mem, device) = c.device_buffer_addressed(256, usage).unwrap();
        let guest_base = 0x1_0000_0000u64;
        let runs = DeviceRuns { version: 1, runs: Arc::new(vec![DevRun { start: guest_base, end: guest_base + 256, dev: device }]) };
        let (table_offset, miss_offset) = (64, 128);
        let miss = [1, 2, 3, 4, 5, 6, 7, 8];
        rec.cp_write(BufRef { buffer: guest, offset: table_offset, len: 32 }, &t).unwrap();
        rec.cp_write(BufRef { buffer: guest, offset: miss_offset, len: 32 }, &miss).unwrap();
        let row = TableLayout::of(&plan, &[], resource);
        let mut expected = Vec::new();
        let mut audit_inputs = Vec::new();
        for (case, source, entries, index, entry, selection, binding_result) in [
            (1, table_offset, 1, 0, 0, TABLE_PROBE_SUCCESS, slot),
            (2, miss_offset, 1, 0, 0, TABLE_PROBE_NULL_BIT, 0),
            (3, 512, 1, 0, 0, TABLE_PROBE_NULL_BIT, 0),
            (4, table_offset, 1, 1, 0, TABLE_PROBE_OUTSIDE_BIT, slot),
            (5, table_offset, tr::IMAGE_TABLE_LEN, tr::IMAGE_TABLE_LEN - 1, tr::IMAGE_TABLE_LEN - 1, TABLE_PROBE_NULL_BIT, 0),
            (6, table_offset, tr::IMAGE_TABLE_LEN + 1, tr::IMAGE_TABLE_LEN, tr::IMAGE_TABLE_LEN, TABLE_PROBE_NULL_BIT, 0),
            (7, table_offset, tr::IMAGE_TABLE_MAX, tr::IMAGE_TABLE_MAX - 1, tr::IMAGE_TABLE_MAX - 1, TABLE_PROBE_SUCCESS, slot),
            (8, table_offset, 0, u32::MAX >> 5, 0, TABLE_PROBE_OUTSIDE_BIT, slot),
        ] {
            let seq = case * 2;
            let actual_layout = if case == 6 {
                transition(rec.cmd(), vk::ImageLayout::GENERAL, vk::ImageLayout::TRANSFER_DST_OPTIMAL);
                vk::ImageLayout::TRANSFER_DST_OPTIMAL
            } else {
                vk::ImageLayout::GENERAL
            };
            if case == 7 {
                transition(rec.cmd(), vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::GENERAL);
            }
            let writer = if source == table_offset {
                let write = At { queue: 0, submit: 1, seq: seq - 1, packet: 0 };
                rec.cp_write(BufRef { buffer: guest, offset: source, len: 32 }, &t).unwrap();
                let version = rec.write_epoch();
                Some(rdna::seal::WriterInput {
                    writer: Occurrence { command: write.cmd(), version, generation: runs.version },
                    bytes: guest_base + source..guest_base + source + 32,
                    fence_epoch: version,
                    run: Run::Fixture,
                })
            } else {
                None
            };
            let table_base = guest_base + source - 32 * u64::from(entry);
            rec.cp_write(BufRef { buffer: guest, offset: 0, len: 8 },
                &[table_base as u32, (table_base >> 32) as u32]).unwrap();
            let mut block = vec![0; (tr::sgpr_data_dwords_bindless(&plan) as usize).next_multiple_of(4)];
            block[2] = 32 * index;
            let extent = row.reserve(&mut block, entries as usize);
            let block_word = row.entries(extent).at(entry as usize);
            let at = At { queue: 0, submit: 1, seq, packet: 0 };
            let request = Request { table: resource, entry: entry as usize, block_word, resolver_job: Some(0), known_base: None };
            let cb = rec.cmd();
            let lookup = [Lookup { table: resource, entries: entries as usize }];
            let (sample, device) = if case == 7 {
                (Vec::new(), vec![DeviceRequest { resource, table_entry: Some(entry as usize), job: 0 }])
            } else {
                (vec![request], Vec::new())
            };
            let mut ticket = scope.shader_probe.begin(at, cb, sample, &block, rec.write_epoch(), &lookup, device, None).unwrap();
            ticket.selection(Ok(seal));
            ticket.writer = writer.clone();
            let reached = index < entries;
            let selected_slot = reached.then_some(if selection == TABLE_PROBE_SUCCESS { binding_result } else { 0 });
            let extent_class = if reached { "inside" } else { "outside" };
            let slot_class = if selection == TABLE_PROBE_SUCCESS { "bound" } else { "null" };
            audit_inputs.push(lookup_input(at, ticket.epoch, Run::Fixture, 1, extent_class, resource, index, entries, selected_slot));
            if reached {
                audit_inputs.push(lookup_input(at, ticket.epoch, Run::Fixture, 1, slot_class, resource, index, entries, selected_slot));
            }
            if entry == 0 {
                audit_inputs.push(resolver_input(TABLE_ADDRESS, at, ticket.epoch, Run::Fixture, 1, resource, 0,
                    if source == 512 { "refused" } else { "resolved" }));
            }
            audit_inputs.push(resolver_input(TABLE_WORDS, at, ticket.epoch, Run::Fixture, 1, resource,
                entry as usize, if source == 512 { "short" } else { "complete" }));

            for (owner, check, class, partition) in [
                ("compute.rs::read_table", "table.select.index_domain", extent_class, Some(TablePartition::IndexExtent)),
                ("issue/allwhy/what_if.rs::Scope::fence", "table.select.index_rejected", extent_class, None),
                ("compute.rs::read_table", "table.read.selected_slot", slot_class, Some(TablePartition::SelectedSlot)),
                ("issue/allwhy/what_if.rs::Scope::fence", "table.select.null_selected", slot_class, Some(TablePartition::SelectedSlot)),
            ] {
                if partition == Some(TablePartition::SelectedSlot) && !reached { continue; }
                audit_inputs.push(Input {
                    row: super::super::wifrange::replay_row(owner, check), scenario: "native", class,
                    occurrence: Occurrence { command: at.cmd(), version: ticket.epoch, generation: 0 },
                    run: Run::Fixture,
                    provenance: Provenance::TableLookup { resource, index, entries, slot: selected_slot, partition },
                    device_offer: 1, specialization: "compute",
                });
            }
            let ring = rec.ring().address();
            let stamp = Stamp { recording: rec.recording(), start: rec.write_epoch(), now: rec.write_epoch() };
            let expected_binding = if case == 5 {
                tr::bindless_sampled_binding(tr::bindless_dim(tr::ImageDim::D2), tr::NumClass::Uint)
            } else {
                binding
            };
            let mut job = Job::table_entry((0..8).map(|k| Src::Chain(Chain {
                base: guest_base, ops: vec![Op::Deref64(0), Op::AlignedDeref32(32 * entry + 4 * k)],
            })).collect(), block_word as u32, expected_binding);
            job.block = gpu.upload_resolved(cb, &block).unwrap();
            let outputs = ticket.resolver_outputs();
            let (recorded, publication) = gpu.resolve_table_probe(cb, std::slice::from_ref(&job), stamp, seq as u32, 0, ring, &runs, true, None,
                &outputs, None).unwrap();
            assert!(recorded);
            let publication = publication.expect("the resolver's actual image and layout publication");
            if let Some(class) = match case {
                1 | 7 => Some("bound"),
                5 => Some("mismatched"),
                6 => Some("wrong-layout"),
                _ => None,
            } {
                audit_inputs.push(Input {
                    row: super::super::wifrange::replay_row("images/tsharp.rs::texture_spec_mapped", "descriptor.tsharp.spec"),
                    scenario: "native", class,
                    occurrence: Occurrence { command: at.cmd(), version: ticket.epoch, generation: publication.version },
                    run: Run::Fixture,
                    provenance: Provenance::TextureBinding {
                        resource, element: Some(entry as usize), address: Some(guest_base + source), binding,
                        slot: if case == 6 { publication.views.iter().find_map(|(&(array, slot), held)|
                            (array == binding && held.view == view && held.declared == vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL).then_some(slot)).unwrap() } else { slot },
                        view: view.as_raw(), image: image.as_raw(), publication: publication.version,
                        // IMAGE_PURPOSES checks the read-only twin first. When
                        // both twins are out of layout that first one is refused.
                        declared_layout: if case == 6 { vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL } else { vk::ImageLayout::GENERAL }.as_raw(),
                        actual_layout: actual_layout.as_raw(), words: t, writer,
                    },
                    device_offer: 1,
                    specialization: "compute",
                });
            }
            ticket.publish_texture_views(&outputs, publication);
            gpu.bind_table(cb, &object, rec.recording());
            let sgpr = gpu.address_of(job.block.0).unwrap() + job.block.1;
            gpu.push_fixed(cb, &object, seq as u32, 0, ring, 0, sgpr);
            gpu.push_table_probe(cb, &object, ticket.address());
            unsafe {
                c.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipeline);
                c.device.cmd_dispatch(cb, 1, 1, 1);
            }
            scope.shader_probe.queue(ticket);
            rec.read_unbounded();
            expected.push((at, source, table_base, selection, binding_result));
        }
        assert!(scope.shader_probe.observations.is_empty());
        // A later write to the same GPU bytes must not replace the words
        // consumed by the resolver or the selected slot in an older command.
        rec.cp_fill(BufRef { buffer: guest, offset: 0, len: 256 }, u32::MAX).unwrap();
        indirect_group_gpu_witnesses(&mut scope, &mut gpu, &mut rec, guest, device, guest_base, &runs, &mut audit_inputs);
        scope.fence();
        let probes = &scope.shader_probe.observations;
        assert_eq!(probes.len(), expected.len());
        for (observed, (at, source, table_base, selected, binding)) in probes.iter().zip(expected) {
            assert_eq!(observed.at, at);
            assert_eq!(observed.record[2], selected | if selected == TABLE_PROBE_OUTSIDE_BIT { 0 } else { TABLE_PROBE_INSIDE_BIT });
            assert_eq!(observed.record[4], binding);
            let words = match source { 64 => Some(t), 128 => Some(miss), _ => None };
            assert_eq!(observed.table_base(), words.map(|_| table_base));
            assert_eq!(observed.record[3], if words.is_some() { 8 } else { 0 });
            if let Some(words) = words {
                assert_eq!(&observed.record[8..16], &words);
            }
            assert_eq!(observed.record[16], if selected == TABLE_PROBE_SUCCESS { binding } else { 0 });
        }
        let budget = scope.shader_probe.remaining();
        let over = vec![Request { table: 0, entry: 0, block_word: 0, resolver_job: None, known_base: None }; budget + 1];
        assert_eq!(scope.shader_probe.begin(probes_cb_at(), vk::CommandBuffer::null(), over.clone(), &[0], 0, &[], Vec::new(), None).err(),
            Some("table_probe_command_buffer_missing"));
        let cb = rec.cmd();
        assert_eq!(scope.shader_probe.begin(probes_cb_at(), cb, over, &[0], 0, &[], Vec::new(), None).err(), Some(OVERFLOW));
        assert_eq!(scope.shader_probe.remaining(), budget);
        unsafe {
            c.device.destroy_pipeline(pipeline, None);
            c.device.destroy_pipeline_layout(pipeline_layout, None);
            c.device.destroy_buffer(guest, None);
            c.device.free_memory(guest_mem, None);
        }
        unsafe {
            bindless::destroy_view(&c.device, view);
            c.device.destroy_image(image, None);
            c.device.free_memory(image_memory, None);
        }
        (scope, audit_inputs)
    }

    fn probes_cb_at() -> At {
        At { queue: 0, submit: 1, seq: 5, packet: 0 }
    }
}
