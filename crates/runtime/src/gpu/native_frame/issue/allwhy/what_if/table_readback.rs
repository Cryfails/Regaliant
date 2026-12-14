//! Ordered command-time image table observations. The resolver writes
//! the words it actually read and the binding it published. The translated
//! lookup marks the slot branch reached by an active invocation.

use super::{At, Outcome, Scope, wifcomp::Check, wifrange::replay_row};
use crate::gpu::vk::ctx;
use ash::vk::{self, Handle};
use crate::gpu::native_frame::resolve::TexturePublication;
use std::sync::Arc;
use rdna::translate::{Stage, TableLookupSite, TableProbeDrawIndex, TABLE_PROBE_ENTRY_BYTES as ENTRY_BYTES, TABLE_PROBE_HEADER_BYTES as HEADER_BYTES,
    TABLE_PROBE_LOOKUP_BYTES as LOOKUP_BYTES, TABLE_PROBE_MAX_JOBS as MAX_JOBS,
    TABLE_PROBE_INSIDE_BIT, TABLE_PROBE_NULL_BIT, TABLE_PROBE_OUTSIDE_BIT, TABLE_PROBE_SUCCESS};
use rdna::kernels::{TABLE_ADDRESS_REFUSED, TABLE_ADDRESS_RESOLVED, TABLE_RESOLVER_MARK_OFFSET,
    TABLE_WORDS_READ, TABLE_WORDS_REFUSED, DISPATCH_GROUP_ACCEPTED, DISPATCH_GROUP_REFUSED};
use crate::gpu::native_frame::{compute::GuestRange, issue::allwhy::{WriterView, writer_log::ReadWriters}};
use super::wifdraw::stage_t;
use rdna::seal::{Evaluation, Input, Occurrence, On, Provenance, RowKey, Run, TablePartition, TableProbeSeal};
use std::collections::{BTreeMap, HashMap};
use std::fmt::Write;

mod arguments;
pub(in crate::gpu::native_frame) use arguments::Arguments;
use arguments::Work;

pub(in crate::gpu::native_frame) const OVERFLOW: &str = "table_probe_frame_budget";
const SLAB_BYTES: u64 = 4 * 1024 * 1024;
const ENTRY_WORDS: usize = ENTRY_BYTES as usize / 4;
const PENDING: u32 = u32::MAX;
const GRAPHICS_ADDRESS_BYTES: u64 = 16;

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

const UNOBSERVED_SELECTION: RowKey<'static> = RowKey {
    family: "wifdraw", owner: "draw/survey.rs::observe_stage_items", part: "missing input",
    check: "draw.stage.unobserved_device_selection",
    prerequisite: "descriptor chain or scalar-load words were not saved at this command version; slot index bounds evaluated independently",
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
    crate::gpu::native_frame::issue::adopt_table_probe(selection, predicate, &mut evaluation);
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

/// The refusal an indirect argument word takes when the log names no single writer: its own named refusal, or none for bytes no
/// command wrote (the game's own memory). `None` for the log's refusal is a word with several recorded versions.
fn indirect_writer_refusal(refusal: Option<&'static str>) -> Option<&'static str> {
    match refusal {
        Some("writer_unrecorded") => None,
        Some(reason) => Some(reason),
        None => Some("writer_multiple_versions"),
    }
}

#[cfg(test)]
#[test]
fn indirect_groups_take_the_logs_named_refusal() {
    assert_eq!(indirect_writer_refusal(Some("writer_ambiguous")), Some("writer_ambiguous"));
    assert_eq!(indirect_writer_refusal(Some("writer_unrecorded")), None);
    assert_eq!(indirect_writer_refusal(None), Some("writer_multiple_versions"));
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
        scope.game_memory.add(Some(at), &attribution.game);
        let writer = if attribution.refusal.is_none() && attribution.known.len() == 1 {
            attribution.known.into_iter().next()
        } else {
            // The log named no single writer of this argument word: the consumer takes the log's own refusal
            // (never a witness for it). A replay reports it; bytes no command wrote stay the game's own memory.
            let reason = indirect_writer_refusal(attribution.refusal);
            if let (Run::Replay { .. }, Some(reason)) = (run, reason) {
                scope.replay_finding(at, Some(INDIRECT_GROUPS), "ordered_replay_writer", reason,
                    format_args!("axis={axis} bytes={:#x}..{:#x}", range.base, range.base + range.len));
            }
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
    site: TableLookupSite,
    lookup: Lookup,
    // Bytes from the start of this command's probe header.
    offset: u32,
    // All legal in-range indices get a cell, plus one cell for the
    // complementary class. Each in-range cell retains the adopted slot.
    partitions: [TablePartition; 2],
}

impl LookupRegion {
    fn launch_offset(&self, draw: u32) -> u64 {
        u64::from(self.offset) + u64::from(draw) * (self.lookup.entries as u64 + 1) * LOOKUP_BYTES
    }

    fn mark(&self, words: &[u32], draw: u32, entry: usize) -> [u32; 2] {
        let start = self.launch_offset(draw) as usize / 4 + entry * 2;
        [words[start], words[start + 1]]
    }

    fn valid_marker(&self, entry: usize, mask: u32, payload: u32) -> bool {
        if entry == self.lookup.entries {
            // The native T# selector is an unsigned byte offset shifted by
            // five for its eight dwords (RDNA2 ISA, Table 45).
            mask == TABLE_PROBE_OUTSIDE_BIT && payload <= u32::MAX >> 5 && payload as usize >= self.lookup.entries
        } else {
            match mask ^ TABLE_PROBE_INSIDE_BIT {
                TABLE_PROBE_SUCCESS => payload != 0,
                TABLE_PROBE_NULL_BIT => payload == 0,
                _ => false,
            }
        }
    }
}

pub(in crate::gpu::native_frame) struct Ticket {
    at: At,
    stage: Stage,
    readback: usize,
    requests: Vec<Request>,
    device: Vec<DeviceRequest>,
    device_offset: u64,
    args: Option<ArgsRequest>,
    texture_publications: HashMap<u64, (u64, Arc<TexturePublication>)>,
    #[cfg(test)]
    writer: Option<rdna::seal::WriterInput>,
    selection: Result<TableProbeSeal, &'static str>,
    epoch: u64,
    address: u64,
    /// The draw's descriptor reads of this stage and the writer log held at the draw's read.
    stage_reads: Option<(WriterView, Vec<(u64, u64)>)>,
}

impl Ticket {
    pub fn address(&self) -> u64 { self.address }

    /// The stage's descriptor reads, asked of the ordered writer log at the draw's read position when the markers are adopted.
    pub fn hold_stage_reads(&mut self, view: WriterView, reads: Vec<(u64, u64)>) {
        self.stage_reads = Some((view, reads));
    }

    pub fn graphics_address(&self) -> u64 {
        debug_assert!(self.stage != Stage::Compute);
        self.address - GRAPHICS_ADDRESS_BYTES
    }

    pub fn resolver_recorded(&mut self, launch: u64, outputs: &[(usize, u64)], publication: TexturePublication) {
        let publication = Arc::new(publication);
        self.texture_publications.extend(outputs.iter().map(|&(_, address)| {
            (address, (launch, Arc::clone(&publication)))
        }));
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

struct Readback {
    at: At,
    first_launch: u64,
    stage: Stage,
    slab: usize,
    offset: u64,
    bytes: u64,
    lookups: Vec<LookupRegion>,
    arguments: Arguments,
    // Only the recording hook can adopt a prepared slot. Prepared slots
    // remain readable so a write from a discarded recording is a fault.
    expected: Option<Ticket>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct LookupReport {
    at: At,
    launch: u64,
    stage: Stage,
    site: TableLookupSite,
    slab: usize,
    offset: u64,
    reason: &'static str,
}

impl std::fmt::Display for LookupReport {
    fn fmt(&self, out: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(out, "{} queue={} submit={} seq={} packet={:#x} launch={} stage={:?} image_pc={:#x} load_pc={:#x} table={} slab={} offset={}",
            self.reason, self.at.queue, self.at.submit, self.at.seq, self.at.packet, self.launch, self.stage,
            self.site.image_pc, self.site.load_pc, self.site.resource, self.slab, self.offset)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_frame) enum Emitter {
    Shader(Stage),
    DrawResolver,
    ComputeResolver,
}

#[derive(Clone, Copy)]
pub(in crate::gpu::native_frame) struct ResolverMarker {
    slab: usize,
    offset: u64,
    pub address: u64,
}

struct ResolverExpectation {
    at: At,
    launch: u64,
    emitter: Emitter,
    marker: Result<ResolverMarker, &'static str>,
}

struct Unavailable {
    at: At,
    launch: u64,
    stage: Stage,
    arguments: Arguments,
    copy: Result<Option<(usize, u64)>, &'static str>,
    reason: &'static str,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct LaunchGap {
    at: At,
    launch: u64,
    emitter: Emitter,
    kind: &'static str,
    reason: &'static str,
    argument_gap: Option<&'static str>,
}

impl std::fmt::Display for LaunchGap {
    fn fmt(&self, out: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(out, "{} reason={} queue={} submit={} seq={} packet={:#x} launch={} emitter={:?}",
            self.kind, self.reason, self.at.queue, self.at.submit, self.at.seq, self.at.packet, self.launch, self.emitter)?;
        if let Some(reason) = self.argument_gap {
            write!(out, " arguments={reason}")?;
        }
        Ok(())
    }
}

#[derive(Default)]
pub(in crate::gpu::native_frame) struct Probe {
    buffers: Vec<Buffers>,
    used: u64,
    allocation_refusal: Option<&'static str>,
    jobs: usize,
    readbacks: Vec<Readback>,
    resolvers: Vec<ResolverExpectation>,
    unavailable: Vec<Unavailable>,
    launch_gaps: Vec<LaunchGap>,
    resolver_expected: usize,
    resolver_matched: usize,
    copies_recorded: bool,
    shaders: HashMap<(vk::ShaderEXT, TableProbeDrawIndex), Result<crate::gpu::native_frame::compute::ReplayTableShader, &'static str>>,
    observations: Vec<Observation>,
    expected_sites: usize,
    matched_sites: usize,
    zero_work: Vec<LookupReport>,
    lookup_gaps: Vec<LookupReport>,
    lookup_faults: Vec<LookupReport>,
    #[cfg(test)]
    fixture: bool,
}

impl Readback {
    fn report(&self, region: &LookupRegion, draw: u32, reason: &'static str) -> LookupReport {
        LookupReport { at: self.at, launch: self.first_launch + u64::from(draw), stage: self.stage, site: region.site, slab: self.slab,
            offset: self.offset + region.launch_offset(draw), reason }
    }

    fn table_mark(&self, words: &[u32], table: usize, entry: Option<usize>) -> [u32; 2] {
        let mut combined = [0, 0];
        for region in self.lookups.iter().filter(|region| region.lookup.table == table) {
            if entry.is_some_and(|index| index >= region.lookup.entries) { continue; }
            let index = entry.unwrap_or(region.lookup.entries);
            let [mask, payload] = region.mark(words, 0, index);
            if region.valid_marker(index, mask, payload) {
                combined[0] |= mask;
                combined[1] = combined[1].max(payload);
            }
        }
        combined
    }
}

impl Probe {
    pub fn remaining(&self) -> usize { MAX_JOBS - self.jobs }

    pub fn shader(
        &mut self, canonical: vk::ShaderEXT, create: impl FnOnce() -> Result<crate::gpu::native_frame::compute::ReplayTableShader, &'static str>,
    ) -> Result<crate::gpu::native_frame::compute::ReplayTableShader, &'static str> {
        self.graphics_shader(canonical, TableProbeDrawIndex::Single, create)
    }

    pub fn graphics_shader(
        &mut self, canonical: vk::ShaderEXT, draw_index: TableProbeDrawIndex,
        create: impl FnOnce() -> Result<crate::gpu::native_frame::compute::ReplayTableShader, &'static str>,
    ) -> Result<crate::gpu::native_frame::compute::ReplayTableShader, &'static str> {
        self.shaders.entry((canonical, draw_index)).or_insert_with(create).clone()
    }

    pub fn begin(
        &mut self, at: At, cb: vk::CommandBuffer, requests: Vec<Request>, block: &[u32], epoch: u64,
        lookups: &[Lookup], device_requests: Vec<DeviceRequest>, args: Option<ArgsRequest>, arguments: Arguments,
        selection: Result<(&[TableLookupSite], TableProbeSeal), &'static str>,
    ) -> Result<Ticket, &'static str> {
        self.begin_stage(at, 0, cb, None, requests, block, epoch, lookups, device_requests, args, arguments, selection)
    }

    pub fn begin_graphics(
        &mut self, at: At, first_launch: u64, cb: vk::CommandBuffer, stage: Stage, sgpr: u64, epoch: u64,
        lookups: &[Lookup], arguments: Arguments, sites: &[TableLookupSite], seal: TableProbeSeal,
    ) -> Result<Ticket, &'static str> {
        if sgpr == 0 || stage == Stage::Compute { return Err("table_probe_graphics_block_unavailable"); }
        self.begin_stage(at, first_launch, cb, Some((stage, sgpr)), Vec::new(), &[], epoch, lookups, Vec::new(), None, arguments, Ok((sites, seal)))
    }

    fn begin_stage(
        &mut self, at: At, first_launch: u64, cb: vk::CommandBuffer, graphics: Option<(Stage, u64)>, requests: Vec<Request>, block: &[u32], epoch: u64,
        lookups: &[Lookup], mut device_requests: Vec<DeviceRequest>, args: Option<ArgsRequest>, arguments: Arguments,
        selection: Result<(&[TableLookupSite], TableProbeSeal), &'static str>,
    ) -> Result<Ticket, &'static str> {
        let stage = graphics.map_or(Stage::Compute, |(stage, _)| stage);
        let prefix = if graphics.is_some() { GRAPHICS_ADDRESS_BYTES } else { 0 };
        let alignment = if graphics.is_some() { 8 } else { 4 };
        if cb == vk::CommandBuffer::null() { return Err("table_probe_command_buffer_missing"); }
        let sites = selection.map_or(&[][..], |(sites, _)| sites);
        if (requests.is_empty() && sites.is_empty() && device_requests.is_empty() && args.is_none() && graphics.is_none()) || requests.len() > self.remaining() {
            return Err(OVERFLOW);
        }
        let header = HEADER_BYTES + requests.len() as u64 * ENTRY_BYTES + 4 * sites.len() as u64;
        let mut bytes = header;
        let mut directory = Vec::with_capacity(sites.len());
        for &site in sites {
            let index = lookups.binary_search_by_key(&site.resource, |lookup| lookup.table)
                .map_err(|_| "table_probe_lookup_extent_missing")?;
            let lookup = lookups[index];
            if lookup.entries > rdna::translate::IMAGE_TABLE_MAX as usize {
                return Err("table_probe_extent_unregistered");
            }
            let offset = u32::try_from(bytes).map_err(|_| OVERFLOW)?;
            directory.push(LookupRegion { site, lookup, offset, partitions: [TablePartition::IndexExtent, TablePartition::SelectedSlot] });
            bytes += LOOKUP_BYTES * (lookup.entries as u64 + 1) * u64::from(arguments.capacity().max(1));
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
        if header + prefix > 65536 || bytes > u64::from(u32::MAX) { return Err(OVERFLOW); }
        let total = prefix + bytes + if sites.is_empty() { 0 } else { arguments.bytes() };
        let (slab, start) = self.reserve(total, alignment)?;
        let buffers = &self.buffers[slab];
        let offset = start + prefix;
        let address = buffers.device.2 + offset;
        self.jobs += requests.len();
        let mut upload = vec![0u32; (prefix + header) as usize / 4];
        let (addresses, initial) = upload.split_at_mut(prefix as usize / 4);
        if let Some((_, sgpr)) = graphics {
            addresses.copy_from_slice(&[sgpr as u32, (sgpr >> 32) as u32, address as u32, (address >> 32) as u32]);
        }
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
        let raw = unsafe { std::slice::from_raw_parts(upload.as_ptr().cast::<u8>(), (prefix + header) as usize) };
        // Vulkan vkCmdUpdateBuffer requires a 4-byte aligned offset and
        // length. Each region is disjoint and belongs to this command.
        let initialized = vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER).src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(probe_stage(stage))
            .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_READ | vk::AccessFlags2::SHADER_STORAGE_WRITE);
        unsafe {
            let device = &ctx().device;
            device.cmd_update_buffer(cb, buffers.device.0, start, raw);
            if bytes > header {
                device.cmd_fill_buffer(cb, buffers.device.0, offset + header, bytes - header, 0);
            }
            device.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&[initialized]));
        }
        let readback = self.readbacks.len();
        self.readbacks.push(Readback { at, first_launch, stage, slab, offset, bytes, lookups: directory, arguments, expected: None });
        self.copies_recorded = false;
        Ok(Ticket {
            at, stage, readback, requests, epoch,
            device: device_requests, device_offset, args, texture_publications: HashMap::new(),
            #[cfg(test)]
            writer: None,
            selection: selection.map(|(_, seal)| seal), address, stage_reads: None,
        })
    }

    fn reserve(&mut self, bytes: u64, alignment: u64) -> Result<(usize, u64), &'static str> {
        if let Some(reason) = self.allocation_refusal { return Err(reason); }
        let mut offset = self.used.next_multiple_of(alignment);
        if self.buffers.last().is_none_or(|slab| offset + bytes > slab.bytes) {
            match Buffers::new(bytes.max(SLAB_BYTES)) {
                Ok(buffer) => self.buffers.push(buffer),
                Err(reason) => {
                    self.allocation_refusal = Some(reason);
                    return Err(reason);
                }
            }
            offset = 0;
        }
        self.used = offset + bytes;
        Ok((self.buffers.len() - 1, offset))
    }

    pub fn resolver_marker(&mut self, cb: vk::CommandBuffer) -> Result<ResolverMarker, &'static str> {
        if cb == vk::CommandBuffer::null() { return Err("table_probe_command_buffer_missing"); }
        let (slab, offset) = self.reserve(4, 4)?;
        let device = self.buffers[slab].device;
        // The resolver's ALL_COMMANDS/MEMORY_WRITE dependency orders this
        // initialization before the first invocation stores completion.
        unsafe { ctx().device.cmd_fill_buffer(cb, device.0, offset, 4, 0) };
        Ok(ResolverMarker { slab, offset, address: device.2 + offset })
    }

    pub fn queue_resolver(&mut self, at: At, launch: u64, emitter: Emitter, marker: Result<ResolverMarker, &'static str>) {
        self.copies_recorded = false;
        self.resolvers.push(ResolverExpectation { at, launch, emitter, marker });
    }

    pub fn record_resolver(
        &mut self, cb: vk::CommandBuffer, at: At, launch: &mut u64, emitter: Emitter,
        mut record: impl FnMut(Option<u64>) -> Result<(bool, Option<TexturePublication>), &'static str>,
    ) -> Result<(bool, Option<TexturePublication>), &'static str> {
        let marker = match self.resolver_marker(cb) {
            Ok(marker) => match record(Some(marker.address)) {
                Ok(result) => {
                    if result.0 {
                        self.queue_resolver(at, *launch, emitter, Ok(marker));
                        *launch += 1;
                    }
                    return Ok(result);
                }
                Err(reason) => reason,
            },
            Err(reason) => reason,
        };
        let result = record(None)?;
        if result.0 {
            self.queue_resolver(at, *launch, emitter, Err(marker));
            *launch += 1;
        }
        Ok(result)
    }

    pub fn queue_unavailable(&mut self, at: At, launch: u64, stage: Stage, arguments: Arguments, reason: &'static str) {
        self.copies_recorded = false;
        // The actual indirect records still determine which launches ran.
        let copy = if arguments.bytes() == 0 { Ok(None) } else { self.reserve(arguments.bytes(), 4).map(Some) };
        self.unavailable.push(Unavailable { at, launch, stage, arguments, copy, reason });
    }

    pub fn no_work(&mut self, at: At, launch: u64, stage: Stage, reason: &'static str) {
        self.launch_gaps.push(LaunchGap { at, launch, emitter: Emitter::Shader(stage), kind: "lookup_probe_unavailable", reason, argument_gap: None });
    }

    pub fn resolver_output_unavailable(&mut self, at: At, launch: u64, emitter: Emitter, reason: &'static str) {
        self.launch_gaps.push(LaunchGap { at, launch, emitter, kind: "lookup_probe_unavailable", reason, argument_gap: None });
    }
    pub fn queue_compute(&mut self, ticket: Ticket, launch: u64) {
        self.readbacks[ticket.readback].first_launch = launch;
        self.queue(ticket);
    }

    pub fn queue(&mut self, ticket: Ticket) {
        self.copies_recorded = false;
        let region = &mut self.readbacks[ticket.readback];
        debug_assert!(region.expected.is_none());
        region.expected = Some(ticket);
    }

    #[cfg(test)]
    fn test_limit_sites(&self, cb: vk::CommandBuffer, ticket: &Ticket, sites: u32) {
        let region = &self.readbacks[ticket.readback];
        let stage = vk::PipelineStageFlags2::ALL_TRANSFER;
        let write = vk::AccessFlags2::TRANSFER_WRITE;
        let before = vk::MemoryBarrier2::default().src_stage_mask(stage).src_access_mask(write)
            .dst_stage_mask(stage).dst_access_mask(write);
        let after = before.dst_stage_mask(probe_stage(ticket.stage)).dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_READ);
        unsafe {
            let device = &ctx().device;
            device.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&[before]));
            device.cmd_update_buffer(cb, self.buffers[region.slab].device.0, region.offset + 4, &sites.to_le_bytes());
            device.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&[after]));
        }
    }

    pub(in crate::gpu::native_frame::issue) fn record_copies(&mut self, cmd: impl FnOnce() -> vk::CommandBuffer) {
        if self.copies_recorded || (self.readbacks.is_empty()
            && !self.resolvers.iter().any(|batch| batch.marker.is_ok())
            && !self.unavailable.iter().any(|launch| matches!(launch.copy, Ok(Some(_)))))
        {
            return;
        }
        let cb = cmd();
        if cb == vk::CommandBuffer::null() { return; }
        let mut markers = vec![Vec::new(); self.buffers.len()];
        let mut arguments = HashMap::<_, Vec<_>>::new();
        let mut stages = vk::PipelineStageFlags2::ALL_TRANSFER;
        for region in &self.readbacks {
            let copy = vk::BufferCopy::default().src_offset(region.offset).dst_offset(region.offset).size(region.bytes);
            markers[region.slab].push(copy);
            stages |= probe_stage(region.stage);
            if region.expected.is_some() && !region.lookups.is_empty() {
                stages |= vk::PipelineStageFlags2::COMPUTE_SHADER;
                region.arguments.copies(region.offset + region.bytes, |buffer, copy| {
                    arguments.entry((buffer, region.slab)).or_default().push(copy);
                });
            }
        }
        for batch in &self.resolvers {
            if let Ok(marker) = batch.marker {
                markers[marker.slab].push(vk::BufferCopy::default()
                    .src_offset(marker.offset).dst_offset(marker.offset).size(4));
                stages |= vk::PipelineStageFlags2::COMPUTE_SHADER;
            }
        }
        for launch in &self.unavailable {
            if let Ok(Some((slab, offset))) = launch.copy {
                launch.arguments.copies(offset, |buffer, copy| {
                    arguments.entry((buffer, slab)).or_default().push(copy);
                });
                stages |= vk::PipelineStageFlags2::COMPUTE_SHADER;
            }
        }
        // Vulkan synchronization examples, "CPU read back of data written
        // by a compute shader": the dependency to HOST_READ is recorded
        // before the fence. The allocation is HOST_COHERENT.
        // VUID-vkCmdCopyBuffer-pRegions-00117: "Each memory location
        // accessed by this command must not be accessed by both a source
        // region and a destination region". The buffers own separate memory.
        let produced = vk::MemoryBarrier2::default()
            .src_stage_mask(stages)
            .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE | vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COPY).dst_access_mask(vk::AccessFlags2::TRANSFER_READ);
        let copied = vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COPY).src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::HOST).dst_access_mask(vk::AccessFlags2::HOST_READ);
        unsafe {
            let device = &ctx().device;
            device.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&[produced]));
            for (buffers, regions) in self.buffers.iter().zip(markers) {
                if !regions.is_empty() {
                    device.cmd_copy_buffer(cb, buffers.device.0, buffers.host.0, &regions);
                }
            }
            for ((buffer, slab), regions) in arguments {
                device.cmd_copy_buffer(cb, buffer, self.buffers[slab].host.0, &regions);
            }
            device.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&[copied]));
        }
        self.copies_recorded = true;
    }

    /// Read once after the replay's existing successful fence.
    /// Reads everything this fence completed, then hands each new gap, fault and zero-work launch to
    /// the run-all frame audit as a runtime gap. A resolver whose completion marker is missing is reported here even
    /// when no probe ticket arrives for its launch.
    pub(super) fn after_fence(&mut self, scope: &mut Scope) {
        let before = [self.launch_gaps.len(), self.lookup_gaps.len(), self.lookup_faults.len()];
        self.inspect_fence(scope);
        for gap in &self.launch_gaps[before[0]..] {
            scope.replay_finding(gap.at, None, "fenced_launch_expectation", gap.reason, gap);
        }
        // A zero-work launch has no lookup to mark: it is a proved zero, counted in the report line, not a gap.
        for row in self.lookup_gaps[before[1]..].iter().chain(&self.lookup_faults[before[2]..]) {
            scope.replay_finding(row.at, None, "fenced_shader_lookup", row.reason, row);
        }
    }

    fn inspect_fence(&mut self, scope: &mut Scope) {
        let copied = std::mem::take(&mut self.copies_recorded);
        for batch in self.resolvers.drain(..) {
            self.resolver_expected += 1;
            let (kind, reason) = match batch.marker {
                Err(reason) => ("lookup_probe_unavailable", reason),
                Ok(_) if !copied => ("lookup_probe_unavailable", "table_probe_fenced_copy_missing"),
                Ok(marker) => {
                    let word = unsafe { self.buffers[marker.slab].host.2.add(marker.offset as usize).cast::<u32>().read() };
                    match resolver_completion(word) {
                        None => {
                            self.resolver_matched += 1;
                            continue;
                        }
                        Some(gap) => gap,
                    }
                }
            };
            self.launch_gaps.push(LaunchGap { at: batch.at, launch: batch.launch, emitter: batch.emitter, kind, reason, argument_gap: None });
        }
        for launch in self.unavailable.drain(..) {
            launch.inspect(copied, &self.buffers, &mut self.launch_gaps);
        }
        for mut readback in self.readbacks.drain(..) {
            let capacity = readback.arguments.capacity();
            if !copied {
                // A sampled or full-table request reads its record from the same
                // copy. Losing the copy loses that launch's observations too.
                if readback.expected.as_ref().is_some_and(|ticket| readback.lookups.is_empty()
                    && (!ticket.requests.is_empty() || !ticket.device.is_empty()))
                {
                    self.launch_gaps.push(LaunchGap { at: readback.at, launch: readback.first_launch,
                        emitter: Emitter::Shader(readback.stage), kind: "lookup_probe_unavailable",
                        reason: "table_probe_fenced_copy_missing", argument_gap: None });
                }
                if readback.expected.is_some() && !readback.lookups.is_empty() {
                    self.expected_sites += capacity as usize * readback.lookups.len();
                    for draw in 0..capacity.max(1) {
                        self.launch_gaps.push(LaunchGap { at: readback.at, launch: readback.first_launch + u64::from(draw),
                            emitter: Emitter::Shader(readback.stage), kind: "lookup_probe_unavailable",
                            reason: "table_probe_fenced_copy_missing",
                            argument_gap: (readback.arguments.bytes() != 0).then_some("table_probe_indirect_arguments_unobserved") });
                    }
                }
                continue;
            }
            let buffers = &self.buffers[readback.slab];
            // The mapping is aligned and host coherent. The region is
            // disjoint and was copied after the draw or dispatch.
            let base = unsafe { buffers.host.2.add(readback.offset as usize) };
            let words = unsafe { std::slice::from_raw_parts(base.cast::<u32>(), readback.bytes as usize / 4) };
            let args = if readback.expected.is_some() && !readback.lookups.is_empty() {
                unsafe { std::slice::from_raw_parts(words.as_ptr().add(words.len()), readback.arguments.bytes() as usize / 4) }
            } else {
                &[]
            };
            #[cfg(test)]
            let fixture = self.fixture;
            #[cfg(not(test))]
            let fixture = false;
            let ticket = readback.expected.take();
            if ticket.is_some() && !readback.lookups.is_empty() && readback.arguments.empty_indirect(args) {
                self.launch_gaps.push(LaunchGap { at: readback.at, launch: readback.first_launch, emitter: Emitter::Shader(readback.stage),
                    kind: "lookup_probe_unavailable", reason: "zero_draw_count", argument_gap: None });
            }
            // Indirect-count slots beyond the count consumed by Vulkan are
            // only checked for stray markers. They have no launch obligation.
            for draw in 0..if readback.lookups.is_empty() { 0 } else { capacity.max(1) } {
                let work = if ticket.is_some() { readback.arguments.work(draw, args) } else { Work::NotEmitted };
                for region in &readback.lookups {
                    self.expected_sites += usize::from(work != Work::NotEmitted);
                    let mut matched = false;
                    let mut fault = None;
                    for entry in 0..=region.lookup.entries {
                        let [mask, payload] = region.mark(words, draw, entry);
                        if mask == 0 && payload == 0 { continue; }
                        if work != Work::Active {
                            fault = Some("lookup_marker_unexpected");
                        } else if !region.valid_marker(entry, mask, payload) {
                            fault = Some("lookup_marker_invalid");
                        } else if let Some(ticket) = &ticket && let Ok(seal) = ticket.selection {
                            FencedSelection { seal, mask }.record(
                                scope, ticket.at, readback.first_launch + u64::from(draw),
                                ticket.epoch, ticket.stage, region, entry, payload, fixture, ticket.stage_reads.as_ref(),
                            );
                            matched = true;
                        }
                    }
                    if let Some(reason) = fault {
                        self.lookup_faults.push(readback.report(region, draw, reason));
                    } else {
                        match work {
                            Work::Active if matched => self.matched_sites += 1,
                            Work::Active => self.lookup_gaps.push(readback.report(region, draw, "lookup_marker_missing")),
                            Work::Zero(proof) => self.zero_work.push(readback.report(region, draw, proof)),
                            Work::NotEmitted => {}
                        }
                    }
                }
            }
            let zero_work = if !readback.lookups.is_empty() && ticket.is_some() && readback.stage == Stage::Compute {
                match readback.arguments.work(0, args) {
                    Work::Zero(proof) => Some(proof),
                    _ => None,
                }
            } else {
                None
            };
            let Some(ticket) = ticket else { continue };
            #[cfg(test)]
            let writer = ticket.writer;
            #[cfg(not(test))]
            let writer: Option<rdna::seal::WriterInput> = None;
            for (i, request) in ticket.requests.into_iter().enumerate() {
                let offset = HEADER_BYTES + i as u64 * ENTRY_BYTES;
                let address = unsafe { base.add(offset as usize).cast::<u32>() };
                let mut record = [0; ENTRY_WORDS];
                unsafe { std::ptr::copy_nonoverlapping(address, record.as_mut_ptr(), record.len()) };
                let publication = ticket.texture_publications.get(&(ticket.address + offset));
                if let Some((launch, _)) = publication && !resolver_job_completed(&mut record) {
                    self.launch_gaps.push(LaunchGap { at: ticket.at, launch: *launch, emitter: Emitter::ComputeResolver,
                        kind: "lookup_probe_unavailable", reason: "table_probe_resolver_output_missing", argument_gap: None });
                    record[5] = PENDING;
                }
                if record[0] as usize != request.table || record[1] as usize != request.entry {
                    let (launch, emitter) = publication.map_or((readback.first_launch, Emitter::Shader(Stage::Compute)),
                        |(launch, _)| (*launch, Emitter::ComputeResolver));
                    self.launch_gaps.push(LaunchGap { at: ticket.at, launch, emitter,
                        kind: "lookup_probe_unavailable", reason: "table_probe_record_identity_mismatch", argument_gap: None });
                }
                if ticket.selection.is_ok() && zero_work.is_none() {
                    [record[2], record[16]] = readback.table_mark(words, request.table, Some(request.entry));
                    if request.entry == 0 {
                        record[2] |= readback.table_mark(words, request.table, None)[0];
                    }
                }
                let found = Observation { at: ticket.at, request, record, selection: ticket.selection };
                found.evaluate(scope, zero_work);
                if let Some((launch, publication)) = publication
                    && record[0] as usize == request.table && record[1] as usize == request.entry
                {
                    if request.resolver_job.is_some() && record[5] != PENDING {
                        record_resolver(scope, ticket.at, ticket.epoch, publication, &record, request.table,
                            request.entry, request.entry == 0 && request.known_base.is_none(), fixture);
                    }
                    if found.selection.is_ok() && record[5] != PENDING && record[2] & TABLE_PROBE_INSIDE_BIT != 0 {
                        record_texture(scope, ticket.at, *launch, ticket.epoch, publication, &record, record[16],
                            request.table, Some(request.entry), fixture, writer.clone());
                    }
                }
                self.observations.push(found);
            }
            let args_offset = ticket.device_offset + ticket.device.len() as u64 * ENTRY_BYTES;
            for (i, request) in ticket.device.into_iter().enumerate() {
                let offset = ticket.device_offset + i as u64 * ENTRY_BYTES;
                let Some((launch, publication)) = ticket.texture_publications.get(&(ticket.address + offset)) else { continue };
                let address = unsafe { base.add(offset as usize).cast::<u32>() };
                let mut record = [0; ENTRY_WORDS];
                unsafe { std::ptr::copy_nonoverlapping(address, record.as_mut_ptr(), record.len()) };
                if !resolver_job_completed(&mut record) {
                    self.launch_gaps.push(LaunchGap { at: ticket.at, launch: *launch, emitter: Emitter::ComputeResolver,
                        kind: "lookup_probe_unavailable", reason: "table_probe_resolver_output_missing", argument_gap: None });
                    continue;
                }
                let slot = if let Some(entry) = request.table_entry {
                    record_resolver(scope, ticket.at, ticket.epoch, publication, &record, request.resource,
                        entry, false, fixture);
                    if ticket.selection.is_err() || zero_work.is_some() { continue; }
                    let mark = readback.table_mark(words, request.resource, Some(entry));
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
                record_texture(scope, ticket.at, *launch, ticket.epoch, publication, &record, slot,
                    request.resource, request.table_entry, fixture, writer.clone());
            }
            if let Some(request) = ticket.args.as_ref()
                && let Some((_, publication)) = ticket.texture_publications.get(&(ticket.address + args_offset))
            {
                let start = args_offset as usize / 4;
                let record = words[start..start + ENTRY_WORDS].try_into().expect("checked ticket extent");
                record_args(scope, ticket.at, ticket.epoch, publication, record, request, fixture);
            }
        }
    }

    pub(super) fn report(&self, text: &mut String) {
        let _ = writeln!(text, "table_lookup_audit expected={} matched={} zero_work={} gaps={} faults={}",
            self.expected_sites, self.matched_sites, self.zero_work.len(), self.lookup_gaps.len(), self.lookup_faults.len());
        let _ = writeln!(text, "table_launch_audit resolver_expected={} resolver_matched={} gaps={}",
            self.resolver_expected, self.resolver_matched, self.launch_gaps.len());
        for gap in &self.launch_gaps {
            let _ = writeln!(text, "table_launch gap {gap}");
        }
        for (status, rows) in [("gap", &self.lookup_gaps), ("fault", &self.lookup_faults), ("zero_work", &self.zero_work)] {
            for row in rows {
                let _ = writeln!(text, "table_lookup {status} {row}");
            }
        }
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

    pub(super) fn seal_gaps(&self) -> BTreeMap<rdna::seal::RowKey<'static>, Vec<String>> {
        let mut gaps = BTreeMap::<_, Vec<_>>::new();
        let mut add = |emitter, message: String| {
            if matches!(emitter, Emitter::DrawResolver | Emitter::ComputeResolver) {
                gaps.entry(replay_row("images/tsharp.rs::texture_spec_mapped", "descriptor.tsharp.spec"))
                    .or_default().push(message);
                return;
            }
            let fence = "issue/allwhy/what_if.rs::Scope::fence";
            for check in ["table.select.index_rejected", "table.select.null_selected"] {
                gaps.entry(replay_row(fence, check)).or_default().push(message.clone());
            }
            if emitter == Emitter::Shader(Stage::Compute) {
                for check in ["table.select.index_domain", "table.read.selected_slot"] {
                    gaps.entry(replay_row("compute.rs::read_table", check)).or_default().push(message.clone());
                }
            }
        };
        for report in self.lookup_gaps.iter().chain(&self.lookup_faults) {
            add(Emitter::Shader(report.stage), report.to_string());
        }
        for report in &self.zero_work {
            add(Emitter::Shader(report.stage), format!("lookup_probe_unavailable reason={report}"));
        }
        for report in &self.launch_gaps {
            add(report.emitter, report.to_string());
        }
        gaps
    }
}

impl Unavailable {
    fn inspect(self, copied: bool, slabs: &[Buffers], gaps: &mut Vec<LaunchGap>) {
        let args = match self.copy {
            Ok(None) => Ok(&[][..]),
            Ok(Some((slab, offset))) if copied => {
                let address = unsafe { slabs[slab].host.2.add(offset as usize).cast::<u32>() };
                Ok(unsafe { std::slice::from_raw_parts(address, self.arguments.bytes() as usize / 4) })
            }
            Ok(Some(_)) => Err("table_probe_fenced_copy_missing"),
            Err(reason) => Err(reason),
        };
        let mut push = |record, argument_gap| {
            gaps.push(LaunchGap { at: self.at, launch: self.launch + u64::from(record), emitter: Emitter::Shader(self.stage),
                kind: "lookup_probe_unavailable", reason: self.reason, argument_gap });
        };
        if args.is_ok_and(|words| self.arguments.empty_indirect(words)) {
            push(0, Some("zero_draw_count"));
            return;
        }
        for record in 0..self.arguments.capacity() {
            match args {
                Ok(words) => match self.arguments.work(record, words) {
                    Work::Active => push(record, None),
                    Work::Zero(reason) => push(record, Some(reason)),
                    Work::NotEmitted => {}
                },
                Err(reason) => push(record, Some(reason)),
            }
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

fn probe_stage(stage: Stage) -> vk::PipelineStageFlags2 {
    match stage {
        Stage::Vertex => vk::PipelineStageFlags2::VERTEX_SHADER,
        Stage::TessEval => vk::PipelineStageFlags2::TESSELLATION_EVALUATION_SHADER,
        Stage::Fragment => vk::PipelineStageFlags2::FRAGMENT_SHADER,
        Stage::Compute => vk::PipelineStageFlags2::COMPUTE_SHADER,
        Stage::MeshGs(_) => vk::PipelineStageFlags2::MESH_SHADER_EXT,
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
        &self, scope: &mut Scope, at: At, launch: u64, epoch: u64, stage: Stage, region: &LookupRegion, entry: usize, payload: u32, fixture: bool,
        stage_reads: Option<&(WriterView, Vec<(u64, u64)>)>,
    ) {
        let lookup = region.lookup;
        let [extent, selection] = region.partitions;
        let mask = self.mask;
        let bound = mask & TABLE_PROBE_SUCCESS != 0;
        let inside = mask & TABLE_PROBE_INSIDE_BIT != 0;
        let outside = mask & TABLE_PROBE_OUTSIDE_BIT != 0;
        let Some((capture, device_offer)) = scope.range_replay_identity() else { return };
        let occurrence = Occurrence { command: at.cmd(), version: epoch, generation: 0 };
        let index = if inside { entry as u32 } else { payload };
        let run = if fixture { Run::Fixture } else { Run::Replay { capture } };
        let (scenario, specialization) = match stage {
            Stage::Compute => ("native", "compute"),
            Stage::Vertex | Stage::TessEval => ("graphics-vertex", "vertex"),
            Stage::Fragment => ("graphics-pixel", "pixel"),
            Stage::MeshGs(_) => ("graphics-mesh", "mesh"),
        };
        let compute = stage == Stage::Compute;
        if compute {
            // The wifcomp selection rows take the same fenced marker as the range rows.
            let mut adopt_lookup = |mask, class, predicate| adopt(scope,
                lookup_input(at, epoch, run, device_offer, class, lookup.table, index, lookup.entries as u32,
                    inside.then_some(payload)), &FencedSelection { seal: self.seal, mask }, predicate);
            if inside {
                adopt_lookup(TABLE_PROBE_INSIDE_BIT, "inside", "table.select.index_domain");
                adopt_lookup(mask, if bound { "bound" } else { "null" }, "table.read.selected_slot");
            } else {
                adopt_lookup(TABLE_PROBE_OUTSIDE_BIT, "outside", "table.select.index_domain");
            }
        }
        if !compute && (inside || outside) {
            // The stage's descriptor words were not saved at this command: the GPU's own lookup decided the slot. The same marker is
            // adopted for the unobserved-selection row, as a device observation and under the ordered writer log's answer.
            let lookups: &[(u32, &'static str, &'static str)] = if inside {
                &[(TABLE_PROBE_INSIDE_BIT, "inside", "table.select.index_domain"), (mask, if bound { "bound" } else { "null" }, "table.read.selected_slot")]
            } else {
                &[(TABLE_PROBE_OUTSIDE_BIT, "outside", "table.select.index_domain")]
            };
            let mut game = super::game_memory::Tally::default();
            let ordered = stage_reads.map(|(view, reads)| stage_t::ordered_operands(view, run, reads, &mut game));
            // The stage's descriptor bytes no executed command wrote are the game's own memory: one counted line of the command.
            scope.game_memory.add(Some(at), &game);
            if let Some(Err(reason)) = &ordered && *reason != "writer_unrecorded" {
                scope.replay_finding(at, Some(UNOBSERVED_SELECTION), "native_stage_descriptor_lookup", reason, format_args!("launch={launch} stage={stage:?}"));
            }
            for &(mask, class, predicate) in lookups {
                let mut adopt_as = |scenario, provenance| {
                    let input = Input {
                        row: UNOBSERVED_SELECTION, scenario, class, occurrence, run, provenance, device_offer, specialization,
                    };
                    adopt(scope, input, &FencedSelection { seal: self.seal, mask }, predicate);
                };
                adopt_as(scenario, Provenance::DeviceTableLookup {
                    resource: lookup.table, index, entries: lookup.entries as u32, slot: inside.then_some(payload),
                });
                if let Some(Ok(provenance)) = &ordered {
                    adopt_as(if stage == Stage::Vertex { "ordered_graphics_vertex" } else { "ordered_graphics_pixel" }, provenance.clone());
                }
            }
        }
        let rows = [
            ("compute.rs::read_table", "table.read.selected_slot", "table.read.selected_slot", Some(selection), compute && inside),
            ("compute.rs::read_table", "table.select.index_domain", "table.select.index_domain", Some(extent), compute && (inside || outside)),
            ("issue/allwhy/what_if.rs::Scope::fence", "table.select.index_rejected", "table.select.index_domain", None, inside || outside),
            ("issue/allwhy/what_if.rs::Scope::fence", "table.select.null_selected", "table.read.selected_slot", Some(selection), inside),
        ];
        for (owner, check, predicate, partition, reached) in rows {
            if !reached { continue; }
            let mut adopt = |mask, class| {
                let provenance = Provenance::TableLookup {
                    launch, resource: lookup.table, image_pc: region.site.image_pc, load_pc: region.site.load_pc,
                    index, entries: lookup.entries as u32,
                    slot: inside.then_some(payload), partition,
                };
                let input = Input {
                    row: replay_row(owner, check), scenario,
                    class, occurrence, run, provenance, device_offer, specialization,
                };
                if !fixture {
                    // This binds a received outcome to its seal evaluation.
                    // The command/site obligation already existed in Probe::queue.
                    scope.range_expected.push(input.clone());
                }
                let mut evaluation = Evaluation::<On>::begin(&mut scope.sealed, || input);
                crate::gpu::native_frame::issue::adopt_table_probe(&FencedSelection { seal: self.seal, mask }, predicate, &mut evaluation);
            };
            if predicate == "table.read.selected_slot" {
                adopt(mask, if bound { "bound" } else { "null" });
            } else {
                if inside { adopt(TABLE_PROBE_INSIDE_BIT, "inside"); }
                if outside { adopt(TABLE_PROBE_OUTSIDE_BIT, "outside"); }
            }
        }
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
    scope: &mut Scope, at: At, launch: u64, epoch: u64, publication: &TexturePublication, r: &[u32; ENTRY_WORDS],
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
            launch, resource, element, address: (address != 0).then_some(address), binding: r[18], slot: r[19],
            view: view.view.as_raw(), image: view.image.as_raw(), publication: publication.version,
            declared_layout: view.declared.as_raw(), actual_layout: view.actual.as_raw(),
            words: r[8..16].try_into().expect("T# occupies eight dwords"), writer,
        },
        device_offer,
        specialization: "compute",
    });
    let observed = FencedSelection { seal: publication.seal, mask: r[17] };
    crate::gpu::native_frame::issue::adopt_table_probe(&observed, key, &mut evaluation);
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

    fn evaluate(&self, scope: &mut Scope, zero_work: Option<&'static str>) {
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
        if let Some(proof) = zero_work {
            scope.check(self.at, Check::TableSelection.rule(), 0, Outcome::NotApplicable(proof), Some(instance));
        } else if let Err(name) = self.selection {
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

/// The dispatch marker the resolver's first invocation stores (or not).
/// The host filled the word with zero before the dispatch.
fn resolver_completion(word: u32) -> Option<(&'static str, &'static str)> {
    match word {
        rdna::kernels::RESOLVE_PROBE_COMPLETED => None,
        0 => Some(("lookup_marker_missing", "table_probe_resolver_completion_missing")),
        _ => Some(("lookup_marker_invalid", "table_probe_resolver_completion_invalid")),
    }
}

fn resolver_job_completed(record: &mut [u32; ENTRY_WORDS]) -> bool {
    let word = rdna::kernels::RESOLVE_PROBE_JOB_COMPLETION_BYTE as usize / 4;
    std::mem::take(&mut record[word]) == rdna::kernels::RESOLVE_PROBE_COMPLETED
}

fn resolver_reason(code: u32) -> &'static str {
    crate::gpu::native_frame::ring::code_name(code).unwrap_or("table_probe_resolver_status_unrecognized")
}

pub(super) fn forget(scope: &mut Scope, at: At, rule: Check, value: u64) {
    if let Some(checks) = scope.checks.get_mut(&at) {
        checks.retain(|check| check.rule != rule.rule() || check.value != Some(value) || !super::check_fold::forgettable(check.outcome));
    }
    // fixm4mem4: the command's lines folded at an earlier fence are withdrawn by a tombstone.
    if let Some(fold) = scope.check_fold.as_mut() {
        fold.forget(at, rule.rule(), value);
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
mod graphics_fixture;

#[cfg(test)]
mod readback_tests;

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::gpu::native_frame::{
        bindless::{self, Key, Purpose, TableLayout, ViewInfo},
        compute::{ComputeObject, CsGpu, Launch, VkGpu},
        issue::{arena::{DevRun, DeviceRuns, Written}, barrier::VkRecorder, seam::{BufRef, Recorder}},
        resolve::{Chain, Job, Op, Src, Stamp},
    };
    use crate::gpu::native_pass::direct::store::{
        compute::{ComputeRegs, native_spec}, computevk::{replay_table_shader, table_probe_words},
    };
    use crate::gpu::native_pass::direct::work::{DeviceWork, Site};
    use rdna::{analysis::ResKind, translate as tr};
    use std::sync::Arc;

    pub(in crate::gpu::native_frame) fn table_readback_witnesses(visit: &mut impl FnMut(&Scope)) {
        visit(&capture_table_readback(false).0);
    }

    pub(crate) fn sealed_table_decisions() -> &'static (rdna::seal::WitnessBatch, Vec<Input>) {
        static CAPTURE: std::sync::OnceLock<(rdna::seal::WitnessBatch, Vec<Input>)> = std::sync::OnceLock::new();
        CAPTURE.get_or_init(|| {
            let (scope, expected) = capture_table_readback(true);
            assert_lookup_audit(&scope);
            readback_tests::record_snapshot(&scope);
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
                src_stride: 12, dst_stride: 12, index_elems: 0, count_src: 0, count_dst: 0, tail_dst: 0, empty_last: 0,
                limits, local: local.unwrap_or([1; 3]),
            }, (dst, offset));
            let request = ArgsRequest { job: 0, range, limits, local, writers };
            let stamp = Stamp { recording: rec.recording(), start: rec.write_epoch(), now: rec.write_epoch() };
            let cb = rec.cmd();
            let ring = rec.ring().address();
            let mut ticket = scope.shader_probe.begin(at(seq), cb, Vec::new(), &[], stamp.now,
                &[], Vec::new(), Some(request), Arguments::Dispatch([1; 3]), Err("table_probe_no_shader_lookup")).unwrap();
            let outputs = ticket.resolver_outputs();
            let batch_marker = scope.shader_probe.resolver_marker(cb).unwrap();
            let (recorded, publication) = gpu.resolve_table_probe(cb, &[job], stamp, seq as u32, 0, ring,
                runs, true, None, &outputs, batch_marker.address, None).unwrap();
            assert!(recorded);
            scope.shader_probe.queue_resolver(at(seq), 0, Emitter::ComputeResolver, Ok(batch_marker));
            ticket.resolver_recorded(0, &outputs, publication.expect("indirect resolver ran with its observation slot"));
            let request = ticket.args.as_ref().unwrap();
            for axis in 0..3 {
                expected.push(args_input(at(seq), stamp.now, Run::Fixture, 1, request, axis,
                    raw[axis], groups[axis], refused[axis], None));
                expected_groups.push((seq, stamp.now, request.range, request.limits, request.local,
                    request.writers.clone(), axis, raw[axis], groups[axis], refused[axis]));
            }
            scope.shader_probe.queue_compute(ticket, 1);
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

    fn assert_lookup_audit(scope: &Scope) {
        let probe = &scope.shader_probe;
        // Two graphics sites share each table. One surviving site cannot
        // satisfy its sibling. The fragment on the last draw wrote without
        // a command-time expectation. Both forms share the compute fence.
        let mut gaps: Vec<_> = probe.lookup_gaps.iter().map(|row| (row.at.seq, row.launch, row.stage, row.reason)).collect();
        let mut expected = vec![
            (20, 0, Stage::Compute, "lookup_marker_missing"),
            (22, 0, Stage::Compute, "lookup_marker_missing"),
            (23, 0, Stage::Compute, "lookup_marker_missing"),
            (108, 0, Stage::Vertex, "lookup_marker_missing"),
            (108, 0, Stage::Vertex, "lookup_marker_missing"),
            (109, 0, Stage::Vertex, "lookup_marker_missing"),
        ];
        for seq in [112, 113] {
            for stage in [Stage::Vertex, Stage::Fragment] {
                expected.extend([(seq, 1, stage, "lookup_marker_missing"); 2]);
            }
        }
        for seq in [116, 117] {
            for stage in [Stage::Vertex, Stage::Fragment] {
                expected.extend([(seq, 0, stage, "lookup_marker_missing"); 2]);
            }
        }
        if graphics_fixture::multi_record_offer() {
            for seq in [118, 119, 120, 121] {
                if seq % 2 != 0 && !ctx().draw_indirect_count { continue; }
                for launch in 0..2 {
                    for stage in [Stage::Vertex, Stage::Fragment] {
                        expected.extend([(seq, launch, stage, "lookup_marker_missing"); 2]);
                    }
                }
            }
        }
        let key = |&(seq, launch, stage, _): &(u64, u64, Stage, &str)| (seq, launch, stage.index());
        gaps.sort_unstable_by_key(key);
        expected.sort_unstable_by_key(key);
        assert_eq!(gaps, expected);
        for seq in [112, 113] {
            let active = scope.sealed.events().filter(|(_, _, input)| input.occurrence.command == seq);
            let launches: Vec<_> = active.filter_map(|(_, _, input)| match input.provenance {
                Provenance::TableLookup { launch, .. } => Some(launch),
                _ => None,
            }).collect();
            assert_eq!(launches, [0; 8], "one face or batch cannot satisfy its silent sibling");
        }
        let faults: Vec<_> = probe.lookup_faults.iter().map(|row| (row.at.seq, row.stage, row.reason)).collect();
        assert_eq!(faults, [
            (111, Stage::Fragment, "lookup_marker_unexpected"),
            (111, Stage::Fragment, "lookup_marker_unexpected"),
        ]);
        let sibling_sites: Vec<_> = probe.lookup_gaps.iter().filter(|gap| gap.at.seq == 108).collect();
        assert_ne!(sibling_sites[0].site, sibling_sites[1].site);
        assert_ne!(sibling_sites[0].offset, sibling_sites[1].offset);
        let zero: Vec<_> = probe.zero_work.iter().map(|row| (row.at.seq, row.launch, row.stage, row.reason)).collect();
        let mut expected_zero = vec![(21, 0, Stage::Compute, "group_count")];
        let (mut expected_sites, mut matched_sites) = (78, 55);
        if graphics_fixture::multi_record_offer() {
            for seq in [114, 115] {
                for stage in ["graphics-vertex", "graphics-pixel"] {
                    for launch in [0, 1] {
                        let picks = scope.sealed.events().filter(|(_, _, input)| {
                            input.occurrence.command == seq && input.scenario == stage
                                && matches!(input.provenance, Provenance::TableLookup { launch: actual, .. } if actual == launch)
                        }).count();
                        assert_eq!(picks, 4, "{stage} lost draw {launch} of {seq}");
                    }
                }
                if seq == 115 || !ctx().draw_indirect_count {
                    expected_zero.extend([(seq, 2, Stage::Vertex, "instance_count"); 2]);
                    expected_zero.extend([(seq, 2, Stage::Fragment, "instance_count"); 2]);
                    expected_sites += 4;
                }
                expected_sites += 8;
                matched_sites += 8;
            }
            for seq in [118, 119, 120, 121] {
                if seq % 2 != 0 && !ctx().draw_indirect_count { continue; }
                expected_sites += 8;
                if seq % 2 == 0 {
                    expected_zero.extend([(seq, 2, Stage::Vertex, "instance_count"); 2]);
                    expected_zero.extend([(seq, 2, Stage::Fragment, "instance_count"); 2]);
                    expected_sites += 4;
                }
            }
        }
        let mut expected_zero = expected_zero;
        let mut zero = zero;
        zero.sort_unstable_by_key(key);
        expected_zero.sort_unstable_by_key(key);
        assert_eq!(zero, expected_zero);
        assert_eq!(probe.expected_sites, expected_sites);
        assert_eq!(probe.matched_sites, matched_sites);
        let audit = super::super::wifrange::audit_replay(1, &[], [&scope.sealed], probe.seal_gaps()).unwrap();
        assert!(audit.missing().iter().any(|line| line.contains("table.select.index_rejected")
            && line.contains("lookup_marker_missing") && line.contains("seq=109")));
        assert!(audit.missing().iter().any(|line| line.contains("table.select.null_selected")
            && line.contains("lookup_marker_unexpected") && line.contains("seq=111")));
        assert!(audit.missing().iter().any(|line| line.contains("lookup_probe_unavailable reason=zero_draw_count") && line.contains("seq=110 ")));
        assert!(audit.missing().iter().any(|line| line.contains("lookup_probe_unavailable reason=group_count") && line.contains("seq=21 ")));
        // Eight table cases, four resolver emitters of two launches each (one
        // launch of every emitter silent) and the four indirect argument cases.
        assert_eq!((probe.resolver_expected, probe.resolver_matched), (20, 16));
        for (seq, emitter, _) in RESOLVER_EMITTERS {
            assert!(probe.launch_gaps.iter().any(|gap| gap.at.seq == seq && gap.launch == 1 && gap.emitter == emitter
                && gap.kind == "lookup_marker_missing"));
            assert!(probe.launch_gaps.iter().all(|gap| gap.at.seq != seq || gap.launch != 0));
        }
    }

    #[test]
    fn graphics_table_lookup_markers_reach_all_arms() {
        let (receipts, expected) = sealed_table_decisions();
        let inputs: Vec<_> = expected.iter().filter(|input| input.scenario.starts_with("graphics-")).collect();
        assert_eq!(inputs.len(), graphics_fixture::EXPECTED_INPUTS);
        for input in inputs {
            let branch = match input.class {
                "inside" => "range.table.index.inside",
                "outside" => "range.table.index.outside",
                "bound" => "range.table.slot.bound",
                "null" => "range.table.slot.null",
                _ => unreachable!(),
            };
            assert!(receipts.events().any(|(receipt, _, actual)| actual == input && receipt.branch() == branch), "{input:?}");
        }
    }

    #[test]
    fn graphics_table_lookup_draw_index_requires_the_device_feature() {
        use crate::gpu::native_pass::direct::store::computevk::table_probe_draw_index_offer;
        use crate::gpu::offer::{Features, Offer, Report};
        for supported in [false, true] {
            let features = Features { shader_draw_parameters: supported, ..Default::default() };
            let offer = Offer::from_report(Report { features, ..Default::default() });
            assert_eq!(table_probe_draw_index_offer(Some(&offer), TableProbeDrawIndex::Single), Ok(()));
            for index in [TableProbeDrawIndex::Vertex, TableProbeDrawIndex::Varying(0)] {
                assert_eq!(table_probe_draw_index_offer(Some(&offer), index),
                    if supported { Ok(()) } else { Err("table_probe_draw_index_unavailable") });
            }
        }
    }

    #[test]
    fn graphics_table_lookup_requires_the_stage_atomic_offer() {
        use crate::gpu::native_pass::direct::store::computevk::graphics_table_probe_offer as check;
        use crate::gpu::offer::{Features, Offer, Report};

        for (vertex, fragment) in [(false, false), (true, false), (false, true), (true, true)] {
            let features = Features { vertex_pipeline_stores_and_atomics: vertex, fragment_stores_and_atomics: fragment, ..Default::default() };
            let offer = Offer::from_report(Report { features, ..Default::default() });
            assert_eq!(check(Stage::Vertex, Some(&offer)), if vertex { Ok(()) } else { Err("table_probe_graphics_stage_atomics_unavailable") });
            assert_eq!(check(Stage::Fragment, Some(&offer)), if fragment { Ok(()) } else { Err("table_probe_graphics_stage_atomics_unavailable") });
        }
        assert_eq!(check(Stage::Vertex, None), Err("table_probe_graphics_device_offer_unavailable"));
    }

    #[test]
    fn each_unavailable_lookup_reaches_the_shared_audit_with_its_launch_key() {
        let mut scope = Scope::default();
        let at = At { queue: 2, submit: 3, seq: 4, packet: 0x20 };
        let reasons = [
            "table_probe_graphics_device_offer_unavailable", "table_probe_graphics_stage_atomics_unavailable",
            "table_probe_draw_index_unavailable", "table_probe_draw_index_varying_unavailable",
            rdna::translate::TABLE_PROBE_VARYING_CONFLICT, rdna::translate::TABLE_PROBE_VARYING_LIMIT,
            rdna::translate::TABLE_PROBE_DRAW_INDEX_GEOMETRY, "table_probe_draw_index_vertex_block_unavailable",
            "table_probe_graphics_code_unavailable", "table_probe_graphics_spec_unavailable",
            "table_probe_stored_spec_unavailable", "table_probe_layout_unavailable", "table_probe_shader_objects_disabled",
            "table_probe_analysis_failed", "table_probe_translation_failed", "table_probe_translation_warning",
            "table_probe_shader_unavailable", "table_probe_shader_sites_unavailable", "table_probe_graphics_block_unavailable",
            "table_probe_lookup_extent_missing", "table_probe_extent_unregistered", "table_probe_command_buffer_missing",
            OVERFLOW, "table_probe_device_address_unavailable", "table_probe_device_buffer_unavailable",
            "table_probe_host_buffer_unavailable", "table_probe_rasterizer_discard",
        ];
        let args = Arguments::Draw { vertices: 1, instances: 1 };
        for (ordinal, reason) in reasons.into_iter().enumerate() {
            scope.shader_probe.queue_unavailable(at, ordinal as u64, Stage::Fragment, args, reason);
        }
        for (ordinal, reason) in ["vertex_or_index_count", "instance_count", "group_count", "zero_draw_count",
            "dispatch_start_past_end", "compute_shader_en_clear_noop", "empty_scissors"].into_iter().enumerate()
        {
            scope.shader_probe.no_work(at, ordinal as u64, Stage::Compute, reason);
        }
        let mut probe = std::mem::take(&mut scope.shader_probe);
        probe.after_fence(&mut scope);
        let audit = super::super::wifrange::audit_replay(1, &[], [&scope.sealed], probe.seal_gaps()).unwrap();
        for (ordinal, reason) in reasons.into_iter().enumerate() {
            let key = format!("queue=2 submit=3 seq=4 packet=0x20 launch={ordinal} emitter=Shader(Fragment)");
            assert!(audit.missing().iter().any(|line| line.contains(&format!("lookup_probe_unavailable reason={reason} "))
                && line.contains(&key)), "{reason} {key}");
        }
        assert_eq!(probe.launch_gaps.len(), reasons.len() + 7);
        assert_eq!(scope.sealed.events().count(), 0);
    }

    #[test]
    fn unavailable_resolver_is_reported_only_when_fallback_records_a_dispatch() {
        let mut probe = Probe::default();
        probe.allocation_refusal = Some("table_probe_device_buffer_unavailable");
        let at = At { queue: 0, submit: 1, seq: 2, packet: 0 };
        let cb = vk::CommandBuffer::from_raw(1);
        let mut launch = 0;
        for recorded in [true, false, true] {
            probe.record_resolver(cb, at, &mut launch, Emitter::DrawResolver, |marker| {
                assert!(marker.is_none());
                Ok((recorded, None))
            }).unwrap();
        }
        let mut scope = Scope::default();
        probe.after_fence(&mut scope);
        assert_eq!(launch, 2);
        assert_eq!(probe.resolver_expected, 2);
        assert_eq!(probe.launch_gaps.iter().map(|gap| (gap.launch, gap.reason)).collect::<Vec<_>>(),
            [(0, "table_probe_device_buffer_unavailable"), (1, "table_probe_device_buffer_unavailable")]);
    }

    #[test]
    fn resolver_completion_and_job_words_cover_every_value() {
        let completed = rdna::kernels::RESOLVE_PROBE_COMPLETED;
        assert_eq!(resolver_completion(completed), None);
        assert_eq!(resolver_completion(0), Some(("lookup_marker_missing", "table_probe_resolver_completion_missing")));
        for word in [2, completed.wrapping_add(1), PENDING] {
            assert_eq!(resolver_completion(word), Some(("lookup_marker_invalid", "table_probe_resolver_completion_invalid")));
        }
        let at = rdna::kernels::RESOLVE_PROBE_JOB_COMPLETION_BYTE as usize / 4;
        for (word, done) in [(completed, true), (0, false), (PENDING, false)] {
            let mut record = [7; ENTRY_WORDS];
            record[at] = word;
            assert_eq!(resolver_job_completed(&mut record), done);
            // The completion word is taken before the consumer writes its mark.
            assert_eq!(record[at], 0);
            assert!(record.iter().enumerate().all(|(i, &w)| i == at || w == 7));
        }
    }

    #[test]
    fn each_resolver_gap_reaches_the_shared_audit_with_its_launch_key() {
        let mut scope = Scope::default();
        let at = At { queue: 1, submit: 2, seq: 9, packet: 0x40 };
        let fake = ResolverMarker { slab: 0, offset: 0, address: 0x1000 };
        let mut probe = Probe::default();
        // Ordinal 0: the probe kernel could not record, the native fallback did.
        probe.queue_resolver(at, 0, Emitter::DrawResolver, Err("table_probe_resolver_unavailable"));
        // Ordinal 1: a marker was recorded but the fenced copy was not.
        probe.queue_resolver(at, 1, Emitter::ComputeResolver, Ok(fake));
        probe.resolver_output_unavailable(at, 2, Emitter::ComputeResolver, "table_probe_resolver_batch_joined_without_outputs");
        probe.resolver_output_unavailable(at, 3, Emitter::ComputeResolver, "table_probe_layout_unavailable");
        probe.after_fence(&mut scope);
        assert_eq!(probe.resolver_expected, 2);
        assert_eq!(probe.resolver_matched, 0);
        let rows = [
            (0, Emitter::DrawResolver, "table_probe_resolver_unavailable"),
            (1, Emitter::ComputeResolver, "table_probe_fenced_copy_missing"),
            (2, Emitter::ComputeResolver, "table_probe_resolver_batch_joined_without_outputs"),
            (3, Emitter::ComputeResolver, "table_probe_layout_unavailable"),
        ];
        let mut gaps: Vec<_> = probe.launch_gaps.iter().map(|gap| (gap.launch, gap.emitter, gap.reason)).collect();
        gaps.sort_unstable_by_key(|row| row.0);
        assert_eq!(gaps, rows);
        let audit = super::super::wifrange::audit_replay(1, &[], [&scope.sealed], probe.seal_gaps()).unwrap();
        for (launch, emitter, reason) in rows {
            let key = format!("queue=1 submit=2 seq=9 packet=0x40 launch={launch} emitter={emitter:?}");
            assert!(audit.missing().iter().any(|line| line.contains("descriptor.tsharp.spec")
                && line.contains(&format!("lookup_probe_unavailable reason={reason} ")) && line.contains(&key)), "{reason} {key}");
        }
        // Must change nothing: no resolver work leaves no launch line.
        let mut empty = Probe::default();
        empty.after_fence(&mut Scope::default());
        assert!(empty.launch_gaps.is_empty() && empty.seal_gaps().is_empty());
        assert_eq!((empty.resolver_expected, empty.resolver_matched), (0, 0));
    }

    #[test]
    fn compute_table_and_indirect_readbacks_match_launch_expectations() {
        let (batch, expected) = sealed_table_decisions();
        let checked = expected.iter().filter(|input| input.row.family == "wifcomp");
        for input in checked {
            assert!(batch.events().any(|(_, _, seen)| seen == input), "{input:?}");
        }
    }

    /// The resolver emitters of the graphics capture: command, emitter and
    /// whether the batch carries the picture output.
    pub(super) const RESOLVER_EMITTERS: [(u64, Emitter, bool); 4] = [
        (24, Emitter::ComputeResolver, false), (25, Emitter::DrawResolver, true),
        (26, Emitter::ComputeResolver, true), (27, Emitter::DrawResolver, false),
    ];

    fn capture_table_readback(graphics: bool) -> (Scope, Vec<Input>) {
        let _device = crate::mem::test_state::DEVICE.lock();
        let _stream = bindless::one_stream();
        crate::gpu::vk::init().expect("device for table probe witness");
        let c = ctx();
        if std::env::var_os("DS_TEST_TABLE_SHADER_OBJECTS").is_some_and(|value| value == "1") {
            assert!(c.direct.is_some(), "table_probe_shader_objects_disabled");
        }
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
            aspect: vk::ImageAspectFlags::COLOR.as_raw(), volume: false });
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
        let (code, seal, sites) = table_probe_words(&insts, &spec).unwrap();
        let canonical = crate::gpu::offer_modes::translate_stage(&insts, &plan, &spec).unwrap().spirv;
        let (object, pipeline) = if c.direct.is_some() {
            let object = replay_table_shader(&insts, &spec).unwrap();
            assert_eq!(object.sites.as_ref(), sites);
            (object.shader, vk::Pipeline::null())
        } else {
            let shader = unsafe { c.device.work_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None, Site::Exec) }.unwrap();
            let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(shader).name(c"main");
            let pipeline = unsafe { c.device.work_compute_pipelines(vk::PipelineCache::null(),
                &[vk::ComputePipelineCreateInfo::default().flags(vk::PipelineCreateFlags::DISPATCH_BASE)
                    .stage(stage).layout(pipeline_layout)], None, Site::Exec) }.unwrap()[0];
            unsafe { c.device.destroy_shader_module(shader, None) };
            (vk::ShaderEXT::null(), pipeline)
        };
        assert_eq!(crate::gpu::offer_modes::translate_stage(&insts, &plan, &spec).unwrap().spirv, canonical);
        assert_eq!(sites.len(), 1);
        let object = ComputeObject { shader: object, set_layout, pipeline_layout, push: false, sgpr_pc: false, bindless: true,
            addresses: true, lod_stats: false, local_size: [1; 3] };
        let dispatch = |gpu: &mut VkGpu, cb, launch| {
            if object.shader != vk::ShaderEXT::null() {
                gpu.dispatch(cb, &object, &[], launch).unwrap();
            } else {
                unsafe {
                    c.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipeline);
                    match launch {
                        Launch::Direct(g) => c.device.cmd_dispatch(cb, g[0], g[1], g[2]),
                        Launch::Indirect { buffer, offset, .. } => c.device.cmd_dispatch_indirect(cb, buffer, offset),
                        Launch::Base { start, count } | Launch::Tail { start, count, .. } => c.device.cmd_dispatch_base(cb, start[0], start[1], start[2], count[0], count[1], count[2]),
                    }
                }
            }
        };
        let usage = vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::INDIRECT_BUFFER;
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
            let launch = Launch::Direct([1; 3]);
            let mut ticket = scope.shader_probe.begin(at, cb, sample, &block, rec.write_epoch(), &lookup, device,
                None, launch.into(), Ok((&sites, seal))).unwrap();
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
                    provenance: Provenance::TableLookup { launch: 1, resource, image_pc: sites[0].image_pc, load_pc: sites[0].load_pc,
                        index, entries, slot: selected_slot, partition },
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
            let batch_marker = scope.shader_probe.resolver_marker(cb).unwrap();
            let (recorded, publication) = gpu.resolve_table_probe(cb, std::slice::from_ref(&job), stamp, seq as u32, 0, ring, &runs, true, None,
                &outputs, batch_marker.address, None).unwrap();
            assert!(recorded);
            scope.shader_probe.queue_resolver(at, 0, Emitter::ComputeResolver, Ok(batch_marker));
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
                        launch: 0, resource, element: Some(entry as usize), address: Some(guest_base + source), binding,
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
            ticket.resolver_recorded(0, &outputs, publication);
            gpu.bind_table(cb, &object, rec.recording());
            let sgpr = gpu.address_of(job.block.0).unwrap() + job.block.1;
            gpu.push_fixed(cb, &object, seq as u32, 0, ring, 0, sgpr);
            gpu.push_table_probe(cb, &object, ticket.address());
            dispatch(&mut gpu, cb, launch);
            scope.shader_probe.queue_compute(ticket, 1);
            rec.read_unbounded();
            expected.push((at, source, table_base, selection, binding_result));
        }
        assert!(scope.shader_probe.observations.is_empty());
        // A later write to the same GPU bytes must not replace the words
        // consumed by the resolver or the selected slot in an older command.
        rec.cp_fill(BufRef { buffer: guest, offset: 0, len: 256 }, u32::MAX).unwrap();
        indirect_group_gpu_witnesses(&mut scope, &mut gpu, &mut rec, guest, device, guest_base, &runs, &mut audit_inputs);
        if graphics {
            rec.cp_write(BufRef { buffer: guest, offset: 228, len: 24 }, &[1, 1, 1, 1, 0, 1]).unwrap();
            rec.buffer_use(BufRef { buffer: guest, offset: 228, len: 24 }, crate::gpu::native_frame::issue::seam::Use::Indirect);
            for (seq, launch) in [
                (20, Launch::Direct([1; 3])),
                (21, Launch::Indirect { buffer: guest, offset: 240, word: 0 }),
                (22, Launch::Base { start: [1, 0, 0], count: [1; 3] }),
                (23, Launch::Indirect { buffer: guest, offset: 228, word: 0 }),
            ] {
                let at = At { queue: 0, submit: 1, seq, packet: 0 };
                let cb = rec.cmd();
                let mut block = vec![0; tr::sgpr_data_dwords_bindless(&plan) as usize];
                let extent = row.reserve(&mut block, 1);
                block[row.entries(extent).at(0)] = slot;
                let (buffer, offset) = gpu.upload_resolved(cb, &block).unwrap();
                let ticket = scope.shader_probe.begin(at, cb, Vec::new(), &block, rec.write_epoch(),
                    &[Lookup { table: resource, entries: 1 }], Vec::new(), None, launch.into(), Ok((&sites, seal))).unwrap();
                if seq != 21 {
                    scope.shader_probe.test_limit_sites(cb, &ticket, 0);
                }
                gpu.bind_table(cb, &object, rec.recording());
                let address = gpu.address_of(buffer).unwrap() + offset;
                gpu.push_fixed(cb, &object, seq as u32, 0, rec.ring().address(), 0, address);
                gpu.push_table_probe(cb, &object, ticket.address());
                dispatch(&mut gpu, cb, launch);
                scope.shader_probe.queue(ticket);
            }
        }
        let mut draw_resolver = crate::gpu::native_frame::resolve::Resolver::new();
        let mut picture_rings = Vec::new();
        if graphics {
            for (seq, emitter, picture) in RESOLVER_EMITTERS {
                let at = At { queue: 0, submit: 1, seq, packet: 0 };
                let mut ordinal = 0;
                for silent in [false, true] {
                    let picture_ring = if picture {
                        let mut ring = crate::gpu::native_frame::prtpics::descriptor::Ring::new().unwrap();
                        let address = ring.begin_batch().unwrap();
                        picture_rings.push(ring);
                        Some(address)
                    } else {
                        None
                    };
                    let cb = rec.cmd();
                    let ring = rec.ring().address();
                    let stamp = Stamp { recording: rec.recording(), start: rec.write_epoch(), now: rec.write_epoch() };
                    let mut job = Job::table_entry(vec![Src::Known(0); 8], 0, binding);
                    job.block = gpu.upload_resolved(cb, &[0]).unwrap();
                    let (recorded, _) = scope.shader_probe.record_resolver(cb, at, &mut ordinal, emitter, |marker| {
                        let marker = marker.expect("fixture has a marker allocation");
                        let address = if silent { 0 } else { marker };
                        let jobs = std::slice::from_ref(&job);
                        match emitter {
                            Emitter::ComputeResolver => gpu.resolve_table_probe(cb, jobs, stamp, seq as u32, 0, ring, &runs, true, picture_ring, &[], address, None),
                            Emitter::DrawResolver => draw_resolver.record_table_probe(cb, jobs, stamp, seq as u32, 0, ring, &runs, true, picture_ring, &[], address, None),
                            _ => unreachable!(),
                        }
                    }).unwrap();
                    assert!(recorded);
                    if picture_ring.is_some() && !silent {
                        rec.submit_wait().unwrap();
                    }
                }
                assert_eq!(ordinal, 2);
            }
        }
        let graphics = graphics.then(|| graphics_fixture::record(
            &mut scope, &mut audit_inputs, &mut gpu, &mut rec, set_layout, slot,
        ));
        assert_eq!(scope.sealed.events().count(), 0);
        scope.shader_probe.record_copies(|| rec.cmd());
        rec.submit_wait().unwrap();
        scope.fence();
        drop(graphics);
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
        let no_probe = Err("table_probe_no_shader_lookup");
        let arguments = Arguments::Dispatch([1; 3]);
        assert_eq!(scope.shader_probe.begin(probes_cb_at(), vk::CommandBuffer::null(), over.clone(), &[0], 0, &[], Vec::new(), None, arguments, no_probe).err(),
            Some("table_probe_command_buffer_missing"));
        let cb = rec.cmd();
        assert_eq!(scope.shader_probe.begin(probes_cb_at(), cb, over, &[0], 0, &[], Vec::new(), None, arguments, no_probe).err(), Some(OVERFLOW));
        assert_eq!(scope.shader_probe.remaining(), budget);
        unsafe {
            c.device.destroy_pipeline(pipeline, None);
            if let Some(direct) = &c.direct {
                direct.shaders.destroy_shader(object.shader, None);
            }
            c.device.destroy_pipeline_layout(pipeline_layout, None);
            c.device.destroy_buffer(guest, None);
            c.device.free_memory(guest_mem, None);
        }
        unsafe {
            bindless::destroy_view(&c.device, view);
            bindless::destroy_owned_image(&c.device, image);
            c.device.free_memory(image_memory, None);
        }
        (scope, audit_inputs)
    }

    fn probes_cb_at() -> At {
        At { queue: 0, submit: 1, seq: 5, packet: 0 }
    }
}
