//! Ordered command-time image table observations. The resolver writes
//! the words it actually read and the binding it published. The translated
//! lookup marks the slot branch reached by an active invocation.

use super::{At, Outcome, Scope, wifcomp::Check};
use crate::gpu::vk::ctx;
use ash::vk;
use rdna::translate::{TABLE_PROBE_ENTRY_BYTES as ENTRY_BYTES, TABLE_PROBE_MAX_JOBS as MAX_JOBS,
    TABLE_PROBE_NULL_BIT, TABLE_PROBE_OUTSIDE_BIT, TABLE_PROBE_SUCCESS};
use std::collections::HashMap;
use std::fmt::Write;

pub(in crate::gpu::native_frame) const OVERFLOW: &str = "table_probe_frame_budget";
const STRIDE: u64 = ENTRY_BYTES + 4;
const BYTES: u64 = STRIDE * MAX_JOBS as u64;
const ENTRY_WORDS: usize = ENTRY_BYTES as usize / 4;
const PENDING: u32 = u32::MAX;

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

pub(in crate::gpu::native_frame) struct Ticket {
    at: At,
    offset: u64,
    requests: Vec<Request>,
    selection: Result<(), &'static str>,
    address: u64,
}

impl Ticket {
    pub fn address(&self) -> u64 { self.address }

    pub fn selection(&mut self, result: Result<(), &'static str>) {
        self.selection = result;
    }

    pub fn resolver_outputs(&self) -> Vec<(usize, u64)> {
        self.requests.iter().enumerate().filter_map(|(i, request)| {
            Some((request.resolver_job?, self.address + 4 + i as u64 * ENTRY_BYTES))
        }).collect()
    }
}

#[derive(Default)]
pub(in crate::gpu::native_frame) struct Probe {
    buffers: Option<Buffers>,
    allocation_refusal: Option<&'static str>,
    jobs: usize,
    queued: Vec<Ticket>,
    shaders: HashMap<vk::ShaderEXT, Result<vk::ShaderEXT, &'static str>>,
    observations: Vec<Observation>,
}

impl Probe {
    pub fn remaining(&self) -> usize { MAX_JOBS - self.jobs }

    pub fn shader(
        &mut self, canonical: vk::ShaderEXT, create: impl FnOnce() -> Result<vk::ShaderEXT, &'static str>,
    ) -> Result<vk::ShaderEXT, &'static str> {
        *self.shaders.entry(canonical).or_insert_with(create)
    }

    pub fn begin(
        &mut self, at: At, cb: vk::CommandBuffer, requests: Vec<Request>, block: &[u32],
    ) -> Result<Ticket, &'static str> {
        if cb == vk::CommandBuffer::null() { return Err("table_probe_command_buffer_missing"); }
        if requests.is_empty() || requests.len() > self.remaining() { return Err(OVERFLOW); }
        if let Some(name) = self.allocation_refusal { return Err(name); }
        if self.buffers.is_none() {
            match Buffers::new() {
                Ok(buffers) => self.buffers = Some(buffers),
                Err(name) => {
                    self.allocation_refusal = Some(name);
                    return Err(name);
                }
            }
        }
        let buffers = self.buffers.as_ref().expect("allocated observation buffers");
        let offset = self.jobs as u64 * STRIDE;
        self.jobs += requests.len();
        let mut initial = [0u32; 1 + MAX_JOBS * ENTRY_WORDS];
        initial[0] = requests.len() as u32;
        for (i, request) in requests.iter().enumerate() {
            let start = 1 + i * ENTRY_WORDS;
            initial[start] = request.table as u32;
            initial[start + 1] = request.entry as u32;
            initial[start + 4] = block[request.block_word];
            initial[start + 5] = PENDING;
        }
        let bytes = 4 + requests.len() as u64 * ENTRY_BYTES;
        let raw = unsafe { std::slice::from_raw_parts(initial.as_ptr().cast::<u8>(), bytes as usize) };
        // Vulkan vkCmdUpdateBuffer requires a 4-byte aligned offset and
        // length. Each region is disjoint and belongs to this command.
        let initialized = vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER).src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_READ | vk::AccessFlags2::SHADER_STORAGE_WRITE);
        unsafe {
            let device = &ctx().device;
            device.cmd_update_buffer(cb, buffers.device.0, offset, raw);
            device.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&[initialized]));
        }
        Ok(Ticket { at, offset, requests, selection: Err("table_probe_shader_unavailable"), address: buffers.device.2 + offset })
    }

    pub fn copy(&mut self, cb: vk::CommandBuffer, ticket: Ticket) {
        let buffers = self.buffers.as_ref().expect("ticket owns an observation region");
        let region = vk::BufferCopy::default().src_offset(ticket.offset).dst_offset(ticket.offset)
            .size(4 + ticket.requests.len() as u64 * ENTRY_BYTES);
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
            device.cmd_copy_buffer(cb, buffers.device.0, buffers.host.0, &[region]);
            device.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&[copied]));
        }
        self.queued.push(ticket);
    }

    /// Read once after the replay's existing successful fence.
    pub(super) fn after_fence(&mut self, scope: &mut Scope) {
        if let Some(buffers) = &self.buffers {
            for ticket in self.queued.drain(..) {
                for (i, request) in ticket.requests.into_iter().enumerate() {
                    let offset = ticket.offset + 4 + i as u64 * ENTRY_BYTES;
                    let address = unsafe { buffers.host.2.add(offset as usize).cast::<u32>() };
                    let mut record = [0; ENTRY_WORDS];
                    // The mapped base is aligned, as is every offset in
                    // the command's private host-coherent transfer region.
                    unsafe { std::ptr::copy_nonoverlapping(address, record.as_mut_ptr(), record.len()) };
                    let found = Observation { at: ticket.at, request, record, selection: ticket.selection };
                    found.evaluate(scope);
                    self.observations.push(found);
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
                unsafe { direct.shaders.destroy_shader(*shader, None) };
            }
        }
    }
}

struct Observation {
    at: At,
    request: Request,
    record: [u32; ENTRY_WORDS],
    selection: Result<(), &'static str>,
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
}

// Only the recording thread accesses the mapping and only after the fence.
unsafe impl Send for Buffers {}

impl Buffers {
    fn new() -> Result<Self, &'static str> {
        let c = ctx();
        if !c.device_addresses { return Err("table_probe_device_address_unavailable"); }
        let device = c.device_buffer_addressed(BYTES, vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST)
            .map_err(|_| "table_probe_device_buffer_unavailable")?;
        match c.host_buffer(BYTES, vk::BufferUsageFlags::TRANSFER_DST) {
            Ok(host) => Ok(Self { device, host }),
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
pub(in crate::gpu::native_frame) mod tests {
    use super::*;
    use crate::gpu::native_frame::{
        bindless::{self, Key, Purpose, TableLayout, Value},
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
        let _device = crate::mem::test_state::DEVICE.lock();
        let _stream = bindless::one_stream();
        crate::gpu::vk::init().expect("device for table probe witness");
        let c = ctx();
        let (set_layout, binding, slot, t) = {
            let mut table = bindless::table().expect("bindless device for table probe witness");
            let binding = tr::bindless_sampled_binding(tr::bindless_dim(tr::ImageDim::D2), tr::NumClass::Float);
            // The descriptor is Vulkan's valid null sampled image. Use a
            // nonzero slot to exercise a successful shader table selection.
            let slot = table.sampled(vk::ImageView::null(), vk::ImageLayout::GENERAL, binding, None).unwrap();
            assert_eq!(slot.binding, binding);
            let t = [0xef23, 0xd1001, 0xa2, 0x9000_0003, 0x54, 0x65, 0x76, 0x87];
            table.test_key(Key::tsharp(&t, Purpose::Sampled), Value {
                index: slot.index, dim: tr::bindless_dim(tr::ImageDim::D2), class: 0, binding, layout_ok: 1,
            });
            drop(table);
            (bindless::set_layout().unwrap(), binding, slot.index, t)
        };
        let mut scope = Scope::default();
        let mut gpu = VkGpu::new();
        let mut rec = VkRecorder::new(Vec::new(), Arc::new(Written::default())).unwrap();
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
        let code = table_probe_words(&insts, &spec).unwrap();
        let shader = unsafe { c.device.work_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None, Site::Exec) }.unwrap();
        let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(shader).name(c"main");
        let pipeline = unsafe { c.device.work_compute_pipelines(vk::PipelineCache::null(),
            &[vk::ComputePipelineCreateInfo::default().stage(stage).layout(pipeline_layout)], None, Site::Exec) }.unwrap()[0];
        unsafe { c.device.destroy_shader_module(shader, None) };
        let object = ComputeObject { shader: vk::ShaderEXT::null(), set_layout, pipeline_layout, push: false, sgpr_pc: false, bindless: true,
            addresses: true, lod_stats: false, local_size: [1; 3] };
        let usage = vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::STORAGE_BUFFER;
        let (guest, guest_mem, device) = c.device_buffer_addressed(256, usage).unwrap();
        let guest_base = 0x1_0000_0000u64;
        let runs = DeviceRuns { version: 1, runs: Arc::new(vec![DevRun { start: guest_base, end: guest_base + 256, dev: device }]) };
        let (table_offset, miss_offset) = (64, 128);
        let miss = [1, 2, 3, 4, 5, 6, 7, 8];
        rec.cp_write(BufRef { buffer: guest, offset: table_offset, len: 32 }, &t).unwrap();
        rec.cp_write(BufRef { buffer: guest, offset: miss_offset, len: 32 }, &miss).unwrap();
        let row = TableLayout::of(&plan, &[], resource);
        let mut expected = Vec::new();
        for (seq, source, index, selection, binding_result) in [
            (1, table_offset, 0, TABLE_PROBE_SUCCESS, slot),
            (2, miss_offset, 0, TABLE_PROBE_NULL_BIT, 0),
            (3, 512, 0, TABLE_PROBE_NULL_BIT, 0),
            (4, table_offset, 1, TABLE_PROBE_OUTSIDE_BIT, slot),
        ] {
            let table_base = guest_base + source;
            rec.cp_write(BufRef { buffer: guest, offset: 0, len: 8 },
                &[table_base as u32, (table_base >> 32) as u32]).unwrap();
            let mut block = vec![0; (tr::sgpr_data_dwords_bindless(&plan) as usize).next_multiple_of(4)];
            block[2] = 32 * index;
            let extent = row.reserve(&mut block, 1);
            let block_word = row.entries(extent).at(0);
            let at = At { queue: 0, submit: 1, seq, packet: 0 };
            let request = Request { table: resource, entry: 0, block_word, resolver_job: Some(0), known_base: None };
            let cb = rec.cmd();
            let mut ticket = scope.shader_probe.begin(at, cb, vec![request], &block).unwrap();
            ticket.selection(Ok(()));
            let ring = rec.ring().address();
            let stamp = Stamp { recording: rec.recording(), start: rec.write_epoch(), now: rec.write_epoch() };
            let job = Job::table_entry((0..8).map(|k| Src::Chain(Chain {
                base: guest_base, ops: vec![Op::Deref64(0), Op::AlignedDeref32(4 * k)],
            })).collect(), block_word as u32, binding);
            let mut job = job;
            job.block = gpu.upload_resolved(cb, &block).unwrap();
            assert!(gpu.resolve_table_probe(cb, std::slice::from_ref(&job), stamp, seq as u32, 0, ring, &runs, true, None,
                &ticket.resolver_outputs()).unwrap());
            gpu.bind_table(cb, &object, rec.recording());
            let sgpr = gpu.address_of(job.block.0).unwrap() + job.block.1;
            gpu.push_fixed(cb, &object, seq as u32, 0, ring, 0, sgpr);
            gpu.push_table_probe(cb, &object, ticket.address());
            unsafe {
                c.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipeline);
                c.device.cmd_dispatch(cb, 1, 1, 1);
            }
            scope.shader_probe.copy(cb, ticket);
            rec.read_unbounded();
            expected.push((at, source, selection, binding_result));
        }
        assert!(scope.shader_probe.observations.is_empty());
        // A later write to the same GPU bytes must not replace the words
        // consumed by the resolver or the selected slot in an older command.
        rec.cp_fill(BufRef { buffer: guest, offset: 0, len: 256 }, u32::MAX).unwrap();
        rec.submit_wait().unwrap();
        scope.fence();
        let probes = &scope.shader_probe.observations;
        assert_eq!(probes.len(), expected.len());
        for (observed, (at, source, selected, binding)) in probes.iter().zip(expected) {
            assert_eq!(observed.at, at);
            assert_eq!(observed.record[2], selected);
            assert_eq!(observed.record[4], binding);
            let words = match source { 64 => Some(t), 128 => Some(miss), _ => None };
            assert_eq!(observed.table_base(), words.map(|_| guest_base + source));
            assert_eq!(observed.record[3], if words.is_some() { 8 } else { 0 });
            if let Some(words) = words {
                assert_eq!(&observed.record[8..16], &words);
            }
            assert_eq!(observed.record[16], if selected == TABLE_PROBE_SUCCESS { binding } else { 0 });
        }
        let budget = scope.shader_probe.remaining();
        let over = vec![Request { table: 0, entry: 0, block_word: 0, resolver_job: None, known_base: None }; budget + 1];
        assert_eq!(scope.shader_probe.begin(probes_cb_at(), vk::CommandBuffer::null(), over.clone(), &[0]).err(),
            Some("table_probe_command_buffer_missing"));
        let cb = rec.cmd();
        assert_eq!(scope.shader_probe.begin(probes_cb_at(), cb, over, &[0]).err(), Some(OVERFLOW));
        assert_eq!(scope.shader_probe.remaining(), budget);
        visit(&scope);
        unsafe {
            c.device.destroy_pipeline(pipeline, None);
            c.device.destroy_pipeline_layout(pipeline_layout, None);
            c.device.destroy_buffer(guest, None);
            c.device.free_memory(guest_mem, None);
        }
        bindless::table().unwrap().release_view(vk::ImageView::null());
    }

    fn probes_cb_at() -> At {
        At { queue: 0, submit: 1, seq: 5, packet: 0 }
    }
}
