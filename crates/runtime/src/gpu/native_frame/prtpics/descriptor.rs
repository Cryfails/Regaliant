//! The picture resolver uses its own bounded ring during flagged replay.
//! Shader diagnostics can fill the frame ring without displacing picture records.
use super::super::ring;
use crate::gpu::vk::ctx;
use ash::vk;
use rdna::seal::{Evaluation, EvaluationPolicy, Input, Occurrence, Off as SealOff, Provenance, RowKey, Run, WriterInput};
use std::ops::Range;
use super::super::issue::allwhy::what_if::wifimg::Visits;

// desc_resolve evaluates up to eight word chains, with at most one USE_POINTER_CANONICAL
// per op. A key miss adds five USE_KEYMISS_WORDS records and one HOLE. Every other
// outcome adds at most one USE or HOLE after the chains.
const RECORDS_PER_JOB: usize = 8 * rdna::kernels::RESOLVE_MAX_OPS + 6;
const CAPACITY: usize = 4096;

const DRAIN_PENDING_ROW: RowKey<'static> = RowKey {
    family: "wifimg", owner: "prtpics/descriptor.rs::drain_after_fence", check: "image.fence.picture_drain",
    part: "0", prerequisite: "successful picture fence and pending batch",
};
const DRAIN_CAPACITY_ROW: RowKey<'static> = RowKey {
    part: "1", prerequisite: "mapped descriptor ring count and overflow", ..DRAIN_PENDING_ROW
};

const PICTURE_ENTRIES_ROW: RowKey<'static> = RowKey {
    check: "image.fence.picture_batch_entries", part: "0|1",
    prerequisite: "successful picture fence, readable entry interval and overflow censoring", ..DRAIN_PENDING_ROW
};

/// A successfully recorded picture dispatch. The address and recording
/// epoch tie its entire ring to the first fence that can read those bytes.
pub(in crate::gpu::native_frame) struct PictureWriter {
    pub run: Run,
    pub queue: u32,
    pub seq: u32,
    pub address: u64,
    pub recording: u64,
}

impl PictureWriter {
    fn can_drain(&self, address: u64, fence: u64) -> bool {
        self.address == address && self.recording.wrapping_add(1) == fence
    }

    fn input(&self, class: &'static str, bytes: Range<u64>, fence: u64) -> Input {
        use crate::gpu::native_frame::compute::At;
        let writer = At { queue: self.queue, seq: u64::from(self.seq), submit: self.recording, packet: 0 }.cmd();
        let capture = match self.run { Run::Fixture => 0, Run::Replay { capture } => capture };
        let occurrence = Occurrence { command: u64::MAX, version: fence, generation: capture };
        Input {
            row: PICTURE_ENTRIES_ROW, scenario: "picture_fenced_writer", class, run: self.run, occurrence,
            provenance: Provenance::Tainted(WriterInput {
                writer: Occurrence { command: writer, version: self.recording, generation: capture },
                bytes, fence_epoch: fence, run: self.run,
            }),
            device_offer: 0, specialization: "fenced picture USE ring",
        }
    }
}

#[cfg(test)]
#[path = "descriptor/fiximgc_witnesses.rs"]
pub(crate) mod fiximgc_witnesses;

#[inline(always)]
fn decide_picture_pending<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, pending: &mut bool,
) -> bool {
    if std::mem::take(pending) {
        rdna::decide!(P, evaluation, "image.picture.drain.pending", true)
    } else {
        rdna::decide!(P, evaluation, "image.picture.drain.idle", false)
    }
}

#[inline(always)]
fn take_picture_pending<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, pending: &mut bool) -> bool {
    let drain = decide_picture_pending(evaluation, pending);
    rdna::consume_decision!(P, evaluation, "image.picture.drain.consume", drain)
}

#[inline(always)]
fn decide_picture_capacity<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, count: u32, capacity: u32, header: &[u8],
) -> bool {
    if count > capacity || u32::from_le_bytes(header[8..12].try_into().unwrap()) != 0 {
        rdna::decide!(P, evaluation, "image.picture.capacity.overflow", true)
    } else {
        rdna::decide!(P, evaluation, "image.picture.capacity.complete", false)
    }
}

#[inline(always)]
fn take_picture_capacity<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, count: u32, capacity: u32, header: &[u8],
) -> bool {
    let overflow = decide_picture_capacity(evaluation, count, capacity, header);
    rdna::consume_decision!(P, evaluation, "image.picture.capacity.consume", overflow)
}

pub(crate) struct Ring {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    mapped: *mut u8,
    address: u64,
    capacity: u32,
    pending: bool,
    uses: Vec<ring::UseEntry>,
    overflow: bool,
}

// SAFETY: The replay recorder owns this persistent mapping and submits on one queue.
unsafe impl Send for Ring {}

impl Ring {
    pub fn new() -> Result<Self, String> {
        Self::with_capacity(CAPACITY)
    }

    fn with_capacity(capacity: usize) -> Result<Self, String> {
        assert!(capacity >= RECORDS_PER_JOB);
        let bytes = ring::HEADER_BYTES + capacity * ring::ENTRY_BYTES;
        let c = ctx();
        let (buffer, memory, mapped) = c.host_buffer(
            bytes as u64,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
        )?;
        let ring = Self {
            buffer,
            memory,
            mapped,
            address: c.buffer_address(buffer),
            capacity: capacity as u32,
            pending: false,
            uses: Vec::new(),
            overflow: false,
        };
        if ring.address == 0 {
            return Err("prt_picture_descriptor_ring_no_address".into());
        }
        Ok(ring)
    }

    pub fn job_limit(&self) -> usize {
        self.capacity as usize / RECORDS_PER_JOB
    }

    pub fn begin_batch(&mut self) -> Result<u64, &'static str> {
        self.take_picture_open(&mut Evaluation::<SealOff>::off())
    }

    pub(in crate::gpu::native_frame) fn begin_batch_observed(&mut self, visits: &mut Visits) -> Result<u64, &'static str> {
        use super::super::resolve::PICTURE_BEGIN_ROW;
        let Some(mut input) = visits.image_input(PICTURE_BEGIN_ROW, PICTURE_BEGIN_ROW.prerequisite) else {
            return self.begin_batch();
        };
        input.class = "ring_open";
        let mut batch = rdna::seal::WitnessBatch::default();
        let opened = self.take_picture_open(&mut Evaluation::<rdna::seal::On>::begin(&mut batch, || input));
        visits.push_image_batch(batch);
        if opened.is_ok() {
            visits.take_picture_writer();
        }
        opened
    }

    #[inline(always)]
    fn take_picture_open<P: EvaluationPolicy>(&mut self, evaluation: &mut Evaluation<'_, P>) -> Result<u64, &'static str> {
        let opened = self.decide_picture_open(evaluation);
        rdna::consume_decision!(P, evaluation, "image.picture.open.consume", opened)
    }

    #[inline(always)]
    fn decide_picture_open<P: EvaluationPolicy>(&mut self, evaluation: &mut Evaluation<'_, P>) -> Result<u64, &'static str> {
        if self.pending {
            return rdna::decide!(P, evaluation, "image.picture.open.pending",
                Err("prt_picture_descriptor_ring_fence_pending"));
        }
        // Vulkan Synchronization, Host Write Ordering Guarantees: "The first
        // synchronization scope includes execution of vkQueueSubmit". The
        // host writes the coherent header before submit and only after reuse is safe.
        let header = [0, self.capacity, 0, 0].map(u32::to_le_bytes);
        unsafe {
            std::ptr::copy_nonoverlapping(header.as_ptr().cast(), self.mapped, ring::HEADER_BYTES);
        }
        self.pending = true;
        rdna::decide!(P, evaluation, "image.picture.open.ready", Ok(self.address))
    }

    pub fn drain_after_fence(&mut self) {
        self.drain_fenced::<false>(None, 0)
    }

    pub(in crate::gpu::native_frame) fn drain_after_fence_observed(&mut self, visits: &mut Visits, fence: u64) {
        self.drain_fenced::<true>(Some(visits), fence)
    }

    #[inline]
    fn drain_fenced<const OBSERVE: bool>(&mut self, mut visits: Option<&mut Visits>, fence: u64) {
        let drain = match if OBSERVE { visits.as_deref_mut() } else { None } {
            Some(visits) => take_picture_pending(&mut visits.picture_drain_evaluation(DRAIN_PENDING_ROW, fence, false), &mut self.pending),
            None => take_picture_pending(&mut Evaluation::<SealOff>::off(), &mut self.pending),
        };
        if !drain {
            return;
        }
        // VkRecorder's ring barrier covers all shader writes, including this
        // buffer. The fence completes that dependency before the host reads it.
        let header = unsafe { std::slice::from_raw_parts(self.mapped, ring::HEADER_BYTES) };
        let count = u32::from_le_bytes(header[..4].try_into().unwrap());
        let len = ring::HEADER_BYTES + count.min(self.capacity) as usize * ring::ENTRY_BYTES;
        let bytes = unsafe { std::slice::from_raw_parts(self.mapped, len) };
        let writer = if OBSERVE {
            visits.as_deref_mut().and_then(Visits::take_picture_writer)
                .filter(|writer| writer.can_drain(self.address, fence))
        } else {
            None
        };
        let overflow = match (if OBSERVE { visits } else { None }, writer) {
            (Some(visits), Some(writer)) => self.drain_picture_writer(visits, writer, fence, count, bytes),
            (visits, _) => {
                self.uses.extend(ring::uses_from_bytes(bytes));
                match visits {
                    Some(visits) => take_picture_capacity(&mut visits.picture_drain_evaluation(DRAIN_CAPACITY_ROW, fence, true),
                        count, self.capacity, header),
                    None => take_picture_capacity(&mut Evaluation::<SealOff>::off(), count, self.capacity, header),
                }
            }
        };
        self.overflow |= overflow;
    }

    fn drain_picture_writer(&mut self, visits: &mut Visits, writer: PictureWriter, fence: u64, count: u32, bytes: &[u8]) -> bool {
        use rdna::seal::{On, WitnessBatch};
        let mut batch = WitnessBatch::default();
        let header = &bytes[..ring::HEADER_BYTES];
        let entries = ring::read_uses_with::<false>(bytes, &mut 0, |_, _| {}, |bytes, offset| {
            if ring::use_writer_identity(bytes, offset) != (writer.queue, writer.seq) {
                return ring::take_fenced_use(&mut Evaluation::<SealOff>::off(), bytes, offset);
            }
            let span = offset as u64..(offset + ring::ENTRY_BYTES) as u64;
            let mut evaluation = Evaluation::<On>::begin(&mut batch, || writer.input("readable_use", span, fence));
            ring::take_fenced_use(&mut evaluation, bytes, offset)
        }).0;
        self.uses.extend(entries);
        // Each producer invocation appends at most one picture USE, and an
        // append past capacity increments the count and sets the overflow
        // word. The count is bounded by the number of submitted jobs.
        let class = if count > self.capacity { "over_capacity" } else { "within_capacity" };
        let overflow = take_picture_capacity(
            &mut Evaluation::<On>::begin(&mut batch, || writer.input(class, 0..12, fence)),
            count, self.capacity, header,
        );
        visits.push_image_batch(batch);
        overflow
    }

    pub fn uses_after_fence(&self, cursor: &mut usize) -> (&[ring::UseEntry], bool) {
        let start = *cursor;
        *cursor = self.uses.len();
        (&self.uses[start..], self.overflow)
    }

    /// Status of the canonical picture drain. The caller must have a completed
    /// fence before using the drained entries as evidence.
    pub(in crate::gpu::native_frame) fn drain_status(&self) -> (bool, bool, usize) {
        (self.pending, self.overflow, self.uses.len())
    }

    pub fn clear_frame(&mut self) {
        debug_assert!(!self.pending);
        self.uses.clear();
        self.overflow = false;
    }
}

pub(in crate::gpu::native_frame) fn observe_fence_result<P: super::policy::Policy, F: crate::gpu::native_frame::issue::allwhy::writer_log::WriterFence>(
    rec: &mut super::super::issue::barrier::VkRecorder<P, F>,
    scope: &mut super::super::issue::allwhy::what_if::Scope,
    at: crate::gpu::native_frame::compute::At, _tainted: bool, waited: Result<(), &'static str>,
) {
    use super::super::issue::allwhy::what_if::{Outcome, wifimg as wi};
    scope.image_picture(at, wi::PICTURE_FENCE, 0, Outcome::Exact(waited.is_ok()), None, waited.err());
    if waited.is_err() {
        scope.native_image_picture(at, wi::fence::PICTURE_ENTRIES, 0, wi::fence::Predicate::Missing("successful_picture_fence"), None, None);
        return;
    }
    let Some(ring) = rec.picture_descriptors() else {
        return;
    };
    let (pending, overflow, _) = ring.drain_status();
    if pending {
        scope.native_image_picture(at, wi::fence::PICTURE_ENTRIES, 0,
            wi::fence::Predicate::Missing("completed_picture_drain"), None, None);
    } else if overflow {
        scope.native_image_picture(at, wi::fence::PICTURE_ENTRIES, 0,
            wi::fence::Predicate::Missing("picture_resolver_entries_beyond_capacity"), None, None);
    }
}

impl Drop for Ring {
    fn drop(&mut self) {
        let device = &ctx().device;
        unsafe {
            device.unmap_memory(self.memory);
            device.destroy_buffer(self.buffer, None);
            device.free_memory(self.memory, None);
        }
    }
}

#[cfg(test)]
pub(in crate::gpu::native_frame) mod tests {
    use super::*;
    use super::super::policy::Record;
    use crate::gpu::native_frame::{
        issue::{arena::Written, barrier::VkRecorder, seam::Recorder},
        resolve::{Job, record_picture_batches},
    };
    use rdna::translate::ring::{KIND_USE, USE_IMAGE};
    use std::sync::Arc;

    use crate::gpu::native_frame::{
        compute::{At, Verdict},
        images::{ImageAllWhyOnly, ImageDiagnostics, ImageDiagnosticsOn, NativeImages, NoDiag, WithPictures},
        issue::{
            allwhy::{Census, Collector, ReplayCensus, ReplayDiagnostics, what_if::{self, Policy as _, wifimg::fence as wf}},
            seam::ImageStore,
        },
        prtpics::policy::{Off, Policy as Pictures},
    };

    fn image_use(slot: u32) -> [u32; 8] {
        [9, USE_IMAGE, 4, 0, 2, KIND_USE, slot, 0]
    }

    #[derive(Debug, PartialEq, Eq)]
    struct ParityOutput {
        report: String,
        canonical_uses: Vec<ring::UseEntry>,
        holes: Vec<String>,
        picture_uses: Vec<ring::UseEntry>,
        recording_count: u64,
    }

    fn parity_cell<D: ReplayDiagnostics, P: Pictures>() -> ParityOutput {
        let mut images = NativeImages::<WithPictures<D::Images, P>>::with_diagnostics();
        let mut rec = VkRecorder::<P>::with_pictures(Vec::new(), Arc::new(Written::default())).unwrap();
        rec.submit_wait().unwrap();
        let seed = [2, 1, 1, 0].into_iter().chain(image_use(99)).flat_map(u32::to_le_bytes).collect::<Vec<_>>();
        rec.ring().seed(&seed);
        let mut totals = D::Totals::default();
        let mut frame = D::start(&totals, 0);
        let at = At { queue: 2, seq: 9, packet: 12, submit: 1 };
        let other = At { queue: 3, ..at };
        images.observe_image_frame(0);
        images.observe_image_command(at);
        assert_eq!(<WithPictures<D::Images, P> as ImageDiagnostics>::CENSUS, <D::Census as Census>::ENABLED);

        let started = rec.recording();
        if P::ENABLED {
            rec.reset_picture_descriptors();
            let ring = rec.picture_descriptors().expect("device supports picture resolver");
            *ring = Ring::with_capacity(RECORDS_PER_JOB).unwrap();
            let (address, buffer) = (ring.address, ring.buffer);
            let jobs: Vec<_> = (1..=3).map(|out| Job::table_entry(Vec::new(), out, 4)).collect();
            let limit = rec.picture_resolve_jobs().unwrap();
            images.note_prt_resolver_reads();
            record_picture_batches::<D::WhatIf>(&mut rec, limit, &jobs, 0, &mut images, |cb, chunk, stamp, ring, _| {
                assert_eq!(chunk.len(), 1);
                assert_eq!(ring, address);
                assert_eq!(stamp.recording, started + u64::from(chunk[0].out - 1));
                let mut entry = image_use(chunk[0].out);
                entry[4] = if chunk[0].out == 2 { other.queue } else { at.queue };
                let bytes = [1, RECORDS_PER_JOB as u32, 0, 0].into_iter().chain(entry).flat_map(u32::to_le_bytes).collect::<Vec<_>>();
                unsafe { ctx().device.cmd_update_buffer(cb, buffer, 0, &bytes) };
                Ok(true)
            }).unwrap();
        }
        assert_eq!(images.take_prt_reads().resolver, P::ENABLED);
        let waited = rec.submit_wait();
        waited.unwrap();
        if P::ENABLED && D::WhatIf::ENABLED {
            observe_fence_result(&mut rec, D::what_if(&mut frame), at, true, waited);
        }
        let mut picture_uses = Vec::new();
        if let Some(ring) = rec.picture_descriptors() {
            let (uses, overflow) = ring.uses_after_fence(&mut 0);
            assert!(!overflow);
            picture_uses.extend_from_slice(uses);
            assert_eq!(uses.iter().map(|u| (u.queue, u.seq, u.addr, u.extra)).collect::<Vec<_>>(),
                [(2, 9, 4, 1), (3, 9, 4, 2), (2, 9, 4, 3)]);

        }
        let (holes, canonical_uses) = rec.ring().after_fence();
        assert_eq!(canonical_uses[0].extra, 99);
        assert_eq!(holes[0].name, ring::RING_OVERFLOW);
        let command = crate::hle::libs::agc_cmd::op::DRAW_INDEX_AUTO;
        for (at, verdict, why) in [(at, Verdict::Done, None), (other, Verdict::Skip("fixture_skip"), Some("fixture_skip".into()))] {
            let collected = D::collecting(&mut frame);
            collected.start(at, command);
            collected.finish(at, command, verdict, why, false, false);
        }
        if D::WhatIf::ENABLED {
            let scope = D::what_if(&mut frame);
            images.finish_image_what_if(scope);
            scope.fence();
        }
        let report = D::finish(frame, &mut totals).unwrap();
        if D::WhatIf::ENABLED && P::ENABLED {
            for rule in [wf::PICTURE_JOBS, wf::PICTURE_BEGIN, wf::PICTURE_WAIT] {
                assert!(report.contains(rule.id), "missing {}", rule.id);
            }
        } else {
            // The run-all audit names every catalogue row it did not witness (`seal_gap`, `seal_row`); a recorded check does not appear.
            let lines: Vec<_> = report.lines().filter(|line| !line.starts_with("seal_") && line.contains(wf::PICTURE_BEGIN.id)).collect();
            assert!(lines.is_empty(), "{lines:#?}");
        }
        ParityOutput {
            report: report.split("# WHATIF v1").next().unwrap().to_owned(),
            canonical_uses,
            holes: holes.iter().map(ToString::to_string).collect(),
            picture_uses,
            recording_count: rec.recording() - started,
        }
    }

    #[test]
    fn wifimg_fence_picture_batches_keep_what_if_parity_in_all_four_policy_cells() {
        let _device = crate::mem::test_state::DEVICE.lock();
        if let Err(reason) = crate::gpu::vk::init() {
            eprintln!("picture batch parity requires Vulkan: {reason}");
            return;
        }
        let mut probe = VkRecorder::<Record>::with_pictures(Vec::new(), Arc::new(Written::default())).unwrap();
        probe.reset_picture_descriptors();
        if probe.picture_resolve_jobs().is_none() {
            eprintln!("the device does not offer picture descriptor output");
            return;
        }
        drop(probe);
        type NoCensus<W> = Collector<NoDiag, ImageAllWhyOnly, W>;
        type WithCensus<W> = Collector<ReplayCensus, ImageDiagnosticsOn, W>;
        assert_eq!(parity_cell::<NoCensus<what_if::Off>, Off>(), parity_cell::<NoCensus<what_if::On>, Off>());
        assert_eq!(parity_cell::<NoCensus<what_if::Off>, Record>(), parity_cell::<NoCensus<what_if::On>, Record>());
        assert_eq!(parity_cell::<WithCensus<what_if::Off>, Off>(), parity_cell::<WithCensus<what_if::On>, Off>());
        assert_eq!(parity_cell::<WithCensus<what_if::Off>, Record>(), parity_cell::<WithCensus<what_if::On>, Record>());
    }

    #[test]
    fn wifimg_fence_picture_begin_and_record_use_the_actual_first_error() {
        let _one = crate::mem::test_state::DEVICE.lock();
        if let Err(reason) = crate::gpu::vk::init() {
            eprintln!("picture batch policy requires Vulkan: {reason}");
            return;
        }
        let mut rec = VkRecorder::<Record>::with_pictures(Vec::new(), Arc::new(Written::default())).unwrap();
        rec.reset_picture_descriptors();
        if rec.picture_resolve_jobs().is_none() { return; }
        type Collect = Collector<NoDiag, ImageAllWhyOnly, what_if::On>;
        let mut images = NativeImages::<WithPictures<<Collect as ReplayDiagnostics>::Images, Record>>::with_diagnostics();
        images.picture_what_if_visits().unwrap().staging_fixture();
        let jobs = [Job::table_entry(Vec::new(), 1, 4)];
        let at = At { queue: 2, seq: 9, submit: 1, packet: 12 };
        let mut failed_scope = what_if::Scope::default();
        observe_fence_result(&mut rec, &mut failed_scope, at, false, Err("vk_wait_failed"));
        assert_eq!(failed_scope.picture_what_if_cursor, 0);
        assert!(record_picture_batches::<what_if::On>(&mut rec, 1, &[], 0, &mut images, |_, _, _, _, _| unreachable!()).is_ok());
        rec.begin_picture_resolve().unwrap();
        assert_eq!(record_picture_batches::<what_if::On>(&mut rec, 1, &jobs, 0, &mut images, |_, _, _, _, _| unreachable!()),
            Err("prt_picture_descriptor_ring_fence_pending"));
        rec.submit_wait().unwrap();
        assert_eq!(record_picture_batches::<what_if::On>(&mut rec, 1, &jobs, 0, &mut images, |_, _, _, _, _| Err("fixture_record_error")),
            Err("fixture_record_error"));
        rec.submit_wait().unwrap();
        assert!(record_picture_batches::<what_if::On>(&mut rec, 1, &jobs, 0, &mut images, |_, _, _, _, _| Ok(false)).is_ok());
        rec.submit_wait().unwrap();
        let visits = images.picture_what_if_visits().unwrap();
        let batches = visits.take_image_batches();
        let branches: Vec<_> = batches.iter().flat_map(rdna::seal::WitnessBatch::events)
            .filter(|(_, _, input)| input.class == "ring_open")
            .map(|(event, _, _)| event.branch()).collect();
        assert_eq!(branches, ["image.picture.open.pending", "image.picture.open.ready", "image.picture.open.ready"]);
        assert!(batches.iter().flat_map(rdna::seal::WitnessBatch::events)
            .all(|(_, _, input)| input.row.check != wf::PICTURE_RECORD.id));
    }

    #[test]
    fn tiny_picture_ring_recycles_after_each_fence_even_if_the_frame_ring_is_full() {
        let _one = crate::mem::test_state::DEVICE.lock();
        if let Err(e) = crate::gpu::vk::init() {
            eprintln!("PRT picture descriptor ring device unavailable: {e}");
            return;
        }
        let mut rec = VkRecorder::<Record>::with_pictures(Vec::new(), Arc::new(Written::default())).unwrap();
        assert!(rec.picture_resolve_jobs().is_none());
        if rec.ring().address() == 0 {
            rec.reset_picture_descriptors();
            assert!(rec.picture_resolve_jobs().is_none());
            return;
        }
        rec.submit_wait().unwrap();
        let full_frame_ring = [2, 1, 1, 0]
            .into_iter()
            .chain(image_use(99))
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>();
        rec.ring().seed(&full_frame_ring);

        let tiny = Ring::with_capacity(RECORDS_PER_JOB).unwrap();
        let address = tiny.address;
        let buffer = tiny.buffer;
        rec.set_test_picture_descriptors(tiny);
        let jobs = (1..=3)
            .map(|slot| Job::table_entry(Vec::new(), slot, 4))
            .collect::<Vec<_>>();
        let limit = rec.picture_resolve_jobs().unwrap();
        assert_eq!(limit, 1);
        let mut chunk_number = 0u32;
        let start = rec.recording();
        use crate::gpu::native_frame::issue::{allwhy::what_if::Off, seam::fakes::NoImages};
        record_picture_batches::<Off>(&mut rec, limit, &jobs, 0, &mut NoImages, |cb, chunk, stamp, ring, _| {
            assert_eq!(ring, address);
            assert_eq!(stamp.recording, start + u64::from(chunk_number));
            assert_eq!(chunk.len(), 1);
            chunk_number += 1;
            let mut words = vec![1, RECORDS_PER_JOB as u32, 0, 0];
            words.extend(image_use(chunk[0].out));
            let bytes = words
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect::<Vec<_>>();
            unsafe { ctx().device.cmd_update_buffer(cb, buffer, 0, &bytes) };
            Ok(true)
        })
        .unwrap();
        assert_eq!(rec.recording(), start + 2);
        rec.submit_wait().unwrap();
        let ring = rec.picture_descriptors().unwrap();
        let mut cursor = 0;
        let (uses, overflow) = ring.uses_after_fence(&mut cursor);
        assert!(!overflow);
        let slots = uses
            .iter()
            .filter(|u| u.code == USE_IMAGE)
            .map(|u| u.extra)
            .collect::<Vec<_>>();
        assert_eq!(slots, [1, 2, 3]);
        assert!(ring.uses_after_fence(&mut cursor).0.is_empty());
        let (holes, uses) = rec.ring().after_fence();
        assert_eq!(uses.len(), 1);
        assert_eq!(uses[0].extra, 99);
        assert_eq!(holes.iter().map(|hole| hole.name.as_str()).collect::<Vec<_>>(), [ring::RING_OVERFLOW]);
    }
}
