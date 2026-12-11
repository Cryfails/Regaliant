//! The picture resolver uses its own bounded ring during flagged replay.
//! Shader diagnostics can fill the frame ring without displacing picture records.
use super::super::ring;
use crate::gpu::vk::ctx;
use ash::vk;
use rdna::seal::{Evaluation, EvaluationPolicy, Off as SealOff, RowKey};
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
        if self.pending {
            return Err("prt_picture_descriptor_ring_fence_pending");
        }
        // Vulkan Synchronization, Host Write Ordering Guarantees: "The first
        // synchronization scope includes execution of vkQueueSubmit". The
        // host writes the coherent header before submit and only after reuse is safe.
        let header = [0, self.capacity, 0, 0].map(u32::to_le_bytes);
        unsafe {
            std::ptr::copy_nonoverlapping(header.as_ptr().cast(), self.mapped, ring::HEADER_BYTES);
        }
        self.pending = true;
        Ok(self.address)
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
        self.uses.extend(ring::uses_from_bytes(bytes));
        let overflow = match if OBSERVE { visits } else { None } {
            Some(visits) => take_picture_capacity(&mut visits.picture_drain_evaluation(DRAIN_CAPACITY_ROW, fence, true), count, self.capacity, header),
            None => take_picture_capacity(&mut Evaluation::<SealOff>::off(), count, self.capacity, header),
        };
        self.overflow |= overflow;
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

    /// Observe the canonical parse after a successful fence. A separate cursor
    /// keeps the picture consumer and the final refusal ring independent.
    pub(in crate::gpu::native_frame) fn observe_fenced_entries(
        &self, at: crate::gpu::native_frame::compute::At, tainted: bool,
        scope: &mut super::super::issue::allwhy::what_if::Scope,
    ) {
        use super::super::issue::allwhy::what_if::wifimg::fence::{self as wf, Predicate};
        let (entries, overflow) = self.uses_after_fence(&mut scope.picture_what_if_cursor);
        for entry in entries {
            let observed = tainted && entry.queue == at.queue && u64::from(entry.seq) == at.seq;
            scope.native_image_ring(Some((entry.queue, entry.seq)), wf::PICTURE_ENTRIES, 0,
                Predicate::PictureEntry { code: entry.code, tainted: observed }, Some(u64::from(entry.code)), None);
        }
        if overflow {
            // Overflow is sticky across the frame's batches. The header no
            // longer proves which command lost entries after a later drain.
            scope.native_image_ring(None, wf::PICTURE_ENTRIES, 1,
                Predicate::PictureCapacity { overflow }, Some(u64::from(self.capacity)),
                Some("prt_picture_descriptor_ring_overflow"));
            scope.native_image_ring(None, wf::PICTURE_ENTRIES, 0,
                Predicate::Missing("picture_resolver_entries_beyond_capacity"), None, None);
        } else if !entries.is_empty() {
            scope.native_image_ring(None, wf::PICTURE_ENTRIES, 1,
                Predicate::PictureCapacity { overflow }, Some(u64::from(self.capacity)), None);
        }
    }

    pub fn clear_frame(&mut self) {
        debug_assert!(!self.pending);
        self.uses.clear();
        self.overflow = false;
    }
}

pub(in crate::gpu::native_frame) fn observe_fence_result<P: super::policy::Policy>(
    rec: &mut super::super::issue::barrier::VkRecorder<P>,
    scope: &mut super::super::issue::allwhy::what_if::Scope,
    at: crate::gpu::native_frame::compute::At, tainted: bool, waited: Result<(), &'static str>,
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
    let (pending, _, _) = ring.drain_status();
    if pending {
        scope.native_image_picture(at, wi::fence::PICTURE_ENTRIES, 0, wi::fence::Predicate::Missing("completed_picture_drain"), None, None);
    } else {
        ring.observe_fenced_entries(at, tainted, scope);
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
            record_picture_batches::<D::WhatIf>(&mut rec, limit, &jobs, 0, &mut images, |cb, chunk, stamp, ring| {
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
            if D::WhatIf::ENABLED {
                let scope = D::what_if(&mut frame);
                ring.observe_fenced_entries(at, true, scope);
                assert_eq!(scope.fence_part_outcomes(wf::PICTURE_ENTRIES, 0), [
                    wf::tainted(true, "picture_entry_equals_fenced_resolver_output"),
                    what_if::Outcome::Exact(true),
                    wf::tainted(true, "picture_entry_equals_fenced_resolver_output"),
                ]);
            }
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
            for rule in [wf::PICTURE_JOBS, wf::PICTURE_BEGIN, wf::PICTURE_RECORD, wf::PICTURE_WAIT, wf::PICTURE_ENTRIES] {
                assert!(report.contains(rule.id), "missing {}", rule.id);
            }
        } else {
            assert!(!report.contains(wf::PICTURE_BEGIN.id));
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
        use what_if::Outcome;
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
        let jobs = [Job::table_entry(Vec::new(), 1, 4)];
        let at = At { queue: 2, seq: 9, submit: 1, packet: 12 };
        let mut failed_scope = what_if::Scope::default();
        observe_fence_result(&mut rec, &mut failed_scope, at, false, Err("vk_wait_failed"));
        assert_eq!(failed_scope.picture_what_if_cursor, 0);
        assert!(record_picture_batches::<what_if::On>(&mut rec, 1, &[], 0, &mut images, |_, _, _, _| unreachable!()).is_ok());
        rec.begin_picture_resolve().unwrap();
        assert_eq!(record_picture_batches::<what_if::On>(&mut rec, 1, &jobs, 0, &mut images, |_, _, _, _| unreachable!()),
            Err("prt_picture_descriptor_ring_fence_pending"));
        rec.submit_wait().unwrap();
        assert_eq!(record_picture_batches::<what_if::On>(&mut rec, 1, &jobs, 0, &mut images, |_, _, _, _| Err("fixture_record_error")),
            Err("fixture_record_error"));
        rec.submit_wait().unwrap();
        assert!(record_picture_batches::<what_if::On>(&mut rec, 1, &jobs, 0, &mut images, |_, _, _, _| Ok(false)).is_ok());
        rec.submit_wait().unwrap();
        let visits = images.picture_what_if_visits().unwrap();
        assert_eq!(visits.fence_outcomes(wf::PICTURE_BEGIN), [
            Outcome::Exact(false), wf::assumed(true, "prior_picture_batch_has_fenced"), Outcome::Exact(true), Outcome::Exact(true),
        ]);
        assert_eq!(visits.fence_outcomes(wf::PICTURE_RECORD), [
            wf::assumed(true, "picture_batch_available_for_encoding"), Outcome::Unresolved("picture_vulkan_recording_unattempted"),
            Outcome::Exact(false), Outcome::Exact(true), Outcome::Exact(false),
        ]);
    }

    pub(in crate::gpu::native_frame) fn wifimg_fence_wait_and_overflow_witnesses(witnesses: &mut wf::Witnesses) {
        use crate::gpu::native_frame::{
            bindless::{self, Key, Purpose, Value},
            issue::arena::DeviceRuns,
            resolve::{Resolver, Src, encode},
        };
        use what_if::Outcome;
        let _device = crate::mem::test_state::DEVICE.lock();
        let _stream = bindless::one_stream();
        crate::gpu::vk::init().expect("picture wait and overflow witnesses require Vulkan");
        type Collect = Collector<NoDiag, ImageAllWhyOnly, what_if::On>;
        let mut images = NativeImages::<WithPictures<<Collect as ReplayDiagnostics>::Images, Record>>::with_diagnostics();
        let mut rec = VkRecorder::<Record>::with_pictures(Vec::new(), Arc::new(Written::default())).unwrap();
        rec.set_test_picture_descriptors(Ring::with_capacity(RECORDS_PER_JOB).unwrap());
        rec.submit_wait().unwrap();
        let descriptor = [0x7afe1, 0x25345, 0x31, 0x8f000004, 0x51, 0x67, 0x71, 0x89];
        bindless::table().unwrap().test_key(Key::tsharp(&descriptor, Purpose::SampledReadOnly), Value {
            index: 13, dim: 0, class: 0, binding: 1, layout_ok: 1,
        });
        let c = ctx();
        let bytes = 16 * (RECORDS_PER_JOB + 1);
        let (output, memory, mapped) = c.host_buffer(bytes as u64, vk::BufferUsageFlags::STORAGE_BUFFER).unwrap();
        let runs = DeviceRuns { version: 1, runs: Arc::new(Vec::new()) };
        let mut resolver = Resolver::new();
        let at = At { queue: 2, seq: 9, submit: 1, packet: 12 };
        let mut good = Job::image(descriptor.into_iter().map(Src::Known).collect(), 0, 1);
        good.block = (output, 0);
        let mut bad = Job::table_entry(vec![Src::Known(0); 9], 0, 0);
        bad.block = (output, 16);
        let canonical = rec.ring().address();
        let mut record = |cb, jobs: &[Job], stamp, ring| {
            resolver.record_pictures(cb, jobs, stamp, at.seq as u32, at.queue, canonical, &runs, ring)
        };
        record_picture_batches::<what_if::On>(&mut rec, 1, &[], 0, &mut images, |_, _, _, _| unreachable!()).unwrap();
        for (job, passes) in [(&good, true), (&bad, false)] {
            rec.begin_picture_resolve().unwrap();
            assert_eq!(record_picture_batches::<what_if::On>(&mut rec, 1, std::slice::from_ref(job), 0, &mut images,
                |_, _, _, _| unreachable!()), Err("prt_picture_descriptor_ring_fence_pending"));
            rec.submit_wait().unwrap();
            assert_eq!(encode(job, 0, 9, 2).is_ok(), passes);
            let real = record_picture_batches::<what_if::On>(&mut rec, 1, std::slice::from_ref(job), 0, &mut images,
                &mut record);
            assert_eq!(real.is_ok(), passes);
            rec.submit_wait().unwrap();
        }

        rec.picture_descriptors().unwrap().clear_frame();
        for failed in [false, true] {
            let before = rec.recording();
            let first_wait = images.picture_what_if_visits().unwrap().fence_records(wf::PICTURE_WAIT).len();
            if failed { rec.fail_next_picture_wait(); }
            let next = if failed { bad.clone() } else { good.clone() };
            let jobs = [good.clone(), next, good.clone()];
            let mut recorded = 0;
            let result = record_picture_batches::<what_if::On>(&mut rec, 1, &jobs, 0, &mut images, |cb, chunk, stamp, ring| {
                recorded += 1;
                record(cb, chunk, stamp, ring)
            });
            assert_eq!(rec.recording(), before + if failed { 1 } else { 2 });
            if failed {
                assert_eq!(result, Err("vk_wait_failed"));
                assert_eq!(recorded, 1);
                let visits = images.picture_what_if_visits().unwrap();
                let missing = Outcome::Unresolved("prior_picture_batch_fence_failed");
                let waits = visits.fence_records(wf::PICTURE_WAIT);
                let waits = &waits[first_wait..];
                assert!(waits.contains(&(0, Some(0), Outcome::Exact(false))));
                for (batch, layout_fits) in [(1, false), (2, true)] {
                    assert!(waits.contains(&(1, Some(batch), wf::assumed(layout_fits, "intermediate_picture_fence_completed"))));
                    for (rule, parts) in [(wf::PICTURE_BEGIN, &[0, 1][..]), (wf::PICTURE_RECORD, &[0, 1][..]),
                        (wf::PICTURE_WAIT, &[0][..]), (wf::PICTURE_ENTRIES, &[0, 1][..])]
                    {
                        let records = visits.fence_records(rule);
                        for &part in parts {
                            assert!(records.contains(&(part, Some(batch), missing)), "{} part {part} batch {batch}", rule.id);
                        }
                    }
                }
                assert!(visits.fence_records(wf::PICTURE_ENTRIES)
                    .contains(&(0, Some(0), Outcome::Unresolved("successful_intermediate_picture_fence"))));
                // No drain or read of this submission after a failed wait.
                assert_eq!(rec.picture_descriptors().unwrap().drain_status(), (true, false, 0));
            } else {
                assert_eq!(result, Ok(()));
                assert_eq!(recorded, 3);
                let waits = images.picture_what_if_visits().unwrap().fence_records(wf::PICTURE_WAIT);
                assert!(!waits[first_wait..].iter().any(|(_, _, outcome)| matches!(outcome, Outcome::Unresolved(_))));
                assert_eq!(rec.picture_descriptors().unwrap().drain_status(), (true, false, 2));
                rec.submit_wait().unwrap();
                assert_eq!(rec.picture_descriptors().unwrap().drain_status(), (false, false, 3));
            }
            // The test injection waited for the real GPU fence before reporting
            // its synthetic failure, so replacing the pending fixture is safe.
            rec.set_test_picture_descriptors(Ring::with_capacity(RECORDS_PER_JOB).unwrap());
        }
        let visits = images.picture_what_if_visits().unwrap();
        for rule in [wf::PICTURE_BEGIN, wf::PICTURE_RECORD, wf::PICTURE_WAIT] {
            witnesses.record(rule, visits);
        }
        assert!(visits.fence_outcomes(wf::PICTURE_ENTRIES).contains(&Outcome::Unresolved("successful_intermediate_picture_fence")));

        // Drive the actual resolver writer through the capacity boundary. The
        // fixture deliberately bypasses the normal conservative job budget.
        for overflow in [false, true] {
            let ring = rec.picture_descriptors().unwrap();
            ring.clear_frame();
            let count = RECORDS_PER_JOB + usize::from(overflow);
            unsafe { std::ptr::write_bytes(mapped, 0, bytes) };
            let jobs: Vec<_> = (0..count).map(|i| {
                let mut job = Job::image(descriptor.into_iter().map(Src::Known).collect(), 0, 1);
                job.block = (output, (i * 16) as u64);
                job
            }).collect();
            let canonical = rec.ring().address();
            record_picture_batches::<what_if::On>(&mut rec, count, &jobs, 0, &mut images, |cb, chunk, stamp, ring| {
                resolver.record_pictures(cb, chunk, stamp, at.seq as u32, at.queue, canonical, &runs, ring)
            }).unwrap();
            let waited = rec.submit_wait();
            assert_eq!(waited, Ok(()));
            let mut scope = what_if::Scope::default();
            observe_fence_result(&mut rec, &mut scope, at, true, waited);
            let ring = rec.picture_descriptors().unwrap();
            assert_eq!(ring.drain_status(), (false, overflow, RECORDS_PER_JOB));
            assert_eq!(ring.uses_after_fence(&mut 0).0.iter().map(|u| u.extra).collect::<Vec<_>>(), vec![13; RECORDS_PER_JOB]);
            let observed_lost = scope.fence_part_outcomes(wf::PICTURE_ENTRIES, 0).contains(&Outcome::Unresolved("picture_resolver_entries_beyond_capacity"));
            assert_eq!(observed_lost, overflow);
            assert_eq!(unsafe { mapped.add(16 * (count - 1)).cast::<u32>().read() }, 13);
            witnesses.record_scope(wf::PICTURE_ENTRIES, &scope);
        }
        unsafe {
            c.device.unmap_memory(memory);
            c.device.destroy_buffer(output, None);
            c.device.free_memory(memory, None);
        }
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
        record_picture_batches::<Off>(&mut rec, limit, &jobs, 0, &mut NoImages, |cb, chunk, stamp, ring| {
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
