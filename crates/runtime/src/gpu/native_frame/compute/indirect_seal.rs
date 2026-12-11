use super::{At, GuestRange, allwhy};
use allwhy::{WriterView, what_if::Scope, writer_log::ReadWriters};
use rdna::seal::{Evaluation, EvaluationPolicy, Input, Occurrence, On, Provenance, RowKey, Run};

pub(in crate::gpu::native_frame) const SNAPSHOT: RowKey<'static> = RowKey {
    family: "wifcomp", owner: "compute.rs::what_if_arguments", check: "dispatch.indirect.snapshot",
    part: "0", prerequisite: "tainted device-owned arguments",
};

fn decide_snapshot<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, attribution: ReadWriters, words: [u32; 3],
) -> Result<([u32; 3], Vec<rdna::seal::WriterInput>), &'static str> {
    match attribution.refusal {
        None => rdna::decide!(P, evaluation, "wifcomp.indirect.snapshot.known", Ok((words, attribution.known))),
        Some("writer_ambiguous") => rdna::decide!(P, evaluation, "wifcomp.indirect.snapshot.ambiguous", Err("writer_ambiguous")),
        Some(_) => rdna::decide!(P, evaluation, "wifcomp.indirect.snapshot.unrecorded", Err("writer_unrecorded")),
    }
}

fn consume_snapshot<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, attribution: ReadWriters, words: [u32; 3],
) -> Result<([u32; 3], Vec<rdna::seal::WriterInput>), &'static str> {
    let result = decide_snapshot(evaluation, attribution, words);
    rdna::consume_decision!(P, evaluation, "wifcomp.indirect.snapshot.use", result)
}

pub(in crate::gpu::native_frame) fn snapshot(
    scope: &mut Scope, at: At, range: GuestRange, epoch: u64, view: &WriterView, words: [u32; 3],
) -> Result<([u32; 3], Vec<rdna::seal::WriterInput>), &'static str> {
    let run = scope.native_seal_capture.map_or(Run::Fixture, |capture| Run::Replay { capture });
    let attribution = ReadWriters::query(view, &[range], run);
    scope.game_memory.add(Some(at), &attribution.game);
    let writer = if attribution.refusal.is_none() {
        attribution.known.first()
    } else {
        attribution.tainted.as_ref()
    };
    let Some((writer, read)) = writer.cloned().zip(view.prefix()) else {
        return consume_snapshot(&mut Evaluation::off(), attribution, words);
    };
    let class = attribution.refusal.unwrap_or("known");
    let mut evaluation = Evaluation::<On>::begin(&mut scope.sealed, || Input {
        row: SNAPSHOT, run, class, scenario: "snapshot",
        occurrence: Occurrence { command: at.cmd(), version: epoch, generation: at.submit },
        provenance: Provenance::OrderedWriter { writer, read: read.into() }, device_offer: 0, specialization: "indirect argument snapshot",
    });
    consume_snapshot(&mut evaluation, attribution, words)
}


#[cfg(test)]
#[test]
fn compute_table_probe_preserves_picture_layout_and_writer() {
    use super::super::{
        bindless,
        images::{ImageDiagnosticsOn, NativeImages, WithImageWhatIf, WithPictures},
        issue::{arena::{DeviceRuns, Written}, barrier::VkRecorder, seam::ImageStore},
        prtpics::policy::Record,
        resolve::{self, Job, Src},
    };
    use super::{CsGpu, VkGpu};
    use ash::vk;
    use std::sync::Arc;

    let _device = crate::mem::test_state::DEVICE.lock();
    let _stream = bindless::one_stream();
    crate::gpu::vk::init().expect("Vulkan for the grouped compute table probe");
    let c = crate::gpu::vk::ctx();
    let (buffer, memory, ptr) = c.host_buffer(512, vk::BufferUsageFlags::STORAGE_BUFFER).unwrap();
    unsafe { std::ptr::write_bytes(ptr, 0, 512) };
    let base = c.buffer_address(buffer);
    let mut rec = VkRecorder::<Record>::with_pictures(Vec::new(), Arc::new(Written::default())).unwrap();
    rec.reset_picture_descriptors();
    rec.submit_wait().unwrap();
    let ring = rec.ring().address();
    let runs = DeviceRuns { version: 1, runs: Arc::new(Vec::new()) };
    let mut gpu = VkGpu::new();
    let mut images = NativeImages::<WithPictures<WithImageWhatIf<ImageDiagnosticsOn>, Record>>::with_diagnostics();
    images.picture_what_if_visits().unwrap().staging_fixture();

    let mut job = Job::image([0; 8].into_iter().map(Src::Known).collect(), 0, 1);
    job.block = (buffer, 0);
    let mut later = job.clone();
    later.block = (buffer, 16);
    let mut final_writer = None;
    let mut output = 128;
    resolve::record_picture_batches::<On>(&mut rec, 1, &[job, later], 0, &mut images,
        |cb, jobs, stamp, pictures, evidence| {
            let (recorded, publication) = gpu.resolve_table_probe(cb, jobs, stamp, 9, 2, ring,
                &runs, true, Some(pictures), &[(0, base + output)], 0, evidence)?;
            assert!(recorded && publication.is_some());
            final_writer = Some((pictures, stamp.recording));
            output += 128;
            Ok(recorded)
        }).unwrap();
    let visits = images.picture_what_if_visits().unwrap();
    let writer = visits.take_picture_writer().unwrap();
    assert_eq!((writer.address, writer.recording), final_writer.unwrap());
    assert_eq!((writer.seq, writer.queue), (9, 2));
    let batches = visits.take_image_batches();
    let count = |class| batches.iter().flat_map(|batch| batch.events())
        .filter(|(_, _, input)| input.class == class).count();
    assert_eq!(count("native_record"), 2);
    assert_eq!(count("first_job_layout"), 1);
    assert_eq!(count("next_job_layout"), 1);

    rec.submit_wait().unwrap();
    unsafe {
        c.device.unmap_memory(memory);
        c.device.destroy_buffer(buffer, None);
        c.device.free_memory(memory, None);
    }
}
