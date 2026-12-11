use super::*;
use crate::gpu::native_frame::{
    issue::{arena::Written, barrier::VkRecorder, seam::Recorder}, prtpics::policy::Record,
};
use rdna::seal::WitnessBatch;
use std::sync::Arc;

pub(crate) fn drain_batch() -> WitnessBatch {
    let _device = crate::mem::test_state::DEVICE.lock();
    crate::gpu::vk::init().expect("Vulkan for picture drain");
    let mut rec = VkRecorder::<Record>::with_pictures(Vec::new(), Arc::new(Written::default())).unwrap();
    let ring = Ring::with_capacity(RECORDS_PER_JOB).unwrap();
    let (buffer, capacity) = (ring.buffer, ring.capacity);
    rec.set_test_picture_descriptors(ring);
    let mut visits = Visits::default();
    visits.staging_fixture();

    rec.submit_wait_with_image_seal(&mut visits).unwrap();
    assert_eq!(rec.picture_descriptors().unwrap().drain_status(), (false, false, 0));
    for (count, overflow) in [(0, 0u32), (capacity, 0), (capacity + 1, 0), (1, 19)] {
        let ring = rec.picture_descriptors().unwrap();
        ring.clear_frame();
        rec.begin_picture_resolve().unwrap();
        let mut bytes = vec![0; ring::HEADER_BYTES + capacity as usize * ring::ENTRY_BYTES];
        bytes[..4].copy_from_slice(&count.to_le_bytes());
        bytes[4..8].copy_from_slice(&capacity.to_le_bytes());
        bytes[8..12].copy_from_slice(&overflow.to_le_bytes());
        unsafe { ctx().device.cmd_update_buffer(rec.cmd(), buffer, 0, &bytes); }
        rec.submit_wait_with_image_seal(&mut visits).unwrap();
        assert_eq!(rec.picture_descriptors().unwrap().drain_status(), (false, count > capacity || overflow != 0, 0));
    }
    visits.take_sealed()
}

pub(crate) fn fenced_writer_batches() -> (Vec<WitnessBatch>, Vec<Input>) {
    use crate::gpu::native_frame::{
        bindless::{self, Key, Purpose, Value},
        images::{ImageDiagnosticsOn, NativeImages, WithImageWhatIf, WithPictures},
        issue::{arena::DeviceRuns, seam::ImageStore, allwhy::what_if::On},
        resolve::{Job, Resolver, Src, record_picture_batches},
    };
    let _device = crate::mem::test_state::DEVICE.lock();
    let _stream = bindless::one_stream();
    crate::gpu::vk::init().expect("Vulkan for the picture ring writer");
    let mut rec = VkRecorder::<Record>::with_pictures(Vec::new(), Arc::new(Written::default())).unwrap();
    let ring = Ring::with_capacity(RECORDS_PER_JOB).unwrap();
    let capacity = ring.capacity as usize;
    let address = ring.address;
    rec.set_test_picture_descriptors(ring);
    let mut images = NativeImages::<WithPictures<WithImageWhatIf<ImageDiagnosticsOn>, Record>>::with_diagnostics();
    images.picture_what_if_visits().unwrap().staging_fixture();
    let descriptor = [0x7afe1, 0x25345, 0x31, 0x8f000004, 0x51, 0x67, 0x71, 0x89];
    bindless::table().unwrap().test_key(Key::tsharp(&descriptor, Purpose::SampledReadOnly), Value {
        index: 13, dim: 0, class: 0, binding: 1, layout_ok: 1,
    });
    let c = ctx();
    let bytes = 16 * (capacity + 1);
    let (output, memory, mapped) = c.host_buffer(bytes as u64, vk::BufferUsageFlags::STORAGE_BUFFER).unwrap();
    let runs = DeviceRuns { version: 1, runs: Arc::new(Vec::new()) };
    let mut resolver = Resolver::new();
    let canonical = rec.ring().address();
    let mut expected = Vec::new();
    for (seq, count) in [(9, 1), (10, capacity + 1)] {
        let queue = 2;
        let previous = rec.recording();
        let fence = previous + 1;
        let writer = PictureWriter { run: Run::Fixture, queue, seq, address, recording: previous };
        let observed_slots = count.min(capacity);
        for i in 0..observed_slots {
            let offset = (ring::HEADER_BYTES + i * ring::ENTRY_BYTES) as u64;
            expected.push(writer.input("readable_use", offset..offset + ring::ENTRY_BYTES as u64, fence));
        }
        expected.push(writer.input(if count > capacity { "over_capacity" } else { "within_capacity" }, 0..12, fence));
        rec.picture_descriptors().unwrap().clear_frame();
        unsafe { std::ptr::write_bytes(mapped, 0, bytes) };
        let jobs: Vec<_> = (0..count).map(|i| {
            let mut job = Job::image(descriptor.into_iter().map(Src::Known).collect(), 0, 1);
            job.block = (output, (i * 16) as u64);
            job
        }).collect();
        // The normal conservative job budget prevents this case. The
        // fixture uses the real device writer to exercise the drain's
        // existing defensive behavior when an append is censored.
        record_picture_batches::<On>(&mut rec, count, &jobs, 0, &mut images, |cb, chunk, stamp, ring, evidence| {
            resolver.record_pictures_with(cb, chunk, stamp, seq, queue, canonical, &runs, ring, evidence)
        }).unwrap();
        let visits = images.picture_what_if_visits().unwrap();
        rec.submit_wait_with_image_seal(visits).unwrap();
        assert_eq!(rec.recording(), fence);
        let ring = rec.picture_descriptors().unwrap();
        assert_eq!(ring.drain_status(), (false, count > capacity, observed_slots));
        let (entries, _) = ring.uses_after_fence(&mut 0);
        assert!(entries.iter().all(|e| (e.seq, e.queue, e.code, e.extra) == (seq, queue, rdna::translate::ring::USE_IMAGE, 13)));
        assert_eq!(unsafe { mapped.add(16 * (count - 1)).cast::<u32>().read() }, 13);
    }
    unsafe {
        c.device.unmap_memory(memory);
        c.device.destroy_buffer(output, None);
        c.device.free_memory(memory, None);
    }
    let visits = images.picture_what_if_visits().unwrap();
    let mut batches = visits.take_image_batches();
    batches.push(visits.take_sealed());
    (batches, expected)
}
