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
