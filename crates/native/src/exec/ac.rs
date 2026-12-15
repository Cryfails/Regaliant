//! Optional two-queue executor. The device, guest completion semaphore and
//! ring partition stay fixed for the run. Only guest routing changes at a flip.
use super::{Exec, rec_worker_on, submit_thread_on, vkr};
use ash::vk;
use std::sync::{Once, OnceLock, atomic::{AtomicBool, Ordering::Relaxed}};

static AC_LABEL: AtomicBool = AtomicBool::new(false);

pub fn init_ac_label() {
    static INIT: Once = Once::new();
    INIT.call_once(|| AC_LABEL.store(std::env::var("DS_NATIVE_AC_LABEL").as_deref() == Ok("1"), Relaxed));
}

pub fn set_ac_label(on: bool) {
    init_ac_label();
    AC_LABEL.store(on, Relaxed);
}

pub fn ac_label() -> bool {
    AC_LABEL.load(Relaxed)
}

pub fn ac_label_enabled() -> bool {
    init_ac_label();
    ac_label()
}

pub fn ac_reserved() -> bool {
    static RESERVED: OnceLock<bool> = OnceLock::new();
    *RESERVED.get_or_init(|| {
        init_ac_label();
        // Do not combine this with the original independently configured lanes.
        (ac_label() || std::env::var("DS_NATIVE_AC_RESERVE").as_deref() == Ok("1"))
            && std::env::var("DS_NATIVE_LANES").as_deref() != Ok("1")
            && submit_thread_on() && rec_worker_on()
    })
}

pub(crate) fn family(families: &[vk::QueueFamilyProperties]) -> Option<u32> {
    families.iter().position(|f| f.queue_count >= 2
        && f.queue_flags.contains(vk::QueueFlags::COMPUTE)
        && !f.queue_flags.contains(vk::QueueFlags::GRAPHICS)).map(|i| i as u32)
}

// The submission thread must keep the GPU dependency even for an already
// signalled lane. Preserve the existing policy for every sparse bind.
pub(super) fn host_allowed(sat: bool, lanes: Option<[vk::Semaphore; 2]>, sem: vk::Semaphore) -> bool {
    sat && !lanes.is_some_and(|pair| pair.contains(&sem))
}

impl Exec {
    /// Called after the marks and before the first guest command or hold.
    pub fn prepare_ac(&mut self) -> Result<bool, String> {
        if !ac_reserved() || self.gpu.cqueue.is_none() || self.join.is_none() || self.wbg.is_none() || self.rec_failed {
            return Ok(false);
        }
        self.set_lane(1)?;
        self.set_lane(0)?;
        if !self.lanes_active() {
            return Ok(false);
        }
        // make_lane_marks recorded its clears on graphics after the initial
        // ring drain. Publish them before compute ever touches that map.
        self.flush_lane()?;
        self.add_wait(1, self.timeline, self.value);
        if let Some(j) = &mut self.join {
            j.ac_ready = true;
        }
        Ok(true)
    }

    pub fn ac_possible(&self) -> bool {
        self.join.as_ref().is_some_and(|j| j.ac_ready) && self.gprof.is_none() && !self.rec_failed && rec_worker_on()
    }

    /// An epoch edge only on a routing change. Both values have already
    /// been submitted. Never install a wait for a future submission.
    pub fn ac_boundary(&mut self, next: bool) -> Result<(), String> {
        self.set_lane(0)?;
        self.flush()?;
        if self.l1_value > 0 {
            self.add_wait(0, self.l1_timeline, self.l1_value);
        }
        if self.value > 0 {
            self.add_wait(1, self.timeline, self.value);
        }
        if let Some(j) = &mut self.join {
            j.ac_routing = next;
        }
        Ok(())
    }

    /// Seal a release without flushing the consuming lane or retiring
    /// anything. No recorded commands means the previous signal suffices.
    pub fn ac_release(&mut self) -> Result<u64, String> {
        self.flush_lane()?;
        Ok(self.lane_submitted(self.lane))
    }
}

/// Held-page service runs outside the executor, under the same queue
/// submission lock. Bracket only actual changes to the two held maps.
/// No wait on the CPU, and no reference to a yet-unsubmitted worker job.
pub(super) struct HoldBridge {
    pub(super) marks: vk::Buffer,
    queue: vk::Queue,
    sem: vk::Semaphore,
    value: u64,
}

impl HoldBridge {
    pub(super) fn new(ex: &Exec) -> Result<Option<Self>, String> {
        if !ac_reserved() || !ex.lanes_active() {
            return Ok(None);
        }
        let marks = ex.lane_marks(1).ok_or("compute held map missing")?.buffer;
        let queue = ex.gpu.cqueue.ok_or("compute queue missing")?;
        let mut ty = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
        let sem = vkr(unsafe { ex.gpu.device.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut ty), None) }, "held page timeline")?;
        Ok(Some(Self { marks, queue, sem, value: 0 }))
    }

    // Same lifetime as the service's pool and fences. The caller holds
    // queue_lock across all three calls. Each wait follows its signal.
    pub(super) fn submit(&mut self, d: &ash::Device, gfx: vk::Queue, cb: vk::CommandBuffer, fence: vk::Fence) -> Result<(), String> {
        let sem = [self.sem];
        let stages = [vk::PipelineStageFlags::ALL_COMMANDS];
        let before = [self.value + 1];
        let after = [self.value + 2];
        self.value += 2;
        let mut t = vk::TimelineSemaphoreSubmitInfo::default().signal_semaphore_values(&before);
        let signal = vk::SubmitInfo::default().signal_semaphores(&sem).push_next(&mut t);
        vkr(unsafe { d.queue_submit(self.queue, &[signal], vk::Fence::null()) }, "compute before hold")?;
        let mut t = vk::TimelineSemaphoreSubmitInfo::default().wait_semaphore_values(&before).signal_semaphore_values(&after);
        let cmds = [cb];
        let update = vk::SubmitInfo::default().command_buffers(&cmds).wait_semaphores(&sem)
            .wait_dst_stage_mask(&stages).signal_semaphores(&sem).push_next(&mut t);
        vkr(unsafe { d.queue_submit(gfx, &[update], vk::Fence::null()) }, "held page update")?;
        let mut t = vk::TimelineSemaphoreSubmitInfo::default().wait_semaphore_values(&after);
        let wait = vk::SubmitInfo::default().wait_semaphores(&sem).wait_dst_stage_mask(&stages).push_next(&mut t);
        vkr(unsafe { d.queue_submit(self.queue, &[wait], fence) }, "compute after hold")
    }
}

#[cfg(test)]
mod ac_label_cpu {
    use super::*;
    use ash::vk::Handle;

    #[test]
    fn require_compute_and_independent_join() {
        let queues = |queue_flags, queue_count| vk::QueueFamilyProperties { queue_flags, queue_count, ..Default::default() };
        let c = vk::QueueFlags::COMPUTE;
        let g = queues(c | vk::QueueFlags::GRAPHICS, 3);
        assert_eq!(family(&[g, queues(c, 1), queues(vk::QueueFlags::TRANSFER, 2)]), None);
        assert_eq!(family(&[g, queues(c, 1), queues(c, 2)]), Some(2));
    }

    #[test]
    fn joins_and_lane_edges_never_park_submitter() {
        let pair = [vk::Semaphore::from_raw(1), vk::Semaphore::from_raw(2)];
        for s in pair {
            assert!(!host_allowed(true, Some(pair), s));
            assert!(host_allowed(true, None, s));
        }
        let bind = vk::Semaphore::from_raw(3);
        assert!(host_allowed(true, Some(pair), bind));
        assert!(!host_allowed(false, Some(pair), bind));
    }

    #[test]
    fn split_word_wait_retains_newest_remote_writer() {
        let local = Some((0, 20));
        let remote = Some((1, 7));
        assert_eq!(Exec::label_dependency(0, local, remote, true), (7, false));
        assert_eq!(Exec::label_dependency(0, local, remote, false), (0, false));
        assert_eq!(Exec::label_dependency(0, remote, Some((1, 10)), true), (10, true));
    }
}
