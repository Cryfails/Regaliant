//! Measure submission losses and in-flight work only for W and W2.
use std::sync::atomic::{AtomicU64, Ordering::{AcqRel, Acquire, Relaxed, Release}};

const CLOSED: u64 = 1 << 31;
const COUNT: u64 = CLOSED - 1;

// This accounting belongs to the diagnostic arm. It is independent of the
// packet reservation, so ordinary packet windows keep the trunk's pool size.
pub(super) static RRES: Submissions = Submissions::new();

pub(super) struct Submissions {
    losses: AtomicU64,
    active: AtomicU64,
}

#[derive(Clone, Copy, Default)]
pub(in crate::gpu::native_pass) struct SubmissionStatus {
    pub losses: u64,
    pub in_flight: u64,
}

impl Submissions {
    pub(super) const fn new() -> Self {
        Self { losses: AtomicU64::new(0), active: AtomicU64::new(0) }
    }

    pub(super) fn arm(&self, epoch: u64) {
        self.losses.store(epoch << 32, Relaxed);
        self.active.store(epoch << 32, Release);
    }

    pub(super) fn close(&self, epoch: u64) {
        let _ = self.active.fetch_update(AcqRel, Acquire, |value| {
            (value >> 32 == epoch).then_some(value | CLOSED)
        });
    }

    pub(super) fn measure<T>(&self, epoch: u64, get: impl FnOnce() -> Option<T>) -> Option<(Submission<'_>, T)> {
        self.active.fetch_update(AcqRel, Acquire, |value| {
            (value >> 32 == epoch && value & CLOSED == 0 && value & COUNT != COUNT).then(|| value + 1)
        }).ok()?;
        let submission = Submission { state: &self.active, epoch };
        let measurement = get();
        if measurement.is_none() {
            let _ = self.losses.fetch_update(Relaxed, Relaxed, |value| {
                (value >> 32 == epoch && (value as u32) < u32::MAX).then(|| value + 1)
            });
        }
        measurement.map(|measurement| (submission, measurement))
    }

    pub(super) fn status(&self, epoch: u64) -> SubmissionStatus {
        // After admission closes, acquiring a zero count observes all
        // losses published before the last submission left the epoch.
        let active = self.active.load(Acquire);
        let losses = self.losses.load(Acquire);
        SubmissionStatus {
            losses: if losses >> 32 == epoch { u64::from(losses as u32) } else { 0 },
            in_flight: if active >> 32 == epoch { active & COUNT } else { 0 },
        }
    }
}

pub(super) struct Submission<'a> {
    state: &'a AtomicU64,
    epoch: u64,
}

impl Drop for Submission<'_> {
    fn drop(&mut self) {
        let _ = self.state.fetch_update(AcqRel, Acquire, |value| {
            (value >> 32 == self.epoch).then(|| value - 1)
        });
    }
}
