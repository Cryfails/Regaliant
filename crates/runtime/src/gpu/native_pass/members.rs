use std::fmt::Write;
use std::num::NonZeroU64;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::span::Reject;

// Keep one slot per sampled ordinal. The epoch prevents a late receipt
// from affecting the window that reused that slot.
const CAPACITY: usize = 4096;
static SAMPLES: OnceLock<Box<[AtomicU64]>> = OnceLock::new();

#[derive(Clone, Copy)]
#[repr(usize)]
pub(super) enum Stage {
    PendingExit,
    EmptySpan,
    NoSubmission,
    NoExecution,
    PendingSettlement,
    NoPacketReceipt,
    NoIndexedPacket,
    ZeroRecord,
    ReceiptDrop,
    NoCommittedMember,
    WithMembers,
}

const ZERO_STAGES: [&str; Stage::WithMembers as usize] = [
    "pending_exit", "empty_span", "no_submission_receipt", "no_execution_receipt",
    "pending_settlement", "no_packet_receipt", "no_indexed_packet", "record_no_work",
    "receipt_drop", "no_committed_member",
];
const REJECT_BASE: usize = Stage::WithMembers as usize + 1;
const FIELDS: usize = REJECT_BASE + Reject::ALL.len();

pub(super) fn prepare() {
    SAMPLES.get_or_init(|| (0..CAPACITY).map(|_| AtomicU64::new(0)).collect());
}

#[derive(Clone, Copy)]
pub(super) struct Sample(NonZeroU64);

impl Sample {
    pub(super) fn start(epoch: u64, ordinal: u64) -> Option<Self> {
        let slot = SAMPLES.get()?.get(ordinal as usize)?;
        slot.fetch_update(Relaxed, Relaxed, |word| {
            (word >> 32 < epoch).then_some((epoch << 32) | Stage::PendingExit as u64)
        }).ok()?;
        NonZeroU64::new((epoch << 32) | ordinal).map(Self)
    }

    pub(super) fn mark(self, stage: Stage) {
        self.set(stage as usize);
    }

    pub(super) fn reject(self, reason: Reject) {
        self.set(REJECT_BASE + reason as usize);
    }

    fn set(self, status: usize) {
        let word = self.0.get();
        let epoch = word >> 32;
        let slot = &SAMPLES.get().unwrap()[word as u32 as usize];
        let _ = slot.fetch_update(Relaxed, Relaxed, |prior| {
            // Replays can finish out of order. Keep the furthest evidence.
            let previous = prior as u32;
            (prior >> 32 == epoch && previous != Stage::WithMembers as u32 && previous < status as u32)
                .then_some((epoch << 32) | status as u64)
        });
    }
}

pub(super) fn render(out: &mut String, label: &str, epoch: u64, sampled: u64) {
    let mut counts = [0_u64; FIELDS];
    let mut untracked = 0;
    let tracked = sampled.min(CAPACITY as u64) as usize;
    for i in 0..tracked {
        let word = SAMPLES.get().map_or(0, |samples| samples[i].load(Relaxed));
        if word >> 32 == epoch {
            counts[word as u32 as usize] += 1;
        } else {
            untracked += 1;
        }
    }
    let with_members = counts[Stage::WithMembers as usize];
    let capacity = sampled - tracked as u64;
    let _ = write!(out, "NPASS MEMBERS label={label} sampled={sampled} with_members={with_members}");
    for (i, name) in ZERO_STAGES.iter().enumerate() {
        let _ = write!(out, " zero_{name}={}", counts[i]);
    }
    for reason in Reject::ALL {
        let _ = write!(out, " zero_{}={}", reason.name(), counts[REJECT_BASE + reason as usize]);
    }
    let _ = writeln!(out, " zero_sample_untracked={untracked} zero_sample_capacity={capacity}");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reports_one_outcome_per_sample_through_replay_and_epoch_reuse() {
        prepare();
        let rejected = Sample::start(17, 0).unwrap();
        rejected.reject(Reject::LateFill);
        let committed = Sample::start(17, 1).unwrap();
        committed.mark(Stage::WithMembers);
        committed.mark(Stage::PendingSettlement);
        let replacement = Sample::start(18, 2).unwrap();
        replacement.mark(Stage::NoSubmission);
        assert!(Sample::start(17, 2).is_none());

        let mut row = String::new();
        render(&mut row, "L", 17, 3);
        assert!(row.starts_with("NPASS MEMBERS label=L sampled=3 with_members=1 "));
        assert!(row.contains("zero_late_fill_unwitnessed=1 "));
        assert!(row.contains("zero_pending_settlement=0 "));
        assert!(row.contains("zero_sample_untracked=1 "));
    }
}
