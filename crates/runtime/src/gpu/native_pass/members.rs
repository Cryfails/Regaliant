use std::fmt::Write;
use std::num::NonZeroU64;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::span::Reject;

// Keep one slot per sampled ordinal. The epoch prevents a late receipt
// from affecting the window that reused that slot.
// Allow up to 32 sampled walk rows per flip in the longest window.
pub(super) const CAPACITY: usize = 32 * super::report::LONG_INTERVALS;
struct Row {
    status: AtomicU64,
    counts: AtomicU64,
    payload: AtomicU64,
}

static SAMPLES: OnceLock<Box<[Row]>> = OnceLock::new();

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
    SAMPLES.get_or_init(|| (0..CAPACITY).map(|_| Row {
        status: AtomicU64::new(0),
        counts: AtomicU64::new(0),
        payload: AtomicU64::new(0),
    }).collect());
}

#[derive(Clone, Copy)]
pub(super) struct Sample(NonZeroU64);

impl Sample {
    pub(super) fn start(epoch: u64, ordinal: u64) -> Option<Self> {
        let slot = SAMPLES.get()?.get(ordinal as usize)?;
        slot.status.fetch_update(Relaxed, Relaxed, |word| {
            (word >> 32 < epoch).then_some((epoch << 32) | Stage::PendingExit as u64)
        }).ok()?;
        let _ = slot.counts.fetch_update(Relaxed, Relaxed, |word| {
            (word >> 32 < epoch).then_some(epoch << 32)
        });
        NonZeroU64::new((epoch << 32) | ordinal).map(Self)
    }

    pub(super) fn ordinal(self) -> u32 {
        self.0.get() as u32
    }

    pub(super) fn mark(self, stage: Stage) {
        self.set(stage as usize);
    }

    pub(super) fn reject(self, reason: Reject) {
        self.set(REJECT_BASE + reason as usize);
    }

    pub(super) fn record_counts(self, issued: u64, matched: u64) {
        let word = self.0.get();
        let epoch = word >> 32;
        let slot = &SAMPLES.get().unwrap()[word as u32 as usize];
        let value = (matched.min(0xffff) << 16) | issued.min(0xffff);
        // Keep the best evidenced single invocation across replays.
        let _ = slot.counts.fetch_update(Relaxed, Relaxed, |prior| {
            (prior >> 32 == epoch && u64::from(prior as u32) < value)
                .then_some((epoch << 32) | value)
        });
    }

    pub(super) fn record_payload(self, first_word: u32) {
        let word = self.0.get();
        let epoch = word >> 32;
        let slot = &SAMPLES.get().unwrap()[word as u32 as usize];
        let _ = slot.payload.fetch_update(Relaxed, Relaxed, |prior| {
            (prior >> 32 < epoch).then_some((epoch << 32) | u64::from(first_word))
        });
    }

    fn set(self, status: usize) {
        let word = self.0.get();
        let epoch = word >> 32;
        let slot = &SAMPLES.get().unwrap()[word as u32 as usize];
        let _ = slot.status.fetch_update(Relaxed, Relaxed, |prior| {
            // Replays can finish out of order. Keep the furthest evidence.
            let previous = prior as u32;
            (prior >> 32 == epoch && previous != Stage::WithMembers as u32
                && (previous < status as u32 || status == Stage::WithMembers as usize))
                .then_some((epoch << 32) | status as u64)
        });
    }
}

pub(super) fn render(out: &mut String, label: &str, epoch: u64, sampled: u64) {
    let mut counts = [0_u64; FIELDS];
    let mut untracked = 0;
    let mut issued_total = 0;
    let mut matched_total = 0;
    let mut samples_out = String::new();
    let tracked = sampled.min(CAPACITY as u64) as usize;
    for i in 0..tracked {
        let row = SAMPLES.get().map(|samples| &samples[i]);
        let word = row.map_or(0, |row| row.status.load(Relaxed));
        if word >> 32 == epoch {
            counts[word as u32 as usize] += 1;
            let work = row.map_or(0, |row| row.counts.load(Relaxed));
            let (issued, matched) = if work >> 32 == epoch {
                (work & 0xffff, (work >> 16) & 0xffff)
            } else {
                (0, 0)
            };
            issued_total += issued;
            matched_total += matched;
            let payload = row.map_or(0, |row| row.payload.load(Relaxed));
            let raw = if payload >> 32 == epoch {
                format!("{:#x}", payload as u32)
            } else {
                "unavailable".to_owned()
            };
            let _ = writeln!(samples_out,
                "NPASS MEMBER_WALK label={label} ordinal={i} issued={issued} matched={matched} class2_payload_first={raw}");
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
    let _ = writeln!(out, " zero_sample_untracked={untracked} zero_sample_capacity={capacity} issued={issued_total} matched={matched_total}");
    out.push_str(&samples_out);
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
        committed.reject(Reject::WriterGap);
        committed.record_payload(0x17);
        committed.mark(Stage::WithMembers);
        committed.record_counts(5, 4);
        committed.record_counts(6, 0);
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
        assert!(row.contains("issued=5 matched=4"));
        assert!(row.contains("ordinal=1 issued=5 matched=4 class2_payload_first=0x17"));
    }
}
