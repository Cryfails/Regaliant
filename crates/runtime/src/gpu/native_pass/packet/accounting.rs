//! Ownership and report cuts for packet-bank accounting.

use std::fmt::Write as _;
use std::sync::Arc;
use std::sync::atomic::{AtomicPtr, AtomicU64, AtomicUsize, Ordering::*};

use super::{PRODUCERS, Walk};

pub(super) struct Arms {
    current: AtomicPtr<Stats>,
    hazards: [AtomicPtr<Stats>; PRODUCERS],
    unindexed_pins: AtomicUsize,
    owners: parking_lot::Mutex<Vec<Arc<Stats>>>,
}

impl Arms {
    pub(super) fn new() -> Self {
        Self {
            current: AtomicPtr::default(),
            hazards: [const { AtomicPtr::new(std::ptr::null_mut()) }; PRODUCERS],
            unindexed_pins: AtomicUsize::new(0),
            owners: parking_lot::Mutex::new(Vec::new()),
        }
    }

    // The control thread publishes a new owner and drops records only after
    // scanning the producer hazards. Keep the control owner until all slot
    // references have drained, so a late slot release never frees the record.
    pub(super) fn arm(&self, epoch: u64, walk_reasons: bool) {
        let mut owners = self.owners.lock();
        let stats = Arc::new(Stats {
            epoch, walk_reasons: walk_reasons.then(Box::default), ..Stats::default()
        });
        let ptr = Arc::as_ptr(&stats).cast_mut();
        owners.push(stats);
        self.current.store(ptr, SeqCst);
        if self.unindexed_pins.load(SeqCst) != 0 { return; }
        owners.retain(|owner| {
            let old = Arc::as_ptr(owner).cast_mut();
            old == ptr || self.hazards.iter().any(|hazard| hazard.load(SeqCst) == old)
                || Arc::strong_count(owner) != 1
        });
    }

    // The caller holds this producer's claim, so only it writes this hazard.
    pub(super) fn pin(&self, producer: usize, epoch: u64) -> Option<Arc<Stats>> {
        let ptr = self.current.load(SeqCst);
        if ptr.is_null() { return None; }
        let hazard = &self.hazards[producer];
        hazard.store(ptr, SeqCst);
        let stats = (self.current.load(SeqCst) == ptr).then(|| unsafe {
            Arc::increment_strong_count(ptr);
            Arc::from_raw(ptr)
        });
        hazard.store(std::ptr::null_mut(), SeqCst);
        stats.filter(|stats| stats.epoch == epoch)
    }

    pub(super) fn is_current(&self, stats: &Stats) -> bool {
        std::ptr::eq(self.current.load(Acquire), stats)
    }

    // A failed bind may have no producer slot. Protect the pointer until the Arc owns it.
    pub(super) fn pin_failed_bind(&self, epoch: u64) -> Option<Arc<Stats>> {
        self.unindexed_pins.fetch_add(1, SeqCst);
        let ptr = self.current.load(SeqCst);
        let stats = (!ptr.is_null()).then(|| unsafe {
            // arm publishes the replacement before checking unindexed_pins for reclamation.
            Arc::increment_strong_count(ptr);
            Arc::from_raw(ptr)
        });
        self.unindexed_pins.fetch_sub(1, SeqCst);
        stats.filter(|stats| stats.epoch == epoch)
    }

    pub(super) fn control(&self) -> Option<Arc<Stats>> {
        let owners = self.owners.lock();
        let current = self.current.load(Acquire);
        owners.iter().find(|stats| std::ptr::eq(Arc::as_ptr(stats), current)).cloned()
    }
}

#[derive(Default)]
pub(super) struct Stats {
    pub(super) epoch: u64,
    pub(super) bind_failures: super::BindFailures,
    acquired: AtomicUsize,
    returned: AtomicUsize,
    live: AtomicUsize,
    peak: AtomicUsize,
    attempts: AtomicUsize,
    pub(super) refusals: AtomicUsize,
    frozen: AtomicUsize,
    largest: AtomicU64,
    detail: [AtomicU64; 5],
    walk_reasons: Option<Box<[AtomicU64; WalkReason::ALL.len()]>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum WalkReason {
    Matched, SubmissionCap, BackingChanged, PartialExtent, NotSubmitted,
    HashUnread, HashChanged, PacketLayout, MemberMissing, Overlap, ExecutionHash,
}

impl WalkReason {
    const ALL: [Self; 11] = [Self::Matched, Self::SubmissionCap, Self::BackingChanged, Self::PartialExtent,
        Self::NotSubmitted, Self::HashUnread, Self::HashChanged, Self::PacketLayout, Self::MemberMissing,
        Self::Overlap, Self::ExecutionHash];

    fn outcome(self) -> &'static str {
        match self {
            Self::Matched => "matched",
            Self::SubmissionCap | Self::BackingChanged | Self::PartialExtent | Self::NotSubmitted => "refused_before_hash",
            // Layout, member and overlap validation are part of matching the hashed span.
            _ => "unmatched_by_hash",
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Matched => "none",
            Self::SubmissionCap => "submission_entries_cap",
            Self::BackingChanged => "backing_unread_or_changed",
            Self::PartialExtent => "partial_extent",
            Self::NotSubmitted => "not_submitted",
            Self::HashUnread => "submission_hash_unread",
            Self::HashChanged => "submission_hash_changed",
            Self::PacketLayout => "packet_layout_invalid",
            Self::MemberMissing => "member_not_in_span",
            Self::Overlap => "overlapping_spans",
            Self::ExecutionHash => "execution_hash_unread_or_changed",
        }
    }
}

impl Stats {
    pub(super) fn note_walk_reason(&self, reason: WalkReason) {
        if let Some(counts) = &self.walk_reasons { counts[reason as usize].fetch_add(1, Release); }
    }

    pub(super) fn render_walk_reasons(&self, out: &mut String, label: &str, view: &str, sealed: &AtomicU64) {
        let Some(counts) = &self.walk_reasons else { return; };
        // An execution rehash invalidates a submission match once, even across workers and replays.
        let execution_hash = counts[WalkReason::ExecutionHash as usize].load(Acquire);
        let mut counts = counts.each_ref().map(|count| count.load(Acquire));
        counts[WalkReason::ExecutionHash as usize] = execution_hash;
        counts[WalkReason::Matched as usize] -= execution_hash;
        let mut matched = 0;
        let mut refused_before_hash = 0;
        let mut unmatched_by_hash = 0;
        for (reason, count) in WalkReason::ALL.into_iter().zip(counts) {
            let outcome = reason.outcome();
            match outcome {
                "matched" => matched += count,
                "refused_before_hash" => refused_before_hash += count,
                _ => unmatched_by_hash += count,
            }
            let reason = reason.name();
            let _ = writeln!(out, "NPASS PACKET_WALK_FINAL_REASON label={label} view={view} outcome={outcome} reason={reason} count={count}");
        }
        let sealed = sealed.load(Acquire);
        // A cutoff can catch a claim in flight before it publishes its submission decision.
        let pending = sealed - matched - unmatched_by_hash - refused_before_hash;
        if pending != 0 {
            refused_before_hash += pending;
            let _ = writeln!(out, "NPASS PACKET_WALK_FINAL_REASON label={label} view={view} outcome=refused_before_hash reason=submission_pending_at_report count={pending}");
        }
        let _ = writeln!(out, "NPASS PACKET_WALK_FINAL label={label} view={view} sealed={sealed} matched={matched} unmatched_by_hash={unmatched_by_hash} refused_before_hash={refused_before_hash}");
    }

    pub(super) fn acquire(&self) {
        let live = self.live.fetch_add(1, AcqRel) + 1;
        self.acquired.fetch_add(1, Relaxed);
        if live > self.peak.load(Relaxed) { self.peak.fetch_max(live, Relaxed); }
    }

    pub(super) fn give_back(&self, n: usize) {
        if n == 0 { return; }
        self.returned.fetch_add(n, Relaxed);
        self.live.fetch_sub(n, AcqRel);
    }

    pub(super) fn terminal(&self, attempted: usize) {
        if attempted > self.attempts.load(Relaxed) { self.attempts.fetch_max(attempted, Relaxed); }
    }

    pub(super) fn freeze(&self) {
        self.frozen.store(self.live.load(Acquire) + 1, Release);
    }

    pub(super) fn largest(&self, walk: &Walk, readable: u32, handed_over: u32) {
        // Completed handovers fit inside the bank. Only the first writer at
        // each successive maximum publishes. Older writers cannot mix fields.
        let rank = walk.attempted as u64;
        if rank <= self.largest.load(Relaxed) || self.largest.fetch_max(rank, AcqRel) >= rank { return; }
        for (cell, value) in self.detail.iter().zip([
            walk.caller_rva, walk.serial as u32, (walk.serial >> 32) as u32, readable, handed_over,
        ]) {
            cell.fetch_max((rank << 32) | u64::from(value), Release);
        }
    }

    pub(super) fn render(&self, out: &mut String, label: &str, view: &str, chunks: usize, bank_bytes: usize) {
        let chunks_peak_in_use = self.peak.load(Relaxed);
        let members_peak_per_walk = self.attempts.load(Relaxed);
        let pool_refusals = self.refusals.load(Relaxed);
        let frozen = self.frozen.load(Acquire);
        let chunks_not_returned = if frozen == 0 { self.live.load(Acquire) } else { frozen - 1 };
        let detail = self.detail.each_ref().map(|cell| cell.load(Acquire));
        let rank = detail[0] >> 32;
        let (attempted, detail) = if detail.iter().all(|word| word >> 32 == rank) { (rank, detail) } else { (0, [0; 5]) };
        let [caller, serial, serial_hi, readable, handed_over] = detail.map(|word| word as u32);
        let serial = u64::from(serial) | (u64::from(serial_hi) << 32);
        let _ = writeln!(out, "NPASS PACKET_POOL label={label} view={view} chunks_committed={chunks} chunks_peak_in_use={chunks_peak_in_use} members_peak_per_walk={members_peak_per_walk} pool_refusals={pool_refusals} chunks_not_returned={chunks_not_returned} bank_bytes={bank_bytes} largest_caller_rva={caller:#x} largest_serial={serial} largest_attempted={attempted} largest_readable={readable} largest_handed_over={handed_over}");
    }
}
