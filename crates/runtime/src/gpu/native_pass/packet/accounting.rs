//! Ownership and report cuts for packet-bank accounting.

use std::fmt::Write as _;
use std::sync::Arc;
use std::sync::atomic::{AtomicPtr, AtomicU64, AtomicUsize, Ordering::*};

use super::{PRODUCERS, Walk};

pub(super) struct Arms {
    current: AtomicPtr<Stats>,
    hazards: [AtomicPtr<Stats>; PRODUCERS],
    owners: parking_lot::Mutex<Vec<Arc<Stats>>>,
}

impl Arms {
    pub(super) fn new() -> Self {
        Self {
            current: AtomicPtr::default(),
            hazards: [const { AtomicPtr::new(std::ptr::null_mut()) }; PRODUCERS],
            owners: parking_lot::Mutex::new(Vec::new()),
        }
    }

    // The control thread publishes a new owner and drops records only after
    // scanning the producer hazards. Keep the control owner until all slot
    // references have drained, so a late slot release never frees the record.
    pub(super) fn arm(&self, epoch: u64) {
        let mut owners = self.owners.lock();
        let stats = Arc::new(Stats { epoch, ..Stats::default() });
        let ptr = Arc::as_ptr(&stats).cast_mut();
        owners.push(stats);
        self.current.store(ptr, SeqCst);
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

    pub(super) fn control(&self) -> Option<Arc<Stats>> {
        let owners = self.owners.lock();
        let current = self.current.load(Acquire);
        owners.iter().find(|stats| std::ptr::eq(Arc::as_ptr(stats), current)).cloned()
    }
}

#[derive(Default)]
pub(super) struct Stats {
    pub(super) epoch: u64,
    acquired: AtomicUsize,
    returned: AtomicUsize,
    live: AtomicUsize,
    peak: AtomicUsize,
    attempts: AtomicUsize,
    pub(super) refusals: AtomicUsize,
    frozen: AtomicUsize,
    largest: AtomicU64,
    detail: [AtomicU64; 5],
}

impl Stats {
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
