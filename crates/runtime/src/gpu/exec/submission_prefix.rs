//! RRES.30: the completed prefix of a guest queue's submissions.
//! transitional: old-core source, removed with the old core.
//! Native equivalent: our own tracker keyed to Vulkan timeline values.
//! native: not yet checked.

use super::super::{Queue, fe2, homes, resident, tune, vk};
use super::{CP_WRITES, DEVICE_LOST, PENDING_ACTION_BATCHES, done_seq};
use std::fmt::Write;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};

const QUEUE_COUNT: usize = 8;
const RING_SIZE: usize = 64;
const OFF: u8 = 0;
const ARMING: u8 = 1;
const ARMED: u8 = 2;
static ARM_STATE: AtomicU8 = AtomicU8::new(OFF);
static TRACKED: [TrackedQueue; QUEUE_COUNT] = [const { TrackedQueue::new() }; QUEUE_COUNT];

pub(in crate::gpu) static C4_CENSUS: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];
pub(in crate::gpu) const C4_FAULT_CLEAR: usize = 0;
pub(in crate::gpu) const C4_SPLIT_SETTLED: usize = 1;
pub(in crate::gpu) const C4_PREDECOMMIT: usize = 2;
pub(in crate::gpu) const C4_WRITER_TIMEOUT: usize = 3;
pub(in crate::gpu) const C4_BULK_RELEASE: usize = 4;
pub(in crate::gpu) const C4_SHUTDOWN_RELEASE: usize = 5;
pub(in crate::gpu) const C4_FALLBACK_FILTERED: usize = 6;
pub(in crate::gpu) const C4_FALLBACK_HANDOFF: usize = 7;
pub(in crate::gpu) const C4_IMPORT_NONCOHERENT: usize = 8;
pub(in crate::gpu) const C4_IMPORT_TOTAL: usize = 9;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
enum Refusal {
    None,
    Unarmed,
    DeviceLost,
    MissedRewind,
    HomesOn,
    C4On,
    LazyMirrorOn,
    CpWrites,
    DeferOn,
    NoQuietPoint,
    CpAbandoned,
}

impl Refusal {
    const NAMES: [&str; Refusal::CpAbandoned as usize + 1] = [
        "none", "unarmed", "device_lost", "missed_rewind", "homes_on", "c4_on",
        "lazy_mirror_on", "cp_writes", "defer_on", "no_quiet_point", "cp_abandoned",
    ];
}

struct QuietRecord {
    index: AtomicU64,
    watermark: AtomicU64,
}

impl QuietRecord {
    const fn new() -> Self {
        Self { index: AtomicU64::new(0), watermark: AtomicU64::new(0) }
    }

    fn publish(&self, index: u64, watermark: u64) {
        // Invalidate before replacing the watermark. An acquire that sees the
        // replacement must also see the invalidation on the second index read.
        self.index.store(0, Ordering::Relaxed);
        self.watermark.store(watermark, Ordering::Release);
        self.index.store(index, Ordering::Release);
    }
}

struct TrackedQueue {
    queue: OnceLock<&'static Queue>,
    ring: [QuietRecord; RING_SIZE],
    arm_index: AtomicU64,
    proven: AtomicU64,
    sealed_quiet: AtomicU64,
    sealed_pending: AtomicU64,
    missed_rewind: AtomicBool,
    refused: AtomicU8,
}

impl TrackedQueue {
    const fn new() -> Self {
        Self {
            queue: OnceLock::new(),
            ring: [const { QuietRecord::new() }; RING_SIZE],
            arm_index: AtomicU64::new(0),
            proven: AtomicU64::new(0),
            sealed_quiet: AtomicU64::new(0),
            sealed_pending: AtomicU64::new(0),
            missed_rewind: AtomicBool::new(false),
            refused: AtomicU8::new(Refusal::Unarmed as u8),
        }
    }

    // The queue's CP worker is the only writer of its records and seal counts.
    fn seal(&self, index: u64, quiet: Option<u64>) {
        if let Some(watermark) = quiet {
            let count = self.sealed_quiet.load(Ordering::Relaxed);
            self.ring[(count % RING_SIZE as u64) as usize].publish(index, watermark);
            self.sealed_quiet.store(count.wrapping_add(1), Ordering::Relaxed);
        } else {
            let count = self.sealed_pending.load(Ordering::Relaxed);
            self.sealed_pending.store(count.wrapping_add(1), Ordering::Relaxed);
        }
    }

    fn resolve(
        &self, arm_index: Option<u64>, cp_done: u64, done: u64,
        device_lost: bool, obligation: Refusal,
    ) -> u64 {
        let result = candidate(&self.ring, done, device_lost, obligation, arm_index, cp_done);
        let refusal = result.err().unwrap_or(Refusal::None);
        if self.refused.load(Ordering::Relaxed) != refusal as u8 {
            self.refused.store(refusal as u8, Ordering::Relaxed);
        }
        if refusal == Refusal::Unarmed {
            return 0;
        }
        let proven = self.proven.load(Ordering::Acquire);
        match result {
            Ok(index) if index > proven => index.max(self.proven.fetch_max(index, Ordering::AcqRel)),
            _ => proven,
        }
    }
}

// A later quiet point covers the previous pending submissions of this queue.
// Bound the scan by the observed CP exit count before inspecting the guards.
fn candidate(
    ring: &[QuietRecord; RING_SIZE], done: u64, device_lost: bool,
    obligation: Refusal, arm_index: Option<u64>, cp_done: u64,
) -> Result<u64, Refusal> {
    let arm_index = arm_index.ok_or(Refusal::Unarmed)?;
    if device_lost {
        return Err(Refusal::DeviceLost);
    }
    if obligation != Refusal::None {
        return Err(obligation);
    }
    let mut newest = arm_index;
    for record in ring {
        let index = record.index.load(Ordering::Acquire);
        if index > newest && index <= cp_done
            && record.watermark.load(Ordering::Acquire) <= done
            && record.index.load(Ordering::Acquire) == index
        {
            newest = index;
        }
    }
    (newest > arm_index).then_some(newest).ok_or(Refusal::NoQuietPoint)
}

// Called under the guest queue table lock, before the queue can accept work.
// Queues are never removed, so a queue past the fixed table stays untracked.
pub(in crate::gpu) fn register(position: usize, queue: &'static Queue) {
    if let Some(slot) = TRACKED.get(position) {
        assert!(slot.queue.set(queue).is_ok());
    }
}

fn tracked(queue: u32) -> Option<(&'static TrackedQueue, &'static Queue)> {
    TRACKED.iter().find_map(|slot| {
        let q = *slot.queue.get()?;
        (q.id == queue).then_some((slot, q))
    })
}

pub(in crate::gpu) fn seal(queue: u32, index: u64, quiet: Option<u64>) {
    if let Some((slot, _)) = tracked(queue) {
        slot.seal(index, quiet);
    }
}

pub(in crate::gpu) fn missed_rewind(queue: u32) {
    if let Some((slot, _)) = tracked(queue) {
        slot.missed_rewind.store(true, Ordering::Release);
    }
}

pub(in crate::gpu) fn arm() {
    if ARM_STATE.compare_exchange(OFF, ARMING, Ordering::AcqRel, Ordering::Acquire).is_err() {
        return;
    }
    // A queue registered after its slot is sampled starts at submission zero.
    for slot in &TRACKED {
        if let Some(q) = slot.queue.get() {
            slot.arm_index.store(q.submitted.load(Ordering::SeqCst), Ordering::Relaxed);
        }
    }
    ARM_STATE.store(ARMED, Ordering::Release);
}

fn obligation(slot: &TrackedQueue, done: u64) -> Refusal {
    if slot.missed_rewind.load(Ordering::Acquire) {
        Refusal::MissedRewind
    } else if crate::gpu::cp::CP_ABANDONED.load(Ordering::Acquire) != 0 {
        // A command buffer the CP stopped reading: its rest never ran, so no prefix is proven past it.
        Refusal::CpAbandoned
    } else if tune::homes() || homes::CREATED.load(Ordering::Acquire) != 0 {
        // Turning homes off can leave a write-back owed after the home is removed.
        Refusal::HomesOn
    } else if fe2::on() && fe2::c4_on() {
        Refusal::C4On
    } else if resident::lazy_writebacks() {
        Refusal::LazyMirrorOn
    } else if PENDING_ACTION_BATCHES.load(Ordering::Acquire) != 0
        || CP_WRITES.latest_seq.load(Ordering::Acquire) > done
    {
        Refusal::CpWrites
    } else if vk::defer::prefix_blocked() {
        Refusal::DeferOn
    } else {
        Refusal::None
    }
}

pub(in crate::gpu) fn complete_through(queue: u32) -> u64 {
    if ARM_STATE.load(Ordering::Acquire) != ARMED {
        return 0;
    }
    let Some((slot, q)) = tracked(queue) else { return 0 };
    // Limit the scan to exits published before the completion, loss and obligation reads.
    let cp_done = q.done.load(Ordering::Acquire);
    let done = done_seq();
    let lost = DEVICE_LOST.load(Ordering::Acquire);
    let refusal = if lost { Refusal::None } else { obligation(slot, done) };
    slot.resolve(Some(slot.arm_index.load(Ordering::Relaxed)), cp_done, done, lost, refusal)
}

pub(in crate::gpu) fn render_rows(out: &mut String) {
    if ARM_STATE.load(Ordering::Acquire) != ARMED {
        return;
    }
    for slot in &TRACKED {
        let Some(q) = slot.queue.get() else { continue };
        let complete = complete_through(q.id);
        let done = q.done.load(Ordering::Acquire);
        let submitted = q.submitted.load(Ordering::Acquire);
        let lag = done - complete;
        let quiet = slot.sealed_quiet.load(Ordering::Relaxed);
        let pending = slot.sealed_pending.load(Ordering::Relaxed);
        let refused = Refusal::NAMES[slot.refused.load(Ordering::Relaxed) as usize];
        let _ = writeln!(out, "NPASS RRES_PREFIX queue={} armed=1 submitted={submitted} done={done} complete={complete} lag={lag} sealed_quiet={quiet} sealed_pending={pending} refused={refused}", q.id);
    }
    render_c4_census(out);
}

fn render_c4_census(out: &mut String) {
    let _ = writeln!(
        out,
        concat!(
            "NPASS RRES_C4_CENSUS fault_clear={} split_settled={} predecommit={}",
            " writer_timeout={} bulk_release={} shutdown_release={}",
            " fallback_filtered={} fallback_handoff={} import_noncoherent={} import_total={}",
        ),
        C4_CENSUS[C4_FAULT_CLEAR].load(Ordering::Relaxed),
        C4_CENSUS[C4_SPLIT_SETTLED].load(Ordering::Relaxed),
        C4_CENSUS[C4_PREDECOMMIT].load(Ordering::Relaxed),
        C4_CENSUS[C4_WRITER_TIMEOUT].load(Ordering::Relaxed),
        C4_CENSUS[C4_BULK_RELEASE].load(Ordering::Relaxed),
        C4_CENSUS[C4_SHUTDOWN_RELEASE].load(Ordering::Relaxed),
        C4_CENSUS[C4_FALLBACK_FILTERED].load(Ordering::Relaxed),
        C4_CENSUS[C4_FALLBACK_HANDOFF].load(Ordering::Relaxed),
        C4_CENSUS[C4_IMPORT_NONCOHERENT].load(Ordering::Relaxed),
        C4_CENSUS[C4_IMPORT_TOTAL].load(Ordering::Relaxed),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn clear(q: &TrackedQueue, cp_done: u64, done: u64) -> u64 {
        q.resolve(Some(0), cp_done, done, false, Refusal::None)
    }

    #[test]
    fn c4_census_row_order_and_off_gate() {
        let mut out = String::new();
        render_rows(&mut out);
        assert!(out.is_empty());

        render_c4_census(&mut out);
        let row = out.strip_prefix("NPASS RRES_C4_CENSUS ").unwrap().strip_suffix('\n').unwrap();
        let names: Vec<_> = row.split(' ').map(|field| {
            let (name, value) = field.split_once('=').unwrap();
            assert!(value.parse::<u64>().is_ok());
            name
        }).collect();
        assert_eq!(names, [
            "fault_clear", "split_settled", "predecommit", "writer_timeout",
            "bulk_release", "shutdown_release", "fallback_filtered",
            "fallback_handoff", "import_noncoherent", "import_total",
        ]);
    }

    #[test]
    fn pending_then_quiet() {
        let q = TrackedQueue::new();
        q.seal(1, None);
        assert_eq!(clear(&q, 1, 10), 0);
        q.seal(2, Some(11));
        assert_eq!(clear(&q, 2, 10), 0);
        assert_eq!(clear(&q, 1, 11), 0);
        assert_eq!(clear(&q, 2, 11), 2);
        assert_eq!(q.sealed_pending.load(Ordering::Relaxed), 1);
        assert_eq!(q.sealed_quiet.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn older_quiet_point_can_complete_first() {
        let q = TrackedQueue::new();
        q.seal(5, Some(10));
        q.seal(7, Some(12));
        assert_eq!(clear(&q, 7, 11), 5);
        assert_eq!(clear(&q, 7, 12), 7);
    }

    #[test]
    fn loss_and_obligations_keep_the_proven_prefix() {
        let q = TrackedQueue::new();
        q.seal(1, Some(4));
        assert_eq!(clear(&q, 1, 4), 1);
        q.seal(2, Some(6));
        assert_eq!(q.resolve(Some(0), 2, 6, true, Refusal::None), 1);
        assert_eq!(q.refused.load(Ordering::Relaxed), Refusal::DeviceLost as u8);
        for why in [Refusal::HomesOn, Refusal::C4On, Refusal::LazyMirrorOn,
                    Refusal::CpWrites, Refusal::DeferOn, Refusal::MissedRewind] {
            assert_eq!(q.resolve(Some(0), 2, 6, false, why), 1);
            assert_eq!(q.refused.load(Ordering::Relaxed), why as u8);
        }
        assert_eq!(clear(&q, 2, 6), 2);
    }

    #[test]
    fn tracking_off_and_arm_boundary() {
        let q = TrackedQueue::new();
        q.seal(1, Some(0));
        q.seal(2, Some(1));
        assert_eq!(q.sealed_quiet.load(Ordering::Relaxed), 2);
        assert_eq!(q.resolve(None, 2, 1, false, Refusal::None), 0);
        assert_eq!(q.resolve(Some(2), 2, 1, false, Refusal::None), 0);
        q.seal(3, Some(1));
        assert_eq!(q.resolve(Some(2), 3, 1, false, Refusal::None), 3);
    }

    #[test]
    fn proven_is_monotonic() {
        let q = TrackedQueue::new();
        q.seal(1, Some(5));
        q.seal(2, Some(7));
        assert_eq!(clear(&q, 2, 7), 2);
        assert_eq!(clear(&q, 2, 5), 2);
    }

    #[test]
    fn wrapped_ring_can_drop_an_old_candidate() {
        let q = TrackedQueue::new();
        q.seal(1, Some(1));
        let last = RING_SIZE as u64 * 2 + 1;
        for index in (3..=last).step_by(2) {
            q.seal(index - 1, None);
            q.seal(index, Some(index));
        }
        assert_eq!(clear(&q, last, 1), 0);
        assert_eq!(clear(&q, last, 3), 3);
        assert_eq!(clear(&q, last, last), last);
    }
}
