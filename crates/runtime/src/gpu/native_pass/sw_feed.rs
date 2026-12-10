//! The seam to 7B's software clip-stamp registry (DRAFT-C2W-PASSBUFFER "Wave 4 notes", 7B feed contract;
//! TRACE-C2W-PUBLISH-ORDER.md). The whole Spot pass calls exactly these five functions, nothing else of 7B's, so the
//! 7B merge replaces these bodies and touches no caller.
//!
//! Wired to 7B's registry (`clip::stamp::sw`). 7B's records are built by its own submit path from `spot_pass(epoch,
//! producer, bind_serial)` plus its stream read, and carry the accepted-entry identity (`dp::Accepted`: queue,
//! submission, entry) that this seam does not know. So the pass is found by its capture identity (`live_records`) and
//! 7B's calls are made with that record's `Accepted`:
//! - `publish_pass`, `publish_lifecycle`: nothing to hand over from here. The pass's finished record is handed over
//!   by `publish_record` at the bind (after `bind_credit`), and 7B's own stamp table already publishes the buffer
//!   lifecycle (`sw::publish_lifecycle` is private to `clip::stamp`).
//! - `publish_refused`, `retire_pass`: the pass's published record, if 7B has one, is withdrawn by the refusal.
//!   7B's builder refuses a pass its capture refused or left open by itself (`dp::Refusal::Unclosed`).
//! - `commit_pass`: 7B's commit of the found record; false when 7B has no record of the pass (never credited).
//!
//! The call discipline the caller keeps (and its tests check):
//! - `publish_record` right after the bind's credit; it is the entry `commit_pass` opens. A busy registry poisons the
//!   epoch's writes (7B's `publish`), which `publish_record` counts (`epoch_poisoned`).
//! - `publish_refused` for a pass still open at its DCB's submit (`spot_pass_unclosed`), keyed by the seal's `PassKey`,
//!   before 7B's submit-time fold.
//! - `publish_lifecycle` at seal-store construct, grow and reset.
//! - `commit_pass(key)` only right after `publish_spot` returned Ok, on the same thread, before the next packet. The
//!   credit's own commit and its `at` per draw wait for the recording batch's Submitted settle, after the key map's
//!   records are published (`issues`).
//! - Any refusal of the pass: `credit.withdraw(name)`, then `retire_pass(key, Some(name))`, and only then the entry is
//!   settled (`settle_record`, the credit's drop). `settle_record` alone removes the entry silently and 7B's readers
//!   would see `pass_uncommitted` instead of the name.
//! native: wired to 7B's SW registry. Not yet checked on a boot.
#![allow(dead_code)] // The producer seal and the whole-pass close call these.

use super::clip::stamp::{StampRefusal, sw};
use super::packet::depth_pass as dp;

/// The key a Spot pass is published under: `spot_pass(epoch, producer, bind_serial)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(in crate::gpu) struct PassKey {
    pub epoch: u64,
    pub producer: u64,
    pub bind_serial: u64,
}

/// A seal-store event (`publish_lifecycle`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) enum Lifecycle {
    Construct,
    Grow,
    Reset,
}

/// A closed producer seal, whole. 7B builds its record from the seal at its submit-time fold, so there is nothing to
/// hand over here.
#[inline]
pub(in crate::gpu) fn publish_pass(key: PassKey) {
    #[cfg(test)]
    log::push(Call::PublishPass(key));
    let _ = key;
}

/// A seal that must not be used, by name (e.g. `spot_pass_unclosed`). A record 7B already holds for it is withdrawn.
#[inline]
pub(in crate::gpu) fn publish_refused(key: PassKey, name: &'static str) {
    #[cfg(test)]
    log::push(Call::PublishRefused(key, name));
    if let Some(accepted) = accepted(key) { sw::retire_pass(accepted, Some(withdrawal(name))); }
}

/// A seal-store construct, grow or reset of the buffer `cb` (generation `generation`). 7B's stamp table publishes its
/// own buffer lifecycle, so nothing is handed over here.
#[inline]
pub(in crate::gpu) fn publish_lifecycle(epoch: u64, cb: u64, generation: u64, what: Lifecycle) {
    #[cfg(test)]
    log::push(Call::Lifecycle(epoch, cb, generation, what));
    let _ = (epoch, cb, generation, what);
}

/// The pass did not execute natively: 7B drops it. With a refusal the pass is withdrawn (`clip_stamp_pass_uncommitted`,
/// or `spot_pass_unclosed` for the producer's own name); without one it is settled.
#[inline]
pub(in crate::gpu) fn retire_pass(key: PassKey, refusal: Option<&'static str>) {
    #[cfg(test)]
    log::push(Call::Retire(key, refusal));
    if let Some(accepted) = accepted(key) { sw::retire_pass(accepted, refusal.map(withdrawal)); }
}

/// The pass's finished record, handed to 7B's registry at the bind (`sw::publish_pass`), so that the bind-time credit
/// (`sw::life::bind_credit`) has an entry the commit can open. The pass is open there: only `commit_pass` makes a credit
/// final. A refusal is 7B's own name (a duplicate or a full registry).
#[inline]
pub(in crate::gpu) fn publish_record(record: &std::sync::Arc<dp::Record>) -> Result<(), StampRefusal> {
    #[cfg(test)]
    log::push(Call::PublishRecord(record.accepted()));
    let published = sw::publish_pass(std::sync::Arc::clone(record));
    // 7B's `publish` poisons the epoch's writes (every later shader-write read of the epoch is unknown) when the
    // registry's lock is busy, and answers `writes_unknown` for that one case. Counted on this side: 7B's file is its own.
    count_poison(&published);
    published
}

/// How many `publish_record` calls found the registry busy and poisoned the epoch (armed only: the bind is the caller).
static EPOCH_POISONED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub(in crate::gpu) fn epoch_poisoned() -> u64 { EPOCH_POISONED.load(std::sync::atomic::Ordering::Relaxed) }

pub(in crate::gpu) fn reset_epoch_poisoned() { EPOCH_POISONED.store(0, std::sync::atomic::Ordering::Relaxed); }

/// The one answer of `publish_pass` that means a poisoned epoch (a busy registry lock).
fn poisons(published: &Result<(), StampRefusal>) -> bool { matches!(published, Err(StampRefusal::WritesUnknown)) }

/// Counts the answer of `publish_pass` that means a poisoned epoch.
fn count_poison(published: &Result<(), StampRefusal>) {
    if poisons(published) { EPOCH_POISONED.fetch_add(1, std::sync::atomic::Ordering::Relaxed); }
}

/// The pass owner is done with the record's pass (published and audited, or refused): its registry entry is removed, so
/// a refused pass never fills the registry. After a withdrawal the entry has already refused by name.
#[inline]
pub(in crate::gpu) fn settle_record(accepted: dp::Accepted) {
    #[cfg(test)]
    log::push(Call::Settle(accepted));
    sw::retire_pass(accepted, None);
}

/// The pass's native depth image is published and the CP goes on: 7B may credit the clip. Returns whether 7B
/// committed it: false when 7B holds no record of the pass.
#[inline]
pub(in crate::gpu) fn commit_pass(key: PassKey) -> bool {
    #[cfg(test)]
    log::push(Call::Commit(key));
    accepted(key).is_some_and(sw::commit_pass)
}

/// 7B's accepted-entry identity of the pass `key` names, from the record it published (matched on the capture's own
/// identity). None while 7B holds no record of it.
fn accepted(key: PassKey) -> Option<dp::Accepted> {
    sw::live_records(key.epoch).into_iter().find_map(|record| {
        let identity = record.capture().identity;
        (identity.producer == key.producer && identity.bind_serial == key.bind_serial).then(|| record.accepted())
    })
}

/// The name a withdrawn pass refuses by: the producer's own unclosed name, else not committed.
fn withdrawal(name: &'static str) -> StampRefusal {
    if name == StampRefusal::SpotPassUnclosed.name() { StampRefusal::SpotPassUnclosed } else { StampRefusal::PassUncommitted }
}

/// The calls a test saw, in order, on this thread.
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) enum Call {
    PublishPass(PassKey),
    PublishRefused(PassKey, &'static str),
    Lifecycle(u64, u64, u64, Lifecycle),
    Retire(PassKey, Option<&'static str>),
    Commit(PassKey),
    PublishRecord(dp::Accepted),
    Settle(dp::Accepted),
}

#[cfg(test)]
pub(in crate::gpu) mod log {
    use super::Call;
    use std::cell::RefCell;

    thread_local! { static CALLS: RefCell<Vec<Call>> = const { RefCell::new(Vec::new()) }; }

    pub(super) fn push(call: Call) { CALLS.with_borrow_mut(|calls| calls.push(call)); }

    /// Takes the calls so far.
    pub(in crate::gpu) fn take() -> Vec<Call> { CALLS.with_borrow_mut(std::mem::take) }

    /// The calls so far, left in place.
    pub(in crate::gpu) fn peek() -> Vec<Call> { CALLS.with_borrow(Clone::clone) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_seam_is_inert_and_logs_in_order() {
        let _body = crate::mem::test_state::MEM_BODY.lock();
        let key = PassKey { epoch: 1, producer: 2, bind_serial: 3 };
        let _ = log::take();
        publish_pass(key);
        publish_lifecycle(1, 0x1000, 7, Lifecycle::Grow);
        publish_refused(key, "spot_pass_unclosed");
        retire_pass(key, Some("pass_witness_mismatch"));
        assert!(!commit_pass(key));
        assert_eq!(log::take(), vec![
            Call::PublishPass(key), Call::Lifecycle(1, 0x1000, 7, Lifecycle::Grow),
            Call::PublishRefused(key, "spot_pass_unclosed"), Call::Retire(key, Some("pass_witness_mismatch")), Call::Commit(key),
        ]);
    }

    #[test]
    fn only_the_busy_registry_answer_of_the_publish_poisons_the_epoch() {
        assert!(poisons(&Err(StampRefusal::WritesUnknown)));
        assert!(!poisons(&Ok(())));
        for other in [StampRefusal::PassUncommitted, StampRefusal::SpotPassUnclosed] {
            assert!(!poisons(&Err(other)), "{other:?}");
        }
    }
}
