//! The seam to 7B's software clip-stamp registry (DRAFT-C2W-PASSBUFFER "Wave 4 notes", 7B feed contract;
//! TRACE-C2W-PUBLISH-ORDER.md). The whole Spot pass calls exactly these five functions, nothing else of 7B's, so the
//! 7B merge replaces these bodies and touches no caller.
//!
//! TODO(7B merge): the bodies are no-ops here because 7B's registry (`clip::stamp::sw`, rperf-7b d72a15d1) is not on
//! this branch. At the merge each body calls 7B's function of the same name: `publish_pass` and `publish_refused`
//! take 7B's `dp::Record` / `dp::RefusedSuffix` shapes (7B keys on `spot_pass(epoch, producer, bind_serial)` plus its
//! own stream read, not on the CP-built record, which is not complete at the guest submit), `retire_pass` maps the
//! refusal name to a `StampRefusal`, and `commit_pass` returns 7B's bool. Until then every pass stays uncommitted,
//! which 7B reads as `clip_stamp_pass_uncommitted`: a stub never credits a clip.
//!
//! The call discipline the caller keeps (and its tests check):
//! - `publish_pass` / `publish_refused` at the producer seal (before 7B's submit-time fold), keyed by the seal's
//!   `PassKey`. A pass still open at its DCB's submit publishes refused `spot_pass_unclosed`.
//! - `publish_lifecycle` at seal-store construct, grow and reset.
//! - `retire_pass(key, Some(name))` on any execution refusal of a published pass.
//! - `commit_pass(key)` only right after `publish_spot` returned Ok, on the same thread, before the next packet.
//! native: seam only. Not yet checked.
#![allow(dead_code)] // The producer seal and the 7B merge call these; the whole-pass close calls retire and commit.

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

/// A closed producer seal, whole. 7B may now consult it at its submit-time fold. Stub: nothing.
#[inline]
pub(in crate::gpu) fn publish_pass(key: PassKey) {
    #[cfg(test)]
    log::push(Call::PublishPass(key));
    let _ = key;
}

/// A seal that must not be used, by name (e.g. `spot_pass_unclosed`). Stub: nothing.
#[inline]
pub(in crate::gpu) fn publish_refused(key: PassKey, name: &'static str) {
    #[cfg(test)]
    log::push(Call::PublishRefused(key, name));
    let _ = (key, name);
}

/// A seal-store construct, grow or reset of the buffer `cb` (generation `generation`). Stub: nothing.
#[inline]
pub(in crate::gpu) fn publish_lifecycle(epoch: u64, cb: u64, generation: u64, what: Lifecycle) {
    #[cfg(test)]
    log::push(Call::Lifecycle(epoch, cb, generation, what));
    let _ = (epoch, cb, generation, what);
}

/// The pass did not execute natively: 7B drops it, with the refusal's name. Stub: nothing.
#[inline]
pub(in crate::gpu) fn retire_pass(key: PassKey, refusal: Option<&'static str>) {
    #[cfg(test)]
    log::push(Call::Retire(key, refusal));
    let _ = (key, refusal);
}

/// The pass's native depth image is published and the CP goes on: 7B may credit the clip. Returns whether 7B
/// committed it. Stub: false (uncommitted).
#[inline]
pub(in crate::gpu) fn commit_pass(key: PassKey) -> bool {
    #[cfg(test)]
    log::push(Call::Commit(key));
    let _ = key;
    false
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
}

#[cfg(test)]
pub(in crate::gpu) mod log {
    use super::Call;
    use std::cell::RefCell;

    thread_local! { static CALLS: RefCell<Vec<Call>> = const { RefCell::new(Vec::new()) }; }

    pub(super) fn push(call: Call) { CALLS.with_borrow_mut(|calls| calls.push(call)); }

    /// Takes the calls so far.
    pub(in crate::gpu) fn take() -> Vec<Call> { CALLS.with_borrow_mut(std::mem::take) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_seam_is_inert_and_logs_in_order() {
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
}
