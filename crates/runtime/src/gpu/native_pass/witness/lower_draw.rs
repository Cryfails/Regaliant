//! Lower graphics state, scoped to the sampled recording path.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

static EPOCH: AtomicU64 = AtomicU64::new(0);

#[inline(always)]
pub(in crate::gpu) fn epoch() -> u64 {
    EPOCH.load(Relaxed)
}

pub(in crate::gpu) fn arm(epoch: u64) {
    EPOCH.store(epoch, Relaxed);
}

// A full draw can establish the state used by the first sampled packet in
// this invocation. Draws in unrelated command buffers do not seed receipts.
pub(in crate::gpu) fn seed_entry(epoch: u64) -> bool {
    epoch != 0 && super::span::with_pricing_origin(|origin| origin.evidence.as_ref()
        .map(|execution| execution.lower_epoch == epoch)).unwrap_or(false)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub(in crate::gpu) enum Path {
    FullBind,
    FullUnchanged,
    Delta,
    RepeatCpu,
    RepeatCard,
    Append,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) struct Stamp {
    pub(in crate::gpu) epoch: u64,
    pub(in crate::gpu) path: Path,
    pub(in crate::gpu) position: PositionStatus,
}

impl Stamp {
    pub(in crate::gpu) fn new(epoch: u64, path: Path) -> Self {
        Self { epoch, path, position: PositionStatus::Unjoined }
    }
}

impl Path {
    pub(in crate::gpu::native_pass) const NAMES: [&'static str; 7] = [
        "full_bind", "full_unchanged", "delta", "repeat_cpu", "repeat_card", "append", "unjoined",
    ];
    pub(in crate::gpu::native_pass) const UNJOINED: usize = Self::NAMES.len() - 1;
}

// Project order::Receipt onto the port identity carried by Occurrence.
// The order lane proves generation and scope before supplying this tuple.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_pass) struct PortPosition {
    pub(in crate::gpu::native_pass) queue: u32,
    pub(in crate::gpu::native_pass) sequence: u64,
    pub(in crate::gpu::native_pass) ordinal: u32,
    pub(in crate::gpu::native_pass) offset: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) enum PositionStatus {
    Unjoined,
    Wrong,
    AwaitingOrder,
    Accepted,
}

impl PortPosition {
    pub(super) fn from_receipt(receipt: super::super::order::Receipt) -> Self {
        let key = receipt.key;
        let entry = key.entry();
        Self { queue: entry.queue, sequence: key.n(), ordinal: entry.ordinal, offset: u64::from(key.s()) }
    }
}

pub(super) fn check_position(
    occurrence: super::Occurrence, joined: Option<PortPosition>, accepted: Option<PortPosition>,
) -> PositionStatus {
    let observed = PortPosition {
        queue: occurrence.queue, sequence: occurrence.submit,
        ordinal: occurrence.accepted_ordinal, offset: occurrence.packet_offset,
    };
    if occurrence.replay != 0 || occurrence.expanded_ordinal != 0 || joined != Some(observed) {
        return PositionStatus::Wrong;
    }
    match accepted {
        Some(proof) if proof == observed => PositionStatus::Accepted,
        Some(_) => PositionStatus::Wrong,
        None => PositionStatus::AwaitingOrder,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::native_pass::witness::Occurrence;

    #[test]
    fn lower_draw_credits_only_the_supplied_accepted_receipts_position() {
        let receipt = super::super::super::order::accepted_fixture(16);
        let accepted = PortPosition::from_receipt(receipt);
        let candidate = PortPosition { queue: crate::gpu::GFX, sequence: 20, ordinal: 0, offset: 16 };
        let occurrence = Occurrence {
            queue: crate::gpu::GFX, submit: 20, original_ordinal: 0, accepted_ordinal: 0,
            invocation: 1, replay: 0, packet_offset: 16, expanded_ordinal: 0,
        };
        assert_eq!(check_position(occurrence, Some(candidate), Some(accepted)), PositionStatus::Accepted);
        let wrong = super::super::super::order::accepted_fixture(20);
        assert_eq!(check_position(occurrence, Some(candidate), Some(PortPosition::from_receipt(wrong))),
            PositionStatus::Wrong);
    }

    #[test]
    fn a_candidate_needs_the_exact_accepted_entry_and_position() {
        let observed = Occurrence {
            queue: 1, submit: 20, original_ordinal: 3, accepted_ordinal: 2,
            invocation: 1, replay: 0, packet_offset: 16, expanded_ordinal: 0,
        };
        let good = PortPosition { queue: 1, sequence: 20, ordinal: 2, offset: 16 };
        assert_eq!(check_position(observed, Some(good), None), PositionStatus::AwaitingOrder);
        assert_eq!(check_position(observed, Some(good), Some(good)), PositionStatus::Accepted);
        for wrong in [
            PortPosition { queue: 2, ..good }, PortPosition { sequence: 19, ..good },
            PortPosition { ordinal: 3, ..good }, PortPosition { offset: 20, ..good },
        ] {
            assert_eq!(check_position(observed, Some(good), Some(wrong)), PositionStatus::Wrong);
            assert_eq!(check_position(observed, Some(wrong), Some(good)), PositionStatus::Wrong);
        }
        assert_eq!(check_position(observed, None, Some(good)), PositionStatus::Wrong);
        assert_eq!(check_position(Occurrence { replay: 1, ..observed }, Some(good), Some(good)),
            PositionStatus::Wrong);
    }
}
