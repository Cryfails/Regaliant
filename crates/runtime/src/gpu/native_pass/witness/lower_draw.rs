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
    epoch != 0 && super::span::with_pricing_origin(|origin| Some(origin.evidence.is_some()))
        .unwrap_or(false)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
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
}
