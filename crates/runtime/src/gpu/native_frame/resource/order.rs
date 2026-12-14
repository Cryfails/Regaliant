//! J implements QueueOrder on submit::Spine. B exposes it on the queue
//! arena and handles splits in SpineRecorder::wait_for/claim_image/carry.
//! I passes a blocked pointer lookup to pending_word before reducing any
//! extent. A valid allocation ends at its real boundary. A pending interior
//! word requires progress and revalidation of the full original lookup.
//!
//! At.submit identifies the game's submission. The slot and signal identify
//! the native batch. recording changes when a command buffer is restarted.
//! No host stamp, call order or queue-local counter orders two queues.

use super::super::{
    compute::{At, GuestRange},
    issue::seam::Use,
    submit::{Stop, pending::ReadRefusal},
};

/// Distinct native timelines. Equal values on different timelines are unrelated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Timeline {
    Queue(usize),
    GraphicsSide(usize),
    SparseBind,
}

/// A nonzero signal reserved on the indicated timeline. Never reuse across a reset.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Batch {
    pub timeline: Timeline,
    pub value: u64,
}

/// One producer/consumer occurrence, including repeated uses of the same packet.
/// Use ordinal for operations inside one command, in actual recording order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Operation {
    pub at: At,
    pub batch: Batch,
    pub recording: u64,
    pub ordinal: u32,
}

/// Monotonic progress for the same batch. Completed includes observed device
/// completion. CPU effects still require publication in dependency order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Phase {
    Recorded,
    Submitted,
    Completed,
}

/// The access that must see a writer. A host hook can lack a queue slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Access {
    Gpu { op: Operation, usage: Use },
    CpuRead { slot: Option<usize> },
    CpuWrite { slot: Option<usize> },
}

/// Only Ready permits a consumer to proceed after freshness checks. Retry
/// invalidates the old lookup. Rebuild declarations if the batch changed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[must_use]
pub(crate) enum Dependency {
    Ready,
    Submit(Batch),
    Wait(Batch),
    Retry,
}

/// Missing producers and cycles are named Stop errors. Never wait under a
/// history, image, pending-word or arena lock. Keep ordering separate from
/// recording the native memory barrier for the producer and consumer uses.
pub(crate) trait QueueOrder {
    /// Observe without flushing. Unknown or failed submissions refuse.
    fn phase(&self, batch: Batch) -> Result<Phase, Stop>;

    /// Check real game order, timeline edges and intra-batch operation order.
    /// CPU Ready includes publication. An unordered writer cannot become an
    /// ordered replacement merely because it completed first.
    fn dependency(&self, writer: Operation, reader: Access) -> Result<Dependency, Stop>;

    /// Make progress on just this edge (submit before waiting, gpu_wait for
    /// GPU consumers). Recheck after progress, including a split or remap.
    fn advance(&self, writer: Batch, reader: Access) -> Result<Dependency, Stop>;

    /// Verify the matching failed lookup against current effects. A newer
    /// ordered effect may replace an older one only over the bytes it covers.
    fn pending_word(&self, reader: Access, request: GuestRange, blocked: ReadRefusal) -> Result<Dependency, Stop>;
}
