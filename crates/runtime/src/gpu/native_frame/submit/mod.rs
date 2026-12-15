//! Stage 2, step 2 (lane S): native submit and completion.
//!
//! Each game queue (the graphics queue and up to 7 compute queues) has its own command-pool ring and its own
//! timeline semaphore. The reader hands S its effects (label writes, the clock stamp, the end-of-pipe interrupt,
//! WRITE_DATA words behind them); S attaches them to a native batch of that queue and writes them from a
//! completion thread only after the queue's timeline has passed the batch's value, never before
//! (`label_before_complete`, must be 0). WAIT_REG_MEM waits on the native timeline or refuses by name.
//! `complete_through` per queue is answered from native timeline values.
//!
//! Layout: this file is the device-free core (batches, values, effects, the write history, waits, completion,
//! rows); `Backend` is the seam to the device, a handful of calls (`device::VkBackend` is the thin Vulkan side and
//! the only part no unit test runs). `waits` holds the pure wait rules, `rows` the counters.
//!
//! Selector: the one switch `native_frame::selected` (`DS_NATIVE_FRAME=1`). With it on, every native reader attaches to the one
//! `Spine` (`global`, built on the first reader). With it off the native worker never runs, so nothing here is built or called
//! and the old command processor runs as before. There is no second switch.
//!
//! Order and deadlock rules (draft DRAFT-S2-SUBMIT.md section 2.4):
//! * per queue, batches are submitted in value order. A cross-queue waiter starts a fresh batch once there is
//!   work in its current batch. Its writer already holds the work that signals, so edges point to earlier work;
//! * a batch with timeline waits can submit only after all its signals have been submitted, including on a shared
//!   VkQueue. A flush submits the ready prefix and leaves the rest ready to retry when a writer submits;
//! * a reader submits everything it holds before it blocks in any wait, at the end of each game submission, and at
//!   FLIP; another queue's waiter can ask it to submit earlier (the request flag, served at a packet boundary);
//! * the completion thread publishes a batch's CPU effects after the writers it waits on have published theirs.

pub mod binds;
mod copy_deps;
pub use copy_deps::CopyDependencyHistory;
pub(super) use copy_deps::Cut as CopyDependencyCut;
use copy_deps::Event as DepEvent;
use super::resource::{Access, Batch as OrderBatch, Dependency, Operation, Phase, QueueOrder, Timeline};
pub mod device;
pub mod family;
pub mod pending;
pub mod rows;
pub mod side;
pub mod waits;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod frame_tests;
#[cfg(test)]
mod bind_tests;
#[cfg(test)]
mod pending_tests;
#[cfg(test)]
pub(crate) use pending_tests::{Rig as QueueFixture, check_distinct_timelines, readback_fixture_source};
#[cfg(test)]
pub(in crate::gpu::native_frame) use tests::resource_fixture_order;
#[cfg(test)]
pub(crate) use tests::run_queue_ordering_fixture;
#[cfg(test)]
mod wide_wait_tests;
#[cfg(test)]
mod shutdown_tests;
#[cfg(test)]
mod side_tests;

use super::effects::{Host, compare};
use parking_lot::{Condvar, Mutex, MutexGuard};
use rows::{Gauges, QStats, QueueSnapshot, lat_bucket};
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

/// The game's queues: the graphics queue (slot 0) and seven compute queues (the old table is 8 wide).
pub const MAX_QUEUES: usize = 8;

/// The places a thread of the engine blocks for the device or another queue (`Spine::wait_wake`): at the flip for the batch to be submitted,
/// for a batch to be done (`wait_done`), for a command pool of the ring, for a CPU read's writers to publish, and at a wait on a label.
pub const WAIT_SITES: [&str; 5] = ["at_flip", "batch_done", "ring_full", "cpu_read", "label"];
const SITE_AT_FLIP: usize = 0;
const SITE_DONE: usize = 1;
const SITE_RING_FULL: usize = 2;
const SITE_CPU_READ: usize = 3;
const SITE_LABEL: usize = 4;
/// Command pools per queue (each its own VkCommandPool). A game queue's pools are its frames in flight: one pool holds every batch of a frame
/// (`FramePool`), and the reader blocks for a pool only when all of them hold a frame the device has not finished. A queue's graphics side
/// batches (`side`) still take one pool each.
pub const RING: usize = 3;
/// Most batches one frame pool takes before the queue moves on to the next pool, so a long run with no flip (a load) cannot grow one pool
/// without end. The graphics queue records about 64 batches a flip.
pub const FRAME_BATCH_CAP: u32 = 256;
/// Why a batch of a queue was closed (`Spine::close_open_why`), counted per queue (`Spine::close_and_order_row`) so a flip's many batches are
/// explained. The lead's four reasons are these: label = `Release`, `Effect` and `LabelWait`; wait = `GpuWait`, `CpuRead` and `Bind`; flip =
/// `Flip`; size = the batch that fills its frame pool (`closes_frame_cap_last`, counted beside the reason, not instead of it).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Close {
    /// A RELEASE_MEM label (an end-of-pipe write) closes the batch it ends.
    Release,
    /// An effect that rides a batch of its own (a flip's ticket, a clock stamp) after a batch the device already has.
    Effect,
    /// Later work must wait on another queue's batch (`gpu_wait`): the work before it closes first.
    GpuWait,
    /// The reader flushed before it blocks in a WAIT_REG_MEM on a label.
    LabelWait,
    /// A CPU read waits for the writers of its bytes to publish.
    CpuRead,
    /// FLIP.
    Flip,
    /// A reader blocks in a wait that is not a label wait (flip queue, display buffer, REWIND).
    Block,
    /// The end of a game submission.
    Submission,
    /// A sparse bind change set seals every queue's open batch.
    Bind,
    /// `mark`: the queue's tick is wanted.
    Mark,
    /// A producer's batch is submitted for a waiting consumer (`submit_pair_source`).
    Pair,
    /// Another queue asked this one to submit (`poll_request`).
    Request,
    /// A graphics side batch needs the queue's work split (`side.rs`).
    Side,
    /// Any other caller of `flush`.
    Flush,
}

/// The reasons, in the order of `Close as usize` (the row's names).
const CLOSE_NAMES: [&str; 14] =
    ["release", "effect", "gpu_wait", "label_wait", "cpu_read", "flip", "block", "submission", "bind", "mark", "pair", "request", "side", "flush"];

/// The write history holds at most this many addresses.
const HISTORY_CAP: usize = 1 << 18;
/// Latest writes kept per address in the history.
const HIST_DEPTH: usize = 4;

/// Refusal and stop names added by lane S. Stable: lane T's scorer matches them.
pub mod name {
    /// A pending native write to the awaited word would meet the compare, but its batch did not complete in time (a GPU stall).
    pub const WAIT_NATIVE_LABEL: &str = "wait_native_label";
    /// No pending or later native write meets the compare. Never decided now (a wait is decided by who can still write the word);
    /// kept as the name the scorer's rows carry, at 0.
    #[allow(dead_code)]
    pub const WAIT_NEVER_SIGNALLED: &str = "wait_never_signalled";
    /// The word has no native write history: the writer is the CPU or a shader. Never decided now (the wait polls with no
    /// timeout); kept as the scorer's name, at 0.
    #[allow(dead_code)]
    pub const WAIT_UNKNOWN_WRITER: &str = "wait_unknown_writer";
    /// Two or more readers wait on words only each other wrote.
    pub const WAIT_CYCLE: &str = "wait_cycle";
    /// A command the engine refused or skipped is on the book as a writer of the word, noted after the word's newest native
    /// write: the wait ends at once, and the queue is ordered after that writer's queue.
    pub const WAIT_WRITER_REFUSED: &str = "wait_writer_refused";
    /// A command that may have written anywhere was raised since the last flip, after the word's newest native write, and the
    /// wait has polled through `waits::UNKNOWN_WAIT_FLIPS` flips with nothing else to name. An unknown writer alone does not end
    /// a wait sooner: it is per queue, not per word.
    pub const WAIT_WRITER_UNKNOWN: &str = "wait_writer_unknown";
    /// The word met the compare at the first read, but a refused or unknown writer is newer than its newest native write: the
    /// value is not proven. The reader goes on, ordered as for the two above.
    pub const WAIT_WORD_UNPROVEN: &str = "wait_word_unproven";
    /// The compare cannot be met by any value of the word (function 7, or a mask and reference that no masked value can meet).
    pub const WAIT_COMPARE_UNSATISFIABLE: &str = "wait_compare_unsatisfiable";
    /// The history holds a matching value written after the wait began, but the word no longer meets the compare. Never decided
    /// now (such a wait goes on, as the hardware would); kept as the scorer's name, at 0.
    #[allow(dead_code)]
    pub const WAIT_VALUE_PASSED: &str = "wait_value_passed";
    /// The command-pool ring stayed full.
    pub const RING_FULL_TIMEOUT: &str = "ring_full_timeout";
    // Stops.
    pub const STOP_DEVICE_LOST: &str = "device_lost";
    pub const STOP_SUBMIT_FAILED: &str = "submit_failed";
    pub const STOP_NO_DEVICE: &str = "submit_no_device";
    pub const STOP_QUEUE_TABLE_FULL: &str = "submit_queue_table_full";
    pub const STOP_DEVICE_SETUP: &str = "submit_device_setup";
    /// The process is shutting down: no further vkQueueSubmit2 (an open or closed batch is never submitted).
    pub const STOP_SHUTDOWN: &str = "shutdown";
    // complete_through refusals.
    pub const REFUSED_NONE: &str = "none";
    pub const REFUSED_READER_STOPPED: &str = "reader_stopped";
}

/// An effect S cannot carry out: the reader stops by this name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stop(pub &'static str);

/// What the device side can report.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BackendError {
    DeviceLost,
    Failed(&'static str),
    Vulkan {
        api: &'static str,
        result: ash::vk::Result,
        item: Option<u64>,
    },
}

/// An opaque recorded-command handle (the VkCommandBuffer's raw handle on the device side).
pub type CmdId = u64;

/// One closed batch as it goes to the device: it signals its queue's timeline with `value`.
#[derive(Clone, Copy, Debug)]
pub struct SubmitItem {
    pub value: u64,
    pub cmd: Option<CmdId>,
    pub waits: WaitValues,
    /// The sparse bind (`binds`) this batch waits on the bind timeline, None for every batch when no sparse image binds (the waits are then
    /// byte-identical to a build without sparse binds).
    pub bind_wait: Option<u64>,
    /// The graphics side batch (`side`) this batch waits on the slot's side timeline, None for every batch that follows no side batch (the waits are
    /// then byte-identical to a build without side batches).
    pub side_wait: Option<u64>,
}

/// One graphics-family side batch of a game queue (`side`): depth or stencil map work the queue's own family cannot record. It runs after the
/// queue's batch `after` and before the batch that waits its `value` on the slot's side timeline.
#[derive(Clone, Copy, Debug)]
pub struct Side {
    pub cmd: CmdId,
    /// The side ring's pool the command buffer came from.
    pub pool: usize,
    /// The value it signals on the slot's side timeline.
    pub value: u64,
    /// The slot's batch value it waits (0: none).
    pub after: u64,
    pub waits: WaitValues,
    pub bind_wait: Option<u64>,
}

/// The refusal a backend with no side batches answers.
pub const SIDE_UNAVAILABLE: &str = "graphics_side_unavailable";

pub type WaitValues = [u64; MAX_QUEUES];

/// The seam to the device. Kept to the calls that touch it; every rule above it is device free.
pub trait Backend: Send + Sync {
    /// Resets a pool of the ring (its last batch has completed).
    fn reset_pool(&self, slot: usize, pool: usize) -> Result<(), BackendError>;
    /// A command buffer of the pool, begun.
    fn begin_cmd(&self, slot: usize, pool: usize) -> Result<CmdId, BackendError>;
    /// The batch `value` of `slot` closes: its command buffer is ended here, once its last commands are recorded (the closing call holds the queue's lock).
    /// A pool holds many batches of a frame, and Vulkan command pools are externally synchronized (a pool must not be used by two threads at
    /// once, recording included), so a command buffer is never ended later by the thread that submits it: the one thread that records a queue's
    /// open batch ends it. A backend that ends its command buffers in `submit` keeps this default.
    fn end_cmd(&self, _slot: usize, _cmd: CmdId, _value: u64) -> Result<(), BackendError> {
        Ok(())
    }
    /// Orders previous and subsequent commands on this game queue.
    fn wait_barrier(&self, cmd: CmdId);
    #[doc(hidden)]
    fn copy_dependency_history(&self) -> Option<Arc<CopyDependencyHistory>> {
        None
    }
    /// Ends the items' command buffers and submits them in order, one call; each signals its value on `slot`'s timeline.
    fn submit(&self, slot: usize, items: &[SubmitItem]) -> Result<(), BackendError>;
    /// The queue's timeline now.
    fn value(&self, slot: usize) -> Result<u64, BackendError>;
    /// Returns when any `(slot, value)` target is reached, or after `timeout` (both are Ok).
    fn wait_any(&self, targets: &[(usize, u64)], timeout: Duration) -> Result<(), BackendError>;
    /// One `vkQueueBindSparse` call for the batch: waits the queues' values in `waits`, signals the bind timeline with `value`. Only a sparse
    /// image's binder calls it; a backend with no sparse support refuses by name.
    fn bind_sparse(&self, _batch: &binds::BindBatch) -> Result<(), BackendError> {
        Err(BackendError::Failed("vkQueueBindSparse"))
    }
    /// The bind timeline's value now (a bind batch whose value is at most this has executed). 0 on a backend with no sparse support.
    fn bind_value(&self) -> Result<u64, BackendError> {
        Ok(0)
    }
    fn bind_semaphore(&self) -> Option<ash::vk::Semaphore> {
        None
    }
    /// Allocates device-local chunk `chunk` of `bytes` bytes of memory type `type_index` for the sparse page pool. False: the device refused.
    fn alloc_chunk(&self, _type_index: u32, _chunk: u32, _bytes: u64) -> bool {
        false
    }
    /// Whether `slot` has graphics side batches (`side`): its own family cannot record depth or stencil copies and the device has a graphics family
    /// to send them to. False on a backend with none.
    fn side_offered(&self, _slot: usize) -> bool {
        false
    }
    /// Resets a pool of `slot`'s side ring (its last side batch has completed).
    fn side_reset_pool(&self, _slot: usize, _pool: usize) -> Result<(), BackendError> {
        Err(BackendError::Failed(SIDE_UNAVAILABLE))
    }
    /// A command buffer of a pool of `slot`'s side ring, begun.
    fn side_begin_cmd(&self, _slot: usize, _pool: usize) -> Result<CmdId, BackendError> {
        Err(BackendError::Failed(SIDE_UNAVAILABLE))
    }
    /// Ends the side batch's command buffer and submits it: it waits `slot`'s timeline at `after`, the other queues' values in `waits` and the bind
    /// timeline, and signals `slot`'s side timeline with `value`.
    fn side_submit(&self, _slot: usize, _side: &Side) -> Result<(), BackendError> {
        Err(BackendError::Failed(SIDE_UNAVAILABLE))
    }
    /// The slot's side timeline now.
    fn side_value(&self, _slot: usize) -> Result<u64, BackendError> {
        Ok(0)
    }
}

/// Timeouts and polls. The defaults are the draft's.
#[derive(Clone, Copy, Debug)]
pub struct Cfg {
    /// A pending native write that would meet the compare has not completed: `wait_native_label` after this.
    pub gpu_stall: Duration,
    /// A wait that has not met prints one `NFRAME WAIT slot=` row once it is this old, then one every six times this long
    /// (diagnosis only: nothing is decided by it).
    pub report: Duration,
    /// `ring_full_timeout` after this.
    pub ring_full: Duration,
    /// Work in flight with no timeline progress for this long counts one `gpu_stall`.
    pub progress_stall: Duration,
    /// How often a waiter looks at the pending writes and at what the book says of the word.
    pub scan: Duration,
    /// How often a waiting reader looks for a cycle while two or more readers wait (a poll period, it decides nothing by time).
    pub cycle_poll: Duration,
}

impl Default for Cfg {
    fn default() -> Cfg {
        Cfg {
            gpu_stall: Duration::from_secs(2),
            report: Duration::from_millis(500),
            ring_full: Duration::from_secs(2),
            progress_stall: Duration::from_secs(2),
            scan: Duration::from_millis(1),
            cycle_poll: Duration::from_millis(20),
        }
    }
}

/// What a batch does when its value has passed, in program order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Effect {
    /// WRITE_DATA words (address, value). `label`: the words are one label dword or a 64-bit pair (address, value, wide), for the history.
    /// `gpu`: the words are written by the queue's own command stream, at their place in it (a live engine: the one writer
    /// of those words, into the game's memory imported in place); the effect is then the book of them (the history, the
    /// waits and the CPU reads that wait for their batch) and writes nothing when the batch is done.
    /// `note`: the words are the data of a bulk packet (not a label-class word) that the CPU writes: the host is told of the
    /// run after the write (`Host::note_cpu_write`), at the write itself, so the event comes when the memory changes.
    Words { words: Vec<(u64, u32)>, label: Option<(u64, u64, bool)>, gpu: bool, note: bool },
    /// RELEASE_MEM data_sel 1 or 2: a 32 or 64-bit label.
    Label { addr: u64, value: u64, wide: bool },
    /// RELEASE_MEM data_sel 3 or 4 or COPY_DATA source 9 or 10: the device timestamp the batch's command buffer wrote at the packet's place (`at`, the
    /// `gamestamp` booking), in the game's unit, written at completion: 64 bits, or the low 32 when not `wide`. Not written when unavailable.
    Stamp { addr: u64, at: u64, wide: bool },
    /// RELEASE_MEM end-of-pipe interrupt (after the write).
    Eop { ctx: u32 },
    /// A FLIP packet's video-out ticket (`Host::flip_reserved`): the flip is shown and reported to the title when the batch holding this effect is
    /// done, that is when the GPU work of the queue before the flip is done.
    FlipReady { ticket: u64 },
    PresentCopy { id: super::present::validation::CopyId, recording: u64 },
}

impl Effect {
    fn end_of_pipe(&self) -> bool {
        !matches!(self, Effect::Words { .. })
    }

    /// Words the queue's own stream already wrote in place: publishing them only books them (history, pending list,
    /// leaf locks). No memory write, no host call, so an issuing reader holding its recorder and image locks may run them.
    fn book_only(&self) -> bool {
        matches!(self, Effect::Words { gpu: true, .. })
    }

    fn writes(&self, start: u64, end: u64) -> bool {
        let overlaps = |addr, bytes| addr < end && start < addr + bytes;
        match self {
            Effect::Words { words, .. } => words.iter().any(|&(addr, _)| overlaps(addr, 4)),
            Effect::Label { addr, wide, .. } => overlaps(*addr, if *wide { 8 } else { 4 }),
            Effect::Stamp { addr, wide, .. } => overlaps(*addr, if *wide { 8 } else { 4 }),
            Effect::Eop { .. } | Effect::FlipReady { .. } | Effect::PresentCopy { .. } => false,
        }
    }
}

#[derive(Default)]
struct Batch {
    value: u64,
    effects: Vec<Effect>,
    /// The record sequence each effect was booked at (`Spine::rseq`), parallel to `effects`.
    rseqs: Vec<u64>,
    cmd: Option<CmdId>,
    pool: Option<usize>,
    waits: WaitValues,
    /// Waits this sparse bind value on the bind timeline (`Spine::queue_bind`), once.
    bind_wait: Option<u64>,
    /// Waits this value on the slot's side timeline (`side::queue_side`): the batch follows a graphics side batch and counts as work, so it is
    /// closed and signalled even when nothing else is recorded in it (the staging the side batch reads is released through this batch's value).
    side_wait: Option<u64>,
}

impl Batch {
    fn has_work(&self) -> bool {
        self.cmd.is_some() || !self.effects.is_empty() || self.side_wait.is_some()
    }

    fn push_effect(&mut self, e: Effect, rseq: u64) {
        self.effects.push(e);
        self.rseqs.push(rseq);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct BatchPoint {
    slot: usize,
    value: u64,
}

#[derive(Clone, Copy, Default)]
struct RingSlot {
    used: bool,
    /// Claimed by the open batch (its value is not assigned yet).
    held: bool,
    last_value: u64,
}

/// One command pool of a game queue's frame ring. It takes every batch recorded while it is the queue's current pool: those of one frame (the
/// flips the spine has seen stay the same) up to `FRAME_BATCH_CAP` batches. It is reset, for the next frame, once the newest batch it holds is
/// done (the queue's timeline is the fence), never earlier.
#[derive(Clone, Copy, Default)]
struct FramePool {
    /// Begun at least once since its creation (a pool never begun needs no reset).
    used: bool,
    /// The open batch's command buffer comes from this pool.
    held: bool,
    /// The value of the newest batch with a command buffer closed in it since its last reset (0: none yet).
    last_value: u64,
    /// Batches whose command buffers were begun in it since its last reset.
    batches: u32,
    /// The spine's flip count (`Spine::flips`) when it took the first batch of this frame.
    flip: u64,
}

/// A reader can already have the correct device wait when the writer's CPU label
/// is still pending. Hold only later submissions, on both families, until the
/// completion worker publishes the labels. Every target is already submitted.
struct Publication {
    after: u64,
    side_after: u64,
    targets: WaitValues,
}

impl Publication {
    fn ready(&self, spine: &Spine) -> bool {
        self.targets.iter().enumerate().all(|(w, &v)| v == 0 || spine.done_a[w].load(Ordering::SeqCst) >= v)
    }
}

struct Q {
    publication: Option<Publication>,
    last_value: u64,
    open: Batch,
    closed: VecDeque<Batch>,
    inflight: VecDeque<Batch>,
    /// Batches removed from inflight whose effects the completion thread is publishing.
    publishing: Option<Arc<Vec<Batch>>>,
    /// Effects not yet retired (open, closed, inflight and publishing).
    pending: u64,
    submitted: u64,
    done: u64,
    retired_order: waits::Predecessors,
    waited: WaitValues,
    /// Effects after a same-queue barrier can still belong to the very same batch.
    waited_effect: usize,
    /// Awaited writers whose CPU effects are not yet published. The stream orders every later reader CPU read after
    /// the wait, so an entry stays until its writer is done, whether or not this queue has submitted since.
    cpu_waits: Vec<BatchPoint>,
    /// The frame ring: `RING` command pools, the frames in flight (`FramePool`).
    ring: [FramePool; RING],
    /// The pool the queue records its batches in now (the current frame's): None before the first batch.
    cur: Option<usize>,
    /// The graphics side batches (`side`): queued, not yet submitted, in value order.
    sides: VecDeque<Side>,
    /// The side ring: the pools of the family the side batches record in.
    side_ring: [RingSlot; RING],
    side_recording: Option<SideRecording>,
    /// The newest side value queued, and the newest submitted.
    side_last: u64,
    side_submitted: u64,
    submitted_side_order: waits::Predecessors,
    /// (game submission index, last batch value at its end), in order, until the value is done.
    subs: VecDeque<(u64, u64)>,
    pending_subs: VecDeque<(u64, u64)>,
    stopped: bool,
    dead: Option<&'static str>,
    waiting: Option<WaitReq>,
    seen_reached: u64,
    last_progress: Instant,
    stall_flagged: bool,
    stats: QStats,
}

impl Q {
    fn new() -> Q {
        Q {
            publication: None,
            last_value: 0,
            open: Batch::default(),
            closed: VecDeque::new(),
            inflight: VecDeque::new(),
            publishing: None,
            pending: 0,
            submitted: 0,
            done: 0,
            retired_order: waits::Predecessors::default(),
            waited: [0; MAX_QUEUES],
            waited_effect: 0,
            cpu_waits: Vec::new(),
            ring: [FramePool::default(); RING],
            cur: None,
            sides: VecDeque::new(),
            side_ring: [RingSlot::default(); RING],
            side_recording: None,
            side_last: 0,
            side_submitted: 0,
            submitted_side_order: waits::Predecessors::default(),
            subs: VecDeque::new(),
            pending_subs: VecDeque::new(),
            stopped: false,
            dead: None,
            waiting: None,
            seen_reached: 0,
            last_progress: Instant::now(),
            stall_flagged: false,
            stats: QStats::default(),
        }
    }

    /// The pool the next batch records in without a reset: the current frame's pool, while the flip count is the one it began the frame at and it
    /// holds fewer than `FRAME_BATCH_CAP` batches. (The open batch may still hold it: it is about to close.)
    fn frame_pool(&self, flips: u64) -> Option<usize> {
        let p = self.cur?;
        let f = &self.ring[p];
        (f.flip == flips && f.batches < FRAME_BATCH_CAP).then_some(p)
    }

    /// The pool a new frame begins in: one that holds no batch the device has not finished and that the open batch does not hold. A pool never
    /// begun first, then the one whose newest batch is oldest. The current pool is one of them once its frame is over (it was sealed by a flip
    /// or by the cap, and `frame_pool` did not answer).
    fn free_pool(&self) -> Option<usize> {
        (0..RING).filter(|&p| !self.ring[p].held && self.ring[p].last_value <= self.done).min_by_key(|&p| (self.ring[p].used, self.ring[p].last_value))
    }

    /// The pool the reader must wait for when no pool is free: the not-held pool whose newest batch is oldest, and that batch's value.
    fn oldest_pool_value(&self) -> Option<u64> {
        (0..RING).filter(|&p| !self.ring[p].held && self.ring[p].last_value > self.done).map(|p| self.ring[p].last_value).min()
    }

    fn recording_side(&self) -> Option<SideRecording> {
        self.side_recording.filter(|side| {
            side.value > self.side_last && side.after == self.last_value
                && self.side_ring.get(side.pool).is_some_and(|pool| pool.held)
                && self.side_ring.iter().filter(|pool| pool.held).count() == 1
        })
    }
}

#[derive(Clone, Copy)]
struct SideRecording {
    pool: usize,
    after: u64,
    value: u64,
}

#[derive(Clone, Copy, Default)]
struct Written {
    value: u64,
    wide: bool,
    /// The record sequence the write was booked at (0: not booked by the stream).
    rseq: u64,
    slot: usize,
}

#[derive(Default)]
struct Hist {
    /// Queues that wrote the address.
    writers: u8,
    last: Option<u64>,
    last_batch: Option<BatchPoint>,
    recent: [Written; HIST_DEPTH],
    n: usize,
}

/// What a waiter learns from the pending writes of every queue.
#[derive(Clone, Copy, Debug, Default)]
struct Pending {
    /// Queues with a pending write to the address.
    mask: u8,
    /// Queues whose write to it sits in an open or closed (unsubmitted) batch.
    unsubmitted: u8,
    /// Queues whose pending write to it may have run: it sits in a batch being published or in flight, or it is a recorded shader write whose
    /// batch was submitted. The device may have made it before the guest bytes show it. A write never submitted cannot have run, so the guest
    /// bytes are current with respect to it and a poll reads them (the CP reads memory whatever writers are pending). Always within `mask`.
    submitted: u8,
    /// Some queue's newest pending write meets the compare.
    matching: Option<(BatchPoint, usize)>,
    /// The completion thread is publishing a batch that writes the address.
    publishing: bool,
    /// Queues with a recorded shader write to the address that has not completed (`set_shader_writes`); they are in `mask` too.
    shader: u8,
    /// The newest record sequence among the pending native writes to the address (0: none).
    rseq: u64,
    /// The dwords the submitted writes (in flight) put on the word once they have landed, in queue order, as (mask over the word, value): the word
    /// is then `(read & !mask) | value`. Some((0, 0)) when no submitted write is pending. None when one of them cannot be overlaid: its bytes are not
    /// known here (a stamp, written at completion; a shader write), submitted writes of two queues (their order is not known), a batch being
    /// published, or a write that does not lie on the word's dwords.
    lands: Option<(u64, u64)>,
    /// Queues whose submitted pending writes include WRITE_DATA words (`Effect::Words`). For the waiting queue itself those were made by the CP
    /// before the wait, so the word read now must already hold them: the poll holds for them until they publish.
    ran_words: u8,
}

/// A WAIT_REG_MEM against guest memory.
#[derive(Clone, Copy, Debug)]
pub struct WaitReq {
    pub addr: u64,
    pub wide: bool,
    pub func: u32,
    pub mask: u64,
    pub reference: u64,
}

impl WaitReq {
    fn matches_value(&self, value: u64) -> bool {
        compare(self.func, value & self.mask, self.reference & self.mask)
    }

    /// The compare of the word as it is read now, and of the same word once the submitted writes `lands` (`Pending::lands`: mask, value) have
    /// landed on it. The CP may read the word at either moment, so both are the PS5's own outcomes: the poll ends only when both meet. With no
    /// write to land (`None`, or a zero mask) it is `matches_value` alone.
    fn matches_landed(&self, value: u64, lands: Option<(u64, u64)>) -> bool {
        let (mask, written) = lands.unwrap_or((0, 0));
        self.matches_value(value) && (mask == 0 || self.matches_value((value & !mask) | written))
    }

    fn byte_len(&self) -> u64 {
        if self.wide { 8 } else { 4 }
    }
}

#[derive(Clone, Copy)]
struct WaitEdge {
    req: WaitReq,
    value: u64,
    writers: u8,
    /// The reader is not in a label wait: it is held in `open_cmd_batch` for a command pool, by a batch that waits on `writers`' unsubmitted
    /// batches (`req` and `value` are then empty).
    ring_full: bool,
}

/// How a memory wait ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WaitEnd {
    /// `polled`: it was not met at the first read.
    Met { polled: bool },
    Ordered,
    /// Skipped by this name; the reader goes on (Q5 a).
    Timeout(&'static str),
    /// The process is shutting down.
    Shutdown,
    /// Submit failed or the device is lost.
    Failed(Stop),
}

/// The one submit-and-completion state of the process.
pub struct Spine {
    backend: Arc<dyn Backend>,
    host: Arc<dyn Host>,
    cfg: Cfg,
    /// Game queue id and short name per slot (slot 0 is graphics).
    ids: Mutex<[Option<(u32, String)>; MAX_QUEUES]>,
    qs: [Mutex<Q>; MAX_QUEUES],
    request: [AtomicBool; MAX_QUEUES],
    blocked: AtomicU8,
    cpu_read_pending: AtomicU8,
    submitted_a: [AtomicU64; MAX_QUEUES],
    /// complete_through per queue (submission index).
    ct: [AtomicU64; MAX_QUEUES],
    /// First submission index holding a decoded writer that native did not run (0: none).
    unrun: [AtomicU64; MAX_QUEUES],
    done_a: [AtomicU64; MAX_QUEUES],
    /// `waited_a[slot][writer]`: the newest batch of `writer` that `slot`'s recorded work already waits for on the device (a copy of
    /// `Q::waited`, readable without the queue's lock: `Spine::covered`).
    waited_a: [[AtomicU64; MAX_QUEUES]; MAX_QUEUES],
    wake: (Mutex<u64>, Condvar),
    hist: Mutex<HashMap<u64, Hist>>,
    /// The pending CPU effects of every queue, for the GPU readers' check (`pending.rs`).
    pend: pending::Pend,
    /// Record order: stamped on every booking of an effect and on every note a live engine makes on its book, so that "after" means
    /// recorded after, across queues. (`wseq` is publish order.)
    rseq: AtomicU64,
    /// Flips submitted so far, on any queue (`at_flip`): the progress count an unknown-writer wait is measured in
    /// (`waits::resolve_waiting`). Never a clock.
    flips: AtomicU64,
    /// The queues that are in a wait now (bit per slot).
    waiting_mask: AtomicU8,
    /// Changes while holding a queue lock whenever a reader enters or leaves a wait.
    wait_revision: AtomicU64,
    wait_packet_cursor: [AtomicU64; MAX_QUEUES],
    fatal: OnceLock<&'static str>,
    #[cfg(test)]
    failure_line: OnceLock<String>,
    /// Live consumers record GPU work into the queues (`live::install`): a WRITE_DATA behind such work waits for it.
    live: AtomicBool,
    /// What a live engine can say of a word a wait is stuck on (`set_wait_note`); read only when a wait reports.
    wait_note: OnceLock<Box<dyn Fn(u64) -> String + Send + Sync>>,
    /// Blocking calls and nanoseconds blocked, by site (`WAIT_SITES`, `wait_wake`).
    wait_n: [AtomicU64; WAIT_SITES.len()],
    wait_ns: [AtomicU64; WAIT_SITES.len()],
    /// Time a reader blocked for a command pool (the `ring_full` site), by the waiting queue and the queue slot the oldest held batch waits
    /// on (`ring_full_blocker`): nanoseconds and polls. The diagonal is time spent behind the queue's own GPU work.
    ring_full_ns: [[AtomicU64; MAX_QUEUES]; MAX_QUEUES],
    ring_full_n: [[AtomicU64; MAX_QUEUES]; MAX_QUEUES],
    /// Frames begun (a pool taken for a new frame) and, of those, the ones begun because the old frame reached `FRAME_BATCH_CAP`.
    frames_begun: AtomicU64,
    frames_capped: AtomicU64,
    /// Batches closed, by queue and reason (`Close`); and, per queue, the batches that were the last one their frame pool takes
    /// (`FRAME_BATCH_CAP`). Relaxed adds, at a close that holds work.
    closes: [[AtomicU64; CLOSE_NAMES.len()]; MAX_QUEUES],
    closes_cap_last: [AtomicU64; MAX_QUEUES],
    /// `parked_a[slot][writer]`: a batch value of `writer` that `slot`'s later work must be ordered after, held back on the CPU side because the
    /// batch is not submitted and sits behind a reader's label wait (`Spine::order_after`). It becomes a device wait once the batch is
    /// submitted (`Spine::release_parked`). 0: none. `parked_slots` has a bit for each slot with an entry.
    parked_a: [[AtomicU64; MAX_QUEUES]; MAX_QUEUES],
    parked_slots: AtomicU8,
    /// The readers held in `open_cmd_batch` for a command pool now (bit per slot): the wait graph counts them as waiters (`wait_cycle`).
    ring_held: AtomicU8,
    /// Cross-queue orders made after a refused or unknown writer: as a device wait (`orders_gpu`), parked on the CPU side (`orders_parked`),
    /// and parked ones that became a device wait (`orders_released`).
    orders_gpu: AtomicU64,
    orders_parked: AtomicU64,
    orders_released: AtomicU64,
    /// The recorded GPU (shader) writes a live engine knows of that cover [addr, addr+len): (queue slot, batch value) of each
    /// that has not completed (`set_shader_writes`). The pending table of L2 of the live plan: a wait on a word a shader writes
    /// has a known writer.
    shader_writes: OnceLock<Box<dyn Fn(u64, u64) -> Vec<(usize, u64)> + Send + Sync>>,
    /// Called with (queue slot, command buffer) as a batch that has a command buffer closes, before the buffer is ended (`set_batch_end`).
    batch_end: OnceLock<Box<dyn Fn(usize, CmdId) + Send + Sync>>,
    /// Called with (queue slot, command buffer, the batch's timeline value) by whichever call begins a batch's command buffer (`open_cmd_new`:
    /// the live engine's recorder, or a same-queue wait's barrier), under the queue's lock, before anything is recorded in it (`set_batch_begin`).
    batch_begin: OnceLock<Box<dyn Fn(usize, CmdId, u64) + Send + Sync>>,
    /// What a live engine's book says of the word at (addr, len): a refused or skipped writer noted over it and the unknown
    /// writers raised since the last flip (`set_word_book`). Read by a waiting reader every `Cfg::scan`; it must not take the
    /// engine's world lock.
    word_book: OnceLock<Box<dyn Fn(u64, u64) -> waits::Book + Send + Sync>>,
    /// Sparse binds (`binds`): the newest bind value and the batch not yet submitted. Taken after a queue's lock, never before it.
    binds: Mutex<binds::BindState>,
    /// Serialises `queue_bind` callers (held while the queues are locked one by one, which `binds` must not be).
    bind_form: Mutex<()>,
    /// A bind batch is open (queued, not submitted).
    bind_open_a: AtomicBool,
    /// The newest bind value that `vkQueueBindSparse` has been called for: a batch with `bind_wait` v is ready when this is at least v.
    bind_submitted_a: AtomicU64,
    bind_order: Mutex<waits::Predecessors>,
    order_edges: Mutex<()>,
    copy_dependencies: Option<Arc<CopyDependencyHistory>>,
}

/// A reader held in `Spine::open_cmd_batch` for a command pool: its bit is in `Spine::ring_held` while this lives, and the wait graph counts the
/// reader as a waiter (`Spine::wait_cycle`). Dropped by every way out of the call.
struct RingHeld<'a> {
    spine: &'a Spine,
    slot: usize,
}

impl<'a> RingHeld<'a> {
    fn new(spine: &'a Spine, slot: usize) -> RingHeld<'a> {
        spine.ring_held.fetch_or(1 << slot, Ordering::AcqRel);
        spine.wait_revision.fetch_add(1, Ordering::AcqRel);
        RingHeld { spine, slot }
    }
}

impl Drop for RingHeld<'_> {
    fn drop(&mut self) {
        self.spine.ring_held.fetch_and(!(1 << self.slot), Ordering::AcqRel);
        self.spine.wait_revision.fetch_add(1, Ordering::AcqRel);
    }
}

/// The queue slot a batch that waits on other queues' timelines is held up by: the queue it waits on that is furthest behind (the batch needs
/// value `waits[w]` and the queue's done value `done[w]` is below it, the largest gap), the lowest slot on a tie. None of them: the batch is
/// not held by another queue, so its own queue `own`.
fn blocker_slot(own: usize, waits: &WaitValues, done: &[u64; MAX_QUEUES]) -> usize {
    let mut best: Option<(u64, usize)> = None;
    for (w, &v) in waits.iter().enumerate() {
        if w == own || v == 0 || done[w] >= v {
            continue;
        }
        let gap = v - done[w];
        if best.is_none_or(|(g, _)| gap > g) {
            best = Some((gap, w));
        }
    }
    best.map_or(own, |(_, w)| w)
}

fn warn_rows(what: &str) {
    crate::warn!("native_frame submit: {what}");
}

impl Spine {
    pub fn new(backend: Arc<dyn Backend>, host: Arc<dyn Host>, cfg: Cfg) -> Arc<Spine> {
        let copy_dependencies = backend.copy_dependency_history();
        Arc::new(Spine {
            backend,
            host,
            cfg,
            ids: Mutex::new(std::array::from_fn(|_| None)),
            qs: std::array::from_fn(|_| Mutex::new(Q::new())),
            request: std::array::from_fn(|_| AtomicBool::new(false)),
            blocked: AtomicU8::new(0),
            cpu_read_pending: AtomicU8::new(0),
            submitted_a: std::array::from_fn(|_| AtomicU64::new(0)),
            ct: std::array::from_fn(|_| AtomicU64::new(0)),
            unrun: std::array::from_fn(|_| AtomicU64::new(0)),
            done_a: std::array::from_fn(|_| AtomicU64::new(0)),
            waited_a: std::array::from_fn(|_| std::array::from_fn(|_| AtomicU64::new(0))),
            wake: (Mutex::new(0), Condvar::new()),
            hist: Mutex::new(HashMap::new()),
            pend: pending::Pend::default(),
            rseq: AtomicU64::new(0),
            flips: AtomicU64::new(0),
            waiting_mask: AtomicU8::new(0),
            wait_revision: AtomicU64::new(0),
            wait_packet_cursor: [const { AtomicU64::new(0) }; MAX_QUEUES],
            fatal: OnceLock::new(),
            #[cfg(test)]
            failure_line: OnceLock::new(),
            live: AtomicBool::new(false),
            wait_note: OnceLock::new(),
            wait_n: std::array::from_fn(|_| AtomicU64::new(0)),
            wait_ns: std::array::from_fn(|_| AtomicU64::new(0)),
            ring_full_ns: std::array::from_fn(|_| std::array::from_fn(|_| AtomicU64::new(0))),
            ring_full_n: std::array::from_fn(|_| std::array::from_fn(|_| AtomicU64::new(0))),
            frames_begun: AtomicU64::new(0),
            frames_capped: AtomicU64::new(0),
            closes: std::array::from_fn(|_| std::array::from_fn(|_| AtomicU64::new(0))),
            closes_cap_last: std::array::from_fn(|_| AtomicU64::new(0)),
            parked_a: std::array::from_fn(|_| std::array::from_fn(|_| AtomicU64::new(0))),
            parked_slots: AtomicU8::new(0),
            ring_held: AtomicU8::new(0),
            orders_gpu: AtomicU64::new(0),
            orders_parked: AtomicU64::new(0),
            orders_released: AtomicU64::new(0),
            shader_writes: OnceLock::new(),
            batch_end: OnceLock::new(),
            batch_begin: OnceLock::new(),
            word_book: OnceLock::new(),
            binds: Mutex::new(binds::BindState::default()),
            bind_form: Mutex::new(()),
            bind_open_a: AtomicBool::new(false),
            bind_submitted_a: AtomicU64::new(0),
            bind_order: Mutex::new(waits::Predecessors::default()),
            order_edges: Mutex::new(()),
            copy_dependencies,
        })
    }

    /// Live consumers record GPU work into this spine's queues (`live::install`, once, before any reader records): the
    /// effect rules that assumed no GPU work ahead of a WRITE_DATA take it into account.
    pub fn set_live(&self) {
        self.live.store(true, Ordering::Release);
    }

    /// A live engine's account of a word a wait is stuck on, for the wait's report line (a diagnosis: nothing decides by it).
    pub fn set_wait_note(&self, f: Box<dyn Fn(u64) -> String + Send + Sync>) {
        let _ = self.wait_note.set(f);
    }

    /// The live engine's pending-write table (L2 of the live plan): which recorded batches will write a range with a shader. A
    /// wait on a word such a batch writes then has a known writer (its queue is asked to submit the batch, the wait is not a cycle
    /// with other readers, a timeout is not `wait_unknown_writer`); the value a shader writes is not known, so the wait still ends
    /// by reading the word after the batch has published it (a batch ends in a host barrier, `device::set_host_barrier`). Per wait
    /// poll: one call, which takes the table's lock once.
    pub fn set_shader_writes(&self, f: Box<dyn Fn(u64, u64) -> Vec<(usize, u64)> + Send + Sync>) {
        let _ = self.shader_writes.set(f);
    }

    /// The live engine's account of who may have written a word it did not record (`waits::Book`). A wait the stream cannot meet
    /// reads it every `Cfg::scan`. The hook is a leaf: it takes no lock a consumer holds across a call into the spine.
    pub fn set_word_book(&self, f: Box<dyn Fn(u64, u64) -> waits::Book + Send + Sync>) {
        let _ = self.word_book.set(f);
    }

    /// The next record sequence (one atomic add): a live engine stamps each note it makes on its book with it, so a note is
    /// ordered against the bookings of every queue.
    pub fn next_rseq(&self) -> u64 {
        self.rseq.fetch_add(1, Ordering::AcqRel) + 1
    }

    /// The live engine's last commands of a batch (L3: the images the batch used go back to their home layout). Called under the queue's
    /// lock with the batch's command buffer, which is still open for recording; it must not call the spine. The first one set stays.
    pub fn set_batch_end(&self, f: Box<dyn Fn(usize, CmdId) + Send + Sync>) {
        let _ = self.batch_end.set(f);
    }

    /// The live engine's first steps of every batch that gets a command buffer, whoever opens it (`open_cmd_new`, so also a same-queue wait's
    /// barrier, which opens a batch before any recorder does): the begin barrier, the GPU timer's begin stamp and the game's GPU stamp block
    /// (`live::begin_steps`), so no batch starts without them. Called under the queue's lock with the fresh command buffer and the batch's
    /// timeline value (`open_value`, which the hook must not ask: it must not call the spine), before a command is recorded in it. The first
    /// one set stays.
    pub fn set_batch_begin(&self, f: Box<dyn Fn(usize, CmdId, u64) + Send + Sync>) {
        let _ = self.batch_begin.set(f);
    }

    /// Work recorded on `slot` from now on waits on the device for batch `value` of queue `writer` (a timeline wait recorded in the
    /// submit, no CPU wait): what a queue's first use of an image another queue used last needs (L3). The open batch, if it holds
    /// work, closes first (it must not wait: only later work does), and the writer's queue is asked to submit if it has not.
    pub fn gpu_wait(&self, slot: usize, writer: usize, value: u64) -> Result<bool, Stop> {
        self.record_game_wait(slot, writer, value, "gpu_wait")
    }

    fn record_game_wait(&self, slot: usize, writer: usize, value: u64, reason: &'static str) -> Result<bool, Stop> {
        if writer == slot || writer >= MAX_QUEUES || value == 0 {
            return Ok(false);
        }
        let source = OrderBatch { timeline: Timeline::Queue(writer), value };
        let needs_check = self.submitted_a[writer].load(Ordering::Acquire) < value
            && self.waited_a[slot][writer].load(Ordering::Acquire) < value;
        let _edges = needs_check.then(|| self.order_edges.lock());
        if needs_check {
            let next = {
                let q = self.q(slot);
                q.last_value + 1 + u64::from(q.open.has_work())
            };
            if self.orders_batch(source, OrderBatch { timeline: Timeline::Queue(slot), value: next })? {
                return Err(Stop(name::WAIT_CYCLE));
            }
        }
        let mut q = self.q(slot);
        self.check(&q)?;
        let mut closed = false;
        if value > q.waited[writer] {
            if q.open.has_work() {
                self.close_open_why(slot, &mut q, Close::GpuWait);
                closed = true;
            }
            let receipt = self.reserve_copy_dependency();
            q.open.waits[writer] = q.open.waits[writer].max(value);
            if let Some(receipt) = receipt {
                receipt.finish(DepEvent::Wait { slot, value: q.last_value + 1, writer, wait: q.open.waits[writer], reason });
            }
            if self.submitted_a[writer].load(Ordering::Acquire) < value {
                self.request[writer].store(true, Ordering::Release);
            }
            q.waited[writer] = value;
            self.waited_a[slot][writer].store(value, Ordering::Release);
        }
        Ok(closed)
    }

    /// Whether `slot`'s work recorded from now on is ordered after batch `value` of `writer` on the device: the batch is done, or the
    /// queue already waits for it (`gpu_wait`, or a wait that ordered a CPU read). No lock: a recorder asks it while it holds another
    /// table's lock (`imagelife`).
    #[inline]
    pub fn covered(&self, slot: usize, writer: usize, value: u64) -> bool {
        writer == slot || value == 0 || self.done_a[writer].load(Ordering::Acquire) >= value || self.waited_a[slot][writer].load(Ordering::Acquire) >= value
    }

    /// Latch before the arena prunes pending writes for the selected copy probe. No Spine or Vulkan queue lock is taken.
    pub(super) fn copy_dependency_cut(
        &self,
        slot: usize,
        at: super::compute::At,
        range: super::compute::GuestRange,
    ) -> Option<CopyDependencyCut> {
        self.copy_dependencies.as_ref()?.capture(at, slot, range, self)
    }

    /// Print the latched prefix after the arena lock has been released.
    pub(super) fn log_copy_dependency_cut(&self, cut: Option<CopyDependencyCut>, mem: u64, map: u64) {
        if let (Some(history), Some(cut)) = (&self.copy_dependencies, cut) {
            history.log(cut, mem, map, self);
        }
    }

    #[inline]
    fn reserve_copy_dependency(&self) -> Option<copy_deps::Reservation<'_>> {
        self.copy_dependencies.as_ref()?.reserve(1)
    }

    pub fn cfg(&self) -> &Cfg {
        &self.cfg
    }

    // -------------------------------------------------------------------------------------------
    // Queues
    // -------------------------------------------------------------------------------------------

    /// The slot of a game queue: graphics is slot 0, a compute queue takes the next free one on first sight.
    pub fn attach(&self, queue_id: u32, short_name: &str) -> Result<usize, Stop> {
        let mut ids = self.ids.lock();
        if let Some(i) = ids.iter().position(|e| e.as_ref().is_some_and(|(id, _)| *id == queue_id)) {
            return Ok(i);
        }
        let slot = if queue_id == crate::gpu::GFX { Some(0) } else { (1..MAX_QUEUES).find(|&i| ids[i].is_none()) };
        match slot {
            Some(i) if ids[i].is_none() => {
                ids[i] = Some((queue_id, short_name.to_string()));
                Ok(i)
            }
            _ => Err(Stop(name::STOP_QUEUE_TABLE_FULL)),
        }
    }

    /// Snapshot for the replay player after quiescence. Drop the id lock before taking the queue lock.
    /// A reader that has since resumed may no longer have a request. Never poll guest memory here.
    pub(super) fn blocked_wait(&self, queue_id: u32) -> Option<WaitReq> {
        let slot = self.ids.lock().iter().position(|e| e.as_ref().is_some_and(|(id, _)| *id == queue_id))?;
        self.q(slot).waiting
    }

    fn q(&self, slot: usize) -> MutexGuard<'_, Q> {
        self.qs[slot].lock()
    }

    /// The one place every flush and mark pass (and every recording call). Vulkan specification, vkQueueSubmit2 and vkDeviceWaitIdle
    /// "Host Synchronization" (quoted at `gpu::vk::Ctx::wait_idle`): teardown holds every VkQueue's lock while it waits for idle and
    /// then destroys the device, so a submit after teardown began would use a queue of a device being destroyed. Once the process is
    /// shutting down nothing is submitted: the open batch is not closed into a submission and the reader stops by name. Cost: one
    /// relaxed atomic load per call (per flush, mark or recording call, not per command word).
    fn check(&self, q: &Q) -> Result<(), Stop> {
        if let Some(f) = self.fatal.get() {
            return Err(Stop(f));
        }
        if self.host.shutting_down() {
            return Err(Stop(name::STOP_SHUTDOWN));
        }
        match q.dead {
            Some(d) => Err(Stop(d)),
            None => Ok(()),
        }
    }

    /// Marks the process's native submit dead for a device error. Readers see it at their next call into S.
    fn fail(&self, e: BackendError, what: &str, context: std::fmt::Arguments<'_>) {
        let (e, what, result, item) = match e {
            BackendError::Vulkan { api, result, item } => {
                let kind = if result == ash::vk::Result::ERROR_DEVICE_LOST {
                    BackendError::DeviceLost
                } else {
                    BackendError::Failed(api)
                };
                (kind, api, Some(result), item)
            }
            kind => (kind, what, None, None),
        };
        let n = if e == BackendError::DeviceLost {
            name::STOP_DEVICE_LOST
        } else {
            name::STOP_SUBMIT_FAILED
        };
        if self.fatal.set(n).is_ok() {
            use std::fmt::Write as _;
            let mut line = format!("native_frame submit: {what}: {e:?}{context}");
            if let Some(result) = result {
                let _ = write!(line, " result={result:?}");
            }
            if let Some(item) = item {
                let _ = write!(line, " item={item}");
            }
            let _ = write!(line, ": NFRAME STOP name={n}");
            #[cfg(test)]
            let _ = self.failure_line.set(line.clone());
            crate::error!("{line}");
        }
        // A PC engine ends the run on a lost device (Vulkan spec, VK_ERROR_DEVICE_LOST); the process flag makes it once (`hostlife`).
        if e == BackendError::DeviceLost {
            crate::gpu::native_frame::hostlife::device_lost(what);
        }
        self.wake_all();
    }

    fn fail_stop(&self, e: BackendError, what: &str, context: std::fmt::Arguments<'_>) -> Stop {
        self.fail(e, what, context);
        Stop(self.fatal.get().copied().unwrap_or(name::STOP_SUBMIT_FAILED))
    }

    pub fn fatal(&self) -> Option<&'static str> {
        self.fatal.get().copied()
    }

    /// A game thread's hook ends the session by `name` (the live engine's refusal of a CPU read of GPU output): the first name set stays,
    /// every queue's next call into the spine sees it and every waiter wakes.
    pub fn stop_session(&self, name: &'static str) {
        if self.fatal.set(name).is_ok() {
            crate::error!("native_frame submit: NFRAME STOP name={name}");
        }
        self.wake_all();
    }

    fn wake_all(&self) {
        *self.wake.0.lock() += 1;
        self.wake.1.notify_all();
    }

    fn wait_wake(&self, site: usize, fsite: usize, d: Duration) {
        let t = Instant::now();
        {
            let mut g = self.wake.0.lock();
            let seen = *g;
            let _ = self.wake.1.wait_while_for(&mut g, |n| *n == seen, d);
        }
        // The time a calling thread spends blocked, by site (two relaxed adds; the clock is read here because the thread blocks anyway).
        self.wait_ns[site].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        self.wait_n[site].fetch_add(1, Ordering::Relaxed);
        // (And by thread role, for the engine's per-flip statistics.)
        super::flipstats::blocked(fsite, t.elapsed().as_nanos() as u64);
    }

    /// The blocking the spine did so far, by site: (name, blocking calls, nanoseconds blocked). A site is one place a thread of the engine
    /// holds still for the device or another queue (`WAIT_SITES`); not a lock wait (`lockstat`).
    pub fn wait_sites(&self) -> [(&'static str, u64, u64); WAIT_SITES.len()] {
        std::array::from_fn(|i| (WAIT_SITES[i], self.wait_n[i].load(Ordering::Relaxed), self.wait_ns[i].load(Ordering::Relaxed)))
    }

    // -------------------------------------------------------------------------------------------
    // Batches
    // -------------------------------------------------------------------------------------------

    /// Closes the open batch if it holds commands, effects or waits, and assigns its value. (The caller that gives no reason is the graphics
    /// side batch's split in `side.rs`.)
    fn close_open(&self, slot: usize, q: &mut Q) -> u64 {
        self.close_open_why(slot, q, Close::Side)
    }

    /// [`Spine::close_open`] for a caller that names why the batch closes: counted per queue and reason when the batch holds something.
    fn close_open_why(&self, slot: usize, q: &mut Q, why: Close) -> u64 {
        if !q.open.has_work() && q.open.waits == [0; MAX_QUEUES] {
            return q.last_value;
        }
        self.closes[slot][why as usize].fetch_add(1, Ordering::Relaxed);
        if q.open.pool.is_some_and(|p| q.ring[p].batches >= FRAME_BATCH_CAP) {
            self.closes_cap_last[slot].fetch_add(1, Ordering::Relaxed);
        }
        // A live engine's last commands of the batch (images back to their home layout, L3): the command buffer is still open here.
        let receipt = self.reserve_copy_dependency();
        if let (Some(cmd), Some(f)) = (q.open.cmd, self.batch_end.get()) {
            f(slot, cmd);
        }
        q.last_value += 1;
        let v = q.last_value;
        q.open.value = v;
        // The batch's command buffer is ended here, by the thread that closes it: its pool takes the next batch of the frame, which another
        // thread may submit this one meanwhile (`Backend::end_cmd`).
        if let Some(cmd) = q.open.cmd {
            if let Err(e) = self.backend.end_cmd(slot, cmd, v) {
                let s = self.fail_stop(
                    e,
                    "end command buffer backend",
                    format_args!(" slot={slot} timeline=game first_attempted={v} last_attempted={v} prior_accepted={} prior_done={}", q.submitted, q.done),
                );
                q.dead = Some(s.0);
            }
        }
        if let Some(p) = q.open.pool {
            q.ring[p].held = false;
            q.ring[p].last_value = v;
        }
        let b = std::mem::take(&mut q.open);
        q.stats.batches += 1;
        if b.cmd.is_none() {
            q.stats.empty_batches += 1;
        }
        q.closed.push_back(b);
        if let Some(receipt) = receipt {
            let b = q.closed.back().expect("just closed");
            let item = SubmitItem { value: v, cmd: b.cmd, waits: b.waits, bind_wait: b.bind_wait, side_wait: b.side_wait };
            receipt.finish(DepEvent::Close { slot, item });
        }
        v
    }

    /// Submits what is ready: the closed batches' ready prefix in one device call, in value order, and the graphics side batches that follow
    /// a submitted batch (`side`), until neither moves (a side batch waits a submitted batch and the next batch waits the side batch). Returns
    /// whether it made progress.
    fn submit_closed(&self, slot: usize, q: &mut Q) -> Result<bool, Stop> {
        if q.publication.as_ref().is_some_and(|p| p.ready(self)) {
            q.publication = None;
        }
        let mut any = false;
        loop {
            let batches = self.submit_batches(slot, q)?;
            let sides = if q.sides.is_empty() {
                false
            } else {
                // At most one queued batch per side pool. Capture the actual
                // dependencies before the accepted submissions leave the queue.
                let queued: [Option<Side>; RING] = std::array::from_fn(|i| q.sides.get(i).copied());
                let progress = self.submit_sides(slot, q)?;
                for side in queued.into_iter().flatten().take_while(|s| s.value <= q.side_submitted) {
                    q.submitted_side_order.side_batch(slot, &side);
                }
                progress
            };
            if !(batches || sides) {
                return Ok(any);
            }
            any = true;
        }
    }

    /// The closed batches' ready prefix, in one device call. Returns whether it made progress.
    fn submit_batches(&self, slot: usize, q: &mut Q) -> Result<bool, Stop> {
        if q.closed.is_empty() {
            return Ok(false);
        }
        let side_done = q.side_submitted;
        // A batch that waits a sparse bind submits the open bind batch first (its waits are all submitted values, so this never blocks).
        if let Some(need) = q.closed.iter().filter_map(|b| b.bind_wait).max() {
            if self.bind_submitted_a.load(Ordering::SeqCst) < need {
                self.seal_binds()?;
            }
        }
        let ready = |b: &&Batch| {
            b.bind_wait.is_none_or(|v| self.bind_submitted_a.load(Ordering::SeqCst) >= v)
                && b.side_wait.is_none_or(|u| side_done >= u)
                && q.publication.as_ref().is_none_or(|p| b.value <= p.after || p.ready(self))
                && b.waits.iter().enumerate().all(|(w, &v)| v == 0 || self.submitted_a[w].load(Ordering::SeqCst) >= v)
        };
        let mut n = q.closed.iter().take_while(ready).count();
        if n < q.closed.len() {
            // Mark, then look again: a writer that submitted after the first look but read the mask before the mark
            // does not retry this queue, so the second look must see its submit (SeqCst on both sides).
            self.blocked.fetch_or(1 << slot, Ordering::SeqCst);
            n = q.closed.iter().take_while(ready).count();
        }
        if n == q.closed.len() && q.sides.is_empty() {
            self.blocked.fetch_and(!(1 << slot), Ordering::SeqCst);
        }
        let items: Vec<SubmitItem> = q.closed.iter().take(n).map(|b| SubmitItem { value: b.value, cmd: b.cmd, waits: b.waits, bind_wait: b.bind_wait, side_wait: b.side_wait }).collect();
        let Some(last) = items.last() else { return Ok(false) };
        if let Err(e) = self.backend.submit(slot, &items) {
            let s = self.fail_stop(
                e,
                "submit backend",
                format_args!(
                    " slot={slot} timeline=game first_attempted={} last_attempted={} prior_accepted={} prior_done={}",
                    items[0].value, last.value, q.submitted, q.done,
                ),
            );
            q.dead = Some(s.0);
            return Err(s);
        }
        if q.inflight.is_empty() {
            q.last_progress = Instant::now();
            q.stall_flagged = false;
        }
        q.stats.vk_submits += 1;
        q.submitted = last.value;
        // Publish only after vkQueueSubmit2 has returned and released the physical queue's lock.
        self.submitted_a[slot].store(q.submitted, Ordering::SeqCst);
        for b in q.closed.drain(..items.len()) {
            if super::present::validation::ENABLED {
                for effect in &b.effects {
                    if let Effect::PresentCopy { id, recording } = *effect {
                        id.progress(OrderBatch { timeline: Timeline::Queue(slot), value: b.value }, recording, Phase::Submitted);
                    }
                }
            }
            q.inflight.push_back(b);
        }
        self.prune_cpu_waits(slot, q);
        self.advance_submitted(slot, q);
        Ok(true)
    }

    // -------------------------------------------------------------------------------------------
    // Sparse binds (piece prtb3bind; the rule is in `binds`)
    // -------------------------------------------------------------------------------------------

    /// Queues the binds of one change set (the caller's images) for the next `vkQueueBindSparse` batch and returns that batch's value on the bind
    /// timeline (0: nothing to bind, nothing to wait). Binds queued before the batch is submitted join the same batch (two binds in one gap are one
    /// batch). The bind waits the newest value each game queue has submitted; every batch of every queue that is not yet submitted waits the
    /// bind. No CPU wait. Call it from a thread that holds no queue's lock. The batch is submitted by `submit_binds`, by the next `flush` of any queue, or by
    /// the first `submit_closed` that finds a batch waiting it, whichever comes first.
    pub fn queue_bind(&self, images: Vec<binds::ImageBindOp>) -> Result<u64, Stop> {
        let images: Vec<binds::ImageBindOp> = images.into_iter().filter(|i| !i.is_empty()).collect();
        if images.is_empty() {
            return Ok(0);
        }
        if let Some(f) = self.fatal.get() {
            return Err(Stop(f));
        }
        let _form = self.bind_form.lock();
        // The game's own map or unmap of memory an image already used (`ImageBindOp::ordered`): a draw it recorded before the change must run before the
        // bind, but every batch not yet submitted waits the bind (below). So the work recorded so far goes to the device first, the bind waits its values
        // and the batches recorded after it wait the bind: the game's order holds. A creation's or a release's bind needs none of this.
        if images.iter().any(|i| i.ordered) {
            self.submit_recorded_work()?;
        }
        {
            let mut b = self.binds.lock();
            if let Some(open) = b.open.as_mut() {
                open.merge(images);
                return Ok(open.value);
            }
        }
        let value = self.binds.lock().last + 1;
        let mut waits = [0u64; MAX_QUEUES];
        let mut side_waits = [0u64; MAX_QUEUES];
        for (slot, w) in waits.iter_mut().enumerate() {
            let mut q = self.q(slot);
            self.check(&q)?;
            // Under the queue's lock `submitted` is exact: every batch past it is in `closed` or `open` and waits this bind.
            *w = q.submitted;
            // (A graphics side batch (`side`) is a batch of the queue too: the bind waits the ones submitted, the ones not submitted wait the bind.)
            side_waits[slot] = q.side_submitted;
            let receipt = self.reserve_copy_dependency();
            q.open.bind_wait = Some(value);
            for b in q.closed.iter_mut() {
                b.bind_wait = Some(value);
            }
            for sd in q.sides.iter_mut() {
                sd.bind_wait = Some(value);
            }
            if let Some(receipt) = receipt {
                receipt.finish(DepEvent::BindTarget { slot, value, after_game: q.submitted, after_side: q.side_submitted });
            }
        }
        let mut batch = binds::BindBatch { value, waits, side_waits, images: Vec::new() };
        batch.merge(images);
        let mut b = self.binds.lock();
        b.last = value;
        b.open = Some(batch);
        self.bind_open_a.store(true, Ordering::Release);
        Ok(value)
    }

    /// Closes every queue's open batch that holds work and submits the closed batches that are ready (an open bind batch first, since a closed batch may wait
    /// it). Cost: the one lock of each of the eight queues a change set already takes; nothing when no batch holds work. A batch that cannot be submitted yet
    /// (it waits another queue's value that is not submitted) stays closed: it then waits the bind queued next, and the order of its work against the change is
    /// the game's own label order (a game does not unmap what work it has not seen finish still reads).
    fn submit_recorded_work(&self) -> Result<(), Stop> {
        self.seal_binds()?;
        for slot in 0..MAX_QUEUES {
            let mut q = self.q(slot);
            self.check(&q)?;
            if q.open.has_work() {
                self.close_open_why(slot, &mut q, Close::Bind);
            }
            if !q.closed.is_empty() || !q.sides.is_empty() {
                self.submit_closed(slot, &mut q)?;
            }
        }
        Ok(())
    }

    /// Submits the open bind batch now (the end of a change set), then retries the queues that wait for it.
    pub fn submit_binds(&self) -> Result<(), Stop> {
        if self.seal_binds()? {
            self.retry_closed();
        }
        Ok(())
    }

    /// Calls `vkQueueBindSparse` for the open bind batch, if there is one. True when it did.
    fn seal_binds(&self) -> Result<bool, Stop> {
        if !self.bind_open_a.load(Ordering::Acquire) {
            return Ok(false);
        }
        let mut b = self.binds.lock();
        let Some(batch) = b.open.take() else { return Ok(false) };
        self.bind_open_a.store(false, Ordering::Release);
        if let Some(f) = self.fatal.get() {
            return Err(Stop(f));
        }
        if self.host.shutting_down() {
            return Err(Stop(name::STOP_SHUTDOWN));
        }
        if let Err(e) = self.backend.bind_sparse(&batch) {
            binds::log_refused_batch_once(&batch);
            return Err(self.fail_stop(e, "vkQueueBindSparse", format_args!("")));
        }
        self.bind_order.lock().bind_batch(&batch);
        self.bind_submitted_a.store(batch.value, Ordering::SeqCst);
        Ok(true)
    }

    /// The newest bind value the device has executed (what the page pool reads before it reuses a freed page).
    pub fn bind_done(&self) -> u64 {
        self.backend.bind_value().unwrap_or(0)
    }

    /// The replay recorder submits outside the spine and waits on its same bind timeline.
    pub(super) fn replay_bind_wait(&self, waited: u64) -> Result<Option<(ash::vk::Semaphore, u64)>, &'static str> {
        let submitted = self.bind_submitted_a.load(Ordering::Acquire);
        if submitted <= waited {
            return Ok(None);
        }
        let semaphore = self.backend.bind_semaphore().ok_or(name::STOP_DEVICE_SETUP)?;
        Ok(Some((semaphore, submitted)))
    }

    /// Allocates chunk `chunk` of the sparse page pool (`Backend::alloc_chunk`).
    pub fn alloc_bind_chunk(&self, type_index: u32, chunk: u32, bytes: u64) -> bool {
        self.backend.alloc_chunk(type_index, chunk, bytes)
    }

    /// Drops awaited writers that have published their effects.
    fn prune_cpu_waits(&self, slot: usize, q: &mut Q) {
        q.cpu_waits.retain(|p| self.done_a[p.slot].load(Ordering::Acquire) < p.value);
        if q.cpu_waits.is_empty() {
            self.cpu_read_pending.fetch_and(!(1 << slot), Ordering::Release);
        }
    }

    /// A writer's successful submit may unblock queues whose readers have nothing left to record.
    fn retry_closed(&self) {
        let mut progress = true;
        while progress {
            progress = false;
            let mut blocked = self.blocked.load(Ordering::SeqCst);
            while blocked != 0 {
                let slot = blocked.trailing_zeros() as usize;
                blocked &= !(1 << slot);
                let mut q = self.q(slot);
                if self.check(&q).is_err() {
                    return;
                }
                progress |= self.submit_closed(slot, &mut q).unwrap_or(false);
            }
        }
    }

    /// Closes the open batch (if it holds anything) and submits every closed batch; returns the queue's newest value.
    pub fn flush(&self, slot: usize) -> Result<u64, Stop> {
        self.flush_why(slot, Close::Flush)
    }

    /// [`Spine::flush`] for a caller that names why the open batch closes (`Close`).
    fn flush_why(&self, slot: usize, why: Close) -> Result<u64, Stop> {
        let mut q = self.q(slot);
        self.check(&q)?;
        self.close_open_why(slot, &mut q, why);
        self.seal_binds()?;
        self.submit_closed(slot, &mut q)?;
        let last = q.last_value;
        drop(q);
        self.retry_closed();
        Ok(last)
    }

    /// The tick the queue reaches once all work recorded so far is done: closes the open batch, does not submit.
    pub fn mark(&self, slot: usize) -> Result<u64, Stop> {
        let mut q = self.q(slot);
        self.check(&q)?;
        Ok(self.close_open_why(slot, &mut q, Close::Mark))
    }

    /// A packet boundary of the queue's reader: serves another queue's request to submit.
    #[inline]
    pub fn poll_request(&self, slot: usize) -> Result<(), Stop> {
        if let Some(f) = self.fatal.get() {
            return Err(Stop(f));
        }
        if !self.request[slot].load(Ordering::Acquire) || !self.request[slot].swap(false, Ordering::AcqRel) {
            return Ok(());
        }
        self.flush_why(slot, Close::Request)?;
        self.q(slot).stats.request_flushes += 1;
        Ok(())
    }

    /// FLIP: the open batch closes and every closed batch is submitted. Returns the queue's newest value (the flip's tick).
    pub fn at_flip(&self, slot: usize) -> Result<u64, Stop> {
        let last = self.flush_why(slot, Close::Flip)?;
        let start = Instant::now();
        while self.submitted_a[slot].load(Ordering::Acquire) < last {
            if let Some(f) = self.fatal.get() {
                return Err(Stop(f));
            }
            if self.host.shutting_down() || start.elapsed() >= self.cfg.gpu_stall {
                return Err(Stop(name::WAIT_NATIVE_LABEL));
            }
            self.wait_wake(SITE_AT_FLIP, super::flipstats::SITE_AT_FLIP, Duration::from_millis(1));
        }
        self.flips.fetch_add(1, Ordering::AcqRel);
        Ok(last)
    }

    /// The reader's call before it blocks in a wait that is not a label wait (flip queue, display buffer, REWIND).
    pub fn before_block(&self, slot: usize) -> Result<(), Stop> {
        self.flush_why(slot, Close::Block).map(|_| ())
    }

    // -------------------------------------------------------------------------------------------
    // Effects
    // -------------------------------------------------------------------------------------------

    /// Whether WRITE_DATA words of `slot` made now wait for the queue (pending effects, recorded GPU work of a live engine, a
    /// wait): else they are written at once. A live engine records GPU work behind these words' queue: written at once they
    /// would reach memory ahead of work recorded before them (a label before the work it follows), so they wait for that work too.
    fn words_defer(&self, slot: usize, q: &Q) -> bool {
        let has_wait = |b: &Batch| b.waits.iter().enumerate().any(|(w, &v)| v != 0 && self.done_a[w].load(Ordering::Acquire) < v);
        let gpu_ahead = self.live.load(Ordering::Acquire) && (q.open.cmd.is_some() || q.last_value > self.done_a[slot].load(Ordering::Acquire));
        q.pending != 0
            || gpu_ahead
            || has_wait(&q.open)
            || q.closed.iter().chain(&q.inflight).chain(q.publishing.iter().flat_map(|bs| bs.iter())).any(has_wait)
    }

    /// Whether words written now would be deferred (a live engine then puts them in the queue's command stream).
    pub fn would_defer_words(&self, slot: usize) -> bool {
        let q = self.q(slot);
        self.words_defer(slot, &q)
    }

    /// Whether a CPU effect of the queue that has not published yet (a label of a RELEASE_MEM, words the stream did not take)
    /// writes one of `words`: the CPU's write reaches memory when its batch is done, so a stream write of a later word to
    /// the same address could land before it and be undone. Such words keep the CPU effect (the stream does not write them).
    pub fn cpu_effect_over(&self, slot: usize, words: &[(u64, u32)]) -> bool {
        self.pend.overlaps_words(slot, words)
    }

    /// Books words that the queue's command stream has just recorded (the open batch holds that command buffer): the
    /// stream is their only writer, so the effect writes nothing at completion. Returns the batch value they complete at.
    pub fn book_stream_words(&self, slot: usize, words: Vec<(u64, u32)>, label: Option<(u64, u64, bool)>) -> Result<u64, Stop> {
        let mut q = self.q(slot);
        self.check(&q)?;
        debug_assert!(q.open.cmd.is_some(), "stream words are booked behind the command that wrote them");
        q.stats.data_deferred += 1;
        q.pending += 1;
        let rseq = self.next_rseq();
        q.open.push_effect(Effect::Words { words, label, gpu: true, note: false }, rseq);
        let value = q.last_value + 1;
        let own = BatchPoint { slot, value };
        if !q.cpu_waits.contains(&own) {
            q.cpu_waits.push(own);
            self.cpu_read_pending.fetch_or(1 << slot, Ordering::Release);
        }
        Ok(value)
    }

    /// WRITE_DATA words to memory. Written at once when no effect of the queue is pending ahead of them and no wait
    /// ahead of them is still open (a wait whose writer has published is already met); else they join an effect list in
    /// order: the open batch's, or (open batch empty) the newest closed or in-flight batch's. A deferred write is a CPU
    /// read wait of its own queue: `before_cpu_read` on its words holds until the batch has published.
    ///
    /// The value of the batch whose effect list took the words (None: written at once): the words reach memory when that
    /// batch is done, and a live consumer reads them from its overlay until then (`live.rs`).
    pub fn write_words(&self, slot: usize, words: Vec<(u64, u32)>, label: Option<(u64, u64, bool)>) -> Result<Option<u64>, Stop> {
        self.write_words_noted(slot, words, label, false)
    }

    /// `write_words` of the data words of a bulk packet when `note`: the host is told of the run after the write.
    pub fn write_words_noted(&self, slot: usize, words: Vec<(u64, u32)>, label: Option<(u64, u64, bool)>, note: bool) -> Result<Option<u64>, Stop> {
        let mut q = self.q(slot);
        self.check(&q)?;
        let e = Effect::Words { words, label, gpu: false, note };
        if !self.words_defer(slot, &q) {
            q.stats.data_at_once += 1;
            drop(q);
            let mut acc = QStats::default();
            let rseq = label.map_or(0, |_| self.next_rseq());
            self.run_plain(slot, 0, &e, rseq, &mut acc);
            self.q(slot).stats.add(&acc);
            return Ok(None);
        }
        q.stats.data_deferred += 1;
        q.pending += 1;
        let open_empty = !q.open.has_work() && q.open.waits == [0; MAX_QUEUES];
        let rseq = self.next_rseq();
        let ranges = pending::cpu_ranges(&e);
        let (value, at) = if open_empty && !q.closed.is_empty() {
            let b = q.closed.back_mut().unwrap();
            b.push_effect(e, rseq);
            (b.value, b.effects.len())
        } else if open_empty && !q.inflight.is_empty() {
            let b = q.inflight.back_mut().unwrap();
            b.push_effect(e, rseq);
            (b.value, b.effects.len())
        } else {
            q.open.push_effect(e, rseq);
            (q.last_value + 1, q.open.effects.len())
        };
        self.pend.note(slot, value, at, &ranges, pending::CpuEffect::DeferredWord);
        let own = BatchPoint { slot, value };
        if !q.cpu_waits.contains(&own) {
            q.cpu_waits.push(own);
            self.cpu_read_pending.fetch_or(1 << slot, Ordering::Release);
        }
        Ok(Some(value))
    }

    /// An effect that runs once everything the queue has recorded so far is done (a flip's video-out ticket): attached to the open batch when it
    /// holds work (the flip closes it next), else to the newest closed or in-flight batch (no batch of its own), else, when the queue is idle, not
    /// attached: Ok(false), the caller runs it at once. Costs a lock of the queue and one effect.
    pub fn after_recorded(&self, slot: usize, e: Effect) -> Result<bool, Stop> {
        self.release_parked(slot)?;
        let mut q = self.q(slot);
        self.check(&q)?;
        let open_empty = !q.open.has_work() && q.open.waits == [0; MAX_QUEUES];
        if open_empty && q.last_value <= self.done_a[slot].load(Ordering::Acquire) {
            return Ok(false);
        }
        q.pending += 1;
        let rseq = self.next_rseq();
        let ranges = pending::cpu_ranges(&e);
        let kind = pending::CpuEffect::of(&e, false);
        if open_empty && !q.closed.is_empty() {
            let b = q.closed.back_mut().unwrap();
            b.push_effect(e, rseq);
            self.pend.note(slot, b.value, b.effects.len(), &ranges, kind);
        } else if open_empty && !q.inflight.is_empty() {
            let b = q.inflight.back_mut().unwrap();
            b.push_effect(e, rseq);
            self.pend.note(slot, b.value, b.effects.len(), &ranges, kind);
        } else {
            q.open.push_effect(e, rseq);
            self.pend.note(slot, q.last_value + 1, q.open.effects.len(), &ranges, kind);
            if open_empty {
                // Only a batch that is being published holds the work: the effect rides a batch of its own after it.
                self.close_open_why(slot, &mut q, Close::Effect);
            }
        }
        Ok(true)
    }

    /// RELEASE_MEM end-of-pipe effects (label, stamp, interrupt, in this order): attached to the open batch, which closes
    /// at once (an end-of-pipe label closes its batch; an empty batch is legal). Returns the batch's value. Submitted
    /// at the end of the game submission, before a wait, at FLIP or on request.
    pub fn release(&self, slot: usize, effects: Vec<Effect>) -> Result<u64, Stop> {
        self.release_parked(slot)?;
        let mut q = self.q(slot);
        self.check(&q)?;
        q.pending += effects.len() as u64;
        let rseq = self.next_rseq();
        for e in effects {
            let ranges = pending::cpu_ranges(&e);
            let kind = pending::CpuEffect::of(&e, true);
            q.open.push_effect(e, rseq);
            self.pend.note(slot, q.last_value + 1, q.open.effects.len(), &ranges, kind);
        }
        Ok(self.close_open_why(slot, &mut q, Close::Release))
    }

    /// COPY_DATA or DMA_DATA run by the reader at once: counted when an effect of the queue is pending (INFO).
    pub fn note_copy(&self, slot: usize) {
        let mut q = self.q(slot);
        if q.pending != 0 {
            q.stats.copy_past_effect += 1;
        }
    }

    /// A draw or dispatch was decoded in game submission `index` and not run: `complete_writes` stays below it.
    #[inline]
    pub fn note_unrun_writer(&self, slot: usize, index: u64) {
        if self.unrun[slot].load(Ordering::Relaxed) == 0 {
            let _ = self.unrun[slot].compare_exchange(0, index.max(1), Ordering::AcqRel, Ordering::Relaxed);
        }
    }

    /// An effect that needs no timeline check (WRITE_DATA words).
    fn run_plain(&self, slot: usize, batch: u64, e: &Effect, rseq: u64, acc: &mut QStats) {
        if let Effect::Words { words, label, gpu, note } = e {
            for &(a, v) in words {
                if !*gpu {
                    self.host.wr32(a, v);
                }
                // (`DS_HEAP_PROBE`: a frame-done word among them is named; a relaxed flag read when off.)
                crate::heapprobe::word_write(crate::heapprobe::WordStage::Written { gpu: *gpu }, a, v.into(), slot, batch);
                if batch != 0 && label.is_none_or(|(base, _, _)| base != a) {
                    self.hist_note_batch(slot, batch, a, v.into(), false, rseq, acc);
                }
            }
            if let Some((a, v, wide)) = *label {
                self.hist_note_batch(slot, batch, a, v, wide, rseq, acc);
                if wide && batch == 0 {
                    self.hist_note_batch(slot, batch, a + 4, v >> 32, false, rseq, acc);
                }
                acc.label_writes += 1;
            }
            // The words the CPU wrote: one event for the run, after the last of them (the words are consecutive, or all at one
            // address when the packet has no increment). A bulk packet's run is an event; any other words (a label: one dword, a
            // 64-bit pair, a COPY_DATA immediate, a constant-destination DMA_DATA dword) ask the table cheaply (`note_cpu_label`).
            if !*gpu {
                if let (Some(lo), Some(hi)) = (words.iter().map(|w| w.0).min(), words.iter().map(|w| w.0).max()) {
                    if *note {
                        self.host.note_cpu_write(lo, hi + 4 - lo);
                    } else {
                        self.host.note_cpu_label(lo, hi + 4 - lo);
                    }
                }
            }
        }
    }

    fn hist_note_batch(&self, slot: usize, batch: u64, addr: u64, value: u64, wide: bool, rseq: u64, acc: &mut QStats) {
        let mut g = self.hist.lock();
        if !g.contains_key(&addr) && g.len() >= HISTORY_CAP {
            acc.history_full += 1;
            self.pend_hist_full(slot);
            return;
        }
        let h = g.entry(addr).or_default();
        h.writers |= 1 << slot;
        if h.last.is_some_and(|l| value < l) {
            acc.label_value_backstep += 1;
        }
        h.last = Some(value);
        h.last_batch = (batch != 0).then_some(BatchPoint { slot, value: batch });
        h.recent[h.n % HIST_DEPTH] = Written { value, wide, rseq, slot };
        h.n += 1;
    }

    // -------------------------------------------------------------------------------------------
    // Game submissions and complete_through
    // -------------------------------------------------------------------------------------------

    /// The reader finished game submission `index`. `read_ok` false: the reader stopped inside it (a buffer it could not
    /// read): complete_through never passes it. Closes the open batch if it holds anything and submits everything.
    pub fn end_submission(&self, slot: usize, index: u64, read_ok: bool) -> Result<(), Stop> {
        let mut q = self.q(slot);
        self.check(&q)?;
        self.close_open_why(slot, &mut q, Close::Submission);
        self.submit_closed(slot, &mut q)?;
        q.stats.subs_read += 1;
        if !read_ok {
            let receipt = self.reserve_copy_dependency();
            q.stopped = true;
            if let Some(receipt) = receipt {
                receipt.finish(DepEvent::QueueStopped { slot });
            }
        }
        if !q.stopped {
            let v = q.last_value;
            q.pending_subs.push_back((index, v));
            self.advance_submitted(slot, &mut q);
        }
        drop(q);
        self.retry_closed();
        Ok(())
    }

    fn advance_submitted(&self, slot: usize, q: &mut Q) {
        while q.pending_subs.front().is_some_and(|&(_, v)| v <= q.submitted) {
            q.subs.push_back(q.pending_subs.pop_front().unwrap());
            q.stats.subs_submitted += 1;
        }
        self.advance_ct(slot, q);
    }

    fn advance_ct(&self, slot: usize, q: &mut Q) {
        while let Some(&(i, v)) = q.subs.front() {
            if v > q.done {
                break;
            }
            self.ct[slot].fetch_max(i, Ordering::AcqRel);
            q.subs.pop_front();
        }
    }

    /// The newest game submission of the queue whose GPU work is done and whose effects have all run; Err: why it is refused.
    pub fn complete_through(&self, slot: usize) -> Result<u64, &'static str> {
        if let Some(f) = self.fatal.get() {
            return Err(f);
        }
        if self.q(slot).stopped {
            return Err(name::REFUSED_READER_STOPPED);
        }
        Ok(self.ct[slot].load(Ordering::Acquire))
    }

    /// `complete_through` capped before the first submission holding a decoded writer native did not run (0 when refused).
    pub fn complete_writes(&self, slot: usize) -> u64 {
        let ct = self.complete_through(slot).unwrap_or(0);
        match self.unrun[slot].load(Ordering::Acquire) {
            0 => ct,
            first => ct.min(first - 1),
        }
    }

    // -------------------------------------------------------------------------------------------
    // Live consumers (M3): what the record-time consumers and the game's CPU hooks ask of the queue
    // -------------------------------------------------------------------------------------------

    /// The value the open batch of `slot` signals when it closes (what a command recorded now completes at).
    pub fn open_value(&self, slot: usize) -> u64 {
        self.q(slot).last_value + 1
    }

    /// The signal of the slot's sole open graphics-side recording. The
    /// recorder calls this after side_split and side_cmd, before issuing work
    /// or reserving outputs. It must verify the value returned by queue_side
    /// before publishing those outputs.
    pub(crate) fn side_recording_batch(
        &self, slot: usize, pool: usize, after: u64,
    ) -> Result<OrderBatch, Stop> {
        let mut q = self.qs.get(slot).ok_or(Stop(waits::MISSING_BATCH))?.lock();
        self.check(&q)?;
        if after != q.last_value
            || !q.side_ring.get(pool).is_some_and(|pool| pool.held)
            || q.side_ring.iter().filter(|pool| pool.held).count() != 1
        {
            return Err(Stop(waits::MISSING_BATCH));
        }
        let value = q.side_last.checked_add(1).ok_or(Stop(waits::MISSING_BATCH))?;
        q.side_recording = Some(SideRecording { pool, after, value });
        Ok(OrderBatch { timeline: Timeline::GraphicsSide(slot), value })
    }

    /// Read the registered side identity without reopening a reservation.
    pub(super) fn active_side_recording(&self, batch: OrderBatch, pool: usize, after: u64) -> Result<(), Stop> {
        let Timeline::GraphicsSide(slot) = batch.timeline else { return Err(Stop(waits::MISSING_BATCH)) };
        let q = self.qs.get(slot).ok_or(Stop(waits::MISSING_BATCH))?.lock();
        self.check(&q)?;
        q.recording_side().filter(|side| side.pool == pool && side.after == after && side.value == batch.value)
            .map(|_| ()).ok_or(Stop(waits::MISSING_BATCH))
    }

    /// The newest batch value that holds anything recorded on `slot` so far (the open batch's, when it holds work): the queue has
    /// finished all it has recorded once `done_value` reaches it.
    pub fn recorded_through(&self, slot: usize) -> u64 {
        let q = self.q(slot);
        if q.open.has_work() { q.last_value + 1 } else { q.last_value }
    }

    pub(super) fn submitted_through(&self, slot: usize) -> u64 {
        self.submitted_a[slot].load(Ordering::Acquire)
    }

    /// The queue's newest batch whose work is done and whose effects have been published.
    #[inline]
    pub fn done_value(&self, slot: usize) -> u64 {
        self.done_a[slot].load(Ordering::Acquire)
    }

    /// Whether the queue holds recorded GPU work that is not done: a command buffer in the open batch, or a closed or
    /// submitted batch whose value is not done yet.
    pub fn holds_work(&self, slot: usize) -> bool {
        let q = self.q(slot);
        q.open.cmd.is_some() || q.open.side_wait.is_some() || !q.sides.is_empty() || q.last_value > self.done_a[slot].load(Ordering::Acquire)
    }

    /// Asks the queue's reader to submit what it holds at its next packet boundary (as another queue's waiter does), and
    /// wakes the completion thread. For a thread that is not the queue's reader.
    pub fn request_flush(&self, slot: usize) {
        self.request[slot].store(true, Ordering::Release);
        self.wake_all();
    }

    /// Holds the calling thread (not the queue's reader) until batch `value` of `slot` is done and its effects are
    /// published, at most `timeout`. True: done. Does not submit: ask for that first (`request_flush`).
    pub fn wait_done(&self, slot: usize, value: u64, timeout: Duration) -> bool {
        self.wait_done_at(slot, value, timeout, super::flipstats::SITE_DONE_OTHER)
    }

    /// [`Spine::wait_done`], with the `flipstats` site the blocked time is booked at (who is waiting: the draw ring, a CPU read, other).
    pub fn wait_done_at(&self, slot: usize, value: u64, timeout: Duration, fsite: usize) -> bool {
        let start = Instant::now();
        while self.done_a[slot].load(Ordering::Acquire) < value {
            if self.fatal.get().is_some() || self.host.shutting_down() || start.elapsed() >= timeout {
                return false;
            }
            self.wait_wake(SITE_DONE, fsite, Duration::from_micros(500));
        }
        true
    }

    // -------------------------------------------------------------------------------------------
    // Command pools
    // -------------------------------------------------------------------------------------------

    /// The open batch's command buffer, begun (one per batch). The queue records the batches of a frame (the flips the spine has seen stay the
    /// same, up to `FRAME_BATCH_CAP` batches) from one pool of its frame ring, and takes the next pool for the next frame: one that holds no
    /// batch the device has not finished, reset first. With every pool holding such a frame (the frames in flight limit) it submits what is
    /// closed and waits for the oldest frame's newest batch to be done, then refuses `ring_full_timeout` after `cfg.ring_full`. The time it
    /// waits is booked to the queue slot the oldest held batch waits on (`ring_full_row`).
    pub fn open_cmd(&self, slot: usize) -> Result<CmdId, Stop> {
        self.open_cmd_new(slot).map(|(c, _)| c)
    }

    /// [`Spine::open_cmd`], and whether the command buffer was begun by this call (a batch's first call). A pool's
    /// buffer handles come back after a reset, so a handle seen twice does not mean one batch.
    pub fn open_cmd_new(&self, slot: usize) -> Result<(CmdId, bool), Stop> {
        self.open_cmd_batch(slot).map(|(c, _, fresh)| (c, fresh))
    }

    /// [`Spine::open_cmd_new`], and the open batch's timeline value (`open_value`: another number for each batch that has a command buffer,
    /// so a recorder knows a batch is new even when a same-queue wait began it, and a pooled buffer keeps its handle across batches).
    pub fn open_cmd_batch(&self, slot: usize) -> Result<(CmdId, u64, bool), Stop> {
        // An order parked behind a reader's label wait whose batch is submitted now is a device wait for the work recorded from here on.
        self.release_parked(slot)?;
        let start = Instant::now();
        let mut flushed = false;
        // The reader counts as a waiter in the wait graph (`wait_cycle`) from its first wait for a pool until it leaves this call.
        let mut held: Option<RingHeld<'_>> = None;
        loop {
            let mut q = self.q(slot);
            self.check(&q)?;
            if let Some(c) = q.open.cmd {
                return Ok((c, q.last_value + 1, false));
            }
            let flips = self.flips.load(Ordering::Acquire);
            // The frame's own pool first (no reset: its batches may still be recording or running); else a pool for a new frame.
            let (picked, new_frame) = match q.frame_pool(flips) {
                Some(p) => (Some(p), false),
                None => (q.free_pool(), true),
            };
            if let Some(p) = picked {
                let fail_recording = |e, what| {
                    let item = q.last_value + 1;
                    self.fail_stop(
                        e,
                        what,
                        format_args!(
                            " slot={slot} timeline=game first_attempted={item} last_attempted={item} prior_accepted={} prior_done={} item={item}",
                            q.submitted, q.done,
                        ),
                    )
                };
                if new_frame && q.ring[p].used {
                    self.backend.reset_pool(slot, p).map_err(|e| fail_recording(e, "vkResetCommandPool"))?;
                }
                let c = self.backend.begin_cmd(slot, p).map_err(|e| fail_recording(e, "begin command buffer backend"))?;
                if new_frame {
                    // (A frame that ended at the cap, not at a flip, is counted apart.)
                    if q.cur.is_some_and(|cur| q.ring[cur].flip == flips && q.ring[cur].batches >= FRAME_BATCH_CAP) {
                        self.frames_capped.fetch_add(1, Ordering::Relaxed);
                    }
                    self.frames_begun.fetch_add(1, Ordering::Relaxed);
                    q.ring[p] = FramePool { used: true, held: true, last_value: 0, batches: 1, flip: flips };
                    q.cur = Some(p);
                } else {
                    q.ring[p].held = true;
                    q.ring[p].batches += 1;
                }
                let receipt = self.reserve_copy_dependency();
                q.open.cmd = Some(c);
                q.open.pool = Some(p);
                if let Some(f) = self.batch_begin.get() {
                    f(slot, c, q.last_value + 1);
                }
                if let Some(receipt) = receipt {
                    receipt.finish(DepEvent::OpenCmd {
                        slot, value: q.last_value + 1, cmd: c, begin_hook: self.batch_begin.get().is_some(),
                    });
                }
                return Ok((c, q.last_value + 1, true));
            }
            if !flushed {
                // Closed batches hold pools until they are submitted and done: submit them first.
                self.submit_closed(slot, &mut q)?;
                flushed = true;
                drop(q);
                self.retry_closed();
                continue;
            }
            if start.elapsed() >= self.cfg.ring_full {
                q.stats.t_ring_full += 1;
                return Err(Stop(name::RING_FULL_TIMEOUT));
            }
            let blocker = self.ring_full_blocker(slot, &q);
            drop(q);
            if held.is_none() {
                held = Some(RingHeld::new(self, slot));
            }
            let began = Instant::now();
            self.wait_wake(SITE_RING_FULL, super::flipstats::SITE_RING_FULL, Duration::from_millis(1));
            self.ring_full_ns[slot][blocker].fetch_add(began.elapsed().as_nanos() as u64, Ordering::Relaxed);
            self.ring_full_n[slot][blocker].fetch_add(1, Ordering::Relaxed);
        }
    }

    /// The queue slot the reader of `slot` is held up by while it waits for a pool: the oldest held batch (the newest batch of the oldest frame
    /// not yet done) is waiting on the queue that is furthest behind what it needs (`blocker_slot`); with no such queue, or when the batch is
    /// already being published, the reader waits for the queue's own GPU work and the slot is its own.
    fn ring_full_blocker(&self, slot: usize, q: &Q) -> usize {
        let Some(value) = q.oldest_pool_value() else { return slot };
        let Some(b) = q.inflight.iter().chain(q.closed.iter()).find(|b| b.value == value) else { return slot };
        let done: [u64; MAX_QUEUES] = std::array::from_fn(|w| self.done_a[w].load(Ordering::Acquire));
        blocker_slot(slot, &b.waits, &done)
    }

    /// The ring-full time so far as row text: per waiting queue, per queue slot it was held up by, the milliseconds and the polls (a poll is one
    /// 1 ms wait), then the frames begun and how many ended at `FRAME_BATCH_CAP`. Empty parts are left out.
    pub fn ring_full_row(&self) -> String {
        let mut s = String::new();
        for waiter in 0..MAX_QUEUES {
            for on in 0..MAX_QUEUES {
                let (ns, n) = (self.ring_full_ns[waiter][on].load(Ordering::Relaxed), self.ring_full_n[waiter][on].load(Ordering::Relaxed));
                if n != 0 {
                    s.push_str(&format!(" ring_full_q{waiter}_on_q{on}_ms={:.1} ring_full_q{waiter}_on_q{on}_polls={n}", ns as f64 / 1e6));
                }
            }
        }
        s.push_str(&format!(" frames_begun={} frames_capped={}", self.frames_begun.load(Ordering::Relaxed), self.frames_capped.load(Ordering::Relaxed)));
        s
    }

    /// The batches closed so far as row text: per queue and reason (`Close`) the count (`closes_q<n>_<reason>=`), per queue the batches that were
    /// the last their frame pool takes (`closes_q<n>_frame_cap_last=`, also counted under their reason), then the cross-queue orders made after a
    /// refused or unknown writer (`order_gpu`: a device wait now, `order_parked`: held on the CPU side behind a reader's label wait,
    /// `order_released`: parked ones that became a device wait) and the readers held for a pool now. Empty parts are left out.
    pub fn close_and_order_row(&self) -> String {
        let mut s = String::new();
        for slot in 0..MAX_QUEUES {
            for (r, name) in CLOSE_NAMES.iter().enumerate() {
                let n = self.closes[slot][r].load(Ordering::Relaxed);
                if n != 0 {
                    s.push_str(&format!(" closes_q{slot}_{name}={n}"));
                }
            }
            let n = self.closes_cap_last[slot].load(Ordering::Relaxed);
            if n != 0 {
                s.push_str(&format!(" closes_q{slot}_frame_cap_last={n}"));
            }
        }
        s.push_str(&format!(
            " order_gpu={} order_parked={} order_released={}",
            self.orders_gpu.load(Ordering::Relaxed),
            self.orders_parked.load(Ordering::Relaxed),
            self.orders_released.load(Ordering::Relaxed)
        ));
        s
    }

    /// The ring-full nanoseconds booked by waiting queue `waiter` to blocking slot `on` (the tests and the rows read it).
    pub fn ring_full_ns_on(&self, waiter: usize, on: usize) -> u64 {
        self.ring_full_ns[waiter][on].load(Ordering::Relaxed)
    }

    // -------------------------------------------------------------------------------------------
    // Completion
    // -------------------------------------------------------------------------------------------

    /// One pass over the queues: runs the effects of every batch whose value the timeline has passed. `now` is when
    /// the pass was observed (label latency counts from it).
    pub fn step(&self, now: Instant) {
        self.retry_closed();
        for slot in 0..MAX_QUEUES {
            self.step_queue::<false>(slot, now, u64::MAX);
        }
        // A newly published label can be the last dependency. Retry before
        // sleeping on timelines, even when the reader has no further work.
        self.retry_closed();
    }

    /// Submit the ready prefix. Close an open batch only if both its value
    /// and command buffer belong to this producer. Do not flush a later batch.
    pub(super) fn submit_pair_source(&self, slot: usize, target: u64, cmd: Option<CmdId>) -> Result<Option<u64>, Stop> {
        let mut q = self.q(slot);
        self.check(&q)?;
        if q.stopped || target == 0 { return Ok(None); }
        if target <= q.submitted { return Ok(Some(target)); }
        if target > q.last_value {
            if target != q.last_value + 1 || cmd.is_none() || q.open.cmd != cmd { return Ok(None); }
            // Avoid introducing a pool wait when the command resumes: the frame's pool takes the next batch, or a pool of the ring is free.
            if q.frame_pool(self.flips.load(Ordering::Acquire)).is_none() && q.free_pool().is_none() { return Ok(None); }
            self.close_open_why(slot, &mut q, Close::Pair);
        }
        let progress = self.submit_closed(slot, &mut q)?;
        drop(q);
        if progress { self.retry_closed(); }
        Ok(Some(target))
    }

    /// The issuing reader can hold recorder and image locks. It may retire a
    /// prefix whose effects are book-only stream words (`Effect::book_only`).
    /// Never write memory from an effect or invoke host callbacks on this path.
    pub(super) fn poll_pair_source(&self, slot: usize, target: u64) -> Result<bool, Stop> {
        self.check(&self.q(slot))?;
        if self.done_value(slot) < target && target <= self.submitted_through(slot) {
            self.step_queue::<true>(slot, Instant::now(), target);
            self.check(&self.q(slot))?;
        }
        Ok(self.done_value(slot) >= target)
    }

    /// One bounded wait for a submitted scalar producer. The recorder can
    /// hold the image lock. A prefix with CPU-written effects or callbacks, a
    /// pending publication or another queue to advance must run through normal
    /// submission. Book-only stream words do not block it.
    pub(super) fn finish_pair_source(&self, slot: usize, target: u64) -> Result<(bool, &'static str), Stop> {
        self.finish_pair_with_budget(slot, target, Duration::from_millis(2))
    }

    fn finish_pair_with_budget(&self, slot: usize, target: u64, budget: Duration) -> Result<(bool, &'static str), Stop> {
        if target == 0 { return Ok((false, "zero_target")); }
        if self.poll_pair_source(slot, target)? { return Ok((true, "retired")); }
        let deferred = {
            let q = self.q(slot);
            self.check(&q)?;
            if q.done >= target { return Ok((true, "retired")); }
            if q.stopped { return Ok((false, "stopped")); }
            if target > q.submitted { return Ok((false, "unsubmitted")); }
            if q.publishing.is_some() {
                Some("publishing")
            } else {
                let mut latest = q.done;
                let mut effects = false;
                for b in q.inflight.iter().take_while(|b| b.value <= target) {
                    if !b.waits.iter().enumerate().all(|(w, &v)| {
                        v == 0 || self.done_a[w].load(Ordering::Acquire) >= v
                    }) { return Ok((false, "other_queue")); }
                    effects |= !b.effects.iter().all(Effect::book_only);
                    latest = b.value;
                }
                if latest != target { return Ok((false, "missing_prefix")); }
                effects.then_some("effects")
            }
        };
        if let Some(pending) = deferred {
            // The completion worker is already waiting for the next submitted value on each timeline.
            // Give it this one wait, with no queue lock held. The recording thread must never step
            // CPU effects itself. done_a advances only after the normal worker published those effects.
            let _ = self.wait_done(slot, target, budget);
            let q = self.q(slot);
            self.check(&q)?;
            return Ok(if q.done >= target { (true, "retired_by_worker") } else { (false, pending) });
        }
        // Wait without a queue lock. Success includes timeout. Publication,
        // source epochs and the selector check still gate every word.
        if let Err(e) = self.backend.wait_any(&[(slot, target)], budget) {
            self.fail(e, "vkWaitSemaphores", format_args!(" pair slot={slot} value={target}"));
        }
        let done = self.poll_pair_source(slot, target)?;
        Ok((done, if done { "retired_after_wait" } else { "pending_after_wait" }))
    }

    fn step_queue<const READER: bool>(&self, slot: usize, now: Instant, target: u64) {
        if self.q(slot).inflight.is_empty() {
            return;
        }
        let reached = match self.backend.value(slot) {
            Ok(v) => v,
            Err(e) => {
                self.fail(e, "vkGetSemaphoreCounterValue", format_args!(" slot={slot} timeline=game"));
                return;
            }
        };
        let run = {
            let mut q = self.q(slot);
            if q.publishing.is_some() {
                return;
            }
            if reached > q.seen_reached {
                q.seen_reached = reached;
                q.last_progress = now;
                q.stall_flagged = false;
            } else if !q.stall_flagged && now.saturating_duration_since(q.last_progress) >= self.cfg.progress_stall {
                q.stall_flagged = true;
                q.stats.gpu_stall += 1;
                warn_rows(&format!("NFRAME WAIT slot={slot} gpu_stall=1 in_flight={} reached={reached} submitted={}", q.inflight.len(), q.submitted));
            }
            let mut run = Vec::new();
            while q.inflight.front().is_some_and(|b| {
                (!READER || (b.value <= target && b.effects.iter().all(Effect::book_only)))
                    && b.value <= reached && b.waits.iter().enumerate().all(|(w, &v)| v == 0 || self.done_a[w].load(Ordering::Acquire) >= v)
            }) {
                run.push(q.inflight.pop_front().unwrap());
            }
            if run.is_empty() {
                return;
            }
            let run = Arc::new(run);
            q.publishing = Some(Arc::clone(&run));
            run
        };
        let mut acc = QStats::default();
        if let Some(last_eop) = run.iter().rev().find(|b| b.effects.iter().any(Effect::end_of_pipe)) {
            // One monotonic counter proof covers the whole prefix. If it
            // regressed, no effect from this attempt may escape to the host.
            match self.backend.value(slot) {
                Ok(v) if v >= last_eop.value => {}
                Ok(v) => {
                    for b in run.iter().filter(|b| b.value > v) {
                        for e in b.effects.iter().filter(|e| e.end_of_pipe()) {
                            acc.label_before_complete += 1;
                            crate::error!("native_frame submit: label_before_complete: slot {slot} batch {} counter {v}: {e:?}", b.value);
                        }
                    }
                    let mut q = self.q(slot);
                    q.publishing = None;
                    let batches = Arc::into_inner(run).expect("publication owned by the queue and completion worker");
                    for batch in batches.into_iter().rev() {
                        q.inflight.push_front(batch);
                    }
                    q.stats.add(&acc);
                    return;
                }
                Err(e) => {
                    self.fail(e, "vkGetSemaphoreCounterValue", format_args!(" slot={slot} timeline=game"));
                    self.q(slot).publishing = None;
                    return;
                }
            }
        }
        let mut effects = 0u64;
        for b in run.iter() {
            effects += b.effects.len() as u64;
            for (i, e) in b.effects.iter().enumerate() {
                self.run_effect(slot, b.value, e, b.rseqs.get(i).copied().unwrap_or(0), now, &mut acc);
            }
        }
        let last = run.last().map_or(0, |b| b.value);
        {
            let mut q = self.q(slot);
            for batch in run.iter() {
                q.retired_order.game_batch(slot, batch);
                if let Some(cmd) = batch.cmd {
                    super::gamestamp::retire(slot, cmd);
                }
            }
            q.done = q.done.max(last);
            // Pair with the blocked mask and the second readiness check in both submit paths.
            self.done_a[slot].fetch_max(q.done, Ordering::SeqCst);
            q.publishing = None;
            q.pending = q.pending.saturating_sub(effects);
            self.pend.retire(slot, last);
            q.stats.add(&acc);
            self.advance_ct(slot, &mut q);
            self.wake_all();
        }
        super::live::arena_progress_published(self, slot, last);
    }

    fn run_effect(&self, slot: usize, batch: u64, e: &Effect, rseq: u64, observed: Instant, acc: &mut QStats) {
        let late = |acc: &mut QStats| {
            let us = Instant::now().saturating_duration_since(observed).as_micros() as u64;
            acc.lat[lat_bucket(us)] += 1;
        };
        match e {
            Effect::Words { .. } => self.run_plain(slot, batch, e, rseq, acc),
            Effect::Label { addr, value, wide } => {
                if *wide {
                    self.host.wr64(*addr, *value);
                } else {
                    self.host.wr32(*addr, *value as u32);
                }
                self.host.note_cpu_label(*addr, if *wide { 8 } else { 4 });
                let v = if *wide { *value } else { *value as u32 as u64 };
                crate::heapprobe::word_write(crate::heapprobe::WordStage::Written { gpu: false }, *addr, v, slot, batch);
                self.hist_note_batch(slot, batch, *addr, v, *wide, rseq, acc);
                if *wide {
                    self.hist_note_batch(slot, batch, *addr + 4, v >> 32, false, rseq, acc);
                }
                acc.label_writes += 1;
                late(acc);
            }
            Effect::Stamp { addr, at, wide } => {
                // (A stamp not available is counted by `gamestamp` and not written.)
                if let Ok(v) = super::gamestamp::value(*at) {
                    if *wide {
                        self.host.wr64(*addr, v);
                        self.host.note_cpu_label(*addr, 8);
                    } else {
                        self.host.wr32(*addr, v as u32);
                        self.host.note_cpu_label(*addr, 4);
                    }
                    acc.timestamps += 1;
                }
                late(acc);
            }
            Effect::Eop { ctx } => {
                self.host.eop(*ctx);
                acc.eop += 1;
                late(acc);
            }
            Effect::FlipReady { ticket } => {
                self.host.commit_flip(*ticket);
                late(acc);
            }
            Effect::PresentCopy { id, recording } => {
                id.progress(OrderBatch { timeline: Timeline::Queue(slot), value: batch }, *recording, Phase::Completed);
            }
        }
    }

    /// The completion thread's body: waits on all eight timelines (any), 100 ms at a time, and steps. Ends at shutdown
    /// or a fatal device error. Never waits on a reader or on a lock a reader holds while it waits.
    pub fn run(self: Arc<Self>) {
        crate::log::set_thread_name("nframe-complete");
        let mut resource_done = [(0, 0); MAX_QUEUES];
        loop {
            if self.host.shutting_down() || self.fatal.get().is_some() {
                break;
            }
            // Every queue's next value is done + 1 (values have no gaps), so one wait covers batches submitted later too.
            let targets: Vec<(usize, u64)> = (0..MAX_QUEUES).map(|s| (s, self.done_a[s].load(Ordering::Acquire) + 1)).collect();
            // (Its idle time, so the thread's busy time per flip is the interval minus this: `flipstats::SITE_COMPLETE_IDLE`.)
            let idle = Instant::now();
            let waited = self.backend.wait_any(&targets, Duration::from_millis(100));
            super::flipstats::blocked_since(super::flipstats::SITE_COMPLETE_IDLE, idle);
            if let Err(e) = waited {
                self.fail(e, "vkWaitSemaphores", format_args!(""));
                break;
            }
            self.step(Instant::now());
            for (slot, (game_last, side_last)) in resource_done.iter_mut().enumerate() {
                let done = self.done_value(slot);
                if done > *game_last {
                    super::live::resource_batch_completed(&self, OrderBatch { timeline: Timeline::Queue(slot), value: done });
                    *game_last = done;
                    // A completed game batch carries the side semaphore
                    // wait it submitted with. Use that actual edge.
                    let side = self.q(slot).retired_order.batches()
                        .find(|batch| batch.timeline == Timeline::GraphicsSide(slot));
                    if let Some(batch) = side.filter(|batch| batch.value > *side_last) {
                        super::live::resource_batch_completed(&self, batch);
                        *side_last = batch.value;
                    }
                }
            }
        }
    }

    // -------------------------------------------------------------------------------------------
    // Waits
    // -------------------------------------------------------------------------------------------

    fn meets(req: &WaitReq, value: u64, wide: bool) -> bool {
        if req.wide && !wide {
            return false;
        }
        let v = if req.wide { value } else { value & 0xFFFF_FFFF };
        req.matches_value(v)
    }

    fn read_wait_word(&self, req: &WaitReq) -> u64 {
        if req.wide { self.host.rd64(req.addr) } else { self.host.rd32(req.addr) as u64 }
    }

    /// The value an effect writes to `addr`, if it writes it.
    fn effect_value(e: &Effect, addr: u64) -> Option<(u64, bool)> {
        match e {
            Effect::Words { words, label, .. } => {
                if let Some((a, v, wide)) = *label {
                    if a == addr {
                        return Some((v, wide));
                    }
                }
                words.iter().rev().find(|(a, _)| *a == addr).map(|&(_, v)| (v as u64, false))
            }
            Effect::Label { addr: a, value, wide } => {
                if *a == addr {
                    Some((if *wide { *value } else { *value as u32 as u64 }, *wide))
                } else if *wide && *a + 4 == addr {
                    Some((*value >> 32, false))
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// The dwords of the wait's word an effect writes, as (mask, value) over the word (the low dword at `req.addr`, the high one at `req.addr + 4`
    /// for a 64-bit wait). None: an effect that writes the word with bytes not known here (a stamp, written at completion), or does not write whole
    /// dwords of the word's own places. Cost: one pass over the effect's words.
    fn effect_word(e: &Effect, req: &WaitReq) -> Option<(u64, u64)> {
        let (mut mask, mut bits) = (0u64, 0u64);
        let mut put = |at: u64, word: u32| {
            if at == req.addr {
                mask |= 0xFFFF_FFFF;
                bits = (bits & !0xFFFF_FFFF) | u64::from(word);
            } else if req.wide && at == req.addr.saturating_add(4) {
                mask |= 0xFFFF_FFFF << 32;
                bits = (bits & 0xFFFF_FFFF) | (u64::from(word) << 32);
            }
        };
        match e {
            Effect::Words { words, .. } => words.iter().for_each(|&(at, word)| put(at, word)),
            Effect::Label { addr, value, wide } => {
                put(*addr, *value as u32);
                if *wide {
                    put(addr.saturating_add(4), (*value >> 32) as u32);
                }
            }
            _ => return None,
        }
        (mask != 0).then_some((mask, bits))
    }

    fn pending_for(&self, req: &WaitReq) -> Pending {
        let mut p = Pending { lands: Some((0, 0)), ..Pending::default() };
        for slot in 0..MAX_QUEUES {
            let q = self.q(slot);
            let mut newest = None;
            let mut unsub = false;
            let mut scan = |b: &Batch, value: u64, unsubmitted: bool| {
                let mut writes_address = false;
                for (i, e) in b.effects.iter().enumerate() {
                    let written = Self::effect_value(e, req.addr);
                    if written.is_some() || (req.wide || matches!(e, Effect::Stamp { .. })) && e.writes(req.addr, req.addr.saturating_add(req.byte_len())) {
                        newest = Some((written, value, i + 1, b.rseqs.get(i).copied().unwrap_or(0)));
                        writes_address = true;
                        if unsubmitted {
                            unsub = true;
                        }
                    }
                }
                writes_address
            };
            // Whether a write of the address sits in a batch that was submitted (publishing or in flight): it may have run.
            let mut ran = false;
            // What the in-flight writes put on the word once they land (`Pending::lands`), and whether any of them is WRITE_DATA words.
            let mut lands = Some((0u64, 0u64));
            let mut ran_words = false;
            if let Some(batches) = &q.publishing {
                for b in batches.iter() {
                    let w = scan(b, b.value, false);
                    p.publishing |= w;
                    ran |= w;
                    // A batch being published has some of its effects written and some not: what is still to land is not known.
                    if w {
                        lands = None;
                    }
                }
            }
            let mut land = |b: &Batch| {
                for e in &b.effects {
                    if e.writes(req.addr, req.addr.saturating_add(req.byte_len())) {
                        ran_words |= matches!(e, Effect::Words { .. });
                        lands = lands.and_then(|(m, x)| Self::effect_word(e, req).map(|(em, ex)| (m | em, (x & !em) | ex)));
                    }
                }
            };
            for b in &q.inflight {
                ran |= scan(b, b.value, false);
                land(b);
            }
            for b in &q.closed {
                scan(b, b.value, true);
            }
            scan(&q.open, q.last_value + 1, true);
            if let Some((written, value, effect, rseq)) = newest {
                p.mask |= 1 << slot;
                if unsub {
                    p.unsubmitted |= 1 << slot;
                }
                if ran {
                    // The writes of two queues have no known order between them, so their overlay is not known either.
                    p.lands = if p.submitted != 0 { None } else { p.lands.and(lands) };
                    p.submitted |= 1 << slot;
                    if ran_words {
                        p.ran_words |= 1 << slot;
                    }
                }
                if let Some((v, wide)) = written.filter(|&(_, wide)| !req.wide || wide) {
                    p.rseq = p.rseq.max(rseq);
                    if p.matching.is_none() && Self::meets(req, v, wide) {
                        p.matching = Some((BatchPoint { slot, value }, effect));
                    }
                }
            }
        }
        if let Some(f) = self.shader_writes.get() {
            for (slot, value) in f(req.addr, req.byte_len()) {
                if slot >= MAX_QUEUES || self.done_a[slot].load(Ordering::Acquire) >= value {
                    continue;
                }
                p.mask |= 1 << slot;
                p.shader |= 1 << slot;
                if self.submitted_a[slot].load(Ordering::Acquire) < value {
                    p.unsubmitted |= 1 << slot;
                } else {
                    p.submitted |= 1 << slot;
                    // A submitted shader write has bytes not known here: nothing can be overlaid on the word.
                    p.lands = None;
                }
            }
        }
        // A matching value from the first slot is insufficient when another
        // slot can replace it. Let the actual producers retire and read again.
        if p.mask.count_ones() > 1 || p.shader != 0 {
            p.matching = None;
        }
        p
    }

    /// A matching stream value already establishes the dependence, even while its label is being published.
    fn order_wait(&self, slot: usize, writer: BatchPoint, effect: usize) -> Result<(), Stop> {
        if slot != writer.slot {
            self.record_game_wait(slot, writer.slot, writer.value, "label")?;
        }
        let mut q = self.q(slot);
        self.check(&q)?;
        let waited = q.waited[writer.slot];
        let later_effect = writer.slot == slot && writer.value == waited && effect > q.waited_effect;
        if writer.value > waited || later_effect {
            if writer.slot == slot {
                drop(q);
                let (cmd, value, fresh) = self.open_cmd_batch(slot)?;
                let receipt = self.reserve_copy_dependency();
                let at_begin_hook = fresh && self.batch_begin.get().is_some();
                // (A batch this call began already starts with the begin barrier when a live engine set the hook: the same scopes as the
                // wait's barrier, with nothing recorded between them, so a second one would order nothing more.)
                if !at_begin_hook {
                    self.backend.wait_barrier(cmd);
                }
                if let Some(receipt) = receipt {
                    receipt.finish(DepEvent::LocalBarrier { slot, value, cmd, wait: writer.value, effect, at_begin_hook });
                }
                q = self.q(slot);
                q.waited_effect = effect;
                self.pend_waited_effect(slot, effect);
            }
            q.waited[writer.slot] = writer.value;
            self.waited_a[slot][writer.slot].store(writer.value, Ordering::Release);
        }
        if self.done_a[writer.slot].load(Ordering::Acquire) < writer.value {
            if !q.cpu_waits.contains(&writer) {
                q.cpu_waits.push(writer);
                self.cpu_read_pending.fetch_or(1 << slot, Ordering::Release);
            }
        }
        Ok(())
    }

    /// `unguarded`: the reader has record-time consumers whose guest reads do not pass `before_cpu_read` (see
    /// `Reader::consumers_read_unguarded`). The wait then also holds until the writer's batch has published, as every
    /// wait did before the timeline waits: nothing recorded after it can see a word the writer has yet to publish.
    fn order_end(&self, slot: usize, writer: BatchPoint, effect: usize, unguarded: bool) -> WaitEnd {
        if let Err(s) = self.order_wait(slot, writer, effect) {
            return WaitEnd::Failed(s);
        }
        if unguarded {
            let mut targets = [0; MAX_QUEUES];
            targets[writer.slot] = writer.value;
            if let Err(s) = self.await_published(slot, &targets) {
                return WaitEnd::Failed(s);
            }
        }
        WaitEnd::Ordered
    }

    fn history_batch(&self, req: &WaitReq, value: u64) -> Option<BatchPoint> {
        let history = self.hist.lock();
        let h = history.get(&req.addr)?;
        let w = h.recent[(h.n - 1) % HIST_DEPTH];
        if req.wide {
            let high = history.get(&req.addr.saturating_add(4))?;
            if high.last_batch != h.last_batch || high.recent[(high.n - 1) % HIST_DEPTH].rseq != w.rseq {
                return None;
            }
        }
        let bits = if req.wide { u64::MAX } else { u32::MAX as u64 };
        (w.value & bits == value && Self::meets(req, w.value, w.wide)).then_some(h.last_batch).flatten()
    }

    fn met_after_read(&self, slot: usize, req: &WaitReq, polled: bool, unguarded: bool) -> Option<WaitEnd> {
        let p = self.pending_for(req);
        // A retired or pending matching write can only discharge an older
        // refusal through the word book. The current read is after the check
        // for pending publication, so it cannot reuse the earlier comparison.
        if req.func & 7 != 0 {
            let newer = self.word_newer(req, if p.matching.is_some() { p.rseq } else { 0 });
            if newer.any() {
                self.q(slot).stats.t_word_unproven += 1;
                return Some(match self.order_after(slot, &newer) {
                    Ok(()) => WaitEnd::Timeout(name::WAIT_WORD_UNPROVEN),
                    Err(s) => WaitEnd::Failed(s),
                });
            }
        }
        if let Some((writer, effect)) = p.matching {
            return Some(self.order_end(slot, writer, effect, unguarded));
        }
        // The first look (not polled) keeps queue order: any pending write, a submitted one or one this queue has still to submit (its own
        // earlier write is before the wait in the stream), holds the read until it publishes. A poll holds only for a write that may have run
        // (`Pending::submitted`): a write never submitted, which only a submit can start (a booking nothing submits, a queue stopped by
        // `read_ok`), would otherwise keep the poll blind for ever, where the CP reads the word whatever is pending.
        // The poll also reads over a submitted write whose bytes are known (`Pending::lands`): it ends only when the word meets the compare as it is
        // now and as it will be once those writes have landed, the two moments the CP may read it at. It holds where the bytes are not known (a
        // stamp, a shader write, two queues' writes, a batch being published), and for the waiting queue's own WRITE_DATA words: the CP made them
        // before the wait, so the word must already hold them.
        if !polled && p.mask != 0 {
            return None;
        }
        let lands = if polled {
            match p.lands {
                Some(lands) if p.ran_words & (1 << slot) == 0 => Some(lands),
                _ => return None,
            }
        } else {
            None
        };
        let value = self.read_wait_word(req);
        if !req.matches_landed(value, lands) {
            return None;
        }
        if let Some(writer) = self.history_batch(req, value) {
            return Some(self.order_end(slot, writer, 0, unguarded));
        }
        Some(WaitEnd::Met { polled })
    }

    fn batch_writes(&self, point: BatchPoint, start: u64, end: u64) -> bool {
        let q = self.q(point.slot);
        q.publishing.iter().flat_map(|bs| bs.iter())
            .chain(&q.inflight).chain(&q.closed).map(|b| (b.value, b))
            .chain(std::iter::once((q.last_value + 1, &q.open)))
            .find(|(v, _)| *v == point.value)
            .is_some_and(|(_, b)| b.effects.iter().any(|e| e.writes(start, end)))
    }

    /// Reader-side memory consumers need the host effects, even when the GPU wait is already recorded.
    pub fn before_cpu_read(&self, slot: usize, start: u64, len: u64) -> Result<(), Stop> {
        if len == 0 || self.cpu_read_pending.load(Ordering::Acquire) & (1 << slot) == 0 {
            return Ok(());
        }
        let pending = {
            let mut q = self.q(slot);
            self.prune_cpu_waits(slot, &mut q);
            q.cpu_waits.clone()
        };
        let end = start.saturating_add(len);
        let mut targets = [0; MAX_QUEUES];
        for p in pending {
            if self.done_a[p.slot].load(Ordering::Acquire) < p.value && self.batch_writes(p, start, end) {
                targets[p.slot] = targets[p.slot].max(p.value);
            }
        }
        self.await_published(slot, &targets)
    }

    /// Holds the reader until every effect of its own queue that has not published yet and writes any byte of `[start, start + len)` (a label of an
    /// earlier RELEASE_MEM, WRITE_DATA words the stream did not take) has: a later write of the range by the reader (a DMA fill or copy) is then the
    /// last one, as it is in the command stream. A disjoint write never waits.
    pub fn before_cpu_write(&self, slot: usize, start: u64, len: u64) -> Result<(), Stop> {
        if len == 0 {
            return Ok(());
        }
        let end = start.saturating_add(len);
        let mut targets = [0; MAX_QUEUES];
        targets[slot] = self.pend.latest_overlap(slot, start, end);
        self.await_published(slot, &targets)
    }

    /// Holds the reader until every `(queue, value)` target (0: none) has published its CPU effects. The one wait of
    /// `before_cpu_read` and of an unguarded reader's ordered waits.
    fn await_published(&self, slot: usize, targets: &[u64; MAX_QUEUES]) -> Result<(), Stop> {
        let done = || targets.iter().enumerate().all(|(w, &v)| v == 0 || self.done_a[w].load(Ordering::Acquire) >= v);
        if done() {
            return Ok(());
        }
        self.q(slot).stats.cpu_read_waits += 1;
        self.flush_why(slot, Close::CpuRead)?;
        for (writer, &value) in targets.iter().enumerate() {
            if value > self.submitted_a[writer].load(Ordering::Acquire) {
                self.submission_ready(OrderBatch { timeline: Timeline::Queue(writer), value })?;
            }
        }
        let started = Instant::now();
        while !done() {
            if let Some(f) = self.fatal.get() {
                return Err(Stop(f));
            }
            if self.host.shutting_down() || started.elapsed() >= self.cfg.gpu_stall {
                return Err(Stop(name::WAIT_NATIVE_LABEL));
            }
            self.wait_wake(SITE_CPU_READ, super::flipstats::SITE_CPU_READ, Duration::from_micros(500));
        }
        Ok(())
    }

    /// The record sequence by which every dword in the comparison was written (0: any dword is unproven).
    fn history_rseq(&self, req: &WaitReq) -> u64 {
        let history = self.hist.lock();
        let seq_at = |addr| history.get(&addr).map_or(0, |h| h.recent[(h.n - 1) % HIST_DEPTH].rseq);
        let low = seq_at(req.addr);
        if req.wide { low.min(seq_at(req.addr.saturating_add(4))) } else { low }
    }

    /// What the book says of the word that is newer than its newest native write (pending or published).
    fn word_newer(&self, req: &WaitReq, pending_rseq: u64) -> waits::Newer {
        let Some(f) = self.word_book.get() else { return waits::Newer::default() };
        let book = f(req.addr, req.byte_len());
        if book.refused.is_none() && book.unknown == [0; MAX_QUEUES] {
            return waits::Newer::default();
        }
        waits::newer(&book, pending_rseq.max(self.history_rseq(req)))
    }

    /// Orders later work and CP effects of `slot` after everything the queues `newer` names have recorded so far (their open
    /// batch when it holds work, else their last): a timeline wait on a batch that exists, so it ends. The writer a refused or
    /// skipped command stood for ran nothing on the device; what it was ordered after is what the queue had recorded. A queue
    /// whose recorded work is done needs nothing. Not the open batch value of the note: an open batch with no work signals
    /// nothing until some later work closes it.
    ///
    /// The wait goes to the device only where it can end: a value whose batch is already submitted is a device wait at once; one that a
    /// running reader will submit is a device wait too (its batch is asked to submit, and the waiting batch stays closed on the CPU side until
    /// it has: a batch is never submitted before the signal it waits for). A value whose batch is not submitted and sits behind a reader's
    /// label wait (`order_target_stuck`) is not made a device wait now: the waiting batches would hold their command pools until that
    /// reader's wait ends, and the reader that would end it may be the one held for a pool. The order is parked (`parked_a`) on the CPU side
    /// and becomes a device wait once the batch is submitted (`release_parked`, at the queue's next batch or effect).
    fn order_after(&self, slot: usize, newer: &waits::Newer) -> Result<(), Stop> {
        let mut mask = newer.unknown;
        if let Some(q) = newer.refused {
            mask |= 1 << q;
        }
        for w in 0..MAX_QUEUES {
            if w == slot || mask & (1 << w) == 0 {
                continue;
            }
            let v = self.recorded_through(w);
            let (done, submitted) = (self.done_a[w].load(Ordering::Acquire), self.submitted_a[w].load(Ordering::Acquire));
            let stuck = v > done && submitted < v && self.order_target_stuck(w, v, &mut 0);
            match waits::order_how(v, done, submitted, stuck) {
                waits::OrderHow::Nothing => {}
                waits::OrderHow::Device => {
                    self.orders_gpu.fetch_add(1, Ordering::Relaxed);
                    self.gpu_wait(slot, w, v)?;
                }
                waits::OrderHow::Park => {
                    self.parked_a[slot][w].fetch_max(v, Ordering::AcqRel);
                    self.parked_slots.fetch_or(1 << slot, Ordering::AcqRel);
                    self.orders_parked.fetch_add(1, Ordering::Relaxed);
                }
            }
        }
        Ok(())
    }

    /// Whether batch `value` of queue `w` is not submitted and cannot be until a reader's label wait ends: `w`'s own reader is in a label
    /// wait, or a closed batch of `w` up to `value` waits for an unsubmitted value of a queue that is (`seen` keeps a queue from being asked
    /// twice). A submitted value is never stuck. Cost: one queue lock at a time, only when an order is made after a refused or unknown writer.
    fn order_target_stuck(&self, w: usize, value: u64, seen: &mut u8) -> bool {
        if w >= MAX_QUEUES || self.submitted_a[w].load(Ordering::Acquire) >= value || *seen & (1 << w) != 0 {
            return false;
        }
        *seen |= 1 << w;
        if self.waiting_mask.load(Ordering::Acquire) & (1 << w) != 0 {
            return true;
        }
        let mut behind = [0u64; MAX_QUEUES];
        {
            let q = self.q(w);
            for b in q.closed.iter().take_while(|b| b.value <= value) {
                for (x, &u) in b.waits.iter().enumerate() {
                    behind[x] = behind[x].max(u);
                }
            }
        }
        behind.iter().enumerate().any(|(x, &u)| x != w && u != 0 && self.order_target_stuck(x, u, seen))
    }

    /// The parked orders of `slot` (`order_after`) whose batch is submitted now become device waits for the work recorded from now on
    /// (`gpu_wait`, which closes the open batch first when it holds work: only later work waits). Called at the start of each batch and of
    /// each effect the queue's reader records. One relaxed load when nothing is parked.
    fn release_parked(&self, slot: usize) -> Result<(), Stop> {
        if self.parked_slots.load(Ordering::Acquire) & (1 << slot) == 0 {
            return Ok(());
        }
        for w in 0..MAX_QUEUES {
            let v = self.parked_a[slot][w].load(Ordering::Acquire);
            if v == 0 || (self.submitted_a[w].load(Ordering::Acquire) < v && self.done_a[w].load(Ordering::Acquire) < v) {
                continue;
            }
            if self.parked_a[slot][w].compare_exchange(v, 0, Ordering::AcqRel, Ordering::Acquire).is_ok() {
                self.orders_released.fetch_add(1, Ordering::Relaxed);
                if self.done_a[w].load(Ordering::Acquire) < v {
                    self.gpu_wait(slot, w, v)?;
                }
            }
        }
        if (0..MAX_QUEUES).all(|w| self.parked_a[slot][w].load(Ordering::Acquire) == 0) {
            self.parked_slots.fetch_and(!(1 << slot), Ordering::AcqRel);
            // (An order parked since the check keeps its bit.)
            if (0..MAX_QUEUES).any(|w| self.parked_a[slot][w].load(Ordering::Acquire) != 0) {
                self.parked_slots.fetch_or(1 << slot, Ordering::AcqRel);
            }
        }
        Ok(())
    }

    /// Collect the edges for this reader's cycle. Pending work, a met comparison and a refusal with its own
    /// exit can all release a reader. A queue that changed waits during the scan invalidates the snapshot.
    ///
    /// A reader held for a command pool (`open_cmd_batch`, `ring_held`) is a waiter too: its oldest held batch cannot finish until the
    /// unsubmitted batches that batch (and the closed ones before it) wait for are submitted, so its edge goes to the queues that own them
    /// (`ring_blocked_on`). With such a reader about, a label wait whose only open question is an unknown writer (it polls through flips, and
    /// no flip comes from a reader held for a pool) has an edge to the history writers of its word and the unknown writers: it is in a cycle
    /// when every one of them is itself a waiter in it. A refused writer or a pending write still keeps a wait out of the graph, and with no
    /// reader held for a pool the edges are exactly the label waits' as before.
    fn wait_cycle(&self, slot: usize) -> Option<[Option<WaitEdge>; MAX_QUEUES]> {
        let revision = self.wait_revision.load(Ordering::Acquire);
        let ring = self.ring_held.load(Ordering::Acquire);
        let mut edges: [Option<WaitEdge>; MAX_QUEUES] = std::array::from_fn(|i| {
            let req = self.q(i).waiting?;
            let writers = {
                let history = self.hist.lock();
                let mut writers = history.get(&req.addr).map_or(0, |h| h.writers);
                if req.wide {
                    writers |= history.get(&req.addr.saturating_add(4)).map_or(0, |h| h.writers);
                }
                writers & !(1 << i)
            };
            if writers == 0 && ring == 0 {
                return None;
            }
            let p = self.pending_for(&req);
            if p.mask != 0 {
                return None;
            }
            let newer = self.word_newer(&req, p.rseq);
            let writers = waits::edge_writers(writers, newer, ring != 0, i)?;
            let value = self.read_wait_word(&req);
            (!req.matches_value(value)).then_some(WaitEdge { req, value, writers, ring_full: false })
        });
        for r in 0..MAX_QUEUES {
            if ring & (1 << r) != 0 && edges[r].is_none() {
                let writers = self.ring_blocked_on(r);
                if writers != 0 {
                    let req = WaitReq { addr: 0, wide: false, func: 0, mask: 0, reference: 0 };
                    edges[r] = Some(WaitEdge { req, value: 0, writers, ring_full: true });
                }
            }
        }
        let masks = edges.map(|edge| edge.map(|e| e.writers));
        if waits::cycle_members(&masks) & (1 << slot) == 0 || revision != self.wait_revision.load(Ordering::Acquire) {
            return None;
        }
        Some(edges)
    }

    /// The queues whose unsubmitted batches hold the reader of `r` in `open_cmd_batch`: the ones the oldest held batch of its frame ring, and
    /// the closed batches before it (they submit first, in order), wait for. 0 when that batch is submitted (it is only the device's own run
    /// of the queue) or the ring has none to wait for. One lock of the queue.
    fn ring_blocked_on(&self, r: usize) -> u8 {
        let q = self.q(r);
        let Some(value) = q.oldest_pool_value() else { return 0 };
        let submitted: [u64; MAX_QUEUES] = std::array::from_fn(|w| self.submitted_a[w].load(Ordering::Acquire));
        waits::ring_blockers(q.closed.iter().map(|b| (b.value, b.waits)), value, r, &submitted)
    }

    /// WAIT_REG_MEM against guest memory. Order known writes from the stream. Poll for a CPU handshake or for a
    /// value the stream cannot establish, preserving the existing timeout classification.
    pub fn wait_mem(&self, slot: usize, req: WaitReq, flag: Option<&AtomicBool>) -> WaitEnd {
        self.wait_mem_for(slot, req, flag, false)
    }

    /// `wait_mem` for a reader whose record-time consumers read guest memory outside `before_cpu_read` when `unguarded`:
    /// an ordered wait then does not pass until the writer's batch has published (`order_end`).
    ///
    /// A wait is decided by who can still write the word, never by the clock (`waits::resolve`):
    /// 1. a compare no value can meet is named at once;
    /// 2. a pending native write that meets the compare is a timeline wait (`order_end`);
    /// 3. a pending write that does not (or a recorded shader write) is waited for, then the word is read again; a write never submitted
    ///    cannot have run, so it does not hold the poll's read of the word (only a write that may have run does: `Pending::submitted`, and it holds
    ///    only where the word as it will be once it lands is not known: `Pending::lands`; where it is, the poll ends when the word meets the
    ///    compare as it is and as it will be);
    /// 4. a refused or skipped writer the book noted over the word after its newest native write ends the wait at once by name
    ///    (`wait_writer_refused`), and the queue is ordered after that writer's queue (`order_after`);
    /// 5. an unknown writer (a command that may have written anywhere, noted per queue) ends the wait only after the wait has
    ///    polled through `waits::UNKNOWN_WAIT_FLIPS` flips (counted in flips, never a clock), by `wait_writer_unknown`, ordered
    ///    as in 4. Until then it polls: the word may yet be written by that writer or by the CPU;
    /// 6. otherwise the writer is the CPU or a first write still to come: the wait polls with no timeout, as the CP does,
    ///    until the word meets, a writer is booked, the book names one, a cycle is found, or the process ends.
    /// An observed word that meets the compare but has a newer refused or unknown writer is `wait_word_unproven`.
    /// Later work is ordered after the refused or unknown writer's queue.
    pub fn wait_mem_for(&self, slot: usize, req: WaitReq, flag: Option<&AtomicBool>, unguarded: bool) -> WaitEnd {
        if req.func & 7 == 0 {
            self.q(slot).stats.met_now += 1;
            return WaitEnd::Met { polled: false };
        }
        let observation = super::effects::WaitObservation::default();
        let read = || observation.read(|| self.read_wait_word(&req));
        if let Some(n) = waits::never_meets(req.func, req.wide, req.mask, req.reference) {
            self.q(slot).stats.t_compare += 1;
            return WaitEnd::Timeout(n);
        }
        let p = self.pending_for(&req);
        if p.matching.is_some() {
            if let Some(end) = self.met_after_read(slot, &req, false, unguarded) {
                return end;
            }
        }
        if let Err(s) = self.before_cpu_read(slot, req.addr, req.byte_len()) {
            return WaitEnd::Failed(s);
        }
        let value = read();
        if req.matches_value(value) && let Some(end) = self.met_after_read(slot, &req, false, unguarded) {
            if matches!(end, WaitEnd::Met { .. }) {
                self.q(slot).stats.met_now += 1;
            }
            return end;
        }
        if let Err(s) = self.flush_why(slot, Close::LabelWait) {
            return WaitEnd::Failed(s);
        }
        {
            let mut q = self.q(slot);
            q.waiting = Some(req);
            self.wait_revision.fetch_add(1, Ordering::AcqRel);
            self.waiting_mask.fetch_or(1 << slot, Ordering::AcqRel);
        }
        if let Some(f) = flag {
            crate::gpu::park_reader(f);
        }
        let start = Instant::now();
        let flips_at_start = self.flips.load(Ordering::Acquire);
        let mut next_scan = start;
        let mut next_report = start + self.cfg.report;
        let mut first_report = true;
        let mut next_cycle = start + self.cfg.cycle_poll;
        let mut spins = 0u32;
        let mut compare_current = false;
        // What the submitted writes of the word put on it once they land, from the last scan (`Pending::lands`; None: nothing known to overlay).
        let mut lands_now: Option<(u64, u64)> = None;
        let end = loop {
            if self.host.shutting_down() {
                break WaitEnd::Shutdown;
            }
            if let Some(f) = self.fatal.get() {
                break WaitEnd::Failed(Stop(f));
            }
            let now = Instant::now();
            if now >= next_scan {
                next_scan = now + self.cfg.scan;
                let p = self.pending_for(&req);
                // Read the word every spin unless a write that may have run is still to publish and its bytes are not known (`Pending::lands`), or
                // is the waiting queue's own WRITE_DATA (`Pending::ran_words`): with none submitted the overlay is empty and this is the plain read.
                lands_now = p.lands.filter(|_| p.ran_words & (1 << slot) == 0);
                compare_current = lands_now.is_some();
                if p.matching.is_some() && let Some(end) = self.met_after_read(slot, &req, true, unguarded) {
                    break end;
                }
                // Another queue holds a write to the word it has not submitted: ask it to.
                for other in 0..MAX_QUEUES {
                    if other != slot && p.unsubmitted & (1 << other) != 0 {
                        self.request[other].store(true, Ordering::Release);
                    }
                }
                let newer = self.word_newer(&req, p.rseq);
                // A queue that raised an unknown writer holds work that may write the word and has not been submitted: ask it
                // to, so the poll through its flips can see the word change (the same request a known pending write gets).
                for other in 0..MAX_QUEUES {
                    if other != slot && newer.unknown & (1 << other) != 0 && !self.request[other].load(Ordering::Acquire) {
                        self.request[other].store(true, Ordering::Release);
                    }
                }
                // A cycle among two or more waiting readers: looked for every `cycle_poll`, never by the wait's age.
                // (A reader held for a command pool is a waiter of the graph; an unknown writer alone does not keep a wait out of it then,
                // `wait_cycle`. With no such reader this is the label waits' check as before.)
                let held = self.ring_held.load(Ordering::Acquire);
                let may_cycle = p.mask == 0 && (!newer.any() || (held != 0 && newer.refused.is_none()));
                let cycle = if may_cycle && now >= next_cycle && (self.waiting_mask.load(Ordering::Acquire) | held).count_ones() >= 2 {
                    next_cycle = now + self.cfg.cycle_poll;
                    self.wait_cycle(slot)
                } else {
                    None
                };
                let flips_waited = self.flips.load(Ordering::Acquire).saturating_sub(flips_at_start);
                if now >= next_report {
                    if first_report {
                        first_report = false;
                        self.report_wait_snapshot("slow", slot, &req, observation.last());
                    }
                    // One row at `report` (500 ms), then a slow repeat, so a stuck wait is seen and does not flood.
                    next_report = now + self.cfg.report.saturating_mul(6);
                    warn_rows(&format!(
                        "NFRAME WAIT slot={slot} waiting {} ms on [{:#x}] func {} ref {:#x} mask {:#x}: pending_writers={:#04x} shader_writers={:#04x} history={} newer_refused={} newer_unknown={:#04x} flips_waited={} cycle={} queues_waiting=[{}]{}",
                        (now - start).as_millis(),
                        req.addr,
                        req.func,
                        req.reference,
                        req.mask,
                        p.mask,
                        p.shader,
                        self.history_rseq(&req) != 0,
                        newer.refused.map_or(-1, |q| q as i32),
                        newer.unknown,
                        flips_waited,
                        cycle.is_some(),
                        (0..MAX_QUEUES).filter_map(|i| self.q(i).waiting.as_ref().map(|w| format!("{i}:{:#x}", w.addr))).collect::<Vec<_>>().join(" "),
                        self.wait_note.get().map_or(String::new(), |f| format!(" {}", f(req.addr)))
                    ));
                }
                // A reached batch can still be writing the word and recording its history.
                if !p.publishing {
                    if let waits::Resolve::Fail(n) = waits::resolve_waiting(waits::Facts { cycle: cycle.is_some(), pending: p.mask != 0, newer }, flips_waited) {
                        let value = read();
                        if req.matches_value(value) {
                            if let Some(end) = self.met_after_read(slot, &req, true, unguarded) {
                                break end;
                            }
                            continue;
                        }
                        break if let Some(edges) = cycle {
                            let evidence = edges.iter().enumerate().filter_map(|(i, edge)| {
                                let WaitEdge { req, value, writers, ring_full } = (*edge)?;
                                if ring_full {
                                    return Some(format!("{i}:ring_full writers={writers:#04x}"));
                                }
                                Some(format!("{i}:[{:#x}]/{} value={value:#x} func={} ref={:#x} mask={:#x} writers={writers:#04x}",
                                    req.addr, req.byte_len(), req.func, req.reference, req.mask))
                            }).collect::<Vec<_>>().join("; ");
                            warn_rows(&format!("NFRAME WAIT cycle slot={slot} edges=[{evidence}]"));
                            WaitEnd::Timeout(n)
                        } else {
                            match self.order_after(slot, &newer) {
                                Ok(()) => WaitEnd::Timeout(n),
                                Err(s) => WaitEnd::Failed(s),
                            }
                        };
                    }
                }
            }
            if compare_current && req.matches_landed(read(), lands_now)
                && let Some(end) = self.met_after_read(slot, &req, true, unguarded)
            {
                break end;
            }
            if spins < 200 {
                self.host.pause(spins);
            } else {
                self.wait_wake(SITE_LABEL, super::flipstats::SITE_LABEL, Duration::from_micros(500));
            }
            spins = spins.wrapping_add(1);
        };
        if matches!(end, WaitEnd::Shutdown | WaitEnd::Failed(_)) {
            self.report_wait_snapshot("shutdown", slot, &req, observation.last());
        }
        if let Some(f) = flag {
            f.store(false, Ordering::SeqCst);
        }
        let mut q = self.q(slot);
        q.waiting = None;
        self.wait_revision.fetch_add(1, Ordering::AcqRel);
        self.waiting_mask.fetch_and(!(1 << slot), Ordering::AcqRel);
        q.stats.wait_ns += start.elapsed().as_nanos() as u64;
        match end {
            WaitEnd::Met { .. } => q.stats.met_poll += 1,
            WaitEnd::Timeout(n) => match n {
                name::WAIT_CYCLE => q.stats.t_cycle += 1,
                name::WAIT_WRITER_REFUSED => q.stats.t_writer_refused += 1,
                name::WAIT_WRITER_UNKNOWN => q.stats.t_writer_unknown += 1,
                _ => {}
            },
            _ => {}
        }
        end
    }

    // -------------------------------------------------------------------------------------------
    // Reporting
    // -------------------------------------------------------------------------------------------

    /// Per attached queue: the counters and the gauges, in slot order (graphics first).
    pub fn snapshot(&self) -> Vec<QueueSnapshot> {
        let names: Vec<(usize, String)> = self.ids.lock().iter().enumerate().filter_map(|(i, e)| e.as_ref().map(|(_, n)| (i, n.clone()))).collect();
        names
            .into_iter()
            .map(|(slot, queue)| {
                let stats = self.q(slot).stats;
                let gauges = Gauges {
                    complete_through: self.ct[slot].load(Ordering::Acquire),
                    complete_writes: self.complete_writes(slot),
                    refused: self.complete_through(slot).err().unwrap_or(name::REFUSED_NONE),
                };
                QueueSnapshot { queue, stats, gauges }
            })
            .collect()
    }

    /// The first queue with a pending native write to this word, if any.
    pub fn wait_source(&self, addr: u64) -> Option<usize> {
        let p = self.pending_for(&WaitReq { addr, wide: false, func: 0, mask: 0, reference: 0 });
        (p.mask != 0).then(|| p.mask.trailing_zeros() as usize)
    }
}

// ---------------------------------------------------------------------------------------------
// The process's spine and the selector
// ---------------------------------------------------------------------------------------------

impl Spine {
    pub(crate) fn descriptor_copy_dependency(
        &self,
        version: &super::resource::ResourceVersion,
        bytes: super::compute::GuestRange,
        reader: Operation,
    ) -> Result<Dependency, Stop> {
        let writer = copy_deps::descriptor_producer(version, bytes)?;
        self.dependency(writer, Access::Gpu { op: reader, usage: super::issue::seam::Use::Read })
    }

    pub(crate) fn advance_descriptor_copy(
        &self,
        version: &super::resource::ResourceVersion,
        bytes: super::compute::GuestRange,
        reader: Operation,
    ) -> Result<Dependency, Stop> {
        let writer = copy_deps::descriptor_producer(version, bytes)?;
        let read = Access::Gpu { op: reader, usage: super::issue::seam::Use::Read };
        match self.dependency(writer, read) {
            Ok(Dependency::Ready) => Ok(Dependency::Ready),
            Ok(_) | Err(Stop(waits::UNORDERED)) if writer.batch != reader.batch => self.advance(writer.batch, read),
            result => result,
        }
    }

    /// Called after O seals the allocation and releases its lock. Advance
    /// all exact last uses; O rechecks the seal and mapping before retirement.
    pub(crate) fn advance_retirement(&self, sealed: &super::resource::Retirement) -> Result<bool, Stop> {
        let mut complete = true;
        for &batch in &sealed.last_uses {
            if self.phase(batch)? != Phase::Completed {
                let _progress = self.advance(batch, Access::CpuWrite { slot: None })?;
                complete &= self.phase(batch)? == Phase::Completed;
            }
        }
        if complete {
            sealed.check(|batch| self.phase(batch).map_err(|stop| stop.0)).map_err(Stop)?;
        }
        Ok(complete)
    }

    /// Only the still-open recording can accept a new dependency. A caller
    /// keeping an old operation across a split must retake its resource proofs.
    fn current_order_reader(&self, batch: OrderBatch) -> Result<bool, Stop> {
        let Timeline::Queue(slot) = batch.timeline else {
            return Ok(false);
        };
        let q = self.qs.get(slot).ok_or(Stop(waits::MISSING_BATCH))?.lock();
        self.check(&q)?;
        Ok(!q.stopped && batch.value == q.last_value + 1)
    }

    fn predecessors(&self, batch: OrderBatch) -> Result<waits::Predecessors, Stop> {
        match batch.timeline {
            Timeline::Queue(slot) => {
                let q = self.qs.get(slot).ok_or(Stop(waits::MISSING_BATCH))?.lock();
                self.check(&q)?;
                let mut edges = waits::Predecessors::default();
                if batch.value >= q.done {
                    edges = q.retired_order;
                    for b in q.publishing.iter().flat_map(|bs| bs.iter()).chain(&q.inflight).chain(&q.closed) {
                        if b.value > batch.value { break; }
                        edges.game_batch(slot, b);
                    }
                    if batch.value == q.last_value + 1 {
                        edges.game_batch(slot, &q.open);
                    }
                }
                Ok(edges)
            }
            Timeline::GraphicsSide(slot) => {
                let q = self.qs.get(slot).ok_or(Stop(waits::MISSING_BATCH))?.lock();
                self.check(&q)?;
                let mut edges = waits::Predecessors::default();
                if batch.value >= q.side_submitted {
                    edges = q.submitted_side_order;
                    for side in q.sides.iter().take_while(|s| s.value <= batch.value) {
                        edges.side_batch(slot, side);
                    }
                    if let Some(side) = q.recording_side().filter(|side| side.value == batch.value) {
                        edges.game_waits(&q.open.waits);
                        edges.note(OrderBatch { timeline: Timeline::Queue(slot), value: side.after });
                        if let Some(value) = q.open.bind_wait {
                            edges.note(OrderBatch { timeline: Timeline::SparseBind, value });
                        }
                    }
                }
                Ok(edges)
            }
            Timeline::SparseBind => {
                let binds = self.binds.lock();
                let mut edges = waits::Predecessors::default();
                if batch.value >= self.bind_submitted_a.load(Ordering::Acquire) {
                    edges = *self.bind_order.lock();
                    if let Some(open) = binds.open.as_ref().filter(|open| open.value == batch.value) {
                        edges.bind_batch(open);
                    }
                }
                Ok(edges)
            }
        }
    }

    /// Follow actual waits, including those inherited from earlier batches on
    /// the same timeline. No submission or completed counter supplies an edge.
    fn orders_batch(&self, reader: OrderBatch, writer: OrderBatch) -> Result<bool, Stop> {
        let mut seen = waits::Predecessors::default();
        let mut pending = Vec::new();
        let mut next = Some(reader);
        while let Some(batch) = next {
            if batch.timeline == writer.timeline && batch.value >= writer.value {
                return Ok(true);
            }
            if !seen.covers(batch) {
                seen.note(batch);
                let edges = self.predecessors(batch)?;
                if edges.covers(writer) {
                    return Ok(true);
                }
                pending.extend(edges.batches().filter(|&b| !seen.covers(b)));
            }
            next = pending.pop();
        }
        Ok(false)
    }

    fn submission_ready(&self, batch: OrderBatch) -> Result<bool, Stop> {
        if self.phase(batch)? != Phase::Recorded {
            return Ok(true);
        }
        match batch.timeline {
            Timeline::Queue(slot) | Timeline::GraphicsSide(slot) => {
                // Closed work can move here. An open foreign recording must
                // be closed by its owner at a packet boundary.
                let mut q = self.q(slot);
                self.check(&q)?;
                if batch.timeline == Timeline::Queue(slot) && batch.value > q.last_value {
                    self.request_flush(slot);
                }
                let submitted = self.submit_closed(slot, &mut q)?;
                drop(q);
                if submitted { self.retry_closed(); }
            }
            Timeline::SparseBind => self.submit_binds()?,
        }
        // An earlier batch may itself be held on a still-open reader. Wake
        // just those producer readers rather than flushing unrelated work.
        let mut seen = waits::Predecessors::default();
        seen.note(batch);
        let mut pending: Vec<_> = self.predecessors(batch)?.batches().collect();
        while let Some(before) = pending.pop() {
            if seen.covers(before) || self.phase(before)? != Phase::Recorded { continue; }
            seen.note(before);
            match before.timeline {
                Timeline::Queue(slot) | Timeline::GraphicsSide(slot) => self.request_flush(slot),
                Timeline::SparseBind => self.submit_binds()?,
            }
            pending.extend(self.predecessors(before)?.batches());
        }
        Ok(self.phase(batch)? != Phase::Recorded)
    }

    /// Add a wait for an explicitly selected resource version. A foreign
    /// side batch is reached through the game batch it feeds, using the
    /// backend's existing side-to-game semaphore bridge.
    fn record_resource_wait(&self, writer: OrderBatch, reader: OrderBatch) -> Result<(), Stop> {
        let Timeline::Queue(slot) = reader.timeline else {
            return Err(Stop(waits::UNORDERED));
        };
        if !self.current_order_reader(reader)? {
            return Ok(());
        }
        let producer = if let Timeline::GraphicsSide(source) = writer.timeline {
            if source == slot {
                return Err(Stop(waits::UNORDERED));
            }
            let q = self.q(source);
            let bridge = if q.retired_order.covers(writer) {
                q.done
            } else if let Some(game) = q.publishing.iter().flat_map(|bs| bs.iter()).chain(&q.inflight).chain(&q.closed)
                .find(|b| b.side_wait.is_some_and(|v| v >= writer.value))
            {
                game.value
            } else if q.open.side_wait.is_some_and(|v| v >= writer.value) {
                q.last_value + 1
            } else {
                return Err(Stop(waits::UNORDERED));
            };
            OrderBatch { timeline: Timeline::Queue(source), value: bridge }
        } else {
            writer
        };
        let next = {
            let q = self.q(slot);
            OrderBatch { value: reader.value + u64::from(q.open.has_work()), ..reader }
        };
        match producer.timeline {
            Timeline::Queue(source) if source != slot => {
                self.gpu_wait(slot, source, producer.value)?;
            }
            Timeline::SparseBind => {
                let _edges = self.order_edges.lock();
                if self.orders_batch(producer, next)? {
                    return Err(Stop(name::WAIT_CYCLE));
                }
                let mut q = self.q(slot);
                if q.open.has_work() { self.close_open_why(slot, &mut q, Close::GpuWait); }
                let receipt = self.reserve_copy_dependency();
                let value = q.open.bind_wait.unwrap_or(0).max(producer.value);
                q.open.bind_wait = Some(value);
                if let Some(receipt) = receipt {
                    receipt.finish(DepEvent::BindTarget { slot, value, after_game: q.submitted, after_side: q.side_submitted });
                }
            }
            _ => return Err(Stop(waits::UNORDERED)),
        }
        Ok(())
    }
}

impl QueueOrder for Spine {
    fn phase(&self, batch: OrderBatch) -> Result<Phase, Stop> {
        if let Some(f) = self.fatal() {
            return Err(Stop(f));
        }
        if batch.value == 0 { return Err(Stop(waits::MISSING_BATCH)); }
        let value = batch.value;
        let (recorded, submitted, completed) = match batch.timeline {
            Timeline::Queue(slot) => {
                let published = self.done_a.get(slot).ok_or(Stop(waits::MISSING_BATCH))?.load(Ordering::Acquire);
                if value <= published { return Ok(Phase::Completed); }
                if value <= self.submitted_a[slot].load(Ordering::Acquire) { return Ok(Phase::Submitted); }
                let q = self.qs.get(slot).ok_or(Stop(waits::MISSING_BATCH))?.lock();
                self.check(&q)?;
                (q.last_value + u64::from(q.open.has_work() || q.open.waits != [0; MAX_QUEUES]), q.submitted, q.done)
            }
            Timeline::GraphicsSide(slot) => {
                let q = self.qs.get(slot).ok_or(Stop(waits::MISSING_BATCH))?.lock();
                self.check(&q)?;
                let recorded = q.recording_side().map_or(q.side_last, |side| side.value);
                let submitted = q.side_submitted;
                drop(q);
                let done = if value <= submitted {
                    self.backend.side_value(slot).map_err(|e| self.fail_stop(e, "side timeline", format_args!(" slot={slot}")))?
                } else { 0 };
                (recorded, submitted, done)
            }
            Timeline::SparseBind => {
                let recorded = self.binds.lock().last;
                let submitted = self.bind_submitted_a.load(Ordering::Acquire);
                let done = if value <= submitted {
                    self.backend.bind_value().map_err(|e| self.fail_stop(e, "sparse bind timeline", format_args!("")))?
                } else { 0 };
                (recorded, submitted, done)
            }
        };
        if value > recorded { Err(Stop(waits::MISSING_BATCH)) }
        else if value > submitted { Ok(Phase::Recorded) }
        else if value > completed { Ok(Phase::Submitted) }
        else { Ok(Phase::Completed) }
    }

    fn dependency(&self, writer: Operation, reader: Access) -> Result<Dependency, Stop> {
        let phase = self.phase(writer.batch)?;
        match reader {
            Access::Gpu { op, .. } => {
                if op.batch == writer.batch {
                    let before = |o: Operation| (o.at.submit, o.at.seq, o.ordinal);
                    let same_command = (writer.at.submit, writer.at.seq) == (op.at.submit, op.at.seq);
                    if writer.recording == op.recording && writer.at.queue == op.at.queue
                        && (!same_command || writer.at.packet == op.at.packet) && before(writer) < before(op)
                    {
                        return Ok(Dependency::Ready);
                    }
                    return Err(Stop(waits::UNORDERED));
                }
                let current = self.current_order_reader(op.batch)?;
                if !current {
                    self.phase(op.batch)?;
                }
                let direct = match (op.batch.timeline, writer.batch.timeline) {
                    (Timeline::Queue(slot), Timeline::Queue(source)) if current => self.waited_a[slot][source].load(Ordering::Acquire) >= writer.batch.value,
                    _ => false,
                };
                if !direct && !self.orders_batch(op.batch, writer.batch)? {
                    return Err(Stop(waits::UNORDERED));
                }
                // Submission gates already enforce a proved side edge in
                // either direction within this slot. A recorded predecessor
                // can stay queued while the dependent recording is built.
                let local_side_edge = matches!((writer.batch.timeline, op.batch.timeline),
                    (Timeline::Queue(writer), Timeline::GraphicsSide(reader))
                    | (Timeline::GraphicsSide(writer), Timeline::Queue(reader)) if writer == reader);
                if phase == Phase::Recorded && op.batch.timeline != writer.batch.timeline && !local_side_edge {
                    return Ok(Dependency::Submit(writer.batch));
                }
                Ok(Dependency::Ready)
            }
            Access::CpuRead { slot } | Access::CpuWrite { slot } => {
                // Readers attached to a game queue need its actual order. A
                // standalone host hook supplies its producer via the sealed
                // resource version and still waits for host publication.
                if let Some(slot) = slot {
                    let q = self.qs.get(slot).ok_or(Stop(waits::MISSING_BATCH))?.lock();
                    let reader = OrderBatch { timeline: Timeline::Queue(slot), value: q.last_value + 1 };
                    drop(q);
                    if !self.orders_batch(reader, writer.batch)? {
                        return Err(Stop(waits::UNORDERED));
                    }
                }
                Ok(match phase {
                    Phase::Recorded => Dependency::Submit(writer.batch),
                    Phase::Submitted => Dependency::Wait(writer.batch),
                    Phase::Completed => Dependency::Ready,
                })
            }
        }
    }

    fn advance(&self, writer: OrderBatch, reader: Access) -> Result<Dependency, Stop> {
        self.phase(writer)?;
        if let Access::Gpu { op, .. } = reader {
            if !self.current_order_reader(op.batch)? {
                return Ok(Dependency::Retry);
            }
            if op.batch == writer || (op.batch.timeline == writer.timeline && writer.value > op.batch.value) {
                return Err(Stop(name::WAIT_CYCLE));
            }
            if !self.orders_batch(op.batch, writer)? {
                self.record_resource_wait(writer, op.batch)?;
            }
            if writer.timeline != op.batch.timeline && !self.submission_ready(writer)? {
                return Ok(if self.current_order_reader(op.batch)? { Dependency::Submit(writer) } else { Dependency::Retry });
            }
            return Ok(Dependency::Retry);
        }
        let (Access::CpuRead { slot } | Access::CpuWrite { slot }) = reader else { unreachable!() };
        if let Some(slot) = slot {
            if writer.timeline == Timeline::Queue(slot) && self.phase(writer)? == Phase::Recorded {
                self.flush(slot)?;
            }
        }
        if !self.submission_ready(writer)? {
            for precursor in self.predecessors(writer)?.batches() {
                if self.orders_batch(precursor, writer)? {
                    return Err(Stop(name::WAIT_CYCLE));
                }
            }
            return Ok(Dependency::Submit(writer));
        }
        if self.phase(writer)? == Phase::Completed {
            return Ok(Dependency::Retry);
        }
        // Only the completion worker publishes command effects.
        let budget = self.cfg.scan.min(Duration::from_millis(2));
        if let Timeline::Queue(slot) = writer.timeline {
            self.wait_done_at(slot, writer.value, budget, super::flipstats::SITE_CPU_READ);
        } else {
            self.wait_wake(SITE_CPU_READ, super::flipstats::SITE_CPU_READ, budget);
        }
        Ok(if self.phase(writer)? == Phase::Completed { Dependency::Retry } else { Dependency::Wait(writer) })
    }

    fn pending_word(&self, reader: Access, request: super::compute::GuestRange, blocked: pending::ReadRefusal) -> Result<Dependency, Stop> {
        self.resolve_pending_word(reader, request, blocked)
    }
}

static GLOBAL: OnceLock<Result<Arc<Spine>, &'static str>> = OnceLock::new();

static COMPLETION: Mutex<Option<std::thread::JoinHandle<()>>> = Mutex::new(None);

pub(super) fn join_completion() -> Result<(), &'static str> {
    let completion = COMPLETION.lock().take();
    if let Some(worker) = completion {
        if worker.thread().id() == std::thread::current().id() {
            return Err("native_completion_self_join");
        }
        worker.join().map_err(|_| "native_completion_worker_panicked")?;
    }
    super::flipstats::report_exit(GLOBAL.get().and_then(|g| g.as_ref().ok()).map(|s| s.as_ref()));
    Ok(())
}

pub(crate) fn report_waits_at_exit() {
    if let Some(spine) = GLOBAL.get().and_then(|g| g.as_ref().ok()) {
        spine.report_active_waits_at_exit();
    }
}

/// The process's spine and its completion worker, built on first use.
pub fn global() -> Result<Arc<Spine>, &'static str> {
    GLOBAL
        .get_or_init(|| {
            let backend = device::VkBackend::new()?;
            let spine = Spine::new(Arc::new(backend), Arc::new(super::effects::LiveHost::new()), Cfg::default());
            let s = spine.clone();
            let completion = std::thread::Builder::new()
                .name("nframe-complete".into())
                .stack_size(1 << 20)
                .spawn(move || {
                    crate::exception::arm_watch_current_thread(false);
                    // Its role and its CPU time per flip (a thread that was in "game and other" before).
                    super::flipstats::register_named_thread(super::flipstats::ROLE_COMPLETE, "nframe-complete");
                    s.run()
                })
                .map_err(|_| "native_completion_worker_unavailable")?;
            *COMPLETION.lock() = Some(completion);
            Ok(spine)
        })
        .clone()
}

/// The ring-full and frame counters (`Spine::ring_full_row`) as row text, if S is running (it never starts S).
pub fn ring_full_row() -> Option<String> {
    GLOBAL.get().and_then(|g| g.as_ref().ok()).map(|s| s.ring_full_row())
}

/// The batch-close and cross-queue order counters (`Spine::close_and_order_row`) as row text, if S is running (it never starts S).
pub fn close_and_order_row() -> Option<String> {
    GLOBAL.get().and_then(|g| g.as_ref().ok()).map(|s| s.close_and_order_row())
}

/// The queues' counters now, if S is running.
pub fn snapshot() -> Option<Vec<QueueSnapshot>> {
    GLOBAL.get().and_then(|g| g.as_ref().ok()).map(|s| s.snapshot())
}

/// K10 and K11 of the l21 fix list: what a cross-queue order after a refused or unknown writer may hold, the wait graph's count of a reader held
/// for a command pool, and the batch closes counted by reason. A fake backend that logs every call and checks that a batch is never submitted
/// before the writers it waits for.
#[cfg(test)]
mod k10_tests {
    use super::*;
    use crate::gpu::GFX;
    use crate::gpu::native_frame::effects::SparseHost;
    use std::sync::atomic::AtomicU64;

    const CS: u32 = 0x50;
    const CS2: u32 = 0x51;
    /// The word the compute reader waits on in the cycle tests (no batch writes it).
    const WORD: u64 = 0x4_0000_9000;

    #[derive(Default)]
    struct Log {
        calls: Mutex<Vec<String>>,
        top: [AtomicU64; MAX_QUEUES],
        done: [AtomicU64; MAX_QUEUES],
        next: AtomicU64,
    }

    impl Backend for Log {
        fn reset_pool(&self, _slot: usize, _pool: usize) -> Result<(), BackendError> {
            Ok(())
        }
        fn begin_cmd(&self, _slot: usize, _pool: usize) -> Result<CmdId, BackendError> {
            Ok(self.next.fetch_add(1, Ordering::SeqCst) + 100)
        }
        fn wait_barrier(&self, _cmd: CmdId) {}
        fn submit(&self, slot: usize, items: &[SubmitItem]) -> Result<(), BackendError> {
            for it in items {
                for (w, &v) in it.waits.iter().enumerate() {
                    assert!(self.top[w].load(Ordering::SeqCst) >= v, "slot {slot} batch {} submitted before its writer {w}:{v}", it.value);
                }
                self.top[slot].fetch_max(it.value, Ordering::SeqCst);
            }
            let values: Vec<String> = items.iter().map(|i| i.value.to_string()).collect();
            self.calls.lock().push(format!("submit {slot} [{}]", values.join(",")));
            Ok(())
        }
        fn value(&self, slot: usize) -> Result<u64, BackendError> {
            Ok(self.done[slot].load(Ordering::SeqCst))
        }
        fn wait_any(&self, _targets: &[(usize, u64)], _timeout: Duration) -> Result<(), BackendError> {
            std::thread::sleep(Duration::from_millis(1));
            Ok(())
        }
    }

    struct Rig {
        log: Arc<Log>,
        spine: Arc<Spine>,
    }

    impl Rig {
        fn new() -> Rig {
            let log = Arc::new(Log::default());
            let cfg = Cfg {
                gpu_stall: Duration::from_millis(60),
                report: Duration::from_millis(90),
                ring_full: Duration::from_millis(60),
                progress_stall: Duration::from_millis(50),
                scan: Duration::from_millis(1),
                cycle_poll: Duration::from_millis(5),
            };
            let spine = Spine::new(log.clone(), Arc::new(SparseHost::new()), cfg);
            Rig { log, spine }
        }

        fn gfx(&self) -> usize {
            self.spine.attach(GFX, "gfx").unwrap()
        }

        fn cs(&self, id: u32) -> usize {
            self.spine.attach(id, &format!("acb{id:#x}")).unwrap()
        }

        /// One batch with a command buffer, closed by a label: its value (not submitted).
        fn batch(&self, slot: usize) -> u64 {
            self.spine.open_cmd(slot).unwrap();
            self.spine.release(slot, vec![Effect::Label { addr: 0x4_0000_1000 + 8 * slot as u64, value: 1, wide: false }]).unwrap()
        }

        fn parked(&self, slot: usize, writer: usize) -> u64 {
            self.spine.parked_a[slot][writer].load(Ordering::SeqCst)
        }

        fn orders(&self) -> (u64, u64, u64) {
            (self.spine.orders_gpu.load(Ordering::Relaxed), self.spine.orders_parked.load(Ordering::Relaxed), self.spine.orders_released.load(Ordering::Relaxed))
        }

        fn set_label_wait(&self, slot: usize, on: bool) {
            if on {
                self.spine.waiting_mask.fetch_or(1 << slot, Ordering::SeqCst);
            } else {
                self.spine.waiting_mask.fetch_and(!(1 << slot), Ordering::SeqCst);
            }
        }
    }

    fn unknown(q: usize) -> waits::Newer {
        waits::Newer { refused: None, unknown: 1 << q }
    }

    /// A wait on a submitted signal goes to the GPU: the waiting queue's next batch carries the wait, is submitted after the signal, and nothing
    /// is parked.
    #[test]
    fn k10_a_wait_on_a_submitted_signal_goes_to_the_gpu() {
        let r = Rig::new();
        let (g, c) = (r.gfx(), r.cs(CS));
        assert_eq!(r.batch(c), 1);
        r.spine.flush(c).unwrap();
        assert_eq!(r.spine.submitted_through(c), 1);
        r.spine.order_after(g, &unknown(c)).unwrap();
        assert_eq!(r.spine.q(g).open.waits[c], 1, "the waiting batch carries the device wait");
        assert!(r.spine.covered(g, c, 1));
        assert_eq!(r.parked(g, c), 0);
        assert_eq!(r.orders(), (1, 0, 0));
        // The next batch of the waiting queue submits (the fake checks that the signal was submitted first).
        assert_eq!(r.batch(g), 1);
        r.spine.flush(g).unwrap();
        assert_eq!(r.spine.submitted_through(g), 1);
        // The same for a refused writer named by its queue.
        let (g2, c2) = (r.cs(CS2), c);
        r.spine.order_after(g2, &waits::Newer { refused: Some(c2), unknown: 0 }).unwrap();
        assert!(r.spine.covered(g2, c2, 1));
    }

    /// Must change nothing: a signal whose batch a running reader will submit (not in a label wait) is a device wait as before, the reader is
    /// asked to submit, and the waiting batch stays closed on the CPU side until it has. Done work and the queue's own work need nothing.
    #[test]
    fn k10_plain_order_is_unchanged_for_a_running_writer_and_for_done_work() {
        let r = Rig::new();
        let (g, c) = (r.gfx(), r.cs(CS));
        assert_eq!(r.batch(c), 1);
        assert_eq!(r.spine.submitted_through(c), 0);
        r.spine.order_after(g, &unknown(c)).unwrap();
        assert_eq!(r.spine.q(g).open.waits[c], 1);
        assert_eq!(r.parked(g, c), 0);
        assert_eq!(r.orders(), (1, 0, 0));
        assert!(r.spine.request[c].load(Ordering::SeqCst), "the writer's reader is asked to submit");
        assert_eq!(r.batch(g), 1);
        r.spine.flush(g).unwrap();
        assert_eq!(r.spine.submitted_through(g), 0, "the waiting batch stays on the CPU side until the signal is submitted");
        r.spine.flush(c).unwrap();
        assert_eq!(r.spine.submitted_through(g), 1, "and goes when it has");
        // Done work needs nothing; neither does the queue's own queue.
        r.log.done[c].store(1, Ordering::SeqCst);
        r.spine.step(Instant::now());
        let before = r.orders();
        let g2 = r.cs(CS2);
        r.spine.order_after(g2, &unknown(c)).unwrap();
        r.spine.order_after(c, &unknown(c)).unwrap();
        assert_eq!(r.orders(), before);
        assert_eq!(r.spine.q(g2).open.waits, [0; MAX_QUEUES]);
    }

    /// A wait on an unsubmitted signal that sits behind a reader's label wait stays on the CPU side (parked, no device wait, the waiting
    /// queue's later batches are not held), and is released as a device wait once the signal is submitted.
    #[test]
    fn k10_a_wait_on_an_unsubmitted_stuck_signal_stays_parked_until_it_is_submitted() {
        let r = Rig::new();
        let (g, c) = (r.gfx(), r.cs(CS));
        assert_eq!(r.batch(c), 1);
        r.set_label_wait(c, true);
        r.spine.order_after(g, &unknown(c)).unwrap();
        assert_eq!(r.parked(g, c), 1);
        assert_eq!(r.spine.q(g).open.waits, [0; MAX_QUEUES], "no device wait: the waiting queue's batches are not held for it");
        assert!(!r.spine.covered(g, c, 1));
        assert_eq!(r.orders(), (0, 1, 0));
        assert_eq!(r.spine.parked_slots.load(Ordering::SeqCst), 1 << g);
        // The queue goes on recording: batches are not held, and the order stays parked while the signal is not submitted.
        assert_eq!(r.batch(g), 1);
        r.spine.flush(g).unwrap();
        assert_eq!(r.spine.submitted_through(g), 1, "the waiting queue's work is not held behind the stuck reader");
        r.spine.open_cmd(g).unwrap();
        assert_eq!(r.parked(g, c), 1);
        assert_eq!(r.orders(), (0, 1, 0));
        // The signal is submitted: the next call releases the order as a device wait for the work recorded from there on.
        r.set_label_wait(c, false);
        r.spine.flush(c).unwrap();
        assert_eq!(r.spine.submitted_through(c), 1);
        r.spine.release_parked(g).unwrap();
        assert_eq!(r.parked(g, c), 0);
        assert_eq!(r.spine.parked_slots.load(Ordering::SeqCst), 0);
        assert_eq!(r.spine.q(g).open.waits[c], 1, "the next batch carries the device wait");
        assert!(r.spine.covered(g, c, 1));
        assert_eq!(r.orders(), (0, 1, 1));
        // Nothing parked: the call is a no-op (must change nothing).
        r.spine.release_parked(g).unwrap();
        assert_eq!(r.orders(), (0, 1, 1));
        assert_eq!(r.spine.closes[g][Close::GpuWait as usize].load(Ordering::Relaxed), 1, "the open batch closed first: only later work waits");
    }

    /// A parked order is also released by a batch's own start (`open_cmd`) and by a label effect (`release`), once the signal is submitted.
    #[test]
    fn k10_a_parked_order_is_released_at_the_next_batch_start_and_at_the_next_effect() {
        for by_open in [true, false] {
            let r = Rig::new();
            let (g, c) = (r.gfx(), r.cs(CS));
            r.batch(c);
            r.set_label_wait(c, true);
            r.spine.order_after(g, &unknown(c)).unwrap();
            r.set_label_wait(c, false);
            r.spine.flush(c).unwrap();
            if by_open {
                r.spine.open_cmd(g).unwrap();
            } else {
                r.spine.release(g, vec![Effect::Label { addr: 0x4_0000_1000, value: 1, wide: false }]).unwrap();
            }
            assert_eq!(r.parked(g, c), 0, "by_open={by_open}");
            assert!(r.spine.covered(g, c, 1), "by_open={by_open}");
            assert_eq!(r.orders(), (0, 1, 1));
        }
    }

    /// Stuck is found through a closed batch that waits on a stuck queue, once per queue; a submitted value and a running queue are not stuck.
    #[test]
    fn k10_stuck_follows_the_closed_batches_waits_and_never_a_submitted_value() {
        let r = Rig::new();
        let (c, d) = (r.cs(CS), r.cs(CS2));
        assert_eq!(r.batch(d), 1);
        r.spine.gpu_wait(c, d, 1).unwrap();
        assert_eq!(r.batch(c), 1, "c's batch 1 waits d's batch 1 and neither is submitted");
        assert!(!r.spine.order_target_stuck(c, 1, &mut 0), "no reader is in a label wait: not stuck");
        r.set_label_wait(d, true);
        assert!(r.spine.order_target_stuck(c, 1, &mut 0), "c's batch waits d's, and d's reader is in a label wait");
        assert!(r.spine.order_target_stuck(d, 1, &mut 0));
        assert!(!r.spine.order_target_stuck(c, 1, &mut (1 << c)), "a queue already asked is not asked again");
        r.spine.flush(d).unwrap();
        assert!(!r.spine.order_target_stuck(d, 1, &mut 0), "a submitted value is never stuck");
        r.spine.flush(c).unwrap();
        assert!(!r.spine.order_target_stuck(c, 1, &mut 0));
    }

    /// The graphics queue holds its three frames, the oldest one's newest batch waits for compute batch 1 that is not submitted; the reader
    /// held for a pool is a waiter of the graph. Gfx batches: 1 and 2 (frame 0, batch 2 waits compute 1), 3 (frame 1), 4 (frame 2).
    fn ring_held_rig() -> (Rig, usize, usize) {
        let r = Rig::new();
        let (g, c) = (r.gfx(), r.cs(CS));
        assert_eq!(r.batch(c), 1);
        assert_eq!(r.batch(g), 1);
        r.spine.gpu_wait(g, c, 1).unwrap();
        assert_eq!(r.batch(g), 2);
        for want in [3, 4] {
            r.spine.flips.fetch_add(1, Ordering::SeqCst);
            assert_eq!(r.batch(g), want);
        }
        (r, g, c)
    }

    /// The compute reader waits on a word the graphics queue wrote before.
    fn compute_waits_on_gfx_word(r: &Rig, g: usize, c: usize) {
        r.spine.hist.lock().insert(WORD, Hist { writers: 1 << g, n: 1, ..Hist::default() });
        let req = WaitReq { addr: WORD, wide: false, func: 3, mask: 0xFFFF_FFFF, reference: 99 };
        r.spine.q(c).waiting = Some(req);
        r.spine.wait_revision.fetch_add(1, Ordering::SeqCst);
        r.set_label_wait(c, true);
    }

    /// A reader held in ring_full by a batch that waits on an unsubmitted batch of a queue whose reader waits on a word the held reader wrote:
    /// that is a cycle (the wait ends by name), and the held reader is named in the evidence.
    #[test]
    fn k10_a_reader_held_in_ring_full_is_a_waiter_of_the_cycle() {
        let (r, g, c) = ring_held_rig();
        compute_waits_on_gfx_word(&r, g, c);
        assert_eq!(r.spine.ring_blocked_on(g), 1 << c, "the oldest held batch waits on compute batch 1, not submitted");
        // Without the held reader in the graph there is no cycle (the label wait alone has a producer: the graphics queue).
        assert!(r.spine.wait_cycle(c).is_none());
        r.spine.ring_held.fetch_or(1 << g, Ordering::SeqCst);
        let edges = r.spine.wait_cycle(c).expect("the held reader and the label wait wait for each other");
        assert!(edges[g].is_some_and(|e| e.ring_full && e.writers == 1 << c));
        assert!(edges[c].is_some_and(|e| !e.ring_full && e.writers == 1 << g));
        // The graphics reader is not in a label wait, so it is never asked for a cycle itself (it only counts).
        assert!(r.spine.waiting_mask.load(Ordering::SeqCst) & (1 << g) == 0);
    }

    /// No cycle when nothing holds the reader but the device: the held batch's signal is submitted (it is the device's own run of the queue), the
    /// held batch waits on nothing, or no reader is held. Plain order unchanged.
    #[test]
    fn k10_no_cycle_with_a_reader_held_in_ring_full_by_a_submitted_signal() {
        let (r, g, c) = ring_held_rig();
        compute_waits_on_gfx_word(&r, g, c);
        r.spine.ring_held.fetch_or(1 << g, Ordering::SeqCst);
        assert!(r.spine.wait_cycle(c).is_some());
        // The compute batch is submitted, and the graphics reader submits what it holds (its first call in `open_cmd_batch`): the held
        // reader's edge is gone.
        r.spine.flush(c).unwrap();
        r.spine.flush(g).unwrap();
        assert_eq!(r.spine.submitted_through(g), 4, "every closed graphics batch is submitted, the one that waited for the compute batch too");
        assert_eq!(r.spine.ring_blocked_on(g), 0);
        assert!(r.spine.wait_cycle(c).is_none(), "the device only has to run the work it holds");
        // Two label waits that wait for each other are a cycle as before, with or without a held reader.
        let r2 = Rig::new();
        let (g2, c2) = (r2.gfx(), r2.cs(CS));
        r2.spine.hist.lock().insert(WORD, Hist { writers: 1 << c2, n: 1, ..Hist::default() });
        r2.spine.hist.lock().insert(WORD + 8, Hist { writers: 1 << g2, n: 1, ..Hist::default() });
        r2.spine.q(g2).waiting = Some(WaitReq { addr: WORD, wide: false, func: 3, mask: 0xFFFF_FFFF, reference: 99 });
        r2.spine.q(c2).waiting = Some(WaitReq { addr: WORD + 8, wide: false, func: 3, mask: 0xFFFF_FFFF, reference: 99 });
        r2.spine.wait_revision.fetch_add(1, Ordering::SeqCst);
        r2.set_label_wait(g2, true);
        r2.set_label_wait(c2, true);
        assert!(r2.spine.wait_cycle(c2).is_some());
        assert!(r2.spine.wait_cycle(g2).is_some());
    }

    /// An unknown writer alone keeps a label wait out of the graph (it polls through flips) unless a reader is held for a pool: then the wait is
    /// in the cycle, by name `wait_cycle`, with no flip to wait for.
    #[test]
    fn k10_an_unknown_writer_alone_joins_the_cycle_only_with_a_held_reader() {
        let (r, g, c) = ring_held_rig();
        compute_waits_on_gfx_word(&r, g, c);
        r.spine.set_word_book(Box::new(move |_, _| {
            let mut unknown = [0u64; MAX_QUEUES];
            unknown[g] = 5;
            waits::Book { refused: None, unknown }
        }));
        assert_eq!(r.spine.word_newer(&WaitReq { addr: WORD, wide: false, func: 3, mask: 0xFFFF_FFFF, reference: 99 }, 0).unknown, 1 << g);
        assert!(r.spine.wait_cycle(c).is_none(), "no reader held: an unknown writer keeps the wait out of the graph, as before");
        r.spine.ring_held.fetch_or(1 << g, Ordering::SeqCst);
        assert!(r.spine.wait_cycle(c).is_some(), "a reader held for a pool: the unknown writer is as stuck as the wait");
    }

    /// A reader held in `open_cmd_batch` for a pool is counted while it waits and not after, by every way out; a call that finds a pool free
    /// never counts.
    #[test]
    fn k10_the_ring_held_bit_is_set_only_while_the_reader_waits_for_a_pool() {
        let r = Rig::new();
        let g = r.gfx();
        for _ in 0..RING {
            r.batch(g);
            r.spine.at_flip(g).unwrap();
        }
        assert_eq!(r.spine.ring_held.load(Ordering::SeqCst), 0, "no pool was waited for");
        let spine = r.spine.clone();
        let t = std::thread::spawn(move || spine.open_cmd(g));
        let began = Instant::now();
        while r.spine.ring_held.load(Ordering::SeqCst) & (1 << g) == 0 {
            assert!(began.elapsed() < Duration::from_secs(5), "the held reader was never counted");
            std::thread::yield_now();
        }
        assert_eq!(t.join().unwrap(), Err(Stop(name::RING_FULL_TIMEOUT)));
        assert_eq!(r.spine.ring_held.load(Ordering::SeqCst), 0);
        // A pool comes free: the call goes through and the bit is clear.
        r.log.done[g].store(RING as u64, Ordering::SeqCst);
        r.spine.step(Instant::now());
        r.spine.open_cmd(g).unwrap();
        assert_eq!(r.spine.ring_held.load(Ordering::SeqCst), 0);
    }

    /// K11: every close that holds something is counted once, under its reason; a flush with nothing open counts nothing (must change nothing);
    /// the last batch of a frame pool is counted beside its reason.
    #[test]
    fn k11_batch_closes_are_counted_by_reason() {
        let r = Rig::new();
        let g = r.gfx();
        let n = |why: Close| r.spine.closes[g][why as usize].load(Ordering::Relaxed);
        r.batch(g);
        assert_eq!((n(Close::Release), n(Close::Flip), n(Close::Flush)), (1, 0, 0));
        r.spine.flush(g).unwrap();
        assert_eq!(n(Close::Flush), 0, "nothing was open: nothing is counted");
        r.spine.open_cmd(g).unwrap();
        r.spine.at_flip(g).unwrap();
        assert_eq!(n(Close::Flip), 1);
        r.spine.open_cmd(g).unwrap();
        r.spine.flush(g).unwrap();
        assert_eq!(n(Close::Flush), 1);
        r.spine.open_cmd(g).unwrap();
        r.spine.mark(g).unwrap();
        assert_eq!(n(Close::Mark), 1);
        r.spine.open_cmd(g).unwrap();
        r.spine.end_submission(g, 1, true).unwrap();
        assert_eq!(n(Close::Submission), 1);
        r.spine.open_cmd(g).unwrap();
        r.spine.before_block(g).unwrap();
        assert_eq!(n(Close::Block), 1);
        r.spine.open_cmd(g).unwrap();
        r.spine.request_flush(g);
        r.spine.poll_request(g).unwrap();
        assert_eq!(n(Close::Request), 1);
        assert_eq!(r.spine.q(g).stats.batches, 7, "one count per closed batch");
        let total: u64 = (0..CLOSE_NAMES.len()).map(|i| r.spine.closes[g][i].load(Ordering::Relaxed)).sum();
        assert_eq!(total, 7);
        let row = r.spine.close_and_order_row();
        for part in [" closes_q0_release=1", " closes_q0_flip=1", " closes_q0_flush=1", " closes_q0_mark=1", " closes_q0_submission=1", " closes_q0_block=1", " closes_q0_request=1", " order_gpu=0 order_parked=0 order_released=0"] {
            assert!(row.contains(part), "{part}: {row}");
        }
        assert!(!row.contains("closes_q1"), "{row}");
    }

    /// K11: a closed batch that waits (`gpu_wait`) and the one a cross-queue order closes are counted as waits; the batch that fills its frame
    /// pool is counted once beside its reason, and the ring row text is exactly what it was.
    #[test]
    fn k11_wait_closes_and_the_frame_cap_are_counted_and_the_ring_row_is_unchanged() {
        let r = Rig::new();
        let (g, c) = (r.gfx(), r.cs(CS));
        assert_eq!(r.spine.ring_full_row(), " frames_begun=0 frames_capped=0", "the ring row has not changed");
        r.batch(c);
        r.spine.flush(c).unwrap();
        r.spine.open_cmd(g).unwrap();
        assert!(r.spine.gpu_wait(g, c, 1).unwrap(), "the open batch had work and closed first");
        assert_eq!(r.spine.closes[g][Close::GpuWait as usize].load(Ordering::Relaxed), 1);
        let cap_before = r.spine.closes_cap_last[g].load(Ordering::Relaxed);
        assert_eq!(cap_before, 0);
        // Fill the frame pool: the batch that is the cap'th of its pool is counted, the next one (a new pool) is not.
        let r = Rig::new();
        let g = r.gfx();
        for _ in 0..FRAME_BATCH_CAP {
            r.batch(g);
        }
        assert_eq!(r.spine.closes_cap_last[g].load(Ordering::Relaxed), 1);
        r.batch(g);
        assert_eq!(r.spine.closes_cap_last[g].load(Ordering::Relaxed), 1);
        assert_eq!(r.spine.closes[g][Close::Release as usize].load(Ordering::Relaxed), u64::from(FRAME_BATCH_CAP) + 1);
        assert!(r.spine.close_and_order_row().contains(" closes_q0_frame_cap_last=1"));
    }
}
