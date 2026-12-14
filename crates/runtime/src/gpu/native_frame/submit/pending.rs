//! Two named refusals of the spine (ex3refuse):
//!
//! * `gpu_read_of_pending_cp_effect`: a GPU read of guest memory (a buffer or window binding, an index range, an indirect
//!   argument: every range the live engine hands the device as a window) whose range overlaps a word that a CPU effect of any
//!   queue has booked and not yet written (a RELEASE_MEM label or clock stamp, or a deferred WRITE_DATA word) is refused by that
//!   name if its value is still unproven. A foreign queue's device timeline can signal before the completion worker writes the
//!   CPU effect. The foreign reader requires completed host publication. A reader on the writer's queue can also prove its
//!   value through its existing same-queue ordering rules (`order_wait`, `mark_streamed`).
//!   For an ordered, already submitted release label, an in-place GPU window can be recorded while submission is deferred.
//!   The slow path tries the reader lock only after dropping the leaf locks. It never waits or flushes a queue.
//! * `write_history_full`: the write history holds `HISTORY_CAP` addresses; a new address past it is not recorded. The overflow
//!   is named in the queue's skip list (`take_hist_full`), apart from the `history_full` count, so a wait on an address the
//!   history could not record is not read as proven. Nothing is pruned.
//!
//! Cost. Per effect booked: one leaf lock and address-ordered insertion for its dwords. Per batch published: one leaf lock of
//! the queue and a retain over its pending effects. Per GPU read range: one acquire load of the queue mask when nothing is pending.
//! Inside a writer's span, two binary bounds restrict work to overlapping words. A refused read checks overlapping lists again (`lowest_blocked`) so that its
//! receipt names the lowest blocked word of every queue and where that blocked run ends. The list locks are leaves (taken under a queue lock by the
//! booking side, never held while taking any other lock), so the check is safe under a recorder's or the image store's lock.

use super::{Effect, MAX_QUEUES, Spine, Stop};
use super::super::{
    compute::GuestRange,
    resource::{
        Access, Backing, Batch, Content, Coverage, Dependency, Operation, Producer, QueueOrder,
        Region, Resource, ResourceVersion, Store, Timeline, VersionId, WriteDeclaration, checked_end,
    },
};
use parking_lot::Mutex;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};

/// A GPU read of a range that a pending CPU effect of some queue will write, not ordered after it.
pub const GPU_READ_OF_PENDING_CP_EFFECT: &str = "gpu_read_of_pending_cp_effect";
/// A new address could not be recorded in the full write history.
pub const WRITE_HISTORY_FULL: &str = "write_history_full";

const READBACK_DESTINATION_UNPROVEN: &str = "cpu_readback_destination_unproven";
const READBACK_SOURCE_CHANGED: &str = "cpu_readback_source_changed";

/// One byte piece selected by resource history for a CPU read. Keep it
/// across progress of its exact GPU batch. History must revalidate the
/// piece and its backing after dropping the lock to make that progress.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CpuReadbackSource {
    version: VersionId,
    writer: Operation,
    output: u32,
    destination: Region,
    bytes: GuestRange,
    backing: Backing,
    side_successor: Option<u64>,
}

impl CpuReadbackSource {
    /// Capture from A's current published version, after its alias and
    /// blocker checks. A skipped or unresolved writer has no byte receipt.
    pub(crate) fn capture(version: &ResourceVersion, bytes: GuestRange) -> Result<Self, Stop> {
        let Producer::Gpu { write, .. } = &version.producer else {
            return Err(Stop(READBACK_DESTINATION_UNPROVEN));
        };
        let mut source = Self::capture_store(version, write.declaration(), write.store(), write.backing(), bytes)?;
        source.side_successor = write.side_successor();
        Ok(source)
    }

    pub(super) fn capture_store(
        version: &ResourceVersion, declaration: &WriteDeclaration, store: &Store,
        recorded_backing: Backing, bytes: GuestRange,
    ) -> Result<Self, Stop> {
        let unproven = Stop(READBACK_DESTINATION_UNPROVEN);
        let end = checked_end(bytes).map_err(|_| unproven)?;
        let covers = |range: GuestRange| {
            range.base <= bytes.base && checked_end(range).is_ok_and(|hi| hi >= end)
        };
        let binding = |region: Region| {
            let (metadata, buffer) = match region.resource {
                Resource::Buffer(buffer) => (false, buffer),
                Resource::Metadata(buffer) => (true, buffer),
                _ => return None,
            };
            let delta = bytes.base.checked_sub(region.bytes.base)?;
            let offset = buffer.offset.checked_add(delta)?;
            (covers(region.bytes) && delta.checked_add(bytes.len)? <= buffer.len
                && offset.checked_add(bytes.len).is_some())
                .then_some((metadata, buffer.buffer, offset))
        };
        let written = match store.overwrite {
            Coverage::Whole => store.region.bytes,
            Coverage::Bytes(written) => written,
            _ => return Err(unproven),
        };
        let backing = recorded_backing.clip(bytes).map_err(|_| unproven)?;
        let destination = binding(store.region).ok_or(unproven)?;
        if declaration.validate().is_err()
            || binding(declaration.reach) != Some(destination)
            || binding(version.region) != Some(destination)
            || version.content != store.content
            || !matches!(store.content, Content::Plain | Content::Clear(super::super::resource::ClearValue::Fill(_)))
            || !covers(written)
            || version.backing.clip(bytes).ok() != Some(backing)
        {
            return Err(unproven);
        }
        Ok(Self {
            version: version.id,
            writer: declaration.op,
            output: declaration.output,
            destination: store.region,
            bytes,
            backing,
            side_successor: None,
        })
    }

    pub(crate) fn backing(self) -> Backing {
        self.backing
    }

    pub(in crate::gpu::native_frame) fn covers_pending(self, slot: usize, value: u64) -> bool {
        match self.writer.batch.timeline {
            Timeline::Queue(owner) => owner == slot && self.writer.batch.value == value,
            Timeline::GraphicsSide(owner) => owner == slot && self.side_successor == Some(value),
            Timeline::SparseBind => false,
        }
    }

    /// Gate the producer of these bytes. A native staging readback also
    /// needs its own copy completion before the CPU can consume it.
    pub(crate) fn dependency(
        self, current: Self, order: &dyn QueueOrder, slot: Option<usize>,
    ) -> Result<Dependency, Stop> {
        if self != current {
            return Err(Stop(READBACK_SOURCE_CHANGED));
        }
        order.dependency(self.writer, Access::CpuRead { slot })
    }
}

/// One dword a CPU effect will write when its batch is done. Both halves of a wide effect share its batch and effect IDs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PendEff {
    start: u64,
    end: u64,
    /// The batch (of the queue whose list holds this) whose completion writes it.
    batch: u64,
    /// The 1-based position of the effect in its batch (`pending_for`'s numbering).
    effect: usize,
    /// The queue's own command stream also wrote the word at its place: a read of the same queue is ordered after it.
    streamed: bool,
    kind: CpuEffect,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum CpuEffect {
    DeferredWord,
    Label,
    ReleaseLabel,
    ClockStamp,
    NoWrite,
}

impl CpuEffect {
    pub(super) fn of(effect: &Effect, release: bool) -> Self {
        match effect {
            Effect::Words { gpu: false, .. } => Self::DeferredWord,
            Effect::Label { .. } if release => Self::ReleaseLabel,
            Effect::Label { .. } => Self::Label,
            Effect::Stamp { .. } => Self::ClockStamp,
            _ => Self::NoWrite,
        }
    }
}

/// An exact overlapping word and the publication state used to reject it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct BlockedWord {
    writer: usize,
    effect: PendEff,
    published: u64,
    waited: u64,
    waited_effect: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ReadRefusal {
    reader: usize,
    pub(crate) start: u64,
    end: u64,
    /// The lowest-addressed blocked word of any queue in the read (not the first one booked): the read is cut before it.
    word: BlockedWord,
    /// Where the contiguous run of blocked words that starts at `word` ends: clear bytes resume here.
    resume: u64,
    /// The first check that refused the read (decided at the first overlap found, so it need not be `word`'s own).
    gate: &'static str,
}

impl ReadRefusal {
    /// How the lowest blocked word divides the read: the bytes before it (what a cut keeps), the contiguous blocked run, and
    /// the rest (clear bytes, and any blocked word further on). Only the refused range, never a guess about the shader.
    pub(crate) fn extent(self) -> (u64, u64, u64) {
        let lo = self.word.effect.start.clamp(self.start, self.end);
        let run_end = self.resume.clamp(lo, self.end);
        (lo - self.start, run_end - lo, self.end - run_end)
    }

    /// Only the matching failed lookup can give a candidate boundary. Never
    /// let a stale receipt, a different CP effect or a zero-length prefix
    /// stand in for a GPU-visible binding. A new lookup rechecks all writers.
    /// The boundary is the lowest blocked word of every queue, so a later-booked or
    /// foreign effect below the first one found cannot fail the retry of the prefix.
    pub(crate) fn before_label(self, base: u64, len: u64) -> Option<u64> {
        let e = self.word.effect;
        if self.start != base || self.end != base.checked_add(len)?
            || !matches!(e.kind, CpuEffect::ReleaseLabel | CpuEffect::Label)
            || e.start >= self.end
        {
            return None;
        }
        let prefix = e.start.checked_sub(base)? & !3;
        (prefix != 0).then_some(prefix)
    }

    /// Independent of the speculative locate trace. Only emit after the dispatch
    /// propagated this placement failure to its terminal hole.
    pub(crate) fn report(self, at: super::super::compute::At, program: u64) {
        const PER_SLOT: u64 = 4;
        static ROWS: [AtomicU64; MAX_QUEUES] = [const { AtomicU64::new(0) }; MAX_QUEUES];
        if ROWS[self.reader].fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| (n < PER_SLOT).then_some(n + 1)).is_err() {
            return;
        }
        let BlockedWord { writer, effect, published, waited, waited_effect } = self.word;
        let foreign = writer != self.reader;
        let wait_covers = waited > effect.batch || (waited == effect.batch && (foreign || waited_effect >= effect.effect as u64));
        let (kept, blocked_run, beyond) = self.extent();
        let ordering = if foreign { "foreign_host_publication_required" } else { "same_queue_effect_unordered" };
        super::warn_rows(&format!(
            "NFRAME LIVE pending_cp_dispatch queue={} submit={} seq={} packet={:#x} program={program:016x} reader_slot={} \
             read={:#x}..{:#x} writer_slot={writer} pending={:#x}..{:#x} batch={} effect={} kind={:?} streamed={} \
             ordering={ordering} gate={} host_published={published} waited_batch={waited} waited_effect={waited_effect} wait_covers={wait_covers} \
             kept={kept:#x} blocked_run={blocked_run:#x} beyond={beyond:#x}",
            at.queue, at.submit, at.seq, at.packet, self.reader, self.start, self.end, effect.start, effect.end,
            effect.batch, effect.effect, effect.kind, effect.streamed, self.gate,
        ));
    }
}

/// Pending effects are kept in address order. Dwords starting up to three
/// bytes before a byte range can still intersect it.
fn overlapping(list: &[PendEff], start: u64, end: u64) -> &[PendEff] {
    let first = list.partition_point(|e| e.end <= start);
    let count = list[first..].partition_point(|e| e.start < end);
    &list[first..first + count]
}

struct GateRefusal {
    reason: &'static str,
    word: Option<BlockedWord>,
}

impl GateRefusal {
    fn new(reason: &'static str) -> Self {
        Self { reason, word: None }
    }

    fn at(reason: &'static str, word: BlockedWord) -> Self {
        Self { reason, word: Some(word) }
    }
}

// The live clip reader also needs to reject effects which have already retired.
// One bounded stamp per touched word, allocated only once a reader opts in.
#[derive(Default)]
struct CpCuts {
    stamp: u64,
    floor: u64,
    words: std::collections::BTreeMap<u64, u64>,
}

impl CpCuts {
    fn note(&mut self, ranges: &[(u64, u64)]) {
        self.stamp += 1;
        for &(start, end) in ranges {
            for word in (start..end).step_by(4) {
                self.words.insert(word, self.stamp);
                if self.words.len() > 4096 {
                    self.words.clear();
                    self.floor = self.stamp;
                    return;
                }
            }
        }
    }

    fn current(&self, lo: u64, hi: u64, since: u64) -> bool {
        lo < hi && since >= self.floor && since <= self.stamp
            && (since == self.stamp || self.words.range(lo.saturating_sub(3)..hi).all(|(_, &s)| s <= since))
    }
}

/// The pending CPU effects of every queue, kept for the GPU readers' check.
pub(super) struct Pend {
    /// Queues with at least one pending CPU effect (bit per slot).
    mask: AtomicU8,
    cuts: OnceLock<Mutex<CpCuts>>,
    /// The span of each queue's pending effects: lowest start and highest end (`lo` is `u64::MAX`, `hi` 0 when none).
    lo: [AtomicU64; MAX_QUEUES],
    hi: [AtomicU64; MAX_QUEUES],
    list: [Mutex<Vec<PendEff>>; MAX_QUEUES],
    /// `Q::waited_effect` of each queue: the effect of the queue's own batch its last same-queue wait covered.
    waited_effect: [AtomicU64; MAX_QUEUES],
    /// Addresses the write history could not record, not yet named in a skip list.
    hist_full: [AtomicU64; MAX_QUEUES],
}

impl Default for Pend {
    fn default() -> Pend {
        Pend {
            cuts: OnceLock::new(),
            mask: AtomicU8::new(0),
            lo: std::array::from_fn(|_| AtomicU64::new(u64::MAX)),
            hi: std::array::from_fn(|_| AtomicU64::new(0)),
            list: std::array::from_fn(|_| Mutex::new(Vec::new())),
            waited_effect: std::array::from_fn(|_| AtomicU64::new(0)),
            hist_full: std::array::from_fn(|_| AtomicU64::new(0)),
        }
    }
}

/// The ranges the CPU writes when `e`'s batch is done: the words of a deferred WRITE_DATA (not words the queue's stream wrote
/// alone, `gpu: true`), a label (32 or 64 bits) or a clock stamp (64 bits when `wide`, else the low 32). Nothing for an interrupt or a flip ticket.
pub(super) fn cpu_ranges(e: &Effect) -> Vec<(u64, u64)> {
    match e {
        Effect::Words { words, gpu: false, .. } => words.iter().map(|&(a, _)| (a, a + 4)).collect(),
        Effect::Words { gpu: true, .. } => Vec::new(),
        Effect::Label { addr, wide, .. } => vec![(*addr, *addr + if *wide { 8 } else { 4 })],
        Effect::Stamp { addr, wide, .. } => vec![(*addr, *addr + if *wide { 8 } else { 4 })],
        Effect::Eop { .. } | Effect::FlipReady { .. } | Effect::PresentCopy { .. } => Vec::new(),
    }
}

impl Pend {
    pub(super) fn overlaps_words(&self, slot: usize, words: &[(u64, u32)]) -> bool {
        if self.mask.load(Ordering::Acquire) & (1 << slot) == 0 {
            return false;
        }
        let list = self.list[slot].lock();
        words.iter().any(|&(addr, _)| !overlapping(&list, addr, addr.saturating_add(4)).is_empty())
    }

    pub(super) fn latest_overlap(&self, slot: usize, start: u64, end: u64) -> u64 {
        if self.mask.load(Ordering::Acquire) & (1 << slot) == 0
            || end <= self.lo[slot].load(Ordering::Acquire)
            || start >= self.hi[slot].load(Ordering::Acquire)
        {
            return 0;
        }
        overlapping(&self.list[slot].lock(), start, end).iter().map(|e| e.batch).max().unwrap_or(0)
    }

    /// An effect of `slot`'s batch `batch`, at position `effect` in it, that writes `ranges` when the batch is done.
    pub(super) fn note(&self, slot: usize, batch: u64, effect: usize, ranges: &[(u64, u64)], kind: CpuEffect) {
        if ranges.is_empty() {
            return;
        }
        let mut l = self.list[slot].lock();
        for &(start, end) in ranges {
            for word in (start..end).step_by(4) {
                let index = l.partition_point(|e| e.start <= word);
                l.insert(index, PendEff { start: word, end: word + 4, batch, effect, streamed: false, kind });
            }
            self.lo[slot].fetch_min(start, Ordering::Release);
            self.hi[slot].fetch_max(end, Ordering::Release);
        }
        self.mask.fetch_or(1 << slot, Ordering::Release);
        drop(l);
        // No nested leaf locks. The pending list is visible until publication,
        // and the history is installed before this booking returns.
        if let Some(cuts) = self.cuts.get() { cuts.lock().note(ranges); }
    }

    fn clip_current(&self, lo: u64, hi: u64, since: u64) -> bool {
        let Some(cuts) = self.cuts.get() else { return false };
        let mask = self.mask.load(Ordering::Acquire);
        for slot in 0..MAX_QUEUES {
            if mask & (1 << slot) != 0 && hi > self.lo[slot].load(Ordering::Acquire) && lo < self.hi[slot].load(Ordering::Acquire)
                && !overlapping(&self.list[slot].lock(), lo, hi).is_empty()
            { return false; }
        }
        cuts.lock().current(lo, hi, since)
    }

    /// Every batch of `slot` up to `done` has run its effects: they are written, no longer pending.
    pub(super) fn retire(&self, slot: usize, done: u64) {
        let mut l = self.list[slot].lock();
        l.retain(|e| e.batch > done);
        if l.is_empty() {
            self.mask.fetch_and(!(1 << slot), Ordering::Release);
            self.lo[slot].store(u64::MAX, Ordering::Release);
            self.hi[slot].store(0, Ordering::Release);
        } else {
            self.lo[slot].store(l[0].start, Ordering::Release);
            self.hi[slot].store(l[l.len() - 1].end, Ordering::Release);
        }
    }

    /// The queue's stream wrote `words` of its batch `batch` at their place (a deferred word that a CPU effect also writes). The
    /// CPU effects are written in order, the word's own last: the value the stream holds is the one the memory ends with, for
    /// the word and for the effects of this queue's earlier batches (or earlier in this one) to the same dword.
    pub(super) fn mark_streamed(&self, slot: usize, batch: u64, words: &[(u64, u32)]) {
        let mut l = self.list[slot].lock();
        for &(addr, _) in words {
            let first = l.partition_point(|e| e.start < addr);
            for e in l[first..].iter_mut().take_while(|e| e.start == addr) {
                if e.batch <= batch {
                    e.streamed = true;
                }
            }
        }
    }
}

/// `DS_LIVE_PENDING_CP_PROBE=1` traces any refusal. A hexadecimal address limits the trace to reads covering that address.
/// Report at most 32 refusals and release the pending-list lock before logging.
fn note_refusal(reader: usize, writer: usize, start: u64, end: u64, e: PendEff) {
    static PROBE: OnceLock<Option<u64>> = OnceLock::new();
    static ROWS: AtomicU64 = AtomicU64::new(0);
    let Some(addr) = *PROBE.get_or_init(|| {
        let raw = std::env::var("DS_LIVE_PENDING_CP_PROBE").ok()?;
        if raw == "1" {
            return Some(0);
        }
        u64::from_str_radix(raw.trim_start_matches("0x"), 16).ok().filter(|&addr| addr != 0)
    }) else {
        return;
    };
    if addr != 0 && !(start..end).contains(&addr) {
        return;
    }
    if ROWS.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| (n < 32).then_some(n + 1)).is_ok() {
        super::warn_rows(&format!(
            "NFRAME WAIT pending_cp_effect reader_slot={reader} writer_slot={writer} read={start:#x}..{end:#x} pending={:#x}..{:#x} batch={} effect={} streamed={}",
            e.start, e.end, e.batch, e.effect, e.streamed,
        ));
    }
}

impl Spine {
    /// The blocked lookup is evidence about one exact range, not its extent.
    /// Resolve the current blocker and force the caller to repeat the full lookup.
    pub(super) fn resolve_pending_word(&self, reader: Access, request: GuestRange, blocked: ReadRefusal) -> Result<Dependency, Stop> {
        let end = request.base.checked_add(request.len).ok_or(Stop(GPU_READ_OF_PENDING_CP_EFFECT))?;
        let slot = match reader {
            Access::Gpu { op, .. } => match op.batch.timeline {
                Timeline::Queue(slot) | Timeline::GraphicsSide(slot) => Some(slot),
                Timeline::SparseBind => None,
            },
            Access::CpuRead { slot } | Access::CpuWrite { slot } => slot,
        };
        if request.base != blocked.start || end != blocked.end || slot != Some(blocked.reader) {
            return Err(Stop(GPU_READ_OF_PENDING_CP_EFFECT));
        }
        let Some((word, _)) = self.lowest_blocked(blocked.reader, request.base, end) else {
            return Ok(Dependency::Retry);
        };
        // A still-pending replacement is a new dependency. Reread the original
        // range even if the word that produced the original refusal retired.
        let writer = Batch { timeline: Timeline::Queue(word.writer), value: word.effect.batch };
        if word.writer != blocked.reader && word.waited < writer.value {
            return Err(Stop(GPU_READ_OF_PENDING_CP_EFFECT));
        }
        if let Access::Gpu { op, .. } = reader {
            if op.batch.timeline != Timeline::Queue(blocked.reader) || self.open_value(blocked.reader) != op.batch.value {
                return Ok(Dependency::Retry);
            }
        }
        let access = Access::CpuRead { slot };
        if self.phase(writer)? == super::super::resource::Phase::Completed {
            return Ok(Dependency::Retry);
        }
        self.advance(writer, access)
    }

    pub(crate) fn clip_cp_stamp(&self) -> u64 {
        self.pend.cuts.get_or_init(Default::default).lock().stamp
    }

    pub(crate) fn clip_cp_current(&self, lo: u64, hi: u64, since: u64) -> bool {
        self.pend.clip_current(lo, hi, since)
    }

    /// Strict predicate for callers without a direct, host-coherent device window.
    pub fn gpu_read_hits_cp_effect(&self, reader: usize, start: u64, end: u64) -> bool {
        self.gpu_read_cp_window(reader, start, end, || None::<()>).is_err()
    }

    /// None takes the ordinary path. Some is a retained direct import whose
    /// device submission is gated. Never schedule a snapshot or a host read.
    #[inline]
    pub(crate) fn gpu_read_cp_window<T>(
        &self, reader: usize, start: u64, end: u64, imported: impl FnOnce() -> Option<T>,
    ) -> Result<Option<T>, ReadRefusal> {
        let mask = self.pend.mask.load(Ordering::Acquire);
        if mask == 0 || end <= start {
            return Ok(None);
        }
        for writer in (0..MAX_QUEUES).filter(|&w| mask & (1 << w) != 0) {
            if let Some(mut word) = self.pend_unordered(reader, writer, start, end) {
                if writer != reader {
                    word.waited = self.waited_a[reader][writer].load(Ordering::Acquire);
                }
                let veto = if writer == reader {
                    GateRefusal::new("same_queue")
                } else if word.effect.kind != CpuEffect::ReleaseLabel {
                    GateRefusal::new("effect_not_release_label")
                } else if word.waited < word.effect.batch {
                    GateRefusal::new("device_wait_not_covering")
                } else if self.submitted_a[writer].load(Ordering::Acquire) < word.effect.batch {
                    GateRefusal::new("writer_not_submitted")
                } else if let Some(window) = imported() {
                    match self.defer_for_labels(reader, start, end) {
                        Ok(()) => return Ok(Some(window)),
                        Err(veto) => veto,
                    }
                } else {
                    GateRefusal::new("direct_import_unavailable")
                };
                note_refusal(reader, writer, start, end, word.effect);
                // The gate above came from the first overlap found (booking order, lowest slot first). The cut must come from the
                // lowest address of all of them. If every word was published meanwhile the read stays refused as decided, at its own word.
                let own = veto.word.unwrap_or(word);
                let (word, resume) = self.lowest_blocked(reader, start, end).unwrap_or((own, own.effect.end));
                return Err(ReadRefusal { reader, start, end, word, resume, gate: veto.reason });
            }
        }
        Ok(None)
    }

    /// The lowest-addressed word of `start..end` that neither publication nor same-queue ordering covers, over every writer, and
    /// where the contiguous run of such words from it ends. Refusal path only (a usual read finds nothing pending). Cost: one leaf
    /// lock per queue whose span meets the read, a scan of its list and a sort of the blocked words. Nothing waits or flushes.
    fn lowest_blocked(&self, reader: usize, start: u64, end: u64) -> Option<(BlockedWord, u64)> {
        let p = &self.pend;
        let mask = p.mask.load(Ordering::Acquire);
        let mut words = Vec::new();
        for w in (0..MAX_QUEUES).filter(|&w| mask & (1 << w) != 0) {
            if end <= p.lo[w].load(Ordering::Acquire) || start >= p.hi[w].load(Ordering::Acquire) {
                continue;
            }
            let l = p.list[w].lock();
            for &e in overlapping(&l, start, end) {
                if let Some(mut word) = self.pend_blocked(reader, w, e) {
                    if w != reader {
                        word.waited = self.waited_a[reader][w].load(Ordering::Acquire);
                    }
                    words.push(word);
                }
            }
        }
        words.sort_unstable_by_key(|w| (w.effect.start, w.writer, w.effect.batch));
        let lowest = *words.first()?;
        let mut run_end = lowest.effect.end;
        for w in &words[1..] {
            if w.effect.start > run_end {
                break;
            }
            run_end = run_end.max(w.effect.end);
        }
        Some((lowest, run_end))
    }

    #[cold]
    fn defer_for_labels(&self, reader: usize, start: u64, end: u64) -> Result<(), GateRefusal> {
        // Recheck every overlap, including a second writer or a later effect
        // beyond the original wait. Do not change scheduling on a refusal.
        let mut words: [Option<BlockedWord>; MAX_QUEUES] = [None; MAX_QUEUES];
        let mask = self.pend.mask.load(Ordering::Acquire);
        for (w, target) in words.iter_mut().enumerate() {
            if mask & (1 << w) == 0 || end <= self.pend.lo[w].load(Ordering::Acquire)
                || start >= self.pend.hi[w].load(Ordering::Acquire)
            {
                continue;
            }
            let Some(list) = self.pend.list[w].try_lock() else { return Err(GateRefusal::new("overlap_scan_busy")) };
            for &effect in overlapping(&list, start, end) {
                let Some(mut word) = self.pend_blocked(reader, w, effect) else { continue };
                if w == reader || effect.kind != CpuEffect::ReleaseLabel {
                    if w != reader {
                        word.waited = self.waited_a[reader][w].load(Ordering::Acquire);
                    }
                    return Err(GateRefusal::at("overlap_cannot_defer", word));
                }
                if target.is_none_or(|old| effect.batch > old.effect.batch) {
                    *target = Some(word);
                }
            }
        }
        // The caller can own recorder or image locks. Never block acquiring Q.
        let Some(mut q) = self.qs[reader].try_lock() else { return Err(GateRefusal::new("reader_queue_busy")) };
        if q.stopped || self.check(&q).is_err() {
            return Err(GateRefusal::new("reader_queue_stopped"));
        }
        for mut word in words.into_iter().flatten() {
            word.waited = q.waited[word.writer];
            if word.waited < word.effect.batch {
                return Err(GateRefusal::at("overlap_wait_not_covering", word));
            }
            if self.submitted_a[word.writer].load(Ordering::Acquire) < word.effect.batch {
                return Err(GateRefusal::at("overlap_writer_not_submitted", word));
            }
        }
        let (after, side_after) = (q.last_value, q.side_last);
        if let Some(p) = q.publication.as_ref() {
            if p.ready(self) {
                q.publication = None;
            } else if (after, side_after) != (p.after, p.side_after) {
                // Do not prolong the hold on a closed batch with a later target.
                if let Some(mut word) = words.into_iter().flatten().find(|word| p.targets[word.writer] < word.effect.batch) {
                    word.waited = q.waited[word.writer];
                    return Err(GateRefusal::at("closed_publication_hold", word));
                }
                return Ok(());
            }
        }
        let targets = words.map(|word| word.map_or(0, |word| word.effect.batch));
        let p = q.publication.get_or_insert(super::Publication { after, side_after, targets });
        for (target, v) in p.targets.iter_mut().zip(targets) {
            *target = (*target).max(v);
        }
        Ok(())
    }

    fn pend_unordered(&self, reader: usize, w: usize, start: u64, end: u64) -> Option<BlockedWord> {
        let p = &self.pend;
        if end <= p.lo[w].load(Ordering::Acquire) || start >= p.hi[w].load(Ordering::Acquire) {
            return None;
        }
        let l = p.list[w].lock();
        overlapping(&l, start, end).iter().find_map(|&e| self.pend_blocked(reader, w, e))
    }

    /// The matching word when neither publication nor same-queue ordering covers it.
    fn pend_blocked(&self, reader: usize, writer: usize, effect: PendEff) -> Option<BlockedWord> {
        let published = self.done_a[writer].load(Ordering::Acquire);
        if published >= effect.batch {
            return None;
        }
        // A foreign device wait orders GPU work, not the CPU effect.
        let mut word = BlockedWord { writer, effect, published, waited: 0, waited_effect: 0 };
        if writer != reader {
            return Some(word);
        }
        // A same-queue wait can cover the exact effect, not just its batch.
        word.waited = self.waited_a[reader][writer].load(Ordering::Acquire);
        if effect.streamed || word.waited > effect.batch {
            return None;
        }
        if word.waited == effect.batch {
            word.waited_effect = self.pend.waited_effect[writer].load(Ordering::Acquire);
            if effect.effect as u64 <= word.waited_effect {
                return None;
            }
        }
        Some(word)
    }

    /// The queue's stream also wrote `words` of its batch `batch` at their place (`LiveCp::cpu_words`, `stream`).
    pub fn mark_streamed(&self, slot: usize, batch: u64, words: &[(u64, u32)]) {
        self.pend.mark_streamed(slot, batch, words);
    }

    /// Addresses the history could not record on queue `slot` since the last call: named `write_history_full` in the skip list.
    pub fn take_hist_full(&self, slot: usize) -> u64 {
        self.pend.hist_full[slot].swap(0, Ordering::AcqRel)
    }

    pub(super) fn pend_hist_full(&self, slot: usize) {
        self.pend.hist_full[slot].fetch_add(1, Ordering::AcqRel);
    }

    pub(super) fn pend_waited_effect(&self, slot: usize, effect: usize) {
        self.pend.waited_effect[slot].store(effect as u64, Ordering::Release);
    }

    /// Pending CPU effects across queues (a diagnosis).
    pub fn pending_cp_effects(&self) -> usize {
        self.pend.list.iter().map(|l| l.lock().len()).sum()
    }
}

#[test]
fn live_clip_deferred_words_are_vetoes_even_after_publication() {
    let p = Pend::default();
    let cuts = p.cuts.get_or_init(Default::default);
    p.note(0, 4, 1, &cpu_ranges(&Effect::Stamp { addr: 32, at: 0, wide: true }), CpuEffect::ClockStamp);
    let cursor = cuts.lock().stamp;
    assert!(!p.clip_current(39, 40, cursor));
    assert!(p.clip_current(40, 48, 0));
    p.retire(0, 4);
    assert!(!p.clip_current(39, 40, 0));
    assert!(p.clip_current(39, 40, cursor));
    p.note(1, 5, 1, &cpu_ranges(&Effect::Label { addr: 40, value: 0, wide: false }), CpuEffect::ReleaseLabel);
    p.retire(1, 5);
    assert!(!p.clip_current(40, 41, cursor));
    assert!(p.clip_current(39, 40, cursor));
    cuts.lock().note(&[(128, 128 + 4 * 4097)]);
    assert!(!p.clip_current(39, 40, cursor));
}
