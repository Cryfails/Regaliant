//! Unmapped-entry proof. The submit owner supplies the execution and game-order evidence.
//!
//! A submission owns its budget and a single publication record, including for walks
//! that never get a stamp. Nothing in this module waits for a producer or a seal.

use super::*;

mod record;
pub(in crate::gpu) mod serial;
pub(super) mod submit;
pub(in crate::gpu) use record::Shared;
pub(super) use record::{credit_at, publish_current, record_cause, record_reason};

const ENTRIES_MAX: usize = 32;
const WORDS_MAX: usize = 4096;
const TARGETS_MAX: usize = 32;
const VISITS_MAX: usize = 4096;
const LIFETIMES_MAX: usize = 256;

thread_local! {
    /// The words one entry's walk reads (`Submission::prepare_from`), reused by the next submit of the thread.
    static WORDS: RefCell<Vec<u32>> = const { RefCell::new(Vec::new()) };
}
// The high bit belongs to the base key, including while its index changes.
pub(super) const COLLISION: u64 = 1 << 63;

/// The discriminant is the cause's counter in `COUNTER_NAMES`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) enum Cause {
    Identity,
    History,
    Origin,
    Snapshot,
    Budget,
    Contended,
    /// The submit's game words were not read (`ue_serial_unread`).
    SerialUnread = 12,
    /// The words read again differ from the ones the submit used (`ue_serial_words_differ`).
    SerialWordsDiffer = 13,
    /// No game edge to the entry the queue ran before this one (`ue_serial_no_edge`).
    SerialNoEdge = 14,
    /// The game edge names an entry other than the one the queue ran before (`ue_serial_crossed`).
    SerialCrossed = 15,
    /// The submit's flags byte is not zero (`ue_serial_flags`).
    SerialFlags = 16,
    /// The group's first submit has no proven link to the job before it (`ue_serial_handoff`, `serial::Handoff`).
    SerialHandoff = 17,
}

impl Cause {
    const ALL: [Cause; 12] = [
        Cause::Identity, Cause::History, Cause::Origin, Cause::Snapshot, Cause::Budget, Cause::Contended,
        Cause::SerialUnread, Cause::SerialWordsDiffer, Cause::SerialNoEdge, Cause::SerialCrossed, Cause::SerialFlags,
        Cause::SerialHandoff,
    ];
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) enum Refusal {
    Ue(Cause),
    Stamp(StampRefusal),
}

impl Refusal {
    pub(in crate::gpu) fn stamp(self) -> StampRefusal {
        match self {
            Self::Ue(_) => StampRefusal::UnmappedEntry,
            Self::Stamp(reason) => reason,
        }
    }
}

impl From<StampRefusal> for Refusal {
    fn from(reason: StampRefusal) -> Self {
        Self::Stamp(reason)
    }
}

impl From<Cause> for Refusal {
    fn from(cause: Cause) -> Self {
        Self::Ue(cause)
    }
}

type Verdict<T> = Result<T, Refusal>;

pub(super) fn active(epoch: u64) -> bool {
    epoch != 0 && EPOCH.load(Acquire) == epoch
}

pub(super) fn unmapped_shadow(epoch: u64) -> Option<&'static Shadow> {
    // The legacy scan carries no lease through execution. The bounded path
    // carries only its own execution-covered scan into ordered apply.
    active(epoch).then_some(&Shadow::Unknown)
}

pub(super) enum Work {
    Reserve,
    Copy,
    Scan,
    Allocate,
    Decode,
    Claim,
    Clock,
    Counter,
}

#[cfg(test)]
thread_local! { static WORK: Cell<[usize; 8]> = const { Cell::new([0; 8]) }; }

#[inline]
pub(super) fn probe(_work: Work) {
    #[cfg(test)]
    WORK.with(|counts| {
        let mut updated = counts.get();
        updated[_work as usize] += 1;
        counts.set(updated);
    });
}

/// Tests: the work probes taken on this thread (`probe`), and a reset.
#[cfg(test)]
pub(in crate::gpu::native_pass::clip::stamp) fn work_counts() -> [usize; 8] {
    WORK.with(Cell::get)
}

#[cfg(test)]
pub(in crate::gpu::native_pass::clip::stamp) fn reset_work() {
    WORK.with(|counts| counts.set([0; 8]));
}

/// Tests: UE learns of a write it cannot name (what a later contended or unproven submission does).
#[cfg(test)]
pub(in crate::gpu::native_pass::clip::stamp) fn mark_unknown(epoch: u64) {
    report_epoch(epoch).expect("an armed UE for the epoch").unknown();
}

/// Tests: runs `f` while another owner holds UE's ordered state, as a concurrent bind would.
#[cfg(test)]
pub(in crate::gpu::native_pass::clip::stamp) fn with_state_held<R>(epoch: u64, f: impl FnOnce() -> R) -> R {
    let armed = report_epoch(epoch).expect("an armed UE for the epoch");
    let _held = armed.state.lock();
    f()
}

#[derive(Clone, Copy)]
struct Budget {
    entries: usize,
    words: usize,
    targets: usize,
    visits: usize,
}

impl Budget {
    fn new() -> Self {
        Self {
            entries: ENTRIES_MAX,
            words: WORDS_MAX,
            targets: TARGETS_MAX,
            visits: VISITS_MAX,
        }
    }

    fn charge(left: &mut usize, amount: usize) -> Verdict<()> {
        *left = left.checked_sub(amount).ok_or(Cause::Budget)?;
        Ok(())
    }

    fn visit(&mut self, amount: usize) -> Verdict<()> {
        Self::charge(&mut self.visits, amount)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) struct Lifetime {
    pub object: u64,
    pub stamp_generation: u64,
    pub route_generation: u64,
    pub begin: u64,
    pub end: u64,
    pub cursor: u64,
    /// Identity of the witnessed game construction in both generation domains.
    pub construction: u64,
}

#[derive(Clone, Copy)]
pub(in crate::gpu) enum Lifecycle {
    Construct(Lifetime),
    Retire {
        lifetime: Lifetime,
        witness: u64,
    },
    Reset(Lifetime),
    Grow(Lifetime),
    Failure(Lifetime, StampRefusal),
    /// Publish before either producer's sticky early return, independently of collision.
    Conflict(Lifetime),
}

struct Life {
    key: Lifetime,
    retired: Option<u64>,
    reset: bool,
    failure: Option<StampRefusal>,
    conflict: bool,
    used: AtomicBool,
}

impl Life {
    fn matches(&self, key: Lifetime) -> bool {
        // The checked cursor advances within the same lifetime.
        Lifetime {
            cursor: key.cursor,
            ..self.key
        } == key
    }

    fn failure(&self) -> Verdict<()> {
        if self.conflict {
            return Err(StampRefusal::SharedWriter.into());
        }
        self.failure.map_or(Ok(()), |reason| Err(reason.into()))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) struct Occurrence {
    pub epoch: u64,
    pub queue: u32,
    pub original: u32,
    pub ordinal: u32,
    pub base: u64,
    pub words: u32,
}

impl Occurrence {
    fn span(self) -> Verdict<Range<u64>> {
        span(self.base, self.words)
    }
}

fn span(base: u64, words: u32) -> Verdict<Range<u64>> {
    let end = base
        .checked_add(u64::from(words) * 4)
        .ok_or(StampRefusal::UnmappedEntry)?;
    if words == 0 || base == 0 {
        return Err(StampRefusal::UnmappedEntry.into());
    }
    if base & 3 != 0 {
        return Err(StampRefusal::GapMisaligned.into());
    }
    Ok(base..end)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) enum Route {
    Mapped,
    Duplicate,
    Slotless,
}

#[derive(Clone, Copy)]
pub(in crate::gpu) struct Entry {
    pub occurrence: Occurrence,
    pub route: Route,
    /// A pre-existing refusal, excluding the two UE diagnoses themselves.
    pub veto: Option<StampRefusal>,
}

impl Entry {
    /// Classify an accepted occurrence under `prepare_from`'s bounded metadata visit.
    pub(in crate::gpu) fn indexed(occurrence: Occurrence) -> Self {
        let mut entry = Self {
            occurrence,
            route: Route::Mapped,
            veto: None,
        };
        if !active(occurrence.epoch) {
            entry.veto = Some(StampRefusal::Unapplied);
        } else if !READY.load(Relaxed) {
            entry.veto = Some(StampRefusal::Image);
        } else if LOST.load(Relaxed) {
            entry.veto = Some(StampRefusal::HookLost);
        } else if let Err(reason) = occurrence.span() {
            entry.veto = Some(reason.stamp());
        } else {
            match TABLE.get().map_or(Err(UnmappedEntry::NoLiveSlot), |table| {
                table.by_base(occurrence.base)
            }) {
                Ok(slot) => match StampRefusal::from_code(slot.failed.load(Acquire)) {
                    Some(StampRefusal::UnmappedEntry) => entry.route = Route::Duplicate,
                    veto => entry.veto = veto,
                },
                Err(UnmappedEntry::NoLiveSlot) => entry.route = Route::Slotless,
                Err(UnmappedEntry::DuplicateBase) => entry.route = Route::Duplicate,
                Err(_) => entry.veto = Some(StampRefusal::UnmappedEntry),
            }
        }
        entry
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) struct Position {
    pub queue: u32,
    pub submission: u64,
    pub ordinal: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) enum Predecessor {
    Start,
    GameSerial(Position),
    GameSync(Position),
}

#[derive(Clone, Copy)]
pub(in crate::gpu) enum AcceptedUse {
    First,
    Repeat,
    Unknown,
}

#[derive(Clone, Copy)]
pub(in crate::gpu) struct Sealed {
    pub occurrence: Occurrence,
    pub position: Position,
    pub predecessor: Predecessor,
    pub lifetime: Lifetime,
    pub offset_words: u32,
    pub accepted_use: AcceptedUse,
}

/// One lifetime of the same storage execution consumes, or an all-writer content
/// version lease. The owner must keep the lease live through consumption and
/// detect version loss, wrap and write-restore. A mapping generation alone is insufficient.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) struct Content {
    pub token: u64,
    pub map_generation: u64,
}

#[derive(Clone, Copy)]
pub(in crate::gpu) struct Call {
    pub occurrence: Occurrence,
    pub parent: Option<Lifetime>,
    pub path: [u64; MAX_DEPTH as usize],
    pub depth: usize,
    pub base: u64,
    pub words: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) struct Pair {
    pub occurrence: Occurrence,
    pub path: [u64; MAX_DEPTH as usize],
    pub depth: usize,
    pub lifetime: Option<Lifetime>,
    pub block: u64,
    pub table: u64,
    pub index: u32,
    pub register: u32,
    pub word: u32,
}

#[derive(Clone, Copy)]
pub(in crate::gpu) enum Use {
    Main,
    Worker,
    Admission,
    Credit,
}

/// Owner adapters may supply proof and vetoes. Only execution words enter the fold.
/// Each successful operation is a bounded, nonblocking read or validation.
pub(in crate::gpu) trait Proofs {
    /// Submit owner. A host sequence number is only used to match the seal.
    fn seal(&self, _: Occurrence, _: u64) -> Verdict<Sealed> {
        Err(Cause::Identity.into())
    }
    /// SW. An absent producer publication or unknown prior use is not clean history.
    fn producer_complete(&self, _: Occurrence, _: Lifetime) -> bool {
        false
    }
    /// Positive evidence of a guest write outside HLE.
    fn guest_write(&self, _: Occurrence) -> bool {
        false
    }
    /// Execution owner. Covers root, child, pair data and the governing headers.
    fn content(&self, _: Occurrence) -> Verdict<Content> {
        Err(Cause::Snapshot.into())
    }
    /// Validates the lease on every use. Return StreamChanged for a witnessed mutation.
    fn check_content(&self, _: Content) -> Verdict<()> {
        Err(Cause::Snapshot.into())
    }
    /// Reads from the leased execution storage. Refuse any range the lease does not cover.
    fn read(&self, _: Content, _: u64, _: &mut [u32]) -> Verdict<()> {
        Err(Cause::Snapshot.into())
    }
    /// SW. Identifies a reached child at this parent call path and execution occurrence.
    fn child(&self, _: Call) -> Verdict<Lifetime> {
        Err(Cause::Identity.into())
    }
    /// SW. Proves the pair window, including its governing header, before table reads.
    fn pair_window(&self, _: Call, _: Content, _: u64, _: Range<u64>) -> Verdict<()> {
        Err(StampRefusal::BlockWindow.into())
    }
    /// SW. Matches and consumes an exact receipt once, after the game supplied the word.
    fn pair_receipt(&self, _: Pair) -> Verdict<()> {
        Err(StampRefusal::PairUnreceipted.into())
    }
    /// SW. Confirms no producer receipt in the executed region was left unaccounted for.
    fn receipts_complete(&self, _: Call) -> Verdict<()> {
        Err(Cause::History.into())
    }
    /// PW / capture owner. Preserve the existing wait, shader, sequence and draw checks.
    fn use_veto(&self, _: Occurrence, _: u64, _: Use) -> Verdict<()> {
        Err(StampRefusal::ShaderWriteUnknown.into())
    }
    /// The same veto for the draw's full execution site (address, depth and call path),
    /// which is what names one execution when a buffer runs from two call sites.
    fn use_veto_at(&self, occurrence: Occurrence, site: Site, stage: Use) -> Verdict<()> {
        self.use_veto(occurrence, site.address, stage)
    }
    /// Covers intervening work and the inherited governing source through this use.
    fn inherited(&self, _: Occurrence, _: Content) -> Verdict<()> {
        Err(Cause::Snapshot.into())
    }
    /// SW. An entry whose pass has no record yet, but whose construction is sealed (root and children) and whose
    /// writes were walked from the game's own words: those writes, and whether the words hold a draw or a dispatch.
    /// Only a complete walk is returned; an unwalked entry has none, and its writes are unknown.
    fn sealed_writes(&self, _: Occurrence) -> Option<(&[Range<u64>], bool)> {
        None
    }
}

#[derive(Clone, Copy)]
enum Value {
    Unknown(Refusal),
    Default,
    Word(u32, Content),
}

#[derive(Clone, Copy)]
enum Change {
    Set(u32),
    Clear,
    Push,
    Pop,
    PushClear,
}

struct State {
    history: Vec<Life>,
    unattributed: Vec<Range<u64>>,
    writes: Vec<Range<u64>>,
    previous: Option<Position>,
    value: Value,
    stack: [Value; STACK],
    depth: usize,
    below: Refusal,
}

impl State {
    fn new() -> Self {
        let unseeded = Value::Unknown(StampRefusal::Unseeded.into());
        Self {
            history: Vec::with_capacity(LIFETIMES_MAX),
            unattributed: Vec::with_capacity(LIFETIMES_MAX),
            writes: Vec::with_capacity(WRITE_RANGES),
            previous: None,
            value: unseeded,
            stack: [unseeded; STACK],
            depth: 0,
            below: StampRefusal::PopEmpty.into(),
        }
    }

    fn lose(&mut self, reason: Refusal) {
        self.value = Value::Unknown(reason);
        self.depth = 0;
        self.below = reason;
    }

    fn change(&mut self, effect: Change, content: Content) {
        match effect {
            Change::Set(word) => self.value = Value::Word(word, content),
            Change::Clear => self.value = Value::Default,
            Change::Push | Change::PushClear => {
                if self.depth == STACK {
                    self.lose(StampRefusal::StackOverflow.into());
                } else {
                    self.stack[self.depth] = self.value;
                    self.depth += 1;
                }
                if matches!(effect, Change::PushClear) {
                    self.value = Value::Default;
                }
            }
            Change::Pop => {
                self.value = if self.depth == 0 {
                    Value::Unknown(self.below)
                } else {
                    self.depth -= 1;
                    self.stack[self.depth]
                };
            }
        }
    }
}

const COUNTER_NAMES: [&str; 18] = [
    "ue_identity_ambiguous",
    "ue_history_lost",
    "ue_origin_unknown",
    "ue_snapshot_unproven",
    "ue_budget_exhausted",
    "ue_contended",
    "ue_duplicate_bound",
    "ue_slotless_bound",
    "ue_shadow_unknown",
    "ue_snapshot_words",
    "ue_prepare_us",
    "ue_bind_us",
    // The serial receipt's refusals, in `Cause` order from 12.
    "ue_serial_unread",
    "ue_serial_words_differ",
    "ue_serial_no_edge",
    "ue_serial_crossed",
    "ue_serial_flags",
    "ue_serial_handoff",
];

/// Epoch-owned. Owners retain this handle, never a mutable global current epoch.
pub(in crate::gpu) struct Armed {
    epoch: u64,
    state: Mutex<State>,
    history_lost: AtomicBool,
    unattributed_suffix: AtomicBool,
    unknown_writes: AtomicBool,
    possible_unlisted: AtomicBool,
    counts: [AtomicU64; COUNTER_NAMES.len()],
}

// The report keeps the last armed epoch after stop. Runtime paths must use `active`.
static CURRENT: RwLock<Option<Arc<Armed>>> = RwLock::new(None);

pub(super) fn publish_epoch(epoch: u64) {
    if let Some(armed) = Armed::new(epoch) {
        *CURRENT.write() = Some(armed);
    }
}

pub(super) fn report_epoch(epoch: u64) -> Option<Arc<Armed>> {
    CURRENT.read().as_ref().filter(|armed| armed.epoch == epoch).cloned()
}

pub(super) fn record_identity(epoch: u64) {
    if active(epoch)
        && let Some(current) = CURRENT.try_read()
        && let Some(armed) = current.as_ref().filter(|armed| armed.epoch == epoch)
    {
        armed.count_refusal(Cause::Identity.into());
    }
}

pub(super) fn record_unproved_writes(epoch: u64) {
    if !active(epoch) { return; }
    // Publish the veto even if the UE history and telemetry are contended.
    sw::unknown_writes(epoch);
    if let Some(current) = CURRENT.try_read()
        && let Some(armed) = current.as_ref().filter(|armed| armed.epoch == epoch)
    {
        armed.unknown();
    }
}

impl Armed {
    pub(in crate::gpu) fn new(epoch: u64) -> Option<Arc<Self>> {
        if !active(epoch) {
            return None;
        }
        probe(Work::Allocate);
        let armed = Arc::new(Self {
            epoch,
            state: Mutex::new(State::new()),
            history_lost: AtomicBool::new(false),
            unattributed_suffix: AtomicBool::new(false),
            unknown_writes: AtomicBool::new(false),
            possible_unlisted: AtomicBool::new(false),
            counts: [const { AtomicU64::new(0) }; COUNTER_NAMES.len()],
        });
        active(epoch).then_some(armed)
    }

    pub(in crate::gpu) fn publish(&self, epoch: u64, event: Lifecycle) -> bool {
        if epoch != self.epoch || !active(epoch) {
            return false;
        }
        let Some(mut state) = self.state.try_lock() else {
            if active(epoch) {
                self.history_lost.store(true, Release);
            }
            return false;
        };
        if !active(epoch) {
            return false;
        }
        probe(Work::Scan);
        let ok = match event {
            Lifecycle::Construct(key) => {
                if key.object == 0
                    || key.stamp_generation == 0
                    || key.route_generation == 0
                    || key.construction == 0
                    || key.begin == 0
                    || key.begin & 3 != 0
                    || key.begin >= key.end
                    || !(key.begin..=key.end).contains(&key.cursor)
                    || state.history.len() == LIFETIMES_MAX
                    || state.history.iter().any(|life| {
                        life.key.object == key.object
                            && life.key.stamp_generation == key.stamp_generation
                    })
                {
                    false
                } else {
                    state.history.push(Life {
                        key,
                        retired: None,
                        reset: false,
                        failure: None,
                        conflict: false,
                        used: AtomicBool::new(false),
                    });
                    true
                }
            }
            Lifecycle::Retire { lifetime, witness } => state
                .history
                .iter_mut()
                .find(|life| life.matches(lifetime))
                .is_some_and(|life| {
                    if witness <= lifetime.construction || life.retired.is_some() {
                        return false;
                    }
                    life.retired = Some(witness);
                    true
                }),
            Lifecycle::Reset(key) => state
                .history
                .iter_mut()
                .find(|life| life.matches(key))
                .is_some_and(|life| {
                    life.reset = true;
                    true
                }),
            Lifecycle::Grow(key) => state
                .history
                .iter_mut()
                .find(|life| life.matches(key))
                .is_some_and(|life| {
                    life.failure.get_or_insert(StampRefusal::Grown);
                    true
                }),
            Lifecycle::Failure(key, reason) => state
                .history
                .iter_mut()
                .find(|life| life.matches(key))
                .is_some_and(|life| {
                    life.failure.get_or_insert(reason);
                    true
                }),
            Lifecycle::Conflict(key) => state
                .history
                .iter_mut()
                .find(|life| life.matches(key))
                .is_some_and(|life| {
                    life.conflict = true;
                    true
                }),
        };
        if !ok {
            self.history_lost.store(true, Release);
        }
        ok && active(epoch)
    }

    /// `ue_prepare_us` plus `ue_bind_us`, in ticks (the split report's submit-all total).
    pub(super) fn submit_ticks(&self) -> u64 {
        ["ue_prepare_us", "ue_bind_us"].iter()
            .filter_map(|name| COUNTER_NAMES.iter().position(|each| each == name))
            .fold(0, |sum, index| sum.saturating_add(self.counts[index].load(Relaxed)))
    }

    fn count(&self, index: usize, amount: u64) {
        if amount != 0 && active(self.epoch) {
            probe(Work::Counter);
            self.counts[index].fetch_add(amount, Relaxed);
        }
    }

    fn count_refusal(&self, reason: Refusal) {
        if let Refusal::Ue(cause) = reason {
            self.count(cause as usize, 1);
        }
    }

    fn unknown(&self) {
        if active(self.epoch) {
            self.unknown_writes.store(true, Release);
            self.possible_unlisted.store(true, Release);
            self.count(8, 1);
        }
    }

    pub(in crate::gpu) fn possible_unlisted(&self) -> bool {
        active(self.epoch) && self.possible_unlisted.load(Acquire)
    }

    /// Tests read whether UE published the epoch's writes as unknown.
    #[cfg(test)]
    pub(in crate::gpu) fn writes_poisoned(&self) -> bool {
        self.unknown_writes.load(Acquire)
    }
}

/// Call before SW terminates the existing CLIP_STAMP row.
pub(in crate::gpu) fn append_row(out: &mut String, armed: &Armed, report_epoch: u64, hz: u64) {
    if report_epoch != armed.epoch || report_epoch == 0 {
        return;
    }
    for (name, count) in COUNTER_NAMES.iter().zip(&armed.counts) {
        let count = count.load(Relaxed);
        if name.ends_with("_us") {
            let _ = write!(out, " {name}={:.1}", count as f64 * 1e6 / hz.max(1) as f64);
        } else {
            let _ = write!(out, " {name}={count}");
        }
    }
    serial::append_counters(out);
}

const PENDING: u32 = 0;
const BOUND: u32 = 1;
const STAMP_CODE: u32 = 2;
const UE_CODE: u32 = STAMP_CODE + StampRefusal::ALL.len() as u32;

impl Refusal {
    fn code(self) -> u32 {
        match self {
            Self::Ue(cause) => UE_CODE + cause as u32,
            Self::Stamp(reason) => STAMP_CODE + reason as u32,
        }
    }

    fn from_code(code: u32) -> Self {
        match code.checked_sub(UE_CODE).and_then(|index| {
            Cause::ALL.iter().find(|cause| **cause as u32 == index)
        }) {
            Some(&cause) => cause.into(),
            None => StampRefusal::from_code(code.saturating_sub(STAMP_CODE - 1))
                .unwrap_or(StampRefusal::Unapplied)
                .into(),
        }
    }
}

struct RecordEntry {
    status: AtomicU32,
    occurrence: OnceLock<Occurrence>,
    content: OnceLock<Content>,
}

/// Shared once per submission. Hold this even for empty cells and compact refusals.
pub(in crate::gpu) struct SubmissionRecord {
    armed: Arc<Armed>,
    entries: [RecordEntry; ENTRIES_MAX],
    /// Low word is the reason; high word is the first refused ordinal.
    suffix: AtomicU64,
}

impl SubmissionRecord {
    fn new(armed: &Arc<Armed>) -> Self {
        Self {
            armed: Arc::clone(armed),
            suffix: AtomicU64::new(u64::MAX),
            entries: std::array::from_fn(|_| RecordEntry {
                status: AtomicU32::new(PENDING),
                occurrence: OnceLock::new(),
                content: OnceLock::new(),
            }),
        }
    }

    fn refuse_suffix(&self, first: usize, reason: Refusal) {
        if !active(self.armed.epoch) {
            return;
        }
        self.armed.unknown();
        self.armed.unattributed_suffix.store(true, Release);
        self.suffix
            .fetch_min(((first as u64) << 32) | u64::from(reason.code()), Release);
        self.armed.count_refusal(reason);
    }

    /// PW, admission and final credit call this before using any cached success.
    /// The address alone names a draw only in the entry's own words (depth zero).
    pub(in crate::gpu) fn check_use(
        &self,
        ordinal: u32,
        draw: u64,
        stage: Use,
        proofs: &impl Proofs,
    ) -> Verdict<()> {
        let site = Site {
            address: draw,
            depth: 0,
            path: [0; MAX_DEPTH as usize],
        };
        self.check_use_at(ordinal, site, stage, proofs)
    }

    /// The same check keyed on the draw's full execution site.
    pub(in crate::gpu) fn check_use_at(
        &self,
        ordinal: u32,
        site: Site,
        stage: Use,
        proofs: &impl Proofs,
    ) -> Verdict<()> {
        self.check(ordinal, site, stage, proofs).map(|_| ())
    }

    /// What the submission's bind decided for one entry: its occurrence and content when it is bound,
    /// otherwise the refusal it was given. Reads only; no proof is consulted.
    fn entry_state(&self, ordinal: u32) -> Verdict<(Occurrence, Content)> {
        if !active(self.armed.epoch) {
            return Err(StampRefusal::Unapplied.into());
        }
        let suffix = self.suffix.load(Acquire);
        if u64::from(ordinal) >= suffix >> 32 {
            return Err(Refusal::from_code(suffix as u32));
        }
        let entry = self.entries.get(ordinal as usize).ok_or(Cause::Identity)?;
        match entry.status.load(Acquire) {
            BOUND => {}
            PENDING => return Err(Cause::Identity.into()),
            reason => return Err(Refusal::from_code(reason)),
        }
        let occurrence = *entry.occurrence.get().ok_or(Cause::Identity)?;
        let content = *entry.content.get().ok_or(Cause::Snapshot)?;
        Ok((occurrence, content))
    }

    /// The use-time checks that need no draw: the entry's bind, its lease and the epoch's sticky flags.
    pub(in crate::gpu) fn check_entry(&self, ordinal: u32, proofs: &impl Proofs) -> Verdict<()> {
        let (_, content) = self.entry_state(ordinal)?;
        check_content(proofs, content)?;
        self.flags()
    }

    fn flags(&self) -> Verdict<()> {
        if !active(self.armed.epoch) {
            return Err(StampRefusal::Unapplied.into());
        }
        if self.armed.history_lost.load(Acquire) {
            return Err(Cause::History.into());
        }
        if self.armed.unknown_writes.load(Acquire) {
            return Err(StampRefusal::WritesUnknown.into());
        }
        Ok(())
    }

    fn check(
        &self,
        ordinal: u32,
        site: Site,
        stage: Use,
        proofs: &impl Proofs,
    ) -> Verdict<(Occurrence, Content)> {
        let (occurrence, content) = self.entry_state(ordinal)?;
        proofs.use_veto_at(occurrence, site, stage)?;
        check_content(proofs, content)?;
        self.flags()?;
        Ok((occurrence, content))
    }
}

fn check_content(proofs: &impl Proofs, content: Content) -> Verdict<()> {
    if content.token == 0 {
        return Err(Cause::Snapshot.into());
    }
    if MAP_GEN.load(Acquire) != content.map_generation {
        return Err(StampRefusal::Mapping.into());
    }
    proofs.check_content(content)
}

struct Plan {
    entry: Entry,
    effects: Range<usize>,
    reads: Range<usize>,
    writes: Range<usize>,
    children: Range<usize>,
    pairs: Range<usize>,
    content: Option<Content>,
    refusal: Option<Refusal>,
    complete: bool,
    draws: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) struct Site {
    pub address: u64,
    pub depth: usize,
    pub path: [u64; MAX_DEPTH as usize],
}

#[derive(Clone, Copy)]
enum Action {
    Effect(Change),
    Draw(Site),
}

#[derive(Clone, Copy)]
pub(in crate::gpu) struct Walk {
    pub ordinal: u32,
    pub begin: u64,
    pub end: u64,
}

struct Child {
    call: Call,
    lifetime: Lifetime,
}

pub(in crate::gpu) struct Submission {
    record: Arc<SubmissionRecord>,
    budget: Budget,
    plans: Vec<Plan>,
    effects: Vec<Action>,
    reads: Vec<Range<u64>>,
    writes: Vec<Range<u64>>,
    children: Vec<Child>,
    pairs: Vec<Pair>,
    values: Vec<(Site, Value)>,
    bound_values: [Range<usize>; ENTRIES_MAX],
    snapshot_words: u64,
    finished: bool,
}

impl Submission {
    /// Caller replaces the legacy per-entry prepare/second-scan path for this submission.
    pub(in crate::gpu) fn prepare(
        armed: &Arc<Armed>,
        entries: &[Entry],
        proofs: &impl Proofs,
    ) -> Option<Self> {
        Self::prepare_from(armed, entries.len(), |index| entries[index], proofs)
    }

    /// Check the length before asking the caller for any accepted metadata or
    /// probing the base index. The caller supplies one bounded visit per entry.
    pub(in crate::gpu) fn prepare_from(
        armed: &Arc<Armed>,
        len: usize,
        mut entry_at: impl FnMut(usize) -> Entry,
        proofs: &impl Proofs,
    ) -> Option<Self> {
        if !active(armed.epoch) {
            return None;
        }
        probe(Work::Clock);
        let started = flightrec::now();
        let oversized = len > ENTRIES_MAX;
        probe(Work::Allocate);
        let mut submission = Self {
            record: Arc::new(SubmissionRecord::new(armed)),
            budget: Budget::new(),
            plans: Vec::new(),
            effects: Vec::new(),
            reads: Vec::new(),
            writes: Vec::new(),
            children: Vec::new(),
            pairs: Vec::new(),
            values: Vec::new(),
            bound_values: std::array::from_fn(|_| 0..0),
            snapshot_words: 0,
            finished: false,
        };
        if oversized {
            submission.record.refuse_suffix(0, Cause::Budget.into());
            if active(armed.epoch) {
                armed.count(10, flightrec::now().saturating_sub(started));
            }
            return Some(submission);
        }
        if len != 0 {
            probe(Work::Reserve);
            submission.plans.reserve_exact(len);
            submission.effects.reserve_exact(VISITS_MAX);
            submission
                .reads
                .reserve_exact(ENTRIES_MAX + TARGETS_MAX + 2 * ENTRIES_MAX);
            submission.writes.reserve_exact(WORDS_MAX);
            submission.children.reserve_exact(TARGETS_MAX);
            submission.pairs.reserve_exact(WORDS_MAX / 2);
            submission.values.reserve_exact(VISITS_MAX);
        }
        // The snapshot buffer is the thread's own, kept between submits: no allocation after the first.
        let mut words = WORDS.take();
        words.clear();
        if len != 0 {
            words.reserve(WORDS_MAX);
        }
        for index in 0..len {
            if !active(armed.epoch) {
                return None;
            }
            if Budget::charge(&mut submission.budget.entries, 1).is_err()
                || submission.budget.visit(PROBES + 1).is_err()
            {
                submission.record.refuse_suffix(index, Cause::Budget.into());
                break;
            }
            let plan = submission.capture(index, entry_at(index), proofs, &mut words);
            if plan.refusal == Some(Cause::Budget.into()) {
                submission.record.refuse_suffix(index, Cause::Budget.into());
                break;
            }
            submission.plans.push(plan);
        }
        if !active(armed.epoch) {
            return None;
        }
        armed.count(9, submission.snapshot_words);
        armed.count(10, flightrec::now().saturating_sub(started));
        WORDS.set(words);
        Some(submission)
    }

    pub(in crate::gpu) fn record(&self) -> Option<Arc<SubmissionRecord>> {
        active(self.record.armed.epoch).then(|| Arc::clone(&self.record))
    }

    fn capture(
        &mut self,
        index: usize,
        entry: Entry,
        proofs: &impl Proofs,
        words: &mut Vec<u32>,
    ) -> Plan {
        let occurrence = entry.occurrence;
        let mut plan = Plan {
            entry,
            effects: self.effects.len()..0,
            reads: self.reads.len()..0,
            writes: self.writes.len()..0,
            children: self.children.len()..0,
            pairs: self.pairs.len()..0,
            content: None,
            refusal: None,
            complete: false,
            draws: false,
        };
        let result = (|| {
            if occurrence.epoch != self.record.armed.epoch || occurrence.ordinal as usize != index {
                return Err(Cause::Identity.into());
            }
            occurrence.span()?;
            let content = proofs.content(occurrence)?;
            check_content(proofs, content)?;
            plan.content = Some(content);
            let call = Call {
                occurrence,
                parent: None,
                path: [0; MAX_DEPTH as usize],
                depth: 0,
                base: occurrence.base,
                words: occurrence.words,
            };
            words.clear();
            self.walk(call, content, proofs, words, &mut plan)?;
            check_content(proofs, content)
        })();
        plan.effects.end = self.effects.len();
        plan.reads.end = self.reads.len();
        plan.writes.end = self.writes.len();
        plan.children.end = self.children.len();
        plan.pairs.end = self.pairs.len();
        plan.complete = result.is_ok();
        if let Err(reason) = result {
            plan.refusal = Some(reason);
        }
        if active(self.record.armed.epoch) {
            let record = &self.record.entries[index];
            let _ = record.occurrence.set(occurrence);
            if let Some(content) = plan.content {
                let _ = record.content.set(content);
            }
        }
        plan
    }

    fn read(
        &mut self,
        content: Content,
        base: u64,
        output: &mut [u32],
        proofs: &impl Proofs,
    ) -> Verdict<()> {
        if !active(self.record.armed.epoch) {
            return Err(StampRefusal::Unapplied.into());
        }
        Budget::charge(&mut self.budget.words, output.len())?;
        self.budget.visit(1)?;
        probe(Work::Copy);
        proofs.read(content, base, output)?;
        self.snapshot_words += output.len() as u64;
        self.reads.push(span(base, output.len() as u32)?);
        Ok(())
    }

    fn walk(
        &mut self,
        call: Call,
        content: Content,
        proofs: &impl Proofs,
        words: &mut Vec<u32>,
        plan: &mut Plan,
    ) -> Verdict<()> {
        use StampRefusal as S;
        let start = words.len();
        let length = call.words as usize;
        if length > self.budget.words {
            return Err(Cause::Budget.into());
        }
        span(call.base, call.words)?;
        words.resize(start + length, 0);
        self.read(content, call.base, &mut words[start..], proofs)?;
        let mut offset = start;
        while offset < start + length {
            self.budget.visit(1)?;
            probe(Work::Decode);
            let address = call.base + (offset - start) as u64 * 4;
            let header = words[offset];
            let count = ((header >> 16) & 0x3fff) as usize;
            match header >> 30 {
                2 => {
                    offset += 1;
                    continue;
                }
                0 => return Err(S::Type0.into()),
                3 if count == 0x3fff => {
                    offset += 1;
                    continue;
                }
                3 => {}
                _ => return Err(S::GapMisaligned.into()),
            }
            let total = count + 2;
            if offset + total > start + length {
                return Err(S::GapMisaligned.into());
            }
            let payload = &words[offset + 1..offset + total];
            let Some((kind, aux)) = classify(header, &payload[..payload.len().min(6)]) else {
                offset += total;
                continue;
            };
            let len = total.min(HEAD_WORDS);
            let mut head = [0; HEAD_WORDS];
            head[..len].copy_from_slice(&words[offset..offset + len]);
            let form = Form {
                addr: address,
                kind,
                aux,
                head,
                len,
                value: 0,
            };
            let predicated = header & 1 != 0;
            let effect = match kind {
                Kind::Set | Kind::Load | Kind::Op | Kind::Clear if predicated => {
                    plan.refusal.get_or_insert(S::Predicated.into());
                    None
                }
                Kind::Set => Some(Change::Set(
                    words[offset + (u32::from(CLIP_REGISTER) - aux) as usize + 2],
                )),
                Kind::Load => match self.pair(call, content, &form, proofs, words) {
                    Ok(word) => word.map(Change::Set),
                    Err(reason)
                        if reason == Cause::Budget.into() || reason == S::Mapping.into() =>
                    {
                        return Err(reason);
                    }
                    Err(reason) => {
                        plan.refusal.get_or_insert(reason);
                        None
                    }
                },
                Kind::Clear => Some(Change::Clear),
                Kind::Op => match aux {
                    0 => Some(Change::Clear),
                    1 => Some(Change::Push),
                    2 => Some(Change::Pop),
                    3 => Some(Change::PushClear),
                    _ => {
                        plan.refusal.get_or_insert(S::ContextOp.into());
                        None
                    }
                },
                Kind::RegWrite => {
                    plan.refusal.get_or_insert(S::RegisterWrite.into());
                    None
                }
                Kind::Draw => {
                    self.budget.visit(1)?;
                    plan.draws = true;
                    self.effects.push(Action::Draw(Site {
                        address,
                        depth: call.depth,
                        path: call.path,
                    }));
                    None
                }
                Kind::MemWrite => {
                    self.budget.visit(1)?;
                    self.writes
                        .push(memory_target(&form).ok_or(S::MemoryWrite)?);
                    None
                }
                Kind::Indirect => {
                    let Some((target, size, chain)) = jump_of(&form)? else {
                        return Err(S::Indirect.into());
                    };
                    if size != 0 {
                        if call.depth == MAX_DEPTH as usize {
                            return Err(S::ChainDepth.into());
                        }
                        Budget::charge(&mut self.budget.targets, 1)?;
                        let mut child = Call {
                            depth: call.depth + 1,
                            base: target,
                            words: size,
                            ..call
                        };
                        child.path[call.depth] = address;
                        let lifetime = proofs.child(child)?;
                        self.children.push(Child {
                            call: child,
                            lifetime,
                        });
                        child.parent = Some(lifetime);
                        self.walk(child, content, proofs, words, plan)?;
                    }
                    if chain {
                        break;
                    }
                    None
                }
                Kind::Cond => return Err(S::Conditional.into()),
                Kind::Branch => return Err(S::Branch.into()),
                Kind::Rewind => return Err(S::Rewind.into()),
                Kind::WaitWrite => return Err(S::WaitWrite.into()),
                Kind::Changed => return Err(S::HeaderChanged.into()),
                Kind::Unknown if (header >> 8) & 0xff == op::CONTEXT_CONTROL => {
                    return Err(S::Shadowing.into());
                }
                Kind::Unknown => return Err(S::UnknownOpcode.into()),
            };
            if let Some(effect) = effect {
                self.budget.visit(1)?;
                self.effects.push(Action::Effect(effect));
            }
            offset += total;
        }
        words.truncate(start);
        Ok(())
    }

    fn pair(
        &mut self,
        call: Call,
        content: Content,
        form: &Form,
        proofs: &impl Proofs,
        words: &mut Vec<u32>,
    ) -> Verdict<Option<u32>> {
        if form.len != 4
            || form.head[0] != crate::hle::libs::agc::pm4_hdr(op::LOAD_CONTEXT_REG_INDEX, 3, false)
        {
            return Err(StampRefusal::BlockHeader.into());
        }
        let table = u64::from(form.head[1]) | u64::from(form.head[2]) << 32;
        let count = form.head[3];
        if count == 0 {
            return Ok(None);
        }
        if count > 4096 {
            return Err(StampRefusal::BlockCount.into());
        }
        let dwords = count.checked_mul(2).ok_or(StampRefusal::BlockCount)?;
        let range = span(table, dwords).map_err(|_| StampRefusal::BlockTable)?;
        if overlaps(&range, &call.occurrence.span()?) {
            return Err(StampRefusal::BlockTable.into());
        }
        Budget::charge(&mut self.budget.targets, 1)?;
        proofs.pair_window(call, content, form.addr, range)?;
        if dwords as usize > self.budget.words {
            return Err(Cause::Budget.into());
        }
        let start = words.len();
        words.resize(start + dwords as usize, 0);
        let result = (|| {
            self.read(content, table, &mut words[start..], proofs)?;
            let mut last = None;
            for (index, pair) in words[start..].chunks_exact(2).enumerate() {
                self.budget.visit(1)?;
                let [register, word] = [pair[0], pair[1]];
                if register > u16::MAX as u32 {
                    return Err(StampRefusal::BlockOffset.into());
                }
                if register == u32::from(CLIP_REGISTER) {
                    self.pairs.push(Pair {
                        occurrence: call.occurrence,
                        path: call.path,
                        depth: call.depth,
                        lifetime: call.parent,
                        block: form.addr,
                        table,
                        index: index as u32,
                        register,
                        word,
                    });
                    last = Some(word);
                }
            }
            Ok(last)
        })();
        words.truncate(start);
        result
    }

    /// The submit owner calls once after sealing. Walk enumeration must itself
    /// be bounded (the owner can pass an oversized slice to refuse it at once).
    pub(in crate::gpu) fn apply(&mut self, sequence: u64, walks: &[Walk], proofs: &impl Proofs) {
        if !active(self.record.armed.epoch) || self.finished {
            return;
        }
        let record = Arc::clone(&self.record);
        let armed = &record.armed;
        self.finished = true;
        probe(Work::Clock);
        let started = flightrec::now();
        let before = self.snapshot_words;
        if let Err(reason) = self.charge_walks(walks) {
            record.refuse_suffix(0, reason);
        } else if !self.plans.is_empty() {
            // This is the only acquisition on the UE ordered path.
            if let Some(mut state) = armed.state.try_lock() {
                for index in 0..self.plans.len() {
                    if !active(armed.epoch) {
                        return;
                    }
                    let result = self.bind(index, sequence, &mut state, proofs);
                    match result {
                        Err(reason) if reason == Cause::Budget.into() => {
                            record.refuse_suffix(index, reason);
                            state.lose(reason);
                            break;
                        }
                        Err(reason) => {
                            let plan = &self.plans[index];
                            let graphics = plan.entry.occurrence.queue == crate::gpu::GFX;
                            if graphics {
                                state.lose(reason);
                            }
                            if active(armed.epoch) {
                                if plan.draws || (!graphics && !plan.writes.is_empty()) {
                                    armed.possible_unlisted.store(true, Release);
                                }
                                armed.count_refusal(reason);
                                record.entries[index].status.store(reason.code(), Release);
                            }
                        }
                        Ok(()) => {
                            if !active(armed.epoch) {
                                return;
                            }
                            match self.plans[index].entry.route {
                                Route::Duplicate => armed.count(6, 1),
                                Route::Slotless => armed.count(7, 1),
                                Route::Mapped => {}
                            }
                            record.entries[index].status.store(BOUND, Release);
                        }
                    }
                }
            } else {
                record.refuse_suffix(0, Cause::Contended.into());
            }
        }
        if !active(armed.epoch) {
            return;
        }
        armed.count(9, self.snapshot_words - before);
        armed.count(11, flightrec::now().saturating_sub(started));
    }

    fn charge_walks(&mut self, walks: &[Walk]) -> Verdict<()> {
        self.budget.visit(walks.len())?;
        for walk in walks {
            let plan = self
                .plans
                .get(walk.ordinal as usize)
                .ok_or(Cause::Identity)?;
            let range = plan.entry.occurrence.span()?;
            if walk.begin >= walk.end || walk.begin < range.start || walk.end > range.end {
                return Err(Cause::Identity.into());
            }
            self.budget.visit(plan.effects.len())?;
        }
        Ok(())
    }

    fn bind(
        &mut self,
        index: usize,
        sequence: u64,
        state: &mut State,
        proofs: &impl Proofs,
    ) -> Verdict<()> {
        let entry = self.plans[index].entry;
        let span = entry.occurrence.span();
        let headers = self.reads.len();
        let receipt = self.sealed(index, sequence, state, proofs);
        if let Err(reason) = receipt
            && matches!(reason, Refusal::Ue(Cause::Identity | Cause::History))
        {
            if let Ok(span) = &span
                && state.unattributed.len() < LIFETIMES_MAX
            {
                state.unattributed.push(span.clone());
            } else {
                self.record.armed.history_lost.store(true, Release);
            }
        }
        if receipt == Err(Cause::Budget.into()) {
            return Err(Cause::Budget.into());
        }
        if entry.route == Route::Slotless && !proofs.guest_write(entry.occurrence) {
            self.record.armed.count_refusal(Cause::Origin.into());
        }
        let plan = &self.plans[index];

        // The same captured scan serves late refusals. Only execution-covered,
        // completely scanned writes can be carried forward as known.
        let known = plan.complete
            && plan
                .content
                .is_some_and(|content| check_content(proofs, content).is_ok());
        let unknown_before = self.record.armed.unknown_writes.load(Acquire);
        // No record for the entry: nothing of UE's own scan is execution-covered. A sealed construction's writes
        // that SW walked from the game's words are known all the same, as for any other refused entry.
        let sealed = if known || receipt.is_ok() { None } else { proofs.sealed_writes(entry.occurrence) };
        if known && state.writes.len() + plan.writes.len() <= WRITE_RANGES {
            self.budget.visit(plan.writes.len())?;
            state
                .writes
                .extend_from_slice(&self.writes[plan.writes.clone()]);
            if plan.draws && receipt.is_err() && active(self.record.armed.epoch) {
                self.record.armed.possible_unlisted.store(true, Release);
            }
        } else if let Some((writes, draws)) = sealed
            && state.writes.len() + writes.len() <= WRITE_RANGES
        {
            self.budget.visit(writes.len())?;
            state.writes.extend_from_slice(writes);
            if draws && active(self.record.armed.epoch) {
                self.record.armed.possible_unlisted.store(true, Release);
            }
        } else {
            self.record.armed.unknown();
        }
        // Compute work contributes writes and dispatch reach only. It does
        // not establish graphics context state.
        if entry.occurrence.queue != crate::gpu::GFX {
            return Err(StampRefusal::Unapplied.into());
        }
        if let Some(refusal) = entry.veto {
            return Err(refusal.into());
        }
        let content = receipt?;
        if unknown_before {
            return Err(StampRefusal::WritesUnknown.into());
        }
        if let Some(reason) = plan.refusal {
            return Err(reason);
        }
        if !known {
            return Err(Cause::Snapshot.into());
        }
        if self.record.armed.unknown_writes.load(Acquire) {
            return Err(StampRefusal::WritesUnknown.into());
        }
        for read in self.reads[plan.reads.clone()]
            .iter()
            .chain(&self.reads[headers..])
        {
            for write in &state.writes {
                self.budget.visit(1)?;
                if overlaps(read, write) {
                    return Err(StampRefusal::MemoryWrite.into());
                }
            }
        }
        self.budget.visit(plan.effects.len())?;
        if !active(self.record.armed.epoch) {
            return Err(StampRefusal::Unapplied.into());
        }
        if self.record.armed.history_lost.load(Acquire) {
            return Err(Cause::History.into());
        }
        let start = self.values.len();
        for effect in &self.effects[plan.effects.clone()] {
            match *effect {
                Action::Effect(change) => state.change(change, content),
                Action::Draw(site) => self.values.push((site, state.value)),
            }
        }
        self.bound_values[index] = start..self.values.len();
        Ok(())
    }

    fn sealed(
        &mut self,
        index: usize,
        sequence: u64,
        state: &mut State,
        proofs: &impl Proofs,
    ) -> Verdict<Content> {
        let occurrence = self.plans[index].entry.occurrence;
        self.budget.visit(1)?;
        let seal = proofs.seal(occurrence, sequence)?;
        if seal.occurrence != occurrence
            || seal.position
                != (Position {
                    queue: occurrence.queue,
                    submission: sequence,
                    ordinal: occurrence.ordinal,
                })
        {
            return Err(Cause::Identity.into());
        }
        let ordered = match seal.predecessor {
            Predecessor::Start => state.previous.is_none(),
            Predecessor::GameSerial(previous) => {
                previous.queue == occurrence.queue && state.previous == Some(previous)
            }
            Predecessor::GameSync(previous) => state.previous == Some(previous),
        };
        if !ordered {
            return Err(Cause::Identity.into());
        }
        if let Some(previous) = state
            .previous
            .filter(|previous| previous.queue == occurrence.queue)
        {
            let contiguous = if previous.submission == sequence {
                previous.ordinal.checked_add(1) == Some(occurrence.ordinal)
            } else {
                previous.submission.checked_add(1) == Some(sequence) && occurrence.ordinal == 0
            };
            if !contiguous {
                return Err(StampRefusal::SequenceGap.into());
            }
        }
        state.previous = Some(seal.position);
        let entry = self.plans[index].entry;
        let lifetime = seal.lifetime;
        let accepted = occurrence.span()?;
        let expected_base = lifetime.begin.checked_add(u64::from(seal.offset_words) * 4);
        if expected_base != Some(accepted.start) {
            return Err(Cause::Identity.into());
        }
        let life = self.find_life(
            state,
            lifetime,
            &accepted,
            entry.route,
            matches!(seal.accepted_use, AcceptedUse::Repeat),
        )?;
        life.failure()?;
        if let Some(reason) = entry.veto {
            return Err(reason.into());
        }
        if !proofs.producer_complete(occurrence, lifetime) {
            return Err(Cause::History.into());
        }
        match seal.accepted_use {
            AcceptedUse::Repeat => return Err(StampRefusal::Resubmitted.into()),
            AcceptedUse::Unknown => return Err(Cause::Identity.into()),
            AcceptedUse::First if life.used.load(Acquire) => {
                return Err(StampRefusal::Resubmitted.into());
            }
            AcceptedUse::First => {}
        }
        let content = self.plans[index].content.ok_or(Cause::Snapshot)?;
        check_content(proofs, content)?;
        self.check_header(lifetime, &accepted, content, proofs)?;
        if !active(self.record.armed.epoch) {
            return Err(StampRefusal::Unapplied.into());
        }
        probe(Work::Claim);
        if life
            .used
            .compare_exchange(false, true, AcqRel, Acquire)
            .is_err()
        {
            return Err(StampRefusal::Resubmitted.into());
        }
        let root = Call {
            occurrence,
            parent: Some(lifetime),
            path: [0; MAX_DEPTH as usize],
            depth: 0,
            base: occurrence.base,
            words: occurrence.words,
        };
        self.budget.visit(1)?;
        proofs.receipts_complete(root)?;
        for child_index in self.plans[index].children.clone() {
            let Child { mut call, lifetime } = self.children[child_index];
            if call.depth == 1 {
                call.parent = root.parent;
            }
            let accepted = span(call.base, call.words)?;
            self.budget.visit(1)?;
            if proofs.child(call)? != lifetime {
                return Err(Cause::Identity.into());
            }
            let life = self.find_life(state, lifetime, &accepted, Route::Mapped, false)?;
            life.failure()?;
            if !proofs.producer_complete(occurrence, lifetime) {
                return Err(Cause::History.into());
            }
            self.check_header(lifetime, &accepted, content, proofs)?;
            call.parent = Some(lifetime);
            self.budget.visit(1)?;
            proofs.receipts_complete(call)?;
        }
        for pair_index in self.plans[index].pairs.clone() {
            self.budget.visit(1)?;
            let mut pair = self.pairs[pair_index];
            if pair.depth == 0 {
                pair.lifetime = root.parent;
            }
            proofs.pair_receipt(pair)?;
        }
        check_content(proofs, content)?;
        Ok(content)
    }

    fn find_life<'a>(
        &mut self,
        state: &'a State,
        key: Lifetime,
        range: &Range<u64>,
        route: Route,
        repeat: bool,
    ) -> Verdict<&'a Life> {
        if key.stamp_generation == 0 || key.route_generation == 0 {
            return Err(StampRefusal::UnmappedEntry.into());
        }
        if key.begin > range.start || key.cursor < range.end || key.cursor > key.end {
            return Err(Cause::Identity.into());
        }
        let mut found = None;
        probe(Work::Scan);
        let mut retired_backing = false;
        let mut competing = false;
        for life in &state.history {
            self.budget.visit(1)?;
            if life.matches(key) {
                found = Some(life);
            } else if overlaps(&(life.key.begin..life.key.end), range) {
                if life.retired.is_some_and(|end| end < key.construction) {
                    retired_backing |= (life.key.begin, life.key.end) == (key.begin, key.end);
                } else {
                    competing = true;
                }
            }
        }
        let life = found.ok_or(Cause::History)?;
        life.failure()?;
        if repeat && life.used.load(Acquire) {
            return Ok(life);
        }
        if self.record.armed.history_lost.load(Acquire)
            || self.record.armed.unattributed_suffix.load(Acquire)
        {
            return Err(Cause::History.into());
        }
        if life.reset {
            return Err(StampRefusal::Grown.into());
        }
        if competing || life.retired.is_some() || (route == Route::Duplicate && !retired_backing) {
            return Err(Cause::Identity.into());
        }
        for previous in &state.unattributed {
            self.budget.visit(1)?;
            if overlaps(previous, &(key.begin..key.end)) {
                return Err(Cause::History.into());
            }
        }
        Ok(life)
    }

    fn check_header(
        &mut self,
        life: Lifetime,
        range: &Range<u64>,
        content: Content,
        proofs: &impl Proofs,
    ) -> Verdict<()> {
        let mut header = [0; 6];
        self.read(content, life.object, &mut header, proofs)?;
        let q = |i| u64::from(header[i]) | u64::from(header[i + 1]) << 32;
        if (q(0), q(2), q(4)) != (life.begin, life.end, life.cursor) || range.end > life.cursor {
            return Err(StampRefusal::Grown.into());
        }
        Ok(())
    }

    /// At lookup or credit, return the raw game word at the exact reached draw.
    pub(in crate::gpu) fn word_at(
        &self,
        ordinal: u32,
        site: Site,
        stage: Use,
        proofs: &impl Proofs,
    ) -> Verdict<u32> {
        let (occurrence, content) = self.record.check(ordinal, site, stage, proofs)?;
        let Some((_, value)) = self.values[self.bound_values[ordinal as usize].clone()]
            .iter()
            .find(|(known, _)| *known == site)
        else {
            return Err(StampRefusal::Unapplied.into());
        };
        match *value {
            Value::Word(word, _) if word & BIT22 != 0 => Err(StampRefusal::Bit22.into()),
            Value::Word(word, origin) => {
                if origin != content {
                    proofs.inherited(occurrence, origin)?;
                    check_content(proofs, origin)?;
                }
                self.record.check_use_at(ordinal, site, stage, proofs)?;
                Ok(word)
            }
            Value::Default => Err(StampRefusal::Default.into()),
            Value::Unknown(reason) => Err(reason),
        }
    }

    pub(in crate::gpu) fn lookup(
        &self,
        ordinal: u32,
        site: Site,
        stage: Use,
        proofs: &impl Proofs,
    ) -> Result<u8, StampRefusal> {
        self.word_at(ordinal, site, stage, proofs)
            .map(|word| ((word >> 26) & 3) as u8)
            .map_err(Refusal::stamp)
    }
}

fn overlaps(a: &Range<u64>, b: &Range<u64>) -> bool {
    a.start < a.end && b.start < b.end && a.start < b.end && b.start < a.end
}

#[cfg(test)]
mod record_tests;
#[cfg(test)]
mod tests;
