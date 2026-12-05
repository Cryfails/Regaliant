//! SW only credits a store when the title and the execution can both vouch for it.

use super::*;
use super::reach::{DrawKey, PATH};
use crate::gpu::native_pass::packet::depth_pass as dp;
use std::fmt::Write as _;
use std::sync::atomic::{AtomicPtr, AtomicUsize};

#[cfg(test)]
mod rec_tests;
#[cfg(test)]
mod serial_tests;
#[cfg(test)]
mod life_tests;
pub(in crate::gpu) mod life;

const LIMIT: usize = 65_536;
const SEALED: u32 = 1 << 31;
const RETIRED: u32 = 1 << 30;
const CONFLICT: u32 = 1 << 29;
const WRITERS: u32 = CONFLICT - 1;
const JOURNAL_WORDS: usize = LIMIT / 2;
// The batch pool is shared across all submissions. Reserve one visit and one
// refusal publication per possible link, so exhaustion needs no rescan.
const PUBLISH_UNITS: usize = crate::gpu::native_pass::packet::SLOT_COUNT * 2;
const _: () = assert!(PUBLISH_UNITS < LIMIT);

#[derive(Clone, Copy)]
pub(super) enum Counter {
    Sealed, ChildSealed, ChildSealBusy, BusyOrLate, Secondary, Replaced, StreamUnstable, PairUnstable, SubmitBudget,
    BindCredit, BindRefused,
}

const NAMES: [&str; 11] = [
    "sw_sealed", "sw_child_sealed", "sw_child_seal_busy", "sw_writer_busy_or_late", "sw_secondary_clip_write",
    "sw_generation_replaced", "sw_stream_unstable", "sw_pair_unstable", "sw_submit_budget", "sw_bind_credit",
    "sw_bind_refused",
];
static COUNTS: [AtomicU64; NAMES.len()] = [const { AtomicU64::new(0) }; NAMES.len()];
/// The owner's prechecks (`BindCredit::precheck`): calls, those that deferred, those that refused. They are the only
/// counters a precheck moves; the rows of the draw lookups and the reach count `at` and the walk alone.
#[derive(Clone, Copy)]
pub(super) enum Precheck { Calls, Deferred, Refused }

static PRECHECKS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

pub(super) fn count_precheck(epoch: u64, which: Precheck) {
    if live(epoch) {
        work(Work::Counter, 1);
        PRECHECKS[which as usize].fetch_add(1, Relaxed);
    }
}

static NEXT_WALL: [AtomicU64; StampRefusal::ALL.len()] =
    [const { AtomicU64::new(0) }; StampRefusal::ALL.len()];

/// Names a pass owner gave a withdrawal (`StampRefusal::named`). A slot goes from null to its name in one
/// compare-exchange (a leaked box, never freed or changed), so a name is never in two slots and a reader never
/// sees a slot without its name.
pub(super) const NAMED: usize = 16;
static GIVEN: [AtomicPtr<&'static str>; NAMED] = [const { AtomicPtr::new(std::ptr::null_mut()) }; NAMED];
// The gate holds a withdrawal as one byte: the state plus the refusal's index.
const _: () = assert!(StampRefusal::ALL.len() + (GATE_WITHDRAWN as usize) < 256);

/// Tests: how many slots hold `name`.
#[cfg(test)]
pub(super) fn named_slots(name: &str) -> usize {
    (0..NAMED).filter(|&index| named_name(index) == Some(name)).count()
}

pub(super) fn named_name(index: usize) -> Option<&'static str> {
    let ptr = GIVEN.get(index)?.load(Acquire);
    // SAFETY: a slot holds null or a box that is leaked on purpose and never freed or changed.
    unsafe { ptr.as_ref() }.copied()
}

/// The refusal for `name`: an existing one of that name, or a free named one. None when all are taken
/// (`StampRefusal::NamedOverflow`). A new name costs one small allocation, at most `NAMED` times in a process, and
/// only where an owner creates the refusal, never on a use path.
pub(super) fn intern(name: &'static str) -> Option<StampRefusal> {
    let first = StampRefusal::Named0 as usize;
    if let Some(known) = StampRefusal::ALL[..first].iter().find(|reason| reason.name() == name) { return Some(*known); }
    let mut mine: *mut &'static str = std::ptr::null_mut();
    let mut found = None;
    for (index, slot) in GIVEN.iter().enumerate() {
        let mut held = slot.load(Acquire);
        if held.is_null() {
            if mine.is_null() { mine = Box::into_raw(Box::new(name)); }
            match slot.compare_exchange(std::ptr::null_mut(), mine, AcqRel, Acquire) {
                Ok(_) => return StampRefusal::ALL.get(first + index).copied(),
                Err(other) => held = other,
            }
        }
        // SAFETY: as in `named_name`.
        if unsafe { *held } == name {
            found = StampRefusal::ALL.get(first + index).copied();
            break;
        }
    }
    // SAFETY: `mine` was made here and never reached a slot (a slot it reached returned above).
    if !mine.is_null() { drop(unsafe { Box::from_raw(mine) }); }
    found
}

pub(super) fn live(epoch: u64) -> bool { epoch != 0 && epoch == EPOCH.load(Acquire) }

pub(super) fn count(epoch: u64, counter: Counter) {
    if live(epoch) {
        work(Work::Counter, 1);
        COUNTS[counter as usize].fetch_add(1, Relaxed);
    }
}

pub(super) fn reset_counts() {
    for counter in COUNTS.iter().chain(&NEXT_WALL).chain(&PRECHECKS) { counter.store(0, Relaxed); }
    UNKNOWN_EPOCH.store(0, Release);
    if PASS_COUNT.swap(0, Relaxed) != 0 { *PASS_LIST.lock() = Vec::new(); }
}

// A busy apply cannot wait to acquire the fold that it needs to invalidate.
static UNKNOWN_EPOCH: AtomicU64 = AtomicU64::new(0);

pub(super) fn unknown_writes(epoch: u64) {
    // A read-only scope (the bind-time credit) refuses by name and never publishes the veto.
    if read_only() { return; }
    if live(epoch) { UNKNOWN_EPOCH.fetch_max(epoch, Release); }
}

thread_local! {
    /// ReadOnly mode: this thread writes nothing of 7B's state. No poison (`unknown_writes`), no sticky failure
    /// (`Generation::fail`), no conflict mark (`busy_or_late`), no seal (`Generation::seal` requires SEALED).
    static READ_ONLY: Cell<bool> = const { Cell::new(false) };
}

fn read_only() -> bool { READ_ONLY.get() }

/// The read-only scope of one thread (nests; restores the outer state).
pub(super) struct ReadOnly(bool);

impl ReadOnly {
    pub(super) fn enter() -> Self { Self(READ_ONLY.replace(true)) }
}

impl Drop for ReadOnly {
    fn drop(&mut self) { READ_ONLY.set(self.0); }
}

pub(super) fn writes_unknown(epoch: u64) -> bool {
    epoch != 0 && UNKNOWN_EPOCH.load(Acquire) >= epoch
}

// ---------------------------------------------------------------------------
// The shared depth-pass record (lane C2-W). Its owner finishes a pass and publishes the record here. SW only
// reads it, and only for a pass that began after the capture armed: a pass already in flight at the arm has no
// record and stays old. Several passes are open at once (separate jobs interleave and park mid-pass), so every
// lookup is keyed on the construction the record was built for, never on order.

/// Passes kept at once. A full registry refuses a new pass as `sw_submit_budget`.
const PASSES: usize = 32;

#[derive(Clone)]
enum Pass {
    Done(Arc<dp::Record>),
    /// The pass cannot be credited, whatever its words say: its builder refused it, it was published already
    /// refused, or its owner withdrew it later (`retire_pass`). `reason` is the name every use refuses by.
    Refused { accepted: dp::Accepted, root: Option<dp::Construction>, reason: StampRefusal },
}

struct Entry {
    pass: Pass,
    /// A grow, reset or retire of a bound buffer after publication: the recorded generation is gone.
    replaced: bool,
    /// Shared with every region folded from this pass: one atomic load per use, no registry lock.
    gate: Arc<PassGate>,
}

const GATE_OPEN: u8 = 0;
const GATE_COMMITTED: u8 = 1;
/// A withdrawal: this plus the refusal's index.
const GATE_WITHDRAWN: u8 = 2;

/// The commit state of one pass. A pass is published open: lookups and admission give a provisional verdict.
/// Only `commit_pass` (the owner's publish returned Ok) opens final credit, and a withdrawal wins for good.
pub(super) struct PassGate(AtomicU8);

impl PassGate {
    fn new(refused: Option<StampRefusal>) -> Arc<Self> {
        Arc::new(Self(AtomicU8::new(refused.map_or(GATE_OPEN, |reason| GATE_WITHDRAWN + reason as u8))))
    }

    /// `credit`: a use that makes a verdict final. Everything else is provisional and only a withdrawal refuses it.
    pub(super) fn check(&self, credit: bool) -> Result<(), StampRefusal> {
        match self.0.load(Acquire) {
            GATE_COMMITTED => Ok(()),
            GATE_OPEN if !credit => Ok(()),
            GATE_OPEN => Err(StampRefusal::PassUncommitted),
            state => Err(StampRefusal::ALL.get(usize::from(state - GATE_WITHDRAWN)).copied().unwrap_or(StampRefusal::PassUncommitted)),
        }
    }

    fn commit(&self) -> bool {
        self.0.compare_exchange(GATE_OPEN, GATE_COMMITTED, AcqRel, Acquire).is_ok()
    }

    /// The first reason stays.
    fn withdraw(&self, reason: StampRefusal) {
        let mut state = self.0.load(Acquire);
        while state < GATE_WITHDRAWN {
            match self.0.compare_exchange(state, GATE_WITHDRAWN + reason as u8, AcqRel, Acquire) {
                Ok(_) => return,
                Err(now) => state = now,
            }
        }
    }
}

impl Pass {
    fn accepted(&self) -> dp::Accepted {
        match self { Self::Done(record) => record.accepted(), Self::Refused { accepted, .. } => *accepted }
    }

    fn root(&self) -> Option<dp::Construction> {
        match self {
            Self::Done(record) => record.lifetimes().first().map(|life| life.construction),
            Self::Refused { root, .. } => *root,
        }
    }

    /// Whether a construction of `cb` as `generation` replaces a generation this pass bound.
    fn replaced_by(&self, cb: u64, generation: u64) -> bool {
        match self {
            Self::Done(record) => record.lifetimes().iter()
                .any(|life| life.construction.object == cb && life.construction.stamp_generation != generation),
            Self::Refused { root, .. } => root.is_some_and(|root| root.object == cb && root.stamp_generation != generation),
        }
    }
}

static PASS_LIST: Mutex<Vec<Entry>> = Mutex::new(Vec::new());
// Zero while nothing is published, so an unarmed record costs one relaxed load at each use.
static PASS_COUNT: AtomicUsize = AtomicUsize::new(0);

/// The pass owner calls this once with the finished record (`Builder::finish`). The pass is open: lookups and
/// admission give a provisional verdict, and only `commit_pass` (the owner's publish returned Ok) lets a draw's
/// credit become final. UE reads the same lifetimes (`Armed::publish_record`); a lifetime SW's own lifecycle
/// publish already gave it is tolerated.
#[allow(dead_code)] // The feed lands with lane C2-W's wave 4.
pub(in crate::gpu) fn publish_pass(record: Arc<dp::Record>) -> Result<(), StampRefusal> {
    let accepted = record.accepted();
    let epoch = accepted.epoch;
    publish(Pass::Done(Arc::clone(&record)), epoch)?;
    if !ue::publish_current(epoch, Some(&record)) {
        // UE cannot bind this pass's lifetimes: refuse it by name, so the owner's publish is not Ok.
        refuse_in_registry(accepted, None, StampRefusal::UnmappedEntry);
        return Err(StampRefusal::UnmappedEntry);
    }
    Ok(())
}

/// The pass owner calls this when the builder refused the pass, with the suffix it returned, and for a pass still
/// open at its submit (`dp::Refusal::Unclosed`, which is `spot_pass_unclosed`). A pass already published as
/// accepted is replaced by the refusal and every use of it refuses by that name from then on.
#[allow(dead_code)] // The feed lands with lane C2-W's wave 4.
pub(in crate::gpu) fn publish_refused(
    root: dp::Construction, accepted: dp::Accepted, suffix: dp::RefusedSuffix,
) -> Result<(), StampRefusal> {
    refuse_published(root, accepted, suffix, true)
}

/// `count_ue`: UE counts the detail of the reason (`ue_history_lost` ...). The submission's own record counts it
/// when it was refused too (`publish_finished`), so it is not counted twice.
fn refuse_published(
    root: dp::Construction, accepted: dp::Accepted, suffix: dp::RefusedSuffix, count_ue: bool,
) -> Result<(), StampRefusal> {
    let epoch = accepted.epoch;
    if !live(epoch) { return Err(StampRefusal::Unapplied); }
    if count_ue { ue::record_reason(epoch, suffix.reason); }
    let reason = from_record(suffix.reason);
    if suffix.reason == dp::Refusal::Secondary { count(epoch, Counter::Secondary); }
    refuse_as(root, accepted, reason)
}

/// The owner's refusal of a pass, by a name it gives (an execution refusal of its own, such as `read_set_changed`).
/// The name reaches every use: lookup, admission, PW and final credit. The first name of a pass stays.
#[allow(dead_code)] // The feed lands with lane C2-W's wave 4.
pub(in crate::gpu) fn publish_refused_named(
    root: dp::Construction, accepted: dp::Accepted, name: &'static str,
) -> Result<(), StampRefusal> {
    if !live(accepted.epoch) { return Err(StampRefusal::Unapplied); }
    refuse_as(root, accepted, StampRefusal::named(name))
}

fn refuse_as(root: dp::Construction, accepted: dp::Accepted, reason: StampRefusal) -> Result<(), StampRefusal> {
    let epoch = accepted.epoch;
    // The refusal must land, so this waits for the registry (the owner's thread, a short critical section).
    let mut list = PASS_LIST.lock();
    if let Some(held) = list.iter_mut().find(|held| held.pass.accepted() == accepted) {
        replace_with_refused(held, Some(root), reason);
        return Ok(());
    }
    drop(list);
    publish(Pass::Refused { accepted, root: Some(root), reason }, epoch)
}

/// The pass owner calls this when the pass's publish returned Ok: the one commit point. Returns whether the pass is
/// now committed. A refused or withdrawn pass is never revived, and neither is one whose buffer was replaced.
#[allow(dead_code)] // The feed lands with lane C2-W's wave 4.
pub(in crate::gpu) fn commit_pass(accepted: dp::Accepted) -> bool {
    if PASS_COUNT.load(Relaxed) == 0 { return false; }
    let mut list = PASS_LIST.lock();
    let Some(held) = list.iter_mut().find(|held| held.pass.accepted() == accepted) else { return false; };
    if !matches!(held.pass, Pass::Done(_)) { return false; }
    if held.replaced {
        held.gate.withdraw(StampRefusal::Grown);
        return false;
    }
    held.gate.commit()
}

/// The pass owner calls this when the pass is done with. With a refusal the pass is withdrawn: its entry becomes
/// `Refused(reason)` and every later use (lookup, admission, PW, final credit, UE's check) refuses by that name,
/// a credit not yet final never becomes final, and a later `commit_pass` changes nothing. Without one the pass is
/// settled and its record is no longer read.
#[allow(dead_code)] // The feed lands with lane C2-W's wave 4.
pub(in crate::gpu) fn retire_pass(accepted: dp::Accepted, refusal: Option<StampRefusal>) {
    if PASS_COUNT.load(Relaxed) == 0 { return; }
    match refusal {
        Some(reason) => refuse_in_registry(accepted, None, reason),
        None => {
            let mut list = PASS_LIST.lock();
            list.retain(|held| held.pass.accepted() != accepted);
            PASS_COUNT.store(list.len(), Relaxed);
        }
    }
}

fn refuse_in_registry(accepted: dp::Accepted, root: Option<dp::Construction>, reason: StampRefusal) {
    let mut list = PASS_LIST.lock();
    if let Some(held) = list.iter_mut().find(|held| held.pass.accepted() == accepted) {
        replace_with_refused(held, root, reason);
    }
}

fn replace_with_refused(entry: &mut Entry, root: Option<dp::Construction>, reason: StampRefusal) {
    // The first reason stays: a later refusal of the same pass is not a new fact.
    if matches!(entry.pass, Pass::Refused { .. }) { return; }
    let root = root.or_else(|| entry.pass.root());
    entry.pass = Pass::Refused { accepted: entry.pass.accepted(), root, reason };
    entry.gate.withdraw(reason);
}

/// The one call that hands the finished pass over: the record (or its refusal) to the registry, which tells UE,
/// and the refusal to this submission's record.
#[allow(dead_code)] // The feed lands with lane C2-W's wave 4.
pub(in crate::gpu) fn publish_finished(
    finished: Result<Arc<dp::Record>, (dp::Construction, dp::Accepted, dp::RefusedSuffix)>,
    submission: Option<&ue::SubmissionRecord>,
) -> Result<(), StampRefusal> {
    match finished {
        Ok(record) => publish_pass(record),
        Err((root, accepted, suffix)) => {
            if let Some(submission) = submission { submission.refuse_pass(accepted.entry, suffix); }
            refuse_published(root, accepted, suffix, submission.is_none())
        }
    }
}

/// The records now in the registry for this epoch, for `ue::Shared::new`. A busy registry gives none, and UE
/// refuses every check by name for a pass without a record.
#[allow(dead_code)] // The submit owner builds UE's proofs from it.
pub(in crate::gpu) fn live_records(epoch: u64) -> Vec<Arc<dp::Record>> {
    if PASS_COUNT.load(Relaxed) == 0 { return Vec::new(); }
    let Some(list) = PASS_LIST.try_lock() else {
        unknown_writes(epoch);
        return Vec::new();
    };
    list.iter().filter_map(|held| match &held.pass {
        Pass::Done(record) if record.accepted().epoch == epoch => Some(Arc::clone(record)),
        _ => None,
    }).collect()
}

/// UE's use of a pass (`ue::Shared`): the registry's current state of the pass. `credit` makes the verdict final.
pub(super) fn pass_use(accepted: dp::Accepted, credit: bool) -> Result<(), StampRefusal> {
    let missing = if credit { Err(StampRefusal::PassUncommitted) } else { Ok(()) };
    if PASS_COUNT.load(Relaxed) == 0 { return missing; }
    let Some(list) = PASS_LIST.try_lock() else { return Err(StampRefusal::WritesUnknown); };
    list.iter().find(|held| held.pass.accepted() == accepted).map_or(missing, |held| held.gate.check(credit))
}

/// The registry's entry for `record` at a use that credits (G1): mandatory. None is `pass_uncommitted`, a busy
/// registry `writes_unknown` (no poison), a withdrawn pass its name, a replaced buffer `grown`, another record of the
/// same accepted entry `pass_uncommitted`, and the entry must be committed (`last`). With `last` false (the owner's
/// precheck, before `commit_pass`) an open gate passes, and every refusal above still holds. Read only.
pub(super) fn credit_gate(record: &Arc<dp::Record>, last: bool) -> Result<(), StampRefusal> {
    if PASS_COUNT.load(Relaxed) == 0 { return Err(StampRefusal::PassUncommitted); }
    let Some(list) = PASS_LIST.try_lock() else { return Err(StampRefusal::WritesUnknown); };
    let accepted = record.accepted();
    let held = list.iter().find(|held| held.pass.accepted() == accepted).ok_or(StampRefusal::PassUncommitted)?;
    match &held.pass {
        Pass::Refused { reason, .. } => Err(*reason),
        _ if held.replaced => Err(StampRefusal::Grown),
        Pass::Done(done) if Arc::ptr_eq(done, record) => held.gate.check(last),
        Pass::Done(_) => Err(StampRefusal::PassUncommitted),
    }
}

fn publish(pass: Pass, epoch: u64) -> Result<(), StampRefusal> {
    if !live(epoch) { return Err(StampRefusal::Unapplied); }
    let Some(mut list) = PASS_LIST.try_lock() else {
        unknown_writes(epoch);
        return Err(StampRefusal::WritesUnknown);
    };
    let accepted = pass.accepted();
    if list.iter().any(|held| held.pass.accepted() == accepted) { return Err(StampRefusal::UnmappedEntry); }
    if list.len() == PASSES {
        drop(list);
        count(epoch, Counter::SubmitBudget);
        unknown_writes(epoch);
        return Err(StampRefusal::SwSubmitBudget);
    }
    if list.capacity() == list.len() { work(Work::Allocation, 1); }
    let gate = PassGate::new(match &pass { Pass::Refused { reason, .. } => Some(*reason), Pass::Done(_) => None });
    list.push(Entry { pass, replaced: false, gate });
    PASS_COUNT.store(list.len(), Relaxed);
    Ok(())
}

/// What the registry holds for one construction.
enum Found {
    Absent,
    Busy,
    Ambiguous,
    Refused(StampRefusal),
    Record(Arc<dp::Record>, Arc<PassGate>),
}

fn find_pass(key: Construction) -> Found {
    #[cfg(test)]
    if fixture::active() { return Found::Absent; }
    if PASS_COUNT.load(Relaxed) == 0 { return Found::Absent; }
    let Some(list) = PASS_LIST.try_lock() else {
        unknown_writes(key.epoch);
        return Found::Busy;
    };
    let mut found = Found::Absent;
    for entry in list.iter() {
        if let Err(reason) = charge(1) { return Found::Refused(reason); }
        let hit = entry.pass.accepted().epoch == key.epoch
            && entry.pass.root().is_some_and(|root| root.object == key.cb && root.stamp_generation == key.id);
        if !hit { continue; }
        if !matches!(found, Found::Absent) { return Found::Ambiguous; }
        found = match &entry.pass {
            _ if entry.replaced => Found::Refused(StampRefusal::Grown),
            Pass::Done(_) if entry.gate.check(false).is_err() => Found::Refused(entry.gate.check(false).unwrap_err()),
            Pass::Done(record) => Found::Record(Arc::clone(record), Arc::clone(&entry.gate)),
            Pass::Refused { reason, .. } => Found::Refused(*reason),
        };
    }
    found
}

/// The record's refusal as the stamp's own, by the name the ask file gives it. A pass the record could not
/// prove (viewport, clear) has no record to read, so it is the missing history. A pass still open at its submit is
/// `spot_pass_unclosed`, the name the capture gives it.
fn from_record(reason: dp::Refusal) -> StampRefusal {
    use dp::Refusal as R;
    match reason {
        R::History | R::Identity | R::Snapshot | R::Viewport | R::Clear => StampRefusal::UnmappedEntry,
        R::Unclosed => StampRefusal::SpotPassUnclosed,
        R::Budget => StampRefusal::SwSubmitBudget,
        R::Grown => StampRefusal::Grown,
        R::Resubmitted => StampRefusal::Resubmitted,
        R::SharedWriter => StampRefusal::SharedWriter,
        R::Secondary => StampRefusal::SwSecondaryClipWrite,
        R::StreamChanged => StampRefusal::StreamChanged,
        R::PairChanged => StampRefusal::PairChangedAtUse,
        R::PairWindow => StampRefusal::BlockWindow,
        R::PairReceipt => StampRefusal::PairUnreceipted,
        R::CachedWord => StampRefusal::CachedWordDiffers,
        R::Offset => StampRefusal::BlockOffset,
        R::WritesUnknown => StampRefusal::WritesUnknown,
        R::ShaderWrites => StampRefusal::ShaderWriteUnknown,
        R::MemoryWrite => StampRefusal::MemoryWrite,
        R::UnknownOpcode => StampRefusal::UnknownOpcode,
        R::Predicate => StampRefusal::Predicated,
        R::Branch => StampRefusal::Branch,
        R::StackUnderflow => StampRefusal::PopEmpty,
        R::StackOverflow => StampRefusal::StackOverflow,
        R::Unseeded => StampRefusal::Unseeded,
        R::DefaultClip => StampRefusal::Default,
        R::Bit22 => StampRefusal::Bit22,
        R::BlockCount => StampRefusal::BlockCount,
    }
}

/// The lifetime of this construction in the record, if it has exactly one.
fn life_of(record: &dp::Record, key: Construction) -> Option<usize> {
    let mut found = None;
    for (index, life) in record.lifetimes().iter().enumerate() {
        if life.construction.object == key.cb && life.construction.stamp_generation == key.id
            && found.replace(index).is_some()
        {
            return None;
        }
    }
    found
}

#[derive(Clone, Copy)]
pub(super) enum Work { Reservation, Copy, Decode, Scan, Allocation, Counter }

#[cfg(test)]
thread_local! {
    pub(super) static WORK: Cell<[usize; 6]> = const { Cell::new([0; 6]) };
    static LEGACY_FIXTURE: Cell<bool> = const { Cell::new(false) };
}

#[inline]
pub(super) fn work(site: Work, n: usize) {
    #[cfg(test)]
    WORK.with(|counts| {
        let mut next = counts.get();
        next[site as usize] += n;
        counts.set(next);
    });
    #[cfg(not(test))]
    let _ = (site, n);
}

#[cfg(test)]
pub(in crate::gpu::native_pass) fn legacy_fixture(on: bool) { LEGACY_FIXTURE.set(on); }

pub(super) fn legacy() -> bool {
    #[cfg(test)]
    { LEGACY_FIXTURE.get() }
    #[cfg(not(test))]
    { false }
}

#[derive(Clone, Copy)]
pub(super) struct Budget {
    epoch: u64,
    left: usize,
    exhausted: bool,
}

impl Budget {
    pub(super) fn new(epoch: u64) -> Self { Self { epoch, left: LIMIT, exhausted: false } }

    pub(super) fn charge(&mut self, units: usize) -> Result<(), StampRefusal> {
        if !live(self.epoch) { return Err(StampRefusal::Unapplied); }
        if !self.exhausted && let Some(left) = self.left.checked_sub(units) {
            self.left = left;
            return Ok(());
        }
        if !self.exhausted {
            self.exhausted = true;
            count(self.epoch, Counter::SubmitBudget);
        }
        Err(StampRefusal::SwSubmitBudget)
    }
}

// The submit owner installs one budget for prepare, its refusal scan, and ordered apply.
thread_local! {
    static BUDGET: RefCell<Option<Budget>> = const { RefCell::new(None) };
}

pub(super) fn with_budget<T>(budget: &mut Budget, call: impl FnOnce() -> T) -> T {
    struct Restore<'a>(&'a mut Budget);
    impl Drop for Restore<'_> {
        fn drop(&mut self) { *self.0 = BUDGET.take().expect("active submit budget"); }
    }
    let current = std::mem::replace(budget, Budget::new(0));
    assert!(BUDGET.replace(Some(current)).is_none(), "nested stamp submission");
    let _restore = Restore(budget);
    call()
}

fn charge(units: usize) -> Result<(), StampRefusal> {
    BUDGET.with_borrow_mut(|budget| budget.as_mut().ok_or(StampRefusal::WritesUnknown)?.charge(units))
}

/// The prepare caller keeps one budget across entries, mapping retries and the
/// refused-entry write walk. One missing suffix stands for all skipped entries.
pub(super) fn prepare_bounded(
    table: &'static Table, queue: u32, buffers: &[(u64, u32)], epoch: u64,
) -> (Vec<EntryResult>, Budget, Option<StampRefusal>) {
    let mut budget = Budget::new(epoch);
    let compute = queue != crate::gpu::GFX;
    if !compute && let Err(reason) = budget.charge(PUBLISH_UNITS) {
        return (Vec::new(), budget, Some(reason));
    }
    let (entries, suffix) = with_budget(&mut budget, || {
        let mut entries = Vec::new();
        let mut suffix = None;
        SCRATCH.with(|scratch| {
            let mut scratch = scratch.borrow_mut();
            for ordinal in 0..buffers.len() {
                if let Err(reason) = charge(1) {
                    suffix = Some(reason);
                    break;
                }
                let (base, words) = buffers[ordinal];
                work(Work::Scan, 1);
                let mut result = if compute {
                    // The entry runs whatever lies at its base: a construction there is used first by it, unclaimed.
                    let mut result = refuse(0, StampRefusal::Unapplied);
                    result.claim = life::lose_entry(epoch, base, words);
                    result
                } else {
                    bump(ENTRIES, 1);
                    // Conservatively reserve UE's fixed-size base and identity probes.
                    if let Err(reason) = charge(PROBES + 4) {
                        suffix = Some(reason);
                        break;
                    }
                    let mut result = INPUT.with(|input| {
                        let previous = input.replace(Some(AcceptedInput { queue, ordinal }));
                        let result = prepare_entry(table, base, words, &mut scratch);
                        input.set(previous);
                        result
                    });
                    if result.outcome.is_err() { bump(ENTRIES_REFUSED, 1); }
                    if result.claim.is_none() && matches!(result.outcome, Err(StampRefusal::UnmappedEntry)) {
                        // An entry that starts mid-construction has no slot of its own, but it ran these words.
                        result.claim = life::lose_entry(epoch, base, words);
                    }
                    result
                };
                if matches!(result.outcome, Err(StampRefusal::UnmappedEntry)) && !result.record_missing {
                    // UE cannot lease this occurrence. An observer scan cannot make its writes known.
                    result.shadow = Some(Shadow::Unknown);
                } else if compute || matches!(result.outcome, Err(reason) if !matches!(reason, StampRefusal::Image | StampRefusal::HookLost)) {
                    let start = flightrec::now();
                    if let Some(StampRefusal::SwSubmitBudget) = result.outcome.as_ref().err() {
                        suffix = Some(StampRefusal::SwSubmitBudget);
                        break;
                    }
                    result.shadow = Some(match shadow_writes(base, words) {
                        Ok(shadow) => shadow,
                        Err(reason) => {
                            if reason == StampRefusal::SwSubmitBudget { suffix = Some(reason); }
                            Shadow::Unknown
                        }
                    });
                    if !compute { bump(GFX_SHADOW_TICKS, flightrec::now().saturating_sub(start)); }
                }
                if entries.capacity() == entries.len() { work(Work::Allocation, 1); }
                entries.push(result);
                if suffix.is_some() { break; }
            }
        });
        (entries, suffix)
    });
    (entries, budget, suffix)
}

fn shadow_writes(base: u64, words: u32) -> Result<Shadow, StampRefusal> {
    let mut writes = Vec::new();
    let mut draws = false;
    bump(BLIND_ENTRIES, 1);
    let result = shadow_region(base, words, MAP_GEN.load(Acquire), 0, &mut writes, &mut draws);
    if result.is_err() { bump(BLIND_UNKNOWN, 1); }
    result.map(|()| Shadow::Known(writes, draws))
}

fn shadow_region(
    base: u64, words: u32, map_gen: u64, depth: u32, writes: &mut Vec<Range<u64>>, draws: &mut bool,
) -> Result<(), StampRefusal> {
    charge(1)?;
    if words == 0 { return Ok(()); }
    if depth > MAX_DEPTH || (depth != 0 && base == 0) { return Err(StampRefusal::ChainDepth); }
    let end = base.checked_add(u64::from(words) * 4).ok_or(StampRefusal::Unreadable)?;
    let stream = read_stream(&(base..end), map_gen)?;
    let mut forms = Vec::new();
    // Reserve a header visit and the maximum copy/inspection costs per word.
    charge(stream.len() * 4)?;
    work(Work::Scan, stream.len());
    let mut packets = 0;
    walk_gap(base, &stream, &mut forms, &mut packets)?;
    for form in &forms {
        charge(1)?;
        match form.kind {
            Kind::Draw => *draws = true,
            Kind::MemWrite => writes.push(memory_target(form).ok_or(StampRefusal::MemoryWrite)?),
            Kind::Indirect | Kind::Branch => {
                charge(1)?;
                if let Some((target, words, _)) = jump_of(form)? {
                    shadow_region(target, words, map_gen, depth + 1, writes, draws)?;
                }
            }
            Kind::Unknown | Kind::WaitWrite | Kind::Rewind | Kind::Changed => return Err(StampRefusal::WritesUnknown),
            _ => {}
        }
    }
    if MAP_GEN.load(Acquire) != map_gen { return Err(StampRefusal::Mapping); }
    Ok(())
}

pub(super) fn try_ordered_fold(epoch: u64) -> Result<parking_lot::MutexGuard<'static, Fold>, StampRefusal> {
    if !live(epoch) { return Err(StampRefusal::Unapplied); }
    FOLD.try_lock().ok_or_else(|| {
        unknown_writes(epoch);
        StampRefusal::WritesUnknown
    })
}

pub(super) fn refusal_walk(span: Range<u64>, reason: StampRefusal) -> WalkStamp {
    WalkStamp {
        start: Val::Unknown(reason), effects: Box::new([]), blocks: Box::new([]), early: Box::new([]),
        inside: Box::new([]), stream: None, span, oldest: None,
        facts: None, early_done: AtomicBool::new(false), inside_done: AtomicU32::new(0), ue: None,
    }
}

fn publish_errors(epoch: u64, prepared: &Prepared, walks: Walks, reason: StampRefusal) {
    if prepared.compute || !live(epoch) { return; }
    walks(&mut |ordinal, span, cell| {
        if !live(epoch) { return; }
        let reason = prepared.entries.get(ordinal as usize)
            .and_then(|entry| entry.outcome.as_ref().err()).copied().unwrap_or(reason);
        let _ = cell.publish(ordinal, refusal_walk(span, reason), &mut || true);
    });
}

pub(super) fn apply_bounded(
    sequence: u64, prepared: &Prepared, walks: Walks, mut budget: Budget, suffix: Option<StampRefusal>,
    tail: ue::serial::Tail,
) {
    let epoch = prepared.epoch;
    if !live(epoch) { return; }
    let start = flightrec::now();
    let mut fold = match try_ordered_fold(epoch) {
        Ok(fold) => fold,
        Err(reason) => {
            publish_errors(epoch, prepared, walks, reason);
            return;
        }
    };
    if !live(epoch) { return; }
    if writes_unknown(epoch) || pw::unknown_writes(epoch) { fold.unknown = true; }
    if suffix.is_some() {
        // The skipped entries still run. Their writes cannot be recovered from prepared data.
        fold.unknown = true;
        unknown_writes(epoch);
    }
    // Charge the ordered apply's possible range moves before the existing fold
    // mutates shared state. Each retained write can move the whole bounded list.
    if !budget.exhausted {
        for entry in &prepared.entries {
            let writes = match (&entry.outcome, &entry.shadow) {
                (Ok(done), _) => done.writes.len(),
                (_, Some(Shadow::Known(writes, _))) => writes.len(),
                _ => 0,
            };
            let effects = entry.outcome.as_ref().map_or(0, |done| done.effects.len() + done.seen.len() + done.reads.len());
            let cost = 128 + writes.saturating_mul(WRITE_RANGES + 1) + effects;
            if budget.charge(cost).is_err() { break; }
        }
    }
    if budget.exhausted {
        fold.unknown = true;
        fold.lose(StampRefusal::SwSubmitBudget);
        unknown_writes(epoch);
        drop(fold);
        publish_errors(epoch, prepared, walks, StampRefusal::SwSubmitBudget);
        return;
    }
    if prepared.compute {
        fold_compute(&mut fold, prepared, sequence);
        COMPUTE_APPLY_TICKS.fetch_add(flightrec::now().saturating_sub(start), Relaxed);
        return;
    }
    if let Err(reason) = ordered_predecessors(epoch, &fold, &prepared.entries, sequence, tail) {
        fold.lose(reason);
        fold.unknown = true;
        unknown_writes(epoch);
        drop(fold);
        publish_errors(epoch, prepared, walks, reason);
        return;
    }
    // UE's record checks decide before SW folds: an entry UE refuses is refused in the fold by UE's name.
    let sw_ok = prepared.entries.iter().take(u32::BITS as usize).enumerate()
        .fold(0u32, |mask, (index, entry)| mask | u32::from(entry.outcome.is_ok()) << index);
    // The entries whose pass has no record yet but whose sealed words were walked: UE counts those writes as known.
    let mut missing = [None; ue::submit::ENTRIES];
    for (slot, entry) in missing.iter_mut().zip(&prepared.entries) {
        if let (true, Some(Shadow::Known(writes, draws))) = (entry.record_missing, &entry.shadow) {
            *slot = Some((writes.as_slice(), *draws));
        }
    }
    ue::submit::apply(&prepared.ue, epoch, sequence, sw_ok, &missing, walks, tail);
    let resolved = fold_entries(&mut fold, sequence, prepared);
    drop(fold);
    if !live(epoch) { return; }
    let facts = match reach::try_pin() {
        Ok(facts) => facts,
        Err(reason) => {
            publish_errors(epoch, prepared, walks, reason);
            return;
        }
    };
    bump(APPLIED, 1);
    bump(APPLY_TICKS, flightrec::now().saturating_sub(start));
    walks(&mut |ordinal, span, cell| {
        if !live(epoch) { return; }
        let Some(resolved) = resolved.get(ordinal as usize) else {
            if let Some(reason) = suffix { let _ = cell.publish(ordinal, refusal_walk(span, reason), &mut || true); }
            return;
        };
        if resolved.stream.is_none() && let Val::Unknown(reason) = resolved.start {
            let _ = cell.publish(ordinal, refusal_walk(span, reason), &mut || true);
            return;
        }
        let effects = resolved.effects.len();
        let cost = effects.saturating_add(1).saturating_pow(2).saturating_mul(4)
            .saturating_add(resolved.seen.len());
        if budget.charge(cost).is_err() {
            unknown_writes(epoch);
            let _ = cell.publish(ordinal, refusal_walk(span, StampRefusal::SwSubmitBudget), &mut || true);
        } else {
            let mut stamp = walk_stamp(resolved, &span, facts.clone());
            stamp.ue = prepared.ue.borrow().bound(ordinal);
            if !cell.publish(ordinal, stamp, &mut || budget.charge(1).is_ok()) {
                unknown_writes(epoch);
            }
        }
    });
    if live(epoch) { bump(LOCK_TICKS, flightrec::now().saturating_sub(start)); }
}

/// Identity includes the construction and the interval that can be authored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Construction {
    pub(super) epoch: u64,
    pub(super) cb: u64,
    pub(super) id: u64,
    pub(super) begin: u64,
    pub(super) end: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Producer(u64);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Store {
    producer: Producer,
    invocation: u64,
}

/// The producer of a title job is the game fiber's generation: set once at sceFiberInitialize, carried across host
/// threads, never changed by host scheduling. A job with no fiber has no producer here. Its host thread serial would
/// depend on which worker runs the job (or runs another job inline during a wait), so the thread can never decide
/// credit (`clip_stamp_shared_writer`). Native pass lifetimes must be active for the generation to be set.
fn bound_producer(lifetime: (bool, u64)) -> Option<Producer> {
    let (fiber, generation) = lifetime;
    (fiber && generation != 0).then_some(Producer(generation))
}

/// The producer of the calling title job. Read only on an armed path (construct, emit, hook, patch).
fn title_producer() -> Option<Producer> {
    #[cfg(test)]
    {
        JOB_READS.set(JOB_READS.get() + 1);
        if let Some(job) = TITLE_JOB.get() { return (job != 0).then_some(Producer(job)); }
    }
    bound_producer(crate::hle::libs::fiber::native_pass_lifetime())
}

#[cfg(test)]
thread_local! {
    /// A test's stand-in for the calling job's fiber generation. None reads the real fiber state (no fiber).
    static TITLE_JOB: Cell<Option<u64>> = const { Cell::new(None) };
    static JOB_READS: Cell<usize> = const { Cell::new(0) };
}

#[cfg(test)]
pub(in crate::gpu::native_pass) fn title_job(job: Option<u64>) { TITLE_JOB.set(job); }

/// SW `title_primary`: the producer the game evidence authorizes to write clip state. The record's lifetime names
/// its producer (the feed took it from `title_life`) and the title's own capture of this construction must name the
/// same one. Neither is a value: they only have to agree, and a thread-serial producer never does (`bound_producer`).
fn title_primary(pass: Option<&dp::Record>, generation: &Generation) -> Option<Producer> {
    #[cfg(test)]
    if fixture::active() { return Some(Producer(1)); }
    let record = pass?;
    let life = record.lifetimes().get(life_of(record, generation.key)?)?;
    let recorded = Producer(life.construction.producer);
    (life.producer_history.is_ok() && recorded.0 != 0 && generation.primary == Some(recorded)).then_some(recorded)
}

/// The author of an executed packet. The title's own journal and the record must name the same producer and
/// invocation: neither stands in for the other. Only the test fixture attributes without a record.
fn author(journal: Option<Store>, recorded: Option<Store>) -> Option<Store> {
    #[cfg(test)]
    if fixture::active() { return journal.or(recorded); }
    journal.filter(|journal| recorded == Some(*journal))
}

/// The author of the HLE emit being made now: this job's producer and the generation's next invocation. A job
/// with no fiber has none, and the packet is then unattributed.
fn emit_store(generation: &Generation) -> Option<Store> {
    #[cfg(test)]
    if let Some(store) = fixture::emit() { return Some(store); }
    let producer = title_producer()?;
    Some(Store { producer, invocation: generation.next_invocation() })
}

/// The executed commands of one region (the root, or one reached child) in address order.
#[derive(Clone)]
struct RegionIndex {
    record: Arc<dp::Record>,
    life: usize,
    cmds: Arc<[(u64, usize)]>,
    site: Site,
}

impl RegionIndex {
    fn new(record: &Arc<dp::Record>, life: usize, site: Site) -> Result<Self, StampRefusal> {
        let commands = record.commands();
        charge(commands.len() + 1)?;
        work(Work::Allocation, 1);
        let depth = site.depth as usize;
        let mut cmds = Vec::new();
        for (ordinal, command) in commands.iter().enumerate() {
            if command.at.buffer == life && usize::from(command.at.depth) == depth
                && command.at.callers[..depth] == site.callers[..depth]
            {
                cmds.push((command.at.packet, ordinal));
            }
        }
        Ok(Self { record: Arc::clone(record), life, cmds: cmds.into(), site })
    }

    fn owns(&self, at: &dp::Occurrence) -> bool {
        let depth = self.site.depth as usize;
        at.buffer == self.life && usize::from(at.depth) == depth && at.callers[..depth] == self.site.callers[..depth]
    }

    /// The one command executed at this position of the region. Two executions of one position match none.
    fn find(&self, address: u64) -> Option<usize> {
        let at = self.cmds.binary_search_by_key(&address, |&(packet, _)| packet).ok()?;
        let twice = (at > 0 && self.cmds[at - 1].0 == address) || self.cmds.get(at + 1).is_some_and(|next| next.0 == address);
        (!twice).then_some(self.cmds[at].1)
    }
}

/// SW `title_emit`: the author of the packet at this executed position. The recorded words must be the words
/// the scan holds, matched once.
fn title_emit(region: Option<&RegionIndex>, address: u64, packet: &[u32]) -> Option<Store> {
    let region = region?;
    let ordinal = region.find(address)?;
    let command = region.record.commands().get(ordinal)?;
    (command.invocation != 0 && region.record.command_words(ordinal) == Some(packet))
        .then_some(Store { producer: Producer(command.producer), invocation: command.invocation })
}

#[derive(Clone, Copy)]
struct Packet {
    start: u64,
    end: u64,
    offset: usize,
    store: Option<Store>,
}

/// A hook the title completed. The hook runs at the return of the pair-append helper, so the pair store and the
/// count store are done: it is checked against the game's own words at once and kept with its author.
#[derive(Clone, Copy)]
struct Pair {
    hook: HookReceipt,
    store: Store,
    count: u32,
    encoder: u64,
    site: u64,
    map_gen: u64,
}

/// The part of a 0x9F header the title patches in place.
#[allow(dead_code)] // agc_cmd.rs's two patch writers call `stamp::patch_header` (the emit owner).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PatchField {
    /// Header words 1 and 2: the table address (SetAddress).
    Address,
    /// Header word 3: the count (AddRegisters), stored as the resulting word.
    Count,
}

/// An in-place patch of a 0x9F header by the title, with its author.
#[derive(Clone, Copy)]
struct Patch {
    cmd: u64,
    field: PatchField,
    words: [u32; 2],
    store: Option<Store>,
}

/// Patches kept per command buffer. A patch of the same header word by the same producer replaces the last one.
const PATCHES: usize = 128;

#[derive(Default)]
struct Journal {
    packets: Vec<Packet>,
    words: Vec<u32>,
    pairs: Vec<Pair>,
    patches: Vec<Patch>,
}

pub(super) struct Generation {
    pub(super) key: Construction,
    phase: AtomicU32,
    failure: AtomicU32,
    journal: Mutex<Journal>,
    /// The producer that constructed this buffer, read from the title's own job at the construction.
    primary: Option<Producer>,
    /// The last invocation number given to an emit, a hook or a patch of this construction.
    invocations: AtomicU64,
    /// An entry of this construction was written by a job that is not `primary` (or by none).
    foreign: AtomicBool,
    /// The first accepted entry of the queue over these words (`apply_walks`), for the getter (`life`).
    first: life::FirstCell,
}

impl Generation {
    pub(super) fn new(key: Construction) -> Self {
        work(Work::Allocation, 1);
        Self { key, phase: AtomicU32::new(0), failure: AtomicU32::new(0), journal: Mutex::new(Journal::default()),
            primary: title_producer(), invocations: AtomicU64::new(0), foreign: AtomicBool::new(false),
            first: life::FirstCell::new() }
    }

    fn next_invocation(&self) -> u64 { self.invocations.fetch_add(1, Relaxed) + 1 }

    /// Every entry since the construction must have the constructing producer.
    fn note_author(&self, store: Option<Store>) {
        if store.map(|store| store.producer) != self.primary || self.primary.is_none() {
            self.foreign.store(true, Relaxed);
        }
    }

    fn retired(&self) -> bool { self.phase.load(Acquire) & RETIRED != 0 }

    pub(super) fn retire(&self) {
        if self.phase.fetch_or(RETIRED, AcqRel) & RETIRED == 0 {
            unindex(&self.key);
            count(self.key.epoch, Counter::Replaced);
        }
    }

    fn fail(&self, reason: StampRefusal) {
        if read_only() { return; }
        let _ = self.failure.compare_exchange(0, reason as u32 + 1, Release, Relaxed);
    }

    fn busy_or_late(&self) {
        if read_only() { return; }
        if self.phase.fetch_or(CONFLICT, AcqRel) & CONFLICT == 0 {
            count(self.key.epoch, Counter::BusyOrLate);
        }
        unknown_writes(self.key.epoch);
    }

    fn check(&self) -> Result<(), StampRefusal> {
        let state = self.phase.load(Acquire);
        if state & RETIRED != 0 { return Err(StampRefusal::Grown); }
        if let Some(reason) = StampRefusal::from_code(self.failure.load(Acquire)) { return Err(reason); }
        if state & CONFLICT != 0 { return Err(StampRefusal::SharedWriter); }
        if !live(self.key.epoch) { return Err(StampRefusal::Unapplied); }
        if writes_unknown(self.key.epoch) { return Err(StampRefusal::WritesUnknown); }
        Ok(())
    }

    fn pin(record: Arc<Self>) -> Result<Pin, StampRefusal> {
        record.check()?;
        let state = record.phase.load(Acquire);
        if state & !WRITERS != 0 || state == WRITERS
            || record.phase.compare_exchange(state, state + 1, AcqRel, Acquire).is_err()
        {
            record.busy_or_late();
            return record.check().and(Err(StampRefusal::SharedWriter));
        }
        work(Work::Reservation, 1);
        Ok(Pin(record))
    }

    fn seal(&self, child: bool) -> Result<(), StampRefusal> {
        charge(1)?;
        self.check()?;
        let state = self.phase.load(Acquire);
        // Read only: the seal was made at submit. An unsealed construction is not provable.
        if read_only() { return if state & SEALED != 0 { Ok(()) } else { Err(StampRefusal::WritesUnknown) }; }
        // prepare_entry owns the primary submission claim. This seal can already
        // exist on its mapping retry or when a child runs twice in one submission.
        if state == SEALED { return self.check(); }
        if state != 0 || self.phase.compare_exchange(0, SEALED, AcqRel, Acquire).is_err() {
            // A title writer is live: its pin makes this seal late, and the epoch's writes unknown.
            if child { count(self.key.epoch, Counter::ChildSealBusy); }
            self.busy_or_late();
            return self.check().and(Err(StampRefusal::SharedWriter));
        }
        count(self.key.epoch, if child { Counter::ChildSealed } else { Counter::Sealed });
        self.check()
    }
}

struct Pin(Arc<Generation>);

impl Drop for Pin {
    fn drop(&mut self) { self.0.phase.fetch_sub(1, Release); }
}

pub(crate) struct Emit {
    pin: Pin,
    store: Option<Store>,
}

pub(super) fn record(slot: &Slot, epoch: u64) -> Result<Arc<Generation>, StampRefusal> {
    match record_ro(slot, epoch) {
        Err(StampRefusal::WritesUnknown) => {
            unknown_writes(epoch);
            Err(StampRefusal::WritesUnknown)
        }
        other => other,
    }
}

/// The construction of the slot for this epoch, read only: a busy slot is a plain `writes_unknown`, never a poison.
pub(super) fn record_ro(slot: &Slot, epoch: u64) -> Result<Arc<Generation>, StampRefusal> {
    let Some(locked) = slot.sw.try_lock() else { return Err(StampRefusal::WritesUnknown); };
    locked.as_ref().filter(|record| record.key.epoch == epoch).cloned().ok_or(StampRefusal::Grown)
}

impl Emit {
    pub(super) fn begin(slot: &Slot, epoch: u64, cb: u64) -> Option<Self> {
        let generation = record(slot, epoch).ok()?;
        if generation.key.cb != cb || generation.key.id != slot.generation.load(Acquire) { return None; }
        let pin = Pin::from_record(generation)?;
        let store = emit_store(&pin.0);
        pin.0.note_author(store);
        Some(Self { pin, store })
    }

    pub(super) fn publish(self, address: u64, words: &[u32]) {
        let generation = &self.pin.0;
        if generation.check().is_err() { return; }
        let key = generation.key;
        let Some(end) = address.checked_add(words.len() as u64 * 4) else {
            generation.fail(StampRefusal::Grown);
            return;
        };
        if address < key.begin || end > key.end || address & 3 != 0 {
            generation.fail(StampRefusal::Grown);
            return;
        }
        let Some(mut journal) = generation.journal.try_lock() else {
            generation.busy_or_late();
            return;
        };
        let pos = journal.packets.partition_point(|packet| packet.start < address);
        if (pos != 0 && journal.packets[pos - 1].end > address)
            || journal.packets.get(pos).is_some_and(|packet| packet.start < end)
        {
            generation.fail(StampRefusal::SharedWriter);
            return;
        }
        let offset = journal.words.len();
        if journal.packets.len() == RECEIPTS || words.len() > JOURNAL_WORDS - offset {
            generation.fail(StampRefusal::ReceiptOverflow);
            return;
        }
        work(Work::Copy, words.len() * 4);
        if journal.words.capacity() - offset < words.len() { work(Work::Allocation, 1); }
        if journal.packets.capacity() == journal.packets.len() { work(Work::Allocation, 1); }
        journal.words.extend_from_slice(words);
        journal.packets.insert(pos, Packet { start: address, end, offset, store: self.store });
    }

    pub(super) fn fail(self, reason: StampRefusal) { self.pin.0.fail(reason); }

    /// Journal an in-place patch of the 0x9F header at `cmd` with this emit's author. A patch of one header word
    /// by one producer replaces its earlier one, so a block that grows pair by pair stays within the cap.
    fn patch(self, cmd: u64, field: PatchField, words: [u32; 2]) {
        let generation = &self.pin.0;
        if generation.check().is_err() { return; }
        let key = generation.key;
        if cmd & 3 != 0 || cmd < key.begin || cmd.checked_add(16).is_none_or(|end| end > key.end) {
            generation.fail(StampRefusal::Grown);
            return;
        }
        let Some(mut journal) = generation.journal.try_lock() else {
            generation.busy_or_late();
            return;
        };
        let producer = self.store.map(|store| store.producer);
        let at = journal.patches.iter()
            .position(|patch| patch.cmd == cmd && patch.field == field && patch.store.map(|store| store.producer) == producer);
        match at {
            Some(at) => journal.patches[at] = Patch { cmd, field, words, store: self.store },
            None if journal.patches.len() == PATCHES => generation.fail(StampRefusal::ReceiptOverflow),
            None => {
                if journal.patches.capacity() == journal.patches.len() { work(Work::Allocation, 1); }
                journal.patches.push(Patch { cmd, field, words, store: self.store });
            }
        }
    }
}

impl Pin {
    fn from_record(generation: Arc<Generation>) -> Option<Self> {
        Generation::pin(generation).ok()
    }
}

// ---------------------------------------------------------------------------
// What the title side gives the record's feed. Each answer is the title's own capture, read from this
// construction's journal under `try_lock`, within the journal caps and never waiting. Nothing here reads the
// old core. A construction built before the capture armed has no journal: the answer is the missing history.

/// The journal of `cb` as the generation `generation`.
fn generation_of(epoch: u64, cb: u64, generation: u64) -> Result<Arc<Generation>, StampRefusal> {
    if !live(epoch) { return Err(StampRefusal::Unapplied); }
    let Some(table) = TABLE.get() else { return Err(no_history(epoch)); };
    let Some(index) = table.probe(cb) else { return Err(no_history(epoch)); };
    let slot = &table.slots[index];
    let found = record(slot, epoch).map_err(|reason| match reason {
        StampRefusal::WritesUnknown => reason,
        _ => no_history(epoch),
    })?;
    if found.key.cb != cb || found.key.id != generation || slot.generation.load(Acquire) != generation {
        return Err(StampRefusal::Grown);
    }
    Ok(found)
}

/// SW `title_primary` at the feed: the producer that constructed the buffer, and whether every entry since then
/// came from that producer with no failure. A construction made by a job with no fiber has no producer.
#[allow(dead_code)] // The feed lands with lane C2-W's wave 4.
pub(in crate::gpu) struct TitleLife {
    pub producer: u64,
    pub history: Result<(), StampRefusal>,
}

#[allow(dead_code)] // The feed lands with lane C2-W's wave 4.
pub(in crate::gpu) fn title_life(epoch: u64, cb: u64, generation: u64) -> Result<TitleLife, StampRefusal> {
    let found = generation_of(epoch, cb, generation)?;
    let primary = found.primary.ok_or(StampRefusal::SharedWriter)?;
    let history = found.check().and_then(|()| {
        if found.foreign.load(Acquire) { Err(StampRefusal::SharedWriter) } else { Ok(()) }
    });
    Ok(TitleLife { producer: primary.0, history })
}

/// One executed packet's emission receipt, owned (`dp::Emit` borrows its words).
#[allow(dead_code)] // The feed lands with lane C2-W's wave 4.
pub(in crate::gpu) struct OwnedEmit {
    pub producer: u64,
    pub invocation: u64,
    pub site: u64,
    pub destination: u64,
    pub words: Box<[u32]>,
}

impl OwnedEmit {
    #[allow(dead_code)] // The feed lands with lane C2-W's wave 4.
    pub(in crate::gpu) fn emit(&self, construction: dp::Construction) -> dp::Emit<'_> {
        dp::Emit { producer: self.producer, invocation: self.invocation, site: self.site, construction,
            destination: self.destination, words: &self.words }
    }
}

/// The site of every HLE emit: the one writer path the title's command writers share. Never zero.
const EMIT_SITE: u64 = 1;
/// Packets one lookup decodes inside one emit before it refuses.
const SPLIT_PACKETS: usize = RECEIPTS;

/// SW `title_emit` at the feed: the author of the packet the dispatcher fetched at `address`. The packet must lie
/// inside one journaled emit, start at a decoded packet boundary of it, and carry the words the title wrote (a 0x9F
/// header: its words 1 to 3 as the title's own patches left them, `patched`). A packet written by a job with no
/// fiber has no author (`clip_stamp_shared_writer`). A packet written by another producer is returned with that
/// producer, and the record refuses a clip write by it (`sw_secondary_clip_write`).
#[allow(dead_code)] // The feed lands with lane C2-W's wave 4.
pub(in crate::gpu) fn emit_receipt(
    epoch: u64, cb: u64, generation: u64, address: u64, fetched: &[u32],
) -> Result<OwnedEmit, StampRefusal> {
    let found = generation_of(epoch, cb, generation)?;
    found.check()?;
    if fetched.is_empty() || address & 3 != 0 { return Err(StampRefusal::SharedWriter); }
    let Some(journal) = found.journal.try_lock() else {
        found.busy_or_late();
        return Err(StampRefusal::SharedWriter);
    };
    let (packet, offset) = split_at(&journal, address, fetched.len())?;
    let store = packet.store.ok_or(StampRefusal::SharedWriter)?;
    let written = &journal.words[offset..offset + fetched.len()];
    // Every indexed-header form (0x9F context, 0x63 SH, UC) shares the title's patch writers and this path.
    let indexed = fetched.len() == 4 && written[0] >> 30 == 3
        && matches!((written[0] >> 8) & 0xff, op::LOAD_CONTEXT_REG_INDEX | op::LOAD_SH_REG_INDEX | op::LOAD_UCONFIG_REG);
    let mut expected = [0u32; 4];
    if indexed { expected.copy_from_slice(written); }
    for patch in journal.patches.iter().filter(|patch| patch.cmd == address) {
        // A patch by another producer at this address is never filtered out, whatever words it left.
        match patch.store {
            Some(author) if author.producer == store.producer => {}
            Some(_) => {
                count(epoch, Counter::Secondary);
                return Err(StampRefusal::SwSecondaryClipWrite);
            }
            None => return Err(StampRefusal::SharedWriter),
        }
        if indexed {
            match patch.field {
                PatchField::Address => expected[1..3].copy_from_slice(&patch.words),
                PatchField::Count => expected[3] = patch.words[0],
            }
        }
    }
    if indexed {
        // The title's patch is the only explanation for a header that no longer matches what it emitted.
        if fetched != expected { return Err(StampRefusal::BlockCount); }
    } else if fetched != written {
        return Err(StampRefusal::SharedWriter);
    }
    work(Work::Copy, fetched.len() * 4);
    work(Work::Allocation, 1);
    Ok(OwnedEmit { producer: store.producer.0, invocation: store.invocation, site: EMIT_SITE, destination: address,
        words: fetched.into() })
}

/// The journaled emit that holds the packet at `address` of `len` words, and the journal offset of that packet.
/// The packet must start at a decoded packet boundary of the emit and end where the decoded packet ends.
fn split_at(journal: &Journal, address: u64, len: usize) -> Result<(Packet, usize), StampRefusal> {
    let pos = journal.packets.partition_point(|packet| packet.start <= address);
    let packet = *journal.packets.get(pos.wrapping_sub(1)).ok_or(StampRefusal::SharedWriter)?;
    let stop = address.checked_add(len as u64 * 4).ok_or(StampRefusal::SharedWriter)?;
    if packet.end < stop { return Err(StampRefusal::SharedWriter); }
    let mut at = packet.start;
    let mut offset = packet.offset;
    for _ in 0..SPLIT_PACKETS {
        if at == address {
            return if packet_words(journal.words[offset])? == len { Ok((packet, offset)) } else { Err(StampRefusal::SharedWriter) };
        }
        let step = packet_words(journal.words[offset])?;
        at += step as u64 * 4;
        offset += step;
        if at > address || offset >= journal.words.len() { break; }
    }
    // Past the cap, or inside a packet: this position is not a packet of this emit.
    Err(if at < address { StampRefusal::ReceiptOverflow } else { StampRefusal::SharedWriter })
}

/// The facts of one completed setter hook, as the record's setter receipt needs them. The feed adds the occurrence,
/// and the table storage only when its copy's source is `table` and its mapping generation is `map_gen`.
#[allow(dead_code)] // The feed lands with lane C2-W's wave 4.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) struct SetterFacts {
    pub producer: u64,
    pub encoder: u64,
    pub encoder_cb: u64,
    pub invocation: u64,
    pub site: u64,
    pub index: u32,
    pub table: u64,
    pub map_gen: u64,
    pub pair_address: u64,
    pub committed_pair: [u32; 2],
    pub count_address: u64,
    pub committed_count: u32,
    pub cached_address: u64,
    pub cached_word: u32,
    /// The data window the hook captured (the data command buffer's object, and its bounds as that object held them):
    /// for C2-W's cross-check of its own `pair_window` against the title's. Facts only: no refusal rests on them here.
    pub data_cb: u64,
    pub data_begin: u64,
    pub data_end: u64,
}

/// SW `title_hook` at the feed: the one hook the title completed for this block and pair index, or
/// `clip_pair_unreceipted`.
#[allow(dead_code)] // The feed lands with lane C2-W's wave 4.
pub(in crate::gpu) fn setter_receipt(
    epoch: u64, cb: u64, generation: u64, block: u64, index: u32,
) -> Result<SetterFacts, StampRefusal> {
    let found = generation_of(epoch, cb, generation)?;
    found.check()?;
    let Some(journal) = found.journal.try_lock() else {
        found.busy_or_late();
        return Err(StampRefusal::SharedWriter);
    };
    let at = journal.pairs.partition_point(|pair| (pair.hook.block, pair.hook.pair) < (block, index));
    let pair = journal.pairs.get(at).filter(|pair| (pair.hook.block, pair.hook.pair) == (block, index))
        .ok_or(StampRefusal::PairUnreceipted)?;
    let hook = &pair.hook;
    let pair_address = hook.pairs.checked_add(u64::from(index) * 8).ok_or(StampRefusal::PairUnreceipted)?;
    Ok(SetterFacts {
        producer: pair.store.producer.0, encoder: pair.encoder, encoder_cb: found.key.cb,
        invocation: pair.store.invocation, site: pair.site, index, table: hook.pairs, map_gen: pair.map_gen,
        pair_address, committed_pair: [u32::from(CLIP_REGISTER), hook.word], count_address: block + 12,
        committed_count: pair.count, cached_address: pair.encoder + 0xfc, cached_word: hook.word,
        data_cb: hook.data_cb, data_begin: hook.data_begin, data_end: hook.data_end,
    })
}

/// The title patched the 0x9F header at `cmd` in place (`field`; `words` are the resulting words, never the amount
/// added). The patch writers carry no command buffer, so it is journaled only when the header (`cmd..cmd+16`) lies
/// in exactly one live generation: a retired or replaced one is not taken. Two live generations that both hold it
/// are ambiguous and both refuse (`clip_stamp_shared_writer`). With none, nothing is journaled, and a header that
/// then differs from what the title emitted refuses at the header (`clip_stamp_block_count`). Cost, armed only: one
/// bucket of the page index (`PAGES`, 8 cells in one cache line) and the candidates it names, where it was one pass
/// over 1024 slots of about 13 KB each.
#[allow(dead_code)] // agc_cmd.rs's two patch writers call it through `stamp::patch_header`.
pub(super) fn patch_header(epoch: u64, cmd: u64, field: PatchField, words: [u32; 2]) {
    if !live(epoch) { return; }
    let Some(table) = TABLE.get() else { return; };
    let Some(end) = cmd.checked_add(16) else { return; };
    let page = cmd >> PAGE_SHIFT;
    let mut only: Option<(&Slot, Arc<Generation>)> = None;
    let mut ambiguous = false;
    for cell in bucket(page) {
        work(Work::Scan, 1);
        let held = cell.load(Acquire);
        if held == 0 || held >> 12 != page { continue; }
        let slot = &table.slots[(held & 0xfff) as usize - 1];
        let Ok(held) = record(slot, epoch) else { ambiguous = true; continue; };
        // The bounds are the generation's own: a slot reused in between is not this one.
        if held.retired() || slot.generation.load(Acquire) != held.key.id
            || !(held.key.begin <= cmd && end <= held.key.end) { continue; }
        if let Some((_, earlier)) = only.take() {
            earlier.fail(StampRefusal::SharedWriter);
            held.fail(StampRefusal::SharedWriter);
            ambiguous = true;
        }
        only = Some((slot, held));
    }
    if ambiguous { return; }
    let Some((slot, held)) = only else { return; };
    if let Some(emit) = Emit::begin(slot, epoch, held.key.cb) { emit.patch(cmd, field, words); }
}

// The page index of live constructions: which slots hold a command-buffer page (`cmd >> 16`). Filled at construct,
// cleared at reset, retire and arm. A fixed table of 2048 buckets of 8 cells (one cache line each), lock free: a
// cell is `page << 12 | slot + 1`, 0 empty. A bucket that is full, or a buffer wider than `MAX_PAGES` pages,
// fails that construction (`clip_stamp_receipt_overflow`): it is never left unindexed and credited.
const PAGE_SHIFT: u32 = 16;
const BUCKETS: usize = 2048;
const WAYS: usize = 8;
const MAX_PAGES: u64 = 256;
static PAGES: [AtomicU64; BUCKETS * WAYS] = [const { AtomicU64::new(0) }; BUCKETS * WAYS];

fn bucket(page: u64) -> &'static [AtomicU64] {
    let home = (page.wrapping_mul(KEY_STEP) >> 40) as usize & (BUCKETS - 1);
    &PAGES[home * WAYS..(home + 1) * WAYS]
}

fn cell_of(page: u64, slot: usize) -> u64 { page << 12 | (slot as u64 + 1) }

fn pages_of(key: &Construction) -> std::ops::RangeInclusive<u64> {
    key.begin >> PAGE_SHIFT..=key.end.saturating_sub(1).max(key.begin) >> PAGE_SHIFT
}

/// Index a new construction of slot `slot`. Called by `construct` before the generation is published.
pub(super) fn index_generation(slot: usize, generation: &Generation) {
    let pages = pages_of(&generation.key);
    if pages.end() - pages.start() >= MAX_PAGES {
        generation.fail(StampRefusal::ReceiptOverflow);
        // An unindexed overlap is invisible to `life::sole`, so the epoch is poisoned instead.
        unknown_writes(generation.key.epoch);
        return;
    }
    for page in pages {
        let want = cell_of(page, slot);
        let placed = bucket(page).iter().any(|cell| cell.load(Relaxed) == want
            || cell.compare_exchange(0, want, AcqRel, Relaxed).is_ok());
        if !placed {
            generation.fail(StampRefusal::ReceiptOverflow);
            unknown_writes(generation.key.epoch);
        }
    }
}

fn unindex(key: &Construction) {
    let Some(table) = TABLE.get() else { return; };
    let Some(slot) = table.probe(key.cb) else { return; };
    let pages = pages_of(key);
    if pages.end() - pages.start() >= MAX_PAGES { return; }
    for page in pages {
        let want = cell_of(page, slot);
        for cell in bucket(page) { let _ = cell.compare_exchange(want, 0, AcqRel, Relaxed); }
    }
}

/// Arm: no construction survives, so no cell does.
pub(super) fn clear_index() {
    for cell in PAGES.iter() { cell.store(0, Relaxed); }
}

pub(super) fn append_row(out: &mut String, epoch: u64, hz: u64) {
    for (name, count) in NAMES.into_iter().zip(&COUNTS) {
        let _ = write!(out, " {name}={}", count.load(Relaxed));
    }
    for (reason, count) in StampRefusal::ALL.iter().zip(&NEXT_WALL) {
        let count = count.load(Relaxed);
        if count != 0 { let _ = write!(out, " sw_next_wall_{}={count}", reason.label()); }
    }
    if let Some(armed) = ue::report_epoch(epoch) {
        ue::append_row(out, &armed, epoch, hz);
    }
    pw::render_fields(out, epoch);
}

/// The precheck's own counters: the last keys of the row, after the 7B.56 split keys.
pub(super) fn append_precheck(out: &mut String) {
    let [calls, deferred, refused] = PRECHECKS.each_ref().map(|count| count.load(Relaxed));
    let _ = write!(out, " precheck_calls={calls} precheck_deferred={deferred} precheck_refused={refused}");
}

#[derive(Clone, Copy, Default)]
pub(in crate::gpu) struct GatePasses {
    pub(in crate::gpu) sw: bool,
    pub(in crate::gpu) ue: bool,
    pub(in crate::gpu) pw: bool,
}

pub(super) fn count_next_wall(epoch: u64, gates: GatePasses, reason: StampRefusal, first: impl FnOnce() -> bool) {
    if gates.sw && gates.ue && gates.pw && live(epoch) && first() {
        work(Work::Counter, 1);
        NEXT_WALL[reason as usize].fetch_add(1, Relaxed);
    }
}

/// A construction, grow, reset or retire of a buffer. UE receives the same events. A published pass that
/// bound an older generation of this buffer is replaced: its record can no longer be used (`clip_stamp_grown`).
pub(super) fn publish_lifecycle(epoch: u64, cb: u64, generation: u64, _interval: Range<u64>) {
    if PASS_COUNT.load(Relaxed) == 0 { return; }
    let Some(mut list) = PASS_LIST.try_lock() else {
        unknown_writes(epoch);
        return;
    };
    for entry in list.iter_mut() {
        if entry.pass.accepted().epoch == epoch && entry.pass.replaced_by(cb, generation) { entry.replaced = true; }
    }
}

/// SW `publish_lifecycle`: the stamp epoch, command buffer, construction identity, backing bounds, cursor,
/// accepted extent, lifecycle events and first accepted use the record holds, bound to this construction.
/// Returns the lifetime's index in the record.
fn lifetime(
    pass: Option<&dp::Record>, key: Construction, span: &Range<u64>, occurrence: Option<Occurrence>,
) -> Result<usize, StampRefusal> {
    charge(2)?;
    // Missing history: no record, or none for this construction (`ue_history_lost`).
    let Some(record) = pass else { return Err(no_history(key.epoch)); };
    let Some(index) = life_of(record, key) else { return Err(no_history(key.epoch)); };
    let life = &record.lifetimes()[index];
    // A sticky conflict recorded before a reset or reuse keeps its own refusal.
    life.producer_history.map_err(|reason| refuse_reason(key.epoch, reason))?;
    match &*life.lifecycle {
        [dp::Lifecycle::Construct] => {}
        [] => return Err(StampRefusal::UnmappedEntry),
        // Any later grow, reset or retire event replaced the generation.
        _ => return Err(StampRefusal::Grown),
    }
    let accepted = record.accepted();
    if life.first_use != accepted { return Err(StampRefusal::Resubmitted); }
    if index == 0 && let Some(occurrence) = occurrence
        && (occurrence.id.submission != accepted.submission || occurrence.id.entry != accepted.entry)
    {
        return Err(StampRefusal::Resubmitted);
    }
    if life.bounds != (key.begin..key.end) || life.cursor < span.end { return Err(StampRefusal::Grown); }
    // The accepted extent is the one this fold reads: another is an ambiguous lifetime.
    if life.accepted != *span { return Err(no_predecessor(key.epoch)); }
    Ok(index)
}

struct PendingHook {
    emit: Emit,
    encoder: u64,
    site: u64,
    hook: HookReceipt,
    map_gen: u64,
    store: Option<Store>,
}

pub(super) fn await_hook_completion(emit: Emit, site: u64, encoder: u64, captured: [u64; 6], map_gen: u64) {
    let [block, pairs, packed, data_cb, data_begin, data_end] = captured;
    // The pin took this hook's author when it was made: this job's producer and the next invocation.
    #[cfg(test)]
    let store = if fixture::active() { fixture::emit() } else { emit.store };
    #[cfg(not(test))]
    let store = emit.store;
    let pending = PendingHook {
        emit, encoder, site, map_gen,
        hook: HookReceipt { block, pairs, pair: packed as u32, word: (packed >> 32) as u32,
            data_cb, data_begin, data_end, used: false },
        store,
    };
    if let Err(pending) = install_completion(site, pending) {
        note_shared_writer(None);
        pending.emit.fail(StampRefusal::SharedWriter);
    }
}

/// SW `install_completion`. The three hook sites are the return addresses of the title's pair-append helper call
/// (0x1d182f0), and the helper stores the pair, the remaining count and the packet count (AddRegisters) before it
/// returns. The game writes `[encoder+0xfc]` back before the call. So the hook runs after both stores and the
/// completion is made here, at the hook: its reads are the game's words as they stand, and the record's setter
/// receipt is compared with the result at the fold (`title_hook`). There is no deferred completion.
/// Gives the pin back (and so refuses) when the hook has no author (no fiber) or is not at a hook site.
fn install_completion(site: u64, pending: PendingHook) -> Result<(), PendingHook> {
    #[cfg(test)]
    if fixture::active() { return fixture::install(pending); }
    if !crate::gpu::native_pass::clip::SITES.contains(&site) {
        pending.emit.fail(StampRefusal::HookCapture);
        return Ok(());
    }
    let Some(store) = pending.store else { return Err(pending); };
    complete_hook(pending, store);
    Ok(())
}

/// SW `title_hook`: the record's setter receipt for this hook must describe the same hook: block, pair index,
/// the pair and count the title stored, the cached word, and the same producer, encoder, site and invocation the
/// title's own capture named. Missing receipt, author or completion is `clip_stamp_shared_writer`.
fn title_hook(pass: Option<&dp::Record>, key: Construction, pair: &Pair) -> Result<Store, StampRefusal> {
    let record = pass.ok_or(StampRefusal::SharedWriter)?;
    let life = life_of(record, key).ok_or(StampRefusal::SharedWriter)?;
    let hook = &pair.hook;
    let mut found = None;
    for block in record.blocks() {
        if block.command.buffer != life || block.command.packet != hook.block { continue; }
        for setter in &block.setters {
            if setter.index == hook.pair && found.replace(setter).is_some() { return Err(StampRefusal::SharedWriter); }
        }
    }
    let setter = found.ok_or(StampRefusal::SharedWriter)?;
    let pair_address = hook.pairs.checked_add(u64::from(hook.pair) * 8);
    if setter.encoder != pair.encoder || setter.encoder_cb != key.cb || setter.construction.object != key.cb
        || setter.construction.stamp_generation != key.id || setter.invocation == 0 || setter.site == 0
        || setter.site != pair.site
        || Some(setter.pair_address) != pair_address || Some(setter.committed_count) != hook.pair.checked_add(1)
        || setter.committed_pair[0] != u32::from(CLIP_REGISTER)
        || setter.encoder.checked_add(0xfc) != Some(setter.cached_address)
        || setter.producer != pair.store.producer.0 || setter.invocation != pair.store.invocation
    {
        return Err(StampRefusal::SharedWriter);
    }
    if setter.cached_word != hook.word { return Err(StampRefusal::CachedWordDiffers); }
    Ok(Store { producer: Producer(setter.producer), invocation: setter.invocation })
}

/// Check every completed hook of the construction against the record's setter receipts. With no record, or a
/// receipt that does not agree, the construction is refused: a hook the record cannot vouch for is never credited.
fn check_pairs(generation: &Generation, journal: &Journal, pass: Option<&dp::Record>) -> Result<(), StampRefusal> {
    if journal.pairs.is_empty() { return Ok(()); }
    #[cfg(test)]
    if fixture::active() { return Ok(()); }
    // With no record there is nothing to compare the hooks with. That is the record's absence, not evidence
    // against the hooks: refuse the entry, and keep the construction's history whole.
    let Some(pass) = pass else { return Err(no_history(generation.key.epoch)); };
    charge(journal.pairs.len() * 4)?;
    for pair in &journal.pairs {
        if let Err(reason) = title_hook(Some(pass), generation.key, pair) {
            generation.fail(reason);
            return Err(reason);
        }
    }
    Ok(())
}

fn complete_hook(pending: PendingHook, store: Store) {
    let PendingHook { emit, encoder, site, hook, map_gen, store: expected } = pending;
    let generation = &emit.pin.0;
    if generation.check().is_err() { return; }
    if expected != Some(store) {
        generation.fail(StampRefusal::SharedWriter);
        return;
    }
    let words = checked::<16>(hook.block, map_gen);
    let value = hook.pairs.checked_add(u64::from(hook.pair) * 8).and_then(|at| checked::<8>(at, map_gen));
    let Some(count) = hook.pair.checked_add(1) else {
        generation.fail(StampRefusal::HookCapture);
        return;
    };
    let data = checked::<32>(hook.data_cb, map_gen);
    if checked::<8>(encoder, map_gen).map(u64::from_le_bytes) != Some(generation.key.cb)
        || !words.is_some_and(|words| qword(&words, 4) == hook.pairs && dword(&words, 12) == count
            && dword(&words, 0) == crate::hle::libs::agc::pm4_hdr(op::LOAD_CONTEXT_REG_INDEX, 3, false))
        || !value.is_some_and(|value| dword(&value, 0) == u32::from(CLIP_REGISTER))
        || !data.is_some_and(|data| (qword(&data, 0), qword(&data, 8)) == (hook.data_begin, hook.data_end)
            && qword(&data, 24) <= hook.pairs && hook.pairs.saturating_add(u64::from(count) * 8) <= hook.data_end)
    {
        generation.fail(StampRefusal::HookCapture);
        return;
    }
    if value.is_some_and(|value| dword(&value, 4) != hook.word) {
        generation.fail(StampRefusal::CachedWordDiffers);
        return;
    }
    let Some(mut journal) = generation.journal.try_lock() else {
        generation.busy_or_late();
        return;
    };
    if journal.pairs.len() == HOOKS {
        generation.fail(StampRefusal::ReceiptOverflow);
        return;
    }
    let id = (hook.block, hook.pair);
    let at = journal.pairs.partition_point(|pair| (pair.hook.block, pair.hook.pair) < id);
    if journal.pairs.get(at).is_some_and(|pair| (pair.hook.block, pair.hook.pair) == id) {
        generation.fail(StampRefusal::PairUnreceipted);
        return;
    }
    if journal.pairs.capacity() == journal.pairs.len() { work(Work::Allocation, 1); }
    journal.pairs.insert(at, Pair { hook, store, count, encoder, site, map_gen });
}

/// The exact accepted occurrence and its witnessed predecessor, supplied by UE.
#[derive(Clone, Copy)]
struct Occurrence {
    id: OccurrenceId,
    predecessor: Option<OccurrenceId>,
    /// The game's receipt of the entry (`ue::serial`), where the occurrence is the production one: the game order is
    /// proven against the queue's tail at apply (`chain_order`). The test seams carry none.
    game: Option<ue::serial::Step>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct OccurrenceId {
    submission: u64,
    entry: u32,
}

#[derive(Clone, Copy)]
struct AcceptedInput {
    queue: u32,
    ordinal: usize,
}

thread_local! {
    static INPUT: Cell<Option<AcceptedInput>> = const { Cell::new(None) };
    /// Set by `fold_entry` for the entry it folds now: the sealed construction was proven but the pass has no record
    /// yet (the record exists only at the command processor's bind, after this fold).
    static RECORD_MISSING: Cell<bool> = const { Cell::new(false) };
}

/// Clears the flag before a fold.
pub(super) fn clear_record_missing() { RECORD_MISSING.set(false); }

/// Whether the fold that ran last on this thread reached its record-dependent checks with a sealed construction
/// (root and every child sealed from the game's own words) and no record.
pub(super) fn record_missing() -> bool { RECORD_MISSING.get() }

#[derive(Clone, Copy)]
struct Site {
    occurrence: Option<Occurrence>,
    callers: [u64; MAX_DEPTH as usize],
    depth: u32,
    generations: [u64; MAX_DEPTH as usize + 1],
}

impl Site {
    fn root(occurrence: Option<Occurrence>, generation: u64) -> Self {
        let mut generations = [0; MAX_DEPTH as usize + 1];
        generations[0] = generation;
        Self { occurrence, callers: [0; MAX_DEPTH as usize], depth: 0, generations }
    }

    fn child(mut self, caller: u64) -> Result<Self, StampRefusal> {
        let Some(at) = self.callers.get_mut(self.depth as usize) else { return Err(StampRefusal::ChainDepth); };
        *at = caller;
        self.depth += 1;
        Ok(self)
    }

    fn bind(mut self, generation: u64) -> Result<Self, StampRefusal> {
        let depth = self.depth as usize;
        charge(depth)?;
        if self.generations[..depth].contains(&generation) { return Err(StampRefusal::ChainDepth); }
        self.generations[depth] = generation;
        Ok(self)
    }
}

/// The occurrence of the entry in game order, from the game receipt of the submit call (`ue::serial`, read before this
/// prepare). The submission is the one the entry's pass was accepted under: the sequence is not assigned yet, so
/// `chain_order` asks the actual one at apply, and a pass accepted under another submission refuses there. The entry
/// is the game's own array position (accepted ordinal), compared with the pass's by `lifetime`. A refused receipt
/// refuses the entry by its name (`ue_serial_*`), counted once here.
/// Where the game's receipt of an entry is read from: the submit call being prepared (this thread's), or the one
/// prepare kept for the entry (`FirstUse.step`, which is `None` when the call had no receipt).
#[derive(Clone, Copy)]
enum StepFrom {
    Now,
    Kept(Option<ue::serial::Step>),
}

fn accepted_occurrence(
    input: AcceptedInput, key: Construction, _span: &Range<u64>, pass: Option<&dp::Record>, from: StepFrom,
) -> Result<Option<Occurrence>, StampRefusal> {
    #[cfg(test)]
    if fixture::active() {
        return Ok(Some(Occurrence {
            id: OccurrenceId { submission: 1, entry: input.ordinal as u32 }, predecessor: None, game: None,
        }));
    }
    // A test seam for the record checks until UE supplies the witnessed occurrence in game order.
    #[cfg(test)]
    if fixture::OCCURRENCE.get() {
        let entry = input.ordinal as u32;
        let submission = fixture::SUBMISSION.get();
        return Ok(Some(Occurrence { id: OccurrenceId { submission, entry },
            predecessor: entry.checked_sub(1).map(|entry| OccurrenceId { submission, entry }), game: None }));
    }
    // Only a graphics entry with a pass has one. Without a pass the entry has no history, which `fold_entry` names.
    let Some(pass) = pass.filter(|_| input.queue == crate::gpu::GFX) else { return Ok(None) };
    let entry = u32::try_from(input.ordinal).map_err(|_| no_predecessor(key.epoch))?;
    // The receipt of the submit call being prepared, or (at the bind, long after) the one prepare kept.
    let step = match from {
        StepFrom::Kept(Some(step)) => step,
        // Never the receipt on this thread: at the bind it belongs to some other call. The kept step is the answer.
        StepFrom::Kept(None) => {
            return Err(ue::serial::count(key.epoch, ue::serial::Unproved::Unread.cause().into()));
        }
        StepFrom::Now => ue::serial::step(input.ordinal)
            .map_err(|unproved| ue::serial::count(key.epoch, unproved.cause().into()))?,
    };
    let submission = pass.accepted().submission;
    Ok(Some(Occurrence {
        id: OccurrenceId { submission, entry },
        predecessor: entry.checked_sub(1).map(|entry| OccurrenceId { submission, entry }),
        game: Some(step),
    }))
}

/// SW `sealed_child`: the child binding is per executed edge and must identify a unique construction with this
/// extent, read from the call the record holds at this site. Missing seal is `clip_stamp_shared_writer`.
fn sealed_child(pass: Option<&dp::Record>, site: Site, span: &Range<u64>) -> Option<Arc<Generation>> {
    #[cfg(test)]
    if fixture::active() {
        return record(TABLE.get()?.by_base(span.start).ok()?, EPOCH.load(Acquire)).ok();
    }
    let pass = pass?;
    let depth = site.depth as usize;
    let call = *site.callers.get(depth.checked_sub(1)?)?;
    let bytes = span.end.checked_sub(span.start)?;
    charge(pass.children().len() + 1).ok()?;
    let mut edge = None;
    for child in pass.children() {
        if child.call.packet == call && usize::from(child.call.depth) + 1 == depth
            && child.call.callers[..depth - 1] == site.callers[..depth - 1]
            && child.target == span.start && u64::from(child.dwords) * 4 == bytes
            && edge.replace(child).is_some()
        {
            return None;
        }
    }
    let edge = edge?;
    // The parent resumes only on return: an edge still open has no child effects to apply.
    edge.returned_before?;
    let life = pass.lifetimes().get(edge.sealed)?;
    life.producer_history.ok()?;
    let table = TABLE.get()?;
    let slot = &table.slots[table.probe(life.construction.object)?];
    let generation = record(slot, EPOCH.load(Acquire)).ok()?;
    (generation.key.cb == life.construction.object && generation.key.id == life.construction.stamp_generation)
        .then_some(generation)
}

/// A lease covers all writers. A comparison or an observer-only image cannot implement it.
#[allow(dead_code)]
trait Lease: Send + Sync {
    fn attributed(&self, store: Store, address: u64, words: usize) -> bool;
    fn count_commit(&self, address: u64, count: u32, last_clip_store: Option<Store>) -> bool;
    fn pair_window(&self, packet: u64, table: u64, count: u32) -> Option<Range<u64>>;
    fn validate(&self) -> Result<(), StampRefusal>;
    /// The storage actually consumed by this region is covered through use.
    fn ready(&self, site: Site) -> bool;
}

/// SW `construction_lease`: a lease is retained through use, including the root and every executed child.
/// It is the record's own pinned storage for the executed words and every pair window.
fn construction_lease(key: Construction, region: Option<&RegionIndex>, span: &Range<u64>) -> Option<Box<dyn Lease>> {
    #[cfg(test)]
    if let Some(lease) = fixture::lease() { return Some(Box::new(lease)); }
    let region = region?;
    let record = &region.record;
    let life = record.lifetimes().get(region.life)?;
    life.producer_history.ok()?;
    let words = record.protected().get(life.storage)?;
    let covered = words.range();
    (covered.start <= span.start && span.end <= covered.end && words.storage().mapping == record.capture().identity.mapping)
        .then(|| Box::new(RecordLease { region: region.clone(), epoch: key.epoch, span: span.clone() }) as Box<dyn Lease>)
}

/// The record's own pinned storage is the lease: its words cannot be written, remapped or reused while it is held.
struct RecordLease {
    region: RegionIndex,
    epoch: u64,
    span: Range<u64>,
}

impl RecordLease {
    fn blocks(&self) -> impl Iterator<Item = &dp::Block> {
        self.region.record.blocks().iter().filter(|block| self.region.owns(&block.command))
    }
}

impl Lease for RecordLease {
    fn attributed(&self, store: Store, address: u64, words: usize) -> bool {
        if !live(self.epoch) { return false; }
        let record = &self.region.record;
        if let Some(ordinal) = self.region.find(address)
            && let Some(command) = record.commands().get(ordinal)
            && command.producer == store.producer.0 && command.invocation == store.invocation
            && record.command_words(ordinal).is_some_and(|packet| packet.len() == words)
        {
            return true;
        }
        words == 2 && self.blocks().any(|block| block.setters.iter().any(|setter| setter.pair_address == address
            && setter.producer == store.producer.0 && setter.invocation == store.invocation))
    }

    fn count_commit(&self, address: u64, count: u32, last_clip_store: Option<Store>) -> bool {
        if !live(self.epoch) { return false; }
        let Some(packet) = address.checked_sub(12) else { return false; };
        self.blocks().any(|block| block.command.packet == packet && block.header[3] == count
            && block.window.committed_count == count && block.window.scope != dp::PairScope::Shared
            && last_clip_store.is_none_or(|store| block.setters.iter().any(|setter| setter.committed_count == count
                && setter.producer == store.producer.0 && setter.invocation == store.invocation)))
    }

    fn pair_window(&self, packet: u64, table: u64, count: u32) -> Option<Range<u64>> {
        if !live(self.epoch) { return None; }
        let block = self.blocks().find(|block| block.command.packet == packet)?;
        (block.table == table && block.header[3] == count && block.window.committed_count == count
            && block.window.scope != dp::PairScope::Shared).then(|| block.window.data_bounds.clone())
    }

    fn validate(&self) -> Result<(), StampRefusal> {
        if live(self.epoch) { Ok(()) } else { Err(StampRefusal::Unapplied) }
    }

    fn ready(&self, site: Site) -> bool {
        if !live(self.epoch) || site.depth != self.region.site.depth || site.callers != self.region.site.callers {
            return false;
        }
        let record = &self.region.record;
        let Some(life) = record.lifetimes().get(self.region.life) else { return false; };
        let Some(words) = record.protected().get(life.storage) else { return false; };
        let covered = words.range();
        if covered.start > self.span.start || self.span.end > covered.end { return false; }
        self.blocks().all(|block| {
            let end = block.table.checked_add(8 * u64::from(block.header[3]));
            record.protected().get(block.window.storage).is_some_and(|data| {
                let range = data.range();
                end.is_some_and(|end| range.start <= block.table && end <= range.end)
            })
        })
    }
}

/// SW `consumption_ready`: the storage identity, extent and write protection of what execution consumed.
fn consumption_ready(site: Site, lease: &dyn Lease) -> bool {
    #[cfg(test)]
    if fixture::active() { return fixture::CONSUME.get(); }
    lease.ready(site)
}

/// Retains the construction and the lease instead of consulting recycled slots.
pub(super) struct RegionProof {
    record: Arc<Generation>,
    lease: Option<Box<dyn Lease>>,
    occurrence: Option<Occurrence>,
    failed: AtomicU8,
    next_wall_seen: Box<[AtomicU64]>,
    /// The pass this region was folded from. Absent only for a fixture that has no pass.
    gate: Option<Arc<PassGate>>,
}

impl RegionProof {
    pub(super) fn has_binding(&self) -> bool {
        self.lease.is_some() && self.occurrence.is_some()
    }

    pub(super) fn claim_next_wall(&self, draw_index: usize) -> bool {
        let mask = 1 << (draw_index % 64);
        self.next_wall_seen.get(draw_index / 64)
            .is_some_and(|seen| seen.fetch_or(mask, Relaxed) & mask == 0)
    }

    /// A use that makes the verdict final: the pass must be committed. Nothing is cached, so a withdrawal that
    /// arrives between two uses is seen by the second.
    fn check_credit(&self) -> Result<(), StampRefusal> {
        match &self.gate {
            Some(gate) => gate.check(true),
            #[cfg(test)]
            None if fixture::active() => Ok(()),
            None => Err(StampRefusal::PassUncommitted),
        }
    }

    pub(super) fn check(&self) -> Result<(), StampRefusal> { self.check_with(true) }

    /// `check`. Unscored (the owner's precheck) it only reads: a lease failure is returned, never published as this
    /// region's sticky failure and never counted, so the final use finds and counts it as it does today.
    fn check_with(&self, scored: bool) -> Result<(), StampRefusal> {
        self.record.check()?;
        // A withdrawn pass refuses every use, whatever it already folded.
        if let Some(gate) = &self.gate { gate.check(false)?; }
        if let Some(reason) = StampRefusal::from_code(u32::from(self.failed.load(Acquire))) {
            return Err(reason);
        }
        let result = self.lease.as_deref().map_or(Err(StampRefusal::StreamChanged), Lease::validate);
        if let Err(reason) = result
            && scored
            && self.failed.compare_exchange(0, reason as u8 + 1, AcqRel, Acquire).is_ok()
        {
            match reason {
                StampRefusal::StreamChanged => count(self.record.key.epoch, Counter::StreamUnstable),
                StampRefusal::PairChangedAtUse => count(self.record.key.epoch, Counter::PairUnstable),
                _ => {}
            }
        }
        result
    }
}

fn check_region(region: &Region, scored: bool) -> Result<(), StampRefusal> {
    if let Some(proof) = &region.sw { proof.check_with(scored)?; }
    for (_, child) in &region.children { check_region(child, scored)?; }
    Ok(())
}

fn credit_region(region: &Region) -> Result<(), StampRefusal> {
    if let Some(proof) = &region.sw { proof.check_credit()?; }
    for (_, child) in &region.children { credit_region(child)?; }
    Ok(())
}

/// A use that makes a verdict final (`credit_at`: PW's final credit, `walk_clip`). Every pass the walk rests on
/// must be committed by its owner; a withdrawn one refuses by the withdrawal's name. One atomic load per region.
pub(super) fn check_credit(walk: &WalkStamp) -> Result<(), StampRefusal> {
    let Some(stream) = &walk.stream else { return Ok(()); };
    if stream.region.sw.is_none() { return Ok(()); }
    let oldest = walk.oldest.unwrap_or(stream.ordinal);
    let mut at = stream.as_ref();
    loop {
        credit_region(&at.region)?;
        if at.ordinal <= oldest { return Ok(()); }
        at = at.prev.as_deref().ok_or(StampRefusal::StretchLost)?;
    }
}

fn ordered_predecessors(
    epoch: u64, fold: &Fold, entries: &[EntryResult], sequence: u64, tail: ue::serial::Tail,
) -> Result<(), StampRefusal> {
    let previous = fold.tail.as_ref().and_then(|tail| tail.region.sw.as_ref())
        .and_then(|proof| proof.occurrence).map(|occurrence| occurrence.id);
    let occurrences = entries.iter().map(|entry| {
        entry.outcome.as_ref().ok().map(|done| done.region.sw.as_ref().and_then(|proof| proof.occurrence))
    });
    chain_order(epoch, previous, occurrences, sequence, tail)
}

/// The order of one submission's entries. An entry that is `None` was refused (it breaks the chain of the test
/// occurrences); `Some(None)` has no occurrence. An entry with a game receipt (`Occurrence::game`) is ordered by the
/// game alone: the entries of one call apply together in array order, which is the receipt's order, and the call's
/// first entry must be what the queue ran last (`serial::order`, once per submission, the sequence included). A
/// refused entry has no value to carry, so the chain through it cannot lend a wrong one. The test occurrences keep
/// the chain of ids.
fn chain_order(
    epoch: u64, mut previous: Option<OccurrenceId>, entries: impl Iterator<Item = Option<Option<Occurrence>>>,
    sequence: u64, tail: ue::serial::Tail,
) -> Result<(), StampRefusal> {
    let mut ordered = false;
    for entry in entries {
        let Some(occurrence) = entry else { previous = None; continue; };
        let Some(occurrence) = occurrence else { return Err(no_predecessor(epoch)); };
        if let Some(game) = occurrence.game {
            // The pass was accepted under another submission than the one that runs it: not this entry's pass.
            if occurrence.id.submission != sequence { return Err(no_predecessor(epoch)); }
            if !ordered {
                ordered = true;
                ue::serial::order(tail, game.call_pred, sequence).map_err(|refusal| ue::serial::count(epoch, refusal))?;
            }
        } else if previous != occurrence.predecessor {
            return Err(no_predecessor(epoch));
        }
        previous = Some(occurrence.id);
    }
    Ok(())
}

/// PW and FX call this at each decision. All participating leases must also
/// cover consumption itself before `consumption_ready` can be wired to pass.
pub(super) fn check_walk(walk: &WalkStamp) -> Result<(), StampRefusal> { check_walk_with(walk, true) }

/// `check_walk`; unscored (the owner's precheck) it publishes and counts nothing (`RegionProof::check_with`).
pub(super) fn check_walk_with(walk: &WalkStamp, scored: bool) -> Result<(), StampRefusal> {
    let Some(stream) = &walk.stream else { return Ok(()); };
    if stream.region.sw.is_none() { return Ok(()); } // Preexisting observer fixtures only.
    if EPOCH.load(Acquire) == 0 { return Err(StampRefusal::Unapplied); }
    let oldest = walk.oldest.unwrap_or(stream.ordinal);
    let mut at = stream.as_ref();
    loop {
        check_region(&at.region, scored)?;
        if at.ordinal <= oldest { return Ok(()); }
        at = at.prev.as_deref().ok_or(StampRefusal::StretchLost)?;
    }
}

/// Reads the accepted stream in packet order, then refuses publication unless the
/// consumers can keep the execution proof through credit.
pub(super) fn fold_entry(slot: &Slot, generation: u64, base: u64, end: u64, map_gen: u64) -> Folded {
    charge(1)?;
    let epoch = EPOCH.load(Acquire);
    let record = record(slot, epoch)?;
    let key = record.key;
    if key.id != generation || base != key.begin || end > key.end || slot.generation.load(Acquire) != generation {
        return Err(StampRefusal::Grown);
    }
    record.seal(false)?;
    let span = base..end;
    let (pass, gate) = match find_pass(key) {
        Found::Record(record, gate) => (Some(record), Some(gate)),
        Found::Absent => {
            // No record: the children are sealed from the sealed root's own words (the record's edges are not here).
            life::seal_children(&record, &span, map_gen)?;
            RECORD_MISSING.set(true);
            (None, None)
        }
        Found::Busy => return Err(StampRefusal::WritesUnknown),
        Found::Ambiguous => return Err(no_predecessor(epoch)),
        Found::Refused(reason) => return Err(reason),
    };
    let occurrence = match INPUT.get() {
        Some(input) => accepted_occurrence(input, key, &span, pass.as_deref(), StepFrom::Now)?,
        None => None,
    };
    let site = Site::root(occurrence, key.id);
    if pass.is_some() { lifetime(pass.as_deref(), key, &span, occurrence)?; }
    let mut reads = Vec::new();
    let mut writes = Vec::new();
    let local = scan(&record, span.clone(), map_gen, site, pass.as_ref(), gate.as_ref(), &mut reads, &mut writes)?;
    if MAP_GEN.load(Acquire) != map_gen { return Err(StampRefusal::Mapping); }
    record.check()?;
    if site.occurrence.is_none() { return Err(no_predecessor(epoch)); }
    let Some(lease) = local.region.sw.as_ref().and_then(|proof| proof.lease.as_deref()) else {
        return Err(unstable(epoch, local.has_pairs));
    };
    charge(1)?;
    if !consumption_ready(site, lease) { return Err(unstable(epoch, local.has_pairs)); }
    charge(1)?;
    lease.validate()?;
    Ok(Done { effects: local.effects, seen: local.seen, writes, reads, blind: false, region: local.region })
}

fn check_span(key: Construction, span: &Range<u64>, map_gen: u64) -> Result<(), StampRefusal> {
    charge(7)?;
    work(Work::Copy, 24);
    let Some(header) = checked::<24>(key.cb, map_gen) else {
        return Err(if MAP_GEN.load(Acquire) == map_gen { StampRefusal::Unreadable } else { StampRefusal::Mapping });
    };
    if (qword(&header, 0), qword(&header, 8), qword(&header, 16)) != (span.start, key.end, span.end) {
        return Err(StampRefusal::Grown);
    }
    Ok(())
}

/// A pass with no record for this construction: UE's `ue_history_lost`, which SW refuses as the unmapped entry.
fn no_history(epoch: u64) -> StampRefusal {
    ue::record_reason(epoch, dp::Refusal::History);
    StampRefusal::UnmappedEntry
}

/// The record's refusal by SW's name; the UE detail it has (`ue_snapshot_unproven` and the others) is counted.
fn refuse_reason(epoch: u64, reason: dp::Refusal) -> StampRefusal {
    ue::record_reason(epoch, reason);
    from_record(reason)
}

fn no_predecessor(epoch: u64) -> StampRefusal {
    ue::record_identity(epoch);
    StampRefusal::UnmappedEntry
}

fn unstable(epoch: u64, pairs: bool) -> StampRefusal {
    if pairs {
        count(epoch, Counter::PairUnstable);
        StampRefusal::PairChangedAtUse
    } else {
        count(epoch, Counter::StreamUnstable);
        StampRefusal::StreamChanged
    }
}

fn packet_words(header: u32) -> Result<usize, StampRefusal> {
    match header >> 30 {
        2 => Ok(1),
        0 => Err(StampRefusal::Type0),
        3 => {
            let count = (header >> 16) & 0x3fff;
            Ok(if count == 0x3fff { 1 } else { count as usize + 2 })
        }
        _ => Err(StampRefusal::GapMisaligned),
    }
}

fn read_stream(span: &Range<u64>, map_gen: u64) -> Result<Vec<u32>, StampRefusal> {
    let bytes = span.end.checked_sub(span.start).ok_or(StampRefusal::GapMisaligned)?;
    if bytes > GAP_LIMIT_BYTES { return Err(StampRefusal::Unreadable); }
    if (span.start | span.end) & 3 != 0 { return Err(StampRefusal::GapMisaligned); }
    let len = (bytes / 4) as usize;
    charge(1 + len * 2)?;
    work(Work::Allocation, 1);
    let mut words = vec![0; len];
    work(Work::Copy, len * 4);
    read_words(span.start, &mut words, map_gen)?;
    Ok(words)
}

fn compare_packet(
    packet: &[u32], address: u64, stop: u64, journal: &Journal, receipt: &mut usize,
) -> Result<Option<Packet>, StampRefusal> {
    charge(1)?;
    let Some(&emit) = journal.packets.get(*receipt) else { return Ok(None); };
    if emit.start >= stop { return Ok(None); }
    if emit.start > address || emit.end < stop { return Err(StampRefusal::SharedWriter); }
    let offset = emit.offset + ((address - emit.start) / 4) as usize;
    let expected = &journal.words[offset..offset + packet.len()];
    charge(packet.len())?;
    let changed = expected[0] ^ packet[0];
    if changed & !1 != 0 { return Err(StampRefusal::HeaderChanged); }
    if changed != 0 { return Err(StampRefusal::Predicated); }
    let indexed = (packet[0] >> 8) & 0xff == op::LOAD_CONTEXT_REG_INDEX && packet.len() == 4;
    if packet.iter().zip(expected).enumerate().any(|(i, (now, then))| {
        if i == 0 { (now ^ then) & !1 != 0 } else { !(indexed && i == 3) && now != then }
    }) {
        return Err(if indexed { StampRefusal::BlockWindow } else { StampRefusal::SharedWriter });
    }
    if emit.end == stop { *receipt += 1; }
    Ok(Some(emit))
}

fn require_primary(
    record: &Generation, primary: Option<Producer>, lease: Option<&dyn Lease>, store: Option<Store>, address: u64,
    words: usize,
) -> Result<(), StampRefusal> {
    charge(1)?;
    if let Some(store) = store && lease.is_some_and(|lease| lease.attributed(store, address, words)) {
        match primary {
            Some(primary) if primary == store.producer => return Ok(()),
            Some(_) => {
                count(record.key.epoch, Counter::Secondary);
                return Err(StampRefusal::SwSecondaryClipWrite);
            }
            None => {}
        }
    }
    Err(StampRefusal::SharedWriter)
}

struct Scan {
    effects: Vec<(u64, Effect)>,
    seen: Vec<(u64, Arc<PairBlock>)>,
    region: Arc<Region>,
    has_pairs: bool,
}

fn scan(
    record: &Arc<Generation>, span: Range<u64>, map_gen: u64, site: Site, pass: Option<&Arc<dp::Record>>,
    gate: Option<&Arc<PassGate>>, reads: &mut Vec<Range<u64>>, writes: &mut Vec<Range<u64>>,
) -> Result<Scan, StampRefusal> {
    charge(2)?;
    let pass_ref = pass.map(|pass| &**pass);
    let life = pass_ref.and_then(|pass| life_of(pass, record.key));
    let region = match (pass, life) {
        (Some(pass), Some(life)) => Some(RegionIndex::new(pass, life, site)?),
        _ => None,
    };
    let lease = construction_lease(record.key, region.as_ref(), &span);
    let primary = title_primary(pass_ref, record);
    check_span(record.key, &span, map_gen)?;
    let words = read_stream(&span, map_gen)?;
    let Some(mut journal) = record.journal.try_lock() else {
        record.busy_or_late();
        return Err(StampRefusal::SharedWriter);
    };
    check_pairs(record, &journal, pass_ref)?;
    if journal.packets.first().is_some_and(|packet| packet.start < span.start)
        || journal.packets.last().is_some_and(|packet| packet.end > span.end)
    {
        return Err(StampRefusal::SharedWriter);
    }
    let mut receipt = 0;
    let mut next_pair = 0;
    let mut parts = Parts::default();
    let mut effects = Vec::new();
    let mut seen = Vec::new();
    let mut local = pass_ref.map(|_| Latched::new());
    let mut has_pairs = false;
    let mut chained = false;
    let mut i = 0;
    reads.push(span.clone());
    while i < words.len() {
        charge(1)?;
        work(Work::Decode, 1);
        let len = packet_words(words[i])?;
        charge(len)?;
        let packet = words.get(i..i + len).ok_or(StampRefusal::GapMisaligned)?;
        let address = span.start + i as u64 * 4;
        let stop = address + len as u64 * 4;
        let emit = compare_packet(packet, address, stop, &journal, &mut receipt)?;
        let recorded = title_emit(region.as_ref(), address, packet);
        i += len;
        if chained || len == 1 { continue; }
        let Some((kind, aux)) = classify(packet[0], &packet[1..len.min(7)]) else { continue; };
        if packet[0] & 1 != 0 && matches!(kind, Kind::Set | Kind::Load | Kind::Clear | Kind::Op | Kind::Indirect) {
            return Err(StampRefusal::Predicated);
        }
        let mut head = [0; HEAD_WORDS];
        let head_len = len.min(HEAD_WORDS);
        charge(head_len)?;
        head[..head_len].copy_from_slice(&packet[..head_len]);
        let form = Form { addr: address, kind, aux, head, len: head_len, value: 0 };
        let store = emit.and_then(|emit| author(emit.store, recorded));
        let effect = match kind {
            Kind::Set => {
                require_primary(record, primary, lease.as_deref(), store, address, len)?;
                let at = (u32::from(CLIP_REGISTER) - aux) as usize + 2;
                Some(Effect::Set(packet[at], Origin::Packet(address + at as u64 * 4)))
            }
            Kind::Load => {
                has_pairs = true;
                let (block, value) = indexed_pairs(&form, &journal, &mut next_pair, record, primary, lease.as_deref(), emit, recorded, map_gen)?;
                if block.count != 0 { reads.push(block.table..block.table + u64::from(block.count) * 8); }
                parts.blocks.push(Arc::clone(&block));
                if let Some(word) = value {
                    Some(Effect::Set(word, Origin::Block(block)))
                } else {
                    seen.push((address, block));
                    None
                }
            }
            Kind::Clear | Kind::Op => {
                if kind == Kind::Op && aux > 3 { return Err(StampRefusal::ContextOp); }
                require_primary(record, primary, lease.as_deref(), store, address, len)?;
                if kind == Kind::Op && aux == 2 && site.occurrence.is_none() {
                    return Err(no_predecessor(record.key.epoch));
                }
                Some(match (kind, aux) {
                    (Kind::Op, 1) => Effect::Push,
                    (Kind::Op, 2) => Effect::Pop,
                    (Kind::Op, 3) => Effect::PushClear,
                    _ => Effect::Clear,
                })
            }
            Kind::Draw => {
                let dispatch = matches!((packet[0] >> 8) & 0xff, op::DISPATCH_DIRECT | op::DISPATCH_INDIRECT);
                if let (Some(pass), Some(life), Some(local), false) = (pass_ref, life, local.as_mut(), dispatch)
                    && let Some(reason) = latch(pass, life, site, address, parts.draws.len(), local)?
                {
                    local.apply(&Effect::Unknown(reason))?;
                    effects.push((address - 1, Effect::Unknown(reason)));
                }
                parts.draws.push(address);
                None
            }
            Kind::MemWrite => { writes.push(memory_target(&form).ok_or(StampRefusal::MemoryWrite)?); None }
            Kind::Indirect => {
                charge(1)?;
                let (target, words, chain) = jump_of(&form)?.ok_or(StampRefusal::Indirect)?;
                chained = chain;
                if words != 0 {
                    let child_site = site.child(address)?;
                    let bytes = u64::from(words) * 4;
                    let child_span = target..target.checked_add(bytes).filter(|_| target != 0 && bytes <= GAP_LIMIT_BYTES).ok_or(StampRefusal::Indirect)?;
                    let child = sealed_child(pass_ref, child_site, &child_span).ok_or(StampRefusal::SharedWriter)?;
                    if child.key.epoch != record.key.epoch || child.key.begin != target || child_span.end > child.key.end {
                        return Err(StampRefusal::SharedWriter);
                    }
                    if pass.is_some() { lifetime(pass_ref, child.key, &child_span, None)?; }
                    let child_site = child_site.bind(child.key.id)?;
                    child.seal(true)?;
                    let mut child = scan(&child, child_span, map_gen, child_site, pass, gate, reads, writes)?;
                    if child.region.sw.as_ref().and_then(|proof| proof.lease.as_deref())
                        .is_none_or(|lease| !consumption_ready(child_site, lease))
                    {
                        return Err(unstable(record.key.epoch, child.has_pairs));
                    }
                    charge(child.effects.len() + child.seen.len())?;
                    if let Some(local) = local.as_mut() {
                        for (_, effect) in &child.effects { local.apply(effect)?; }
                    }
                    effects.extend(child.effects.drain(..).map(|(_, effect)| (address, effect)));
                    seen.extend(child.seen.drain(..).map(|(_, block)| (address, block)));
                    has_pairs |= child.has_pairs;
                    parts.children.push((address, child.region));
                }
                None
            }
            Kind::RegWrite => return Err(StampRefusal::RegisterWrite),
            Kind::Unknown if (form.head[0] >> 8) & 0xff == op::CONTEXT_CONTROL => return Err(StampRefusal::Shadowing),
            Kind::Unknown => return Err(StampRefusal::UnknownOpcode),
            Kind::WaitWrite => return Err(StampRefusal::WaitWrite),
            Kind::Changed => return Err(StampRefusal::HeaderChanged),
            Kind::Branch => return Err(StampRefusal::Branch),
            Kind::Cond => return Err(StampRefusal::Conditional),
            Kind::Rewind => return Err(StampRefusal::Rewind),
        };
        if let Some(effect) = effect {
            if let Some(local) = local.as_mut() { local.apply(&effect)?; }
            effects.push((address, effect));
        }
    }
    if next_pair != journal.pairs.len() && !chained { return Err(StampRefusal::ReceiptUnfolded); }
    if receipt != journal.packets.len() { return Err(StampRefusal::SharedWriter); }
    record.check()?;
    charge(words.len() + parts.draws.len() + parts.blocks.len() + parts.children.len() + 1)?;
    work(Work::Allocation, 1);
    let next_wall_words = if site.occurrence.is_some() && lease.is_some() { parts.draws.len().div_ceil(64) } else { 0 };
    charge(next_wall_words)?;
    let next_wall_seen = (0..next_wall_words).map(|_| AtomicU64::new(0)).collect();
    let mut sums = Sums::new(span.start, span.end);
    sums.add(span.start, &words);
    let any_draws = !parts.draws.is_empty() || parts.children.iter().any(|(_, child)| child.any_draws);
    let region = Arc::new(Region {
        base: span.start, end: span.end, first: sums.first, sums: sums.sums.into(), blocks: parts.blocks.into(),
        children: parts.children.into(), draws: parts.draws.into(), draws_lost: None, any_draws,
        chunks_done: AtomicU32::new(0), through_done: AtomicU64::new(0), blocks_done: AtomicU32::new(0),
        children_done: AtomicU32::new(0),
        sw: Some(RegionProof {
            record: Arc::clone(record), lease, occurrence: site.occurrence, failed: AtomicU8::new(0), next_wall_seen,
            gate: gate.map(Arc::clone),
        }),
    });
    Ok(Scan { effects, seen, region, has_pairs })
}

/// What the words scanned so far say the clip word is. A region starts with the value of the entries before it.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Held {
    Inherited,
    Word(u32),
    Cleared,
}

struct Latched {
    state: Held,
    stack: Vec<Held>,
}

impl Latched {
    fn new() -> Self { Self { state: Held::Inherited, stack: Vec::new() } }

    fn push(&mut self) -> Result<(), StampRefusal> {
        charge(1)?;
        if self.stack.len() == STACK { return Err(StampRefusal::StackOverflow); }
        self.stack.push(self.state);
        Ok(())
    }

    /// Advance at one SET, pair load or context operation.
    fn apply(&mut self, effect: &Effect) -> Result<(), StampRefusal> {
        match effect {
            Effect::Set(word, _) => self.state = Held::Word(*word),
            Effect::Clear => self.state = Held::Cleared,
            Effect::Push => self.push()?,
            Effect::PushClear => {
                self.push()?;
                self.state = Held::Cleared;
            }
            Effect::Pop => self.state = self.stack.pop().unwrap_or(Held::Inherited),
            Effect::Unknown(_) | Effect::Lost(_) => self.state = Held::Inherited,
        }
        Ok(())
    }
}

/// SW's `0x204` fold at one draw issue. The record holds the last governing game value for this draw. A value
/// the scan can already see must agree with it. A draw with no governing value, or a failed input, gets that
/// refusal by its own name and no other draw of the entry is refused for it.
fn latch(
    pass: &dp::Record, life: usize, site: Site, address: u64, rank: usize, local: &Latched,
) -> Result<Option<StampRefusal>, StampRefusal> {
    charge(2)?;
    let accepted = pass.accepted();
    let depth = site.depth as usize;
    let mut callers = [0; PATH];
    callers[..depth].copy_from_slice(&site.callers[..depth]);
    let key = DrawKey { packet: address, sequence: accepted.submission, entry: accepted.entry,
        ordinal: u32::try_from(rank).map_err(|_| StampRefusal::Grown)?, depth: site.depth as u8, callers };
    let construction = pass.lifetimes().get(life).ok_or(StampRefusal::UnmappedEntry)?.construction;
    // A draw the record never saw issued has no occurrence to latch.
    let draw = pass.draw(accepted, construction, &key).map_err(|reason| match reason {
        dp::Refusal::Identity => no_predecessor(accepted.epoch),
        other => from_record(other),
    })?;
    Ok(match draw.clip {
        Ok(word) => match local.state {
            Held::Word(held) if held != word.value => return Err(unstable(accepted.epoch, false)),
            Held::Cleared => return Err(unstable(accepted.epoch, false)),
            _ => None,
        },
        Err(reason) => {
            let named = from_record(reason);
            (!(local.state == Held::Cleared && named == StampRefusal::Default)).then_some(named)
        }
    })
}

fn indexed_pairs(
    form: &Form, journal: &Journal, next_pair: &mut usize, record: &Generation, primary: Option<Producer>,
    lease: Option<&dyn Lease>, emit: Option<Packet>, recorded: Option<Store>, map_gen: u64,
) -> Result<(Arc<PairBlock>, Option<u32>), StampRefusal> {
    charge(2)?;
    if form.len < 4 { return Err(StampRefusal::BlockHeader); }
    if journal.pairs.get(*next_pair).is_some_and(|pair| pair.hook.block < form.addr) {
        return Err(StampRefusal::ReceiptUnfolded);
    }
    let first = *next_pair;
    while journal.pairs.get(*next_pair).is_some_and(|pair| pair.hook.block == form.addr) {
        charge(1)?;
        *next_pair += 1;
    }
    let receipts = &journal.pairs[first..*next_pair];
    let head = [form.head[0], form.head[1], form.head[2], form.head[3]];
    let table = u64::from(head[1]) | u64::from(head[2]) << 32;
    let count = head[3];
    if count > 4096 { return Err(StampRefusal::BlockCount); }
    charge(usize::try_from(count).unwrap() * 6 * RETRIES + 1)?;
    let mut pairs = Vec::new();
    let window = receipts.first().map(|pair| pair.hook.data_begin..pair.hook.data_end)
        .or_else(|| lease.and_then(|lease| lease.pair_window(form.addr, table, count)));
    let block = indirect::read_block_in(form.addr, head, record.key.begin..record.key.end, window.clone(), &mut pairs)?;
    if block.read_at() != map_gen { return Err(StampRefusal::Mapping); }
    let mut last = None;
    let mut matched = 0;
    for (index, &(register, value)) in pairs.iter().enumerate() {
        charge(1)?;
        if register != CLIP_REGISTER { continue; }
        let receipt = receipts.get(matched).ok_or(StampRefusal::PairUnreceipted)?;
        let hook = receipt.hook;
        match hook.pair.cmp(&(index as u32)) {
            std::cmp::Ordering::Less => return Err(StampRefusal::ReceiptUnfolded),
            std::cmp::Ordering::Greater => return Err(StampRefusal::PairUnreceipted),
            std::cmp::Ordering::Equal => {}
        }
        if hook.pairs != table || window.as_ref() != Some(&(hook.data_begin..hook.data_end)) {
            return Err(StampRefusal::BlockWindow);
        }
        charge(8)?;
        let data = checked::<32>(hook.data_cb, map_gen).ok_or(StampRefusal::BlockWindow)?;
        if (qword(&data, 0), qword(&data, 8)) != (hook.data_begin, hook.data_end) || table < qword(&data, 24) {
            return Err(StampRefusal::BlockWindow);
        }
        if hook.word != value { return Err(StampRefusal::CachedWordDiffers); }
        require_primary(record, primary, lease, Some(receipt.store), table + index as u64 * 8, 2)?;
        matched += 1;
        last = Some(value);
    }
    if matched != receipts.len() { return Err(StampRefusal::ReceiptUnfolded); }
    let original = emit.map(|emit| journal.words[emit.offset + ((form.addr - emit.start) / 4) as usize + 3]);
    if original.is_some_and(|original| count != original) {
        charge(1)?;
        let last_clip_store = receipts.last().filter(|receipt| receipt.count == count).map(|receipt| receipt.store);
        if !lease.is_some_and(|lease| lease.count_commit(form.addr + 12, count, last_clip_store))
        {
            return Err(StampRefusal::SharedWriter);
        }
    }
    if last.is_some() { require_primary(record, primary, lease, emit.and_then(|emit| author(emit.store, recorded)), form.addr, 4)?; }
    if window.is_none() || lease.is_none() { return Err(unstable(record.key.epoch, true)); }
    Ok((Arc::new(block), last))
}

#[cfg(test)]
pub(in crate::gpu::native_pass) mod fixture {
    use super::*;

    thread_local! {
        static VERSION: RefCell<Option<Arc<AtomicU64>>> = const { RefCell::new(None) };
        static INVOCATION: Cell<u64> = const { Cell::new(0) };
        pub(in crate::gpu::native_pass::clip::stamp) static PRODUCER: Cell<u64> = const { Cell::new(1) };
        pub(in crate::gpu::native_pass::clip::stamp) static CONSUME: Cell<bool> = const { Cell::new(true) };
        pub(super) static OCCURRENCE: Cell<bool> = const { Cell::new(false) };
        /// The submission the record tests' occurrence seam names (the sequence the record was accepted under).
        pub(in crate::gpu::native_pass::clip::stamp) static SUBMISSION: Cell<u64> = const { Cell::new(1) };
        static PENDING: RefCell<Option<PendingHook>> = const { RefCell::new(None) };
    }

    pub(in crate::gpu::native_pass) fn with<R>(f: impl FnOnce(&AtomicU64) -> R) -> R {
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                VERSION.take();
                PRODUCER.set(1);
                CONSUME.set(true);
                PENDING.take();
            }
        }
        let version = Arc::new(AtomicU64::new(0));
        VERSION.replace(Some(Arc::clone(&version)));
        let _reset = Reset;
        f(&version)
    }

    pub(in crate::gpu::native_pass::clip::stamp) fn active() -> bool { VERSION.with_borrow(Option::is_some) }

    /// Supplies UE's witnessed occurrence without the other stand-ins, for the record tests.
    pub(super) fn occurrence(on: bool) { OCCURRENCE.set(on); }

    pub(super) fn install(pending: PendingHook) -> Result<(), PendingHook> {
        PENDING.with_borrow_mut(|slot| {
            if slot.is_some() { return Err(pending); }
            *slot = Some(pending);
            Ok(())
        })
    }

    pub(in crate::gpu::native_pass::clip::stamp) fn finish_hook() {
        if let Some(pending) = PENDING.take() {
            let store = pending.store.expect("fixture's title invocation");
            complete_hook(pending, store);
        }
    }

    pub(super) fn emit() -> Option<Store> {
        if !active() { return None; }
        let invocation = INVOCATION.get() + 1;
        INVOCATION.set(invocation);
        Some(Store { producer: Producer(PRODUCER.get()), invocation })
    }

    pub(super) struct Witness {
        version: Arc<AtomicU64>,
        observed: u64,
    }

    pub(super) fn lease() -> Option<Witness> {
        VERSION.with_borrow(|version| {
            let version = version.as_ref()?.clone();
            let observed = version.load(Acquire);
            Some(Witness { version, observed })
        })
    }

    impl Lease for Witness {
        fn attributed(&self, _store: Store, _address: u64, _words: usize) -> bool {
            self.observed == 0 && self.validate().is_ok()
        }

        fn count_commit(&self, _address: u64, _count: u32, last_clip_store: Option<Store>) -> bool {
            last_clip_store.is_some() && self.observed == 0 && self.validate().is_ok()
        }

        fn pair_window(&self, _packet: u64, table: u64, count: u32) -> Option<Range<u64>> {
            Some(table..table + u64::from(count) * 8)
        }

        fn ready(&self, _site: Site) -> bool { false }

        fn validate(&self) -> Result<(), StampRefusal> {
            let now = self.version.load(Acquire);
            if now == self.observed { Ok(()) }
            else if now & (1 << 63) != 0 { Err(StampRefusal::PairChangedAtUse) }
            else { Err(StampRefusal::StreamChanged) }
        }
    }
}
