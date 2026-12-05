//! SW only credits a store when the title and the execution can both vouch for it.

use super::*;
use super::reach::{DrawKey, PATH};
use crate::gpu::native_pass::packet::depth_pass as dp;
use std::fmt::Write as _;
use std::sync::atomic::{AtomicPtr, AtomicUsize};

#[cfg(test)]
mod rec_tests;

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
    Sealed, ChildSealed, BusyOrLate, Secondary, Replaced, StreamUnstable, PairUnstable, SubmitBudget,
}

const NAMES: [&str; 8] = [
    "sw_sealed", "sw_child_sealed", "sw_writer_busy_or_late", "sw_secondary_clip_write",
    "sw_generation_replaced", "sw_stream_unstable", "sw_pair_unstable", "sw_submit_budget",
];
static COUNTS: [AtomicU64; NAMES.len()] = [const { AtomicU64::new(0) }; NAMES.len()];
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
    for counter in COUNTS.iter().chain(&NEXT_WALL) { counter.store(0, Relaxed); }
    UNKNOWN_EPOCH.store(0, Release);
    if PASS_COUNT.swap(0, Relaxed) != 0 { *PASS_LIST.lock() = Vec::new(); }
}

// A busy apply cannot wait to acquire the fold that it needs to invalidate.
static UNKNOWN_EPOCH: AtomicU64 = AtomicU64::new(0);

pub(super) fn unknown_writes(epoch: u64) {
    if live(epoch) { UNKNOWN_EPOCH.fetch_max(epoch, Release); }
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
                    refuse(0, StampRefusal::Unapplied)
                } else {
                    bump(ENTRIES, 1);
                    // Conservatively reserve UE's fixed-size base and identity probes.
                    if let Err(reason) = charge(PROBES + 4) {
                        suffix = Some(reason);
                        break;
                    }
                    let result = INPUT.with(|input| {
                        let previous = input.replace(Some(AcceptedInput { queue, ordinal }));
                        let result = prepare_entry(table, base, words, &mut scratch);
                        input.set(previous);
                        result
                    });
                    if result.outcome.is_err() { bump(ENTRIES_REFUSED, 1); }
                    result
                };
                if matches!(result.outcome, Err(StampRefusal::UnmappedEntry)) {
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
    if !ordered_predecessors(&fold, &prepared.entries) {
        let reason = no_predecessor(epoch);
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
    ue::submit::apply(&prepared.ue, epoch, sequence, sw_ok, walks);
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

/// SW `title_primary`: the producer the game evidence authorizes to write clip state, read from the lifetime
/// the record holds for this construction. The constructor has no record yet, so it is resolved at the fold.
fn title_primary(pass: Option<&dp::Record>, key: Construction) -> Option<Producer> {
    #[cfg(test)]
    if fixture::active() { return Some(Producer(1)); }
    let record = pass?;
    let life = record.lifetimes().get(life_of(record, key)?)?;
    (life.producer_history.is_ok() && life.construction.producer != 0).then_some(Producer(life.construction.producer))
}

/// The emit path has no record at the time of the copy: the author of a packet is read from the record at
/// the fold (`title_emit`). Only the test fixture attributes at emit.
fn emit_store(_key: Construction) -> Option<Store> {
    #[cfg(test)]
    if let Some(store) = fixture::emit() { return Some(store); }
    None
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

#[derive(Clone, Copy)]
struct Pair {
    hook: HookReceipt,
    store: Store,
    count: u32,
}

/// A hook seen at the setter, before the pair and count stores. The record proves its completion at the fold.
#[derive(Clone, Copy)]
struct Capture {
    encoder: u64,
    hook: HookReceipt,
}

#[derive(Default)]
struct Journal {
    packets: Vec<Packet>,
    words: Vec<u32>,
    pairs: Vec<Pair>,
    captures: Vec<Capture>,
}

pub(super) struct Generation {
    pub(super) key: Construction,
    phase: AtomicU32,
    failure: AtomicU32,
    journal: Mutex<Journal>,
}

impl Generation {
    pub(super) fn new(key: Construction) -> Self {
        work(Work::Allocation, 1);
        Self { key, phase: AtomicU32::new(0),
            failure: AtomicU32::new(0), journal: Mutex::new(Journal::default()) }
    }

    pub(super) fn retire(&self) {
        if self.phase.fetch_or(RETIRED, AcqRel) & RETIRED == 0 {
            count(self.key.epoch, Counter::Replaced);
        }
    }

    fn fail(&self, reason: StampRefusal) {
        let _ = self.failure.compare_exchange(0, reason as u32 + 1, Release, Relaxed);
    }

    fn busy_or_late(&self) {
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
        // prepare_entry owns the primary submission claim. This seal can already
        // exist on its mapping retry or when a child runs twice in one submission.
        if state == SEALED { return self.check(); }
        if state != 0 || self.phase.compare_exchange(0, SEALED, AcqRel, Acquire).is_err() {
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
    let Some(locked) = slot.sw.try_lock() else {
        unknown_writes(epoch);
        return Err(StampRefusal::WritesUnknown);
    };
    locked.as_ref().filter(|record| record.key.epoch == epoch).cloned().ok_or(StampRefusal::Grown)
}

impl Emit {
    pub(super) fn begin(slot: &Slot, epoch: u64, cb: u64) -> Option<Self> {
        let generation = record(slot, epoch).ok()?;
        if generation.key.cb != cb || generation.key.id != slot.generation.load(Acquire) { return None; }
        let pin = Pin::from_record(generation)?;
        let store = emit_store(pin.0.key);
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
}

impl Pin {
    fn from_record(generation: Arc<Generation>) -> Option<Self> {
        Generation::pin(generation).ok()
    }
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
    hook: HookReceipt,
    map_gen: u64,
    store: Option<Store>,
}

pub(super) fn await_hook_completion(emit: Emit, site: u64, encoder: u64, captured: [u64; 6], map_gen: u64) {
    let [block, pairs, packed, data_cb, data_begin, data_end] = captured;
    #[cfg(test)]
    let store = fixture::emit();
    #[cfg(not(test))]
    let store = None;
    let pending = PendingHook {
        emit, encoder, map_gen,
        hook: HookReceipt { block, pairs, pair: packed as u32, word: (packed >> 32) as u32,
            data_cb, data_begin, data_end, used: false },
        store,
    };
    if let Err(pending) = install_completion(site, pending) {
        note_shared_writer(None);
        pending.emit.fail(StampRefusal::SharedWriter);
    }
}

/// SW `install_completion`. The setter's completion callback cannot exist before the record, so the capture is
/// kept and the pair and count stores are proven from the record's setter receipt at the fold (`settle_captures`).
/// Takes ownership of the pin only if the capture can be kept.
fn install_completion(_site: u64, pending: PendingHook) -> Result<(), PendingHook> {
    #[cfg(test)]
    if fixture::active() { return fixture::install(pending); }
    let generation = Arc::clone(&pending.emit.pin.0);
    let Some(mut journal) = generation.journal.try_lock() else { return Err(pending); };
    if journal.captures.len() + journal.pairs.len() >= HOOKS {
        drop(journal);
        generation.fail(StampRefusal::ReceiptOverflow);
        return Ok(());
    }
    if journal.captures.capacity() == journal.captures.len() { work(Work::Allocation, 1); }
    journal.captures.push(Capture { encoder: pending.encoder, hook: pending.hook });
    Ok(())
}

/// SW `title_hook`: the author of the committed pair and final count, from the setter receipt the record holds
/// for this capture. Missing author or completion is `clip_stamp_shared_writer`.
fn title_hook(pass: Option<&dp::Record>, key: Construction, capture: &Capture) -> Result<Store, StampRefusal> {
    let record = pass.ok_or(StampRefusal::SharedWriter)?;
    let life = life_of(record, key).ok_or(StampRefusal::SharedWriter)?;
    let hook = &capture.hook;
    let mut found = None;
    for block in record.blocks() {
        if block.command.buffer != life || block.command.packet != hook.block { continue; }
        for setter in &block.setters {
            if setter.index == hook.pair && found.replace(setter).is_some() { return Err(StampRefusal::SharedWriter); }
        }
    }
    let setter = found.ok_or(StampRefusal::SharedWriter)?;
    let pair_address = hook.pairs.checked_add(u64::from(hook.pair) * 8);
    if setter.encoder != capture.encoder || setter.encoder_cb != key.cb || setter.construction.object != key.cb
        || setter.construction.stamp_generation != key.id || setter.invocation == 0 || setter.site == 0
        || Some(setter.pair_address) != pair_address || Some(setter.committed_count) != hook.pair.checked_add(1)
        || setter.committed_pair[0] != u32::from(CLIP_REGISTER)
        || setter.encoder.checked_add(0xfc) != Some(setter.cached_address)
    {
        return Err(StampRefusal::SharedWriter);
    }
    if setter.cached_word != hook.word { return Err(StampRefusal::CachedWordDiffers); }
    Ok(Store { producer: Producer(setter.producer), invocation: setter.invocation })
}

/// Turn the captures a hook left into completed pair receipts. Each one needs the record's matching setter.
fn settle_captures(
    generation: &Generation, journal: &mut Journal, pass: Option<&dp::Record>,
) -> Result<(), StampRefusal> {
    if journal.captures.is_empty() { return Ok(()); }
    let captures = std::mem::take(&mut journal.captures);
    charge(captures.len() * 4)?;
    for capture in captures {
        let store = match title_hook(pass, generation.key, &capture) {
            Ok(store) => store,
            Err(reason) => {
                generation.fail(reason);
                return Err(reason);
            }
        };
        let hook = capture.hook;
        let Some(count) = hook.pair.checked_add(1) else {
            generation.fail(StampRefusal::HookCapture);
            return Err(StampRefusal::HookCapture);
        };
        let id = (hook.block, hook.pair);
        let at = journal.pairs.partition_point(|pair| (pair.hook.block, pair.hook.pair) < id);
        if journal.pairs.get(at).is_some_and(|pair| (pair.hook.block, pair.hook.pair) == id) {
            generation.fail(StampRefusal::PairUnreceipted);
            return Err(StampRefusal::PairUnreceipted);
        }
        if journal.pairs.len() == HOOKS {
            generation.fail(StampRefusal::ReceiptOverflow);
            return Err(StampRefusal::ReceiptOverflow);
        }
        journal.pairs.insert(at, Pair { hook, store, count });
    }
    Ok(())
}

#[allow(dead_code)]
fn complete_hook(pending: PendingHook, store: Store) {
    let PendingHook { emit, encoder, hook, map_gen, store: expected } = pending;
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
    journal.pairs.insert(at, Pair { hook, store, count });
}

/// The exact accepted occurrence and its witnessed predecessor, supplied by UE.
#[derive(Clone, Copy)]
struct Occurrence {
    id: OccurrenceId,
    predecessor: Option<OccurrenceId>,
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
}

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

/// UE must supply this occurrence in game order before SW can publish carried state.
fn accepted_occurrence(_input: AcceptedInput, _key: Construction, _span: &Range<u64>) -> Option<Occurrence> {
    #[cfg(test)]
    if fixture::active() {
        return Some(Occurrence { id: OccurrenceId { submission: 1, entry: _input.ordinal as u32 }, predecessor: None });
    }
    // A test seam for the record checks until UE supplies the witnessed occurrence in game order.
    #[cfg(test)]
    if fixture::OCCURRENCE.get() {
        let entry = _input.ordinal as u32;
        let submission = fixture::SUBMISSION.get();
        return Some(Occurrence { id: OccurrenceId { submission, entry },
            predecessor: entry.checked_sub(1).map(|entry| OccurrenceId { submission, entry }) });
    }
    None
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

    pub(super) fn check(&self) -> Result<(), StampRefusal> {
        self.record.check()?;
        // A withdrawn pass refuses every use, whatever it already folded.
        if let Some(gate) = &self.gate { gate.check(false)?; }
        if let Some(reason) = StampRefusal::from_code(u32::from(self.failed.load(Acquire))) {
            return Err(reason);
        }
        let result = self.lease.as_deref().map_or(Err(StampRefusal::StreamChanged), Lease::validate);
        if let Err(reason) = result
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

fn check_region(region: &Region) -> Result<(), StampRefusal> {
    if let Some(proof) = &region.sw { proof.check()?; }
    for (_, child) in &region.children { check_region(child)?; }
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

fn ordered_predecessors(fold: &Fold, entries: &[EntryResult]) -> bool {
    let mut previous = fold.tail.as_ref().and_then(|tail| tail.region.sw.as_ref())
        .and_then(|proof| proof.occurrence).map(|occurrence| occurrence.id);
    for entry in entries {
        let Ok(done) = &entry.outcome else { previous = None; continue; };
        let Some(occurrence) = done.region.sw.as_ref().and_then(|proof| proof.occurrence) else { return false; };
        if previous != occurrence.predecessor { return false; }
        previous = Some(occurrence.id);
    }
    true
}

/// PW and FX call this at each decision. All participating leases must also
/// cover consumption itself before `consumption_ready` can be wired to pass.
pub(super) fn check_walk(walk: &WalkStamp) -> Result<(), StampRefusal> {
    let Some(stream) = &walk.stream else { return Ok(()); };
    if stream.region.sw.is_none() { return Ok(()); } // Preexisting observer fixtures only.
    if EPOCH.load(Acquire) == 0 { return Err(StampRefusal::Unapplied); }
    let oldest = walk.oldest.unwrap_or(stream.ordinal);
    let mut at = stream.as_ref();
    loop {
        check_region(&at.region)?;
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
    let occurrence = INPUT.get().and_then(|input| accepted_occurrence(input, key, &span));
    let site = Site::root(occurrence, key.id);
    let (pass, gate) = match find_pass(key) {
        Found::Record(record, gate) => (Some(record), Some(gate)),
        Found::Absent => (None, None),
        Found::Busy => return Err(StampRefusal::WritesUnknown),
        Found::Ambiguous => return Err(no_predecessor(epoch)),
        Found::Refused(reason) => return Err(reason),
    };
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
    let primary = title_primary(pass_ref, record.key);
    check_span(record.key, &span, map_gen)?;
    let words = read_stream(&span, map_gen)?;
    let Some(mut journal) = record.journal.try_lock() else {
        record.busy_or_late();
        return Err(StampRefusal::SharedWriter);
    };
    settle_captures(record, &mut journal, pass_ref)?;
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
        let store = emit.and_then(|emit| emit.store.or(recorded));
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
    if last.is_some() { require_primary(record, primary, lease, emit.and_then(|emit| emit.store.or(recorded)), form.addr, 4)?; }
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
