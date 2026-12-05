//! SW only credits a store when the title and the execution can both vouch for it.

use super::*;
use std::fmt::Write as _;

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
}

// A busy apply cannot wait to acquire the fold that it needs to invalidate.
static UNKNOWN_EPOCH: AtomicU64 = AtomicU64::new(0);

pub(super) fn unknown_writes(epoch: u64) {
    if live(epoch) { UNKNOWN_EPOCH.fetch_max(epoch, Release); }
}

pub(super) fn writes_unknown(epoch: u64) -> bool {
    epoch != 0 && UNKNOWN_EPOCH.load(Acquire) >= epoch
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
        facts: None, early_done: AtomicBool::new(false), inside_done: AtomicU32::new(0),
    }
}

fn publish_errors(
    epoch: u64, prepared: &Prepared, batch: &crate::gpu::native_pass::packet::Batch, reason: StampRefusal,
) {
    if prepared.compute || !live(epoch) { return; }
    batch.for_each_walk(|ordinal, span, cell| {
        if !live(epoch) { return; }
        let reason = prepared.entries.get(ordinal as usize)
            .and_then(|entry| entry.outcome.as_ref().err()).copied().unwrap_or(reason);
        let _ = cell.publish(ordinal, refusal_walk(span, reason), &mut || true);
    });
}

pub(super) fn apply_bounded(
    sequence: u64, prepared: &Prepared, batch: &crate::gpu::native_pass::packet::Batch,
    mut budget: Budget, suffix: Option<StampRefusal>,
) {
    let epoch = prepared.epoch;
    if !live(epoch) { return; }
    let start = flightrec::now();
    let mut fold = match try_ordered_fold(epoch) {
        Ok(fold) => fold,
        Err(reason) => {
            publish_errors(epoch, prepared, batch, reason);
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
        publish_errors(epoch, prepared, batch, StampRefusal::SwSubmitBudget);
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
        publish_errors(epoch, prepared, batch, reason);
        return;
    }
    let resolved = fold_entries(&mut fold, sequence, prepared);
    drop(fold);
    if !live(epoch) { return; }
    let facts = match reach::try_pin() {
        Ok(facts) => facts,
        Err(reason) => {
            publish_errors(epoch, prepared, batch, reason);
            return;
        }
    };
    bump(APPLIED, 1);
    bump(APPLY_TICKS, flightrec::now().saturating_sub(start));
    batch.for_each_walk(|ordinal, span, cell| {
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
            let stamp = walk_stamp(resolved, &span, facts.clone());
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

// The constructor and current HLE paths have no title authority or committed-store witness.
fn title_primary(_construction: Construction) -> Option<Producer> {
    #[cfg(test)]
    if fixture::active() { return Some(Producer(1)); }
    None
}

fn title_emit(_construction: Construction) -> Option<Store> {
    #[cfg(test)]
    if let Some(store) = fixture::emit() { return Some(store); }
    None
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

#[derive(Default)]
struct Journal {
    packets: Vec<Packet>,
    words: Vec<u32>,
    pairs: Vec<Pair>,
}

pub(super) struct Generation {
    pub(super) key: Construction,
    primary: Option<Producer>,
    phase: AtomicU32,
    failure: AtomicU32,
    journal: Mutex<Journal>,
}

impl Generation {
    pub(super) fn new(key: Construction) -> Self {
        work(Work::Allocation, 1);
        Self { key, primary: title_primary(key), phase: AtomicU32::new(0),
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
        let store = title_emit(pin.0.key);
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

/// UE receives both publication and invalidation. Until wired, it can prove no predecessor.
pub(super) fn publish_lifecycle(_epoch: u64, _cb: u64, _generation: u64, _interval: Range<u64>) {}

struct PendingHook {
    emit: Emit,
    encoder: u64,
    hook: HookReceipt,
    map_gen: u64,
    store: Option<Store>,
}

pub(super) fn await_hook_completion(emit: Emit, site: u64, encoder: u64, captured: [u64; 6], map_gen: u64) {
    let [block, pairs, packed, data_cb, data_begin, data_end] = captured;
    let store = title_hook(emit.pin.0.key, site, encoder);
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

/// Takes ownership of the pin only if the same title invocation will deliver its post-count callback.
fn install_completion(_site: u64, pending: PendingHook) -> Result<(), PendingHook> {
    #[cfg(test)]
    if fixture::active() { return fixture::install(pending); }
    Err(pending)
}

fn title_hook(_key: Construction, _site: u64, _encoder: u64) -> Option<Store> {
    #[cfg(test)]
    if let Some(store) = fixture::emit() { return Some(store); }
    None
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
    None
}

/// The child binding is per executed edge and must identify a unique construction with this extent.
fn sealed_child(_site: Site, _span: &Range<u64>) -> Option<Arc<Generation>> {
    #[cfg(test)]
    if fixture::active() {
        return record(TABLE.get()?.by_base(_span.start).ok()?, EPOCH.load(Acquire)).ok();
    }
    None
}

/// A lease covers all writers. A comparison or an observer-only image cannot implement it.
#[allow(dead_code)]
trait Lease: Send + Sync {
    fn attributed(&self, store: Store, address: u64, words: usize) -> bool;
    fn count_commit(&self, address: u64, count: u32, last_clip_store: Option<Store>) -> bool;
    fn pair_window(&self, packet: u64, table: u64, count: u32) -> Option<Range<u64>>;
    fn validate(&self) -> Result<(), StampRefusal>;
}

// These are joint execution-source/PW/FX hooks. A lease must be retained through use,
// including the root, all executed children and the predecessor of inherited or saved values.
fn construction_lease(_key: Construction, _site: Site, _span: &Range<u64>) -> Option<Box<dyn Lease>> {
    #[cfg(test)]
    if let Some(lease) = fixture::lease() { return Some(Box::new(lease)); }
    None
}

fn consumption_ready(_site: Site, _lease: &dyn Lease) -> bool {
    #[cfg(test)]
    if fixture::active() { return fixture::CONSUME.get(); }
    false
}

/// Retains the construction and the lease instead of consulting recycled slots.
pub(super) struct RegionProof {
    record: Arc<Generation>,
    lease: Option<Box<dyn Lease>>,
    occurrence: Option<Occurrence>,
    failed: AtomicU8,
    next_wall_seen: Box<[AtomicU64]>,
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

    pub(super) fn check(&self) -> Result<(), StampRefusal> {
        self.record.check()?;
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
    let mut reads = Vec::new();
    let mut writes = Vec::new();
    let local = scan(&record, span.clone(), map_gen, site, &mut reads, &mut writes)?;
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
    record: &Generation, lease: Option<&dyn Lease>, store: Option<Store>, address: u64, words: usize,
) -> Result<(), StampRefusal> {
    charge(1)?;
    if let Some(store) = store && lease.is_some_and(|lease| lease.attributed(store, address, words)) {
        match record.primary {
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
    record: &Arc<Generation>, span: Range<u64>, map_gen: u64, site: Site,
    reads: &mut Vec<Range<u64>>, writes: &mut Vec<Range<u64>>,
) -> Result<Scan, StampRefusal> {
    charge(2)?;
    let lease = construction_lease(record.key, site, &span);
    check_span(record.key, &span, map_gen)?;
    let words = read_stream(&span, map_gen)?;
    let Some(journal) = record.journal.try_lock() else {
        record.busy_or_late();
        return Err(StampRefusal::SharedWriter);
    };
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
        let store = emit.and_then(|emit| emit.store);
        let effect = match kind {
            Kind::Set => {
                require_primary(record, lease.as_deref(), store, address, len)?;
                let at = (u32::from(CLIP_REGISTER) - aux) as usize + 2;
                Some(Effect::Set(packet[at], Origin::Packet(address + at as u64 * 4)))
            }
            Kind::Load => {
                has_pairs = true;
                let (block, value) = indexed_pairs(&form, &journal, &mut next_pair, record, lease.as_deref(), emit, map_gen)?;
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
                require_primary(record, lease.as_deref(), store, address, len)?;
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
            Kind::Draw => { parts.draws.push(address); None }
            Kind::MemWrite => { writes.push(memory_target(&form).ok_or(StampRefusal::MemoryWrite)?); None }
            Kind::Indirect => {
                charge(1)?;
                let (target, words, chain) = jump_of(&form)?.ok_or(StampRefusal::Indirect)?;
                chained = chain;
                if words != 0 {
                    let child_site = site.child(address)?;
                    let bytes = u64::from(words) * 4;
                    let child_span = target..target.checked_add(bytes).filter(|_| target != 0 && bytes <= GAP_LIMIT_BYTES).ok_or(StampRefusal::Indirect)?;
                    let child = sealed_child(child_site, &child_span).ok_or(StampRefusal::SharedWriter)?;
                    if child.key.epoch != record.key.epoch || child.key.begin != target || child_span.end > child.key.end {
                        return Err(StampRefusal::SharedWriter);
                    }
                    let child_site = child_site.bind(child.key.id)?;
                    child.seal(true)?;
                    let mut child = scan(&child, child_span, map_gen, child_site, reads, writes)?;
                    if child.region.sw.as_ref().and_then(|proof| proof.lease.as_deref())
                        .is_none_or(|lease| !consumption_ready(child_site, lease))
                    {
                        return Err(unstable(record.key.epoch, child.has_pairs));
                    }
                    charge(child.effects.len() + child.seen.len())?;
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
        if let Some(effect) = effect { effects.push((address, effect)); }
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
        }),
    });
    Ok(Scan { effects, seen, region, has_pairs })
}

fn indexed_pairs(
    form: &Form, journal: &Journal, next_pair: &mut usize, record: &Generation,
    lease: Option<&dyn Lease>, emit: Option<Packet>, map_gen: u64,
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
        require_primary(record, lease, Some(receipt.store), table + index as u64 * 8, 2)?;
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
    if last.is_some() { require_primary(record, lease, emit.and_then(|emit| emit.store), form.addr, 4)?; }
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

        fn validate(&self) -> Result<(), StampRefusal> {
            let now = self.version.load(Acquire);
            if now == self.observed { Ok(()) }
            else if now & (1 << 63) != 0 { Err(StampRefusal::PairChangedAtUse) }
            else { Err(StampRefusal::StreamChanged) }
        }
    }
}
