//! 7B's getter for C2-W's `LifeSource`: what the title side knows of a command buffer, from the construction's own
//! state and from game words, with no record. The record of a pass exists only at the command processor's bind,
//! after the submit-time fold, so nothing here reads the fold's outcome (which refuses every entry that has no
//! record). The getter reads the construction's phase (SEALED, RETIRED, CONFLICT), its sticky failure, the slot's
//! failure, READY and LOST, and the first use. Every unproven fact refuses by name; nothing waits.
//!
//! * First use (`Claim`, `FirstUse`): `prepare_entry` keeps the construction it found (the Arc, never a lookup by
//!   base, so a reconstruct between prepare and apply cannot move it), for the CAS winner and the loser alike.
//!   `apply_walks` sets the construction's one-time `first` in queue order. The sequence is identity only: it is
//!   compared, never ordered, and no edge is derived from it. Entries that hold no claim of their own (compute
//!   entries, a graphics entry that starts mid-construction) set `first` with `won = false`.
//! * `sole`: exactly one live construction over the words of a span. Every page the span touches is walked, with
//!   `patch_header`'s rule for the page index. A busy slot refuses `writes_unknown` and is never skipped.
//! * `seal_children`: with no record the fold cannot seal an indirect buffer by its edge, so the root's own words
//!   give each child (target, dwords). The child is found with `sole`, sealed, and only then are its words read.

use super::*;
use crate::gpu::native_pass::direct::span::consumed::Storage;

/// The first accepted entry of the queue that ran the words of a construction (`apply_walks`, under the queue's
/// lock), whether or not it won the submission claim.
#[allow(dead_code)] // `step` and `tail` are for the bind recheck.
pub(super) struct FirstUse {
    pub(super) submission: u64,
    pub(super) entry: u32,
    pub(super) queue: u32,
    pub(super) span: Range<u64>,
    /// The entry held the construction's submission claim (`Slot::submitted`).
    pub(super) won: bool,
    /// The game's receipt of the entry, kept only.
    pub(super) step: Option<ue::serial::Step>,
    /// The queue's tail before this submission, kept only.
    pub(super) tail: ue::serial::Tail,
    pub(super) map_gen: u64,
}

/// The one-time first use of a construction, published by a compare-and-swap of a pointer: no thread ever waits for
/// another to finish setting it (a `OnceLock` blocks a second setter while the first is inside it). The first value
/// published stays for the life of the construction; a loser drops its own.
pub(super) struct FirstCell(AtomicPtr<FirstUse>);

impl FirstCell {
    pub(super) const fn new() -> Self { Self(AtomicPtr::new(std::ptr::null_mut())) }

    pub(super) fn get(&self) -> Option<&FirstUse> {
        // SAFETY: the pointer is null or a leaked `Box` that is freed only by `drop` (`&mut self`), so it outlives
        // every shared borrow of the cell, and nothing writes through it after the publication.
        unsafe { self.0.load(Acquire).as_ref() }
    }

    /// Whether this value is the one that was published.
    pub(super) fn set(&self, value: FirstUse) -> bool {
        let raw = Box::into_raw(Box::new(value));
        match self.0.compare_exchange(std::ptr::null_mut(), raw, AcqRel, Acquire) {
            Ok(_) => true,
            Err(_) => {
                // SAFETY: `raw` came from `Box::into_raw` just above and was never shared.
                drop(unsafe { Box::from_raw(raw) });
                false
            }
        }
    }
}

impl Drop for FirstCell {
    fn drop(&mut self) {
        let raw = *self.0.get_mut();
        // SAFETY: a non-null pointer is a leaked `Box` set once, and this is the last reference to the cell.
        if !raw.is_null() { drop(unsafe { Box::from_raw(raw) }); }
    }
}

/// What `prepare` found for one entry: the construction itself, not a name to look up again at apply.
pub(in crate::gpu::native_pass::clip::stamp) struct Claim {
    generation: Arc<Generation>,
    /// The other live constructions the entry ran words of (a crowded span): each is a use that did not win.
    others: Vec<Arc<Generation>>,
    /// The children the root's fold sealed (`seal_children`), each with the span of its own words: the root's entry
    /// ran them through its indirect buffers, so each is a use that did not win, and no later direct submission of
    /// one is its first use.
    kids: Vec<(Arc<Generation>, Range<u64>)>,
    span: Range<u64>,
    won: bool,
    step: Option<ue::serial::Step>,
}

/// The claim of the construction `generation` of `slot`, as prepare loaded it before the submission CAS. A busy slot
/// poisons the epoch (`record`); a slot reset in between (another id) gives none, so the old claim never lands on
/// the new generation.
pub(in crate::gpu::native_pass::clip::stamp) fn claim(
    slot: &Slot, epoch: u64, generation: u64, span: Range<u64>, won: bool,
) -> Option<Claim> {
    let held = record(slot, epoch).ok()?;
    if held.key.id != generation || slot.generation.load(Acquire) != generation { return None; }
    let step = INPUT.get().and_then(|input| ue::serial::step(input.ordinal).ok());
    Some(Claim { generation: held, others: Vec::new(), kids: Vec::new(), span, won, step })
}

/// The claim of an entry that is no submission claim of any construction (a compute entry, or a graphics entry whose
/// base is no construction's base): the one live construction over its words, with `won = false`. Over a crowded
/// span (`shared_writer`) every live construction it intersects gets the same unwon use, so a later entry that
/// starts one of them is no first use. A span that cannot be walked, or a slot that cannot be read without waiting,
/// poisons the epoch's writes instead. None when there is no construction at all.
pub(in crate::gpu::native_pass::clip::stamp) fn lose_entry(epoch: u64, base: u64, words: u32) -> Option<Claim> {
    let end = base.checked_add(u64::from(words) * 4).filter(|&end| words != 0 && end > base)?;
    let span = base..end;
    match sole(epoch, &span) {
        Ok((_, held)) => Some(Claim { generation: held, others: Vec::new(), kids: Vec::new(), span, won: false, step: None }),
        Err(StampRefusal::SharedWriter) => crowd(epoch, span),
        // No construction of this epoch over the words, or the stamp is off.
        Err(StampRefusal::UnmappedEntry | StampRefusal::Unapplied) => None,
        // A busy slot has poisoned the epoch already (`record`); the rest cannot be marked: not provable.
        Err(_) => {
            unknown_writes(epoch);
            None
        }
    }
}

/// Every live construction over a crowded span, for `lose_entry`: the same walk as `sole`, collecting them. A slot
/// that cannot be read, or a generation the slot does not hold, poisons the epoch.
fn crowd(epoch: u64, span: Range<u64>) -> Option<Claim> {
    let table = TABLE.get()?;
    let (first, last) = (span.start >> PAGE_SHIFT, (span.end - 1) >> PAGE_SHIFT);
    let mut held: Vec<(usize, Arc<Generation>)> = Vec::new();
    for page in first..=last {
        for cell in bucket(page) {
            work(Work::Scan, 1);
            let value = cell.load(Acquire);
            if value == 0 || value >> 12 != page { continue; }
            let index = (value & 0xfff) as usize - 1;
            let slot = &table.slots[index];
            // A busy slot has poisoned the epoch (`record`); no construction of this epoch in it is nothing to mark.
            let Ok(found) = record(slot, epoch) else { continue; };
            if found.retired() { continue; }
            if slot.generation.load(Acquire) != found.key.id {
                unknown_writes(epoch);
                continue;
            }
            if found.key.end <= span.start || found.key.begin >= span.end { continue; }
            if !held.iter().any(|(known, _)| *known == index) {
                work(Work::Allocation, 1);
                held.push((index, found));
            }
        }
    }
    let mut all = held.into_iter().map(|(_, generation)| generation);
    let generation = all.next()?;
    Some(Claim { generation, others: all.collect(), kids: Vec::new(), span, won: false, step: None })
}

impl Claim {
    /// `apply_walks`, in queue order: the first one to arrive is the construction's first use.
    pub(in crate::gpu::native_pass::clip::stamp) fn note(
        &self, epoch: u64, sequence: u64, queue: u32, entry: u32, map_gen: u64, tail: ue::serial::Tail,
    ) {
        for generation in std::iter::once(&self.generation).chain(&self.others) {
            if generation.key.epoch != epoch { continue; }
            let _ = generation.first.set(FirstUse {
                submission: sequence, entry, queue, span: self.span.clone(), won: self.won, step: self.step, tail, map_gen,
            });
        }
        for (kid, span) in &self.kids {
            if kid.key.epoch != epoch { continue; }
            let _ = kid.first.set(FirstUse {
                submission: sequence, entry, queue, span: span.clone(), won: false, step: None, tail, map_gen,
            });
        }
    }

    /// The children the entry's fold sealed (`take_sealed_kids`), noted at apply with the rest.
    pub(in crate::gpu::native_pass::clip::stamp) fn add_kids(&mut self, kids: Vec<(Arc<Generation>, Range<u64>)>) {
        self.kids.extend(kids);
    }

    /// The entry held the submission claim of the construction it found.
    pub(in crate::gpu::native_pass::clip::stamp) fn won(&self) -> bool { self.won }
}

/// The one live construction over every word of `span`, with its slot. Every page of the span is walked
/// (`patch_header`'s rule, `bucket`): a live, not retired construction that intersects the span and is not the sole
/// container refuses `shared_writer`, and that includes another command buffer object that reuses the ring memory
/// with another begin. A busy slot refuses `writes_unknown` and is never skipped. None at all is the missing
/// history, a span over `MAX_PAGES` pages is `receipt_overflow`.
pub(super) fn sole(epoch: u64, span: &Range<u64>) -> Result<(&'static Slot, Arc<Generation>), StampRefusal> {
    if !live(epoch) { return Err(StampRefusal::Unapplied); }
    if span.start >= span.end { return Err(StampRefusal::UnmappedEntry); }
    let Some(table) = TABLE.get() else { return Err(no_history(epoch)); };
    let (first, last) = (span.start >> PAGE_SHIFT, (span.end - 1) >> PAGE_SHIFT);
    if last - first >= MAX_PAGES { return Err(StampRefusal::ReceiptOverflow); }
    let mut container: Option<(usize, Arc<Generation>)> = None;
    let mut crowded = false;
    for page in first..=last {
        for cell in bucket(page) {
            work(Work::Scan, 1);
            let held = cell.load(Acquire);
            if held == 0 || held >> 12 != page { continue; }
            let index = (held & 0xfff) as usize - 1;
            let slot = &table.slots[index];
            let found = match record(slot, epoch) {
                Ok(found) => found,
                Err(StampRefusal::WritesUnknown) => return Err(StampRefusal::WritesUnknown),
                // No construction of this epoch in the slot.
                Err(_) => continue,
            };
            if found.retired() { continue; }
            // A live generation the slot does not hold is a reset in flight: not provable.
            if slot.generation.load(Acquire) != found.key.id { return Err(StampRefusal::WritesUnknown); }
            let key = found.key;
            if key.end <= span.start || key.begin >= span.end { continue; }
            if key.begin <= span.start && span.end <= key.end {
                match &container {
                    // The same construction on another page of the span.
                    Some((known, _)) if *known == index => {}
                    Some(_) => crowded = true,
                    None => container = Some((index, found)),
                }
            } else {
                crowded = true;
            }
        }
    }
    if crowded { return Err(StampRefusal::SharedWriter); }
    let (index, found) = container.ok_or(StampRefusal::UnmappedEntry)?;
    let slot = &table.slots[index];
    if found.retired() || slot.generation.load(Acquire) != found.key.id { return Err(StampRefusal::Grown); }
    Ok((slot, found))
}

thread_local! {
    /// The children the fold on this thread sealed for the entry it folds now (`seal_children`), for its claim.
    static SEALED_KIDS: RefCell<Vec<(Arc<Generation>, Range<u64>)>> = const { RefCell::new(Vec::new()) };
}

/// Clears the list before a fold.
pub(in crate::gpu::native_pass::clip::stamp) fn clear_sealed_kids() { SEALED_KIDS.with(|kids| kids.borrow_mut().clear()); }

/// The children the fold that ran last on this thread sealed, with their spans (a refused fold's too: their words ran).
pub(in crate::gpu::native_pass::clip::stamp) fn take_sealed_kids() -> Vec<(Arc<Generation>, Range<u64>)> {
    SEALED_KIDS.with(|kids| std::mem::take(&mut *kids.borrow_mut()))
}

/// With no record, the fold seals the children from the sealed root's own words (`fold_entry`, `Found::Absent`).
/// For each INDIRECT_BUFFER (a chained one too), the target and the dword count are that packet's game words. The
/// child is the one construction `sole` finds over them, with its begin at the target. It is sealed first, and only
/// then are its words read and followed, bounded by `MAX_DEPTH`, `MAX_CHAIN_WORDS` and the submit budget. Any
/// refusal refuses the entry by that name, and the child stays unsealed.
pub(super) fn seal_children(root: &Generation, span: &Range<u64>, map_gen: u64) -> Result<(), StampRefusal> {
    #[cfg(test)]
    if fixture::active() { return Ok(()); }
    let mut left = MAX_CHAIN_WORDS;
    let mut ids = [0u64; MAX_DEPTH as usize + 1];
    ids[0] = root.key.id;
    walk(root.key.epoch, span, map_gen, 0, &mut left, &mut ids)?;
    if MAP_GEN.load(Acquire) != map_gen { return Err(StampRefusal::Mapping); }
    Ok(())
}

fn walk(
    epoch: u64, span: &Range<u64>, map_gen: u64, depth: u32, left: &mut u64, ids: &mut [u64; MAX_DEPTH as usize + 1],
) -> Result<(), StampRefusal> {
    let bytes = span.end.checked_sub(span.start).ok_or(StampRefusal::GapMisaligned)?;
    if bytes / 4 > *left { return Err(StampRefusal::Unreadable); }
    *left -= bytes / 4;
    let words = read_stream(span, map_gen)?;
    let mut chained = false;
    let mut i = 0;
    while i < words.len() {
        let len = packet_words(words[i])?;
        let packet = words.get(i..i + len).ok_or(StampRefusal::GapMisaligned)?;
        let address = span.start + i as u64 * 4;
        i += len;
        if chained || len == 1 { continue; }
        let Some((kind, aux)) = classify(packet[0], &packet[1..len.min(7)]) else { continue; };
        if kind != Kind::Indirect { continue; }
        if packet[0] & 1 != 0 { return Err(StampRefusal::Predicated); }
        charge(1)?;
        let mut head = [0; HEAD_WORDS];
        let head_len = len.min(HEAD_WORDS);
        head[..head_len].copy_from_slice(&packet[..head_len]);
        let form = Form { addr: address, kind, aux, head, len: head_len, value: 0 };
        let (target, dwords, chain) = jump_of(&form)?.ok_or(StampRefusal::Indirect)?;
        chained = chain;
        if dwords == 0 { continue; }
        if depth >= MAX_DEPTH { return Err(StampRefusal::ChainDepth); }
        let size = u64::from(dwords) * 4;
        let end = target.checked_add(size).filter(|_| target != 0 && size <= GAP_LIMIT_BYTES).ok_or(StampRefusal::Indirect)?;
        let child_span = target..end;
        let (_, child) = sole(epoch, &child_span)?;
        if child.key.begin != target { return Err(StampRefusal::SharedWriter); }
        let next = depth as usize + 1;
        if ids[..next].contains(&child.key.id) { return Err(StampRefusal::ChainDepth); }
        ids[next] = child.key.id;
        // The seal comes before the child's words are read: a title write after it conflicts.
        child.seal(true)?;
        SEALED_KIDS.with(|kids| kids.borrow_mut().push((Arc::clone(&child), child_span.clone())));
        walk(epoch, &child_span, map_gen, depth + 1, left, ids)?;
    }
    Ok(())
}

/// The root of a pass, as the title side proves it.
#[allow(dead_code)] // The feed lands with lane C2-W's `LifeSource`.
pub(in crate::gpu) struct TitleConstruction {
    /// The stamp's generation of the construction. Only returned: C2-W feeds it back to the title's own lookups,
    /// and never equates it with the order book's generation.
    pub stamp_generation: u64,
    pub bounds: Range<u64>,
    /// The words of the accepted entry.
    pub accepted: Range<u64>,
    /// The first accepted entry that ran these words, and it is the entry the caller asked for.
    pub first_use: dp::Accepted,
    /// `allocation`: the begin, `generation`: the stamp generation, `mapping`: the mapping the entry was read at,
    /// `version`: the number of title emits so far. A name only: it is no write cover (`AllWriters`).
    pub storage: Storage,
}

/// An indirect child of a pass, as the title side proves it.
#[allow(dead_code)] // The feed lands with lane C2-W's `LifeSource`.
pub(in crate::gpu) struct TitleChild {
    pub cb: u64,
    pub stamp_generation: u64,
    pub bounds: Range<u64>,
    pub storage: Storage,
}

fn ready() -> Result<(), StampRefusal> {
    if !READY.load(Relaxed) { return Err(StampRefusal::Image); }
    if LOST.load(Relaxed) { return Err(StampRefusal::HookLost); }
    Ok(())
}

/// The construction's own standing: retired or replaced (`grown`), its sticky failure, the slot's failure, a title
/// write after the seal (`shared_writer`). The epoch's unknown writes are named after everything the construction
/// can say itself (`settled`), so a refusal that names the cause is not hidden by it.
fn standing(slot: &Slot, found: &Generation) -> Result<(), StampRefusal> {
    match found.check() {
        Ok(()) | Err(StampRefusal::WritesUnknown) => {}
        Err(reason) => return Err(reason),
    }
    if slot.generation.load(Acquire) != found.key.id { return Err(StampRefusal::Grown); }
    if let Some(reason) = StampRefusal::from_code(slot.failed.load(Relaxed)) { return Err(reason); }
    Ok(())
}

fn settled(epoch: u64) -> Result<(), StampRefusal> {
    if writes_unknown(epoch) { Err(StampRefusal::WritesUnknown) } else { Ok(()) }
}

/// The construction of `cb`, by the game word: its own slot, a held generation the slot still names.
fn own(epoch: u64, cb: u64) -> Result<(&'static Slot, Arc<Generation>), StampRefusal> {
    let Some(table) = TABLE.get() else { return Err(no_history(epoch)); };
    let Some(index) = table.probe(cb) else { return Err(no_history(epoch)); };
    let slot = &table.slots[index];
    let found = record(slot, epoch).map_err(|reason| match reason {
        StampRefusal::WritesUnknown => reason,
        _ => no_history(epoch),
    })?;
    if found.key.cb != cb || found.key.id != slot.generation.load(Acquire) { return Err(StampRefusal::Grown); }
    Ok((slot, found))
}

/// SW's life of the root `cb` (its header's begin and end) for the accepted entry `accepted`. The lifecycle is
/// [Construct]: a retire, reset or grow is `grown`. The construction is sealed (the submit fold did it, with or
/// without a record) and nothing conflicted. Its first use is `accepted` (and held the submission claim): a
/// resubmission, or a first use that did not win, is `resubmitted`. The accepted words lie in no other live
/// construction (`sole`). A failure is refused by its own name. Off: `unapplied`, one epoch load.
#[allow(dead_code)] // The feed lands with lane C2-W's `LifeSource`.
pub(in crate::gpu) fn title_construction(
    epoch: u64, cb: u64, begin: u64, end: u64, accepted: dp::Accepted,
) -> Result<TitleConstruction, StampRefusal> {
    if !live(epoch) { return Err(StampRefusal::Unapplied); }
    ready()?;
    let (slot, found) = own(epoch, cb)?;
    let key = found.key;
    if key.begin != begin || key.end != end { return Err(StampRefusal::Grown); }
    standing(slot, &found)?;
    if found.phase.load(Acquire) & SEALED == 0 { return Err(StampRefusal::UnmappedEntry); }
    let first = found.first.get().ok_or(StampRefusal::UnmappedEntry)?;
    let used = dp::Accepted { epoch, queue: first.queue, submission: first.submission, entry: first.entry };
    if !first.won || used != accepted { return Err(StampRefusal::Resubmitted); }
    if first.span.start < key.begin || first.span.end > key.end { return Err(StampRefusal::Grown); }
    let (_, only) = sole(epoch, &first.span)?;
    if !Arc::ptr_eq(&only, &found) { return Err(StampRefusal::SharedWriter); }
    // Every read above is of state that can change: the generation, the failures and the poison again.
    standing(slot, &found)?;
    settled(epoch)?;
    Ok(TitleConstruction {
        stamp_generation: key.id, bounds: key.begin..key.end, accepted: first.span.clone(), first_use: accepted,
        storage: Storage { allocation: key.begin, generation: key.id, mapping: first.map_gen, version: found.invocations.load(Relaxed) },
    })
}

/// SW's life of an indirect child at `target` of `dwords` words, which the root's fold sealed from the root's words.
/// Exactly one live construction holds the span and its begin is `target` (`sole`), and it is sealed: an unsealed
/// one (a new generation in a reused slot) is `writes_unknown`. The child's mapping is its root's.
#[allow(dead_code)] // The feed lands with lane C2-W's `LifeSource`.
pub(in crate::gpu) fn title_child(
    epoch: u64, target: u64, dwords: u32, root: &TitleConstruction,
) -> Result<TitleChild, StampRefusal> {
    if !live(epoch) { return Err(StampRefusal::Unapplied); }
    ready()?;
    let size = u64::from(dwords) * 4;
    let end = target.checked_add(size)
        .filter(|_| target != 0 && target & 3 == 0 && dwords != 0 && size <= GAP_LIMIT_BYTES)
        .ok_or(StampRefusal::Indirect)?;
    let (slot, found) = sole(epoch, &(target..end))?;
    let key = found.key;
    if key.begin != target { return Err(StampRefusal::SharedWriter); }
    if key.id == root.stamp_generation { return Err(StampRefusal::ChainDepth); }
    standing(slot, &found)?;
    if found.phase.load(Acquire) & SEALED == 0 { return Err(StampRefusal::WritesUnknown); }
    standing(slot, &found)?;
    settled(epoch)?;
    Ok(TitleChild {
        cb: key.cb, stamp_generation: key.id, bounds: key.begin..key.end,
        storage: Storage { allocation: key.begin, generation: key.id, mapping: root.storage.mapping, version: found.invocations.load(Relaxed) },
    })
}

// ---------------------------------------------------------------------------
// The bind-time read-only credit (7B.51)
//
// The record of a pass exists only at the command processor's bind, after the submit-time fold, so the checks that
// need it (the record-dependent half of `fold_entry` and `scan`) run here, once, at C2-W's bind: `bind_credit`. It
// writes nothing of 7B's (`ReadOnly`): no poison, no sticky failure, no seal, no registry, journal, cell, fold or UE
// history. Every lock is a try-lock and a busy one refuses `writes_unknown`. `BindCredit::at` is the per-draw use.

/// What the pass owner holds from its bind to the pass's last draw: the walk the record proves, the generations it
/// rests on, and its own gate. The owner's commit and withdrawal go to the gate here and only add refusals: the
/// registry's entry (`credit_gate`) must be committed too, so this commits nothing by itself.
#[allow(dead_code)] // The feed lands with lane C2-W's bind.
pub(in crate::gpu) struct BindCredit {
    epoch: u64,
    record: Arc<dp::Record>,
    root: Arc<Generation>,
    kids: Vec<Arc<Generation>>,
    walk: WalkStamp,
    map_gen: u64,
    gate: Arc<PassGate>,
}

/// The record's pass, once, at the bind: the record-dependent checks `fold_entry` could not make at submit, over
/// the root `root` the getter proved. Read only.
#[allow(dead_code)] // The feed lands with lane C2-W's bind.
pub(in crate::gpu) fn bind_credit(
    epoch: u64, record: &Arc<dp::Record>, root: &TitleConstruction,
) -> Result<BindCredit, StampRefusal> {
    if !live(epoch) { return Err(StampRefusal::Unapplied); }
    let _read_only = ReadOnly::enter();
    let mut budget = Budget::new(epoch);
    let made = with_budget(&mut budget, || bound(epoch, record, root));
    count(epoch, if made.is_ok() { Counter::BindCredit } else { Counter::BindRefused });
    made
}

fn bound(epoch: u64, record: &Arc<dp::Record>, root: &TitleConstruction) -> Result<BindCredit, StampRefusal> {
    charge(1)?;
    ready()?;
    let accepted = record.accepted();
    if accepted.epoch != epoch || accepted.queue != crate::gpu::GFX { return Err(StampRefusal::UnmappedEntry); }
    let top = record.lifetimes().first().ok_or_else(|| no_history(epoch))?.construction;
    if top.stamp_generation != root.stamp_generation { return Err(StampRefusal::Grown); }
    let (slot, found) = own(epoch, top.object)?;
    let key = found.key;
    if key.id != top.stamp_generation { return Err(StampRefusal::Grown); }
    standing(slot, &found)?;
    if found.phase.load(Acquire) & SEALED == 0 { return Err(StampRefusal::UnmappedEntry); }
    // The first use of the root is this pass's entry, and it held the submission claim.
    let first = found.first.get().ok_or(StampRefusal::UnmappedEntry)?;
    if !first.won || (first.queue, first.submission, first.entry) != (accepted.queue, accepted.submission, accepted.entry) {
        return Err(StampRefusal::Resubmitted);
    }
    let span = first.span.clone();
    if span.start != key.begin || span.end > key.end { return Err(StampRefusal::Grown); }
    let map_gen = MAP_GEN.load(Acquire);
    // The game's order of the entry, as the submit fold would have proven it: the receipt it kept at prepare, the
    // call's first entry against the queue's tail as it stood before the submission (`first.tail`).
    let input = AcceptedInput { queue: first.queue, ordinal: first.entry as usize };
    let occurrence = accepted_occurrence(input, key, &span, Some(record), StepFrom::Kept(first.step))?;
    if let Some(game) = occurrence.and_then(|occurrence| occurrence.game) && accepted.entry == 0 {
        ue::serial::order(first.tail, game.call_pred, first.submission).map_err(|refusal| ue::serial::count(epoch, refusal))?;
    }
    let site = Site::root(occurrence, key.id);
    lifetime(Some(&**record), key, &span, occurrence)?;
    // Every other lifetime of the record is a child it saw reached: a live generation, sealed, that the slot holds.
    let mut kids = Vec::new();
    for life in record.lifetimes().iter().skip(1) {
        let (slot, kid) = own(epoch, life.construction.object)?;
        if kid.key.id != life.construction.stamp_generation { return Err(StampRefusal::Grown); }
        standing(slot, &kid)?;
        if kid.phase.load(Acquire) & SEALED == 0 { return Err(StampRefusal::WritesUnknown); }
        kids.push(kid);
    }
    let gate = PassGate::new(None);
    let mut reads = Vec::new();
    let mut writes = Vec::new();
    let local = scan(&found, span.clone(), map_gen, site, Some(record), Some(&gate), &mut reads, &mut writes)?;
    if MAP_GEN.load(Acquire) != map_gen { return Err(StampRefusal::Mapping); }
    found.check()?;
    for kid in &kids { kid.check()?; }
    if site.occurrence.is_none() { return Err(no_predecessor(epoch)); }
    let Some(lease) = local.region.sw.as_ref().and_then(|proof| proof.lease.as_deref()) else {
        return Err(unstable(epoch, local.has_pairs));
    };
    charge(1)?;
    if !consumption_ready(site, lease) { return Err(unstable(epoch, local.has_pairs)); }
    charge(1)?;
    lease.validate()?;
    // The fold's writes since the submit (a superset of what ran before this entry): none may be in what the pass
    // read, and none may be unknown. Read only, and a busy fold is a plain `writes_unknown`.
    let fold = FOLD.try_lock().ok_or(StampRefusal::WritesUnknown)?;
    if fold.unknown { return Err(StampRefusal::WritesUnknown); }
    charge(reads.len() + record.protected().len() + 1)?;
    for read in reads.iter().cloned().chain(record.protected().iter().map(|words| words.range())) {
        if fold.writes.hits(&read) { return Err(StampRefusal::MemoryWrite); }
    }
    // The values of the walk: the pass's own words only (what it inherits is `unseeded`), in the order the fold uses.
    let ordinal = fold.ordinal + 1;
    let mut values = Fold::new();
    let effects = local.effects.iter().map(|(at, effect)| {
        values.apply(effect, ordinal);
        (*at, values.val.clone())
    }).collect();
    let stream = Arc::new(Stream::new(
        Arc::clone(&local.region), ordinal, fold.tail.clone(), accepted.submission, accepted.entry, fold.unlisted.clone(),
    ));
    drop(fold);
    let resolved = Resolved { start: Val::Unknown(StampRefusal::Unseeded), effects, seen: local.seen, stream: Some(stream) };
    let walk = walk_stamp(&resolved, &span, reach::try_pin()?);
    Ok(BindCredit { epoch, record: Arc::clone(record), root: found, kids, walk, map_gen, gate })
}

/// What `BindCredit::precheck` answers: the bits the walk gives at a draw before the pass is committed. It is no
/// credit and cannot become one: no `From` or `Into`, no `Copy` or `Clone`, no public field, and nothing in 7B reads
/// it. The owner can only ask whether the final credit gave the same bits (`agrees`), for its audit.
#[derive(Debug)]
#[must_use = "a precheck is never credit"]
pub(in crate::gpu) struct Provisional {
    bits: u8,
    deferred: bool,
}

impl Provisional {
    /// A key's write facts were still pending at the precheck: the draw's shader-write reach is not proven, and only
    /// `at` (which asks `fill`) can settle it. A deferred precheck is no weaker a refusal of credit than any other.
    #[allow(dead_code)] // The feed lands with lane C2-W's bind.
    pub(in crate::gpu) fn deferred(&self) -> bool { self.deferred }

    /// Whether the final credit (`BindCredit::at`) at the same draw gave these bits.
    #[allow(dead_code)] // The feed lands with lane C2-W's bind.
    pub(in crate::gpu) fn agrees(&self, credited: u8) -> bool { self.bits == credited }
}

impl BindCredit {
    /// The pass owner's publish returned Ok. This only opens this credit's own gate: `at` also needs the registry's
    /// entry committed (`commit_pass`), so a commit here alone credits nothing.
    #[allow(dead_code)] // The feed lands with lane C2-W's bind.
    pub(in crate::gpu) fn commit(&self) -> bool { self.gate.commit() }

    /// The owner's withdrawal. The first reason stays, and every later `at` refuses by it.
    #[allow(dead_code)] // The feed lands with lane C2-W's bind.
    pub(in crate::gpu) fn withdraw(&self, reason: StampRefusal) { self.gate.withdraw(reason); }

    /// Bits 26..27 of PA_CL_CLIP_CNTL at the draw at `draw`, final: the gates of `credit_at` (the registry's entry
    /// and this credit's own), the construction of the root and of every child (`check`: retired, failed, conflicted
    /// or the epoch's writes unknown), UE's credit check over the record, the walk's reread, the shader-write reach
    /// and the epoch's writes. Nothing is written: a refusal is returned, never published.
    #[allow(dead_code)] // The feed lands with lane C2-W's bind.
    pub(in crate::gpu) fn at(&self, draw: u64, map_gen: u64) -> Result<u8, StampRefusal> {
        self.verdict(draw, map_gen, true).map(|(bits, _)| bits)
    }

    /// The same rules as `at`, before the owner's `commit_pass`: the registry's entry must exist (this record, not
    /// replaced, not refused), but an open gate passes, and UE's check and the walk's check are the non-final ones.
    /// A refusal is the name `at` would give for the same break; an Ok is never credit (`Provisional`). Nothing is
    /// written, and the cost is `at`'s. The shader-write reach only peeks at the facts (`WriteFacts::peek`), so the
    /// source changes nothing: a key whose facts are pending defers (`Provisional::deferred`), and only `at`, which
    /// asks `fill`, can settle it.
    #[allow(dead_code)] // The feed lands with lane C2-W's bind.
    pub(in crate::gpu) fn precheck(&self, draw: u64, map_gen: u64) -> Result<Provisional, StampRefusal> {
        let made = self.verdict(draw, map_gen, false).map(|(bits, deferred)| Provisional { bits, deferred });
        // The only counters a precheck moves: the draw and reach rows count `at` and the walk (`scored`).
        count_precheck(self.epoch, Precheck::Calls);
        match &made {
            Ok(provisional) if provisional.deferred => count_precheck(self.epoch, Precheck::Deferred),
            Ok(_) => {}
            Err(_) => count_precheck(self.epoch, Precheck::Refused),
        }
        made
    }

    /// The one body of `at` (`last`) and `precheck`. `last` makes the gates final: committed pass, committed gate.
    fn verdict(&self, draw: u64, map_gen: u64, last: bool) -> Result<(u8, bool), StampRefusal> {
        let epoch = self.epoch;
        if !live(epoch) { return Err(StampRefusal::Unapplied); }
        // G1: the registry's entry is mandatory (this record, committed when `last`, not replaced), and this credit's
        // own gate adds to it. Neither is cached, so a withdrawal between two draws is seen by the second.
        credit_gate(&self.record, last)?;
        self.gate.check(last)?;
        if map_gen != self.map_gen || MAP_GEN.load(Acquire) != map_gen { return Err(StampRefusal::Mapping); }
        // G3: the whole construction state of the root and every child, not only the id.
        self.root.check()?;
        for kid in &self.kids { kid.check()?; }
        ue::credit_at(&self.record, draw, last)?;
        if last { check_credit(&self.walk)?; } else { check_walk_with(&self.walk, false)?; }
        // G2: no stream means nothing to read again: never skipped.
        let Some(stream) = &self.walk.stream else { return Err(StampRefusal::StreamChanged); };
        let failed = stream.failed.load(Acquire);
        if failed != u64::MAX && failed >> 8 <= draw {
            return Err(StampRefusal::from_code((failed & 0xff) as u32).unwrap_or(StampRefusal::StreamChanged));
        }
        let value = self.walk.value_at(draw);
        if let Val::Word(_, _, ordinal) = value { self.walk.reread(*ordinal, draw, false, last)?; }
        match value {
            Val::Word(word, _, _) if word & BIT22 != 0 => Err(StampRefusal::Bit22),
            Val::Word(word, _, _) => {
                let deferred = reach_over(stream, self.walk.facts.as_ref(), draw, &|| self.walk.reach_ranges(stream), last)?;
                check_writes_at_use(epoch)?;
                Ok((((word >> 26) & 3) as u8, deferred))
            }
            Val::Default => Err(StampRefusal::Default),
            Val::Unknown(reason) => Err(*reason),
        }
    }
}
