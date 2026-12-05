//! Shader write reach: whether the draws and dispatches ordered before a stamp lookup can have written a
//! word the lookup rereads (the entry's words, the 0x9F tables, the buffers it ran).
//!
//! The command processor's reads are not the console's: a shader store of an earlier draw may land in a word
//! or table the console reads later, and the recheck here (which reads guest memory now) cannot tell. This
//! module closes that by refusal, never by sync. For each earlier draw (the stamp lists them, bounded) a
//! `WriteFacts` source says which of its shader stages write through which binding, and the guest range of
//! each such binding, which ranges its fixed-function part writes (color, depth and stencil targets, their
//! metadata, streamout), and whether its shaders store only through bindings (`no_address_stores`). The answer is
//! `ProvenNone` only when every earlier draw has that flag set and every writable binding and target it has is
//! disjoint from the ranges the lookup rereads. Anything else is `Unknown`, and the
//! stamp refuses by the name `shader_write_unknown` (`binding_range_unproven` where the source says a shader writes
//! through a binding whose range it cannot prove). In a run the source is C2-W's provider of the armed key-map window
//! (`keymap::pin_facts`); a window without one refuses. With no source installed (until P3a fills one in), every
//! lookup that has an earlier draw is `Unknown`: no clip credit flows, as with every other gate shut until P3.
//!
//! Cost: one `fill` per earlier draw per lookup, at most `REACH_CAP`; the first earlier draw ends the lookup
//! when there is no source. Ordered apply pins the source with one short read lock per graphics submission.
//! Lookup uses that source directly and checks its epoch before and after consulting it.

use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::Ordering::Acquire;

use parking_lot::RwLock;

use super::{bump, merge, StampRefusal, REACH_LOOKUPS};
use crate::gpu::native_pass::packet::keymap;

/// Shader stages a draw's facts cover, in the order P3a names them (graphics stages and compute).
pub(in crate::gpu) const STAGES: usize = 6;
/// Facts one lookup asks for at most. Past it the lookup is `Unknown`.
pub(in crate::gpu) const REACH_CAP: u64 = 4096;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) enum Reach {
    ProvenNone,
    /// Only a non-final lookup (`WriteFacts::peek`): at least one key's facts are still pending, and nothing else
    /// refused. It is never credit: only the final lookup (`fill`) clears it.
    Deferred,
    Unknown,
    /// The source proved the draw's shader writes through a binding, and no range for it (`binding_range_unproven`).
    BindingRangeUnproven,
}

/// What `WriteFacts::peek` answers for a key.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) enum Peek {
    /// `out` holds the writes of the key's execution, as `fill` would give them.
    Facts,
    /// The key's facts exist but are not confirmed yet: only the final lookup (`fill`) settles them.
    Pending,
    /// No facts for that key and epoch.
    Unknown,
}

/// A binding a shader writes through: its stage, binding slot, and the guest byte range it covers (known at
/// bind time; an unbounded range is `0..u64::MAX`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(in crate::gpu) struct WritableBinding {
    pub stage: u8,
    pub slot: u8,
    pub range: Range<u64>,
}

/// What one draw or dispatch can write.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(in crate::gpu) struct DrawWrites {
    /// Per stage, bit `n` set: the stage's shader may write through binding slot `n`. Known at seal.
    pub write_bits: [u64; STAGES],
    /// The range of each binding whose bit is set. Known at bind time.
    pub bindings: Vec<WritableBinding>,
    /// The guest ranges the fixed-function part of the draw writes: color, depth and stencil targets, their
    /// metadata (cmask, fmask, dcc, htile) and streamout buffers. Known at bind time. Empty: it writes none.
    pub targets: Vec<Range<u64>>,
    /// True only when no shader of the draw stores through a raw address: every store goes through a binding
    /// whose bit is set above. Known at seal. False (the default): a store may land anywhere.
    pub no_address_stores: bool,
}

/// Longest call path a key carries: the depth indirect buffers are followed to.
pub(in crate::gpu) const PATH: usize = 8;

/// Which execution of a draw or dispatch packet a fact is asked for. One packet address can run more than
/// once in one lookup's list (an indirect buffer called from two packets, a command buffer reused across
/// submissions), with other bindings each time, so the address alone does not name an execution.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::gpu) struct DrawKey {
    /// The guest address of the draw or dispatch packet.
    pub packet: u64,
    /// The graphics-queue submission sequence (the `index` that `stamp::apply` gets) the packet ran in.
    pub sequence: u64,
    /// The index, in that submission, of the entry (command buffer range) the packet ran in.
    pub entry: u32,
    /// The packet's rank among the draws and dispatches of its buffer, in address order.
    pub ordinal: u32,
    /// How many indirect buffers deep the packet ran: 0 in the entry's own words.
    pub depth: u8,
    /// The addresses of the INDIRECT_BUFFER packets that ran the packet's buffer, outermost first (`depth` used).
    pub callers: [u64; PATH],
}

impl DrawKey {
    pub(super) fn at(self, packet: u64, ordinal: usize) -> Self {
        Self { packet, ordinal: ordinal as u32, ..self }
    }

    pub(super) fn child(mut self, caller: u64) -> Option<Self> {
        *self.callers.get_mut(usize::from(self.depth))? = caller;
        self.depth += 1;
        Some(self)
    }
}


/// Why a source has no facts for a key.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) enum FillRefusal {
    /// No confirmed record for the key and epoch (`shader_write_unknown`).
    Unknown,
    /// The draw's shaders write through a binding whose range is not proven (`binding_range_unproven`).
    BindingRange,
}

/// The facts a later P3a merge fills. Called on command-processor threads.
pub(in crate::gpu) trait WriteFacts: Send + Sync {
    /// The current generation of the source's records, readable without taking a lock.
    fn epoch(&self) -> u64;
    /// Fills `out` (already cleared) with the writes of the execution of a draw or dispatch that `key` names, as
    /// sealed and bound in its submission in `epoch`. False: no facts for that key and epoch.
    fn fill(&self, key: &DrawKey, epoch: u64, out: &mut DrawWrites) -> bool;
    /// `fill`, naming the refusal. A source that cannot tell a binding range from an unknown key keeps this default.
    fn fill_checked(&self, key: &DrawKey, epoch: u64, out: &mut DrawWrites) -> Result<(), FillRefusal> {
        if self.fill(key, epoch, out) { Ok(()) } else { Err(FillRefusal::Unknown) }
    }
    /// The non-final form of `fill`, for the pre-commit check (`BindCredit::precheck`): the same facts, with `out`
    /// already cleared, but it MUST mutate nothing: a pure load, no compare-and-swap, no state change and no counter
    /// that a later `fill` reads (7B cannot enforce this). `Pending` is a key whose facts `fill` would still have to
    /// confirm. The default knows nothing, so a source without a peek refuses every pre-commit lookup.
    fn peek(&self, _key: &DrawKey, _epoch: u64, _out: &mut DrawWrites) -> Peek { Peek::Unknown }
    /// The newest submission sequence of `queue` whose GPU work is proven complete (0: none is).
    fn complete_through(&self, queue: u32) -> u64;
}

static FACTS: RwLock<Option<Arc<dyn WriteFacts>>> = RwLock::new(None);

/// Installs (or, with `None`, removes) the facts source. P3a calls it once at start.
pub(in crate::gpu) fn install(facts: Option<Arc<dyn WriteFacts>>) {
    *FACTS.write() = facts;
}

#[derive(Clone)]
pub(super) struct Pinned {
    source: Arc<dyn WriteFacts>,
    epoch: u64,
}

impl Pinned {
    pub(super) fn is_current(&self) -> bool { self.source.epoch() == self.epoch }

    pub(super) fn complete_through(&self, queue: u32) -> u64 { self.source.complete_through(queue) }
}

/// The source ordered apply pins: C2-W's confirmed draw-writes provider while its key-map window is armed (and only
/// for the stamp's own epoch; a window whose provider is missing or of another epoch pins nothing, so every earlier
/// draw is `shader_write_unknown`, never the installed source below). With no window, the installed source (none in
/// a run: every lookup with an earlier draw is `Unknown`, as before).
pub(super) fn pin() -> Option<Pinned> {
    #[cfg(test)]
    PIN_READS.with(|reads| reads.set(reads.get() + 1));
    match keymap::pin_facts(super::EPOCH.load(Acquire), true) {
        keymap::PinFacts::Source(source) => Some(pin_source(source)),
        keymap::PinFacts::Refused | keymap::PinFacts::Busy => None,
        // Drop the registry guard before calling into the provider.
        keymap::PinFacts::NoWindow => FACTS.read().clone().map(pin_source),
    }
}

pub(super) fn try_pin() -> Result<Option<Pinned>, StampRefusal> {
    #[cfg(test)]
    PIN_READS.with(|reads| reads.set(reads.get() + 1));
    match keymap::pin_facts(super::EPOCH.load(Acquire), false) {
        keymap::PinFacts::Source(source) => Ok(Some(pin_source(source))),
        keymap::PinFacts::Refused => Ok(None),
        keymap::PinFacts::Busy => Err(StampRefusal::ShaderWriteUnknown),
        keymap::PinFacts::NoWindow => Ok(FACTS.try_read().ok_or(StampRefusal::ShaderWriteUnknown)?.clone().map(pin_source)),
    }
}

fn pin_source(source: Arc<dyn WriteFacts>) -> Pinned {
    let epoch = source.epoch();
    Pinned { source, epoch }
}

#[cfg(test)]
thread_local! {
    pub(super) static PIN_READS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
struct AllZero;

#[cfg(test)]
impl WriteFacts for AllZero {
    fn epoch(&self) -> u64 { 0 }

    fn fill(&self, _key: &DrawKey, _epoch: u64, out: &mut DrawWrites) -> bool {
        *out = DrawWrites { no_address_stores: true, ..DrawWrites::default() };
        true
    }

    fn peek(&self, key: &DrawKey, epoch: u64, out: &mut DrawWrites) -> Peek {
        if self.fill(key, epoch, out) { Peek::Facts } else { Peek::Unknown }
    }

    fn complete_through(&self, _queue: u32) -> u64 { 0 }
}

/// A source that proves every draw writes nothing (tests).
#[cfg(test)]
pub(in crate::gpu) fn install_all_zero() {
    install(Some(Arc::new(AllZero)));
}

/// `shader_writes_reach` over a source pinned now (tests of a real source).
#[cfg(test)]
pub(in crate::gpu) fn reach_of(
    source: Arc<dyn WriteFacts>,
    earlier: &dyn Fn(&mut dyn FnMut(Option<DrawKey>) -> bool),
    ranges: &dyn Fn() -> Vec<Range<u64>>,
) -> Reach {
    shader_writes_reach(Some(&pin_source(source)), earlier, ranges, true)
}

/// `AllZero`, with every queue's submissions up to `through` proven complete (tests).
#[cfg(test)]
struct AllZeroDone(u64);

#[cfg(test)]
impl WriteFacts for AllZeroDone {
    fn epoch(&self) -> u64 { 0 }

    fn fill(&self, key: &DrawKey, epoch: u64, out: &mut DrawWrites) -> bool { AllZero.fill(key, epoch, out) }

    fn peek(&self, key: &DrawKey, epoch: u64, out: &mut DrawWrites) -> Peek { AllZero.peek(key, epoch, out) }

    fn complete_through(&self, _queue: u32) -> u64 { self.0 }
}

#[cfg(test)]
pub(in crate::gpu) fn install_all_zero_done(through: u64) {
    install(Some(Arc::new(AllZeroDone(through))));
}

/// Whether everything `writes` can write (the bindings its set bits name and its fixed-function targets) is
/// disjoint from `ranges` (sorted, merged, non-empty). A range that is empty or inverted cannot be told from a
/// lost one: not disjoint.
fn disjoint(writes: &DrawWrites, ranges: &[(u64, u64)]) -> bool {
    let clear = |range: &Range<u64>| {
        if range.start >= range.end { return false; }
        let after = ranges.partition_point(|&(start, _)| start < range.end);
        !(after != 0 && ranges[after - 1].1 > range.start)
    };
    if !writes.targets.iter().all(clear) { return false; }
    for (stage, &bits) in writes.write_bits.iter().enumerate() {
        let mut rest = bits;
        while rest != 0 {
            let slot = rest.trailing_zeros();
            rest &= rest - 1;
            let mut found = false;
            for binding in writes.bindings.iter().filter(|b| usize::from(b.stage) == stage && u32::from(b.slot) == slot) {
                found = true;
                if !clear(&binding.range) { return false; }
            }
            // A write bit with no binding: the range is not known.
            if !found { return false; }
        }
    }
    true
}

/// Whether the draws and dispatches `earlier` names can write into `ranges`. `earlier` calls its visitor with
/// the packet address of each draw ordered before the lookup, or `None` for one it cannot name; the visitor
/// returns false to stop. `ranges` gives the guest ranges the lookup rereads, built only when a draw has a
/// writable binding to test. `last` is the final lookup: it asks `fill` of each key. Otherwise (the owner's precheck)
/// it only peeks: it changes nothing in the source, a pending key defers (`Reach::Deferred`, never proven), and an
/// unknown one refuses, with the same checks on the peeked writes.
pub(super) fn shader_writes_reach(
    facts: Option<&Pinned>,
    earlier: &dyn Fn(&mut dyn FnMut(Option<DrawKey>) -> bool),
    ranges: &dyn Fn() -> Vec<Range<u64>>,
    last: bool,
) -> Reach {
    let mut verdict = Reach::ProvenNone;
    let mut deferred = false;
    let mut lookups = 0u64;
    let mut writes = DrawWrites::default();
    let mut merged: Option<Vec<(u64, u64)>> = None;
    earlier(&mut |item| {
        let Some(key) = item else { verdict = Reach::Unknown; return false; };
        lookups += 1;
        if lookups > REACH_CAP { verdict = Reach::Unknown; return false; }
        let Some(facts) = facts else { verdict = Reach::Unknown; return false; };
        writes.write_bits = [0; STAGES];
        writes.bindings.clear();
        writes.targets.clear();
        writes.no_address_stores = false;
        if last {
            match facts.source.fill_checked(&key, facts.epoch, &mut writes) {
                Ok(()) => {}
                Err(FillRefusal::Unknown) => { verdict = Reach::Unknown; return false; }
                Err(FillRefusal::BindingRange) => { verdict = Reach::BindingRangeUnproven; return false; }
            }
        } else {
            match facts.source.peek(&key, facts.epoch, &mut writes) {
                Peek::Facts => {}
                Peek::Pending => { deferred = true; return true; }
                Peek::Unknown => { verdict = Reach::Unknown; return false; }
            }
        }
        // A shader that may store through a raw address can write anywhere, whatever bindings and targets are listed.
        if !writes.no_address_stores { verdict = Reach::Unknown; return false; }
        if writes.write_bits.iter().all(|&bits| bits == 0) && writes.targets.is_empty() { return true; }
        let merged = merged.get_or_insert_with(|| {
            let mut sorted: Vec<(u64, u64)> = ranges().into_iter().filter(|r| r.start < r.end).map(|r| (r.start, r.end)).collect();
            sorted.sort_unstable();
            merge(&sorted)
        });
        if disjoint(&writes, merged) { return true; }
        verdict = Reach::Unknown;
        false
    });
    // Scored: the row counts the final lookups and the walk's, never the owner's precheck.
    if last && lookups != 0 { bump(REACH_LOOKUPS, lookups.min(REACH_CAP)); }
    if deferred && verdict == Reach::ProvenNone { Reach::Deferred } else { verdict }
}
