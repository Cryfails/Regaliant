//! Shader write reach: whether the draws and dispatches ordered before a stamp lookup can have written a
//! word the lookup rereads (the entry's words, the 0x9F tables, the buffers it ran).
//!
//! The command processor's reads are not the console's: a shader store of an earlier draw may land in a word
//! or table the console reads later, and the recheck here (which reads guest memory now) cannot tell. This
//! module closes that by refusal, never by sync. For each earlier draw (the stamp lists them, bounded) a
//! `WriteFacts` source says which of its shader stages write through which binding, and the guest range of
//! each such binding. The answer is `ProvenNone` only when every earlier draw has zero write bits, or every
//! writable binding it has is disjoint from the ranges the lookup rereads. Anything else is `Unknown`, and the
//! stamp refuses by the name `shader_write_unknown`. With no source installed (until P3a fills one in), every
//! lookup that has an earlier draw is `Unknown`: no clip credit flows, as with every other gate shut until P3.
//!
//! Cost: one `fill` per earlier draw per lookup, at most `REACH_CAP`; the first earlier draw ends the lookup
//! when there is no source. No GPU wait. The only lock is a short read lock on the source cell, taken once per
//! lookup that has an earlier draw (a lookup with none takes none), and never from a mapping change.

use std::ops::Range;
use std::sync::Arc;

use parking_lot::RwLock;

use super::{bump, merge, REACH_LOOKUPS};

/// Shader stages a draw's facts cover, in the order P3a names them (graphics stages and compute).
pub(in crate::gpu) const STAGES: usize = 6;
/// Facts one lookup asks for at most. Past it the lookup is `Unknown`.
pub(in crate::gpu) const REACH_CAP: u64 = 4096;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) enum Reach {
    ProvenNone,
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
}

/// The facts a later P3a merge fills. Called on command-processor threads.
pub(in crate::gpu) trait WriteFacts: Send + Sync {
    /// Fills `out` (already cleared) with the writes of the draw or dispatch whose packet is at `packet`, as
    /// sealed and bound in its submission. False: no facts for it (not seen, not sealed or not bound yet).
    fn fill(&self, packet: u64, out: &mut DrawWrites) -> bool;
    /// The newest submission sequence of `queue` whose GPU work is proven complete (0: none is).
    fn complete_through(&self, queue: u32) -> u64;
}

static FACTS: RwLock<Option<Arc<dyn WriteFacts>>> = RwLock::new(None);

/// Installs (or, with `None`, removes) the facts source. P3a calls it once at start.
pub(in crate::gpu) fn install(facts: Option<Arc<dyn WriteFacts>>) {
    *FACTS.write() = facts;
}

/// The newest submission of `queue` proven complete: 0 without a source.
pub(super) fn complete_through(queue: u32) -> u64 {
    // The guard is dropped before the source is called: no lock is held across a call into P3a.
    let facts = FACTS.read().clone();
    facts.map_or(0, |facts| facts.complete_through(queue))
}

#[cfg(test)]
struct AllZero;

#[cfg(test)]
impl WriteFacts for AllZero {
    fn fill(&self, _packet: u64, out: &mut DrawWrites) -> bool {
        *out = DrawWrites::default();
        true
    }
    fn complete_through(&self, _queue: u32) -> u64 { 0 }
}

/// A source that proves every draw writes nothing (tests).
#[cfg(test)]
pub(in crate::gpu) fn install_all_zero() {
    install(Some(Arc::new(AllZero)));
}

/// Whether every binding `writes` can write through is disjoint from `ranges` (sorted, merged, non-empty).
fn disjoint(writes: &DrawWrites, ranges: &[(u64, u64)]) -> bool {
    for (stage, &bits) in writes.write_bits.iter().enumerate() {
        let mut rest = bits;
        while rest != 0 {
            let slot = rest.trailing_zeros();
            rest &= rest - 1;
            let mut found = false;
            for binding in writes.bindings.iter().filter(|b| usize::from(b.stage) == stage && u32::from(b.slot) == slot) {
                found = true;
                let range = &binding.range;
                if range.start >= range.end { return false; }
                let after = ranges.partition_point(|&(start, _)| start < range.end);
                if after != 0 && ranges[after - 1].1 > range.start { return false; }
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
/// writable binding to test.
pub(in crate::gpu) fn shader_writes_reach(
    earlier: &dyn Fn(&mut dyn FnMut(Option<u64>) -> bool),
    ranges: &dyn Fn() -> Vec<Range<u64>>,
) -> Reach {
    let mut verdict = Reach::ProvenNone;
    let mut lookups = 0u64;
    let mut facts: Option<Arc<dyn WriteFacts>> = None;
    let mut writes = DrawWrites::default();
    let mut merged: Option<Vec<(u64, u64)>> = None;
    earlier(&mut |item| {
        let Some(packet) = item else { verdict = Reach::Unknown; return false; };
        lookups += 1;
        if lookups > REACH_CAP { verdict = Reach::Unknown; return false; }
        if facts.is_none() { facts = FACTS.read().clone(); }
        let Some(source) = &facts else { verdict = Reach::Unknown; return false; };
        writes.write_bits = [0; STAGES];
        writes.bindings.clear();
        if !source.fill(packet, &mut writes) { verdict = Reach::Unknown; return false; }
        if writes.write_bits.iter().all(|&bits| bits == 0) { return true; }
        let merged = merged.get_or_insert_with(|| {
            let mut sorted: Vec<(u64, u64)> = ranges().into_iter().filter(|r| r.start < r.end).map(|r| (r.start, r.end)).collect();
            sorted.sort_unstable();
            merge(&sorted)
        });
        if disjoint(&writes, merged) { return true; }
        verdict = Reach::Unknown;
        false
    });
    if lookups != 0 { bump(REACH_LOOKUPS, lookups.min(REACH_CAP)); }
    verdict
}
