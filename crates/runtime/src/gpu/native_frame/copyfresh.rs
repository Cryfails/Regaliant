//! Held-copy freshness for live (plan U7, side-session item A1, owner D173; coverage fix-0072).
//!
//! In live the GPU reads the game's memory in place, so a CPU write before a label is seen by later GPU work. Only the
//! engine's OWN copies of guest memory (a detiled texture, a stage-decode memo, uploaded constants) can go stale. A copy
//! made of guest ranges may be used again in a later flip only while an event PROVES that none of its ranges was
//! rewritten after the copy read them. This module is that rule: a stamp, a table of copies, an invalidation interface
//! and the named refusal.
//!
//! How it works (event driven, nothing per flip):
//! * Every invalidation event gets the next sequence number and is inserted as a range into one disjoint interval map
//!   (a newer event over a range overwrites the older one there). One insert per event.
//! * A reader takes [`Freshness::stamp`] BEFORE its first read of guest memory (the same order the stage memo already
//!   keeps: a change after the stamp makes the answer stale, never fresh) and records `(ranges, stamp)`.
//! * A reuse asks whether any interval over its ranges carries a sequence number above its stamp: one range lookup.
//!   Events that fall exactly between the stamp and the copy's registration make the copy stale (never fresh).
//!
//! What an event can prove (the rule, per class of range, [`Basis`]):
//! * `ReadOnlyPages`: the game's own code cannot write read-only pages (a write there faults), so a rewrite can only be
//!   the port's own writes ([`Event::PortWrite`]: the kernel read path and the archive read, the sites
//!   `wwprobe::note_port_write` names) or a change of the page protection ([`Event::ProtectionChange`]). Both sources must
//!   be wired to this table; a source that is not wired makes the copy unproven (named refusal below).
//! * `WritablePages`: the game's code rewrites such bytes in place with no signal (BOOT-RESULT-2: 46544 dirty pages under
//!   unchanged textures, none of them read by the port). No event source exists for it, so it stays the named refusal
//!   [`UNPROVEN`]. A shipped write watch needs the owner's own yes (PLAN-ADDENDUM-12-07 A1 case 3; D173: a per-flip watch
//!   is not native by default). What a native PC engine does instead is take a texture upload as an explicit event from the
//!   game's streaming code; that source is added here only when it exists. `Source` has no write-watch member on purpose.
//!
//! Refusal (strict): [`UNPROVEN`] is returned for a copy no wired source covers. The caller rebuilds the copy from the
//! current memory (always correct); it never reuses it. Nothing here guesses a copy fresh.
//!
//! Cost: one mutex, one range lookup per reuse (`O(log n + k)`, `k` the intervals over the copy's own ranges, the first
//! newer one ends it), one range insert per invalidation, nothing per flip, per draw or per page. Memory is bounded: past
//! `EVENTS_MAX` intervals the map is dropped and a floor is raised, so every copy older than the floor is rebuilt once
//! (the safe side). No key on an address, a hash, a page size or a game: the table sees byte ranges only.
//!
//! Memory-map changes (`mapchange`, rows L1-trw-0005, L1-trw-0006): every map, unmap and protect of the memory manager is an event
//! here (`mem::bump_gen` calls [`note_protection_change`] once per call), and the table prunes the intervals no held copy can
//! be made stale by, at the flip (`Freshness::publish`), so the added events never reach `EVENTS_MAX`.
//!
//! Ranges are `(start, length)` in bytes (the shape `Arena::unchanged_since` takes); a zero length is nothing.

use super::issue::allwhy::what_if::wifcomp::{Check, ProofTrace};
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

mod mapchange;
pub use mapchange::Pruned;
#[path = "copyfresh_label.rs"]
mod label;
pub use label::MISSES_MAX;

/// The named refusal: the copy's ranges have no event source that proves a rewrite would be seen.
pub const UNPROVEN: &str = "live_copy_freshness_unproven";

/// The most intervals kept between two drops (a drop raises the floor; see the module text).
pub const EVENTS_MAX: usize = 1 << 16;

/// What kind of range a copy was made of, which decides what proves it fresh.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Basis {
    /// Every range is in read-only pages of the memory map when the copy was made (the caller checked the map).
    ReadOnlyPages,
    /// Some range is writable by the game's own code: no event source exists for it.
    WritablePages,
}

/// A source of invalidation events. There is no write-watch member (owner's yes needed, see the module text).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    /// The port's own writes into guest memory (kernel read path, archive read).
    PortWrites,
    /// A change of the page protection or of the mapping of a range (the memory map's own changes).
    ProtectionChanges,
}

impl Source {
    fn bit(self) -> u8 {
        match self {
            Source::PortWrites => 1,
            Source::ProtectionChanges => 2,
        }
    }
}

/// The sources a basis needs, all wired; None: no source exists for this basis (always [`UNPROVEN`]).
pub fn sources_of(basis: Basis) -> Option<&'static [Source]> {
    match basis {
        Basis::ReadOnlyPages => Some(&[Source::PortWrites, Source::ProtectionChanges]),
        Basis::WritablePages => None,
    }
}

/// What an invalidation event says happened.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Event {
    PortWrite,
    ProtectionChange,
    /// The game's own streaming code finished a texture chunk: its range holds the chunk's final data now
    /// (`streamnote::chunk_done`, the title's `CTexture::SetCurrentStreamingChunk` site). It invalidates; it proves nothing
    /// about a rewrite that raised no event.
    StreamChunk,
}

/// What the event log says of the events after a cursor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Since {
    /// Every event after the cursor, as `[start, end)` guest ranges in event order, and the newest event number they reach.
    Ranges(Vec<(u64, u64)>, u64),
    /// Events after the cursor were dropped (the log overflowed or `invalidate_all`): nothing says which ranges they named.
    Lost(u64),
}

/// Why a copy must be rebuilt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cause {
    /// An event rewrote part of one of its ranges after its stamp.
    Event,
    /// Events were dropped (the map overflowed or `invalidate_all`) after its stamp: nothing proves it.
    EventsDropped,
    /// Its ranges were read-only when made and no longer are.
    Protection,
    /// No wired event source covers it: the named refusal [`UNPROVEN`].
    Unproven,
    /// No such copy in the table (never made or released).
    NoCopy,
}

impl Cause {
    /// The name that goes on a status row; [`Cause::Unproven`] is the refusal's name.
    pub fn name(self) -> &'static str {
        match self {
            Cause::Event => "copy_rebuilt_event",
            Cause::EventsDropped => "copy_rebuilt_events_dropped",
            Cause::Protection => "copy_rebuilt_protection",
            Cause::Unproven => UNPROVEN,
            Cause::NoCopy => "copy_not_held",
        }
    }
}

/// The answer for one reuse.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    /// An event source proves none of the ranges was rewritten since the stamp: the copy may be used again.
    Fresh,
    /// The copy is not used again; the caller rebuilds it from the current memory.
    Rebuild(Cause),
}

/// A copy's handle in the table.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CopyId(u64);

struct Copy {
    ranges: Box<[(u64, u64)]>,
    stamp: u64,
    basis: Basis,
    /// A label-class write the table skipped (no held copy covered it then) may have touched it between its stamp and its
    /// registration (`label.rs`): it is stale from the start.
    gap: bool,
}

#[derive(Default)]
struct Counts {
    events: u64,
    port_writes: u64,
    protection_changes: u64,
    stream_chunks: u64,
    inserts: u64,
    lookups: u64,
    fresh: u64,
    rebuilt_event: u64,
    rebuilt_dropped: u64,
    rebuilt_protection: u64,
    unproven: u64,
    drops: u64,
    copies_made: u64,
}

struct Inner {
    /// Sources wired to this table (bits of [`Source::bit`]).
    wired: u8,
    /// The newest event number handed out.
    seq: u64,
    /// Events numbered up to here were dropped: a stamp below it proves nothing.
    floor: u64,
    /// Disjoint intervals: start -> (end, the number of the newest event over it).
    map: BTreeMap<u64, (u64, u64)>,
    limit: usize,
    /// The newest events in order (`seq`, start, end), at most `limit`: what a consumer with a cursor reads.
    log: VecDeque<(u64, u64, u64)>,
    /// Events numbered up to here are not in the log: a cursor below it is [`Since::Lost`].
    log_floor: u64,
    copies: HashMap<u64, Copy>,
    next_id: u64,
    n: Counts,
    /// The holders of copies and what the prune has removed (`mapchange`).
    prune: mapchange::Prune,
    /// The granules held copies cover and the label writes that missed them (`label.rs`).
    holds: label::Holds,
}

/// The table of copies and the events that invalidate them.
pub struct Freshness {
    inner: Mutex<Inner>,
    /// The newest event number, readable without the lock (a consumer's one-load test for news).
    latest: AtomicU64,
}

fn end_of(start: u64, len: u64) -> u64 {
    start.saturating_add(len)
}

impl Inner {
    fn insert(&mut self, a: u64, b: u64, seq: u64) {
        // Everything the new interval touches: the one that starts before it and reaches in, and those that start inside.
        let mut hit: Vec<(u64, (u64, u64))> = Vec::new();
        if let Some((&s, &v)) = self.map.range(..a).next_back() {
            if v.0 > a {
                hit.push((s, v));
            }
        }
        hit.extend(self.map.range(a..b).map(|(&s, &v)| (s, v)));
        for &(s, (e, q)) in &hit {
            self.map.remove(&s);
            // The parts outside the new interval keep their own (older) number.
            if s < a {
                self.map.insert(s, (a, q));
            }
            if e > b {
                self.map.insert(b, (e, q));
            }
        }
        self.map.insert(a, (b, seq));
        self.n.inserts += 1;
        if self.map.len() > self.limit {
            // Safe drop: every copy stamped before this point is rebuilt once.
            self.map.clear();
            self.floor = self.seq;
            self.n.drops += 1;
        }
    }

    /// Whether an interval over any of `ranges` is newer than `stamp` (one lookup per range).
    fn newer(&self, ranges: &[(u64, u64)], stamp: u64) -> bool {
        ranges.iter().filter(|r| r.1 > 0).any(|&(start, len)| {
            let end = end_of(start, len);
            let before = self.map.range(..start).next_back().is_some_and(|(_, &(e, q))| e > start && q > stamp);
            before || self.map.range(start..end).any(|(_, &(_, q))| q > stamp)
        })
    }

    fn verdict<const OBSERVE: bool>(
        &mut self, ranges: &[(u64, u64)], stamp: u64, basis: Basis,
        still_read_only: &dyn Fn(&[(u64, u64)]) -> bool, proof: &mut ProofTrace<'_, OBSERVE>,
    ) -> Verdict {
        self.n.lookups += 1;
        let wired = sources_of(basis).is_some_and(|need| need.iter().all(|s| self.wired & s.bit() != 0));
        if !proof.check(Check::HeldCopySources, 0, 0, wired, UNPROVEN) {
            self.n.unproven += 1;
            return Verdict::Rebuild(Cause::Unproven);
        }
        let history = stamp >= self.floor && stamp >= self.prune.to;
        if !proof.check(Check::HeldCopyHistory, 0, 0, history, Cause::EventsDropped.name()) {
            // (Events up to `prune.to` were pruned as no holder's copy could be named by them: a reader that is none of the
            // holders and is older than that cannot be told, the safe side.)
            self.n.rebuilt_dropped += 1;
            return Verdict::Rebuild(Cause::EventsDropped);
        }
        let unchanged = !self.newer(ranges, stamp);
        if !proof.check(Check::HeldCopyChanged, 0, 0, unchanged, Cause::Event.name()) {
            self.n.rebuilt_event += 1;
            return Verdict::Rebuild(Cause::Event);
        }
        if basis == Basis::ReadOnlyPages
            && !proof.check(Check::HeldCopyProtection, 0, 0, still_read_only(ranges), Cause::Protection.name())
        {
            self.n.rebuilt_protection += 1;
            return Verdict::Rebuild(Cause::Protection);
        }
        self.n.fresh += 1;
        Verdict::Fresh
    }
}

impl Freshness {
    /// A table with no source wired: every copy is unproven until [`Freshness::wire`] names its sources.
    pub fn new() -> Self {
        Self::with_limit(EVENTS_MAX)
    }

    pub fn with_limit(limit: usize) -> Self {
        Freshness { inner: Mutex::new(Inner { wired: 0, seq: 0, floor: 0, map: BTreeMap::new(), limit: limit.max(1), log: VecDeque::new(), log_floor: 0, copies: HashMap::new(), next_id: 1, n: Counts::default(), prune: Default::default(), holds: label::Holds::default() }), latest: AtomicU64::new(0) }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Declares that every event of `source` reaches this table (a call site that does not call [`Freshness::invalidate`]
    /// for each such event must not wire it).
    pub fn wire(&self, source: Source) {
        self.lock().wired |= source.bit();
    }

    pub fn is_wired(&self, source: Source) -> bool {
        self.lock().wired & source.bit() != 0
    }

    /// The stamp a reader takes BEFORE its first read of guest memory.
    pub fn stamp(&self) -> u64 {
        self.lock().seq
    }

    /// An event rewrote guest `[base, base + len)`: copies over it are stale from now on. One range insert.
    pub fn invalidate(&self, base: u64, len: u64, event: Event) {
        if len == 0 {
            return;
        }
        let mut g = self.lock();
        self.event_locked(&mut g, base, len, event);
    }

    /// The event itself, with the lock held (`invalidate`, and a label write that hit a held copy).
    fn event_locked(&self, g: &mut Inner, base: u64, len: u64, event: Event) {
        g.seq += 1;
        let seq = g.seq;
        g.n.events += 1;
        match event {
            Event::PortWrite => g.n.port_writes += 1,
            Event::ProtectionChange => g.n.protection_changes += 1,
            Event::StreamChunk => g.n.stream_chunks += 1,
        }
        let end = end_of(base, len);
        g.insert(base, end, seq);
        g.log.push_back((seq, base, end));
        if g.log.len() > g.limit {
            if let Some((q, _, _)) = g.log.pop_front() {
                g.log_floor = q;
            }
        }
        self.latest.store(seq, Ordering::Release);
    }

    /// The newest event number, without the lock: a consumer whose cursor equals it has no news.
    pub fn latest(&self) -> u64 {
        self.latest.load(Ordering::Acquire)
    }

    /// The events after `cursor` (an event number a consumer saw before), in order, for a consumer that retires what they name
    /// (`streamnote::Cursor`). `O(log n + k)` for `k` events; the log is bounded, a cursor older than its oldest entry is
    /// [`Since::Lost`].
    pub fn events_since(&self, cursor: u64) -> Since {
        let g = self.lock();
        if cursor < g.log_floor {
            return Since::Lost(g.seq);
        }
        let from = g.log.partition_point(|e| e.0 <= cursor);
        Since::Ranges(g.log.iter().skip(from).map(|&(_, a, b)| (a, b)).collect(), g.seq)
    }

    /// Every held copy is stale (the whole memory map changed): the floor rises, the map is dropped.
    pub fn invalidate_all(&self) {
        let mut g = self.lock();
        g.seq += 1;
        g.floor = g.seq;
        g.map.clear();
        g.log.clear();
        g.log_floor = g.seq;
        g.n.events += 1;
        g.n.drops += 1;
        self.latest.store(g.seq, Ordering::Release);
    }

    /// Whether an event rewrote any of `ranges` after `stamp`, with no regard to what proves what (the raw event query).
    pub fn changed_since(&self, ranges: &[(u64, u64)], stamp: u64) -> bool {
        let g = self.lock();
        stamp < g.floor || stamp < g.prune.to || g.newer(ranges, stamp)
    }

    /// Exact intersections with newer events, in address order. `None` means
    /// that the table lost its history and the entire range is unproven.
    pub(super) fn changed_parts(&self, lo: u64, hi: u64, stamp: u64) -> Option<Vec<(u64, u64)>> {
        if lo >= hi { return Some(Vec::new()) }
        let g = self.lock();
        if stamp < g.floor || stamp < g.prune.to {
            return None;
        }
        let first = g.map.range(..=lo).next_back().map_or(lo, |(&s, _)| s);
        Some(g.map.range(first..hi).filter_map(|(&s, &(e, q))| {
            (lo < e && q > stamp).then_some((lo.max(s), hi.min(e)))
        }).collect())
    }

    /// Records a copy made of `ranges` after `stamp` was taken.
    /// The copy is held: label-class CPU writes over it are events too (`hold_copy` says at once whether one already missed it).
    pub fn insert_copy(&self, ranges: &[(u64, u64)], stamp: u64, basis: Basis) -> CopyId {
        self.hold_copy(ranges, stamp, basis).0
    }

    /// Forgets a copy (it was freed or replaced).
    pub fn release(&self, id: CopyId) {
        let mut g = self.lock();
        if let Some(c) = g.copies.remove(&id.0) {
            g.holds.remove(&c.ranges);
        }
    }

    pub fn held(&self) -> usize {
        self.lock().copies.len()
    }

    /// May the held copy be used again? `still_read_only` is asked only for a `ReadOnlyPages` copy that nothing else
    /// disproved, with the copy's ranges (the caller asks the memory map).
    pub fn reuse(&self, id: CopyId, still_read_only: &dyn Fn(&[(u64, u64)]) -> bool) -> Verdict {
        self.reuse_with(id, still_read_only, &mut ProofTrace::<false>(None))
    }

    // Replay owns saved versions in GpuArena. Only the held-copy test can
    // select the observer for these live-only predicates.
    fn reuse_with<const OBSERVE: bool>(
        &self, id: CopyId, still_read_only: &dyn Fn(&[(u64, u64)]) -> bool, proof: &mut ProofTrace<'_, OBSERVE>,
    ) -> Verdict {
        let mut g = self.lock();
        let found = g.copies.get(&id.0);
        proof.check(Check::HeldCopyPresent, 0, 0, found.is_some(), Cause::NoCopy.name());
        let Some(c) = found else {
            g.n.lookups += 1;
            return Verdict::Rebuild(Cause::NoCopy);
        };
        let (ranges, stamp, basis, gap) = (c.ranges.clone(), c.stamp, c.basis, c.gap);
        if !proof.check(Check::HeldCopyGap, 0, 0, !gap, Cause::Event.name()) {
            // A label write the table skipped may have touched it before it was held: the safe side (never fresh).
            g.n.lookups += 1;
            g.n.rebuilt_event += 1;
            return Verdict::Rebuild(Cause::Event);
        }
        g.verdict(&ranges, stamp, basis, still_read_only, proof)
    }

    /// The same answer for a reader that keeps its own `(ranges, stamp)` (the stage-decode memo: `Arena::unchanged_since`).
    pub fn unchanged_since(&self, ranges: &[(u64, u64)], stamp: u64, basis: Basis, still_read_only: &dyn Fn(&[(u64, u64)]) -> bool) -> Verdict {
        self.lock().verdict(ranges, stamp, basis, still_read_only, &mut ProofTrace::<false>(None))
    }

    /// The counts, for the `NFRAME LIVE` status row.
    pub fn row(&self) -> String {
        let g = self.lock();
        let n = &g.n;
        format!(
            "copy_fresh_events={} copy_fresh_port_writes={} copy_fresh_protection_changes={} copy_fresh_stream_chunks={} copy_fresh_inserts={} copy_fresh_lookups={} copy_fresh_reused={} copy_fresh_rebuilt_event={} copy_fresh_rebuilt_dropped={} copy_fresh_rebuilt_protection={} {UNPROVEN}={} copy_fresh_drops={} copy_fresh_copies_made={} copy_fresh_copies_held={} copy_fresh_intervals={} {} copy_fresh_label_hits={} copy_fresh_label_skipped={}",
            n.events,
            n.port_writes,
            n.protection_changes,
            n.stream_chunks,
            n.inserts,
            n.lookups,
            n.fresh,
            n.rebuilt_event,
            n.rebuilt_dropped,
            n.rebuilt_protection,
            n.unproven,
            n.drops,
            n.copies_made,
            g.copies.len(),
            g.map.len(),
            g.prune.row(),
            g.holds.hits,
            g.holds.skipped
        )
    }

    /// `(inserts, lookups)`: the cost counters the cost test reads.
    pub fn cost(&self) -> (u64, u64) {
        let g = self.lock();
        (g.n.inserts, g.n.lookups)
    }
}

impl Default for Freshness {
    fn default() -> Self {
        Self::new()
    }
}

/// The engine's table. The port's own write sites are wired to it (see [`note_port_write`]) and so is the memory map: every
/// change of it reaches `mem::bump_gen`, which calls [`note_protection_change`] (the list test `mem::mapsites` names the change
/// sites and checks each reaches it). Writable copies are unproven always: no source exists for them.
pub fn global() -> &'static Freshness {
    static G: OnceLock<Freshness> = OnceLock::new();
    G.get_or_init(|| {
        let f = Freshness::new();
        f.wire(Source::PortWrites);
        f.wire(Source::ProtectionChanges);
        f
    })
}

/// Invalidates held copies when a completed or possibly partial port write
/// reaches guest `[base, base + len)`. The kernel fill path can also publish
/// exact completed bytes to the allocation's write history.
pub fn note_port_write(base: u64, len: u64) {
    global().invalidate(base, len, Event::PortWrite);
}

/// The memory map changed the protection or the mapping of guest `[base, base + len)` (`mem::bump_gen`, once per call, after the
/// change for a map or a protect and before the pages go for an unmap). The table's lock is a leaf: nothing under it takes the
/// memory manager's lock, and a `still_read_only` callback given to [`Freshness::reuse`] must not either (the memory manager
/// calls this with its lock held).
pub fn note_protection_change(base: u64, len: u64) {
    global().invalidate(base, len, Event::ProtectionChange);
}

#[cfg(test)]
mod tests {
    use super::*;

    const RO: &dyn Fn(&[(u64, u64)]) -> bool = &|_| true;

    fn ready() -> Freshness {
        let f = Freshness::new();
        f.wire(Source::PortWrites);
        f.wire(Source::ProtectionChanges);
        f
    }

    fn made(f: &Freshness, ranges: &[(u64, u64)], basis: Basis) -> CopyId {
        let s = f.stamp();
        f.insert_copy(ranges, s, basis)
    }

    /// Where the change matters: an event over a held range makes the next use rebuild.
    #[test]
    fn observations_match_held_copy_reuse_for_each_rebuild_cause() {
        use super::super::issue::allwhy::what_if::Outcome;

        for (step, rule, cause) in [
            (0, Check::HeldCopyPresent, Cause::NoCopy),
            (1, Check::HeldCopyGap, Cause::Event),
            (2, Check::HeldCopySources, Cause::Unproven),
            (3, Check::HeldCopyHistory, Cause::EventsDropped),
            (4, Check::HeldCopyChanged, Cause::Event),
            (5, Check::HeldCopyProtection, Cause::Protection),
        ] {
            let rig = || {
                let f = if step == 2 { Freshness::new() } else { ready() };
                let stamp = f.stamp();
                let range = [(0x1000, 8)];
                (f, stamp, range)
            };
            for pass in [false, true] {
                let (f, stamp, range) = rig();
                if !pass && step == 1 {
                    assert!(!f.invalidate_label(range[0].0, 4, Event::PortWrite));
                }
                let id = f.insert_copy(&range, stamp, Basis::ReadOnlyPages);
                let still_read_only = |_: &[(u64, u64)]| pass || step != 5;
                match (step, pass) {
                    (0, false) => f.release(id),
                    (2, true) => {
                        f.wire(Source::PortWrites);
                        f.wire(Source::ProtectionChanges);
                    }
                    (3, false) => f.invalidate_all(),
                    (4, false) => f.invalidate(range[0].0 + 7, 1, Event::PortWrite),
                    (4, true) => f.invalidate(range[0].0 + 8, 1, Event::PortWrite),
                    _ => {}
                }
                let mut visits = Vec::new();
                let answer = f.reuse_with(id, &still_read_only, &mut ProofTrace::<true>(Some(&mut visits)));
                assert_eq!(answer, f.reuse(id, &still_read_only));
                assert_eq!(answer, if pass { Verdict::Fresh } else { Verdict::Rebuild(cause) });
                assert!(visits.iter().any(|v| v.matches(rule, Outcome::Exact(pass))), "{rule:?}, {pass}");
            }
        }
    }

    #[test]
    fn an_event_over_a_held_range_makes_the_next_use_rebuild() {
        let f = ready();
        let id = made(&f, &[(0x10_0000, 0x4000)], Basis::ReadOnlyPages);
        assert_eq!(f.reuse(id, RO), Verdict::Fresh);
        // One byte inside the range.
        f.invalidate(0x10_2000, 1, Event::PortWrite);
        assert_eq!(f.reuse(id, RO), Verdict::Rebuild(Cause::Event));
        // A copy made after the event is fresh again; the old one stays stale.
        let again = made(&f, &[(0x10_0000, 0x4000)], Basis::ReadOnlyPages);
        assert_eq!(f.reuse(again, RO), Verdict::Fresh);
        assert_eq!(f.reuse(id, RO), Verdict::Rebuild(Cause::Event));
    }

    /// Every way an event can meet a range: inside, covering, from before, from after, touching ends (half open).
    #[test]
    fn events_meet_a_range_at_every_edge_and_only_where_they_overlap() {
        // (event start, event len, overlaps [0x1000, 0x2000))
        let cases: &[(u64, u64, bool)] = &[
            (0x1000, 0x1000, true),
            (0x1800, 0x10, true),
            (0x0, 0x10_0000, true),
            (0x0800, 0x0801, true),   // ends one byte inside
            (0x0800, 0x0800, false),  // ends exactly at the start
            (0x1fff, 0x10, true),     // starts on the last byte
            (0x2000, 0x1000, false),  // starts exactly at the end
            (0x4000, 0x10, false),
            (0x0, 0x10, false),
            (u64::MAX - 0x10, 0x100, false), // reaches past the address space: saturates, no wrap onto the low range
        ];
        for &(s, l, hit) in cases {
            let f = ready();
            let id = made(&f, &[(0x1000, 0x1000)], Basis::ReadOnlyPages);
            f.invalidate(s, l, Event::PortWrite);
            let want = if hit { Verdict::Rebuild(Cause::Event) } else { Verdict::Fresh };
            assert_eq!(f.reuse(id, RO), want, "event {s:#x}+{l:#x}");
            // The protection event meets a range the same way.
            let f = ready();
            let id = made(&f, &[(0x1000, 0x1000)], Basis::ReadOnlyPages);
            f.invalidate(s, l, Event::ProtectionChange);
            assert_eq!(f.reuse(id, RO), want, "protection event {s:#x}+{l:#x}");
        }
    }

    /// Must change nothing: events elsewhere, a zero-length event and a copy of nothing leave a held copy fresh, and no
    /// event is numbered for a zero-length one.
    #[test]
    fn a_range_no_event_touched_is_reused() {
        let f = ready();
        let id = made(&f, &[(0x1000, 0x1000), (0x9000, 0x100)], Basis::ReadOnlyPages);
        f.invalidate(0x5000, 0x1000, Event::PortWrite);
        f.invalidate(0x2000, 0x1000, Event::PortWrite);
        f.invalidate(0x1500, 0, Event::PortWrite);
        f.invalidate(0x9100, 0x10, Event::ProtectionChange);
        for _ in 0..3 {
            assert_eq!(f.reuse(id, RO), Verdict::Fresh);
        }
        let seq = f.stamp();
        f.invalidate(0, 0, Event::PortWrite);
        assert_eq!(f.stamp(), seq, "a zero-length event is no event");
        // Any one of two ranges is enough to make the copy stale.
        f.invalidate(0x90ff, 1, Event::PortWrite);
        assert_eq!(f.reuse(id, RO), Verdict::Rebuild(Cause::Event));
        // A copy of no bytes has nothing to be rewritten.
        let none = made(&f, &[(0x1000, 0)], Basis::ReadOnlyPages);
        f.invalidate(0x1000, 0x100, Event::PortWrite);
        assert_eq!(f.reuse(none, RO), Verdict::Fresh);
    }

    /// Writable ranges (the game's own code rewrites them with no signal) have no source: the named refusal, with no event,
    /// with events elsewhere, and with every source wired.
    #[test]
    fn a_range_with_no_event_source_names_the_unproven_refusal() {
        assert_eq!(UNPROVEN, "live_copy_freshness_unproven");
        assert_eq!(Cause::Unproven.name(), UNPROVEN);
        assert!(sources_of(Basis::WritablePages).is_none());
        let f = ready();
        let id = made(&f, &[(0x20_0000, 0x8000)], Basis::WritablePages);
        assert_eq!(f.reuse(id, RO), Verdict::Rebuild(Cause::Unproven));
        f.invalidate(0x9000_0000, 0x10, Event::PortWrite);
        assert_eq!(f.reuse(id, RO), Verdict::Rebuild(Cause::Unproven));
        // The memo-style call names it as well.
        let s = f.stamp();
        assert_eq!(f.unchanged_since(&[(0x20_0000, 0x10)], s, Basis::WritablePages, RO), Verdict::Rebuild(Cause::Unproven));
        assert!(f.row().contains("live_copy_freshness_unproven=3"), "{}", f.row());
    }

    /// A read-only copy is unproven until every source it needs is wired: no source, only the port's, only protection.
    #[test]
    fn a_read_only_copy_needs_every_source_wired() {
        let f = Freshness::new();
        let id = made(&f, &[(0x1000, 0x1000)], Basis::ReadOnlyPages);
        assert_eq!(f.reuse(id, RO), Verdict::Rebuild(Cause::Unproven));
        f.wire(Source::PortWrites);
        assert!(f.is_wired(Source::PortWrites) && !f.is_wired(Source::ProtectionChanges));
        assert_eq!(f.reuse(id, RO), Verdict::Rebuild(Cause::Unproven));
        f.wire(Source::ProtectionChanges);
        assert_eq!(f.reuse(id, RO), Verdict::Fresh);
        let g = Freshness::new();
        g.wire(Source::ProtectionChanges);
        let id = made(&g, &[(0x1000, 0x1000)], Basis::ReadOnlyPages);
        assert_eq!(g.reuse(id, RO), Verdict::Rebuild(Cause::Unproven));
    }

    /// The protection answer is asked only when it matters, with the copy's ranges.
    #[test]
    fn a_read_only_copy_whose_pages_became_writable_rebuilds() {
        let f = ready();
        let id = made(&f, &[(0x1000, 0x1000), (0x8000, 0x10)], Basis::ReadOnlyPages);
        let asked = std::cell::RefCell::new(Vec::new());
        let no = |r: &[(u64, u64)]| {
            asked.borrow_mut().push(r.to_vec());
            false
        };
        assert_eq!(f.reuse(id, &no), Verdict::Rebuild(Cause::Protection));
        assert_eq!(asked.borrow().as_slice(), &[vec![(0x1000, 0x1000), (0x8000, 0x10)]]);
        // An event decides first: the map is not asked.
        f.invalidate(0x1000, 1, Event::PortWrite);
        assert_eq!(f.reuse(id, &no), Verdict::Rebuild(Cause::Event));
        assert_eq!(asked.borrow().len(), 1);
        // An unproven copy does not ask either.
        let w = made(&f, &[(0x1000, 0x10)], Basis::WritablePages);
        assert_eq!(f.reuse(w, &no), Verdict::Rebuild(Cause::Unproven));
        assert_eq!(asked.borrow().len(), 1);
    }

    /// The stamp is taken before the read: an event after it makes the copy stale even if the copy is registered later; an
    /// event before it does not.
    #[test]
    fn the_stamp_is_taken_before_the_read() {
        let f = ready();
        f.invalidate(0x1000, 0x1000, Event::PortWrite); // before the stamp
        let s = f.stamp();
        f.invalidate(0x1000, 0x10, Event::PortWrite); // between the stamp and the registration
        let id = f.insert_copy(&[(0x1000, 0x1000)], s, Basis::ReadOnlyPages);
        assert_eq!(f.reuse(id, RO), Verdict::Rebuild(Cause::Event));
        let s2 = f.stamp();
        let id2 = f.insert_copy(&[(0x1000, 0x1000)], s2, Basis::ReadOnlyPages);
        assert_eq!(f.reuse(id2, RO), Verdict::Fresh);
        assert!(f.changed_since(&[(0x1000, 1)], s) && !f.changed_since(&[(0x1000, 1)], s2));
    }

    /// Made-up port event ranges, in the order a boot gives them (a long read, then many small ones, overlapping, nested):
    /// the table agrees with a plain list of events checked one by one.
    #[test]
    fn made_up_port_event_ranges_agree_with_a_plain_model() {
        let mut x: u64 = 0x2545_f491_4f6c_dd1d;
        let mut next = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        let f = ready();
        let mut model: Vec<(u64, u64, u64)> = Vec::new(); // (start, end, seq)
        let mut copies: Vec<(CopyId, Vec<(u64, u64)>, u64)> = Vec::new();
        for step in 0..3000u64 {
            let a = next() % 0x4_0000;
            let len = match next() % 4 {
                0 => next() % 0x20,
                1 => next() % 0x1000,
                2 => next() % 0x2_0000,
                _ => 1,
            };
            if step % 3 == 0 {
                let ranges = vec![(next() % 0x4_0000, 1 + next() % 0x800), (next() % 0x4_0000, 1 + next() % 0x40)];
                let s = f.stamp();
                copies.push((f.insert_copy(&ranges, s, Basis::ReadOnlyPages), ranges, s));
            } else {
                f.invalidate(a, len, Event::PortWrite);
                if len > 0 {
                    model.push((a, a + len, f.stamp()));
                }
            }
            if step % 50 == 0 {
                for (id, ranges, stamp) in &copies {
                    let stale = model.iter().any(|&(s, e, q)| q > *stamp && ranges.iter().any(|&(rs, rl)| rs < e && s < rs + rl));
                    let want = if stale { Verdict::Rebuild(Cause::Event) } else { Verdict::Fresh };
                    assert_eq!(f.reuse(*id, RO), want, "step {step}");
                }
            }
        }
    }

    /// Cost: one lookup per reuse, one insert per event, none for a stamp, a registration or any number of flips.
    #[test]
    fn cost_is_one_lookup_per_reuse_and_one_insert_per_invalidation() {
        let f = ready();
        assert_eq!(f.cost(), (0, 0));
        let ids: Vec<CopyId> = (0..16u64).map(|i| made(&f, &[(0x10_0000 + i * 0x1_0000, 0x8000)], Basis::ReadOnlyPages)).collect();
        assert_eq!(f.cost(), (0, 0), "stamps and registrations are free of lookups and inserts");
        // Any number of flips pass: there is no per-flip entry point, so nothing counts. Reusing every copy once is 16 lookups.
        for id in &ids {
            assert_eq!(f.reuse(*id, RO), Verdict::Fresh);
        }
        assert_eq!(f.cost(), (0, 16));
        // Three events: three inserts, no lookup.
        f.invalidate(0x10_0000, 0x10, Event::PortWrite);
        f.invalidate(0x30_0000, 0x10, Event::PortWrite);
        f.invalidate(0x30_0000, 0x1_0000, Event::ProtectionChange);
        assert_eq!(f.cost(), (3, 16));
        // An event that is no event costs nothing; an unknown copy is one lookup.
        f.invalidate(0x10_0000, 0, Event::PortWrite);
        f.release(ids[0]);
        assert_eq!(f.reuse(ids[0], RO), Verdict::Rebuild(Cause::NoCopy));
        assert_eq!(f.cost(), (3, 17));
        assert_eq!(f.held(), 15);
    }

    /// No key on an address, a page size or a hash: the same layout at a low base, at a high base and across a page edge
    /// gives the same answers.
    #[test]
    fn verdicts_do_not_depend_on_where_the_ranges_are() {
        let run = |base: u64| {
            let f = ready();
            let a = made(&f, &[(base, 0x100)], Basis::ReadOnlyPages);
            let b = made(&f, &[(base + 0xf80, 0x100)], Basis::ReadOnlyPages); // crosses a 4 KiB edge
            let c = made(&f, &[(base + 0x2000, 0x10)], Basis::WritablePages);
            f.invalidate(base + 0x10, 4, Event::PortWrite);
            f.invalidate(base + 0x1000, 1, Event::ProtectionChange); // the page edge byte of b
            [f.reuse(a, RO), f.reuse(b, RO), f.reuse(c, RO)]
        };
        let want = [Verdict::Rebuild(Cause::Event), Verdict::Rebuild(Cause::Event), Verdict::Rebuild(Cause::Unproven)];
        for base in [0u64, 0x1000, 0x10_0000, 0x7fff_0000_0000, 0x2_0000_0f00] {
            assert_eq!(run(base), want, "base {base:#x}");
        }
        // The clean side: an event at the same offsets in another place changes nothing.
        let f = ready();
        let a = made(&f, &[(0x7fff_0000_0000, 0x100)], Basis::ReadOnlyPages);
        f.invalidate(0x1010, 4, Event::PortWrite);
        assert_eq!(f.reuse(a, RO), Verdict::Fresh);
    }

    /// Bounded memory: past the limit the map is dropped and every older copy rebuilds once (the safe side); a copy made
    /// after is judged on new events only.
    #[test]
    fn overflow_drops_events_and_rebuilds_older_copies_once() {
        let f = Freshness::with_limit(4);
        f.wire(Source::PortWrites);
        f.wire(Source::ProtectionChanges);
        let old = made(&f, &[(0xf0_0000, 0x10)], Basis::ReadOnlyPages);
        for i in 0..4u64 {
            f.invalidate(i * 0x1000, 0x10, Event::PortWrite);
        }
        assert_eq!(f.reuse(old, RO), Verdict::Fresh, "four intervals fit");
        f.invalidate(0x9000, 0x10, Event::PortWrite);
        assert!(f.row().contains("copy_fresh_intervals=0") && f.row().contains("copy_fresh_drops=1"), "{}", f.row());
        assert_eq!(f.reuse(old, RO), Verdict::Rebuild(Cause::EventsDropped));
        let new = made(&f, &[(0xf0_0000, 0x10)], Basis::ReadOnlyPages);
        assert_eq!(f.reuse(new, RO), Verdict::Fresh);
        f.invalidate(0xf0_0000, 1, Event::PortWrite);
        assert_eq!(f.reuse(new, RO), Verdict::Rebuild(Cause::Event));
        // The whole map changed.
        let g = ready();
        let id = made(&g, &[(0x5000, 0x10)], Basis::ReadOnlyPages);
        g.invalidate_all();
        assert_eq!(g.reuse(id, RO), Verdict::Rebuild(Cause::EventsDropped));
        assert!(g.changed_since(&[(0x5000, 1)], 0));
    }

    /// A newer event over part of an older one splits it; each part keeps the number that is right for it.
    #[test]
    fn a_newer_event_overwrites_only_its_own_part_of_an_older_one() {
        let f = ready();
        f.invalidate(0x1000, 0x4000, Event::PortWrite); // event 1
        let s = f.stamp();
        let early = f.insert_copy(&[(0x1000, 0x4000)], 0, Basis::ReadOnlyPages);
        let late_mid = f.insert_copy(&[(0x2000, 0x1000)], s, Basis::ReadOnlyPages);
        let late_ends = f.insert_copy(&[(0x1000, 0x100), (0x4f00, 0x100)], s, Basis::ReadOnlyPages);
        f.invalidate(0x2800, 0x100, Event::PortWrite); // event 2, inside event 1
        assert_eq!(f.reuse(early, RO), Verdict::Rebuild(Cause::Event));
        assert_eq!(f.reuse(late_mid, RO), Verdict::Rebuild(Cause::Event));
        assert_eq!(f.reuse(late_ends, RO), Verdict::Fresh, "the parts event 1 left alone are still event 1 only");
        assert!(f.row().contains("copy_fresh_intervals=3"), "{}", f.row());
    }

    /// The memo-style call, with the reader's own ranges and stamp, answers like the table.
    #[test]
    fn the_memo_style_call_answers_like_the_table() {
        let f = ready();
        let ranges = [(0x4000u64, 0x40u64), (0x8000, 0x10)];
        let s = f.stamp();
        assert_eq!(f.unchanged_since(&ranges, s, Basis::ReadOnlyPages, RO), Verdict::Fresh);
        f.invalidate(0x8008, 2, Event::PortWrite);
        assert_eq!(f.unchanged_since(&ranges, s, Basis::ReadOnlyPages, RO), Verdict::Rebuild(Cause::Event));
        assert_eq!(f.unchanged_since(&[], s, Basis::ReadOnlyPages, RO), Verdict::Fresh);
    }

    /// The status names.
    #[test]
    fn rebuild_causes_have_distinct_names_and_the_row_counts_them() {
        let names = [Cause::Event, Cause::EventsDropped, Cause::Protection, Cause::Unproven, Cause::NoCopy].map(Cause::name);
        let mut sorted = names.to_vec();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), 5);
        let f = ready();
        let id = made(&f, &[(0x1000, 0x10)], Basis::ReadOnlyPages);
        f.reuse(id, RO);
        f.invalidate(0x1000, 1, Event::PortWrite);
        f.reuse(id, RO);
        f.invalidate(0x1000, 1, Event::ProtectionChange);
        let r = f.row();
        for want in ["copy_fresh_events=2", "copy_fresh_port_writes=1", "copy_fresh_protection_changes=1", "copy_fresh_reused=1", "copy_fresh_rebuilt_event=1", "copy_fresh_copies_held=1"] {
            assert!(r.contains(want), "{want} in {r}");
        }
    }

    /// The port's write sites reach the engine's table whatever the write-watch probe's switch says; the protection source
    /// is not wired until the memory map calls it, so a shipped read-only copy is unproven (and says so).
    #[test]
    fn the_port_write_site_feeds_the_engine_table_with_the_probe_off() {
        if !crate::mem::test_state::isolated(concat!(module_path!(), "::the_port_write_site_feeds_the_engine_table_with_the_probe_off")) {
            return;
        }
        let g = global();
        assert!(g.is_wired(Source::PortWrites));
        // A made-up range far from anything a real boot uses.
        let base = 0x6a00_0000_0000u64;
        let s = g.stamp();
        assert!(!g.changed_since(&[(base, 0x1000)], s));
        super::super::wwprobe::note_port_write(base + 0x10, 8);
        assert!(g.changed_since(&[(base, 0x1000)], s));
        assert!(!g.changed_since(&[(base + 0x1000, 0x1000)], s));
        // The probe's own accounting is unchanged by this: it is off unless the switch is set.
        if std::env::var_os(super::super::wwprobe::SWITCH).is_none() {
            assert!(!super::super::wwprobe::on());
        }
        // A copy over it, as the engine would register it, is judged by the engine's own wiring.
        let id = g.insert_copy(&[(base + 0x2000, 0x10)], g.stamp(), Basis::ReadOnlyPages);
        let wired = g.is_wired(Source::ProtectionChanges);
        let want = if wired { Verdict::Fresh } else { Verdict::Rebuild(Cause::Unproven) };
        assert_eq!(g.reuse(id, RO), want);
        let w = g.insert_copy(&[(base + 0x3000, 0x10)], g.stamp(), Basis::WritablePages);
        assert_eq!(g.reuse(w, RO), Verdict::Rebuild(Cause::Unproven));
        g.release(id);
        g.release(w);
    }
}
