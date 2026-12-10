//! Label-class CPU writes against the held-copy table (row `L1-trw-0014`; plan: the cheap negative check).
//!
//! The CP executor writes fence and label words with the CPU: a one-dword WRITE_DATA, a 64-bit pair, a COPY_DATA immediate, a
//! constant-destination DMA_DATA, the RELEASE_MEM data and timestamp words. About 180 of them a flip were measured on the graphics
//! queue alone, and nearly every one lands in a word no held copy was made from. A held copy of a rewritten word must still be
//! retired, so every such write is an event of the table at its real writer (`Host::note_cpu_label`); but an event is one interval
//! insert, one log append and one wake of every cursor, which a fence word does not earn. This module is the cheap question the
//! writer asks first: does any held copy cover this page?
//!
//! * A copy that is held ([`Freshness::hold`], or [`Freshness::insert_copy`]) puts every 4 KiB granule of its ranges into a
//!   reference-counted set (the granule only decides whether to ask for the insert; the event it makes names exactly the written
//!   bytes). A write whose granules are in no held copy is a MISS: it makes no event, no sequence number and no log entry, so no
//!   cursor sees news. A write over a held granule is a HIT and is the same event a bulk CPU write makes.
//! * A miss is remembered in a bounded ring with the event number it came after, so a copy that is registered AFTER such a write
//!   (its stamp was taken, its bytes read, and a label landed in between: the registration window) is told at registration whether
//!   a miss since its stamp may have touched it ([`Freshness::hold`]'s answer, `gap`): it is then stale, never fresh. A ring that has
//!   dropped misses numbered at or above the stamp says the same (the safe side). The ring is read once per copy, at registration.
//! * A copy of no known extent (no ranges) cannot be held: nothing says which writes touch it. That stays the named hole
//!   `live_copy_freshness_unproven`; a label write is not an event for it.
//!
//! Cost per label write: one lock; with no copy held a miss at once, else one hash lookup per granule the word touches (one for
//! a word that does not cross a granule); on a miss one ring slot (the newest slot is rewritten when the same word is written again; a full ring drops its oldest);
//! on a hit one interval insert, one log append and one atomic store (the same as a bulk write's event). Per registration: one hash
//! update per granule of the copy's ranges and one pass over the ring. Nothing per flip, per draw or per page of a flip.

use super::*;

/// The granule of the held-granule set, in address bits (4 KiB). A filter only: it never widens an event.
pub(super) const GRANULE_SHIFT: u32 = 12;

/// The most label misses kept (a bound on memory; past it the oldest are dropped and a copy registered with an older stamp is stale).
pub const MISSES_MAX: usize = 1 << 12;

/// A write that spans more granules than this is asked as a hit (a label-class word is eight bytes; anything longer is not one).
const SPAN_MAX: u64 = 16;

#[derive(Default)]
pub(super) struct Holds {
    /// Held granule -> the number of held copies that cover it.
    granules: HashMap<u64, u32>,
    /// Label writes no held copy covered, in order: `(event number they came after, start, end)`.
    misses: VecDeque<(u64, u64, u64)>,
    /// The newest event number among the misses the ring dropped (None: it dropped none).
    dropped_at: Option<u64>,
    pub(super) hits: u64,
    pub(super) skipped: u64,
}

fn span(a: u64, end: u64) -> (u64, u64) {
    (a >> GRANULE_SHIFT, end.saturating_sub(1).max(a) >> GRANULE_SHIFT)
}

impl Holds {
    pub(super) fn add(&mut self, ranges: &[(u64, u64)]) {
        for &(a, len) in ranges.iter().filter(|r| r.1 > 0) {
            let (p0, p1) = span(a, end_of(a, len));
            for p in p0..=p1 {
                *self.granules.entry(p).or_insert(0) += 1;
            }
        }
    }

    pub(super) fn remove(&mut self, ranges: &[(u64, u64)]) {
        for &(a, len) in ranges.iter().filter(|r| r.1 > 0) {
            let (p0, p1) = span(a, end_of(a, len));
            for p in p0..=p1 {
                if let Some(n) = self.granules.get_mut(&p) {
                    *n -= 1;
                    if *n == 0 {
                        self.granules.remove(&p);
                    }
                }
            }
        }
    }

    /// Whether any held copy covers a granule of `[a, end)`.
    fn covers(&self, a: u64, end: u64) -> bool {
        if self.granules.is_empty() {
            return false;
        }
        let (p0, p1) = span(a, end);
        p1 - p0 >= SPAN_MAX || (p0..=p1).any(|p| self.granules.contains_key(&p))
    }

    fn miss(&mut self, seq: u64, a: u64, end: u64) {
        self.skipped += 1;
        if let Some(last) = self.misses.back_mut() {
            if last.1 == a && last.2 == end {
                last.0 = seq;
                return;
            }
        }
        self.misses.push_back((seq, a, end));
        if self.misses.len() > MISSES_MAX {
            if let Some((q, _, _)) = self.misses.pop_front() {
                self.dropped_at = Some(self.dropped_at.map_or(q, |d| d.max(q)));
            }
        }
    }

    /// Whether a miss numbered at or above `stamp` may have touched `ranges`: one the ring holds over them, or any the ring dropped.
    pub(super) fn missed_since(&self, ranges: &[(u64, u64)], stamp: u64) -> bool {
        if self.dropped_at.is_some_and(|d| d >= stamp) {
            return true;
        }
        self.misses.iter().rev().take_while(|m| m.0 >= stamp).any(|&(_, a, b)| ranges.iter().filter(|r| r.1 > 0).any(|&(s, l)| s < b && a < end_of(s, l)))
    }

    pub(super) fn held_granules(&self) -> usize {
        self.granules.len()
    }
}

impl Freshness {
    /// A label-class CPU write rewrote guest `[base, base + len)`: an event only when a held copy covers a granule of it (a hit); else
    /// a miss, remembered for a copy still being registered. Returns whether an event was made. See the module text for the cost.
    pub fn invalidate_label(&self, base: u64, len: u64, event: Event) -> bool {
        if len == 0 {
            return false;
        }
        let mut g = self.lock();
        let end = end_of(base, len);
        if g.holds.covers(base, end) {
            g.holds.hits += 1;
            self.event_locked(&mut g, base, len, event);
            true
        } else {
            let seq = g.seq;
            g.holds.miss(seq, base, end);
            false
        }
    }

    /// The held copy `id` was judged at a flip and no event named its ranges since its stamp: its stamp is `now` from here (the store's own
    /// `Cursor::restamp`), so the table's prune (`mapchange.rs`) is not held back by a copy the store has already judged. A copy with stamp 0
    /// (no use saw it made) keeps it. Cost: one lock and one hash lookup per held copy, only under pressure (the flip's re-stamp pass).
    pub fn restamp_copy(&self, id: CopyId, now: u64) {
        let mut g = self.lock();
        if let Some(c) = g.copies.get_mut(&id.0).filter(|c| c.stamp != 0 && c.stamp < now) {
            c.stamp = now;
        }
    }

    /// Records a held copy of `ranges` made after `stamp` was taken (the stamp is taken BEFORE the first read of guest memory) and
    /// holds its granules, so later label writes over it are events. `gap` is true when a label write the table skipped since the
    /// stamp may have touched `ranges`: the copy is stale and the caller rebuilds it (never reuses it).
    pub fn hold_copy(&self, ranges: &[(u64, u64)], stamp: u64, basis: Basis) -> (CopyId, bool) {
        let mut g = self.lock();
        let gap = g.holds.missed_since(ranges, stamp);
        let id = g.next_id;
        g.next_id += 1;
        g.n.copies_made += 1;
        let kept: Box<[(u64, u64)]> = ranges.iter().copied().filter(|r| r.1 > 0).collect();
        g.holds.add(&kept);
        g.copies.insert(id, Copy { ranges: kept, stamp, basis, gap });
        (CopyId(id), gap)
    }

    /// `(hits, misses)` of label writes: events made, and writes no held copy covered.
    pub fn label_counts(&self) -> (u64, u64) {
        let g = self.lock();
        (g.holds.hits, g.holds.skipped)
    }

    /// The held granules (the size of the set a label write asks).
    pub fn held_granules(&self) -> usize {
        self.lock().holds.held_granules()
    }
}
