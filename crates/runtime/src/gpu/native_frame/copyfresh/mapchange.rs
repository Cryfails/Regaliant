//! Memory-map changes as table events, and the prune that keeps them bounded (rows L1-trw-0005 and L1-trw-0006).
//!
//! A native engine learns of a memory manager's change from the manager's own call, not by watching pages (owner D173). Every
//! guest mapping change is a call of `MemState::map`, `unmap_range_for` or `protect`; each reaches `mem::bump_gen`, which gives
//! the table one event per call ([`super::note_protection_change`]). A decommit, a recommit (fresh zeroed pages) and a rewrite
//! inside one flip are three events, so a held copy over them is retired at its next use (`images/fresh.rs`), not at the flip. A
//! split of one view with its contents kept (`split_at`, `section_split`) is not a call of those three and raises nothing.
//!
//! The prune (L1-trw-0006). The interval map holds one interval per distinct event range; past `EVENTS_MAX` it is dropped and
//! every held copy is rebuilt at once. An interval numbered at or below a copy's stamp can never make that copy stale (a copy is
//! stale only by an interval numbered ABOVE its stamp, `Freshness::changed_since`), so once every holder of copies has said, at its
//! flip, the oldest stamp it holds, intervals numbered at or below the oldest of all of them (and of the table's own copies) go.
//! * A holder is an image store ([`Freshness::hold`]); its value is the oldest stamp of the copies it holds, or the event number
//!   now when it holds none (a copy it makes later is stamped after that), and it is published at each of its flips
//!   ([`Freshness::publish`], which also prunes). A copy with stamp 0 (no use of the store saw it made) makes the value 0: nothing
//!   is pruned, and the copies are counted ([`Pruned::blocked`], `copy_fresh_unseen_held`).
//! * The prune never raises the drop floor: a reader that is none of the holders and is older than what was pruned is told to
//!   rebuild (`Prune::to`), the same safe answer a drop gives, but no holder's copy is ever among them.
//! * A held copy that no event named is judged fresh at each flip with the events up to the flip; the store may therefore take the
//!   flip's event number as its stamp (`images/fresh.rs`, only when the map is half full, [`Freshness::under_pressure`]): a copy
//!   that is long held and never named does not hold the prune back until the table drops.
//!
//! Cost: one insert per map call (nothing new per draw, dispatch or frame); per flip with news one prune: when the oldest stamp
//! did not advance nothing; else one pass over the intervals (at most `EVENTS_MAX`, normally tens).

use super::{Event, Freshness};
use std::collections::HashMap;

#[derive(Clone, Copy)]
struct Holder {
    /// The oldest stamp of the copies the holder holds (or the event number it last published with none held).
    oldest: u64,
    /// How many of its copies have stamp 0.
    unseen: u64,
}

/// The holders of copies and what the prune did (inside the table's lock).
#[derive(Default)]
pub(super) struct Prune {
    /// Intervals numbered at or below this were removed.
    pub(super) to: u64,
    holders: HashMap<u64, Holder>,
    next: u64,
    removed: u64,
    prunes: u64,
    blocked: u64,
}

impl Prune {
    pub(super) fn row(&self) -> String {
        format!(
            "copy_fresh_pruned_to={} copy_fresh_pruned_intervals={} copy_fresh_prunes={} copy_fresh_prune_blocked={} copy_fresh_unseen_held={} copy_fresh_holders={}",
            self.to,
            self.removed,
            self.prunes,
            self.blocked,
            self.holders.values().map(|h| h.unseen).sum::<u64>(),
            self.holders.len()
        )
    }
}

/// What one prune did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pruned {
    /// Intervals removed.
    pub removed: usize,
    /// Intervals numbered at or below this are gone (0: none).
    pub through: u64,
    /// A copy with stamp 0 is held by some holder: nothing was pruned (counted).
    pub blocked: bool,
}

impl Freshness {
    /// A map change `[start, end)` reached the table: [`Event::ProtectionChange`], numbered now (one insert).
    pub fn map_changed(&self, start: u64, end: u64) {
        self.invalidate(start, end.saturating_sub(start), Event::ProtectionChange);
    }

    /// A holder of copies is registered, with the event number now as its oldest stamp (a copy it makes later is stamped after
    /// this). Drop it with [`Freshness::unhold`].
    pub fn hold(&self) -> u64 {
        let mut g = self.lock();
        g.prune.next += 1;
        let id = g.prune.next;
        let oldest = g.seq;
        g.prune.holders.insert(id, Holder { oldest, unseen: 0 });
        id
    }

    /// A holder is gone (its copies with it).
    pub fn unhold(&self, id: u64) {
        self.lock().prune.holders.remove(&id);
    }

    /// A holder's flip: `oldest` is the oldest stamp among the copies it holds (None: it holds none), `unseen` how many of them
    /// have stamp 0. Prunes the intervals no holder's copy can be made stale by.
    pub fn publish(&self, id: u64, oldest: Option<u64>, unseen: u64) -> Pruned {
        let mut g = self.lock();
        let value = oldest.unwrap_or(g.seq).min(g.seq);
        if let Some(h) = g.prune.holders.get_mut(&id) {
            *h = Holder { oldest: value, unseen };
        }
        let mut through = g.seq;
        for h in g.prune.holders.values() {
            through = through.min(h.oldest);
        }
        for c in g.copies.values() {
            through = through.min(c.stamp);
        }
        let blocked = g.prune.holders.values().any(|h| h.unseen > 0);
        if blocked {
            g.prune.blocked += 1;
        }
        if through <= g.prune.to {
            return Pruned { removed: 0, through: g.prune.to, blocked };
        }
        let before = g.map.len();
        g.map.retain(|_, v| v.1 > through);
        let removed = before - g.map.len();
        g.prune.to = through;
        g.prune.prunes += 1;
        g.prune.removed += removed as u64;
        Pruned { removed, through, blocked }
    }

    /// The map is at least half full: the stores re-stamp their unnamed copies at the flip so the prune can reach them.
    pub fn under_pressure(&self) -> bool {
        let g = self.lock();
        g.map.len() >= g.limit / 2
    }

    /// Intervals numbered at or below this were pruned (0: none).
    pub fn pruned_to(&self) -> u64 {
        self.lock().prune.to
    }

    /// Events numbered up to here were dropped whole (the map reached its limit or `invalidate_all`): 0 when it never was.
    pub fn floor(&self) -> u64 {
        self.lock().floor
    }

    /// Whole-map drops so far (the limit reached).
    pub fn drops(&self) -> u64 {
        self.lock().n.drops
    }

    /// Intervals now in the map.
    pub fn intervals(&self) -> usize {
        self.lock().map.len()
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Basis, Cause, Source, Verdict};
    use super::*;

    const RO: &dyn Fn(&[(u64, u64)]) -> bool = &|_| true;

    fn ready() -> Freshness {
        let f = Freshness::new();
        f.wire(Source::PortWrites);
        f.wire(Source::ProtectionChanges);
        f
    }

    /// The table's own answer, as a reader with `stamp` over `ranges` would get it.
    fn verdict(f: &Freshness, ranges: &[(u64, u64)], stamp: u64) -> Verdict {
        f.unchanged_since(ranges, stamp, Basis::ReadOnlyPages, RO)
    }

    #[test]
    fn a_map_call_is_one_numbered_event_over_its_range_and_a_range_it_did_not_touch_is_reused() {
        let f = ready();
        let id = f.insert_copy(&[(0x10_0000, 0x1_0000)], f.stamp(), Basis::ReadOnlyPages);
        assert_eq!(f.reuse(id, RO), Verdict::Fresh);
        // Must change nothing: a map change elsewhere, one that ends exactly where the copy starts, one that starts where it ends.
        f.map_changed(0x20_0000, 0x21_0000);
        f.map_changed(0x0f_0000, 0x10_0000);
        f.map_changed(0x11_0000, 0x12_0000);
        f.map_changed(0x10_8000, 0x10_8000); // an empty range names nothing and is not numbered
        assert_eq!(f.reuse(id, RO), Verdict::Fresh);
        assert_eq!(f.row().matches("copy_fresh_protection_changes=3").count(), 1);
        // Where it matters: one byte of the copy.
        f.map_changed(0x10_ffff, 0x11_0000);
        assert_eq!(f.reuse(id, RO), Verdict::Rebuild(Cause::Event));
    }

    #[test]
    fn the_prune_keeps_every_interval_newer_than_the_oldest_stamp_and_drops_the_rest_and_no_verdict_at_or_above_it_changes() {
        // Five events over five distinct ranges, numbered 1..=5.
        let ranges: Vec<(u64, u64)> = (0..5u64).map(|i| (0x10_0000 + i * 0x1000, 0x1000)).collect();
        let build = || {
            let f = ready();
            for &(s, l) in &ranges {
                f.map_changed(s, s + l);
            }
            f
        };
        let (kept, pruned) = (build(), build());
        let id = pruned.hold();
        // The holder's oldest stamp is 3: events 1, 2 and 3 cannot name a copy stamped 3.
        let r = pruned.publish(id, Some(3), 0);
        assert_eq!(r, Pruned { removed: 3, through: 3, blocked: false });
        assert_eq!(pruned.intervals(), 2, "the intervals numbered 4 and 5 stay");
        assert_eq!(kept.intervals(), 5);
        // Every reader with a stamp at or above the oldest gets the answer the unpruned table gives, over every range.
        for stamp in 3..=5u64 {
            for &(s, l) in &ranges {
                assert_eq!(verdict(&pruned, &[(s, l)], stamp), verdict(&kept, &[(s, l)], stamp), "stamp {stamp} range {s:#x}");
            }
            assert_eq!(verdict(&pruned, &ranges, stamp), verdict(&kept, &ranges, stamp));
        }
        assert_eq!(verdict(&pruned, &[ranges[3]], 3), Verdict::Rebuild(Cause::Event));
        assert_eq!(verdict(&pruned, &[ranges[1]], 3), Verdict::Fresh);
        // A reader older than the prune that is none of the holders cannot be told: the safe side, and the drop floor stays.
        assert_eq!(verdict(&pruned, &[ranges[1]], 1), Verdict::Rebuild(Cause::EventsDropped));
        assert_eq!(pruned.floor(), 0);
        assert_eq!(pruned.drops(), 0);
        // A second prune with nothing advanced does nothing.
        assert_eq!(pruned.publish(id, Some(3), 0).removed, 0);
    }

    #[test]
    fn a_copy_with_stamp_zero_blocks_the_prune_and_is_counted_and_a_second_holder_holds_it_back_too() {
        let f = ready();
        for i in 0..8u64 {
            f.map_changed(0x10_0000 + i * 0x1000, 0x10_1000 + i * 0x1000);
        }
        let (a, b) = (f.hold(), f.hold());
        // Holder a holds a copy no use saw made: stamp 0.
        let r = f.publish(a, Some(0), 1);
        assert_eq!(r, Pruned { removed: 0, through: 0, blocked: true });
        assert_eq!(f.intervals(), 8);
        assert!(f.row().contains("copy_fresh_unseen_held=1") && f.row().contains("copy_fresh_prune_blocked=1"), "{}", f.row());
        // Holder b holds nothing and publishes: it cannot prune past a's value.
        assert_eq!(f.publish(b, None, 0).removed, 0);
        assert_eq!(f.intervals(), 8);
        // The copy goes; the next publish prunes through everything.
        let r = f.publish(a, None, 0);
        assert_eq!(r, Pruned { removed: 8, through: 8, blocked: false });
        assert!(f.row().contains("copy_fresh_unseen_held=0"));
        // A holder that is gone no longer holds anything back.
        f.unhold(b);
        let c = f.hold();
        for i in 0..4u64 {
            f.map_changed(0x20_0000 + i * 0x1000, 0x20_1000 + i * 0x1000);
        }
        f.publish(c, Some(9), 0);
        assert_eq!(f.publish(a, None, 0).through, 9, "c holds 9");
        f.unhold(c);
        assert_eq!(f.publish(a, None, 0).through, 12);
    }

    #[test]
    fn the_tables_own_copies_hold_the_prune_back_too() {
        let f = ready();
        f.map_changed(0x1000, 0x2000);
        let held = f.insert_copy(&[(0x9000, 0x1000)], f.stamp(), Basis::ReadOnlyPages);
        f.map_changed(0x3000, 0x4000);
        f.map_changed(0x5000, 0x6000);
        let h = f.hold();
        let r = f.publish(h, None, 0);
        assert_eq!(r.through, 1, "the copy was stamped after the first event");
        assert_eq!(f.intervals(), 2);
        assert_eq!(f.reuse(held, RO), Verdict::Fresh);
    }

    #[test]
    fn seventy_thousand_distinct_map_events_with_a_pruning_store_never_raise_the_floor_and_without_one_the_table_drops() {
        const N: u64 = 70_000;
        let f = ready();
        let h = f.hold();
        for i in 0..N {
            f.map_changed(0x1_0000_0000 + i * 0x2000, 0x1_0000_0000 + i * 0x2000 + 0x1000);
            if i % 1000 == 999 {
                // The flip: the store holds a copy stamped at the last flip.
                let stamp = i + 1 - 1000;
                f.publish(h, Some(stamp), 0);
            }
        }
        assert_eq!(f.floor(), 0, "no drop: every held copy keeps its answer");
        assert_eq!(f.drops(), 0);
        assert!(f.intervals() < 2500, "the intervals the oldest stamp has not passed: {}", f.intervals());
        // The same events with no pruning reach the limit: the whole map goes and the floor rises.
        let g = ready();
        for i in 0..N {
            g.map_changed(0x1_0000_0000 + i * 0x2000, 0x1_0000_0000 + i * 0x2000 + 0x1000);
        }
        assert!(g.drops() >= 1 && g.floor() > 0);
    }

    #[test]
    fn under_pressure_is_half_the_limit_and_a_dropped_table_keeps_its_floor() {
        let f = Freshness::with_limit(8);
        f.wire(Source::ProtectionChanges);
        for i in 0..3u64 {
            f.map_changed(0x1000 * (i + 1), 0x1000 * (i + 1) + 0x100);
        }
        assert!(!f.under_pressure());
        f.map_changed(0x9000, 0x9100);
        assert!(f.under_pressure());
        for i in 0..8u64 {
            f.map_changed(0x20000 + 0x1000 * i, 0x20100 + 0x1000 * i);
        }
        assert!(f.drops() >= 1 && f.floor() > 0);
    }
}
