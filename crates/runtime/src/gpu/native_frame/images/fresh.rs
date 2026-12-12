//! Held live images against the events that rewrote their memory (`streamnote`; rows L1-ex3-0077, -0081, L1-ex1-0141, L1-im2-0057).
//!
//! An image a live engine made from a texture's bytes holds what the guest memory held then. An event that names memory under it
//! (the port's own write into the guest, or the game's streaming code finishing a texture chunk) retires it: the same retire a
//! decommit takes (`retire_meeting`: views out of the table, `bury`), freed only when every queue's last use of the image is
//! finished (`RetireGate`, `imagelife`), and the next use of the base makes the image again from the guest's current bytes (the
//! normal creation path, `create.rs` and `tsharp.rs`). Nothing is patched in place and nothing uploads a second way.
//!
//! Only a live engine (`set_live_retire`) does this; a saved-frame run has no such events and is not changed.

use crate::gpu::native_frame::images::*;
use crate::gpu::native_frame::streamnote::Cursor;

pub(in crate::gpu::native_frame::images) struct Freshness {
    /// This store's place in the held-copy table's event log (`streamnote`): the events that rewrote memory under a surface it holds.
    pub(in crate::gpu::native_frame::images) fresh: Cursor,
}

impl Default for Freshness {
    fn default() -> Self {
        Self { fresh: Cursor::global() }
    }
}

impl<D: ImageDiagnostics> NativeImages<D> {
    /// A surface that is only a copy of the bytes it was made from: a texture, made from the guest's memory, that no recorded
    /// command wrote, that native did not make, that no command of an earlier frame wrote and that no writer tried to write. Its
    /// contents are the guest's bytes of then and nothing else, so an event naming its memory makes it stale and rebuilding it is
    /// always right. A surface that holds GPU-made contents is not one.
    pub(in crate::gpu::native_frame::images) fn is_pure_copy(&self, base: u64, e: &Entry) -> bool {
        e.made == Made::Texture && !e.saved_gpu && !self.wrote(base, e) && !self.contents.ledger.is_recorded(base) && !self.contents.session_written.contains(&base)
    }

    /// The guest ranges a surface's contents were read from, `(start, len)`: its memory and a depth image's stencil plane.
    fn fresh_ranges(e: &Entry) -> Vec<(u64, u64)> {
        e.backing_ranges().collect()
    }

    /// Whether an event named the memory a pure copy was made of since its stamp (a copy of unknown extent is named by any event
    /// after its stamp: nothing proves otherwise).
    fn fresh_stale(&self, base: u64, e: &Entry) -> bool {
        let stamp = self.freshness.fresh.born_of(base);
        let ranges = Self::fresh_ranges(e);
        if ranges.is_empty() {
            return self.freshness.fresh.stamp() != stamp;
        }
        // Held by the table: a label-class CPU write over it is an event; one the table skipped before it was held makes it stale.
        self.freshness.fresh.hold_copy(base, &ranges) || self.freshness.fresh.changed_since(&ranges, stamp)
    }

    /// A use of the surface at `base` (the texture path). Held and a pure copy that an event named since its stamp: retired now, and
    /// the use makes it again from the current bytes. Not held: the stamp of the copy about to be made is taken now, before its
    /// bytes are read. Cost: nothing for a surface that is not a pure copy; one atomic load when no event came since its stamp; else
    /// one lock and one range lookup.
    pub(in crate::gpu::native_frame::images) fn fresh_use(&mut self, base: u64) {
        if !self.retirement.live_retire {
            return;
        }
        // (A holder of copies in the table before the stamp of the copy about to be made is taken: `streamnote::Cursor::hold`.)
        self.freshness.fresh.hold();
        let stale = match self.active.surfaces.get(&base) {
            Some(e) => self.is_pure_copy(base, e) && self.fresh_stale(base, e),
            None => {
                self.freshness.fresh.born_now(base);
                return;
            }
        };
        if stale {
            self.retire(base);
            self.freshness.fresh.born_now(base);
            crate::gpu::native_frame::streamnote::RETIRED_USE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// The flip (`ImageStore::reap`): a pure copy an event named since its stamp is retired (the gate frees it after every queue's
    /// last use of it); every other surface and parked image whose memory meets an event since the last flip is retired too. Events
    /// the log lost leave the surfaces that hold GPU-made contents as they are (counted). Counts the pure copies that stay with no
    /// event over them: the hole `live_copy_freshness_unproven`. Cost: nothing without news but one pass over the surfaces for the
    /// count; with news one sort and join of the new events and one binary search per held surface. Returns the surfaces and parked
    /// images retired and the pure copies kept.
    pub(in crate::gpu::native_frame::images) fn fresh_flip(&mut self) -> (u64, u64) {
        if !self.retirement.live_retire {
            return (0, 0);
        }
        // The event number before the copies are judged: a copy no event named is as fresh as of it (`flip_prune`).
        let now = self.freshness.fresh.now();
        // The metadata fills carried to the next frame: the ones an event named since they were taken are dropped (`dcckeys.rs`).
        self.meta_carried_flip(now);
        self.freshness.fresh.pull();
        let (gone, lost) = self.freshness.fresh.take();
        if lost {
            crate::gpu::native_frame::streamnote::LOST.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        let mut n = 0;
        let mut copies = 0u64;
        // The title's stream-chunk source is not installed: no event can come from its streaming code, so no pure copy is held across
        // a flip (it is made again at its next use). The copies are held under the named refusal; the row says so.
        let absent = self.freshness.fresh.source_absent();
        let mut absent_copies = 0u64;
        let bases: Vec<u64> = self.active
            .surfaces
            .iter()
            .filter(|(b, e)| {
                if self.is_pure_copy(**b, e) {
                    let stale = absent || self.fresh_stale(**b, e);
                    copies += u64::from(!stale);
                    absent_copies += u64::from(absent);
                    stale
                } else {
                    let meets = |r: Option<(u64, u64)>| r.is_some_and(|(s, l)| meets_sorted(&gone, s, s.saturating_add(l)));
                    e.backing_ranges().any(|r| meets(Some(r)))
                }
            })
            .map(|(b, _)| *b)
            .collect();
        n += bases.len() as u64;
        for b in bases {
            self.retire(b);
        }
        if !gone.is_empty() {
            n += self.retire_parked_meeting(&gone);
        }
        if n > 0 {
            crate::gpu::native_frame::streamnote::RETIRED_FLIP.fetch_add(n, std::sync::atomic::Ordering::Relaxed);
        }
        crate::gpu::native_frame::streamnote::HOOK_ABSENT.store(u64::from(absent), std::sync::atomic::Ordering::Relaxed);
        if absent_copies > 0 {
            self.freshness.fresh.absent_retired += absent_copies;
            crate::gpu::native_frame::streamnote::HOOK_ABSENT_RETIRED.fetch_add(absent_copies, std::sync::atomic::Ordering::Relaxed);
        }
        crate::gpu::native_frame::streamnote::FRESH_UNPROVEN.store(copies + absent_copies, std::sync::atomic::Ordering::Relaxed);
        let surfaces = &self.active.surfaces;
        self.freshness.fresh.prune(&|b| surfaces.contains_key(&b));
        self.flip_prune(now);
        (n, copies)
    }

    /// The flip's part of the table's prune (`copyfresh/mapchange.rs`): the oldest stamp among the pure copies held after this flip's
    /// retires, and how many have stamp 0 (unseen: they block the prune and are counted). When the table's map is half full a copy no
    /// event named is judged fresh as of `now` (read before the judgement), so its stamp becomes `now`: a long-held copy that nothing
    /// named does not hold the prune back until the table drops whole. Cost: one pass over the surfaces for the oldest stamp (the
    /// pass the count already makes), one lock for the publish; under pressure one more pass with a map write per held copy.
    fn flip_prune(&mut self, now: u64) {
        let held = |this: &Self| -> Vec<u64> { this.active.surfaces.iter().filter(|(b, e)| this.is_pure_copy(**b, e)).map(|(b, _)| *b).collect() };
        if self.freshness.fresh.under_pressure() {
            for b in held(self) {
                self.freshness.fresh.restamp(b, now);
            }
        }
        let (mut oldest, mut unseen) = (None::<u64>, 0u64);
        // A carried metadata fill holds its stamp as a copy does (`meta_carried_flip` set it to the flip's number).
        if let Some(&(_, _, stamp)) = self.refills.meta_writes.carried.iter().min_by_key(|e| e.2) {
            oldest = Some(stamp);
        }
        for (b, e) in &self.active.surfaces {
            if self.is_pure_copy(*b, e) {
                let st = self.freshness.fresh.born_of(*b);
                oldest = Some(oldest.map_or(st, |o| o.min(st)));
                unseen += u64::from(st == 0);
            }
        }
        self.freshness.fresh.publish(oldest, unseen);
    }
}
