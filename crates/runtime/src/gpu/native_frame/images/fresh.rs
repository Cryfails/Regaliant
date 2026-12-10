//! Held live images against the events that rewrote their memory (`streamnote`; rows L1-ex3-0077, -0081, L1-ex1-0141, L1-im2-0057).
//!
//! An image a live engine made from a texture's bytes holds what the guest memory held then. An event that names memory under it
//! (the port's own write into the guest, or the game's streaming code finishing a texture chunk) retires it: the same retire a
//! decommit takes (`retire_meeting`: views out of the table, `bury`), freed only when every queue's last use of the image is
//! finished (`RetireGate`, `imagelife`), and the next use of the base makes the image again from the guest's current bytes (the
//! normal creation path, `create.rs` and `tsharp.rs`). Nothing is patched in place and nothing uploads a second way.
//!
//! Only a live engine (`set_live_retire`) does this; a saved-frame run has no such events and is not changed.

use super::*;

impl NativeImages {
    /// A surface that is only a copy of the bytes it was made from: a texture, made from the guest's memory, that no recorded
    /// command wrote, that native did not make, that no command of an earlier frame wrote and that no writer tried to write. Its
    /// contents are the guest's bytes of then and nothing else, so an event naming its memory makes it stale and rebuilding it is
    /// always right. A surface that holds GPU-made contents is not one.
    pub(super) fn is_pure_copy(&self, base: u64, e: &Entry) -> bool {
        e.made == Made::Texture && !e.saved_gpu && !self.wrote(base, e) && !self.ledger.is_recorded(base) && !self.session_written.contains(&base)
    }

    /// The guest ranges a surface's contents were read from, `(start, len)`: its memory and a depth image's stencil plane.
    fn fresh_ranges(e: &Entry) -> Vec<(u64, u64)> {
        e.range.into_iter().chain(e.stencil).collect()
    }

    /// Whether an event named the memory a pure copy was made of since its stamp (a copy of unknown extent is named by any event
    /// after its stamp: nothing proves otherwise).
    fn fresh_stale(&self, base: u64, e: &Entry) -> bool {
        let stamp = self.fresh.born_of(base);
        let ranges = Self::fresh_ranges(e);
        if ranges.is_empty() {
            return self.fresh.stamp() != stamp;
        }
        self.fresh.changed_since(&ranges, stamp)
    }

    /// A use of the surface at `base` (the texture path). Held and a pure copy that an event named since its stamp: retired now, and
    /// the use makes it again from the current bytes. Not held: the stamp of the copy about to be made is taken now, before its
    /// bytes are read. Cost: nothing for a surface that is not a pure copy; one atomic load when no event came since its stamp; else
    /// one lock and one range lookup.
    pub(super) fn fresh_use(&mut self, base: u64) {
        if !self.live_retire {
            return;
        }
        let stale = match self.surfaces.get(&base) {
            Some(e) => self.is_pure_copy(base, e) && self.fresh_stale(base, e),
            None => {
                self.fresh.born_now(base);
                return;
            }
        };
        if stale {
            self.retire(base);
            self.fresh.born_now(base);
            super::super::streamnote::RETIRED_USE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// The flip (`ImageStore::reap`): a pure copy an event named since its stamp is retired (the gate frees it after every queue's
    /// last use of it); every other surface and parked image whose memory meets an event since the last flip is retired too. Events
    /// the log lost leave the surfaces that hold GPU-made contents as they are (counted). Counts the pure copies that stay with no
    /// event over them: the hole `live_copy_freshness_unproven`. Cost: nothing without news but one pass over the surfaces for the
    /// count; with news one sort and join of the new events and one binary search per held surface. Returns the surfaces and parked
    /// images retired and the pure copies kept.
    pub(super) fn fresh_flip(&mut self) -> (u64, u64) {
        if !self.live_retire {
            return (0, 0);
        }
        self.fresh.pull();
        let (gone, lost) = self.fresh.take();
        if lost {
            super::super::streamnote::LOST.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        let mut n = 0;
        let mut copies = 0u64;
        // The title's stream-chunk source is not installed: no event can come from its streaming code, so no pure copy is held across
        // a flip (it is made again at its next use). The copies are held under the named refusal; the row says so.
        let absent = self.fresh.source_absent();
        let mut absent_copies = 0u64;
        let bases: Vec<u64> = self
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
                    meets(e.range) || meets(e.stencil)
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
            super::super::streamnote::RETIRED_FLIP.fetch_add(n, std::sync::atomic::Ordering::Relaxed);
        }
        super::super::streamnote::HOOK_ABSENT.store(u64::from(absent), std::sync::atomic::Ordering::Relaxed);
        if absent_copies > 0 {
            self.fresh.absent_retired += absent_copies;
            super::super::streamnote::HOOK_ABSENT_RETIRED.fetch_add(absent_copies, std::sync::atomic::Ordering::Relaxed);
        }
        super::super::streamnote::FRESH_UNPROVEN.store(copies + absent_copies, std::sync::atomic::Ordering::Relaxed);
        let surfaces = &self.surfaces;
        self.fresh.prune(&|b| surfaces.contains_key(&b));
        (n, copies)
    }
}
