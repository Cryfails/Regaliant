//! A store's part in the held-copy table's prune (rows L1-trw-0005 and L1-trw-0006; the rule is in `copyfresh/mapchange.rs`).
//!
//! The store registers as a holder of copies the first time it makes one ([`Cursor::hold`], before the stamp of the copy is
//! taken), publishes the oldest stamp it holds at each flip ([`Cursor::publish`]: the table prunes the intervals no held copy can
//! be made stale by), and leaves the table when it is dropped. A store that never makes a copy (a saved-frame replay) never
//! registers and holds nothing back.

use super::{Cursor, Freshness};
use crate::gpu::native_frame::copyfresh::Pruned;

impl Cursor {
    /// Registers this store as a holder, once. Called before the stamp of a copy is taken: the value the table holds for the store
    /// then is the event number now, never newer than the stamp of any copy the store makes after it. One branch when done.
    pub fn hold(&mut self) {
        if self.hold.is_none() {
            self.hold = Some(self.table.hold());
        }
    }

    /// The flip's event number, read before the held copies are judged: a copy judged unnamed may take it as its stamp
    /// ([`Cursor::restamp`]).
    pub fn now(&self) -> u64 {
        self.table.latest()
    }

    /// The table's map is half full (`Freshness::under_pressure`): one lock.
    pub fn under_pressure(&self) -> bool {
        self.table.under_pressure()
    }

    /// The copy at `base` was judged at this flip and no event named its ranges since its stamp: its stamp is `now` (taken before
    /// the judgement) from here. A copy with stamp 0 (no use saw it made) keeps it: nothing is claimed of when it was read.
    pub fn restamp(&mut self, base: u64, now: u64) {
        if let Some(s) = self.born.get_mut(&base).filter(|s| **s != 0 && **s < now) {
            *s = now;
            // The copy the table holds for the label-class writes (`hold_copy`) carries the same stamp, or it would hold the prune back.
            if let Some(h) = self.held.get_mut().get(&base) {
                self.table.restamp_copy(h.id, now);
            }
        }
    }

    /// The store's flip: `oldest` is the oldest stamp among the copies it holds (None: none), `unseen` how many have stamp 0.
    /// One lock; the table prunes what no holder's copy can be made stale by.
    pub fn publish(&mut self, oldest: Option<u64>, unseen: u64) -> Pruned {
        self.hold();
        let id = self.hold.unwrap_or(0);
        self.table.publish(id, oldest, unseen)
    }

    /// The table this cursor reads.
    pub fn table(&self) -> &'static Freshness {
        self.table
    }
}

impl Drop for Cursor {
    fn drop(&mut self) {
        // The copies registered as held for the label-class writes (`hold_copy`) are released, then the store's own registration as a holder.
        for (_, h) in self.held.get_mut().drain() {
            self.table.release(h.id);
        }
        if let Some(id) = self.hold.take() {
            self.table.unhold(id);
        }
    }
}
