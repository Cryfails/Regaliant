//! The word book of a live engine: what the engine's unrun book says of a guest word, kept where a waiting reader can read it
//! without the world lock.
//!
//! A reader that waits on a word the stream cannot meet needs to know whether a command the engine refused or skipped may have
//! written it (and was recorded after the word's last native write), and whether a command that may have written anywhere was
//! raised since the last flip. The unrun book answers both, but it lives under the world lock that every command of every queue
//! takes, and a report that waited for that lock read "busy" 176 times in 178 (hole U16). The engine therefore copies what each
//! consumer call added to the book into this index, under a leaf lock of its own that no caller holds across another call.
//!
//! Notes carry a record sequence (`Spine::next_rseq`), the order in which bookings and notes were made across all queues, so
//! "after the word's newest native write" is a comparison of two numbers.

use super::submit::MAX_QUEUES;
use super::submit::waits::Book;
use parking_lot::RwLock;
use std::collections::BTreeMap;

/// Most notes kept (a disjoint segment each, about 64 bytes). Past it a new note is not kept and is counted (`WordBook::overflow`):
/// a reader then sees a word without that note, a named gap the lead's boot row must show as 0.
const SEG_CAP: usize = 1 << 20;

#[derive(Default)]
struct Inner {
    /// start -> (end, record sequence of the newest note over the bytes, queue slot that made it). Disjoint.
    seg: BTreeMap<u64, (u64, u64, u8)>,
    /// Per queue: the record sequence of its newest command since the last flip that may have written anywhere (0: none).
    unknown: [u64; MAX_QUEUES],
    overflow: u64,
}

/// The index. Every call takes the leaf lock once. The readers (`look`, `covers`: a waiting reader every scan, a CP copy deciding
/// whether it needs the world lock) share it; a note, a raise, a flip and a forget are the writers.
#[derive(Default)]
pub struct WordBook {
    inner: RwLock<Inner>,
}

impl Inner {
    /// Removes the coverage of `[s, e)`, keeping the parts of segments outside it.
    fn cut(&mut self, s: u64, e: u64) {
        let hit: Vec<(u64, (u64, u64, u8))> = self.seg.range(..e).rev().take_while(|(_, v)| v.0 > s).map(|(&k, &v)| (k, v)).collect();
        for (k, v) in hit {
            self.seg.remove(&k);
            if k < s {
                self.seg.insert(k, (s, v.1, v.2));
            }
            if v.0 > e {
                self.seg.insert(e, (v.0, v.1, v.2));
            }
        }
    }
}

impl Inner {
    fn insert(&mut self, start: u64, end: u64, rseq: u64, slot: usize) {
        if self.seg.len() >= SEG_CAP {
            self.overflow += 1;
            return;
        }
        self.cut(start, end);
        self.seg.insert(start, (end, rseq, slot as u8));
    }
}

impl WordBook {
    #[cfg_attr(not(test), allow(dead_code))]
    /// A refused or skipped command of queue `slot`, recorded at `rseq`, would have written `[start, end)`. A note with no
    /// length covers no byte.
    pub fn note(&self, start: u64, end: u64, rseq: u64, slot: usize) {
        if start >= end {
            return;
        }
        let mut g = self.inner.write();
        g.insert(start, end, rseq, slot);
    }

    /// The same for the ranges of one consumer call, under one take of the lock: the call's whole addition to the unrun book.
    pub fn note_all(&self, ranges: impl Iterator<Item = (u64, u64)>, rseq: u64, slot: usize) {
        let mut g = self.inner.write();
        for (start, end) in ranges {
            if start < end {
                g.insert(start, end, rseq, slot);
            }
        }
    }

    /// A command of queue `slot` that may have written anywhere was raised, recorded at `rseq`.
    pub fn raise(&self, slot: usize, rseq: u64) {
        if slot < MAX_QUEUES {
            let mut g = self.inner.write();
            g.unknown[slot] = g.unknown[slot].max(rseq);
        }
    }

    /// The graphics queue's flip: the unknown writers of the earlier frames are forgotten (the unrun book's own horizon, the
    /// named gap `unrun_unknown_earlier_flip`); the notes over ranges stay, as the book's ranges do.
    pub fn flip(&self) {
        self.inner.write().unknown = [0; MAX_QUEUES];
    }

    /// The game gave these (sorted, disjoint) ranges back: notes over them go.
    pub fn forget(&self, ranges: &[(u64, u64)]) {
        let mut g = self.inner.write();
        if g.seg.is_empty() {
            return;
        }
        for &(s, e) in ranges {
            g.cut(s, e);
        }
    }

    /// What the book says of `[addr, addr + len)`: the newest note over any of its bytes, and the unknown writers.
    pub fn look(&self, addr: u64, len: u64) -> Book {
        let end = addr.saturating_add(len);
        let g = self.inner.read();
        let mut refused: Option<(u64, usize)> = None;
        for (_, &(e, rseq, slot)) in g.seg.range(..end).rev().take_while(|(_, v)| v.0 > addr) {
            let _ = e;
            if refused.is_none_or(|(r, _)| rseq > r) {
                refused = Some((rseq, slot as usize));
            }
        }
        Book { refused, unknown: g.unknown }
    }

    /// Whether a note covers any byte of `[addr, addr + len)`. True too once a note was dropped for want of room (the index can no
    /// longer say "no"); the caller then asks the unrun book itself. Not the unknown writers.
    pub fn covers(&self, addr: u64, len: u64) -> bool {
        let end = addr.saturating_add(len);
        let g = self.inner.read();
        g.overflow > 0 || g.seg.range(..end).next_back().is_some_and(|(_, v)| v.0 > addr)
    }

    /// Notes not kept because the index was full.
    pub fn overflow(&self) -> u64 {
        self.inner.read().overflow
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_note_covers_its_bytes_and_the_newest_note_wins() {
        let b = WordBook::default();
        b.note(0x1000, 0x2000, 5, 1);
        assert_eq!(b.look(0x1ffc, 4).refused, Some((5, 1)));
        assert_eq!(b.look(0x2000, 4).refused, None, "the end is exclusive");
        assert_eq!(b.look(0xffc, 4).refused, None);
        assert_eq!(b.look(0xffe, 4).refused, Some((5, 1)), "a word that straddles the start");
        // A newer note over the middle splits the older one; a word in the middle sees the newer.
        b.note(0x1400, 0x1800, 9, 2);
        assert_eq!(b.look(0x1400, 4).refused, Some((9, 2)));
        assert_eq!(b.look(0x1000, 4).refused, Some((5, 1)));
        assert_eq!(b.look(0x1800, 4).refused, Some((5, 1)));
        // A word over both pieces sees the newest of them.
        assert_eq!(b.look(0x13fe, 4).refused, Some((9, 2)));
        // A note with no length covers nothing.
        b.note(0x3000, 0x3000, 99, 0);
        assert_eq!(b.look(0x2ffc, 8).refused, None);
    }

    #[test]
    fn covers_answers_whether_any_byte_is_noted_and_is_true_past_an_overflow() {
        let b = WordBook::default();
        assert!(!b.covers(0x1000, 0x100), "an empty book covers nothing");
        b.note_all([(0x1000, 0x1100), (0x3000, 0x3000), (0x5000, 0x5200)].into_iter(), 4, 1);
        assert!(b.covers(0x10ff, 1), "the last byte");
        assert!(!b.covers(0x1100, 0x100), "the end is exclusive");
        assert!(b.covers(0xf00, 0x200), "a range that straddles the start");
        assert!(!b.covers(0x3000, 0x100), "a note with no length covers nothing");
        assert!(b.covers(0x4f00, 0x200) && !b.covers(0x4000, 0x1000));
        assert!(!b.covers(0x1200, 0x1000), "between two notes");
        assert!(b.covers(0, u64::MAX), "a range past the end of the address space");
        b.inner.write().overflow = 1;
        assert!(b.covers(0x9000, 4), "once a note was dropped the book cannot say no");
    }

    #[test]
    fn unknown_writers_are_per_queue_and_a_flip_forgets_them_not_the_notes() {
        let b = WordBook::default();
        b.note(0x100, 0x200, 3, 0);
        b.raise(2, 7);
        b.raise(2, 5);
        b.raise(4, 8);
        let k = b.look(0x100, 4);
        assert_eq!(k.unknown[2], 7);
        assert_eq!(k.unknown[4], 8);
        assert_eq!(k.unknown[0], 0);
        b.flip();
        let k = b.look(0x100, 4);
        assert_eq!(k.unknown, [0; MAX_QUEUES]);
        assert_eq!(k.refused, Some((3, 0)), "ranges persist across a flip");
    }

    #[test]
    fn memory_the_game_gave_back_loses_its_notes() {
        let b = WordBook::default();
        b.note(0x1000, 0x3000, 4, 1);
        b.forget(&[(0x1800, 0x2000)]);
        assert_eq!(b.look(0x1800, 4).refused, None);
        assert_eq!(b.look(0x17fc, 4).refused, Some((4, 1)));
        assert_eq!(b.look(0x2000, 4).refused, Some((4, 1)));
    }
}
