//! The word book of a live engine: what the engine's unrun book says of a guest word, kept where a waiting reader can read it
//! without the world lock.
//!
//! A reader that waits on a word the stream cannot meet needs to know whether a command the engine refused or skipped may have
//! written it (and was recorded after the word's last native write), and whether a command that may have written anywhere was
//! is unresolved. The unrun book answers both, but it lives under the world lock that every command of every queue
//! takes, and a report that waited for that lock read "busy" 176 times in 178 (hole U16). The engine therefore copies what each
//! consumer call added to the book into this index, under a leaf lock of its own that no caller holds across another call.
//!
//! Notes carry a record sequence (`Spine::next_rseq`), the order in which bookings and notes were made across all queues, so
//! "after the word's newest native write" is a comparison of two numbers.

use super::submit::MAX_QUEUES;
use super::submit::waits::Book;
use parking_lot::RwLock;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// Most notes kept (a disjoint segment each, about 64 bytes). At the cap the
/// note loses its indexed range and the owning queue remains protective.
const SEG_CAP: usize = 1 << 20;

#[derive(Default)]
struct Inner {
    /// A queue can replace its own older note. An overlapping note from a
    /// different queue remains until that queue supplies ordered evidence.
    queues: BTreeMap<usize, Notes>,
    segments: usize,
    /// Per queue: the record sequence of its newest unresolved unbounded command (0: none).
    unknown: [u64; MAX_QUEUES],
    overflow: u64,
}

/// start -> (end, record sequence). Segments within one queue are disjoint.
#[derive(Default)]
struct Notes(BTreeMap<u64, (u64, u64)>);

/// One exact replacement. A host sequence is useful within the same
/// queue. It supplies no ordering edge between different queues.
#[derive(Clone, Copy, Debug)]
pub(super) struct FreshWrite {
    pub lo: u64,
    pub hi: u64,
    pub slot: usize,
    pub recorded: u64,
    pub map: u64,
}

/// One retained refusal's exact intersection with the CPU word.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct CpuWordNote {
    pub start: u64,
    pub end: u64,
    pub rseq: u64,
    pub slot: u8,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct CpuWordWitness {
    pub generation: u64,
    pub overflow: u64,
    /// The newest note for each covered byte, merged into adjacent ranges.
    pub notes: [Option<CpuWordNote>; 4],
}

/// The index. Every call takes the leaf lock once. The readers (`look`, `covers`: a waiting reader every scan, a CP copy deciding
/// whether it needs the world lock) share it; a note, a raise, a flip and a forget are the writers.
#[derive(Default)]
pub struct WordBook {
    inner: RwLock<Inner>,
    /// Whether any note is kept (set and cleared under the write lock): a native write has no note to cut while it is false, and a
    /// CPU hook finds nothing to read while this and `unknown_any` are both false (two relaxed loads, no lock).
    segs_any: AtomicBool,
    /// Whether any queue has an unresolved unbounded writer.
    unknown_any: AtomicBool,
    /// Grows with every change of the book (a note, a raise, a cut that removed something, a forget):
    /// what a cached verdict over a range is keyed by.
    generation: AtomicU64,
}

impl Notes {
    fn overlaps(&self, start: u64, end: u64) -> impl Iterator<Item = (&u64, &(u64, u64))> {
        self.0.range(..end).rev().take_while(move |(_, v)| v.0 > start)
    }

    fn cut(&mut self, s: u64, e: u64, mut remove: impl FnMut(u64) -> bool) -> bool {
        let hit: Vec<_> = self.overlaps(s, e).filter(|(_, v)| remove(v.1)).map(|(&k, &v)| (k, v)).collect();
        let any = !hit.is_empty();
        for (k, v) in hit {
            self.0.remove(&k);
            if k < s {
                self.0.insert(k, (s, v.1));
            }
            if v.0 > e {
                self.0.insert(e, (v.0, v.1));
            }
        }
        any
    }
}

impl Inner {
    fn insert(&mut self, start: u64, end: u64, rseq: u64, slot: usize) {
        if self.segments >= SEG_CAP {
            self.overflow = self.overflow.saturating_add(1);
            self.unknown[slot] = self.unknown[slot].max(rseq);
            return;
        }
        let notes = self.queues.entry(slot).or_default();
        self.segments -= notes.0.len();
        notes.cut(start, end, |_| true);
        notes.0.insert(start, (end, rseq));
        self.segments += notes.0.len();
    }

    fn cut_queue(&mut self, write: &FreshWrite) -> bool {
        let Some(notes) = self.queues.get_mut(&write.slot) else { return false };
        self.segments -= notes.0.len();
        let removed = notes.cut(write.lo, write.hi, |seq| seq < write.recorded);
        self.segments += notes.0.len();
        if notes.0.is_empty() {
            self.queues.remove(&write.slot);
        }
        removed
    }

    fn cut_all(&mut self, start: u64, end: u64, mut remove: impl FnMut(u64) -> bool) -> bool {
        let mut changed = false;
        self.queues.retain(|_, notes| {
            self.segments -= notes.0.len();
            changed |= notes.cut(start, end, &mut remove);
            self.segments += notes.0.len();
            !notes.0.is_empty()
        });
        changed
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
        self.changed(&g, true);
    }

    /// Publishes the flags and the generation after a change under the write lock.
    fn changed(&self, g: &Inner, any_change: bool) {
        if any_change {
            self.segs_any.store(!g.queues.is_empty(), Ordering::Release);
            self.unknown_any.store(g.unknown.iter().any(|&u| u != 0), Ordering::Release);
            self.generation.fetch_add(1, Ordering::Release);
        }
    }

    /// Apply the call's replacements, exact notes and unbounded protection
    /// together. A CPU reader must never see the cuts without the new notes.
    pub(super) fn publish(
        &self,
        fresh: &[FreshWrite],
        ranges: impl Iterator<Item = (u64, u64)>,
        rseq: u64,
        slot: usize,
        unknown: bool,
    ) {
        let mut g = self.inner.write();
        let mut any = unknown;
        for write in fresh {
            any |= g.cut_queue(write);
        }
        for (start, end) in ranges {
            if start < end {
                g.insert(start, end, rseq, slot);
                any = true;
            }
        }
        if unknown {
            g.unknown[slot] = g.unknown[slot].max(rseq);
        }
        self.changed(&g, any);
    }

    pub(super) fn replace_written(&self, fresh: &[FreshWrite]) {
        if !fresh.is_empty() {
            self.publish(fresh, std::iter::empty(), 0, 0, false);
        }
    }

    /// Retire exact prior notes only after those writes reached resource
    /// history. The recorded sequence stays with a deferred receipt.
    pub(super) fn replace_recorded(&self, fresh: impl Iterator<Item = FreshWrite>, mapping: impl FnOnce() -> u64) {
        if !self.has_notes() {
            return;
        }
        let mut g = self.inner.write();
        let generation = mapping();
        let mut changed = false;
        for write in fresh.filter(|write| write.map == generation) {
            changed |= g.cut_queue(&write);
        }
        self.changed(&g, changed);
    }

    #[cfg(test)]
    /// Native writes recorded at `rseq` (one consumer call's, batched like `note_all`): the notes over `ranges` that are older than
    /// `rseq` are cut, since the newest writer of those bytes is now a native one. A note made at or after `rseq` stays. Nothing
    /// while the book holds no note (one relaxed load, no lock).
    pub fn cut_written(&self, ranges: impl Iterator<Item = (u64, u64)>, rseq: u64) {
        if !self.segs_any.load(Ordering::Acquire) {
            return;
        }
        let mut g = self.inner.write();
        let mut any = false;
        for (s, e) in ranges {
            if s < e && g.cut_all(s, e, |seq| seq < rseq) {
                any = true;
            }
        }
        self.changed(&g, any);
    }

    /// Whether the book has neither notes nor unresolved unbounded writers.
    pub fn quiet(&self) -> bool {
        !self.segs_any.load(Ordering::Acquire) && !self.unknown_any.load(Ordering::Acquire)
    }

    /// Whether any note is kept.
    pub fn has_notes(&self) -> bool {
        self.segs_any.load(Ordering::Acquire)
    }

    /// The book's generation (see the field).
    pub fn generation(&self) -> u64 {
        self.generation.load(Ordering::Acquire)
    }

    /// A command of queue `slot` that may have written anywhere was raised, recorded at `rseq`.
    pub fn raise(&self, slot: usize, rseq: u64) {
        if slot < MAX_QUEUES {
            let mut g = self.inner.write();
            g.unknown[slot] = g.unknown[slot].max(rseq);
            self.changed(&g, true);
        }
    }

    /// A flip leaves the book and its cache generation intact.
    pub fn flip(&self) {}

    /// The game gave these (sorted, disjoint) ranges back: notes over them go.
    pub fn forget(&self, ranges: &[(u64, u64)]) {
        let mut g = self.inner.write();
        if g.queues.is_empty() {
            return;
        }
        for &(s, e) in ranges {
            if s < e {
                g.cut_all(s, e, |_| true);
            }
        }
        self.changed(&g, true);
    }

    /// What the book says of `[addr, addr + len)`: the newest note over any of its bytes, and the unknown writers.
    pub fn look(&self, addr: u64, len: u64) -> Book {
        let g = self.inner.read();
        Self::look_locked(&g, addr, len, |_, _, _, _| {})
    }

    /// The CPU decision and all of its four-byte coverage from one take of the same lock.
    pub(super) fn look_cpu_word(&self, addr: u64) -> (Book, CpuWordWitness) {
        let g = self.inner.read();
        let mut witness = CpuWordWitness {
            generation: self.generation(),
            overflow: g.overflow,
            ..CpuWordWitness::default()
        };
        let end = addr.saturating_add(4);
        let mut bytes = [None::<CpuWordNote>; 4];
        let book = Self::look_locked(&g, addr, 4, |s, e, rseq, slot| {
            for a in s.max(addr)..e.min(end) {
                let byte = &mut bytes[(a - addr) as usize];
                if byte.is_none_or(|old| old.rseq < rseq) {
                    *byte = Some(CpuWordNote { start: a, end: a + 1, rseq, slot });
                }
            }
        });
        let mut next: usize = 0;
        for byte in bytes.into_iter().rev().flatten() {
            if let Some(prior) = next.checked_sub(1_usize).and_then(|i| witness.notes[i].as_mut())
                && prior.start == byte.end && prior.rseq == byte.rseq && prior.slot == byte.slot
            {
                prior.start = byte.start;
            } else {
                witness.notes[next] = Some(byte);
                next += 1;
            }
        }
        (book, witness)
    }

    fn look_locked(g: &Inner, addr: u64, len: u64, mut note: impl FnMut(u64, u64, u64, u8)) -> Book {
        let end = addr.saturating_add(len);
        let mut refused: Option<(u64, usize)> = None;
        if addr < end {
            for (&slot, notes) in &g.queues {
                for (&s, &(e, rseq)) in notes.overlaps(addr, end) {
                    if refused.is_none_or(|(r, _)| rseq > r) {
                        refused = Some((rseq, slot));
                    }
                    note(s, e, rseq, slot as u8);
                }
            }
        }
        Book { refused, unknown: g.unknown }
    }

    /// Whether a note covers any byte of `[addr, addr + len)`. True too once a note was dropped for want of room (the index can no
    /// longer say "no"); the caller then asks the unrun book itself. Not the unknown writers.
    pub fn covers(&self, addr: u64, len: u64) -> bool {
        let end = addr.saturating_add(len);
        let g = self.inner.read();
        g.overflow > 0 || (addr < end && g.queues.values().any(|notes| notes.overlaps(addr, end).next().is_some()))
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
    fn mask_word_stop_reports_all_intersections_and_book_gaps() {
        let b = WordBook::default();
        b.note(0x1000, 0x1002, 7, 1);
        b.note(0x1003, 0x1007, 9, 2);
        b.raise(4, 11);
        b.inner.write().overflow = 2;
        let (book, witness) = b.look_cpu_word(0x1001);
        assert_eq!(book, b.look(0x1001, 4));
        assert_eq!(book.refused, Some((9, 2)));
        assert_eq!(book.unknown[4], 11);
        assert_eq!(witness.generation, b.generation());
        assert_eq!(witness.overflow, 2);
        assert_eq!(witness.notes, [
            Some(CpuWordNote { start: 0x1003, end: 0x1005, rseq: 9, slot: 2 }),
            Some(CpuWordNote { start: 0x1001, end: 0x1002, rseq: 7, slot: 1 }),
            None,
            None,
        ]);
        let (adjacent, uncovered) = b.look_cpu_word(0x1007);
        assert_eq!(adjacent.refused, None);
        assert_eq!(uncovered.notes, [None; 4]);
        assert_eq!(uncovered.overflow, 2);
    }

    #[test]
    fn covers_answers_whether_any_byte_is_noted_and_is_true_past_an_overflow() {
        let b = WordBook::default();
        assert!(!b.covers(0x1000, 0x100), "an empty book covers nothing");
        b.publish(&[], [(0x1000, 0x1100), (0x3000, 0x3000), (0x5000, 0x5200)].into_iter(), 4, 1, false);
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
    fn unknown_writers_are_per_queue_and_range_cuts_keep_them() {
        let b = WordBook::default();
        b.note(0x100, 0x200, 3, 0);
        b.raise(2, 7);
        b.raise(2, 5);
        b.raise(4, 8);
        let k = b.look(0x100, 4);
        assert_eq!(k.unknown[2], 7);
        assert_eq!(k.unknown[4], 8);
        assert_eq!(k.unknown[0], 0);
        b.cut_written([(0x100, 0x200)].into_iter(), 9);
        let k = b.look(0x100, 4);
        assert_eq!(k.unknown[2], 7);
        assert_eq!(k.unknown[4], 8);
        assert_eq!(k.refused, None);
    }

    #[test]
    fn a_later_native_write_cuts_the_older_notes_over_its_range_only() {
        let b = WordBook::default();
        b.note(0x1000, 0x2000, 5, 1);
        b.note(0x3000, 0x3100, 12, 2);
        // A write recorded at 9 over the middle: the older note loses those bytes, a newer note over them would not.
        b.cut_written([(0x1400, 0x1800), (0x3000, 0x3100)].into_iter(), 9);
        assert_eq!(b.look(0x1400, 4).refused, None);
        assert_eq!(b.look(0x17fc, 4).refused, None);
        assert_eq!(b.look(0x1000, 4).refused, Some((5, 1)));
        assert_eq!(b.look(0x1800, 4).refused, Some((5, 1)));
        assert_eq!(b.look(0x3000, 4).refused, Some((12, 2)), "a note newer than the write stays");
        // A word over the cut and a kept piece still sees the kept one.
        assert_eq!(b.look(0x13fc, 8).refused, Some((5, 1)));
        // A write over a whole note removes it; a note made at the write's own number stays (the same call's note).
        b.cut_written([(0x0, 0x10000)].into_iter(), 12);
        assert_eq!(b.look(0x1000, 4).refused, None);
        assert_eq!(b.look(0x3000, 4).refused, Some((12, 2)));
        assert!(b.has_notes());
        b.cut_written([(0x0, 0x10000)].into_iter(), 13);
        assert!(!b.has_notes() && b.quiet());
    }

    #[test]
    fn the_flags_and_the_generation_follow_the_book() {
        let b = WordBook::default();
        assert!(b.quiet() && !b.has_notes());
        let g0 = b.generation();
        // A cut over an empty book changes nothing and takes no lock.
        b.cut_written([(0, 10)].into_iter(), 99);
        assert_eq!(b.generation(), g0);
        b.note(0x100, 0x200, 3, 0);
        assert!(!b.quiet() && b.has_notes());
        let g1 = b.generation();
        assert!(g1 > g0);
        // A cut that removes nothing (older than no note) changes nothing.
        b.cut_written([(0x100, 0x200)].into_iter(), 2);
        assert_eq!(b.generation(), g1);
        b.cut_written([(0x100, 0x200)].into_iter(), 4);
        assert!(b.generation() > g1 && b.quiet());
        // The unknown writer remains, so a flip cannot change a cached verdict.
        b.raise(3, 7);
        assert!(!b.quiet() && !b.has_notes());
        let g2 = b.generation();
        b.flip();
        b.flip();
        assert!(!b.quiet());
        assert_eq!(b.generation(), g2);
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
