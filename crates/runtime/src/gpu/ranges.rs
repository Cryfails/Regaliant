//! Unions of guest byte ranges for the command processors' dependency
//! checks: overlapping and touching ranges are coalesced, so a batch that
//! writes the same buffers thousands of times (the title's GPU-driven culling
//! writes its 112 MB index buffer and argument slots once per visible item)
//! keeps a few entries, and an overlap test is one ordered lookup.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};

/// Union of half-open ranges [start, end), kept disjoint and coalesced.
///
/// A filter of the 64 KiB pages it covers (1024 bits, hashed) answers most
/// overlap tests without the ordered lookup: the command processors test
/// ~15-40 descriptor and constant reads per draw against the writes of the
/// batch being recorded (~0.5 us per test with lookups, run
/// 20261011-135920). Ranges over FILTER_BIG_PAGES pages are kept exactly
/// beside it (`big`, coalesced, few): they used to switch the filter off, and
/// the title's culls write their 112 MB output buffer in every dispatch, so
/// every test of a batch holding one took the lookup. Removals leave their
/// bits and big entries (stale ones only cost a lookup).
#[derive(Default, Clone, Debug)]
pub struct Ranges {
    by_start: BTreeMap<u64, u64>,
    filter: [u64; 16],
    big: Vec<(u64, u64)>,
    /// R2: a range of the union as the last insert left it (ranges only
    /// merge until a removal or clear, which empty this): an insert inside
    /// it adds nothing (the culls note their output buffers every dispatch).
    last: (u64, u64),
}

const FILTER_SHIFT: u32 = 16;
const FILTER_BIG_PAGES: u64 = 64;

fn filter_bit(page: u64) -> usize {
    (page.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> (64 - 10)) as usize
}

impl Ranges {
    pub const fn new() -> Ranges {
        Ranges { by_start: BTreeMap::new(), filter: [0; 16], big: Vec::new(), last: (0, 0) }
    }

    fn filter_add(&mut self, a: u64, n: u64) {
        let (first, last) = (a >> FILTER_SHIFT, (a.saturating_add(n) - 1) >> FILTER_SHIFT);
        if last - first >= FILTER_BIG_PAGES {
            // Exactly, merged with the big ranges it overlaps or touches.
            let (mut s, mut e) = (a, a.saturating_add(n));
            self.big.retain(|&(bs, be)| {
                if bs <= e && s <= be {
                    s = s.min(bs);
                    e = e.max(be);
                    false
                } else {
                    true
                }
            });
            self.big.push((s, e));
            return;
        }
        for page in first..=last {
            let b = filter_bit(page);
            self.filter[b / 64] |= 1 << (b % 64);
        }
    }

    /// False when [a, a + n) certainly does not overlap.
    fn filter_may(&self, a: u64, n: u64) -> bool {
        let end = a.saturating_add(n);
        // `tune exact_big 0`: any big range sends every test to the lookup
        // (the earlier behavior, for A/B).
        if !self.big.is_empty() && !super::tune::exact_big() {
            return true;
        }
        if self.big.iter().any(|&(s, e)| s < end && a < e) {
            return true;
        }
        let (first, last) = (a >> FILTER_SHIFT, (end - 1) >> FILTER_SHIFT);
        if last - first >= FILTER_BIG_PAGES {
            return true;
        }
        (first..=last).any(|page| {
            let b = filter_bit(page);
            self.filter[b / 64] & (1 << (b % 64)) != 0
        })
    }

    /// Adds [a, a + n).
    pub fn insert(&mut self, a: u64, n: u64) {
        if n == 0 {
            return;
        }
        let r2 = super::tune::r2();
        if r2 && a >= self.last.0 && a.saturating_add(n) <= self.last.1 {
            return;
        }
        self.filter_add(a, n);
        let mut start = a;
        let mut end = a.saturating_add(n);
        // A predecessor that overlaps or touches absorbs the new range.
        if let Some((&s, &e)) = self.by_start.range(..=start).next_back() {
            if e >= start {
                if e >= end {
                    if r2 {
                        self.last = (s, e);
                    }
                    return;
                }
                start = s;
                self.by_start.remove(&s);
            }
        }
        // Successors starting inside or right after it merge into it.
        while let Some((&s, &e)) = self.by_start.range(start..=end).next() {
            end = end.max(e);
            self.by_start.remove(&s);
        }
        self.by_start.insert(start, end);
        if r2 {
            self.last = (start, end);
        }
    }

    /// Whether the union holds all of [a, a + n) (touching ranges are
    /// merged, so one range must).
    pub fn contains(&self, a: u64, n: u64) -> bool {
        if n == 0 {
            return true;
        }
        let end = a.saturating_add(n);
        self.by_start.range(..=a).next_back().is_some_and(|(_, &e)| e >= end)
    }

    /// Whether [a, a + n) overlaps the union.
    pub fn overlaps(&self, a: u64, n: u64) -> bool {
        if n == 0 || self.by_start.is_empty() || !self.filter_may(a, n) {
            return false;
        }
        let end = a.saturating_add(n);
        // Only the last range starting before `end` can reach past `a`.
        self.by_start.range(..end).next_back().is_some_and(|(_, &e)| e > a)
    }

    pub fn overlaps_any(&self, reads: &[(u64, u64)]) -> bool {
        reads.iter().any(|&(a, n)| self.overlaps(a, n))
    }

    pub fn is_empty(&self) -> bool {
        self.by_start.is_empty()
    }

    pub fn clear(&mut self) {
        self.by_start.clear();
        self.filter = [0; 16];
        self.big.clear();
        self.last = (0, 0);
    }

    /// Number of disjoint ranges.
    pub fn len(&self) -> usize {
        self.by_start.len()
    }

    /// The disjoint ranges as (start, length), in address order.
    pub fn iter(&self) -> impl Iterator<Item = (u64, u64)> + '_ {
        self.by_start.iter().map(|(&s, &e)| (s, e - s))
    }

    pub fn extend(&mut self, other: &Ranges) {
        for (a, n) in other.iter() {
            self.insert(a, n);
        }
    }

    /// Removes [a, a + n) from the union.
    pub fn remove(&mut self, a: u64, n: u64) {
        if n == 0 {
            return;
        }
        self.last = (0, 0);
        let end = a.saturating_add(n);
        let hit: Vec<(u64, u64)> = self.by_start.range(..end).rev().take_while(|&(_, &e)| e > a).map(|(&s, &e)| (s, e)).collect();
        for (s, e) in hit {
            self.by_start.remove(&s);
            if s < a {
                self.by_start.insert(s, a);
            }
            if e > end {
                self.by_start.insert(end, e);
            }
        }
    }

    /// The parts of the union inside [a, a + n), as (start, length).
    pub fn intersect(&self, a: u64, n: u64) -> Vec<(u64, u64)> {
        if n == 0 {
            return Vec::new();
        }
        let end = a.saturating_add(n);
        let mut v: Vec<(u64, u64)> = self.by_start.range(..end).rev().take_while(|&(_, &e)| e > a).map(|(&s, &e)| (s.max(a), e.min(end))).map(|(s, e)| (s, e - s)).collect();
        v.reverse();
        v
    }
}

/// Pages of the summary (64 KiB) and its buckets (hashed pages).
const SUMMARY_SHIFT: u32 = 16;
const SUMMARY_BUCKETS: usize = 1 << 14;
/// Ranges over this many pages are kept exactly instead (`big`): the
/// unbounded pointer windows (up to 256 MiB) would mark a quarter of the
/// buckets.
const BIG_PAGES: u64 = 64;

fn summary_bucket(page: u64) -> usize {
    (page.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> (64 - 14)) as usize
}

/// Written ranges by batch sequence number: the latest batch that writes
/// into a range, for batches that have not completed.
///
/// A summary answers most lookups without the per-batch search (a draw's
/// ~20-40 descriptor and constant reads against every unfinished batch of
/// its queue: ~0.7 us per check, run 20261011-135122): per bucket of pages
/// the latest batch that writes into one of them, and the large ranges
/// exactly. Neither is lowered when batches complete: a value at or below
/// `done` simply no longer counts.
#[derive(Default, Debug)]
pub struct SeqRanges {
    by_seq: BTreeMap<u64, Ranges>,
    summary: Vec<u64>,
    big: Vec<(u64, u64, u64)>,
}

impl SeqRanges {
    pub const fn new() -> SeqRanges {
        SeqRanges { by_seq: BTreeMap::new(), summary: Vec::new(), big: Vec::new() }
    }

    fn summarize(&mut self, seq: u64, a: u64, n: u64) {
        if n == 0 {
            return;
        }
        let end = a.saturating_add(n);
        let (first, last) = (a >> SUMMARY_SHIFT, (end - 1) >> SUMMARY_SHIFT);
        if last - first >= BIG_PAGES {
            self.big.push((a, end, seq));
            return;
        }
        if self.summary.is_empty() {
            self.summary = vec![0; SUMMARY_BUCKETS];
        }
        for page in first..=last {
            let b = &mut self.summary[summary_bucket(page)];
            *b = (*b).max(seq);
        }
    }

    /// Whether some batch after `done` may write into one of `reads`
    /// (false: certainly none).
    pub fn may_overlap(&self, reads: &[(u64, u64)], done: u64) -> bool {
        reads.iter().any(|&(a, n)| {
            if n == 0 {
                return false;
            }
            let end = a.saturating_add(n);
            if self.big.iter().any(|&(s, e, q)| q > done && s < end && a < e) {
                return true;
            }
            let (first, last) = (a >> SUMMARY_SHIFT, (end - 1) >> SUMMARY_SHIFT);
            if last - first >= BIG_PAGES {
                return true;
            }
            !self.summary.is_empty() && (first..=last).any(|page| self.summary[summary_bucket(page)] > done)
        })
    }

    pub fn insert(&mut self, seq: u64, a: u64, n: u64) {
        if n != 0 {
            self.by_seq.entry(seq).or_default().insert(a, n);
            self.summarize(seq, a, n);
        }
    }

    pub fn insert_all(&mut self, seq: u64, r: &Ranges) {
        if !r.is_empty() {
            let t = census::start_note();
            // log_scan bit 1: a batch's first insert clones the union (one bulk copy)
            // instead of rebuilding it range by range. The clone may carry stale filter
            // bits or big entries, which only send a check to the ordered lookup.
            if super::tune::log_scan() & 2 != 0 && !self.by_seq.contains_key(&seq) {
                self.by_seq.insert(seq, r.clone());
            } else {
                self.by_seq.entry(seq).or_default().extend(r);
            }
            for (a, n) in r.iter() {
                self.summarize(seq, a, n);
            }
            census::end_note(t, r.len() as u64);
        }
    }

    /// Drops the batches up to `done` (completed).
    pub fn prune(&mut self, done: u64) {
        let t = census::start_prune();
        let mut dropped = 0u64;
        while let Some((&s, _)) = self.by_seq.first_key_value() {
            if s > done {
                break;
            }
            self.by_seq.pop_first();
            dropped += 1;
        }
        if self.big.iter().any(|&(_, _, q)| q <= done) {
            self.big.retain(|&(_, _, q)| q > done);
        }
        census::end_prune(t, dropped);
    }

    /// The parts of `reads` that batches after `done` write, as (start, length) (`tune rc3_rdexact`'s
    /// census: which writers a read overlaps).
    pub fn pieces(&self, reads: &[(u64, u64)], done: u64) -> Vec<(u64, u64)> {
        let mut v = Vec::new();
        for (_, w) in self.by_seq.range(done.saturating_add(1)..) {
            for &(a, n) in reads {
                v.extend(w.intersect(a, n));
            }
        }
        v
    }

    /// The latest batch after `done` that writes into any of `reads`.
    /// `log_scan` (see `tune`): bit 0 bounds the scan, bit 2 checks it against
    /// the full scan.
    pub fn latest(&self, reads: &[(u64, u64)], done: u64) -> Option<u64> {
        let mode = super::tune::log_scan();
        if mode == 0 && !census::on() {
            return self.latest_plain(reads, done);
        }
        let t = census::start_lookup();
        let mut c = census::Scan::default();
        let r = if mode & 1 != 0 { self.latest_bounded(reads, done, Some(&mut c)) } else { self.latest_plain_counted(reads, done, &mut c) };
        if mode & 4 != 0 {
            let want = self.latest_plain(reads, done);
            if want != r {
                census::mismatch(reads, r, want, done);
            }
        }
        census::end_lookup(t, &c);
        r
    }

    /// The scan as it was before `log_scan`: every unfinished batch, newest
    /// first, against every read.
    pub fn latest_plain(&self, reads: &[(u64, u64)], done: u64) -> Option<u64> {
        if !self.may_overlap(reads, done) {
            return None;
        }
        for (&s, r) in self.by_seq.iter().rev() {
            if s <= done {
                break;
            }
            if r.overlaps_any(reads) {
                return Some(s);
            }
        }
        None
    }

    /// `latest_plain` with the census counts.
    fn latest_plain_counted(&self, reads: &[(u64, u64)], done: u64, c: &mut census::Scan) -> Option<u64> {
        if !self.may_overlap(reads, done) {
            return None;
        }
        c.scanned = true;
        for (&s, r) in self.by_seq.iter().rev() {
            if s <= done {
                break;
            }
            c.visited += 1;
            c.tests += reads.len() as u64;
            if r.overlaps_any(reads) {
                c.first = c.visited == 1;
                return Some(s);
            }
        }
        None
    }

    /// The same answer as `latest_plain` (log_scan bit 0). For each read, an
    /// upper bound on the newest batch that can write into it: the largest
    /// summary bucket over its pages and the seq of each large range it
    /// overlaps (every write of batch s raised one of those to at least s in
    /// the same exclusive section as its `by_seq` insert, and they are never
    /// lowered). Only batches up to the largest bound are visited, each
    /// tested against the reads whose bound reaches it.
    pub fn latest_bounded(&self, reads: &[(u64, u64)], done: u64, mut c: Option<&mut census::Scan>) -> Option<u64> {
        const MAXR: usize = 64;
        if reads.len() > MAXR {
            return match c {
                Some(c) => self.latest_plain_counted(reads, done, c),
                None => self.latest_plain(reads, done),
            };
        }
        let mut hi = [0u64; MAXR];
        let mut top = 0u64;
        for (i, &(a, n)) in reads.iter().enumerate() {
            if n == 0 {
                continue;
            }
            let end = a.saturating_add(n);
            let mut h = 0u64;
            for &(s, e, q) in &self.big {
                if q > done && s < end && a < e && q > h {
                    h = q;
                }
            }
            let (first, last) = (a >> SUMMARY_SHIFT, (end - 1) >> SUMMARY_SHIFT);
            if last - first >= BIG_PAGES {
                h = u64::MAX;
            } else if !self.summary.is_empty() {
                for page in first..=last {
                    let v = self.summary[summary_bucket(page)];
                    if v > h {
                        h = v;
                    }
                }
            }
            if h > done {
                hi[i] = h;
                if h > top {
                    top = h;
                }
            }
        }
        if top <= done || done == u64::MAX {
            return None;
        }
        if let Some(c) = c.as_deref_mut() {
            c.scanned = true;
        }
        for (&s, r) in self.by_seq.range(done + 1..=top).rev() {
            if let Some(c) = c.as_deref_mut() {
                c.visited += 1;
            }
            for (i, &(a, n)) in reads.iter().enumerate() {
                if hi[i] >= s {
                    if let Some(c) = c.as_deref_mut() {
                        c.tests += 1;
                    }
                    if r.overlaps(a, n) {
                        if let Some(c) = c.as_deref_mut() {
                            c.first = c.visited == 1;
                        }
                        return Some(s);
                    }
                }
            }
        }
        None
    }

    pub fn clear(&mut self) {
        self.by_seq.clear();
        self.summary.clear();
        self.big.clear();
    }

    /// Total disjoint ranges over all batches (diagnostics).
    pub fn ranges(&self) -> usize {
        self.by_seq.values().map(Ranges::len).sum()
    }
}

/// `DS_LOG_STATS=1` census of the logs' locked lookups and notes (diagnosis;
/// off: one load of a flag, no counters).
pub mod census {
    use super::*;
    use std::time::Instant;

    pub fn on() -> bool {
        static W: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *W.get_or_init(|| std::env::var("DS_LOG_STATS").ok().as_deref() == Some("1"))
    }

    /// One lookup's counts.
    #[derive(Default)]
    pub struct Scan {
        pub scanned: bool,
        pub visited: u64,
        pub tests: u64,
        pub first: bool,
    }

    static LOOKUPS: AtomicU64 = AtomicU64::new(0);
    static SCANNED: AtomicU64 = AtomicU64::new(0);
    static VISITED: AtomicU64 = AtomicU64::new(0);
    static TESTS: AtomicU64 = AtomicU64::new(0);
    static FIRST: AtomicU64 = AtomicU64::new(0);
    static LOOK_SAMPLES: AtomicU64 = AtomicU64::new(0);
    static LOOK_NS: AtomicU64 = AtomicU64::new(0);
    static NOTES: AtomicU64 = AtomicU64::new(0);
    static INSERTED: AtomicU64 = AtomicU64::new(0);
    static NOTE_SAMPLES: AtomicU64 = AtomicU64::new(0);
    static NOTE_NS: AtomicU64 = AtomicU64::new(0);
    static PRUNES: AtomicU64 = AtomicU64::new(0);
    static PRUNED: AtomicU64 = AtomicU64::new(0);
    static PRUNE_SAMPLES: AtomicU64 = AtomicU64::new(0);
    static PRUNE_NS: AtomicU64 = AtomicU64::new(0);
    /// Bit 2 mismatches: always counted.
    static MISMATCHES: AtomicU64 = AtomicU64::new(0);

    /// One in 64 is timed (`n` is the running count of the event).
    #[inline]
    fn sampled(n: u64) -> Option<Instant> {
        if n % 64 == 0 { Some(Instant::now()) } else { None }
    }

    pub fn start_lookup() -> Option<Instant> {
        if !on() {
            return None;
        }
        sampled(LOOKUPS.fetch_add(1, Ordering::Relaxed))
    }

    pub fn end_lookup(t: Option<Instant>, c: &Scan) {
        if !on() {
            return;
        }
        if c.scanned {
            SCANNED.fetch_add(1, Ordering::Relaxed);
            VISITED.fetch_add(c.visited, Ordering::Relaxed);
            TESTS.fetch_add(c.tests, Ordering::Relaxed);
            if c.first {
                FIRST.fetch_add(1, Ordering::Relaxed);
            }
        }
        if let Some(t) = t {
            LOOK_SAMPLES.fetch_add(1, Ordering::Relaxed);
            LOOK_NS.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
    }

    pub fn start_note() -> Option<Instant> {
        if !on() {
            return None;
        }
        sampled(NOTES.fetch_add(1, Ordering::Relaxed))
    }

    pub fn end_note(t: Option<Instant>, ranges: u64) {
        if !on() {
            return;
        }
        INSERTED.fetch_add(ranges, Ordering::Relaxed);
        if let Some(t) = t {
            NOTE_SAMPLES.fetch_add(1, Ordering::Relaxed);
            NOTE_NS.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
    }

    pub fn start_prune() -> Option<Instant> {
        if !on() {
            return None;
        }
        sampled(PRUNES.fetch_add(1, Ordering::Relaxed))
    }

    pub fn end_prune(t: Option<Instant>, dropped: u64) {
        if !on() {
            return;
        }
        PRUNED.fetch_add(dropped, Ordering::Relaxed);
        if let Some(t) = t {
            PRUNE_SAMPLES.fetch_add(1, Ordering::Relaxed);
            PRUNE_NS.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
    }

    #[cold]
    pub fn mismatch(reads: &[(u64, u64)], got: Option<u64>, want: Option<u64>, done: u64) {
        let n = MISMATCHES.fetch_add(1, Ordering::Relaxed);
        if n < 20 {
            eprintln!("log_scan MISMATCH #{n}: bounded {got:?}, full scan {want:?}, done {done}, reads {reads:x?}");
        }
    }

    pub fn reset() {
        for a in [&LOOKUPS, &SCANNED, &VISITED, &TESTS, &FIRST, &LOOK_SAMPLES, &LOOK_NS, &NOTES, &INSERTED, &NOTE_SAMPLES, &NOTE_NS, &PRUNES, &PRUNED, &PRUNE_SAMPLES, &PRUNE_NS, &MISMATCHES] {
            a.store(0, Ordering::Relaxed);
        }
    }

    fn avg(ns: u64, n: u64) -> u64 {
        if n == 0 { 0 } else { ns / n }
    }

    /// The status-line part ("" when neither the census nor bit 2 has anything).
    pub fn part() -> String {
        let mm = MISMATCHES.load(Ordering::Relaxed);
        if !on() {
            return if mm != 0 { format!("    log_scan mismatches {mm}\n") } else { String::new() };
        }
        let (look, scanned) = (LOOKUPS.load(Ordering::Relaxed), SCANNED.load(Ordering::Relaxed));
        let per = |v: &AtomicU64| v.load(Ordering::Relaxed) as f64 / scanned.max(1) as f64;
        format!(
            "    write logs census: locked lookups {look}, ordered {scanned} (batches visited {:.2}, read-vs-batch tests {:.1}, first batch hit {}; sampled hold {} ns); notes {} ({} ranges; sampled {} ns), prune calls {} ({} batches freed; sampled {} ns); log_scan mismatches {mm}\n",
            per(&VISITED),
            per(&TESTS),
            FIRST.load(Ordering::Relaxed),
            avg(LOOK_NS.load(Ordering::Relaxed), LOOK_SAMPLES.load(Ordering::Relaxed)),
            NOTES.load(Ordering::Relaxed),
            INSERTED.load(Ordering::Relaxed),
            avg(NOTE_NS.load(Ordering::Relaxed), NOTE_SAMPLES.load(Ordering::Relaxed)),
            PRUNES.load(Ordering::Relaxed),
            PRUNED.load(Ordering::Relaxed),
            avg(PRUNE_NS.load(Ordering::Relaxed), PRUNE_SAMPLES.load(Ordering::Relaxed)),
        )
    }
}

#[cfg(test)]
mod summary_tests {
    use super::*;

    /// The summary never hides a write of an unfinished batch.
    #[test]
    fn summary_keeps_every_unfinished_write() {
        let mut s = SeqRanges::new();
        s.insert(5, 0x1_0000_0000, 0x100);
        s.insert(6, 0x2_0000_0000, 0x1000_0000); // big: 256 MiB
        assert_eq!(s.latest(&[(0x1_0000_0080, 4)], 0), Some(5));
        assert_eq!(s.latest(&[(0x2_0800_0000, 4)], 0), Some(6));
        assert_eq!(s.latest(&[(0x3_0000_0000, 4)], 0), None);
        // Completed batches no longer count.
        s.prune(5);
        assert_eq!(s.latest(&[(0x1_0000_0080, 4)], 5), None);
        assert_eq!(s.latest(&[(0x2_0800_0000, 4)], 5), Some(6));
        s.prune(6);
        assert_eq!(s.latest(&[(0x2_0800_0000, 4)], 6), None);
        assert!(s.big.is_empty());
    }
}

#[cfg(test)]
mod scan_tests {
    use super::*;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn below(&mut self, n: u64) -> u64 {
            self.next() % n.max(1)
        }
    }

    /// An address window small enough to collide, in a few areas (one at the
    /// top of the space); sizes from a word to a pointer window (big).
    fn rand_range(g: &mut Rng) -> (u64, u64) {
        let area = [0x1_0000_0000u64, 0x2_0000_0000, 0x3_8000_0000, u64::MAX - 0x2000_0000][g.below(4) as usize];
        let a = (area + g.below(0x0400_0000)) & !3;
        let n = match g.below(10) {
            0 => 0,
            1..=5 => 1 + g.below(256),
            6..=7 => 1 + g.below(0x2_0000),
            8 => 1 + g.below(0x40_0000),
            _ => 0x40_0000 + g.below(0x1000_0000),
        };
        (a, n)
    }

    /// Bounded and full scans agree over random writes, prunes and reads,
    /// with the rebuilt and the cloned insert.
    #[test]
    fn bounded_latest_matches_full_scan() {
        let mut g = Rng(0x1234_5678_9abc_def1);
        let (mut found, mut none) = (0u64, 0u64);
        for round in 0..300 {
            let mut s = SeqRanges::new();
            let mut done = 0u64;
            let mut seq = 0u64;
            let clone_path = round % 2 == 1;
            for _step in 0..80 {
                match g.below(10) {
                    0..=4 => {
                        seq += 1 + g.below(2);
                        let mut r = Ranges::default();
                        for _ in 0..1 + g.below(6) {
                            let (a, n) = rand_range(&mut g);
                            r.insert(a, n);
                        }
                        if clone_path {
                            s.by_seq.insert(seq, r.clone());
                            for (a, n) in r.iter() {
                                s.summarize(seq, a, n);
                            }
                        } else {
                            s.insert_all(seq, &r);
                        }
                        if g.below(4) == 0 {
                            let (a, n) = rand_range(&mut g);
                            s.insert(seq, a, n);
                        }
                    }
                    5 => {
                        done = done.max(seq.saturating_sub(g.below(6)));
                        s.prune(done);
                    }
                    6 => done = done.max(seq.saturating_sub(g.below(8))), // done ahead of the prune
                    _ => {}
                }
                for _ in 0..4 {
                    let nreads = match g.below(8) {
                        0 => 0,
                        1 => 65 + g.below(8) as usize,
                        2 => 64,
                        _ => 1 + g.below(12) as usize,
                    };
                    let reads: Vec<(u64, u64)> = (0..nreads).map(|_| rand_range(&mut g)).collect();
                    let want = s.latest_plain(&reads, done);
                    assert_eq!(s.latest_bounded(&reads, done, None), want, "reads {reads:x?} done {done}");
                    let mut c = census::Scan::default();
                    assert_eq!(s.latest_bounded(&reads, done, Some(&mut c)), want);
                    if want.is_some() {
                        found += 1;
                    } else {
                        none += 1;
                    }
                }
            }
        }
        assert!(found > 500 && none > 500, "weak coverage: {found} hits, {none} misses");
        // The empty log.
        assert_eq!(SeqRanges::new().latest_bounded(&[(0, 4)], 0, None), None);
        assert_eq!(SeqRanges::new().latest_bounded(&[(0, 4)], u64::MAX, None), None);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn collect(r: &Ranges) -> Vec<(u64, u64)> {
        r.iter().collect()
    }

    #[test]
    fn coalesces_overlapping_and_touching() {
        let mut r = Ranges::default();
        r.insert(100, 10); // [100,110)
        r.insert(120, 10); // [120,130)
        assert_eq!(collect(&r), vec![(100, 10), (120, 10)]);
        r.insert(110, 10); // touches both -> [100,130)
        assert_eq!(collect(&r), vec![(100, 30)]);
        r.insert(105, 5); // contained
        assert_eq!(collect(&r), vec![(100, 30)]);
        r.insert(90, 200); // covers all -> [90,290)
        assert_eq!(collect(&r), vec![(90, 200)]);
        r.insert(400, 0); // empty: ignored
        assert_eq!(r.len(), 1);
        r.insert(300, 10);
        r.insert(320, 10);
        r.insert(295, 30); // [295,325) overlaps both -> [295,330)
        assert_eq!(collect(&r), vec![(90, 200), (295, 35)]);
    }

    #[test]
    fn overlap_queries() {
        let mut r = Ranges::default();
        r.insert(100, 10);
        r.insert(200, 50);
        assert!(!r.overlaps(0, 100)); // ends where the first starts
        assert!(r.overlaps(0, 101));
        assert!(r.overlaps(109, 1));
        assert!(!r.overlaps(110, 90)); // the gap exactly
        assert!(r.overlaps(110, 91));
        assert!(r.overlaps(150, 1000));
        assert!(!r.overlaps(250, 10));
        assert!(!r.overlaps(105, 0));
        assert!(r.overlaps_any(&[(0, 1), (240, 20)]));
        assert!(!r.overlaps_any(&[(0, 1), (250, 20)]));
        // A huge range at the top of the address space.
        r.insert(u64::MAX - 10, 100);
        assert!(r.overlaps(u64::MAX - 1, 1));
    }

    #[test]
    fn containment() {
        let mut r = Ranges::default();
        r.insert(100, 10);
        r.insert(110, 10); // touching: one range [100,120)
        r.insert(200, 50);
        assert!(r.contains(100, 20));
        assert!(r.contains(105, 5));
        assert!(!r.contains(95, 10)); // starts before
        assert!(!r.contains(115, 10)); // runs past the end
        assert!(!r.contains(150, 1)); // the gap
        assert!(!r.contains(110, 100)); // spans the gap
        assert!(r.contains(249, 1));
        assert!(!r.contains(250, 1));
        assert!(r.contains(7, 0)); // empty
    }

    #[test]
    fn overlap_tests_match_brute_force_with_big_ranges() {
        // xorshift: deterministic pseudo-random ranges, small (bytes to a
        // few pages) and big (over FILTER_BIG_PAGES pages of 64 KiB).
        let mut x = 0x2545_F491_4F6C_DD1Du64;
        let mut next = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        for round in 0..20 {
            let mut r = Ranges::new();
            let mut set: Vec<(u64, u64)> = Vec::new();
            for k in 0..200 {
                let a = 0x10_0000_0000 + (next() % (1 << 34)) / 4 * 4;
                let n = if next() % 16 == 0 { (64 + next() % 4096) << 16 } else { 4 + next() % (3 << 16) };
                if k % 23 == 22 && !set.is_empty() {
                    // Remove part of an inserted range.
                    let (s, e) = set[(next() % set.len() as u64) as usize];
                    let cut = (s + (e - s) / 3, (e - s) / 3 + 1);
                    r.remove(cut.0, cut.1);
                    let (cs, ce) = (cut.0, cut.0 + cut.1);
                    let mut out = Vec::new();
                    for &(s, e) in &set {
                        if e <= cs || ce <= s {
                            out.push((s, e));
                        } else {
                            if s < cs {
                                out.push((s, cs));
                            }
                            if ce < e {
                                out.push((ce, e));
                            }
                        }
                    }
                    set = out;
                } else {
                    r.insert(a, n);
                    set.push((a, a + n));
                }
            }
            for _ in 0..2000 {
                let a = 0x10_0000_0000 + (next() % (1 << 34)) / 4 * 4;
                let n = if next() % 8 == 0 { (1 + next() % 128) << 16 } else { 4 + next() % 256 };
                let want = set.iter().any(|&(s, e)| s < a + n && a < e);
                assert_eq!(r.overlaps(a, n), want, "round {round}: [{a:#x}, +{n:#x})");
            }
            // Queries inside the inserted ranges always overlap.
            for &(s, e) in &set {
                assert!(r.overlaps(s, 4.min(e - s)), "round {round}: inside [{s:#x}, {e:#x})");
            }
        }
    }

    #[test]
    fn remove_and_intersect() {
        let mut r = Ranges::default();
        r.insert(100, 100); // [100,200)
        r.insert(300, 50); // [300,350)
        assert_eq!(r.intersect(150, 200), vec![(150, 50), (300, 50)]);
        assert_eq!(r.intersect(0, 100), vec![]);
        assert_eq!(r.intersect(320, 10), vec![(320, 10)]);
        r.remove(120, 10); // splits the first
        assert_eq!(collect(&r), vec![(100, 20), (130, 70), (300, 50)]);
        r.remove(190, 120); // trims the second, cuts the third's start
        assert_eq!(collect(&r), vec![(100, 20), (130, 60), (310, 40)]);
        r.remove(0, 1000);
        assert!(r.is_empty());
        r.insert(10, 10);
        r.remove(10, 0); // empty: no change
        assert_eq!(collect(&r), vec![(10, 10)]);
    }

    #[test]
    fn latest_writer_by_sequence() {
        let mut s = SeqRanges::default();
        s.insert(5, 100, 10);
        s.insert(7, 105, 10);
        s.insert(9, 500, 10);
        assert_eq!(s.latest(&[(100, 1)], 0), Some(5));
        assert_eq!(s.latest(&[(108, 1)], 0), Some(7));
        assert_eq!(s.latest(&[(108, 1)], 7), None); // 5 and 7 completed
        assert_eq!(s.latest(&[(0, 1000)], 0), Some(9));
        assert_eq!(s.latest(&[(200, 10)], 0), None);
        s.prune(7);
        assert_eq!(s.latest(&[(100, 20)], 0), None);
        assert_eq!(s.ranges(), 1);
    }
}
