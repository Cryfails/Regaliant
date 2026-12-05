//! 7B.54 (count only): which destinations the PACKET_BIND "contents" bucket counted.
//!
//! The bucket counts a number; a one-step flip of that number cannot say whether the same destination moved. This
//! fixed table keeps one slot per identity (caller rva, member index, destination slot) with a hit count. It is
//! lock-free and wait-free: a slot is claimed by one compare-exchange of its key from zero, the count is a relaxed add,
//! and a table that cannot take another identity only counts an overflow. Nothing allocates on the draw path (the
//! report sorts a copy).

use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

const SLOTS: usize = 512;
const PROBES: usize = 64;
const PRESENT: u64 = 0x80;

pub(super) struct ContentsIds {
    keys: [AtomicU64; SLOTS],
    counts: [AtomicU64; SLOTS],
    overflow: AtomicU64,
}

/// rva in the high word, the member index in bits 8..32, then a present bit (so key 0 is the empty slot) and the
/// destination slot (0 = the constants slices, 1 = the resource table).
fn key(rva: u32, member: usize, slot: usize) -> u64 {
    (u64::from(rva) << 32) | ((member as u64 & 0xff_ffff) << 8) | PRESENT | (slot as u64 & 1)
}

impl ContentsIds {
    pub(super) const fn new() -> Self {
        Self { keys: [const { AtomicU64::new(0) }; SLOTS], counts: [const { AtomicU64::new(0) }; SLOTS], overflow: AtomicU64::new(0) }
    }

    pub(super) fn reset(&self) {
        for (key, count) in self.keys.iter().zip(&self.counts) {
            key.store(0, Relaxed);
            count.store(0, Relaxed);
        }
        self.overflow.store(0, Relaxed);
    }

    /// Counts one "contents" destination. No wait, no lock, no allocation.
    pub(super) fn note(&self, rva: u32, member: usize, slot: usize) {
        let want = key(rva, member, slot);
        let start = (want.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 55) as usize % SLOTS;
        for probe in 0..PROBES {
            let at = (start + probe) % SLOTS;
            let held = match self.keys[at].load(Relaxed) {
                0 => self.keys[at].compare_exchange(0, want, Relaxed, Relaxed).unwrap_or_else(|other| other),
                held => held,
            };
            if held == 0 || held == want {
                self.counts[at].fetch_add(1, Relaxed);
                return;
            }
        }
        self.overflow.fetch_add(1, Relaxed);
    }

    /// The identities and their counts, sorted by identity.
    fn sorted(&self) -> Vec<(u64, u64)> {
        let mut ids: Vec<(u64, u64)> = self.keys.iter().zip(&self.counts)
            .filter_map(|(key, count)| Some((key.load(Relaxed), count.load(Relaxed))).filter(|(key, _)| *key != 0))
            .collect();
        ids.sort_unstable();
        ids
    }

    /// One row: how many identities, the overflow, the total hits (equal to the contents bucket's destinations), and the
    /// sorted list as `rva:member:slot=count`.
    pub(super) fn render(&self, out: &mut String, label: &str) {
        let ids = self.sorted();
        let overflow = self.overflow.load(Relaxed);
        let contents = ids.iter().map(|(_, count)| count).sum::<u64>() + overflow;
        let _ = write!(out, "NPASS PACKET_BIND_CONTENTS label={label} identities={} overflow={overflow} contents={contents} ids=", ids.len());
        if ids.is_empty() { out.push_str("none"); }
        for (i, (key, count)) in ids.into_iter().enumerate() {
            if i != 0 { out.push(','); }
            let _ = write!(out, "{:#x}:{}:{}={count}", key >> 32, (key >> 8) & 0xff_ffff, key & 1);
        }
        out.push('\n');
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identities_are_counted_once_each_and_sorted() {
        let ids = ContentsIds::new();
        ids.note(0x2000, 3, 1);
        ids.note(0x1000, 7, 0);
        ids.note(0x2000, 3, 1);
        ids.note(0x1000, 2, 0);
        let mut out = String::new();
        ids.render(&mut out, "K2");
        assert_eq!(out, "NPASS PACKET_BIND_CONTENTS label=K2 identities=3 overflow=0 contents=4 ids=0x1000:2:0=1,0x1000:7:0=1,0x2000:3:1=2\n");
        ids.reset();
        out.clear();
        ids.render(&mut out, "K2");
        assert_eq!(out, "NPASS PACKET_BIND_CONTENTS label=K2 identities=0 overflow=0 contents=0 ids=none\n");
    }

    #[test]
    fn a_full_table_counts_overflow_and_never_blocks() {
        let ids = ContentsIds::new();
        for member in 0..SLOTS * 4 { ids.note(0x1000, member, 0); }
        let mut out = String::new();
        ids.render(&mut out, "K2");
        let row = out.lines().next().unwrap();
        let word = |name: &str| -> u64 {
            row.split(' ').find_map(|word| word.strip_prefix(name)).unwrap().parse().unwrap()
        };
        assert!(word("identities=") <= SLOTS as u64);
        assert!(word("overflow=") > 0, "{row}");
        assert_eq!(word("contents="), (SLOTS * 4) as u64, "{row}");
    }

    #[test]
    fn concurrent_notes_keep_every_hit() {
        let ids = ContentsIds::new();
        std::thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| for member in 0..100 { ids.note(0x1000, member, member & 1); });
            }
        });
        let sorted = ids.sorted();
        assert_eq!(sorted.len(), 100);
        assert!(sorted.iter().all(|(_, count)| *count == 4));
    }
}
