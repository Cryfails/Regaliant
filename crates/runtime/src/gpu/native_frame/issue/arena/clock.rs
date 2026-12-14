//! The live content clock: what `Arena::content_stamp` and `Arena::unchanged_since` answer for the live engine, so a home made from
//! guest bytes (a direct texture upload, `images/stagingretire.rs`) keeps a stamp the walk's seal can judge (`Content::Guest`).
//!
//! A stamp names one moment of the live histories: the arena's range mark (`Arena::range_mark`: the native buffer, CP and image-ledger
//! writes, the deferred CP effects, the guest map generation and the CPU write events of `copyfresh`), taken BEFORE the reader reads a
//! byte. Equal marks share one stamp. A verdict over guest ranges is [`Fresh::Unchanged`] only when, for every range:
//! * the CPU cannot have stored there unseen ([`CpuWriters`]): the game's code stores into CPU-writable pages with no event
//!   (`copyfresh::Basis::WritablePages`), so such a range is [`Unknown::CpuUntracked`], never fresh. The live proof is the kernel map's
//!   own ([`DirectMemory`]): the range is one direct backing that no CPU-writable mapping and no alias mapping ever exposed in its
//!   lifetime (`mem::direct_backing_protected_parts`), and no port write, protection change or stream chunk event named it since the
//!   mark (`copyfresh`); an event log that lost the mark is [`Unknown::HistoryLost`];
//! * the arena's histories still reach the mark and say nothing touched it since (`Arena::range_unchanged`: `Some(true)`); `None` (a
//!   lost history, a writable import alias) is [`Unknown::HistoryLost`]. A backing's lifetime cannot end under a mapped range without an
//!   unmap of it, which the map history names.
//!
//! Strict: a stamp of 0, one this clock never issued or no longer holds, or one of another arena is unknown. Nothing is fresh by default,
//! and a verdict says nothing about GPU completion, transfer or presentation: only that the bytes the reader read are still the memory's.
//!
//! Cost: a stamp is one lock, one compare with the newest entry and at most one push (bounded: [`STAMPS_KEPT`]). A verdict is one binary
//! search and, per range, one event-table lookup, one map lookup under the memory manager's lock and the arena's `range_unchanged`. No
//! guest byte is read, no page is watched, nothing runs per frame.

use super::super::super::compute::GuestRange;
use super::super::super::copyfresh;
use super::super::seam::RangeMark;
use parking_lot::Mutex;
use std::collections::VecDeque;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// The most marks one clock keeps: a stamp older than the oldest kept is [`Unknown::StampDropped`] (its home is made again).
pub const STAMPS_KEPT: usize = 1 << 14;

/// Why a verdict is not proven either way. Each is a refusal to call the bytes fresh, never a default.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Unknown {
    /// Stamp 0 or a number this clock never issued.
    NotIssued,
    /// The clock dropped the stamp's mark (more than [`STAMPS_KEPT`] newer moments).
    StampDropped,
    /// The stamp was taken over another arena: its cursors are not this arena's.
    OtherArena,
    /// A history lost the mark (the map log, the range log, the CPU event table) or an alias makes it not this range's.
    HistoryLost,
    /// The game's CPU code may store into the range with no event (a CPU-writable or aliased mapping, or not one direct backing).
    CpuUntracked,
    /// A range does not fit the guest address space.
    Range,
}

impl Unknown {
    pub fn name(self) -> &'static str {
        match self {
            Unknown::NotIssued => "content_stamp_not_issued",
            Unknown::StampDropped => "content_stamp_dropped",
            Unknown::OtherArena => "content_stamp_other_arena",
            Unknown::HistoryLost => "content_history_lost",
            Unknown::CpuUntracked => "content_cpu_untracked",
            Unknown::Range => "content_range_invalid",
        }
    }
}

/// What changed a range after the stamp.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Change {
    /// A CPU-side event (a port write, a protection or map change, a stream chunk) named it.
    CpuEvent,
    /// The arena's histories name a write over it (native buffer or image work, a CP effect, a remap of it).
    Recorded,
}

impl Change {
    pub fn name(self) -> &'static str {
        match self {
            Change::CpuEvent => "content_changed_cpu_event",
            Change::Recorded => "content_changed_recorded",
        }
    }
}

/// The answer for the ranges a reader read after a stamp.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fresh {
    /// Every history reaches the stamp and proves no byte of the ranges changed since.
    Unchanged,
    /// A history names a change.
    Changed(Change),
    /// Nothing is proven.
    Unknown(Unknown),
}

impl Fresh {
    pub fn is_unchanged(self) -> bool {
        self == Fresh::Unchanged
    }

    pub fn name(self) -> &'static str {
        match self {
            Fresh::Unchanged => "content_unchanged",
            Fresh::Changed(c) => c.name(),
            Fresh::Unknown(u) => u.name(),
        }
    }
}

/// What the CPU may have done to one range since a mark.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CpuReach {
    /// No CPU store can have reached it unseen, and no event named it since the mark.
    Excluded,
    /// An event named it since the mark.
    Event,
    /// The event table lost the mark.
    Lost,
    /// The game's code may store there with no event.
    Untracked,
}

/// Where the clock asks what the CPU may have written.
pub trait CpuWriters {
    fn reach(&self, r: GuestRange, since: RangeMark) -> CpuReach;
}

/// The live answer: the engine's CPU event table (`copyfresh::global`) and the kernel map's writer proof of direct memory.
pub struct DirectMemory;

impl CpuWriters for DirectMemory {
    fn reach(&self, r: GuestRange, since: RangeMark) -> CpuReach {
        let Some(end) = r.base.checked_add(r.len) else { return CpuReach::Untracked };
        // The event table's lock is a leaf: it is released before the memory manager's is taken.
        if let Some(reach) = events_reach(copyfresh::global(), r.base, end, since.copies) {
            return reach;
        }
        let Some(backing) = crate::mem::direct_backing(r.base, end) else { return CpuReach::Untracked };
        let Some(phys_end) = backing.physical.checked_add(backing.len) else { return CpuReach::Untracked };
        if covers(&crate::mem::direct_backing_protected_parts(backing), backing.physical, phys_end) {
            CpuReach::Excluded
        } else {
            CpuReach::Untracked
        }
    }
}

/// What the event table says of `lo..hi` since cursor `since`: None when it names nothing (one atomic load when it has no news).
fn events_reach(table: &copyfresh::Freshness, lo: u64, hi: u64, since: u64) -> Option<CpuReach> {
    if table.latest() == since {
        return None;
    }
    match table.changed_parts(lo, hi, since) {
        None => Some(CpuReach::Lost),
        Some(parts) if !parts.is_empty() => Some(CpuReach::Event),
        Some(_) => None,
    }
}

/// Whether the sorted, disjoint `parts` hold every byte of `lo..hi`.
fn covers(parts: &[(u64, u64)], lo: u64, hi: u64) -> bool {
    let mut at = lo;
    for &(a, b) in parts {
        if a > at {
            return false;
        }
        at = at.max(b);
        if at >= hi {
            return true;
        }
    }
    at >= hi
}

#[derive(Default)]
struct Counts {
    stamps: AtomicU64,
    shared: AtomicU64,
    unchanged: AtomicU64,
    changed: AtomicU64,
    unknown_stamp: AtomicU64,
    unknown_history: AtomicU64,
    unknown_cpu: AtomicU64,
}

struct Ring {
    /// The newest stamp issued (0: none).
    next: u64,
    /// (stamp, arena, mark), stamps ascending.
    marks: VecDeque<(u64, usize, RangeMark)>,
}

/// Stamps over range marks, per arena (see the module text).
pub struct ContentClock {
    ring: Mutex<Ring>,
    cap: usize,
    n: Counts,
}

impl Default for ContentClock {
    fn default() -> Self {
        Self::with_capacity(STAMPS_KEPT)
    }
}

impl ContentClock {
    pub fn with_capacity(cap: usize) -> ContentClock {
        ContentClock { ring: Mutex::new(Ring { next: 0, marks: VecDeque::new() }), cap: cap.max(1), n: Counts::default() }
    }

    /// The stamp of now for arena `arena` (an identity the caller keeps for the arena's life, e.g. its address), from the arena's range
    /// mark taken just before (`Arena::range_mark`). None without a mark: the arena keeps no durable history, and nothing is remembered.
    pub fn stamp(&self, arena: usize, mark: Option<RangeMark>) -> Option<u64> {
        let mark = mark?;
        let mut g = self.ring.lock();
        if let Some(&(id, owner, last)) = g.marks.back() && owner == arena && last == mark {
            self.n.shared.fetch_add(1, Relaxed);
            return Some(id);
        }
        g.next += 1;
        let id = g.next;
        g.marks.push_back((id, arena, mark));
        if g.marks.len() > self.cap {
            g.marks.pop_front();
        }
        self.n.stamps.fetch_add(1, Relaxed);
        Some(id)
    }

    /// The mark stamp `stamp` of arena `arena` names.
    pub fn mark_of(&self, arena: usize, stamp: u64) -> Result<RangeMark, Unknown> {
        let g = self.ring.lock();
        if stamp == 0 || stamp > g.next {
            return Err(Unknown::NotIssued);
        }
        let i = g.marks.partition_point(|e| e.0 < stamp);
        match g.marks.get(i) {
            Some(&(id, owner, mark)) if id == stamp => if owner == arena { Ok(mark) } else { Err(Unknown::OtherArena) },
            _ => Err(Unknown::StampDropped),
        }
    }

    /// Whether the ranges `(start, length)` a reader of arena `arena` read after `stamp` still hold what it read: `history` is the arena's
    /// `range_unchanged`, `cpu` what the CPU may have written. The first range that is not proven ends the walk. A zero length is nothing.
    pub fn verdict(
        &self, arena: usize, ranges: &[(u64, u64)], stamp: u64, history: &dyn Fn(GuestRange, RangeMark) -> Option<bool>,
        cpu: &dyn CpuWriters,
    ) -> Fresh {
        let fresh = self.judge(arena, ranges, stamp, history, cpu);
        let n = &self.n;
        let count = match fresh {
            Fresh::Unchanged => &n.unchanged,
            Fresh::Changed(_) => &n.changed,
            Fresh::Unknown(Unknown::CpuUntracked) => &n.unknown_cpu,
            Fresh::Unknown(Unknown::HistoryLost | Unknown::Range) => &n.unknown_history,
            Fresh::Unknown(_) => &n.unknown_stamp,
        };
        count.fetch_add(1, Relaxed);
        fresh
    }

    fn judge(
        &self, arena: usize, ranges: &[(u64, u64)], stamp: u64, history: &dyn Fn(GuestRange, RangeMark) -> Option<bool>,
        cpu: &dyn CpuWriters,
    ) -> Fresh {
        // The ring's lock is released before any history is asked (they take their own).
        let mark = match self.mark_of(arena, stamp) {
            Ok(mark) => mark,
            Err(u) => return Fresh::Unknown(u),
        };
        for &(base, len) in ranges {
            if len == 0 {
                continue;
            }
            if base.checked_add(len).is_none() {
                return Fresh::Unknown(Unknown::Range);
            }
            let r = GuestRange { base, len };
            match cpu.reach(r, mark) {
                CpuReach::Excluded => {}
                CpuReach::Event => return Fresh::Changed(Change::CpuEvent),
                CpuReach::Lost => return Fresh::Unknown(Unknown::HistoryLost),
                CpuReach::Untracked => return Fresh::Unknown(Unknown::CpuUntracked),
            }
            match history(r, mark) {
                Some(true) => {}
                Some(false) => return Fresh::Changed(Change::Recorded),
                None => return Fresh::Unknown(Unknown::HistoryLost),
            }
        }
        Fresh::Unchanged
    }

    /// The `NFRAME LIVE` fields of the clock: counts of answers, never of GPU work.
    pub fn row(&self) -> String {
        let n = &self.n;
        let g = |a: &AtomicU64| a.load(Relaxed);
        format!(
            "content_stamps={} content_stamps_shared={} content_unchanged={} content_changed={} content_unknown_stamp={} content_history_lost={} content_cpu_untracked={}",
            g(&n.stamps), g(&n.shared), g(&n.unchanged), g(&n.changed), g(&n.unknown_stamp), g(&n.unknown_history), g(&n.unknown_cpu)
        )
    }
}

/// The live engine's clock (one per process: an arena's stamps are told apart by its identity).
pub fn live() -> &'static ContentClock {
    static C: OnceLock<ContentClock> = OnceLock::new();
    C.get_or_init(ContentClock::default)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mark(touched: u64) -> RangeMark {
        RangeMark { touched, image: 1, cp: 2, map: 3, copies: 4 }
    }

    struct Cpu(CpuReach);
    impl CpuWriters for Cpu {
        fn reach(&self, _r: GuestRange, _since: RangeMark) -> CpuReach {
            self.0
        }
    }

    const QUIET: &dyn Fn(GuestRange, RangeMark) -> Option<bool> = &|_, _| Some(true);

    #[test]
    fn a_protected_range_no_history_touched_is_unchanged_and_each_other_answer_is_not() {
        let c = ContentClock::default();
        let s = c.stamp(1, Some(mark(10))).unwrap();
        let ranges = [(0x10_0000, 0x1000)];
        assert_eq!(c.verdict(1, &ranges, s, QUIET, &Cpu(CpuReach::Excluded)), Fresh::Unchanged);
        // Negative controls, one per history.
        assert_eq!(c.verdict(1, &ranges, s, QUIET, &Cpu(CpuReach::Untracked)), Fresh::Unknown(Unknown::CpuUntracked));
        assert_eq!(c.verdict(1, &ranges, s, QUIET, &Cpu(CpuReach::Lost)), Fresh::Unknown(Unknown::HistoryLost));
        assert_eq!(c.verdict(1, &ranges, s, QUIET, &Cpu(CpuReach::Event)), Fresh::Changed(Change::CpuEvent));
        assert_eq!(c.verdict(1, &ranges, s, &|_, _| Some(false), &Cpu(CpuReach::Excluded)), Fresh::Changed(Change::Recorded));
        assert_eq!(c.verdict(1, &ranges, s, &|_, _| None, &Cpu(CpuReach::Excluded)), Fresh::Unknown(Unknown::HistoryLost));
        assert!(c.row().contains("content_unchanged=1") && c.row().contains("content_cpu_untracked=1"), "{}", c.row());
    }

    #[test]
    fn the_history_is_asked_with_the_stamps_own_mark_and_each_range() {
        let c = ContentClock::default();
        let s = c.stamp(1, Some(mark(10))).unwrap();
        let later = c.stamp(1, Some(mark(11))).unwrap();
        assert!(later > s);
        let seen = std::cell::RefCell::new(Vec::new());
        let history = |r: GuestRange, m: RangeMark| {
            seen.borrow_mut().push((r.base, r.len, m.touched));
            Some(r.base != 0x3000)
        };
        assert_eq!(c.verdict(1, &[(0x1000, 0x10), (0x2000, 0), (0x3000, 4)], s, &history, &Cpu(CpuReach::Excluded)), Fresh::Changed(Change::Recorded));
        assert_eq!(*seen.borrow(), vec![(0x1000, 0x10, 10), (0x3000, 4, 10)], "an empty range is nothing; the second range answers");
    }

    #[test]
    fn equal_marks_share_a_stamp_and_no_mark_gives_none() {
        let c = ContentClock::default();
        assert_eq!(c.stamp(1, None), None, "an arena without a durable history keeps no stamp");
        let a = c.stamp(1, Some(mark(5))).unwrap();
        assert_eq!(c.stamp(1, Some(mark(5))), Some(a));
        assert_ne!(c.stamp(2, Some(mark(5))), Some(a), "another arena's moment is its own");
        assert!(c.stamp(1, Some(mark(6))).unwrap() > a);
    }

    #[test]
    fn stamps_never_issued_dropped_or_of_another_arena_are_unknown() {
        let c = ContentClock::with_capacity(2);
        let a = c.stamp(1, Some(mark(1))).unwrap();
        let ex = Cpu(CpuReach::Excluded);
        assert_eq!(c.verdict(1, &[(0x1000, 4)], 0, QUIET, &ex), Fresh::Unknown(Unknown::NotIssued));
        assert_eq!(c.verdict(1, &[(0x1000, 4)], a + 1, QUIET, &ex), Fresh::Unknown(Unknown::NotIssued));
        assert_eq!(c.verdict(2, &[(0x1000, 4)], a, QUIET, &ex), Fresh::Unknown(Unknown::OtherArena));
        c.stamp(1, Some(mark(2)));
        c.stamp(1, Some(mark(3)));
        assert_eq!(c.verdict(1, &[(0x1000, 4)], a, QUIET, &ex), Fresh::Unknown(Unknown::StampDropped));
        assert_eq!(c.verdict(1, &[(u64::MAX - 1, 4)], a + 2, QUIET, &ex), Fresh::Unknown(Unknown::Range));
    }

    #[test]
    fn the_event_table_names_a_change_over_the_range_only_and_a_lost_log_is_unknown() {
        let t = copyfresh::Freshness::with_limit(4);
        let since = t.latest();
        assert_eq!(events_reach(&t, 0x1000, 0x2000, since), None, "no news");
        t.invalidate(0x5000, 0x100, copyfresh::Event::StreamChunk);
        assert_eq!(events_reach(&t, 0x1000, 0x2000, since), None, "an event elsewhere names nothing here");
        t.invalidate(0x1ff0, 0x100, copyfresh::Event::PortWrite);
        assert_eq!(events_reach(&t, 0x1000, 0x2000, since), Some(CpuReach::Event));
        let now = t.latest();
        t.invalidate_all();
        assert_eq!(events_reach(&t, 0x8000, 0x9000, now), Some(CpuReach::Lost));
    }

    #[test]
    fn coverage_needs_every_byte() {
        assert!(covers(&[(0, 4), (4, 8)], 0, 8));
        assert!(covers(&[(0, 16)], 4, 8));
        assert!(!covers(&[(0, 4), (5, 8)], 0, 8));
        assert!(!covers(&[(1, 8)], 0, 8));
        assert!(!covers(&[], 0, 8));
    }

    #[test]
    fn memory_the_kernel_map_does_not_hold_as_one_direct_backing_is_untracked() {
        // An address no mapping holds: no backing, so the CPU is never excluded (the safe side; another test's global event may
        // instead answer Event or Lost, which are not exclusion either).
        let r = GuestRange { base: 0x7fff_dead_0000, len: 0x1000 };
        assert_ne!(DirectMemory.reach(r, RangeMark { copies: copyfresh::global().latest(), ..mark(0) }), CpuReach::Excluded);
    }
}
