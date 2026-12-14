//! Held live images and the events that rewrite their memory (plan U7 follow-up of `copyfresh`; rows L1-ex3-0077, -0081,
//! L1-ex1-0141, L1-im2-0057).
//!
//! In live the GPU reads the game's memory in place, but an image the engine made from a texture's bytes (a detiled copy) holds
//! the bytes it read when it was made. Two sources say that memory under such an image was rewritten, both feed the held-copy
//! table of `copyfresh` as events (nothing is watched per frame or per page):
//! * the port's own writes into the guest (the kernel read path and the archive read, `wwprobe::note_port_write`),
//! * the game's own streaming code finishing a texture chunk ([`chunk_done`]: `CTexture::SetCurrentStreamingChunk`, the site
//!   eboot+0x901330 whose copy ends at +0x901465; r14 the texture, ebx the chunk; the completed interval is the chunk's base +
//!   offset and size, `engine::tex_chunk_hook`). A native PC engine takes a texture upload as an explicit event from the game's
//!   streaming code, and this is that event.
//!
//! What the store does with an event ([`Cursor`], `images/fresh.rs`): the event's range is read from the table's log once, joined
//! with the others, and every surface whose memory meets it is retired through the same path a decommit takes
//! (`ImageStore::retire_ranges`): its views leave the table, the image is freed only after every queue's last use of it is
//! finished (`RetireGate`: `imagelife`, each queue's last batch against its done value), and the next use of the base makes the
//! image again from the guest's current bytes (the normal creation path). Nothing is patched in place.
//!
//! * At a use of a held surface (the texture path): a surface that is a pure copy of bytes (a texture no recorded command wrote and
//!   native did not make) keeps the stamp the event counter had when it was made (taken before the read of the bytes, the order
//!   the stage memo keeps); an event over its memory numbered above the stamp (`Freshness::changed_since`) retires it before the
//!   use, so a draw never samples a copy an event already named stale. One atomic load when nothing happened since the stamp.
//! * At a flip (`ImageStore::reap`): pure copies are judged the same way; every other surface and parked image whose memory meets
//!   an event since the last flip is retired (an event over a render target's memory is not applied under a command that is
//!   recording into it, only at the flip).
//!
//! Strict: when the table dropped its events (an overflow or `invalidate_all`, the floor of `copyfresh`) every pure copy older than
//! the drop is retired (the safe side: each is made again once); surfaces that hold GPU-made contents are not guessed at (counted:
//! [`LOST`]). A rewrite that raised NO event (the game's
//! own code rewriting bytes in place, BOOT-RESULT-2) stays the named hole `live_copy_freshness_unproven`: the held copies the
//! store keeps at a flip that no event covers are counted under that name ([`FRESH_UNPROVEN`]); a shipped write watch is not
//! added here (owner D173: a per-flip watch is not native by default).
//!
//! What can be proved about that hole without resetting a shared mark (audit only, [`Watch`]; no freshness verdict changes): the
//! non-resetting question `mem::cell_watch::unwritten_since` is asked of each held copy's ranges, dated by the ledger stamp and map
//! generation taken in [`Cursor::born_now`] (before the bytes were read). A Windows write mark has no date and the game's own load of the
//! texture set one, so a marked page can never be told from a later in-place store: such a copy ([`Watch::Marked`]) cannot be
//! proved without a resetting take (`live::take_cell_marks`, a take every other mark consumer must be told of), and this module
//! does not take. Only a copy whose every page is unmarked and unreset since its stamp is proved ([`Watch::Unwritten`]). The
//! row says how many held copies are in each class and the first few registrations are traced with their ranges, so the 43
//! of `live_copy_freshness_unproven` are split into provable and not.
//!
//! Cost: per chunk or port write one interval insert and one log append in the table; per texture use one atomic load when no
//! event came since the surface's stamp, else one lock and one range lookup (`O(log n)`); per flip with news one read of the new
//! events, one sort and join of them and one binary search per held surface; one retire plus one creation per stale image; per flip
//! one pass over the held surfaces for the count. No guest memory read, nothing per draw or per page.

use super::copyfresh::{self, Event, Freshness, Since};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

mod hold;
pub mod hook;
pub mod publish;
#[cfg(test)]
pub(crate) use hook::COUNTER_LOCK;
pub use hook::{chunk_span_into, chunk_unproven_into, source_present, HOOK_ABSENT, HOOK_ABSENT_RETIRED};

/// The name of the hole: a held copy no event covers (the joined piece's refusal, `copyfresh::UNPROVEN`).
pub const UNPROVEN: &str = copyfresh::UNPROVEN;

/// Chunks the title's streaming code reported complete (`chunk_done` calls).
pub static CHUNKS: AtomicU64 = AtomicU64::new(0);
/// Surfaces retired at a flip because an event named their memory.
pub static RETIRED_FLIP: AtomicU64 = AtomicU64::new(0);
/// Surfaces retired at a use because an event named their memory.
pub static RETIRED_USE: AtomicU64 = AtomicU64::new(0);
/// Times the log lost events a store had not read yet (every pure copy was retired).
pub static LOST: AtomicU64 = AtomicU64::new(0);
/// Held pure copies at the last flip that no event covers (the hole [`UNPROVEN`]; a count, never a default).
pub static FRESH_UNPROVEN: AtomicU64 = AtomicU64::new(0);
/// Carried DCC metadata fills at the last flip whose memory no CPU writer was ever exposed to (`mem` direct allocation, no CPU-writable map or alias): the
/// title's CPU code cannot store there, so no event is owed (fixlive5d). A count of the fills held now.
pub static DCC_CARRIED_PROTECTED: AtomicU64 = AtomicU64::new(0);
/// DCC fill spans dropped since boot due to host writer exposure or remapping.
pub static DCC_CARRIED_CPU_WRITABLE: AtomicU64 = AtomicU64::new(0);
/// DCC fill spans dropped since boot for lack of a known direct backing.
pub static DCC_CARRIED_BACKING_UNKNOWN: AtomicU64 = AtomicU64::new(0);
/// Carried CPU-writable DCC fills held now under a write-watch claim (`mem::cell_watch`; G445): kept past a flip only while the watch proved the CPU left
/// their bytes alone. A count of fills, never of GPU work.
pub static DCC_CARRIED_WATCHED: AtomicU64 = AtomicU64::new(0);
/// Flip judgements since boot where a write-watch claim carried a CPU-writable fill, and where it refused one (the fill then dropped as before).
pub static DCC_CARRIED_WATCH_KEPT: AtomicU64 = AtomicU64::new(0);
pub static DCC_CARRIED_WATCH_REFUSED: AtomicU64 = AtomicU64::new(0);

/// Held pure copies at the last flip per write-watch class ([`Watch`]; a count of copies, never of draws). Audit only.
pub static WATCH_UNWRITTEN: AtomicU64 = AtomicU64::new(0);
pub static WATCH_MARKED: AtomicU64 = AtomicU64::new(0);
pub static WATCH_RESET: AtomicU64 = AtomicU64::new(0);
pub static WATCH_NO_BACKING: AtomicU64 = AtomicU64::new(0);
pub static WATCH_OTHER: AtomicU64 = AtomicU64::new(0);
pub static WATCH_UNDATED: AtomicU64 = AtomicU64::new(0);
/// Non-resetting write-watch queries made since boot (one per range of a copy at its registration, and again per flip only for a
/// copy whose class can still change). The cost tally of the audit.
pub static WATCH_QUERIES: AtomicU64 = AtomicU64::new(0);

/// What non-resetting write watching says of one held copy's memory since the stamp its store took before reading it. Audit only: it
/// proves a copy fresh when [`Watch::Unwritten`] and says nothing otherwise (a marked page is not evidence of a rewrite either).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Watch {
    /// No page of any range is marked and no take since the stamp reset a written one: the CPU stored nothing there since the stamp.
    Unwritten,
    /// A page is marked. A mark has no date (the game's load of the texture sets one), so a later store cannot be told from it. Sticky.
    Marked,
    /// A take since the stamp reset a written page here (the take's owner was told, this check was not). Sticky.
    Reset,
    /// A range has no one whole direct allocation under it, or no range was given. Sticky.
    NoBacking,
    /// Write watching refused for another named reason (off, section-backed, another guest view, the map moved, the lifetime).
    Other(&'static str),
    /// The store never saw the copy made, so no stamp dates a mark against it. Sticky until the copy is made again.
    Undated,
}

impl Watch {
    /// A class later flips cannot change while the copy and its ranges stay the same (a mark or a reset stays; a missing backing or
    /// stamp stays).
    fn sticky(self) -> bool {
        matches!(self, Watch::Marked | Watch::Reset | Watch::NoBacking | Watch::Undated)
    }
}

/// Held copies per [`Watch`] class.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WatchTally {
    pub unwritten: u64,
    pub marked: u64,
    pub reset: u64,
    pub no_backing: u64,
    pub other: u64,
    pub undated: u64,
}

/// The class of a copy from what the write watch said of each of its ranges (None: no whole direct allocation under the range). The
/// first range that is not proved decides, so a copy is [`Watch::Unwritten`] only if every range was asked and proved; no range at
/// all proves nothing.
fn classify(verdicts: impl IntoIterator<Item = Option<Result<(), crate::mem::cell_watch::Refusal>>>) -> Watch {
    use crate::mem::cell_watch::Refusal;
    let mut asked = false;
    for v in verdicts {
        asked = true;
        match v {
            None => return Watch::NoBacking,
            Some(Ok(())) => {}
            Some(Err(Refusal::Marked)) => return Watch::Marked,
            Some(Err(Refusal::Reset)) => return Watch::Reset,
            Some(Err(other)) => return Watch::Other(other.name()),
        }
    }
    if asked { Watch::Unwritten } else { Watch::NoBacking }
}

/// The class of the copy over `ranges` (`(start, len)`, each with its backing from `backings`) dated by `(ledger stamp, map generation)`.
fn judge_ranges(base: u64, ranges: &[(u64, u64)], backings: &[Option<crate::mem::DirectBacking>], dated: (u64, u64)) -> Watch {
    // (A Marked or Reset answer prints its own capped line, `cpu_watch verdict=`, naming this copy's base: `cell_watch::with_site`.)
    crate::mem::cell_watch::with_site("fresh_watch", base, || classify(ranges.iter().zip(backings).filter(|(r, _)| r.1 > 0).map(|(r, b)| {
        let backing = (*b)?;
        let end = r.0.checked_add(r.1)?;
        WATCH_QUERIES.fetch_add(1, Relaxed);
        Some(crate::mem::cell_watch::unwritten_since((r.0, end), backing, dated.0, dated.1))
    })))
}

/// The first registrations of copies are traced with their ranges and class (bounded).
fn trace_watch(base: u64, ranges: &[(u64, u64)], watch: Watch) {
    static SEEN: AtomicU64 = AtomicU64::new(0);
    if SEEN.load(Relaxed) >= 12 || SEEN.fetch_add(1, Relaxed) >= 12 {
        return;
    }
    crate::info!("NFRAME LIVE fresh_watch base={base:#x} ranges={ranges:x?} class={watch:?}");
}

/// The title finished a streamed texture chunk: guest `[base, base + len)` holds its final data. One event into the table.
pub fn chunk_done(base: u64, len: u64) {
    chunk_done_into(copyfresh::global(), base, len);
}

/// [`chunk_done`] into a given table (the unit tests' own).
pub fn chunk_done_into(table: &Freshness, base: u64, len: u64) {
    CHUNKS.fetch_add(1, Relaxed);
    table.invalidate(base, len, Event::StreamChunk);
}

/// The `NFRAME LIVE` fields of this module.
pub fn row() -> String {
    let g = |a: &AtomicU64| a.load(Relaxed);
    format!(
        "stream_chunks={} fresh_retired_flip={} fresh_retired_use={} fresh_events_lost={} {UNPROVEN}={} fresh_watch_unwritten={} fresh_watch_marked={} fresh_watch_reset={} fresh_watch_no_backing={} fresh_watch_other={} fresh_watch_undated={} fresh_watch_queries={} {} dcc_carried_fill_protected={} dcc_carried_fill_cpu_writable={} dcc_carried_fill_backing_unknown={} dcc_carried_fill_watched={} dcc_carried_fill_watch_kept={} dcc_carried_fill_watch_refused={} {} {}",
        g(&CHUNKS),
        g(&RETIRED_FLIP),
        g(&RETIRED_USE),
        g(&LOST),
        g(&FRESH_UNPROVEN),
        g(&WATCH_UNWRITTEN),
        g(&WATCH_MARKED),
        g(&WATCH_RESET),
        g(&WATCH_NO_BACKING),
        g(&WATCH_OTHER),
        g(&WATCH_UNDATED),
        g(&WATCH_QUERIES),
        hook::row(),
        g(&DCC_CARRIED_PROTECTED),
        g(&DCC_CARRIED_CPU_WRITABLE),
        g(&DCC_CARRIED_BACKING_UNKNOWN),
        g(&DCC_CARRIED_WATCHED),
        g(&DCC_CARRIED_WATCH_KEPT),
        g(&DCC_CARRIED_WATCH_REFUSED),
        publish::global().row(),
        super::issue::arena::clock::live().row()
    )
}

/// A pure copy registered with the table: its handle, the ranges it was registered over and whether a skipped label write may
/// have touched it before it was.
struct Held {
    id: copyfresh::CopyId,
    ranges: Vec<(u64, u64)>,
    gap: bool,
    /// The write-watch class of the copy ([`Watch`]), as of registration and each flip's prune.
    watch: Watch,
    /// `(reset-ledger stamp, map generation)` taken in `born_now`; None: the store never saw the copy made.
    dated: Option<(u64, u64)>,
    /// The whole direct allocation under each range, read once at registration (None: none under it).
    backings: Vec<Option<crate::mem::DirectBacking>>,
}

/// One image store's position in a table's event log, and the ranges it has read and not yet retired.
pub struct Cursor {
    table: &'static Freshness,
    /// The newest event this store has read.
    seen: u64,
    /// `[start, end)` guest ranges read and not yet retired at a flip: sorted and joined.
    pending: Vec<(u64, u64)>,
    /// Events were lost since the last flip (the surfaces that hold GPU-made contents cannot be judged).
    lost: bool,
    /// The stamp of each pure copy held at a base: the event number before its bytes were read (`stamp`).
    born: std::collections::HashMap<u64, u64>,
    /// `(cell_watch ledger stamp, map generation)` at each copy's `born_now`, the dates a write mark is judged against (`Watch`).
    born_watch: std::collections::HashMap<u64, (u64, u64)>,
    /// The pure copies registered with the table (`Freshness::hold_copy`), by base: label-class CPU writes over their granules are
    /// events (`copyfresh_label`). Registered at the first judgement after the copy is made.
    held: std::cell::RefCell<std::collections::HashMap<u64, Held>>,
    /// Reads of the log (a pull that found news).
    pub pulls: u64,
    /// This store's registration as a holder of copies in the table (`hold.rs`): the prune waits for its oldest stamp.
    hold: Option<u64>,
    /// Whether the title's stream-chunk source is installed (`hook::source_present`; a test wires its own).
    source: fn() -> bool,
    /// Pure copies this store retired at a flip because the source is absent (the mirror of `HOOK_ABSENT_RETIRED` for this store).
    pub absent_retired: u64,
    /// The completed chunks the first descriptor use after their publication claims (`publish`; a test wires its own).
    pubs: &'static publish::Publications,
    /// The claim's lifetime re-check (`publish::current`, the kernel's table; a test answers itself).
    pub_current: fn(&[crate::mem::DirectBacking]) -> Vec<bool>,
    /// Bases whose held copy already claimed the publications over its memory ([`Cursor::claim_held`]); cleared when a copy is made again.
    claimed: std::cell::RefCell<std::collections::HashSet<u64>>,
}

impl Cursor {
    /// A cursor over the engine's table, at its present end: events from now on.
    pub fn global() -> Cursor {
        Cursor::over(copyfresh::global())
    }

    /// A cursor over `table` at its present end.
    pub fn over(table: &'static Freshness) -> Cursor {
        Cursor { table, seen: table.latest(), pending: Vec::new(), lost: false, born: Default::default(), born_watch: Default::default(), pulls: 0, hold: None, source: source_present, absent_retired: 0, held: Default::default(), pubs: publish::global(), pub_current: publish::current, claimed: Default::default() }
    }

    /// The cursor claiming from its own publication ledger with its own lifetime answer (a unit test's).
    pub(crate) fn with_publications(mut self, pubs: &'static publish::Publications, current: fn(&[crate::mem::DirectBacking]) -> Vec<bool>) -> Cursor {
        self.pubs = pubs;
        self.pub_current = current;
        self
    }

    /// The first descriptor use of the texture at `base` makes its image: it claims that texture's publications (`publish`).
    pub fn claim_first(&self, base: u64) -> publish::Claim {
        self.pubs.claim_first(base, &self.pub_current)
    }

    /// A held copy made at `stamp` over `ranges` is made again at this use: it claims the publications over it since the stamp.
    pub fn claim_since(&self, ranges: &[(u64, u64)], stamp: u64) -> publish::Claim {
        self.pubs.claim_since(ranges, stamp, &self.pub_current)
    }

    /// The copy held at `base` over `ranges` was judged and kept: once per copy, it claims the publications over its memory numbered below
    /// its stamp (`publish::Publications::claim_held`), so a chunk published under another base than the descriptor's is not stranded.
    /// One hash lookup per later judgement.
    pub fn claim_held(&self, base: u64, ranges: &[(u64, u64)]) -> publish::Claim {
        if !self.claimed.borrow_mut().insert(base) {
            return publish::Claim::default();
        }
        self.pubs.claim_held(ranges, self.born_of(base), &self.pub_current)
    }

    /// Surfaces with GPU-made contents a flip kept because every event over them predates their stamp.
    pub fn note_gpu_newer_kept(&self, n: u64) {
        self.pubs.note_gpu_newer_kept(n);
    }

    #[cfg(test)]
    pub(super) fn assert_initial_global(&self, watermark: std::ops::RangeInclusive<u64>) {
        assert!(std::ptr::eq(self.table, copyfresh::global()));
        assert!(watermark.contains(&self.seen));
        assert_eq!((self.pending.capacity(), self.born.capacity(), self.held.borrow().capacity()), (0, 0, 0));
        assert!(!self.lost && self.hold.is_none());
        assert_eq!((self.pulls, self.absent_retired), (0, 0));
        assert!(std::ptr::fn_addr_eq(self.source, source_present as fn() -> bool));
    }

    /// The cursor with its own answer to "is the stream-chunk source installed" (a unit test's made-up source).
    pub fn with_source(mut self, source: fn() -> bool) -> Cursor {
        self.source = source;
        self
    }

    /// Whether the stream-chunk source is absent: no event can come from the title's streaming code (a missing hook proves nothing
    /// about what was written).
    pub fn source_absent(&self) -> bool {
        !(self.source)()
    }

    /// Whether the table has an event this cursor has not read: one atomic load.
    pub fn has_news(&self) -> bool {
        self.table.latest() != self.seen
    }

    /// Reads the events since the last read into `pending` (joined with what was there). Nothing if there is no news.
    pub fn pull(&mut self) {
        if !self.has_news() {
            return;
        }
        self.pulls += 1;
        match self.table.events_since(self.seen) {
            Since::Ranges(new, upto) => {
                self.seen = upto;
                if self.pending.is_empty() {
                    self.pending = joined(new);
                } else {
                    let mut all = std::mem::take(&mut self.pending);
                    all.extend(new);
                    self.pending = joined(all);
                }
            }
            Since::Lost(upto) => {
                self.seen = upto;
                self.lost = true;
                self.pending.clear();
            }
        }
    }

    /// The event number now: a copy's stamp, taken BEFORE its first read of guest memory.
    pub fn stamp(&self) -> u64 {
        self.table.latest()
    }

    /// Whether an event numbered above `stamp` named anything of `ranges` (`(start, len)`), or the table dropped events after it.
    /// One atomic load when no event came since `stamp`.
    pub fn changed_since(&self, ranges: &[(u64, u64)], stamp: u64) -> bool {
        self.table.latest() != stamp && self.table.changed_since(ranges, stamp)
    }

    pub(super) fn changed_parts(&self, lo: u64, hi: u64, stamp: u64) -> Option<Vec<(u64, u64)>> {
        if self.table.latest() == stamp {
            Some(Vec::new())
        } else {
            self.table.changed_parts(lo, hi, stamp)
        }
    }

    /// A surface is about to be made at `base`: its stamp is the event number now, before its bytes are read.
    pub fn born_now(&mut self, base: u64) {
        let st = self.table.latest();
        self.born.insert(base, st);
        // The write watch's dates, also before the read: a mark set after them is a store after the stamp (never reset here).
        self.born_watch.insert(base, (crate::mem::cell_watch::stamp(), crate::mem::MAP_GEN.load(std::sync::atomic::Ordering::Acquire)));
        self.claimed.get_mut().remove(&base);
        // A new copy is about to be made at this base: the old one's registration goes.
        if let Some(h) = self.held.get_mut().remove(&base) {
            self.table.release(h.id);
        }
    }

    /// The pure copy at `base`, made of `ranges` after its stamp (`born_of`), is held by the table, so a label-class CPU write over
    /// it is an event (`Host::note_cpu_label`). Idempotent while the ranges are the same: one hash lookup and a compare per call; the
    /// first call registers it. True when a label write the table skipped since its stamp may have touched it: it is stale, never
    /// fresh. A copy of no known extent cannot be held (the named hole `live_copy_freshness_unproven` stays for it).
    pub fn hold_copy(&self, base: u64, ranges: &[(u64, u64)]) -> bool {
        if ranges.iter().all(|r| r.1 == 0) {
            return false;
        }
        let mut held = self.held.borrow_mut();
        if let Some(h) = held.get(&base) {
            if h.ranges == ranges {
                return h.gap;
            }
            self.table.release(h.id);
        }
        let (id, gap) = self.table.hold_copy(ranges, self.born_of(base), copyfresh::Basis::WritablePages);
        let backings: Vec<_> = ranges
            .iter()
            .map(|&(s, l)| if l == 0 { None } else { s.checked_add(l).and_then(|e| crate::mem::direct_backing(s, e)) })
            .collect();
        let dated = self.born_watch.get(&base).copied();
        let watch = dated.map_or(Watch::Undated, |d| judge_ranges(base, ranges, &backings, d));
        trace_watch(base, ranges, watch);
        held.insert(base, Held { id, ranges: ranges.to_vec(), gap, watch, dated, backings });
        gap
    }

    /// What write watching says of the pure copy held at `base` (None: not registered). Audit only: [`Watch::Unwritten`] is a proof that the
    /// CPU stored nothing there since the copy's stamp; every other class proves nothing either way.
    pub fn watch_of(&self, base: u64) -> Option<Watch> {
        self.held.borrow().get(&base).map(|h| h.watch)
    }

    /// The registered copies per write-watch class.
    pub fn watch_tally(&self) -> WatchTally {
        let mut t = WatchTally::default();
        for h in self.held.borrow().values() {
            match h.watch {
                Watch::Unwritten => t.unwritten += 1,
                Watch::Marked => t.marked += 1,
                Watch::Reset => t.reset += 1,
                Watch::NoBacking => t.no_backing += 1,
                Watch::Other(_) => t.other += 1,
                Watch::Undated => t.undated += 1,
            }
        }
        t
    }

    /// The stamp of the copy held at `base`; 0 (older than every event) for a copy no use of the store saw being made.
    pub fn born_of(&self, base: u64) -> u64 {
        self.born.get(&base).copied().unwrap_or(0)
    }

    /// Forgets the stamps of bases no surface is held at (`held` says which are).
    pub fn prune(&mut self, held: &dyn Fn(u64) -> bool) {
        self.born.retain(|b, _| held(*b));
        self.claimed.get_mut().retain(|b| held(*b));
        self.born_watch.retain(|b, _| held(*b));
        let table = self.table;
        self.held.get_mut().retain(|b, h| {
            let keep = held(*b);
            if !keep {
                table.release(h.id);
            }
            keep
        });
        // A copy proved unwritten (or refused for a reason that can change) is asked again; a marked or reset one cannot change class.
        for (base, h) in self.held.get_mut().iter_mut() {
            if let Some(d) = h.dated.filter(|_| !h.watch.sticky()) {
                h.watch = judge_ranges(*base, &h.ranges, &h.backings, d);
            }
        }
        let t = self.watch_tally();
        for (a, n) in [(&WATCH_UNWRITTEN, t.unwritten), (&WATCH_MARKED, t.marked), (&WATCH_RESET, t.reset), (&WATCH_NO_BACKING, t.no_backing), (&WATCH_OTHER, t.other), (&WATCH_UNDATED, t.undated)] {
            a.store(n, Relaxed);
        }
    }

    /// Whether the events read and not yet taken meet `[start, end)`.
    pub fn meets(&self, start: u64, end: u64) -> bool {
        let i = self.pending.partition_point(|r| r.1 <= start);
        self.pending.get(i).is_some_and(|r| r.0 < end)
    }

    /// Whether anything was read and not retired yet.
    pub fn has_pending(&self) -> bool {
        self.lost || !self.pending.is_empty()
    }

    /// The joined ranges to retire at the flip, and whether events were lost; clears both.
    pub fn take(&mut self) -> (Vec<(u64, u64)>, bool) {
        (std::mem::take(&mut self.pending), std::mem::replace(&mut self.lost, false))
    }
}

/// `ranges` sorted by start with overlapping and touching ranges joined (what `ImageStore::retire_ranges` is given).
fn joined(ranges: Vec<(u64, u64)>) -> Vec<(u64, u64)> {
    super::live::merged(ranges)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn table() -> &'static Freshness {
        Box::leak(Box::new(Freshness::new()))
    }

    #[test]
    fn a_cursor_starts_at_the_end_of_the_log_and_sees_only_later_events() {
        let t = table();
        t.invalidate(0x1000, 0x100, Event::PortWrite);
        let mut c = Cursor::over(t);
        assert!(!c.has_news(), "events before the cursor are not its news");
        c.pull();
        assert!(!c.has_pending() && c.pulls == 0, "no news, no pull");
        chunk_done_into(t, 0x2000, 0x100);
        assert!(c.has_news());
        c.pull();
        assert_eq!(c.pulls, 1);
        assert!(c.meets(0x2000, 0x2000 + 1) && !c.meets(0x1000, 0x1000 + 0x100));
        assert!(!c.has_news(), "read: no news until the next event");
    }

    #[test]
    fn adjacent_and_overlapping_events_are_one_range_and_a_single_byte_at_an_edge_counts() {
        let t = table();
        let mut c = Cursor::over(t);
        chunk_done_into(t, 0x1000, 0x1000);
        chunk_done_into(t, 0x2000, 0x1000);
        t.invalidate(0x2800, 0x2000, Event::PortWrite);
        c.pull();
        assert_eq!(c.take(), (vec![(0x1000, 0x4800)], false));
        assert!(!c.has_pending());
        // The edges of one event: the first byte and the last byte name a range; the byte before and the byte after do not.
        chunk_done_into(t, 0x10_0000, 0x1000);
        c.pull();
        assert!(c.meets(0x10_0000, 0x10_0000 + 1));
        assert!(c.meets(0x10_0fff, 0x10_0fff + 1));
        assert!(c.meets(0xf_ffff, 0xf_ffff + 2), "a range that reaches the first byte");
        assert!(!c.meets(0xf_ffff, 0xf_ffff + 1));
        assert!(!c.meets(0x10_1000, 0x10_1000 + 1));
    }

    #[test]
    fn four_thousand_ninety_six_events_are_read_in_one_pull_and_joined_in_one_pass() {
        let t = table();
        let mut c = Cursor::over(t);
        for i in 0..4096u64 {
            // Every second page: nothing touches, so nothing joins.
            chunk_done_into(t, 0x4000_0000 + i * 0x2000, 0x1000);
        }
        c.pull();
        assert_eq!(c.pulls, 1, "one read of the log for all of them");
        let (r, lost) = c.take();
        assert!(!lost);
        assert_eq!(r.len(), 4096);
        assert!(r.windows(2).all(|w| w[0].1 < w[1].0), "sorted and disjoint");
        // The same events laid back to back are one range.
        let mut d = Cursor::over(t);
        for i in 0..4096u64 {
            chunk_done_into(t, 0x8000_0000 + i * 0x1000, 0x1000);
        }
        d.pull();
        assert_eq!(d.pulls, 1);
        assert_eq!(d.take().0, vec![(0x8000_0000, 0x8000_0000 + 4096 * 0x1000)]);
    }

    #[test]
    fn a_log_that_overflowed_is_lost_for_a_cursor_behind_it_and_not_for_one_that_kept_up() {
        let t: &'static Freshness = Box::leak(Box::new(Freshness::with_limit(4)));
        let mut slow = Cursor::over(t);
        let mut quick = Cursor::over(t);
        for i in 0..10u64 {
            chunk_done_into(t, 0x1000 * (i + 1), 0x10);
            quick.pull();
        }
        slow.pull();
        assert!(slow.lost, "events it never read were dropped");
        assert!(slow.changed_since(&[(0xdead_0000, 1)], 0), "a copy older than the drop is stale wherever it lies");
        assert!(!quick.lost, "it read each event before the log dropped it");
        assert!(quick.meets(0x1000, 0x1000 + 1) && quick.meets(0xa000, 0xa000 + 1) && !quick.meets(0xb000, 0xb000 + 1));
        let (_, l) = slow.take();
        assert!(l && !slow.has_pending(), "taking clears the loss");
    }

    #[test]
    fn invalidate_all_is_lost_for_every_cursor_behind_it() {
        let t = table();
        let mut c = Cursor::over(t);
        t.invalidate(0x1000, 0x10, Event::PortWrite);
        t.invalidate_all();
        c.pull();
        assert!(c.lost);
        let mut d = Cursor::over(t);
        t.invalidate(0x1000, 0x10, Event::PortWrite);
        d.pull();
        assert!(!d.lost && d.meets(0x1000, 0x1000 + 1));
    }

    #[test]
    fn a_copy_is_proved_unwritten_only_when_every_range_was_asked_and_proved() {
        use crate::mem::cell_watch::Refusal;
        let ok = Some(Ok(()));
        assert_eq!(classify([ok, ok]), Watch::Unwritten, "every range proved");
        // Negative controls: one range not proved, whatever the others say, and nothing asked at all.
        assert_eq!(classify([ok, Some(Err(Refusal::Marked))]), Watch::Marked);
        assert_eq!(classify([Some(Err(Refusal::Reset)), ok]), Watch::Reset);
        assert_eq!(classify([ok, None]), Watch::NoBacking, "no allocation under a range proves nothing");
        assert_eq!(classify([Some(Err(Refusal::Unwatched))]), Watch::Other("unwatched"));
        assert_eq!(classify(std::iter::empty()), Watch::NoBacking, "no range is not a proof");
        // Marked and reset cannot change class at a later flip; an unwritten or refused-for-now copy is asked again.
        assert!(Watch::Marked.sticky() && Watch::Reset.sticky() && Watch::Undated.sticky() && Watch::NoBacking.sticky());
        assert!(!Watch::Unwritten.sticky() && !Watch::Other("map_moved").sticky());
    }

    #[test]
    fn a_held_copy_is_never_unwritten_without_a_stamp_and_a_backing_and_the_tally_follows_the_copies() {
        let mut c = Cursor::over(table());
        // Never seen made: no stamp dates a mark against it.
        let a = 0x7100_0000u64;
        c.hold_copy(a, &[(a, 0x1000)]);
        assert_eq!(c.watch_of(a), Some(Watch::Undated));
        // Made after a stamp, but no direct allocation lies under these made-up addresses: not proved either.
        let b = 0x7200_0000u64;
        c.born_now(b);
        c.hold_copy(b, &[(b, 0x2000), (b + 0x4000, 0x1000)]);
        assert!(!matches!(c.watch_of(b), Some(Watch::Unwritten) | None), "{:?}", c.watch_of(b));
        assert_eq!(c.watch_of(0x7300_0000), None, "an unregistered base has no class");
        let t = c.watch_tally();
        assert_eq!((t.undated, t.unwritten, t.marked, t.reset), (1, 0, 0, 0));
        assert_eq!(t.undated + t.no_backing + t.other, 2);
        // A base no surface holds any more leaves the tally; the other stays.
        c.prune(&|base| base == a);
        assert_eq!(c.watch_of(b), None);
        assert_eq!(c.watch_tally(), WatchTally { undated: 1, ..Default::default() });
        // A copy made again at the same base is dated again and registered again.
        c.born_now(a);
        assert_eq!(c.watch_of(a), None, "the old registration went with the old copy");
        c.hold_copy(a, &[(a, 0x1000)]);
        assert_ne!(c.watch_of(a), Some(Watch::Undated), "dated now (the class is the memory manager's answer)");
        assert!(row().contains("fresh_watch_unwritten=") && row().contains("fresh_watch_queries="));
    }

    #[test]
    fn the_chunk_event_is_counted_under_its_own_name() {
        let t = table();
        chunk_done_into(t, 0x1000, 0x10);
        t.invalidate(0x2000, 0x10, Event::PortWrite);
        let line = t.row();
        assert!(line.contains("copy_fresh_stream_chunks=1") && line.contains("copy_fresh_port_writes=1") && line.contains("copy_fresh_events=2"), "{line}");
        assert!(row().contains(UNPROVEN));
    }

    #[test]
    fn the_row_names_the_live_content_clock_and_a_stream_chunk_after_a_stamp_is_a_change_not_freshness() {
        use super::super::issue::arena::clock::{Change, ContentClock, CpuReach, CpuWriters, Fresh};
        use super::super::compute::GuestRange;
        use super::super::issue::seam::RangeMark;
        assert!(row().contains("content_stamps=") && row().contains("content_cpu_untracked="));
        // The chunk event reaches a texture's verdict through the CPU event table: the stamp's cursor is the table's before it.
        let t = table();
        struct Events(&'static Freshness);
        impl CpuWriters for Events {
            fn reach(&self, r: GuestRange, since: RangeMark) -> CpuReach {
                if self.0.changed_since(&[(r.base, r.len)], since.copies) { CpuReach::Event } else { CpuReach::Excluded }
            }
        }
        let c = ContentClock::default();
        let stamp = c.stamp(1, Some(RangeMark { touched: 0, image: 0, cp: 0, map: 0, copies: t.latest() })).unwrap();
        let quiet: &dyn Fn(GuestRange, RangeMark) -> Option<bool> = &|_, _| Some(true);
        assert_eq!(c.verdict(1, &[(0x4000, 0x1000)], stamp, quiet, &Events(t)), Fresh::Unchanged);
        chunk_done_into(t, 0x9000, 0x100);
        assert_eq!(c.verdict(1, &[(0x4000, 0x1000)], stamp, quiet, &Events(t)), Fresh::Unchanged, "a chunk elsewhere");
        chunk_done_into(t, 0x4800, 0x100);
        assert_eq!(c.verdict(1, &[(0x4000, 0x1000)], stamp, quiet, &Events(t)), Fresh::Changed(Change::CpuEvent));
    }
}
