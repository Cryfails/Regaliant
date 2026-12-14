//! Write-watch proof that the CPU left a GPU-claimed direct range alone (live
//! cell and buffer clips, `native_frame::live::ClipBinding`).
//!
//! A CPU-writable mapping of an image allocation makes its writer unproven
//! (`DmemBlock::image_writer_unproven`): the game can rewrite the bytes with
//! no signal to the GPU write ledger. Windows write watching is that signal. A
//! claim keeps a stamp of the reset ledger below. It holds while the single
//! guest view of its physical bytes shows no write mark (the saved-frame tool's
//! debt included) and no resetting take since the stamp found a written page
//! there. Takes reset marks for their own callers, so every resetting take
//! (`mem::take_written`, the tool's `save_take_in`) records what it took here
//! before a check can look. Nothing here resets a mark; a claim that dates the CPU's earlier writes by one take of its own
//! (`dated_stamp`) is given that take by its caller, and refuses the date when an earlier take after its stamp already hid a write.
//!
//! Refused, never assumed: a mark set before the stamp (its time is unknown),
//! a failed query, a second guest view of the same physical bytes (a write
//! through it, CPU or GPU, would not reach this claim's address), no write
//! watching, section-backed memory and view windows (their writes are told by
//! faults, not marks).

use super::{DirectBacking, Vma, VmaKind, MAP_GEN, MEM};
use crate::gpu::native_frame::resource::{CpuChange, Storage};
use parking_lot::{Mutex, RwLock};
use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::Ordering;

/// Resetting takes hold it shared from before their reset until they are
/// recorded; a check holds it alone from its first query to its ledger read.
static RESETS: RwLock<()> = RwLock::new(());
static LEDGER: Mutex<Ledger> = Mutex::new(Ledger::new());
/// The most runs kept. Older runs raise the floor: every stamp below it is refused.
const KEPT: usize = 1 << 14;

struct Ledger {
    seq: u64,
    floor: u64,
    /// Written 4 KiB runs a take reset, `[lo, hi)` with the take's number, oldest first.
    taken: VecDeque<(u64, u64, u64)>,
    changes: VecDeque<(u64, CpuChange)>,
    /// Numbers of the notes `lost` made (a failed take, or a port write the map could not date), oldest first. Trace only: a verdict
    /// line says which kind of note reset a page. Nothing here changes a verdict.
    lost_seqs: VecDeque<u64>,
    /// The dating takes claims made (`date_take`), oldest first. Trace only.
    dated: VecDeque<Dated>,
}

/// One dating take of a claim (`dated_stamp`): the stamp it gave, the guest range it took, the undated stamp it began at, and whether
/// the take found a written page (then the stamp is the take's own note number).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Dated { stamp: u64, lo: u64, hi: u64, since: u64, found: bool }

/// The most dating takes and lost notes kept for the trace.
const TRACE_KEPT: usize = 256;

type Changes = (u64, Vec<CpuChange>, Vec<(u64, u64)>);

impl Ledger {
    const fn new() -> Self {
        Self { seq: 0, floor: 0, taken: VecDeque::new(), changes: VecDeque::new(), lost_seqs: VecDeque::new(), dated: VecDeque::new() }
    }

    fn record(&mut self, change: CpuChange) {
        self.seq += 1;
        self.changes.push_back((self.seq, change));
        if self.changes.len() > KEPT {
            let (seq, _) = self.changes.pop_front().expect("nonempty write history");
            self.floor = self.floor.max(seq);
        }
    }

    fn note(&mut self, runs: impl IntoIterator<Item = (u64, u64)>) {
        self.seq += 1;
        let seq = self.seq;
        self.taken.extend(runs.into_iter().map(|(lo, hi)| (lo, hi, seq)));
        while self.taken.len() > KEPT {
            if let Some((_, _, s)) = self.taken.pop_front() { self.floor = self.floor.max(s); }
        }
    }

    /// A note of a range whose reset is unknown (`lost`): the same note, remembered as a lost one for the trace.
    fn note_lost(&mut self, runs: impl IntoIterator<Item = (u64, u64)>) {
        self.note(runs);
        self.lost_seqs.push_back(self.seq);
        if self.lost_seqs.len() > KEPT { self.lost_seqs.pop_front(); }
    }

    fn reset_since(&self, ranges: &[(u64, u64)], stamp: u64) -> bool {
        self.reset_between(ranges, stamp, u64::MAX)
    }

    /// Whether a take numbered in `(after, upto]` reset a written page of `ranges`, or such numbers are no longer kept.
    fn reset_between(&self, ranges: &[(u64, u64)], after: u64, upto: u64) -> bool {
        self.floor > after || self.taken.iter().rev().skip_while(|e| e.2 > upto).take_while(|e| e.2 > after)
            .any(|&(lo, hi, _)| ranges.iter().any(|&(a, b)| lo < b && a < hi))
    }

    fn physical_change_since(&self, backing: DirectBacking, after: u64) -> bool {
        self.floor > after || self.changes.iter().rev().take_while(|(seq, _)| *seq > after)
            .any(|(_, change)| {
                let run = match change {
                    CpuChange::Written { run, .. } | CpuChange::PossiblyWritten(run) => run,
                    CpuChange::Remapped { old, .. } => old,
                };
                let Storage::Direct(other) = run.storage else { return false };
                let b = other.backing;
                b.lifetime == backing.lifetime && b.physical < backing.physical + backing.len
                    && backing.physical < b.physical + b.len
            })
    }

    /// The run of a change and its kind name (trace only).
    fn change_run(change: &CpuChange) -> (&'static str, &crate::gpu::native_frame::resource::Backing) {
        match change {
            CpuChange::Written { run, .. } => ("port_write", run),
            CpuChange::PossiblyWritten(run) => ("port_write_possible", run),
            CpuChange::Remapped { old, .. } => ("remapped", old),
        }
    }

    /// The newest recorded port write over the physical page `[phys, phys + 4096)` of `lifetime`: its number and kind (trace only).
    fn port_write_over(&self, phys: u64, lifetime: u64) -> Option<(u64, &'static str)> {
        self.changes.iter().rev().find_map(|(seq, change)| {
            let (kind, run) = Self::change_run(change);
            if kind == "remapped" { return None }
            let Storage::Direct(other) = run.storage else { return None };
            let b = other.backing;
            (b.lifetime == lifetime && b.physical < phys + 4096 && phys < b.physical + b.len).then_some((*seq, kind))
        })
    }

    /// The newest note over guest page `[page, page + 4096)`: its number and whether `lost` made it (trace only).
    fn note_over(&self, page: u64) -> Option<(u64, bool)> {
        self.taken.iter().rev().find(|&&(lo, hi, _)| lo < page + 4096 && page < hi)
            .map(|&(_, _, seq)| (seq, self.lost_seqs.binary_search(&seq).is_ok()))
    }

    /// Where the write mark of guest `page` (physical `phys` of `lifetime`, when the backing is known) came from, from what the ledger
    /// kept (trace only). The OS mark has no author: this is the ledger's evidence. A port write is the port's own host write; a lost note
    /// is a port write the map could not date or a failed take; neither after the page's last take means a game write the watch caught.
    fn page_source(&self, page: u64, phys: Option<(u64, u64)>, stamp: u64) -> String {
        let take = self.note_over(page);
        let port = phys.and_then(|(p, lifetime)| self.port_write_over(p, lifetime));
        let when = |seq: u64| if seq > stamp { "after_stamp" } else { "before_stamp" };
        match (port, take) {
            (Some((seq, kind)), t) if t.is_none_or(|(ts, _)| seq > ts) => format!("{kind}(seq={seq},{})", when(seq)),
            (_, Some((seq, true))) => format!("lost_note(seq={seq},{}; a port write without a map generation, or a failed take)", when(seq)),
            _ if self.floor > 0 => format!("game_write_or_dropped_history(floor={})", self.floor),
            _ => "game_write(no port write or lost note over the page since its last take)".to_string(),
        }
    }

    /// How the claim's `stamp` was made: a dating take of a claim (`dated_stamp`, with the range and the undated stamp it began at), else undated.
    fn stamp_origin(&self, stamp: u64) -> String {
        match self.dated.iter().rev().find(|d| d.stamp == stamp) {
            Some(d) => format!("dated(range={:#x}..{:#x},since={},found_pages={})", d.lo, d.hi, d.since, d.found),
            None => "undated".to_string(),
        }
    }

    /// The oldest note after `stamp` over `range` (the take that reset it), how many notes after `stamp` meet it, who took it (trace only).
    fn reset_by(&self, range: (u64, u64), stamp: u64) -> String {
        if self.floor > stamp { return format!("history_dropped(floor={},stamp={stamp})", self.floor) }
        let first = self.taken.partition_point(|e| e.2 <= stamp);
        let mut hits = self.taken.iter().skip(first).filter(|&&(lo, hi, _)| lo < range.1 && range.0 < hi);
        let Some(&(lo, hi, seq)) = hits.next() else { return "none_found".to_string() };
        let more = hits.count();
        let kind = if self.lost_seqs.binary_search(&seq).is_ok() { "lost_note" } else { "take" };
        let claim = match self.dated.iter().rev().find(|d| d.found && d.stamp == seq) {
            Some(d) => format!("claim_dating_take(range={:#x}..{:#x},since={})", d.lo, d.hi, d.since),
            None => "not_a_claim_dating_take".to_string(),
        };
        format!("{kind}(seq={seq},run={lo:#x}..{hi:#x},by={claim},more_after_stamp={more})")
    }

    /// The oldest recorded change after `stamp` over the physical `backing` (what `physical_change_since` found), trace only.
    fn change_by(&self, backing: DirectBacking, stamp: u64) -> String {
        if self.floor > stamp { return format!("history_dropped(floor={},stamp={stamp})", self.floor) }
        let found = self.changes.iter().rev().take_while(|(seq, _)| *seq > stamp).filter_map(|(seq, change)| {
            let (kind, run) = Self::change_run(change);
            let Storage::Direct(other) = run.storage else { return None };
            let b = other.backing;
            (b.lifetime == backing.lifetime && b.physical < backing.physical + backing.len && backing.physical < b.physical + b.len)
                .then_some((*seq, kind, b.physical, b.len))
        }).last();
        match found {
            Some((seq, kind, physical, len)) => format!("{kind}(seq={seq},phys={physical:#x}+{len:#x})"),
            None => "none_found".to_string(),
        }
    }

    fn changes_since(&self, after: u64, views: &[(u64, u64)]) -> Result<Changes, &'static str> {
        if after < self.floor {
            return Err("cpu_write_history_expired");
        }
        if after > self.seq {
            return Err("cpu_write_history_regressed");
        }
        let mut changes: Vec<_> = self.changes.iter().rev().take_while(|(seq, _)| *seq > after)
            .map(|&(_, change)| change).collect();
        changes.reverse();
        let dirty = self.taken.iter().rev().take_while(|&&(_, _, seq)| seq > after)
            .filter(|&&(lo, hi, _)| views.iter().any(|&(a, b)| a < hi && lo < b))
            .map(|&(lo, hi, _)| (lo, hi)).collect();
        Ok((self.seq, changes, dirty))
    }
}

/// Why a range has no write-watch proof (the name goes on a status row).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Refusal {
    /// No write watching here: off, section-backed, a view window, or a query failed.
    Unwatched,
    MapMoved,
    /// The allocation was released, reused or exposed again since the claim.
    Lifetime,
    /// Another guest view maps some of the bytes, or the claim's own view does not.
    Aliased,
    /// The CPU wrote a page since its last take (perhaps before the stamp).
    Marked,
    /// A take since the stamp reset a written page here.
    Reset,
}

impl Refusal {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Refusal::Unwatched => "unwatched",
            Refusal::MapMoved => "map_moved",
            Refusal::Lifetime => "lifetime",
            Refusal::Aliased => "aliased",
            Refusal::Marked => "cpu_marked",
            Refusal::Reset => "cpu_reset",
        }
    }
}

/// The ledger's number now: a claim's stamp, taken when its writer is recorded.
pub(crate) fn stamp() -> u64 { LEDGER.lock().seq }

/// A resetting take's guard (recursive: a take never waits on itself).
pub(crate) fn reset_guard() -> parking_lot::RwLockReadGuard<'static, ()> { RESETS.read_recursive() }

pub(crate) fn query_guard() -> parking_lot::RwLockWriteGuard<'static, ()> { RESETS.write() }

/// Reconcile Windows marks for both an owned view and any set of Direct
/// aliases. The caller holds the map, the view and the exclusive query guard.
pub(crate) fn take_views(
    views: &[(crate::gpu::native_frame::compute::GuestRange, u64)],
) -> Result<(), &'static str> {
    let mut pages = Vec::new();
    for &(view, _) in views {
        super::native_take_under_guard(view.base, view.len, &mut pages, 7)
            .ok_or("cpu_writes_windows_unavailable")?;
        pages.clear();
    }
    Ok(())
}

pub(crate) fn record(change: CpuChange) {
    LEDGER.lock().record(change);
}

pub(crate) fn record_port(run: crate::gpu::native_frame::resource::Backing) {
    let mut ledger = LEDGER.lock();
    let event = ledger.seq + 1;
    ledger.record(CpuChange::Written { event, run: crate::gpu::native_frame::resource::Backing { watch: event, ..run } });
}

/// Capture a consistent suffix while the caller excludes resetting queries.
/// The visitor runs after the kernel map and both watch locks are released.
pub(crate) fn changes_since(
    after: u64,
    views: &[(u64, u64)],
) -> Result<Changes, &'static str> {
    LEDGER.lock().changes_since(after, views)
}

/// The written pages a take reset (4 KiB page addresses).
pub(crate) fn taken(pages: &[u64]) {
    if !pages.is_empty() { LEDGER.lock().note(page_runs(pages)) }
}

/// A resetting take that failed: what it reset in `[lo, hi)` is unknown.
pub(crate) fn lost(lo: u64, hi: u64) {
    if lo < hi { LEDGER.lock().note_lost([(lo & !4095, hi.next_multiple_of(4096))]) }
}

/// The stamp a claim keeps after its own take of the marks over guest `[lo, hi)` (`take` resets them and records itself here, as
/// `mem::take_written` does): the ledger's number just after, which dates every CPU write the take found before the claim.
/// `since` is the claim's undated stamp, read when the claim began. It is dated only if (a) no take numbered after `since` had reset a
/// written page of the range before this take began, since the CPU wrote that page at an unknown time, perhaps after the
/// claim's writer, and the stamp now would hide it, and (b) this take alone moved the ledger (one note when it found a page, none
/// when it found none): any other move may be a take of a page written after this one. None: the claim keeps `since` and the
/// check sees what it sees (a reset after `since` refuses it, a mark refuses it). Nothing is reset here but by `take`.
pub(crate) fn dated_stamp(lo: u64, hi: u64, since: u64, take: impl FnOnce(&mut Vec<u64>) -> Option<()>) -> Option<u64> {
    let map = MAP_GEN.load(Ordering::Acquire);
    let backing = super::direct_backing(lo, hi)?;
    let dated = date_take(&LEDGER, lo, hi, since, Some(backing), take)?;
    (MAP_GEN.load(Ordering::Acquire) == map).then_some(dated)
}

#[cfg(test)]
fn dated_on(ledger: &Mutex<Ledger>, lo: u64, hi: u64, since: u64, take: impl FnOnce(&mut Vec<u64>) -> Option<()>) -> Option<u64> {
    date_take(ledger, lo, hi, since, None, take)
}

fn date_take(
    ledger: &Mutex<Ledger>, lo: u64, hi: u64, since: u64, backing: Option<DirectBacking>,
    take: impl FnOnce(&mut Vec<u64>) -> Option<()>,
) -> Option<u64> {
    if hi <= lo { return None }
    let range = [(lo & !4095, hi.next_multiple_of(4096))];
    let before = {
        let l = ledger.lock();
        if l.reset_between(&range, since, l.seq)
            || backing.is_some_and(|backing| l.physical_change_since(backing, since))
        {
            return None;
        }
        l.seq
    };
    let mut pages = Vec::new();
    take(&mut pages)?;
    let mut l = ledger.lock();
    let after = l.seq;
    let dated = (before.checked_add(u64::from(!pages.is_empty())) == Some(after)).then_some(after);
    if let Some(stamp) = dated {
        l.dated.push_back(Dated { stamp, lo, hi, since, found: !pages.is_empty() });
        if l.dated.len() > TRACE_KEPT { l.dated.pop_front(); }
    }
    dated
}

fn page_runs(pages: &[u64]) -> Vec<(u64, u64)> {
    let mut sorted: Vec<u64> = pages.iter().map(|p| p & !4095).collect();
    sorted.sort_unstable();
    let mut runs: Vec<(u64, u64)> = Vec::new();
    for p in sorted {
        match runs.last_mut() {
            Some(r) if r.1 >= p => r.1 = r.1.max(p + 4096),
            _ => runs.push((p, p + 4096)),
        }
    }
    runs
}

/// Every guest view of physical `[lo, hi)`, merged where adjacent, and the bytes they map in all.
fn guest_views(vmas: &BTreeMap<u64, Vma>, lo: u64, hi: u64) -> (Vec<(u64, u64)>, u64) {
    let mut views: Vec<(u64, u64)> = vmas.values()
        .filter(|v| v.kind == VmaKind::Direct && v.prot != 0 && v.phys < hi && lo < v.phys + v.size)
        .map(|v| {
            let (a, b) = (lo.max(v.phys), hi.min(v.phys + v.size));
            (v.start + (a - v.phys), v.start + (b - v.phys))
        }).collect();
    let bytes = views.iter().map(|&(a, b)| b - a).sum();
    views.sort_unstable();
    let mut merged: Vec<(u64, u64)> = Vec::new();
    for (a, b) in views {
        match merged.last_mut() {
            Some(m) if m.1 == a => m.1 = b,
            _ => merged.push((a, b)),
        }
    }
    (merged, bytes)
}

/// Whether the CPU wrote a page of guest `[lo, hi)` since its last take, without resetting anything. None: no answer.
fn marked(lo: u64, hi: u64) -> Option<bool> {
    let (lo, hi) = (lo & !4095, hi.next_multiple_of(4096));
    let _gate = super::save_gate();
    let pieces: Vec<(u64, u64)> = if super::mixed() { super::window_pieces(lo, hi).collect() } else { vec![(lo, hi)] };
    for (a, e) in pieces {
        if super::mixed() {
            if super::view_window(a) { return None }
            if !super::mixed_made(a) { continue }
        }
        if marked_raw(a, e)? { return Some(true) }
    }
    Some(!super::debt_in(lo, hi).is_empty())
}

/// One query of one write-watched allocation's `[lo, hi)` for any written page.
fn marked_raw(lo: u64, hi: u64) -> Option<bool> {
    use windows_sys::Win32::System::Memory::GetWriteWatch;
    let mut addr = [std::ptr::null_mut::<std::ffi::c_void>(); 1];
    let (mut count, mut gran) = (1usize, 0u32);
    let r = unsafe { GetWriteWatch(0, lo as _, (hi - lo) as usize, addr.as_mut_ptr(), &mut count, &mut gran) };
    (r == 0).then_some(count != 0)
}

/// The view is the claim's own and only one, no page of it is marked and no
/// take since `stamp` reset a written page of it.
#[cfg(test)]
fn judge(view: (u64, u64), views: &[(u64, u64)], stamp: u64, ledger: &Mutex<Ledger>,
    marked: impl FnMut(u64, u64) -> Option<bool>) -> Result<(), Refusal> {
    judge_with(view, views, stamp, ledger, marked, &mut |_, _| {})
}

/// `judge`, and `refused` is told of a Marked or Reset verdict while the reset guard is still held and no ledger lock is (it locks the
/// ledger itself, after any outside query). It changes no verdict: the trace of who marked the page and which take reset it.
fn judge_with(view: (u64, u64), views: &[(u64, u64)], stamp: u64, ledger: &Mutex<Ledger>,
    mut marked: impl FnMut(u64, u64) -> Option<bool>, refused: &mut dyn FnMut(Refusal, &Mutex<Ledger>)) -> Result<(), Refusal> {
    if views != [view] { return Err(Refusal::Aliased) }
    let _alone = RESETS.write();
    match marked(view.0, view.1) {
        None => return Err(Refusal::Unwatched),
        Some(true) => {
            refused(Refusal::Marked, ledger);
            return Err(Refusal::Marked);
        }
        Some(false) => {}
    }
    let reset = ledger.lock().reset_since(&[(view.0 & !4095, view.1.next_multiple_of(4096))], stamp);
    if reset {
        refused(Refusal::Reset, ledger);
        Err(Refusal::Reset)
    } else {
        Ok(())
    }
}

thread_local! {
    /// Who is asking (`with_site`): a name and the base the asker holds, for the verdict trace only.
    static SITE: std::cell::Cell<(&'static str, u64)> = const { std::cell::Cell::new(("claim", 0)) };
}

/// Runs `f` with `site` and `base` named as the asker of every `unwritten_since` inside it (the verdict trace says who was refused).
/// Nothing else reads them.
pub(crate) fn with_site<R>(site: &'static str, base: u64, f: impl FnOnce() -> R) -> R {
    struct Restore((&'static str, u64));
    impl Drop for Restore {
        fn drop(&mut self) { SITE.with(|s| s.set(self.0)) }
    }
    let _restore = Restore(SITE.with(|s| s.replace((site, base))));
    f()
}

/// The most verdict lines printed.
const VERDICT_LINES: usize = 32;
static VERDICT_SEEN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// The verdicts already printed (asker name, view start, stamp, verdict), so a claim refused again at every flip does not use the cap.
static VERDICT_KEYS: Mutex<Vec<(&'static str, u64, u64, Refusal)>> = Mutex::new(Vec::new());

/// Whether a verdict line can still be printed (one atomic load once the cap is reached).
fn verdict_open() -> bool { VERDICT_SEEN.load(Ordering::Relaxed) < VERDICT_LINES }

/// Takes one of the `VERDICT_LINES` for (asker, view, stamp, verdict); false when it was printed before or the cap is reached.
fn verdict_claim(site: &'static str, view: (u64, u64), stamp: u64, verdict: Refusal) -> bool {
    if !verdict_open() { return false }
    let mut keys = VERDICT_KEYS.lock();
    if keys.contains(&(site, view.0, stamp, verdict)) { return false }
    if VERDICT_SEEN.fetch_add(1, Ordering::Relaxed) >= VERDICT_LINES { return false }
    keys.push((site, view.0, stamp, verdict));
    true
}

/// Prints the Marked line (once per asker, view and stamp, within the cap). The caller holds the reset guard; no ledger lock is held while
/// the OS is asked or the line is written.
fn trace_marked(ledger: &Mutex<Ledger>, site: (&'static str, u64), view: (u64, u64), backing: DirectBacking, stamp: u64) {
    if !verdict_claim(site.0, view, stamp, Refusal::Marked) { return }
    let found = marked_pages(view.0, view.1, 4);
    let line = marked_line(&ledger.lock(), site, view, Some(backing), stamp, found);
    crate::info!("{line}");
}

/// Prints the Reset line (once per asker, view and stamp, within the cap); `by` names the take or change that reset it, from the ledger.
fn trace_reset(ledger: &Mutex<Ledger>, site: (&'static str, u64), view: (u64, u64), stamp: u64, by: impl FnOnce(&Ledger) -> String) {
    if !verdict_claim(site.0, view, stamp, Refusal::Reset) { return }
    let line = {
        let l = ledger.lock();
        let by = by(&l);
        reset_line(&l, site, view, stamp, by)
    };
    crate::info!("{line}");
}

/// The written pages of one write-watched allocation's `[lo, hi)`, at most `limit`, without resetting anything; `true`: the cap cut the list.
fn watch_pages_raw(lo: u64, hi: u64, limit: usize) -> Option<(Vec<u64>, bool)> {
    use windows_sys::Win32::System::Memory::GetWriteWatch;
    let mut addrs = vec![std::ptr::null_mut::<std::ffi::c_void>(); limit + 1];
    let (mut count, mut gran) = (addrs.len(), 0u32);
    if unsafe { GetWriteWatch(0, lo as _, (hi - lo) as usize, addrs.as_mut_ptr(), &mut count, &mut gran) } != 0 { return None }
    let mut pages: Vec<u64> = addrs[..count].iter().map(|&p| p as u64).collect();
    let more = pages.len() > limit;
    pages.truncate(limit);
    Some((pages, more))
}

/// The pages of guest `[lo, hi)` the CPU wrote since their last take, at most `limit` of them, without resetting anything (as `marked` asks),
/// and the tool's debt pages there. `more`: the cap cut the list. None: the query cannot tell. The caller holds the reset guard (trace only).
fn marked_pages(lo: u64, hi: u64, limit: usize) -> Option<(Vec<u64>, Vec<u64>, bool)> {
    let (lo, hi) = (lo & !4095, hi.next_multiple_of(4096));
    let _gate = super::save_gate();
    let pieces: Vec<(u64, u64)> = if super::mixed() { super::window_pieces(lo, hi).collect() } else { vec![(lo, hi)] };
    let mut pages = Vec::new();
    let mut more = false;
    for (a, e) in pieces {
        if super::mixed() {
            if super::view_window(a) { return None }
            if !super::mixed_made(a) { continue }
        }
        let (found, cut) = watch_pages_raw(a, e, limit)?;
        pages.extend(found);
        if cut || pages.len() > limit { more = true; pages.truncate(limit); break }
    }
    let mut debt = super::debt_in(lo, hi);
    debt.truncate(limit);
    Some((pages, debt, more))
}

/// The verdict line of a Marked verdict: the marked pages (the first few) with where each mark came from, and how the claim's stamp was made.
fn marked_line(l: &Ledger, site: (&str, u64), view: (u64, u64), backing: Option<DirectBacking>, stamp: u64,
    found: Option<(Vec<u64>, Vec<u64>, bool)>) -> String {
    let phys = |page: u64| backing.map(|b| (b.physical.saturating_add(page.saturating_sub(view.0)), b.lifetime));
    let pages = match &found {
        Some((pages, _, more)) if !pages.is_empty() => format!("[{}]{}", pages.iter().map(|&p| format!("{p:#x}:{}", l.page_source(p, phys(p), stamp)))
            .collect::<Vec<_>>().join(", "), if *more { "+more" } else { "" }),
        Some(_) => "[none_now]".to_string(),
        None => "[query_failed]".to_string(),
    };
    let debt = match &found {
        Some((_, debt, _)) if !debt.is_empty() => format!(" tool_debt_pages={debt:x?}"),
        _ => String::new(),
    };
    format!("NFRAME LIVE cpu_watch verdict={} site={} asker={:#x} view={:#x}+{:#x} stamp={stamp} stamp_origin={} ledger_seq={} pages={pages}{debt}",
        Refusal::Marked.name(), site.0, site.1, view.0, view.1 - view.0, l.stamp_origin(stamp), l.seq)
}

/// The verdict line of a Reset verdict: the take that reset a written page of the view after the claim's stamp, and the claim that took it.
fn reset_line(l: &Ledger, site: (&str, u64), view: (u64, u64), stamp: u64, by: String) -> String {
    format!("NFRAME LIVE cpu_watch verdict={} site={} asker={:#x} view={:#x}+{:#x} stamp={stamp} stamp_origin={} ledger_seq={} reset_by={by}",
        Refusal::Reset.name(), site.0, site.1, view.0, view.1 - view.0, l.stamp_origin(stamp), l.seq)
}

/// Whether the CPU left guest `view` (backed by `backing`, the map at `map`)
/// unwritten since `stamp`. The allocation's lifetime and exposure must be the
/// claim's; its writer flag is what this replaces, so it is not read.
pub(crate) fn unwritten_since(view: (u64, u64), backing: DirectBacking, stamp: u64, map: u64) -> Result<(), Refusal> {
    if !super::write_watched() || crate::sections::on() { return Err(Refusal::Unwatched) }
    let Some(end) = backing.physical.checked_add(backing.len) else { return Err(Refusal::Lifetime) };
    let (views, bytes, checked_map) = {
        let mem = MEM.lock();
        let current = MAP_GEN.load(Ordering::Acquire);
        if current < map || !super::table_view_held_for(map, view.0, view.1) {
            return Err(Refusal::MapMoved);
        }
        match mem.direct_lifetime(backing.physical, backing.len) {
            Some((lifetime, exposure, _)) if lifetime == backing.lifetime && exposure == backing.exposure => {}
            _ => return Err(Refusal::Lifetime),
        }
        let (views, bytes) = guest_views(&mem.vmas, backing.physical, end);
        (views, bytes, current)
    };
    if bytes != backing.len || view.1.checked_sub(view.0) != Some(backing.len) { return Err(Refusal::Aliased) }
    let site = SITE.with(|s| s.get());
    let range = (view.0 & !4095, view.1.next_multiple_of(4096));
    judge_with(view, &views, stamp, &LEDGER, marked, &mut |verdict, ledger| match verdict {
        Refusal::Marked => trace_marked(ledger, site, view, backing, stamp),
        Refusal::Reset => trace_reset(ledger, site, view, stamp, |l| l.reset_by(range, stamp)),
        _ => {}
    })?;
    let changed = LEDGER.lock().physical_change_since(backing, stamp);
    if changed {
        trace_reset(&LEDGER, site, view, stamp, |l| l.change_by(backing, stamp));
        return Err(Refusal::Reset);
    }
    if MAP_GEN.load(Ordering::Acquire) != checked_map { return Err(Refusal::MapMoved) }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows_sys::Win32::System::Memory::{GetWriteWatch, VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};

    const MEM_WRITE_WATCH: u32 = 0x0020_0000;

    /// Private write-watched memory, released at the end.
    struct Watched(u64);
    impl Drop for Watched {
        fn drop(&mut self) { unsafe { VirtualFree(self.0 as _, 0, MEM_RELEASE) }; }
    }

    fn watched(base: u64, size: u64) -> Watched {
        let p = unsafe { VirtualAlloc(base as _, size as usize, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) };
        assert!(!p.is_null(), "private write-watched memory");
        Watched(p as u64)
    }

    /// Another consumer's take: the OS resets the marks, the ledger records the pages.
    fn other_take(ledger: &Mutex<Ledger>, lo: u64, hi: u64) -> Vec<u64> {
        let _r = RESETS.read_recursive();
        let mut addrs = [std::ptr::null_mut::<std::ffi::c_void>(); 64];
        let (mut count, mut gran) = (addrs.len(), 0u32);
        assert_eq!(unsafe { GetWriteWatch(1, lo as _, (hi - lo) as usize, addrs.as_mut_ptr(), &mut count, &mut gran) }, 0);
        let pages: Vec<u64> = addrs[..count].iter().map(|&p| p as u64).collect();
        if !pages.is_empty() { ledger.lock().note(page_runs(&pages)) }
        pages
    }

    #[test]
    fn cell_watch_two_readers_can_see_one_reset_without_dirtying_the_neighbor() {
        let m = watched(0x6500_0000_0000, 1 << 20);
        let address = m.0 + 0x6000;
        let ledger = Mutex::new(Ledger::new());
        let before = ledger.lock().seq;
        unsafe { (address as *mut u32).write_volatile(123) };
        assert_eq!(other_take(&ledger, m.0, m.0 + (1 << 20)), [address]);
        let ledger = ledger.lock();
        let clip = [(address, address + 8)];
        let (next, _, first) = ledger.changes_since(before, &clip).unwrap();
        assert_eq!(first, [(address, address + 4096)]);
        assert!(ledger.changes_since(next, &clip).unwrap().2.is_empty());
        assert_eq!(ledger.changes_since(before, &clip).unwrap().2, first);
        assert!(ledger.changes_since(before, &[(address + 4096, address + 4104)]).unwrap().2.is_empty());
    }

    #[test]
    fn cell_watch_proves_only_ranges_the_cpu_left_unwritten() {
        let m = watched(0x6400_0000_0000, 1 << 20);
        let base = m.0;
        let w = |off: u64| unsafe { std::ptr::write_volatile((base + off) as *mut u32, 7) };
        let ledger = Mutex::new(Ledger::new());
        let view = (base + 0x10000, base + 0x20000);
        let stamp = ledger.lock().seq;
        // Positive: nothing written.
        assert_eq!(judge(view, &[view], stamp, &ledger, marked_raw), Ok(()));
        // A write elsewhere is not this claim's.
        w(0x30000);
        assert_eq!(judge(view, &[view], stamp, &ledger, marked_raw), Ok(()));
        // Negative: a CPU write inside.
        w(0x11000);
        assert_eq!(judge(view, &[view], stamp, &ledger, marked_raw), Err(Refusal::Marked));
        // Negative: another consumer's take hides the mark, the ledger does not.
        assert_eq!(other_take(&ledger, base, base + (1 << 20)), vec![base + 0x11000, base + 0x30000]);
        assert_eq!(marked_raw(view.0, view.1), Some(false), "the marks are gone");
        assert_eq!(judge(view, &[view], stamp, &ledger, marked_raw), Err(Refusal::Reset));
        // A claim stamped after that take proves again until the next write.
        let later = ledger.lock().seq;
        assert_eq!(judge(view, &[view], later, &ledger, marked_raw), Ok(()));
        w(0x1f000);
        assert_eq!(judge(view, &[view], later, &ledger, marked_raw), Err(Refusal::Marked));
        // A second view of the same bytes, or a view that is not the claim's, proves nothing.
        let alias = (base + 0x40000, base + 0x50000);
        assert_eq!(judge(view, &[view, alias], later, &ledger, marked_raw), Err(Refusal::Aliased));
        assert_eq!(judge(view, &[alias], later, &ledger, marked_raw), Err(Refusal::Aliased));
        // A failed query is no answer (reserved, unwatched address space).
        assert_eq!(judge((0x10, 0x20), &[(0x10, 0x20)], later, &ledger, |_, _| None), Err(Refusal::Unwatched));
    }

    #[test]
    fn cell_watch_ledger_refuses_stamps_older_than_its_floor_and_failed_takes() {
        let mut l = Ledger::new();
        let stamp = l.seq;
        l.note([(0x1000, 0x2000)]);
        assert!(l.reset_since(&[(0x1000, 0x1004)], stamp));
        assert!(!l.reset_since(&[(0x2000, 0x3000)], stamp), "disjoint run");
        assert!(!l.reset_since(&[(0x1000, 0x2000)], l.seq), "before the stamp");
        let kept = l.seq;
        for i in 0..=KEPT as u64 { l.note([(0x10_0000 + i * 0x1000, 0x10_1000 + i * 0x1000)]) }
        assert!(l.reset_since(&[(0x9000_0000, 0x9000_1000)], kept), "dropped runs: unknown");
        assert!(!l.reset_since(&[(0x9000_0000, 0x9000_1000)], l.seq));
        let ledger = Mutex::new(l);
        let stamp = ledger.lock().seq;
        ledger.lock().note([(0x5000 & !4095, 0x5001u64.next_multiple_of(4096))]);
        assert!(ledger.lock().reset_since(&[(0x5000, 0x5004)], stamp));
    }

    #[test]
    fn cell_watch_ledger_between_is_exclusive_below_and_inclusive_above() {
        let mut l = Ledger::new();
        l.note([(0x1000, 0x2000)]);
        l.note([(0x5000, 0x6000)]);
        l.note([(0x1000, 0x2000)]);
        let r = [(0x1000, 0x2000)];
        assert!(l.reset_between(&r, 0, 1) && l.reset_between(&r, 2, 3), "inclusive above");
        assert!(!l.reset_between(&r, 1, 2), "(1, 2] is the other range's take");
        assert!(!l.reset_between(&r, 3, 3) && !l.reset_between(&r, 1, 1), "empty interval");
        assert!(l.reset_since(&r, 2) && !l.reset_since(&r, 3), "reset_since is the open interval");
    }

    /// A claim dates the CPU's writes from before its writer by one take of the marks. An interleaved consumer's take between the claim's
    /// stamp and its own take has already hidden a write of unknown time: the date must not hide it again. Positive and negative controls.
    #[test]
    fn cell_watch_dated_stamp_dates_earlier_writes_but_not_a_write_another_take_hid_after_the_stamp() {
        let m = watched(0x6410_0000_0000, 1 << 20);
        let base = m.0;
        let w = |off: u64| unsafe { std::ptr::write_volatile((base + off) as *mut u32, 7) };
        let ledger = Mutex::new(Ledger::new());
        let view = (base + 0x10000, base + 0x20000);
        let own_take = |out: &mut Vec<u64>| { out.extend(other_take(&ledger, view.0, view.1)); Some(()) };

        // Positive: the title's own clear came before the claim's stamp; the take dates it, the check holds, a later write refuses.
        w(0x11000);
        let since = ledger.lock().seq;
        assert_eq!(judge(view, &[view], since, &ledger, marked_raw), Err(Refusal::Marked), "undated, the old mark refuses");
        let dated = dated_on(&ledger, view.0, view.1, since, own_take).expect("sole take");
        assert_eq!(dated, since + 1);
        assert_eq!(judge(view, &[view], dated, &ledger, marked_raw), Ok(()));
        w(0x12000);
        assert_eq!(judge(view, &[view], dated, &ledger, marked_raw), Err(Refusal::Marked), "a store after the date refuses");

        // Negative: a CPU store after the claim's stamp, then another consumer's take resets it (the OS mark is gone, the ledger has it).
        let since = ledger.lock().seq;
        w(0x13000);
        assert_eq!(other_take(&ledger, base, base + (1 << 20)), vec![base + 0x12000, base + 0x13000]);
        let naive = ledger.lock().seq; // the stamp just after an own take, were the hidden reset ignored
        assert_eq!(judge(view, &[view], naive, &ledger, marked_raw), Ok(()), "the hidden write is invisible from the later stamp: the defect");
        assert_eq!(dated_on(&ledger, view.0, view.1, since, own_take), None, "no date over a reset the claim did not see");
        assert_eq!(judge(view, &[view], since, &ledger, marked_raw), Err(Refusal::Reset), "the undated stamp still refuses it");

        // A take of other bytes after the stamp hides nothing here: dated.
        let since = ledger.lock().seq;
        w(0x30000);
        other_take(&ledger, base + 0x30000, base + 0x31000);
        let now = ledger.lock().seq;
        assert_eq!(now, since + 1);
        assert_eq!(dated_on(&ledger, view.0, view.1, since, own_take), Some(now), "the other bytes' take is not this claim's: dated, no page found");
        assert_eq!(judge(view, &[view], now, &ledger, marked_raw), Ok(()));
    }

    /// Negative controls of the dating take itself: a take that fails, a take another consumer's take interleaves with, an unkept
    /// stamp, an empty range. None each; the claim then keeps its undated stamp.
    #[test]
    fn cell_watch_dated_stamp_refuses_a_failed_raced_or_unkept_take() {
        let ledger = Mutex::new(Ledger::new());
        let since = ledger.lock().seq;
        assert_eq!(dated_on(&ledger, 0x1000, 0x2000, since, |_| None), None, "a failed take dates nothing");
        let raced = dated_on(&ledger, 0x1000, 0x2000, since, |out| {
            ledger.lock().note([(0x9000, 0xa000)]);
            out.push(0x1000);
            ledger.lock().note([(0x1000, 0x2000)]);
            Some(())
        });
        assert_eq!(raced, None, "another take moved the ledger too");
        let now = ledger.lock().seq;
        let found_none = dated_on(&ledger, 0x1000, 0x2000, now, |_| Some(()));
        assert_eq!(found_none, Some(now), "a quiet take moves nothing and dates at the present");
        let since = ledger.lock().seq;
        assert_eq!(dated_on(&ledger, 0x2000, 0x2000, since, |_| Some(())), None, "no range");
        let found = dated_on(&ledger, 0x1000, 0x2000, since, |out| { out.push(0x1000); ledger.lock().note([(0x1000, 0x2000)]); Some(()) });
        assert_eq!(found, Some(since + 1), "one take, one note");
        let mut l = ledger.lock();
        let old = l.seq;
        for i in 0..=KEPT as u64 { l.note([(0x10_0000 + i * 0x1000, 0x10_1000 + i * 0x1000)]) }
        drop(l);
        assert_eq!(dated_on(&ledger, 0x9000_0000, 0x9000_1000, old, |_| Some(())), None, "a stamp older than the kept notes is unknown");
    }

    fn direct_backing(physical: u64, len: u64) -> DirectBacking {
        DirectBacking { physical, len, lifetime: 7, exposure: 0 }
    }

    /// A recorded port write (`record_port`'s shape) over physical `[physical, physical + len)`.
    fn port_write(ledger: &Mutex<Ledger>, physical: u64, len: u64) -> u64 {
        use crate::gpu::native_frame::{issue::seam::RangeMark, resource::Backing};
        let mut l = ledger.lock();
        let event = l.seq + 1;
        let run = Backing {
            allocation: 7,
            storage: Storage::Direct(super::super::BackingRun { guest: 0, backing: direct_backing(physical, len), writer_protected: false }),
            mark: RangeMark { touched: 0, image: 0, cp: 0, map: 0, copies: 0 },
            watch: event,
        };
        l.record(CpuChange::Written { event, run });
        l.seq
    }

    /// The verdict line of a made-up mark: it names the page, says whether the port's own host write or a game write the watch caught made
    /// it, and how the claim's stamp was made. Negative control: the page nobody recorded is a game write; the one the port wrote is the port's.
    #[test]
    fn cell_watch_marked_verdict_names_the_page_and_who_wrote_it() {
        let m = watched(0x6420_0000_0000, 1 << 20);
        let base = m.0;
        let w = |off: u64| unsafe { std::ptr::write_volatile((base + off) as *mut u32, 7) };
        let ledger = Mutex::new(Ledger::new());
        let view = (base + 0x10000, base + 0x20000);
        let backing = direct_backing(0x8000_0000, 0x10000);
        let stamp = ledger.lock().seq;
        w(0x11000);
        w(0x12000);
        // The port wrote the second page after the stamp (physical = backing + 0x2000).
        let seq = port_write(&ledger, 0x8000_2000, 0x1000);
        let mut lines = Vec::new();
        let r = judge_with(view, &[view], stamp, &ledger, marked_raw, &mut |verdict, ledger| {
            assert_eq!(verdict, Refusal::Marked);
            lines.push(marked_line(&ledger.lock(), ("fresh_watch", base), view, Some(backing), stamp,
                watch_pages_raw(view.0, view.1, 4).map(|(pages, more)| (pages, Vec::new(), more))));
        });
        assert_eq!(r, Err(Refusal::Marked));
        assert_eq!(lines.len(), 1, "one line per verdict");
        let line = &lines[0];
        assert!(line.contains("verdict=cpu_marked") && line.contains("site=fresh_watch") && line.contains(&format!("asker={base:#x}")), "{line}");
        assert!(line.contains(&format!("{:#x}:game_write(", base + 0x11000)), "a page nobody recorded: a game write: {line}");
        assert!(line.contains(&format!("{:#x}:port_write(seq={seq},after_stamp)", base + 0x12000)), "the port's own write: {line}");
        assert!(line.contains("stamp_origin=undated"), "{line}");
        // A page cap cuts the list and says so.
        let cut = watch_pages_raw(view.0, view.1, 1).unwrap();
        assert_eq!((cut.0.len(), cut.1), (1, true));
        // A take after the port write resets both marks: the next mark on that page is not the earlier port write's.
        other_take(&ledger, base, base + (1 << 20));
        w(0x12000);
        let l = ledger.lock();
        assert!(l.page_source(base + 0x12000, Some((0x8000_2000, 7)), stamp).starts_with("game_write("), "a take newer than the port write");
        // A lost note newer than the page's take is named as such, not as a game write.
        drop(l);
        ledger.lock().note_lost([(base + 0x13000, base + 0x14000)]);
        let l = ledger.lock();
        assert!(l.page_source(base + 0x13000, Some((0x8000_3000, 7)), stamp).starts_with("lost_note("));
        // A dropped history says so instead of claiming a game write.
        let mut dropped = Ledger::new();
        dropped.floor = 3;
        assert!(dropped.page_source(base, None, 0).starts_with("game_write_or_dropped_history(floor=3"));
    }

    /// The verdict line of a made-up reset by another claim's dating take: it names the take, its run, and the claim that took it.
    /// Negative controls: a take no claim made, a lost note, a dropped history, and a stamp the claim dated itself.
    #[test]
    fn cell_watch_reset_verdict_names_the_take_and_the_claim_that_took_it() {
        let m = watched(0x6430_0000_0000, 1 << 20);
        let base = m.0;
        let w = |off: u64| unsafe { std::ptr::write_volatile((base + off) as *mut u32, 7) };
        let ledger = Mutex::new(Ledger::new());
        let view = (base + 0x10000, base + 0x20000);
        let range = (view.0, view.1);
        // Claim B stamps first. The CPU writes a page of its view. Claim A then dates its own range by one take of its own.
        let b_stamp = ledger.lock().seq;
        w(0x11000);
        let a_since = ledger.lock().seq;
        let a_take = |out: &mut Vec<u64>| { out.extend(other_take(&ledger, view.0, view.1)); Some(()) };
        let a_stamp = dated_on(&ledger, view.0, view.1, a_since, a_take).expect("A's dating take is the sole take");
        let mut lines = Vec::new();
        let r = judge_with(view, &[view], b_stamp, &ledger, marked_raw, &mut |verdict, ledger| {
            assert_eq!(verdict, Refusal::Reset);
            let l = ledger.lock();
            lines.push(reset_line(&l, ("claim", 0), view, b_stamp, l.reset_by(range, b_stamp)));
        });
        assert_eq!(r, Err(Refusal::Reset), "B is refused: another claim's take reset the page");
        let line = &lines[0];
        assert!(line.contains("verdict=cpu_reset") && line.contains("stamp_origin=undated"), "{line}");
        assert!(line.contains(&format!("take(seq={a_stamp},run={:#x}..{:#x},by=claim_dating_take(range={:#x}..{:#x},since={a_since})", base + 0x11000, base + 0x12000, view.0, view.1)), "{line}");
        // The claim that dated itself shows its stamp as dated.
        assert!(ledger.lock().stamp_origin(a_stamp).starts_with(&format!("dated(range={:#x}..{:#x},since={a_since},found_pages=true)", view.0, view.1)));
        // A take no claim made.
        w(0x12000);
        let since = ledger.lock().seq;
        other_take(&ledger, base, base + (1 << 20));
        let l = ledger.lock();
        let by = l.reset_by(range, since);
        assert!(by.contains("by=not_a_claim_dating_take") && by.starts_with("take("), "{by}");
        // A lost note (a failed take or a port write the map could not date).
        drop(l);
        let since = ledger.lock().seq;
        ledger.lock().note_lost([(view.0, view.0 + 0x1000)]);
        assert!(ledger.lock().reset_by(range, since).starts_with("lost_note("));
        // Nothing after the stamp meets the range; or the history was dropped.
        let now = ledger.lock().seq;
        assert_eq!(ledger.lock().reset_by(range, now), "none_found");
        let mut dropped = Ledger::new();
        dropped.note([(0x1000, 0x2000)]);
        dropped.floor = 1;
        assert!(dropped.reset_by((0x1000, 0x2000), 0).starts_with("history_dropped(floor=1"));
        // A change the port recorded over the claim's backing (the second Reset path).
        let backing = direct_backing(0x9000_0000, 0x10000);
        let seq = port_write(&ledger, 0x9000_4000, 0x1000);
        assert!(ledger.lock().change_by(backing, seq - 1).starts_with(&format!("port_write(seq={seq},phys=0x90004000+0x1000)")));
        assert_eq!(ledger.lock().change_by(backing, seq), "none_found");
    }

    /// The asker's name is scoped: nested names restore, and the default is the unnamed claim.
    #[test]
    fn cell_watch_site_names_scope_and_restore() {
        assert_eq!(SITE.with(|s| s.get()), ("claim", 0));
        with_site("outer", 1, || {
            assert_eq!(SITE.with(|s| s.get()), ("outer", 1));
            with_site("inner", 2, || assert_eq!(SITE.with(|s| s.get()), ("inner", 2)));
            assert_eq!(SITE.with(|s| s.get()), ("outer", 1));
        });
        assert_eq!(SITE.with(|s| s.get()), ("claim", 0));
    }

    #[test]
    fn cell_watch_views_find_every_alias_of_the_physical_bytes() {
        let vma = |start: u64, size: u64, kind, phys: u64| (start, Vma {
            start, size, kind, prot: 3, phys, mtype: 0, name: String::new(), slots: 0, off: 0, born: 0,
        });
        let one: BTreeMap<u64, Vma> = [vma(0x10_0000, 0x4000, VmaKind::Direct, 0x8000), vma(0x10_4000, 0x4000, VmaKind::Direct, 0xc000),
            vma(0x20_0000, 0x4000, VmaKind::Flexible, 0x8000)].into_iter().collect();
        assert_eq!(guest_views(&one, 0x8000, 0x10000), (vec![(0x10_0000, 0x10_8000)], 0x8000), "split VMAs, one view");
        let mut two = one.clone();
        two.extend([vma(0x30_0000, 0x2000, VmaKind::Direct, 0x9000)]);
        assert_eq!(guest_views(&two, 0x8000, 0x10000), (vec![(0x10_0000, 0x10_8000), (0x30_0000, 0x30_2000)], 0xa000));
        assert_eq!(page_runs(&[0x3000, 0x1000, 0x2000, 0x8000]), vec![(0x1000, 0x4000), (0x8000, 0x9000)]);
    }
}
