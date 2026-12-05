//! Forwarded copies (`tune forward_copies`). The title fills its per-view
//! constant blocks (the graphics queue's 0x1008880010 at the courtyard gate:
//! a 4x4 matrix at +0xc0, image descriptors at +0xa00..+0xc00) with a small
//! compute kernel that copies CPU-staged words, `if (i < cb[0]) dst[i] =
//! src[i % cb[1]]` over 32-bit elements (cs 0x1008881200 in 01.007.000).
//! Draws then resolve descriptors and constants from the block, and the
//! command processor waited for the copy to complete on the GPU before each
//! draw that read a freshly copied block (~1 ms each, ~12 ms per frame at the
//! gate: FINDINGS.md 2026-10-14). The copy's result is known when it is
//! recorded (its control block and source are written by the CPU): later
//! reads of the destination by the graphics queue's command processor and
//! its parallel workers (stage preparations and their checks) take these
//! words instead of waiting. The copy itself still runs on the GPU in order.
//! An entry ends when other GPU work or a CP write touches its destination
//! (later in the stream: the words would be stale), when a reader finds a
//! word that is neither the destination's old word (the copy has not run)
//! nor the copied one (it has): the title's CPU rewrote it, or once its
//! batch completed: memory then holds the words, which are compared
//! (`STATS`); a destination whose copy did not land is not forwarded again
//! (unless a few words missed, or its inputs were unchanged: `completed`).

use parking_lot::{Mutex, RwLock};
use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use super::shaders::{Prepared, Resolved};

/// The words a copy leaves at `base` as the command processor computed them.
#[derive(Clone)]
struct Entry {
    id: u64,
    base: u64,
    words: Arc<[u32]>,
    /// The batch that performs the copy (0 while it is being recorded).
    seq: u64,
    program: u64,
    hash: u64,
    /// What it was computed from: the source's words and the control block.
    from: Inputs,
    /// The destination's words when the copy was recorded.
    old: Arc<[u32]>,
    /// The words of earlier copies into the same destination that the
    /// GPU may not have run yet when this one was recorded (at most
    /// EARLIER_MAX): memory holds one of them until this copy runs, which
    /// is not a sign of the title's rewrite (several copies into one block
    /// are recorded before the GPU runs the first; such reads had dropped
    /// the entry, and later readers waited for the GPU).
    earlier: Arc<[Arc<[u32]>]>,
    /// Diagnostics: how the dispatch bound its destination, the recording
    /// queue, and the home write-backs so far when it was recorded.
    how: &'static str,
    queue: Arc<str>,
    write_backs: u64,
    /// The flip it was recorded at (diagnostics).
    flip: u64,
}

/// A copy's inputs as read when it was recorded.
#[derive(Clone)]
pub struct Inputs {
    src: u64,
    stride: u64,
    src_words: Vec<u32>,
    cb: u64,
    count: u64,
    modulus: u64,
}

static ENTRIES: RwLock<Vec<Entry>> = RwLock::new(Vec::new());
static COUNT: AtomicUsize = AtomicUsize::new(0);
static GEN: AtomicU64 = AtomicU64::new(1);
static NEXT_ID: AtomicU64 = AtomicU64::new(1);
/// Where the live entries' destinations lie, [SPAN[0], SPAN[1]) (set with
/// every change of `ENTRIES`, under its lock): a read outside it and the
/// thread's held entries overlaps none, and `uncovered` answers without
/// making the thread's copy of the entries again (made again after every
/// change: ~1,400 a flip at the vista, ~3-4% of the graphics command
/// processor's time, 2026-10-28).
static SPAN: [AtomicU64; 2] = [AtomicU64::new(u64::MAX), AtomicU64::new(0)];

/// `SPAN` for the entries `g` (under the entries' lock).
fn note_span(g: &[Entry]) {
    let (lo, hi) = g.iter().fold((u64::MAX, 0u64), |(lo, hi), e| (lo.min(e.base), hi.max(e.base + 4 * e.words.len() as u64)));
    SPAN[0].store(lo, Ordering::Release);
    SPAN[1].store(hi, Ordering::Release);
}
/// At most this many entries live (the oldest goes first).
const MAX_ENTRIES: usize = 64;

/// [copies forwarded, entries ended by a later write, entries retired after
/// their batch, words served, stage reads that needed no wait thanks to
/// them, words compared equal after the copy ran, words still as before the
/// copy then (it did not land), copies not forwarded (inputs GPU work still
/// writes, odd formats or sizes), entries ended because a reader found the
/// title had rewritten the destination, words the title rewrote after the
/// copy ran, entries not compared because their destination lies in a
/// video-memory home].
pub static STATS: [AtomicU64; 11] = [const { AtomicU64::new(0) }; 11];

/// A copy kernel's words checked against memory once its batch completed
/// (`DS_FE2_CHECK_COPIES`). Never served to readers.
struct Check {
    id: u64,
    base: u64,
    words: Vec<u32>,
    /// The destination's words when the copy was recorded.
    old: Vec<u32>,
    /// Its batch (0 until submitted).
    seq: u64,
    /// What it checks (a worker's buffer update, or a copy left a dispatch:
    /// `add_check`) and the recording queue (diagnostics).
    what: &'static str,
    queue: Arc<str>,
    /// Added by a graphics helper queue (gpu-gfx-par*), counted apart (HELPER_CHECKS).
    helper: bool,
    /// Added on a chunk of a `tune fwd_par` 2 run (counted apart, `fp::*`), the flip it was
    /// recorded at, and whether the turn step would have refused its entry (`shadow_turn`).
    fwd: bool,
    flip: u64,
    refuse: bool,
}

static CHECKS: Mutex<Vec<Check>> = Mutex::new(Vec::new());
static CHECK_COUNT: AtomicUsize = AtomicUsize::new(0);
/// Live checks per 64 KiB page of their destinations, by a hash of the
/// page: a write whose pages all count 0 ends none (no lock taken).
static CHECK_PAGES: [std::sync::atomic::AtomicU32; 1024] = [const { std::sync::atomic::AtomicU32::new(0) }; 1024];

fn check_pages(base: u64, n: u64) -> impl Iterator<Item = &'static std::sync::atomic::AtomicU32> {
    let (first, last) = (base >> 16, (base + n.max(1) - 1) >> 16);
    // At most every slot once (a range over 1024 pages counts them all).
    let pages = (last - first + 1).min(1024);
    (0..pages).map(move |k| &CHECK_PAGES[((first + k).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 54) as usize])
}

fn check_untrack(c: &Check) {
    for slot in check_pages(c.base, 4 * c.words.len() as u64) {
        slot.fetch_sub(1, Ordering::AcqRel);
    }
}
/// At most this many checks wait for their batches (the oldest goes first).
const MAX_CHECKS: usize = 4096;
/// The workers' buffer updates: [recorded, words, words equal after their
/// batch completed, words still as before (it did not land), words other
/// than both (rewritten since), checks ended by a later write].
pub static CHECK_STATS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
/// The graphics helpers' checks: [added, words equal, words as before, words rewritten, ended by later writes].
static HELPER_CHECKS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// Resource indices of a recognized copy kernel.
#[derive(Clone, Copy)]
struct Roles {
    src: usize,
    dst: usize,
    cb: usize,
}

/// The copy kernel's code hash once recognized (0: not yet).
static COPY_HASH: AtomicU64 = AtomicU64::new(0);

/// Recent copy-kernel dispatches of every queue (diagnostics of copies that
/// did not land): (queue, destination, bytes, flip), the newest last.
static RECENT_COPIES: Mutex<std::collections::VecDeque<(Arc<str>, u64, u64, u64)>> = Mutex::new(std::collections::VecDeque::new());

/// A dispatch of `p` on queue `queue` (`exec`, every queue): a copy
/// kernel's goes into `RECENT_COPIES` with its destination.
/// Whether `code_hash` is the copy kernel's (once a dispatch of it was recognized).
#[inline]
pub fn is_copy_hash(code_hash: u64) -> bool {
    code_hash != 0 && COPY_HASH.load(Ordering::Relaxed) == code_hash
}

pub fn note_dispatch(p: &Prepared, groups: [u32; 3], queue: &str) -> Option<(u64, u64)> {
    let h = COPY_HASH.load(Ordering::Acquire);
    if h == 0 || p.code_hash != h {
        return None;
    }
    let r = roles(p)?;
    let Some(Resolved::Buffer(dst)) = p.found.resources.get(r.dst) else { return None };
    let bytes = (groups[0] as u64 * 64).min(dst.num_records as u64) * 4;
    let mut g = RECENT_COPIES.lock();
    if g.len() >= 512 {
        g.pop_front();
    }
    g.push_back((Arc::from(queue), dst.base, bytes, super::FRAMES.load(Ordering::Relaxed)));
    Some((dst.base, bytes))
}

/// The recent copies over [a, a+n) (`RECENT_COPIES`), newest first.
fn copies_over(a: u64, n: u64) -> String {
    let g = RECENT_COPIES.lock();
    let v: Vec<String> = g.iter().rev().filter(|c| c.1 < a + n && a < c.1 + c.2).take(8).map(|c| format!("{} {:#x}+{:#x} at flip {}", c.0, c.1, c.2, c.3)).collect();
    if v.is_empty() { "none in the ring".into() } else { v.join("; ") }
}

/// Whether a copy kernel dispatch of a queue other than the graphics queue's wrote into [a, a+n)
/// within the last `flips` flips (`RECENT_COPIES`, every queue, 512 entries): a read of such words
/// waits for a compute queue's copy, which only the graphics CP's own copies are forwarded over
/// (`tune title_waits` census).
pub fn recent_copy_over(a: u64, n: u64, flips: u64) -> bool {
    let now = super::FRAMES.load(Ordering::Relaxed);
    let g = RECENT_COPIES.lock();
    g.iter().rev().take_while(|c| now.saturating_sub(c.3) <= flips).any(|c| !c.0.starts_with("gpu-gfx") && c.1 < a + n && a < c.1 + c.2)
}

/// Recognition per program code hash (Some: the copy kernel).
static PROGRAMS: Mutex<Option<HashMap<u64, Option<Roles>>>> = Mutex::new(None);
/// (program hash, destination) pairs whose forwarded words once differed
/// from memory: not forwarded again.
static DISTRUSTED: Mutex<Option<HashSet<(u64, u64)>>> = Mutex::new(None);

thread_local! {
    /// This thread reads guest memory for the graphics queue (1) or for a
    /// compute queue (2, `enable_foreign`); 0: neither.
    static HERE: Cell<u8> = const { Cell::new(0) };
    /// A compute thread's stage in progress takes forwarded words
    /// (`stage_begin`: `tune forward_compute`, read once per command).
    static LATCH: Cell<bool> = const { Cell::new(false) };
    /// The stage in progress stopped taking them (a refused cover, a join, a
    /// re-preparation: memory as without forwarding).
    static SUSPEND: Cell<bool> = const { Cell::new(false) };
    /// The stage's reads were covered by entries (`uncovered_foreign`).
    static COVER: Cell<bool> = const { Cell::new(false) };
    /// This thread's copy of the entries: (generation, [(base, bytes,
    /// copied words, old words)], the span [lo, hi) they lie in).
    static LOCAL: RefCell<(u64, Vec<LocalEntry>, (u64, u64))> = const { RefCell::new((0, Vec::new(), (0, 0))) };
}

/// Diagnostics (traced waits): the forwarding state over [a, a+n) as this
/// thread sees it.
pub fn describe(a: u64, n: u64) -> String {
    let here = match HERE.with(|h| h.get()) {
        1 => "true",
        2 if !(super::tune::forward_compute_on() || matches!(super::tune::title_waits(), 2 | 3)) => "compute off",
        2 if SUSPEND.with(|s| s.get()) => "compute suspended",
        2 => "compute on",
        _ => "false",
    };
    let global: Vec<String> = ENTRIES.read().iter().filter(|e| e.base < a + n && a < e.base + 4 * e.words.len() as u64).map(|e| format!("{:#x}+{:#x} batch {}", e.base, 4 * e.words.len(), e.seq)).collect();
    let local = if active() { with_local_span(|v, _| v.iter().filter(|e| e.0 < a + n && a < e.0 + e.1).count()) } else { 0 };
    format!("forwarding here {here}, entries {} (global: {}), this thread's copy {local}", COUNT.load(Ordering::Acquire), if global.is_empty() { "none".to_string() } else { global.join(", ") })
}

/// The graphics command processor's own view while it records past a
/// parallel run (`Exec::past_begin`, `tune forward_held`): the run's workers
/// record earlier commands at the same time, so the copies it forwards meanwhile
/// stay its own (`entries`), and the global entries its writes end are only
/// hidden from it (`hidden`, by id); the stretch's commit publishes both
/// (`hold_commit`), its drop forgets them (`hold_drop`).
struct Held {
    entries: Vec<Entry>,
    hidden: Vec<u64>,
    /// Bumped at each change (this thread's view is cached by it and GEN).
    version: u64,
    /// The view's own entries are served to its thread's reads (main's: true). A chunk's view
    /// under `tune fwd_par` serves none of its own: they wait for the chunk's turn.
    serve_own: bool,
}

thread_local! {
    static HELD: RefCell<Option<Held>> = const { RefCell::new(None) };
    /// Moves at every change of this thread's held view (begun, committed, dropped, an entry
    /// added, ended or hidden), none of which moves `GEN` (`tune read_lean`: `view_epoch`).
    static HELD_EPOCH: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// This thread's held view changed (`HELD_EPOCH`).
#[inline]
fn held_moved() {
    HELD_EPOCH.with(|e| e.set(e.get().wrapping_add(1)));
}

/// `tune read_lean`: moves whenever this thread's held view changes (`GEN` does not then).
#[inline]
pub fn view_epoch() -> u64 {
    HELD_EPOCH.with(|e| e.get())
}

/// Whether this thread records with a held view (`hold_begin`).
pub fn held() -> bool {
    HELD.with(|h| h.borrow().is_some())
}

/// A held stretch begins on this thread (the graphics CP past a run).
pub fn hold_begin() {
    HELD.with(|h| *h.borrow_mut() = Some(Held { entries: Vec::new(), hidden: Vec::new(), version: 0, serve_own: true }));
    held_moved();
}

/// The held stretch is committed: its entries become global (submitted with
/// its batches next, `submitted`) and the global entries its writes ended go.
pub fn hold_commit() {
    if let Some(held) = HELD.with(|h| h.borrow_mut().take()) {
        held_moved();
        publish(held);
    }
}

/// A held stretch's entries become global and the global entries its
/// writes ended go (`hold_commit`).
fn publish(held: Held) {
    if held.entries.is_empty() && held.hidden.is_empty() {
        return;
    }
    let mut g = ENTRIES.write();
    g.retain(|e| !held.hidden.contains(&e.id));
    for e in held.entries {
        let end = e.base + 4 * e.words.len() as u64;
        g.retain(|x| !(x.base < end && e.base < x.base + 4 * x.words.len() as u64));
        if g.len() >= MAX_ENTRIES {
            g.remove(0);
        }
        g.push(e);
        HELD_STATS[1].fetch_add(1, Ordering::Relaxed);
    }
    COUNT.store(g.len(), Ordering::Release);
    note_span(&g);
    GEN.fetch_add(1, Ordering::AcqRel);
}

/// The held stretch is dropped (recorded again from where it began): what it
/// forwarded is forgotten, the global entries are as they were.
pub fn hold_drop() {
    if let Some(held) = HELD.with(|h| h.borrow_mut().take()) {
        held_moved();
        // (A chunk's view under `tune fwd_par` is counted apart: `chunk_discard`.)
        if held.serve_own {
            HELD_STATS[2].fetch_add(held.entries.len() as u64, Ordering::Relaxed);
        }
    }
}

/// [copies forwarded in held stretches, published at their commit, dropped].
pub static HELD_STATS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

// ---- Core2: the version view (S3b-2) ---------------------------------------------------------
// A core2 recorder reads stage words through the planner's versions instead of the global table:
// the copies the planner evaluated (`core2::planner`), the live ones at its piece's start and the
// piece's own at packets before the current one. A word is served only while guest memory holds
// the version's word or the word the destination held before the copy (the staleness guard); the
// recorder's own writes after a version hide it; the served ranges leave the CPU read set
// (`uncovered_served`) and are kept per version for the committer, which confirms each version and
// checks each served read (`core2::committer`, draft 1g). With the view installed the global
// table is not consulted on this thread: its entries have no check at the commit.

/// What a recorder's piece took from one version: the ranges, the latest reader packet, whether the
/// version is the piece's own, and its piece.
pub struct VUsed {
    pub ranges: super::ranges::Ranges,
    pub pkt: u64,
    pub own: bool,
    pub piece: u64,
    /// The version, when it is a compute queue's (`core2::cplan`, S3b-4): the fourth source.
    pub foreign: Option<Arc<super::core2::cplan::CVersion>>,
}

/// The key of a compute queue's version among the view's version ids (`hidden`, `served`, `used`): its
/// id with the top bit set, so that it cannot meet a planner version's id.
const FKEY: u64 = 1 << 63;

#[inline]
fn fid(v: &super::core2::cplan::CVersion) -> u64 {
    v.id | FKEY
}

struct VView {
    /// The live versions at the piece's start, by destination (disjoint).
    start: Arc<[Arc<super::core2::piece::Version>]>,
    /// The piece's own versions, in stream order.
    own: Vec<Arc<super::core2::piece::Version>>,
    /// Versions hidden (a write of the piece after them, or the guard refused them), by id.
    hidden: HashSet<u64>,
    /// The packet being recorded.
    cur: u64,
    /// The ranges served since the packet began: (version, lo, hi).
    served: Vec<(u64, u64, u64)>,
    used: HashMap<u64, VUsed>,
    /// The compute queues' versions the claim brought (S3b-4), by destination, and the longest of them.
    foreign: Arc<[Arc<super::core2::cplan::CVersion>]>,
    fmax: u64,
    /// The span [lo, hi) of every destination.
    lo: u64,
    hi: u64,
    /// Counts, added to `core2::copy` when the view ends: reads served from the piece's own and from
    /// the start list, reads the guard refused, reads `read_lean` skipped that a version overlapped.
    n_in: u64,
    n_start: u64,
    n_guard: u64,
    n_skip: u64,
    /// Reads served from a compute queue's version.
    n_foreign: u64,
    /// Lane RCS (`tune core2_rcs` 1): the calls of `view_overlay` and `view_word` are counted, 1 in 8
    /// timed. False at level 0: one bool test a call.
    rcs: bool,
    rcs_n: u32,
}

/// Lane RCS: the start of a timed serve call (0: not timed); when it drops, 8 x its ticks go to the part.
struct ServeTimer(u64);

impl Drop for ServeTimer {
    fn drop(&mut self) {
        if self.0 != 0 {
            super::core2::rcs::serve_ticks(8 * super::core2::tsc().wrapping_sub(self.0));
        }
    }
}

impl VView {
    /// Counts a serve call; every 8th is timed.
    #[inline]
    fn rcs_enter(&mut self) -> ServeTimer {
        if !self.rcs {
            return ServeTimer(0);
        }
        let n = self.rcs_n;
        self.rcs_n = n.wrapping_add(1);
        ServeTimer(if n & 7 == 0 { super::core2::tsc() } else { 0 })
    }
}

thread_local! {
    static VIEW: RefCell<Option<VView>> = const { RefCell::new(None) };
    /// The view is installed on this thread (a plain flag: read by every read and write).
    static VIEW_ON: Cell<bool> = const { Cell::new(false) };
    /// `written` has something to do on this thread: a view or a position write log.
    static HOOK: Cell<bool> = const { Cell::new(false) };
    /// The packet being recorded or run (core2 command processors, `set_pos`).
    static POS: Cell<u64> = const { Cell::new(0) };
    /// Position write log (packet, address, bytes) of the piece being recorded or run.
    static WLOG: RefCell<Option<Vec<(u64, u64, u64)>>> = const { RefCell::new(None) };
}

/// The address of the packet this thread's core2 command processor is on (0: none yet).
#[inline]
pub fn pos() -> u64 {
    POS.with(|p| p.get())
}

/// A core2 command processor is on the packet at `at`: the version view serves versions made at
/// packets before it, and the position write log notes writes at it.
#[inline]
pub fn set_pos(at: u64) {
    POS.with(|p| p.set(at));
    if VIEW_ON.with(|v| v.get()) {
        VIEW.with(|v| {
            if let Some(x) = v.borrow_mut().as_mut() {
                x.cur = at;
                x.served.clear();
            }
        });
    }
}

/// Starts the version view on this thread for a piece whose live versions at its start are
/// `start` and which made `own`; `foreign` are the compute queues' versions its claim brought (S3b-4;
/// the fourth source, consulted after the other two: their destinations are in the view's span and
/// the cache key moves with the view, like theirs).
pub fn view_begin(start: Arc<[Arc<super::core2::piece::Version>]>, own: &[Arc<super::core2::piece::Version>], foreign: Arc<[Arc<super::core2::cplan::CVersion>]>) {
    let (mut lo, mut hi) = (u64::MAX, 0u64);
    for v in start.iter().chain(own.iter()) {
        lo = lo.min(v.dst.0);
        hi = hi.max(v.dst.0 + v.dst.1);
    }
    let mut fmax = 0u64;
    for v in foreign.iter() {
        lo = lo.min(v.dst.0);
        hi = hi.max(v.dst.0 + v.dst.1);
        fmax = fmax.max(v.dst.1);
    }
    // (By destination, as `view_each_foreign` looks them up.)
    let foreign = if foreign.windows(2).all(|w| w[0].dst.0 <= w[1].dst.0) {
        foreign
    } else {
        let mut v = foreign.to_vec();
        v.sort_by_key(|x| x.dst.0);
        v.into()
    };
    VIEW.with(|v| {
        *v.borrow_mut() = Some(VView { start, own: own.to_vec(), hidden: HashSet::new(), cur: 0, served: Vec::new(), used: HashMap::new(), foreign, fmax, lo, hi, n_in: 0, n_start: 0, n_guard: 0, n_skip: 0, n_foreign: 0, rcs: super::core2::rcs::on(), rcs_n: 0 });
    });
    VIEW_ON.with(|v| v.set(true));
    HOOK.with(|h| h.set(true));
    // (The reader's lean snapshots of the forward state are keyed by this.)
    held_moved();
}

/// Ends the version view: what the piece took, by version.
pub fn view_end() -> Vec<(u64, VUsed)> {
    VIEW_ON.with(|v| v.set(false));
    HOOK.with(|h| h.set(WLOG.with(|w| w.borrow().is_some())));
    held_moved();
    let Some(x) = VIEW.with(|v| v.borrow_mut().take()) else { return Vec::new() };
    use super::core2::copy::{K_MISS_GUARD, K_MISS_SKIP, K_SERVED_FOREIGN, K_SERVED_IN, K_SERVED_START, add};
    add(K_SERVED_FOREIGN, x.n_foreign);
    add(K_SERVED_IN, x.n_in);
    add(K_SERVED_START, x.n_start);
    add(K_MISS_GUARD, x.n_guard);
    add(K_MISS_SKIP, x.n_skip);
    if x.rcs {
        super::core2::rcs::serve_counts(x.rcs_n as u64, (x.rcs_n as u64 + 7) / 8);
    }
    x.used.into_iter().collect()
}

/// Lane PASS: what the piece took from versions since the view began or the last take, taken; the view goes
/// on (a segment cut).
pub fn view_take_used() -> Vec<(u64, VUsed)> {
    VIEW.with(|v| v.borrow_mut().as_mut().map(|x| std::mem::take(&mut x.used).into_iter().collect()).unwrap_or_default())
}

/// Whether words were served from a version since the packet began.
pub fn view_served_any() -> bool {
    VIEW_ON.with(|v| v.get()) && VIEW.with(|v| v.borrow().as_ref().is_some_and(|x| !x.served.is_empty()))
}

/// Whether words of a compute queue's version were served over `reads` since the packet began (a read
/// that still gave back after them is counted apart, S3b-4).
pub fn served_foreign_over(reads: &[(u64, u64)]) -> bool {
    VIEW_ON.with(|v| v.get())
        && VIEW.with(|v| {
            v.borrow().as_ref().is_some_and(|x| x.served.iter().any(|s| s.0 & FKEY != 0 && reads.iter().any(|&(a, n)| s.1 < a + n && a < s.2)))
        })
}

/// Starts a position write log on this thread.
pub fn wlog_begin() {
    WLOG.with(|w| *w.borrow_mut() = Some(Vec::new()));
    HOOK.with(|h| h.set(true));
}

/// Ends it: the writes (packet, address, bytes) in the order they were noted.
pub fn wlog_take() -> Vec<(u64, u64, u64)> {
    let v = WLOG.with(|w| w.borrow_mut().take()).unwrap_or_default();
    HOOK.with(|h| h.set(VIEW_ON.with(|x| x.get())));
    v
}

/// The versions of the view that overlap [addr, end) and are visible at the current packet (not
/// hidden; the piece's own only if made at an earlier packet), as `f` takes them: the version and
/// whether it is the piece's own. Own versions first, newest first.
fn view_each(x: &VView, addr: u64, end: u64, mut f: impl FnMut(&Arc<super::core2::piece::Version>, bool)) {
    for v in x.own.iter().rev() {
        if v.pos < x.cur && v.dst.0 < end && addr < v.dst.0 + v.dst.1 && !x.hidden.contains(&v.id) {
            f(v, true);
        }
    }
    // (Disjoint and sorted by base: the ends rise with the bases.)
    let mut j = x.start.partition_point(|v| v.dst.0 < end);
    while j > 0 {
        j -= 1;
        let v = &x.start[j];
        if v.dst.0 + v.dst.1 <= addr {
            break;
        }
        if !x.hidden.contains(&v.id) {
            f(v, false);
        }
    }
}

/// The compute queues' versions of the view that overlap [addr, end) and are not hidden, highest base
/// first.
fn view_each_foreign(x: &VView, addr: u64, end: u64, mut f: impl FnMut(&Arc<super::core2::cplan::CVersion>)) {
    let mut j = x.foreign.partition_point(|v| v.dst.0 < end);
    while j > 0 {
        j -= 1;
        let v = &x.foreign[j];
        if v.dst.0 + x.fmax <= addr {
            break;
        }
        if v.dst.0 + v.dst.1 > addr && !x.hidden.contains(&fid(v)) {
            f(v);
        }
    }
}

/// The staleness guard for a compute queue's version: memory's word `m` at word `k` is the copied
/// word, the word the destination held when it was planned, or one of the words of the versions it
/// replaced over the same destination.
#[inline]
fn fversion_word_ok(v: &super::core2::cplan::CVersion, k: usize, m: u32) -> bool {
    v.words[k] == m || v.old.as_ref().is_some_and(|o| o.get(k) == Some(&m)) || v.earlier.iter().any(|e| e.get(k) == Some(&m))
}

/// Whether memory's word `m` at word `k` of `v` is one it can hold: the copied word, or one it can
/// hold before the copy runs.
#[inline]
fn version_word_ok(v: &super::core2::piece::Version, k: usize, m: u32) -> bool {
    v.words[k] == m || v.old.get(k) == Some(&m) || v.earlier.iter().any(|e| e.get(k) == Some(&m))
}

impl VView {
    /// `v` served [lo, hi) to the reader at the current packet.
    fn served_range(&mut self, v: &super::core2::piece::Version, own: bool, lo: u64, hi: u64) {
        match self.served.last_mut() {
            Some(l) if l.0 == v.id && l.2 == lo => l.2 = hi,
            _ => self.served.push((v.id, lo, hi)),
        }
        let cur = self.cur;
        let u = self.used.entry(v.id).or_insert_with(|| VUsed { ranges: super::ranges::Ranges::new(), pkt: 0, own, piece: v.piece, foreign: None });
        u.ranges.insert(lo, hi - lo);
        u.pkt = u.pkt.max(cur);
    }

    /// A compute queue's version served [lo, hi) to the reader at the current packet.
    fn served_range_f(&mut self, v: &Arc<super::core2::cplan::CVersion>, lo: u64, hi: u64) {
        let id = fid(v);
        match self.served.last_mut() {
            Some(l) if l.0 == id && l.2 == lo => l.2 = hi,
            _ => self.served.push((id, lo, hi)),
        }
        let cur = self.cur;
        let u = self.used.entry(id).or_insert_with(|| VUsed { ranges: super::ranges::Ranges::new(), pkt: 0, own: false, piece: 0, foreign: Some(v.clone()) });
        u.ranges.insert(lo, hi - lo);
        u.pkt = u.pkt.max(cur);
    }

    /// The guard refused `v`: it is hidden for the rest of the piece and what it served leaves the
    /// served list.
    fn refuse(&mut self, id: u64) {
        self.hidden.insert(id);
        self.served.retain(|s| s.0 != id);
        self.n_guard += 1;
    }
}

/// `overlay` on a thread with the view.
fn view_overlay(addr: u64, out: &mut [u32]) {
    let end = addr + 4 * out.len() as u64;
    VIEW.with(|c| {
        let mut b = c.borrow_mut();
        let Some(x) = b.as_mut() else { return };
        let _t = x.rcs_enter();
        if end <= x.lo || x.hi <= addr {
            return;
        }
        let mut cand: Vec<(Arc<super::core2::piece::Version>, bool)> = Vec::new();
        view_each(x, addr, end, |v, own| cand.push((v.clone(), own)));
        let (mut in_piece, mut from_start) = (false, false);
        for (v, own) in cand {
            let (b0, len) = v.dst;
            let (lo, hi) = (addr.max(b0), end.min(b0 + len));
            if lo >= hi {
                continue;
            }
            let ok = (lo..hi).step_by(4).all(|a| version_word_ok(&v, ((a - b0) / 4) as usize, out[((a - addr) / 4) as usize]));
            if !ok {
                x.refuse(v.id);
                continue;
            }
            for a in (lo..hi).step_by(4) {
                out[((a - addr) / 4) as usize] = v.words[((a - b0) / 4) as usize];
            }
            x.served_range(&v, own, lo, hi);
            if own {
                in_piece = true;
            } else {
                from_start = true;
            }
        }
        x.n_in += in_piece as u64;
        x.n_start += from_start as u64;
        // (The fourth source: the compute queues' versions. A version its command processor refused
        // is not served at all. The guard looks at what is in `out` now, memory's word or one a
        // source above put there; one it cannot account for refuses the version.)
        if !x.foreign.is_empty() {
            let mut fc: Vec<Arc<super::core2::cplan::CVersion>> = Vec::new();
            view_each_foreign(x, addr, end, |v| fc.push(v.clone()));
            let mut from_foreign = false;
            if !fc.is_empty() {
                super::core2::cplan::REACH[2].fetch_add(1, Ordering::Relaxed);
                if fc.iter().any(|v| v.bad.load(Ordering::Relaxed) != 0) {
                    super::core2::cplan::REACH[3].fetch_add(1, Ordering::Relaxed);
                }
            }
            for v in fc {
                if v.bad.load(Ordering::Relaxed) != 0 {
                    x.hidden.insert(fid(&v));
                    continue;
                }
                let (b0, len) = v.dst;
                let (lo, hi) = (addr.max(b0), end.min(b0 + len));
                if lo >= hi {
                    continue;
                }
                let ok = (lo..hi).step_by(4).all(|a| fversion_word_ok(&v, ((a - b0) / 4) as usize, out[((a - addr) / 4) as usize]));
                if !ok {
                    x.refuse(fid(&v));
                    continue;
                }
                for a in (lo..hi).step_by(4) {
                    out[((a - addr) / 4) as usize] = v.words[((a - b0) / 4) as usize];
                }
                x.served_range_f(&v, lo, hi);
                from_foreign = true;
            }
            x.n_foreign += from_foreign as u64;
        }
    });
}

/// `word_or` on a thread with the view.
fn view_word(addr: u64, mem: u32) -> u32 {
    VIEW.with(|c| {
        let mut b = c.borrow_mut();
        let Some(x) = b.as_mut() else { return mem };
        let _t = x.rcs_enter();
        if addr < x.lo || x.hi <= addr {
            return mem;
        }
        let mut cand: Option<(Arc<super::core2::piece::Version>, bool)> = None;
        view_each(x, addr, addr + 4, |v, own| {
            if cand.is_none() {
                cand = Some((v.clone(), own));
            }
        });
        let Some((v, own)) = cand else {
            if x.foreign.is_empty() {
                return mem;
            }
            let mut fc: Option<Arc<super::core2::cplan::CVersion>> = None;
            view_each_foreign(x, addr, addr + 4, |v| {
                if fc.is_none() {
                    fc = Some(v.clone());
                }
            });
            let Some(v) = fc else { return mem };
            super::core2::cplan::REACH[2].fetch_add(1, Ordering::Relaxed);
            if v.bad.load(Ordering::Relaxed) != 0 {
                super::core2::cplan::REACH[3].fetch_add(1, Ordering::Relaxed);
                x.hidden.insert(fid(&v));
                return mem;
            }
            let k = ((addr - v.dst.0) / 4) as usize;
            if !fversion_word_ok(&v, k, mem) {
                x.refuse(fid(&v));
                return mem;
            }
            x.served_range_f(&v, addr, addr + 4);
            x.n_foreign += 1;
            return v.words[k];
        };
        let k = ((addr - v.dst.0) / 4) as usize;
        if !version_word_ok(&v, k, mem) {
            x.refuse(v.id);
            return mem;
        }
        x.served_range(&v, own, addr, addr + 4);
        if own {
            x.n_in += 1;
        } else {
            x.n_start += 1;
        }
        v.words[k]
    })
}

/// The part of `reads` outside `cover`.
fn subtract(reads: &[(u64, u64)], mut cover: Vec<(u64, u64)>) -> Vec<(u64, u64)> {
    cover.sort_unstable();
    let mut out = Vec::with_capacity(reads.len());
    for &(a, n) in reads {
        let end = a + n;
        let mut at = a;
        for &(s, e) in cover.iter().filter(|c| c.0 < end && a < c.1) {
            if s > at {
                out.push((at, s - at));
            }
            at = at.max(e);
        }
        if at < end {
            out.push((at, end - at));
        }
    }
    out
}

/// A recorder's stage reads without the words served from versions since the packet began (what
/// the read set and the read wait leave). None: nothing was served over them.
pub fn uncovered_served(reads: &[(u64, u64)]) -> Option<Vec<(u64, u64)>> {
    VIEW.with(|c| {
        let b = c.borrow();
        let x = b.as_ref()?;
        if x.served.is_empty() || !reads.iter().any(|&(a, n)| x.served.iter().any(|s| s.1 < a + n && a < s.2)) {
            return None;
        }
        Some(subtract(reads, x.served.iter().map(|s| (s.1, s.2)).collect()))
    })
}

/// `uncovered` on a thread with the view: the reads without the destinations of the versions
/// visible now (no guard: the answer is a diagnostic's).
fn view_uncovered(reads: &[(u64, u64)]) -> Option<Vec<(u64, u64)>> {
    VIEW.with(|c| {
        let b = c.borrow();
        let x = b.as_ref()?;
        let mut cover = Vec::new();
        for &(a, n) in reads {
            if a + n <= x.lo || x.hi <= a {
                continue;
            }
            view_each(x, a, a + n, |v, _| cover.push((v.dst.0.max(a), (v.dst.0 + v.dst.1).min(a + n))));
            view_each_foreign(x, a, a + n, |v| cover.push((v.dst.0.max(a), (v.dst.0 + v.dst.1).min(a + n))));
        }
        if cover.is_empty() { None } else { Some(subtract(reads, cover)) }
    })
}

/// A read `read_lean` skipped overlapped a version of the view: counted (`K_MISS_SKIP`).
pub fn view_note_skip(addr: u64, end: u64) {
    if !VIEW_ON.with(|v| v.get()) {
        return;
    }
    VIEW.with(|c| {
        let mut b = c.borrow_mut();
        let Some(x) = b.as_mut() else { return };
        if end <= x.lo || x.hi <= addr {
            return;
        }
        let mut any = false;
        view_each(x, addr, end, |_, _| any = true);
        view_each_foreign(x, addr, end, |_| any = true);
        x.n_skip += any as u64;
    });
}

/// A write of the piece over [a, a + n) (`written`): the view's versions it overlaps are hidden
/// (the piece's own only if made at an earlier packet than the write), and the position write log
/// notes it.
fn hook_written(a: u64, n: u64) {
    if n == 0 {
        return;
    }
    if VIEW_ON.with(|v| v.get()) {
        VIEW.with(|c| {
            let mut b = c.borrow_mut();
            let Some(x) = b.as_mut() else { return };
            if a + n <= x.lo || x.hi <= a {
                return;
            }
            let mut ids = Vec::new();
            view_each(x, a, a + n, |v, _| ids.push(v.id));
            // (A compute queue's version the piece's write overlaps is hidden the same way.)
            view_each_foreign(x, a, a + n, |v| ids.push(fid(v)));
            for id in ids {
                x.hidden.insert(id);
                x.served.retain(|s| s.0 != id);
            }
        });
    }
    WLOG.with(|w| {
        if let Some(l) = w.borrow_mut().as_mut() {
            l.push((POS.with(|p| p.get()), a, n));
        }
    });
}

/// The words guest memory holds over `n` words from `a` now (empty when not readable).
pub fn read_guest_words(a: u64, n: usize) -> Arc<[u32]> {
    if super::cp::guest_readable(a, 4 * n as u64) {
        let mut v = vec![0u32; n];
        unsafe { read_words(a, &mut v) };
        v.into()
    } else {
        Arc::from(Vec::new())
    }
}

/// A planner version the committer confirmed becomes a global entry, dated with its batch's
/// sequence (what its own executor would have added had it recorded the dispatch). Its id.
pub fn add_version(v: &super::core2::piece::Version, seq: u64) -> u64 {
    let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    let words: Arc<[u32]> = Arc::from(v.words.as_slice());
    let earlier: Arc<[Arc<[u32]>]> = v.earlier.iter().map(|e| Arc::<[u32]>::from(e.as_slice())).collect::<Vec<_>>().into();
    let base = v.dst.0;
    let end = base + v.dst.1;
    // (Lane OTH, `tune core2_oth` 1 or more: counting only, the wait for the lock.)
    let tl = if super::core2::oth::on() { super::core2::tsc() } else { 0 };
    let mut g = ENTRIES.write();
    if tl != 0 {
        super::core2::oth::note_lock(tl);
    }
    g.retain(|e| !(e.base < end && base < e.base + 4 * e.words.len() as u64));
    if g.len() >= MAX_ENTRIES {
        g.remove(0);
    }
    g.push(Entry { id, base, words, seq, program: v.program, hash: v.hash, from: (*v.from).clone(), old: v.old.clone(), earlier, how: "a planner version", queue: "gpu-gfx".into(), write_backs: super::homes::WRITE_BACKS.load(Ordering::Relaxed), flip: super::FRAMES.load(Ordering::Relaxed) });
    COUNT.store(g.len(), Ordering::Release);
    note_span(&g);
    GEN.fetch_add(1, Ordering::AcqRel);
    STATS[0].fetch_add(1, Ordering::Relaxed);
    id
}

/// Lane OTH (`tune core2_oth` 3): `add_version` for a piece's versions in one go. Each entry is built before
/// the lock (the words, the earlier lists, the inputs, a shared queue name); then the table is locked once
/// and takes them in order, each ending the entries `add_version` would end, with the same ids; the entries
/// that ended are dropped after the lock is released.
pub fn add_versions(list: &[(&super::core2::piece::Version, u64)]) {
    static QUEUE: std::sync::OnceLock<Arc<str>> = std::sync::OnceLock::new();
    let queue = QUEUE.get_or_init(|| "gpu-gfx".into());
    let mut built: Vec<(Entry, u64)> = Vec::with_capacity(list.len());
    for &(v, seq) in list {
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let words: Arc<[u32]> = Arc::from(v.words.as_slice());
        let earlier: Arc<[Arc<[u32]>]> = v.earlier.iter().map(|e| Arc::<[u32]>::from(e.as_slice())).collect::<Vec<_>>().into();
        let base = v.dst.0;
        let end = base + v.dst.1;
        built.push((Entry { id, base, words, seq, program: v.program, hash: v.hash, from: (*v.from).clone(), old: v.old.clone(), earlier, how: "a planner version", queue: queue.clone(), write_backs: super::homes::WRITE_BACKS.load(Ordering::Relaxed), flip: super::FRAMES.load(Ordering::Relaxed) }, end));
    }
    let mut ended: Vec<Entry> = Vec::new();
    let tl = if super::core2::oth::on() { super::core2::tsc() } else { 0 };
    let mut g = ENTRIES.write();
    if tl != 0 {
        super::core2::oth::note_lock(tl);
    }
    for (e, end) in built {
        let base = e.base;
        let mut i = 0;
        while i < g.len() {
            let hit = g[i].base < end && base < g[i].base + 4 * g[i].words.len() as u64;
            if hit {
                ended.push(g.remove(i));
            } else {
                i += 1;
            }
        }
        if g.len() >= MAX_ENTRIES {
            ended.push(g.remove(0));
        }
        g.push(e);
        COUNT.store(g.len(), Ordering::Release);
        note_span(&g);
        GEN.fetch_add(1, Ordering::AcqRel);
        STATS[0].fetch_add(1, Ordering::Relaxed);
    }
    drop(g);
    drop(ended);
}

// ---- `tune fwd_par` ------------------------------------------------------------------------
// A level-3 split run that crosses events (`par::Run::fwd`): its helpers' chunks forward the
// copies they record. Mode 1: the chunk's entries stay in a view of its own thread (its own
// reads are not served them: `Held::serve_own`) and are published at the chunk's ordered turn,
// before its batches are submitted, once their inputs are checked against what the earlier parts
// of the run write (`publish_chunk`); the global entries the chunk's writes meet end then. A
// chunk that does not commit (cancelled, failed, dropped) forgets its view and the table stays
// as it was (`chunk_discard`). Mode 2: nothing is made or published; the same steps are
// counted on what would happen (`shadow_add`, `shadow_turn`).

/// Counters' positions in `FP` (cumulative since boot; `LIVE_PEAK`: since the last status print).
pub mod fp {
    pub const RUNS: usize = 0;
    pub const CHUNKS: usize = 1;
    pub const MADE: usize = 2;
    pub const PUBLISHED: usize = 3;
    pub const REF_INPUTS: usize = 4;
    pub const REF_UNKNOWN: usize = 5;
    pub const DISC_CANCELLED: usize = 6;
    pub const DISC_FAILED: usize = 7;
    pub const DISC_DROPPED: usize = 8;
    pub const ENDED: usize = 9;
    pub const STEP_NS: usize = 10;
    pub const LIVE_PEAK: usize = 11;
    pub const IN_SCOPE: usize = 12;
    pub const COMPUTED: usize = 13;
    pub const REF_BUSY: usize = 14;
    pub const REF_RUNW: usize = 15;
    pub const REF_SHAPE: usize = 16;
    pub const OUTSIDE: usize = 17;
    pub const MIS_AB: usize = 18;
    pub const MIS_RW: usize = 19;
    pub const SPLIT_REFUSE: usize = 20;
    pub const SPLIT_RECENT: usize = 21;
    pub const SPLIT_NONE: usize = 22;
    pub const CHK_DROPPED: usize = 23;
    pub const MAIN_BY_HELPER: usize = 24;
    pub const MAIN_BY_OWN: usize = 25;
}

pub static FP: [AtomicU64; 28] = [const { AtomicU64::new(0) }; 28];

/// One more of counter `i` (`fp`).
#[inline]
pub fn note(i: usize) {
    FP[i].fetch_add(1, Ordering::Relaxed);
}

/// A copy `tune fwd_par` 2 would have made: its inputs, and the check recorded for the same
/// dispatch (`add_check`, 0: none).
struct ShadowEntry {
    base: u64,
    bytes: u64,
    from: Inputs,
    check: u64,
}

thread_local! {
    /// The entries this thread's chunk of a `tune fwd_par` 2 run would have made so far.
    static SHADOW: RefCell<Vec<ShadowEntry>> = const { RefCell::new(Vec::new()) };
    /// This thread records such a chunk (`written` ends the entries it would have made too).
    static SHADOW_ON: Cell<bool> = const { Cell::new(false) };
}

/// A chunk begins on this thread (every chunk of every run; `mode` is its run's `tune fwd_par`): what an earlier
/// chunk left (a view a missed path forgot) is dropped. Mode 1 begins the chunk's view, mode 2 its count.
pub fn chunk_begin(mode: u8) {
    hold_drop();
    if mode == 0 {
        return;
    }
    SHADOW.with(|s| s.borrow_mut().clear());
    SHADOW_ON.with(|c| c.set(mode == 2));
    note(fp::CHUNKS);
    if mode == 1 {
        // (The version starts past every version an earlier view of this thread had: the thread's copy of the
        // entries is keyed by it and `GEN`, and a chunk's hidden entries are its own.)
        let version = HELD_EPOCH.with(|e| e.get());
        HELD.with(|h| *h.borrow_mut() = Some(Held { entries: Vec::new(), hidden: Vec::new(), version, serve_own: false }));
        held_moved();
    }
}

/// The chunk does not commit (`why`: 0 cancelled, 1 failed, 2 dropped): its view and what it
/// would have made are forgotten, counted by path. The global table is not touched.
pub fn chunk_discard(why: usize) {
    let held = HELD.with(|h| h.borrow_mut().take()).map_or(0, |x| {
        held_moved();
        x.entries.len()
    });
    SHADOW_ON.with(|c| c.set(false));
    let shadow = SHADOW.with(|s| {
        let mut s = s.borrow_mut();
        let n = s.len();
        s.clear();
        n
    });
    FP[fp::DISC_CANCELLED + why].fetch_add((held + shadow) as u64, Ordering::Relaxed);
}

/// A chunk's view, taken off its thread at its turn (`publish_chunk`).
pub struct ChunkView(Held);

/// Takes the chunk's view off this thread.
pub fn chunk_take() -> Option<ChunkView> {
    HELD.with(|h| h.borrow_mut().take()).map(|x| {
        held_moved();
        ChunkView(x)
    })
}

/// The guest ranges a copy was computed from: its control block and source.
fn input_ranges(f: &Inputs) -> [(u64, u64); 2] {
    [(f.cb, 8), (f.src, (f.src_words.len() as u64).saturating_sub(1) * f.stride + 4)]
}

/// The chunk's turn (mode 1): each entry of its view is checked (`check` over its inputs: 0
/// fine, 1 an earlier part or CP write meets them, 2 a part not known: both refuse that entry
/// only); then, under one write lock, the global entries it hid go, the global entries that meet
/// the chunk's own GPU writes (`writes`) go, and the validated entries become global.
pub fn publish_chunk<'a>(view: Option<ChunkView>, writes: impl FnOnce() -> std::borrow::Cow<'a, super::ranges::Ranges>, check: impl Fn(&[(u64, u64)]) -> u8) {
    let t = std::time::Instant::now();
    let (entries, hidden) = view.map_or((Vec::new(), Vec::new()), |v| (v.0.entries, v.0.hidden));
    let mut ok = Vec::with_capacity(entries.len());
    for e in entries {
        match check(&input_ranges(&e.from)) {
            0 => ok.push(e),
            1 => note(fp::REF_INPUTS),
            _ => note(fp::REF_UNKNOWN),
        }
    }
    if !(ok.is_empty() && hidden.is_empty() && COUNT.load(Ordering::Acquire) == 0) {
        let w = writes();
        let meets = |e: &Entry| w.overlaps(e.base, 4 * e.words.len() as u64);
        // (Nothing to publish or hide: the global entries looked at under the read lock first.)
        if !ok.is_empty() || !hidden.is_empty() || ENTRIES.read().iter().any(meets) {
            let mut g = ENTRIES.write();
            g.retain(|e| !hidden.contains(&e.id));
            let (mut ended, mut main) = (0u64, 0u64);
            g.retain(|e| {
                let hit = meets(e);
                if hit {
                    ended += 1;
                    main += (&*e.queue == "gpu-gfx") as u64;
                }
                !hit
            });
            for e in ok {
                let end = e.base + 4 * e.words.len() as u64;
                g.retain(|x| !(x.base < end && e.base < x.base + 4 * x.words.len() as u64));
                if g.len() >= MAX_ENTRIES {
                    g.remove(0);
                }
                g.push(e);
                note(fp::PUBLISHED);
            }
            FP[fp::ENDED].fetch_add(ended, Ordering::Relaxed);
            FP[fp::MAIN_BY_HELPER].fetch_add(main, Ordering::Relaxed);
            FP[fp::LIVE_PEAK].fetch_max(g.len() as u64, Ordering::Relaxed);
            COUNT.store(g.len(), Ordering::Release);
            note_span(&g);
            GEN.fetch_add(1, Ordering::AcqRel);
        }
    }
    FP[fp::STEP_NS].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
}

/// Mode 2: a copy the chunk would have made (counted; `base`, `words`: its destination and
/// size; `check`: the id of the check recorded for the same dispatch, 0 none).
pub fn shadow_add(base: u64, words: usize, from: Inputs, check: u64) {
    note(fp::MADE);
    SHADOW.with(|s| {
        let mut s = s.borrow_mut();
        let bytes = 4 * words as u64;
        s.retain(|e| !(e.base < base + bytes && base < e.base + e.bytes));
        if s.len() >= MAX_ENTRIES {
            s.remove(0);
        }
        s.push(ShadowEntry { base, bytes, from, check });
    });
}

/// The check recorded for a copy `tune fwd_par` 2 would have refused (inputs written by an
/// earlier part, a CP write or GPU work in flight): its mismatch is told apart at completion.
pub fn check_refuse(id: u64) {
    if id != 0 && CHECK_COUNT.load(Ordering::Acquire) != 0 {
        if let Some(c) = CHECKS.lock().iter_mut().find(|c| c.id == id) {
            c.refuse = true;
        }
    }
}

/// Mode 2 at the chunk's turn: `publish_chunk`'s steps, counted and not done.
pub fn shadow_turn<'a>(writes: impl FnOnce() -> std::borrow::Cow<'a, super::ranges::Ranges>, check: impl Fn(&[(u64, u64)]) -> u8) {
    SHADOW_ON.with(|c| c.set(false));
    let v = SHADOW.with(|s| std::mem::take(&mut *s.borrow_mut()));
    if v.is_empty() && COUNT.load(Ordering::Acquire) == 0 {
        return;
    }
    let t = std::time::Instant::now();
    let mut ok = 0u64;
    for e in &v {
        match check(&input_ranges(&e.from)) {
            0 => ok += 1,
            r => {
                note(if r == 1 { fp::REF_INPUTS } else { fp::REF_UNKNOWN });
                check_refuse(e.check);
            }
        }
    }
    let w = writes();
    let g = ENTRIES.read();
    let (mut ended, mut main) = (0u64, 0u64);
    for e in g.iter().filter(|e| w.overlaps(e.base, 4 * e.words.len() as u64)) {
        ended += 1;
        main += (&*e.queue == "gpu-gfx") as u64;
    }
    FP[fp::LIVE_PEAK].fetch_max((g.len() as u64 - ended) + ok, Ordering::Relaxed);
    drop(g);
    FP[fp::PUBLISHED].fetch_add(ok, Ordering::Relaxed);
    FP[fp::ENDED].fetch_add(ended, Ordering::Relaxed);
    FP[fp::MAIN_BY_HELPER].fetch_add(main, Ordering::Relaxed);
    FP[fp::STEP_NS].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
}

/// Whether another recorder's copy over the check's destination was recorded in the check's flip.
fn recent_other_copy(c: &Check) -> bool {
    let end = c.base + 4 * c.words.len() as u64;
    RECENT_COPIES.lock().iter().any(|r| r.3 == c.flip && r.1 < end && c.base < r.1 + r.2 && r.0 != c.queue)
}

/// The two status lines of `tune fwd_par` (always printed; `live peak` since the last print). The
/// counters of the readers of a would-publish entry and of the waits on its batch are not kept
/// (mode 2 would need a table shared by the run's chunks): their slots print 0.
fn fwd_par_lines() -> String {
    let f = |i: usize| FP[i].load(Ordering::Relaxed);
    let peak = FP[fp::LIVE_PEAK].swap(0, Ordering::Relaxed);
    let discarded = f(fp::DISC_CANCELLED) + f(fp::DISC_FAILED) + f(fp::DISC_DROPPED);
    format!(
        "    fwd_par: mode {} runs {} chunks {} made {} published {} refused {} (inputs {} unknown {}) discarded {} (cancelled {} failed {} dropped {}) ended at publish {} step {:.3} ms live peak {}\n\
         \x20   fwd_par counts: in scope {} computed {} refused at record {} (busy {} run_writes {} shape {}) outside scope {} | readers before turn {} (stopped {} dropped {}) after turn {} | outside waits {} ({:.2} ms) | mismatch committed {} (as before {} rewritten {}) dropped {} (as before {} rewritten {}) | split refuse {} recent {} none {} | checks dropped with chunk {} compared {} | main ended by helper {} by own copy {}\n",
        super::tune::fwd_par(),
        f(fp::RUNS),
        f(fp::CHUNKS),
        f(fp::MADE),
        f(fp::PUBLISHED),
        f(fp::REF_INPUTS) + f(fp::REF_UNKNOWN),
        f(fp::REF_INPUTS),
        f(fp::REF_UNKNOWN),
        discarded,
        f(fp::DISC_CANCELLED),
        f(fp::DISC_FAILED),
        f(fp::DISC_DROPPED),
        f(fp::ENDED),
        f(fp::STEP_NS) as f64 / 1e6,
        peak,
        f(fp::IN_SCOPE),
        f(fp::COMPUTED),
        f(fp::REF_BUSY) + f(fp::REF_RUNW) + f(fp::REF_SHAPE),
        f(fp::REF_BUSY),
        f(fp::REF_RUNW),
        f(fp::REF_SHAPE),
        f(fp::OUTSIDE),
        0,
        0,
        0,
        0,
        0,
        0.0,
        f(fp::MIS_AB) + f(fp::MIS_RW),
        f(fp::MIS_AB),
        f(fp::MIS_RW),
        0,
        0,
        0,
        f(fp::SPLIT_REFUSE),
        f(fp::SPLIT_RECENT),
        f(fp::SPLIT_NONE),
        f(fp::CHK_DROPPED),
        0,
        f(fp::MAIN_BY_HELPER),
        f(fp::MAIN_BY_OWN)
    )
}

/// The calling thread records for the graphics queue (its command processor
/// or one of its parallel workers): its reads may take forwarded words.
pub fn enable_here() {
    HERE.with(|h| h.set(1));
}

/// A thread that records commands ahead of its queue's in-order command processor (C2S.p3a.34a, 34c):
/// what it reads of guest memory is not the draw's place in stream order, and its work may be dropped
/// and recorded again.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RecordsAhead {
    /// A parallel worker of a graphics or compute queue (`par::Pool::worker`).
    Par,
    /// A core2 recorder (`core2::recorder::thread_main`).
    Core2,
}

thread_local! {
    /// Set once, as the thread starts (`mark_records_ahead`); None on the in-order command processors.
    static RECORDS_AHEAD: Cell<Option<RecordsAhead>> = const { Cell::new(None) };
}

/// The calling thread records ahead of its queue's command processor (set once, as it starts).
pub fn mark_records_ahead(kind: RecordsAhead) {
    RECORDS_AHEAD.with(|r| r.set(Some(kind)));
}

/// What `mark_records_ahead` set on the calling thread.
#[inline]
pub(in crate::gpu) fn records_ahead_here() -> Option<RecordsAhead> {
    RECORDS_AHEAD.with(Cell::get)
}

/// The calling thread records for a compute queue (its command processor or
/// one of its parallel workers): its stage reads may take forwarded words
/// under `uncovered_foreign`'s conditions (`tune forward_compute`).
pub fn enable_foreign() {
    HERE.with(|h| h.set(2));
}

/// Whether this thread records for a compute queue.
#[inline]
pub fn foreign_here() -> bool {
    HERE.with(|h| h.get()) == 2
}

/// A compute thread's stage begins: the switch is read once for it.
pub fn stage_begin() {
    if foreign_here() {
        // (`tune title_waits` 2 and 3, not 4: the class is taken whatever `forward_compute` says.)
        LATCH.with(|l| l.set(super::tune::forward_compute_on() || matches!(super::tune::title_waits(), 2 | 3)));
        SUSPEND.with(|s| s.set(false));
        COVER.with(|c| c.set(false));
    }
}

/// The stage ends (`StageGuard`): reads on this thread take memory again.
pub fn stage_end() {
    if foreign_here() {
        LATCH.with(|l| l.set(false));
        SUSPEND.with(|s| s.set(false));
        COVER.with(|c| c.set(false));
    }
}

/// `stage_begin` now and `stage_end` when it drops (every way out of a
/// dispatch).
pub struct StageGuard;

impl StageGuard {
    pub fn begin() -> StageGuard {
        stage_begin();
        StageGuard
    }
}

impl Drop for StageGuard {
    fn drop(&mut self) {
        stage_end();
    }
}

/// The stage in progress takes no more forwarded words (memory as today).
pub fn suspend_stage() {
    if foreign_here() {
        SUSPEND.with(|s| s.set(true));
    }
}

/// Whether the stage's reads were covered by forwarded copies (taken: the
/// answer is given once).
pub fn took_cover() -> bool {
    COVER.with(|c| c.replace(false))
}

/// `took_cover` without taking it (traces).
pub fn peek_cover() -> bool {
    COVER.with(|c| c.get())
}

/// Whether reads on this thread may take forwarded words now (cheap).
#[inline]
pub fn active() -> bool {
    (VIEW_ON.with(|v| v.get()) || COUNT.load(Ordering::Acquire) != 0 || HELD.with(|h| h.borrow().as_ref().is_some_and(|x| x.serve_own && !x.entries.is_empty()))) && match HERE.with(|h| h.get()) {
        1 => true,
        2 => LATCH.with(|l| l.get()) && !SUSPEND.with(|s| s.get()),
        _ => false,
    }
}

type LocalEntry = (u64, u64, Arc<[u32]>, Arc<[u32]>, Arc<[Arc<[u32]>]>);

/// Earlier copies' words an entry keeps (`Entry::earlier`).
const EARLIER_MAX: usize = 8;

/// Entries a write ended (`written`): destination, words, and their words
/// with their own earlier ones, for the next copy into that destination
/// (`add`).
static RECENT: Mutex<Vec<(u64, usize, Arc<[Arc<[u32]>]>)>> = Mutex::new(Vec::new());
const RECENT_MAX: usize = 16;

/// Whether guest memory's word `mem` at word `k` of an entry is one it can
/// hold before the entry's copy runs: the old word or an earlier copy's.
#[inline]
fn before_copy(old: &[u32], earlier: &[Arc<[u32]>], k: usize, mem: u32) -> bool {
    old.get(k) == Some(&mem) || earlier.iter().any(|e| e.get(k) == Some(&mem))
}

/// This thread's copy of the entries with the span they lie in (a read
/// outside it overlaps none: the entries are destinations within the
/// per-view block).
fn with_local_span<R>(f: impl FnOnce(&[LocalEntry], (u64, u64)) -> R) -> R {
    // A held view's own generation is mixed in (its entries and hidden ones).
    let held_gen = HELD.with(|h| h.borrow().as_ref().map_or(0, |x| x.version.wrapping_add(1) << 40));
    let generation = GEN.load(Ordering::Acquire) ^ held_gen;
    LOCAL.with(|l| {
        let mut l = l.borrow_mut();
        if l.0 != generation {
            let g = ENTRIES.read();
            l.1 = HELD.with(|h| match h.borrow().as_ref() {
                None => g.iter().map(|e| (e.base, 4 * e.words.len() as u64, e.words.clone(), e.old.clone(), e.earlier.clone())).collect(),
                Some(x) => x
                    .entries
                    .iter()
                    .filter(|_| x.serve_own)
                    .chain(g.iter().filter(|e| !x.hidden.contains(&e.id) && !x.entries.iter().any(|p| p.base < e.base + 4 * e.words.len() as u64 && e.base < p.base + 4 * p.words.len() as u64)))
                    .map(|e| (e.base, 4 * e.words.len() as u64, e.words.clone(), e.old.clone(), e.earlier.clone()))
                    .collect(),
            });
            l.2 = l.1.iter().fold((u64::MAX, 0), |(lo, hi), e| (lo.min(e.0), hi.max(e.0 + e.1)));
            l.0 = generation;
        }
        f(&l.1, l.2)
    })
}

/// The entries' generation (every change of `ENTRIES` counts): a stage prepared and synced
/// at one value and prepared again at another saw entries end or begin in between.
#[inline]
pub fn generation() -> u64 {
    GEN.load(Ordering::Acquire)
}

/// `tune read_lean`: this thread's view of the entries as a reader holds it: the generation
/// (`generation`) and the span [lo, hi) the entries lie in. A read outside it with the generation
/// and `view_epoch` (this thread's held view) unchanged overlaps no entry, so `overlay` and `word_or` would leave it as read. Forwarding
/// inactive here: the whole address space (nothing is skipped).
/// The entries' own ranges: (generation, lo, hi, count, first 8 ranges [start, end)).
/// A count above 8 means the ranges are not all listed (only the span then bounds the entries).
pub fn view_ranges() -> (u64, u64, u64, usize, [(u64, u64); 8]) {
    let g = generation();
    if !active() {
        return (g, 0, u64::MAX, 9, [(0, 0); 8]);
    }
    // (A recorder with the version view: only the view's span; more than 8 ranges.)
    if VIEW_ON.with(|v| v.get()) {
        let (lo, hi) = VIEW.with(|c| c.borrow().as_ref().map_or((0, u64::MAX), |x| (x.lo, x.hi)));
        return (g, lo, hi, 9, [(0, 0); 8]);
    }
    // (A change between the two reads makes the next check see another generation.)
    with_local_span(|v, (lo, hi)| {
        let mut r = [(0u64, 0u64); 8];
        for (i, e) in v.iter().take(8).enumerate() {
            r[i] = (e.0, e.0 + e.1);
        }
        (g, lo, hi, v.len(), r)
    })
}

/// The entry at `base` is stale: a reader found a destination word that is
/// neither the old nor the copied one (the title's CPU rewrote it).
fn drop_stale(base: u64) {
    let in_held = HELD.with(|h| {
        let mut h = h.borrow_mut();
        // (A chunk's view under `tune fwd_par` serves none of its own entries: a stale word is a global entry's.)
        let Some(x) = h.as_mut().filter(|x| x.serve_own) else { return false };
        let before = x.entries.len();
        x.entries.retain(|e| e.base != base);
        if x.entries.len() != before {
            x.version += 1;
            held_moved();
            true
        } else {
            false
        }
    });
    if in_held {
        STATS[8].fetch_add(1, Ordering::Relaxed);
        return;
    }
    let mut g = ENTRIES.write();
    let before = g.len();
    if trace_on(base, 4) {
        trace_life(format_args!("entry at {base:#x} dropped as stale (a word neither old nor copied)"));
    }
    g.retain(|e| e.base != base);
    if g.len() != before {
        STATS[8].fetch_add(1, Ordering::Relaxed);
        COUNT.store(g.len(), Ordering::Release);
        note_span(&g);
        GEN.fetch_add(1, Ordering::AcqRel);
    }
}

/// The word a reader takes at `addr` (4-byte aligned) given `mem`, what
/// guest memory holds there: the copied word while memory still holds the
/// destination's old word (the copy has not run) or that word itself.
#[inline]
pub fn word_or(addr: u64, mem: u32) -> u32 {
    if VIEW_ON.with(|v| v.get()) {
        return view_word(addr, mem);
    }
    if !active() {
        return mem;
    }
    // (A compute thread has no held view: reads outside the entries' span need not
    // make its copy of them, made again after every change.)
    if foreign_here() && (addr < SPAN[0].load(Ordering::Acquire) || SPAN[1].load(Ordering::Acquire) <= addr) {
        return mem;
    }
    let hit = with_local_span(|v, (lo, hi)| {
        if addr < lo || hi <= addr {
            return None;
        }
        v.iter().find(|e| e.0 <= addr && addr < e.0 + e.1).map(|e| {
            let k = ((addr - e.0) / 4) as usize;
            (e.0, e.2[k], before_copy(&e.3, &e.4, k, mem))
        })
    });
    match hit {
        Some((_, w, known)) if mem == w || known => {
            STATS[3].fetch_add(1, Ordering::Relaxed);
            w
        }
        Some((base, ..)) => {
            drop_stale(base);
            mem
        }
        None => mem,
    }
}

/// Replaces the words of `out` (read at `addr` from guest memory) that
/// entries cover, entry by entry: all of an entry's words in range, or none
/// when one of them shows the title rewrote the destination (the entry ends).
pub fn overlay(addr: u64, out: &mut [u32]) {
    if VIEW_ON.with(|v| v.get()) {
        view_overlay(addr, out);
        return;
    }
    if !active() {
        return;
    }
    let end = addr + 4 * out.len() as u64;
    if foreign_here() && (end <= SPAN[0].load(Ordering::Acquire) || SPAN[1].load(Ordering::Acquire) <= addr) {
        return;
    }
    let mut stale = Vec::new();
    let n = with_local_span(|v, (lo, hi)| {
        if end <= lo || hi <= addr {
            return 0;
        }
        let mut n = 0u64;
        for (base, bytes, words, old, earlier) in v {
            let (lo, hi) = (addr.max(*base), end.min(base + bytes));
            if lo >= hi {
                continue;
            }
            let ok = (lo..hi).step_by(4).all(|a| {
                let (i, k) = (((a - addr) / 4) as usize, ((a - base) / 4) as usize);
                out[i] == words[k] || before_copy(old, earlier, k, out[i])
            });
            if !ok {
                stale.push(*base);
                continue;
            }
            for a in (lo..hi).step_by(4) {
                out[((a - addr) / 4) as usize] = words[((a - base) / 4) as usize];
                n += 1;
            }
        }
        n
    });
    for base in stale {
        drop_stale(base);
    }
    if n > 0 {
        STATS[3].fetch_add(n, Ordering::Relaxed);
    }
}

// Read the same cover and before/after words used by uncovered and overlay,
// but from the old core's already prepared local view. This diagnostic never
// refreshes LOCAL or ends an entry. Both actions can allocate or take a lock.
pub(in crate::gpu) enum PacketWord { Covered(u32), Uncovered, Unknown }

pub(in crate::gpu) fn packet_word(address: u64, guest: u32) -> PacketWord {
    packet_word_cause(address, guest).0
}

/// Why `packet_word` answered `Unknown` once the thread conditions (here, view, held) let it look at
/// its local copy: named by the branch that refuses, in the same call that refuses.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::gpu) enum LocalCause {
    /// The thread's cached copy is behind `GEN`.
    Stale,
    /// The cell holding the copy is borrowed.
    Borrowed,
    /// The address lies in an entry, but the guest word is neither the copied word nor an old or earlier one.
    Disagrees,
    /// `GEN` moved during the call.
    GenMoved,
}

impl LocalCause {
    /// The witness's reason name for it.
    pub(in crate::gpu) const fn reason(self) -> &'static str {
        match self {
            LocalCause::Stale => "overlay_local_stale",
            LocalCause::Borrowed => "overlay_local_borrowed",
            LocalCause::Disagrees => "overlay_local_disagrees",
            LocalCause::GenMoved => "overlay_local_gen_moved",
        }
    }
}

/// `packet_word`, with the cause of an `Unknown` that comes from the local copy (None for every other
/// answer, and for the thread conditions, which `packet_state` names).
pub(in crate::gpu) fn packet_word_cause(address: u64, guest: u32) -> (PacketWord, Option<LocalCause>) {
    packet_word_inner(address, guest, false, || {})
}

/// What the entries say about the word at `address` whose guest value is `guest`: the first entry that
/// holds it covers it (its copied word, when the guest word is that or one it can hold before the copy
/// runs), else `Unknown`; none holds it: `Uncovered`. Entries are (base, bytes, words, old, earlier).
fn cover_of<'a>(
    entries: impl Iterator<Item = (u64, u64, &'a [u32], &'a [u32], &'a [Arc<[u32]>])>, address: u64, guest: u32,
) -> (PacketWord, Option<LocalCause>) {
    for (base, bytes, words, before, earlier) in entries {
        if base <= address && address < base + bytes {
            let index = ((address - base) / 4) as usize;
            return if guest == words[index] || before_copy(before, earlier, index, guest) {
                (PacketWord::Covered(words[index]), None)
            } else { (PacketWord::Unknown, Some(LocalCause::Disagrees)) };
        }
    }
    (PacketWord::Uncovered, None)
}

/// `packet_word` for the native guest path. A thread copy that is current answers as `packet_word`
/// does. One that is behind `GEN` is not refused: the entries are read under `try_read` with `GEN`
/// equal before the read, under it and after, and the answer is the one a refreshed copy gives (with no
/// view and nothing held, the copy is the entries in order). It refreshes nothing, counts nothing and
/// ends no entry; `try_read` failing, a generation that moved, a borrowed cell and a thread condition
/// all refuse (`Unknown`).
pub(in crate::gpu) fn packet_word_current(address: u64, guest: u32) -> PacketWord {
    packet_word_current_cause(address, guest).0
}

/// `packet_word_current`, with the cause of an `Unknown` (as `packet_word_cause`).
pub(in crate::gpu) fn packet_word_current_cause(address: u64, guest: u32) -> (PacketWord, Option<LocalCause>) {
    packet_word_inner(address, guest, true, || {})
}

/// The one body of the four above. `current`: read the entries when the thread copy is behind.
/// `between` runs after the answer was made and before the generation is read again (tests move it there).
#[inline]
fn packet_word_inner(address: u64, guest: u32, current: bool, between: impl FnOnce()) -> (PacketWord, Option<LocalCause>) {
    if HERE.with(|here| here.get()) != 1 || VIEW_ON.with(|view| view.get())
        || HELD.with(|held| held.borrow().is_some())
    { return (PacketWord::Unknown, None); }
    if COUNT.load(Ordering::Acquire) == 0 { return (PacketWord::Uncovered, None); }
    let snapshot = GEN.load(Ordering::Acquire);
    let local = LOCAL.with(|local| {
        let Ok(local) = local.try_borrow() else { return Some((PacketWord::Unknown, Some(LocalCause::Borrowed))); };
        if local.0 != snapshot {
            return if current { None } else { Some((PacketWord::Unknown, Some(LocalCause::Stale))) };
        }
        Some(cover_of(local.1.iter().map(|(base, bytes, words, before, earlier)| (*base, *bytes, &words[..], &before[..], &earlier[..])), address, guest))
    });
    let result = match local {
        Some(result) => result,
        None => match ENTRIES.try_read() {
            None => (PacketWord::Unknown, Some(LocalCause::Stale)),
            // The writers bump `GEN` inside the write lock: with the read lock held and `GEN` still the
            // snapshot, the entries are the ones the snapshot stands for.
            Some(_) if GEN.load(Ordering::Acquire) != snapshot => (PacketWord::Unknown, Some(LocalCause::GenMoved)),
            Some(entries) => cover_of(entries.iter().map(|e| (e.base, 4 * e.words.len() as u64, &e.words[..], &e.old[..], &e.earlier[..])), address, guest),
        },
    };
    between();
    if GEN.load(Ordering::Acquire) == snapshot || result.1.is_some() { result } else { (PacketWord::Unknown, Some(LocalCause::GenMoved)) }
}

/// Which of `packet_word`'s thread conditions makes it answer `Unknown`, for a measuring tool. It
/// reads the same thread state `packet_word` reads and changes none of it: no refresh, no count, no
/// entry ended, and no panic on a borrowed cell.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::gpu) enum PacketState { Here, View, Held }

/// None: no thread condition refuses (an `Unknown` then comes from the local copy: a stale
/// generation, a cover that disagrees with the guest word, or a cell borrowed).
pub(in crate::gpu) fn packet_state() -> Option<PacketState> {
    if HERE.with(|here| here.get()) != 1 { return Some(PacketState::Here); }
    if VIEW_ON.with(|view| view.get()) { return Some(PacketState::View); }
    if HELD.with(|held| held.try_borrow().map_or(true, |held| held.is_some())) { return Some(PacketState::Held); }
    None
}

/// `reads` without the parts entries cover (the reader took the forwarded
/// words there, so GPU work writing them need not complete first). None:
/// nothing covered (use `reads` as they are).
pub fn uncovered(reads: &[(u64, u64)]) -> Option<Vec<(u64, u64)>> {
    if VIEW_ON.with(|v| v.get()) {
        return view_uncovered(reads);
    }
    // (Compute threads use `uncovered_foreign`, which checks the writers.)
    if !active() || HERE.with(|h| h.get()) != 1 {
        return None;
    }
    // Reads outside every entry need not make this thread's copy. (A span
    // read while it changes can only miss a cover: the reads are then
    // waited for as without forwarding.)
    let (lo, hi) = (SPAN[0].load(Ordering::Acquire), SPAN[1].load(Ordering::Acquire));
    let held = HELD.with(|h| h.borrow().as_ref().is_some_and(|x| x.serve_own && x.entries.iter().any(|e| reads.iter().any(|&(a, n)| e.base < a + n && a < e.base + 4 * e.words.len() as u64))));
    if !held && !reads.iter().any(|&(a, n)| a < hi && lo < a + n) {
        return None;
    }
    with_local_span(|v, (lo, hi)| {
        if !reads.iter().any(|&(a, n)| a < hi && lo < a + n && v.iter().any(|e| e.0 < a + n && a < e.0 + e.1)) {
            return None;
        }
        let mut out = Vec::with_capacity(reads.len());
        let mut covered = 0u64;
        // The entries over one read, clipped to it (one buffer for all: this
        // allocated a vector per read and entry, ~1.6% of the graphics
        // command processor's time at the vista, 2026-10-28).
        let mut over: Vec<(u64, u64)> = Vec::new();
        for &(a, n) in reads {
            let end = a + n;
            over.clear();
            over.extend(v.iter().filter(|e| e.0 < end && a < e.0 + e.1).map(|e| (e.0.max(a), (e.0 + e.1).min(end))));
            if over.is_empty() {
                out.push((a, n));
                continue;
            }
            // Pieces of [a, end) outside every entry, in order.
            over.sort_unstable();
            let (mut at, before) = (a, out.len());
            for &(s, e) in &over {
                if s > at {
                    out.push((at, s - at));
                }
                at = at.max(e);
            }
            if at < end {
                out.push((at, end - at));
            }
            if out.len() == before {
                covered += 1;
            }
        }
        STATS[4].fetch_add(covered, Ordering::Relaxed);
        Some(out)
    })
}

/// What `uncovered_foreign` found.
#[derive(Debug, PartialEq)]
pub enum Cover {
    /// No entry meets the reads (or not a stage's, or not active here).
    None,
    /// The reads without the parts forwarded copies cover.
    Left(Vec<(u64, u64)>),
    /// An entry meets them that cannot stand in for the wait: the reads are
    /// waited for from memory, and the stage is prepared again.
    Refused,
}

/// Compute-queue threads' counterpart of `uncovered`, for a stage's reads
/// only (`tune forward_compute`): the pieces entries cover are left out of
/// the wait when `ok(batch, start, bytes)` proves the entry's batch the latest
/// writer of the piece (a wait would end with the same words in memory). An
/// entry not submitted (batch 0) or refused by `ok` refuses the whole read
/// set. `ok` runs with no lock of ours held (it takes the write logs').
/// Counted in `FOREIGN`.
pub fn uncovered_foreign(reads: &[(u64, u64)], stage: bool, ok: impl Fn(u64, u64, u64) -> bool) -> Cover {
    if !stage || !active() || HERE.with(|h| h.get()) != 2 {
        return Cover::None;
    }
    let (lo, hi) = (SPAN[0].load(Ordering::Acquire), SPAN[1].load(Ordering::Acquire));
    if !reads.iter().any(|&(a, n)| a < hi && lo < a + n) {
        return Cover::None;
    }
    // (base, batch, clipped start, clipped end) of every overlap.
    let mut over: Vec<(u64, u64, u64, u64)> = Vec::new();
    {
        let g = ENTRIES.read();
        for &(a, n) in reads {
            let end = a + n;
            for e in g.iter().filter(|e| e.base < end && a < e.base + 4 * e.words.len() as u64) {
                over.push((e.base, e.seq, e.base.max(a), (e.base + 4 * e.words.len() as u64).min(end)));
            }
        }
    }
    if over.is_empty() {
        return Cover::None;
    }
    if over.iter().any(|&(_, seq, s, e)| seq == 0 || !ok(seq, s, e - s)) {
        FOREIGN[2].fetch_add(1, Ordering::Relaxed);
        return Cover::Refused;
    }
    let mut out = Vec::with_capacity(reads.len());
    let mut pieces = 0u64;
    for &(a, n) in reads {
        let end = a + n;
        let mut mine: Vec<(u64, u64)> = over.iter().filter(|o| o.2 < end && a < o.3).map(|o| (o.2.max(a), o.3.min(end))).collect();
        if mine.is_empty() {
            out.push((a, n));
            continue;
        }
        mine.sort_unstable();
        let mut at = a;
        for &(s, e) in &mine {
            if s > at {
                out.push((at, s - at));
            }
            at = at.max(e);
        }
        if at < end {
            out.push((at, end - at));
        }
        pieces += mine.len() as u64;
    }
    FOREIGN[0].fetch_add(1, Ordering::Relaxed);
    FOREIGN[1].fetch_add(pieces, Ordering::Relaxed);
    COVER.with(|c| c.set(true));
    Cover::Left(out)
}

/// Compute-queue stage reads: [syncs covered by forwarded copies, pieces
/// covered, syncs refused (a later writer, an unsubmitted copy or a CP write),
/// stages prepared again after a covered sync (their words had moved), words
/// sets that differed after the wait].
pub static FOREIGN: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// A covered stage was prepared again after the wait: `fwd` its words as
/// forwarded, `now` as prepared from memory; `moved`: the entry had changed
/// between the preparation and the check (else check mode).
pub fn note_compare(fwd: &[u32], now: &[u32], moved: bool, program: u64) {
    if moved {
        FOREIGN[3].fetch_add(1, Ordering::Relaxed);
    }
    if fwd != now {
        FOREIGN[4].fetch_add(1, Ordering::Relaxed);
        static LOGGED: AtomicU64 = AtomicU64::new(0);
        if LOGGED.fetch_add(1, Ordering::Relaxed) < 20 {
            let at = fwd.iter().zip(now.iter()).position(|(a, b)| a != b);
            crate::warn!("gpu: forwarded words of a compute stage (cs {program:#x}) differ from memory after the wait ({} against {} words, first differing word {at:?}, {})", fwd.len(), now.len(), if moved { "the entry moved before the check" } else { "check mode" });
        }
    }
}

/// GPU work or a CP write recorded later in the stream writes [a, a + n):
/// entries it overlaps end.
#[track_caller]
pub fn written(a: u64, n: u64) {
    if HOOK.with(|h| h.get()) {
        hook_written(a, n);
    }
    if n != 0 && CHECK_COUNT.load(Ordering::Acquire) != 0 && (n > 1024 << 16 || check_pages(a, n).any(|slot| slot.load(Ordering::Acquire) != 0)) {
        let mut g = CHECKS.lock();
        let before = g.len();
        g.retain(|c| {
            let keep = !(c.base < a + n && a < c.base + 4 * c.words.len() as u64);
            if !keep {
                if c.helper {
                    HELPER_CHECKS[4].fetch_add(1, Ordering::Relaxed);
                }
                check_untrack(c);
            }
            keep
        });
        CHECK_STATS[5].fetch_add((before - g.len()) as u64, Ordering::Relaxed);
        CHECK_COUNT.store(g.len(), Ordering::Release);
    }
    if n == 0 {
        return;
    }
    // (`tune fwd_par` 2: the chunk's entries that would exist end as its own write ends them.)
    let rec = SHADOW_ON.with(|c| c.get());
    if rec {
        SHADOW.with(|s| s.borrow_mut().retain(|e| !(e.base < a + n && a < e.base + e.bytes)));
    }
    // A held view: its own entries end; global ones are hidden from it.
    let handled = HELD.with(|h| {
        let mut h = h.borrow_mut();
        let Some(x) = h.as_mut() else { return false };
        let hit = |b: u64, len: usize| b < a + n && a < b + 4 * len as u64;
        let before = x.entries.len();
        x.entries.retain(|e| !hit(e.base, e.words.len()));
        let mut changed = x.entries.len() != before;
        if COUNT.load(Ordering::Acquire) != 0 {
            for e in ENTRIES.read().iter().filter(|e| hit(e.base, e.words.len())) {
                if !x.hidden.contains(&e.id) {
                    x.hidden.push(e.id);
                    changed = true;
                }
            }
        }
        if changed {
            x.version += 1;
            held_moved();
            STATS[1].fetch_add(1, Ordering::Relaxed);
        }
        true
    });
    if handled || COUNT.load(Ordering::Acquire) == 0 {
        return;
    }
    // (Most writes end no entry: looked for under the read lock first. Every written range of
    // every recording thread took the write lock and walked the entries, ~2% of the graphics
    // workers' busy samples at Castlewall, 2026-11-16 night; an entry added meanwhile is one
    // the write lock would have seen only by the same race.)
    if super::tune::lane() && !ENTRIES.read().iter().any(|e| e.base < a + n && a < e.base + 4 * e.words.len() as u64) {
        return;
    }
    let mut g = ENTRIES.write();
    let before = g.len();
    if trace_on(a, n) {
        for e in g.iter().filter(|e| e.base < a + n && a < e.base + 4 * e.words.len() as u64) {
            trace_end(e.base, 4 * e.words.len() as u64, e.seq, a, n);
        }
    }
    if super::tune::forward_earlier() {
        // The next copy into the same destination takes them as words memory
        // may hold before it runs (usually this write is that copy's own).
        let mut r = RECENT.lock();
        for e in g.iter().filter(|e| e.base < a + n && a < e.base + 4 * e.words.len() as u64) {
            r.retain(|x| x.0 != e.base);
            let mut v: Vec<Arc<[u32]>> = e.earlier.iter().cloned().collect();
            v.push(e.words.clone());
            if v.len() > EARLIER_MAX {
                v.drain(..v.len() - EARLIER_MAX);
            }
            r.push((e.base, e.words.len(), v.into()));
            if r.len() > RECENT_MAX {
                r.remove(0);
            }
        }
    }
    if rec {
        let main = g.iter().filter(|e| e.base < a + n && a < e.base + 4 * e.words.len() as u64 && &*e.queue == "gpu-gfx").count();
        FP[fp::MAIN_BY_HELPER].fetch_add(main as u64, Ordering::Relaxed);
    }
    g.retain(|e| !(e.base < a + n && a < e.base + 4 * e.words.len() as u64));
    let ended = before - g.len();
    if ended > 0 {
        STATS[1].fetch_add(ended as u64, Ordering::Relaxed);
        COUNT.store(g.len(), Ordering::Release);
        note_span(&g);
        GEN.fetch_add(1, Ordering::AcqRel);
    }
}

/// `DS_TRACE_FORWARD` (a destination range) from `DS_TRACE_NOTE_FROM` (a
/// flip) on: whether a write over [a, a+n) is traced.
fn trace_on(a: u64, n: u64) -> bool {
    static AT: std::sync::OnceLock<(u64, u64, u64)> = std::sync::OnceLock::new();
    let (lo, hi, from) = *AT.get_or_init(|| {
        let v = std::env::var("DS_TRACE_FORWARD").unwrap_or_default();
        let num = |x: &str| u64::from_str_radix(x.trim().trim_start_matches("0x"), 16).ok();
        let (lo, hi) = match v.split_once('-') {
            Some((x, y)) => (num(x).unwrap_or(0), num(y).unwrap_or(0)),
            None => num(&v).map_or((0, 0), |x| (x, x + 1)),
        };
        let from = std::env::var("DS_TRACE_NOTE_FROM").ok();
        (lo, hi, if from.as_deref() == Some("sync") { u64::MAX } else { from.and_then(|v| v.parse().ok()).unwrap_or(0) })
    });
    // `DS_TRACE_NOTE_FROM=sync`: while `tune trace_sync` traces waits.
    let now = if from == u64::MAX { super::tune::get_trace_sync() } else { super::FRAMES.load(Ordering::Relaxed) >= from };
    lo != 0 && a < hi && lo < a.saturating_add(n) && now
}

/// An entry a later write ended (`trace_on`), with the caller of `written`
/// (who wrote).
#[track_caller]
fn trace_end(base: u64, bytes: u64, seq: u64, a: u64, n: u64) {
    let l = std::panic::Location::caller();
    trace_life(format_args!("entry {base:#x}+{bytes:#x} (batch {seq}) ended by a write of {a:#x}+{n:#x} (at {}:{})", l.file(), l.line()));
}

/// The first 300 traced entry events (`trace_on`), with the thread and flip.
fn trace_life(what: std::fmt::Arguments) {
    static N: AtomicU64 = AtomicU64::new(0);
    if N.fetch_add(1, Ordering::Relaxed) < 300 {
        crate::info!("forward: {what} (flip {})", super::FRAMES.load(Ordering::Relaxed));
    }
}

thread_local! {
    /// Core2: the entries this thread's copies add, while the committer logs them (`log_begin`).
    static LOG: RefCell<Option<Vec<(u64, Vec<u32>)>>> = const { RefCell::new(None) };
}

/// Starts logging the entries this thread adds (destination, words).
pub fn log_begin() {
    LOG.with(|l| *l.borrow_mut() = Some(Vec::new()));
}

/// Stops logging: the entries added since `log_begin`.
pub fn log_take() -> Vec<(u64, Vec<u32>)> {
    LOG.with(|l| l.borrow_mut().take()).unwrap_or_default()
}

/// The copy kernel's roles, if the program is it (cached by code hash).
/// `p` is the copy kernel (profiling: its dispatch steps apart).
pub fn is_copy_kernel(p: &Prepared) -> bool {
    roles(p).is_some()
}

fn roles(p: &Prepared) -> Option<Roles> {
    let insts = &p.found.insts;
    let key = p.code_hash;
    let known = PROGRAMS.lock().get_or_insert_with(HashMap::new).get(&key).copied();
    if let Some(r) = known {
        return r;
    }
    let r = recognize(insts, &p.found.tr.plan);
    if r.is_some() {
        COPY_HASH.store(key, Ordering::Release);
        crate::info!("gpu: cs {:#x} (code hash {key:#018x}) is a guarded modulo copy: its results are forwarded to later reads (`tune forward_copies`)", p.addr);
    }
    PROGRAMS.lock().get_or_insert_with(HashMap::new).insert(key, r);
    r
}

/// `if (i < cb[0]) dst[i] = src[i % cb[1]]`, as the title's compiler emits
/// it for 64-lane groups (the unsigned remainder through a reciprocal),
/// with nothing else touching memory.
fn recognize(insts: &[rdna::Inst], plan: &rdna::analysis::Plan) -> Option<Roles> {
    const SEQUENCE: [&str; 26] = [
        "v_lshl_add_u32",
        "s_buffer_load_dword",
        "v_cmpx_gt_u32",
        "s_cbranch_execz",
        "s_buffer_load_dword",
        "v_cvt_f32_u32",
        "s_sub_i32",
        "v_rcp_iflag_f32",
        "v_mul_f32",
        "v_cvt_u32_f32",
        "v_readfirstlane_b32",
        "s_mul_i32",
        "s_mul_hi_u32",
        "v_add_u32",
        "v_mul_hi_u32",
        "v_mul_lo_u32",
        "v_sub_u32",
        "v_cmp_le_u32",
        "v_subrev_u32",
        "v_cndmask_b32",
        "v_cmp_le_u32",
        "v_subrev_u32",
        "v_cndmask_b32",
        "buffer_load_format_x",
        "buffer_store_format_x",
        "s_endpgm",
    ];
    let body: Vec<&rdna::Inst> = insts.iter().filter(|i| !matches!(i.name(), Some("s_inst_prefetch" | "s_waitcnt" | "s_nop"))).collect();
    if body.len() != SEQUENCE.len() || body.iter().zip(SEQUENCE).any(|(i, s)| i.name() != Some(s)) {
        return None;
    }
    // The control block's two words at offsets 0 and 4 of one descriptor.
    let (l0, l1) = (body[1], body[4]);
    if l0.smem_sbase() != l1.smem_sbase() || l0.smem_offset() != 0 || l1.smem_offset() != 4 {
        return None;
    }
    let cb = plan.inst_res.get(&l0.pc)?.0;
    let src = plan.inst_res.get(&body[23].pc)?.0;
    let dst = plan.inst_res.get(&body[24].pc)?.0;
    (cb != src && cb != dst && src != dst && plan.resources.get(dst)?.written && !plan.resources.get(src)?.written).then_some(Roles { src, dst, cb })
}

/// Formats a copy moves unchanged: 32_UINT, 32_SINT, 32_FLOAT.
fn plain32(format: u8) -> bool {
    matches!(format, 20..=22)
}

/// Reads guest words [a, a + 4 * out.len()) (4-byte aligned, readable) as
/// the title may be writing them: volatile loads of 16 bytes where they fit
/// (each 4-byte word whole, as a word-at-a-time read would see it), the
/// rest a word at a time.
unsafe fn read_words(a: u64, out: &mut [u32]) {
    let mut k = 0usize;
    // (To a 16-byte boundary first: aligned vector loads.)
    while k < out.len() && (a + 4 * k as u64) % 16 != 0 {
        out[k] = unsafe { std::ptr::read_volatile((a + 4 * k as u64) as *const u32) };
        k += 1;
    }
    while k + 4 <= out.len() {
        let q = unsafe { std::ptr::read_volatile((a + 4 * k as u64) as *const [u32; 4]) };
        out[k..k + 4].copy_from_slice(&q);
        k += 4;
    }
    while k < out.len() {
        out[k] = unsafe { std::ptr::read_volatile((a + 4 * k as u64) as *const u32) };
        k += 1;
    }
}

/// The words a dispatch of `p` with `groups` (64-lane groups along X) will
/// leave at its destination, when `p` is the copy kernel and its control
/// block and source can be read now (`busy`: GPU work or a deferred CP write
/// still writes one of those ranges). (destination base, words).
pub fn compute(p: &Prepared, groups: [u32; 3], local: [u32; 3], busy: impl Fn(&[(u64, u64)]) -> bool) -> Option<(u64, Vec<u32>, Inputs)> {
    compute_counted(p, groups, local, busy, true)
}

/// `compute`, with the refusal counted (`STATS[7]`) or not (`tune fwd_par` 2's own: it changes no count but its own).
pub fn compute_counted(p: &Prepared, groups: [u32; 3], local: [u32; 3], busy: impl Fn(&[(u64, u64)]) -> bool, count: bool) -> Option<(u64, Vec<u32>, Inputs)> {
    compute_ov(p, groups, local, busy, count, None).ok()
}

/// `compute_counted`, reading the words it reads through `overlay` (core2's planner: earlier
/// versions of its own, `gpu::core2::planner`), and telling why it refused: Err((busy, dst)),
/// `busy`: an input is still written by GPU work; `dst`: the destination range when known.
pub fn compute_ov(p: &Prepared, groups: [u32; 3], local: [u32; 3], busy: impl Fn(&[(u64, u64)]) -> bool, count: bool, overlay: Option<&dyn Fn(u64, &mut [u32])>) -> Result<(u64, Vec<u32>, Inputs), (bool, Option<(u64, u64)>)> {
    let r = roles(p).ok_or((false, None))?;
    let buf = |i: usize| match p.found.resources.get(i) {
        Some(Resolved::Buffer(v)) => Some(*v),
        _ => None,
    };
    let (Some(src), Some(dst), Some(cb)) = (buf(r.src), buf(r.dst), buf(r.cb)) else { return Err((false, None)) };
    let dst_range = Some((dst.base, 4 * dst.num_records as u64));
    if DISTRUSTED.lock().as_ref().is_some_and(|d| d.contains(&(p.code_hash, dst.base))) {
        return Err((false, dst_range));
    }
    let refuse = |b: bool| {
        if count {
            STATS[7].fetch_add(1, Ordering::Relaxed);
        }
        Err((b, dst_range))
    };
    if local != [64, 1, 1] || groups[1] != 1 || groups[2] != 1 || !plain32(src.format) || !plain32(dst.format) || dst.stride != 4 || src.stride < 4 || src.add_tid || dst.add_tid {
        return refuse(false);
    }
    if !super::cp::guest_readable(cb.base, 8) {
        return refuse(false);
    }
    let mut cbw = unsafe { [std::ptr::read_volatile(cb.base as *const u32), std::ptr::read_volatile((cb.base + 4) as *const u32)] };
    if let Some(ov) = overlay {
        ov(cb.base, &mut cbw);
    }
    let n = cbw[0] as u64;
    let m = cbw[1] as u64;
    let count_w = n.min(groups[0] as u64 * 64).min(dst.num_records as u64);
    let in_src = m.min(src.num_records as u64);
    if m == 0 || count_w == 0 || count_w > 1 << 16 || in_src > 1 << 16 {
        return refuse(false);
    }
    let src_bytes = (in_src - 1) * src.stride as u64 + 4;
    let inputs = [(cb.base, 8), (src.base, src_bytes)];
    if busy(&inputs) || super::homes::any_stale(&inputs) || !super::cp::guest_readable(src.base, src_bytes) {
        trace_refusal(dst.base, 4 * count_w, &inputs, &busy);
        return refuse(true);
    }
    let mut src_words: Vec<u32> = if src.stride == 4 {
        let mut v = vec![0u32; in_src as usize];
        unsafe { read_words(src.base, &mut v) };
        if let Some(ov) = overlay {
            ov(src.base, &mut v);
        }
        v
    } else {
        (0..in_src)
            .map(|j| {
                let a = src.base + j * src.stride as u64;
                let mut w = [unsafe { std::ptr::read_volatile(a as *const u32) }];
                if let Some(ov) = overlay {
                    ov(a, &mut w);
                }
                w[0]
            })
            .collect()
    };
    src_words.shrink_to_fit();
    // dst[i] = src[i % m], zero past the source's records: the source's
    // words a period at a time (a division per word was most of this).
    let mut words: Vec<u32> = Vec::with_capacity(count_w as usize);
    while (words.len() as u64) < count_w {
        let k = (count_w - words.len() as u64).min(m) as usize;
        let have = k.min(src_words.len());
        words.extend_from_slice(&src_words[..have]);
        words.resize(words.len() + (k - have), 0);
    }
    Ok((dst.base, words, Inputs { src: src.base, stride: src.stride as u64, src_words, cb: cb.base, count: n, modulus: m }))
}

/// The bytes a dispatch of the copy kernel `p` writes at most, from its packet and its descriptor,
/// with no memory read (core2, draft 1e): in the standard shape (local [64,1,1], groups y and z 1,
/// a destination of stride 4 without a thread offset) `min(groups[0] * 64, dst.num_records)` words
/// from `dst.base`; (destination base, bytes). None: another shape, the binding's range stands.
pub fn copy_write_bound(p: &Prepared, groups: [u32; 3], local: [u32; 3]) -> Option<(u64, u64)> {
    let r = roles(p)?;
    let Some(Resolved::Buffer(dst)) = p.found.resources.get(r.dst) else { return None };
    if local != [64, 1, 1] || groups[1] != 1 || groups[2] != 1 || dst.stride != 4 || dst.add_tid {
        return None;
    }
    Some((dst.base, (groups[0] as u64 * 64).min(dst.num_records as u64) * 4))
}

/// The guest ranges a copy read (its control block, its source).
pub fn inputs_ranges(f: &Inputs) -> [(u64, u64); 2] {
    input_ranges(f)
}

/// `DS_TRACE_FORWARD=<hex address>[-<hex end>]`: the first 60 copies into
/// the range that could not be forwarded, with which input was still
/// written (diagnosis: what a reader of the copy then waits for).
fn trace_refusal(dst: u64, bytes: u64, inputs: &[(u64, u64); 2], busy: &impl Fn(&[(u64, u64)]) -> bool) {
    static AT: std::sync::OnceLock<(u64, u64)> = std::sync::OnceLock::new();
    let (lo, hi) = *AT.get_or_init(|| {
        let v = std::env::var("DS_TRACE_FORWARD").unwrap_or_default();
        let num = |x: &str| u64::from_str_radix(x.trim().trim_start_matches("0x"), 16).ok();
        match v.split_once('-') {
            Some((a, b)) => (num(a).unwrap_or(0), num(b).unwrap_or(0)),
            None => num(&v).map_or((0, 0), |x| (x, x + 1)),
        }
    });
    if lo == 0 || dst >= hi || dst + bytes <= lo {
        return;
    }
    // From `DS_TRACE_NOTE_FROM` (a flip) on, as the write-note trace.
    static FROM: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    if super::FRAMES.load(Ordering::Relaxed) < *FROM.get_or_init(|| std::env::var("DS_TRACE_NOTE_FROM").ok().and_then(|v| v.parse().ok()).unwrap_or(0)) {
        return;
    }
    static N: AtomicU64 = AtomicU64::new(0);
    if N.fetch_add(1, Ordering::Relaxed) >= 60 {
        return;
    }
    let what = |r: (u64, u64)| {
        let mut v = Vec::new();
        if busy(&[r]) {
            v.push("written by GPU work or a CP write not done");
        }
        if super::homes::any_stale(&[r]) {
            v.push("a home's newer data");
        }
        if v.is_empty() { "free".to_string() } else { v.join(", ") }
    };
    crate::info!(
        "forward: copy into {dst:#x}+{bytes:#x} not forwarded: counts {:#x}+8 {}, source {:#x}+{:#x} {} (flip {})",
        inputs[0].0,
        what(inputs[0]),
        inputs[1].0,
        inputs[1].1,
        what(inputs[1]),
        super::FRAMES.load(Ordering::Relaxed)
    );
}

/// Starts forwarding `words` at `base` (written by the dispatch of `program`
/// just recorded, after its own writes were noted); returns the entry's id.
/// Copies forwarded by the engine allocator owning their destination's MiB
/// (`engine::owner`; 0: none known), with their words (status line): which
/// allocations hold the per-view blocks (front end 4's targets).
static BY_OWNER: [[AtomicU64; 2]; 256] = [const { [const { AtomicU64::new(0) }; 2] }; 256];

pub fn add(base: u64, words: Vec<u32>, program: u64, hash: u64, from: Inputs, how: &'static str, queue: &str) -> u64 {
    LOG.with(|l| {
        if let Some(v) = l.borrow_mut().as_mut() {
            v.push((base, words.clone()));
        }
    });
    let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    let o = &BY_OWNER[crate::engine::owner(base) as usize];
    o[0].fetch_add(1, Ordering::Relaxed);
    o[1].fetch_add(words.len() as u64, Ordering::Relaxed);
    let n = words.len() as u64;
    let old: Arc<[u32]> = if super::cp::guest_readable(base, 4 * n) {
        let mut v = vec![0u32; n as usize];
        unsafe { read_words(base, &mut v) };
        v.into()
    } else {
        Arc::from(Vec::new())
    };
    if held() {
        return add_held(id, base, words, program, hash, from, how, queue, old);
    }
    let mut g = ENTRIES.write();
    let end = base + 4 * words.len() as u64;
    // An entry this copy replaces (same destination and length, not retired:
    // the GPU may not have run its copy yet): its words and its own earlier
    // ones remain what memory can hold before this copy runs.
    let earlier: Arc<[Arc<[u32]>]> = match g.iter().find(|e| e.base == base && e.words.len() as u64 == n) {
        Some(e) if super::tune::forward_earlier() => {
            let mut v: Vec<Arc<[u32]>> = e.earlier.iter().cloned().collect();
            v.push(e.words.clone());
            if v.len() > EARLIER_MAX {
                v.drain(..v.len() - EARLIER_MAX);
            }
            v.into()
        }
        // One this copy's own write ended a moment ago (`written`).
        _ if super::tune::forward_earlier() => {
            let mut r = RECENT.lock();
            match r.iter().position(|x| x.0 == base && x.1 as u64 == n) {
                Some(i) => r.remove(i).2,
                None => Arc::from(Vec::new()),
            }
        }
        _ => Arc::from(Vec::new()),
    };
    if queue == "gpu-gfx" && super::tune::fwd_par() != 0 {
        // (`tune fwd_par` census: main's entries a later copy of main's ended over part of them.)
        let part = g.iter().filter(|e| e.base < end && base < e.base + 4 * e.words.len() as u64 && !(e.base == base && e.words.len() as u64 == n) && &*e.queue == "gpu-gfx").count();
        FP[fp::MAIN_BY_OWN].fetch_add(part as u64, Ordering::Relaxed);
        FP[fp::LIVE_PEAK].fetch_max(g.len() as u64 + 1, Ordering::Relaxed);
    }
    g.retain(|e| !(e.base < end && base < e.base + 4 * e.words.len() as u64));
    if g.len() >= MAX_ENTRIES {
        g.remove(0);
    }
    if trace_on(base, 4 * n) {
        trace_life(format_args!("entry {id} {base:#x}+{:#x} made by {queue}", 4 * n));
    }
    g.push(Entry { id, base, words: words.into(), seq: 0, program, hash, from, old, earlier, how, queue: queue.into(), write_backs: super::homes::WRITE_BACKS.load(Ordering::Relaxed), flip: super::FRAMES.load(Ordering::Relaxed) });
    COUNT.store(g.len(), Ordering::Release);
    note_span(&g);
    GEN.fetch_add(1, Ordering::AcqRel);
    STATS[0].fetch_add(1, Ordering::Relaxed);
    id
}

/// `add` on a thread with a held view: the entry is its own; its earlier
/// words come from the entry it replaces there, else from the global one
/// over the destination (hidden from it or not), else from `RECENT`.
#[allow(clippy::too_many_arguments)]
fn add_held(id: u64, base: u64, words: Vec<u32>, program: u64, hash: u64, from: Inputs, how: &'static str, queue: &str, old: Arc<[u32]>) -> u64 {
    let n = words.len() as u64;
    let end = base + 4 * n;
    let chain = |e: &Entry| -> Arc<[Arc<[u32]>]> {
        let mut v: Vec<Arc<[u32]>> = e.earlier.iter().cloned().collect();
        v.push(e.words.clone());
        if v.len() > EARLIER_MAX {
            v.drain(..v.len() - EARLIER_MAX);
        }
        v.into()
    };
    let own = HELD.with(|h| {
        let mut h = h.borrow_mut();
        let x = h.as_mut().expect("held view");
        let earlier: Arc<[Arc<[u32]>]> = if !super::tune::forward_earlier() {
            Arc::from(Vec::new())
        } else if let Some(e) = x.entries.iter().find(|e| e.base == base && e.words.len() as u64 == n) {
            chain(e)
        } else if let Some(e) = ENTRIES.read().iter().find(|e| e.base == base && e.words.len() as u64 == n) {
            chain(e)
        } else {
            let mut r = RECENT.lock();
            match r.iter().position(|y| y.0 == base && y.1 as u64 == n) {
                // (A chunk's view copies the shared history: if the chunk is dropped it took none.)
                Some(i) if !x.serve_own => r[i].2.clone(),
                Some(i) => r.remove(i).2,
                None => Arc::from(Vec::new()),
            }
        };
        x.entries.retain(|e| !(e.base < end && base < e.base + 4 * e.words.len() as u64));
        if x.entries.len() >= MAX_ENTRIES {
            x.entries.remove(0);
        }
        if trace_on(base, 4 * n) {
            trace_life(format_args!("entry {id} {base:#x}+{:#x} made by {queue} (held)", 4 * n));
        }
        x.entries.push(Entry { id, base, words: words.into(), seq: 0, program, hash, from, old, earlier, how, queue: queue.into(), write_backs: super::homes::WRITE_BACKS.load(Ordering::Relaxed), flip: super::FRAMES.load(Ordering::Relaxed) });
        x.version += 1;
        held_moved();
        x.serve_own
    });
    STATS[0].fetch_add(1, Ordering::Relaxed);
    if own {
        HELD_STATS[0].fetch_add(1, Ordering::Relaxed);
    } else {
        FP[fp::MADE].fetch_add(1, Ordering::Relaxed);
    }
    id
}

/// Starts a check of a parallel worker's buffer update, or of a copy left a
/// dispatch on a queue whose copies are not forwarded (`fe2::check_copies`:
/// a stale source in the mirror shows as words still as before) (`Check`);
/// its id.
pub fn add_check(base: u64, words: Vec<u32>, what: &'static str, queue: &str, fwd: bool) -> u64 {
    let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    let n = words.len() as u64;
    let old: Vec<u32> = if super::cp::guest_readable(base, 4 * n) { (0..n).map(|k| unsafe { std::ptr::read_volatile((base + 4 * k) as *const u32) }).collect() } else { Vec::new() };
    CHECK_STATS[0].fetch_add(1, Ordering::Relaxed);
    CHECK_STATS[1].fetch_add(n, Ordering::Relaxed);
    let helper = queue.starts_with("gpu-gfx-par");
    if helper {
        HELPER_CHECKS[0].fetch_add(1, Ordering::Relaxed);
    }
    let mut g = CHECKS.lock();
    if g.len() >= MAX_CHECKS {
        let c = g.remove(0);
        check_untrack(&c);
    }
    for slot in check_pages(base, 4 * n) {
        slot.fetch_add(1, Ordering::AcqRel);
    }
    g.push(Check { id, base, words, old, seq: 0, what, queue: queue.into(), helper, fwd, flip: super::FRAMES.load(Ordering::Relaxed), refuse: false });
    CHECK_COUNT.store(g.len(), Ordering::Release);
    id
}

/// Drops the entries of batches that were never submitted (what the
/// graphics command processor recorded past a label wait, dropped).
pub fn drop_entries(ids: &[u64]) {
    if ids.is_empty() || COUNT.load(Ordering::Acquire) == 0 {
        return;
    }
    let mut g = ENTRIES.write();
    let before = g.len();
    for e in g.iter().filter(|e| ids.contains(&e.id) && trace_on(e.base, 4 * e.words.len() as u64)) {
        trace_life(format_args!("entry {} {:#x} dropped (its batch was not submitted)", e.id, e.base));
    }
    g.retain(|e| !ids.contains(&e.id));
    if g.len() != before {
        COUNT.store(g.len(), Ordering::Release);
        note_span(&g);
        GEN.fetch_add(1, Ordering::AcqRel);
    }
}

/// Drops the checks of batches that were never submitted.
pub fn drop_checks(ids: &[u64]) {
    if ids.is_empty() || CHECK_COUNT.load(Ordering::Acquire) == 0 {
        return;
    }
    let mut g = CHECKS.lock();
    g.retain(|c| {
        let keep = !ids.contains(&c.id);
        if !keep {
            check_untrack(c);
            if c.fwd {
                FP[fp::CHK_DROPPED].fetch_add(1, Ordering::Relaxed);
            }
        }
        keep
    });
    CHECK_COUNT.store(g.len(), Ordering::Release);
}

/// The batch holding these entries' copies was submitted as `seq`.
pub fn submitted(ids: &[u64], seq: u64) {
    if ids.is_empty() {
        return;
    }
    if CHECK_COUNT.load(Ordering::Acquire) != 0 {
        let mut g = CHECKS.lock();
        for c in g.iter_mut() {
            if c.seq == 0 && ids.contains(&c.id) {
                c.seq = seq;
            }
        }
    }
    let mut g = ENTRIES.write();
    for e in g.iter_mut() {
        if ids.contains(&e.id) {
            e.seq = seq;
            if trace_on(e.base, 4 * e.words.len() as u64) {
                trace_life(format_args!("entry {} {:#x} submitted in batch {seq}", e.id, e.base));
            }
        }
    }
}

/// Batches up to `done` completed: their entries' words are compared with
/// memory (the GPU copied them by now) and the entries end.
pub fn completed(done: u64) {
    if CHECK_COUNT.load(Ordering::Acquire) != 0 {
        complete_checks(done);
    }
    if COUNT.load(Ordering::Acquire) == 0 {
        return;
    }
    let due: Vec<Entry> = {
        let mut g = ENTRIES.write();
        if !g.iter().any(|e| e.seq != 0 && e.seq <= done) {
            return;
        }
        let (due, keep): (Vec<Entry>, Vec<Entry>) = std::mem::take(&mut *g).into_iter().partition(|e| e.seq != 0 && e.seq <= done);
        for e in due.iter().filter(|e| trace_on(e.base, 4 * e.words.len() as u64)) {
            trace_life(format_args!("entry {} {:#x} retired (batch {} done, {done} completed)", e.id, e.base, e.seq));
        }
        *g = keep;
        COUNT.store(g.len(), Ordering::Release);
        note_span(&g);
        GEN.fetch_add(1, Ordering::AcqRel);
        due
    };
    for e in due {
        STATS[2].fetch_add(1, Ordering::Relaxed);
        if !super::cp::guest_readable(e.base, 4 * e.words.len() as u64) {
            continue;
        }
        // A destination in a video-memory home: the copy wrote the home,
        // and guest memory holds the old words until a reader on the CPU side
        // has the home written back (`homes`): nothing to compare here (these
        // were all the "did not land" reports of 5-2 loads, FINDINGS.md
        // 2026-10-16).
        if super::homes::overlaps(e.base, 4 * e.words.len() as u64) {
            STATS[10].fetch_add(1, Ordering::Relaxed);
            continue;
        }
        let mut differ = 0u64;
        let mut rewritten = 0u64;
        let mut first = None;
        for (k, &w) in e.words.iter().enumerate() {
            let now = unsafe { std::ptr::read_volatile((e.base + 4 * k as u64) as *const u32) };
            if now == w {
                continue;
            }
            if e.old.get(k) == Some(&now) && e.old[k] != w {
                differ += 1;
                first.get_or_insert((k, w, now));
            } else {
                rewritten += 1;
            }
        }
        STATS[9].fetch_add(rewritten, Ordering::Relaxed);
        STATS[5].fetch_add(e.words.len() as u64 - differ - rewritten, Ordering::Relaxed);
        if let Some((k, w, now)) = first {
            STATS[6].fetch_add(differ, Ordering::Relaxed);
            // What changed since the copy was recorded: its source, its
            // control block, or neither (then something else wrote the
            // destination, or the GPU copied other words).
            let f = &e.from;
            let src_now: Vec<u32> = if super::cp::guest_readable(f.src, (f.src_words.len() as u64).saturating_sub(1) * f.stride + 4) {
                (0..f.src_words.len() as u64).map(|j| unsafe { std::ptr::read_volatile((f.src + j * f.stride) as *const u32) }).collect()
            } else {
                Vec::new()
            };
            let src_changed = src_now.iter().zip(&f.src_words).filter(|(a, b)| a != b).count();
            let cb_now = if super::cp::guest_readable(f.cb, 8) { unsafe { [std::ptr::read_volatile(f.cb as *const u32), std::ptr::read_volatile((f.cb + 4) as *const u32)] } } else { [0, 0] };
            // A few words (at most 2, or 1 in 512) as before, or any number
            // with the copy's source and control block as when it was
            // recorded: memory missed them, not the forwarded result (the GPU
            // copied what the readers were given; a write of the previous
            // frame's block over the copy's in the two Doran boots of
            // 2026-11-06, 4 words of the per-view block and a whole 110-word
            // copy in three boots of 2026-11-07): the destination stays
            // forwarded, its readers taking the words the copy computes
            // rather than memory's (refusing it never mended memory and
            // slowed those boots 5-20% for good). A destination missing words
            // with unchanged inputs a fourth time within MISS_WINDOW flips is
            // refused (a copy the forwarding computed wrongly would miss at
            // every frame; such misses came about once a boot-hour, the
            // mirror then holding the title's later words, 2026-11-07, so a
            // count for the whole session would refuse a long session's block
            // in the end). Logged and counted (`TOLERATED`).
            let few = differ <= 2.max(e.words.len() as u64 / 512);
            let same_inputs = !src_now.is_empty() && src_changed == 0 && cb_now[0] as u64 == f.count && cb_now[1] as u64 == f.modulus;
            let misses = if few || !same_inputs {
                0
            } else {
                let flip = super::FRAMES.load(Ordering::Relaxed);
                let mut g = MISSES.lock();
                let c = g.get_or_insert_with(HashMap::new).entry((e.hash, e.base)).or_insert((0, flip));
                // (A window of MISS_WINDOW flips from its first miss.)
                if flip.saturating_sub(c.1) > MISS_WINDOW {
                    *c = (0, flip);
                }
                c.0 += 1;
                c.0
            };
            let keep = few || (same_inputs && misses <= 3);
            if keep {
                TOLERATED[0].fetch_add(1, Ordering::Relaxed);
                TOLERATED[1].fetch_add(differ, Ordering::Relaxed);
            }
            static LOGGED: AtomicU64 = AtomicU64::new(0);
            if LOGGED.fetch_add(1, Ordering::Relaxed) < 20 {
                crate::warn!(
                    "gpu: forwarded copy to {:#x} (cs {:#x}, batch {}): {differ} of {} words still as before the copy after it ran, first dword {k}: forwarded {w:#x}, memory {now:#x}; source {:#x} ({} words, stride {}): {src_changed} words changed since recorded{}; control block {:#x}: count {} modulus {} when recorded, {} {} now; last CP write to the source: {}; destination bound {} by {}, in a home now: {}, home write-backs since: {}; {}",
                    e.base,
                    e.program,
                    e.seq,
                    e.words.len(),
                    f.src,
                    f.src_words.len(),
                    f.stride,
                    if src_now.is_empty() { " (unreadable now)" } else { "" },
                    f.cb,
                    f.count,
                    f.modulus,
                    cb_now[0],
                    cb_now[1],
                    super::cp::last_write_info(f.src).unwrap_or_else(|| "none".into()),
                    e.how,
                    e.queue,
                    super::homes::overlaps(e.base, 4 * e.words.len() as u64),
                    super::homes::WRITE_BACKS.load(Ordering::Relaxed).saturating_sub(e.write_backs),
                    if few {
                        "the destination stays forwarded (a few words)".to_string()
                    } else if keep {
                        format!("the destination stays forwarded (its inputs as recorded: memory missed the copy's words; {misses} of 3 such within {MISS_WINDOW} flips tolerated)")
                    } else {
                        "this destination is no longer forwarded".to_string()
                    }
                );
                crate::warn!("gpu: the recent copies over {:#x} (recorded at flip {}, now {}): {}", e.base, e.flip, super::FRAMES.load(Ordering::Relaxed), copies_over(e.base, 4 * e.words.len() as u64));
                // (Whether the title unmapped the destination since: GPU
                // writes into a window imported before would not reach the
                // memory mapped there now.)
                let unmaps = crate::mem::unmaps_covering(e.base);
                crate::warn!("gpu: unmaps covering {:#x}: {}", e.base, if unmaps.is_empty() { "none noted".to_string() } else { unmaps.join("; ") });
                // The same words in the mirror (where the GPU's copy wrote
                // them): the copy's there means the write-back lost them,
                // the old ones that the copy never wrote there (later copies
                // into the block may have written it since). Read on a thread
                // of its own: the completion thread must not wait for the GPU
                // (batches may wait for its signals).
                let a = (e.base + 4 * k as u64) & !15;
                let first = ((a - e.base) / 4) as usize;
                let copied: Vec<u32> = e.words.iter().skip(first).take(4).copied().collect();
                let before: Vec<u32> = e.old.iter().skip(first).take(4).copied().collect();
                if (super::resident::MIRROR_BASE..super::resident::MIRROR_END).contains(&a) {
                    let _ = std::thread::Builder::new().name("forward-check".into()).spawn(move || {
                        let hex = |v: &[u32]| v.iter().map(|w| format!("{w:#x}")).collect::<Vec<_>>().join(" ");
                        match super::resident::readback_now(a, 16) {
                            Ok(b) => {
                                let m: Vec<u32> = b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
                                crate::warn!("gpu: the mirror at {a:#x} after the copy that did not land: {} (the copy's {}, before it {})", hex(&m), hex(&copied), hex(&before));
                            }
                            Err(err) => crate::warn!("gpu: the mirror at {a:#x} not read back: {err}"),
                        }
                    });
                }
            }
            if !keep {
                DISTRUSTED.lock().get_or_insert_with(HashSet::new).insert((e.hash, e.base));
            }
        }
    }
}

/// Copies whose words still as before after they ran (a few, or with their
/// inputs unchanged) kept their destination forwarded: [copies, words].
static TOLERATED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// (program hash, destination) pairs: copies whose words memory missed with
/// their inputs unchanged, and the flip their window began (the fourth within
/// MISS_WINDOW flips refuses the destination).
static MISSES: Mutex<Option<HashMap<(u64, u64), (u32, u64)>>> = Mutex::new(None);

/// Flips over which a destination's misses with unchanged inputs are counted
/// (~1-2 minutes of play).
const MISS_WINDOW: u64 = 3600;

/// Batches up to `done` completed: their workers' buffer updates are
/// compared with memory.
fn complete_checks(done: u64) {
    let due: Vec<Check> = {
        let mut g = CHECKS.lock();
        if !g.iter().any(|c| c.seq != 0 && c.seq <= done) {
            return;
        }
        let (due, keep): (Vec<Check>, Vec<Check>) = std::mem::take(&mut *g).into_iter().partition(|c| c.seq != 0 && c.seq <= done);
        *g = keep;
        for c in &due {
            check_untrack(c);
        }
        CHECK_COUNT.store(g.len(), Ordering::Release);
        due
    };
    for c in due {
        if !super::cp::guest_readable(c.base, 4 * c.words.len() as u64) {
            continue;
        }
        let (mut equal, mut stale, mut other) = (0u64, 0u64, 0u64);
        for (k, &w) in c.words.iter().enumerate() {
            let now = unsafe { std::ptr::read_volatile((c.base + 4 * k as u64) as *const u32) };
            if now == w {
                equal += 1;
            } else if c.old.get(k) == Some(&now) {
                stale += 1;
            } else {
                other += 1;
            }
        }
        CHECK_STATS[2].fetch_add(equal, Ordering::Relaxed);
        CHECK_STATS[3].fetch_add(stale, Ordering::Relaxed);
        CHECK_STATS[4].fetch_add(other, Ordering::Relaxed);
        if c.fwd && stale + other > 0 {
            // (A dropped chunk's checks were removed before: only committed ones get here.)
            FP[fp::MIS_AB].fetch_add(stale, Ordering::Relaxed);
            FP[fp::MIS_RW].fetch_add(other, Ordering::Relaxed);
            let class = if c.refuse {
                fp::SPLIT_REFUSE
            } else if recent_other_copy(&c) {
                fp::SPLIT_RECENT
            } else {
                fp::SPLIT_NONE
            };
            FP[class].fetch_add(stale + other, Ordering::Relaxed);
        }
        if c.helper {
            HELPER_CHECKS[1].fetch_add(equal, Ordering::Relaxed);
            HELPER_CHECKS[2].fetch_add(stale, Ordering::Relaxed);
            HELPER_CHECKS[3].fetch_add(other, Ordering::Relaxed);
        }
        if stale > 0 {
            static LOGGED: AtomicU64 = AtomicU64::new(0);
            if LOGGED.fetch_add(1, Ordering::Relaxed) < 20 {
                crate::warn!("gpu: {} to {:#x} ({}, batch {}): {stale} of {} words still as before it after it ran", c.what, c.base, c.queue, c.seq, c.words.len());
            }
        }
    }
}

/// The status line ("" when nothing was forwarded).
pub fn status_line() -> String {
    let s: Vec<u64> = STATS.iter().map(|c| c.load(Ordering::Relaxed)).collect();
    let f: Vec<u64> = FOREIGN.iter().map(|c| c.load(Ordering::Relaxed)).collect();
    let foreign = if f.iter().all(|&x| x == 0) {
        String::new()
    } else {
        format!("    compute-queue reads: {} stage syncs forwarded ({} pieces), {} refused (later writer, unsubmitted or CP write), {} prepared again (words moved), {} check mismatches\n", f[0], f[1], f[2], f[3], f[4])
    };
    if s[0] == 0 && s[7] == 0 {
        return foreign + &fwd_par_lines();
    }
    let names: std::collections::HashMap<u8, String> = crate::engine::allocators().into_iter().map(|a| (a.id, a.name)).collect();
    let mut owners: Vec<(u8, u64, u64)> = (0..256usize).map(|i| (i as u8, BY_OWNER[i][0].load(Ordering::Relaxed), BY_OWNER[i][1].load(Ordering::Relaxed))).filter(|x| x.1 > 0).collect();
    owners.sort_by(|a, b| b.1.cmp(&a.1));
    let owners: Vec<String> = owners.iter().take(6).map(|&(i, n, w)| format!("{} {n} ({w} words)", names.get(&i).cloned().unwrap_or_else(|| format!("owner {i}")))).collect();
    let k: Vec<u64> = CHECK_STATS.iter().map(|c| c.load(Ordering::Relaxed)).collect();
    let hc: Vec<u64> = HELPER_CHECKS.iter().map(|c| c.load(Ordering::Relaxed)).collect();
    format!(
        "    forwarded copies: {} made ({} not: inputs still written or odd shapes), {} ended by later writes, {} by the title's rewrites, {} retired after their batch ({} into a video-memory home, not compared); {} words served, {} stage reads with no wait for the copy; after the copies ran {} words equal, {} as before the copy (it did not land; {} copies of a few such words or unchanged inputs kept forwarded, {} words), {} rewritten since; checked after their batches {} ({} words; {} words equal, {} as before, {} rewritten; {} checks ended by later writes); helper checks {} ({} equal, {} as before, {} rewritten, {} ended); past parallel runs {} (published {}, dropped {}); destinations by engine allocator: {}\n",
        s[0], s[7], s[1], s[8], s[2], s[10], s[3], s[4], s[5], s[6],
        TOLERATED[0].load(Ordering::Relaxed),
        TOLERATED[1].load(Ordering::Relaxed),
        s[9], k[0], k[1], k[2], k[3], k[4], k[5],
        hc[0], hc[1], hc[2], hc[3], hc[4],
        HELD_STATS[0].load(Ordering::Relaxed),
        HELD_STATS[1].load(Ordering::Relaxed),
        HELD_STATS[2].load(Ordering::Relaxed),
        owners.join(", ")
    ) + &foreign
        + &fwd_par_lines()
}

#[cfg(test)]
mod foreign_tests {
    use super::*;

    #[test]
    fn packet_state_names_the_thread_condition_and_changes_nothing() {
        let _serial = SERIAL.lock();
        let counters = || (GEN.load(Ordering::SeqCst), COUNT.load(Ordering::SeqCst), STATS.iter().map(|s| s.load(Ordering::SeqCst)).collect::<Vec<_>>());
        let before = counters();
        let thread = || (HERE.with(|h| h.get()), VIEW_ON.with(|v| v.get()), HELD.with(|h| h.borrow().is_some()));
        let at_start = thread();
        // A thread that is not the walk's: `here`, as `packet_word` answers Unknown.
        HERE.with(|h| h.set(0));
        assert_eq!(packet_state(), Some(PacketState::Here));
        assert!(matches!(packet_word(0x1000, 0), PacketWord::Unknown));
        HERE.with(|h| h.set(1));
        VIEW_ON.with(|v| v.set(true));
        assert_eq!(packet_state(), Some(PacketState::View));
        assert!(matches!(packet_word(0x1000, 0), PacketWord::Unknown));
        VIEW_ON.with(|v| v.set(false));
        // A held cell, here a cell borrowed (the probe does not panic on it): `held`.
        HELD.with(|held| {
            let _borrowed = held.borrow_mut();
            assert_eq!(packet_state(), Some(PacketState::Held));
        });
        // No thread condition: the walk's own thread with nothing held.
        assert_eq!(packet_state(), None);
        HERE.with(|h| h.set(at_start.0));
        assert_eq!(thread(), at_start);
        assert_eq!(counters(), before, "the probe refreshes nothing and bumps nothing");
    }

    /// The entries are global: these tests run one at a time.
    static SERIAL: Mutex<()> = Mutex::new(());

    /// The shared counters and this thread's copy, to show a probe changed nothing.
    fn probe_state() -> (u64, usize, Vec<u64>, u64) {
        (GEN.load(Ordering::SeqCst), COUNT.load(Ordering::SeqCst), STATS.iter().map(|s| s.load(Ordering::SeqCst)).collect(), LOCAL.with(|l| l.borrow().0))
    }

    #[test]
    fn packet_word_current_answers_on_a_stale_copy_as_a_refreshed_copy_does_and_packet_word_does_not() {
        let _s = SERIAL.lock();
        HERE.with(|h| h.set(1));
        set_entries(&[(0x1000, 16, 5), (0x4000, 4, 6)]);
        // (address, guest word) cases: copied word, old word, disagreeing word, second entry, outside every entry.
        let cases = [(0x1000u64, 7u32), (0x1004, 0), (0x1008, 99), (0x4004, 7), (0x2000, 5)];
        let key = |word: &PacketWord| match word { PacketWord::Covered(w) => (1u8, *w), PacketWord::Uncovered => (2, 0), PacketWord::Unknown => (3, 0) };
        let stale = || LOCAL.with(|l| *l.borrow_mut() = (0, Vec::new(), (0, 0)));
        // packet_word on a stale copy: Unknown, and nothing changes (the changes-nothing case).
        stale();
        let before = probe_state();
        for (address, guest) in cases {
            assert_eq!(key(&packet_word(address, guest)), (3, 0));
        }
        assert_eq!(probe_state(), before, "packet_word is unchanged on a stale copy: GEN, COUNT, STATS and the copy stay");
        // packet_word_current on the same stale copy: answers, and still changes nothing (the copy stays stale).
        let current: Vec<_> = cases.iter().map(|&(address, guest)| key(&packet_word_current(address, guest))).collect();
        assert_eq!(probe_state(), before, "packet_word_current refreshes nothing, counts nothing, bumps nothing");
        assert_eq!(LOCAL.with(|l| l.borrow().0), 0);
        // ... and they are what a refreshed copy answers (packet_word after the refresh).
        with_local_span(|_, _| ());
        let refreshed: Vec<_> = cases.iter().map(|&(address, guest)| key(&packet_word(address, guest))).collect();
        assert_eq!(current, refreshed);
        assert_eq!(current, [(1, 7), (1, 7), (3, 0), (1, 7), (2, 0)]);
        // A current copy: packet_word_current is packet_word.
        let same: Vec<_> = cases.iter().map(|&(address, guest)| key(&packet_word_current(address, guest))).collect();
        assert_eq!(same, refreshed);
        // A cell borrowed, a thread that is not the walk's, a view: refused as packet_word does.
        stale();
        LOCAL.with(|l| {
            let _held = l.borrow_mut();
            assert!(matches!(packet_word_current_cause(0x2000, 5), (PacketWord::Unknown, Some(LocalCause::Borrowed))));
        });
        HERE.with(|h| h.set(0));
        assert!(matches!(packet_word_current(0x2000, 5), PacketWord::Unknown));
        HERE.with(|h| h.set(1));
        VIEW_ON.with(|v| v.set(true));
        assert!(matches!(packet_word_current(0x2000, 5), PacketWord::Unknown));
        VIEW_ON.with(|v| v.set(false));
        set_entries(&[]);
        HERE.with(|h| h.set(0));
    }

    #[test]
    fn packet_word_current_refuses_when_gen_moves_during_the_read_or_the_entries_cannot_be_read() {
        let _s = SERIAL.lock();
        HERE.with(|h| h.set(1));
        set_entries(&[(0x1000, 16, 5)]);
        let stale = || LOCAL.with(|l| *l.borrow_mut() = (0, Vec::new(), (0, 0)));
        // GEN moves after the entries were read (an outside word, a covered one): refused, named gen_moved.
        for (address, guest) in [(0x2000u64, 5u32), (0x1000, 7)] {
            stale();
            let (word, cause) = packet_word_inner(address, guest, true, || { GEN.fetch_add(1, Ordering::AcqRel); });
            assert!(matches!(word, PacketWord::Unknown));
            assert_eq!(cause, Some(LocalCause::GenMoved));
        }
        // try_read fails (a writer holds the entries): refused, nothing blocks.
        stale();
        {
            let _writer = ENTRIES.write();
            let (word, cause) = packet_word_current_cause(0x2000, 5);
            assert!(matches!(word, PacketWord::Unknown));
            assert_eq!(cause, Some(LocalCause::Stale));
            assert!(matches!(packet_word(0x2000, 5), PacketWord::Unknown));
        }
        // With the writer gone the same read answers.
        assert!(matches!(packet_word_current(0x2000, 5), PacketWord::Uncovered));
        set_entries(&[]);
        HERE.with(|h| h.set(0));
    }

    #[test]
    fn packet_word_names_the_local_cause_that_refuses_and_changes_nothing() {
        let _s = SERIAL.lock();
        HERE.with(|h| h.set(1));
        set_entries(&[(0x1000, 16, 5)]);
        LOCAL.with(|l| *l.borrow_mut() = (0, Vec::new(), (0, 0)));
        let cause = |word: (PacketWord, Option<LocalCause>)| (matches!(word.0, PacketWord::Unknown), word.1);
        // The thread's copy is behind GEN: stale, on the first call.
        let before = probe_state();
        assert_eq!(cause(packet_word_cause(0x1000, 7)), (true, Some(LocalCause::Stale)));
        assert!(matches!(packet_word(0x1000, 7), PacketWord::Unknown));
        assert_eq!(probe_state(), before, "naming the cause refreshes nothing and counts nothing");
        // Refreshed: the copied word and the old word are covered, a third word disagrees, outside is uncovered.
        with_local_span(|_, _| ());
        let before = probe_state();
        let covered = |word: (PacketWord, Option<LocalCause>)| match word { (PacketWord::Covered(w), None) => Some(w), _ => None };
        assert_eq!(covered(packet_word_cause(0x1000, 7)), Some(7));
        assert_eq!(covered(packet_word_cause(0x1004, 0)), Some(7));
        assert_eq!(cause(packet_word_cause(0x1008, 99)), (true, Some(LocalCause::Disagrees)));
        assert!(matches!(packet_word_cause(0x2000, 5), (PacketWord::Uncovered, None)));
        assert_eq!(probe_state(), before, "a read of the refreshed copy changes nothing");
        // A cell borrowed.
        LOCAL.with(|l| {
            let _held = l.borrow_mut();
            assert_eq!(cause(packet_word_cause(0x1000, 7)), (true, Some(LocalCause::Borrowed)));
        });
        // GEN moves between the read and the re-check: named gen_moved. A refusal the copy already gave keeps its own cause.
        assert_eq!(cause(packet_word_inner(0x1000, 7, false, || { GEN.fetch_add(1, Ordering::AcqRel); })), (true, Some(LocalCause::GenMoved)));
        assert_eq!(cause(packet_word_inner(0x1000, 7, false, || { GEN.fetch_add(1, Ordering::AcqRel); })), (true, Some(LocalCause::Stale)));
        // The thread conditions name no local cause.
        HERE.with(|h| h.set(0));
        assert_eq!(cause(packet_word_cause(0x1000, 7)), (true, None));
        set_entries(&[]);
        HERE.with(|h| h.set(0));
    }

    fn set_entries(list: &[(u64, usize, u64)]) {
        let mut g = ENTRIES.write();
        g.clear();
        for (i, &(base, words, seq)) in list.iter().enumerate() {
            let inputs = Inputs { src: 0, stride: 4, src_words: Vec::new(), cb: 0, count: words as u64, modulus: 1 };
            g.push(Entry { id: i as u64 + 1, base, words: vec![7u32; words].into(), seq, program: 1, hash: 1, from: inputs, old: vec![0u32; words].into(), earlier: Arc::from(Vec::new()), how: "test", queue: "test".into(), write_backs: 0, flip: 0 });
        }
        COUNT.store(g.len(), Ordering::Release);
        note_span(&g);
        GEN.fetch_add(1, Ordering::AcqRel);
    }

    fn foreign_thread() {
        enable_foreign();
        LATCH.with(|l| l.set(true));
        SUSPEND.with(|s| s.set(false));
        COVER.with(|c| c.set(false));
    }

    #[test]
    fn covers_submitted_pieces() {
        let _s = SERIAL.lock();
        set_entries(&[(0x1000, 16, 5), (0x4000, 4, 6)]);
        foreign_thread();
        let seen = std::cell::RefCell::new(Vec::new());
        let r = uncovered_foreign(&[(0x1010, 16), (0x1030, 0x30), (0x9000, 8)], true, |seq, a, n| {
            seen.borrow_mut().push((seq, a, n));
            true
        });
        assert_eq!(r, Cover::Left(vec![(0x1040, 0x20), (0x9000, 8)]));
        assert_eq!(*seen.borrow(), vec![(5, 0x1010, 16), (5, 0x1030, 0x10)]);
        assert!(took_cover());
        assert!(!took_cover());
        set_entries(&[]);
    }

    #[test]
    fn refuses_unsubmitted_or_not_latest() {
        let _s = SERIAL.lock();
        set_entries(&[(0x1000, 16, 0)]);
        foreign_thread();
        assert_eq!(uncovered_foreign(&[(0x1000, 16)], true, |_, _, _| true), Cover::Refused);
        set_entries(&[(0x1000, 16, 5)]);
        assert_eq!(uncovered_foreign(&[(0x1000, 16)], true, |_, _, _| false), Cover::Refused);
        assert!(!took_cover());
        // One refused piece refuses all.
        set_entries(&[(0x1000, 16, 5), (0x2000, 16, 6)]);
        assert_eq!(uncovered_foreign(&[(0x1000, 16), (0x2000, 16)], true, |seq, _, _| seq == 5), Cover::Refused);
        set_entries(&[]);
    }

    #[test]
    fn answers_none_when_it_must() {
        let _s = SERIAL.lock();
        set_entries(&[(0x1000, 16, 5)]);
        // Not a stage's reads.
        foreign_thread();
        assert_eq!(uncovered_foreign(&[(0x1000, 16)], false, |_, _, _| true), Cover::None);
        // A read outside the entries.
        assert_eq!(uncovered_foreign(&[(0x8000, 16)], true, |_, _, _| true), Cover::None);
        // The switch off for the stage, or the stage suspended.
        LATCH.with(|l| l.set(false));
        assert_eq!(uncovered_foreign(&[(0x1000, 16)], true, |_, _, _| true), Cover::None);
        LATCH.with(|l| l.set(true));
        suspend_stage();
        assert_eq!(uncovered_foreign(&[(0x1000, 16)], true, |_, _, _| true), Cover::None);
        // The graphics queue's thread never takes this path.
        enable_here();
        assert_eq!(uncovered_foreign(&[(0x1000, 16)], true, |_, _, _| true), Cover::None);
        // ... and its `uncovered` is as before (the pieces covered, no writer check).
        assert_eq!(uncovered(&[(0x1000, 32)]), Some(Vec::new()));
        HERE.with(|h| h.set(0));
        set_entries(&[]);
    }

    fn inputs_at(src: u64) -> Inputs {
        Inputs { src, stride: 4, src_words: vec![0; 4], cb: 0x6000, count: 4, modulus: 4 }
    }

    /// A copy of 4 words of 7 into `base`, recorded on a view, from the source at `src`.
    fn view_add(id: u64, base: u64, src: u64) {
        add_held(id, base, vec![7; 4], 1, 1, inputs_at(src), "test", "gpu-gfx-par0", Arc::from(vec![0u32; 4]));
    }

    fn ids() -> Vec<u64> {
        ENTRIES.read().iter().map(|e| e.id).collect()
    }

    fn ranges_of(r: &[(u64, u64)]) -> super::super::ranges::Ranges {
        let mut w = super::super::ranges::Ranges::new();
        for &(a, n) in r {
            w.insert(a, n);
        }
        w
    }

    #[test]
    fn view_publishes_only_validated_entries() {
        let _s = SERIAL.lock();
        set_entries(&[]);
        RECENT.lock().clear();
        chunk_begin(1);
        view_add(101, 0x2000, 0x5000);
        view_add(102, 0x2100, 0x7000);
        view_add(103, 0x2200, 0x5100);
        // (Nothing is global before the turn: the view's own entries are the thread's.)
        assert!(ids().is_empty());
        let n = |i: usize| FP[i].load(Ordering::Relaxed);
        let (inputs, unknown, published) = (n(fp::REF_INPUTS), n(fp::REF_UNKNOWN), n(fp::PUBLISHED));
        let check = |r: &[(u64, u64)]| if r.iter().any(|&(a, l)| a < 0x7010 && 0x7000 < a + l) { 1 } else if r.iter().any(|&(a, l)| a < 0x5110 && 0x5100 < a + l) { 2 } else { 0 };
        publish_chunk(chunk_take(), || std::borrow::Cow::Owned(ranges_of(&[])), check);
        assert_eq!(ids(), vec![101]);
        assert_eq!((n(fp::REF_INPUTS) - inputs, n(fp::REF_UNKNOWN) - unknown, n(fp::PUBLISHED) - published), (1, 1, 1));
        assert!(!held());
        assert_eq!(COUNT.load(Ordering::Acquire), 1);
        set_entries(&[]);
    }

    #[test]
    fn hit_on_an_earlier_part_refuses_one_entry() {
        let _s = SERIAL.lock();
        set_entries(&[]);
        RECENT.lock().clear();
        // Parts 0 (main's own) and 1 (chunk 0) known; part 2 (chunk 1) not.
        let ev = super::super::par::RunWrites::new(3, 0);
        ev.publish(0, ranges_of(&[(0x7000, 0x40)]));
        ev.publish(1, ranges_of(&[]));
        let verdict = |i: usize, cpw: &[(u64, u64)], r: &[(u64, u64)]| super::super::par::fwd_inputs_verdict(Some(&ev), i, cpw, r);
        assert_eq!(verdict(1, &[], &[(0x7000, 16)]), 1);
        assert_eq!(verdict(1, &[], &[(0x5000, 16)]), 0);
        // A CP write of the run before the chunk meets them.
        assert_eq!(verdict(1, &[(0x5008, 4)], &[(0x5000, 16)]), 1);
        // A part not known counts as a hit; no registry at all, too.
        assert_eq!(verdict(2, &[], &[(0x5000, 16)]), 2);
        assert_eq!(super::super::par::fwd_inputs_verdict(None, 0, &[], &[(0x5000, 16)]), 2);
        // Chunk 0 (turn 1): one entry reads what part 0 writes, the other does not.
        chunk_begin(1);
        view_add(111, 0x2000, 0x5000);
        view_add(112, 0x2100, 0x7000);
        publish_chunk(chunk_take(), || std::borrow::Cow::Owned(ranges_of(&[])), |r| verdict(1, &[], r));
        assert_eq!(ids(), vec![111]);
        set_entries(&[]);
    }

    #[test]
    fn end_at_publish_removes_what_the_chunks_writes_meet() {
        let _s = SERIAL.lock();
        set_entries(&[(0x1000, 16, 5), (0x4000, 4, 6)]);
        RECENT.lock().clear();
        // Another chunk's entry became global after this chunk wrote over it (so it hid nothing).
        chunk_begin(1);
        let ended = FP[fp::ENDED].load(Ordering::Relaxed);
        let g0 = GEN.load(Ordering::Acquire);
        publish_chunk(chunk_take(), || std::borrow::Cow::Owned(ranges_of(&[(0x1020, 8)])), |_| 0);
        assert_eq!(ids(), vec![2]);
        assert_eq!(FP[fp::ENDED].load(Ordering::Relaxed) - ended, 1);
        assert_ne!(GEN.load(Ordering::Acquire), g0);
        // A chunk whose writes meet nothing changes nothing (no new generation).
        chunk_begin(1);
        let g0 = GEN.load(Ordering::Acquire);
        publish_chunk(chunk_take(), || std::borrow::Cow::Owned(ranges_of(&[(0x8000, 8)])), |_| 0);
        assert_eq!(ids(), vec![2]);
        assert_eq!(GEN.load(Ordering::Acquire), g0);
        set_entries(&[]);
    }

    #[test]
    fn dropped_chunk_leaves_the_table_unchanged() {
        let _s = SERIAL.lock();
        set_entries(&[(0x1000, 16, 5)]);
        // The shared history of an earlier copy into the destination the chunk copies to.
        let hist: Arc<[Arc<[u32]>]> = Arc::from(vec![Arc::<[u32]>::from(vec![1u32; 4])]);
        {
            let mut r = RECENT.lock();
            r.clear();
            r.push((0x3000, 4, hist));
        }
        let g0 = GEN.load(Ordering::Acquire);
        chunk_begin(1);
        // Its write over the global entry hides it from the chunk only.
        written(0x1000, 8);
        view_add(121, 0x3000, 0x5000);
        let dropped = FP[fp::DISC_DROPPED].load(Ordering::Relaxed);
        chunk_discard(2);
        assert!(!held());
        assert_eq!(ids(), vec![1]);
        assert_eq!(COUNT.load(Ordering::Acquire), 1);
        assert_eq!(GEN.load(Ordering::Acquire), g0);
        // The history was copied, not taken.
        assert_eq!(RECENT.lock().len(), 1);
        assert_eq!(FP[fp::DISC_DROPPED].load(Ordering::Relaxed) - dropped, 1);
        set_entries(&[]);
        RECENT.lock().clear();
    }

    #[test]
    fn own_entries_are_hidden_from_a_chunks_thread() {
        let _s = SERIAL.lock();
        // (A global entry elsewhere keeps the thread's reads active.)
        set_entries(&[(0x9000, 4, 5)]);
        RECENT.lock().clear();
        enable_here();
        // Main's held view serves its own entries.
        hold_begin();
        view_add(131, 0x2000, 0x5000);
        assert_eq!(word_or(0x2000, 0), 7);
        assert_eq!(uncovered(&[(0x2000, 16)]), Some(Vec::new()));
        hold_drop();
        // A chunk's view does not: memory as without it.
        chunk_begin(1);
        view_add(132, 0x2000, 0x5000);
        assert_eq!(word_or(0x2000, 0), 0);
        assert_eq!(uncovered(&[(0x2000, 16)]), None);
        // ... and the global entries are served still.
        assert_eq!(word_or(0x9000, 0), 7);
        chunk_discard(2);
        HERE.with(|h| h.set(0));
        set_entries(&[]);
    }

    #[test]
    fn compute_threads_keep_uncovered_out() {
        let _s = SERIAL.lock();
        set_entries(&[(0x1000, 16, 5)]);
        foreign_thread();
        assert_eq!(uncovered(&[(0x1000, 16)]), None);
        set_entries(&[]);
    }
}
