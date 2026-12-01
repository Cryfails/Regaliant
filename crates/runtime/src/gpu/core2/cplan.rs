//! Copies on compute queues, design A (draft 1g (i)): a planner per compute queue.
//!
//! The thread `gpu-cplan` walks every compute queue's submissions as the title queues them
//! (`feed`), from a `WalkState` taken from that queue's command processor once at the start and
//! after a miss, then chained: submission k + 1 from its own end state of k. At each direct dispatch
//! of the copy kernel it evaluates the copy (`Cp::core2_eval_copy`, as the graphics planner does)
//! and keeps a version. The command processor, when it reaches a submission (`reached`), only
//! checks: its state and the command words against the plan's. A difference refuses the versions of
//! that submission and the plan starts again from the command processor's state.
//!
//! Nothing is served to a reader here. The plan is compared and counted:
//! - the compute executor's own evaluation of a versioned dispatch (`note_exec`: agree, differ, none);
//! - the graphics planner's waits (`versions_before_label`: matched or not);
//! - the cover counter (`match_here`, through `copy::match_version`).
//!
//! Locks: `SH` is a leaf (the submit path, the plan thread, the command processors, the graphics
//! planner); `IDX` is a leaf taken alone.

use super::super::cp::{self, CopyEval, Cp, Step, WalkEnd, WalkPkt, WalkSink, WalkState};
use super::super::exec::{self, Exec};
use super::super::ranges::Ranges;
use super::sets::{Rerecord, VRead};
use crate::hle::libs::agc_cmd::{DS_MAGIC, op, pop};
use parking_lot::{Condvar, Mutex, RwLock};
use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use std::time::{Duration, Instant};

/// Live versions kept per queue for read-through and for the label records (draft 1g (i)).
const LIVE_MAX: usize = 64;
/// Submissions kept planned per queue, label records kept per queue.
const SUBS_MAX: usize = 64;
const LABELS_MAX: usize = 1024;
/// Submissions waiting unplanned per queue before the oldest go.
const INBOX_MAX: usize = 1024;

/// Why a version was refused after it was made (`CVersion::bad`).
pub const BAD_STATE: u8 = 1;
pub const BAD_BUFFER: u8 = 2;
/// The compute executor's own evaluation of the dispatch differs from the version (`note_exec`).
/// Counted with the state refusals in the check line ("state refused").
pub const BAD_DIFFER: u8 = 3;

/// A copy version a compute queue's plan made.
pub struct CVersion {
    pub queue: u32,
    /// The title submission of that queue it was planned in.
    pub sub: u64,
    /// Unique over all queues.
    pub id: u64,
    /// The dispatch packet's address.
    pub pos: u64,
    /// `exec::next_seq()` when it was evaluated: a write pushed from here on may have changed its inputs.
    pub p0: u64,
    /// The destination: address and bytes.
    pub dst: (u64, u64),
    pub words: Arc<Vec<u32>>,
    /// The destination's words at plan time (the staleness guard of the overlay, draft 1g).
    pub old: Option<Arc<Vec<u32>>>,
    /// The words of the live versions over the same destination this one replaced.
    pub earlier: Vec<Arc<Vec<u32>>>,
    /// The guest ranges it read (control block, source).
    pub inputs: Vec<(u64, u64)>,
    /// Versions of the same queue it read through, and the ranges it read from them.
    pub through: Vec<u64>,
    pub through_r: Vec<(u64, u64)>,
    /// Not 0: the queue's state or command words were not as planned when its command processor
    /// reached the submission (`BAD_*`).
    pub bad: AtomicU8,
    /// The sequence of the batch of its queue's executor that holds the dispatch, set when that
    /// batch is pushed (`date`); 0: not dated.
    pub seq: AtomicU64,
    /// The writes of that batch at packets after the dispatch that overlap the destination
    /// (address, bytes), set before `seq`.
    pub wr: Mutex<Vec<(u64, u64)>>,
}

/// A label write of a compute queue's walk and the versions live at it: the label writes later in
/// the walk than a version, kept from the label's side (`versions_before_label` asks by label).
struct LabelRec {
    n: u64,
    addr: u64,
    value: u64,
    /// 4 or 8.
    bytes: u8,
    sub: u64,
    vers: Arc<[Arc<CVersion>]>,
}

/// A submission the plan walked: the state it started from, the buffers it walked and their hashes,
/// its versions.
struct SubInfo {
    index: u64,
    start: Arc<WalkState>,
    bufs: Vec<(u64, u32)>,
    chk: Vec<(u64, u32, u64)>,
    versions: Vec<Arc<CVersion>>,
}

// Per queue counters (`Q_*`).
const Q_SUBS: usize = 0;
const Q_EVAL: usize = 1;
const Q_MADE: usize = 2;
const Q_REF_SHAPE: usize = 3;
const Q_REF_BUSY: usize = 4;
const Q_REF_THROUGH_REF: usize = 5;
const Q_REF_THROUGH_UNSURE: usize = 6;
const Q_REF_INDIRECT: usize = 7;
const Q_THROUGH: usize = 8;
const Q_AGREE: usize = 9;
const Q_DIFFER: usize = 10;
const Q_NONE: usize = 11;
const Q_MISS_STATE: usize = 12;
const Q_MISS_BUF: usize = 13;
const Q_N: usize = 14;

/// A queue's counters, shared with its command processor's thread (`TL`).
pub struct QC {
    c: [AtomicU64; Q_N],
}

impl QC {
    fn new() -> QC {
        QC { c: [const { AtomicU64::new(0) }; Q_N] }
    }

    fn add(&self, i: usize) {
        self.c[i].fetch_add(1, Ordering::Relaxed);
    }

    fn get(&self, i: usize) -> u64 {
        self.c[i].load(Ordering::Relaxed)
    }
}

/// What the plan thread and the others share, per queue.
struct QShared {
    id: u32,
    name: String,
    c: Arc<QC>,
    /// Submissions fed and not planned.
    inbox: BTreeMap<u64, Vec<(u64, u32)>>,
    /// The command processor's state at a submission it reached that the plan did not have, or
    /// found different: the plan starts again there.
    restart: Option<(u64, Arc<WalkState>)>,
    /// The command processor's state was set from a saved one: the chain is wrong.
    jumped: bool,
    /// The plan has no state to chain from (the next `reached` gives it one).
    need_start: bool,
    /// The newest submission the command processor reached, and the newest the plan published.
    reached: u64,
    planned_max: u64,
    subs: VecDeque<SubInfo>,
    labels: VecDeque<LabelRec>,
    /// Sequence numbers of the label records: the first kept, the next.
    first_n: u64,
    next_n: u64,
    by_addr: HashMap<u64, VecDeque<u64>>,
}

struct Shared {
    queues: Vec<QShared>,
}

static SH: Mutex<Shared> = Mutex::new(Shared { queues: Vec::new() });
static CV: Condvar = Condvar::new();
static STARTED: std::sync::Once = std::sync::Once::new();
/// Versions by (queue, submission, dispatch packet); None: two dispatches at that address in one
/// submission (not compared).
static IDX: RwLock<Option<HashMap<(u32, u64, u64), Option<Arc<CVersion>>>>> = RwLock::new(None);
static NEXT_ID: AtomicU64 = AtomicU64::new(1);

/// Plan stops by what stopped them.
static STOPS: Mutex<BTreeMap<String, u64>> = Mutex::new(BTreeMap::new());
/// Graphics waits asked about: at plan time matched, the versions they got, not matched; at claim time
/// (a hold lifted) matched, the versions they got, not matched.
static GW: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
/// Time the plan thread worked (ns).
static BUSY_NS: AtomicU64 = AtomicU64::new(0);
/// S3b-4 reach counters: 0 claims that brought a foreign set, 1 their set sizes summed, 2 reads with a
/// foreign candidate, 3 of them hidden for `bad`, 4 and 5 waits not matched because a label at the
/// address was skipped as already reached (plan time, claim time), 6 and 7 not matched with no such label.
pub(crate) static REACH: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
/// Executor differences logged.
static LOGGED: AtomicU64 = AtomicU64::new(0);
/// The commit check of reads served from compute queues' versions (`check_foreign`): refused for no
/// date, for state refused, for inputs written, for the history gone; ended by a later write; reads
/// checked.
static FC: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
const FC_NO_DATE: usize = 0;
const FC_STATE: usize = 1;
const FC_INPUTS: usize = 2;
const FC_PRUNED: usize = 3;
const FC_ENDED: usize = 4;
const FC_CHECKED: usize = 5;
/// The destinations of every version the compute plans made (merged): a CardData hit over one of them
/// has a compute copy as its writer (`core2::hit`).
static DSTS: Mutex<Ranges> = Mutex::new(Ranges::new());

/// Whether [a, a + n) lies in the destination of a copy a compute plan made a version of.
pub(super) fn is_dst(a: u64, n: u64) -> bool {
    super::super::flightrec::lock_c2_k(&DSTS, super::super::flightrec::L_CPLAN).overlaps(a, n)
}

/// Check 4f for the words a piece was served from compute queues' versions (draft 1g (i), "Check at
/// the graphics reader's commit"), the first reason to re-record it (None: every one passes):
/// - the version's queue state was not refused (`bad` 0), else VersionRefused, "state refused";
/// - its batch sequence is known (`seq` not 0), else VersionRefused, "no date";
/// - the write history reaches back to its `p0`, else VersionRefused, "history pruned";
/// - its inputs (less what it read through other versions) have no history entry from `p0` on, else
///   VersionRefused, "inputs written";
/// - no write of its batch after the dispatch (its position log) and no history entry of a later batch
///   (a sequence above its own, any queue, a CP effect or a CPU write of the committer) overlaps the
///   ranges the piece was served, else VersionEnded.
pub(super) fn check_foreign(vreads: &[VRead]) -> Option<Rerecord> {
    let mark = exec::hist_mark();
    let mut hist: Vec<(&Ranges, u64)> = Vec::new();
    for r in vreads {
        let Some(v) = &r.foreign else { continue };
        FC[FC_CHECKED].fetch_add(1, Ordering::Relaxed);
        if v.bad.load(Ordering::Relaxed) != 0 {
            FC[FC_STATE].fetch_add(1, Ordering::Relaxed);
            return Some(Rerecord::VersionRefused);
        }
        let seq = v.seq.load(Ordering::Acquire);
        if seq == 0 {
            FC[FC_NO_DATE].fetch_add(1, Ordering::Relaxed);
            return Some(Rerecord::VersionRefused);
        }
        if v.p0 < mark {
            FC[FC_PRUNED].fetch_add(1, Ordering::Relaxed);
            return Some(Rerecord::VersionRefused);
        }
        let mut inp = Ranges::new();
        for &(a, n) in &v.inputs {
            inp.insert(a, n);
        }
        for &(lo, hi) in &v.through_r {
            inp.remove(lo, hi - lo);
        }
        if !inp.is_empty() && exec::hist_hit(&inp, v.p0).is_some() {
            FC[FC_INPUTS].fetch_add(1, Ordering::Relaxed);
            return Some(Rerecord::VersionRefused);
        }
        if super::super::flightrec::lock_c2_k(&v.wr, super::super::flightrec::L_CPLAN).iter().any(|&(a, n)| r.ranges.overlaps(a, n)) {
            FC[FC_ENDED].fetch_add(1, Ordering::Relaxed);
            return Some(Rerecord::VersionEnded);
        }
        hist.push((&r.ranges, seq));
    }
    if exec::hist_ended(&hist).is_some() {
        FC[FC_ENDED].fetch_add(1, Ordering::Relaxed);
        return Some(Rerecord::VersionEnded);
    }
    None
}

thread_local! {
    /// The queue, submission and counters of the compute command processor on this thread.
    static TL: RefCell<Option<(u32, u64, Arc<QC>)>> = const { RefCell::new(None) };
    /// The packet that command processor is at.
    static PKT: Cell<u64> = const { Cell::new(0) };
}

/// Whether compute queues are planned now: `tune core2_cplan` is on and the core2 committer runs.
#[inline]
pub fn wanted() -> bool {
    super::super::tune::core2() != 0 && super::super::tune::core2_cplan() != 0 && super::copy::RUNNING.load(Ordering::Relaxed)
}

/// The packet the compute command processor on this thread is at (`Cp::packet`).
#[inline]
pub fn set_packet(at: u64) {
    PKT.with(|c| c.set(at));
}

fn queue_of<'a>(sh: &'a mut Shared, id: u32) -> &'a mut QShared {
    if let Some(i) = sh.queues.iter().position(|q| q.id == id) {
        return &mut sh.queues[i];
    }
    sh.queues.push(QShared {
        id,
        name: format!("gpu-acb{id:#x}"),
        c: Arc::new(QC::new()),
        inbox: BTreeMap::new(),
        restart: None,
        jumped: false,
        need_start: true,
        reached: 0,
        planned_max: 0,
        subs: VecDeque::new(),
        labels: VecDeque::new(),
        first_n: 0,
        next_n: 0,
        by_addr: HashMap::new(),
    });
    sh.queues.last_mut().unwrap()
}

fn start() {
    if let Err(e) = crate::thread::spawn_host("gpu-cplan", 8 << 20, Box::new(run)) {
        crate::warn!("gpu: the compute planner thread could not be started: {e}");
    }
}

/// The title queued submission `index` of compute queue `queue` (the submit path, `wanted()`).
pub fn feed(queue: u32, index: u64, bufs: Vec<(u64, u32)>) {
    STARTED.call_once(start);
    {
        let mut g = SH.lock();
        let q = queue_of(&mut g, queue);
        if q.inbox.len() > INBOX_MAX {
            q.inbox.clear();
        }
        q.inbox.entry(index).or_insert(bufs);
    }
    CV.notify_all();
}

/// The compute queue's state was set from a saved one: the chain is wrong.
pub fn state_jumped(queue: u32) {
    let mut g = SH.lock();
    if let Some(q) = g.queues.iter_mut().find(|q| q.id == queue) {
        q.jumped = true;
    }
}

/// What `reached` found of the submission in the plan.
enum Found {
    /// The plan has it: its start state and the buffers' hashes.
    Plan(Arc<WalkState>, Vec<(u64, u32, u64)>),
    /// It does not (yet): the plan starts here.
    Start,
    Nothing,
}

/// The command processor of compute queue `queue` reaches submission `index` (before it runs it).
/// A submission the plan has: its state and command words are checked, a difference refuses the
/// versions of it and of the later ones and the plan starts again here. A submission the plan does
/// not have yet: the plan starts here from this state.
pub fn reached(queue: u32, index: u64, cp: &Cp) {
    let found = {
        let mut g = SH.lock();
        let q = queue_of(&mut g, queue);
        q.reached = index;
        TL.with(|t| {
            let mut t = t.borrow_mut();
            if t.as_ref().is_some_and(|x| x.0 == queue) {
                t.as_mut().unwrap().1 = index;
            } else {
                *t = Some((queue, index, q.c.clone()));
            }
        });
        match q.subs.iter().find(|s| s.index == index) {
            Some(s) => Found::Plan(s.start.clone(), s.chk.clone()),
            None if index > q.planned_max || q.need_start => Found::Start,
            None => Found::Nothing,
        }
    };
    match found {
        Found::Nothing => {}
        Found::Start => {
            // (Not planned: the plan starts here, from the state this command processor is in.)
            let st = Arc::new(cp.walk_start());
            {
                let mut g = SH.lock();
                let q = queue_of(&mut g, queue);
                if q.restart.as_ref().is_none_or(|r| r.0 < index) {
                    q.restart = Some((index, st));
                }
            }
            CV.notify_all();
        }
        Found::Plan(start, chk) => {
            let state_bad = cp.core2_state_diff(&start).is_some();
            let buf_bad = !state_bad && chk.iter().any(|&(a, dw, h)| Cp::core2_hash_range(a, dw) != h);
            if !state_bad && !buf_bad {
                return;
            }
            let st = Arc::new(cp.walk_start());
            {
                let mut g = SH.lock();
                let q = queue_of(&mut g, queue);
                q.c.add(if state_bad { Q_MISS_STATE } else { Q_MISS_BUF });
                refuse_from(q, index, if state_bad { BAD_STATE } else { BAD_BUFFER });
                q.restart = Some((index, st));
                q.planned_max = index.saturating_sub(1);
            }
            CV.notify_all();
        }
    }
}

/// Refuses the versions of submissions `from` on and takes them out of the plan; their buffers go
/// back to the inbox, their label records go.
fn refuse_from(q: &mut QShared, from: u64, why: u8) {
    while q.subs.back().is_some_and(|s| s.index >= from) {
        let s = q.subs.pop_back().unwrap();
        for v in &s.versions {
            v.bad.store(why, Ordering::Relaxed);
        }
        idx_remove(q.id, &s.versions);
        q.inbox.entry(s.index).or_insert(s.bufs);
    }
    while q.labels.back().is_some_and(|l| l.sub >= from) {
        let l = q.labels.pop_back().unwrap();
        if let Some(v) = q.by_addr.get_mut(&l.addr) {
            v.pop_back();
        }
        q.next_n = l.n;
    }
}

fn idx_remove(queue: u32, vs: &[Arc<CVersion>]) {
    if vs.is_empty() {
        return;
    }
    if let Some(m) = IDX.write().as_mut() {
        for v in vs {
            m.remove(&(queue, v.sub, v.pos));
        }
    }
}

/// The version of the dispatch the compute command processor on this thread is at (`reached`
/// set its submission, `Cp::packet` its packet); its queue's counters.
pub fn version_here() -> Option<(Arc<CVersion>, Arc<QC>)> {
    let (q, sub, c) = TL.with(|t| t.borrow().as_ref().map(|x| (x.0, x.1, x.2.clone())))?;
    let at = PKT.with(|c| c.get());
    let v = IDX.read().as_ref()?.get(&(q, sub, at))?.clone()?;
    Some((v, c))
}

/// The packet the compute command processor on this thread is at (`set_packet`).
#[inline]
pub fn packet() -> u64 {
    PKT.with(|c| c.get())
}

/// A batch of a compute executor was pushed with sequence `seq` (T10, the push sites in `exec`):
/// `pkts` are the (queue, submission, packet) of its dispatches a plan versioned, `log` the writes it
/// noted from the first of them on, in order (packet, address, bytes; a zero-length entry marks a
/// versioned dispatch). Each version found is dated with `seq`, and keeps the writes noted after its
/// mark over its destination (the batch may call buffers at lower addresses: the order is the log's,
/// not the packet address's). A batch that is dropped is not dated.
pub fn date(pkts: &[(u32, u64, u64)], log: &[(u64, u64, u64)], seq: u64) {
    let g = IDX.read();
    let Some(m) = g.as_ref() else { return };
    for &(q, sub, pos) in pkts {
        let Some(Some(v)) = m.get(&(q, sub, pos)) else { continue };
        let (lo, hi) = (v.dst.0, v.dst.0 + v.dst.1);
        let from = log.iter().position(|l| l.0 == pos && l.1 == 0 && l.2 == 0).map_or(log.len(), |k| k + 1);
        *v.wr.lock() = log[from..].iter().filter(|l| l.2 != 0 && l.1 < hi && lo < l.1 + l.2).map(|l| (l.1, l.2)).collect();
        v.seq.store(seq, Ordering::Release);
    }
}

/// Whether this thread is a compute command processor `cplan` follows (a cheap test for the
/// executor's dispatch).
#[inline]
pub fn here() -> bool {
    TL.with(|t| t.borrow().is_some()) && wanted()
}

/// The compute executor's own evaluation of the dispatch (`version_here` found its version): the
/// destination and words it made, or None when it made none. Compared with the version and counted.
pub fn note_exec(v: &CVersion, c: &QC, got: Option<(u64, Vec<u32>)>) {
    if v.bad.load(Ordering::Relaxed) != 0 {
        // (Refused when its command processor reached the submission: counted as a miss, not compared.)
        return;
    }
    match got {
        None => c.add(Q_NONE),
        Some((base, words)) if base == v.dst.0 && words[..] == v.words[..] => {
            c.add(Q_AGREE);
        }
        Some((base, words)) => {
            c.add(Q_DIFFER);
            // (Never served from now on, and the reader's commit refuses it: the title wrote an
            // input after the plan evaluated it, which the write history does not hold. This runs
            // before the batch is dated, so the commit check sees it.)
            let _ = v.bad.compare_exchange(0, BAD_DIFFER, Ordering::Relaxed, Ordering::Relaxed);
            if LOGGED.fetch_add(1, Ordering::Relaxed) < 20 {
                let d = words.iter().zip(v.words.iter()).position(|(a, b)| a != b).unwrap_or(0);
                crate::info!(
                    "core2: compute copy version at {:#x} (queue {:#x}, submission {}, dispatch {:#x}) differs from the executor's at {:#x}: {} against {} words, first difference at word {d}",
                    v.dst.0,
                    v.queue,
                    v.sub,
                    v.pos,
                    base,
                    v.words.len(),
                    words.len()
                );
            }
        }
    }
}

/// The cover counter (`copy::match_version` on a compute thread): the destination of the version of
/// the dispatch this thread is at, when it starts inside [a, a + n).
pub fn match_here(a: u64, n: u64) -> Option<(u64, u64)> {
    if !here() {
        return None;
    }
    let (v, _) = version_here()?;
    (v.dst.0 >= a && v.dst.0 < a + n).then_some(v.dst)
}

/// The versions planned before the first label write of a compute queue's plan that meets a wait
/// (draft 1g (i)): the graphics planner asks at a wait that is not W1. The label writes a queue
/// has still to make are looked at (those of the submissions its command processor has not passed);
/// the first queue with such a write answers, with the versions live at it. None: no plan writes a
/// value that meets the wait (counted). `wide`: a 64-bit wait.
pub fn versions_before_label(addr: u64, func: u32, reference: u64, mask: u64, wide: bool) -> Option<Vec<Arc<CVersion>>> {
    let (r, skipped) = lookup(addr, func, reference, mask, wide);
    match &r {
        Some(v) => {
            GW[0].fetch_add(1, Ordering::Relaxed);
            GW[1].fetch_add(v.len() as u64, Ordering::Relaxed);
        }
        None => {
            GW[2].fetch_add(1, Ordering::Relaxed);
            REACH[if skipped { 4 } else { 6 }].fetch_add(1, Ordering::Relaxed);
        }
    }
    r
}

/// The same question at claim time: a hold lifted, and each W3, W4 and W5 wait of its piece is asked
/// again (the compute submission that writes its label may have been fed since the piece was planned).
/// Counted apart.
pub fn versions_at_claim(addr: u64, func: u32, reference: u64, mask: u64, wide: bool) -> Option<Vec<Arc<CVersion>>> {
    let (r, skipped) = lookup(addr, func, reference, mask, wide);
    match &r {
        Some(v) => {
            GW[3].fetch_add(1, Ordering::Relaxed);
            GW[4].fetch_add(v.len() as u64, Ordering::Relaxed);
        }
        None => {
            GW[5].fetch_add(1, Ordering::Relaxed);
            REACH[if skipped { 5 } else { 7 }].fetch_add(1, Ordering::Relaxed);
        }
    }
    r
}

/// The versions of the first label that meets the wait, and whether a label at the address was
/// skipped as already reached (only counted; it is the answer's None case that reads it).
fn lookup(addr: u64, func: u32, reference: u64, mask: u64, wide: bool) -> (Option<Vec<Arc<CVersion>>>, bool) {
    let g = SH.lock();
    let mut skipped = false;
    for q in g.queues.iter() {
        let Some(list) = q.by_addr.get(&addr) else { continue };
        for &n in list.iter() {
            let Some(l) = n.checked_sub(q.first_n).and_then(|k| q.labels.get(k as usize)) else { continue };
            if l.sub < q.reached {
                skipped = true;
                continue;
            }
            if (wide && l.bytes != 8) || !Cp::core2_meets(wide, func, l.value, mask, reference) {
                continue;
            }
            return (Some(l.vers.to_vec()), skipped);
        }
    }
    (None, skipped)
}

/// `profile reset`.
pub fn reset() {
    for x in GW.iter().chain(REACH.iter()) {
        x.store(0, Ordering::Relaxed);
    }
    BUSY_NS.store(0, Ordering::Relaxed);
    for x in FC.iter() {
        x.store(0, Ordering::Relaxed);
    }
    STOPS.lock().clear();
    for q in SH.lock().queues.iter() {
        for x in q.c.c.iter() {
            x.store(0, Ordering::Relaxed);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// The plan thread.

/// A copy version the plan holds for later copies to read through, or a refused one.
struct Live {
    id: u64,
    dst: (u64, u64),
    /// None: refused (no words).
    words: Option<Arc<Vec<u32>>>,
    unsure: bool,
    ver: Option<Arc<CVersion>>,
}

/// What the plan thread keeps of a queue (only it touches this).
struct Priv {
    /// The chain's state: the state the next submission starts from. None: it needs a start.
    w: Option<WalkState>,
    next: u64,
    live: Vec<Live>,
    snap: Option<Arc<[Arc<CVersion>]>>,
    memo: HashMap<(u64, u64), bool>,
}

fn run() {
    crate::log::set_thread_name("gpu-cplan");
    let mut privs: HashMap<u32, Priv> = HashMap::new();
    loop {
        super::super::prio::apply();
        if !cycle(&mut privs) {
            let mut g = SH.lock();
            CV.wait_for(&mut g, Duration::from_millis(2));
        }
    }
}

fn cycle(privs: &mut HashMap<u32, Priv>) -> bool {
    if !wanted() {
        return false;
    }
    let ids: Vec<u32> = SH.lock().queues.iter().map(|q| q.id).collect();
    let mut worked = false;
    for id in ids {
        for _ in 0..8 {
            if !plan_queue(privs, id) {
                break;
            }
            worked = true;
        }
    }
    worked
}

/// Plans the next submission of queue `id`: true when it planned one.
fn plan_queue(privs: &mut HashMap<u32, Priv>, id: u32) -> bool {
    let pv = privs.entry(id).or_insert_with(|| Priv { w: None, next: 0, live: Vec::new(), snap: None, memo: HashMap::new() });
    let (index, bufs, start, c) = {
        let mut g = SH.lock();
        let q = queue_of(&mut g, id);
        if std::mem::take(&mut q.jumped) {
            pv.w = None;
            pv.live.clear();
            pv.snap = None;
            q.need_start = true;
        }
        let mut start: Option<Arc<WalkState>> = None;
        if let Some((j, st)) = q.restart.take() {
            pv.live.clear();
            pv.snap = None;
            pv.next = j;
            if q.inbox.contains_key(&j) {
                pv.w = Some((*st).clone());
                q.need_start = false;
                start = Some(st);
            } else {
                // (Not fed: wait for the next submission its command processor reaches.)
                pv.w = None;
                q.need_start = true;
            }
        }
        if pv.w.is_none() {
            q.need_start = true;
            return false;
        }
        // (A number the title never fed, a control entry of the queue: passed once its command
        // processor has gone by it.)
        while !q.inbox.contains_key(&pv.next) && q.reached > pv.next && q.inbox.range(pv.next + 1..).next().is_some() {
            pv.next += 1;
        }
        let Some(bufs) = q.inbox.get(&pv.next).cloned() else { return false };
        let start = start.unwrap_or_else(|| Arc::new(pv.w.clone().unwrap()));
        (pv.next, bufs, start, q.c.clone())
    };
    let t = Instant::now();
    let mut w = pv.w.take().unwrap();
    let mut wk = Walker { pv: &mut *pv, c: &c, qid: id, index, depth: 0, req: None, stop: None, versions: Vec::new(), labels: Vec::new(), chk: Vec::new() };
    let mut ok = true;
    for &(addr, size) in bufs.iter() {
        if !wk.walk_buffer(&mut w, addr, size) {
            ok = false;
            break;
        }
    }
    let (versions, labels, chk) = (wk.versions, wk.labels, wk.chk);
    c.add(Q_SUBS);
    {
        let mut g = SH.lock();
        let q = queue_of(&mut g, id);
        if q.restart.is_some() || q.jumped {
            // (The command processor gave a newer start meanwhile: this plan is void.)
            for v in &versions {
                v.bad.store(BAD_STATE, Ordering::Relaxed);
            }
            return true;
        }
        q.inbox.remove(&index);
        q.planned_max = q.planned_max.max(index);
        if !versions.is_empty() {
            let mut m = IDX.write();
            let m = m.get_or_insert_with(HashMap::new);
            for v in &versions {
                match m.entry((id, v.sub, v.pos)) {
                    std::collections::hash_map::Entry::Vacant(e) => {
                        e.insert(Some(v.clone()));
                    }
                    std::collections::hash_map::Entry::Occupied(mut e) => {
                        e.insert(None);
                    }
                }
            }
        }
        for (addr, value, bytes, vers) in labels {
            let n = q.next_n;
            q.next_n += 1;
            q.labels.push_back(LabelRec { n, addr, value, bytes, sub: index, vers });
            q.by_addr.entry(addr).or_default().push_back(n);
        }
        q.subs.push_back(SubInfo { index, start, bufs, chk, versions });
        while q.subs.len() > SUBS_MAX {
            let s = q.subs.pop_front().unwrap();
            idx_remove(id, &s.versions);
        }
        while q.labels.len() > LABELS_MAX || q.labels.front().is_some_and(|l| q.subs.front().is_some_and(|s| l.sub < s.index)) {
            let l = q.labels.pop_front().unwrap();
            if let Some(v) = q.by_addr.get_mut(&l.addr) {
                v.pop_front();
                if v.is_empty() {
                    q.by_addr.remove(&l.addr);
                }
            }
            q.first_n = l.n + 1;
        }
        if ok {
            pv.w = Some(w);
            pv.next = index + 1;
        } else {
            // (The plan ends until the next submission its command processor reaches.)
            pv.w = None;
            q.need_start = true;
        }
    }
    BUSY_NS.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
    true
}

/// An INDIRECT_BUFFER packet the walk stopped at.
struct Ib {
    target: u64,
    size: u32,
    chain: bool,
    next: u64,
}

/// One submission's walk.
struct Walker<'a> {
    pv: &'a mut Priv,
    c: &'a QC,
    qid: u32,
    index: u64,
    depth: u32,
    req: Option<Ib>,
    stop: Option<String>,
    versions: Vec<Arc<CVersion>>,
    /// Label writes in order: address, value, bytes, the versions live at it.
    labels: Vec<(u64, u64, u8, Arc<[Arc<CVersion>]>)>,
    chk: Vec<(u64, u32, u64)>,
}

fn note_stop(why: &str) {
    *STOPS.lock().entry(why.to_string()).or_default() += 1;
}

impl Walker<'_> {
    /// Walks one command buffer (and the buffers it calls). False: the walk stopped (counted).
    fn walk_buffer(&mut self, w: &mut WalkState, addr: u64, size: u32) -> bool {
        self.chk.push((addr, size, Cp::core2_hash_range(addr, size)));
        let (mut addr, mut size) = (addr, size);
        let mut from = addr;
        loop {
            match Cp::core2_walk(w, addr, size, from, self) {
                WalkEnd::End => return true,
                WalkEnd::Bad(why, _) => {
                    note_stop(why);
                    return false;
                }
                WalkEnd::Stopped(_) => {
                    if self.stop.is_some() {
                        return false;
                    }
                    let Some(ib) = self.req.take() else {
                        self.stop_with("walk stopped");
                        return false;
                    };
                    if ib.chain {
                        addr = ib.target;
                        size = ib.size;
                        from = ib.target;
                        self.chk.push((addr, size, Cp::core2_hash_range(addr, size)));
                        continue;
                    }
                    if ib.size > 0 {
                        self.depth += 1;
                        let r = self.walk_buffer(w, ib.target, ib.size);
                        self.depth -= 1;
                        if !r {
                            return false;
                        }
                    }
                    from = ib.next;
                }
            }
        }
    }

    fn stop_with(&mut self, why: &str) -> Step {
        note_stop(why);
        self.stop = Some(why.to_string());
        Step::Stop
    }

    fn snapshot(&mut self) -> Arc<[Arc<CVersion>]> {
        if self.pv.snap.is_none() {
            let v: Vec<Arc<CVersion>> = self.pv.live.iter().filter_map(|l| l.ver.clone()).collect();
            self.pv.snap = Some(v.into());
        }
        self.pv.snap.clone().unwrap()
    }

    /// A dispatch of the walk whose copy is evaluated: `indirect` dispatches make no version (the
    /// groups are on the card; the copy is refused with the reason "indirect", its destination ends
    /// the versions over it). Not the copy kernel: other GPU work, which makes the versions unsure.
    fn eval(&mut self, w: &WalkState, at: u64, groups: [u32; 3], indirect: bool) {
        let (hit_ref, hit_unsure, through) = (Cell::new(false), Cell::new(false), RefCell::new(Vec::<u64>::new()));
        let through_r = RefCell::new(Vec::<(u64, u64)>::new());
        let pv = &mut *self.pv;
        let r = {
            let live = &pv.live;
            let overlay = |addr: u64, out: &mut [u32]| {
                let end = addr + 4 * out.len() as u64;
                for l in live.iter() {
                    let (b, len) = l.dst;
                    if b >= end || addr >= b + len {
                        continue;
                    }
                    let Some(words) = &l.words else {
                        hit_ref.set(true);
                        continue;
                    };
                    if l.unsure {
                        hit_unsure.set(true);
                    }
                    through.borrow_mut().push(l.id);
                    through_r.borrow_mut().push((addr.max(b), end.min(b + len)));
                    for (k, o) in out.iter_mut().enumerate() {
                        let a = addr + 4 * k as u64;
                        if a >= b && a < b + 4 * words.len() as u64 {
                            *o = words[((a - b) / 4) as usize];
                        }
                    }
                }
            };
            Cp::core2_eval_copy(w, groups, &mut pv.memo, &overlay, &|r| Exec::ranges_busy(r))
        };
        let c = self.c;
        if matches!(r, CopyEval::Not) {
            for l in pv.live.iter_mut() {
                l.unsure = true;
            }
            return;
        }
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        match r {
            CopyEval::Not => return,
            CopyEval::Made { dst, words, from, .. } => {
                // (The guest ranges the copy read: its control block and source.)
                let inputs = super::super::forward::inputs_ranges(&from).to_vec();
                c.add(Q_EVAL);
                let bytes = 4 * words.len() as u64;
                let mut earlier = Vec::new();
                pv.live.retain(|l| {
                    let hit = l.dst.0 < dst + bytes && dst < l.dst.0 + l.dst.1;
                    if hit {
                        if let Some(wd) = &l.words {
                            earlier.push(wd.clone());
                        }
                    }
                    !hit
                });
                pv.snap = None;
                if indirect {
                    c.add(Q_REF_INDIRECT);
                    pv.live.push(Live { id, dst: (dst, bytes), words: None, unsure: false, ver: None });
                } else if hit_ref.get() || hit_unsure.get() {
                    c.add(if hit_ref.get() { Q_REF_THROUGH_REF } else { Q_REF_THROUGH_UNSURE });
                    pv.live.push(Live { id, dst: (dst, bytes), words: None, unsure: false, ver: None });
                } else {
                    let through = through.into_inner();
                    if !through.is_empty() {
                        c.add(Q_THROUGH);
                    }
                    c.add(Q_MADE);
                    DSTS.lock().insert(dst, bytes);
                    let words = Arc::new(words);
                    let v = Arc::new(CVersion {
                        queue: self.qid,
                        sub: self.index,
                        id,
                        pos: at,
                        p0: super::super::exec::next_seq(),
                        dst: (dst, bytes),
                        words: words.clone(),
                        old: Cp::core2_read_words(dst, words.len()).map(Arc::new),
                        earlier,
                        inputs,
                        through,
                        through_r: through_r.into_inner(),
                        bad: AtomicU8::new(0),
                        seq: AtomicU64::new(0),
                        wr: Mutex::new(Vec::new()),
                    });
                    pv.live.push(Live { id, dst: v.dst, words: Some(words), unsure: false, ver: Some(v.clone()) });
                    self.versions.push(v);
                }
            }
            CopyEval::Refused { busy, dst } => {
                c.add(Q_EVAL);
                c.add(if indirect {
                    Q_REF_INDIRECT
                } else if busy {
                    Q_REF_BUSY
                } else {
                    Q_REF_SHAPE
                });
                if let Some((d, bytes)) = dst {
                    pv.live.retain(|l| !(l.dst.0 < d + bytes && d < l.dst.0 + l.dst.1));
                    pv.snap = None;
                    pv.live.push(Live { id, dst: (d, bytes), words: None, unsure: false, ver: None });
                }
            }
        }
        if pv.live.len() > LIVE_MAX {
            pv.live.remove(0);
            pv.snap = None;
        }
    }
}

impl WalkSink for Walker<'_> {
    fn before(&mut self, pkt: &WalkPkt, p: &dyn Fn(u64) -> u32, w: &mut WalkState) -> Step {
        let (opc, n, at) = (pkt.opcode, pkt.n, pkt.at);
        match opc {
            op::NOP if n >= 2 && p(0) == DS_MAGIC => match p(1) {
                // (The compute command processor clears its SH registers, `Cp::private`.)
                pop::ACB_RESET => {
                    Cp::core2_walk_acb_reset(w);
                    return Step::Done;
                }
                pop::BRANCH => return self.stop_with("BRANCH"),
                pop::FLIP => return self.stop_with("FLIP"),
                _ => {}
            },
            op::INDIRECT_BUFFER => {
                let target = cp::addr64(p(0) & !3, p(1));
                let c = p(2);
                let size = c & 0xF_FFFF;
                if self.depth > 6 {
                    return self.stop_with("INDIRECT_BUFFER nested too deep");
                }
                if size > 0 && !Cp::core2_readable(target, 4 * size as u64) {
                    return self.stop_with("INDIRECT_BUFFER not mapped");
                }
                self.req = Some(Ib { target, size, chain: c & (1 << 20) != 0, next: pkt.next });
                return Step::Stop;
            }
            op::COND_EXEC => return self.stop_with("COND_EXEC"),
            op::REWIND => return self.stop_with("REWIND"),
            op::COPY_DATA if (p(0) >> 8) & 0xF == 0 => return self.stop_with("COPY_DATA to a register"),
            op::WRITE_DATA if (p(0) >> 8) & 0xF == 0 => {
                Cp::core2_walk_write_regs(w, n, p);
                return Step::Done;
            }
            op::DISPATCH_DIRECT => {
                if let Some(groups) = Cp::core2_dispatch_groups(w, p) {
                    self.eval(w, at, groups, false);
                }
            }
            op::DISPATCH_INDIRECT => {
                // (The group counts are on the card: a copy is refused, "indirect".)
                self.eval(w, at, [1 << 20, 1, 1], true);
            }
            _ if cp::is_command(opc) => {
                // (Other GPU work: a version may no longer hold what it was.)
                for l in self.pv.live.iter_mut() {
                    l.unsure = true;
                }
            }
            _ => {}
        }
        Step::Go
    }

    fn after(&mut self, _pkt: &WalkPkt, w: &mut WalkState, _reads: Vec<(u64, u32)>) {
        if w.labels.is_empty() {
            return;
        }
        let labels = std::mem::take(&mut w.labels);
        for (a, v, bytes) in labels {
            // (A timestamp, 0 bytes: its value is not known.)
            if bytes != 0 {
                let snap = self.snapshot();
                self.labels.push((a, v, bytes, snap));
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// The report.

/// The `core2 copy (queue ...)` lines and the `core2 cplan:` line (empty while nothing was counted).
pub fn report(flips: f64) -> String {
    let g = SH.lock();
    let stops: Vec<(String, u64)> = STOPS.lock().iter().map(|(k, v)| (k.clone(), *v)).collect();
    let gw: Vec<u64> = GW.iter().map(|x| x.load(Ordering::Relaxed)).collect();
    let busy = BUSY_NS.load(Ordering::Relaxed);
    let any = g.queues.iter().any(|q| q.c.c.iter().any(|x| x.load(Ordering::Relaxed) != 0));
    let fc: Vec<u64> = FC.iter().map(|x| x.load(Ordering::Relaxed)).collect();
    if !any && stops.is_empty() && gw.iter().all(|&x| x == 0) && busy == 0 && fc.iter().all(|&x| x == 0) {
        return String::new();
    }
    let per = |n: u64| n as f64 / flips;
    let mut s = String::new();
    for q in g.queues.iter().filter(|q| q.c.c.iter().any(|x| x.load(Ordering::Relaxed) != 0)) {
        let c = &q.c;
        s.push_str(&format!(
            "    core2 copy (queue {}): a flip: copies evaluated {:.1}, versions made {:.1} (read through another version {:.1}), refused by reason (shape {:.1}, inputs still written {:.1}, read through a refused version {:.1}, read through after other GPU work {:.1}, indirect {:.1}), against the executor: agree {:.1}, differ {}, none made by the executor {:.1}\n",
            q.name,
            per(c.get(Q_EVAL)),
            per(c.get(Q_MADE)),
            per(c.get(Q_THROUGH)),
            per(c.get(Q_REF_SHAPE)),
            per(c.get(Q_REF_BUSY)),
            per(c.get(Q_REF_THROUGH_REF)),
            per(c.get(Q_REF_THROUGH_UNSURE)),
            per(c.get(Q_REF_INDIRECT)),
            per(c.get(Q_AGREE)),
            c.get(Q_DIFFER),
            per(c.get(Q_NONE)),
        ));
    }
    let misses: Vec<String> = g
        .queues
        .iter()
        .filter(|q| q.c.get(Q_SUBS) != 0)
        .map(|q| format!("{} {:.2} (state {}, command words {}; submissions planned a flip {:.1})", q.name, per(q.c.get(Q_MISS_STATE) + q.c.get(Q_MISS_BUF)), q.c.get(Q_MISS_STATE), q.c.get(Q_MISS_BUF), per(q.c.get(Q_SUBS))))
        .collect();
    let stops: Vec<String> = stops.iter().map(|(k, v)| format!("{k} {:.2}", per(*v))).collect();
    s.push_str(&format!(
        "    core2 cplan: compute walk misses a flip, per queue: {}; compute plan stops a flip by packet: {}; graphics waits matched at plan time {:.1} (mean versions {:.1}) / at claim time {:.1} (mean versions {:.1}) / not matched at plan time {:.1}, at claim time {:.1}, a flip; cplan busy {:.2} ms a flip\n",
        if misses.is_empty() { "none".to_string() } else { misses.join(", ") },
        if stops.is_empty() { "none".to_string() } else { stops.join(", ") },
        per(gw[0]),
        if gw[0] == 0 { 0.0 } else { gw[1] as f64 / gw[0] as f64 },
        per(gw[3]),
        if gw[3] == 0 { 0.0 } else { gw[4] as f64 / gw[3] as f64 },
        per(gw[2]),
        per(gw[5]),
        busy as f64 / 1e6 / flips
    ));
    let rc: Vec<u64> = REACH.iter().map(|x| x.load(Ordering::Relaxed)).collect();
    let mean = |a: u64, b: u64| if b == 0 { 0.0 } else { a as f64 / b as f64 };
    s.push_str(&format!(
        "    core2 cplan check: foreign VersionRefused a flip by cause (no date {:.2}, state refused {:.2}, inputs written {:.2}, history pruned {:.2}); foreign VersionEnded a flip {:.2}; foreign reads checked at commit a flip {:.1}\n",
        per(fc[FC_NO_DATE]),
        per(fc[FC_STATE]),
        per(fc[FC_INPUTS]),
        per(fc[FC_PRUNED]),
        per(fc[FC_ENDED]),
        per(fc[FC_CHECKED])
    ));
    s.push_str(&format!(
        "    core2 cplan reach: claims with a foreign set a flip {:.1} (mean set size {:.1}); reads with a foreign candidate a flip {:.1} (hidden for bad {:.1}); waits not matched a flip: label already reached at plan time {:.1}, at claim time {:.1}; no label at plan time {:.1}, at claim time {:.1}
",
        per(rc[0]),
        mean(rc[1], rc[0]),
        per(rc[2]),
        per(rc[3]),
        per(rc[4]),
        per(rc[5]),
        per(rc[6]),
        per(rc[7])
    ));
    s
}
