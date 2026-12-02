//! The scout decoder (plan-sonnet.md stage 4a, `tune ingest_scout`): one thread, `gpu-scout`, with
//! its own `Cp` built as a graphics planner. It walks the graphics queue's title submissions as
//! the title queues them, follows the register state, and at every place the graphics command
//! processor would plan a run it files the plan the command processor would make (`Cp::
//! plan_scan`, and for a split run `Cp::plan_chunks`). The command processor looks the plan up at
//! `Cp::plan_ahead` and `Cp::par_plan` and uses it only after the checks of `Cp::scout_find`.
//!
//! Modes: 0 off (no thread; one relaxed load at each site), 1 census (the plans are filed and
//! checked, the command processor plans itself and uses its own), 2 on, 3 check (as 1, with a full
//! compare of every plan that passed every check).
//!
//! Locks, all leaves (nobody takes one while holding another): `INBOX` (the title's submit thread
//! and the scout), `TABLE` (the scout; the command processor `try_lock`s), `PUB` (the command
//! processor `try_lock`s; the scout), `COSTS` (likewise). The scout never takes a queue's
//! `pending` lock, and the command processor never waits for the scout.

use super::cp;
use parking_lot::Mutex;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

// Counters (`CNT`), by index.
pub(super) const C_PLAN_SPLIT: usize = 0;
pub(super) const C_PLAN_SCAN: usize = 1;
pub(super) const C_PLAN_SPEC: usize = 2;
pub(super) const C_LOOKUP: usize = 3;
pub(super) const C_READY: usize = 4;
pub(super) const C_NOT_ELIG: usize = 5;
pub(super) const C_MISS_NOTYET: usize = 6;
pub(super) const C_MISS_BROKEN: usize = 7;
pub(super) const C_MISS_NOENT: usize = 8;
pub(super) const C_MISS_BUSY: usize = 9;
pub(super) const C_USED: usize = 10;
pub(super) const C_ELIG_SPLIT: usize = 11;
pub(super) const C_ELIG_READY: usize = 12;
pub(super) const C_LEAD_ELIG: usize = 13;
pub(super) const C_LEAD_READY: usize = 14;
pub(super) const C_CMP_SCAN: usize = 15;
pub(super) const C_EQ_SCAN: usize = 16;
pub(super) const C_CMP_CH: usize = 17;
pub(super) const C_EQ_CH: usize = 18;
pub(super) const C_DIFF_SCAN: usize = 19;
pub(super) const C_DIFF_CH: usize = 20;
pub(super) const C_SPLIT_DIFF: usize = 21;
pub(super) const C_STATE_SGPR: usize = 22;
pub(super) const C_EXACT: usize = 23;
pub(super) const C_DRIFT: usize = 24;
pub(super) const C_JUMP: usize = 25;
pub(super) const C_PUBLISHED: usize = 26;
pub(super) const C_PUB_BUSY: usize = 27;
pub(super) const C_CAP: usize = 28;
pub(super) const C_TABLE_MAX: usize = 29;
pub(super) const C_TABLE_BYTES_MAX: usize = 30;
/// Modes 1 and 3: plans not compared, the label of their end wait released after the take check.
pub(super) const C_LATE_REL: usize = 31;
/// Plans not filed: a wait of the run reads a label a timestamp of the run writes.
pub(super) const C_TS_LABEL: usize = 32;
const N_COUNTERS: usize = 33;

// Nanosecond sums (`NS`), by index.
pub(super) const NS_HASH: usize = 0;
pub(super) const NS_CHECK: usize = 1;
pub(super) const NS_PUBLISH: usize = 2;
pub(super) const NS_REPLACEABLE: usize = 3;
const NS_BUSY: usize = 4;
const N_NS: usize = 5;

// Rejections (`REJ`), by cause; each split by whether a label wait before the plan was not
// released when it was made (speculative: index * 2 + 1).
pub(super) const R_END: usize = 0;
pub(super) const R_CONFIG: usize = 1;
pub(super) const R_STATE: usize = 2;
pub(super) const R_PASSED: usize = 3;
pub(super) const R_ENDWAIT: usize = 4;
pub(super) const R_BYTES: usize = 5;
pub(super) const R_READS: usize = 6;
/// Mode 2: a plan kept from `plan_ahead` whose end wait passes at its use in `par_plan`.
pub(super) const R_ENDWAIT_USE: usize = 7;
const REJ_NAMES: [&str; 8] = ["end", "config", "start state", "passed wait not met", "end wait passes now", "bytes changed", "walk reads changed", "end wait passes at use"];

static CNT: [AtomicU64; N_COUNTERS] = [const { AtomicU64::new(0) }; N_COUNTERS];
static NS: [AtomicU64; N_NS] = [const { AtomicU64::new(0) }; N_NS];
static REJ: [AtomicU64; 2 * REJ_NAMES.len()] = [const { AtomicU64::new(0) }; 2 * REJ_NAMES.len()];
/// Walk breaks by cause.
static BREAKS: Mutex<BTreeMap<&'static str, u64>> = Mutex::new(BTreeMap::new());
/// The scout thread's cycles so far (its own counter, stored by it).
static CPU_CYCLES: AtomicU64 = AtomicU64::new(0);
/// `FRAMES` and the scout's cycles at the last `reset`.
static BASE_FRAMES: AtomicU64 = AtomicU64::new(0);
static BASE_CYCLES: AtomicU64 = AtomicU64::new(0);
/// Differences logged (`log_ok`).
static DIFFS_LOGGED: AtomicU64 = AtomicU64::new(0);
/// End waits released after the take check logged (`late_log_ok`).
static LATE_LOGGED: AtomicU64 = AtomicU64::new(0);
/// Margins (us, plus 1; 0: empty) of plans found: when the command processor looked them up
/// minus when they were filed.
static MARGINS: [AtomicU32; 4096] = [const { AtomicU32::new(0) }; 4096];
static MARGIN_N: AtomicU64 = AtomicU64::new(0);

pub(super) fn count(i: usize) {
    CNT[i].fetch_add(1, Ordering::Relaxed);
}

pub(super) fn cp_ns(i: usize, d: Duration) {
    NS[i].fetch_add(d.as_nanos() as u64, Ordering::Relaxed);
}

/// The first 20 differences of the check mode are logged.
pub(super) fn log_ok() -> bool {
    DIFFS_LOGGED.fetch_add(1, Ordering::Relaxed) < 20
}

/// The first 5 end waits released after the take check are logged.
pub(super) fn late_log_ok() -> bool {
    LATE_LOGGED.fetch_add(1, Ordering::Relaxed) < 5
}

pub(super) fn note_rej(code: usize, spec: bool) {
    REJ[code * 2 + spec as usize].fetch_add(1, Ordering::Relaxed);
}

/// A plan whose start state differs from the command processor's (`sgpr_only`: only in SGPRs an
/// indirect draw set).
pub(super) fn note_state_reject(spec: bool, sgpr_only: bool) {
    note_rej(R_STATE, spec);
    if sgpr_only {
        count(C_STATE_SGPR);
    }
}

/// A split run's lookup result, once the run is known to split.
pub(super) fn note_split_run(ready: bool, lead_ok: bool, margin_us: u32) {
    count(C_ELIG_SPLIT);
    if ready {
        count(C_ELIG_READY);
        let i = MARGIN_N.fetch_add(1, Ordering::Relaxed) as usize % MARGINS.len();
        MARGINS[i].store(margin_us.saturating_add(1), Ordering::Relaxed);
    }
    if lead_ok {
        count(C_LEAD_ELIG);
        if ready {
            count(C_LEAD_READY);
        }
    }
}

/// Why a lookup found nothing.
#[derive(Clone, Copy)]
pub(super) enum Miss {
    NotYet,
    Broken,
    NoEntry,
    Busy,
}

pub(super) fn note_miss(m: Miss) {
    count(match m {
        Miss::NotYet => C_MISS_NOTYET,
        Miss::Broken => C_MISS_BROKEN,
        Miss::NoEntry => C_MISS_NOENT,
        Miss::Busy => C_MISS_BUSY,
    });
}

// ---------------------------------------------------------------------------------------------
// Shared state.

/// Submissions queued by the title, not yet seen by the scout: (index, command buffers).
struct ScoutSubmission {
    bufs: Vec<(u64, u32)>,
    native: Option<Arc<super::native_pass::span::Submitted>>,
}

static INBOX: Mutex<Vec<(u64, ScoutSubmission)>> = Mutex::new(Vec::new());
static WAKER: OnceLock<crate::thread::Waker> = OnceLock::new();
static PARKED: AtomicBool = AtomicBool::new(false);
static STARTED: OnceLock<()> = OnceLock::new();
/// The title submission the graphics command processor runs (relaxed: a stale value only delays
/// pruning or a publish), the one the scout wants a state at its start of, and the number of
/// state publishes.
static CP_SUB: AtomicU64 = AtomicU64::new(0);
static WANT: AtomicU64 = AtomicU64::new(0);
static PUB_SEQ: AtomicU64 = AtomicU64::new(0);
/// Bumped when the command processor's state is set from a saved one (a replay's restore).
static EPOCH: AtomicU64 = AtomicU64::new(0);
/// Where the scout's walk is (submission, command buffer, address), and whether it has no chain.
static HEAD_SUB: AtomicU64 = AtomicU64::new(0);
static HEAD_BUF: AtomicU64 = AtomicU64::new(0);
static HEAD_ADDR: AtomicU64 = AtomicU64::new(0);
static BROKEN: AtomicBool = AtomicBool::new(true);

/// The command processor's state, published for the scout.
struct Published {
    w: cp::WalkState,
    skip: (u64, u64),
    /// Submission, command buffer and address the walk goes on at (after a flip packet; the
    /// start of a submission's first buffer).
    pos: (u64, usize, u64),
    flip: bool,
    handover_epoch: Option<u64>,
}

static PUB: Mutex<Option<Box<Published>>> = Mutex::new(None);

/// The plans, by (submission, command buffer, start), and their size.
struct Table {
    map: BTreeMap<(u64, usize, u64), Box<cp::ScoutPlan>>,
    bytes: usize,
}

static TABLE: Mutex<Table> = Mutex::new(Table { map: BTreeMap::new(), bytes: 0 });
const TABLE_MAX: usize = 256;
const TABLE_MAX_BYTES: usize = 8 << 20;

/// The run costs the command processor measured, by the run-cost key (`PlanChunks::sig`), for
/// the scout's splits at measured costs.
static COSTS: Mutex<BTreeMap<u64, Arc<[f32]>>> = Mutex::new(BTreeMap::new());

fn wake() {
    if PARKED.load(Ordering::SeqCst) {
        if let Some(w) = WAKER.get() {
            w.wake();
        }
    }
}

// ---------------------------------------------------------------------------------------------
// The title's and the command processor's side.

/// The title queued a graphics submission (called after `submit` released the queue's lock).
pub(super) fn kick(index: u64, bufs: Vec<(u64, u32)>, native: Option<Arc<super::native_pass::span::Submitted>>) {
    STARTED.get_or_init(start);
    if super::core2::enabled() {
        // (Core2: the planner, on this thread, plans it.)
        super::core2::planner::feed(index, bufs);
        return;
    }
    {
        let mut g = INBOX.lock();
        if g.len() > 4096 {
            g.clear();
        }
        g.push((index, ScoutSubmission { bufs, native }));
    }
    wake();
}

fn start() {
    WAKER.get_or_init(crate::thread::Waker::new);
    if let Err(e) = crate::thread::spawn_host("gpu-scout", 8 << 20, Box::new(run)) {
        crate::warn!("gpu: the scout thread could not be started: {e}");
    }
}

/// The thread is started (core2's committer starts it before it offers a submission).
pub(super) fn ensure_started() {
    STARTED.get_or_init(start);
}

/// Wakes the thread for the core2 planner.
pub(super) fn wake_planner() {
    wake();
}

/// A label wait of the graphics command processor ended.
pub(super) fn kick_label() {
    wake();
}

/// The graphics command processor starts title submission `index` (first buffer `first`).
pub(super) fn at_submission(cp: &cp::Cp, index: u64, first: Option<(u64, u32)>) {
    CP_SUB.store(index, Ordering::Relaxed);
    if WANT.load(Ordering::Acquire) != index {
        return;
    }
    let Some((a, _)) = first else { return };
    let p = Box::new(Published { w: cp.walk_start(), skip: cp.scout_skip(), pos: (index, 0, a), flip: false, handover_epoch: None });
    if publish(p) {
        WANT.store(0, Ordering::Release);
    }
}

/// The graphics command processor is at a flip packet: its state; the walk goes on at `after`.
pub(super) fn at_flip(w: cp::WalkState, skip: (u64, u64), sub: u64, buf: usize, after: u64) {
    publish(Box::new(Published { w, skip, pos: (sub, buf, after), flip: true, handover_epoch: None }));
}

/// Exit settlement supplies the scout with actual CP state. A missed
/// publication leaves it free to rejoin at the normal proven resync points.
pub(super) fn at_handover_exit(cp: &cp::Cp, sub: u64, buf: usize, after: u64) {
    if super::tune::ingest_scout() == 0 { return; }
    publish(Box::new(Published {
        w: cp.walk_start(), skip: cp.scout_skip(), pos: (sub, buf, after),
        flip: false, handover_epoch: Some(EPOCH.load(Ordering::Acquire)),
    }));
}

/// Stores a state for the scout (`try_lock`: a busy slot skips it). True when stored.
fn publish(p: Box<Published>) -> bool {
    let Some(mut g) = PUB.try_lock() else {
        count(C_PUB_BUSY);
        return false;
    };
    let old = g.replace(p);
    drop(g);
    drop(old);
    PUB_SEQ.fetch_add(1, Ordering::Release);
    count(C_PUBLISHED);
    wake();
    true
}

/// The graphics command processor's state was set from a saved one: the scout's chain is dropped.
pub(super) fn generation() -> u64 {
    EPOCH.load(Ordering::Acquire)
}

pub fn state_jumped() {
    EPOCH.fetch_add(1, Ordering::Relaxed);
}

/// The plan filed for the run at `key`, taken out of the table (`try_lock` only: a busy table is
/// a miss).
pub(super) fn take(key: (u64, usize, u64)) -> Result<Box<cp::ScoutPlan>, Miss> {
    let mut g = None;
    for _ in 0..64 {
        g = TABLE.try_lock();
        if g.is_some() {
            break;
        }
        std::hint::spin_loop();
    }
    let Some(mut g) = g.or_else(|| TABLE.try_lock()) else { return Err(Miss::Busy) };
    match g.map.remove(&key) {
        Some(p) => {
            g.bytes = g.bytes.saturating_sub(p.bytes());
            Ok(p)
        }
        None => {
            drop(g);
            Err(if BROKEN.load(Ordering::Relaxed) {
                Miss::Broken
            } else if (key.0, key.1 as u64, key.2) > (HEAD_SUB.load(Ordering::Relaxed), HEAD_BUF.load(Ordering::Relaxed), HEAD_ADDR.load(Ordering::Relaxed)) {
                Miss::NotYet
            } else {
                Miss::NoEntry
            })
        }
    }
}

/// The measured costs of a run the command processor collected (`Cp::note_chunk_costs`).
pub(super) fn costs_publish(sig: u64, costs: &[f32]) {
    let a: Arc<[f32]> = Arc::from(costs);
    let Some(mut g) = COSTS.try_lock() else { return };
    let old = g.insert(sig, a);
    let rest = if g.len() > 1024 { Some(std::mem::take(&mut *g)) } else { None };
    drop(g);
    drop(old);
    drop(rest);
}

pub(super) fn costs_get(sig: u64) -> Option<Arc<[f32]>> {
    COSTS.lock().get(&sig).cloned()
}

// ---------------------------------------------------------------------------------------------
// The scout thread.

/// The scout's walk: the state, and where it goes on.
struct Chain {
    w: cp::WalkState,
    sub: u64,
    buf: usize,
    addr: u64,
}

struct Scout {
    cp: cp::Cp,
    /// The submissions' command buffers, by index.
    subs: BTreeMap<u64, ScoutSubmission>,
    chain: Option<Chain>,
    /// The state at each flip the walk passed, by the position after it.
    flips: BTreeMap<(u64, usize, u64), cp::WalkState>,
    /// Label waits the walk passed that were not released (label, 64-bit, function, mask,
    /// reference): plans made while one is open are speculative.
    waits: Vec<(u64, bool, u32, u64, u64)>,
    seen_seq: u64,
    epoch: u64,
    gap: u32,
}

impl Scout {
    fn new() -> Scout {
        Scout { cp: cp::Cp::new_scout(), subs: BTreeMap::new(), chain: None, flips: BTreeMap::new(), waits: Vec::new(), seen_seq: PUB_SEQ.load(Ordering::Acquire), epoch: EPOCH.load(Ordering::Relaxed), gap: 0 }
    }

    /// Mode 0: nothing is kept.
    fn clear(&mut self) {
        self.subs.clear();
        self.chain = None;
        self.flips.clear();
        self.waits.clear();
        INBOX.lock().clear();
        let dead = {
            let mut g = TABLE.lock();
            g.bytes = 0;
            std::mem::take(&mut g.map)
        };
        drop(dead);
        BROKEN.store(true, Ordering::Relaxed);
        WANT.store(0, Ordering::Relaxed);
        // (A publish not taken before the switch went to 0: seen, so `park` sleeps, not spins.)
        self.seen_seq = PUB_SEQ.load(Ordering::Acquire);
        let old = PUB.lock().take();
        drop(old);
    }

    fn drain(&mut self) {
        let batch = std::mem::take(&mut *INBOX.lock());
        for (i, b) in batch {
            self.subs.insert(i, b);
        }
    }

    /// The walk cannot go on: the chain is dropped (it starts again at the command processor's
    /// next published state).
    fn brk(&mut self, cause: &'static str) {
        *BREAKS.lock().entry(cause).or_default() += 1;
        self.chain = None;
        self.waits.clear();
        self.gap = 0;
    }

    /// Entries of the table after `pos` are dropped (the walk there was wrong).
    fn drop_after(&mut self, pos: (u64, usize, u64)) {
        let dead = {
            let mut g = TABLE.lock();
            let keys: Vec<(u64, usize, u64)> = g.map.range((std::ops::Bound::Excluded(pos), std::ops::Bound::Unbounded)).map(|(k, _)| *k).collect();
            let mut dead = Vec::with_capacity(keys.len());
            for k in keys {
                if let Some(p) = g.map.remove(&k) {
                    g.bytes = g.bytes.saturating_sub(p.bytes());
                    dead.push(p);
                }
            }
            dead
        };
        drop(dead);
    }

    fn set_chain(&mut self, p: Published) {
        self.cp.scout_set_skip(p.skip);
        self.waits.clear();
        self.gap = 0;
        self.chain = Some(Chain { w: p.w, sub: p.pos.0, buf: p.pos.1, addr: p.pos.2 });
    }

    /// The command processor's published state: the chain's re-sync. At a flip the scout passed:
    /// equal (exact) it goes on, else (drift) its plans after the flip are dropped and it goes
    /// on from the published state; a flip it has not reached (it is behind) or has no chain at:
    /// it starts from the published state (jump). At a submission's start (asked for after a
    /// break): when it has no chain.
    fn resync(&mut self) {
        let seq = PUB_SEQ.load(Ordering::Acquire);
        if seq == self.seen_seq {
            return;
        }
        self.seen_seq = seq;
        let Some(p) = PUB.lock().take() else { return };
        let p = *p;
        if let Some(epoch) = p.handover_epoch {
            if epoch == EPOCH.load(Ordering::Acquire) && p.pos.0 >= CP_SUB.load(Ordering::Relaxed) {
                self.drop_after(p.pos);
                self.flips.clear();
                self.set_chain(p);
            }
        } else if p.flip {
            if self.subs.get(&p.pos.0).and_then(|sub| sub.native.as_ref())
                .is_some_and(|index| index.marker_contains(p.pos.1, p.pos.2))
            {
                return;
            }
            match self.flips.get(&p.pos) {
                Some(w) => {
                    if cp::walk_same(w, &p.w) {
                        count(C_EXACT);
                    } else {
                        count(C_DRIFT);
                        self.drop_after(p.pos);
                        self.flips.retain(|k, _| *k < p.pos);
                        self.set_chain(p);
                    }
                }
                None => {
                    let ahead = match &self.chain {
                        None => true,
                        Some(c) => (p.pos.0, p.pos.1 as u64, p.pos.2) >= (c.sub, c.buf as u64, c.addr),
                    };
                    if ahead {
                        count(C_JUMP);
                        self.flips.clear();
                        self.set_chain(p);
                    }
                }
            }
        } else if self.chain.is_none() {
            self.set_chain(p);
        }
    }

    /// Old submissions and plans go; returns the table's entries and bytes.
    fn prune(&mut self, cp_sub: u64) -> (usize, usize) {
        while let Some(&k) = self.subs.keys().next() {
            if k + 1 < cp_sub || self.subs.len() > 4096 {
                self.subs.remove(&k);
            } else {
                break;
            }
        }
        while self.flips.len() > 64 {
            let Some(&k) = self.flips.keys().next() else { break };
            self.flips.remove(&k);
        }
        let (dead, n, bytes) = {
            let mut g = TABLE.lock();
            let mut dead = Vec::new();
            if g.map.keys().next().is_some_and(|k| k.0 < cp_sub) {
                let keys: Vec<(u64, usize, u64)> = g.map.range(..(cp_sub, 0usize, 0u64)).map(|(k, _)| *k).take(256).collect();
                for k in keys {
                    if let Some(p) = g.map.remove(&k) {
                        g.bytes = g.bytes.saturating_sub(p.bytes());
                        dead.push(p);
                    }
                }
            }
            (dead, g.map.len(), g.bytes)
        };
        drop(dead);
        (n, bytes)
    }

    /// A plan filed: visible to the command processor from here.
    fn file(&mut self, p: Box<cp::ScoutPlan>) {
        let (key, bytes, split, spec) = (p.key(), p.bytes(), p.is_split(), p.is_spec());
        let (old, n, total) = {
            let mut g = TABLE.lock();
            let old = g.map.insert(key, p);
            g.bytes += bytes;
            if let Some(o) = &old {
                g.bytes = g.bytes.saturating_sub(o.bytes());
            }
            (old, g.map.len(), g.bytes)
        };
        drop(old);
        count(if split { C_PLAN_SPLIT } else { C_PLAN_SCAN });
        if spec {
            count(C_PLAN_SPEC);
        }
        CNT[C_TABLE_MAX].fetch_max(n as u64, Ordering::Relaxed);
        CNT[C_TABLE_BYTES_MAX].fetch_max(total as u64, Ordering::Relaxed);
    }

    /// The submission `sub` has not come: nothing to walk yet, or a gap in the numbers (the
    /// replay's control entries take numbers the scout never sees; two submitting threads may
    /// push out of order, so a gap is waited for a few turns).
    fn missing(&mut self, sub: u64) -> bool {
        if self.subs.range(sub..).next().is_some() {
            self.gap += 1;
            if self.gap >= 3 {
                self.brk("submission gap");
                return true;
            }
        } else {
            self.gap = 0;
        }
        false
    }

    /// One turn: true when it did something (go on at once).
    fn cycle(&mut self) -> bool {
        self.drain();
        self.resync();
        let cp_sub = CP_SUB.load(Ordering::Relaxed);
        let (n, bytes) = self.prune(cp_sub);
        let e = EPOCH.load(Ordering::Relaxed);
        if e != self.epoch {
            self.epoch = e;
            if self.chain.is_some() {
                self.brk("state restored");
            }
        }
        if n >= TABLE_MAX || bytes >= TABLE_MAX_BYTES {
            count(C_CAP);
            return false;
        }
        if self.chain.is_none() {
            // No chain: the oldest submission the command processor has not started asks it for
            // its state at its start.
            BROKEN.store(true, Ordering::Relaxed);
            let want = self.subs.range(cp_sub + 1..).next().map_or(0, |(k, _)| *k);
            WANT.store(want, Ordering::Release);
            return false;
        }
        BROKEN.store(false, Ordering::Relaxed);
        self.step(cp_sub)
    }

    /// Walks on from the chain's position until a plan is filed, a flip passed or a buffer ends.
    fn step(&mut self, cp_sub: u64) -> bool {
        let (sub, buf, addr) = match self.chain.as_ref() {
            Some(c) => (c.sub, c.buf, c.addr),
            None => return false,
        };
        if sub < cp_sub {
            self.brk("behind the command processor");
            return true;
        }
        let Some(submission) = self.subs.get(&sub) else { return self.missing(sub) };
        let bufs = &submission.bufs;
        if buf >= bufs.len() {
            let next = sub + 1;
            return match self.subs.get(&next).and_then(|b| b.bufs.first().copied()) {
                Some((a, _)) => {
                    if let Some(c) = self.chain.as_mut() {
                        c.sub = next;
                        c.buf = 0;
                        c.addr = a;
                    }
                    self.gap = 0;
                    true
                }
                None => self.missing(next),
            };
        }
        self.gap = 0;
        let (baddr, size) = bufs[buf];
        let next_addr = bufs.get(buf + 1).map(|b| b.0).unwrap_or(0);
        let addr = if addr == 0 { baddr } else { addr };
        let index = submission.native.as_ref();
        let fence = index.and_then(|index| index.first_entry(buf, addr));
        if fence != Some(addr) && index.is_some_and(|index| index.marker_contains(buf, addr)) {
            self.brk("native pass boundary");
            return true;
        }
        let Some(chain) = self.chain.as_mut() else { return false };
        let stop = self.cp.scout_buffer(&mut chain.w, sub, buf, baddr, size, addr, fence, &mut self.waits);
        match stop {
            cp::ScoutStop::Plan(p, resume) => {
                chain.addr = resume;
                self.file(p);
            }
            cp::ScoutStop::Flip(after) => {
                chain.w.flip = None;
                chain.w.labels.clear();
                chain.addr = after;
                let w = chain.w.clone();
                self.flips.insert((sub, buf, after), w);
            }
            cp::ScoutStop::End => {
                chain.w.labels.clear();
                chain.buf += 1;
                chain.addr = next_addr;
            }
            cp::ScoutStop::Fence => {
                self.drop_after((sub, buf, fence.unwrap_or(addr)));
                self.brk("native pass boundary");
            }
            cp::ScoutStop::Break(cause) => self.brk(cause),
        }
        if let Some(c) = &self.chain {
            HEAD_SUB.store(c.sub, Ordering::Relaxed);
            HEAD_BUF.store(c.buf as u64, Ordering::Relaxed);
            HEAD_ADDR.store(c.addr, Ordering::Relaxed);
        }
        true
    }
}

/// Sleeps until woken (a kick, a publish) or `d`; not at all when there is already something.
fn park(d: Duration, seen: u64) {
    PARKED.store(true, Ordering::SeqCst);
    if !INBOX.lock().is_empty() || PUB_SEQ.load(Ordering::Acquire) != seen {
        PARKED.store(false, Ordering::SeqCst);
        return;
    }
    match WAKER.get() {
        Some(w) => {
            crate::thread::sleep_or_wake(d, w);
        }
        None => std::thread::sleep(d),
    }
    PARKED.store(false, Ordering::SeqCst);
}

fn run() {
    crate::log::set_thread_name("gpu-scout");
    let mut s = Scout::new();
    loop {
        super::prio::apply();
        if super::core2::enabled() {
            INBOX.lock().clear();
            let fr = super::flightrec::rec_start();
            if super::core2::planner::cycle() {
                super::flightrec::planner_span(super::flightrec::PL_WORK, fr);
            } else {
                park(Duration::from_millis(1), s.seen_seq);
                super::flightrec::planner_span(super::core2::planner::idle_why(), fr);
            }
            continue;
        }
        if super::tune::ingest_scout() == 0 {
            s.clear();
            park(Duration::from_millis(100), s.seen_seq);
            continue;
        }
        let t0 = Instant::now();
        let mut worked = true;
        let mut steps = 0;
        while worked && steps < 256 {
            worked = s.cycle();
            steps += 1;
        }
        NS[NS_BUSY].fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        CPU_CYCLES.store(super::threadcpu::own_cycles(), Ordering::Relaxed);
        if !worked {
            park(Duration::from_millis(2), s.seen_seq);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// The report.

fn c(i: usize) -> u64 {
    CNT[i].load(Ordering::Relaxed)
}

fn pct(a: u64, b: u64) -> f64 {
    if b == 0 { 0.0 } else { a as f64 * 100.0 / b as f64 }
}

/// `profile reset`: the counters of the report start again.
pub fn reset() {
    for x in CNT.iter().chain(NS.iter()).chain(REJ.iter()) {
        x.store(0, Ordering::Relaxed);
    }
    BREAKS.lock().clear();
    for m in MARGINS.iter() {
        m.store(0, Ordering::Relaxed);
    }
    MARGIN_N.store(0, Ordering::Relaxed);
    super::cp::WALK_UNMAPPED.store(0, Ordering::Relaxed);
    BASE_FRAMES.store(super::FRAMES.load(Ordering::Relaxed), Ordering::Relaxed);
    BASE_CYCLES.store(CPU_CYCLES.load(Ordering::Relaxed), Ordering::Relaxed);
}

/// The "scout" block of `profile report` (empty while the switch is off and nothing counted).
pub fn report() -> String {
    let mode = super::tune::ingest_scout();
    let total: u64 = CNT.iter().map(|x| x.load(Ordering::Relaxed)).sum();
    if mode == 0 && total == 0 {
        return String::new();
    }
    let flips = super::FRAMES.load(Ordering::Relaxed).saturating_sub(BASE_FRAMES.load(Ordering::Relaxed)).max(1) as f64;
    let ms = |ns: u64| ns as f64 / 1e6 / flips;
    let per = |n: u64| n as f64 / flips;
    let mut margins: Vec<u32> = MARGINS.iter().map(|m| m.load(Ordering::Relaxed)).filter(|&m| m != 0).map(|m| m - 1).collect();
    margins.sort_unstable();
    let q = |p: usize| margins.get(margins.len().saturating_mul(p) / 100).copied().unwrap_or(0);
    let cpu_ms = super::threadcpu::ms(CPU_CYCLES.load(Ordering::Relaxed).saturating_sub(BASE_CYCLES.load(Ordering::Relaxed))) / flips;
    let mut s = String::new();
    s.push_str(&format!(
        "scout (tune ingest_scout {mode}): plans a flip {:.1} split, {:.1} scan only, {:.1} speculative; scout CPU {:.2} ms a flip, busy {:.2} ms a flip; walk re-reads on unmapped memory a flip {:.2}\n",
        per(c(C_PLAN_SPLIT)),
        per(c(C_PLAN_SCAN)),
        per(c(C_PLAN_SPEC)),
        cpu_ms,
        ms(NS[NS_BUSY].load(Ordering::Relaxed)),
        per(super::cp::WALK_UNMAPPED.load(Ordering::Relaxed))
    ));
    s.push_str(&format!(
        "  ready in time: {:.1} eligible split runs a flip, {:.1}% ready; with the CP's lead 0.5 ms or more: {} runs, {:.1}% ready; margin p10 {} us, p50 {} us; not eligible (held) {:.1} a flip\n",
        per(c(C_ELIG_SPLIT)),
        pct(c(C_ELIG_READY), c(C_ELIG_SPLIT)),
        c(C_LEAD_ELIG),
        pct(c(C_LEAD_READY), c(C_LEAD_ELIG)),
        q(10),
        q(50),
        per(c(C_NOT_ELIG))
    ));
    s.push_str(&format!(
        "  misses a flip: not filed yet {:.1}, walk broken {:.1}, no entry at this start {:.1}, table busy {:.1}\n",
        per(c(C_MISS_NOTYET)),
        per(c(C_MISS_BROKEN)),
        per(c(C_MISS_NOENT)),
        per(c(C_MISS_BUSY))
    ));
    let rej: Vec<String> = REJ_NAMES
        .iter()
        .enumerate()
        .map(|(i, n)| {
            let (a, b) = (REJ[i * 2].load(Ordering::Relaxed), REJ[i * 2 + 1].load(Ordering::Relaxed));
            let extra = if i == R_STATE { format!(" (only SGPRs an indirect draw set: {})", c(C_STATE_SGPR)) } else { String::new() };
            format!("{n} {a} (speculative {b}){extra}")
        })
        .collect();
    s.push_str(&format!("  rejected: {}\n", rej.join(", ")));
    s.push_str(&format!(
        "  used a flip {:.1} (mode 2); equal: scans {:.1}% of {}, chunks {:.1}% of {} (mode 1 cheap: run end, commands, why, signature; starts and main part); differing (mode 3): scans {}, chunks {}; split differs {}; not compared, end wait released after the check {}; not filed, a wait on a label its run's timestamp writes {}\n",
        per(c(C_USED)),
        pct(c(C_EQ_SCAN), c(C_CMP_SCAN)),
        c(C_CMP_SCAN),
        pct(c(C_EQ_CH), c(C_CMP_CH)),
        c(C_CMP_CH),
        c(C_DIFF_SCAN),
        c(C_DIFF_CH),
        c(C_SPLIT_DIFF),
        c(C_LATE_REL),
        c(C_TS_LABEL)
    ));
    let hash = ms(NS[NS_HASH].load(Ordering::Relaxed));
    let check = ms(NS[NS_CHECK].load(Ordering::Relaxed));
    s.push_str(&format!(
        "  CP cost ms a flip: checks {:.3} (hash {:.3}, other {:.3}), publish {:.3}; CP plan ms a flip replaceable {:.3} (modes 1 and 3)\n",
        check,
        hash,
        (check - hash).max(0.0),
        ms(NS[NS_PUBLISH].load(Ordering::Relaxed)),
        ms(NS[NS_REPLACEABLE].load(Ordering::Relaxed))
    ));
    let breaks: Vec<String> = BREAKS.lock().iter().map(|(k, v)| format!("{k} {v}")).collect();
    s.push_str(&format!(
        "  walk: breaks {}; flips exact {}, drift {}; jumps {}; published {} (busy {}); table at most {} entries, {:.2} MiB; waits at the cap {}\n",
        if breaks.is_empty() { "none".to_string() } else { breaks.join(", ") },
        c(C_EXACT),
        c(C_DRIFT),
        c(C_JUMP),
        c(C_PUBLISHED),
        c(C_PUB_BUSY),
        c(C_TABLE_MAX),
        c(C_TABLE_BYTES_MAX) as f64 / 1048576.0,
        c(C_CAP)
    ));
    s
}
