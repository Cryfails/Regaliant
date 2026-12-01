//! The planner (on the scout's thread): it walks the graphics queue's submissions as the title
//! queues them, follows the register state, and cuts each command buffer into pieces
//! (`tune core2_piece` commands each). It also ends front end 2 epochs at the title's
//! synchronization points (draft 8.3), writes the title's GPU timestamps in stream order (6.5),
//! and tags each wait W1 to W5 (6.3).
//!
//! It plans a whole submission at a time. A packet whose effect it cannot know ahead (COND_EXEC,
//! REWIND, BRANCH, COPY_DATA into a register, a bad packet) makes a Horizon piece: the
//! committer runs the rest of the submission itself and the planner starts again after it,
//! from the committer's state. A walk miss found by the committer does the same.
//!
//! Locks, both leaves: `SH` (the committer, the submit path and the planner) and `PL` (only the
//! scout thread).

use super::piece::*;
use super::super::cp::{self, Cp, Step, WalkEnd, WalkPkt, WalkSink, WalkState, addr64};
use super::copy::{self, K_EVAL, K_MADE, K_NS, K_REF_BUSY, K_REF_SHAPE, K_REF_THROUGH_REF, K_REF_THROUGH_UNSURE, K_THROUGH};
use super::recorder::RecOut;
use super::{C_CAP_STALLS, C_CMDS, C_DEPTH_MAX, C_EPOCH_SUB, C_EPOCH_W2, C_HORIZONS, C_PIECES, C_PLAN_NS, C_SUBS, C_TS, C_WAIT, add, count};
use crate::hle::libs::agc_cmd::{DS_MAGIC, op, pop};
use parking_lot::{Condvar, Mutex};
use std::collections::{BTreeMap, HashSet, VecDeque};
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

/// Submissions, pieces and the generation, shared between the committer, the submit path and
/// the planner.
struct Shared {
    /// Bumped at every start, restart and leave: older pieces are void.
    gn: u64,
    active: bool,
    /// The pieces planned and not yet committed, in order.
    pieces: VecDeque<Entry>,
    /// The newest submission the planner began planning in this generation.
    planned: u64,
    /// Submissions fed by the title's submit path or offered by the committer, by number.
    inbox: BTreeMap<u64, Vec<(u64, u32)>>,
    /// The newest submission the committer has taken (numbers below it that are not in the
    /// inbox are control entries).
    popped: u64,
    /// The state and the submission the planner starts at (a start or a restart).
    start: Option<(WalkState, u64)>,
}

/// A planned piece and who has it.
struct Entry {
    piece: Arc<Piece>,
    st: St,
    /// `exec::next_seq()` less one when a recorder claimed it (0: not claimed): every write
    /// pushed from this sequence on is after what the recorder may have read (draft 1c).
    s0: u64,
}

enum St {
    /// Nobody has it.
    Planned,
    /// A recorder is recording it.
    Recording,
    /// A recorder is done (or gave it back).
    Done(Box<RecOut>),
    /// The committer has it (it stays in the queue until `finish`).
    Committing,
}

/// Drops what a cleared piece holds (a recorder's batches are given back to their slots).
fn drop_entries(list: VecDeque<Entry>) {
    for e in list {
        if let St::Done(out) = e.st {
            if let Some(p) = out.packed {
                super::super::exec::drop_packed(p);
            }
        }
    }
}

static SH: Mutex<Shared> = Mutex::new(Shared { gn: 0, active: false, pieces: VecDeque::new(), planned: 0, inbox: BTreeMap::new(), popped: 0, start: None });
static CV: Condvar = Condvar::new();
/// Why horizons were made, and how often.
static CAUSES: Mutex<BTreeMap<&'static str, u64>> = Mutex::new(BTreeMap::new());

fn wake() {
    super::super::scout::wake_planner();
}

/// The title queued submission `index` (the submit path; the scout thread is started).
pub fn feed(index: u64, bufs: Vec<(u64, u32)>) {
    {
        let mut g = SH.lock();
        if g.inbox.len() > 4096 {
            g.inbox.clear();
        }
        g.inbox.entry(index).or_insert(bufs);
    }
    wake();
}

/// The committer takes submission `index`.
pub fn offer(index: u64, bufs: &[(u64, u32)]) {
    {
        let mut g = SH.lock();
        g.inbox.entry(index).or_insert_with(|| bufs.to_vec());
        g.popped = g.popped.max(index);
    }
    wake();
}

/// The planner starts (or starts again) at submission `index` from `state`: the committer's own
/// state at that submission's start. Returns the new generation.
pub fn start(state: WalkState, index: u64, bufs: &[(u64, u32)]) -> u64 {
    let gn = {
        let mut g = SH.lock();
        g.gn += 1;
        g.active = true;
        drop_entries(std::mem::take(&mut g.pieces));
        g.planned = 0;
        g.inbox.insert(index, bufs.to_vec());
        g.popped = index;
        g.start = Some((state, index));
        g.gn
    };
    CV.notify_all();
    wake();
    gn
}

/// The committer leaves core2: nothing more is planned.
pub fn leave() {
    {
        let mut g = SH.lock();
        g.gn += 1;
        g.active = false;
        drop_entries(std::mem::take(&mut g.pieces));
        g.inbox.clear();
        g.start = None;
    }
    CV.notify_all();
}

/// What `take` found.
pub enum Take {
    /// The next piece, what a recorder made of it (None: the committer records it), and the
    /// sequence its reads are checked from (`claim`; 0 when no recorder had it).
    Got(Arc<Piece>, Option<Box<RecOut>>, u64),
    /// The planner was started again or stopped.
    Lost,
    /// No piece for a long time.
    Timeout,
}

/// The next piece of generation `gn`; waits for it (the time is added to `wait_ns`). The
/// committer calls `finish` when it is done with it.
pub fn take(gn: u64, wait_ns: &mut u64) -> Take {
    let t0 = Instant::now();
    let mut g = SH.lock();
    loop {
        if g.gn != gn || !g.active {
            *wait_ns += t0.elapsed().as_nanos() as u64;
            return Take::Lost;
        }
        if let Some(e) = g.pieces.front_mut() {
            match std::mem::replace(&mut e.st, St::Committing) {
                St::Planned => {
                    let p = e.piece.clone();
                    drop(g);
                    *wait_ns += t0.elapsed().as_nanos() as u64;
                    return Take::Got(p, None, 0);
                }
                St::Done(out) => {
                    let p = e.piece.clone();
                    let s0 = e.s0;
                    drop(g);
                    *wait_ns += t0.elapsed().as_nanos() as u64;
                    return Take::Got(p, Some(out), s0);
                }
                St::Recording => e.st = St::Recording,
                St::Committing => {
                    // (A piece not finished: a bug; the committer falls back.)
                    *wait_ns += t0.elapsed().as_nanos() as u64;
                    return Take::Lost;
                }
            }
        }
        if t0.elapsed() > Duration::from_secs(3) {
            *wait_ns += t0.elapsed().as_nanos() as u64;
            return Take::Timeout;
        }
        wake();
        CV.wait_for(&mut g, Duration::from_millis(1));
    }
}

/// The committer is done with the piece `take` gave it.
pub fn finish(gn: u64) {
    {
        let mut g = SH.lock();
        if g.gn != gn {
            return;
        }
        g.pieces.pop_front();
    }
    CV.notify_all();
    wake();
}

/// Whether a recorder may take the entry at `i`, and whether it blocks the ones after it.
fn claimable(e: &Entry) -> (bool, bool) {
    let p = &e.piece;
    let blocks = p.barrier || p.kind == PieceKind::Horizon;
    let ok = matches!(e.st, St::Planned) && !blocks && p.kind == PieceKind::Record && p.end == PieceEnd::None && p.cost > 0 && p.start.walk.unknown.is_empty();
    (ok, blocks)
}

/// Terms of `claimable`, for the claim counter: which one stopped the first Planned piece of a
/// scan that found nothing.
const CS_EMPTY: usize = 0;
const CS_NOT_PLANNED: usize = 1;
const CS_BARRIER: usize = 2;
const CS_KIND: usize = 3;
const CS_END: usize = 4;
const CS_COST: usize = 5;
const CS_UNKNOWN: usize = 6;
const CS_NAMES: [&str; 7] = ["no pieces", "not Planned", "barrier or horizon piece ahead", "kind", "end", "cost 0", "unknown registers"];

/// Scans that found nothing, by the term that stopped the first Planned piece (`CS_*`).
static CLAIM_NONE: [std::sync::atomic::AtomicU64; 7] = [const { std::sync::atomic::AtomicU64::new(0) }; 7];
/// Pieces recorders claimed.
static CLAIMED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The term of `claimable` that stops the first Planned piece in `pieces` (a scan found nothing):
/// a barrier or horizon piece met first, or that piece's own failing term, in the order
/// `claimable` tests them; `CS_NOT_PLANNED` when every piece is taken already.
fn claim_stop(pieces: &VecDeque<Entry>) -> usize {
    if pieces.is_empty() {
        return CS_EMPTY;
    }
    for e in pieces.iter() {
        let p = &e.piece;
        if p.barrier || p.kind == PieceKind::Horizon {
            return CS_BARRIER;
        }
        if !matches!(e.st, St::Planned) {
            continue;
        }
        return if p.kind != PieceKind::Record {
            CS_KIND
        } else if p.end != PieceEnd::None {
            CS_END
        } else if p.cost == 0 {
            CS_COST
        } else {
            CS_UNKNOWN
        };
    }
    CS_NOT_PLANNED
}

/// The claim counter's text for the status line (empty while nothing was counted).
pub fn claim_report(flips: f64) -> String {
    let n: Vec<u64> = CLAIM_NONE.iter().map(|c| c.load(Ordering::Relaxed)).collect();
    let claimed = CLAIMED.load(Ordering::Relaxed);
    if claimed == 0 && n.iter().all(|&x| x == 0) {
        return String::new();
    }
    let by: Vec<String> = CS_NAMES.iter().zip(n.iter()).filter(|(_, v)| **v != 0).map(|(k, v)| format!("{k} {:.1}", *v as f64 / flips)).collect();
    format!(
        "claims: pieces claimed a flip {:.1}; recorder scans that found nothing a flip {:.1}, by the term that stopped the first Planned piece: {}",
        claimed as f64 / flips,
        n.iter().sum::<u64>() as f64 / flips,
        if by.is_empty() { "none".to_string() } else { by.join(", ") }
    )
}

/// A recorder waits for a piece it may record: one that no barrier piece before it in the queue
/// orders it after (the GPU orders work only at the title's synchronization packets, so a piece
/// before the first of them cannot be read by an earlier uncommitted one). Returns the
/// generation, the piece and the sequence `s0` its reads are checked from; None after `give_up`
/// returned true.
pub fn claim(give_up: &dyn Fn() -> bool) -> Option<(u64, Arc<Piece>, u64)> {
    let mut g = SH.lock();
    loop {
        if give_up() {
            return None;
        }
        if g.active && super::super::tune::core2_rec() != 0 {
            let gn = g.gn;
            let mut found = None;
            for (i, e) in g.pieces.iter().enumerate() {
                let (ok, blocks) = claimable(e);
                if ok {
                    found = Some(i);
                    break;
                }
                if blocks {
                    break;
                }
            }
            if let Some(i) = found {
                // (One less than the next sequence: a batch handed its sequence but not yet noted in
                // the write logs, as its push goes on, still counts as after the claim.)
                let s0 = super::super::exec::next_seq().saturating_sub(1).max(1);
                let e = &mut g.pieces[i];
                e.st = St::Recording;
                e.s0 = s0;
                CLAIMED.fetch_add(1, Ordering::Relaxed);
                return Some((gn, e.piece.clone(), s0));
            }
            CLAIM_NONE[claim_stop(&g.pieces)].fetch_add(1, Ordering::Relaxed);
        }
        CV.wait_for(&mut g, Duration::from_millis(2));
    }
}

/// The oldest `s0` of the pieces recorders took and the committer has not finished, or `now` when none:
/// the write history before it is no longer needed.
pub fn history_floor(now: u64) -> u64 {
    let g = SH.lock();
    g.pieces.iter().filter(|e| e.s0 != 0 && matches!(e.st, St::Recording | St::Done(_) | St::Committing)).map(|e| e.s0).min().unwrap_or(now)
}

/// A recorder is done with piece `id` of generation `gn`.
pub fn complete(gn: u64, id: u64, out: Box<RecOut>) {
    let mut g = SH.lock();
    if g.gn == gn {
        if let Some(e) = g.pieces.iter_mut().find(|e| e.piece.id == id) {
            e.st = St::Done(out);
            drop(g);
            CV.notify_all();
            return;
        }
    }
    drop(g);
    // (Cleared meanwhile: its batches go back to their slots.)
    if let Some(p) = out.packed {
        super::super::exec::drop_packed(p);
    }
}

/// Whether the planner has begun planning submission `index` in generation `gn`.
pub fn planned(gn: u64, index: u64) -> bool {
    let g = SH.lock();
    g.gn == gn && g.planned >= index
}

/// `profile reset`.
pub fn reset() {
    CAUSES.lock().clear();
    for c in CLAIM_NONE.iter() {
        c.store(0, Ordering::Relaxed);
    }
    CLAIMED.store(0, Ordering::Relaxed);
}

/// The horizon causes, for the status line.
pub fn horizon_causes() -> String {
    let g = CAUSES.lock();
    if g.is_empty() {
        return String::new();
    }
    format!("; horizons by cause: {}", g.iter().map(|(k, v)| format!("{k} {v}")).collect::<Vec<_>>().join(", "))
}

/// A copy version the planner holds for later copies to read through, or a refused one.
struct Live {
    id: u64,
    /// Destination: address and bytes.
    dst: (u64, u64),
    /// None: refused (no words).
    words: Option<Arc<Vec<u32>>>,
    /// Other GPU work came after it in the stream: it may no longer hold.
    unsure: bool,
}

/// An open piece: packets from `from` on.
struct Open {
    from: u64,
    start: PieceStart,
    cmds: u32,
    waits: Vec<PieceWait>,
    reads: Vec<WalkRead>,
    /// A title synchronization (event, acquire, wait, flip) lies in it.
    sync: bool,
    /// It holds a packet that orders the GPU's work (`Cp::core2_is_barrier`).
    barrier: bool,
    /// The copy versions made at its dispatches, in stream order.
    versions: Vec<Arc<Version>>,
}

/// One level of indirect buffer nesting: where its buffer ends, and where the parent goes on
/// after the INDIRECT_BUFFER packet.
struct Level {
    end: u64,
    resume: u64,
}

/// An INDIRECT_BUFFER packet the walk stopped at.
struct Ib {
    target: u64,
    size: u32,
    chain: bool,
    next: u64,
}

struct Planner {
    gn: u64,
    /// The walk's state; None before the first start and while halted.
    w: Option<WalkState>,
    next_sub: u64,
    halted: bool,
    next_id: u64,
    part: u64,
    want: u64,
    /// Labels this queue's walk wrote since the last flip (W1).
    own: HashSet<u64>,
    // The submission being planned.
    sub: u64,
    out: Vec<Arc<Piece>>,
    open: Option<Open>,
    levels: Vec<Level>,
    cur: (u64, u32),
    top_buf: usize,
    depth: u32,
    pending_chk: Vec<(u64, u32, u64)>,
    req: Option<Ib>,
    halt: bool,
    piece_size: u32,
    frame: u64,
    /// Stalled at the cap (counted once per stall).
    stalled: bool,
    /// Which (program address, shader registrations) are the copy kernel.
    memo: std::collections::HashMap<(u64, u64), bool>,
    /// Copy versions held for read-through (draft 5.5), oldest first.
    live: Vec<Live>,
    next_vid: u64,
}

static PL: Mutex<Option<Box<Planner>>> = Mutex::new(None);

/// One turn of the planner (the scout thread): true when it planned a submission.
pub fn cycle() -> bool {
    let mut guard = PL.lock();
    let pl = guard.get_or_insert_with(|| Box::new(Planner::new()));
    let cap = super::super::tune::core2_cap().max(1) as usize;
    let (sub, bufs) = {
        let mut g = SH.lock();
        if g.gn != pl.gn {
            pl.gn = g.gn;
            pl.halted = false;
            pl.own.clear();
            pl.live.clear();
            pl.stalled = false;
            match g.start.take() {
                Some((w, next)) => {
                    pl.w = Some(w);
                    pl.next_sub = next;
                }
                None => pl.w = None,
            }
        }
        if !g.active || pl.w.is_none() || pl.halted {
            return false;
        }
        if g.pieces.len() >= cap {
            if !pl.stalled {
                pl.stalled = true;
                count(C_CAP_STALLS);
            }
            return false;
        }
        pl.stalled = false;
        let found = loop {
            if let Some(b) = g.inbox.get(&pl.next_sub) {
                break Some((pl.next_sub, b.clone()));
            }
            if g.popped >= pl.next_sub {
                // (A control entry took the number.)
                pl.next_sub += 1;
                continue;
            }
            break None;
        };
        let keep = g.inbox.split_off(&pl.next_sub);
        g.inbox = keep;
        match found {
            Some(f) => f,
            None => return false,
        }
    };
    pl.next_sub = sub + 1;
    let t = Instant::now();
    pl.plan_submission(sub, &bufs);
    copy::PLANNED_SUB.store(sub, Ordering::Relaxed);
    add(C_PLAN_NS, t.elapsed().as_nanos() as u64);
    {
        let mut g = SH.lock();
        if g.gn == pl.gn {
            g.pieces.extend(pl.out.drain(..).map(|piece| Entry { piece, st: St::Planned, s0: 0 }));
            g.planned = g.planned.max(sub);
            super::CNT[C_DEPTH_MAX].fetch_max(g.pieces.len() as u64, Ordering::Relaxed);
        } else {
            pl.out.clear();
        }
    }
    CV.notify_all();
    true
}

impl Planner {
    fn new() -> Planner {
        Planner {
            gn: 0,
            w: None,
            next_sub: 0,
            halted: false,
            next_id: 0,
            part: 0,
            want: 0,
            own: HashSet::new(),
            sub: 0,
            out: Vec::new(),
            open: None,
            levels: Vec::new(),
            cur: (0, 0),
            top_buf: 0,
            depth: 0,
            pending_chk: Vec::new(),
            req: None,
            halt: false,
            piece_size: 64,
            frame: 0,
            stalled: false,
            memo: std::collections::HashMap::new(),
            live: Vec::new(),
            next_vid: 1,
        }
    }

    /// Plans submission `sub`: its pieces are left in `self.out`.
    fn plan_submission(&mut self, sub: u64, bufs: &[(u64, u32)]) {
        count(C_SUBS);
        self.sub = sub;
        self.out.clear();
        self.open = None;
        self.pending_chk.clear();
        self.req = None;
        self.halt = false;
        self.piece_size = super::super::tune::core2_piece().clamp(1, 1 << 16) as u32;
        // A title submission starts an epoch: the title wrote before it submitted (8.3).
        super::super::precache::end_scope(0);
        count(C_EPOCH_SUB);
        self.want = super::super::precache::epoch();
        self.frame = super::super::FRAMES.load(Ordering::Relaxed);
        let Some(mut w) = self.w.take() else { return };
        for (i, &(addr, size)) in bufs.iter().enumerate() {
            self.top_buf = i;
            self.depth = 0;
            self.levels.clear();
            self.levels.push(Level { end: addr + 4 * size as u64, resume: 0 });
            self.cur = (addr, size);
            if self.walk_buffer(&mut w, addr, size).is_err() {
                break;
            }
            self.emit_marker(&w, PieceEnd::Buffer);
        }
        if self.halt {
            // (The planner starts again from the committer's state after the horizon.)
            self.halted = true;
            return;
        }
        self.depth = 0;
        self.emit_marker(&w, PieceEnd::Submission);
        self.w = Some(w);
    }

    /// Walks one command buffer (and the buffers it calls). Err: a horizon was made.
    fn walk_buffer(&mut self, w: &mut WalkState, addr: u64, size: u32) -> Result<(), ()> {
        let (mut addr, mut size) = (addr, size);
        let mut from = addr;
        loop {
            let d = self.levels.len() - 1;
            self.levels[d].end = addr + 4 * size as u64;
            self.cur = (addr, size);
            self.depth = d as u32;
            match Cp::core2_walk(w, addr, size, from, self) {
                WalkEnd::End => {
                    self.close_open(addr + 4 * size as u64);
                    return Ok(());
                }
                WalkEnd::Bad(why, at) => {
                    self.close_open(at);
                    self.horizon_at(at, w, why);
                    return Err(());
                }
                WalkEnd::Stopped(at) => {
                    if self.halt {
                        return Err(());
                    }
                    let Some(ib) = self.req.take() else {
                        self.horizon_at(at, w, "walk stopped");
                        return Err(());
                    };
                    if ib.chain {
                        addr = ib.target;
                        size = ib.size;
                        from = ib.target;
                        continue;
                    }
                    if ib.size > 0 {
                        self.levels.push(Level { end: 0, resume: ib.next });
                        let r = self.walk_buffer(w, ib.target, ib.size);
                        self.levels.pop();
                        r?;
                    }
                    from = ib.next;
                }
            }
        }
    }

    /// Opens the piece packet `at` goes into: a piece is either barrier packets (and the state
    /// between them) or commands (and state): the other kind of packet ends it.
    fn open_for(&mut self, at: u64, w: &WalkState, bar: bool, cmd: bool) {
        if let Some(o) = &self.open {
            if (bar && !o.barrier) || (cmd && o.barrier) {
                self.close_open(at);
            }
        }
        self.ensure_open(at, w);
        if let Some(o) = self.open.as_mut() {
            if bar {
                o.barrier = true;
            }
        }
    }

    fn ensure_open(&mut self, at: u64, w: &WalkState) {
        if self.open.is_none() {
            let mut ws = w.clone();
            ws.labels.clear();
            ws.flip = None;
            self.open = Some(Open { from: at, start: PieceStart { walk: ws, fence_pending: false, unknown: Vec::new() }, cmds: 0, waits: Vec::new(), reads: Vec::new(), sync: false, barrier: false, versions: Vec::new() });
        }
    }

    /// The open piece ends at `to` (exclusive).
    fn close_open(&mut self, to: u64) {
        if let Some(o) = self.open.take() {
            if to > o.from {
                let p = self.piece(o, to, PieceKind::Record, PieceEnd::None);
                self.out.push(p);
            }
        }
    }

    /// What is left to run from `at` in the buffer being walked and its callers: (address,
    /// dwords, depth), innermost first.
    fn rest_from(&self, at: u64) -> Vec<(u64, u32, u32)> {
        let d = self.levels.len() - 1;
        let mut v = vec![(at, (self.levels[d].end.saturating_sub(at) / 4) as u32, d as u32)];
        for k in (0..d).rev() {
            let r = self.levels[k + 1].resume;
            v.push((r, (self.levels[k].end.saturating_sub(r) / 4) as u32, k as u32));
        }
        v
    }

    fn piece(&mut self, o: Open, to: u64, kind: PieceKind, end: PieceEnd) -> Arc<Piece> {
        let dwords = (to.saturating_sub(o.from) / 4) as u32;
        let id = self.next_id;
        self.next_id += 1;
        count(C_PIECES);
        add(C_CMDS, o.cmds as u64);
        let part = self.part;
        if o.sync {
            self.part += 1;
        }
        Arc::new(Piece {
            id,
            gn: self.gn,
            sub: self.sub,
            buf: self.cur,
            top_buf: self.top_buf,
            from: o.from,
            to,
            depth: self.depth,
            start: o.start,
            want: self.want,
            frame: self.frame,
            tune_gen: 0,
            versions: VersionSet { list: o.versions },
            waits: o.waits,
            kind,
            cost: o.cmds,
            walk_reads: o.reads,
            part,
            barrier: o.barrier,
            end,
            hash: Cp::core2_hash_range(o.from, dwords),
            chk: std::mem::take(&mut self.pending_chk),
            rest: self.rest_from(o.from),
            rest_to: self.rest_from(to),
        })
    }

    /// A direct dispatch of the walk: when it is the copy kernel, its version (draft 5.1 to 5.5).
    /// Not a copy: other GPU work, which makes the versions held unsure.
    fn eval_copy(&mut self, w: &WalkState, at: u64, groups: [u32; 3]) {
        use std::cell::{Cell, RefCell};
        let t = Instant::now();
        let (hit_ref, hit_unsure, through) = (Cell::new(false), Cell::new(false), RefCell::new(Vec::<u64>::new()));
        let r = {
            let live = &self.live;
            // (Words read from a version of ours, not from guest memory: the copy it reads from
            // has not run yet on the card.)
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
                    for (k, o) in out.iter_mut().enumerate() {
                        let a = addr + 4 * k as u64;
                        if a >= b && a < b + 4 * words.len() as u64 {
                            *o = words[((a - b) / 4) as usize];
                        }
                    }
                }
            };
            Cp::core2_eval_copy(w, groups, &mut self.memo, &overlay, &|r| super::super::exec::Exec::ranges_busy(r))
        };
        let dst_of = |d: u64, bytes: u64| (d, bytes);
        match r {
            cp::CopyEval::Not => {
                for l in self.live.iter_mut() {
                    l.unsure = true;
                }
            }
            cp::CopyEval::Made { dst, words, inputs } => {
                copy::count(K_EVAL);
                let bytes = 4 * words.len() as u64;
                self.live.retain(|l| !(l.dst.0 < dst + bytes && dst < l.dst.0 + l.dst.1));
                let id = self.next_vid;
                self.next_vid += 1;
                if hit_ref.get() || hit_unsure.get() {
                    copy::count(if hit_ref.get() { K_REF_THROUGH_REF } else { K_REF_THROUGH_UNSURE });
                    copy::note_refused(dst, if hit_ref.get() { 2 } else { 3 }, self.frame);
                    self.live.push(Live { id, dst: dst_of(dst, bytes), words: None, unsure: false });
                } else {
                    let through = through.into_inner();
                    if !through.is_empty() {
                        copy::count(K_THROUGH);
                    }
                    copy::count(K_MADE);
                    let words = Arc::new(words);
                    let v = Arc::new(Version { id, pos: at, dst: dst_of(dst, bytes), words: words.clone(), inputs, through });
                    self.live.push(Live { id, dst: v.dst, words: Some(words), unsure: false });
                    if let Some(o) = self.open.as_mut() {
                        o.versions.push(v);
                    }
                }
            }
            cp::CopyEval::Refused { busy, dst } => {
                copy::count(K_EVAL);
                copy::count(if busy { K_REF_BUSY } else { K_REF_SHAPE });
                if let Some((d, bytes)) = dst {
                    copy::note_refused(d, busy as u8, self.frame);
                    self.live.retain(|l| !(l.dst.0 < d + bytes && d < l.dst.0 + l.dst.1));
                    let id = self.next_vid;
                    self.next_vid += 1;
                    self.live.push(Live { id, dst: (d, bytes), words: None, unsure: false });
                }
            }
        }
        if self.live.len() > 64 {
            self.live.remove(0);
        }
        copy::add(K_NS, t.elapsed().as_nanos() as u64);
    }

    /// A marker piece: a top-level buffer or the submission ended.
    fn emit_marker(&mut self, w: &WalkState, end: PieceEnd) {
        let at = self.levels.first().map_or(0, |l| l.end);
        let mut ws = w.clone();
        ws.labels.clear();
        ws.flip = None;
        let o = Open { from: at, start: PieceStart { walk: ws, fence_pending: false, unknown: Vec::new() }, cmds: 0, waits: Vec::new(), reads: Vec::new(), sync: false, barrier: false, versions: Vec::new() };
        let p = self.piece(o, at, PieceKind::Record, end);
        // (A marker is not a piece of commands.)
        super::CNT[C_PIECES].fetch_sub(1, Ordering::Relaxed);
        self.out.push(p);
    }

    /// The committer runs the rest of the submission from `at`; nothing more is planned until it
    /// has.
    fn horizon_at(&mut self, at: u64, w: &WalkState, why: &'static str) {
        self.halt = true;
        count(C_HORIZONS);
        *CAUSES.lock().entry(why).or_default() += 1;
        let mut ws = w.clone();
        ws.labels.clear();
        ws.flip = None;
        let o = Open { from: at, start: PieceStart { walk: ws, fence_pending: false, unknown: Vec::new() }, cmds: 0, waits: Vec::new(), reads: Vec::new(), sync: false, barrier: false, versions: Vec::new() };
        let p = self.piece(o, at, PieceKind::Horizon, PieceEnd::None);
        self.out.push(p);
    }

    fn horizon(&mut self, pkt: &WalkPkt, w: &WalkState, why: &'static str) -> Step {
        self.close_open(pkt.at);
        self.horizon_at(pkt.at, w, why);
        Step::Stop
    }
}

impl WalkSink for Planner {
    fn before(&mut self, pkt: &WalkPkt, p: &dyn Fn(u64) -> u32, w: &mut WalkState) -> Step {
        let (opc, n, at) = (pkt.opcode, pkt.n, pkt.at);
        match opc {
            op::NOP if n >= 2 && p(0) == DS_MAGIC => match p(1) {
                pop::FLIP => {
                    // A flip is a piece of its own.
                    self.close_open(at);
                    self.open_for(at, w, true, false);
                    if let Some(o) = self.open.as_mut() {
                        o.sync = true;
                    }
                    self.close_open(pkt.next);
                    self.own.clear();
                    return Step::Done;
                }
                pop::BRANCH => return self.horizon(pkt, w, "BRANCH"),
                pop::CONTEXT_STATE if n >= 3 && p(2) == 2 && w.stack.is_empty() => {
                    // (A pop without a push: nothing to restore.)
                    self.open_for(at, w, false, false);
                    return Step::Done;
                }
                _ => {}
            },
            op::INDIRECT_BUFFER => {
                let target = addr64(p(0) & !3, p(1));
                let c = p(2);
                let size = c & 0xF_FFFF;
                if self.levels.len() > 6 {
                    return self.horizon(pkt, w, "indirect buffers nested too deep");
                }
                if size > 0 && !Cp::core2_readable(target, 4 * size as u64) {
                    return self.horizon(pkt, w, "indirect buffer not mapped");
                }
                self.close_open(at);
                // (The packet itself is checked with the first piece after it; the buffer it
                // calls by that buffer's own pieces.)
                self.pending_chk.push((at, (n + 1) as u32, Cp::core2_hash_range(at, (n + 1) as u32)));
                self.req = Some(Ib { target, size, chain: c & (1 << 20) != 0, next: pkt.next });
                return Step::Stop;
            }
            op::COND_EXEC => return self.horizon(pkt, w, "COND_EXEC"),
            op::REWIND => return self.horizon(pkt, w, "REWIND"),
            op::COPY_DATA if (p(0) >> 8) & 0xF == 0 => return self.horizon(pkt, w, "COPY_DATA to a register"),
            op::WRITE_DATA if (p(0) >> 8) & 0xF == 0 => {
                self.open_for(at, w, true, false);
                Cp::core2_walk_write_regs(w, n, p);
                return Step::Done;
            }
            _ => {}
        }
        let (ind_kind, ind_ok) = Cp::core2_ind_class(w, opc, p);
        if ind_kind != 0 {
            use super::ind::{I_ELIGIBLE, I_HORIZON, I_PLAN, count as icount};
            icount(I_PLAN + ind_kind as usize - 1);
            if ind_ok {
                icount(I_ELIGIBLE + ind_kind as usize - 1);
            } else if super::super::tune::core2_ind() != 0 {
                // The SGPR value is card data: the committer runs this draw itself (4.1).
                icount(I_HORIZON);
                return self.horizon(pkt, w, "indirect draw SGPRs");
            }
        }
        let bar = Cp::core2_is_barrier(opc, n, p);
        let cmd = cp::is_command(opc) || matches!(opc, op::DRAW_INDEX_INDIRECT_MULTI | op::DRAW_INDIRECT_MULTI);
        self.open_for(at, w, bar, cmd);
        if opc == op::DISPATCH_DIRECT {
            self.eval_copy(w, at, [p(0), p(1), p(2)]);
        } else if cmd {
            // (Other GPU work: a version may no longer hold what it was.)
            for l in self.live.iter_mut() {
                l.unsure = true;
            }
        }
        match opc {
            op::RELEASE_MEM => {
                if Cp::core2_timestamp(opc, p) {
                    count(C_TS);
                }
                if let Some(o) = self.open.as_mut() {
                    o.sync = true;
                }
            }
            op::EVENT_WRITE | op::ACQUIRE_MEM => {
                if let Some(o) = self.open.as_mut() {
                    o.sync = true;
                }
            }
            op::WAIT_REG_MEM | op::WAIT_REG_MEM64 => {
                if let Some(o) = self.open.as_mut() {
                    o.sync = true;
                }
                if let Some((addr, tag, cpu)) = Cp::core2_classify_wait(opc, &self.own, p) {
                    count(C_WAIT + tag.index());
                    if let Some(o) = self.open.as_mut() {
                        o.waits.push(PieceWait { at, addr, tag });
                    }
                    if tag == WaitTag::W2 && cpu {
                        // A wait the CPU released and the label meets now: the CPU's writes
                        // before it are visible; a new epoch begins (8.3).
                        super::super::precache::end_scope(1);
                        count(C_EPOCH_W2);
                        self.want = super::super::precache::epoch();
                    }
                }
            }
            _ => {}
        }
        Step::Go
    }

    fn after(&mut self, pkt: &WalkPkt, w: &mut WalkState, reads: Vec<(u64, u32)>) {
        for (a, _, _) in w.labels.drain(..) {
            self.own.insert(a & !7);
        }
        let piece_size = self.piece_size;
        let mut cut = false;
        if let Some(o) = self.open.as_mut() {
            o.reads.extend(reads.into_iter().map(|(addr, value)| WalkRead { addr, value }));
            if cp::is_command(pkt.opcode) {
                o.cmds += 1;
            }
            cut = o.cmds >= piece_size;
        }
        if cut {
            self.close_open(pkt.next);
        }
    }
}
