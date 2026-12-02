//! Planner versions at the commit (S3b-2, draft 1g points 3 and 4).
//!
//! The planner evaluates each direct dispatch of the copy kernel and makes a `Version`. A recorder
//! serves its stage reads from them (`forward::view_begin`), with no card and no wait. The committer
//! keeps this table, by version id: a version is confirmed at its own piece's commit and dated with
//! the sequence of the batch that holds its dispatch; a piece that was served from versions is
//! checked against it at its own commit.
//!
//! A version is confirmed when:
//! - its memory inputs (its control block and source, less the words it read through other
//!   versions) were not written by any batch pushed, or CP effect or CPU write of the committer,
//!   from its `p0` on, nor by an earlier packet of its own piece (`wlog`);
//! - each version it read through is confirmed and no write ended it between its dispatch and the
//!   copy that read it;
//! - when the committer ran its piece, the committer's own executor made the same words
//!   (`Committer::verify_versions`).
//!
//! A served read (a version, the ranges, the latest reader packet) passes when its version is
//! confirmed and no write ended it between its dispatch and the reader: inside the version's piece
//! after its packet (the piece's position write log), in any batch pushed after the version's batch
//! (the write history, any queue), and in the reader's own piece (hidden by the recorder's own
//! writes, `forward::written`; the log is looked at as well).

use super::copy::{self, K_ABS_DATED, K_ABS_MISS, K_ABS_WALK, K_CONF, K_CONF_RUN, K_PUBLISHED, K_READS_CHECKED, K_VR, VR_DIFFER, VR_INPUTS, VR_INPUTS_PIECE, VR_NO_DATE, VR_NO_EXEC, VR_THROUGH_ENDED, VR_THROUGH_REF, VR_UNPLANNED};
use super::piece::{Piece, Version};
use super::sets::{Rerecord, VRead};
use super::super::exec;
use super::super::forward;
use super::super::ranges::Ranges;
use parking_lot::Mutex;
use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

/// A piece's position write log: (packet, address, bytes), in the order the writes were noted.
pub type WLog = Vec<(u64, u64, u64)>;

/// (packet, sequence) of the copy-kernel dispatches whose batch was pushed: filled by the pushers
/// (`exec`), emptied by the committer (`VersionTable::absorb`).
static DATED: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());
/// `DATED` holds entries (set and cleared under its lock; `tune core2_lean` bit 1 reads it without).
static DATED_ANY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The batch `seq` holds copy-kernel dispatches at packets `pos`, and was pushed.
pub(crate) fn dated(pos: &[u64], seq: u64) {
    let mut g = super::super::flightrec::lock_c2_k(&DATED, super::super::flightrec::L_DATED);
    if g.len() > 16384 {
        g.clear();
    }
    g.extend(pos.iter().map(|&p| (p, seq)));
    DATED_ANY.store(!g.is_empty(), std::sync::atomic::Ordering::Release);
}

fn take_dated() -> Vec<(u64, u64)> {
    let mut g = super::super::flightrec::lock_c2_k(&DATED, super::super::flightrec::L_DATED);
    DATED_ANY.store(false, std::sync::atomic::Ordering::Release);
    std::mem::take(&mut *g)
}

/// What the committer's own executor made of a version's dispatch (`Committer::verify_versions`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Match {
    Agree,
    Differ,
    NoExec,
}

enum VState {
    /// Passed its checks; its batch is not pushed yet (or not found yet).
    Pending { pos: u64, log: Arc<WLog>, run: bool, seq: Arc<AtomicU64> },
    /// Confirmed: the sequence of the batch holding its dispatch, its packet, its piece's log.
    Conf { seq: u64, pos: u64, log: Arc<WLog> },
    Refused,
}

/// A version's state as `check_reads` reads it.
enum Look {
    Conf(u64, u64, Arc<WLog>),
    Pending,
    Bad,
}

/// The committer's table of versions, by id.
#[derive(Default)]
pub struct VersionTable {
    map: HashMap<u64, VState>,
    order: VecDeque<u64>,
    /// Versions in `Pending` (stale ids are skipped: the state is looked at).
    pending: Vec<u64>,
    /// `tune core2_lean` bit 8: the ids in `Pending` by packet, oldest first (stale ids are skipped:
    /// the state is looked at), and how many ids in `pending` were matched (`Conf`) and left there.
    idx: super::super::fx::Map<u64, Vec<u64>>,
    gone: usize,
}

/// `tune core2_lean` bit 8: the pending index.
fn idx_on() -> bool {
    super::super::tune::core2_lean() & 8 != 0
}

/// Most versions kept; past it the oldest go (a reader of one is re-recorded: VersionRefused).
const TABLE_MAX: usize = 16384;

fn one(a: u64, n: u64) -> Ranges {
    let mut r = Ranges::new();
    r.insert(a, n);
    r
}

/// The ranges a version read from guest memory less those it read through earlier versions (the ranges
/// `why_not_inputs` walks the history over).
pub(super) fn version_inputs(v: &Version) -> Ranges {
    let mut inp = Ranges::new();
    for &(a, n) in &v.inputs {
        inp.insert(a, n);
    }
    for t in &v.through {
        inp.remove(t.lo, t.hi - t.lo);
    }
    inp
}

/// The first write at or after `p0` over `inp`, walked from the front of the history. Lane RCK, `tune
/// core2_rck` 1 and up, counting: the walks, their entries, and those of them at or after `p0`.
fn front_walk(inp: &Ranges, p0: u64) -> Option<exec::HistHit> {
    if super::super::tune::core2_rck() >= 1 {
        let (h, walked, after) = exec::hist_hit_stat(inp, p0);
        exec::rck_add(exec::K_VIN_WALKS, 1);
        exec::rck_add(exec::K_VIN_ENTRIES, walked);
        exec::rck_add(exec::K_VIN_AFTER, after);
        h
    } else {
        exec::hist_hit(inp, p0)
    }
}

impl VersionTable {
    fn put(&mut self, vid: u64, st: VState) {
        if self.map.insert(vid, st).is_none() {
            self.order.push_back(vid);
        }
        if self.order.len() > TABLE_MAX {
            while self.order.len() > TABLE_MAX / 2 {
                if let Some(k) = self.order.pop_front() {
                    if let Some(VState::Pending { seq, .. }) = self.map.remove(&k) {
                        // (`tune core2_vend` 4 only, the level that reads it as refused: at 1 to 3 the walk is as before.)
                        if super::super::tune::core2_vend() == 4 {
                            seq.store(u64::MAX, Ordering::Release);
                        }
                    }
                }
            }
            let map = &self.map;
            if idx_on() {
                self.pending.retain(|v| matches!(map.get(v), Some(VState::Pending { .. })));
                self.gone = 0;
                self.prune_idx();
            } else {
                self.pending.retain(|v| map.contains_key(v));
            }
        }
    }

    /// Drops the index entries whose id is no longer in `Pending` at that packet.
    fn prune_idx(&mut self) {
        let map = &self.map;
        self.idx.retain(|pos, ids| {
            ids.retain(|v| matches!(map.get(v), Some(VState::Pending { pos: p, .. }) if p == pos));
            !ids.is_empty()
        });
    }

    fn set_pending(&mut self, vid: u64, pos: u64, log: Arc<WLog>, run: bool, seq: &Arc<AtomicU64>) {
        if idx_on() {
            // (An id already Pending at this packet is not listed twice.)
            let was = matches!(self.map.get(&vid), Some(VState::Pending { pos: p, .. }) if *p == pos);
            let listed = was || matches!(self.map.get(&vid), Some(VState::Pending { .. }));
            self.put(vid, VState::Pending { pos, log, run, seq: seq.clone() });
            if !was {
                self.idx.entry(pos).or_default().push(vid);
            }
            if !listed {
                self.pending.push(vid);
            }
            return;
        }
        self.put(vid, VState::Pending { pos, log, run, seq: seq.clone() });
        self.pending.push(vid);
    }

    fn refuse(&mut self, vid: u64, why: usize) {
        // (`tune core2_vend`: the planner reads the cell; a refused version is never ended.)
        if let Some(VState::Pending { seq, .. }) = self.map.get(&vid) {
            seq.store(u64::MAX, Ordering::Release);
        }
        self.put(vid, VState::Refused);
        copy::count(K_VR + why);
    }

    fn look(&self, vid: u64) -> Look {
        match self.map.get(&vid) {
            Some(VState::Conf { seq, pos, log }) => Look::Conf(*seq, *pos, log.clone()),
            Some(VState::Pending { .. }) => Look::Pending,
            _ => Look::Bad,
        }
    }

    /// Dates the versions whose batches were pushed since the last call: a version in `Pending`
    /// whose packet a pusher dated becomes confirmed with that batch's sequence. Pushes that match
    /// no version (copies the planner made none of) are dropped.
    pub(super) fn absorb(&mut self) {
        // (`tune core2_lean` bit 1: nothing was dated, and the pending list is not past its limit, which
        // is all the rest of this does.)
        let idx = idx_on();
        let live = self.pending.len().saturating_sub(if idx { self.gone } else { 0 });
        if super::super::tune::core2_lean() & 1 != 0 && !DATED_ANY.load(std::sync::atomic::Ordering::Acquire) && live <= 4096 {
            return;
        }
        let (mut n_dated, mut n_miss, mut n_walk) = (0u64, 0u64, 0u64);
        for (pos, seq) in take_dated() {
            n_dated += 1;
            if idx {
                // (The newest id still Pending at this packet, as the scan below picks.)
                let mut found = None;
                if let Some(ids) = self.idx.get_mut(&pos) {
                    while let Some(v) = ids.pop() {
                        n_walk += 1;
                        if matches!(self.map.get(&v), Some(VState::Pending { pos: p, .. }) if *p == pos) {
                            found = Some(v);
                            break;
                        }
                    }
                    if ids.is_empty() {
                        self.idx.remove(&pos);
                    }
                }
                let Some(vid) = found else {
                    n_miss += 1;
                    continue;
                };
                self.gone += 1;
                if let Some(VState::Pending { pos, log, run, seq: cell }) = self.map.remove(&vid) {
                    cell.store(seq, Ordering::Release);
                    copy::count(K_CONF);
                    if run {
                        copy::count(K_CONF_RUN);
                    }
                    self.map.insert(vid, VState::Conf { seq, pos, log });
                }
                continue;
            }
            let map = &self.map;
            let Some(i) = self.pending.iter().rposition(|v| matches!(map.get(v), Some(VState::Pending { pos: p, .. }) if *p == pos)) else {
                n_miss += 1;
                n_walk += self.pending.len() as u64;
                continue;
            };
            n_walk += (self.pending.len() - i) as u64;
            let vid = self.pending.remove(i);
            if let Some(VState::Pending { pos, log, run, seq: cell }) = self.map.remove(&vid) {
                cell.store(seq, Ordering::Release);
                copy::count(K_CONF);
                if run {
                    copy::count(K_CONF_RUN);
                }
                self.map.insert(vid, VState::Conf { seq, pos, log });
            }
        }
        copy::add(K_ABS_DATED, n_dated);
        copy::add(K_ABS_MISS, n_miss);
        copy::add(K_ABS_WALK, n_walk);
        if idx && self.pending.len() - self.gone.min(self.pending.len()) > 4096 {
            // (The matched ids left in the list go first, then the same trim.)
            let map = &self.map;
            self.pending.retain(|v| matches!(map.get(v), Some(VState::Pending { .. })));
            self.gone = 0;
        }
        // (Bit 8: only live ids count, so matched ids left in the list never push a Pending
        // version into the trim.)
        let left = if idx { self.gone.min(self.pending.len()) } else { 0 };
        if self.pending.len() - left > 4096 {
            // (Never dated: their batches were not found.)
            let n = self.pending.len() - 2048;
            let old: Vec<u64> = self.pending.drain(..n).collect();
            for vid in old {
                if matches!(self.map.get(&vid), Some(VState::Pending { .. })) {
                    self.refuse(vid, VR_NO_DATE);
                }
            }
            if idx {
                self.prune_idx();
            }
        }
    }

    /// The position write log of the versions `ids` is now `log` (a piece the committer ran the rest
    /// of: the recorder's writes, then its own).
    pub(super) fn set_log(&mut self, p: &Piece, upto: u64, log: &Arc<WLog>) {
        for v in p.versions.list.iter().filter(|v| v.pos < upto) {
            match self.map.get_mut(&v.id) {
                Some(VState::Pending { log: l, .. }) | Some(VState::Conf { log: l, .. }) => *l = log.clone(),
                _ => {}
            }
        }
    }

    /// Why `v` cannot be confirmed from its inputs (None: it can): the first inputs check, from its
    /// own `p0` on and in its own piece.
    ///
    /// Lane RCK, `tune core2_rck` 3 and up: `pre` is the recorder's pre-check, valid (`result_check` passes it
    /// only then). A version it walked the inputs of takes the recorder's hit, else the first write of the
    /// entries pushed after its walk. Level 4 walks both ways and the walk from the front stands.
    ///
    /// Level 6 and up: `pw` is the committer's one walk of the piece. A version in `pre.vin` takes the recorder's
    /// hit, else the walk's, over the inputs the recorder kept (not rebuilt), then the position write log.
    fn why_not_inputs(&self, v: &Version, wlog: &WLog, pre: Option<&exec::PreCheck>, pw: Option<&exec::PieceWalk>) -> Option<usize> {
        if v.p0 == 0 {
            return Some(VR_UNPLANNED);
        }
        if let (Some(c), Some(w)) = (pre, pw) {
            if let Some(k) = c.vin.iter().position(|e| e.0 == v.id) {
                if let Some(inp) = c.vinp.get(k) {
                    w.used.set(w.used.get() + 1);
                    if c.vin[k].1.or(w.vin.get(k).copied().flatten()).is_some() {
                        return Some(VR_INPUTS);
                    }
                    if wlog.iter().any(|&(pos, a, n)| pos < v.pos && inp.overlaps(a, n)) {
                        return Some(VR_INPUTS_PIECE);
                    }
                    return None;
                }
            }
        }
        let inp = version_inputs(v);
        if !inp.is_empty() {
            let lvl = super::super::tune::core2_rck();
            let rec = if lvl >= 3 { pre.and_then(|c| c.vin.iter().find(|e| e.0 == v.id).map(|e| (c, e.1))) } else { None };
            let hit = match rec {
                // (Level 4 alone walks both ways to compare; at 3 and at 5 and up the recorder's walk decides.)
                Some((c, h)) if lvl != 4 => {
                    exec::rck_add(exec::K_VIN_PRE_USED, 1);
                    h.or_else(|| exec::hist_hit_from(&inp, v.p0, c.start))
                }
                Some((c, h)) => {
                    exec::rck_add(exec::K_VIN_PRE_USED, 1);
                    let old = front_walk(&inp, v.p0);
                    let new = h.or_else(|| exec::hist_hit_from(&inp, v.p0, c.start));
                    exec::rck_add(exec::K_CMP, 1);
                    if old.is_some() != new.is_some() {
                        exec::rck_add(exec::K_DIS, 1);
                    }
                    old
                }
                None => front_walk(&inp, v.p0),
            };
            if hit.is_some() {
                return Some(VR_INPUTS);
            }
            if wlog.iter().any(|&(pos, a, n)| pos < v.pos && inp.overlaps(a, n)) {
                return Some(VR_INPUTS_PIECE);
            }
        }
        None
    }

    /// Why a version a recorder recorded cannot be confirmed (None: it can).
    fn why_not(&self, p: &Piece, v: &Version, wlog: &WLog, pre: Option<&exec::PreCheck>, pw: Option<&exec::PieceWalk>) -> Option<usize> {
        if let Some(r) = self.why_not_inputs(v, wlog, pre, pw) {
            return Some(r);
        }
        for t in &v.through {
            let r = one(t.lo, t.hi - t.lo);
            if let Some(tv) = p.versions.list.iter().find(|x| x.id == t.vid) {
                // (Made earlier in this piece: confirmed above, if it could be.)
                if !matches!(self.map.get(&tv.id), Some(VState::Pending { .. }) | Some(VState::Conf { .. })) {
                    return Some(VR_THROUGH_REF);
                }
                if wlog.iter().any(|&(pos, a, n)| pos > tv.pos && pos < t.pkt && r.overlaps(a, n)) {
                    return Some(VR_THROUGH_ENDED);
                }
            } else {
                match self.look(t.vid) {
                    Look::Conf(seq, pos, log) => {
                        if log.iter().any(|&(p2, a, n)| p2 > pos && r.overlaps(a, n)) || exec::hist_ended(&[(&r, seq)]).is_some() {
                            return Some(VR_THROUGH_ENDED);
                        }
                    }
                    _ => return Some(VR_THROUGH_REF),
                }
            }
        }
        None
    }

    /// Confirms the versions a recorder recorded, those of `p` at packets before `upto` (the
    /// committer runs the rest): each that passes is pending until its batch is dated.
    pub(super) fn confirm_recorded(&mut self, p: &Piece, upto: u64, wlog: &Arc<WLog>, pre: Option<&exec::PreCheck>, pw: Option<&exec::PieceWalk>) {
        for v in p.versions.list.iter().filter(|v| v.pos < upto) {
            match self.why_not(p, v, wlog, pre, pw) {
                None => self.set_pending(v.id, v.pos, wlog.clone(), false, &v.seq),
                Some(r) => {
                    v.seq.store(u64::MAX, Ordering::Release);
                    self.refuse(v.id, r)
                }
            }
        }
        // (Level 6 and up: the versions decided from the piece's walk, counted once.)
        if let Some(w) = pw {
            exec::rck_add(exec::K_VIN_PRE_USED, w.used.get());
        }
    }

    /// Enters the versions of `p` at packets from `from` on, which the committer ran: `m` is what
    /// its executor made of each, in order (`Committer::verify_versions`); `log` its run's writes.
    pub(super) fn add_run(&mut self, p: &Piece, from: u64, m: &[Match], log: &Arc<WLog>) {
        for (k, v) in p.versions.list.iter().filter(|v| v.pos >= from).enumerate() {
            let why = match m.get(k).copied().unwrap_or(Match::NoExec) {
                Match::Differ => Some(VR_DIFFER),
                Match::NoExec => Some(VR_NO_EXEC),
                Match::Agree => self.why_not_inputs(v, log, None, None),
            };
            match why {
                None => self.set_pending(v.id, v.pos, log.clone(), true, &v.seq),
                Some(r) => {
                    v.seq.store(u64::MAX, Ordering::Release);
                    self.refuse(v.id, r)
                }
            }
        }
    }

    /// Check 4f for a recorder's result: the first reason to re-record it (None: every version it
    /// was served passes). The versions the piece made were confirmed first (`confirm_recorded`).
    pub(super) fn check_reads(&mut self, p: &Piece, vreads: &[VRead], wlog: &WLog) -> Option<Rerecord> {
        copy::add(K_READS_CHECKED, vreads.len() as u64);
        let mut hist: Vec<(&Ranges, u64)> = Vec::new();
        for r in vreads {
            if r.foreign.is_some() {
                // (A compute queue's version: not in this table, checked by `cplan::check_foreign`.)
                continue;
            }
            if r.own {
                let Some(v) = p.versions.list.iter().find(|v| v.id == r.vid) else { return Some(Rerecord::VersionRefused) };
                if !matches!(self.look(r.vid), Look::Pending | Look::Conf(..)) {
                    return Some(Rerecord::VersionRefused);
                }
                // (The recorder hid the version at its own writes: this is the same, in the log.)
                if wlog.iter().any(|&(pos, a, n)| pos > v.pos && pos < r.pkt && r.ranges.overlaps(a, n)) {
                    return Some(Rerecord::VersionEnded);
                }
                continue;
            }
            match self.look(r.vid) {
                Look::Conf(seq, pos, log) => {
                    if log.iter().any(|&(p2, a, n)| p2 > pos && r.ranges.overlaps(a, n)) {
                        return Some(Rerecord::VersionEnded);
                    }
                    hist.push((&r.ranges, seq));
                }
                Look::Pending => {
                    // (Pushed, and no batch was found for its dispatch.)
                    self.refuse(r.vid, VR_NO_DATE);
                    return Some(Rerecord::VersionRefused);
                }
                Look::Bad => return Some(Rerecord::VersionRefused),
            }
        }
        if exec::hist_ended(&hist).is_some() {
            return Some(Rerecord::VersionEnded);
        }
        None
    }

    /// The confirmed versions of `p` a recorder recorded (packets before `upto`) become global
    /// entries, dated with their batches, unless a write of the piece after them ended them: its
    /// own executor made none of them, and the committer's later reads are served from the table.
    pub(super) fn publish(&mut self, p: &Piece, upto: u64, wlog: &WLog) {
        // (Lane OTH, `tune core2_oth` 1 or more: counting only, the cycles of the call and of `add_version`.)
        let count = super::oth::on();
        let tp = if count { super::tsc() } else { 0 };
        let (mut add_cyc, mut published) = (0u64, 0u64);
        // (Lane OTH, `tune core2_oth` 3, read once for the call: the versions are collected and entered in one
        // lock of the table, in the same order.)
        let batch = super::oth::level() >= 3;
        let mut list: Vec<(&Version, u64)> = Vec::new();
        for v in p.versions.list.iter().filter(|v| v.pos < upto) {
            let Some(VState::Conf { seq, .. }) = self.map.get(&v.id) else { continue };
            let seq = *seq;
            let dst = one(v.dst.0, v.dst.1);
            if wlog.iter().any(|&(pos, a, n)| pos > v.pos && dst.overlaps(a, n)) {
                continue;
            }
            if batch {
                list.push((&**v, seq));
                published += 1;
            } else if count {
                let ta = super::tsc();
                forward::add_version(v, seq);
                add_cyc += super::tsc().wrapping_sub(ta);
                published += 1;
            } else {
                forward::add_version(v, seq);
            }
            copy::count(K_PUBLISHED);
        }
        if !list.is_empty() {
            let ta = super::tsc();
            forward::add_versions(&list);
            add_cyc += super::tsc().wrapping_sub(ta);
        }
        if count {
            super::oth::note_publish(published, super::tsc().wrapping_sub(tp), add_cyc);
        }
    }
}
