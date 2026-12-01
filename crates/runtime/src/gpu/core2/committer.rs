//! The committer (on gpu-gfx): it takes the planner's pieces in order and runs every one of
//! them itself with the full command processor (the recorder pool comes in a later slice). Each
//! piece is checked first against what the planner walked: its command words, the indirect
//! buffer packets before it, the words the walk read, and the state it was planned to start
//! from. A miss makes the committer run the rest of the submission itself (a horizon) and the
//! planner starts again from its true state.

use super::piece::*;
use super::planner::{self, Take};
use super::{C_CM_CMDS, C_CM_HORIZON_RUNS, C_CM_NS, C_CM_PIECES, C_CM_WAIT_NS, C_MISS_CHAIN, C_MISS_HASH, C_MISS_LOST, C_MISS_ORDER, C_MISS_READS, C_MISS_STATE, C_RESTARTS, add, count};
use super::super::cp::Cp;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Instant;

/// State differences logged.
static LOGGED: AtomicU32 = AtomicU32::new(0);

/// Where the submission stands, for a fallback.
enum Pos {
    Start,
    /// Inside the top-level buffers: the piece last run.
    Mid(Arc<Piece>),
    /// This many top-level buffers are done.
    Bufs(usize),
}

pub struct Committer {
    /// The planner's generation.
    gen: u64,
    /// The planner needs a start at the next submission.
    restart: bool,
}

impl Committer {
    pub fn new() -> Committer {
        Committer { gen: 0, restart: true }
    }

    /// The command processor's state was set from a saved one: the planner's chain is wrong.
    pub fn state_jumped(&mut self) {
        self.restart = true;
    }

    /// Core2 stops (`tune core2` 0): nothing more is planned.
    pub fn leave(&mut self) {
        planner::leave();
        self.restart = true;
    }

    /// Runs title submission `index` from the planner's pieces.
    pub fn run_submission(&mut self, cp: &mut Cp, index: u64, bufs: &[(u64, u32)], at: Instant) {
        let t0 = Instant::now();
        let mut wait_ns = 0u64;
        cp.submitted_at = Some(at);
        cp.sub_index = index;
        cp.new_submission();
        super::super::scout::ensure_started();
        if self.restart {
            // (From the command processor's own state at this submission's start.)
            self.gen = planner::start(cp.walk_start(), index, bufs);
            self.restart = false;
            count(C_RESTARTS);
        } else {
            planner::offer(index, bufs);
        }
        let nbufs = bufs.len();
        let mut pos = Pos::Start;
        loop {
            let p = match planner::take(self.gen, &mut wait_ns) {
                Take::Got(p) => p,
                Take::Lost | Take::Timeout => {
                    count(C_MISS_LOST);
                    self.fallback(cp, bufs, &pos);
                    break;
                }
            };
            if p.sub != index {
                count(C_MISS_ORDER);
                self.fallback(cp, bufs, &pos);
                break;
            }
            match p.end {
                PieceEnd::Buffer => {
                    cp.core2_buffer_end(p.top_buf, nbufs);
                    pos = Pos::Bufs(p.top_buf + 1);
                    continue;
                }
                PieceEnd::Submission => break,
                PieceEnd::None => {}
            }
            if p.kind == PieceKind::Horizon {
                self.horizon(cp, bufs, &p.rest, p.top_buf);
                break;
            }
            if self.check(cp, &p) {
                self.horizon(cp, bufs, &p.rest, p.top_buf);
                break;
            }
            // (Its timestamps are written: the planner did.)
            cp.core2_set_ts_planned(true);
            cp.core2_run(p.from, ((p.to - p.from) / 4) as u32, p.depth, p.top_buf, nbufs);
            count(C_CM_PIECES);
            add(C_CM_CMDS, p.cost as u64);
            pos = Pos::Mid(p);
        }
        add(C_CM_NS, t0.elapsed().as_nanos() as u64);
        add(C_CM_WAIT_NS, wait_ns);
    }

    /// The checks of a piece before it runs. True: a miss was found (counted).
    fn check(&mut self, cp: &Cp, p: &Piece) -> bool {
        if Cp::core2_hash_range(p.from, ((p.to - p.from) / 4) as u32) != p.hash {
            count(C_MISS_HASH);
            return true;
        }
        if p.chk.iter().any(|&(a, dw, h)| Cp::core2_hash_range(a, dw) != h) {
            count(C_MISS_CHAIN);
            return true;
        }
        if !p.walk_reads.is_empty() {
            let reads: Vec<(u64, u32)> = p.walk_reads.iter().map(|r| (r.addr, r.value)).collect();
            if Cp::core2_reads_differ(&reads).is_some() {
                count(C_MISS_READS);
                return true;
            }
        }
        if let Some((diffs, fields)) = cp.core2_state_diff(&p.start.walk) {
            count(C_MISS_STATE);
            if LOGGED.fetch_add(1, Ordering::Relaxed) < 20 {
                crate::info!(
                    "core2: submission {} piece {} at {:#x}: the planned start state differs from the command processor's: registers (space 0 ctx, 1 sh, 2 uc; index) {:?}, other fields agree {}",
                    p.sub,
                    p.id,
                    p.from,
                    diffs,
                    fields
                );
            }
            return true;
        }
        false
    }

    /// Runs `rest` (what is left of the buffer it was in and its callers) and the submission's
    /// later top-level buffers with the full command processor; the planner starts again after
    /// the submission.
    fn horizon(&mut self, cp: &mut Cp, bufs: &[(u64, u32)], rest: &[(u64, u32, u32)], top_buf: usize) {
        count(C_CM_HORIZON_RUNS);
        cp.core2_set_ts_planned(false);
        let nbufs = bufs.len();
        for &(addr, dwords, depth) in rest {
            cp.core2_run_rest(addr, dwords, depth, top_buf, nbufs);
        }
        self.run_bufs(cp, bufs, top_buf + 1);
        self.restart = true;
    }

    /// Top-level buffers `from` on, as the old core runs them.
    fn run_bufs(&mut self, cp: &mut Cp, bufs: &[(u64, u32)], from: usize) {
        let nbufs = bufs.len();
        for (i, &(addr, size)) in bufs.iter().enumerate().skip(from) {
            cp.core2_run_rest(addr, size, 0, i, nbufs);
        }
    }

    /// The planner cannot go on with this submission: the committer runs what is left.
    fn fallback(&mut self, cp: &mut Cp, bufs: &[(u64, u32)], pos: &Pos) {
        match pos {
            Pos::Mid(p) => self.horizon(cp, bufs, &p.rest_to, p.top_buf),
            Pos::Bufs(n) => {
                count(C_CM_HORIZON_RUNS);
                cp.core2_set_ts_planned(false);
                self.run_bufs(cp, bufs, *n);
                self.restart = true;
            }
            Pos::Start => {
                count(C_CM_HORIZON_RUNS);
                cp.core2_set_ts_planned(false);
                self.run_bufs(cp, bufs, 0);
                self.restart = true;
            }
        }
    }
}
