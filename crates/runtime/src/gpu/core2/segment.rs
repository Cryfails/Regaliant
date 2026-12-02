//! Lane PASS, part A (`tune core2_pass` 1): mixed pieces. A piece may hold committer-packet runs (a label
//! write, a wait that meets, other packets only the committer performs) between the segments a recorder
//! records. The planner cuts such pieces with `route`; the recorder records each segment and the
//! committer runs the packets between them, checking each later segment on its way in (`commit`). With
//! `core2_pass` 0 nothing in this file is entered but the counters' report and `route`, which the
//! planner's shadow count (`core2_pcount`) calls.

use super::piece::WaitTag;
use crate::hle::libs::agc_cmd::{DS_MAGIC, op, pop};
use std::sync::atomic::{AtomicU64, Ordering};

/// Most committer-packet runs a piece holds: the recorder then has at most `SEG_MAX + 1` batches parked
/// (a deferred recorder executor has `HELD_SLOTS` 12 slots, exec.rs).
pub(super) const SEG_MAX: u32 = 10;

/// What part A does with a packet.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Route {
    /// Recorded in the piece.
    Through,
    /// Left to the committer inside the piece: the kind of run it starts (0 a wait, 1 a memory write,
    /// 2 any other packet).
    Committer(usize),
    /// A piece of its own, cut before and after.
    Block,
}

/// The route of a packet that is not a horizon, an indirect buffer, a FLIP or a register WRITE_DATA (the
/// planner handles those first). `bar`: `Cp::core2_is_barrier`. `wait`: for WAIT_REG_MEM and
/// WAIT_REG_MEM64, the tag the planner found (None: a wait on a register or on memory it cannot class);
/// ignored for other packets. Design 1.3, column A.
pub(super) fn route(opc: u32, n: u64, p: &dyn Fn(u64) -> u32, bar: bool, wait: Option<WaitTag>) -> Route {
    let mut r = if bar { Route::Committer(2) } else { Route::Through };
    match opc {
        op::EVENT_WRITE | op::ACQUIRE_MEM => r = Route::Through,
        op::WRITE_DATA => r = Route::Committer(1),
        op::RELEASE_MEM => {
            let c = p(1);
            let (int_sel, data_sel) = ((c >> 24) & 7, (c >> 29) & 7);
            r = if matches!(int_sel, 0 | 3) {
                // (A title timestamp is skipped; other data is a memory write. No data at all is in no
                // row of the design's table: counted as other.)
                match data_sel {
                    3 | 4 => Route::Through,
                    0 => Route::Committer(2),
                    _ => Route::Committer(1),
                }
            } else {
                Route::Committer(2)
            };
        }
        op::NOP if n >= 2 && p(0) == DS_MAGIC => {
            r = match p(1) {
                pop::CONTEXT_STATE | pop::PUSH_MARKER | pop::SET_MARKER | pop::POP_MARKER => Route::Through,
                _ => Route::Block,
            };
        }
        op::WAIT_REG_MEM | op::WAIT_REG_MEM64 => {
            r = if matches!(wait, Some(WaitTag::W1 | WaitTag::W2)) { Route::Committer(0) } else { Route::Block };
        }
        _ => {}
    }
    r
}

// Counters. Planner side: the real closes and the pieces with versions and a committer packet. Committer
// side: the segment loop.
/// Pieces the committer took through the segment loop.
pub(super) const SC_PIECES: usize = 0;
/// Committer-packet runs the loop ran (segment boundaries), by kind: wait, memory write, other.
pub(super) const SC_RUN: usize = 1;
/// Slow waits a run passed: the piece's later segments were dropped.
pub(super) const SC_SLOW: usize = 4;
/// Recorders stopped inside a segment (the piece went on "in part" from there).
pub(super) const SC_STOP: usize = 5;
/// Real cuts before a committer packet: the open piece held `SEG_MAX` runs, or held versions.
pub(super) const SC_CAP: usize = 6;
pub(super) const SC_VER: usize = 7;
/// Pieces cut with versions and a committer packet (must stay 0).
pub(super) const SC_VER_CPK: usize = 8;
/// Level 2: runs that changed the command processor's state (must stay 0).
pub(super) const SC_STATE: usize = 9;
/// Segments pushed.
pub(super) const SC_PUSHED: usize = 10;
const SC_N: usize = 11;
static SC: [AtomicU64; SC_N] = [const { AtomicU64::new(0) }; SC_N];

/// The segment loop's cycles: runs, submits, submits on an empty open batch, checks, push.
pub(super) const SY_RUN: usize = 0;
pub(super) const SY_SUBMIT: usize = 1;
pub(super) const SY_SUBMIT_EMPTY: usize = 2;
pub(super) const SY_CHECK: usize = 3;
pub(super) const SY_PUSH: usize = 4;
static SY: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

#[inline]
pub(super) fn sc_add(i: usize, v: u64) {
    SC[i].fetch_add(v, Ordering::Relaxed);
}

#[inline]
pub(super) fn sy_add(i: usize, t0: u64) {
    SY[i].fetch_add(super::tsc().wrapping_sub(t0), Ordering::Relaxed);
}

/// `profile reset`.
pub fn seg_reset() {
    for x in SC.iter().chain(SY.iter()) {
        x.store(0, Ordering::Relaxed);
    }
}

/// The part A text of the `core2` line: empty while `core2_pass` is 0 and nothing was counted. `hz`:
/// TSC cycles a second.
pub fn seg_report(flips: f64, hz: f64) -> String {
    let g = |i: usize| SC[i].load(Ordering::Relaxed);
    let pass = super::super::tune::core2_pass();
    if pass == 0 && SC.iter().all(|x| x.load(Ordering::Relaxed) == 0) && SY.iter().all(|x| x.load(Ordering::Relaxed) == 0) {
        return String::new();
    }
    let per = |n: u64| n as f64 / flips;
    let ms = |i: usize| SY[i].load(Ordering::Relaxed) as f64 * 1e3 / hz / flips;
    format!(
        "segments (tune core2_pass {pass}): pieces through the segment loop a flip {:.1}, segments pushed {:.1}; committer-packet runs a flip: wait {:.1}, memory write {:.1}, other {:.1}; closes before a committer packet a flip: run cap {:.1}, version {:.1}; pieces with versions and a committer packet a flip {:.2} (must be 0); slow-wait drops a flip {:.2}; recorder stops inside a segment a flip {:.2}; segment loop ms a flip: runs {:.2}, submits {:.2} (of them on an empty open batch {:.2}), checks {:.2}, push {:.2}; level 2: state changed by a committer packet a flip {:.2} (must be 0)",
        per(g(SC_PIECES)),
        per(g(SC_PUSHED)),
        per(g(SC_RUN)),
        per(g(SC_RUN + 1)),
        per(g(SC_RUN + 2)),
        per(g(SC_CAP)),
        per(g(SC_VER)),
        per(g(SC_VER_CPK)),
        per(g(SC_SLOW)),
        per(g(SC_STOP)),
        ms(SY_RUN),
        ms(SY_SUBMIT),
        ms(SY_SUBMIT_EMPTY),
        ms(SY_CHECK),
        ms(SY_PUSH),
        per(g(SC_STATE))
    )
}
