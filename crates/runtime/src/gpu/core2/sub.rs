//! Lane SUB: the committer's check-0 submits. `tune core2_sub` 0 (default): nothing here runs. 1 and up:
//! counting only (what the submits that carry only CP writes or labels hold, what came before them, their
//! cost by part and the slot waits of the runs that filled them). Prints on the `core2` line only while the
//! tune is 1 or more or a counter is not 0.

use std::sync::atomic::{AtomicU64, Ordering};

/// Counters (`SC`), by index.
/// Submits with CP writes or labels only (count, cycles) and after committer commands (count, cycles).
const S_CP_N: usize = 0;
const S_CP_CYC: usize = 1;
const S_CMD_N: usize = 2;
const S_CMD_CYC: usize = 3;
/// The CP-only submits' cycles by part: close, deferred-write wait, push, notes.
const S_PART: usize = 4;
/// Sums of CP writes and labels in the CP-only batches.
const S_WRITES: usize = 8;
const S_LABELS: usize = 9;
/// CP-only batches: with other GPU work, with commands, pure CP writes, begun right after a whole recorded
/// piece, of them pure with no wait, with `submit_request` set, before a result with no batches.
const S_OTHER: usize = 10;
const S_CMDS: usize = 11;
const S_PURE: usize = 12;
const S_WHOLE: usize = 13;
const S_WHOLE_PURE: usize = 14;
const S_REQ: usize = 15;
const S_NOBATCH: usize = 16;
/// Slot waits of the runs that filled the batch (ns, count): CP-only, then after committer commands.
const S_SLOT_CP_NS: usize = 17;
const S_SLOT_CP_N: usize = 18;
const S_SLOT_CMD_NS: usize = 19;
const S_SLOT_CMD_N: usize = 20;
const N_SC: usize = 21;
/// The second set of the same counters, for the submits of the committer's segment loop (`segment::commit`).
static SC: [AtomicU64; 2 * N_SC] = [const { AtomicU64::new(0) }; 2 * N_SC];

#[inline]
fn add(i: usize, n: u64) {
    SC[i].fetch_add(n, Ordering::Relaxed);
}

#[inline]
fn c(i: usize) -> u64 {
    SC[i].load(Ordering::Relaxed)
}

/// `tune core2_sub`.
#[inline]
pub(super) fn level() -> u64 {
    super::super::tune::core2_sub()
}

/// `profile reset`.
pub fn reset() {
    for x in SC.iter() {
        x.store(0, Ordering::Relaxed);
    }
}

/// One real check-0 submit of the committer took `cyc` cycles, in `parts` (close, deferred-write wait, push,
/// notes). `after_cmds`: the committer ran commands since the last one. `mix`: what the open batch held
/// before the call (CP writes, labels, commands, other GPU work, `submit_request`). `open_whole`: the batch
/// was begun by a run right after a whole recorded piece. `waits`: a run had waits. `slot`: slot wait ns and
/// count of the runs since the last check 0. `had`: the result has batches (from the segment loop: the
/// segment, or the union of the segments, has). `seg`: counted in the segment loop's set.
pub(super) fn note_check0(seg: bool, after_cmds: bool, cyc: u64, parts: [u64; 4], mix: [u64; 5], open_whole: bool, waits: bool, slot: (u64, u64), had: bool) {
    let o = if seg { N_SC } else { 0 };
    if after_cmds {
        add(o + S_CMD_N, 1);
        add(o + S_CMD_CYC, cyc);
        add(o + S_SLOT_CMD_NS, slot.0);
        add(o + S_SLOT_CMD_N, slot.1);
        return;
    }
    add(o + S_CP_N, 1);
    add(o + S_CP_CYC, cyc);
    for (k, &p) in parts.iter().enumerate() {
        add(o + S_PART + k, p);
    }
    add(o + S_WRITES, mix[0]);
    add(o + S_LABELS, mix[1]);
    let pure = mix[0] > 0 && mix[2] == 0 && mix[3] == 0;
    if mix[3] > 0 {
        add(o + S_OTHER, 1);
    }
    if mix[2] > 0 {
        add(o + S_CMDS, 1);
    }
    if pure {
        add(o + S_PURE, 1);
    }
    if open_whole {
        add(o + S_WHOLE, 1);
        if pure && !waits {
            add(o + S_WHOLE_PURE, 1);
        }
    }
    if mix[4] != 0 {
        add(o + S_REQ, 1);
    }
    if !had {
        add(o + S_NOBATCH, 1);
    }
    add(o + S_SLOT_CP_NS, slot.0);
    add(o + S_SLOT_CP_N, slot.1);
}

/// Whether anything counted (the line prints).
pub fn active() -> bool {
    level() != 0 || SC.iter().any(|x| x.load(Ordering::Relaxed) != 0)
}

/// The field of the `core2` line for lane SUB (without a separator), or `None`.
pub fn report(flips: f64, hz: f64) -> Option<String> {
    if !active() {
        return None;
    }
    let mut line = format!("check-0 submits (tune core2_sub {}): {}", level(), body(0, flips, hz));
    if c(N_SC + S_CP_N) != 0 || c(N_SC + S_CMD_N) != 0 {
        line.push_str(&format!("; check-0 submits in the segment loop: {}", body(N_SC, flips, hz)));
    }
    Some(line)
}

/// One set of the lane's counters as text (`o` 0: `commit_piece`'s check 0; `N_SC`: the segment loop's).
fn body(o: usize, flips: f64, hz: f64) -> String {
    let per = |i: usize| c(o + i) as f64 / flips;
    let ms = |i: usize| c(o + i) as f64 * 1e3 / hz / flips;
    let nsms = |i: usize| c(o + i) as f64 / 1e6 / flips;
    let mean = |s: usize| c(o + s) as f64 / (c(o + S_CP_N).max(1)) as f64;
    format!(
        "CP-only a flip {:.1} ({:.2} ms: close {:.2}, deferred-write wait {:.2}, push {:.2}, notes {:.2}), after committer commands a flip {:.1} ({:.2} ms); CP-only batches: CP writes (mean) {:.1}, labels (mean) {:.1}, with other GPU work {:.1}, with commands {:.1}, pure CP writes {:.1}, begun right after a whole recorded piece {:.1} (of them pure with no wait {:.1}), a label another queue waits on {:.1}, before a result with no batches {:.1}; slot waits ms a flip in the runs that filled them: CP-only {:.2} (n {:.1}), after committer commands {:.2} (n {:.1})",
        per(S_CP_N),
        ms(S_CP_CYC),
        ms(S_PART),
        ms(S_PART + 1),
        ms(S_PART + 2),
        ms(S_PART + 3),
        per(S_CMD_N),
        ms(S_CMD_CYC),
        mean(S_WRITES),
        mean(S_LABELS),
        per(S_OTHER),
        per(S_CMDS),
        per(S_PURE),
        per(S_WHOLE),
        per(S_WHOLE_PURE),
        per(S_REQ),
        per(S_NOBATCH),
        nsms(S_SLOT_CP_NS),
        per(S_SLOT_CP_N),
        nsms(S_SLOT_CMD_NS),
        per(S_SLOT_CMD_N)
    )
}
