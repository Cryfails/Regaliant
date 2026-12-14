//! The conditions of the guarded lookup path of a draw (owner G488, unit FW; diagnosis B of `l19/fw-diag.md`).
//!
//! A draw whose descriptors the GPU wrote (`binding_jobs != 0`) is prepared through the guarded lookup path. The path answers
//! `draw_lookup_outputs_unproven` on any of about fifteen conditions, and all of them give the same name, so a run cannot tell which
//! one holds. Here each condition is counted by its own name (one relaxed add per refused draw; the refusal is unchanged), and the
//! count prints at every power of two draws, so a run names the condition that holds. The counters are `COUNTS`; `row` is the status
//! row text (`NFRAME LIVE lookup_guard <name>=<n>,...`).
//!
//! One condition was a proof, not a limit (G487): a draw tainted by a carried reason (`unrun.tainted_now()`) was refused here,
//! though a live call publishes a tainted command like a clean one (`publishes_tainted`) and the carry list names this taint as a
//! reason that runs. `taint_closes_lookup` is the one rule: the taint closes the path only where it does not publish (a `--run-all`
//! replay), so a live draw runs and a strict or run-all replay refuses as before.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::super::issue::seam::UnrunBook;

pub(crate) const NAMES: [&str; 14] = [
    "not_bindless", "run_all", "tainted", "jobs_mismatch", "tess", "mesh", "geometry", "two_faces", "depth_target",
    "color_suppressed", "group_state", "writes_memory", "split_pieces", "track_writes",
];
pub(crate) const SPLIT_PIECES: usize = 12;
pub(crate) const TRACK_WRITES: usize = 13;

pub(crate) static COUNTS: [AtomicU64; NAMES.len()] = [const { AtomicU64::new(0) }; NAMES.len()];

/// What each condition of the path saw, in the order the path tests them (the first that holds is the draw's refusal).
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Inputs {
    pub not_bindless: bool,
    pub run_all: bool,
    pub tainted: bool,
    pub jobs_mismatch: bool,
    pub tess: bool,
    pub mesh: bool,
    pub geometry: bool,
    pub two_faces: bool,
    pub depth_target: bool,
    pub color_suppressed: bool,
    pub group_state: bool,
    pub writes_memory: bool,
    /// The PRT plan cuts the draw into pieces or a scratch round trip (decided after the plan; the guard cannot be open then).
    pub split_pieces: bool,
    /// A stage of the draw stores through an unbounded range, so its writes cannot be tracked.
    pub track_writes: bool,
}

impl Inputs {
    /// The index in `NAMES` of the first condition that holds, or None when the path is open.
    pub(super) fn first(&self) -> Option<usize> {
        [
            self.not_bindless, self.run_all, self.tainted, self.jobs_mismatch, self.tess, self.mesh, self.geometry, self.two_faces,
            self.depth_target, self.color_suppressed, self.group_state, self.writes_memory, self.split_pieces, self.track_writes,
        ]
        .iter()
        .position(|&holds| holds)
    }
}

/// What a draw does with the guarded lookup path (owner G488, unit FW2, fixlist L4).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Route {
    /// The draw has no descriptors the GPU wrote: the ordinary unguarded route, as it always was.
    Plain,
    /// The guard is open: the guarded path, as it always was.
    Guarded,
    /// A condition closed the guard and the call does not carry (a strict replay): the draw is refused, counted by the condition.
    Refuse(usize),
    /// A condition closed the guard and the call carries (G487): the same jobs go through the unguarded resolve and the draw runs tainted
    /// (`unguarded_taint`). The condition is a limit of the guarded form, not a missing input.
    Unguarded(usize),
}

/// The route for a draw that has (`has_jobs`) or has not descriptors the GPU wrote, whose conditions gave `closed` (`Inputs::first`), under a
/// call that does (`carry`) or does not carry.
pub(super) fn route(has_jobs: bool, closed: Option<usize>, carry: bool) -> Route {
    match (has_jobs, closed) {
        (false, _) => Route::Plain,
        (true, None) => Route::Guarded,
        (true, Some(index)) if carry => Route::Unguarded(index),
        (true, Some(index)) => Route::Refuse(index),
    }
}

/// The taint a draw that ran unguarded carries: `draw_lookup_unguarded:<condition>`.
pub(super) fn unguarded_taint(index: usize) -> String {
    format!("draw_lookup_unguarded:{}", NAMES.get(index).copied().unwrap_or("unknown"))
}

/// Whether the draw's taint closes the lookup path: tainted, and the book does not publish a tainted command (a `--run-all` replay).
/// A live call publishes it, so the carried reason does not refuse the draw (G487).
pub(super) fn taint_closes_lookup(unrun: &UnrunBook<'_>) -> bool {
    unrun.tainted_now() && !unrun.publishes_tainted()
}

/// Counts a refusal by condition `index` and prints the row at every power of two total.
pub(super) fn note(index: usize) {
    let Some(counter) = COUNTS.get(index) else { return };
    counter.fetch_add(1, Relaxed);
    let total: u64 = COUNTS.iter().map(|count| count.load(Relaxed)).sum();
    if total.is_power_of_two() {
        crate::info!("{}", row());
    }
}

/// `NFRAME LIVE lookup_guard <name>=<n>,...` for the conditions that refused a draw, or `none`.
pub(crate) fn row() -> String {
    let parts: Vec<String> = NAMES
        .iter()
        .zip(&COUNTS)
        .filter_map(|(name, count)| {
            let count = count.load(Relaxed);
            (count != 0).then(|| format!("{name}={count}"))
        })
        .collect();
    format!("NFRAME LIVE lookup_guard {}", if parts.is_empty() { "none".to_string() } else { parts.join(",") })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::native_frame::issue::seam::{LiveBook, Unrun};

    fn open() -> Inputs {
        Inputs::default()
    }

    /// Each condition alone names itself, and an open path names nothing.
    #[test]
    fn lookup_guard_each_condition_has_its_own_name() {
        assert_eq!(open().first(), None);
        let set: [fn(&mut Inputs); 14] = [
            |i| i.not_bindless = true, |i| i.run_all = true, |i| i.tainted = true, |i| i.jobs_mismatch = true, |i| i.tess = true,
            |i| i.mesh = true, |i| i.geometry = true, |i| i.two_faces = true, |i| i.depth_target = true,
            |i| i.color_suppressed = true, |i| i.group_state = true, |i| i.writes_memory = true, |i| i.split_pieces = true,
            |i| i.track_writes = true,
        ];
        for (index, set) in set.iter().enumerate() {
            let mut inputs = open();
            set(&mut inputs);
            assert_eq!(inputs.first(), Some(index), "{}", NAMES[index]);
        }
        assert_eq!(NAMES.len(), 14);
        assert_eq!(NAMES[SPLIT_PIECES], "split_pieces");
        assert_eq!(NAMES[TRACK_WRITES], "track_writes");
    }

    /// With several conditions true the first in the path's order is the refusal (the order the path tested them in).
    #[test]
    fn lookup_guard_the_first_holding_condition_in_path_order_is_counted() {
        let inputs = Inputs { tess: true, writes_memory: true, mesh: true, ..open() };
        assert_eq!(inputs.first(), Some(4));
    }

    /// One add per refused draw, by the condition's own counter; the row names only counters that moved.
    #[test]
    fn lookup_guard_note_adds_one_to_its_own_counter_and_the_row_names_it() {
        let before = COUNTS[11].load(Relaxed);
        let others = COUNTS[0].load(Relaxed);
        note(11);
        assert_eq!(COUNTS[11].load(Relaxed), before + 1);
        assert_eq!(COUNTS[0].load(Relaxed), others, "a condition that did not hold is not counted");
        assert!(row().contains("writes_memory="), "{}", row());
        assert!(row().starts_with("NFRAME LIVE lookup_guard "));
        note(NAMES.len());
    }

    /// Every condition of the path, held alone, runs the draw unguarded and tainted by its own name under a call that carries (a live call, a
    /// run-all replay), and is refused by the same name as before under a strict replay. The must-change-nothing cases: an open guard is the
    /// guarded path under either call, and a draw with no GPU written descriptors never meets the guard.
    #[test]
    fn lookup_guard_a_closed_guard_runs_the_unguarded_resolve_tainted_per_condition() {
        for index in 0..NAMES.len() {
            assert_eq!(route(true, Some(index), true), Route::Unguarded(index), "{}", NAMES[index]);
            assert_eq!(route(true, Some(index), false), Route::Refuse(index), "{}", NAMES[index]);
            assert_eq!(unguarded_taint(index), format!("draw_lookup_unguarded:{}", NAMES[index]));
            // A draw without descriptors the GPU wrote never meets the guard, whatever the conditions say.
            assert_eq!(route(false, Some(index), true), Route::Plain);
            assert_eq!(route(false, Some(index), false), Route::Plain);
        }
        for carry in [false, true] {
            assert_eq!(route(true, None, carry), Route::Guarded, "an open guard draws as today (carry = {carry})");
            assert_eq!(route(false, None, carry), Route::Plain);
        }
        assert_eq!(unguarded_taint(NAMES.len()), "draw_lookup_unguarded:unknown");
    }

    /// The two conditions decided after the PRT plan keep their own positions and names, and an input set that leaves them false is open.
    #[test]
    fn lookup_guard_the_late_conditions_are_the_last_two_in_path_order() {
        let late = Inputs { split_pieces: true, track_writes: true, ..open() };
        assert_eq!(late.first(), Some(SPLIT_PIECES));
        assert_eq!(Inputs { track_writes: true, ..open() }.first(), Some(TRACK_WRITES));
        assert_eq!(Inputs { writes_memory: true, track_writes: true, ..open() }.first(), Some(11), "an earlier condition still wins");
    }

    /// A tainted live draw runs the lookup path (its taint is a carried reason that publishes); a tainted `--run-all` replay and a draw
    /// the taint does not touch behave as before: the replay refuses, the clean draw is open.
    #[test]
    fn lookup_guard_a_tainted_live_draw_is_not_refused_and_a_run_all_replay_still_is() {
        let shared = LiveBook::default();
        let mut delta = Unrun::default();
        let mut live = UnrunBook::live_call(&shared, &mut delta);
        assert!(!taint_closes_lookup(&live), "clean: open, as today");
        live.taint_begin();
        live.taint_note("unrun_writer_read", 0x10, &[7]);
        assert!(live.tainted_now());
        assert!(!taint_closes_lookup(&live), "a live tainted draw runs the path");

        let mut run_all = Unrun { run_all: true, ..Unrun::default() };
        let mut replay = UnrunBook::replay(&mut run_all);
        assert!(!taint_closes_lookup(&replay), "clean: open, as today");
        replay.taint_begin();
        replay.taint_note("unrun_writer_read", 0x10, &[7]);
        assert!(taint_closes_lookup(&replay), "a run-all replay's tainted draw is refused as before");
    }
}
