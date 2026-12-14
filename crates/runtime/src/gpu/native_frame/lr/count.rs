//! Piece rcount: live census counts by name and by verdict for the live replay.
//!
//! Completed-command observations have their own counts.
//! One process-wide count, by name, of every live hole (the consumers' holes, the refusal rings' holes, the reader's stops) and of every
//! draw and dispatch verdict, so a run of the live engine can print the two census lines the saved-frame replay prints
//! (`replay_cli`: `draws ran clean .., ran tainted .., refused ..; dispatches ...` and `issue::IssueRun::summary`: `native issue: N holes
//! (name count, ...), D draws and P dispatches`) from a snapshot read at any point (a frame end), and the difference of two snapshots is
//! one frame. These are engine statistics, always on, like `flipstats`: they decide nothing and no code path reads them back.
//!
//! Cost: a verdict is one relaxed atomic add; a hole is one add under a leaf lock (the map is touched by nothing that holds another lock
//! while it waits for this one: no call is made with it held); a snapshot copies the map once (a frame end, off the work path).

// (The census printer is the player's; the engine path only notes.)
#![allow(dead_code)]

use parking_lot::Mutex;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};

/// The counts of one process: holes by name, and the verdicts of the draws and the dispatches.
pub struct Counts {
    by_name: Mutex<BTreeMap<&'static str, u64>>,
    observations: Mutex<BTreeMap<&'static str, u64>>,
    draws_clean: AtomicU64,
    draws_refused: AtomicU64,
    disp_clean: AtomicU64,
    disp_refused: AtomicU64,
}

/// What the counts were at one point; `since` is the difference of two (one frame between two frame ends).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Snapshot {
    pub holes: BTreeMap<&'static str, u64>,
    pub draws_clean: u64,
    pub draws_refused: u64,
    pub dispatches_clean: u64,
    pub dispatches_refused: u64,
}

impl Counts {
    pub const fn new() -> Counts {
        Counts {
            by_name: Mutex::new(BTreeMap::new()),
            observations: Mutex::new(BTreeMap::new()),
            draws_clean: AtomicU64::new(0),
            draws_refused: AtomicU64::new(0),
            disp_clean: AtomicU64::new(0),
            disp_refused: AtomicU64::new(0),
        }
    }

    /// `n` holes of `name` (every name is counted, whatever the log's line cap says).
    pub fn note_holes(&self, name: &'static str, n: u64) {
        if n > 0 {
            *self.by_name.lock().entry(name).or_insert(0) += n;
        }
    }

    pub fn note_hole(&self, name: &'static str) {
        self.note_holes(name, 1);
    }

    /// A draw's verdict: `ok` when it ran, else it was refused or skipped (by a name the hole counts hold).
    pub fn note_draw(&self, ok: bool) {
        (if ok { &self.draws_clean } else { &self.draws_refused }).fetch_add(1, Ordering::Relaxed);
    }

    /// A dispatch's verdict: `ok` when it ran, else it was refused or skipped.
    pub fn note_dispatch(&self, ok: bool) {
        (if ok { &self.disp_clean } else { &self.disp_refused }).fetch_add(1, Ordering::Relaxed);
    }

    pub fn snapshot(&self) -> Snapshot {
        // (The verdicts are read after the map: each count only grows, so a snapshot never shows less than an earlier one.)
        let holes = self.by_name.lock().clone();
        Snapshot {
            holes,
            draws_clean: self.draws_clean.load(Ordering::Relaxed),
            draws_refused: self.draws_refused.load(Ordering::Relaxed),
            dispatches_clean: self.disp_clean.load(Ordering::Relaxed),
            dispatches_refused: self.disp_refused.load(Ordering::Relaxed),
        }
    }
}

impl Snapshot {
    /// What was counted after `base` (a snapshot taken earlier of the same counts); a name with nothing new is left out.
    pub fn since(&self, base: &Snapshot) -> Snapshot {
        let holes = self
            .holes
            .iter()
            .filter_map(|(n, c)| {
                let d = c.saturating_sub(base.holes.get(n).copied().unwrap_or(0));
                (d > 0).then_some((*n, d))
            })
            .collect();
        Snapshot {
            holes,
            draws_clean: self.draws_clean.saturating_sub(base.draws_clean),
            draws_refused: self.draws_refused.saturating_sub(base.draws_refused),
            dispatches_clean: self.dispatches_clean.saturating_sub(base.dispatches_clean),
            dispatches_refused: self.dispatches_refused.saturating_sub(base.dispatches_refused),
        }
    }

    /// Every hole, whatever its name.
    pub fn hole_total(&self) -> u64 {
        self.holes.values().sum()
    }

    pub fn draws(&self) -> u64 {
        self.draws_clean + self.draws_refused
    }

    pub fn dispatches(&self) -> u64 {
        self.dispatches_clean + self.dispatches_refused
    }
}

static COUNTS: Counts = Counts::new();

/// The process's counts. A unit test reads its own thread's (a test thread runs the call it checks, and the other tests of the process
/// run beside it, so a shared count could not be compared exactly); nothing else differs.
#[cfg(not(test))]
fn global() -> &'static Counts {
    &COUNTS
}

#[cfg(test)]
fn global() -> &'static Counts {
    thread_local! {
        static OWN: &'static Counts = Box::leak(Box::new(Counts::new()));
    }
    OWN.with(|c| *c)
}

pub fn note_hole(name: &'static str) {
    global().note_hole(name);
}

pub fn note_holes(name: &'static str, n: u64) {
    global().note_holes(name, n);
}

pub fn note_observation(name: &'static str) {
    let mut observations = global().observations.lock();
    let count = observations.entry(name).or_insert(0);
    *count = count.saturating_add(1);
}

/// Cumulative observations by name. Device loss reporting must never wait on this statistics lock.
pub fn observation_rows(phase: &str, nonblocking: bool) -> Vec<String> {
    let observations = &global().observations;
    let counts = if nonblocking {
        let Some(counts) = observations.try_lock() else {
            return vec![format!("NFRAME LIVE OBSERVATIONS phase={phase} state=unavailable reason=counts_busy")];
        };
        counts
    } else {
        observations.lock()
    };
    counts
        .iter()
        .map(|(name, count)| format!("NFRAME LIVE OBSERVATION phase={phase} name={name} count={count}"))
        .collect()
}

pub fn note_draw(ok: bool) {
    global().note_draw(ok);
}

pub fn note_dispatch(ok: bool) {
    global().note_dispatch(ok);
}

pub fn snapshot() -> Snapshot {
    global().snapshot()
}

/// The two lines the census script parses for frame `frame` (`snap`: what the frame counted, `Snapshot::since`), joined by one newline:
/// `frame <n>: draws ran clean X, ran tainted 0, refused Y; dispatches ran clean A, ran tainted 0, refused B` and
/// `frame <n>: native issue: N holes (name c, name c), D draws and P dispatches`. A live command never runs on unproven data (a refusal
/// is a named hole), so the tainted counts are 0; the names are in name order, as the saved-frame summary's are.
pub fn fmt_census(frame: u64, snap: &Snapshot) -> String {
    let named: Vec<String> = snap.holes.iter().map(|(n, c)| format!("{n} {c}")).collect();
    format!(
        "frame {frame}: draws ran clean {}, ran tainted 0, refused {}; dispatches ran clean {}, ran tainted 0, refused {}\nframe {frame}: native issue: {} holes ({}), {} draws and {} dispatches",
        snap.draws_clean,
        snap.draws_refused,
        snap.dispatches_clean,
        snap.dispatches_refused,
        snap.hole_total(),
        named.join(", "),
        snap.draws(),
        snap.dispatches()
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_by_name_and_by_verdict_and_a_snapshot_reads_them() {
        let c = Counts::new();
        assert_eq!(c.snapshot(), Snapshot::default(), "nothing counted yet: an empty snapshot (must change nothing)");
        c.note_hole("a_hole");
        c.note_hole("a_hole");
        c.note_holes("b_hole", 5);
        c.note_holes("zero", 0);
        c.note_draw(true);
        c.note_draw(false);
        c.note_draw(false);
        c.note_dispatch(true);
        c.note_dispatch(true);
        c.note_dispatch(false);
        let s = c.snapshot();
        assert_eq!(s.holes.get("a_hole"), Some(&2));
        assert_eq!(s.holes.get("b_hole"), Some(&5));
        assert!(!s.holes.contains_key("zero"), "a count of nothing names nothing");
        assert_eq!((s.draws_clean, s.draws_refused, s.dispatches_clean, s.dispatches_refused), (1, 2, 2, 1));
        assert_eq!((s.hole_total(), s.draws(), s.dispatches()), (7, 3, 3));
    }

    #[test]
    fn a_snapshot_difference_is_one_frame_and_leaves_out_a_name_with_nothing_new() {
        let c = Counts::new();
        c.note_hole("old");
        c.note_hole("kept");
        c.note_draw(true);
        c.note_dispatch(false);
        let base = c.snapshot();
        c.note_holes("kept", 3);
        c.note_hole("new");
        c.note_draw(false);
        c.note_dispatch(true);
        c.note_dispatch(true);
        let d = c.snapshot().since(&base);
        assert_eq!(d.holes.iter().map(|(n, c)| (*n, *c)).collect::<Vec<_>>(), vec![("kept", 3), ("new", 1)]);
        assert_eq!((d.draws_clean, d.draws_refused, d.dispatches_clean, d.dispatches_refused), (0, 1, 2, 0));
        // The difference of a snapshot with itself is empty (nothing changes), and a base that is ahead never goes below zero.
        assert_eq!(base.since(&base), Snapshot::default());
        assert_eq!(base.since(&c.snapshot()), Snapshot::default());
    }

    #[test]
    fn every_name_past_a_line_cap_is_still_counted_and_many_threads_lose_nothing() {
        let c = Counts::new();
        std::thread::scope(|s| {
            for _ in 0..4 {
                s.spawn(|| {
                    for _ in 0..1000 {
                        c.note_hole("past_cap");
                        c.note_draw(true);
                        c.note_dispatch(false);
                    }
                });
            }
        });
        let s = c.snapshot();
        assert_eq!(s.holes.get("past_cap"), Some(&4000));
        assert_eq!((s.draws_clean, s.dispatches_refused), (4000, 4000));
    }

    #[test]
    fn the_free_functions_count_in_the_process_counts_and_a_snapshot_is_the_difference_of_two() {
        let base = snapshot();
        note_hole("free_fn_hole");
        note_holes("free_fn_hole", 2);
        note_draw(true);
        note_dispatch(false);
        let d = snapshot().since(&base);
        assert_eq!(d.holes.get("free_fn_hole"), Some(&3));
        assert_eq!((d.draws_clean, d.draws_refused, d.dispatches_clean, d.dispatches_refused), (1, 0, 0, 1));
    }

    // The census script's own patterns (`lane_cycle_census.py`, `parse` and its name split), copied literally as strings.
    const RE_DRAWS: &str = r"frame %d: draws ran clean (\d+), ran tainted (\d+), refused (\d+); dispatches ran clean (\d+), ran tainted (\d+), refused (\d+)";
    const RE_ISSUE: &str = r"native issue: (\d+) holes \((.*?)\), (\d+) draws and (\d+) dispatches";
    const RE_SPLIT: &str = r", (?=[a-z_0-9]+[ :(])";
    const RE_NAME: &str = r"(.*) (\d+)$";

    /// A parser of those patterns written out by hand (the crate has no regex engine): the pieces are the same literals, applied as the
    /// script applies them. Returns the draws line's six numbers, and the issue line's hole count, its (name, count) items, draws and dispatches.
    fn parse(text: &str, frame: u64) -> (Option<[u64; 6]>, Option<(u64, Vec<(String, u64)>, u64, u64)>) {
        assert_eq!(RE_DRAWS, r"frame %d: draws ran clean (\d+), ran tainted (\d+), refused (\d+); dispatches ran clean (\d+), ran tainted (\d+), refused (\d+)");
        assert_eq!(RE_ISSUE, r"native issue: (\d+) holes \((.*?)\), (\d+) draws and (\d+) dispatches");
        assert_eq!(RE_SPLIT, r", (?=[a-z_0-9]+[ :(])");
        assert_eq!(RE_NAME, r"(.*) (\d+)$");
        let nums = |s: &str| -> Vec<u64> { s.split(|c: char| !c.is_ascii_digit()).filter(|p| !p.is_empty()).map(|p| p.parse().unwrap()).collect() };
        let mut draws = None;
        let mut issue = None;
        for line in text.lines() {
            let head = format!("frame {frame}: ");
            let Some(rest) = line.strip_prefix(&head) else { continue };
            if let Some(r) = rest.strip_prefix("draws ran clean ") {
                // "X, ran tainted T, refused Y; dispatches ran clean A, ran tainted U, refused B"
                let v = nums(r);
                assert_eq!(v.len(), 6, "{line}");
                assert!(r.contains(", ran tainted ") && r.contains(", refused ") && r.contains("; dispatches ran clean "), "{line}");
                draws = Some([v[0], v[1], v[2], v[3], v[4], v[5]]);
            } else if let Some(r) = rest.strip_prefix("native issue: ") {
                let (n, r) = r.split_once(" holes (").expect("holes group");
                let close = r.rfind("), ").expect("the group closes before the draw count");
                let (names, tail) = (&r[..close], &r[close + 3..]);
                let tail = tail.strip_suffix(" dispatches").expect("ends in dispatches");
                let (d, p) = tail.split_once(" draws and ").expect("draws and dispatches");
                // The script's split: a comma and a space followed by a name start (lowercase, digit or underscore run, then space, colon or paren).
                let mut items = Vec::new();
                if !names.is_empty() {
                    let mut start = 0;
                    let bytes = names.as_bytes();
                    let mut cut = Vec::new();
                    let mut i = 0;
                    while i + 2 < bytes.len() {
                        if &names[i..i + 2] == ", " {
                            let mut j = i + 2;
                            while j < bytes.len() && (bytes[j].is_ascii_lowercase() || bytes[j].is_ascii_digit() || bytes[j] == b'_') {
                                j += 1;
                            }
                            if j > i + 2 && j < bytes.len() && matches!(bytes[j], b' ' | b':' | b'(') {
                                cut.push((i, i + 2));
                            }
                        }
                        i += 1;
                    }
                    let mut pieces = Vec::new();
                    for (a, b) in cut {
                        pieces.push(&names[start..a]);
                        start = b;
                    }
                    pieces.push(&names[start..]);
                    for it in pieces {
                        // `(.*) (\d+)$`
                        let (nm, c) = it.rsplit_once(' ').expect("name and count");
                        items.push((nm.to_string(), c.parse().expect("a count")));
                    }
                }
                issue = Some((n.parse().unwrap(), items, d.parse().unwrap(), p.parse().unwrap()));
            }
        }
        (draws, issue)
    }

    #[test]
    fn the_two_census_lines_parse_as_the_census_script_reads_them() {
        let c = Counts::new();
        c.note_holes("desc_block_gpu_written", 3);
        c.note_holes("image_table_entry:image_contents_unproven", 2);
        c.note_hole("cs_pgm_unregistered");
        c.note_hole("unknown_op_0x45");
        for _ in 0..5 {
            c.note_draw(true);
        }
        c.note_draw(false);
        c.note_dispatch(true);
        c.note_dispatch(false);
        c.note_dispatch(false);
        let text = fmt_census(7, &c.snapshot());
        assert_eq!(text.lines().count(), 2, "two lines: {text}");
        let (draws, issue) = parse(&text, 7);
        assert_eq!(draws, Some([5, 0, 1, 1, 0, 2]), "{text}");
        let (n, items, d, p) = issue.expect(&text);
        assert_eq!((n, d, p), (7, 6, 3), "{text}");
        assert_eq!(
            items,
            vec![
                ("cs_pgm_unregistered".to_string(), 1),
                ("desc_block_gpu_written".to_string(), 3),
                ("image_table_entry:image_contents_unproven".to_string(), 2),
                ("unknown_op_0x45".to_string(), 1)
            ],
            "{text}"
        );
        // The frame number is part of both lines: another frame's reading finds neither.
        assert_eq!(parse(&text, 8), (None, None));
    }

    #[test]
    fn the_census_lines_of_a_frame_with_nothing_counted_are_zeros_and_an_empty_group() {
        let text = fmt_census(0, &Snapshot::default());
        assert_eq!(text, "frame 0: draws ran clean 0, ran tainted 0, refused 0; dispatches ran clean 0, ran tainted 0, refused 0\nframe 0: native issue: 0 holes (), 0 draws and 0 dispatches");
        let (draws, issue) = parse(&text, 0);
        assert_eq!(draws, Some([0; 6]));
        assert_eq!(issue, Some((0, vec![], 0, 0)));
    }
}
