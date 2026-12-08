//! Research build only (`--features live5-timing`): the live consumers' cost per command, off the game, on a saved frame.
//!
//! `DS_LIVE5_TIME=1` with `dsport --native-replay` makes the replay's walk hand every draw to the draw lane's `not_run` (what the
//! live engine does with a draw: `live.rs` `LiveDraws::command`), and times each draw and each dispatch: the whole consumer call,
//! its parts (stage preparation, the stage and target write notes, the unrun book's note and lookups) and the book's log length at
//! that point. The rows are written per frame as `live5-timing-<frame>.txt` in the out folder. Nothing here is in a default build.

use std::cell::RefCell;
use std::sync::Mutex;
use std::time::Instant;

/// The parts of a command that are timed. Parts may nest (a note inside a target write); each is its own total.
#[derive(Clone, Copy)]
pub enum Part {
    Prepare,
    StageWrites,
    TargetWrites,
    CodeWrites,
    Note,
    Roots,
    Writer,
    /// The dispatch consumer's own phases (`mark`): each runs to the next mark.
    TImages,
    TTaint,
    TColor,
    TDepth,
    TDepthImages,
    DStore,
    DPlan,
    DSetup,
    DResDesc,
    DResRest,
    DPost,
    Idle,
}

const PARTS: usize = 19;
const NAMES: [&str; PARTS] = ["prepare", "stage_writes", "target_writes", "code_writes", "book_note", "book_roots", "book_writer", "t_images", "t_taint", "t_color_all", "t_depth_all", "t_depth_images", "d_store_lookup", "d_launch_args", "d_plan_setup", "d_res_desc", "d_res_rest", "d_post", "idle"];

thread_local! {
    static ACC: RefCell<[(u64, u64); PARTS]> = const { RefCell::new([(0, 0); PARTS]) };
}

pub struct Guard(Part, Instant);

thread_local! {
    static MARK: RefCell<(Part, Instant)> = RefCell::new((Part::Idle, Instant::now()));
}

/// Ends the phase that runs and starts the next (`Idle` ends the last one).
pub fn mark(next: Part) {
    MARK.with(|m| {
        let mut m = m.borrow_mut();
        let ns = m.1.elapsed().as_nanos() as u64;
        if !matches!(m.0, Part::Idle) {
            ACC.with(|a| {
                let e = &mut a.borrow_mut()[m.0 as usize];
                e.0 += ns;
                e.1 += 1;
            });
        }
        *m = (next, Instant::now());
    });
}

pub fn part(p: Part) -> Guard {
    Guard(p, Instant::now())
}

impl Drop for Guard {
    fn drop(&mut self) {
        let ns = self.1.elapsed().as_nanos() as u64;
        ACC.with(|a| {
            let e = &mut a.borrow_mut()[self.0 as usize];
            e.0 += ns;
            e.1 += 1;
        });
    }
}

/// Whether the walk hands draws to `not_run` and times the commands.
pub fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_LIVE5_TIME").is_ok_and(|v| v == "1"))
}

fn snap() -> [(u64, u64); PARTS] {
    ACC.with(|a| *a.borrow())
}

struct Row {
    dispatch: bool,
    total_ns: u64,
    parts: [(u64, u64); PARTS],
    log_len: usize,
    verdict: &'static str,
}

static ROWS: Mutex<Vec<Row>> = Mutex::new(Vec::new());

/// Times `f` (one consumer call) and records its row; `log_len` is read after it.
pub fn timed<R>(dispatch: bool, log_len: impl FnOnce() -> usize, verdict: impl FnOnce(&R) -> &'static str, f: impl FnOnce() -> R) -> R {
    let before = snap();
    let t = Instant::now();
    let r = f();
    let total_ns = t.elapsed().as_nanos() as u64;
    let after = snap();
    let mut parts = [(0, 0); PARTS];
    for i in 0..PARTS {
        parts[i] = (after[i].0 - before[i].0, after[i].1 - before[i].1);
    }
    ROWS.lock().unwrap().push(Row { dispatch, total_ns, parts, log_len: log_len(), verdict: verdict(&r) });
    r
}

/// The frame's table: per kind, ten buckets of equal command counts in the order the commands ran.
pub fn report() -> String {
    let rows = std::mem::take(&mut *ROWS.lock().unwrap());
    let mut out = String::new();
    for (kind, dispatch) in [("draw (not_run)", false), ("dispatch", true)] {
        let v: Vec<&Row> = rows.iter().filter(|r| r.dispatch == dispatch).collect();
        out += &format!("{kind}: {} commands, total {:.1} ms, mean {:.1} us\n", v.len(), v.iter().map(|r| r.total_ns).sum::<u64>() as f64 / 1e6, v.iter().map(|r| r.total_ns).sum::<u64>() as f64 / 1e3 / v.len().max(1) as f64);
        out += "  bucket(position) n  mean_us  ";
        for n in NAMES {
            out += &format!("{n}_us(calls) ");
        }
        out += " log_len_end\n";
        let nb = 10usize;
        for b in 0..nb {
            let (lo, hi) = (v.len() * b / nb, v.len() * (b + 1) / nb);
            let s = &v[lo..hi];
            if s.is_empty() {
                continue;
            }
            let n = s.len() as f64;
            out += &format!("  {:>5}..{:<5} {:>6} {:>8.1}  ", lo, hi, s.len(), s.iter().map(|r| r.total_ns).sum::<u64>() as f64 / 1e3 / n);
            for i in 0..PARTS {
                out += &format!("{:.1}({:.2}) ", s.iter().map(|r| r.parts[i].0).sum::<u64>() as f64 / 1e3 / n, s.iter().map(|r| r.parts[i].1).sum::<u64>() as f64 / n);
            }
            out += &format!(" {}\n", s.last().map_or(0, |r| r.log_len));
        }
        let mut by: std::collections::BTreeMap<&str, (u64, u64)> = Default::default();
        for r in &v {
            let e = by.entry(r.verdict).or_default();
            e.0 += 1;
            e.1 += r.total_ns;
        }
        for (k, (c, ns)) in by {
            out += &format!("  verdict {k}: {c} commands, mean {:.1} us\n", ns as f64 / 1e3 / c as f64);
        }
    }
    out
}
