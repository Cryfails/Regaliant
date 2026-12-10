//! The store tools' timer line: where a build's time goes, split into the translator (analysis and lowering to SPIR-V) and the
//! driver (pipeline creation, and reading the pipeline binary back), for graphics and compute apart.
//!
//! Each figure is read where the work already runs: a span is two clock reads and two calling-thread cycle-counter reads
//! (`QueryThreadCycleTime`, as `gpu::threadcpu`), no extra pass over the work. Wall seconds are the sum of the calls' own elapsed
//! times (thread-seconds: threads that run at once add up, so the sum can exceed the build's own wall time). CPU seconds are the
//! calling thread's cycles over the counter's rate (`gpu::threadcpu::tsc_hz`); threads the driver starts itself are not the
//! calling thread's, so a driver that compiles on its own workers shows less CPU than wall here.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

#[derive(Clone, Copy)]
pub(super) enum Phase {
    GfxTranslate,
    GfxDriver,
    CmpTranslate,
    CmpDriver,
    /// A compute program made again from its stored binary (the proof the binary loads): driver time of the build's own check.
    CmpVerify,
    /// A graphics pair's reused binaries made once from the binaries alone (the same proof, for the stages a build did not compile).
    GfxVerify,
    /// The driver step a reuse hit took instead of a compile: the lookup and the reading of the old files (`reuse`).
    Reused,
}

const PHASES: usize = 7;
const NAMES: [&str; PHASES] = ["gfx_translate", "gfx_driver", "cmp_translate", "cmp_driver", "cmp_verify", "gfx_verify", "reused"];

/// Stage payloads a reuse hit supplied and stage payloads the driver compiled, graphics then compute (the two columns of the
/// timer line's `driver_hits` and `driver_misses`).
static HITS: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];
static MISSES: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// Notes `n` stage payloads of a build: reused (`hit`) or compiled. `compute` picks the column.
pub(super) fn note_payloads(compute: bool, hit: bool, n: u64) {
    (if hit { &HITS } else { &MISSES })[usize::from(compute)].fetch_add(n, Relaxed);
}

struct Total {
    runs: AtomicU64,
    wall_ns: AtomicU64,
    cycles: AtomicU64,
}

const ZERO: Total = Total { runs: AtomicU64::new(0), wall_ns: AtomicU64::new(0), cycles: AtomicU64::new(0) };
static TOTALS: [Total; PHASES] = [ZERO; PHASES];

fn cycles() -> u64 {
    crate::gpu::threadcpu::own_cycles()
}

/// An open span: the clocks at its start.
pub(super) struct Span {
    at: Instant,
    cycles: u64,
}

pub(super) fn begin() -> Span {
    Span { at: Instant::now(), cycles: cycles() }
}

impl Span {
    /// Adds the span to `phase` as one run.
    pub(super) fn end(self, phase: Phase) {
        self.add(phase, 1);
    }

    /// Adds the span to `phase` without counting a run (a second step of the same entry).
    pub(super) fn end_more(self, phase: Phase) {
        self.add(phase, 0);
    }

    fn add(self, phase: Phase, runs: u64) {
        add(phase, runs, self.at.elapsed().as_nanos() as u64, cycles().wrapping_sub(self.cycles));
    }
}

/// Adds a run measured by the caller (`wall_ns`, `cycles`): the translation's own clock reads, taken where it runs.
pub(super) fn add(phase: Phase, runs: u64, wall_ns: u64, cycles: u64) {
    let t = &TOTALS[phase as usize];
    t.runs.fetch_add(runs, Relaxed);
    t.wall_ns.fetch_add(wall_ns, Relaxed);
    t.cycles.fetch_add(cycles, Relaxed);
}

/// The cycle counter's reading now, for a caller that adds a run itself (`add`).
pub(super) fn now_cycles() -> u64 {
    cycles()
}

/// Runs `f` as one run of `phase`.
pub(super) fn time<R>(phase: Phase, f: impl FnOnce() -> R) -> R {
    let span = begin();
    let out = f();
    span.end(phase);
    out
}

/// The cost of one span (nanoseconds), measured over `n` empty ones; nothing is added to the totals.
fn span_cost_ns(n: u32) -> f64 {
    let start = Instant::now();
    let mut sink = 0u64;
    for _ in 0..n {
        let s = begin();
        sink = sink.wrapping_add(s.cycles ^ s.at.elapsed().as_nanos() as u64 ^ cycles());
    }
    std::hint::black_box(sink);
    start.elapsed().as_nanos() as f64 / f64::from(n)
}

/// The timer line's fields, for the build that just ran: per phase the runs, the summed wall seconds and the CPU seconds, then the
/// entries the build made (`gfx_entries`, `cmp_entries`), the translator's and the driver's share of each kind, and what a span costs.
pub(super) fn fields(gfx_entries: u64, cmp_entries: u64) -> String {
    let hz = crate::gpu::threadcpu::tsc_hz();
    let mut out = String::new();
    let mut sums = [(0.0f64, 0.0f64); 2];
    let mut spans = 0u64;
    for (i, name) in NAMES.iter().enumerate() {
        let t = &TOTALS[i];
        let (runs, wall, cpu) = (t.runs.load(Relaxed), t.wall_ns.load(Relaxed) as f64 / 1e9, t.cycles.load(Relaxed) as f64 / hz);
        spans += runs;
        out.push_str(&format!("{name}=[runs={runs} wall_s={wall:.3} cpu_s={cpu:.3}] "));
        // The graphics and compute translation and driver totals: the verify step is driver time too. The reused step is its own
        // column (what a hit costs in place of a compile), and in neither sum.
        let at = match i {
            0 | 1 | 5 => 0,
            2 | 3 | 4 => 1,
            _ => continue,
        };
        if name.ends_with("translate") {
            sums[at].0 += wall;
        } else {
            sums[at].1 += wall;
        }
    }
    let (h, m) = ([HITS[0].load(Relaxed), HITS[1].load(Relaxed)], [MISSES[0].load(Relaxed), MISSES[1].load(Relaxed)]);
    out.push_str(&format!("driver_hits=[gfx={} cmp={}] driver_misses=[gfx={} cmp={}] ", h[0], h[1], m[0], m[1]));
    out.push_str(&format!("gfx_entries={gfx_entries} cmp_entries={cmp_entries} gfx_wall_s=[translate={:.3} driver={:.3}] cmp_wall_s=[translate={:.3} driver={:.3}] ",
        sums[0].0, sums[0].1, sums[1].0, sums[1].1));
    out.push_str(&format!("span_cost_ns={:.0} spans={spans}", span_cost_ns(2000)));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_span_adds_its_run_and_a_second_step_adds_time_only() {
        let before = TOTALS[Phase::CmpVerify as usize].runs.load(Relaxed);
        time(Phase::CmpVerify, || std::thread::sleep(std::time::Duration::from_millis(2)));
        begin().end_more(Phase::CmpVerify);
        assert_eq!(TOTALS[Phase::CmpVerify as usize].runs.load(Relaxed), before + 1);
        assert!(TOTALS[Phase::CmpVerify as usize].wall_ns.load(Relaxed) >= 2_000_000);
        assert!(fields(1, 2).contains("cmp_verify=[runs="));
    }
}
