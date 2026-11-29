//! P2, draw joins (`tune draw_join`, `DS_DRAW_JOIN`; design: temp/perf-runs/design-p2.md).
//!
//! A buffer-delta draw (the same programs, images, samplers and context as the draw before, its
//! per-item pointers moved) prepared both of its stages in full: every pointer chain walked,
//! every descriptor decoded, the translation looked up, every scalar load read (~2.3 us of its
//! ~6 us). As the dispatch join does for compute runs (`tune join`, `Exec::join_fast`), a later
//! draw of a run (nothing recorded since the run's draw before it) takes each stage from the
//! run's first draw's (its base): when every register the preparation reads but the user data,
//! the template's extras, the join generations and the mapping generation are the base's, the
//! lean lane's plan is walked only under the user-data pointers that differ
//! (`shaders::join_graphics`), and the base's preparation with the differing read-only buffers
//! and loads written in is the stage. Everything after (the shader-read sync over the base's
//! reads and the new ones, texture sync, binding, the draw) is as before.
//!
//! Modes: 0 off; 1 census (tried and counted, the full preparation used); 2 on; 3 check (the
//! full preparation made as well, compared field by field and used). The bases in modes 1 and 3
//! are kept as mode 2 keeps them (a joined stage keeps its base), so their runs are mode 2's.

use super::shaders::{self, JoinFirst, Prepared, RegRead, Resolved, StageKind, REUSE_REGS};
use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

/// A run's first draw's stage as its later draws are joined to it.
struct StageBase {
    /// As prepared (before binding: its SGPR data as the preparation left it).
    p: Prepared,
    jf: JoinFirst,
    /// The registers its preparation read other than the user data (`shaders::reuse_regs`).
    n: u8,
    regs: [u32; REUSE_REGS],
    extras: [u64; 3],
    gens: Option<[u64; 3]>,
}

/// What a draw leaves as a stage's base (`DrawJoin::commit`).
#[derive(Default)]
enum Next {
    /// None (the stage may not be one, or the draw has none).
    #[default]
    Clear,
    /// The base stays (the stage was joined to it).
    Keep,
    Set(Box<StageBase>),
}

/// An executor's draw joins (in `draw::DrawDelta`): per stage (0 vertex, 1 pixel) the base, what
/// the draw in progress leaves, and the run's end: (batch, recorded commands, draw number) after
/// its last draw.
#[derive(Default)]
pub(crate) struct DrawJoin {
    base: [Option<Box<StageBase>>; 2],
    next: [Next; 2],
    seq: u64,
    /// (batch, recorded commands, draw number, `cp_events`) after the run's last draw.
    end: Option<(u64, u64, u64, u64)>,
    /// The `Found` of each stage this draw's join stood for (0: none).
    used: [usize; 2],
}

impl DrawJoin {
    /// A draw begins (every `draw_inner`, so a draw that returns early ends the run).
    #[inline]
    pub fn enter(&mut self) {
        self.seq = self.seq.wrapping_add(1);
        self.used = [0; 2];
        if !matches!(self.next, [Next::Clear, Next::Clear]) {
            self.next = Default::default();
        }
    }

    /// Whether this draw continues the run: nothing recorded since the run's last draw, and that
    /// draw the one just before.
    #[inline]
    pub fn run_ok(&self, batch: u64, uses: u64) -> bool {
        self.end == Some((batch, uses, self.seq.wrapping_sub(1), cp_events()))
    }

    /// Stage `k` (0 vertex, 1 pixel) joined to its base: the stage, the resources replaced and
    /// whether it shares the base's `Found`; else why not (`GATE`, `REGS`, `LEAN`, `CHAIN`).
    pub fn try_stage<R: RegRead + ?Sized>(&mut self, k: usize, cp: &R) -> Result<(Prepared, u64, bool), usize> {
        let kind = if k == 0 { StageKind::Vertex } else { StageKind::Pixel };
        let Some(b) = self.base[k].as_deref_mut() else { return Err(CHAIN) };
        if !shaders::join_gate(kind, cp) {
            return Err(GATE);
        }
        let mut regs = [0u32; REUSE_REGS];
        let mut user = [0u32; 32];
        let n = shaders::reuse_regs(kind, cp, &mut regs, &mut user);
        let gens = shaders::join_gens();
        if n != b.n as usize
            || regs[..n] != b.regs[..n]
            || shaders::reuse_extras() != b.extras
            || gens.is_none()
            || gens != b.gens
            || crate::mem::MAP_GEN.load(Ordering::Acquire) != b.p.map_gen
            || (b.p.cmp_images != 0 && super::images::GPU_IMAGES_GEN.load(Ordering::Acquire) != b.p.images_gen)
        {
            return Err(REGS);
        }
        let (p, mask) = shaders::join_graphics(&b.p, &mut b.jf, &user).ok_or(LEAN)?;
        let shared = Arc::ptr_eq(&p.found, &b.p.found);
        Ok((p, mask, shared))
    }

    /// The stage `p` a join stood for this draw (its `Found`: the stage still in use before
    /// binding keeps its base).
    #[inline]
    pub fn used_by(&mut self, k: usize, p: &Prepared) {
        self.used[k] = Arc::as_ptr(&p.found) as usize;
    }

    /// Before binding: stage `k` of this draw (`p`) as the base of its run's later draws; the
    /// base stays when `p` is what a join stood for; none when it may not be one (`may`) or the
    /// draw has no such stage.
    pub fn snapshot<R: RegRead + ?Sized>(&mut self, k: usize, p: Option<&Prepared>, may: bool, cp: &R) {
        let Some(p) = p else {
            self.next[k] = Next::Clear;
            return;
        };
        if self.used[k] != 0 && Arc::as_ptr(&p.found) as usize == self.used[k] {
            self.next[k] = Next::Keep;
            return;
        }
        let kind = if k == 0 { StageKind::Vertex } else { StageKind::Pixel };
        let gens = shaders::join_gens();
        if !may || gens.is_none() || !shaders::join_gate(kind, cp) {
            self.next[k] = Next::Clear;
            return;
        }
        let mut regs = [0u32; REUSE_REGS];
        let mut user = [0u32; 32];
        let n = shaders::reuse_regs(kind, cp, &mut regs, &mut user);
        let b = StageBase { p: p.clone(), jf: JoinFirst::new_gfx(&user), n: n as u8, regs, extras: shaders::reuse_extras(), gens };
        self.next[k] = Next::Set(Box::new(b));
        add(k, BASES, 1);
    }

    /// The draw is recorded (after `last_draw_end`): the bases chosen in `snapshot` apply and
    /// the run goes on from here.
    pub fn commit(&mut self, batch: u64, uses: u64) {
        for k in 0..2 {
            match std::mem::take(&mut self.next[k]) {
                Next::Keep => {}
                Next::Clear => self.base[k] = None,
                Next::Set(b) => self.base[k] = Some(b),
            }
        }
        self.end = Some((batch, uses, self.seq, cp_events()));
    }
}

thread_local! {
    /// This thread's CP memory writes performed on the CPU, now or queued (`Cp::effect`, the
    /// register-sourced DMA_DATA, the title's timestamps), and its label waits (`Cp::wait`).
    static CP_EVENTS: Cell<u64> = const { Cell::new(0) };
}

/// A CP memory write the CPU performs (now or after the GPU work), or a CP wait, on this
/// thread: the draw-join run of the executor this thread drives ends. Nothing is recorded for
/// them, so `(batch, cmd_uses)` does not move; a write done now changes memory under a pointer
/// a later draw shares with its base, and a wait may order another queue's or the title's
/// writes before the later draw.
#[inline]
pub fn cp_event() {
    CP_EVENTS.with(|c| c.set(c.get().wrapping_add(1)));
}

#[inline]
fn cp_events() -> u64 {
    CP_EVENTS.with(|c| c.get())
}

/// The images' LOD-statistics notes a preparation makes (`lodstats::note`), for a joined stage
/// that is used.
pub fn note_images(p: &Prepared) {
    for r in p.found.resources.iter() {
        if let Resolved::Image(t) = r {
            super::lodstats::note(&t.raw);
        }
    }
}

// Counts per stage (0 vertex, 1 pixel), `N` each.
/// Stages asked for (the switch on).
pub const ASKED: usize = 0;
/// Not a live stage this path stands for (made ahead, the pixel stage of the draw before, the
/// replay memo, batched, a start-instance slot).
pub const SHAPE: usize = 1;
/// The executor's state (not recording, held, an open CP write, sync mode, race checks, stage
/// words on the GPU, stage reuse, the reuse census).
pub const EXEC: usize = 2;
/// No run (something recorded since, another batch, a draw between, a CP write or wait since
/// (`cp_event`), or no base).
pub const CHAIN: usize = 3;
/// `shaders::join_gate` closed (diagnoses, R2 or the lean lane off).
pub const GATE: usize = 4;
/// Registers, template extras, join or mapping generations unlike the base's.
pub const REGS: usize = 5;
/// The lean walk refused (no plan or translation on this thread, a differing resource not a
/// read-only buffer of the base's format, something unreadable).
pub const LEAN: usize = 6;
const JOINED: usize = 7;
const SHARED: usize = 8;
/// Resources replaced, summed over the joins.
const BUFS: usize = 9;
/// Cycles of the joins, and of the attempts the lean walk refused.
const JCYC: usize = 10;
const LCYC: usize = 11;
/// Bases taken.
const BASES: usize = 12;
/// Check mode: compared, differing, the full one's reads not covered by the joined ones', the
/// full preparation failed where the join did not; paired cycles [join, full].
const CHK: usize = 13;
const CHK_DIFF: usize = 14;
const CHK_READS: usize = 15;
const CHK_FULL_ERR: usize = 16;
const CHK_JCYC: usize = 17;
const CHK_FCYC: usize = 18;
const N: usize = 19;

static COUNTS: [AtomicU64; 2 * N] = [const { AtomicU64::new(0) }; 2 * N];

thread_local! {
    static LOCAL: [Cell<u64>; 2 * N] = const { [const { Cell::new(0) }; 2 * N] };
    static EVENTS: Cell<u32> = const { Cell::new(0) };
}

#[inline]
fn add(st: usize, i: usize, n: u64) {
    LOCAL.with(|c| c[st * N + i].set(c[st * N + i].get() + n));
}

/// One event done: every 256 the thread's counts are added to the shared ones.
fn tick() {
    let n = EVENTS.with(|c| {
        c.set(c.get() + 1);
        c.get()
    });
    if n >= 256 {
        EVENTS.with(|c| c.set(0));
        LOCAL.with(|l| {
            for (g, x) in COUNTS.iter().zip(l.iter()) {
                let v = x.replace(0);
                if v != 0 {
                    g.fetch_add(v, Ordering::Relaxed);
                }
            }
        });
    }
}

#[inline]
pub fn now() -> u64 {
    unsafe { core::arch::x86_64::_rdtsc() }
}

/// An attempt's outcome for stage `k`, in `cyc` cycles.
pub fn outcome(k: usize, r: &Result<(Prepared, u64, bool), usize>, cyc: u64) {
    add(k, ASKED, 1);
    match r {
        Ok((_, mask, shared)) => {
            add(k, JOINED, 1);
            add(k, JCYC, cyc);
            add(k, BUFS, mask.count_ones() as u64);
            if *shared {
                add(k, SHARED, 1);
            }
        }
        Err(w) => {
            add(k, (*w).min(N - 1), 1);
            if *w == LEAN {
                add(k, LCYC, cyc);
            }
        }
    }
    tick();
}

/// Check mode: the joined stage `j` (made in `jc` cycles) against the full preparation `f`
/// (made in `fc`; None: it failed).
pub fn check(k: usize, j: &Prepared, f: Option<&Prepared>, jc: u64, fc: u64) {
    add(k, CHK, 1);
    add(k, CHK_JCYC, jc);
    add(k, CHK_FCYC, fc);
    let Some(f) = f else {
        add(k, CHK_FULL_ERR, 1);
        log(j, None, &["the full preparation failed"], None);
        return;
    };
    let d = diffs(j, f);
    if !d.is_empty() {
        add(k, CHK_DIFF, 1);
        let at = j.sgpr_data.iter().zip(f.sgpr_data.iter()).position(|(a, b)| a != b);
        log(j, Some(f), &d, at);
    }
    if !covers(&j.found.reads, &f.found.reads) {
        add(k, CHK_READS, 1);
        log(j, Some(f), &["reads not covered"], None);
    }
}

fn log(a: &Prepared, b: Option<&Prepared>, d: &[&str], at: Option<usize>) {
    static LOGGED: AtomicU64 = AtomicU64::new(0);
    if LOGGED.fetch_add(1, Ordering::Relaxed) < 20 {
        let sg = match (at, b) {
            (Some(i), Some(b)) => format!(" (first differing SGPR dword {i} of {}: {:#x} joined, {:#x} full)", a.sgpr_data.len(), a.sgpr_data[i], b.sgpr_data[i]),
            _ => String::new(),
        };
        crate::info!("draw join check: {:?} {:#x}: the joined stage differs from the full preparation in {}{sg}", a.stage, a.addr, d.join(", "));
    }
}

/// The fields in which a joined stage and the full preparation differ (the reads apart: the
/// joined stage's hold the base's as well, `covers`).
fn diffs(a: &Prepared, b: &Prepared) -> Vec<&'static str> {
    let same_tr = Arc::ptr_eq(&a.found.tr.0, &b.found.tr.0) || a.tr.spec == b.tr.spec;
    [
        (a.stage != b.stage || a.addr != b.addr || a.code_hash != b.code_hash, "stage, program or code"),
        (!Arc::ptr_eq(&a.found.insts.0, &b.found.insts.0), "program instructions"),
        (!same_tr, "translation"),
        (a.resources != b.resources, "resources"),
        (a.res_addrs != b.res_addrs, "resource addresses"),
        (a.sgpr_data != b.sgpr_data, "sgpr data"),
        (a.user != b.user, "user data"),
        (a.cmp_images != b.cmp_images || a.cmp_depth != b.cmp_depth, "compared images"),
    ]
    .into_iter()
    .filter(|x| x.0)
    .map(|x| x.1)
    .collect()
}

/// Whether every byte of `inner` lies in the union of `outer`.
fn covers(outer: &[(u64, u64)], inner: &[(u64, u64)]) -> bool {
    let mut v: Vec<(u64, u64)> = outer.iter().filter(|r| r.1 > 0).map(|&(a, n)| (a, a.saturating_add(n))).collect();
    v.sort_unstable();
    let mut merged: Vec<(u64, u64)> = Vec::with_capacity(v.len());
    for (lo, hi) in v {
        match merged.last_mut() {
            Some(m) if lo <= m.1 => m.1 = m.1.max(hi),
            _ => merged.push((lo, hi)),
        }
    }
    inner.iter().filter(|r| r.1 > 0).all(|&(a, n)| {
        let end = a.saturating_add(n);
        let i = merged.partition_point(|m| m.0 <= a);
        i > 0 && merged[i - 1].1 >= end
    })
}

/// The status line ("" while nothing was asked).
pub fn line() -> String {
    let g = |st: usize, i: usize| COUNTS[st * N + i].load(Ordering::Relaxed);
    if g(0, ASKED) + g(1, ASKED) == 0 {
        return String::new();
    }
    let hz = super::threadcpu::tsc_hz();
    let fl = super::FRAMES.load(Ordering::Relaxed).max(1) as f64;
    let ns = |c: u64, n: u64| if n == 0 { 0.0 } else { c as f64 * 1e9 / hz / n as f64 };
    let mut parts = Vec::new();
    for (st, name) in ["vertex", "pixel"].iter().enumerate() {
        let asked = g(st, ASKED);
        if asked == 0 {
            continue;
        }
        let pc = |x: u64| 100.0 * x as f64 / asked as f64;
        let joined = g(st, JOINED);
        let chk = g(st, CHK);
        let chk_part = if chk == 0 {
            String::new()
        } else {
            format!(
                "; check: {chk} compared, {} differing, {} with reads not covered, {} where only the full preparation failed; paired {:.0} ns joined against {:.0} ns full",
                g(st, CHK_DIFF),
                g(st, CHK_READS),
                g(st, CHK_FULL_ERR),
                ns(g(st, CHK_JCYC), chk),
                ns(g(st, CHK_FCYC), chk)
            )
        };
        parts.push(format!(
            "{name}: {:.0} asked a flip; not a live stage {:.1}%, executor {:.1}%, no run {:.1}%, gate {:.1}%, registers {:.1}%, lean walk refused {:.1}% ({:.0} ns each); joined {:.1}% ({} sharing the base's preparation, {:.2} resources replaced a join, {:.0} ns a join); {} bases taken{chk_part}",
            asked as f64 / fl,
            pc(g(st, SHAPE)),
            pc(g(st, EXEC)),
            pc(g(st, CHAIN)),
            pc(g(st, GATE)),
            pc(g(st, REGS)),
            pc(g(st, LEAN)),
            ns(g(st, LCYC), g(st, LEAN)),
            pc(joined),
            g(st, SHARED),
            g(st, BUFS) as f64 / joined.max(1) as f64,
            ns(g(st, JCYC), joined),
            g(st, BASES)
        ));
    }
    format!("    draw joins (`tune draw_join` {}, summed over threads): {}\n", super::tune::draw_join(), parts.join("; "))
}

#[cfg(test)]
mod tests {
    use super::covers;

    #[test]
    fn covers_by_union() {
        let outer = [(0x1000, 0x40), (0x1040, 0x40), (0x2000, 0x10)];
        assert!(covers(&outer, &[(0x1010, 0x60)]));
        assert!(covers(&outer, &[(0x2000, 0x10), (0x1000, 0)]));
        assert!(!covers(&outer, &[(0x1070, 0x20)]));
        assert!(!covers(&outer, &[(0x1fff, 0x2)]));
        assert!(covers(&[], &[]));
    }
}
