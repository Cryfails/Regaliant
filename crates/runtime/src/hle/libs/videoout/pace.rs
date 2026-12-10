//! The vblank thread's decisions as pure functions (`videoout::vblank_thread`, PACING.md), each
//! proven by a test (`clock_tests`). Nothing here reads a clock, a tune value or a static: the
//! thread passes what it read, at the point it read it, so every answer is the one the thread gave
//! before they were moved here. Each function is small and inlined; no lock, allocation or syscall.
//!
//! Sources (primary): the game's own vblank loops (`IsFlipPending` and `WaitVblank`, eboot+0x90a730
//! and +0x90a9fb, FACTS.md item 1); the title fix "the frame step follows the frames shown"
//! (eboot+0xb27f7c; `gamestep` reads `latest_flip` and `flip_time`); the display clock's samples
//! as `displayclock::Snap` reports them (the last vblank instant, its count, the period measured
//! over the last second, the mode's Hz as Windows gives it).

use super::{Flip, Port};
use crate::displayclock::Snap;
use std::collections::VecDeque;
use std::time::{Duration, Instant};

/// The vblank period while the frame rate is limited: 59.94 Hz (60000/1001) as this port keeps it,
/// 16_683_333 ns. The game's own figure is the 59.94 its display object is built with
/// (`[[eboot+0x2F0A988]+0x28]`, read in `gamestep`), 16_683_350 ns: 17 ns more. The port's value
/// is kept (no behaviour change); the game's frame step takes the flips' times, not this period.
pub(super) const BASE_PERIOD: Duration = Duration::from_nanos(16_683_333);
/// On the display's grid the title's vblank ticks this long after the display's vblank
/// (`tune tick_lead` 0): the flip made at the tick is presented in time for the next refresh.
pub(super) const LOCK_DELAY: Duration = Duration::from_micros(300);
/// Off the grid a flip is due this much before its time: the thread's wake is not exact.
pub(super) const OFF_GRID_SLACK: Duration = Duration::from_micros(50);
/// Off the grid a flip on time (within this of its place on the limit's line) takes the line's
/// place; a later one takes the moment it was shown.
pub(super) const ON_LINE: Duration = Duration::from_millis(1);
/// The flips whose time is kept for the game's step.
pub(super) const FLIP_TIMES_KEPT: usize = 256;

/// The frame-limited vblank period: `DS_VBLANK_HZ` (a diagnosis rate, whole nanoseconds of its
/// period) or `BASE_PERIOD`.
#[inline]
pub(super) fn base_period(diag_hz: Option<f64>) -> Duration {
    match diag_hz {
        Some(h) => Duration::from_nanos((1e9 / h) as u64),
        None => BASE_PERIOD,
    }
}

/// The frame rate is uncapped: `tune uncapped` and no diagnosis rate.
#[inline]
pub(super) fn uncapped_on(diag_hz: Option<f64>, tune_uncapped: bool) -> bool {
    diag_hz.is_none() && tune_uncapped
}

/// `tune uncapped_hz` as the own timer runs it (clamped 120..=2000).
#[inline]
pub(super) fn own_hz(tune_uncapped_hz: u64) -> u64 {
    tune_uncapped_hz.clamp(120, 2000)
}

/// Uncapped on the thread's own timer (`tune uncapped_hz` not 0), not on the display's grid.
#[inline]
pub(super) fn own_timer(uncapped: bool, tune_uncapped_hz: u64) -> bool {
    uncapped && tune_uncapped_hz != 0
}

/// The vblank period now: `base` while limited; uncapped on the own timer the clamped
/// `tune uncapped_hz`; uncapped on the grid `uncapped_grid_hz` (`videoout::UNCAPPED_HZ`).
#[inline]
pub(super) fn period(base: Duration, uncapped: bool, tune_uncapped_hz: u64, uncapped_grid_hz: f64) -> Duration {
    if !uncapped {
        base
    } else if tune_uncapped_hz != 0 {
        Duration::from_nanos((1e9 / own_hz(tune_uncapped_hz) as f64) as u64)
    } else {
        Duration::from_nanos((1e9 / uncapped_grid_hz) as u64)
    }
}

/// A new period restarts the clock: the next vblank one new period from `now` (None: unchanged).
#[inline]
pub(super) fn rate_restart(period: Duration, new: Duration, now: Instant) -> Option<Instant> {
    (new != period).then(|| now + new)
}

/// The thread may lock to the display: no diagnosis rate, no variable refresh, not the own timer.
#[inline]
pub(super) fn may_lock(diag: bool, vrr: bool, own_timer: bool) -> bool {
    !diag && !vrr && !own_timer
}

/// The next tick on the display's grid. `target` is the display vblank the thread ticks at (0: at
/// the start): kept while it is at most one ahead of the display's count, else the display's next
/// vblank. The tick is `tick_lead` microseconds before that vblank (the vblank itself if the
/// clock began later), or `LOCK_DELAY` after it when the lead is 0.
#[inline]
pub(super) fn lock_next(s: &Snap, target: &mut u64, lead_us: u64) -> Instant {
    if *target == 0 || *target + 2 <= s.count {
        *target = s.count + 1;
    }
    let due = s.last + s.period * target.saturating_sub(s.count) as u32;
    if lead_us == 0 { due + LOCK_DELAY } else { due.checked_sub(Duration::from_micros(lead_us)).unwrap_or(due) }
}

/// One pass of the display lock. `lock` is `displayclock::lock()` (None when the display's grid is
/// not to be used or no steady clock): a gained lock calls `gained` and restarts the target; a
/// held one sets the next tick (`lock_next`); a lost one falls back to the thread's own timer, one
/// period from `now` (named: the pacing line says "own timer"). Returns the new next tick, None
/// when the pass changes nothing.
#[inline]
pub(super) fn lock_pass(
    locked: &mut Option<Duration>,
    target: &mut u64,
    lock: Option<Snap>,
    period: Duration,
    lead_us: impl FnOnce() -> u64,
    gained: impl FnOnce(),
    now: impl FnOnce() -> Instant,
) -> Option<Instant> {
    match lock {
        Some(s) => {
            if locked.is_none() {
                gained();
                *target = 0;
            }
            *locked = Some(s.period);
            Some(lock_next(&s, target, lead_us()))
        }
        None if locked.is_some() => {
            *locked = None;
            Some(now() + period)
        }
        None => None,
    }
}

/// The least time between flips off the grid: none uncapped; else the title's flip rate in
/// vblanks (`flip_rate` 0, 1 or 2 as `sceVideoOutSetFlipRate` stores it), raised to a frame cap's.
#[inline]
pub(super) fn limit_gap(uncapped: bool, base: Duration, flip_rate: u32, cap: u64) -> Duration {
    if uncapped {
        return Duration::ZERO;
    }
    let own = base * (flip_rate + 1);
    if cap > 0 { own.max(Duration::from_secs_f64(1.0 / cap as f64)) } else { own }
}

/// The frame limit in frames a second (None: uncapped): the title's flip rate, `tune frame_cap`
/// under it.
#[inline]
pub(super) fn limit_fps(uncapped: bool, base: Duration, flip_rate: u32, cap: u64) -> Option<f64> {
    (!uncapped).then(|| {
        let own = 1.0 / (base * (flip_rate + 1)).as_secs_f64();
        if cap > 0 { own.min(cap as f64) } else { own }
    })
}

/// What `interval_pace` needs of the thread's pass: values it read, not a snapshot kept.
#[derive(Clone, Copy, Debug)]
pub(super) struct Pass {
    pub base: Duration,
    pub period: Duration,
    pub uncapped: bool,
    /// A diagnosis rate (`DS_VBLANK_HZ`) is set.
    pub diag: bool,
    pub grid: bool,
    /// The display's period while locked to its grid.
    pub locked: Option<Duration>,
    pub cap: u64,
    pub flip_rate: u32,
}

/// Flips apart in ticks, and the time between flips the limit asks for.
/// - locked on the grid: the forced refreshes (`displayclock::forced_refreshes`, a tool row), else
///   one when uncapped, else `displayclock::refreshes_for` the limit; the time is that many of the
///   display's periods;
/// - off the grid: every tick, the limit's gap;
/// - the own timer: the flip rate in its vblanks, raised under a frame cap to the whole number of
///   them that keeps the cap; the time is that many periods (none uncapped or on a diagnosis rate).
#[inline]
pub(super) fn interval_pace(c: &Pass, limit_fps: Option<f64>, forced: impl FnOnce() -> Option<u32>) -> (u64, Duration) {
    match c.locked {
        Some(display) if c.grid => {
            let n = forced().unwrap_or_else(|| limit_fps.map_or(1, |f| crate::displayclock::refreshes_for(1.0 / display.as_secs_f64(), f))) as u64;
            (n, display * n as u32)
        }
        _ if !c.grid => (1, limit_gap(c.uncapped, c.base, c.flip_rate, c.cap)),
        _ => {
            let mut interval = c.flip_rate as u64 + 1;
            let min_gap = if c.cap > 0 { Duration::from_secs_f64(1.0 / c.cap as f64) } else { Duration::ZERO };
            if c.cap > 0 {
                interval = interval.max((min_gap.as_secs_f64() / c.period.as_secs_f64() - 0.01).ceil().max(1.0) as u64);
            }
            (interval, if c.uncapped || c.diag { Duration::ZERO } else { c.period * interval as u32 })
        }
    }
}

/// The tick's own time: the flip shown at it counts from there, not from the thread's wake. A
/// thread woken a step or more late is at a later tick's time (the step: the display's period
/// while locked, else the thread's; locked adds `LOCK_DELAY` to how late it is).
#[inline]
pub(super) fn tick_at(next: Instant, now: Instant, locked: Option<Duration>, period: Duration) -> Instant {
    let step = locked.unwrap_or(period);
    let late = now.saturating_duration_since(next) + if locked.is_some() { LOCK_DELAY } else { Duration::ZERO };
    next + step * (late.as_secs_f64() / step.as_secs_f64()) as u32
}

/// The next tick after one was taken at `now`. Locked: the target moves on and the next is
/// recomputed from the display's vblanks at the next pass (a period from now meanwhile). Else one
/// period on; uncapped, a thread held up skips the ticks it missed instead of ticking a burst;
/// capped it catches up.
#[inline]
pub(super) fn after_tick(locked: bool, uncapped: bool, next: Instant, now: Instant, period: Duration, target: &mut u64) -> Instant {
    if locked {
        *target += 1;
        now + period
    } else {
        let n = next + period;
        if uncapped && n < now { now + period } else { n }
    }
}

/// A tick: the vblank counter, its process time (us) and its tsc, which `sceVideoOutWaitVblank`
/// and a flip shown at the tick read.
#[inline]
pub(super) fn note_tick(p: &mut Port, process_time_us: u64, tsc: u64) {
    p.vblanks += 1;
    p.vblank_time = process_time_us;
    p.vblank_tsc = tsc;
}

/// A flip is due. On a grid: at a tick, `interval` ticks after the last flip. Off it: once the
/// limit's time (`pace`) has passed since the last flip's place, `OFF_GRID_SLACK` early.
#[inline]
pub(super) fn due(grid: bool, tick: bool, vblanks: u64, last_flip_vblank: u64, interval: u64, now: Instant, last_flip: Instant, pace: Duration) -> bool {
    if grid { tick && vblanks - last_flip_vblank >= interval } else { now + OFF_GRID_SLACK >= last_flip + pace }
}

/// Shows the front flip when it is ready and `due` (a ready flip behind one still waiting on its
/// GPU work stays: the order is kept). Pops it and sets what the title reads: the buffer shown
/// (`current`), the count, the flip's arg and submit tsc, the vblank counted last, and the process
/// time and tsc: the tick's when `tick`, else `clock()` read now.
#[inline]
pub(super) fn show_front(p: &mut Port, due: bool, tick: bool, clock: impl FnOnce() -> (u64, u64)) -> Option<Flip> {
    if !(due && p.pending.front().is_some_and(|f| f.ready)) {
        return None;
    }
    let f = p.pending.pop_front()?;
    p.current = f.index;
    p.count += 1;
    p.flip_arg = f.arg;
    p.submit_tsc = f.submit_tsc;
    if tick {
        p.process_time = p.vblank_time;
        p.tsc = p.vblank_tsc;
    } else {
        let (us, tsc) = clock();
        p.process_time = us;
        p.tsc = tsc;
    }
    p.last_flip_vblank = p.vblanks;
    Some(f)
}

/// The flip's own time: the tick's on a grid; off it the next place on the limit's line while the
/// frame is on time (within `ON_LINE`), else now.
#[inline]
pub(super) fn flip_place(grid: bool, tick_at: Instant, now: Instant, last_flip: Instant, pace: Duration) -> Instant {
    if grid {
        tick_at
    } else if !pace.is_zero() && now.saturating_duration_since(last_flip + pace) < ON_LINE {
        last_flip + pace
    } else {
        now
    }
}

/// Records a shown flip's time; the last `FLIP_TIMES_KEPT` stay.
#[inline]
pub(super) fn record_flip(times: &mut VecDeque<(u64, Instant)>, n: u64, at: Instant) {
    times.push_back((n, at));
    while times.len() > FLIP_TIMES_KEPT {
        times.pop_front();
    }
}

/// The last flip shown: its number and instant, and the time since the flip before it (0 with one).
#[inline]
pub(super) fn latest_in(times: &VecDeque<(u64, Instant)>) -> Option<(u64, Instant, Duration)> {
    let &(n, at) = times.back()?;
    let before = times.iter().rev().nth(1).map_or(Duration::ZERO, |&(_, b)| at.saturating_duration_since(b));
    Some((n, at, before))
}

/// When flip `n` was shown (None: not kept, or not shown yet).
#[inline]
pub(super) fn flip_time_in(times: &VecDeque<(u64, Instant)>, n: u64) -> Option<Instant> {
    let &(last, _) = times.back()?;
    let back = last.checked_sub(n)? as usize;
    times.iter().rev().nth(back).filter(|e| e.0 == n).map(|e| e.1)
}

/// The name of a flip that shows nothing. A flip the title submits itself (`sceVideoOutSubmitFlip`,
/// the CPU flips: two per boot, index -1, arg 0; FACTS.md item 1) is `cpu_flip_blank` when it has no
/// buffer; with a buffer, where the native present takes only the GPU FLIP packets, it is
/// `cpu_flip_not_presented`. A GPU flip, or a CPU flip the old presenter shows, has none.
#[inline]
pub(super) fn cpu_flip_name(index: i32, cpu: bool, native_presents: bool) -> Option<&'static str> {
    if !cpu {
        None
    } else if index < 0 {
        Some("cpu_flip_blank")
    } else if native_presents {
        Some("cpu_flip_not_presented")
    } else {
        None
    }
}

/// The old presenter stands down: the native present worker started, or the native frame is
/// selected (it is then the only presenter of flips).
#[inline]
pub(super) fn present_stands_down(worker_started: bool, native_selected: bool) -> bool {
    worker_started || native_selected
}
