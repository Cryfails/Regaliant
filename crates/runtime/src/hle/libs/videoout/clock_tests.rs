//! The vblank thread's clock rules (`pace`), with made-up values: tune values, display clock
//! samples, flips. No test reads a real clock for a decision, boots anything or touches the old core.

use super::pace::{self, Pass};
use super::*;
use crate::displayclock::Snap;
use std::cell::Cell;

const BASE: Duration = pace::BASE_PERIOD;

fn ns(n: u64) -> Duration {
    Duration::from_nanos(n)
}

fn us(n: u64) -> Duration {
    Duration::from_micros(n)
}

fn display(hz: f64) -> Duration {
    Duration::from_secs_f64(1.0 / hz)
}

fn snap(last: Instant, count: u64, hz: f64) -> Snap {
    Snap { last, count, period: display(hz), mode_hz: hz.round() as u32 }
}

fn flip(index: i32, ready: bool, cpu: bool) -> Flip {
    Flip { index, arg: 7 + index as i64, submit_tsc: (1000 + index as i64) as u64, ready, ticket: 0, cpu }
}

fn pass(grid: bool, locked: Option<Duration>, uncapped: bool, cap: u64, flip_rate: u32) -> Pass {
    Pass { base: BASE, period: BASE, uncapped, diag: false, grid, locked, cap, flip_rate }
}

const HZ: [f64; 5] = [60.0, 120.0, 144.0, 165.0, 240.0];

#[test]
fn base_period_is_16_683_333_ns() {
    assert_eq!(pace::base_period(None), ns(16_683_333));
    // 60000/1001 Hz to the whole nanosecond below; the game's own 59.94 is 17 ns more (kept as is).
    assert_eq!((1e9 / (60000.0 / 1001.0)) as u64, 16_683_333);
    assert_eq!((1e9 / 59.94) as u64 - 16_683_333, 17);
    // A diagnosis rate (DS_VBLANK_HZ) is its own period, whole nanoseconds.
    assert_eq!(pace::base_period(Some(100.0)), Duration::from_millis(10));
    assert_eq!(pace::base_period(Some(30.0)), ns(33_333_333));
    assert_eq!(pace::base_period(Some(1000.0)), Duration::from_millis(1));
}

#[test]
fn uncapped_period_own_timer_clamps_120_to_2000_and_grid_240() {
    // Uncapped on the own timer: the clamped rate.
    for (hz, want) in [(1u64, 8_333_333u64), (50, 8_333_333), (120, 8_333_333), (200, 5_000_000), (1000, 1_000_000), (2000, 500_000), (5000, 500_000)] {
        assert_eq!(pace::period(BASE, true, hz, UNCAPPED_HZ), ns(want), "hz {hz}");
        assert!(pace::own_timer(true, hz));
    }
    // Uncapped on the display's grid (hz 0): UNCAPPED_HZ, 240.
    assert_eq!(pace::period(BASE, true, 0, UNCAPPED_HZ), ns(4_166_666));
    assert!(!pace::own_timer(true, 0));
    // Not uncapped: the base period for every value (must change nothing).
    for hz in [0u64, 1, 120, 1000, 2000, 9999] {
        assert_eq!(pace::period(BASE, false, hz, UNCAPPED_HZ), BASE);
        assert!(!pace::own_timer(false, hz));
    }
    // A diagnosis rate keeps its own rate: not uncapped even with `tune uncapped` on.
    assert!(!pace::uncapped_on(Some(60.0), true));
    assert!(pace::uncapped_on(None, true));
    assert!(!pace::uncapped_on(None, false));
    assert_eq!(pace::own_hz(0), 120);
    assert_eq!(pace::own_hz(1000), 1000);
    assert_eq!(pace::own_hz(u64::MAX), 2000);
}

#[test]
fn rate_change_restarts_the_next_tick() {
    let now = Instant::now();
    assert_eq!(pace::rate_restart(BASE, BASE, now), None);
    assert_eq!(pace::rate_restart(BASE, ns(1_000_000), now), Some(now + ns(1_000_000)));
    assert_eq!(pace::rate_restart(ns(1_000_000), BASE, now), Some(now + BASE));
}

#[test]
fn display_lock_target_and_due_from_made_up_samples() {
    let t0 = Instant::now();
    for hz in HZ {
        let s = snap(t0, 100, hz);
        // First lock: the display's next vblank, the tick 300 us after it.
        let mut target = 0;
        assert_eq!(pace::lock_next(&s, &mut target, 0), t0 + s.period + us(300), "{hz}");
        assert_eq!(target, 101);
        // Kept on the next pass while it is at most one ahead of the display's count.
        assert_eq!(pace::lock_next(&s, &mut target, 0), t0 + s.period + us(300));
        assert_eq!(target, 101);
        // The display caught up with the target: due at the last vblank itself (saturating).
        let s1 = snap(t0, 101, hz);
        assert_eq!(pace::lock_next(&s1, &mut target, 0), t0 + us(300));
        assert_eq!(target, 101);
        // Two ahead of the target (101 + 2 <= 103): the display's next vblank.
        let s3 = snap(t0, 103, hz);
        assert_eq!(pace::lock_next(&s3, &mut target, 0), t0 + s3.period + us(300));
        assert_eq!(target, 104);
        // `tune tick_lead`: that long before the vblank instead.
        let mut target = 0;
        assert_eq!(pace::lock_next(&s, &mut target, 500), t0 + s.period - us(500));
        // A lead past the clock's start: the vblank itself.
        let mut target = 0;
        assert_eq!(pace::lock_next(&s, &mut target, 10_000_000_000_000_000), t0 + s.period);
    }
    // A target several ahead is kept (the title's tick runs ahead of the clock at most so far).
    let s = snap(t0, 100, 60.0);
    let mut target = 102;
    assert_eq!(pace::lock_next(&s, &mut target, 0), t0 + s.period * 2 + us(300));
    assert_eq!(target, 102);
    // The lock is allowed with no diagnosis rate, no variable refresh and not the own timer only.
    assert!(pace::may_lock(false, false, false));
    assert!(!pace::may_lock(true, false, false));
    assert!(!pace::may_lock(false, true, false));
    assert!(!pace::may_lock(false, false, true));
}

#[test]
fn lock_lost_falls_back_to_the_own_timer() {
    let t0 = Instant::now();
    let now = t0 + Duration::from_secs(5);
    let gained = Cell::new(0);
    let mut locked = None;
    let mut target = 9;
    // Gained: counted once, the target restarted, the tick set.
    let s = snap(t0, 100, 144.0);
    let n = pace::lock_pass(&mut locked, &mut target, Some(s), BASE, || 0, || gained.set(gained.get() + 1), || now);
    assert_eq!(n, Some(t0 + s.period + us(300)));
    assert_eq!((locked, target, gained.get()), (Some(s.period), 101, 1));
    // Held: not counted again.
    let n = pace::lock_pass(&mut locked, &mut target, Some(s), BASE, || 0, || gained.set(gained.get() + 1), || now);
    assert_eq!(n, Some(t0 + s.period + us(300)));
    assert_eq!(gained.get(), 1);
    // Lost: the own timer's tick one period from now.
    let n = pace::lock_pass(&mut locked, &mut target, None, BASE, || 0, || gained.set(gained.get() + 1), || now);
    assert_eq!(n, Some(now + BASE));
    assert_eq!(locked, None);
    // Never locked (no lock, none held): nothing changes and the clock is not read.
    let read = Cell::new(false);
    let n = pace::lock_pass(&mut locked, &mut target, None, BASE, || 0, || gained.set(gained.get() + 1), || {
        read.set(true);
        now
    });
    assert_eq!((n, locked, read.get(), gained.get()), (None, None, false, 1));
}

#[test]
fn limit_fps_follows_title_rate_and_cap() {
    let own = |rate: u32| 1.0 / (BASE * (rate + 1)).as_secs_f64();
    assert!((own(0) - 59.94).abs() < 0.001 && (own(1) - 29.97).abs() < 0.001 && (own(2) - 19.98).abs() < 0.001);
    for rate in 0..=2u32 {
        for cap in [0u64, 20, 30, 60, 144] {
            let want = if cap > 0 { own(rate).min(cap as f64) } else { own(rate) };
            assert_eq!(pace::limit_fps(false, BASE, rate, cap), Some(want), "rate {rate} cap {cap}");
            // Uncapped: none, whatever the rate and cap.
            assert_eq!(pace::limit_fps(true, BASE, rate, cap), None);
        }
    }
    // Under the title's rate, the cap wins; over it, the title's rate.
    assert_eq!(pace::limit_fps(false, BASE, 0, 30), Some(30.0));
    assert_eq!(pace::limit_fps(false, BASE, 2, 30), Some(own(2)));
}

#[test]
fn off_grid_pace_is_the_limit_gap() {
    for rate in 0..=2u32 {
        for cap in [0u64, 20, 30, 60, 144] {
            let own = BASE * (rate + 1);
            let want = if cap > 0 { own.max(Duration::from_secs_f64(1.0 / cap as f64)) } else { own };
            assert_eq!(pace::limit_gap(false, BASE, rate, cap), want, "rate {rate} cap {cap}");
            assert_eq!(pace::limit_gap(true, BASE, rate, cap), Duration::ZERO);
            // Off the grid: every tick, the limit's gap (locked or not: not on the grid).
            let c = pass(false, None, false, cap, rate);
            assert_eq!(pace::interval_pace(&c, None, || None), (1, want));
            let c = pass(false, Some(display(144.0)), false, cap, rate);
            assert_eq!(pace::interval_pace(&c, None, || Some(9)), (1, want));
            // Uncapped: no pace.
            let c = pass(false, None, true, cap, rate);
            assert_eq!(pace::interval_pace(&c, None, || None), (1, Duration::ZERO));
        }
    }
    assert_eq!(pace::limit_gap(false, BASE, 0, 0), BASE);
    assert_eq!(pace::limit_gap(false, BASE, 0, 30), ns(33_333_333));
    // A cap above the title's rate changes nothing.
    assert_eq!(pace::limit_gap(false, BASE, 0, 144), BASE);
}

#[test]
fn grid_interval_from_refreshes_for() {
    let fps = pace::limit_fps(false, BASE, 0, 0);
    for (hz, n) in HZ.iter().zip([1u64, 2, 3, 3, 4]) {
        let d = display(*hz);
        let c = pass(true, Some(d), false, 0, 0);
        let want = crate::displayclock::refreshes_for(1.0 / d.as_secs_f64(), fps.unwrap()) as u64;
        assert_eq!(want, n, "refreshes_for at {hz} Hz");
        assert_eq!(pace::interval_pace(&c, fps, || None), (n, d * n as u32), "{hz}");
        // A forced value (a tool row) wins, with or without a limit.
        assert_eq!(pace::interval_pace(&c, fps, || Some(2)), (2, d * 2));
        assert_eq!(pace::interval_pace(&c, None, || Some(5)), (5, d * 5));
        // Uncapped: every refresh.
        assert_eq!(pace::interval_pace(&pass(true, Some(d), true, 0, 0), None, || None), (1, d));
    }
    // A frame cap of 30 at 120 Hz is every 4th refresh; at 240 Hz every 8th.
    let c = pass(true, Some(display(120.0)), false, 30, 0);
    assert_eq!(pace::interval_pace(&c, pace::limit_fps(false, BASE, 0, 30), || None).0, 4);
    // The forced value is asked only on the grid (not off it, not on the own timer).
    let asked = Cell::new(false);
    let _ = pace::interval_pace(&pass(false, None, false, 0, 0), None, || {
        asked.set(true);
        None
    });
    let _ = pace::interval_pace(&pass(true, None, false, 0, 0), None, || {
        asked.set(true);
        None
    });
    assert!(!asked.get());
}

#[test]
fn own_timer_interval_meets_a_frame_cap() {
    for (cap, rate, want) in [(0u64, 0u32, 1u64), (60, 0, 1), (45, 0, 2), (30, 0, 2), (20, 0, 3), (30, 2, 3), (0, 1, 2), (0, 2, 3), (144, 0, 1)] {
        let c = pass(true, None, false, cap, rate);
        assert_eq!(pace::interval_pace(&c, None, || None), (want, BASE * want as u32), "cap {cap} rate {rate}");
        // Uncapped, or on a diagnosis rate: no pace, the interval as asked.
        let c = pass(true, None, true, cap, rate);
        assert_eq!(pace::interval_pace(&c, None, || None), (want, Duration::ZERO));
        let c = Pass { diag: true, ..pass(true, None, false, cap, rate) };
        assert_eq!(pace::interval_pace(&c, None, || None), (want, Duration::ZERO));
    }
    // The own timer's own period (a 1 kHz period): a 30 fps cap is 34 of its ticks (1 / 30 s = 33.3 ticks, rounded up).
    let c = Pass { period: Duration::from_millis(1), ..pass(true, None, false, 30, 0) };
    assert_eq!(pace::interval_pace(&c, None, || None).0, 34);
}

#[test]
fn due_on_grid_and_off_grid() {
    let t0 = Instant::now();
    let pace_gap = ns(33_366_666);
    // On the grid: only at a tick, `interval` ticks after the last flip.
    assert!(!pace::due(true, false, 10, 8, 2, t0, t0, pace_gap));
    assert!(!pace::due(true, false, 10, 7, 2, t0, t0, pace_gap));
    assert!(!pace::due(true, true, 9, 8, 2, t0, t0, pace_gap));
    assert!(pace::due(true, true, 10, 8, 2, t0, t0, pace_gap));
    assert!(pace::due(true, true, 12, 8, 2, t0, t0, pace_gap));
    assert!(pace::due(true, true, 5, 5, 0, t0, t0, pace_gap));
    // Off the grid: 50 us early is due, 51 us early is not; a tick does not matter.
    let line = t0 + pace_gap;
    for tick in [false, true] {
        assert!(pace::due(false, tick, 0, 0, 1, line - us(50), t0, pace_gap));
        assert!(!pace::due(false, tick, 0, 0, 1, line - us(51), t0, pace_gap));
        assert!(pace::due(false, tick, 0, 0, 1, line + us(1), t0, pace_gap));
        // No pace (uncapped): always.
        assert!(pace::due(false, tick, 0, 0, 1, t0, t0, Duration::ZERO));
    }
}

#[test]
fn late_tick_moves_to_the_later_step_and_uncapped_skips() {
    let t0 = Instant::now();
    let p = BASE;
    // On time or early: the tick's own time.
    assert_eq!(pace::tick_at(t0, t0, None, p), t0);
    assert_eq!(pace::tick_at(t0 + p, t0, None, p), t0 + p);
    // 2.5 steps late: two steps on (the thread's own timer).
    assert_eq!(pace::tick_at(t0, t0 + p * 5 / 2, None, p), t0 + p * 2);
    assert_eq!(pace::tick_at(t0, t0 + p - ns(1), None, p), t0);
    assert_eq!(pace::tick_at(t0, t0 + p, None, p), t0 + p);
    // Locked: the display's period is the step and 300 us counts as late already.
    let d = display(144.0);
    assert_eq!(pace::tick_at(t0, t0 + us(100), Some(d), p), t0);
    assert_eq!(pace::tick_at(t0, t0 + d - us(300), Some(d), p), t0 + d);
    assert_eq!(pace::tick_at(t0, t0 + d - us(301), Some(d), p), t0);
    assert_eq!(pace::tick_at(t0, t0 + d * 5 / 2, Some(d), p), t0 + d * 2);
    // After a tick, capped and on the own timer: the next one period on, behind or not (catch-up).
    let mut target = 7;
    assert_eq!(pace::after_tick(false, false, t0, t0 + p / 2, p, &mut target), t0 + p);
    assert_eq!(pace::after_tick(false, false, t0, t0 + p * 3, p, &mut target), t0 + p);
    assert_eq!(target, 7);
    // Uncapped: on time the same; held up past the next tick, one period from now (no burst).
    assert_eq!(pace::after_tick(false, true, t0, t0 + p / 2, p, &mut target), t0 + p);
    assert_eq!(pace::after_tick(false, true, t0, t0 + p * 3, p, &mut target), t0 + p * 3 + p);
    assert_eq!(target, 7);
    // Locked: the target moves on and the tick is a period from now.
    assert_eq!(pace::after_tick(true, false, t0, t0 + p * 3, p, &mut target), t0 + p * 4);
    assert_eq!(target, 8);
    assert_eq!(pace::after_tick(true, true, t0, t0, p, &mut target), t0 + p);
    assert_eq!(target, 9);
}

#[test]
fn tick_counts_the_vblank_and_takes_its_time() {
    let mut p = Port::new(1);
    pace::note_tick(&mut p, 12_345, 99_000);
    assert_eq!((p.vblanks, p.vblank_time, p.vblank_tsc), (1, 12_345, 99_000));
    pace::note_tick(&mut p, 29_000, 120_000);
    assert_eq!((p.vblanks, p.vblank_time, p.vblank_tsc), (2, 29_000, 120_000));
    // Nothing else moves.
    assert_eq!((p.count, p.current, p.process_time, p.tsc, p.last_flip_vblank), (0, -1, 0, 0, 0));
}

#[test]
fn only_a_ready_front_flip_is_shown() {
    let mut p = Port::new(1);
    p.pending.push_back(flip(0, false, false));
    p.pending.push_back(flip(1, true, false));
    // The front waits on its GPU work: the ready one behind it waits too, and the queue is intact.
    assert!(pace::show_front(&mut p, true, true, || unreachable!()).is_none());
    assert_eq!((p.pending.len(), p.count, p.current), (2, 0, -1));
    // Ready but not due: not shown.
    p.pending[0].ready = true;
    assert!(pace::show_front(&mut p, false, true, || unreachable!()).is_none());
    assert_eq!((p.pending.len(), p.count, p.current), (2, 0, -1));
    // Ready and due: the front, in order.
    let f = pace::show_front(&mut p, true, true, || unreachable!()).unwrap();
    assert_eq!((f.index, p.pending.len(), p.current, p.count), (0, 1, 0, 1));
    let f = pace::show_front(&mut p, true, true, || unreachable!()).unwrap();
    assert_eq!((f.index, p.pending.len(), p.current, p.count), (1, 0, 1, 2));
    assert!(pace::show_front(&mut p, true, true, || unreachable!()).is_none());
}

#[test]
fn flip_show_sets_current_count_arg_tsc_and_the_256_time_record() {
    let t0 = Instant::now();
    // At a tick: the vblank's process time and tsc; the clock is not read.
    let mut p = Port::new(1);
    p.vblanks = 5;
    p.vblank_time = 777;
    p.vblank_tsc = 888;
    p.last_flip_vblank = 3;
    p.count = 41;
    p.pending.push_back(flip(3, true, false));
    let f = pace::show_front(&mut p, true, true, || unreachable!()).unwrap();
    assert_eq!((f.index, f.arg, f.submit_tsc), (3, 10, 1003));
    assert_eq!((p.current, p.count, p.flip_arg, p.submit_tsc), (3, 42, 10, 1003));
    assert_eq!((p.process_time, p.tsc, p.last_flip_vblank), (777, 888, 5));
    // Off a tick: the clock's, read once.
    let reads = Cell::new(0);
    p.vblanks = 6;
    p.pending.push_back(flip(-1, true, true));
    let f = pace::show_front(&mut p, true, false, || {
        reads.set(reads.get() + 1);
        (4_000, 5_000)
    })
    .unwrap();
    assert_eq!((f.index, p.current, p.count, p.flip_arg, p.submit_tsc), (-1, -1, 43, 6, 999));
    assert_eq!((p.process_time, p.tsc, p.last_flip_vblank, reads.get()), (4_000, 5_000, 6, 1));
    // The flip's place: on a grid the tick's; off it the line while on time, else now.
    let (tick_at, now, last) = (t0 + ns(7), t0 + Duration::from_secs(1), t0 + Duration::from_millis(900));
    let gap = Duration::from_millis(100);
    assert_eq!(pace::flip_place(true, tick_at, now, last, gap), tick_at);
    assert_eq!(pace::flip_place(false, tick_at, now, last, gap), last + gap); // exactly on the line
    assert_eq!(pace::flip_place(false, tick_at, now + us(999), last, gap), last + gap); // 999 us late: on time
    assert_eq!(pace::flip_place(false, tick_at, now + us(1000), last, gap), now + us(1000)); // 1 ms late: now
    assert_eq!(pace::flip_place(false, tick_at, now - us(500), last, gap), last + gap); // early: the line
    assert_eq!(pace::flip_place(false, tick_at, now, last, Duration::ZERO), now); // no pace: now
    // The time record keeps the last 256.
    let mut times = VecDeque::new();
    for n in 1..=300u64 {
        pace::record_flip(&mut times, n, t0 + ns(n));
    }
    assert_eq!(times.len(), 256);
    assert_eq!((times.front().unwrap().0, times.back().unwrap().0), (45, 300));
    let mut few = VecDeque::new();
    pace::record_flip(&mut few, 1, t0);
    assert_eq!(few.len(), 1);
}

#[test]
fn flip_time_and_latest_flip_answers() {
    let t0 = Instant::now();
    let mut times = VecDeque::new();
    assert_eq!((pace::latest_in(&times), pace::flip_time_in(&times, 1)), (None, None));
    // One entry: its gap to the one before is 0.
    pace::record_flip(&mut times, 10, t0 + ns(100));
    assert_eq!(pace::latest_in(&times), Some((10, t0 + ns(100), Duration::ZERO)));
    assert_eq!(pace::flip_time_in(&times, 10), Some(t0 + ns(100)));
    assert_eq!(pace::flip_time_in(&times, 9), None);
    assert_eq!(pace::flip_time_in(&times, 11), None);
    for n in 11..=400u64 {
        pace::record_flip(&mut times, n, t0 + ns(100 * n));
    }
    // Latest, and the gap to the one before.
    assert_eq!(pace::latest_in(&times), Some((400, t0 + ns(40_000), ns(100))));
    // The oldest kept (145) answers; the one before it (144) does not; a later one than shown does not.
    assert_eq!(pace::flip_time_in(&times, 145), Some(t0 + ns(14_500)));
    assert_eq!(pace::flip_time_in(&times, 144), None);
    assert_eq!(pace::flip_time_in(&times, 400), Some(t0 + ns(40_000)));
    assert_eq!(pace::flip_time_in(&times, 401), None);
    assert_eq!(pace::flip_time_in(&times, 0), None);
    // A gap in the numbers is not answered with a neighbour's time.
    let mut gappy = VecDeque::new();
    for n in [1u64, 2, 5] {
        pace::record_flip(&mut gappy, n, t0 + ns(n));
    }
    assert_eq!(pace::flip_time_in(&gappy, 3), None);
    assert_eq!(pace::flip_time_in(&gappy, 2), None); // (the index counted back from 5 is flip 1)
    assert_eq!(pace::flip_time_in(&gappy, 5), Some(t0 + ns(5)));
}

#[test]
fn queued_flip_and_flips_pending_follow_the_queue() {
    use std::sync::atomic::Ordering::Relaxed;
    let _serial = PORT_TEST.lock();
    struct ResetPort;
    impl Drop for ResetPort {
        fn drop(&mut self) {
            *PORT.lock() = None;
        }
    }
    let _reset = ResetPort;
    let mut p = Port::new(3);
    p.count = 20;
    p.buffers[0] = Some(DisplayBuffer { addr: 1, metadata: 0, set: 0 });
    *PORT.lock() = Some(p);
    assert_eq!(flips_pending(), 0);
    // A CPU flip, a GPU flip and a reserved GPU flip: the ordinal each will be shown as.
    assert_eq!(submit_flip(1, -1, 0), 0);
    assert_eq!((QUEUED_FLIP.load(Relaxed), flips_pending()), (21, 1));
    let r = submit_flip_receipt(1, 0, 4).unwrap();
    assert_eq!((r.display_ordinal, QUEUED_FLIP.load(Relaxed), flips_pending()), (22, 22, 2));
    let r = reserve_flip_receipt(1, 0, 5).unwrap();
    assert_eq!((r.display_ordinal, QUEUED_FLIP.load(Relaxed), flips_pending()), (23, 23, 3));
    // Which kind of flip each is: only sceVideoOutSubmitFlip's is a CPU flip.
    let kinds: Vec<(i32, bool, bool)> = port(1, |p| p.pending.iter().map(|f| (f.index, f.ready, f.cpu)).collect()).unwrap();
    assert_eq!(kinds, vec![(-1, true, true), (0, true, false), (0, false, false)]);
    // Popping shows them in order and the pending length follows; the count moves on.
    port(1, |p| {
        assert_eq!(pace::show_front(p, true, true, || unreachable!()).unwrap().index, -1);
        assert_eq!(pace::show_front(p, true, true, || unreachable!()).unwrap().index, 0);
        assert!(pace::show_front(p, true, true, || unreachable!()).is_none()); // the reserved one waits
        assert_eq!(p.count, 22);
    })
    .unwrap();
    assert_eq!(flips_pending(), 1);
    assert_eq!(QUEUED_FLIP.load(Relaxed), 23);
}

#[test]
fn a_cpu_blank_flip_is_counted_cpu_flip_blank() {
    // A CPU flip with no buffer is blank, native or not; a GPU flip is never named.
    for native in [false, true] {
        assert_eq!(pace::cpu_flip_name(-1, true, native), Some("cpu_flip_blank"));
        assert_eq!(pace::cpu_flip_name(-1, false, native), None);
        for index in [0, 5, 15] {
            assert_eq!(pace::cpu_flip_name(index, false, native), None);
        }
    }
    let before = cpu_flip_counts().0;
    let n = super::note_cpu_flip(&flip(-1, true, true), 1, || unreachable!(), |_| {});
    assert_eq!(n, Some("cpu_flip_blank"));
    assert!(cpu_flip_counts().0 > before);
    // A GPU flip with no buffer is not counted and does not ask for the native state.
    assert_eq!(super::note_cpu_flip(&flip(-1, true, false), 2, || unreachable!(), |_| {}), None);
}

#[test]
fn a_cpu_flip_with_a_buffer_is_counted_cpu_flip_not_presented_in_a_native_boot() {
    for index in [0, 5, 15] {
        assert_eq!(pace::cpu_flip_name(index, true, true), Some("cpu_flip_not_presented"));
        // The old presenter shows it: no name (must change nothing).
        assert_eq!(pace::cpu_flip_name(index, true, false), None);
    }
    let before = cpu_flip_counts().1;
    assert_eq!(super::note_cpu_flip(&flip(2, true, true), 3, || true, |_| {}), Some("cpu_flip_not_presented"));
    assert!(cpu_flip_counts().1 > before);
    assert_eq!(super::note_cpu_flip(&flip(2, true, true), 4, || false, |_| {}), None);
    assert_eq!(super::note_cpu_flip(&flip(2, true, false), 5, || unreachable!(), |_| {}), None);
}

#[test]
fn present_buffer_stands_down_once_the_native_present_started() {
    // (Not by setting the present worker's own flag: its tests serialize on a lock of their own.)
    assert!(!pace::present_stands_down(false, false));
    assert!(pace::present_stands_down(true, false));
    assert!(pace::present_stands_down(false, true));
    assert!(pace::present_stands_down(true, true));
}
