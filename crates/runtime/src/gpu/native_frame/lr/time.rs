//! Piece rtime: per-interval busy and blocked time by role for the live replay.
//!
//! One line per played frame (LIVE-REPLAY-PLAN rule 13, owner G381 item 13):
//! `live_time frame <n> wall_ms W gpu_ms q<slot>=G... cpu_busy_ms <role>=B... sum=S max=M process_cpu_ms P <mark>`, the mark being the last
//! word: `cold` (frame 0, or a frame played alone), `warmup` (a frame that has a later one) or `warm` (the last frame of a session).
//!
//! * wall: `Instant` (Windows QueryPerformanceCounter) from the end of `Interval::start` to the start of `Interval::end`.
//! * GPU: the engine's always-on batch timestamps (`gputime`; the device's timestampPeriod is applied there). `end` drains once, never
//!   waits, and sums the spans of the flips that began inside the interval, per queue. Queues overlap on the GPU, so they are printed per
//!   queue and never added. A flip whose batches the device has not finished is not read: the line then says `gpu_incomplete`, and with no
//!   flip read at all `gpu_ms none` (a number the engine did not measure is never printed as 0).
//! * CPU: per engine thread role with a registered thread, busy = wall minus the role's blocked and idle time at the `flipstats` sites over
//!   the same interval (`flipstats::snapshot` twice). A role registered only after the interval began has no complete blocked count and
//!   prints `late`; it is left out of sum and max. One registered thread per role is assumed (the engine's `flip` makes the same one).
//! * Process CPU: the GetProcessTimes delta (it advances in clock ticks, so a short frame reads coarsely); `n/a` when the call failed.
//!
//! Cost: nothing per draw, dispatch or command. Per frame: two `Instant` reads, two `flipstats::snapshot` calls (12 relaxed loads and one
//! leaf lock each), two GetProcessTimes calls, one `gputime::drain` (one leaf lock, one vkGetQueryPoolResults per queue with finished
//! batches), and one line formatted. The engine's own cost is one more relaxed add per blocked wait.

#![allow(dead_code)] // the player (piece rplay) is the caller

use super::super::flipstats::{self, ROLE_NAMES, ROLES, Snap};
use super::super::gputime::{self, FlipGpu};
use super::super::submit::{MAX_QUEUES, Spine};
use std::time::Instant;

/// A role's busy time over the interval.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Busy {
    /// No engine thread of the role is registered: the role is not printed.
    Absent,
    /// The role's thread registered after the interval began: its blocked count is incomplete.
    Late,
    /// Wall minus blocked, in ns (never below 0).
    Ns(u64),
}

/// What one interval measured.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Times {
    pub wall_ns: u64,
    /// Per queue: the summed GPU span of the batches timed in the interval's flips, and how many batches.
    pub gpu_ns: [u64; MAX_QUEUES],
    pub gpu_batches: [u32; MAX_QUEUES],
    /// Flips that began in the interval, and how many of them were read in full.
    pub flips_begun: u64,
    pub flips_read: u64,
    pub busy: [Busy; ROLES],
    /// The process CPU time over the interval in us, None when it could not be read.
    pub process_cpu_us: Option<u64>,
    /// What kind of frame the interval measured: the last word of its line.
    pub mark: Mark,
}

/// The kind of frame an interval measured (the last word of the `live_time` line, `Mark::word`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mark {
    /// The frame was played alone, or is frame 0 of a session (image creation, imports and first uploads fall inside it).
    Cold,
    /// A frame of a session that a later frame follows (the engine carries its state on).
    Warmup,
    /// The last frame of a session: the one the merge's timing report reads.
    Warm,
}

impl Mark {
    /// The word the line ends with.
    pub(crate) fn word(self) -> &'static str {
        match self {
            Mark::Cold => "cold",
            Mark::Warmup => "warmup",
            Mark::Warm => "warm",
        }
    }
}

impl Times {
    /// The same numbers, marked as the player's frame is (an interval ends marked cold: the frame played alone).
    pub(crate) fn marked(mut self, mark: Mark) -> Times {
        self.mark = mark;
        self
    }
}

/// An interval's start: the clock, the blocked counters and the process CPU time.
pub(crate) struct Interval {
    snap: Snap,
    process_cpu_us: Option<u64>,
    flip_no: u64,
    t0: Instant,
}

impl Interval {
    /// The counters are read first and the clock last, so the interval begins as the clock starts.
    pub(crate) fn start() -> Interval {
        let snap = flipstats::snapshot();
        let process_cpu_us = flipstats::process_cpu_us_checked();
        let flip_no = flipstats::flip_no();
        Interval { snap, process_cpu_us, flip_no, t0: Instant::now() }
    }

    /// The interval's end: the clock is read first, then the counters, then the GPU spans are drained once (never a wait). The frame is
    /// marked cold (it is played alone); a session's player marks it with `Times::marked`.
    pub(crate) fn end(self, spine: &Spine) -> Times {
        let t1 = Instant::now();
        let snap = flipstats::snapshot();
        let process_cpu_us = flipstats::process_cpu_us_checked();
        let flip_no = flipstats::flip_no();
        let mut gpu = Vec::new();
        gputime::drain(spine, &mut gpu);
        self.finish(t1, snap, process_cpu_us, flip_no, &gpu)
    }

    /// The numbers of the interval from the readings at its end (apart from the device: the tests give the readings).
    fn finish(self, t1: Instant, snap: Snap, process_cpu_us: Option<u64>, flip_no: u64, gpu: &[FlipGpu]) -> Times {
        let wall_ns = t1.saturating_duration_since(self.t0).as_nanos() as u64;
        let mut gpu_ns = [0u64; MAX_QUEUES];
        let mut gpu_batches = [0u32; MAX_QUEUES];
        let mut flips_read = 0u64;
        // Only the flips that began inside the interval (an earlier flip drained now belongs to an earlier interval).
        for f in gpu.iter().filter(|f| f.flip >= self.flip_no && f.flip < flip_no) {
            flips_read += 1;
            for q in 0..MAX_QUEUES {
                gpu_ns[q] += f.ns[q];
                gpu_batches[q] += f.batches[q];
            }
        }
        let blocked = snap.blocked_since(&self.snap);
        let busy = std::array::from_fn(|r| match (snap.registered[r], self.snap.registered[r]) {
            (false, _) => Busy::Absent,
            (true, false) => Busy::Late,
            (true, true) => Busy::Ns(wall_ns.saturating_sub(blocked[r])),
        });
        Times {
            wall_ns,
            gpu_ns,
            gpu_batches,
            flips_begun: flip_no.saturating_sub(self.flip_no),
            flips_read,
            busy,
            process_cpu_us: match (self.process_cpu_us, process_cpu_us) {
                (Some(a), Some(b)) => Some(b.saturating_sub(a)),
                _ => None,
            },
            mark: Mark::Cold,
        }
    }
}

fn ms(ns: u64) -> String {
    format!("{:.3}", ns as f64 / 1e6)
}

/// The `live_time` line of frame `frame`.
pub(crate) fn fmt_line(frame: u64, t: &Times) -> String {
    let mut o = format!("live_time frame {frame} wall_ms {} gpu_ms", ms(t.wall_ns));
    if t.flips_read == 0 {
        o.push_str(" none");
    } else {
        for q in 0..MAX_QUEUES {
            if t.gpu_batches[q] != 0 {
                o.push_str(&format!(" q{q}={}", ms(t.gpu_ns[q])));
            }
        }
        if t.flips_read < t.flips_begun {
            o.push_str(" gpu_incomplete");
        }
    }
    o.push_str(" cpu_busy_ms");
    let (mut sum, mut max, mut n) = (0u64, 0u64, 0u32);
    for r in 0..ROLES {
        match t.busy[r] {
            Busy::Absent => {}
            Busy::Late => o.push_str(&format!(" {}=late", ROLE_NAMES[r])),
            Busy::Ns(b) => {
                o.push_str(&format!(" {}={}", ROLE_NAMES[r], ms(b)));
                sum += b;
                max = max.max(b);
                n += 1;
            }
        }
    }
    if n == 0 {
        o.push_str(" none sum=none max=none");
    } else {
        o.push_str(&format!(" sum={} max={}", ms(sum), ms(max)));
    }
    match t.process_cpu_us {
        Some(us) => o.push_str(&format!(" process_cpu_ms {:.3}", us as f64 / 1000.0)),
        None => o.push_str(" process_cpu_ms n/a"),
    }
    o.push(' ');
    o.push_str(t.mark.word());
    o
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::super::flipstats::{ROLE_FORMS, ROLE_GAME, ROLE_PRESENT, reader_role};
    use std::time::Duration;

    fn interval(snap: Snap, flip_no: u64, proc: Option<u64>) -> Interval {
        Interval { snap, process_cpu_us: proc, flip_no, t0: Instant::now() }
    }

    fn flip(flip: u64, q0: u64, q1: u64) -> FlipGpu {
        let mut f = FlipGpu { flip, ..Default::default() };
        f.ns[0] = q0;
        f.batches[0] = u32::from(q0 != 0);
        f.ns[1] = q1;
        f.batches[1] = u32::from(q1 != 0) * 3;
        f
    }

    fn times() -> Times {
        let mut t = Times {
            wall_ns: 16_500_000,
            gpu_ns: [0; MAX_QUEUES],
            gpu_batches: [0; MAX_QUEUES],
            flips_begun: 1,
            flips_read: 1,
            busy: [Busy::Absent; ROLES],
            process_cpu_us: Some(31_250),
            mark: Mark::Cold,
        };
        t.gpu_ns[0] = 7_250_000;
        t.gpu_batches[0] = 2;
        t.gpu_ns[1] = 1_000_000;
        t.gpu_batches[1] = 1;
        t.busy[ROLE_PRESENT] = Busy::Ns(2_000_000);
        t.busy[reader_role(0)] = Busy::Ns(12_500_000);
        t.busy[reader_role(1)] = Busy::Ns(500_000);
        t
    }

    /// The full form: wall, GPU per queue, CPU per role in role order, sum, max, process, cold.
    #[test]
    fn the_line_has_every_field() {
        assert_eq!(
            fmt_line(3, &times()),
            "live_time frame 3 wall_ms 16.500 gpu_ms q0=7.250 q1=1.000 cpu_busy_ms present=2.000 reader_q0=12.500 reader_q1=0.500 sum=15.000 max=12.500 process_cpu_ms 31.250 cold"
        );
    }

    /// The last word is the mark, for every value of it; the rest of the line does not depend on the mark; an interval ends marked cold
    /// (the frame played alone, as before this piece) and `marked` changes nothing else.
    #[test]
    fn the_last_word_is_cold_warmup_or_warm_by_mark() {
        let t = times();
        assert_eq!(t.mark, Mark::Cold);
        let body = fmt_line(3, &t);
        assert!(body.ends_with(" process_cpu_ms 31.250 cold"), "{body}");
        let stem = body.strip_suffix(" cold").unwrap();
        for (mark, word) in [(Mark::Cold, "cold"), (Mark::Warmup, "warmup"), (Mark::Warm, "warm")] {
            assert_eq!(mark.word(), word);
            let m = t.marked(mark);
            assert_eq!(m.mark, mark);
            assert_eq!(fmt_line(3, &m), format!("{stem} {word}"), "{word}");
            assert_eq!(fmt_line(3, &m).split_whitespace().last(), Some(word));
            assert_eq!(Times { mark: Mark::Cold, ..m }, t, "only the mark differs");
        }
        // An interval's own end marks it cold.
        let s = Snap::default();
        let iv = interval(s, 0, None);
        let t1 = iv.t0 + Duration::from_millis(1);
        assert_eq!(iv.finish(t1, s, None, 0, &[]).mark, Mark::Cold);
        // A line with no GPU read and no role still ends in its mark.
        let mut n = t.marked(Mark::Warmup);
        n.flips_read = 0;
        n.busy = [Busy::Absent; ROLES];
        n.process_cpu_us = None;
        assert!(fmt_line(1, &n).ends_with(" sum=none max=none process_cpu_ms n/a warmup"));
    }

    /// Each other form of each field: no GPU read, an incomplete GPU read, a late and an absent role, no role at all, no process reading,
    /// a frame that is warm.
    #[test]
    fn the_line_names_what_was_not_measured() {
        let mut t = times();
        t.flips_read = 0;
        assert!(fmt_line(0, &t).contains(" gpu_ms none cpu_busy_ms "), "{}", fmt_line(0, &t));
        let mut t = times();
        t.flips_begun = 2;
        assert!(fmt_line(0, &t).contains(" gpu_ms q0=7.250 q1=1.000 gpu_incomplete cpu_busy_ms "));
        let mut t = times();
        t.busy[ROLE_FORMS] = Busy::Late;
        let l = fmt_line(1, &t);
        assert!(l.contains(" present=2.000 forms=late reader_q0="), "{l}");
        assert!(l.contains(" sum=15.000 max=12.500 "), "late is left out of sum and max: {l}");
        let mut t = times();
        t.busy = [Busy::Absent; ROLES];
        assert!(fmt_line(1, &t).contains(" cpu_busy_ms none sum=none max=none process_cpu_ms 31.250"));
        let mut t = times();
        t.busy = [Busy::Late; ROLES];
        assert!(fmt_line(1, &t).contains(" game=late "), "late roles only: sum and max have nothing");
        assert!(fmt_line(1, &t).contains(" sum=none max=none "));
        let mut t = times();
        t.process_cpu_us = None;
        t.mark = Mark::Warm;
        let l = fmt_line(9, &t);
        assert!(l.ends_with(" max=12.500 process_cpu_ms n/a warm"), "{l}");
        let mut t = times();
        t.gpu_batches = [0; MAX_QUEUES];
        assert!(fmt_line(9, &t).contains(" gpu_ms cpu_busy_ms "), "a read flip with no timed batch names no queue");
    }

    /// busy = wall - blocked per role; a role that never blocked shows busy = wall (made-up report); a role blocked longer than the
    /// wall shows 0, never a wrap; a role registered at the end only is late; one that is not registered is absent.
    #[test]
    fn busy_is_wall_minus_blocked_per_role() {
        let (a, b, c) = (ROLE_PRESENT, reader_role(0), reader_role(1));
        let mut s0 = Snap::default();
        for r in [a, b, c, ROLE_FORMS] {
            s0.registered[r] = true;
        }
        s0.blocked_ns[a] = 100;
        let mut s1 = s0;
        s1.blocked_ns[a] += 4_000;
        s1.blocked_ns[b] += 10_000_000_000;
        s1.registered[ROLE_GAME] = false;
        s1.registered[reader_role(2)] = true;
        let iv = interval(s0, 5, Some(1_000));
        let t1 = iv.t0 + Duration::from_millis(20);
        let t = iv.finish(t1, s1, Some(5_000), 6, &[]);
        assert_eq!(t.wall_ns, 20_000_000);
        assert_eq!(t.busy[a], Busy::Ns(20_000_000 - 4_000));
        assert_eq!(t.busy[b], Busy::Ns(0));
        assert_eq!(t.busy[c], Busy::Ns(20_000_000), "a role that never blocked is busy for the whole wall");
        assert_eq!(t.busy[ROLE_FORMS], Busy::Ns(20_000_000));
        assert_eq!(t.busy[reader_role(2)], Busy::Late);
        assert_eq!(t.busy[ROLE_GAME], Busy::Absent);
        assert_eq!(t.busy[ROLE_FORMS + 1], Busy::Absent);
        assert_eq!(t.process_cpu_us, Some(4_000));
        assert_eq!((t.flips_begun, t.flips_read), (1, 0));
    }

    /// GPU: the flips that began in the interval are summed per queue; a flip before or after it is left out.
    #[test]
    fn gpu_sums_the_flips_of_the_interval() {
        let s = Snap::default();
        let iv = interval(s, 10, None);
        let t1 = iv.t0 + Duration::from_millis(1);
        let gpu = [flip(9, 99, 99), flip(10, 1_000, 0), flip(11, 2_000, 500), flip(12, 7, 7)];
        let t = iv.finish(t1, s, None, 12, &gpu);
        assert_eq!((t.flips_begun, t.flips_read), (2, 2));
        assert_eq!(t.gpu_ns[0], 3_000);
        assert_eq!(t.gpu_ns[1], 500);
        assert_eq!((t.gpu_batches[0], t.gpu_batches[1]), (2, 3));
        assert_eq!(t.gpu_ns[2], 0);
        assert_eq!(t.process_cpu_us, None, "no reading at either end is no number");
    }

    /// Must change nothing: an interval with equal readings and no flips gives wall only, with no GPU and every registered role busy for it.
    #[test]
    fn an_idle_interval_changes_nothing() {
        let mut s = Snap::default();
        s.registered[ROLE_PRESENT] = true;
        let iv = interval(s, 4, Some(10));
        let t1 = iv.t0 + Duration::from_millis(2);
        let t = iv.finish(t1, s, Some(10), 4, &[]);
        assert_eq!(t.gpu_batches, [0; MAX_QUEUES]);
        assert_eq!((t.flips_begun, t.flips_read), (0, 0));
        assert_eq!(t.busy[ROLE_PRESENT], Busy::Ns(2_000_000));
        assert_eq!(t.process_cpu_us, Some(0));
        let l = fmt_line(0, &t);
        assert!(l.starts_with("live_time frame 0 wall_ms 2.000 gpu_ms none cpu_busy_ms present=2.000 sum=2.000 max=2.000 process_cpu_ms 0.000"), "{l}");
    }

    /// `start` reads the live counters: a wait booked between start and finish is subtracted from that role's wall time.
    #[test]
    fn start_and_finish_on_the_live_counters() {
        let role = reader_role(4);
        let iv = Interval::start();
        std::thread::spawn(move || {
            flipstats::set_role(role);
            flipstats::blocked(flipstats::SITE_FEED_IDLE, 300_000);
        })
        .join()
        .unwrap();
        let mut now = flipstats::snapshot();
        // (A role is registered by the engine's threads; the test marks its role registered at both ends.)
        let mut start_snap = iv.snap;
        start_snap.registered[role] = true;
        now.registered[role] = true;
        let iv = Interval { snap: start_snap, ..iv };
        let t1 = iv.t0 + Duration::from_millis(1);
        let t = iv.finish(t1, now, None, flipstats::flip_no(), &[]);
        assert_eq!(t.busy[role], Busy::Ns(1_000_000 - 300_000));
    }
}
