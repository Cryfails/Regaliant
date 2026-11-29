//! P3 frame overlap (`tune overlap`, design-p3.md): a compute command processor goes on past a
//! wait for another queue's unfinished batch instead of waiting on the CPU.
//!
//! The coupling: a compute queue's CP waits on the CPU for a graphics batch of the previous
//! frame's GPU tail (its dispatch's preparation read words that batch writes: pointers,
//! descriptors, followed loads), and only then records and submits the batch the next frame's
//! graphics head waits for. 98.4% of such dispatches read the same words after the wait
//! (design-gpuwords2.md). Here the CP records on, held, with the words as read; its batches reach
//! the GPU only once every writer completed and every word it used is proved current.
//!
//! Flow (the CP side is in `cp.rs`, `Cp::ov_*`):
//! 1. `Cp::ov_pre` arms the executor (`ov_arm`) before a dispatch packet of a compute CP that
//!    records as usual (no stretch, run or held work).
//! 2. `ov_take` (the hook in `sync_for_reads`, before the CPU wait for another queue's batch):
//!    the armed executor stops the dispatch (it records nothing) and asks for a stretch
//!    (`ov_request`). Census mode only counts.
//! 3. `Cp::ov_started` submits the open batch, holds the executor (`ov_begin`, the held mode of
//!    a stretch past a label wait) and runs the dispatch again. Held, `ov_take` takes every such
//!    wait on speculation (`Exec::sw_speculate`: writer, range, hash of the words used).
//! 4. `Cp::ov_due` polls each packet whether the writers completed (`ov_writers_done`); that, or
//!    a stop, settles it (`Cp::ov_settle`, `ov_check`): committed (`past_commit`) or dropped
//!    (`past_drop`, recorded again from the dispatch).
//!
//! The stretch's write journal (`journal_begin` .. `journal_end`): what batches submitted while it
//! records write (every queue's, `exec::journal_note`), checked against its CPU reads.

use super::*;
use crate::gpu::ranges::Ranges;

/// Commands one stretch records at most before it settles.
pub(in crate::gpu) const OV_MAX_CMDS: u64 = 256;
/// Mode 3: CPU reads one stretch hashes at most for its check.
const OV_CHECK_MAX: usize = 4096;
/// Mode 3: the largest CPU read hashed (larger ones are left to the journal).
const OV_CHECK_BYTES: u64 = 16 << 20;
/// The first back-off after a drop (triggers that wait as before), and its cap.
const OV_BACKOFF_MIN: u32 = 8;
const OV_BACKOFF_MAX: u32 = 256;

/// An executor's P3 state.
#[derive(Default)]
pub(super) struct Ov {
    /// Armed for the dispatch being executed (`Cp::ov_pre`): 1 a compute CP's, 2 the graphics
    /// CP's (census only); 0 not.
    arm: u8,
    /// The writer a trigger met (`ov_take`), and whether its command stopped for a stretch.
    req: Option<u64>,
    stopped: bool,
    /// Held for a stretch (`ov_begin` .. `ov_end`).
    held: bool,
    /// Triggers left to wait as before after a drop, and the back-off the next drop sets.
    skip: u32,
    backoff: u32,
    /// The highest writer speculated on in the stretch.
    writer: u64,
    /// Mode 3: `held_reads` hashed so far, and (range, hash after its packet).
    checked: usize,
    check: Vec<(u64, u64, u64)>,
}

// Counters (`OV`).
const T_TRIG_C: usize = 0;
const T_TRIG_G: usize = 1;
const T_PKT_NS_C: usize = 2;
const T_PKT_NS_G: usize = 3;
const T_WIN_C: usize = 4;
const T_WIN_CMDS_C: usize = 5;
const T_WIN_NS_C: usize = 6;
const T_WIN_G: usize = 7;
const T_WIN_CMDS_G: usize = 8;
const T_WIN_NS_G: usize = 9;
const S_BEGUN: usize = 10;
const S_COMMIT: usize = 11;
const S_DROP: usize = 12;
const S_CMDS: usize = 13;
const S_NS: usize = 14;
const S_WAITS: usize = 15;
const S_WAIT_NS: usize = 16;
const S_SPEC: usize = 17;
const S_SPEC_RANGES: usize = 18;
const S_SPEC_REFUSED: usize = 19;
const S_PROBE: usize = 20;
const S_REEXEC: usize = 21;
const S_CHECKED: usize = 22;
const S_CHECK_DIFF: usize = 23;
const S_CMDS_DROPPED: usize = 24;
const OV_N: usize = 25;
/// [compute triggers, graphics triggers (census), ns of their dispatch packets (compute,
/// graphics), census windows closed, their commands and ns (compute, then graphics), stretches
/// begun, committed, dropped, commands of committed stretches, ns from begin to settle, settles
/// that waited for writers, their ns, stages speculated, their ranges, speculations refused, join
/// probes refused instead of waiting, stopped commands run again unheld (mode switched), check:
/// reads compared, of them differing; commands of dropped stretches].
static OV: [AtomicU64; OV_N] = [const { AtomicU64::new(0) }; OV_N];
/// Triggers not taken, by reason (`OV_REFUSED`).
const OV_REFUSED: [&str; 5] = ["a stage prepared again", "self-checks, capture or device lost", "a home or unreadable memory written", "back-off after drops", "held, past or deferred executor"];
static OV_REF: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
static OV_STOPS: Mutex<Vec<(&'static str, u64)>> = Mutex::new(Vec::new());
static OV_DROPS: Mutex<Vec<(&'static str, u64)>> = Mutex::new(Vec::new());
static OV_CHECK_LOGGED: AtomicU64 = AtomicU64::new(0);

fn add(i: usize, v: u64) {
    OV[i].fetch_add(v, Ordering::Relaxed);
}

fn bump(l: &Mutex<Vec<(&'static str, u64)>>, why: &'static str) {
    let mut g = l.lock();
    match g.iter_mut().find(|x| x.0 == why) {
        Some(x) => x.1 += 1,
        None => g.push((why, 1)),
    }
}

// ---- The stretches' write journals --------------------------------------------------------

/// Open stretches' journals: (id, what batches submitted since its begin write).
static J: Mutex<Vec<(u64, Ranges)>> = Mutex::new(Vec::new());
/// Journals open (a batch's submission looks at this alone while none is).
static J_OPEN: AtomicU64 = AtomicU64::new(0);
static J_ID: AtomicU64 = AtomicU64::new(1);

/// A stretch begins: its journal (`journal_end` takes it).
pub(in crate::gpu) fn journal_begin() -> u64 {
    let id = J_ID.fetch_add(1, Ordering::Relaxed);
    let mut g = J.lock();
    g.push((id, Ranges::new()));
    J_OPEN.store(g.len() as u64, Ordering::SeqCst);
    id
}

/// A stretch settles: what was written since its `journal_begin`.
pub(in crate::gpu) fn journal_end(id: u64) -> Ranges {
    let mut g = J.lock();
    let r = g.iter().position(|e| e.0 == id).map(|i| g.swap_remove(i).1).unwrap_or_default();
    J_OPEN.store(g.len() as u64, Ordering::SeqCst);
    r
}

/// A batch submitted writes `w` (`exec::journal_note`).
pub(super) fn journal(w: &Ranges) {
    if J_OPEN.load(Ordering::SeqCst) == 0 || w.is_empty() {
        return;
    }
    for e in J.lock().iter_mut() {
        e.1.extend(w);
    }
}

/// A CP write `w` noted (`exec::journal_note_one`).
pub(super) fn journal_one(w: (u64, u64)) {
    if J_OPEN.load(Ordering::SeqCst) == 0 || w.1 == 0 {
        return;
    }
    for e in J.lock().iter_mut() {
        e.1.insert(w.0, w.1);
    }
}

// ---- Census and settle counts (called by `cp.rs`) ------------------------------------------

/// Census: a trigger of kind `kind` (1 compute, 2 graphics) whose dispatch packet took `ns`.
pub(in crate::gpu) fn census_trigger(kind: u8, ns: u64) {
    add(if kind == 1 { T_PKT_NS_C } else { T_PKT_NS_G }, ns);
}

/// Census: the would-be stretch after a trigger ended before a packet it would stop at.
pub(in crate::gpu) fn census_window(kind: u8, cmds: u64, d: std::time::Duration) {
    let (n, c, t) = if kind == 1 { (T_WIN_C, T_WIN_CMDS_C, T_WIN_NS_C) } else { (T_WIN_G, T_WIN_CMDS_G, T_WIN_NS_G) };
    add(n, 1);
    add(c, cmds);
    add(t, d.as_nanos() as u64);
}

/// A command stopped for a stretch runs again unheld (the switch went below 2 meanwhile).
pub(in crate::gpu) fn note_reexec() {
    add(S_REEXEC, 1);
}

/// A stretch began.
pub(in crate::gpu) fn note_begin() {
    add(S_BEGUN, 1);
}

/// A stretch settled: its stop, whether (why) it was dropped, its commands and age.
pub(in crate::gpu) fn note_settle(stop: &'static str, dropped: Option<&'static str>, commands: u64, d: std::time::Duration) {
    bump(&OV_STOPS, stop);
    add(S_NS, d.as_nanos() as u64);
    match dropped {
        Some(why) => {
            add(S_DROP, 1);
            add(S_CMDS_DROPPED, commands);
            bump(&OV_DROPS, why);
        }
        None => {
            add(S_COMMIT, 1);
            add(S_CMDS, commands);
        }
    }
}

impl Exec {
    /// `Cp::ov_pre`: the dispatch about to execute may begin a stretch (`kind` 1, a compute
    /// CP's) or is counted (2, the graphics CP's census).
    pub(in crate::gpu) fn ov_arm(&mut self, kind: u8) {
        self.ov.arm = kind;
        self.ov.req = None;
        self.ov.stopped = false;
    }

    /// The hook in `sync_for_reads`: the reads of a stage being synced meet `s`, another queue's
    /// unfinished batch, which nothing else takes (GPU copies of `gpu_stage_words` or
    /// `foreign_gpu_wait` refused or off), and the CP would wait on the CPU. True: no wait here.
    /// Held for a stretch: the stage goes on with the words as read (`sw_speculate`). Armed: the
    /// command stops (`waited` set, so the caller drops its preparation and returns STOPPED)
    /// and asks for a stretch (`ov_request`); census mode counts and waits.
    pub(super) fn ov_take(&mut self, reads: &[(u64, u64)], s: u64, waited: &mut Option<std::time::Instant>) -> bool {
        if (self.ov.arm == 0 && !self.ov.held) || self.sync_why != SYNC_CS_READS {
            return false;
        }
        let mode = crate::gpu::tune::overlap();
        if mode == 0 {
            return false;
        }
        // (The stopped command's other syncs: it records nothing.)
        if self.ov.stopped {
            waited.get_or_insert_with(std::time::Instant::now);
            return true;
        }
        // (A join's probe: refused instead of waiting; the full path meets the read again.)
        if self.sw_probe {
            if mode >= 2 && (self.ov.held || self.ov.arm == 1) {
                add(S_PROBE, 1);
                waited.get_or_insert_with(std::time::Instant::now);
                return true;
            }
            return false;
        }
        if self.ov.held {
            if mode < 2 || waited.is_some() || self.sw_prep == 0 {
                add(S_SPEC_REFUSED, 1);
                return false;
            }
            let before = self.sw_spec.len();
            return match self.sw_speculate(reads) {
                Ok(()) => {
                    add(S_SPEC, 1);
                    add(S_SPEC_RANGES, (self.sw_spec.len() - before) as u64);
                    self.ov.writer = self.sw_spec.iter().map(|e| e.0).max().unwrap_or(0).max(self.ov.writer);
                    true
                }
                Err(()) => {
                    add(S_SPEC_REFUSED, 1);
                    false
                }
            };
        }
        let refuse = |k: usize| {
            OV_REF[k].fetch_add(1, Ordering::Relaxed);
            false
        };
        if waited.is_some() || self.sw_prep == 0 {
            return refuse(0);
        }
        if verify::enabled() || crate::gpu::capture::capturing() || DEVICE_LOST.load(Ordering::Relaxed) {
            return refuse(1);
        }
        if self.held || self.past || self.past_grow || self.deferred || self.par_worker {
            return refuse(4);
        }
        // (Held, such a range could not be speculated on: the stretch would wait at once.)
        let done = done_seq();
        if reads.iter().any(|&(a, n)| INFLIGHT.latest(&[(a, n)]).is_some_and(|w| w > done) && (n == 0 || crate::gpu::homes::overlaps(a, n) || !crate::gpu::cp::guest_readable(a, n))) {
            return refuse(2);
        }
        if self.ov.skip > 0 {
            self.ov.skip -= 1;
            return refuse(3);
        }
        let kind = self.ov.arm;
        add(if kind == 1 { T_TRIG_C } else { T_TRIG_G }, 1);
        self.ov.req = Some(s);
        if mode == 1 || kind != 1 {
            // Census: waits as before; the words prepared again are compared (`SW_WORDS_SAME`).
            self.sw_words_wait = true;
            return false;
        }
        self.ov.stopped = true;
        self.stop("overlap");
        waited.get_or_insert_with(std::time::Instant::now);
        true
    }

    /// After the armed dispatch (`Cp::ov_started`): the writer its trigger met (None: none),
    /// whether it stopped for a stretch (its stop is cleared: the CP runs it again), and the
    /// kind it was armed as. Disarms.
    pub(in crate::gpu) fn ov_request(&mut self) -> (Option<u64>, bool, u8) {
        let kind = std::mem::take(&mut self.ov.arm);
        let req = self.ov.req.take();
        let stopped = std::mem::take(&mut self.ov.stopped);
        if stopped {
            self.stopped = false;
            self.stop_why = "";
        }
        (req, stopped, kind)
    }

    /// A stretch begins (`Cp::ov_started`): held as past a label wait (`past_begin_growing`:
    /// its batches closed and kept, its CPU reads noted, slots added as they fill). `writer`: the
    /// batch its trigger met (`ov_request`): the stretch is not due before it completed (with 0
    /// here it settled at once, before the dispatch ran again, and the dispatch triggered again:
    /// a spin until the writer completed).
    pub(in crate::gpu) fn ov_begin(&mut self, writer: u64) {
        self.past_begin_growing();
        self.ov.held = true;
        self.ov.writer = writer;
        self.ov.checked = 0;
        self.ov.check.clear();
        note_begin();
    }

    /// Whether every writer the stretch speculated on completed (one atomic load; the ranges
    /// themselves too, for any `gpu_stage_words` 4 speculated on without `ov_take`).
    pub(in crate::gpu) fn ov_writers_done(&self) -> bool {
        let done = done_seq();
        self.ov.writer <= done && self.sw_spec.iter().all(|e| e.0 <= done)
    }

    /// Whether another queue waits for a label the stretch holds (the stretch settles; its
    /// labels go to the GPU with it). Unlike `submit_requested`, not after `label_latency`.
    pub(in crate::gpu) fn ov_label_wanted(&self) -> bool {
        (!self.pending_promises.is_empty() || !self.held_promises.is_empty()) && self.submit_request.load(Ordering::Relaxed)
    }

    /// Mode 3: the CPU reads noted since the last call hashed as they are now (just after the
    /// packets that read them); ranges speculated on are left to their own check.
    pub(in crate::gpu) fn ov_check_note(&mut self) {
        while self.ov.checked < self.held_reads.len() && self.ov.check.len() < OV_CHECK_MAX {
            let (a, n) = self.held_reads[self.ov.checked];
            self.ov.checked += 1;
            // (Unbounded binding reads are noted with n = u64::MAX: guarded before any `a + n`.)
            if n == 0 || n > OV_CHECK_BYTES || !crate::gpu::cp::guest_readable(a, n) {
                continue;
            }
            let spec = self.sw_spec.iter().any(|e| e.1 < a.saturating_add(n) && a < e.1.saturating_add(e.2));
            if spec {
                continue;
            }
            self.ov.check.push((a, n, f7_hash(a, n)));
        }
    }

    /// The stretch settles (`Cp::ov_settle`; `writes`: its journal): why it is dropped, None to
    /// commit. Writers still running are waited for here (the wait the trigger left).
    pub(in crate::gpu) fn ov_check(&mut self, writes: &Ranges) -> Option<&'static str> {
        let mode = crate::gpu::tune::overlap();
        if mode == 3 {
            self.ov_check_note();
        }
        if crate::gpu::shutting_down() || DEVICE_LOST.load(Ordering::Relaxed) {
            self.sw_spec.clear();
            return Some("shutdown");
        }
        let pending = !self.ov_writers_done();
        let t = std::time::Instant::now();
        // (Waits for the writers, then compares; forgets the ranges.)
        let changed = self.sw_spec_changed();
        if pending {
            add(S_WAITS, 1);
            add(S_WAIT_NS, t.elapsed().as_nanos() as u64);
        }
        if changed {
            return Some("words read on speculation changed");
        }
        if writes.overlaps_any(&self.held_reads) {
            return Some("read what other queues wrote");
        }
        if !self.held_keys().is_empty() && crate::gpu::images::any_pending() && {
            let keys: Vec<crate::gpu::images::ImageKey> = self.held_keys().iter().copied().collect();
            crate::gpu::images::with(|im| im.clears_pending(&keys) || im.overwrites_pending(&keys))
        } {
            return Some("images with pending clears or reloads");
        }
        if mode == 3 && !self.ov.check.is_empty() {
            let mut diff = None;
            for &(a, n, h) in &self.ov.check {
                add(S_CHECKED, 1);
                if crate::gpu::cp::guest_readable(a, n) && f7_hash(a, n) != h {
                    add(S_CHECK_DIFF, 1);
                    diff = Some((a, n));
                    break;
                }
            }
            if let Some((a, n)) = diff {
                if OV_CHECK_LOGGED.fetch_add(1, Ordering::Relaxed) < 16 {
                    crate::info!("gpu[{}]: overlap check: a CPU read of a stretch past a foreign wait, {a:#x}+{n:#x}, changed by its settle with no batch submitted meanwhile writing it (dropped)", self.name);
                }
                return Some("check: a CPU read changed");
            }
        }
        None
    }

    /// The stretch settled (after `past_commit` or `past_drop`): no longer held; a drop sets the
    /// back-off (the next triggers wait as before), a commit clears it.
    pub(in crate::gpu) fn ov_end(&mut self, dropped: bool) {
        self.ov.held = false;
        self.ov.writer = 0;
        self.ov.checked = 0;
        self.ov.check.clear();
        if dropped {
            self.ov.backoff = (self.ov.backoff.saturating_mul(2)).clamp(OV_BACKOFF_MIN, OV_BACKOFF_MAX);
            self.ov.skip = self.ov.backoff;
        } else {
            self.ov.backoff = 0;
        }
    }

    /// The stretch committed with nothing recorded (it stopped at its own dispatch, e.g. a held
    /// executor refuses storage images) while its writer still runs: the next trigger (that same
    /// dispatch, run again unheld) waits as before instead of beginning the same empty stretch
    /// again (a spin until the writer completed).
    pub(in crate::gpu) fn ov_hold_off(&mut self) {
        self.ov.skip = self.ov.skip.max(1);
    }
}

/// The status line ("" while the switch is 0 and nothing was counted).
pub(super) fn status_line() -> String {
    let mode = crate::gpu::tune::overlap();
    let f: Vec<u64> = OV.iter().map(|c| c.load(Ordering::Relaxed)).collect();
    if mode == 0 && f.iter().all(|&x| x == 0) {
        return String::new();
    }
    let ms = |ns: u64| ns as f64 / 1e6;
    let list = |l: &Mutex<Vec<(&'static str, u64)>>| -> String {
        let g = l.lock();
        if g.is_empty() {
            return "none".into();
        }
        g.iter().map(|(w, n)| format!("{w} {n}")).collect::<Vec<_>>().join(", ")
    };
    let refused: Vec<String> = OV_REFUSED
        .iter()
        .zip(OV_REF.iter())
        .filter_map(|(w, c)| {
            let n = c.load(Ordering::Relaxed);
            (n != 0).then(|| format!("{w} {n}"))
        })
        .collect();
    // (`SW_WORDS_SAME` by `SW_KINDS`: 0 gfx main, 5 compute main.)
    let same = |k: usize| {
        let (a, b) = (SW_WORDS_SAME[k][0].load(Ordering::Relaxed), SW_WORDS_SAME[k][1].load(Ordering::Relaxed));
        format!("{a} of {}", a + b)
    };
    format!(
        "    `overlap` (P3, mode {mode}): triggers: compute {} ({:.1} ms in their dispatch packets), gfx {} ({:.1} ms; census only); refused: {}; census: would-be stretches compute {} ({} commands, {:.1} ms to their stop), gfx {} ({} commands, {:.1} ms); words the same after the wait: compute main {}, gfx main {}; stretches begun {}, committed {} ({} commands), dropped {} ({} commands: {}), {:.1} ms held in all; stops: {}; settles that waited for writers {} ({:.1} ms); stages speculated {} ({} ranges), refused {}; join probes refused instead of waiting {}; stopped commands run again unheld {}; check: {} reads compared, {} differing\n",
        f[T_TRIG_C],
        ms(f[T_PKT_NS_C]),
        f[T_TRIG_G],
        ms(f[T_PKT_NS_G]),
        if refused.is_empty() { "none".to_string() } else { refused.join(", ") },
        f[T_WIN_C],
        f[T_WIN_CMDS_C],
        ms(f[T_WIN_NS_C]),
        f[T_WIN_G],
        f[T_WIN_CMDS_G],
        ms(f[T_WIN_NS_G]),
        same(5),
        same(0),
        f[S_BEGUN],
        f[S_COMMIT],
        f[S_CMDS],
        f[S_DROP],
        f[S_CMDS_DROPPED],
        list(&OV_DROPS),
        ms(f[S_NS]),
        list(&OV_STOPS),
        f[S_WAITS],
        ms(f[S_WAIT_NS]),
        f[S_SPEC],
        f[S_SPEC_RANGES],
        f[S_SPEC_REFUSED],
        f[S_PROBE],
        f[S_REEXEC],
        f[S_CHECKED],
        f[S_CHECK_DIFF],
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two open stretches each see the writes submitted while they are open, and only those.
    #[test]
    fn journals_are_per_stretch() {
        let before = Ranges::new();
        journal(&before);
        let a = journal_begin();
        journal_one((0x1000, 0x10));
        let b = journal_begin();
        let mut w = Ranges::new();
        w.insert(0x2000, 0x100);
        journal(&w);
        let ja = journal_end(a);
        journal_one((0x3000, 4));
        let jb = journal_end(b);
        assert!(ja.overlaps(0x1000, 1) && ja.overlaps(0x2000, 1) && !ja.overlaps(0x3000, 4));
        assert!(!jb.overlaps(0x1000, 0x10) && jb.overlaps(0x20F0, 4) && jb.overlaps(0x3000, 4));
        // (Ended twice: empty.)
        assert!(journal_end(a).is_empty());
    }
}
