use super::{DrawHint, Mode, StopBefore};
use crate::gpu::native_pass::witness::BatchDisposition;
use std::fmt::Write;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering::{Acquire, Relaxed, Release}};

struct Stop {
    hint: DrawHint,
    packet: u64,
    recording: u64,
    replay: bool,
    worker: bool,
    deferred: bool,
    before: StopBefore,
    why: &'static str,
}

#[derive(Default)]
pub(in crate::gpu::native_pass::packet) struct StopTrace {
    stop_claimed: AtomicBool,
    stop: OnceLock<Stop>,
    retry_claimed: AtomicBool,
    retry_recording: OnceLock<u64>,
    settlement: AtomicU8,
    stops_lost: AtomicU64,
    stale_epoch: AtomicU64,
    retry_discarded: AtomicU64,
}

impl StopTrace {
    /// A stop reached the trace and was not captured.
    pub(in crate::gpu::native_pass::packet) fn lose_stop(&self) {
        self.stops_lost.fetch_add(1, Relaxed);
    }

    /// A stop reached the trace in the wrong epoch; counted as lost too.
    pub(in crate::gpu::native_pass::packet) fn stale_stop(&self) {
        self.stale_epoch.fetch_add(1, Relaxed);
        self.lose_stop();
    }

    fn discard_retry(&self) {
        self.retry_discarded.fetch_add(1, Relaxed);
    }

    pub(in crate::gpu::native_pass::packet) fn stop(&self, hint: DrawHint, packet: u64,
        recording: u64, replay: bool, worker: bool, deferred: bool, before: StopBefore, why: &'static str)
    {
        // Each cell has exactly one writer and readers only take published values.
        if !self.stop_claimed.swap(true, Relaxed) {
            let _ = self.stop.set(Stop { hint, packet, recording, replay, worker, deferred, before, why });
        } else {
            self.lose_stop();
        }
    }

    pub(in crate::gpu::native_pass::packet) fn note_retry(&self, hint: DrawHint, packet: u64, recording: u64, has_receipt: bool) -> bool {
        let Some(stop) = self.stop.get() else {
            // A stop is being published and we cannot yet test this receipt's identity.
            if self.stop_claimed.load(Relaxed) { self.discard_retry(); }
            return false;
        };
        if (hint.epoch, hint.owner, hint.slot, hint.serial, hint.member, packet) !=
            (stop.hint.epoch, stop.hint.owner, stop.hint.slot, stop.hint.serial, stop.hint.member, stop.packet)
        {
            return false;
        }
        if !has_receipt || self.retry_claimed.swap(true, Relaxed) {
            self.discard_retry();
            return false;
        }
        let _ = self.retry_recording.set(recording);
        true
    }

    pub(super) fn settle(&self, disposition: BatchDisposition) {
        self.settlement.store(match disposition {
            BatchDisposition::Submitted => 1,
            BatchDisposition::Discarded => 2,
            BatchDisposition::Failed => 3,
        }, Release);
    }

    pub(super) fn render(&self, out: &mut String, label: &str, epoch: u64, mode: Mode) {
        let stop = self.stop.get();
        let captured = u8::from(stop.is_some());
        let stops_lost = self.stops_lost.load(Relaxed);
        let stale_epoch = self.stale_epoch.load(Relaxed);
        let retry_discarded = self.retry_discarded.load(Relaxed);
        let discarded = stops_lost + retry_discarded;
        let _ = writeln!(out, "NPASS C3_STOP_TRACE label={label} epoch={epoch} captured={captured} discarded={discarded} stops_lost={stops_lost} stale_epoch={stale_epoch} retry_discarded={retry_discarded}");
        let Some(stop) = stop else { return; };
        let Stop { hint, packet, recording, replay, worker, deferred, before, why } = *stop;
        let (transition, before) = match before {
            StopBefore::Clear => ("new", ""),
            StopBefore::Stopped(why) => ("already_set", why),
            StopBefore::NoExec => ("unavailable", ""),
        };
        let recorder = if worker { "worker" } else { "main" };
        let (retry_recording, settlement) = if let Some(recording) = self.retry_recording.get() {
            let status = match self.settlement.load(Acquire) {
                1 => "submitted",
                2 => "discarded",
                3 => "failed",
                _ => "pending",
            };
            (recording.to_string(), status)
        } else {
            ("none".to_owned(), "none")
        };
        let _ = writeln!(out, "NPASS C3_STOP label={label} epoch={epoch} slot={} serial={} member={} packet={packet:#x} recording={recording} mode={mode:?} recorder={recorder} deferred={} replay={} transition={transition} before={before:?} why={why:?} retry_recording={retry_recording} settlement={settlement}",
            hint.slot, hint.serial, hint.member, u8::from(deferred), u8::from(replay));
    }
}

#[cfg(test)]
#[test]
fn c3_stop_trace_separates_previous_flags_and_counts_discarded_evidence() {
    let trace = StopTrace::default();
    let hint = DrawHint { owner: 1, slot: 2, serial: 3, member: 4, epoch: 5, handle: 6 };
    trace.stop(hint, 7, 8, true, true, true, StopBefore::Stopped("prior"), "prior");
    trace.stop(hint, 7, 9, false, false, false, StopBefore::Clear, "second");
    assert!(!trace.note_retry(DrawHint { epoch: 6, ..hint }, 7, 10, true));
    assert!(!trace.note_retry(DrawHint { member: 1, ..hint }, 7, 10, true));
    assert!(!trace.note_retry(hint, 8, 10, true));
    assert!(!trace.note_retry(hint, 7, 10, false));
    assert!(trace.note_retry(hint, 7, 11, true));
    assert!(!trace.note_retry(hint, 7, 12, true));
    let mut report = String::new();
    trace.render(&mut report, "N", 5, Mode::Native);
    assert!(report.contains("captured=1 discarded=3 stops_lost=1 stale_epoch=0 retry_discarded=2\n"));
    assert!(report.contains("recorder=worker deferred=1 replay=1 transition=already_set before=\"prior\" why=\"prior\""));
    assert!(report.contains("retry_recording=11 settlement=pending"));
    assert_eq!(report.lines().count(), 2);
}

#[cfg(test)]
#[test]
fn c3_stop_trace_counts_stale_epoch_stops_as_lost() {
    let trace = StopTrace::default();
    trace.stale_stop();
    let mut report = String::new();
    trace.render(&mut report, "N", 5, Mode::Native);
    assert!(report.contains("captured=0 discarded=1 stops_lost=1 stale_epoch=1 retry_discarded=0\n"));
    assert_eq!(report.lines().count(), 1);
}
