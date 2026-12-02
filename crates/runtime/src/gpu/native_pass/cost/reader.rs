use std::cell::Cell;
use std::fmt::Write;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::*};

use super::{DIVERSION_EPOCH, frequency_hz, now};
use crate::gpu::flightrec::MeasurementSlot;
use crate::gpu::native_pass::readers::{self, Loss, MAX_SITES};

// The trampoline uses these word offsets directly.
// Completed hits, TSC ticks, maximum TSC ticks, started hits.
static DIVERSION: [[AtomicU64; 4]; MAX_SITES] = [const { [const { AtomicU64::new(0) }; 4] }; MAX_SITES];
// Completed handlers, QPC ticks, reads, read bytes, scored counter QPC ticks.
static HANDLER: [[AtomicU64; 5]; MAX_SITES] = [const { [const { AtomicU64::new(0) }; 5] }; MAX_SITES];
const SITE_WORDS: usize = 8;
const PHASE_WORDS: usize = 4;
const PHASE_BASE: usize = MAX_SITES * SITE_WORDS;
const LOSS_BASE: usize = PHASE_BASE + Phase::ALL.len() * PHASE_WORDS;
const WORDS: usize = LOSS_BASE + Loss::ALL.len();
static CUTS: OnceLock<Box<[MeasurementSlot<WORDS>]>> = OnceLock::new();
static CUT_EPOCH: AtomicU64 = AtomicU64::new(0);
static LOSSES: [AtomicU64; Loss::ALL.len()] = [const { AtomicU64::new(0) }; Loss::ALL.len()];
static LOSS_SITES: [AtomicU64; Loss::ALL.len()] = [const { AtomicU64::new(0) }; Loss::ALL.len()];

#[derive(Clone, Copy)]
#[repr(usize)]
pub(in crate::gpu::native_pass) enum Phase {
    EntrySnapshot,
    MemberVersion,
    Projection,
    Submission,
}

impl Phase {
    const ALL: [Self; 4] = [Self::EntrySnapshot, Self::MemberVersion, Self::Projection, Self::Submission];
    fn name(self) -> &'static str {
        match self {
            Self::EntrySnapshot => "reader_entry_snapshot",
            Self::MemberVersion => "reader_member_version",
            Self::Projection => "reader_projection",
            Self::Submission => "reader_submission",
        }
    }
}

// Started, completed, summed QPC ticks, maximum QPC ticks.
static PHASES: [[AtomicU64; PHASE_WORDS]; Phase::ALL.len()] = [
    const { [const { AtomicU64::new(0) }; PHASE_WORDS] }; Phase::ALL.len()
];

pub(in crate::gpu::native_pass) fn diversion_addresses(site: usize) -> (u64, u64) {
    (DIVERSION_EPOCH.as_ptr() as u64, DIVERSION[site][0].as_ptr() as u64)
}

pub(in crate::gpu::native_pass) fn prepare(epoch: u64, slots: usize) {
    CUTS.get_or_init(|| (0..slots).map(|_| MeasurementSlot::new()).collect());
    for site in &DIVERSION {
        site[2].store(0, Relaxed);
    }
    for phase in &PHASES {
        phase[3].store(0, Relaxed);
    }
    for (loss, site) in LOSSES.iter().zip(&LOSS_SITES) {
        loss.store(epoch << 32, Relaxed);
        site.store(0, Relaxed);
    }
    CUT_EPOCH.store(epoch, Release);
}

pub(in crate::gpu::native_pass) fn stop() {
    CUT_EPOCH.store(0, Release);
}

pub(in crate::gpu::native_pass) fn capture_cut(epoch: u64, sequence: u64) {
    if CUT_EPOCH.load(Relaxed) != epoch {
        return;
    }
    let Some(cuts) = CUTS.get() else { return };
    let mut fields = [0; WORDS];
    if let Some(registry) = readers::registry() {
        for (site, _, _, _) in registry.sites() {
            let start = site * SITE_WORDS;
            let diversion = &DIVERSION[site];
            let handler = &HANDLER[site];
            fields[start..start + SITE_WORDS].copy_from_slice(&[
                diversion[3].load(Relaxed), diversion[0].load(Relaxed), diversion[1].load(Relaxed),
                handler[0].load(Relaxed), handler[1].load(Relaxed), handler[2].load(Relaxed),
                handler[3].load(Relaxed), handler[4].load(Relaxed),
            ]);
        }
    }
    for (i, phase) in PHASES.iter().enumerate() {
        let start = PHASE_BASE + i * PHASE_WORDS;
        for (target, value) in fields[start..start + PHASE_WORDS].iter_mut().zip(phase) {
            *target = value.load(Relaxed);
        }
    }
    for (target, value) in fields[LOSS_BASE..].iter_mut().zip(&LOSSES) {
        let word = value.load(Relaxed);
        *target = if word >> 32 == epoch { u64::from(word as u32) } else { 0 };
    }
    cuts[sequence as usize % cuts.len()].write(sequence, fields);
}

pub(in crate::gpu::native_pass) fn note_loss(epoch: u64, why: Loss, site: u64) {
    let i = why as usize;
    if let Ok(prior) = LOSSES[i].fetch_update(Relaxed, Relaxed, |word| {
        (word >> 32 == epoch && word as u32 != u32::MAX).then(|| word + 1)
    }) && prior as u32 == 0 {
        LOSS_SITES[i].store(site, Relaxed);
    }
}

fn active_epoch() -> Option<u64> {
    let epoch = DIVERSION_EPOCH.load(Relaxed);
    (epoch != 0 && epoch == CUT_EPOCH.load(Relaxed)).then_some(epoch)
}

pub(in crate::gpu::native_pass) struct PhaseTimer {
    epoch: u64,
    phase: Phase,
    start: u64,
}

impl PhaseTimer {
    pub(in crate::gpu::native_pass) fn start(phase: Phase, epoch: u64) -> Option<Self> {
        if active_epoch() != Some(epoch) {
            return None;
        }
        PHASES[phase as usize][0].fetch_add(1, Relaxed);
        Some(Self { epoch, phase, start: now() })
    }
}

impl Drop for PhaseTimer {
    fn drop(&mut self) {
        let ticks = now().saturating_sub(self.start);
        if DIVERSION_EPOCH.load(Relaxed) != self.epoch {
            return;
        }
        let totals = &PHASES[self.phase as usize];
        totals[2].fetch_add(ticks, Relaxed);
        totals[3].fetch_max(ticks, Relaxed);
        totals[1].fetch_add(1, Relaxed);
    }
}

#[derive(Clone, Copy, Default)]
struct Reads {
    reads: u64,
    bytes: u64,
}

thread_local! {
    static READS: Cell<Option<Reads>> = const { Cell::new(None) };
}

pub(in crate::gpu::native_pass) fn note_read(bytes: usize) {
    READS.with(|slot| {
        if let Some(mut count) = slot.get() {
            count.reads += 1;
            count.bytes += bytes as u64;
            slot.set(Some(count));
        }
    });
}

pub(in crate::gpu::native_pass) fn timed_site(epoch: u64) -> bool {
    active_epoch() == Some(epoch)
}

pub(in crate::gpu::native_pass) struct HandlerTimer {
    epoch: u64,
    site: usize,
    counter_ticks: u64,
    start: u64,
    previous: Option<Reads>,
}

impl HandlerTimer {
    pub(in crate::gpu::native_pass) fn start(epoch: u64, site: usize, counter_ticks: u64) -> Self {
        let previous = READS.with(|slot| slot.replace(Some(Reads::default())));
        Self { epoch, site, counter_ticks, start: now(), previous }
    }
}

impl Drop for HandlerTimer {
    fn drop(&mut self) {
        let ticks = now().saturating_sub(self.start);
        let count = READS.with(|slot| slot.replace(self.previous)).unwrap_or_default();
        if DIVERSION_EPOCH.load(Relaxed) != self.epoch {
            return;
        }
        let totals = &HANDLER[self.site];
        for (cell, value) in totals[1..].iter().zip([ticks, count.reads, count.bytes, self.counter_ticks]) {
            cell.fetch_add(value, Relaxed);
        }
        totals[0].fetch_add(1, Relaxed);
    }
}

pub(in crate::gpu::native_pass) struct Window {
    pub(in crate::gpu::native_pass) edges: Option<(u64, u64)>,
    pub(in crate::gpu::native_pass) complete: bool,
    pub(in crate::gpu::native_pass) eligible: u64,
    pub(in crate::gpu::native_pass) sampled: u64,
    pub(in crate::gpu::native_pass) disables: &'static [u64],
    pub(in crate::gpu::native_pass) tsc_pair_ticks: f64,
    pub(in crate::gpu::native_pass) native_gaps: bool,
}

pub(in crate::gpu::native_pass) fn tsc_pair_ticks() -> f64 {
    use std::arch::x86_64::{_mm_lfence, _rdtsc};
    let mut ticks = u64::MAX;
    for _ in 0..64 {
        let interval = unsafe {
            _mm_lfence();
            let first = _rdtsc();
            _mm_lfence();
            _mm_lfence();
            let last = _rdtsc();
            _mm_lfence();
            last.saturating_sub(first)
        };
        ticks = ticks.min(interval);
    }
    ticks as f64
}

fn sample_cost(
    always_ms: f64, sampled_ms: f64, eligible: u64, sampled: u64, flips: usize,
) -> Option<(f64, &'static str)> {
    if flips == 0 || sampled == 0 || sampled > eligible {
        return None;
    }
    let status = if eligible == sampled { "measured" } else { "projected" };
    let total = always_ms + sampled_ms * eligible as f64 / sampled as f64;
    Some((total / flips as f64, status))
}

pub(super) struct CostResult {
    pub(super) full_ms: Option<f64>,
    pub(super) member_ticks: u64,
}

pub(super) fn render(
    out: &mut String, label: &str, window: &Window, flips: usize, pair_ticks: f64,
    predict_ticks: Option<u64>,
) -> CostResult {
    let cuts = window.edges.and_then(|(first, last)| {
        let cuts = CUTS.get()?;
        cuts[first as usize % cuts.len()].read(first).zip(cuts[last as usize % cuts.len()].read(last))
    });
    let delta = |i: usize| cuts.as_ref().and_then(|(a, b)| b[i].checked_sub(a[i]));
    let valid = window.complete && flips != 0 && cuts.is_some();
    let hz = frequency_hz();
    let tsc_hz = crate::hle::kernel::time::tsc_hz();
    let us = |ticks: u64, hz: u64| ticks as f64 * 1_000_000.0 / hz as f64;
    let mut phase_ticks = [None; Phase::ALL.len()];
    for phase in Phase::ALL {
        let i = phase as usize;
        let base = PHASE_BASE + i * PHASE_WORDS;
        let measured = valid && hz != 0 && delta(base).is_some() && delta(base) == delta(base + 1);
        phase_ticks[i] = measured.then(|| delta(base + 2)).flatten();
        let name = phase.name();
        if let Some(ticks) = phase_ticks[i] {
            let hits = delta(base + 1).unwrap();
            let max = cuts.as_ref().unwrap().1[base + 3];
            let per_flip = us(ticks, hz) / flips as f64;
            let _ = writeln!(out, "NPASS COST label={label} group={name} hits={hits} ticks={ticks} max_ticks={max} per_flip_us={per_flip:.3} pair_ticks_per_hit={pair_ticks:.3} cut=1 clock=qpc hz={hz} status=measured");
        } else {
            unavailable(out, label, name, "unavailable", "incomplete_cut");
        }
    }
    let mut setters_ms = Some(0.0);
    if let Some(registry) = readers::registry() {
        for refused in &registry.refused {
            if refused.optional {
                let status = if window.disables.contains(&refused.rva) { "disabled" } else { "unavailable" };
                let reason = if status == "disabled" { "default_off" } else { "site_refused" };
                unavailable(out, label, &format!("reader_{:x}", refused.rva), status, reason);
                if status == "disabled" {
                    let _ = writeln!(out, "NPASS READER_INSTALL label={label} group={} rva={:#x} status=disabled reason=default_off", refused.group, refused.rva);
                    continue;
                }
            }
            let _ = writeln!(out, "NPASS READER_INSTALL label={label} group={} rva={:#x} status=refused reason={:?}",
                refused.group, refused.rva, refused.reason);
        }
        match &registry.instance {
            Ok(()) => { let _ = writeln!(out, "NPASS READER_INSTALL label={label} group=legacy_instance rva=0xa84e1f status=installed reason=none"); }
            Err((rva, reason)) => { let _ = writeln!(out, "NPASS READER_INSTALL label={label} group=legacy_instance rva={rva:#x} status=refused reason={reason:?}"); }
        }
        if registry.refused.iter().any(|site| !site.optional || !window.disables.contains(&site.rva)) {
            setters_ms = None;
        }
        for (site, rva, has_reader, optional) in registry.sites() {
            let name = format!("reader_{rva:x}");
            if !has_reader || window.disables.contains(&rva) {
                let reason = if optional { "default_off" } else { "capture_disabled" };
                if let Some(group) = registry.optional_owner(rva) {
                    let _ = writeln!(out, "NPASS READER_INSTALL label={label} group={group} rva={rva:#x} status=disabled reason=default_off");
                }
                unavailable(out, label, &name, "disabled", reason);
                if has_reader && !optional {
                    setters_ms = None;
                }
                continue;
            }
            let base = site * SITE_WORDS;
            let hit_counts = delta(base).zip(delta(base + 1)).zip(delta(base + 3));
            let Some(((started, hits), handled)) = hit_counts.filter(|_| valid && tsc_hz != 0 && hz != 0) else {
                unavailable(out, label, &name, "unavailable", "incomplete_cut");
                setters_ms = None;
                continue;
            };
            if started != hits || hits != handled {
                unavailable(out, label, &name, "unavailable", "cross_cut_hit");
                setters_ms = None;
                continue;
            }
            let ticks = delta(base + 2).unwrap();
            let handler_ticks = delta(base + 4).unwrap();
            let reads = delta(base + 5).unwrap();
            let read_bytes = delta(base + 6).unwrap();
            let counter_ticks = delta(base + 7).unwrap();
            let max = DIVERSION[site][2].load(Relaxed);
            let per_flip = us(ticks, tsc_hz) / flips as f64;
            let hits_per_flip = hits as f64 / flips as f64;
            let tsc_pair = window.tsc_pair_ticks;
            let _ = writeln!(out, "NPASS COST label={label} group={name} hits={hits} ticks={ticks} max_ticks={max} per_flip_us={per_flip:.3} pair_ticks_per_hit={tsc_pair:.3} cut=1 hits_per_flip={hits_per_flip:.3} clock=tsc hz={tsc_hz} coverage=vector_save_to_restore status=measured handler_ticks={handler_ticks} handler_hz={hz} counter_ticks={counter_ticks} reads={reads} read_bytes={read_bytes}");
            if let Some(total) = &mut setters_ms {
                let net_us = us(ticks, tsc_hz) - us(counter_ticks, hz);
                if net_us >= 0.0 {
                    *total += net_us / 1000.0;
                } else {
                    setters_ms = None;
                }
            }
        }
    } else {
        setters_ms = None;
    }
    let mut drops = false;
    for why in Loss::ALL {
        let i = why as usize;
        let count = cuts.as_ref().map_or(0, |(_, last)| last[LOSS_BASE + i]);
        if count != 0 {
            drops = true;
            let rva = LOSS_SITES[i].load(Relaxed);
            let _ = writeln!(out, "NPASS READER_LOSS label={label} reason={} count={count} first_rva={rva:#x}", why.name());
        }
    }
    let entry = phase_ticks[Phase::EntrySnapshot as usize];
    let member = phase_ticks[Phase::MemberVersion as usize];
    let nested = phase_ticks[Phase::Projection as usize].zip(phase_ticks[Phase::Submission as usize])
        .and_then(|(a, b)| a.checked_add(b));
    let full = (|| {
        if !valid { return Err("incomplete_window"); }
        if !readers::all_groups_registered() { return Err("reader_groups_unregistered"); }
        if drops { return Err("reader_observation_lost"); }
        if window.native_gaps { return Err("reader_values_unresolved"); }
        let setters = setters_ms.ok_or("reader_site_unavailable")?;
        if delta(PHASE_BASE + 1) != Some(window.eligible) {
            return Err("entry_denominator_mismatch");
        }
        let (entry, member) = entry.zip(member).ok_or("phase_unavailable")?;
        let predict = predict_ticks.ok_or("prediction_cut_unavailable")?;
        if nested.is_none_or(|nested| nested > predict) {
            return Err("nested_prediction_cut_unavailable");
        }
        let always_ms = setters + us(entry, hz) / 1000.0;
        let sampled_ms = (us(member, hz) + us(predict, hz)) / 1000.0;
        sample_cost(always_ms, sampled_ms, window.eligible, window.sampled, flips).ok_or("zero_denominator")
    })();
    let (display, status, reason) = match full {
        Ok((ms, status)) => (format!("{ms:.6}"), status, if ms < 1.0 { "none" } else { "budget_exceeded" }),
        Err(reason) => ("unavailable".into(), "unavailable", reason),
    };
    let _ = writeln!(out, "NPASS COST label={label} group=reader_total predict_full_ms={display} predict_full_status={status} reason={reason}");
    CostResult {
        full_ms: full.ok().map(|(ms, _)| ms),
        member_ticks: member.unwrap_or_default(),
    }
}

fn unavailable(out: &mut String, label: &str, name: &str, status: &str, reason: &str) {
    let _ = writeln!(out, "NPASS COST label={label} group={name} hits=unavailable ticks=unavailable max_ticks=unavailable per_flip_us=unavailable pair_ticks_per_hit=unavailable cut=0 status={status} reason={reason}");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_sampled_cost_is_scaled() {
        assert_eq!(sample_cost(2.0, 1.0, 4, 1, 8), Some((0.75, "projected")));
        assert_eq!(sample_cost(2.0, 1.0, 4, 4, 8), Some((0.375, "measured")));
        assert_eq!(sample_cost(2.0, 0.0, 4, 0, 8), None);
    }
}
