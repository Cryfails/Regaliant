use std::cell::RefCell;
use std::fmt::Write;
use std::sync::{Arc, OnceLock};
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::{Acquire, Relaxed, Release}};

use super::{report, span};
use crate::gpu::core2::{rcsc, tsc};
use crate::hle::libs::agc_cmd::op;

const STRATA: usize = 2;
const BANKS: usize = 16;
const PRICE_CLASSES: [&str; rcsc::NC] = [
    "loop", "state", "other", "front", "indirect", "shader", "sync", "upload",
    "index", "target", "hazard", "pipeline", "desc", "batch", "draw", "track",
];

type Classes = [u64; rcsc::NC];

#[derive(Default)]
struct Ticks {
    raw: Classes,
    reads: Classes,
    excluded: u64,
}

impl Ticks {
    fn add(&mut self, other: &Self) {
        for i in 0..rcsc::NC {
            self.raw[i] += other.raw[i];
            self.reads[i] += other.reads[i];
        }
        self.excluded += other.excluded;
    }
}

#[derive(Default)]
struct Stratum {
    groups: AtomicU64,
    timed: AtomicU64,
    family: AtomicU64,
    family_timed: AtomicU64,
    raw: [AtomicU64; rcsc::NC],
    read_cost: [AtomicU64; rcsc::NC],
}

#[derive(Default)]
pub(super) struct Bank {
    epoch: AtomicU64,
    strata: [[Stratum; STRATA]; 2],
    excluded: AtomicU64,
    residual: AtomicU64,
    discarded: AtomicU64,
    boundary_groups: AtomicU64,
    pending: AtomicU64,
}

static STORAGE: OnceLock<[Bank; BANKS]> = OnceLock::new();
static NEXT: AtomicU64 = AtomicU64::new(0);
static ACTIVE: AtomicU64 = AtomicU64::new(0);

pub(super) fn arm(epoch: u64) -> Option<&'static Bank> {
    // Calibrate frequency before the scored flips or any worker clock use.
    crate::gpu::threadcpu::tsc_hz();
    let index = NEXT.fetch_add(1, Relaxed) as usize;
    let bank = STORAGE.get_or_init(Default::default).get(index)?;
    bank.epoch.store(epoch, Relaxed);
    ACTIVE.store(index as u64 + 1, std::sync::atomic::Ordering::Release);
    Some(bank)
}

pub(super) fn stop() {
    ACTIVE.store(0, Relaxed);
}

pub(in crate::gpu) const MAIN: usize = 0;
pub(in crate::gpu) const WORKER: usize = 1;

#[derive(Clone, Copy, PartialEq, Eq)]
struct Origin {
    invocation: u64,
    span: usize,
    issue: u64,
}

struct Packet {
    stamp: Origin,
    price: Option<Arc<Attempt>>,
    ticks: Ticks,
    last: u64,
    nested: u64,
    nested_total: u64,
    excluded: u64,
    excluded_total: u64,
    timed: bool,
}

struct State {
    bank: &'static Bank,
    recorder: usize,
    calibration: u64,
    first: bool,
    open: bool,
    scored: bool,
    sample: bool,
    packet: Option<Packet>,
    prior: Option<(Origin, u64, bool)>,
    preceding: Option<(Origin, Ticks)>,
}

thread_local! {
    static STATE: RefCell<Option<State>> = const { RefCell::new(None) };
    static CLOCK_COST: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
}

fn clock() -> u64 {
    tsc()
}

fn clock_cost() -> u64 {
    CLOCK_COST.with(|cached| cached.get().unwrap_or_else(|| {
        let mut last = clock();
        let mut least = u64::MAX;
        for _ in 0..128 {
            let next = clock();
            least = least.min(next.saturating_sub(last));
            last = next;
        }
        cached.set(Some(least));
        least
    }))
}

pub(in crate::gpu) struct Span;
impl Span {
    pub(in crate::gpu) fn begin(recorder: usize) -> Option<Self> {
        let index = ACTIVE.load(std::sync::atomic::Ordering::Acquire).checked_sub(1)?;
        let bank = STORAGE.get()?.get(index as usize)?;
        let state = State {
            bank, recorder, calibration: clock_cost(), first: true, open: false,
            scored: false, sample: false, packet: None, prior: None, preceding: None,
        };
        STATE.with(|slot| slot.replace(Some(state)));
        Some(Self)
    }
}

impl Drop for Span {
    fn drop(&mut self) {
        STATE.with(|slot| {
            if let Some(mut state) = slot.take() {
                state.end_group();
                state.flush_preceding();
            }
        });
    }
}

impl State {
    fn in_window(&self) -> bool {
        report::scored_epoch() == Some(self.bank.epoch.load(Relaxed))
    }

    fn end_group(&mut self) {
        if !self.open {
            return;
        }
        let still_scored = self.in_window();
        if self.scored && still_scored {
            let row = &self.bank.strata[self.recorder][usize::from(!self.first)];
            row.groups.fetch_add(1, Relaxed);
            if self.sample {
                row.timed.fetch_add(1, Relaxed);
            }
        } else if self.scored != still_scored {
            self.bank.boundary_groups.fetch_add(1, Relaxed);
        }
        self.first = false;
        self.open = false;
    }

    fn flush_preceding(&mut self) {
        if let Some((_, ticks)) = self.preceding.take() {
            self.bank.residual.fetch_add(ticks.raw.iter().sum(), Relaxed);
        }
    }
}

pub(in crate::gpu) fn packet_begin(at: u64, words: u64, opcode: u32, header: u32) {
    if ACTIVE.load(Relaxed) == 0 { return; }
    STATE.with(|slot| {
        let mut state = slot.borrow_mut();
        let Some(state) = state.as_mut() else { return };
        if state.packet.is_some() {
            return;
        }
        if !state.open {
            state.scored = state.in_window();
            state.sample = rcsc::sampled();
            state.open = true;
        }
        if !state.scored {
            return;
        }
        let timed = state.sample && rcsc::sampled();
        let boundary = if timed && state.recorder == WORKER && state.prior.is_some() {
            clock()
        } else { 0 };
        let stamp = span::with_pricing_origin(|current| {
            let index = current.span_index(at, words)?;
            let sealed = &current.submitted.spans[index];
            if sealed.walk.id.epoch != state.bank.epoch.load(Relaxed) || sealed.walk.issues_full
                || sealed.walk.predicted.is_none() || sealed.walk.issues.is_empty()
            {
                return None;
            }
            let issues = &sealed.walk.issues;
            let next = issues.partition_point(|issue| issue.packet < at);
            let issue = issues.get(next)?.packet;
            if issue == at {
                // This must be the indexed packet the title actually issued.
                if opcode != op::DRAW_INDEX_INDIRECT || words != 5 {
                    return None;
                }
            } else if at.checked_add(words.checked_mul(4)?)? > issue
                || !crate::gpu::cp::is_state(opcode)
                || header & 1 != 0
            {
                return None;
            }
            Some(Origin { invocation: current.number, span: index, issue })
        });
        let Some(origin) = stamp else {
            state.flush_preceding();
            state.prior = None;
            return;
        };
        let mut ticks = Ticks::default();
        if let Some((prior, end, true)) = state.prior
            && timed && state.recorder == WORKER && prior == origin
        {
            ticks.raw[rcsc::C_LOOP as usize] = boundary.saturating_sub(end);
            ticks.reads[rcsc::C_LOOP as usize] = 1;
        }
        let price = (origin.issue == at).then(|| {
            state.bank.pending.fetch_add(1, Relaxed);
            Arc::new(Attempt {
                bank: state.bank, recorder: state.recorder, later: !state.first,
                calibration: state.calibration, timed, result: AtomicU8::new(0), ticks: OnceLock::new(),

            })
        });
        state.packet = Some(Packet {
            stamp: origin, price, ticks, last: if timed { clock() } else { 0 }, nested: 0, nested_total: 0,
            excluded: 0, excluded_total: 0, timed,
        });
    });
}

pub(in crate::gpu) fn lap(class: u8) {
    if ACTIVE.load(Relaxed) == 0 { return; }
    STATE.with(|slot| {
        if let Some(packet) = slot.borrow_mut().as_mut().and_then(|s| s.packet.as_mut()) {
            packet.lap(class);
        }
    });
}

impl Packet {
    fn lap(&mut self, class: u8) {
        if !self.timed { return; }
        let at = clock();
        let gross = at.saturating_sub(self.last);
        self.ticks.raw[class as usize] += gross.saturating_sub(self.nested + self.excluded);
        self.ticks.reads[class as usize] += 1;
        self.ticks.excluded += self.excluded;
        self.last = at;
        self.nested = 0;
        self.excluded = 0;
    }
}

pub(in crate::gpu) fn packet_end(opcode: u32, command: bool) {
    if ACTIVE.load(Relaxed) == 0 { return; }
    STATE.with(|slot| {
        let mut state = slot.borrow_mut();
        let Some(state) = state.as_mut() else { return };
        if let Some(mut packet) = state.packet.take() {
            let class = if command { rcsc::C_FRONT } else if crate::gpu::cp::is_state(opcode)
                || matches!(opcode, op::SET_PREDICATION | op::CLEAR_STATE | op::CONTEXT_CONTROL)
            {
                rcsc::C_STATE
            } else {
                rcsc::C_OTHER
            };
            packet.lap(class);
            let origin = packet.stamp;
            if let Some(price) = packet.price {
                if let Some((previous, ticks)) = state.preceding.take() {
                    if previous == origin {
                        packet.ticks.add(&ticks);
                    } else {
                        state.bank.residual.fetch_add(ticks.raw.iter().sum(), Relaxed);
                    }
                }
                if state.in_window() {
                    let _ = price.ticks.set(packet.ticks);
                    price.resolve(CLOSED);
                } else {
                    state.bank.residual.fetch_add(packet.ticks.raw.iter().sum(), Relaxed);
                }
            } else if let Some((previous, ticks)) = state.preceding.as_mut().filter(|(previous, _)| *previous == origin) {
                let _ = previous;
                ticks.add(&packet.ticks);
            } else {
                state.flush_preceding();
                state.preceding = Some((origin, packet.ticks));
            }
            state.prior = (state.recorder == WORKER && !command && packet.timed)
                .then(|| (origin, clock(), true));
        }
        if command {
            state.end_group();
            state.flush_preceding();
        }
    });
}

pub(super) struct Attempt {
    bank: &'static Bank,
    recorder: usize,
    later: bool,
    calibration: u64,
    timed: bool,
    result: AtomicU8,
    ticks: OnceLock<Ticks>,
}

pub(super) fn attempt() -> Option<Arc<Attempt>> {
    if ACTIVE.load(Relaxed) == 0 { return None; }
    STATE.with(|slot| slot.borrow().as_ref()?.packet.as_ref()?.price.clone())
}

const CLOSED: u8 = 1;
const RESOLVED: u8 = 2;
const SUBMITTED: u8 = 4;

impl Attempt {
    pub(super) fn settle(&self, submitted: bool) {
        self.resolve(RESOLVED | if submitted { SUBMITTED } else { 0 });
    }

    fn resolve(&self, flags: u8) {
        let before = self.result.fetch_or(flags, std::sync::atomic::Ordering::AcqRel);
        let after = before | flags;
        let ready = CLOSED | RESOLVED;
        if before & ready == ready || after & ready != ready {
            return;
        }
        let Some(ticks) = self.ticks.get() else { return };
        if after & SUBMITTED != 0 {
            let row = &self.bank.strata[self.recorder][usize::from(self.later)];
            row.family.fetch_add(1, Relaxed);
            if self.timed {
                row.family_timed.fetch_add(1, Relaxed);
                for i in 0..rcsc::NC {
                    row.raw[i].fetch_add(ticks.raw[i], Relaxed);
                    row.read_cost[i].fetch_add(ticks.reads[i] * self.calibration, Relaxed);
                }
                self.bank.excluded.fetch_add(ticks.excluded, Relaxed);
            }
        } else {
            self.bank.discarded.fetch_add(ticks.raw.iter().sum(), Relaxed);
        }
        self.bank.pending.fetch_sub(1, Release);
    }
}

impl Drop for Attempt {
    fn drop(&mut self) {
        let ready = CLOSED | RESOLVED;
        if *self.result.get_mut() & ready != ready {
            if let Some(ticks) = self.ticks.get() {
                self.bank.discarded.fetch_add(ticks.raw.iter().sum(), Relaxed);
            }
            self.bank.pending.fetch_sub(1, Release);
        }
    }
}

pub(in crate::gpu) struct Nest {
    start: u64,
    nested: u64,
    paused: u64,
    class: u8,
}

fn exclusive(elapsed: u64, children: u64, paused: u64) -> u64 {
    elapsed.saturating_sub(children.saturating_add(paused))
}

impl Nest {
    pub(in crate::gpu) fn begin(class: u8) -> Option<Self> {
        if ACTIVE.load(Relaxed) == 0 { return None; }
        STATE.with(|slot| {
            let state = slot.borrow();
            let packet = state.as_ref()?.packet.as_ref()?;
            packet.timed.then(|| Self {
                start: clock(), nested: packet.nested_total, paused: packet.excluded_total, class,
            })
        })
    }
}

impl Drop for Nest {
    fn drop(&mut self) {
        let end = clock();
        STATE.with(|slot| {
            if let Some(packet) = slot.borrow_mut().as_mut().and_then(|s| s.packet.as_mut()) {
                let d = exclusive(
                    end.saturating_sub(self.start),
                    packet.nested_total.saturating_sub(self.nested),
                    packet.excluded_total.saturating_sub(self.paused),
                );
                packet.ticks.raw[self.class as usize] += d;
                packet.ticks.reads[self.class as usize] += 2;
                packet.nested += d;
                packet.nested_total += d;
            }
        });
    }
}

pub(super) struct Pause(u64, u64);

impl Pause {
    pub(super) fn begin() -> Option<Self> {
        if ACTIVE.load(Relaxed) == 0 { return None; }
        STATE.with(|slot| {
            let state = slot.borrow();
            let packet = state.as_ref()?.packet.as_ref()?;
            packet.timed.then(|| Self(clock(), packet.excluded_total))
        })
    }
}

impl Drop for Pause {
    fn drop(&mut self) {
        let end = clock();
        STATE.with(|slot| {
            if let Some(packet) = slot.borrow_mut().as_mut().and_then(|s| s.packet.as_mut()) {
                let d = end.saturating_sub(self.0)
                    .saturating_sub(packet.excluded_total.saturating_sub(self.1));
                packet.excluded += d;
                packet.excluded_total += d;
            }
        });
    }
}

#[derive(Clone, Copy, Default)]
pub(super) struct Estimate {
    pub(super) classes: [f64; rcsc::NC],
    pub(super) status: &'static str,
}

fn weighted(first: i64, later: i64, groups: u64, timed: u64) -> f64 {
    first as f64 + if timed == 0 { 0.0 } else { later as f64 * groups as f64 / timed as f64 }
}

pub(super) fn render(
    bank: Option<&Bank>, out: &mut String, label: &str, scale: Option<f64>, flips: usize,
) -> Estimate {
    let Some(bank) = bank else { return Estimate { status: "off", ..Estimate::default() } };
    let hz = crate::gpu::threadcpu::tsc_hz();
    let mut result = Estimate { status: "unexercised", ..Estimate::default() };
    let pending = bank.pending.load(Acquire);
    for (recorder, strata) in ["main_cp", "workers"].into_iter().zip(&bank.strata) {
        let [first, later] = strata;
        let first_groups = first.groups.load(Relaxed);
        let later_groups = later.groups.load(Relaxed);
        let later_timed = later.timed.load(Relaxed);
        let family_first = first.family.load(Relaxed);
        let family_later = later.family.load(Relaxed);
        let family_later_timed = later.family_timed.load(Relaxed);
        let status = if scale.is_none() || flips == 0 || pending != 0 {
            "incomplete"
        } else if family_later != 0 && (later_timed == 0 || family_later_timed == 0) {
            "insufficient_samples"
        } else if family_first == 0 && family_later == 0 {
            "unexercised"
        } else { "ok" };
        if status == "incomplete"
            || (status == "insufficient_samples" && result.status != "incomplete")
            || (status == "ok" && result.status == "unexercised")
        {
            result.status = status;
        }
        for (i, class) in PRICE_CLASSES.into_iter().enumerate() {
            let raw = [first.raw[i].load(Relaxed), later.raw[i].load(Relaxed)];
            let read_cost = [first.read_cost[i].load(Relaxed), later.read_cost[i].load(Relaxed)];
            let net = [raw[0] as i64 - read_cost[0] as i64, raw[1] as i64 - read_cost[1] as i64];
            let ms = if status == "ok" {
                weighted(net[0], net[1], later_groups, later_timed) * scale.unwrap_or(0.0)
                    * 1000.0 / hz / flips as f64
            } else { 0.0 };
            result.classes[i] += ms;
            let _ = writeln!(out, "NPASS PRICE label={label} source=old_rcs_sampled_boundaries recorder={recorder} class={class} first={first_groups} later={later_groups} later_timed={later_timed} family_first={family_first} family_later={family_later} family_later_timed={family_later_timed} raw_first={} raw_later={} read_cost_first={} read_cost_later={} net_first={} net_later={} ms_per_flip={ms:.6} status={status}",
                raw[0], raw[1], read_cost[0], read_cost[1], net[0], net[1]);
        }
    }
    let _ = writeln!(out, "NPASS PRICE_GAP label={label} pending={} boundary_groups={} excluded_ticks={} residual_ticks={} discarded_ticks={}",
        bank.pending.load(Relaxed), bank.boundary_groups.load(Relaxed), bank.excluded.load(Relaxed),
        bank.residual.load(Relaxed), bank.discarded.load(Relaxed));
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_nested_pause_is_excluded_from_both_parent_and_child_classes() {
        let child = exclusive(50, 0, 10);
        let parent = exclusive(100, child, 10);
        assert_eq!((child, parent), (40, 50));
    }

    #[test]
    fn weighted_classes_keep_first_and_signed_later_ticks() {
        assert_eq!(weighted(100, 4, 100, 10), 140.0);
        assert_eq!(weighted(0, -4, 100, 10), -40.0);
        assert_eq!(weighted(100, 4, 100, 0), 100.0);
    }
}
