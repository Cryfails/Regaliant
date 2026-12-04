pub(super) mod reader;

use std::cell::Cell;
use std::fmt::Write;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::report::{scored_epoch, timing_armed};
use crate::gpu::flightrec::{frequency_hz, now};

#[derive(Clone, Copy)]
#[repr(usize)]
pub(crate) enum Group {
    WalkEntry,
    WalkExit,
    Lifecycle,
    PayloadReceipt,
    SubmitReceipt,
    SealSubmit,
    OriginReceipt,
    PacketReceipt,
    IssueReceipt,
    InstanceBind,
    InstanceIssue,
    BindingReceipt,
    BatchReceipt,
    Comparison,
    Predict,
    WitnessSeal,
    WitnessExit,
    FamilyDecode,
    FlipAccept,
    FlipCut,
    FlipPresented,
    FlipShown,
    Fam2Entry,
    Fam2Exit,
    Fam2Join,
    WitnessPipelineSeed,
    WitnessPipelineFresh,
    WitnessPipelineInherited,
    WitnessPipelinePosition,
}

const NAMES: [&str; Group::WitnessPipelinePosition as usize + 1] = [
    "walk_entry", "walk_exit", "lifecycle", "payload_receipt", "submit_receipt",
    "seal_submit", "origin_receipt", "packet_receipt", "issue_receipt", "instance_bind", "instance_issue", "binding_receipt", "batch_receipt",
    "comparison", "predict", "witness_seal", "witness_exit", "family_decode", "flip_accept", "flip_cut", "flip_presented", "flip_shown",
    "fam2_entry", "fam2_exit", "fam2_join",
    "witness_pipeline_seed", "witness_pipeline_fresh", "witness_pipeline_inherited", "witness_pipeline_position",
];
const READ_BASE: usize = 2 * NAMES.len();
const EXIT_BASE: usize = READ_BASE + 10;
const DATA_BASE: usize = EXIT_BASE + 4;
const PREDICT_MEMBERS: usize = DATA_BASE + 3;
const PREDICT_WORK: usize = PREDICT_MEMBERS + 1;
const DIVERSION_BASE: usize = PREDICT_WORK + 3;
pub(super) const FIELDS: usize = DIVERSION_BASE + 4;
static DIVERSION_EPOCH: AtomicU64 = AtomicU64::new(0);
// In each inline meter: hits, cycles, maximum. The patches use these offsets.
static DIVERSION: [[AtomicU64; 3]; 2] = [const { [const { AtomicU64::new(0) }; 3] }; 2];

/// The word that is nonzero from arm to the last cut of a level 1 window.
/// The second family's entry hook is gated on its low half.
pub(super) fn armed_address() -> u64 {
    DIVERSION_EPOCH.as_ptr() as u64
}

pub(crate) fn diversion_addresses(site: usize) -> (u64, u64) {
    (DIVERSION_EPOCH.as_ptr() as u64, DIVERSION[site][0].as_ptr() as u64)
}

// Epochs fit in 32 bits. A negative value arms the first cut, a positive
// value times callbacks, and zero cancels both. A late cut cannot restart it.
pub(super) fn start_diversions(epoch: u64) {
    let _ = DIVERSION_EPOCH.compare_exchange(epoch.wrapping_neg(), epoch, Relaxed, Relaxed);
}

pub(super) fn stop_diversions() {
    DIVERSION_EPOCH.store(0, Relaxed);
}
static TOTALS: [AtomicU64; FIELDS] = [const { AtomicU64::new(0) }; FIELDS];

// The high word identifies the scored window, the low word holds its maximum.
static MAXIMA: [AtomicU64; NAMES.len()] = [const { AtomicU64::new(0) }; NAMES.len()];

pub(super) fn arm(epoch: u64, enabled: bool) {
    DIVERSION_EPOCH.store(if enabled { epoch.wrapping_neg() } else { 0 }, Relaxed);
    for site in &DIVERSION {
        site[2].store(0, Relaxed);
    }
    for maximum in &MAXIMA {
        maximum.store(epoch << 32, Relaxed);
    }
}

fn update_max(prior: u64, epoch: u64, ticks: u64) -> Option<u64> {
    let ticks = ticks.min(u64::from(u32::MAX));
    (epoch != 0 && prior >> 32 == epoch && u64::from(prior as u32) < ticks)
        .then_some((epoch << 32) | ticks)
}

pub(crate) struct TickPair {
    group: Group,
    start: Option<u64>,
    _price_pause: Option<super::price::Pause>,
}

impl TickPair {
    #[inline]
    pub(crate) fn start(group: Group) -> Option<Self> {
        timing_armed().then(|| Self { group, _price_pause: super::price::Pause::begin(), start: Some(now()) })
    }

    pub(super) fn finish(mut self) -> u64 {
        self.close()
    }

    fn close(&mut self) -> u64 {
        let Some(start) = self.start.take() else { return 0 };
        let elapsed = now().saturating_sub(start);
        let field = 2 * self.group as usize;
        TOTALS[field].fetch_add(1, Relaxed);
        TOTALS[field + 1].fetch_add(elapsed, Relaxed);
        let maximum = &MAXIMA[self.group as usize];
        let previous = maximum.load(Relaxed);
        let epoch = previous >> 32;
        // Like the summed ticks, charge a hit when it completes. A callback
        // that started before b0 can still be the longest hit in the cut.
        if update_max(previous, epoch, elapsed).is_some() && scored_epoch() == Some(epoch) {
            let _ = maximum.fetch_update(Relaxed, Relaxed, |prior| update_max(prior, epoch, elapsed));
        }
        elapsed
    }
}

impl Drop for TickPair {
    fn drop(&mut self) {
        self.close();
    }
}

/// Keep one hook's read costs local until the callback returns.
pub(super) struct ReadMeter {
    field: usize,
    totals: Cell<(u64, u64)>,
}

fn read_field(group: usize) -> Option<usize> {
    [
        Group::WalkEntry, Group::WalkExit, Group::SealSubmit, Group::InstanceBind, Group::InstanceIssue,
    ]
    .iter()
    .position(|&candidate| candidate as usize == group)
    .map(|index| READ_BASE + 2 * index)
}

impl ReadMeter {
    pub(super) fn new(group: Group) -> Self {
        let field = read_field(group as usize).expect("group has a read meter");
        Self { field, totals: Cell::new((0, 0)) }
    }

    pub(super) fn ticks(&self) -> u64 {
        self.totals.get().1
    }

    pub(super) fn measure<T>(&self, read: impl FnOnce() -> T) -> T {
        let start = now();
        let result = read();
        let ticks = now().saturating_sub(start);
        let (reads, sum) = self.totals.get();
        self.totals.set((reads + 1, sum + ticks));
        result
    }
}

impl Drop for ReadMeter {
    fn drop(&mut self) {
        let (reads, ticks) = self.totals.get();
        if reads != 0 {
            TOTALS[self.field].fetch_add(reads, Relaxed);
            TOTALS[self.field + 1].fetch_add(ticks, Relaxed);
        }
    }
}

#[repr(usize)]
#[derive(Clone, Copy)]
pub(super) enum ExitPhase {
    Match,
    Inputs,
    Writers,
    Publish,
}

pub(super) struct ExitMeter(ExitPhase, u64);

impl ExitMeter {
    pub(super) fn start(phase: ExitPhase, timed: bool) -> Option<Self> {
        timed.then(|| Self(phase, now()))
    }
}

impl Drop for ExitMeter {
    fn drop(&mut self) {
        TOTALS[EXIT_BASE + self.0 as usize].fetch_add(now().saturating_sub(self.1), Relaxed);
    }
}

pub(super) fn note_submitted_data(bytes: u64, ranges: u64, skipped: u64) {
    TOTALS[DATA_BASE].fetch_add(bytes, Relaxed);
    TOTALS[DATA_BASE + 1].fetch_add(ranges, Relaxed);
    if skipped != 0 {
        TOTALS[DATA_BASE + 2].fetch_add(skipped, Relaxed);
    }
}

pub(super) fn capture(fam2_enabled: bool, lower_draw: bool) -> [u64; FIELDS] {
    std::array::from_fn(|i| {
        let lower_base = 2 * Group::WitnessPipelineSeed as usize;
        if (!fam2_enabled && (2 * Group::Fam2Entry as usize..lower_base).contains(&i))
            || (!lower_draw && (lower_base..READ_BASE).contains(&i)) {
            0
        } else if i < DIVERSION_BASE {
            TOTALS[i].load(Relaxed)
        } else {
            let j = i - DIVERSION_BASE;
            DIVERSION[j / 2][j % 2].load(Relaxed)
        }
    })
}

pub(super) fn pair_ticks_per_hit() -> f64 {
    const PAIRS: u32 = 256;
    let start = now();
    for _ in 0..PAIRS {
        std::hint::black_box(0u64);
        std::hint::black_box(0u64);
    }
    let empty = now().saturating_sub(start);
    let start = now();
    for _ in 0..PAIRS {
        std::hint::black_box(now());
        std::hint::black_box(now());
    }
    now().saturating_sub(start).saturating_sub(empty) as f64 / f64::from(PAIRS)
}

pub(super) fn note_predict_members(members: u64) {
    TOTALS[PREDICT_MEMBERS].fetch_add(members, Relaxed);
}

#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
struct PredictionWork {
    read: u64,
    bounds: u64,
    build: u64,
}

impl PredictionWork {
    fn split(total: u64, checked_copy: u64, transfer: u64, validation: bool) -> Self {
        let checked_copy = checked_copy.min(total);
        let read = transfer.min(checked_copy);
        let checks = checked_copy - read;
        let remaining = total - checked_copy;
        let (bounds, build) = if validation { (checks + remaining, 0) } else { (checks, remaining) };
        Self { read, bounds, build }
    }
}

pub(super) fn note_predict_work(total: u64, checked_copy: u64, transfer: u64, validation: bool) {
    let work = PredictionWork::split(total, checked_copy, transfer, validation);
    for (offset, ticks) in [work.read, work.bounds, work.build].into_iter().enumerate() {
        TOTALS[PREDICT_WORK + offset].fetch_add(ticks, Relaxed);
    }
}

pub(super) fn prediction_totals(delta: impl Fn(usize) -> Option<u64>) -> (u64, u64) {
    (delta(2 * Group::Predict as usize + 1).unwrap_or(0), delta(PREDICT_MEMBERS).unwrap_or(0))
}

fn per_member(ticks: u64, members: u64) -> f64 {
    if members == 0 { 0.0 } else { ticks as f64 / members as f64 }
}

fn sample_means(
    hz: u64, sampled: u64, predict_ticks: u64, witness_ticks: u64, members: u64,
) -> (f64, f64, f64) {
    if sampled == 0 || hz == 0 {
        return (0.0, 0.0, 0.0);
    }
    let each = sampled as f64;
    let us_per_tick = 1_000_000.0 / hz as f64;
    (
        predict_ticks as f64 / each * us_per_tick,
        witness_ticks as f64 / each * us_per_tick,
        members as f64 / each,
    )
}

pub(super) struct WindowCost {
    pub(super) epoch: u64,
    pub(super) flips: usize,
    pub(super) fam2_enabled: bool,
    pub(super) lower_draw: bool,
    pub(super) sampled: u64,
    pub(super) pair_ticks: f64,
    pub(super) report_ticks: u64,
    pub(super) reader: Option<reader::Window>,
}

pub(super) fn render(
    out: &mut String, label: &str, window: WindowCost, delta: impl Fn(usize) -> Option<u64>,
) -> Option<f64> {
    let WindowCost { epoch, flips, fam2_enabled, lower_draw, sampled, pair_ticks, report_ticks, reader } = window;
    let hz = frequency_hz();
    let group_ticks = |group| delta(2 * group as usize + 1).unwrap_or(0);
    let predict_ticks = group_ticks(Group::Predict);
    let mut reader_rows = String::new();
    let reader_cost = reader.as_ref().map(|window| reader::render(
        &mut reader_rows, label, window, flips, pair_ticks, super::readers::registry(),
    ));
    let witness_ticks = [
        Group::WitnessSeal, Group::WitnessExit, Group::OriginReceipt, Group::IssueReceipt, Group::PacketReceipt,
        Group::BindingReceipt, Group::BatchReceipt, Group::Comparison,
        // Snapshot and position costs are subphases of BindingReceipt and Comparison.
        Group::WitnessPipelineSeed,
    ].into_iter().map(group_ticks).sum::<u64>()
        // The issue receipt also encloses the title's per-issue reader.
        .saturating_sub(group_ticks(Group::InstanceIssue))
        .saturating_sub(reader_cost.as_ref().map_or(0, |cost| cost.member_ticks));
    let (predict_us, witness_us, members) = sample_means(
        hz, sampled, predict_ticks, witness_ticks + report_ticks,
        delta(PREDICT_MEMBERS).unwrap_or(0),
    );
    let legacy_count = if fam2_enabled { Group::WitnessPipelineSeed } else { Group::Fam2Entry } as usize;
    for (i, name) in NAMES.iter().enumerate() {
        if i >= legacy_count && (!lower_draw || i < Group::WitnessPipelineSeed as usize) {
            continue;
        }
        let pair = delta(2 * i).zip(delta(2 * i + 1)).filter(|_| flips != 0);
        let (hits, ticks) = pair.unwrap_or_default();
        let per_flip = if flips != 0 {
            ticks as f64 * 1_000_000.0 / hz as f64 / flips as f64
        } else {
            0.0
        };
        let cut = u8::from(pair.is_some());
        let max = MAXIMA[i].load(Relaxed);
        let max_ticks = if max >> 32 == epoch { max as u32 } else { 0 };
        if i >= Group::WitnessPipelineSeed as usize && cut == 0 {
            let _ = writeln!(out,
                "NPASS COST label={label} group={name} hits={hits} ticks={ticks} max_ticks={max_ticks} per_flip_us=unavailable pair_ticks_per_hit={pair_ticks:.3} cut={cut}");
            continue;
        }
        let _ = write!(out,
            "NPASS COST label={label} group={name} hits={hits} ticks={ticks} max_ticks={max_ticks} per_flip_us={per_flip:.3} pair_ticks_per_hit={pair_ticks:.3} cut={cut}");
        if let Some(field) = read_field(i) {
            let reads = delta(field).unwrap_or(0);
            let read_ticks = delta(field + 1).unwrap_or(0);
            let _ = write!(out, " reads={reads} read_ticks={read_ticks}");
        }
        if i == Group::SealSubmit as usize {
            let bytes = delta(DATA_BASE).unwrap_or(0);
            let ranges = delta(DATA_BASE + 1).unwrap_or(0);
            let skipped = delta(DATA_BASE + 2).unwrap_or(0);
            let _ = write!(out, " class2_bytes={bytes} class2_ranges={ranges} class2_skipped={skipped}");
        }
        if i == Group::WalkExit as usize {
            let _ = write!(out, " predict_us={predict_us:.3} witness_us={witness_us:.3} members={members:.3} predict_ticks={predict_ticks} witness_ticks={witness_ticks} report_ticks={report_ticks}");
            let members = delta(PREDICT_MEMBERS).unwrap_or(0);
            for (j, key) in ["read", "bounds", "build"].into_iter().enumerate() {
                let ticks = delta(PREDICT_WORK + j).unwrap_or(0);
                let _ = write!(out, " predict_{key}_ticks={ticks} predict_{key}_ticks_per_member={:.3}", per_member(ticks, members));
            }
            for (j, key) in ["match_ticks", "input_ticks", "writer_ticks", "publish_ticks"].iter().enumerate() {
                let _ = write!(out, " {key}={}", delta(EXIT_BASE + j).unwrap_or(0));
            }
        }
        out.push('\n');
    }
    for (site, name) in ["diversion_entry", "diversion_exit"].into_iter().enumerate() {
        let hits = delta(DIVERSION_BASE + site * 2);
        let ticks = delta(DIVERSION_BASE + site * 2 + 1);
        let (hits, ticks, cut) = match hits.zip(ticks) {
            Some((hits, ticks)) => (hits, ticks, 1),
            None => (0, 0, 0),
        };
        let max_ticks = DIVERSION[site][2].load(Relaxed);
        let tsc_hz = if hits != 0 { crate::hle::kernel::time::tsc_hz() as f64 } else { 0.0 };
        let per_flip = if tsc_hz != 0.0 && flips != 0 {
            ticks as f64 * 1_000_000.0 / tsc_hz / flips as f64
        } else { 0.0 };
        let _ = writeln!(out,
            "NPASS COST label={label} group={name} hits={hits} ticks={ticks} max_ticks={max_ticks} per_flip_us={per_flip:.3} cut={cut} clock=tsc hz={tsc_hz:.0} coverage=vector_save_to_restore");
    }
    out.push_str(&reader_rows);
    reader_cost.and_then(|cost| cost.full_ms)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn phase_costs_use_sampled_walks_and_raw_tick_frequency() {
        assert_eq!(sample_means(10_000_000, 4, 400, 800, 60), (10.0, 20.0, 15.0));
        assert_eq!(sample_means(10_000_000, 0, 400, 800, 60), (0.0, 0.0, 0.0));
    }

    #[test]
    fn prediction_split_charges_each_tick_once_and_normalizes_by_members() {
        assert_eq!(PredictionWork::split(100, 30, 10, false), PredictionWork { read: 10, bounds: 20, build: 70 });
        assert_eq!(PredictionWork::split(100, 30, 10, true), PredictionWork { read: 10, bounds: 90, build: 0 });
        assert_eq!(PredictionWork::split(2, 3, 4, false), PredictionWork { read: 2, bounds: 0, build: 0 });
        assert_eq!(per_member(70, 5), 14.0);
        assert_eq!(per_member(70, 0), 0.0);
    }

    #[test]
    fn a_maximum_cannot_cross_epochs_or_go_backwards() {
        let value = (2 << 32) | 12;
        assert_eq!(update_max(value, 2, 17), Some((2 << 32) | 17));
        assert_eq!(update_max(value, 2, 10), None);
        assert_eq!(update_max(value, 1, 17), None);
    }
}
