//! Recorder-local tallies. Reports read the drained counters off the frame.

use std::fmt::Write;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::derive::ProgramShape;
use super::record::{DEFAULTS, DefaultRow, DefaultSource, Family, NotOwned};

static STORE_LOOKUPS: AtomicU64 = AtomicU64::new(0);

pub(super) fn note_store_lookup() {
    STORE_LOOKUPS.fetch_add(1, Relaxed);
}

pub(super) fn store_lookups() -> u64 { STORE_LOOKUPS.load(Relaxed) }

const REASON_SLOTS: usize = 128;
const OWNED_SLOTS: usize = 32;
const MISS_SLOTS: usize = 64;
pub(super) const DERIVE: usize = 0;
pub(super) const STATE: usize = 1;
pub(super) const BINDS: usize = 2;
pub(super) const BINDINGS: usize = 3;
pub(super) const DRAW: usize = 4;
pub(super) const UPLOAD: usize = 5;
const PHASES: usize = 6;

pub(super) struct Price {
    on: bool,
    pub ticks: [u64; PHASES],
}

impl Price {
    pub fn new(on: bool) -> Self {
        Self { on, ticks: [0; PHASES] }
    }

    pub fn phase<T>(&mut self, n: usize, action: impl FnOnce() -> T) -> T {
        if !self.on {
            return action();
        }
        let start = crate::gpu::flightrec::now();
        let out = action();
        self.ticks[n] += crate::gpu::flightrec::now().saturating_sub(start);
        out
    }

    pub fn priced(&self) -> bool {
        self.on
    }
}

#[derive(Default, Clone, Copy)]
pub(super) struct WalkCounts {
    pub split_draws: u64,
    pub draw_calls: u64,
    pub state_calls_walk: u64,
    pub state_calls_member: u64,
    pub binds: u64,
    pub push_desc: u64,
    pub sgpr_bytes: u64,
    pub index_binds: u64,
    pub rendering_begun: u64,
    pub rendering_reused: u64,
    pub copied_records: u64,
    pub copy_bytes: u64,
    pub uploads: u64,
    pub ring_bytes_walk_max: u64,
    pub ring_bytes_flip_max: u64,
}

impl WalkCounts {
    fn add(&mut self, other: Self) {
        self.split_draws += other.split_draws;
        self.draw_calls += other.draw_calls;
        self.state_calls_walk += other.state_calls_walk;
        self.state_calls_member += other.state_calls_member;
        self.binds += other.binds;
        self.push_desc += other.push_desc;
        self.sgpr_bytes += other.sgpr_bytes;
        self.index_binds += other.index_binds;
        self.rendering_begun += other.rendering_begun;
        self.rendering_reused += other.rendering_reused;
        self.copied_records += other.copied_records;
        self.copy_bytes += other.copy_bytes;
        self.uploads += other.uploads;
        self.ring_bytes_walk_max = self.ring_bytes_walk_max.max(other.ring_bytes_walk_max);
        self.ring_bytes_flip_max = self.ring_bytes_flip_max.max(other.ring_bytes_flip_max);
    }
}

#[derive(Clone, Copy)]
struct Owned {
    family: (u32, i32),
    walks: u64,
    members: u64,
}

pub struct ThreadCounts {
    pub walks_seen: u64,
    pub walks_owned: u64,
    pub walks_returned: u64,
    unheld: u64,
    foreign_shader: u64,
    store_miss: u64,
    ring_full: u64,
    counts: WalkCounts,
    reasons: [Option<(&'static str, u64)>; REASON_SLOTS],
    owned: [Option<Owned>; OWNED_SLOTS],
    misses: [Option<ProgramShape>; MISS_SLOTS],
    dropped: u64,
    priced_draws: u64,
    ticks: [u64; PHASES],
}

impl Default for ThreadCounts {
    fn default() -> Self {
        Self {
            walks_seen: 0,
            walks_owned: 0,
            walks_returned: 0,
            unheld: 0,
            foreign_shader: 0,
            store_miss: 0,
            ring_full: 0,
            counts: WalkCounts::default(),
            reasons: [None; REASON_SLOTS],
            owned: [None; OWNED_SLOTS],
            misses: [None; MISS_SLOTS],
            dropped: 0,
            priced_draws: 0,
            ticks: [0; PHASES],
        }
    }
}

impl ThreadCounts {
    /// One recorder-local flush after ownership or refusal, never per draw.
    pub(super) fn owned(&mut self, family: Family, counts: WalkCounts, price: Price) {
        self.walks_seen += 1;
        self.walks_owned += 1;
        self.counts.add(counts);
        self.add_owned(Owned {
            family: (family.rva, family.draw_index),
            walks: 1,
            members: counts.split_draws,
        });
        if price.priced() {
            self.priced_draws += counts.split_draws;
            for (sum, ticks) in self.ticks.iter_mut().zip(price.ticks) {
                *sum += ticks;
            }
        }
    }

    pub(super) fn returned(&mut self, reason: NotOwned, key: Option<ProgramShape>) {
        self.walks_seen += 1;
        self.walks_returned += 1;
        self.unheld += u64::from(reason.field == "unheld");
        self.foreign_shader += u64::from(reason.field == "foreign_shader");
        self.store_miss += u64::from(reason.field == "store_miss");
        self.ring_full += u64::from(reason.field == "ring_full");
        self.add_reason(reason.field, 1);
        if let Some(key) = key {
            self.add_miss(key);
        }
    }

    fn add_reason(&mut self, field: &'static str, count: u64) {
        let slot = self.reasons.iter_mut().find(|s| s.is_none_or(|(f, _)| f == field));
        if let Some(slot) = slot {
            *slot = Some((field, count + slot.map_or(0, |(_, n)| n)));
        } else {
            self.dropped += count;
        }
    }

    fn add_owned(&mut self, own: Owned) {
        let slot = self.owned.iter_mut().find(|s| s.is_none_or(|p| p.family == own.family));
        if let Some(slot) = slot {
            let p = slot.get_or_insert(Owned {
                family: own.family,
                walks: 0,
                members: 0,
            });
            p.walks += own.walks;
            p.members += own.members;
        } else {
            self.dropped += own.walks;
        }
    }

    fn add_miss(&mut self, key: ProgramShape) {
        let slot = self.misses.iter_mut().find(|slot| slot.is_none_or(|k| k == key));
        if let Some(slot) = slot {
            *slot = Some(key);
        } else {
            self.dropped += 1;
        }
    }

    pub fn missing_program_shapes(&self) -> impl Iterator<Item = ProgramShape> + '_ {
        self.misses.iter().flatten().copied()
    }

    /// Merge after draining recorder-local counters outside measured work.
    pub fn merge(&mut self, other: &Self) {
        self.walks_seen += other.walks_seen;
        self.walks_owned += other.walks_owned;
        self.walks_returned += other.walks_returned;
        self.unheld += other.unheld;
        self.foreign_shader += other.foreign_shader;
        self.store_miss += other.store_miss;
        self.ring_full += other.ring_full;
        self.counts.add(other.counts);
        self.dropped += other.dropped;
        self.priced_draws += other.priced_draws;
        for (total, &ticks) in self.ticks.iter_mut().zip(&other.ticks) {
            *total += ticks;
        }
        for &(field, n) in other.reasons.iter().flatten() {
            self.add_reason(field, n);
        }
        for &own in other.owned.iter().flatten() {
            self.add_owned(own);
        }
        for key in other.missing_program_shapes() {
            self.add_miss(key);
        }
    }

    pub fn line(&self, label: &str, epoch: u64, arm: u8) -> String {
        let mut reasons = String::new();
        for (field, n) in self.reasons.iter().flatten() {
            if !reasons.is_empty() {
                reasons.push(',');
            }
            let _ = write!(reasons, "{field}:{n}");
        }
        if reasons.is_empty() {
            reasons.push('-');
        }
        let store_lookups = if super::store::startup::enabled() && crate::gpu::tune::native_pass() != 0 {
            format!(" store_lookups={}", STORE_LOOKUPS.load(Relaxed))
        } else {
            String::new()
        };
        let c = self.counts;
        let copy = copy_name(arm);
        let mut host_constants = String::new();
        for row in DEFAULTS
            .iter()
            .filter(|row| matches!(row.source, DefaultSource::HostConstant { .. }))
        {
            if !host_constants.is_empty() {
                host_constants.push(',');
            }
            host_constants.push_str(row.field);
        }
        if host_constants.is_empty() {
            host_constants.push('-');
        }
        format!(
            "NPASS C2 label={label} epoch={epoch} arm={arm} copy={copy} walks_seen={} walks_owned={} walks_returned={} reasons={reasons} split_draws={} state_calls_walk={} state_calls_member={} binds={} push_desc={} sgpr_bytes={} index_binds={} uploads={} upload_bytes={} ring_bytes_walk_max={} ring_bytes_flip_max={} ring_full={} rendering_begun={} rendering_reused={} unheld={} foreign_shader={} store_miss={}{store_lookups} host_constants={host_constants} copied_records={} draw_calls={} dropped={}",
            self.walks_seen,
            self.walks_owned,
            self.walks_returned,
            c.split_draws,
            c.state_calls_walk,
            c.state_calls_member,
            c.binds,
            c.push_desc,
            c.sgpr_bytes,
            c.index_binds,
            c.uploads,
            c.copy_bytes,
            c.ring_bytes_walk_max,
            c.ring_bytes_flip_max,
            self.ring_full,
            c.rendering_begun,
            c.rendering_reused,
            self.unheld,
            self.foreign_shader,
            self.store_miss,
            c.copied_records,
            c.draw_calls,
            self.dropped,
        )
    }

    pub fn owned_lines<'a>(&'a self, label: &'a str) -> impl Iterator<Item = String> + 'a {
        self.owned.iter().flatten().map(move |own| {
            format!(
                "NPASS C2_OWNED label={label} walk=+{:#x} draw_index={} walks={} members={}",
                own.family.0, own.family.1, own.walks, own.members
            )
        })
    }
}

fn copy_name(arm: u8) -> &'static str {
    if matches!(arm, 1 | 3) { "ring" } else { "none" }
}

pub fn price_line(label: &str, arm: u8, recorders: &[ThreadCounts], flips: u64, hz: u64) -> String {
    let mut ticks = [0; PHASES];
    let mut draws = 0;
    let mut largest = 0;
    let mut threads = 0;
    for c in recorders.iter().filter(|c| c.priced_draws > 0) {
        for (sum, &t) in ticks.iter_mut().zip(&c.ticks) {
            *sum += t;
        }
        draws += c.priced_draws;
        largest = largest.max(c.ticks.iter().sum::<u64>());
        threads += 1;
    }
    let total = ticks.iter().sum::<u64>();
    let price = |ticks, scale, denominator| {
        if draws == 0 || denominator == 0 || hz == 0 {
            "unavailable".into()
        } else {
            format!("{:.3}", ticks as f64 * scale / hz as f64 / denominator as f64)
        }
    };
    let [derive, state, binds, bindings, draw, upload] = ticks.map(|t| price(t, 1e9, draws));
    let ns = price(total, 1e9, draws);
    let us = price(total, 1e6, flips);
    let thread_us = price(largest, 1e6, flips);
    let copy = copy_name(arm);
    format!(
        "NPASS C2_PRICE label={label} arm={arm} copy={copy} draws={draws} derive_ns={derive} upload_ns={upload} state_ns={state} binds_ns={binds} bindings_ns={bindings} draw_ns={draw} ns_per_draw={ns} us_per_flip={us} largest_thread_us={thread_us} threads={threads}"
    )
}

pub fn default_line(row: DefaultRow) -> String {
    let name = row.field;
    match row.source {
        DefaultSource::GameWord { field, source } => {
            format!("NPASS C2_DEFAULT field={name} class=1 reader={field} source={source:?}")
        }
        DefaultSource::ConsoleReset { value, source } => {
            format!("NPASS C2_DEFAULT field={name} class=console_reset value={value:#x} source={source:?}")
        }
        DefaultSource::HostConstant { value, why } => {
            format!("NPASS C2_DEFAULT field={name} class=host_constant value={value:#x} source={why:?}")
        }
        DefaultSource::Unreadable(source) => {
            format!("NPASS C2_DEFAULT field={name} class=unreadable source={source:?}")
        }
    }
}
