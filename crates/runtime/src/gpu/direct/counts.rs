//! Recorder-local tallies. Reports read the drained counters off the frame.

use std::cell::Cell;
use std::fmt::Write;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};

use super::derive::ProgramShape;
use super::record::{DEFAULTS, DefaultRow, DefaultSource, Family, NotOwned};

static STORE_LOOKUPS: AtomicU64 = AtomicU64::new(0);

pub(super) fn note_store_lookup() {
    STORE_LOOKUPS.fetch_add(1, Relaxed);
}

pub(super) fn store_lookups() -> u64 { STORE_LOOKUPS.load(Relaxed) }

// D1_KEYS (SPEC-D1-ITEMS item 1): lookups keyed by a shader, pipeline, program shape or store id, made while a
// native part is open. The scope is the recorder thread's own, so no atomic is written on the lookup path.
pub(in crate::gpu) mod key {
    pub const SHADER_CACHE: usize = 0;
    pub const STORE_CACHED: usize = 1;
    pub const STORE_ID: usize = 2;
    pub const STORE_PAIR: usize = 3;
    pub const SHADER_ADDRESS: usize = 4;
    pub const PROGRAM_SHAPE: usize = 5;
    /// The old core's lookup entries (counted only while `D1_KEYS_ARMED`).
    pub const LEGACY: usize = 6;
    pub const GROUPS: usize = 7;
    pub const NAMES: [&str; GROUPS] = ["shader_cache", "store_cached", "store_id", "store_pair", "shader_address", "program_shape", "legacy"];
}

/// Set by `arm_window` for a D1 window (N, U, F) and cleared when the window ends: the one flag the old
/// core's lookup entries read.
pub(in crate::gpu) static D1_KEYS_ARMED: AtomicBool = AtomicBool::new(false);

/// Tests that arm or disarm `D1_KEYS_ARMED` hold this, so none sees another's window.
#[cfg(test)]
pub(in crate::gpu) static ARM_TEST: parking_lot::Mutex<()> = parking_lot::Mutex::new(());

thread_local! {
    static KEY_SCOPE: Cell<u32> = const { Cell::new(0) };
    static KEY_LOOKUPS: Cell<[u64; key::GROUPS]> = const { Cell::new([0; key::GROUPS]) };
    static NATIVE_SCOPES: Cell<u64> = const { Cell::new(0) };
}

/// A native scope: `issue_native` and the skipped-draw close. Lookups made inside it are counted.
pub(in crate::gpu) struct KeyScope;

impl KeyScope {
    #[inline]
    pub(in crate::gpu) fn enter() -> Self {
        KEY_SCOPE.set(KEY_SCOPE.get() + 1);
        Self
    }
}

impl Drop for KeyScope {
    #[inline]
    fn drop(&mut self) { KEY_SCOPE.set(KEY_SCOPE.get() - 1); }
}

/// One lookup of `group`, counted only inside a native scope.
#[inline]
pub(in crate::gpu) fn note_key(group: usize) {
    if KEY_SCOPE.get() == 0 { return; }
    let mut cells = KEY_LOOKUPS.get();
    cells[group] += 1;
    KEY_LOOKUPS.set(cells);
}

/// The old core's lookup entry: counted only in a D1 window and only inside a native scope. Off, this is one
/// Relaxed load and a branch that is not taken.
#[inline]
pub(in crate::gpu) fn legacy_key() {
    if D1_KEYS_ARMED.load(Relaxed) && KEY_SCOPE.get() != 0 { note_key(key::LEGACY); }
}

thread_local! {
    static CLAIM_WITNESS: Cell<[u64; 2]> = const { Cell::new([0; 2]) };
}

/// A live register the native part's claim read as a refusing witness (C2W.27): one read, and one difference when `same` is false.
/// The claim runs on the recorder's thread, which drains the cells after it (`take_claim_witness`).
#[inline]
pub(in crate::gpu) fn note_claim_witness(same: bool) {
    let [reads, differs] = CLAIM_WITNESS.get();
    CLAIM_WITNESS.set([reads + 1, differs + u64::from(!same)]);
}

/// This thread's claim witness reads and differences, drained.
pub(in crate::gpu) fn take_claim_witness() -> [u64; 2] { CLAIM_WITNESS.take() }

/// A native scope ended with the member issued.
pub(in crate::gpu) fn note_native_scope() { NATIVE_SCOPES.set(NATIVE_SCOPES.get() + 1); }

/// This thread's key lookups and issued native scopes, drained.
pub(in crate::gpu) fn take_keys() -> ([u64; key::GROUPS], u64) { (KEY_LOOKUPS.take(), NATIVE_SCOPES.take()) }

pub(in crate::gpu) fn arm_keys(armed: bool) { D1_KEYS_ARMED.store(armed, Relaxed); }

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

#[derive(Default)]
struct PriceThreads {
    largest_ticks: f64,
    count: u64,
}

impl PriceThreads {
    fn note(&mut self, ticks: f64) {
        self.largest_ticks = self.largest_ticks.max(ticks);
        self.count += 1;
    }
}

pub fn price_line(label: &str, arm: u8, recorders: &[ThreadCounts], flips: u64, hz: u64) -> String {
    let mut ticks = [0; PHASES];
    let mut draws = 0;
    let mut thread_price = PriceThreads::default();
    for c in recorders.iter().filter(|c| c.priced_draws > 0) {
        for (sum, &t) in ticks.iter_mut().zip(&c.ticks) {
            *sum += t;
        }
        draws += c.priced_draws;
        thread_price.note(c.ticks.iter().sum::<u64>() as f64);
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
    let thread_us = if draws == 0 || flips == 0 || hz == 0 { "unavailable".to_owned() }
        else { format!("{:.3}", thread_price.largest_ticks * 1e6 / hz as f64 / flips as f64) };
    let threads = thread_price.count;
    let copy = copy_name(arm);
    format!(
        "NPASS C2_PRICE label={label} arm={arm} copy={copy} draws={draws} derive_ns={derive} upload_ns={upload} state_ns={state} binds_ns={binds} bindings_ns={bindings} draw_ns={draw} ns_per_draw={ns} us_per_flip={us} largest_thread_us={thread_us} threads={threads}"
    )
}

#[derive(Clone, Copy)]
pub(in crate::gpu::native_pass) enum C2Phase {
    Preflight, Sync, Bindings, Resolve, State, Issue, Close,
}

const C2_PHASES: [&str; 7] = ["preflight", "sync", "bindings", "resolve", "state", "issue", "close"];
const C2_THREADS: usize = 64;

#[derive(Clone, Copy, Default)]
pub(in crate::gpu::native_pass) struct C2Work {
    pub prepared: u64,
    pub owned: u64,
    pub given_up: u64,
    pub emitted: u64,
    pub other: u64,
    pub sync_waited: u64,
    pub sync_wait_ticks: u64,
}

impl C2Work {
    fn fields(self) -> [u64; 7] {
        [self.prepared, self.owned, self.given_up, self.emitted, self.other, self.sync_waited, self.sync_wait_ticks]
    }

    fn read([prepared, owned, given_up, emitted, other, sync_waited, sync_wait_ticks]: [u64; 7]) -> Self {
        Self { prepared, owned, given_up, emitted, other, sync_waited, sync_wait_ticks }
    }
}

pub(in crate::gpu::native_pass) struct C2Price {
    clock: Option<fn() -> u64>,
    ticks: [u64; C2_PHASES.len()],
    hits: [u64; C2_PHASES.len()],
    total_ticks: u64,
    work: C2Work,
}

impl C2Price {
    pub(in crate::gpu::native_pass) fn new(armed: bool) -> Self {
        Self::with_clock(armed, crate::gpu::flightrec::now)
    }

    pub(in crate::gpu::native_pass) fn with_clock(armed: bool, clock: fn() -> u64) -> Self {
        Self { clock: armed.then_some(clock), ticks: [0; C2_PHASES.len()],
            hits: [0; C2_PHASES.len()], total_ticks: 0, work: C2Work::default() }
    }

    pub(in crate::gpu::native_pass) fn note(&mut self, phase: C2Phase, ticks: u64) {
        if self.clock.is_none() { return; }
        self.hits[phase as usize] += 1;
        self.ticks[phase as usize] += ticks;
        self.total_ticks += ticks;
    }

    pub(in crate::gpu::native_pass) fn phase<T>(&mut self, phase: C2Phase, action: impl FnOnce(&mut Self) -> T) -> T {
        let Some(clock) = self.clock else { return action(self); };
        let nested = self.total_ticks;
        let start = clock();
        let result = action(self);
        let elapsed = clock().saturating_sub(start);
        self.note(phase, elapsed.saturating_sub(self.total_ticks - nested));
        result
    }

    /// The waiter supplies whether its existing read sync actually waited.
    pub(in crate::gpu::native_pass) fn sync<T>(&mut self, action: impl FnOnce() -> (T, bool)) -> T {
        if self.clock.is_none() { return action().0; }
        let before = self.ticks[C2Phase::Sync as usize];
        let (result, waited) = self.phase(C2Phase::Sync, |_| action());
        if waited {
            self.work.sync_waited += 1;
            self.work.sync_wait_ticks += self.ticks[C2Phase::Sync as usize] - before;
        }
        result
    }

    pub(super) fn prepared(&mut self) {
        if self.clock.is_some() { self.work.prepared += 1; }
    }

    pub(super) fn emitted(&mut self, first: bool, family: Family) {
        if self.clock.is_none() { return; }
        self.work.owned += u64::from(first);
        self.work.emitted += 1;
        self.work.other += u64::from(!family.fits() || family.draw_index != 0);
    }

    pub(in crate::gpu::native_pass) fn given_up(&mut self) {
        if self.clock.is_some() { self.work.given_up += 1; }
    }
}

struct C2Thread {
    id: AtomicU32,
    ticks: [AtomicU64; C2_PHASES.len()],
    hits: [AtomicU64; C2_PHASES.len()],
    work: [AtomicU64; 7],
}

impl C2Thread {
    const fn new() -> Self {
        Self { id: AtomicU32::new(0), ticks: [const { AtomicU64::new(0) }; C2_PHASES.len()],
            hits: [const { AtomicU64::new(0) }; C2_PHASES.len()], work: [const { AtomicU64::new(0) }; 7] }
    }

    fn fold(&self, price: &C2Price) {
        for (cell, value) in self.ticks.iter().chain(&self.hits).chain(&self.work)
            .zip(price.ticks.into_iter().chain(price.hits).chain(price.work.fields()))
        {
            if value != 0 { cell.fetch_add(value, Relaxed); }
        }
    }
}

pub(in crate::gpu::native_pass) struct C2Prices {
    threads: [C2Thread; C2_THREADS],
    overflow: C2Thread,
}

impl C2Prices {
    pub(in crate::gpu::native_pass) const fn new() -> Self {
        Self { threads: [const { C2Thread::new() }; C2_THREADS], overflow: C2Thread::new() }
    }

    pub(in crate::gpu::native_pass) fn fold(&self, price: &C2Price) {
        if price.hits.iter().all(|&hits| hits == 0) && price.work.fields().iter().all(|&v| v == 0) { return; }
        let tid = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
        // The window owns these slots. Recorders never wait at flush.
        let thread = self.threads.iter().find(|thread| {
            let id = thread.id.load(Relaxed);
            id == tid || id == 0 && match thread.id.compare_exchange(0, tid, Relaxed, Relaxed) {
                Ok(_) => true,
                Err(id) => id == tid,
            }
        }).unwrap_or(&self.overflow);
        thread.fold(price);
    }
}

#[derive(Default)]
pub(in crate::gpu::native_pass) struct C2Summary {
    pub work: C2Work,
    hits: [u64; C2_PHASES.len()],
    net: [f64; C2_PHASES.len()],
    overhead: f64,
    threads: PriceThreads,
    overflow: bool,
}

impl C2Summary {
    pub(in crate::gpu::native_pass) fn collect(prices: Option<&C2Prices>, pair: f64) -> Self {
        let Some(prices) = prices else { return Self::default(); };
        let mut summary = Self::default();
        let mut work = [0; 7];
        for thread in prices.threads.iter().chain(std::iter::once(&prices.overflow)) {
            let mut thread_ticks = 0.0;
            for i in 0..C2_PHASES.len() {
                let hits = thread.hits[i].load(Relaxed);
                let ticks = thread.ticks[i].load(Relaxed) as f64;
                let overhead = (pair * hits as f64).min(ticks);
                let net = ticks - overhead;
                summary.hits[i] += hits;
                summary.overhead += overhead;
                summary.net[i] += net;
                thread_ticks += net;
            }
            for (total, field) in work.iter_mut().zip(&thread.work) { *total += field.load(Relaxed); }
            // Each slot accumulates every recording on the same thread.
            if thread.id.load(Relaxed) != 0 {
                summary.threads.note(thread_ticks);
            } else if thread.hits.iter().chain(&thread.work).any(|cell| cell.load(Relaxed) != 0) {
                summary.overflow = true;
            }
        }
        summary.work = C2Work::read(work);
        summary
    }

    pub(in crate::gpu::native_pass) fn render_price(&self, out: &mut String, label: &str, flips: u64, hz: u64, pair: f64) {
        let hits = self.hits.iter().sum::<u64>();
        let scale = |ticks, unit| if hz == 0 { 0.0 } else { ticks * unit / hz as f64 };
        let per_flip_us = |ticks| if flips == 0 { 0.0 } else { scale(ticks, 1e6) / flips as f64 };
        let rate = per_flip_us(self.net.iter().sum::<f64>());
        let largest = if self.overflow { "unavailable".to_owned() } else { format!("{:.3}", per_flip_us(self.threads.largest_ticks)) };
        let pair = if hits == 0 { 0.0 } else { pair };
        let overhead = scale(self.overhead, 1e9);
        let wait = self.sync_wait_us(hz, pair);
        let (draws, waited, threads) = (self.work.emitted, self.work.sync_waited, self.threads.count);
        let _ = write!(out, "NPASS C2_PRICE label={label} draws={draws} hits={hits} us_per_flip={rate:.3} largest_thread_us={largest} threads={threads} timer_pair_ticks={pair:.3} timer_overhead_ns={overhead:.3} sync_waited_parts={waited} sync_wait_us={wait:.3}");
        for (i, name) in C2_PHASES.iter().enumerate() {
            let ns = scale(self.net[i], 1e9);
            let hits = self.hits[i];
            let _ = write!(out, " {name}_ns={ns:.3} {name}_hits={hits}");
        }
        out.push('\n');
    }

    /// Read-only, for the NATIVE_COST row: the window's net ticks per phase (timer pairs removed, `C2_PHASES`
    /// order), the timer overhead in ticks, and the busiest thread's net ticks (None when thread slots overflowed).
    /// These are the sums `render_price` prints; nothing is measured here.
    pub(in crate::gpu::native_pass) fn cost_ticks(&self) -> ([f64; C2_PHASES.len()], f64, Option<f64>) {
        (self.net, self.overhead, (!self.overflow).then_some(self.threads.largest_ticks))
    }

    pub(in crate::gpu::native_pass) fn sync_wait_us(&self, hz: u64, pair: f64) -> f64 {
        if hz == 0 { return 0.0; }
        (self.work.sync_wait_ticks as f64 - pair * self.work.sync_waited as f64).max(0.0) * 1e6 / hz as f64
    }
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
