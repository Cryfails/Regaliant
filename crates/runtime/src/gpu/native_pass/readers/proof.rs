//! Observations for the round 10 deciding counters. No result feeds a FIELD.

use std::cell::Cell;
use std::fmt::Write;
use std::sync::OnceLock;
use std::sync::atomic::{
    AtomicU64,
    Ordering::{Acquire, Relaxed, Release},
};

use crate::gpu::flightrec::{MeasurementSlot, frequency_hz, now};

use super::sites::{Abi, Fingerprint, Handler, HookArgs, Site, Sites};

pub(in crate::gpu::native_pass) mod accepted;
mod arena;
pub(in crate::gpu::native_pass) mod order;
mod reload;
mod shader;
mod streams;
mod textures;
mod vertex;
pub(in crate::gpu::native_pass) use order::walk_entry;
pub(crate) use shader::programmed;

pub(in crate::gpu::native_pass) const GROUP: &str = "reader_proof";
const THREADS: usize = 48;
const PAGE_ROWS: usize = 512;
const RECEIPTS: usize = 1 << 19;
const PER_THREAD: usize = 1 << 17;
const SHARD_PAGES: usize = PER_THREAD / PAGE_ROWS;
const WORDS: usize = 13;
const METRIC_WORDS: usize = 9;
const MAX_PROBES: usize = 48;
const CUTS: usize = 256;

static ACTIVE: AtomicU64 = AtomicU64::new(0);
static STORAGE: OnceLock<Storage> = OnceLock::new();

struct Shard {
    // An OS thread can reclaim its slot after its predecessor has exited.
    owner: AtomicU64,
    end: AtomicU64,
    occupied: AtomicU64,
    metric_epoch: AtomicU64,
    metrics: [[AtomicU64; METRIC_WORDS]; MAX_PROBES],
    pages: [AtomicU64; SHARD_PAGES],
}

struct Storage {
    shards: Box<[Shard]>,
    cuts: Box<[MeasurementSlot<{ MAX_PROBES * METRIC_WORDS }>]>,
    rows: Box<[MeasurementSlot<WORDS>]>,
    next_page: AtomicU64,
    drops: AtomicU64,
    no_thread: AtomicU64,
}

#[derive(Clone, Copy, Default)]
struct Cursor {
    thread: u64,
    shard: Option<usize>,
    epoch: u64,
    next: usize,
}

thread_local! {
    static CURSOR: Cell<Cursor> = const { Cell::new(Cursor { thread: 0, shard: None, epoch: 0, next: 0 }) };
}

#[derive(Clone, Copy, Debug)]
pub(in crate::gpu::native_pass) struct Row {
    pub(in crate::gpu::native_pass) site: u64,
    pub(in crate::gpu::native_pass) start: u64,
    pub(in crate::gpu::native_pass) end: u64,
    pub(in crate::gpu::native_pass) thread: u64,
    pub(in crate::gpu::native_pass) kind: u64,
    pub(in crate::gpu::native_pass) words: [u64; 8],
}

/// The lane 1 adapter resolves title receipts to one accepted object and
/// position. Pass complete populations only. A refused join stays empty.
#[derive(Default)]
pub(in crate::gpu::native_pass) struct AcceptedInputs<'a> {
    pub(in crate::gpu::native_pass) order: Option<order::Receipts<'a>>,
    pub(in crate::gpu::native_pass) arena: Option<arena::Receipts<'a>>,
}

#[derive(Clone, Copy)]
pub(in crate::gpu::native_pass) struct SealCost {
    pub(in crate::gpu::native_pass) ticks: u64,
    pub(in crate::gpu::native_pass) comparisons: u64,
    pub(in crate::gpu::native_pass) dropped_receipts: u64,
}

impl Row {
    fn encode(self) -> [u64; WORDS] {
        let mut fields = [0; WORDS];
        fields[..5].copy_from_slice(&[self.site, self.start, self.end, self.thread, self.kind]);
        fields[5..].copy_from_slice(&self.words);
        fields
    }

    fn decode(fields: [u64; WORDS]) -> Self {
        Self {
            site: fields[0],
            start: fields[1],
            end: fields[2],
            thread: fields[3],
            kind: fields[4],
            words: fields[5..].try_into().unwrap(),
        }
    }
}

fn storage() -> &'static Storage {
    STORAGE.get_or_init(|| Storage {
        shards: (0..THREADS)
            .map(|_| Shard {
                owner: AtomicU64::new(0),
                end: AtomicU64::new(0),
                occupied: AtomicU64::new(0),
                metric_epoch: AtomicU64::new(0),
                metrics: std::array::from_fn(|_| std::array::from_fn(|_| AtomicU64::new(0))),
                pages: std::array::from_fn(|_| AtomicU64::new(0)),
            })
            .collect(),
        cuts: (0..CUTS).map(|_| MeasurementSlot::new()).collect(),
        rows: (0..RECEIPTS).map(|_| MeasurementSlot::new()).collect(),
        next_page: AtomicU64::new(0),
        drops: AtomicU64::new(0),
        no_thread: AtomicU64::new(0),
    })
}

pub(super) fn prepare() {
    storage();
}

pub(in crate::gpu::native_pass) fn arm(epoch: u64) {
    let storage = storage();
    storage.drops.store(epoch << 32, Relaxed);
    storage.no_thread.store(0, Relaxed);
    textures::arm();
    for shard in &storage.shards {
        for cell in shard.metrics.iter().flatten() {
            cell.store(epoch << 32, Relaxed);
        }
    }
    ACTIVE.store(epoch, Release);
}

pub(super) fn memory_usage() -> super::super::memory::Usage {
    let tables = streams::index_bytes() + textures::index_bytes();
    STORAGE.get().map_or_else(|| super::super::memory::Usage::new(0, tables), |storage| {
        let entries = storage.shards.iter().map(|shard| shard.occupied.load(Relaxed) as usize).sum();
        let bytes = tables + size_of_val(&*storage.shards) + size_of_val(&*storage.cuts)
            + size_of_val(&*storage.rows);
        super::super::memory::Usage::new(entries, bytes)
    })
}

pub(crate) fn active() -> u64 {
    ACTIVE.load(Relaxed)
}

pub(in crate::gpu::native_pass) fn stop() {
    ACTIVE.store(0, Release);
}

pub(in crate::gpu::native_pass) fn end(epoch: u64) {
    let _ = ACTIVE.compare_exchange(epoch, 0, Release, Relaxed);
}

// Each metric has one writer. A compare-exchange fences out an old producer
// that was still returning when the control thread prepared the next arm.
fn add(cell: &AtomicU64, epoch: u64, amount: u64) -> bool {
    let old = cell.load(Relaxed);
    if old >> 32 != epoch {
        return false;
    }
    let value = u64::from(old as u32).saturating_add(amount);
    if value > u64::from(u32::MAX) {
        return false;
    }
    cell.compare_exchange(old, (epoch << 32) | value, Relaxed, Relaxed)
        .is_ok()
}

fn cursor(storage: &Storage, epoch: u64) -> Cursor {
    CURSOR.with(|cell| {
        let mut cursor = cell.get();
        if cursor.thread == 0 {
            // SAFETY: this queries the current thread without taking ownership.
            cursor.thread =
                u64::from(unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() });
            cursor.shard = storage.shards.iter().position(|shard| {
                shard.owner.load(Relaxed) == cursor.thread
                    || shard
                        .owner
                        .compare_exchange(0, cursor.thread, Relaxed, Relaxed)
                        .is_ok()
            });
        }
        if cursor.epoch != epoch {
            cursor.epoch = epoch;
            cursor.next = cursor.shard.map_or(0, |index| {
                let mark = storage.shards[index].end.load(Acquire);
                if mark >> 32 == epoch {
                    mark as u32 as usize
                } else {
                    0
                }
            });
        }
        cell.set(cursor);
        cursor
    })
}

impl Storage {
    fn slot(&self, shard: &Shard, ordinal: usize, allocate: bool) -> Option<usize> {
        let page = shard.pages.get(ordinal / PAGE_ROWS)?;
        let tag = page.load(Relaxed);
        let index = if tag != 0 {
            (tag - 1) as usize
        } else if allocate && self.next_page.load(Relaxed) < (RECEIPTS / PAGE_ROWS) as u64 {
            // Only the owning thread uses this page descriptor to allocate.
            let index = self.next_page.fetch_add(1, Relaxed) as usize;
            if index >= RECEIPTS / PAGE_ROWS {
                return None;
            }
            page.store(index as u64 + 1, Relaxed);
            index
        } else {
            return None;
        };
        Some(index * PAGE_ROWS + ordinal % PAGE_ROWS)
    }

    fn observed(&self, ticket: u64, epoch: u64) -> Option<Row> {
        if ticket >> 32 != epoch {
            return None;
        }
        let index = (ticket as u32).checked_sub(1)? as usize;
        self.rows.get(index)?.read(epoch).map(Row::decode)
    }
}

fn publish(storage: &Storage, shard: &Shard, epoch: u64, row: Row) -> Option<u64> {
    CURSOR.with(|cell| {
        let mut cursor = cell.get();
        let index = storage.slot(shard, cursor.next, true)?;
        storage.rows[index].write(epoch, row.encode());
        cursor.next += 1;
        if cursor.next as u64 > shard.occupied.load(Relaxed) {
            shard.occupied.fetch_max(cursor.next as u64, Relaxed);
        }
        shard.end.store((epoch << 32) | cursor.next as u64, Release);
        cell.set(cursor);
        Some((epoch << 32) | (index as u64 + 1))
    })
}

type TapResult = Result<Option<(u64, [u64; 8])>, ()>;
type Tap = fn(&HookArgs<'_>, &Read) -> TapResult;
const STAMP_ONLY: u64 = u64::MAX;

fn stamp_only() -> TapResult {
    Ok(Some((STAMP_ONLY, [0; 8])))
}

#[derive(Clone, Copy)]
struct Probe {
    code: Fingerprint,
    callers: &'static [Fingerprint],
    tap: Option<Tap>,
}

const fn fingerprint(rva: u64, len: usize, hash: u64) -> Fingerprint {
    Fingerprint { rva, len, hash }
}

const fn probe(
    rva: u64,
    len: usize,
    hash: u64,
    callers: &'static [Fingerprint],
    tap: Tap,
) -> Probe {
    Probe {
        code: fingerprint(rva, len, hash),
        callers,
        tap: Some(tap),
    }
}

const fn existing(rva: u64, len: usize, hash: u64) -> Probe {
    Probe {
        code: fingerprint(rva, len, hash),
        callers: &[],
        tap: None,
    }
}

const fn site_index(rva: u64) -> usize {
    let mut index = 0;
    while index < PROBES.len() {
        if PROBES[index].code.rva == rva {
            return index;
        }
        index += 1;
    }
    panic!("unknown proof site");
}

const PROBES: &[Probe] = &[
    reload::LAYOUT_ARGS,
    reload::LAYOUT_DONE,
    reload::DESCRIPTOR_STORED,
    shader::CREATE_ARGS,
    shader::CREATE_DONE,
    order::FORK,
    order::RENDER_BEGIN,
    order::RENDER_END,
    order::COPY_DCB,
    order::COPY_ACB,
    order::COPY_BODY,
    order::SIGNAL_ACB,
    order::SIGNAL_DCB,
    order::WAIT_ONE,
    order::WAIT_TWO,
    order::WALK_ENTRY,
    order::WALK_EXIT,
    order::WALK_DRAW,
    arena::FLIP,
    arena::RESET_ENTRY,
    arena::RESET_DONE,
    arena::ALLOC_ENTRY,
    arena::ALLOC_DONE,
    arena::EOP,
    arena::WAIT_START,
    arena::WAIT_DONE,
    textures::MATERIAL,
    textures::SNAPSHOT_ACB,
    textures::SNAPSHOT_DCB,
    textures::STREAM_A,
    textures::STREAM_B,
    textures::CREATION_0,
    textures::CREATION_1,
    textures::CREATION_2,
    textures::CREATION_3,
    textures::CREATION_4,
    textures::CREATION_5,
    textures::CREATION_6,
    textures::CREATION_7,
    streams::INIT,
    streams::ROOT_PUBLISHED,
    streams::RETIRE,
    streams::REPLACE,
    streams::ROOT_SETTER,
    streams::INDEX_BIND,
    vertex::BIND_ARGS,
    vertex::BIND_DONE,
    vertex::RETIRE,
];
const _: () = assert!(PROBES.len() <= MAX_PROBES);

pub(super) fn site_groups() -> impl Iterator<Item = Sites> {
    PROBES
        .iter()
        .enumerate()
        .filter(|(_, probe)| probe.tap.is_some())
        .map(|(index, probe)| Sites {
            name: GROUP,
            callers: probe.callers,
            hooks: vec![Site {
                code: probe.code,
                abi: Abi::default(),
                handler: Handler::Proof(index),
                optional: true,
            }],
        })
}

struct Read {
    mapping: u64,
    checked: Cell<u64>,
    staging: Cell<u64>,
    writer: Writer,
}

struct Writer {
    storage: &'static Storage,
    shard: &'static Shard,
    site: u64,
    epoch: u64,
    thread: u64,
    start: u64,
    dropped: Cell<u64>,
}

impl Writer {
    fn emit(&self, kind: u64, words: [u64; 8]) -> Option<u64> {
        let row = Row {
            site: self.site,
            start: self.start,
            end: now(),
            thread: self.thread,
            kind,
            words,
        };
        let ticket = publish(self.storage, self.shard, self.epoch, row);
        if ticket.is_none() {
            self.dropped.set(self.dropped.get() + 1);
        }
        ticket
    }
}

impl Read {
    fn new(writer: Writer) -> Self {
        Self {
            mapping: crate::mem::MAP_GEN.load(Acquire),
            checked: Cell::new(0),
            staging: Cell::new(0),
            writer,
        }
    }

    fn copy(&self, address: u64, bytes: &mut [u8], staging: bool) -> Option<()> {
        let count = if staging {
            &self.staging
        } else {
            &self.checked
        };
        count.set(count.get() + bytes.len() as u64);
        crate::mem::copy_checked_walk(address, bytes, self.mapping).ok()
    }

    fn bytes<const N: usize>(&self, address: u64, offset: u64) -> Option<[u8; N]> {
        let mut bytes = [0; N];
        self.copy(address.checked_add(offset)?, &mut bytes, false)?;
        Some(bytes)
    }

    fn q(&self, address: u64, offset: u64) -> Option<u64> {
        self.bytes(address, offset).map(u64::from_le_bytes)
    }

    fn d(&self, address: u64, offset: u64) -> Option<u32> {
        self.bytes(address, offset).map(u32::from_le_bytes)
    }

    fn global(&self, rva: u64) -> Option<u64> {
        self.q(crate::jobidle::image_base(), rva)
    }

    fn return_rva(&self, stack: u64, offset: u64) -> Option<u64> {
        self.q(stack, offset)?
            .checked_sub(crate::jobidle::image_base())
    }

    fn renderer(&self) -> Option<u64> {
        self.global(0x2f65f58).filter(|&renderer| renderer != 0)
    }

    fn generation(&self) -> Option<u64> {
        self.d(self.renderer()?, 0xc).map(u64::from)
    }

    fn cursor(&self, cb: u64) -> Option<u64> {
        let words = self.bytes::<32>(cb, 0)?;
        let [bottom, top, up, down] = std::array::from_fn(|i| {
            u64::from_le_bytes(words[8 * i..8 * i + 8].try_into().unwrap())
        });
        (bottom != 0
            && (bottom | top | up | down) & 3 == 0
            && bottom <= up
            && up <= down
            && down <= top)
            .then(|| up - bottom)
    }
}

pub(super) fn capture(index: usize, args: &HookArgs<'_>) {
    if let Some(tap) = PROBES[index].tap {
        measure(index, args.epoch, |read| tap(args, read));
    }
}

fn measure(
    index: usize,
    epoch: u64,
    tap: impl FnOnce(&Read) -> Result<Option<(u64, [u64; 8])>, ()>,
) {
    let start = now();
    let Some(storage) = STORAGE.get() else { return };
    let cursor = cursor(storage, epoch);
    let Some(shard) = cursor.shard.map(|index| &storage.shards[index]) else {
        storage.no_thread.fetch_add(1, Relaxed);
        storage.drops.fetch_max((epoch << 32) | 1, Relaxed);
        return;
    };
    shard.metric_epoch.store(epoch, Relaxed);
    let metric = &shard.metrics[index];
    let started = add(&metric[0], epoch, 1);
    let read = Read::new(Writer {
        storage,
        shard,
        site: PROBES[index].code.rva,
        epoch,
        thread: cursor.thread,
        start,
        dropped: Cell::new(0),
    });
    let result = tap(&read);
    let outcome = match result {
        Ok(Some((STAMP_ONLY, _))) => 2,
        Ok(Some((kind, words))) => {
            read.writer.emit(kind, words);
            2
        }
        Ok(None) => 3,
        Err(()) => 4,
    };
    let drop_count = read.writer.dropped.get();
    let mut intact = started;
    for (field, value) in [
        (outcome, 1),
        (5, now().saturating_sub(start)),
        (6, read.checked.get()),
        (7, read.staging.get()),
        (8, drop_count),
        (1, 1),
    ] {
        if value != 0 {
            intact &= add(&metric[field], epoch, value);
        }
    }
    if !intact || drop_count != 0 {
        // This flag is conservative when bounds or metrics are incomplete.
        storage.drops.fetch_max((epoch << 32) | 1, Relaxed);
    }
}

pub(in crate::gpu::native_pass) fn cut(epoch: u64, sequence: u64) {
    let Some(storage) = STORAGE.get() else { return };
    if storage.drops.load(Relaxed) >> 32 != epoch {
        return;
    }
    let mut fields = [0; MAX_PROBES * METRIC_WORDS];
    for shard in &storage.shards {
        if shard.metric_epoch.load(Relaxed) != epoch {
            continue;
        }
        for (index, metric) in shard.metrics.iter().take(PROBES.len()).enumerate() {
            for (field, count) in metric.iter().enumerate() {
                let word = count.load(Relaxed);
                if word >> 32 == epoch {
                    fields[index * METRIC_WORDS + field] += u64::from(word as u32);
                }
            }
        }
    }
    storage.cuts[sequence as usize % CUTS].write(sequence, fields);
}

struct Report<'a> {
    out: &'a mut String,
    label: &'a str,
    ticks: Option<(u64, u64)>,
    complete: bool,
    flips: usize,
    issues: [Option<&'static str>; MAX_PROBES],
    issue: Option<&'static str>,
}

impl Report<'_> {
    fn scored(&self, row: Row) -> bool {
        self.ticks
            .is_some_and(|(first, last)| row.start >= first && row.end < last)
    }

    fn require(&mut self, sites: &[u64]) {
        self.issue = sites.iter().find_map(|&site| self.issues[site_index(site)]);
    }

    fn count(&mut self, rule: &str, check: &str, numerator: u64, population: u64, reason: &str) {
        let problem = if self.complete {
            self.issue
        } else {
            Some("incomplete_capture")
        };
        let status = if population != 0 && problem.is_none() {
            "observed"
        } else {
            "undecided"
        };
        let reason = problem.unwrap_or(reason);
        let label = self.label;
        let _ = writeln!(
            self.out,
            "NPASS PROOF label={label} rule={rule} check={check} numerator={numerator} population={population} status={status} reason={reason}"
        );
    }

    fn gap(&mut self, rule: &str, check: &str, observed: u64, reason: &str) {
        let label = self.label;
        let _ = writeln!(
            self.out,
            "NPASS PROOF label={label} rule={rule} check={check} numerator=0 population=0 status=undecided reason={reason} candidates={observed}"
        );
    }
}

#[derive(Default)]
struct Count {
    numerator: u64,
    population: u64,
    first: Option<Row>,
}

impl Count {
    fn observe(&mut self, numerator: bool, row: Row) {
        self.observe_amount(u64::from(numerator), row);
    }

    fn observe_amount(&mut self, numerator: u64, row: Row) {
        self.population += 1;
        if numerator != 0 {
            self.numerator = self.numerator.saturating_add(numerator);
            self.first.get_or_insert(row);
        }
    }

    fn print(&self, report: &mut Report<'_>, rule: &str, check: &str, reason: &str) {
        report.count(rule, check, self.numerator, self.population, reason);
        self.print_first(report, rule, check);
    }

    fn print_first(&self, report: &mut Report<'_>, rule: &str, check: &str) {
        if let Some(row) = self.first {
            let label = report.label;
            let _ = writeln!(
                report.out,
                "NPASS PROOF_FIRST label={label} rule={rule} check={check} rva={:#x} thread={} values={:x?}",
                row.site, row.thread, row.words
            );
        }
    }
}

pub(in crate::gpu::native_pass) fn render(
    out: &mut String,
    label: &str,
    epoch: u64,
    flips: usize,
    edges: Option<(u64, u64, u64, u64)>,
    seal: Option<SealCost>,
) {
    let report_start = now();
    let Some(storage) = STORAGE.get() else { return };
    let cuts = edges.and_then(|(a, b, _, _)| {
        storage.cuts[a as usize % CUTS]
            .read(a)
            .zip(storage.cuts[b as usize % CUTS].read(b))
    });
    let mut complete = cuts.is_some();
    let hz = frequency_hz();
    let mut rows = Vec::new();
    let mut dropped_receipts = storage.no_thread.load(Relaxed);
    for shard in &storage.shards {
        let end = shard.end.load(Acquire);
        if end >> 32 != epoch {
            continue;
        }
        for ordinal in 0..end as u32 as usize {
            if let Some(fields) = storage
                .slot(shard, ordinal, false)
                .and_then(|index| storage.rows[index].read(epoch))
            {
                rows.push(Row::decode(fields));
            } else {
                complete = false;
            }
        }
    }
    for shard in &storage.shards {
        dropped_receipts += shard
            .metrics
            .iter()
            .map(|metric| metric[8].load(Relaxed))
            .filter(|word| word >> 32 == epoch)
            .map(|word| u64::from(word as u32))
            .sum::<u64>();
    }
    rows.sort_unstable_by_key(|row| (row.start, row.end));
    let drop_seen = storage.drops.load(Relaxed) == ((epoch << 32) | 1);
    complete &= storage.no_thread.load(Relaxed) == 0 && (!drop_seen || dropped_receipts != 0);
    let _ = writeln!(
        out,
        "NPASS PROOF_CAPTURE label={label} receipts={} dropped_receipts={dropped_receipts} loss={} threads={THREADS} capacity={RECEIPTS} receipts_per_thread={PER_THREAD}",
        rows.len(),
        u8::from(drop_seen)
    );
    let registry = super::sites::registry();
    let mut issues = [None; MAX_PROBES];
    for (index, probe) in PROBES.iter().enumerate() {
        let rva = probe.code.rva;
        let refused = registry.and_then(|registry| {
            registry
                .refused
                .iter()
                .find(|r| r.group == GROUP && r.rva == rva)
        });
        if let Some(failure) = refused {
            let _ = writeln!(
                out,
                "NPASS READER_INSTALL label={label} group=proof rva={rva:#x} status=refused reason={:?}",
                failure.reason
            );
            issues[index] = Some("site_refused");
        }
        let base = index * METRIC_WORDS;
        let arm_losses = storage.shards.iter().fold([0, 0], |mut totals, shard| {
            for (total, field) in totals.iter_mut().zip([4, 8]) {
                let word = shard.metrics[index][field].load(Relaxed);
                if word >> 32 == epoch {
                    *total += u64::from(word as u32);
                }
            }
            totals
        });
        let [failed, lost] = arm_losses;
        if failed != 0 || lost != 0 {
            issues[index] = Some(if lost != 0 {
                "receipt_capacity"
            } else {
                "title_read_or_identity_loss"
            });
        }
        let metric = cuts.as_ref().and_then(|(first, last)| {
            let delta: [u64; METRIC_WORDS] =
                std::array::from_fn(|i| last[base + i].wrapping_sub(first[base + i]));
            (refused.is_none()
                && hz != 0
                && flips != 0
                && first[base] == first[base + 1]
                && last[base] == last[base + 1]
                && delta[1] == delta[2] + delta[3] + delta[4])
                .then_some(delta)
        });
        if let Some(
            [
                _,
                hits,
                captured,
                declined,
                failed,
                ticks,
                bytes,
                staging,
                lost,
            ],
        ) = metric
        {
            let per_flip = hits as f64 / flips as f64;
            let us = ticks as f64 * 1e6 / hz as f64 / flips as f64;
            let ns = if hits == 0 {
                "unavailable".into()
            } else {
                format!("{:.3}", ticks as f64 * 1e9 / hz as f64 / hits as f64)
            };
            let _ = writeln!(
                out,
                "NPASS COST label={label} group=reader_{rva:x} arm={GROUP} hits={hits} hits_per_flip={per_flip:.3} captured={captured} declined={declined} failed={failed} ns_per_hit={ns} per_flip_us={us:.3} checked_read_bytes={bytes} staging_bytes={staging} lost={lost} coverage=callback"
            );
        } else {
            let reason = if refused.is_some() {
                "site_refused"
            } else {
                "incomplete_cut"
            };
            let _ = writeln!(
                out,
                "NPASS COST label={label} group=reader_{rva:x} arm={GROUP} hits=unavailable hits_per_flip=unavailable captured=unavailable declined=unavailable failed=unavailable ns_per_hit=unavailable per_flip_us=unavailable checked_read_bytes=unavailable staging_bytes=unavailable lost=unavailable reason={reason}"
            );
        }
    }
    let seal_complete = complete && hz != 0 && flips != 0;
    if let Some(seal) = seal.filter(|_| seal_complete) {
        let us = seal.ticks as f64 * 1e6 / hz as f64 / flips as f64;
        let _ = writeln!(
            out,
            "NPASS COST label={label} group=reader_proof_seal status=measured ticks={} hz={hz} per_flip_us={us:.3} comparisons={} dropped_receipts={}",
            seal.ticks, seal.comparisons, seal.dropped_receipts
        );
    } else {
        let _ = writeln!(
            out,
            "NPASS COST label={label} group=reader_proof_seal status=unavailable ticks=unavailable per_flip_us=unavailable comparisons=unavailable dropped_receipts=unavailable reason=incomplete_seal_cut"
        );
    }
    let report = &mut Report {
        out,
        label,
        ticks: edges.map(|(_, _, first, last)| (first, last)),
        complete,
        flips,
        issues,
        issue: None,
    };
    let accepted = accepted::AcceptedRows::join(epoch, report, &rows);
    summarize(report, &rows, accepted.inputs());
    let ticks = now().saturating_sub(report_start);
    let _ = writeln!(
        report.out,
        "NPASS COST label={label} group=reader_proof_report ticks={ticks} hz={hz} coverage=outside_flip"
    );
}

fn summarize(report: &mut Report<'_>, rows: &[Row], inputs: AcceptedInputs<'_>) {
    reload::summarize(report, rows);
    shader::summarize(report, rows);
    order::summarize(report, rows, inputs.order);
    arena::summarize(report, rows, inputs.arena);
    textures::summarize(report, rows);
    streams::summarize(report, rows);
    vertex::summarize(report, rows);
}
