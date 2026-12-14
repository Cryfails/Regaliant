//! Observations for the round 10 deciding counters. No result feeds a FIELD. The deciding G6 and G7 checks of
//! `stream.selection` are joined into one result for the stream gate (`super::streams`), which only refuses
//! or admits a receipt that carries its own read.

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
    /// A native shadow window's arm and close cuts, apart from the acceptance clock's ring, tagged by epoch.
    shadow_cuts: [MeasurementSlot<{ MAX_PROBES * METRIC_WORDS }>; 2],
    /// Each shadow cut's tick and native graphics flip.
    shadow_marks: [MeasurementSlot<2>; 2],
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
        shadow_cuts: std::array::from_fn(|_| MeasurementSlot::new()),
        shadow_marks: std::array::from_fn(|_| MeasurementSlot::new()),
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
    let slot = &ARM_MAPS[epoch as usize % ARM_MAPS.len()];
    slot[1].store(crate::mem::MAP_GEN.load(Acquire), Relaxed);
    slot[0].store(epoch, Release);
    super::streams::note_proof_armed(epoch);
    ACTIVE.store(epoch, Release);
}

/// The mapping generation each recent epoch was armed under, so a report is joined under its own mapping.
static ARM_MAPS: [[AtomicU64; 2]; 8] = [const { [const { AtomicU64::new(0) }; 2] }; 8];

fn armed_mapping(epoch: u64) -> Option<u64> {
    let slot = &ARM_MAPS[epoch as usize % ARM_MAPS.len()];
    (epoch != 0 && slot[0].load(Acquire) == epoch).then(|| slot[1].load(Relaxed))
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
    super::streams::note_proof_armed(0);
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
        if stream_row_breaks(&row) {
            super::streams::note_proof_broken(self.epoch);
        }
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
    let stream_site = STREAM_SITES.contains(&PROBES[index].code.rva);
    let Some(shard) = cursor.shard.map(|index| &storage.shards[index]) else {
        storage.no_thread.fetch_add(1, Relaxed);
        storage.drops.fetch_max((epoch << 32) | 1, Relaxed);
        if stream_site {
            super::streams::note_proof_broken(epoch);
        }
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
    // A stream probe that failed its reads or lost a row leaves a hole in this window's G6 and G7.
    if stream_site && (outcome == 4 || !intact || drop_count != 0) {
        super::streams::note_proof_broken(epoch);
    }
}

/// The stream probes whose rows decide G6 and G7.
const STREAM_SITES: [u64; 6] = [
    streams::INIT.code.rva,
    streams::ROOT_PUBLISHED.code.rva,
    streams::RETIRE.code.rva,
    streams::REPLACE.code.rva,
    streams::ROOT_SETTER.code.rva,
    streams::INDEX_BIND.code.rva,
];

/// One live stream row against the rule `streams::summarize` scores it with: the walk Init's buffered part
/// or differing table, a plain published item whose rule differs, a root call that is not `VALID` (null, Init
/// unseen, stale, ineligible) or has a differing alias or ordinary index, and an index bind in the compacted
/// range, without its root, or with an ordinary base that differs. `the_live_stream_rule_matches_the_summary`
/// holds the two to the same rows.
fn stream_row_breaks(row: &Row) -> bool {
    let [w0, w1, w2, w3, w4, _, w6, _] = row.words;
    match row.site {
        site if site == STREAM_SITES[0] => w2 != 0 || w1 != w3,
        site if site == STREAM_SITES[1] => row.kind & 1 == 0 && (row.kind & 2 != 0 || w3 != w4),
        site if site == STREAM_SITES[4] => row.kind != 0 || w6 & 1 != 0 || w6 & 6 == 6,
        site if site == STREAM_SITES[5] => row.kind & 5 != 0 || (row.kind & 2 != 0 && w0 != w4),
        _ => false,
    }
}

pub(in crate::gpu::native_pass) fn cut(epoch: u64, sequence: u64) {
    let Some(storage) = STORAGE.get() else { return };
    if let Some(fields) = metric_sums(storage, epoch) {
        storage.cuts[sequence as usize % CUTS].write(sequence, fields);
    }
}

/// A native shadow window's cut (`report::shadow_arm` once this lane is armed and before the readers publish
/// their gates, `shadow_close` before they stop). It sums only this lane's title hook counters, stamps the tick
/// and the native graphics flip given, and never reads or writes the acceptance clock's ring. A lane not armed
/// for `epoch` writes nothing, so its window stays incomplete.
pub(in crate::gpu::native_pass) fn shadow_cut(epoch: u64, close: bool, flip: u64) {
    let Some(storage) = STORAGE.get() else { return };
    if epoch == 0 || active() != epoch {
        return;
    }
    let tick = now();
    if let Some(fields) = metric_sums(storage, epoch) {
        let slot = usize::from(close);
        storage.shadow_cuts[slot].write(epoch, fields);
        storage.shadow_marks[slot].write(epoch, [tick, flip]);
    }
}

/// The scored ticks and flips of a shadow window: both cuts of its own epoch, in order, over at least one flip.
fn shadow_bounds(open: Option<[u64; 2]>, close: Option<[u64; 2]>) -> Option<((u64, u64), usize)> {
    let ([first_tick, first_flip], [last_tick, last_flip]) = open.zip(close)?;
    (first_tick < last_tick && first_flip < last_flip)
        .then(|| ((first_tick, last_tick), (last_flip - first_flip) as usize))
}

fn metric_sums(storage: &Storage, epoch: u64) -> Option<[u64; MAX_PROBES * METRIC_WORDS]> {
    if storage.drops.load(Relaxed) >> 32 != epoch {
        return None;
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
    Some(fields)
}

struct Report<'a> {
    out: &'a mut String,
    label: &'a str,
    ticks: Option<(u64, u64)>,
    complete: bool,
    flips: usize,
    issues: [Option<&'static str>; MAX_PROBES],
    issue: Option<&'static str>,
    stream: StreamJoin,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Expect {
    /// A violation count: it passes only observed and zero.
    Zero,
    /// A census: it passes only observed.
    Observed,
}

/// The deciding checks of `stream.selection`, as `streams::summarize` prints them. Each must print once.
const STREAM_CHECKS: [(&str, &str, Expect); 14] = [
    ("G6", "init_buffered_part", Expect::Zero),
    ("G6", "init_table_differs", Expect::Zero),
    ("G6", "ordinary_init_plain_rule_differs", Expect::Zero),
    ("G6", "root_table_null", Expect::Zero),
    ("G6", "root_init_unseen", Expect::Zero),
    ("G6", "stale_geometry_table", Expect::Zero),
    ("G6", "root_plain_rule_unproved", Expect::Zero),
    ("G6", "position_alias_differs", Expect::Zero),
    ("G6", "ordinary_index_descriptor_differs", Expect::Zero),
    ("G7", "bind_in_compacted_range", Expect::Zero),
    ("G7", "bind_root_unseen", Expect::Zero),
    ("G7", "ordinary_bound_base_differs", Expect::Zero),
    ("G7", "ordinary_binds", Expect::Observed),
    ("G6", "table_retirements", Expect::Observed),
];

#[derive(Clone, Copy)]
struct Printed {
    numerator: u64,
    observed: bool,
}

#[derive(Default)]
struct StreamJoin {
    printed: [Option<Printed>; STREAM_CHECKS.len()],
    twice: bool,
}

impl StreamJoin {
    fn record(&mut self, rule: &str, check: &str, numerator: u64, observed: bool) {
        if let Some(at) = STREAM_CHECKS.iter().position(|&(r, c, _)| r == rule && c == check) {
            self.twice |= self.printed[at].is_some();
            self.printed[at] = Some(Printed { numerator, observed });
        }
    }

    /// The report's result and the check that decided it. A violation counted by real rows decides even when
    /// its check is undecided; proved needs every check printed once, observed, and every violation count zero.
    fn outcome(&self) -> (super::streams::ProofOutcome, &'static str) {
        use super::streams::ProofOutcome::{Proved, Unavailable, Violations};
        let checks = STREAM_CHECKS.iter().zip(&self.printed);
        for (&(_, check, expect), printed) in checks.clone() {
            if expect == Expect::Zero && printed.is_some_and(|printed| printed.numerator != 0) {
                return (Violations, check);
            }
        }
        if self.twice {
            return (Unavailable, "check_printed_twice");
        }
        for (&(_, check, _), printed) in checks {
            if !printed.is_some_and(|printed| printed.observed) {
                return (Unavailable, check);
            }
        }
        (Proved, "none")
    }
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
        self.stream.record(rule, check, numerator, status == "observed");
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
    let ticks = edges.map(|(_, _, first, last)| (first, last));
    render_window(out, storage, label, epoch, flips, ticks, cuts, seal, true, report_start);
}

/// The proof report of a native shadow window (`report::shadow_close`), bounded by its own two cuts on the
/// native graphics flips. The shadow arms no order book, so the accepted join is not taken: its order and arena
/// inputs stay refused, never an unarmed book read as a complete one. A missing cut stays incomplete.
pub(in crate::gpu::native_pass) fn render_shadow(out: &mut String, label: &str, epoch: u64) {
    let report_start = now();
    let Some(storage) = STORAGE.get() else {
        let _ = writeln!(out, "NPASS PROOF_GAP label={label} epoch={epoch} lane=proof reason=proof_storage_missing");
        return;
    };
    let marks = storage.shadow_marks.each_ref().map(|slot| slot.read(epoch));
    let bounds = shadow_bounds(marks[0], marks[1]);
    let cuts = bounds.and_then(|_| storage.shadow_cuts[0].read(epoch).zip(storage.shadow_cuts[1].read(epoch)));
    let [open, close] = marks.map(|mark| mark.map_or_else(|| "missing".to_owned(), |[_, flip]| flip.to_string()));
    let _ = writeln!(
        out,
        "NPASS PROOF_WINDOW label={label} epoch={epoch} clock=native_gfx_flips open_flip={open} close_flip={close} cuts={} accepted_join=refused reason=order_book_unarmed_in_shadow",
        if cuts.is_some() { "complete" } else { "incomplete" },
    );
    let (ticks, flips) = bounds.map_or((None, 0), |(ticks, flips)| (Some(ticks), flips));
    render_window(out, storage, label, epoch, flips, ticks, cuts, None, false, report_start);
}

#[allow(clippy::too_many_arguments)]
fn render_window(
    out: &mut String,
    storage: &Storage,
    label: &str,
    epoch: u64,
    flips: usize,
    ticks: Option<(u64, u64)>,
    cuts: Option<([u64; MAX_PROBES * METRIC_WORDS], [u64; MAX_PROBES * METRIC_WORDS])>,
    seal: Option<SealCost>,
    accepted_join: bool,
    report_start: u64,
) {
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
        // A shadow window seals nothing, so its seal cost is absent rather than an incomplete cut.
        let reason = if accepted_join { "incomplete_seal_cut" } else { "no_seal_in_shadow" };
        let _ = writeln!(
            out,
            "NPASS COST label={label} group=reader_proof_seal status=unavailable ticks=unavailable per_flip_us=unavailable comparisons=unavailable dropped_receipts=unavailable reason={reason}"
        );
    }
    let report = &mut Report {
        out,
        label,
        ticks,
        complete,
        flips,
        issues,
        issue: None,
        stream: StreamJoin::default(),
    };
    let accepted = accepted_join.then(|| accepted::AcceptedRows::join(epoch, report, &rows));
    summarize(report, &rows, accepted.as_ref().map_or_else(AcceptedInputs::default, accepted::AcceptedRows::inputs));
    join_streams(report, epoch, armed_mapping(epoch), crate::mem::MAP_GEN.load(Acquire));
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

/// The printed G6 and G7 checks of this report, joined into the stream gate's result. A proved report must
/// have been armed and joined under the same mapping generation.
fn join_streams(report: &mut Report<'_>, epoch: u64, armed: Option<u64>, mapping: u64) {
    use super::streams::ProofOutcome::{Proved, Unavailable, Violations};
    let decided = decide_streams(report.stream.outcome(), armed, mapping);
    let (outcome, check) = refuse_live_break(decided, super::streams::proof_broken(epoch));
    let status = match outcome {
        Proved => "proved",
        Violations => "violations",
        Unavailable => "unavailable",
    };
    let label = report.label;
    let _ = writeln!(
        report.out,
        "NPASS PROOF_JOIN label={label} field=stream.selection rules=G6,G7 status={status} check={check}"
    );
    super::streams::note_walk_proof(epoch, outcome, armed.unwrap_or(mapping));
}

fn decide_streams(
    decided: (super::streams::ProofOutcome, &'static str), armed: Option<u64>, mapping: u64,
) -> (super::streams::ProofOutcome, &'static str) {
    use super::streams::ProofOutcome::{Proved, Unavailable};
    match (decided, armed) {
        ((Proved, _), None) => (Unavailable, "mapping_unrecorded"),
        ((Proved, _), Some(at)) if at != mapping => (Unavailable, "mapping_changed"),
        (decided, _) => decided,
    }
}

/// A report never proves a window whose own live proof rows broke a rule or left a hole, even where the break
/// fell outside its scored ticks (a shadow window's rows between its close cut and the readers' stop).
fn refuse_live_break(
    decided: (super::streams::ProofOutcome, &'static str), broken: bool,
) -> (super::streams::ProofOutcome, &'static str) {
    use super::streams::ProofOutcome::{Proved, Unavailable};
    match decided {
        (Proved, _) if broken => (Unavailable, "live_violation_or_hole"),
        decided => decided,
    }
}

#[cfg(test)]
mod stream_join_tests {
    use super::super::streams::ProofOutcome::{self, Proved, Unavailable, Violations};
    use super::*;

    fn report<'a>(out: &'a mut String, complete: bool) -> Report<'a> {
        Report {
            out,
            label: "T",
            ticks: Some((0, u64::MAX)),
            complete,
            flips: 4,
            issues: [None; MAX_PROBES],
            issue: None,
            stream: StreamJoin::default(),
        }
    }

    fn row(site: u64, kind: u64, words: [u64; 8]) -> Row {
        Row { site, start: 1, end: 2, thread: 7, kind, words }
    }

    /// Rows that give every deciding check a population and no violation: a plain Init, an ordinary
    /// published item, a retirement, a valid ordinary root call and its ordinary index bind on the original base.
    fn clean_rows() -> Vec<Row> {
        let [init, publish, retire, _, root, index] = STREAM_SITES;
        vec![
            row(init, 0, [0x10, 0x30, 0, 0x30, 0x40, 0x50, 0x60, 0x70]),
            row(publish, 0, [0x80, 0x40, 0x50, 0x30, 0x30, 0, 1, 0x60]),
            row(retire, 0, [0x90, 0x20, 0x30, 0xac3405, 0, 0, 0, 0]),
            row(root, 0, [0x80, 0x30, 0x60, 1, 2, 3, 4, 0x8000]),
            row(index, 2, [0x8000, 300, 0x1_0000_0000, 0x60, 0x8000, 3, 2, 0x55]),
        ]
    }

    fn summarized(rows: &[Row], complete: bool) -> (ProofOutcome, &'static str) {
        let mut out = String::new();
        let mut report = report(&mut out, complete);
        streams::summarize(&mut report, rows);
        report.stream.outcome()
    }

    #[test]
    fn a_clean_complete_stream_population_proves_and_each_break_refuses() {
        let rows = clean_rows();
        assert!(rows.iter().all(|row| !stream_row_breaks(row)));
        assert_eq!(summarized(&rows, true), (Proved, "none"));
        // The same rows from an incomplete capture decide nothing.
        assert_eq!(summarized(&rows, false).0, Unavailable);
        // A missing population (no index bind seen) is unavailable, never zero violations.
        assert_eq!(summarized(&rows[..4], true), (Unavailable, "bind_in_compacted_range"));
        // One break of each live rule: the summary counts a violation and the live rule marks the row.
        let [init, publish, _, _, root, index] = STREAM_SITES;
        for (at, broken) in [
            (0, row(init, 0, [0x10, 0x30, 0x1000, 0x30, 0x40, 0x50, 0x60, 0x70])),
            (0, row(init, 0, [0x10, 0x30, 0, 0x38, 0x40, 0x50, 0x60, 0x70])),
            (1, row(publish, 2, [0x80, 0x40, 0x50, 0x30, 0x30, 0, 1, 0x60])),
            (1, row(publish, 0, [0x80, 0x40, 0x50, 0x30, 0x38, 0, 1, 0x60])),
            (3, row(root, 1, [0x80, 0, 0x60, 1, 2, 3, 0, 0])),
            (3, row(root, 2, [0x80, 0x30, 0x60, 0, 2, 3, 0, 0])),
            (3, row(root, 3, [0x80, 0x30, 0x60, 1, 2, 3, 0, 0])),
            (3, row(root, 4, [0x80, 0x30, 0x60, 1, 2, 3, 0, 0])),
            (3, row(root, 0, [0x80, 0x30, 0x60, 1, 2, 3, 5, 0x8000])),
            (3, row(root, 0, [0x80, 0x30, 0x60, 1, 2, 3, 6, 0x8000])),
            (4, row(index, 3, [0x1_0000_0010, 300, 0x1_0000_0000, 0x60, 0x8000, 3, 2, 0x55])),
            (4, row(index, 4, [0x8000, 300, 0x1_0000_0000, 0x60, 0, 3, 2, 0x55])),
            (4, row(index, 2, [0x9000, 300, 0x1_0000_0000, 0x60, 0x8000, 3, 2, 0x55])),
        ] {
            assert!(stream_row_breaks(&broken), "{broken:x?}");
            let mut rows = clean_rows();
            rows[at] = broken;
            assert_eq!(summarized(&rows, true).0, Violations, "{broken:x?}");
        }
        // An alternate published item and a retirement are not violations of either rule.
        let alternate = row(publish, 1, [0x80, 0x40, 0x50, 0x30, 0x38, 0, 1, 0x60]);
        assert!(!stream_row_breaks(&alternate));
    }

    #[test]
    fn a_check_printed_twice_or_a_moved_mapping_is_unavailable() {
        let mut join = StreamJoin::default();
        for &(rule, check, _) in &STREAM_CHECKS {
            join.record(rule, check, 0, true);
        }
        assert_eq!(join.outcome(), (Proved, "none"));
        // Another field's G6 check is not one of these.
        join.record("G6", "vs_generations_joined", 5, true);
        assert_eq!(join.outcome(), (Proved, "none"));
        assert_eq!(decide_streams(join.outcome(), Some(3), 3), (Proved, "none"));
        assert_eq!(decide_streams(join.outcome(), Some(3), 4), (Unavailable, "mapping_changed"));
        assert_eq!(decide_streams(join.outcome(), None, 3), (Unavailable, "mapping_unrecorded"));
        // A census may be any number; a violation count may not.
        join.record("G7", "ordinary_binds", 9, true);
        assert_eq!(join.outcome(), (Unavailable, "check_printed_twice"));
        let mut join = StreamJoin::default();
        for &(rule, check, _) in &STREAM_CHECKS {
            join.record(rule, check, u64::from(check == "root_init_unseen"), check != "root_init_unseen");
        }
        // A counted violation decides even where its check is undecided, and violations survive any mapping.
        assert_eq!(join.outcome(), (Violations, "root_init_unseen"));
        assert_eq!(decide_streams(join.outcome(), None, 3), (Violations, "root_init_unseen"));
    }

    #[test]
    fn a_shadow_window_scores_only_between_its_own_two_ordered_cuts() {
        // Positive: both cuts, ticks and native flips advancing, bound the scored rows and give the flip count.
        assert_eq!(shadow_bounds(Some([100, 11]), Some([900, 140])), Some(((100, 900), 129)));
        // Negative: a missing cut, a tick or flip that did not advance, or a reversed pair scores nothing.
        assert_eq!(shadow_bounds(None, Some([900, 140])), None);
        assert_eq!(shadow_bounds(Some([100, 11]), None), None);
        assert_eq!(shadow_bounds(Some([100, 11]), Some([100, 140])), None);
        assert_eq!(shadow_bounds(Some([100, 11]), Some([900, 11])), None);
        assert_eq!(shadow_bounds(Some([900, 140]), Some([100, 11])), None);
        // A clean population inside the bounds proves; the same rows outside them are not this window's.
        let mut out = String::new();
        let mut inside = report(&mut out, true);
        inside.ticks = Some((1, 3));
        streams::summarize(&mut inside, &clean_rows());
        assert_eq!(inside.stream.outcome(), (Proved, "none"));
        let mut out = String::new();
        let mut outside = report(&mut out, true);
        outside.ticks = Some((2, 3));
        streams::summarize(&mut outside, &clean_rows());
        assert_eq!(outside.stream.outcome().0, Unavailable);
    }

    #[test]
    fn a_live_break_of_its_own_window_refuses_a_proved_report() {
        assert_eq!(refuse_live_break((Proved, "none"), false), (Proved, "none"));
        assert_eq!(refuse_live_break((Proved, "none"), true), (Unavailable, "live_violation_or_hole"));
        // A report that did not prove keeps its own result and check.
        assert_eq!(refuse_live_break((Violations, "root_init_unseen"), true), (Violations, "root_init_unseen"));
        assert_eq!(refuse_live_break((Unavailable, "mapping_changed"), false), (Unavailable, "mapping_changed"));
    }

    #[test]
    fn the_shadow_report_takes_no_acceptance_clock_or_accepted_join() {
        let source = include_str!("proof.rs");
        let body = source.split_once("fn render_shadow(").unwrap().1.split_once("fn render_window(").unwrap().0;
        for needle in ["storage.cuts[", "accepted_sequence", "seal_cost", "AcceptedRows", ", true, report_start"] {
            assert!(!body.contains(needle), "the shadow report reaches {needle}");
        }
        // Positive: it reads its own epoch's shadow slots and refuses the accepted join by name.
        assert!(body.contains("storage.shadow_marks") && body.contains("storage.shadow_cuts"));
        assert!(body.contains("accepted_join=refused") && body.contains(", false, report_start"));
    }
}
