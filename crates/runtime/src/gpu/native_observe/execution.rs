use super::{code, emit, Tag, U};
use std::cell::Cell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::{Acquire, Relaxed, Release}};

#[derive(Clone, Copy)]
pub(in crate::gpu) struct Record {
    pub(in crate::gpu) ordinal: u64,
    pub(in crate::gpu) args: u64,
    pub(in crate::gpu) arg_bytes: u64,
    pub(in crate::gpu) count: u64,
    pub(in crate::gpu) cardinality: u64,
}

impl Record {
    pub(in crate::gpu) const SINGLE: Self = Self { ordinal: 0, args: U, arg_bytes: U, count: U, cardinality: 1 };
}

thread_local! {
    static RECORD: Cell<Record> = const { Cell::new(Record::SINGLE) };
}

pub(in crate::gpu) struct RecordScope(Record);

impl Drop for RecordScope {
    fn drop(&mut self) {
        RECORD.with(|record| record.set(self.0));
    }
}

impl Record {
    pub(in crate::gpu) fn scope(self) -> RecordScope {
        RecordScope(RECORD.with(|record| record.replace(self)))
    }

    pub(in crate::gpu) fn current() -> Self {
        RECORD.with(Cell::get)
    }

    pub(in crate::gpu) fn outcome(self, parent: u64, kind: u64, disposition: u64, group: u64, attempt: u64) -> u64 {
        emit(Tag::Outcome, parent, [kind, disposition, self.ordinal, self.args, self.count, self.cardinality, group, attempt])
    }
}

static ATTEMPTS: AtomicU64 = AtomicU64::new(1);

#[derive(Clone, Copy)]
pub(in crate::gpu) struct BatchEvidence {
    pub(in crate::gpu) attempt: u64,
    parent: u64,
    first: u64,
    members: u64,
    queue: u64,
}

impl BatchEvidence {
    pub(in crate::gpu) fn new(queue: u64) -> Self {
        Self { attempt: ATTEMPTS.fetch_add(1, Relaxed), parent: 0, first: 0, members: 0, queue }
    }

    pub(in crate::gpu) fn evidence(&mut self, row: u64) {
        if self.parent == 0 {
            self.parent = row;
        }
    }

    pub(in crate::gpu) fn member(&mut self, id: u64) {
        if id != 0 {
            self.evidence(id);
            if self.first == 0 {
                self.first = id;
            }
            self.members += 1;
        }
    }

    pub(in crate::gpu) fn emit(self, seq: u64, disposition: u64, result: u64) {
        if self.parent != 0 {
            let _excluded = super::timing::exclude();
            let first = if self.first == 0 { U } else { self.first };
            emit(Tag::Batch, self.parent, [self.attempt, seq, self.queue, disposition, result, first, self.members, U]);
        }
    }

    pub(in crate::gpu) fn note(batch: Option<Self>, seq: u64, disposition: u64, result: u64) {
        if super::history(super::group::LOWER) {
            if let Some(batch) = batch {
                batch.emit(seq, disposition, result);
            }
        }
    }

    pub(in crate::gpu) fn committed_ranges(batch: Option<Self>, seq: u64, ranges: impl Iterator<Item = (u64, u64)>) {
        if super::history(super::group::LOWER) {
            let Some(batch) = batch.filter(|b| b.parent != 0) else { return };
            let _excluded = super::timing::exclude();
            for (base, bytes) in ranges {
                emit(Tag::Sync, batch.parent, [batch.queue, seq, U, U, base, bytes, batch.attempt, code::sync::COMMITTED_WRITE]);
            }
        }
    }

    pub(in crate::gpu) fn submitted(self, seq: u64, ok: bool) {
        let disposition = if ok { code::disposition::SUBMITTED } else { code::disposition::FAILED };
        self.emit(seq, disposition, U);
    }
}

pub(in crate::gpu) fn note_disposition(kind: u64, result: u64) {
    if super::history(super::group::LOWER) {
        disposition(kind, result);
    }
}

pub(in crate::gpu) fn side_effect(opcode: u64, args: &[u64]) {
    let parent = super::current();
    if parent != 0 {
        let _excluded = super::timing::exclude();
        let id = Record::SINGLE.outcome(parent, code::kind::SIDE_EFFECT, code::disposition::OBSERVED, U, U);
        if id != 0 {
            super::words(id, code::words::SITE, &[opcode]);
            super::words(id, code::words::ARGUMENTS, args);
        }
    }
}

pub(in crate::gpu) fn disposition(kind: u64, result: u64) {
    let parent = super::current();
    if parent != 0 {
        let _excluded = super::timing::exclude();
        let id = Record::current().outcome(parent, kind, result, U, U);
        if matches!(kind, code::kind::DRAW | code::kind::DISPATCH) {
            super::timing::member(id, U);
        }
    }
}

// These counters follow the recording thread's actual counter sites. A
// queue's dedicated CP and its pool workers have a fixed source queue.
struct Counter {
    serial: AtomicU64,
    epoch: AtomicU64,
    queue: AtomicU64,
    seed: AtomicU64,
    sites: AtomicU64,
    local: AtomicU64,
    direct: AtomicU64,
    ambiguous: AtomicU64,
}

impl Counter {
    fn new() -> Self {
        Self {
            serial: AtomicU64::new(0), epoch: AtomicU64::new(0), queue: AtomicU64::new(U),
            seed: AtomicU64::new(0), sites: AtomicU64::new(0), local: AtomicU64::new(0),
            direct: AtomicU64::new(0), ambiguous: AtomicU64::new(0),
        }
    }

    fn read(&self, epoch: u64, writer: u64) -> Option<Option<[u64; 8]>> {
        let begin = self.serial.load(Acquire);
        if begin % 2 != 0 {
            return None;
        }
        let e = self.epoch.load(Relaxed);
        let row = [
            writer, self.queue.load(Relaxed), self.seed.load(Relaxed), self.sites.load(Relaxed),
            self.local.load(Relaxed), self.direct.load(Relaxed), self.ambiguous.load(Relaxed), 0,
        ];
        std::sync::atomic::fence(Acquire);
        (self.serial.load(Relaxed) == begin).then_some((e == epoch).then_some(row))
    }
}

struct Writer {
    counters: [Counter; 2],
    logical_serial: [AtomicU64; 2],
    logical: [[AtomicU64; 5]; 2],
}

struct Accounts {
    writers: Box<[Writer]>,
    next: AtomicUsize,
    overflow: AtomicU64,
}

static ACCOUNTS: OnceLock<Accounts> = OnceLock::new();

pub(super) fn init_accounts() {
    ACCOUNTS.get_or_init(|| Accounts {
        writers: (0..super::WRITERS).map(|_| Writer {
            counters: std::array::from_fn(|_| Counter::new()),
            logical_serial: std::array::from_fn(|_| AtomicU64::new(0)),
            logical: std::array::from_fn(|_| std::array::from_fn(|_| AtomicU64::new(0))),
        }).collect(),
        next: AtomicUsize::new(0),
        overflow: AtomicU64::new(0),
    });
}

thread_local! {
    static ACCOUNT_WRITER: Cell<usize> = const { Cell::new(usize::MAX) };
    static STATUS: std::cell::RefCell<Option<[Option<CounterSnapshot>; 2]>> = const { std::cell::RefCell::new(None) };
}

fn writer() -> Option<&'static Writer> {
    let a = ACCOUNTS.get()?;
    ACCOUNT_WRITER.with(|slot| {
        let mut index = slot.get();
        if index == usize::MAX {
            index = a.next.fetch_add(1, Relaxed);
            slot.set(index);
            if index >= a.writers.len() {
                a.overflow.fetch_add(1, Relaxed);
            }
        }
        a.writers.get(index)
    })
}

fn source_queue() -> u64 {
    super::lower::Origin::current().map_or(U, |origin| origin.queue())
}

pub(in crate::gpu) struct CounterUpdate {
    entry: &'static Counter,
    serial: u64,
}

pub(in crate::gpu) fn counter_update(kind: usize, prior: u64) -> Option<CounterUpdate> {
    let writer = writer()?;
    let c = &writer.counters[kind];
    let serial = c.serial.load(Relaxed);
    c.serial.store(serial + 1, Relaxed);
    std::sync::atomic::fence(Release);
    let epoch = u64::from(super::history_epoch());
    let queue = source_queue();
    if c.epoch.load(Relaxed) != epoch {
        c.epoch.store(epoch, Relaxed);
        c.queue.store(queue, Relaxed);
        c.seed.store(prior, Relaxed);
        c.sites.store(0, Relaxed);
        c.local.store(prior, Relaxed);
        c.direct.store(0, Relaxed);
        c.ambiguous.store(0, Relaxed);
    }
    if queue == U || c.queue.load(Relaxed) != queue || c.local.load(Relaxed) != prior {
        c.ambiguous.store(1, Relaxed);
    }
    Some(CounterUpdate { entry: c, serial })
}

impl CounterUpdate {
    pub(in crate::gpu) fn finish(self, sites: u64, local: u64, direct: u64) {
        let c = self.entry;
        c.sites.store(c.sites.load(Relaxed) + sites, Relaxed);
        c.local.store(local, Relaxed);
        c.direct.store(c.direct.load(Relaxed) + direct, Relaxed);
        c.serial.store(self.serial + 2, Release);
    }
}

pub(in crate::gpu) fn logical(kind: u64, implementation: u64, calls: u64) {
    if kind > code::kind::DISPATCH || !super::history(super::group::LOWER) {
        return;
    }
    let Some(writer) = writer() else { return };
    let index = kind as usize;
    let serial = &writer.logical_serial[index];
    let begin = serial.load(Relaxed);
    serial.store(begin + 1, Relaxed);
    std::sync::atomic::fence(Release);
    let row = &writer.logical[index];
    row[0].fetch_add(1, Relaxed);
    if calls != U {
        row[1].fetch_add(calls, Relaxed);
    }
    if implementation == code::implementation::FILL || implementation == code::implementation::CLEAR {
        row[2].fetch_add(1, Relaxed);
    }
    if implementation == code::implementation::RUN_OPEN || implementation == code::implementation::APPEND {
        row[3].fetch_add(1, Relaxed);
    }
    if source_queue() == U || calls == U {
        row[4].fetch_add(1, Relaxed);
    }
    serial.store(begin + 2, Release);
}

pub(super) struct CounterSnapshot {
    pub(super) rows: Vec<[u64; 8]>,
    pub(super) logical: Vec<[u64; 6]>,
    pub(super) precise: bool,
}

fn snapshot(kind: usize, epoch: u64) -> CounterSnapshot {
    let a = ACCOUNTS.get().unwrap();
    let mut result = CounterSnapshot { rows: Vec::new(), logical: Vec::new(), precise: a.overflow.load(Acquire) == 0 };
    for (writer, entry) in a.writers.iter().enumerate() {
        match entry.counters[kind].read(epoch, writer as u64) {
            Some(Some(row)) => result.rows.push(row),
            Some(None) => {}
            None => result.precise = false,
        }
        let serial = &entry.logical_serial[kind];
        let begin = serial.load(Acquire);
        let [total, calls, replaced, grouped, unknown] = std::array::from_fn(|i| entry.logical[kind][i].load(Relaxed));
        std::sync::atomic::fence(Acquire);
        result.precise &= begin % 2 == 0 && serial.load(Relaxed) == begin;
        if total != 0 {
            result.logical.push([writer as u64, total, calls, replaced, grouped, unknown]);
        }
    }
    result
}

fn projection(rows: &[[u64; 8]]) -> Vec<(u64, i128)> {
    rows.iter().filter_map(|row| {
        let published = i128::from(row[2]) + i128::from(row[3]) - i128::from(row[4]);
        (published != 0).then_some((row[0], published))
    }).collect()
}

pub(super) fn prepare_status() {
    STATUS.with(|slot| slot.replace(Some([None, None])));
}

pub(super) fn take_status() -> [Option<CounterSnapshot>; 2] {
    STATUS.with(|slot| slot.take().unwrap_or_default())
}

pub(in crate::gpu) fn status_counter(kind: usize, counter: &AtomicU64) -> u64 {
    if !super::history(super::group::LOWER) {
        return counter.load(Relaxed);
    }
    STATUS.with(|slot| {
        let mut slot = slot.borrow_mut();
        let Some(record) = slot.as_mut() else { return counter.load(Relaxed) };
        let epoch = u64::from(super::history_epoch());
        let mut before = snapshot(kind, epoch);
        let value = counter.load(Relaxed);
        let after = snapshot(kind, epoch);
        before.precise &= after.precise && projection(&before.rows) == projection(&after.rows)
            && before.logical == after.logical;
        record[kind] = Some(before);
        value
    })
}
