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

// Keep one publication group per writer and counter kind. Queue balances
// move together when the original writer flushes its local counter.
pub(super) const SOURCE_SLOTS: usize = 8;

struct Source {
    queue: AtomicU64,
    seed: AtomicU64,
    sites: AtomicU64,
    pending: AtomicU64,
    direct: AtomicU64,
}

impl Source {
    fn new() -> Self {
        Self {
            queue: AtomicU64::new(U), seed: AtomicU64::new(0), sites: AtomicU64::new(0),
            pending: AtomicU64::new(0), direct: AtomicU64::new(0),
        }
    }

    fn clear(&self) {
        self.queue.store(U, Relaxed);
        for value in [&self.seed, &self.sites, &self.pending, &self.direct] {
            value.store(0, Relaxed);
        }
    }
}

struct Counter {
    serial: AtomicU64,
    epoch: AtomicU64,
    used: AtomicUsize,
    pending: AtomicU64,
    unowned: Source,
    sources: [Source; SOURCE_SLOTS],
    ambiguous: AtomicU64,
}

impl Counter {
    fn new() -> Self {
        Self {
            serial: AtomicU64::new(0), epoch: AtomicU64::new(0), used: AtomicUsize::new(0),
            pending: AtomicU64::new(0), unowned: Source::new(),
            sources: std::array::from_fn(|_| Source::new()), ambiguous: AtomicU64::new(0),
        }
    }

    fn sources(&self) -> &[Source] {
        &self.sources[..self.used.load(Relaxed)]
    }

    fn source(&self, queue: u64) -> &Source {
        if queue != U {
            if let Some(source) = self.sources().iter().find(|s| s.queue.load(Relaxed) == queue) {
                return source;
            }
            let used = self.used.load(Relaxed);
            if let Some(source) = self.sources.get(used) {
                source.queue.store(queue, Relaxed);
                self.used.store(used + 1, Relaxed);
                return source;
            }
            self.ambiguous.store(1, Relaxed);
        }
        &self.unowned
    }

    fn read(&self, epoch: u64, writer: u64, rows: &mut Vec<[u64; 8]>) -> bool {
        let begin = self.serial.load(Acquire);
        if begin % 2 != 0 {
            return false;
        }
        let mark = rows.len();
        if self.epoch.load(Relaxed) == epoch {
            let ambiguous = self.ambiguous.load(Relaxed);
            for s in self.sources().iter().chain([&self.unowned]) {
                let row = [
                    writer, s.queue.load(Relaxed), s.seed.load(Relaxed), s.sites.load(Relaxed),
                    s.pending.load(Relaxed), s.direct.load(Relaxed), ambiguous, 0,
                ];
                if row[1] != U || row[2..7] != [0; 5] {
                    rows.push(row);
                }
            }
        }
        std::sync::atomic::fence(Acquire);
        if self.serial.load(Relaxed) != begin {
            rows.truncate(mark);
            return false;
        }
        true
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

pub(super) fn account_bytes() -> usize {
    std::mem::size_of::<Writer>() * super::WRITERS
}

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

pub(in crate::gpu) enum CounterSite {
    Local,
    Direct,
    Flush,
}

pub(in crate::gpu) struct CounterUpdate<'a> {
    entry: &'a Counter,
    serial: u64,
    source: Option<&'a Source>,
    site: CounterSite,
}

pub(in crate::gpu) fn counter_update(kind: usize, prior: u64, site: CounterSite) -> Option<CounterUpdate<'static>> {
    let c = &writer()?.counters[kind];
    Some(begin_counter(c, u64::from(super::history_epoch()), prior, site, source_queue))
}

fn begin_counter(c: &Counter, epoch: u64, prior: u64, site: CounterSite, queue: impl FnOnce() -> u64) -> CounterUpdate<'_> {
    let serial = c.serial.load(Relaxed);
    c.serial.store(serial + 1, Relaxed);
    std::sync::atomic::fence(Release);
    if c.epoch.load(Relaxed) != epoch {
        for s in c.sources() {
            s.clear();
        }
        c.used.store(0, Relaxed);
        c.unowned.clear();
        c.unowned.seed.store(prior, Relaxed);
        c.unowned.pending.store(prior, Relaxed);
        c.pending.store(prior, Relaxed);
        c.ambiguous.store(0, Relaxed);
        c.epoch.store(epoch, Relaxed);
    }
    if c.pending.load(Relaxed) != prior {
        c.ambiguous.store(1, Relaxed);
    }
    let source = match site {
        CounterSite::Flush => None,
        CounterSite::Local | CounterSite::Direct => Some(c.source(queue())),
    };
    CounterUpdate { entry: c, serial, source, site }
}

impl CounterUpdate<'_> {
    pub(in crate::gpu) fn finish(self, increment: u64) {
        let c = self.entry;
        if let Some(s) = self.source {
            s.sites.store(s.sites.load(Relaxed) + increment, Relaxed);
            match self.site {
                CounterSite::Direct => s.direct.store(s.direct.load(Relaxed) + increment, Relaxed),
                CounterSite::Local => {
                    s.pending.store(s.pending.load(Relaxed) + increment, Relaxed);
                    c.pending.store(c.pending.load(Relaxed) + increment, Relaxed);
                }
                CounterSite::Flush => unreachable!(),
            }
        } else {
            for s in c.sources().iter().chain([&c.unowned]) {
                s.pending.store(0, Relaxed);
            }
            c.pending.store(0, Relaxed);
        }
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
        result.precise &= entry.counters[kind].read(epoch, writer as u64, &mut result.rows);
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

fn projection(rows: &[[u64; 8]]) -> Vec<((u64, u64), i128)> {
    rows.iter().filter_map(|row| {
        let published = i128::from(row[2]) + i128::from(row[3]) - i128::from(row[4]);
        (published != 0).then_some(((row[0], row[1]), published))
    }).collect()
}

pub(super) fn prepare_status() {
    STATUS.with(|slot| slot.replace(Some([None, None])));
}

pub(super) fn take_status() -> [Option<CounterSnapshot>; 2] {
    STATUS.with(|slot| slot.take().unwrap_or_default())
}

pub(in crate::gpu) fn status_counter(kind: usize, counter: &AtomicU64) -> u64 {
    if !super::enabled(super::group::LOWER) {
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

#[cfg(test)]
mod source_tests {
    use super::*;

    #[test]
    fn flush_publishes_the_original_sources_without_consulting_tls() {
        let counter = Counter::new();
        begin_counter(&counter, 1, 0, CounterSite::Local, || 0x50).finish(3);
        begin_counter(&counter, 1, 3, CounterSite::Local, || 0x51).finish(2);
        let mut before = Vec::new();
        assert!(counter.read(1, 0, &mut before));
        assert_eq!(before.iter().map(|r| (r[1], r[4])).collect::<Vec<_>>(), [(0x50, 3), (0x51, 2)]);

        begin_counter(&counter, 1, 5, CounterSite::Flush, || panic!("flush queried the current source")).finish(0);
        let mut after = Vec::new();
        assert!(counter.read(1, 0, &mut after));
        assert_eq!(projection(&after), [((0, 0x50), 3), ((0, 0x51), 2)]);
        assert!(after.iter().all(|r| r[4] == 0));
    }
}
