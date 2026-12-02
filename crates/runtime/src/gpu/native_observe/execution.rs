use super::{code, emit, level, Tag, U};
use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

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
        if level() != 0 {
            if let Some(batch) = batch {
                batch.emit(seq, disposition, result);
            }
        }
    }

    pub(in crate::gpu) fn committed_ranges(batch: Option<Self>, seq: u64, ranges: impl Iterator<Item = (u64, u64)>) {
        if level() != 0 {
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
    if level() != 0 {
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
