use super::{U, code};
use std::cell::UnsafeCell;
use std::collections::BTreeMap;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

pub(super) const CLASS_COUNT: usize = 7;
pub(super) const SLOTS: usize = 96;
const PROBES: usize = 16;
pub(super) const MEMBERS: usize = 0;
pub(super) const CALLS: usize = 1;
pub(super) const PACKETS: usize = 2;
pub(super) const UNKNOWN_CARDINALITY: usize = 3;
pub(super) const SUBSTITUTIONS: usize = 4;
pub(super) const GROUPED: usize = 5;
pub(super) const REJECTS: usize = 6;
pub(super) const NO_OPS: usize = 7;
pub(super) const SKIPS: usize = 8;
pub(super) const DISPOSITIONS: usize = 9;

pub(super) const UNIQUE: u64 = 0;
pub(super) const AMBIGUOUS: u64 = 2;
pub(super) const OPERANDS_UNVERIFIED: u64 = 10;
pub(super) const CLOCK_UNVERIFIED: u64 = 11;
pub(super) const NO_EXECUTION: u64 = 12;
pub(super) const CARRY_IN_UNKNOWN: u64 = 13;
pub(super) const SHARED: u64 = 14;
pub(super) const IB_EXTENT_UNVERIFIED: u64 = 15;

pub(super) const WIDTH: usize = 5 + DISPOSITIONS + 5 * CLASS_COUNT;

#[derive(Clone, Copy, Default)]
pub(super) struct Class {
    pub(super) raw: u64,
    pub(super) excluded: u64,
    pub(super) reads: u64,
    pub(super) incurred: bool,
}

#[derive(Clone, Copy)]
pub(super) struct Key {
    pub(super) flip: u64,
    pub(super) queue: u64,
    pub(super) family: u64,
    pub(super) reason: u64,
    pub(super) kind: u64,
}

impl Key {
    pub(super) fn words(self) -> [u64; 5] {
        [self.flip, self.queue, self.family, self.reason, self.kind]
    }

    fn index(self) -> usize {
        self.words().into_iter().fold(0u64, |n, v| {
            (n ^ v).wrapping_mul(0x9e37_79b9_7f4a_7c15).rotate_left(17)
        }) as usize % SLOTS
    }
}

#[derive(Clone, Copy)]
struct Entry {
    key: [u64; 5],
    counts: [u64; DISPOSITIONS],
    classes: [[u64; 5]; CLASS_COUNT],
}

impl Entry {
    const EMPTY: Self = Self { key: [U; 5], counts: [0; DISPOSITIONS], classes: [[0; 5]; CLASS_COUNT] };

    fn row(self) -> [u64; WIDTH] {
        let mut row = [0; WIDTH];
        row[..5].copy_from_slice(&self.key);
        row[5..5 + DISPOSITIONS].copy_from_slice(&self.counts);
        for (dest, source) in row[5 + DISPOSITIONS..].chunks_exact_mut(5).zip(self.classes) {
            dest.copy_from_slice(&source);
        }
        row
    }
}

struct Writer {
    epoch: u32,
    drops: u64,
    entries: Box<[Entry]>,
}

struct Slot(UnsafeCell<Writer>);

// A slot belongs to the thread that obtained the recorder's writer index.
// The control thread reads it only after the recorder's close protocol.
unsafe impl Sync for Slot {}

static TABLES: OnceLock<Box<[Slot]>> = OnceLock::new();
static MISSED_SCOPE: AtomicU64 = AtomicU64::new(0);

pub(super) fn init() {
    TABLES.get_or_init(|| (0..super::WRITERS).map(|_| Slot(UnsafeCell::new(Writer {
        epoch: 0, drops: 0, entries: vec![Entry::EMPTY; SLOTS].into_boxed_slice(),
    }))).collect());
}

pub(super) fn bytes() -> usize {
    TABLES.get().map_or(0, |slots| slots.len()
        * (std::mem::size_of::<Slot>() + SLOTS * std::mem::size_of::<Entry>()))
}

pub(super) fn reset() {
    MISSED_SCOPE.store(0, Relaxed);
}

pub(super) struct Scope {
    writer: usize,
    epoch: u32,
    _pin: super::Scope,
}

impl Scope {
    pub(super) fn begin(epoch: u32) -> Option<Self> {
        if epoch == 0 || super::DETAIL_EPOCH.load(Relaxed) != epoch {
            return None;
        }
        let Some(pin) = super::pin_detail(epoch) else {
            MISSED_SCOPE.fetch_add(1, Relaxed);
            return None;
        };
        let writer = super::CURSOR.with(std::cell::Cell::get).writer;
        Some(Self { writer, epoch, _pin: pin })
    }

    pub(super) fn accumulate(
        &self, key: Key, counts: [u64; DISPOSITIONS], totals: [Class; CLASS_COUNT], reliable: bool,
    ) {
        let Some(slot) = TABLES.get().and_then(|table| table.get(self.writer)) else { return };
        let writer = unsafe { &mut *slot.0.get() };
        if writer.epoch != self.epoch {
            writer.entries.fill(Entry::EMPTY);
            writer.epoch = self.epoch;
            writer.drops = 0;
        }
        let start = key.index();
        let words = key.words();
        let Some(index) = (0..PROBES).map(|offset| (start + offset) % SLOTS)
            .find(|&index| writer.entries[index].key == Entry::EMPTY.key
                || writer.entries[index].key == words)
        else {
            writer.drops += 1;
            return;
        };
        let entry = &mut writer.entries[index];
        entry.key = words;
        for (out, count) in entry.counts.iter_mut().zip(counts) {
            *out += count;
        }
        for (out, time) in entry.classes.iter_mut().zip(totals).filter(|(_, t)| t.incurred) {
            out[0] += counts[MEMBERS];
            out[1] += time.raw;
            out[2] += time.excluded;
            out[3] += time.reads;
            out[4] += u64::from(!reliable);
        }
    }
}

pub(super) fn snapshot(epoch: u32) -> (u64, Vec<[u64; WIDTH]>) {
    let mut rows = BTreeMap::<[u64; 5], [u64; WIDTH]>::new();
    let mut drops = MISSED_SCOPE.load(Relaxed);
    if let Some(slots) = TABLES.get() {
        for slot in slots {
            let writer = unsafe { &*slot.0.get() };
            if writer.epoch == epoch {
                drops += writer.drops;
                for entry in writer.entries.iter().copied().filter(|entry| entry.key != Entry::EMPTY.key) {
                    let row = entry.row();
                    let sum = rows.entry(entry.key).or_insert_with(|| {
                        let mut initial = [0; WIDTH];
                        initial[..5].copy_from_slice(&entry.key);
                        initial
                    });
                    for (total, value) in sum[5..].iter_mut().zip(&row[5..]) {
                        *total += *value;
                    }
                }
            }
        }
    }
    (drops, rows.into_values().collect())
}

pub(super) fn disposition_field(result: u64) -> Option<usize> {
    use code::disposition::*;
    match result {
        REJECTED | INVALID | FAILED | UNSUPPORTED | TRUNCATED => Some(REJECTS),
        NO_OP => Some(NO_OPS),
        SKIPPED | CONDITIONAL => Some(SKIPS),
        _ => None,
    }
}

pub(super) fn member_counts(
    counts: &mut [u64; DISPOSITIONS], implementation: u64, calls: u64, cardinality: u64,
) {
    counts[MEMBERS] += 1;
    if calls != U {
        counts[CALLS] += calls;
    }
    counts[UNKNOWN_CARDINALITY] += u64::from(cardinality == U);
    counts[SUBSTITUTIONS] += u64::from(matches!(implementation, code::implementation::FILL | code::implementation::CLEAR));
    counts[GROUPED] += u64::from(matches!(implementation, code::implementation::RUN_OPEN | code::implementation::APPEND));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn observed_side_effects_do_not_increment_rejections() {
        assert_eq!(disposition_field(code::disposition::OBSERVED), None);
        assert_eq!(disposition_field(code::disposition::FAILED), Some(REJECTS));
        assert_eq!(disposition_field(code::disposition::NO_OP), Some(NO_OPS));
        assert_eq!(disposition_field(code::disposition::SKIPPED), Some(SKIPS));
    }
}
