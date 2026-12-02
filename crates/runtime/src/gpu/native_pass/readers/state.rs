use std::sync::{Arc, OnceLock};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::*};

use super::super::game::TraceId;
use super::super::span::{self, Mailbox};
use super::{GroupStates, sites};
use crate::mem::{MAP_GEN, copy_checked_walk};

const WAYS: usize = 4;
const ENCODER_BUCKETS: usize = 256;
const LIVE_VERSIONS: usize = 32_768;
static RETAINED: AtomicUsize = AtomicUsize::new(0);
static BOOK: OnceLock<Book<GroupStates>> = OnceLock::new();

pub(super) const UNKNOWN_SINCE_ENABLE: TraceId = TraceId {
    reason: "unknown_since_enable", next_rva: 0,
};
pub(super) const NO_SETTER: TraceId = TraceId {
    reason: "no_reaching_setter", next_rva: 0,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub(in crate::gpu::native_pass) enum Loss {
    Busy,
    Full,
    Mapping,
    Encoder,
    Writer,
    Generation,
    MissedObservation,
}

impl Loss {
    pub(in crate::gpu::native_pass) const ALL: [Self; 7] = [
        Self::Busy, Self::Full, Self::Mapping, Self::Encoder, Self::Writer, Self::Generation, Self::MissedObservation,
    ];
    pub(in crate::gpu::native_pass) fn name(self) -> &'static str {
        match self {
            Self::Busy => "observation_busy",
            Self::Full => "reader_capacity",
            Self::Mapping => "mapping_lifetime",
            Self::Encoder => "encoder_command_object",
            Self::Writer => "ambiguous_writer_order",
            Self::Generation => "encoder_generation_changed",
            Self::MissedObservation => "missed_observation",
        }
    }
}

#[derive(Clone, Copy)]
struct Observation {
    epoch: u64,
    encoder: u64,
    cb: u64,
    mapping: u64,
    producer: u64,
}

struct Version<T>(T);

impl<T> Version<T> {
    fn reserve(value: impl FnOnce() -> T) -> Option<Arc<Self>> {
        RETAINED.fetch_update(Relaxed, Relaxed, |used| (used < LIVE_VERSIONS).then_some(used + 1)).ok()?;
        Some(Arc::new(Self(value())))
    }
}

impl<T> Drop for Version<T> {
    fn drop(&mut self) {
        RETAINED.fetch_sub(1, Relaxed);
    }
}

#[derive(Clone)]
pub(in crate::gpu::native_pass) struct Snapshot<T> {
    pub(super) generation: u64,
    pub(super) sequence: u64,
    pub(super) unset: TraceId,
    data: Option<Arc<Version<T>>>,
}

impl<T> Snapshot<T> {
    pub(super) fn values(&self) -> Option<&T> {
        self.data.as_ref().map(|data| &data.0)
    }

    fn unknown() -> Self {
        Self { generation: 0, sequence: 0, unset: UNKNOWN_SINCE_ENABLE, data: None }
    }
}

impl<T> std::fmt::Debug for Snapshot<T> {
    fn fmt(&self, out: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        out.debug_struct("Snapshot").field("generation", &self.generation)
            .field("sequence", &self.sequence).field("unset", &self.unset).finish()
    }
}

impl<T> PartialEq for Snapshot<T> {
    fn eq(&self, other: &Self) -> bool {
        (self.generation, self.sequence, self.unset) == (other.generation, other.sequence, other.unset)
    }
}

impl<T> Eq for Snapshot<T> {}

struct Encoder<T> {
    seen: Observation,
    loss_serial: u64,
    invalid: Option<Loss>,
    state: Snapshot<T>,
}

struct Book<T> {
    slots: Box<[Mailbox<[Option<Encoder<T>>; WAYS]>]>,
    sequence: AtomicU64,
    loss: AtomicU64,
}

impl<T: Clone + Default + PartialEq> Book<T> {
    fn new() -> Self {
        Self {
            slots: (0..ENCODER_BUCKETS).map(|_| occupied_slot(std::array::from_fn(|_| None))).collect(),
            sequence: AtomicU64::new(1),
            loss: AtomicU64::new(0),
        }
    }

    fn note_loss(&self, why: Loss) -> Loss {
        if matches!(why, Loss::Busy | Loss::Full) {
            self.loss.fetch_add(1, AcqRel);
        }
        why
    }

    fn with<R>(
        &self, now: Observation, f: impl FnOnce(&mut Option<Encoder<T>>) -> Result<R, Loss>,
    ) -> Result<R, Loss> {
        let key = (now.encoder >> 3).wrapping_mul(0x9e3779b97f4a7c15);
        let index = (key >> (64 - ENCODER_BUCKETS.ilog2())) as usize;
        self.slots[index].try_update(|slots| {
            let found = slots.iter().position(|slot| slot.as_ref().is_some_and(|e| e.seen.encoder == now.encoder));
            let slot = found.or_else(|| slots.iter().position(|slot| {
                slot.as_ref().is_none_or(|e| e.seen.epoch < now.epoch)
            })).ok_or_else(|| self.note_loss(Loss::Full))?;
            f(&mut slots[slot])
        }).unwrap_or_else(|| Err(self.note_loss(Loss::Busy)))
    }

    fn begin_generation(&self, now: Observation) -> Result<(), Loss> {
        self.with(now, |slot| {
            if slot.as_ref().is_some_and(|old| old.seen.epoch > now.epoch) {
                return Err(Loss::Generation);
            }
            let generation = self.sequence.fetch_add(1, Relaxed);
            *slot = Some(Encoder {
                seen: Observation { producer: 0, cb: 0, ..now },
                loss_serial: self.loss.load(Acquire),
                invalid: None,
                state: Snapshot { generation, sequence: generation, unset: NO_SETTER, data: None },
            });
            Ok(())
        })
    }

    fn observe<R>(
        &self, now: Observation, mapping_valid: impl FnOnce(u64) -> bool,
        f: impl FnOnce(&mut Snapshot<T>) -> Result<R, Loss>,
    ) -> Result<R, Loss> {
        self.with(now, |slot| {
            let loss_serial = self.loss.load(Acquire);
            if slot.as_ref().is_none_or(|old| old.seen.epoch < now.epoch || old.seen.encoder != now.encoder) {
                let generation = self.sequence.fetch_add(1, Relaxed);
                *slot = Some(Encoder {
                    seen: now, loss_serial, invalid: None,
                    state: Snapshot { generation, sequence: generation, ..Snapshot::unknown() },
                });
            }
            let entry = slot.as_mut().unwrap();
            if entry.seen.epoch != now.epoch {
                return Err(Loss::Generation);
            }
            let invalid = entry.invalid.or_else(|| {
                if entry.loss_serial != loss_serial {
                    Some(Loss::MissedObservation)
                } else if !mapping_valid(entry.seen.mapping) {
                    Some(Loss::Mapping)
                } else if now.cb == 0 || (entry.seen.cb != 0 && entry.seen.cb != now.cb) {
                    Some(Loss::Encoder)
                } else if now.producer == 0 || (entry.seen.producer != 0 && entry.seen.producer != now.producer) {
                    Some(Loss::Writer)
                } else {
                    None
                }
            });
            if let Some(why) = invalid {
                entry.invalid = Some(why);
                entry.state.data = None;
                return Err(why);
            }
            entry.seen = now;
            match f(&mut entry.state) {
                Err(why) => {
                    entry.invalid = Some(why);
                    entry.state.data = None;
                    Err(why)
                }
                Ok(result) => Ok(result),
            }
        })
    }

    fn apply(
        &self, now: Observation, mapping_valid: impl FnOnce(u64) -> bool, event: impl FnOnce(&mut T, u64),
    ) -> Result<(), Loss> {
        self.observe(now, mapping_valid, |snapshot| {
            let sequence = self.sequence.fetch_add(1, Relaxed);
            if let Some(data) = snapshot.data.as_mut().and_then(Arc::get_mut) {
                event(&mut data.0, sequence);
            } else {
                let mut data = snapshot.values().cloned().unwrap_or_default();
                event(&mut data, sequence);
                if snapshot.values() != Some(&data) {
                    snapshot.data = Some(Version::reserve(|| data).ok_or(Loss::Full)?);
                }
            }
            snapshot.sequence = sequence;
            Ok(())
        })
    }
}

pub(super) fn occupied_slot<T>(value: T) -> Mailbox<T> {
    let slot = Mailbox::new();
    let stored = slot.put(value);
    debug_assert!(stored.is_ok());
    slot
}

pub(super) fn invalidate_on_missed_observation(epoch: u64) {
    if sites::epoch() == epoch && let Some(book) = BOOK.get() {
        book.loss.fetch_add(1, AcqRel);
    }
}

pub(super) fn install() {
    BOOK.get_or_init(Book::new);
}

pub(super) fn begin_generation(encoder: u64, epoch: u64) -> Result<(), Loss> {
    let mapping = MAP_GEN.load(Acquire);
    let Some(book) = BOOK.get() else { return Err(Loss::Generation) };
    if encoder == 0 || read_cb(encoder, mapping).is_none() {
        book.loss.fetch_add(1, AcqRel);
        return Err(Loss::Encoder);
    }
    book.begin_generation(Observation { epoch, encoder, cb: 0, mapping, producer: 0 })
}

fn read_cb(encoder: u64, mapping: u64) -> Option<u64> {
    let mut bytes = [0; 8];
    read(encoder, &mut bytes, mapping)?;
    Some(u64::from_le_bytes(bytes))
}

pub(super) fn read(address: u64, bytes: &mut [u8], mapping: u64) -> Option<()> {
    read_bytes(address, bytes, mapping, false)
}

pub(super) fn read_bytes(address: u64, bytes: &mut [u8], mapping: u64, staging: bool) -> Option<()> {
    if address == 0 || bytes.len() > 2 * 1024 * 1024 {
        return None;
    }
    if !staging {
        super::metrics::note_read(bytes.len(), false);
    }
    copy_checked_walk(address, bytes, mapping).ok()?;
    if staging {
        super::metrics::note_read(bytes.len(), true);
    }
    Some(())
}

pub(super) fn apply(
    encoder: u64, epoch: u64, mapping: u64, event: impl FnOnce(&mut GroupStates, u64),
) -> Result<(), Loss> {
    let Some(book) = BOOK.get() else { return Err(Loss::Generation) };
    let cb = read_cb(encoder, mapping).unwrap_or_default();
    let producer = span::producer().unwrap_or_default();
    let now = Observation { epoch, encoder, cb, mapping, producer };
    book.apply(now, |old| span::reader_mapping_unchanged(old, mapping, encoder, cb), event)
}

pub(super) fn snapshot(
    encoder: u64, cb: u64, mapping: u64, producer: u64, epoch: u64,
) -> Result<Snapshot<GroupStates>, Loss> {
    let Some(book) = BOOK.get() else { return Err(Loss::Generation) };
    let now = Observation { epoch, encoder, cb, mapping, producer };
    if sites::epoch() != epoch || MAP_GEN.load(Acquire) != mapping {
        return Err(Loss::Generation);
    }
    book.observe(now, |old| span::reader_mapping_unchanged(old, mapping, encoder, cb),
        |snapshot| Ok(snapshot.clone()))
}

pub(super) fn verify_cb(encoder: u64, cb: u64, mapping: u64) -> bool {
    read_cb(encoder, mapping) == Some(cb)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn snapshot(book: &Book<u32>, at: Observation) -> Result<Snapshot<u32>, Loss> {
        book.observe(at, |old| at.mapping == old, |state| Ok(state.clone()))
    }

    const AT: Observation = Observation { epoch: 1, encoder: 0x10, cb: 0x20, mapping: 3, producer: 4 };

    #[test]
    fn reuse_at_the_same_encoder_and_cb_forgets_the_old_fields() {
        let book = Book::<u32>::new();
        book.apply(AT, |_| true, |value, _| *value = 3).unwrap();
        let old = snapshot(&book, AT).unwrap();
        book.begin_generation(AT).unwrap();
        let reset = snapshot(&book, AT).unwrap();
        assert_ne!(old.generation, reset.generation);
        assert_eq!(old.values(), Some(&3));
        assert_eq!(reset.values(), None);
        assert_eq!(reset.unset, NO_SETTER);
    }

    #[test]
    fn another_producer_cannot_inherit_or_repair_an_unordered_generation() {
        let book = Book::<u32>::new();
        book.apply(AT, |_| true, |value, _| *value = 3).unwrap();
        assert_eq!(snapshot(&book, Observation { producer: 8, ..AT }), Err(Loss::Writer));
        assert_eq!(snapshot(&book, AT), Err(Loss::Writer));
        book.begin_generation(AT).unwrap();
        assert!(snapshot(&book, Observation { producer: 8, ..AT }).is_ok());
    }

    #[test]
    fn two_member_snapshots_capture_the_setter_between_them() {
        let book = Book::<u32>::new();
        book.apply(AT, |_| true, |value, _| *value = 3).unwrap();
        let entry = snapshot(&book, AT).unwrap();
        let first = snapshot(&book, AT).unwrap();
        book.apply(AT, |_| true, |value, _| *value = 5).unwrap();
        let second = snapshot(&book, AT).unwrap();
        assert!(Arc::ptr_eq(entry.data.as_ref().unwrap(), first.data.as_ref().unwrap()));
        assert_eq!(first.generation, second.generation);
        assert!(first.sequence < second.sequence);
        assert_eq!(first.values(), Some(&3));
        assert_eq!(second.values(), Some(&5));
    }

    #[test]
    fn a_setter_after_exit_cannot_change_the_frozen_walk() {
        let book = Book::<u32>::new();
        book.apply(AT, |_| true, |value, _| *value = 3).unwrap();
        let frozen = vec![(2, snapshot(&book, AT).unwrap())];
        book.apply(AT, |_| true, |value, _| *value = 5).unwrap();
        assert_eq!(frozen[0].1.values(), Some(&3));
        assert_eq!(snapshot(&book, AT).unwrap().values(), Some(&5));
    }

    #[test]
    fn a_capture_gap_starts_unknown_until_a_reaching_setter() {
        let book = Book::<u32>::new();
        book.apply(AT, |_| true, |value, _| *value = 3).unwrap();
        let again = Observation { epoch: 2, ..AT };
        let unknown = snapshot(&book, again).unwrap();
        assert_eq!(unknown.unset, UNKNOWN_SINCE_ENABLE);
        assert_eq!(unknown.values(), None);
        book.apply(again, |_| true, |value, _| *value = 5).unwrap();
        assert_eq!(snapshot(&book, again).unwrap().values(), Some(&5));
    }
}
