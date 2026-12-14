use std::cell::UnsafeCell;
use std::mem::MaybeUninit;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, AtomicU64, AtomicUsize, Ordering::*};

use super::super::game::TraceId;
use super::super::span::writer::{self, Seen, Site, Witness, judge, note_order, note_refused};
use super::super::span::{self, Mailbox};
use super::{GroupStates, pool::{DemandZero, Handle, Pool}, sites};
use crate::mem::{MAP_GEN, copy_checked_walk};

// Round 9 did not record concurrent generations. Keep the existing hash
// width and give each bucket four more ways until READER_BOOK has live peaks.
const WAYS: usize = 8;
const ENCODER_BUCKETS: usize = 256;
const LIVE_VERSIONS: usize = 32_768;
const LOSS_MARKS: usize = 16_384;
const LOSS_PROBES: usize = 64;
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

pub(in crate::gpu::native_pass) trait VersionFields: Copy + Default + PartialEq + Send + Sync + 'static {
    type Frozen: Clone + Default + Send + Sync;
    fn install_versions() -> usize;
    fn read(versions: &Self::Frozen) -> Option<Self>;
    fn write(versions: &mut Self::Frozen, value: Self) -> Result<bool, Loss>;
}

static LIVE_FIELDS: AtomicUsize = AtomicUsize::new(0);
static FIELD_HIGH_WATER: AtomicUsize = AtomicUsize::new(0);
static FIELD_BYTES: OnceLock<usize> = OnceLock::new();
static UPDATES: AtomicU64 = AtomicU64::new(0);
static NOOPS: AtomicU64 = AtomicU64::new(0);
static FROZEN_COPIES: AtomicU64 = AtomicU64::new(0);
static EXHAUSTED: AtomicU64 = AtomicU64::new(0);

pub(super) fn update_field<T: Copy + PartialEq>(
    version: &mut Option<Handle<T>>, pool: &'static Pool<T>, value: T, default: T,
) -> Result<bool, Loss> {
    if version.as_deref().copied().unwrap_or(default) == value {
        return Ok(false);
    }
    if let Some(cell) = version.as_mut().and_then(Handle::get_mut) {
        *cell = value;
    } else {
        let had_frozen = version.is_some();
        let next = pool.reserve(value).ok_or_else(|| {
            EXHAUSTED.fetch_add(1, Relaxed);
            Loss::Full
        })?;
        *version = Some(next);
        if had_frozen {
            FROZEN_COPIES.fetch_add(1, Relaxed);
        }
    }
    Ok(true)
}

// Only changed state fields take a new cell. A setter that writes several
// fields publishes all of them while holding the one encoder claim.
macro_rules! version_fields {
    ($($field:ident: $ty:ty),* $(,)?) => {
        #[derive(Clone, Default)]
        pub(in crate::gpu::native_pass) struct StateVersions {
            present: bool,
            $($field: Option<super::pool::Handle<$ty>>,)*
        }

        struct StatePools {
            $($field: super::pool::Pool<$ty>,)*
        }

        static STATE_POOLS: std::sync::OnceLock<StatePools> = std::sync::OnceLock::new();

        impl super::state::VersionFields for State {
            type Frozen = StateVersions;

            fn install_versions() -> usize {
                let _pools = STATE_POOLS.get_or_init(|| StatePools {
                    $($field: super::state::field_pool::<$ty>(),)*
                });
                0 $(+ _pools.$field.bytes())*
            }

            fn read(versions: &StateVersions) -> Option<Self> {
                versions.present.then(|| {
                    let _defaults = Self::default();
                    Self { $($field: versions.$field.as_deref().copied().unwrap_or(_defaults.$field),)* }
                })
            }

            fn write(versions: &mut StateVersions, value: Self) -> Result<bool, super::state::Loss> {
                let _pools = STATE_POOLS.get().expect("field pools installed before capture");
                let _defaults = Self::default();
                let mut changed = !versions.present;
                $(changed |= super::state::update_field(&mut versions.$field, &_pools.$field, value.$field, _defaults.$field)?;)*
                versions.present = true;
                Ok(changed)
            }
        }
    };
}

pub(super) use version_fields;

pub(super) fn field_pool<T>() -> Pool<T> {
    Pool::new(LIVE_VERSIONS, &LIVE_FIELDS, &FIELD_HIGH_WATER)
}

fn install_field_pools() {
    FIELD_BYTES.get_or_init(super::install_versions);
}

pub(in crate::gpu::native_pass) fn fixed_counts() -> [u64; 5] {
    [
        UPDATES.load(Relaxed), NOOPS.load(Relaxed), FROZEN_COPIES.load(Relaxed),
        FIELD_HIGH_WATER.load(Relaxed) as u64, EXHAUSTED.load(Relaxed),
    ]
}

#[derive(Clone)]
pub(in crate::gpu::native_pass) struct Snapshot<T> {
    pub(super) generation: u64,
    pub(super) sequence: u64,
    pub(super) unset: TraceId,
    data: T,
}

impl<T: Default> Snapshot<T> {
    #[cfg(test)]
    pub(super) fn fixture() -> Self {
        Self { generation: 1, sequence: 1, unset: NO_SETTER, data: T::default() }
    }

    pub(super) fn values(&self) -> &T {
        &self.data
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

#[derive(Clone, Copy, Debug)]
pub(super) struct Failure {
    pub(super) why: Loss,
    pub(super) first: bool,
}

impl From<Loss> for Failure {
    fn from(why: Loss) -> Self { Self { why, first: true } }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_pass) struct Lifetime {
    pub(in crate::gpu::native_pass) epoch: u64,
    encoder: u64,
    cb: u64,
    generation: u64,
}

impl Lifetime {
    pub(super) fn new(epoch: u64, encoder: u64, cb: u64, generation: u64) -> Self {
        Self { epoch, encoder, cb, generation }
    }
}

struct Encoder<T> {
    seen: Observation,
    // The OS thread of the last accepted observation: the proof that a later producer followed it in program order.
    thread: u64,
    loss_serial: u32,
    mark_index: usize,
    mark_at_begin: u64,
    invalid: Option<Loss>,
    state: Snapshot<T>,
}

// An address keeps its mark cell for the window. Publishing a key once
// lets a failed bucket claim mark that exact encoder without taking a claim.
#[derive(Default)]
struct LossMark {
    encoder: AtomicU64,
    seen: AtomicU64,
    full_epoch: AtomicU64,
}

#[derive(Default)]
struct Census {
    live: AtomicU64,
    peak: AtomicU64,
    retired: AtomicU64,
    full: AtomicU64,
    full_marks: AtomicU64,
}

fn add(cell: &AtomicU64, epoch: u64, by: i64) -> Option<u64> {
    cell.fetch_update(Relaxed, Relaxed, |word| {
        let value = u32::try_from(i64::from(word as u32) + by).ok()?;
        (word >> 32 == epoch).then_some((epoch << 32) | u64::from(value))
    }).ok().map(|old| (i64::from(old as u32) + by) as u64)
}

impl Census {
    fn prepare(&self, epoch: u64) {
        for cell in [&self.live, &self.peak, &self.retired, &self.full, &self.full_marks] {
            cell.store(epoch << 32, Relaxed);
        }
    }

    fn created(&self, epoch: u64) {
        if let Some(live) = add(&self.live, epoch, 1) {
            self.peak.fetch_max((epoch << 32) | live, Relaxed);
        }
    }

    fn retired(&self, epoch: u64) {
        add(&self.live, epoch, -1);
        add(&self.retired, epoch, 1);
    }
}

struct Bucket<T> {
    claim: AtomicU8,
    ways: UnsafeCell<MaybeUninit<[Option<Encoder<T>>; WAYS]>>,
}

unsafe impl<T: Send> Sync for Bucket<T> {}

impl<T> Bucket<T> {
    fn try_update<R>(&self, run: impl FnOnce(&mut [Option<Encoder<T>>; WAYS]) -> R) -> Option<R> {
        let prior = self.claim.load(Relaxed);
        if prior == 1 || self.claim.compare_exchange(prior, 1, Acquire, Relaxed).is_err() {
            return None;
        }
        // Zero tag denotes untouched storage. Initialize only this bucket.
        let ways = unsafe {
            let slot = &mut *self.ways.get();
            if prior == 0 { slot.write(std::array::from_fn(|_| None)); }
            slot.assume_init_mut()
        };
        let result = run(ways);
        self.claim.store(2, Release);
        Some(result)
    }
}

impl<T> Drop for Bucket<T> {
    fn drop(&mut self) {
        if *self.claim.get_mut() == 2 {
            unsafe { self.ways.get_mut().assume_init_drop() };
        }
    }
}

struct Book<T> {
    slots: DemandZero<Bucket<T>>,
    marks: DemandZero<LossMark>,
    used_marks: [AtomicU64; LOSS_MARKS / 64],
    sequence: AtomicU64,
    loss: AtomicU64,
    census: Census,
    occupied: AtomicUsize,
}

fn hash(encoder: u64) -> u64 {
    (encoder >> 3).wrapping_mul(0x9e3779b97f4a7c15)
}

impl<T: Clone + Default> Book<T> {
    fn new() -> Self {
        Self {
            // A zero tag and uninitialized bucket payload are valid. Each
            // LossMark field is a zero-valued integer atomic.
            slots: unsafe { DemandZero::new(ENCODER_BUCKETS) },
            marks: unsafe { DemandZero::new(LOSS_MARKS) },
            used_marks: [const { AtomicU64::new(0) }; LOSS_MARKS / 64],
            sequence: AtomicU64::new(1),
            loss: AtomicU64::new(0),
            census: Census::default(),
            occupied: AtomicUsize::new(0),
        }
    }

    fn prepare(&self, epoch: u64) {
        // The capture gate is closed while arming. Reclaim the keys, keeping
        // the full epoch in the stamps so a late old write is harmless.
        for (word, used) in self.used_marks.iter().enumerate() {
            let mut used = used.swap(0, Relaxed);
            while used != 0 {
                let index = word * 64 + used.trailing_zeros() as usize;
                self.marks[index].encoder.store(0, Relaxed);
                used &= used - 1;
            }
        }
        self.loss.store(epoch << 32, Release);
        self.census.prepare(epoch);
    }

    fn mark_index(&self, encoder: u64) -> Option<usize> {
        if encoder == 0 {
            return None;
        }
        let start = (hash(encoder) >> (64 - LOSS_MARKS.ilog2())) as usize;
        (0..LOSS_PROBES).find_map(|step| {
            let index = (start + step) & (LOSS_MARKS - 1);
            let cell = &self.marks[index].encoder;
            let key = cell.load(Relaxed);
            if key == encoder {
                Some(index)
            } else if key == 0 {
                match cell.compare_exchange(0, encoder, Relaxed, Relaxed) {
                    Ok(_) => {
                        self.used_marks[index / 64].fetch_or(1 << (index % 64), Relaxed);
                        Some(index)
                    }
                    Err(winner) if winner == encoder => Some(index),
                    _ => None,
                }
            } else {
                None
            }
        })
    }

    fn invalidate(&self, epoch: u64, encoder: Option<u64>) {
        if let Some(encoder) = encoder.filter(|&address| address != 0) {
            if let Some(index) = self.mark_index(encoder) {
                self.marks[index].seen.fetch_update(Release, Relaxed, |word| {
                    if word >> 32 > epoch {
                        None
                    } else if word >> 32 == epoch {
                        (word as u32 != u32::MAX).then_some(word + 1)
                    } else {
                        Some((epoch << 32) | 1)
                    }
                }).ok();
            }
            // If the directory is exhausted for this address, it also
            // refuses every attempt to open that encoder.
        } else {
            let _ = self.loss.fetch_update(AcqRel, Relaxed, |word| {
                let armed = word >> 32;
                if armed == epoch {
                    (word as u32 != u32::MAX).then_some(word + 1)
                } else if armed < epoch {
                    Some((epoch << 32) | 1)
                } else {
                    None
                }
            });
        }
    }

    fn unknown_loss(&self, epoch: u64) -> u32 {
        let word = self.loss.load(Acquire);
        if word >> 32 == epoch { word as u32 } else { 0 }
    }

    fn no_mark_cell(&self, epoch: u64) -> Failure {
        let first = self.census.full_marks.compare_exchange(
            epoch << 32, (epoch << 32) | 1, Relaxed, Relaxed,
        ).is_ok();
        Failure { why: Loss::Full, first }
    }

    fn bucket_full(&self, now: Observation, beginning: bool) -> Failure {
        let Some(index) = self.mark_index(now.encoder) else { return self.no_mark_cell(now.epoch) };
        let previous = self.marks[index].full_epoch.fetch_max(now.epoch, Relaxed);
        let first = previous < now.epoch || beginning;
        if first {
            add(&self.census.full, now.epoch, 1);
            self.invalidate(now.epoch, Some(now.encoder));
        }
        Failure { why: Loss::Full, first }
    }

    fn with<R>(
        &self, now: Observation, beginning: bool,
        f: impl FnOnce(&mut Option<Encoder<T>>) -> Result<R, Failure>,
    ) -> Result<R, Failure> {
        let index = (hash(now.encoder) >> (64 - ENCODER_BUCKETS.ilog2())) as usize;
        self.slots[index].try_update(|slots| {
            let found = slots.iter().position(|slot| slot.as_ref().is_some_and(|e| e.seen.encoder == now.encoder));
            let slot = found.or_else(|| slots.iter().position(|slot| {
                slot.as_ref().is_none_or(|e| e.seen.epoch < now.epoch)
            })).ok_or_else(|| self.bucket_full(now, beginning))?;
            f(&mut slots[slot])
        }).unwrap_or_else(|| {
            self.invalidate(now.epoch, Some(now.encoder));
            Err(Loss::Busy.into())
        })
    }

    fn open(&self, now: Observation, started: bool) -> Result<Encoder<T>, Failure> {
        let mark_index = self.mark_index(now.encoder).ok_or_else(|| self.no_mark_cell(now.epoch))?;
        let mark = self.marks[mark_index].seen.load(Acquire);
        let generation = self.sequence.fetch_add(1, Relaxed);
        let unset = if started { NO_SETTER } else { UNKNOWN_SINCE_ENABLE };
        Ok(Encoder {
            seen: now, thread: 0, loss_serial: self.unknown_loss(now.epoch), mark_index,
            mark_at_begin: if started { mark } else { 0 }, invalid: None,
            state: Snapshot { generation, sequence: generation, unset, data: T::default() },
        })
    }

    fn begin_generation(&self, now: Observation) -> Result<(), Failure> {
        self.with(now, true, |slot| {
            if slot.as_ref().is_some_and(|old| old.seen.epoch > now.epoch) {
                return Err(Loss::Generation.into());
            }
            let next = self.open(Observation { producer: 0, cb: 0, ..now }, true)?;
            if slot.as_ref().is_some_and(|old| old.seen.epoch == now.epoch) {
                self.census.retired(now.epoch);
            }
            if slot.is_none() { self.occupied.fetch_add(1, Relaxed); }
            *slot = Some(next);
            self.census.created(now.epoch);
            Ok(())
        })
    }

    fn lifetime(&self, epoch: u64, encoder: u64, cb: u64) -> Result<Option<Lifetime>, Failure> {
        let index = (hash(encoder) >> (64 - ENCODER_BUCKETS.ilog2())) as usize;
        self.slots[index].try_update(|slots| {
            let entry = slots.iter().flatten().find(|entry| {
                entry.seen.epoch == epoch && entry.seen.encoder == encoder
                    && (entry.seen.cb == 0 || entry.seen.cb == cb)
            })?;
            Some(Lifetime::new(epoch, encoder, cb, entry.state.generation))
        }).ok_or_else(|| Loss::Busy.into())
    }

    fn retire(&self, ticket: Lifetime) -> Result<(), Failure> {
        let index = (hash(ticket.encoder) >> (64 - ENCODER_BUCKETS.ilog2())) as usize;
        self.slots[index].try_update(|slots| {
            if let Some(slot) = slots.iter_mut().find(|slot| slot.as_ref().is_some_and(|entry| {
                entry.seen.epoch == ticket.epoch && entry.seen.encoder == ticket.encoder
                    && (entry.seen.cb == 0 || entry.seen.cb == ticket.cb)
                    && entry.state.generation == ticket.generation
            })) {
                *slot = None;
                self.occupied.fetch_sub(1, Relaxed);
                self.census.retired(ticket.epoch);
            }
        }).ok_or_else(|| Loss::Busy.into())
    }

    /// An observation that names its producer only. With no thread and no retirement to show, a producer change is
    /// the unordered case it always was.
    fn observe<R>(
        &self, now: Observation, mapping_valid: impl FnOnce(u64) -> bool,
        f: impl FnOnce(&mut Snapshot<T>) -> Result<R, Loss>,
    ) -> Result<R, Failure> {
        let witness = Witness { thread: 0, site: Site::Reader, retired: &|_| false };
        self.observe_on(now, &witness, mapping_valid, f)
    }

    fn observe_on<R>(
        &self, now: Observation, witness: &Witness<'_>, mapping_valid: impl FnOnce(u64) -> bool,
        f: impl FnOnce(&mut Snapshot<T>) -> Result<R, Loss>,
    ) -> Result<R, Failure> {
        if now.encoder == 0 {
            self.invalidate(now.epoch, None);
            return Err(Loss::Encoder.into());
        }
        self.with(now, false, |slot| {
            if slot.as_ref().is_none_or(|old| old.seen.epoch < now.epoch) {
                let next = self.open(now, false)?;
                if slot.is_none() { self.occupied.fetch_add(1, Relaxed); }
                *slot = Some(next);
                self.census.created(now.epoch);
            }
            let entry = slot.as_mut().unwrap();
            if entry.seen.epoch != now.epoch {
                return Err(Loss::Generation.into());
            }
            if let Some(why) = entry.invalid {
                return Err(Failure { why, first: false });
            }
            let mark = self.marks[entry.mark_index].seen.load(Acquire);
            let result = if entry.loss_serial != self.unknown_loss(now.epoch)
                || (mark >> 32 == now.epoch && mark != entry.mark_at_begin)
            {
                Err(Failure { why: Loss::MissedObservation, first: false })
            } else if !mapping_valid(entry.seen.mapping) {
                Err(Loss::Mapping.into())
            } else if now.cb == 0 || (entry.seen.cb != 0 && entry.seen.cb != now.cb) {
                Err(Loss::Encoder.into())
            } else {
                // The same producer, or a change of producer the port can show was ordered. The generation then
                // names the newer producer, so the older one coming back is a change again and is judged again.
                let prior = Seen { producer: entry.seen.producer, thread: entry.thread };
                let here = Seen { producer: now.producer, thread: witness.thread };
                match judge(prior, here, witness.retired) {
                    Ok(order) => {
                        note_order(now.epoch, order);
                        entry.seen = now;
                        entry.thread = witness.thread;
                        f(&mut entry.state).map_err(Failure::from)
                    }
                    Err(why) => {
                        note_refused(
                            now.epoch, witness.site, now.encoder, prior, here, why, (witness.retired)(prior.producer),
                        );
                        Err(Loss::Writer.into())
                    }
                }
            };
            if let Err(failure) = result {
                entry.invalid = Some(failure.why);
                entry.state.data = T::default();
            }
            result
        })
    }

    fn apply(
        &self, now: Observation, mapping_valid: impl FnOnce(u64) -> bool,
        event: impl FnOnce(&mut T, u64) -> Result<bool, Loss>,
    ) -> Result<(), Failure> {
        let witness = Witness { thread: 0, site: Site::Setter, retired: &|_| false };
        self.apply_on(now, &witness, mapping_valid, event)
    }

    fn apply_on(
        &self, now: Observation, witness: &Witness<'_>, mapping_valid: impl FnOnce(u64) -> bool,
        event: impl FnOnce(&mut T, u64) -> Result<bool, Loss>,
    ) -> Result<(), Failure> {
        self.observe_on(now, witness, mapping_valid, |snapshot| {
            let sequence = self.sequence.fetch_add(1, Relaxed);
            let changed = event(&mut snapshot.data, sequence)?;
            if changed { UPDATES.fetch_add(1, Relaxed); } else { NOOPS.fetch_add(1, Relaxed); }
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

pub(super) fn invalidate_on_missed_observation(epoch: u64, encoder: Option<u64>) {
    if sites::epoch() == epoch && let Some(book) = BOOK.get() {
        book.invalidate(epoch, encoder);
    }
}

pub(in crate::gpu::native_pass) fn prepare(epoch: u64) {
    if let Some(book) = BOOK.get() {
        book.prepare(epoch);
    }
    FIELD_HIGH_WATER.store(LIVE_FIELDS.load(Relaxed), Relaxed);
    for count in [&UPDATES, &NOOPS, &FROZEN_COPIES, &EXHAUSTED] {
        count.store(0, Relaxed);
    }
}

pub(in crate::gpu::native_pass) fn book_counts(epoch: u64) -> [u64; 5] {
    let Some(book) = BOOK.get() else { return [0; 5] };
    let read = |cell: &AtomicU64| {
        let word = cell.load(Relaxed);
        if word >> 32 == epoch { u64::from(word as u32) } else { 0 }
    };
    [read(&book.census.peak), (book.slots.len() * WAYS) as u64, read(&book.census.retired), read(&book.census.full), read(&book.census.full_marks)]
}

pub(in crate::gpu::native_pass) fn memory_usage() -> (super::super::memory::Usage, super::super::memory::Usage) {
    use super::super::memory::Usage;
    let (book, fields) = reservation_bytes();
    let occupied = BOOK.get().map_or(0, |book| book.occupied.load(Relaxed));
    (Usage::new(occupied, book), Usage::new(LIVE_FIELDS.load(Relaxed), fields))
}

pub(in crate::gpu::native_pass) fn reservation_bytes() -> (usize, usize) {
    let book = BOOK.get().map_or(0, |book| {
        size_of_val(&*book.slots) + size_of_val(&*book.marks) + size_of_val(&book.used_marks)
    });
    (book, FIELD_BYTES.get().copied().unwrap_or(0))
}

pub(super) fn install() {
    install_field_pools();
    BOOK.get_or_init(Book::new);
}

pub(super) fn begin_generation(encoder: u64, epoch: u64) -> Result<(), Failure> {
    let mapping = MAP_GEN.load(Acquire);
    let Some(book) = BOOK.get() else { return Err(Loss::Generation.into()) };
    if encoder == 0 || read_cb(encoder, mapping).is_none() {
        book.invalidate(epoch, Some(encoder));
        return Err(Loss::Encoder.into());
    }
    book.begin_generation(Observation { epoch, encoder, cb: 0, mapping, producer: 0 })
}

pub(in crate::gpu::native_pass) fn submit_lifetime(epoch: u64, encoder: u64, cb: u64) -> Option<Lifetime> {
    if encoder == 0 || cb == 0 || sites::epoch_relaxed() != epoch {
        return None;
    }
    BOOK.get()?.lifetime(epoch, encoder, cb).unwrap_or_else(|failure| {
        super::metrics::note_loss(epoch, failure.why, 0);
        None
    })
}

pub(in crate::gpu::native_pass) fn retire(ticket: Lifetime) {
    if sites::epoch_relaxed() != ticket.epoch {
        return;
    }
    if let Some(book) = BOOK.get() && let Err(failure) = book.retire(ticket) {
        super::metrics::note_loss(ticket.epoch, failure.why, 0);
    }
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

pub(super) fn apply<S: super::types::GroupState>(
    encoder: u64, epoch: u64, mapping: u64, event: impl FnOnce(&mut S, u64),
) -> Result<(), Failure> {
    let Some(book) = BOOK.get() else { return Err(Loss::Generation.into()) };
    let cb = read_cb(encoder, mapping).unwrap_or_default();
    let producer = span::producer().unwrap_or_default();
    let now = Observation { epoch, encoder, cb, mapping, producer };
    let witness = Witness { thread: writer::thread(), site: Site::Setter, retired: &writer::retired };
    book.apply_on(now, &witness, |old| span::reader_mapping_unchanged(old, mapping, encoder, cb), |states, sequence| {
        let versions = S::versions_mut(states);
        let mut value = S::read(versions).unwrap_or_default();
        event(&mut value, sequence);
        S::write(versions, value)
    })
}

pub(super) fn snapshot(
    encoder: u64, cb: u64, mapping: u64, producer: u64, epoch: u64,
) -> Result<Snapshot<GroupStates>, Failure> {
    let Some(book) = BOOK.get() else { return Err(Loss::Generation.into()) };
    let now = Observation { epoch, encoder, cb, mapping, producer };
    if sites::epoch() != epoch || MAP_GEN.load(Acquire) != mapping {
        return Err(Loss::Generation.into());
    }
    let witness = Witness { thread: writer::thread(), site: Site::Reader, retired: &writer::retired };
    book.observe_on(now, &witness, |old| span::reader_mapping_unchanged(old, mapping, encoder, cb),
        |snapshot| Ok(snapshot.clone()))
}

pub(super) fn verify_cb(encoder: u64, cb: u64, mapping: u64) -> bool {
    read_cb(encoder, mapping) == Some(cb)
}

#[cfg(test)]
mod tests {
    use super::*;


    type Saved = Option<Handle<u32>>;
    static TEST_POOL: OnceLock<Pool<u32>> = OnceLock::new();

    fn set(book: &Book<Saved>, at: Observation, value: u32) -> Result<(), Loss> {
        let pool = TEST_POOL.get_or_init(|| Pool::new(64, &LIVE_FIELDS, &FIELD_HIGH_WATER));
        book.apply(at, |_| true, |state, _| update_field(state, pool, value, 0)).map_err(|failure| failure.why)
    }

    fn snapshot(book: &Book<Saved>, at: Observation) -> Result<Snapshot<Saved>, Loss> {
        book.observe(at, |old| at.mapping == old, |state| Ok(state.clone())).map_err(|failure| failure.why)
    }

    const AT: Observation = Observation { epoch: 1, encoder: 0x10, cb: 0x20, mapping: 3, producer: 4 };

    #[test]
    fn price_ordered_updates_and_lifetime_without_title_memory() {
        use std::{hint::black_box, sync::Arc, time::Instant};
        const ITER: u32 = 8_192;
        type OldPayload = [u64; 560];
        let old = occupied_slot(Arc::new([0; 560]));
        let old_loss = AtomicU64::new(0);
        let old_sequence = AtomicU64::new(0);
        let book = Book::<Saved>::new();
        book.census.prepare(AT.epoch);
        set(&book, AT, 1).unwrap();
        let timed = |work: &mut dyn FnMut(u32)| {
            let start = Instant::now();
            for n in 1..=ITER { work(black_box(n)); }
            start.elapsed().as_nanos() as f64 / f64::from(ITER)
        };
        let old_update = |word: u32| old.try_update(|data| {
            black_box(old_loss.load(Acquire));
            old_sequence.fetch_add(1, Relaxed);
            if let Some(unique) = Arc::get_mut(data) {
                unique[0] = u64::from(word);
            } else {
                let mut copy: OldPayload = **data;
                copy[0] = u64::from(word);
                if copy != **data { *data = Arc::new(copy); }
            }
        }).unwrap();

        let unique_before = timed(&mut |n| old_update(n));
        let unique_after = timed(&mut |n| set(&book, AT, n).unwrap());
        let frozen_before = timed(&mut |n| {
            let held = old.try_update(|data| Arc::clone(data)).unwrap();
            old_update(n);
            black_box(held);
        });
        let frozen_after = timed(&mut |n| {
            let held = snapshot(&book, AT).unwrap();
            set(&book, AT, n).unwrap();
            black_box(held);
        });
        let snapshot_before = timed(&mut |_| {
            black_box(old.try_update(|data| {
                black_box(old_loss.load(Acquire));
                Arc::clone(data)
            }).unwrap());
        });
        let snapshot_after = timed(&mut |_| { black_box(snapshot(&book, AT).unwrap()); });
        let (_, allocations) = crate::allocation_test::count(|| {
            for n in 1..=ITER {
                let frozen = snapshot(&book, AT).unwrap();
                set(&book, AT, n).unwrap();
                black_box(frozen);
            }
        });
        assert_eq!(allocations, 0);
        let loss_before = timed(&mut |_| { black_box(old_loss.fetch_add(1, AcqRel)); });
        let loss_after = timed(&mut |_| book.invalidate(AT.epoch, Some(AT.encoder)));

        let tickets: Vec<_> = (0..256).map(|i| {
            let at = Observation { encoder: 0x100000 + i * 8, ..AT };
            let snapshot = snapshot(&book, at).unwrap();
            Lifetime::new(at.epoch, at.encoder, at.cb, snapshot.generation)
        }).collect();
        let start = Instant::now();
        for ticket in &tickets { book.retire(*ticket).unwrap(); }
        let retire = start.elapsed().as_nanos() as f64 / tickets.len() as f64;
        println!("book bench ns/event unique={unique_before:.1}->{unique_after:.1} freeze+update={frozen_before:.1}->{frozen_after:.1} snapshot={snapshot_before:.1}->{snapshot_after:.1} loss_mark={loss_before:.1}->{loss_after:.1} retire=none->{retire:.1}");
    }

    #[test]
    fn reuse_at_the_same_encoder_and_cb_forgets_the_old_fields() {
        let book = Book::<Saved>::new();
        set(&book, AT, 3).unwrap();
        let old = snapshot(&book, AT).unwrap();
        book.begin_generation(AT).unwrap();
        let reset = snapshot(&book, AT).unwrap();
        assert_ne!(old.generation, reset.generation);
        assert_eq!(old.values().as_deref(), Some(&3));
        assert_eq!(reset.values().as_deref(), None);
        assert_eq!(reset.unset, NO_SETTER);
    }

    #[test]
    fn another_producer_cannot_inherit_or_repair_an_unordered_generation() {
        let book = Book::<Saved>::new();
        set(&book, AT, 3).unwrap();
        assert_eq!(snapshot(&book, Observation { producer: 8, ..AT }), Err(Loss::Writer));
        assert_eq!(snapshot(&book, AT), Err(Loss::Writer));
        book.begin_generation(AT).unwrap();
        assert!(snapshot(&book, Observation { producer: 8, ..AT }).is_ok());
    }

    #[test]
    fn two_member_snapshots_capture_the_setter_between_them() {
        let book = Book::<Saved>::new();
        set(&book, AT, 3).unwrap();
        let entry = snapshot(&book, AT).unwrap();
        let first = snapshot(&book, AT).unwrap();
        set(&book, AT, 5).unwrap();
        let second = snapshot(&book, AT).unwrap();
        assert!(std::ptr::eq(entry.values().as_deref().unwrap(), first.values().as_deref().unwrap()));
        assert_eq!(first.generation, second.generation);
        assert!(first.sequence < second.sequence);
        assert_eq!(first.values().as_deref(), Some(&3));
        assert_eq!(second.values().as_deref(), Some(&5));
    }

    #[test]
    fn a_setter_after_exit_cannot_change_the_frozen_walk() {
        let book = Book::<Saved>::new();
        set(&book, AT, 3).unwrap();
        let frozen = vec![(2, snapshot(&book, AT).unwrap())];
        set(&book, AT, 5).unwrap();
        assert_eq!(frozen[0].1.values().as_deref(), Some(&3));
        assert_eq!(snapshot(&book, AT).unwrap().values().as_deref(), Some(&5));
    }

    #[test]
    fn an_unchanged_setter_keeps_the_frozen_field_and_advances_order() {
        let book = Book::<Saved>::new();
        set(&book, AT, 3).unwrap();
        let first = snapshot(&book, AT).unwrap();
        set(&book, AT, 3).unwrap();
        let second = snapshot(&book, AT).unwrap();
        assert!(std::ptr::eq(first.values().as_deref().unwrap(), second.values().as_deref().unwrap()));
        assert!(first.sequence < second.sequence);
    }

    #[test]
    fn field_pool_exhaustion_preserves_the_older_snapshot() {
        static SMALL: OnceLock<Pool<u32>> = OnceLock::new();
        static LIVE: AtomicUsize = AtomicUsize::new(0);
        static PEAK: AtomicUsize = AtomicUsize::new(0);
        let pool = SMALL.get_or_init(|| Pool::new(1, &LIVE, &PEAK));
        let book = Book::<Saved>::new();
        book.apply(AT, |_| true, |state, _| update_field(state, pool, 1, 0)).unwrap();
        let frozen = snapshot(&book, AT).unwrap();
        let failure = book.apply(AT, |_| true, |state, _| update_field(state, pool, 2, 0)).unwrap_err();
        assert_eq!(failure.why, Loss::Full);
        assert_eq!(frozen.values().as_deref(), Some(&1));
        assert_eq!(snapshot(&book, AT), Err(Loss::Full));
    }

    #[test]
    fn a_late_unknown_loss_does_not_poison_the_next_arm() {
        let book = Book::<u64>::new();
        book.prepare(7);
        book.invalidate(7, None);
        assert_eq!(book.unknown_loss(7), 1);
        book.prepare(8);
        book.invalidate(7, None);
        assert_eq!(book.unknown_loss(8), 0);
        book.invalidate(8, None);
        assert_eq!(book.unknown_loss(8), 1);
    }

    #[test]
    fn a_capture_gap_starts_unknown_until_a_reaching_setter() {
        let book = Book::<Saved>::new();
        set(&book, AT, 3).unwrap();
        let again = Observation { epoch: 2, ..AT };
        let unknown = snapshot(&book, again).unwrap();
        assert_eq!(unknown.unset, UNKNOWN_SINCE_ENABLE);
        assert_eq!(unknown.values().as_deref(), None);
        set(&book, again, 5).unwrap();
        assert_eq!(snapshot(&book, again).unwrap().values().as_deref(), Some(&5));
    }
}

#[cfg(test)]
mod lifetime_tests {
    use super::*;

    const FIRST: Observation = Observation { epoch: 1, encoder: 16, cb: 32, mapping: 3, producer: 4 };

    fn peers() -> Vec<Observation> {
        let bucket = |encoder| hash(encoder) >> (64 - ENCODER_BUCKETS.ilog2());
        (16..).step_by(8).filter(|&encoder| bucket(encoder) == bucket(FIRST.encoder))
            .take(WAYS + 1).map(|encoder| Observation { encoder, ..FIRST }).collect()
    }

    fn capture(book: &Book<()>, observation: Observation) -> Result<Lifetime, Failure> {
        book.observe(observation, |_| true, |snapshot| Ok(Lifetime {
            epoch: observation.epoch, encoder: observation.encoder, cb: observation.cb,
            generation: snapshot.generation,
        }))
    }

    #[test]
    fn submit_releases_the_slot_and_cannot_retire_a_reused_address() {
        let book = Book::new();
        let peers = peers();
        let ticket = capture(&book, peers[0]).unwrap();
        for &peer in &peers[1..WAYS] {
            capture(&book, peer).unwrap();
        }
        book.retire(ticket).unwrap();
        capture(&book, peers[WAYS]).unwrap();
        book.retire(capture(&book, peers[1]).unwrap()).unwrap();
        book.begin_generation(peers[0]).unwrap();
        let new = capture(&book, peers[0]).unwrap();
        book.retire(ticket).unwrap();
        assert_eq!(capture(&book, peers[0]).unwrap(), new);
    }

    #[test]
    fn busy_stale_retirement_cannot_invalidate_the_next_generation() {
        let book = Book::new();
        let ticket = capture(&book, FIRST).unwrap();
        book.begin_generation(FIRST).unwrap();
        let current = capture(&book, FIRST).unwrap();
        book.with(FIRST, false, |_| {
            assert_eq!(book.retire(ticket).unwrap_err().why, Loss::Busy);
            Ok(())
        }).unwrap();
        assert_eq!(capture(&book, FIRST).unwrap(), current);
    }

    #[test]
    fn full_bucket_marks_the_failed_address_only() {
        let book = Book::new();
        let peers = peers();
        let occupants: Vec<_> = peers[..WAYS].iter().map(|&peer| capture(&book, peer).unwrap()).collect();
        let rejected = capture(&book, peers[WAYS]).unwrap_err();
        assert_eq!(rejected.why, Loss::Full);
        assert!(rejected.first);
        assert!(!capture(&book, peers[WAYS]).unwrap_err().first);
        assert_eq!(capture(&book, peers[1]).unwrap(), occupants[1]);
        book.retire(occupants[0]).unwrap();
        let failure = capture(&book, peers[WAYS]).unwrap_err();
        assert_eq!(failure.why, Loss::MissedObservation);
        assert!(!failure.first);
        book.begin_generation(peers[WAYS]).unwrap();
        assert!(capture(&book, peers[WAYS]).is_ok());
    }

    #[test]
    fn mark_cells_can_be_reused_even_after_a_late_old_epoch_loss() {
        let book = Book::new();
        book.prepare(FIRST.epoch);
        capture(&book, FIRST).unwrap();
        book.invalidate(FIRST.epoch, Some(FIRST.encoder));
        let next = Observation { epoch: FIRST.epoch + 1, ..FIRST };
        book.prepare(next.epoch);
        assert!(book.marks.iter().all(|mark| mark.encoder.load(Relaxed) == 0));
        let ticket = capture(&book, next).unwrap();
        book.invalidate(FIRST.epoch, Some(FIRST.encoder));
        assert_eq!(capture(&book, next).unwrap(), ticket);
        book.invalidate(next.epoch, Some(FIRST.encoder));
        assert_eq!(capture(&book, next).unwrap_err().why, Loss::MissedObservation);
    }

    #[test]
    fn a_book_call_without_a_witness_judges_a_producer_change_as_it_always_did() {
        let book = Book::<()>::new();
        capture(&book, FIRST).unwrap();
        let other = Observation { producer: 8, ..FIRST };
        assert_eq!(capture(&book, other).unwrap_err().why, Loss::Writer);
        assert_eq!(capture(&book, FIRST).unwrap_err().why, Loss::Writer);
    }

    #[test]
    fn known_loss_leaves_the_other_encoders_readable() {
        let book = Book::new();
        let peers = peers();
        capture(&book, peers[0]).unwrap();
        let other = capture(&book, peers[1]).unwrap();
        book.invalidate(FIRST.epoch, Some(peers[0].encoder));
        for _ in 0..2 {
            let failure = capture(&book, peers[0]).unwrap_err();
            assert_eq!(failure.why, Loss::MissedObservation);
            assert!(!failure.first);
            assert_eq!(capture(&book, peers[1]).unwrap(), other);
        }
    }
}

#[cfg(test)]
mod handoff_tests {
    use super::*;

    const A: Observation = Observation { epoch: 41, encoder: 0x10, cb: 0x20, mapping: 3, producer: 4 };
    const B: Observation = Observation { producer: 8, ..A };
    fn nobody_retired(_: u64) -> bool { false }
    const NOT_RETIRED: &dyn Fn(u64) -> bool = &nobody_retired;

    fn set(book: &Book<u32>, at: Observation, thread: u64, retired: &dyn Fn(u64) -> bool, value: u32) -> Result<(), Loss> {
        let witness = Witness { thread, site: Site::Setter, retired };
        book.apply_on(at, &witness, |_| true, |data, _| { *data = value; Ok(true) }).map_err(|failure| failure.why)
    }

    fn read(book: &Book<u32>, at: Observation, thread: u64, retired: &dyn Fn(u64) -> bool) -> Result<u32, Loss> {
        let witness = Witness { thread, site: Site::Reader, retired };
        book.observe_on(at, &witness, |_| true, |snapshot| Ok(*snapshot.values())).map_err(|failure| failure.why)
    }

    #[test]
    fn a_producer_that_follows_on_the_same_thread_inherits_the_state_and_the_old_one_may_return_there() {
        let book = Book::<u32>::new();
        set(&book, A, 10, NOT_RETIRED, 3).unwrap();
        // Positive: the next producer on that thread sees what the first one set, and may set on top of it.
        assert_eq!(read(&book, B, 10, NOT_RETIRED), Ok(3));
        set(&book, B, 10, NOT_RETIRED, 5).unwrap();
        assert_eq!(read(&book, B, 10, NOT_RETIRED), Ok(5));
        // Same thread again: the first producer's return is ordered too, and it sees the newer value.
        assert_eq!(read(&book, A, 10, NOT_RETIRED), Ok(5));
    }

    #[test]
    fn a_producer_on_another_thread_stays_refused_and_the_generation_stays_lost() {
        let book = Book::<u32>::new();
        set(&book, A, 10, NOT_RETIRED, 3).unwrap();
        assert_eq!(read(&book, B, 11, NOT_RETIRED), Err(Loss::Writer));
        // Sticky, as before: neither producer repairs it, on any thread, until a new generation begins.
        assert_eq!(read(&book, A, 10, NOT_RETIRED), Err(Loss::Writer));
        assert_eq!(read(&book, B, 10, NOT_RETIRED), Err(Loss::Writer));
        book.begin_generation(A).unwrap();
        assert_eq!(read(&book, B, 11, NOT_RETIRED), Ok(0));
    }

    #[test]
    fn a_return_from_another_thread_after_a_handoff_is_refused() {
        let book = Book::<u32>::new();
        set(&book, A, 10, NOT_RETIRED, 3).unwrap();
        assert_eq!(read(&book, B, 10, NOT_RETIRED), Ok(3));
        // The first producer resumed elsewhere: the generation names the second one now and nothing orders them.
        assert_eq!(set(&book, A, 12, NOT_RETIRED, 7), Err(Loss::Writer));
        assert_eq!(read(&book, B, 10, NOT_RETIRED), Err(Loss::Writer));
    }

    #[test]
    fn a_retired_predecessor_proves_a_handoff_across_threads_and_only_that_one() {
        let book = Book::<u32>::new();
        set(&book, A, 10, NOT_RETIRED, 3).unwrap();
        // Another producer's retirement says nothing about this encoder's.
        assert_eq!(read(&book, B, 11, &|who| who == 5 || who == 8), Err(Loss::Writer));

        let book = Book::<u32>::new();
        set(&book, A, 10, NOT_RETIRED, 3).unwrap();
        assert_eq!(read(&book, B, 11, &|who| who == A.producer), Ok(3));
        // The retired producer cannot come back: the generation names the later one, which is not retired and is
        // on another thread.
        assert_eq!(set(&book, A, 10, &|who| who == A.producer, 9), Err(Loss::Writer));
    }

    #[test]
    fn an_unknown_thread_or_no_producer_is_never_ordered() {
        let book = Book::<u32>::new();
        set(&book, A, 0, NOT_RETIRED, 3).unwrap();
        // Two unknown threads are not one thread.
        assert_eq!(read(&book, B, 0, NOT_RETIRED), Err(Loss::Writer));

        let book = Book::<u32>::new();
        set(&book, A, 10, NOT_RETIRED, 3).unwrap();
        // No producer is refused even on the proved thread and with every producer retired.
        let nobody = Observation { producer: 0, ..A };
        assert_eq!(read(&book, nobody, 10, &|_| true), Err(Loss::Writer));
        assert_eq!(read(&book, A, 10, &|_| true), Err(Loss::Writer));
    }

    #[test]
    fn a_handoff_still_needs_the_same_command_buffer_and_unmoved_bytes() {
        let book = Book::<u32>::new();
        set(&book, A, 10, NOT_RETIRED, 3).unwrap();
        // Another command buffer or none: the encoder check comes first, as for a single producer.
        let other_cb = Observation { cb: 0x28, ..B };
        assert_eq!(read(&book, other_cb, 10, NOT_RETIRED), Err(Loss::Encoder));

        let book = Book::<u32>::new();
        set(&book, A, 10, NOT_RETIRED, 3).unwrap();
        // The encoder and command buffer bytes the state was read from must be unmoved for the later producer too.
        let witness = Witness { thread: 10, site: Site::Reader, retired: NOT_RETIRED };
        let moved = book.observe_on(B, &witness, |_| false, |snapshot| Ok(*snapshot.values()));
        assert_eq!(moved.unwrap_err().why, Loss::Mapping);
    }
}
