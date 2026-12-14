//! Capture the title's section argument array at publication.

use std::cell::Cell;
use std::fmt::Write;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use crate::gpu::flightrec;
use super::super::cost::reader as cost;
use std::sync::{LazyLock, OnceLock};

use super::super::game::{INDEXED_INDIRECT_BYTES, TraceId};
use super::super::span::Mailbox;
use super::sites::{self, Abi, Fingerprint, HookArgs};
use super::state::{Loss, occupied_slot};
use super::types::{
    Capture, CaptureFailure, Field, FieldState, FrozenMember, LowerLeaf, ReaderSite, Source, Value,
};

const PUBLICATION_RVA: u64 = 0xa237ee;
const RANGE_RVA: u64 = 0xad8c77;
const RETIRE_RVA: u64 = 0xade6cf;
const RETIRE_CALL: u64 = 0xade6d6;
const CULL_RVA: u64 = 0xa0d6e7;
const ALLOC_SIZE_RVA: u64 = 0xa23ece;
const ALLOC_RVA: u64 = 0xa23ed9;
const RETURN_RVA: u64 = 0xadbefa;
const RECORD_BYTES: usize = INDEXED_INDIRECT_BYTES as usize;
const ADDRESS_MASK: u64 = (1 << 48) - 1;
const PUBLICATION_SLOTS: usize = 4096;
pub(super) const REGISTRATION_CAPACITY: usize = 2 * PUBLICATION_SLOTS;
// 16 MiB of payload, reserved at install. A section larger than one
// slot is refused before its source is read.
pub(in crate::gpu::native_pass) const COPY_CAPACITY: usize = 4096;
const CULL_BYTES: u64 = 0x493e0;

#[derive(Clone, Copy, Default, PartialEq)]
pub(super) struct State;

impl super::state::VersionFields for State {
    type Frozen = ();
    fn install_versions() -> usize { 0 }
    fn read(_: &()) -> Option<Self> { None }
    fn write(_: &mut (), _: Self) -> Result<bool, Loss> { Ok(false) }
}


const SCALAR_ABI: Abi = Abi {
    xmm: 0,
    prologue_stack_bytes: 0,
};

pub(super) fn install() {
    PUBLICATIONS.get_or_init(Publications::new);
    let _ = &*SITES;
}

const fn site(
    rva: u64, len: usize, hash: u64, abi: Abi,
    handler: fn(&HookArgs<'_>, &Capture<State>) -> Result<(), CaptureFailure>,
) -> ReaderSite<State> {
    ReaderSite { code: Fingerprint { rva, len, hash }, abi, handler }
}

pub(super) static SITES: LazyLock<[ReaderSite<State>; 8]> = LazyLock::new(|| [
    site(ALLOC_SIZE_RVA, 6, 0x5d699357d2d00279, SCALAR_ABI, capture_allocation_size),
    site(ALLOC_RVA, 8, 0xf1181f72802e1c01, SCALAR_ABI, capture_allocation),
    // +adb2f5 completes the writer before +adbef8 calls the publisher.
    // Both section stores (+a237e4 and +a237e9) precede this hook.
    site(PUBLICATION_RVA, 9, 0x67353f4b4cbeeab5, SCALAR_ABI, capture_publication),
    site(RANGE_RVA, 8, 0x3300918c9b9a0590, SCALAR_ABI, capture_range),
    site(RETIRE_RVA, 7, 0x02dcf1349269e843, SCALAR_ABI, stage_retirement),
    site(RETIRE_CALL, 5, 0x16560bbbac057752, SCALAR_ABI, capture_retirement),
    site(CULL_RVA, 9, 0x0e5e8ade3f90793d, Abi { xmm: 1, ..SCALAR_ABI }, capture_cull),
    *diagnostic::SITE,
]);

pub(super) const CALLERS: &[Fingerprint] = &[
    Fingerprint { rva: RETIRE_RVA, len: 20, hash: 0xd2d257aa694418ea },
    Fingerprint { rva: 0xa0d6df, len: 17, hash: 0x5d5c4c446764f457 },
    // The writer stores its allocation in scratch+0x48 before filling it.
    Fingerprint {
        rva: 0xa23eb5,
        len: 45,
        hash: 0x277e3108301d9e56,
    },
    Fingerprint {
        rva: 0xadb2c4,
        len: 51,
        hash: 0x22a73d8f60278a0c,
    },
    Fingerprint {
        rva: 0xa24204,
        len: 32,
        hash: 0x78988f81368b8817,
    },
    Fingerprint {
        rva: 0xa247e0,
        len: 12,
        hash: 0x45cac9f0bc81a4bb,
    },
    // The caller and thunk supply R14 as well as builder and section.
    Fingerprint {
        rva: 0xa24260,
        len: 46,
        hash: 0xbb576542a789565c,
    },
    Fingerprint {
        rva: 0xa24800,
        len: 12,
        hash: 0x45cac9f0bc81a4bb,
    },
    Fingerprint {
        rva: 0xadbe39,
        len: 263,
        hash: 0xa331c9533bd02b1c,
    },
    Fingerprint {
        rva: 0xa237cf,
        len: 26,
        hash: 0x3bf2b7325e36a363,
    },
    Fingerprint {
        rva: 0xad8ef4,
        len: 34,
        hash: 0x157140ed946df613,
    },
];

pub(super) mod diagnostic {
    use super::*;


    const SLOTS: usize = 4096;

    #[derive(Clone, Copy)]
    pub(in crate::gpu::native_pass) struct Record {
        pub(in crate::gpu::native_pass) epoch: u64,
        pub(in crate::gpu::native_pass) address: u64,
        pub(in crate::gpu::native_pass) scratch: u64,
        pub(in crate::gpu::native_pass) bytes: [u8; RECORD_BYTES],
    }

    static EVENTS: OnceLock<Box<[Mailbox<Option<Record>>]>> = OnceLock::new();
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    static OCCUPIED: AtomicUsize = AtomicUsize::new(0);

    pub(super) fn memory_usage() -> crate::gpu::native_pass::memory::Usage {
        EVENTS.get().map_or_else(Default::default, |rows| crate::gpu::native_pass::memory::Usage::new(
            OCCUPIED.load(Ordering::Relaxed), size_of_val(&**rows),
        ))
    }

    pub(in crate::gpu::native_pass) static SITE: LazyLock<ReaderSite<State>> =
        LazyLock::new(|| {
            EVENTS.get_or_init(|| (0..SLOTS).map(|_| occupied_slot(None)).collect());
            ReaderSite {
                code: Fingerprint {
                    rva: 0xa23f00,
                    len: 8,
                    hash: 0xccff0fe660f8637f,
                },
                abi: SCALAR_ABI,
                handler: completed,
            }
        });

    pub(in crate::gpu::native_pass) const CALLERS: &[Fingerprint] = &[
        // Both the ordinary writer and the alternate-slice path reach the hook.
        Fingerprint {
            rva: 0xa23f11,
            len: 138,
            hash: 0x6e80260170d8d7ab,
        },
    ];

    fn record(slot: &mut Option<Record>, event: Record) -> Result<(), Loss> {
        if let Some(prior) = slot {
            if prior.epoch == event.epoch {
                return Err(Loss::Full);
            }
            if prior.epoch > event.epoch {
                return Err(Loss::Generation);
            }
        }
        *slot = Some(event);
        Ok(())
    }

    fn completed(args: &HookArgs<'_>, reader: &Capture<State>) -> Result<(), CaptureFailure> {
        let result = (|| {
            let rows = EVENTS.get().ok_or(Loss::Generation)?;
            let address = args.gpr(14);
            let bytes = reader.read(address).ok_or(Loss::Mapping)?;
            let event = Record {
                epoch: args.epoch,
                address,
                scratch: args.gpr(15),
                bytes,
            };
            let index = NEXT.fetch_add(1, Ordering::Relaxed) % rows.len();
            rows[index]
                .try_update(|slot| {
                    let vacant = slot.is_none();
                    record(slot, event)?;
                    if vacant { OCCUPIED.fetch_add(1, Ordering::Relaxed); }
                    Ok(())
                })
                .ok_or(Loss::Busy)?
        })();
        // These observations are independent of the frozen encoder state.
        result.map_err(|reason| CaptureFailure {
            reason,
            state_invalidated: true,
            encoder: None,
            first: true,
        })
    }

    #[cfg(test)]
    #[test]
    fn separate_site_retains_one_epoch_without_overwrite() {
        assert_eq!(SITES.iter().filter(|site| site.code.rva == SITE.code.rva).count(), 1);
        let mut slot = None;
        let first = Record {
            epoch: 1,
            address: 0x4000,
            scratch: 0x2000,
            bytes: [0; RECORD_BYTES],
        };
        let later = Record {
            epoch: 2,
            address: 0x4014,
            ..first
        };
        assert_eq!(record(&mut slot, first), Ok(()));
        assert_eq!(record(&mut slot, first), Err(Loss::Full));
        assert_eq!(record(&mut slot, later), Ok(()));
        assert_eq!(record(&mut slot, first), Err(Loss::Generation));
        assert_eq!(slot.unwrap().address, later.address);
    }
}

const fn raw(name: &'static str, word: u8) -> Field {
    Field {
        name, source: Source::CardData, slot: None, face: None,
        next_rva: RANGE_RVA as u32, lower: LowerLeaf::RawArgument(word), resolve: None,
    }
}

pub(super) const FIELDS: &[Field] = &[
    Field {
        name: "argument.offset", source: Source::Title, slot: None, face: None,
        next_rva: 0xad8ef4, lower: LowerLeaf::ArgumentOffset, resolve: None,
    },
    raw("argument.index_count", 0),
    raw("argument.instance_count", 1),
    raw("argument.first_index", 2),
    raw("argument.vertex_offset", 3),
    raw("argument.first_instance", 4),
];

pub(super) fn capture(
    site: &ReaderSite<State>,
    args: &HookArgs<'_>,
    reader: &Capture<State>,
) -> Result<(), CaptureFailure> {
    (site.handler)(args, reader)
}


#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_pass) enum Failure {
    Read,
    Bounds,
    Generation,
    Busy,
    Capacity,
    NoAllocation,
    NoPublication,
    Retired,
    NoRange,
    NoWitness,
    OtherRange,
    Remapped,
}

impl Failure {
    const ALL: [Self; 12] = [
        Self::Read, Self::Bounds, Self::Generation, Self::Busy, Self::Capacity,
        Self::NoAllocation, Self::NoPublication, Self::Retired, Self::NoRange,
        Self::NoWitness, Self::OtherRange, Self::Remapped,
    ];

    pub(in crate::gpu::native_pass) fn name(self) -> &'static str {
        match self {
            Self::Read => "checked_read_failed",
            Self::Bounds => "record_range_invalid",
            Self::Generation => "generation_changed",
            Self::Busy => "receipt_busy",
            Self::Capacity => "copy_capacity",
            Self::NoAllocation => "allocation_unobserved",
            Self::NoPublication => "publication_unobserved",
            Self::Retired => "retired_before_draw",
            Self::NoRange => "draw_range_unobserved",
            Self::NoWitness => "joined_raw_words_unavailable",
            Self::OtherRange => "joined_record_address_changed",
            Self::Remapped => "publication_mapping_lifetime",
        }
    }

    pub(super) fn trace(self) -> TraceId {
        TraceId { reason: self.name(), next_rva: RANGE_RVA as u32 }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Allocation {
    scratch: u64,
    base: u64,
    epoch: u64,
    mapping: u64,
    generation: u64,
    count: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_pass) struct Publication {
    section: u64,
    allocation: Allocation,
    generation: u64,
    count: u16,
}

pub(in crate::gpu::native_pass) type DrawRange = Result<Publication, Failure>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_pass) struct RecordCopy {
    pub(in crate::gpu::native_pass) base: u64,
    pub(in crate::gpu::native_pass) words: [u32; 5],
    reaching: Publication,
}

impl RecordCopy {
    pub(in crate::gpu::native_pass) fn reaching(self) -> Publication {
        self.reaching
    }

    #[cfg(test)]
    pub(in crate::gpu::native_pass) fn test_publication() -> Publication {
        Publication {
            section: 1,
            allocation: Allocation { scratch: 1, base: 0x2000, epoch: 1, mapping: 1, generation: 1, count: 204 },
            generation: 1,
            count: 204,
        }
    }

    pub(super) fn cull_publication(self) -> (u64, u64, u64, u64, u64) {
        let id = self.reaching;
        (id.section, u64::from(id.count) * RECORD_BYTES as u64, id.allocation.mapping,
            id.allocation.generation, id.generation)
    }

    pub(super) fn publication_generation(self) -> u64 {
        self.reaching.generation
    }
}

#[derive(Clone, Copy)]
struct Retirement {
    epoch: u64,
    section: u64,
    base: u64,
    allocation: u64,
    publication: u64,
}

impl Retirement {
    fn matches(self, epoch: u64, section: u64, base: u64) -> bool {
        (self.epoch, self.section, self.base) == (epoch, section, base)
    }
}

struct Slot {
    current: Option<Publication>,
    retired: Option<Retirement>,
    bytes: [u8; COPY_CAPACITY],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Range {
    base: u64,
    end: u64,
}

impl Range {
    fn new(base: u64, bytes: u64) -> Option<Self> {
        let end = base.checked_add(bytes)?;
        (base != 0 && end <= ADDRESS_MASK + 1 && bytes != 0).then_some(Self { base, end })
    }

    fn intersects(self, other: Self) -> bool {
        self.base < other.end && other.base < self.end
    }
}

struct RangeLog<T>(Box<[Mailbox<Option<(u64, T)>>]>, AtomicUsize);

impl<T: Copy + PartialEq> RangeLog<T> {
    fn new(capacity: usize) -> Self {
        Self((0..capacity).map(|_| occupied_slot(None)).collect(), AtomicUsize::new(0))
    }

    fn note(&self, key: u64, epoch: u64, value: T) -> Option<()> {
        let first = hash(key, self.0.len());
        for step in 0..4 {
            if self.0[(first + step) % self.0.len()].try_update(|slot| {
                if slot.is_some_and(|(tag, prior)| tag >= epoch && (tag != epoch || prior != value)) {
                    return false;
                }
                if slot.is_none() { self.1.fetch_add(1, Ordering::Relaxed); }
                *slot = Some((epoch, value));
                true
            }) == Some(true) {
                return Some(());
            }
        }
        None
    }

    fn memory_usage(&self) -> super::super::memory::Usage {
        super::super::memory::Usage::new(self.1.load(Ordering::Relaxed), size_of_val(&*self.0))
    }

    fn values(&self, epoch: u64) -> Option<Vec<T>> {
        let mut values = Vec::new();
        for slot in &self.0 {
            if let Some((tag, value)) = slot.try_update(|slot| *slot)? && tag == epoch {
                values.push(value);
            }
        }
        Some(values)
    }
}

struct Publications {
    allocations: Box<[Mailbox<Option<Allocation>>]>,
    slots: Box<[Mailbox<Slot>]>,
    sections: RangeLog<(u64, Range)>,
    culls: RangeLog<Range>,
    serial: AtomicU64,
    lost_generation: AtomicU64,
    live: AtomicUsize,
}

static PUBLICATIONS: OnceLock<Publications> = OnceLock::new();

pub(super) fn memory_usage() -> (super::super::memory::Usage, super::super::memory::Usage) {
    let publications = PUBLICATIONS.get().map_or_else(Default::default, |book| {
        [super::super::memory::Usage::new(book.live.load(Ordering::Relaxed),
            size_of_val(&*book.slots) + size_of_val(&*book.allocations)),
            book.sections.memory_usage(), book.culls.memory_usage()].into_iter().sum()
    });
    (publications, diagnostic::memory_usage())
}

fn hash(key: u64, slots: usize) -> usize {
    let hash = (key >> 3).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    (hash >> (64 - slots.ilog2())) as usize
}

impl Publications {
    fn new() -> Self {
        Self {
            allocations: (0..PUBLICATION_SLOTS).map(|_| occupied_slot(None)).collect(),
            slots: (0..PUBLICATION_SLOTS).map(|_| occupied_slot(Slot {
                current: None, retired: None, bytes: [0; COPY_CAPACITY],
            })).collect(),
            sections: RangeLog::new(PUBLICATION_SLOTS),
            culls: RangeLog::new(32),
            serial: AtomicU64::new(1),
            lost_generation: AtomicU64::new(0),
            live: AtomicUsize::new(0),
        }
    }

    fn slot(&self, section: u64) -> &Mailbox<Slot> {
        &self.slots[hash(section, self.slots.len())]
    }

    fn allocation(&self, scratch: u64) -> &Mailbox<Option<Allocation>> {
        &self.allocations[hash(scratch, self.allocations.len())]
    }

    fn generation(&self) -> u64 {
        self.serial.fetch_add(1, Ordering::Relaxed)
    }

    fn lose_observation(&self) {
        self.lost_generation.fetch_max(self.generation(), Ordering::Release);
        sites::registration_stale();
    }

    fn reaches(&self, publication: Publication) -> bool {
        publication.generation > self.lost_generation.load(Ordering::Acquire)
    }

    fn store(
        &self, section: u64, epoch: u64, stats: Option<&HookArgs<'_>>,
        capture: impl FnOnce(&mut [u8], u64) -> Result<Publication, Failure>,
    ) -> Result<Publication, Failure> {
        self.slot(section).try_update(|slot| {
            if slot.current.is_some_and(|prior| prior.allocation.epoch > epoch) {
                return Err(Failure::Generation);
            }
            if slot.current.is_some_and(|prior| prior.allocation.epoch == epoch && prior.section != section) {
                return Err(Failure::Capacity);
            }
            // A failed replacement cannot reuse the previous data.
            let replaced = slot.current.take().is_some();
            // An in-flight capture cannot publish across a recorded loss.
            let generation = self.generation();
            let publication = capture(&mut slot.bytes, generation)
                .and_then(|publication| self.reaches(publication).then_some(publication).ok_or(Failure::Generation))
                .inspect_err(|_| {
                    if replaced {
                        self.live.fetch_sub(1, Ordering::Relaxed);
                        if stats.is_some() { sites::remove_registration_entry(); }
                    }
                })?;
            slot.current = Some(publication);
            if !replaced { self.live.fetch_add(1, Ordering::Relaxed); }
            slot.retired = None;
            if let Some(args) = stats {
                args.registered(1, !replaced);
            }
            Ok(publication)
        }).unwrap_or_else(|| {
            self.lose_observation();
            Err(Failure::Busy)
        })
    }

    fn invalidate_section(&self, section: u64, epoch: u64) {
        if self.slot(section).try_update(|slot| {
            if slot.current.is_some_and(|id| id.section == section && id.allocation.epoch == epoch) {
                slot.current = None;
                self.live.fetch_sub(1, Ordering::Relaxed);
                sites::remove_registration_entry();
            }
        }).is_none() {
            self.lose_observation();
        }
    }

    fn draw_range(&self, epoch: u64, mapping: u64, section: u64, base: u64, count: u16) -> DrawRange {
        let generation = sites::REGISTRATION_GENERATION;
        let result = (|| {
            if !sites::registration_reaches(epoch) {
                return Err(Failure::Generation);
            }
            self.slot(section).try_update(|slot| {
                if slot.retired.is_some_and(|retired| retired.matches(generation, section, base)) {
                    return Err(Failure::Retired);
                }
                let id = slot.current.filter(|id| id.section == section).ok_or(Failure::NoPublication)?;
                if id.allocation.mapping != mapping {
                    return Err(Failure::Remapped);
                }
                if id.allocation.epoch != generation || id.allocation.base != base || id.count != count || !self.reaches(id) {
                    return Err(Failure::Generation);
                }
                Ok(id)
            }).ok_or(Failure::Busy)?
        })();
        result.inspect_err(|&reason| note_registration_refusal(reason))
    }

    fn retire(
        &self, epoch: u64, section: u64, base: u64, observed: Option<u64>, count: bool,
    ) -> Result<bool, Failure> {
        self.slot(section).try_update(|slot| {
            if slot.current.is_some_and(|p| p.allocation.epoch > epoch) {
                return Err(Failure::Generation);
            }
            let retiring = slot.current.filter(|id| id.section == section && id.allocation.epoch == epoch);
            if let Some(id) = retiring {
                if id.allocation.base != base || observed.is_some_and(|generation| generation != id.generation) {
                    return Err(Failure::Generation);
                }
                slot.current = None;
                self.live.fetch_sub(1, Ordering::Relaxed);
                slot.retired = Some(Retirement {
                    epoch, section, base, allocation: id.allocation.generation, publication: id.generation,
                });
                if count {
                    sites::remove_registration_entry();
                }
            } else if slot.current.is_none_or(|p| p.allocation.epoch < epoch) && slot.retired.is_none() {
                slot.retired = Some(Retirement { epoch, section, base, allocation: 0, publication: 0 });
            }
            Ok(retiring.is_some())
        }).unwrap_or_else(|| {
            self.lose_observation();
            Err(Failure::Busy)
        })
    }

    fn record(&self, id: Publication, bit: u16, mapping: u64) -> Result<RecordCopy, Failure> {
        if id.allocation.mapping != mapping {
            return Err(Failure::Remapped);
        }
        if id.allocation.epoch != sites::REGISTRATION_GENERATION {
            return Err(Failure::Generation);
        }
        self.slot(id.section).try_update(|slot| {
            if slot.retired.is_some_and(|retired| retired.matches(id.allocation.epoch, id.section, id.allocation.base)) {
                return Err(Failure::Retired);
            }
            if slot.current != Some(id) || !self.reaches(id) {
                return Err(Failure::Generation);
            }
            if bit >= id.count {
                return Err(Failure::Bounds);
            }
            let start = usize::from(bit) * RECORD_BYTES;
            let bytes = &slot.bytes[start..start + RECORD_BYTES];
            let words = std::array::from_fn(|i| u32::from_le_bytes(bytes[4 * i..][..4].try_into().unwrap()));
            Ok(RecordCopy { base: id.allocation.base, words, reaching: id })
        }).ok_or(Failure::Busy)?
    }
}

pub(super) fn cull_lifetime(copy: RecordCopy) -> super::cull::Lifetime {
    use super::cull::Lifetime;
    let id = copy.reaching;
    let Some(book) = PUBLICATIONS.get() else { return Lifetime::Unknown; };
    if !book.reaches(id) {
        return Lifetime::Unknown;
    }
    book.slot(id.section).try_update(|slot| {
        if let Some(current) = slot.current.filter(|current| current.section == id.section) {
            if current.allocation.generation == id.allocation.generation && current.generation == id.generation {
                Lifetime::Live(id.generation)
            } else if current.generation != id.generation {
                Lifetime::Live(current.generation)
            } else {
                Lifetime::Unknown
            }
        } else if slot.retired.is_some_and(|retired| {
            retired.matches(id.allocation.epoch, id.section, id.allocation.base)
                && retired.allocation == id.allocation.generation && retired.publication == id.generation
        }) {
            // The retire hook brackets the call, but it has no accepted GPU position.
            // A tombstone first seen after issue cannot prove retirement before issue.
            Lifetime::RetirementOrderUnknown
        } else {
            Lifetime::Unknown
        }
    }).unwrap_or(Lifetime::Unknown)
}

fn note_registration_refusal(reason: Failure) {
    match reason {
        Failure::Generation | Failure::Retired => sites::registration_stale(),
        Failure::Remapped => sites::registration_remap(),
        _ => {}
    }
}

fn item_count(list: [u8; 16]) -> Option<u16> {
    let start = u64::from_le_bytes(list[..8].try_into().unwrap());
    let end = u64::from_le_bytes(list[8..].try_into().unwrap());
    let bytes = end.checked_sub(start)?;
    if bytes % 8 != 0 || (bytes != 0 && (start == 0 || start % 8 != 0)) {
        return None;
    }
    u16::try_from(bytes / 8).ok()
}

fn checked_address(base: u64, offset: u64) -> Option<u64> {
    base.checked_add(offset).filter(|_| base != 0)
}

#[derive(Clone, Copy)]
struct AllocationSize {
    epoch: u64,
    mapping: u64,
    scratch: u64,
    count: u16,
}

thread_local! {
    static ALLOCATION_SIZE: Cell<Option<AllocationSize>> = const { Cell::new(None) };
}

fn capture_allocation_size(args: &HookArgs<'_>, reader: &Capture<State>) -> Result<(), CaptureFailure> {
    // RAX is the count after (end - begin) >> 3 and before the
    // displaced shl/lea compute the allocation's 20 * count bytes.
    ALLOCATION_SIZE.set(u16::try_from(args.gpr(0)).ok().map(|count| AllocationSize {
        epoch: args.epoch, mapping: reader.mapping(), scratch: args.gpr(15), count,
    }));
    Ok(())
}

fn capture_allocation(args: &HookArgs<'_>, reader: &Capture<State>) -> Result<(), CaptureFailure> {
    let Some(book) = PUBLICATIONS.get() else { return Ok(()); };
    let scratch = args.gpr(15);
    let base = args.gpr(0) & ADDRESS_MASK;
    let epoch = args.epoch;
    let size = ALLOCATION_SIZE.take().filter(|size| {
        size.scratch == scratch && size.epoch == epoch && size.mapping == reader.mapping()
    });
    // An unmatched return invalidates the older stamp for this scratch.
    let allocation = size.map(|size| Allocation {
        scratch, base, epoch, mapping: size.mapping, generation: book.generation(), count: size.count,
    });
    book.allocation(scratch).try_update(|slot| {
        if slot.is_some_and(|prior| prior.mapping > reader.mapping()) {
            return Err(Loss::Mapping);
        }
        if slot.is_some_and(|prior| prior.scratch != scratch && prior.mapping == reader.mapping()) {
            return Err(Loss::Full);
        }
        match (slot.is_some(), allocation.is_some()) {
            (false, true) => {
                book.live.fetch_add(1, Ordering::Relaxed);
                args.registered(1, true);
            }
            (true, false) => {
                book.live.fetch_sub(1, Ordering::Relaxed);
                sites::remove_registration_entry();
            }
            (true, true) => args.registered(1, false),
            (false, false) => {}
        }
        *slot = allocation;
        Ok(())
    }).unwrap_or_else(|| {
        book.lose_observation();
        Err(Loss::Busy)
    })?;
    Ok(())
}

fn capture_publication(args: &HookArgs<'_>, reader: &Capture<State>) -> Result<(), CaptureFailure> {
    let Some(book) = PUBLICATIONS.get() else { return Ok(()); };
    let epoch = args.epoch;
    let window = sites::epoch_relaxed();
    let caller = args.entry_rsp().and_then(|at| reader.read(at)).map(u64::from_le_bytes);
    let image = crate::jobidle::image_base();
    if caller.is_none() {
        book.lose_observation();
        failed(&PUBLICATION_FAILURES, window, Failure::Read);
        return Ok(());
    }
    let section = args.gpr(6);
    if image == 0 || caller.and_then(|at| at.checked_sub(image)) != Some(RETURN_RVA) {
        // The section stores have already run at this site.
        book.invalidate_section(section, epoch);
        return Ok(());
    }
    let publication = book.store(section, epoch, Some(args), |target, generation| {
        let read = |address, offset| -> Result<u64, Failure> {
            checked_address(address, offset).and_then(|at| reader.read::<8>(at))
                .map(u64::from_le_bytes).ok_or(Failure::Read)
        };
        let count = |address, offset| -> Result<u16, Failure> {
            checked_address(address, offset).and_then(|at| reader.read(at))
                .and_then(item_count).ok_or(Failure::Read)
        };
        let builder = args.gpr(7);
        let scratch = read(builder, 8)?;
        let base = read(section, 0x40)? & ADDRESS_MASK;
        let allocation = book.allocation(scratch).try_update(|slot| {
            let allocation = slot.filter(|p| p.scratch == scratch && p.epoch == epoch && p.base == base)
                .ok_or(Failure::NoAllocation)?;
            if allocation.mapping != reader.mapping() {
                return Err(Failure::Remapped);
            }
            *slot = None;
            book.live.fetch_sub(1, Ordering::Relaxed);
            sites::remove_registration_entry();
            Ok(allocation)
        }).ok_or(Failure::Busy)??;
        let count_now = count(args.gpr(14), 0x50)?;
        let size = usize::from(count_now) * RECORD_BYTES;
        if count_now > allocation.count || Range::new(base, size as u64).is_none() {
            return Err(Failure::Bounds);
        }
        BOOT_RECORDS_MAX.fetch_max(u64::from(count_now), Ordering::Relaxed);
        let timed = cost::timed_site(window);
        if timed {
            // Include valid sections too large to copy so the maximum can size the slot.
            COPY_RECORDS_MAX.max(window, count_now);
        }
        let target = target.get_mut(..size).ok_or(Failure::Capacity)?;
        let started = timed.then(flightrec::now);
        reader.copy(base, target).ok_or(Failure::Read)?;
        let ticks = started.map(|start| flightrec::now().saturating_sub(start));
        args.registration_copy(size);
        if crate::mem::MAP_GEN.load(Ordering::Acquire) != reader.mapping() {
            return Err(Failure::Remapped);
        }
        if let Some(ticks) = ticks {
            COPY_HITS.add(window, 1);
            COPY_BYTES.add(window, size as u64);
            COPY_TICKS.add(window, ticks);
        }
        Ok(Publication { section, allocation, generation, count: count_now })
    });
    if let Err(reason) = publication {
        if reason == Failure::Capacity {
            sites::registration_full();
        }
        note_registration_refusal(reason);
        failed(&PUBLICATION_FAILURES, window, reason);
    }
    Ok(())
}

fn capture_range(args: &HookArgs<'_>, reader: &Capture<State>) -> Result<(), CaptureFailure> {
    let Some(book) = PUBLICATIONS.get() else { return Ok(()); };
    let epoch = args.epoch;
    let section = args.gpr(15);
    let draw = (|| {
        let [base_at, count_at] = [checked_address(section, 0x40), checked_address(section, 0x64)];
        let base = base_at.and_then(|at| reader.read(at)).map(u64::from_le_bytes).ok_or(Failure::Read)? & ADDRESS_MASK;
        let count = count_at.and_then(|at| reader.read(at)).map(u16::from_le_bytes).ok_or(Failure::Read)?;
        if cost::timed_site(epoch) {
            if count != 0 {
                match Range::new(base, u64::from(count) * RECORD_BYTES as u64) {
                    None => OverlapLoss::SectionRange.note(epoch),
                    Some(range) if book.sections.note(section ^ base, epoch, (section, range)).is_none() => {
                        OverlapLoss::SectionLog.note(epoch);
                    }
                    _ => {}
                }
            }
        }
        book.draw_range(epoch, reader.mapping(), section, base, count)
    })();
    if draw == Err(Failure::Read) && cost::timed_site(epoch) {
        OverlapLoss::SectionRead.note(epoch);
    }
    super::super::span::note_indirect_range(epoch, section, draw);
    Ok(())
}

#[derive(Clone, Copy)]
struct RetireIntent {
    epoch: u64,
    frame: u64,
    section: u64,
    base: u64,
    publication: u64,
}

thread_local! {
    static RETIRE_INTENT: Cell<Option<RetireIntent>> = const { Cell::new(None) };
}

fn stage_retirement(args: &HookArgs<'_>, reader: &Capture<State>) -> Result<(), CaptureFailure> {
    let Some(book) = PUBLICATIONS.get() else { return Ok(()); };
    let section = args.gpr(3);
    let base = checked_address(section, 0x40).and_then(|at| reader.read(at))
        .map(u64::from_le_bytes).map(|address| address & ADDRESS_MASK);
    let intent = base.and_then(|base| {
        let publication = book.slot(section).try_update(|slot| {
            slot.current.filter(|id| id.section == section && id.allocation.base == base
                && id.allocation.epoch == args.epoch).map_or(0, |id| id.generation)
        })?;
        Some(RetireIntent { epoch: args.epoch, frame: args.gpr(5), section, base, publication })
    });
    RETIRE_INTENT.set(intent);
    Ok(())
}

fn capture_retirement(args: &HookArgs<'_>, _: &Capture<State>) -> Result<(), CaptureFailure> {
    let Some(book) = PUBLICATIONS.get() else { return Ok(()); };
    let epoch = args.epoch;
    let section = args.gpr(3);
    let base = args.gpr(6) & ADDRESS_MASK;
    let window = sites::epoch_relaxed();
    let Some(intent) = RETIRE_INTENT.take().filter(|intent| {
        (intent.epoch, intent.frame, intent.section, intent.base) == (epoch, args.gpr(5), section, base)
    }) else {
        // No joined generation may survive a missed destructive call.
        book.invalidate_section(section, epoch);
        failed(&PUBLICATION_FAILURES, window, Failure::Generation);
        return Ok(());
    };
    match book.retire(epoch, section, base, Some(intent.publication), true) {
        Ok(true) if cost::timed_site(window) => RETIRED.add(window, 1),
        Err(reason) => failed(&PUBLICATION_FAILURES, window, reason),
        _ => {}
    }
    Ok(())
}

fn capture_cull(args: &HookArgs<'_>, _: &Capture<State>) -> Result<(), CaptureFailure> {
    if cost::timed_site(args.epoch) {
        let range = args.xmm(0)
            .map(|bytes| u64::from_le_bytes(bytes[..8].try_into().unwrap()) & ADDRESS_MASK)
            .and_then(|base| Range::new(base, CULL_BYTES));
        let failure = match (range, PUBLICATIONS.get()) {
            (None, _) => Some(OverlapLoss::CullRange),
            (_, None) => Some(OverlapLoss::MissingBook),
            (Some(range), Some(book)) => book.culls.note(range.base, args.epoch, range)
                .is_none().then_some(OverlapLoss::CullLog),
        };
        if let Some(failure) = failure {
            failure.note(args.epoch);
        }
    }
    Ok(())
}

pub(super) fn freeze(epoch: u64, draw: Option<DrawRange>, bit: u16) -> Result<RecordCopy, Failure> {
    let value = draw.ok_or(Failure::NoRange).and_then(|range| {
        let id = range?;
        let mapping = crate::mem::MAP_GEN.load(Ordering::Acquire);
        PUBLICATIONS.get().ok_or(Failure::NoPublication)?.record(id, bit, mapping)
            .and_then(|copy| {
                (crate::mem::MAP_GEN.load(Ordering::Acquire) == mapping).then_some(copy).ok_or(Failure::Remapped)
            })
            .inspect_err(|&reason| note_registration_refusal(reason))
    });
    if let Err(reason) = value {
        failed(&SUBMISSION_FAILURES, epoch, reason);
        if reason == Failure::Retired && cost::timed_site(epoch) {
            RETIRED_BEFORE_DRAW.add(epoch, 1);
        }
    }
    value
}

pub(super) fn project(field: &Field, _: Option<&State>, member: &FrozenMember<'_>) -> FieldState<Value> {
    match field.lower {
        LowerLeaf::ArgumentOffset => FieldState::Read(Value::U32(u32::from(member.bit) * INDEXED_INDIRECT_BYTES)),
        LowerLeaf::RawArgument(index) => match member.indirect {
            Ok(copy) => {
                let word = copy.words[index as usize];
                FieldState::Read(if index == 3 { Value::I32(word as i32) } else { Value::U32(word) })
            }
            Err(reason) => FieldState::Unreadable(reason.trace()),
        },
        _ => FieldState::Unreadable(Failure::NoRange.trace()),
    }
}

static COUNTER_WINDOW: AtomicU64 = AtomicU64::new(0);

pub(super) fn arm_counts(epoch: u64) {
    COUNTER_WINDOW.store(epoch << 1, Ordering::Relaxed);
}

struct Count(AtomicU64);

impl Count {
    const fn new() -> Self { Self(AtomicU64::new(0)) }

    fn add(&self, epoch: u64, count: u64) {
        let mut word = self.0.load(Ordering::Relaxed);
        for _ in 0..4 {
            let prior = word >> 32;
            if prior > epoch { return; }
            let total = if prior == epoch { u64::from(word as u32) } else { 0 };
            let next = (epoch << 32) | total.saturating_add(count).min(u64::from(u32::MAX));
            match self.0.compare_exchange(word, next, Ordering::Relaxed, Ordering::Relaxed) {
                Ok(_) => return,
                Err(actual) => word = actual,
            }
        }
        let tag = epoch << 1;
        let _ = COUNTER_WINDOW.compare_exchange(tag, tag | 1, Ordering::Relaxed, Ordering::Relaxed);
    }

    fn max(&self, epoch: u64, count: u16) {
        let next = (epoch << 32) | u64::from(count);
        let mut prior = self.0.load(Ordering::Relaxed);
        for _ in 0..4 {
            if prior >= next { return; }
            match self.0.compare_exchange_weak(prior, next, Ordering::Relaxed, Ordering::Relaxed) {
                Ok(_) => return,
                Err(actual) => prior = actual,
            }
        }
        // A missed maximum makes the window unusable for sizing.
        if prior < next {
            let tag = epoch << 1;
            let _ = COUNTER_WINDOW.compare_exchange(tag, tag | 1, Ordering::Relaxed, Ordering::Relaxed);
        }
    }

    fn get(&self, epoch: u64) -> u64 {
        let word = self.0.load(Ordering::Relaxed);
        if word >> 32 == epoch { u64::from(word as u32) } else { 0 }
    }
}

static COPY_HITS: Count = Count::new();
static COPY_BYTES: Count = Count::new();
static COPY_RECORDS_MAX: Count = Count::new();
static BOOT_RECORDS_MAX: AtomicU64 = AtomicU64::new(0);
static COPY_TICKS: Count = Count::new();
static RETIRED: Count = Count::new();
static RETIRED_BEFORE_DRAW: Count = Count::new();
#[repr(usize)]
#[derive(Clone, Copy)]
enum OverlapLoss {
    SectionRead,
    SectionRange,
    SectionLog,
    CullRange,
    CullLog,
    MissingBook,
}

impl OverlapLoss {
    const ALL: [Self; 6] = [
        Self::SectionRead, Self::SectionRange, Self::SectionLog,
        Self::CullRange, Self::CullLog, Self::MissingBook,
    ];

    fn name(self) -> &'static str {
        match self {
            Self::SectionRead => "section_checked_read_failed",
            Self::SectionRange => "section_range_invalid",
            Self::SectionLog => "section_log_full_or_busy",
            Self::CullRange => "cull_range_unavailable",
            Self::CullLog => "cull_log_full_or_busy",
            Self::MissingBook => "publications_unavailable",
        }
    }

    fn note(self, epoch: u64) {
        OVERLAP_LOSSES[self as usize].add(epoch, 1);
    }
}

static OVERLAP_LOSSES: [Count; OverlapLoss::ALL.len()] = [const { Count::new() }; OverlapLoss::ALL.len()];

fn overlap_losses(counters: &[Count; OverlapLoss::ALL.len()], epoch: u64) -> (u64, String) {
    let mut total = 0;
    let mut reasons = String::new();
    for (reason, counter) in OverlapLoss::ALL.into_iter().zip(counters) {
        let count = counter.get(epoch);
        if count != 0 {
            total += count;
            if !reasons.is_empty() { reasons.push(','); }
            let _ = write!(reasons, "{}:{count}", reason.name());
        }
    }
    if reasons.is_empty() { reasons.push_str("none"); }
    (total, reasons)
}
static PUBLICATION_FAILURES: [Count; Failure::ALL.len()] = [const { Count::new() }; Failure::ALL.len()];
static SUBMISSION_FAILURES: [Count; Failure::ALL.len()] = [const { Count::new() }; Failure::ALL.len()];

fn failed(counters: &[Count; Failure::ALL.len()], epoch: u64, reason: Failure) {
    if cost::timed_site(epoch) {
        counters[reason as usize].add(epoch, 1);
    }
}

#[derive(Default)]
pub(in crate::gpu::native_pass) struct Comparison {
    members: u64,
    equal: u64,
    mismatch: u64,
    failures: [u64; Failure::ALL.len()],
}

impl Comparison {
    pub(in crate::gpu::native_pass) fn compare(
        &mut self, copy: RecordCopy, bit: u16, actual: Option<&super::super::witness::Member>,
    ) -> Option<Failure> {
        let failure = match actual {
            Some(member) if member.operands.base != copy.base ||
                member.operands.offset != u32::from(bit) * INDEXED_INDIRECT_BYTES => Some(Failure::OtherRange),
            Some(member) if member.operands.words.is_some() => {
                self.compare_words(copy.words, member.operands.words.unwrap());
                None
            }
            _ => Some(Failure::NoWitness),
        };
        if let Some(reason) = failure {
            self.failures[reason as usize] += 1;
        }
        failure
    }

    fn compare_words(&mut self, copied: [u32; 5], actual: [u32; 5]) {
        self.members += 1;
        for (copied, actual) in copied.into_iter().zip(actual) {
            if copied == actual { self.equal += 1; } else { self.mismatch += 1; }
        }
    }
}

fn intersections(sections: &[(u64, Range)], culls: &[Range]) -> usize {
    sections.iter().map(|(_, section)| culls.iter().filter(|cull| section.intersects(**cull)).count()).sum()
}

fn reasons(counters: &[Count; Failure::ALL.len()], epoch: u64, report: &[u64; Failure::ALL.len()]) -> String {
    let reasons = Failure::ALL.iter().filter_map(|&reason| {
        let count = counters[reason as usize].get(epoch) + report[reason as usize];
        (count != 0).then(|| format!("{}:{count}", reason.name()))
    }).collect::<Vec<_>>();
    if reasons.is_empty() { "none".into() } else { reasons.join(",") }
}

pub(in crate::gpu::native_pass) fn render(
    out: &mut String, label: &str, epoch: u64, flips: usize, complete: bool, comparison: Comparison,
) {
    let boot_max = BOOT_RECORDS_MAX.load(Ordering::Relaxed);
    if COUNTER_WINDOW.load(Ordering::Relaxed) == (epoch << 1 | 1) {
        let Comparison { members, equal, mismatch, .. } = comparison;
        let copy_records_max = if boot_max == 0 { "unknown".into() } else { boot_max.to_string() };
        let _ = writeln!(out, "NPASS A10 label={label} copies=unavailable copies_per_flip=unavailable copy_bytes=unavailable copy_ns=unavailable members_compared={members} words_equal={equal} words_mismatch={mismatch} fail_publication=counter_contention fail_submission=counter_contention retired=unavailable retired_before_draw=unavailable copy_records_max={copy_records_max}");
        let _ = writeln!(out, "NPASS A10_OVERLAP label={label} sections=unavailable cull_bases=unavailable intersections=unavailable overlap_loss=unavailable overlap_loss_reason=counter_contention:1");
        return;
    }
    let copies = COPY_HITS.get(epoch);
    let copy_bytes = COPY_BYTES.get(epoch);
    let maximum = COPY_RECORDS_MAX.get(epoch).max(boot_max);
    let copy_records_max = if complete && maximum != 0 { maximum.to_string() } else { "unavailable".into() };
    let ticks = COPY_TICKS.get(epoch);
    let hz = flightrec::frequency_hz();
    let copy_ns = if hz == 0 || ticks == u64::from(u32::MAX) || !complete { "unavailable".into() }
        else { ((u128::from(ticks) * 1_000_000_000) / u128::from(hz)).to_string() };
    let copies_per_flip = if flips == 0 || !complete { "unavailable".into() }
        else { format!("{:.6}", copies as f64 / flips as f64) };
    let fail_publication = reasons(&PUBLICATION_FAILURES, epoch, &[0; Failure::ALL.len()]);
    let fail_submission = reasons(&SUBMISSION_FAILURES, epoch, &comparison.failures);
    let retired = RETIRED.get(epoch);
    let retired_before_draw = RETIRED_BEFORE_DRAW.get(epoch);
    let Comparison { members, equal, mismatch, .. } = comparison;
    let _ = writeln!(out, "NPASS A10 label={label} copies={copies} copies_per_flip={copies_per_flip} copy_bytes={copy_bytes} copy_ns={copy_ns} members_compared={members} words_equal={equal} words_mismatch={mismatch} fail_publication={fail_publication} fail_submission={fail_submission} retired={retired} retired_before_draw={retired_before_draw} copy_records_max={copy_records_max}");

    let (overlap_loss, overlap_loss_reason) = overlap_losses(&OVERLAP_LOSSES, epoch);
    let ranges = PUBLICATIONS.get().and_then(|book| book.sections.values(epoch).zip(book.culls.values(epoch)));
    let (sections, cull_bases, intersections) = match ranges {
        Some((sections, culls)) => {
            let count = if complete && overlap_loss == 0 && !sections.is_empty() && !culls.is_empty() {
                intersections(&sections, &culls).to_string()
            } else {
                "unavailable".into()
            };
            (sections.len().to_string(), culls.len().to_string(), count)
        }
        None => ("unavailable".into(), "unavailable".into(), "unavailable".into()),
    };
    let _ = writeln!(out, "NPASS A10_OVERLAP label={label} sections={sections} cull_bases={cull_bases} intersections={intersections} overlap_loss={overlap_loss} overlap_loss_reason={overlap_loss_reason}");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overlap_losses_name_each_cause_and_stay_in_their_window() {
        let counters = std::array::from_fn(|_| Count::new());
        counters[OverlapLoss::SectionLog as usize].add(6, 3);
        counters[OverlapLoss::CullRange as usize].add(6, 1);
        assert_eq!(overlap_losses(&counters, 6), (4, "section_log_full_or_busy:3,cull_range_unavailable:1".into()));
        assert_eq!(overlap_losses(&counters, 7), (0, "none".into()));
    }

    #[test]
    fn copy_freezes_sparse_records_and_refuses_retirement_or_reuse() {
        let book = Publications::new();
        let allocation = Allocation { scratch: 2, base: 0x4000, epoch: sites::REGISTRATION_GENERATION, mapping: 7, generation: 1, count: 71 };
        let publication = Publication { section: 0x1000, allocation, generation: 2, count: 71 };
        let publication = book.store(publication.section, sites::REGISTRATION_GENERATION, None, |bytes, generation| {
            for (word, output) in [37u32, 1, 10, (-8i32) as u32, 55].into_iter()
                .zip(bytes[70 * RECORD_BYTES..].chunks_exact_mut(4)) {
                output.copy_from_slice(&word.to_le_bytes());
            }
            Ok(Publication { generation, ..publication })
        }).unwrap();
        let reaching = book.draw_range(4, 7, publication.section, 0x4000, 71).unwrap();
        assert_eq!(reaching, publication);
        assert_eq!(book.draw_range(4, 8, publication.section, 0x4000, 71), Err(Failure::Remapped));
        assert_eq!(book.record(reaching, 70, 8), Err(Failure::Remapped));
        let frozen = book.record(reaching, 70, 7).unwrap();
        assert_eq!(frozen.words, [37, 1, 10, (-8i32) as u32, 55]);
        assert_eq!(book.record(reaching, 71, 7), Err(Failure::Bounds));
        assert_eq!(book.retire(sites::REGISTRATION_GENERATION, publication.section, 0x4000, Some(publication.generation), false), Ok(true));
        assert_eq!(book.record(reaching, 70, 7), Err(Failure::Retired));
        book.store(publication.section, sites::REGISTRATION_GENERATION, None,
            |_, generation| Ok(Publication { generation, ..publication })).unwrap();
        assert_eq!(book.record(reaching, 70, 7), Err(Failure::Generation));
        let replacement = book.draw_range(4, 7, publication.section, 0x4000, 71).unwrap();
        assert_eq!(book.retire(sites::REGISTRATION_GENERATION, publication.section, 0x4000, Some(publication.generation), false), Err(Failure::Generation));
        assert_eq!(book.retire(sites::REGISTRATION_GENERATION, publication.section, 0x5000, Some(replacement.generation), false), Err(Failure::Generation));
        assert_eq!(book.draw_range(4, 7, publication.section, 0x4000, 71), Ok(replacement));
        assert_eq!(book.retire(sites::REGISTRATION_GENERATION, publication.section, 0x4000, Some(replacement.generation), false), Ok(true));
        assert_eq!(book.record(replacement, 70, 7), Err(Failure::Retired));
        assert_eq!(frozen.words[3] as i32, -8);
    }

    #[test]
    fn unreadable_publication_cuts_old_and_in_flight_generations_only() {
        let book = Publications::new();
        let epoch = sites::REGISTRATION_GENERATION;
        let publish = |section, lose| book.store(section, epoch, None, |_, generation| {
            if lose { book.lose_observation(); }
            Ok(Publication {
                section, generation, count: 1,
                allocation: Allocation { scratch: 2, base: 0x4000, epoch, mapping: 7, generation, count: 1 },
            })
        });
        let old = publish(0x1000, false).unwrap();
        assert!(book.record(old, 0, 7).is_ok());
        assert_eq!(publish(0x2000, true), Err(Failure::Generation));
        assert_eq!(book.record(old, 0, 7), Err(Failure::Generation));
        assert_eq!(book.draw_range(4, 7, old.section, 0x4000, 1), Err(Failure::Generation));
        let fresh = publish(0x1000, false).unwrap();
        assert!(book.record(fresh, 0, 7).is_ok());
        assert_eq!(book.draw_range(4, 7, fresh.section, 0x4000, 1), Ok(fresh));
    }

    #[test]
    fn comparison_counts_one_mismatch_and_range_intersection() {
        let mut comparison = Comparison::default();
        comparison.compare_words([3, 1, 0, 0, 7], [3, 1, 0, 0, 8]);
        assert_eq!((comparison.members, comparison.equal, comparison.mismatch), (1, 4, 1));
        let cull = Range::new(0x1000, CULL_BYTES).unwrap();
        let touching = Range::new(cull.end, 20).unwrap();
        let overlapping = Range::new(cull.end - 1, 20).unwrap();
        assert_eq!(intersections(&[(1, touching), (2, overlapping)], &[cull]), 1);
        assert_eq!(intersections(&[(1, touching)], &[cull]), 0);
    }

    #[test]
    fn list_count_checks_alignment() {
        let mut list = [0; 16];
        list[..8].copy_from_slice(&0x2000u64.to_le_bytes());
        list[8..].copy_from_slice(&(0x2000u64 + 8 * 70).to_le_bytes());
        assert_eq!(item_count(list), Some(70));
        list[8] |= 1;
        assert_eq!(item_count(list), None);
    }
}
