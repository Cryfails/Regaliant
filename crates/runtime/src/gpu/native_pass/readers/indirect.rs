//! Capture the title's section argument array at publication.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{LazyLock, OnceLock};

use super::super::game::{INDEXED_INDIRECT_BYTES, TraceId};
use super::super::span::Mailbox;
use super::sites::{self, Abi, Fingerprint, HookArgs};
use super::state::{Loss, occupied_slot};
use super::types::{
    Capture, CaptureFailure, Field, FieldState, FrozenMember, LowerLeaf, ReaderSite, Source, Value,
};

const PUBLICATION_RVA: u64 = 0xa237b0;
const RETURN_RVA: u64 = 0xadbefa;
const RECORD_BYTES: usize = INDEXED_INDIRECT_BYTES as usize;
const ADDRESS_MASK: u64 = (1 << 48) - 1;
const PUBLICATION_SLOTS: usize = 4096;
const COPY_BUDGET: usize = 16 * 1024 * 1024;

#[derive(Clone, Copy, Default, PartialEq)]
pub(super) struct State;

const SCALAR_ABI: Abi = Abi {
    xmm: 0,
    prologue_stack_bytes: 0,
};

pub(super) fn install() {
    let _ = &*SITES;
    let _ = &*diagnostic::SITE;
}

pub(super) static SITES: LazyLock<[ReaderSite<State>; 1]> = LazyLock::new(|| {
    // Site planning happens before callbacks can run. Capture only uses get().
    PUBLICATIONS.get_or_init(Publications::new);
    [ReaderSite {
        code: Fingerprint {
            rva: PUBLICATION_RVA,
            len: 9,
            hash: 0xf781f166d20bb8da,
        },
        abi: SCALAR_ABI,
        handler: capture_publication,
    }]
});

pub(super) const CALLERS: &[Fingerprint] = &[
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

// Register this separately once the shared planner accepts optional sites.
// In the current registry, disabling a physical site disables its whole group.
#[allow(dead_code)]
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
                .try_update(|slot| record(slot, event))
                .ok_or(Loss::Busy)?
        })();
        // These observations are independent of the frozen encoder state.
        result.map_err(|reason| CaptureFailure {
            reason,
            state_invalidated: true,
        })
    }

    #[cfg(test)]
    #[test]
    fn separate_site_retains_one_epoch_without_overwrite() {
        assert!(SITES.iter().all(|site| site.code.rva != SITE.code.rva));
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

const REACHING_RECORD: TraceId = TraceId {
    reason: "reaching_device_record",
    next_rva: 0xada53d,
};

const fn raw(name: &'static str, word: u8) -> Field {
    Field {
        name,
        source: Source::CardData,
        slot: None,
        face: None,
        next_rva: REACHING_RECORD.next_rva,
        lower: LowerLeaf::RawArgument(word),
        resolve: None,
    }
}

pub(super) const FIELDS: &[Field] = &[
    Field {
        name: "argument.offset",
        source: Source::Title,
        slot: None,
        face: None,
        next_rva: 0xad8ef4,
        lower: LowerLeaf::ArgumentOffset,
        resolve: None,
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

pub(super) fn project(
    field: &Field,
    _: Option<&State>,
    member: &FrozenMember<'_>,
) -> FieldState<Value> {
    indirect_field(field.lower, member.bit)
}

fn indirect_field(leaf: LowerLeaf, bit: u16) -> FieldState<Value> {
    if matches!(leaf, LowerLeaf::ArgumentOffset) {
        return FieldState::Read(Value::U32(u32::from(bit) * INDEXED_INDIRECT_BYTES));
    }
    // At +ada53d the cull reads the section's records via [T+0x10]. Its
    // writes go through [T+8]+0x60, with a separate index output at +0x70.
    // Need both destinations' backing and lifetime, plus committed writer
    // order to this +ad8f11 occurrence. CPU publication alone proves neither.
    FieldState::Unreadable(REACHING_RECORD)
}

static RETAINED_BYTES: AtomicUsize = AtomicUsize::new(0);

struct RecordBytes(Vec<u8>);

impl RecordBytes {
    fn new(size: usize) -> Result<Self, Loss> {
        let available = COPY_BUDGET.checked_sub(size).ok_or(Loss::Full)?;
        if RETAINED_BYTES.fetch_add(size, Ordering::Relaxed) > available {
            RETAINED_BYTES.fetch_sub(size, Ordering::Relaxed);
            return Err(Loss::Full);
        }
        let mut bytes = Self(Vec::new());
        if bytes.0.try_reserve_exact(size).is_err() {
            RETAINED_BYTES.fetch_sub(size, Ordering::Relaxed);
            return Err(Loss::Full);
        }
        bytes.0.resize(size, 0);
        Ok(bytes)
    }
}

impl Drop for RecordBytes {
    fn drop(&mut self) {
        RETAINED_BYTES.fetch_sub(self.0.len(), Ordering::Relaxed);
    }
}

// Only publication identity. Allocation identity and a reaching writer
// still have to be proved at seal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SampleId {
    section: u64,
    base: u64,
    epoch: u64,
    mapping: u64,
    serial: u64,
}

struct SectionCopy {
    id: SampleId,
    bytes: RecordBytes,
}

struct Publications {
    slots: Box<[Mailbox<Option<SectionCopy>>]>,
    serial: AtomicU64,
}

static PUBLICATIONS: OnceLock<Publications> = OnceLock::new();

impl Publications {
    fn new() -> Self {
        Self {
            slots: (0..PUBLICATION_SLOTS)
                .map(|_| occupied_slot(None))
                .collect(),
            serial: AtomicU64::new(1),
        }
    }

    fn slot(&self, section: u64) -> &Mailbox<Option<SectionCopy>> {
        &self.slots[((section >> 3) ^ (section >> 15)) as usize % self.slots.len()]
    }

    fn store(
        &self,
        section: u64,
        epoch: u64,
        mapping: u64,
        copy: impl FnOnce() -> Result<(u64, RecordBytes), Loss>,
    ) -> Result<SampleId, Loss> {
        self.slot(section)
            .try_update(|slot| {
                if let Some(old) = slot {
                    if old.id.epoch > epoch {
                        return Err(Loss::Generation);
                    }
                    if old.id.epoch == epoch && old.id.section != section {
                        return Err(Loss::Full);
                    }
                }
                // Discard the prior receipt even if this publication's copy fails.
                *slot = None;
                let (base, bytes) = copy()?;
                let serial = self.serial.fetch_add(1, Ordering::Relaxed);
                let id = SampleId {
                    section,
                    base,
                    epoch,
                    mapping,
                    serial,
                };
                *slot = Some(SectionCopy { id, bytes });
                Ok(id)
            })
            .ok_or(Loss::Busy)?
    }

    // The shared seal path needs to supply the frozen publication identity
    // before using these bytes, even for a diagnostic comparison.
    #[allow(dead_code)]
    fn copied_record(&self, id: SampleId, bit: u16) -> Option<[u32; 5]> {
        self.slot(id.section)
            .try_update(|slot| {
                let sample = slot.as_ref().filter(|sample| sample.id == id)?;
                let offset = usize::from(bit) * RECORD_BYTES;
                let record = sample.bytes.0.get(offset..offset + RECORD_BYTES)?;
                Some(std::array::from_fn(|word| {
                    u32::from_le_bytes(record[word * 4..][..4].try_into().unwrap())
                }))
            })
            .flatten()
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

fn checked_address(base: u64, offset: u64) -> Result<u64, Loss> {
    base.checked_add(offset)
        .filter(|_| base != 0)
        .ok_or(Loss::Mapping)
}

fn copy_section(
    base: u64,
    count: u16,
    allocated: u16,
    copy: impl FnOnce(u64, &mut [u8]) -> Option<()>,
) -> Result<(u64, RecordBytes), Loss> {
    let size = usize::from(count) * RECORD_BYTES;
    if count > allocated || (count != 0 && (base == 0 || base > (ADDRESS_MASK + 1) - size as u64)) {
        return Err(Loss::Mapping);
    }
    let mut bytes = RecordBytes::new(size)?;
    if size != 0 {
        copy(base, &mut bytes.0).ok_or(Loss::Mapping)?;
    }
    Ok((base, bytes))
}

fn capture_publication(args: &HookArgs<'_>, reader: &Capture<State>) -> Result<(), CaptureFailure> {
    let section = args.gpr(6);
    let builder = args.gpr(7);
    let items = args.gpr(14);
    let epoch = args.epoch;
    let mapping = crate::mem::MAP_GEN.load(Ordering::Acquire);
    let book = PUBLICATIONS.get().ok_or(Loss::Generation)?;
    if section == 0 {
        return Err(Loss::Mapping.into());
    }
    book.store(section, epoch, mapping, || {
        let image_base = crate::jobidle::image_base();
        let rsp = args.entry_rsp().ok_or(Loss::Mapping)?;
        let caller = u64::from_le_bytes(reader.read(rsp).ok_or(Loss::Mapping)?);
        if image_base == 0 || caller.checked_sub(image_base) != Some(RETURN_RVA) {
            return Err(Loss::Generation);
        }

        let owner = reader.read::<16>(builder).ok_or(Loss::Mapping)?;
        let source = u64::from_le_bytes(owner[..8].try_into().unwrap());
        let scratch = u64::from_le_bytes(owner[8..].try_into().unwrap());
        let base = u64::from_le_bytes(
            reader
                .read(checked_address(scratch, 0x48)?)
                .ok_or(Loss::Mapping)?,
        ) & ADDRESS_MASK;
        // The caller assigns section+0x64 only after this callback. R14
        // still points to the list whose length it will use at +adbf2f.
        let count = item_count(
            reader
                .read(checked_address(items, 0x50)?)
                .ok_or(Loss::Mapping)?,
        )
        .ok_or(Loss::Mapping)?;
        let allocated = item_count(
            reader
                .read(checked_address(source, 0x80)?)
                .ok_or(Loss::Mapping)?,
        )
        .ok_or(Loss::Mapping)?;
        let copied = copy_section(base, count, allocated, |base, bytes| {
            reader.copy(base, bytes)
        })?;
        if sites::epoch() != epoch || crate::mem::MAP_GEN.load(Ordering::Acquire) != mapping {
            return Err(Loss::Generation);
        }
        Ok(copied)
    })?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn store_records(
        book: &Publications,
        base: u64,
        records: &[[u32; 5]],
    ) -> Result<SampleId, Loss> {
        let count = u16::try_from(records.len()).unwrap();
        book.store(0x1000, 1, 7, || {
            copy_section(base, count, count, |address, dest| {
                assert_eq!(address, base);
                assert_eq!(dest.len(), records.len() * RECORD_BYTES);
                for (word, bytes) in records.iter().flatten().zip(dest.chunks_exact_mut(4)) {
                    bytes.copy_from_slice(&word.to_le_bytes());
                }
                Some(())
            })
        })
    }

    #[test]
    fn sparse_bits_take_their_own_published_records() {
        let book = Publications::new();
        let ordinary = [37, 1, 10, 0, 55];
        // The alternate-slice branch replaces both the count and first index.
        let alternate_empty = [0, 1, 42, (-8i32) as u32, 55];
        let mut records = [[0; 5]; 71];
        records[2] = ordinary;
        records[70] = alternate_empty;
        let id = store_records(&book, 0x4000, &records).unwrap();
        assert_eq!(book.copied_record(id, 2), Some(ordinary));
        let actual = book.copied_record(id, 70).unwrap();
        assert_eq!(actual, alternate_empty);
        assert_eq!(actual[3] as i32, -8);
        assert_eq!(book.copied_record(id, 71), None);
        assert_eq!(
            indirect_field(LowerLeaf::ArgumentOffset, 70),
            FieldState::Read(Value::U32(1400))
        );
    }

    #[test]
    fn overlapping_and_reused_ranges_cannot_supply_a_reaching_record() {
        let book = Publications::new();
        let first = store_records(&book, 0x4000, &[[3, 1, 0, 0, 7]]).unwrap();
        let overlap = store_records(&book, 0x4008, &[[6, 1, 5, 0, 9]]).unwrap();
        assert_eq!(book.copied_record(first, 0), None);
        assert_eq!(book.copied_record(overlap, 0), Some([6, 1, 5, 0, 9]));
        let reused = store_records(&book, overlap.base, &[[0; 5]]).unwrap();
        assert_ne!(reused.serial, overlap.serial);
        assert_eq!(book.copied_record(overlap, 0), None);
        assert_eq!(book.copied_record(reused, 0), Some([0; 5]));
        for word in 0..5 {
            assert_eq!(
                indirect_field(LowerLeaf::RawArgument(word), 0),
                FieldState::Unreadable(REACHING_RECORD)
            );
        }
        assert_eq!(
            book.store(reused.section, reused.epoch, reused.mapping, || Err(
                Loss::Mapping
            )),
            Err(Loss::Mapping)
        );
        assert_eq!(book.copied_record(reused, 0), None);
    }

    #[test]
    fn bounds_precede_the_bulk_copy() {
        assert!(copy_section(0, 0, 0, |_, _| panic!("empty section")).is_ok());
        assert!(copy_section(0x4000, 3, 2, |_, _| panic!("outside allocation")).is_err());
        assert!(
            copy_section(ADDRESS_MASK - 7, 1, 1, |_, _| panic!(
                "outside address domain"
            ))
            .is_err()
        );
        let mut list = [0; 16];
        list[..8].copy_from_slice(&0x2000u64.to_le_bytes());
        list[8..].copy_from_slice(&(0x2000u64 + 8 * 70).to_le_bytes());
        assert_eq!(item_count(list), Some(70));
        list[8] |= 1;
        assert_eq!(item_count(list), None);
    }
}
