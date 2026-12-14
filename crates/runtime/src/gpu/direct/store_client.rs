//! First-sight lookup for the packet consumer.

use std::fmt::Write;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::{Acquire, Relaxed, Release}};

use super::super::readers::{PacketHeader, packet_header};
use super::bindings::{Cx, Guest, GuestWords, PartWords, ReadLog, StageEval, StageResourceFacts, Tally, UserWords, Values, copy_refusal, evaluate_stage};
use super::capture::{DropReason, Table, mix};
use super::part::{GS_USER_DATA, Refusal};
use super::plan::{Lowered, RootGuard, RootRecord, StageHeader};
use super::span::ShAction;
use crate::gpu::cp::Space;
use super::store::PreparedObjects;
use super::store_id::{MrtClass, MrtClasses, RegisteredStage, StoreId, Unformed};

#[derive(Clone, Copy)]
pub(crate) struct StageStamp {
    header_hash: u64,
    registered: RegisteredStage,
    program: Option<ProgramStamp>,
}

#[derive(Clone, Copy)]
pub(in crate::gpu::native_pass) struct ProgramStamp {
    pub entry: u64,
    pub sh: [(u32, u32); 3],
    pub ctx: [(u32, u32); 5],
    pub ctx_len: usize,
}

fn program_words(h: u64, entry: u64, kind: u8, read: &dyn Fn(u64, &mut [u8]) -> Option<()>) -> Option<ProgramStamp> {
    let mut prefix = [0; 0x60];
    read(h, &mut prefix)?;
    let word = |bytes: &[u8], at| u32::from_le_bytes(bytes[at..][..4].try_into().unwrap());
    let ptr = |at| u64::from_le_bytes(prefix[at..][..8].try_into().unwrap());
    let end = h.checked_add(u64::from(word(&prefix, 0x40)))?;
    let section = |address: u64, dst: &mut [u8]| {
        if address < h + 0x60 || address.checked_add(dst.len() as u64)? > end { return None; }
        read(address, dst)
    };
    let unique = |bytes: &[u8], reg| {
        let mut values = bytes.chunks_exact(8).filter(|pair| word(pair, 0) == reg);
        let value = word(values.next()?, 4);
        values.next().is_none().then_some((reg, value))
    };
    let mut pairs = [0; 255 * 8];
    let sh = &mut pairs[..usize::from(prefix[0x5c]) * 8];
    section(ptr(0x20), sh)?;
    let (pgm, rsrc2) = if kind == 2 { (VERTEX_PGM_LO, 0x8b) } else { (PIXEL_PGM_LO, 0x0b) };
    let sh = [unique(sh, pgm)?, unique(sh, pgm + 1)?, unique(sh, rsrc2)?];
    if (u64::from(sh[0].1) << 8 | u64::from(sh[1].1 & 0xff) << 40) != entry { return None; }
    let mut ctx = [(0, 0); 5];
    let ctx_len = if kind == 2 {
        let mut specials = [0; 0x30];
        section(ptr(0x28), &mut specials)?;
        if word(&specials, 8) != 0x2d5 { return None; }
        ctx[0] = (0x2d5, word(&specials, 12));
        1
    } else {
        let pairs = &mut pairs[..usize::from(prefix[0x5b]) * 8];
        section(ptr(0x18), pairs)?;
        for (slot, reg) in ctx.iter_mut().zip([0x203, 0x1b6, 0x1b4, 0x1c5, 0x1c4]) {
            *slot = unique(pairs, reg)?;
        }
        ctx.len()
    };
    Some(ProgramStamp { entry, sh, ctx, ctx_len })
}

const REGISTRATION_CAP: usize = 32_768;
const ADDRESS_CAP: usize = 2 * REGISTRATION_CAP;
const PAIR_CAP: usize = 4096;

struct Registrations {
    addresses: Table<u64, AtomicUsize>,
    versions: Box<[OnceLock<(u64, StageStamp)>]>,
    next: AtomicUsize,
    misses: AtomicU64,
    full: AtomicU64,
}

impl Registrations {
    fn new(addresses: usize, versions: usize) -> Self {
        Self { addresses: Table::new(addresses), versions: (0..versions).map(|_| OnceLock::new()).collect(),
            next: AtomicUsize::new(0), misses: AtomicU64::new(0), full: AtomicU64::new(0) }
    }

    // AGC serializes publications. Each version is immutable; the address
    // index changes only at create and invalidates the previous generation.
    fn publish(&self, address: u64, generation: u64, value: Option<StageStamp>) {
        let hash = mix(address);
        let slot = match value {
            Some(_) => self.addresses.retain(address, hash, || AtomicUsize::new(0)),
            None => self.addresses.find_unmetered(address, hash),
        };
        let Ok(slot) = slot else { return; };
        let mut current = 0;
        if let Some(value) = value {
            let next = self.next.load(Relaxed);
            if let Some(version) = self.versions.get(next) {
                assert!(version.set((generation, value)).is_ok());
                self.next.store(next + 1, Relaxed);
                current = next + 1;
            } else {
                self.full.fetch_add(1, Relaxed);
            }
        }
        slot.store(current, Release);
    }

    fn get(&self, address: u64) -> Option<(u64, StageStamp)> {
        #[cfg(test)]
        PROBES.with(|probes| probes.set(probes.get() + 1));
        super::counts::note_key(super::counts::key::SHADER_ADDRESS);
        let result = self.addresses.find_unmetered(address, mix(address)).ok()
            .and_then(|head| head.load(Acquire).checked_sub(1))
            .and_then(|index| self.versions[index].get().copied());
        if result.is_none() { self.misses.fetch_add(1, Relaxed); }
        result
    }
}

static REGISTRATIONS: OnceLock<Registrations> = OnceLock::new();

pub(crate) fn publish_registration(address: u64, generation: u64, stamp: Option<StageStamp>) {
    if stamp.is_some() { PAIRS.get_or_init(|| Pairs::new(PAIR_CAP)); }
    if stamp.is_some() || REGISTRATIONS.get().is_some() {
        REGISTRATIONS.get_or_init(|| Registrations::new(ADDRESS_CAP, REGISTRATION_CAP))
            .publish(address, generation, stamp);
    }
}

pub(crate) fn read_registered_stage(h: u64, code: u64) -> Result<RegisteredStage, Unformed> {
    let generation = crate::mem::MAP_GEN.load(std::sync::atomic::Ordering::Acquire);
    super::store::startup::measure_registration(true, |hashed| {
        RegisteredStage::read_with_code(h, code,
            |addr, dst| crate::mem::copy_checked_diagnostic(addr, dst, generation), hashed, |_, _, _| Some(()))
    })
}

/// Capture the same post-relocation fingerprint the packet checks.
pub(crate) fn check_stamp(h: u64, entry: u64, kind: u8, registered: RegisteredStage) -> Option<StageStamp> {
    let generation = crate::mem::MAP_GEN.load(std::sync::atomic::Ordering::Acquire);
    let read = |addr, dst: &mut [u8]| crate::mem::copy_checked_diagnostic(addr, dst, generation);
    let header = packet_header(h, kind, &read, &read).ok()?;
    (header.complete && header.entry == entry).then(|| StageStamp {
        header_hash: header.hash, registered, program: program_words(h, entry, kind, &read),
    })
}

fn checked_stage(header: PacketHeader, stamp: Option<StageStamp>, failure: Unformed) -> Result<RegisteredStage, Unformed> {
    let stamp = stamp.ok_or(failure)?;
    if header.complete && header.hash == stamp.header_hash { Ok(stamp.registered) } else { Err(failure) }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::gpu::native_pass) enum Resolved {
    Handle(u16),
    Miss,
    HeaderChanged,
    WaysFull,
    Unformed(Unformed),
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Pair {
    id: StoreId,
    generations: [u64; 2],
}

struct Pairs {
    entries: Table<Pair, Resolved>,
    misses: AtomicU64,
}

impl Pairs {
    fn new(size: usize) -> Self { Self { entries: Table::new(size), misses: AtomicU64::new(0) } }

    fn resolve(&self, pair: Pair, lookup: impl FnOnce() -> Resolved) -> Resolved {
        super::counts::note_key(super::counts::key::STORE_PAIR);
        let [vertex, pixel] = pair.generations;
        let hash = mix(vertex ^ pixel.rotate_left(17));
        if let Ok(result) = self.entries.find_unmetered(pair, hash) { return *result; }
        match self.entries.retain(pair, hash, || {
            let result = lookup();
            if result == Resolved::Miss { self.misses.fetch_add(1, Relaxed); }
            result
        }) {
            Ok(result) => *result,
            Err(DropReason::Cap) => Resolved::WaysFull,
            Err(_) => Resolved::Miss, // A concurrent first sight may still be publishing.
        }
    }
}

static PAIRS: OnceLock<Pairs> = OnceLock::new();

pub(in crate::gpu::native_pass) fn render(out: &mut String, label: &str) {
    let (bytes, seconds) = super::store::startup::registration_cost();
    let lookups = super::counts::store_lookups();
    let _ = writeln!(out, "NPASS C2_STORE label={label} bytes_hashed={bytes} registration_seconds={seconds:.6} store_lookups={lookups}");
    let (peak, misses, full, addresses, probes) = REGISTRATIONS.get().map_or((0, 0, 0, 0, 0), |rows| (
        rows.next.load(Relaxed), rows.misses.load(Relaxed), rows.full.load(Relaxed) + rows.addresses.full(),
        rows.addresses.used(), rows.addresses.max_probe(),
    ));
    let _ = writeln!(out, "NPASS C2_CAP label={label} table=registration size={REGISTRATION_CAP} peak={peak} misses={misses} full={full} address_size={ADDRESS_CAP} addresses={addresses} probes={probes}");
    let (peak, misses, full, probes) = PAIRS.get().map_or((0, 0, 0, 0), |rows| (
        rows.entries.used(), rows.misses.load(Relaxed), rows.entries.full(), rows.entries.max_probe(),
    ));
    let _ = writeln!(out, "NPASS C2_CAP label={label} table=pair_ways size={PAIR_CAP} peak={peak} misses={misses} full={full} probes={probes}");
    super::bindings::render(out, label, super::store::startup::enabled());
}

/// Resolve once at first sight after the existing alpha-to-coverage setter gate.
/// The caller keeps the result in its walk slot.
pub(in crate::gpu::native_pass) fn resolve(
    vs: PacketHeader, ps: Option<PacketHeader>,
) -> Resolved {
    let Some(registrations) = REGISTRATIONS.get() else { return Resolved::Miss; };
    let Some((vertex_gen, vertex)) = registrations.get(vs.entry) else { return Resolved::Miss; };
    let pixel = match ps {
        Some(header) => match registrations.get(header.entry) {
            Some(entry) => Some(entry),
            None => return Resolved::Miss,
        },
        None => None,
    };
    let Ok(registered_vs) = checked_stage(vs, Some(vertex), Unformed::VertexHeader) else { return Resolved::HeaderChanged; };
    let Ok(registered_ps) = ps.zip(pixel).map(|(header, (_, stamp))|
        checked_stage(header, Some(stamp), Unformed::PixelHeader)).transpose()
    else { return Resolved::HeaderChanged; };
    let id = match StoreId::new(registered_vs, registered_ps) {
        Ok(id) => id,
        Err(reason) => return Resolved::Unformed(reason),
    };
    let Some(device) = crate::gpu::vk::try_ctx().and_then(|ctx| ctx.direct.as_ref()) else {
        return Resolved::Miss;
    };
    let pair = Pair { id, generations: [vertex_gen, pixel.map_or(0, |(generation, _)| generation)] };
    let Some(pairs) = PAIRS.get() else { return Resolved::Miss; };
    let result = pairs.resolve(pair, || {
        super::counts::note_store_lookup();
        match device.prepared_objects_by_store_id(&id) {
            Ok((handle, _)) => Resolved::Handle(handle),
            Err(_) => Resolved::Miss,
        }
    });
    if registrations.get(vs.entry).map(|(generation, _)| generation) != Some(vertex_gen)
        || ps.is_some_and(|header| registrations.get(header.entry).map(|(generation, _)| generation) != Some(pair.generations[1]))
    {
        return Resolved::HeaderChanged;
    }
    result
}

pub(in crate::gpu::native_pass) fn objects(handle: u16) -> Option<PreparedObjects> {
    crate::gpu::vk::try_ctx()?.direct.as_ref()?.store.as_ref()?.lookup_handle(handle)
}

pub(in crate::gpu) mod mrt {
    use super::MrtClass;

    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    pub(in crate::gpu) enum Refusal {
        StoreMiss,
        ClassMismatch { slot: u8, expected: MrtClass, observed: MrtClass },
        TargetClassUnknown { slot: u8 },
    }

    impl Refusal {
        pub(in crate::gpu) fn name(self) -> &'static str {
            match self {
                Self::StoreMiss => "store_miss",
                Self::ClassMismatch { .. } => "mrt_class_mismatch",
                Self::TargetClassUnknown { .. } => "mrt_target_class_unknown",
            }
        }
    }

    impl std::fmt::Display for Refusal {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str(self.name())?;
            match *self {
                Self::StoreMiss => Ok(()),
                Self::ClassMismatch { slot, expected, observed } => {
                    write!(f, " slot={slot} expected={} observed={}", expected.name(), observed.name())
                }
                Self::TargetClassUnknown { slot } => write!(f, " slot={slot}"),
            }
        }
    }
}

/// Pure preflight against the sealed handle. None is a proved absent view.
/// A present view without a known format uses `vk::Format::UNDEFINED`.
pub(in crate::gpu::native_pass) fn mrt_check(
    handle: u16, bound: &[Option<ash::vk::Format>; 8],
) -> Result<(), mrt::Refusal> {
    let classes = crate::gpu::vk::try_ctx().and_then(|ctx| ctx.direct.as_ref())
        .and_then(|d| d.store.as_ref()).and_then(|s| s.mrt_classes(handle)).ok_or(mrt::Refusal::StoreMiss)?;
    check_mrt_classes(classes, bound)
}

pub(in crate::gpu) fn check_mrt_classes(classes: &MrtClasses, bound: &[Option<ash::vk::Format>; 8]) -> Result<(), mrt::Refusal> {
    for (slot, (&expected, &format)) in classes.iter().zip(bound).enumerate() {
        let (Some(expected), Some(format)) = (expected, format) else { continue };
        let slot = slot as u8;
        let observed = target_mrt_class(format).ok_or(mrt::Refusal::TargetClassUnknown { slot })?;
        if expected != observed {
            return Err(mrt::Refusal::ClassMismatch { slot, expected, observed });
        }
    }
    Ok(())
}

/// The output class of a target of this format: float 0, sint 1, uint 2 (`rdna::translate::mrt_slot_classes`).
pub(in crate::gpu) fn split_class(format: ash::vk::Format) -> Result<u32, mrt::Refusal> {
    match target_mrt_class(format) {
        Some(MrtClass::Float) => Ok(0),
        Some(MrtClass::Sint) => Ok(1),
        Some(MrtClass::Uint) => Ok(2),
        None => Err(mrt::Refusal::TargetClassUnknown { slot: 0 }),
    }
}

fn target_mrt_class(format: ash::vk::Format) -> Option<MrtClass> {
    use ash::vk::Format as F;
    Some(match format {
        F::R8_UINT | F::R8G8_UINT | F::R8G8B8_UINT | F::B8G8R8_UINT | F::R8G8B8A8_UINT
        | F::B8G8R8A8_UINT | F::A8B8G8R8_UINT_PACK32 | F::A2R10G10B10_UINT_PACK32 | F::A2B10G10R10_UINT_PACK32
        | F::R16_UINT | F::R16G16_UINT | F::R16G16B16_UINT | F::R16G16B16A16_UINT
        | F::R32_UINT | F::R32G32_UINT | F::R32G32B32_UINT | F::R32G32B32A32_UINT
        | F::R64_UINT | F::R64G64_UINT | F::R64G64B64_UINT | F::R64G64B64A64_UINT => MrtClass::Uint,
        F::R8_SINT | F::R8G8_SINT | F::R8G8B8_SINT | F::B8G8R8_SINT | F::R8G8B8A8_SINT
        | F::B8G8R8A8_SINT | F::A8B8G8R8_SINT_PACK32 | F::A2R10G10B10_SINT_PACK32 | F::A2B10G10R10_SINT_PACK32
        | F::R16_SINT | F::R16G16_SINT | F::R16G16B16_SINT | F::R16G16B16A16_SINT
        | F::R32_SINT | F::R32G32_SINT | F::R32G32B32_SINT | F::R32G32B32A32_SINT
        | F::R64_SINT | F::R64G64_SINT | F::R64G64B64_SINT | F::R64G64B64A64_SINT => MrtClass::Sint,
        // Core uncompressed color formats are contiguous. The remaining formats here
        // use floating-point shader outputs (including normalized and sRGB).
        f if (F::R4G4_UNORM_PACK8.as_raw()..=F::E5B9G9R9_UFLOAT_PACK32.as_raw()).contains(&f.as_raw()) => MrtClass::Float,
        _ => return None,
    })
}

/// Saved resource facts for the stage plan, indexed by the translator's plan order.
pub(in crate::gpu::native_pass) fn resource_facts(
    handle: u16,
) -> Option<(StageResourceFacts<'static>, Option<StageResourceFacts<'static>>)> {
    crate::gpu::vk::try_ctx()?.direct.as_ref()?.store.as_ref()?.resource_facts(handle)
}

/// The binding join borrows the startup arena and the recorded PS object word.
pub(in crate::gpu::native_pass) mod plan {
    use super::super::part::Refusal;
    use super::super::plan::{Lowered, PairWrites};
    use super::super::store::startup::SavedPlan;
    use super::super::store::PsFacts;

    pub(in crate::gpu::native_pass) fn resource_facts(handle: u16) -> Option<SavedPlan<'static>> {
        crate::gpu::vk::try_ctx()?.direct.as_ref()?.store.as_ref()?.resource_plan(handle)
    }

    /// Compiled PS side effects for the native E1 cost row.
    pub(in crate::gpu::native_pass) fn ps_facts(handle: u16) -> Option<PsFacts> {
        resource_facts(handle)?.ps_facts
    }

    /// The pure lowering of a handle's recipes, made once at store load. None without a store
    /// or for no such handle; Err names why the pair cannot be lowered. No lock, no lookup.
    pub(in crate::gpu::native_pass) fn lowered(handle: u16) -> Option<Result<&'static Lowered, Refusal>> {
        crate::gpu::vk::try_ctx()?.direct.as_ref()?.store.as_ref()?.lowered(handle)
    }

    /// The pair's write facts for 7B, made at store load. None: no store, no handle, a refused
    /// lowering, or a stage whose write slots are unknown. No lock, no lookup. The `fill` that
    /// reads it (P3b) also needs the draw's targets and the DrawKey to handle map; until they exist
    /// it must return false, and an empty targets list never means "writes none".
    #[allow(dead_code)]
    pub(in crate::gpu::native_pass) fn pair_writes(handle: u16) -> Option<PairWrites> {
        lowered(handle)?.ok()?.writes
    }
}

/// An address slot and its immutable, one-based published version.
#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::gpu::native_pass) struct StageReceipt {
    pub address_slot: u16,
    pub version_index: std::num::NonZeroU16,
}

const _: () = assert!(ADDRESS_CAP <= (u16::MAX as usize) + 1 && REGISTRATION_CAP <= u16::MAX as usize);
const _: () = assert!(std::mem::size_of::<StageReceipt>() == 4);

impl Registrations {
    fn receipt(&self, header: PacketHeader) -> Option<StageReceipt> {
        let (slot, head) = self.addresses.find_index_unmetered(header.entry, mix(header.entry)).ok()?;
        let index = head.load(Acquire);
        let (_, stamp) = self.versions.get(index.checked_sub(1)?)?.get()?;
        checked_stage(header, Some(*stamp), Unformed::RegisteredBytes).ok()?;
        Some(StageReceipt {
            address_slot: slot.try_into().ok()?,
            version_index: std::num::NonZeroU16::new(index.try_into().ok()?)?,
        })
    }

    fn receipt_head(&self, receipt: StageReceipt) -> Option<u16> {
        self.addresses.at_unmetered(usize::from(receipt.address_slot))?.load(Acquire).try_into().ok()
    }

    fn receipt_generation(&self, receipt: StageReceipt) -> Option<u64> {
        self.versions.get(usize::from(receipt.version_index.get()) - 1)?.get().map(|(generation, _)| *generation)
    }

    /// One address probe for a seal: the receipt, its generation and its stamp. An address with no
    /// published version is a miss; a header that is not the registered one is `HeaderChanged`.
    fn receipt_stamp(&self, header: PacketHeader) -> Result<(StageReceipt, u64, StageStamp), Refusal> {
        #[cfg(test)]
        PROBES.with(|probes| probes.set(probes.get() + 1));
        super::counts::note_key(super::counts::key::SHADER_ADDRESS);
        let miss = || { self.misses.fetch_add(1, Relaxed); Refusal::StoreMiss };
        let (slot, head) = self.addresses.find_index_unmetered(header.entry, mix(header.entry)).map_err(|_| miss())?;
        let index = head.load(Acquire);
        let (generation, stamp) = index.checked_sub(1).and_then(|index| self.versions.get(index)).and_then(|version| version.get())
            .ok_or_else(miss)?;
        checked_stage(header, Some(*stamp), Unformed::RegisteredBytes).map_err(|_| Refusal::HeaderChanged)?;
        let receipt = StageReceipt {
            address_slot: slot.try_into().map_err(|_| Refusal::StoreMiss)?,
            version_index: index.try_into().ok().and_then(std::num::NonZeroU16::new).ok_or(Refusal::StoreMiss)?,
        };
        Ok((receipt, *generation, *stamp))
    }
}

#[cfg(test)]
thread_local! {
    /// Address probes this thread made through `get` and `receipt_stamp`.
    static PROBES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// What the seal keeps for one run's pair. Copy, no heap.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::gpu::native_pass) struct SealedPair {
    pub handle: u16,
    pub vs: StageReceipt,
    pub ps: Option<StageReceipt>,
    /// The registered 0x203 word, equal to the store's saved word. 0 without a pixel stage.
    pub ps_word: u32,
}

/// Resolve a run's pair from its registered stages, then check the store's saved PS word.
pub(in crate::gpu::native_pass) fn resolve_at_seal(
    vs: PacketHeader, ps: Option<PacketHeader>,
) -> Result<SealedPair, Refusal> {
    if !super::store::startup::enabled() { return Err(Refusal::StoreMiss); }
    let (Some(registrations), Some(pairs)) = (REGISTRATIONS.get(), PAIRS.get()) else { return Err(Refusal::StoreMiss); };
    let device = crate::gpu::vk::try_ctx().and_then(|ctx| ctx.direct.as_ref());
    let lookup = |id: &StoreId| device.and_then(|device| device.prepared_objects_by_store_id(id).ok()).map(|(handle, _)| handle);
    let saved_word = |handle| plan::resource_facts(handle).map(|saved| saved.pixel.map(|(_, word)| word));
    let refused = |id: &StoreId| device.and_then(|device| device.store.as_ref())
        .map_or(Refusal::StoreMiss, |store| store.p7_pair_refusal(id));
    seal(registrations, pairs, vs, ps,
        device.map(|_| &lookup as &dyn Fn(&StoreId) -> Option<u16>), &saved_word, refused)
}

/// `resolve_at_seal` over explicit tables. `lookup` is None without a device;
/// `saved_word` gives the store's saved PS 0x203 word of a handle (None: no plan, Some(None): no
/// pixel stage).
fn seal(
    registrations: &Registrations, pairs: &Pairs, vs: PacketHeader, ps: Option<PacketHeader>,
    lookup: Option<&dyn Fn(&StoreId) -> Option<u16>>, saved_word: &dyn Fn(u16) -> Option<Option<u32>>,
    refused: impl FnOnce(&StoreId) -> Refusal,
) -> Result<SealedPair, Refusal> {
    let (vs_receipt, vs_generation, vs_stamp) = registrations.receipt_stamp(vs)?;
    let pixel = match ps {
        Some(header) => Some(registrations.receipt_stamp(header)?),
        None => None,
    };
    let dsc = match &pixel {
        Some((_, _, stamp)) => Some(stamp.registered.ps_shader_control.ok_or(Refusal::StoreUnformed)?),
        None => None,
    };
    let registered_ps = pixel.as_ref().map(|(_, _, stamp)| stamp.registered);
    let id = StoreId::new(vs_stamp.registered, registered_ps)
        .map_err(|_| Refusal::StoreUnformed)?;
    let lookup = lookup.ok_or(Refusal::StoreMiss)?;
    let pair = Pair { id, generations: [vs_generation, pixel.as_ref().map_or(0, |(_, generation, _)| *generation)] };
    let handle = match pairs.resolve(pair, || {
        super::counts::note_store_lookup();
        lookup(&id).map_or(Resolved::Miss, Resolved::Handle)
    }) {
        Resolved::Handle(handle) => handle,
        Resolved::Miss => return Err(refused(&id)),
        Resolved::WaysFull => return Err(Refusal::PairWaysFull),
        Resolved::HeaderChanged => return Err(Refusal::HeaderChanged),
        Resolved::Unformed(_) => return Err(Refusal::StoreUnformed),
    };
    if let Some(dsc) = dsc {
        // The store's saved word must be the registered one.
        if saved_word(handle).ok_or(Refusal::StoreMiss)? != Some(dsc) { return Err(Refusal::ShaderControl); }
    }
    let ps_receipt = pixel.as_ref().map(|(receipt, _, _)| *receipt);
    for receipt in [Some(vs_receipt), ps_receipt].into_iter().flatten() {
        if registrations.receipt_head(receipt) != Some(receipt.version_index.get()) { return Err(Refusal::HeaderChanged); }
    }
    Ok(SealedPair { handle, vs: vs_receipt, ps: ps_receipt, ps_word: dsc.unwrap_or(0) })
}

/// The recorder's check of a sealed pair's pixel stage: one Acquire load of the published head,
/// then one compare of the live context 0x203 with the registered word. No hash, no map, no lock.
pub(in crate::gpu::native_pass) fn recorder_ps_check(
    ps: StageReceipt, ps_word: u32, live_shader_control: u32,
) -> Result<(), Refusal> {
    recorder_check(REGISTRATIONS.get(), ps, ps_word, live_shader_control)
}

fn recorder_check(
    registrations: Option<&Registrations>, ps: StageReceipt, ps_word: u32, live_shader_control: u32,
) -> Result<(), Refusal> {
    if registrations.and_then(|rows| rows.receipt_head(ps)) != Some(ps.version_index.get()) {
        return Err(Refusal::HeaderChanged);
    }
    if live_shader_control != ps_word { return Err(Refusal::ShaderControl); }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// P3a: the words of a part, valued once at part open from the sealed record and checked guest reads.

/// A run of the part as the seal holds it. C2-W's `SealedRun` is `{ first, root, stages }`: this
/// adds the run's lowered pair (from its `SealedPair`).
pub(in crate::gpu::native_pass) struct RunInput<'a> {
    /// The run's opener: an index into `sh` and `starts`, from the part's first member.
    pub first: usize,
    pub lowered: &'a Lowered,
    /// The sealed walk's root, None when it was unread.
    pub root: Option<RootRecord>,
    /// `[vertex, pixel]` as the seal read them.
    pub stages: [StageHeader; 2],
}

/// The direct-slot table of a stage's user data block: at `U + 0`, one u16 per semantic, 0xffff
/// when absent. The root is semantic 1.
const UD_DIRECT: u64 = 0;
const ROOT_SEMANTIC: u64 = 1;

// The old core's SH registers a stage's words are compared with, as dword indices from 0xB000
// (shaders.rs: GS_USER_DATA, ES_PGM_LO, PS_USER_DATA, PS_PGM_LO). Refusal witnesses only.
const VERTEX_PGM_LO: u32 = 0xC8;
const PIXEL_PGM_LO: u32 = 0x08;
const PIXEL_USER_DATA: u32 = 0x0C;

/// The settled check of a part's reads (`Exec::settled` once R-RES merges it): called once, after
/// the last read.
pub(in crate::gpu::native_pass) trait Settle {
    /// Called once per part, before the first guest read (`evaluate`). Nothing is read here.
    fn begin(&mut self) {}
    fn settled(&mut self, mem: &mut dyn GuestWords, log: &ReadLog, tally: &mut Tally) -> Result<(), Refusal>;
}

/// What a part's span is: one point, or a run of packets. Passed to the settled query unchanged.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_pass) enum SpanKind {
    Point,
    Packets,
}

/// The opaque epoch a settled source hands out before a part's first guest read, and takes back after
/// its last. A stand-in for R-RES's `settle_epoch()` value: Copy, and `!Send` (it is only good on the
/// thread that took it). The stamp means whatever the source says; nothing here reads it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_pass) struct SettleEpoch {
    /// Read only by a source (tests, and R-RES's once it plugs in).
    #[allow(dead_code)]
    stamp: u64,
    thread: std::marker::PhantomData<*const ()>,
}

impl SettleEpoch {
    pub(in crate::gpu::native_pass) fn new(stamp: u64) -> Self {
        Self { stamp, thread: std::marker::PhantomData }
    }
}

/// What a settled source answers about a part's logged ranges.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_pass) enum Settled {
    /// No GPU-ordered write to these ranges is pending: the values read are the ones the PS5 would see.
    Proven,
    /// Not proven, for the named cause (a stable short name). The part refuses `bind_unknown`, counted
    /// `order_gate`; the last cause is on the `C2_WORDS` row as `order_gate_cause=`.
    Unknown(&'static str),
}

/// R-RES takes an epoch before the first read and checks all logged ranges
/// against that epoch after the last read. A proved answer still needs a reread.
pub(in crate::gpu::native_pass) trait SettleSource {
    fn settle_epoch(&mut self) -> SettleEpoch;
    fn settled(&mut self, log: &ReadLog, span: SpanKind, epoch: &SettleEpoch) -> Settled;
}

/// Fixture source with no settled proof.
#[cfg(test)]
struct NoSettleSource;

/// The C2_WORDS report describes only the source that evaluated its parts.
/// The optional walk recorder's NativeOrder is a separate client. Its
/// presence in this build does not settle a C2 input.
pub(in crate::gpu::native_pass) const SETTLE_SOURCE: &str = "none";

#[cfg(test)]
impl SettleSource for NoSettleSource {
    fn settle_epoch(&mut self) -> SettleEpoch { SettleEpoch::new(0) }

    fn settled(&mut self, _log: &ReadLog, _span: SpanKind, _epoch: &SettleEpoch) -> Settled { Settled::Unknown("none") }
}

/// The cause named when a part reached the settle step with no epoch (a bug in the caller): it refuses.
const NO_EPOCH: &str = "no_epoch";

/// The settle step: takes the source's epoch at `begin`, and asks it first at the end. `Unknown`
/// refuses `bind_unknown`, counted `order_gate`, with the cause kept for the row. Only after `Proven`
/// does `ReRead` run. A part that logged no read has nothing to settle.
struct Gate<'a> {
    source: &'a mut dyn SettleSource,
    span: SpanKind,
    epoch: Option<SettleEpoch>,
}

impl<'a> Gate<'a> {
    fn new(source: &'a mut dyn SettleSource, span: SpanKind) -> Self {
        Self { source, span, epoch: None }
    }
}

impl Settle for Gate<'_> {
    fn begin(&mut self) {
        self.epoch = Some(self.source.settle_epoch());
    }

    fn settled(&mut self, mem: &mut dyn GuestWords, log: &ReadLog, tally: &mut Tally) -> Result<(), Refusal> {
        if log.len() == 0 { return Ok(()); }
        let answer = match self.epoch.take() {
            Some(epoch) => self.source.settled(log, self.span, &epoch),
            None => Settled::Unknown(NO_EPOCH),
        };
        match answer {
            Settled::Proven => ReRead.settled(mem, log, tally),
            Settled::Unknown(cause) => {
                tally.order_gate += 1;
                tally.gate_cause = Some(cause);
                Err(Refusal::BindUnknown)
            }
        }
    }
}

/// The re-read, run only after a settled source answers `Proven` (the stand-in for the pre-read epoch):
/// every range read again and compared with what the first read saw. A difference refuses `bind_unknown`,
/// counted `order_moved`. It sees a write that lands between the two reads. It cannot see a GPU write that
/// is still pending at both: that is the settled source's to prove, which is why it never runs before it.
struct ReRead;

impl Settle for ReRead {
    fn settled(&mut self, mem: &mut dyn GuestWords, log: &ReadLog, tally: &mut Tally) -> Result<(), Refusal> {
        tally.settle_calls += 1;
        tally.settle_ranges += log.len() as u64;
        // The largest read is one group of loads.
        let mut again = [0u8; 64];
        for (address, first) in log.ranges() {
            let again = again.get_mut(..first.len()).ok_or(Refusal::ProgramInterface)?;
            if let Err(error) = mem.copy(address, again) {
                tally.order_reread += 1;
                return Err(copy_refusal(tally, error));
            }
            if again != first {
                tally.order_moved += 1;
                return Err(Refusal::BindUnknown);
            }
        }
        Ok(())
    }
}

/// Evaluates every SGPR and descriptor word of a part in one pass, at part open. Values come from the
/// sealed record (`runs`), the draw words (`starts`, each member's start instance from the part's
/// first member) and checked guest reads. `witness` only compares the old core's live registers with
/// them: it returns whether `(space, index)` holds `want`, and a mismatch refuses. `sh` is each
/// member's SH action from the part's first member: it must agree with the draw words, and gives no
/// value. Any refusal leaves `out` empty.
#[cfg(test)]
pub(in crate::gpu::native_pass) fn evaluate_part(
    out: &mut PartWords, runs: &[RunInput<'_>], sh: &[ShAction], starts: &[u32], span: SpanKind,
    witness: &mut dyn FnMut(Space, u32, u32) -> bool,
) -> Result<(), Refusal> {
    let begin = crate::gpu::flightrec::now();
    let mut tally = Tally::default();
    let result = evaluate(out, runs, sh, starts, witness, &mut Guest::new(), &mut Gate::new(&mut NoSettleSource, span), &mut tally);
    tally.parts = 1;
    tally.runs = runs.len() as u64;
    tally.reads_max = tally.guest_reads + tally.slot_reads;
    tally.open.add(crate::gpu::flightrec::now().saturating_sub(begin));
    tally.flush();
    result
}

pub(in crate::gpu::native_pass) fn evaluate_part_ordered(
    out: &mut PartWords, runs: &[RunInput<'_>], sh: &[ShAction], starts: &[u32], span: SpanKind,
    witness: &mut dyn FnMut(usize, Space, u32, u32) -> bool, source: &mut dyn SettleSource,
) -> Result<(), Refusal> {
    let begin = crate::gpu::flightrec::now();
    let mut tally = Tally::default();
    let mut gate = Gate::new(source, span);
    out.clear();
    gate.begin();
    let result = open_words_at(out, runs, sh, starts, witness, &mut Guest::new(), &mut gate, &mut tally, true);
    if let Err(reason) = result {
        out.clear();
        tally.refusal(reason);
    }
    tally.parts = 1;
    tally.runs = runs.len() as u64;
    tally.reads_max = tally.guest_reads + tally.slot_reads;
    tally.open.add(crate::gpu::flightrec::now().saturating_sub(begin));
    tally.flush();
    result
}

#[cfg(test)]
fn evaluate(
    out: &mut PartWords, runs: &[RunInput<'_>], sh: &[ShAction], starts: &[u32],
    witness: &mut dyn FnMut(Space, u32, u32) -> bool, mem: &mut dyn GuestWords, settle: &mut dyn Settle,
    tally: &mut Tally,
) -> Result<(), Refusal> {
    out.clear();
    // The settled source's epoch is taken here, before the first guest read of the part.
    settle.begin();
    let result = open_words(out, runs, sh, starts, witness, mem, settle, tally);
    if let Err(reason) = result {
        out.clear();
        tally.refusal(reason);
    }
    result
}

#[cfg(test)]
fn open_words(
    out: &mut PartWords, runs: &[RunInput<'_>], sh: &[ShAction], starts: &[u32],
    witness: &mut dyn FnMut(Space, u32, u32) -> bool, mem: &mut dyn GuestWords, settle: &mut dyn Settle,
    tally: &mut Tally,
) -> Result<(), Refusal> {
    open_words_at(out, runs, sh, starts, &mut |_, space, index, word| witness(space, index, word), mem, settle, tally, false)
}

#[allow(clippy::too_many_arguments)]
fn open_words_at(
    out: &mut PartWords, runs: &[RunInput<'_>], sh: &[ShAction], starts: &[u32],
    witness: &mut dyn FnMut(usize, Space, u32, u32) -> bool, mem: &mut dyn GuestWords, settle: &mut dyn Settle,
    tally: &mut Tally, ordered: bool,
) -> Result<(), Refusal> {
    // The runs cover the part's members, in order, from the first.
    let sound = !runs.is_empty() && runs[0].first == 0 && sh.len() == starts.len()
        && runs.windows(2).all(|pair| pair[0].first < pair[1].first)
        && runs.last().is_some_and(|run| run.first < starts.len());
    if !sound { return Err(Refusal::ProgramInterface); }
    let PartWords { values, reads } = out;
    let mut first: Option<Placed> = None;
    for (index, run) in runs.iter().enumerate() {
        let end = runs.get(index + 1).map_or(starts.len(), |next| next.first);
        let mut cx = Cx { mem: &mut *mem, log: &mut *reads, tally: &mut *tally };
        let mut at = |space, register, word| witness(index, space, register, word);
        let placed = evaluate_run(&mut cx, values, index, run, run.first..end, sh, starts,
            (ordered || index == 0).then_some(&mut at), if ordered { None } else { first.as_ref() }, ordered);
        match placed {
            Ok(placed) => if index == 0 { first = Some(placed) },
            Err(reason) => {
                if index > 0 { tally.later_runs_refused += 1; }
                return Err(reason);
            }
        }
    }
    settle.settled(mem, reads, tally)
}

/// Where the first run put its stages' roots: later runs must agree.
struct Placed {
    root: Option<[u32; 2]>,
    slots: [Option<u8>; 2],
}

/// One compare of a live register with a record value. Counted apart; never a value.
fn witnessed(
    cx: &mut Cx<'_>, witness: &mut dyn FnMut(Space, u32, u32) -> bool, index: u32, want: u32, reason: Refusal,
) -> Result<(), Refusal> {
    cx.tally.witness_reads += 1;
    if witness(Space::Sh, index, want) { return Ok(()); }
    cx.tally.witness_refused += 1;
    Err(reason)
}

/// The user word that holds the root pair: the stage's direct-slot table entry for semantic 1. Two
/// checked reads, counted as slot reads.
pub(in crate::gpu::native_pass) fn root_slot(cx: &mut Cx<'_>, user_data: u64, count: u8) -> Result<u8, Refusal> {
    if user_data == 0 { return Err(Refusal::Root); }
    let mut table = [0u8; 8];
    cx.copy(user_data.checked_add(UD_DIRECT).ok_or(Refusal::BindRead)?, &mut table, true)?;
    let entry = u64::from_le_bytes(table).checked_add(2 * ROOT_SEMANTIC).ok_or(Refusal::BindRead)?;
    let mut slot = [0u8; 2];
    cx.copy(entry, &mut slot, true)?;
    let slot = u16::from_le_bytes(slot);
    // 0xffff: the stage has no root semantic.
    if slot == 0xffff { return Err(Refusal::Root); }
    u8::try_from(slot).ok().filter(|&slot| u16::from(slot) + 2 <= u16::from(count)).ok_or(Refusal::ProgramInterface)
}

#[allow(clippy::too_many_arguments)]
fn evaluate_run(
    cx: &mut Cx<'_>, values: &mut Values, index: usize, run: &RunInput<'_>, members: std::ops::Range<usize>,
    sh: &[ShAction], starts: &[u32], mut witness: Option<&mut dyn FnMut(Space, u32, u32) -> bool>,
    earlier: Option<&Placed>, ordered: bool,
) -> Result<Placed, Refusal> {
    let lowered = run.lowered;
    let StageHeader::Header(vs) = run.stages[0] else { return Err(Refusal::ProgramInterface); };
    let ps = match (run.stages[1], &lowered.pixel) {
        (StageHeader::Absent, None) => None,
        (StageHeader::Header(header), Some((stage, _))) => Some((stage, header)),
        _ => return Err(Refusal::ProgramInterface),
    };
    let stages = [Some((false, &lowered.vertex, vs)), ps.map(|(stage, header)| (true, stage, header))];
    for (_, stage, header) in stages.iter().flatten() {
        if !header.complete { return Err(Refusal::HeaderChanged); }
        // The sealed header's declared user range is the stage's user count.
        if header.user_end() != Some(stage.user_count) { return Err(Refusal::ProgramInterface); }
    }
    // The start instance: the user word the header names, the opener's draw word.
    let location = vs.instance.ok_or(Refusal::ProgramInterface)?;
    let word = match location {
        0 => None,
        location => Some(location.checked_sub(GS_USER_DATA).filter(|&k| k < 32).ok_or(Refusal::ProgramInterface)? as u8),
    };
    let vertex = &lowered.vertex;
    // The translation overwrites the user word it takes as the base instance: it must be the header's.
    if vertex.base_instance.is_some() && vertex.base_instance != word { return Err(Refusal::ProgramInterface); }
    let start = *starts.get(run.first).ok_or(Refusal::ProgramInterface)?;
    // A block word the translation overwrites and the recipe never reads on the CPU may differ between
    // the run's members: each draws with its own first instance. Any other must not.
    let covered = word.is_some_and(|k| vertex.base_instance == Some(k) && vertex.user_mask >> k & 1 == 0);
    if word.is_some() && !covered && starts[members.clone()].iter().any(|&value| value != start) {
        cx.tally.instance_varies += 1;
        return Err(Refusal::ProgramInterface);
    }
    // The old arm's SH action for each member is a witness of the draw words, never a value.
    for member in members {
        let [base_vertex, instance] = sh.get(member).ok_or(Refusal::ProgramInterface)?;
        let unused = |register: u32| register.checked_sub(GS_USER_DATA)
            .is_some_and(|slot| slot < 32 && slot >= u32::from(vertex.user_count));
        let agrees = base_vertex.is_none_or(|(register, _)| ordered && unused(register))
            && instance.is_none_or(|(register, value)| value == starts[member]
                && (register == location || (ordered && vertex.base_instance.is_none() && unused(register))));
        if !agrees { return Err(Refusal::ShActionDiffers); }
    }
    // C2-W's rule (`SealedRun::root_words`): a stale guard on either stage refuses the run, even when that stage
    // needs no root. A root nothing consumed (`NotConsumed`) refuses only a stage that needs the root (below).
    if run.root.is_some_and(|record| record.guards.contains(&RootGuard::Stale)) { return Err(Refusal::Root); }
    let mut placed = Placed { root: None, slots: [None; 2] };
    for (pixel, stage, header) in stages.into_iter().flatten() {
        let inst = if pixel { None } else { word };
        let root = if (0..stage.user_count).any(|k| Some(k) != inst) {
            let unproven = if ordered { Refusal::ProgramInterface } else { Refusal::Root };
            let record = run.root.ok_or(unproven)?;
            if record.guards[usize::from(pixel)] != RootGuard::Consumed { return Err(unproven); }
            let slot = root_slot(cx, header.root_user, stage.user_count)?;
            if inst.is_some_and(|k| k == slot || k == slot + 1) { return Err(Refusal::ProgramInterface); }
            // Between the members of a part no SH write happens, so a later run's root is the first's.
            if let Some(earlier) = earlier {
                if earlier.root != Some(record.words) || earlier.slots[usize::from(pixel)] != Some(slot) {
                    return Err(Refusal::Root);
                }
            }
            placed.root = Some(record.words);
            placed.slots[usize::from(pixel)] = Some(slot);
            if let Some(witness) = witness.as_deref_mut() {
                let base = if pixel { PIXEL_USER_DATA } else { GS_USER_DATA } + u32::from(slot);
                witnessed(cx, witness, base, record.words[0], Refusal::Root)?;
                witnessed(cx, witness, base + 1, record.words[1], Refusal::Root)?;
            }
            Some((slot, record.words))
        } else {
            None
        };
        if let Some(witness) = witness.as_deref_mut() {
            let pgm = if pixel { PIXEL_PGM_LO } else { VERTEX_PGM_LO };
            witnessed(cx, witness, pgm, (header.entry >> 8) as u32, Refusal::ForeignShader)?;
            witnessed(cx, witness, pgm + 1, (header.entry >> 40 & 0xff) as u32, Refusal::ForeignShader)?;
        }
        let user = UserWords { count: stage.user_count, root, instance: inst.map(|k| (k, start)) };
        evaluate_stage(cx, StageEval { stage, entry: header.entry, user }, values, index as u16, pixel)?;
    }
    Ok(placed)
}

/// The registered content hash of a stage (`store_id::content_hash`, the store id's stage half), under
/// the same post-relocation header check as first sight. None: unregistered, or the header changed.
pub(in crate::gpu::native_pass) fn registered_content(header: PacketHeader) -> Option<u64> {
    let (_, stamp) = REGISTRATIONS.get()?.get(header.entry)?;
    checked_stage(header, Some(stamp), Unformed::RegisteredBytes).ok().map(|stage| stage.content.get())
}

/// Producer lookup with the same post-relocation header check as first sight.
pub(in crate::gpu::native_pass) fn registration_receipt(header: PacketHeader) -> Option<StageReceipt> {
    REGISTRATIONS.get()?.receipt(header)
}

/// Directly reads the published head. No address hash or probe is needed.
pub(in crate::gpu::native_pass) fn receipt_head(receipt: StageReceipt) -> Option<u16> {
    REGISTRATIONS.get()?.receipt_head(receipt)
}

pub(in crate::gpu::native_pass) fn program_stamp(header: PacketHeader, receipt: StageReceipt) -> Option<ProgramStamp> {
    let registrations = REGISTRATIONS.get()?;
    if registrations.receipt_head(receipt)? != receipt.version_index.get() { return None; }
    let (_, stamp) = registrations.versions.get(usize::from(receipt.version_index.get()) - 1)?.get()?;
    let stamp = *stamp;
    checked_stage(header, Some(stamp), Unformed::RegisteredBytes).ok()?;
    stamp.program.filter(|program| program.entry == header.entry)
}

pub(in crate::gpu::native_pass) fn receipt_generation(receipt: StageReceipt) -> Option<u64> {
    REGISTRATIONS.get()?.receipt_generation(receipt)
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::store_id::{HeaderInputs, VertexInputs};

    fn header() -> PacketHeader {
        PacketHeader {
            entry: 0x100, root_user: 0, pair_count: 0, pairs_matched: 0, hash: 0x99, complete: true,
            instance: Some(0), wave: Some(32), inputs: None, colors: None, early: None, user_end_plus_one: std::num::NonZeroU8::new(1),
        }
    }

    #[test]
    fn packet_hash_only_checks_the_registered_stage() {
        let header = header();
        let registered = RegisteredStage {
            content: std::num::NonZeroU64::new(0x42).unwrap(),
            ps_shader_control: None,
            inputs: HeaderInputs::Vertex(VertexInputs { wave64: false, instance_location: None }),
        };
        let stamp = Some(StageStamp { header_hash: header.hash, registered, program: None });
        assert_eq!(checked_stage(header, stamp, Unformed::VertexHeader), Ok(registered));
        let edited = PacketHeader { hash: 0x11, ..header };
        assert_eq!(checked_stage(edited, stamp, Unformed::VertexHeader), Err(Unformed::VertexHeader));
        let partial = PacketHeader { complete: false, ..header };
        assert_eq!(checked_stage(partial, stamp, Unformed::VertexHeader), Err(Unformed::VertexHeader));
    }

    #[test]
    fn t8_first_sight_is_write_once_and_changed_registration_looks_up_again() {
        let rows = Registrations::new(4, 2);
        let header = header();
        let registered = RegisteredStage {
            content: std::num::NonZeroU64::new(0x42).unwrap(), ps_shader_control: None,
            inputs: HeaderInputs::Vertex(VertexInputs { wave64: false, instance_location: None }),
        };
        let stamp = StageStamp { header_hash: header.hash, registered, program: None };
        let id = StoreId::new(registered, None).unwrap();
        let pairs = Pairs::new(4);
        rows.publish(header.entry, 1, Some(stamp));
        let (first, _) = rows.get(header.entry).unwrap();
        let pair = Pair { id, generations: [first, 0] };
        assert_eq!(pairs.resolve(pair, || Resolved::Handle(7)), Resolved::Handle(7));
        assert_eq!(pairs.resolve(pair, || panic!("hit wrote a second entry")), Resolved::Handle(7));
        let edited = StageStamp { header_hash: 0x11, ..stamp };
        rows.publish(header.entry, 2, Some(edited));
        let (second, stamp) = rows.get(header.entry).unwrap();
        assert!(checked_stage(header, Some(stamp), Unformed::VertexHeader).is_err());
        let edited_header = PacketHeader { hash: 0x11, ..header };
        assert_eq!(checked_stage(edited_header, Some(stamp), Unformed::VertexHeader), Ok(registered));
        let pair = Pair { id, generations: [second, 0] };
        assert_eq!(pairs.resolve(pair, || Resolved::Handle(8)), Resolved::Handle(8));
        rows.publish(header.entry, 3, Some(edited));
        assert!(rows.get(header.entry).is_none(), "full registration table left old generation live");
        assert_eq!(rows.full.load(Relaxed), 1);
    }

    #[test]
    fn receipts_keep_the_selected_version_when_the_same_header_is_registered_again() {
        let rows = Registrations::new(4, 2);
        let header = header();
        let registered = RegisteredStage {
            content: std::num::NonZeroU64::new(1).unwrap(), ps_shader_control: None,
            inputs: HeaderInputs::Vertex(VertexInputs { wave64: false, instance_location: None }),
        };
        let stamp = StageStamp { header_hash: header.hash, registered, program: None };
        assert!(rows.receipt(header).is_none());
        rows.publish(header.entry, 10, Some(stamp));
        let first = rows.receipt(header).unwrap();
        assert_eq!(rows.receipt_generation(first), Some(10));
        assert_eq!(rows.receipt_head(first), Some(first.version_index.get()));
        rows.publish(header.entry, 11, Some(stamp));
        let second = rows.receipt(header).unwrap();
        assert_eq!(first.address_slot, second.address_slot);
        assert_ne!(first.version_index, second.version_index);
        assert_eq!(rows.receipt_generation(first), Some(10));
        assert_eq!(rows.receipt_generation(second), Some(11));
        assert_eq!(rows.receipt_head(first), Some(second.version_index.get()));
        rows.publish(header.entry, 12, None);
        assert_eq!(rows.receipt_head(second), Some(0));
        assert!(rows.receipt(header).is_none());
    }

    #[test]
    fn t8_probe_cap_is_visible_and_keeps_the_other_pair() {
        let registered = RegisteredStage {
            content: std::num::NonZeroU64::new(0x42).unwrap(), ps_shader_control: None,
            inputs: HeaderInputs::Vertex(VertexInputs { wave64: false, instance_location: None }),
        };
        let id = StoreId::new(registered, None).unwrap();
        let pairs = Pairs::new(1);
        let pair = Pair { id, generations: [1, 0] };
        assert_eq!(pairs.resolve(pair, || Resolved::Handle(0)), Resolved::Handle(0));
        assert_eq!(pairs.resolve(Pair { generations: [2, 0], ..pair }, || panic!()), Resolved::WaysFull);
        assert_eq!(pairs.resolve(pair, || panic!()), Resolved::Handle(0));
        assert_eq!(pairs.entries.full(), 1);
    }

    mod seal {
        use super::*;
        use super::super::super::store_id::PixelInputs;
        use std::cell::{Cell, RefCell};

        const PS_WORD: u32 = 0x50;

        fn ps_header() -> PacketHeader {
            PacketHeader { entry: 0x200, hash: 0x77, ..header() }
        }

        fn vertex() -> RegisteredStage {
            RegisteredStage {
                content: std::num::NonZeroU64::new(0x42).unwrap(), ps_shader_control: None,
                inputs: HeaderInputs::Vertex(VertexInputs { wave64: false, instance_location: None }),
            }
        }

        fn pixel(word: Option<u32>) -> RegisteredStage {
            RegisteredStage {
                content: std::num::NonZeroU64::new(0x43).unwrap(), ps_shader_control: word,
                inputs: HeaderInputs::Pixel(PixelInputs {
                    wave64: false, input_addr: 0, export_formats: 0, early_tests: false, depth_export_format: 0, export_control: 0,
                }),
            }
        }

        fn tables(word: Option<u32>) -> (Registrations, Pairs) {
            let rows = Registrations::new(8, 8);
            rows.publish(0x100, 1, Some(StageStamp { header_hash: header().hash, registered: vertex(), program: None }));
            rows.publish(0x200, 2, Some(StageStamp { header_hash: ps_header().hash, registered: pixel(word), program: None }));
            (rows, Pairs::new(8))
        }

        /// A seal with a store that knows handle 5 and saves `saved` as its PS word.
        fn run(
            rows: &Registrations, pairs: &Pairs, ps: bool,
            saved: Option<Option<u32>>, seen: &RefCell<Vec<StoreId>>,
        ) -> Result<SealedPair, Refusal> {
            let lookup = |id: &StoreId| { seen.borrow_mut().push(*id); Some(5) };
            seal(rows, pairs, header(), ps.then(ps_header), Some(&lookup), &|_| saved, |_| Refusal::StoreMiss)
        }

        #[test]
        fn repeated_seals_use_one_id_and_handle() {
            let (rows, pairs) = tables(Some(PS_WORD));
            let seen = RefCell::new(Vec::new());
            for _ in 0..3 {
                let sealed = run(&rows, &pairs, true, Some(Some(PS_WORD)), &seen).unwrap();
                assert_eq!((sealed.handle, sealed.ps_word), (5, PS_WORD));
                assert!(sealed.ps.is_some());
            }
            assert_eq!(*seen.borrow(), [StoreId::new(vertex(), Some(pixel(Some(PS_WORD)))).unwrap()]);
        }

        #[test]
        fn a_cached_pair_miss_retains_its_named_draw_refusal() {
            for reason in [Refusal::MrtExportClassUnknown, Refusal::PixelInputControl] {
                let (rows, pairs) = tables(Some(PS_WORD));
                let lookups = std::cell::Cell::new(0);
                let lookup = |_: &StoreId| { lookups.set(lookups.get() + 1); None };
                let id = StoreId::new(vertex(), Some(pixel(Some(PS_WORD)))).unwrap();
                for _ in 0..2 {
                    let named = |seen: &StoreId| { assert_eq!(*seen, id); reason };
                    assert_eq!(seal(&rows, &pairs, header(), Some(ps_header()), Some(&lookup),
                        &|_| panic!("saved word read on miss"), named), Err(reason));
                }
                assert_eq!(lookups.get(), 1);
            }
        }

        #[test]
        fn a_pixel_pair_requires_a_registered_word() {
            let (rows, pairs) = tables(None);
            let seen = RefCell::new(Vec::new());
            let vertex_only = run(&rows, &pairs, false, Some(None), &seen).unwrap();
            assert_eq!((vertex_only.ps, vertex_only.ps_word), (None, 0));
            assert_eq!(run(&rows, &pairs, true, Some(None), &seen), Err(Refusal::StoreUnformed));
        }

        #[test]
        fn a_saved_word_that_differs_refuses_as_shader_control() {
            let (rows, pairs) = tables(Some(PS_WORD));
            let seen = RefCell::new(Vec::new());
            for saved in [Some(Some(0x10)), Some(None)] {
                assert_eq!(run(&rows, &pairs, true, saved, &seen), Err(Refusal::ShaderControl));
            }
            assert_eq!(run(&rows, &pairs, true, None, &seen), Err(Refusal::StoreMiss));
        }

        #[test]
        fn misses_and_a_moved_header_refuse_by_name() {
            let (rows, pairs) = tables(Some(PS_WORD));
            let seen: RefCell<Vec<StoreId>> = RefCell::new(Vec::new());
            let ps = |header| seal(&rows, &pairs, header, None, Some(&|_| Some(1)), &|_| Some(None), |_| Refusal::StoreMiss);
            assert_eq!(ps(PacketHeader { entry: 0x300, ..header() }), Err(Refusal::StoreMiss));
            assert_eq!(ps(PacketHeader { hash: 1, ..header() }), Err(Refusal::HeaderChanged));
            assert_eq!(ps(header()).map(|sealed| sealed.handle), Ok(1));
            let no_device = seal(&rows, &pairs, header(), None, None, &|_| Some(None), |_| Refusal::StoreMiss);
            assert_eq!(no_device.err(), Some(Refusal::StoreMiss));
            assert!(seen.borrow().is_empty());
            let full = Pairs::new(1);
            let other = StageStamp { header_hash: 9, registered: vertex(), program: None };
            rows.publish(0x400, 3, Some(other));
            let seal_at = |entry| seal(&rows, &full, PacketHeader { entry, hash: if entry == 0x400 { 9 } else { header().hash }, ..header() },
                None, Some(&|_| Some(1)), &|_| Some(None), |_| Refusal::StoreMiss);
            assert!(seal_at(0x100).is_ok());
            assert_eq!(seal_at(0x400).err(), Some(Refusal::PairWaysFull));
        }

        #[test]
        fn a_registration_replaced_after_the_seal_is_a_header_change_at_the_recorder() {
            let (rows, pairs) = tables(Some(PS_WORD));
            let seen = RefCell::new(Vec::new());
            let sealed = run(&rows, &pairs, true, Some(Some(PS_WORD)), &seen).unwrap();
            let ps = sealed.ps.unwrap();
            assert_eq!(recorder_check(Some(&rows), ps, sealed.ps_word, PS_WORD), Ok(()));
            rows.publish(0x200, 3, Some(StageStamp { header_hash: ps_header().hash, registered: pixel(Some(PS_WORD)), program: None }));
            assert_eq!(recorder_check(Some(&rows), ps, sealed.ps_word, PS_WORD), Err(Refusal::HeaderChanged));
            assert_eq!(recorder_check(None, ps, sealed.ps_word, PS_WORD), Err(Refusal::HeaderChanged));
            // A registration replaced while the seal resolves is caught by its last read.
            let (rows, pairs) = tables(Some(PS_WORD));
            let replace = |_: &StoreId| {
                rows.publish(0x200, 3, Some(StageStamp { header_hash: ps_header().hash, registered: pixel(Some(PS_WORD)), program: None }));
                Some(5)
            };
            let sealed = seal(&rows, &pairs, header(), Some(ps_header()), Some(&replace), &|_| Some(Some(PS_WORD)), |_| Refusal::StoreMiss);
            assert_eq!(sealed, Err(Refusal::HeaderChanged));
        }

        #[test]
        fn a_changed_live_word_refuses_at_the_recorder() {
            let (rows, pairs) = tables(Some(PS_WORD));
            let seen = RefCell::new(Vec::new());
            let sealed = run(&rows, &pairs, true, Some(Some(PS_WORD)), &seen).unwrap();
            let ps = sealed.ps.unwrap();
            assert_eq!(recorder_check(Some(&rows), ps, sealed.ps_word, 0x10), Err(Refusal::ShaderControl));
        }

        #[test]
        fn the_recorder_makes_no_probe() {
            let (rows, pairs) = tables(Some(PS_WORD));
            let seen = RefCell::new(Vec::new());
            PROBES.with(|probes| probes.set(0));
            let sealed = run(&rows, &pairs, true, Some(Some(PS_WORD)), &seen).unwrap();
            assert_eq!(PROBES.with(Cell::get), 2, "a seal makes one address probe per stage");
            PROBES.with(|probes| probes.set(0));
            let ps = sealed.ps.unwrap();
            for _ in 0..1000 {
                assert_eq!(recorder_check(Some(&rows), ps, sealed.ps_word, PS_WORD), Ok(()));
            }
            assert_eq!(PROBES.with(Cell::get), 0);
            // A repeat seal of the same pair hits the pair table: the lookup runs once.
            run(&rows, &pairs, true, Some(Some(PS_WORD)), &seen).unwrap();
            assert_eq!(seen.borrow().len(), 1);
        }

        #[test]
        fn an_unset_store_changes_nothing() {
            // This process has no DS_NATIVE_STORE: no store, no device, no registration table walk.
            PROBES.with(|probes| probes.set(0));
            assert!(!super::super::super::store::startup::enabled());
            assert_eq!(resolve_at_seal(header(), Some(ps_header())), Err(Refusal::StoreMiss));
            assert_eq!(resolve_at_seal(header(), None), Err(Refusal::StoreMiss));
            assert_eq!(PROBES.with(Cell::get), 0, "no address probe");
            assert!(plan::lowered(0).is_none());
            assert!(plan::resource_facts(0).is_none());
            assert!(objects(0).is_none());
        }

        #[test]
        fn an_unset_store_gives_no_pair_writes_and_makes_no_lookup() {
            assert!(!super::super::super::store::startup::enabled());
            use super::super::super::counts;
            let global_before = counts::store_lookups();
            let before = counts::test_thread_store_lookups();
            // This worker must advance the real counter between the snapshots.
            // An equality on the process-wide count fails even with no other test running.
            std::thread::spawn(counts::note_store_lookup).join().unwrap();
            assert!(counts::store_lookups() > global_before);
            for handle in [0, 1, u16::MAX] {
                assert!(plan::pair_writes(handle).is_none());
            }
            assert_eq!(counts::test_thread_store_lookups(), before);
            counts::note_store_lookup();
            assert_eq!(counts::test_thread_store_lookups() - before, 1);
        }

        #[test]
        fn unarmed_the_seal_returns_before_any_probe() {
            PROBES.with(|probes| probes.set(0));
            assert!(!super::super::super::store::startup::enabled());
            assert_eq!(resolve_at_seal(header(), None), Err(Refusal::StoreMiss));
            assert_eq!(PROBES.with(Cell::get), 0);
        }
    }
}

#[cfg(test)]
mod mrt_tests {
    use super::*;
    use ash::vk::Format as F;

    #[test]
    fn checks_only_emitted_and_bound_outputs() {
        use MrtClass::{Float, Sint, Uint};
        let mut expected = [None; 8];
        expected[..3].copy_from_slice(&[Some(Float), Some(Uint), Some(Sint)]);
        let mut views = [None; 8];
        views[..4].copy_from_slice(&[Some(F::B8G8R8A8_SRGB), Some(F::R16_UINT), Some(F::R32_SINT), Some(F::UNDEFINED)]);
        assert_eq!(check_mrt_classes(&expected, &views), Ok(()));
        views[1] = Some(F::R16_SINT);
        let mismatch = mrt::Refusal::ClassMismatch { slot: 1, expected: Uint, observed: Sint };
        assert_eq!(check_mrt_classes(&expected, &views), Err(mismatch));
        assert_eq!(mismatch.to_string(), "mrt_class_mismatch slot=1 expected=uint observed=sint");
        views[1] = Some(F::UNDEFINED);
        assert_eq!(check_mrt_classes(&expected, &views), Err(mrt::Refusal::TargetClassUnknown { slot: 1 }));
        assert_eq!(check_mrt_classes(&[None; 8], &views), Ok(()));
        views[1] = None;
        assert_eq!(check_mrt_classes(&expected, &views), Ok(()));
        assert_eq!(mrt_check(0, &views), Err(mrt::Refusal::StoreMiss));
    }
}

#[cfg(test)]
mod word_tests {
    use super::*;
    use super::super::bindings::tests::{ENTRY, Memory, ROOT, START, family_memory};
    use super::super::plan::{family, lower, lower_stage, StageInput};
    use super::super::store::recipe::RecipeOp;
    use crate::gpu::forward::PacketWord;
    use crate::mem::GuestCopyError;
    use std::cell::Cell;
    use std::num::NonZeroU8;

    /// The stage's user data block `U` and its direct-slot table, as the shader object lays them out.
    const USER: u64 = 0x1000;
    const TABLE: u64 = 0x2000;
    /// The registers a witness is asked about: the root pair at the slot (0), the vertex program
    /// address, and for a pixel stage its own.
    const VERTEX_REGISTERS: [u32; 4] = [0x8c, 0x8d, 0xc8, 0xc9];

    fn header(entry: u64, user_end: u8, instance: Option<u32>) -> PacketHeader {
        PacketHeader {
            entry, root_user: USER, pair_count: 0, pairs_matched: 0, hash: 1, complete: true, instance,
            wave: Some(64), inputs: None, colors: None, early: None, user_end_plus_one: NonZeroU8::new(user_end + 1),
        }
    }

    fn vertex_header() -> PacketHeader {
        header(ENTRY, 3, Some(0x8e))
    }

    fn root() -> RootRecord {
        RootRecord { words: [ROOT as u32, (ROOT >> 32) as u32], guards: [RootGuard::Consumed, RootGuard::NotConsumed] }
    }

    fn memory() -> Memory {
        let mut memory = family_memory();
        memory.put64(USER, TABLE);
        memory.put16(TABLE + 2, 0);
        memory
    }

    /// The registers the family fixture's record implies.
    fn registers() -> Vec<(u32, u32)> {
        vec![(0x8c, ROOT as u32), (0x8d, (ROOT >> 32) as u32), (0xc8, (ENTRY >> 8) as u32), (0xc9, (ENTRY >> 40 & 0xff) as u32)]
    }

    /// A witness over a register file. It asks nothing outside `allowed` (it panics) and counts asks.
    struct Regs {
        file: Vec<(u32, u32)>,
        allowed: Vec<u32>,
        asked: Cell<usize>,
    }

    impl Regs {
        fn new(file: Vec<(u32, u32)>) -> Self {
            Self { file, allowed: VERTEX_REGISTERS.to_vec(), asked: Cell::new(0) }
        }

        fn equals(&self, space: Space, index: u32, want: u32) -> bool {
            assert_eq!(space, Space::Sh);
            assert!(self.allowed.contains(&index), "the witness was asked about register {index:#x}");
            self.asked.set(self.asked.get() + 1);
            self.file.iter().any(|&(register, value)| register == index && value == want)
        }
    }

    fn run<'a>(lowered: &'a Lowered, first: usize, root: Option<RootRecord>, stages: [StageHeader; 2]) -> RunInput<'a> {
        RunInput { first, lowered, root, stages }
    }

    fn vertex_only(lowered: &Lowered) -> RunInput<'_> {
        run(lowered, 0, Some(root()), [StageHeader::Header(vertex_header()), StageHeader::Absent])
    }

    const NO_SH: ShAction = [None, None];

    struct Opened {
        result: Result<(), Refusal>,
        words: PartWords,
        tally: Tally,
        memory: Memory,
        asked: usize,
    }

    /// A test-only settled source that proves every range: it lets the re-read run.
    struct Proven;

    impl SettleSource for Proven {
        fn settle_epoch(&mut self) -> SettleEpoch { SettleEpoch::new(0) }
        fn settled(&mut self, _log: &ReadLog, _span: SpanKind, _epoch: &SettleEpoch) -> Settled { Settled::Proven }
    }

    /// A settled source that records what it was asked and answers `Unknown`.
    struct Asked(usize);

    impl SettleSource for Asked {
        fn settle_epoch(&mut self) -> SettleEpoch { SettleEpoch::new(0) }
        fn settled(&mut self, log: &ReadLog, _span: SpanKind, _epoch: &SettleEpoch) -> Settled {
            self.0 += log.len();
            Settled::Unknown("asked")
        }
    }

    fn open(runs: &[RunInput<'_>], sh: &[ShAction], starts: &[u32], mut memory: Memory, regs: Regs) -> Opened {
        let mut words = PartWords::default();
        let mut tally = Tally::default();
        let result = evaluate(&mut words, runs, sh, starts, &mut |space, index, want| regs.equals(space, index, want),
            &mut memory, &mut Gate::new(&mut Proven, SpanKind::Packets), &mut tally);
        Opened { result, words, tally, memory, asked: regs.asked.get() }
    }

    fn family_part(lowered: &Lowered) -> Opened {
        open(&[vertex_only(lowered)], &[NO_SH], &[START], memory(), Regs::new(registers()))
    }

    fn expected_block() -> Vec<u32> {
        let mut block = vec![0u32; 31];
        block[..3].copy_from_slice(&[ROOT as u32, (ROOT >> 32) as u32, START]);
        for i in 0..16 { block[3 + i] = 0xb000 + i as u32; }
        block[19] = 0xc000;
        block[20] = 0xc001;
        block[29] = ENTRY as u32;
        block[30] = (ENTRY >> 32) as u32;
        block
    }

    #[test]
    fn a_family_part_opens_from_the_record_and_a_matching_witness() {
        let lowered = family::lowered();
        let opened = family_part(&lowered);
        assert_eq!(opened.result, Ok(()));
        assert_eq!(opened.words.sgpr(0, false), Some(&expected_block()[..]));
        assert_eq!(opened.words.descriptor(0, false, 1), Some((1, &[0xe0, 0xe1, 0xe2, 0xe3][..])));
        let tally = &opened.tally;
        // The slot table (two reads), seven for the chain and loads, and every one read again once.
        assert_eq!((tally.slot_reads, tally.guest_reads), (2, 7));
        assert_eq!((tally.settle_calls, tally.settle_ranges, opened.memory.copies), (1, 9, 2 + 7 + 9));
        // Four compares of the record's values with the live registers; none refused.
        assert_eq!((opened.asked, tally.witness_reads, tally.witness_refused, tally.refused), (4, 4, 0, 0));
    }

    #[test]
    fn a_witness_can_only_refuse_and_a_value_never_comes_from_it() {
        let lowered = family::lowered();
        // Each compared register differing refuses by its own name, and nothing is written.
        for (at, reason) in [(0, Refusal::Root), (1, Refusal::Root), (2, Refusal::ForeignShader), (3, Refusal::ForeignShader)] {
            let mut file = registers();
            file[at].1 ^= 1;
            let opened = open(&[vertex_only(&lowered)], &[NO_SH], &[START], memory(), Regs::new(file));
            assert_eq!(opened.result, Err(reason), "register {at}");
            assert_eq!((opened.words.stage_count(), opened.words.reads.len()), (0, 0));
            assert_eq!((opened.tally.witness_refused, opened.tally.refused), (1, 1));
        }
        // A register file that agrees on the compared words and differs everywhere else gives the
        // same block: the witness is asked only the four, and has no way to hand back a value.
        let mut other = registers();
        other.extend((0..0x40).map(|i| (0x100 + i, 0xdead_0000 + i)));
        let opened = open(&[vertex_only(&lowered)], &[NO_SH], &[START], memory(), Regs::new(other));
        assert_eq!(opened.words.sgpr(0, false), family_part(&lowered).words.sgpr(0, false));
        assert_eq!(opened.words.sgpr(0, false), Some(&expected_block()[..]));
    }

    #[test]
    fn a_later_run_that_cannot_be_valued_at_open_refuses_the_part_and_is_counted() {
        let lowered = family::lowered();
        let good = || run(&lowered, 1, Some(root()), [StageHeader::Header(vertex_header()), StageHeader::Absent]);
        let two = |second: RunInput<'_>| open(&[vertex_only(&lowered), second], &[NO_SH, NO_SH], &[START, START], memory(), Regs::new(registers()));
        let opened = two(good());
        assert_eq!(opened.result, Ok(()));
        assert_eq!((opened.words.stage_count(), opened.words.sgpr(1, false)), (2, opened.words.sgpr(0, false)));
        // Two runs are read in one pass and one settled call: the witness is asked once.
        assert_eq!((opened.asked, opened.tally.settle_calls, opened.tally.slot_reads, opened.tally.later_runs_refused), (4, 1, 4, 0));
        let reads = opened.memory.copies;
        // The second run's root unread; stale; a different root from the first run's.
        for (second, reason) in [
            (run(&lowered, 1, None, [StageHeader::Header(vertex_header()), StageHeader::Absent]), Refusal::Root),
            (run(&lowered, 1, Some(RootRecord { guards: [RootGuard::Stale; 2], ..root() }), [StageHeader::Header(vertex_header()), StageHeader::Absent]), Refusal::Root),
            (run(&lowered, 1, Some(RootRecord { words: [ROOT as u32 + 8, 0], ..root() }), [StageHeader::Header(vertex_header()), StageHeader::Absent]), Refusal::Root),
            (run(&lowered, 1, Some(root()), [StageHeader::Unread, StageHeader::Absent]), Refusal::ProgramInterface),
        ] {
            let opened = two(second);
            assert_eq!(opened.result, Err(reason));
            assert_eq!((opened.tally.later_runs_refused, opened.tally.refused, opened.words.stage_count()), (1, 1, 0));
        }
        // A refusal at the first run is not a later run's.
        let first_bad = open(&[run(&lowered, 0, None, [StageHeader::Header(vertex_header()), StageHeader::Absent]), good()],
            &[NO_SH, NO_SH], &[START, START], memory(), Regs::new(registers()));
        assert_eq!((first_bad.result, first_bad.tally.later_runs_refused), (Err(Refusal::Root), 0));
        // No guest read is made after the open: reads happen only inside it (the counter holds).
        assert!(reads > 0);
    }

    #[test]
    fn the_settled_fallback_reads_every_range_again_and_a_moved_word_refuses() {
        let lowered = family::lowered();
        // A byte of the first range written between the two reads: the ninth copy is the last of the pass.
        let mut moved = memory();
        moved.flip = Some((9, USER));
        let opened = open(&[vertex_only(&lowered)], &[NO_SH], &[START], moved, Regs::new(registers()));
        assert_eq!(opened.result, Err(Refusal::BindUnknown));
        assert_eq!((opened.tally.order_moved, opened.tally.order_reread, opened.words.stage_count()), (1, 0, 0));
        // The same write after the pass does nothing: nothing is read again later.
        let mut late = memory();
        late.flip = Some((10, USER));
        assert_eq!(open(&[vertex_only(&lowered)], &[NO_SH], &[START], late, Regs::new(registers())).result, Ok(()));
        // A range that can no longer be read refuses as a read does.
        struct Gone(Memory, usize);
        impl GuestWords for Gone {
            fn copy(&mut self, address: u64, out: &mut [u8]) -> Result<(), GuestCopyError> {
                self.1 += 1;
                if self.1 > 9 { return Err(GuestCopyError::Generation); }
                self.0.copy(address, out)
            }
            fn forwarded(&mut self, address: u64, guest: u32) -> PacketWord { self.0.forwarded(address, guest) }
        }
        let mut words = PartWords::default();
        let mut tally = Tally::default();
        let result = evaluate(&mut words, &[vertex_only(&lowered)], &[NO_SH], &[START], &mut |_, _, _| true,
            &mut Gone(memory(), 0), &mut Gate::new(&mut Proven, SpanKind::Packets), &mut tally);
        assert_eq!((result, tally.order_reread, tally.order_moved), (Err(Refusal::BindUnknown), 1, 0));
    }

    #[test]
    fn the_native_order_proves_a_part_on_completed_timelines_and_refuses_a_pending_writer() {
        use super::super::native_order::{NativeOrder, cause, tests::View};
        let lowered = family::lowered();
        let part = |view: &View| {
            let mut order = NativeOrder::new(view);
            let mut words = PartWords::default();
            let mut tally = Tally::default();
            let mut memory = memory();
            let regs = Regs::new(registers());
            let result = evaluate(&mut words, &[vertex_only(&lowered)], &[NO_SH], &[START],
                &mut |space, index, want| regs.equals(space, index, want), &mut memory, &mut Gate::new(&mut order, SpanKind::Packets), &mut tally);
            (result, words, tally, memory.copies)
        };
        // Nothing pending: proven, then every range is read again.
        let (result, words, tally, copies) = part(&View::default());
        assert_eq!(result, Ok(()));
        assert_eq!(words.sgpr(0, false), Some(&expected_block()[..]));
        assert_eq!((tally.order_gate, tally.settle_calls, tally.settle_ranges, copies), (0, 1, 9, 2 + 7 + 9));
        // Another queue's writer of a word the part read, one batch short of done: refused, no reread.
        let view = View::default();
        {
            let mut s = view.0.borrow_mut();
            s.writers = vec![(USER, USER + 4, 1, 5)];
            s.done[1] = 4;
        }
        let (result, words, tally, copies) = part(&view);
        assert_eq!(result, Err(Refusal::BindUnknown));
        assert_eq!((words.stage_count(), tally.order_gate, tally.settle_calls, copies), (0, 1, 0, 2 + 7));
        assert_eq!(tally.gate_cause, Some(cause::WRITER_PENDING));
        // The same writer once its batch is done.
        view.0.borrow_mut().done[1] = 5;
        assert_eq!(part(&view).0, Ok(()));
    }

    #[test]
    fn the_gate_refuses_a_part_that_needs_guest_reads_until_a_settled_source_proves_it() {
        let lowered = family::lowered();
        let part = |source: &mut dyn SettleSource| {
            let mut words = PartWords::default();
            let mut tally = Tally::default();
            let mut memory = memory();
            let regs = Regs::new(registers());
            let result = evaluate(&mut words, &[vertex_only(&lowered)], &[NO_SH], &[START],
                &mut |space, index, want| regs.equals(space, index, want), &mut memory, &mut Gate::new(source, SpanKind::Packets), &mut tally);
            (result, words, tally, memory.copies)
        };
        // The production source answers Unknown: the part refuses, no value leaves, nothing is read again.
        let (result, words, tally, copies) = part(&mut NoSettleSource);
        assert_eq!(result, Err(Refusal::BindUnknown));
        assert_eq!((words.stage_count(), words.reads.len()), (0, 0));
        assert_eq!((tally.order_gate, tally.order_moved, tally.order_reread, tally.settle_calls, tally.refused), (1, 0, 0, 0, 1));
        assert_eq!((tally.gate_cause, copies), (Some("none"), 2 + 7));
        // Asked once, with every range the part read.
        let mut asked = Asked(0);
        assert_eq!(part(&mut asked).0, Err(Refusal::BindUnknown));
        assert_eq!(asked.0, 9);
        // A source that proves lets the re-read run: the same part opens and every range is read again.
        let (result, words, tally, copies) = part(&mut Proven);
        assert_eq!(result, Ok(()));
        assert_eq!(words.sgpr(0, false), Some(&expected_block()[..]));
        assert_eq!((tally.order_gate, tally.settle_calls, tally.settle_ranges, copies), (0, 1, 9, 2 + 7 + 9));
        // Proven does not skip the compare: a word that moved between the two reads still refuses.
        let mut moved = memory();
        moved.flip = Some((9, USER));
        let opened = open(&[vertex_only(&lowered)], &[NO_SH], &[START], moved, Regs::new(registers()));
        assert_eq!((opened.result, opened.tally.order_moved, opened.tally.order_gate), (Err(Refusal::BindUnknown), 1, 0));
    }

    #[test]
    fn a_part_that_logged_no_guest_read_is_not_gated() {
        let mut empty = Asked(0);
        let mut tally = Tally::default();
        let log = ReadLog::default();
        assert_eq!(Gate::new(&mut empty, SpanKind::Point).settled(&mut memory(), &log, &mut tally), Ok(()));
        assert_eq!((empty.0, tally.order_gate, tally.settle_calls, tally.refused, tally.gate_cause), (0, 0, 0, 0, None));
    }

    /// One shared event list: the source and the memory both write to it, in the order things happen.
    type Events = std::rc::Rc<std::cell::RefCell<Vec<&'static str>>>;

    /// Records the guest reads (and re-reads) made through it.
    struct Reading(Memory, Events);

    impl GuestWords for Reading {
        fn copy(&mut self, address: u64, out: &mut [u8]) -> Result<(), GuestCopyError> {
            self.1.borrow_mut().push("read");
            self.0.copy(address, out)
        }
        fn forwarded(&mut self, address: u64, guest: u32) -> PacketWord { self.0.forwarded(address, guest) }
    }

    /// A recording source: the epoch it hands out, what `settled` was given, and the order of events.
    struct Recording {
        events: Events,
        span: Option<SpanKind>,
        ranges: Option<usize>,
        epoch: Option<SettleEpoch>,
        answer: Settled,
    }

    impl SettleSource for Recording {
        fn settle_epoch(&mut self) -> SettleEpoch {
            self.events.borrow_mut().push("epoch");
            SettleEpoch::new(77)
        }
        fn settled(&mut self, log: &ReadLog, span: SpanKind, epoch: &SettleEpoch) -> Settled {
            self.events.borrow_mut().push("settled");
            (self.span, self.ranges, self.epoch) = (Some(span), Some(log.len()), Some(*epoch));
            self.answer
        }
    }

    #[test]
    fn the_epoch_is_taken_before_the_first_read_and_settled_is_asked_after_the_last() {
        let lowered = family::lowered();
        let events = Events::default();
        let mut source = Recording { events: events.clone(), span: None, ranges: None, epoch: None, answer: Settled::Proven };
        let mut words = PartWords::default();
        let mut tally = Tally::default();
        let regs = Regs::new(registers());
        let mut reading = Reading(memory(), events.clone());
        let result = evaluate(&mut words, &[vertex_only(&lowered)], &[NO_SH], &[START],
            &mut |space, index, want| regs.equals(space, index, want), &mut reading,
            &mut Gate::new(&mut source, SpanKind::Packets), &mut tally);
        assert_eq!(result, Ok(()));
        // The epoch first, then the part's 9 reads (2 slot reads and 7), then one settled call, and only
        // then the re-read of the 9 ranges that Proven lets run.
        let mut want = vec!["epoch"];
        want.extend(std::iter::repeat("read").take(9));
        want.push("settled");
        want.extend(std::iter::repeat("read").take(9));
        assert_eq!(*events.borrow(), want);
        // It was given the whole log, the span kind of the part and the very epoch it handed out.
        assert_eq!((source.span, source.ranges, source.epoch), (Some(SpanKind::Packets), Some(9), Some(SettleEpoch::new(77))));
        assert_eq!(tally.gate_cause, None);
        // A part that refuses before its last read never asks: the epoch is taken, `settled` is not.
        let refused = Events::default();
        let mut source = Recording { events: refused.clone(), span: None, ranges: None, epoch: None, answer: Settled::Proven };
        let mut tally = Tally::default();
        let mut reading = Reading(memory(), refused.clone());
        let result = evaluate(&mut words, &[vertex_only(&lowered)], &[NO_SH], &[START], &mut |_, _, _| false, &mut reading,
            &mut Gate::new(&mut source, SpanKind::Point), &mut tally);
        assert!(result.is_err());
        assert_eq!(refused.borrow().first(), Some(&"epoch"));
        assert!(!refused.borrow().contains(&"settled"));
    }

    #[test]
    fn the_cause_of_an_unknown_answer_is_kept_by_name() {
        let lowered = family::lowered();
        let events = Events::default();
        let mut source = Recording { events: events.clone(), span: None, ranges: None, epoch: None, answer: Settled::Unknown("pending_write") };
        let mut words = PartWords::default();
        let mut tally = Tally::default();
        let regs = Regs::new(registers());
        let mut reading = Reading(memory(), events.clone());
        let result = evaluate(&mut words, &[vertex_only(&lowered)], &[NO_SH], &[START],
            &mut |space, index, want| regs.equals(space, index, want), &mut reading,
            &mut Gate::new(&mut source, SpanKind::Point), &mut tally);
        // Refused with the cause; no re-read ran (the 9 reads are all there were).
        assert_eq!((result, tally.order_gate, tally.gate_cause), (Err(Refusal::BindUnknown), 1, Some("pending_write")));
        assert_eq!(events.borrow().iter().filter(|&&event| event == "read").count(), 9);
        assert_eq!(source.span, Some(SpanKind::Point));
        // A gate that never had its epoch taken refuses by its own name rather than ask.
        // (`open_words` skips `begin`, which `evaluate` calls.)
        let mut words = PartWords::default();
        let mut tally = Tally::default();
        let result = open_words(&mut words, &[vertex_only(&lowered)], &[NO_SH], &[START],
            &mut |space, index, want| regs.equals(space, index, want), &mut reading,
            &mut Gate::new(&mut source, SpanKind::Point), &mut tally);
        assert_eq!((result, tally.order_gate, tally.gate_cause), (Err(Refusal::BindUnknown), 1, Some("no_epoch")));
    }

    #[test]
    fn the_start_instance_is_each_members_own_only_where_the_translation_overwrites_it() {
        let lowered = family::lowered();
        let members = |lowered: &Lowered, starts: &[u32], location: Option<u32>| {
            let header = PacketHeader { instance: location, ..vertex_header() };
            let runs = [run(lowered, 0, Some(root()), [StageHeader::Header(header), StageHeader::Absent])];
            open(&runs, &vec![NO_SH; starts.len()], starts, memory(), Regs::new(registers()))
        };
        // Covered: the base-instance word is not read on the CPU (mask 0b011), so members differ and the
        // block carries the opener's.
        let opened = members(&lowered, &[5, 9, 5], Some(0x8e));
        assert_eq!(opened.result, Ok(()));
        assert_eq!(opened.words.sgpr(0, false).map(|block| block[2]), Some(5));
        // A recipe that reads word 2 on the CPU, or one with no base-instance word, needs one value.
        let mut rows = family::rows();
        rows[0].b = 0b111;
        let read = Lowered { vertex: lower_stage(&rows, &family::spec(3), Some(&family::bits()), 0).unwrap(), ..family::lowered() };
        let mut spec = family::spec(3);
        spec.base_instance_sgpr = None;
        let plain = Lowered { vertex: lower_stage(&family::rows(), &spec, Some(&family::bits()), 0).unwrap(), ..family::lowered() };
        for other in [&read, &plain] {
            let opened = members(other, &[5, 9], Some(0x8e));
            assert_eq!((opened.result, opened.tally.instance_varies), (Err(Refusal::ProgramInterface), 1));
            let same = members(other, &[5, 5, 5], Some(0x8e));
            assert_eq!((same.result, same.words.sgpr(0, false).map(|block| block[2])), (Ok(()), Some(5)));
        }
        // The header's instance word must be the one the translation overwrites.
        assert_eq!(members(&lowered, &[5], Some(0x8d)).result, Err(Refusal::ProgramInterface));
        assert_eq!(members(&lowered, &[5], Some(0)).result, Err(Refusal::ProgramInterface));
        assert_eq!(members(&lowered, &[5], None).result, Err(Refusal::ProgramInterface));
        // A location past the user words has no word.
        assert_eq!(members(&lowered, &[5], Some(0x8c + 32)).result, Err(Refusal::ProgramInterface));
    }

    #[test]
    fn the_old_arms_sh_action_is_a_witness_of_the_draw_words_and_never_a_value() {
        let lowered = family::lowered();
        let with = |sh: ShAction, start: u32| open(&[vertex_only(&lowered)], &[sh], &[start], memory(), Regs::new(registers()));
        assert_eq!(with(NO_SH, START).result, Ok(()));
        // The CPU path wrote the start instance at the header's location.
        assert_eq!(with([None, Some((0x8e, START))], START).result, Ok(()));
        for wrong in [[None, Some((0x8d, START))], [None, Some((0x8e, START + 1))], [Some((0x90, 3)), None]] {
            assert_eq!(with(wrong, START).result, Err(Refusal::ShActionDiffers), "{wrong:?}");
        }
        // Its value is never the block's: the block holds the draw word.
        let opened = with([None, Some((0x8e, START))], START);
        assert_eq!(opened.words.sgpr(0, false).map(|block| block[2]), Some(START));
    }

    #[test]
    fn a_record_that_does_not_fit_the_program_refuses_by_name() {
        let lowered = family::lowered();
        let vs = StageHeader::Header(vertex_header());
        let part = |runs: &[RunInput<'_>], sh: &[ShAction], starts: &[u32], memory: Memory| {
            open(runs, sh, starts, memory, Regs::new(registers())).result
        };
        let ok = |input: RunInput<'_>| part(&[input], &[NO_SH], &[START], memory());
        assert_eq!(ok(vertex_only(&lowered)), Ok(()));
        // The shape of the part.
        assert_eq!(part(&[], &[NO_SH], &[START], memory()), Err(Refusal::ProgramInterface));
        assert_eq!(part(&[run(&lowered, 1, Some(root()), [vs, StageHeader::Absent])], &[NO_SH, NO_SH], &[START, START], memory()), Err(Refusal::ProgramInterface));
        assert_eq!(part(&[vertex_only(&lowered)], &[NO_SH, NO_SH], &[START], memory()), Err(Refusal::ProgramInterface));
        assert_eq!(part(&[vertex_only(&lowered), vertex_only(&lowered)], &[NO_SH], &[START], memory()), Err(Refusal::ProgramInterface));
        // The headers.
        assert_eq!(ok(run(&lowered, 0, Some(root()), [StageHeader::Unread, StageHeader::Absent])), Err(Refusal::ProgramInterface));
        assert_eq!(ok(run(&lowered, 0, Some(root()), [StageHeader::Absent, StageHeader::Absent])), Err(Refusal::ProgramInterface));
        assert_eq!(ok(run(&lowered, 0, Some(root()), [vs, StageHeader::Header(vertex_header())])), Err(Refusal::ProgramInterface));
        assert_eq!(ok(run(&lowered, 0, Some(root()), [vs, StageHeader::Unread])), Err(Refusal::ProgramInterface));
        let partial = PacketHeader { complete: false, ..vertex_header() };
        assert_eq!(ok(run(&lowered, 0, Some(root()), [StageHeader::Header(partial), StageHeader::Absent])), Err(Refusal::HeaderChanged));
        // The user count of the header against the lowered stage's.
        for user_end in [None, Some(2), Some(4)] {
            let header = PacketHeader { user_end_plus_one: user_end.and_then(|end: u8| NonZeroU8::new(end + 1)), ..vertex_header() };
            assert_eq!(ok(run(&lowered, 0, Some(root()), [StageHeader::Header(header), StageHeader::Absent])), Err(Refusal::ProgramInterface));
        }
        // The root: unread, not consumed, stale; no user data block; no root semantic; a slot that
        // leaves no room for the pair.
        for record in [None, Some(RootRecord { guards: [RootGuard::NotConsumed; 2], ..root() }), Some(RootRecord { guards: [RootGuard::Stale; 2], ..root() })] {
            assert_eq!(ok(run(&lowered, 0, record, [vs, StageHeader::Absent])), Err(Refusal::Root));
        }
        let no_block = PacketHeader { root_user: 0, ..vertex_header() };
        assert_eq!(ok(run(&lowered, 0, Some(root()), [StageHeader::Header(no_block), StageHeader::Absent])), Err(Refusal::Root));
        for (slot, reason) in [(0xffff, Refusal::Root), (2, Refusal::ProgramInterface), (1, Refusal::ProgramInterface), /* the pair would hold the instance word */ (0x100, Refusal::ProgramInterface)] {
            let mut memory = memory();
            memory.put16(TABLE + 2, slot);
            assert_eq!(part(&[vertex_only(&lowered)], &[NO_SH], &[START], memory), Err(reason), "slot {slot:#x}");
        }
    }

    #[test]
    fn a_pixel_stage_with_no_user_data_needs_no_root_and_is_witnessed_by_its_own_program_address() {
        let mut spec = family::spec(0);
        spec.stage = rdna::translate::Stage::Fragment;
        spec.base_instance_sgpr = None;
        let rows = [family::row(RecipeOp::Stage, 16, 0, 0, 6), family::row(RecipeOp::Sgpr, 0, 0, 4, 4)];
        let pixel = StageInput { rows: &rows, spec: &spec, write_bits: Some(&[]), code_hash: 2 };
        let vertex_spec = family::spec(3);
        let vertex_rows = family::rows();
        let vertex_bits = family::bits();
        let vertex = StageInput { rows: &vertex_rows, spec: &vertex_spec, write_bits: Some(&vertex_bits), code_hash: 1 };
        let lowered = lower(vertex, Some((pixel, 0x50))).unwrap();
        let ps = header(0x7100_0000, 0, None);
        let runs = [run(&lowered, 0, Some(root()), [StageHeader::Header(vertex_header()), StageHeader::Header(ps)])];
        let mut file = registers();
        file.extend([(0x08, 0x71_0000), (0x09, 0)]);
        let mut regs = Regs::new(file.clone());
        regs.allowed.extend([0x08, 0x09]);
        let opened = open(&runs, &[NO_SH], &[START], memory(), regs);
        assert_eq!(opened.result, Ok(()));
        let code = 0x7100_0000u64;
        assert_eq!(opened.words.sgpr(0, true), Some(&[0, 0, 0, 0, code as u32, (code >> 32) as u32][..]));
        // Six compares: the vertex root pair and program address, the pixel program address. The
        // pixel stage reads no slot table of its own.
        assert_eq!((opened.asked, opened.tally.slot_reads), (6, 2));
        // A pixel program address that differs refuses as a foreign shader.
        file.last_mut().unwrap().1 = 1;
        let mut regs = Regs::new(file);
        regs.allowed.extend([0x08, 0x09]);
        assert_eq!(open(&runs, &[NO_SH], &[START], memory(), regs).result, Err(Refusal::ForeignShader));
        // A pixel header with a user range its lowered stage does not have.
        let wrong = [run(&lowered, 0, Some(root()), [StageHeader::Header(vertex_header()), StageHeader::Header(header(0x7100_0000, 2, None))])];
        assert_eq!(open(&wrong, &[NO_SH], &[START], memory(), Regs::new(registers())).result, Err(Refusal::ProgramInterface));
        // Pixel stage present in the record and absent from the recipe's pair, and the other way.
        let vertex_only_pair = Lowered { pixel: None, ..lowered.clone() };
        let runs = [run(&vertex_only_pair, 0, Some(root()), [StageHeader::Header(vertex_header()), StageHeader::Header(ps)])];
        assert_eq!(open(&runs, &[NO_SH], &[START], memory(), Regs::new(registers())).result, Err(Refusal::ProgramInterface));
    }

    #[test]
    fn a_stale_guard_on_either_stage_refuses_the_run_and_a_not_consumed_one_only_where_the_root_is_needed() {
        let guards = |guards: [RootGuard; 2]| Some(RootRecord { guards, ..root() });
        // A vertex-only run: the pixel guard belongs to a stage the run does not have, and a stale one still refuses.
        let lowered = family::lowered();
        let vs = StageHeader::Header(vertex_header());
        let vertex = |guards: Option<RootRecord>| open(&[run(&lowered, 0, guards, [vs, StageHeader::Absent])], &[NO_SH], &[START], memory(), Regs::new(registers())).result;
        assert_eq!(vertex(guards([RootGuard::Consumed, RootGuard::NotConsumed])), Ok(()));
        assert_eq!(vertex(guards([RootGuard::Consumed, RootGuard::Stale])), Err(Refusal::Root));
        assert_eq!(vertex(guards([RootGuard::Stale, RootGuard::Consumed])), Err(Refusal::Root));
        // NotConsumed on the stage that needs its root refuses, whatever the other guard says.
        assert_eq!(vertex(guards([RootGuard::NotConsumed, RootGuard::Consumed])), Err(Refusal::Root));
        assert_eq!(vertex(guards([RootGuard::NotConsumed, RootGuard::NotConsumed])), Err(Refusal::Root));
        // A pixel stage with no user data needs no root: its guard is free to be NotConsumed but never Stale.
        let mut spec = family::spec(0);
        spec.stage = rdna::translate::Stage::Fragment;
        spec.base_instance_sgpr = None;
        let rows = [family::row(RecipeOp::Stage, 16, 0, 0, 6), family::row(RecipeOp::Sgpr, 0, 0, 4, 4)];
        let pixel = StageInput { rows: &rows, spec: &spec, write_bits: Some(&[]), code_hash: 2 };
        let vertex_spec = family::spec(3);
        let vertex_rows = family::rows();
        let vertex_bits = family::bits();
        let stage = StageInput { rows: &vertex_rows, spec: &vertex_spec, write_bits: Some(&vertex_bits), code_hash: 1 };
        let both = lower(stage, Some((pixel, 0x50))).unwrap();
        let ps = header(0x7100_0000, 0, None);
        let pair = |guards: Option<RootRecord>| {
            let mut file = registers();
            file.extend([(0x08, 0x71_0000), (0x09, 0)]);
            let mut regs = Regs::new(file);
            regs.allowed.extend([0x08, 0x09]);
            open(&[run(&both, 0, guards, [vs, StageHeader::Header(ps)])], &[NO_SH], &[START], memory(), regs).result
        };
        assert_eq!(pair(guards([RootGuard::Consumed, RootGuard::NotConsumed])), Ok(()));
        assert_eq!(pair(guards([RootGuard::Consumed, RootGuard::Consumed])), Ok(()));
        assert_eq!(pair(guards([RootGuard::Consumed, RootGuard::Stale])), Err(Refusal::Root));
        assert_eq!(pair(guards([RootGuard::Stale, RootGuard::Stale])), Err(Refusal::Root));
        assert_eq!(pair(guards([RootGuard::NotConsumed, RootGuard::Stale])), Err(Refusal::Root));
    }

    #[test]
    fn the_row_is_zero_until_a_part_opens_and_counts_one_part_after() {
        let row = || {
            let mut out = String::new();
            super::super::bindings::render(&mut out, "T", super::super::store::startup::enabled());
            out
        };
        // No part has opened in this process: the store is unset, the row is all zeros.
        let before = row();
        assert!(before.starts_with("NPASS C2_WORDS label=T armed=0 parts=0 runs=0 record_words=0 slot_reads=0 guest_reads=0"), "{before}");
        assert!(before.contains(" refused=0 ") && before.contains(" bind_read=0") && before.trim_end().ends_with("refused_other=0"), "{before}");
        // The gate and its source are on the row: the count is zero, the source is the production one.
        assert!(before.contains(" order_gate=0 ") && before.contains(" settle_source=none "), "{before}");
        assert!(before.contains(" order_gate_cause=- "), "{before}");
        // One open that refuses (no runs) is one part and one refusal, counted by name.
        let mut words = PartWords::default();
        assert_eq!(evaluate_part(&mut words, &[], &[], &[], SpanKind::Packets, &mut |_, _, _| panic!("no register is asked")), Err(Refusal::ProgramInterface));
        let after = row();
        assert!(after.contains(" parts=1 runs=0 ") && after.contains(" refused=1 ") && after.contains(" program_interface=1 "), "{after}");
        assert!(after.contains(" witness_reads=0 ") && after.contains(" settle_calls=0 "), "{after}");
        // A part the settled source refused puts its cause name on the row, and the last one wins. Only
        // this test reads the totals, so it is the one place a tally is flushed by hand.
        let gated = Tally { order_gate: 1, gate_cause: Some("pending_write"), ..Tally::default() };
        gated.flush();
        let gated = row();
        assert!(gated.contains(" order_gate=1 ") && gated.contains(" order_gate_cause=pending_write "), "{gated}");
        Tally { gate_cause: Some("none"), ..Tally::default() }.flush();
        assert!(row().contains(" order_gate_cause=none "));
    }

}
