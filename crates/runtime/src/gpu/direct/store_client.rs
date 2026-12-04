//! First-sight lookup for the packet consumer.

use std::fmt::Write;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::{Acquire, Relaxed, Release}};

use super::super::readers::{PacketHeader, packet_header};
use super::bindings::StageResourceFacts;
use super::capture::{DropReason, Table, mix};
use super::part::Refusal;
use super::store::PreparedObjects;
use super::store_id::{MrtClasses, PresetWrites, RegisteredStage, StoreId, Unformed, alpha_to_mask_reset, native_early_ok, sealed_early_ok};

#[derive(Clone, Copy)]
pub(crate) struct StageStamp {
    header_hash: u64,
    registered: RegisteredStage,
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
    (header.complete && header.entry == entry).then_some(StageStamp { header_hash: header.hash, registered })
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
}

/// First-member inputs. Depth and stencil writes come from the game preset.
pub(in crate::gpu::native_pass) struct EarlyOkDraw {
    pub z_write: bool,
    pub s_write: bool,
    /// Old-core context 0x203, used only to refuse a mismatch.
    pub shader_control_witness: u32,
}

fn checked_early_ok(ps: RegisteredStage, draw: EarlyOkDraw) -> Result<bool, Unformed> {
    let dsc = ps.ps_shader_control.ok_or(Unformed::PixelHeader)?;
    if draw.shader_control_witness != dsc {
        return Err(Unformed::ShaderControlWitnessDiffers);
    }
    native_early_ok(dsc, alpha_to_mask_reset()?, draw.z_write, draw.s_write, crate::gpu::tune::early_auto())
}

/// Resolve once at first sight after the existing alpha-to-coverage setter gate.
/// The caller keeps the result in its walk slot.
pub(in crate::gpu::native_pass) fn resolve(
    vs: PacketHeader, ps: Option<PacketHeader>, colour_count: Option<u8>, mrt: Option<MrtClasses>,
    early_ok_draw: Option<EarlyOkDraw>,
) -> Resolved {
    if ps.is_some() && early_ok_draw.is_none() {
        return Resolved::Unformed(Unformed::EarlyOk);
    }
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
    let id = (|| {
        let early_ok = match registered_ps.zip(early_ok_draw) {
            Some((ps, draw)) => checked_early_ok(ps, draw),
            None => Err(Unformed::EarlyOk),
        };
        StoreId::new(registered_vs, registered_ps, colour_count, mrt, early_ok)
    })();
    let id = match id {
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

/// Saved resource facts for the stage plan, indexed by the translator's plan order.
pub(in crate::gpu::native_pass) fn resource_facts(
    handle: u16,
) -> Option<(StageResourceFacts<'static>, Option<StageResourceFacts<'static>>)> {
    crate::gpu::vk::try_ctx()?.direct.as_ref()?.store.as_ref()?.resource_facts(handle)
}

/// The binding join borrows the startup arena and the recorded PS object word.
pub(in crate::gpu::native_pass) mod plan {
    use super::super::part::Refusal;
    use super::super::plan::Lowered;
    use super::super::store::startup::SavedPlan;

    pub(in crate::gpu::native_pass) fn resource_facts(handle: u16) -> Option<SavedPlan<'static>> {
        crate::gpu::vk::try_ctx()?.direct.as_ref()?.store.as_ref()?.resource_plan(handle)
    }

    /// The pure lowering of a handle's recipes, made once at store load. None without a store
    /// or for no such handle; Err names why the pair cannot be lowered. No lock, no lookup.
    pub(in crate::gpu::native_pass) fn lowered(handle: u16) -> Option<Result<&'static Lowered, Refusal>> {
        crate::gpu::vk::try_ctx()?.direct.as_ref()?.store.as_ref()?.lowered(handle)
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
    /// `tune::early_auto()` when the id was formed.
    pub early_auto: bool,
}

impl SealedPair {
    /// One Relaxed load: the host tune that formed the id still holds. A flip between seal and
    /// draw would make the id a different one.
    pub(in crate::gpu::native_pass) fn tune_holds(&self) -> Result<(), Refusal> {
        tune_check(self.early_auto, crate::gpu::tune::early_auto())
    }
}

fn tune_check(sealed: bool, now: bool) -> Result<(), Refusal> {
    if sealed == now { Ok(()) } else { Err(Refusal::StoreUnformed) }
}

/// Resolve a run's pair once, at seal, from the registered 0x203 word of its pixel stage and
/// the preset's write marks. No live register is read. Every refusal is a named one: the old
/// path stays in force.
pub(in crate::gpu::native_pass) fn resolve_at_seal(
    vs: PacketHeader, ps: Option<PacketHeader>, colour_count: Option<u8>, mrt: Option<MrtClasses>,
    writes: Option<PresetWrites>,
) -> Result<SealedPair, Refusal> {
    if !super::store::startup::enabled() { return Err(Refusal::StoreMiss); }
    let (Some(registrations), Some(pairs)) = (REGISTRATIONS.get(), PAIRS.get()) else { return Err(Refusal::StoreMiss); };
    let device = crate::gpu::vk::try_ctx().and_then(|ctx| ctx.direct.as_ref());
    let lookup = |id: &StoreId| device.and_then(|device| device.prepared_objects_by_store_id(id).ok()).map(|(handle, _)| handle);
    let saved_word = |handle| plan::resource_facts(handle).map(|saved| saved.pixel.map(|(_, word)| word));
    seal(registrations, pairs, crate::gpu::tune::early_auto(), vs, ps, colour_count, mrt, writes,
        device.map(|_| &lookup as &dyn Fn(&StoreId) -> Option<u16>), &saved_word)
}

/// `resolve_at_seal` over explicit tables. `lookup` is None without a device;
/// `saved_word` gives the store's saved PS 0x203 word of a handle (None: no plan, Some(None): no
/// pixel stage).
fn seal(
    registrations: &Registrations, pairs: &Pairs, early_auto: bool,
    vs: PacketHeader, ps: Option<PacketHeader>, colour_count: Option<u8>, mrt: Option<MrtClasses>,
    writes: Option<PresetWrites>,
    lookup: Option<&dyn Fn(&StoreId) -> Option<u16>>, saved_word: &dyn Fn(u16) -> Option<Option<u32>>,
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
    let early_ok = match dsc {
        Some(dsc) => sealed_early_ok(dsc, writes, early_auto),
        None => Err(Unformed::EarlyOk),
    };
    let registered_ps = pixel.as_ref().map(|(_, _, stamp)| stamp.registered);
    let id = StoreId::new(vs_stamp.registered, registered_ps, colour_count, mrt, early_ok)
        .map_err(|_| Refusal::StoreUnformed)?;
    let lookup = lookup.ok_or(Refusal::StoreMiss)?;
    let pair = Pair { id, generations: [vs_generation, pixel.as_ref().map_or(0, |(_, generation, _)| *generation)] };
    let handle = match pairs.resolve(pair, || {
        super::counts::note_store_lookup();
        lookup(&id).map_or(Resolved::Miss, Resolved::Handle)
    }) {
        Resolved::Handle(handle) => handle,
        Resolved::Miss => return Err(Refusal::StoreMiss),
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
    Ok(SealedPair { handle, vs: vs_receipt, ps: ps_receipt, ps_word: dsc.unwrap_or(0), early_auto })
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

/// Producer lookup with the same post-relocation header check as first sight.
pub(in crate::gpu::native_pass) fn registration_receipt(header: PacketHeader) -> Option<StageReceipt> {
    REGISTRATIONS.get()?.receipt(header)
}

/// Directly reads the published head. No address hash or probe is needed.
pub(in crate::gpu::native_pass) fn receipt_head(receipt: StageReceipt) -> Option<u16> {
    REGISTRATIONS.get()?.receipt_head(receipt)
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
        let stamp = Some(StageStamp { header_hash: header.hash, registered });
        assert_eq!(checked_stage(header, stamp, Unformed::VertexHeader), Ok(registered));
        let edited = PacketHeader { hash: 0x11, ..header };
        assert_eq!(checked_stage(edited, stamp, Unformed::VertexHeader), Err(Unformed::VertexHeader));
        let partial = PacketHeader { complete: false, ..header };
        assert_eq!(checked_stage(partial, stamp, Unformed::VertexHeader), Err(Unformed::VertexHeader));
    }

    #[test]
    fn shader_control_witness_can_only_refuse() {
        use super::super::store_id::{HeaderInputs, PixelInputs};
        let ps = RegisteredStage {
            content: std::num::NonZeroU64::new(1).unwrap(),
            ps_shader_control: Some(0x50),
            inputs: HeaderInputs::Pixel(PixelInputs {
                wave64: false, input_addr: 0, export_formats: 0, early_tests: false,
                depth_export_format: 0, export_control: 0,
            }),
        };
        let mismatch = EarlyOkDraw { z_write: true, s_write: false, shader_control_witness: 0x10 };
        assert_eq!(checked_early_ok(ps, mismatch), Err(Unformed::ShaderControlWitnessDiffers));
        let match_with_kill = EarlyOkDraw { z_write: true, s_write: false, shader_control_witness: 0x50 };
        assert_eq!(checked_early_ok(ps, match_with_kill), Ok(false));
        let match_no_writes = EarlyOkDraw { z_write: false, s_write: false, shader_control_witness: 0x50 };
        assert_eq!(checked_early_ok(ps, match_no_writes), Ok(crate::gpu::tune::early_auto()));
    }

    #[test]
    fn pixel_header_early_tests_cannot_supply_early_ok() {
        let ps = PacketHeader { early: Some(true), ..header() };
        assert_eq!(resolve(header(), Some(ps), Some(0), None, None), Resolved::Unformed(Unformed::EarlyOk));
    }

    #[test]
    fn t8_first_sight_is_write_once_and_changed_registration_looks_up_again() {
        let rows = Registrations::new(4, 2);
        let header = header();
        let registered = RegisteredStage {
            content: std::num::NonZeroU64::new(0x42).unwrap(), ps_shader_control: None,
            inputs: HeaderInputs::Vertex(VertexInputs { wave64: false, instance_location: None }),
        };
        let stamp = StageStamp { header_hash: header.hash, registered };
        let id = StoreId::new(registered, None, Some(0), None, Err(Unformed::EarlyOk)).unwrap();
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
        let stamp = StageStamp { header_hash: header.hash, registered };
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
        let id = StoreId::new(registered, None, Some(0), None, Err(Unformed::EarlyOk)).unwrap();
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
        const KILL: PresetWrites = PresetWrites { z_write: true, s_write: false };
        const QUIET: PresetWrites = PresetWrites { z_write: false, s_write: false };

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
            rows.publish(0x100, 1, Some(StageStamp { header_hash: header().hash, registered: vertex() }));
            rows.publish(0x200, 2, Some(StageStamp { header_hash: ps_header().hash, registered: pixel(word) }));
            (rows, Pairs::new(8))
        }

        /// A seal with a store that knows handle 5 and saves `saved` as its PS word.
        fn run(
            rows: &Registrations, pairs: &Pairs, early_auto: bool, ps: bool, writes: Option<PresetWrites>,
            saved: Option<Option<u32>>, seen: &RefCell<Vec<StoreId>>,
        ) -> Result<SealedPair, Refusal> {
            let lookup = |id: &StoreId| { seen.borrow_mut().push(*id); Some(5) };
            seal(rows, pairs, early_auto, header(), ps.then(ps_header), Some(0), None, writes, Some(&lookup), &|_| saved)
        }

        #[test]
        fn the_id_formed_from_the_registered_word_equals_the_old_resolves() {
            for early_auto in [false, true] {
                for writes in [QUIET, KILL, PresetWrites { z_write: false, s_write: true }] {
                    let (rows, pairs) = tables(Some(PS_WORD));
                    let seen = RefCell::new(Vec::new());
                    let sealed = run(&rows, &pairs, early_auto, true, Some(writes), Some(Some(PS_WORD)), &seen).unwrap();
                    // The old resolve forms it from the same word as its witness, and the preset's marks.
                    let old = StoreId::new(vertex(), Some(pixel(Some(PS_WORD))), Some(0), None,
                        native_early_ok(PS_WORD, alpha_to_mask_reset().unwrap(), writes.z_write, writes.s_write, early_auto)).unwrap();
                    assert_eq!(*seen.borrow(), [old]);
                    assert_eq!((sealed.handle, sealed.ps_word, sealed.early_auto), (5, PS_WORD, early_auto));
                    assert!(sealed.ps.is_some());
                }
            }
            // And with a matching witness, the old checked form gives the same value.
            let witness = EarlyOkDraw { z_write: true, s_write: false, shader_control_witness: PS_WORD };
            assert_eq!(checked_early_ok(pixel(Some(PS_WORD)), witness), sealed_early_ok(PS_WORD, Some(KILL), crate::gpu::tune::early_auto()));
        }

        #[test]
        fn a_vertex_pair_needs_no_word_and_a_killing_pixel_stage_needs_the_marks() {
            let (rows, pairs) = tables(Some(PS_WORD));
            let seen = RefCell::new(Vec::new());
            let vertex_only = run(&rows, &pairs, true, false, None, Some(None), &seen).unwrap();
            assert_eq!((vertex_only.ps, vertex_only.ps_word), (None, 0));
            // Bit 6 of the registered word is KILL_ENABLE.
            assert_eq!(run(&rows, &pairs, true, true, None, Some(Some(PS_WORD)), &seen), Err(Refusal::StoreUnformed));
            let (rows, pairs) = tables(Some(0x10));
            assert!(run(&rows, &pairs, true, true, None, Some(Some(0x10)), &seen).is_ok(), "no kill: the marks do not matter");
            let (rows, pairs) = tables(None);
            assert_eq!(run(&rows, &pairs, true, true, Some(QUIET), Some(None), &seen), Err(Refusal::StoreUnformed));
        }

        #[test]
        fn a_saved_word_that_differs_refuses_as_shader_control() {
            let (rows, pairs) = tables(Some(PS_WORD));
            let seen = RefCell::new(Vec::new());
            for saved in [Some(Some(0x10)), Some(None)] {
                assert_eq!(run(&rows, &pairs, true, true, Some(QUIET), saved, &seen), Err(Refusal::ShaderControl));
            }
            assert_eq!(run(&rows, &pairs, true, true, Some(QUIET), None, &seen), Err(Refusal::StoreMiss));
        }

        #[test]
        fn misses_and_a_moved_header_refuse_by_name() {
            let (rows, pairs) = tables(Some(PS_WORD));
            let seen: RefCell<Vec<StoreId>> = RefCell::new(Vec::new());
            let ps = |header| seal(&rows, &pairs, true, header, None, Some(0), None, None, Some(&|_| Some(1)), &|_| Some(None));
            assert_eq!(ps(PacketHeader { entry: 0x300, ..header() }), Err(Refusal::StoreMiss));
            assert_eq!(ps(PacketHeader { hash: 1, ..header() }), Err(Refusal::HeaderChanged));
            assert_eq!(ps(header()).map(|sealed| sealed.handle), Ok(1));
            let no_device = seal(&rows, &pairs, true, header(), None, Some(0), None, None, None, &|_| Some(None));
            assert_eq!(no_device.err(), Some(Refusal::StoreMiss));
            assert!(seen.borrow().is_empty());
            let full = Pairs::new(1);
            let other = StageStamp { header_hash: 9, registered: vertex() };
            rows.publish(0x400, 3, Some(other));
            let seal_at = |entry| seal(&rows, &full, true, PacketHeader { entry, hash: if entry == 0x400 { 9 } else { header().hash }, ..header() },
                None, Some(0), None, None, Some(&|_| Some(1)), &|_| Some(None));
            assert!(seal_at(0x100).is_ok());
            assert_eq!(seal_at(0x400).err(), Some(Refusal::PairWaysFull));
        }

        #[test]
        fn a_registration_replaced_after_the_seal_is_a_header_change_at_the_recorder() {
            let (rows, pairs) = tables(Some(PS_WORD));
            let seen = RefCell::new(Vec::new());
            let sealed = run(&rows, &pairs, true, true, Some(QUIET), Some(Some(PS_WORD)), &seen).unwrap();
            let ps = sealed.ps.unwrap();
            assert_eq!(recorder_check(Some(&rows), ps, sealed.ps_word, PS_WORD), Ok(()));
            rows.publish(0x200, 3, Some(StageStamp { header_hash: ps_header().hash, registered: pixel(Some(PS_WORD)) }));
            assert_eq!(recorder_check(Some(&rows), ps, sealed.ps_word, PS_WORD), Err(Refusal::HeaderChanged));
            assert_eq!(recorder_check(None, ps, sealed.ps_word, PS_WORD), Err(Refusal::HeaderChanged));
            // A registration replaced while the seal resolves is caught by its last read.
            let (rows, pairs) = tables(Some(PS_WORD));
            let replace = |_: &StoreId| {
                rows.publish(0x200, 3, Some(StageStamp { header_hash: ps_header().hash, registered: pixel(Some(PS_WORD)) }));
                Some(5)
            };
            let sealed = seal(&rows, &pairs, true, header(), Some(ps_header()), Some(0), None, Some(QUIET), Some(&replace), &|_| Some(Some(PS_WORD)));
            assert_eq!(sealed, Err(Refusal::HeaderChanged));
        }

        #[test]
        fn a_live_word_or_a_flipped_tune_refuses_at_the_recorder() {
            let (rows, pairs) = tables(Some(PS_WORD));
            let seen = RefCell::new(Vec::new());
            let sealed = run(&rows, &pairs, true, true, Some(QUIET), Some(Some(PS_WORD)), &seen).unwrap();
            let ps = sealed.ps.unwrap();
            assert_eq!(recorder_check(Some(&rows), ps, sealed.ps_word, 0x10), Err(Refusal::ShaderControl));
            assert_eq!(tune_check(true, true), Ok(()));
            assert_eq!(tune_check(true, false), Err(Refusal::StoreUnformed));
            assert_eq!(tune_check(false, true), Err(Refusal::StoreUnformed));
            assert_eq!(SealedPair { early_auto: crate::gpu::tune::early_auto(), ..sealed }.tune_holds(), Ok(()));
        }

        #[test]
        fn the_recorder_makes_no_probe() {
            let (rows, pairs) = tables(Some(PS_WORD));
            let seen = RefCell::new(Vec::new());
            PROBES.with(|probes| probes.set(0));
            let sealed = run(&rows, &pairs, true, true, Some(QUIET), Some(Some(PS_WORD)), &seen).unwrap();
            assert_eq!(PROBES.with(Cell::get), 2, "a seal makes one address probe per stage");
            PROBES.with(|probes| probes.set(0));
            let ps = sealed.ps.unwrap();
            for _ in 0..1000 {
                assert_eq!(recorder_check(Some(&rows), ps, sealed.ps_word, PS_WORD), Ok(()));
            }
            assert_eq!(PROBES.with(Cell::get), 0);
            // A repeat seal of the same pair hits the pair table: the lookup runs once.
            run(&rows, &pairs, true, true, Some(QUIET), Some(Some(PS_WORD)), &seen).unwrap();
            assert_eq!(seen.borrow().len(), 1);
        }

        #[test]
        fn an_unset_store_changes_nothing() {
            // This process has no DS_NATIVE_STORE: no store, no device, no registration table walk.
            PROBES.with(|probes| probes.set(0));
            assert!(!super::super::super::store::startup::enabled());
            assert_eq!(resolve_at_seal(header(), Some(ps_header()), Some(1), None, Some(KILL)), Err(Refusal::StoreMiss));
            assert_eq!(resolve_at_seal(header(), None, Some(0), None, None), Err(Refusal::StoreMiss));
            assert_eq!(PROBES.with(Cell::get), 0, "no address probe");
            assert!(plan::lowered(0).is_none());
            assert!(plan::resource_facts(0).is_none());
            assert!(objects(0).is_none());
        }

        #[test]
        fn unarmed_the_seal_returns_before_any_probe() {
            PROBES.with(|probes| probes.set(0));
            assert!(!super::super::super::store::startup::enabled());
            assert_eq!(resolve_at_seal(header(), None, Some(0), None, None), Err(Refusal::StoreMiss));
            assert_eq!(PROBES.with(Cell::get), 0);
        }
    }
}
