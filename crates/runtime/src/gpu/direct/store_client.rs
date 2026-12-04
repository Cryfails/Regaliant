//! First-sight lookup for the packet consumer.

use std::fmt::Write;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::{Acquire, Relaxed, Release}};

use super::super::readers::{PacketHeader, packet_header};
use super::bindings::StageResourceFacts;
use super::capture::{DropReason, Table, mix};
use super::store::PreparedObjects;
use super::store_id::{MrtClasses, RegisteredStage, StoreId, Unformed, alpha_to_mask_reset, native_early_ok};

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
            instance: Some(0), wave: Some(32), inputs: None, colors: None, early: None,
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
}
