//! The bindless table (GPU-data plan, step 6, contracts C2 and C4): one descriptor set every program shares as set 0,
//! holding every sampled image, storage image and sampler the engine has made, each at an index the engine handed out
//! when it made the view or sampler. A command's SGPR data carries the indices of the resources it uses (the bind
//! block, `rdna::translate::bind_info_offset`), so a draw or dispatch writes no descriptor for them.
//!
//! Layout. Binding [`tr::BINDLESS_SAMPLERS`] is an array of samplers. Then one array of sampled images and one array of
//! storage images for each (view dimension, numeric class): a shader variable's declared type is then the type of every
//! descriptor in its array (see the Vulkan rule quoted in `rdna::translate`). Element 0 of every array is the null slot:
//! a null descriptor (robustness2 `nullDescriptor`; its reads return zero), and for the sampler array a plain sampler.
//!
//! Vulkan rules this relies on (Vulkan specification, "Descriptor Indexing" and "Pipeline Layout Compatibility"):
//! * A binding created with `UPDATE_AFTER_BIND` may be updated after the set is bound and while a command buffer that
//!   uses the set is pending; with `UPDATE_UNUSED_WHILE_PENDING` a descriptor the pending work does not access may be
//!   updated. `PARTIALLY_BOUND` lets a shader name an array whose elements are not all written, as long as it accesses
//!   only written ones. The pool needs `UPDATE_AFTER_BIND` and the layout `UPDATE_AFTER_BIND_POOL`.
//! * Samplers are covered by `descriptorBindingSampledImageUpdateAfterBind`: "If descriptorBindingSampledImageUpdateAfterBind
//!   is not enabled, all bindings with descriptor type VK_DESCRIPTOR_TYPE_SAMPLER, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
//!   or VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE must not use VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT".
//! * Set 0 stays bound across program switches only while the sets 0..N and the push constant ranges of the two
//!   pipeline layouts are identically defined: every program's layout is `[this set, its push-descriptor set]` and the
//!   one fixed push range ([`PUSH_RANGE`]).
//!
//! Slot reuse. A slot freed when its surface is replaced is handed out again only after the fence of the last frame that
//! used it (`Slots`): the table is told each frame's number at its start and so which earlier frames are finished.
//!
//! The key table (C4) is the GPU's way to find a slot from the exact raw words of a T# or S#. The CPU keeps the table's
//! shadow and queues the entry writes that its own decode makes (a view or sampler is created, a surface is replaced); they
//! are sent with `vkCmdUpdateBuffer` in the command stream, before the next resolve (`Table::flush_keys`): the device buffer is
//! never written by the host while a frame that reads it is in flight. The GPU never reads a T# field: equal words mean the CPU
//! decode already proved that view. Each entry also has a `layout_ok` dword, kept in the same stream by the recorder's image
//! layout changes (`note_layout`): 0 while the entry's image is out of the layout its slot's descriptor names, so no image is
//! ever read through a descriptor in a layout it is not in (Vulkan: a descriptor's image layout must match the image's layout
//! at the access).

use crate::gpu::native_frame::issue::allwhy::what_if::wifrange::descriptor_branch;
use crate::gpu::native_frame::hostlife::vk_lost;
use crate::gpu::native_frame::issue::allwhy::what_if::wifrange::Watch;
use crate::gpu::vk::ctx;
use ash::vk;
use rdna::seal::{Evaluation, EvaluationPolicy};
use parking_lot::{Mutex, MutexGuard};
use rdna::translate::{self as tr};
use std::collections::{BTreeSet, HashMap};
use std::sync::{Arc, OnceLock};
use std::sync::atomic::{AtomicU64, Ordering::SeqCst};
use super::resource::{Batch, Comparison, DescriptorTables, Operation, SamplerPair, TableChange, TableVersion, VersionId};

/// The engine stops by this name when the device lacks what the table needs.
pub const UNAVAILABLE: &str = "bindless_unavailable";
/// A table array has no free slot.
pub const ARRAY_FULL: &str = "bindless_array_full";
/// The key table has no room for another key.
pub const KEY_TABLE_FULL: &str = "bindless_key_table_full";
/// The view or sampler a slot was asked for is of a kind no array of the table holds.
pub const KIND_UNSUPPORTED: &str = "bindless_kind_unsupported";
/// A resource's view is of another array than the stored translation declared (dimension or numeric class).
pub const BINDING_DIFFERS: &str = "bindless_binding_differs";
pub const WRITE_FAILED: &str = "bindless_write_failed";
/// A texel buffer view's format does not support the texel buffer usage of the binding it is made for (`Table::texel`).
pub const TEXEL_FORMAT_UNSUPPORTED: &str = "bindless_texel_format_unsupported";

const VERSION_UNAVAILABLE: &str = "descriptor_table_version_unavailable";

/// Allocated independently of Vulkan handles, which drivers can recycle.
static NEXT_TABLE: AtomicU64 = AtomicU64::new(1);

struct PublishedEntry {
    version: TableVersion,
    value: Value,
    proof: EntryProof,
    readers: Vec<Batch>,
}

enum EntryProof {
    View(VersionId),
    Samplers(Arc<SamplerPair>),
}

/// One registry of immutable entries. Each key keeps its own last writer so
/// publishing an unrelated key introduces no new dependency for that reader.
/// The resource owner consults `retains` before recycling a slot or backing.
pub(crate) struct VersionedTables {
    id: u64,
    generation: u64,
    current: HashMap<Key, PublishedEntry>,
    retired: HashMap<(u64, Key), PublishedEntry>,
    completions: Vec<Batch>,
    slots: HashMap<Slot, usize>,
    sources: HashMap<VersionId, usize>,
}

/// Immutable key-table bytes selected for one resolver and consumer batch.
/// Construction pins the referenced slots and sources before recording.
pub(crate) struct LookupTable {
    words: Vec<u32>,
    versions: Vec<TableVersion>,
    resolver: Operation,
    consumer: Operation,
    /// A resident lookup (`Table::prepare_resident_lookup`): the device address and entry count of the table's own key buffer, which the
    /// resolver reads in place. `words` is then empty: nothing is projected and nothing is uploaded for the draw.
    resident: Option<(u64, u32)>,
}

impl LookupTable {
    /// The resident key buffer this lookup reads (address, entries), or None for a projection held in `words`.
    pub(crate) fn resident(&self) -> Option<(u64, u32)> {
        self.resident
    }

    pub(super) fn words_for(
        &self, resolver: Operation, consumer: Operation, versions: &[TableVersion],
    ) -> Result<&[u32], &'static str> {
        if (self.resolver, self.consumer) != (resolver, consumer) || self.versions != versions {
            return Err("lookup_table_selection_changed");
        }
        Ok(&self.words)
    }
}

impl VersionedTables {
    pub(crate) fn new() -> Result<Self, &'static str> {
        let id = NEXT_TABLE.fetch_update(SeqCst, SeqCst, |id| id.checked_add(1))
            .map_err(|_| "descriptor_table_identity_exhausted")?;
        Ok(Self {
            id, generation: 0, current: HashMap::new(), retired: HashMap::new(), completions: Vec::new(),
            slots: HashMap::new(), sources: HashMap::new(),
        })
    }

    pub(crate) fn current(&self, key: Key) -> Option<TableVersion> {
        Some(self.current.get(&key)?.version)
    }

    fn exact(&self, key: Key, version: TableVersion) -> Option<&PublishedEntry> {
        self.current.get(&key).filter(|entry| entry.version == version).or_else(|| {
            self.retired.get(&(version.generation, key)).filter(|entry| entry.version == version)
        })
    }

    fn exact_mut(&mut self, key: Key, version: TableVersion) -> Option<&mut PublishedEntry> {
        if let Some(entry) = self.current.get_mut(&key).filter(|entry| entry.version == version) {
            Some(entry)
        } else {
            self.retired.get_mut(&(version.generation, key)).filter(|entry| entry.version == version)
        }
    }

    pub(crate) fn view_source(&self, key: Key, version: TableVersion) -> Option<VersionId> {
        match self.exact(key, version)?.proof {
            EntryProof::View(source) => Some(source),
            EntryProof::Samplers(_) => None,
        }
    }

    pub(crate) fn sampler_pair(&self, key: Key, version: TableVersion) -> Option<&SamplerPair> {
        match &self.exact(key, version)?.proof {
            EntryProof::View(_) => None,
            EntryProof::Samplers(pair) => Some(pair),
        }
    }

    pub(crate) fn retains(&self, slot: Slot, source: Option<VersionId>) -> bool {
        self.slots.contains_key(&slot) || source.is_some_and(|id| self.sources.contains_key(&id))
    }

    /// Pack exactly the version set ordered by I/J into the resolver ABI.
    /// A failed or incomplete selection must never be enqueued. I supplies
    /// every reachable candidate when the actual key will be chosen on GPU.
    pub(crate) fn lookup_words(&self, inputs: &[(Key, TableVersion)]) -> Result<Vec<u32>, &'static str> {
        if inputs.is_empty() {
            return Err("descriptor_table_empty");
        }
        if inputs.len() > KEY_CAP as usize / 2 {
            return Err(KEY_TABLE_FULL);
        }
        let cap = (inputs.len() * 2).next_power_of_two() as u32;
        let mut words = vec![0; cap as usize * KEY_ENTRY_DWORDS];
        let mut index = KeyIndex { mem: &mut words };
        let mut selected = HashMap::new();
        let mut live = 0;
        for &(key, version) in inputs {
            let entry = self.exact(key, version).ok_or(VERSION_UNAVAILABLE)?;
            if let Some(previous) = selected.insert(key, version) {
                if previous != version {
                    return Err("descriptor_table_conflicting_versions");
                }
                continue;
            }
            index.insert(&key, entry.value, &mut live)?;
        }
        Ok(words)
    }

    /// Pack the ordered versions and retain the descriptors for the resolver
    /// and the work that uses its result. They can run on different timelines.
    /// Call before recording, under the same table lock as publication.
    pub(crate) fn prepare_lookup(
        &mut self, inputs: &[(Key, TableVersion)], resolver: Batch, consumer: Batch,
    ) -> Result<Vec<u32>, &'static str> {
        for reader in [resolver, consumer] {
            self.validate_reader(reader)?;
        }
        let words = self.lookup_words(inputs)?;
        for &(key, version) in inputs {
            let partner = self.paired_key(key, version)?;
            self.pin_entries(key, version, partner, resolver);
            if consumer != resolver {
                self.pin_entries(key, version, partner, consumer);
            }
        }
        Ok(words)
    }

    pub(crate) fn prepare_guarded_lookup(
        &mut self, inputs: &[(Key, TableVersion)], resolver: Operation, consumer: Operation,
    ) -> Result<LookupTable, &'static str> {
        // An existing snapshot can refer to a retired entry. New work must
        // acquire the current version, even if somebody else still pins it.
        if inputs.iter().any(|&(key, version)| self.current(key) != Some(version)) {
            return Err(VERSION_UNAVAILABLE);
        }
        let words = self.prepare_lookup(inputs, resolver.batch, consumer.batch)?;
        let versions = inputs.iter().map(|&(_, version)| version).collect();
        Ok(LookupTable { words, versions, resolver, consumer, resident: None })
    }

    /// `prepare_guarded_lookup` for a resolver that reads the table's resident key buffer (`keys`: its device address and entry count)
    /// instead of a projection: the same checks and the same pins of every selected entry for the resolver and the consumer, and no key
    /// words (nothing to build, nothing to upload for this draw). Every key the device could select must be among `inputs` (the caller
    /// proves it: `guarded_draw_tables`), since only those are pinned.
    pub(crate) fn prepare_resident_lookup(
        &mut self, inputs: &[(Key, TableVersion)], resolver: Operation, consumer: Operation, keys: (u64, u32),
    ) -> Result<LookupTable, &'static str> {
        if inputs.is_empty() {
            return Err("descriptor_table_empty");
        }
        if inputs.iter().any(|&(key, version)| self.current(key) != Some(version)) {
            return Err(VERSION_UNAVAILABLE);
        }
        for reader in [resolver.batch, consumer.batch] {
            self.validate_reader(reader)?;
        }
        // Every entry is checked before the first pin, so a refusal leaves nothing pinned for this draw.
        let mut partners = Vec::with_capacity(inputs.len());
        for &(key, version) in inputs {
            partners.push(self.paired_key(key, version)?);
        }
        for (&(key, version), partner) in inputs.iter().zip(partners) {
            self.pin_entries(key, version, partner, resolver.batch);
            if consumer.batch != resolver.batch {
                self.pin_entries(key, version, partner, consumer.batch);
            }
        }
        let versions = inputs.iter().map(|&(_, version)| version).collect();
        Ok(LookupTable { words: Vec::new(), versions, resolver, consumer, resident: Some(keys) })
    }

    fn validate_reader(&self, reader: Batch) -> Result<(), &'static str> {
        if reader.value == 0 || Self::is_complete(&self.completions, reader) {
            return Err("descriptor_table_reader_invalid");
        }
        Ok(())
    }

    fn paired_key(&self, key: Key, version: TableVersion) -> Result<Option<Key>, &'static str> {
        let entry = self.exact(key, version).ok_or(VERSION_UNAVAILABLE)?;
        let EntryProof::Samplers(pair) = &entry.proof else { return Ok(None) };
        let purpose = if key == pair.key { Purpose::CompareSampler } else { Purpose::Sampler };
        let partner = Key { purpose, ..pair.key };
        // Publication and retirement always move both forms together.
        debug_assert!(self.exact(partner, version).is_some());
        Ok(Some(partner))
    }

    fn pin_entries(&mut self, key: Key, version: TableVersion, partner: Option<Key>, until: Batch) {
        if until.timeline == version.owner.batch.timeline && until.value <= version.owner.batch.value {
            return;
        }
        for key in [Some(key), partner].into_iter().flatten() {
            let entry = self.exact_mut(key, version).expect("the checked version is locked");
            note_completion(&mut entry.readers, until);
        }
    }

    fn is_complete(completions: &[Batch], batch: Batch) -> bool {
        completions.iter().any(|done| done.timeline == batch.timeline && done.value >= batch.value)
    }

    fn entry_complete(completions: &[Batch], entry: &PublishedEntry) -> bool {
        Self::is_complete(completions, entry.version.owner.batch)
            && entry.readers.iter().all(|&reader| Self::is_complete(completions, reader))
    }
}

/// Record an immutable projection in a resolver-owned transfer destination.
/// The resolver uses the returned device address and entry count for this lookup.
///
/// # Safety
/// The destination range is available for the entire reader batch, has
/// TRANSFER_DST and SHADER_DEVICE_ADDRESS usage, and does not alias live words.
/// `words` comes from `prepare_lookup` and `cb` is recording outside rendering.
pub(crate) unsafe fn record_lookup(
    device: &ash::Device, cb: vk::CommandBuffer, buffer: vk::Buffer,
    offset: u64, length: u64, words: &[u32],
) -> Result<(u64, u32), &'static str> {
    let bytes = std::mem::size_of_val(words) as u64;
    let count = words.len() / KEY_ENTRY_DWORDS;
    if !words.len().is_multiple_of(KEY_ENTRY_DWORDS) || count < 2 || count > KEY_CAP as usize
        || !count.is_power_of_two() || !offset.is_multiple_of(4)
        || offset.checked_add(bytes).is_none_or(|end| end > length)
    {
        return Err("descriptor_table_upload_range_invalid");
    }
    let base = unsafe { device.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer)) };
    let address = base.checked_add(offset).filter(|_| base != 0).ok_or("desc_gpu_not_addressed")?;
    let data = unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), bytes as usize) };
    for (i, block) in data.chunks(65536).enumerate() {
        unsafe { device.cmd_update_buffer(cb, buffer, offset + i as u64 * 65536, block) };
    }
    let barriers = [vk::BufferMemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
        .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
        .dst_access_mask(vk::AccessFlags2::SHADER_READ)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .buffer(buffer).offset(offset).size(bytes)];
    unsafe { device.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().buffer_memory_barriers(&barriers)) };
    Ok((address, count as u32))
}

impl DescriptorTables for VersionedTables {
    fn publish_changes(&mut self, owner: Operation, changes: &[TableChange]) -> Result<TableVersion, &'static str> {
        if owner.batch.value == 0 || Self::is_complete(&self.completions, owner.batch) {
            return Err("descriptor_table_owner_invalid");
        }
        if changes.is_empty() {
            return Err("descriptor_table_empty");
        }
        let generation = self.generation.checked_add(1).ok_or("descriptor_table_generation_exhausted")?;
        let version = TableVersion { table: self.id, generation, owner };
        let mut replacements = HashMap::new();
        let mut add = |key, entry| {
            if replacements.insert(key, entry).is_some() {
                Err("descriptor_table_duplicate_change")
            } else {
                Ok(())
            }
        };
        for change in changes {
            match *change {
                TableChange::View { key, value, source } => {
                    let kind = view_array_kind(key.purpose).ok_or("descriptor_table_invalid_view")?;
                    if value.index == 0 || value.layout_ok > 1 || source.0 == 0
                        || array_kind(value.binding) != Some(kind)
                        || array_dim_class(value.binding) != Some((value.dim, value.class))
                    {
                        return Err("descriptor_table_invalid_view");
                    }
                    add(key, Some((value, EntryProof::View(source))))?;
                }
                TableChange::Samplers(pair) => {
                    let [ordinary, comparison] = pair.keys()?;
                    let compare = match pair.comparison {
                        Comparison::Native(value) | Comparison::Prepared { sampler: value, .. } => value,
                    };
                    if [pair.ordinary, compare].iter().any(|value| {
                        value.binding != tr::BINDLESS_SAMPLERS || value.layout_ok != 1
                            || value.dim != 0 || value.class != 0
                    }) {
                        return Err("sampler_pair_invalid");
                    }
                    let pair = Arc::new(pair);
                    add(ordinary, Some((pair.ordinary, EntryProof::Samplers(Arc::clone(&pair)))))?;
                    add(comparison, Some((compare, EntryProof::Samplers(pair))))?;
                }
                TableChange::RemoveView(key) => {
                    if matches!(key.purpose, Purpose::Sampler | Purpose::CompareSampler) {
                        return Err("descriptor_table_invalid_view");
                    }
                    add(key, None)?;
                }
                TableChange::RemoveSamplers { ordinary, comparison } => {
                    if ordinary.purpose != Purpose::Sampler || comparison != (Key { purpose: Purpose::CompareSampler, ..ordinary }) {
                        return Err("sampler_pair_invalid");
                    }
                    add(ordinary, None)?;
                    add(comparison, None)?;
                }
            }
        }
        for (key, replacement) in replacements {
            if let Some(old) = self.current.remove(&key) {
                if !Self::entry_complete(&self.completions, &old) {
                    self.retired.insert((old.version.generation, key), old);
                } else {
                    release_entry(&mut self.slots, &mut self.sources, &old);
                }
            }
            if let Some((value, proof)) = replacement {
                *self.slots.entry(Slot { binding: value.binding, index: value.index }).or_default() += 1;
                if let EntryProof::View(source) = proof { *self.sources.entry(source).or_default() += 1; }
                self.current.insert(key, PublishedEntry { version, value, proof, readers: Vec::new() });
            }
        }
        self.generation = generation;
        Ok(version)
    }

    fn pin(&mut self, key: Key, version: TableVersion, until: Batch) -> Result<(), &'static str> {
        self.validate_reader(until)?;
        let partner = self.paired_key(key, version)?;
        self.pin_entries(key, version, partner, until);
        Ok(())
    }

    fn completed(&mut self, signal: Batch) -> Result<(), &'static str> {
        if signal.value == 0 {
            return Err("descriptor_table_completion_invalid");
        }
        if !note_completion(&mut self.completions, signal) { return Ok(()); }
        self.retired.retain(|_, entry| {
            if Self::entry_complete(&self.completions, entry) {
                release_entry(&mut self.slots, &mut self.sources, entry);
                false
            } else {
                true
            }
        });
        Ok(())
    }
}

fn release_entry(slots: &mut HashMap<Slot, usize>, sources: &mut HashMap<VersionId, usize>, entry: &PublishedEntry) {
    fn release<K: Eq + std::hash::Hash>(counts: &mut HashMap<K, usize>, key: K) {
        let std::collections::hash_map::Entry::Occupied(mut occupied) = counts.entry(key) else {
            unreachable!("published descriptor reference was not retained")
        };
        if *occupied.get() == 1 { occupied.remove(); } else { *occupied.get_mut() -= 1; }
    }
    release(slots, Slot { binding: entry.value.binding, index: entry.value.index });
    if let EntryProof::View(source) = entry.proof { release(sources, source); }
}

fn note_completion(batches: &mut Vec<Batch>, signal: Batch) -> bool {
    if let Some(previous) = batches.iter_mut().find(|b| b.timeline == signal.timeline) {
        if previous.value >= signal.value { return false; }
        previous.value = signal.value;
    } else {
        batches.push(signal);
    }
    true
}

/// The fixed push constant range every program's layout has, vertex, fragment and compute stages alike:
/// `{sgpr base of the vertex or compute stage u32, of the pixel stage u32, seq u32, queue u32, ring address u64, device address of
/// the vertex or compute stage's SGPR data u64, of the pixel stage's u64, device address of the command's gate block u64}` (C2). The first two dwords are the `Spec::sgpr_pc`
/// offsets the translator reads (`tr::sgpr_pc_offset`); the next three (seq, queue, ring address) are for the GPU refusal ring (`ring.rs`: an entry names its command by queue and seq); the last two
/// are where a stage reads its SGPR data (`tr::push_sgpr_addr_offset`): the fixed layout has no descriptor for it. The gate block's address
/// (`rdna::translate::ring::PUSH_GATE`, 0 when the command has none) is where a stage's refusal sites find the gate of their command
/// (`ring::Gates`). 48 bytes is inside the 128 every Vulkan device guarantees (`maxPushConstantsSize`).
pub const PUSH_BYTES: u32 = 48;
pub const PUSH_RANGE: [vk::PushConstantRange; 1] = [vk::PushConstantRange {
    stage_flags: vk::ShaderStageFlags::from_raw(
        vk::ShaderStageFlags::VERTEX.as_raw() | vk::ShaderStageFlags::FRAGMENT.as_raw() | vk::ShaderStageFlags::COMPUTE.as_raw(),
    ),
    offset: 0,
    size: PUSH_BYTES,
}];

/// The stages the bindless set is visible to.
const STAGES: vk::ShaderStageFlags = vk::ShaderStageFlags::from_raw(
    vk::ShaderStageFlags::VERTEX.as_raw() | vk::ShaderStageFlags::FRAGMENT.as_raw() | vk::ShaderStageFlags::COMPUTE.as_raw(),
);

/// Tessellation stages are legal in the fixed interface only where they are enabled.
pub(in crate::gpu) fn tessellation_enabled() -> bool {
    crate::gpu::vk::try_ctx().and_then(|ctx| ctx.direct.as_ref()).is_some_and(|direct| direct.capabilities.tessellation)
}

const TESS_STAGES: vk::ShaderStageFlags = vk::ShaderStageFlags::from_raw(
    vk::ShaderStageFlags::TESSELLATION_CONTROL.as_raw() | vk::ShaderStageFlags::TESSELLATION_EVALUATION.as_raw(),
);

/// The descriptor and push-constant visibility must describe the same enabled stages.
fn stages() -> vk::ShaderStageFlags {
    push_range()[0].stage_flags
}

const fn range_for(stages: vk::ShaderStageFlags) -> [vk::PushConstantRange; 1] {
    [vk::PushConstantRange {
        stage_flags: vk::ShaderStageFlags::from_raw(STAGES.as_raw() | stages.as_raw()),
        offset: 0,
        size: PUSH_BYTES,
    }]
}

static PUSH_RANGE_BASE: [vk::PushConstantRange; 1] = PUSH_RANGE;
static PUSH_RANGE_MESH: [vk::PushConstantRange; 1] = range_for(vk::ShaderStageFlags::MESH_EXT);
static PUSH_RANGE_TESS: [vk::PushConstantRange; 1] = range_for(TESS_STAGES);
static PUSH_RANGE_MESH_TESS: [vk::PushConstantRange; 1] =
    range_for(vk::ShaderStageFlags::from_raw(vk::ShaderStageFlags::MESH_EXT.as_raw() | TESS_STAGES.as_raw()));

/// The same fixed interface is used to create layouts and shader objects and to push their constants.
pub fn push_range() -> &'static [vk::PushConstantRange; 1] {
    match (crate::gpu::offer_mesh::is_enabled(), tessellation_enabled()) {
        (false, false) => &PUSH_RANGE_BASE,
        (true, false) => &PUSH_RANGE_MESH,
        (false, true) => &PUSH_RANGE_TESS,
        (true, true) => &PUSH_RANGE_MESH_TESS,
    }
}

/// What kind of descriptor a binding of the table holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArrayKind {
    Sampler,
    Sampled,
    Storage,
}

pub fn array_kind(binding: u32) -> Option<ArrayKind> {
    Some(match tr::bindless_binding_shape(binding)?.1 {
        0 => ArrayKind::Sampler,
        1 => ArrayKind::Sampled,
        _ => ArrayKind::Storage,
    })
}

/// Whether an array of the table holds texel buffer views (`rdna::translate::BINDLESS_DIM_TEXEL`), not images.
pub fn is_texel_array(binding: u32) -> bool {
    array_dim_class(binding).is_some_and(|(dim, _)| dim == tr::BINDLESS_DIM_TEXEL)
}

/// The (view dimension index, numeric class index) an image array holds.
pub fn array_dim_class(binding: u32) -> Option<(u32, u32)> {
    let images = tr::BINDLESS_DIMS * 3;
    let i = match binding {
        b if (1..=images).contains(&b) => b - 1,
        b if (images + 1..=2 * images).contains(&b) => b - 1 - images,
        _ => return None,
    };
    Some((i / 3, i % 3))
}

/// The binding a sampled or storage view belongs to: its view type's dimension and the numeric class of its format.
/// None for a view type or format no array holds (a 1D view, a 3D one, a depth or stencil format sampled as integers).
pub fn binding_of_view(view_type: vk::ImageViewType, format: vk::Format, storage: bool) -> Option<u32> {
    let dim = match view_type {
        vk::ImageViewType::TYPE_2D => 0,
        vk::ImageViewType::TYPE_2D_ARRAY => 1,
        vk::ImageViewType::TYPE_3D => 2,
        vk::ImageViewType::CUBE => 3,
        vk::ImageViewType::CUBE_ARRAY => 4,
        _ => return None,
    };
    let name = format!("{format:?}");
    let class = if name.contains("SINT") {
        rdna::translate::NumClass::Sint
    } else if name.contains("UINT") {
        rdna::translate::NumClass::Uint
    } else {
        rdna::translate::NumClass::Float
    };
    Some(if storage { tr::bindless_storage_binding(dim, class) } else { tr::bindless_sampled_binding(dim, class) })
}

// ---------------------------------------------------------------------------------------------
// Slots: the allocator of one array
// ---------------------------------------------------------------------------------------------

/// The free list of one array. Slot 0 is the null slot and is never handed out. A released slot waits until the fence
/// of the last frame that used it has passed.
#[derive(Debug)]
pub struct Slots {
    size: u32,
    next: u32,
    free: Vec<u32>,
    /// The last frame each slot handed out was used in (index by slot).
    last_use: Vec<u64>,
    /// Released slots and the last frame that used them.
    pending: Vec<(u32, u64)>,
    /// The most slots in use at one time, and the requests that found no free slot (the array was full): the numbers that say
    /// which array a boot filled and how far (`Table::note`). Two integer updates per allocation.
    peak: u32,
    full: u64,
}

impl Slots {
    pub fn new(size: u32) -> Slots {
        Slots { size, next: 1, free: Vec::new(), last_use: vec![0], pending: Vec::new(), peak: 0, full: 0 }
    }

    /// A slot not in use, first a reused one. `frame`: the frame being recorded, the slot's first use.
    pub fn alloc(&mut self, frame: u64) -> Option<u32> {
        let slot = match self.free.pop() {
            Some(s) => s,
            None if self.next < self.size => {
                self.next += 1;
                self.last_use.push(0);
                self.next - 1
            }
            None => {
                self.full += 1;
                return None;
            }
        };
        self.last_use[slot as usize] = frame;
        self.peak = self.peak.max(self.live());
        Some(slot)
    }

    /// Pending releases remain unavailable until the frame fence is complete.
    fn remaining(&self) -> u32 {
        self.size.saturating_sub(self.next) + self.free.len() as u32
    }

    /// (size, in use now, the most in use at once, requests refused for want of a slot).
    pub fn stats(&self) -> (u32, u32, u32, u64) {
        (self.size, self.live(), self.peak, self.full)
    }

    /// The last frame slot `slot` was used in (0: never).
    pub fn last_used(&self, slot: u32) -> u64 {
        self.last_use.get(slot as usize).copied().unwrap_or(0)
    }

    /// Slot `slot` is used by a command of `frame`.
    pub fn used(&mut self, slot: u32, frame: u64) {
        if let Some(l) = self.last_use.get_mut(slot as usize) {
            *l = (*l).max(frame);
        }
    }

    /// Slot `slot` is no longer wanted: it is handed out again once the last frame that used it is finished.
    pub fn release(&mut self, slot: u32) {
        if slot != 0 && (slot as usize) < self.last_use.len() && !self.pending.iter().any(|p| p.0 == slot) && !self.free.contains(&slot) {
            self.pending.push((slot, self.last_use[slot as usize]));
        }
    }

    /// Every frame up to `frame` is finished (its fence passed).
    pub fn complete(&mut self, frame: u64) {
        let free = &mut self.free;
        self.pending.retain(|&(slot, last)| {
            if last <= frame {
                free.push(slot);
                false
            } else {
                true
            }
        });
    }

    pub fn live(&self) -> u32 {
        self.next - 1 - self.free.len() as u32 - self.pending.len() as u32
    }
}

// ---------------------------------------------------------------------------------------------
// The key table (C4)
// ---------------------------------------------------------------------------------------------

/// Dwords per key table entry.
pub const KEY_ENTRY_DWORDS: usize = 16;
/// Entries of the key table. Half of them at most are live.
pub const KEY_CAP: u32 = 1 << 16;
const TAG: usize = 8;
const INDEX: usize = 9;
const BINDING: usize = 12;
const LAYOUT_OK: usize = 13;
const TAG_LIVE: u32 = 1 << 31;
const TAG_DEAD: u32 = 1 << 30;

/// What a key names. The purpose is part of the key: one view may sit in two slots (a layout each).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Purpose {
    Sampled = 1,
    Storage = 2,
    DepthRead = 3,
    Sampler = 4,
    CompareSampler = 5,
    /// A sampled view in `SHADER_READ_ONLY_OPTIMAL` (a dispatch's read of an image no binding of it writes); `Sampled` is in `GENERAL`.
    SampledReadOnly = 6,
    /// The same views read as the one-layer 2D array of a 2D T# (`stagedecode::dim_agrees`) in a draw that also binds the T# as a plain 2D
    /// image: the key of the plain view is the same words and the plain purpose, so the array view has its own purposes ([`Purpose::array_of`]).
    SampledArray = 7,
    StorageArray = 8,
    DepthReadArray = 9,
    SampledReadOnlyArray = 10,
    /// The sRGB view of a T# a force-degamma S# samples (`ImageUses::srgb_view`): another view of the same image, so a key of its own
    /// ([`Purpose::srgb_of`]); one purpose for each sampled purpose above. The GPU resolver asks the plain purposes only.
    SampledSrgb = 11,
    SampledReadOnlySrgb = 12,
    SampledArraySrgb = 13,
    SampledReadOnlyArraySrgb = 14,
    /// The UNORM view of an sRGB T# a skip-degamma S# samples (`ImageUses::unorm_view`): another view of the same image, so a key of its own
    /// ([`Purpose::unorm_of`]). The GPU resolver asks the plain purposes only.
    SampledUnorm = 15,
    SampledReadOnlyUnorm = 16,
    SampledArrayUnorm = 17,
    SampledReadOnlyArrayUnorm = 18,
    /// A sampled view in `ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT`: the layout a view of the image of an attachment with the feedback loop enabled is read in on a
    /// device without `unifiedImageLayouts` (`Capabilities::feedback_loop_optimal`); a purpose of its own, as every layout has one, with its array and
    /// sRGB forms ([`Purpose::array_of`], [`Purpose::srgb_of`]).
    SampledLoop = 19,
    SampledLoopArray = 20,
    SampledLoopSrgb = 21,
    SampledLoopArraySrgb = 22,
    /// The third view of one T# a draw reads in three forms (`Purpose::third_of`): the plain purposes are the first view's, the array purposes
    /// ([`Purpose::array_of`]) the second's, and these the third's, so each view of the one T# has a key of its own. One purpose for each purpose
    /// of the first two families that has a form of its own, with the sRGB and UNORM forms of the sampled ones. The GPU resolver asks the plain purposes only.
    SampledThird = 23,
    StorageThird = 24,
    DepthReadThird = 25,
    SampledReadOnlyThird = 26,
    SampledLoopThird = 27,
    SampledThirdSrgb = 28,
    SampledReadOnlyThirdSrgb = 29,
    SampledLoopThirdSrgb = 30,
    SampledThirdUnorm = 31,
    SampledReadOnlyThirdUnorm = 32,
}

/// The image array a view of this purpose is in: the storage array for the storage purposes (every form of them), the sampled array for every other
/// view purpose, none for a sampler's.
fn view_array_kind(purpose: Purpose) -> Option<ArrayKind> {
    match purpose {
        Purpose::Storage | Purpose::StorageArray | Purpose::StorageThird => Some(ArrayKind::Storage),
        Purpose::Sampler | Purpose::CompareSampler => None,
        _ => Some(ArrayKind::Sampled),
    }
}

/// The views of one T# the bindless keys name in one draw at most: the plain purposes, the array purposes (`Purpose::array_of`) and the third
/// family (`Purpose::third_of`). A T# read in more forms than the table holds is refused by the caller (`image_view_forms_differ`).
pub const FORM_PURPOSES: usize = 3;

/// How many forms of one T# the table's arrays can hold at once, from the element counts of its arrays (`layout_sizes`: the device's own
/// update-after-bind limits size them, never below the fixed counts, `table_sizes`): each form of the T# is a slot of its own in an image array (slot 0 is
/// the null slot), and a key of its own in the key table (`KEY_CAP`, half at most live). At most `FORM_PURPOSES`. Pure over the counts, so a made-up
/// device decides alike; the fixed counts (4096 or more per image array) always hold all three.
pub fn form_purposes(sizes: &[u32]) -> usize {
    let usable = |binding: usize| match tr::bindless_binding_shape(binding as u32) {
        Some((_, 1 | 2)) => Some(sizes.get(binding).copied().unwrap_or(0).saturating_sub(1) as usize),
        _ => None,
    };
    (0..tr::BINDLESS_BINDINGS as usize).filter_map(usable).chain(std::iter::once((KEY_CAP / 2) as usize)).min().unwrap_or(0).min(FORM_PURPOSES)
}

/// `form_purposes` of this device's table (`layout_sizes`, read once).
pub fn layout_form_purposes() -> usize {
    form_purposes(&layout_sizes())
}

impl Purpose {
    /// The purpose of the one-layer 2D-array view of a 2D T# read in the form a draw also reads as a plain 2D image: a view of its own, so
    /// a key of its own. The GPU resolver asks for the plain purposes only (`resolve::IMAGE_PURPOSES`), so it never takes the array view.
    pub fn array_of(self) -> Purpose {
        match self {
            Purpose::Sampled => Purpose::SampledArray,
            Purpose::Storage => Purpose::StorageArray,
            Purpose::DepthRead => Purpose::DepthReadArray,
            Purpose::SampledReadOnly => Purpose::SampledReadOnlyArray,
            Purpose::SampledLoop => Purpose::SampledLoopArray,
            other => other,
        }
    }
}

impl Purpose {
    /// The purpose of the third view of one T# a draw reads in three forms: a view of its own, so a key of its own (the first view has the plain
    /// purpose and the second `array_of`). The GPU resolver asks for the plain purposes only (`resolve::IMAGE_PURPOSES`), so it never takes it.
    pub fn third_of(self) -> Purpose {
        match self {
            Purpose::Sampled => Purpose::SampledThird,
            Purpose::Storage => Purpose::StorageThird,
            Purpose::DepthRead => Purpose::DepthReadThird,
            Purpose::SampledReadOnly => Purpose::SampledReadOnlyThird,
            Purpose::SampledLoop => Purpose::SampledLoopThird,
            other => other,
        }
    }

    /// The purpose of the view in place `place` among the views of one T# in a draw (`issue::seam::second_view`: the place is how many other forms of
    /// the T# come before it): the plain purpose for the first, `array_of` for the second, `third_of` for the third. None past the third, and for a purpose
    /// that has no form of its own (a sampler), where the plain purpose would take another view's key.
    pub fn form_of(self, place: usize) -> Option<Purpose> {
        let purpose = match place {
            0 => return Some(self),
            1 => self.array_of(),
            2 => self.third_of(),
            _ => return None,
        };
        (purpose != self).then_some(purpose)
    }
}

impl Purpose {
    /// The purpose of the UNORM view of the sRGB T# in the same form and layout (`ImageUses::unorm_view`). Every other purpose has no UNORM form.
    pub fn unorm_of(self) -> Purpose {
        match self {
            Purpose::Sampled => Purpose::SampledUnorm,
            Purpose::SampledReadOnly => Purpose::SampledReadOnlyUnorm,
            Purpose::SampledArray => Purpose::SampledArrayUnorm,
            Purpose::SampledReadOnlyArray => Purpose::SampledReadOnlyArrayUnorm,
            Purpose::SampledThird => Purpose::SampledThirdUnorm,
            Purpose::SampledReadOnlyThird => Purpose::SampledReadOnlyThirdUnorm,
            other => other,
        }
    }

    /// The purpose of the sRGB view of the T# in the same form and layout (`ImageUses::srgb_view`): a view of its own, so a key of its own
    /// (the plain and the sRGB view of one image are two slots; one key must name one). Every other purpose has no sRGB form.
    pub fn srgb_of(self) -> Purpose {
        match self {
            Purpose::Sampled => Purpose::SampledSrgb,
            Purpose::SampledReadOnly => Purpose::SampledReadOnlySrgb,
            Purpose::SampledArray => Purpose::SampledArraySrgb,
            Purpose::SampledReadOnlyArray => Purpose::SampledReadOnlyArraySrgb,
            Purpose::SampledLoop => Purpose::SampledLoopSrgb,
            Purpose::SampledLoopArray => Purpose::SampledLoopArraySrgb,
            Purpose::SampledThird => Purpose::SampledThirdSrgb,
            Purpose::SampledReadOnlyThird => Purpose::SampledReadOnlyThirdSrgb,
            Purpose::SampledLoopThird => Purpose::SampledLoopThirdSrgb,
            other => other,
        }
    }
}

/// The key word (word 4 of a sampler key) that names a border colour mapping: bit 16 set, the T# DST_SEL in the low 12 bits, the sRGB flag in
/// bit 17. A job of the descriptor resolver carries it for a sampler the device reads (`JOB_FLAG_BORDER_MAP`), which looks the S# up under
/// it when its border colour is opaque black.
pub fn border_word((dst, srgb): (u16, bool)) -> u32 {
    0x1_0000 | u32::from(dst) | (u32::from(srgb) << 17)
}

/// The id (from 1) of a border colour table colour and its format, interned for the process: the key word that names the colour a sampler object carries
/// (`Key::ssharp_full`). The same colour and format are the same id. Cost: one lock and one map lookup per sampler use of a type 3 S#.
pub(in crate::gpu) fn table_colour_id(c: crate::gpu::native_pass::rres_sampler::TableColour) -> u32 {
    static IDS: std::sync::Mutex<Vec<crate::gpu::native_pass::rres_sampler::TableColour>> = std::sync::Mutex::new(Vec::new());
    let mut ids = IDS.lock().unwrap();
    match ids.iter().position(|x| *x == c) {
        Some(i) => i as u32 + 1,
        None => {
            ids.push(c);
            ids.len() as u32
        }
    }
}

/// An entry's key: the T# (8 dwords) or the S# (4 dwords, then zeros) and the purpose.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Key {
    pub words: [u32; 8],
    pub purpose: Purpose,
}

impl Key {
    pub fn tsharp(t: &[u32; 8], purpose: Purpose) -> Key {
        Key { words: *t, purpose }
    }

    /// A sampler's key: the S# words, the compare flag and the border colour mapping its object carries (the T# DST_SEL and the sRGB flag,
    /// `SampleUses::border_dst_sel`): the same S# under two mappings is two sampler objects.
    pub fn ssharp(s: &[u32; 4], compare: bool, border: Option<(u16, bool)>) -> Key {
        Self::ssharp_perf(s, compare, border, None)
    }

    /// `ssharp` with the T# perf_mod the sampler's secondary LOD bias is scaled by (`SampleUses::perf_mod`; None when the S# has no such
    /// bias): the same S# under two perf_mods is two sampler objects. Word 5 holds `perf_mod + 1` (0 for none, so every key without one
    /// is what it was).
    pub fn ssharp_perf(s: &[u32; 4], compare: bool, border: Option<(u16, bool)>, perf_mod: Option<u8>) -> Key {
        Self::ssharp_full(s, compare, border, perf_mod, crate::gpu::native_pass::rres_sampler::BorderTable::Unproven, 0)
    }

    /// `ssharp_perf` with the border colour table proof of the S# (`SampleUses::border_table`): the same S# words under two table colours are two
    /// sampler objects. Word 6 holds 1 + an interned id of the colour (`table_colour_id`), 0 for every S# without one, so every other key is what it was; word 7 holds the
    /// `lod_floor` of the T# MIN_LOD clamp the sampler object carries.
    pub(in crate::gpu) fn ssharp_full(s: &[u32; 4], compare: bool, border: Option<(u16, bool)>, perf_mod: Option<u8>, table: crate::gpu::native_pass::rres_sampler::BorderTable, lod_floor: u16) -> Key {
        let mut words = [0; 8];
        words[..4].copy_from_slice(s);
        if let Some(m) = border {
            words[4] = border_word(m);
        }
        if let Some(k) = perf_mod {
            words[5] = u32::from(k) + 1;
        }
        if let crate::gpu::native_pass::rres_sampler::BorderTable::Colour(c) = table {
            words[6] = table_colour_id(c);
        }
        // Word 7 holds the floor of the sampler's T# MIN_LOD clamp (`SampleUses::lod_floor`; 0 for none, so every key without one is what it was).
        words[7] = u32::from(lod_floor);
        Key { words, purpose: if compare { Purpose::CompareSampler } else { Purpose::Sampler } }
    }

    fn hash(&self) -> u32 {
        let mut h = 0x811C_9DC5u32;
        for w in self.words.iter().copied().chain(std::iter::once(self.purpose as u32)) {
            for b in w.to_le_bytes() {
                h = (h ^ u32::from(b)).wrapping_mul(0x0100_0193);
            }
        }
        h
    }
}

/// What a key resolves to: `{bindless index, dim, class}` plus the binding the index is in (derived from the three, kept so
/// a reader needs no table), and whether the entry's image is in its descriptor's layout now (`layout_ok`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Value {
    pub index: u32,
    pub dim: u32,
    pub class: u32,
    pub binding: u32,
    pub layout_ok: u32,
}

/// The hash table over a block of dwords (the table's shadow, or a vector in tests). An entry is 16 dwords:
/// `[0..8)` the key words, `[8]` tag (live bit, or dead bit) | purpose, `[9]` index, `[10]` dim, `[11]` class,
/// `[12]` binding, `[13]` layout_ok, `[14]` independent sampled pair proof, `[15]` reserved. The tag is written last, so a reader never takes a half-written entry for a live one.
pub struct KeyIndex<'a> {
    pub mem: &'a mut [u32],
}

impl KeyIndex<'_> {
    fn entry(&self, pos: u32) -> &[u32] {
        let o = pos as usize * KEY_ENTRY_DWORDS;
        &self.mem[o..o + KEY_ENTRY_DWORDS]
    }

    fn matches(e: &[u32], key: &Key) -> bool {
        e[TAG] == TAG_LIVE | key.purpose as u32 && e[..8] == key.words
    }

    /// Where `key` is stored, if it is.
    pub fn find(&self, key: &Key) -> Option<u32> {
        let cap = (self.mem.len() / KEY_ENTRY_DWORDS) as u32;
        let mut pos = key.hash() & (cap - 1);
        for _ in 0..cap {
            let e = self.entry(pos);
            if Self::matches(e, key) {
                return Some(pos);
            }
            if e[TAG] == 0 {
                return None;
            }
            pos = (pos + 1) & (cap - 1);
        }
        None
    }

    /// A descriptor key can be rebound while the old view is still alive. Match both parts of the slot
    /// so that layout changes and retirement of the old view cannot edit the new owner's entry.
    fn is_slot_at(&self, pos: u32, slot: Slot) -> bool {
        let e = self.entry(pos);
        e[INDEX] == slot.index && e[BINDING] == slot.binding
    }

    /// Stores `key` with `value` (replacing its value when it is there). Err when half the entries are live.
    pub fn insert(&mut self, key: &Key, value: Value, live: &mut u32) -> Result<u32, &'static str> {
        let cap = (self.mem.len() / KEY_ENTRY_DWORDS) as u32;
        let mut pos = key.hash() & (cap - 1);
        let mut dead = None;
        let mut target = None;
        for _ in 0..cap {
            let e = self.entry(pos);
            if Self::matches(e, key) {
                target = Some(pos);
                break;
            }
            if e[TAG] == TAG_DEAD && dead.is_none() {
                dead = Some(pos);
            }
            if e[TAG] == 0 {
                break;
            }
            pos = (pos + 1) & (cap - 1);
        }
        let at = match (target, dead) {
            (Some(p), _) => p,
            (None, d) => {
                if *live >= cap / 2 {
                    return Err(KEY_TABLE_FULL);
                }
                *live += 1;
                d.unwrap_or(pos)
            }
        };
        let o = at as usize * KEY_ENTRY_DWORDS;
        let e = &mut self.mem[o..o + KEY_ENTRY_DWORDS];
        e[TAG] = 0;
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
        e[..8].copy_from_slice(&key.words);
        let pair = u32::from(super::compute::runtime_pair_key(key, value.binding));
        e[9..16].copy_from_slice(&[value.index, value.dim, value.class, value.binding, value.layout_ok, pair, 0]);
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
        e[TAG] = TAG_LIVE | key.purpose as u32;
        Ok(at)
    }

    /// Takes `key` out (its entry stays as a dead one, so the probe chains through it keep working).
    pub fn remove(&mut self, key: &Key, live: &mut u32) -> bool {
        self.remove_pos(key, live).is_some()
    }

    /// As [`KeyIndex::remove`], with the entry's place.
    pub fn remove_pos(&mut self, key: &Key, live: &mut u32) -> Option<u32> {
        let pos = self.find(key)?;
        self.remove_at(pos);
        *live -= 1;
        Some(pos)
    }

    fn remove_at(&mut self, pos: u32) {
        self.mem[pos as usize * KEY_ENTRY_DWORDS + TAG] = TAG_DEAD;
    }

    pub fn get(&self, key: &Key) -> Option<Value> {
        let e = self.entry(self.find(key)?);
        Some(Value { index: e[INDEX], dim: e[10], class: e[11], binding: e[BINDING], layout_ok: e[LAYOUT_OK] })
    }
}

// ---------------------------------------------------------------------------------------------
// The table
// ---------------------------------------------------------------------------------------------

/// What a view is, for the layout the recorder tracks and the replay's strict check of a GPU-resolved read: the image it is
/// of, the surface's guest base, and the levels and layers (first, count) it covers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ViewInfo {
    pub image: vk::Image,
    pub base: u64,
    pub levels: (u32, u32),
    pub layers: (u32, u32),
    /// The view's aspects (raw `VkImageAspectFlags`): a depth or stencil view names one plane.
    pub aspect: u32,
    /// The image is a volume (`TYPE_3D`): one array layer, so its slices are no subresources and a view's `layers` (a 2D-array view of a
    /// slice range) say nothing about which subresource it touches (Vulkan, `VkImageSubresourceRange`: a 3D image has one array layer).
    pub volume: bool,
}

/// The concrete view and both layouts of a descriptor slot at publication.
#[derive(Clone, Copy)]
pub(super) struct PublishedView {
    pub view: vk::ImageView,
    pub image: vk::Image,
    pub declared: vk::ImageLayout,
    pub actual: vk::ImageLayout,
    pub layout_ok: bool,
}

/// Whether a descriptor that names `slot` is valid for an image now in `image`, for a view of `aspect`. Vulkan, "Image Layouts":
/// "Descriptors referring just to the depth aspect of a depth/stencil image only need to match in the image layout of the depth
/// aspect, thus VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL and VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL are
/// considered to match" (the stencil aspect: DEPTH_STENCIL_READ_ONLY_OPTIMAL and DEPTH_ATTACHMENT_STENCIL_READ_ONLY_OPTIMAL).
fn layouts_match(slot: vk::ImageLayout, image: vk::ImageLayout, aspect: u32) -> bool {
    use vk::ImageLayout as L;
    slot == image
        || (slot == L::DEPTH_STENCIL_READ_ONLY_OPTIMAL
            && ((aspect == vk::ImageAspectFlags::DEPTH.as_raw() && image == L::DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL)
                || (aspect == vk::ImageAspectFlags::STENCIL.as_raw() && image == L::DEPTH_ATTACHMENT_STENCIL_READ_ONLY_OPTIMAL)))
}

/// Every noted view, with the serial it was noted under (a handle Vulkan reuses for a new view is noted under a new serial).
static VIEWS: OnceLock<Mutex<HashMap<vk::ImageView, (ViewInfo, u64)>>> = OnceLock::new();
static LAYOUTS: OnceLock<Mutex<HashMap<vk::Image, vk::ImageLayout>>> = OnceLock::new();
/// The last serial a view was noted under.
static VIEW_SERIAL: AtomicU64 = AtomicU64::new(0);
/// Bumped under the views lock whenever a noted view stops being the one its handle names: forgotten before `vkDestroyImageView`,
/// or its handle noted again for a new view. A reader that took the count before a record trusts the record while the count is unchanged.
static VIEWS_WITHDRAWN: AtomicU64 = AtomicU64::new(0);

/// The image store made a view (every view, whether or not the table exists yet).
pub fn note_view(view: vk::ImageView, info: ViewInfo) {
    let mut views = VIEWS.get_or_init(Default::default).lock();
    let serial = VIEW_SERIAL.fetch_add(1, SeqCst) + 1;
    if views.insert(view, (info, serial)).is_some() {
        VIEWS_WITHDRAWN.fetch_add(1, SeqCst);
    }
}

pub(crate) fn view_info(view: vk::ImageView) -> Option<ViewInfo> {
    view_record(view).map(|(info, _)| info)
}

/// The view's record while the store holds it, and the serial it was noted under (None: destroyed, or not made by the store).
pub(crate) fn view_record(view: vk::ImageView) -> Option<(ViewInfo, u64)> {
    VIEWS.get_or_init(Default::default).lock().get(&view).copied()
}

/// How many noted views were withdrawn (forgotten, or their handle noted again) so far.
pub(crate) fn views_withdrawn() -> u64 {
    VIEWS_WITHDRAWN.load(SeqCst)
}

/// The recorder put `image` in `layout` (every layout change of every image, in the order recorded).
pub fn note_layout(image: vk::Image, layout: vk::ImageLayout) {
    LAYOUTS.get_or_init(Default::default).lock().insert(image, layout);
    if let Some(mut t) = existing() {
        t.layout_event(image, layout);
    }
}

fn forget_view(view: vk::ImageView) {
    if let Some(views) = VIEWS.get() {
        let mut views = views.lock();
        if views.remove(&view).is_some() {
            VIEWS_WITHDRAWN.fetch_add(1, SeqCst);
        }
    }
}

/// Remove this view from the bindless table before Vulkan can reuse its handle.
///
/// Safety (VUID-vkDestroyImageView-imageView-01026): "All submitted commands that refer to
/// `imageView` must have completed execution". The caller also synchronizes host access to the view.
pub(in crate::gpu::native_frame) unsafe fn destroy_view(device: &ash::Device, view: vk::ImageView) {
    if let Some(mut table) = existing() {
        table.release_view(view);
    }
    forget_view(view);
    unsafe { device.destroy_image_view(view, None) };
}

/// Remove the image's remaining registrations and layout before Vulkan can reuse its handle.
///
/// Safety (VUID-vkDestroyImage-image-01000): "All submitted commands that refer to `image`, either
/// directly or via a `VkImageView`, must have completed execution". The caller also synchronizes
/// host access and owns the image and the lifetime of its views.
pub(in crate::gpu::native_frame) unsafe fn destroy_owned_image(device: &ash::Device, image: vk::Image) {
    if let Some(mut table) = existing() {
        table.release_image(image);
    }
    if let Some(layouts) = LAYOUTS.get() {
        layouts.lock().remove(&image);
    }
    unsafe { device.destroy_image(image, None) };
}

/// The images among `images` that have a slot in the table (a descriptor a shader wrote can name them).
pub fn reachable_among(images: impl Iterator<Item = vk::Image>) -> Vec<vk::Image> {
    match existing() {
        Some(t) => images.filter(|i| t.by_image.get(i).is_some_and(|v| !v.is_empty())).collect(),
        None => Vec::new(),
    }
}

/// Whether any of `images` has a slot in the table.
pub fn any_reachable(images: impl Iterator<Item = vk::Image>) -> bool {
    existing().is_some_and(|t| images.into_iter().any(|i| t.by_image.get(&i).is_some_and(|v| !v.is_empty())))
}

/// What a slot of an image's views needs its image to be in (the layout its descriptor names), by the kind of its array: a
/// storage view needs `GENERAL`, a sampled view the layout it was written with.
fn slot_layout_is(t: &Table, slot: &Slot, want: impl Fn(Option<ArrayKind>, vk::ImageLayout) -> bool) -> bool {
    t.slot_meta.get(slot).is_some_and(|m| want(array_kind(slot.binding), m.1))
}

/// The images among `images` that have a storage view in the table: a descriptor a shader wrote can name them as a storage image.
/// Vulkan, "Storage Image": "The image subresources for a storage image must be in the VK_IMAGE_LAYOUT_SHARED_PRESENT_KHR or
/// VK_IMAGE_LAYOUT_TENSOR_ALIASING_ARM or VK_IMAGE_LAYOUT_GENERAL layout in order to access its data in a shader."
pub fn reachable_storage_among(images: impl Iterator<Item = vk::Image>) -> Vec<vk::Image> {
    match existing() {
        Some(t) => images
            .filter(|i| t.by_image.get(i).is_some_and(|v| v.iter().any(|s| slot_layout_is(&t, s, |k, _| k == Some(ArrayKind::Storage)))))
            .collect(),
        None => Vec::new(),
    }
}

/// The images among `images` that have a depth read slot in the table (a sampled view in `DEPTH_STENCIL_READ_ONLY_OPTIMAL`).
/// Vulkan, "Image Layouts": `DEPTH_STENCIL_READ_ONLY_OPTIMAL` "specifies a layout for both the depth and stencil aspects of a
/// depth/stencil format image allowing read only access as a depth/stencil attachment or in shaders as a sampled image"; the
/// attachment layout (`DEPTH_STENCIL_ATTACHMENT_OPTIMAL`) allows access "as a depth/stencil attachment" only.
pub fn reachable_depth_among(images: impl Iterator<Item = vk::Image>) -> Vec<vk::Image> {
    match existing() {
        Some(t) => images
            .filter(|i| t.by_image.get(i).is_some_and(|v| v.iter().any(|s| slot_layout_is(&t, s, |k, l| k == Some(ArrayKind::Sampled) && l == vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL))))
            .collect(),
        None => Vec::new(),
    }
}

fn layout_of(image: vk::Image) -> vk::ImageLayout {
    LAYOUTS.get_or_init(Default::default).lock().get(&image).copied().unwrap_or(vk::ImageLayout::UNDEFINED)
}

/// The other layout a sampled color view can be read in, and its key purpose: a read-only sampled view (`SampledReadOnly`) is
/// also read in `GENERAL` (the layout the image is in after a shader wrote it, `Purpose::Sampled`) and the other way round.
/// Vulkan, "Image Layouts": `GENERAL` "supports all types of device access", so a `SAMPLED_IMAGE` descriptor may name it.
/// A depth read has no twin.
fn sampled_twin(layout: vk::ImageLayout, purpose: Purpose) -> Option<(vk::ImageLayout, Purpose)> {
    match (purpose, layout) {
        (Purpose::SampledReadOnly, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL) => Some((vk::ImageLayout::GENERAL, Purpose::Sampled)),
        (Purpose::Sampled, vk::ImageLayout::GENERAL) => Some((vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL, Purpose::SampledReadOnly)),
        _ => None,
    }
}

/// A texel view last used in epoch `last` is idle at epoch `now` when two whole epochs passed (the grace of `live::Epochs`).
pub fn texel_idle(last: u64, now: u64) -> bool {
    last.saturating_add(2) <= now
}

/// A texel array with `live` of `size` slots in use is under pressure when more than half are.
pub fn texel_pressure_of(live: u32, size: u32) -> bool {
    u64::from(live) * 2 > u64::from(size)
}

/// A slot of the table: the array's binding and the element.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Slot {
    pub binding: u32,
    pub index: u32,
}

pub struct Table {
    pub layout: vk::DescriptorSetLayout,
    pool: vk::DescriptorPool,
    pub set: vk::DescriptorSet,
    slots: Vec<Slots>,
    /// The element count of each array (`table_sizes`).
    sizes: Vec<u32>,
    /// Texel buffer views taken out of the table (`evict_idle_texels`) and the last frame that used each: destroyed once that
    /// frame is finished on every queue (Vulkan: a view must not be destroyed while a command that uses it may still execute).
    doomed_views: Vec<(vk::BufferView, u64)>,
    null_sampler: vk::Sampler,
    views: HashMap<(vk::ImageView, vk::ImageLayout), Slot>,
    /// The layouts each view has a slot in (a few at most): releasing a view finds its slots without a pass over `views`.
    view_layouts: HashMap<vk::ImageView, Vec<vk::ImageLayout>>,
    /// The texel buffer views made (`texel`): by (buffer, offset, range, format, array binding) to the view and its slot.
    texels: HashMap<(vk::Buffer, u64, u64, vk::Format, u32), (vk::BufferView, Slot)>,
    /// The buffer features of the formats a texel view was asked for (the card's answer, asked once per format).
    texel_features: HashMap<vk::Format, vk::FormatFeatureFlags>,
    samplers: HashMap<vk::Sampler, Slot>,
    /// The frame being recorded (the number `frame_start` was given).
    frame: u64,
    key_buffer: vk::Buffer,
    key_mem: vk::DeviceMemory,
    key_addr: u64,
    /// The CPU's copy of the key table (the device buffer is made equal by `flush_keys`).
    shadow: Vec<u32>,
    /// Entries of the shadow the device buffer does not hold yet.
    dirty: BTreeSet<u32>,
    /// A number that is another one each time an entry of the shadow changes (a batch of resolves stands on the table as flushed).
    key_version: u64,
    /// The device buffer has been zeroed (the first flush does it).
    key_cleared: bool,
    key_live: u32,
    /// Keys written for a slot, so that releasing it takes them out.
    keys_of: HashMap<Slot, Vec<Key>>,
    /// The view and descriptor layout of each image slot.
    slot_meta: HashMap<Slot, (ViewInfo, vk::ImageLayout)>,
    by_image: HashMap<vk::Image, Vec<Slot>>,
    // Accessed by ordered native consumers. The replay ABI above remains
    // available to the single-stream reference runner during integration.
    versions: VersionedTables,
    version_retired_slots: Vec<Slot>,
}

// The mapped pointer is used behind the table's lock only.
unsafe impl Send for Table {}

static TABLE: OnceLock<Result<Mutex<Table>, String>> = OnceLock::new();

/// One entry of an image table whose T# the CPU decoded: its index in the table, its words (the key), its view and the layout
/// the view is read in, the purpose the key is made for, and its T# base (named when the entry has no slot).
pub struct TableEntry {
    pub index: u32,
    pub words: [u32; 8],
    pub view: vk::ImageView,
    pub layout: vk::ImageLayout,
    pub purpose: Purpose,
    pub base: u64,
}

pub(super) const TABLE_FIXED: usize = tr::IMAGE_TABLE_LEN as usize;

/// Run-all only. The null image slot still needs a comparing sampler for a Dref instruction.
/// Vulkan Sampling lists "the sampler compareEnable is VK_FALSE" as an invalid Dref input.
/// Use nearest, clamp-to-edge, and NEVER through the ordinary Vulkan sampler builder.
pub(super) const EMPTY_TABLE_COMPARE_SAMPLER: [u32; 4] = [2 | (2 << 3) | (2 << 6), 0, 0, 0];

/// The translated SGPR layout of one image table, including its sampler pair columns.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct TableLayout {
    pub bind: usize,
    pub fixed: usize,
    pub lod_info: usize,
    columns: usize,
}

impl TableLayout {
    pub fn of(plan: &rdna::analysis::Plan, pairs: &[(usize, usize)], res: usize) -> Self {
        let slot = TABLE_FIXED * tr::table_slot(plan, res) as usize;
        Self {
            bind: (tr::bind_info_offset(plan) + tr::BIND_INFO_DWORDS * res as u32) as usize,
            fixed: tr::table_block_offset(plan) as usize + slot,
            lod_info: tr::lod_info_offset(plan) as usize + slot,
            columns: tr::table_over_columns(pairs, res) as usize,
        }
    }

    /// Append the overflow after all fixed data, including any stage control and LOD feedback words.
    pub fn reserve(self, block: &mut Vec<u32>, len: usize) -> TableExtent {
        let overflow = if len > TABLE_FIXED {
            let at = block.len();
            block.resize(at + (len - TABLE_FIXED) * self.columns, 0);
            at
        } else {
            0
        };
        block[self.bind + tr::TABLE_ROW_OVERFLOW as usize] = overflow as u32;
        block[self.bind + tr::TABLE_ROW_LEN as usize] = len as u32;
        TableExtent { len, overflow }
    }

    pub fn entries(self, extent: TableExtent) -> TableRow {
        extent.column(self.fixed, 0)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct TableExtent {
    pub len: usize,
    overflow: usize,
}

impl TableExtent {
    pub fn read(block: &[u32], bind: usize) -> Self {
        Self { len: block[bind + tr::TABLE_ROW_LEN as usize] as usize, overflow: block[bind + tr::TABLE_ROW_OVERFLOW as usize] as usize }
    }

    pub fn column(self, fixed: usize, column: usize) -> TableRow {
        TableRow { fixed, overflow: self.overflow + column * self.len.saturating_sub(TABLE_FIXED) }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct TableRow {
    fixed: usize,
    overflow: usize,
}

impl TableRow {
    pub fn at(self, entry: usize) -> usize {
        if entry < TABLE_FIXED { self.fixed + entry } else { self.overflow + (entry - TABLE_FIXED) }
    }

    pub fn write(self, block: &mut [u32], values: &[u32]) {
        let (fixed, overflow) = values.split_at(values.len().min(TABLE_FIXED));
        block[self.fixed..self.fixed + fixed.len()].copy_from_slice(fixed);
        block[self.overflow..self.overflow + overflow.len()].copy_from_slice(overflow);
    }

    pub fn fill(self, block: &mut [u32], len: usize, value: u32) {
        block[self.fixed..self.fixed + TABLE_FIXED].fill(value);
        block[self.overflow..self.overflow + len.saturating_sub(TABLE_FIXED)].fill(value);
    }
}

/// The table block of an image table the CPU knows the entries of: the slot index of each entry, in the sampled array `binding`
/// (the stored translation's own array for the table), `rdna::translate::IMAGE_TABLE_LEN` dwords long, or as long as the entries
/// past it need (up to `rdna::translate::IMAGE_TABLE_MAX`: the command's block holds the rest after its fixed part). An entry that has no
/// view, or whose slot cannot be had or is in another array than the translation declared, holds 0 (the null slot) and is
/// returned in the second part with its reason (index, name, T# base): the shader's own refusal names it only when a lane
/// selects it. Err: the table itself is unavailable. Cost: one lock of the table, and for each entry one hash lookup of its
/// view and, for a view the table has not seen, one descriptor write (update after bind); nothing is written per draw for a
/// view already in the table. Draw and dispatch lanes both build their table blocks here.
pub fn table_block(binding: u32, classed: Option<[u32; 3]>, entries: &[TableEntry]) -> Result<(Vec<u32>, Vec<(u32, String, u64)>), &'static str> {
    let mut table = table().map_err(|_| UNAVAILABLE)?;
    let slot = &mut |view, layout, binding, key| table.sampled(view, layout, binding, Some(key));
    Ok(match classed {
        Some(by_class) => table_block_classed(&by_class, entries, slot),
        None => table_block_with(binding, entries, slot),
    })
}

/// `table_block` with the table's slot call given (the compute lane asks its own device interface, which a test replaces).
pub fn table_block_with(
    binding: u32,
    entries: &[TableEntry],
    slot_of: &mut dyn FnMut(vk::ImageView, vk::ImageLayout, u32, Key) -> Result<Slot, &'static str>,
) -> (Vec<u32>, Vec<(u32, String, u64)>) {
    let mut block = vec![0u32; tr::IMAGE_TABLE_LEN as usize];
    let mut failed = Vec::new();
    for e in entries {
        if e.index >= tr::IMAGE_TABLE_MAX {
            failed.push((e.index, TABLE_INDEX_OVER.to_string(), e.base));
            continue;
        }
        if e.index as usize >= block.len() {
            block.resize(e.index as usize + 1, 0);
        }
        match slot_of(e.view, e.layout, binding, Key::tsharp(&e.words, e.purpose)) {
            Ok(slot) if slot.binding == binding => block[e.index as usize] = slot.index,
            Ok(_) => failed.push((e.index, BINDING_DIFFERS.to_string(), e.base)),
            Err(name) => failed.push((e.index, name.to_string(), e.base)),
        }
    }
    (block, failed)
}

/// `table_block_with` for a table of no one class (`NumClass::Any`): each entry's view is in the array of its own class
/// (`by_class`, the stored translation's binding of each class, indexed by `NumClass::code`), and its table block word holds the
/// view's index with the class above `rdna::translate::TABLE_CLASS_SHIFT`, which is what the shader reads the class from.
pub fn table_block_classed(
    by_class: &[u32; 3],
    entries: &[TableEntry],
    slot_of: &mut dyn FnMut(vk::ImageView, vk::ImageLayout, u32, Key) -> Result<Slot, &'static str>,
) -> (Vec<u32>, Vec<(u32, String, u64)>) {
    let mut block = vec![0u32; tr::IMAGE_TABLE_LEN as usize];
    let mut failed = Vec::new();
    for e in entries {
        if e.index >= tr::IMAGE_TABLE_MAX {
            failed.push((e.index, TABLE_INDEX_OVER.to_string(), e.base));
            continue;
        }
        if e.index as usize >= block.len() {
            block.resize(e.index as usize + 1, 0);
        }
        let class = match super::compute::image_num_class(crate::gpu::desc::Tsharp::decode(&e.words).format) {
            Ok(class) => class.code(),
            Err(name) => {
                failed.push((e.index, name.to_string(), e.base));
                continue;
            }
        };
        let binding = by_class[class as usize];
        if binding == 0 {
            failed.push((e.index, BINDING_DIFFERS.to_string(), e.base));
            continue;
        }
        match slot_of(e.view, e.layout, binding, Key::tsharp(&e.words, e.purpose)) {
            Ok(slot) if slot.binding == binding && slot.index < 1 << tr::TABLE_CLASS_SHIFT => block[e.index as usize] = slot.index | class << tr::TABLE_CLASS_SHIFT,
            Ok(_) => failed.push((e.index, BINDING_DIFFERS.to_string(), e.base)),
            Err(name) => failed.push((e.index, name.to_string(), e.base)),
        }
    }
    (block, failed)
}

/// The device has no non-uniform indexing of sampled image arrays (`shaderSampledImageArrayNonUniformIndexing`) or no update after
/// bind of sampled images (`descriptorBindingSampledImageUpdateAfterBind`): an image table, whose entry a lane picks by an index
/// no other lane need share, has no form on it.
pub const NONUNIFORM_MISSING: &str = "nonuniform_indexing_missing";
/// A table's entries are more than the device's `maxDescriptorSetUpdateAfterBindSampledImages` (or, for samplers,
/// `maxDescriptorSetUpdateAfterBindSamplers`).
pub const TABLE_OVER_LIMIT: &str = "table_over_update_after_bind_limit";

/// What the device gives that an image table stands on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TableFacts {
    /// `shaderSampledImageArrayNonUniformIndexing`.
    pub nonuniform_sampled: bool,
    /// `descriptorBindingSampledImageUpdateAfterBind`.
    pub update_after_bind_sampled: bool,
    /// `maxDescriptorSetUpdateAfterBindSampledImages`.
    pub max_sampled: u32,
    /// `maxDescriptorSetUpdateAfterBindSamplers`.
    pub max_samplers: u32,
}

/// The element counts of the table's arrays on a device whose update-after-bind limits allow `sampled_budget` sampled-image
/// descriptors (texel buffer views included) and `storage_budget` storage ones in the set (one count per binding).
///
/// A native engine sizes its bindless tables from the device's own limits (Vulkan, "Descriptor Indexing": a set holds at most
/// `maxDescriptorSetUpdateAfterBind*` descriptors of a type, and `maxPerStageDescriptorUpdateAfterBind*` per stage), not from a number
/// picked for one game. The fixed counts of `rdna::translate::bindless_binding_shape` are the least an array has; what the budget
/// leaves over is shared out: the 2D float sampled array (the common kind) takes half of the sampled extra, the other sampled
/// arrays the other half equally, the storage arrays share their extra equally. Counts are multiples of 256 above the least.
/// Nothing is refused below the budget; only the arrays' own sum is bounded by it. The shaders index runtime arrays
/// (`rdna::translate`), so the count is the layout's alone.
pub fn table_sizes(sampled_budget: u64, storage_budget: u64) -> Vec<u32> {
    let shapes: Vec<(u32, u32)> = (0..tr::BINDLESS_BINDINGS).map(|b| tr::bindless_binding_shape(b).unwrap_or_default()).collect();
    let mut out: Vec<u32> = shapes.iter().map(|s| s.0).collect();
    let first_float_2d = tr::bindless_sampled_binding(0, tr::NumClass::Float) as usize;
    for (kind, budget) in [(1u32, sampled_budget), (2u32, storage_budget)] {
        let idx: Vec<usize> = (0..shapes.len()).filter(|&i| shapes[i].1 == kind).collect();
        let used: u64 = idx.iter().map(|&i| u64::from(out[i])).sum();
        if budget <= used || idx.is_empty() {
            continue;
        }
        let extra = budget - used;
        let round = |n: u64| (n / 256) * 256;
        if kind == 1 {
            let others = idx.len() as u64 - 1;
            let big = round(extra / 2);
            let each = round((extra - extra / 2) / others.max(1));
            for &i in &idx {
                out[i] += u32::try_from(if i == first_float_2d { big } else { each }).unwrap_or(u32::MAX - out[i]);
            }
        } else {
            let each = round(extra / idx.len() as u64);
            for &i in &idx {
                out[i] += u32::try_from(each).unwrap_or(u32::MAX - out[i]);
            }
        }
    }
    out
}

/// Whether a table of `images` sampled-image entries and `samplers` sampler entries can be had on a device of these facts (Vulkan
/// 1.2, "Descriptor Indexing": a non-uniform index into an array of sampled images needs `shaderSampledImageArrayNonUniformIndexing`;
/// binding the array with update after bind needs `descriptorBindingSampledImageUpdateAfterBind`, which covers samplers too; a set
/// holds at most `maxDescriptorSetUpdateAfterBind*` descriptors of a type). The first refusal by name.
pub fn table_gate_of(f: &TableFacts, images: u64, samplers: u64) -> Result<(), &'static str> {
    table_gate_of_with(f, images, samplers, ())
}

#[inline]
fn table_gate_of_with(
    f: &TableFacts, images: u64, samplers: u64,
    watch: impl super::issue::allwhy::what_if::wifrange::Watch,
) -> Result<(), &'static str> {
    use super::issue::allwhy::what_if::wifrange::RangeRule as R;
    let result = table_gate_evaluated(f, images, samplers, &mut Evaluation::off());
    super::compute::decisive_table_visit(watch, R::TableGate, 0, "device_offer_accepts_table_descriptor_counts", result.is_ok(), Some(images));
    result
}

#[inline(always)]
pub(super) fn table_gate_evaluated<P: EvaluationPolicy>(
    offer: &TableFacts, images: u64, samplers: u64, evaluation: &mut Evaluation<'_, P>,
) -> Result<(), &'static str> {
    let result = decide_table_gate(offer, images, samplers, evaluation);
    rdna::consume_decision!(P, evaluation, "table.offer.use", result)
}

#[inline(always)]
fn decide_table_gate<P: EvaluationPolicy>(
    offer: &TableFacts, images: u64, samplers: u64, evaluation: &mut Evaluation<'_, P>,
) -> Result<(), &'static str> {
    if !table_nonuniform(offer, evaluation) {
        return rdna::decide!(P, evaluation, "table.read.offer.no_nonuniform", Err(NONUNIFORM_MISSING));
    }
    if !table_update(offer, evaluation) {
        return rdna::decide!(P, evaluation, "table.read.offer.no_update", Err(NONUNIFORM_MISSING));
    }
    if !table_images_fit(offer, images, evaluation) {
        return rdna::decide!(P, evaluation, "table.read.offer.too_many_images", Err(TABLE_OVER_LIMIT));
    }
    if !table_samplers_fit(offer, samplers, evaluation) {
        return Err(TABLE_OVER_LIMIT);
    }
    rdna::decide!(P, evaluation, "table.read.offer.admitted", Ok(()))
}

#[inline(always)]
fn table_nonuniform<P: EvaluationPolicy>(offer: &TableFacts, evaluation: &mut Evaluation<'_, P>) -> bool {
    if offer.nonuniform_sampled {
        rdna::decide!(P, evaluation, "table.offer.nonuniform.offered", true)
    } else {
        rdna::decide!(P, evaluation, "table.offer.nonuniform.withheld", false)
    }
}

#[inline(always)]
fn table_update<P: EvaluationPolicy>(offer: &TableFacts, evaluation: &mut Evaluation<'_, P>) -> bool {
    if offer.update_after_bind_sampled {
        rdna::decide!(P, evaluation, "table.offer.update.offered", true)
    } else {
        rdna::decide!(P, evaluation, "table.offer.update.withheld", false)
    }
}

#[inline(always)]
fn table_images_fit<P: EvaluationPolicy>(offer: &TableFacts, images: u64, evaluation: &mut Evaluation<'_, P>) -> bool {
    if images <= u64::from(offer.max_sampled) {
        rdna::decide!(P, evaluation, "table.offer.sampled_limit.fits", true)
    } else {
        rdna::decide!(P, evaluation, "table.offer.sampled_limit.exceeds", false)
    }
}

#[inline(always)]
fn table_samplers_fit<P: EvaluationPolicy>(offer: &TableFacts, samplers: u64, evaluation: &mut Evaluation<'_, P>) -> bool {
    if samplers <= u64::from(offer.max_samplers) {
        rdna::decide!(P, evaluation, "table.offer.sampler_limit.fits", true)
    } else {
        rdna::decide!(P, evaluation, "table.offer.sampler_limit.exceeds", false)
    }
}

#[cfg(test)]
thread_local! {
    static TEST_TABLE_FACTS: std::cell::Cell<Option<TableFacts>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(super) fn with_test_table_facts<R>(facts: TableFacts, run: impl FnOnce() -> R) -> R {
    struct Restore(Option<TableFacts>);
    impl Drop for Restore {
        fn drop(&mut self) { TEST_TABLE_FACTS.set(self.0); }
    }
    let _restore = Restore(TEST_TABLE_FACTS.replace(Some(facts)));
    run()
}

fn table_requirements(offer: &TableFacts, images: u64, samplers: u64) -> [bool; 4] {
    // Report the independent comparisons even when an earlier feature
    // stops the table. Only decide_table_gate can witness that stop.
    [offer.nonuniform_sampled, offer.update_after_bind_sampled,
        images <= u64::from(offer.max_sampled), samplers <= u64::from(offer.max_samplers)]
}

/// The device's facts for `table_gate_of`, read once.
static TABLE_FACTS: OnceLock<TableFacts> = OnceLock::new();

fn table_facts() -> TableFacts {
    #[cfg(test)]
    if let Some(facts) = TEST_TABLE_FACTS.get() {
        return facts;
    }
    // A unit test with no device (the gate itself is tested over every value by `table_gate_of`).
    #[cfg(test)]
    if crate::gpu::vk::try_ctx().is_none() {
        return TableFacts { nonuniform_sampled: true, update_after_bind_sampled: true, max_sampled: u32::MAX, max_samplers: u32::MAX };
    }
    *TABLE_FACTS.get_or_init(|| {
        let c = ctx();
        let mut p12 = vk::PhysicalDeviceVulkan12Properties::default();
        {
            let mut all = vk::PhysicalDeviceProperties2::default().push_next(&mut p12);
            unsafe { c.instance.get_physical_device_properties2(c.pdev, &mut all) };
        }
        TableFacts {
            nonuniform_sampled: crate::gpu::vk::sampled_nonuniform(),
            update_after_bind_sampled: crate::gpu::vk::bindless_missing().is_none(),
            max_sampled: p12.max_descriptor_set_update_after_bind_sampled_images,
            max_samplers: p12.max_descriptor_set_update_after_bind_samplers,
        }
    })
}

pub(super) fn observed_table_facts() -> Option<TableFacts> {
    crate::gpu::vk::try_ctx().map(|_| table_facts())
}

pub(super) fn record_table_gate(
    images: u64, samplers: u64, offer: Option<TableFacts>,
    watch: impl super::issue::allwhy::what_if::wifrange::Watch,
) -> Option<Result<(), &'static str>> {
    use super::issue::allwhy::what_if::wifrange::{RangeRule as R, evaluate_range};
    let Some(offer) = offer else {
        for rule in [R::TableNonuniform, R::TableUpdate, R::TableImageLimit, R::TableSamplerLimit, R::TableGate] {
            watch.unknown(rule, "table_device_offer_unobserved");
        }
        return None;
    };
    // Vulkan Descriptor Indexing: sampled-image and sampler descriptors have
    // separate update-after-bind limits. One failing gate can hide the others.
    use super::issue::allwhy::what_if::Outcome;
    let watch = watch.predicate("bindless::table_requirements");
    let [nonuniform, update, image_limit, sampler_limit] = table_requirements(&offer, images, samplers);
    watch.exact(R::TableNonuniform, nonuniform, None);
    watch.exact(R::TableUpdate, update, None);
    for (rule, pass, count, limit) in [
        (R::TableImageLimit, image_limit, images, offer.max_sampled),
        (R::TableSamplerLimit, sampler_limit, samplers, offer.max_samplers),
    ] {
        watch.exact(rule, pass, Some(count));
        watch.record(rule, 1, Outcome::UnsignedWindow { lo: 0, hi: limit.into(), max: u64::MAX }, None, None);
    }
    let result = evaluate_range!(watch, "compute.rs::read_table", "table.read.offer",
        "device indexing features and command-local table counts", table_gate_evaluated,
        &offer, images, samplers);
    super::compute::decisive_table_visit(watch, R::TableGate, 0, "device_offer_accepts_table_descriptor_counts", result.is_ok(), Some(images));
    watch.result(R::TableGate, &result);
    Some(result)
}

/// The gate of a command that has an image table of `entries` sampled images, by the device's own facts. Once per command; it reads
/// two cached numbers and two flags.
pub fn table_gate(entries: u64) -> Result<(), &'static str> {
    table_gate_watched(entries, ())
}

#[inline(always)]
pub(super) fn table_gate_watched(entries: u64, watch: impl super::issue::allwhy::what_if::wifrange::Watch) -> Result<(), &'static str> {
    let offer = table_facts();
    super::issue::allwhy::what_if::wifrange::evaluate_range!(watch, "compute.rs::read_table", "table.read.offer",
        "device indexing features and command-local table counts", table_gate_evaluated,
        &offer, entries, 0)
}

/// An entry's index is past the table block.
pub const TABLE_INDEX_OVER: &str = "bindless_table_index_over";

/// VkBufferViewCreateInfo-format-08779: the format must support the
/// texel usage the view inherits, or the usage maintenance5 names for it.
pub(super) fn texel_features_for(maintenance5: bool, feature: vk::FormatFeatureFlags) -> vk::FormatFeatureFlags {
    let both = vk::FormatFeatureFlags::UNIFORM_TEXEL_BUFFER | vk::FormatFeatureFlags::STORAGE_TEXEL_BUFFER;
    if !maintenance5 && feature.intersects(both) { feature | both } else { feature }
}

pub(super) fn what_if_texel_support(
    format: vk::Format, feature: vk::FormatFeatureFlags,
) -> Option<bool> {
    let c = crate::gpu::vk::try_ctx()?;
    static OFFERS: OnceLock<Mutex<HashMap<vk::Format, vk::FormatFeatureFlags>>> = OnceLock::new();
    let mut offers = OFFERS.get_or_init(Default::default).lock();
    let features = *offers.entry(format).or_insert_with(|| {
        unsafe { c.instance.get_physical_device_format_properties(c.pdev, format) }.buffer_features
    });
    Some(features.contains(texel_features_for(c.maintenance5, feature)))
}

#[cfg(test)]
pub(super) fn observe_texel_registration(
    binding: Option<u32>, storage: bool, range: u64, back: u64, placed: Option<super::issue::seam::BufRef>,
    watch: impl super::issue::allwhy::what_if::wifrange::Watch,
) {
    observe_texel_registration_in(binding, storage, range, back, placed, vk::Format::UNDEFINED, None, watch);
}

pub(super) fn observe_texel_registration_in(
    binding: Option<u32>, storage: bool, range: u64, back: u64, placed: Option<super::issue::seam::BufRef>,
    format: vk::Format, table: Option<&Table>,
    watch: impl super::issue::allwhy::what_if::wifrange::Watch,
) {
    use super::issue::allwhy::what_if::{Outcome, wifrange::{RangeRule as R, evaluate_range}};
    let valid = |binding| texel_kind_matches(binding, Some(storage));
    let kind_watch = watch.predicate("bindless::is_texel_array_and_array_kind");
    if let Some(binding) = binding {
        let compatible = evaluate_range!(watch, "bindless.rs::observe_texel_registration", "binding.register.kind",
            "the taken resource slot and its required descriptor kind", texel_kind_evaluated,
            binding, Some(storage));
        kind_watch.exact(R::RegisterKind, compatible, Some(u64::from(binding)));
    } else {
        for start in (0..tr::BINDLESS_BINDINGS).step_by(64) {
            let count = (tr::BINDLESS_BINDINGS - start).min(64);
            let pass_bits = (0..count).filter(|i| valid(start + i)).fold(0, |bits, i| bits | (1 << i));
            kind_watch.record(R::RegisterKind, (start / 64) as u8, Outcome::Finite {
                encodings: count as u8, pass_bits,
            }, Some(u64::from(start)), None);
        }
        kind_watch.record(R::RegisterKind, u8::MAX, Outcome::UnsignedWindow {
            lo: 1, hi: 0, max: u64::from(u32::MAX - tr::BINDLESS_BINDINGS),
        }, Some(u64::from(tr::BINDLESS_BINDINGS)), Some(KIND_UNSUPPORTED));
    }
    if range == 0 {
        watch.record(R::RegisterAllocation, 0, Outcome::NotApplicable("empty_texel_range_uses_slot_zero"), None, None);
        return;
    }
    let Some(placed) = placed else {
        watch.unknown(R::RegisterAllocation, "texel_buffer_view_range_placement_unproved");
        return;
    };
    // VUID-VkBufferViewCreateInfo-offset-00931: offset plus range "must be
    // less than or equal to the size of buffer". The placed span already lies
    // inside the buffer. A view may start earlier to meet texel alignment.
    let offset = placed.offset.checked_sub(back).filter(|offset| {
        texel_registration_range_fits(*offset, range)
            && placed.offset.checked_add(placed.len).is_some_and(|end| offset + range <= end)
    });
    let Some(offset) = offset else {
        watch.record(R::RegisterAllocation, 0, Outcome::Exact(false), Some(range),
            Some(super::fmtbuf::refusal::TEXEL_RANGE_OVER_LIMIT));
        return;
    };
    let Some(table) = table else {
        if TABLE.get().is_some_and(Result::is_err) {
            watch.record(R::RegisterAllocation, 0, Outcome::Exact(false), None, Some(UNAVAILABLE));
            return;
        }
        match crate::gpu::vk::try_ctx() {
            None => watch.unknown(R::RegisterAllocation, "texel_bindless_slot_offer_unobserved"),
            Some(_) => {
                if crate::gpu::vk::bindless_missing().is_some() {
                    watch.record(R::RegisterAllocation, 0, Outcome::Exact(false), None, Some(UNAVAILABLE));
                    return;
                }
                // No table yet. Its reported layout bounds the available
                // count, and no registered view can be reused.
                let limits = layout_sizes();
                for candidate in binding.into_iter().chain((0..tr::BINDLESS_BINDINGS).filter(|_| binding.is_none())) {
                    if valid(candidate) {
                        record_slot_domain(limits[candidate as usize].saturating_sub(1), None, watch);
                    }
                }
            }
        }
        return;
    };
    for candidate in binding.into_iter().chain((0..tr::BINDLESS_BINDINGS).filter(|_| binding.is_none())) {
        if !valid(candidate) { continue; }
        let cached = table.texels.contains_key(&(placed.buffer, offset, range, format, candidate));
        if cached {
            watch.record(R::RegisterAllocation, 0, Outcome::Exact(true), Some(candidate.into()), Some("existing_texel_view_slot"));
        } else {
            let slots = &table.slots[candidate as usize];
            record_slot_domain(table.sizes[candidate as usize].saturating_sub(1), Some(slots.remaining()), watch);
        }
    }
}

#[inline]
fn texel_kind_matches(binding: u32, storage: Option<bool>) -> bool {
    texel_kind_evaluated(binding, storage, &mut Evaluation::off())
}

#[inline(always)]
pub(super) fn texel_kind_evaluated<P: EvaluationPolicy>(
    binding: u32, storage: Option<bool>, evaluation: &mut Evaluation<'_, P>,
) -> bool {
    let matched = decide_texel_kind(binding, storage, evaluation);
    rdna::consume_decision!(P, evaluation, "range.texel_kind.use", matched)
}

#[inline(always)]
fn decide_texel_kind<P: EvaluationPolicy>(binding: u32, storage: Option<bool>, evaluation: &mut Evaluation<'_, P>) -> bool {
    if descriptor_branch!(RegisterKind, is_texel_array(binding) && storage.is_none_or(|storage| {
        array_kind(binding) == Some(if storage { ArrayKind::Storage } else { ArrayKind::Sampled })
    })) {
        rdna::decide!(P, evaluation, "range.texel_kind.matched", true)
    } else {
        rdna::decide!(P, evaluation, "range.texel_kind.mismatched", false)
    }
}

fn record_slot_domain(limit: u32, remaining: Option<u32>, watch: impl super::issue::allwhy::what_if::wifrange::Watch) {
    use super::issue::allwhy::what_if::{Outcome, wifrange::RangeRule as R};
    let max = remaining.unwrap_or(limit);
    // Only released and virgin slots are available. A zero-slot domain cannot
    // reach vkCreateBufferView. With capacity its API result is still unknown.
    watch.record(R::RegisterAllocation, 1, Outcome::UnsignedWindow { lo: 1, hi: max.into(), max: max.into() },
        remaining.map(u64::from), Some(ARRAY_FULL));
    if remaining == Some(0) {
        watch.record(R::RegisterAllocation, 0, Outcome::Exact(false), Some(0), Some(ARRAY_FULL));
    } else if max > 0 {
        watch.under_proof("texel_slot_available", || {
            watch.record(R::RegisterAllocation, 2, Outcome::RuntimeCall("vkCreateBufferView"), None, Some(WRITE_FAILED));
        });
    }
}

#[inline(always)]
fn finish_texel_registration<P: EvaluationPolicy>(
    view: Result<vk::BufferView, vk::Result>,
    allocate: impl FnOnce() -> Option<u32>,
    discard: impl FnOnce(vk::BufferView),
    evaluation: &mut Evaluation<'_, P>,
) -> Result<(vk::BufferView, u32), &'static str> {
    let Ok(view) = view else {
        return rdna::decide!(P, evaluation, "binding.texel_register.view_failed", Err(WRITE_FAILED));
    };
    match allocate() {
        Some(slot) => rdna::decide!(P, evaluation, "binding.texel_register.allocated", Ok((view, slot))),
        None => {
            discard(view);
            rdna::decide!(P, evaluation, "binding.texel_register.full", Err(ARRAY_FULL))
        }
    }
}

#[inline(always)]
fn adopt_texel_slot<P: EvaluationPolicy>(result: Result<Slot, &'static str>, evaluation: &mut Evaluation<'_, P>) -> Result<Slot, &'static str> {
    rdna::consume_decision!(P, evaluation, "binding.texel_register.use", result)
}

#[inline]
fn texel_registration_range_fits(offset: u64, range: u64) -> bool {
    range != 0 && range != vk::WHOLE_SIZE && offset.checked_add(range).is_some()
}

#[test]
fn texel_replay_reports_slot_before_conditional_view_verdict() {
    use super::issue::allwhy::what_if::{Outcome, wifrange::{RangeRule as R, Watch}};
    use std::cell::RefCell;

    type Row = (u8, Outcome, Option<u64>, Option<&'static str>);
    struct Report {
        rows: RefCell<Vec<Row>>,
        assumption: std::cell::Cell<Option<&'static str>>,
    }
    impl Watch for &Report {
        const ENABLED: bool = true;
        fn record(self, rule: R, part: u8, outcome: Outcome, value: Option<u64>, _: Option<&'static str>) {
            assert!(matches!(rule, R::RegisterAllocation));
            self.rows.borrow_mut().push((part, outcome, value, self.assumption.get()));
        }
        fn under_proof<T>(self, proof: &'static str, evaluate: impl FnOnce() -> T) -> T {
            let old = self.assumption.replace(Some(proof));
            let result = evaluate();
            self.assumption.set(old);
            result
        }
    }

    for (limit, remaining) in [(0, Some(0)), (4, Some(0)), (4, Some(1)), (4, Some(4)), (0, None), (4, None)] {
        let report = Report { rows: RefCell::new(Vec::new()), assumption: Default::default() };
        record_slot_domain(limit, remaining, &report);
        let rows = report.rows.into_inner();
        let max = u64::from(remaining.unwrap_or(limit));
        assert_eq!(rows[0], (1, Outcome::UnsignedWindow { lo: 1, hi: max, max }, remaining.map(u64::from), None));
        if remaining == Some(0) {
            assert_eq!(rows[1..], [(0, Outcome::Exact(false), Some(0), None)]);
        } else if max > 0 {
            assert_eq!(rows[1..], [(2, Outcome::RuntimeCall("vkCreateBufferView"), None, Some("texel_slot_available"))]);
        } else {
            assert_eq!(rows.len(), 1);
        }
    }
}

#[cfg(test)]
pub(super) struct PrivateTestTable(pub(super) Table);

#[cfg(test)]
impl PrivateTestTable {
    pub(super) fn create() -> Result<Self, String> {
        Table::create().map(Self)
    }
}

#[cfg(test)]
impl Drop for PrivateTestTable {
    fn drop(&mut self) {
        self.0.drop_texel_views();
        let c = ctx();
        unsafe {
            c.device.destroy_descriptor_pool(self.0.pool, None);
            c.device.destroy_descriptor_set_layout(self.0.layout, None);
            c.device.destroy_sampler(self.0.null_sampler, None);
            c.device.destroy_buffer(self.0.key_buffer, None);
            c.device.free_memory(self.0.key_mem, None);
        }
    }
}

#[cfg(test)]
pub(super) fn collect_texel_witnesses(batch: &mut rdna::seal::WitnessBatch) {
    use crate::gpu::vk::test_failure::{Call, with_failures};
    use super::issue::allwhy::what_if::wifrange::seal_fixtures::varied;

    struct Buffer(vk::Buffer, vk::DeviceMemory);
    impl Drop for Buffer {
        fn drop(&mut self) {
            let c = ctx();
            unsafe {
                c.device.destroy_buffer(self.0, None);
                c.device.free_memory(self.1, None);
            }
        }
    }

    let _device = crate::mem::test_state::DEVICE.lock();
    let _stream = one_stream();
    crate::gpu::vk::init().expect("Vulkan device for the registration witnesses");
    let c = ctx();
    let alignment = c.limits.min_texel_buffer_offset_alignment.max(16);
    let bytes = alignment * 3;
    let usage = vk::BufferUsageFlags::UNIFORM_TEXEL_BUFFER | vk::BufferUsageFlags::STORAGE_TEXEL_BUFFER;
    let (buffer, memory) = c.device_buffer(bytes, usage).expect("private texel backing");
    let backing = Buffer(buffer, memory);
    let mut private = PrivateTestTable::create().expect("private bindless table");
    let table = &mut private.0;
    let binding = tr::bindless_sampled_binding(tr::BINDLESS_DIM_TEXEL, tr::NumClass::Float);
    let format = vk::Format::R32G32B32A32_SFLOAT;
    let mut seq = 0;
    let mut texel = |table: &mut Table, offset, class| {
        let mut evaluation = Evaluation::<rdna::seal::On>::begin(batch, || varied(
            "binding.register.allocation", class,
            "cache hit; no free slot; with a free slot, Vulkan view success or refusal",
            "same private table, buffer view format, usage and offered alignment", seq,
        ));
        seq += 1;
        table.texel_evaluated(backing.0, offset, 16, format, binding, &mut evaluation)
    };

    assert_eq!(table.texel(backing.0, 0, 16, format, 0), Err(KIND_UNSUPPORTED));
    let size = table.sizes[binding as usize];
    assert!(size > 1);
    let allocated = texel(table, 0, "slot-allocated").expect("native buffer view and slot");
    assert_eq!(allocated.index, 1);

    let before = table.slots[binding as usize].remaining();
    with_failures(&[Call::BufferView(format)], || {
        assert_eq!(texel(table, alignment, "view-failed"), Err(WRITE_FAILED));
    });
    assert_eq!(table.slots[binding as usize].remaining(), before);
    assert!(!table.texels.contains_key(&(backing.0, alignment, 16, format, binding)));

    // Occupy the rest through Slots::alloc. The occupied indices require no
    // views: nothing binds this private table to a shader in this fixture.
    for expected in 2..size {
        assert_eq!(table.slots[binding as usize].alloc(1), Some(expected));
    }
    // The Vulkan view refusal precedes slot allocation, even with a full
    // array. When creation succeeds the array-full arm destroys the view.
    let create_view = Call::BufferView(format);
    with_failures(&[create_view], || {
        assert_eq!(texel(table, alignment, "view-failed"), Err(WRITE_FAILED));
        assert!(!crate::gpu::vk::test_failure::armed(create_view));
    });
    assert_eq!(texel(table, alignment, "no-slot"), Err(ARRAY_FULL));
    assert_eq!(table.slots[binding as usize].stats(), (size, size - 1, size - 1, 1));
    assert_eq!(table.texels.len(), 1);
    // A hit in the view cache needs neither the Vulkan call nor a new slot.
    assert_eq!(texel(table, 0, "cache-hit"), Ok(allocated));
}

/// The process's table, made at the first call (Vulkan is up). Err: why it cannot be (`bindless_unavailable`).
pub fn table() -> Result<MutexGuard<'static, Table>, String> {
    TABLE.get_or_init(|| Table::create().map(Mutex::new)).as_ref().map(|m| m.lock()).map_err(|e| e.clone())
}

/// The table when it has been made already (a process that never ran a bindless program has none, and nothing to release).
pub fn existing() -> Option<MutexGuard<'static, Table>> {
    TABLE.get().and_then(|r| r.as_ref().ok()).map(|m| m.lock())
}

/// Test: the process has one table and one key queue, and the live engine records one command stream at a time (one recorder per frame,
/// frames in turn): `Table::flush_keys` puts the queued entry writes into whichever stream flushes first. A device test that records a
/// resolve holds this for the whole test, so that no other test's stream takes its queued keys (without it, `resolve` device tests run
/// side by side failed 4 of 10 runs: the T# and S# lookups read 0).
#[cfg(test)]
pub(super) fn one_stream() -> parking_lot::MutexGuard<'static, ()> {
    static ONE_STREAM: parking_lot::Mutex<()> = parking_lot::Mutex::new(());
    ONE_STREAM.lock()
}

/// The binding flags of every binding of the table's set layout.
const TABLE_BINDING_FLAGS: vk::DescriptorBindingFlags = vk::DescriptorBindingFlags::from_raw(
    vk::DescriptorBindingFlags::UPDATE_AFTER_BIND.as_raw() | vk::DescriptorBindingFlags::PARTIALLY_BOUND.as_raw()
        | vk::DescriptorBindingFlags::UPDATE_UNUSED_WHILE_PENDING.as_raw(),
);
/// The table's set layout flags.
const TABLE_LAYOUT_FLAGS: vk::DescriptorSetLayoutCreateFlags = vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL;

/// The bindings of the table's set layout: (binding, descriptor type, count), the counts being `sizes` (`table_sizes`, one per
/// binding). One list, read by the layout's creation and by `layout_shape` (the store tools' driver input), so the two cannot differ.
fn table_bindings(sizes: &[u32]) -> Vec<(u32, vk::DescriptorType, u32)> {
    (0..tr::BINDLESS_BINDINGS).map(|b| {
        let n = sizes[b as usize];
        let ty = match (array_kind(b), is_texel_array(b)) {
            (Some(ArrayKind::Sampler), _) => vk::DescriptorType::SAMPLER,
            (Some(ArrayKind::Sampled), true) => vk::DescriptorType::UNIFORM_TEXEL_BUFFER,
            (Some(ArrayKind::Sampled), false) => vk::DescriptorType::SAMPLED_IMAGE,
            (_, true) => vk::DescriptorType::STORAGE_TEXEL_BUFFER,
            _ => vk::DescriptorType::STORAGE_IMAGE,
        };
        (b, ty, n)
    }).collect()
}

/// The table's set layout as its create info states it, for a key of the driver's input (`store::reuse`): the layout flags, then
/// each binding as (binding, descriptor type, count, stage flags, binding flags). Pure data: no device, no table.
pub fn layout_shape() -> (u32, Vec<(u32, i32, u32, u32, u32)>) {
    let bindings = table_bindings(&layout_sizes()).into_iter()
        .map(|(b, ty, n)| (b, ty.as_raw(), n, stages().as_raw(), TABLE_BINDING_FLAGS.as_raw()))
        .collect();
    (TABLE_LAYOUT_FLAGS.as_raw(), bindings)
}

/// The element counts of the table's arrays on this device (`device_table_sizes`), read once; the fixed counts when no device is
/// open (a unit test: no driver input is made then).
fn layout_sizes() -> Vec<u32> {
    static SIZES: OnceLock<Vec<u32>> = OnceLock::new();
    match crate::gpu::vk::try_ctx() {
        Some(c) => SIZES.get_or_init(|| device_table_sizes(c)).clone(),
        None => (0..tr::BINDLESS_BINDINGS).map(|b| tr::bindless_binding_shape(b).unwrap_or_default().0).collect(),
    }
}

/// The element counts of the table's arrays on the device `c`: its own update-after-bind limits size them (`table_sizes`): half of
/// the budget of the set and of a stage (the program's own push-descriptor set counts against the stage's limits too), never below the
/// fixed counts. The stage's total of resources of every type (`maxPerStageUpdateAfterBindResources`) is shared by the sampled and the
/// storage arrays and the program's other resources: a quarter each.
fn device_table_sizes(c: &crate::gpu::vk::Ctx) -> Vec<u32> {
    let mut p12 = vk::PhysicalDeviceVulkan12Properties::default();
    {
        let mut all = vk::PhysicalDeviceProperties2::default().push_next(&mut p12);
        unsafe { c.instance.get_physical_device_properties2(c.pdev, &mut all) };
    }
    sizes_for_limits(&p12)
}

fn sizes_for_limits(p12: &vk::PhysicalDeviceVulkan12Properties<'_>) -> Vec<u32> {
    let all = u64::from(p12.max_per_stage_update_after_bind_resources) / 4;
    let budget = |set: u32, stage: u32| (u64::from(set.min(stage)) / 2).min(all);
    table_sizes(
        budget(p12.max_descriptor_set_update_after_bind_sampled_images, p12.max_per_stage_descriptor_update_after_bind_sampled_images),
        budget(p12.max_descriptor_set_update_after_bind_storage_images, p12.max_per_stage_descriptor_update_after_bind_storage_images),
    )
}

pub(crate) fn indexed_limits(
    limits: &vk::PhysicalDeviceLimits, properties: &vk::PhysicalDeviceVulkan12Properties<'_>,
) -> bool {
    let sizes = sizes_for_limits(properties);
    let counts = sizes.iter().enumerate().fold([0u64; 3], |mut counts, (binding, &size)| {
        let (_, kind) = tr::bindless_binding_shape(binding as u32).expect("bindless binding");
        counts[kind as usize] += u64::from(size);
        counts
    });
    let [samplers, sampled, storage] = counts;
    let fits = |have: u32, need: u64| u64::from(have) >= need;
    fits(properties.max_descriptor_set_update_after_bind_sampled_images, sampled)
        && fits(properties.max_per_stage_descriptor_update_after_bind_sampled_images, sampled)
        && fits(properties.max_descriptor_set_update_after_bind_storage_images, storage)
        && fits(properties.max_per_stage_descriptor_update_after_bind_storage_images, storage)
        && fits(properties.max_descriptor_set_update_after_bind_samplers, samplers)
        && fits(properties.max_per_stage_descriptor_update_after_bind_samplers, samplers)
        && fits(properties.max_per_stage_update_after_bind_resources, samplers + sampled + storage)
        && fits(properties.max_update_after_bind_descriptors_in_all_pools, samplers + sampled + storage)
        && fits(limits.max_sampler_allocation_count, samplers)
        && limits.max_bound_descriptor_sets >= 2
}

/// The descriptor set layout of the table, which every program's pipeline layout has as set 0.
pub fn set_layout() -> Result<vk::DescriptorSetLayout, String> {
    table().map(|t| t.layout)
}

// ---------------------------------------------------------------------------------------------
// The published keys of a guarded draw (R26, G487)
// ---------------------------------------------------------------------------------------------

/// The cap a guarded draw passes to `published_keys`: none. A guarded draw of the live engine takes every published key (R26, G487: a
/// descriptor the GPU wrote can name any published view, so a cap would be a view the draw cannot find). The table's own bound is the key
/// table (`KEY_CAP`, half at most live). `published_keys` still takes a cap, for a caller that wants one.
#[cfg_attr(not(test), allow(dead_code))] // called by the draw unit (`guarded_draw_tables`)
pub(in crate::gpu::native_frame) const GUARD_KEY_UNCAPPED: usize = usize::MAX;

/// Keys a `published_keys` call left out because of the cap, over the run (0 while every caller passes `GUARD_KEY_UNCAPPED`).
pub(in crate::gpu::native_frame) static GUARD_KEYS_CAPPED: AtomicU64 = AtomicU64::new(0);
/// Published keys a `published_keys` call left out because their entry could not be projected at that moment (its view or slot is
/// gone, its layout flag no longer matches the image, or the CPU's key table holds another value for it), over the run.
pub(in crate::gpu::native_frame) static GUARD_KEYS_STALE: AtomicU64 = AtomicU64::new(0);
/// Guarded draws whose GPU lookup read the table's resident key buffer (no per-draw upload), over the run.
pub(in crate::gpu::native_frame) static GUARD_RESIDENT_DRAWS: AtomicU64 = AtomicU64::new(0);
/// Guarded draws that had to project their keys into the resolver's job area (a per-draw upload) because a published key the device could
/// select was left out of the draw's choices (not ready, its image not pinnable, or a target of the draw itself), over the run.
pub(in crate::gpu::native_frame) static GUARD_PROJECTED_DRAWS: AtomicU64 = AtomicU64::new(0);
/// The keys the guarded draws chose, summed over the run (divide by the draws for the mean choice set the pins cost).
pub(in crate::gpu::native_frame) static GUARD_CHOSEN_KEYS: AtomicU64 = AtomicU64::new(0);
/// Published keys a guarded draw left out of its choices although the device could select them, summed over the run.
pub(in crate::gpu::native_frame) static GUARD_HIDDEN_KEYS: AtomicU64 = AtomicU64::new(0);
/// Distinct image-history pins the guarded draws made for published views (one per view and source version), over the run.
pub(in crate::gpu::native_frame) static GUARD_VIEW_PINS: AtomicU64 = AtomicU64::new(0);
/// Of those pins, the ones that came back carried (a proof of the image's contents was missing, G487): noted as reasons of the draw.
pub(in crate::gpu::native_frame) static GUARD_VIEW_CARRIED: AtomicU64 = AtomicU64::new(0);

/// One key of the published registry, as a guarded draw projects it (`Table::published_keys`).
#[derive(Clone, Copy, Debug)]
#[cfg_attr(not(test), allow(dead_code))]
pub(in crate::gpu::native_frame) struct PublishedKey {
    pub key: Key,
    pub version: TableVersion,
    /// What the key resolves to now (the registry's value, equal to the CPU key table's).
    pub value: Value,
    /// A view entry: the history version of the view's image the entry was published against (the draw's image pin must retain it).
    pub source: Option<VersionId>,
    /// A view entry: the concrete view and what it is of. None for a sampler.
    pub view: Option<(vk::ImageView, ViewInfo)>,
    /// The caller named this key as one the draw binds (the CPU's decode of its own descriptors). It is never left out by the cap,
    /// and the caller's readiness test does not drop it.
    pub bound: bool,
}

#[cfg_attr(not(test), allow(dead_code))]
impl PublishedKey {
    /// The span a pin of this view's image covers: every level and layer the view names (a volume's slices are one layer).
    pub(in crate::gpu::native_frame) fn span(&self) -> Option<super::issue::seam::Span> {
        let (_, info) = self.view?;
        let (first, count) = if info.volume { (0, 1) } else { info.layers };
        Some(super::issue::seam::Span { base: info.base, lo: info.levels.0, hi: info.levels.1, first, count })
    }
}

/// The keys one guarded draw projects, newest version first with the bound keys leading.
#[derive(Clone, Debug, Default)]
#[cfg_attr(not(test), allow(dead_code))]
pub(in crate::gpu::native_frame) struct PublishedKeys {
    pub keys: Vec<PublishedKey>,
    /// Keys that could be projected but that the cap left out.
    pub capped: usize,
    /// Published keys left out because they could not be projected now (see `GUARD_KEYS_STALE`).
    pub stale: usize,
}

/// Newest version first; equal versions (one publication holds several keys) in a fixed order, so two calls on one table agree.
fn newest_first(a: &PublishedKey, b: &PublishedKey) -> std::cmp::Ordering {
    b.version.generation.cmp(&a.version.generation)
        .then_with(|| (a.key.purpose as u32).cmp(&(b.key.purpose as u32)))
        .then_with(|| a.key.words.cmp(&b.key.words))
}

/// The keys of `all` a draw projects: every key in `bound` that is in `all` (never cut), then the others newest version first until the
/// list holds `cap`. Returns the list and how many of `all` the cap left out.
fn capped_keys(mut all: Vec<PublishedKey>, bound: &[Key], cap: usize) -> (Vec<PublishedKey>, usize) {
    let mut kept: Vec<PublishedKey> = Vec::with_capacity(cap.min(all.len()) + bound.len());
    for key in bound {
        if kept.iter().any(|entry| entry.key == *key) {
            continue;
        }
        if let Some(at) = all.iter().position(|entry| entry.key == *key) {
            let mut entry = all.swap_remove(at);
            entry.bound = true;
            kept.push(entry);
        }
    }
    let room = cap.saturating_sub(kept.len());
    let mut left_out = 0;
    if all.len() > room {
        // The `room` newest end up before index `room` (`select_nth_unstable_by`), in no order yet.
        all.select_nth_unstable_by(room, newest_first);
        left_out = all.len() - room;
        all.truncate(room);
    }
    all.sort_by(newest_first);
    kept.extend(all);
    (kept, left_out)
}

/// R26 (G487): what a guarded draw can take as a choice from the published keys. Leaves in `published` the keys the draw's own descriptors
/// bind (`bound`: never left out) and every other key whose version `ready` says the draw is ordered after and whose view is not of one of
/// the draw's own colour `targets` (a draw never samples the image it draws to); returns how many it took out. Every key it takes out holds
/// a layout its image is in (`projectable_keys` kept no other), so the device could select it from the resident key buffer: the caller then
/// projects the keys of the draw instead (`DrawLookupTables::resident`), where the device misses what the draw did not choose.
/// `ready` is asked of unbound keys only, once each.
pub(in crate::gpu::native_frame) fn retain_choosable(
    published: &mut PublishedKeys, targets: &[vk::Image], ready: &mut dyn FnMut(TableVersion) -> bool,
) -> usize {
    let before = published.keys.len();
    published.keys.retain(|entry| {
        entry.bound
            || (entry.view.is_none_or(|(_, info)| !targets.contains(&info.image)) && ready(entry.version))
    });
    before - published.keys.len()
}

impl VersionedTables {
    /// Every current entry whose key is one of `purposes`: its key, version and value, and for a view the history version it was
    /// published against. No order.
    fn published_entries(&self, purposes: &[Purpose]) -> Vec<(Key, TableVersion, Value, Option<VersionId>)> {
        self.current.iter().filter(|(key, _)| purposes.contains(&key.purpose)).map(|(key, entry)| {
            let source = match &entry.proof {
                EntryProof::View(source) => Some(*source),
                EntryProof::Samplers(_) => None,
            };
            (*key, entry.version, entry.value, source)
        }).collect()
    }
}

/// The projectable keys of a registry snapshot, capped (`Table::published_keys` is this over the table's own maps). An entry is dropped,
/// and counted as stale, when the lookup that would carry it could not be made or checked:
/// * the entry is not readable at all (the null slot, or its image is out of the layout its descriptor names): `binding_word` refuses
///   it for every job, so it would only spend a place of the cap;
/// * a view entry whose slot has no view record, no concrete view, or whose published layout flag no longer says what the image's layout
///   says (`Table::prepare_guarded_lookup` refuses the whole lookup for one such entry);
/// * an entry whose value is not the one the CPU's key table holds (`selection_copies` refuses the whole draw for one such entry).
fn projectable_keys(
    entries: Vec<(Key, TableVersion, Value, Option<VersionId>)>,
    slot_meta: &HashMap<Slot, (ViewInfo, vk::ImageLayout)>,
    view_of: &HashMap<Slot, vk::ImageView>,
    layout_now: &dyn Fn(vk::Image) -> vk::ImageLayout,
    shadow: &dyn Fn(&Key) -> Option<Value>,
    bound: &[Key],
    cap: usize,
) -> PublishedKeys {
    let mut stale = 0;
    let mut all = Vec::with_capacity(entries.len());
    for (key, version, value, source) in entries {
        if value.index == 0 || value.layout_ok != 1 {
            continue;
        }
        let view = match source {
            Some(_) => {
                let slot = Slot { binding: value.binding, index: value.index };
                let found = slot_meta.get(&slot).zip(view_of.get(&slot)).filter(|((info, declared), _)| {
                    value.layout_ok == u32::from(layouts_match(*declared, layout_now(info.image), info.aspect))
                });
                match found {
                    Some(((info, _), view)) => Some((*view, *info)),
                    None => {
                        stale += 1;
                        continue;
                    }
                }
            }
            None => None,
        };
        if shadow(&key) != Some(value) {
            stale += 1;
            continue;
        }
        all.push(PublishedKey { key, version, value, source, view, bound: false });
    }
    let (keys, capped) = capped_keys(all, bound, cap);
    PublishedKeys { keys, capped, stale }
}

impl Table {
    /// Every key the table has published and a guarded draw could project, for the image views (`images`: the purposes the GPU resolver
    /// asks, `resolve::IMAGE_PURPOSES`) and the samplers (`samplers`) the draw's jobs ask for: the candidate set of a descriptor the GPU
    /// wrote, which the CPU never decoded. `bound`: the keys the draw's own CPU-decoded descriptors name; they lead the list and the cap
    /// never cuts them. At most `cap` others, newest version first (a guarded draw passes `GUARD_KEY_UNCAPPED`).
    ///
    /// Cost: one pass over the registry's current entries, one over the table's view map, one hash probe of the CPU key table for each
    /// entry that passes, and a partial sort; no allocation beyond the returned lists, no Vulkan call.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(in crate::gpu::native_frame) fn published_keys(
        &mut self, images: bool, samplers: bool, bound: &[Key], cap: usize,
    ) -> PublishedKeys {
        let mut purposes = Vec::with_capacity(4);
        if images {
            purposes.extend([Purpose::SampledReadOnly, Purpose::Sampled, Purpose::DepthRead]);
        }
        if samplers {
            purposes.push(Purpose::Sampler);
        }
        if purposes.is_empty() {
            return PublishedKeys::default();
        }
        let entries = self.versions.published_entries(&purposes);
        let view_of: HashMap<Slot, vk::ImageView> = if images {
            self.views.iter().map(|(&(view, _), &slot)| (slot, view)).collect()
        } else {
            HashMap::new()
        };
        let layouts = LAYOUTS.get_or_init(Default::default).lock();
        let layout_now = |image: vk::Image| layouts.get(&image).copied().unwrap_or(vk::ImageLayout::UNDEFINED);
        let index = KeyIndex { mem: &mut self.shadow };
        let found = projectable_keys(entries, &self.slot_meta, &view_of, &layout_now, &|key: &Key| index.get(key), bound, cap);
        GUARD_KEYS_CAPPED.fetch_add(found.capped as u64, SeqCst);
        GUARD_KEYS_STALE.fetch_add(found.stale as u64, SeqCst);
        found
    }
}

impl Table {
    pub(crate) fn current_version(&self, key: Key) -> Option<TableVersion> {
        self.versions.current(key)
    }

    pub(crate) fn view_source(&self, key: Key, version: TableVersion) -> Option<VersionId> {
        self.versions.view_source(key, version)
    }

    /// The exact paired form selected by Q. I pins the compatible image
    /// version alongside the two sampler slots before recording the lookup.
    pub(crate) fn sampler_pair(&self, key: Key, version: TableVersion) -> Option<&SamplerPair> {
        self.versions.sampler_pair(key, version)
    }

    /// The view/backing owner checks this before destroying a view or freeing
    /// its backing. Only J may advance the completion values for their readers.
    pub(crate) fn retains_version(&self, slot: Slot, source: Option<VersionId>) -> bool {
        self.versions.retains(slot, source)
    }

    pub(crate) fn prepare_lookup(
        &mut self, inputs: &[(Key, TableVersion)], resolver: Batch, consumer: Batch,
    ) -> Result<Vec<u32>, &'static str> {
        self.versions.prepare_lookup(inputs, resolver, consumer)
    }

    /// Every view entry of `inputs` still has its slot's view record, and the image is in the layout the entry says: the checks a guarded
    /// lookup makes before it pins (a refusal here leaves nothing pinned).
    fn check_view_entries(&self, inputs: &[(Key, TableVersion)]) -> Result<(), &'static str> {
        for &(key, version) in inputs {
            let entry = self.versions.exact(key, version).ok_or(VERSION_UNAVAILABLE)?;
            if let EntryProof::View(_) = entry.proof {
                let slot = Slot { binding: entry.value.binding, index: entry.value.index };
                let (info, layout) = self.slot_meta.get(&slot).ok_or(VERSION_UNAVAILABLE)?;
                if entry.value.layout_ok != u32::from(layouts_match(*layout, layout_of(info.image), info.aspect)) {
                    return Err(VERSION_UNAVAILABLE);
                }
            }
        }
        Ok(())
    }

    pub(crate) fn prepare_guarded_lookup(
        &mut self, inputs: &[(Key, TableVersion)], resolver: Operation, consumer: Operation,
    ) -> Result<LookupTable, &'static str> {
        self.check_view_entries(inputs)?;
        self.versions.prepare_guarded_lookup(inputs, resolver, consumer)
    }

    /// The device address and entry count of the key buffer a resident lookup reads, or None where the device gave the buffer no address.
    pub(crate) fn resident_key_table(&self) -> Option<(u64, u32)> {
        let (address, count) = self.key_table();
        (address != 0).then_some((address, count))
    }

    /// The resident lookup of a guarded draw: `prepare_guarded_lookup`'s checks and pins over the resident key buffer (no projection).
    /// `UNAVAILABLE` where the buffer has no address.
    pub(crate) fn prepare_resident_lookup(
        &mut self, inputs: &[(Key, TableVersion)], resolver: Operation, consumer: Operation,
    ) -> Result<LookupTable, &'static str> {
        let keys = self.resident_key_table().ok_or(UNAVAILABLE)?;
        self.check_view_entries(inputs)?;
        self.versions.prepare_resident_lookup(inputs, resolver, consumer, keys)
    }

    /// Brings the resident key buffer up to date in `cb`, in stream order, before a resolver dispatch of the same stream reads it: the
    /// entry writes the CPU queued (`flush_keys`), after a barrier that finishes the stream's earlier resolver reads of the buffer. Records
    /// nothing when nothing is queued. The caller records its own transfer-to-shader barrier before the dispatch (`GuardWrites::record_jobs`).
    pub(crate) fn flush_for_resolver(&mut self, cb: vk::CommandBuffer) {
        if !self.keys_pending() {
            return;
        }
        let war = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_access_mask(vk::AccessFlags2::empty())
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)];
        unsafe { ctx().device.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&war)) };
        self.flush_keys(cb);
    }

    fn create() -> Result<Table, String> {
        if let Some(missing) = crate::gpu::vk::bindless_missing() {
            return Err(format!("{UNAVAILABLE}: {missing}"));
        }
        let c = ctx();
        let versions = VersionedTables::new().map_err(str::to_owned)?;
        // The limits the table's sizes must fit (Vulkan: maxDescriptorSetUpdateAfterBind*, maxPerStageDescriptorUpdateAfterBind*).
        let mut p12 = vk::PhysicalDeviceVulkan12Properties::default();
        {
            let mut all = vk::PhysicalDeviceProperties2::default().push_next(&mut p12);
            unsafe { c.instance.get_physical_device_properties2(c.pdev, &mut all) };
        }
        let (mut sampled, mut storage) = (0u64, 0u64);
        // The texel buffer arrays count toward the sampled and storage image limits (Vulkan: maxPerStageDescriptorSampledImages
        // counts uniform texel buffers, ...StorageImages the storage ones) and are pool sizes of their own types.
        let (mut texel_uniform, mut texel_storage) = (0u64, 0u64);
        let mut slots = Vec::new();
        // The device's own limits size the arrays (`device_table_sizes`), the same counts `layout_shape` states.
        let array_sizes = layout_sizes();
        for b in 0..tr::BINDLESS_BINDINGS {
            let (_, kind) = tr::bindless_binding_shape(b).ok_or("bindless binding shape")?;
            let n = array_sizes[b as usize];
            match kind {
                1 => sampled += u64::from(n),
                2 => storage += u64::from(n),
                _ => {}
            }
            if is_texel_array(b) {
                match kind {
                    1 => texel_uniform += u64::from(n),
                    _ => texel_storage += u64::from(n),
                }
            }
            slots.push(Slots::new(n));
        }
        let samplers = u64::from(tr::BINDLESS_SAMPLER_SLOTS);
        if !indexed_limits(&c.limits, &p12) {
            return Err(format!(
                "{UNAVAILABLE}: limits (sampled images {sampled}, storage images {storage}, samplers {samplers}) past the device's update-after-bind limits"
            ));
        }
        unsafe {
            let flags = TABLE_BINDING_FLAGS;
            let bindings: Vec<_> = table_bindings(&array_sizes).into_iter()
                .map(|(b, ty, n)| vk::DescriptorSetLayoutBinding::default().binding(b).descriptor_type(ty).descriptor_count(n).stage_flags(stages()))
                .collect();
            let binding_flags = vec![flags; bindings.len()];
            let mut bf = vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&binding_flags);
            let layout = c
                .device
                .create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default().flags(TABLE_LAYOUT_FLAGS).bindings(&bindings).push_next(&mut bf),
                    None,
                ).map_err(vk_lost("vkCreateDescriptorSetLayout"))
                .map_err(|e| format!("{UNAVAILABLE}: vkCreateDescriptorSetLayout: {e}"))?;
            let sizes = [
                vk::DescriptorPoolSize { ty: vk::DescriptorType::SAMPLER, descriptor_count: samplers as u32 },
                vk::DescriptorPoolSize { ty: vk::DescriptorType::SAMPLED_IMAGE, descriptor_count: (sampled - texel_uniform) as u32 },
                vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_IMAGE, descriptor_count: (storage - texel_storage) as u32 },
                vk::DescriptorPoolSize { ty: vk::DescriptorType::UNIFORM_TEXEL_BUFFER, descriptor_count: texel_uniform as u32 },
                vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_TEXEL_BUFFER, descriptor_count: texel_storage as u32 },
            ];
            let pool = c
                .device
                .create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().flags(vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND).max_sets(1).pool_sizes(&sizes), None).map_err(vk_lost("vkCreateDescriptorPool"))
                .map_err(|e| format!("{UNAVAILABLE}: vkCreateDescriptorPool: {e}"))?;
            let layouts = [layout];
            let set = c
                .device
                .allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&layouts)).map_err(vk_lost("vkAllocateDescriptorSets"))
                .map_err(|e| format!("{UNAVAILABLE}: vkAllocateDescriptorSets: {e}"))?[0];
            // Slot 0 of the sampler array: a plain sampler (a sampler has no null form).
            let sci = vk::SamplerCreateInfo::default()
                .mag_filter(vk::Filter::NEAREST)
                .min_filter(vk::Filter::NEAREST)
                .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
                .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                .max_lod(0.25)
                .border_color(vk::BorderColor::FLOAT_TRANSPARENT_BLACK);
            let null_sampler = c.device.create_sampler(&sci, None).map_err(vk_lost("vkCreateSampler")).map_err(|e| format!("{UNAVAILABLE}: vkCreateSampler: {e}"))?;
            // The key table: device memory with an address, zeroed by the stream's first flush (no live entry); its shadow is the CPU's.
            let bytes = u64::from(KEY_CAP) * (KEY_ENTRY_DWORDS as u64) * 4;
            let (key_buffer, key_mem, key_addr) = c
                .device_buffer_addressed(bytes, vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST)
                .map_err(|e| format!("{UNAVAILABLE}: key table: {e}"))?;
            let mut t = Table {
                layout,
                pool,
                set,
                slots,
                sizes: array_sizes,
                doomed_views: Vec::new(),
                null_sampler,
                views: HashMap::new(),
                view_layouts: HashMap::new(),
                texels: HashMap::new(),
                texel_features: HashMap::new(),
                samplers: HashMap::new(),
                frame: 0,
                key_buffer,
                key_mem,
                key_addr,
                shadow: vec![0u32; KEY_CAP as usize * KEY_ENTRY_DWORDS],
                dirty: BTreeSet::new(),
                key_version: 0,
                key_cleared: false,
                key_live: 0,
                keys_of: HashMap::new(),
                slot_meta: HashMap::new(),
                by_image: HashMap::new(),
                versions,
                version_retired_slots: Vec::new(),
            };
            t.write_nulls();
            Ok(t)
        }
    }

    /// Element 0 of every array.
    fn write_nulls(&self) {
        let c = ctx();
        let null_image = [vk::DescriptorImageInfo { sampler: vk::Sampler::null(), image_view: vk::ImageView::null(), image_layout: vk::ImageLayout::GENERAL }];
        let null_sampler = [vk::DescriptorImageInfo { sampler: self.null_sampler, image_view: vk::ImageView::null(), image_layout: vk::ImageLayout::UNDEFINED }];
        let null_texel = [vk::BufferView::null()];
        let writes: Vec<vk::WriteDescriptorSet> = (0..tr::BINDLESS_BINDINGS)
            .map(|b| {
                let w = vk::WriteDescriptorSet::default().dst_set(self.set).dst_binding(b).dst_array_element(0);
                if is_texel_array(b) {
                    let ty = if array_kind(b) == Some(ArrayKind::Sampled) { vk::DescriptorType::UNIFORM_TEXEL_BUFFER } else { vk::DescriptorType::STORAGE_TEXEL_BUFFER };
                    return w.descriptor_type(ty).texel_buffer_view(&null_texel);
                }
                match array_kind(b) {
                    Some(ArrayKind::Sampler) => w.descriptor_type(vk::DescriptorType::SAMPLER).image_info(&null_sampler),
                    Some(ArrayKind::Sampled) => w.descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).image_info(&null_image),
                    _ => w.descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&null_image),
                }
            })
            .collect();
        unsafe { c.device.update_descriptor_sets(&writes, &[]) };
    }

    /// The frame `frame` is recorded from now on, and every earlier frame is finished (its fence passed): the slots released
    /// by then are handed out again.
    pub fn frame_start(&mut self, frame: u64) {
        for s in &mut self.slots {
            s.complete(frame.saturating_sub(1));
        }
        self.frame = frame;
    }

    /// A live engine's epochs (`live::Epochs`): the epoch `frame` is recorded from now on. Nothing is completed by it. Texel buffer
    /// views no command has used for a whole epoch are given back when an array of them is more than half used (`evict_idle_texels`).
    pub fn set_frame(&mut self, frame: u64) {
        self.frame = frame;
        self.evict_idle_texels();
    }

    /// Every epoch up to `frame` is finished on every queue: the slots released whose last use was in them are handed out again, and
    /// the texel buffer views taken out whose last use was in them are destroyed.
    pub fn complete_through(&mut self, frame: u64) {
        for s in &mut self.slots {
            s.complete(frame);
        }
        if !self.doomed_views.is_empty() {
            let c = ctx();
            self.doomed_views.retain(|&(view, last)| {
                if last <= frame {
                    unsafe { c.device.destroy_buffer_view(view, None) };
                    false
                } else {
                    true
                }
            });
        }
    }

    /// A texel buffer view is a function of (buffer, offset, range, format) alone: a native engine keeps a cache of them and gives back
    /// what it has not used lately, it does not keep one per range the game ever named. In a live engine a game's typed-buffer reads
    /// name a new (offset, range) as often as a ring moves, and nothing frees the arena's buffers, so without this the arrays of
    /// texel views fill (`bindless_array_full`). Run at each epoch's start; it does nothing until a texel array is more than half used
    /// (a lookup of a map's size and of each array's counts), and then one pass over the texel map. A view not used for two whole
    /// epochs (the grace `live::Epochs` gives a command that read the epoch number just before a flip) is taken out of the map, its
    /// slot released (it returns when every queue has finished the last epoch that used it, `Slots::release`) and its view destroyed
    /// at the same moment (`complete_through`). A view asked for again is made again: one view creation and one descriptor write.
    pub fn evict_idle_texels(&mut self) {
        if self.texels.is_empty() || !self.texel_pressure() {
            return;
        }
        let now = self.frame;
        let idle: Vec<_> = self
            .texels
            .iter()
            .filter(|(_, (_, s))| {
                texel_idle(self.slots[s.binding as usize].last_used(s.index), now) && !self.retains_version(*s, None)
            })
            .map(|(k, _)| *k)
            .collect();
        for k in idle {
            if let Some((view, slot)) = self.texels.remove(&k) {
                let last = self.slots[slot.binding as usize].last_used(slot.index);
                self.slots[slot.binding as usize].release(slot.index);
                self.doomed_views.push((view, last));
            }
        }
    }

    /// Whether any texel array has more than half of its slots in use.
    fn texel_pressure(&self) -> bool {
        (0..tr::BINDLESS_BINDINGS).filter(|&b| is_texel_array(b)).any(|b| {
            let s = &self.slots[b as usize];
            texel_pressure_of(s.live(), self.sizes[b as usize])
        })
    }

    pub fn frame(&self) -> u64 {
        self.frame
    }

    fn keys_mut(&mut self) -> KeyIndex<'_> {
        KeyIndex { mem: &mut self.shadow }
    }

    /// The key table buffer's device address (0 without buffer addresses) and its entry count.
    pub fn key_table(&self) -> (u64, u32) {
        (self.key_addr, KEY_CAP)
    }

    /// Records the entry writes the CPU queued since the last flush, into `cb` and in stream order: the first flush zeroes the
    /// buffer, then each run of adjacent changed entries is one `vkCmdUpdateBuffer` (at most 65536 bytes). The caller's barrier
    /// (transfer write to the resolver's shader read) follows. Nothing is recorded when nothing changed.
    pub fn flush_keys(&mut self, cb: vk::CommandBuffer) {
        let c = ctx();
        let entry_bytes = (KEY_ENTRY_DWORDS * 4) as u64;
        if !self.key_cleared {
            self.key_cleared = true;
            let bytes = u64::from(KEY_CAP) * entry_bytes;
            let mb = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
                .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)];
            unsafe {
                c.device.cmd_fill_buffer(cb, self.key_buffer, 0, bytes, 0);
                c.device.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&mb));
            }
        }
        if self.dirty.is_empty() {
            return;
        }
        let per_call = 65536 / entry_bytes as u32;
        let dirty: Vec<u32> = std::mem::take(&mut self.dirty).into_iter().collect();
        let mut i = 0;
        while i < dirty.len() {
            let first = dirty[i];
            let mut n = 1u32;
            while i + (n as usize) < dirty.len() && dirty[i + n as usize] == first + n && n < per_call {
                n += 1;
            }
            let o = first as usize * KEY_ENTRY_DWORDS;
            let words = &self.shadow[o..o + n as usize * KEY_ENTRY_DWORDS];
            let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            unsafe { c.device.cmd_update_buffer(cb, self.key_buffer, u64::from(first) * entry_bytes, &bytes) };
            i += n as usize;
        }
    }

    /// The version of the key table's CPU copy: another number after each change of an entry.
    pub fn key_version(&self) -> u64 {
        self.key_version
    }

    /// Whether entry writes are queued (or the buffer is not zeroed yet): `flush_keys` would record something.
    pub fn keys_pending(&self) -> bool {
        !self.key_cleared || !self.dirty.is_empty()
    }

    /// Test: an entry written as the CPU's decode would have written it.
    #[cfg(test)]
    pub fn test_key(&mut self, key: Key, value: Value) {
        let mut live = self.key_live;
        let pos = self.keys_mut().insert(&key, value, &mut live).unwrap();
        self.key_live = live;
        self.dirty.insert(pos);
        self.key_version += 1;
    }

    /// The image `image` is now in `layout`: each entry of its slots is `layout_ok` exactly when its descriptor names that layout.
    fn layout_event(&mut self, image: vk::Image, layout: vk::ImageLayout) {
        let slots = self.by_image.get(&image).cloned().unwrap_or_default();
        for slot in slots {
            let Some((info, declared)) = self.slot_meta.get(&slot) else { continue };
            let ok = layouts_match(*declared, layout, info.aspect);
            self.set_layout_ok(slot, u32::from(ok));
        }
    }

    fn set_layout_ok(&mut self, slot: Slot, ok: u32) {
        for key in self.keys_of.get(&slot).cloned().unwrap_or_default() {
            let Some(pos) = self.keys_mut().find(&key) else { continue };
            let o = pos as usize * KEY_ENTRY_DWORDS + LAYOUT_OK;
            if self.shadow[o] != ok && self.keys_mut().is_slot_at(pos, slot) {
                self.shadow[o] = ok;
                self.dirty.insert(pos);
                self.key_version += 1;
            }
        }
    }

    /// The view and layout of an image slot (None for a sampler's).
    pub fn slot_view(&self, binding: u32, index: u32) -> Option<ViewInfo> {
        self.slot_meta.get(&Slot { binding, index }).map(|m| m.0)
    }

    pub(super) fn published_views(&self) -> HashMap<(u32, u32), PublishedView> {
        let Some(layouts) = LAYOUTS.get() else { return HashMap::new() };
        let layouts = layouts.lock();
        self.views.iter().filter_map(|(&(view, declared), slot)| {
            let (info, _) = self.slot_meta.get(slot)?;
            let actual = *layouts.get(&info.image)?;
            Some(((slot.binding, slot.index), PublishedView {
                view, image: info.image, declared, actual,
                layout_ok: layouts_match(declared, actual, info.aspect),
            }))
        }).collect()
    }

    /// Every image slot's view (the replay's snapshot for the strict check).
    pub fn slot_views(&self) -> Vec<(Slot, ViewInfo)> {
        self.slot_meta.iter().map(|(s, m)| (*s, m.0)).collect()
    }

    /// The slot of a sampled view in `layout`, made at the first request: the descriptor is written (the view is used
    /// as `layout` says), and the frame counts as a use. `key`: the T# words the CPU's decode made the view from; its entry
    /// is written once.
    pub fn sampled(&mut self, view: vk::ImageView, layout: vk::ImageLayout, binding: u32, key: Option<Key>) -> Result<Slot, &'static str> {
        self.image(view, layout, binding, ArrayKind::Sampled, key)
    }

    /// The slot of a storage view (its layout is GENERAL).
    pub fn storage(&mut self, view: vk::ImageView, binding: u32, key: Option<Key>) -> Result<Slot, &'static str> {
        self.image(view, vk::ImageLayout::GENERAL, binding, ArrayKind::Storage, key)
    }

    fn image(&mut self, view: vk::ImageView, layout: vk::ImageLayout, binding: u32, kind: ArrayKind, key: Option<Key>) -> Result<Slot, &'static str> {
        if array_kind(binding) != Some(kind) {
            return Err(KIND_UNSUPPORTED);
        }
        let frame = self.frame;
        let slot = match self.views.get(&(view, layout)).copied() {
            Some(s) => {
                self.slots[s.binding as usize].used(s.index, frame);
                s
            }
            None => {
                let index = self.slots[binding as usize].alloc(frame).ok_or(ARRAY_FULL)?;
                let s = Slot { binding, index };
                let info = [vk::DescriptorImageInfo { sampler: vk::Sampler::null(), image_view: view, image_layout: layout }];
                let ty = if kind == ArrayKind::Sampled { vk::DescriptorType::SAMPLED_IMAGE } else { vk::DescriptorType::STORAGE_IMAGE };
                let w = [vk::WriteDescriptorSet::default().dst_set(self.set).dst_binding(binding).dst_array_element(index).descriptor_type(ty).image_info(&info)];
                unsafe { ctx().device.update_descriptor_sets(&w, &[]) };
                self.views.insert((view, layout), s);
                self.view_layouts.entry(view).or_default().push(layout);
                if let Some(info) = view_info(view) {
                    self.slot_meta.insert(s, (info, layout));
                    self.by_image.entry(info.image).or_default().push(s);
                }
                s
            }
        };
        if let Some(key) = key {
            if self.key(slot, key)? {
                // A sampled read of this T# through a descriptor a shader wrote finds the entry by the T# words, in whichever layout
                // the image is in then: a view that can be read in `SHADER_READ_ONLY_OPTIMAL` or in `GENERAL` (a shader wrote it
                // since) has a slot and an entry for each, made here once, with the view (the GPU resolver takes the one whose image
                // is in its layout). A twin the table has no room for is only absent: the lookup then refuses by name, as before.
                if let Some((layout, purpose)) = sampled_twin(layout, key.purpose).filter(|_| kind == ArrayKind::Sampled) {
                    let _ = self.image(view, layout, binding, kind, Some(Key { words: key.words, purpose }));
                }
            }
        }
        Ok(slot)
    }

    /// The slot of a texel buffer view of `range` bytes at `offset` of `buffer` in `format`, made at the first request (the view is
    /// created and its descriptor written, update after bind); a request for a view already made is a hash lookup. `binding`: the
    /// texel array of the view's class (`BINDLESS_DIM_TEXEL`), sampled or storage. The buffer needs the matching texel buffer usage
    /// (the arena's buffers have both). The views live as long as the arena's buffers (`drop_texel_views`).
    pub fn texel(&mut self, buffer: vk::Buffer, offset: u64, range: u64, format: vk::Format, binding: u32) -> Result<Slot, &'static str> {
        self.texel_evaluated(buffer, offset, range, format, binding, &mut Evaluation::off())
    }

    #[inline(always)]
    fn cached_texel_slot<P: EvaluationPolicy>(
        &mut self, buffer: vk::Buffer, offset: u64, range: u64, format: vk::Format, binding: u32,
        evaluation: &mut Evaluation<'_, P>,
    ) -> Option<Slot> {
        match self.texels.get(&(buffer, offset, range, format, binding)).copied() {
            Some((_, slot)) => {
                self.slots[slot.binding as usize].used(slot.index, self.frame);
                rdna::decide!(P, evaluation, "binding.texel_register.cached", Some(slot))
            }
            None => None,
        }
    }

    #[inline]
    pub(super) fn texel_evaluated<P: EvaluationPolicy>(
        &mut self, buffer: vk::Buffer, offset: u64, range: u64, format: vk::Format, binding: u32,
        evaluation: &mut Evaluation<'_, P>,
    ) -> Result<Slot, &'static str> {
        if !texel_kind_matches(binding, None) {
            return Err(KIND_UNSUPPORTED);
        }
        // A zero-element view is represented by slot 0, and callers must
        // already supply a finite element-sized range (VUID range-00928).
        if !texel_registration_range_fits(offset, range) {
            return adopt_texel_slot(Err(super::fmtbuf::refusal::TEXEL_RANGE_OVER_LIMIT), evaluation);
        }
        let frame = self.frame;
        if let Some(slot) = self.cached_texel_slot(buffer, offset, range, format, binding, evaluation) {
            return adopt_texel_slot(Ok(slot), evaluation);
        }
        let c = ctx();
        // The view serves one binding kind: a sampled texel array reads it as a uniform texel buffer, a storage one as a storage
        // texel buffer. The arena's buffers have both usages, and a view takes the buffer's usage unless it names its own:
        // VUID-VkBufferViewCreateInfo-format-08779 "If the buffer view usage contains VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT,
        // then format features of format must contain VK_FORMAT_FEATURE_STORAGE_TEXEL_BUFFER_BIT" (and the uniform one the same),
        // so the view names the one usage it is used for (`VkBufferUsageFlags2CreateInfo`, VK_KHR_maintenance5), and a format that
        // does not support that usage is refused by name (Vulkan, "Format Features": bufferFeatures).
        let sampled = array_kind(binding) == Some(ArrayKind::Sampled);
        let (usage, feature) = if sampled {
            (vk::BufferUsageFlags2KHR::UNIFORM_TEXEL_BUFFER, vk::FormatFeatureFlags::UNIFORM_TEXEL_BUFFER)
        } else {
            (vk::BufferUsageFlags2KHR::STORAGE_TEXEL_BUFFER, vk::FormatFeatureFlags::STORAGE_TEXEL_BUFFER)
        };
        let features = self.texel_features.entry(format).or_insert_with(|| unsafe { c.instance.get_physical_device_format_properties(c.pdev, format) }.buffer_features);
        if !features.contains(feature) {
            crate::info!("bindless texel view refused: {format:?} binding {binding} (sampled {sampled}) needs {feature:?}, the card's buffer features {features:?}");
            return adopt_texel_slot(Err(TEXEL_FORMAT_UNSUPPORTED), evaluation);
        }
        // Without maintenance5 the view has the buffer's usage (both): refused unless the format serves both.
        if !features.contains(texel_features_for(c.maintenance5, feature)) {
            crate::info!("bindless texel view refused: {format:?} binding {binding}: no maintenance5 and the card's buffer features {features:?} lack one of the two texel usages");
            return adopt_texel_slot(Err(TEXEL_FORMAT_UNSUPPORTED), evaluation);
        }
        let mut view_usage = vk::BufferUsageFlags2CreateInfoKHR::default().usage(usage);
        let mut info = vk::BufferViewCreateInfo::default().buffer(buffer).format(format).offset(offset).range(range);
        if c.maintenance5 {
            info = info.push_next(&mut view_usage);
        }
        let create = || unsafe { c.device.create_buffer_view(&info, None).map_err(vk_lost("vkCreateBufferView")) };
        #[cfg(test)]
        let create = || crate::gpu::vk::test_failure::take(crate::gpu::vk::test_failure::Call::BufferView(format)).map_or_else(create, Err);
        let (view, index) = match finish_texel_registration(
            create(), || self.slots[binding as usize].alloc(frame),
            |view| unsafe { c.device.destroy_buffer_view(view, None) },
            evaluation,
        ) {
            Ok(registered) => registered,
            Err(name) => return adopt_texel_slot(Err(name), evaluation),
        };
        let s = Slot { binding, index };
        let ty = if array_kind(binding) == Some(ArrayKind::Sampled) { vk::DescriptorType::UNIFORM_TEXEL_BUFFER } else { vk::DescriptorType::STORAGE_TEXEL_BUFFER };
        let views = [view];
        let w = [vk::WriteDescriptorSet::default().dst_set(self.set).dst_binding(binding).dst_array_element(index).descriptor_type(ty).texel_buffer_view(&views)];
        unsafe { c.device.update_descriptor_sets(&w, &[]) };
        self.texels.insert((buffer, offset, range, format, binding), (view, s));
        adopt_texel_slot(Ok(s), evaluation)
    }

    /// Every texel buffer view is gone: the arena's buffers were freed (the caller has waited for the device). Slots return to
    /// their arrays, the views are destroyed.
    pub fn drop_texel_views(&mut self) {
        let c = ctx();
        for (_, (view, slot)) in self.texels.drain() {
            self.slots[slot.binding as usize].release(slot.index);
            unsafe { c.device.destroy_buffer_view(view, None) };
        }
        for (view, _) in self.doomed_views.drain(..) {
            unsafe { c.device.destroy_buffer_view(view, None) };
        }
    }

    /// The slot of a sampler.
    pub fn sampler(&mut self, sampler: vk::Sampler, key: Option<Key>) -> Result<Slot, &'static str> {
        let frame = self.frame;
        let slot = match self.samplers.get(&sampler).copied() {
            Some(s) => {
                self.slots[s.binding as usize].used(s.index, frame);
                s
            }
            None => {
                let index = self.slots[tr::BINDLESS_SAMPLERS as usize].alloc(frame).ok_or(ARRAY_FULL)?;
                let s = Slot { binding: tr::BINDLESS_SAMPLERS, index };
                let info = [vk::DescriptorImageInfo { sampler, image_view: vk::ImageView::null(), image_layout: vk::ImageLayout::UNDEFINED }];
                let w = [vk::WriteDescriptorSet::default().dst_set(self.set).dst_binding(tr::BINDLESS_SAMPLERS).dst_array_element(index).descriptor_type(vk::DescriptorType::SAMPLER).image_info(&info)];
                unsafe { ctx().device.update_descriptor_sets(&w, &[]) };
                self.samplers.insert(sampler, s);
                s
            }
        };
        if let Some(key) = key {
            self.key(slot, key)?;
        }
        Ok(slot)
    }

    /// The slot already made for a view, counted as a use of this frame.
    pub fn slot_of_view(&mut self, view: vk::ImageView, layout: vk::ImageLayout) -> Option<Slot> {
        let s = self.views.get(&(view, layout)).copied()?;
        let frame = self.frame;
        self.slots[s.binding as usize].used(s.index, frame);
        Some(s)
    }

    /// The slot already made for a sampler, counted as a use of this frame.
    pub fn slot_of_sampler(&mut self, sampler: vk::Sampler) -> Option<Slot> {
        let s = self.samplers.get(&sampler).copied()?;
        let frame = self.frame;
        self.slots[s.binding as usize].used(s.index, frame);
        Some(s)
    }

    /// Writes the entry of `key` for `slot`; Ok(false) when the slot had it already.
    fn key(&mut self, slot: Slot, key: Key) -> Result<bool, &'static str> {
        if self.keys_of.get(&slot).is_some_and(|k| k.contains(&key)) {
            return Ok(false);
        }
        let (dim, class) = array_dim_class(slot.binding).unwrap_or((0, 0));
        // An image entry is `layout_ok` when its image is in its descriptor's layout now; a slot of a view the image store did not
        // name (no image to track) is not ok, so a GPU lookup refuses it by name rather than read it in an unknown layout.
        let layout_ok = match self.slot_meta.get(&slot) {
            Some((info, layout)) => u32::from(layouts_match(*layout, layout_of(info.image), info.aspect)),
            None => u32::from(slot.binding == tr::BINDLESS_SAMPLERS),
        };
        let value = Value { index: slot.index, dim, class, binding: slot.binding, layout_ok };
        let mut live = self.key_live;
        let pos = self.keys_mut().insert(&key, value, &mut live)?;
        self.dirty.insert(pos);
        self.key_version += 1;
        self.key_live = live;
        self.keys_of.entry(slot).or_default().push(key);
        Ok(true)
    }

    /// A view is retired or destroyed. Its slots and keys are removed before the last frame's fence
    /// permits slot reuse. Vulkan's "Descriptor Set Allocation" says "Descriptors also become undefined
    /// if the underlying resource or view object is destroyed." Partially bound arrays permit undefined
    /// elements while they are unused. A new owner writes the element before using it.
    pub fn release_view(&mut self, view: vk::ImageView) {
        for layout in self.view_layouts.remove(&view).unwrap_or_default() {
            if let Some(slot) = self.views.remove(&(view, layout)) {
                self.drop_slot(slot);
            }
        }
    }

    fn release_image(&mut self, image: vk::Image) {
        // Destroying the views normally drains this index. Recover any remaining registrations
        // here without adding a slot-to-view index to descriptor allocation.
        if self.by_image.remove(&image).is_none() {
            return;
        }
        let views: Vec<_> = self.views.iter()
            .filter_map(|(&(view, _), slot)| self.slot_meta.get(slot).filter(|m| m.0.image == image).map(|_| view))
            .collect();
        for view in views {
            self.release_view(view);
            forget_view(view);
        }
    }

    fn drop_slot(&mut self, slot: Slot) {
        for key in self.keys_of.remove(&slot).unwrap_or_default() {
            let mut keys = self.keys_mut();
            if let Some(pos) = keys.find(&key).filter(|&pos| keys.is_slot_at(pos, slot)) {
                keys.remove_at(pos);
                self.key_live -= 1;
                self.dirty.insert(pos);
                self.key_version += 1;
            }
        }
        if let Some((info, _)) = self.slot_meta.remove(&slot) {
            if let Some(v) = self.by_image.get_mut(&info.image) {
                v.retain(|s| *s != slot);
                if v.is_empty() {
                    self.by_image.remove(&info.image);
                }
            }
        }
        if self.retains_version(slot, None) {
            self.version_retired_slots.push(slot);
        } else {
            self.slots[slot.binding as usize].release(slot.index);
        }
    }

    /// Slots of an array that are handed out and not released.
    pub fn live(&self, binding: u32) -> u32 {
        self.slots.get(binding as usize).map_or(0, Slots::live)
    }

    pub fn key_value(&mut self, key: &Key) -> Option<Value> {
        self.keys_mut().get(key)
    }

    /// The CPU's lookup of a key, as the resolver kernel does it: the shadow (what the device holds once flushed).
    pub fn shadow_find(&mut self, key: &Key) -> Option<u32> {
        self.keys_mut().find(key)
    }

    pub fn key_count(&self) -> u32 {
        self.key_live
    }

    #[cfg(test)]
    pub(super) fn assert_unregistered(&self, image: vk::Image, view: vk::ImageView) {
        assert!(!self.by_image.contains_key(&image), "image reverse index");
        assert!(!self.view_layouts.contains_key(&view), "view reverse index");
        assert!(self.views.keys().all(|&(v, _)| v != view), "view slot");
        assert!(self.slot_meta.values().all(|m| m.0.image != image), "slot metadata");
        assert!(view_info(view).is_none(), "view metadata");
        assert!(LAYOUTS.get().is_none_or(|layouts| !layouts.lock().contains_key(&image)), "image layout");
    }

    /// One line on what the table holds: slots in use per kind of array, and the keys.
    pub fn note(&self) -> String {
        let (mut sampled, mut storage) = (0, 0);
        for b in 0..tr::BINDLESS_BINDINGS {
            match array_kind(b) {
                Some(ArrayKind::Sampled) => sampled += self.live(b),
                Some(ArrayKind::Storage) => storage += self.live(b),
                Some(ArrayKind::Sampler) | None => {}
            }
        }
        format!("bindless table: {sampled} sampled image, {storage} storage image and {} sampler slots in use, {} keys", self.live(tr::BINDLESS_SAMPLERS), self.key_live)
    }

    /// The arrays that were ever used, one entry each: `b<binding>:<kind>[<size>] live <n> peak <n> full <n>` (kind: sampler, a sampled or
    /// storage image array by its (view dimension, numeric class), or `texel` for the arrays of buffer views). The arrays a boot filled
    /// (`full` above 0) come first. The live status row prints it, so a refused `bindless_array_full` names its array.
    pub fn arrays_note(&self) -> String {
        let mut rows: Vec<(u64, u32, String)> = Vec::new();
        for b in 0..tr::BINDLESS_BINDINGS {
            let (size, live, peak, full) = self.slots[b as usize].stats();
            if peak == 0 && full == 0 {
                continue;
            }
            let kind = match (array_kind(b), array_dim_class(b)) {
                (Some(ArrayKind::Sampler), _) => "sampler".to_string(),
                (Some(k), Some((dim, class))) if dim == tr::BINDLESS_DIM_TEXEL => format!("texel_{}_c{class}", if k == ArrayKind::Sampled { "sampled" } else { "storage" }),
                (Some(k), Some((dim, class))) => format!("{}_d{dim}_c{class}", if k == ArrayKind::Sampled { "sampled" } else { "storage" }),
                _ => "?".to_string(),
            };
            rows.push((full, peak, format!("b{b}:{kind}[{size}] live {live} peak {peak} full {full}")));
        }
        rows.sort_by(|a, b| b.0.cmp(&a.0).then(b.1.cmp(&a.1)));
        let waiting = self.doomed_views.len();
        format!("bindless arrays: {}; texel views waiting to be destroyed {waiting}", rows.into_iter().map(|r| r.2).collect::<Vec<_>>().join(", "))
    }
}

impl DescriptorTables for Table {
    fn publish_changes(&mut self, owner: Operation, changes: &[TableChange]) -> Result<TableVersion, &'static str> {
        for change in changes {
            match change {
                TableChange::View { value, .. } => {
                    if !self.slot_meta.contains_key(&Slot { binding: value.binding, index: value.index }) {
                        return Err("desc_gpu_image_unregistered");
                    }
                }
                TableChange::Samplers(pair) => {
                    let compare = match pair.comparison {
                        Comparison::Native(value) | Comparison::Prepared { sampler: value, .. } => value,
                    };
                    let next = self.slots[tr::BINDLESS_SAMPLERS as usize].next;
                    if [pair.ordinary, compare].iter().any(|value| value.index == 0 || value.index >= next) {
                        return Err("desc_gpu_sampler_unregistered");
                    }
                }
                TableChange::RemoveView(_) | TableChange::RemoveSamplers { .. } => {}
            }
        }
        self.versions.publish_changes(owner, changes)
    }

    fn pin(&mut self, key: Key, version: TableVersion, until: Batch) -> Result<(), &'static str> {
        self.versions.pin(key, version, until)
    }

    fn completed(&mut self, signal: Batch) -> Result<(), &'static str> {
        self.versions.completed(signal)?;
        self.version_retired_slots.retain(|&slot| {
            if self.versions.retains(slot, None) {
                true
            } else {
                self.slots[slot.binding as usize].release(slot.index);
                false
            }
        });
        Ok(())
    }
}

/// The table's line for the replay's note, when a bindless program has made the table.
pub fn note() -> Option<String> {
    existing().map(|t| t.note())
}

/// The table's per-array line (`Table::arrays_note`), when a bindless program has made the table.
pub fn arrays_note() -> Option<String> {
    existing().map(|t| t.arrays_note())
}

#[cfg(test)]
mod destroy_audit;

#[cfg(test)]
mod tests {
    use super::*;

    /// A noted view is held under its serial until forgotten; its handle noted again for another view is a new record, and each
    /// stop counts as a withdrawal. Other tests may note views concurrently, so counts are compared only as increases.
    #[test]
    fn a_forgotten_or_renoted_view_handle_is_withdrawn_and_renumbered() {
        use ash::vk::Handle;
        let (view, other) = (vk::ImageView::from_raw(0x0B87_0001), vk::ImageView::from_raw(0x0B87_0002));
        let info = |base| ViewInfo { image: vk::Image::from_raw(0x0B87_1000), base, levels: (0, 1), layers: (0, 1), aspect: 1, volume: false };
        assert_eq!(view_record(view), None);
        note_view(view, info(0x4_0000));
        note_view(other, info(0x6_0000));
        let (first, serial) = view_record(view).unwrap();
        assert_eq!((first.base, view_info(view).map(|v| v.base)), (0x4_0000, Some(0x4_0000)));
        let count = views_withdrawn();
        // The handle reused for a view over another surface: a new record and serial, and a withdrawal of the old one.
        note_view(view, info(0x5_0000));
        let (second, again) = view_record(view).unwrap();
        assert_eq!(second.base, 0x5_0000);
        assert!(again > serial);
        assert!(views_withdrawn() > count);
        let count = views_withdrawn();
        forget_view(view);
        assert_eq!(view_record(view), None);
        assert!(views_withdrawn() > count);
        // Control: forgetting a view never noted, or forgetting it twice, leaves the other view's record as it was.
        let kept = view_record(other).unwrap();
        forget_view(vk::ImageView::from_raw(0x0B87_0003));
        forget_view(view);
        assert_eq!(view_record(other), Some(kept));
        forget_view(other);
    }

    /// A descriptor made for a depth-stencil read-only layout stays valid while the image is in the split layout that keeps the
    /// viewed aspect read-only (Vulkan, "Image Layouts"); it is not valid for the other aspect's split layout or an attachment.
    #[test]
    fn a_depth_stencil_read_descriptor_matches_the_split_layout_of_its_own_aspect_only() {
        use vk::ImageLayout as L;
        let (d, s) = (vk::ImageAspectFlags::DEPTH.as_raw(), vk::ImageAspectFlags::STENCIL.as_raw());
        assert!(layouts_match(L::DEPTH_STENCIL_READ_ONLY_OPTIMAL, L::DEPTH_STENCIL_READ_ONLY_OPTIMAL, d));
        assert!(layouts_match(L::DEPTH_STENCIL_READ_ONLY_OPTIMAL, L::DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL, d), "depth view, stencil written");
        assert!(layouts_match(L::DEPTH_STENCIL_READ_ONLY_OPTIMAL, L::DEPTH_ATTACHMENT_STENCIL_READ_ONLY_OPTIMAL, s), "stencil view, depth written");
        assert!(!layouts_match(L::DEPTH_STENCIL_READ_ONLY_OPTIMAL, L::DEPTH_ATTACHMENT_STENCIL_READ_ONLY_OPTIMAL, d), "the viewed depth is written");
        assert!(!layouts_match(L::DEPTH_STENCIL_READ_ONLY_OPTIMAL, L::DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL, s), "the viewed stencil is written");
        assert!(!layouts_match(L::DEPTH_STENCIL_READ_ONLY_OPTIMAL, L::DEPTH_STENCIL_ATTACHMENT_OPTIMAL, d));
        assert!(!layouts_match(L::DEPTH_STENCIL_READ_ONLY_OPTIMAL, L::DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL, d | s), "a view of both aspects needs both read-only");
    }

    /// A read-only sampled view and a `GENERAL` one are twins: each is the other's other layout; a depth read and anything else has none.
    #[test]
    fn a_sampled_color_view_has_a_slot_in_each_layout_it_can_be_read_in() {
        use vk::ImageLayout as L;
        assert_eq!(sampled_twin(L::SHADER_READ_ONLY_OPTIMAL, Purpose::SampledReadOnly), Some((L::GENERAL, Purpose::Sampled)));
        assert_eq!(sampled_twin(L::GENERAL, Purpose::Sampled), Some((L::SHADER_READ_ONLY_OPTIMAL, Purpose::SampledReadOnly)));
        assert_eq!(sampled_twin(L::DEPTH_STENCIL_READ_ONLY_OPTIMAL, Purpose::DepthRead), None);
        assert_eq!(sampled_twin(L::GENERAL, Purpose::Storage), None);
    }

    /// The same S# under two border colour mappings is two sampler keys (two sampler objects); no mapping is the plain key.
    #[test]
    fn a_sampler_key_names_its_border_mapping() {
        let s = [1, 2, 3, 4];
        let plain = Key::ssharp(&s, false, None);
        assert_ne!(plain, Key::ssharp(&s, false, Some((0x3a4, false))));
        assert_ne!(Key::ssharp(&s, false, Some((0x3a4, false))), Key::ssharp(&s, false, Some((0x3a4, true))));
        assert_ne!(Key::ssharp(&s, false, Some((0x3a4, false))), Key::ssharp(&s, false, Some((0x3a5, false))));
        assert_eq!(plain, Key::ssharp(&s, false, None));
    }

    #[test]
    fn a_slot_is_not_handed_out_before_the_fence_of_its_last_frame() {
        let mut s = Slots::new(8);
        let a = s.alloc(1).unwrap();
        let b = s.alloc(1).unwrap();
        assert_ne!(a, 0);
        assert_ne!(a, b);
        // `a` is used by frame 3, then released while frame 3 is recorded.
        s.used(a, 3);
        s.release(a);
        // Frames up to 2 finished: `a` is still pending, a new slot is a fresh one.
        s.complete(2);
        let c = s.alloc(4).unwrap();
        assert!(c != a && c != b, "slot {a} handed out again while frame 3 may still use it");
        // Frame 3 finished: now it may be reused.
        s.complete(3);
        assert_eq!(s.alloc(5), Some(a));
    }

    #[test]
    fn released_twice_or_never_used_is_safe_and_the_null_slot_is_never_handed_out() {
        let mut s = Slots::new(3);
        let a = s.alloc(7).unwrap();
        s.release(a);
        s.release(a);
        s.release(0);
        s.complete(7);
        // Slots 1 and 2 exist (size 3: slot 0 is the null): `a` once, then the other.
        let first = s.alloc(8).unwrap();
        let second = s.alloc(8).unwrap();
        assert_eq!(first, a);
        assert!(second != 0 && second != first);
        assert_eq!(s.alloc(8), None);
    }

    #[test]
    fn a_use_after_the_release_request_keeps_the_slot_until_that_frame_is_done() {
        let mut s = Slots::new(8);
        let a = s.alloc(1).unwrap();
        s.release(a);
        // (the slot's last use is the creating frame, 1)
        s.complete(0);
        assert_ne!(s.alloc(2), Some(a));
        s.complete(1);
        assert_eq!(s.alloc(3), Some(a));
    }

    fn key(n: u32) -> Key {
        Key::tsharp(&[n, n ^ 7, 3, 4, 5, 6, 7, 8], Purpose::Sampled)
    }

    fn value(n: u32) -> Value {
        Value { index: n, dim: 0, class: 0, binding: 1, layout_ok: 1 }
    }

    #[test]
    fn the_array_view_of_a_2d_t_has_a_key_of_its_own() {
        let mut mem = vec![0u32; 64 * KEY_ENTRY_DWORDS];
        let mut live = 0;
        let mut t = KeyIndex { mem: &mut mem };
        let words = key(5).words;
        for (plain, array) in [(Purpose::Sampled, Purpose::SampledArray), (Purpose::SampledReadOnly, Purpose::SampledReadOnlyArray), (Purpose::DepthRead, Purpose::DepthReadArray), (Purpose::Storage, Purpose::StorageArray)] {
            assert_eq!(plain.array_of(), array);
            t.insert(&Key::tsharp(&words, plain), value(1), &mut live).unwrap();
            t.insert(&Key::tsharp(&words, array), value(2), &mut live).unwrap();
            assert_eq!((t.get(&Key::tsharp(&words, plain)), t.get(&Key::tsharp(&words, array))), (Some(value(1)), Some(value(2))));
            // The GPU resolver asks the plain purposes only.
            assert!(!super::super::resolve::IMAGE_PURPOSES.contains(&(array as u8)));
        }
        assert_eq!(live, 8);
    }

    /// A T# read in three forms of one draw has three keys: the plain purpose, the array purpose and the third family's. The third family has a purpose for every
    /// purpose the array family has, with its own sRGB and UNORM forms, and none of the keys of the three families meet.
    #[test]
    fn the_third_view_of_a_t_has_a_key_of_its_own_and_every_family_is_told_apart() {
        let mut mem = vec![0u32; 256 * KEY_ENTRY_DWORDS];
        let mut live = 0;
        let mut t = KeyIndex { mem: &mut mem };
        let words = key(5).words;
        let plains = [Purpose::Sampled, Purpose::SampledReadOnly, Purpose::DepthRead, Purpose::Storage, Purpose::SampledLoop];
        let thirds = [Purpose::SampledThird, Purpose::SampledReadOnlyThird, Purpose::DepthReadThird, Purpose::StorageThird, Purpose::SampledLoopThird];
        let mut all = Vec::new();
        for (plain, third) in plains.into_iter().zip(thirds) {
            assert_eq!((plain.third_of(), plain.form_of(0), plain.form_of(1), plain.form_of(2), plain.form_of(3)), (third, Some(plain), Some(plain.array_of()), Some(third), None));
            assert!(![plain, plain.array_of()].contains(&third));
            // The GPU resolver asks the plain purposes only.
            assert!(!super::super::resolve::IMAGE_PURPOSES.contains(&(third as u8)));
            all.extend([plain, plain.array_of(), third]);
        }
        // The sRGB and UNORM forms of the sampled purposes, in the third family as in the first two.
        let sampled = [Purpose::Sampled, Purpose::SampledReadOnly, Purpose::SampledLoop];
        for plain in sampled {
            for family in [plain, plain.array_of(), plain.third_of()] {
                all.push(family.srgb_of());
                assert_ne!(family.srgb_of(), family);
            }
        }
        for plain in [Purpose::Sampled, Purpose::SampledReadOnly] {
            for family in [plain, plain.array_of(), plain.third_of()] {
                all.push(family.unorm_of());
                assert_ne!(family.unorm_of(), family);
            }
        }
        // Every purpose is its own key of the one T#.
        all.sort_by_key(|p| *p as u8);
        all.dedup();
        for (i, &purpose) in all.iter().enumerate() {
            t.insert(&Key::tsharp(&words, purpose), value(i as u32 + 1), &mut live).unwrap();
        }
        assert_eq!(live as usize, all.len());
        for (i, &purpose) in all.iter().enumerate() {
            assert_eq!(t.get(&Key::tsharp(&words, purpose)), Some(value(i as u32 + 1)), "{purpose:?}");
        }
        // The purposes of the three families that name a view are in the image arrays of their kind, and no sampler has a form.
        for &purpose in &all {
            let want = if matches!(purpose, Purpose::Storage | Purpose::StorageArray | Purpose::StorageThird) { ArrayKind::Storage } else { ArrayKind::Sampled };
            assert_eq!(view_array_kind(purpose), Some(want), "{purpose:?}");
        }
        assert_eq!((view_array_kind(Purpose::Sampler), view_array_kind(Purpose::CompareSampler)), (None, None));
        assert_eq!((Purpose::Sampler.form_of(1), Purpose::Sampler.form_of(2), Purpose::CompareSampler.form_of(2)), (None, None, None));
        // Must change nothing: the first two families keep their purposes and numbers (the tag words of the live key tables).
        assert_eq!((Purpose::SampledLoopArraySrgb as u8, Purpose::SampledArray as u8, Purpose::SampledThird as u8), (22, 7, 23));
        assert_eq!(Purpose::Sampled.form_of(1), Some(Purpose::SampledArray));
        assert_eq!(Purpose::SampledReadOnlyArray.srgb_of(), Purpose::SampledReadOnlyArraySrgb);
    }

    /// The table holds the three forms of one T# when its arrays have the slots and the key table the keys: always on the fixed counts, so on every
    /// device (the device's limits only add to them), and a made-up layout too small for them holds fewer.
    #[test]
    fn the_table_holds_three_forms_of_one_t_where_its_arrays_have_the_slots() {
        let fixed = table_sizes(0, 0);
        assert_eq!(form_purposes(&fixed), FORM_PURPOSES);
        assert_eq!(form_purposes(&table_sizes(524_288, 524_288)), FORM_PURPOSES);
        assert_eq!(form_purposes(&table_sizes(2_000_000, 2_000_000)), FORM_PURPOSES);
        // A made-up layout: one image array with the null slot and one more slot holds one form; with two usable slots, two; none given, none.
        let mut small = fixed.clone();
        let storage = (0..tr::BINDLESS_BINDINGS as usize).find(|&b| tr::bindless_binding_shape(b as u32).is_some_and(|s| s.1 == 2)).unwrap();
        for (count, forms) in [(4u32, 3usize), (3, 2), (2, 1), (1, 0), (0, 0)] {
            small[storage] = count;
            assert_eq!(form_purposes(&small), forms, "{count} slots");
        }
        assert_eq!(form_purposes(&[]), 0);
        // The sampler array does not count: it holds no view.
        let mut samplers = fixed;
        samplers[tr::BINDLESS_SAMPLERS as usize] = 1;
        assert_eq!(form_purposes(&samplers), FORM_PURPOSES);
        // A unit test has no device: the fixed counts, all three forms.
        assert_eq!(layout_form_purposes(), FORM_PURPOSES);
    }

    #[test]
    fn keys_are_found_by_their_exact_words_and_purpose() {
        let mut mem = vec![0u32; 64 * KEY_ENTRY_DWORDS];
        let mut live = 0;
        let mut t = KeyIndex { mem: &mut mem };
        for n in 0..20 {
            t.insert(&key(n), value(n + 1), &mut live).unwrap();
        }
        assert_eq!(live, 20);
        for n in 0..20 {
            assert_eq!(t.get(&key(n)), Some(value(n + 1)));
        }
        // The same words with another purpose, or one word different, are other keys.
        assert_eq!(t.get(&Key::tsharp(&key(3).words, Purpose::Storage)), None);
        let mut other = key(3);
        other.words[7] ^= 1;
        assert_eq!(t.get(&other), None);
        // An insert of an existing key replaces its value and counts once.
        t.insert(&key(3), value(99), &mut live).unwrap();
        assert_eq!((live, t.get(&key(3))), (20, Some(value(99))));
    }

    #[test]
    fn a_removed_key_leaves_the_chain_through_it_working() {
        let mut mem = vec![0u32; 8 * KEY_ENTRY_DWORDS];
        let mut live = 0;
        let mut t = KeyIndex { mem: &mut mem };
        // Enough keys in 8 entries to share chains.
        for n in 0..4 {
            t.insert(&key(n), value(n + 1), &mut live).unwrap();
        }
        assert!(t.remove(&key(1), &mut live));
        assert!(!t.remove(&key(1), &mut live));
        assert_eq!(t.get(&key(1)), None);
        for n in [0, 2, 3] {
            assert_eq!(t.get(&key(n)), Some(value(n + 1)), "key {n} after another was removed");
        }
        // The dead entry is reused.
        t.insert(&key(9), value(10), &mut live).unwrap();
        assert_eq!((live, t.get(&key(9))), (4, Some(value(10))));
    }

    #[test]
    fn the_key_table_refuses_by_name_when_half_full() {
        let mut mem = vec![0u32; 8 * KEY_ENTRY_DWORDS];
        let mut live = 0;
        let mut t = KeyIndex { mem: &mut mem };
        for n in 0..4 {
            t.insert(&key(n), value(n), &mut live).unwrap();
        }
        assert_eq!(t.insert(&key(40), value(1), &mut live), Err(KEY_TABLE_FULL));
        assert_eq!(live, 4);
    }

    #[test]
    fn views_and_formats_pick_their_array() {
        let s = binding_of_view(vk::ImageViewType::TYPE_2D, vk::Format::R8G8B8A8_UNORM, false).unwrap();
        assert_eq!(s, tr::bindless_sampled_binding(0, rdna::translate::NumClass::Float));
        assert_eq!(array_kind(s), Some(ArrayKind::Sampled));
        let u = binding_of_view(vk::ImageViewType::TYPE_2D_ARRAY, vk::Format::R32_UINT, true).unwrap();
        assert_eq!(array_kind(u), Some(ArrayKind::Storage));
        assert_eq!(array_dim_class(u), Some((1, 2)));
        assert_eq!(array_dim_class(s), Some((0, 0)));
        assert_eq!(binding_of_view(vk::ImageViewType::TYPE_1D, vk::Format::R8_UNORM, false), None);
        assert_eq!(array_kind(0), Some(ArrayKind::Sampler));
        assert_eq!(array_kind(tr::BINDLESS_BINDINGS), None);
    }

    #[test]
    fn the_push_range_holds_the_two_stage_bases_and_the_ring_address() {
        assert_eq!(PUSH_BYTES, 4 + 4 + 4 + 4 + 8 + 8 + 8 + 8);
        assert_eq!(tr::ring::PUSH_GATE + 8, PUSH_BYTES);
        assert_eq!(tr::sgpr_pc_offset(tr::Stage::Fragment) + 4, 8);
    }
    fn entry(index: u32) -> TableEntry {
        TableEntry { index, words: [index; 8], view: vk::ImageView::null(), layout: vk::ImageLayout::GENERAL, purpose: Purpose::Sampled, base: 0x1000 + u64::from(index) }
    }

    /// The block of a table of no one class: each entry is in the array of its own T#'s class, and its word is the index with the
    /// class above `TABLE_CLASS_SHIFT` (what the shader reads the class from); a class the stored translation has no array for, an index
    /// that does not fit under the class bits and a slot in another array are the null slot with the name of why.
    #[test]
    fn a_classed_table_block_holds_each_entrys_slot_with_its_class() {
        use rdna::translate::NumClass;
        let format_of = |want: NumClass| (0u16..512).find(|&f| super::super::compute::image_num_class(f) == Ok(want)).expect("a format of the class");
        let words = |class: NumClass, n: u32| { let mut w = [n; 8]; w[1] = u32::from(format_of(class)) << 20; w };
        let by_class = [10u32, 11, 12];
        let mut asked = Vec::new();
        let mut give = |_: vk::ImageView, _: vk::ImageLayout, binding: u32, key: Key| {
            asked.push((binding, key.words[0]));
            Ok(Slot { binding, index: 100 + key.words[0] })
        };
        let mk = |index: u32, class: NumClass| TableEntry { index, words: words(class, index), ..entry(index) };
        let entries = [mk(0, NumClass::Float), mk(1, NumClass::Sint), mk(2, NumClass::Uint)];
        let (block, failed) = table_block_classed(&by_class, &entries, &mut give);
        assert!(failed.is_empty(), "{failed:?}");
        assert_eq!(&block[..3], &[100, 101 | 1 << tr::TABLE_CLASS_SHIFT, 102 | 2 << tr::TABLE_CLASS_SHIFT]);
        assert!(block[3..].iter().all(|&w| w == 0));
        // Each entry asked the array of its class.
        assert_eq!(asked, vec![(10, 0), (11, 1), (12, 2)]);
        // No array of the class, an index past the block, a slot in another array, a slot index that does not fit under the class bits.
        let (_, failed) = table_block_classed(&[10, 0, 12], &entries[..2], &mut |_, _, b, k| Ok(Slot { binding: b, index: k.words[0] }));
        assert_eq!(failed, vec![(1, BINDING_DIFFERS.to_string(), 0x1001)]);
        let (block, failed) = table_block_classed(&by_class, &[mk(tr::IMAGE_TABLE_MAX, NumClass::Float), mk(2, NumClass::Uint)], &mut |_, _, b, _| Ok(Slot { binding: b + 1, index: 5 }));
        assert!(block.iter().all(|&w| w == 0));
        assert_eq!(failed.iter().map(|f| f.1.as_str()).collect::<Vec<_>>(), vec![TABLE_INDEX_OVER, BINDING_DIFFERS]);
        let (block, failed) = table_block_classed(&by_class, &entries[..1], &mut |_, _, b, _| Ok(Slot { binding: b, index: 1 << tr::TABLE_CLASS_SHIFT }));
        assert_eq!((block[0], failed.len()), (0, 1));
    }

    /// The table block over the whole range of entry indices: a slot in the translation's own array goes in its entry; an index past
    /// the block, a slot in another array and a slot the table cannot give are the null slot with the name of why, and nothing else
    /// in the block moves.
    #[test]
    fn a_table_block_holds_each_entrys_slot_and_names_every_entry_it_cannot_have() {
        let array = 7;
        let asked = std::cell::RefCell::new(Vec::new());
        let mut give = |_: vk::ImageView, _: vk::ImageLayout, binding: u32, key: Key| {
            asked.borrow_mut().push(key);
            let n = asked.borrow().len();
            match n {
                4 => Err("slot_pool_full"),
                5 => Ok(Slot { binding: binding + 1, index: 99 }),
                n => Ok(Slot { binding, index: 100 + n as u32 }),
            }
        };
        let entries: Vec<TableEntry> = [0, 1, 63, 2, 3, tr::IMAGE_TABLE_MAX, u32::MAX].iter().map(|&i| entry(i)).collect();
        let (block, failed) = table_block_with(array, &entries, &mut give);
        assert_eq!(block.len(), tr::IMAGE_TABLE_LEN as usize);
        // Entries 0, 1, 63 got slots 101, 102, 103; entry 2 had none; entry 3 was in another array; the last two are past the most a table has.
        assert_eq!((block[0], block[1], block[63]), (101, 102, 103));
        assert!(block.iter().enumerate().all(|(i, &w)| matches!(i, 0 | 1 | 63) || w == 0));
        assert_eq!(failed, vec![
            (2, "slot_pool_full".to_string(), 0x1002),
            (3, BINDING_DIFFERS.to_string(), 0x1003),
            (tr::IMAGE_TABLE_MAX, TABLE_INDEX_OVER.to_string(), 0x1000 + u64::from(tr::IMAGE_TABLE_MAX)),
            (u32::MAX, TABLE_INDEX_OVER.to_string(), 0x1000 + u64::from(u32::MAX)),
        ]);
        // The slot was asked once for each entry that is in the block, by the T# words as the key (the same words, the same key).
        assert_eq!(asked.borrow().len(), 5);
        assert_eq!(asked.borrow()[0], Key::tsharp(&[0; 8], Purpose::Sampled));
        assert_eq!(table_block_with(array, &[], &mut give).0, vec![0u32; tr::IMAGE_TABLE_LEN as usize]);
    }

    /// A table of more than `IMAGE_TABLE_LEN` entries has a block as long as its last entry needs; the entries before it stay put.
    #[test]
    fn a_table_of_more_than_the_fixed_length_has_a_block_as_long_as_its_entries_need() {
        let array = tr::bindless_sampled_binding(0, rdna::translate::NumClass::Float);
        let mut give = |_: vk::ImageView, _: vk::ImageLayout, binding: u32, key: Key| Ok(Slot { binding, index: 1 + key.words[0] });
        let at = |i: u32| TableEntry { words: [i; 8], ..entry(i) };
        let (block, failed) = table_block_with(array, &[at(0), at(64), at(300)], &mut give);
        assert!(failed.is_empty(), "{failed:?}");
        assert_eq!(block.len(), 301);
        assert_eq!((block[0], block[64], block[300]), (1, 65, 301));
        assert_eq!(block.iter().filter(|&&w| w != 0).count(), 3);
        let (block, _) = table_block_with(array, &[at(63)], &mut give);
        assert_eq!(block.len(), tr::IMAGE_TABLE_LEN as usize);
    }

    fn facts(nonuniform: bool, uab: bool, max_sampled: u32, max_samplers: u32) -> TableFacts {
        TableFacts { nonuniform_sampled: nonuniform, update_after_bind_sampled: uab, max_sampled, max_samplers }
    }

    #[test]
    fn a_table_needs_nonuniform_indexing_and_update_after_bind_of_sampled_images() {
        for entries in [0u64, 1, 32, 64] {
            assert_eq!(table_gate_of(&facts(true, true, 500_000, 500_000), entries, 0), Ok(()));
            assert_eq!(table_gate_of(&facts(false, true, 500_000, 500_000), entries, 0), Err(NONUNIFORM_MISSING));
            assert_eq!(table_gate_of(&facts(true, false, 500_000, 500_000), entries, 0), Err(NONUNIFORM_MISSING));
            assert_eq!(table_gate_of(&facts(false, false, 500_000, 500_000), entries, 0), Err(NONUNIFORM_MISSING));
        }
    }

    /// The counters say which array filled: its peak and the requests it refused; a released slot returns after its frame.
    #[test]
    fn an_array_counts_its_peak_and_the_requests_it_refused() {
        let mut s = Slots::new(4);
        let a: Vec<u32> = (0..3).map(|_| s.alloc(1).unwrap()).collect();
        assert_eq!(s.alloc(1), None, "slot 0 is the null slot: three slots in an array of four");
        assert_eq!(s.alloc(1), None);
        assert_eq!(s.stats(), (4, 3, 3, 2));
        s.release(a[0]);
        s.complete(1);
        assert_eq!(s.stats(), (4, 2, 3, 2), "the peak stays, the live count drops");
        assert!(s.alloc(2).is_some());
        assert_eq!(s.stats().2, 3);
        assert_eq!(s.last_used(a[1]), 1);
    }

    /// The arrays are sized from the device's budget: never below the fixed counts, never past the budget in total, the common array
    /// (2D float sampled) the largest, and a device with a small budget gets exactly the fixed counts.
    #[test]
    fn the_arrays_are_sized_from_the_devices_limits_and_never_below_the_fixed_counts() {
        let fixed = table_sizes(0, 0);
        let kind = |b: u32| tr::bindless_binding_shape(b).unwrap().1;
        for b in 0..tr::BINDLESS_BINDINGS {
            assert_eq!(fixed[b as usize], tr::bindless_binding_shape(b).unwrap().0, "binding {b}");
        }
        let fixed_sampled: u64 = (0..tr::BINDLESS_BINDINGS).filter(|&b| kind(b) == 1).map(|b| u64::from(fixed[b as usize])).sum();
        let fixed_storage: u64 = (0..tr::BINDLESS_BINDINGS).filter(|&b| kind(b) == 2).map(|b| u64::from(fixed[b as usize])).sum();
        assert_eq!(table_sizes(fixed_sampled, fixed_storage), fixed, "a budget equal to the fixed counts changes nothing");
        assert_eq!(table_sizes(fixed_sampled - 1, 1), fixed, "a smaller budget never shrinks an array (the gate refuses by name)");
        for (sb, tb) in [(524_288u64, 524_288u64), (1_000_000, 2_000_000), (fixed_sampled + 1000, fixed_storage + 1000)] {
            let sizes = table_sizes(sb, tb);
            let sum = |k: u32| (0..tr::BINDLESS_BINDINGS).filter(|&b| kind(b) == k).map(|b| u64::from(sizes[b as usize])).sum::<u64>();
            assert!(sum(1) <= sb.max(fixed_sampled) && sum(2) <= tb.max(fixed_storage), "within the budget: {} {} for {sb} {tb}", sum(1), sum(2));
            assert_eq!(sum(0), u64::from(tr::BINDLESS_SAMPLER_SLOTS), "the sampler array is not resized");
            for b in 0..tr::BINDLESS_BINDINGS {
                assert!(sizes[b as usize] >= fixed[b as usize]);
            }
        }
        let big = table_sizes(524_288, 524_288);
        let float_2d = tr::bindless_sampled_binding(0, tr::NumClass::Float) as usize;
        assert!(big[float_2d] > 65536 && (0..tr::BINDLESS_BINDINGS as usize).filter(|&b| b != float_2d && kind(b as u32) == 1).all(|b| big[b] > 4096 && big[b] < big[float_2d]));
        assert!((0..tr::BINDLESS_BINDINGS as usize).filter(|&b| kind(b as u32) == 2).all(|b| big[b] > 4096));
    }

    /// A texel view is given back after two whole epochs unused, and only while an array of them is more than half used.
    #[test]
    fn a_texel_view_is_idle_after_two_whole_epochs_and_only_under_pressure() {
        assert!(!texel_idle(5, 5) && !texel_idle(5, 6) && texel_idle(5, 7) && texel_idle(0, 2) && !texel_idle(u64::MAX, u64::MAX - 1));
        assert!(!texel_pressure_of(2048, 4096) && texel_pressure_of(2049, 4096) && !texel_pressure_of(0, 0) && texel_pressure_of(1, 1));
    }

    /// Needs a device: `cargo test ... a_texel_view_idle_for_two_epochs_is_given_back_on_the_device -- --ignored`. The table is made on the
    /// device with the arrays sized from its limits, a texel array is filled past half with views of one buffer, and an epoch two later
    /// gives them all back: the map is empty, the slots wait for their frame and come back with it, the views are destroyed then, and a
    /// view asked for again is made again.
    #[test]
    #[ignore]
    fn a_texel_view_idle_for_two_epochs_is_given_back_on_the_device() {
        let _device = crate::mem::test_state::DEVICE.lock();
        crate::gpu::vk::init().unwrap();
        let c = ctx();
        let usage = vk::BufferUsageFlags::UNIFORM_TEXEL_BUFFER | vk::BufferUsageFlags::STORAGE_TEXEL_BUFFER | vk::BufferUsageFlags::STORAGE_BUFFER;
        let binding = tr::bindless_sampled_binding(tr::BINDLESS_DIM_TEXEL, tr::NumClass::Float);
        let mut t = table().unwrap();
        let size = t.sizes[binding as usize];
        let fixed = tr::bindless_binding_shape(binding).unwrap().0;
        assert!(size >= fixed, "the array is not smaller than its fixed count ({size} of {fixed})");
        let n = size / 2 + 1;
        let (buffer, _, _) = c.host_buffer(u64::from(n) * 256 + 4096, usage).unwrap();
        let (frame0, live0) = (t.frame(), t.live(binding));
        t.set_frame(frame0 + 100);
        let f = frame0 + 100;
        for i in 0..n {
            t.texel(buffer, u64::from(i) * 256, 64, vk::Format::R32G32B32A32_SFLOAT, binding).unwrap();
        }
        assert_eq!(t.live(binding), live0 + n);
        assert!(t.texel_pressure());
        // The same view again is a lookup, not a new slot.
        let again = t.texel(buffer, 0, 64, vk::Format::R32G32B32A32_SFLOAT, binding).unwrap();
        assert_eq!(t.live(binding), live0 + n);
        let _ = again;
        // An epoch later they are still held (used in the epoch just ended); two later they are idle and go.
        t.set_frame(f + 1);
        assert_eq!(t.live(binding), live0 + n, "one epoch of grace");
        t.set_frame(f + 2);
        assert_eq!(t.live(binding), live0, "every view idle for two epochs was taken out");
        assert_eq!(t.doomed_views.len() as u32, n, "their views wait for the frame that last used them");
        t.complete_through(f - 1);
        assert_eq!(t.doomed_views.len() as u32, n, "the frame that used them is not finished yet");
        t.complete_through(f);
        assert!(t.doomed_views.is_empty(), "the views are destroyed once that frame is finished");
        // Asked for again, a view is made again, in a slot the array had given back.
        let s = t.texel(buffer, 0, 64, vk::Format::R32G32B32A32_SFLOAT, binding).unwrap();
        assert!(s.index != 0 && s.index < size);
        assert_eq!(t.live(binding), live0 + 1);
        let note = t.arrays_note();
        assert!(note.contains(&format!("b{binding}:texel_sampled_c0[{size}]")), "{note}");
    }

    #[test]
    fn a_table_over_the_update_after_bind_limit_is_refused_by_name_at_every_value_around_it() {
        for limit in [0u32, 1, 63, 64, 65, 500_000, u32::MAX] {
            let f = facts(true, true, limit, limit);
            for entries in [0u64, 1, 63, 64, 65, u64::from(limit).saturating_sub(1), u64::from(limit), u64::from(limit) + 1, u64::from(u32::MAX) + 1] {
                let want = if entries > u64::from(limit) { Err(TABLE_OVER_LIMIT) } else { Ok(()) };
                assert_eq!(table_gate_of(&f, entries, 0), want, "images {entries} limit {limit}");
                assert_eq!(table_gate_of(&f, 0, entries), want, "samplers {entries} limit {limit}");
            }
        }
        // The two limits are separate: a device may allow more sampled images than samplers.
        let f = facts(true, true, 100, 10);
        assert_eq!(table_gate_of(&f, 100, 10), Ok(()));
        assert_eq!(table_gate_of(&f, 100, 11), Err(TABLE_OVER_LIMIT));
        assert_eq!(table_gate_of(&f, 101, 0), Err(TABLE_OVER_LIMIT));
        // A missing feature is named before a limit.
        assert_eq!(table_gate_of(&facts(false, true, 0, 0), 5, 5), Err(NONUNIFORM_MISSING));
    }

    // ---- n20nb: the published keys of a guarded draw (R26) -----------------------------------------------------------------------

    fn nb_owner(batch: u64) -> Operation {
        Operation {
            at: crate::gpu::native_frame::compute::At { queue: 0, submit: batch, packet: 0, seq: batch },
            batch: Batch { timeline: crate::gpu::native_frame::resource::Timeline::Queue(0), value: batch },
            recording: 1,
            ordinal: 0,
        }
    }

    fn nb_sampled_binding() -> (u32, u32, u32) {
        let binding = binding_of_view(vk::ImageViewType::TYPE_2D, vk::Format::R8_UNORM, false).unwrap();
        let (dim, class) = array_dim_class(binding).unwrap();
        (binding, dim, class)
    }

    fn nb_key(n: u32, purpose: Purpose) -> Key {
        Key::tsharp(&[n, n ^ 5, 3, 4, 5, 6, 7, 8], purpose)
    }

    fn nb_value(index: u32) -> Value {
        let (binding, dim, class) = nb_sampled_binding();
        Value { index, dim, class, binding, layout_ok: 1 }
    }

    fn nb_version(generation: u64) -> TableVersion {
        TableVersion { table: 1, generation, owner: nb_owner(1) }
    }

    fn nb_published(n: u32, generation: u64, purpose: Purpose) -> PublishedKey {
        PublishedKey { key: nb_key(n, purpose), version: nb_version(generation), value: nb_value(n), source: Some(VersionId(u64::from(n))), view: None, bound: false }
    }

    /// The registry lists every current entry of the asked purposes, with its version, value and history source, and nothing it has
    /// removed or that has another purpose.
    #[test]
    fn n20nb_published_entries_list_every_current_key_of_the_asked_purposes() {
        use crate::gpu::native_frame::resource::DescriptorTables as _;
        let mut tables = VersionedTables::new().unwrap();
        let owner = nb_owner(1);
        let keys = [nb_key(1, Purpose::Sampled), nb_key(2, Purpose::SampledReadOnly), nb_key(3, Purpose::DepthRead)];
        let mut versions = Vec::new();
        for (n, key) in keys.iter().enumerate() {
            let value = nb_value(n as u32 + 1);
            versions.push(tables.publish_changes(owner, &[TableChange::View { key: *key, value, source: VersionId(n as u64 + 10) }]).unwrap());
        }
        let mut found = tables.published_entries(&[Purpose::Sampled, Purpose::SampledReadOnly]);
        found.sort_by_key(|entry| entry.2.index);
        assert_eq!(found.len(), 2, "the depth read is another purpose");
        assert_eq!((found[0].0, found[0].1, found[0].2, found[0].3), (keys[0], versions[0], nb_value(1), Some(VersionId(10))));
        assert_eq!((found[1].0, found[1].1, found[1].2, found[1].3), (keys[1], versions[1], nb_value(2), Some(VersionId(11))));
        // Every image purpose the resolver asks, and a purpose with no entry gives none.
        assert_eq!(tables.published_entries(&[Purpose::SampledReadOnly, Purpose::Sampled, Purpose::DepthRead]).len(), 3);
        assert!(tables.published_entries(&[Purpose::Sampler]).is_empty());
        assert!(tables.published_entries(&[]).is_empty());
        // A removed key is no longer listed.
        tables.publish_changes(owner, &[TableChange::RemoveView(keys[0])]).unwrap();
        let found = tables.published_entries(&[Purpose::Sampled, Purpose::SampledReadOnly]);
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].0, keys[1]);
    }

    /// The cap keeps the bound keys whatever their age, then the newest versions; it counts what it leaves out; equal versions keep a
    /// fixed order; a cap of zero still keeps the bound keys; a bound key the registry does not hold is simply absent.
    #[test]
    fn n20nb_the_cap_keeps_bound_keys_then_the_newest_versions_and_counts_the_rest() {
        let all: Vec<_> = (1..=6u32).map(|n| nb_published(n, u64::from(n), Purpose::Sampled)).collect();
        let oldest = all[0].key;
        let (kept, left) = capped_keys(all.clone(), &[oldest], 4);
        let order: Vec<_> = kept.iter().map(|entry| entry.version.generation).collect();
        assert_eq!(order, vec![1, 6, 5, 4], "the bound key leads, then the newest");
        assert_eq!(left, 2);
        assert!(kept[0].bound && kept[1..].iter().all(|entry| !entry.bound));
        // Under the cap nothing is left out and every key is newest first.
        let (kept, left) = capped_keys(all.clone(), &[], 100);
        assert_eq!((kept.len(), left), (6, 0));
        assert_eq!(kept.iter().map(|entry| entry.version.generation).collect::<Vec<_>>(), vec![6, 5, 4, 3, 2, 1]);
        // Exactly at the cap.
        assert_eq!(capped_keys(all.clone(), &[], 6).1, 0);
        assert_eq!(capped_keys(all.clone(), &[], 5).1, 1);
        // A cap of zero keeps the bound keys only; the same key named twice is kept once; an absent bound key adds nothing.
        let absent = nb_key(99, Purpose::Sampled);
        let (kept, left) = capped_keys(all.clone(), &[oldest, oldest, absent], 0);
        assert_eq!((kept.len(), left), (1, 5));
        assert_eq!(kept[0].key, oldest);
        // Bound keys beyond the cap are all kept.
        let (kept, left) = capped_keys(all.clone(), &[all[0].key, all[1].key, all[2].key], 2);
        assert_eq!((kept.len(), left), (3, 3));
        // One publication holding several keys: the same generation orders by purpose and words, the same way on every call.
        let tied: Vec<_> = [(7, Purpose::Sampled), (3, Purpose::SampledReadOnly), (5, Purpose::Sampled), (4, Purpose::Sampled)]
            .into_iter().map(|(n, purpose)| nb_published(n, 9, purpose)).collect();
        let first = capped_keys(tied.clone(), &[], 3);
        let mut reversed = tied.clone();
        reversed.reverse();
        let second = capped_keys(reversed, &[], 3);
        assert_eq!(first.0.iter().map(|entry| entry.key).collect::<Vec<_>>(), second.0.iter().map(|entry| entry.key).collect::<Vec<_>>());
        assert_eq!((first.1, second.1), (1, 1));
    }

    /// An entry that would make the lookup or the selection check refuse the whole draw is left out and counted; an entry no job can
    /// read is left out without a count; every other entry is projected with its view.
    #[test]
    fn n20nb_a_stale_published_entry_is_left_out_so_one_bad_key_cannot_refuse_the_draw() {
        use ash::vk::Handle;
        use vk::ImageLayout as L;
        let declared = L::SHADER_READ_ONLY_OPTIMAL;
        let info = |n: u64| ViewInfo { image: vk::Image::from_raw(0x100 + n), base: 0x1000 * n, levels: (0, 1), layers: (0, 1), aspect: vk::ImageAspectFlags::COLOR.as_raw(), volume: false };
        let slot = |index: u32| Slot { binding: nb_sampled_binding().0, index };
        let mut slot_meta = HashMap::new();
        let mut view_of = HashMap::new();
        let mut shadow = HashMap::new();
        let mut entries = Vec::new();
        for n in 1..=6u32 {
            let key = nb_key(n, Purpose::SampledReadOnly);
            let value = nb_value(n);
            entries.push((key, nb_version(u64::from(n)), value, Some(VersionId(u64::from(n)))));
            slot_meta.insert(slot(n), (info(u64::from(n)), declared));
            view_of.insert(slot(n), vk::ImageView::from_raw(0x200 + u64::from(n)));
            shadow.insert(key, value);
        }
        // 2: no view record for its slot.   3: the image is not in the layout the entry says now.   4: the CPU key table holds another value.
        view_of.remove(&slot(2));
        shadow.insert(nb_key(4, Purpose::SampledReadOnly), Value { index: 40, ..nb_value(4) });
        // 5 is published out of its layout (layout_ok 0) and 7 sits in the null slot: no job can read either, so neither is counted.
        entries[4].2.layout_ok = 0;
        entries.push((nb_key(7, Purpose::Sampled), nb_version(7), Value { index: 0, ..nb_value(7) }, Some(VersionId(7))));
        let actual = |image: vk::Image| if image == vk::Image::from_raw(0x103) { L::GENERAL } else { declared };
        let table = |key: &Key| shadow.get(key).copied();
        let found = projectable_keys(entries, &slot_meta, &view_of, &actual, &table, &[], 10);
        let kept: Vec<_> = found.keys.iter().map(|entry| entry.version.generation).collect();
        assert_eq!(kept, vec![6, 1], "newest first");
        assert_eq!(found.stale, 3, "2 has no view, 3 is out of its layout, 4 differs from the key table");
        assert_eq!(found.capped, 0);
        // The projected entries carry their concrete view and what it is of.
        let first = found.keys.iter().find(|entry| entry.version.generation == 1).unwrap();
        assert_eq!(first.view, Some((vk::ImageView::from_raw(0x201), info(1))));
        assert_eq!(first.source, Some(VersionId(1)));
        assert_eq!(first.value, nb_value(1));
    }

    /// The span a view's pin covers is the view's own levels and layers; a volume's slices are one layer; a sampler has none.
    #[test]
    fn n20nb_a_published_view_names_the_span_its_image_pin_covers() {
        use ash::vk::Handle;
        let view = |layers, volume| ViewInfo { image: vk::Image::from_raw(0x300), base: 0x8000, levels: (1, 4), layers, aspect: 1, volume };
        let mut entry = nb_published(1, 1, Purpose::Sampled);
        entry.view = Some((vk::ImageView::from_raw(0x301), view((2, 5), false)));
        let span = entry.span().unwrap();
        assert_eq!((span.base, span.lo, span.hi, span.first, span.count), (0x8000, 1, 4, 2, 5));
        entry.view = Some((vk::ImageView::from_raw(0x301), view((2, 5), true)));
        let span = entry.span().unwrap();
        assert_eq!((span.first, span.count), (0, 1), "a volume has one array layer");
        entry.view = None;
        assert!(entry.span().is_none());
    }

    // ---- n20nw: the resident lookup of a guarded draw (R26) ----------------------------------------------------------------------

    /// A resident lookup holds no key words, names the key buffer it reads, pins every selected entry for the resolver and the consumer
    /// (a removed entry stays until both complete), and refuses an empty, a stale or an already-complete selection by name.
    #[test]
    fn n20nw_a_resident_lookup_holds_no_words_and_pins_every_selected_entry() {
        use crate::gpu::native_frame::resource::DescriptorTables as _;
        let mut tables = VersionedTables::new().unwrap();
        let owner = nb_owner(1);
        let (resolver, consumer) = (nb_owner(2), nb_owner(3));
        let (a, b) = (nb_key(1, Purpose::Sampled), nb_key(2, Purpose::SampledReadOnly));
        let (va, vb) = (nb_value(3), nb_value(4));
        let version_a = tables.publish_changes(owner, &[TableChange::View { key: a, value: va, source: VersionId(10) }]).unwrap();
        let version_b = tables.publish_changes(owner, &[TableChange::View { key: b, value: vb, source: VersionId(11) }]).unwrap();
        let keys = (0x4000_0000u64, KEY_CAP);
        let lookup = tables.prepare_resident_lookup(&[(a, version_a), (b, version_b)], resolver, consumer, keys).unwrap();
        assert_eq!(lookup.resident(), Some(keys));
        assert!(lookup.words_for(resolver, consumer, &[version_a, version_b]).unwrap().is_empty(), "nothing is projected for the draw");
        assert_eq!(lookup.words_for(resolver, consumer, &[version_a]).err(), Some("lookup_table_selection_changed"));
        // A projection of the same entries holds words and names no resident buffer.
        let projected = tables.prepare_guarded_lookup(&[(a, version_a)], resolver, consumer).unwrap();
        assert_eq!(projected.resident(), None);
        assert!(!projected.words_for(resolver, consumer, &[version_a]).unwrap().is_empty());
        // Both entries are read by batch 3 now: removing them keeps their slots and sources until it completes.
        tables.publish_changes(owner, &[TableChange::RemoveView(a), TableChange::RemoveView(b)]).unwrap();
        tables.completed(owner.batch).unwrap();
        for (value, source) in [(va, 10), (vb, 11)] {
            assert!(tables.retains(Slot { binding: value.binding, index: value.index }, Some(VersionId(source))), "source {source} is pinned");
        }
        tables.completed(consumer.batch).unwrap();
        for (value, source) in [(va, 10), (vb, 11)] {
            assert!(!tables.retains(Slot { binding: value.binding, index: value.index }, Some(VersionId(source))), "source {source} is free");
        }
        // A selection naming a version that is not current any more is refused, and so is one with no key at all.
        assert_eq!(tables.prepare_resident_lookup(&[(a, version_a)], resolver, consumer, keys).err(), Some("descriptor_table_version_unavailable"));
        assert_eq!(tables.prepare_resident_lookup(&[], nb_owner(4), nb_owner(5), keys).err(), Some("descriptor_table_empty"));
    }

    /// A selection that is refused part way pins nothing: a stale version in the list is found before the first pin is made.
    #[test]
    fn n20nw_a_refused_resident_selection_leaves_nothing_pinned() {
        use crate::gpu::native_frame::resource::DescriptorTables as _;
        let mut tables = VersionedTables::new().unwrap();
        let owner = nb_owner(1);
        let (a, b) = (nb_key(1, Purpose::Sampled), nb_key(2, Purpose::Sampled));
        let (va, vb) = (nb_value(3), nb_value(4));
        let version_a = tables.publish_changes(owner, &[TableChange::View { key: a, value: va, source: VersionId(10) }]).unwrap();
        let old_b = tables.publish_changes(owner, &[TableChange::View { key: b, value: vb, source: VersionId(11) }]).unwrap();
        tables.publish_changes(owner, &[TableChange::View { key: b, value: vb, source: VersionId(12) }]).unwrap();
        let keys = (0x4000_0000u64, KEY_CAP);
        let err = tables.prepare_resident_lookup(&[(a, version_a), (b, old_b)], nb_owner(2), nb_owner(3), keys).err();
        assert_eq!(err, Some("descriptor_table_version_unavailable"), "the old version of b is not current");
        tables.publish_changes(owner, &[TableChange::RemoveView(a)]).unwrap();
        tables.completed(owner.batch).unwrap();
        assert!(!tables.retains(Slot { binding: va.binding, index: va.index }, Some(VersionId(10))), "a was never pinned");
        // A reader of batch 0 or a completed batch is no reader.
        let none = Operation { batch: Batch { value: 0, ..owner.batch }, ..nb_owner(2) };
        let current = tables.current(b).unwrap();
        assert_eq!(tables.prepare_resident_lookup(&[(b, current)], none, nb_owner(3), keys).err(), Some("descriptor_table_reader_invalid"));
    }

    /// The keys a draw takes as choices: every bound key whatever its version, and every other key that is ordered before the draw and is
    /// not a view of the draw's own colour target; the count it returns is what makes a draw project its keys instead of reading the
    /// resident buffer.
    #[test]
    fn n20nw_a_draw_takes_every_ready_key_but_not_its_own_target_and_counts_what_it_leaves() {
        use ash::vk::Handle;
        let info = |image: u64| ViewInfo {
            image: vk::Image::from_raw(image), base: 0x1000 * image, levels: (0, 1), layers: (0, 1), aspect: 1, volume: false,
        };
        let mut other = nb_published(1, 1, Purpose::Sampled);
        other.view = Some((vk::ImageView::from_raw(0x11), info(0x100)));
        let mut own_target = nb_published(2, 2, Purpose::Sampled);
        own_target.view = Some((vk::ImageView::from_raw(0x12), info(0x200)));
        let not_ready_sampler = nb_published(3, 3, Purpose::Sampler);
        let mut bound_not_ready = nb_published(4, 4, Purpose::Sampled);
        bound_not_ready.bound = true;
        let all = |list: Vec<PublishedKey>| PublishedKeys { keys: list, capped: 0, stale: 0 };
        let targets = [vk::Image::from_raw(0x200)];
        let mut asked = Vec::new();
        let mut found = all(vec![other, own_target, not_ready_sampler, bound_not_ready]);
        let left = retain_choosable(&mut found, &targets, &mut |version| { asked.push(version.generation); version.generation != 3 });
        assert_eq!(left, 2, "the draw's own target and the version it is not ordered after");
        assert_eq!(found.keys.iter().map(|entry| entry.version.generation).collect::<Vec<_>>(), vec![1, 4]);
        assert_eq!(asked, vec![1, 3], "a bound key is never asked, and a target is dropped before its version is");
        // Must change nothing: with every key ready and no target in the way no key is left out, in the same order.
        let mut found = all((1..=5).map(|n| nb_published(n, u64::from(n), Purpose::SampledReadOnly)).collect());
        assert_eq!(retain_choosable(&mut found, &targets, &mut |_| true), 0);
        assert_eq!(found.keys.iter().map(|entry| entry.version.generation).collect::<Vec<_>>(), vec![1, 2, 3, 4, 5]);
        assert_eq!(retain_choosable(&mut all(vec![]), &[], &mut |_| false), 0);
    }

    /// Item 2 field coverage, `Key.purpose`: the GPU resolver asks the purposes of its jobs, and `published_keys` lists exactly those. Every
    /// other purpose (28 of 32) is a view form the resolver of a draw never asks for: the array, third, sRGB, UNORM and loop forms are taken
    /// only by the CPU's own decode (the plain purposes are what `resolve::IMAGE_PURPOSES` and `SAMPLER_PURPOSES` name), and a compare sampler
    /// is chosen through its pair (`Comparison`) once the ordinary sampler is. Storage is asked by `Job::storage_image` only, and a draw
    /// whose stage stores is never guarded (`draw_lookup_outputs_unproven`).
    #[test]
    fn n20nw_the_purposes_a_guarded_draw_lists_are_the_ones_its_jobs_ask() {
        use crate::gpu::native_frame::resource::DescriptorTables as _;
        use crate::gpu::native_frame::resolve::{IMAGE_PURPOSES, SAMPLER_PURPOSES};
        let asked: Vec<u8> = IMAGE_PURPOSES.iter().chain(SAMPLER_PURPOSES.iter()).copied().filter(|&p| p != 0).collect();
        assert_eq!(asked, vec![Purpose::SampledReadOnly as u8, Purpose::Sampled as u8, Purpose::DepthRead as u8, Purpose::Sampler as u8]);
        // One key of every purpose the table can hold (1..=32): the registry lists exactly the asked four.
        let all: Vec<Purpose> = (0u8..=32).filter_map(purpose_of).collect();
        let mut tables = VersionedTables::new().unwrap();
        let owner = nb_owner(1);
        for (n, purpose) in all.iter().copied().enumerate() {
            // Samplers are published as pairs, and a storage view sits in a storage array (`publish_changes` checks the array of its kind).
            if matches!(purpose, Purpose::Sampler | Purpose::CompareSampler | Purpose::Storage | Purpose::StorageArray | Purpose::StorageThird) {
                continue;
            }
            let value = nb_value(n as u32 + 1);
            tables.publish_changes(owner, &[TableChange::View { key: nb_key(n as u32 + 1, purpose), value, source: VersionId(n as u64 + 1) }]).unwrap();
        }
        let listed = tables.published_entries(&[Purpose::SampledReadOnly, Purpose::Sampled, Purpose::DepthRead, Purpose::Sampler]);
        let mut listed: Vec<u8> = listed.iter().map(|entry| entry.0.purpose as u8).collect();
        listed.sort_unstable();
        let mut want = vec![Purpose::Sampled as u8, Purpose::DepthRead as u8, Purpose::SampledReadOnly as u8];
        want.sort_unstable();
        assert_eq!(listed, want, "the three image purposes the resolver asks; samplers are published as pairs");
        assert_eq!(all.len(), 32, "the list below names every purpose of the enum");
    }

    /// The purpose with discriminant `n`, if there is one (the enum numbers 1 to 32).
    fn purpose_of(n: u8) -> Option<Purpose> {
        use Purpose::*;
        [Sampled, Storage, DepthRead, Sampler, CompareSampler, SampledReadOnly, SampledArray, StorageArray, DepthReadArray,
            SampledReadOnlyArray, SampledSrgb, SampledReadOnlySrgb, SampledArraySrgb, SampledReadOnlyArraySrgb, SampledUnorm,
            SampledReadOnlyUnorm, SampledArrayUnorm, SampledReadOnlyArrayUnorm, SampledLoop, SampledLoopArray, SampledLoopSrgb,
            SampledLoopArraySrgb, SampledThird, StorageThird, DepthReadThird, SampledReadOnlyThird, SampledLoopThird, SampledThirdSrgb,
            SampledReadOnlyThirdSrgb, SampledLoopThirdSrgb, SampledThirdUnorm, SampledReadOnlyThirdUnorm]
            .into_iter().find(|purpose| *purpose as u8 == n)
    }
}
