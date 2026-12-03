//! The immutable shader-object cache handed to C2 at device startup.

use super::super::bindings::{ResourceWriteBits, StageResourceFacts};
use super::tool::{self, Folder, ReloadError};
use super::vulkan::{self, Headers, Identity};
use super::{Binding, Family, Manifest, NativeTag, NativeTags, PreparedObjects, StageRecord, checksum, independent_path, words_hash};
use crate::gpu::native_pass::direct::store_id::StoreId;
use crate::gpu::native_pass::direct::device::Device;
use crate::gpu::native_pass::direct::shaders::{GraphicsShaders, Interface, Spirv};
use crate::gpu::{shaders::{self, Prepared}, vk as runtime_vk};
use rdna::translate::Spec;
use ash::vk;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::time::Instant;

static STAMP_ENABLED: AtomicBool = AtomicBool::new(false);
static PATHS: OnceLock<Paths> = OnceLock::new();

struct Paths {
    store: PathBuf,
    input: PathBuf,
}

pub(crate) fn configure(
    protected: impl FnOnce() -> PathBuf, default_store: impl FnOnce() -> PathBuf,
) -> Result<Option<&'static Path>, String> {
    let store = std::env::var_os("DS_NATIVE_STORE");
    STAMP_ENABLED.store(store.as_ref().is_some_and(|path| !path.is_empty()), Relaxed);
    let (Some(store), Some(input)) = (store, std::env::var_os("DS_NATIVE_INPUT")) else {
        return Ok(None);
    };
    if store.is_empty() || input.is_empty() {
        return Ok(None);
    }
    let protected = protected();
    let default_store = default_store();
    let input = independent_path(&independent_path(Path::new(&input), &protected)?, &default_store)?;
    let store = independent_path(&independent_path(Path::new(&store), &protected)?, &default_store)?;
    independent_path(&store, &input)?;
    PATHS.set(Paths { store, input }).map_err(|_| "native store already configured")?;
    Ok(PATHS.get().map(|paths| paths.input.as_path()))
}

pub(in crate::gpu) fn enabled() -> bool {
    PATHS.get().is_some()
}

pub(crate) fn stamp_enabled() -> bool {
    STAMP_ENABLED.load(Relaxed)
}

static STAMP_BYTES: AtomicU64 = AtomicU64::new(0);
static STAMP_NS: AtomicU64 = AtomicU64::new(0);

pub(in crate::gpu::native_pass::direct) fn measure_registration<T>(
    enabled: bool, read: impl FnOnce(Option<&mut u64>) -> T,
) -> T {
    if !enabled { return read(None); }
    let start = Instant::now();
    let mut bytes = 0;
    let result = read(Some(&mut bytes));
    STAMP_BYTES.fetch_add(bytes, Relaxed);
    STAMP_NS.fetch_add(start.elapsed().as_nanos() as u64, Relaxed);
    result
}

pub(in crate::gpu::native_pass) fn registration_cost() -> (u64, f64) {
    (STAMP_BYTES.load(Relaxed), STAMP_NS.load(Relaxed) as f64 / 1e9)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum StoreRefusal {
    Disabled,
    StoreMiss,
}

impl std::fmt::Display for StoreRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Disabled => "native shader object store disabled",
            Self::StoreMiss => "store_miss",
        })
    }
}

#[derive(Clone, Copy, Eq, Ord, PartialEq, PartialOrd)]
struct StageKey {
    code_hash: u64,
    translation: u64,
    header: u64,
}

impl StageKey {
    fn record(record: &StageRecord, spec: &Spec) -> Self {
        Self {
            code_hash: record.code_hash,
            translation: shaders::a7_translation_key(record.code_hash, spec),
            header: checksum(&record.header),
        }
    }

    fn live(stage: &Prepared) -> Option<Self> {
        Some(Self {
            code_hash: stage.code_hash,
            translation: stage.tr.key,
            header: crate::gpu::native_pass::direct::capture::header_hash(stage)?,
        })
    }
}

#[derive(Clone, Copy, Eq, Ord, PartialEq, PartialOrd)]
struct PairKey {
    family: Family,
    vs: StageKey,
    ps: Option<StageKey>,
    push: bool,
}

struct Ready {
    handle: u16,
    prepared: PreparedObjects,
    headers: Headers,
    vs_id: u64,
    ps_id: Option<u64>,
    vs_key: StageKey,
    ps_key: Option<StageKey>,
    vs_spec: Spec,
    ps_spec: Option<Spec>,
    bindings: Vec<Binding>,
    vs_write_bits: Option<Vec<ResourceWriteBits>>,
    ps_write_bits: Option<Vec<ResourceWriteBits>>,
    store_ids: NativeTags,
}

impl Ready {
    fn equivalent_objects(&self, other: &Self) -> bool {
        let user_layout = |spec: &Spec| (spec.user_base, spec.user_sgprs);
        self.headers.vs == other.headers.vs && self.headers.fs == other.headers.fs
            && self.prepared.push == other.prepared.push && self.prepared.sgpr_pc == other.prepared.sgpr_pc
            && self.bindings == other.bindings
            && self.vs_key.code_hash == other.vs_key.code_hash
            && self.ps_key.map(|stage| stage.code_hash) == other.ps_key.map(|stage| stage.code_hash)
            && self.vs_write_bits == other.vs_write_bits && self.ps_write_bits == other.ps_write_bits
            && user_layout(&self.vs_spec) == user_layout(&other.vs_spec)
            && self.ps_spec.as_ref().map(user_layout) == other.ps_spec.as_ref().map(user_layout)
    }
}

/// Unavailable or incompatible alternatives leave an ambiguous shader store id refused.
/// Equivalent aliases choose the same pair regardless of manifest order.
fn index_store_id(
    index: &mut BTreeMap<StoreId, Option<u64>>, id: StoreId, candidate: Option<u64>,
    equivalent: impl FnOnce(u64, u64) -> bool,
) {
    use std::collections::btree_map::Entry;
    match index.entry(id) {
        Entry::Vacant(entry) => { entry.insert(candidate); }
        Entry::Occupied(mut entry) => {
            let merged = match (*entry.get(), candidate) {
                (Some(a), Some(b)) if a == b || equivalent(a, b) => Some(a.min(b)),
                _ => None,
            };
            entry.insert(merged);
        }
    }
}

/// Each ready pair has one set layout and one compatible pipeline layout.
/// A lookup borrows this immutable cache for the lifetime of the device.
#[derive(Default)]
pub(in crate::gpu) struct NativeStore {
    programs: BTreeMap<u64, Ready>,
    handles: Vec<u64>,
    families: BTreeMap<PairKey, u64>,
    by_layout: BTreeMap<vk::DescriptorSetLayout, u64>,
    by_store_id: BTreeMap<StoreId, Option<u64>>,
    misses: AtomicU64,
}

impl NativeStore {
    pub(in crate::gpu) fn load(c: &runtime_vk::Ctx) -> Option<Self> {
        let paths = PATHS.get()?;
        let start = Instant::now();
        let mut store = Self::default();
        let (mut incompatible, mut missing) = (0, 0);
        match c.direct.as_ref() {
            Some(d) => {
                let identity = Identity::query(c);
                let result = store.load_records(c, d, paths, &identity, &mut incompatible, &mut missing);
                if let Err(error) = result {
                    crate::warn!("native shader object store: {error}");
                }
            }
            None => crate::warn!("native shader object store: VK_EXT_shader_object is unavailable"),
        }
        let by_store_id = store.by_store_id.values().filter(|id| id.is_some()).count();
        let elapsed = start.elapsed();
        crate::info!("NATIVE OBJECTS loaded={} compiled=0 incompatible={incompatible} missing={missing} us={} startup_seconds={:.6} by_store_id={by_store_id}",
            store.programs.len(), elapsed.as_micros(), elapsed.as_secs_f64());
        Some(store)
    }

    fn load_records(
        &mut self, c: &runtime_vk::Ctx, d: &Device, paths: &Paths, identity: &Identity,
        incompatible: &mut u64, missing: &mut u64,
    ) -> Result<(), String> {
        let misses = Manifest::read_misses(&paths.input)?;
        let initial = match super::child(&paths.input, "manifest.txt")?.exists() {
            true => Manifest::read(&paths.input)?,
            false => Manifest::default(),
        };
        let folder = Folder::new(&paths.store, identity)?;
        let rows = || initial.pairs.iter().chain(&misses.pairs)
            .flat_map(|(&family, rows)| rows.iter().map(move |row| (family, row)));
        let mut tried = BTreeSet::new();
        let mut unavailable = BTreeSet::new();
        for (family, row) in rows() {
            if !tried.contains(&row.id) {
                if self.programs.len() >= 512 {
                    unavailable.insert(row.id);
                    continue;
                }
                let Ok(program) = tool::read_program(&paths.input, row) else {
                    unavailable.insert(row.id);
                    continue;
                };
                tried.insert(row.id);
                unavailable.remove(&row.id);
                let headers = Headers::new(c, &program);
                let attempt = tool::attempt(&folder, row.id, headers, |b| b.validate(&program), |binaries| {
                    vulkan::load(c, d, &program, headers, &binaries.vs, binaries.fs.as_deref())
                });
                match attempt.result {
                    Ok((objects, _recipes)) => {
                        let vs_spec = program.vs.key_spec()?;
                        let ps_spec = program.ps.as_ref().map(StageRecord::key_spec).transpose()?;
                        let vs_key = StageKey::record(&program.vs, &vs_spec);
                        let ps_key = program.ps.as_ref().zip(ps_spec.as_ref()).map(|(p, spec)| StageKey::record(p, spec));
                        let prepared = objects.keep();
                        self.by_layout.insert(prepared.set_layout, row.id);
                        // The existing 512-program load bound fits in a u16.
                        let handle = self.handles.len() as u16;
                        self.handles.push(row.id);
                        self.programs.insert(row.id, Ready {
                            handle, prepared, headers, vs_id: row.vs, ps_id: row.ps, vs_key, ps_key, vs_spec, ps_spec,
                            bindings: program.bindings, store_ids: program.store_ids,
                            vs_write_bits: program.vs.write_bits, ps_write_bits: program.ps.and_then(|stage| stage.write_bits),
                        });
                    }
                    Err(ReloadError::Version) => {
                        *incompatible += 1;
                        crate::warn!("A7 STORE_VERSION prog={:016x} found=DSA7B002 expected=DSA7B003", row.id);
                    }
                    Err(ReloadError::Incompatible) => *incompatible += 1,
                    Err(_) => *missing += 1,
                }
            }
            if let Some(ready) = self.programs.get(&row.id) {
                if (ready.vs_id, ready.ps_id) == (row.vs, row.ps) {
                    let id = PairKey { family, vs: ready.vs_key, ps: ready.ps_key, push: ready.prepared.push };
                    self.families.insert(id, row.id);
                }
            }
        }
        *missing += unavailable.len() as u64;
        for (_, row) in rows() {
            self.index_row(row);
        }
        Ok(())
    }

    fn index_row(&mut self, row: &super::PairRow) {
        let programs = &self.programs;
        let ready = programs.get(&row.id);
        for &tag in &row.store_ids {
            if let NativeTag::Id(id) = tag {
                if ready.is_some_and(|pair| (pair.vs_id, pair.ps_id) != (row.vs, row.ps) || !pair.store_ids.contains(&tag)) {
                    continue;
                }
                let candidate = ready.map(|_| row.id);
                index_store_id(&mut self.by_store_id, id, candidate, |a, b| {
                    programs[&a].equivalent_objects(&programs[&b])
                });
            }
        }
    }

    pub(in crate::gpu) fn lookup_pair(&self, id: u64) -> Option<PreparedObjects> {
        self.programs.get(&id).map(|ready| ready.prepared)
    }

    fn lookup_store_id(&self, id: &StoreId) -> Option<&Ready> {
        self.programs.get(&self.by_store_id.get(id).copied().flatten()?)
    }

    pub(in crate::gpu) fn lookup_handle(&self, handle: u16) -> Option<PreparedObjects> {
        self.lookup_pair(*self.handles.get(usize::from(handle))?)
    }

    pub(in crate::gpu::native_pass) fn resource_facts(
        &self, handle: u16,
    ) -> Option<(StageResourceFacts<'_>, Option<StageResourceFacts<'_>>)> {
        let ready = self.programs.get(self.handles.get(usize::from(handle))?)?;
        let vertex = StageResourceFacts { code_hash: ready.vs_key.code_hash, write_bits: ready.vs_write_bits.as_deref() };
        let pixel = ready.ps_key.map(|stage| StageResourceFacts {
            code_hash: stage.code_hash, write_bits: ready.ps_write_bits.as_deref(),
        });
        Some((vertex, pixel))
    }

    pub(in crate::gpu::native_pass::direct) fn cached(
        &self, interface: &Interface<'_>, vertex: Spirv<'_>,
        geometry: Option<Spirv<'_>>, fragment: Option<Spirv<'_>>,
    ) -> Option<Result<GraphicsShaders, vk::Result>> {
        let [layout] = interface.set_layouts else { return None };
        let ready = self.programs.get(self.by_layout.get(layout)?)?;
        let expected = ready.prepared.interface();
        let same_ranges = interface.push_ranges.iter().map(|p| (p.stage_flags, p.offset, p.size))
            .eq(expected.push_ranges.iter().map(|p| (p.stage_flags, p.offset, p.size)));
        let matches = |stage: Spirv<'_>, header: super::BinaryHeader| {
            stage.required_subgroup_size.unwrap_or(0) == header.subgroup_size
                && words_hash(stage.words) == header.spirv_hash
        };
        let same_ps = match (fragment, ready.headers.fs) {
            (None, None) => true,
            (Some(stage), Some(header)) => matches(stage, header),
            _ => false,
        };
        Some(if geometry.is_none() && interface.layout_generation == expected.layout_generation
            && same_ranges && matches(vertex, ready.headers.vs) && same_ps
        {
            Ok(ready.prepared.shaders)
        } else {
            Err(vk::Result::ERROR_INITIALIZATION_FAILED)
        })
    }
}

impl Device {
    /// The C2 lookup uses the registration's native inputs. The caller can
    /// hand a walk back whole before emitting any commands.
    pub(crate) fn prepared_objects_by_store_id(&self, id: &StoreId) -> Result<(u16, PreparedObjects), StoreRefusal> {
        let store = self.store.as_ref().ok_or(StoreRefusal::Disabled)?;
        store.lookup_store_id(id).map(|ready| (ready.handle, ready.prepared)).ok_or_else(|| {
            store.misses.fetch_add(1, Relaxed);
            StoreRefusal::StoreMiss
        })
    }

    /// Legacy lookup. A miss queues the immutable input for the session-end writer.
    pub(crate) fn prepared_objects(
        &self, family: Family, vs: &Prepared, ps: Option<&Prepared>, push: bool,
    ) -> Result<PreparedObjects, StoreRefusal> {
        let store = self.store.as_ref().ok_or(StoreRefusal::Disabled)?;
        let ready = (|| {
            let vs_key = StageKey::live(vs)?;
            let ps_key = match ps {
                Some(stage) => Some(StageKey::live(stage)?),
                None => None,
            };
            let id = PairKey { family, vs: vs_key, ps: ps_key, push };
            let pair = store.families.get(&id)?;
            let ready = store.programs.get(pair)?;
            if vs.tr.spec != ready.vs_spec || ps.map(|p| &p.tr.spec) != ready.ps_spec.as_ref() {
                return None;
            }
            Some(ready.prepared)
        })();
        if let Some(ready) = ready {
            return Ok(ready);
        }
        store.misses.fetch_add(1, Relaxed);
        crate::gpu::native_pass::direct::capture::miss(family, vs, ps, push);
        Err(StoreRefusal::StoreMiss)
    }

    pub(crate) fn store_miss(&self) -> u64 {
        self.store.as_ref().map_or(0, |store| store.misses.load(Relaxed))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::native_pass::direct::store_id::{HeaderInputs, RegisteredStage, Unformed, VertexInputs};
    use std::num::NonZeroU64;

    fn id(location: u8) -> StoreId {
        let vs = RegisteredStage {
            content: NonZeroU64::new(11).unwrap(),
            ps_shader_control: None,
            inputs: HeaderInputs::Vertex(VertexInputs { wave64: true, instance_location: Some(location) }),
        };
        StoreId::new(vs, None, None, None, Err(Unformed::EarlyOk)).unwrap()
    }

    #[test]
    fn pair_ids_coalesce_only_for_equal_native_tuples() {
        let first = super::super::tests::sample();
        let mut second = super::super::tests::sample();
        let mut spec = second.vs.key_spec().unwrap();
        spec.reg_vars = !spec.reg_vars;
        second.vs.spec = spec.to_words();
        let a = first.id();
        let b = second.id();
        assert_ne!(a, b);

        let mut native = BTreeMap::new();
        index_store_id(&mut native, id(0), Some(a), |_, _| unreachable!());
        index_store_id(&mut native, id(1), Some(b), |_, _| unreachable!());
        assert_eq!(native.len(), 2);
        assert_eq!(native[&id(0)], Some(a));
        assert_eq!(native[&id(1)], Some(b));

        for (one, two) in [(a, b), (b, a)] {
            native.clear();
            index_store_id(&mut native, id(0), Some(one), |_, _| unreachable!());
            index_store_id(&mut native, id(0), Some(two), |_, _| first.vs.spirv_hash == second.vs.spirv_hash);
            assert_eq!(native.len(), 1);
            assert_eq!(native[&id(0)], Some(a.min(b)));

            native.clear();
            index_store_id(&mut native, id(0), Some(one), |_, _| unreachable!());
            index_store_id(&mut native, id(0), Some(two), |_, _| false);
            assert_eq!(native[&id(0)], None);
            index_store_id(&mut native, id(0), Some(one), |_, _| unreachable!());
            assert_eq!(native[&id(0)], None);
        }
    }
}
