//! The immutable shader-object cache handed to C2 at device startup.

use super::super::bindings::{ResourceWriteBits, StageResourceFacts};
use super::super::part::Refusal;
use super::super::plan::{self, Lowered, StageInput};
use super::recipe::{self, RecipeRow};
pub(in crate::gpu) use super::recipe::BindingClass;
use super::tool::{self, Folder, ReloadError};
use super::vulkan::{self, Headers, Identity, Modules};
use super::{Binding, Family, Manifest, NativeTag, PreparedObjects, PsFacts, StageRecord, checksum, independent_path, words_hash};
use crate::gpu::native_pass::direct::store_id::{MrtClass, MrtClasses, StoreId, recorded_shader_control};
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
pub(in crate::gpu::native_pass) const P7_STORE_MAGIC: &[u8; 8] = b"DSA7B005";

/// The most programs a store holds: what a handle (u16) names. The whole-game set (`wholeset`) holds tens of thousands;
/// the per-save stores hold hundreds and never reach it. (It was 512, the size of the per-save lists.)
pub(super) const MAX_PROGRAMS: usize = u16::MAX as usize + 1;
/// The recipe arena is addressed by u32 (`RecipeRange`): what its rows may total (checked as each program is added).
const MAX_ARENA_ROWS: usize = u32::MAX as usize;
const _: () = assert!(MAX_PROGRAMS <= u16::MAX as usize + 1);
/// The pairs a shared store loaded by the saved-frame replay admits (handles are u16): every pair of every save's list.
const SHARED_MAX_PROGRAMS: usize = 16384;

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

fn game_store_startup() -> bool {
    // Store preparation also calls load_whole to prove its binaries. It has no
    // loaded main module. The device's tool flag alone cannot identify a game.
    crate::loader::main_module().is_some() && crate::gpu::native_frame::selected()
}

fn store_spirv_requested(game_startup: bool, value: Option<&std::ffi::OsStr>) -> bool {
    game_startup && value == Some(std::ffi::OsStr::new("1"))
}

pub(super) fn store_spirv() -> bool {
    static REQUESTED: OnceLock<Option<std::ffi::OsString>> = OnceLock::new();
    store_spirv_requested(game_store_startup(), REQUESTED.get_or_init(|| std::env::var_os("DS_NATIVE_STORE_SPIRV")).as_deref())
}

fn log_store_shaders() {
    if game_store_startup() {
        super::super::work::log_store_shaders(store_spirv());
    }
}

#[cfg(test)]
#[test]
fn native_store_shader_mode_requires_exactly_one() {
    use std::ffi::OsStr;
    assert!(store_spirv_requested(true, Some(OsStr::new("1"))));
    assert!(!store_spirv_requested(false, Some(OsStr::new("1"))));
    for value in [None, Some(""), Some("0"), Some("true"), Some(" 1")] {
        assert!(!store_spirv_requested(true, value.map(OsStr::new)));
    }
}

/// The saved-frame replay's compute programs (lane F2's store form): the records and driver binaries of the
/// configured store, loaded with no compile.
pub(in crate::gpu) fn load_saved_compute(
    c: &runtime_vk::Ctx, loaded: impl FnMut(u64, ash::vk::ShaderEXT, &[u32]),
) -> Result<(super::compute::ComputeIndex, super::computevk::LoadReport), String> {
    let paths = PATHS.get().ok_or("native store not configured")?;
    let d = c.direct.as_ref().ok_or("VK_EXT_shader_object is unavailable")?;
    let folder = Folder::new(&paths.store, &Identity::query(c)?)?;
    super::computevk::load_observing(c, d, &folder, &paths.store, loaded)
}

/// Load a shared store's compute records. Live startup can rebuild a driver-rejected binary in memory.
pub(in crate::gpu) fn load_shared_compute(
    c: &runtime_vk::Ctx, shared_root: &Path, keys: &super::shared::KeyList, trusted: bool, rebuild_rejected: bool,
) -> Result<(super::compute::ComputeIndex, super::computevk::LoadReport), String> {
    load_shared_compute_observing(c, shared_root, keys, trusted, rebuild_rejected, load_threads(), |_, _, _| {})
}

pub(in crate::gpu) fn load_shared_compute_observing(
    c: &runtime_vk::Ctx, shared_root: &Path, keys: &super::shared::KeyList, trusted: bool, rebuild_rejected: bool, threads: usize,
    loaded: impl FnMut(u64, ash::vk::ShaderEXT, &[u32]),
) -> Result<(super::compute::ComputeIndex, super::computevk::LoadReport), String> {
    let result = load_shared_compute_inner(c, shared_root, keys, trusted, rebuild_rejected, threads, loaded);
    log_store_shaders();
    result
}

fn load_shared_compute_inner(
    c: &runtime_vk::Ctx, shared_root: &Path, keys: &super::shared::KeyList, trusted: bool, rebuild_rejected: bool, threads: usize,
    loaded: impl FnMut(u64, ash::vk::ShaderEXT, &[u32]),
) -> Result<(super::compute::ComputeIndex, super::computevk::LoadReport), String> {
    let d = c.direct.as_ref().ok_or("VK_EXT_shader_object is unavailable")?;
    let opened = Instant::now();
    let root = super::shared::SharedRoot::open(shared_root, &Identity::query(c)?, false)?;
    let root_us = opened.elapsed().as_micros();
    let (index, mut report) = super::computevk::load_shared_observing(c, d, &root, &keys.compute, trusted, rebuild_rejected, threads, loaded)?;
    report.root_us = root_us;
    if !report.absent.is_empty() {
        crate::warn!("compute load: {} keys have neither an entry nor a stored refusal ({}), first {:016x}", report.absent.len(), super::shared::STORE_ENTRY_ABSENT, report.absent[0]);
    }
    Ok((index, report))
}

/// The whole-game set's completion record under `shared_root` for this compatible device offer (`wholetool::trusted_record`): the build
/// writes it only after every record and binary of the set was lowered, made and read back, so a valid one means the load does not
/// lower again.
pub(in crate::gpu) fn whole_set_record(
    c: &runtime_vk::Ctx, shared_root: &Path,
) -> Result<(super::wholetool::SetRecord, super::shared::KeyList), String> {
    let identity = Identity::query(c)?;
    // The refusal names the identity part that differs from the store's device folders, so a boot on another device offer says which
    // (`wholetool::refusal_detail`); the caller reports it once, so it is not warned here as well.
    super::wholetool::trusted_record(shared_root, &identity)
        .map_err(|reason| super::wholetool::refusal_detail(shared_root, &identity, reason))
}

/// The whole-set proof used by preparation and live startup. Both load the exact manifest
/// without lowering compute records a second time. A diagnostic game boot creates
/// the objects directly from the sealed SPIR-V witnesses.
pub(in crate::gpu) struct WholeReload {
    pub graphics: NativeStore,
    pub compute: super::compute::ComputeIndex,
    pub report: super::computevk::LoadReport,
    pub coverage: WholeCoverage,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::gpu) struct WholeCoverage {
    pub graphics_loaded: usize,
    pub graphics_refused: usize,
    pub graphics_refusal_hash: u64,
    pub compute_loaded: usize,
}

pub(in crate::gpu) fn load_whole(
    c: &runtime_vk::Ctx, shared_root: &Path, keys: &super::shared::KeyList,
    loaded: impl FnMut(u64, ash::vk::ShaderEXT, &[u32]),
) -> Result<WholeReload, String> {
    if keys.graphics.is_empty() && keys.compute.is_empty() {
        return Err("the whole-game manifest has no graphics or compute keys".into());
    }
    let plan = plan_halves(load_threads_for(true), keys.graphics.len(), keys.compute.len());
    // Private bytes before and after the halves; the process also takes game guest allocations meanwhile.
    let private_mib = || crate::gpu::compbench::private_bytes() >> 20;
    let private_start = private_mib();
    let (graphics_ms, compute_ms) = (AtomicU64::new(0), AtomicU64::new(0));
    // An overlapped load shares its one worker budget between the halves (`wholetool::Governor`), so a worker the shorter half or a
    // barrier leaves idle runs the other half's items; the split above is where each half starts.
    let governor = plan.overlap.then(|| super::wholetool::Governor::new(plan.graphics + plan.compute));
    let halves_at = Instant::now();
    let halves = run_halves(
        plan.overlap,
        || {
            let _governed = governor.as_ref().map(|g| g.enter());
            let t = Instant::now();
            let graphics = NativeStore::load_shared_keys(c, shared_root, keys, SharedLoad::Whole, plan.graphics);
            graphics_ms.store(t.elapsed().as_millis() as u64, Relaxed);
            graphics
        },
        || {
            let _governed = governor.as_ref().map(|g| g.enter());
            let t = Instant::now();
            let compute = load_shared_compute_inner(c, shared_root, keys, true, false, plan.compute, loaded);
            compute_ms.store(t.elapsed().as_millis() as u64, Relaxed);
            compute
        },
    );
    let halves_us = halves_at.elapsed().as_micros() as u64;
    log_store_shaders();
    let (graphics, (compute, report)) = halves?;
    note_halves(plan, halves_us);
    if let Some((budget, peak, waits, waited_ms)) = governor.as_ref().map(|g| g.report()) {
        crate::info!("NFRAME LIVE store worker budget shared by the halves: budget={budget} most_running_at_once={peak} permit_waits={waits} permit_wait_ms_summed_over_workers={waited_ms}");
    }
    crate::info!(
        "NFRAME LIVE store halves {}: wall {} ms; graphics {} ms on {} workers, compute {} ms on {} workers (each half's own clock; a load that overlaps has its halves' walls sum past the wall), private_mib start={private_start} after_both={} (graphics programs {}, compute loaded {})",
        if plan.overlap { "overlapped" } else { "one after the other" }, halves_us / 1000, graphics_ms.load(Relaxed), plan.graphics,
        compute_ms.load(Relaxed), plan.compute, private_mib(), graphics.programs.len(), report.loaded
    );
    report.check_whole(keys.compute.len())?;
    let mut refusal_hash = super::Fnv::new();
    for (&key, &reason) in &graphics.key_refused {
        refusal_hash.u64(key);
        refusal_hash.u64(reason.len() as u64);
        refusal_hash.bytes(reason.as_bytes());
    }
    let coverage = WholeCoverage {
        graphics_loaded: graphics.programs.len(),
        graphics_refused: graphics.key_refused.len(),
        graphics_refusal_hash: refusal_hash.finish(),
        compute_loaded: report.loaded,
    };
    Ok(WholeReload { graphics, compute, report, coverage })
}

/// Runs the two independent halves of a whole-set load at the same time. Measured on the 24-thread card (pm11li: graphics 9,207 ms,
/// compute 13,504 ms, run one after the other), each half alone leaves threads idle at its own barriers (the graphics batches' tails, the
/// compute path scan and index build) and while its files are read; the other half's workers take those slots. Both halves still read and
/// verify every entry in full: nothing is skipped or trusted that the sequential load did not trust. The graphics half takes the new
/// thread (the stack the store thread gave it), the compute half stays on the caller, so the caller's `loaded` observer is untouched.
/// A failure is deterministic: both halves are always joined and the graphics half's error comes first, as in the sequential order; a
/// graphics panic is an error of its own name. Extra memory: one thread stack plus the second half's in-flight entries.
fn overlap_halves<G: Send, C>(
    graphics: impl FnOnce() -> Result<G, String> + Send, compute: impl FnOnce() -> Result<C, String>,
) -> Result<(G, C), String> {
    let (graphics, compute) = std::thread::scope(|s| {
        let handle = std::thread::Builder::new().name("nframe-store-graphics".into()).stack_size(8 << 20).spawn_scoped(s, graphics)
            .map_err(|e| format!("the graphics half of the whole-game load did not start: {e}"))?;
        let compute = compute();
        let graphics = handle.join().unwrap_or_else(|_| Err(GRAPHICS_HALF_PANICKED.to_string()));
        Ok::<_, String>((graphics, compute))
    })?;
    Ok((graphics?, compute?))
}

const GRAPHICS_HALF_PANICKED: &str = "the graphics half of the whole-game load panicked";

/// Run the halves as `overlap_halves` does, or (a budget with no second worker to give, or a half with nothing to load) one after the
/// other on the caller in the sequential order: graphics first, and a graphics failure ends the load before the compute half reads a
/// file. A graphics panic is the same named error either way.
fn run_halves<G: Send, C>(
    overlap: bool, graphics: impl FnOnce() -> Result<G, String> + Send, compute: impl FnOnce() -> Result<C, String>,
) -> Result<(G, C), String> {
    if overlap {
        return overlap_halves(graphics, compute);
    }
    let graphics = std::panic::catch_unwind(std::panic::AssertUnwindSafe(graphics))
        .unwrap_or_else(|_| Err(GRAPHICS_HALF_PANICKED.to_string()))?;
    Ok((graphics, compute()?))
}

/// What one key of the compute half costs against one of the graphics half, from the pm11ni live load (graphics: 14,026 keys, 181 s of
/// worker time; compute: 10,691 keys, 262 s): the split below follows the work, not the key count.
const COMPUTE_KEY_WEIGHT: usize = 2;

/// How a whole-game load spends its worker budget (`load_threads_for(true)`: the user's `DS_LOAD_THREADS`, else the machine's).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct HalfPlan {
    overlap: bool,
    graphics: usize,
    compute: usize,
}

/// The budget is the most pool workers both halves may run at once: measured, each half alone already keeps 13 (graphics) and 20
/// (compute) of 24 threads busy in its read and driver calls, so two full pools only fight over the CPU, the disk and the driver and
/// inflate every per-thread clock. An overlapped load splits the budget by the work each half has (at least one worker each, the sum
/// exactly the budget); the threads that coordinate (the compute half's caller, the graphics half's store thread, the in-order
/// admission) are not pool workers. With a budget of one, or a half with no keys, nothing is shared and each half is the whole budget.
fn plan_halves(budget: usize, graphics_keys: usize, compute_keys: usize) -> HalfPlan {
    let budget = budget.max(1);
    if budget < 2 || graphics_keys == 0 || compute_keys == 0 {
        return HalfPlan { overlap: false, graphics: budget, compute: budget };
    }
    let (g, c) = (graphics_keys, compute_keys.saturating_mul(COMPUTE_KEY_WEIGHT));
    let graphics = (budget as u128 * g as u128 / (g as u128 + c as u128)) as usize;
    let graphics = graphics.clamp(1, budget - 1);
    HalfPlan { overlap: true, graphics, compute: budget - graphics }
}

/// The last whole-game load's overlap, for the live phase line: wall in us (0: none overlapped) and the two pools.
static HALVES: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

fn note_halves(plan: HalfPlan, wall_us: u64) {
    HALVES[0].store(if plan.overlap { wall_us.max(1) } else { 0 }, Relaxed);
    HALVES[1].store(plan.graphics as u64, Relaxed);
    HALVES[2].store(plan.compute as u64, Relaxed);
}

/// A load that is not a whole-game one has no overlap to report (`NativeStore::load_shared_all` clears the last whole load's note).
pub(super) fn clear_halves() {
    HALVES[0].store(0, Relaxed);
}

/// `Some((wall ms, graphics workers, compute workers))` when the whole-game load ran its halves at the same time, else None.
pub(in crate::gpu) fn overlapped_halves() -> Option<(u64, u64, u64)> {
    let wall_us = HALVES[0].load(Relaxed);
    (wall_us != 0).then(|| (wall_us / 1000, HALVES[1].load(Relaxed), HALVES[2].load(Relaxed)))
}

/// What the graphics half of a shared load spent, in ms, for the live store line: [key lists read, store root and conflicts, threaded
/// stage passes (wall), in-order admission, P7 validation, the whole `load_shared_keys`], plus the sums over threads of the record
/// read, module index, binary read and object creation.
pub(in crate::gpu) fn graphics_load_ms() -> ([u64; 6], [u64; 4]) {
    let ms = |slot: usize| LOAD_US[slot].load(Relaxed) / 1000;
    ([ms(5), ms(7), ms(6), ms(4), ms(8), ms(9)], [ms(0), ms(1), ms(2), ms(3)])
}

/// The lax store's compute programs for the keys of a save, and the forms each entry records (`lax.txt`; test side only,
/// `store/lax.rs`): `load_shared_compute`, and each entry's own file read.
pub(in crate::gpu) fn load_lax_compute(
    c: &runtime_vk::Ctx, lax_root: &Path, keys: &super::shared::KeyList,
) -> Result<(super::compute::ComputeIndex, super::computevk::LoadReport, std::collections::BTreeMap<u64, Vec<&'static str>>), String> {
    let d = c.direct.as_ref().ok_or("VK_EXT_shader_object is unavailable")?;
    let root = super::shared::SharedRoot::open(lax_root, &Identity::query(c)?, false)?;
    let (index, report) = super::computevk::load_shared(c, d, &root, &keys.compute, false, false)?;
    let mut forms = std::collections::BTreeMap::new();
    for &k in &keys.compute {
        if root.has_entry(k) {
            let file = super::child(&root.entry_dir(k)?, super::lax::ENTRY_FILE)?;
            let text = std::fs::read_to_string(&file).map_err(|e| format!("{}: {e}", file.display()))?;
            forms.insert(k, super::lax::parse_entry(&text));
        }
    }
    Ok((index, report, forms))
}

/// The saved-frame replay's store (`native_frame::savedstore`): the store root and the capture folder it was built
/// from, both chosen by the caller (no game, no protected store to compare with). The two must not overlap.
pub(in crate::gpu) fn configure_saved(store: &Path, input: &Path) -> Result<(), String> {
    let input = super::independent_path(input, store)?;
    PATHS.set(Paths { store: store.to_path_buf(), input }).map_err(|_| "native store already configured".to_string())
}

/// The configured store root and capture folder, once `configure` accepted them.
pub(super) fn paths() -> Option<(&'static Path, &'static Path)> {
    PATHS.get().map(|paths| (paths.store.as_path(), paths.input.as_path()))
}

pub(crate) fn stamp_enabled() -> bool {
    STAMP_ENABLED.load(Relaxed)
}

/// Microseconds the shared load spent per phase (record read and decode, module index, binary read, object creation,
/// the rest of the admission): one row in the load line, so a slow load names its phase.
/// Slots 5 to 9 are the graphics half's own clocks: the key lists read, the threaded stage passes' wall, the store root opened and its
/// conflict list read, the P7 validation, and the whole `load_shared_keys`.
static LOAD_US: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];
fn phase(slot: usize, since: Instant) { LOAD_US[slot].fetch_add(since.elapsed().as_micros() as u64, Relaxed); }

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
    vs_key: StageKey,
    ps_key: Option<StageKey>,
    vs_spec: Spec,
    ps_spec: Option<Spec>,
    bindings: Vec<Binding>,
    vs_write_bits: Option<Vec<ResourceWriteBits>>,
    ps_write_bits: Option<Vec<ResourceWriteBits>>,
    vs_recipe: RecipeRange,
    ps_recipe: Option<RecipeRange>,
    ps_shader_control: Option<u32>,
    pops_delivery_mask: u32,
}

#[derive(Clone, Copy)]
struct RecipeRange {
    start: u32,
    count: u32,
}

impl RecipeRange {
    fn append(arena: &mut Vec<RecipeRow>, rows: Vec<RecipeRow>) -> Self {
        // Each file was checked against MAX_ROWS before allocation. No more
        // than MAX_PROGRAMS pairs can reach this point.
        let range = Self { start: arena.len() as u32, count: rows.len() as u32 };
        arena.extend(rows);
        range
    }

    fn rows(self, arena: &[RecipeRow]) -> &[RecipeRow] {
        &arena[self.start as usize..(self.start + self.count) as usize]
    }
}

impl Ready {
    fn stage_spec(&self, stage: rdna::translate::Stage, code_hash: u64) -> Option<&Spec> {
        use rdna::translate::Stage;
        let (key, spec) = match stage {
            Stage::Vertex | Stage::MeshGs(_) | Stage::TessEval => (self.vs_key, &self.vs_spec),
            Stage::Fragment => (self.ps_key?, self.ps_spec.as_ref()?),
            Stage::Compute => return None,
        };
        (key.code_hash == code_hash && spec.stage == stage).then_some(spec)
    }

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

#[derive(Clone, Copy)]
pub(in crate::gpu::native_pass) struct SavedStagePlan<'a> {
    pub facts: StageResourceFacts<'a>,
    pub rows: &'a [RecipeRow],
}

#[derive(Clone, Copy)]
pub(in crate::gpu::native_pass) struct SavedPlan<'a> {
    pub vertex: SavedStagePlan<'a>,
    pub pixel: Option<(SavedStagePlan<'a>, u32)>,
    pub ps_facts: Option<PsFacts>,
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum Poison {
    Annotation,
    BinaryVersion,
    PixelInputControl,
    MrtExportClassUnknown,
    MissingRecipe,
    Unavailable,
    ObjectsDiffer,
    RecipeDiffers,
    ShaderControl,
    PixelOrder(&'static str),
    ShaderModule(&'static str),
}

impl Poison {
    fn label(self) -> &'static str {
        match self {
            Self::Annotation => "annotation_differs",
            Self::BinaryVersion => "binary_version",
            Self::PixelInputControl => tool::PIXEL_INPUT_CONTROL,
            Self::MrtExportClassUnknown => Refusal::MrtExportClassUnknown.name(),
            Self::MissingRecipe => "recipe_unavailable",
            Self::Unavailable => "candidate_unavailable",
            Self::ObjectsDiffer => "objects_differ",
            Self::RecipeDiffers => "recipe_differs",
            Self::ShaderControl => "shader_control_differs",
            Self::PixelOrder(name) => name,
            Self::ShaderModule(name) => name,
        }
    }
}

/// Unavailable or incompatible alternatives leave an ambiguous shader store id refused.
/// Equivalent aliases choose the same pair regardless of manifest order.
fn index_store_id(
    index: &mut BTreeMap<StoreId, Result<u64, Poison>>, id: StoreId, candidate: Result<u64, Poison>,
    equivalent: impl FnOnce(u64, u64) -> Result<(), Poison>,
) {
    use std::collections::btree_map::Entry;
    match index.entry(id) {
        Entry::Vacant(entry) => { entry.insert(candidate); }
        Entry::Occupied(mut entry) => {
            let merged = match (*entry.get(), candidate) {
                (Ok(a), Ok(b)) if a == b => Ok(a),
                (Ok(a), Ok(b)) => equivalent(a, b).map(|()| a.min(b)),
                (Err(a), Err(b)) => Err(a.min(b)),
                (Err(reason), _) | (_, Err(reason)) => Err(reason),
            };
            entry.insert(merged);
        }
    }
}

/// Proof issued by the completed startup loader, after binary and recipe validation.
#[derive(Clone, Copy)]
pub(in crate::gpu::native_pass) struct P7StoreReady(());

#[derive(Clone, Copy, Default)]
pub(in crate::gpu::native_pass) enum P7StoreLoad {
    #[default]
    Incompatible,
    P3a19Missing,
    Ready(P7StoreReady),
}

impl P7StoreLoad {
    fn validated(magic: &[u8; 8], lowered: &[Result<Lowered, Refusal>]) -> Self {
        if magic != P7_STORE_MAGIC || lowered.is_empty() {
            return Self::Incompatible;
        }
        // B005 carries the versioned Stores row. The .19 lowering treats unbound
        // stores as writes. Older recipes and unknown classifier versions give no proof.
        if lowered.iter().flatten().any(p7_store_facts) {
            Self::Ready(P7StoreReady(()))
        } else {
            Self::P3a19Missing
        }
    }
}

fn p7_store_facts(lowered: &Lowered) -> bool {
    let facts = |stage: &plan::LoweredStage| {
        let no_address_stores = stage.stores?.no_address_stores();
        (no_address_stores || (stage.write_slots.is_none() && lowered.writes_resource)).then_some(no_address_stores)
    };
    let Some(vertex) = facts(&lowered.vertex) else { return false; };
    let pixel = lowered.pixel.as_ref().map_or(Some(true), |(stage, _)| facts(stage));
    pixel.is_some_and(|pixel| lowered.writes.is_none_or(|writes| writes.no_address_stores == [vertex, pixel]))
}

/// Each ready pair has one set layout and one compatible pipeline layout.
/// A lookup borrows this immutable cache for the lifetime of the device.
#[derive(Default)]
pub(in crate::gpu) struct NativeStore {
    programs: BTreeMap<u64, Ready>,
    handles: Vec<u64>,
    families: BTreeMap<PairKey, u64>,
    by_layout: BTreeMap<vk::DescriptorSetLayout, u64>,
    by_pipeline_layout: BTreeMap<vk::PipelineLayout, u64>,
    by_store_id: BTreeMap<StoreId, Result<u64, Poison>>,
    recipes: Vec<RecipeRow>,
    /// The pure lowering of each handle's recipes, by handle. A refusal keeps its name.
    lowered: Vec<Result<Lowered, Refusal>>,
    p7: P7StoreLoad,
    /// The first stage that refused lowering, by handle; `-` for a pair that lowered.
    lower_stages: Vec<&'static str>,
    mrt_classes: Vec<MrtClasses>,
    misses: AtomicU64,
    /// Why a record of the capture folder did not load, by the code hashes of its two stages and the vertex stage's
    /// start-instance SGPR (`Spec::base_instance_sgpr`: the form it was built in; the saved-frame replay finds a pair
    /// by them). Only records whose capture could be read are here.
    refused: BTreeMap<(u64, Option<u64>, Option<u16>), &'static str>,
    /// The shared store (`shared`): why a key of the save's list has no pair, by the key (the name a lookup answers).
    key_refused: BTreeMap<u64, &'static str>,
    /// The keys two builds of the shared store disagreed on (`store_key_conflict`).
    conflicts: BTreeSet<u64>,
    /// How many pairs this store admits: None the game's startup bound (`MAX_PROGRAMS`), Some a shared store the replay loads (a save's
    /// list holds a pair in each vertex form and in the dyn_buffers form, and every pair costs its shader objects, at most
    /// `SHARED_MAX_PROGRAMS` for the u16 handles).
    cap: Option<usize>,
}

/// What the saved-frame replay needs of a loaded pair: the objects, and the resources each stage binds.
pub(in crate::gpu) struct GraphicsEntry {
    pub objects: PreparedObjects,
    /// The pixel stage was built with the early depth and stencil tests (`Spec::early_tests`, from the game's own
    /// DEPTH_BEFORE_SHADER bit); false without a pixel stage.
    pub ps_early_tests: bool,
    /// The order of the depth and stencil tests the pixel stage declares (`Spec::tests_declare`); Nothing without a pixel stage.
    pub ps_tests_declare: rdna::translate::TestsDeclare,
    /// The pixel stage declares the pixel interlock (`Spec::pops_interlock`); false without a pixel stage.
    pub ps_pops_interlock: bool,
    pub pops_delivery_mask: u32,
    /// Whether each stage's module (vertex, pixel) leaves its f32 denormals to the device: the stage's own float mode against what the
    /// device reports it offers (`spirv_code::denorm32_left`; the device's offers are in the store's key, so the answer is the one the
    /// store was made for). False for a stage with no float mode and for a missing pixel stage.
    pub denorm32_left: [bool; 2],
    pub vertex: Vec<StoredBinding>,
    pub pixel: Vec<StoredBinding>,
    /// The class of each slot the pixel stage exports (None: not exported), checked against the draw's targets.
    pub mrt: MrtClasses,
}

/// One Binding row of a stage's recipe: the descriptor slot, the translator's resource index, what it is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) struct StoredBinding {
    pub slot: u32,
    pub res: u32,
    pub kind: recipe::BindingClass,
    pub written: bool,
}

impl NativeStore {
    #[cfg(test)]
    pub(in crate::gpu) fn draw_lookup_fixture(code: &[u32]) -> (Self, u64) {
        let mut record = super::tests::sample();
        record.vs.code = code.to_vec();
        record.vs.code_hash = crate::gpu::shaders::hash_words(code);
        let spec = record.vs.key_spec().unwrap();
        let translated = crate::gpu::shaders::translate_native_code_unkept(code, record.vs.code_hash, spec.clone()).unwrap();
        (record.flags, record.sgpr_pc, record.bindings) = super::layout::layout(&translated, None, record.push);
        record.vs.spirv_hash = words_hash(&crate::gpu::spirv_code::module_code_for_objects(&translated.out.spirv));
        record.vs.write_bits = Some(translated.plan.resources.iter().map(|resource| ResourceWriteBits {
            written: resource.written,
            global: match resource.kind {
                rdna::analysis::ResKind::Buffer => Some(false),
                rdna::analysis::ResKind::Global => Some(true),
                _ => None,
            },
        }).collect());
        let checked = vulkan::Sources::check(&record).unwrap();
        assert!(checked.hashes_match && checked.input_hashes_match);
        let sources = checked.sources.unwrap();
        let c = crate::gpu::vk::ctx();
        let headers = Headers::new(c, &record, sources.modules());
        let (objects, _) = sources.create(c, c.direct.as_ref().unwrap(), &record, headers).unwrap();
        let id = record.id();
        let entry = Staged {
            objects, headers, vs_spec: spec, ps_spec: None, recipes: sources.recipes,
            mrt_classes: [None; 8], ps_shader_control: None, pops_delivery_mask: 0,
        };
        let mut store = Self::default();
        let mut missing = 0;
        assert_eq!(store.admit(id, &record, entry, &mut missing).unwrap(), Ok(id));
        assert_eq!(missing, 0);
        (store, record.vs.code_hash)
    }

    #[cfg(test)]
    pub(in crate::gpu) fn linked_form_fixture() -> (Self, [PreparedObjects; 2], u64, u64) {
        use ash::vk::Handle;
        use rdna::translate::{MeshOut, PsInput, Stage};
        let program = super::tests::sample();
        let mut store = Self::default();
        let mut add = |id, input: PsInput| {
            let mut vs_spec = program.vs.key_spec().unwrap();
            vs_spec.stage = Stage::MeshGs(MeshOut::Triangles);
            let mut ps_spec = crate::gpu::native_frame::stagedecode::common_spec_of(&Default::default(), Stage::Fragment);
            ps_spec.ps_inputs = vec![input];
            let vs_key = StageKey::record(&program.vs, &vs_spec);
            let ps_key = StageKey { code_hash: 77, translation: 11, header: 12 };
            let objects = PreparedObjects::plain(
                GraphicsShaders { vertex: vk::ShaderEXT::from_raw(1), fragment: vk::ShaderEXT::from_raw(2), geometry: vk::ShaderEXT::null() },
                vk::DescriptorSetLayout::null(), vk::PipelineLayout::from_raw(id), id, false, false,
            );
            let header = super::BinaryHeader {
                stage: 1, next_stage: 0, spirv_hash: 1, bindings_hash: 2, subgroup_size: 0, ps_facts: PsFacts::default(),
            };
            store.by_pipeline_layout.insert(objects.pipeline_layout, id);
            store.programs.insert(id, Ready {
                handle: 0, prepared: objects, headers: Headers { vs: header, fs: None },
                vs_key, ps_key: Some(ps_key), vs_spec, ps_spec: Some(ps_spec), bindings: Vec::new(),
                vs_write_bits: None, ps_write_bits: None, vs_recipe: RecipeRange { start: 0, count: 0 },
                ps_recipe: None, ps_shader_control: None, pops_delivery_mask: 0,
            });
            objects
        };
        let input = PsInput { param: 0, flat: false, default: None };
        let pairs = [add(1, input), add(2, PsInput { default: Some(2), ..input })];
        (store, pairs, program.vs.code_hash, 77)
    }

    pub(in crate::gpu) fn load(c: &runtime_vk::Ctx) -> Option<Self> {
        Self::load_flat(c, None)
    }

    pub(in crate::gpu) fn load_flat(c: &runtime_vk::Ctx, receipts: Option<&mut super::receipts::FlatStops>) -> Option<Self> {
        let paths = PATHS.get()?;
        let start = Instant::now();
        let mut store = Self::default();
        let (mut incompatible, mut missing) = (0, 0);
        match c.direct.as_ref() {
            Some(d) => {
                let result = Identity::query(c).map_err(str::to_owned).and_then(|identity| {
                    store.load_records(c, d, paths, &identity, &mut incompatible, &mut missing, receipts)
                });
                match result {
                    Ok(()) => store.p7 = P7StoreLoad::validated(super::BINARY_MAGIC, &store.lowered),
                    Err(error) => crate::warn!("native shader object store: {error}"),
                }
            }
            None => crate::warn!("native shader object store: VK_EXT_shader_object is unavailable"),
        }
        let by_store_id = store.by_store_id.values().filter(|id| id.is_ok()).count();
        let elapsed = start.elapsed();
        crate::info!("NATIVE OBJECTS loaded={} compiled=0 incompatible={incompatible} missing={missing} us={} startup_seconds={:.6} by_store_id={by_store_id}",
            store.programs.len(), elapsed.as_micros(), elapsed.as_secs_f64());
        let stage_rows = store.programs.values().map(|pair| pair.vs_recipe.count.max(pair.ps_recipe.map_or(0, |r| r.count))).max().unwrap_or(0);
        crate::info!("A7 STORE_PLAN_CAP rows={}/{MAX_ARENA_ROWS} stage_rows={stage_rows}/{}", store.recipes.len(), recipe::MAX_ROWS);
        // The SGPR witness's switch is read here once, at store load (it is off unless asked).
        let _ = super::super::sgpr_witness::enabled();
        let lowered = store.lowered.iter().filter(|result| result.is_ok()).count();
        crate::info!("A7 STORE_LOWERED ok={lowered} refused={}", store.lowered.len() - lowered);
        for row in lower_refused_rows(store.handles.iter().zip(&store.lowered).zip(&store.lower_stages)
            .map(|((&id, result), &stage)| (id, result.as_ref().err().map(|&refusal| (refusal, stage))))) {
            crate::info!("{row}");
        }
        for row in lowered_sgpr_rows(store.handles.iter().zip(&store.lowered).map(|(&id, result)| (id, result.as_ref().ok()))) {
            crate::info!("{row}");
        }
        crate::info!("{}", super::super::plan::PAIR_WRITES_COST.row());
        crate::info!("{}", super::super::plan::DESCRIPTOR_CHECK_COST.row());
        Some(store)
    }

    pub(in crate::gpu::native_pass) fn p7_load(&self) -> P7StoreLoad { self.p7 }

    pub(in crate::gpu::native_pass) fn p7_compatible_handle(&self, handle: u16) -> bool {
        self.lowered(handle).is_some_and(|result| result.is_ok_and(p7_store_facts))
    }

    #[cfg(test)]
    pub(in crate::gpu::native_pass) fn p7_fixture(
        completed: bool, magic: &[u8; 8], lowered: Vec<Result<Lowered, Refusal>>,
    ) -> Self {
        let p7 = if completed { P7StoreLoad::validated(magic, &lowered) } else { P7StoreLoad::Incompatible };
        Self { lowered, p7, ..Self::default() }
    }

    #[cfg(test)]
    pub(in crate::gpu::native_pass) fn p7_fixture_lowering(mask: u32, classifier_version: u32) -> Lowered {
        use recipe::RecipeOp::{Sgpr, Stage, Stores};
        let mut spec = super::tests::sample().vs.key_spec().unwrap();
        spec.user_sgprs = 0;
        let rows = [
            RecipeRow { op: Stage, flags: 1, a: u32::from(spec.user_base), b: 0, c: 6 },
            RecipeRow { op: Sgpr, flags: 0, a: 0, b: 0, c: 0 },
            RecipeRow { op: Stores, flags: 0, a: mask, b: 1, c: classifier_version },
        ];
        lower_loaded(&rows, StageSource {
            range: Some(RecipeRange { start: 0, count: rows.len() as u32 }),
            spec: &spec, write_bits: Some(&[]), code_hash: 1,
        }, None, false).unwrap()
    }

    fn load_records(
        &mut self, c: &runtime_vk::Ctx, d: &Device, paths: &Paths, identity: &Identity,
        incompatible: &mut u64, missing: &mut u64, mut receipts: Option<&mut super::receipts::FlatStops>,
    ) -> Result<(), String> {
        let misses = Manifest::read_misses(&paths.input)?;
        let initial = match super::child(&paths.input, "manifest.txt")?.exists() {
            true => Manifest::read(&paths.input)?,
            false => Manifest::default(),
        };
        let folder = Folder::new(&paths.store, identity)?;
        let mut by_capture = BTreeMap::<u64, Vec<_>>::new();
        for (&family, rows) in initial.pairs.iter().chain(&misses.pairs) {
            for row in rows {
                by_capture.entry(row.id).or_default().push((family, row));
            }
        }
        let mut indexes = BTreeMap::new();
        let mut missing_indexes = BTreeSet::new();
        let mut attempted = BTreeMap::new();
        for (captured, mut rows) in by_capture {
            let has_pixel = rows.iter().any(|(_, row)| row.ps.is_some());
            let raw = match folder.read_capture(&paths.input, captured, has_pixel) {
                Ok(raw) => raw,
                Err(error) => {
                    let reason = load_refusal(error, captured, incompatible, missing);
                    for (_, row) in rows { self.index_row(row, Err(reason)); }
                    continue;
                }
            };
            rows.retain(|&(_, row)| {
                let valid = tool::validate_row(&raw, row).is_ok();
                if !valid { self.index_row(row, Err(Poison::Annotation)); }
                valid
            });
            if rows.is_empty() { continue; }
            // A record whose spec cannot be read has no form to be refused in: it is a `store_miss` for both.
            let form = raw.vs.key_spec().ok().map(|spec| spec.base_instance_sgpr);
            let codes = (raw.vs.code_hash, raw.ps.as_ref().map(|ps| ps.code_hash));
            let program = match tool::canonical_program(raw) {
                Ok(program) => program,
                Err(reason) => {
                    *missing += 1;
                    let poison = if reason == tool::PIXEL_INPUT_CONTROL {
                        crate::warn!("A7 PROGRAM_REFUSED prog={captured:016x} reason={reason}");
                        Poison::PixelInputControl
                    } else if let Some(name) = tool::pixel_order_refusal(&reason) {
                        Poison::PixelOrder(name)
                    } else {
                        Poison::Annotation
                    };
                    if let Some(form) = form {
                        let key = (codes.0, codes.1, form);
                        self.refused.insert(key, poison.label());
                        if let Some(origins) = receipts.as_deref_mut() {
                            origins.record(key, poison.label(), None);
                        }
                    }
                    for (_, row) in rows { self.index_row(row, Err(poison)); }
                    continue;
                }
            };
            let id = program.id();
            let index = indexes.entry(id).or_insert_with(|| {
                folder.modules(id, &[captured], program.ps.is_some())
                    .map_err(|error| {
                        if matches!(error, ReloadError::Missing) {
                            if receipts.is_some() {
                                missing_indexes.insert(id);
                            }
                            if p7_unbuilt_export_refused(&program) {
                                *missing += 1;
                                return Poison::MrtExportClassUnknown;
                            }
                        }
                        load_refusal(error, captured, incompatible, missing)
                    })
            });
            let candidate = match index {
                Ok(index) if index.accepts(&program) => match attempted.entry(id) {
                    std::collections::btree_map::Entry::Occupied(entry) => *entry.get(),
                    std::collections::btree_map::Entry::Vacant(entry) => *entry.insert(
                        self.load_record(c, d, &folder, captured, id, &program, index.modules, incompatible, missing)?),
                },
                Ok(_) => Err(Poison::Annotation),
                Err(reason) => Err(*reason),
            };
            let candidate = candidate.and_then(|ready| {
                let loaded = &self.programs[&ready];
                let write_bits = (program.vs.write_bits.as_ref(), program.ps.as_ref().and_then(|ps| ps.write_bits.as_ref()));
                (write_bits == (loaded.vs_write_bits.as_ref(), loaded.ps_write_bits.as_ref()))
                    .then_some(ready).ok_or(Poison::RecipeDiffers)
            });
            if let (Err(poison), Some(form)) = (candidate, form) {
                let key = (codes.0, codes.1, form);
                let name = refusal_name(poison, &program);
                self.refused.insert(key, name);
                if let Some(origins) = receipts.as_deref_mut() {
                    origins.record(key, name, missing_indexes.contains(&id).then_some(id));
                }
            }
            for (family, row) in rows {
                if let Ok(id) = candidate {
                    let ready = &self.programs[&id];
                    let key = PairKey { family, vs: ready.vs_key, ps: ready.ps_key, push: ready.prepared.push };
                    self.families.insert(key, id);
                }
                self.index_row(row, candidate);
            }
        }
        for (&id, result) in &self.by_store_id {
            if let Err(reason) = result {
                crate::warn!("A7 STORE_POISONED store_id={} reason={}", NativeTag::Id(id), reason.label());
            }
        }
        Ok(())
    }

    fn load_record(
        &mut self, c: &runtime_vk::Ctx, d: &Device, folder: &Folder, captured: u64, id: u64,
        program: &super::Program, modules: Modules, incompatible: &mut u64, missing: &mut u64,
    ) -> Result<Result<u64, Poison>, String> {
        if self.programs.len() >= self.cap.unwrap_or(MAX_PROGRAMS) {
            *missing += 1;
            return Ok(Err(Poison::Unavailable));
        }
        let staged = match stage_record(c, d, folder, captured, id, program, modules, incompatible, missing, false, false)? {
            Ok(staged) => staged,
            Err(poison) => return Ok(Err(poison)),
        };
        self.admit(id, program, staged, missing)
    }

    /// The second half of a record's load: the part that changes the store (handles, recipes, lowering), in key order.
    fn admit(
        &mut self, id: u64, program: &super::Program, staged: Staged<'_>, missing: &mut u64,
    ) -> Result<Result<u64, Poison>, String> {
        let Staged { objects, recipes, headers, vs_spec, ps_spec, mrt_classes, ps_shader_control, pops_delivery_mask } = staged;
        // Handles are u16 and recipe rows are addressed by u32: a program past either is not admitted.
        if self.handles.len() >= MAX_PROGRAMS {
            *missing += 1;
            return Ok(Err(Poison::Unavailable));
        }
        let vs_key = StageKey::record(&program.vs, &vs_spec);
        let ps_key = program.ps.as_ref().zip(ps_spec.as_ref()).map(|(stage, spec)| StageKey::record(stage, spec));
        if self.recipes.len() + recipes.vs.len() + recipes.fs.as_ref().map_or(0, Vec::len) > MAX_ARENA_ROWS {
            *missing += 1;
            return Ok(Err(Poison::Unavailable));
        }
        let prepared = objects.keep();
        let handle = self.handles.len() as u16;
        let vs_recipe = RecipeRange::append(&mut self.recipes, recipes.vs);
        let ps_recipe = recipes.fs.map(|rows| RecipeRange::append(&mut self.recipes, rows));
        let lowered = lower_loaded(&self.recipes, StageSource {
            range: Some(vs_recipe), spec: &vs_spec, write_bits: program.vs.write_bits.as_deref(), code_hash: vs_key.code_hash,
        }, program.ps.as_ref().zip(ps_spec.as_ref()).zip(ps_key).zip(ps_shader_control).map(|(((record, spec), key), word)| {
            (StageSource { range: ps_recipe, spec, write_bits: record.write_bits.as_deref(), code_hash: key.code_hash }, word)
        }), program.ps.is_some()).map(|mut lowered| {
            let pixel = program.ps.as_ref().zip(ps_spec.as_ref()).map(|(stage, spec)| (&stage.code[..], spec));
            plan::check_descriptor_words(&mut lowered, (&program.vs.code, &vs_spec), pixel);
            lowered
        });
        let (lowered, lower_stage) = match lowered {
            Ok(lowered) => (Ok(lowered), "-"),
            Err((refusal, stage)) => (Err(refusal), stage),
        };
        self.by_layout.insert(prepared.set_layout, id);
        self.by_pipeline_layout.insert(prepared.pipeline_layout, id);
        self.handles.push(id);
        self.lowered.push(lowered);
        self.lower_stages.push(lower_stage);
        self.mrt_classes.push(mrt_classes);
        self.programs.insert(id, Ready {
            handle, prepared, headers, vs_key, ps_key, vs_spec, ps_spec,
            bindings: program.bindings.clone(), vs_write_bits: program.vs.write_bits.clone(),
            ps_write_bits: program.ps.as_ref().and_then(|stage| stage.write_bits.clone()),
            vs_recipe, ps_recipe, ps_shader_control, pops_delivery_mask,
        });
        Ok(Ok(id))
    }

    fn index_row(&mut self, row: &super::PairRow, candidate: Result<u64, Poison>) {
        for id in row.store_ids.iter().filter_map(|tag| tag.formed()) {
            index_store_id(&mut self.by_store_id, id, candidate, |a, b| {
                equivalent(&self.programs[&a], &self.programs[&b], &self.recipes)
            });
        }
    }

    pub(in crate::gpu::native_pass) fn p7_pair_refusal(&self, id: &StoreId) -> Refusal {
        match self.by_store_id.get(id) {
            Some(Err(Poison::PixelInputControl)) => Refusal::PixelInputControl,
            Some(Err(Poison::MrtExportClassUnknown)) => Refusal::MrtExportClassUnknown,
            _ => Refusal::StoreMiss,
        }
    }

    pub(in crate::gpu::native_pass) fn mrt_classes(&self, handle: u16) -> Option<&MrtClasses> {
        self.mrt_classes.get(usize::from(handle))
    }

    /// The pair whose stages have these code hashes (`Prepared::code_hash`), for the saved-frame replay: its
    /// objects and bindings, or the name of why the capture's record did not load, else `store_miss`.
    /// `instance_slot` is the form of the vertex stage: None the plain form, Some(slot) the base-instance form that
    /// takes the draw's start instance from user-data word `slot` (`Spec::base_instance_sgpr` = 8 + slot). A pair
    /// built in the other form is never an answer (not a hit, not a refusal name).
    pub(in crate::gpu) fn graphics_by_code(&self, vs: u64, ps: Option<u64>, instance_slot: Option<u8>) -> Result<GraphicsEntry, &'static str> {
        self.ready_by_code(vs, ps, instance_slot).map(|ready| self.entry_of(ready))
    }

    fn ready_by_code(&self, vs: u64, ps: Option<u64>, instance_slot: Option<u8>) -> Result<&Ready, &'static str> {
        let form = instance_slot.map(|slot| 8 + u16::from(slot));
        let mut found = self.programs.values().filter(|r| {
            r.vs_key.code_hash == vs && r.ps_key.map(|k| k.code_hash) == ps && r.vs_spec.base_instance_sgpr == form
        });
        match (found.next(), found.next()) {
            (Some(ready), None) => Ok(ready),
            (None, _) => Err(self.refused.get(&(vs, ps, form)).copied().unwrap_or("store_miss")),
            (Some(_), Some(_)) => Err("store_pair_ambiguous"),
        }
    }

    /// The shared store's pair for `key` (`shared::SharedKey`, computed from the draw's canonical record), the
    /// code hashes and form of the draw's stages being what the entry must agree with. A key two builds
    /// disagreed on is `store_key_conflict`; an entry of other code or form is `store_key_mismatch` (never an
    /// answer); a key the build refused answers the name it stored; a key with nothing is `store_miss`.
    pub(in crate::gpu) fn graphics_by_key(&self, key: u64, vs: u64, ps: Option<u64>, instance_slot: Option<u8>) -> Result<GraphicsEntry, &'static str> {
        self.ready_by_key(key, vs, ps, instance_slot).map(|ready| self.entry_of(ready))
    }

    /// The keys of the programs this store holds for exactly these stages' code in this form (`ready_by_code`'s filter), up to `limit`,
    /// and how many there are. Never an answer: a draw whose key finds nothing is told apart from a pair the store lacks by whether
    /// this is empty (the pair is held under another key: a field of the draw's record differs from the build's).
    pub(in crate::gpu) fn held_pair_keys(&self, vs: u64, ps: Option<u64>, instance_slot: Option<u8>, limit: usize) -> (Vec<u64>, usize) {
        let form = instance_slot.map(|slot| 8 + u16::from(slot));
        let mut held = self.programs.iter().filter(|(_, r)| {
            r.vs_key.code_hash == vs && r.ps_key.map(|k| k.code_hash) == ps && r.vs_spec.base_instance_sgpr == form
        });
        let keys: Vec<u64> = held.by_ref().take(limit).map(|(key, _)| *key).collect();
        let total = keys.len() + held.count();
        (keys, total)
    }

    fn ready_by_key(&self, key: u64, vs: u64, ps: Option<u64>, instance_slot: Option<u8>) -> Result<&Ready, &'static str> {
        if self.conflicts.contains(&key) {
            return Err(super::shared::STORE_KEY_CONFLICT);
        }
        let form = instance_slot.map(|slot| 8 + u16::from(slot));
        match self.programs.get(&key) {
            Some(ready) if ready.vs_key.code_hash == vs && ready.ps_key.map(|k| k.code_hash) == ps && ready.vs_spec.base_instance_sgpr == form
                => Ok(ready),
            Some(_) => Err(super::shared::STORE_KEY_MISMATCH),
            None => Err(self.key_refused.get(&key).copied().unwrap_or("store_miss")),
        }
    }

    /// Forms retain the original prepared objects even if they replace one
    /// shader handle. Use the pair selected during lookup for both specs.
    pub(in crate::gpu) fn linked_form_spec(
        &self, original: PreparedObjects, stage: rdna::translate::Stage, code_hash: u64,
    ) -> Option<&Spec> {
        let id = self.by_pipeline_layout.get(&original.pipeline_layout)?;
        let ready = self.programs.get(id)?;
        let loaded = ready.prepared;
        if loaded.layout_generation != original.layout_generation || loaded.set_layout != original.set_layout
            || loaded.shaders != original.shaders
        {
            return None;
        }
        ready.stage_spec(stage, code_hash)
    }

    /// Exact specialization of a shader accepted by this store. WhatIf
    /// requests it once per shader object to build the private marker variant.
    pub(in crate::gpu) fn replay_graphics_table_spec(
        &self, shader: vk::ShaderEXT, stage: rdna::translate::Stage, code_hash: u64, keys: Option<[Option<u64>; 2]>,
    ) -> Option<&Spec> {
        let exact = |ready: &Ready| {
            let handle = if stage == rdna::translate::Stage::Fragment {
                ready.prepared.shaders.fragment
            } else {
                ready.prepared.shaders.vertex
            };
            handle == shader && ready.stage_spec(stage, code_hash).is_some()
        };
        let ready = if let Some(keys) = keys {
            keys.into_iter().flatten().filter_map(|key| self.programs.get(&key)).find(|ready| exact(ready))
        } else {
            self.programs.values().find(|ready| exact(ready))
        }?;
        ready.stage_spec(stage, code_hash)
    }

    pub(super) fn note_conflicts(&mut self, keys: BTreeSet<u64>) {
        self.conflicts = keys;
    }

    /// The loaded objects carry the canonical spec and module identity. A
    /// bindless pair has no private descriptor-set layout to identify it.
    pub(in crate::gpu) fn what_if_bound_stage(
        &self, shared: Option<u64>, key: &crate::gpu::native_frame::issue::seam::GraphicsKey,
        stage: crate::gpu::native_frame::issue::seam::GfxStage, shader: vk::ShaderEXT,
    ) -> Result<(u64, u64, &Spec, u64), &'static str> {
        use crate::gpu::native_frame::issue::seam::GfxStage;
        let ready = match shared {
            Some(shared) => self.ready_by_key(shared, key.vertex, key.pixel, key.instance_slot),
            None => self.ready_by_code(key.vertex, key.pixel, key.instance_slot),
        }?;
        let id = shared.or_else(|| self.handles.get(usize::from(ready.handle)).copied())
            .ok_or("selected_graphics_artifact_unavailable")?;
        match stage {
            GfxStage::Vertex if ready.prepared.shaders.vertex == shader =>
                Ok((id, ready.vs_key.code_hash, &ready.vs_spec, ready.headers.vs.spirv_hash)),
            GfxStage::Pixel if ready.prepared.shaders.fragment == shader => {
                let unavailable = "selected_graphics_artifact_unavailable";
                Ok((id, ready.ps_key.ok_or(unavailable)?.code_hash,
                    ready.ps_spec.as_ref().ok_or(unavailable)?, ready.headers.fs.ok_or(unavailable)?.spirv_hash))
            }
            _ => Err("selected_graphics_object_differs"),
        }
    }

    pub(in crate::gpu) fn what_if_graphics_ready(
        &self, shared: u64, key: &crate::gpu::native_frame::issue::seam::GraphicsKey,
    ) -> Result<(), &'static str> {
        self.ready_by_key(shared, key.vertex, key.pixel, key.instance_slot).map(|_| ())
    }

    pub(in crate::gpu) fn what_if_graphics_refusal(&self, key: u64) -> Option<&'static str> {
        self.key_refused.get(&key).copied()
    }

    fn entry_of(&self, ready: &Ready) -> GraphicsEntry {
        let stage = |rows: &[RecipeRow], bits: &Option<Vec<ResourceWriteBits>>| -> Vec<StoredBinding> {
            recipe::binding_rows(rows).into_iter().map(|(slot, res, kind)| StoredBinding {
                slot, res, kind,
                written: bits.as_ref().and_then(|b| b.get(res as usize)).is_some_and(|b| b.written),
            }).collect()
        };
        GraphicsEntry {
            objects: ready.prepared,
            ps_early_tests: ready.ps_spec.as_ref().is_some_and(|spec| spec.early_tests),
            ps_tests_declare: ready.ps_spec.as_ref().map_or(rdna::translate::TestsDeclare::Nothing, |spec| spec.tests_declare),
            ps_pops_interlock: ready.ps_spec.as_ref().is_some_and(|spec| spec.pops_interlock),
            pops_delivery_mask: ready.pops_delivery_mask,
            denorm32_left: {
                let d = crate::gpu::vk::float_facts();
                let left = |spec: Option<&Spec>| spec.and_then(|s| s.float_mode).is_some_and(|fm| crate::gpu::spirv_code::denorm32_left(fm, &d));
                [left(Some(&ready.vs_spec)), left(ready.ps_spec.as_ref())]
            },
            vertex: stage(ready.vs_recipe.rows(&self.recipes), &ready.vs_write_bits),
            pixel: ready.ps_recipe.map(|r| stage(r.rows(&self.recipes), &ready.ps_write_bits)).unwrap_or_default(),
            mrt: self.mrt_classes[usize::from(ready.handle)],
        }
    }

    /// The shared store's graphics pairs for the keys of save `name` (no game, nothing compiled): each key's
    /// entry is read and loaded as a per-save record is (`load_record`), or its stored refusal, or neither.
    pub(in crate::gpu) fn load_shared(c: &runtime_vk::Ctx, shared_root: &Path, name: &str) -> Result<(NativeStore, super::shared::KeyList), String> {
        let keys = super::shared::KeyList::read(shared_root, name)?;
        if keys.graphics.is_empty() && keys.compute.is_empty() {
            return Err(format!("the shared store has no key list for {name}"));
        }
        let store = Self::load_shared_keys(c, shared_root, &keys, SharedLoad::Saved, load_threads())?;
        Ok((store, keys))
    }

    /// `load_shared` for every key any save's list names (`<root>/saves/*.keys`): the live engine's store (no save, so no one
    /// list). Reads the store only; a key with no entry under this driver and translator is `missing`, as in a save's list.
    pub(in crate::gpu) fn load_shared_all(c: &runtime_vk::Ctx, shared_root: &Path) -> Result<(NativeStore, super::shared::KeyList), String> {
        clear_halves();
        let t = Instant::now();
        let keys = super::shared::KeyList::read_all(shared_root)?;
        phase(5, t);
        if keys.graphics.is_empty() && keys.compute.is_empty() {
            return Err("the shared store has no key list".to_string());
        }
        let store = Self::load_shared_keys(c, shared_root, &keys, SharedLoad::Live, load_threads())?;
        Ok((store, keys))
    }

    fn load_shared_keys(
        c: &runtime_vk::Ctx, shared_root: &Path, keys: &super::shared::KeyList, mode: SharedLoad, threads: usize,
    ) -> Result<NativeStore, String> {
        use super::shared::SharedRoot;
        let d = c.direct.as_ref().ok_or("VK_EXT_shader_object is unavailable")?;
        let start = Instant::now();
        let root = SharedRoot::open(shared_root, &Identity::query(c)?, false)?;
        let mut store = Self::default();
        store.cap = Some(SHARED_MAX_PROGRAMS);
        store.note_conflicts(root.conflict_keys()?);
        if mode == SharedLoad::Whole && let Some(&key) = keys.compute.intersection(&store.conflicts).next() {
            return Err(format!("whole compute {key:016x}: {}", super::shared::STORE_KEY_CONFLICT));
        }
        phase(7, start);
        let (mut incompatible, mut missing) = (0, 0);
        let spirv = store_spirv();
        // The first half of each key's load (its files read, its objects made) runs on threads, a batch of keys at a
        // time; the second half (handles, recipes, lowering) runs here in key order, so the store is what a
        // single-threaded load would make.
        let ordered: Vec<u64> = keys.graphics.iter().copied().collect();
        let (total, mut staged) = (ordered.len(), 0usize);
        for batch in ordered.chunks(graphics_load_batch()) {
            // A progress line a screen can show (RPERF-G006): about one per batch.
            staged += batch.len();
            crate::info!("STORE LOAD graphics done={staged} total={total}");
            let staged_at = Instant::now();
            let outs = super::wholetool::parallel(batch, threads, |&key| stage_shared_key(c, d, &root, &store.conflicts, key, mode, spirv));
            phase(6, staged_at);
            for (&key, out) in batch.iter().zip(outs) {
                incompatible += out.incompatible;
                missing += out.missing;
                let why = match out.load? {
                    KeyLoad::StoredRefusal(why) => {
                        store.key_refused.insert(key, why);
                        continue;
                    }
                    KeyLoad::Done(Ok(())) if mode == SharedLoad::Whole => {
                        return Err(format!("whole graphics {key:016x}: {}", super::shared::STORE_KEY_CONFLICT));
                    }
                    KeyLoad::Done(Ok(())) => continue,
                    KeyLoad::Done(Err(why)) => why,
                    KeyLoad::Staged { program, staged } => {
                        let t = Instant::now();
                        let admitted = if store.programs.len() >= MAX_PROGRAMS {
                            missing += 1;
                            Err(Poison::Unavailable)
                        } else {
                            store.admit(key, &program, staged, &mut missing)?
                        };
                        phase(4, t);
                        match admitted {
                            Ok(_) => continue,
                            Err(poison) => refusal_name(poison, &program),
                        }
                    }
                };
                if mode == SharedLoad::Whole {
                    return Err(format!("whole graphics {key:016x}: {why}"));
                }
                store.key_refused.insert(key, why);
            }
        }
        let p7_at = Instant::now();
        store.p7 = P7StoreLoad::validated(super::BINARY_MAGIC, &store.lowered);
        phase(8, p7_at);
        phase(9, start);
        let lowered = store.lowered.iter().filter(|result| result.is_ok()).count();
        crate::info!("NATIVE SHARED keys={} loaded={} refused={} conflicts={} incompatible={incompatible} missing={missing} lowered={lowered} us={} worker_us_summed_over_threads(record={} modules={} read={} create={} rest={})",
            keys.graphics.len(), store.programs.len(), store.key_refused.len(), store.conflicts.len(), start.elapsed().as_micros(),
            LOAD_US[0].load(Relaxed), LOAD_US[1].load(Relaxed), LOAD_US[2].load(Relaxed), LOAD_US[3].load(Relaxed), LOAD_US[4].load(Relaxed));
        let _ = super::super::sgpr_witness::enabled();
        Ok(store)
    }

    pub(in crate::gpu) fn lookup_pair(&self, id: u64) -> Option<PreparedObjects> {
        self.programs.get(&id).map(|ready| ready.prepared)
    }

    fn lookup_store_id(&self, id: &StoreId) -> Option<&Ready> {
        self.programs.get(self.by_store_id.get(id)?.as_ref().ok()?)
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

    /// The lowered recipes of a loaded handle: its refusal by name, or None for no such handle.
    pub(in crate::gpu::native_pass) fn lowered(&self, handle: u16) -> Option<Result<&Lowered, Refusal>> {
        self.lowered.get(usize::from(handle)).map(|result| result.as_ref().map_err(|refusal| *refusal))
    }

    pub(in crate::gpu::native_pass) fn binding_layout(&self, handle: u16) -> Option<(&Spec, Option<&Spec>, &[Binding])> {
        let ready = self.programs.get(self.handles.get(usize::from(handle))?)?;
        Some((&ready.vs_spec, ready.ps_spec.as_ref(), &ready.bindings))
    }

    /// Every lowered stage of the loaded handles with its program id and "vs" or "fs", for the SGPR
    /// witness (`sgpr_witness`), a measuring tool. A refused handle has none.
    pub(in crate::gpu) fn lowered_stages(&self) -> impl Iterator<Item = (u64, &'static str, &plan::LoweredStage)> + '_ {
        self.handles.iter().zip(&self.lowered).filter_map(|(&id, result)| result.as_ref().ok().map(|lowered| (id, lowered)))
            .flat_map(|(id, lowered)| {
                std::iter::once((id, "vs", &lowered.vertex)).chain(lowered.pixel.as_ref().map(|(stage, _)| (id, "fs", stage)))
            })
    }

    pub(in crate::gpu::native_pass) fn resource_plan(&self, handle: u16) -> Option<SavedPlan<'_>> {
        let ready = self.programs.get(self.handles.get(usize::from(handle))?)?;
        let vertex = SavedStagePlan {
            facts: StageResourceFacts { code_hash: ready.vs_key.code_hash, write_bits: ready.vs_write_bits.as_deref() },
            rows: ready.vs_recipe.rows(&self.recipes),
        };
        let pixel = match ready.ps_key {
            Some(stage) => Some((SavedStagePlan {
                facts: StageResourceFacts { code_hash: stage.code_hash, write_bits: ready.ps_write_bits.as_deref() },
                rows: ready.ps_recipe?.rows(&self.recipes),
            }, ready.ps_shader_control?)),
            None => None,
        };
        Some(SavedPlan { vertex, pixel, ps_facts: ready.headers.fs.map(|fs| fs.ps_facts) })
    }

    pub(in crate::gpu::native_pass::direct) fn cached(
        &self, interface: &Interface<'_>, vertex: Spirv<'_>,
        geometry: Option<Spirv<'_>>, fragment: Option<Spirv<'_>>,
    ) -> Option<Result<GraphicsShaders, vk::Result>> {
        crate::gpu::native_pass::direct::counts::note_key(crate::gpu::native_pass::direct::counts::key::STORE_CACHED);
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

// An offline export refusal leaves no module index. Only candidates with a
// potentially unclassified export need P3a's emitted-location check on that miss.
fn p7_unbuilt_export_refused(program: &super::Program) -> bool {
    let possible = program.store_ids.iter().filter_map(|tag| tag.formed())
        .filter_map(|id| id.spec.pixel)
        .any(|pixel| (0..8).any(|slot| {
            let format = (pixel.export_formats >> (slot * 4) & 0xf) as u8;
            format != 0 && MrtClass::from_export(format).is_none()
        }));
    possible && matches!(vulkan::Sources::check(program), Err(reason)
        if reason.starts_with(Refusal::MrtExportClassUnknown.name()))
}

/// The name a record that did not load is refused by: a recipe the build could not make names the clause of the
/// recipe's mode check the stage fails.
fn refusal_name(poison: Poison, program: &super::Program) -> &'static str {
    if poison == Poison::MissingRecipe {
        let (vs, ps) = super::fromsave::mode_clauses(program);
        if let Some(clause) = vs.or(ps) {
            return Box::leak(format!("recipe_unsupported_mode:{clause}").into_boxed_str());
        }
        // The code admits a stage with a loop watchdog (a recipe row names its slot): a store that lacks the pair was
        // built before that, and a rebuild makes it.
        if super::fromsave::has_watchdog(program) {
            return "recipe_watchdog_row_not_in_this_store_build";
        }
    }
    poison.label()
}

/// The name a record the build could not make files for is refused by, as the per-save loader gives it
/// (the clause of the recipe's mode check the stage fails, else `recipe_unavailable`).
pub(super) fn missing_recipe_name(program: &super::Program) -> &'static str {
    refusal_name(Poison::MissingRecipe, program)
}

/// What the first half of a record's load made: everything that needs neither the store nor the order of the keys (the
/// record's binaries read, its objects created), so a start can make it on several threads.
pub(super) struct Staged<'a> {
    objects: vulkan::Objects<'a>,
    recipes: recipe::Recipes,
    headers: Headers,
    vs_spec: Spec,
    ps_spec: Option<Spec>,
    mrt_classes: MrtClasses,
    ps_shader_control: Option<u32>,
    pops_delivery_mask: u32,
}

#[cfg(test)]
#[test]
fn pops_stale_store_records_are_checked_before_loading_modules() {
    use crate::gpu::native_frame::targets::refusal as ps;
    let ordered = 1 << 16;
    for interlock in [false, true] {
        for module in [false, true] {
            let expected = if !interlock {
                Err(Poison::PixelOrder(ps::PS_OVERLAP_ORDER_UNOFFERED))
            } else if !module {
                Err(Poison::PixelOrder(ps::PS_SHADER_CONTROL_DIFFERS))
            } else {
                Ok(())
            };
            assert_eq!(check_stored_pops(ordered, module, interlock), expected);
            // EXEC_IF_OVERLAPPED (bit 17) is a run-anyway bit: beside the ordered shader it is the ordered form, alone it names nothing (covdbs2 row 81, fixlive4).
            assert_eq!(check_stored_pops(1 << 17, module, interlock), check_stored_pops(0, module, interlock));
            assert_eq!(check_stored_pops((1 << 17) | ordered, module, interlock), check_stored_pops(ordered, module, interlock));
            assert_eq!(check_stored_pops((1 << 17) | ordered, module, interlock), expected);
            assert_eq!(check_stored_pops(ordered | (7 << 20), module, interlock), check_stored_pops(ordered, module, interlock));
            assert_eq!(check_stored_pops(0x20600, module, interlock), check_stored_pops(0x600, module, interlock));

        }
        assert_eq!(check_stored_pops(0, false, interlock), Ok(()));
    }
}

fn check_stored_pops(shader: u32, interlock_module: bool, pixel_interlock: bool) -> Result<(), Poison> {
    use crate::gpu::native_frame::targets::{self, PopsForm};
    let form = targets::pops_form(shader, pixel_interlock).map_err(Poison::PixelOrder)?;
    if interlock_module != (form == PopsForm::Interlock) {
        return Err(Poison::PixelOrder(targets::refusal::PS_SHADER_CONTROL_DIFFERS));
    }
    Ok(())
}

fn stored_pops_delivery(words: &[u32], spec: &Spec) -> Result<u32, &'static str> {
    use rdna::translate::pops;
    let code = rdna::decode_native_program(words).map_err(|_| pops::WAIT_SEQUENCE)?;
    pops::delivery_mask(&code, spec).map_err(|e| pops::refusal(&e).unwrap_or(pops::WAIT_SEQUENCE))
}

#[allow(clippy::too_many_arguments)]
fn stage_record<'a>(
    c: &'a runtime_vk::Ctx, d: &'a Device, folder: &Folder, captured: u64, id: u64, program: &super::Program, modules: Modules,
    incompatible: &mut u64, missing: &mut u64, rebuild_rejected: bool, spirv: bool,
) -> Result<Result<Staged<'a>, Poison>, String> {
    let ps_shader_control = match &program.ps {
        Some(ps) => match recorded_shader_control(&ps.header) {
            Some(word) => Some(word),
            None => {
                *missing += 1;
                return Ok(Err(Poison::ShaderControl));
            }
        },
        None => None,
    };
    let headers = Headers::new(c, program, modules);
    let vs_spec = program.vs.key_spec()?;
    let ps_spec = program.ps.as_ref().map(StageRecord::key_spec).transpose()?;
    if let Some((shader, spec)) = ps_shader_control.zip(ps_spec.as_ref()) {
        if let Err(poison) = check_stored_pops(shader, spec.pops_interlock, crate::gpu::offer_modes::current().pixel_interlock) {
            *missing += 1;
            return Ok(Err(poison));
        }
    }
    let pops_delivery_mask = match program.ps.as_ref().zip(ps_spec.as_ref()) {
        Some((record, spec)) if spec.pops_interlock => match stored_pops_delivery(&record.code, spec) {
            Ok(mask) => mask,
            Err(name) => {
                *missing += 1;
                return Ok(Err(Poison::PixelOrder(name)));
            }
        },
        _ => 0,
    };
    let mut mrt_classes = [None; 8];
    if let Some((spec, (_, facts))) = ps_spec.as_ref().zip(modules.fs) {
        for (slot, class) in mrt_classes.iter_mut().enumerate() {
            if facts.mrt_mask & (1 << slot) == 0 { continue; }
            // A slot that writes more than one class (`mrt_multi`) has no one class to check the target against: the draw maps its
            // attachment to the Location of its target's class, or refuses it (`mrt_class_mismatch`).
            if rdna::translate::mrt_multi(&spec.mrt[slot]) { continue; }
            // The one form: an untyped slot's class is the program's own (`rdna::translate::mrt_export_classes`).
            let Some(emitted) = MrtClass::of_slot(spec.mrt[slot], true) else {
                *missing += 1;
                return Ok(Err(Poison::MrtExportClassUnknown));
            };
            *class = Some(emitted);
        }
    }
    let offer = crate::gpu::offer::shader_current();
    let from_spirv = || {
        tool::rebuild_graphics(folder, id, headers, offer, |vs, fs| {
            vulkan::create_spirv::<true>(c, d, program, headers, vs, fs).map(|(objects, _)| objects)
        })
    };
    let attempt = if spirv {
        // The binary envelope still supplies the verified recipes. Its opaque
        // payload, including any donor payload, never goes to Vulkan here.
        let start = Instant::now();
        let recipes = folder.read(id, headers).and_then(|binaries| {
            binaries.validate(program).map_err(ReloadError::Failed)?;
            Ok(binaries.recipes)
        });
        let read_us = start.elapsed().as_micros();
        let start = Instant::now();
        let result = recipes.and_then(|recipes| from_spirv().map(|objects| (objects, recipes)));
        tool::Attempt { result, read_us, create_us: start.elapsed().as_micros() }
    } else {
        tool::attempt_rebuilding(folder, id, headers, offer, |b| b.validate(program), |binaries| {
            vulkan::load_binary::<true>(c, d, program, headers, &binaries.vs, binaries.fs.as_deref())
        }, rebuild_rejected.then_some(from_spirv))
    };
    LOAD_US[2].fetch_add(attempt.read_us as u64, Relaxed);
    LOAD_US[3].fetch_add(attempt.create_us as u64, Relaxed);
    let (objects, recipes) = match attempt.result {
        Ok(loaded) => loaded,
        Err(error) => return Ok(Err(load_refusal(error, captured, incompatible, missing))),
    };
    Ok(Ok(Staged { objects, recipes, headers, vs_spec, ps_spec, mrt_classes, ps_shader_control, pops_delivery_mask }))
}

/// Keys staged on the threads at a time.
const LOAD_BATCH: usize = 256;

/// The most keys `DS_GRAPHICS_LOAD_BATCH` may stage at a time: 29% of the whole store's graphics keys, which the finished store holds anyway.
const MAX_LOAD_BATCH: usize = 4096;

/// Keys the graphics half stages between its barriers: `LOAD_BATCH`, or `DS_GRAPHICS_LOAD_BATCH` (256 to 4096) to run fewer, longer
/// batches. The keys are still admitted in key order, so the store is the same.
fn graphics_load_batch() -> usize {
    graphics_load_batch_of(std::env::var("DS_GRAPHICS_LOAD_BATCH").ok().as_deref())
}

fn graphics_load_batch_of(value: Option<&str>) -> usize {
    value.and_then(|v| v.trim().parse::<usize>().ok()).map_or(LOAD_BATCH, |n| n.clamp(LOAD_BATCH, MAX_LOAD_BATCH))
}

#[cfg(test)]
#[test]
fn graphics_load_batch_is_opt_in_and_bounded() {
    assert_eq!(graphics_load_batch_of(None), LOAD_BATCH);
    assert_eq!(graphics_load_batch_of(Some("1024")), 1024);
    assert_eq!(graphics_load_batch_of(Some(" 2048 ")), 2048);
    for unset in ["", "0", "abc", "-1", "100"] {
        assert_eq!(graphics_load_batch_of(Some(unset)), LOAD_BATCH, "{unset}");
    }
    assert_eq!(graphics_load_batch_of(Some("999999")), MAX_LOAD_BATCH);
}

/// Positive: each half waits for the other to have started, so a sequential run could not finish (the wait times out and fails).
#[cfg(test)]
#[test]
fn whole_halves_run_at_the_same_time_and_return_both_results() {
    use std::sync::mpsc::channel;
    use std::time::Duration;
    let (to_compute, from_graphics) = channel::<()>();
    let (to_graphics, from_compute) = channel::<()>();
    let out = overlap_halves(
        move || {
            to_compute.send(()).unwrap();
            from_compute.recv_timeout(Duration::from_secs(20)).map_err(|_| "compute never started".to_string())?;
            Ok(7u32)
        },
        move || {
            to_graphics.send(()).unwrap();
            from_graphics.recv_timeout(Duration::from_secs(20)).map_err(|_| "graphics never started".to_string())?;
            Ok("compute")
        },
    );
    assert_eq!(out, Ok((7, "compute")));
}

/// Negative: the failure is the same on every run. Both halves run to the end; the graphics error wins, then the compute error, and a
/// graphics panic is named instead of tearing the load down.
#[cfg(test)]
#[test]
fn whole_halves_fail_in_the_sequential_order() {
    let ran = AtomicU64::new(0);
    let both = overlap_halves(
        || { ran.fetch_add(1, Relaxed); Err::<u8, _>("graphics failed".to_string()) },
        || { ran.fetch_add(1, Relaxed); Err::<u8, _>("compute failed".to_string()) },
    );
    assert_eq!(both, Err("graphics failed".to_string()));
    assert_eq!(ran.load(Relaxed), 2);
    let compute_only = overlap_halves(|| Ok(1u8), || Err::<u8, _>("compute failed".to_string()));
    assert_eq!(compute_only, Err("compute failed".to_string()));
    let panicked = overlap_halves(|| -> Result<u8, String> { panic!("boom") }, || Ok(2u8));
    assert_eq!(panicked, Err("the graphics half of the whole-game load panicked".to_string()));
}

/// Positive: an overlapped load never runs more pool workers than its budget, every half has one, and the split follows the work.
/// Negative: a budget of one, or a half with no keys, is not overlapped and keeps its whole budget.
#[cfg(test)]
#[test]
fn whole_plan_stays_inside_the_budget_and_falls_back_when_nothing_can_be_shared() {
    for budget in 2..=64 {
        for (g, c) in [(14_026, 10_691), (1, 1), (1, 1_000_000), (1_000_000, 1), (3, 5)] {
            let plan = plan_halves(budget, g, c);
            assert!(plan.overlap);
            assert!(plan.graphics >= 1 && plan.compute >= 1, "{budget} {g} {c}: {plan:?}");
            assert_eq!(plan.graphics + plan.compute, budget, "{budget} {g} {c}");
        }
    }
    let live = plan_halves(24, 14_026, 10_691);
    assert_eq!(live, HalfPlan { overlap: true, graphics: 9, compute: 15 });
    assert_eq!(plan_halves(1, 100, 100), HalfPlan { overlap: false, graphics: 1, compute: 1 });
    assert_eq!(plan_halves(0, 100, 100), HalfPlan { overlap: false, graphics: 1, compute: 1 });
    assert_eq!(plan_halves(8, 0, 100), HalfPlan { overlap: false, graphics: 8, compute: 8 });
    assert_eq!(plan_halves(8, 100, 0), HalfPlan { overlap: false, graphics: 8, compute: 8 });
}

/// Positive: one after the other, the graphics half ends before the compute half starts. Negative: a graphics failure or panic ends the
/// load before the compute half runs at all; a compute failure is still reported; the overlapped form is `overlap_halves`.
#[cfg(test)]
#[test]
fn halves_one_after_the_other_keep_the_sequential_order_and_stop_at_the_first_failure() {
    let order = std::sync::Mutex::new(Vec::new());
    let ok = run_halves(false, || { order.lock().unwrap().push("graphics"); Ok(1u8) }, || { order.lock().unwrap().push("compute"); Ok(2u8) });
    assert_eq!(ok, Ok((1, 2)));
    assert_eq!(*order.lock().unwrap(), ["graphics", "compute"]);

    let compute_ran = AtomicU64::new(0);
    let failed = run_halves(false, || Err::<u8, _>("graphics failed".to_string()), || { compute_ran.fetch_add(1, Relaxed); Ok(2u8) });
    assert_eq!(failed, Err("graphics failed".to_string()));
    let panicked = run_halves(false, || -> Result<u8, String> { panic!("boom") }, || { compute_ran.fetch_add(1, Relaxed); Ok(2u8) });
    assert_eq!(panicked, Err(GRAPHICS_HALF_PANICKED.to_string()));
    assert_eq!(compute_ran.load(Relaxed), 0);
    let compute_failed = run_halves(false, || Ok(1u8), || Err::<u8, _>("compute failed".to_string()));
    assert_eq!(compute_failed, Err("compute failed".to_string()));
    assert_eq!(run_halves(true, || Ok(1u8), || Ok(2u8)), Ok((1, 2)));
}

/// The thread budget for a load outside the strict whole-game store path.
pub(in crate::gpu) fn load_threads() -> usize {
    load_threads_for(false)
}

fn load_threads_for(whole: bool) -> usize {
    // (Tests only: the count a test asked for on this thread, so no test sets the process environment for it.)
    #[cfg(test)]
    if let Some(threads) = crate::mem::test_state::load_threads() {
        return threads;
    }
    std::env::var("DS_LOAD_THREADS").ok().and_then(|v| v.parse().ok())
        .unwrap_or_else(|| default_load_threads(whole, std::thread::available_parallelism().map_or(4, |n| n.get())))
}

fn default_load_threads(whole: bool, available: usize) -> usize {
    let cap = if whole && available >= 24 { 24 } else { 16 };
    available.min(cap)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SharedLoad {
    Saved,
    Live,
    Whole,
}

/// A stored refusal is a build result. A loader failure must never count as one.
enum KeyLoad<'a> {
    StoredRefusal(&'static str),
    Done(Result<(), &'static str>),
    Staged { program: super::Program, staged: Staged<'a> },
}

struct KeyOut<'a> {
    load: Result<KeyLoad<'a>, String>,
    incompatible: u64,
    missing: u64,
}

/// The first half of one key's load. Ok(Done(Ok)) is a conflict left to the lookup, Done(Err(name)) a refusal (a key with no entry
/// is its stored refusal or `store_entry_absent`).
fn stage_shared_key<'a>(
    c: &'a runtime_vk::Ctx, d: &'a Device, root: &super::shared::SharedRoot, conflicts: &BTreeSet<u64>, key: u64, mode: SharedLoad, spirv: bool,
) -> KeyOut<'a> {
    let (mut incompatible, mut missing) = (0, 0);
    let load = stage_shared_key_inner(c, d, root, conflicts, key, &mut incompatible, &mut missing, mode, spirv);
    KeyOut { load, incompatible, missing }
}

fn stage_shared_key_inner<'a>(
    c: &'a runtime_vk::Ctx, d: &'a Device, root: &super::shared::SharedRoot, conflicts: &BTreeSet<u64>, key: u64,
    incompatible: &mut u64, missing: &mut u64, mode: SharedLoad, spirv: bool,
) -> Result<KeyLoad<'a>, String> {
    if conflicts.contains(&key) {
        return Ok(KeyLoad::Done(Ok(())));
    }
    let t0 = Instant::now();
    let (folder, bytes) = match entry_record(root, key) {
        Some((folder, bytes)) => (folder, Ok(bytes)),
        None => {
            if !root.has_entry(key) {
                // A key with neither an entry nor a stored refusal is the named `store_entry_absent` (it was `Done(Ok)`, which left a
                // draw the generic `store_miss`).
                if let Some(stored) = root.refusal(key)? {
                    if mode == SharedLoad::Whole && stored.trim().is_empty() {
                        return Err(format!("whole graphics {key:016x}: empty stored refusal"));
                    }
                    return Ok(KeyLoad::StoredRefusal(super::shared::absent_key_refusal(Some(stored))));
                }
                *missing += 1;
                return Ok(KeyLoad::Done(Err(super::shared::STORE_ENTRY_ABSENT)));
            }
            let folder = root.entry_folder(key)?;
            let bytes = super::read_limited(&super::child(&folder.dir, "record.a7p")?, super::MAX_PROGRAM_BYTES);
            (folder, bytes.map_err(|e| e.to_string()))
        }
    };
    let program = match bytes.and_then(|bytes| super::Program::decode(&bytes)) {
        Ok(program) => program,
        Err(_) => return Ok(KeyLoad::Done(Err(Poison::Unavailable.label()))),
    };
    if mode == SharedLoad::Whole && super::shared::SharedKey::of(&program)?.0 != key {
        return Ok(KeyLoad::Done(Err(super::shared::STORE_KEY_MISMATCH)));
    }
    phase(0, t0);
    let t1 = Instant::now();
    let index = match folder.modules(key, &[], program.ps.is_some()) {
        Ok(index) => index,
        Err(error) => return Ok(KeyLoad::Done(Err(refusal_name(load_refusal(error, key, incompatible, missing), &program)))),
    };
    if !index.accepts(&program) {
        return Ok(KeyLoad::Done(Err(Poison::Annotation.label())));
    }
    phase(1, t1);
    Ok(match stage_record(c, d, &folder, key, key, &program, index.modules, incompatible, missing, mode == SharedLoad::Live, spirv)? {
        Ok(staged) => KeyLoad::Staged { program, staged },
        Err(poison) => KeyLoad::Done(Err(refusal_name(poison, &program))),
    })
}

/// The entry's folder and record bytes when its record opens. `has_entry` and `entry_folder` each check every component of the entry's
/// path (`child`, one stat each) and `has_entry` stats the folder again: three stats per key that a record opened inside the checked
/// folder already answers (pm11si: the graphics half's wall exceeded its timed work over 9 workers by 983 and 1,363 ms, about three
/// stats per key at the compute half's measured 0.55 to 0.86 ms). The folder and the record keep their reparse checks. None: any other
/// outcome, which the caller resolves by the full sequence, so an absent entry, a stored refusal, a reparse point or an unreadable
/// record is named as before.
fn entry_record(root: &super::shared::SharedRoot, key: u64) -> Option<(Folder, Vec<u8>)> {
    let folder = root.entry_folder(key).ok()?;
    let bytes = super::read_limited(&super::child(&folder.dir, "record.a7p").ok()?, super::MAX_PROGRAM_BYTES).ok()?;
    Some((folder, bytes))
}

#[test]
fn an_entry_record_is_read_once_and_every_other_outcome_takes_the_full_sequence() {
    let temp = super::tests::Temp::new();
    let identity = Identity { uuid: [0xcd; 16], binary_version: 27, pipeline_cache_uuid: [0; 16], modes: 0 };
    let root = super::shared::SharedRoot::open(&temp.0, &identity, true).unwrap();
    let (present, bare, absent) = (0x1111_2222_3333_4444u64, 0x5555_6666_7777_8888u64, 0x9999_aaaa_bbbb_ccccu64);
    let dir = root.entry_dir(present).unwrap();
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("record.a7p"), b"record bytes").unwrap();
    // Positive: the record's own bytes, from the folder `entry_folder` names.
    let (folder, bytes) = entry_record(&root, present).expect("a readable record");
    assert_eq!(folder.dir, root.entry_dir(present).unwrap());
    assert_eq!(bytes, b"record bytes");
    // Negative: a folder with no record is still an entry (the full sequence names it unavailable, not absent).
    std::fs::create_dir_all(root.entry_dir(bare).unwrap()).unwrap();
    assert!(entry_record(&root, bare).is_none());
    assert!(root.has_entry(bare));
    // Negative: no folder is no entry (the full sequence reads the stored refusal or names `store_entry_absent`).
    assert!(entry_record(&root, absent).is_none());
    assert!(!root.has_entry(absent));
    // Negative: a record over the size limit is not read here either.
    let big = 0xdddd_eeee_ffff_0000u64;
    let dir = root.entry_dir(big).unwrap();
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("record.a7p"), vec![0u8; super::MAX_PROGRAM_BYTES + 1]).unwrap();
    assert!(entry_record(&root, big).is_none());
    assert!(root.has_entry(big));
}

fn load_refusal(error: ReloadError, captured: u64, incompatible: &mut u64, missing: &mut u64) -> Poison {
    match error {
        ReloadError::Version(found) => {
            *incompatible += 1;
            crate::warn!("{}", version_warning(captured, found));
            Poison::BinaryVersion
        }
        ReloadError::Incompatible => {
            *incompatible += 1;
            Poison::Unavailable
        }
        ReloadError::Missing => {
            *missing += 1;
            Poison::MissingRecipe
        }
        ReloadError::ShaderModule(name) => {
            *missing += 1;
            Poison::ShaderModule(name)
        }
        ReloadError::Failed(reason) if reason.starts_with("recipe_") => {
            *missing += 1;
            Poison::MissingRecipe
        }
        _ => {
            *missing += 1;
            Poison::Unavailable
        }
    }
}

/// The warning for a pair whose binary was refused by version: names the envelope found.
pub(super) fn version_warning(id: u64, found: &str) -> String {
    format!("A7 STORE_VERSION prog={id:016x} found={found} expected={}", super::binary_magic_name())
}

/// One stage's saved facts, as the loader holds them.
struct StageSource<'a> {
    range: Option<RecipeRange>,
    spec: &'a Spec,
    write_bits: Option<&'a [ResourceWriteBits]>,
    code_hash: u64,
}

/// Lower a loaded pair once. A pair whose pixel recipe or saved 0x203 word is missing refuses
/// by name; nothing is guessed.
fn lower_loaded(
    arena: &[RecipeRow], vertex: StageSource<'_>, pixel: Option<(StageSource<'_>, u32)>, has_pixel: bool,
) -> Result<Lowered, (Refusal, &'static str)> {
    fn input<'a>(arena: &'a [RecipeRow], source: StageSource<'a>) -> Result<StageInput<'a>, Refusal> {
        let range = source.range.ok_or(Refusal::ProgramInterface)?;
        Ok(StageInput { rows: range.rows(arena), spec: source.spec, write_bits: source.write_bits, code_hash: source.code_hash })
    }
    let vs = input(arena, vertex).map_err(|refusal| (refusal, "vs"))?;
    let pixel = match (pixel, has_pixel) {
        (Some((source, word)), _) => Some((input(arena, source).map_err(|refusal| (refusal, "fs"))?, word)),
        (None, true) => return Err((Refusal::ProgramInterface, "fs")),
        (None, false) => None,
    };
    // plan::lower lowers the vertex stage first; a refusal it returns is the pixel stage's only if the vertex lowers alone.
    let (rows, spec, write_bits, code_hash) = (vs.rows, vs.spec, vs.write_bits, vs.code_hash);
    plan::lower(vs, pixel).map_err(|refusal| {
        let vertex_refuses = plan::lower_stage(rows, spec, write_bits, code_hash).is_err();
        (refusal, if vertex_refuses { "vs" } else { "fs" })
    })
}

/// One `A7 STORE_LOWER_REFUSED` row per refused handle: its program, the first failing stage and the reason.
fn lower_refused_rows(handles: impl Iterator<Item = (u64, Option<(Refusal, &'static str)>)>) -> Vec<String> {
    handles.filter_map(|(id, refused)| refused.map(|(refusal, stage)| {
        format!("A7 STORE_LOWER_REFUSED prog={id:016x} stage={stage} reason={}", refusal.name())
    })).collect()
}

/// One `A7 STORE_LOWERED_SGPR` row per stage of each lowered handle: how the stage reaches its SGPR
/// block and where the block's words are (`plan::LoweredStage::layout_row`). Information only.
fn lowered_sgpr_rows<'a>(handles: impl Iterator<Item = (u64, Option<&'a Lowered>)>) -> Vec<String> {
    let mut rows = Vec::new();
    for (id, lowered) in handles {
        let Some(lowered) = lowered else { continue };
        rows.push(lowered.vertex.layout_row(id, "vs"));
        if let Some((pixel, _)) = &lowered.pixel { rows.push(pixel.layout_row(id, "fs")); }
    }
    rows
}

fn equivalent(a: &Ready, b: &Ready, arena: &[RecipeRow]) -> Result<(), Poison> {
    if a.ps_shader_control != b.ps_shader_control || a.pops_delivery_mask != b.pops_delivery_mask { return Err(Poison::ShaderControl); }
    if a.vs_recipe.rows(arena) != b.vs_recipe.rows(arena)
        || a.ps_recipe.map(|r| r.rows(arena)) != b.ps_recipe.map(|r| r.rows(arena))
    {
        return Err(Poison::RecipeDiffers);
    }
    a.equivalent_objects(b).then_some(()).ok_or(Poison::ObjectsDiffer)
}

impl Device {
    /// None when no store is loaded, so the lookup never ran.
    pub(in crate::gpu::native_pass::direct) fn spot_pair_present(&self, id: u64, program: super::Program) -> Option<bool> {
        let store = self.store.as_ref()?;
        Some(store.programs.contains_key(&id) || tool::canonical_program(program).ok()
            .is_some_and(|canonical| store.programs.contains_key(&canonical.id())))
    }

    /// The C2 lookup uses the registration's native inputs. The caller can
    /// hand a walk back whole before emitting any commands.
    pub(crate) fn prepared_objects_by_store_id(&self, id: &StoreId) -> Result<(u16, PreparedObjects), StoreRefusal> {
        let store = self.store.as_ref().ok_or(StoreRefusal::Disabled)?;
        crate::gpu::native_pass::direct::counts::note_key(crate::gpu::native_pass::direct::counts::key::STORE_ID);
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
    #[test]
    fn shader_module_load_refusal_reaches_the_store_by_name() {
        let name = "capability_not_offered(SampleRateShading)";
        let (mut incompatible, mut missing) = (0, 0);
        let poison = load_refusal(ReloadError::ShaderModule(name), 1, &mut incompatible, &mut missing);
        assert_eq!(poison.label(), name);
        assert_eq!((incompatible, missing), (0, 1));
    }

    #[test]
    fn each_refused_handle_gets_one_lower_refused_row_and_a_lowered_one_none() {
        let rows = lower_refused_rows([
            (0x1122334455667788, Some((Refusal::ProgramInterface, "vs"))),
            (7, None),
            (0xa, Some((Refusal::ProgramInterface, "fs"))),
        ].into_iter());
        assert_eq!(rows, [
            "A7 STORE_LOWER_REFUSED prog=1122334455667788 stage=vs reason=program_interface",
            "A7 STORE_LOWER_REFUSED prog=000000000000000a stage=fs reason=program_interface",
        ]);
        assert!(lower_refused_rows(std::iter::empty()).is_empty());
    }

    #[test]
    fn each_lowered_stage_gets_one_sgpr_layout_row_and_a_refused_handle_none() {
        use rdna::translate::Stage;
        let mut spec = super::super::tests::sample().vs.key_spec().unwrap();
        spec.user_sgprs = 0;
        // A vertex and a pixel stage with a uniform block: 38 dwords is 152 bytes, 160 rounded up to 16.
        let rows = |flag: u16| vec![
            RecipeRow { op: recipe::RecipeOp::Stage, flags: flag | 1 << 8, a: 0, b: 0, c: 38 },
            RecipeRow { op: recipe::RecipeOp::Sgpr, flags: 1, a: if flag == 1 { 0 } else { 32 }, b: u32::MAX, c: 32 },
        ];
        let pixel_spec = Spec { stage: Stage::Fragment, ..spec.clone() };
        let lowered = plan::lower(
            StageInput { rows: &rows(1), spec: &spec, write_bits: Some(&[]), code_hash: 1 },
            Some((StageInput { rows: &rows(16), spec: &pixel_spec, write_bits: Some(&[]), code_hash: 2 }, 0)),
        ).unwrap();
        let rows = lowered_sgpr_rows([(0xab, Some(&lowered)), (7, None)].into_iter());
        assert_eq!(rows, [
            "A7 STORE_LOWERED_SGPR prog=00000000000000ab stage=vs iface=uniform binding=0 dwords=38 range=160 code_base=32 users=0",
            "A7 STORE_LOWERED_SGPR prog=00000000000000ab stage=fs iface=uniform binding=32 dwords=38 range=160 code_base=32 users=0",
        ]);
        assert!(lowered_sgpr_rows(std::iter::empty()).is_empty());
    }

    use super::*;
    use crate::gpu::native_pass::direct::store_id::{HeaderInputs, RegisteredStage, VertexInputs};
    use std::collections::BTreeSet;
    use std::num::NonZeroU64;

    fn id(location: u8) -> StoreId {
        let vs = RegisteredStage {
            content: NonZeroU64::new(11).unwrap(),
            ps_shader_control: None,
            inputs: HeaderInputs::Vertex(VertexInputs { wave64: true, instance_location: Some(location) }),
        };
        StoreId::new(vs, None).unwrap()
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
        index_store_id(&mut native, id(0), Ok(a), |_, _| unreachable!());
        index_store_id(&mut native, id(1), Ok(b), |_, _| unreachable!());
        assert_eq!(native.len(), 2);
        assert_eq!(native[&id(0)], Ok(a));
        assert_eq!(native[&id(1)], Ok(b));

        for (one, two) in [(a, b), (b, a)] {
            native.clear();
            index_store_id(&mut native, id(0), Ok(one), |_, _| unreachable!());
            index_store_id(&mut native, id(0), Ok(two), |_, _| Ok(()));
            assert_eq!(native.len(), 1);
            assert_eq!(native[&id(0)], Ok(a.min(b)));

            native.clear();
            index_store_id(&mut native, id(0), Ok(one), |_, _| unreachable!());
            index_store_id(&mut native, id(0), Ok(two), |_, _| Err(Poison::ObjectsDiffer));
            assert_eq!(native[&id(0)], Err(Poison::ObjectsDiffer));
            index_store_id(&mut native, id(0), Ok(one), |_, _| unreachable!());
            assert_eq!(native[&id(0)], Err(Poison::ObjectsDiffer));
        }
    }

    #[test]
    fn alias_recipe_or_annotation_disagreement_poison_in_either_order() {
        use super::super::recipe::RecipeOp;
        for (op, a, b, poisoned) in [
            (RecipeOp::MemoryWord, 16, 20, Poison::RecipeDiffers),
            (RecipeOp::Binding, 5, 6, Poison::RecipeDiffers),
            (RecipeOp::Constant, 0, 0, Poison::ShaderControl),
            (RecipeOp::Stage, 0, 0, Poison::Annotation),
            (RecipeOp::Sgpr, 0, 0, Poison::MissingRecipe),
        ] {
            for reverse in [false, true] {
                let mut store = NativeStore::default();
                let program = super::super::tests::sample();
                let store_id = id(0);
                let tag = super::super::NativeTags::from([NativeTag::Id(store_id)]);
                let spec = program.vs.key_spec().unwrap();
                let vs_key = StageKey::record(&program.vs, &spec);
                let headers = Headers { vs: super::super::BinaryHeader {
                    stage: 1, next_stage: 0, spirv_hash: 1, bindings_hash: 2, subgroup_size: 0, ps_facts: PsFacts::default(),
                }, fs: None };
                let ready = |vs_recipe, ps_shader_control| Ready {
                    handle: 0, headers, vs_key, ps_key: None,
                    vs_spec: spec.clone(), ps_spec: None, bindings: Vec::new(),
                    vs_write_bits: Some(Vec::new()), ps_write_bits: None,
                    vs_recipe, ps_recipe: None, ps_shader_control, pops_delivery_mask: 0,
                    prepared: PreparedObjects::plain(
                        GraphicsShaders { vertex: vk::ShaderEXT::null(), geometry: vk::ShaderEXT::null(), fragment: vk::ShaderEXT::null() },
                        vk::DescriptorSetLayout::null(), vk::PipelineLayout::null(), 0, false, false,
                    ),
                };
                let binding = |value| match op {
                    RecipeOp::Binding => RecipeRow { op, flags: value as u16, a: 5, b: 1, c: 1 },
                    _ => RecipeRow { op, flags: 0, a: 0, b: value, c: 0 },
                };
                let first = RecipeRange::append(&mut store.recipes, vec![binding(a)]);
                let second = RecipeRange::append(&mut store.recipes, vec![binding(b)]);
                let word = (poisoned == Poison::ShaderControl).then_some(0x10);
                store.programs.insert(1, ready(first, word));
                if poisoned != Poison::MissingRecipe {
                    store.programs.insert(2, ready(second, word.map(|word| word ^ 0x20)));
                }
                let row = |id| super::super::PairRow { id, vs: program.vs.id(), ps: None, draws: 1, store_ids: tag.clone() };
                let mut rows = [row(1), row(2)];
                if poisoned == Poison::Annotation {
                    rows[1].id = 1;
                    rows[1].vs ^= 1;
                }
                if reverse { rows.reverse(); }
                for row in &rows {
                    let candidate = if row.vs != program.vs.id() {
                        Err(Poison::Annotation)
                    } else if row.id == 2 && poisoned == Poison::MissingRecipe {
                        Err(Poison::MissingRecipe)
                    } else {
                        Ok(row.id)
                    };
                    store.index_row(row, candidate);
                }
                assert_eq!(store.by_store_id[&store_id], Err(poisoned));
                assert!(store.lookup_store_id(&store_id).is_none());
            }
        }
    }

    /// A loaded graphics pair of the sample vertex stage whose vertex spec takes the start instance from user SGPR
    /// `base` (None: the plain form); `generation` tells which pair a lookup answered with.
    fn loaded_in_form(store: &mut NativeStore, id: u64, base: Option<u16>, generation: u64) {
        let program = super::super::tests::sample();
        let mut spec = program.vs.key_spec().unwrap();
        spec.base_instance_sgpr = base;
        let headers = Headers { vs: super::super::BinaryHeader {
            stage: 1, next_stage: 0, spirv_hash: 1, bindings_hash: 2, subgroup_size: 0, ps_facts: PsFacts::default(),
        }, fs: None };
        let handle = store.handles.len() as u16;
        store.handles.push(id);
        store.mrt_classes.push([None; 8]);
        store.programs.insert(id, Ready {
            handle, headers, vs_key: StageKey::record(&program.vs, &spec), ps_key: None,
            vs_spec: spec, ps_spec: None, bindings: Vec::new(),
            vs_write_bits: Some(Vec::new()), ps_write_bits: None,
            vs_recipe: RecipeRange { start: 0, count: 0 }, ps_recipe: None, ps_shader_control: None, pops_delivery_mask: 0,
            prepared: PreparedObjects::plain(
                GraphicsShaders { vertex: vk::ShaderEXT::null(), geometry: vk::ShaderEXT::null(), fragment: vk::ShaderEXT::null() },
                vk::DescriptorSetLayout::null(), vk::PipelineLayout::null(), generation, false, false,
            ),
        });
    }

    #[test]
    fn a_lookup_of_one_instance_form_never_answers_with_the_other() {
        let code = super::super::tests::sample().vs.code_hash;
        let generation = |store: &NativeStore, slot| store.graphics_by_code(code, None, slot).map(|e| e.objects.layout_generation);
        // Both forms of the same code are loaded: each lookup finds its own, another slot finds none.
        let mut both = NativeStore::default();
        loaded_in_form(&mut both, 1, None, 11);
        loaded_in_form(&mut both, 2, Some(10), 22);
        assert_eq!(generation(&both, None), Ok(11));
        assert_eq!(generation(&both, Some(2)), Ok(22));
        assert_eq!(generation(&both, Some(3)), Err("store_miss"));
        // Only the plain form is loaded (every store built before the base-instance form): no indirect draw finds it.
        let mut plain = NativeStore::default();
        loaded_in_form(&mut plain, 1, None, 11);
        assert_eq!(generation(&plain, None), Ok(11));
        assert_eq!(generation(&plain, Some(2)), Err("store_miss"));
        // Only the base-instance form is loaded: a direct draw does not find it.
        let mut based = NativeStore::default();
        loaded_in_form(&mut based, 2, Some(10), 22);
        assert_eq!(generation(&based, Some(2)), Ok(22));
        assert_eq!(generation(&based, None), Err("store_miss"));
        // A refusal belongs to the form it was made in.
        let mut refused = NativeStore::default();
        refused.refused.insert((code, None, Some(10)), "recipe_differs");
        assert_eq!(generation(&refused, Some(2)), Err("recipe_differs"));
        assert_eq!(generation(&refused, None), Err("store_miss"));
        refused.refused.insert((code, None, None), "pixel_input_control");
        assert_eq!(generation(&refused, None), Err("pixel_input_control"));
        assert_eq!(generation(&refused, Some(2)), Err("recipe_differs"));
    }

    #[test]
    fn held_pair_keys_name_only_the_entries_of_the_same_code_and_form() {
        let code = super::super::tests::sample().vs.code_hash;
        let mut store = NativeStore::default();
        // Nothing loaded: the pair is not in the store (a lookup that misses is a pair the store lacks).
        assert_eq!(store.held_pair_keys(code, None, None, 4), (Vec::new(), 0));
        loaded_in_form(&mut store, 0xA, None, 11);
        loaded_in_form(&mut store, 0xB, Some(10), 22);
        loaded_in_form(&mut store, 0xC, None, 33);
        // Positive: the plain form is held under two keys, the base-instance form under one, whatever key the draw asked.
        assert_eq!(store.held_pair_keys(code, None, None, 4), (vec![0xA, 0xC], 2));
        assert_eq!(store.held_pair_keys(code, None, Some(2), 4), (vec![0xB], 1));
        // The list is cut at the limit and the total still counts every entry.
        assert_eq!(store.held_pair_keys(code, None, None, 1), (vec![0xA], 2));
        // Negative: other code, another pixel stage and an unloaded form hold nothing, and nothing here becomes an answer.
        assert_eq!(store.held_pair_keys(code ^ 1, None, None, 4), (Vec::new(), 0));
        assert_eq!(store.held_pair_keys(code, Some(1), None, 4), (Vec::new(), 0));
        assert_eq!(store.held_pair_keys(code, None, Some(3), 4), (Vec::new(), 0));
        assert_eq!(store.graphics_by_key(0xD, code, None, None).err(), Some("store_miss"));
    }

    #[test]
    fn a_keyed_lookup_answers_only_the_entry_of_its_key_code_and_form() {
        let code = super::super::tests::sample().vs.code_hash;
        let generation = |store: &NativeStore, key, vs, slot| store.graphics_by_key(key, vs, None, slot).map(|e| e.objects.layout_generation);
        // The keys do not need to be told apart by code hash and form (the key holds the form), so the two forms
        // of one code are two keys, and each lookup finds its own whatever else is loaded.
        let mut store = NativeStore::default();
        loaded_in_form(&mut store, 0xA, None, 11);
        loaded_in_form(&mut store, 0xB, Some(10), 22);
        assert_eq!(generation(&store, 0xA, code, None), Ok(11));
        assert_eq!(generation(&store, 0xB, code, Some(2)), Ok(22));
        // An entry of other code or another form is never the answer: it is a named mismatch, not a hit.
        assert_eq!(generation(&store, 0xA, code, Some(2)), Err("store_key_mismatch"));
        assert_eq!(generation(&store, 0xB, code, None), Err("store_key_mismatch"));
        assert_eq!(generation(&store, 0xA, code ^ 1, None), Err("store_key_mismatch"));
        assert_eq!(store.graphics_by_key(0xA, code, Some(1), None).err(), Some("store_key_mismatch"));
        // Two entries of one code and form are no longer ambiguous: the key tells them apart.
        loaded_in_form(&mut store, 0xC, None, 33);
        assert_eq!(store.graphics_by_code(code, None, None).err(), Some("store_pair_ambiguous"));
        assert_eq!(generation(&store, 0xA, code, None), Ok(11));
        assert_eq!(generation(&store, 0xC, code, None), Ok(33));

        // Several bound forms may have the same null descriptor-set layout.
        // Resolve the exact store entry and verify its actual shader object.
        use ash::vk::Handle;
        use crate::gpu::native_frame::issue::seam::{GfxStage, GraphicsKey};
        let vertex = vk::ShaderEXT::from_raw(7);
        let ready = store.programs.get_mut(&0xC).unwrap();
        ready.prepared.shaders.vertex = vertex;
        ready.headers.vs.spirv_hash = 33;
        let key = GraphicsKey { vertex: code, pixel: None, instance_slot: None, key: Some(0xC), rt: None };
        let found = store.what_if_bound_stage(Some(0xC), &key, GfxStage::Vertex, vertex).unwrap();
        assert_eq!((found.0, found.1, found.3), (0xC, code, 33));
        assert_eq!(store.what_if_bound_stage(Some(0xA), &key, GfxStage::Vertex, vertex).err(), Some("selected_graphics_object_differs"));
        // Nothing loaded for the key: a miss, or the name its build was refused by; a conflict outranks both.
        assert_eq!(generation(&store, 0xD, code, None), Err("store_miss"));
        store.key_refused.insert(0xD, "recipe_unsupported_mode:binding_watchdog");
        assert_eq!(generation(&store, 0xD, code, None), Err("recipe_unsupported_mode:binding_watchdog"));
        store.note_conflicts(BTreeSet::from([0xA, 0xD]));
        assert_eq!(generation(&store, 0xA, code, None), Err("store_key_conflict"));
        assert_eq!(generation(&store, 0xD, code, None), Err("store_key_conflict"));
        assert_eq!(generation(&store, 0xC, code, None), Ok(33));
    }

    fn p7_capture(export: u8, instructions: &[u32]) -> super::super::Program {
        let mut capture = super::super::tests::sample();
        let mut pixel = capture.vs.clone();
        pixel.code = instructions.to_vec();
        pixel.code_hash = crate::gpu::shaders::hash_words(instructions);
        pixel.spec = pixel.spec.replacen("s2 v ", "s2 f ", 1);
        pixel.header.truncate(0x1e);
        pixel.header[0x1b] = 5;
        for (reg, value) in [(0x203u32, 0), (0x1b6, 1 << 15), (0x1b4, 0), (0x1c5, u32::from(export)), (0x1c4, 0)] {
            pixel.header.extend_from_slice(&reg.to_le_bytes());
            pixel.header.extend_from_slice(&value.to_le_bytes());
        }
        capture.ps = Some(pixel);
        capture
    }

    #[test]
    fn p7_legacy_draw_variations_project_to_one_k2_id() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        use crate::gpu::native_pass::direct::store_id::PresetWrites;
        let capture = p7_capture(4, &[0xf8000890, 0, 0xbf810000]);
        let mut ids = std::collections::BTreeSet::new();
        let mut legacy_ids = std::collections::BTreeSet::new();
        for tune in [false, true] {
            for depth_control in [0u32, 6] {
                let mut preset = [0; 32];
                preset[4..8].copy_from_slice(&depth_control.to_le_bytes());
                let writes = PresetWrites::from_preset(&preset).unwrap();
                for (class, attachment) in [(0, "-"), (1, "i-------"), (2, "u-------")] {
                    let mut draw = capture.clone();
                    let pixel = draw.ps.as_mut().unwrap();
                    let mut spec = pixel.key_spec().unwrap();
                    spec.early_ok = tune && !(writes.z_write || writes.s_write);
                    spec.mrt[0] = rdna::translate::MrtSpec { export_format: 4, class, swz: 0 };
                    pixel.spec = spec.to_words();
                    let tags = format!("k1:000000000000000b:0000000000000016:0:-:0.00000000.00000004.0.0.0:{attachment}:{}",
                        u8::from(spec.early_ok));
                    draw.store_ids = super::super::native::decode(&tags).unwrap();
                    legacy_ids.insert(draw.id());
                    let canonical = tool::canonical_program(draw).unwrap();
                    let key = super::super::native::encode(&canonical.store_ids);
                    assert_eq!(key, "k2:000000000000000b:0000000000000016:0:-:0.00000000.00000004.0.0.0");
                    ids.insert(canonical.id());
                }
            }
        }
        assert!(legacy_ids.len() > 1);
        assert_eq!(ids.len(), 1);
    }

    #[test]
    fn p7_unbuilt_export_requires_a_class_only_at_emitted_locations() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        for (first, refused) in [(0xf800080f, false), (0xf8000890, false)] {
            let mut capture = p7_capture(9, &[first, 0, 0xbf810000]);
            capture.store_ids = super::super::native::decode(
                "k2:000000000000000b:0000000000000016:0:-:0.00000000.00000009.0.0.0").unwrap();
            let program = tool::canonical_program(capture).unwrap();
            assert_eq!(p7_unbuilt_export_refused(&program), refused);
            let id = program.store_ids.iter().find_map(|tag| tag.formed()).unwrap();
            let mut store = NativeStore::default();
            for (poison, reason) in [(Poison::PixelInputControl, Refusal::PixelInputControl),
                (Poison::MrtExportClassUnknown, Refusal::MrtExportClassUnknown),
                (Poison::BinaryVersion, Refusal::StoreMiss)]
            {
                store.by_store_id.insert(id, Err(poison));
                assert_eq!(store.p7_pair_refusal(&id), reason);
            }
        }
    }

    #[test]
    fn the_version_warning_names_the_envelope_found() {
        assert_eq!(version_warning(7, "DSA7B002"), "A7 STORE_VERSION prog=0000000000000007 found=DSA7B002 expected=DSA7B005");
        assert_eq!(version_warning(7, "DSA7B003"), "A7 STORE_VERSION prog=0000000000000007 found=DSA7B003 expected=DSA7B005");
        assert_eq!(super::super::binary_magic_name(), "DSA7B005");
        // The name comes from the file itself.
        let dir = super::super::tests::Temp::new();
        for (magic, name) in [(b"DSA7B002", "DSA7B002"), (b"DSA7B003", "DSA7B003"), (b"DSA7B004", "DSA7B004"), (b"DSA7B005", "unknown"), (b"garbage!", "unknown")] {
            let path = dir.0.join("file.bin");
            std::fs::write(&path, [&magic[..], &[0u8; 8]].concat()).unwrap();
            assert_eq!(super::super::older_magic(&path), name);
        }
        assert_eq!(super::super::older_magic(&dir.0.join("missing.bin")), "unknown");
        std::fs::write(dir.0.join("short.bin"), b"DSA7").unwrap();
        assert_eq!(super::super::older_magic(&dir.0.join("short.bin")), "unknown");
    }

    /// A real translation of `code` as a vertex stage with a push constant offset, its recipe
    /// from the store's own projection, and the saved write bits. Shared by the lowering tests.
    fn projected(code: &[u32], user: u16) -> (shaders::Prepared, Vec<RecipeRow>, Vec<ResourceWriteBits>) {
        use crate::gpu::{exec, shaders::{Found, Local, UserData}};
        use std::sync::Arc;
        let mut program = super::super::tests::sample();
        program.vs.code = code.to_vec();
        program.vs.code_hash = shaders::hash_words(code);
        let mut spec = program.vs.key_spec().unwrap();
        spec.user_sgprs = user;
        spec.sgpr_pc = Some(0);
        spec.resources = vec![rdna::translate::ResSpec::Buffer { format: 0, dst_sel: 0 }];
        program.vs.spec = spec.to_words();
        let mut ps = super::super::tests::sample().vs;
        ps.spec = ps.spec.replacen("s2 v ", "s2 f ", 1);
        ps.spec = {
            let mut spec = ps.key_spec().unwrap();
            spec.sgpr_pc = Some(4);
            spec.to_words()
        };
        let translate = |p: &StageRecord| shaders::translate_code_unkept(&p.code, p.code_hash, p.key_spec().unwrap()).unwrap();
        let vs = translate(&program.vs);
        let fs = translate(&ps);
        let (_, _, bindings) = exec::draw::a7_layout(&vs, Some(&fs), true);
        let bits: Vec<_> = vs.plan.resources.iter().map(|r| ResourceWriteBits { written: r.written, global: Some(false) }).collect();
        program.vs.write_bits = Some(bits.clone());
        let rows = recipe::project(&vs, &program.vs, &bindings).unwrap();
        let insts = Arc::new(Local(Arc::new(rdna::decode_program(code).unwrap())));
        let found = Arc::new(Found {
            insts, tr: Arc::new(Local(Arc::new(vs))), resources: Vec::new(), res_addrs: Vec::new(), reads: Vec::new(),
            words: Vec::new(), unread: Vec::new(), data_loads: Vec::new(),
        });
        let prepared = shaders::Prepared {
            stage: rdna::translate::Stage::Vertex, addr: 0x1000, found: found.into(), sgpr_data: Vec::new(),
            user: UserData::new(&[]), map_gen: 0, images_gen: 0, cmp_images: 0, cmp_depth: 0,
            code_hash: program.vs.code_hash, ahead: 0,
        };
        (prepared, rows, bits)
    }

    /// A V# and a scalar load through user pointer 0, and a V# built from user words 4 to 7.
    const VIA_POINTER: (&[u32], u16) = (&[0xf4080100, 0xfa000000, 0xf4000200, 0xfa000010, 0xbf8cc07f,
        0xe0301000, 0x80010100, 0x7e040208, 0xbf810000], 2);
    const VIA_USER_WORDS: (&[u32], u16) = (&[0xe0301000, 0x80010100, 0xbf810000], 8);

    #[test]
    fn lowered_layout_equals_the_translators() {
        use plan::{PtrRef, Src};
        use rdna::translate as tr;
        for (code, user) in [VIA_POINTER, VIA_USER_WORDS] {
            let (p, rows, bits) = projected(code, user);
            let t = &p.tr;
            let lowered = plan::lower_stage(&rows, &t.spec, Some(&bits), p.code_hash).unwrap();
            assert_eq!(u32::from(lowered.dwords), tr::sgpr_data_dwords(&t.plan));
            let at = |dst: u32| lowered.words.iter().find(|word| u32::from(word.dst) == dst).map(|word| word.src);
            for (load, start) in t.plan.loads.iter().zip(tr::load_offsets(&t.plan)) {
                for d in 0..load.dwords {
                    assert_eq!(at(start + d), Some(Src::Load { ptr: PtrRef::UserPtr(0), byte: load.offset + 4 * d }));
                }
            }
            let info = tr::res_info_offset(&t.plan);
            assert_eq!(lowered.resources.len(), t.plan.resources.len());
            for (r, resource) in lowered.resources.iter().enumerate() {
                assert_eq!(u32::from(resource.info_dst), info + tr::RES_INFO_DWORDS * r as u32);
                for d in 0..tr::RES_INFO_DWORDS {
                    assert_eq!(at(info + tr::RES_INFO_DWORDS * r as u32 + d), Some(Src::Info { resource: r as u16, dword: d as u8 }));
                }
                assert_eq!(resource.words.len(), t.plan.resources[r].dwords.len());
            }
            let base = tr::code_base_offset(&t.plan);
            assert_eq!((at(base), at(base + 1)), (Some(Src::CodeBase { high: false }), Some(Src::CodeBase { high: true })));
            assert_eq!((lowered.iface, lowered.user_count, lowered.descriptors), (plan::SgprIface::Push { pc: 0 }, user as u8, 2));
            assert_eq!(lowered.sgpr_binding, t.out.bindings[0].binding);
            assert_eq!(lowered.resources[0].binding, t.out.bindings[1].binding);
            assert!(lowered.words.len() as u32 <= lowered.dwords as u32);
        }
    }

    #[test]
    fn base_word_facts_equal_the_old_arms_predicate_on_the_same_translation() {
        use crate::gpu::native_pass::direct::part::GS_USER_DATA;
        let mut masks = Vec::new();
        for (code, user) in [VIA_POINTER, VIA_USER_WORDS] {
            let (p, rows, bits) = projected(code, user);
            let lowered = plan::lower_stage(&rows, &p.tr.spec, Some(&bits), p.code_hash).unwrap();
            masks.push(lowered.user_mask);
            for inst_loc in 0..GS_USER_DATA + 40 {
                let expected = (GS_USER_DATA..GS_USER_DATA + 32).contains(&inst_loc)
                    .then(|| shaders::uses_user_word(&p, (inst_loc - GS_USER_DATA) as u16));
                assert_eq!(plan::uses_base_word(lowered.user_mask, inst_loc), expected, "{code:x?} inst_loc {inst_loc:#x}");
            }
        }
        assert_eq!(masks[0], 0b11, "a pointer in user words 0 and 1");
        assert_eq!(masks[1], 0xf0, "a V# in user words 4 to 7");
    }

    #[test]
    fn a_loaded_pair_lowers_once_and_a_missing_recipe_refuses_by_name() {
        let (p, rows, bits) = projected(VIA_POINTER.0, VIA_POINTER.1);
        let mut arena = vec![rows[0]];
        let range = RecipeRange::append(&mut arena, rows.clone());
        let source = |range| StageSource { range, spec: &p.tr.spec, write_bits: Some(&bits), code_hash: 5 };
        assert_eq!(lower_loaded(&arena, source(Some(range)), None, false).unwrap().vertex.code_hash, 5);
        assert_eq!(lower_loaded(&arena, source(None), None, false).err(), Some((Refusal::ProgramInterface, "vs")));
        assert_eq!(lower_loaded(&arena, source(Some(range)), None, true).err(), Some((Refusal::ProgramInterface, "fs")));
        let pixel = lower_loaded(&arena, source(Some(range)), Some((source(Some(range)), 0x50)), true).unwrap();
        assert_eq!(pixel.pixel.map(|(_, word)| word), Some(0x50));
        let store = NativeStore::default();
        assert!(store.lowered(0).is_none());
    }

    /// Needs private data, so it is ignored. `DS_P3A_FIXTURE` names a folder with `capture/` (a
    /// capture session folder: manifest.txt and programs/) and `store/` (what the offline tool
    /// built from it). It reads only those two folders. Every pair of the manifest: its
    /// saved binaries' recipe rows must equal the rows the store's own projection makes from the
    /// capture's program, fit `MAX_ROWS` and validate; each stage's lowering is printed with its
    /// Binding rows, so a family's image bindings can be read off the output.
    #[test]
    #[ignore = "reads a private capture and store named by DS_P3A_FIXTURE"]
    fn real_pairs_read_back_equal_and_lower() {
        use super::super::{BINARY_MAGIC, Bytes, vulkan::Sources};
        let root = PathBuf::from(std::env::var_os("DS_P3A_FIXTURE").expect("DS_P3A_FIXTURE names a folder with capture/ and store/"));
        let (capture, store) = (root.join("capture"), root.join("store"));
        let manifest = Manifest::read(&capture).unwrap();
        // The binaries of every driver folder under the store, by file name.
        let mut binaries: Vec<(String, PathBuf)> = Vec::new();
        for folder in std::fs::read_dir(&store).unwrap().flatten().filter(|entry| entry.path().is_dir()) {
            for file in std::fs::read_dir(folder.path()).unwrap().flatten() {
                binaries.push((file.file_name().to_string_lossy().into_owned(), file.path()));
            }
        }
        let saved_rows = |path: &Path, program: u64| {
            let bytes = std::fs::read(path).unwrap();
            let mut input = Bytes::checked(&bytes, BINARY_MAGIC).unwrap();
            input.bytes(8 * 1024).unwrap();
            let (_stage, _next, _spirv, _bindings, _subgroup) =
                (input.u32().unwrap(), input.u32().unwrap(), input.u64().unwrap(), input.u64().unwrap(), input.u32().unwrap());
            assert_eq!(input.u64().unwrap(), program);
            recipe::read(&mut input).unwrap()
        };
        let mut seen = BTreeSet::new();
        let (mut stages, mut lowered, mut refused) = (0, 0, 0);
        for (family, rows) in manifest.pairs.iter() {
            for row in rows.iter().filter(|row| seen.insert(row.id)) {
                let program = tool::read_program(&capture, row).unwrap();
                let checked = Sources::check(&program).unwrap();
                assert!(checked.hashes_match, "{:016x}: the SPIR-V differs from the capture", row.id);
                let projected = checked.sources.unwrap().recipes;
                let stages_of = [(&program.vs, "vs", Some(&projected.vs)), (program.ps.as_ref().unwrap_or(&program.vs), "fs", projected.fs.as_ref())];
                for (record, name, expected) in stages_of {
                    let Some(expected) = expected else { continue };
                    let prefix = format!("{:016x}-{name}-", row.id);
                    let found: Vec<_> = binaries.iter().filter(|(file, _)| file.starts_with(&prefix) && file.ends_with(".bin")).collect();
                    assert!(!found.is_empty(), "{prefix}: no saved binary under store/");
                    for (_, path) in found {
                        assert_eq!(&saved_rows(path, row.id), expected, "{prefix}: saved rows differ from the projection");
                    }
                    assert!(expected.len() <= recipe::MAX_ROWS);
                    let spec = record.key_spec().unwrap();
                    recipe::validate(expected, &spec, record, &program.bindings).unwrap();
                    stages += 1;
                    let result = plan::lower_stage(expected, &spec, record.write_bits.as_deref(), record.code_hash);
                    match &result {
                        Ok(_) => lowered += 1,
                        Err(_) => refused += 1,
                    }
                    // The saved Stores row, read from the rows themselves (a refused lowering has none).
                    let stores = recipe::stores(expected).map_or_else(|| "?".to_owned(), |(kinds, _)| format!("{:x}", kinds.0));
                    println!("A7 P3A_STAGE family={family} prog={:016x} stage={name} rows={} stores={stores} lowering={}", row.id, expected.len(),
                        result.as_ref().map_or_else(|refusal| refusal.name().to_owned(), |stage| format!("ok dwords={} descriptors={} write_slots={:?} bound_slots={:?}", stage.dwords, stage.descriptors, stage.write_slots, stage.bound_slots)));
                    for binding in expected.iter().filter(|row| row.op == recipe::RecipeOp::Binding) {
                        println!("A7 P3A_BINDING prog={:016x} stage={name} kind={} slot={} resource={} count={}", row.id, binding.flags, binding.a, binding.b, binding.c);
                    }
                }
            }
        }
        println!("A7 P3A_FIXTURE pairs={} stages={stages} lowered={lowered} refused={refused}", seen.len());
        assert!(stages > 0);
    }
}

#[cfg(test)]
mod load_thread_seam_tests {
    use super::{default_load_threads, load_threads, load_threads_for};

    #[test]
    fn only_whole_loads_raise_the_default_on_wide_hosts() {
        for (available, ordinary, whole) in [(4, 4, 4), (16, 16, 16), (23, 16, 16), (24, 16, 24), (64, 16, 24)] {
            assert_eq!(default_load_threads(false, available), ordinary);
            assert_eq!(default_load_threads(true, available), whole);
        }
    }

    /// A test's own thread count (`test_state::set_load_threads`) is read by this thread only, ends with its guard, and leaves the
    /// environment alone; without one `load_threads` answers as before.
    #[test]
    fn the_load_thread_count_is_per_thread_and_restores() {
        let env = std::env::var("DS_LOAD_THREADS").ok();
        let normal = load_threads();
        let whole = load_threads_for(true);
        {
            let _one = crate::mem::test_state::set_load_threads(1);
            assert_eq!(load_threads(), 1);
            assert_eq!(load_threads_for(true), 1);
            std::thread::spawn(move || {
                assert_eq!(load_threads(), normal);
                assert_eq!(load_threads_for(true), whole);
            }).join().unwrap();
        }
        assert_eq!(load_threads(), normal);
        assert_eq!(load_threads_for(true), whole);
        assert_eq!(std::env::var("DS_LOAD_THREADS").ok(), env, "the environment is untouched");
    }
}
