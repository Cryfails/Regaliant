//! M1 merge point 1: the native shader store of the saved-frame replay (`issue::seam::ShaderStore`).
//!
//! The store is the one `--native-objects prepare` built from the frame's capture input (`storecap.rs`, lane F1):
//! `<store>/<driver folder>/<id>-vs|fs-<driver>.bin` shader objects next to the capture folder's `manifest.txt`
//! and `programs/<id>.a7p`. It is loaded with the startup loader (`NativeStore::load`), which validates every
//! binary and recipe, and is only read: nothing is built, written or compiled on the frame thread. The one thing made while a session runs is a second form of a pixel program a draw's state needs (`forms`): translated and created on the form worker, kept for the session, never written.
//!
//! A draw's pair is found by the code hashes of its two stages and the form of its vertex stage (`GraphicsKey`, the
//! old core's `Prepared::code_hash`; plain, or the base-instance form of an indirect draw), which the capture records
//! carry (the saved frame's records have no formed shader store id). A pair that is not
//! in the store is refused by the name the loader gave the record (`pixel_input_control`,
//! `recipe_unsupported_mode:<clause>`, ...), else `store_miss`. Compute programs come from the store's `compute` folder (lane F2: records and driver binaries,
//! loaded with no compile); a program not in it is `store_miss`, one the build refused is not in it.

use super::issue::allwhy::what_if::translation_seal::{Adopted, stored};
use crate::gpu::native_pass::direct::store::receipts::{FlatStops, ReceiptFiles};
use super::compute::{BindKind, ComputeId, ComputeLookup, ComputeSlotSource, ComputeSlots, ComputeStore, CsBinding, CsProgram, DispatchHeader, DispatchSpecs, LaxProgram, ReplayKey, WhatIfComputeResources};
use super::issue::seam::{GfxStage, GraphicsKey, GraphicsProgram, ShaderStore};
use super::native_shader::{NativeShaderPreparation, PreparedConditionalShader, hash_words};
use super::resource::DeviceProfile;
use crate::gpu::native_pass::direct::store::compute::{ComputeIndex, ComputeRegs, receipt_selector};
use crate::gpu::native_pass::direct::store::startup::{self, BindingClass, GraphicsEntry, NativeStore, StoredBinding};
use ash::vk;
use parking_lot::Mutex;
use rdna::native_lowering::CommandInputs;
use rdna::translate::{self as tr, BindingKind};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// The per-thread cache in front of the graphics lookup (`SavedStore::graphics`).
#[path = "pipecache.rs"]
pub mod pipecache;

pub(super) fn compute_receipt_selector(
    rsrc1: u32, header: DispatchHeader, wave64: bool, specs: Vec<rdna::translate::ResSpec>, addresses: bool,
) -> u64 {
    let regs = ComputeRegs { rsrc1, rsrc2: header.rsrc2, num_thread: header.local };
    receipt_selector(&regs, wave64, specs, addresses)
}

/// The store folders of a saved frame by the layout the lanes use: `<perf-runs>/saves/<name>` is stored in
/// `<perf-runs>/m1-store/<name>` and built from `<perf-runs>/m1-store/<name>-input`.
pub fn default_folders(save: &Path) -> Option<(PathBuf, PathBuf)> {
    let name = save.file_name()?.to_str()?;
    let root = save.parent()?.parent()?.join("m1-store");
    let (store, input) = (root.join(name), root.join(format!("{name}-input")));
    (store.is_dir() && input.is_dir()).then_some((store, input))
}

/// The shared store of the same layout (`<perf-runs>/m1-store/shared`) and the key list of a saved frame
/// (`shared/saves/<name>.keys`, `name` the save folder's name), if the save has one.
pub fn shared_folders(save: &Path) -> Option<(PathBuf, String)> {
    let name = save.file_name()?.to_str()?;
    let root = save.parent()?.parent()?.join("m1-store").join("shared");
    root.join("saves").join(format!("{name}.keys")).is_file().then(|| (root, name.to_owned()))
}

/// The loaded store. One per process (the loader's folders are configured once).
pub struct SavedStore {
    store: NativeStore,
    compute: ComputeIndex,
    conditional: HashMap<(ComputeId, vk::ShaderEXT), Vec<Arc<ConditionalCompute>>>,
    /// The draws carry the shared store's key (`GraphicsKey::key`) and are looked up by it.
    shared: bool,
    /// Why the store input refused each dispatch it could not make a shape for, by the dispatch packet's address
    /// (`dispatch-refusals.txt` of the input folder; none for an input made before it existed).
    refusals: BTreeMap<u64, &'static str>,
    /// The programs the shared store's build refused at lowering, by id (`KeyList::refused`): a lookup that finds no
    /// program for the id gives back that name instead of `store_miss`. Empty for a per-save store.
    compute_refused: BTreeMap<(u64, bool), &'static str>,
    /// The answers of the graphics lookup by the draw's five-field key (the single source of truth; each recording thread's cache,
    /// `pipecache`, reads it only on a miss and is validated by its generation).
    found: pipecache::PipeMap<GraphicsProgram>,
    /// `--run-all --lax-store`: the lax store, asked only after this store has no program for a dispatch (`lax_compute`).
    lax: Option<LaxStore>,
    /// The live engine's miss log (`open_live`); None in a replay.
    misses: Option<MissLog>,
    /// The session's second forms of pixel programs (`forms`): made on first use in the background, never stored. A replay waits for
    /// a form it needs, so its pictures are exact.
    forms: super::forms::FormService,
    translation_receipts: Option<Arc<TranslationReceipts>>,
}

/// The shader object, resource slots and analysis input for one fixed-layout
/// form. Keep this object (or the store holding it) alive through completion.
pub(crate) struct ConditionalCompute {
    pub program: CsProgram,
    pub slots: ComputeSlots,
    pub prepared: PreparedConditionalShader,
    pub analysis: Arc<super::compute::Analysed>,
    device: &'static crate::gpu::native_pass::direct::device::Device,
}

impl Drop for ConditionalCompute {
    fn drop(&mut self) {
        unsafe { self.device.destroy_form(self.program.object.shader) };
    }
}

struct TranslationReceipts {
    files: ReceiptFiles,
    flat_stops: FlatStops,
    forms: super::forms::FormOrigins,
}

#[derive(Eq, Hash, PartialEq)]
enum MissKey {
    Graphics(GraphicsKey, &'static str),
    Compute { code: u64, wave64: bool, name: &'static str },
}

/// A program the live store has no entry for is refused by name and logged once, with its key, for the next store build:
/// nothing compiles in play (owner D171, G181). One line per (lookup key, refusal name); the lookup of a program the store
/// holds never reaches it. Cost of a miss: one lock and one set probe (a miss is a refusal, the rare path); a hit, none.
#[derive(Default)]
pub struct MissLog {
    seen: Mutex<HashSet<MissKey>>,
    graphics: std::sync::atomic::AtomicU64,
    compute: std::sync::atomic::AtomicU64,
    /// The write-back marks of the key spec this process asks with (`DeviceFacts::marks`): a miss with it true may be the
    /// spec mismatch (the stores were built with marks off), not a coverage gap.
    marks: bool,
}

/// The most miss lines one process writes (the counts are kept without a limit).
const MISS_LINES_MAX: u64 = 4000;

impl MissLog {
    /// Notes a refused graphics lookup; the first of its (program, name) logs.
    fn graphics(&self, key: &GraphicsKey, name: &'static str) {
        self.graphics_held(key, name, None);
    }

    /// `graphics`, with the store's own keys for the same stages' code and form (`held_pair_keys`: the keys, and how many). `Some` with
    /// none held is a pair the store lacks; with some held, the pair is in the store under another key (the draw's record differs from the
    /// build's in a field the key reads). The lookup answer is not changed by it.
    fn graphics_held(&self, key: &GraphicsKey, name: &'static str, held: Option<(&[u64], usize)>) {
        let id = MissKey::Graphics(*key, name);
        if self.seen.lock().insert(id) && self.graphics.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < MISS_LINES_MAX {
            let opt = |v: Option<u64>| v.map_or("none".to_string(), |v| format!("{v:016x}"));
            let held = held.map_or(String::new(), |(keys, total)| {
                format!(" held_pair_keys={total}[{}]", keys.iter().map(|k| format!("{k:016x}")).collect::<Vec<_>>().join(","))
            });
            crate::info!(
                "NFRAME LIVE store_refused {name} graphics key={} vs={:016x} ps={} instance_slot={} rt={} spec_marks={}{held}",
                opt(key.key), key.vertex, opt(key.pixel), key.instance_slot.map_or("none".to_string(), |s| s.to_string()),
                match key.rt { None => "none".to_string(), Some(Ok(k)) => format!("{k:016x}"), Some(Err(n)) => n.to_string() }, self.marks
            );
        }
    }

    /// Notes a refused compute lookup; the first of its (program, name) logs.
    fn compute(&self, id: &ComputeId, name: &'static str) {
        let at = MissKey::Compute { code: id.cs.get(), wave64: id.spec.wave64, name };
        if self.seen.lock().insert(at) && self.compute.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < MISS_LINES_MAX {
            crate::info!("NFRAME LIVE store_refused {name} compute id={:016x} wave64={} spec_marks={}", id.cs.get(), id.spec.wave64, self.marks);
        }
    }

    /// (graphics programs, compute programs) refused so far, each once.
    pub fn counts(&self) -> (u64, u64) {
        (self.graphics.load(std::sync::atomic::Ordering::Relaxed), self.compute.load(std::sync::atomic::Ordering::Relaxed))
    }
}

/// The lax compute store of a save (`direct/store/lax.rs`): programs the strict translator or capture refused for a form, each
/// translated with the form taken one stated way, in a store folder of their own. Read only under `--run-all`.
pub struct LaxStore {
    compute: ComputeIndex,
    /// The forms each entry records, by program id.
    forms: BTreeMap<u64, Vec<&'static str>>,
}

impl LaxStore {
    /// Loads the lax store's compute programs for the keys of save `name` (`<root>/saves/<name>.keys`). Vulkan is up.
    pub fn open(root: &Path, name: &str) -> Result<LaxStore, String> {
        let c = crate::gpu::vk::ctx();
        let keys = crate::gpu::native_pass::direct::store::shared::KeyList::read(root, name)?;
        if keys.compute.is_empty() {
            return Err(format!("the lax store has no compute keys for {name}"));
        }
        let (compute, report, forms) = startup::load_lax_compute(c, root, &keys)?;
        println!("lax store {name}: {} compute programs loaded, {} failed to load", report.loaded, report.failed.len());
        for (id, why) in &report.failed {
            println!("lax store {name}: program {id:016x} failed to load: {why}");
        }
        Ok(LaxStore { compute, forms })
    }

    fn lookup(&self, id: &ComputeId, specs: Option<&DispatchSpecs>) -> Option<LaxProgram> {
        let (program, slots, program_id) = self.compute.lax_lookup(id, specs).ok()?;
        Some(LaxProgram { program, slots, forms: self.forms.get(&program_id).cloned().unwrap_or_default() })
    }
}

fn kind_of(c: BindingClass) -> Option<BindKind> {
    match c {
        BindingClass::Buffer => Some(BindKind::Buffer),
        BindingClass::Image => Some(BindKind::Image),
        BindingClass::Sampler => Some(BindKind::Sampler),
        // The draw lane refuses these by their own names (`compare_sampler_unsupported`, `binding_kind_unsupported`).
        BindingClass::CompareSampler | BindingClass::Watchdog | BindingClass::StorageImage | BindingClass::ImageTable | BindingClass::Address | BindingClass::Texel | BindingClass::Other => None,
    }
}

/// A refusal or form name kept for the process (the store's own interner: a name seen again is the same `&'static str`).
pub(super) fn intern(name: &str) -> &'static str {
    crate::gpu::native_pass::direct::store::shared::intern(name)
}

fn program_of(e: GraphicsEntry) -> Result<GraphicsProgram, &'static str> {
    let o = e.objects;
    let bindings = [(GfxStage::Vertex, &e.vertex), (GfxStage::Pixel, &e.pixel)]
        .into_iter()
        .flat_map(|(stage, list)| list.iter().map(move |b: &StoredBinding| (stage, b)))
        .filter_map(|(stage, b)| kind_of(b.kind).map(|kind| (stage, CsBinding { res: b.res, kind, writes: b.written })))
        .collect();
    #[cfg(feature = "loop-watchdog")]
    let watchdogs = [(GfxStage::Vertex, &e.vertex), (GfxStage::Pixel, &e.pixel)]
        .into_iter()
        .flat_map(|(stage, list)| list.iter().filter(|b| b.kind == BindingClass::Watchdog).map(move |b| (stage, b.slot)))
        .collect();
    let storage_images = [(GfxStage::Vertex, &e.vertex), (GfxStage::Pixel, &e.pixel)]
        .into_iter()
        .flat_map(|(stage, list)| list.iter().filter(|b| b.kind == BindingClass::StorageImage).map(move |b| (stage, b.res, b.slot)))
        .collect();
    let compare_samplers = [(GfxStage::Vertex, &e.vertex), (GfxStage::Pixel, &e.pixel)]
        .into_iter()
        .flat_map(|(stage, list)| list.iter().filter(|b| b.kind == BindingClass::CompareSampler).map(move |b| (stage, b.res, b.slot)))
        .collect();
    let pixel = (o.shaders.fragment != ash::vk::ShaderEXT::null()).then_some(o.shaders.fragment);
    // A bindless program's images and samplers (a comparing sampler too: the same array of the table): their stored rows name the array of the table each is in.
    let bindless_slots = if o.bindless {
        [(GfxStage::Vertex, &e.vertex), (GfxStage::Pixel, &e.pixel)]
            .into_iter()
            .flat_map(|(stage, list)| list.iter().filter(|b| matches!(b.kind, BindingClass::Image | BindingClass::Sampler | BindingClass::CompareSampler | BindingClass::StorageImage | BindingClass::ImageTable | BindingClass::Texel)).map(move |b| (stage, b.res, b.slot)))
            .collect()
    } else {
        Vec::new()
    };
    let buffer_slots = if o.bindless {
        [(GfxStage::Vertex, &e.vertex), (GfxStage::Pixel, &e.pixel)]
            .into_iter()
            .flat_map(|(stage, list)| list.iter().filter(|b| b.kind == BindingClass::Buffer).map(move |b| (stage, b.res, b.slot)))
            .collect()
    } else {
        Vec::new()
    };
    let addressed = [(GfxStage::Vertex, &e.vertex), (GfxStage::Pixel, &e.pixel)]
        .into_iter()
        .flat_map(|(stage, list)| list.iter().filter(|b| b.kind == BindingClass::Address).map(move |b| (stage, b.res)))
        .collect();
    Ok(GraphicsProgram { vertex: o.shaders.vertex, pixel, set_layout: o.set_layout, pipeline_layout: o.pipeline_layout, bindings, bindless: o.bindless, bindless_slots, buffer_slots, addressed, #[cfg(feature = "loop-watchdog")] watchdogs, storage_images, compare_samplers, ps_early_tests: e.ps_early_tests, ps_tests_declare: e.ps_tests_declare, ps_pops_interlock: e.ps_pops_interlock, pops_delivery_mask: e.pops_delivery_mask, denorm32_left: e.denorm32_left, push: o.push, mrt: e.mrt, objects: Some(o), form: None, generated: Default::default(), geometry: None, copy: None })
}

/// The file `storecap` writes next to the capture input's manifest: one `<packet address> <refusal name>` row for each
/// dispatch it made no shape for.
pub const DISPATCH_REFUSALS: &str = "dispatch-refusals.txt";

/// Reads the file. A packet address named twice with different refusals is left out (the miss then stays `store_miss`).
pub(crate) fn read_refusal_names(input: &Path) -> BTreeMap<u64, String> {
    let mut seen: BTreeMap<u64, Option<String>> = BTreeMap::new();
    let Ok(text) = std::fs::read_to_string(input.join(DISPATCH_REFUSALS)) else { return BTreeMap::new() };
    for line in text.lines() {
        let Some((addr, name)) = line.split_once(' ') else { continue };
        let Some(addr) = addr.strip_prefix("0x").and_then(|a| u64::from_str_radix(a, 16).ok()) else { continue };
        let name = name.trim();
        let entry = seen.entry(addr).or_insert_with(|| Some(name.to_owned()));
        if entry.as_deref() != Some(name) {
            *entry = None;
        }
    }
    seen.into_iter().filter_map(|(a, n)| n.map(|n| (a, n))).collect()
}

fn read_refusals(input: &Path) -> BTreeMap<u64, &'static str> {
    read_refusal_names(input).into_iter().map(|(a, n)| (a, crate::gpu::native_pass::direct::store::shared::intern(&n))).collect()
}

#[cfg(test)]
pub(super) fn read_refusals_for_test(input: &Path) -> BTreeMap<u64, &'static str> {
    read_refusals(input)
}

/// Whether the shared store `name` is the whole-game set (`store::wholetool::SET_NAME`), which holds its typed buffers at run time and is
/// keyed by the game file's origin: its draws are also keyed so (`stagedecode::set_whole_rt`), turned on here and off for a per-save
/// list (asked as before). Every opener of a shared root (`open_shared`, and a live opener of the same set) calls this once, before its
/// first draw: the form of each draw's key is one memoised lookup per stage (`stagedecode::rt_stage`), so a draw costs one probe more.
pub fn note_whole_set(name: &str) -> bool {
    let whole = name == crate::gpu::native_pass::direct::store::wholetool::SET_NAME;
    super::stagedecode::set_whole_rt(whole);
    whole
}

/// The live opener's call of `note_whole_set`: the lists under `<root>/saves/` name the set. A root whose one list is the whole-game
/// set's (`store::wholetool::SET_NAME`) is the whole set; a root with no whole list is a per-save store (the form is turned off); a root
/// with the whole list and another is refused by name: the completion record vouches for the whole list's keys only, and the two forms
/// of a draw's key cannot both be asked. Reads the folder's file names only.
pub fn note_live_root(root: &Path) -> Result<bool, String> {
    let mut lists = Vec::new();
    match std::fs::read_dir(root.join("saves")) {
        Ok(entries) => {
            for entry in entries {
                let file = entry.map_err(|e| e.to_string())?.file_name().to_string_lossy().into_owned();
                if let Some(name) = file.strip_suffix(".keys") {
                    lists.push(name.to_owned());
                }
            }
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => return Err(e.to_string()),
    }
    let set = crate::gpu::native_pass::direct::store::wholetool::SET_NAME;
    if lists.iter().any(|n| n == set) && lists.len() > 1 {
        return Err(format!("the live store root holds the whole-game list and {} other list(s): a draw's key has one form per process", lists.len() - 1));
    }
    Ok(note_whole_set(lists.first().map_or("", String::as_str)))
}

/// The refusal an offline open answers when a root that holds the whole-game list (`saves/whole.keys`) is asked under another list name.
pub const SHARED_LIST_NOT_WHOLE_SET: &str = "shared_list_not_whole_set";

/// The offline opener's call of `note_whole_set` (`SavedStore::open_shared`): the form of the draws' keys is decided from the root, as
/// `note_live_root` decides it for the live opener. A root that holds the whole-game list (`<root>/saves/whole.keys`) is the whole
/// set; it is asked as `whole` only. Asked under any other list name it stops here, by name (`shared_list_not_whole_set`), instead of
/// running with the plain form of key (`Origin::SavedFrame`) against a set that holds only `Origin::GameFile` entries, where every draw
/// would miss the store. A root with no whole list is a per-save store, asked under its list's name as before (the form is off). The
/// name `whole` asked of a root with no whole list is left to the loader (it names the missing list). Reads one file's existence.
pub fn note_shared_root(root: &Path, name: &str) -> Result<bool, String> {
    let set = crate::gpu::native_pass::direct::store::wholetool::SET_NAME;
    if name != set && root.join("saves").join(format!("{set}.keys")).is_file() {
        return Err(format!(
            "{SHARED_LIST_NOT_WHOLE_SET}: the store root {} holds the whole-game list ({set}.keys) and was asked for the list {name:?}: \
             a whole root is asked as {set:?} (--keys {set}), because its draws' keys have the whole-game form only",
            root.display()
        ));
    }
    Ok(note_whole_set(name))
}

impl SavedStore {
    #[cfg(test)]
    pub(super) fn draw_lookup_fixture(code: &[u32]) -> (Self, GraphicsKey) {
        let (store, vertex) = NativeStore::draw_lookup_fixture(code);
        let key = GraphicsKey { vertex, pixel: None, instance_slot: None, key: None, rt: None };
        (Self::for_draw_test(store), key)
    }

    #[cfg(test)]
    pub(super) fn empty_draw_fixture() -> Self {
        Self::for_draw_test(NativeStore::default())
    }

    #[cfg(test)]
    pub(super) fn for_draw_test(store: NativeStore) -> Self {
        Self {
            store, compute: ComputeIndex::new(), conditional: HashMap::new(), shared: false, refusals: BTreeMap::new(),
            compute_refused: BTreeMap::new(), found: pipecache::PipeMap::new(), lax: None,
            misses: None, forms: super::forms::FormService::vulkan(true), translation_receipts: None,
        }
    }

    /// Loads the store at `store` made from the capture folder `input`. Vulkan is up (`enable_tool` before it).
    pub fn open(store: &Path, input: &Path) -> Result<SavedStore, String> {
        Self::open_flat(store, input, None, |_, _, _| {})
    }

    pub(super) fn open_observing_compute(
        store: &Path, input: &Path, loaded: impl FnMut(u64, ash::vk::ShaderEXT, &[u32]),
    ) -> Result<SavedStore, String> {
        Self::open_flat(store, input, None, loaded)
    }

    pub(super) fn open_flat_with_receipts(
        store: &Path, input: &Path, loaded: impl FnMut(u64, ash::vk::ShaderEXT, &[u32]),
    ) -> Result<SavedStore, String> {
        let mut flat_stops = FlatStops::default();
        let mut opened = Self::open_flat(store, input, Some(&mut flat_stops), loaded)?;
        opened.install_translation_receipts(store, None, flat_stops)?;
        Ok(opened)
    }

    fn open_flat(
        store: &Path, input: &Path, flat_stops: Option<&mut FlatStops>, loaded: impl FnMut(u64, ash::vk::ShaderEXT, &[u32]),
    ) -> Result<SavedStore, String> {
        startup::configure_saved(store, input)?;
        let c = crate::gpu::vk::ctx();
        let store = NativeStore::load_flat(c, flat_stops).ok_or("the native store did not load (the shader-object device is not up)")?;
        let (compute, report) = startup::load_saved_compute(c, loaded)?;
        println!("native store: {} compute programs loaded, {} failed to load", report.loaded, report.failed.len());
        let refusals = read_refusals(input);
        Ok(SavedStore { store, compute, conditional: HashMap::new(), shared: false, refusals, compute_refused: BTreeMap::new(), found: pipecache::PipeMap::new(), lax: None, misses: None, forms: super::forms::FormService::vulkan(true), translation_receipts: None })
    }

    /// Loads the shared store's programs for the keys of save `name` (`shared/saves/<name>.keys`), graphics and
    /// compute, with no compile. Vulkan is up. The draws must carry their keys (`DrawLane::live_shared`).
    pub fn open_shared(root: &Path, name: &str) -> Result<SavedStore, String> {
        Self::open_shared_observing_compute(root, name, |_, _, _| {})
    }

    pub(super) fn open_shared_observing_compute(
        root: &Path, name: &str, loaded: impl FnMut(u64, ash::vk::ShaderEXT, &[u32]),
    ) -> Result<SavedStore, String> {
        let whole = note_shared_root(root, name)?;
        let c = crate::gpu::vk::ctx();
        // A store of bindless programs (`m1-store/bindless-*`): the draws' keys are of the bindless form.
        crate::gpu::native_pass::direct::store::tool::set_bindless_records(crate::gpu::native_pass::direct::store::shared::is_bindless_root(root));
        let (store, keys, compute, report) = if whole {
            let (reload, keys) = reload_whole(c, root, loaded)?;
            (reload.graphics, keys, reload.compute, reload.report)
        } else {
            let (store, keys) = NativeStore::load_shared(c, root, name)?;
            let (compute, report) = startup::load_shared_compute_observing(c, root, &keys, false, false, startup::load_threads(), loaded)?;
            (store, keys, compute, report)
        };
        let failures = report.failure_count();
        println!("shared store {name}: {} graphics keys, {} compute programs loaded ({} with no lowering again), {failures} failed to load", keys.graphics.len(), report.loaded, report.trusted);
        if failures != 0 {
            println!(
                "shared store {name}: compute reload errors: record refusals {:?}, absent keys {}, object or index failures {}",
                report.census.refused, report.absent.len(), report.failed.len()
            );
            if let Some(key) = report.absent.first() {
                let reason = crate::gpu::native_pass::direct::store::shared::STORE_ENTRY_ABSENT;
                println!("shared store {name}: first absent compute key {key:016x}: {reason}");
            }
            if let Some((key, reason)) = report.failed.first() {
                println!("shared store {name}: first compute object or index failure {key:016x}: {reason}");
            }
        }
        let intern = crate::gpu::native_pass::direct::store::shared::intern;
        let refusals = keys.dispatch.iter().map(|(p, n)| (*p, intern(n))).collect();
        let compute_refused = keys.refused.iter().map(|(id, n)| (*id, intern(n))).collect();
        // The miss log is on, as live has it (S4): a draw the store lacks names its keys (`NFRAME LIVE store_refused`), so the next replay can
        // say which pair is missing. One lock and one set probe per miss; a hit costs nothing.
        Ok(SavedStore { store, compute, conditional: HashMap::new(), shared: true, refusals, compute_refused, found: pipecache::PipeMap::new(), lax: None, misses: Some(MissLog::default()), forms: super::forms::FormService::vulkan(true), translation_receipts: None })
    }

    /// Whether a draw waits for its second form (a replay: the census does not depend on compile timing) or is held back while it builds
    /// (live play). An existing mode of the form service (`FormService::set_waits`); the no-game live replay sets it before its first draw.
    pub fn set_form_waits(&self, waits: bool) {
        self.forms.set_waits(waits);
    }

    /// The session's second forms: (built, refused, draws held back while pending).
    pub fn form_counts(&self) -> (u64, u64, u64) {
        self.forms.counts()
    }

    /// Adds the lax store (`--run-all --lax-store`).
    pub fn set_lax(&mut self, lax: LaxStore) {
        self.lax = Some(lax);
    }

    /// A miss (`store_miss`) of `id` by the name the build's lowering refused it with, when it did.
    fn named_miss(&self, id: &ComputeId, miss: &'static str) -> &'static str {
        named_miss(&self.compute_refused, id, miss)
    }

    /// The refusal of a compute lookup, named, and logged once per program in a live store.
    fn refused(&self, id: &ComputeId, n: &'static str) -> &'static str {
        let name = self.named_miss(id, n);
        if let Some(log) = &self.misses {
            log.compute(id, name);
        }
        name
    }
}

/// `miss` as the refusal the shared build recorded for `id`, if the lookup missed and the build named it; any
/// other result of a lookup (an ambiguity, an unmatched spec) is never renamed.
fn named_miss(refused: &BTreeMap<(u64, bool), &'static str>, id: &ComputeId, miss: &'static str) -> &'static str {
    if miss != super::compute::refusal::STORE_MISS {
        return miss;
    }
    refused.get(&(id.cs.get(), id.spec.wave64)).copied().unwrap_or(miss)
}

/// The device facts a store's keys are made with, and the live engine asks them with: the process's own (`DeviceFacts::of_device`), with
/// the write-back marks off in every field. The store's capture (the replay's `--store-input`, and the whole-game store tool's
/// `device_for_keys`) turns the old switch off (`tune write_marks` 0: the emulator's written-bit map is not part of a native
/// translation) and then reads `of_device`, which is this function's result for every field. The live engine did not turn it off, so
/// it asked with `marks=true` where the stores were made with it false (the key spec line of boots 3 and 4): a lookup could miss
/// for a spec difference, not a coverage gap. The live store and the live draw lane (`DrawLane::live_shared`) both take their facts
/// from here, so the live key spec equals the capture's for the same device by construction, and no old switch is read or set.
pub fn store_key_facts() -> super::stagedecode::DeviceFacts {
    // (The native source wall removed the write-back switches from `DeviceFacts`: there is no field to turn off.)
    super::stagedecode::DeviceFacts::of_device()
}

/// Preparation and startup use the same strict loader and the same sealed manifest.
fn reload_whole(
    c: &crate::gpu::vk::Ctx, root: &Path, loaded: impl FnMut(u64, ash::vk::ShaderEXT, &[u32]),
) -> Result<(startup::WholeReload, crate::gpu::native_pass::direct::store::shared::KeyList), String> {
    // The record and its sealed manifest are read before either half starts; their time is its own, not part of "other".
    let record_at = std::time::Instant::now();
    let (record, keys) = startup::whole_set_record(c, root)
        .map_err(|why| format!("the whole-game set is not loaded: {why}"))?;
    let record_ms = record_at.elapsed().as_millis();
    let reload = startup::load_whole(c, root, &keys, loaded)?;
    record.check_reload(reload.coverage)?;
    let coverage = reload.coverage;
    crate::info!("whole-game set {:016x}: verified inventory graphics_loaded={} graphics_refused={} compute_loaded={} compute_refused={} excluded={} record_and_manifest_ms={record_ms}",
        record.set, coverage.graphics_loaded, coverage.graphics_refused, coverage.compute_loaded, record.compute_refused, record.excluded);
    Ok((reload, keys))
}

impl SavedStore {
    /// Load the shared store before the first frame. The verified whole-game store requires its
    /// driver binaries to load. Per-save startup can rebuild from checked SPIR-V in memory.
    pub fn open_live(root: &Path) -> Result<SavedStore, String> {
        Self::open_live_with(root, true, |_| Ok(()))
    }

    pub(super) fn open_prepared_game(root: &Path) -> Result<SavedStore, String> {
        Self::open_live_with(root, false, |_| Ok(()))
    }

    /// Resolve the ordered form requests before handing the store to the live recorder.
    pub(crate) fn open_live_preparing(
        root: &Path, prepare: impl FnOnce(&Self) -> Result<(), String>,
    ) -> Result<Self, String> {
        Self::open_live_with(root, true, prepare)
    }

    fn open_live_with(
        root: &Path, rebuild_rejected: bool, prepare: impl FnOnce(&Self) -> Result<(), String>,
    ) -> Result<SavedStore, String> {
        let c = crate::gpu::vk::ctx();
        // A store of bindless programs (`m1-store/bindless-*`): the draws' keys are of the bindless form, as `open_shared` takes them.
        crate::gpu::native_pass::direct::store::tool::set_bindless_records(crate::gpu::native_pass::direct::store::shared::is_bindless_root(root));
        // Every opener of a shared root says whether it is the whole-game set, before its first draw (`note_whole_set`); the whole set
        // loads on its completion record, with no lowering again, as `open_shared` takes it.
        let whole = note_live_root(root)?;
        // Keep both Vulkan heap queries outside the load timers.
        let heaps_before = std::env::var_os("DS_COMPUTE_LOAD_TIMING").is_some_and(|value| value == "1")
            .then(|| c.heap_report());
        let private_before = crate::gpu::compbench::private_bytes() >> 20;
        let t = std::time::Instant::now();
        let mut zero_candidates = Vec::new();
        let mut conditional_candidate = |key, _, words: &[u32]| {
            let Ok(code) = rdna::decode_native_program(words) else { return };
            if code.iter().any(|inst| inst.name() == Some("v_cmpx_neq_f32"))
                && code.iter().any(|inst| inst.name().is_some_and(super::images::is_compare_sample))
            {
                zero_candidates.push((key, words.to_vec()));
            }
        };
        let (store, keys, compute, report) = if whole {
            let (reload, keys) = reload_whole(c, root, &mut conditional_candidate)?;
            (reload.graphics, keys, reload.compute, reload.report)
        } else {
            let (store, keys) = NativeStore::load_shared_all(c, root)?;
            let (compute, report) = startup::load_shared_compute_observing(c, root, &keys, false, rebuild_rejected,
                startup::load_threads(), &mut conditional_candidate)?;
            (store, keys, compute, report)
        };
        crate::info!(
            "live store {}: {} graphics keys, {} compute programs loaded ({} with no lowering again), {} failed to load, {} ms (the whole store before the first flip; compute objects {} ms on {} threads, {} ms of work)",
            root.display(), keys.graphics.len(), report.loaded, report.trusted, report.failed.len(), t.elapsed().as_millis(),
            report.wall_us / 1000, report.object_threads, report.create_us / 1000
        );
        // Every phase of the load on its own line (the sum over threads where a phase runs on several): a slow start names the phase.
        crate::info!("{}", live_phases_line(t.elapsed().as_millis() as u64, &report));
        crate::info!("NFRAME LIVE store process memory private_before={private_before} MiB private_after={} MiB", crate::gpu::compbench::private_bytes() >> 20);
        if let Some(heaps_before) = heaps_before {
            // The driver reports estimated process usage, which can include concurrent allocations.
            let heap_usage = if c.memory_budget { "process_estimate_mib" } else { "unavailable" };
            crate::info!(
                "NFRAME LIVE store memory heap_usage={heap_usage} before_load=[{heaps_before}] after_load=[{}]",
                c.heap_report()
            );
        }
        // The key spec this process asks the store with (a store miss is named with it: the saved stores were built with the
        // write-back marks off, `replay_cli.rs`, and this process reads the old front end's switches for them, `stagedecode.rs`
        // DeviceFacts::of_device: a miss while `marks` is true may be that mismatch, not a coverage gap, until lane nsrc lands).
        let f = store_key_facts();
        crate::info!(
            "NFRAME LIVE store key spec: barycentric={} subgroup_partitioned={} lod={:?}",
            f.barycentric, f.subgroup_partitioned, crate::gpu::offer_modes::current().lod
        );
        let intern = crate::gpu::native_pass::direct::store::shared::intern;
        let compute_refused = keys.refused.iter().map(|(id, n)| (*id, intern(n))).collect();
        let mut loaded = SavedStore { store, compute, conditional: HashMap::new(), shared: true, refusals: BTreeMap::new(), compute_refused, found: pipecache::PipeMap::new(), lax: None, misses: Some(MissLog::default()), forms: super::forms::FormService::vulkan(true), translation_receipts: None };
        if let Ok(profile) = crate::gpu::vk::device_profile() {
            for (key, words) in zero_candidates {
                loaded.prepare_zero_image_variant(key, &words, profile);
            }
        }
        prepare(&loaded)?;
        loaded.set_form_waits(false);
        Ok(loaded)
    }

    /// The live miss log's counts (None: not a live store).
    pub fn miss_counts(&self) -> Option<(u64, u64)> {
        self.misses.as_ref().map(MissLog::counts)
    }
}

/// The live store's phase line: the total and every phase of the graphics and compute halves in ms (`total` is the clock of the whole
/// load; the compute half's phases are in `report`, the graphics half's in `startup::graphics_load_ms`).
fn live_phases_line(total_ms: u64, report: &crate::gpu::native_pass::direct::store::computevk::LoadReport) -> String {
    let (g, gwork) = startup::graphics_load_ms();
    let r = &report.records;
    let compute_ms = ((report.root_us + report.paths_us + r.wall_us + report.wall_us + report.index_us) / 1000) as u64;
    let overlapped = startup::overlapped_halves();
    let other = unattributed_ms(total_ms, g[0], g[5], compute_ms, overlapped.map(|(wall, _, _)| wall));
    let halves = match overlapped {
        Some((wall, gw, cw)) => format!("the halves overlapped for {wall} ms on {gw} graphics + {cw} compute workers, so their walls sum past it"),
        None => "the halves ran one after the other".to_string(),
    };
    format!(
        "live store phases (ms): total {total_ms} ({halves}) = key lists {} + graphics half {} (store root and conflicts {}, threaded stage wall {} of {} work [record {} modules {} binaries {} objects {}], admission in order {}, P7 {}) + compute half {compute_ms} (root {}, paths {},          records wall {} on {} threads of {} work [read {} lowered again {} compared {}], objects wall {} of {} work [file {} recipe {} driver {}], index {}) + other {other}",
        g[0], g[5], g[1], g[2], gwork[0] + gwork[1] + gwork[2] + gwork[3], gwork[0], gwork[1], gwork[2], gwork[3], g[3], g[4],
        report.root_us / 1000, report.paths_us / 1000, r.wall_us / 1000, r.threads, (r.read_us + r.lower_us + r.compare_us) / 1000,
        r.read_us / 1000, r.lower_us / 1000, r.compare_us / 1000, report.wall_us / 1000, report.create_us / 1000,
        report.binary_read_us / 1000, report.recipe_us / 1000, report.driver_us / 1000, report.index_us / 1000
    )
}

/// The part of the load's wall that no phase names. Halves that ran one after the other add; halves that overlapped took
/// `overlap_wall` together, and counting both walls would hide this part (it came out zero) instead of naming it.
fn unattributed_ms(total: u64, key_lists: u64, graphics: u64, compute: u64, overlap_wall: Option<u64>) -> u64 {
    total.saturating_sub(key_lists + overlap_wall.unwrap_or(graphics + compute))
}

impl SavedStore {
    fn prepare_zero_image_variant(&mut self, key: u64, words: &[u32], profile: &DeviceProfile) {
        let Some(cs) = std::num::NonZeroU64::new(hash_words(words)) else { return };
        let Ok(code) = rdna::decode_native_program(words) else { return };
        for wave64 in [false, true] {
            let id = ComputeId { cs, spec: super::compute::ComputeSpec { wave64 } };
            let Some(facts) = self.compute.loaded_facts(&id, key) else { continue };
            let Some(spec) = tr::Spec::from_words(&facts.spec) else { continue };
            let plan = rdna::analysis::analyze_native(&code, spec.user_sgprs, spec.user_base, &tr::spec_seeds(&spec));
            let pairs = super::compute::compare::compare_pairs(&code, &plan);
            let [pair] = pairs.as_slice() else { continue };
            let Some(guard) = super::compute::dispatch_seal::nonzero_comparison(&code, &plan, facts.rsrc2, *pair) else { continue };
            let specs = facts.resources.iter().copied().map(Some).collect::<Vec<_>>();
            let addresses = facts.addresses;
            let inputs = super::native_shader::DispatchInputEvidence {
                user: &[], plan: &plan, scalar: &|_, _| None,
                image: &|pc, resource, component| ((pc, resource, component) == (guard.pc, guard.source, 0)).then_some(0),
            };
            if let Err(why) = self.prepare_conditional_compute(id, ComputeLookup::Specs(&specs, addresses), words, profile, &inputs) {
                crate::debug!("native conditional compute {key:016x}: {why}");
            }
        }
    }

    /// Startup preparation against the exact ordinary store selection and its
    /// fixed bindless layout. The current command must later prove the guard.
    pub(crate) fn prepare_conditional_compute(
        &mut self,
        id: ComputeId,
        lookup: ComputeLookup<'_>,
        words: &[u32],
        profile: &DeviceProfile,
        inputs: &(impl CommandInputs + ?Sized),
    ) -> Result<bool, &'static str> {
        let mut program = match lookup {
            ComputeLookup::Id => self.compute.compute(&id),
            ComputeLookup::Header(header) => self.compute.compute_by_header(&id, header),
            ComputeLookup::Specs(specs, addresses) => self.compute.compute_for(&id, specs, addresses),
        }?;
        let ordinary = program.object.shader;
        let facts = self.compute.bound_facts(&id, lookup, ordinary)
            .ok_or("conditional_shader_ordinary_unproved")?;
        let spec = tr::Spec::from_words(&facts.spec)
            .ok_or("conditional_shader_spec_unavailable")?;
        if !spec.bindless || !program.object.bindless {
            return Ok(false);
        }
        if hash_words(words) != id.cs.get() {
            return Err("native_shader_code_hash_mismatch");
        }
        let code = rdna::decode_native_program(words).map_err(|_| "native_shader_decode_failed")?;
        let plan = rdna::analysis::analyze_native(&code, spec.user_sgprs, spec.user_base, &tr::spec_seeds(&spec));
        let Some(prepared) = NativeShaderPreparation::prepare_conditional(profile, &code, &plan, &spec, inputs)
            .map_err(|err| err.name)?
        else {
            return Ok(false);
        };
        let shader = &prepared.shader;
        let key = (id, ordinary);
        if self.conditional.get(&key).is_some_and(|forms| forms.iter().any(|form| {
            form.prepared.shader.key == shader.key && form.prepared.guard == prepared.guard
        })) {
            return Ok(true);
        }
        let (bindings, slots) = conditional_bindings(shader)?;
        let analysis = super::compute::SeamCompute::conditional_analysis(&prepared.code, (*shader.plan).clone(), program.rsrc2)?;
        program.bindings = bindings;
        program.partial_tail = shader.out.partial_tail;
        program.denorm32_left = crate::gpu::spirv_code::float_check(&shader.out.spirv)?;
        let (device, handle) = make_conditional_object(profile, shader)?;
        program.object.shader = handle;
        self.conditional.entry(key).or_default().push(Arc::new(ConditionalCompute {
            program, slots, prepared, analysis, device,
        }));
        Ok(true)
    }

    /// Read-only frame lookup. On a miss the caller uses the ordinary form.
    /// Keep the proven inputs pinned and use the selected plan and slots together.
    pub(crate) fn conditional_compute(
        &self,
        id: ComputeId,
        ordinary: vk::ShaderEXT,
        inputs: &dyn CommandInputs,
    ) -> Option<Arc<ConditionalCompute>> {
        self.conditional.get(&(id, ordinary))?.iter()
            .find(|entry| entry.prepared.guard.matches(inputs))
            .cloned()
    }
}

fn make_conditional_object(
    profile: &DeviceProfile,
    shader: &super::resource::PreparedShader,
) -> Result<(&'static crate::gpu::native_pass::direct::device::Device, vk::ShaderEXT), &'static str> {
    use crate::gpu::native_pass::direct::{shaders::create_flags, work};
    let ctx = crate::gpu::vk::ctx();
    let device = ctx.direct.as_ref().ok_or("conditional_shader_objects_unavailable")?;
    let spirv = crate::gpu::spirv_code::module_code_for_objects(&shader.out.spirv);
    let layout = [super::bindless::set_layout().map_err(|_| "conditional_shader_layout_unavailable")?];
    let stage = vk::ShaderStageFlags::COMPUTE;
    let full = shader.spec.lane_identity;
    let lanes = profile.modes.lowering_profile(&profile.offer, tr::Stage::Compute).subgroup_lanes;
    if full && (lanes == 0 || lanes != crate::gpu::offer_modes::current().compute_lanes) {
        return Err("conditional_shader_subgroup_unproved");
    }
    let required = if full { lanes } else if ctx.wants_subgroup32(stage) { 32 } else { 0 };
    let mut subgroup = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
        .required_subgroup_size(required);
    let bytes = unsafe {
        std::slice::from_raw_parts(spirv.as_ptr().cast::<u8>(), std::mem::size_of_val(spirv.as_ref()))
    };
    let mut info = vk::ShaderCreateInfoEXT::default()
        .stage(stage)
        .code_type(vk::ShaderCodeTypeEXT::SPIRV)
        .code(bytes)
        .name(c"main")
        .flags(create_flags(stage, full))
        .set_layouts(&layout)
        .push_constant_ranges(super::bindless::push_range());
    if required != 0 {
        info = info.push_next(&mut subgroup);
    }
    match unsafe { work::shader_objects(&device.shaders, &[info], None, work::Site::Direct) } {
        Ok(handles) if handles.first().is_some_and(|handle| *handle != vk::ShaderEXT::null()) => Ok((device, handles[0])),
        Ok(handles) | Err((handles, _)) => {
            for handle in handles.into_iter().filter(|&handle| handle != vk::ShaderEXT::null()) {
                unsafe { device.destroy_form(handle) };
            }
            Err("conditional_shader_object_unavailable")
        }
    }
}

fn conditional_bindings(
    shader: &super::resource::PreparedShader,
) -> Result<(Vec<CsBinding>, ComputeSlots), &'static str> {
    use rdna::analysis::ResKind;
    let [sgpr, rest @ ..] = shader.out.bindings.as_slice() else {
        return Err("conditional_shader_binding_unproved");
    };
    if !matches!(sgpr.kind, BindingKind::SgprData | BindingKind::SgprUniform) {
        return Err("conditional_shader_binding_unproved");
    }
    let mut slots = ComputeSlots { sgpr: sgpr.binding, res: Vec::new(), watchdog: None, bindings: 0 };
    for binding in rest {
        if binding.kind == BindingKind::LodStats {
            continue;
        }
        let index = binding.kind_resource().ok_or("conditional_shader_binding_unproved")?;
        slots.res.push(super::compute::ResSlot {
            res: index as u32,
            binding: binding.binding,
            spec: *shader.spec.resources.get(index).ok_or("conditional_shader_binding_unproved")?,
            unsupported: match binding.kind {
                BindingKind::ImageAlt(_) => Some("image_alt"),
                BindingKind::CompareSampler(_) => Some("compare_sampler"),
                _ => None,
            },
            mips: matches!(binding.kind, BindingKind::StorageImageMips(_)),
            address: matches!(binding.kind, BindingKind::Address(_)),
        });
    }
    let bindings = shader.plan.resources.iter().enumerate().map(|(index, resource)| CsBinding {
        res: index as u32,
        kind: match resource.kind {
            ResKind::Buffer | ResKind::Global => BindKind::Buffer,
            ResKind::Image => BindKind::Image,
            ResKind::ImageTable => BindKind::ImageTable,
            ResKind::Sampler => BindKind::Sampler,
        },
        writes: resource.written,
    }).collect();
    Ok((bindings, slots))
}

impl ComputeStore for SavedStore {
    fn selected_compute_store_key(
        &self, id: &ComputeId, header: Option<&DispatchHeader>,
        specs: Option<(&DispatchSpecs, bool)>, shader: ash::vk::ShaderEXT,
    ) -> Option<u64> {
        let lookup = match (specs, header) {
            (Some((specs, addresses)), _) => ComputeLookup::Specs(specs, addresses),
            (None, Some(header)) => ComputeLookup::Header(header),
            (None, None) => ComputeLookup::Id,
        };
        self.compute.bound_facts(id, lookup, shader).map(|facts| facts.program_id)
    }

    fn what_if_table_shader(&self, id: &ComputeId, shader: ash::vk::ShaderEXT, code: &[rdna::Inst]) -> Result<crate::gpu::native_frame::compute::ReplayTableShader, &'static str> {
        self.compute.what_if_table_shader(id, shader, code).or_else(|name| {
            if name == "table_probe_stored_spec_unavailable" && let Some(lax) = &self.lax {
                lax.compute.what_if_table_shader(id, shader, code)
            } else {
                Err(name)
            }
        })
    }

    fn compute(&self, id: &ComputeId) -> Result<CsProgram, &'static str> {
        self.compute.compute(id).map_err(|n| self.refused(id, n))
    }

    fn compute_for(&self, id: &ComputeId, specs: &DispatchSpecs, addresses: bool) -> Result<CsProgram, &'static str> {
        self.compute.compute_for(id, specs, addresses).map_err(|n| self.refused(id, n))
    }

    fn compute_by_header(&self, id: &ComputeId, header: &DispatchHeader) -> Result<CsProgram, &'static str> {
        self.compute.compute_by_header(id, header).map_err(|n| self.named_miss(id, n))
    }
}

impl ComputeSlotSource for SavedStore {
    fn slots(&self, id: &ComputeId) -> Result<ComputeSlots, &'static str> {
        self.compute.slots(id)
    }

    fn slots_for(&self, id: &ComputeId, specs: &DispatchSpecs, addresses: bool) -> Result<ComputeSlots, &'static str> {
        self.compute.slots_for(id, specs, addresses)
    }

    fn slots_by_header(&self, id: &ComputeId, header: &DispatchHeader) -> Result<ComputeSlots, &'static str> {
        self.compute.slots_by_header(id, header)
    }
}

impl ComputeSlotSource for Arc<SavedStore> {
    fn slots(&self, id: &ComputeId) -> Result<ComputeSlots, &'static str> {
        (**self).slots(id)
    }

    fn slots_for(&self, id: &ComputeId, specs: &DispatchSpecs, addresses: bool) -> Result<ComputeSlots, &'static str> {
        (**self).slots_for(id, specs, addresses)
    }

    fn slots_by_header(&self, id: &ComputeId, header: &DispatchHeader) -> Result<ComputeSlots, &'static str> {
        (**self).slots_by_header(id, header)
    }
}

impl ComputeStore for Arc<SavedStore> {
    fn selected_compute_store_key(
        &self, id: &ComputeId, header: Option<&DispatchHeader>,
        specs: Option<(&DispatchSpecs, bool)>, shader: ash::vk::ShaderEXT,
    ) -> Option<u64> {
        (**self).selected_compute_store_key(id, header, specs, shader)
    }

    fn what_if_table_shader(&self, id: &ComputeId, shader: ash::vk::ShaderEXT, code: &[rdna::Inst]) -> Result<crate::gpu::native_frame::compute::ReplayTableShader, &'static str> {
        (**self).what_if_table_shader(id, shader, code)
    }

    fn compute(&self, id: &ComputeId) -> Result<CsProgram, &'static str> {
        (**self).compute(id)
    }

    fn compute_for(&self, id: &ComputeId, specs: &DispatchSpecs, addresses: bool) -> Result<CsProgram, &'static str> {
        (**self).compute_for(id, specs, addresses)
    }

    fn compute_by_header(&self, id: &ComputeId, header: &DispatchHeader) -> Result<CsProgram, &'static str> {
        (**self).compute_by_header(id, header)
    }
}

impl ShaderStore for Arc<SavedStore> {
    fn conditional_compute(&self, id: ComputeId, ordinary: vk::ShaderEXT, inputs: &dyn CommandInputs) -> Option<Arc<ConditionalCompute>> {
        SavedStore::conditional_compute(self, id, ordinary, inputs)
    }

    fn what_if_stopped_compute(
        &self, id: &ComputeId, name: &'static str, lookup_name: &'static str, selector: Option<u64>,
    ) -> Result<Arc<Adopted>, &'static str> {
        (**self).what_if_stopped_compute(id, name, lookup_name, selector)
    }

    fn what_if_stopped_graphics(
        &self, key: &GraphicsKey, stage: GfxStage, name: &'static str,
    ) -> Result<Arc<Adopted>, &'static str> {
        (**self).what_if_stopped_graphics(key, stage, name)
    }

    fn what_if_form_origin(&self, program: &GraphicsProgram) -> Option<Arc<Adopted>> {
        (**self).what_if_form_origin(program)
    }

    fn what_if_form_refusal(&self, key: &super::forms::FormKey, name: &'static str) -> Option<Arc<Adopted>> {
        (**self).what_if_form_refusal(key, name)
    }

    fn what_if_bound_graphics(
        &self, key: &GraphicsKey, stage: GfxStage, shader: ash::vk::ShaderEXT,
    ) -> Result<Arc<Adopted>, &'static str> {
        (**self).what_if_bound_graphics(key, stage, shader)
    }

    fn what_if_bound_compute(
        &self, id: &ComputeId, lookup: ComputeLookup<'_>, shader: ash::vk::ShaderEXT,
    ) -> Result<Arc<Adopted>, &'static str> {
        (**self).what_if_bound_compute(id, lookup, shader)
    }

    fn what_if_graphics_table_shader(
        &self, key: &GraphicsKey, program: &GraphicsProgram, stage: rdna::translate::Stage,
        code: &super::stagedecode::Code, form: Option<&super::forms::FormSource>,
        draw_index: rdna::translate::TableProbeDrawIndex,
    ) -> Result<super::compute::ReplayTableShader, &'static str> {
        (**self).what_if_graphics_table_shader(key, program, stage, code, form, draw_index)
    }

    fn observe_compute(&self, id: &ComputeId, lookup: super::compute::ComputeLookup<'_>) -> Result<CsProgram, &'static str> {
        (**self).observe_compute(id, lookup)
    }

    fn what_if_compute_spec(
        &self, id: &ComputeId, header: &DispatchHeader, rsrc1: u32, resources: Option<&WhatIfComputeResources>,
    ) -> Result<&str, &'static str> {
        (**self).what_if_compute_spec(id, header, rsrc1, resources)
    }

    fn wait_for_form(&self, pending: super::forms::PendingForm) -> Result<bool, &'static str> {
        (**self).wait_for_form(pending)
    }

    fn second_form(&self, req: &super::forms::FormRequest<'_>) -> super::forms::Form {
        (**self).second_form(req)
    }

    fn rect_form(&self, req: &super::forms::RectRequest<'_>) -> super::forms::Form {
        (**self).rect_form(req)
    }

    fn copy_form(&self, req: &super::forms::CopyRequest<'_>) -> super::forms::Form {
        (**self).copy_form(req)
    }

    fn compute_refusal(&self, packet: u64) -> Option<&'static str> {
        (**self).compute_refusal(packet)
    }

    fn lax_compute(&self, id: &ComputeId, specs: Option<&DispatchSpecs>) -> Option<LaxProgram> {
        (**self).lax_compute(id, specs)
    }

    fn graphics(&self, key: &GraphicsKey) -> Result<Arc<GraphicsProgram>, &'static str> {
        (**self).graphics(key)
    }

    fn headerless_compute(&self) -> Vec<ReplayKey> {
        (**self).headerless_compute()
    }

    fn headerless_forms(&self) -> crate::gpu::native_pass::direct::store::compute::ReplayForms {
        (**self).headerless_forms()
    }
}

impl ShaderStore for SavedStore {
    fn conditional_compute(&self, id: ComputeId, ordinary: vk::ShaderEXT, inputs: &dyn CommandInputs) -> Option<Arc<ConditionalCompute>> {
        SavedStore::conditional_compute(self, id, ordinary, inputs)
    }

    fn what_if_stopped_compute(
        &self, id: &ComputeId, name: &'static str, lookup_name: &'static str, selector: Option<u64>,
    ) -> Result<Arc<Adopted>, &'static str> {
        let files = &self.translation_receipts.as_ref().ok_or(stored::ABSENT)?.files;
        let named = self.compute_refused.get(&(id.cs.get(), id.spec.wave64)) == Some(&name);
        files.read_compute_selection_stop(id, lookup_name, selector, named.then_some(name))
    }

    fn what_if_stopped_graphics(
        &self, key: &GraphicsKey, stage: GfxStage, name: &'static str,
    ) -> Result<Arc<Adopted>, &'static str> {
        use rdna::translate::Stage;
        let origins = self.translation_receipts.as_ref().ok_or(stored::ABSENT)?;
        let selected = if self.shared {
            let (selected, outcome) = self.select_graphics_route(key, |shared| {
                self.store.what_if_graphics_ready(shared.expect("shared graphics key"), key)
            });
            selected.filter(|&id| outcome == Err(name) && self.store.what_if_graphics_refusal(id) == Some(name))
                .ok_or(stored::ABSENT)?
        } else {
            origins.flat_stops.selected(key, name)?
        };
        let (stage, program) = match stage {
            GfxStage::Vertex => (Stage::Vertex, key.vertex),
            GfxStage::Pixel => (Stage::Fragment, key.pixel.ok_or(stored::ABSENT)?),
        };
        origins.files.read_graphics_stop(selected, stage, program, self.shared.then_some(name))
    }

    fn what_if_form_origin(&self, program: &GraphicsProgram) -> Option<Arc<Adopted>> {
        self.translation_receipts.as_ref()?.forms.ready(program)
    }

    fn what_if_form_refusal(&self, key: &super::forms::FormKey, name: &'static str) -> Option<Arc<Adopted>> {
        self.translation_receipts.as_ref()?.forms.refused(key, name)
    }

    fn what_if_bound_graphics(
        &self, key: &GraphicsKey, stage: GfxStage, shader: ash::vk::ShaderEXT,
    ) -> Result<Arc<Adopted>, &'static str> {
        let (id, program, spec, module) =
            self.select_graphics(key, |shared| self.store.what_if_bound_stage(shared, key, stage, shader))?;
        use rdna::translate::Stage;
        // The store already matched the selected handle. Check that its exact specialization
        // belongs to this slot, then read only that stage's receipt.
        match (stage, spec.stage) {
            (GfxStage::Vertex, Stage::Vertex | Stage::TessEval | Stage::MeshGs(_))
            | (GfxStage::Pixel, Stage::Fragment) => {}
            _ => return Err("selected_graphics_specialization_invalid"),
        }
        let files = &self.translation_receipts.as_ref().ok_or(stored::ABSENT)?.files;
        files.read(id, program, spec.stage, module, &spec.to_words())
    }

    fn what_if_bound_compute(
        &self, id: &ComputeId, lookup: ComputeLookup<'_>, shader: ash::vk::ShaderEXT,
    ) -> Result<Arc<Adopted>, &'static str> {
        let facts = self.compute.bound_facts(id, lookup, shader)
            .ok_or("selected_compute_artifact_unavailable")?;
        let files = &self.translation_receipts.as_ref().ok_or(stored::ABSENT)?.files;
        files.read(facts.program_id, id.cs.get(), rdna::translate::Stage::Compute, facts.spirv_hash, &facts.spec)
    }

    fn what_if_graphics_table_shader(
        &self, key: &GraphicsKey, program: &GraphicsProgram, stage: rdna::translate::Stage,
        code: &super::stagedecode::Code, form: Option<&super::forms::FormSource>,
        draw_index: rdna::translate::TableProbeDrawIndex,
    ) -> Result<super::compute::ReplayTableShader, &'static str> {
        use crate::gpu::native_pass::direct::store::computevk::replay_graphics_table_shader;
        use rdna::translate::Stage;

        const MISSING: &str = "table_probe_graphics_spec_unavailable";
        let objects = program.objects.ok_or(MISSING)?;
        let shader = match stage {
            Stage::Vertex => program.vertex,
            Stage::Fragment => program.pixel.ok_or(MISSING)?,
            Stage::Compute | Stage::MeshGs(_) | Stage::TessEval => return Err(MISSING),
        };
        if stage == Stage::Fragment && program.form.is_some() {
            let source = form.filter(|source| source.code.hash == code.hash).ok_or(MISSING)?;
            let key = self.forms.replay_form_key(shader).ok_or(MISSING)?;
            let spec = super::stagedecode::second_form_spec(&source.tr.spec, &code.insts, &key)?;
            return replay_graphics_table_shader(&objects, &code.insts, &spec, draw_index);
        }
        let keys = self.shared.then(|| [key.key, key.rt.and_then(Result::ok)]);
        let spec = self.store.replay_graphics_table_spec(shader, stage, code.hash, keys).ok_or(MISSING)?;
        replay_graphics_table_shader(&objects, &code.insts, spec, draw_index)
    }

    fn observe_compute(&self, id: &ComputeId, lookup: super::compute::ComputeLookup<'_>) -> Result<CsProgram, &'static str> {
        use super::compute::ComputeLookup;
        match lookup {
            ComputeLookup::Id => self.compute.compute(id),
            ComputeLookup::Header(header) => self.compute.compute_by_header(id, header),
            ComputeLookup::Specs(specs, addresses) => self.compute.compute_for(id, specs, addresses),
        }.map_err(|name| self.named_miss(id, name))
    }

    fn what_if_compute_spec(
        &self, id: &ComputeId, header: &DispatchHeader, rsrc1: u32, resources: Option<&WhatIfComputeResources>,
    ) -> Result<&str, &'static str> {
        let facts = self.compute.facts_for_dispatch(id, header, rsrc1, resources)
            .map_err(|name| self.named_miss(id, name))?;
        Ok(&facts.spec)
    }

    fn wait_for_form(&self, pending: super::forms::PendingForm) -> Result<bool, &'static str> {
        self.forms.retry(pending, true)
    }

    fn second_form(&self, req: &super::forms::FormRequest<'_>) -> super::forms::Form {
        use rdna::translate::Stage;
        let stored = |stage, hash| {
            let stage = match stage {
                Stage::Vertex => req.vertex.unwrap_or(req.src).tr.spec.stage,
                stage => stage,
            };
            self.linked_form_spec(req.base, stage, hash).cloned()
        };
        self.forms.lookup(&super::forms::FormRequest { key: req.key, src: req.src, base: req.base, vertex: req.vertex, stored: Some(&stored) })
    }

    fn rect_form(&self, req: &super::forms::RectRequest<'_>) -> super::forms::Form {
        self.forms.lookup_rect(req)
    }

    fn copy_form(&self, req: &super::forms::CopyRequest<'_>) -> super::forms::Form {
        let stored = |stage, hash| {
            let stage = match stage {
                rdna::translate::Stage::Vertex => req.vertex.tr.spec.stage,
                stage => stage,
            };
            self.linked_form_spec(req.base, stage, hash).cloned()
        };
        self.forms.lookup_copy(&super::forms::CopyRequest {
            vertex: req.vertex, rect: req.rect, kernel: req.kernel, pa: req.pa, provoking_last: req.provoking_last, shared: req.shared, rt: req.rt, stored: Some(&stored), base: req.base,
        })
    }

    fn compute_refusal(&self, packet: u64) -> Option<&'static str> {
        self.refusals.get(&packet).copied()
    }

    fn lax_compute(&self, id: &ComputeId, specs: Option<&DispatchSpecs>) -> Option<LaxProgram> {
        self.lax.as_ref()?.lookup(id, specs)
    }

    fn headerless_compute(&self) -> Vec<ReplayKey> {
        self.compute.replay_keys()
    }

    fn headerless_forms(&self) -> crate::gpu::native_pass::direct::store::compute::ReplayForms {
        self.compute.replay_forms()
    }

    fn graphics(&self, key: &GraphicsKey) -> Result<Arc<GraphicsProgram>, &'static str> {
        pipecache::graphics(&self.found, key, || self.graphics_from_store(key))
    }
}

impl SavedStore {
    pub(super) fn linked_form_spec(
        &self, base: &GraphicsProgram, stage: rdna::translate::Stage, hash: u64,
    ) -> Option<&rdna::translate::Spec> {
        self.store.linked_form_spec(base.objects?, stage, hash)
    }

    pub(super) fn enable_translation_receipts(&mut self, root: &Path, shared_name: &str) -> Result<(), String> {
        self.install_translation_receipts(root, Some(shared_name), FlatStops::default())
    }

    fn install_translation_receipts(&mut self, root: &Path, shared_name: Option<&str>, flat_stops: FlatStops) -> Result<(), String> {
        let origins = Arc::new(TranslationReceipts {
            files: ReceiptFiles::open(crate::gpu::vk::ctx(), root, shared_name)?,
            flat_stops,
            forms: super::forms::FormOrigins::default(),
        });
        self.translation_receipts = Some(Arc::clone(&origins));
        self.forms = super::forms::FormService::with_builder(
            Arc::new(move |key, src, base| origins.forms.build(key, src, base)), true,
        );
        Ok(())
    }

    /// The store reloaded: every recording thread's cached answer is dropped (`pipecache::PipeMap::bump`).
    pub fn bump_generation(&self) {
        self.found.bump();
    }

    /// The answer for `key` from the loaded store (the lookup the thread caches and the map sit in front of).
    fn graphics_from_store(&self, key: &GraphicsKey) -> Result<Arc<GraphicsProgram>, &'static str> {
        let entry = self.select_graphics(key, |shared| match shared {
            Some(shared) => self.store.graphics_by_key(shared, key.vertex, key.pixel, key.instance_slot),
            None => self.store.graphics_by_code(key.vertex, key.pixel, key.instance_slot),
        });
        let made = entry.and_then(program_of).map(Arc::new);
        if let (Err(name), Some(log)) = (&made, &self.misses) {
            // Only the rare refusal path scans the store; a refusal that names another cause than a missing key keeps its own line.
            if *name == "store_miss" && self.shared {
                let (keys, total) = self.store.held_pair_keys(key.vertex, key.pixel, key.instance_slot, 4);
                log.graphics_held(key, name, Some((&keys, total)));
            } else {
                log.graphics(key, name);
            }
        }
        made
    }

    fn select_graphics<T>(&self, key: &GraphicsKey, lookup: impl Fn(Option<u64>) -> Result<T, &'static str>) -> Result<T, &'static str> {
        self.select_graphics_route(key, lookup).1
    }

    fn select_graphics_route<T>(
        &self, key: &GraphicsKey, lookup: impl Fn(Option<u64>) -> Result<T, &'static str>,
    ) -> (Option<u64>, Result<T, &'static str>) {
        match (self.shared, key.key) {
            (true, Some(shared)) => {
                let plain = lookup(Some(shared));
                // The whole-game set holds formatted buffers converted by the card's own units (`FORMAT_NATIVE`): its key is asked when the plain one has no entry.
                match (&plain, key.rt) {
                    (Err(miss), Some(Ok(rt))) if *miss == "store_miss" => (Some(rt), lookup(Some(rt))),
                    (Err(miss), Some(Err(name))) if *miss == "store_miss" => (None, Err(name)),
                    _ => (Some(shared), plain),
                }
            }
            // The shared store is only asked by key: a draw without one has none to give.
            (true, None) => (None, Err("store_miss")),
            (false, _) => (None, lookup(None)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::native_frame::compute::{ComputeSpec, refusal};

    fn conditional_test_spec(
        code: &[rdna::Inst],
        regs: ComputeRegs,
    ) -> (rdna::analysis::Plan, tr::Spec) {
        use rdna::analysis::ResKind;
        let mut spec = crate::gpu::native_pass::direct::store::compute::native_spec(&regs, true, Vec::new());
        spec.bindless = true;
        spec.addresses = true;
        spec.sgpr_ubo = 0;
        let plan = rdna::analysis::analyze_native(&code, spec.user_sgprs, spec.user_base, &tr::spec_seeds(&spec));
        assert!(plan.errors.is_empty(), "{:?}", plan.errors);
        let compare_images: HashSet<_> = code.iter().filter(|inst| {
            inst.base_name().is_some_and(|name| name.starts_with("image_gather4_c") || name.starts_with("image_sample_c"))
        }).map(|inst| plan.inst_res[&inst.pc].0).collect();
        spec.resources = plan.resources.iter().enumerate().map(|(index, resource)| match resource.kind {
            ResKind::Global => tr::ResSpec::Global,
            ResKind::Buffer => tr::ResSpec::Buffer { format: 5, dst_sel: 0xfac },
            ResKind::Sampler => tr::ResSpec::Sampler,
            ResKind::Image => {
                let depth = compare_images.contains(&index);
                tr::ResSpec::Image {
                    dim: if depth { tr::ImageDim::D2Array } else { tr::ImageDim::D2 },
                    class: tr::NumClass::Float,
                    depth,
                }
            }
            _ => panic!("unexpected test resource"),
        }).collect();
        (plan, spec)
    }

    #[test]
    fn w4_conditional_recorded_shadow_programs() {
        use super::super::file_host::Save;
        use super::super::native_shader::DispatchInputEvidence;
        use super::super::resource::{BindingBackend, ShaderBackend};
        use super::super::savefmt::{BLOCK, GimgMeta, read_gimg};
        use crate::gpu::native_pass::direct::capture::{MemRead, saved_header_with};
        use crate::gpu::native_pass::direct::store::compute::ComputeCapture;
        use crate::gpu::offer::{Offer, Report};
        use crate::gpu::{offer_modes, spirv_code::FloatFacts};
        use rspirv::spirv::Op;

        let mut report = Report::everything();
        report.limits.subgroup_supported_stages = vk::ShaderStageFlags::empty();
        report.limits.subgroup_supported_operations = vk::SubgroupFeatureFlags::empty();
        report.features.maximal_reconvergence = false;
        let offer = Offer::from_report(report);
        let float = FloatFacts {
            snz: 7, preserve: 7, flush: 7, rte: 7, rtz: 7, shader: 31, ..FloatFacts::NONE
        };
        let profile = DeviceProfile {
            modes: offer_modes::modes(&offer, &float),
            offer,
            enabled: vec![1].into(),
            upscaler: Default::default(),
            shaders: ShaderBackend::Pipelines,
            bindings: BindingBackend::Indexed,
        };
        // The saves are test inputs: without the capture directory this test has nothing to read (as the other save readers do).
        let Some(saves) = std::env::var_os("RPERF_JOINED_SAVES").map(PathBuf::from) else { return };
        struct SavedRead<F>(F);
        impl<F: Fn(u64, usize) -> Option<Vec<u8>>> MemRead for SavedRead<F> {
            fn read(&mut self, address: u64, out: &mut [u8]) -> Option<()> {
                out.copy_from_slice(&(self.0)(address, out.len())?);
                Some(())
            }
        }
        for (name, address, header, length, expected_hash, active) in [
            ("title-0e11cdec", 0x1008898d00, 0x1008899500, 0x7e0, 0x47d03bf597a82414, false),
            ("1-1-v1-0e11cdec", 0x1008899800, 0x1008899f00, 0x690, 0x672e9d01066597dc, true),
        ] {
            let dir = saves.join(name);
            let save = Save::open(&dir).unwrap();
            let blocks = save.frame_blocks(3).unwrap();
            let read = |va: u64, len: usize| {
                let base = va & !(BLOCK - 1);
                let start = (va - base) as usize;
                let block = save.raw_block(*blocks.get(&base)?).ok()?;
                Some(block.get(start..start + len)?.to_vec())
            };
            let captured = |address, header, length| {
                let header_bytes = saved_header_with(header, super::super::compute::REG_PGM_LO, &mut SavedRead(&read)).unwrap();
                let words = read(address, length).unwrap().chunks_exact(4)
                    .map(|word| u32::from_le_bytes(word.try_into().unwrap())).collect::<Vec<_>>();
                ComputeCapture::new(header_bytes, &words, 0).unwrap()
            };
            let mask = captured(address, header, length);
            assert_eq!(mask.code_hash, expected_hash);
            let code = rdna::decode_native_program(&mask.code).unwrap();
            let (plan, spec) = conditional_test_spec(&code, ComputeRegs::read(&mask.header).unwrap());
            let depth = code.iter().find(|inst| inst.base_name() == Some("image_load")).unwrap();
            let depth_resource = plan.inst_res[&depth.pc].0;
            let record = save.meta.gimg[3].as_ref().unwrap();
            let scenes = GimgMeta {
                bytes: record.bytes,
                recs: record.recs.iter().filter(|entry| entry.base == 0x10c7880000 && entry.vkformat == 100).cloned().collect(),
            };
            let texels = read_gimg(&dir, 3, &scenes).unwrap();
            let [scene] = texels.as_slice() else { panic!("one scene depth image") };
            let scene_zero = scene.data.iter().all(|&byte| byte == 0);
            assert_eq!(scene_zero, !active);
            let unknown_image = |_, _, _| None;
            let use_image = |pc, resource, component| {
                (scene_zero && (pc, resource, component) == (depth.pc, depth_resource, 0)).then_some(0)
            };
            let unknown_scalar = |_: &rdna::analysis::ScalarLoad, _| None;
            let evidence = DispatchInputEvidence { user: &[], plan: &plan, scalar: &unknown_scalar, image: &use_image };
            let ordinary = NativeShaderPreparation::prepare_decoded(&profile, &code, Arc::new(plan.clone()), spec.clone());
            let ordinary = ordinary.unwrap_or_else(|err| panic!("{name}: {err}"));
            let count = |shader: &super::super::resource::PreparedShader, op| {
                rspirv::dr::load_words(&shader.out.spirv).unwrap().all_inst_iter()
                    .filter(|inst| inst.class.opcode == op).count()
            };
            if active {
                assert!(count(&ordinary, Op::ImageSampleDrefExplicitLod) > 0);
            } else {
                assert!(count(&ordinary, Op::ImageDrefGather) > 0);
            }
            let variant = NativeShaderPreparation::prepare_conditional(&profile, &code, &plan, &spec, &evidence).unwrap();
            if active {
                assert!(variant.is_none());
            } else {
                let variant = variant.expect("zero scene-depth branch");
                assert!(variant.guard.required_inputs().eq([rdna::native_lowering::CommandInput::Image {
                    pc: depth.pc, resource: depth_resource, component: 0,
                }]));
                assert!(variant.guard.matches(&evidence));
                assert!(!variant.guard.matches(&DispatchInputEvidence { image: &unknown_image, ..evidence }));
                assert!(!variant.guard.matches(&DispatchInputEvidence { image: &|_, _, _| Some(0.25f32.to_bits()), ..evidence }));
                assert_eq!(count(&variant.shader, Op::ImageDrefGather), 0);
                assert_eq!(count(&variant.shader, Op::ImageFetch), 1);
                assert_eq!(count(&variant.shader, Op::ImageWrite), 1);
                let (_, slots) = conditional_bindings(&variant.shader).unwrap();
                assert!(slots.res.iter().all(|slot| slot.spec != tr::ResSpec::Sampler));
            }

            // The companion has its own program and image lookups in both
            // captures. The mask's scene proof cannot stand in for its inputs.
            let companion = captured(0x100889a200, 0x100889a700, 0x480);
            assert_eq!(companion.code_hash, 0x07c787a8fdccbcae);
            let code = rdna::decode_native_program(&companion.code).unwrap();
            let (plan, spec) = conditional_test_spec(&code, ComputeRegs::read(&companion.header).unwrap());
            let comparisons: Vec<_> = code.iter()
                .filter(|inst| inst.base_name() == Some("image_sample_c_lz"))
                .map(|inst| plan.inst_res[&inst.pc])
                .collect();
            let [first, second] = comparisons.as_slice() else { panic!("two companion comparisons") };
            assert_eq!(first, second);
            assert!(first.1.is_some());
            assert!(plan.resources.iter().any(|resource| resource.kind == rdna::analysis::ResKind::Buffer && resource.written));
            assert!(rdna::native_lowering::prove_image_accesses(&code, &plan, &spec,
                &DispatchInputEvidence { user: &[], plan: &plan, scalar: &unknown_scalar, image: &unknown_image },
            ).is_none());
        }
    }

    #[test]
    fn w4_conditional_scalar_evidence_keeps_the_other_comparison() {
        use super::super::native_shader::DispatchInputEvidence;
        let words = [
            0xf400_0400, 0xfa00_0000, // s_load_dword s16, s[0:1], 0
            0xbf8c_c07f, 0xbf06_0210, // s_waitcnt; s_cmp_eq_u32 s16, s2
            0xbf85_0002, // s_cbranch_scc1 over the first gather
            0xf120_0128, 0x0061_0004, // image_gather4_c, s[4:11], s[12:15]
            0xbf06_8003, 0xbf85_0002, // an unknown user word can skip the second gather
            0xf120_0128, 0x0061_0004, // same comparison pair reachable on the other branch
            0xbf81_0000,
        ];
        let code = rdna::decode_native_program(&words).unwrap();
        let (plan, spec) = conditional_test_spec(&code, ComputeRegs {
            rsrc1: 0, rsrc2: 16 << 1, num_thread: [8, 8, 1],
        });
        let evidence = |scalar| DispatchInputEvidence {
            user: &[0, 0, 7], plan: &plan, scalar, image: &|_, _, _| None,
        };
        let exact = |load: &rdna::analysis::ScalarLoad, word| (load.offset == 0 && word == 0).then_some(7);
        let inputs = evidence(&exact);
        let variant = rdna::native_lowering::prove_image_accesses(&code, &plan, &spec, &inputs).unwrap();
        assert!(variant.guard.required_inputs().eq([
            rdna::native_lowering::CommandInput::Scalar { load: 0, word: 0 },
            rdna::native_lowering::CommandInput::User(2),
        ]));
        assert!(variant.guard.matches(&inputs));
        assert!(!variant.guard.matches(&evidence(&|_, _| Some(8))));
        assert!(!variant.guard.matches(&evidence(&|_, _| None)));
        assert!(variant.guard.matches(&DispatchInputEvidence {
            user: &[0, 0, 8], scalar: &|_, _| Some(8), ..inputs
        }));
        assert!(!variant.plan.inst_res.contains_key(&20));
        assert_eq!(variant.plan.inst_res.get(&36), plan.inst_res.get(&36));
        assert!(variant.plan.inst_res[&36].1.is_some());
    }

    #[test]
    fn distinct_live_graphics_routes_get_distinct_miss_receipts() {
        let log = MissLog::default();
        let first = GraphicsKey { vertex: 4, pixel: Some(7), instance_slot: None, key: Some(1), rt: Some(Ok(2)) };
        let next = GraphicsKey { rt: Some(Ok(3)), ..first };
        log.graphics(&first, "store_miss");
        log.graphics(&first, "store_miss");
        assert_eq!(log.counts(), (1, 0));

        log.graphics(&next, "store_miss");
        log.graphics(&next, "store_miss");
        assert_eq!(log.counts(), (2, 0));
    }

    #[test]
    fn a_live_compute_miss_still_counts_code_wave_and_reason() {
        let log = MissLog::default();
        let id = |code, wave64| ComputeId {
            cs: std::num::NonZeroU64::new(code).unwrap(),
            spec: ComputeSpec { wave64 },
        };
        log.compute(&id(4, false), "store_miss");
        log.compute(&id(4, false), "store_miss");
        log.compute(&id(4, true), "store_miss");
        log.compute(&id(4, true), "store_spec_ambiguous");
        log.compute(&id(5, true), "store_miss");
        assert_eq!(log.counts(), (0, 4));
    }

    #[test]
    fn translation_seal_whole_graphics_reports_the_key_the_native_lookup_took() {
        let mut store = SavedStore::empty_draw_fixture();
        store.shared = true;
        let key = GraphicsKey { vertex: 4, pixel: Some(7), instance_slot: None, key: Some(1), rt: Some(Ok(2)) };
        let ready = |id| match id {
            Some(1) => Err("store_miss"),
            Some(2) => Err("native_upper_stop"),
            _ => panic!("unexpected key"),
        };
        assert_eq!(store.select_graphics_route(&key, ready), (Some(2), Err::<(), _>("native_upper_stop")));
        assert_eq!(store.select_graphics_route(&GraphicsKey { rt: Some(Err("no_rt_key")), ..key }, ready),
            (None, Err::<(), _>("no_rt_key")));
        assert_eq!(store.select_graphics_route(&key, |id| {
            assert_eq!(id, Some(1));
            Err::<(), _>("store_key_conflict")
        }), (Some(1), Err("store_key_conflict")));
        assert_eq!(store.select_graphics_route(&key, |id| {
            assert_eq!(id, Some(1));
            Ok(4)
        }), (Some(1), Ok(4)));
    }

    /// The live engine's key spec and the store capture's agree for every field, whatever the process's old switches say: with the
    /// write-back switch ON (as a live process has it) `store_key_facts` is what the capture makes keys with (the switch off, then
    /// `of_device`), and the marks are off.
    #[test]
    fn the_live_key_spec_is_the_one_the_capture_makes() {
        if !crate::mem::test_state::isolated(concat!(module_path!(), "::the_live_key_spec_is_the_one_the_capture_makes")) {
            return;
        }
        use crate::gpu::native_frame::stagedecode::DeviceFacts;
        assert!(crate::gpu::tune::set("write_marks", 1));
        let live = store_key_facts();
        let on = DeviceFacts::of_device();
        // What the capture's two lines do (`replay_cli` and the whole-game tool's `device_for_keys`).
        assert!(crate::gpu::tune::set("write_marks", 0));
        let capture = DeviceFacts::of_device();
        assert!(crate::gpu::tune::set("write_marks", 1));
        assert_eq!(live, capture);
        assert_eq!(store_key_facts(), capture, "the live spec does not depend on the switch");
        // The fields are the process's own, as in the capture (the source wall left no write-back field in the spec).
        assert_eq!(live, on);
    }

    #[test]
    fn a_refused_id_gives_its_name_and_an_unknown_id_stays_store_miss() {
        let id = |cs: u64, wave64| ComputeId { cs: std::num::NonZeroU64::new(cs).unwrap(), spec: ComputeSpec { wave64 } };
        let refused: BTreeMap<(u64, bool), &'static str> = [((5, true), "translator_warning")].into();
        assert_eq!(named_miss(&refused, &id(5, true), refusal::STORE_MISS), "translator_warning");
        assert_eq!(named_miss(&refused, &id(5, false), refusal::STORE_MISS), refusal::STORE_MISS);
        assert_eq!(named_miss(&refused, &id(6, true), refusal::STORE_MISS), refusal::STORE_MISS);
        assert_eq!(named_miss(&refused, &id(5, true), refusal::STORE_SPEC_AMBIGUOUS), refusal::STORE_SPEC_AMBIGUOUS);
    }

    /// The process's whole-form switch is one global: the tests that set it take turns.
    static WHOLE_FORM: Mutex<()> = Mutex::new(());

    /// A live open of a root whose list is the whole-game set's takes the whole set (the form of the draws' keys on, the load trusted
    /// on the completion record); a per-save root turns it off; a root holding both is refused by name.
    #[test]
    fn a_live_open_of_a_root_named_whole_takes_the_whole_set() {
        let _one = WHOLE_FORM.lock();
        let root = std::env::temp_dir().join(format!("dsport-live-root-{}", std::process::id()));
        let saves = root.join("saves");
        std::fs::create_dir_all(&saves).unwrap();
        let list = |name: &str| std::fs::write(saves.join(format!("{name}.keys")), "").unwrap();
        list("whole");
        assert_eq!(note_live_root(&root), Ok(true));
        assert!(crate::gpu::native_frame::stagedecode::whole_rt());
        list("title-97268901");
        assert!(note_live_root(&root).unwrap_err().contains("whole-game list and 1 other"));
        std::fs::remove_file(saves.join("whole.keys")).unwrap();
        assert_eq!(note_live_root(&root), Ok(false));
        assert!(!crate::gpu::native_frame::stagedecode::whole_rt());
        std::fs::remove_dir_all(&root).unwrap();
        assert_eq!(note_live_root(&root), Ok(false), "a root with no saves folder is no whole set");
    }

    /// The offline opener decides the key form from the root (`note_shared_root`): a root with the whole list asked as `whole` is the whole
    /// set; asked under another name it stops by name; a root with only a per-save list is the plain form; and the live opener's rules
    /// (`note_live_root`) are untouched.
    #[test]
    fn csx_s2_a_whole_root_asked_under_another_name_stops_at_open() {
        let _one = WHOLE_FORM.lock();
        let root = std::env::temp_dir().join(format!("dsport-shared-root-{}", std::process::id()));
        let saves = root.join("saves");
        std::fs::create_dir_all(&saves).unwrap();
        let list = |name: &str| std::fs::write(saves.join(format!("{name}.keys")), "").unwrap();
        list("whole");
        assert_eq!(note_shared_root(&root, "whole"), Ok(true));
        assert!(crate::gpu::native_frame::stagedecode::whole_rt());
        // The same root asked as a per-save list (the copy the runner made): a named stop, and the form switch is not touched.
        let stray = note_shared_root(&root, "title-0e11cdec-sess").unwrap_err();
        assert!(stray.starts_with(SHARED_LIST_NOT_WHOLE_SET), "{stray}");
        assert!(stray.contains("--keys whole"), "{stray}");
        assert!(crate::gpu::native_frame::stagedecode::whole_rt(), "a refused open changes nothing");
        // A stray list beside the whole list does not matter when the whole list is asked.
        list("title-0e11cdec-sess");
        assert_eq!(note_shared_root(&root, "whole"), Ok(true));
        // Must change nothing: a root with only per-save lists is the plain form, asked under any of its names.
        std::fs::remove_file(saves.join("whole.keys")).unwrap();
        assert_eq!(note_shared_root(&root, "title-0e11cdec-sess"), Ok(false));
        assert!(!crate::gpu::native_frame::stagedecode::whole_rt());
        // Must change nothing: no saves folder, no whole list; the name decides as before.
        std::fs::remove_dir_all(&root).unwrap();
        assert_eq!(note_shared_root(&root, "x-sess"), Ok(false));
        assert_eq!(note_shared_root(&root, "whole"), Ok(true));
        // The live opener's own rule is unchanged: a whole list beside another list is still refused there.
        std::fs::create_dir_all(&saves).unwrap();
        list("whole");
        list("x-sess");
        assert!(note_live_root(&root).unwrap_err().contains("whole-game list and 1 other"));
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// Opening the whole-game set turns on the whole form of the draws' keys, and any per-save list turns it off.
    #[test]
    fn opening_the_whole_set_turns_the_whole_form_of_keys_on_and_a_per_save_list_off() {
        let _one = WHOLE_FORM.lock();
        assert!(note_whole_set("whole"));
        assert!(crate::gpu::native_frame::stagedecode::whole_rt());
        assert!(!note_whole_set("title-97268901"));
        assert!(!crate::gpu::native_frame::stagedecode::whole_rt());
    }

    /// Positive: a load whose halves overlapped names the time neither half accounts for against the overlapped wall. Negative: summing both
    /// walls (the old arithmetic) would hide it, and halves one after the other still add.
    #[test]
    fn overlapped_halves_do_not_hide_unattributed_time() {
        assert_eq!(unattributed_ms(14_000, 0, 9_000, 13_000, Some(12_500)), 1_500);
        assert_eq!(14_000u64.saturating_sub(9_000 + 13_000), 0);
        assert_eq!(unattributed_ms(23_000, 300, 9_000, 13_000, None), 700);
        assert_eq!(unattributed_ms(100, 0, 9_000, 13_000, Some(12_500)), 0);
    }

    /// Not a check of the suite (needs the device and a store folder): the live store's load run OFF the game, so its phases have numbers
    /// without a boot. `DS_LIVE_LOAD_STORE=<shared store root> cargo test ... live_store_load_phases_off_the_game -- --ignored --nocapture`.
    /// It makes the shader-object device as the replay does, loads every graphics key and compute program of the store's key lists as
    /// `open_live` does, prints each phase (`live_phases_line`, the line the boot prints), then loads every twelfth compute program on
    /// one thread and all of them on the load threads, so the cost of one lowering and the gain of the threads are both numbers.
    /// Nothing in the shipping path reads it; the store is read only.
    #[test]
    #[ignore = "reads the store named by DS_LIVE_LOAD_STORE and needs the device"]
    fn live_store_load_phases_off_the_game() {
        let _device = crate::mem::test_state::DEVICE.lock();
        let root = PathBuf::from(std::env::var_os("DS_LIVE_LOAD_STORE").expect("DS_LIVE_LOAD_STORE names a shared store root"));
        crate::gpu::native_pass::direct::device::enable_tool();
        crate::gpu::vk::init().unwrap();
        let c = crate::gpu::vk::ctx();
        crate::gpu::native_pass::direct::store::tool::set_bindless_records(crate::gpu::native_pass::direct::store::shared::is_bindless_root(&root));
        let t = std::time::Instant::now();
        let (_store, keys) = NativeStore::load_shared_all(c, &root).unwrap();
        let graphics_ms = t.elapsed().as_millis();
        let (compute, report) = startup::load_shared_compute(c, &root, &keys, false, true).unwrap();
        let total = t.elapsed().as_millis() as u64;
        println!("{}", live_phases_line(total, &report));
        println!("graphics half {graphics_ms} ms; compute half {} ms; {} compute programs loaded, {} failed", total as u128 - graphics_ms, report.loaded, report.failed.len());
        drop(compute);
        // One lowering's cost on one thread, over a twelfth of the programs; the threaded pass above is the whole set.
        let mut few = keys.clone();
        few.compute = keys.compute.iter().copied().step_by(12).collect();
        // One load thread for this thread's loads only (the process environment is no test's to set).
        let _one_thread = crate::mem::test_state::set_load_threads(1);
        let (_one, one) = startup::load_shared_compute(c, &root, &few, false, true).unwrap();
        let r = &one.records;
        println!(
            "one thread, {} of {} programs: records wall {} ms (read {} lowered again {} compared {} ms), objects wall {} ms (file {} recipe {} driver {} ms)",
            one.loaded + one.failed.len(), keys.compute.len(), r.wall_us / 1000, r.read_us / 1000, r.lower_us / 1000, r.compare_us / 1000,
            one.wall_us / 1000, one.binary_read_us / 1000, one.recipe_us / 1000, one.driver_us / 1000
        );
        assert!(report.loaded > 0);
    }
}
