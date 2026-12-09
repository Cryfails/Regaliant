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

use super::compute::{BindKind, ComputeId, ComputeSlotSource, ComputeSlots, ComputeStore, CsBinding, CsProgram, DispatchHeader, DispatchSpecs, LaxProgram};
use super::issue::seam::{GfxStage, GraphicsKey, GraphicsProgram, ShaderStore};
use crate::gpu::native_pass::direct::store::compute::ComputeIndex;
use crate::gpu::native_pass::direct::store::startup::{self, BindingClass, GraphicsEntry, NativeStore, StoredBinding};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// The per-thread cache in front of the graphics lookup (`SavedStore::graphics`).
#[path = "pipecache.rs"]
pub mod pipecache;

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
    /// The session's second forms of pixel programs (`forms`): made on first use in the background, never stored. A replay waits for
    /// a form it needs, so its pictures are exact.
    forms: super::forms::FormService,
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
    Ok(GraphicsProgram { vertex: o.shaders.vertex, pixel, set_layout: o.set_layout, pipeline_layout: o.pipeline_layout, bindings, bindless: o.bindless, bindless_slots, buffer_slots, addressed, #[cfg(feature = "loop-watchdog")] watchdogs, storage_images, compare_samplers, ps_early_tests: e.ps_early_tests, denorm32_left: e.denorm32_left, push: o.push, mrt: e.mrt, objects: Some(o), form: None })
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

impl SavedStore {
    /// Loads the store at `store` made from the capture folder `input`. Vulkan is up (`enable_tool` before it).
    pub fn open(store: &Path, input: &Path) -> Result<SavedStore, String> {
        startup::configure_saved(store, input)?;
        let c = crate::gpu::vk::ctx();
        let store = NativeStore::load(c).ok_or("the native store did not load (the shader-object device is not up)")?;
        let (compute, report) = startup::load_saved_compute(c)?;
        println!("native store: {} compute programs loaded, {} failed to load", report.loaded, report.failed.len());
        let refusals = read_refusals(input);
        Ok(SavedStore { store, compute, shared: false, refusals, compute_refused: BTreeMap::new(), found: pipecache::PipeMap::new(), lax: None, forms: super::forms::FormService::vulkan(true) })
    }

    /// Loads the shared store's programs for the keys of save `name` (`shared/saves/<name>.keys`), graphics and
    /// compute, with no compile. Vulkan is up. The draws must carry their keys (`DrawLane::live_shared`).
    pub fn open_shared(root: &Path, name: &str) -> Result<SavedStore, String> {
        let whole = note_whole_set(name);
        let c = crate::gpu::vk::ctx();
        // The whole-game set is loaded only on its completion record for this card and driver (`wholetool::trusted_record`): its
        // programs were lowered, made and read back by the build, so the load does not lower them again; no record, or a stale or
        // invalid one, is refused by name (the start builds the set then; nothing compiles in play).
        if whole {
            let record = startup::whole_set_record(c, root).map_err(|why| format!("the whole-game set is not loaded: {why}"))?;
            println!("whole-game set {:016x}: keys={} entries={} refused={} (completion record valid for this card and driver)", record.set, record.keys, record.entries, record.refused);
        }
        // A store of bindless programs (`m1-store/bindless-*`): the draws' keys are of the bindless form.
        crate::gpu::native_pass::direct::store::tool::set_bindless_records(crate::gpu::native_pass::direct::store::shared::is_bindless_root(root));
        let (store, keys) = NativeStore::load_shared(c, root, name)?;
        let (compute, report) = startup::load_shared_compute(c, root, &keys, whole)?;
        println!("shared store {name}: {} graphics keys, {} compute programs loaded ({} with no lowering again), {} failed to load", keys.graphics.len(), report.loaded, report.trusted, report.failed.len());
        let intern = crate::gpu::native_pass::direct::store::shared::intern;
        let refusals = keys.dispatch.iter().map(|(p, n)| (*p, intern(n))).collect();
        let compute_refused = keys.refused.iter().map(|(id, n)| (*id, intern(n))).collect();
        Ok(SavedStore { store, compute, shared: true, refusals, compute_refused, found: pipecache::PipeMap::new(), lax: None, forms: super::forms::FormService::vulkan(true) })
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
}

/// `miss` as the refusal the shared build recorded for `id`, if the lookup missed and the build named it; any
/// other result of a lookup (an ambiguity, an unmatched spec) is never renamed.
fn named_miss(refused: &BTreeMap<(u64, bool), &'static str>, id: &ComputeId, miss: &'static str) -> &'static str {
    if miss != super::compute::refusal::STORE_MISS {
        return miss;
    }
    refused.get(&(id.cs.get(), id.spec.wave64)).copied().unwrap_or(miss)
}

impl ComputeStore for SavedStore {
    fn compute(&self, id: &ComputeId) -> Result<CsProgram, &'static str> {
        self.compute.compute(id).map_err(|n| self.named_miss(id, n))
    }

    fn compute_for(&self, id: &ComputeId, specs: &DispatchSpecs, addresses: bool) -> Result<CsProgram, &'static str> {
        self.compute.compute_for(id, specs, addresses).map_err(|n| self.named_miss(id, n))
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
    fn second_form(&self, req: &super::forms::FormRequest<'_>) -> super::forms::Form {
        (**self).second_form(req)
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

    fn headerless_compute(&self) -> Vec<u64> {
        (**self).headerless_compute()
    }
}

impl ShaderStore for SavedStore {
    fn second_form(&self, req: &super::forms::FormRequest<'_>) -> super::forms::Form {
        self.forms.lookup(req)
    }

    fn compute_refusal(&self, packet: u64) -> Option<&'static str> {
        self.refusals.get(&packet).copied()
    }

    fn lax_compute(&self, id: &ComputeId, specs: Option<&DispatchSpecs>) -> Option<LaxProgram> {
        self.lax.as_ref()?.lookup(id, specs)
    }

    fn headerless_compute(&self) -> Vec<u64> {
        self.compute.from_registers()
    }

    fn graphics(&self, key: &GraphicsKey) -> Result<Arc<GraphicsProgram>, &'static str> {
        pipecache::graphics(&self.found, key, || self.graphics_from_store(key))
    }
}

impl SavedStore {
    /// The store reloaded: every recording thread's cached answer is dropped (`pipecache::PipeMap::bump`).
    pub fn bump_generation(&self) {
        self.found.bump();
    }

    /// The answer for `key` from the loaded store (the lookup the thread caches and the map sit in front of).
    fn graphics_from_store(&self, key: &GraphicsKey) -> Result<Arc<GraphicsProgram>, &'static str> {
        let entry = match (self.shared, key.key) {
            (true, Some(shared)) => {
                let plain = self.store.graphics_by_key(shared, key.vertex, key.pixel, key.instance_slot);
                // The whole-game set holds formatted buffers converted by the card's own units (`FORMAT_NATIVE`): its key is asked when the plain one has no entry.
                match (&plain, key.rt) {
                    (Err(miss), Some(Ok(rt))) if *miss == "store_miss" => self.store.graphics_by_key(rt, key.vertex, key.pixel, key.instance_slot),
                    (Err(miss), Some(Err(name))) if *miss == "store_miss" => Err(name),
                    _ => plain,
                }
            }
            // The shared store is only asked by key: a draw without one has none to give.
            (true, None) => Err("store_miss"),
            (false, _) => self.store.graphics_by_code(key.vertex, key.pixel, key.instance_slot),
        };
        entry.and_then(program_of).map(Arc::new)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::native_frame::compute::{ComputeSpec, refusal};

    #[test]
    fn a_refused_id_gives_its_name_and_an_unknown_id_stays_store_miss() {
        let id = |cs: u64, wave64| ComputeId { cs: std::num::NonZeroU64::new(cs).unwrap(), spec: ComputeSpec { wave64 } };
        let refused: BTreeMap<(u64, bool), &'static str> = [((5, true), "translator_warning")].into();
        assert_eq!(named_miss(&refused, &id(5, true), refusal::STORE_MISS), "translator_warning");
        assert_eq!(named_miss(&refused, &id(5, false), refusal::STORE_MISS), refusal::STORE_MISS);
        assert_eq!(named_miss(&refused, &id(6, true), refusal::STORE_MISS), refusal::STORE_MISS);
        assert_eq!(named_miss(&refused, &id(5, true), refusal::STORE_SPEC_AMBIGUOUS), refusal::STORE_SPEC_AMBIGUOUS);
    }

    /// Opening the whole-game set turns on the whole form of the draws' keys, and any per-save list turns it off.
    #[test]
    fn opening_the_whole_set_turns_the_whole_form_of_keys_on_and_a_per_save_list_off() {
        assert!(note_whole_set("whole"));
        assert!(crate::gpu::native_frame::stagedecode::whole_rt());
        assert!(!note_whole_set("title-97268901"));
        assert!(!crate::gpu::native_frame::stagedecode::whole_rt());
    }
}
