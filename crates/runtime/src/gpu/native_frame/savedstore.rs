//! M1 merge point 1: the native shader store of the saved-frame replay (`issue::seam::ShaderStore`).
//!
//! The store is the one `--native-objects prepare` built from the frame's capture input (`storecap.rs`, lane F1):
//! `<store>/<driver folder>/<id>-vs|fs-<driver>.bin` shader objects next to the capture folder's `manifest.txt`
//! and `programs/<id>.a7p`. It is loaded with the startup loader (`NativeStore::load`), which validates every
//! binary and recipe, and is only read: nothing is built, written or compiled in a frame.
//!
//! A draw's pair is found by the code hashes of its two stages and the form of its vertex stage (`GraphicsKey`, the
//! old core's `Prepared::code_hash`; plain, or the base-instance form of an indirect draw), which the capture records
//! carry (the saved frame's records have no formed shader store id). A pair that is not
//! in the store is refused by the name the loader gave the record (`pixel_input_control`,
//! `recipe_unsupported_mode:<clause>`, ...), else `store_miss`. Compute programs have no native form yet (lane G):
//! every compute lookup is `store_miss`.

use super::compute::{BindKind, ComputeId, ComputeStore, CsBinding, CsProgram, NoComputeStore};
use super::issue::seam::{GfxStage, GraphicsKey, GraphicsProgram, ShaderStore};
use crate::gpu::native_pass::direct::store::startup::{self, BindingClass, GraphicsEntry, NativeStore, StoredBinding};
use parking_lot::Mutex;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// The store folders of a saved frame by the layout the lanes use: `<perf-runs>/saves/<name>` is stored in
/// `<perf-runs>/m1-store/<name>` and built from `<perf-runs>/m1-store/<name>-input`.
pub fn default_folders(save: &Path) -> Option<(PathBuf, PathBuf)> {
    let name = save.file_name()?.to_str()?;
    let root = save.parent()?.parent()?.join("m1-store");
    let (store, input) = (root.join(name), root.join(format!("{name}-input")));
    (store.is_dir() && input.is_dir()).then_some((store, input))
}

/// The loaded store. One per process (the loader's folders are configured once).
pub struct SavedStore {
    store: NativeStore,
    found: Mutex<BTreeMap<(u64, Option<u64>, Option<u8>), Result<Arc<GraphicsProgram>, &'static str>>>,
}

fn kind_of(c: BindingClass) -> Option<BindKind> {
    match c {
        BindingClass::Buffer => Some(BindKind::Buffer),
        BindingClass::Image => Some(BindKind::Image),
        BindingClass::Sampler => Some(BindKind::Sampler),
        // The draw lane refuses these by their own names (`compare_sampler_unsupported`, `binding_kind_unsupported`).
        BindingClass::CompareSampler | BindingClass::Other => None,
    }
}

fn program_of(e: GraphicsEntry) -> Result<GraphicsProgram, &'static str> {
    let o = e.objects;
    let bindings = [(GfxStage::Vertex, &e.vertex), (GfxStage::Pixel, &e.pixel)]
        .into_iter()
        .flat_map(|(stage, list)| list.iter().map(move |b: &StoredBinding| (stage, b)))
        .filter_map(|(stage, b)| kind_of(b.kind).map(|kind| (stage, CsBinding { res: b.res, kind, writes: b.written })))
        .collect();
    let pixel = (o.shaders.fragment != ash::vk::ShaderEXT::null()).then_some(o.shaders.fragment);
    Ok(GraphicsProgram { vertex: o.shaders.vertex, pixel, set_layout: o.set_layout, pipeline_layout: o.pipeline_layout, bindings, mrt: e.mrt })
}

impl SavedStore {
    /// Loads the store at `store` made from the capture folder `input`. Vulkan is up (`enable_tool` before it).
    pub fn open(store: &Path, input: &Path) -> Result<SavedStore, String> {
        startup::configure_saved(store, input)?;
        let c = crate::gpu::vk::ctx();
        let store = NativeStore::load(c).ok_or("the native store did not load (the shader-object device is not up)")?;
        Ok(SavedStore { store, found: Mutex::new(BTreeMap::new()) })
    }
}

impl ComputeStore for SavedStore {
    fn compute(&self, id: &ComputeId) -> Result<CsProgram, &'static str> {
        NoComputeStore.compute(id)
    }
}

impl ComputeStore for Arc<SavedStore> {
    fn compute(&self, id: &ComputeId) -> Result<CsProgram, &'static str> {
        (**self).compute(id)
    }
}

impl ShaderStore for Arc<SavedStore> {
    fn graphics(&self, key: &GraphicsKey) -> Result<Arc<GraphicsProgram>, &'static str> {
        (**self).graphics(key)
    }
}

impl ShaderStore for SavedStore {
    fn graphics(&self, key: &GraphicsKey) -> Result<Arc<GraphicsProgram>, &'static str> {
        let k = (key.vertex, key.pixel, key.instance_slot);
        if let Some(hit) = self.found.lock().get(&k) {
            return hit.clone();
        }
        let made = self.store.graphics_by_code(key.vertex, key.pixel, key.instance_slot).and_then(program_of).map(Arc::new);
        self.found.lock().insert(k, made.clone());
        made
    }
}
