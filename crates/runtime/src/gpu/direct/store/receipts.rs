//! Receipt files are siblings of the objects they attest. Shared builds write
//! them in the unpublished entry directory before renaming the whole entry.

use super::{StageRecord, atomic_write, checksum, child, read_limited, shared::SharedRoot, tool::Folder, vulkan::Identity};
use super::compute::{ComputeCapture, ComputeRegs, receipt_selector};
use crate::gpu::native_frame::compute::{self, ComputeId};
use crate::gpu::native_frame::issue::seam::GraphicsKey;
use crate::gpu::native_frame::issue::allwhy::what_if::translation_seal::{Adopted, stored};
use rdna::translate::{ResSpec, Stage};
use std::{collections::{BTreeMap, HashMap}, io::ErrorKind, path::{Path, PathBuf}, sync::Arc};

enum Location {
    Shared(SharedRoot),
    Saved(Folder),
}

type FlatKey = (u64, Option<u64>, Option<u16>);

/// The exact canonical IDs chosen by the flat loader's refusal table.
#[derive(Default)]
pub(in crate::gpu) struct FlatStops(BTreeMap<FlatKey, (&'static str, u64)>);

impl FlatStops {
    pub(super) fn record(&mut self, key: FlatKey, name: &'static str, id: Option<u64>) {
        if let Some(id) = id {
            self.0.insert(key, (name, id));
        } else {
            self.0.remove(&key);
        }
    }

    pub(in crate::gpu) fn selected(&self, key: &GraphicsKey, name: &'static str) -> Result<u64, &'static str> {
        let form = key.instance_slot.map(super::fromsave::instance_sgpr);
        match self.0.get(&(key.vertex, key.pixel, form)) {
            Some(&(actual, id)) if actual == name => Ok(id),
            _ => Err(stored::ABSENT),
        }
    }
}

pub(in crate::gpu) struct ReceiptFiles {
    location: Location,
    compute_namespace: u64,
    stops: parking_lot::Mutex<HashMap<(StopKey, u64, Option<&'static str>), Result<Arc<Adopted>, &'static str>>>,
    found: parking_lot::Mutex<HashMap<stored::Identity, Result<Arc<Adopted>, &'static str>>>,
}

impl ReceiptFiles {
    pub(in crate::gpu) fn open(c: &crate::gpu::vk::Ctx, root: &Path, shared_name: Option<&str>) -> Result<Self, String> {
        let identity = Identity::query(c)?;
        let location = if shared_name.is_some() {
            Location::Shared(SharedRoot::open(root, &identity, false)?)
        } else {
            Location::Saved(Folder::new(root, &identity)?)
        };
        let compute_namespace = shared_name.map_or(0, |name| checksum(name.as_bytes()));
        Ok(Self { location, compute_namespace, stops: Default::default(), found: Default::default() })
    }

    pub(in crate::gpu) fn read(
        &self, id: u64, program: u64, stage: Stage, module: u64, spec: &str,
    ) -> Result<Arc<Adopted>, &'static str> {
        let id = stored::Identity::new(id, program, stage, spec, module);
        self.found.lock().entry(id).or_insert_with(|| {
            let shared;
            let folder = match &self.location {
                Location::Shared(root) => {
                    shared = root.entry_folder(id.id).map_err(|_| stored::INVALID)?;
                    &shared
                }
                Location::Saved(folder) => folder,
            };
            let path = folder.lowering_receipt_path(id).map_err(|_| stored::INVALID)?;
            let receipt = read_receipt(&path, id);
            if id.stage == Stage::Compute && matches!(receipt, Err(stored::ABSENT)) {
                // Older success records already attest the specialization in
                // their envelope. A mismatch never falls back to other credit.
                let legacy = folder.legacy_receipt_path(id.id, id.stage).map_err(|_| stored::INVALID)?;
                return read_receipt(&legacy, id).map(Arc::new);
            }
            receipt.map(Arc::new)
        }).clone()
    }
    fn read_stop(&self, key: StopKey, program: u64, name: Option<&'static str>) -> Result<Arc<Adopted>, &'static str> {
        self.stops.lock().entry((key, program, name)).or_insert_with(|| {
            let path = match &self.location {
                Location::Shared(root) => key.shared_path(root),
                Location::Saved(folder) => key.flat_path(folder),
            }.map_err(|_| stored::INVALID)?;
            let bytes = receipt_bytes(&path)?;
            let stage = match key {
                StopKey::Graphics(_, Stage::Vertex) => stored::pre_raster_stop_stage(&bytes)?,
                _ => key.stage(),
            };
            stored::decode_stop(&bytes, key.id(), program, stage, name).map(Arc::new)
        }).clone()
    }

    pub(in crate::gpu) fn read_compute_selection_stop(
        &self, id: &ComputeId, lookup_name: &'static str, selector: Option<u64>, name: Option<&'static str>,
    ) -> Result<Arc<Adopted>, &'static str> {
        use compute::refusal;
        if name.is_none() && !matches!(lookup_name, refusal::STORE_MISS | refusal::STORE_HEADER_UNMATCHED | refusal::STORE_SPEC_UNMATCHED) {
            return Err("compute_stop_selection_unavailable");
        }
        self.read_compute_stop(id, selector.ok_or(stored::SPECIALIZATION_UNPROVED)?, name)
    }

    fn read_compute_stop(
        &self, id: &ComputeId, selector: u64, name: Option<&'static str>,
    ) -> Result<Arc<Adopted>, &'static str> {
        let code = id.cs.get();
        self.read_stop(StopKey::Compute(code, id.spec.wave64, self.compute_namespace, selector), code, name)
    }

    pub(in crate::gpu) fn read_graphics_stop(
        &self, key: u64, stage: Stage, program: u64, name: Option<&'static str>,
    ) -> Result<Arc<Adopted>, &'static str> {
        self.read_stop(StopKey::Graphics(key, stage), program, name)
    }

}

fn receipt_bytes(path: &Path) -> Result<Vec<u8>, &'static str> {
    match read_limited(path, stored::LIMIT) {
        Ok(bytes) => Ok(bytes),
        Err(error) if error.kind() == ErrorKind::NotFound => Err(stored::ABSENT),
        Err(_) => Err(stored::INVALID),
    }
}

fn read_receipt(path: &Path, id: stored::Identity) -> Result<Adopted, &'static str> {
    stored::decode(&receipt_bytes(path)?, id)
}

#[derive(Clone, Copy, Eq, Hash, PartialEq)]
enum StopKey {
    Graphics(u64, Stage),
    Compute(u64, bool, u64, u64),
}

impl StopKey {
    fn id(self) -> u64 {
        match self {
            Self::Graphics(id, _) => id,
            Self::Compute(program, wave64, namespace, selector) => {
                let mut identity = [0; 25];
                identity[..8].copy_from_slice(&program.to_le_bytes());
                identity[8..16].copy_from_slice(&namespace.to_le_bytes());
                identity[16] = u8::from(wave64);
                identity[17..].copy_from_slice(&selector.to_le_bytes());
                checksum(&identity)
            }
        }
    }

    fn stage(self) -> Stage {
        match self {
            Self::Graphics(_, stage) => stage,
            Self::Compute(..) => Stage::Compute,
        }
    }

    fn file(self) -> String {
        match self {
            Self::Graphics(key, stage) => format!("g-{key:016x}-{}.lowering", stage_name(stage)),
            Self::Compute(code, wave64, namespace, selector) =>
                format!("c-{namespace:016x}-{code:016x}-{}-{selector:016x}.lowering", u8::from(wave64)),
        }
    }

    fn shared_path(self, root: &SharedRoot) -> Result<PathBuf, String> {
        root.refusal_receipt_path(&self.file())
    }

    fn flat_path(self, folder: &Folder) -> Result<PathBuf, String> {
        let driver = checksum(folder.identity.as_bytes());
        child(&folder.dir, format!("{driver:016x}-{}", self.file()))
    }

    fn write(self, root: &SharedRoot, bytes: &[u8]) -> Result<(), String> {
        root.publish_refusal_receipt(&self.shared_path(root)?, bytes)
    }

    fn write_flat(self, folder: &Folder, bytes: &[u8]) -> Result<(), String> {
        std::fs::create_dir_all(&folder.dir).map_err(|error| error.to_string())?;
        atomic_write(&self.flat_path(folder)?, bytes).map_err(|error| error.to_string())
    }
}

fn stage_name(stage: Stage) -> &'static str {
    match stage {
        Stage::Vertex => "vs",
        Stage::Fragment => "fs",
        Stage::Compute => "cs",
        Stage::MeshGs(_) => "gs",
        Stage::TessEval => "tes",
    }
}

pub(super) type GraphicsBatch = [Option<Adopted>; 2];

pub(super) fn publish_graphics_stop(
    root: &SharedRoot, key: u64, name: &str, receipts: &GraphicsBatch,
) -> Result<(), String> {
    for (stage, receipt) in [Stage::Vertex, Stage::Fragment].into_iter().zip(receipts) {
        if let Some(receipt) = receipt {
            let stop = StopKey::Graphics(key, stage);
            stop.write(root, &stored::encode_stop(stop.id(), name, receipt)?)?;
        }
    }
    Ok(())
}

/// A lookup refusal by code and wave does not identify the specialization.
/// Keep each selected input digest, including different address forms.
pub(super) struct ComputeStops {
    namespace: u64,
    candidates: BTreeMap<(u64, bool, u64), Option<Vec<u8>>>,
}

impl ComputeStops {
    pub(super) fn new(name: Option<&str>) -> Self {
        Self { namespace: name.map_or(0, |name| checksum(name.as_bytes())), candidates: BTreeMap::new() }
    }

    pub(super) fn note(
        &mut self, capture: &ComputeCapture, wave64: bool, resources: &[ResSpec], addresses: bool,
        name: &str, receipt: Option<&Adopted>,
    ) -> Result<(), String> {
        let Ok(regs) = ComputeRegs::read(&capture.header) else { return Ok(()) };
        let selector = receipt_selector(&regs, wave64, resources.to_vec(), addresses);
        let code = capture.code_hash;
        let key = StopKey::Compute(code, wave64, self.namespace, selector);
        let bytes = receipt.map(|r| stored::encode_stop(key.id(), name, r)).transpose()?;
        match self.candidates.entry((code, wave64, selector)) {
            std::collections::btree_map::Entry::Vacant(slot) => { slot.insert(bytes); }
            std::collections::btree_map::Entry::Occupied(mut slot) if slot.get() != &bytes => {
                slot.insert(None);
            }
            _ => {}
        }
        Ok(())
    }

    fn publish(self, mut write: impl FnMut(StopKey, &[u8]) -> Result<(), String>) -> Result<(), String> {
        for ((code, wave64, selector), bytes) in self.candidates {
            if let Some(bytes) = bytes {
                write(StopKey::Compute(code, wave64, self.namespace, selector), &bytes)?;
            }
        }
        Ok(())
    }

    pub(super) fn publish_shared(self, root: &SharedRoot) -> Result<(), String> {
        self.publish(|key, bytes| key.write(root, bytes))
    }

    pub(super) fn publish_flat(self, folder: &Folder) -> Result<(), String> {
        self.publish(|key, bytes| key.write_flat(folder, bytes))
    }
}

impl Folder {
    fn legacy_receipt_path(&self, id: u64, stage: Stage) -> Result<PathBuf, String> {
        let driver = checksum(self.identity.as_bytes());
        let stage = stage_name(stage);
        child(&self.dir, format!("{id:016x}-{stage}-{driver:016x}.lowering"))
    }

    fn lowering_receipt_path(&self, id: stored::Identity) -> Result<PathBuf, String> {
        if id.stage != Stage::Compute {
            return self.legacy_receipt_path(id.id, id.stage);
        }
        let driver = checksum(self.identity.as_bytes());
        child(&self.dir, format!("{:016x}-cs-{driver:016x}-{:016x}.lowering", id.id, id.spec))
    }

    pub(super) fn write_graphics_stop(
        &self, id: u64, name: &str, receipts: &GraphicsBatch,
    ) -> Result<(), String> {
        for (stage, receipt) in [Stage::Vertex, Stage::Fragment].into_iter().zip(receipts) {
            if let Some(receipt) = receipt {
                let stop = StopKey::Graphics(id, stage);
                stop.write_flat(self, &stored::encode_stop(stop.id(), name, receipt)?)?;
            }
        }
        Ok(())
    }

    pub(super) fn write_lowering_receipt(
        &self, id: u64, stage: Stage, record: &StageRecord, hash: u64, receipt: &Adopted,
    ) -> Result<(), String> {
        let identity = stored::Identity::new(id, record.code_hash, stage, &record.spec, hash);
        let bytes = stored::encode(identity, receipt)?;
        atomic_write(&self.lowering_receipt_path(identity)?, &bytes).map_err(|error| error.to_string())
    }
}


#[cfg(test)]
mod tests {
    use super::*;
    use super::super::Program;
    use super::super::compute::{ComputeShape, refusal};
    use crate::gpu::native_frame::{compute::{ComputeSpec, content_hash}, stagedecode::{DeviceFacts, common_spec_of}};
    use std::num::NonZeroU64;

    fn root(suffix: &str) -> PathBuf {
        std::env::var_os("DS_LOWERING_RECEIPT_FIXTURE").map(PathBuf::from)
            .unwrap_or_else(|| std::env::temp_dir().join(format!("ds-lowering-receipt-{}", std::process::id())))
            .with_extension(suffix)
    }

    fn flat(folder: Folder) -> ReceiptFiles {
        ReceiptFiles {
            location: Location::Saved(folder),
            compute_namespace: 0, found: Default::default(), stops: Default::default(),
        }
    }

    /// Use the whole builder's device and the actual packaged pre-raster programs.
    #[test]
    #[ignore = "reads packaged programs from DS_R4_GAME and needs Vulkan"]
    fn translation_seal_publish_real_pre_raster_stages() {
        let _device = crate::mem::test_state::DEVICE.lock();
        use super::super::{tests::Temp, tool, vulkan::Sources, wholeset, wholetool};
        crate::gpu::native_pass::direct::device::enable_tool();
        crate::gpu::vk::init().unwrap();
        let device = DeviceFacts::of_device();
        let _bindless = tool::bindless_records();
        struct Restore(bool);
        impl Drop for Restore { fn drop(&mut self) { tool::set_bindless_records(self.0); } }
        let _restore = Restore(_bindless);
        tool::set_bindless_records(true);
        let game = PathBuf::from(std::env::var_os("DS_R4_GAME").unwrap());
        let set = wholetool::load_set(&game).unwrap();
        let tmp = Temp::new();
        let folder = Folder { dir: tmp.0.clone(), identity: "stage fixture".into() };
        let mut counts = [0; 3];
        let files = flat(Folder { dir: tmp.0.clone(), identity: folder.identity.clone() });
        let sample: Vec<_> = set.all_pairs().into_iter().step_by(100).collect();
        let mut paired = [0u32; 3];
        for (index, st) in set.stages.iter().enumerate() {
            if st.kind != wholeset::BUNDLE_VERTEX { continue; }
            let (slot, expected) = match (st.view.mesh, st.view.domain) {
                (Some(out), _) => (1, Stage::MeshGs(out)),
                (_, true) => (2, Stage::TessEval),
                (_, false) if counts[0] == 0 => (0, Stage::Vertex),
                _ => continue,
            };
            let entry = wholeset::Entry::of(st.clone());
            let plan = wholetool::PairPlan { vs: &entry, ps: None, mrt: Vec::new() };
            let mut made = wholetool::make_programs(&plan, device);
            assert!(!made.programs.is_empty(), "{expected:?} {:?} {:?}", made.refused, made.named);
            for &(_, p) in sample.iter().filter(|&&(v, _)| v == index) {
                let ps = wholeset::Entry::of(set.stages[p].clone());
                let mrt = wholeset::mrt_variants(ps.stage.view.pixel().unwrap().export_formats, &ps.facts);
                let plan = wholetool::PairPlan { vs: &entry, ps: Some(&ps), mrt };
                let pairs = wholetool::make_programs(&plan, device);
                if !pairs.refused.is_empty() {
                    assert!(!wholeset::interface_accepts(st, &ps.stage), "{expected:?} {:?}", pairs.refused);
                }
                made.programs.extend(pairs.programs);
            }
            for (key, program) in made.programs {
                if program.ps.is_some() { paired[slot] += 1; }
                let source = Sources::check_for_store(&program, &mut [None, None]).unwrap().sources.unwrap();
                let modules = source.modules();
                let hash = modules.vs_hash;
                let adopted = source.receipts[0].as_ref().unwrap();
                assert_eq!(adopted.identity().1, expected);
                let record = &program.vs;
                assert_eq!(record.key_spec().unwrap().stage, expected);
                if expected != Stage::Vertex {
                    assert_eq!(folder.write_lowering_receipt(key, Stage::Vertex, record, hash, adopted).unwrap_err(), stored::DIFFERENT);
                }
                println!("PREPARED stage={expected:?} key={key:016x} code={:016x}", record.code_hash);
                folder.publish_modules(key, &program, modules, &source).unwrap();
                let origin = files.read(key, record.code_hash, expected, hash, &record.spec).unwrap();
                // Published records use the canonical text digest. The in-memory
                // specialization digest also includes transient lowering inputs.
                assert_eq!(origin.identity(), (record.code_hash, expected, checksum(record.spec.as_bytes()), hash));
                assert_eq!(files.read(key, record.code_hash, expected, hash ^ 1, &record.spec).err(), Some(stored::DIFFERENT));
                if expected != Stage::Vertex {
                    assert_eq!(files.read(key, record.code_hash, Stage::Vertex, hash, &record.spec).err(), Some(stored::ABSENT));
                }
                let name = "refused_after_lowering";
                folder.write_graphics_stop(key, name, &source.receipts).unwrap();
                let stopped = files.read_graphics_stop(key, Stage::Vertex, record.code_hash, Some(name)).unwrap();
                assert_eq!(stopped.identity().1, expected);
                assert_eq!(files.read_graphics_stop(key, Stage::Vertex, record.code_hash, Some("other")).err(), Some(stored::DIFFERENT));
                counts[slot] += 1;
            }
        }
        assert!(counts.into_iter().all(|n| n != 0), "{counts:?}");
        assert!(paired[1] != 0 && paired[2] != 0, "{paired:?}");
    }

    #[test]
    fn translation_seal_store_write_and_read_keeps_the_original_branches() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        // The lane passes a fresh m1-store child. Other unit runners can use a
        // standalone receipt-file fixture in their own temporary directory.
        let root = root("regular");
        std::fs::create_dir(&root).unwrap();
        let folder = Folder { dir: root, identity: "fixture device".into() };
        let stage = Stage::Vertex;
        let spec = rdna::translate::Spec { bindless: true, ..common_spec_of(&DeviceFacts::default(), stage) };
        let words = vec![0xf800_08cf, 0x0302_0100, 0xbf81_0000];
        let hash = content_hash(&words);
        let mut captured = None;
        let translated = stored::translate(&words, hash, spec.clone(), &mut captured).unwrap();
        let module = super::super::words_hash(&crate::gpu::spirv_code::module_code_for_objects(&translated.out.spirv));
        let record = StageRecord {
            header: Vec::new(), code: words, code_hash: hash, spec: spec.to_words(), spirv_hash: module,
            original_modules: Vec::new(), write_bits: None,
        };
        let id = stored::Identity::new(1, hash, stage, &record.spec, module);
        let path = folder.lowering_receipt_path(id).unwrap();
        assert_eq!(read_receipt(&path, id).err(), Some(stored::ABSENT));
        folder.write_lowering_receipt(id.id, stage, &record, module, &captured.unwrap()).unwrap();
        let bytes = std::fs::read(&path).unwrap();
        let read = read_receipt(&path, id);
        std::fs::remove_file(&path).unwrap();
        assert!(read.is_ok());
        assert!(bytes.len() > 80);
        assert_eq!(read_receipt(&path, id).err(), Some(stored::ABSENT));
    }
    fn compute_shape(warning: bool, wave64: bool, local: [u32; 3]) -> ComputeShape {
        // STATUS is the unsupported S_GETREG_B32 register used by the native
        // translator warning fixture in store/compute.rs.
        let mut words = if warning { crate::gpu::lane_probe::asm::sopk("s_getreg_b32", 0, 2) } else { Vec::new() };
        words.push(0xbf81_0000);
        let capture = ComputeCapture::from_dispatch_registers(&words, 0x402c_0000, 0x84, local).unwrap();
        ComputeShape { capture, wave64, resources: Vec::new(), addresses: false }
    }

    fn compute_id(shape: &ComputeShape) -> ComputeId {
        ComputeId {
            cs: NonZeroU64::new(shape.capture.code_hash).unwrap(),
            spec: ComputeSpec { wave64: shape.wave64 },
        }
    }

    fn selector(shape: &ComputeShape) -> u64 {
        receipt_selector(&ComputeRegs::read(&shape.capture.header).unwrap(),
            shape.wave64, shape.resources.clone(), shape.addresses)
    }

    #[test]
    fn translation_seal_shared_compute_stops_keep_each_exact_specialization() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let root = root("shared-stops-specialization-receipt-path");
        std::fs::create_dir(&root).unwrap();
        let identity = Identity { uuid: [0; 16], binary_version: 0, pipeline_cache_uuid: [0; 16], modes: 0 };
        let shared = SharedRoot::open(&root, &identity, true).unwrap();
        let mut stops = ComputeStops::new(Some("fixture"));
        let namespace = stops.namespace;
        let [a, b, no_receipt] = [[64, 1, 1], [32, 2, 1], [16, 4, 1]].map(|local| compute_shape(true, true, local));
        let wave32 = compute_shape(true, false, [64, 1, 1]);
        let id = compute_id(&a);
        let name = refusal::TRANSLATOR_WARNING;
        let mut expected = Vec::new();
        for shape in [&a, &b, &wave32] {
            assert_eq!(compute_id(shape).cs, id.cs);
            let (result, receipt) = shape.lower_for_store();
            assert_eq!(result.err().unwrap().name, name);
            let key = StopKey::Compute(id.cs.get(), shape.wave64, namespace, selector(shape));
            expected.push((key.shared_path(&shared).unwrap(), stored::encode_stop(key.id(), name, receipt.as_ref().unwrap()).unwrap()));
            stops.note(&shape.capture, shape.wave64, &[], false, name, receipt.as_ref()).unwrap();
        }
        stops.note(&no_receipt.capture, true, &[], false, name, None).unwrap();
        stops.publish_shared(&shared).unwrap();
        assert_eq!(shared.counts(), (0, 0), "a receipt adds no entry or refusal names");
        assert_ne!(selector(&a), selector(&b));
        for (path, bytes) in &expected {
            assert_eq!(&std::fs::read(path).unwrap(), bytes);
        }
        let files = ReceiptFiles {
            location: Location::Shared(shared), compute_namespace: namespace,
            found: Default::default(), stops: Default::default(),
        };
        for shape in [&a, &b, &wave32] {
            assert!(files.read_compute_stop(&compute_id(shape), selector(shape), Some(name)).is_ok());
        }
        assert_eq!(files.read_compute_stop(&id, selector(&wave32), Some(name)).err(), Some(stored::ABSENT));
        assert_eq!(files.read_compute_stop(&id, selector(&no_receipt), Some(name)).err(), Some(stored::ABSENT));
        assert_eq!(files.read_compute_stop(&id, selector(&a), Some("different_stop")).err(), Some(stored::DIFFERENT));
        let other_key = StopKey::Compute(id.cs.get(), true, namespace, selector(&b));
        assert_eq!(stored::decode_stop(&expected[0].1, other_key.id(), id.cs.get(), Stage::Compute, Some(name)).err(),
            Some(stored::DIFFERENT));
        for (path, _) in expected { std::fs::remove_file(path).unwrap(); }
    }

    #[test]
    fn translation_seal_flat_compute_build_keeps_stop_and_success_receipts() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let folder = Folder { dir: root("flat-compute"), identity: "fixture device".into() };
        std::fs::create_dir(&folder.dir).unwrap();
        let stopped = compute_shape(true, true, [64, 1, 1]);
        let clean = compute_shape(false, true, [64, 1, 1]);
        let mut created = Vec::new();
        let rows = super::super::computevk::build_shapes(&folder, &[stopped.clone(), clean.clone()], |lowered, receipt| {
            assert_eq!(lowered.spirv, clean.lower().unwrap().spirv, "receipt capture preserves SPIR-V byte for byte");
            let program = &lowered.program;
            let hash = program.cs.spirv_hash;
            folder.write_lowering_receipt(program.id(), Stage::Compute, &program.cs, hash, receipt.unwrap()).unwrap();
            created.push(stored::Identity::new(program.id(), program.cs.code_hash, Stage::Compute, &program.cs.spec, hash));
            Ok(0)
        }).unwrap();
        assert_eq!(rows[0].result.as_ref().err().unwrap().name, refusal::TRANSLATOR_WARNING);
        assert!(rows[0].program.is_none());
        assert!(rows[1].result.is_ok());
        assert_eq!(created.len(), 1);
        let module = created[0];
        let strict = clean.lower().unwrap();
        let files = flat(folder);
        let id = compute_id(&stopped);
        let exact = Some(selector(&stopped));
        let name = Some(refusal::TRANSLATOR_WARNING);
        for reason in [compute::refusal::STORE_MISS, compute::refusal::STORE_HEADER_UNMATCHED, compute::refusal::STORE_SPEC_UNMATCHED] {
            assert!(files.read_compute_selection_stop(&id, reason, exact, None).is_ok(), "{reason}");
        }
        assert!(files.read_compute_selection_stop(&id, refusal::TRANSLATOR_WARNING, exact, name).is_ok());
        assert_eq!(files.read_compute_selection_stop(&id, compute::refusal::STORE_SPEC_AMBIGUOUS, exact, None).err(),
            Some("compute_stop_selection_unavailable"));
        assert_eq!(files.read_compute_selection_stop(&id, compute::refusal::STORE_SPEC_UNMATCHED, None, None).err(),
            Some(stored::SPECIALIZATION_UNPROVED));
        let other = compute_shape(true, true, [16, 4, 1]);
        assert_eq!(files.read_compute_selection_stop(&id, compute::refusal::STORE_HEADER_UNMATCHED, Some(selector(&other)), None).err(),
            Some(stored::ABSENT));
        assert_eq!(files.read_compute_stop(&compute_id(&clean), selector(&clean), None).err(), Some(stored::ABSENT));
        assert_eq!(files.read(module.id, module.program, module.stage, module.module, "another spec").err(), Some(stored::ABSENT));
        assert!(files.read(module.id, module.program, module.stage, module.module, &strict.program.cs.spec).is_ok());
        let Location::Saved(folder) = files.location else { unreachable!() };
        let legacy = folder.legacy_receipt_path(module.id, module.stage).unwrap();
        let current = folder.lowering_receipt_path(module).unwrap();
        std::fs::rename(&current, &legacy).unwrap();
        let stop = StopKey::Compute(stopped.capture.code_hash, true, 0, selector(&stopped)).flat_path(&folder).unwrap();
        let old = flat(folder);
        assert!(old.read(module.id, module.program, module.stage, module.module, &strict.program.cs.spec).is_ok());
        assert_eq!(old.read(module.id, module.program, module.stage, module.module, "another spec").err(), Some(stored::DIFFERENT));
        std::fs::remove_file(legacy).unwrap();
        std::fs::remove_file(stop).unwrap();
    }

    #[test]
    fn translation_seal_shared_graphics_keeps_each_stage_and_only_the_selected_key() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let root = root("shared-graphics");
        std::fs::create_dir(&root).unwrap();
        let identity = Identity { uuid: [0; 16], binary_version: 0, pipeline_cache_uuid: [0; 16], modes: 0 };
        let shared = SharedRoot::open(&root, &identity, true).unwrap();
        let (ready_key, stopped_key) = (10, 20);
        let folder = shared.entry_folder(ready_key).unwrap();
        std::fs::create_dir_all(&folder.dir).unwrap();
        let mut written = Vec::new();
        let mut stop_receipts = [None, None];
        for (slot, (stage, words)) in [
            (Stage::Vertex, vec![0xf800_08cf, 0x0302_0100, 0xbf81_0000]),
            (Stage::Fragment, vec![0xbf81_0000]),
        ].into_iter().enumerate() {
            let spec = common_spec_of(&DeviceFacts::default(), stage);
            let code_hash = content_hash(&words);
            let mut origin = None;
            let output = stored::translate(&words, code_hash, spec.clone(), &mut origin).unwrap();
            let module = crate::gpu::native_frame::issue::allwhy::what_if::translation_seal::module_identity(&output.out.spirv);
            let spec = spec.to_words();
            let record = StageRecord {
                header: Vec::new(), code: words, code_hash, spec, spirv_hash: module,
                original_modules: Vec::new(), write_bits: None,
            };
            let origin = origin.unwrap();
            folder.write_lowering_receipt(ready_key, stage, &record, module, &origin).unwrap();
            let id = stored::Identity::new(ready_key, code_hash, stage, &record.spec, module);
            written.push((id, record.spec));
            stop_receipts[slot] = Some(origin);
        }
        let name = "build_stopped_after_lowering";
        publish_graphics_stop(&shared, stopped_key, name, &stop_receipts).unwrap();
        let files = ReceiptFiles { location: Location::Shared(shared), compute_namespace: 0,
            found: Default::default(), stops: Default::default() };
        let Location::Shared(shared) = &files.location else { unreachable!() };
        for (id, spec) in written {
            assert!(files.read(ready_key, id.program, id.stage, id.module, &spec).is_ok());
            assert!(files.read(stopped_key, id.program, id.stage, id.module, &spec).is_err());
            assert!(files.read_graphics_stop(stopped_key, id.stage, id.program, Some(name)).is_ok());
            assert_eq!(files.read_graphics_stop(ready_key, id.stage, id.program, Some(name)).err(), Some(stored::ABSENT));
            assert_eq!(files.read_graphics_stop(stopped_key, id.stage, id.program, Some("unrelated_stop")).err(), Some(stored::DIFFERENT));
            std::fs::remove_file(folder.lowering_receipt_path(id).unwrap()).unwrap();
            std::fs::remove_file(StopKey::Graphics(stopped_key, id.stage).shared_path(shared).unwrap()).unwrap();
        }
    }

    #[test]
    fn translation_seal_flat_graphics_build_writes_only_stages_that_lowered() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let folder = Folder { dir: root("flat-graphics"), identity: "fixture device".into() };
        let mut program = super::super::tests::sample();
        program.vs.code = vec![0xf800_08cf, 0x0302_0100, 0xbf81_0000];
        program.vs.code_hash = content_hash(&program.vs.code);
        let spec = common_spec_of(&DeviceFacts::default(), Stage::Vertex);
        let invalid = |spec: rdna::translate::Spec| rdna::translate::Spec { bindless: true, batched: true, ..spec };
        let files = flat(folder);
        let Location::Saved(folder) = &files.location else { unreachable!() };
        let mut paths = Vec::new();
        let mut selected = FlatStops::default();
        let mut last = 0;
        for failing in [Stage::Vertex, Stage::Fragment] {
            let mut program = program.clone();
            let ps_code = vec![0xbf81_0000];
            let ps_hash = content_hash(&ps_code);
            let fs = common_spec_of(&DeviceFacts::default(), Stage::Fragment);
            program.ps = Some(StageRecord { code: ps_code, code_hash: ps_hash,
                spec: if failing == Stage::Fragment { invalid(fs).to_words() } else { fs.to_words() },
                ..program.vs.clone()
            });
            program.vs.spec = if failing == Stage::Vertex { invalid(spec.clone()).to_words() } else { spec.to_words() };
            let id = program.id();
            let vs_hash = program.vs.code_hash;
            let row = super::super::PairRow { id, vs: program.vs.id(), ps: program.ps.as_ref().map(StageRecord::id),
                draws: 1, store_ids: program.store_ids.clone() };
            let result = super::super::tool::compile_with(folder, &[(row, program)], false, None, &mut |_| {}, &mut |_| {},
                &mut |_, _, _| panic!("a stopped translation reaches no driver"), &mut |_, _| unreachable!(), &Program::id);
            assert!(result.unwrap_err().contains("layout_fixed_unsupported:batched"));
            for (stage, hash) in [(Stage::Vertex, vs_hash), (Stage::Fragment, ps_hash)] {
                let key = StopKey::Graphics(id, stage);
                let path = key.flat_path(folder).unwrap();
                if stage == Stage::Fragment && failing == Stage::Vertex {
                    assert_eq!(receipt_bytes(&path).err(), Some(stored::ABSENT));
                } else {
                    assert!(files.read_graphics_stop(id, stage, hash, None).is_ok());
                    paths.push(path);
                }
            }
            let index = folder.index_path(id).unwrap();
            assert!(!index.exists());
            let key = GraphicsKey { vertex: vs_hash, pixel: Some(ps_hash), instance_slot: None, key: None, rt: None };
            let name = "recipe_unavailable";
            let selector = (vs_hash, Some(ps_hash), None);
            // Both canonical records share one native code/form lookup. The
            // flat loader's latest refusal decides which ID that lookup took.
            assert_ne!(id, last);
            selected.record(selector, name, Some(id));
            let actual = selected.selected(&key, name).unwrap();
            assert_eq!(actual, id);
            assert!(files.read_graphics_stop(actual, Stage::Vertex, vs_hash, None).is_ok());
            if last != 0 {
                assert!(files.read_graphics_stop(actual, Stage::Fragment, ps_hash, None).is_ok());
                assert_eq!(files.read_graphics_stop(last, Stage::Fragment, ps_hash, None).err(), Some(stored::ABSENT));
            }
            assert_eq!(selected.selected(&GraphicsKey { instance_slot: Some(0), ..key }, name), Err(stored::ABSENT));
            assert_eq!(selected.selected(&key, "different_stop"), Err(stored::ABSENT));
            if last != 0 {
                selected.record(selector, name, None);
                assert_eq!(selected.selected(&key, name), Err(stored::ABSENT));
            }
            last = id;
            if failing == Stage::Fragment {
                let other_driver = flat(Folder { dir: folder.dir.clone(), identity: "other translator or device".into() });
                assert_eq!(other_driver.read_graphics_stop(id, Stage::Vertex, vs_hash, None).err(), Some(stored::ABSENT));
            }
        }
        for path in paths { std::fs::remove_file(path).unwrap(); }
    }
}
