//! Receipt files are siblings of the objects they attest. Shared builds write
//! them in the unpublished entry directory before renaming the whole entry.

use super::{Manifest, Program, StageRecord, atomic_write, checksum, child, read_limited, shared::SharedRoot, tool::Folder, vulkan::Identity};
use super::compute::{ComputeCapture, ComputeRegs, receipt_selector};
use crate::gpu::native_frame::compute::ComputeId;
use crate::gpu::native_frame::issue::seam::GraphicsKey;
use crate::gpu::native_frame::issue::allwhy::what_if::translation_seal::{Adopted, stored};
use rdna::translate::{ResSpec, Stage};
use std::{collections::{BTreeMap, HashMap}, io::ErrorKind, path::{Path, PathBuf}, sync::{Arc, OnceLock}};

type FlatGraphicsIds = BTreeMap<(u64, Option<u64>, Option<u16>), Option<u64>>;

enum Location {
    Shared(SharedRoot),
    Saved {
        folder: Folder,
        graphics: OnceLock<Result<FlatGraphicsIds, &'static str>>,
    },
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
            Location::Saved { folder: Folder::new(root, &identity)?, graphics: OnceLock::new() }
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
                Location::Saved { folder, .. } => folder,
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
                Location::Saved { folder, .. } => key.flat_path(folder),
            }.map_err(|_| stored::INVALID)?;
            let bytes = receipt_bytes(&path)?;
            stored::decode_stop(&bytes, key.id(), program, key.stage(), name).map(Arc::new)
        }).clone()
    }

    pub(in crate::gpu) fn read_compute_stop(
        &self, id: &ComputeId, selector: u64, name: Option<&'static str>,
    ) -> Result<Arc<Adopted>, &'static str> {
        let code = id.cs.get();
        self.read_stop(StopKey::Compute(code, id.spec.wave64, self.compute_namespace, selector), code, name)
    }

    pub(in crate::gpu) fn flat_graphics_id(&self, key: &GraphicsKey) -> Result<u64, &'static str> {
        let Location::Saved { folder, graphics } = &self.location else { return Err(stored::ABSENT) };
        let ids = graphics.get_or_init(|| {
            let (_, input) = super::startup::paths().ok_or(stored::ABSENT)?;
            flat_graphics_ids(input).map_err(|_| stored::INVALID)
        }).as_ref().map_err(|&reason| reason)?;
        let form = key.instance_slot.map(super::fromsave::instance_sgpr);
        let id = ids.get(&(key.vertex, key.pixel, form)).copied().flatten().ok_or(stored::ABSENT)?;
        // A published module index owns the selected artifact. Any older
        // translation stop for that input cannot attest its load failure.
        let index = folder.index_path(id).map_err(|_| stored::INVALID)?;
        match index.try_exists() {
            Ok(false) => Ok(id),
            Ok(true) => Err(stored::ABSENT),
            Err(_) => Err(stored::INVALID),
        }
    }

    pub(in crate::gpu) fn read_graphics_stop(
        &self, key: u64, stage: Stage, program: u64, name: Option<&'static str>,
    ) -> Result<Arc<Adopted>, &'static str> {
        self.read_stop(StopKey::Graphics(key, stage), program, name)
    }

}

fn flat_graphics_ids(input: &Path) -> Result<FlatGraphicsIds, String> {
    let initial = if child(input, "manifest.txt")?.exists() { Manifest::read(input)? } else { Manifest::default() };
    let misses = Manifest::read_misses(input)?;
    let mut ids = FlatGraphicsIds::new();
    for row in initial.pairs.values().chain(misses.pairs.values()).flatten() {
        let Ok(program) = super::tool::read_program(input, row) else { continue };
        let form = program.vs.key_spec()?.base_instance_sgpr;
        let key = (program.vs.code_hash, program.ps.as_ref().map(|ps| ps.code_hash), form);
        let id = Some(program.id());
        let found = ids.entry(key).or_insert(id);
        if *found != id { *found = None; }
    }
    Ok(ids)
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
            location: Location::Saved { folder, graphics: OnceLock::new() },
            compute_namespace: 0, found: Default::default(), stops: Default::default(),
        }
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
        assert!(files.read_compute_stop(&compute_id(&stopped), selector(&stopped), None).is_ok());
        assert_eq!(files.read_compute_stop(&compute_id(&clean), selector(&clean), None).err(), Some(stored::ABSENT));
        assert_eq!(files.read(module.id, module.program, module.stage, module.module, "another spec").err(), Some(stored::ABSENT));
        assert!(files.read(module.id, module.program, module.stage, module.module, &strict.program.cs.spec).is_ok());
        let Location::Saved { folder, .. } = files.location else { unreachable!() };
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
    fn translation_seal_flat_graphics_build_writes_only_stages_that_lowered() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let folder = Folder { dir: root("flat-graphics"), identity: "fixture device".into() };
        let mut program = super::super::tests::sample();
        program.vs.code = vec![0xf800_08cf, 0x0302_0100, 0xbf81_0000];
        program.vs.code_hash = content_hash(&program.vs.code);
        let spec = common_spec_of(&DeviceFacts::default(), Stage::Vertex);
        let invalid = |spec: rdna::translate::Spec| rdna::translate::Spec { bindless: true, batched: true, ..spec };
        let files = flat(folder);
        let Location::Saved { folder, graphics } = &files.location else { unreachable!() };
        let mut paths = Vec::new();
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
            if failing == Stage::Fragment {
                let key = GraphicsKey { vertex: vs_hash, pixel: Some(ps_hash), instance_slot: None, key: None, rt: None };
                assert!(graphics.set(Ok([((vs_hash, Some(ps_hash), None), Some(id))].into())).is_ok());
                assert_eq!(files.flat_graphics_id(&key), Ok(id));
                let other_driver = flat(Folder { dir: folder.dir.clone(), identity: "other translator or device".into() });
                assert_eq!(other_driver.read_graphics_stop(id, Stage::Vertex, vs_hash, None).err(), Some(stored::ABSENT));
                std::fs::write(&index, b"published").unwrap();
                assert_eq!(files.flat_graphics_id(&key), Err(stored::ABSENT));
                paths.push(index);
            }
        }
        for path in paths { std::fs::remove_file(path).unwrap(); }
    }
}
