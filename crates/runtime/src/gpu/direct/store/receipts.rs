//! Receipt files are siblings of the objects they attest. Shared builds write
//! them in the unpublished entry directory before renaming the whole entry.

use super::{StageRecord, atomic_write, checksum, child, read_limited, shared::SharedRoot, tool::Folder, vulkan::Identity};
use crate::gpu::native_frame::compute::ComputeId;
use crate::gpu::native_frame::issue::allwhy::what_if::translation_seal::{Adopted, stored};
use rdna::translate::Stage;
use std::{borrow::Cow, collections::{BTreeMap, HashMap}, io::ErrorKind, path::{Path, PathBuf}, sync::Arc};

enum Location {
    Shared(SharedRoot),
    Saved(Folder),
}

pub(in crate::gpu) struct ReceiptFiles {
    location: Location,
    compute_namespace: u64,
    stops: parking_lot::Mutex<HashMap<(StopKey, u64, &'static str), Result<Arc<Adopted>, &'static str>>>,
    found: parking_lot::Mutex<HashMap<(u64, u64, Stage, u64), Result<Arc<Adopted>, &'static str>>>,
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

    pub(in crate::gpu) fn read<'a>(
        &self, id: u64, program: u64, stage: Stage, module: u64, spec: impl FnOnce() -> Cow<'a, str>,
    ) -> Result<Arc<Adopted>, &'static str> {
        self.found.lock().entry((id, program, stage, module)).or_insert_with(|| {
            // A selected entry is immutable for this replay. Hash its
            // canonical specialization only on the first use of that entry.
            let id = stored::Identity::new(id, program, stage, &spec(), module);
            let path = match &self.location {
                Location::Shared(root) => root.entry_folder(id.id)
                    .and_then(|folder| folder.lowering_receipt_path(id.id, id.stage)),
                Location::Saved(folder) => folder.lowering_receipt_path(id.id, id.stage),
            }.map_err(|_| stored::INVALID)?;
            read_receipt(&path, id).map(Arc::new)
        }).clone()
    }
    fn read_stop(&self, key: StopKey, program: u64, name: &'static str) -> Result<Arc<Adopted>, &'static str> {
        self.stops.lock().entry((key, program, name)).or_insert_with(|| {
            let Location::Shared(root) = &self.location else { return Err(stored::ABSENT) };
            let path = key.path(root).map_err(|_| stored::INVALID)?;
            let bytes = receipt_bytes(&path)?;
            stored::decode_stop(&bytes, key.id(), program, key.stage(), name).map(Arc::new)
        }).clone()
    }

    pub(in crate::gpu) fn read_compute_stop(&self, id: &ComputeId, name: &'static str) -> Result<Arc<Adopted>, &'static str> {
        self.read_stop(StopKey::Compute(id.cs.get(), id.spec.wave64, self.compute_namespace), id.cs.get(), name)
    }

    pub(in crate::gpu) fn read_graphics_stop(
        &self, key: u64, stage: Stage, program: u64, name: &'static str,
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
    Compute(u64, bool, u64),
}

impl StopKey {
    fn id(self) -> u64 {
        match self {
            Self::Graphics(id, _) => id,
            Self::Compute(program, wave64, namespace) => {
                let mut identity = [0; 17];
                identity[..8].copy_from_slice(&program.to_le_bytes());
                identity[8..16].copy_from_slice(&namespace.to_le_bytes());
                identity[16] = u8::from(wave64);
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

    fn path(self, root: &SharedRoot) -> Result<PathBuf, String> {
        let file = match self {
            Self::Graphics(key, stage) => format!("g-{key:016x}-{}.lowering", stage_name(stage)),
            Self::Compute(code, wave64, namespace) => format!("c-{namespace:016x}-{code:016x}-{}.lowering", u8::from(wave64)),
        };
        root.refusal_receipt_path(&file)
    }

    fn write(self, root: &SharedRoot, bytes: &[u8]) -> Result<(), String> {
        root.publish_refusal_receipt(&self.path(root)?, bytes)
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

/// The compute lookup names refusals by code and wave only. A single such
/// name cannot identify distinct specializations that stopped under it.
pub(super) struct ComputeStops {
    namespace: u64,
    candidates: BTreeMap<(u64, bool), Option<Vec<u8>>>,
}

impl ComputeStops {
    pub(super) fn new(name: &str) -> Self {
        Self { namespace: checksum(name.as_bytes()), candidates: BTreeMap::new() }
    }

    pub(super) fn note(&mut self, code: u64, wave64: bool, name: &str, receipt: Option<&Adopted>) -> Result<(), String> {
        let key = StopKey::Compute(code, wave64, self.namespace);
        let bytes = receipt.map(|r| stored::encode_stop(key.id(), name, r)).transpose()?;
        match self.candidates.entry((code, wave64)) {
            std::collections::btree_map::Entry::Vacant(slot) => { slot.insert(bytes); }
            std::collections::btree_map::Entry::Occupied(mut slot) if slot.get() != &bytes => {
                slot.insert(None);
            }
            _ => {}
        }
        Ok(())
    }

    pub(super) fn publish(self, root: &SharedRoot, list: &super::shared::KeyList) -> Result<(), String> {
        for ((code, wave64), bytes) in self.candidates {
            if list.refused.contains_key(&(code, wave64)) && let Some(bytes) = bytes {
                StopKey::Compute(code, wave64, self.namespace).write(root, &bytes)?;
            }
        }
        Ok(())
    }
}

impl Folder {
    fn lowering_receipt_path(&self, id: u64, stage: Stage) -> Result<PathBuf, String> {
        let driver = checksum(self.identity.as_bytes());
        let stage = stage_name(stage);
        child(&self.dir, format!("{id:016x}-{stage}-{driver:016x}.lowering"))
    }

    pub(super) fn write_lowering_receipt(
        &self, id: u64, stage: Stage, record: &StageRecord, hash: u64, receipt: &Adopted,
    ) -> Result<(), String> {
        let identity = stored::Identity::new(id, record.code_hash, stage, &record.spec, hash);
        let bytes = stored::encode(identity, receipt)?;
        atomic_write(&self.lowering_receipt_path(id, stage)?, &bytes).map_err(|error| error.to_string())
    }
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::native_frame::{compute::content_hash, stagedecode::{DeviceFacts, common_spec_of}};

    #[test]
    fn translation_seal_store_write_and_read_keeps_the_original_branches() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        // The lane passes a fresh m1-store child. Other unit runners can use a
        // standalone receipt-file fixture in their own temporary directory.
        let root = std::env::var_os("DS_LOWERING_RECEIPT_FIXTURE").map(PathBuf::from)
            .unwrap_or_else(|| std::env::temp_dir().join(format!("ds-lowering-receipt-{}", std::process::id())));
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
        let path = folder.lowering_receipt_path(id.id, stage).unwrap();
        assert_eq!(read_receipt(&path, id).err(), Some(stored::ABSENT));
        folder.write_lowering_receipt(id.id, stage, &record, module, &captured.unwrap()).unwrap();
        let bytes = std::fs::read(&path).unwrap();
        let read = read_receipt(&path, id);
        std::fs::remove_file(&path).unwrap();
        assert!(read.is_ok());
        assert!(bytes.len() > 80);
        assert_eq!(read_receipt(&path, id).err(), Some(stored::ABSENT));
    }
    #[test]
    fn fixtrem5_shared_named_compute_stop_uses_an_unambiguous_original_receipt() {
        use std::num::NonZeroU64;
        use crate::gpu::native_frame::compute::ComputeSpec;

        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let root = std::env::var_os("DS_LOWERING_RECEIPT_FIXTURE").map(PathBuf::from)
            .unwrap_or_else(|| std::env::temp_dir().join(format!("ds-lowering-receipt-{}", std::process::id())))
            .with_extension("refusal");
        std::fs::create_dir(&root).unwrap();
        let identity = Identity { uuid: [0; 16], binary_version: 0, pipeline_cache_uuid: [0; 16], modes: 0 };
        let shared = SharedRoot::open(&root, &identity, true).unwrap();
        let name = "fixture";
        let words = [0xbf81_0000];
        let code = content_hash(&words);
        let spec = rdna::translate::Spec { bindless: true, batched: true,
            ..common_spec_of(&DeviceFacts::default(), Stage::Compute) };
        let mut captured = None;
        let error = stored::translate(&words, code, spec, &mut captured).err().unwrap();
        assert!(error.contains("layout_fixed_unsupported:batched"));
        let captured = captured.unwrap();

        let id = ComputeId { cs: NonZeroU64::new(code).unwrap(), spec: ComputeSpec { wave64: false } };
        let mut list = super::super::shared::KeyList::default();
        list.refuse(code, false, "translator_refused");
        let mut stops = ComputeStops::new(name);
        let namespace = stops.namespace;
        stops.note(code, false, "translator_refused", Some(&captured)).unwrap();
        stops.note(code, false, "translator_refused", None).unwrap();
        stops.publish(&shared, &list).unwrap();
        let path = StopKey::Compute(code, false, namespace).path(&shared).unwrap();
        assert!(!path.exists(), "a name shared with an unproved specialization carries no receipt");

        let mut stops = ComputeStops::new(name);
        stops.note(code, false, "translator_refused", Some(&captured)).unwrap();
        stops.publish(&shared, &list).unwrap();
        assert_eq!(shared.counts(), (0, 0), "a receipt adds no entry or refusal names");
        let files = ReceiptFiles {
            location: Location::Shared(shared), compute_namespace: namespace,
            found: Default::default(), stops: Default::default(),
        };
        let stopped = files.read_compute_stop(&id, "translator_refused");
        let different = files.read_compute_stop(&id, "different_stop");
        std::fs::remove_file(&path).unwrap();
        assert!(stopped.is_ok());
        assert_eq!(different.err(), Some(stored::DIFFERENT));
    }

}
