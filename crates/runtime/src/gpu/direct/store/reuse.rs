//! Build-time reuse of the driver's binary (owner RPERF-G327): one driver step the per-save tool (`sharedtool`) and the
//! whole-game tool (`wholetool`) both take, for graphics stages (`tool::compile_sink`) and compute programs (`computevk::make_binary`).
//!
//! What is reused is the driver binary payload only (the bytes `vkGetShaderBinaryDataEXT` gave). Translation, layouts, recipes,
//! records, SPIR-V, binary headers and every file write run fresh in every build: a whole entry copied under a key of the
//! translator's inputs would rest on a hand-kept path list (`STORE-KEY-CHECK` items 5 and 6) and a path the list missed is a stale
//! entry served silently, so no whole entry is ever reused.
//!
//! The key is the whole input of `vkCreateShadersEXT`, compared byte for byte, never by hash alone. Each build writes, for each stage,
//! a `.dri` file (magic `DSA7D001`, then the fields below, sealed): the device's key (`Identity::key_text`: the card id, the cache ids and the modes' digest), the
//! device as created (`Ctx::device_digest`: extensions, features, application info), and the create info of the stage (stage,
//! next stage, flags, code type, entry point name, required subgroup size, every set layout's create info in full, the push
//! constant ranges, the specialization info, which is none). Compute programs also write their SPIR-V as `.spv` (graphics entries
//! have one). A hit needs the old `.dri` bytes equal to the fresh ones and the old `.spv` bytes equal to the fresh SPIR-V, and
//! the old `.bin` to read (magic, seal, size): any other state, and every entry made before this file existed, compiles as before.
//! An FNV of the `.dri` is the lookup's index only; equality is always the byte compare.
//!
//! Vulkan spec, "Binary Shader Compatibility": a binary `vkGetShaderBinaryDataEXT` returned can be given to a later
//! `vkCreateShadersEXT` for an equal `shaderBinaryUUID` and the same or a later `shaderBinaryVersion`, and is functionally
//! equivalent. "Binary Shader Code": the data is invariant for one `VkShaderEXT`; no byte identity between two compiles is promised,
//! so the proof of this step measures it (the store built with reuse equals a fully built one, file by file) and every reused
//! binary is created once from the binary alone before it is published (the load proof a compiled compute program has).
//!
//! Per-frame cost: none (the loaders and the replay ignore `.dri` and the compute `.spv`). Per stage of a build: one `.dri`
//! (a few KB, written), one index lookup, and on a hit two file reads (SPIR-V and binary) instead of the driver's compile.

use super::{checksum, put_bytes, put_u32, read_limited, seal, MAX_BINARY_BYTES};
use super::vulkan::Identity;
use crate::gpu::vk as runtime_vk;
use ash::vk;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

const MAGIC: &[u8; 8] = b"DSA7D001";

/// One set layout's create info: its flags, then each binding as (binding, descriptor type, count, stage flags, binding flags).
/// The binding flags are `Some` when the layout's create info chains `VkDescriptorSetLayoutBindingFlagsCreateInfo`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct SetShape {
    pub flags: u32,
    pub bindings: Vec<(u32, i32, u32, u32, Option<u32>)>,
}

impl SetShape {
    /// The bindless table's set layout (`native_frame::bindless::layout_shape`).
    pub(super) fn table() -> Self {
        let (flags, bindings) = crate::gpu::native_frame::bindless::layout_shape();
        Self { flags, bindings: bindings.into_iter().map(|(b, ty, n, stages, bf)| (b, ty, n, stages, Some(bf))).collect() }
    }
}

/// What one `vkCreateShadersEXT` call is given for a stage, except the code and the driver and device (read here): the stage, the next
/// stage, whether every subgroup is launched full (`REQUIRE_FULL_SUBGROUPS`), the required subgroup size, the set layouts and the push
/// constant ranges.
pub(super) struct StageInput<'a> {
    pub stage: u32,
    pub next_stage: u32,
    pub full: bool,
    pub subgroup: Option<u32>,
    pub sets: &'a [SetShape],
    pub push: &'a [vk::PushConstantRange],
}

/// The driver and device part of every key, made once per process: `None` when the device cannot be stated (no digest, or the
/// driver's card and binary ids read zero), so no key proves anything and nothing is written or reused.
fn prefix(c: &runtime_vk::Ctx) -> Option<&'static [u8]> {
    static PREFIX: OnceLock<Option<Vec<u8>>> = OnceLock::new();
    PREFIX.get_or_init(|| {
        let digest = c.device_digest.as_deref()?;
        let id = Identity::query(c);
        let key = id.key_text()?;
        let mut out = Vec::new();
        // (The key text holds the card id, the cache ids and the modes' digest: what the device offers, never its vendor, id or driver.)
        put_bytes(&mut out, key.as_bytes());
        put_bytes(&mut out, digest);
        Some(out)
    }).as_deref()
}

/// The `.dri` bytes of a stage: the canonical form of everything the driver is given. None when the device cannot be stated.
pub(super) fn dri(c: &runtime_vk::Ctx, input: &StageInput<'_>) -> Option<Vec<u8>> {
    Some(encode(prefix(c)?, input))
}

/// `dri` over a given driver and device part (the part of the key every stage of a build shares).
fn encode(prefix: &[u8], input: &StageInput<'_>) -> Vec<u8> {
    let mut out = MAGIC.to_vec();
    out.extend_from_slice(prefix);
    put_u32(&mut out, input.stage);
    put_u32(&mut out, input.next_stage);
    // VkShaderCreateInfoEXT::flags (REQUIRE_FULL_SUBGROUPS, and DISPATCH_BASE on a compute stage: `shaders::create_flags`), codeType, pName.
    put_u32(&mut out, super::super::shaders::create_flags(vk::ShaderStageFlags::from_raw(input.stage), input.full).as_raw());
    put_u32(&mut out, vk::ShaderCodeTypeEXT::SPIRV.as_raw() as u32);
    put_bytes(&mut out, b"main");
    // VkPipelineShaderStageRequiredSubgroupSizeCreateInfo, chained when a size is required.
    match input.subgroup {
        Some(size) => {
            out.push(1);
            put_u32(&mut out, size);
        }
        None => out.push(0),
    }
    put_u32(&mut out, input.sets.len() as u32);
    for set in input.sets {
        put_u32(&mut out, set.flags);
        put_u32(&mut out, set.bindings.len() as u32);
        for &(binding, ty, count, stages, binding_flags) in &set.bindings {
            put_u32(&mut out, binding);
            put_u32(&mut out, ty as u32);
            put_u32(&mut out, count);
            put_u32(&mut out, stages);
            match binding_flags {
                Some(f) => {
                    out.push(1);
                    put_u32(&mut out, f);
                }
                None => out.push(0),
            }
        }
    }
    put_u32(&mut out, input.push.len() as u32);
    for r in input.push {
        put_u32(&mut out, r.stage_flags.as_raw());
        put_u32(&mut out, r.offset);
        put_u32(&mut out, r.size);
    }
    // VkSpecializationInfo: this port gives none.
    put_u32(&mut out, 0);
    seal(&mut out);
    out
}

/// An old store's `.dri` files, found once: the driver folder's every translator folder's `entries/<K>/<K>-<stage>-<driver>.dri`.
pub(super) struct Source {
    index: HashMap<u64, Vec<PathBuf>>,
    /// The old store was built by the whole-game tool (`saves/whole.keys`).
    pub whole: bool,
    pub stages: usize,
}

static SOURCE: OnceLock<Source> = OnceLock::new();
static FLAG: OnceLock<PathBuf> = OnceLock::new();

/// The `--reuse-from <root>` argument (main): kept until a verb that can use it installs it.
pub(crate) fn set_flag(root: PathBuf) -> Result<(), String> {
    FLAG.set(root).map_err(|_| "--reuse-from was given twice".to_string())
}

/// A verb that does not build into a shared root refuses `--reuse-from` by name.
pub(super) fn refuse_flag() -> Result<(), String> {
    if FLAG.get().is_some() { Err("reuse_flag_refused: --reuse-from is for the shared and whole builds only".into()) } else { Ok(()) }
}

/// The installed source, if the build was started with `--reuse-from`.
pub(super) fn source() -> Option<&'static Source> {
    SOURCE.get()
}

/// Opens the `--reuse-from` store for a build into `target` (None: no flag, nothing to do). Refused by name: a root that is not a
/// folder directly under `m1-store`, is the target, or is the old pipeline cache (`pipelines`); a root built by the other tool
/// (the whole-game tool and the per-save tool are not mixed: one signature of the driver's output differs between them, not
/// yet explained); a device that cannot state its creation (no key).
pub(super) fn install(c: &runtime_vk::Ctx, identity: &Identity, target: &Path, target_is_whole: bool) -> Result<(), String> {
    let Some(from) = FLAG.get() else { return Ok(()) };
    let root = super::resolved(from)?;
    let parts = super::path_parts(&root);
    let [.., store, name] = parts.as_slice() else { return Err("reuse_root_refused: not a folder under m1-store".into()) };
    if store != "m1-store" || name.is_empty() || parts.iter().any(|p| p == "pipelines") || !root.is_dir() {
        return Err("reuse_root_refused: not a folder directly under m1-store".into());
    }
    if super::path_parts(&root) == super::path_parts(&super::resolved(target)?) {
        return Err("reuse_root_refused: the target itself".into());
    }
    if prefix(c).is_none() {
        return Err("reuse_key_unavailable: the device creation or the driver ids cannot be stated".into());
    }
    let whole = root.join("saves").join("whole.keys").is_file();
    if whole != target_is_whole {
        return Err("reuse_cross_tool_off: a store of the whole-game tool and one of the per-save tool are not reused into each other".into());
    }
    let begun = std::time::Instant::now();
    let source = Source::open(&root, identity, whole)?;
    println!("A7 REUSE_SOURCE from={} dri_files={} whole={} seconds={:.2}", name, source.stages, u8::from(whole), begun.elapsed().as_secs_f64());
    SOURCE.set(source).map_err(|_| "reuse source installed twice".to_string())
}

impl Source {
    fn open(root: &Path, identity: &Identity, whole: bool) -> Result<Self, String> {
        let driver = root.join(identity.folder_name());
        let mut entries = Vec::new();
        if let Ok(translators) = std::fs::read_dir(&driver) {
            for t in translators.flatten() {
                let Ok(dirs) = std::fs::read_dir(t.path().join("entries")) else { continue };
                entries.extend(dirs.flatten().map(|e| e.path()));
            }
        }
        // The files are small: read each, in threads, for its FNV.
        let found = super::wholetool::parallel(&entries, super::wholetool::threads(), |dir| {
            let mut out = Vec::new();
            for f in std::fs::read_dir(dir).into_iter().flatten().flatten() {
                let path = f.path();
                if path.extension().is_some_and(|x| x == "dri") {
                    if let Ok(bytes) = read_limited(&path, 1 << 20) {
                        out.push((checksum(&bytes), path));
                    }
                }
            }
            out
        });
        let mut index: HashMap<u64, Vec<PathBuf>> = HashMap::new();
        let mut stages = 0;
        for (hash, path) in found.into_iter().flatten() {
            index.entry(hash).or_default().push(path);
            stages += 1;
        }
        Ok(Self { index, whole, stages })
    }

    /// The old store's driver payload for a stage whose `.dri` and SPIR-V bytes are given, or None. Each candidate's `.dri` and
    /// `.spv` are compared byte for byte; the payload is read from its `.bin` (the envelope's magic, seal and size checked).
    pub(super) fn payload(&self, dri: &[u8], spirv: &[u8]) -> Option<Vec<u8>> {
        let candidates = self.index.get(&checksum(dri))?;
        for path in candidates {
            let Ok(old) = read_limited(path, 1 << 20) else { continue };
            if old != dri {
                continue;
            }
            let Ok(old_spirv) = read_limited(&path.with_extension("spv"), MAX_BINARY_BYTES) else { continue };
            if old_spirv != spirv {
                continue;
            }
            if let Ok(payload) = super::read_payload(&path.with_extension("bin")) {
                return Some(payload);
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("dsa7-reuse-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn input_bytes(sets: &[SetShape], push: &[vk::PushConstantRange], subgroup: Option<u32>, full: bool) -> Vec<u8> {
        encode(b"driver-a", &StageInput { stage: 1, next_stage: 0, full, subgroup, sets, push })
    }

    /// An old entry: `<K>-vs-<driver>.dri`, `.spv` and a `.bin` in this build's envelope.
    fn old_entry(root: &Path, dri: &[u8], spirv: &[u8], payload: &[u8]) {
        let dir = root.join("0123").join("DSA7B005-aaaa").join("entries").join("00000000000000aa");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("00000000000000aa-vs-1.dri"), dri).unwrap();
        std::fs::write(dir.join("00000000000000aa-vs-1.spv"), spirv).unwrap();
        let header = super::super::BinaryHeader { stage: 1, next_stage: 0, spirv_hash: 7, bindings_hash: 8, subgroup_size: 0, ps_facts: Default::default() };
        use super::super::{kinds, recipe::{RecipeOp, RecipeRow}};
        let rows = [
            RecipeRow { op: RecipeOp::Stage, flags: 1, a: 0, b: 0, c: 38 },
            RecipeRow { op: RecipeOp::Sgpr, flags: 0, a: 0, b: u32::MAX, c: 32 },
            RecipeRow { op: RecipeOp::Stores, flags: 0, a: 0, b: 1, c: kinds::VERSION },
        ];
        super::super::write_binary(&dir.join("00000000000000aa-vs-1.bin"), "identity", header, 0xaa, &rows, payload).unwrap();
    }

    fn source_of(root: &Path) -> Source {
        let found = {
            let mut index: HashMap<u64, Vec<PathBuf>> = HashMap::new();
            let dir = root.join("0123").join("DSA7B005-aaaa").join("entries").join("00000000000000aa");
            for f in std::fs::read_dir(dir).unwrap().flatten() {
                if f.path().extension().is_some_and(|x| x == "dri") {
                    index.entry(checksum(&std::fs::read(f.path()).unwrap())).or_default().push(f.path());
                }
            }
            index
        };
        let _ = root;
        Source { index: found, whole: false, stages: 1 }
    }

    #[test]
    fn a_hit_returns_the_payload_and_each_changed_input_misses() {
        let root = temp("hit");
        let set = SetShape { flags: 2, bindings: vec![(0, 7, 1, 1, None)] };
        let push = [vk::PushConstantRange { stage_flags: vk::ShaderStageFlags::VERTEX, offset: 0, size: 40 }];
        let dri = input_bytes(std::slice::from_ref(&set), &push, Some(32), false);
        let spirv = vec![3u8; 64];
        old_entry(&root, &dri, &spirv, &[9, 9, 9, 9]);
        let source = source_of(&root);
        assert_eq!(source.payload(&dri, &spirv).as_deref(), Some(&[9u8, 9, 9, 9][..]));
        // One byte of the SPIR-V.
        let mut other = spirv.clone();
        other[10] ^= 1;
        assert!(source.payload(&dri, &other).is_none());
        // Each field of the stage's create info.
        let mut set2 = set.clone();
        set2.bindings[0].2 = 2;
        assert!(source.payload(&input_bytes(std::slice::from_ref(&set2), &push, Some(32), false), &spirv).is_none());
        assert!(source.payload(&input_bytes(std::slice::from_ref(&set), &push, None, false), &spirv).is_none());
        assert!(source.payload(&input_bytes(std::slice::from_ref(&set), &push, Some(32), true), &spirv).is_none());
        assert!(source.payload(&input_bytes(std::slice::from_ref(&set), &[], Some(32), false), &spirv).is_none());
        // Another driver or device part of the key, and the next stage.
        let other_driver = encode(b"driver-b", &StageInput { stage: 1, next_stage: 0, full: false, subgroup: Some(32), sets: std::slice::from_ref(&set), push: &push });
        assert!(source.payload(&other_driver, &spirv).is_none());
        let next = encode(b"driver-a", &StageInput { stage: 1, next_stage: 16, full: false, subgroup: Some(32), sets: std::slice::from_ref(&set), push: &push });
        assert!(source.payload(&next, &spirv).is_none());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_damaged_old_binary_and_an_old_dri_that_differs_miss() {
        let root = temp("damage");
        let dri = input_bytes(&[], &[], None, false);
        let spirv = vec![5u8; 32];
        old_entry(&root, &dri, &spirv, &[1, 2, 3]);
        let source = source_of(&root);
        assert!(source.payload(&dri, &spirv).is_some());
        // One byte of the old binary's body: the seal fails.
        let bin = root.join("0123").join("DSA7B005-aaaa").join("entries").join("00000000000000aa").join("00000000000000aa-vs-1.bin");
        let mut bytes = std::fs::read(&bin).unwrap();
        let mid = bytes.len() / 2;
        bytes[mid] ^= 0x40;
        std::fs::write(&bin, &bytes).unwrap();
        assert!(source.payload(&dri, &spirv).is_none());
        // An old `.dri` whose bytes differ from the one the index was made from (changed since).
        std::fs::write(bin.with_extension("dri"), b"other").unwrap();
        assert!(source.payload(&dri, &spirv).is_none());
        let _ = std::fs::remove_dir_all(&root);
    }

    /// An entry of a store: `<driver>/<translator>/entries/<K>/` with the stage's `.dri`, `.spv`, `.bin` and the program record file
    /// `record.a7p` holding `record` (made-up bytes: this reader never opens it).
    fn store_entry(root: &Path, driver: &str, translator: &str, key: &str, dri: &[u8], spirv: &[u8], payload: &[u8], record: &[u8]) {
        let dir = root.join(driver).join(translator).join("entries").join(key);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join(format!("{key}-vs-1.dri")), dri).unwrap();
        std::fs::write(dir.join(format!("{key}-vs-1.spv")), spirv).unwrap();
        std::fs::write(dir.join("record.a7p"), record).unwrap();
        let header = super::super::BinaryHeader { stage: 1, next_stage: 0, spirv_hash: 7, bindings_hash: 8, subgroup_size: 0, ps_facts: Default::default() };
        use super::super::{kinds, recipe::{RecipeOp, RecipeRow}};
        let rows = [
            RecipeRow { op: RecipeOp::Stage, flags: 1, a: 0, b: 0, c: 38 },
            RecipeRow { op: RecipeOp::Sgpr, flags: 0, a: 0, b: u32::MAX, c: 32 },
            RecipeRow { op: RecipeOp::Stores, flags: 0, a: 0, b: 1, c: kinds::VERSION },
        ];
        super::super::write_binary(&dir.join(format!("{key}-vs-1.bin")), "identity", header, 0xaa, &rows, payload).unwrap();
    }

    /// `--reuse-from` of a store whose records hold the words of an earlier token (`s1`): the reuse key is the driver's whole input (the `.dri`
    /// bytes, the SPIR-V bytes), no spec words and no stage id, and no program record is ever opened, so an old-token store opens (never an
    /// error, even with a record that does not read), counts only its stage inputs, and gives a binary only for byte-equal input. Must change
    /// nothing for current data: an entry of the current token beside it hits as before.
    #[test]
    fn a_store_with_records_of_an_old_words_token_opens_and_is_reused_only_by_equal_driver_input() {
        let root = temp("oldtoken");
        let identity = Identity { device_uuid: [1; 16], uuid: [2; 16], binary_version: 3, pipeline_cache_uuid: [4; 16], modes: 5 };
        let driver = identity.folder_name();
        let set = SetShape { flags: 2, bindings: vec![(0, 7, 1, 1, None)] };
        let (dri_old, dri_new) = (input_bytes(std::slice::from_ref(&set), &[], Some(32), false), input_bytes(&[], &[], None, false));
        let (spv_old, spv_new) = (vec![3u8; 64], vec![4u8; 64]);
        let old_record = format!("{} v 12 0 0 0 0 0 0 0", "s1");
        let new_record = format!("{} v 12 0 0 0 0 0 0 0", rdna::translate::WORDS_TOKEN);
        // An old translator's entry (records written with the earlier token, one of them torn), and a current one.
        store_entry(&root, &driver, "DSA7B005-0000000000000001", "00000000000000a1", &dri_old, &spv_old, &[1, 1, 1], old_record.as_bytes());
        store_entry(&root, &driver, "DSA7B005-0000000000000002", "00000000000000a2", &dri_new, &spv_new, &[2, 2, 2], new_record.as_bytes());
        store_entry(&root, &driver, "DSA7B005-0000000000000001", "00000000000000a3", &input_bytes(&[], &[], Some(16), true), &[8u8; 8], &[3], &old_record.as_bytes()[..5]);
        let source = Source::open(&root, &identity, false).expect("a store of an old words token opens");
        assert_eq!((source.stages, source.whole), (3, false));
        // Each entry gives its binary for its own byte-equal input, whatever token its record has.
        assert_eq!(source.payload(&dri_old, &spv_old).as_deref(), Some(&[1u8, 1, 1][..]));
        assert_eq!(source.payload(&dri_new, &spv_new).as_deref(), Some(&[2u8, 2, 2][..]));
        // An input no old entry made (another SPIR-V, another create info) gets nothing from the old store: it compiles.
        assert!(source.payload(&dri_old, &spv_new).is_none());
        assert!(source.payload(&input_bytes(&[], &[], Some(64), false), &spv_old).is_none());
        // The records are never read: removing them changes nothing.
        for (translator, key) in [("DSA7B005-0000000000000001", "00000000000000a1"), ("DSA7B005-0000000000000002", "00000000000000a2")] {
            std::fs::remove_file(root.join(&driver).join(translator).join("entries").join(key).join("record.a7p")).unwrap();
        }
        let again = Source::open(&root, &identity, false).unwrap();
        assert_eq!(again.stages, 3);
        assert_eq!(again.payload(&dri_old, &spv_old).as_deref(), Some(&[1u8, 1, 1][..]));
        // Another driver's folder is not this device's: nothing found.
        let other = Identity { device_uuid: [1; 16], uuid: [2; 16], binary_version: 4, pipeline_cache_uuid: [4; 16], modes: 5 };
        assert_eq!(Source::open(&root, &other, false).unwrap().stages, 0);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn the_bindless_table_shape_is_every_binding_with_the_one_flag_word() {
        let table = SetShape::table();
        assert_eq!(table.bindings.len() as u32, rdna::translate::BINDLESS_BINDINGS);
        assert!(table.bindings.iter().enumerate().all(|(i, b)| b.0 == i as u32 && b.4.is_some() && b.3 != 0));
        assert_eq!(table, SetShape::table());
    }

    #[test]
    fn an_old_entry_with_no_dri_is_not_a_candidate() {
        let root = temp("none");
        let dir = root.join("0123").join("DSA7B005-aaaa").join("entries").join("00000000000000aa");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("00000000000000aa-vs-1.spv"), [1u8; 16]).unwrap();
        let source = Source { index: HashMap::new(), whole: false, stages: 0 };
        assert!(source.payload(&input_bytes(&[], &[], None, false), &[1u8; 16]).is_none());
        let _ = std::fs::remove_dir_all(&root);
    }
}
