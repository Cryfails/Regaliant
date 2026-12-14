//! Build-time reuse of the driver's binary (owner RPERF-G327): one driver step the per-save tool (`sharedtool`) and the
//! whole-game tool (`wholetool`) both take, for graphics stages (`tool::compile_sink`) and compute programs (`computevk::make_binary`).
//!
//! What is reused is the driver binary payload only (the bytes `vkGetShaderBinaryDataEXT` gave). Translation, layouts, recipes,
//! records, SPIR-V, binary headers and every file write run fresh in every build: a whole entry copied under a key of the
//! translator's inputs would rest on a hand-kept path list (`STORE-KEY-CHECK` items 5 and 6) and a path the list missed is a stale
//! entry served silently, so no whole entry is ever reused.
//!
//! The key is the whole input of `vkCreateShadersEXT`, compared byte for byte, never by hash alone. Each build writes, for each stage,
//! a `.dri` file (magic `DSA7D002`, then the fields below, sealed): Vulkan compatibility and translation modes
//! (`Identity::key_text`), the enabled extensions and features, and the create info of the stage (stage,
//! next stage, flags, code type, entry point name, required subgroup size, every set layout's create info in full, the push
//! constant ranges, the specialization info, which is none). Compute programs also write their SPIR-V as `.spv` (graphics entries
//! have one). A hit needs the old `.dri` bytes equal to the fresh ones and the old `.spv` bytes equal to the fresh SPIR-V, and
//! the old `.bin` to read (magic, seal, size): any other state, and every entry made before this file existed, compiles as before.
//! The FNVs of the `.dri` and SPIR-V narrow the search only. Both inputs must still compare byte for byte.
//! If several prior entries match, prefer the same program key and stage to preserve that entry's opaque driver bytes.
//!
//! Vulkan spec, "Binary Shader Compatibility": a binary `vkGetShaderBinaryDataEXT` returned can be given to a later
//! `vkCreateShadersEXT` for an equal `shaderBinaryUUID` and the same or a later `shaderBinaryVersion`, and is functionally
//! equivalent. "Binary Shader Code": the data is invariant for one `VkShaderEXT`; no byte identity between two compiles is promised,
//! so the proof of this step measures it (the store built with reuse equals a fully built one, file by file) and every reused
//! binary is created once from the binary alone before it is published (the load proof a compiled compute program has).
//!
//! Per-frame cost: none (the loaders and the replay ignore `.dri` and the compute `.spv`). Per stage of a build: one `.dri`
//! (a few KB, written), one exact match and a binary read on a direct hit. The first miss on a listed whole donor
//! builds the original cross-key index once. It remains eager for partial and shared stores without an exact namespace.

use super::{checksum, put_bytes, put_u32, read_limited, seal, MAX_BINARY_BYTES};
use super::vulkan::Identity;
use crate::gpu::vk as runtime_vk;
use ash::vk;
use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

const MAGIC: &[u8; 8] = b"DSA7D002";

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

/// The compatibility and features shared by every stage, built once per process.
fn prefix(c: &runtime_vk::Ctx) -> Option<&'static [u8]> {
    static PREFIX: OnceLock<Option<Vec<u8>>> = OnceLock::new();
    PREFIX.get_or_init(|| {
        compatibility_prefix(&Identity::query(c).ok()?, c.device_digest.as_deref()?)
    }).as_deref()
}

pub(super) fn compatibility_prefix(id: &Identity, enabled: &[u8]) -> Option<Vec<u8>> {
    let key = id.key_text()?;
    let mut out = Vec::new();
    put_bytes(&mut out, key.as_bytes());
    put_bytes(&mut out, enabled);
    Some(out)
}

/// The `.dri` bytes of a stage: the canonical form of everything the driver is given.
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

// Same-process graphics donors. One row per fingerprint, a fixed limit, and no shader bytes in memory.
const BUILD_STAGE_LIMIT: usize = 32_768;
type StageFingerprint = (u64, u64);

#[derive(Clone, Copy)]
pub(super) struct BuildStage {
    fingerprint: StageFingerprint,
    header: super::BinaryHeader,
}

impl BuildStage {
    pub(super) fn new(dri: &[u8], header: super::BinaryHeader) -> Option<Self> {
        let flags = super::super::shaders::create_flags(vk::ShaderStageFlags::from_raw(header.stage), false);
        if flags.contains(vk::ShaderCreateFlagsEXT::LINK_STAGE) {
            return None;
        }
        // Headers use the same little-endian FNV as the published .spv files.
        Some(Self { fingerprint: (checksum(dri), header.spirv_hash), header })
    }
}

#[derive(Clone, Copy)]
struct Donor {
    key: u64,
    header: super::BinaryHeader,
}

struct BuildPublication {
    stage: PathBuf,
    key: u64,
    inputs: [Option<BuildStage>; 2],
}

thread_local! {
    // The shared build compiles and publishes an entry on the same worker. At most one entry is pending.
    static BUILD_PUBLICATION: std::cell::RefCell<Option<BuildPublication>> = const { std::cell::RefCell::new(None) };
}

pub(super) struct BuildStages {
    namespace: PathBuf,
    tmp: PathBuf,
    entries: PathBuf,
    identity: String,
    suffix: u64,
    device: vk::Device,
    donors: Mutex<HashMap<StageFingerprint, Donor>>,
}

impl BuildStages {
    fn new(namespace: PathBuf, identity: String, device: vk::Device) -> Self {
        let suffix = checksum(identity.as_bytes());
        Self {
            tmp: namespace.join("tmp"), entries: namespace.join("entries"), namespace, identity, suffix, device,
            donors: Mutex::new(HashMap::new()),
        }
    }

    fn published(&self, built: BuildPublication, stage: &Path, target: &Path, key: u64) {
        if built.key == key && built.stage == stage && target.parent() == Some(self.entries.as_path()) {
            self.insert(key, built.inputs);
        }
    }

    fn insert(&self, key: u64, inputs: [Option<BuildStage>; 2]) {
        let Ok(mut donors) = self.donors.lock() else { return };
        for input in inputs.into_iter().flatten() {
            if donors.len() == BUILD_STAGE_LIMIT {
                break;
            }
            donors.entry(input.fingerprint).or_insert(Donor { key, header: input.header });
        }
    }

    pub(super) fn payload(&self, input: BuildStage, dri: &[u8], spirv: &[u32]) -> Option<Vec<u8>> {
        // Release the lock before any path resolution, file I/O or driver calls.
        let donor = *self.donors.lock().ok()?.get(&input.fingerprint)?;
        let label = if donor.header.stage == vk::ShaderStageFlags::FRAGMENT.as_raw() { "fs" } else { "vs" };
        let path = super::child(&self.namespace, Path::new("entries").join(format!("{:016x}", donor.key))
            .join(format!("{:016x}-{label}-{:016x}.dri", donor.key, self.suffix))).ok()?;
        let spirv = unsafe { std::slice::from_raw_parts(spirv.as_ptr().cast(), std::mem::size_of_val(spirv)) };
        Source::payload_at(&path, dri, spirv, Some((&self.identity, donor.key, donor.header)))
    }
}

static BUILD_STAGES: OnceLock<BuildStages> = OnceLock::new();

pub(super) fn build_stages(c: &runtime_vk::Ctx, folder: &super::tool::Folder) -> Option<&'static BuildStages> {
    let cache = BUILD_STAGES.get()?;
    (cache.device == c.device.handle() && cache.identity == folder.identity
        && folder.dir.parent() == Some(cache.tmp.as_path())).then_some(cache)
}

pub(super) fn stage_built(stage: &Path, key: u64, inputs: [Option<BuildStage>; 2]) {
    BUILD_PUBLICATION.with(|slot| slot.replace(Some(BuildPublication { stage: stage.into(), key, inputs })));
}

pub(super) fn stages_published(stage: &Path, target: &Path, key: u64) {
    let Some(cache) = BUILD_STAGES.get() else { return };
    let Some(built) = BUILD_PUBLICATION.with(|slot| slot.take()) else { return };
    cache.published(built, stage, target, key);
}

/// An old store's `.dri` files, found once: the driver folder's every translator folder's `entries/<K>/<K>-<stage>-<driver>.dri`.
pub(super) struct Source {
    index: HashMap<(u64, u64), Vec<PathBuf>>,
    /// A whole-game list or a complete match with the new whole-game graphics plan.
    pub whole: bool,
    pub stages: usize,
    pending: Option<Pending>,
    listed: Option<Box<Listed>>,
}

type Inputs = HashMap<(u64, u64), Vec<PathBuf>>;

/// An exact lookup is just a path hint. Acceptance still requires the entire
/// driver input, SPIR-V, a sealed binary, and the normal driver load proof.
struct Listed {
    driver: PathBuf,
    entries: PathBuf,
    suffix: u64,
    fallback: OnceLock<Inputs>,
}

impl Listed {
    fn new(root: &Path, identity: &Identity) -> Option<Self> {
        let driver = super::child(root, identity.folder_name()).ok()?;
        // A multi-translator directory retains its existing candidate order.
        let mut single = None;
        let mut marker = false;
        for child in fs::read_dir(&driver).ok()? {
            let child = child.ok()?;
            let meta = child.metadata().ok()?;
            if super::reparse(&meta) { return None; }
            let name = child.file_name().into_string().ok()?;
            if name == super::wholetool::SET_RECORD && meta.is_file() {
                marker = true;
            } else if meta.is_dir() && single.is_none() {
                single = Some(name);
            } else { return None; }
        }
        if !marker { return None; }
        let name = single?;
        let translator = name.strip_prefix(&format!("{}-", super::binary_magic_name()))?;
        super::parse_id(translator).ok()?;
        let text = identity.text().replace(&format!("SOURCE_HASH={}", rdna::SOURCE_HASH), &format!("SOURCE_HASH={translator}"));
        let entries = super::child(&driver, Path::new(&name).join("entries")).ok()?;
        if !entries.is_dir() { return None; }
        Some(Self { driver, entries, suffix: checksum(text.as_bytes()), fallback: OnceLock::new() })
    }

    fn path(&self, (key, stage): (u64, &'static str)) -> Option<PathBuf> {
        if !matches!(stage, "vs" | "fs" | "cs") { return None; }
        let dir = super::child(&self.entries, format!("{key:016x}")).ok()?;
        Some(dir.join(format!("{key:016x}-{stage}-{:016x}.dri", self.suffix)))
    }
}

struct Pending {
    translator: String,
    identity: String,
    paths: HashMap<(u64, &'static str), PathBuf>,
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
    install_planned(c, identity, target, target_is_whole, None)
}

pub(super) fn install_planned(c: &runtime_vk::Ctx, identity: &Identity, target: &Path, target_is_whole: bool,
    plan: Option<&BTreeMap<u64, super::Program>>,
) -> Result<(), String> {
    if matches!(std::env::var("DS_PREP_REUSE_STAGES").as_deref(), Ok("1"))
        && let Ok(namespace) = super::shared::namespace(target, identity)
        && BUILD_STAGES.set(BuildStages::new(namespace, identity.text(), c.device.handle())).is_ok()
    {
        println!("A7 REUSE_BUILD_STAGES limit={BUILD_STAGE_LIMIT}");
    }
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
    let begun = std::time::Instant::now();
    let source = Source::for_build(&root, identity, target_is_whole, plan)?;
    if source.listed.is_some() {
        println!("A7 REUSE_SOURCE from={name} index=on_miss whole=1 seconds={:.2}", begun.elapsed().as_secs_f64());
    } else {
        println!("A7 REUSE_SOURCE from={} dri_files={} whole={} seconds={:.2}", name, source.stages, u8::from(source.whole), begun.elapsed().as_secs_f64());
    }
    SOURCE.set(source).map_err(|_| "reuse source installed twice".to_string())
}

// Many thousands of bindless programs share one create-info blob. Indexing by just
// that blob would reopen every earlier module in the bucket on each lookup.
fn source_key(path: &Path) -> Option<(u64, u64)> {
    use std::io::Read;
    let dri = checksum(&read_limited(path, 1 << 20).ok()?);
    let mut module = std::fs::File::open(path.with_extension("spv")).ok()?.take(MAX_BINARY_BYTES as u64 + 1);
    let mut hash = super::Fnv::new();
    let mut chunk = [0u8; 32 * 1024];
    loop {
        match module.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => hash.bytes(&chunk[..n]),
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => return None,
        }
    }
    (module.limit() != 0).then(|| (dri, hash.finish()))
}

fn candidate_owner(path: &Path) -> Option<(u64, &str)> {
    let (owner, rest) = path.file_stem()?.to_str()?.split_once('-')?;
    let (stage, _) = rest.split_once('-')?;
    if path.parent()?.file_name()?.to_str()? != owner {
        return None;
    }
    Some((super::parse_id(owner).ok()?, stage))
}

// A missing list proves neither tool. For an interrupted whole build require exactly one driver and
// translator, every planned graphics record, and only published entries. No tmp directory is opened.
const CROSS_TOOL: &str = "reuse_cross_tool_off: missing, mixed or incompatible store provenance";

fn names(dir: &Path, folders: bool) -> Result<Vec<String>, String> {
    fs::read_dir(dir).map_err(|e| e.to_string())?.map(|entry| {
        let entry = entry.map_err(|e| e.to_string())?;
        let meta = entry.metadata().map_err(|e| e.to_string())?;
        if super::reparse(&meta) || !(if folders { meta.is_dir() } else { meta.is_file() }) {
            return Err(CROSS_TOOL.into());
        }
        entry.file_name().into_string().map_err(|_| CROSS_TOOL.to_string())
    }).collect()
}

// Both record formats start with a sealed magic and translator hash. Compare the entire rest
// against a fresh encoding, never decode the old record into a program or substitute it on load.
fn same_record(path: &Path, translator: &str, fresh: &[u8]) -> Result<bool, String> {
    let magic = fresh.get(..8).ok_or(CROSS_TOOL)?.try_into().map_err(|_| CROSS_TOOL)?;
    let old = read_limited(path, fresh.len()).map_err(|e| e.to_string())?;
    let mut a = super::Bytes::checked(&old, magic)?;
    let mut b = super::Bytes::checked(fresh, magic)?;
    Ok(a.bytes(128)? == translator.as_bytes() && b.bytes(128)? == rdna::SOURCE_HASH.as_bytes() && a.0 == b.0)
}

impl Source {
    fn for_build(root: &Path, identity: &Identity, whole: bool, plan: Option<&BTreeMap<u64, super::Program>>) -> Result<Self, String> {
        let saves = super::child(root, "saves")?;
        if saves.try_exists().map_err(|e| e.to_string())? {
            let files = names(&saves, false)?;
            let mut lists = files.iter().filter(|name| name.ends_with(".keys")).peekable();
            if lists.peek().is_none() || lists.any(|name| (name == "whole.keys") != whole) {
                return Err(CROSS_TOOL.into());
            }
            if whole && let Some(listed) = Listed::new(root, identity) {
                return Ok(Self { index: HashMap::new(), stages: 0, whole, pending: None, listed: Some(Box::new(listed)) });
            }
            return Self::open(root, identity, whole);
        }
        if !whole || !super::shared::is_bindless_root(root) || super::wholetool::is_sample_root(root)
            || names(root, true)? != [identity.folder_name()]
        {
            return Err(CROSS_TOOL.into());
        }
        let plan = plan.filter(|p| !p.is_empty()).ok_or(CROSS_TOOL)?;
        let driver = root.join(identity.folder_name());
        let namespaces = names(&driver, true)?;
        let [namespace] = namespaces.as_slice() else { return Err(CROSS_TOOL.into()) };
        let translator = namespace.strip_prefix(&format!("{}-", super::binary_magic_name())).ok_or(CROSS_TOOL)?;
        super::parse_id(translator)?;
        let folder = driver.join(namespace);
        let mut dirs = names(&folder, true)?;
        dirs.sort();
        if dirs != ["conflicts", "entries", "refused", "tmp"] || !names(&folder.join("conflicts"), false)?.is_empty()
            || !names(&folder.join("refused"), false)?.is_empty()
        {
            return Err(CROSS_TOOL.into());
        }
        let text = identity.text().replace(&format!("SOURCE_HASH={}", rdna::SOURCE_HASH), &format!("SOURCE_HASH={translator}"));
        let suffix = checksum(text.as_bytes());
        let entries = folder.join("entries");
        let keys = names(&entries, true)?;
        let checked = super::wholetool::parallel(&keys, super::wholetool::threads(), |name| -> Result<_, String> {
            let key = super::parse_id(name)?;
            if *name != format!("{key:016x}") { return Err(CROSS_TOOL.into()) }
            let dir = entries.join(name);
            let mut files = names(&dir, false)?;
            let mut take = |file: String| -> Result<(), String> {
                let i = files.iter().position(|f| f == &file).ok_or(CROSS_TOOL)?;
                files.swap_remove(i);
                Ok(())
            };
            let stages: &[&str] = if let Some(program) = plan.get(&key) {
                take("record.a7p".into())?;
                take(format!("{name}-{suffix:016x}.index"))?;
                if !program.from_game_file() || !same_record(&dir.join("record.a7p"), translator, &program.encode()?)? {
                    return Err(format!("{CROSS_TOOL}: graphics record {name}"));
                }
                if program.ps.is_some() { &["vs", "fs"] } else { &["vs"] }
            } else {
                take(format!("{name}.a7cp"))?;
                &["cs"]
            };
            let mut paths = Vec::new();
            for stage in stages {
                let stem = format!("{name}-{stage}-{suffix:016x}");
                for ext in ["dri", "spv", "bin"] {
                    take(format!("{stem}.{ext}"))?;
                }
                paths.push((*stage, dir.join(format!("{stem}.dri"))));
            }
            if files.iter().any(|f| !f.ends_with(".lowering") || !f.starts_with(&format!("{name}-"))
                || f.starts_with(&format!("{name}-cs-")) != !plan.contains_key(&key))
            {
                return Err(CROSS_TOOL.into());
            }
            Ok((key, paths))
        });
        let mut compute = 0;
        let mut paths = HashMap::new();
        for result in checked {
            let (key, files) = result?;
            if !plan.contains_key(&key) { compute += 1; }
            for (stage, path) in files { paths.insert((key, stage), path); }
        }
        if keys.len() != plan.len() + compute { return Err(CROSS_TOOL.into()) }
        println!("A7 REUSE_PENDING graphics={} compute={compute}", plan.len());
        let pending = Pending { translator: translator.into(), identity: text, paths };
        Ok(Self { index: HashMap::new(), whole, stages: pending.paths.len(), pending: Some(pending), listed: None })
    }

    fn open(root: &Path, identity: &Identity, whole: bool) -> Result<Self, String> {
        let (index, stages) = Self::index_driver(&root.join(identity.folder_name()));
        Ok(Self { index, whole, stages, pending: None, listed: None })
    }

    fn index_driver(driver: &Path) -> (Inputs, usize) {
        let mut entries = Vec::new();
        if let Ok(translators) = std::fs::read_dir(&driver) {
            for t in translators.flatten() {
                let Ok(dirs) = std::fs::read_dir(t.path().join("entries")) else { continue };
                entries.extend(dirs.flatten().map(|e| e.path()));
            }
        }
        // Only paths and checksums persist. Candidate order remains the original directory order.
        let found = super::wholetool::parallel(&entries, super::wholetool::threads(), |dir| {
            let mut out = Vec::new();
            for f in std::fs::read_dir(dir).into_iter().flatten().flatten() {
                let path = f.path();
                if path.extension().is_some_and(|x| x == "dri") {
                    if let Some(key) = source_key(&path) {
                        out.push((key, path));
                    }
                }
            }
            out
        });
        let mut index: HashMap<(u64, u64), Vec<PathBuf>> = HashMap::new();
        let mut stages = 0;
        for (hash, path) in found.into_iter().flatten() {
            index.entry(hash).or_default().push(path);
            stages += 1;
        }
        (index, stages)
    }

    /// The old store's driver payload for a stage whose `.dri` and SPIR-V bytes are given, or None. Each candidate's `.dri` and
    /// `.spv` are compared byte for byte; the payload is read from its `.bin` (the envelope's magic, seal and size checked).
    fn payload(&self, dri: &[u8], spirv: &[u8], owner: impl FnOnce() -> (u64, &'static str)) -> Option<Vec<u8>> {
        if let Some(listed) = &self.listed {
            let owner = owner();
            if let Some(path) = listed.path(owner)
                && let Some(bytes) = Self::payload_at(&path, dri, spirv, None)
            {
                return Some(bytes);
            }
            let index = listed.fallback.get_or_init(|| {
                let start = std::time::Instant::now();
                let (index, stages) = Self::index_driver(&listed.driver);
                println!("A7 REUSE_INDEX dri_files={stages} seconds={:.2}", start.elapsed().as_secs_f64());
                index
            });
            return Self::indexed(index, dri, spirv, || owner);
        }
        Self::indexed(&self.index, dri, spirv, owner)
    }

    fn indexed(index: &Inputs, dri: &[u8], spirv: &[u8], owner: impl FnOnce() -> (u64, &'static str)) -> Option<Vec<u8>> {
        let candidates = index.get(&(checksum(dri), checksum(spirv)))?;
        let read = |path: &PathBuf| Self::payload_at(path, dri, spirv, None);
        if candidates.len() == 1 {
            return candidates.iter().find_map(read);
        }
        let owner = owner();
        let exact = |path: &&PathBuf| candidate_owner(path) == Some(owner);
        candidates.iter().filter(exact)
            .chain(candidates.iter().filter(|path| !exact(path)))
            .find_map(read)
    }

    // Interrupted builds can reuse only the published entry for this exact key and stage.
    // Check the sealed binary against the old identity and freshly derived header as well.
    pub(super) fn graphics_payload(&self, dri: &[u8], spirv: &[u8], key: u64, stage: &'static str,
        header: super::BinaryHeader,
    ) -> Option<Vec<u8>> {
        let Some(pending) = &self.pending else { return self.payload(dri, spirv, || (key, stage)) };
        let path = pending.paths.get(&(key, stage))?;
        Self::payload_at(path, dri, spirv, Some((&pending.identity, key, header)))
    }

    pub(super) fn compute_payload(&self, dri: &[u8], spirv: &[u8], program: &super::compute::ComputeProgram,
        header: super::BinaryHeader,
    ) -> Option<Vec<u8>> {
        let Some(pending) = &self.pending else { return self.payload(dri, spirv, || (program.id(), "cs")) };
        let key = program.id();
        let path = pending.paths.get(&(key, "cs"))?;
        let record = path.with_file_name(format!("{key:016x}.a7cp"));
        if !same_record(&record, &pending.translator, &program.encode().ok()?).ok()? { return None }
        Self::payload_at(path, dri, spirv, Some((&pending.identity, key, header)))
    }

    fn payload_at(path: &Path, dri: &[u8], spirv: &[u8], expected: Option<(&str, u64, super::BinaryHeader)>) -> Option<Vec<u8>> {
        if read_limited(path, 1 << 20).ok()? != dri
            || read_limited(&path.with_extension("spv"), MAX_BINARY_BYTES).ok()? != spirv
        {
            return None;
        }
        let path = path.with_extension("bin");
        if let Some((identity, key, header)) = expected {
            return super::read_binary(&path, identity, header, key).ok().map(|(_, bytes)| bytes);
        }
        super::read_payload(&path).ok()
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
            let mut index: HashMap<(u64, u64), Vec<PathBuf>> = HashMap::new();
            let dir = root.join("0123").join("DSA7B005-aaaa").join("entries").join("00000000000000aa");
            for f in std::fs::read_dir(dir).unwrap().flatten() {
                if f.path().extension().is_some_and(|x| x == "dri") {
                    index.entry(source_key(&f.path()).unwrap()).or_default().push(f.path());
                }
            }
            index
        };
        let _ = root;
        Source { index: found, whole: false, stages: 1, pending: None, listed: None }
    }

    #[test]
    fn current_build_uses_only_the_published_exact_stage() {
        use super::super::{BinaryHeader, kinds, recipe::{RecipeOp, RecipeRow}, words_hash};
        let root = temp("current-build");
        let cache = BuildStages::new(root.clone(), "device and translator".into(), vk::Device::null());
        let key = 0xaa;
        let tmp = cache.tmp.join("worker-tmp");
        let target = cache.entries.join(format!("{key:016x}"));
        let prefix = b"driver-a";
        let stage = vk::ShaderStageFlags::VERTEX.as_raw();
        let next_stage = vk::ShaderStageFlags::FRAGMENT.as_raw();
        let input = StageInput { stage, next_stage, full: false, subgroup: None, sets: &[], push: &[] };
        let dri = encode(prefix, &input);
        let words: [u32; 4] = [1, 2, 3, 4];
        let spv: Vec<_> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let header = BinaryHeader { stage, next_stage, spirv_hash: words_hash(&words), bindings_hash: 8,
            subgroup_size: 0, ps_facts: Default::default() };
        let input_key = BuildStage::new(&dri, header).unwrap();
        let stem = format!("{key:016x}-vs-{:016x}", cache.suffix);
        let rows = [
            RecipeRow { op: RecipeOp::Stage, flags: 1, a: 0, b: 0, c: 38 },
            RecipeRow { op: RecipeOp::Sgpr, flags: 0, a: 0, b: u32::MAX, c: 32 },
            RecipeRow { op: RecipeOp::Stores, flags: 0, a: 0, b: 1, c: kinds::VERSION },
        ];
        let payload = [3, 2, 1];
        fs::create_dir_all(&tmp).unwrap();
        fs::create_dir_all(&cache.entries).unwrap();
        fs::write(tmp.join(format!("{stem}.dri")), &dri).unwrap();
        fs::write(tmp.join(format!("{stem}.spv")), spv).unwrap();
        super::super::write_binary(&tmp.join(format!("{stem}.bin")), &cache.identity, header, key, &rows, &payload).unwrap();
        let published = || BuildPublication { stage: tmp.clone(), key, inputs: [Some(input_key), None] };
        assert!(cache.payload(input_key, &dri, &words).is_none());
        fs::rename(&tmp, &target).unwrap();
        cache.published(published(), &tmp, &root.join("other"), key);
        assert!(cache.payload(input_key, &dri, &words).is_none());
        cache.published(published(), &tmp, &target, key);
        assert_eq!(cache.payload(input_key, &dri, &words).as_deref(), Some(payload.as_slice()));

        let other_stage = encode(prefix, &StageInput { stage: next_stage, next_stage: 0, ..input });
        let other_key = BuildStage::new(&other_stage, BinaryHeader { stage: next_stage, next_stage: 0, ..header }).unwrap();
        assert!(cache.payload(other_key, &other_stage, &words).is_none());
        // Pass the original fingerprint to exercise the exact comparisons even after a collision.
        let solo = encode(prefix, &StageInput { next_stage: 0, ..input });
        assert!(cache.payload(input_key, &solo, &words).is_none());
        assert!(cache.payload(input_key, &dri, &[1, 2, 3, 5]).is_none());
        super::super::write_binary(&target.join(format!("{stem}.bin")), "other device", header, key, &rows, &payload).unwrap();
        assert!(cache.payload(input_key, &dri, &words).is_none());
        let _ = fs::remove_dir_all(&root);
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
        let read = |dri: &[u8], spirv: &[u8]| source.payload(dri, spirv, || (0xaa, "vs"));
        assert_eq!(read(&dri, &spirv).as_deref(), Some(&[9u8, 9, 9, 9][..]));
        // One byte of the SPIR-V.
        let mut other = spirv.clone();
        other[10] ^= 1;
        assert!(read(&dri, &other).is_none());
        // Each field of the stage's create info.
        let mut set2 = set.clone();
        set2.bindings[0].2 = 2;
        assert!(read(&input_bytes(std::slice::from_ref(&set2), &push, Some(32), false), &spirv).is_none());
        assert!(read(&input_bytes(std::slice::from_ref(&set), &push, None, false), &spirv).is_none());
        assert!(read(&input_bytes(std::slice::from_ref(&set), &push, Some(32), true), &spirv).is_none());
        assert!(read(&input_bytes(std::slice::from_ref(&set), &[], Some(32), false), &spirv).is_none());
        // Another driver or device part of the key, and the next stage.
        let other_driver = encode(b"driver-b", &StageInput { stage: 1, next_stage: 0, full: false, subgroup: Some(32), sets: std::slice::from_ref(&set), push: &push });
        assert!(read(&other_driver, &spirv).is_none());
        let next = encode(b"driver-a", &StageInput { stage: 1, next_stage: 16, full: false, subgroup: Some(32), sets: std::slice::from_ref(&set), push: &push });
        assert!(read(&next, &spirv).is_none());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_damaged_old_binary_and_an_old_dri_that_differs_miss() {
        let root = temp("damage");
        let dri = input_bytes(&[], &[], None, false);
        let spirv = vec![5u8; 32];
        old_entry(&root, &dri, &spirv, &[1, 2, 3]);
        let source = source_of(&root);
        let read = || source.payload(&dri, &spirv, || (0xaa, "vs"));
        assert!(read().is_some());
        // One byte of the old binary's body: the seal fails.
        let bin = root.join("0123").join("DSA7B005-aaaa").join("entries").join("00000000000000aa").join("00000000000000aa-vs-1.bin");
        let mut bytes = std::fs::read(&bin).unwrap();
        let mid = bytes.len() / 2;
        bytes[mid] ^= 0x40;
        std::fs::write(&bin, &bytes).unwrap();
        assert!(read().is_none());
        // An old `.dri` whose bytes differ from the one the index was made from (changed since).
        std::fs::write(bin.with_extension("dri"), b"other").unwrap();
        assert!(read().is_none());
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
        super::super::write_binary(&dir.join(format!("{key}-vs-1.bin")), "identity", header, super::super::parse_id(key).unwrap(), &rows, payload).unwrap();
    }

    #[test]
    fn listed_donor_opens_only_the_exact_stage_until_its_first_miss() {
        let root = temp("listed-direct");
        let identity = Identity { uuid: [2; 16], binary_version: 3, pipeline_cache_uuid: [4; 16], modes: 5 };
        let driver = identity.folder_name();
        let translator = format!("{}-0000000000000001", super::super::binary_magic_name());
        let dri = input_bytes(&[], &[], None, false);
        let spv = [3; 64];
        let key = "00000000000000a1";
        store_entry(&root, &driver, &translator, key, &dri, &spv, &[1, 2], b"record");
        let saves = root.join("saves");
        fs::create_dir_all(&saves).unwrap();
        fs::write(saves.join("whole.keys"), b"").unwrap();
        fs::write(root.join(&driver).join(super::super::wholetool::SET_RECORD), b"").unwrap();
        let source = Source::for_build(&root, &identity, true, None).unwrap();
        let hint = source.listed.as_deref().unwrap();
        let path = hint.path((0xa1, "vs")).unwrap();
        let prior = path.parent().unwrap().join(format!("{key}-vs-1.dri"));
        for ext in ["dri", "spv", "bin"] {
            fs::rename(prior.with_extension(ext), path.with_extension(ext)).unwrap();
        }
        assert_eq!(source.payload(&dri, &spv, || (0xa1, "vs")), Some(vec![1, 2]));
        assert!(hint.fallback.get().is_none());
        assert_eq!(source.payload(&dri, &spv, || (0xa2, "vs")), Some(vec![1, 2]));
        assert_eq!(hint.fallback.get().unwrap().len(), 1);
        assert!(source.payload(&dri, &[4; 64], || (0xa1, "vs")).is_none());
        assert!(source.payload(&[9; 45], &spv, || (0xa1, "vs")).is_none());
        fs::write(path.with_extension("bin"), b"broken").unwrap();
        assert!(source.payload(&dri, &spv, || (0xa1, "vs")).is_none());
        fs::create_dir(root.join(&driver).join("other")).unwrap();
        assert!(Listed::new(&root, &identity).is_none());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn listed_reuse_prefers_the_same_program_and_stage_for_equal_driver_inputs() {
        let root = temp("preferred");
        let identity = Identity { uuid: [2; 16], binary_version: 3, pipeline_cache_uuid: [4; 16], modes: 5 };
        let driver = identity.folder_name();
        let translator = "DSA7B005-0000000000000001";
        let dri = input_bytes(&[], &[], None, false);
        let spv = [3; 64];
        let first = "00000000000000a1";
        let second = "00000000000000a2";
        store_entry(&root, &driver, translator, first, &dri, &spv, &[1], b"record");
        store_entry(&root, &driver, translator, second, &dri, &spv, &[2, 2], b"record");
        let entries = root.join(&driver).join(translator).join("entries");
        let first_path = entries.join(first).join(format!("{first}-vs-1.dri"));
        let exact_path = entries.join(second).join(format!("{second}-vs-1.dri"));
        let wrong_stage = entries.join(second).join(format!("{second}-fs-1.dri"));
        // Deliberately give the earlier wrong stage the same request and different payload.
        for ext in ["dri", "spv", "bin"] {
            fs::copy(first_path.with_extension(ext), wrong_stage.with_extension(ext)).unwrap();
        }
        fs::create_dir(root.join("saves")).unwrap();
        fs::write(root.join("saves/whole.keys"), b"").unwrap();
        let mut source = Source::for_build(&root, &identity, true, None).unwrap();
        let candidates = source.index.get_mut(&(checksum(&dri), checksum(&spv))).unwrap();
        candidates.sort();
        assert_eq!(candidates.as_slice(), &[first_path, wrong_stage, exact_path.clone()]);
        let header = super::super::BinaryHeader { stage: 1, next_stage: 0, spirv_hash: 7, bindings_hash: 8, subgroup_size: 0, ps_facts: Default::default() };
        let read = |key| source.graphics_payload(&dri, &spv, key, "vs", header);
        assert_eq!(read(0xa2), Some(vec![2, 2]));
        assert_eq!(read(0xa1), Some(vec![1]));
        assert_eq!(read(0xa3), Some(vec![1]));
        // An exact path still has to pass full byte and sealed binary checks.
        for ext in ["dri", "spv", "bin"] {
            let path = exact_path.with_extension(ext);
            let prior = fs::read(&path).unwrap();
            let mut damaged = prior.clone();
            let last = damaged.last_mut().unwrap();
            *last ^= 1;
            fs::write(&path, damaged).unwrap();
            assert_eq!(read(0xa2), Some(vec![1]));
            fs::write(&path, prior).unwrap();
        }
        let _ = fs::remove_dir_all(&root);
    }

    /// `--reuse-from` of a store whose records hold the words of an earlier token (`s1`): the reuse key is the driver's whole input (the `.dri`
    /// bytes, the SPIR-V bytes), no spec words and no stage id, and no program record is ever opened, so an old-token store opens (never an
    /// error, even with a record that does not read), counts only its stage inputs, and gives a binary only for byte-equal input. Must change
    /// nothing for current data: an entry of the current token beside it hits as before.
    #[test]
    fn a_store_with_records_of_an_old_words_token_opens_and_is_reused_only_by_equal_driver_input() {
        let root = temp("oldtoken");
        let identity = Identity { uuid: [2; 16], binary_version: 3, pipeline_cache_uuid: [4; 16], modes: 5 };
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
        assert_eq!(source.payload(&dri_old, &spv_old, || (0xa1, "vs")).as_deref(), Some(&[1u8, 1, 1][..]));
        assert_eq!(source.payload(&dri_new, &spv_new, || (0xa2, "vs")).as_deref(), Some(&[2u8, 2, 2][..]));
        // An input no old entry made (another SPIR-V, another create info) gets nothing from the old store: it compiles.
        assert!(source.payload(&dri_old, &spv_new, || (0xa1, "vs")).is_none());
        assert!(source.payload(&input_bytes(&[], &[], Some(64), false), &spv_old, || (0xa1, "vs")).is_none());
        // The records are never read: removing them changes nothing.
        for (translator, key) in [("DSA7B005-0000000000000001", "00000000000000a1"), ("DSA7B005-0000000000000002", "00000000000000a2")] {
            std::fs::remove_file(root.join(&driver).join(translator).join("entries").join(key).join("record.a7p")).unwrap();
        }
        let again = Source::open(&root, &identity, false).unwrap();
        assert_eq!(again.stages, 3);
        assert_eq!(again.payload(&dri_old, &spv_old, || (0xa1, "vs")).as_deref(), Some(&[1u8, 1, 1][..]));
        // Another driver's folder is not this device's: nothing found.
        let other = Identity { uuid: [2; 16], binary_version: 4, pipeline_cache_uuid: [4; 16], modes: 5 };
        assert_eq!(Source::open(&root, &other, false).unwrap().stages, 0);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn interrupted_whole_requires_the_exact_graphics_plan_and_rechecks_compute_at_lookup() {
        use super::super::{compute, tests, NativeTag};
        use super::super::super::store_id::Unformed;
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let temp = tests::Temp::new();
        let root = temp.0.join("m1-store/bindless-partial");
        let id = Identity { uuid: [2; 16], binary_version: 3, pipeline_cache_uuid: [4; 16], modes: 5 };
        let old = "0123456789abcdef";
        let namespace = format!("{}-{old}", super::super::binary_magic_name());
        let folder = root.join(id.folder_name()).join(&namespace);
        for name in ["refused", "conflicts", "tmp"] { fs::create_dir_all(folder.join(name)).unwrap(); }
        fs::write(folder.join("tmp/unfinished.dri"), b"ignored").unwrap();
        let identity = id.text().replace(&format!("SOURCE_HASH={}", rdna::SOURCE_HASH), &format!("SOURCE_HASH={old}"));
        let suffix = checksum(identity.as_bytes());
        let mut program = tests::sample();
        program.store_ids = [NativeTag::Unformed(Unformed::GameFile)].into();
        program.vs.spirv_hash = checksum(b"module");
        let key = super::super::shared::SharedKey::of(&program).unwrap().0;
        let plan = BTreeMap::from([(key, program)]);
        let cap = compute::ComputeCapture::from_dispatch_registers(&[0xbf81_0000], 0x402c_0000, 0x84, [64, 1, 1]).unwrap();
        let lowered = compute::lower_in(&cap, true, None, false).unwrap();
        let cs = lowered.program;
        let module: Vec<u8> = lowered.spirv.iter().flat_map(|w| w.to_le_bytes()).collect();
        let prefix = compatibility_prefix(&id, b"device").unwrap();
        let input = |stage| encode(&prefix, &StageInput { stage, next_stage: 0, full: false, subgroup: None, sets: &[], push: &[] });
        let vs_input = input(vk::ShaderStageFlags::VERTEX.as_raw());
        let cs_input = input(vk::ShaderStageFlags::COMPUTE.as_raw());
        let vs_head = super::super::BinaryHeader {
            stage: vk::ShaderStageFlags::VERTEX.as_raw(), next_stage: 0, spirv_hash: checksum(b"module"),
            bindings_hash: super::super::bindings_hash(plan[&key].flags, &plan[&key].bindings), subgroup_size: 0, ps_facts: Default::default(),
        };
        let cs_head = super::super::BinaryHeader {
            stage: vk::ShaderStageFlags::COMPUTE.as_raw(), spirv_hash: cs.cs.spirv_hash,
            bindings_hash: super::super::bindings_hash(cs.flags, &cs.bindings), ..vs_head
        };
        let write_entry = |key: u64, stage: &str, mut record: Vec<u8>, dri: &[u8], spv: &[u8], header| {
            record.truncate(record.len() - 8);
            record[12..28].copy_from_slice(old.as_bytes());
            seal(&mut record);
            let name = format!("{key:016x}");
            let dir = folder.join("entries").join(&name);
            fs::create_dir_all(&dir).unwrap();
            let stem = dir.join(format!("{name}-{stage}-{suffix:016x}"));
            fs::write(stem.with_extension("dri"), dri).unwrap();
            fs::write(stem.with_extension("spv"), spv).unwrap();
            super::super::write_binary(&stem.with_extension("bin"), &identity, header, key, &lowered.recipe, b"payload").unwrap();
            if stage == "cs" {
                fs::write(dir.join(format!("{name}.a7cp")), record).unwrap();
            } else {
                fs::write(dir.join("record.a7p"), record).unwrap();
                fs::write(dir.join(format!("{name}-{suffix:016x}.index")), b"index").unwrap();
            }
            dir
        };
        let gfx = write_entry(key, "vs", plan[&key].encode().unwrap(), &vs_input, b"module", vs_head);
        let cmp = write_entry(cs.id(), "cs", cs.encode().unwrap(), &cs_input, &module, cs_head);
        let open = || Source::for_build(&root, &id, true, Some(&plan));
        let source = open().unwrap();
        assert_eq!(source.stages, 2);
        assert_eq!(source.graphics_payload(&vs_input, b"module", key, "vs", vs_head), Some(b"payload".to_vec()));
        assert_eq!(source.compute_payload(&cs_input, &module, &cs, cs_head), Some(b"payload".to_vec()));
        assert!(source.compute_payload(&vs_input, &module, &cs, cs_head).is_none());
        assert!(source.compute_payload(&cs_input, b"changed", &cs, cs_head).is_none());
        assert!(source.compute_payload(&cs_input, &module, &cs, vs_head).is_none());
        assert!(source.graphics_payload(&vs_input, b"module", key, "fs", vs_head).is_none());
        let bin = gfx.join(format!("{key:016x}-vs-{suffix:016x}.bin"));
        for (driver, k) in [("wrong-device", key), (identity.as_str(), key ^ 1)] {
            super::super::write_binary(&bin, driver, vs_head, k, &lowered.recipe, b"payload").unwrap();
            assert!(source.graphics_payload(&vs_input, b"module", key, "vs", vs_head).is_none());
        }
        assert!(!root.join("saves").exists());
        assert!(Source::for_build(&root, &id, false, None).is_err());
        assert!(Source::for_build(&root, &id, true, None).is_err());
        let mut more = plan.clone();
        more.insert(key ^ 1, plan[&key].clone());
        assert!(Source::for_build(&root, &id, true, Some(&more)).is_err());
        fs::write(cmp.join(format!("{:016x}.a7cp", cs.id())), cs.encode().unwrap()).unwrap();
        assert!(source.compute_payload(&cs_input, &module, &cs, cs_head).is_none());
        fs::write(gfx.join("extra-cs.dri"), b"cs").unwrap();
        assert!(open().is_err());
        fs::remove_file(gfx.join("extra-cs.dri")).unwrap();
        let mut different = plan[&key].clone();
        different.vs.spirv_hash ^= 1;
        let changed = BTreeMap::from([(key, different)]);
        assert!(Source::for_build(&root, &id, true, Some(&changed)).is_err());
        fs::create_dir(root.join(id.folder_name()).join("another")).unwrap();
        assert!(open().is_err());
    }

    #[test]
    fn listed_stores_keep_their_tool_and_mixed_lists_are_refused() {
        let temp = super::super::tests::Temp::new();
        let root = temp.0.join("m1-store/bindless-lists");
        let id = Identity { uuid: [2; 16], binary_version: 3, pipeline_cache_uuid: [4; 16], modes: 5 };
        let saves = root.join("saves");
        fs::create_dir_all(&saves).unwrap();
        let open = |whole| Source::for_build(&root, &id, whole, None);
        assert!(open(false).is_err() && open(true).is_err());
        fs::write(saves.join("save.keys"), b"").unwrap();
        assert!(open(false).is_ok() && open(true).is_err());
        fs::write(saves.join("whole.keys"), b"").unwrap();
        assert!(open(false).is_err() && open(true).is_err());
        fs::remove_file(saves.join("save.keys")).unwrap();
        assert!(open(false).is_err() && open(true).is_ok());
    }

    #[test]
    fn bindless_reuse_separates_equal_size_modules_and_rechecks_indexed_bytes() {
        let root = temp("same-layout");
        let identity = Identity { uuid: [2; 16], binary_version: 3, pipeline_cache_uuid: [4; 16], modes: 5 };
        let driver = identity.folder_name();
        let translator = "DSA7B005-0000000000000001";
        let dri = input_bytes(&[], &[], None, false);
        let a = vec![3u8; 2 * 32768 + 7];
        let mut b = a.clone();
        *b.last_mut().unwrap() ^= 1;
        let first = "00000000000000a1";
        let second = "00000000000000a2";
        store_entry(&root, &driver, translator, first, &dri, &a, &[1], b"record");
        store_entry(&root, &driver, translator, second, &dri, &b, &[2], b"record");
        let mut source = Source::open(&root, &identity, false).unwrap();
        assert_eq!((source.stages, source.index.len()), (2, 2));
        let at = |id: &str| root.join(&driver).join(translator).join("entries").join(id).join(format!("{id}-vs-1.dri"));
        // Even an index collision has to compare the entire module and skip a wrong candidate.
        source.index.get_mut(&(checksum(&dri), checksum(&b))).unwrap().insert(0, at(first));
        assert_eq!(source.payload(&dri, &b, || (0xa1, "vs")), Some(vec![2]));
        assert_eq!(source.payload(&dri, &a, || (0xa1, "vs")), Some(vec![1]));
        std::fs::write(at(second).with_extension("spv"), &a).unwrap();
        assert!(source.payload(&dri, &b, || (0xa2, "vs")).is_none());
        std::fs::remove_file(at(first).with_extension("spv")).unwrap();
        let rebuilt = Source::open(&root, &identity, false).unwrap();
        assert_eq!(rebuilt.stages, 1);
        assert!(rebuilt.payload(&dri, &b, || (0xa2, "vs")).is_none());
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
        let source = Source { index: HashMap::new(), whole: false, stages: 0, pending: None, listed: None };
        assert!(source.payload(&input_bytes(&[], &[], None, false), &[1u8; 16], || (0xaa, "vs")).is_none());
        let _ = std::fs::remove_dir_all(&root);
    }
}
