//! The no-game native shader object tool.

use super::vulkan::{self, Binaries, Headers, Identity, Modules, Sources};
use super::{BinaryReadError, Family, MAX_BINARY_BYTES, Manifest, NativeTag, PairRow, Program, PsFacts, atomic_write, child, checksum, independent_path, read_limited, read_store_binary, read_store_leaf, reparse, write_binary};
use super::kinds::{self, StoreKinds};
use super::recipe::{self, Recipes};
use crate::gpu::native_pass::direct::device::Device;
use crate::gpu::native_pass::direct::store_id::{
    recorded_ps_input_controls, recorded_ps_input_raw_controls,
    recorded_semantics, recorded_vs_out,
};
use rdna::translate::MrtSpec;
use crate::gpu::{spirv_code, trcache, vk as runtime_vk};
use ash::vk;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::time::{Instant, UNIX_EPOCH};

fn words_as_bytes(words: &[u32]) -> &[u8] {
    // SAFETY: u32 has no padding and the byte slice borrows only the initialized words.
    unsafe { std::slice::from_raw_parts(words.as_ptr().cast(), std::mem::size_of_val(words)) }
}

pub(super) const PIXEL_INPUT_CONTROL: &str = "pixel_input_control";
/// The saved semantic arrays and the registered input controls disagree. Stops a build.
pub(super) const PIXEL_INPUT_DIFFERS: &str = "pixel_input_differs";

pub(crate) struct Request {
    build: bool,
    /// `prepare`: make the store ready for play (driver key, every pair built and verified, completion record).
    prepare: bool,
    /// `compute`: build the compute shapes of the input's `compute` folder (`computevk::build`) and prove them.
    compute: bool,
    /// `shared`: build the input's programs into the shared store (`sharedtool`), listing them under this save name.
    shared: Option<String>,
    /// `whole-dry <game-folder> [<existing-shared-root>]` or `whole <game-folder> <new-root>`: the whole-game store (`wholetool`).
    whole: Option<super::wholetool::Verb>,
    /// `lax` (test side only): the same into a NEW lax store root from a lax capture (`lax.rs`), each entry recording its forms.
    lax: bool,
    input: PathBuf,
    store: PathBuf,
    family: Family,
}

impl Request {
    pub(crate) fn parse(args: &mut impl Iterator<Item = String>) -> Result<Self, String> {
        let usage = "usage: --native-objects build|reload <input> <store> <family> | prepare <input> <store> | compute <input> <store> | shared <input> <shared-root> <save-name> | whole-dry <game-folder> [<shared-root>] | whole <game-folder> <new-root> | whole-cover <game-folder> <list-file> | lax <lax-input> <new-lax-root> <save-name>";
        let first = args.next();
        if let Some(verb) = first.as_deref().and_then(super::wholetool::Verb::parse) {
            let input: PathBuf = args.next().filter(|p| !p.is_empty() && !p.starts_with("--")).ok_or(usage)?.into();
            let store: PathBuf = match (verb, args.next().filter(|p| !p.is_empty() && !p.starts_with("--"))) {
                (_, Some(p)) => p.into(),
                (super::wholetool::Verb::Dry, None) => PathBuf::new(),
                (super::wholetool::Verb::Build | super::wholetool::Verb::Compute | super::wholetool::Verb::Cover, None) => return Err(usage.into()),
            };
            return Ok(Self { build: false, prepare: false, compute: false, shared: None, whole: Some(verb), lax: false, input, store, family: Family(0, 0) });
        }
        let mut lax = false;
        let (build, prepare, compute, shared) = match first.as_deref() {
            Some("build") => (true, false, false, false),
            Some("reload") => (false, false, false, false),
            Some("prepare") => (false, true, false, false),
            Some("compute") => (false, false, true, false),
            Some("shared") => (false, false, false, true),
            Some("lax") => {
                lax = true;
                (false, false, false, true)
            }
            _ => return Err(usage.into()),
        };
        let input = args.next().filter(|p| !p.is_empty() && !p.starts_with("--")).ok_or(usage)?.into();
        let store = args.next().filter(|p| !p.is_empty() && !p.starts_with("--")).ok_or(usage)?.into();
        // The prepare verb covers every family of the capture, so it takes none; the shared verb takes a save name instead.
        let name = if shared { Some(args.next().filter(|n| !n.is_empty() && !n.starts_with("--")).ok_or(usage)?) } else { None };
        let family = if prepare || compute || shared { Family(0, 0) } else { args.next().ok_or(usage)?.parse()? };
        Ok(Self { build, prepare, compute, shared: name, whole: None, lax, input, store, family })
    }
}

pub(super) struct Folder {
    pub(super) dir: PathBuf,
    pub(super) identity: String,
}

pub(super) struct ModuleIndex {
    pub modules: Modules,
    ids: super::NativeTags,
}

impl ModuleIndex {
    pub(super) fn accepts(&self, program: &Program) -> bool {
        program.store_ids.iter().all(|tag| !matches!(tag, NativeTag::Id(_)) || self.ids.contains(tag))
    }
}

impl Folder {
    pub fn new(root: &Path, identity: &Identity) -> Result<Self, String> {
        Ok(Self { dir: child(root, identity.folder_name())?, identity: identity.text() })
    }

    /// The envelope a pair's binary was refused in, by version: its vertex file, else its pixel file.
    pub(super) fn older_version(&self, id: u64, ps: bool) -> &'static str {
        let stages = if ps { &["vs", "fs"][..] } else { &["vs"][..] };
        stages.iter()
            .filter_map(|stage| self.binary_path(id, stage).ok())
            .map(|path| super::older_magic(&path))
            .find(|&name| name != "unknown")
            .unwrap_or("unknown")
    }

    pub(super) fn read_capture(&self, input: &Path, id: u64, ps: bool) -> Result<Program, ReloadError> {
        // Old stores used the capture ID. Read their envelope before decoding the capture.
        let found = self.older_version(id, ps);
        if found != "unknown" {
            return Err(ReloadError::Version(found));
        }
        Program::read(input, id).map_err(ReloadError::Failed)
    }

    pub(super) fn binary_path(&self, id: u64, stage: &str) -> Result<PathBuf, String> {
        child(&self.dir, self.stage_file(id, stage, "bin"))
    }

    pub(super) fn module_path(&self, id: u64, stage: &str) -> Result<PathBuf, String> {
        child(&self.dir, self.stage_file(id, stage, "spv"))
    }

    pub(super) fn stage_file(&self, id: u64, stage: &str, extension: &str) -> String {
        let driver = checksum(self.identity.as_bytes());
        format!("{id:016x}-{stage}-{driver:016x}.{extension}")
    }

    /// Check the SPIR-V identified by the binary's sealed header before submitting its opaque payload.
    pub(super) fn check_module(
        &self, id: u64, stage: &str, hash: u64, offer: &crate::gpu::offer::Offer,
    ) -> Result<(), &'static str> {
        self.checked_module(id, stage, hash, offer).map(|_| ())
    }

    fn checked_module(
        &self, id: u64, stage: &str, hash: u64, offer: &crate::gpu::offer::Offer,
    ) -> Result<Vec<u8>, &'static str> {
        let leaf = self.stage_file(id, stage, "spv");
        let bytes = read_store_leaf(&self.dir, &leaf, MAX_BINARY_BYTES).map_err(|_| "shader_store_spirv_unreadable")?;
        if bytes.len() % 4 != 0 || bytes.len() < 20 || !bytes.starts_with(&0x0723_0203u32.to_le_bytes()) || checksum(&bytes) != hash {
            return Err("shader_store_spirv_differs");
        }
        match offer.module_missing_bytes(&bytes) {
            Some(missing) => Err(missing.detail()),
            None => Ok(bytes),
        }
    }

    /// Recheck the sealed SPIR-V witness on the cold retry path and return aligned words for Vulkan.
    pub(super) fn spirv_words(
        &self, id: u64, stage: &str, hash: u64, offer: Option<&crate::gpu::offer::Offer>,
    ) -> Result<Vec<u32>, &'static str> {
        let offer = offer.ok_or("shader_store_spirv_offer_unavailable")?;
        let bytes = self.checked_module(id, stage, hash, offer)?;
        Ok(bytes.chunks_exact(4).map(|word| u32::from_le_bytes(word.try_into().unwrap())).collect())
    }

    /// A stage's canonical driver input (`reuse`): written by every build, full or with reuse.
    pub(super) fn dri_path(&self, id: u64, stage: &str) -> Result<PathBuf, String> {
        let driver = checksum(self.identity.as_bytes());
        child(&self.dir, format!("{id:016x}-{stage}-{driver:016x}.dri"))
    }

    pub(super) fn write_dri(&self, id: u64, stage: &str, bytes: &[u8]) -> Result<(), String> {
        fs::create_dir_all(&self.dir).map_err(|e| e.to_string())?;
        atomic_write(&self.dri_path(id, stage)?, bytes).map_err(|e| e.to_string())
    }

    pub(super) fn index_path(&self, id: u64) -> Result<PathBuf, String> {
        child(&self.dir, self.index_file(id))
    }

    fn index_file(&self, id: u64) -> String {
        let driver = checksum(self.identity.as_bytes());
        format!("{id:016x}-{driver:016x}.index")
    }

    pub(super) fn publish_modules(&self, id: u64, program: &Program, modules: Modules, source: &Sources) -> Result<(), String> {
        let save = |stage, words: &[u32]| {
            let path = self.module_path(id, stage)?;
            #[cfg(target_endian = "little")]
            let written = atomic_write(&path, words_as_bytes(words));
            #[cfg(target_endian = "big")]
            let written = {
                let bytes: Vec<_> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
                atomic_write(&path, &bytes)
            };
            written.map_err(|e| e.to_string())
        };
        save("vs", &source.vs)?;
        if let Some(words) = &source.fs {
            save("fs", words)?;
        }
        for (stage, record, hash, receipt) in [
            // The "vs" module occupies the pre-raster slot. Its receipt identifies the actual stage.
            (program.vs.key_spec()?.stage, Some(&program.vs), Some(modules.vs_hash), &source.receipts[0]),
            (rdna::translate::Stage::Fragment, program.ps.as_ref(), modules.fs.map(|(hash, _)| hash), &source.receipts[1]),
        ] {
            if let (Some(record), Some(hash), Some(receipt)) = (record, hash, receipt) {
                self.write_lowering_receipt(id, stage, record, hash, receipt)?;
            }
        }
        let ps = modules.fs.map_or_else(|| "-".into(), |(hash, facts)| format!("{hash:016x}:{:03x}", facts.word()));
        let ids = super::native::encode(&program.store_ids);
        let index = format!("{} {id:016x} {:016x} {ps} {ids}\n", super::binary_magic_name(), modules.vs_hash);
        atomic_write(&self.index_path(id)?, index.as_bytes()).map_err(|e| e.to_string())
    }

    pub(super) fn modules(&self, id: u64, captures: &[u64], has_pixel: bool) -> Result<ModuleIndex, ReloadError> {
        let invalid = || ReloadError::Failed("invalid shader module index".into());
        let leaf = self.index_file(id);
        let bytes = match read_store_leaf(&self.dir, &leaf, super::native::MAX_NATIVE_BYTES + 128) {
            Ok(bytes) => bytes,
            Err(err) if err.kind() == io::ErrorKind::NotFound => {
                for pair in std::iter::once(id).chain(captures.iter().copied()) {
                    let found = self.older_version(pair, has_pixel);
                    if found != "unknown" {
                        return Err(ReloadError::Version(found));
                    }
                }
                return Err(ReloadError::Missing);
            }
            Err(err) => return Err(ReloadError::Failed(err.to_string())),
        };
        let text = std::str::from_utf8(&bytes).map_err(|_| invalid())?;
        let mut fields = text.split_whitespace();
        if fields.next() != Some(super::binary_magic_name()) || fields.next().and_then(hex_id) != Some(id) {
            return Err(invalid());
        }
        let vs_hash = fields.next().and_then(hex_id).ok_or_else(invalid)?;
        let fs = match (has_pixel, fields.next()) {
            (false, Some("-")) => None,
            (true, Some(field)) => {
                let (hash, facts) = field.split_once(':').ok_or_else(invalid)?;
                let hash = hex_id(hash).ok_or_else(invalid)?;
                let facts = u32::from_str_radix(facts, 16).ok().and_then(PsFacts::from_word).ok_or_else(invalid)?;
                Some((hash, facts))
            }
            _ => return Err(invalid()),
        };
        let ids = super::native::decode(fields.next().ok_or_else(invalid)?).map_err(ReloadError::Failed)?;
        if fields.next().is_some() || ids.iter().any(|tag| matches!(tag, NativeTag::LegacyId(..))) {
            return Err(invalid());
        }
        Ok(ModuleIndex { modules: Modules { vs_hash, fs }, ids })
    }

    pub(super) fn read(&self, id: u64, headers: Headers) -> Result<Binaries, ReloadError> {
        let read = |stage, header| {
            let leaf = self.stage_file(id, stage, "bin");
            read_store_binary(&self.dir, &leaf, &self.identity, header, id).map_err(|error| match error {
                BinaryReadError::Missing(_) => ReloadError::Missing,
                BinaryReadError::Version(found) => ReloadError::Version(found),
                BinaryReadError::Record(reason) => ReloadError::Failed(reason),
            })
        };
        let vs = read("vs", headers.vs);
        if let Err(ReloadError::Version(found)) = &vs {
            return Err(ReloadError::Version(found));
        }
        let fs = headers.fs.map(|header| read("fs", header)).transpose();
        // Either stage's older envelope vetoes the pair, even if its partner is missing.
        if let Err(ReloadError::Version(found)) = &fs {
            return Err(ReloadError::Version(found));
        }
        let (vs_rows, vs) = vs?;
        let (fs_rows, fs) = fs?.unzip();
        Ok(Binaries { vs, fs, recipes: Recipes { vs: vs_rows, fs: fs_rows } })
    }

    pub(super) fn write_pair(&self, id: u64, headers: Headers, binaries: Binaries) -> Result<(), String> {
        fs::create_dir_all(&self.dir).map_err(|e| e.to_string())?;
        let pixel = match (headers.fs, binaries.fs.as_deref(), binaries.recipes.fs.as_deref()) {
            (Some(header), Some(fs), Some(rows)) => Some((header, fs, rows)),
            (None, None, None) => None,
            _ => return Err("recipe_missing".into()),
        };
        write_binary(&self.binary_path(id, "vs")?, &self.identity, headers.vs, id, &binaries.recipes.vs, &binaries.vs)?;
        if let Some((header, fs, rows)) = pixel {
            write_binary(&self.binary_path(id, "fs")?, &self.identity, header, id, rows, fs)?;
        }
        Ok(())
    }

    pub(super) fn publish_identity(&self) -> Result<(), String> {
        let path = child(&self.dir, "identity.txt")?;
        atomic_write(&path, self.identity.as_bytes()).map_err(|e| e.to_string())
    }

    pub(super) fn lock_writer(&self) -> Result<fs::File, String> {
        use std::os::windows::io::AsRawHandle;
        use windows_sys::Win32::Storage::FileSystem::{LOCKFILE_EXCLUSIVE_LOCK, LOCKFILE_FAIL_IMMEDIATELY, LockFileEx};
        use windows_sys::Win32::System::IO::OVERLAPPED;

        fs::create_dir_all(&self.dir).map_err(|e| e.to_string())?;
        let path = child(&self.dir, "writer.lock")?;
        let file = fs::OpenOptions::new().write(true).create(true).truncate(false).open(path).map_err(|e| e.to_string())?;
        let mut offset: OVERLAPPED = unsafe { std::mem::zeroed() };
        let flags = LOCKFILE_EXCLUSIVE_LOCK | LOCKFILE_FAIL_IMMEDIATELY;
        if unsafe { LockFileEx(file.as_raw_handle(), flags, 0, 1, 0, &mut offset) } == 0 {
            return Err(io::Error::last_os_error().to_string());
        }
        // Windows releases the lock when this handle closes, including on exit.
        Ok(file)
    }

    fn repair_marker(&self, pair: u64) -> Result<PathBuf, String> {
        let driver = checksum(self.identity.as_bytes());
        // A repair marker from the previous binary envelope cannot satisfy this load.
        child(&self.dir, format!("repair-b005-{driver:016x}-{pair:016x}.txt"))
    }
}

#[derive(Debug)]
pub(super) enum ReloadError {
    Missing,
    Version(&'static str),
    Incompatible,
    Vulkan(vk::Result),
    ShaderModule(&'static str),
    Failed(String),
}

impl ReloadError {
    pub(super) fn result(&self) -> String {
        match self {
            Self::Missing => "failed:missing".into(),
            Self::Version(_) => "failed:binary_version".into(),
            Self::Incompatible => "incompatible".into(),
            Self::Vulkan(rc) => format!("failed:{}", rc.as_raw()),
            Self::ShaderModule(name) => format!("failed:{name}"),
            Self::Failed(_) => "failed:record".into(),
        }
    }

    fn needs_repair(&self) -> bool {
        matches!(self, Self::Missing | Self::Incompatible)
    }
}

fn shader_error(error: vk::Result) -> ReloadError {
    if error == vk::Result::INCOMPATIBLE_SHADER_BINARY_EXT {
        ReloadError::Incompatible
    } else {
        ReloadError::Vulkan(error)
    }
}

pub(super) struct Attempt<T> {
    pub result: Result<(T, Recipes), ReloadError>,
    pub read_us: u128,
    pub create_us: u128,
}

pub(super) fn attempt<T>(
    folder: &Folder, id: u64, headers: Headers,
    offer: Option<&crate::gpu::offer::Offer>,
    validate: impl FnOnce(&Binaries) -> Result<(), String>,
    load: impl FnOnce(&Binaries) -> Result<(T, u128), (vk::Result, u128)>,
) -> Attempt<T> {
    attempt_rebuilding(folder, id, headers, offer, validate, load, None::<fn() -> Result<T, ReloadError>>)
}

pub(super) fn attempt_rebuilding<T>(
    folder: &Folder, id: u64, headers: Headers,
    offer: Option<&crate::gpu::offer::Offer>,
    validate: impl FnOnce(&Binaries) -> Result<(), String>,
    load: impl FnOnce(&Binaries) -> Result<(T, u128), (vk::Result, u128)>,
    rebuild: Option<impl FnOnce() -> Result<T, ReloadError>>,
) -> Attempt<T> {
    let read = Instant::now();
    let binaries = folder.read(id, headers).and_then(|binaries| {
        validate(&binaries).map_err(ReloadError::Failed)?;
        if let Some(offer) = offer {
            folder.check_module(id, "vs", headers.vs.spirv_hash, offer).map_err(ReloadError::ShaderModule)?;
            if let Some(fs) = headers.fs {
                folder.check_module(id, "fs", fs.spirv_hash, offer).map_err(ReloadError::ShaderModule)?;
            }
        }
        Ok(binaries)
    });
    let read_us = read.elapsed().as_micros();
    let mut create_us = 0;
    let result = binaries.and_then(|binaries| {
        match load(&binaries) {
            Ok((objects, us)) => {
                create_us = us;
                Ok((objects, binaries.recipes))
            }
            Err((error, us)) => {
                create_us = us;
                // Vulkan, Binary Shader Compatibility: this result means "the provided
                // binary shader code is not compatible with the device." Other failures stand.
                if error == vk::Result::INCOMPATIBLE_SHADER_BINARY_EXT && let Some(rebuild) = rebuild {
                    let start = Instant::now();
                    let rebuilt = rebuild().map(|objects| (objects, binaries.recipes));
                    create_us += start.elapsed().as_micros();
                    rebuilt
                } else {
                    Err(shader_error(error))
                }
            }
        }
    });
    Attempt { result, read_us, create_us }
}

pub(super) fn rebuild_graphics<T>(
    folder: &Folder, id: u64, headers: Headers, offer: Option<&crate::gpu::offer::Offer>,
    create: impl FnOnce(&[u32], Option<&[u32]>) -> Result<T, vk::Result>,
) -> Result<T, ReloadError> {
    let stage = |name, header: super::BinaryHeader| {
        let words = folder.spirv_words(id, name, header.spirv_hash, offer).map_err(ReloadError::ShaderModule)?;
        spirv_code::float_check(&words).map_err(ReloadError::ShaderModule)?;
        Ok(words)
    };
    let vs = stage("vs", headers.vs)?;
    let fs = headers.fs.map(|header| stage("fs", header)).transpose()?;
    create(&vs, fs.as_deref()).map_err(|error| {
        crate::warn!("native shader SPIR-V rebuild failed for {id:016x}: {error:?}");
        ReloadError::ShaderModule("shader_store_spirv_rebuild_failed")
    })
}

fn hex_id(text: &str) -> Option<u64> {
    (text.len() == 16).then(|| u64::from_str_radix(text, 16).ok()).flatten()
}

pub(super) type Programs = Vec<(PairRow, Program)>;

pub(super) fn read_program(input: &Path, row: &PairRow) -> Result<Program, String> {
    canonical_row(Program::read(input, row.id)?, row)
}

fn canonical_row(program: Program, row: &PairRow) -> Result<Program, String> {
    validate_row(&program, row)?;
    canonical_program(program)
}

pub(super) fn validate_row(program: &Program, row: &PairRow) -> Result<(), String> {
    if program.vs.id() != row.vs || program.ps.as_ref().map(super::StageRecord::id) != row.ps {
        return Err("program stages differ from the manifest".into());
    }
    // Compare the original k1 annotations first. Projection would hide disagreements.
    if !row.store_ids.is_subset(&program.store_ids) {
        return Err("program shader store ids differ from the manifest".into());
    }
    Ok(())
}

/// SPI_PS_INPUT_CNTL_n.CYL_WRAP (bits 13 to 16).
const CYL_WRAP_BITS: u32 = 0xF << 13;

/// The pixel inputs of a registered pair. Where the saved semantic arrays exist (record P004),
/// the game's own interpolant-mapping rule over them gives the inputs, and the registered
/// SPI_PS_INPUT_CNTL pairs that are present must equal its raw controls exactly (FP16 bits included);
/// an absent pair is not compared, a malformed set (duplicated pairs, a pair past the count, more
/// than 32) refuses as differing. Without the arrays,
/// the registered pairs alone are used; neither refuses by name.
pub(super) fn pixel_input_controls(vs: &[u8], ps: &[u8]) -> Result<Vec<rdna::translate::PsInput>, String> {
    pixel_input_controls_with_words(vs, ps, crate::gpu::offer_mesh::is_enabled()).map(|(inputs, _)| inputs)
}

/// `pixel_input_controls` with the control word of each input as well: the game's mapping rule's own control where the saved
/// arrays exist, else the registered pair (`None`: that pair is absent). Its DEFAULT_VAL (bits 9:8) is the constant an input takes
/// where the vertex stage does not export the parameter it reads (`linked_pixel_controls`).
fn pixel_input_controls_with_words(vs: &[u8], ps: &[u8], mesh_offered: bool) -> Result<(Vec<rdna::translate::PsInput>, Vec<Option<u32>>), String> {
    use super::super::store_id::{recorded_primitive_input_defaults_with, recorded_ps_in_control, recorded_vs_out_config};
    use crate::gpu::native_frame::stagedecode::{pixel_primitive_input_count, primitive_export_count, PRIM_INTERP_PRODUCER_UNSUPPORTED};
    let producer = primitive_tail_producer(vs, ps, mesh_offered);
    recorded_primitive_input_defaults_with(ps, producer)?;
    if !producer && recorded_ps_in_control(ps).is_some_and(|control| pixel_primitive_input_count(control) != 0)
        && recorded_vs_out_config(vs).is_none_or(|out| primitive_export_count(out) != 0)
    {
        return Err(PRIM_INTERP_PRODUCER_UNSUPPORTED.into());
    }
    match declared_pixel_controls(vs, ps, producer) {
        // A tail with a producer is linked by the semantic words alone: a pair whose arrays were not saved has no way to say which parameter feeds an input.
        None if producer => Err(PRIM_INTERP_PRODUCER_UNSUPPORTED.into()),
        Some(None) => Err(PIXEL_INPUT_CONTROL.into()),
        Some(Some((inputs, raw))) => match recorded_ps_input_raw_controls(ps) {
            Err(()) => Err(PIXEL_INPUT_DIFFERS.into()),
            // An absent pair is not compared; every present one must equal the rule's control.
            // (CYL_WRAP, bits 13 to 16, is a word of the stage's own, `canonical_plain`: the rule's control does not carry it.)
            Ok(Some(registered)) if registered.len() != raw.len()
                || registered.iter().zip(&raw).any(|(registered, raw)| registered.is_some_and(|r| (r ^ *raw) & !CYL_WRAP_BITS != 0)) =>
                Err(PIXEL_INPUT_DIFFERS.into()),
            Ok(_) => Ok((inputs, raw.into_iter().map(Some).collect())),
        },
        None => {
            let inputs = recorded_ps_input_controls(ps).ok_or_else(|| String::from(PIXEL_INPUT_CONTROL))?;
            let words = recorded_ps_input_raw_controls(ps).ok().flatten().unwrap_or_default();
            Ok((inputs, words))
        }
    }
}

/// N22-PS4: whether the pair's per-primitive tail has a producer this device runs (`stagedecode::primitive_inputs_have_producer`): the pixel stage has
/// a tail, the vertex stage is a geometry stage (header stage byte 6, the mesh form `rdna::translate::meshgs`: the only form with a per-primitive output,
/// `PerPrimitiveEXT`), it registers SPI_VS_OUT_CONFIG with a nonzero PRIM_EXPORT_COUNT, and the device offers the mesh stage (`mesh_offered`: the device's
/// `offer_mesh::is_enabled`, a test's made-up report). Anything else keeps the old rule (the constant default tail, or `prim_interp_producer_unsupported`).
fn primitive_tail_producer(vs: &[u8], ps: &[u8], mesh_offered: bool) -> bool {
    use super::super::store_id::{recorded_ps_in_control, recorded_vs_out_config};
    use crate::gpu::native_frame::stagedecode::{pixel_primitive_input_count, primitive_export_count, primitive_inputs_have_producer};
    vs.get(0x1a) == Some(&6)
        && recorded_ps_in_control(ps).is_some_and(|control| pixel_primitive_input_count(control) != 0)
        && recorded_vs_out_config(vs).is_some_and(|out| primitive_export_count(out) != 0 && primitive_inputs_have_producer(mesh_offered, primitive_export_count(out), false))
}

fn declared_pixel_controls(vs: &[u8], ps: &[u8], producer: bool) -> Option<Option<(Vec<rdna::translate::PsInput>, Vec<u32>)>> {
    use super::super::store_id::recorded_ps_in_control;
    use crate::gpu::native_frame::stagedecode::{pixel_input_total, pixel_primitive_input_count, primitive_input_default, ps_input_of};
    let outputs = pre_raster_semantics(vs)?;
    let inputs = recorded_semantics(ps)?;
    Some((|| {
        let config = recorded_ps_in_control(ps)?;
        if pixel_input_total(config) as usize != inputs.len() || inputs.len() > 32 {
            return None;
        }
        let vertex_count = inputs.len().checked_sub(pixel_primitive_input_count(config) as usize)?;
        let mut declared = Vec::with_capacity(inputs.len());
        // With a producer the tail is read by its semantic as the head is (the producer is the vertex stage's primitive parameter of that semantic).
        let by_semantic = if producer { inputs.len() } else { vertex_count };
        for &word in &inputs[..by_semantic] {
            let producer = outputs.iter().copied().find(|&out| out & 0xff == word & 0xff);
            let control = crate::hle::libs::agc::ps_input_cntl(word, producer);
            if control & !0x73f != 0 {
                return None;
            }
            let input = if producer.is_some() {
                ps_input_of(control)?
            } else {
                rdna::translate::PsInput { param: 0, flat: control & 0x400 != 0, default: Some(((control >> 8) & 3) as u8) }
            };
            declared.push((input, control));
        }
        if by_semantic != inputs.len() {
            let raw = recorded_ps_input_raw_controls(ps).ok()??;
            for &control in raw.get(vertex_count..inputs.len())? {
                let control = control.filter(|&word| primitive_input_default(word))?;
                declared.push((ps_input_of(control)?, control));
            }
        }
        Some(declared.into_iter().unzip())
    })())
}

/// The file reader also carries the two shipped geometry programs' output
/// declarations. They use the same array layout as the vertex programs.
fn pre_raster_semantics(header: &[u8]) -> Option<Vec<u32>> {
    if header.get(0x1a) != Some(&6) {
        return recorded_semantics(header);
    }
    let count = usize::from(u16::from_le_bytes(header.get(0x16..0x18)?.try_into().ok()?));
    let pairs = usize::from(*header.get(0x1b)?) + usize::from(*header.get(0x1c)?);
    let words = header.get(0x1e + 8 * pairs..)?;
    (words.len() == 4 * count).then(|| words.chunks_exact(4).map(|word| u32::from_le_bytes(word.try_into().unwrap())).collect())
}

/// Take only parameter exports that actually appear in the program, with an
/// enabled component. A semantic word alone cannot supply a pixel attribute.
fn exported_parameters(code: &[rdna::Inst]) -> u32 {
    code.iter().filter(|i| i.enc == rdna::Enc::Exp && i.exp_en() != 0 && (32..64).contains(&i.exp_target()))
        .fold(0, |mask, export| mask | (1 << (export.exp_target() - 32)))
}

pub(crate) fn linked_pixel_controls(
    vs: &[u8], ps: &[u8], vertex: &[rdna::Inst], pixel: &[rdna::Inst], locations: u32,
) -> Result<(Vec<(u8, u8)>, Vec<rdna::translate::PsInput>), String> {
    linked_pixel_controls_with(vs, ps, vertex, pixel, locations, crate::gpu::offer_mesh::is_enabled())
}

/// `linked_pixel_controls` on a device that offers the mesh stage or not (`mesh_offered`: the device's `offer_mesh::is_enabled`, a test's made-up report).
/// Where the pair's per-primitive tail has a producer (`primitive_tail_producer`) the tail inputs the pixel code reads are marked per primitive
/// (`semantic::mark_primitive_inputs`): the vertex stage's list then has `PRIMITIVE_PARAM` on the parameter each feeds, and the pair's keys carry the marks.
pub(crate) fn linked_pixel_controls_with(
    vs: &[u8], ps: &[u8], vertex: &[rdna::Inst], pixel: &[rdna::Inst], locations: u32, mesh_offered: bool,
) -> Result<(Vec<(u8, u8)>, Vec<rdna::translate::PsInput>), String> {
    use crate::gpu::native_frame::stagedecode::{InputForm, PS_VERTEX_INPUT_COUNT_MASK, pixel_attributes_read, pixel_input_form};
    use rdna::translate::semantic;
    let producer = primitive_tail_producer(vs, ps, mesh_offered);
    let (mut inputs, words) = pixel_input_controls_with_words(vs, ps, mesh_offered)?;
    let read = pixel_attributes_read(pixel);
    // The constant of an input whose parameter the vertex stage does not export: DEFAULT_VAL of the input's own control word (the
    // game's value for it), for a plain parameter input of any semantic and for a passthrough input (L13g: the passthrough form reads the parameter's
    // per-vertex values, and a parameter nothing writes holds none, so the input is the constant its DEFAULT_VAL says, as a parameter input's is; RADV
    // writes the passthrough of an unwritten slot as `OFFSET(0x20) | DEFAULT_VAL` the same way, `radv_precompute_vgt_ps_inputs`). A constant form
    // names its own and is never absent.
    let absent: Vec<Option<u8>> = words.iter()
        .map(|word| word.filter(|&control| matches!(pixel_input_form(control), Some(InputForm::Parameter | InputForm::Passthrough { .. })))
            .map(|control| ((control >> 8) & 3) as u8))
        .collect();
    let linked = if let (Some(outputs), Some(_)) = (pre_raster_semantics(vs), recorded_semantics(ps)) {
        let declared = outputs.iter().fold(0, |mask, word| mask | (1 << ((word >> 8) & 31)));
        let mut linked = semantic::linked_inputs(&mut inputs, read.as_ref(), &absent, declared & exported_parameters(vertex), locations)?;
        if producer {
            let tail = super::super::store_id::recorded_ps_in_control(ps).map_or(inputs.len(), |control| (control & PS_VERTEX_INPUT_COUNT_MASK) as usize);
            let consumed = |i: usize| read.as_ref().is_none_or(|attrs| attrs.contains(&(i as u32)));
            semantic::mark_primitive_inputs(&mut linked, &mut inputs, tail, &consumed)?;
        }
        linked
    } else {
        if read.as_ref().is_some_and(|attrs| attrs.last().is_some_and(|&i| i as usize >= inputs.len())) {
            return Err(PIXEL_INPUT_CONTROL.into());
        }
        let exports = exported_parameters(vertex);
        for (i, input) in inputs.iter_mut().enumerate() {
            if input.constant().is_some() || read.as_ref().is_some_and(|attrs| !attrs.contains(&(i as u32))) {
                continue;
            }
            // An input whose parameter no export writes is the constant of its DEFAULT_VAL and takes no Location, whatever its parameter
            // number is (the raw interface's Location limit is for the parameters the vertex stage does write).
            if exports >> input.param & 1 == 0 {
                let Some(&Some(default)) = absent.get(i) else { return Err(semantic::ABSENT.into()) };
                *input = rdna::translate::PsInput { param: 0, flat: input.flat, default: Some(default) };
                continue;
            }
            if u32::from(input.param) >= locations {
                return Err(semantic::OVER_LOCATIONS.into());
            }
        }
        Vec::new()
    };
    Ok((linked, inputs))
}

/// Check the interpolants with live controls before deriving a store key.
/// A missing producer is a default only if the actual draw selects it.
pub(crate) fn check_draw_interface(
    vs: &[u8], ps: &[u8], read: Option<&std::collections::BTreeSet<u32>>, count: u32,
    control_at: impl Fn(u32) -> u32,
) -> Result<(), &'static str> {
    use crate::gpu::native_frame::stagedecode::{PS_INPUT_CNTL_NO_EFFECT, pixel_input_dup_inert, pixel_primitive_input_count};
    let producer = primitive_tail_producer(vs, ps, crate::gpu::offer_mesh::is_enabled());
    let Some(declared) = declared_pixel_controls(vs, ps, producer) else { return Ok(()) };
    let (inputs, raw) = declared.ok_or(PIXEL_INPUT_CONTROL)?;
    // The parameters the vertex stage's own words declare, and where the per-primitive inputs start (they keep their own rule).
    let written = pre_raster_semantics(vs).map_or(u32::MAX, |outputs| outputs.iter().fold(0, |mask, word| mask | (1 << ((word >> 8) & 31))));
    let vertex_inputs = super::super::store_id::recorded_ps_in_control(ps)
        .map_or(inputs.len(), |control| inputs.len().saturating_sub(pixel_primitive_input_count(control) as usize));
    if count > 32 || read.is_some_and(|read| read.last().is_some_and(|&i| i as usize >= inputs.len())) {
        return Err(PIXEL_INPUT_CONTROL);
    }
    for (i, (&input, &expected)) in inputs.iter().zip(&raw).enumerate() {
        if read.is_some_and(|attrs| !attrs.contains(&(i as u32))) {
            continue;
        }
        if i as u32 >= count {
            return Err(PIXEL_INPUT_CONTROL);
        }
        let actual = control_at(i as u32);
        // CYL_WRAP is tracked separately in the stage spec. The default bits
        // are inert for an input that actually reads a parameter slot.
        // An input the game's mapping gives no producer (the constant of its DEFAULT_VAL) that the draw's control reads as a plain
        // parameter no word of the vertex stage declares has the same constant: the parameter holds no value the game's vertex
        // stage wrote, and the one field that differs is OFFSET. DEFAULT_VAL, FLAT_SHADE and the rest still must agree.
        let undeclared = i < vertex_inputs && input.constant().is_some() && rdna::translate::semantic::reads_undeclared_parameter(actual, written);
        // ATTR0_VALID and ATTR1_VALID of a word where neither is a 16-bit input are inert (`fromsave::record_control`).
        let ignore = CYL_WRAP_BITS | PS_INPUT_CNTL_NO_EFFECT | pixel_input_dup_inert(actual) | if (actual | expected) >> 19 & 1 == 0 { 3 << 24 } else { 0 }
            | if input.constant().is_none() { 3 << 8 } else { 0 }
            | if undeclared { 0x3f } else { 0 };
        if (actual ^ expected) & !ignore != 0 {
            return Err(if input.constant().is_some() { rdna::translate::semantic::ABSENT } else { PIXEL_INPUT_DIFFERS });
        }
    }
    Ok(())
}

static BINDLESS_RECORDS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The store this process builds or reads holds bindless programs (`Spec::bindless`: images and samplers are elements of
/// the bindless set, `native_frame::bindless`): every canonical record is of that form. Set once, from the name of the
/// store's root folder (`bindless-*`, see `shared::bindless_root`), before any record is made canonical.
pub(crate) fn set_bindless_records(on: bool) {
    BINDLESS_RECORDS.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Whether this process builds or reads a store of bindless programs (`set_bindless_records`).
pub(crate) fn bindless_records() -> bool {
    BINDLESS_RECORDS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Makes a canonical record's layout the one its bindless translation has: the program's own set holds no image or
/// sampler descriptor (`layout::layout`), and the stored translation check compares the same.
pub(super) fn bindless_layout(program: &mut Program) -> Result<(), String> {
    if !program.vs.key_spec()?.bindless {
        return Ok(());
    }
    let translate = |p: &super::StageRecord| crate::gpu::shaders::translate_native_code_unkept(&p.code, p.code_hash, p.key_spec()?);
    let vs = translate(&program.vs)?;
    let ps = program.ps.as_ref().map(translate).transpose()?;
    (program.flags, program.sgpr_pc, program.bindings) = super::layout::layout(&vs, ps.as_ref(), program.push);
    Ok(())
}

pub(super) fn canonical_program(program: Program) -> Result<Program, String> {
    canonical_program_with(program, crate::gpu::offer_modes::current())
}

/// `canonical_program` under the modes of a device (the device's: `offer_modes::current`; a test's: a made-up report's).
pub(super) fn canonical_program_with(program: Program, modes: &crate::gpu::offer_modes::Modes) -> Result<Program, String> {
    let mut program = canonical_plain(program, modes)?;
    if BINDLESS_RECORDS.load(std::sync::atomic::Ordering::Relaxed) {
        for stage in std::iter::once(&mut program.vs).chain(program.ps.as_mut()) {
            let mut spec = stage.key_spec()?;
            spec.bindless = true;
            stage.spec = spec.to_words();
        }
    }
    Ok(program)
}

/// Return the stable name used by the native draw and the shader store.
pub(super) fn pixel_order_refusal(reason: &str) -> Option<&'static str> {
    use crate::gpu::native_frame::targets::refusal as ps;
    match reason {
        ps::DB_SHADER_ORDER_UNMODELED => Some(ps::DB_SHADER_ORDER_UNMODELED),
        ps::POPS_OVERLAP_SAMPLES_RESERVED => Some(ps::POPS_OVERLAP_SAMPLES_RESERVED),
        ps::PS_OVERLAP_ORDER_UNOFFERED => Some(ps::PS_OVERLAP_ORDER_UNOFFERED),
        _ => None,
    }
}

/// Preserve register and capability refusals in both the whole-game build and the live lookup.
pub(super) fn canonical_refusal(reason: String) -> &'static str {
    use crate::gpu::native_frame::stagedecode::{PRIM_INTERP_CONTROL_UNRECORDED, PRIM_INTERP_PRODUCER_UNSUPPORTED, PS_IN_CONTROL_COUNT};
    match reason.as_str() {
        PRIM_INTERP_CONTROL_UNRECORDED => PRIM_INTERP_CONTROL_UNRECORDED,
        PRIM_INTERP_PRODUCER_UNSUPPORTED => PRIM_INTERP_PRODUCER_UNSUPPORTED,
        PS_IN_CONTROL_COUNT => PS_IN_CONTROL_COUNT,
        PIXEL_INPUT_CONTROL => PIXEL_INPUT_CONTROL,
        rdna::translate::semantic::ABSENT => rdna::translate::semantic::ABSENT,
        rdna::translate::semantic::OVER_LOCATIONS => rdna::translate::semantic::OVER_LOCATIONS,
        "pixel_header" => "pixel_header",
        _ => pixel_order_refusal(&reason).unwrap_or("annotation_differs"),
    }
}

fn canonical_plain(mut program: Program, modes: &crate::gpu::offer_modes::Modes) -> Result<Program, String> {
    program.vs.original_modules.push((program.vs.spec.clone(), program.vs.spirv_hash));
    if let Some(ps) = &mut program.ps {
        ps.original_modules.push((ps.spec.clone(), ps.spirv_hash));
    }
    let pixel = program.ps.as_ref().map(|ps| {
        let (inputs, shader) = super::super::store_id::recorded_pixel_inputs_with_control(&ps.header).ok_or("pixel_header")?;
        let pops = crate::gpu::native_frame::targets::pops_form(shader, modes.pixel_interlock)?;
        Ok::<_, &'static str>((inputs, shader, pops))
    }).transpose()?;
    let mut vertex = None;
    for id in program.store_ids.iter().filter_map(|tag| tag.formed()) {
        if id.spec.pixel != pixel.map(|(inputs, _, _)| inputs) || vertex.is_some_and(|vs| vs != id.spec.vertex) {
            return Err("shader store id disagrees with recorded stage inputs".into());
        }
        vertex = Some(id.spec.vertex);
    }
    program.store_ids = program.store_ids.into_iter().map(NativeTag::projected).collect();
    let vertex_code = decode_stored_stage(&program.vs.code)?;
    let ps_code = program.ps.as_ref().map(|ps| decode_stored_stage(&ps.code)).transpose()?;
    let (out_semantics, ps_inputs) = if let Some((ps, code)) = program.ps.as_ref().zip(ps_code.as_deref()) {
        let locations = runtime_vk::try_ctx().map_or(rdna::translate::semantic::SEMANTIC_LOCATIONS, |device| {
            device.limits.max_vertex_output_components.min(device.limits.max_fragment_input_components) / 4
        });
        linked_pixel_controls(&program.vs.header, &ps.header, &vertex_code, code, locations)?
    } else {
        (Vec::new(), Vec::new())
    };
    if let Some(inputs) = vertex {
        let mut spec = program.vs.key_spec()?;
        spec.wave64 = inputs.wave64;
        spec.base_instance_sgpr = inputs.instance_location.map(|slot| 8 + u16::from(slot));
        program.vs.spec = spec.to_words();
    }
    // The one form of the vertex stage, whether or not its record names the stage's inputs (`stagedecode`).
    {
        let mut spec = program.vs.key_spec()?;
        crate::gpu::native_frame::stagedecode::one_form_recorded_insts(&vertex_code, &mut spec, true, modes, recorded_vs_out(&program.vs.header))?;
        spec.out_semantics = out_semantics;
        program.vs.spec = spec.to_words();
    }
    if let Some(((stage, (inputs, shader, pops)), code)) = program.ps.as_mut().zip(pixel).zip(ps_code) {
        let mut spec = stage.key_spec()?;
        spec.wave64 = inputs.wave64;
        spec.ps_input_addr = inputs.input_addr;
        spec.ps_inputs = ps_inputs;
        if code.iter().any(|inst| inst.enc == rdna::Enc::Vintrp && inst.intrp_attr() as usize >= spec.ps_inputs.len()) {
            return Err(PIXEL_INPUT_CONTROL.into());
        }
        crate::gpu::native_frame::stagedecode::one_form_recorded_insts(&code, &mut spec, false, modes, None)?;
        spec.early_tests = inputs.early_tests;
        spec.early_ok = false;
        // The order of the tests against a program that writes memory (`targets::tests_declare_of`): from the header's own DB_SHADER_CONTROL,
        // as the stage decode makes it from the draw's, on this device's offer (the modes' digest is in the store's key).
        spec.tests_declare = crate::gpu::native_frame::targets::tests_declare_of(shader, rdna::translate::writes_memory(&code), modes.early_and_late);
        spec.pops_interlock = pops == crate::gpu::native_frame::targets::PopsForm::Interlock;
        // The stencil export (DB_SHADER_CONTROL bits 1 and 2, kept in `export_control`) is kept or dropped by the device's offer alone: the
        // live decode (`stagedecode::pixel_spec`) makes the same decision from the same word, so the store's key and the live key agree and
        // a program has one module on a device (`Modes::drops_stencil_export`).
        spec.stencil_dropped = modes.drops_stencil_export(u32::from(inputs.export_control));
        // (The LOD feedback of the fixed layout is `one_form_recorded_spec`'s: `Spec::lod_stats` where the code and the device have it. The old
        // core's LOD-statistics binding is not admitted: `lod_lean` stays off.)
        spec.lod_lean = false;
        // The one form: the export formats of the stage's record, each slot's class the program's own (`mrt_export_classes`).
        spec.mrt = std::array::from_fn(|slot| MrtSpec { export_format: ((inputs.export_formats >> (4 * slot)) & 0xf) as u8, class: 0, swz: 0 });
        crate::gpu::native_frame::stagedecode::one_form_mrt(&mut spec.mrt, &code);
        stage.spec = spec.to_words();
    }
    Ok(program)
}

fn decode_stored_stage(words: &[u32]) -> Result<Vec<rdna::Inst>, String> {
    rdna::decode_native_program(words).map_err(|error| format!("decode stored code: {}", error.0))
}

pub(super) fn coalesce(programs: Programs) -> Result<Programs, String> {
    use std::collections::{BTreeMap, btree_map::Entry};

    let mut by_pair = BTreeMap::<u64, (PairRow, Program)>::new();
    let mut by_store_id = BTreeMap::new();
    for (row, mut program) in programs {
        let id = program.id();
        for store_id in program.store_ids.iter().filter_map(|tag| tag.formed()) {
            if by_store_id.insert(store_id, id).is_some_and(|other| other != id) {
                return Err(format!("conflicting program records for {}", NativeTag::Id(store_id)));
            }
        }
        match by_pair.entry(id) {
            Entry::Vacant(entry) => { entry.insert((row, program)); }
            Entry::Occupied(mut entry) => {
                let (saved_row, saved) = entry.get_mut();
                let same_stage = |a: &super::StageRecord, b: &super::StageRecord| {
                    a.header == b.header && a.code == b.code && a.code_hash == b.code_hash
                        && a.spec == b.spec && a.write_bits == b.write_bits
                };
                let same_ps = match (&program.ps, &saved.ps) {
                    (Some(a), Some(b)) => same_stage(a, b),
                    (None, None) => true,
                    _ => false,
                };
                if saved.flags != program.flags || saved.push != program.push || saved.sgpr_pc != program.sgpr_pc
                    || saved.bindings != program.bindings || !same_stage(&saved.vs, &program.vs) || !same_ps
                {
                    return Err(format!("conflicting canonical program records for {id:016x}"));
                }
                let merge = |saved: &mut super::StageRecord, other: &mut super::StageRecord| {
                    for original in other.original_modules.drain(..) {
                        if !saved.original_modules.contains(&original) {
                            saved.original_modules.push(original);
                        }
                    }
                };
                merge(&mut saved.vs, &mut program.vs);
                if let Some((a, b)) = saved.ps.as_mut().zip(program.ps.as_mut()) { merge(a, b); }
                saved_row.store_ids.extend(row.store_ids);
                saved.store_ids.extend(program.store_ids);
                if saved.store_ids.len() > super::native::MAX_NATIVE_TAGS {
                    return Err("coalesced shader store id limit reached".into());
                }
            }
        }
    }
    Ok(by_pair.into_values().collect())
}

pub(super) type CaptureIds = std::collections::BTreeMap<u64, Vec<u64>>;

fn load_programs(input: &Path, family: Family, reload: Option<&Folder>) -> Result<(Programs, CaptureIds), String> {
    let manifest = Manifest::read(input)?;
    let extra = Manifest::read_misses(input)?;
    load_programs_with(
        input, &manifest, &extra, family, reload,
        &mut |line| println!("{line}"),
        &mut |id, reason| eprintln!("A7 PROGRAM_REFUSED prog={id:016x} reason={reason}"),
    )
}

/// `load_programs` over manifests the caller already read. `say` gets the PROGRAMS row; `refused` each
/// pair the build refuses, by capture id and reason.
pub(super) fn load_programs_with(
    input: &Path, manifest: &Manifest, extra: &Manifest, family: Family, reload: Option<&Folder>,
    say: &mut dyn FnMut(&str), refused: &mut dyn FnMut(u64, &str),
) -> Result<(Programs, CaptureIds), String> {
    let original = manifest.complete(family)?;
    let mut selected = std::collections::BTreeMap::new();
    for row in extra.pairs.get(&family).into_iter().flatten().chain(original) {
        let joined = selected.entry(row.id).or_insert_with(|| row.clone());
        if (joined.vs, joined.ps) != (row.vs, row.ps) {
            return Err("manifest has conflicting stages for a pair ID".into());
        }
        joined.store_ids.extend(row.store_ids.iter().copied());
    }
    let rows: Vec<_> = selected.into_values().collect();
    let mut good = Vec::with_capacity(rows.len());
    let mut missing = Vec::new();
    let mut stopped = false;
    for row in &rows {
        let result = match reload {
            Some(folder) => folder.read_capture(input, row.id, row.ps.is_some())
                .and_then(|program| canonical_row(program, row).map_err(ReloadError::Failed)),
            None => read_program(input, row).map_err(ReloadError::Failed),
        };
        match result {
            Ok(program) => good.push((row.clone(), program)),
            Err(ReloadError::Version(found)) => return Err(super::startup::version_warning(row.id, found)),
            Err(ReloadError::Failed(reason)) => {
                refused(row.id, &reason);
                missing.push(format!("{:016x}", row.id));
                stopped |= refusal_stops_build(&reason);
            }
            Err(error) => return Err(error.result()),
        }
    }
    let missing_ids = if missing.is_empty() { "-".into() } else { missing.join(",") };
    let mut ids = std::collections::BTreeSet::new();
    let mut unformed = 0;
    for (row, _) in &good {
        let mut formed = false;
        for &tag in &row.store_ids {
            if let Some(id) = tag.formed() {
                ids.insert(id);
                formed = true;
            }
        }
        unformed += usize::from(!formed);
    }
    let line = format!("A7 PROGRAMS expected={} found={} missing={missing_ids} store_ids={} unformed={unformed}",
        rows.len(), good.len(), ids.len());
    say(&line);
    if stopped || good.is_empty() {
        return Err(line);
    }
    let mut captures = CaptureIds::new();
    for (row, program) in &good {
        captures.entry(program.id()).or_default().push(row.id);
    }
    Ok((coalesce(good)?, captures))
}

/// Whether a pair the offline build refuses stops the whole build. A pair without its pixel
/// input controls is a named refusal: its PROGRAM_REFUSED row and the PROGRAMS missing= field
/// record it, and the other pairs still build, as the runtime loader does. Any other reason stops.
fn refusal_stops_build(reason: &str) -> bool {
    reason != PIXEL_INPUT_CONTROL
}

fn translator_gate(switch: Option<&str>) -> Result<(), String> {
    match switch {
        Some(name) => Err(format!("translator environment switch {name} is set")),
        None => Ok(()),
    }
}

fn check_sources(
    programs: &[(PairRow, Program)], mut report: impl FnMut(&str), mut refuse: impl FnMut(&str),
    mut stop: impl FnMut(&Program, &str, &super::receipts::GraphicsBatch) -> Result<(), String>,
) -> Result<Vec<Sources>, String> {
    let mut same = 0;
    let mut differ = 0;
    let mut recipe_refused = 0;
    let mut translation_error = None;
    let mut bad_input = 0;
    let mut sources = Vec::with_capacity(programs.len());
    let mut max_rows = 0;
    for (row, program) in programs {
        let mut receipts = [None, None];
        let checked = match Sources::check_for_store(program, &mut receipts) {
            Ok(checked) => checked,
            Err(reason) => {
                refuse(&format!("A7 SOURCE_REFUSED prog={:016x} reason={reason}", row.id));
                if let Err(error) = stop(program, &reason, &receipts) {
                    refuse(&format!("A7 LOWERING_RECEIPT_REFUSED prog={:016x} reason={error}", row.id));
                }
                translation_error.get_or_insert(reason);
                continue;
            }
        };
        super::timer::add(super::timer::Phase::GfxTranslate, 1, checked.translate_ns, checked.translate_cycles);
        if checked.hashes_match { same += 1; } else { differ += 1; }
        if !checked.input_hashes_match {
            bad_input += 1;
            refuse(&format!("A7 SOURCE_REFUSED prog={:016x} reason=captured_spirv_hash_differs", row.id));
        }
        match checked.sources {
            Ok(source) => {
                let size = |rows: &[recipe::RecipeRow]| 12 + 16 * rows.len();
                let vs_bytes = size(&source.recipes.vs);
                let fs_bytes = source.recipes.fs.as_deref().map_or(0, size);
                max_rows = max_rows.max(source.recipes.vs.len()).max(source.recipes.fs.as_ref().map_or(0, Vec::len));
                report(&format!("A7 STORE_RECIPE prog={:016x} vs_bytes={vs_bytes} fs_bytes={fs_bytes}", row.id));
                report(&kinds_line(row.id, &source.recipes));
                sources.push(source);
            }
            Err(reason) => {
                recipe_refused += 1;
                refuse(&format!("A7 STORE_RECIPE_REFUSED prog={:016x} reason={reason}", row.id));
            }
        }
    }
    let line = format!("A7 SPIRV same={same} differ={differ}");
    report(&line);
    report(&format!("A7 STORE_RECIPE_CAP rows={max_rows}/{}", recipe::MAX_ROWS));
    if recipe_refused != 0 {
        let line = format!("A7 RECIPE_REFUSALS total={recipe_refused}");
        report(&line);
        return Err(line);
    }
    if let Some(reason) = translation_error {
        return Err(reason);
    }
    if bad_input != 0 {
        return Err(format!("A7 CAPTURE_SPIRV differ={bad_input}"));
    }
    Ok(sources)
}

/// The record row of a pair: each stage's mask and instruction count, and whether every stage proves
/// it makes no address store. A stage with no row of this classifier version reads as "no".
fn kinds_line(id: u64, recipes: &Recipes) -> String {
    let show = |stage: Option<Option<(StoreKinds, u32)>>| match stage {
        Some(Some((kinds, count))) => (format!("{:x}", kinds.0), count.to_string()),
        Some(None) => ("?".to_owned(), "?".to_owned()),
        None => ("-".to_owned(), "-".to_owned()),
    };
    let vs = recipe::stores(&recipes.vs);
    let fs = recipes.fs.as_deref().map(recipe::stores);
    let safe = vs.is_some_and(|(kinds, _)| kinds.no_address_stores())
        && fs.is_none_or(|stage| stage.is_some_and(|(kinds, _)| kinds.no_address_stores()));
    let ((vs_kinds, vs_count), (fs_kinds, fs_count)) = (show(Some(vs)), show(fs));
    format!("A7 STORE_KINDS prog={id:016x} vs={vs_kinds} vs_insts={vs_count} fs={fs_kinds} fs_insts={fs_count} no_address_stores={}",
        if safe { "yes" } else { "no" })
}

/// The reload's rescan: a stage's saved Stores row must equal what its program scans to now.
fn rescan_same(stage: &super::StageRecord, rows: &[recipe::RecipeRow]) -> bool {
    kinds::scan(&stage.code).is_ok_and(|(found, count)| recipe::stores(rows) == Some((found, count)))
}

/// The reload's validation of a read pair: the recipe checks, then the rescan of each stage. `tally`
/// counts pairs that match and pairs that differ. A pair that differs fails, and is not repaired.
fn reload_check(program: &Program, binaries: &Binaries, tally: &std::cell::Cell<(u32, u32)>) -> Result<(), String> {
    binaries.validate(program)?;
    let same = rescan_same(&program.vs, &binaries.recipes.vs)
        && match (&program.ps, &binaries.recipes.fs) {
            (Some(ps), Some(rows)) => rescan_same(ps, rows),
            (None, None) => true,
            _ => false,
        };
    let (ok, differ) = tally.get();
    tally.set(if same { (ok + 1, differ) } else { (ok, differ + 1) });
    same.then_some(()).ok_or_else(|| "recipe_store_kinds_differ".into())
}

/// `param:flat|smooth:default|-` per input, comma-joined; `-` for none.
fn ps_inputs_text(inputs: &[rdna::translate::PsInput]) -> String {
    if inputs.is_empty() {
        return "-".into();
    }
    inputs.iter().map(|input| format!("{}:{}:{}", input.param, if input.flat { "flat" } else { "smooth" },
        input.default.map_or("-".into(), |value| value.to_string()))).collect::<Vec<_>>().join(",")
}

fn kinds_check_line(tally: (u32, u32)) -> String {
    format!("A7 STORE_KINDS_CHECK same={} differ={}", tally.0, tally.1)
}

fn compile(
    c: &runtime_vk::Ctx, d: &Device, folder: &Folder,
    programs: &[(PairRow, Program)], measure: bool,
) -> Result<(), String> {
    compile_sink(c, d, folder, programs, measure, &mut |line| println!("{line}"), &mut |line| eprintln!("{line}"), &Program::id)
}

/// `compile` with its rows sent to the caller: `out` for the build rows, `err` for the refusals. `id_of` names
/// each program's files (the record id; the shared store names them by its key).
pub(super) fn compile_sink(
    c: &runtime_vk::Ctx, d: &Device, folder: &Folder,
    programs: &[(PairRow, Program)], measure: bool,
    out: &mut dyn FnMut(&str), err: &mut dyn FnMut(&str), id_of: &dyn Fn(&Program) -> u64,
) -> Result<(), String> {
    compile_sink_with_marker(c, d, folder, programs, measure, out, err, id_of, IdentityMarker::Write)
}

enum IdentityMarker {
    Write,
    Omit,
}

/// Build into a fresh private whole-store stage. The shared namespace owns its identity;
/// the caller publishes the finished entry with the create-only directory rename.
pub(super) fn compile_staged_pair(
    c: &runtime_vk::Ctx, d: &Device, folder: &Folder, pair: &(PairRow, Program),
    err: &mut dyn FnMut(&str),
) -> Result<(), String> {
    compile_sink_with_marker(c, d, folder, std::slice::from_ref(pair), false, &mut |_| {},
        err, &|_| pair.0.id, IdentityMarker::Omit)
}

fn compile_sink_with_marker(
    c: &runtime_vk::Ctx, d: &Device, folder: &Folder,
    programs: &[(PairRow, Program)], measure: bool,
    out: &mut dyn FnMut(&str), err: &mut dyn FnMut(&str), id_of: &dyn Fn(&Program) -> u64,
    marker: IdentityMarker,
) -> Result<(), String> {
    let cache = if !measure && programs.len() == 1 { super::reuse::build_stages(c, folder) } else { None };
    let mut staged = None;
    let mut first = |source: &Sources, program: &Program, modules: Modules| {
        let id = program.id();
        let headers = Headers::new(c, program, modules);
        // The driver's input, written for every stage (full build or reuse): the key a later build reuses by (`reuse`).
        let file_id = id_of(program);
        let inputs = vulkan::driver_inputs(c, program, headers);
        let stages = 1 + u64::from(source.fs.is_some());
        if let Some((vs, fs)) = &inputs {
            folder.write_dri(file_id, "vs", vs)?;
            if let Some(fs) = fs {
                folder.write_dri(file_id, "fs", fs)?;
            }
        }
        let local = cache.zip(inputs.as_ref()).and_then(|(cache, (vs_dri, fs_dri))| {
            let vs = super::reuse::BuildStage::new(vs_dri, headers.vs)?;
            let fs = match (fs_dri, headers.fs, &source.fs) {
                (Some(dri), Some(head), Some(words)) => Some((super::reuse::BuildStage::new(dri, head)?, dri, words)),
                (None, None, None) => None,
                _ => return None,
            };
            staged = Some((file_id, [Some(vs), fs.as_ref().map(|(key, _, _)| *key)]));
            Some((cache, (vs, vs_dri), fs))
        });
        if let (Some(reuse), Some((vs_dri, fs_dri))) = (super::reuse::source(), &inputs) {
            let span = super::timer::begin();
            let vs = reuse.graphics_payload(vs_dri, words_as_bytes(&source.vs), file_id, "vs", headers.vs);
            let fs = match (fs_dri, &source.fs) {
                (Some(dri), Some(w)) => headers.fs.and_then(|h| reuse.graphics_payload(dri, words_as_bytes(w), file_id, "fs", h)).map(Some),
                _ => Some(None),
            };
            span.end(super::timer::Phase::Reused);
            // The whole program or nothing: a program with one stage missing compiles both (`create_objects` makes them together).
            if let (Some(vs), Some(fs)) = (vs, fs) {
                // The load proof: the driver creates the objects from the binaries alone, and they are destroyed again.
                let span = super::timer::begin();
                let loaded = vulkan::load(c, d, program, headers, &vs, fs.as_deref()).map(|_| ());
                span.end(super::timer::Phase::GfxVerify);
                if loaded.is_ok() {
                    super::timer::note_payloads(false, true, stages);
                    return Ok((headers, Binaries { vs, fs, recipes: source.recipes.clone() }, 0));
                }
            }
        }
        if let Some((cache, (vs, dri), fs)) = local {
            let (vs, fs) = super::timer::time(super::timer::Phase::Reused, || {
                let vs = cache.payload(vs, dri, &source.vs);
                let fs = fs.and_then(|(stage, dri, words)| cache.payload(stage, dri, words));
                (vs, fs)
            });
            if vs.is_some() || fs.is_some() {
                let (binaries, create_us) = vulkan::prepare_reused(c, d, program, headers, source, vs, fs)?;
                return Ok((headers, binaries, create_us));
            }
        }
        let span = super::timer::begin();
        let (objects, create_us) = source.create(c, d, program, headers).map_err(|e| format!("shader create {id:016x}: {e}"))?;
        span.end(super::timer::Phase::GfxDriver);
        let span = super::timer::begin();
        let binaries = objects.binaries(&source.recipes).map_err(|e| format!("shader binary {id:016x}: {e}"))?;
        span.end_more(super::timer::Phase::GfxDriver);
        super::timer::note_payloads(false, false, stages);
        Ok((headers, binaries, create_us))
    };
    let mut again = |source: &Sources, program: &Program| {
        source.create(c, d, program, Headers::new(c, program, source.modules())).map(|(_, create_us)| create_us)
    };
    let result = compile_with_marker(folder, programs, measure, crate::gpu::offer::shader_current(),
        out, err, &mut first, &mut again, id_of, marker);
    if result.is_ok() && let Some((key, inputs)) = staged {
        super::reuse::stage_built(&folder.dir, key, inputs);
    }
    result
}

#[cfg(test)]
pub(super) fn compile_with(
    folder: &Folder, programs: &[(PairRow, Program)], measure: bool,
    offer: Option<&crate::gpu::offer::Offer>,
    out: &mut dyn FnMut(&str), err: &mut dyn FnMut(&str),
    create: &mut dyn FnMut(&Sources, &Program, Modules) -> Result<(Headers, Binaries, u128), String>,
    recreate: &mut dyn FnMut(&Sources, &Program) -> Result<u128, vk::Result>,
    id_of: &dyn Fn(&Program) -> u64,
) -> Result<(), String> {
    compile_with_marker(folder, programs, measure, offer, out, err, create, recreate, id_of,
        IdentityMarker::Write)
}

/// The compile pass with the two device calls handed in: `create` makes a pair's objects from its SPIR-V
/// and reads their binaries, `recreate` makes them again from the nonce-marked SPIR-V. Only `measure` runs
/// the second pass, so only it adds a second set of SPIR-V objects.
fn compile_with_marker(
    folder: &Folder, programs: &[(PairRow, Program)], measure: bool,
    offer: Option<&crate::gpu::offer::Offer>,
    out: &mut dyn FnMut(&str), err: &mut dyn FnMut(&str),
    create: &mut dyn FnMut(&Sources, &Program, Modules) -> Result<(Headers, Binaries, u128), String>,
    recreate: &mut dyn FnMut(&Sources, &Program) -> Result<u128, vk::Result>,
    id_of: &dyn Fn(&Program) -> u64, marker: IdentityMarker,
) -> Result<(), String> {
    let sources = check_sources(programs, |line| out(line), |line| err(line),
        |program, name, receipts| folder.write_graphics_stop(id_of(program), name, receipts))?;
    if let Some(offer) = offer {
        for ((row, _), source) in programs.iter().zip(&sources) {
            for (stage, words) in [("vs", Some(source.vs.as_slice())), ("fs", source.fs.as_deref())] {
                if let Some(missing) = words.and_then(|words| offer.module_missing(words)) {
                    let reason = format!("A7 SOURCE_REFUSED prog={:016x} stage={stage} reason={}", row.id, missing.detail());
                    err(&reason);
                    return Err(reason);
                }
            }
        }
    }
    // From the first write on, no completion record may claim this folder is whole.
    super::ready::remove_record(&folder.dir)?;
    let nonce = measure.then(spirv_code::fresh_module_nonce);
    let mut translate_total = 0;
    let mut create_total = 0;
    let mut nonce_total = 0;
    let mut sizes = Vec::with_capacity(programs.len());
    for ((row, program), source) in programs.iter().zip(&sources) {
        let id = id_of(program);
        let modules = source.modules();
        out(&format!("A7 STORE_INDEX capture={:016x} prog={id:016x} store_ids={}", row.id, super::native::encode(&program.store_ids)));
        if let Some(ps) = &program.ps {
            out(&format!("A7 PS_INPUTS capture={:016x} prog={id:016x} inputs={}", row.id, ps_inputs_text(&ps.key_spec()?.ps_inputs)));
        }
        let (headers, binaries, create_us) = create(source, program, modules)?;
        translate_total += source.translate_us;
        create_total += create_us;
        let (vs_words, ps_words) = (source.vs.len(), source.fs.as_ref().map_or(0, Vec::len));
        if measure {
            out(&format!("A7 COLD prog={id:016x} vs_words={vs_words} ps_words={ps_words} translate_us={} create_us={create_us}", source.translate_us));
        }
        sizes.push((id, binaries.vs.len(), binaries.fs.as_ref().map_or(0, Vec::len)));
        folder.write_pair(id, headers, binaries)?;
        folder.publish_modules(id, program, modules, source)?;
    }
    if let IdentityMarker::Write = marker {
        folder.publish_identity()?;
    }
    if let Some(nonce) = nonce {
        for ((row, program), mut source) in programs.iter().zip(sources) {
            source.nonce(nonce);
            nonce_total += recreate(&source, program).map_err(|e| format!("nonce shader create {:016x}: {e}", row.id))?;
        }
        out(&format!("A7 COLD total programs={} translate_us={translate_total} create_us={create_total} nonce_create_us={nonce_total}", programs.len()));
        let mut total = 0;
        for (id, vs, fs) in sizes {
            out(&format!("A7 SIZE prog={id:016x} vs_bytes={vs} fs_bytes={fs}"));
            total += vs + fs;
        }
        out(&format!("A7 SIZE total bytes={total}"));
    }
    Ok(())
}

fn repair<T>(
    folder: &Folder, candidates: Vec<T>, id: impl Fn(&T) -> u64,
    recompile: impl FnOnce(&[T]) -> Result<(), String>,
) -> Result<bool, String> {
    if candidates.is_empty() {
        return Ok(false);
    }
    let _lock = folder.lock_writer()?;
    let mut work = Vec::new();
    let mut markers = Vec::new();
    for candidate in candidates {
        let marker = folder.repair_marker(id(&candidate))?;
        match fs::symlink_metadata(&marker) {
            Ok(_) => continue,
            Err(err) if err.kind() == io::ErrorKind::NotFound => {}
            Err(err) => return Err(err.to_string()),
        }
        work.push(candidate);
        markers.push(marker);
    }
    if work.is_empty() {
        return Ok(false);
    }
    recompile(&work)?;
    for marker in markers {
        atomic_write(&marker, folder.identity.as_bytes()).map_err(|e| e.to_string())?;
    }
    Ok(true)
}

fn reload(c: &runtime_vk::Ctx, d: &Device, folder: &Folder, programs: Programs, captures: &CaptureIds) -> Result<(), String> {
    let (mut ok, mut incompatible, mut failed, mut read_total, mut create_total) = (0, 0, 0, 0, 0);
    let mut first_failure = None;
    let mut repair_programs = Vec::new();
    let tally = std::cell::Cell::new((0, 0));
    for (row, program) in programs {
        let id = program.id();
        let Attempt { result, read_us, create_us } = match folder.modules(id, &captures[&id], program.ps.is_some()) {
            Ok(index) if index.accepts(&program) => {
                let headers = Headers::new(c, &program, index.modules);
                attempt(folder, id, headers, crate::gpu::offer::shader_current(), |b| reload_check(&program, b, &tally), |binaries| {
                    vulkan::load(c, d, &program, headers, &binaries.vs, binaries.fs.as_deref())
                })
            }
            Ok(_) => Attempt { result: Err(ReloadError::Failed("shader module index annotations differ".into())), read_us: 0, create_us: 0 },
            Err(error) => Attempt { result: Err(error), read_us: 0, create_us: 0 },
        };
        read_total += read_us;
        create_total += create_us;
        let label = match &result {
            Ok(_) => {
                ok += 1;
                "ok".into()
            }
            Err(ReloadError::Incompatible) => {
                incompatible += 1;
                "incompatible".into()
            }
            Err(error) => {
                failed += 1;
                match error {
                    ReloadError::Failed(reason) => eprintln!("{reason}"),
                    ReloadError::Version(found) => eprintln!("{}", super::startup::version_warning(row.id, found)),
                    _ => {}
                }
                error.result()
            }
        };
        let line = format!("A7 RELOAD prog={:016x} read_us={read_us} create_us={create_us} result={label}", row.id);
        println!("{line}");
        if let Err(error) = result {
            first_failure.get_or_insert(line);
            if error.needs_repair() {
                repair_programs.push((row, program));
            }
        }
    }
    println!("A7 RELOAD total ok={ok} incompatible={incompatible} failed={failed} read_us={read_total} create_us={create_total}");
    println!("{}", kinds_check_line(tally.get()));
    if let Err(error) = repair(folder, repair_programs, |(_, program)| program.id(), |work| compile(c, d, folder, work, false)) {
        eprintln!("{error}");
    }
    first_failure.map_or(Ok(()), Err)
}

/// The device side of the store's ready check: builds a pair into the folder, and proves a built pair
/// by reading it back, checking its recipes and having the driver create (then destroy) its objects.
pub(super) struct VkBackend<'a> {
    pub c: &'a runtime_vk::Ctx,
    pub d: &'a Device,
    pub folder: &'a Folder,
    /// Print the build rows (the tool verb); the game keeps them quiet.
    pub echo: bool,
}

impl super::ready::Backend for VkBackend<'_> {
    fn build(&mut self, entry: &super::ready::Entry) -> Result<(), String> {
        let echo = self.echo;
        compile_sink(
            self.c, self.d, self.folder, std::slice::from_ref(&entry.pair), super::ready::PREPARE_MEASURE,
            &mut |line| if echo { println!("{line}") }, &mut |line| if echo { eprintln!("{line}") }, &Program::id,
        )
    }

    fn verify(&mut self, entry: &super::ready::Entry) -> Result<(), String> {
        let program = &entry.pair.1;
        let id = program.id();
        let index = self.folder.modules(id, &entry.captures, program.ps.is_some()).map_err(|e| e.result())?;
        if !index.accepts(program) {
            return Err("failed:index_annotations".into());
        }
        let headers = Headers::new(self.c, program, index.modules);
        let tally = std::cell::Cell::new((0, 0));
        let attempted = attempt(self.folder, id, headers, crate::gpu::offer::shader_current(), |b| reload_check(program, b, &tally), |binaries| {
            vulkan::load(self.c, self.d, program, headers, &binaries.vs, binaries.fs.as_deref())
        });
        // The objects the driver made are destroyed here; only the proof is kept.
        attempted.result.map(|_| ()).map_err(|e| e.result())
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct Existing {
    files: u64,
    newest_ms: u128,
    metadata_hash: u64,
}

fn existing(root: &Path) -> io::Result<Existing> {
    let mut stats = Existing::default();
    let mut dirs = vec![root.to_owned()];
    while let Some(path) = dirs.pop() {
        // The protected root itself must be readable; only entries below it may vanish.
        let is_root = path == root;
        let entries = match fs::read_dir(&path) {
            Ok(entries) => entries,
            Err(e) if !is_root && e.kind() == io::ErrorKind::NotFound => continue,
            Err(e) => return Err(e),
        };
        for entry in entries {
            let entry = entry?;
            let meta = match fs::symlink_metadata(entry.path()) {
                Ok(meta) if !reparse(&meta) => meta,
                Ok(_) => continue,
                Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
                Err(e) => return Err(e),
            };
            if meta.is_dir() {
                dirs.push(entry.path());
            } else if meta.is_file() {
                stats.files += 1;
                let time = meta.modified()?.duration_since(UNIX_EPOCH).unwrap_or_default();
                stats.newest_ms = stats.newest_ms.max(time.as_millis());
                let mut hash = super::Fnv::new();
                hash.bytes(entry.path().as_os_str().as_encoded_bytes());
                hash.bytes(&meta.len().to_le_bytes());
                hash.bytes(&time.as_nanos().to_le_bytes());
                stats.metadata_hash ^= hash.finish();
            }
        }
    }
    Ok(stats)
}

fn existing_line(before: &io::Result<Existing>, after: &io::Result<Existing>) -> (String, bool) {
    let unchanged = matches!((before, after), (Ok(b), Ok(a)) if b == a);
    let empty = Existing::default();
    let b = before.as_ref().unwrap_or(&empty);
    let a = after.as_ref().unwrap_or(&empty);
    let yes = if unchanged { "yes" } else { "no" };
    (format!("A7 EXISTING before files={} newest_ms={} after files={} newest_ms={} unchanged={yes}",
        b.files, b.newest_ms, a.files, a.newest_ms), unchanged)
}

fn run(request: Request, protected: &Path, default_store: &Path) -> Result<(), String> {
    translator_gate(trcache::translator_switch())?;
    if std::env::var_os("DS_SPIRV_NONCE").is_some() {
        return Err("DS_SPIRV_NONCE is set".into());
    }
    // `--reuse-from` is for the shared and whole builds only; any other verb refuses it rather than ignore it.
    if request.whole != Some(super::wholetool::Verb::Build) && (request.shared.is_none() || request.lax) {
        super::reuse::refuse_flag()?;
    }
    if let Some(verb) = request.whole {
        return super::wholetool::run_verb(verb, &request.input, &request.store);
    }
    let input = independent_path(&independent_path(&request.input, protected)?, default_store)?;
    let store = independent_path(&independent_path(&request.store, protected)?, default_store)?;
    independent_path(&store, &input)?;

    // The capture records the cache used by the game. A direct CLI invocation
    // can otherwise select a different cache for the overlap and metadata checks.
    match read_limited(&child(&input, "boot-cache.txt")?, 128 * 1024) {
        Ok(bytes) => {
            let text = std::str::from_utf8(&bytes).map_err(|_| "invalid boot cache path")?;
            let mut lines = text.lines();
            let recorded = Path::new(lines.next().ok_or("empty boot cache path")?);
            if lines.next().is_some() || !recorded.is_absolute() {
                return Err("invalid boot cache path".into());
            }
            if super::path_parts(&super::resolved(recorded)?) != super::path_parts(&super::resolved(protected)?) {
                return Err("--cache differs from the captured boot cache".into());
            }
        }
        // Older captures use the cache supplied by the caller.
        Err(err) if err.kind() == io::ErrorKind::NotFound => {}
        Err(err) => return Err(err.to_string()),
    }
    let before = existing(protected);
    let result = (|| {
        crate::gpu::native_pass::direct::device::enable_tool();
        runtime_vk::init()?;
        let c = runtime_vk::ctx();
        let d = c.direct.as_ref().ok_or("VK_EXT_shader_object is unavailable")?;
        let id = Identity::query(c)?;
        println!("A7 DRIVER uuid={} version={} modes={:016x}", id.uuid_hex(), id.binary_version, id.modes);
        if let Some(name) = &request.shared {
            return if request.lax { super::sharedtool::run_lax(c, d, &id, &input, &store, name) } else { super::sharedtool::run(c, d, &id, &input, &store, name) };
        }
        let folder = Folder::new(&store, &id)?;
        if request.compute {
            return compute_verb(c, d, &folder, &input, &store);
        }
        if request.prepare {
            let env = super::ready::Env {
                folder: &folder, input: &input, live_key: id.key_text(), rebuild: true, gate: None,
            };
            let outcome = super::ready::run(&env, &mut VkBackend { c, d, folder: &folder, echo: true });
            for row in &outcome.rows {
                println!("{}", row.text);
            }
            return if outcome.ready { Ok(()) } else { Err(format!("A7 STORE_READY ready=0 reason={}", outcome.reason)) };
        }
        let (programs, captures) = load_programs(&input, request.family, (!request.build).then_some(&folder))?;
        if request.build {
            let _lock = folder.lock_writer()?;
            compile(c, d, &folder, &programs, true)
        } else {
            reload(c, d, &folder, programs, &captures)
        }
    })();
    let (line, unchanged) = existing_line(&before, &existing(protected));
    println!("{line}");
    result.and_then(|()| unchanged.then_some(()).ok_or(line))
}

/// `--native-objects compute <input> <store>`: builds and proves the input's compute shapes, then loads the
/// store back as a boot would and asks the index for every program (lane F2). Rows are `A7 COMPUTE ...`; the
/// per-shape table is also written to `<store>/compute/build-rows.txt`.
fn compute_verb(c: &runtime_vk::Ctx, d: &Device, folder: &Folder, input: &Path, store: &Path) -> Result<(), String> {
    use super::computevk;
    let _lock = folder.lock_writer()?;
    let rows = computevk::build(c, d, folder, input, store)?;
    let mut table = String::new();
    for row in &rows {
        table.push_str(&row.text());
        table.push('\n');
    }
    let dir = child(store, "compute")?;
    fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    atomic_write(&child(&dir, "build-rows.txt")?, table.as_bytes()).map_err(|e| e.to_string())?;
    let built = rows.iter().filter(|r| r.result.is_ok()).count();
    println!("A7 COMPUTE built shapes={} built={built} refused={}", rows.len(), rows.len() - built);
    let (index, report) = computevk::load(c, d, folder, store)?;
    println!("A7 COMPUTE load programs={} loaded={} failed={} census_refused={:?} create_us={}",
        report.loaded + report.failed.len(), report.loaded, report.failed.len(), report.census.refused, report.create_us);
    for (id, why) in &report.failed {
        println!("A7 COMPUTE load_failed program={id:016x} {why}");
    }
    // The lookup the dispatch consumer makes, for each (content hash, wave size) the shapes name.
    let (mut ready, mut missed) = (0u32, std::collections::BTreeMap::<&'static str, u32>::new());
    let mut seen = std::collections::BTreeSet::new();
    for row in rows.iter().filter(|r| r.result.is_ok()) {
        let Some(cs) = std::num::NonZeroU64::new(row.cs) else { continue };
        if !seen.insert((row.cs, row.wave64)) {
            continue;
        }
        let id = crate::gpu::native_frame::compute::ComputeId { cs, spec: crate::gpu::native_frame::compute::ComputeSpec { wave64: row.wave64 } };
        match crate::gpu::native_frame::compute::ComputeStore::compute(&index, &id) {
            Ok(_) => ready += 1,
            Err(name) => *missed.entry(name).or_default() += 1,
        }
    }
    println!("A7 COMPUTE lookup ids={} ready={ready} refused={missed:?}", seen.len());
    // A shape the build refused is a named hole, not a failure of the tool; a built program that does not load back is.
    if report.failed.is_empty() { Ok(()) } else { Err(format!("A7 COMPUTE load_failed={}", report.failed.len())) }
}

pub(crate) fn entry(request: Result<Request, String>, protected: &Path, default_store: &Path) -> i32 {
    let status = match request.and_then(|request| run(request, protected, default_store)) {
        Ok(()) => {
            println!("A7 RESULT PASS");
            0
        }
        Err(line) => {
            println!("A7 RESULT FAIL {}", line.lines().next().unwrap_or("unknown error"));
            1
        }
    };
    let mut rows = String::new();
    super::super::work::Snapshot::take().render_totals(&mut rows, "tool");
    print!("{rows}");
    status
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::exec;
    use super::super::BinaryHeader;
    use super::super::tests::Temp;

    fn source_report(bad_recipe: bool, different_hash: bool) -> (bool, Vec<String>, Vec<String>) {
        let mut program = super::super::tests::sample();
        let stage = &mut program.vs;
        let translation = crate::gpu::shaders::translate_code_unkept(
            &stage.code, stage.code_hash, stage.key_spec().unwrap(),
        ).unwrap();
        let module = spirv_code::module_code_for_objects(&translation.out.spirv);
        stage.spirv_hash = super::super::words_hash(&module) ^ u64::from(different_hash);
        stage.write_bits = (!bad_recipe).then(Vec::new);
        (program.flags, program.sgpr_pc, program.bindings) = exec::draw::a7_layout(&translation, None, program.push);
        let row = PairRow {
            id: 7, vs: program.vs.id(), ps: None, draws: 1, store_ids: program.store_ids.clone(),
        };
        let mut reports = Vec::new();
        let mut refusals = Vec::new();
        let result = check_sources(&[(row, program)], |s| reports.push(s.to_owned()), |s| refusals.push(s.to_owned()),
            |_, _, _| Ok(()));
        (result.is_ok(), reports, refusals)
    }

    #[test]
    fn recipe_refusal_preserves_the_equal_spirv_count() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let (ok, reports, refusals) = source_report(true, false);
        assert!(!ok);
        assert!(reports.iter().any(|line| line == "A7 SPIRV same=1 differ=0"), "{reports:?}");
        assert!(reports.iter().any(|line| line == "A7 RECIPE_REFUSALS total=1"), "{reports:?}");
        assert_eq!(refusals, ["A7 STORE_RECIPE_REFUSED prog=0000000000000007 reason=recipe_write_bits_absent"]);
    }

    #[test]
    fn an_unexplained_spirv_difference_refuses_a_valid_recipe() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let (ok, reports, refusals) = source_report(false, true);
        assert!(!ok);
        assert!(reports.iter().any(|line| line == "A7 SPIRV same=0 differ=1"), "{reports:?}");
        assert_eq!(refusals, ["A7 SOURCE_REFUSED prog=0000000000000007 reason=captured_spirv_hash_differs"]);
        assert!(!reports.iter().any(|line| line.starts_with("A7 RECIPE_REFUSALS ")), "{reports:?}");
    }

    #[test]
    fn recipe_refusal_and_spirv_difference_are_both_reported() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let (ok, reports, refusals) = source_report(true, true);
        assert!(!ok);
        assert!(reports.iter().any(|line| line == "A7 SPIRV same=0 differ=1"), "{reports:?}");
        assert!(reports.iter().any(|line| line == "A7 RECIPE_REFUSALS total=1"), "{reports:?}");
        assert_eq!(refusals, [
            "A7 SOURCE_REFUSED prog=0000000000000007 reason=captured_spirv_hash_differs",
            "A7 STORE_RECIPE_REFUSED prog=0000000000000007 reason=recipe_write_bits_absent",
        ]);
    }

    #[test]
    fn valid_recipe_and_equal_spirv_keep_the_build_rows() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let (ok, reports, refusals) = source_report(false, false);
        assert!(ok);
        assert!(refusals.is_empty());
        assert_eq!(reports, [
            "A7 STORE_RECIPE prog=0000000000000007 vs_bytes=60 fs_bytes=0".to_owned(),
            "A7 STORE_KINDS prog=0000000000000007 vs=0 vs_insts=1 fs=- fs_insts=- no_address_stores=yes".to_owned(),
            "A7 SPIRV same=1 differ=0".to_owned(),
            format!("A7 STORE_RECIPE_CAP rows=3/{}", recipe::MAX_ROWS),
        ]);
    }

    fn binary(value: u8) -> Binaries {
        use recipe::{RecipeOp, RecipeRow};
        Binaries {
            vs: vec![value], fs: None,
            recipes: Recipes {
                vs: vec![
                    RecipeRow { op: RecipeOp::Stage, flags: 1, a: 0, b: 0, c: 38 },
                    RecipeRow { op: RecipeOp::Sgpr, flags: 0, a: 0, b: u32::MAX, c: 32 },
                    RecipeRow { op: RecipeOp::Stores, flags: 0, a: 0, b: 1, c: kinds::VERSION },
                ],
                fs: None,
            },
        }
    }

    fn buildable() -> (PairRow, Program) {
        let mut program = super::super::tests::sample();
        let stage = &mut program.vs;
        let translation = crate::gpu::shaders::translate_code_unkept(
            &stage.code, stage.code_hash, stage.key_spec().unwrap(),
        ).unwrap();
        stage.spirv_hash = super::super::words_hash(&spirv_code::module_code_for_objects(&translation.out.spirv));
        stage.write_bits = Some(Vec::new());
        (program.flags, program.sgpr_pc, program.bindings) = exec::draw::a7_layout(&translation, None, program.push);
        let row = PairRow { id: program.id(), vs: program.vs.id(), ps: None, draws: 1, store_ids: program.store_ids.clone() };
        (row, program)
    }

    #[test]
    fn per_sample_store_build_and_reload_require_sample_rate_shading_before_creation() {
        use crate::gpu::offer::{Offer, Report};
        use rdna::translate::SampleMode;
        use std::cell::Cell;

        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let root = Temp::new();
        let mut report = Report::everything();
        let supported = Offer::from_report(report.clone());
        report.features.sample_rate_shading = false;
        let unsupported = Offer::from_report(report);
        let refusal = "capability_not_offered(SampleRateShading)";
        for mode in [SampleMode::Single, SampleMode::Multi, SampleMode::PerSample] {
            let folder = Folder::new(&root.0.join(format!("{mode:?}")), &identity()).unwrap();
            let mut program = captured_ps(vec![0xbf81_0000], 0, 0, false, 0);
            let pixel = program.ps.as_mut().unwrap();
            let mut spec = pixel.key_spec().unwrap();
            spec.sample_mode = mode;
            pixel.spec = spec.to_words();
            let translated = crate::gpu::shaders::translate_code_unkept(&pixel.code, pixel.code_hash, spec).unwrap();
            pixel.spirv_hash = super::super::words_hash(&spirv_code::module_code_for_objects(&translated.out.spirv));
            let id = program.id();
            let row = PairRow {
                id, vs: program.vs.id(), ps: program.ps.as_ref().map(|ps| ps.id()),
                draws: 1, store_ids: program.store_ids.clone(),
            };
            let programs = [(row, program)];
            let created = Cell::new(0);
            let saved_headers = Cell::new(None);
            let build = |offer| compile_with(&folder, &programs, false, Some(offer), &mut |_| {}, &mut |_| {},
                &mut |source, _, modules| {
                    created.set(created.get() + 1);
                    let head = |stage, next_stage, spirv_hash, ps_facts| {
                        BinaryHeader { stage, next_stage, spirv_hash, bindings_hash: 9, subgroup_size: 0, ps_facts }
                    };
                    let headers = Headers {
                        vs: head(1, 16, modules.vs_hash, PsFacts::default()),
                        fs: modules.fs.map(|(hash, facts)| head(16, 0, hash, facts)),
                    };
                    saved_headers.set(Some(headers));
                    Ok((headers, Binaries { vs: vec![1], fs: Some(vec![2]), recipes: source.recipes.clone() }, 0))
                },
                &mut |_, _| panic!("an ordinary build does not recreate objects"), &Program::id);
            let result = build(&unsupported);
            if mode == SampleMode::PerSample {
                assert!(result.unwrap_err().ends_with(refusal));
                assert_eq!(created.get(), 0);
                assert!(!folder.dir.exists());
            } else {
                result.unwrap();
                assert_eq!(created.get(), 1);
            }
            build(&supported).unwrap();
            let headers = saved_headers.get().unwrap();
            let reload = |offer| attempt(&folder, id, headers, Some(offer), |_| Ok(()), |binaries| {
                assert_eq!(binaries.fs.as_deref(), Some(&[2][..]));
                Ok(((), 1))
            });
            assert_eq!(reload(&supported).create_us, 1);
            let loaded = reload(&unsupported);
            if mode == SampleMode::PerSample {
                assert!(matches!(loaded.result, Err(ReloadError::ShaderModule(name)) if name == refusal));
                assert_eq!(loaded.create_us, 0);
            } else {
                assert!(loaded.result.is_ok());
                assert_eq!(loaded.create_us, 1);
            }
        }
    }

    #[test]
    fn shader_leaf_accepts_exact_length_and_refuses_oversize_and_non_files() {
        let root = Temp::new();
        let bytes = vec![0xa5; 20 * 1024];
        fs::write(root.0.join("data"), &bytes).unwrap();
        assert_eq!(read_store_leaf(&root.0, "data", bytes.len()).unwrap(), bytes);
        assert_eq!(read_store_leaf(&root.0, "data", bytes.len() - 1).unwrap_err().kind(), io::ErrorKind::InvalidData);
        assert_eq!(read_store_leaf(&root.0, "missing", bytes.len()).unwrap_err().kind(), io::ErrorKind::NotFound);
        assert_eq!(read_store_leaf(&root.0, "sub/data", bytes.len()).unwrap_err().kind(), io::ErrorKind::InvalidInput);
        fs::create_dir(root.0.join("directory")).unwrap();
        assert!(read_store_leaf(&root.0, "directory", bytes.len()).is_err());

        use std::os::windows::fs::symlink_file;
        use windows_sys::Win32::Foundation::ERROR_PRIVILEGE_NOT_HELD;
        match symlink_file("data", root.0.join("link")) {
            Ok(()) => assert_eq!(read_store_leaf(&root.0, "link", bytes.len()).unwrap_err().kind(), io::ErrorKind::InvalidData),
            Err(e) if e.raw_os_error() == Some(ERROR_PRIVILEGE_NOT_HELD as i32) => {}
            Err(e) => panic!("create test symlink: {e}"),
        }
    }

    #[test]
    fn live_graphics_load_rebuilds_rejected_binaries_from_the_witnesses() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let root = Temp::new();
        let offer = crate::gpu::offer::Offer::from_report(crate::gpu::offer::Report::everything());
        let (id, vs_words, fs_words) = (7, [0x0723_0203, 0x10000, 0, 1, 0], [0x0723_0203, 0x10000, 0, 2, 0]);
        let header = |stage, next_stage, words: &[u32]| BinaryHeader {
            stage, next_stage, spirv_hash: super::super::words_hash(words),
            bindings_hash: 9, subgroup_size: 0, ps_facts: PsFacts::default(),
        };

        for pixel in [false, true] {
            let folder = Folder::new(&root.0.join(format!("pixel-{pixel}")), &identity()).unwrap();
            let headers = Headers {
                vs: header(1, if pixel { 16 } else { 0 }, &vs_words),
                fs: pixel.then(|| header(16, 0, &fs_words)),
            };
            let mut pair = binary(5);
            if pixel {
                let mut rows = pair.recipes.vs.clone();
                rows[0].flags = 16;
                pair.fs = Some(vec![6]);
                pair.recipes.fs = Some(rows);
            }
            folder.write_pair(id, headers, pair).unwrap();
            folder.publish_identity().unwrap();
            for (stage, words) in [("vs", Some(&vs_words)), ("fs", pixel.then_some(&fs_words))] {
                if let Some(words) = words {
                    let bytes: Vec<_> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
                    fs::write(folder.module_path(id, stage).unwrap(), bytes).unwrap();
                }
            }

            let calls = std::cell::Cell::new(0);
            let load = |result| attempt_rebuilding(&folder, id, headers, Some(&offer), |_| Ok(()),
                |stored| {
                    assert_eq!(stored.vs, [5]);
                    assert_eq!(stored.fs.as_deref(), pixel.then_some(&[6][..]));
                    result
                }, Some(|| rebuild_graphics(&folder, id, headers, Some(&offer), |vs, fs| {
                    calls.set(calls.get() + 1);
                    assert_eq!(vs, vs_words);
                    assert_eq!(fs, pixel.then_some(fs_words.as_slice()));
                    Ok(42)
                })));
            assert_eq!(load(Ok((12, 1))).result.unwrap().0, 12);
            assert!(matches!(load(Err((vk::Result::ERROR_DEVICE_LOST, 1))).result,
                Err(ReloadError::Vulkan(vk::Result::ERROR_DEVICE_LOST))));
            assert_eq!(calls.get(), 0);
            let rejected = Err((vk::Result::INCOMPATIBLE_SHADER_BINARY_EXT, 1));
            let rebuilt = load(rejected).result.unwrap();
            assert_eq!(rebuilt.0, 42);
            assert_eq!(rebuilt.1.fs.is_some(), pixel);
            assert_eq!(calls.get(), 1);
            assert_eq!(folder.read(id, headers).unwrap().vs, [5], "in-memory recovery leaves the stored payload intact");

            assert!(matches!(attempt(&folder, id, headers, Some(&offer), |_| Ok(()), |_| rejected).result,
                Err(ReloadError::Incompatible)));
            // A witness changed between the binary validation and the retry is refused again.
            let stage = if pixel { "fs" } else { "vs" };
            let witness = folder.module_path(id, stage).unwrap();
            let corrupted = attempt_rebuilding(&folder, id, headers, Some(&offer), |_| Ok(()), |_| {
                fs::write(&witness, [0; 20]).unwrap();
                rejected
            }, Some(|| rebuild_graphics(&folder, id, headers, Some(&offer), |_, _| panic!("changed witness"))));
            assert!(matches!(corrupted.result, Err(ReloadError::ShaderModule("shader_store_spirv_differs"))));
        }
    }

    #[test]
    fn only_a_measured_compile_makes_a_second_set_of_spirv_objects_and_every_compile_drops_the_record() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        use std::cell::Cell;
        let root = Temp::new();
        let folder = Folder::new(&root.0, &identity()).unwrap();
        fs::create_dir_all(&folder.dir).unwrap();
        let record = folder.dir.join(super::super::ready::RECORD_FILE);
        let programs = [buildable()];
        let (first, again) = (Cell::new(0), Cell::new(0));
        let mut rows = Vec::new();
        let mut compile = |measure: bool| {
            fs::write(&record, "an old claim").unwrap();
            let head = BinaryHeader { stage: 1, next_stage: 0, spirv_hash: 8, bindings_hash: 9, subgroup_size: 32, ps_facts: PsFacts::default() };
            compile_with(&folder, &programs, measure, None, &mut |line| rows.push(line.to_owned()), &mut |_| {},
                &mut |_, _, _| { first.set(first.get() + 1); Ok((Headers { vs: head, fs: None }, binary(7), 5)) },
                &mut |_, _| { again.set(again.get() + 1); Ok(3) }, &Program::id)
        };
        // The prepare flow's setting: one SPIR-V object set per program, no nonce pass, no cold-timing rows.
        compile(super::super::ready::PREPARE_MEASURE).unwrap();
        assert_eq!((first.get(), again.get()), (1, 0));
        assert!(!record.exists(), "a build can never leave a stale completion record");
        compile(true).unwrap();
        assert_eq!((first.get(), again.get()), (2, 1));
        assert!(!record.exists());
        assert!(rows.iter().any(|row| row.starts_with("A7 COLD total programs=1 ")), "{rows:?}");
        assert_eq!(rows.iter().filter(|row| row.starts_with("A7 COLD total")).count(), 1);
        assert!(folder.read(programs[0].1.id(), Headers { vs: BinaryHeader { stage: 1, next_stage: 0, spirv_hash: 8, bindings_hash: 9, subgroup_size: 32, ps_facts: PsFacts::default() }, fs: None }).is_ok());
    }

    #[test]
    fn whole_stage_omits_only_the_per_save_identity_marker() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let root = Temp::new();
        let ordinary = Folder::new(&root.0.join("store"), &identity()).unwrap();
        let stage = Folder::new(&root.0.join("stage"), &identity()).unwrap();
        let programs = [buildable()];
        let id = programs[0].1.id();
        let compile = |folder: &Folder, marker| {
            compile_with_marker(folder, &programs, false, None, &mut |_| {}, &mut |_| {},
                &mut |_, _, modules| {
                    let head = BinaryHeader {
                        stage: 1, next_stage: 0, spirv_hash: modules.vs_hash, bindings_hash: 9,
                        subgroup_size: 32, ps_facts: PsFacts::default(),
                    };
                    Ok((Headers { vs: head, fs: None }, binary(7), 5))
                },
                &mut |_, _| panic!("an ordinary build does not recreate objects"), &Program::id, marker)
        };

        for folder in [&ordinary, &stage] {
            fs::create_dir_all(&folder.dir).unwrap();
            fs::write(folder.dir.join(super::super::ready::RECORD_FILE), "an old claim").unwrap();
        }
        compile(&ordinary, IdentityMarker::Write).unwrap();
        compile(&stage, IdentityMarker::Omit).unwrap();
        assert_eq!(fs::read(ordinary.dir.join("identity.txt")).unwrap(), ordinary.identity.as_bytes());
        assert!(!stage.dir.join("identity.txt").exists());
        for folder in [&ordinary, &stage] {
            assert!(!folder.dir.join(super::super::ready::RECORD_FILE).exists());
        }

        let files = [
            ordinary.stage_file(id, "vs", "bin"),
            ordinary.stage_file(id, "vs", "spv"),
            ordinary.index_file(id),
        ];
        for file in files {
            assert_eq!(fs::read(ordinary.dir.join(&file)).unwrap(), fs::read(stage.dir.join(file)).unwrap());
        }

        let blocked = Folder::new(&root.0.join("blocked"), &identity()).unwrap();
        fs::create_dir_all(blocked.binary_path(id, "vs").unwrap()).unwrap();
        assert!(compile(&blocked, IdentityMarker::Omit).is_err());
        assert!(!blocked.module_path(id, "vs").unwrap().exists());
        assert!(!blocked.dir.join("identity.txt").exists());
    }

    #[test]
    fn a_compile_that_stops_before_its_first_write_leaves_the_record() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let root = Temp::new();
        let folder = Folder::new(&root.0, &identity()).unwrap();
        fs::create_dir_all(&folder.dir).unwrap();
        let record = folder.dir.join(super::super::ready::RECORD_FILE);
        fs::write(&record, "claim").unwrap();
        let (row, mut program) = buildable();
        program.vs.spirv_hash ^= 1;
        let result = compile_with(&folder, &[(row, program)], false, None, &mut |_| {}, &mut |_| {},
            &mut |_, _, _| panic!("created"), &mut |_, _| panic!("recreated"), &Program::id);
        assert!(result.is_err());
        assert!(record.exists(), "nothing was written, so the record still tells the truth");
    }

    #[test]
    fn the_prepare_verb_takes_an_input_and_a_store_but_no_family() {
        let parse = |args: &[&str]| Request::parse(&mut args.iter().map(|a| a.to_string()));
        let request = parse(&["prepare", "in", "out"]).ok().unwrap();
        assert!(request.prepare && !request.build);
        assert_eq!((request.input, request.store), (PathBuf::from("in"), PathBuf::from("out")));
        assert!(parse(&["prepare", "in"]).is_err());
        assert!(parse(&["reload", "in", "out"]).is_err());
        let request = parse(&["build", "in", "out", "0x1:2"]).ok().unwrap();
        assert!(request.build && !request.prepare);
        // The shared verb takes an input, the shared root and a save name, and no family.
        let request = parse(&["shared", "in", "root", "title-1"]).ok().unwrap();
        assert_eq!(request.shared.as_deref(), Some("title-1"));
        assert!(!request.build && !request.prepare && !request.compute);
        assert!(parse(&["shared", "in", "root"]).is_err());
        assert!(parse(&["shared", "in", "root", ""]).is_err());
        // The lax verb is the shared one's form with a lax capture and a new root.
        let request = parse(&["lax", "in", "root", "title-1"]).ok().unwrap();
        assert_eq!((request.shared.as_deref(), request.lax), (Some("title-1"), true));
        assert!(!parse(&["shared", "in", "root", "title-1"]).ok().unwrap().lax);
    }

    #[test]
    fn intact_b002_is_refused_before_validation_and_the_loader() {
        use super::super::{BINARY_MAGIC_V2, Bytes, put_bytes, put_u32, put_u64, seal};
        let root = Temp::new();
        let folder = Folder::new(&root.0, &identity()).unwrap();
        let id = 7;
        let head = BinaryHeader { stage: 1, next_stage: 0, spirv_hash: 8, bindings_hash: 9, subgroup_size: 32, ps_facts: PsFacts::default() };
        let headers = Headers { vs: head, fs: None };
        let path = folder.binary_path(id, "vs").unwrap();
        fs::create_dir_all(&folder.dir).unwrap();
        let mut old = BINARY_MAGIC_V2.to_vec();
        put_bytes(&mut old, folder.identity.as_bytes());
        put_u32(&mut old, head.stage);
        put_u32(&mut old, head.next_stage);
        put_u64(&mut old, head.spirv_hash);
        put_u64(&mut old, head.bindings_hash);
        put_u32(&mut old, head.subgroup_size);
        put_bytes(&mut old, &[42]);
        seal(&mut old);
        assert_eq!(Bytes::checked(&old, BINARY_MAGIC_V2).unwrap().bytes(8192).unwrap(), folder.identity.as_bytes());
        fs::write(&path, &old).unwrap();
        let result: Attempt<()> = attempt(&folder, id, headers, None,
            |_| panic!("B002 reached recipe validation"), |_| panic!("B002 reached the Vulkan callback"));
        let error = result.result.err().unwrap();
        assert!(matches!(error, ReloadError::Version("DSA7B002")));
        assert!(!error.needs_repair());
        assert_eq!(result.create_us, 0);
        assert_eq!(fs::read(&path).unwrap(), old);
        folder.write_pair(id, headers, binary(42)).unwrap();
        assert!(attempt(&folder, id, headers, None, |_| Ok(()), |b| {
            assert_eq!(b.vs, [42]);
            Ok(((), 1))
        }).result.is_ok());
    }

    fn pixel_header(ps: &mut super::super::StageRecord, control: u32, exports: u32) {
        let pairs = [(0x203u32, control), (0x1b6, 1 << 15), (0x1b4, 0), (0x1c5, exports), (0x1c4, 0)];
        ps.header.truncate(0x1e);
        ps.header[0x1b] = pairs.len() as u8;
        for (reg, value) in pairs {
            ps.header.extend_from_slice(&reg.to_le_bytes());
            ps.header.extend_from_slice(&value.to_le_bytes());
        }
    }

    fn captured_ps(code: Vec<u32>, control: u32, exports: u32, early_ok: bool, class: u8) -> Program {
        let mut program = super::super::tests::sample();
        let mut ps = super::super::tests::sample().vs;
        ps.code_hash = crate::gpu::shaders::hash_words(&code);
        ps.code = code;
        pixel_header(&mut ps, control, exports);
        ps.spec = ps.spec.replacen("s2 v ", "s2 f ", 1);
        let mut spec = ps.key_spec().unwrap();
        spec.wave64 = false;
        spec.early_tests = control & (1 << 12) != 0;
        spec.early_ok = early_ok;
        spec.mrt[0] = MrtSpec { export_format: exports as u8 & 0xf, class, swz: 0 };
        ps.spec = spec.to_words();
        let translate = |p: &super::super::StageRecord| {
            crate::gpu::shaders::translate_code_unkept(&p.code, p.code_hash, p.key_spec().unwrap()).unwrap()
        };
        let vs = translate(&program.vs);
        let fs = translate(&ps);
        (program.flags, program.sgpr_pc, program.bindings) = exec::draw::a7_layout(&vs, Some(&fs), false);
        for (stage, t) in [(&mut program.vs, vs), (&mut ps, fs)] {
            stage.write_bits = Some(Vec::new());
            stage.spirv_hash = super::super::words_hash(&spirv_code::module_code_for_objects(&t.out.spirv));
        }
        program.ps = Some(ps);
        program
    }

    #[test]
    fn pops_store_translation_keeps_the_stable_reason_with_stage_context() {
        use rdna::translate::pops;
        let words = [0xbe94_03ef, 0xbf81_0000]; // s_mov_b32 s20, src_pops_exiting_wave_id
        let capture = captured_ps(vec![0xbf81_0000], 1 << 16, 0, false, 0);
        let mut key = capture.ps.unwrap().key_spec().unwrap();
        key.pops_interlock = true;
        let error = crate::gpu::shaders::translate_code_unkept(&words, crate::gpu::native_frame::compute::content_hash(&words), key)
            .err().expect("standalone source 239 must refuse");
        assert_eq!(pops::refusal(&error), Some(pops::COLLISION_STATE), "{error}");
        assert!(error.contains("Fragment shader"));
    }

    #[test]
    fn pops_store_and_stage_decode_use_the_same_admission_rule() {
        use crate::gpu::{
            native_frame::{stagedecode::{DeviceFacts, NativeStages, iface_baseline}, targets::refusal as ps},
            offer::{Offer, Report},
            offer_modes,
            spirv_code::FloatFacts,
        };
        let code = vec![0xf8000890, 0, 0xbf810000];
        let mut ordinary = None;
        for (extension, feature) in [(false, false), (false, true), (true, false), (true, true)] {
            let mut report = Report::everything();
            if !extension {
                report.extensions.remove("VK_EXT_fragment_shader_interlock");
            }
            report.features.fragment_shader_pixel_interlock = feature;
            let modes = offer_modes::modes(&Offer::from_report(report), &FloatFacts::NONE);
            let stages = NativeStages::with_device(false, DeviceFacts { pixel_interlock: modes.pixel_interlock, ..Default::default() });
            for (shader, want) in [
                (0, Ok(false)),
                (7 << 20, Ok(false)),
                (1 << 16, if modes.pixel_interlock { Ok(true) } else { Err(ps::PS_OVERLAP_ORDER_UNOFFERED) }),
                ((1 << 16) | (4 << 20), if modes.pixel_interlock { Ok(true) } else { Err(ps::PS_OVERLAP_ORDER_UNOFFERED) }),
                // Second pass (covdbs2, rows 81 and 82): every sample granularity (5 to 7 included) and EXEC_IF_OVERLAPPED beside the ordered shader
                // are the ordered form (the pixel interlock orders every overlap), and the bit alone names nothing.
                ((1 << 16) | (5 << 20), if modes.pixel_interlock { Ok(true) } else { Err(ps::PS_OVERLAP_ORDER_UNOFFERED) }),
                (1 << 17, Ok(false)),
                (0x20600, Ok(false)),
                ((1 << 17) | (1 << 16), if modes.pixel_interlock { Ok(true) } else { Err(ps::PS_OVERLAP_ORDER_UNOFFERED) }),
                ((1 << 17) | (1 << 16) | (7 << 20), if modes.pixel_interlock { Ok(true) } else { Err(ps::PS_OVERLAP_ORDER_UNOFFERED) }),
            ] {
                let mut regs = iface_baseline();
                regs.ctx[((0x2880C - 0x28000) / 4) as usize] = shader;
                let stage = stages.pixel_spec_with(&regs, &modes).map(|spec| spec.pops_interlock).map_err(|r| r.name);
                assert_eq!(stage, want, "stage decode {shader:#x}");
                for stale_interlock in [false, true] {
                    let mut capture = captured_ps(code.clone(), shader, 0, false, 0);
                    let ps = capture.ps.as_mut().unwrap();
                    let mut spec = ps.key_spec().unwrap();
                    spec.pops_interlock = stale_interlock;
                    ps.spec = spec.to_words();
                    match (canonical_program_with(capture, &modes), want) {
                        (Ok(p), Ok(interlock)) => {
                            let spec = p.ps.unwrap().key_spec().unwrap();
                            assert_eq!(spec.pops_interlock, interlock, "store {shader:#x}");
                            if shader == 0 {
                                let words = spec.to_words();
                                let expected = ordinary.get_or_insert_with(|| words.clone());
                                assert_eq!(words.as_str(), expected.as_str());
                            }
                        }
                        (Err(reason), Err(name)) => {
                            assert_eq!(reason, name);
                            assert_eq!(canonical_refusal(reason), name);
                        }
                        (got, want) => panic!("store {shader:#x}: {got:?}, expected {want:?}"),
                    }
                }
            }
            for duplicate in [false, true] {
                let mut capture = captured_ps(code.clone(), 1 << 16, 0, false, 0);
                let header = &mut capture.ps.as_mut().unwrap().header;
                if duplicate {
                    header.extend_from_within(0x1e..0x26);
                    header[0x1b] += 1;
                } else {
                    header.drain(0x1e..0x26);
                    header[0x1b] -= 1;
                }
                assert_eq!(canonical_program_with(capture, &modes).unwrap_err(), "pixel_header");
            }
        }
    }

    fn import_fixture(root: &Path, capture: Program, tags: &str) -> (PairRow, Program) {
        let mut capture = capture;
        capture.store_ids = super::super::native::decode(tags).unwrap();
        let row = PairRow {
            id: capture.id(), vs: capture.vs.id(), ps: capture.ps.as_ref().map(super::super::StageRecord::id),
            draws: 1, store_ids: capture.store_ids.clone(),
        };
        capture.write(root).unwrap();
        let program = read_program(root, &row).unwrap();
        (row, program)
    }

    fn pixel_words(program: &Program) -> Vec<u32> {
        let ps = program.ps.as_ref().unwrap();
        let translated = crate::gpu::shaders::translate_code_unkept(
            &ps.code, ps.code_hash, ps.key_spec().unwrap(),
        ).unwrap();
        spirv_code::module_code_for_objects(&translated.out.spirv).into_owned()
    }

    #[test]
    fn native_pixel_lod_policy_ignores_preset_writes_and_early_auto() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        use crate::gpu::{shaders, tune};
        use crate::gpu::native_pass::direct::store_id::PresetWrites;
        use rdna::translate::{ImageDim, NumClass, ResSpec};

        // Each child gets its own tune settings. The test runner's env and tunes stay intact.
        const CHILD: &str = "A7_LOD_POLICY_TEST_CHILD";
        if std::env::var_os(CHILD).is_none() {
            for auto in ["0", "1"] {
                let output = std::process::Command::new(std::env::current_exe().unwrap())
                    .args(["--exact", "gpu::native_pass::direct::store::tool::tests::native_pixel_lod_policy_ignores_preset_writes_and_early_auto"])
                    .env(CHILD, "1").env("DS_EARLY_AUTO", auto)
                    .env("DS_LOD_STATS", "4").env("DS_LOD_LATE", "0")
                    .output().unwrap();
                assert!(output.status.success(), "DS_EARLY_AUTO={auto}: {}", String::from_utf8_lossy(&output.stdout));
                assert!(String::from_utf8_lossy(&output.stdout).contains("1 passed"));
            }
            return;
        }

        let mut capture = captured_ps(vec![0xf8000890, 0, 0xbf810000], 1 << 6, 0, false, 0);
        let stage = capture.ps.as_mut().unwrap();
        let sample_lz = rdna::tables::MIMG.iter().find(|(_, name)| *name == "image_sample_lz").unwrap().0 as u32;
        stage.code.splice(..0, [(0x3c << 26) | (sample_lz << 18) | (0xf << 8) | (1 << 3), 4 << 8 | 2 << 21]);
        stage.code_hash = shaders::hash_words(&stage.code);
        let mut base = stage.key_spec().unwrap();
        base.user_sgprs = 12;
        base.resources = vec![
            ResSpec::Image { dim: ImageDim::D2, class: NumClass::Float, depth: false },
            ResSpec::Sampler,
        ];
        stage.spec = base.to_words();
        let expected = pixel_words(&capture);
        assert_eq!(tune::early_auto(), std::env::var("DS_EARLY_AUTO").unwrap() == "1");
        assert_eq!(tune::lod_stats(), 4);
        for depth_control in [0u32, 6, 1, 7] {
            let mut preset = [0; 32];
            preset[4..8].copy_from_slice(&depth_control.to_le_bytes());
            let writes = PresetWrites::from_preset(&preset).unwrap();
            let mut live = base.clone();
            // The play path sees KILL_ENABLE, no depth/coverage exports and lod_late=0.
            live.early_ok = tune::early_auto() && !(writes.z_write || writes.s_write);
            live.lod_stats = live.early_ok && matches!(tune::lod_stats(), 3 | 4);
            live.lod_lean = live.lod_stats && tune::lod_stats() == 4;
            capture.ps.as_mut().unwrap().spec = live.to_words();
            if live.lod_stats {
                assert!(pixel_words(&capture) != expected, "the live LOD probe must change the pixel words");
            }
            let program = canonical_program(capture.clone()).unwrap();
            assert!(pixel_words(&program) == expected, "native pixel words changed for preset {depth_control:#x}");
        }
    }

    /// The modes of a made-up device report that does or does not offer VK_EXT_shader_stencil_export.
    fn modes_offering(stencil_export: bool) -> crate::gpu::offer_modes::Modes {
        use crate::gpu::offer::{Offer, Report};
        let mut report = Report::everything();
        if !stencil_export {
            report.extensions.remove("VK_EXT_shader_stencil_export");
        }
        crate::gpu::offer_modes::modes(&Offer::from_report(report), &crate::gpu::spirv_code::FloatFacts::NONE)
    }

    /// Whether a translated module declares `StencilExportEXT` (the capability and the extension).
    fn exports_stencil(spirv: &[u32]) -> bool {
        let mut loader = rspirv::dr::Loader::new();
        rspirv::binary::parse_words(spirv, &mut loader).unwrap();
        loader.module().capabilities.iter().any(|c| matches!(c.operands.first(), Some(rspirv::dr::Operand::Capability(rspirv::spirv::Capability::StencilExportEXT))))
    }

    /// Row fl3lodcs3 (the store tool's LOD feedback): the stored pixel program that samples with an explicit-LOD form, in the fixed layout, is
    /// stored with the feedback (`Spec::lod_stats`) under the modes of a made-up report that offers it and without it under one that does not,
    /// with the same decision as the live decode (`stagedecode::lod_stats_under`); a program that does not sample, and the modes of no device,
    /// keep the spec words they always had (must change nothing). The tool reads the modes it is given, never the process's device.
    #[test]
    fn the_stored_pixel_program_is_stored_with_the_lod_feedback_under_the_modes_it_is_given() {
        use crate::gpu::offer::{Offer, Report};
        use crate::gpu::offer_modes::{modes, Modes};
        use crate::gpu::shaders;
        use rdna::translate::{ImageDim, NumClass, ResSpec};
        let float = crate::gpu::spirv_code::FloatFacts::NONE;
        let (on, off) = (modes(&Offer::from_report(Report::everything()), &float), modes(&Offer::from_report(Report::nothing()), &float));
        let sampling = |form: &str| {
            let mut capture = captured_ps(vec![0xf8000890, 0, 0xbf810000], 1 << 6, 0, false, 0);
            let stage = capture.ps.as_mut().unwrap();
            let op = rdna::tables::MIMG.iter().find(|(_, name)| *name == form).unwrap().0 as u32;
            stage.code.splice(..0, [(0x3c << 26) | (op << 18) | (0xf << 8) | (1 << 3), 4 << 8 | 2 << 21]);
            stage.code_hash = shaders::hash_words(&stage.code);
            let mut spec = stage.key_spec().unwrap();
            spec.user_sgprs = 12;
            spec.bindless = true;
            spec.resources = vec![ResSpec::Image { dim: ImageDim::D2, class: NumClass::Float, depth: false }, ResSpec::Sampler];
            stage.spec = spec.to_words();
            capture
        };
        for form in ["image_sample_l", "image_sample_lz"] {
            let spec_under = |m: &Modes| canonical_program_with(sampling(form), m).unwrap().ps.unwrap().key_spec().unwrap();
            let (a, b, none) = (spec_under(&on), spec_under(&off), spec_under(&Modes::NONE));
            assert!(a.lod_stats && !a.lod_lean, "{form}: the device offers it");
            assert!(!b.lod_stats && !none.lod_stats, "{form}: the device does not");
            assert_ne!(a.to_words(), b.to_words(), "{form}: another offer is another key");
            assert_eq!(b.to_words(), none.to_words(), "{form}: a device without the offer keeps the spec it had");
            // Every stage kind other than fragment is no offer to a pixel program.
            for lod in [[true, false, true], [true, false, false], [false, false, true]] {
                assert!(!spec_under(&Modes { lod, ..on }).lod_stats, "{form} {lod:?}");
            }
            assert!(spec_under(&Modes { lod: [false, true, false], ..on }).lod_stats, "{form}: the fragment bit alone");
        }
        // A program that does not sample is the same spec on both devices.
        let plain = |m: &Modes| canonical_program_with(captured_ps(vec![0xf8000890, 0, 0xbf810000], 1 << 6, 0, false, 0), m).unwrap().ps.unwrap().spec;
        assert_eq!(plain(&on), plain(&off));
        // No call of the tool asks the process's device for the offer.
        let production = include_str!("tool.rs").split("mod tests {").next().unwrap().to_string();
        assert_eq!(production.matches("one_form_recorded_spec(").count(), 2);
        assert!(production.contains("(&program.vs.code, &mut spec, true, modes, recorded_vs_out(&program.vs.header))?;") && production.contains("(&stage.code, &mut spec, false, modes, None)?;"));
        assert!(!production.contains("DeviceFacts"));
    }

    /// The stencil export of a stored pixel program follows the device's offer and the live decode agrees (owner G372, G274): the same
    /// program has the export in its module on a made-up device that offers VK_EXT_shader_stencil_export and none on one that does not, in the
    /// store build (`canonical_program_with`, from the program's own recorded DB_SHADER_CONTROL) and in the live decode (`pixel_spec_with`,
    /// from the draw's), with the same spec bit and the same module form; a program that exports no stencil value keeps its spec words, hash
    /// and module on both devices, and a device that offers it keeps the spec it had.
    #[test]
    fn the_stencil_export_of_a_stored_program_follows_the_device_offer_as_the_live_decode_does() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        use crate::gpu::native_frame::{regs::Regs, stagedecode::{DeviceFacts, NativeStages}};
        use std::hash::{Hash, Hasher};
        let hash = |s: &rdna::translate::Spec| {
            let mut h = std::collections::hash_map::DefaultHasher::new();
            s.hash(&mut h);
            h.finish()
        };
        let (offered, withheld) = (modes_offering(true), modes_offering(false));
        let stages = NativeStages::with_device(false, DeviceFacts::default());
        // A pixel program: one Z export of depth, stencil and mask, then s_endpgm; and one that exports depth and mask only.
        let with_stencil = vec![0xF800_0000 | (8 << 4) | 0x7 | (1 << 11), 0x0302_0100, 0xBF81_0000];
        let without_stencil = vec![0xF800_0000 | (8 << 4) | 0x5 | (1 << 11), 0x0302_0100, 0xBF81_0000];
        let module_of = |program: &Program| {
            let ps = program.ps.as_ref().unwrap();
            crate::gpu::shaders::translate_code_unkept(&ps.code, ps.code_hash, ps.key_spec().unwrap()).unwrap().out.spirv
        };
        // Every value of the two export bits, with the bits around them.
        for control in [0u32, 1, 2, 4, 6, 3, 5, 7, 0x10, 0x50, 0x52, 0x54, 0x56, 0x810, 0x1410, 0x1052, 0x0600] {
            let exports = control & 6 != 0;
            for code in [&with_stencil, &without_stencil] {
                let stencil_in_code = std::ptr::eq(code, &with_stencil);
                // The stage interface registers at the values the saved streams send, which the pixel decode requires.
                let mut regs = crate::gpu::native_frame::stagedecode::iface_baseline();
                regs.ctx[((0x2880C - 0x28000) / 4) as usize] = control;
                let (mut stored, mut forms) = (Vec::new(), Vec::new());
                for modes in [&offered, &withheld] {
                    let capture = captured_ps(code.clone(), control, 0, false, 0);
                    let program = canonical_program_with(capture, modes).unwrap();
                    let spec = program.ps.as_ref().unwrap().key_spec().unwrap();
                    let live = stages.pixel_spec_with(&regs, modes).unwrap();
                    // The store build and the live decode make the same decision from the same word.
                    assert_eq!(spec.stencil_dropped, live.stencil_dropped, "control {control:#x}");
                    assert_eq!(spec.stencil_dropped, exports && !modes.stencil_export, "control {control:#x}");
                    // The module declares the export when it is kept and the program writes one.
                    let module = module_of(&program);
                    assert_eq!(exports_stencil(&module), stencil_in_code && !spec.stencil_dropped, "control {control:#x}");
                    stored.push((spec.to_words(), hash(&spec)));
                    forms.push(module);
                }
                if exports && stencil_in_code {
                    // Two forms, one per device.
                    assert_ne!(stored[0], stored[1]);
                    assert!(forms[0] != forms[1]);
                } else if !exports {
                    // No stencil export in the registers: the words, the hash and the module are the same on both devices.
                    assert_eq!(stored[0], stored[1], "control {control:#x}");
                    assert!(forms[0] == forms[1], "control {control:#x}");
                } else {
                    // The registers say it exports and this program writes none: the key differs per device (the register word is the key),
                    // the module is the same.
                    assert!(forms[0] == forms[1], "control {control:#x}");
                }
            }
        }
        // A device that offers it keeps the spec words of a program as they were before the field existed: the bit is clear.
        let kept = canonical_program_with(captured_ps(with_stencil.clone(), 0x52, 0, false, 0), &offered).unwrap();
        assert!(!kept.ps.as_ref().unwrap().key_spec().unwrap().stencil_dropped);
        let dropped = canonical_program_with(captured_ps(with_stencil, 0x52, 0, false, 0), &withheld).unwrap();
        assert!(dropped.ps.as_ref().unwrap().key_spec().unwrap().stencil_dropped);
        assert_ne!(kept.ps.as_ref().unwrap().spec, dropped.ps.as_ref().unwrap().spec);
    }

    #[test]
    fn native_pixel_inputs_use_registered_controls_or_refuse_by_name() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        use rdna::translate::PsInput;
        let root = Temp::new();
        // v_interp_mov_f32 v5, p0, attr0.w; exp mrt0 v5; s_endpgm
        let mut capture = captured_ps(vec![0xc8160302, 0xf8001801, 5, 0xbf810000], 0, 4, false, 0);
        let stage = capture.ps.as_mut().unwrap();
        stage.header[0x1e + 8 + 4] |= 1; // SPI_PS_IN_CONTROL.NUM_INTERP
        let missing = capture.clone();
        let tags = "k2:000000000000000b:0000000000000016:0:-:0.00000000.00000004.0.0.0";
        let stage = capture.ps.as_mut().unwrap();
        stage.header[0x1b] += 1;
        stage.header.extend_from_slice(&0x191u32.to_le_bytes());
        stage.header.extend_from_slice(&(3u32 | 1 << 10).to_le_bytes());
        let mut variants = Vec::new();
        for param in [1, 7] {
            let mut variant = capture.clone();
            let stage = variant.ps.as_mut().unwrap();
            let mut live = stage.key_spec().unwrap();
            live.ps_inputs = vec![PsInput { param, flat: false, default: None }];
            stage.spec = live.to_words();
            variants.push(import_fixture(&root.0, variant, tags));
        }
        let [(a, first), (b, second)] = &variants[..] else { unreachable!() };
        assert_ne!(a.id, b.id);
        assert_eq!(first.id(), second.id());
        assert_eq!(first.store_ids, second.store_ids);
        assert!(pixel_words(first) == pixel_words(second));
        assert_eq!(first.ps.as_ref().unwrap().key_spec().unwrap().ps_inputs,
            [PsInput { param: 3, flat: true, default: None }]);
        assert_eq!(canonical_program(missing).unwrap_err(), "pixel_input_control");
    }

    /// N22-PS4: the pair's per-primitive tail has a producer only when the vertex stage is a geometry stage (header stage byte 6), the pixel stage has a tail
    /// (NUM_PRIM_INTERP, bits 13:9), the vertex header registers a nonzero PRIM_EXPORT_COUNT (bits 12:8 of SPI_VS_OUT_CONFIG) and the made-up device offers
    /// the mesh stage; every other combination of the four is none (the old rule). Over both stages the game has, the device with and without the mesh stage,
    /// PRIM_EXPORT_COUNT 0, 1 and 31, NUM_PRIM_INTERP 0, 1 and 31, and no SPI_VS_OUT_CONFIG pair at all.
    #[test]
    fn n22ps4_the_tail_has_a_producer_only_for_a_geometry_stage_with_primitive_exports_on_a_mesh_device() {
        let header = |stage: u8, pairs: &[(u32, u32)]| {
            let mut h = vec![0u8; 0x1e];
            h[0x1a] = stage;
            h[0x1b] = pairs.len() as u8;
            for &(id, value) in pairs {
                h.extend_from_slice(&id.to_le_bytes());
                h.extend_from_slice(&value.to_le_bytes());
            }
            h
        };
        for mesh in [false, true] {
            for stage in [2u8, 6] {
                for exports in [0u32, 1, 31] {
                    for tail in [0u32, 1, 31] {
                        let vs = header(stage, &[(0x1b1, exports << 8 | 2)]);
                        let ps = header(1, &[(0x1b6, 3 | tail << 9)]);
                        let want = mesh && stage == 6 && exports != 0 && tail != 0;
                        assert_eq!(primitive_tail_producer(&vs, &ps, mesh), want, "mesh {mesh} stage {stage} exports {exports} tail {tail}");
                    }
                }
            }
            // No SPI_VS_OUT_CONFIG pair: no producer.
            assert!(!primitive_tail_producer(&header(6, &[]), &header(1, &[(0x1b6, 3 | 1 << 9)]), mesh));
            // No SPI_PS_IN_CONTROL pair: no tail.
            assert!(!primitive_tail_producer(&header(6, &[(0x1b1, 1 << 8)]), &header(1, &[]), mesh));
        }
    }

    #[test]
    fn covspips6_whole_store_keys_keep_the_primitive_default_even_with_a_matching_vertex_semantic() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        use crate::gpu::native_frame::stagedecode::{DeviceFacts, PRIM_INTERP_CONTROL_UNRECORDED, PRIM_INTERP_PRODUCER_UNSUPPORTED};
        use rdna::translate::PsInput;

        let mut capture = captured_ps(vec![0xc8160302, 0xf8001801, 5, 0xbf810000], 0, 4, false, 0);
        capture.vs.header[0x1a] = 2;
        capture.vs.header[0x1b] = 1;
        capture.vs.header[0x16..0x18].copy_from_slice(&1u16.to_le_bytes());
        capture.vs.header.extend_from_slice(&0x1b1u32.to_le_bytes());
        capture.vs.header.extend_from_slice(&0u32.to_le_bytes());
        // A VS output of semantic 12 exists. The fragment attribute is nevertheless a constant.
        capture.vs.header.extend_from_slice(&12u32.to_le_bytes());

        let ps = capture.ps.as_mut().unwrap();
        ps.header[0x1a] = 1;
        ps.header[0x10..0x14].copy_from_slice(&1u32.to_le_bytes());
        ps.header[0x1e + 12..0x1e + 16].copy_from_slice(&(1u32 << 15 | 1 << 9).to_le_bytes());
        let raw_pair = ps.header.len();
        ps.header[0x1b] += 1;
        ps.header.extend_from_slice(&0x191u32.to_le_bytes());
        ps.header.extend_from_slice(&0x320u32.to_le_bytes());
        ps.header.extend_from_slice(&12u32.to_le_bytes());

        let canon = canonical_program(capture.clone()).unwrap();
        let ps = canon.ps.as_ref().unwrap();
        let spec = ps.key_spec().unwrap();
        assert_eq!(spec.ps_inputs, [PsInput { param: 0, flat: false, default: Some(3) }]);
        assert_eq!(super::super::wholeset::file_ps_words(&DeviceFacts::default(), &ps.header, 0), Ok(spec.ps_words));
        let key = super::super::shared::SharedKey::of(&canon).unwrap();

        let mut other = capture.clone();
        other.ps.as_mut().unwrap().header[raw_pair + 4..raw_pair + 8].copy_from_slice(&0x220u32.to_le_bytes());
        let other = canonical_program(other).unwrap();
        assert!(key != super::super::shared::SharedKey::of(&other).unwrap());

        let mut unsupported = capture.clone();
        unsupported.ps.as_mut().unwrap().header[raw_pair + 4..raw_pair + 8].copy_from_slice(&7u32.to_le_bytes());
        assert_eq!(canonical_program(unsupported).unwrap_err(), PRIM_INTERP_PRODUCER_UNSUPPORTED);
        let mut missing = capture;
        let header = &mut missing.ps.as_mut().unwrap().header;
        header[0x1b] -= 1;
        header.drain(raw_pair..raw_pair + 8);
        assert_eq!(canonical_program(missing).unwrap_err(), PRIM_INTERP_CONTROL_UNRECORDED);
    }

    #[test]
    fn native_pixel_inputs_follow_the_games_mapping_rule_over_saved_arrays() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        use rdna::translate::PsInput;
        // v_interp_mov_f32 v5, p0, attr0.w; exp mrt0 v5; s_endpgm
        let mut capture = captured_ps(vec![0xc8160302, 0xf8001801, 5, 0xbf810000], 0, 4, false, 0);
        capture.vs.code = vec![0xf800_020f, 0, 0xf800_023f, 0, 0xbf81_0000]; // PARAM0, PARAM3, END
        capture.vs.code_hash = crate::gpu::native_frame::compute::content_hash(&capture.vs.code);
        capture.ps.as_mut().unwrap().header[0x1e + 8 + 4] |= 1; // SPI_PS_IN_CONTROL.NUM_INTERP = 1
        // AGC stage types at H+0x5a: pixel 1, vertex (NGG) 2.
        capture.ps.as_mut().unwrap().header[0x1a] = 1;
        capture.vs.header[0x1a] = 2;
        let inputs = |program: Program| program.ps.unwrap().key_spec().unwrap().ps_inputs;
        // Record P004: one VS output word and one PS input word after the register pairs.
        let arrays = |capture: &Program, outputs: &[u32], ps_in: &[u32]| {
            let mut program = capture.clone();
            program.vs.header[0x16..0x18].copy_from_slice(&(outputs.len() as u16).to_le_bytes());
            program.vs.header.extend(outputs.iter().flat_map(|word| word.to_le_bytes()));
            let ps = program.ps.as_mut().unwrap();
            ps.header[0x10..0x14].copy_from_slice(&(ps_in.len() as u32).to_le_bytes());
            ps.header.extend(ps_in.iter().flat_map(|word| word.to_le_bytes()));
            program
        };
        // The used producer occupies the first compatible native location.
        let flat = PsInput { param: 0, flat: true, default: None };
        assert_eq!(inputs(canonical_program(arrays(&capture, &[0x0000_000c], &[0x0040_000c])).unwrap()), [flat]);
        assert_eq!(inputs(canonical_program(arrays(&capture, &[0x0000_0109, 0x0000_030c, 0x0000_050c], &[0x0040_000c])).unwrap()), [flat]);
        let vs_out = |program: Program| program.vs.key_spec().unwrap().out_semantics;
        let out = vs_out(canonical_program(arrays(&capture, &[0x0000_0109, 0x0000_030c, 0x0000_050c], &[0x0040_000c])).unwrap());
        assert_eq!(out, [(3, 0)]);
        let default = PsInput { param: 0, flat: false, default: Some(2) };
        assert_eq!(inputs(canonical_program(arrays(&capture, &[0x0000_000d], &[0x2000_000c])).unwrap()), [default]);
        assert_eq!(inputs(canonical_program(arrays(&capture, &[0x0000_000d], &[0x2000_0010])).unwrap()), [default]);
        assert_eq!(inputs(canonical_program(arrays(&capture, &[0x0000_0040], &[0x0000_0040])).unwrap()),
            [PsInput { flat: false, ..flat }]);
        // A producer the vertex stage declares (parameter 1) but its code never exports (PARAM0 and PARAM3 only) gives the input no value:
        // it is the constant of the input's own DEFAULT_VAL (here 0), and the vertex stage writes no Location for it.
        let mut spec_words = Vec::new();
        for value in 0..4u32 {
            let unexported = canonical_program(arrays(&capture, &[0x0000_010c], &[0x0000_000c | value << 28])).unwrap();
            let stage = unexported.ps.as_ref().unwrap();
            assert_eq!(stage.key_spec().unwrap().ps_inputs, [PsInput { param: 0, flat: false, default: Some(value as u8) }]);
            assert_eq!(unexported.vs.key_spec().unwrap().out_semantics, []);
            spec_words.push(stage.spec.clone());
        }
        // The four pairs differ only in DEFAULT_VAL, and are four different stage keys.
        spec_words.sort();
        spec_words.dedup();
        assert_eq!(spec_words.len(), 4);
        // FP16 halves cannot be carried: refused by name.
        assert_eq!(canonical_program(arrays(&capture, &[0x0000_000c], &[0x0010_000c])).unwrap_err(), PIXEL_INPUT_CONTROL);
        // The array count must equal SPI_PS_IN_CONTROL.NUM_INTERP.
        assert_eq!(canonical_program(arrays(&capture, &[0x0000_000c], &[0x0040_000c, 0x0040_000d])).unwrap_err(), PIXEL_INPUT_CONTROL);
        // Where the registered pair exists too, both must agree exactly.
        let mut registered = arrays(&capture, &[0x0000_000c], &[0x0040_000c]);
        let ps = registered.ps.as_mut().unwrap();
        let at = 0x1e + 8 * usize::from(ps.header[0x1b]);
        ps.header[0x1b] += 1;
        ps.header.splice(at..at, 0x191u32.to_le_bytes().into_iter().chain(0x400u32.to_le_bytes()));
        assert_eq!(inputs(canonical_program(registered.clone()).unwrap()), [flat]);
        let ps = registered.ps.as_mut().unwrap();
        ps.header[at + 4] = 1; // registered parameter 1
        assert_eq!(canonical_program(registered).unwrap_err(), PIXEL_INPUT_DIFFERS);
        assert!(refusal_stops_build(PIXEL_INPUT_DIFFERS));
        // A P003 header (count declared, words not saved) falls back to the registered pairs: refused here.
        let mut p003 = arrays(&capture, &[0x0000_000c], &[0x0040_000c]);
        for stage in [&mut p003.vs, p003.ps.as_mut().unwrap()] {
            let len = stage.header.len();
            stage.header.truncate(len - 4);
        }
        assert_eq!(canonical_program(p003).unwrap_err(), PIXEL_INPUT_CONTROL);
        // Empty arrays with no interpolants (202dbe71, f222b5de): no inputs, as from their registered pairs.
        // exp mrt0 v5; s_endpgm: no interpolation instruction.
        let mut empty = captured_ps(vec![0xf8001801, 5, 0xbf810000], 0, 4, false, 0);
        empty.ps.as_mut().unwrap().header[0x1a] = 1;
        empty.vs.header[0x1a] = 2;
        let empty = canonical_program(arrays(&empty, &[], &[]));
        let empty = empty.unwrap();
        assert_eq!(empty.ps.as_ref().unwrap().key_spec().unwrap().ps_inputs, []);
        assert_eq!(ps_inputs_text(&[]), "-");
        assert_eq!(ps_inputs_text(&[flat, PsInput { param: 4, flat: false, default: Some(1) }]), "0:flat:-,4:smooth:1");
    }

    /// The tests' stage headers: kind 1 (pixel: SPI_PS_IN_CONTROL.NUM_INTERP the word count, and the words) or 2 (vertex: output words).
    fn interface_header(kind: u8, words: &[u32]) -> Vec<u8> {
        let mut header = vec![0; 0x1e];
        header[0x1a] = kind;
        if kind == 1 {
            header[0x10..0x14].copy_from_slice(&(words.len() as u32).to_le_bytes());
            header[0x1b] = 1;
            header.extend_from_slice(&0x1b6u32.to_le_bytes());
            header.extend_from_slice(&(words.len() as u32).to_le_bytes());
        } else {
            header[0x16..0x18].copy_from_slice(&(words.len() as u16).to_le_bytes());
        }
        header.extend(words.iter().flat_map(|word| word.to_le_bytes()));
        header
    }

    /// An input no vertex word has the semantic of takes DEFAULT_VAL, for each of the four field values and any semantic (the old
    /// padded list was 15 to 21): the game's mapping gives the constant, the draw's control may read a plain parameter no vertex
    /// word declares instead (the pairs of the live run: a vertex stage that writes none of the parameters the pixel stage's
    /// registers name), and both take the same constant. A parameter the stage does declare, a different DEFAULT_VAL, the passthrough
    /// form and a flat control still disagree by name.
    #[test]
    fn an_input_the_vertex_stage_lacks_takes_the_games_default_val_for_any_semantic() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        use rdna::translate::{PsInput, semantic};
        let pixel = rdna::decode_native_program(&[0xc816_0302, 0xbf81_0000]).unwrap(); // v_interp_mov_f32 attr0.w; s_endpgm
        let vertex = rdna::decode_native_program(&[0xf800_023f, 0, 0xbf81_0000]).unwrap(); // PARAM3
        for semantic_index in [3u32, 12, 14, 22, 27, 40, 200] {
            for default in 0..4u32 {
                // The vertex stage declares semantic 9 as parameter 3: the pixel stage's input has no producer.
                let vs = interface_header(2, &[0x0000_0309]);
                let ps = interface_header(1, &[semantic_index | default << 28]);
                let constant = 0x20 | default << 8;
                let read = [0].into_iter().collect();
                let check = |control: u32| super::check_draw_interface(&vs, &ps, Some(&read), 1, |_| control);
                assert_eq!(check(constant), Ok(()), "{semantic_index} {default}");
                // A plain parameter the vertex stage does not declare (0, 1, 31) reads the same constant.
                for offset in [0, 1, 31] {
                    assert_eq!(check(offset | default << 8), Ok(()), "{semantic_index} {default} {offset}");
                }
                // Parameter 3 is the vertex stage's, the DEFAULT_VAL is the game's own, the passthrough and flat forms are other words.
                assert_eq!(check(3 | default << 8), Err(semantic::ABSENT));
                assert_eq!(check(1 | ((default + 1) & 3) << 8), Err(semantic::ABSENT));
                assert_eq!(check(0x21 | default << 8), Err(semantic::ABSENT));
                assert_eq!(check(1 | default << 8 | 1 << 10), Err(semantic::ABSENT));
                // The pair's input is the constant of the game's DEFAULT_VAL, whichever way the draw's control reads it.
                let (linked, inputs) = linked_pixel_controls(&vs, &ps, &vertex, &pixel, semantic::SEMANTIC_LOCATIONS).unwrap();
                assert_eq!(inputs, [PsInput { param: 0, flat: false, default: Some(default as u8) }], "{semantic_index} {default}");
                // The vertex stage's one real export keeps the raw-interface convention (a stage with an empty list has none).
                assert_eq!(linked, [(3, 0)]);
            }
        }
        // An input whose producer the vertex stage has, and exports, is unchanged: its parameter and Location, no constant.
        let vs = interface_header(2, &[0x0000_0309]);
        let ps = interface_header(1, &[9 | 2 << 28]);
        let (linked, inputs) = linked_pixel_controls(&vs, &ps, &vertex, &pixel, semantic::SEMANTIC_LOCATIONS).unwrap();
        assert_eq!((linked, inputs), (vec![(3, 0)], vec![PsInput { param: 0, flat: false, default: None }]));
        assert_eq!(super::check_draw_interface(&vs, &ps, None, 1, |_| 3), Ok(()));
        assert_eq!(super::check_draw_interface(&vs, &ps, None, 1, |_| 0x20 | 2 << 8), Err(PIXEL_INPUT_DIFFERS));
        // Without the pixel code reading the attribute, a control that reads an undeclared parameter is still accepted as before.
        let unread = [].into_iter().collect();
        assert_eq!(super::check_draw_interface(&interface_header(2, &[]), &interface_header(1, &[7 | 1 << 28]), Some(&unread), 1, |_| 0), Ok(()));
    }

    /// L13f: a draw the game's own mapping cannot explain is built on its registers. The registers are the identity the game writes for slots
    /// its mapping did not fill (`agc::interpolant_mapping`: slot i reads parameter i), the pixel stage declares five inputs of semantics the
    /// vertex stage lacks (three of them flat), the vertex stage's code exports no parameter. The mapping refuses it by name
    /// (`ps_input_semantic_absent`: a declared parameter or a flat bit differs; `pixel_input_control`: the code reads an interpolant past the
    /// draw's count); the registers' interface gives every input the vertex stage does not write the constant of its register's DEFAULT_VAL,
    /// for every value of the field, and the interpolants past the draw's count the constant of their own register. Must change nothing: a draw the
    /// mapping accepts is not built this way, and the other names (a producer that disagrees, a per-primitive tail, a form no input has) keep
    /// their refusal.
    #[test]
    fn a_draw_the_mapping_cannot_explain_is_built_on_its_registers_with_default_val_constants() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        use rdna::translate::{PsInput, semantic};
        use super::super::fromsave::{register_interface, register_interface_reason};
        // v_interp_mov_f32 v5, p0, attr<n>.w for attributes 0 and 2; exp mrt0 v5; s_endpgm.
        let intrp = |attr: u32| 0xc816_0302u32 | attr << 10;
        let build = |vs_words: &[u32]| {
            let mut capture = captured_ps(vec![intrp(0), intrp(2), 0xf800_1801, 5, 0xbf81_0000], 0, 4, false, 0);
            // Semantics 20 to 24, the last three flat (bit 22 of the input word), as a material pixel stage declares them.
            let words: Vec<u32> = (0..5u32).map(|i| 20 + i | if i >= 2 { 1 << 22 } else { 0 }).collect();
            let ps = capture.ps.as_mut().unwrap();
            ps.header[0x1e + 8 + 4] |= 5; // SPI_PS_IN_CONTROL.NUM_INTERP = 5
            ps.header[0x1a] = 1;
            ps.header[0x10..0x14].copy_from_slice(&5u32.to_le_bytes());
            ps.header.extend(words.iter().flat_map(|word| word.to_le_bytes()));
            capture.vs.header[0x1a] = 2;
            capture.vs.header[0x16..0x18].copy_from_slice(&(vs_words.len() as u16).to_le_bytes());
            capture.vs.header.extend(vs_words.iter().flat_map(|word| word.to_le_bytes()));
            capture
        };
        let read: std::collections::BTreeSet<u32> = [0, 2].into_iter().collect();
        // The registers of a draw of `count` interpolants: SPI_PS_IN_CONTROL (wave32, as the header) and SPI_PS_INPUT_CNTL_0.. as given.
        let regs = |count: u32, controls: &[u32]| -> Vec<(u32, u32)> {
            let mut regs = vec![(0x1b6u32, 1 << 15 | count)];
            regs.extend(controls.iter().enumerate().map(|(i, &control)| (0x191 + i as u32, control)));
            regs
        };
        let value = |regs: &Vec<(u32, u32)>, index: u32| regs.iter().find(|(register, _)| *register == index).map_or(0, |(_, value)| *value);

        // Five inputs, the registers the identity; the vertex stage declares semantic 7 as parameter 0 (declared, never exported).
        let draw = regs(5, &[0, 1, 2, 3, 4]);
        let mut program = build(&[0x0000_0007]);
        assert_eq!(super::check_draw_interface(&program.vs.header, &program.ps.as_ref().unwrap().header, Some(&read), 5, |i| value(&draw, 0x191 + i)),
            Err(semantic::ABSENT));
        assert!(register_interface_reason(semantic::ABSENT) && register_interface_reason(PIXEL_INPUT_CONTROL));
        // The names that stay refusals.
        for other in [PIXEL_INPUT_DIFFERS, "stencil_export_unsupported", "ps_input_control_bits", "store_miss", ""] {
            assert!(!register_interface_reason(other), "{other:?}");
        }
        let ctx = |index: u32| value(&draw, index);
        assert_eq!(register_interface(&mut program.vs, program.ps.as_mut().unwrap(), &ctx, Some(&read)), Ok(5));
        assert_eq!(program.vs.header[0x1a], 0, "the vertex stage's semantic arrays are gone: the registers decide");
        assert_eq!(recorded_semantics_len(&program.vs.header), None);
        let canon = canonical_program(program).unwrap();
        let inputs = canon.ps.as_ref().unwrap().key_spec().unwrap().ps_inputs;
        assert_eq!(inputs.len(), 5);
        // The two inputs the code reads are the constant of their register's DEFAULT_VAL (0): parameter 0 and 2 are written by no export.
        let zero = PsInput { param: 0, flat: false, default: Some(0) };
        assert_eq!((inputs[0], inputs[2]), (zero, zero));
        assert_eq!(canon.vs.key_spec().unwrap().out_semantics, []);

        // Every value of DEFAULT_VAL of the register, whatever its OFFSET (the stale register of a slot may read any parameter).
        let mut keys = Vec::new();
        for default in 0..4u32 {
            for offset in [2u32, 9, 31] {
                let draw = regs(5, &[0, 1, offset | default << 8, 3, 4]);
                let ctx = |index: u32| value(&draw, index);
                let mut program = build(&[0x0000_0007]);
                assert_eq!(register_interface(&mut program.vs, program.ps.as_mut().unwrap(), &ctx, Some(&read)), Ok(5));
                let canon = canonical_program(program).unwrap();
                let inputs = canon.ps.as_ref().unwrap().key_spec().unwrap().ps_inputs;
                assert_eq!(inputs[2], PsInput { param: 0, flat: false, default: Some(default as u8) }, "{default} {offset}");
                keys.push((default, canon.ps.as_ref().unwrap().spec.clone()));
            }
        }
        // Four DEFAULT_VAL values are four stage keys (the constant is in the pair's key), three offsets of one value are one.
        keys.sort();
        keys.dedup_by(|a, b| a.0 == b.0 && a.1 == b.1);
        assert_eq!(keys.len(), 4);

        // Two interpolants only (SPI_PS_IN_CONTROL.NUM_INTERP = 2, the identity of slots 0 and 1) while the code reads attribute 2: the mapping
        // says `pixel_input_control` (a vertex stage that declares nothing, so the first inputs pass).
        for stale in [0u32, 3 | 2 << 8, 0x7f | 1 << 25] {
            let draw = regs(2, &[0, 1, stale]);
            let mut program = build(&[]);
            assert_eq!(super::check_draw_interface(&program.vs.header, &program.ps.as_ref().unwrap().header, Some(&read), 2, |i| value(&draw, 0x191 + i)),
                Err(PIXEL_INPUT_CONTROL));
            let ctx = |index: u32| value(&draw, index);
            // The code reads attribute 2: the record covers three interpolants, the third a constant of register 2's DEFAULT_VAL bits.
            assert_eq!(register_interface(&mut program.vs, program.ps.as_mut().unwrap(), &ctx, Some(&read)), Ok(3));
            let header = &program.ps.as_ref().unwrap().header;
            assert_eq!(super::super::super::store_id::recorded_ps_in_control(header).unwrap() & 0x3f, 3);
            let canon = canonical_program(program).unwrap();
            let inputs = canon.ps.as_ref().unwrap().key_spec().unwrap().ps_inputs;
            assert_eq!(inputs.len(), 3);
            assert_eq!(inputs[2], PsInput { param: 0, flat: false, default: Some(((stale >> 8) & 3) as u8) }, "{stale:#x}");
            assert_eq!(inputs[0], zero);
        }
        // Without the proof of what the code reads, the header's own five words bound the record.
        let draw = regs(2, &[0, 1]);
        let ctx = |index: u32| value(&draw, index);
        let mut program = build(&[]);
        assert_eq!(register_interface(&mut program.vs, program.ps.as_mut().unwrap(), &ctx, None), Ok(5));
        assert_eq!(canonical_program(program).unwrap().ps.unwrap().key_spec().unwrap().ps_inputs.len(), 5);

        // L13g: the passthrough form and the 16-bit forms. An input the registers read as a passthrough of a parameter no export writes is the constant
        // of its register's DEFAULT_VAL (the flat bit kept), for every value of the field; with a 16-bit form (FP16_INTERP_MODE with ATTR0_VALID,
        // ATTR1_VALID) the input is the same parameter or constant the 32-bit word names.
        for default in 0..4u32 {
            let draw = regs(5, &[0x21 | 1 << 10 | default << 8, 1, 0x3f | default << 8, 3, 4]);
            let ctx = |index: u32| value(&draw, index);
            let mut program = build(&[0x0000_0007]);
            assert_eq!(register_interface(&mut program.vs, program.ps.as_mut().unwrap(), &ctx, Some(&read)), Ok(5), "passthrough {default}");
            let canon = canonical_program(program).unwrap();
            let inputs = canon.ps.as_ref().unwrap().key_spec().unwrap().ps_inputs;
            assert_eq!(inputs[0], PsInput { param: 0, flat: true, default: Some(default as u8) }, "{default}");
            assert_eq!(inputs[2], PsInput { param: 0, flat: false, default: Some(default as u8) }, "{default}");
        }
        for control in [2u32 | 1 << 19 | 1 << 24, 2 | 1 << 19 | 1 << 24 | 1 << 25, 2 | 1 << 10 | 1 << 19 | 1 << 24 | 1 << 25 | 1 << 20 | 1 << 21] {
            let draw = regs(5, &[0, 1, control, 3, 4]);
            let ctx = |index: u32| value(&draw, index);
            let mut program = build(&[0x0000_0007]);
            assert_eq!(register_interface(&mut program.vs, program.ps.as_mut().unwrap(), &ctx, Some(&read)), Ok(5), "{control:#x}");
            let header = &program.ps.as_ref().unwrap().header;
            let words = super::super::super::store_id::recorded_ps_input_words(header);
            assert_eq!(words[2], control, "the record holds the 16-bit word whole");
            // The input of a parameter nothing writes is the constant of its DEFAULT_VAL (0 here), whatever its width.
            let canon = canonical_program(program).unwrap();
            let inputs = canon.ps.as_ref().unwrap().key_spec().unwrap().ps_inputs;
            assert_eq!(inputs[2], PsInput { param: 0, flat: control & 1 << 10 != 0, default: Some(0) }, "{control:#x}");
        }
        // N22-PS3: every other combination of the 16-bit form is a form too (FP16 without ATTR0_VALID, the passthrough form or a wrapped channel beside it).
        for control in [1u32 << 19, 1 << 19 | 1 << 25, 0x21 | 1 << 10 | 1 << 19 | 1 << 24, 1 << 19 | 1 << 24 | 1 << 13] {
            let draw = regs(5, &[0, control, 2, 3, 4]);
            let ctx = |index: u32| value(&draw, index);
            let mut program = build(&[0x0000_0007]);
            assert_eq!(register_interface(&mut program.vs, program.ps.as_mut().unwrap(), &ctx, Some(&read)), Ok(5), "{control:#x}");
            let words = super::super::super::store_id::recorded_ps_input_words(&program.ps.as_ref().unwrap().header);
            assert_eq!(words[1], control, "the record holds the word whole");
        }
        // A control no source gives a form (DUP with the 16-bit form) is refused by the registers' interface, and the caller keeps the mapping's name.
        let draw = regs(5, &[0, 1 << 19 | 1 << 18, 2, 3, 4]);
        let ctx = |index: u32| value(&draw, index);
        let mut program = build(&[0x0000_0007]);
        assert_eq!(register_interface(&mut program.vs, program.ps.as_mut().unwrap(), &ctx, Some(&read)), Err("ps_input_control_bits"));
        // A draw the mapping accepts (the vertex stage declares the input's semantic, the control reads its parameter) is not touched: no refusal to answer.
        let program = build(&[0x0000_0014]);
        let draw = regs(5, &[0, 1, 2 | 1 << 10, 3 | 1 << 10, 4 | 1 << 10]);
        assert_eq!(super::check_draw_interface(&program.vs.header, &program.ps.as_ref().unwrap().header, Some(&read), 5, |i| value(&draw, 0x191 + i)), Ok(()));
        // ATTR0_VALID and ATTR1_VALID of a 32-bit input mean nothing (the 16-bit forms are the only ones that read them): the same draw with them set is the same
        // draw; with FP16_INTERP_MODE they are bits of another form, which the mapping's control does not have.
        let check = |control: u32| {
            let draw = regs(5, &[0, 1, control, 3 | 1 << 10, 4 | 1 << 10]);
            super::check_draw_interface(&program.vs.header, &program.ps.as_ref().unwrap().header, Some(&read), 5, |i| value(&draw, 0x191 + i))
        };
        for bits in [1u32 << 24, 1 << 25, 3 << 24] {
            assert_eq!(check(2 | 1 << 10 | bits), Ok(()), "{bits:#x}");
        }
        assert_eq!(check(2 | 1 << 10 | 1 << 19 | 1 << 24), Err(PIXEL_INPUT_DIFFERS));
        assert_eq!(check(2 | 1 << 10 | 1 << 19), Err(PIXEL_INPUT_DIFFERS));
    }

    fn recorded_semantics_len(header: &[u8]) -> Option<usize> {
        super::super::super::store_id::recorded_semantics(header).map(|words| words.len())
    }

    #[test]
    fn registered_input_controls_are_compared_strictly_with_the_semantic_ones() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let _whole = crate::mem::test_state::whole();
        use rdna::translate::PsInput;
        // v_interp_mov_f32 v5, p0, attr0.w; exp mrt0 v5; s_endpgm
        let mut capture = captured_ps(vec![0xc8160302, 0xf8001801, 5, 0xbf810000], 0, 4, false, 0);
        capture.ps.as_mut().unwrap().header[0x1e + 8 + 4] |= 1; // SPI_PS_IN_CONTROL.NUM_INTERP = 1
        capture.ps.as_mut().unwrap().header[0x1a] = 1;
        capture.vs.header[0x1a] = 2;
        capture.vs.header[0x16..0x18].copy_from_slice(&1u16.to_le_bytes());
        capture.vs.header.extend(0x0000_000cu32.to_le_bytes());
        capture.ps.as_mut().unwrap().header[0x10..0x14].copy_from_slice(&1u32.to_le_bytes());
        capture.ps.as_mut().unwrap().header.extend(0x0040_000cu32.to_le_bytes());
        let flat = PsInput { param: 0, flat: true, default: None };
        // Insert the given (register, value) pairs after the saved register pairs.
        let with_pairs = |pairs: &[(u32, u32)]| {
            let mut program = capture.clone();
            let ps = program.ps.as_mut().unwrap();
            let at = 0x1e + 8 * usize::from(ps.header[0x1b]);
            ps.header[0x1b] += pairs.len() as u8;
            let bytes = pairs.iter().flat_map(|(reg, value)| reg.to_le_bytes().into_iter().chain(value.to_le_bytes()));
            ps.header.splice(at..at, bytes.collect::<Vec<_>>());
            program
        };
        let controls = |program: &Program| pixel_input_controls(&program.vs.header, &program.ps.as_ref().unwrap().header);
        // Equal: used.
        assert_eq!(controls(&with_pairs(&[(0x191, 0x400)])), Ok(vec![flat]));
        // An FP16 bit (11 or above) set in the registered control, otherwise equal: differs.
        assert_eq!(controls(&with_pairs(&[(0x191, 0x400 | 1 << 11)])), Err(PIXEL_INPUT_DIFFERS.to_string()));
        assert_eq!(controls(&with_pairs(&[(0x191, 0x400 | 1 << 20)])), Err(PIXEL_INPUT_DIFFERS.to_string()));
        // A duplicated SPI_PS_INPUT_CNTL_0 pair, even with equal values: differs.
        assert_eq!(controls(&with_pairs(&[(0x191, 0x400), (0x191, 0x400)])), Err(PIXEL_INPUT_DIFFERS.to_string()));
        // SPI_PS_IN_CONTROL declares one interpolator and CNTL_0 is absent (eb531919): nothing to compare, the semantic input is used.
        assert_eq!(controls(&capture), Ok(vec![flat]));
        // A present CNTL_1 at count 1 is past the count: differs.
        assert_eq!(controls(&with_pairs(&[(0x191, 0x400), (0x192, 0x401)])), Err(PIXEL_INPUT_DIFFERS.to_string()));
        // A duplicated SPI_PS_IN_CONTROL already fails the semantic side (no unique count): refused by name.
        assert_eq!(controls(&with_pairs(&[(0x1b6, 1)])), Err(PIXEL_INPUT_CONTROL.to_string()));
        // Two interpolators: CNTL_0 present, CNTL_1 absent: Ok; a present CNTL_1 that differs: differs.
        let mut two = capture.clone();
        two.ps.as_mut().unwrap().header[0x1e + 8 + 4] += 1; // NUM_INTERP = 2
        two.ps.as_mut().unwrap().header[0x10..0x14].copy_from_slice(&2u32.to_le_bytes());
        two.ps.as_mut().unwrap().header.extend(0x0040_000du32.to_le_bytes());
        two.vs.header[0x16..0x18].copy_from_slice(&2u16.to_le_bytes());
        two.vs.header.extend(0x0000_010du32.to_le_bytes());
        let with_two = |pairs: &[(u32, u32)]| {
            let mut program = two.clone();
            let ps = program.ps.as_mut().unwrap();
            let at = 0x1e + 8 * usize::from(ps.header[0x1b]);
            ps.header[0x1b] += pairs.len() as u8;
            let bytes = pairs.iter().flat_map(|(reg, value)| reg.to_le_bytes().into_iter().chain(value.to_le_bytes()));
            ps.header.splice(at..at, bytes.collect::<Vec<_>>());
            program
        };
        let second = PsInput { param: 1, flat: true, default: None };
        assert_eq!(controls(&with_two(&[(0x191, 0x400)])), Ok(vec![flat, second]));
        assert_eq!(controls(&with_two(&[(0x191, 0x400), (0x192, 0x401)])), Ok(vec![flat, second]));
        assert_eq!(controls(&with_two(&[(0x192, 0x401)])), Ok(vec![flat, second]));
        assert_eq!(controls(&with_two(&[(0x191, 0x400), (0x192, 0x400)])), Err(PIXEL_INPUT_DIFFERS.to_string()));
        // A different registered parameter still differs.
        assert_eq!(controls(&with_pairs(&[(0x191, 0x401)])), Err(PIXEL_INPUT_DIFFERS.to_string()));
        // Without saved arrays (no P004 words), today's path: the registered pairs alone.
        let mut bare = with_pairs(&[(0x191, 0x400)]);
        for stage in [&mut bare.vs, bare.ps.as_mut().unwrap()] {
            let len = stage.header.len();
            stage.header.truncate(len - 4);
        }
        assert_eq!(controls(&bare), Ok(vec![flat]));
        let mut bare = capture.clone();
        for stage in [&mut bare.vs, bare.ps.as_mut().unwrap()] {
            let len = stage.header.len();
            stage.header.truncate(len - 4);
        }
        assert_eq!(controls(&bare), Err(PIXEL_INPUT_CONTROL.to_string()));
    }

    #[test]
    fn only_a_pixel_input_control_refusal_lets_the_offline_build_continue() {
        assert!(!refusal_stops_build(PIXEL_INPUT_CONTROL));
        for other in ["pixel_input_control ", "Pixel_input_control", "recipe_missing",
            "program shader store ids differ from the manifest", ""] {
            assert!(refusal_stops_build(other), "{other:?} must stop the build");
        }
    }

    fn execution_modes(words: &[u32]) -> Vec<rspirv::spirv::ExecutionMode> {
        let module = rspirv::dr::load_words(words).unwrap();
        module.execution_modes.iter().filter_map(|ins| match ins.operands.get(1) {
            Some(rspirv::dr::Operand::ExecutionMode(mode)) => Some(*mode),
            _ => None,
        }).collect()
    }

    #[test]
    fn a_32_bit_export_has_the_one_form_whatever_the_record_says() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let root = Temp::new();
        // EXP MRT0 with all four channels, done; s_endpgm: the registers it exports are never written, so the code says nothing of
        // the number type and the stage writes every class (`MRT_SPLIT`); the record's class (CB_COLOR0_INFO) and its origin
        // make no difference to the canonical spec.
        let code = || vec![0xf800080f, 0, 0xbf810000];
        let one = MrtSpec { export_format: 1, class: rdna::translate::MRT_SPLIT, swz: 0 };
        for (class, tag) in [(2u8, "unformed:saved_frame"), (0, "unformed:saved_frame"), (1, "unformed:saved_frame"), (2, "unformed:registered_bytes")] {
            let (_, program) = import_fixture(&root.0, captured_ps(code(), 0, 1, true, class), tag);
            assert_eq!(program.ps.as_ref().unwrap().key_spec().unwrap().mrt[0], one);
            let facts = Sources::check(&program).unwrap().sources.unwrap().ps_facts.unwrap();
            assert_eq!(facts.mrt_mask, 1);
        }
        // Formats that name their type ignore the record's class.
        let (_, typed) = import_fixture(&root.0, captured_ps(vec![0xf8000c0f, 0, 0xbf810000], 0, 7, true, 0), "unformed:saved_frame");
        assert_eq!(typed.ps.as_ref().unwrap().key_spec().unwrap().mrt[0], MrtSpec { export_format: 7, class: 2, swz: 0 });
    }

    #[test]
    fn canonical_ps_uses_registered_early_and_shader_output_types() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        use rspirv::{dr::Operand, spirv::{Decoration, ExecutionMode, Op, StorageClass}};
        let root = Temp::new();
        for (nibble, signedness) in [(4, None), (5, None), (6, None), (7, Some(0)), (8, Some(1))] {
            for game_early in [false, true] {
                let dsc = u32::from(game_early) << 12;
                let code = vec![0xf8000c0f, 0, 0xbf810000]; // EXP MRT0, compressed, done; s_endpgm
                let (_, program) = import_fixture(&root.0, captured_ps(code, dsc, nibble, true, 0), "unformed:registered_bytes");
                let spec = program.ps.as_ref().unwrap().key_spec().unwrap();
                assert!(!spec.early_ok);
                assert_eq!(spec.early_tests, game_early);
                let source = Sources::check(&program).unwrap().sources.unwrap();
                let words = source.fs.as_deref().unwrap();
                assert_eq!(execution_modes(words).contains(&ExecutionMode::EarlyFragmentTests), game_early);
                assert_eq!(source.ps_facts.unwrap().mrt_mask, 1);
                let module = rspirv::dr::load_words(words).unwrap();
                let find = |id| module.types_global_values.iter().find(|ins| ins.result_id == Some(id)).unwrap();
                let output = module.annotations.iter().find_map(|ins| match ins.operands.as_slice() {
                    [Operand::IdRef(id), Operand::Decoration(Decoration::Location), Operand::LiteralBit32(0)]
                        if find(*id).operands.first() == Some(&Operand::StorageClass(StorageClass::Output)) => Some(*id),
                    _ => None,
                }).unwrap();
                let ty = find(find(output).result_type.unwrap());
                let Operand::IdRef(vector) = ty.operands[1] else { panic!("wanted output pointer") };
                let Operand::IdRef(scalar) = find(vector).operands[0] else { panic!("wanted output vector") };
                let component = find(scalar);
                match signedness {
                    None => assert_eq!(component.class.opcode, Op::TypeFloat),
                    Some(signed) => {
                        assert_eq!(component.class.opcode, Op::TypeInt);
                        assert_eq!(component.operands[1], Operand::LiteralBit32(signed));
                    }
                }
            }
        }

        let (_, depth) = import_fixture(&root.0, captured_ps(vec![0xf8000881, 0, 0xbf810000], 0x1001, 0, true, 0), "unformed:registered_bytes");
        let source = Sources::check(&depth).unwrap().sources.unwrap();
        let modes = execution_modes(source.fs.as_deref().unwrap());
        assert!(modes.contains(&ExecutionMode::DepthReplacing));
        // The game's own DEPTH_BEFORE_SHADER (control bit 12) beside a depth export keeps the early tests (cgshdpsorderjoin); the export reaches no test.
        assert!(modes.contains(&ExecutionMode::EarlyFragmentTests));
        let (_, late) = import_fixture(&root.0, captured_ps(vec![0xf8000881, 0, 0xbf810000], 0x1, 0, true, 0), "unformed:registered_bytes");
        let modes = execution_modes(Sources::check(&late).unwrap().sources.unwrap().fs.as_deref().unwrap());
        assert!(modes.contains(&ExecutionMode::DepthReplacing) && !modes.contains(&ExecutionMode::EarlyFragmentTests), "no game bit: no early tests with a depth export");

        let (_, raw) = import_fixture(&root.0, captured_ps(vec![0xf800080f, 0, 0xbf810000], 0, 9, true, 0), "unformed:registered_bytes");
        assert_eq!(raw.ps.as_ref().unwrap().key_spec().unwrap().mrt[0], MrtSpec { export_format: 9, class: rdna::translate::MRT_SPLIT, swz: 0 });
        assert!(Sources::check(&raw).is_ok());
        let (_, null) = import_fixture(&root.0, captured_ps(vec![0xf8000890, 0, 0xbf810000], 0, 9, true, 0), "unformed:registered_bytes");
        let source = Sources::check(&null).unwrap().sources.unwrap();
        assert_eq!(source.ps_facts, Some(PsFacts::default()));
    }

    #[test]
    fn legacy_draw_variants_validate_then_coalesce_into_one_program() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let root = Temp::new();
        let code = vec![0xf8000890, 0, 0xbf810000];
        let mut variants = Vec::new();
        for (early, class, suffix) in [(false, 0, "-:0"), (true, 2, "u-------:1"), (true, 1, "i-------:1")] {
            let capture = captured_ps(code.clone(), 0, 4, early, class);
            let tags = format!("k1:000000000000000b:0000000000000016:0:-:0.00000000.00000004.0.0.0:{suffix}");
            variants.push(import_fixture(&root.0, capture, &tags));
        }
        let mut mismatched = variants[0].0.clone();
        mismatched.store_ids = variants[1].0.store_ids.clone();
        assert!(matches!(read_program(&root.0, &mismatched), Err(reason) if reason == "program shader store ids differ from the manifest"));
        let mut conflict = variants.clone();
        conflict[1].1.flags ^= 1;
        assert!(coalesce(conflict).unwrap_err().contains("conflicting canonical program"));
        let canonical = coalesce(variants).unwrap();
        assert_eq!(canonical.len(), 1);
        assert!(matches!(canonical[0].1.store_ids.first(), Some(NativeTag::Id(_))));
        assert_eq!(check_sources(&canonical, |_| {}, |_| {}, |_, _, _| Ok(())).unwrap().len(), 1);
    }

    #[test]
    fn offline_stage_recipes_reload_with_the_pair_and_each_field_intact() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        use crate::gpu::{exec, shaders};
        use crate::gpu::native_pass::direct::store_id::{HeaderInputs, PixelInputs, RegisteredStage, StoreId, VertexInputs};
        use std::num::NonZeroU64;

        let root = Temp::new();
        let folder = Folder::new(&root.0.join("native"), &identity()).unwrap();
        let mut program = super::super::tests::sample();
        let mut ps = super::super::tests::sample().vs;
        ps.spec = ps.spec.replacen("s2 v ", "s2 f ", 1);
        pixel_header(&mut ps, 0x10, 0);
        // Resolve a V# and a scalar through the same user pointer.
        program.vs.code = vec![0xf4080100, 0xfa000000, 0xf4000200, 0xfa000010, 0xbf8cc07f,
            0xe0301000, 0x80010100, 0x7e040208, 0xbf810000];
        program.vs.code_hash = shaders::hash_words(&program.vs.code);
        let mut spec = program.vs.key_spec().unwrap();
        spec.wave64 = false;
        spec.user_sgprs = 2;
        spec.resources = vec![rdna::translate::ResSpec::Buffer { format: 0, dst_sel: 0 }];
        program.vs.spec = spec.to_words();
        let translate = |p: &super::super::StageRecord| shaders::translate_code_unkept(&p.code, p.code_hash, p.key_spec().unwrap()).unwrap();
        let vs = translate(&program.vs);
        let fs = translate(&ps);
        (program.flags, program.sgpr_pc, program.bindings) = exec::draw::a7_layout(&vs, Some(&fs), true);
        program.push = true;
        for (stage, t) in [(&mut program.vs, &vs), (&mut ps, &fs)] {
            stage.spirv_hash = super::super::words_hash(&spirv_code::module_code_for_objects(&t.out.spirv));
            stage.write_bits = Some(t.plan.resources.iter().map(|r| {
                assert_eq!(r.kind, rdna::analysis::ResKind::Buffer);
                super::super::ResourceWriteBits { written: r.written, global: Some(false) }
            }).collect());
        }
        let vertex = RegisteredStage { content: NonZeroU64::new(1).unwrap(), ps_shader_control: None,
            inputs: HeaderInputs::Vertex(VertexInputs { wave64: false, instance_location: None }) };
        let pixel = RegisteredStage { content: NonZeroU64::new(2).unwrap(), ps_shader_control: Some(0x10),
            inputs: HeaderInputs::Pixel(PixelInputs { wave64: false, input_addr: 0, export_formats: 0,
                early_tests: false, depth_export_format: 0, export_control: 0 }) };
        let id = StoreId::new(vertex, Some(pixel)).unwrap();
        program.store_ids = super::super::NativeTags::from([super::super::NativeTag::Id(id)]);
        program.ps = Some(ps);
        let pair = program.id();
        program.write(&root.0).unwrap();
        let program = Program::read(&root.0, pair).unwrap();
        let checked = Sources::check(&program).unwrap();
        assert!(checked.hashes_match);
        let source = checked.sources.unwrap();
        let make_header = |stage, next_stage, spirv_hash| BinaryHeader { stage, next_stage, spirv_hash,
            bindings_hash: super::super::bindings_hash(program.flags, &program.bindings), subgroup_size: 0, ps_facts: PsFacts::default() };
        let headers = Headers {
            vs: make_header(1, 16, program.vs.spirv_hash),
            fs: Some(make_header(16, 0, program.ps.as_ref().unwrap().spirv_hash)),
        };
        let binaries = Binaries { vs: vec![1], fs: Some(vec![2]), recipes: source.recipes.clone() };
        folder.write_pair(pair, headers, binaries).unwrap();
        let loaded = attempt(&folder, pair, headers, None, |b| b.validate(&program), |b| {
            assert_eq!((&b.vs[..], b.fs.as_deref()), (&[1][..], Some(&[2][..])));
            Ok(((), 0))
        }).result.unwrap().1;
        assert_eq!(loaded.vs, source.recipes.vs);
        assert_eq!(loaded.fs, source.recipes.fs);
        let codes = [program.vs.code.clone(), program.ps.as_ref().unwrap().code.clone()];
        for ((rows, t), code) in [(&loaded.vs, vs), (&loaded.fs.unwrap(), fs)].into_iter().zip(codes) {
            use recipe::{RecipeOp, RecipeRow};
            // Every stage closes with its Stores row: what its own code scans to.
            let (tail, rows) = rows.split_last().unwrap();
            let (found, count) = kinds::scan(&code).unwrap();
            assert_eq!(*tail, RecipeRow { op: RecipeOp::Stores, flags: 0, a: found.0, b: count, c: kinds::VERSION });
            use rdna::analysis::{Prov, Ptr};
            let vertex = t.spec.stage == rdna::translate::Stage::Vertex;
            let mut expected = vec![
                RecipeRow { op: RecipeOp::Stage, flags: if t.spec.stage == rdna::translate::Stage::Vertex { 1 } else { 16 },
                    a: u32::from(t.spec.user_sgprs) << 16, b: if vertex { 3 } else { 0 },
                    c: rdna::translate::sgpr_data_dwords(&t.plan) },
                RecipeRow { op: RecipeOp::Sgpr, flags: 0, a: t.out.bindings[0].binding,
                    b: t.out.sgpr_pc.unwrap_or(u32::MAX), c: rdna::translate::code_base_offset(&t.plan) },
            ];
            let offsets = rdna::translate::load_offsets(&t.plan);
            let root = |expected: &mut Vec<RecipeRow>| {
                let index = expected.len() as u32;
                expected.push(RecipeRow { op: RecipeOp::UserPointer, flags: 0, a: 0, b: 0, c: 0 });
                index
            };
            for (i, load) in t.plan.loads.iter().enumerate() {
                assert_eq!(load.ptr, Ptr::User(0));
                let pointer = root(&mut expected);
                expected.push(RecipeRow { op: RecipeOp::Load, flags: u16::from(t.plan.load_data[i]),
                    a: pointer, b: load.offset, c: offsets[i] | load.dwords << 16 });
            }
            if vertex {
                let resource = &t.plan.resources[0];
                let flags = (u16::from(resource.read) << 5) | (u16::from(t.plan.blocks[0]) << 8);
                expected.push(RecipeRow { op: RecipeOp::Resource, flags, a: 0, b: rdna::translate::res_info_offset(&t.plan), c: 0 });
                for prov in &resource.dwords {
                    let Prov::Mem(Ptr::User(0), offset) = *prov else { panic!("unexpected source {prov:?}") };
                    let pointer = root(&mut expected);
                    expected.push(RecipeRow { op: RecipeOp::MemoryWord, flags: 0, a: pointer, b: offset, c: 0 });
                }
                assert_eq!(t.out.bindings[1].kind, rdna::translate::BindingKind::Buffer(0));
                expected.push(RecipeRow { op: RecipeOp::Binding, flags: 0, a: t.out.bindings[1].binding, b: 0, c: 1 });
            }
            assert_eq!(rows, &expected);
        }
    }

    /// A program of `code` as the sample vertex stage with the saved SPIR-V hash `spirv_hash`.
    fn program_of(code: Vec<u32>, spirv_hash: Option<u64>) -> Program {
        let mut program = super::super::tests::sample();
        let stage = &mut program.vs;
        stage.code_hash = crate::gpu::shaders::hash_words(&code);
        stage.code = code;
        let translation = crate::gpu::shaders::translate_code_unkept(&stage.code, stage.code_hash, stage.key_spec().unwrap()).unwrap();
        let module = spirv_code::module_code_for_objects(&translation.out.spirv);
        stage.spirv_hash = spirv_hash.unwrap_or_else(|| super::super::words_hash(&module));
        stage.write_bits = Some(Vec::new());
        (program.flags, program.sgpr_pc, program.bindings) = exec::draw::a7_layout(&translation, None, program.push);
        program
    }

    /// FLAT `flat_store_dword`, then SMEM `s_store_dword`, then the end: stores the translator drops.
    fn storing_code() -> Vec<u32> {
        let op = |table: rdna::tables::Table, name: &str| table.iter().find(|(_, n)| *n == name).unwrap().0 as u32;
        vec![0x37 << 26 | op(rdna::tables::FLAT, "flat_store_dword") << 18, 1 << 8,
            0x3d << 26 | op(rdna::tables::SMEM, "s_store_dword") << 18, 0, 0xbf810000]
    }

    #[test]
    fn the_stores_record_leaves_the_translators_spirv_byte_equal() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        // (The module takes the device's modes (`offer_modes::current`, set once by any test that makes a device): the golden is the
        // module with none, which the guard above gives this thread whatever a device test in the process did.)
        // `GOLDEN` is `words_hash` of the module `spirv_code::module_code_for_objects` makes for these
        // programs, taken at d3b4c918 (before the store record existed). The sample is a lone
        // `s_endpgm`; the stores are dropped by the translator, so both modules are the same.
        const GOLDEN: u64 = 0xdf8844a491b31817;
        let cases = [
            (vec![0xbf810000u32], kinds::StoreKinds(0), 1),
            (storing_code(), kinds::StoreKinds(kinds::FLAT | kinds::SMEM_ADDRESS), 3),
        ];
        for (code, expected, count) in cases {
            let program = program_of(code.clone(), Some(GOLDEN));
            let direct = crate::gpu::shaders::translate_code_unkept(&code, program.vs.code_hash, program.vs.key_spec().unwrap()).unwrap();
            let module = spirv_code::module_code_for_objects(&direct.out.spirv).into_owned();
            assert_eq!(super::super::words_hash(&module), GOLDEN, "the translation changed");
            let checked = Sources::check(&program).unwrap();
            assert!(checked.hashes_match, "the saved hash is the one from before the change");
            let source = checked.sources.unwrap();
            assert_eq!(source.vs, module, "byte for byte");
            let bytes = |words: &[u32]| words.iter().flat_map(|word| word.to_le_bytes()).collect::<Vec<u8>>();
            assert_eq!(bytes(&source.vs), bytes(&module));
            assert_eq!(recipe::stores(&source.recipes.vs), Some((expected, count)));
        }
    }

    #[test]
    fn the_kinds_row_names_each_stage_and_the_pair_flag() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let program = program_of(storing_code(), None);
        let source = Sources::check(&program).unwrap().sources.unwrap();
        assert_eq!(kinds_line(9, &source.recipes),
            format!("A7 STORE_KINDS prog=0000000000000009 vs={:x} vs_insts=3 fs=- fs_insts=- no_address_stores=no", kinds::FLAT | kinds::SMEM_ADDRESS));
        // A row of another version reads as unknown.
        let mut other = source.recipes.clone();
        other.vs.last_mut().unwrap().c += 1;
        assert!(kinds_line(9, &other).contains("vs=? vs_insts=? fs=- fs_insts=- no_address_stores=no"));
        assert_eq!(kinds_check_line((3, 0)), "A7 STORE_KINDS_CHECK same=3 differ=0");
    }

    #[test]
    fn a_tampered_mask_differs_on_reload_and_fails_without_repair() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let root = Temp::new();
        let folder = Folder::new(&root.0, &identity()).unwrap();
        let program = program_of(storing_code(), None);
        let source = Sources::check(&program).unwrap().sources.unwrap();
        let head = BinaryHeader { stage: 1, next_stage: 0, spirv_hash: program.vs.spirv_hash,
            bindings_hash: super::super::bindings_hash(program.flags, &program.bindings), subgroup_size: 0, ps_facts: PsFacts::default() };
        let headers = Headers { vs: head, fs: None };
        let tally = std::cell::Cell::new((0, 0));
        let reload = |id: u64| attempt::<()>(&folder, id, headers, None, |b| reload_check(&program, b, &tally),
            |_| Ok(((), 0)));
        // The saved row as the build made it: same.
        folder.write_pair(1, headers, Binaries { vs: vec![1], fs: None, recipes: source.recipes.clone() }).unwrap();
        assert!(reload(1).result.is_ok());
        assert_eq!(tally.get(), (1, 0));
        // The mask changed to a value that still validates (one more LDS bit): differs.
        let mut tampered = source.recipes.clone();
        tampered.vs.last_mut().unwrap().a ^= kinds::LDS;
        folder.write_pair(2, headers, Binaries { vs: vec![1], fs: None, recipes: tampered }).unwrap();
        let error = reload(2).result.err().unwrap();
        assert!(matches!(&error, ReloadError::Failed(reason) if reason == "recipe_store_kinds_differ"), "{error:?}");
        assert!(!error.needs_repair());
        assert_eq!(error.result(), "failed:record");
        assert_eq!(tally.get(), (1, 1));
        assert_eq!(kinds_check_line((0, 1)), "A7 STORE_KINDS_CHECK same=0 differ=1");
        // A changed instruction count differs too, and a missing row fails validation first.
        let mut count = source.recipes.clone();
        count.vs.last_mut().unwrap().b += 1;
        folder.write_pair(3, headers, Binaries { vs: vec![1], fs: None, recipes: count }).unwrap();
        assert!(reload(3).result.is_err());
        assert_eq!(tally.get(), (1, 2));
    }

    #[test]
    fn intact_b004_is_refused_by_version_before_validation_and_the_loader() {
        use super::super::{BINARY_MAGIC, BINARY_MAGIC_V4, Bytes, put_bytes, put_u32, put_u64, seal};
        let root = Temp::new();
        let folder = Folder::new(&root.0, &identity()).unwrap();
        let id = 7;
        let head = BinaryHeader { stage: 1, next_stage: 0, spirv_hash: 8, bindings_hash: 9, subgroup_size: 32, ps_facts: PsFacts::default() };
        let headers = Headers { vs: head, fs: None };
        let path = folder.binary_path(id, "vs").unwrap();
        fs::create_dir_all(&folder.dir).unwrap();
        // A B004 file as the previous build wrote it: the same layout, including its Stores row.
        let mut old = BINARY_MAGIC_V4.to_vec();
        put_bytes(&mut old, folder.identity.as_bytes());
        put_u32(&mut old, head.stage);
        put_u32(&mut old, head.next_stage);
        put_u64(&mut old, head.spirv_hash);
        put_u64(&mut old, head.bindings_hash);
        put_u32(&mut old, head.subgroup_size);
        put_u64(&mut old, id);
        let rows = binary(1).recipes.vs;
        recipe::write(&mut old, &rows).unwrap();
        put_bytes(&mut old, &[42]);
        seal(&mut old);
        assert_eq!(Bytes::checked(&old, BINARY_MAGIC_V4).unwrap().bytes(8192).unwrap(), folder.identity.as_bytes());
        fs::write(&path, &old).unwrap();
        let result: Attempt<()> = attempt(&folder, id, headers, None,
            |_| panic!("B004 reached recipe validation"), |_| panic!("B004 reached the Vulkan callback"));
        let error = result.result.err().unwrap();
        assert!(matches!(error, ReloadError::Version("DSA7B004")));
        assert_eq!(error.result(), "failed:binary_version");
        assert!(!error.needs_repair());
        assert_eq!(result.create_us, 0);
        assert_eq!(fs::read(&path).unwrap(), old, "the old file is left as it was");
        assert_eq!(folder.older_version(id, false), "DSA7B004");
        assert_eq!(folder.older_version(id, true), "DSA7B004");

        // A B004 reader rejects the new envelope.
        folder.write_pair(id, headers, binary(42)).unwrap();
        let new = fs::read(&path).unwrap();
        assert!(new.starts_with(b"DSA7B005") && new.starts_with(BINARY_MAGIC));
        assert_eq!(Bytes::checked(&new, BINARY_MAGIC_V4).err().as_deref(), Some("wrong file magic"));
        assert_eq!(folder.older_version(id, false), "unknown");
    }

    #[test]
    fn an_old_binary_under_a_later_capture_alias_cannot_be_repaired() {
        let root = Temp::new();
        let folder = Folder::new(&root.0, &identity()).unwrap();
        fs::create_dir_all(&folder.dir).unwrap();
        let old = folder.binary_path(3, "fs").unwrap();
        fs::write(&old, super::super::BINARY_MAGIC_V4).unwrap();
        let result = folder.modules(1, &[2, 3], true);
        assert!(matches!(result, Err(ReloadError::Version("DSA7B004"))));
        let Err(error) = result else { unreachable!() };
        assert!(!error.needs_repair());
    }

    #[test]
    fn both_reload_paths_check_b004_before_reading_a_pixel_capture() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        use super::super::{BINARY_MAGIC_V4, put_bytes, put_u32, put_u64, seal};
        let root = Temp::new();
        let input = root.0.join("capture");
        let folder = Folder::new(&root.0.join("store"), &identity()).unwrap();
        let mut capture = captured_ps(vec![0xf8000890, 0, 0xbf810000], 0, 0, false, 0);
        let sources = Sources::check(&capture).unwrap().sources.unwrap();
        let stage = capture.ps.as_mut().unwrap();
        // The older capture is valid but its shader header lacks SPI_SHADER_Z_FORMAT.
        stage.header.truncate(stage.header.len() - 8);
        stage.header[0x1b] -= 1;
        let row = PairRow {
            id: capture.id(), vs: capture.vs.id(), ps: capture.ps.as_ref().map(super::super::StageRecord::id),
            draws: 1, store_ids: capture.store_ids.clone(),
        };
        capture.write(&input).unwrap();
        assert_eq!(read_program(&input, &row).unwrap_err(), "pixel_header");
        let family = Family(1, 2);
        let mut manifest = Manifest::default();
        manifest.pairs.insert(family, vec![row.clone()]);
        manifest.counts.insert(family, super::super::Counts {
            draws: 1, recorded: 1, dropped: 0, busy: 0, cap: 0, unreadable: 0, missing: 0,
        });
        manifest.write(&input, false).unwrap();

        let mut old = BINARY_MAGIC_V4.to_vec();
        put_bytes(&mut old, folder.identity.as_bytes());
        put_u32(&mut old, 16); // fragment
        put_u32(&mut old, 0);
        put_u64(&mut old, sources.modules().fs.unwrap().0);
        put_u64(&mut old, 0);
        put_u32(&mut old, 32);
        put_u64(&mut old, row.id);
        recipe::write(&mut old, sources.recipes.fs.as_ref().unwrap()).unwrap();
        put_bytes(&mut old, &[42]);
        seal(&mut old);
        fs::create_dir_all(&folder.dir).unwrap();
        fs::write(folder.binary_path(row.id, "fs").unwrap(), &old).unwrap();

        // The CLI loader returns this warning. Startup uses the same capture read and logs the found version.
        let warning = load_programs(&input, family, Some(&folder)).unwrap_err();
        assert_eq!(warning, format!("A7 STORE_VERSION prog={:016x} found=DSA7B004 expected=DSA7B005", row.id));
        assert!(matches!(folder.read_capture(&input, row.id, true), Err(ReloadError::Version("DSA7B004"))));
    }

    #[test]
    fn the_compiled_index_does_not_grant_unpublished_aliases() {
        let mut program = super::super::tests::sample();
        let recorded = "k2:000000000000000b:0000000000000000:0:-:-";
        let other = "k2:000000000000001b:0000000000000000:0:-:-";
        let index = ModuleIndex {
            modules: Modules { vs_hash: 0, fs: None },
            ids: super::super::native::decode(recorded).unwrap(),
        };
        program.store_ids = index.ids.clone();
        assert!(index.accepts(&program));
        program.store_ids = super::super::native::decode(other).unwrap();
        assert!(!index.accepts(&program));
    }

    #[test]
    fn rebuild_kept_family_on_vulkan() {
        let _device = crate::mem::test_state::DEVICE.lock();
        // Opt in through lane_test with the capture, B004 reference, fresh output and family.
        let Some(input) = std::env::var_os("DS_C2S_B005_INPUT").map(PathBuf::from) else { return };
        let reference = PathBuf::from(std::env::var_os("DS_C2S_B005_REFERENCE").unwrap());
        let output = PathBuf::from(std::env::var_os("DS_C2S_B005_OUTPUT").unwrap());
        let family: Family = std::env::var("DS_C2S_B005_FAMILY").unwrap().parse().unwrap();
        let cache = PathBuf::from(fs::read_to_string(input.join("boot-cache.txt")).unwrap().trim_end());
        assert!(!output.exists(), "use a fresh B005 store folder");
        let reference_before = existing(&reference);
        for build in [true, false] {
            run(Request { build, prepare: false, compute: false, shared: None, whole: None, lax: false, input: input.clone(), store: output.clone(), family }, &cache, &cache).unwrap();
        }

        let identity = Identity::query(runtime_vk::ctx()).unwrap();
        let old = Folder::new(&reference, &identity).unwrap();
        let new = Folder::new(&output, &identity).unwrap();
        let baseline_words = output.join("b004-words");
        fs::create_dir(&baseline_words).unwrap();
        let mut ids = std::collections::BTreeSet::new();
        let manifest = Manifest::read(&input).unwrap();
        for row in manifest.complete(family).unwrap() {
            let captured = Program::read(&input, row.id).unwrap();
            let canonical = read_program(&input, row).unwrap();
            for tag in &canonical.store_ids {
                if let NativeTag::Id(id) = tag { ids.insert(*id); }
            }
            let id = canonical.id();
            let rebuilt = new.modules(id, &[row.id], true).unwrap();
            assert!(rebuilt.accepts(&canonical));
            assert!(matches!(old.modules(id, &[row.id], true), Err(ReloadError::Version("DSA7B004"))));
            let modules = rebuilt.modules;
            let headers = Headers::new(runtime_vk::ctx(), &canonical, modules);
            let loaded = new.read(id, headers).unwrap();
            assert_eq!(modules.fs.unwrap().1.mrt_mask, 0);
            for (name, stage, rows) in [
                ("vs", &captured.vs, loaded.recipes.vs.as_slice()),
                ("fs", captured.ps.as_ref().unwrap(), loaded.recipes.fs.as_deref().unwrap()),
            ] {
                let translation = crate::gpu::shaders::translate_code_unkept(&stage.code, stage.code_hash, stage.key_spec().unwrap()).unwrap();
                let words = spirv_code::module_code_for_objects(&translation.out.spirv);
                let hash = super::super::words_hash(&words);
                // B004 stores opaque driver binaries. Reproduce its input and bind the
                // reproduction to the hash in the checksummed B004 envelope.
                let bytes = fs::read(old.binary_path(row.id, name).unwrap()).unwrap();
                let mut record = super::super::Bytes::checked(&bytes, super::super::BINARY_MAGIC_V4).unwrap();
                assert_eq!(record.bytes(8192).unwrap(), old.identity.as_bytes());
                assert_eq!(record.u32().unwrap(), if name == "vs" { 1 } else { 16 });
                record.u32().unwrap(); // next stage
                assert_eq!(record.u64().unwrap(), hash);
                assert_eq!(stage.spirv_hash, hash);
                record.u64().unwrap(); // bindings hash
                record.u32().unwrap(); // subgroup size
                assert_eq!(record.u64().unwrap(), row.id);
                let old_rows = recipe::read(&mut record).unwrap();
                assert_eq!(rows.last(), old_rows.last(), "B004 and B005 Stores rows");
                fs::write(baseline_words.join(format!("{:016x}-{name}.spv", row.id)),
                    words.iter().flat_map(|word| word.to_le_bytes()).collect::<Vec<_>>()).unwrap();
                println!("A7 SPIRV_REFERENCE capture={:016x} prog={id:016x} stage={name} hash={hash:016x}", row.id);
            }
        }
        assert_eq!(ids.len(), manifest.complete(family).unwrap().len());
        assert!(existing_line(&reference_before, &existing(&reference)).1);
    }

    fn identity() -> Identity {
        Identity {
            uuid: [0x1a; 16], binary_version: 11, pipeline_cache_uuid: [0; 16], modes: 0,
        }
    }

    #[test]
    fn refuses_a_translator_environment_switch() {
        // The child receives a real env switch without changing the test process.
        const MARK: &str = "A7_GATE_TEST_CHILD";
        if std::env::var_os(MARK).is_some() {
            assert_eq!(trcache::translator_switch(), Some("DS_LOOP_LIMIT"));
            assert!(translator_gate(trcache::translator_switch()).unwrap_err().contains("DS_LOOP_LIMIT"));
            return;
        }
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "gpu::native_pass::direct::store::tool::tests::refuses_a_translator_environment_switch"])
            .env_clear().env(MARK, "1").env("DS_LOOP_LIMIT", "1").output().unwrap();
        assert!(status.status.success());
        assert!(String::from_utf8_lossy(&status.stdout).contains("1 passed"));
    }

    #[test]
    fn fake_loader_repairs_only_the_current_driver_once() {
        let root = Temp::new();
        let current = identity();
        let mut past = identity();
        past.binary_version -= 1;
        let folder = Folder::new(&root.0, &current).unwrap();
        let other = Folder::new(&root.0, &past).unwrap();
        let head = BinaryHeader { stage: 1, next_stage: 0, spirv_hash: 8, bindings_hash: 9, subgroup_size: 32, ps_facts: PsFacts::default() };
        let headers = Headers { vs: head, fs: None };
        other.write_pair(7, headers, binary(55)).unwrap();
        other.publish_identity().unwrap();
        folder.write_pair(8, headers, binary(3)).unwrap();
        folder.publish_identity().unwrap();
        let missing: Attempt<()> = attempt(&folder, 7, headers, None, |_| Ok(()), |_| panic!("missing files cannot reach the loader"));
        assert!(matches!(missing.result, Err(ReloadError::Missing)));
        let fake = |b: &Binaries| if b.vs == [42] { Ok(((), 12)) } else { Err((vk::Result::INCOMPATIBLE_SHADER_BINARY_EXT, 7)) };
        let mismatch = attempt(&folder, 8, headers, None, |_| Ok(()), fake);
        assert!(matches!(mismatch.result, Err(ReloadError::Incompatible)));
        assert_eq!(mismatch.create_us, 7);
        assert!(repair(&folder, vec![7], |id| *id, |_| Err("transient write failure".into())).is_err());
        assert!(repair(&folder, vec![7], |id| *id, |work| {
            assert_eq!(work, &[7]);
            folder.write_pair(7, headers, binary(42))?;
            folder.publish_identity()
        }).unwrap());
        assert!(repair(&folder, vec![7, 8], |id| *id, |work| {
            assert_eq!(work, &[8]);
            folder.write_pair(8, headers, binary(42))?;
            folder.publish_identity()
        }).unwrap());
        assert!(!repair(&folder, vec![7, 8], |id| *id, |_| panic!("must not compile twice")).unwrap());
        assert!(attempt(&folder, 7, headers, None, |_| Ok(()), fake).result.is_ok());
        assert!(attempt(&folder, 8, headers, None, |_| Ok(()), fake).result.is_ok());
        assert_eq!(other.read(7, headers).unwrap().vs, [55]);
        assert!(matches!(other.read(8, headers), Err(ReloadError::Missing)));
    }

    #[test]
    fn partial_rebuild_cannot_publish_an_old_driver_binary() {
        let root = Temp::new();
        let old_driver = identity();
        let mut new_driver = identity();
        // (Another pipeline cache id: the driver's own validity id for what it made, not a version number read by the store.)
        new_driver.pipeline_cache_uuid[0] ^= 1;
        let old = Folder::new(&root.0, &old_driver).unwrap();
        let new = Folder::new(&root.0, &new_driver).unwrap();
        assert_ne!(old.dir, new.dir);
        let head = BinaryHeader { stage: 1, next_stage: 0, spirv_hash: 8, bindings_hash: 9, subgroup_size: 32, ps_facts: PsFacts::default() };
        let headers = Headers { vs: head, fs: None };
        old.write_pair(1, headers, binary(31)).unwrap();
        old.write_pair(2, headers, binary(32)).unwrap();
        old.publish_identity().unwrap();
        new.write_pair(1, headers, binary(41)).unwrap();
        new.publish_identity().unwrap();

        assert_eq!(new.read(1, headers).unwrap().vs, [41]);
        assert!(matches!(new.read(2, headers), Err(ReloadError::Missing)));
        assert_eq!(old.read(2, headers).unwrap().vs, [32]);

        let driver = checksum(new.identity.as_bytes());
        let old_marker = child(&new.dir, format!("repair-{driver:016x}-0000000000000002.txt")).unwrap();
        fs::write(old_marker, new.identity.as_bytes()).unwrap();
        assert!(repair(&new, vec![2], |id| *id, |work| {
            assert_eq!(work, &[2]);
            new.write_pair(2, headers, binary(42))
        }).unwrap());
        assert_eq!(new.read(2, headers).unwrap().vs, [42]);

        fs::copy(old.binary_path(2, "vs").unwrap(), new.binary_path(2, "vs").unwrap()).unwrap();
        assert!(matches!(new.read(2, headers), Err(ReloadError::Failed(reason))
            if reason == "shader binary driver identity differs"));
    }

    #[test]
    fn existing_store_check_only_observes_metadata() {
        let dir = Temp::new();
        let file = dir.0.join("source");
        fs::write(&file, b"before").unwrap();
        let before = existing(&dir.0);
        assert!(existing_line(&before, &existing(&dir.0)).1);
        fs::write(&file, b"after").unwrap();
        let new_time = std::time::SystemTime::now() + std::time::Duration::from_secs(2);
        fs::OpenOptions::new().write(true).open(&file).unwrap().set_modified(new_time).unwrap();
        assert!(!existing_line(&before, &existing(&dir.0)).1);
    }

    #[test]
    fn existing_store_check_needs_a_readable_root() {
        let dir = Temp::new();
        let missing = dir.0.join("missing");
        assert_eq!(existing(&missing).unwrap_err().kind(), io::ErrorKind::NotFound);
        assert!(!existing_line(&existing(&missing), &existing(&missing)).1);
        let empty = dir.0.join("empty");
        fs::create_dir(&empty).unwrap();
        let stats = existing(&empty).unwrap();
        assert_eq!(stats.files, 0);
        // A subfolder that vanishes below the root is still skipped.
        fs::create_dir(empty.join("sub")).unwrap();
        assert_eq!(existing(&empty).unwrap().files, 0);
    }
}
