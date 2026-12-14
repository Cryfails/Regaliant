//! The shared native shader store: one folder of programs keyed by what they are, for every saved frame.
//!
//! A pair record's id (`Program::id`) hashes the whole saved header, and a saved header holds relocated
//! user-data pointers, so the same code and spec under two saves gets two ids. The shared store keys a
//! pair by `SharedKey` instead: the hash of exactly what the build reads (code, canonical spec, the pixel
//! stage's shader control word, the saved-frame flag, the layout). Raw header bytes, shader store ids and
//! write bits are left out; `publish` compares the write bits and the build's results when two builds meet
//! under one key, and a difference is a named conflict, never an overwrite.
//!
//! Layout, under `<root>/<driver folder>/<binary magic>-<translator hash>/`:
//! - `entries/<K>/`: `record.a7p` (the canonical record) with `<K>-vs|fs-<driver>.bin|.spv` and
//!   `<K>-<driver>.index`, named by K so the per-save readers work on the folder unchanged. A compute
//!   entry holds `<K>.a7cp` and `<K>-cs-<driver>.bin`.
//! - `refused/<K>.txt`: the name the lookup answers for a key the build refused (one line).
//! - `conflicts/<K>-<pid>-<seq>.txt`: two builds of one key disagreed in the field the file names.
//! - `tmp/`: entries and refusals being written. An entry is committed by one rename of its folder
//!   that never replaces a target (`MoveFileExW` without `MOVEFILE_REPLACE_EXISTING`).
//!
//! `<root>/saves/<save>.keys` lists the keys a save uses (`g <K>` graphics, `c <K>` compute); a replay loads only those.

use super::super::store_id::{Fnv, recorded_shader_control};
use super::tool::Folder;
use super::vulkan::Identity;
use super::{BINARY_MAGIC, Bytes, MAX_BINARY_BYTES, Program, atomic_write, binary_magic_name, child, put_u32, put_u64, read_limited, recipe, resolved};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

pub(crate) const STORE_KEY_CONFLICT: &str = "store_key_conflict";
pub(crate) const STORE_KEY_MISMATCH: &str = "store_key_mismatch";
/// The store has no folder for this device's identity and this translator (`SharedRoot::open`): the store was built for another device
/// (its enabled extensions and features, translation modes or driver) or by another translator, or not at all.
pub(crate) const STORE_IDENTITY_ABSENT: &str = "store_identity_absent";
/// A key of a save's list has neither an entry nor a stored refusal in a store whose identity folder exists: the build never decided it.
pub(crate) const STORE_ENTRY_ABSENT: &str = "store_entry_absent";

/// What a graphics pair is, as far as the build can tell: the key of its shared entry.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(crate) struct SharedKey(pub(crate) u64);

/// Where a record's render target classes come from, as the key holds it (the byte after the pixel stage's fields).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Origin {
    /// A formed store id or a legacy record: no classes of its own (0).
    Other,
    /// A saved frame's draw (`unformed:saved_frame`): its classes read from the draw's registers (1).
    SavedFrame,
    /// A record of the game's own shader files (`wholeset`): its classes enumerated (2). Never equal to an entry of
    /// another origin.
    GameFile,
}

impl Origin {
    pub(super) fn of(canon: &Program) -> Self {
        if canon.from_game_file() { Self::GameFile } else if canon.from_saved_frame() { Self::SavedFrame } else { Self::Other }
    }

    fn byte(self) -> u8 {
        match self { Self::Other => 0, Self::SavedFrame => 1, Self::GameFile => 2 }
    }
}

impl SharedKey {
    /// The key of a canonical record (the output of `tool::canonical_program`). The translation reads only
    /// the code and the spec (`translate_code_unkept`); the loader reads the header only for the pixel
    /// stage's shader control word. Nothing else of the header is in the key.
    pub(super) fn of(canon: &Program) -> Result<SharedKey, String> {
        Self::of_origin(canon, Origin::of(canon))
    }

    /// `of`, with the origin byte asked for: the key a draw's own record of the same canonical content has
    /// (`Origin::SavedFrame`), which is how a draw finds its entry in the whole-game set.
    pub(super) fn of_origin(canon: &Program, origin: Origin) -> Result<SharedKey, String> {
        let control = match &canon.ps {
            Some(ps) => Some(recorded_shader_control(&ps.header).ok_or("shader_control_differs")?),
            None => None,
        };
        let mut hash = Fnv::new();
        hash.bytes(b"SK1");
        hash.u64(canon.vs.code_hash);
        hash.u32(canon.vs.code.len() as u32);
        hash.u32(canon.vs.spec.len() as u32);
        hash.bytes(canon.vs.spec.as_bytes());
        match (&canon.ps, control) {
            (Some(ps), Some(control)) => {
                hash.bytes(&[1]);
                hash.u64(ps.code_hash);
                hash.u32(ps.code.len() as u32);
                hash.u32(ps.spec.len() as u32);
                hash.bytes(ps.spec.as_bytes());
                hash.u32(control);
            }
            _ => {
                hash.bytes(&[0]);
                hash.u64(0);
            }
        }
        let origin = origin.byte();
        hash.bytes(&[origin, u8::from(canon.push), u8::from(canon.sgpr_pc)]);
        hash.u32(canon.flags);
        hash.u32(canon.bindings.len() as u32);
        for binding in &canon.bindings {
            for word in binding.words() {
                hash.u32(word);
            }
        }
        Ok(SharedKey(hash.finish()))
    }
}

/// What kind of entry a key names.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Kind {
    Graphics,
    Compute,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Added {
    New,
    Already,
}

/// One driver's folder of the shared store.
pub(super) struct SharedRoot {
    dir: PathBuf,
    identity: String,
}

/// `<root>/saves/<name>.keys`'s lines.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(crate) struct KeyList {
    pub graphics: BTreeSet<u64>,
    pub compute: BTreeSet<u64>,
    /// Compute programs the build's lowering refused, by (registered content hash, wave64): the refusal's name.
    /// Rows `r <code hash> <wave64 0|1> <name>`. An id the shapes named differently is not here (a lookup stays `store_miss`).
    pub refused: BTreeMap<(u64, bool), String>,
    /// The store input's own refusal of a dispatch it made no shape for, by the dispatch packet's address: rows `d <packet> <name>`.
    pub dispatch: BTreeMap<u64, String>,
    /// Ids named by two different refusals in this build: never written, never listed.
    pub(super) ambiguous: BTreeSet<(u64, bool)>,
}

static NEXT: AtomicU64 = AtomicU64::new(0);

/// Where a build may write. `m1-store/shared` is the place the shared store lives (G181); it is add-only, so any build may
/// add to it (`publish_entry` never replaces). Any other root is a NEW folder directly under `m1-store/`: it is empty or
/// absent, or it holds only this build's own translator folders (a second save built into the same root), so a root
/// made by another build, and any other folder (a capture input, a per-save store), is never written into another
/// root's name. The old pipeline cache (`pipelines`) is never a root, and a `bindless-` name needs something after the dash.
pub(super) fn check_location(root: &Path) -> Result<PathBuf, String> {
    let resolved = resolved(root)?;
    let parts: Vec<String> = resolved.components().map(|c| c.as_os_str().to_string_lossy().to_lowercase()).collect();
    let refuse = || Err(format!("the store builds only into m1-store/shared or a new folder directly under m1-store, not {}", root.display()));
    let [.., store, name] = parts.as_slice() else { return refuse() };
    if store != "m1-store" || name.is_empty() || (name.starts_with("bindless-") && !is_bindless_name(name)) || parts.iter().any(|part| part == "pipelines") {
        return refuse();
    }
    if name == "shared" || owns_or_empty(&resolved) {
        return Ok(resolved);
    }
    refuse()
}

/// Whether `root` is absent or empty, or holds only `saves/` and driver folders that hold only this build's translator folder.
fn owns_or_empty(root: &Path) -> bool {
    let hash = rdna::SOURCE_HASH;
    let mine = format!("{}-{}", binary_magic_name(), &hash[..hash.len().min(16)]);
    let entries = match fs::read_dir(root) {
        Ok(entries) => entries,
        Err(e) => return e.kind() == io::ErrorKind::NotFound,
    };
    for entry in entries {
        let Ok(entry) = entry else { return false };
        let Ok(kind) = entry.file_type() else { return false };
        if !kind.is_dir() {
            return false;
        }
        if entry.file_name() == "saves" {
            continue;
        }
        let Ok(inner) = fs::read_dir(entry.path()) else { return false };
        for tail in inner {
            let Ok(tail) = tail else { return false };
            let Ok(kind) = tail.file_type() else { return false };
            let name = tail.file_name();
            if name == super::wholetool::SET_RECORD && kind.is_file() {
                continue;
            }
            if name.to_string_lossy() != mine || !kind.is_dir() {
                return false;
            }
        }
    }
    true
}

fn is_bindless_name(name: &str) -> bool {
    name.len() > "bindless-".len() && name.starts_with("bindless-")
}

/// Whether `root` is a store of bindless programs (a folder `m1-store/bindless-*`). Decided by the name alone.
pub(crate) fn is_bindless_root(root: &Path) -> bool {
    root.file_name().and_then(|n| n.to_str()).is_some_and(|n| is_bindless_name(&n.to_lowercase()))
        && root.parent().and_then(Path::file_name).and_then(|n| n.to_str()).is_some_and(|n| n.eq_ignore_ascii_case("m1-store"))
}

fn hex(k: u64) -> String {
    format!("{k:016x}")
}

pub(super) fn namespace(root: &Path, identity: &Identity) -> Result<PathBuf, String> {
    let hash = rdna::SOURCE_HASH;
    let tail = format!("{}-{}", binary_magic_name(), &hash[..hash.len().min(16)]);
    child(&child(root, identity.folder_name())?, tail)
}

impl SharedRoot {
    /// The folder of this driver and translator under `root` (made if absent when `create`).
    pub(super) fn open(root: &Path, identity: &Identity, create: bool) -> Result<Self, String> {
        let dir = namespace(root, identity)?;
        let shared = Self { dir, identity: identity.text() };
        if create {
            for sub in ["entries", "refused", "conflicts", "tmp"] {
                fs::create_dir_all(child(&shared.dir, sub)?).map_err(|e| e.to_string())?;
            }
        } else if !fs::metadata(&shared.dir).is_ok_and(|meta| meta.is_dir()) {
            // A reader of a store that was not built for this device's identity finds nothing under any key: it says so by name, with the
            // folder it looked for, not an empty store (one `stat` per open).
            return Err(format!("{STORE_IDENTITY_ABSENT}: {}", shared.dir.display()));
        }
        Ok(shared)
    }

    pub(super) fn identity(&self) -> &str {
        &self.identity
    }

    pub(super) fn entry_dir(&self, k: u64) -> Result<PathBuf, String> {
        child(&self.dir, Path::new("entries").join(hex(k)))
    }

    /// The per-save readers over entry `k`: its folder, named by K.
    pub(super) fn entry_folder(&self, k: u64) -> Result<Folder, String> {
        Ok(Folder { dir: self.entry_dir(k)?, identity: self.identity.clone() })
    }

    fn refused_path(&self, k: u64) -> Result<PathBuf, String> {
        child(&self.dir, Path::new("refused").join(format!("{}.txt", hex(k))))
    }

    pub(super) fn refusal_receipt_path(&self, file: &str) -> Result<PathBuf, String> {
        child(&self.dir, Path::new("refused").join(file))
    }

    /// Refusal receipts are add-only like refusal names. A second store build
    /// cannot replace or re-attest a receipt from an earlier one.
    pub(super) fn publish_refusal_receipt(&self, path: &Path, bytes: &[u8]) -> Result<(), String> {
        // MoveFileExW needs a verbatim absolute path past MAX_PATH. The
        // receipt's specialization suffix can make a normal store path that long.
        let relative = path.strip_prefix(&self.dir).map_err(|error| error.to_string())?;
        let dir = fs::canonicalize(&self.dir).map_err(|error| error.to_string())?;
        let path = dir.join(relative);
        let seq = NEXT.fetch_add(1, Ordering::Relaxed);
        let temp = child(&dir, Path::new("tmp").join(format!("receipt-{}-{seq}", std::process::id())))?;
        fs::write(&temp, bytes).map_err(|error| error.to_string())?;
        match move_new(&temp, &path) {
            Ok(()) => Ok(()),
            Err(error) => {
                let _ = fs::remove_file(&temp);
                match read_limited(&path, bytes.len()) {
                    Ok(existing) if existing == bytes => Ok(()),
                    Ok(_) => Err("lowering_receipt_conflict".into()),
                    Err(_) => Err(error.to_string()),
                }
            }
        }
    }

    /// A new folder in `tmp/` an entry is written into, then handed to `publish_entry`.
    pub(super) fn new_stage(&self, k: u64) -> Result<PathBuf, String> {
        let seq = NEXT.fetch_add(1, Ordering::Relaxed);
        let dir = child(&self.dir, Path::new("tmp").join(format!("{}-{}-{seq}", hex(k), std::process::id())))?;
        fs::create_dir(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        Ok(dir)
    }

    pub(super) fn has_entry(&self, k: u64) -> bool {
        self.entry_dir(k).is_ok_and(|dir| fs::symlink_metadata(dir).is_ok())
    }

    /// The refusal name stored for `k`, if any.
    pub(super) fn refusal(&self, k: u64) -> Result<Option<String>, String> {
        match read_limited(&self.refused_path(k)?, 4096) {
            Ok(bytes) => {
                let text = std::str::from_utf8(&bytes).map_err(|_| "invalid refusal text")?;
                Ok(Some(text.lines().next().unwrap_or("").to_owned()))
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(e.to_string()),
        }
    }

    pub(super) fn has_refusal(&self, k: u64) -> bool {
        self.refused_path(k).is_ok_and(|path| fs::symlink_metadata(path).is_ok())
    }

    /// Every key a conflict file names.
    pub(super) fn conflict_keys(&self) -> Result<BTreeSet<u64>, String> {
        let dir = child(&self.dir, "conflicts")?;
        let entries = match fs::read_dir(&dir) {
            Ok(entries) => entries,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(BTreeSet::new()),
            Err(e) => return Err(e.to_string()),
        };
        let mut keys = BTreeSet::new();
        for entry in entries {
            let name = entry.map_err(|e| e.to_string())?.file_name().to_string_lossy().into_owned();
            if let Some(k) = name.get(..16).and_then(|text| u64::from_str_radix(text, 16).ok()) {
                keys.insert(k);
            }
        }
        Ok(keys)
    }

    fn note_conflict(&self, k: u64, field: &str) -> Result<(), String> {
        let seq = NEXT.fetch_add(1, Ordering::Relaxed);
        let path = child(&self.dir, Path::new("conflicts").join(format!("{}-{}-{seq}.txt", hex(k), std::process::id())))?;
        fs::write(&path, format!("key={}\nfield={field}\n", hex(k))).map_err(|e| e.to_string())?;
        eprintln!("A7 STORE_KEY_CONFLICT key={} field={field}", hex(k));
        Ok(())
    }

    /// Stored entries and refusals, for the report.
    pub(super) fn counts(&self) -> (usize, usize) {
        let directory = |sub: &str| child(&self.dir, sub).ok().and_then(|dir| fs::read_dir(dir).ok());
        let entries = directory("entries").map_or(0, |items| items.count());
        let refusals = directory("refused").map_or(0, |items| {
            items.flatten().filter(|item| item.path().extension().is_some_and(|ext| ext == "txt")).count()
        });
        (entries, refusals)
    }

    /// The names left in `tmp/`.
    pub(super) fn stage_leftovers(&self) -> usize {
        child(&self.dir, "tmp").ok().and_then(|dir| fs::read_dir(dir).ok()).map_or(0, |d| d.count())
    }
}

/// Renames `from` to `to` and fails if `to` exists (no `MOVEFILE_REPLACE_EXISTING`); the rename is flushed through.
/// `fs::rename` is never used here: it replaces the target.
fn move_new(from: &Path, to: &Path) -> io::Result<()> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Storage::FileSystem::{MOVEFILE_WRITE_THROUGH, MoveFileExW};
    let wide = |p: &Path| p.as_os_str().encode_wide().chain(std::iter::once(0)).collect::<Vec<u16>>();
    let (from, to) = (wide(from), wide(to));
    // A virus scanner can hold the new folder for a moment: a sharing or access error with no target is tried again.
    let mut last = io::Error::from(io::ErrorKind::Other);
    for attempt in 0..5 {
        if unsafe { MoveFileExW(from.as_ptr(), to.as_ptr(), MOVEFILE_WRITE_THROUGH) } != 0 {
            return Ok(());
        }
        last = io::Error::last_os_error();
        let busy = matches!(last.raw_os_error(), Some(5 | 32));
        let target = String::from_utf16_lossy(&to[..to.len() - 1]);
        if !busy || fs::symlink_metadata(&target).is_ok() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(20 << attempt));
    }
    Err(last)
}

type Facts = Vec<(&'static str, Vec<u8>)>;

/// The recipe and header facts of a binary, without its driver blob (which can differ between compiles).
fn binary_facts(path: &Path) -> Result<(Vec<u8>, Vec<u8>), String> {
    let bytes = read_limited(path, MAX_BINARY_BYTES + 8 * 1024 + 80 + 16 * recipe::MAX_ROWS).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut input = Bytes::checked(&bytes, BINARY_MAGIC)?;
    input.bytes(8 * 1024)?;
    let mut head = Vec::new();
    put_u32(&mut head, input.u32()?);
    put_u32(&mut head, input.u32()?);
    put_u64(&mut head, input.u64()?);
    put_u64(&mut head, input.u64()?);
    put_u32(&mut head, input.u32()?);
    put_u32(&mut head, input.u32()?);
    put_u64(&mut head, input.u64()?);
    let rows = recipe::read(&mut input)?;
    let mut text = Vec::new();
    recipe::write(&mut text, &rows).map_err(str::to_owned)?;
    Ok((head, text))
}

/// The facts two builds of one key must agree in, by name: the record's spec words and write bits, the SPIR-V
/// of each stage, and each binary's header fields and recipe rows.
fn facts(folder: &Folder, k: u64, kind: Kind) -> Result<Facts, String> {
    let mut out = Facts::new();
    match kind {
        Kind::Graphics => {
            let record = Program::decode(&read_limited(&child(&folder.dir, "record.a7p")?, super::MAX_PROGRAM_BYTES).map_err(|e| format!("record.a7p: {e}"))?)?;
            out.push(("vs_spec", record.vs.spec.clone().into_bytes()));
            let mut bits = Vec::new();
            record.vs.encode_write_bits(&mut bits);
            out.push(("vs_write_bits", bits));
            out.push(("has_ps", vec![u8::from(record.ps.is_some())]));
            if let Some(ps) = &record.ps {
                out.push(("ps_spec", ps.spec.clone().into_bytes()));
                let mut bits = Vec::new();
                ps.encode_write_bits(&mut bits);
                out.push(("ps_write_bits", bits));
            }
            let stages: &[(&str, &'static str, &'static str, &'static str)] = if record.ps.is_some() {
                &[("vs", "vs_spirv", "vs_header", "vs_rows"), ("fs", "fs_spirv", "fs_header", "fs_rows")]
            } else {
                &[("vs", "vs_spirv", "vs_header", "vs_rows")]
            };
            for &(stage, spirv, header, rows) in stages {
                out.push((spirv, read_limited(&folder.module_path(k, stage)?, MAX_BINARY_BYTES).map_err(|e| format!("{spirv}: {e}"))?));
                let (head, text) = binary_facts(&folder.binary_path(k, stage)?)?;
                out.push((header, head));
                out.push((rows, text));
            }
        }
        Kind::Compute => {
            out.push(("record", read_limited(&child(&folder.dir, format!("{}.a7cp", hex(k)))?, 4 * MAX_BINARY_BYTES).map_err(|e| format!("record: {e}"))?));
            let (head, text) = binary_facts(&folder.binary_path(k, "cs")?)?;
            out.push(("cs_header", head));
            out.push(("cs_rows", text));
        }
    }
    Ok(out)
}

fn first_difference(a: &Facts, b: &Facts) -> Option<&'static str> {
    if let Some((name, _)) = a.iter().zip(b).find(|(x, y)| x != y).map(|(x, _)| x) {
        return Some(name);
    }
    (a.len() != b.len()).then_some("fact_count")
}

/// Commits the entry in `stage` (a folder made by `new_stage` and filled in) as `entries/<K>`. The folder is
/// renamed in one step that cannot replace a target. If `<K>` is already there, its facts are compared with the
/// stage's: equal gives `Already` and drops the stage; a difference keeps the existing entry, writes a conflict
/// file naming the field, and answers `store_key_conflict`.
pub(super) fn publish_entry(root: &SharedRoot, k: u64, stage: &Path, kind: Kind) -> Result<Added, String> {
    let target = root.entry_dir(k)?;
    match move_new(stage, &target) {
        Ok(()) => {
            if kind == Kind::Graphics {
                super::reuse::stages_published(stage, &target, k);
            }
            Ok(Added::New)
        }
        Err(moved) => {
            if fs::symlink_metadata(&target).is_err() {
                return Err(format!("publish {}: {moved}", hex(k)));
            }
            let mine = facts(&Folder { dir: stage.to_owned(), identity: root.identity.clone() }, k, kind)?;
            let theirs = facts(&root.entry_folder(k)?, k, kind)?;
            let difference = first_difference(&mine, &theirs);
            fs::remove_dir_all(stage).map_err(|e| format!("{}: {e}", stage.display()))?;
            match difference {
                None => Ok(Added::Already),
                Some(field) => {
                    root.note_conflict(k, field)?;
                    Err(STORE_KEY_CONFLICT.into())
                }
            }
        }
    }
}

/// Stores a refusal of `k` with the same create-only rename. A stored refusal that says something else is a conflict.
pub(super) fn publish_refusal(root: &SharedRoot, k: u64, reason: &str) -> Result<Added, String> {
    let seq = NEXT.fetch_add(1, Ordering::Relaxed);
    let tmp = child(&root.dir, Path::new("tmp").join(format!("{}-{}-{seq}.txt", hex(k), std::process::id())))?;
    fs::write(&tmp, format!("{reason}\n")).map_err(|e| e.to_string())?;
    match move_new(&tmp, &root.refused_path(k)?) {
        Ok(()) => Ok(Added::New),
        Err(moved) => {
            let _ = fs::remove_file(&tmp);
            match root.refusal(k)? {
                None => Err(format!("refuse {}: {moved}", hex(k))),
                Some(old) if old == reason => Ok(Added::Already),
                Some(_) => {
                    root.note_conflict(k, "reason")?;
                    Err(STORE_KEY_CONFLICT.into())
                }
            }
        }
    }
}

/// Whether a stored entry of `k` agrees with the canonical record in the cheap facts (spec words and write bits):
/// the check a key that is already present gets in place of a compile. The first field that differs, or None.
pub(super) fn record_difference(root: &SharedRoot, k: u64, canon: &Program) -> Result<Option<&'static str>, String> {
    let folder = root.entry_folder(k)?;
    let old = Program::decode(&read_limited(&child(&folder.dir, "record.a7p")?, super::MAX_PROGRAM_BYTES).map_err(|e| format!("record.a7p: {e}"))?)?;
    let bits = |stage: &super::StageRecord| {
        let mut out = Vec::new();
        stage.encode_write_bits(&mut out);
        out
    };
    if old.vs.spec != canon.vs.spec {
        return Ok(Some("vs_spec"));
    }
    if bits(&old.vs) != bits(&canon.vs) {
        return Ok(Some("vs_write_bits"));
    }
    match (&old.ps, &canon.ps) {
        (None, None) => {}
        (Some(a), Some(b)) => {
            if a.spec != b.spec {
                return Ok(Some("ps_spec"));
            }
            if bits(a) != bits(b) {
                return Ok(Some("ps_write_bits"));
            }
        }
        _ => return Ok(Some("has_ps")),
    }
    Ok(None)
}

/// Notes a conflict found without a compile (the record facts of a key that was already present).
pub(super) fn note_record_conflict(root: &SharedRoot, k: u64, field: &str) -> Result<(), String> {
    root.note_conflict(k, field)
}

// ---------------------------------------------------------------- the save's key list

/// `<root>/saves/<name>.keys`; the name is one plain file name.
pub(crate) fn keys_path(root: &Path, name: &str) -> Result<PathBuf, String> {
    if name.is_empty() || !name.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.')) || name.starts_with('.') {
        return Err(format!("not a save name: {name}"));
    }
    child(root, Path::new("saves").join(format!("{name}.keys")))
}

impl KeyList {
    pub(super) fn parse(text: &str) -> Result<Self, String> {
        let mut list = Self::default();
        for line in text.lines().filter(|line| !line.trim().is_empty()) {
            let (kind, key) = line.split_once(' ').ok_or("bad key line")?;
            match kind {
                "r" => {
                    let mut f = key.splitn(3, ' ');
                    let hash = u64::from_str_radix(f.next().unwrap_or("").trim(), 16).map_err(|_| "bad key")?;
                    let wave64 = match f.next() { Some("0") => false, Some("1") => true, _ => return Err("bad wave".into()) };
                    let name = f.next().map(str::trim).filter(|n| !n.is_empty()).ok_or("bad refusal name")?;
                    list.refused.insert((hash, wave64), name.to_owned());
                }
                "d" => {
                    let (packet, name) = key.split_once(' ').ok_or("bad dispatch row")?;
                    let packet = u64::from_str_radix(packet.trim(), 16).map_err(|_| "bad key")?;
                    let name = name.trim();
                    if name.is_empty() { return Err("bad refusal name".into()); }
                    list.dispatch.insert(packet, name.to_owned());
                }
                "g" | "c" => {
                    let key = u64::from_str_radix(key.trim(), 16).map_err(|_| "bad key")?;
                    if kind == "g" { list.graphics.insert(key); } else { list.compute.insert(key); }
                }
                _ => return Err("bad key kind".into()),
            };
        }
        Ok(list)
    }

    /// Records that the lowering refused the program (`hash`, `wave64`) by `name`. A second, different name for the
    /// same id removes it: the lookup then stays `store_miss` (no guess between two refusals).
    pub(super) fn refuse(&mut self, hash: u64, wave64: bool, name: &str) {
        let id = (hash, wave64);
        if self.ambiguous.contains(&id) {
            return;
        }
        match self.refused.get(&id) {
            Some(have) if have != name => {
                self.refused.remove(&id);
                self.ambiguous.insert(id);
            }
            Some(_) => {}
            None => {
                self.refused.insert(id, name.to_owned());
            }
        }
    }

    pub(super) fn render(&self) -> String {
        let mut out = String::new();
        for k in &self.graphics {
            out.push_str(&format!("g {}\n", hex(*k)));
        }
        for k in &self.compute {
            out.push_str(&format!("c {}\n", hex(*k)));
        }
        for ((hash, wave64), name) in &self.refused {
            out.push_str(&format!("r {} {} {name}\n", hex(*hash), u8::from(*wave64)));
        }
        for (packet, name) in &self.dispatch {
            out.push_str(&format!("d {} {name}\n", hex(*packet)));
        }
        out
    }

    /// The list stored for the save, or empty if there is none yet.
    pub(crate) fn read(root: &Path, name: &str) -> Result<Self, String> {
        match read_limited(&keys_path(root, name)?, 64 * 1024 * 1024) {
            Ok(bytes) => Self::parse(std::str::from_utf8(&bytes).map_err(|_| "invalid key list")?),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(Self::default()),
            Err(e) => Err(e.to_string()),
        }
    }

    /// The union of every list in `<root>/saves/` (read only; empty when there is none).
    pub(super) fn read_all(root: &Path) -> Result<Self, String> {
        let dir = child(root, "saves")?;
        let entries = match fs::read_dir(&dir) {
            Ok(entries) => entries,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Self::default()),
            Err(e) => return Err(e.to_string()),
        };
        let mut all = Self::default();
        for entry in entries {
            let entry = entry.map_err(|e| e.to_string())?;
            let file = entry.file_name().to_string_lossy().into_owned();
            let Some(name) = file.strip_suffix(".keys") else { continue };
            let list = Self::read(root, name)?;
            all.graphics.extend(list.graphics);
            all.compute.extend(list.compute);
            // A program the build refused by name keeps that name for its misses; two lists that name it differently drop it
            // (a lookup then stays `store_miss`: no guess between two refusals), as one build's own list does.
            all.ambiguous.extend(list.ambiguous);
            for (id, why) in list.refused {
                match all.refused.get(&id) {
                    Some(have) if *have != why => {
                        all.ambiguous.insert(id);
                    }
                    _ => {
                        all.refused.insert(id, why);
                    }
                }
            }
        }
        let ambiguous = all.ambiguous.clone();
        all.refused.retain(|id, _| !ambiguous.contains(id));
        Ok(all)
    }

    pub(super) fn write(&self, root: &Path, name: &str) -> Result<(), String> {
        let path = keys_path(root, name)?;
        fs::create_dir_all(path.parent().ok_or("no folder")?).map_err(|e| e.to_string())?;
        atomic_write(&path, self.render().as_bytes()).map_err(|e| e.to_string())
    }
}

/// The refusal of a key that has no entry: its stored refusal's name, else `store_entry_absent`.
pub(super) fn absent_key_refusal(stored: Option<String>) -> &'static str {
    match stored {
        Some(why) => intern(&why),
        None => STORE_ENTRY_ABSENT,
    }
}

/// The text of a refusal as a name a lookup can give back (`&'static str`): one allocation per distinct name.
pub(crate) fn intern(name: &str) -> &'static str {
    use std::sync::Mutex;
    static NAMES: Mutex<BTreeSet<&'static str>> = Mutex::new(BTreeSet::new());
    let mut names = NAMES.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(found) = names.get(name) {
        return found;
    }
    let leaked: &'static str = Box::leak(name.to_owned().into_boxed_str());
    names.insert(leaked);
    leaked
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::tests::{Temp, sample};
    use super::super::vulkan::{Binaries, Headers, Modules, Sources};
    use super::super::{BinaryHeader, Binding, PsFacts, StageRecord, kinds, recipe::{RecipeOp, RecipeRow, Recipes}};
    use rdna::translate::{MrtSpec, PsInput};

    pub(super) fn identity() -> Identity {
        Identity {
            uuid: [0xab; 16], binary_version: 27, pipeline_cache_uuid: [0; 16], modes: 0,
        }
    }

    /// A pixel stage: the fixed prefix and the context pairs `pairs` (register, value), then `sh` pairs.
    fn pixel(control: u32, sh: &[(u32, u32)]) -> StageRecord {
        let mut stage = sample().vs;
        stage.spec = stage.spec.replacen("s2 v ", "s2 f ", 1);
        stage.header[0x1b] = 1;
        stage.header[0x1c] = sh.len() as u8;
        stage.header.extend_from_slice(&0x203u32.to_le_bytes());
        stage.header.extend_from_slice(&control.to_le_bytes());
        for &(reg, value) in sh {
            stage.header.extend_from_slice(&reg.to_le_bytes());
            stage.header.extend_from_slice(&value.to_le_bytes());
        }
        stage
    }

    fn canon(control: u32, sh: &[(u32, u32)]) -> Program {
        let mut program = sample();
        program.ps = Some(pixel(control, sh));
        program.store_ids = [super::super::NativeTag::Unformed(super::super::super::store_id::Unformed::SavedFrame)].into();
        program
    }

    fn with_ps_spec(mut program: Program, edit: impl FnOnce(&mut rdna::translate::Spec)) -> Program {
        let ps = program.ps.as_mut().unwrap();
        let mut spec = ps.key_spec().unwrap();
        edit(&mut spec);
        ps.spec = spec.to_words();
        program
    }

    #[test]
    fn the_origin_byte_keeps_every_existing_key_and_a_game_file_key_is_its_own() {
        use super::super::super::store_id::Unformed;
        let base = canon(0x10, &[(0x006, 0x1000)]);
        // A saved frame's key is what it was (origin byte 1); asking for that origin by name gives the same key.
        assert_eq!(SharedKey::of(&base), SharedKey::of_origin(&base, Origin::SavedFrame));
        // A legacy record (no origin tag) keeps byte 0.
        let mut legacy = base.clone();
        legacy.store_ids = Default::default();
        assert_eq!(Origin::of(&legacy), Origin::Other);
        assert_ne!(SharedKey::of(&legacy), SharedKey::of(&base));
        // The game file's key is a third, and a record tagged so has it with no ask.
        let game = SharedKey::of_origin(&base, Origin::GameFile).unwrap();
        assert_ne!(Some(game), SharedKey::of(&base).ok());
        assert_ne!(Some(game), SharedKey::of(&legacy).ok());
        let mut tagged = base.clone();
        tagged.store_ids = [super::super::NativeTag::Unformed(Unformed::GameFile)].into();
        assert_eq!(SharedKey::of(&tagged), Ok(game));
        assert!(tagged.classes_explicit());
    }

    #[test]
    fn t1_the_key_ignores_the_relocated_pointer_words_and_changes_with_what_the_build_reads() {
        let key = |p: &Program| SharedKey::of(p).unwrap();
        let base = canon(0x10, &[(0x006, 0x1000), (0x080, 0x2000)]);
        // The same code and spec under another save: only the relocated user-data pointers differ (and the header's third word).
        let mut other = canon(0x10, &[(0x006, 0x9990), (0x080, 0x7770)]);
        other.vs.header[4] = 0x55;
        assert_ne!(base.ps.as_ref().unwrap().header, other.ps.as_ref().unwrap().header);
        assert_eq!(key(&base), key(&other));
        // The pair record id does tell them apart: this is why a shared store cannot be keyed by it.
        assert_ne!(base.id(), other.id());
        // What the build reads changes the key.
        let mut slot = base.clone();
        slot.vs.spec = {
            let mut spec = slot.vs.key_spec().unwrap();
            spec.base_instance_sgpr = Some(10);
            spec.to_words()
        };
        assert_ne!(key(&slot), key(&base));
        let input = with_ps_spec(base.clone(), |spec| spec.ps_inputs = vec![PsInput { param: 3, flat: false, default: None }]);
        assert_ne!(key(&input), key(&base));
        let flat = with_ps_spec(base.clone(), |spec| spec.ps_inputs = vec![PsInput { param: 3, flat: true, default: None }]);
        assert_ne!(key(&flat), key(&input));
        let class = with_ps_spec(base.clone(), |spec| spec.mrt[0] = MrtSpec { export_format: 4, class: 1, swz: 0 });
        let other_class = with_ps_spec(base.clone(), |spec| spec.mrt[0] = MrtSpec { export_format: 4, class: 2, swz: 0 });
        assert_ne!(key(&class), key(&base));
        assert_ne!(key(&class), key(&other_class));
        assert_ne!(key(&canon(0x11, &[(0x006, 0x1000), (0x080, 0x2000)])), key(&base));
        let mut push = base.clone();
        push.push = true;
        assert_ne!(key(&push), key(&base));
        let mut layout = base.clone();
        layout.bindings.push(Binding { slot: 0, kind: 7, count: 1, stages: 1 });
        assert_ne!(key(&layout), key(&base));
        // A pixel stage without its shader control word has no key.
        let mut bare = base.clone();
        bare.ps.as_mut().unwrap().header[0x1b] = 0;
        assert_eq!(SharedKey::of(&bare), Err("shader_control_differs".to_string()));
        // A vertex-only pair is a pair of its own.
        let mut alone = base.clone();
        alone.ps = None;
        assert_ne!(key(&alone), key(&base));
    }

    fn head() -> BinaryHeader {
        BinaryHeader { stage: 1, next_stage: 0, spirv_hash: 8, bindings_hash: 9, subgroup_size: 32, ps_facts: PsFacts::default() }
    }

    fn rows() -> Vec<RecipeRow> {
        vec![
            RecipeRow { op: RecipeOp::Stage, flags: 1, a: 0, b: 0, c: 38 },
            RecipeRow { op: RecipeOp::Sgpr, flags: 0, a: 0, b: u32::MAX, c: 32 },
            RecipeRow { op: RecipeOp::Stores, flags: 0, a: 0, b: 1, c: kinds::VERSION },
        ]
    }

    /// A stage folder holding what a build writes for key `k`: a record, a SPIR-V file, a binary and an index.
    /// `spirv` and `blob` are what a different build would change.
    fn stage(root: &SharedRoot, k: u64, spirv: u32, blob: u8) -> PathBuf {
        let dir = root.new_stage(k).unwrap();
        let folder = Folder { dir: dir.clone(), identity: root.identity().to_owned() };
        let mut program = sample();
        program.vs.write_bits = Some(Vec::new());
        program.store_ids = [super::super::NativeTag::Unformed(super::super::super::store_id::Unformed::SavedFrame)].into();
        atomic_write(&dir.join("record.a7p"), &program.encode().unwrap()).unwrap();
        let source = Sources { vs: vec![0x0723_0203, 1, 2, spirv], fs: None, translate_us: 0, recipes: Recipes { vs: rows(), fs: None }, ps_facts: None, receipts: [None, None] };
        folder.write_pair(k, Headers { vs: head(), fs: None }, Binaries { vs: vec![blob; 8], fs: None, recipes: Recipes { vs: rows(), fs: None } }).unwrap();
        folder.publish_modules(k, &program, Modules { vs_hash: 5, fs: None }, &source).unwrap();
        dir
    }

    /// A reader opens only a folder the build made for its identity and translator; any other store root is the named stop, with the
    /// folder it looked for, and the same root once built (`create`) opens for the reader.
    #[test]
    fn open_without_the_identity_folder_is_store_identity_absent() {
        let temp = Temp::new();
        let missing = SharedRoot::open(&temp.0, &identity(), false).err().expect("no folder, no store");
        let expected = child(&child(&temp.0, identity().folder_name()).unwrap(), format!("{}-{}", binary_magic_name(), &rdna::SOURCE_HASH[..rdna::SOURCE_HASH.len().min(16)])).unwrap();
        assert_eq!(missing, format!("{STORE_IDENTITY_ABSENT}: {}", expected.display()));
        // Another device identity is another folder: the store built for one is absent for the other.
        let built = SharedRoot::open(&temp.0, &identity(), true).unwrap();
        assert!(SharedRoot::open(&temp.0, &identity(), false).is_ok(), "the built folder opens for a reader");
        let mut other = identity();
        other.modes = 1;
        assert!(SharedRoot::open(&temp.0, &other, false).err().is_some_and(|e| e.starts_with(STORE_IDENTITY_ABSENT)));
        assert!(built.entry_dir(1).is_ok());
    }

    /// A key with no entry and no stored refusal is `store_entry_absent`; a stored refusal keeps its own name.
    #[test]
    fn a_key_with_no_entry_and_no_refusal_is_store_entry_absent() {
        let temp = Temp::new();
        let root = SharedRoot::open(&temp.0, &identity(), true).unwrap();
        assert_eq!(absent_key_refusal(root.refusal(7).unwrap()), STORE_ENTRY_ABSENT);
        assert_eq!(publish_refusal(&root, 8, "recipe_unavailable"), Ok(Added::New));
        assert_eq!(absent_key_refusal(root.refusal(8).unwrap()), "recipe_unavailable");
    }

    #[test]
    fn t2_a_key_is_published_once_and_a_different_result_under_it_is_a_named_conflict() {
        let temp = Temp::new();
        let root = SharedRoot::open(&temp.0, &identity(), true).unwrap();
        let k = 0x1234_5678_9abc_def0;
        assert_eq!(publish_entry(&root, k, &stage(&root, k, 7, 1), Kind::Graphics), Ok(Added::New));
        let file = root.entry_folder(k).unwrap().binary_path(k, "vs").unwrap();
        let before = fs::read(&file).unwrap();
        // The same build again, with another driver blob: already there, bytes untouched.
        assert_eq!(publish_entry(&root, k, &stage(&root, k, 7, 2), Kind::Graphics), Ok(Added::Already));
        assert_eq!(fs::read(&file).unwrap(), before);
        assert_eq!(root.stage_leftovers(), 0);
        assert!(root.conflict_keys().unwrap().is_empty());
        // Other SPIR-V under the same key: a conflict; the entry stays.
        assert_eq!(publish_entry(&root, k, &stage(&root, k, 8, 1), Kind::Graphics), Err(STORE_KEY_CONFLICT.to_string()));
        assert_eq!(fs::read(&file).unwrap(), before);
        assert_eq!(root.stage_leftovers(), 0);
        assert_eq!(root.conflict_keys().unwrap(), BTreeSet::from([k]));
        let note = fs::read_dir(temp.0.join(identity().folder_name()).join(format!("{}-{}", binary_magic_name(), &rdna::SOURCE_HASH[..16])).join("conflicts"))
            .unwrap().next().unwrap().unwrap().path();
        assert!(fs::read_to_string(note).unwrap().contains("field=vs_spirv"));
        // The loader's answer for the key.
        let mut store = super::super::startup::NativeStore::default();
        store.note_conflicts(root.conflict_keys().unwrap());
        assert_eq!(store.graphics_by_key(k, 1, None, None).err(), Some(STORE_KEY_CONFLICT));
        // A refusal is stored once; the same reason again is already there; another reason is a conflict.
        let j = 0x0fed_cba9_8765_4321;
        assert_eq!(publish_refusal(&root, j, "recipe_unsupported_mode:binding_watchdog"), Ok(Added::New));
        assert_eq!(publish_refusal(&root, j, "recipe_unsupported_mode:binding_watchdog"), Ok(Added::Already));
        assert_eq!(publish_refusal(&root, j, "recipe_unavailable"), Err(STORE_KEY_CONFLICT.to_string()));
        assert_eq!(root.refusal(j).unwrap().as_deref(), Some("recipe_unsupported_mode:binding_watchdog"));
        assert_eq!(root.stage_leftovers(), 0);
    }

    #[test]
    fn t2_two_threads_publishing_one_key_make_exactly_one_new_entry() {
        let temp = Temp::new();
        let root = std::sync::Arc::new(SharedRoot::open(&temp.0, &identity(), true).unwrap());
        let k = 0x7777_0000_1111_2222;
        let stages: Vec<_> = (0..6).map(|i| stage(&root, k, 7, i)).collect();
        let barrier = std::sync::Arc::new(std::sync::Barrier::new(stages.len()));
        let threads: Vec<_> = stages.into_iter().map(|dir| {
            let (root, barrier) = (root.clone(), barrier.clone());
            std::thread::spawn(move || {
                barrier.wait();
                publish_entry(&root, k, &dir, Kind::Graphics)
            })
        }).collect();
        let results: Vec<_> = threads.into_iter().map(|t| t.join().unwrap()).collect();
        assert_eq!(results.iter().filter(|r| **r == Ok(Added::New)).count(), 1, "{results:?}");
        assert_eq!(results.iter().filter(|r| **r == Ok(Added::Already)).count(), 5, "{results:?}");
        assert_eq!(root.stage_leftovers(), 0);
        assert_eq!(root.counts().0, 1);
    }

    #[test]
    fn the_key_list_round_trips_and_the_shared_folder_is_the_only_place_it_lives() {
        let list = KeyList { graphics: [3, 1].into(), compute: [2].into(), ..Default::default() };
        assert_eq!(KeyList::parse(&list.render()).unwrap(), list);
        // Refused ids and the input's dispatch refusals round trip; an old g/c-only file parses to exactly its keys.
        let mut named = list.clone();
        named.refuse(0x10, true, "translator_warning");
        named.refuse(0x10, false, "wave_mode_unproven");
        named.refuse(0x20, true, "a");
        named.refuse(0x20, true, "b");
        named.dispatch.insert(0xabc, "prepare_cs resource 2 dword 0 unresolvable".into());
        assert!(!named.refused.contains_key(&(0x20, true)), "two names for one id leave it unnamed");
        named.refuse(0x20, true, "a");
        assert!(!named.refused.contains_key(&(0x20, true)));
        assert_eq!(KeyList::parse(&named.render()).unwrap().refused.len(), 2);
        assert_eq!(KeyList::parse(&named.render()).unwrap().dispatch, named.dispatch);
        let old = KeyList::parse("g 1
g 3
c 2
").unwrap();
        assert_eq!(old, list);
        assert!(old.refused.is_empty() && old.dispatch.is_empty());
        assert_eq!(old.render(), "g 0000000000000001
g 0000000000000003
c 0000000000000002
");
        assert!(KeyList::parse("x 1\n").is_err());
        assert!(keys_path(Path::new("r"), "../x").is_err());
        assert!(keys_path(Path::new("r"), "title-782062f5").is_ok());
        assert!(check_location(Path::new("G:/a/m1-store/shared")).is_ok());
        assert!(check_location(Path::new("G:/a/m1-store/bindless-0123abcd")).is_ok());
        assert!(check_location(Path::new("G:/a/m1-store/bindless-")).is_err());
        assert!(is_bindless_root(Path::new("G:/a/m1-store/bindless-0123abcd")) && !is_bindless_root(Path::new("G:/a/m1-store/shared")));
        assert!(check_location(Path::new("G:/a/m1-store")).is_err());
    }

    #[test]
    fn a_new_folder_under_m1_store_is_a_root_and_another_builds_root_or_the_pipeline_cache_is_not() {
        let temp = Temp::new();
        let store = temp.0.join("m1-store");
        // A new folder (absent) directly under m1-store, and an empty one.
        assert!(check_location(&store.join("m1u6-abcd")).is_ok());
        fs::create_dir_all(store.join("empty")).unwrap();
        assert!(check_location(&store.join("empty")).is_ok());
        // Not directly under m1-store, and the old pipeline cache's name.
        assert!(check_location(&temp.0.join("elsewhere").join("x")).is_err());
        assert!(check_location(&store.join("pipelines")).is_err());
        assert!(check_location(&store.join("m1u6-abcd").join("pipelines")).is_err());
        // A root this build made (a second save into it) is accepted; the same root under another build's translator is not.
        let mine = format!("{}-{}", binary_magic_name(), &rdna::SOURCE_HASH[..16]);
        fs::create_dir_all(store.join("own").join("driver-1").join(&mine)).unwrap();
        fs::create_dir_all(store.join("own").join("saves")).unwrap();
        assert!(check_location(&store.join("own")).is_ok());
        fs::create_dir_all(store.join("other").join("driver-1").join("DSA7B005-0000000000000000")).unwrap();
        assert!(check_location(&store.join("other")).is_err());
        fs::create_dir_all(store.join("own").join("driver-1").join("DSA7B005-0000000000000000")).unwrap();
        assert!(check_location(&store.join("own")).is_err());
        // A capture input (files at its top) is no root; shared is always one (add-only).
        fs::create_dir_all(store.join("some-input")).unwrap();
        fs::write(store.join("some-input").join("manifest.txt"), "x").unwrap();
        assert!(check_location(&store.join("some-input")).is_err());
        fs::create_dir_all(store.join("shared").join("driver-1").join("DSA7B005-0000000000000000")).unwrap();
        assert!(check_location(&store.join("shared")).is_ok());
    }
}
