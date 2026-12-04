//! The no-game native shader object tool.

use super::vulkan::{self, Binaries, Headers, Identity, Sources};
use super::{BinaryReadError, Family, Manifest, PairRow, Program, atomic_write, child, checksum, independent_path, read_binary, read_limited, reparse, write_binary};
use super::kinds::{self, StoreKinds};
use super::recipe::{self, Recipes};
use crate::gpu::native_pass::direct::device::Device;
use crate::gpu::{exec, trcache, vk as runtime_vk};
use ash::vk;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::time::{Instant, UNIX_EPOCH};

pub(crate) struct Request {
    build: bool,
    input: PathBuf,
    store: PathBuf,
    family: Family,
}

impl Request {
    pub(crate) fn parse(args: &mut impl Iterator<Item = String>) -> Result<Self, String> {
        let usage = "usage: --native-objects build|reload <input> <store> <family>";
        let build = match args.next().as_deref() {
            Some("build") => true,
            Some("reload") => false,
            _ => return Err(usage.into()),
        };
        let input = args.next().filter(|p| !p.is_empty() && !p.starts_with("--")).ok_or(usage)?.into();
        let store = args.next().filter(|p| !p.is_empty() && !p.starts_with("--")).ok_or(usage)?.into();
        let family = args.next().ok_or(usage)?.parse()?;
        Ok(Self { build, input, store, family })
    }
}

pub(super) struct Folder {
    dir: PathBuf,
    identity: String,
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

    fn binary_path(&self, id: u64, stage: &str) -> Result<PathBuf, String> {
        let driver = checksum(self.identity.as_bytes());
        child(&self.dir, format!("{id:016x}-{stage}-{driver:016x}.bin"))
    }

    fn read(&self, id: u64, headers: Headers) -> Result<Binaries, ReloadError> {
        let read = |stage, header| {
            let path = self.binary_path(id, stage).map_err(ReloadError::Failed)?;
            match fs::symlink_metadata(&path) {
                Err(err) if err.kind() == io::ErrorKind::NotFound => Err(ReloadError::Missing),
                Err(err) => Err(ReloadError::Failed(err.to_string())),
                Ok(_) => read_binary(&path, &self.identity, header, id).map_err(|error| match error {
                    BinaryReadError::Version => ReloadError::Version,
                    BinaryReadError::Record(reason) => ReloadError::Failed(reason),
                }),
            }
        };
        let (vs_rows, vs) = read("vs", headers.vs)?;
        let (fs_rows, fs) = headers.fs.map(|header| read("fs", header)).transpose()?.unzip();
        Ok(Binaries { vs, fs, recipes: Recipes { vs: vs_rows, fs: fs_rows } })
    }

    fn write_pair(&self, id: u64, headers: Headers, binaries: Binaries) -> Result<(), String> {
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

    fn publish_identity(&self) -> Result<(), String> {
        let path = child(&self.dir, "identity.txt")?;
        atomic_write(&path, self.identity.as_bytes()).map_err(|e| e.to_string())
    }

    fn lock_writer(&self) -> Result<fs::File, String> {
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
        child(&self.dir, format!("repair-b004-{driver:016x}-{pair:016x}.txt"))
    }
}

#[derive(Debug)]
pub(super) enum ReloadError {
    Missing,
    Version,
    Incompatible,
    Vulkan(vk::Result),
    Failed(String),
}

impl ReloadError {
    fn result(&self) -> String {
        match self {
            Self::Missing => "failed:missing".into(),
            Self::Version => "failed:binary_version".into(),
            Self::Incompatible => "incompatible".into(),
            Self::Vulkan(rc) => format!("failed:{}", rc.as_raw()),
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
    validate: impl FnOnce(&Binaries) -> Result<(), String>,
    load: impl FnOnce(&Binaries) -> Result<(T, u128), (vk::Result, u128)>,
) -> Attempt<T> {
    let read = Instant::now();
    let binaries = folder.read(id, headers).and_then(|binaries| {
        validate(&binaries).map_err(ReloadError::Failed)?;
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
                Err(shader_error(error))
            }
        }
    });
    Attempt { result, read_us, create_us }
}

type Programs = Vec<(PairRow, Program)>;

pub(super) fn read_program(input: &Path, row: &PairRow) -> Result<Program, String> {
    let program = Program::read(input, row.id)?;
    if program.vs.id() != row.vs || program.ps.as_ref().map(super::StageRecord::id) != row.ps {
        return Err("program stages differ from the manifest".into());
    }
    if !row.store_ids.is_subset(&program.store_ids) {
        return Err("program shader store ids differ from the manifest".into());
    }
    Ok(program)
}

fn load_programs(input: &Path, family: Family) -> Result<Programs, String> {
    let manifest = Manifest::read(input)?;
    let extra = Manifest::read_misses(input)?;
    let original = manifest.pairs.get(&family).map_or(&[][..], Vec::as_slice);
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
    for row in &rows {
        match read_program(input, row) {
            Ok(program) => good.push((row.clone(), program)),
            Err(_) => missing.push(format!("{:016x}", row.id)),
        }
    }
    let missing_ids = if missing.is_empty() { "-".into() } else { missing.join(",") };
    let mut ids = std::collections::BTreeSet::new();
    let mut unformed = 0;
    for (row, _) in &good {
        let mut formed = false;
        for &tag in &row.store_ids {
            if let super::NativeTag::Id(id) = tag {
                ids.insert(id);
                formed = true;
            }
        }
        unformed += usize::from(!formed);
    }
    let line = format!("A7 PROGRAMS expected={} found={} missing={missing_ids} store_ids={} unformed={unformed}",
        rows.len(), good.len(), ids.len());
    println!("{line}");
    if !missing.is_empty() || good.is_empty() {
        return Err(line);
    }
    manifest.complete(family)?;
    Ok(good)
}

fn translator_gate(switch: Option<&str>) -> Result<(), String> {
    match switch {
        Some(name) => Err(format!("translator environment switch {name} is set")),
        None => Ok(()),
    }
}

fn check_sources(
    programs: &[(PairRow, Program)], mut report: impl FnMut(&str), mut refuse: impl FnMut(&str),
) -> Result<Vec<Sources>, String> {
    let mut same = 0;
    let mut differ = 0;
    let mut recipe_refused = 0;
    let mut translation_error = None;
    let mut sources = Vec::with_capacity(programs.len());
    let mut max_rows = 0;
    for (row, program) in programs {
        let checked = match Sources::check(program) {
            Ok(checked) => checked,
            Err(reason) => {
                refuse(&format!("A7 SOURCE_REFUSED prog={:016x} reason={reason}", row.id));
                translation_error.get_or_insert(reason);
                continue;
            }
        };
        if checked.hashes_match { same += 1; } else { differ += 1; }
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
    if differ != 0 {
        return Err(line);
    }
    if let Some(reason) = translation_error {
        return Err(reason);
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

fn kinds_check_line(tally: (u32, u32)) -> String {
    format!("A7 STORE_KINDS_CHECK same={} differ={}", tally.0, tally.1)
}

fn compile(
    c: &runtime_vk::Ctx, d: &Device, folder: &Folder,
    programs: &[(PairRow, Program)], measure: bool,
) -> Result<(), String> {
    let sources = check_sources(programs, |line| println!("{line}"), |line| eprintln!("{line}"))?;
    let nonce = measure.then(exec::fresh_module_nonce);
    let mut translate_total = 0;
    let mut create_total = 0;
    let mut nonce_total = 0;
    let mut sizes = Vec::with_capacity(programs.len());
    for ((row, program), source) in programs.iter().zip(&sources) {
        let id = row.id;
        let headers = Headers::new(c, program);
        let (objects, create_us) = source.create(c, d, program, headers).map_err(|e| format!("shader create {id:016x}: {e}"))?;
        let binaries = objects.binaries(&source.recipes).map_err(|e| format!("shader binary {id:016x}: {e}"))?;
        translate_total += source.translate_us;
        create_total += create_us;
        let (vs_words, ps_words) = (source.vs.len(), source.fs.as_ref().map_or(0, Vec::len));
        if measure {
            println!("A7 COLD prog={id:016x} vs_words={vs_words} ps_words={ps_words} translate_us={} create_us={create_us}", source.translate_us);
        }
        sizes.push((id, binaries.vs.len(), binaries.fs.as_ref().map_or(0, Vec::len)));
        folder.write_pair(id, headers, binaries)?;
    }
    folder.publish_identity()?;
    if let Some(nonce) = nonce {
        for ((row, program), mut source) in programs.iter().zip(sources) {
            source.nonce(nonce);
            let (_, create_us) = source.create(c, d, program, Headers::new(c, program))
                .map_err(|e| format!("nonce shader create {:016x}: {e}", row.id))?;
            nonce_total += create_us;
        }
        println!("A7 COLD total programs={} translate_us={translate_total} create_us={create_total} nonce_create_us={nonce_total}", programs.len());
        let mut total = 0;
        for (id, vs, fs) in sizes {
            println!("A7 SIZE prog={id:016x} vs_bytes={vs} fs_bytes={fs}");
            total += vs + fs;
        }
        println!("A7 SIZE total bytes={total}");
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

fn reload(c: &runtime_vk::Ctx, d: &Device, folder: &Folder, programs: Programs) -> Result<(), String> {
    let (mut ok, mut incompatible, mut failed, mut read_total, mut create_total) = (0, 0, 0, 0, 0);
    let mut first_failure = None;
    let mut repair_programs = Vec::new();
    let tally = std::cell::Cell::new((0, 0));
    for (row, program) in programs {
        let headers = Headers::new(c, &program);
        let Attempt { result, read_us, create_us } = attempt(folder, row.id, headers, |b| reload_check(&program, b, &tally), |binaries| {
            vulkan::load(c, d, &program, headers, &binaries.vs, binaries.fs.as_deref())
        });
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
                if let ReloadError::Failed(reason) = error {
                    eprintln!("{reason}");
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
    if let Err(error) = repair(folder, repair_programs, |(row, _)| row.id, |work| compile(c, d, folder, work, false)) {
        eprintln!("{error}");
    }
    first_failure.map_or(Ok(()), Err)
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
        let entries = match fs::read_dir(path) {
            Ok(entries) => entries,
            Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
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
        let id = Identity::query(c);
        println!("A7 DRIVER uuid={} version={} vendor={:x} device={:x} driver_version={:x} driver_id={}",
            id.uuid_hex(), id.binary_version, id.vendor, id.device, id.driver_version, id.driver_id);
        let programs = load_programs(&input, request.family)?;
        let folder = Folder::new(&store, &id)?;
        if request.build {
            let _lock = folder.lock_writer()?;
            compile(c, d, &folder, &programs, true)
        } else {
            reload(c, d, &folder, programs)
        }
    })();
    let (line, unchanged) = existing_line(&before, &existing(protected));
    println!("{line}");
    result.and_then(|()| unchanged.then_some(()).ok_or(line))
}

pub(crate) fn entry(request: Result<Request, String>, protected: &Path, default_store: &Path) -> i32 {
    match request.and_then(|request| run(request, protected, default_store)) {
        Ok(()) => {
            println!("A7 RESULT PASS");
            0
        }
        Err(line) => {
            println!("A7 RESULT FAIL {}", line.lines().next().unwrap_or("unknown error"));
            1
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::BinaryHeader;
    use super::super::tests::Temp;

    fn source_report(bad_recipe: bool, different_hash: bool) -> (bool, Vec<String>, Vec<String>) {
        let mut program = super::super::tests::sample();
        let stage = &mut program.vs;
        let translation = crate::gpu::shaders::translate_code_unkept(
            &stage.code, stage.code_hash, stage.key_spec().unwrap(),
        ).unwrap();
        let module = exec::module_code_for_objects(&translation.out.spirv);
        stage.spirv_hash = super::super::words_hash(&module) ^ u64::from(different_hash);
        stage.write_bits = (!bad_recipe).then(Vec::new);
        (program.flags, program.sgpr_pc, program.bindings) = exec::draw::a7_layout(&translation, None, program.push);
        let row = PairRow {
            id: 7, vs: program.vs.id(), ps: None, draws: 1, store_ids: program.store_ids.clone(),
        };
        let mut reports = Vec::new();
        let mut refusals = Vec::new();
        let result = check_sources(&[(row, program)], |s| reports.push(s.to_owned()), |s| refusals.push(s.to_owned()));
        (result.is_ok(), reports, refusals)
    }

    #[test]
    fn recipe_refusal_preserves_the_equal_spirv_count() {
        let (ok, reports, refusals) = source_report(true, false);
        assert!(!ok);
        assert!(reports.iter().any(|line| line == "A7 SPIRV same=1 differ=0"), "{reports:?}");
        assert!(reports.iter().any(|line| line == "A7 RECIPE_REFUSALS total=1"), "{reports:?}");
        assert_eq!(refusals, ["A7 STORE_RECIPE_REFUSED prog=0000000000000007 reason=recipe_write_bits_absent"]);
    }

    #[test]
    fn spirv_difference_does_not_refuse_a_valid_recipe() {
        let (ok, reports, refusals) = source_report(false, true);
        assert!(!ok);
        assert!(reports.iter().any(|line| line == "A7 SPIRV same=0 differ=1"), "{reports:?}");
        assert!(refusals.is_empty(), "{refusals:?}");
        assert!(!reports.iter().any(|line| line.starts_with("A7 RECIPE_REFUSALS ")), "{reports:?}");
    }

    #[test]
    fn recipe_refusal_and_spirv_difference_are_both_reported() {
        let (ok, reports, refusals) = source_report(true, true);
        assert!(!ok);
        assert!(reports.iter().any(|line| line == "A7 SPIRV same=0 differ=1"), "{reports:?}");
        assert!(reports.iter().any(|line| line == "A7 RECIPE_REFUSALS total=1"), "{reports:?}");
        assert_eq!(refusals, ["A7 STORE_RECIPE_REFUSED prog=0000000000000007 reason=recipe_write_bits_absent"]);
    }

    #[test]
    fn valid_recipe_and_equal_spirv_keep_the_build_rows() {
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

    #[test]
    fn intact_b002_is_refused_before_validation_and_the_loader() {
        use super::super::{BINARY_MAGIC_V2, Bytes, put_bytes, put_u32, put_u64, seal};
        let root = Temp::new();
        let folder = Folder::new(&root.0, &identity()).unwrap();
        let id = 7;
        let head = BinaryHeader { stage: 1, next_stage: 0, spirv_hash: 8, bindings_hash: 9, subgroup_size: 32 };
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
        let result: Attempt<()> = attempt(&folder, id, headers,
            |_| panic!("B002 reached recipe validation"), |_| panic!("B002 reached the Vulkan callback"));
        let error = result.result.err().unwrap();
        assert!(matches!(error, ReloadError::Version));
        assert!(!error.needs_repair());
        assert_eq!(result.create_us, 0);
        assert_eq!(fs::read(&path).unwrap(), old);
        folder.write_pair(id, headers, binary(42)).unwrap();
        assert!(attempt(&folder, id, headers, |_| Ok(()), |b| {
            assert_eq!(b.vs, [42]);
            Ok(((), 1))
        }).result.is_ok());
    }

    #[test]
    fn offline_stage_recipes_reload_with_the_pair_and_each_field_intact() {
        use crate::gpu::{exec, shaders};
        use crate::gpu::native_pass::direct::store_id::{HeaderInputs, PixelInputs, RegisteredStage, StoreId, VertexInputs};
        use std::num::NonZeroU64;

        let root = Temp::new();
        let folder = Folder::new(&root.0.join("native"), &identity()).unwrap();
        let mut program = super::super::tests::sample();
        let mut ps = super::super::tests::sample().vs;
        ps.spec = ps.spec.replacen("s1 v ", "s1 f ", 1);
        ps.header[0x1b] = 1;
        ps.header.extend_from_slice(&0x203u32.to_le_bytes());
        ps.header.extend_from_slice(&0x10u32.to_le_bytes());
        // Resolve a V# and a scalar through the same user pointer.
        program.vs.code = vec![0xf4080100, 0xfa000000, 0xf4000200, 0xfa000010, 0xbf8cc07f,
            0xe0301000, 0x80010100, 0x7e040208, 0xbf810000];
        program.vs.code_hash = shaders::hash_words(&program.vs.code);
        let mut spec = program.vs.key_spec().unwrap();
        spec.user_sgprs = 2;
        spec.resources = vec![rdna::translate::ResSpec::Buffer { format: 0, dst_sel: 0 }];
        program.vs.spec = spec.to_words();
        let translate = |p: &super::super::StageRecord| shaders::translate_code_unkept(&p.code, p.code_hash, p.key_spec().unwrap()).unwrap();
        let vs = translate(&program.vs);
        let fs = translate(&ps);
        (program.flags, program.sgpr_pc, program.bindings) = exec::draw::a7_layout(&vs, Some(&fs), true);
        program.push = true;
        for (stage, t) in [(&mut program.vs, &vs), (&mut ps, &fs)] {
            stage.spirv_hash = super::super::words_hash(&exec::module_code_for_objects(&t.out.spirv));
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
        let id = StoreId::new(vertex, Some(pixel), Some(0), None, Ok(false)).unwrap();
        program.store_ids = super::super::NativeTags::from([super::super::NativeTag::Id(id)]);
        program.ps = Some(ps);
        let pair = program.id();
        program.write(&root.0).unwrap();
        let program = Program::read(&root.0, pair).unwrap();
        let checked = Sources::check(&program).unwrap();
        assert!(checked.hashes_match);
        let source = checked.sources.unwrap();
        let make_header = |stage, next_stage, spirv_hash| BinaryHeader { stage, next_stage, spirv_hash,
            bindings_hash: super::super::bindings_hash(program.flags, &program.bindings), subgroup_size: 0 };
        let headers = Headers {
            vs: make_header(1, 16, program.vs.spirv_hash),
            fs: Some(make_header(16, 0, program.ps.as_ref().unwrap().spirv_hash)),
        };
        let binaries = Binaries { vs: vec![1], fs: Some(vec![2]), recipes: source.recipes.clone() };
        folder.write_pair(pair, headers, binaries).unwrap();
        let loaded = attempt(&folder, pair, headers, |b| b.validate(&program), |b| {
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
        let module = exec::module_code_for_objects(&translation.out.spirv);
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
        // `GOLDEN` is `words_hash` of the module `exec::module_code_for_objects` makes for these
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
            let module = exec::module_code_for_objects(&direct.out.spirv).into_owned();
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
        let root = Temp::new();
        let folder = Folder::new(&root.0, &identity()).unwrap();
        let program = program_of(storing_code(), None);
        let source = Sources::check(&program).unwrap().sources.unwrap();
        let head = BinaryHeader { stage: 1, next_stage: 0, spirv_hash: program.vs.spirv_hash,
            bindings_hash: super::super::bindings_hash(program.flags, &program.bindings), subgroup_size: 0 };
        let headers = Headers { vs: head, fs: None };
        let tally = std::cell::Cell::new((0, 0));
        let reload = |id: u64| attempt::<()>(&folder, id, headers, |b| reload_check(&program, b, &tally),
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
    fn intact_b003_is_refused_by_version_before_validation_and_the_loader() {
        use super::super::{BINARY_MAGIC, BINARY_MAGIC_V3, Bytes, put_bytes, put_u32, put_u64, seal};
        let root = Temp::new();
        let folder = Folder::new(&root.0, &identity()).unwrap();
        let id = 7;
        let head = BinaryHeader { stage: 1, next_stage: 0, spirv_hash: 8, bindings_hash: 9, subgroup_size: 32 };
        let headers = Headers { vs: head, fs: None };
        let path = folder.binary_path(id, "vs").unwrap();
        fs::create_dir_all(&folder.dir).unwrap();
        // A B003 file as the previous build wrote it: the same layout, the recipe without its Stores row.
        let mut old = BINARY_MAGIC_V3.to_vec();
        put_bytes(&mut old, folder.identity.as_bytes());
        put_u32(&mut old, head.stage);
        put_u32(&mut old, head.next_stage);
        put_u64(&mut old, head.spirv_hash);
        put_u64(&mut old, head.bindings_hash);
        put_u32(&mut old, head.subgroup_size);
        put_u64(&mut old, id);
        let rows = binary(1).recipes.vs;
        recipe::write(&mut old, &rows[..2]).unwrap();
        put_bytes(&mut old, &[42]);
        seal(&mut old);
        assert_eq!(Bytes::checked(&old, BINARY_MAGIC_V3).unwrap().bytes(8192).unwrap(), folder.identity.as_bytes());
        fs::write(&path, &old).unwrap();
        let result: Attempt<()> = attempt(&folder, id, headers,
            |_| panic!("B003 reached recipe validation"), |_| panic!("B003 reached the Vulkan callback"));
        let error = result.result.err().unwrap();
        assert!(matches!(error, ReloadError::Version));
        assert_eq!(error.result(), "failed:binary_version");
        assert!(!error.needs_repair());
        assert_eq!(result.create_us, 0);
        assert_eq!(fs::read(&path).unwrap(), old, "the old file is left as it was");
        assert_eq!(folder.older_version(id, false), "DSA7B003");
        assert_eq!(folder.older_version(id, true), "DSA7B003");

        // A file this build writes starts with B004; the previous build checks for B003 and refuses it by magic.
        folder.write_pair(id, headers, binary(42)).unwrap();
        let new = fs::read(&path).unwrap();
        assert!(new.starts_with(b"DSA7B004") && new.starts_with(BINARY_MAGIC));
        assert_eq!(Bytes::checked(&new, BINARY_MAGIC_V3).err().as_deref(), Some("wrong file magic"));
        assert_eq!(folder.older_version(id, false), "unknown");
    }

    fn identity() -> Identity {
        Identity {
            uuid: [0x1a; 16], binary_version: 11, vendor: 2, device: 3,
            driver_version: 4, driver_id: 5, driver_info: "fake".into(),
            pipeline_cache_uuid: [0; 16], max_reconvergence: false, nan_preserve: false, nan_preserve_widths: 0,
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
        let head = BinaryHeader { stage: 1, next_stage: 0, spirv_hash: 8, bindings_hash: 9, subgroup_size: 32 };
        let headers = Headers { vs: head, fs: None };
        other.write_pair(7, headers, binary(55)).unwrap();
        other.publish_identity().unwrap();
        folder.write_pair(8, headers, binary(3)).unwrap();
        folder.publish_identity().unwrap();
        let missing: Attempt<()> = attempt(&folder, 7, headers, |_| Ok(()), |_| panic!("missing files cannot reach the loader"));
        assert!(matches!(missing.result, Err(ReloadError::Missing)));
        let fake = |b: &Binaries| if b.vs == [42] { Ok(((), 12)) } else { Err((vk::Result::INCOMPATIBLE_SHADER_BINARY_EXT, 7)) };
        let mismatch = attempt(&folder, 8, headers, |_| Ok(()), fake);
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
        assert!(attempt(&folder, 7, headers, |_| Ok(()), fake).result.is_ok());
        assert!(attempt(&folder, 8, headers, |_| Ok(()), fake).result.is_ok());
        assert_eq!(other.read(7, headers).unwrap().vs, [55]);
        assert!(matches!(other.read(8, headers), Err(ReloadError::Missing)));
    }

    #[test]
    fn partial_rebuild_cannot_publish_an_old_driver_binary() {
        let root = Temp::new();
        let old_driver = identity();
        let mut new_driver = identity();
        new_driver.driver_version += 1;
        let old = Folder::new(&root.0, &old_driver).unwrap();
        let new = Folder::new(&root.0, &new_driver).unwrap();
        assert_eq!(old.dir, new.dir);
        let head = BinaryHeader { stage: 1, next_stage: 0, spirv_hash: 8, bindings_hash: 9, subgroup_size: 32 };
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
}
