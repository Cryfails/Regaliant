//! The no-game native shader object tool.

use super::vulkan::{self, Binaries, Headers, Identity, Sources};
use super::{Family, Manifest, PairRow, Program, atomic_write, child, checksum, independent_path, read_binary, read_limited, reparse, write_binary};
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
                Ok(_) => read_binary(&path, &self.identity, header).map_err(ReloadError::Failed),
            }
        };
        let vs = read("vs", headers.vs)?;
        let fs = headers.fs.map(|header| read("fs", header)).transpose()?;
        Ok(Binaries { vs, fs })
    }

    fn write_pair(&self, id: u64, headers: Headers, binaries: Binaries) -> Result<(), String> {
        fs::create_dir_all(&self.dir).map_err(|e| e.to_string())?;
        write_binary(&self.binary_path(id, "vs")?, &self.identity, headers.vs, &binaries.vs)?;
        if let Some((header, fs)) = headers.fs.zip(binaries.fs) {
            write_binary(&self.binary_path(id, "fs")?, &self.identity, header, &fs)?;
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
        child(&self.dir, format!("repair-b002-{driver:016x}-{pair:016x}.txt"))
    }
}

#[derive(Debug)]
pub(super) enum ReloadError {
    Missing,
    Incompatible,
    Vulkan(vk::Result),
    Failed(String),
}

impl ReloadError {
    fn result(&self) -> String {
        match self {
            Self::Missing => "failed:missing".into(),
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
    pub result: Result<T, ReloadError>,
    pub read_us: u128,
    pub create_us: u128,
}

pub(super) fn attempt<T>(
    folder: &Folder, id: u64, headers: Headers,
    load: impl FnOnce(&Binaries) -> Result<(T, u128), (vk::Result, u128)>,
) -> Attempt<T> {
    let read = Instant::now();
    let binaries = folder.read(id, headers);
    let read_us = read.elapsed().as_micros();
    let mut create_us = 0;
    let result = binaries.and_then(|binaries| {
        match load(&binaries) {
            Ok((objects, us)) => {
                create_us = us;
                Ok(objects)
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

fn compile(
    c: &runtime_vk::Ctx, d: &Device, folder: &Folder,
    programs: &[(PairRow, Program)], measure: bool,
) -> Result<(), String> {
    let mut same = 0;
    let mut differ = 0;
    let mut sources = Vec::with_capacity(programs.len());
    for (_, program) in programs {
        let result = Sources::new(program);
        let hash_matches = result.as_ref().is_ok_and(|source| source.hashes_match(program));
        if hash_matches {
            same += 1;
        } else {
            differ += 1;
        }
        sources.push(result);
    }
    let line = format!("A7 SPIRV same={same} differ={differ}");
    println!("{line}");
    if differ != 0 {
        return Err(line);
    }
    let sources = sources.into_iter().collect::<Result<Vec<_>, _>>()?;
    let nonce = measure.then(exec::fresh_module_nonce);
    let mut translate_total = 0;
    let mut create_total = 0;
    let mut nonce_total = 0;
    let mut sizes = Vec::with_capacity(programs.len());
    for ((row, program), source) in programs.iter().zip(&sources) {
        let id = row.id;
        let headers = Headers::new(c, program);
        let (objects, create_us) = source.create(c, d, program, headers).map_err(|e| format!("shader create {id:016x}: {e}"))?;
        let Binaries { vs, fs } = objects.binaries().map_err(|e| format!("shader binary {id:016x}: {e}"))?;
        translate_total += source.translate_us;
        create_total += create_us;
        let (vs_words, ps_words) = (source.vs.len(), source.fs.as_ref().map_or(0, Vec::len));
        if measure {
            println!("A7 COLD prog={id:016x} vs_words={vs_words} ps_words={ps_words} translate_us={} create_us={create_us}", source.translate_us);
        }
        sizes.push((id, vs.len(), fs.as_ref().map_or(0, Vec::len)));
        folder.write_pair(id, headers, Binaries { vs, fs })?;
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
    for (row, program) in programs {
        let headers = Headers::new(c, &program);
        let Attempt { result, read_us, create_us } = attempt(folder, row.id, headers, |binaries| {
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
        let binary = |bytes| Binaries { vs: vec![bytes], fs: None };
        other.write_pair(7, headers, binary(55)).unwrap();
        other.publish_identity().unwrap();
        folder.write_pair(8, headers, binary(3)).unwrap();
        folder.publish_identity().unwrap();
        let missing: Attempt<()> = attempt(&folder, 7, headers, |_| panic!("missing files cannot reach the loader"));
        assert!(matches!(missing.result, Err(ReloadError::Missing)));
        let fake = |b: &Binaries| if b.vs == [42] { Ok(((), 12)) } else { Err((vk::Result::INCOMPATIBLE_SHADER_BINARY_EXT, 7)) };
        let mismatch = attempt(&folder, 8, headers, fake);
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
        assert!(attempt(&folder, 7, headers, fake).result.is_ok());
        assert!(attempt(&folder, 8, headers, fake).result.is_ok());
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
        let binary = |value| Binaries { vs: vec![value], fs: None };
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
