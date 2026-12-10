//! The native store's driver key and completion record (G181).
//!
//! Two side files sit beside the store's own records in the per-driver folder. `driver-key.txt` names the
//! Vulkan binary compatibility and the enabled features the binaries were built for. `complete.txt` is written only after every required
//! program and stage was built and verified, and lists every stage it covers. The `.a7p`/`.bin` formats,
//! the manifest syntax and the old shader store are not touched.
//!
//! Every value compared here is a proven read: a file that cannot be read is never taken as matching
//! and never as empty.

use super::tool::{self, Folder, VkBackend};
use super::vulkan::Identity;
use super::{Family, Manifest, PROGRAM_MAGIC, PairRow, Program, binary_magic_name, checksum, child, read_limited, reparse};
use crate::gpu::{trcache, vk as runtime_vk};
use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::fs;
use std::io::{self, Write as _};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::UNIX_EPOCH;

pub(super) const KEY_FILE: &str = "driver-key.txt";
pub(super) const RECORD_FILE: &str = "complete.txt";
pub(super) const KEY_MAGIC: &str = "DSA7K002";
const RECORD_MAGIC: &str = "DSA7C001";
const KEY_FIELDS: [&str; 4] = ["pipelineCacheUUID", "shaderBinaryUUID", "shaderBinaryVersion", "modes"];
/// Startup admits this many programs (startup.rs MAX_PROGRAMS); more are not required here.
pub(super) const ADMISSION_CAP: usize = super::startup::MAX_PROGRAMS;
/// The prepare flow never runs the timing nonce pass, so it adds no second set of SPIR-V objects.
pub(super) const PREPARE_MEASURE: bool = false;

/// One program to cover: the manifest row with its canonical record, and the capture ids that map to it.
pub(super) struct Entry {
    pub pair: (PairRow, Program),
    pub captures: Vec<u64>,
}

/// The device side. `build` writes a program's binaries, index and identity into the folder; `verify`
/// reads it back and has the driver create (then destroy) its objects.
pub(super) trait Backend {
    fn build(&mut self, entry: &Entry) -> Result<(), String>;
    fn verify(&mut self, entry: &Entry) -> Result<(), String>;
}

pub(super) struct Env<'a> {
    pub folder: &'a Folder,
    pub input: &'a Path,
    /// The live key text; None when the card id or the shader binary id cannot be read.
    pub live_key: Option<String>,
    /// A key mismatch rebuilds the store. Off (`DS_NATIVE_REBUILD=0`), a mismatch is a refusal.
    pub rebuild: bool,
    /// A named reason the translator cannot run (`translator_switch`, `spirv_nonce_set`).
    pub gate: Option<&'static str>,
}

pub(super) struct Row {
    pub warn: bool,
    pub text: String,
}

pub(super) struct Outcome {
    pub rows: Vec<Row>,
    /// Whether the store may be loaded. Never true for binaries that may belong to another card or driver.
    pub load: bool,
    pub ready: bool,
    /// The first refusal's name, or `-`.
    pub reason: String,
}

// ---------------------------------------------------------------- proven file access

/// Some(bytes), or None only when the file is proven absent. Anything else that fails is an error.
fn proven_read(path: &Path, max: usize) -> Result<Option<Vec<u8>>, String> {
    match fs::symlink_metadata(path) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e.to_string()),
        Ok(meta) if reparse(&meta) || !meta.is_file() => return Err("not_a_regular_file".into()),
        Ok(_) => {}
    }
    read_limited(path, max).map(Some).map_err(|e| e.to_string())
}

fn stamp(path: &Path) -> Result<(u64, u128), String> {
    let meta = fs::symlink_metadata(path).map_err(|e| e.to_string())?;
    if reparse(&meta) || !meta.is_file() {
        return Err("not_a_regular_file".into());
    }
    let time = meta.modified().map_err(|e| e.to_string())?.duration_since(UNIX_EPOCH).map_err(|e| e.to_string())?;
    Ok((meta.len(), time.as_nanos()))
}

/// Temp file, write, sync, rename. The store's own `atomic_write` is left as it is.
fn synced_write(path: &Path, bytes: &[u8]) -> Result<(), String> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let tmp = path.with_extension(format!("a7-tmp-{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
    let result = (|| {
        let mut file = fs::OpenOptions::new().create_new(true).write(true).open(&tmp)?;
        file.write_all(bytes)?;
        file.sync_all()?;
        drop(file);
        fs::rename(&tmp, path)
    })();
    if result.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    result.map_err(|e| e.to_string())
}

/// Removes the completion record. A record that is absent is fine; one that cannot be removed is an error.
pub(super) fn remove_record(dir: &Path) -> Result<(), String> {
    let path = child(dir, RECORD_FILE)?;
    match fs::symlink_metadata(&path) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e.to_string()),
        Ok(meta) if reparse(&meta) || !meta.is_file() => Err("not_a_regular_file".into()),
        Ok(_) => match fs::remove_file(&path) {
            Ok(()) => Ok(()),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
            Err(e) => Err(e.to_string()),
        },
    }
}

/// A value for a single-token row field.
fn token(text: &str) -> String {
    let text: String = text.chars().map(|c| if c.is_whitespace() { '_' } else { c }).take(120).collect();
    if text.is_empty() { "-".into() } else { text }
}

// ---------------------------------------------------------------- the driver key

#[derive(Debug, Eq, PartialEq)]
enum KeyState {
    Absent,
    Match,
    Mismatch(Vec<&'static str>),
    Malformed,
}

fn parse_key(bytes: &[u8]) -> Option<Vec<&str>> {
    let text = std::str::from_utf8(bytes).ok()?.strip_suffix('\n')?;
    let mut lines = text.split('\n');
    if lines.next()? != KEY_MAGIC {
        return None;
    }
    let mut values = Vec::with_capacity(KEY_FIELDS.len());
    for name in KEY_FIELDS {
        let (field, value) = lines.next()?.split_once('=')?;
        if field != name || value.is_empty() {
            return None;
        }
        values.push(value);
    }
    lines.next().is_none().then_some(values)
}

fn compare_key(live: &str, stored: &[u8]) -> KeyState {
    if live.as_bytes() == stored {
        return KeyState::Match;
    }
    let (Some(live), Some(stored)) = (parse_key(live.as_bytes()), parse_key(stored)) else {
        return KeyState::Malformed;
    };
    let fields: Vec<_> = KEY_FIELDS.iter().zip(live.iter().zip(&stored)).filter(|(_, (a, b))| a != b).map(|(name, _)| *name).collect();
    if fields.is_empty() { KeyState::Match } else { KeyState::Mismatch(fields) }
}

// ---------------------------------------------------------------- the completion record

fn hash16(bytes: &[u8]) -> String {
    format!("{:016x}", checksum(bytes))
}

fn stage_names(program: &Program) -> &'static [&'static str] {
    if program.ps.is_some() { &["vs", "fs"] } else { &["vs"] }
}

fn binary_names() -> String {
    format!("binary={} program={}", binary_magic_name(), std::str::from_utf8(PROGRAM_MAGIC).unwrap_or("unknown"))
}

/// The record text: what was verified, one line per stage with its file's size and time, then a seal.
fn record_text(
    folder: &Folder, key: &[u8], manifest: &[u8], misses: Option<&[u8]>,
    families: &[(Family, usize)], entries: &[Entry],
) -> Result<String, String> {
    let mut text = String::new();
    let misses = misses.map_or_else(|| "-".into(), hash16);
    let _ = writeln!(text, "{RECORD_MAGIC}");
    let _ = writeln!(text, "key={}", hash16(key));
    let _ = writeln!(text, "identity={}", hash16(folder.identity.as_bytes()));
    let _ = writeln!(text, "{}", binary_names());
    let _ = writeln!(text, "manifest={} misses={misses}", hash16(manifest));
    for (family, pairs) in families {
        let _ = writeln!(text, "family={family} pairs={pairs}");
    }
    let mut stages = 0;
    for entry in entries {
        let program = &entry.pair.1;
        let id = program.id();
        let (len, time) = stamp(&folder.index_path(id)?)?;
        let _ = writeln!(text, "prog={id:016x} index={len}:{time}");
        for stage in stage_names(program) {
            let (len, time) = stamp(&folder.binary_path(id, stage)?)?;
            let _ = writeln!(text, "prog={id:016x} stage={stage} file={len}:{time} state=verified");
            stages += 1;
        }
    }
    let _ = writeln!(text, "programs={} stages={stages}", entries.len());
    let seal = hash16(text.as_bytes());
    let _ = writeln!(text, "seal={seal}");
    Ok(text)
}

struct Want {
    key: String,
    identity: String,
    manifest: String,
    misses: String,
}

#[derive(Debug, Eq, PartialEq)]
enum Check {
    Valid,
    Malformed(&'static str),
    Stale(&'static str),
    Lacks(u64),
}

fn pair_of(text: &str) -> Option<(u64, u128)> {
    let (len, time) = text.split_once(':')?;
    Some((len.parse().ok()?, time.parse().ok()?))
}

fn hex_id(text: &str) -> Option<u64> {
    (text.len() == 16).then(|| u64::from_str_radix(text, 16).ok()).flatten()
}

/// Checks a record against the live key, identity, manifest sums and the files on disk. No binary is read.
fn check_record(bytes: &[u8], want: &Want, folder: &Folder) -> Check {
    use Check::{Lacks, Malformed, Stale, Valid};
    let Ok(text) = std::str::from_utf8(bytes) else { return Malformed("text") };
    let Some(whole) = text.strip_suffix('\n') else { return Malformed("end") };
    let Some(cut) = whole.rfind('\n').map(|at| at + 1) else { return Malformed("seal") };
    let (body, seal) = text.split_at(cut);
    let Some(seal) = seal.strip_suffix('\n').and_then(|line| line.strip_prefix("seal=")) else { return Malformed("seal") };
    if seal != hash16(body.as_bytes()) {
        return Malformed("seal");
    }
    let mut lines = body.lines();
    if lines.next() != Some(RECORD_MAGIC) {
        return Malformed("magic");
    }
    let mut value = |prefix: &str| lines.next().and_then(|line| line.strip_prefix(prefix)).map(str::to_owned);
    let (Some(key), Some(identity), Some(binary), Some(sums)) =
        (value("key="), value("identity="), value("binary="), value("manifest="))
    else {
        return Malformed("header");
    };
    let Some((manifest, misses)) = sums.split_once(" misses=") else { return Malformed("header") };
    let mut files = Vec::new();
    let (mut programs, mut stages, mut counted) = (0usize, 0usize, None);
    for line in lines {
        let fields: Vec<_> = line.split(' ').collect();
        match fields.as_slice() {
            [family, pairs] if family.starts_with("family=") && pairs.starts_with("pairs=") => {}
            [prog, index] if index.starts_with("index=") => {
                let (Some(id), Some((len, time))) = (prog.strip_prefix("prog=").and_then(hex_id), pair_of(&index[6..])) else {
                    return Malformed("index");
                };
                programs += 1;
                files.push((id, None, len, time));
            }
            [prog, stage, file, "state=verified"] if file.starts_with("file=") => {
                let stage = match stage.strip_prefix("stage=") {
                    Some("vs") => "vs",
                    Some("fs") => "fs",
                    _ => return Malformed("stage"),
                };
                let (Some(id), Some((len, time))) = (prog.strip_prefix("prog=").and_then(hex_id), pair_of(&file[5..])) else {
                    return Malformed("stage");
                };
                stages += 1;
                files.push((id, Some(stage), len, time));
            }
            [p, s] if p.starts_with("programs=") && s.starts_with("stages=") => {
                counted = p[9..].parse::<usize>().ok().zip(s[7..].parse::<usize>().ok());
            }
            _ => return Malformed("line"),
        }
    }
    if counted != Some((programs, stages)) {
        return Malformed("counts");
    }
    if binary != binary_names()["binary=".len()..] {
        return Stale("format");
    }
    for (name, found, expected) in [
        ("key", key.as_str(), want.key.as_str()), ("identity", identity.as_str(), want.identity.as_str()),
        ("manifest", manifest, want.manifest.as_str()), ("misses", misses, want.misses.as_str()),
    ] {
        if found != expected {
            return Stale(name);
        }
    }
    for (id, stage, len, time) in files {
        let path = match stage {
            Some(stage) => folder.binary_path(id, stage),
            None => folder.index_path(id),
        };
        // A file that cannot be read is not a match.
        if path.map_err(|_| ()).and_then(|path| stamp(&path).map_err(|_| ())) != Ok((len, time)) {
            return Lacks(id);
        }
    }
    Valid
}

// ---------------------------------------------------------------- the prepare flow

#[derive(Default)]
struct Run {
    rows: Vec<Row>,
    refusals: Vec<String>,
}

impl Run {
    fn say(&mut self, text: String) {
        self.rows.push(Row { warn: false, text });
    }

    fn refuse(&mut self, name: &str, extra: &str) {
        let extra = if extra.is_empty() { String::new() } else { format!(" {extra}") };
        self.rows.push(Row { warn: true, text: format!("A7 STORE_REFUSED reason={name}{extra}") });
        self.refusals.push(name.to_owned());
    }
}

struct Facts {
    key: &'static str,
    fields: String,
    /// The key does not (or cannot be shown to) match this card and driver.
    untrusted: bool,
    key_written: bool,
    mode: &'static str,
    programs: usize,
}

impl Default for Facts {
    fn default() -> Self {
        Self { key: "unknown", fields: "-".into(), untrusted: true, key_written: false, mode: "none", programs: 0 }
    }
}

fn conclude(mut run: Run, facts: &Facts, ready: bool) -> Outcome {
    let reason = run.refusals.first().cloned().unwrap_or_else(|| "-".into());
    // Binaries of another card or driver may sit in the folder until the key is proven and rewritten.
    let stale_risk = facts.untrusted && !facts.key_written;
    let load = run.refusals.is_empty() || !stale_risk;
    let key = format!("A7 STORE_KEY result={} fields={} load={} reason={reason}", facts.key, facts.fields, u8::from(load));
    run.rows.insert(0, Row { warn: false, text: key });
    let line = format!("A7 STORE_READY ready={} load={} reason={reason} mode={} programs={}",
        u8::from(ready), u8::from(load), facts.mode, facts.programs);
    run.rows.push(Row { warn: !ready, text: line });
    Outcome { rows: run.rows, load, ready, reason }
}

/// A refusal before any key could be read. The store is not loaded.
pub(super) fn refused(name: &str, extra: &str) -> Outcome {
    let mut run = Run::default();
    run.refuse(name, extra);
    conclude(run, &Facts::default(), false)
}

/// The number and size of the other driver folders under the store root, kept and left for the owner.
fn old_folders(dir: &Path) -> Option<(usize, u64)> {
    let (mut count, mut bytes) = (0, 0u64);
    for entry in fs::read_dir(dir.parent()?).ok()? {
        let path = entry.ok()?.path();
        let meta = fs::symlink_metadata(&path).ok()?;
        if reparse(&meta) || !meta.is_dir() || path == dir {
            continue;
        }
        count += 1;
        for inner in fs::read_dir(&path).ok()? {
            let meta = fs::symlink_metadata(inner.ok()?.path()).ok()?;
            if meta.is_file() {
                bytes += meta.len();
            }
        }
    }
    Some((count, bytes))
}

/// Makes the store ready: finds the key state, and either accepts a valid record or finishes (builds only
/// what fails to verify) or rebuilds (key mismatch: every program) and then writes the key and the record.
pub(super) fn run(env: &Env, backend: &mut dyn Backend) -> Outcome {
    let mut run = Run::default();
    let mut facts = Facts::default();
    let ready = steps(env, backend, &mut run, &mut facts);
    conclude(run, &facts, ready)
}

fn steps(env: &Env, backend: &mut dyn Backend, run: &mut Run, facts: &mut Facts) -> bool {
    let Some(live) = env.live_key.as_deref() else {
        run.refuse("live_identity_unreadable", "");
        return false;
    };
    let dir = &env.folder.dir;
    let key_path = child(dir, KEY_FILE);
    let stored = match key_path.as_ref().map_err(Clone::clone).and_then(|path| proven_read(path, 4096)) {
        Ok(stored) => stored,
        Err(e) => {
            facts.key = "unreadable";
            run.refuse("key_unreadable", &format!("detail={}", token(&e)));
            return false;
        }
    };
    let state = stored.as_deref().map_or(KeyState::Absent, |bytes| compare_key(live, bytes));
    (facts.key, facts.untrusted) = match &state {
        KeyState::Absent => ("absent", false),
        KeyState::Match => ("match", false),
        KeyState::Mismatch(fields) => {
            facts.fields = fields.join(",");
            ("mismatch", true)
        }
        KeyState::Malformed => {
            facts.fields = "malformed".into();
            ("malformed", true)
        }
    };
    let Ok(key_path) = key_path else { return false };

    let read_input = |name: &str| child(env.input, name).and_then(|path| proven_read(&path, 16 * 1024 * 1024));
    let manifest_bytes = match read_input("manifest.txt") {
        Ok(Some(bytes)) => bytes,
        Ok(None) => {
            run.refuse("manifest_unreadable", "detail=absent");
            return false;
        }
        Err(e) => {
            run.refuse("manifest_unreadable", &format!("detail={}", token(&e)));
            return false;
        }
    };
    let misses_bytes = match read_input("misses.txt") {
        Ok(bytes) => bytes,
        Err(e) => {
            run.refuse("manifest_unreadable", &format!("file=misses.txt detail={}", token(&e)));
            return false;
        }
    };
    let parse = |bytes: &[u8]| std::str::from_utf8(bytes).map_err(|_| "invalid_text".to_string()).and_then(Manifest::parse);
    let (manifest, extra) = match (parse(&manifest_bytes), misses_bytes.as_deref().map_or_else(|| Ok(Manifest::default()), parse)) {
        (Ok(manifest), Ok(extra)) => (manifest, extra),
        (Err(e), _) | (_, Err(e)) => {
            run.refuse("manifest_unreadable", &format!("detail={}", token(&e)));
            return false;
        }
    };

    if state == KeyState::Match {
        let want = Want {
            key: hash16(live.as_bytes()),
            identity: hash16(env.folder.identity.as_bytes()),
            manifest: hash16(&manifest_bytes),
            misses: misses_bytes.as_deref().map_or_else(|| "-".into(), hash16),
        };
        match child(dir, RECORD_FILE).and_then(|path| proven_read(&path, 8 * 1024 * 1024)) {
            Err(e) => {
                run.refuse("record_unreadable", &format!("detail={}", token(&e)));
                return false;
            }
            Ok(None) => run.say("A7 STORE_RECORD state=absent".into()),
            Ok(Some(bytes)) => match check_record(&bytes, &want, env.folder) {
                Check::Valid => {
                    run.say("A7 STORE_RECORD state=valid".into());
                    facts.mode = "fast";
                    return true;
                }
                Check::Malformed(part) => run.say(format!("A7 STORE_RECORD state=malformed detail={part}")),
                Check::Stale(part) => run.say(format!("A7 STORE_RECORD state=stale detail={part}")),
                Check::Lacks(id) => run.say(format!("A7 STORE_RECORD state=lacks prog={id:016x}")),
            },
        }
    }

    // Work is needed from here on.
    let rebuild = facts.untrusted;
    facts.mode = if rebuild { "rebuild" } else { "finish" };
    if rebuild && !env.rebuild {
        run.refuse("key_mismatch_rebuild_off", &format!("fields={}", facts.fields));
        return false;
    }
    if let Some(gate) = env.gate {
        run.refuse(gate, "");
        return false;
    }
    let _lock = match env.folder.lock_writer() {
        Ok(lock) => lock,
        Err(e) => {
            run.refuse("writer_busy", &format!("detail={}", token(&e)));
            return false;
        }
    };
    if let Err(e) = remove_record(dir) {
        run.refuse("record_unreadable", &format!("detail={}", token(&e)));
        return false;
    }

    let mut loaded = Vec::new();
    let mut families = Vec::new();
    let mut captures = tool::CaptureIds::new();
    let mut program_refusals = 0;
    for family in manifest.pairs.keys().chain(extra.pairs.keys()).copied().collect::<BTreeSet<_>>() {
        let mut refused = Vec::new();
        let result = tool::load_programs_with(
            env.input, &manifest, &extra, family, None, &mut |_| {}, &mut |id, reason| refused.push((id, reason.to_owned())),
        );
        for (id, reason) in refused {
            program_refusals += 1;
            run.refuse("program_refused", &format!("prog={id:016x} reason={}", token(&reason)));
        }
        match result {
            Ok((programs, ids)) => {
                families.push((family, programs.len()));
                loaded.extend(programs);
                for (program, from) in ids {
                    captures.entry(program).or_default().extend(from);
                }
            }
            Err(e) => run.refuse("family_incomplete", &format!("family={family} detail={}", token(&e))),
        }
    }
    // A rebuild that cannot cover every program loads nothing and writes no key, so it builds nothing.
    if rebuild && !run.refusals.is_empty() {
        return false;
    }
    let programs = match tool::coalesce(loaded) {
        Ok(programs) => programs,
        Err(e) => {
            run.refuse("program_refused", &format!("prog=- reason={}", token(&e)));
            return false;
        }
    };
    if programs.is_empty() && run.refusals.is_empty() {
        run.refuse("manifest_empty", "");
        return false;
    }
    if programs.len() > ADMISSION_CAP {
        run.refuse("admission_cap", &format!("programs={} cap={ADMISSION_CAP}", programs.len()));
        return false;
    }
    let entries: Vec<_> = programs.into_iter().map(|pair| {
        let captures = captures.remove(&pair.1.id()).unwrap_or_default();
        Entry { pair, captures }
    }).collect();
    facts.programs = entries.len();

    let (mut built, mut verified, mut failed) = (0, 0, program_refusals);
    for entry in &entries {
        let id = entry.pair.1.id();
        if !rebuild && backend.verify(entry).is_ok() {
            verified += 1;
            continue;
        }
        if let Err(reason) = backend.build(entry) {
            failed += 1;
            run.refuse("build_failed", &format!("prog={id:016x} reason={}", token(&reason)));
        } else if let Err(result) = backend.verify(entry) {
            failed += 1;
            run.refuse("verify_failed", &format!("prog={id:016x} result={}", token(&result)));
        } else {
            built += 1;
            verified += 1;
            continue;
        }
        if rebuild {
            break;
        }
    }
    run.say(format!("A7 STORE_BUILD mode={} programs={} built={built} verified={verified} refused={failed}", facts.mode, entries.len()));
    if let Some((count, bytes)) = old_folders(dir) {
        run.say(format!("A7 STORE_OLD_FOLDERS count={count} bytes={bytes}"));
    } else {
        run.say("A7 STORE_OLD_FOLDERS count=? bytes=?".into());
    }
    if !run.refusals.is_empty() {
        return false;
    }

    // The key first, then the record last: a stop in between leaves no record that claims more than is true.
    if state != KeyState::Match {
        match synced_write(&key_path, live.as_bytes()) {
            Ok(()) => facts.key_written = true,
            Err(e) => run.refuse("publish_failed", &format!("file={KEY_FILE} detail={}", token(&e))),
        }
    }
    if run.refusals.is_empty() {
        let published = record_text(env.folder, live.as_bytes(), &manifest_bytes, misses_bytes.as_deref(), &families, &entries)
            .and_then(|text| synced_write(&dir.join(RECORD_FILE), text.as_bytes()));
        if let Err(e) = published {
            run.refuse("publish_failed", &format!("file={RECORD_FILE} detail={}", token(&e)));
        }
    }
    run.refusals.is_empty()
}

// ---------------------------------------------------------------- startup

/// The work counters at the start of the store work, kept only when the native store is configured.
pub(in crate::gpu) struct Started(Option<crate::gpu::native_pass::direct::work::Snapshot>);

pub(in crate::gpu) fn begin() -> Started {
    Started(super::startup::enabled().then(crate::gpu::native_pass::direct::work::Snapshot::take))
}

fn gate() -> Option<&'static str> {
    if trcache::translator_switch().is_some() {
        Some("translator_switch")
    } else if std::env::var_os("DS_SPIRV_NONCE").is_some() {
        Some("spirv_nonce_set")
    } else {
        None
    }
}

/// Runs before the store loads. Returns whether to load it. With no store configured it does nothing.
pub(in crate::gpu) fn prepare(c: &runtime_vk::Ctx) -> bool {
    let Some((store, input)) = super::startup::paths() else { return true };
    let outcome = match c.direct.as_ref() {
        None => refused("live_identity_unreadable", "detail=no_shader_object_device"),
        Some(d) => {
            match Identity::query(c) {
                Err(e) => refused("live_identity_unreadable", &format!("detail={e}")),
                Ok(identity) => match Folder::new(store, &identity) {
                    Err(e) => refused("store_folder_unreadable", &format!("detail={}", token(&e))),
                    Ok(folder) => {
                        let env = Env {
                            folder: &folder, input, live_key: identity.key_text(),
                            rebuild: std::env::var("DS_NATIVE_REBUILD").map_or(true, |value| value != "0"),
                            gate: gate(),
                        };
                        run(&env, &mut VkBackend { c, d, folder: &folder, echo: false })
                    }
                },
            }
        }
    };
    for row in &outcome.rows {
        if row.warn {
            crate::warn!("{}", row.text);
        } else {
            crate::info!("{}", row.text);
        }
    }
    outcome.load
}

/// The `phase=store` shader work rows: everything counted from before the check to after the load.
pub(in crate::gpu) fn report(started: Started) {
    let Some(start) = started.0 else { return };
    let mut out = String::new();
    start.render_span(&crate::gpu::native_pass::direct::work::Snapshot::take(), &mut out, "store", format_args!("-"), 0, 0, true);
    for line in out.lines() {
        crate::info!("{line}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use super::super::tests::{Temp, sample};
    use super::super::recipe::{RecipeOp, RecipeRow};
    use super::super::vulkan::{Binaries, Headers};
    use super::super::{BinaryHeader, Counts, PsFacts, atomic_write, kinds};
    use super::super::recipe::Recipes;

    fn identity() -> Identity {
        Identity {
            uuid: [0x1a; 16], binary_version: 11, pipeline_cache_uuid: [7; 16], modes: 0xabc,
        }
    }

    fn headers() -> Headers {
        let head = BinaryHeader { stage: 1, next_stage: 0, spirv_hash: 8, bindings_hash: 9, subgroup_size: 32, ps_facts: PsFacts::default() };
        Headers { vs: head, fs: None }
    }

    fn binaries() -> Binaries {
        Binaries {
            vs: vec![42], fs: None,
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

    /// A fake device: builds write the real file layout, verify reads it back, and failures can be injected.
    #[derive(Default)]
    struct Fake {
        built: Vec<u64>,
        verified: Vec<u64>,
        fail_build_after: Option<usize>,
        folder: Option<PathBuf>,
        identity: String,
    }

    impl Fake {
        fn folder(&self) -> Folder {
            Folder { dir: self.folder.clone().unwrap(), identity: self.identity.clone() }
        }
    }

    impl Backend for Fake {
        fn build(&mut self, entry: &Entry) -> Result<(), String> {
            if self.fail_build_after.is_some_and(|n| self.built.len() >= n) {
                return Err("injected_failure".into());
            }
            let folder = self.folder();
            let id = entry.pair.1.id();
            folder.write_pair(id, headers(), binaries())?;
            atomic_write(&folder.index_path(id)?, b"index").map_err(|e| e.to_string())?;
            folder.publish_identity()?;
            self.built.push(id);
            Ok(())
        }

        fn verify(&mut self, entry: &Entry) -> Result<(), String> {
            let folder = self.folder();
            let id = entry.pair.1.id();
            folder.read(id, headers()).map_err(|e| e.result())?;
            fs::metadata(folder.index_path(id)?).map_err(|e| e.to_string())?;
            self.verified.push(id);
            Ok(())
        }
    }

    struct Fixture {
        _root: Temp,
        input: PathBuf,
        folder: Folder,
        ids: Vec<u64>,
    }

    impl Fixture {
        fn new(programs: u32) -> Self {
            let root = Temp::new();
            let input = root.0.join("capture");
            let family = Family(1, 0);
            let mut manifest = Manifest::default();
            let mut ids = Vec::new();
            for n in 0..programs {
                let mut program = sample();
                program.vs.code = vec![0xbf810000; 1 + n as usize];
                program.vs.code_hash = crate::gpu::shaders::hash_words(&program.vs.code);
                let row = PairRow {
                    id: program.id(), vs: program.vs.id(), ps: None, draws: 1, store_ids: program.store_ids.clone(),
                };
                // The record names the canonical program (the one form), whose id is not the raw sample's.
                ids.push(super::super::tool::canonical_program(program.clone()).unwrap().id());
                manifest.pairs.entry(family).or_default().push(row);
                program.write(&input).unwrap();
            }
            manifest.counts.insert(family, Counts { draws: programs.into(), recorded: programs.into(), dropped: 0, busy: 0, cap: 0, unreadable: 0, missing: 0 });
            manifest.write(&input, false).unwrap();
            let folder = Folder::new(&root.0.join("store"), &identity()).unwrap();
            ids.sort_unstable();
            Self { _root: root, input, folder, ids }
        }

        fn fake(&self) -> Fake {
            Fake { folder: Some(self.folder.dir.clone()), identity: self.folder.identity.clone(), ..Fake::default() }
        }

        fn env(&self) -> Env<'_> {
            Env { folder: &self.folder, input: &self.input, live_key: identity().key_text(), rebuild: true, gate: None }
        }

        fn key(&self) -> PathBuf { self.folder.dir.join(KEY_FILE) }
        fn record(&self) -> PathBuf { self.folder.dir.join(RECORD_FILE) }

        fn bins(&self) -> Vec<PathBuf> {
            let mut found: Vec<_> = fs::read_dir(&self.folder.dir).unwrap().map(|e| e.unwrap().path())
                .filter(|p| p.extension().is_some_and(|e| e == "bin")).collect();
            found.sort();
            found
        }
    }

    fn rows(outcome: &Outcome) -> Vec<&str> {
        outcome.rows.iter().map(|row| row.text.as_str()).collect()
    }

    fn has(outcome: &Outcome, prefix: &str) -> bool {
        outcome.rows.iter().any(|row| row.text.starts_with(prefix))
    }

    fn metadata_of(dir: &Path) -> Vec<(PathBuf, u64, std::time::SystemTime)> {
        let mut all: Vec<_> = fs::read_dir(dir).unwrap().map(|e| {
            let e = e.unwrap();
            let meta = e.metadata().unwrap();
            (e.path(), meta.len(), meta.modified().unwrap())
        }).collect();
        all.sort_by(|a, b| a.0.cmp(&b.0));
        all
    }

    #[test]
    fn a_fresh_folder_builds_every_program_then_writes_the_key_and_the_record() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let fx = Fixture::new(3);
        let mut fake = fx.fake();
        let outcome = run(&fx.env(), &mut fake);
        assert!(outcome.ready && outcome.load, "{:?}", rows(&outcome));
        assert!(has(&outcome, "A7 STORE_KEY result=absent fields=- load=1 reason=-"), "{:?}", rows(&outcome));
        assert!(has(&outcome, "A7 STORE_BUILD mode=finish programs=3 built=3 verified=3 refused=0"), "{:?}", rows(&outcome));
        assert!(has(&outcome, "A7 STORE_READY ready=1 load=1 reason=- mode=finish programs=3"), "{:?}", rows(&outcome));
        assert_eq!(fs::read_to_string(fx.key()).unwrap(), identity().key_text().unwrap());
        let record = fs::read_to_string(fx.record()).unwrap();
        // The record lists every stage and every index it covers, and ends in its seal.
        assert_eq!(record.matches(" stage=vs ").count(), 3);
        assert_eq!(record.matches(" index=").count(), 3);
        assert_eq!(fx.bins().len(), record.matches(" stage=").count());
        assert!(record.starts_with("DSA7C001\nkey="));
        assert!(record.contains("\nprograms=3 stages=3\nseal="));
        for id in &fx.ids {
            assert!(record.contains(&format!("prog={id:016x} stage=vs file=")), "{record}");
        }
        // The key file is the last of the two to be written, the record the very last.
        assert!(fs::metadata(fx.record()).unwrap().modified().unwrap() >= fs::metadata(fx.key()).unwrap().modified().unwrap());
    }

    #[test]
    fn a_matching_key_and_a_valid_record_change_nothing() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let fx = Fixture::new(2);
        assert!(run(&fx.env(), &mut fx.fake()).ready);
        let before = metadata_of(&fx.folder.dir);
        struct Never;
        impl Backend for Never {
            fn build(&mut self, _: &Entry) -> Result<(), String> { panic!("built") }
            fn verify(&mut self, _: &Entry) -> Result<(), String> { panic!("verified") }
        }
        let outcome = run(&fx.env(), &mut Never);
        assert!(outcome.ready && outcome.load);
        assert!(has(&outcome, "A7 STORE_KEY result=match fields=- load=1 reason=-"), "{:?}", rows(&outcome));
        assert!(has(&outcome, "A7 STORE_RECORD state=valid"));
        assert!(has(&outcome, "A7 STORE_READY ready=1 load=1 reason=- mode=fast programs=0"), "{:?}", rows(&outcome));
        assert!(!has(&outcome, "A7 STORE_BUILD"));
        assert_eq!(metadata_of(&fx.folder.dir), before);
    }

    #[test]
    fn a_store_with_no_key_and_matching_binaries_is_adopted_without_rebuilding() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let fx = Fixture::new(2);
        let mut fake = fx.fake();
        // As the tool's build leaves it: binaries and identity, no key, no record.
        assert!(run(&fx.env(), &mut fake).ready);
        fs::remove_file(fx.key()).unwrap();
        fs::remove_file(fx.record()).unwrap();
        let mut again = fx.fake();
        let outcome = run(&fx.env(), &mut again);
        assert!(has(&outcome, "A7 STORE_BUILD mode=finish programs=2 built=0 verified=2 refused=0"), "{:?}", rows(&outcome));
        assert!(again.built.is_empty());
        assert!(outcome.ready && fx.key().exists() && fx.record().exists());
    }

    #[test]
    fn each_key_field_alone_is_named_and_an_unparsable_key_is_malformed() {
        let live = identity().key_text().unwrap();
        assert_eq!(compare_key(&live, live.as_bytes()), KeyState::Match);
        for (n, name) in KEY_FIELDS.iter().enumerate() {
            let mut lines: Vec<String> = live.lines().map(str::to_owned).collect();
            lines[n + 1] = format!("{name}=ff");
            let edited = lines.join("\n") + "\n";
            assert_eq!(compare_key(&live, edited.as_bytes()), KeyState::Mismatch(vec![name]), "{name}");
        }
        for bad in ["", "DSA7K001\n", "junk", &live.replace("modes", "mode"), &(live.clone() + "x=1\n"),
            &live.replace(KEY_MAGIC, "DSA7K001"), &live[..live.len() - 1]] {
            assert_eq!(compare_key(&live, bad.as_bytes()), KeyState::Malformed, "{bad:?}");
        }
        assert_eq!(compare_key(&live, &[0xff, 0xfe]), KeyState::Malformed);
    }

    #[test]
    fn a_key_mismatch_rebuilds_the_whole_store_once_then_rewrites_the_key() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let fx = Fixture::new(3);
        assert!(run(&fx.env(), &mut fx.fake()).ready);
        let live = fs::read_to_string(fx.key()).unwrap();
        fs::write(fx.key(), live.replace("shaderBinaryVersion=11", "shaderBinaryVersion=9")).unwrap();
        let mut fake = fx.fake();
        let outcome = run(&fx.env(), &mut fake);
        assert!(has(&outcome, "A7 STORE_KEY result=mismatch fields=shaderBinaryVersion load=1 reason=-"), "{:?}", rows(&outcome));
        assert!(has(&outcome, "A7 STORE_BUILD mode=rebuild programs=3 built=3 verified=3 refused=0"), "{:?}", rows(&outcome));
        assert!(outcome.ready && outcome.load);
        assert_eq!(fake.built.len(), 3);
        assert_eq!(fs::read_to_string(fx.key()).unwrap(), live);
        assert!(fx.record().exists());
        // Next start: a plain match.
        let after = run(&fx.env(), &mut fx.fake());
        assert!(has(&after, "A7 STORE_READY ready=1 load=1 reason=- mode=fast"), "{:?}", rows(&after));
    }

    #[test]
    fn a_malformed_key_rebuilds_and_names_it() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let fx = Fixture::new(1);
        assert!(run(&fx.env(), &mut fx.fake()).ready);
        fs::write(fx.key(), "garbage").unwrap();
        let outcome = run(&fx.env(), &mut fx.fake());
        assert!(has(&outcome, "A7 STORE_KEY result=malformed fields=malformed load=1"), "{:?}", rows(&outcome));
        assert!(outcome.ready);
        assert_eq!(fs::read_to_string(fx.key()).unwrap(), identity().key_text().unwrap());
    }

    /// A store that is ready for this card, then has its key edited so it reads as another card's.
    fn mismatched(programs: u32) -> Fixture {
        let fx = Fixture::new(programs);
        assert!(run(&fx.env(), &mut fx.fake()).ready);
        let live = fs::read_to_string(fx.key()).unwrap();
        fs::write(fx.key(), live.replace("modes=0000000000000abc", "modes=0000000000000def")).unwrap();
        fx
    }

    fn skipped(outcome: &Outcome, reason: &str) {
        assert!(!outcome.load, "{:?}", rows(outcome));
        assert!(!outcome.ready);
        assert_eq!(outcome.reason, reason);
        assert!(has(outcome, &format!("A7 STORE_REFUSED reason={reason}")), "{:?}", rows(outcome));
        assert!(has(outcome, &format!("A7 STORE_READY ready=0 load=0 reason={reason}")), "{:?}", rows(outcome));
        assert!(has(outcome, &format!("A7 STORE_KEY result=")) && outcome.rows[0].text.ends_with(&format!("load=0 reason={reason}")),
            "{:?}", rows(outcome));
    }

    #[test]
    fn a_key_that_cannot_be_read_skips_the_load() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let fx = Fixture::new(1);
        assert!(run(&fx.env(), &mut fx.fake()).ready);
        fs::remove_file(fx.key()).unwrap();
        // A directory where the file belongs cannot be read, and is not "absent".
        fs::create_dir(fx.key()).unwrap();
        let outcome = run(&fx.env(), &mut Fake::default());
        skipped(&outcome, "key_unreadable");
        assert!(outcome.rows[0].text.starts_with("A7 STORE_KEY result=unreadable "));
    }

    #[test]
    fn a_busy_writer_skips_the_load_on_a_mismatch_and_not_on_a_match() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let fx = mismatched(2);
        let other = Folder { dir: fx.folder.dir.clone(), identity: fx.folder.identity.clone() };
        let _held = other.lock_writer().unwrap();
        skipped(&run(&fx.env(), &mut fx.fake()), "writer_busy");
        // With the key matching, only the record is stale: the store still loads as before.
        fs::write(fx.key(), identity().key_text().unwrap()).unwrap();
        fs::remove_file(fx.record()).unwrap();
        let soft = run(&fx.env(), &mut fx.fake());
        assert_eq!(soft.reason, "writer_busy");
        assert!(soft.load && !soft.ready, "{:?}", rows(&soft));
        assert!(!fx.record().exists());
    }

    #[test]
    fn an_unreadable_manifest_skips_the_load_on_a_mismatch() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let fx = mismatched(1);
        let manifest = fx.input.join("manifest.txt");
        fs::remove_file(&manifest).unwrap();
        skipped(&run(&fx.env(), &mut fx.fake()), "manifest_unreadable");
        fs::create_dir(&manifest).unwrap();
        skipped(&run(&fx.env(), &mut fx.fake()), "manifest_unreadable");
        fs::remove_dir(&manifest).unwrap();
        fs::write(&manifest, "this is not a manifest\n").unwrap();
        skipped(&run(&fx.env(), &mut fx.fake()), "manifest_unreadable");
    }

    #[test]
    fn a_build_that_fails_in_a_rebuild_skips_the_load_and_keeps_the_old_key() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let fx = mismatched(3);
        let stale = fs::read_to_string(fx.key()).unwrap();
        let mut fake = fx.fake();
        fake.fail_build_after = Some(1);
        let outcome = run(&fx.env(), &mut fake);
        skipped(&outcome, "build_failed");
        assert!(has(&outcome, "A7 STORE_BUILD mode=rebuild programs=3 built=1 verified=1 refused=1"), "{:?}", rows(&outcome));
        assert_eq!(fs::read_to_string(fx.key()).unwrap(), stale, "the key is rewritten only after every program is verified");
        assert!(!fx.record().exists());
    }

    #[test]
    fn a_failed_verify_in_a_rebuild_skips_the_load() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        struct Bad(Fake);
        impl Backend for Bad {
            fn build(&mut self, entry: &Entry) -> Result<(), String> { self.0.build(entry) }
            fn verify(&mut self, _: &Entry) -> Result<(), String> { Err("failed:-1".into()) }
        }
        let fx = mismatched(2);
        let outcome = run(&fx.env(), &mut Bad(fx.fake()));
        skipped(&outcome, "verify_failed");
        assert!(has(&outcome, "A7 STORE_REFUSED reason=verify_failed prog="), "{:?}", rows(&outcome));
    }

    #[test]
    fn rebuild_off_turns_a_mismatch_into_a_refusal_that_skips_the_load() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let fx = mismatched(1);
        let env = Env { rebuild: false, ..fx.env() };
        let outcome = run(&env, &mut Fake::default());
        skipped(&outcome, "key_mismatch_rebuild_off");
        assert!(has(&outcome, "A7 STORE_REFUSED reason=key_mismatch_rebuild_off fields=modes"), "{:?}", rows(&outcome));
        // A matching key is unaffected by the switch.
        let fresh = Fixture::new(1);
        assert!(run(&Env { rebuild: false, ..fresh.env() }, &mut fresh.fake()).ready);
    }

    #[test]
    fn the_translator_gate_and_a_missing_live_identity_skip_a_mismatched_load() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let fx = mismatched(1);
        skipped(&run(&Env { gate: Some("translator_switch"), ..fx.env() }, &mut fx.fake()), "translator_switch");
        skipped(&run(&Env { gate: Some("spirv_nonce_set"), ..fx.env() }, &mut fx.fake()), "spirv_nonce_set");
        let outcome = run(&Env { live_key: None, ..fx.env() }, &mut fx.fake());
        assert!(!outcome.load && !outcome.ready);
        assert_eq!(outcome.reason, "live_identity_unreadable");
        assert!(!refused("store_folder_unreadable", "").load);
    }

    #[test]
    fn a_refused_program_or_family_writes_no_record_and_shows_ready_zero() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let fx = Fixture::new(2);
        // A manifest whose counts do not add up: the family is incomplete.
        let text = fs::read_to_string(fx.input.join("manifest.txt")).unwrap().replacen("draws=1", "draws=2", 1);
        fs::write(fx.input.join("manifest.txt"), text).unwrap();
        let outcome = run(&fx.env(), &mut fx.fake());
        assert!(!outcome.ready);
        assert_eq!(outcome.reason, "family_incomplete");
        assert!(has(&outcome, "A7 STORE_REFUSED reason=family_incomplete family=0x1:0"), "{:?}", rows(&outcome));
        assert!(has(&outcome, "A7 STORE_READY ready=0 load=1 reason=family_incomplete"), "{:?}", rows(&outcome));
        assert!(!fx.record().exists() && !fx.key().exists());
        // A failed build in a finish run (no key yet) also leaves no record, and the load goes on.
        let fx = Fixture::new(2);
        let mut fake = fx.fake();
        fake.fail_build_after = Some(1);
        let outcome = run(&fx.env(), &mut fake);
        assert!(!outcome.ready && outcome.load, "{:?}", rows(&outcome));
        assert!(has(&outcome, "A7 STORE_READY ready=0 load=1 reason=build_failed"), "{:?}", rows(&outcome));
        assert!(!fx.record().exists());
        // More programs than startup admits.
        assert_eq!(ADMISSION_CAP, super::super::startup::MAX_PROGRAMS);
    }

    #[test]
    fn deleting_one_bin_rebuilds_exactly_that_program_and_rewrites_the_record() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let fx = Fixture::new(3);
        assert!(run(&fx.env(), &mut fx.fake()).ready);
        let before = fs::read_to_string(fx.record()).unwrap();
        let victim = fx.bins()[1].clone();
        fs::remove_file(&victim).unwrap();
        let mut fake = fx.fake();
        let outcome = run(&fx.env(), &mut fake);
        assert!(has(&outcome, "A7 STORE_RECORD state=lacks prog="), "{:?}", rows(&outcome));
        assert!(has(&outcome, "A7 STORE_BUILD mode=finish programs=3 built=1 verified=3 refused=0"), "{:?}", rows(&outcome));
        assert!(outcome.ready && outcome.load);
        assert_eq!(fake.built.len(), 1);
        assert!(victim.exists());
        let after = fs::read_to_string(fx.record()).unwrap();
        assert_eq!(after.matches(" stage=").count(), 3);
        assert_ne!(after, before, "the record is rewritten with the new file's size and time");
        let again = run(&fx.env(), &mut Fake::default());
        assert!(has(&again, "A7 STORE_READY ready=1 load=1 reason=- mode=fast"), "{:?}", rows(&again));
    }

    #[test]
    fn a_broken_seal_a_stale_sum_or_a_changed_file_means_finish() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let fx = Fixture::new(2);
        assert!(run(&fx.env(), &mut fx.fake()).ready);
        let good = fs::read_to_string(fx.record()).unwrap();
        let state = |fx: &Fixture| {
            let outcome = run(&fx.env(), &mut fx.fake());
            assert!(outcome.ready, "{:?}", rows(&outcome));
            outcome.rows.iter().find(|r| r.text.starts_with("A7 STORE_RECORD")).unwrap().text.clone()
        };
        fs::write(fx.record(), good.replace("stages=2", "stages=3")).unwrap();
        assert!(state(&fx).starts_with("A7 STORE_RECORD state=malformed"));
        fs::write(fx.record(), &good[..good.len() - 3]).unwrap();
        assert!(state(&fx).starts_with("A7 STORE_RECORD state=malformed"));
        fs::write(fx.record(), "").unwrap();
        assert!(state(&fx).starts_with("A7 STORE_RECORD state=malformed"));
        // A new manifest is stale even though the record is whole.
        fs::write(fx.record(), &good).unwrap();
        let manifest = fx.input.join("manifest.txt");
        let text = fs::read_to_string(&manifest).unwrap();
        fs::write(&manifest, text.clone() + "\n").unwrap();
        assert_eq!(state(&fx), "A7 STORE_RECORD state=stale detail=manifest");
        fs::write(&manifest, &text).unwrap();
        fs::write(fx.record(), &good).unwrap();
        // A binary touched after the record was written no longer matches it.
        let bin = fx.bins()[0].clone();
        let mut bytes = fs::read(&bin).unwrap();
        bytes.push(0);
        fs::write(&bin, bytes).unwrap();
        assert!(state(&fx).starts_with("A7 STORE_RECORD state=lacks prog="));
    }

    #[test]
    fn an_unreadable_record_is_a_refusal_not_an_absent_record() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let fx = Fixture::new(1);
        assert!(run(&fx.env(), &mut fx.fake()).ready);
        fs::remove_file(fx.record()).unwrap();
        fs::create_dir(fx.record()).unwrap();
        let outcome = run(&fx.env(), &mut fx.fake());
        assert_eq!(outcome.reason, "record_unreadable");
        assert!(!outcome.ready && outcome.load, "the key matches, so the store still loads: {:?}", rows(&outcome));
    }

    #[test]
    fn the_prepare_flow_never_asks_for_the_timing_pass() {
        assert!(!PREPARE_MEASURE);
    }

    #[test]
    fn another_drivers_folder_is_counted_not_touched() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let fx = Fixture::new(1);
        let other = fx.folder.dir.parent().unwrap().join("other-driver-3");
        fs::create_dir_all(&other).unwrap();
        fs::write(other.join("x.bin"), [0u8; 10]).unwrap();
        let outcome = run(&fx.env(), &mut fx.fake());
        assert!(has(&outcome, "A7 STORE_OLD_FOLDERS count=1 bytes=10"), "{:?}", rows(&outcome));
        assert_eq!(fs::read(other.join("x.bin")).unwrap(), [0u8; 10]);
    }
}
