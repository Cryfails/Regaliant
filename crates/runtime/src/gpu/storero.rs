//! `DS_STORE_READONLY=1`: a session that only reads the prepared shader store (owner G389: many
//! small live windows at once, each one boot of its own on the one shared store root).
//!
//! The store root is shared by every instance (`main`: `cfg.cache`, else the shaders folder). Its
//! four stores are written by every session: the pipeline files (`pcache`: `write_file`, the
//! start-up prune and conversion, the last-use marks, the crash and in-flight lists, the
//! binaries-mode file), the translations (`trcache`: the start-up prune of other translator
//! versions and the deflated writes), the learned specs and codes (`precompile`: `store_line`,
//! `keep_code`) and the pipeline uses (`pipeuse`: the 10 s appends and the compaction; the level sets file
//! (`levelset`: `record` and `flush`) is appended with them and gated the same way). Two
//! processes on one root can collide (the pipeline files' temporary name is per thread id, the
//! translations' is the key) and one exe's translator hash makes another's translations go
//! (`trcache::set_dir`).
//!
//! The switch builds on the launcher probe's `pcache::set_read_only` and adds the sites the probe
//! never reached (it does not read translations): nothing is created, written, renamed, touched
//! or removed in the four stores, no prune or conversion thread starts, and no temporary file is
//! made. What a session needs and the store lacks (a translation, a pipeline, a learned spec, a
//! program's code) is made in memory for this session only, exactly as with a store that has
//! none; reads are as before, so nothing drawn and no refusal changes. Cost per frame: none (the
//! gates sit at the stores' write sites, one relaxed load each, reached per translation, creation
//! or learned spec, never per draw or dispatch).
//!
//! The same rule for the session's other files in the root (G272, the whole mechanism): Streamline's
//! markers (`streamline-ok.txt`, `-deaths.txt`, `-crashed.txt`, `-loading-<pid>.txt`) are kept in
//! memory by `Markers` and read back first, so the upscaler choice is the one a writable session
//! makes; the running marker (`running.txt`), the preparation's stop file, the root folder's
//! creation, the safe-mode scratch file (moved to the temp folder) and the translation
//! fingerprint's cache file are not written. Run logs and dumps (the run's own folder) and the
//! game's own writable folders (`runtime`: saves, temp, data, devlog) are the session's own
//! output, one folder per process or per data folder, not the store, and are not gated.
//!
//! Not covered: the native shader object store and the A7 capture, which name their own folders
//! through `DS_NATIVE_STORE`, `DS_NATIVE_INPUT` and `DS_A7_CAPTURE` (never the shared root).

use std::sync::atomic::{AtomicBool, Ordering};

static ACTIVE: AtomicBool = AtomicBool::new(false);

/// Whether the switch's value asks for it: `1` and nothing else (as the other `DS_...=1` switches).
pub fn requested(value: Option<&str>) -> bool {
    value == Some("1")
}

/// This session only reads the stores from now on (set before any store opens: `main`).
pub fn set() {
    super::pcache::set_read_only();
    ACTIVE.store(true, Ordering::Relaxed);
}

/// Whether the session reads the stores only (`DS_STORE_READONLY`).
#[inline]
pub fn active() -> bool {
    ACTIVE.load(Ordering::Relaxed)
}

/// Small marker files a session reads and changes in the root (Streamline's `streamline-ok.txt`,
/// `streamline-deaths.txt`, `streamline-crashed.txt` and this start's `streamline-loading-<pid>.txt`,
/// `gpu::upscale`): read from the disk, written and removed on it. With the switch nothing
/// reaches the disk: what the session writes or removes is kept in memory and read back first, so
/// the session sees the same files as a writable one would have left (the same upscaler choice),
/// and the disk keeps what it had. Cost: a map lookup per marker read or write, a handful per
/// start (DLSS's first load), none per frame.
pub struct Markers {
    /// `Some`: fixed (a test's); `None`: follows the session's switch (`active`).
    fixed: Option<bool>,
    /// Path -> what the session left there: `Some(text)` written, `None` removed.
    overlay: parking_lot::Mutex<BTreeMap<PathBuf, Option<String>>>,
}

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

impl Markers {
    pub const fn new() -> Self {
        Self { fixed: None, overlay: parking_lot::Mutex::new(BTreeMap::new()) }
    }

    #[cfg(test)]
    pub fn with_read_only(read_only: bool) -> Self {
        Self { fixed: Some(read_only), overlay: parking_lot::Mutex::new(BTreeMap::new()) }
    }

    /// Whether this session's marker changes stay in memory.
    pub fn read_only(&self) -> bool {
        self.fixed.unwrap_or_else(active)
    }

    /// The file's text: what the session left in memory, else the disk's (None: not there).
    pub fn read(&self, path: &Path) -> Option<String> {
        if self.read_only() {
            if let Some(v) = self.overlay.lock().get(path) {
                return v.clone();
            }
        }
        std::fs::read_to_string(path).ok()
    }

    /// Writes the file (with the switch: in memory only). Whether it was written.
    pub fn write(&self, path: &Path, text: &str) -> bool {
        if self.read_only() {
            self.overlay.lock().insert(path.to_path_buf(), Some(text.to_string()));
            return true;
        }
        std::fs::write(path, text).is_ok()
    }

    /// Removes the file (with the switch: in memory only, the disk's copy read as gone).
    pub fn remove(&self, path: &Path) {
        if self.read_only() {
            self.overlay.lock().insert(path.to_path_buf(), None);
            return;
        }
        let _ = std::fs::remove_file(path);
    }
}

/// The session's marker files (`gpu::upscale`).
pub fn markers() -> &'static Markers {
    static M: Markers = Markers::new();
    &M
}

#[cfg(test)]
const CHILD_ENV: &str = "DS_STORERO_TEST_CHILD";

#[cfg(test)]
/// What every module's child test reads: `Some((read_only, root))` inside the child process.
pub(crate) fn child() -> Option<(bool, std::path::PathBuf)> {
    let v = std::env::var(CHILD_ENV).ok()?;
    let (mode, root) = v.split_once('|')?;
    let ro = mode == "ro";
    if ro {
        set();
    }
    Some((ro, std::path::PathBuf::from(root)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use std::path::{Path, PathBuf};

    #[test]
    fn the_switch_reads_one_and_nothing_else() {
        assert!(requested(Some("1")));
        for v in [None, Some(""), Some("0"), Some("true"), Some("11"), Some(" 1"), Some("yes")] {
            assert!(!requested(v), "{v:?}");
        }
    }

    /// Every file and folder under `root`: relative path -> (size, modified time) of a file. (A
    /// folder's time is not compared: Windows lists it lazily, stale until the folder is opened.)
    fn snapshot(root: &Path) -> BTreeMap<String, (Option<u64>, std::time::SystemTime)> {
        fn walk(root: &Path, dir: &Path, out: &mut BTreeMap<String, (Option<u64>, std::time::SystemTime)>) {
            let Ok(rd) = std::fs::read_dir(dir) else { return };
            for e in rd.flatten() {
                let m = e.metadata().unwrap();
                let rel = e.path().strip_prefix(root).unwrap().to_string_lossy().replace('\\', "/");
                let time = if m.is_file() { m.modified().unwrap() } else { std::time::UNIX_EPOCH };
                out.insert(rel, (m.is_file().then(|| m.len()), time));
                if m.is_dir() {
                    walk(root, &e.path(), out);
                }
            }
        }
        let mut out = BTreeMap::new();
        walk(root, root, &mut out);
        out
    }

    /// A prepared store as a first boot leaves it, plus what a prune or a rewrite would touch.
    fn prepare(root: &Path) {
        let w = |p: &str, b: &[u8]| {
            let p = root.join(p);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(p, b).unwrap();
        };
        w("pipelines/c0000000000000001.bin", b"pipeline");
        w("pipelines/c0000000000000002.1f.tmp", b"cut write");
        w("pipelines/crash-suspect.txt", b"pid=1 c0000000000000009 card suspect: an old session\n");
        // (A learned-spec file whose last line was cut short: a write would glue a newline to it.)
        w("specs/shader-specs.txt", b"G cut");
        // (A usage file of many repeated lines: the first read writes it again, writable.)
        let mut used = String::new();
        for _ in 0..6000 {
            used.push_str("1 0000000000000001\n");
        }
        w("specs/shader-specs.txt.used", used.as_bytes());
        // (Another translator version's store, and a write a run did not finish.)
        w("translations/0000000000000000/0000000000000001-0000000000000002.tr", b"old version");
        w(&format!("translations/{}/stale.tmp", rdna::SOURCE_HASH), b"unfinished");
    }

    fn run_child(root: &Path, mode: &str) {
        let exe = std::env::current_exe().unwrap();
        let out = std::process::Command::new(exe)
            .args([
                "--exact",
                "gpu::pcache::storero_tests::child",
                "gpu::trcache::storero_tests::child",
                "gpu::precompile::storero_tests::child",
                "gpu::pipeuse::storero_tests::child",
                "--test-threads=1",
            ])
            .env(CHILD_ENV, format!("{mode}|{}", root.display()))
            .output()
            .unwrap();
        let text = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
        assert!(out.status.success(), "child ({mode}) failed:\n{text}");
        assert!(text.contains("4 passed"), "child ({mode}) ran fewer than four tests:\n{text}");
    }

    fn scratch(tag: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!("dsport-storero-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        p
    }

    /// With the switch: a whole session's store traffic leaves the prepared store as it was (no
    /// file, folder, size or modified time changed), and a missing entry is served in memory.
    #[test]
    fn a_read_only_session_writes_nothing() {
        let root = scratch("ro");
        prepare(&root);
        let before = snapshot(&root);
        run_child(&root, "ro");
        assert_eq!(snapshot(&root), before);
        let _ = std::fs::remove_dir_all(&root);
    }

    /// The marker handle: with the switch a write, a removal and a read stay in memory and shadow
    /// the disk's file; without it they are the disk's.
    #[test]
    fn markers_stay_in_memory_with_the_switch_and_on_the_disk_without() {
        let root = scratch("markers");
        let (f, g) = (root.join("a.txt"), root.join("b.txt"));
        std::fs::write(&f, "disk").unwrap();
        let before = snapshot(&root);
        let ro = Markers::with_read_only(true);
        assert!(ro.read_only());
        assert_eq!(ro.read(&f), Some("disk".to_string()), "a read sees the disk until the session changes it");
        assert!(ro.write(&f, "mem"));
        assert_eq!(ro.read(&f), Some("mem".to_string()));
        ro.remove(&f);
        assert_eq!(ro.read(&f), None, "a removed file reads as gone though the disk still has it");
        assert!(ro.write(&g, "new"));
        assert_eq!(ro.read(&g), Some("new".to_string()));
        assert_eq!(snapshot(&root), before, "the disk changed");
        assert_eq!(std::fs::read_to_string(&f).unwrap(), "disk");
        let rw = Markers::with_read_only(false);
        assert!(!rw.read_only());
        assert_eq!(rw.read(&f), Some("disk".to_string()));
        assert!(rw.write(&g, "new"));
        assert_eq!(std::fs::read_to_string(&g).unwrap(), "new");
        rw.remove(&f);
        assert!(!f.exists());
        assert_eq!(rw.read(&f), None);
        assert!(!rw.write(&root.join("no-folder").join("c.txt"), "x"), "a write that fails says so");
        let _ = std::fs::remove_dir_all(&root);
    }

    /// The same traffic without it behaves as before: files are written, other versions go.
    #[test]
    fn without_the_switch_the_stores_are_written() {
        let root = scratch("rw");
        prepare(&root);
        run_child(&root, "rw");
        let after = snapshot(&root);
        assert!(!after.contains_key("translations/0000000000000000"), "other translator version kept: {after:?}");
        assert!(!after.contains_key(&format!("translations/{}/stale.tmp", rdna::SOURCE_HASH)));
        assert!(after.keys().any(|k| k.ends_with(".tr") && k.starts_with(&format!("translations/{}/", rdna::SOURCE_HASH))), "no translation written: {after:?}");
        assert!(after.contains_key("pipelines/c0000000000000007.bin"), "no pipeline file written: {after:?}");
        assert!(after.contains_key("pipelines/binaries-mode.txt"));
        assert!(!after.contains_key("pipelines/c0000000000000001.bin"), "a refused pipeline file kept");
        assert!(after.contains_key("specs/shader-specs.code"));
        assert!(after["specs/shader-specs.txt.used"].0.unwrap() < 6000 * 19, "the usage file was not compacted");
        let _ = std::fs::remove_dir_all(&root);
    }
}
