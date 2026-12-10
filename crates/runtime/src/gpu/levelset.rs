//! The pipelines each level uses (`<shader-spec store>.levels`, 2026-12-10).
//!
//! A PC engine keeps the pipeline set of each level and makes it when that level loads. The
//! title prints "Loading world <name> (area:<n> block:<n>)" at every level load
//! (`hle::kernel::fs::console_write`); that text, spaces joined with `_`, names the level
//! (`level_token`). From then until the next such line the level is current (`enter`), and each
//! pipeline a draw or dispatch uses is recorded under it, once per level and program
//! (`note_key`, called from `pipeuse::note` the first time a thread meets a pipeline in a level).
//!
//! What is recorded is the job that makes the pipeline, not the pipeline: a compute program by
//! its code hash, a graphics pipeline by its two stages' code hashes (`LevelJob`). A pipeline's
//! key and its translation depend on the build, a code hash does not, and the startup preload's
//! jobs are exactly these (`precompile::PreJob`); so the set can be matched to the jobs without
//! translating any of them (a translation is 50 ms of CPU from the cache, `preload::JOB_MS`),
//! which is what a level load needs to make the level's own jobs first
//! (`preload::level_load`). The set holds every learned spec of a recorded program (a superset of
//! what the level used: the program's other specs are cheap beside the translation).
//!
//! The file holds lines `<level> c <code hash>` and `<level> g <vertex code hash> <pixel code
//! hash>` (pixel 0: none), hex, appended every 10 s by the thread of the pipeline uses
//! (`pipeuse::flush`). It is append-only and holds each (level, job) once, so it grows only with
//! what a new session learns. A read-only session (`DS_STORE_READONLY`, `storero`) records and
//! writes nothing, and still reads the file. A level with no recorded set (a first visit, a store
//! built by the launcher's preparation or `--precompile-all`, which run no level) has none: its
//! load falls back to the whole-store pass of before. The store build tools do not fill the
//! file: only play does, as the pipeline uses file.
//!
//! Cost: `pipeuse::note` (every draw or dispatch) reads `epoch` (one relaxed load) beside the
//! thread's own set of keys it had; a key a thread meets for the first time in a level (one per
//! pipeline per level per thread) takes the slow path, which adds one set insert and one pending
//! line when the job is new to the level. Nothing else runs in a frame. The set is read once at
//! the start, before the title (`set_path`).

use parking_lot::Mutex;
use std::collections::{HashMap, HashSet};
use std::io::Write;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

/// What makes a pipeline, by code hashes: a compute program (`precompile::Job::Code`), or a
/// graphics pipeline's vertex and pixel programs (`precompile::GfxRecipe::vs`, `ps`; 0: no pixel
/// stage).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) enum LevelJob {
    Compute(u64),
    Graphics(u64, u64),
}

/// Most characters of a level's name kept.
const NAME_MAX: usize = 96;

/// A level's name from the title's line: the text after "Loading world" (the whole text when the
/// words are not there), its words joined by `_` and cut at `NAME_MAX` characters; None when it
/// holds no word. "[MSG-General] Loading world 4-2 (area:3 block:1)" is `4-2_(area:3_block:1)`.
pub(crate) fn level_token(text: &str) -> Option<String> {
    let rest = text.split_once("Loading world").map_or(text, |(_, r)| r);
    let mut out = String::new();
    for w in rest.split_whitespace() {
        if !out.is_empty() {
            out.push('_');
        }
        out.push_str(w);
    }
    let out: String = out.chars().filter(|c| !c.is_control()).take(NAME_MAX).collect();
    (!out.is_empty()).then_some(out)
}

/// A store line of `job` under `level` (with its newline).
pub(crate) fn format_line(level: &str, job: LevelJob) -> String {
    match job {
        LevelJob::Compute(h) => format!("{level} c {h:016x}\n"),
        LevelJob::Graphics(vs, ps) => format!("{level} g {vs:016x} {ps:016x}\n"),
    }
}

/// A store line's level and job; None when it does not read (a line cut short, another form).
pub(crate) fn parse_line(line: &str) -> Option<(String, LevelJob)> {
    let mut it = line.split_ascii_whitespace();
    let level = it.next()?;
    let hex = |s: Option<&str>| u64::from_str_radix(s?, 16).ok();
    let job = match it.next()? {
        "c" => LevelJob::Compute(hex(it.next())?),
        "g" => LevelJob::Graphics(hex(it.next())?, hex(it.next())?),
        _ => return None,
    };
    it.next().is_none().then(|| (level.to_string(), job))
}

/// The recorded sets: per level, its jobs in the order they were first recorded, and the same as a
/// set.
#[derive(Default)]
pub(crate) struct Sets {
    by_level: HashMap<String, (Vec<LevelJob>, HashSet<LevelJob>)>,
    /// Lines read.
    pub lines: u64,
}

impl Sets {
    /// The sets a store file's text holds (lines that do not read are passed).
    pub(crate) fn from_text(text: &str) -> Sets {
        let mut s = Sets::default();
        for l in text.lines() {
            if let Some((level, job)) = parse_line(l) {
                s.add(&level, job);
                s.lines += 1;
            }
        }
        s
    }

    /// Adds `job` to `level`'s set: true when it was new to it.
    pub(crate) fn add(&mut self, level: &str, job: LevelJob) -> bool {
        let e = self.by_level.entry(level.to_string()).or_default();
        if e.1.insert(job) {
            e.0.push(job);
            true
        } else {
            false
        }
    }

    /// `level`'s jobs in their recorded order (empty: none recorded).
    pub(crate) fn jobs(&self, level: &str) -> Vec<LevelJob> {
        self.by_level.get(level).map(|e| e.0.clone()).unwrap_or_default()
    }

    /// How many levels have a set.
    pub(crate) fn levels(&self) -> usize {
        self.by_level.len()
    }
}

static PATH: OnceLock<std::path::PathBuf> = OnceLock::new();
static SETS: Mutex<Option<Sets>> = Mutex::new(None);
/// The level the title loaded last (its token), and how many times a level was entered: a thread
/// compares its own copy of the count with this one (`epoch`).
static CURRENT: Mutex<Option<Arc<str>>> = Mutex::new(None);
static EPOCH: AtomicU64 = AtomicU64::new(0);
/// Lines not written yet.
static PENDING: Mutex<String> = Mutex::new(String::new());
/// [new (level, job) pairs recorded this session, lines read at the start, levels entered].
static STATS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// The levels file beside the shader-spec store (`precompile::set_store`); its text is read now,
/// before the title starts.
pub fn set_path(store: &std::path::Path) {
    let mut name = store.file_name().map(|n| n.to_os_string()).unwrap_or_default();
    name.push(".levels");
    let p = store.with_file_name(name);
    let text = std::fs::read(&p).map(|b| String::from_utf8_lossy(&b).into_owned()).unwrap_or_default();
    let sets = Sets::from_text(&text);
    STATS[1].store(sets.lines, Ordering::Relaxed);
    *SETS.lock() = Some(sets);
    let _ = PATH.set(p);
}

/// The title loaded a level (`line` holds its "Loading world" text): it is the current level from
/// now, a thread's keys of the last level are forgotten at its next use (`epoch`), and its token
/// is returned (None: the line names none).
pub fn enter(line: &str) -> Option<Arc<str>> {
    let level: Option<Arc<str>> = level_token(line).map(Arc::from);
    *CURRENT.lock() = level.clone();
    EPOCH.fetch_add(1, Ordering::Release);
    STATS[2].fetch_add(1, Ordering::Relaxed);
    level
}

/// How many levels were entered (`pipeuse::note` keeps one set of keys per value).
#[inline]
pub fn epoch() -> u64 {
    EPOCH.load(Ordering::Relaxed)
}

/// A thread met the pipeline of `key` for the first time in the current level: its job is added
/// to the level's set when it is new there, and queued for the file. Nothing in a read-only
/// session, with no store, in no level, or for a pipeline with no registered job.
pub(crate) fn note_key(key: u64) {
    let Some(level) = CURRENT.lock().clone() else { return };
    let Some(job) = super::pipeuse::job_of(key) else { return };
    record(&level, job);
}

/// Adds `job` to `level` and queues its line; true when it was new.
fn record(level: &str, job: LevelJob) -> bool {
    if PATH.get().is_none() || super::storero::active() {
        return false;
    }
    let new = SETS.lock().get_or_insert_with(Sets::default).add(level, job);
    if new {
        PENDING.lock().push_str(&format_line(level, job));
        STATS[0].fetch_add(1, Ordering::Relaxed);
    }
    new
}

/// `level`'s recorded jobs, in their recorded order (empty: none recorded).
pub(crate) fn jobs_of(level: &str) -> Vec<LevelJob> {
    SETS.lock().as_ref().map(|s| s.jobs(level)).unwrap_or_default()
}

/// Appends the queued lines to the file (the pipeline uses' 10 s thread, `pipeuse::flush`).
pub(crate) fn flush() {
    if PENDING.lock().is_empty() || super::storero::active() {
        return;
    }
    let text = std::mem::take(&mut *PENDING.lock());
    let Some(p) = PATH.get() else { return };
    if let Err(e) = std::fs::OpenOptions::new().create(true).append(true).open(p).and_then(|mut f| f.write_all(text.as_bytes())) {
        static WARNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !WARNED.swap(true, Ordering::Relaxed) {
            crate::warn!("gpu: level pipeline sets not stored in {} ({e})", p.display());
        }
    }
}

/// [levels with a set, new pairs recorded this session, lines read at the start] for the preload's
/// line.
pub(crate) fn stats() -> (usize, u64, u64) {
    (SETS.lock().as_ref().map_or(0, |s| s.levels()), STATS[0].load(Ordering::Relaxed), STATS[1].load(Ordering::Relaxed))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The title's line names the level; every word joins; no word, no level.
    #[test]
    fn the_level_is_named_by_the_loading_line() {
        assert_eq!(level_token("[MSG-General] Loading world 4-2 (area:3 block:1)").as_deref(), Some("4-2_(area:3_block:1)"));
        assert_eq!(level_token("Loading world   1-1  ").as_deref(), Some("1-1"));
        // (Another block of the same world: another level.)
        assert_ne!(level_token("Loading world 4-2 (area:3 block:1)"), level_token("Loading world 4-2 (area:3 block:2)"));
        // (No words after it, or none at all.)
        assert_eq!(level_token("[MSG-General] Loading world"), None);
        assert_eq!(level_token("   "), None);
        // (A very long name is cut.)
        let long = format!("Loading world {}", "x".repeat(500));
        assert_eq!(level_token(&long).unwrap().len(), NAME_MAX);
        // (The same text twice: the same token.)
        assert_eq!(level_token("Loading world a b"), level_token("x Loading world a  b"));
    }

    /// A store line round trips in each form; lines that do not read are refused.
    #[test]
    fn lines_round_trip() {
        let c = LevelJob::Compute(0xdead_beef_0000_0001);
        let g = LevelJob::Graphics(0x1111, 0x2222);
        let g0 = LevelJob::Graphics(0x3333, 0);
        for job in [c, g, g0] {
            let l = format_line("4-2_(area:3_block:1)", job);
            assert!(l.ends_with('\n'));
            assert_eq!(parse_line(l.trim_end()), Some(("4-2_(area:3_block:1)".to_string(), job)));
        }
        assert_eq!(format_line("a", c), "a c deadbeef00000001\n");
        assert_eq!(format_line("a", g0), "a g 0000000000003333 0000000000000000\n");
        for bad in ["", "a", "a c", "a c zz", "a g 11", "a g 11 zz", "a x 11", "a c 11 22", "a g 11 22 33"] {
            assert_eq!(parse_line(bad), None, "{bad}");
        }
    }

    /// A made-up file: sets per level, in recorded order, each job once, a damaged line passed.
    #[test]
    fn sets_read_per_level_in_order() {
        let text = "L1 c 000000000000000a\nL1 g 0000000000000001 0000000000000002\nL2 c 000000000000000a\nL1 c 000000000000000a\nL1 c 00zz\ncut off\nL1 c 000000000000000b\nL1 g 0000000000000001 0";
        let s = Sets::from_text(text);
        assert_eq!(s.levels(), 2);
        assert_eq!(
            s.jobs("L1"),
            vec![LevelJob::Compute(0xa), LevelJob::Graphics(1, 2), LevelJob::Compute(0xb), LevelJob::Graphics(1, 0)]
        );
        assert_eq!(s.jobs("L2"), vec![LevelJob::Compute(0xa)]);
        // (Not recorded: nothing, the preload's fallback.)
        assert!(s.jobs("L3").is_empty());
        // (Lines read: the repeated one counts, the damaged one does not: 6 read of 8.)
        assert_eq!(s.lines, 6);
    }

    /// A job is new once per level, and new again in another level.
    #[test]
    fn a_job_is_recorded_once_per_level() {
        let mut s = Sets::default();
        let j = LevelJob::Compute(7);
        assert!(s.add("A", j));
        assert!(!s.add("A", j));
        assert!(s.add("B", j));
        assert!(s.add("A", LevelJob::Graphics(7, 0)), "a graphics pair is not the compute program of that hash");
        assert_eq!(s.jobs("A").len(), 2);
        assert_eq!(s.jobs("B").len(), 1);
    }

    /// The file's text of lines written round-trips through the reader (append-only: reading the
    /// sum of two sessions' files gives the union, a repeated pair once).
    #[test]
    fn two_sessions_files_join() {
        let mut a = String::new();
        let mut s1 = Sets::default();
        for j in [LevelJob::Compute(1), LevelJob::Compute(2)] {
            if s1.add("L", j) {
                a.push_str(&format_line("L", j));
            }
        }
        // The second session read the first's set and records only what is new to it.
        let mut s2 = Sets::from_text(&a);
        let mut b = String::new();
        for j in [LevelJob::Compute(2), LevelJob::Compute(3)] {
            if s2.add("L", j) {
                b.push_str(&format_line("L", j));
            }
        }
        assert_eq!(b, format_line("L", LevelJob::Compute(3)));
        let all = Sets::from_text(&format!("{a}{b}"));
        assert_eq!(all.jobs("L"), vec![LevelJob::Compute(1), LevelJob::Compute(2), LevelJob::Compute(3)]);
    }

    /// Made-up levels and use records through the real path (`pipeuse::note`): a pipeline used in a
    /// level lands in that level's set once, a level entered again forgets the thread's keys so the
    /// next level records it too, a use with no level or no registered job records nothing, and the
    /// file holds each pair once. One test: the level, the epoch and the store path are the
    /// process's.
    #[test]
    fn uses_are_recorded_under_the_current_level() {
        use super::super::pipeuse::{note, register_job};
        let dir = std::env::temp_dir().join(format!("dsport-levelset-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let store = dir.join("shader-specs.txt");
        super::super::pipeuse::set_path(&store);
        set_path(&store);
        let file = dir.join("shader-specs.txt.levels");
        let (a, b) = ("A_(area:1_block:1)", "B_(area:2_block:1)");
        let (j1, j2) = (LevelJob::Compute(11), LevelJob::Graphics(21, 22));
        register_job(0x7001, || j1);
        register_job(0x7002, || j2);
        // (Registered once: the second closure is not asked.)
        register_job(0x7001, || panic!("a registered key is not registered again"));

        // Level A: its epoch is new, two pipelines with jobs, one without, each used twice.
        let e0 = epoch();
        assert_eq!(enter("[MSG-General] Loading world A (area:1 block:1)").as_deref(), Some(a));
        assert!(epoch() > e0);
        for k in [0x7001, 0x7001, 0x7002, 0x7003, 0x7002] {
            note(k);
        }
        assert_eq!(jobs_of(a), vec![j1, j2]);
        // Level B: the same pipeline is another level's use.
        assert_eq!(enter("Loading world B (area:2 block:1)").as_deref(), Some(b));
        note(0x7001);
        note(0x7001);
        assert_eq!(jobs_of(b), vec![j1]);
        assert_eq!(jobs_of(a), vec![j1, j2], "A is as it was");
        // Back in A: nothing new (the thread met the keys again, the set holds them).
        enter("Loading world A (area:1 block:1)");
        note(0x7002);
        note(0x7001);
        assert_eq!(jobs_of(a).len(), 2);
        // A line that names no level: no level current, nothing recorded, the count still moves.
        let e1 = epoch();
        assert!(enter("Loading world").is_none());
        assert!(epoch() > e1);
        assert!(CURRENT.lock().is_none());
        note(0x7001);
        note(0x7002);
        assert_eq!(jobs_of(a).len() + jobs_of(b).len(), 3);
        // The file: three lines, in the order recorded, which read back as the same sets.
        flush();
        let text = std::fs::read_to_string(&file).unwrap();
        assert_eq!(text, format!("{}{}{}", format_line(a, j1), format_line(a, j2), format_line(b, j1)));
        let back = Sets::from_text(&text);
        assert_eq!((back.jobs(a), back.jobs(b)), (vec![j1, j2], vec![j1]));
        // (Flushed: nothing is written again.)
        flush();
        assert_eq!(std::fs::read_to_string(&file).unwrap(), text);
        // (This test's own scratch files.)
        let _ = std::fs::remove_file(&file);
        let _ = std::fs::remove_dir(&dir);
    }
}
