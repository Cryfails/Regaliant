//! Which pipelines recent sessions used (`<shader-spec store>.used`), so the
//! precompile (`gpu::precompile`) keeps alive only those it will likely
//! need. Every pipeline costs the driver host memory while it lives: ~2.6
//! MiB made from pipeline binaries, ~0.5 MiB through cache files (`dsport
//! --compile-bench` with `DS_CB_MEMTEST`, FINDINGS.md 2026-11-09); a
//! precompile of every learned spec and recipe made ~15,000 pipelines a
//! boot, ~2,000 of them used, and the process committed 73 GB.
//!
//! The file holds lines `<session> <key> [<id>]` (a pipeline map key: compute
//! `push_key(translation key, push mode)`, graphics the pipeline-state
//! hash; the id: see below), one per pipeline a session used, appended every
//! 10 s by a background thread. A session's number is the file's highest plus
//! one. "Recent": used in one of the last `DS_PIPE_RECENT` sessions (default 16).
//!
//! A key changes with the translation: it is a hash of the program, the spec and
//! (graphics) the state, and a spec field a build adds or a switch flips (`pkrtz_rtz`)
//! gives every pipeline a new key, so after such a change no key was "recent" and
//! the precompile and the startup preload made nothing live (session 221407 after
//! the pkrtz change: 0 compute pipelines kept, 373 compute and 474 graphics first-use
//! misses, 2.9 s and 2.5 s). So each line also holds an id, the pipeline named without
//! those switches (`compute_id`, `gfx_id`): the program's code hash and user-register
//! plan key with a spec hash taken after `stable_spec` set the translator-wide switches
//! to fixed values, and for graphics the stages' ids with the baked state. A pipeline
//! is recent when its key or its id is. The id is optional on a line (files written
//! before it, and pipelines noted before they were created, have none); an older reader
//! ignores the third field.
//!
//! Left out of the id (they change the output of a translation, not which program,
//! registers, resources or state a pipeline stands for, and each is one value for
//! a whole session or a function of the program's code, so within a session a key and
//! its id correspond one to one and behaviour without a translation change is the
//! same): `pkrtz_rtz`, `hw_bounds`, `dom_nest`, `force_dispatcher`, `dispatcher_for_loops`,
//! `reg_vars`, `lane_guards`, `mip_views`, `lod_lean`, `sgpr_ubo`, the mirror-mode marks
//! (`write_marks`, `marks_*`, `touch_*`), the diagnosis ballasts, the program-list
//! modes (`per_lane`, `lane_votes`, `lockstep_off`, `sg_waves`, `sg_appends`) and the
//! program's address (`code_base`). Kept: everything that picks a variant within a
//! session, among them `lod_stats` (a pixel stage measures per draw), the batched and
//! address forms, and the resources' and targets' formats.

use parking_lot::Mutex;
use rdna::translate::Spec;
use std::collections::{HashMap, HashSet};
use std::hash::{Hash, Hasher};
use std::io::Write;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

static PATH: OnceLock<std::path::PathBuf> = OnceLock::new();

struct State {
    session: u64,
    /// The pipelines used in recent sessions, each with the last session that used it.
    recent: HashMap<u64, u64>,
    /// The same by translation-independent id (`compute_id`, `gfx_id`).
    recent_ids: HashMap<u64, u64>,
}

static STATE: OnceLock<State> = OnceLock::new();
/// Keys used this session, noted once each, and those not written yet.
static NOTED: Mutex<Option<HashSet<u64>>> = Mutex::new(None);
static PENDING: Mutex<Vec<u64>> = Mutex::new(Vec::new());
/// The ids of the pipelines this process created, by key (`register`), written with their keys.
static IDS: Mutex<Option<HashMap<u64, u64>>> = Mutex::new(None);
/// [keys used this session, keys written, recent keys loaded, lines read, recent ids loaded,
/// pipelines found recent through their id only].
static STATS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// What makes each pipeline this process created, by key (`register_job`): the level sets
/// record it (`levelset`).
static JOBS: Mutex<Option<HashMap<u64, super::levelset::LevelJob>>> = Mutex::new(None);

thread_local! {
    /// Keys this thread noted already in the level it last saw (`levelset::epoch`): no global lock
    /// after a key's first use on a thread in a level.
    static HERE: std::cell::RefCell<(u64, HashSet<u64>)> = std::cell::RefCell::new((0, HashSet::new()));
}

/// The usage file beside the shader-spec store (`precompile::set_store`).
pub fn set_path(store: &std::path::Path) {
    let mut name = store.file_name().map(|n| n.to_os_string()).unwrap_or_default();
    name.push(".used");
    let _ = PATH.set(store.with_file_name(name));
}

fn keep_sessions() -> u64 {
    std::env::var("DS_PIPE_RECENT").ok().and_then(|v| v.parse().ok()).unwrap_or(16)
}

/// What the usage file's text holds: each key's last session and last known id, each id's last
/// session, the highest session, the lines read.
struct Parsed {
    last: HashMap<u64, (u64, Option<u64>)>,
    last_ids: HashMap<u64, u64>,
    top: u64,
    lines: u64,
}

/// Reads the usage file's text: lines `<session> <key>` (all of an older file's) and
/// `<session> <key> <id>`; a line that does not read is skipped.
fn parse(text: &str) -> Parsed {
    let mut p = Parsed { last: HashMap::new(), last_ids: HashMap::new(), top: 0, lines: 0 };
    for l in text.lines() {
        let mut it = l.split_whitespace();
        let (Some(s), Some(k)) = (it.next().and_then(|s| s.parse::<u64>().ok()), it.next().and_then(|k| u64::from_str_radix(k, 16).ok())) else { continue };
        let id = it.next().and_then(|x| u64::from_str_radix(x, 16).ok());
        p.lines += 1;
        p.top = p.top.max(s);
        let e = p.last.entry(k).or_insert((0, None));
        if s >= e.0 {
            e.0 = s;
            if id.is_some() {
                e.1 = id;
            }
        } else if e.1.is_none() {
            e.1 = id;
        }
        if let Some(i) = id {
            let e = p.last_ids.entry(i).or_insert(0);
            *e = (*e).max(s);
        }
    }
    p
}

fn state() -> &'static State {
    STATE.get_or_init(|| {
        let text = PATH.get().and_then(|p| std::fs::read_to_string(p).ok()).unwrap_or_default();
        let Parsed { last, last_ids, top, lines } = parse(&text);
        let session = top + 1;
        let keep = keep_sessions();
        let recent: HashMap<u64, u64> = last.iter().filter(|&(_, &(s, _))| s + keep >= session).map(|(&k, &(s, _))| (k, s)).collect();
        let recent_ids: HashMap<u64, u64> = last_ids.iter().filter(|&(_, &s)| s + keep >= session).map(|(&i, &s)| (i, s)).collect();
        // A file of many repeated or old lines is written again with each
        // key's last session (keys older than four times the window go).
        // (Not in a read-only session, `DS_STORE_READONLY` (`storero`).)
        if lines > 2 * last.len() as u64 + 4096 && !super::storero::active() {
            if let Some(p) = PATH.get() {
                let mut out = String::new();
                for (k, &(s, id)) in &last {
                    if s + 4 * keep >= session {
                        match id {
                            Some(i) => out.push_str(&format!("{s} {k:016x} {i:016x}\n")),
                            None => out.push_str(&format!("{s} {k:016x}\n")),
                        }
                    }
                }
                let tmp = p.with_extension("used.tmp");
                if std::fs::write(&tmp, out).is_ok() {
                    let _ = std::fs::rename(&tmp, p);
                }
            }
        }
        STATS[2].store(recent.len() as u64, Ordering::Relaxed);
        STATS[3].store(lines, Ordering::Relaxed);
        STATS[4].store(recent_ids.len() as u64, Ordering::Relaxed);
        crate::info!("gpu: pipeline uses: session {session}, {} pipelines ({} ids) used in the last {keep} sessions ({lines} lines read)", recent.len(), recent_ids.len());
        // (A read-only session appends nothing: no thread.)
        if !super::storero::active() {
            let _ = std::thread::Builder::new().name("pipe-uses".into()).spawn(|| loop {
                std::thread::sleep(std::time::Duration::from_secs(10));
                flush();
            });
        }
        State { session, recent, recent_ids }
    })
}

/// Whether a recent session used the pipeline of `key`.
pub fn recent(key: u64) -> bool {
    state().recent.contains_key(&key)
}

/// The last session that used the pipeline of `key`, if one of the recent ones did (the startup
/// preload takes the latest first, `gpu::preload`; 2026-11-28).
pub fn recent_session(key: u64) -> Option<u64> {
    state().recent.get(&key).copied()
}

/// How many pipelines recent sessions used (the startup preload's line).
pub fn recent_count() -> u64 {
    state().recent.len() as u64
}

/// Whether a recent session used the pipeline of `key` or, after a translation change gave it
/// a new key, the pipeline of `id` (`compute_id`, `gfx_id`; computed only when the key is not
/// recent).
pub fn recent_or_id(key: u64, id: impl FnOnce() -> u64) -> bool {
    recent_session_or_id(key, id).is_some()
}

/// `recent_session` through the key, else through the id.
pub fn recent_session_or_id(key: u64, id: impl FnOnce() -> u64) -> Option<u64> {
    let st = state();
    if let Some(&s) = st.recent.get(&key) {
        return Some(s);
    }
    let s = st.recent_ids.get(&id()).copied();
    if s.is_some() {
        STATS[5].fetch_add(1, Ordering::Relaxed);
    }
    s
}

/// How many pipelines were found recent through their id only (their key is not a recent one).
pub fn found_by_id() -> u64 {
    STATS[5].load(Ordering::Relaxed)
}

/// The pipeline of `key` was created (or loaded): its id is kept to be written with its key
/// when a draw or dispatch uses it. Called where the translation is at hand.
pub fn register(key: u64, id: impl FnOnce() -> u64) {
    // (Ids are kept to be written: a read-only session writes none.)
    if PATH.get().is_none() || super::storero::active() {
        return;
    }
    let mut g = IDS.lock();
    let m = g.get_or_insert_with(HashMap::new);
    if !m.contains_key(&key) {
        m.insert(key, id());
    }
}

/// `s` with the translator-wide switches set to fixed values (see the module's text).
fn stable_spec(s: &Spec) -> Spec {
    let mut s = s.clone();
    s.code_base = 0;
    s.pkrtz_rtz = false;
    s.hw_bounds = false;
    s.dom_nest = false;
    s.force_dispatcher = false;
    s.dispatcher_for_loops = false;
    s.reg_vars = false;
    s.lane_guards = false;
    s.mip_views = false;
    s.lod_lean = false;
    s.sgpr_ubo = 0;
    s.write_marks = false;
    s.marks_untouched = false;
    s.marks_part = false;
    s.marks_held = false;
    s.touch_test = false;
    s.mark_twice = false;
    s.touch_twice = false;
    s.part_twice = false;
    s.dep_loads = false;
    s.per_lane = false;
    s.lane_votes = false;
    s.lockstep_off = false;
    s.sg_waves = false;
    s.sg_appends = false;
    s
}

fn hash_of<T: Hash>(t: &T) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    t.hash(&mut h);
    h.finish()
}

/// A stage's id: its program (code hash and user registers: `Translated::key` has them with the
/// spec's hash folded in, taken out again here) and its spec without the translator-wide
/// switches. `key` is `Translated::key`, `spec` `Translated::spec`.
pub fn stage_id(key: u64, spec: &Spec) -> u64 {
    let plan_key = key ^ hash_of(spec).rotate_left(1);
    hash_of(&(0x5354_4147u32, plan_key, hash_of(&stable_spec(spec))))
}

/// The id of a compute pipeline (not its push-descriptor mode, which the device decides).
pub fn compute_id(tr: &super::shaders::Translated) -> u64 {
    stage_id(tr.key, &tr.spec)
}

/// The id of a graphics pipeline: its stages' ids and its baked state.
pub fn gfx_id(vs: &super::shaders::Translated, ps: Option<&super::shaders::Translated>, state: &super::exec::GfxState) -> u64 {
    hash_of(&(0x4746_5849u32, stage_id(vs.key, &vs.spec), ps.map(|p| stage_id(p.key, &p.spec)), state))
}

/// The pipeline of `key` is made by `job` (the level sets, `levelset`): kept where the translation
/// is at hand, at creation, like its id.
pub fn register_job(key: u64, job: impl FnOnce() -> super::levelset::LevelJob) {
    if PATH.get().is_none() || super::storero::active() {
        return;
    }
    let mut g = JOBS.lock();
    let m = g.get_or_insert_with(HashMap::new);
    if !m.contains_key(&key) {
        m.insert(key, job());
    }
}

/// The job of the pipeline of `key`, if it was registered (`register_job`).
pub(crate) fn job_of(key: u64) -> Option<super::levelset::LevelJob> {
    JOBS.lock().as_ref().and_then(|m| m.get(&key).copied())
}

/// The code hash of a stage translated with `key` and `spec`: the key folds the plan key (the code
/// hash with the user registers' count and base in its top bits) and the spec's hash
/// (`shaders::translated`), taken out again.
pub fn stage_code_hash(key: u64, spec: &Spec) -> u64 {
    key ^ hash_of(spec).rotate_left(1) ^ (spec.user_sgprs as u64) << 48 ^ (spec.user_base as u64) << 56
}

/// The job that makes a compute pipeline of this translation.
pub fn compute_job(tr: &super::shaders::Translated) -> super::levelset::LevelJob {
    super::levelset::LevelJob::Compute(stage_code_hash(tr.key, &tr.spec))
}

/// The job that makes a graphics pipeline of these stages (pixel 0: none).
pub fn gfx_job(vs: &super::shaders::Translated, ps: Option<&super::shaders::Translated>) -> super::levelset::LevelJob {
    super::levelset::LevelJob::Graphics(stage_code_hash(vs.key, &vs.spec), ps.map_or(0, |p| stage_code_hash(p.key, &p.spec)))
}

/// A draw or dispatch used the pipeline of `key`. A thread meets a key's slow path once per
/// level (`levelset::epoch`): the session's set and the file see it once, the level's set once
/// per level.
#[inline]
pub fn note(key: u64) {
    let epoch = super::levelset::epoch();
    if HERE.with(|h| {
        let h = h.borrow();
        h.0 == epoch && h.1.contains(&key)
    }) {
        return;
    }
    note_slow(key, epoch);
}

#[cold]
fn note_slow(key: u64, epoch: u64) {
    HERE.with(|h| {
        let mut h = h.borrow_mut();
        if h.0 != epoch {
            h.0 = epoch;
            h.1.clear();
        }
        h.1.insert(key);
    });
    let first = NOTED.lock().get_or_insert_with(HashSet::new).insert(key);
    if first {
        STATS[0].fetch_add(1, Ordering::Relaxed);
        if !super::storero::active() {
            PENDING.lock().push(key);
        }
    }
    super::levelset::note_key(key);
}

/// Appends the keys used since the last flush, each with its id when its pipeline was
/// registered (`register`).
fn flush() {
    super::levelset::flush();
    let keys = std::mem::take(&mut *PENDING.lock());
    if keys.is_empty() || super::storero::active() {
        return;
    }
    let Some(p) = PATH.get() else { return };
    let s = state().session;
    let mut out = String::with_capacity(keys.len() * 40);
    {
        let g = IDS.lock();
        for k in &keys {
            match g.as_ref().and_then(|m| m.get(k)) {
                Some(i) => out.push_str(&format!("{s} {k:016x} {i:016x}\n")),
                None => out.push_str(&format!("{s} {k:016x}\n")),
            }
        }
    }
    match std::fs::OpenOptions::new().create(true).append(true).open(p).and_then(|mut f| f.write_all(out.as_bytes())) {
        Ok(()) => {
            STATS[1].fetch_add(keys.len() as u64, Ordering::Relaxed);
        }
        Err(e) => {
            static WARNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !WARNED.swap(true, Ordering::Relaxed) {
                crate::warn!("gpu: pipeline uses not stored in {} ({e})", p.display());
            }
        }
    }
}

/// Status line part.
pub fn line() -> String {
    if STATE.get().is_none() {
        return String::new();
    }
    format!(
        "pipeline uses (session {}): {} pipelines used this session, {} written; {} used in recent sessions ({} ids, {} found through their id only)",
        state().session,
        STATS[0].load(Ordering::Relaxed),
        STATS[1].load(Ordering::Relaxed),
        STATS[2].load(Ordering::Relaxed),
        STATS[4].load(Ordering::Relaxed),
        STATS[5].load(Ordering::Relaxed)
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec() -> Spec {
        let words = "s2 c 12 0 0 0 614c01e1 64,1,1 152 0 - - - - 1 0 0 - 0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0 - b0.0,b20.4,b20.4";
        Spec::from_words(words).expect("words read")
    }

    /// The key a translation of `spec` of program `plan` has (`shaders::translated`).
    fn key_of(plan: u64, s: &Spec) -> u64 {
        plan ^ hash_of(s).rotate_left(1)
    }

    fn id_of(plan: u64, s: &Spec) -> u64 {
        stage_id(key_of(plan, s), s)
    }

    #[test]
    fn id_is_stable_across_translator_switches() {
        let a = spec();
        let base = id_of(0x1234, &a);
        let mut b = a.clone();
        b.pkrtz_rtz = !a.pkrtz_rtz;
        assert_ne!(key_of(0x1234, &a), key_of(0x1234, &b), "the switch changes the key");
        assert_eq!(base, id_of(0x1234, &b));
        let mut c = a.clone();
        c.pkrtz_rtz = true;
        c.hw_bounds = !a.hw_bounds;
        c.dom_nest = true;
        c.lod_lean = true;
        c.sgpr_ubo = 3;
        c.write_marks = true;
        c.touch_test = true;
        c.per_lane = true;
        c.lockstep_off = true;
        c.code_base = 0xdead_0000;
        assert_ne!(key_of(0x1234, &a), key_of(0x1234, &c));
        assert_eq!(base, id_of(0x1234, &c));
    }

    /// The code hash comes back out of a translation's key and spec, whatever the user registers
    /// and the spec's other fields (`shaders::a7_translation_key`'s formula).
    #[test]
    fn the_code_hash_comes_out_of_the_key() {
        let code = 0x0123_4567_89ab_cdefu64;
        for (sgprs, base) in [(0u16, 0u16), (12, 0), (16, 8), (3, 255)] {
            let mut s = spec();
            s.user_sgprs = sgprs;
            s.user_base = base;
            let plan_key = code ^ (sgprs as u64) << 48 ^ (base as u64) << 56;
            assert_eq!(stage_code_hash(key_of(plan_key, &s), &s), code);
        }
        // (Another spec of the same program: the same code hash, another key.)
        let a = spec();
        let mut b = spec();
        b.wave64 = !a.wave64;
        let pk = code ^ (a.user_sgprs as u64) << 48 ^ (a.user_base as u64) << 56;
        assert_ne!(key_of(pk, &a), key_of(pk, &b));
        assert_eq!(stage_code_hash(key_of(pk, &a), &a), stage_code_hash(key_of(pk, &b), &b));
    }

    #[test]
    fn id_differs_across_real_spec_changes() {
        let a = spec();
        let base = id_of(0x1234, &a);
        assert_ne!(base, id_of(0x1235, &a), "another program");
        let mut b = a.clone();
        b.cs_local_size = [8, 8, 1];
        assert_ne!(base, id_of(0x1234, &b));
        let mut b = a.clone();
        b.wave64 = !a.wave64;
        assert_ne!(base, id_of(0x1234, &b));
        let mut b = a.clone();
        b.lod_stats = !a.lod_stats;
        assert_ne!(base, id_of(0x1234, &b), "a pixel stage measures per draw");
        let mut b = a.clone();
        b.batched = !a.batched;
        assert_ne!(base, id_of(0x1234, &b));
        let mut b = a.clone();
        b.resources.push(rdna::translate::ResSpec::Sampler);
        assert_ne!(base, id_of(0x1234, &b));
        // (The same spec and program again: the same id.)
        assert_eq!(base, id_of(0x1234, &a.clone()));
    }

    #[test]
    fn old_and_new_lines_read() {
        // An older file: two fields a line, a repeated key, a damaged line.
        let old = "1 00000000000000aa\n2 00000000000000bb\nzz 1\n3 00000000000000aa\n";
        let p = parse(old);
        assert_eq!((p.top, p.lines, p.last.len(), p.last_ids.len()), (3, 3, 2, 0));
        assert_eq!(p.last[&0xaa], (3, None));
        // New lines: with an id; the same id under a new key (a translation change); a line
        // without one after it does not drop the id.
        let new = "4 00000000000000aa 0000000000000f01\n5 00000000000000cc 0000000000000f01\n6 00000000000000aa\n";
        let p = parse(&format!("{old}{new}"));
        assert_eq!(p.top, 6);
        assert_eq!(p.last[&0xaa], (6, Some(0xf01)));
        assert_eq!(p.last[&0xcc], (5, Some(0xf01)));
        assert_eq!(p.last[&0xbb], (2, None));
        assert_eq!(p.last_ids[&0xf01], 5);
        // (An id that does not read is none; the line counts.)
        let p = parse("7 00000000000000dd xyz\n");
        assert_eq!(p.last[&0xdd], (7, None));
    }

    /// The usage file holds pipeline keys and ids (hashes), never spec words, so no line of it has a words token to skip: a file written by
    /// a build of the earlier words token (`s1`) reads whole, its keys and ids simply match no pipeline of this build (not recent, nothing
    /// fails), and a line of this build's pipeline beside them is found by its key and by its id. Must change nothing: a file of this
    /// build's lines alone reads as it did.
    #[test]
    fn a_usage_file_of_an_earlier_words_token_reads_whole_and_matches_no_pipeline_of_this_build() {
        let a = spec();
        let (key, id) = (key_of(0x1234, &a), id_of(0x1234, &a));
        // (Keys and ids the earlier build gave its pipelines: other values than this build's for the same program.)
        let (old_key, old_id) = (key ^ 0x5151_5151, id ^ 0x2a2a_2a2a);
        let file = format!("1 {old_key:016x} {old_id:016x}\n2 {old_key:016x}\n3 {key:016x} {id:016x}\n");
        let p = parse(&file);
        assert_eq!((p.top, p.lines, p.last.len(), p.last_ids.len()), (3, 3, 2, 2));
        assert_eq!(p.last[&key], (3, Some(id)));
        assert_eq!(p.last[&old_key], (2, Some(old_id)));
        assert_eq!(p.last_ids[&id], 3);
        // (No spec words token is in the file; a pipeline of another spec of the program is not recent.)
        assert!(!file.contains("s1 ") && !file.contains(rdna::translate::WORDS_TOKEN));
        let other = {
            let mut b = a.clone();
            b.cs_local_size = [8, 8, 1];
            b
        };
        assert!(!p.last.contains_key(&key_of(0x1234, &other)));
        assert!(!p.last_ids.contains_key(&id_of(0x1234, &other)));
        // (This build's lines alone.)
        let alone = parse(&format!("3 {key:016x} {id:016x}\n"));
        assert_eq!((alone.top, alone.lines, alone.last.len()), (3, 1, 1));
    }
}

/// The read-only session's child process (`storero`'s tests).
#[cfg(test)]
mod storero_tests {
    use super::*;

    #[test]
    fn child() {
        let Some((ro, root)) = crate::gpu::storero::child() else { return };
        let store = root.join("specs").join("shader-specs.txt");
        set_path(&store);
        let used = PATH.get().unwrap().clone();
        // (The first read: a file of many repeated lines is written again, unless read-only.)
        assert!(!recent(0x77));
        register(5, || 9);
        note(5);
        note(6);
        assert_eq!(STATS[0].load(Ordering::Relaxed), 2, "keys used this session count either way");
        flush();
        let text = std::fs::read_to_string(&used).unwrap_or_default();
        if ro {
            assert_eq!(text.lines().count(), 6000);
            assert!(PENDING.lock().is_empty());
        } else {
            assert!(text.lines().count() < 6000, "compacted and appended");
            assert!(text.lines().any(|l| l.ends_with(" 0000000000000005 0000000000000009")), "{text}");
        }
    }
}
