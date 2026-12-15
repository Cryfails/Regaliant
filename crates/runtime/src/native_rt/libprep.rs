//! The preparation from the game's shader library (docs/NATIVE-DESIGN.md 9 step 5), its compute
//! part: every compute program of the library made into its general form's pipeline in the
//! pipeline store by `--native-prepare` (a run without the game), so play makes its compute
//! pipelines from their records (~1 ms) instead of compiling them. The programs' identities, specs
//! and pipelines are the executor's own (`shadow::make_prog`, `exec::cs_spec`,
//! `native::exec::build_compute`); their group size, RSRC2 and wave size come from the shader
//! objects (COMPUTE_NUM_THREAD_*, RSRC2, the dispatch modifier's CS_W32_EN), as the title's
//! dispatches take them. A program prepared is noted in the store (a record of kind 'p' holding its
//! identity, keyed by what decides its pipeline: the translator, the driver, the program's code and
//! object, the run's switches), so a later preparation passes it over without decoding it. The
//! variants kept by earlier runs (`prep`) are the check: how many of their programs' general forms
//! the library's are, and why the others are not.
//!
//! The graphics part (NATIVE-DESIGN.md 9 steps 4 and 5): each vertex and pixel stage of the
//! library made into its library in the store (`exec::GfxLibs`), the pixel stage in each state its
//! draws can give it from its object (`ps_forms`: its inputs at their semantics' parameters, the
//! port's own linking), so a draw links its pipeline from them without a compile.
//!
//! `DS_NATIVE_PREPARE_THREADS`: its workers (all CPUs but two by default). `DS_NATIVE_PREPARE=check`:
//! no device and nothing built, the library's programs decoded only, for the checks against the
//! kept variants (`check_only`); `=compute` or `=graphics`: that part alone.

use super::prep::{self, Seed};
use super::shadow::make_prog;
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// A compute program of the library, as its shader object gives it.
struct LibCs {
    /// The executable's own (`make_prog`'s `exe`).
    exe: bool,
    words: Vec<u32>,
    user_sgprs: u16,
    local: [u32; 3],
    rsrc2: u32,
    wave64: bool,
}

/// What decides a compute pipeline's key apart from its classes: the program's identity, wave
/// size, group size and RSRC2 (the executor's `PipeKey` without the classes and batched mode).
type Form = (u64, bool, [u32; 3], u32);

/// The switches a spec may read: every `DS_` variable of the run but the preparation's own, the
/// caches' folder and the ones a run sets for itself (`DS_HOSTED`, the host's name with its process
/// id: with it no run found an earlier one's notes), so a run with others prepares again (its
/// programs then mostly read from the translations and the store).
fn switches() -> String {
    const OWN: [&str; 4] = ["DS_HOSTED", "DS_DIAGNOSTICS_SET", "DS_IME_TEXT", "DS_RUN_IGNORE_PIDS"];
    let mut v: Vec<String> = std::env::vars().filter(|(k, _)| k.starts_with("DS_") && !k.starts_with("DS_NATIVE_PREPARE") && k != "DS_NATIVE_CACHE_DIR" && !OWN.contains(&k.as_str())).map(|(k, v)| format!("{k}={v}")).collect();
    v.sort();
    v.join(",")
}

/// The shader library and the executable's own shaders (`shaderlib::read_executable`), with the
/// bundles that did not read.
fn read_all(root: &std::path::Path) -> (Vec<::native::shaderlib::Bundle>, Vec<(String, String)>) {
    let (mut bundles, mut bad) = ::native::shaderlib::read_game(root);
    match ::native::shaderlib::read_executable(root) {
        Ok(b) => {
            let kinds = |k: ::native::shaderlib::Kind| b.programs.iter().filter(|p| ::native::shaderlib::Object::parse(&p.object).is_some_and(|o| o.kind() == k)).count();
            crate::info!("native prepare: the executable's own shaders ({}): {} ({} compute, {} pixel, {} vertex)", b.path, b.programs.len(), kinds(::native::shaderlib::Kind::Compute), kinds(::native::shaderlib::Kind::Pixel), kinds(::native::shaderlib::Kind::Ngg));
            bundles.push(b);
        }
        Err(e) => {
            crate::warn!("native prepare: the executable's own shaders not read: {e}");
            bad.push(("eboot.bin".into(), e));
        }
    }
    (bundles, bad)
}

/// `read_all` through the runtime's game (a folder or an archive): the shader library, and the
/// executable's own shaders from the decrypted executable the runtime runs (in `code_dir`; a
/// plain ELF: a SELF container's are left to play, ten programs or so).
fn read_all_source(src: &dsconfig::zar::Source, code_dir: &str) -> (Vec<::native::shaderlib::Bundle>, Vec<(String, String)>) {
    let list = |d: &str| src.list(d).map(|v| v.into_iter().map(|e| (e.name, e.dir)).collect()).unwrap_or_default();
    let read = |p: &str| src.read(p).map_err(|e| e.to_string());
    let (mut bundles, mut bad) = ::native::shaderlib::read_game_with(&list, &read);
    let exe = crate::game::join(code_dir, "eboot.bin");
    let b = src.read(&exe).map_err(|e| e.to_string()).and_then(|b| if b.starts_with(b"\x7fELF") { ::native::shaderlib::executable_bundle(&exe, &b) } else { Err("not a plain ELF (a SELF container: its shaders are left to play)".into()) });
    match b {
        Ok(b) => {
            let kinds = |k: ::native::shaderlib::Kind| b.programs.iter().filter(|p| ::native::shaderlib::Object::parse(&p.object).is_some_and(|o| o.kind() == k)).count();
            crate::info!("native prepare: the executable's own shaders ({}): {} ({} compute, {} pixel, {} vertex)", b.path, b.programs.len(), kinds(::native::shaderlib::Kind::Compute), kinds(::native::shaderlib::Kind::Pixel), kinds(::native::shaderlib::Kind::Ngg));
            bundles.push(b);
        }
        Err(e) => {
            crate::warn!("native prepare: the executable's own shaders not read ({exe}): {e}");
            bad.push((exe, e));
        }
    }
    (bundles, bad)
}

/// The library's compute programs, distinct by code and the object's registers.
fn library(bundles: &[::native::shaderlib::Bundle]) -> Vec<LibCs> {
    let mut seen = HashSet::new();
    let mut progs = Vec::new();
    for b in bundles {
        for p in &b.programs {
            let Some(o) = ::native::shaderlib::Object::parse(&p.object) else { continue };
            if o.kind() != ::native::shaderlib::Kind::Compute {
                continue;
            }
            let start = o.program_offset().unwrap_or(0) as usize / 4;
            let Some(words) = p.code.get(start..).filter(|w| !w.is_empty()) else { continue };
            let item = LibCs { exe: b.origin == ::native::shaderlib::Origin::Executable, words: words.to_vec(), user_sgprs: o.user_sgprs(), local: o.threads(), rsrc2: o.rsrc2().unwrap_or(0), wave64: o.dispatch_modifier().unwrap_or(0) & (1 << 15) == 0 };
            // (The executable's apart from the library's: its programs' forms are its own,
            // `Spec::dyn_sampled`, as play gives them by `shadow::exe_hashes`.)
            if seen.insert((::native::shaderlib::hash_words(words), item.user_sgprs, item.local, item.rsrc2, item.wave64, item.exe)) {
                progs.push(item);
            }
        }
    }
    progs
}

/// The preparation's run: its exit status (0 done, 2 no game folder, 3 no device or store).
/// `DS_NATIVE_PREPARE=compute`, `=graphics` or `=kept` (the variants play kept): that part alone.
pub fn run(code_dir: &str, progress: Option<&std::path::Path>) -> i32 {
    let t0 = Instant::now();
    let cwd = std::env::current_dir().unwrap_or_default();
    // (The game's files: the runtime's game, as a player's session reads it (their folder or their
    // archive); a checkout's run without one, the line's tools, its local-data/game.txt.)
    let src = crate::game::source();
    let from_source = !src.path().as_os_str().is_empty();
    let parts = std::env::var("DS_NATIVE_PREPARE").unwrap_or_default();
    if parts == "check" {
        let Some(root) = ::native::game_dir_from(&cwd) else {
            crate::error!("native prepare: no game folder (local-data/game.txt)");
            return 2;
        };
        return check_only(&root);
    }
    let do_kept = parts.is_empty() || parts == "kept";
    let (do_cs, do_gfx) = match parts.as_str() {
        "compute" => (true, false),
        "graphics" => (false, true),
        "kept" => (false, false),
        _ => (true, true),
    };
    // (The modules marked as play's: the store keys them with their marks.)
    let exact = super::exec::exact_for_preparation();
    let threads = std::env::var("DS_NATIVE_PREPARE_THREADS").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or_else(|| std::thread::available_parallelism().map_or(4, |n| n.get().saturating_sub(2))).clamp(1, 32);
    let (bundles, bad) = if from_source {
        crate::info!("native prepare: the game's files from {}", src.display());
        read_all_source(src, code_dir)
    } else {
        let Some(root) = ::native::game_dir_from(&cwd) else {
            crate::error!("native prepare: no game folder (the game not chosen, and no local-data/game.txt)");
            return 2;
        };
        read_all(&root)
    };
    if bundles.is_empty() {
        crate::error!("native prepare: no shader files found in the game's files ({} not read)", bad.len());
        return 2;
    }
    Progress::begin(progress);
    crate::info!("native prepare: the shader library read in {:.1} s: {} bundles ({} not read)", t0.elapsed().as_secs_f64(), bundles.len(), bad.len());
    // The device, as the executor's: the store's, the driver's own cache off.
    ::native::store::set_device_for_store();
    let mut g = match ::native::gpu::Gpu::new() {
        Ok(g) => g,
        Err(e) => {
            crate::error!("native prepare: no device: {e}");
            return 3;
        }
    };
    let cache = super::native_cache();
    if !(::native::store::device_for_store() && g.open_store(cache.join("native-store"), ::native::store::budget())) {
        crate::error!("native prepare: no pipeline store (DS_NATIVE_STORE=0 or DS_NATIVE_COLD=1, or its folder cannot be made)");
        return 3;
    }
    let Some(store) = g.store.clone() else { return 3 };
    for n in store.take_notes() {
        crate::info!("native prepare: {n}");
    }
    // (A game writes the store: nothing made here could be kept. Stopped, as a game's start
    // stops a preparation, and the next one goes on: before the translations' and the variants'
    // stores are opened, so it writes none of them either.)
    if store.read_only() && std::env::var("DS_NATIVE_STORE_READONLY").ok().as_deref() != Some("1") {
        Progress::end();
        crate::info!("native prepare: stopped: a game session writes the pipeline store, the next preparation goes on from here");
        return STOPPED;
    }
    if let Some(l) = ::native::gpu::CRASH_SAID.get() {
        crate::info!("native prepare: the driver compiler's crashes: {l}");
    }
    if let Some(l) = ::native::exec::trcache::open(cache.join("native-translations")) {
        crate::info!("native prepare: translations {l}");
    }
    // (The variants kept by play, beside the store, where the game keeps and reads them: the
    // preparation builds them (`prepare_kept`), so a checkout's own list (the line's runs')
    // would make every cache it prepares a played one, a new player's check among them, 2026-12-15.)
    super::prep::open(super::native_cache());
    let seed = (!store.read_only()).then(|| prep::seed_dir(&cache)).flatten();
    let f = ::native::exec::factory_of(&g);
    let part = g.partitioned;
    // (How the translations are kept, in the key: a new form prepares again, which reads every
    // translation through it, so a cache of the old form is moved into the new before play.)
    let base = base_key(&g, exact);
    crate::info!("native prepare: on {threads} workers (driver {}, translator {}); exact write-back marks {}; graphics pipelines by stage: {} ({})", g.driver_id, rdna::SOURCE_HASH, if exact { "on" } else { "off" }, if g.gfx_libs.is_some() { "on" } else { "off" }, g.gpl_said);
    // (Play runs in alone mode, its modules marked: prepared without it, the translations and
    // pipelines made are ones play never asks for, run -082109, NATIVE-FINDINGS.md 2026-12-06.)
    if !exact {
        crate::warn!("native prepare: exact write-back marks off (not in alone mode): play in alone mode will not use these modules; run the preparation with play's variables (std-alone.txt's and DS_NATIVE_ALONE=1)");
    }
    // (The parts weighted by their times in the cold preparation of 2026-12-10 night, compute
    // 1,200 s and graphics 355 s, NATIVE-FINDINGS.md: in thousandths of the whole.)
    // (The kept variants' part: ~9,000 variants of a player's play at ~0.9 s each compiled,
    // about a tenth of a cold preparation.)
    let (w_cs, w_gfx, w_kept) = match (do_cs, do_gfx, do_kept) {
        (true, true, true) => (700, 200, 100),
        (true, true, false) => (770, 230, 0),
        _ => (1000, 1000, 1000),
    };
    if do_cs {
        PROGRESS.cur_w.store(w_cs, Ordering::Relaxed);
        let forms = prepare_compute(&f, &store, base, part, threads, library(&bundles), seed.as_deref());
        if !stopped() {
            check(&forms);
            PROGRESS.part_done();
        }
    }
    if do_gfx && !stopped() {
        PROGRESS.cur_w.store(w_gfx, Ordering::Relaxed);
        prepare_gfx(&f, &store, base, part, threads, &bundles, seed.as_deref());
        if !stopped() {
            PROGRESS.part_done();
        }
    }
    if do_kept && !stopped() {
        PROGRESS.cur_w.store(w_kept, Ordering::Relaxed);
        prepare_kept(&f, &store, part, threads);
        if !stopped() {
            PROGRESS.part_done();
        }
    }
    store.flush();
    let (hits, misses, unkept, hit_ms, miss_ms, moved) = ::native::exec::trcache::stats();
    crate::info!("native prepare: translations: {hits} read ({hit_ms:.0} ms), {misses} made ({miss_ms:.0} ms), {unkept} not kept, {moved} files of the first form moved into the packs");
    crate::info!("native prepare: {}", store.status());
    crate::info!("native prepare: {}", super::shadow::make_stats_line());
    for n in store.take_notes() {
        crate::info!("native prepare: {n}");
    }
    if stopped() {
        Progress::end();
        crate::info!("native prepare: stopped after {:.1} s (the launcher's stop file, or a game started): what is made is kept, the next preparation goes on from there", t0.elapsed().as_secs_f64());
        return STOPPED;
    }
    Progress::end();
    // (The launcher's marker: prepared for this translator, driver and set of switches, `key`.)
    if parts.is_empty() {
        let key = prepared_key(base);
        let dev = (g.name.clone(), driver_number(&g.driver_id));
        write_marker(&dev, &key, bundles.len(), bad.len(), t0.elapsed().as_secs_f64());
    }
    crate::info!("native prepare: done in {:.1} s", t0.elapsed().as_secs_f64());
    0
}

/// After a finished preparation, its device and store let go of: the store compacted when it
/// wants it (`store::compact_now`). A preparation after a driver update writes every record
/// over again (the driver refuses the old ones), so the next opener compacts ~2 GiB: here, while
/// the launcher shows the preparation, not at the game's start (the review of 2026-12-13).
pub fn compact_store() {
    if !::native::store::wanted() || std::env::var("DS_NATIVE_STORE_READONLY").ok().as_deref() == Some("1") {
        return;
    }
    // (A stop asked meanwhile, a game starting: nothing watches the stop file now, so the
    // compaction is left to that game's store, as before, the review of 2026-12-13. A game
    // started during the compaction waits for it, `store::wait_for_writer_until`.)
    if stopped() || PROGRESS_FILE.get().and_then(|f| f.as_ref()).is_some_and(|f| f.with_extension("stop").exists()) {
        crate::info!("native prepare: the store's compaction left to the game starting (a stop was asked)");
        return;
    }
    let t = Instant::now();
    for n in ::native::store::compact_now(super::native_cache().join("native-store"), ::native::store::budget()) {
        crate::info!("native prepare: {n}");
    }
    crate::info!("native prepare: the store checked for compaction in {:.1} s", t.elapsed().as_secs_f64());
}

/// The exit status of a preparation stopped by the launcher's stop file (the compute step's, which
/// the launcher reads as stopped).
const STOPPED: i32 = 4;

/// What the preparation's records are keyed by apart from each program (the translator, the
/// translations' form, the driver, the run's switches, the device's modes): the launcher's
/// "translation" (`prepared.txt`, the game's check), so a change of any asks for another
/// preparation.
fn prepared_key(base: ::native::store::Key) -> String {
    format!("native-{:016x}", base.get())
}

/// The driver's version as Vulkan gives it, decimal (as the launcher's records name it), from the
/// native device's driver id (`<version in hex>-<pipeline cache UUID>`).
fn driver_number(driver_id: &str) -> String {
    driver_id.split('-').next().and_then(|h| u32::from_str_radix(h, 16).ok()).map_or_else(|| driver_id.to_string(), |v| v.to_string())
}

/// The base key as `run` makes it, for the launcher's check (`key_line`).
fn base_key(g: &::native::gpu::Gpu, exact: bool) -> ::native::store::Key {
    let mut base = ::native::store::Key::new(b"libprep1");
    base.bytes(rdna::SOURCE_HASH.as_bytes());
    base.bytes(::native::exec::trcache::FORM.as_bytes());
    base.bytes(g.driver_id.as_bytes());
    base.bytes(switches().as_bytes());
    base.u64(g.partitioned as u64);
    base.u64(g.max_reconv as u64);
    base.u64(exact as u64);
    base
}

/// The launcher's check for the native renderer (`--translation-fingerprint`): the device, its
/// driver and the preparation's key, as `prepared.txt` names them.
pub fn check_lines() -> Result<[String; 3], String> {
    ::native::store::set_device_for_store();
    let g = ::native::gpu::Gpu::new()?;
    let key = prepared_key(base_key(&g, super::exec::exact_for_preparation()));
    Ok([format!("device = {}", g.name), format!("driver = {}", driver_number(&g.driver_id)), format!("translation = {key}")])
}

/// `prepared.txt` in the shaders folder, as the compute step writes it (`compbench::write_marker`):
/// the launcher's "prepared".
fn write_marker(dev: &(String, String), key: &str, bundles: usize, bad: usize, seconds: f64) {
    let dir = match std::env::var_os("DS_NATIVE_CACHE_DIR").filter(|d| !d.is_empty()) {
        Some(_) => super::native_cache(),
        None => crate::paths().shaders(),
    };
    let m = dir.join("prepared.txt");
    let t = format!(
        "# The game's shaders prepared ahead for the native renderer (dsport --native-prepare); written when they were done\ndate = {}\nprograms = {bundles} files\nfailed = {bad}\nseconds = {seconds:.0}\ndevice = {}\ndriver = {}\ntranslation = {key}\n",
        crate::utc_stamp(),
        dev.0,
        dev.1
    );
    let tmp = m.with_extension("txt.new");
    let whole = std::fs::File::create(&tmp).and_then(|mut f| {
        use std::io::Write;
        f.write_all(t.as_bytes())?;
        f.sync_all()
    });
    match whole.and_then(|_| std::fs::rename(&tmp, &m)) {
        Ok(()) => crate::info!("native prepare: marked prepared in {}", m.display()),
        Err(e) => crate::warn!("native prepare: {} not written ({e})", m.display()),
    }
}

/// The preparation's progress for the launcher (`--progress <file>`): the parts done and the
/// running part's jobs, each part by its weight (`cur_w`, thousandths of the whole) and each job
/// by its expected compile time (`job_weight`), written as the compute step writes its own
/// (`<done> <of>` twice, in thousandths); its stop file (`<file>.stop`) read beside it. (Counted
/// by jobs alike, the biggest programs first, a quarter of the compute part's time showed as
/// ~1% of it, and the launcher's estimate from the progress ran long.)
struct Progress {
    done_w: AtomicU64,
    cur_w: AtomicU64,
    jobs: AtomicU64,
    jobs_done: AtomicU64,
    stop: AtomicBool,
}

static PROGRESS: Progress = Progress { done_w: AtomicU64::new(0), cur_w: AtomicU64::new(1000), jobs: AtomicU64::new(0), jobs_done: AtomicU64::new(0), stop: AtomicBool::new(false) };

/// A job's weight in its part's progress: its code's words to the power 1.5 (the driver's
/// compile grew about so with the size: 0.44 s for 875 instructions, 19 s for 8,762, made alone
/// in the runtime's forms, 2026-12-10 night).
fn job_weight(words: usize) -> u64 {
    ((words.max(1) as f64).powf(1.5) / 16.0).max(1.0) as u64
}
static PROGRESS_FILE: std::sync::OnceLock<Option<std::path::PathBuf>> = std::sync::OnceLock::new();
static PROGRESS_RUN: AtomicBool = AtomicBool::new(false);
/// When the stop file was seen, and how long the jobs at work then have.
static STOP_AT: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
const STOP_GRACE_S: u64 = 10;

impl Progress {
    /// Starts its writer (a thread: the file once a second, the stop file read).
    fn begin(file: Option<&std::path::Path>) {
        let _ = PROGRESS_FILE.set(file.map(|p| p.to_path_buf()));
        PROGRESS_RUN.store(true, Ordering::Relaxed);
        let _ = std::thread::Builder::new().name("prepare-progress".into()).spawn(|| {
            while PROGRESS_RUN.load(Ordering::Relaxed) {
                Progress::write();
                std::thread::sleep(Duration::from_secs(1));
            }
        });
    }

    fn end() {
        PROGRESS_RUN.store(false, Ordering::Relaxed);
        Progress::write();
    }

    /// A part's jobs begun: their weights' sum `w` (`job_weight`).
    fn part(w: u64) {
        PROGRESS.jobs_done.store(0, Ordering::Relaxed);
        PROGRESS.jobs.store(w, Ordering::Relaxed);
    }

    fn part_done(&self) {
        self.done_w.fetch_add(self.cur_w.load(Ordering::Relaxed), Ordering::Relaxed);
        self.jobs.store(0, Ordering::Relaxed);
        self.jobs_done.store(0, Ordering::Relaxed);
    }

    fn write() {
        let Some(Some(f)) = PROGRESS_FILE.get() else { return };
        if f.with_extension("stop").exists() && !PROGRESS.stop.swap(true, Ordering::Relaxed) {
            crate::info!("native prepare: the launcher's stop file: no job begins, the jobs at work have {STOP_GRACE_S} s to end");
            let _ = STOP_AT.set(Instant::now());
        }
        // (Jobs still at work past the grace: the process ends with them. The driver compiled the
        // biggest programs for ~100 s each, and a stop waited 204 s for its last jobs, run
        // -205550: the player's game waited as long. Their records were never written, and what
        // the store holds is whole (its index drops a torn tail), so the next preparation makes
        // them again.)
        if PROGRESS_RUN.load(Ordering::Relaxed) && STOP_AT.get().is_some_and(|t| t.elapsed() >= Duration::from_secs(STOP_GRACE_S)) {
            crate::info!("native prepare: stopped: the jobs at work did not end within {STOP_GRACE_S} s, the process ends with them (made again next time)");
            // (A stop is no crash: faults the driver took in this process are not its compiler's
            // crashes, `store::clear_crash_suspects`.)
            ::native::store::clear_crash_suspects();
            crate::log::flush();
            // (A profile-instrumented build's counters first: the PGO training's preparation is
            // stopped this way and wrote none, 2026-12-12.)
            crate::pgo_write();
            // (Ended at once, not through `exit`: its teardown runs the libraries' own with the
            // driver's compiling threads cut off where they stood, which can hang.)
            // SAFETY: ends this process; the pseudo handle needs no close.
            unsafe { windows_sys::Win32::System::Threading::TerminateProcess(windows_sys::Win32::System::Threading::GetCurrentProcess(), STOPPED as u32) };
        }
        let (done, cur) = (PROGRESS.done_w.load(Ordering::Relaxed), PROGRESS.cur_w.load(Ordering::Relaxed));
        let (jobs, jdone) = (PROGRESS.jobs.load(Ordering::Relaxed), PROGRESS.jobs_done.load(Ordering::Relaxed));
        let frac = (done as f64 + if jobs > 0 { cur as f64 * jdone.min(jobs) as f64 / jobs as f64 } else { 0.0 }) / 1000.0;
        let k = ((frac * 1000.0) as u64).min(1000);
        let tmp = f.with_extension("tmp");
        if std::fs::write(&tmp, format!("{k} 1000\n{k} 1000\n")).is_ok() {
            let _ = std::fs::rename(&tmp, f);
        }
    }
}

/// Whether the launcher asked the preparation to stop.
fn stopped() -> bool {
    PROGRESS.stop.load(Ordering::Relaxed)
}

/// Runs `job` for each of `n` jobs (the biggest first) on `threads` workers, taken by memory
/// (`Gate`; `size`: a job's program words), the progress every 10 s through `line`.
fn on_workers(n: usize, threads: usize, size: &(dyn Fn(usize) -> usize + Sync), line: &(dyn Fn(usize, f64) -> String + Sync), job: &(dyn Fn(usize) + Sync)) {
    Progress::part((0..n).map(|i| job_weight(size(i))).sum());
    let gate = Gate::new(n);
    let done = AtomicBool::new(false);
    let t1 = Instant::now();
    std::thread::scope(|s| {
        s.spawn(|| {
            let mut last = Instant::now();
            while !done.load(Ordering::Relaxed) {
                std::thread::sleep(Duration::from_millis(200));
                if last.elapsed() >= Duration::from_secs(10) {
                    last = Instant::now();
                    crate::info!("native prepare: {}{}", line(gate.begun(), t1.elapsed().as_secs_f64()), gate.held_line());
                }
            }
        });
        let workers: Vec<_> = (0..threads)
            .map(|_| {
                s.spawn(|| {
                    // (A stop: the jobs begun end, no new one begins; `Progress::write` ends the
                    // process if they take long.)
                    while let Some((i, mib)) = gate.take(size) {
                        job(i);
                        gate.end(mib);
                        PROGRESS.jobs_done.fetch_add(job_weight(size(i)), Ordering::Relaxed);
                    }
                })
            })
            .collect();
        for w in workers {
            let _ = w.join();
        }
        done.store(true, Ordering::Relaxed);
    });
    crate::info!("native prepare: the workers' memory: {}", gate.summary());
}

/// The memory a job is reckoned to hold at its peak, from its program's words: the driver's
/// compile of each of the biggest compute programs (~16,000 words) held ~0.65 GiB on
/// 2026-12-10's cold run (22 at once committed 15.7 GiB, peaked at 14.7 GiB resident, run
/// -205550), our own side a few MiB of it.
fn job_mib(words: usize) -> u64 {
    ((words as u64 * 40) >> 10).clamp(48, 1024)
}

/// The memory left to the rest of the PC while the workers take jobs.
const KEEP_FREE_MIB: u64 = 2048;

/// The workers' jobs, the biggest first, taken by memory (2026-12-10: 22 workers on the biggest
/// programs at once held more than a 16 GB PC with a browser open has free): a job begins only
/// while the memory free, less what the jobs at work are still reckoned to take (`job_mib` less
/// what they hold now), leaves `KEEP_FREE_MIB`; else the smallest job left is tried; else the
/// worker waits for a job to end. With no job at work one always begins.
struct Gate {
    /// The next biggest job and the end of the smallest left.
    ends: Mutex<(usize, usize)>,
    /// The reckoned memory of the jobs at work and how many.
    held: Mutex<(u64, usize)>,
    /// The process's committed memory when the jobs began (MiB).
    base: u64,
    waits: AtomicU64,
    small_first: AtomicU64,
    peak: AtomicU64,
    n: usize,
}

impl Gate {
    fn new(n: usize) -> Gate {
        Gate { ends: Mutex::new((0, n)), held: Mutex::new((0, 0)), base: private_mib(), waits: AtomicU64::new(0), small_first: AtomicU64::new(0), peak: AtomicU64::new(0), n }
    }

    fn begun(&self) -> usize {
        let e = *self.ends.lock().unwrap_or_else(|e| e.into_inner());
        e.0 + (self.n - e.1)
    }

    /// The next job and its reckoned memory (None: none left, or a stop).
    fn take(&self, size: &(dyn Fn(usize) -> usize + Sync)) -> Option<(usize, u64)> {
        let mut waited = false;
        loop {
            if stopped() {
                return None;
            }
            {
                let mut e = self.ends.lock().unwrap_or_else(|e| e.into_inner());
                if e.0 >= e.1 {
                    return None;
                }
                let mut h = self.held.lock().unwrap_or_else(|e| e.into_inner());
                // (What the jobs at work are still to take: their reckoning less what they hold,
                // by the committed memory: Windows trims the working set of a process under
                // pressure, 2026-12-10's cold run 3.7 GiB resident of 9.9 committed.)
                let held = private_mib();
                self.peak.fetch_max(held, Ordering::Relaxed);
                let growth = h.0.saturating_sub(held.saturating_sub(self.base));
                let room = avail_mib().saturating_sub(KEEP_FREE_MIB).saturating_sub(growth);
                let (big, small) = (job_mib(size(e.0)), job_mib(size(e.1 - 1)));
                let pick = if h.1 == 0 || big <= room {
                    let i = e.0;
                    e.0 += 1;
                    Some((i, big))
                } else if small <= room {
                    e.1 -= 1;
                    self.small_first.fetch_add(1, Ordering::Relaxed);
                    Some((e.1, small))
                } else {
                    None
                };
                if let Some((i, mib)) = pick {
                    h.0 += mib;
                    h.1 += 1;
                    return Some((i, mib));
                }
            }
            if !waited {
                waited = true;
                self.waits.fetch_add(1, Ordering::Relaxed);
            }
            std::thread::sleep(Duration::from_millis(100));
        }
    }

    fn end(&self, mib: u64) {
        let mut h = self.held.lock().unwrap_or_else(|e| e.into_inner());
        h.0 = h.0.saturating_sub(mib);
        h.1 = h.1.saturating_sub(1);
    }

    /// The jobs at work and their reckoning, for the 10-second lines.
    fn held_line(&self) -> String {
        let h = *self.held.lock().unwrap_or_else(|e| e.into_inner());
        format!("; {} at work, reckoned {} MiB, {} MiB free", h.1, h.0, avail_mib())
    }

    fn summary(&self) -> String {
        format!(
            "committed {} MiB when the jobs began, at most {} MiB while they ran (the working set's peak {} MiB); a worker waited for memory {} times, a small job taken first {} times",
            self.base,
            self.peak.load(Ordering::Relaxed).max(private_mib()),
            peak_ws_mib(),
            self.waits.load(Ordering::Relaxed),
            self.small_first.load(Ordering::Relaxed)
        )
    }
}

/// The physical memory free now (MiB).
fn avail_mib() -> u64 {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: `m` is a MEMORYSTATUSEX with its length set, as the call asks.
    if unsafe { GlobalMemoryStatusEx(&mut m) } == 0 { u64::MAX >> 1 } else { m.ullAvailPhys >> 20 }
}

/// This process's memory counters.
fn mem_counters() -> windows_sys::Win32::System::ProcessStatus::PROCESS_MEMORY_COUNTERS_EX {
    use windows_sys::Win32::System::ProcessStatus::{GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS, PROCESS_MEMORY_COUNTERS_EX};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut c: PROCESS_MEMORY_COUNTERS_EX = unsafe { std::mem::zeroed() };
    c.cb = std::mem::size_of::<PROCESS_MEMORY_COUNTERS_EX>() as u32;
    // SAFETY: `c` is a PROCESS_MEMORY_COUNTERS_EX with its size set (the call takes it as the
    // shorter form it begins with); the pseudo handle needs no close.
    unsafe { GetProcessMemoryInfo(GetCurrentProcess(), &mut c as *mut PROCESS_MEMORY_COUNTERS_EX as *mut PROCESS_MEMORY_COUNTERS, c.cb) };
    c
}

/// This process's committed private memory now (MiB).
fn private_mib() -> u64 {
    mem_counters().PrivateUsage as u64 >> 20
}

/// This process's working set's peak so far (MiB).
fn peak_ws_mib() -> u64 {
    mem_counters().PeakWorkingSetSize as u64 >> 20
}

/// The compute part: each program's general form into the store; the forms made, for the check.
/// The executable's own compute programs made by the preparation, and those with a dynamic form.
static EXE_DYN: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

fn prepare_compute(f: &::native::exec::PipeFactory, store: &::native::store::Store, base: ::native::store::Key, part: bool, threads: usize, mut progs: Vec<LibCs>, seed: Option<&std::path::Path>) -> Vec<Form> {
    // (The longest first: the workers end together.)
    progs.sort_by_key(|p| std::cmp::Reverse(p.words.len()));
    crate::info!("native prepare: {} compute programs distinct by code and object", progs.len());
    let (skipped, built, failed, dynamic) = (AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0));
    let forms: Mutex<Vec<Form>> = Mutex::new(Vec::with_capacity(progs.len()));
    let index = Mutex::new(Vec::new());
    let fails: Mutex<Vec<String>> = Mutex::new(Vec::new());
    let slowest: Mutex<Vec<(Duration, u64)>> = Mutex::new(Vec::new());
    let t1 = Instant::now();
    let line = |begun: usize, secs: f64| {
        let (st, co, re, _) = store.counts();
        format!("{begun} of {} compute programs begun in {secs:.0} s: {} noted done before, {} built ({st} pipelines from the store, {co} compiled, {re} refused), {} failed", progs.len(), skipped.load(Ordering::Relaxed), built.load(Ordering::Relaxed), failed.load(Ordering::Relaxed))
    };
    // (The executable's own programs' shapes, against those its dispatches use: `DS_NATIVE_PREPARE_EXE_LOG=1`.)
    if std::env::var("DS_NATIVE_PREPARE_EXE_LOG").ok().as_deref() == Some("1") {
        for p in progs.iter().filter(|p| p.exe) {
            crate::info!("native prepare: the executable's compute program {:016x}: group {:?}, RSRC2 {:#x}, wave64 {}", ::native::shaderlib::hash_words(&p.words), p.local, p.rsrc2, p.wave64);
        }
    }
    on_workers(progs.len(), threads, &|i| progs[i].words.len(), &line, &|i| {
        let p = &progs[i];
        let note_seed = |id| {
            if let Some(dir) = seed.filter(|_| valid_local(p.local)) {
                if prep::seed_program(dir, id, 0, p.exe, p.user_sgprs, &p.words) {
                    let form = Seed::Compute { prog: id, wave64: p.wave64, local: p.local, rsrc2: p.rsrc2 };
                    index.lock().unwrap_or_else(|e| e.into_inner()).push((form, p.words.len() * 4));
                }
            }
        };
        let mut k = base;
        k.words(&p.words);
        k.u64(p.user_sgprs as u64);
        for x in p.local {
            k.u64(x as u64);
        }
        k.u64(p.rsrc2 as u64);
        k.u64(p.wave64 as u64);
        let mk = k.get();
        if let Some(id) = store.get('p', mk).and_then(|d| d.try_into().ok()).map(u64::from_le_bytes) {
            skipped.fetch_add(1, Ordering::Relaxed);
            forms.lock().unwrap_or_else(|e| e.into_inner()).push((id, p.wave64, p.local, p.rsrc2));
            note_seed(id);
            return;
        }
        let t = Instant::now();
        let made = make_prog(0, p.user_sgprs, &p.words, Some(p.exe)).and_then(|(prog, _)| {
            note_seed(prog.id);
            let spec = super::exec::cs_spec(&prog, p.wave64, p.local, p.rsrc2, &[], false, part);
            let b = ::native::exec::build_compute(f, prog.hash, &prog.insts, &prog.plan, &spec)?;
            b.destroy(f.device());
            // (And its dynamic form where it has images it never samples, `exec::general_of`.)
            if p.exe {
                EXE_DYN[0].fetch_add(1, Ordering::Relaxed);
                EXE_DYN[1].fetch_add((prog.dyn_images != 0) as u64, Ordering::Relaxed);
            }
            if prog.dyn_images != 0 {
                let spec = super::exec::cs_spec(&prog, p.wave64, p.local, p.rsrc2, &DYN, false, part);
                let b = ::native::exec::build_compute(f, prog.hash, &prog.insts, &prog.plan, &spec)?;
                b.destroy(f.device());
                dynamic.fetch_add(1, Ordering::Relaxed);
            }
            Ok(prog)
        });
        match made {
            Ok(prog) => {
                built.fetch_add(1, Ordering::Relaxed);
                store.put('p', mk, &prog.id.to_le_bytes());
                forms.lock().unwrap_or_else(|e| e.into_inner()).push((prog.id, p.wave64, p.local, p.rsrc2));
                let mut sl = slowest.lock().unwrap_or_else(|e| e.into_inner());
                sl.push((t.elapsed(), prog.hash));
                if sl.len() > 64 {
                    sl.sort_by_key(|x| std::cmp::Reverse(x.0));
                    sl.truncate(16);
                }
            }
            Err(e) => {
                failed.fetch_add(1, Ordering::Relaxed);
                let mut fl = fails.lock().unwrap_or_else(|e| e.into_inner());
                if fl.len() < 16 {
                    fl.push(format!("{:016x}: {e}", ::native::shaderlib::hash_words(&p.words)));
                }
            }
        }
    });
    if let Some(dir) = seed {
        prep::save_seeds(dir, true, index.into_inner().unwrap_or_else(|e| e.into_inner()), stopped());
    }
    store.flush();
    let (st, co, re, _) = store.counts();
    crate::info!("native prepare: the executable's own compute programs made: {}, {} of them with a dynamic form", EXE_DYN[0].load(Ordering::Relaxed), EXE_DYN[1].load(Ordering::Relaxed));
    crate::info!("native prepare: {} compute programs done in {:.1} s on {threads} workers: {} noted done before, {} built ({} with their dynamic forms; {st} pipelines from the store, {co} compiled, {re} refused by the driver and compiled, all kinds so far), {} failed", progs.len(), t1.elapsed().as_secs_f64(), skipped.load(Ordering::Relaxed), built.load(Ordering::Relaxed), dynamic.load(Ordering::Relaxed), failed.load(Ordering::Relaxed));
    for e in fails.lock().unwrap_or_else(|e| e.into_inner()).iter() {
        crate::warn!("native prepare: failed: {e}");
    }
    let mut sl = slowest.lock().unwrap_or_else(|e| e.into_inner()).clone();
    sl.sort_by_key(|x| std::cmp::Reverse(x.0));
    if !sl.is_empty() {
        crate::info!("native prepare: the slowest: {}", sl.iter().take(8).map(|(t, h)| format!("{h:016x} {:.0} ms", t.as_secs_f64() * 1e3)).collect::<Vec<_>>().join(", "));
    }
    forms.into_inner().unwrap_or_else(|e| e.into_inner())
}

pub(super) fn valid_local(local: [u32; 3]) -> bool {
    !local.contains(&0) && super::exec::group_ok(local)
}

/// A graphics stage of the library: its kind (1 pixel, 2 vertex), code and user SGPRs, and for a
/// pixel stage the states its draws can give it (`ps_forms`).
struct LibGfx {
    kind: u8,
    words: Vec<u32>,
    user_sgprs: u16,
    forms: Vec<super::draws::PsState>,
    /// Its semantic words (a pixel stage's inputs, a vertex stage's outputs), for the check.
    sem: Vec<u32>,
    /// Whether it is the executable's own: its vertex stages are prepared with depth clamping off
    /// too (`jobs_of`).
    exe: bool,
    saved_code: std::sync::OnceLock<bool>,
    decoded_id: std::sync::OnceLock<Option<u64>>,
}

/// How many libraries the preparation makes of a stage: a pixel stage's states, a vertex stage's
/// `VS_FORMS` with depth clamping, and for the executable's own also without (its full-screen
/// passes draw without: all six kept vertex variants without depth clamping, 2026-12-06 night).
fn jobs_of(s: &LibGfx) -> usize {
    match s.kind {
        2 => VS_FORMS.len() * if s.exe { 2 } else { 1 },
        _ => s.forms.len(),
    }
}

/// A vertex job's form and whether with depth clamping (`jobs_of`).
fn vs_job(k: usize) -> ((Option<u16>, bool), bool) {
    (VS_FORMS[k % VS_FORMS.len()], k < VS_FORMS.len())
}

/// The key `ids` notes a vertex stage prepared without depth clamping under, beside its own (2).
const VS_UNCLAMPED: u8 = 3;

/// The vertex stages' forms prepared: the base instance's user-data slot (none, and the third
/// word: every kept draw's, 2026-12-05), and a rect list's (its geometry stage; 284 of the 5,908
/// kept vertex variants, all without a base instance, 2026-12-05 night).
const VS_FORMS: [(Option<u16>, bool); 3] = [(None, false), (Some(2), false), (None, true)];

/// Each semantic's parameter in the library's vertex stages (`semantic`'s hardware mapping, as the
/// port's linking gives a pixel stage's inputs, `hle::libs::agc::interpolant_mapping`): the most
/// common where they differ, and how many semantics had more than one.
fn semantic_params(bundles: &[::native::shaderlib::Bundle]) -> (HashMap<u8, u8>, usize) {
    let mut c: HashMap<u8, HashMap<u8, u64>> = HashMap::new();
    for b in bundles {
        for p in &b.programs {
            let Some(o) = ::native::shaderlib::Object::parse(&p.object) else { continue };
            if o.kind() != ::native::shaderlib::Kind::Ngg {
                continue;
            }
            for w in o.output_semantic_words() {
                *c.entry((w & 0xFF) as u8).or_default().entry(((w >> 8) & 0x1F) as u8).or_default() += 1;
            }
        }
    }
    let mixed = c.values().filter(|m| m.len() > 1).count();
    (c.into_iter().map(|(s, m)| (s, m.into_iter().max_by_key(|&(_, n)| n).map_or(0, |(p, _)| p))).collect(), mixed)
}

/// A pixel stage's states as its draws give them (`draws::plan`'s, from the registers the title
/// sets from its object and the port's linking): its inputs at their semantics' parameters, its
/// input enables, its outputs' formats, its early tests and wave size; what the object does not
/// decide both ways: the early tests' freedom (the draw's depth and stencil writes) where it exports
/// no depth, and the integer targets behind 32-bit exports. A G-buffer stage's (single 32-bit
/// exports to its first four targets) as the engine binds them: all four integer in its own pass,
/// and the first float after the executable's own vertex stages, which output no semantics, so its
/// inputs are the registers' defaults there (input n at parameter n, none flat). A stage of a bundle
/// without vertex stages (`defaults_too`) gets the defaults' inputs too. (The kept variants,
/// 2026-12-06 night: 3,005 of the G-buffer stages' all integer, the 267 after the executable's
/// vertex stages the first float, none all float.)
fn ps_forms(o: &::native::shaderlib::Object, params: &HashMap<u8, u8>, defaults_too: bool) -> Vec<super::draws::PsState> {
    let cx = |r: u32| o.cx(r).unwrap_or(0);
    let in_control = cx(0x1B6);
    let words = o.input_semantic_words();
    let n_in = (in_control & 0x3F).min(32);
    let linked: Vec<(u8, bool, Option<u8>)> = (0..n_in)
        .map(|n| match words.get(n as usize) {
            Some(&p) => {
                let flat = (p >> 22) & 1 != 0 || (p >> 24) & 1 != 0;
                match params.get(&((p & 0xFF) as u8)) {
                    Some(&param) => (param & 0x1F, flat, None),
                    None => (0, flat, Some(((p >> 28) & 3) as u8)),
                }
            }
            None => ((n & 0x1F) as u8, false, None),
        })
        .collect();
    let defaults: Vec<(u8, bool, Option<u8>)> = (0..n_in).map(|n| ((n & 0x1F) as u8, false, None)).collect();
    let (input_addr, col, dsc) = (cx(0x1B4), cx(0x1C5), cx(0x203));
    let early = dsc & (1 << 12) != 0;
    let wave64 = (in_control >> 15) & 1 == 0;
    let exports = dsc & (0x7 | 0x3 << 7) != 0;
    let fmt = |m: usize| ((col >> (4 * m)) & 0xF) as u8;
    let wide = |f: u8| matches!(f, 1 | 2 | 3 | 9);
    let any_wide = (0..8).any(|m| wide(fmt(m)));
    let gbuffer = (0..4).all(|m| fmt(m) == 1);
    // (inputs, which wide targets are integer: a bit a target)
    let mut forms: Vec<(&Vec<(u8, bool, Option<u8>)>, u8)> = Vec::new();
    if gbuffer {
        forms.push((&linked, 0xFF));
        forms.push((&defaults, 0xFE));
    } else {
        forms.push((&linked, 0));
        if any_wide {
            forms.push((&linked, 0xFF));
        }
        if defaults_too && defaults != linked {
            forms.push((&defaults, 0));
            if any_wide {
                forms.push((&defaults, 0xFF));
            }
        }
    }
    let mut out = Vec::new();
    for (inputs, ints) in forms {
        let mut mrt = [(0u8, 0u8); 8];
        for (m, slot) in mrt.iter_mut().enumerate() {
            let f = fmt(m);
            *slot = (f, if ints & (1 << m) != 0 && wide(f) { 2 } else { 0 });
        }
        for early_ok in if exports { &[false][..] } else { &[true, false][..] } {
            out.push(super::draws::PsState { inputs: inputs.clone(), input_addr, mrt, early, early_ok: *early_ok, wave64 });
        }
    }
    out
}

/// The library's graphics stages, distinct by code, user SGPRs and (pixel) their states.
fn gfx_library(bundles: &[::native::shaderlib::Bundle], params: &HashMap<u8, u8>) -> Vec<LibGfx> {
    use std::hash::{Hash, Hasher};
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for b in bundles {
        // (A bundle without vertex stages: its pixel stages follow the executable's own, full-screen
        // passes, their inputs at the registers' defaults, `ps_forms`.)
        let alone = !b.programs.iter().any(|p| ::native::shaderlib::Object::parse(&p.object).is_some_and(|o| o.kind() == ::native::shaderlib::Kind::Ngg));
        let exe = b.origin == ::native::shaderlib::Origin::Executable;
        for p in &b.programs {
            let Some(o) = ::native::shaderlib::Object::parse(&p.object) else { continue };
            let kind = match o.kind() {
                ::native::shaderlib::Kind::Pixel => 1u8,
                ::native::shaderlib::Kind::Ngg => 2,
                _ => continue,
            };
            let start = o.program_offset().unwrap_or(0) as usize / 4;
            let Some(words) = p.code.get(start..).filter(|w| !w.is_empty()) else { continue };
            let forms = if kind == 1 { ps_forms(&o, params, alone) } else { Vec::new() };
            let mut h = std::collections::hash_map::DefaultHasher::new();
            forms.hash(&mut h);
            if seen.insert((kind, ::native::shaderlib::hash_words(words), o.user_sgprs(), h.finish(), exe)) {
                let sem = if kind == 1 { o.input_semantic_words() } else { o.output_semantic_words() };
                out.push(LibGfx { kind, words: words.to_vec(), user_sgprs: o.user_sgprs(), forms, sem, exe, saved_code: std::sync::OnceLock::new(), decoded_id: std::sync::OnceLock::new() });
            }
        }
    }
    out
}

/// The graphics part (NATIVE-DESIGN.md 9 steps 4 and 5): each vertex stage's library in each of
/// `VS_FORMS` and each pixel stage's for each of its states, made into the store
/// (`GfxLibs::prepare_vertex`, `prepare_pixel`) as a draw's stages are specified
/// (`exec::vs_spec_of`, `ps_spec_of`: general classes, the vertex stage in waves of 64 with depth
/// clamping, as every kept draw but a few); then the check against the kept graphics variants
/// (`check_gfx`).
/// The pipeline variants play made and kept (`prep::variants`, built at every game's start on the
/// prebuild workers beside play's own work): built here too, as that start builds them
/// (`exec::build_prepared`), so their records are in the store before play, also after a driver
/// update made every record of the old driver useless. (An RTX 5080 player prepared after a driver
/// update and then met their 9,210 kept variants refused one by one in play: freezes up to 3.3 s,
/// the prebuild workers busy the whole session, 2026-12-14.)
fn prepare_kept(f: &::native::exec::PipeFactory, store: &::native::store::Store, part: bool, threads: usize) {
    let vars = super::prep::variants();
    crate::info!("native prepare: {} pipeline variants kept by play", vars.len());
    if vars.is_empty() {
        return;
    }
    let (built, missing, failed) = (AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0));
    let t1 = Instant::now();
    let line = |begun: usize, secs: f64| {
        let (st, co, re, _) = store.counts();
        format!("{begun} of {} kept variants begun in {secs:.0} s: {} built ({st} pipelines from the store, {co} compiled, {re} refused, all parts so far), {} whose programs were not kept (made in play), {} failed", vars.len(), built.load(Ordering::Relaxed), missing.load(Ordering::Relaxed), failed.load(Ordering::Relaxed))
    };
    on_workers(vars.len(), threads, &|_| 1000, &line, &|i| {
        use super::exec::PreOut;
        let fail = |e: String| {
            if failed.fetch_add(1, Ordering::Relaxed) < 8 {
                crate::warn!("native prepare: a kept variant failed: {e}");
            }
        };
        match super::exec::build_prepared(f, &vars[i], part) {
            Some(PreOut::Cs(Ok(b))) => {
                b.destroy(f.device());
                built.fetch_add(1, Ordering::Relaxed);
            }
            Some(PreOut::Gfx(Ok(b))) => {
                b.destroy(f.device());
                built.fetch_add(1, Ordering::Relaxed);
            }
            None => {
                missing.fetch_add(1, Ordering::Relaxed);
            }
            Some(PreOut::Cs(Err(e))) | Some(PreOut::Gfx(Err(e))) => fail(e),
        }
    });
    crate::info!("native prepare: {}", line(vars.len(), t1.elapsed().as_secs_f64()));
}

fn prepare_gfx(f: &::native::exec::PipeFactory, store: &::native::store::Store, base: ::native::store::Key, part: bool, threads: usize, bundles: &[::native::shaderlib::Bundle], seed: Option<&std::path::Path>) {
    use std::hash::Hash;
    let libs = f.gfx_libs();
    if libs.is_none() {
        crate::info!("native prepare: graphics uses whole pipelines on this device; indexing object stages");
        if seed.is_none() {
            return;
        }
    }
    let t1 = Instant::now();
    let (params, mixed) = semantic_params(bundles);
    let stages = gfx_library(bundles, &params);
    let mut jobs: Vec<(usize, usize)> = Vec::new();
    for (i, s) in stages.iter().enumerate() {
        jobs.extend((0..jobs_of(s)).map(|k| (i, k)));
    }
    jobs.sort_by_key(|&(i, _)| std::cmp::Reverse(stages[i].words.len()));
    let nv = stages.iter().filter(|s| s.kind == 2).count();
    crate::info!("native prepare: graphics: {nv} vertex and {} pixel stages distinct by code, object and state, {} libraries to make; {} semantics at their parameters ({mixed} at more than one)", stages.len() - nv, jobs.len(), params.len());
    let (skipped, built, failed, dynamic) = (AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0));
    let made_ns = [AtomicU64::new(0), AtomicU64::new(0)];
    let fails: Mutex<Vec<String>> = Mutex::new(Vec::new());
    // (kind, program identity) -> the pixel states prepared for it (none for a vertex stage)
    let ids: Mutex<HashMap<(u8, u64), HashSet<super::draws::PsState>>> = Mutex::new(HashMap::new());
    let index = Mutex::new(Vec::new());
    let line = |begun: usize, secs: f64| {
        let (st, co, re, _) = store.counts();
        format!("{begun} of {} graphics libraries begun in {secs:.0} s: {} noted done before, {} built, {} failed (all kinds so far: {st} from the store, {co} compiled, {re} refused)", jobs.len(), skipped.load(Ordering::Relaxed), built.load(Ordering::Relaxed), failed.load(Ordering::Relaxed))
    };
    on_workers(jobs.len(), threads, &|j| stages[jobs[j].0].words.len(), &line, &|j| {
        let (i, k) = jobs[j];
        let s = &stages[i];
        let mut mk = base;
        mk.bytes(b"gfx1");
        mk.u64(s.kind as u64);
        mk.words(&s.words);
        mk.u64(s.user_sgprs as u64);
        if s.kind == 2 {
            let (vf, clamp) = vs_job(k);
            vf.hash(&mut mk);
            if !clamp {
                mk.bytes(b"unclamped");
            }
            // (A rect list's geometry stage outputs `RECT_PAD`'s locations too since 2026-12-10:
            // its libraries made again once.)
            if vf.1 {
                mk.bytes(b"rect pad");
                mk.u64(::native::exec::RECT_PAD as u64);
            }
        } else {
            s.forms[k].hash(&mut mk);
        }
        let mk = mk.get();
        let note_seed = |id: u64| {
            if let Some(dir) = seed {
                if *s.saved_code.get_or_init(|| prep::seed_program(dir, id, s.kind, s.exe, s.user_sgprs, &s.words)) {
                    let form = if s.kind == 2 {
                        let ((base_instance, rect), clamp) = vs_job(k);
                        Seed::Vertex { prog: id, base_instance, rect, clamp }
                    } else {
                        Seed::Pixel { prog: id, state: s.forms[k].clone() }
                    };
                    index.lock().unwrap_or_else(|e| e.into_inner()).push((form, s.words.len() * 4));
                }
            }
        };
        let note_built = |id| {
            let mut m = ids.lock().unwrap_or_else(|e| e.into_inner());
            if s.kind == 2 && !vs_job(k).1 {
                m.entry((VS_UNCLAMPED, id)).or_default();
            }
            let e = m.entry((s.kind, id)).or_default();
            if s.kind == 1 {
                e.insert(s.forms[k].clone());
            }
        };
        let Some(libs) = libs else {
            if let Some(id) = *s.decoded_id.get_or_init(|| ident(s.kind, s.user_sgprs, &s.words)) {
                note_seed(id);
            }
            return;
        };
        if let Some(id) = store.get('p', mk).and_then(|d| d.try_into().ok()).map(u64::from_le_bytes) {
            skipped.fetch_add(1, Ordering::Relaxed);
            note_built(id);
            note_seed(id);
            return;
        }
        let t = Instant::now();
        let made = make_prog(s.kind, s.user_sgprs, &s.words, Some(s.exe)).and_then(|(prog, _)| {
            note_seed(prog.id);
            // (The general form's, and the dynamic form's where it has images it never samples,
            // `exec::general_of`.)
            let forms: &[&[(usize, rdna::translate::NumClass)]] = if prog.dyn_images != 0 { &[&[], &DYN] } else { &[&[]] };
            for &classes in forms {
                let spec = if s.kind == 2 { super::exec::vs_spec_of(&prog, classes, true, vs_job(k).0 .0, part) } else { super::exec::ps_spec_of(&prog, classes, &s.forms[k], part) };
                let mut o = ::native::exec::trcache::translate(prog.hash, &prog.insts, &prog.plan, &spec)?;
                // (A stage whose marked module is past the limit made unmarked, as `build_gfx`
                // makes a pair's.)
                if o.bindings.iter().any(|b| matches!(b.kind, rdna::translate::BindingKind::Marks)) && ::native::exec::spv_blocks(&o.spirv) > ::native::exec::MARKED_BLOCKS_MAX {
                    o = ::native::exec::trcache::translate(prog.hash, &prog.insts, &prog.plan, &::native::exec::unmarked(&spec))?;
                }
                if s.kind == 2 {
                    let ((_, rect), clamp) = vs_job(k);
                    libs.prepare_vertex(f, &o, rect, clamp)?;
                } else {
                    libs.prepare_pixel(f, &o)?;
                }
            }
            if forms.len() > 1 {
                dynamic.fetch_add(1, Ordering::Relaxed);
            }
            Ok(prog.id)
        });
        match made {
            Ok(id) => {
                built.fetch_add(1, Ordering::Relaxed);
                made_ns[(s.kind == 1) as usize].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
                store.put('p', mk, &id.to_le_bytes());
                note_built(id);
            }
            Err(e) => {
                failed.fetch_add(1, Ordering::Relaxed);
                let mut fl = fails.lock().unwrap_or_else(|e| e.into_inner());
                if fl.len() < 16 {
                    fl.push(format!("{} {:016x}: {e}", if s.kind == 2 { "vertex" } else { "pixel" }, ::native::shaderlib::hash_words(&s.words)));
                }
            }
        }
    });
    if let Some(dir) = seed {
        prep::save_seeds(dir, false, index.into_inner().unwrap_or_else(|e| e.into_inner()), stopped());
    }
    if libs.is_none() {
        return;
    }
    store.flush();
    crate::info!(
        "native prepare: graphics: {} libraries done in {:.1} s on {threads} workers: {} noted done before, {} built ({} with their dynamic forms; vertex stages {:.0} ms, pixel stages {:.0} ms summed), {} failed",
        jobs.len(),
        t1.elapsed().as_secs_f64(),
        skipped.load(Ordering::Relaxed),
        built.load(Ordering::Relaxed),
        dynamic.load(Ordering::Relaxed),
        made_ns[0].load(Ordering::Relaxed) as f64 / 1e6,
        made_ns[1].load(Ordering::Relaxed) as f64 / 1e6,
        failed.load(Ordering::Relaxed)
    );
    for e in fails.lock().unwrap_or_else(|e| e.into_inner()).iter() {
        crate::warn!("native prepare: failed: {e}");
    }
    check_gfx(&ids.into_inner().unwrap_or_else(|e| e.into_inner()), &HashMap::new());
}

/// Whether a kept program's images of an integer class in `classes` are all ones it reads and
/// writes with no sampler (loads, stores, atomics: no `image_sample` or `image_gather`), the images
/// a general form could type at run time; None when the program does not read back.
fn ints_unsampled(prog: u64, classes: &[(usize, rdna::translate::NumClass)]) -> Option<bool> {
    let p = super::prep::program(prog)?;
    let sampled = |r: usize| p.insts.iter().any(|i| p.plan.inst_res.get(&i.pc).is_some_and(|&(ri, _)| ri == r) && i.name().is_some_and(|n| n.starts_with("image_sample") || n.starts_with("image_gather")));
    Some(super::exec::general_classes(classes).iter().filter(|&&(_, c)| c != rdna::translate::NumClass::Float).all(|&(r, _)| !sampled(r)))
}

/// Why a kept program's integer classes in `classes` are not its dynamic form's (`general_of`):
/// each integer image's handle kind, and whether past the mask's 64 resources or sampled; None
/// when it does not read back. For the check's examples and its tally of the kinds.
fn dyn_why(prog: u64, classes: &[(usize, rdna::translate::NumClass)]) -> Option<Vec<String>> {
    use rdna::translate::native::HandleKind as H;
    let p = super::prep::program(prog)?;
    let sampled = |r: usize| p.insts.iter().any(|i| p.plan.inst_res.get(&i.pc).is_some_and(|&(ri, _)| ri == r) && i.name().is_some_and(|n| n.starts_with("image_sample") || n.starts_with("image_gather") || n == "image_get_lod"));
    Some(
        super::exec::general_classes(classes)
            .iter()
            .filter(|&&(r, c)| c != rdna::translate::NumClass::Float && (r >= 64 || p.dyn_images >> r & 1 == 0))
            .map(|&(r, _)| {
                let kind = p.layout.handles.iter().find(|h| h.resource == r).map_or("no handle", |h| match h.kind {
                    H::Sampled { depth: true, .. } => "a depth view",
                    H::Sampled { .. } => "sampled",
                    H::Sampled3dOr2d { cube: false, .. } => "3D or 2D",
                    H::Sampled3dOr2d { cube: true, .. } => "cube or 2D",
                    H::Storage { .. } => "storage",
                    H::StorageMips { .. } => "storage by level",
                    H::Table { .. } => "a table",
                    H::Sampler => "a sampler",
                });
                format!("{kind}{}{}", if r >= 64 { ", past 64" } else { "" }, if sampled(r) { ", sampled" } else { "" })
            })
            .collect(),
    )
}

/// A dynamic form's classes (`exec::general_of`): what the preparation makes it with.
const DYN: [(usize, rdna::translate::NumClass); 1] = [(super::exec::DYN_FORM, rdna::translate::NumClass::Uint)];

/// Whether a kept program's dynamic form, made for every program with images it never samples,
/// serves its integer classes in `classes` (`exec::general_of`); None when it does not read back.
fn dyn_serves(prog: u64, classes: &[(usize, rdna::translate::NumClass)]) -> Option<bool> {
    let p = super::prep::program(prog)?;
    Some(super::exec::general_of(p, classes).iter().any(|&(r, _)| r == super::exec::DYN_FORM))
}

/// The check against the graphics variants earlier runs kept (`prep`): how many of their stages'
/// libraries the preparation made (the stage's program, its general classes, its state), and why
/// the others are not.
fn check_gfx(ids: &HashMap<(u8, u64), HashSet<super::draws::PsState>>, sems: &HashMap<(u8, u64), Vec<u32>>) {
    use super::prep::Variant;
    let ints = |c: &[(usize, rdna::translate::NumClass)]| super::exec::general_classes(c).iter().any(|&(_, k)| k != rdna::translate::NumClass::Float);
    let (mut vn, mut vc, mut pn, mut pc) = (0u64, 0u64, 0u64, 0u64);
    // (Integer classes: the variants, those whose integer images are all unsampled, unread; why
    // they were not the dynamic form's, by kind, `dyn_why`.)
    let mut int_un = [(0u64, 0u64, 0u64); 2];
    let mut dyn_kinds: HashMap<String, u64> = HashMap::new();
    let mut dyn_ex: Vec<String> = Vec::new();
    let mut why: HashMap<&'static str, (u64, Vec<String>)> = HashMap::new();
    let mut add = |k: &'static str, ex: String| {
        let e = why.entry(k).or_default();
        e.0 += 1;
        if e.1.len() < if k == "pixel: other inputs" || k == "pixel: other outputs" { 8 } else { 3 } {
            e.1.push(ex);
        }
    };
    for v in super::prep::variants() {
        // (A batched pair's stages, `Spec::batched`: their libraries made at their link.)
        let Variant::Gfx { vs, ps, vclasses, pclasses, desc, mut ps_state, vs_wave64, base_instance, batched: false } = v else { continue };
        // (Variants kept before 2026-12-06 carry a class on targets the shader exports nothing to.)
        for s in ps_state.mrt.iter_mut().filter(|s| s.0 == 0) {
            s.1 = 0;
        }
        vn += 1;
        let vwhy = if !ids.contains_key(&(2, vs)) {
            Some("vertex: its program not in the library")
        } else if ints(&vclasses) && dyn_serves(vs, &vclasses) != Some(true) {
            int_un[0].0 += 1;
            match ints_unsampled(vs, &vclasses) {
                Some(true) => int_un[0].1 += 1,
                Some(false) => {}
                None => int_un[0].2 += 1,
            }
            Some("vertex: integer image classes")
        } else if !VS_FORMS.contains(&(base_instance, desc.rect)) {
            Some(if desc.rect { "vertex: a rect list with a base instance" } else { "vertex: another base instance" })
        } else if !vs_wave64 {
            Some("vertex: waves of 32")
        } else if !desc.depth_clamp && !ids.contains_key(&(VS_UNCLAMPED, vs)) {
            Some("vertex: no depth clamping")
        } else {
            None
        };
        match vwhy {
            Some(k) => add(k, format!("{vs:016x}")),
            None => vc += 1,
        }
        let Some(ps) = ps else { continue };
        pn += 1;
        let pwhy = match ids.get(&(1, ps)) {
            None => Some("pixel: its program not in the library"),
            Some(_) if ints(&pclasses) && dyn_serves(ps, &pclasses) != Some(true) => {
                int_un[1].0 += 1;
                match ints_unsampled(ps, &pclasses) {
                    Some(true) => int_un[1].1 += 1,
                    Some(false) => {}
                    None => int_un[1].2 += 1,
                }
                if let Some(ks) = dyn_why(ps, &pclasses) {
                    if dyn_ex.len() < 6 {
                        dyn_ex.push(format!("{ps:016x}: {}", ks.join("; ")));
                    }
                    for k in ks {
                        *dyn_kinds.entry(k).or_default() += 1;
                    }
                }
                Some("pixel: integer image classes")
            }
            Some(forms) if forms.contains(&ps_state) => None,
            Some(forms) => Some(if !forms.iter().any(|f| f.inputs == ps_state.inputs) {
                "pixel: other inputs"
            } else if !forms.iter().any(|f| f.mrt == ps_state.mrt) {
                "pixel: other outputs"
            } else if !forms.iter().any(|f| f.input_addr == ps_state.input_addr) {
                "pixel: other input enables"
            } else {
                "pixel: other early tests or wave size"
            }),
        };
        match pwhy {
            Some(k) if k == "pixel: other inputs" && !sems.is_empty() => {
                let hex = |v: Option<&Vec<u32>>| v.map_or("?".to_string(), |w| w.iter().map(|x| format!("{x:08x}")).collect::<Vec<_>>().join(" "));
                let prepared: Vec<String> = ids.get(&(1, ps)).map(|f| f.iter().map(|x| format!("{:?}", x.inputs)).collect::<HashSet<_>>().into_iter().take(3).collect()).unwrap_or_default();
                add(k, format!("{ps:016x} inputs {:?} (prepared {}; its semantics [{}]; the vertex stage {vs:016x}'s outputs [{}])", ps_state.inputs, prepared.join(" / "), hex(sems.get(&(1, ps))), hex(sems.get(&(2, vs)))))
            }
            Some(k) if k == "pixel: other outputs" && !sems.is_empty() => {
                let prepared: Vec<String> = ids.get(&(1, ps)).map(|f| f.iter().map(|x| format!("{:?}", x.mrt)).collect::<HashSet<_>>().into_iter().take(3).collect()).unwrap_or_default();
                add(k, format!("{ps:016x} outputs {:?} (prepared {}; the vertex stage {vs:016x})", ps_state.mrt, prepared.join(" / ")))
            }
            Some(k) => add(k, format!("{ps:016x} {:?}", ps_state)),
            None => pc += 1,
        }
    }
    let mut w: Vec<_> = why.into_iter().collect();
    w.sort_by_key(|x| std::cmp::Reverse(x.1 .0));
    crate::info!(
        "native prepare: the check against the kept graphics variants: {vc} of {vn} vertex stages' and {pc} of {pn} pixel stages' libraries made; the others: {}",
        if w.is_empty() { "none".to_string() } else { w.iter().map(|(k, (n, _))| format!("{k} {n}")).collect::<Vec<_>>().join(", ") }
    );
    for (k, (_, ex)) in &w {
        crate::info!("native prepare: {k}, for example: {}", ex.join("; "));
    }
    crate::info!("native prepare: the graphics variants with integer image classes: vertex {} ({} with those images all unsampled, {} not read back), pixel {} ({}, {})", int_un[0].0, int_un[0].1, int_un[0].2, int_un[1].0, int_un[1].1, int_un[1].2);
    let mut dk: Vec<_> = dyn_kinds.into_iter().collect();
    dk.sort_by_key(|x| std::cmp::Reverse(x.1));
    crate::info!("native prepare: the pixel stages' integer images outside the dynamic forms, by kind: {}; for example: {}", dk.iter().map(|(k, n)| format!("{k} {n}")).collect::<Vec<_>>().join(", "), dyn_ex.join(" | "));
}

/// A program's identity as the walk makes it (`shadow::make_prog`'s hash over the words its
/// instructions cover, `shadow::prog_id`), decoded only; None when it does not decode.
fn ident(kind: u8, user_sgprs: u16, words: &[u32]) -> Option<u64> {
    let insts = rdna::decode_program(words).ok()?;
    let end = insts.last().map(|l| (l.pc / 4 + l.len as u32) as usize).unwrap_or(0).min(words.len());
    Some(super::shadow::prog_id(::native::shaderlib::hash_words(&words[..end]), kind, user_sgprs))
}

/// `DS_NATIVE_PREPARE=check`: the library's programs decoded only (no device, nothing built),
/// the compute forms checked as `check`, and the kept graphics variants' pairs of stages against
/// the library's bundles: whether a pair's two programs share a bundle (then the preparation can
/// take the pairs from the files), and how many pairs the bundles hold.
fn check_only(root: &std::path::Path) -> i32 {
    use super::prep::Variant;
    let t0 = Instant::now();
    // (`DS_NATIVE_PREPARE_FROM=<folder>`: the variants kept there, under local-data as
    // `DS_NATIVE_CACHE_DIR`'s, a new player's walk's for one.)
    let from = std::env::var_os("DS_NATIVE_PREPARE_FROM").filter(|d| !d.is_empty()).map(std::path::PathBuf::from);
    super::prep::open(match from {
        Some(d) if d.is_absolute() => d,
        Some(d) => crate::paths().cache.join(d),
        None => crate::paths().cache.clone(),
    });
    let (bundles, bad) = read_all(root);
    // (kind, user SGPRs, code, the compute form's registers, bundle)
    let mut all: Vec<(u8, u16, &[u32], [u32; 3], u32, bool, usize)> = Vec::new();
    for (bi, b) in bundles.iter().enumerate() {
        for p in &b.programs {
            let Some(o) = ::native::shaderlib::Object::parse(&p.object) else { continue };
            let kind = match o.kind() {
                ::native::shaderlib::Kind::Compute => 0u8,
                ::native::shaderlib::Kind::Pixel => 1,
                ::native::shaderlib::Kind::Ngg => 2,
                _ => continue,
            };
            let start = o.program_offset().unwrap_or(0) as usize / 4;
            let Some(words) = p.code.get(start..).filter(|w| !w.is_empty()) else { continue };
            all.push((kind, o.user_sgprs(), words, o.threads(), o.rsrc2().unwrap_or(0), o.dispatch_modifier().unwrap_or(0) & (1 << 15) == 0, bi));
        }
    }
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get().saturating_sub(2)).clamp(1, 16);
    let next = AtomicUsize::new(0);
    let ids: Mutex<Vec<(usize, u64)>> = Mutex::new(Vec::with_capacity(all.len()));
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                let Some(&(kind, user, words, ..)) = all.get(i) else { break };
                if let Some(id) = ident(kind, user, words) {
                    ids.lock().unwrap_or_else(|e| e.into_inner()).push((i, id));
                }
            });
        }
    });
    let ids = ids.into_inner().unwrap_or_else(|e| e.into_inner());
    crate::info!("native prepare: check: {} bundles ({} not read), {} programs, {} decoded, in {:.1} s", bundles.len(), bad.len(), all.len(), ids.len(), t0.elapsed().as_secs_f64());
    let mut forms: Vec<Form> = Vec::new();
    let mut where_: HashMap<u64, HashSet<usize>> = HashMap::new();
    let mut per_bundle: HashMap<usize, (HashSet<u64>, HashSet<u64>)> = HashMap::new();
    for &(i, id) in &ids {
        let (kind, _, _, local, rsrc2, wave64, bi) = all[i];
        match kind {
            0 => forms.push((id, wave64, local, rsrc2)),
            _ => {
                where_.entry(id).or_default().insert(bi);
                let e = per_bundle.entry(bi).or_default();
                if kind == 2 {
                    e.0.insert(id);
                } else {
                    e.1.insert(id);
                }
            }
        }
    }
    forms.sort_unstable_by_key(|f| (f.0, f.1, f.2, f.3));
    forms.dedup();
    check(&forms);
    // (The compute forms by group size and RSRC2, the executable's own apart (the last bundle), and
    // the kept variants in a shape the library does not give, with where their program is: the
    // title makes some programs' objects again in another shape, 2026-12-06.)
    {
        let exe = bundles.len().checked_sub(1).filter(|_| bad.iter().all(|b| b.0 != "eboot.bin"));
        let mut exe_ids: HashSet<u64> = HashSet::new();
        let mut shapes: HashMap<([u32; 3], u32), (HashSet<u64>, HashSet<u64>)> = HashMap::new();
        for &(i, id) in &ids {
            let (kind, _, _, local, rsrc2, _, bi) = all[i];
            if kind != 0 {
                continue;
            }
            let e = shapes.entry((local, rsrc2)).or_default();
            if Some(bi) == exe {
                exe_ids.insert(id);
                e.1.insert(id);
            } else {
                e.0.insert(id);
            }
        }
        let mut v: Vec<_> = shapes.iter().map(|(k, (l, x))| (*k, l.len(), x.len())).collect();
        v.sort_by(|a, b| (b.1 + b.2).cmp(&(a.1 + a.2)));
        let top: Vec<String> = v.iter().take(14).map(|((l, r), a, b)| format!("{l:?} {r:x}: {a} + {b}")).collect();
        crate::info!("native prepare: check: the compute programs by group size and RSRC2 (the library's + the executable's): {}", top.join(", "));
        let lib: HashSet<Form> = forms.iter().copied().collect();
        let known: HashSet<u64> = forms.iter().map(|f| f.0).collect();
        for v in super::prep::variants() {
            let super::prep::Variant::Cs { prog, wave64, local, rsrc2, .. } = v else { continue };
            if known.contains(&prog) && !lib.contains(&(prog, wave64, local, rsrc2)) {
                let theirs: Vec<String> = forms.iter().filter(|f| f.0 == prog).map(|f| format!("{:?} {:x}", f.2, f.3)).collect();
                crate::info!("native prepare: check: kept {prog:016x} in {local:?} {rsrc2:x}, the files' {}; its program {}", theirs.join(" / "), if exe_ids.contains(&prog) { "the executable's own" } else { "the library's" });
            }
        }
    }
    // The graphics pairs.
    let bundle_pairs: u64 = per_bundle.values().map(|(v, p)| v.len() as u64 * p.len().max(1) as u64).sum();
    let both = per_bundle.values().filter(|(v, p)| !v.is_empty() && !p.is_empty()).count();
    let mut pairs: HashMap<(u64, Option<u64>), u64> = HashMap::new();
    for v in super::prep::variants() {
        if let Variant::Gfx { vs, ps, .. } = v {
            *pairs.entry((vs, ps)).or_default() += 1;
        }
    }
    let (mut n, mut shared, mut no_vs, mut no_ps, mut apart) = (0u64, 0u64, 0u64, 0u64, 0u64);
    let (mut vn, mut vshared) = (0u64, 0u64);
    let mut ex: Vec<String> = Vec::new();
    for (&(vs, ps), &count) in &pairs {
        n += 1;
        vn += count;
        let Some(vb) = where_.get(&vs) else {
            no_vs += 1;
            continue;
        };
        let Some(ps) = ps else {
            shared += 1;
            vshared += count;
            continue;
        };
        let Some(pb) = where_.get(&ps) else {
            no_ps += 1;
            continue;
        };
        if vb.iter().any(|b| pb.contains(b)) {
            shared += 1;
            vshared += count;
        } else {
            apart += 1;
            if ex.len() < 6 {
                ex.push(format!("{vs:016x} in {} bundles ({}), {ps:016x} in {} ({})", vb.len(), vb.iter().take(2).map(|&b| bundles[b].path.clone()).collect::<Vec<_>>().join(", "), pb.len(), pb.iter().take(2).map(|&b| bundles[b].path.clone()).collect::<Vec<_>>().join(", ")));
            }
        }
    }
    crate::info!("native prepare: check: the kept graphics pairs: {n} ({vn} variants); both stages sharing a bundle {shared} ({vshared} variants), in different bundles {apart}, the vertex stage not in the library {no_vs}, the pixel stage not in it {no_ps}; the library's bundles with both kinds {both} of {}, their vertex-pixel pairs {bundle_pairs}", per_bundle.len());
    for e in &ex {
        crate::info!("native prepare: check: a pair in different bundles: {e}");
    }
    // (The pixel stages drawn after the executable's own vertex stages: where they come from.)
    let exe_vs: HashSet<u64> = ids.iter().filter(|&&(i, _)| all[i].0 == 2 && bundles[all[i].6].origin == ::native::shaderlib::Origin::Executable).map(|&(_, id)| id).collect();
    let mut exe_ps: HashMap<u64, u64> = HashMap::new();
    for v in super::prep::variants() {
        if let Variant::Gfx { vs, ps: Some(ps), .. } = v {
            if exe_vs.contains(&vs) {
                *exe_ps.entry(ps).or_default() += 1;
            }
        }
    }
    let mut by_origin: HashMap<&'static str, (u64, u64)> = HashMap::new();
    let mut paths: Vec<String> = Vec::new();
    for (ps, n) in &exe_ps {
        let bs = where_.get(ps).cloned().unwrap_or_default();
        let o = bs.iter().next().map_or("none", |&b| bundles[b].origin.name());
        let e = by_origin.entry(o).or_default();
        e.0 += 1;
        e.1 += n;
        if paths.len() < 12 {
            paths.push(format!("{ps:016x} in {} bundles ({})", bs.len(), bs.iter().take(2).map(|&b| bundles[b].path.clone()).collect::<Vec<_>>().join(", ")));
        }
    }
    crate::info!("native prepare: check: pixel stages after the executable's vertex stages: {} ({} variants), by origin: {:?}", exe_ps.len(), exe_ps.values().sum::<u64>(), by_origin);
    // (The kept pixel variants' outputs, all and after the executable's vertex stages.)
    let mut mrts: HashMap<(bool, Vec<(u8, u8)>), (u64, HashSet<u64>)> = HashMap::new();
    for v in super::prep::variants() {
        if let Variant::Gfx { vs, ps: Some(ps), ps_state, .. } = v {
            let m: Vec<(u8, u8)> = ps_state.mrt.iter().copied().filter(|&(f, _)| f != 0).collect();
            let e = mrts.entry((exe_vs.contains(&vs), m)).or_default();
            e.0 += 1;
            e.1.insert(ps);
        }
    }
    let mut mv: Vec<_> = mrts.into_iter().collect();
    mv.sort_by_key(|x| std::cmp::Reverse(x.1 .0));
    for ((exe, m), (n, set)) in mv.iter().take(14) {
        crate::info!("native prepare: check: kept pixel outputs {m:?}{}: {n} variants, {} stages", if *exe { " after the executable's vertex stages" } else { "" }, set.len());
    }
    for p in &paths {
        crate::info!("native prepare: check: after the executable's vertex stage: {p}");
    }
    // (The graphics libraries as the preparation makes them, against the kept graphics variants,
    // nothing built.)
    let (params, _) = semantic_params(&bundles);
    let stages = gfx_library(&bundles, &params);
    let next = AtomicUsize::new(0);
    let gids: Mutex<HashMap<(u8, u64), HashSet<super::draws::PsState>>> = Mutex::new(HashMap::new());
    let sems: Mutex<HashMap<(u8, u64), Vec<u32>>> = Mutex::new(HashMap::new());
    std::thread::scope(|sc| {
        for _ in 0..threads {
            sc.spawn(|| loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                let Some(st) = stages.get(i) else { break };
                if let Some(id) = ident(st.kind, st.user_sgprs, &st.words) {
                    let mut g = gids.lock().unwrap_or_else(|e| e.into_inner());
                    if st.kind == 2 && st.exe {
                        g.entry((VS_UNCLAMPED, id)).or_default();
                    }
                    g.entry((st.kind, id)).or_default().extend(st.forms.iter().cloned());
                    drop(g);
                    sems.lock().unwrap_or_else(|e| e.into_inner()).insert((st.kind, id), st.sem.clone());
                }
            });
        }
    });
    let nv = stages.iter().filter(|st| st.kind == 2).count();
    let np: usize = stages.iter().map(|st| st.forms.len()).sum();
    crate::info!("native prepare: check: graphics: {nv} vertex and {} pixel stages, {} libraries ({np} pixel)", stages.len() - nv, stages.iter().map(jobs_of).sum::<usize>());
    check_gfx(&gids.into_inner().unwrap_or_else(|e| e.into_inner()), &sems.into_inner().unwrap_or_else(|e| e.into_inner()));
    crate::info!("native prepare: check done in {:.1} s", t0.elapsed().as_secs_f64());
    0
}

/// The check against the variants earlier runs kept (`prep`): how many compute variants' general
/// forms are among the library's, and why the others are not.
fn check(forms: &[Form]) {
    use super::prep::Variant;
    let lib: HashSet<Form> = forms.iter().copied().collect();
    let mut by_id: HashMap<u64, Vec<Form>> = HashMap::new();
    for f in forms {
        by_id.entry(f.0).or_default().push(*f);
    }
    let (mut total, mut covered) = (0u64, 0u64);
    let mut why: HashMap<&'static str, (u64, Vec<String>)> = HashMap::new();
    let mut programs: HashSet<u64> = HashSet::new();
    let mut covered_programs: HashSet<u64> = HashSet::new();
    let mut int_un = (0u64, 0u64, 0u64);
    // (Why integer images were not the dynamic form's, by kind: `dyn_why`.)
    let mut dyn_kinds: HashMap<String, u64> = HashMap::new();
    let mut dyn_ex: Vec<String> = Vec::new();
    for v in super::prep::variants() {
        let Variant::Cs { prog, wave64, local, rsrc2, classes, batched } = v else { continue };
        total += 1;
        programs.insert(prog);
        let general = super::exec::class_key(&super::exec::general_classes(&classes));
        let form = (prog, wave64, local, rsrc2);
        let reason = if !by_id.contains_key(&prog) {
            "its program not in the library"
        } else if !lib.contains(&form) {
            let fs = &by_id[&prog];
            if !fs.iter().any(|f| f.1 == wave64) {
                "another wave size"
            } else if !fs.iter().any(|f| f.2 == local) {
                "another group size"
            } else {
                "another RSRC2"
            }
        } else if general != 0 && dyn_serves(prog, &classes) != Some(true) {
            int_un.0 += 1;
            match ints_unsampled(prog, &classes) {
                Some(true) => int_un.1 += 1,
                Some(false) => {}
                None => int_un.2 += 1,
            }
            if let Some(ks) = dyn_why(prog, &classes) {
                if dyn_ex.len() < 6 {
                    dyn_ex.push(format!("{prog:016x}: {}", ks.join("; ")));
                }
                for k in ks {
                    *dyn_kinds.entry(k).or_default() += 1;
                }
            }
            "integer image classes"
        } else if batched {
            "batched"
        } else {
            covered += 1;
            covered_programs.insert(prog);
            continue;
        };
        let e = why.entry(reason).or_default();
        e.0 += 1;
        if e.1.len() < 4 {
            let lib_forms = by_id.get(&prog).map(|fs| fs.iter().map(|f| format!("w64 {} {:?} {:x}", f.1, f.2, f.3)).collect::<Vec<_>>().join(" / ")).unwrap_or_default();
            e.1.push(format!("{prog:016x} w64 {wave64} {local:?} {rsrc2:x}{} (library: {lib_forms})", if batched { " batched" } else { "" }));
        }
    }
    let mut w: Vec<_> = why.into_iter().collect();
    w.sort_by_key(|x| std::cmp::Reverse(x.1 .0));
    crate::info!(
        "native prepare: the check against the kept variants: {covered} of {total} compute variants' general forms are the library's ({} of {} programs); the others: {}",
        covered_programs.len(),
        programs.len(),
        if w.is_empty() { "none".to_string() } else { w.iter().map(|(k, (n, _))| format!("{k} {n}")).collect::<Vec<_>>().join(", ") }
    );
    for (k, (_, ex)) in &w {
        crate::info!("native prepare: {k}, for example: {}", ex.join("; "));
    }
    crate::info!("native prepare: the compute variants with integer image classes: {} ({} with those images all unsampled, {} not read back)", int_un.0, int_un.1, int_un.2);
    let mut dk: Vec<_> = dyn_kinds.into_iter().collect();
    dk.sort_by_key(|x| std::cmp::Reverse(x.1));
    crate::info!("native prepare: their integer images outside the dynamic forms, by kind: {}; for example: {}", dk.iter().map(|(k, n)| format!("{k} {n}")).collect::<Vec<_>>().join(", "), dyn_ex.join(" | "));
}
