//! `dsport --native-replay` and `dsport --native-compare`: the no-game side of the saved-frame tool.
//!
//! ```text
//! dsport --native-replay <save dir> [--frame i] [--loop n] [--out <dir>]
//! dsport --native-compare <a.png> <b.png> [--out diff.png]
//! ```
//!
//! `--native-replay` reads an NFSAVE1 or NFSAVE2 save (`file_host.rs`) and runs the native reader over each frame's
//! `cmd-<i>.nftrace` on the file host, then issues the frame on the device (`issue`): the arena of the saved
//! blocks, the deterministic walk over every queue, the final copy of the display buffer. It writes to the out folder
//! (default `native-replay-out` in the current folder) `replay-<i>.txt` (the reader's rows, its stops, the save's hole
//! list and the timing), `holes-<i>.txt` (every hole native named, one per line) and, when the save names a display,
//! `native-<i>.png` (the display buffer read back and converted by its format word) and `holes-<i>.png` (the hole areas
//! on the display). The latest picture and the one before (`.prev.png`) are kept. Vulkan is up headless (`vk::init`, no
//! window). With `--loop n` the frame is read again n
//! times more and the CPU time per run (reset, placing the commands, reading and issuing; no Vulkan, no PNG) is
//! reported as min, median and max: the speed floor, with everything warm. Nothing outside the out folder is
//! written; the save is only read. Exit: 0 done, 2 a save, usage or Vulkan error.
//!
//! `--native-compare` counts the pixels two PNGs differ in, the largest channel difference, and writes a diff
//! picture (equal pixels dark, differing pixels red, brighter the larger the difference). Exit: 0 equal, 1 differ,
//! 2 not comparable. It is the only automatic check: native against the last accepted native picture.
//!
//! Strict replay probes:
//! * `RPERF_REPLAY_COMPARE_RGB10=1`: report exact RGB matches for the truncated and rounded projections of the
//!   display's RGB10 readback against its matching SDR `picture-<i>.png`. The ordinary comparison still runs.
//! * `RPERF_REPLAY_DUMP_FP16=<hexbase[:level][@layer]>`: retain the raw bytes of the same, once-requested
//!   `--dump-image` in a single `--frame` run (see `dump.rs`).

use super::file_host::{FileHost, Save};
use super::issue::{self, sched::Consumers};
use super::trace;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

const USAGE_REPLAY: &str = "usage: dsport --native-replay <save dir> [--frame i] [--loop n] [--out <dir>] [--run-all [--what-if | --no-what-if [--no-all-reasons]] [--lax-store <root> [--lax-keys <name>]]] [--dump-image <display | hexbase[:level][@layer]>]... [--compare-gimg] [--prt-pictures] [--gpu-time] [--census [--a7 <folder>]] [--store-input <folder> | --lax-input <folder>] [--store <folder> --store-from <folder> | --shared <root|auto> [--keys <name>] [--game <folder>]]";
const USAGE_COMPARE: &str = "usage: dsport --native-compare <a.png> <b.png> [--out diff.png]";

/// What the process sets before it brings Vulkan up here: no window, no error popups, no upscaler library.
pub fn headless_setup() {
    crate::HEADLESS.store(true, std::sync::atomic::Ordering::Relaxed);
    crate::gpu::upscale::HELPER.store(true, std::sync::atomic::Ordering::Relaxed);
    unsafe {
        use windows_sys::Win32::System::Diagnostics::Debug::{SEM_FAILCRITICALERRORS, SEM_NOGPFAULTERRORBOX, SEM_NOOPENFILEERRORBOX, SetErrorMode};
        SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX | SEM_NOOPENFILEERRORBOX);
    }
}

// ---------------------------------------------------------------------------------------------
// --native-replay
// ---------------------------------------------------------------------------------------------

#[derive(Debug, PartialEq, Eq)]
pub struct ReplayArgs {
    pub save: PathBuf,
    pub frame: Option<usize>,
    pub loops: usize,
    pub out: PathBuf,
    /// `--census`: also write what native needs to draw the frame (`census.rs`).
    pub census: bool,
    /// `--a7 <folder>`: the capture and store folders the census looks programs up in (read only).
    pub a7: Option<PathBuf>,
    /// `--store-input <folder>`: write the native store's capture input made from the frame (`storecap.rs`).
    pub store_input: Option<PathBuf>,
    /// `--store <folder> --store-from <folder>`: the native shader store the draws are looked up in, and the capture
    /// folder it was built from (`savedstore.rs`). Both absent: the folders next to the save (`savedstore::default_folders`).
    pub store: Option<(PathBuf, PathBuf)>,
    /// `--shared <root|auto> [--keys <name>]`: the draws are looked up in the shared store (`store::shared`) under the key list
    /// `<root>/saves/<name>.keys` (name: the save folder's name unless `--keys` gives one). `auto`: the `m1-store/shared` beside the save.
    pub shared: Option<String>,
    pub keys: Option<String>,
    /// `--game <folder>`: the game folder whose `eboot.bin` the draws' replay reads, as the whole-game store tool takes its game folder.
    /// With the whole-game set (`--shared` of a root holding `whole.keys`) the replay places the executable's built-in graphics programs
    /// from it (`fromsave::PlacedObjects::of_game`, at `mem::MODULE_BASE`); the executable's built-in compute programs are counted proven
    /// against it. Absent: nothing is placed and those compute programs register unproven. Ignored without the draws.
    pub game: Option<PathBuf>,
    /// `--run-all`: every command that can be recorded runs, on whatever the arena holds; one whose only refusals are about
    /// its input data runs tainted (`issue/taint.rs`). Test side only.
    pub run_all: bool,
    pub what_if: bool,
    /// Omit the two writer-origin reports for a diagnostic image dump of one frame.
    pub no_all_reasons: bool,
    /// `--lax-input <folder>` (with `--store-input`'s walk): the capture input of the dispatches whose forms a lax store takes one
    /// stated way (`store/lax.rs`), and only those. Test side only.
    pub lax_input: bool,
    /// `--lax-store <root>` (with `--run-all`, and `--shared`): the lax store's root. A dispatch the strict store has no program for
    /// takes its program from there, tainted `stand_in:lax_<form>` (`SavedStore::lax_compute`). Test side only.
    pub lax_store: Option<PathBuf>,
    /// A lax-store key list to use when that store groups frames differently from the strict store.
    pub lax_keys: Option<String>,
    /// `--dump-image <what>` (repeatable): the images written after each frame's final submit (`dump.rs`). Test side only.
    pub dump: Vec<super::dump::DumpWhat>,
    /// `--compare-gimg`: after each frame's final submit, the images of the save's `gimg-<i>.bin` are compared with the native images
    /// and the table is written (`gimgcmp.rs`). Test side only.
    pub compare_gimg: bool,
    /// Capture sampled PRT image previews in replay, in the session output folder.
    pub prt_pictures: bool,
    /// `--gpu-time`: each submission of a frame is stamped with timestamp queries and the replay prints `gpu_time` lines (`issue/gputime.rs`).
    /// Test side only; off by default (then no query pool is made and nothing is recorded).
    pub gpu_time: bool,
}

pub fn parse_replay_args(args: &[String]) -> Result<ReplayArgs, String> {
    let mut it = args.iter();
    let save = PathBuf::from(it.next().filter(|a| !a.starts_with("--")).ok_or(USAGE_REPLAY)?);
    let (mut frame, mut loops, mut out) = (None, 0usize, PathBuf::from("native-replay-out"));
    let (mut census, mut a7, mut store_input, mut store, mut store_from) = (false, None, None, None, None);
    let (mut shared, mut keys, mut game) = (None, None, None);
    let (mut run_all, mut lax_input, mut lax_store, mut lax_keys) = (false, false, None, None);
    let mut what_if = None;
    let mut no_all_reasons = false;
    let mut dump = Vec::new();
    let mut compare_gimg = false;
    let mut prt_pictures = false;
    let mut gpu_time = false;
    while let Some(a) = it.next() {
        let mut value = |what: &str| it.next().cloned().ok_or_else(|| format!("{a} needs {what}. {USAGE_REPLAY}"));
        match a.as_str() {
            "--frame" => frame = Some(value("a frame number")?.parse().map_err(|_| format!("--frame needs a number. {USAGE_REPLAY}"))?),
            "--loop" => loops = value("a count")?.parse().map_err(|_| format!("--loop needs a number. {USAGE_REPLAY}"))?,
            "--out" => out = PathBuf::from(value("a folder")?),
            "--census" => census = true,
            "--a7" => a7 = Some(PathBuf::from(value("a folder")?)),
            "--store-input" => store_input = Some(PathBuf::from(value("a folder")?)),
            "--store" => store = Some(PathBuf::from(value("a folder")?)),
            "--store-from" => store_from = Some(PathBuf::from(value("a folder")?)),
            "--shared" => shared = Some(value("a folder or auto")?),
            "--keys" => keys = Some(value("a save name")?),
            "--game" => game = Some(PathBuf::from(value("a game folder")?)),
            "--run-all" => run_all = true,
            "--no-all-reasons" => no_all_reasons = true,
            "--what-if" | "--no-what-if" => {
                let enabled = a == "--what-if";
                if what_if.replace(enabled).is_some_and(|previous| previous != enabled) {
                    return Err("--what-if and --no-what-if are mutually exclusive".to_owned());
                }
            }
            "--lax-input" => {
                store_input = Some(PathBuf::from(value("a folder")?));
                lax_input = true;
            }
            "--lax-store" => lax_store = Some(PathBuf::from(value("a folder")?)),
            "--lax-keys" => lax_keys = Some(value("a save name")?),
            "--compare-gimg" => compare_gimg = true,
            "--prt-pictures" => prt_pictures = true,
            "--gpu-time" => gpu_time = true,
            "--dump-image" => dump.push(super::dump::DumpWhat::parse(&value("display or a hex guest base")?).map_err(|e| format!("{e}. {USAGE_REPLAY}"))?),
            other => return Err(format!("unknown argument {other}. {USAGE_REPLAY}")),
        }
    }
    let store = match (store, store_from) {
        (Some(s), Some(i)) => Some((s, i)),
        (None, None) => None,
        _ => return Err(format!("--store and --store-from go together. {USAGE_REPLAY}")),
    };
    if shared.is_some() && store.is_some() || keys.is_some() && shared.is_none() {
        return Err(format!("--shared replaces --store/--store-from, and --keys goes with --shared. {USAGE_REPLAY}"));
    }
    if lax_store.is_some() && (!run_all || shared.is_none()) {
        return Err(format!("--lax-store goes with --run-all and --shared: the strict store is asked first, the lax one only under --run-all. {USAGE_REPLAY}"));
    }
    if lax_keys.is_some() && lax_store.is_none() {
        return Err(format!("--lax-keys requires --lax-store. {USAGE_REPLAY}"));
    }
    if lax_input && (lax_store.is_some() || a7.is_some()) {
        return Err(format!("--lax-input only writes the lax capture folder. {USAGE_REPLAY}"));
    }
    if run_all && (census || store_input.is_some()) {
        return Err(format!("--run-all goes with the draws, not with --census or --store-input. {USAGE_REPLAY}"));
    }
    if what_if.is_some() && !run_all {
        return Err("--what-if and --no-what-if require --run-all native issue".to_owned());
    }
    if no_all_reasons && (!run_all || what_if != Some(false) || frame.is_none() || dump.is_empty()) {
        return Err("--no-all-reasons requires --run-all --no-what-if --frame and --dump-image".to_owned());
    }
    if !dump.is_empty() && (census || store_input.is_some()) {
        return Err(format!("--dump-image goes with the draws, not with --census or --store-input. {USAGE_REPLAY}"));
    }
    if compare_gimg && (census || store_input.is_some()) {
        return Err(format!("--compare-gimg goes with the draws, not with --census or --store-input. {USAGE_REPLAY}"));
    }
    if prt_pictures && (census || store_input.is_some()) {
        return Err(format!("--prt-pictures requires native image recording. {USAGE_REPLAY}"));
    }
    if gpu_time && (census || store_input.is_some()) {
        return Err(format!("--gpu-time goes with the draws, not with --census or --store-input. {USAGE_REPLAY}"));
    }
    Ok(ReplayArgs { save, frame, loops, out, census, a7, store_input, store, shared, keys, game, run_all, what_if: what_if.unwrap_or(run_all), no_all_reasons, lax_input, lax_store, lax_keys, dump, compare_gimg, prt_pictures, gpu_time })
}

/// Whether the replay places the executable's built-in graphics programs (S3): only when its store is the shared whole-game set (the
/// form of key `stagedecode::whole_rt` turned on at open). A per-save store keys a draw as it always did, with nothing placed.
fn placement_applies(shared: bool, whole_set: bool) -> bool {
    shared && whole_set
}

/// What one run of a frame made.
pub struct FrameRun {
    pub text: String,
    pub holes: usize,
    /// CPU milliseconds of each of the `loops` timed runs.
    pub loop_ms: Vec<f64>,
}

fn stats(ms: &[f64]) -> Option<(f64, f64, f64)> {
    if ms.is_empty() {
        return None;
    }
    let mut v = ms.to_vec();
    v.sort_by(|a, b| a.total_cmp(b));
    let median = if v.len() % 2 == 1 { v[v.len() / 2] } else { (v[v.len() / 2 - 1] + v[v.len() / 2]) / 2.0 };
    Some((v[0], median, v[v.len() - 1]))
}

/// Runs frame `i` of the save on the file host: once for the text (cold: the blocks it touches are inflated
/// here), then `loops` timed runs.
pub fn run_frame(host: &Arc<FileHost>, i: usize, loops: usize) -> Result<FrameRun, String> {
    let save = host.save().clone();
    let records = save.records(i)?;
    // Each queue starts from the registers the old core had at the frame's start; an NFSAVE1 save has none (a named hole).
    let seeds = save.regs(i)?;
    let one = |host: &Arc<FileHost>| -> Result<trace::ReplayReport, String> {
        host.reset(i)?;
        let report = trace::replay_on(&records, host.clone(), &|a, w| host.put(a, w), seeds.as_deref().unwrap_or(&[]));
        host.keep_planned_writes();
        Ok(report)
    };
    let t = Instant::now();
    let report = one(host)?;
    let cold_ms = t.elapsed().as_secs_f64() * 1e3;
    let holes = host.holes();
    let shown = match save.meta.display[i] {
        Some(d) => format!("{}x{}:{}:{:#x}", d.width, d.height, d.format, d.address),
        None => "unknown (hole: the save names no display for this frame)".to_string(),
    };
    let mut text = format!(
        "# native-replay {} screen={} exe={} frame={} flip={} display={}
",
        save.meta.format,
        save.meta.screen,
        save.meta.exe,
        i,
        save.meta.flip[i],
        shown
    );
    for (name, a) in &save.meta.holes[i] {
        text.push_str(&format!("save_hole {name} {a:#x} (named by the save tool)
"));
    }
    for r in report.rows() {
        text.push_str(&r);
        text.push('\n');
    }
    for (q, why) in &report.stops {
        text.push_str(&format!("stop queue={q} {why}\n"));
    }
    // (Once per frame.)
    let regs_hole = seeds.is_none();
    if regs_hole {
        text.push_str(&format!("hole {} (an NFSAVE1 frame: no registers were saved, every queue starts empty)\n", super::file_host::HOLE_REGS_NOT_SAVED));
    }
    text.push_str(&format!("holes {} (ranges of 64 KiB; reads outside the saved blocks)\n", holes.len()));
    for h in &holes {
        text.push_str(&h.line());
        text.push('\n');
    }
    text.push_str(&format!("blocks_inflated {}\n", save.inflated.load(std::sync::atomic::Ordering::Relaxed)));
    text.push_str(&format!("cold_ms {cold_ms:.3} (first run: inflates the blocks it touches)\n"));
    let mut loop_ms = Vec::with_capacity(loops);
    for _ in 0..loops {
        let t = Instant::now();
        let again = one(host)?;
        loop_ms.push(t.elapsed().as_secs_f64() * 1e3);
        let (a, b) = (again.queue("gfx").map(|q| q.counts), report.queue("gfx").map(|q| q.counts));
        if a.map(|c| (c.packets, c.draws, c.dispatches, c.waits, c.labels, c.flips)) != b.map(|c| (c.packets, c.draws, c.dispatches, c.waits, c.labels, c.flips)) || host.holes().len() != holes.len() {
            return Err(format!("frame {i}: a repeated run counted differently from the first (the replay is not repeatable)"));
        }
    }
    if let Some((min, median, max)) = stats(&loop_ms) {
        text.push_str(&format!("loop runs={} cpu_ms_per_frame min={min:.3} median={median:.3} max={max:.3} (read and issue, everything warm; a floor, not play speed)\n", loop_ms.len()));
    }
    Ok(FrameRun { text, holes: holes.len() + regs_hole as usize, loop_ms })
}

/// Moves an existing picture to `<name>.prev.png` (replacing an older one): the latest picture and the one before stay.
fn keep_previous(p: &Path) -> std::io::Result<()> {
    if !p.exists() {
        return Ok(());
    }
    let prev = p.with_extension("prev.png");
    if prev.exists() {
        std::fs::remove_file(&prev)?;
    }
    std::fs::rename(p, prev)
}

/// The save load as one line (like the store's): wall seconds from opening the save to the first frame's issue, split into the
/// open (meta and indexes), the setup between (Vulkan, the host, the store, the lanes), the first frame's read pass (trace and
/// registers, the blocks it inflates) and the mapping of its blocks into the process; what the reads cost (files and bytes read,
/// seconds in them) and what the blocks cost to inflate and hash (count, seconds). Per file and per block, not per command.
fn save_load_line(laps: &Laps, save: &Save) -> String {
    let (files, bytes, read_s, inflate_s) = super::file_host::load::totals();
    let blocks = save.inflated.load(std::sync::atomic::Ordering::Relaxed);
    let phases = laps.0.iter().map(|(n, s)| format!("{n} {s:.1} s")).collect::<Vec<_>>().join(", ");
    let total: f64 = laps.0.iter().map(|(_, s)| s).sum();
    format!(
        "save load {total:.1} s: {phases}; read {files} files and {bytes} bytes in {read_s:.1} s (summed over threads), {blocks} blocks inflated and hashed in {inflate_s:.1} s (summed); {}",
        save.converted_waits_text()
    )
}

/// The save load's phases in order, each the seconds since the one before it.
struct Laps(Vec<(&'static str, f64)>, Instant);

impl Laps {
    fn new() -> Laps {
        Laps(Vec::new(), Instant::now())
    }

    fn lap(&mut self, name: &'static str) {
        self.0.push((name, self.1.elapsed().as_secs_f64()));
        self.1 = Instant::now();
    }

    fn add(&mut self, name: &'static str, secs: f64) {
        self.0.push((name, secs));
    }
}

/// The command line's run. Returns the exit code.
pub fn replay_main(args: &[String]) -> i32 {
    if let Some(code) = super::images::sheet_hook(args) {
        return code;
    }
    let a = match parse_replay_args(args) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("{e}");
            return 2;
        }
    };
    match replay(&a) {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("native-replay: {e}");
            2
        }
    }
}

fn replay(a: &ReplayArgs) -> Result<(), String> {
    use issue::allwhy::{Collect, CollectWithWhatIf, StrictCensus};
    use super::{images::NoDiag, prtpics::policy::{Off, Record}};
    match (a.run_all, a.prt_pictures, a.what_if) {
        (true, true, true) => replay_with::<CollectWithWhatIf, true, Record>(a),
        (true, false, true) => replay_with::<CollectWithWhatIf, true, Off>(a),
        (true, true, false) => replay_with::<Collect, true, Record>(a),
        (true, false, false) => replay_with::<Collect, true, Off>(a),
        (false, true, _) => replay_with::<StrictCensus, false, Record>(a),
        (false, false, _) if a.census || a.store_input.is_some() => replay_with::<NoDiag, false, Off>(a),
        (false, false, _) => replay_with::<StrictCensus, false, Off>(a),
    }
}

fn attach_sparse_for_run_all<D: issue::allwhy::ReplayDiagnostics, const RUN_ALL: bool, P: super::prtpics::policy::Policy>(
    session: &mut issue::Session<D, RUN_ALL, P>, host: &FileHost, draws: bool,
) {
    // Attachment imports the saved PRT apertures and changes image creation choices.
    // Keep strict replay on the pre-binder path, including its original named fallbacks.
    if RUN_ALL && draws {
        session.attach_sparse_replay(host);
    }
}

fn replay_with<D: issue::allwhy::ReplayDiagnostics, const RUN_ALL: bool, P: super::prtpics::policy::Policy>(a: &ReplayArgs) -> Result<(), String> {
    use issue::allwhy::what_if::Policy as WhatIfPolicy;
    // The census and store input map the frame themselves and need it untouched.
    let draws = a.store_input.is_none() && !a.census;
    let mut replay_keys = if draws && !RUN_ALL {
        std::env::var_os(super::compute::ReplayKeyTrace::ENV).as_deref()
            .map(|value| super::compute::ReplayKeyTrace::parse(value, a.frame))
            .transpose()?
    } else {
        None
    };
    let raw_fp16 = if draws && !RUN_ALL {
        std::env::var_os("RPERF_REPLAY_DUMP_FP16")
            .as_deref()
            .map(|value| super::dump::raw_fp16_selection(value, a.frame, &a.dump))
            .transpose()?
    } else {
        None
    };
    let overlay_trace = std::env::var_os(super::draw::overlay_trace::ENV)
        .as_deref()
        .map(|value| super::draw::overlay_trace::Trace::select(value, draws && !RUN_ALL && a.compare_gimg, a.frame))
        .transpose()?;
    // The save load's phases (one line after the first frame's map, `save_load_line`).
    let mut laps = Laps::new();
    let save = Arc::new(Save::open(&a.save)?);
    laps.lap("open");
    let frames: Vec<usize> = match a.frame {
        Some(i) if i < save.meta.frames => vec![i],
        Some(i) => return Err(format!("frame {i} is not in this save ({} frames)", save.meta.frames)),
        // The census maps one frame's blocks into this process: one frame (the first unless `--frame` names one).
        None if a.census || a.store_input.is_some() => vec![0],
        None => (0..save.meta.frames).collect(),
    };
    if a.no_all_reasons {
        // A reused directory must not present an earlier full report as evidence for this query.
        let i = a.frame.ok_or("--no-all-reasons requires one frame")?;
        for name in [format!("allreasons-{i}.txt"), format!("allwhy-{i}.txt")] {
            let path = a.out.join(name);
            if path.try_exists().map_err(|e| format!("{}: {e}", path.display()))? {
                return Err(format!("--no-all-reasons found a previous report at {}. Use another --out folder.", path.display()));
            }
        }
    }
    if frames.is_empty() {
        std::fs::create_dir_all(&a.out).map_err(|e| format!("{}: {e}", a.out.display()))?;
        return match D::text(&D::Totals::default()) {
            Some(text) => write_allwhy(a, &text, &[], None),
            None => Ok(()),
        };
    }
    std::fs::create_dir_all(&a.out).map_err(|e| format!("{}: {e}", a.out.display()))?;
    // The native draws use the shader-object device (`direct::device`): its switch is set before Vulkan comes up.
    crate::gpu::native_pass::direct::device::enable_tool();
    use rdna::seal::{Evaluation, Input, Occurrence, Provenance, Run, WitnessBatch};
    let mut device_batch = WitnessBatch::default();
    let mut queue = D::WhatIf::ENABLED.then(|| Evaluation::begin(&mut device_batch, || Input {
        row: crate::gpu::vk::CP_QUEUE,
        scenario: "device-init",
        class: "queue-family",
        occurrence: Occurrence { command: 0, version: 0, generation: 0 },
        run: Run::Replay { capture: 0 },
        provenance: Provenance::Exact { facts: "device initialization's reported queue families" },
        device_offer: 0,
        specialization: "graphics and compute CP command pool",
    }));
    if let Some(queue) = &mut queue {
        crate::gpu::vk::init_with_cp_queue(queue)
    } else {
        crate::gpu::vk::init()
    }.map_err(|e| format!("Vulkan: {e}"))?;
    super::memstat::start_trace();
    laps.lap("vulkan");
    let host = Arc::new(FileHost::new(save.clone(), frames[0])?);
    laps.lap("host");
    // The native store of the saved frame, if its folders exist (else every draw is `store_miss`, named).
    let folders = a.store.clone().or_else(|| super::savedstore::default_folders(&a.save)).filter(|_| draws && a.shared.is_none());
    let shared = match (&a.shared, draws) {
        (Some(root), true) => {
            let name = a.keys.clone().or_else(|| a.save.file_name().and_then(|n| n.to_str()).map(str::to_owned)).ok_or("the save has no name")?;
            let root = if root == "auto" {
                super::savedstore::shared_folders(&a.save).map(|(root, _)| root).ok_or("no shared store with a key list for this save")?
            } else {
                PathBuf::from(root)
            };
            Some((root, name))
        }
        _ => None,
    };
    let mut store_vgprs = <D::WhatIf as WhatIfPolicy>::StoreVgprs::default();
    let loaded = |id, shader, words: &[u32]| {
        D::WhatIf::store_vgpr_input(&mut store_vgprs, id, shader, words);
        if let Some(trace) = &mut replay_keys {
            trace.loaded(id, shader);
        }
    };
    let shaders = match (&folders, &shared) {
        (Some((store, input)), _) => {
            let opened = if D::WhatIf::ENABLED {
                super::savedstore::SavedStore::open_flat_with_receipts(store, input, loaded)?
            } else {
                super::savedstore::SavedStore::open_observing_compute(store, input, loaded)?
            };
            Some(Arc::new(opened))
        }
        (None, Some((root, name))) => {
            let mut store = super::savedstore::SavedStore::open_shared_observing_compute(root, name, loaded)?;
            if D::WhatIf::ENABLED { store.enable_translation_receipts(root, name)?; }
            // `--run-all` only (the arguments refuse it otherwise): a program the strict store lacks is looked up here.
            if let Some(lax) = &a.lax_store {
                store.set_lax(super::savedstore::LaxStore::open(lax, a.lax_keys.as_deref().unwrap_or(name))?);
            }
            Some(Arc::new(store))
        }
        (None, None) => None,
    };
    laps.lap("store");
    if let Some(trace) = &replay_keys {
        trace.report_load();
    }
    // The frames are issued as one session: the arena, the recorder, the image store and the draw and dispatch lanes live
    // from frame to frame (no `--frame`: every frame in order; `--frame i`: that one alone, as it always ran).
    let mut consumers = Consumers::not_drawn_yet();
    // The registry of the saved frame's shader objects (one for the replay): the store's headerless compute programs are known now.
    let headerless = shaders.as_ref().map_or_else(Vec::new, |s| super::issue::seam::ShaderStore::headerless_compute(s));
    let mut registry = issue::sched::SavedRegistry::unframed(host.clone(), headerless);
    if draws && let Some(s) = &shaders {
        // The built-in compute programs of the game's executable (CSX): the store's installed forms register such a program by its content
        // hash (the store's own key), with or without module evidence; the executable (from `--game`) only proves its words. With no
        // executable they register unproven and run all the same (owner G487).
        registry = registry.with_forms(super::issue::seam::ShaderStore::headerless_forms(s))
            .with_executable(a.game.as_deref().and_then(super::lr::hdrless::executable_in));
        // The built-in graphics programs (S3): the executable's objects placed at the main module's base, as the port's loader places it,
        // only for the whole-game set (its pairs are keyed with the placed object; a per-save store is keyed as it always was).
        if placement_applies(shared.is_some(), super::stagedecode::whole_rt()) {
            match &a.game {
                Some(game) => {
                    let placed = crate::gpu::native_pass::direct::store::fromsave::PlacedObjects::of_game(game, crate::mem::MODULE_BASE);
                    println!("placed_objects graphics={} unread={:?} (game {})", placed.len(), placed.unread, game.display());
                    registry = registry.with_placed_objects(Arc::new(placed));
                }
                None => println!("placed_objects none: no --game folder given, so the executable's built-in graphics programs are not placed"),
            }
        }
    }
    let registry = Arc::new(registry);
    // The registry's headerless counts at the end of the last frame, for the per-frame difference.
    let counts_registry = registry.clone();
    let mut counted = (0u64, 0u64);
    if draws {
        super::images::depth_restore::prepare();
        let mut images = super::images::NativeImages::<super::images::WithPictures<D::Images, P>>::with_diagnostics();
        if P::ENABLED || !a.dump.is_empty() || a.compare_gimg {
            images.log_writers();
        }
        consumers.images = Box::new(images);
        let mut lane = super::draw::DrawLane::<D::Census, P, D::WhatIf>::on_replay(shared.is_some(), registry.clone())
            .map_err(|e| format!("draw lane: {e}"))?;
        lane.set_run_all(RUN_ALL);
        lane.set_overlay_trace(overlay_trace.clone());
        consumers.draw = Box::new(lane);
        if let Some(s) = &shaders {
            consumers.shaders = Box::new(s.clone());
            consumers.dispatch = Box::new(super::compute::SeamCompute::<D::Census, P, D::WhatIf>::on_device(s.clone(), store_vgprs, replay_keys));
        }
    }
    // The shader objects of the saved frame, for the dispatch and the draw lanes alike: found through the host's saved memory
    // (nothing of the frame is mapped into this process), on each frame's own blocks.
    // The host's block memory takes the same inflate (the walk's first reads of a block then inflate nothing).
    host.set_adopt_inflated(true);
    let session = if D::WhatIf::ENABLED {
        issue::Session::<D, RUN_ALL, P>::with_diagnostics_queue(
            &host, &frames, consumers, registry, P::output(&a.out), queue.as_mut(),
        )
    } else {
        issue::Session::<D, RUN_ALL, P>::with_diagnostics(&host, &frames, consumers, registry, P::output(&a.out))
    };
    drop(queue);
    host.set_adopt_inflated(false);
    let mut session = session.map_err(|e| format!("native issue: {e}"))?;
    attach_sparse_for_run_all(&mut session, &host, draws);
    if D::WhatIf::ENABLED {
        session.set_device_seal(D::WhatIf::set_device_seal(device_batch));
    }
    if !a.dump.is_empty() {
        session.set_dump(super::dump::DumpPlan { out: a.out.clone(), what: a.dump.clone(), no_all_reasons: a.no_all_reasons, raw_fp16 });
    }
    if draws && !RUN_ALL && std::env::var_os("RPERF_REPLAY_COMPARE_RGB10").as_deref() == Some(std::ffi::OsStr::new("1")) {
        session.enable_rgb10_compare();
    }
    if a.compare_gimg {
        session.set_compare(super::gimgcmp::ComparePlan { out: a.out.clone(), overlay_trace });
    }
    if a.gpu_time {
        session.set_gpu_time().map_err(|e| format!("--gpu-time: {e}"))?;
    }
    laps.lap("lanes");
    let mut load_logged = false;
    for (position, &i) in frames.iter().enumerate() {
        let frame_start = Instant::now();
        // (The reader-only pass of the replay's text writes nowhere but the host's overlay.)
        host.set_mirror(false);
        let run_t = Instant::now();
        let run = run_frame(&host, i, a.loops)?;
        let run_ms = run_t.elapsed().as_secs_f64() * 1e3;
        let text_s = frame_start.elapsed().as_secs_f64();
        // Nothing is drawn without a store (census and store input): every command stays `not_drawn_yet`.
        if draws {
            // The ranges the walk writes are noted, for the next frame's upload.
            host.set_mirror(true);
        }
        if !load_logged {
            load_logged = true;
            // The first frame's load is over (its trace read): the line before the first frame's issue.
            laps.add("first frame read pass", text_s);
            let line = save_load_line(&laps, &save);
            println!("frame {i}: {line}");
            crate::info!("NATIVE SAVE_LOAD {line}");
        }
        let issue_t = Instant::now();
        // The what-if report is written to its file as it is produced: the frame's report is never one String.
        session.set_report_spill(if <D::WhatIf as WhatIfPolicy>::ENABLED { Some(a.out.join(format!("allreasons-{i}.txt.whatif"))) } else { None });
        let native = session.frame(&host, i).map_err(|e| format!("frame {i}: native issue: {e}"));
        host.set_mirror(false);
        println!("frame {i}: the reader-only walk took {run_ms:.0} ms, the native issue {:.0} ms", issue_t.elapsed().as_secs_f64() * 1e3);
        let native = match native {
            Ok(native) => native,
            Err(cause) => {
                if <D::WhatIf as WhatIfPolicy>::ENABLED && let Some(all) = session.all_reasons() {
                    if let Err(report_error) = write_allwhy(a, &all, &frames[..position], Some((i, &cause))) {
                        return Err(format!("{cause}; aborted WhatIf report: {report_error}"));
                    }
                }
                return Err(cause);
            }
        };
        #[cfg(feature = "live5-timing")]
        if super::live5time::on() {
            let f = a.out.join(format!("live5-timing-{i}.txt"));
            std::fs::write(&f, super::live5time::report()).map_err(|e| format!("{}: {e}", f.display()))?;
        }
        // The headerless compute programs the store's forms registered this frame (CSX): proven by the executable, or unproven (run all the same).
        let census_only = {
            let now = counts_registry.headerless_counts();
            let (proven, unproven) = (now.0 - counted.0, now.1 - counted.1);
            counted = now;
            if draws { println!("frame {i}: headerless compute: registered proven={proven} unproven={unproven}"); }
            format!("{}census_only cs_pgm_registration_unproven {unproven}\n", native.census_only)
        };
        let txt = a.out.join(format!("replay-{i}.txt"));
        std::fs::write(&txt, format!("{}{}\n{}{}", run.text, native.summary, census_only, native.gpu_time)).map_err(|e| format!("{}: {e}", txt.display()))?;
        print!("{}", native.gpu_time);
        let holes_txt = a.out.join(format!("holes-{i}.txt"));
        std::fs::write(&holes_txt, &native.holes_txt).map_err(|e| format!("{}: {e}", holes_txt.display()))?;
        if let Some(allreasons) = &native.allreasons_txt {
            let path = a.out.join(format!("allreasons-{i}.txt"));
            match &native.allreasons_spill {
                None => std::fs::write(&path, allreasons).map_err(|e| format!("{}: {e}", path.display()))?,
                Some(spill) => {
                    let write = || -> std::io::Result<()> {
                        use std::io::Write as _;
                        let mut out = std::io::BufWriter::new(std::fs::File::create(&path)?);
                        out.write_all(allreasons.as_bytes())?;
                        std::io::copy(&mut std::io::BufReader::new(std::fs::File::open(spill)?), &mut out)?;
                        out.flush()
                    };
                    write().map_err(|e| format!("{}: {e}", path.display()))?;
                    // The spool is this run's own file.
                    std::fs::remove_file(spill).map_err(|e| format!("{}: {e}", spill.display()))?;
                }
            }
        }
        println!("frame {i}: census_holes {}", native.census_holes);
        for row in census_only.lines() {
            println!("frame {i}: {row}");
        }
        println!(
            "frame {i}: draws ran clean {}, ran tainted {}, refused {}; dispatches ran clean {}, ran tainted {}, refused {}",
            native.draws.done, native.draws.tainted, native.draws.refused(), native.dispatches.done, native.dispatches.tainted, native.dispatches.refused()
        );
        println!("frame {i}: memory at the frame's end: {}; {}", super::memstat::process_line(), super::memstat::report());
        println!("frame {i}: blocks inflated {} (inflate and check {:.0} ms, added up over every thread); blocks inflated again at a reset {} ({:.0} ms)", save.inflated.load(std::sync::atomic::Ordering::Relaxed), save.inflate_ns.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1e6, save.reinflated.load(std::sync::atomic::Ordering::Relaxed), save.reinflate_ns.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1e6);
        println!("frame {i}: pointer_canonical_high: {}", super::guest::take_pointer_canonical_high());
        println!("frame {i}: draw cover outcomes: {}", native.cover_census);
        println!("frame {i}: pixel input words (draw decodes): {}", native.pixel_census);
        println!("frame {i}: sampler fields the card's own filter decides, by value over the distinct S# decoded: {}", crate::gpu::native_pass::rres_sampler::take_census_line());
        let cost = super::resolve::take_stats();
        println!("frame {i}: resolver cost per frame: {} commands with GPU-written words, {} jobs, {} dispatches, {} barriers, {} bytes sent", cost.commands, cost.jobs, cost.dispatches, cost.barriers, cost.bytes);
        if a.census {
            let c = super::census::run(&save, &host, i, a.a7.as_deref())?;
            let (rows, groups) = (a.out.join(format!("census-{i}.txt")), a.out.join(format!("census-{i}-groups.txt")));
            std::fs::write(&rows, &c.rows).map_err(|e| format!("{}: {e}", rows.display()))?;
            std::fs::write(&groups, &c.groups).map_err(|e| format!("{}: {e}", groups.display()))?;
            println!("frame {i}: census wrote {} and {}", rows.display(), groups.display());
        }
        if let Some(dir) = &a.store_input {
            let text = super::storecap::run(&save, &host, i, dir, a.lax_input)?;
            let report = a.out.join(format!("store-input-{i}.txt"));
            std::fs::write(&report, &text).map_err(|e| format!("{}: {e}", report.display()))?;
            println!("frame {i}: store input wrote {}", report.display());
        }
        for p in &native.dumped {
            println!("frame {i}: dump wrote {}", p.display());
        }
        let (Some(png), Some(holes_png)) = (&native.native_png, &native.holes_png) else {
            println!("frame {i}: {}; wall {:.1} s; no native picture: the save names no display for this frame; wrote {} and {}", native.summary, frame_start.elapsed().as_secs_f64(), txt.display(), holes_txt.display());
            continue;
        };
        let (png_path, holes_png_path) = (a.out.join(format!("native-{i}.png")), a.out.join(format!("holes-{i}.png")));
        // Only the latest picture and the one before are kept.
        for p in [&png_path, &holes_png_path] {
            keep_previous(p).map_err(|e| format!("{}: {e}", p.display()))?;
        }
        std::fs::write(&png_path, png).map_err(|e| format!("{}: {e}", png_path.display()))?;
        std::fs::write(&holes_png_path, holes_png).map_err(|e| format!("{}: {e}", holes_png_path.display()))?;
        // The old core's own picture of the frame, when the save holds one: a hint for a person to look at, never a pass line.
        let old_path = save.picture_path(i);
        if let (true, Some(map)) = (old_path.exists(), &native.taint_map) {
            let made = std::fs::read(&old_path).map_err(|e| format!("{}: {e}", old_path.display())).and_then(|b| decode_png(&b)).and_then(|old| {
                if let Some(matches) = native.rgb10_readback.as_ref().and_then(|raw| raw.exact_matches(&old)) {
                    println!("frame {i}: rgb10_exact pixels={} truncate={} round={} both={}", matches.pixels, matches.truncate, matches.round, matches.both);
                }
                let new = decode_png(png)?;
                compare_sheet(&new, &old, map)
            });
            match made {
                Ok((sheet, line)) => {
                    let p = a.out.join(format!("compare-{i}.png"));
                    std::fs::write(&p, &sheet).map_err(|e| format!("{}: {e}", p.display()))?;
                    println!("frame {i}: {line}; wrote {}", p.display());
                }
                Err(e) => println!("frame {i}: no compare-{i}.png: {e}"),
            }
        }
        if let Some(s) = &shaders {
            let (built, refused, held) = s.form_counts();
            println!("frame {i}: second_forms={built} refused={refused} held_draws={held}");
            #[cfg(feature = "form-probe")]
            {
                let (dual, refused) = super::forms::probe::dual_counts();
                println!("frame {i}: form_probe dual_built={dual} dual_refused={refused:?}");
            }
        }
        for l in super::stagedecode::take_type_dim() {
            println!("frame {i}: A7 IMAGE_TYPE_DIM {l}");
        }
        let timing = stats(&run.loop_ms).map_or(String::new(), |(lo, mid, hi)| format!(" cpu_ms min={lo:.3} median={mid:.3} max={hi:.3}"));
        println!("frame {i}: {}{timing}; wall {:.1} s; wrote {}, {}, {} and {}", native.summary, frame_start.elapsed().as_secs_f64(), txt.display(), holes_txt.display(), png_path.display(), holes_png_path.display());
    }
    if let Some(all) = session.all_reasons() {
        write_allwhy(a, &all, &frames, None)?;
    }
    Ok(())
}

fn write_allwhy(a: &ReplayArgs, text: &str, frames: &[usize], abort: Option<(usize, &str)>) -> Result<(), String> {
    use std::io::{BufReader, BufWriter, Write};
    let filename = a.frame.map_or_else(|| "allwhy.txt".to_owned(), |i| format!("allwhy-{i}.txt"));
    let path = a.out.join(filename);
    let write = || -> std::io::Result<()> {
        let mut out = BufWriter::new(std::fs::File::create(&path)?);
        out.write_all(text.as_bytes())?;
        if a.what_if {
            if let Some((frame, reason)) = abort {
                writeln!(out, "whatif_session=aborted frame={frame} reason={reason:?} coverage=incomplete")?;
            } else {
                writeln!(out, "whatif_session={} completed_frames={}", if frames.is_empty() { "empty" } else { "fenced" }, frames.len())?;
            }
            for &frame in frames {
                let input = BufReader::new(std::fs::File::open(a.out.join(format!("allreasons-{frame}.txt")))?);
                copy_what_if_frame(input, &mut out, frame)?;
            }
        }
        out.flush()
    };
    write().map_err(|e| format!("{}: {e}", path.display()))?;
    print!("{text}");
    Ok(())
}

fn copy_what_if_frame(
    mut input: impl std::io::BufRead, mut out: impl std::io::Write, frame: usize,
) -> std::io::Result<()> {
    let mut line = Vec::new();
    while input.read_until(b'\n', &mut line)? != 0 {
        if line.starts_with(b"# WHATIF v1 frame=") {
            out.write_all(&line)?;
            std::io::copy(&mut input, &mut out)?;
            return Ok(());
        }
        line.clear();
    }
    Err(std::io::Error::new(std::io::ErrorKind::InvalidData, format!("frame {frame} has no WhatIf section")))
}

// ---------------------------------------------------------------------------------------------
// --native-compare
// ---------------------------------------------------------------------------------------------

/// A decoded picture: RGBA8, row after row.
pub struct Picture {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

/// Decodes a non-interlaced 8-bit RGBA or RGB PNG (all five scanline filters).
pub fn decode_png(bytes: &[u8]) -> Result<Picture, String> {
    const SIG: &[u8; 8] = b"\x89PNG\r\n\x1a\n";
    if bytes.get(..8) != Some(SIG) {
        return Err("not a PNG".into());
    }
    let (mut at, mut ihdr, mut idat, mut ended) = (8usize, None::<[u8; 13]>, Vec::new(), false);
    while at + 8 <= bytes.len() && !ended {
        let len = u32::from_be_bytes(bytes[at..at + 4].try_into().unwrap()) as usize;
        let kind = &bytes[at + 4..at + 8];
        let body = bytes.get(at + 8..at + 8 + len).ok_or("PNG chunk runs past the end of the file")?;
        match kind {
            b"IHDR" => ihdr = Some(body.try_into().map_err(|_| "bad IHDR")?),
            b"IDAT" => idat.extend_from_slice(body),
            b"IEND" => ended = true,
            _ => {}
        }
        at += 12 + len;
    }
    let h = ihdr.ok_or("PNG without IHDR")?;
    let (w, ht) = (u32::from_be_bytes(h[0..4].try_into().unwrap()), u32::from_be_bytes(h[4..8].try_into().unwrap()));
    let (depth, colour, interlace) = (h[8], h[9], h[12]);
    let bpp = match (depth, colour) {
        (8, 6) => 4usize,
        (8, 2) => 3usize,
        _ => return Err(format!("unsupported PNG (bit depth {depth}, colour type {colour}): only 8-bit RGBA and RGB")),
    };
    if interlace != 0 || w == 0 || ht == 0 || w > 16384 || ht > 16384 {
        return Err(format!("unsupported PNG ({w}x{ht}, interlace {interlace})"));
    }
    let stride = w as usize * bpp;
    let want = (stride + 1) * ht as usize;
    let raw = miniz_oxide::inflate::decompress_to_vec_zlib_with_limit(&idat, want).map_err(|e| format!("PNG data does not inflate: {e:?}"))?;
    if raw.len() != want {
        return Err(format!("PNG data is {} bytes, {want} expected", raw.len()));
    }
    let mut px = vec![0u8; stride * ht as usize];
    for y in 0..ht as usize {
        let filter = raw[y * (stride + 1)];
        let line = &raw[y * (stride + 1) + 1..(y + 1) * (stride + 1)];
        for x in 0..stride {
            let a = if x >= bpp { px[y * stride + x - bpp] as i32 } else { 0 };
            let b = if y > 0 { px[(y - 1) * stride + x] as i32 } else { 0 };
            let c = if y > 0 && x >= bpp { px[(y - 1) * stride + x - bpp] as i32 } else { 0 };
            let pred = match filter {
                0 => 0,
                1 => a,
                2 => b,
                3 => (a + b) / 2,
                4 => {
                    let p = a + b - c;
                    let (pa, pb, pc) = ((p - a).abs(), (p - b).abs(), (p - c).abs());
                    if pa <= pb && pa <= pc {
                        a
                    } else if pb <= pc {
                        b
                    } else {
                        c
                    }
                }
                f => return Err(format!("PNG scanline filter {f} does not exist")),
            };
            px[y * stride + x] = line[x].wrapping_add(pred as u8);
        }
    }
    let rgba = if bpp == 4 { px } else { px.chunks_exact(3).flat_map(|p| [p[0], p[1], p[2], 255]).collect() };
    Ok(Picture { width: w, height: ht, rgba })
}

/// A picture at half the size in each direction: each pixel the mean of its 2 x 2 block (the last row and column
/// repeat when the size is odd).
fn halve(p: &Picture) -> Picture {
    let (w, h) = (p.width.div_ceil(2), p.height.div_ceil(2));
    let mut rgba = Vec::with_capacity(w as usize * h as usize * 4);
    for y in 0..h {
        for x in 0..w {
            let mut sum = [0u32; 4];
            for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                let (sx, sy) = ((2 * x + dx).min(p.width - 1), (2 * y + dy).min(p.height - 1));
                let at = (sy as usize * p.width as usize + sx as usize) * 4;
                for c in 0..4 {
                    sum[c] += p.rgba[at + c] as u32;
                }
            }
            rgba.extend(sum.iter().map(|s| (s / 4) as u8));
        }
    }
    Picture { width: w, height: h, rgba }
}

/// `compare-<i>.png`: four panels at half size, the native picture, the old core's own, their difference (red where the
/// pictures differ, the native picture dimmed elsewhere) and the taint map (magenta where the pixel depends on tainted or
/// refused work, the native picture dimmed elsewhere); and the line that counts them. The old core's picture is a hint to
/// look at, never a pass line: native samplers use the card's own filter, so a native picture is not bit-exact to the PS5's.
pub fn compare_sheet(native: &Picture, old: &Picture, taint: &[u8]) -> Result<(Vec<u8>, String), String> {
    let n = native.width as usize * native.height as usize;
    if taint.len() != n {
        return Err(format!("the taint map has {} pixels, the native picture {n}", taint.len()));
    }
    let same_size = (native.width, native.height) == (old.width, old.height);
    let d = if same_size { Some(diff(native, old)?) } else { None };
    let dim = |p: &[u8]| [p[0] / 4, p[1] / 4, p[2] / 4, 255];
    let mut taint_px = Vec::with_capacity(n * 4);
    let mut diff_px = Vec::with_capacity(n * 4);
    let (mut tainted, mut differing, mut differing_clean) = (0u64, 0u64, 0u64);
    for (i, p) in native.rgba.chunks_exact(4).enumerate() {
        let t = taint[i] != 0;
        tainted += t as u64;
        taint_px.extend_from_slice(&if t { [200, 40, 200, 255] } else { dim(p) });
        match &d {
            Some(d) => {
                let q = &d.picture[i * 4..i * 4 + 4];
                let differs = q[1] == 0 && q[0] >= 64 && (p != &old.rgba[i * 4..i * 4 + 4]);
                if differs {
                    differing += 1;
                    differing_clean += !t as u64;
                }
                diff_px.extend_from_slice(q);
            }
            None => diff_px.extend_from_slice(&[0, 0, 0, 255]),
        }
    }
    let panels = [
        halve(native),
        halve(&if same_size { Picture { width: old.width, height: old.height, rgba: old.rgba.clone() } } else { Picture { width: native.width, height: native.height, rgba: vec![0; n * 4] } }),
        halve(&Picture { width: native.width, height: native.height, rgba: diff_px }),
        halve(&Picture { width: native.width, height: native.height, rgba: taint_px }),
    ];
    let (pw, ph) = (panels[0].width as usize, panels[0].height as usize);
    let mut sheet = vec![0u8; 2 * pw * 2 * ph * 4];
    for (k, p) in panels.iter().enumerate() {
        let (ox, oy) = ((k % 2) * pw, (k / 2) * ph);
        for y in 0..ph {
            let dst = ((oy + y) * 2 * pw + ox) * 4;
            sheet[dst..dst + pw * 4].copy_from_slice(&p.rgba[y * pw * 4..(y + 1) * pw * 4]);
        }
    }
    let pct = |a: u64, b: usize| if b == 0 { 0.0 } else { 100.0 * a as f64 / b as f64 };
    let line = if same_size {
        format!(
            "compare: differing pixels {differing} of {n} ({:.2}%), tainted pixels {tainted} ({:.2}%), differing on untainted pixels {differing_clean} ({:.2}% of the untainted {})",
            pct(differing, n), pct(tainted, n), pct(differing_clean, n - tainted as usize), n as u64 - tainted
        )
    } else {
        format!("compare: the pictures differ in size ({}x{} native, {}x{} old core): no difference map; tainted pixels {tainted} of {n} ({:.2}%)", native.width, native.height, old.width, old.height, pct(tainted, n))
    };
    Ok((crate::gpu::png::encode(2 * pw as u32, 2 * ph as u32, &sheet), line))
}

/// What two pictures differ in.
#[derive(Debug, PartialEq, Eq)]
pub struct Diff {
    pub width: u32,
    pub height: u32,
    pub differing_pixels: u64,
    pub max_channel_diff: u8,
    /// A picture of the difference (RGBA8).
    pub picture: Vec<u8>,
}

/// Compares two pictures of the same size, all four channels.
pub fn diff(a: &Picture, b: &Picture) -> Result<Diff, String> {
    if (a.width, a.height) != (b.width, b.height) {
        return Err(format!("the pictures differ in size: {}x{} and {}x{}", a.width, a.height, b.width, b.height));
    }
    let (mut n, mut max) = (0u64, 0u8);
    let mut picture = Vec::with_capacity(a.rgba.len());
    for (pa, pb) in a.rgba.chunks_exact(4).zip(b.rgba.chunks_exact(4)) {
        let d = (0..4).map(|c| pa[c].abs_diff(pb[c])).max().unwrap_or(0);
        if d == 0 {
            picture.extend_from_slice(&[pa[0] / 4, pa[1] / 4, pa[2] / 4, 255]);
        } else {
            n += 1;
            max = max.max(d);
            picture.extend_from_slice(&[(64 + d as u32 * 191 / 255) as u8, 0, 0, 255]);
        }
    }
    Ok(Diff { width: a.width, height: a.height, differing_pixels: n, max_channel_diff: max, picture })
}

pub fn compare_main(args: &[String]) -> i32 {
    match compare(args) {
        Ok(equal) => {
            if equal {
                0
            } else {
                1
            }
        }
        Err(e) => {
            eprintln!("native-compare: {e}");
            2
        }
    }
}

fn compare(args: &[String]) -> Result<bool, String> {
    let mut it = args.iter();
    let (a, b) = match (it.next(), it.next()) {
        (Some(a), Some(b)) if !a.starts_with("--") && !b.starts_with("--") => (a, b),
        _ => return Err(USAGE_COMPARE.into()),
    };
    let mut out: Option<PathBuf> = None;
    while let Some(x) = it.next() {
        match x.as_str() {
            "--out" => out = Some(PathBuf::from(it.next().ok_or_else(|| format!("--out needs a file. {USAGE_COMPARE}"))?)),
            other => return Err(format!("unknown argument {other}. {USAGE_COMPARE}")),
        }
    }
    let load = |p: &str| -> Result<Picture, String> { decode_png(&std::fs::read(Path::new(p)).map_err(|e| format!("{p}: {e}"))?).map_err(|e| format!("{p}: {e}")) };
    let d = diff(&load(a)?, &load(b)?)?;
    println!("differing_pixels {} of {} max_channel_diff {} size {}x{}", d.differing_pixels, d.width as u64 * d.height as u64, d.max_channel_diff, d.width, d.height);
    if let Some(o) = out {
        std::fs::write(&o, crate::gpu::png::encode(d.width, d.height, &d.picture)).map_err(|e| format!("{}: {e}", o.display()))?;
    }
    Ok(d.differing_pixels == 0)
}

#[cfg(test)]
#[path = "replay_sparse_parity_tests.rs"]
mod sparse_parity_tests;

#[cfg(test)]
mod tests {
    use super::super::file_host::testsave::*;
    use super::*;

    const B: u64 = 0x4_0000_0000;

    fn picture(w: u32, h: u32, f: impl Fn(u32, u32) -> [u8; 4]) -> Picture {
        let mut rgba = Vec::new();
        for y in 0..h {
            for x in 0..w {
                rgba.extend_from_slice(&f(x, y));
            }
        }
        Picture { width: w, height: h, rgba }
    }

    #[test]
    fn compare_two_tiny_images() {
        let a = picture(3, 2, |x, y| [10 * x as u8, 20 * y as u8, 30, 255]);
        let same = picture(3, 2, |x, y| [10 * x as u8, 20 * y as u8, 30, 255]);
        let d = diff(&a, &same).unwrap();
        assert_eq!((d.differing_pixels, d.max_channel_diff), (0, 0));
        // Two pixels differ: one by 5 in green, one by 200 in blue (the alpha channel counts too).
        let mut b = picture(3, 2, |x, y| [10 * x as u8, 20 * y as u8, 30, 255]);
        b.rgba[4 + 1] += 5;
        b.rgba[5 * 4 + 2] = b.rgba[5 * 4 + 2].wrapping_add(200);
        let d = diff(&a, &b).unwrap();
        assert_eq!((d.differing_pixels, d.max_channel_diff), (2, 200));
        assert_eq!(d.picture.len(), 3 * 2 * 4);
        assert_eq!(&d.picture[0..4], &[0, 0, 7, 255], "an equal pixel is the dark original");
        assert!(d.picture[4] > 64 && d.picture[20] > d.picture[4], "differing pixels are red, brighter the larger the difference");
        let mut c = picture(3, 2, |x, y| [10 * x as u8, 20 * y as u8, 30, 255]);
        c.rgba[3] = 254;
        assert_eq!(diff(&a, &c).unwrap().max_channel_diff, 1);
        assert!(diff(&a, &picture(2, 3, |_, _| [0; 4])).unwrap_err().contains("differ in size"));
    }

    #[test]
    fn png_round_trip_and_filters() {
        let p = picture(5, 4, |x, y| [x as u8 * 40, y as u8 * 60, (x * y) as u8, 255 - x as u8]);
        let back = decode_png(&crate::gpu::png::encode(5, 4, &p.rgba)).unwrap();
        assert_eq!((back.width, back.height, back.rgba.as_slice()), (5, 4, p.rgba.as_slice()));
        // A file with a Sub, an Up and a Paeth line: written by hand with the filters applied.
        let (w, h) = (3usize, 3usize);
        let mut raw = Vec::new();
        let rows: Vec<Vec<u8>> = (0..h).map(|y| (0..w * 4).map(|x| (x * 7 + y * 13 + 1) as u8).collect()).collect();
        for (y, row) in rows.iter().enumerate() {
            let filter = [1u8, 2, 4][y];
            raw.push(filter);
            for x in 0..w * 4 {
                let a = if x >= 4 { row[x - 4] as i32 } else { 0 };
                let b = if y > 0 { rows[y - 1][x] as i32 } else { 0 };
                let c = if y > 0 && x >= 4 { rows[y - 1][x - 4] as i32 } else { 0 };
                let pred = match filter {
                    1 => a,
                    2 => b,
                    _ => {
                        let q = a + b - c;
                        let (pa, pb, pc) = ((q - a).abs(), (q - b).abs(), (q - c).abs());
                        if pa <= pb && pa <= pc { a } else if pb <= pc { b } else { c }
                    }
                };
                raw.push(row[x].wrapping_sub(pred as u8));
            }
        }
        // Wrap `raw` as a PNG by taking the encoder's file and swapping its IDAT data.
        let template = crate::gpu::png::encode(3, 3, &[0u8; 36]);
        let z = miniz_oxide::deflate::compress_to_vec_zlib(&raw, 6);
        let idat_at = template.windows(4).position(|w| w == b"IDAT").unwrap();
        let old_len = u32::from_be_bytes(template[idat_at - 4..idat_at].try_into().unwrap()) as usize;
        let mut file = template[..idat_at - 4].to_vec();
        file.extend_from_slice(&(z.len() as u32).to_be_bytes());
        file.extend_from_slice(b"IDAT");
        file.extend_from_slice(&z);
        file.extend_from_slice(&[0; 4]);
        file.extend_from_slice(&template[idat_at + 4 + old_len + 4..]);
        let got = decode_png(&file).unwrap();
        let want: Vec<u8> = rows.concat();
        assert_eq!(got.rgba, want);
        assert!(decode_png(b"nope").is_err());
    }

    #[test]
    fn fixm2c_session_report_copies_the_frame_audit() {
        let strict = "# ALL REASONS frame 2\nq0 #2 strict:\"refusal\"\n";
        let what_if = "# WHATIF v1 frame=2 fence=complete\n# SEALED REPLAY frame=2 fenced=true\nseal_row=gap row=wifrange\n";
        let input = format!("{strict}{what_if}");
        let mut session = Vec::new();
        copy_what_if_frame(std::io::Cursor::new(&input), &mut session, 2).unwrap();
        assert_eq!(session, what_if.as_bytes());
        assert_eq!(copy_what_if_frame(std::io::Cursor::new(strict), &mut session, 2).unwrap_err().kind(),
            std::io::ErrorKind::InvalidData);
    }

    #[test]
    fn replay_args_omit_reports_only_for_explicit_single_frame_dumps() {
        let parse = |s: &str| parse_replay_args(&s.split_whitespace().map(str::to_owned).collect::<Vec<_>>());
        let full = "save --run-all --frame 3 --dump-image display --dump-image 10ab900000 --no-what-if";
        let mut expected = parse(full).unwrap();
        assert!(!expected.no_all_reasons);
        expected.no_all_reasons = true;
        assert_eq!(parse(&format!("{full} --no-all-reasons")).unwrap(), expected);
        for missing in ["--run-all", "--frame 3", "--dump-image display --dump-image 10ab900000", "--no-what-if"] {
            assert!(parse(&format!("{} --no-all-reasons", full.replace(missing, ""))).is_err());
        }
        assert!(parse("save --run-all --frame 3 --dump-image display --what-if --no-all-reasons").is_err());
        assert!(parse("save --frame 3 --dump-image display --no-all-reasons").is_err());
    }

    /// S3: the executable's built-in graphics programs are placed for the whole-game set only.
    #[test]
    fn csx_s3_placement_only_for_the_whole_set() {
        assert!(placement_applies(true, true));
        // Must change nothing: a per-save store (the whole form off), and a run with no shared store, place nothing.
        assert!(!placement_applies(true, false));
        assert!(!placement_applies(false, true));
        assert!(!placement_applies(false, false));
    }

    /// S3: `--game <folder>` names the game folder the whole-game set's executable is read from; absent, nothing is placed.
    #[test]
    fn csx_s3_game_folder_argument() {
        let s = |v: &[&str]| v.iter().map(|x| x.to_string()).collect::<Vec<_>>();
        let a = parse_replay_args(&s(&["save", "--run-all", "--shared", "root", "--keys", "whole", "--game", "G:/game"])).unwrap();
        assert_eq!(a.game, Some(PathBuf::from("G:/game")));
        assert_eq!(a.keys.as_deref(), Some("whole"));
        assert_eq!(parse_replay_args(&s(&["save", "--run-all", "--shared", "root", "--keys", "whole"])).unwrap().game, None);
        assert!(parse_replay_args(&s(&["save", "--game"])).is_err(), "--game needs a folder");
    }

    #[test]
    fn replay_args() {
        let s = |v: &[&str]| v.iter().map(|x| x.to_string()).collect::<Vec<_>>();
        let a = parse_replay_args(&s(&["save", "--frame", "2", "--loop", "50", "--out", "o"])).unwrap();
        assert_eq!(a, ReplayArgs { save: "save".into(), frame: Some(2), loops: 50, out: "o".into(), census: false, a7: None, store_input: None, store: None, shared: None, keys: None, game: None, run_all: false, what_if: false, no_all_reasons: false, lax_input: false, lax_store: None, lax_keys: None, dump: Vec::new(), compare_gimg: false, prt_pictures: false, gpu_time: false });
        let a = parse_replay_args(&s(&["save", "--dump-image", "display", "--dump-image", "0x2000:1@2"])).unwrap();
        assert_eq!(a.dump, vec![super::super::dump::DumpWhat::Display, super::super::dump::DumpWhat::Image { base: 0x2000, level: 1, layer: 2 }]);
        assert!(parse_replay_args(&s(&["save", "--dump-image"])).is_err());
        assert!(parse_replay_args(&s(&["save", "--dump-image", "nope"])).is_err());
        assert!(parse_replay_args(&s(&["save", "--dump-image", "display", "--census"])).is_err());
        assert!(parse_replay_args(&s(&["save", "--run-all"])).unwrap().run_all);
        assert!(parse_replay_args(&s(&["save", "--run-all"])).unwrap().what_if);
        let a = parse_replay_args(&s(&["save", "--run-all", "--no-what-if", "--prt-pictures"])).unwrap();
        assert!(!a.what_if && a.prt_pictures);
        assert!(parse_replay_args(&s(&["save", "--what-if"])).is_err());
        assert!(parse_replay_args(&s(&["save", "--what-if", "--census"])).is_err());
        assert!(parse_replay_args(&s(&["save", "--run-all", "--what-if", "--store-input", "cap"])).is_err());
        assert!(parse_replay_args(&s(&["save", "--run-all", "--what-if", "--no-what-if"])).is_err());
        assert!(parse_replay_args(&s(&["save", "--compare-gimg"])).unwrap().compare_gimg);
        assert!(parse_replay_args(&s(&["save", "--compare-gimg", "--census"])).is_err());
        assert!(parse_replay_args(&s(&["save", "--run-all", "--census"])).is_err());
        let a = parse_replay_args(&s(&["save"])).unwrap();
        assert_eq!((a.frame, a.loops), (None, 0));
        let a = parse_replay_args(&s(&["save", "--census", "--a7", "x"])).unwrap();
        assert_eq!((a.census, a.a7), (true, Some("x".into())));
        assert!(parse_replay_args(&s(&[])).is_err());
        assert!(parse_replay_args(&s(&["save", "--frame"])).is_err());
        assert!(parse_replay_args(&s(&["save", "--frame", "x"])).is_err());
        assert!(parse_replay_args(&s(&["save", "--what"])).is_err());
        let a = parse_replay_args(&s(&["save", "--shared", "auto", "--keys", "k"])).unwrap();
        assert_eq!((a.shared.as_deref(), a.keys.as_deref()), (Some("auto"), Some("k")));
        assert!(parse_replay_args(&s(&["save", "--keys", "k"])).is_err());
        assert!(parse_replay_args(&s(&["save", "--shared", "auto", "--store", "a", "--store-from", "b"])).is_err());
        // The lax store is read only under --run-all, beside the shared store; the lax capture is its own mode.
        let a = parse_replay_args(&s(&["save", "--shared", "auto", "--run-all", "--lax-store", "l", "--lax-keys", "session"])).unwrap();
        assert_eq!(a.lax_store, Some("l".into()));
        assert_eq!(a.lax_keys.as_deref(), Some("session"));
        assert!(parse_replay_args(&s(&["save", "--shared", "auto", "--run-all", "--lax-keys", "session"])).is_err());
        assert!(parse_replay_args(&s(&["save", "--shared", "auto", "--lax-store", "l"])).is_err());
        assert!(parse_replay_args(&s(&["save", "--run-all", "--lax-store", "l"])).is_err());
        let a = parse_replay_args(&s(&["save", "--frame", "1", "--lax-input", "d"])).unwrap();
        assert_eq!((a.lax_input, a.store_input), (true, Some("d".into())));
        assert!(parse_replay_args(&s(&["save", "--lax-input", "d", "--run-all"])).is_err());
    }

    #[test]
    fn stats_min_median_max() {
        assert_eq!(stats(&[]), None);
        assert_eq!(stats(&[3.0, 1.0, 2.0]), Some((1.0, 2.0, 3.0)));
        assert_eq!(stats(&[4.0, 1.0, 3.0, 2.0]), Some((1.0, 2.5, 4.0)));
    }

    #[test]
    fn a_frame_run_writes_rows_holes_and_loop_timing() {
        use crate::hle::libs::agc_cmd::op;
        let pkt = |opcode: u32, payload: &[u32]| {
            let mut v = vec![(3 << 30) | (((payload.len() as u32) - 1) << 16) | (opcode << 8)];
            v.extend_from_slice(payload);
            v
        };
        let label = B + 0x7_0000;
        let stream = pkt(op::WAIT_REG_MEM, &[(1 << 4) | 3, label as u32, (label >> 32) as u32, 1, 0xFFFF_FFFF, 10]);
        let buf = super::super::trace::SharedBuf::default();
        let w = super::super::trace::TraceWriter::with_writer(Box::new(buf.clone())).unwrap();
        w.set_active(true);
        w.record(crate::gpu::GFX, trace::KIND_SUBMISSION_START, 1, &[]);
        w.record(crate::gpu::GFX, trace::KIND_SUBMISSION_BUFFER, B + 0x10_0000, &stream);
        w.set_active(false);
        let bytes = buf.0.lock().clone();
        let dir = temp_dir("cli");
        write(&dir, "title", &[TestFrame { flip: 3, display: display(), trace: bytes, blocks: vec![(B, vec![9u8; 65536])] }], Deflate::Zlib);
        let host = Arc::new(FileHost::new(Arc::new(Save::open(&dir).unwrap()), 0).unwrap());
        let run = run_frame(&host, 0, 5).unwrap();
        assert_eq!(run.holes, 2, "the unsaved label block and regs_not_saved (an NFSAVE1 save)");
        assert!(run.text.contains("hole regs_not_saved"), "{}", run.text);
        assert_eq!(run.loop_ms.len(), 5);
        assert!(run.text.starts_with("# native-replay NFSAVE1 screen=title exe=test.exe frame=0 flip=3 display=1920x1080:"), "{}", run.text);
        assert!(run.text.contains("NFRAME READ queue=gfx"), "{}", run.text);
        assert!(run.text.contains(&format!("unsaved_read {label:#x} range")), "{}", run.text);
        assert!(run.text.contains("loop runs=5 cpu_ms_per_frame min="), "{}", run.text);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Not a check: `NFSAVE_SAMPLE_OUT=<empty dir> cargo test ... write_sample_save -- --ignored` leaves a two-frame
    /// save made by the test writer, for running `dsport --native-replay` on it by hand.
    #[test]
    #[ignore]
    fn write_sample_save() {
        use crate::hle::libs::agc_cmd::{DS_MAGIC, op, pop};
        let Some(dir) = std::env::var_os("NFSAVE_SAMPLE_OUT").map(PathBuf::from) else { return };
        std::fs::create_dir_all(&dir).unwrap();
        let pkt = |opcode: u32, payload: &[u32]| {
            let mut v = vec![(3 << 30) | (((payload.len() as u32) - 1) << 16) | (opcode << 8)];
            v.extend_from_slice(payload);
            v
        };
        let mut frames = Vec::new();
        for n in 0..2u64 {
            let (label_in, label_out) = (B + 0x1_0000 + 0x40, B + 0x3_0000);
            let mut stream = pkt(op::WAIT_REG_MEM, &[(1 << 4) | 3, label_in as u32, (label_in >> 32) as u32, 0xABCD, 0xFFFF_FFFF, 10]);
            stream.extend(pkt(op::WRITE_DATA, &[5 << 8, label_out as u32, (label_out >> 32) as u32, n as u32]));
            stream.extend(pkt(op::WAIT_REG_MEM, &[(1 << 4) | 3, (B + 0x9_0000) as u32, (B >> 32) as u32, 1, 0xFFFF_FFFF, 10]));
            stream.extend(pkt(op::NOP, &[DS_MAGIC, pop::FLIP, 1, 0, 0, 0, 0]));
            let buf = super::super::trace::SharedBuf::default();
            let w = super::super::trace::TraceWriter::with_writer(Box::new(buf.clone())).unwrap();
            w.set_active(true);
            w.record(crate::gpu::GFX, trace::KIND_SUBMISSION_START, 1, &[]);
            w.record(crate::gpu::GFX, trace::KIND_SUBMISSION_BUFFER, B + 0x10_0000, &stream);
            w.set_active(false);
            let mut block = vec![0u8; 65536];
            block[0x40..0x44].copy_from_slice(&0xABCDu32.to_le_bytes());
            let bytes = buf.0.lock().clone();
            frames.push(TestFrame { flip: 10 + n, display: super::super::file_host::Display { width: 640, height: 360, format: 0, address: 0x4_2000_0000 }, trace: bytes, blocks: vec![(B + 0x1_0000, block)] });
        }
        write(&dir, "title", &frames, Deflate::Zlib);
    }
}
