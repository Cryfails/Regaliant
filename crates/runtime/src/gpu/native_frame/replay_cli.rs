//! `dsport --native-replay` and `dsport --native-compare`: the no-game side of the saved-frame tool.
//!
//! ```text
//! dsport --native-replay <save dir> [--frame i] [--loop n] [--out <dir>]
//! dsport --native-compare <a.png> <b.png> [--out diff.png]
//! ```
//!
//! `--native-replay` reads an NFSAVE1 or NFSAVE2 save (`file_host.rs`) and runs the native reader over each frame's
//! `cmd-<i>.nftrace` on the file host, with Vulkan up headless (`vk::init`, no window). It writes to the out folder
//! (default `native-replay-out` in the current folder) `replay-<i>.txt` (the reader's rows, its stops, the hole
//! list and the timing) and `native-<i>.png` (an offscreen image of the display size in meta.txt; until native
//! draws, that is the native clear, which is the right picture for now). With `--loop n` the frame is read again n
//! times more and the CPU time per run (reset, placing the commands, reading and issuing; no Vulkan, no PNG) is
//! reported as min, median and max: the speed floor, with everything warm. Nothing outside the out folder is
//! written; the save is only read. Exit: 0 done, 2 a save, usage or Vulkan error.
//!
//! `--native-compare` counts the pixels two PNGs differ in, the largest channel difference, and writes a diff
//! picture (equal pixels dark, differing pixels red, brighter the larger the difference). Exit: 0 equal, 1 differ,
//! 2 not comparable. It is the only automatic check: native against the last accepted native picture.

use super::file_host::{FileHost, Save};
use super::offscreen::Offscreen;
use super::trace;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

const USAGE_REPLAY: &str = "usage: dsport --native-replay <save dir> [--frame i] [--loop n] [--out <dir>] [--census [--a7 <folder>]]";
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
}

pub fn parse_replay_args(args: &[String]) -> Result<ReplayArgs, String> {
    let mut it = args.iter();
    let save = PathBuf::from(it.next().filter(|a| !a.starts_with("--")).ok_or(USAGE_REPLAY)?);
    let (mut frame, mut loops, mut out) = (None, 0usize, PathBuf::from("native-replay-out"));
    let (mut census, mut a7) = (false, None);
    while let Some(a) = it.next() {
        let mut value = |what: &str| it.next().cloned().ok_or_else(|| format!("{a} needs {what}. {USAGE_REPLAY}"));
        match a.as_str() {
            "--frame" => frame = Some(value("a frame number")?.parse().map_err(|_| format!("--frame needs a number. {USAGE_REPLAY}"))?),
            "--loop" => loops = value("a count")?.parse().map_err(|_| format!("--loop needs a number. {USAGE_REPLAY}"))?,
            "--out" => out = PathBuf::from(value("a folder")?),
            "--census" => census = true,
            "--a7" => a7 = Some(PathBuf::from(value("a folder")?)),
            other => return Err(format!("unknown argument {other}. {USAGE_REPLAY}")),
        }
    }
    Ok(ReplayArgs { save, frame, loops, out, census, a7 })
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
    let path = save.trace_path(i);
    // PRIVATE rdcost: the one-time costs before the loop (file read, trace parse, register seeds).
    let t_read = Instant::now();
    let bytes = std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let read_ms = t_read.elapsed().as_secs_f64() * 1e3;
    let t_parse = Instant::now();
    let records = trace::parse(&bytes).map_err(|e| format!("{}: {e}", path.display()))?;
    let parse_ms = t_parse.elapsed().as_secs_f64() * 1e3;
    // Each queue starts from the registers the old core had at the frame's start; an NFSAVE1 save has none (a named hole).
    let t_regs = Instant::now();
    let seeds = save.regs(i)?;
    let regs_ms = t_regs.elapsed().as_secs_f64() * 1e3;
    // RDCOST=1: timers on the file host runs. RDCOST=2: plain file host runs, then the same frame on the direct host.
    let mode = std::env::var("RDCOST").ok().and_then(|v| v.trim().parse::<u32>().ok()).unwrap_or(0);
    let rd = mode == 1;
    super::rdcost::ON.store(false, std::sync::atomic::Ordering::Relaxed);
    let cal = if mode >= 1 { super::rdcost::calibrate() } else { (0.0, 0.0) };
    super::rdcost::ON.store(rd, std::sync::atomic::Ordering::Relaxed);
    super::rdcost::TRACK.store(mode == 2, std::sync::atomic::Ordering::Relaxed);
    // Per timed run: (ticks per bucket, entries per bucket, child entries per bucket, ticks per ms of that run).
    let mut rd_runs: Vec<RdRun> = Vec::new();
    let one = |host: &Arc<FileHost>| -> Result<trace::ReplayReport, String> {
        host.reset(i)?;
        Ok(trace::replay_on(&records, host.clone(), &|a, w| host.put(a, w), seeds.as_deref().unwrap_or(&[])))
    };
    let t = Instant::now();
    super::rdcost::start();
    let k0 = super::rdcost::now();
    let report = one(host)?;
    let k1 = super::rdcost::now();
    let cold_ms = t.elapsed().as_secs_f64() * 1e3;
    let cold_rd = { let (a, b, c) = super::rdcost::stop(); (a, b, c, (k1 - k0) as f64 / cold_ms) };
    super::rdcost::TRACK.store(false, std::sync::atomic::Ordering::Relaxed);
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
    // PRIVATE rdcost: the `loops` runs are plain (timers off); RDCOST=1 adds `loops` timed runs between them (plain and
    // timed alternate, so the machine's load falls on both alike).
    let step = 1 + rd as usize;
    for n in 0..loops * step {
        let timed_run = rd && n % 2 == 1;
        super::rdcost::ON.store(timed_run, std::sync::atomic::Ordering::Relaxed);
        let t = Instant::now();
        super::rdcost::start();
        let k0 = super::rdcost::now();
        let again = one(host)?;
        let k1 = super::rdcost::now();
        let ms = t.elapsed().as_secs_f64() * 1e3;
        let (a, b, c) = super::rdcost::stop();
        if !timed_run {
            loop_ms.push(ms);
        } else {
            rd_runs.push((a, b, c, (k1 - k0) as f64 / ms));
        }
        let (a, b) = (again.queue("gfx").map(|q| q.counts), report.queue("gfx").map(|q| q.counts));
        if a.map(|c| (c.packets, c.draws, c.dispatches, c.waits, c.labels, c.flips)) != b.map(|c| (c.packets, c.draws, c.dispatches, c.waits, c.labels, c.flips)) || host.holes().len() != holes.len() {
            return Err(format!("frame {i}: a repeated run counted differently from the first (the replay is not repeatable)"));
        }
    }
    if let Some((min, median, max)) = stats(&loop_ms) {
        text.push_str(&format!("loop runs={} cpu_ms_per_frame min={min:.3} median={median:.3} max={max:.3} (read and issue, everything warm; a floor, not play speed)\n", loop_ms.len()));
    }
    text.push_str(&format!("rdcost once trace_read_ms={read_ms:.3} trace_parse_ms={parse_ms:.3} regs_read_ms={regs_ms:.3} records={} trace_bytes={}
", records.len(), bytes.len()));
    if rd {
        super::rdcost::ON.store(false, std::sync::atomic::Ordering::Relaxed);
        let plain = stats(&loop_ms).map_or(0.0, |s| s.1);
        let k = rdcost_scale(&rd_runs, cal, plain);
        text.push_str(&rdcost_table(&[cold_rd], cal, k, "cold"));
        text.push_str(&rdcost_table(&rd_runs, cal, k, "loop"));
    }
    if mode == 2 {
        text.push_str(&rdcost_direct(host, i, &records, seeds.as_deref().unwrap_or(&[]), &report, loops, cal)?);
    }
    Ok(FrameRun { text, holes: holes.len() + regs_hole as usize, loop_ms })
}

/// PRIVATE rdcost: the frame on the direct host (the touched blocks at their guest addresses, read by pointer):
/// `loops` plain runs (median), then `loops` runs with the timers (table). Every run must count as the file host run did.
fn rdcost_direct(host: &Arc<FileHost>, i: usize, records: &[trace::Record], seeds: &[(u32, super::savefmt::RegSeed)], want: &trace::ReplayReport, loops: usize, cal: (f64, f64)) -> Result<String, String> {
    use super::rdcost::{self, DirectHost};
    use std::sync::atomic::Ordering;
    let save = host.save().clone();
    let flip = match save.meta.display[i] {
        Some(d) => Ok(super::effects::FlipInfo { display_ordinal: save.meta.flip[i], address: d.address, width: d.width, height: d.height, pitch: 0, pixel_format: d.format }),
        None => Err(super::file_host::ERR_NO_DISPLAY),
    };
    let direct = Arc::new(DirectHost::new(host.rdcost_image(), flip)?);
    let same = |r: &trace::ReplayReport| -> Vec<String> {
        r.rows().iter().map(|l| l.split(' ').filter(|w| !w.starts_with("ms_per_flip=") && !w.starts_with("wait_ms=")).collect::<Vec<_>>().join(" ")).collect()
    };
    let want_rows = same(want);
    let mut plain = Vec::new();
    let mut timed = Vec::new();
    let mut busy: std::collections::BTreeMap<String, Vec<f64>> = Default::default();
    let mut proto: [Vec<f64>; 3] = Default::default();
    // (Round robin: each round runs every pass once, so the machine's load falls on all passes alike.)
    for _ in 0..loops {
        for pass in 0..5 {
            direct.restore();
            rdcost::ON.store(pass == 1, Ordering::Relaxed);
            rdcost::PROTO.store(if pass >= 2 { pass as u32 - 1 } else { 0 }, Ordering::Relaxed);
            let t = Instant::now();
            rdcost::start();
            let k0 = rdcost::now();
            let dput = direct.clone();
            let r = trace::replay_on(records, direct.clone(), &move |a, w| dput.put(a, w), seeds);
            let k1 = rdcost::now();
            let ms = t.elapsed().as_secs_f64() * 1e3;
            let (a, b, c) = rdcost::stop();
            rdcost::ON.store(false, Ordering::Relaxed);
            rdcost::PROTO.store(0, Ordering::Relaxed);
            if same(&r) != want_rows {
                return Err(format!("frame {i}: the direct host run counted differently from the file host run"));
            }
            if pass == 0 {
                for q in &r.queues {
                    busy.entry(q.queue.clone()).or_default().push(q.counts.busy_ns as f64 / 1e6);
                }
                plain.push(ms);
            } else if pass == 1 {
                timed.push((a, b, c, (k1 - k0) as f64 / ms));
            } else {
                proto[pass - 2].push(ms);
            }
        }
    }
    let mut out = String::new();
    if let Some((lo, mid, hi)) = stats(&plain) {
        out.push_str(&format!("rdcost direct blocks={} runs={} cpu_ms_per_frame min={lo:.3} median={mid:.3} max={hi:.3} (same rows as the file host run)
", direct.blocks(), plain.len()));
    }
    for (b, v) in proto.iter().enumerate() {
        if let Some((lo, mid, hi)) = stats(v) {
            let what = ["pairs as one table", "command dwords by pointer", "both"][b];
            out.push_str(&format!("rdcost direct proto={} ({what}) runs={} cpu_ms_per_frame min={lo:.3} median={mid:.3} max={hi:.3} (same rows)
", b + 1, v.len()));
        }
    }
    for (q, v) in &busy {
        if let Some((lo, mid, hi)) = stats(v) {
            out.push_str(&format!("rdcost direct queue={q} busy_ms median={mid:.3} min={lo:.3} max={hi:.3}
"));
        }
    }
    let k = rdcost_scale(&timed, cal, stats(&plain).map_or(0.0, |s| s.1));
    out.push_str(&rdcost_table(&timed, cal, k, "direct"));
    Ok(out)
}

type RdRun = ([u64; super::rdcost::N], [u64; super::rdcost::N], [u64; super::rdcost::N], f64);

fn rd_med(mut v: Vec<f64>) -> (f64, f64, f64) {
    v.sort_by(|a, b| a.total_cmp(b));
    let m = if v.len() % 2 == 1 { v[v.len() / 2] } else { (v[v.len() / 2 - 1] + v[v.len() / 2]) / 2.0 };
    (m, v[0], v[v.len() - 1])
}

/// The timers' cost units of bucket `b` in a run (ticks at the calibrated cost): its entries and the entries made inside it.
fn rd_units(r: &RdRun, b: usize, cal: (f64, f64)) -> f64 {
    if (super::rdcost::C_PAIRS..=super::rdcost::C_PACKETS).contains(&b) {
        return 0.0;
    }
    r.1[b] as f64 * cal.0 + r.2[b] as f64 * cal.1
}

/// PRIVATE rdcost: the scale on the calibrated timer cost that makes the timed runs' median total equal the plain
/// runs' median (the timers' real cost in this code, measured; the calibration loop's cost is only the shape).
fn rdcost_scale(runs: &[RdRun], cal: (f64, f64), plain_ms: f64) -> f64 {
    use super::rdcost::N;
    if runs.is_empty() || plain_ms <= 0.0 {
        return 1.0;
    }
    let raw = rd_med(runs.iter().map(|r| r.0.iter().sum::<u64>() as f64 / r.3).collect()).0;
    let units = rd_med(runs.iter().map(|r| (0..N).map(|b| rd_units(r, b, cal)).sum::<f64>() / r.3).collect()).0;
    ((raw - plain_ms) / units.max(1e-9)).max(0.0)
}

/// PRIVATE rdcost: per bucket, the median (min, max) over the runs of its own time, less the timers' cost (calibrated
/// shape times the measured scale `k`).
fn rdcost_table(runs: &[RdRun], cal: (f64, f64), k: f64, tag: &str) -> String {
    use super::rdcost::{N, NAMES};
    if runs.is_empty() {
        return String::new();
    }
    let net = |r: &RdRun, b: usize| -> f64 { ((r.0[b] as f64 - k * rd_units(r, b, cal)).max(0.0)) / r.3 };
    let raw_total = rd_med(runs.iter().map(|r| r.0.iter().sum::<u64>() as f64 / r.3).collect());
    let net_total = rd_med(runs.iter().map(|r| (0..N).map(|b| net(r, b)).sum::<f64>()).collect());
    let entries: u64 = (0..N).filter(|b| !(super::rdcost::C_PAIRS..=super::rdcost::C_PACKETS).contains(b)).map(|b| runs[0].1[b]).sum();
    let mut out = format!(
        "rdcost {tag} runs={} cal_ticks_per_entry inner={:.1} outer={:.1} scale={k:.3} ticks_per_ms={:.0} raw_total_ms={:.3} net_total_ms={:.3} (min {:.3} max {:.3}) timer_entries_per_run={entries}
",
        runs.len(), cal.0, cal.1, runs[0].3, raw_total.0, net_total.0, net_total.1, net_total.2
    );
    for b in 0..N - 2 {
        if (super::rdcost::C_PAIRS..=super::rdcost::C_PACKETS).contains(&b) {
            out.push_str(&format!("rdcost {tag} {}={}
", NAMES[b], runs[0].1[b]));
            continue;
        }
        let (m, lo, hi) = rd_med(runs.iter().map(|r| net(r, b)).collect());
        let raw = rd_med(runs.iter().map(|r| r.0[b] as f64 / r.3).collect()).0;
        out.push_str(&format!(
            "rdcost {tag} bucket={:<48} net_ms={m:8.3} min={lo:8.3} max={hi:8.3} share={:5.1}% raw_ms={raw:8.3} entries={}
",
            NAMES[b], 100.0 * m / net_total.0.max(1e-9), runs[0].1[b]
        ));
    }
    out
}

/// The command line's run. Returns the exit code.
pub fn replay_main(args: &[String]) -> i32 {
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
    let save = Arc::new(Save::open(&a.save)?);
    let frames: Vec<usize> = match a.frame {
        Some(i) if i < save.meta.frames => vec![i],
        Some(i) => return Err(format!("frame {i} is not in this save ({} frames)", save.meta.frames)),
        // The census maps one frame's blocks into this process: one frame (the first unless `--frame` names one).
        None if a.census => vec![0],
        None => (0..save.meta.frames).collect(),
    };
    std::fs::create_dir_all(&a.out).map_err(|e| format!("{}: {e}", a.out.display()))?;
    crate::gpu::vk::init().map_err(|e| format!("Vulkan: {e}"))?;
    let host = Arc::new(FileHost::new(save.clone(), frames[0])?);
    let mut shot: Option<Offscreen> = None;
    for &i in &frames {
        let run = run_frame(&host, i, a.loops)?;
        let txt = a.out.join(format!("replay-{i}.txt"));
        std::fs::write(&txt, &run.text).map_err(|e| format!("{}: {e}", txt.display()))?;
        if a.census {
            let c = super::census::run(&save, &host, i, a.a7.as_deref())?;
            let (rows, groups) = (a.out.join(format!("census-{i}.txt")), a.out.join(format!("census-{i}-groups.txt")));
            std::fs::write(&rows, &c.rows).map_err(|e| format!("{}: {e}", rows.display()))?;
            std::fs::write(&groups, &c.groups).map_err(|e| format!("{}: {e}", groups.display()))?;
            println!("frame {i}: census wrote {} and {}", rows.display(), groups.display());
        }
        let Some(d) = save.meta.display[i] else {
            println!("frame {i}: holes {}; no native picture: the save names no display for this frame; wrote {}", run.holes, txt.display());
            continue;
        };
        if shot.as_ref().is_none_or(|s| (s.width, s.height) != (d.width, d.height)) {
            shot = None;
            shot = Some(Offscreen::new(d.width, d.height).map_err(|e| format!("frame {i}: offscreen image: {e}"))?);
        }
        let rgba = shot.as_mut().unwrap().clear_and_read(save.meta.flip[i]).map_err(|e| format!("frame {i}: {e}"))?;
        let png = a.out.join(format!("native-{i}.png"));
        std::fs::write(&png, crate::gpu::png::encode(d.width, d.height, &rgba)).map_err(|e| format!("{}: {e}", png.display()))?;
        let timing = stats(&run.loop_ms).map_or(String::new(), |(lo, mid, hi)| format!(" cpu_ms min={lo:.3} median={mid:.3} max={hi:.3}"));
        println!("frame {i}: holes {}{timing}; wrote {} and {}", run.holes, txt.display(), png.display());
    }
    Ok(())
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
    fn replay_args() {
        let s = |v: &[&str]| v.iter().map(|x| x.to_string()).collect::<Vec<_>>();
        let a = parse_replay_args(&s(&["save", "--frame", "2", "--loop", "50", "--out", "o"])).unwrap();
        assert_eq!(a, ReplayArgs { save: "save".into(), frame: Some(2), loops: 50, out: "o".into(), census: false, a7: None });
        let a = parse_replay_args(&s(&["save"])).unwrap();
        assert_eq!((a.frame, a.loops), (None, 0));
        let a = parse_replay_args(&s(&["save", "--census", "--a7", "x"])).unwrap();
        assert_eq!((a.census, a.a7), (true, Some("x".into())));
        assert!(parse_replay_args(&s(&[])).is_err());
        assert!(parse_replay_args(&s(&["save", "--frame"])).is_err());
        assert!(parse_replay_args(&s(&["save", "--frame", "x"])).is_err());
        assert!(parse_replay_args(&s(&["save", "--what"])).is_err());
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
