//! The title's TAA jitter (PPSA01341 01.007.000): the per-view function at eboot+0x9ed8d0
//! returns the projection's sub-pixel offset for a view. It reads the frame's copy of the
//! render settings (`[rdi+0x68]`): with `r_aaForceJitterIndex` (+0xAAC) negative it jitters
//! only while `r_aaMethod` (+0xAA0) is not Off and `r_aaEnableTemporalProjectMatrixJitter`
//! (+0xAA8) is set; its index is that forced one, else the frame counter (`[[rdi+0x10]+0x78]`),
//! modulo the phase count the caller passes (`edx`, at most 47; 0 means 47); its points are the
//! Halton (2, 3) sequence from the first point on (a 47-entry table it fills on first use at
//! eboot+0x2f35820, the first ones rounded to four decimals); the offset is
//! `(2 * point - 1) * scale` with the scale pair at `[rsi]` (clip-space units per pixel).
//!
//! A hook at the function's entry repeats that computation and keeps the camera's offset per
//! title frame (its frame counter; the other callers, with 16 phases and world-space scales,
//! are left out). Each frame's view is the one the render thread made before the frame's submit
//! (`note_submit`, at CRenderContext::SubmitAndFlip): the upscalers ask for the frame whose TAA
//! they replace by the walk's flip count (`for_flip`), which is the frame's number there.
//! `DS_JITTER_LOG=<n>` logs the first `n` calls.
//!
//! (Until 2026-12-11 the frame was taken as the oldest of the 16 kept at the first request and
//! the counters' difference held from then on: 13-15 frames off in play, so every upscaler
//! was told another frame's jitter, which only looked like two or three frames off since the
//! jitter repeats every 8 or 17 frames. Measured on the render itself, run -203706.)

use parking_lot::Mutex;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};

/// Module-relative addresses (01.007.000).
const TABLE: u64 = 0x2f35820;
const TABLE_GUARD: u64 = 0x2f35998;
const ENTRIES: u64 = 47;

/// One jittered view: the offset in pixels (x right, y as the title's clip space: up), the
/// phase index and count.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Jitter {
    pub x: f32,
    pub y: f32,
    pub index: u32,
    pub phases: u32,
    /// The scale pair the title passed (its clip-space units per pixel, diagnosis).
    pub scale: (f32, f32),
    /// The title's frame counter when the view was made.
    pub frame: u64,
    /// The view's camera (its constants, `cam_of`), None where they did not look like one.
    pub cam: Option<Cam>,
}

/// A view's camera from its per-frame constants (`[view+0x40]`, two 8 KiB blocks taking turns;
/// their layout read in the title's memory with `viewdump`): the unjittered projection at +0x0c
/// (row major for row vectors, reversed depth: 1 in its third row's last column, 0 in its
/// fourth's), the camera's right, up and back vectors and place at +0x94, near and far at +0xf4.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cam {
    pub near: f32,
    pub far: f32,
    /// The vertical field of view, radians (from the projection's y scale).
    pub fov_y: f32,
    pub pos: [f32; 3],
    /// The direction the camera looks.
    pub fwd: [f32; 3],
    /// Its right and up vectors.
    pub right: [f32; 3],
    pub up: [f32; 3],
    /// The unjittered projection (row major for row vectors, reversed depth: the view's z,
    /// forward, in w).
    pub proj: [[f32; 4]; 4],
}

/// The camera in the view constants at `vc`, if they look like one.
fn cam_of(vc: u64) -> Option<Cam> {
    if vc == 0 || !crate::mem::readable(vc, 0x100) {
        return None;
    }
    // SAFETY: readable guest memory (checked above).
    let f = |o: u64| unsafe { ((vc + o) as *const f32).read_unaligned() };
    let p = |i: u64, j: u64| f(0x0c + 4 * (4 * i + j));
    let v3 = |o: u64| [f(o), f(o + 4), f(o + 8)];
    let (right, up, back, pos) = (v3(0x94), v3(0xa0), v3(0xac), v3(0xb8));
    let (near, far) = (f(0xf4), f(0xf8));
    let unit = |v: [f32; 3]| ((v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt() - 1.0).abs() < 1e-2;
    let ok = p(2, 3) == 1.0 && p(3, 3) == 0.0 && p(0, 0) > 0.0 && p(1, 1) > 0.0 && unit(right) && unit(up) && unit(back) && near > 0.0 && far > near && pos.iter().all(|v| v.is_finite());
    let proj = [[p(0, 0), p(0, 1), p(0, 2), p(0, 3)], [p(1, 0), p(1, 1), p(1, 2), p(1, 3)], [p(2, 0), p(2, 1), p(2, 2), p(2, 3)], [p(3, 0), p(3, 1), p(3, 2), p(3, 3)]];
    ok.then(|| Cam { near, far, fov_y: 2.0 * (1.0 / p(1, 1)).atan(), pos, fwd: [-back[0], -back[1], -back[2]], right, up, proj })
}

static QUEUE: Mutex<VecDeque<Jitter>> = Mutex::new(VecDeque::new());
static CALLS: AtomicU64 = AtomicU64::new(0);

/// The camera's jitter while an upscaler of native's runs (NATIVE-UPSCALERS.md): its phase
/// count in the low 16 bits, the factor on the title's scale pair (f32 bits) above; 0 the
/// title's own (eight phases, the scale `0.5 / render size`).
static WANT: AtomicU64 = AtomicU64::new(0);

/// The most phases an upscaler's jitter is given (`set_upscaler_jitter`); past the title's
/// table's `ENTRIES`, `long_point` makes them.
const MAX_PHASES: u32 = 1024;

/// The last camera view's constants and frame (its camera read at the next frame's view).
static LAST_VIEW: Mutex<(u64, u64)> = Mutex::new((0, u64::MAX));

/// The camera's jitter from the next view on: `phases` points of the title's Halton sequence
/// (its table's 47 or, past them, `long_point`'s; at most `MAX_PHASES`) and its scale times
/// `factor`; None: the title's own.
pub fn set_upscaler_jitter(want: Option<(u32, f32)>) {
    let v = want.map_or(0, |(p, f)| p.clamp(1, MAX_PHASES) as u64 | (f.to_bits() as u64) << 32);
    if WANT.swap(v, Ordering::Relaxed) != v {
        match want {
            Some((p, f)) => crate::info!("jitter: the camera's from now on {} phases, its scale times {f}", p.clamp(1, MAX_PHASES)),
            None => crate::info!("jitter: the camera's from now on the title's own"),
        }
    }
}
static LOG_LEFT: AtomicU64 = AtomicU64::new(u64::MAX);

fn halton(mut i: u64, b: u64) -> f32 {
    let (mut f, mut r) = (1.0f64, 0.0f64);
    while i > 0 {
        f /= b as f64;
        r += f * (i % b) as f64;
        i /= b;
    }
    r as f32
}

/// The title's point `i` (0-based): its table once filled, else the same Halton point.
fn point(base: u64, i: u64) -> (f32, f32) {
    let filled = base != 0 && unsafe { ((base + TABLE_GUARD) as *const u8).read_volatile() } != 0;
    if filled {
        let p = (base + TABLE + 8 * i) as *const u32;
        let (x, y) = unsafe { (p.read_volatile(), p.add(1).read_volatile()) };
        (f32::from_bits(x), f32::from_bits(y))
    } else {
        (halton(i + 1, 2), halton(i + 1, 3))
    }
}

/// Diagnosis (`viewdump <n>`, control): the main camera's view object (rdi, its first
/// `CAMDUMP_BYTES`) written for the next `n` title frames into the run folder
/// (`viewdump-<frame>.bin`), to find its matrices (frame generation's camera constants).
static CAMDUMP_LEFT: AtomicU64 = AtomicU64::new(0);
const CAMDUMP_BYTES: usize = 0x2000;

/// Arms `viewdump` for the next `n` main-camera frames.
pub fn camdump(n: u64) {
    CAMDUMP_LEFT.store(n, Ordering::Relaxed);
    crate::info!("viewdump: the next {n} main-camera views written to the run folder");
}

fn camdump_once(rdi: u64, rsi: u64, frame: u64) {
    let left = CAMDUMP_LEFT.load(Ordering::Relaxed);
    if left == 0 || CAMDUMP_LEFT.compare_exchange(left, left - 1, Ordering::Relaxed, Ordering::Relaxed).is_err() {
        return;
    }
    let Some(dir) = crate::run_dir() else { return };
    if !crate::mem::readable(rdi, CAMDUMP_BYTES as u64) {
        crate::warn!("viewdump: view {rdi:#x} not readable");
        return;
    }
    // SAFETY: readable guest memory (checked above), copied as it is now.
    let bytes = unsafe { std::slice::from_raw_parts(rdi as *const u8, CAMDUMP_BYTES) }.to_vec();
    let path = dir.join(format!("viewdump-{frame}.bin"));
    match std::fs::write(&path, &bytes) {
        Ok(()) => crate::info!("viewdump: view {rdi:#x} (scale at {rsi:#x}) of frame {frame} written to {}", path.display()),
        Err(e) => crate::warn!("viewdump: {e}"),
    }
    // The objects its first fields point to (not its own stack frame's): `viewdump-<frame>-<field>.bin`.
    let mut followed = Vec::new();
    for off in (0..0x240usize).step_by(8) {
        let p = u64::from_le_bytes(bytes[off..off + 8].try_into().unwrap_or_default());
        if !(0x10_0000_0000..0x800_0000_0000).contains(&p) || p.abs_diff(rdi) < 0x1_0000 || !crate::mem::readable(p, CAMDUMP_BYTES as u64) {
            continue;
        }
        // SAFETY: readable guest memory (checked above).
        let t = unsafe { std::slice::from_raw_parts(p as *const u8, CAMDUMP_BYTES) }.to_vec();
        if std::fs::write(dir.join(format!("viewdump-{frame}-{off:03x}.bin")), &t).is_ok() {
            followed.push(format!("+{off:#x} -> {p:#x}"));
        }
    }
    crate::info!("viewdump: frame {frame}: followed {}", followed.join(", "));
}

/// eboot+0x9ed8d0 entry: rdi the view, rsi the scale pair, edx the phase count.
pub extern "sysv64" fn hook(regs: *const u64, _arg: u32) {
    let r = |i: usize| unsafe { *regs.add(i) };
    let (rdx, rsi, rdi) = (r(2) as u32, r(6), r(7));
    let base = crate::pcsettings::convar::base();
    let Some(j) = (unsafe { compute(base, rdi, rsi, rdx) }) else { return };
    // Only the camera's projection: a scale of half a pixel in clip space (other systems call
    // the same function with 16 phases and world-space scales).
    let main = j.scale.0 > 0.0 && j.scale.0 < 0.01 && j.scale.1 > 0.0 && j.scale.1 < 0.01;
    if !main {
        return;
    }
    // (An upscaler's phase count and range: the function's phase count register and the
    // caller's scale pair, made on its stack for this call, set before it runs.)
    let want = WANT.load(Ordering::Relaxed);
    let j = if want != 0 {
        let phases = (want & 0xffff) as u32;
        let k = f32::from_bits((want >> 32) as u32);
        let scale = (j.scale.0 * k, j.scale.1 * k);
        // SAFETY: `regs` is the trampoline's save area, which it restores rdx from; rsi points
        // at the caller's scale pair (read above).
        unsafe {
            if phases as u64 <= ENTRIES {
                *(regs as *mut u64).add(2) = phases as u64;
                let sp = rsi as *mut u32;
                sp.write_volatile(scale.0.to_bits());
                sp.add(1).write_volatile(scale.1.to_bits());
                compute(base, rdi, rsi, phases)
            } else {
                long_point(base, rdi, rsi, regs, phases, scale)
            }
        }
        .unwrap_or(j)
    } else {
        j
    };
    if CAMDUMP_LEFT.load(Ordering::Relaxed) != 0 {
        camdump_once(rdi, rsi, j.frame);
    }
    // The frame's camera for frame generation: the view constants it builds (`[rdi+0x40]`).
    if crate::gpu::upscale::framegen::ready() {
        let vc = unsafe { ((rdi + 0x40) as *const u64).read_volatile() };
        crate::gpu::upscale::framegen::note_camera(j.frame, vc);
    }
    // (The view's camera: its constants read at the next frame's call, when they are written
    // whole; the frame before's taken now.)
    let vc = unsafe { ((rdi + 0x40) as *const u64).read_volatile() };
    let mut q = QUEUE.lock();
    // (One camera view a frame: a second call in the same frame replaces the first.)
    if q.back().is_some_and(|l| l.frame == j.frame) {
        q.pop_back();
    }
    let (prev_vc, prev_frame) = *LAST_VIEW.lock();
    if prev_frame != j.frame {
        if let Some(e) = q.iter_mut().rev().find(|e| e.frame == prev_frame) {
            e.cam = cam_of(prev_vc);
        }
    }
    *LAST_VIEW.lock() = (vc, j.frame);
    q.push_back(j);
    while q.len() > KEPT {
        q.pop_front();
    }
    drop(q);
    let n = CALLS.fetch_add(1, Ordering::Relaxed);
    let mut left = LOG_LEFT.load(Ordering::Relaxed);
    if left == u64::MAX {
        left = std::env::var("DS_JITTER_LOG").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0);
        LOG_LEFT.store(left, Ordering::Relaxed);
    }
    if left > 0 {
        LOG_LEFT.store(left - 1, Ordering::Relaxed);
        let caller = unsafe { *(r(4) as *const u64) };
        crate::info!("jitter: call {n} from eboot+{:#x}: index {} of {} -> {:+.4}, {:+.4} px (scale {:.6}, {:.6})", caller.wrapping_sub(base), j.index, j.phases, j.x, j.y, j.scale.0, j.scale.1);
    }
}

/// More phases than the title's table holds (`ENTRIES`): the frame's point of an `n`-point
/// Halton(2, 3) sequence at `scale`, made by the title's function itself, which returns
/// `(2 * point - 1) * scale` for the point at its index modulo the phase count it is given: a
/// phase count that lands on a slot of its table away from the pixel's centre on both axes
/// (rdx), and the scale pair that turns that slot's offset into the wanted one (the caller's
/// pair, made for this call). Nothing shared is written (the table serves other callers).
/// None (the title's own jitter left as it was) where no slot fits.
unsafe fn long_point(base: u64, rdi: u64, rsi: u64, regs: *const u64, n: u32, scale: (f32, f32)) -> Option<Jitter> {
    unsafe {
        // (The view's checks and frame as the function's own: `compute` at the table's size.)
        let j = compute(base, rdi, rsi, ENTRIES as u32)?;
        let settings = ((rdi + 0x68) as *const u64).read_volatile();
        let forced = ((settings + 0xaac) as *const i32).read_volatile();
        let index = if forced >= 0 { forced as u64 } else { j.frame };
        let i = index % n as u64;
        let (px, py) = (halton(i + 1, 2), halton(i + 1, 3));
        let (pg, fx, fy) = (2..=ENTRIES).rev().find_map(|pg| {
            let (tx, ty) = point(base, index % pg);
            let (fx, fy) = (2.0 * tx - 1.0, 2.0 * ty - 1.0);
            (fx.abs() >= 0.25 && fy.abs() >= 0.25).then_some((pg, fx, fy))
        })?;
        *(regs as *mut u64).add(2) = pg;
        let sp = rsi as *mut u32;
        sp.write_volatile(((2.0 * px - 1.0) * scale.0 / fx).to_bits());
        sp.add(1).write_volatile(((2.0 * py - 1.0) * scale.1 / fy).to_bits());
        Some(Jitter { x: px - 0.5, y: py - 0.5, index: i as u32, phases: n, scale, frame: j.frame, cam: None })
    }
}

/// The function's result for these arguments, in pixels; None where it returns no jitter.
unsafe fn compute(base: u64, rdi: u64, rsi: u64, edx: u32) -> Option<Jitter> {
    unsafe {
        let settings = ((rdi + 0x68) as *const u64).read_volatile();
        if settings == 0 {
            return None;
        }
        let forced = ((settings + 0xaac) as *const i32).read_volatile();
        if forced < 0 {
            let aa = ((settings + 0xaa0) as *const i32).read_volatile();
            let on = ((settings + 0xaa8) as *const u8).read_volatile();
            if aa == 0 || on != 1 {
                return None;
            }
        }
        let phases = if edx == 0 { ENTRIES } else { (edx as u64).min(ENTRIES) };
        let frame_obj = ((rdi + 0x10) as *const u64).read_volatile();
        if frame_obj == 0 {
            return None;
        }
        let frame = ((frame_obj + 0x78) as *const u32).read_volatile() as u64;
        let index = if forced >= 0 { forced as u64 } else { frame };
        let i = index % phases;
        let (px, py) = point(base, i);
        let (sx, sy) = (f32::from_bits((rsi as *const u32).read_volatile()), f32::from_bits(((rsi + 4) as *const u32).read_volatile()));
        // Clip space spans 2 units over the image: with the scale a pixel's width in clip
        // space halved (1 / size), the offset in pixels is (2p - 1) / 2 (the logged scale tells).
        Some(Jitter { x: px - 0.5, y: py - 0.5, index: i as u32, phases: phases as u32, scale: (sx, sy), frame, cam: None })
    }
}

/// Views kept (the walk is a frame or two behind the title's views in play, longer after a
/// stall).
const KEPT: usize = 64;

/// Each submitted frame's view: the title's number for the frame at its submit and the counter
/// of the newest view made since the submit before (`note_submit`).
static BY_SUBMIT: Mutex<VecDeque<(u32, u64)>> = Mutex::new(VecDeque::new());
/// A view's counter less its frame's number at the submit (i64::MIN: none paired yet; 1 in
/// play): the frame's view where its submit paired none.
static COUNTER_LESS_FRAME: std::sync::atomic::AtomicI64 = std::sync::atomic::AtomicI64::new(i64::MIN);

/// The jitter of the frame whose TAA is recorded after `flips` of the walk's flips (None: no
/// view kept for it, as with the title's TAA off). The walk's flip count during a frame is the
/// title's number for it plus `framegen::walk_less_title` less one (that one counts the flip
/// that ends it): its view the one paired at its submit, else the one whose counter is the
/// frame's number plus the difference the submits showed.
pub fn for_flip(flips: u64) -> Option<Jitter> {
    let k = crate::native_rt::framegen::walk_less_title().unwrap_or(1);
    let e = (flips + 1).wrapping_sub(k) as u32;
    let paired = BY_SUBMIT.lock().iter().rev().find(|p| p.0 == e).map(|p| p.1);
    let want = paired.or_else(|| {
        let d = COUNTER_LESS_FRAME.load(Ordering::Relaxed);
        (d != i64::MIN).then(|| (e as i64 + d) as u64)
    })?;
    let q = QUEUE.lock();
    let j = q.iter().rev().find(|j| j.frame == want).copied();
    if j.is_none() {
        static SAID: AtomicU64 = AtomicU64::new(0);
        if SAID.fetch_add(1, Ordering::Relaxed) < 4 {
            crate::warn!("jitter: no view kept for frame {e} (its counter {want}, {}): the upscalers without its jitter", if paired.is_some() { "paired at its submit" } else { "not paired" });
        }
    }
    j
}

/// `jitterpairs <n>` (control): the title's next n submits logged (`note_submit`).
static PAIRLOG_LEFT: AtomicU64 = AtomicU64::new(0);
/// The views made by the last submit (`CALLS` then).
static SUBMIT_SEEN: Mutex<(u64,)> = Mutex::new((0,));

pub fn pairlog(n: u64) {
    PAIRLOG_LEFT.store(n, Ordering::Relaxed);
}

/// The title's submit of its frame `e` (CRenderContext::SubmitAndFlip's entry, the render
/// thread): paired with the newest camera view made since the submit before. The render thread
/// makes a frame's view before its submit: one view a submit, its counter the frame's number
/// plus one, in each of 80 submits logged standing, turning and with frame generation (run
/// -205943), and the render's own shift between frames follows that view's jitter (run -205259).
/// Logged while `jitterpairs` lasts; a change of the counter's difference said.
pub fn note_submit(e: u32) {
    let mut s = SUBMIT_SEEN.lock();
    let calls = CALLS.load(Ordering::Relaxed);
    let since: Vec<u64> = {
        let q = QUEUE.lock();
        let n = calls.saturating_sub(s.0) as usize;
        q.iter().rev().take(n).rev().map(|j| j.frame).collect()
    };
    s.0 = calls;
    drop(s);
    if let Some(&c) = since.last() {
        let mut b = BY_SUBMIT.lock();
        b.push_back((e, c));
        while b.len() > KEPT {
            b.pop_front();
        }
        drop(b);
        let d = c as i64 - e as i64;
        let was = COUNTER_LESS_FRAME.swap(d, Ordering::Relaxed);
        if was != d {
            static N: AtomicU64 = AtomicU64::new(0);
            if N.fetch_add(1, Ordering::Relaxed) < 8 {
                crate::info!("jitter: a frame's view counts its frame's number {d:+} (frame {e}, its view {c}; was {})", if was == i64::MIN { "not known".to_string() } else { format!("{was:+}") });
            }
        }
    }
    let left = PAIRLOG_LEFT.load(Ordering::Relaxed);
    if left == 0 || PAIRLOG_LEFT.compare_exchange(left, left - 1, Ordering::Relaxed, Ordering::Relaxed).is_err() {
        return;
    }
    let list: Vec<String> = since.iter().map(|&f| format!("counter {f} ({:+})", f as i64 - e as i64)).collect();
    crate::info!("jitter pairs: the title submits its frame {e} ({:.3} ms): views since the submit before: {}", crate::log::elapsed_ms(), if list.is_empty() { "none".to_string() } else { list.join("; ") });
}

/// Views jittered so far (diagnosis).
pub fn calls() -> u64 {
    CALLS.load(Ordering::Relaxed)
}
