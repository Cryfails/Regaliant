//! The native renderer's picture in the window (`DS_NATIVE_PRESENT=1`, with
//! the executor drawing every frame, `DS_NATIVE_EXEC_CONTINUOUS=1`): at each
//! flip the executor reads its own image of the flipped display buffer back
//! as BGRA8 (`images::Reg::picture_at`) and the window shows that instead of
//! the translated renderer's (`videoout::present_buffer`). Its first form
//! (NATIVE-DESIGN.md 7h): through host memory, ~33 MB a frame at 4K; memory
//! shared between the two devices comes later.
//!
//! While the executor's pictures come (one within `FRESH`), only they are
//! shown, the window keeping the last one when no newer has come; before the
//! first, and while it sits out frames, the translated renderer's are.

use parking_lot::Mutex;
use std::sync::OnceLock;
use std::time::{Duration, Instant};

/// How long after the executor's last picture the window still waits for
/// its next instead of showing the translated renderer's (a check holds the
/// title for ~3-5 s, the executor's next picture coming after it: at 2 s the
/// window showed the translated renderer's picture at each).
const FRESH: Duration = Duration::from_secs(10);

pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_PRESENT").ok().as_deref() == Some("1"))
}

/// A picture of the executor's, for the display buffer at `addr`.
pub struct Picture {
    pub addr: u64,
    pub width: u32,
    pub height: u32,
    pub bgra: Vec<u8>,
}

struct Slot {
    /// The newest picture of each display buffer not yet shown.
    newest: Vec<Picture>,
    last: Option<Instant>,
    published: u64,
    shown: u64,
    /// A shot (`shot <name>` while the pictures come): the next picture shown
    /// written there as PNG, what the window shows from then (headless runs
    /// show it on a hidden 64x64 image, `wshot` needs a window).
    shot: Option<std::path::PathBuf>,
}

static SLOT: Mutex<Slot> = Mutex::new(Slot { newest: Vec::new(), last: None, published: 0, shown: 0, shot: None });

/// A shot of the next native picture shown, to `path` (beside the
/// translated renderer's of the same flip, `videoout::maybe_screenshot`).
pub fn request_shot(path: std::path::PathBuf) {
    SLOT.lock().shot = Some(path);
}

fn write_shot(path: std::path::PathBuf, p: &Picture) {
    let (w, h) = (p.width, p.height);
    let mut rgba = p.bgra.clone();
    let _ = std::thread::Builder::new().name("native-shot".into()).spawn(move || {
        for c in rgba.chunks_exact_mut(4) {
            c.swap(0, 2);
        }
        match std::fs::write(&path, crate::gpu::png::encode(w, h, &rgba)) {
            Ok(()) => crate::info!("native present: shot of the native picture shown: {}", path.display()),
            Err(e) => crate::warn!("native present: shot {} unavailable: {e}", path.display()),
        }
    });
}

/// The executor's picture of a flipped display buffer (replacing an older
/// one of that buffer not yet shown).
pub fn publish(p: Picture) {
    let mut s = SLOT.lock();
    s.newest.retain(|x| x.addr != p.addr);
    s.newest.push(p);
    s.last = Some(Instant::now());
    s.published += 1;
    if s.published == 1 {
        crate::info!("native present: the executor's first picture; from now the window shows its pictures");
    }
    if s.published % 120 == 1 {
        // (A sample of every 1021st pixel: the picture's mean and spread, a flat one standing out.)
        let px: Vec<u32> = s.newest.last().map(|p| p.bgra.chunks_exact(4).step_by(1021).map(|c| c[0] as u32 + c[1] as u32 + c[2] as u32).collect()).unwrap_or_default();
        let mean = px.iter().map(|&v| v as f64).sum::<f64>() / px.len().max(1) as f64 / 3.0;
        let var = px.iter().map(|&v| (v as f64 / 3.0 - mean).powi(2)).sum::<f64>() / px.len().max(1) as f64;
        crate::info!("native present: picture {} (buffer {:#x}): mean {mean:.1}/255, deviation {:.1}", s.published, s.newest.last().map(|p| p.addr).unwrap_or(0), var.sqrt());
    }
}

/// What the window shows for the display buffer at `addr`: `Some(Some(p))`
/// the executor's newest picture of it, `Some(None)` nothing new (the window
/// keeps the last), `None` the translated renderer's.
pub fn take(addr: u64) -> Option<Option<Picture>> {
    let mut s = SLOT.lock();
    let fresh = s.last.is_some_and(|t| t.elapsed() < FRESH);
    if !fresh {
        if let Some(path) = s.shot.take() {
            crate::info!("native present: no shot {}: the translated renderer's picture is shown (no native picture for {:?})", path.display(), s.last.map(|t| t.elapsed()));
        }
        return None;
    }
    let p = s.newest.iter().position(|x| x.addr == addr).map(|i| s.newest.swap_remove(i));
    if let Some(p) = p.as_ref() {
        if let Some(path) = s.shot.take() {
            write_shot(path, p);
        }
        s.shown += 1;
        if s.shown % 600 == 1 {
            crate::info!("native present: {} pictures of the executor's shown, {} published", s.shown, s.published);
        }
    }
    Some(p)
}
