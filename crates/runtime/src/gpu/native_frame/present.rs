//! Native frame, step 1: the flip sink that presents a native clear, and its `NFRAME PRESENT` row.
//!
//! The reader (lane R) calls `FlipSink::flip` at every game flip. Here that call only posts the flip into a
//! latest-wins mailbox (one short lock, no wait: the reader never waits for the display). `worker.rs` takes the
//! flip, clears a native image of the game's display size and presents it. A flip the worker has not taken when the
//! next one arrives is counted as dropped.
//!
//! The row (`NFRAME PRESENT ...`) is made once per armed window, reusing the NPASS window (`arm_window` and
//! `close_window` are called from `native_pass::report`). Token order is append-only: lane T's scorer reads the names.

use parking_lot::{Condvar, Mutex};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

pub(crate) use super::FlipSink;

/// The selector: the native frame runs only with `DS_NATIVE_FRAME=1`.
pub(crate) fn enabled_from(value: Option<&str>) -> bool {
    super::enabled_by(value)
}

pub(crate) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| enabled_from(std::env::var("DS_NATIVE_FRAME").ok().as_deref()))
}

/// The clear's period in flips: the colour is the same every `COLOUR_PERIOD` flips.
pub(crate) const COLOUR_PERIOD: u64 = 120;
/// The largest display side taken (the old path's swapchain images stop well below it).
pub(crate) const MAX_SIDE: u32 = 16384;

/// The colour of flip `ordinal`: the hue turns 3 degrees a flip (a full turn in 120 flips), so a picture check sees
/// frames advance and can tell flips a few frames apart. Opaque; RGBA in 0..=1.
pub(crate) fn clear_colour(ordinal: u64) -> [f32; 4] {
    let hue = (ordinal % COLOUR_PERIOD) as f32 / COLOUR_PERIOD as f32 * 6.0;
    let (s, v) = (0.6f32, 0.8f32);
    let sector = hue.floor();
    let f = hue - sector;
    let (p, q, t) = (v * (1.0 - s), v * (1.0 - s * f), v * (1.0 - s * (1.0 - f)));
    let (r, g, b) = match sector as u32 {
        0 => (v, t, p),
        1 => (q, v, p),
        2 => (p, v, t),
        3 => (p, q, v),
        4 => (t, p, v),
        _ => (v, p, q),
    };
    [r, g, b, 1.0]
}

/// One game flip, as the reader reported it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Flip {
    pub ordinal: u64,
    pub address: u64,
    pub width: u32,
    pub height: u32,
    pub format: u32,
}

impl Flip {
    /// A display surface the clear can be sized to.
    pub(crate) fn sized(&self) -> bool {
        (1..=MAX_SIDE).contains(&self.width) && (1..=MAX_SIDE).contains(&self.height)
    }
}

/// Latest-wins hand-off from the reader to the worker.
pub(crate) struct Mailbox {
    state: Mutex<MailState>,
    cv: Condvar,
}

#[derive(Default)]
struct MailState {
    pending: Option<Flip>,
    closed: bool,
}

impl Mailbox {
    pub(crate) fn new() -> Self {
        Self { state: Mutex::new(MailState::default()), cv: Condvar::new() }
    }

    /// Posts a flip. True: it replaced a flip the worker had not taken (that one is dropped).
    pub(crate) fn post(&self, flip: Flip) -> bool {
        let mut s = self.state.lock();
        let replaced = s.pending.replace(flip).is_some();
        drop(s);
        self.cv.notify_one();
        replaced
    }

    /// Waits for the next flip. None: closed (a flip posted before the close is still returned first).
    pub(crate) fn take(&self) -> Option<Flip> {
        let mut s = self.state.lock();
        loop {
            if let Some(f) = s.pending.take() {
                return Some(f);
            }
            if s.closed {
                return None;
            }
            self.cv.wait(&mut s);
        }
    }

    pub(crate) fn close(&self) {
        self.state.lock().closed = true;
        self.cv.notify_all();
    }
}

/// What the worker measured for one present attempt.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct PresentTimes {
    pub acquire_us: u32,
    pub present_us: u32,
}

#[derive(Default)]
struct Window {
    epoch: u64,
    flips_seen: u64,
    presented: u64,
    dropped: u64,
    acquire_us: Vec<u32>,
    present_us: Vec<u32>,
    interval_us: Vec<u32>,
    last_present: Option<Instant>,
}

/// Samples kept per series (a window is 128 flips; the cap bounds a window left open).
const SAMPLE_CAP: usize = 8192;

static ARMED: AtomicBool = AtomicBool::new(false);
/// The sink was started: only then does a window print a row.
static STARTED: AtomicBool = AtomicBool::new(false);
static WINDOW: Mutex<Option<Window>> = Mutex::new(None);
/// Cumulative counts from the process start (the windowed counts above restart at each window): flips the swapchain
/// took, and flips lost (replaced in the mailbox, refused for their size, failed, or not taken by the swapchain).
static PRESENTED_TOTAL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static DROPPED_TOTAL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The cumulative (presented, dropped) pair, the shape `native_frame::set_present_totals` takes.
pub(crate) fn totals() -> super::PresentTotals {
    std::sync::Arc::new(|| (PRESENTED_TOTAL.load(Relaxed), DROPPED_TOTAL.load(Relaxed)))
}

pub(crate) fn mark_started(on: bool) {
    STARTED.store(on, Relaxed);
}

/// The present worker runs (`DS_NATIVE_FRAME=1` and `worker::start` succeeded): it is the only presenter of flips.
pub(crate) fn started() -> bool {
    STARTED.load(Relaxed)
}

/// The NPASS window opens: counts start from zero. A no-op while the native frame is not started.
pub(crate) fn arm_window(epoch: u64) {
    if !STARTED.load(Relaxed) {
        return;
    }
    *WINDOW.lock() = Some(Window { epoch, ..Window::default() });
    ARMED.store(true, Relaxed);
}

/// The NPASS window closes: its row, or None (not started, or no window of this epoch).
pub(crate) fn close_window(epoch: u64) -> Option<String> {
    if !STARTED.load(Relaxed) {
        return None;
    }
    let mut g = WINDOW.lock();
    if g.as_ref().is_some_and(|w| w.epoch == epoch) {
        ARMED.store(false, Relaxed);
        g.take().map(|w| format_row(&w))
    } else {
        None
    }
}

fn with_window(f: impl FnOnce(&mut Window)) {
    if ARMED.load(Relaxed) {
        if let Some(w) = WINDOW.lock().as_mut() {
            f(w);
        }
    }
}

pub(crate) fn note_flip() {
    with_window(|w| w.flips_seen += 1);
}

pub(crate) fn note_dropped() {
    DROPPED_TOTAL.fetch_add(1, Relaxed);
    with_window(|w| w.dropped += 1);
}

/// A present attempt ended at `now` (`ok`: the swapchain took the frame).
pub(crate) fn note_present(ok: bool, times: PresentTimes, now: Instant) {
    if ok {
        PRESENTED_TOTAL.fetch_add(1, Relaxed);
    } else {
        DROPPED_TOTAL.fetch_add(1, Relaxed);
    }
    with_window(|w| {
        if !ok {
            w.dropped += 1;
            w.last_present = None;
            return;
        }
        w.presented += 1;
        if w.acquire_us.len() < SAMPLE_CAP {
            w.acquire_us.push(times.acquire_us);
            w.present_us.push(times.present_us);
        }
        if let Some(prev) = w.last_present
            && w.interval_us.len() < SAMPLE_CAP
        {
            w.interval_us.push(now.saturating_duration_since(prev).as_micros().min(u32::MAX as u128) as u32);
        }
        w.last_present = Some(now);
    });
}

/// Nearest-rank percentile (`p` in 0..=100) of `v`; 0 when empty.
pub(crate) fn percentile(v: &[u32], p: u32) -> u32 {
    if v.is_empty() {
        return 0;
    }
    let mut s = v.to_vec();
    s.sort_unstable();
    let rank = (s.len() as u64 * p as u64).div_ceil(100).max(1) as usize;
    s[rank - 1]
}

fn format_row(w: &Window) -> String {
    let ms = |p| percentile(&w.interval_us, p) as f64 / 1000.0;
    format!(
        "NFRAME PRESENT flips_seen={} presented={} dropped={} acquire_us_p50={} present_us_p50={} interval_ms_p50={:.2} interval_ms_p95={:.2}",
        w.flips_seen,
        w.presented,
        w.dropped,
        percentile(&w.acquire_us, 50),
        percentile(&w.present_us, 50),
        ms(50),
        ms(95),
    )
}

// ---------------------------------------------------------------------------------------------
// The sizes the native present shows (read-only; `dispmode::tick` reads them in a native boot instead of the old
// path's `vk::present::area()` / `active()`; STAGE 2 rule 4: no old-core read beside a native frame)
// ---------------------------------------------------------------------------------------------

/// The display image's size (width << 32 | height) of the last flip the present took: the worker makes its native
/// image at the flip's own display size (`worker::Clearer::target`), so this is that image's size. 0: no flip yet.
static DISPLAY_SIZE: AtomicU64 = AtomicU64::new(0);

/// Notes the display size of a flip the worker can take (the sink, once per flip: one relaxed load, and a store only
/// when the size changed).
fn note_display_size(flip: &Flip) {
    if !flip.sized() {
        return;
    }
    let v = (flip.width as u64) << 32 | flip.height as u64;
    if DISPLAY_SIZE.load(Relaxed) != v {
        DISPLAY_SIZE.store(v, Relaxed);
    }
}

/// The native display image's size: the last sized flip's. None before the first one.
pub(crate) fn display_size() -> Option<(u32, u32)> {
    let v = DISPLAY_SIZE.load(Relaxed);
    (v != 0).then_some(((v >> 32) as u32, v as u32))
}

/// The window the native present shows its frames in exists. The swapchain is made on that window's surface, so the
/// native present is possible only with it (`worker::start_forced` refuses without one). True from the window's
/// creation, before the worker starts (the display mode's start reads it before the first flip).
pub(crate) fn window_up() -> bool {
    crate::gpu::vk::window::get().is_some()
}

/// The swapchain's extent: the window's client size. The swapchain takes the surface's current extent, and where the
/// surface leaves it to the swapchain (0xFFFFFFFF, Vulkan spec `VkSurfaceCapabilitiesKHR::currentExtent`) the client
/// size; the process is DPI aware, so the two are the same (`vk::present` logs a mismatch). None: no window, or a
/// side under 64 pixels (a minimised or collapsed window).
pub(crate) fn window_extent() -> Option<(u32, u32)> {
    if !window_up() {
        return None;
    }
    let (w, h) = (crate::gpu::vk::window::CLIENT_W.load(Relaxed), crate::gpu::vk::window::CLIENT_H.load(Relaxed));
    (w >= 64 && h >= 64).then_some((w, h))
}

/// The width and height of the largest rectangle of the display's shape `sw`x`sh` inside `dw`x`dh` (bars above and
/// below, or at the sides; the window itself within 1% of the shape).
pub(crate) fn fit_size(sw: u32, sh: u32, dw: u32, dh: u32) -> (u32, u32) {
    let (a, b) = (sw as u64 * dh as u64, dw as u64 * sh as u64);
    if sw == 0 || sh == 0 || a.abs_diff(b) * 100 < a.max(b) {
        return (dw, dh);
    }
    if a > b {
        let h = ((dw as u64 * sh as u64 + sw as u64 / 2) / sw as u64).clamp(1, dh as u64) as u32;
        (dw, h)
    } else {
        let w = ((dh as u64 * sw as u64 + sh as u64 / 2) / sh as u64).clamp(1, dw as u64) as u32;
        (w, dh)
    }
}

/// The area the native frame fills in the swapchain: the display image's shape (`output` before the first flip) fitted
/// into the swapchain's extent. None: no usable window.
pub(crate) fn area(output: (u32, u32)) -> Option<(u32, u32)> {
    let (cw, ch) = window_extent()?;
    let (sw, sh) = display_size().unwrap_or(output);
    Some(fit_size(sw, sh, cw, ch))
}

/// The reader's side: posts each flip to the worker's mailbox and returns at once.
pub(crate) struct PresentSink {
    mailbox: std::sync::Arc<Mailbox>,
}

impl PresentSink {
    pub(crate) fn new(mailbox: std::sync::Arc<Mailbox>) -> Self {
        Self { mailbox }
    }
}

impl FlipSink for PresentSink {
    fn flip(&self, ordinal: u64, address: u64, width: u32, height: u32, format: u32) {
        note_flip();
        let flip = Flip { ordinal, address, width, height, format };
        note_display_size(&flip);
        if self.mailbox.post(flip) {
            note_dropped();
        }
    }
}

/// Longest the worker waits for its own fence before it reports a stuck clear.
pub(crate) const FENCE_WAIT: Duration = Duration::from_secs(2);

#[cfg(test)]
mod tests {
    use super::*;

    // The window state is process-wide: tests that use it take this lock.
    static SERIAL: Mutex<()> = Mutex::new(());

    #[test]
    fn colour_schedule_advances_and_repeats() {
        let c0 = clear_colour(0);
        assert_eq!(c0, clear_colour(COLOUR_PERIOD));
        assert_eq!(clear_colour(7), clear_colour(7 + 5 * COLOUR_PERIOD));
        // Every flip of a period differs from the previous one, and all stay opaque and in range.
        let mut seen = std::collections::HashSet::new();
        for n in 0..COLOUR_PERIOD {
            let c = clear_colour(n);
            assert_eq!(c[3], 1.0);
            assert!(c[..3].iter().all(|x| (0.0..=1.0).contains(x)), "{c:?}");
            assert_ne!(c, clear_colour(n + 1), "flip {n}");
            assert!(seen.insert(c.map(f32::to_bits)), "colour repeats inside a period at {n}");
        }
        // Frames a few flips apart differ by at least 4/255 in some channel (a picture check can see it).
        for n in 0..COLOUR_PERIOD {
            let (a, b) = (clear_colour(n), clear_colour(n + 4));
            assert!((0..3).any(|i| (a[i] - b[i]).abs() >= 4.0 / 255.0), "flip {n}");
        }
    }

    #[test]
    fn row_format_names_and_order() {
        let w = Window {
            flips_seen: 128,
            presented: 126,
            dropped: 2,
            acquire_us: vec![100, 300, 200],
            present_us: vec![50, 70, 60],
            interval_us: vec![16_600, 16_700, 33_300, 16_650],
            ..Window::default()
        };
        assert_eq!(
            format_row(&w),
            "NFRAME PRESENT flips_seen=128 presented=126 dropped=2 acquire_us_p50=200 present_us_p50=60 interval_ms_p50=16.65 interval_ms_p95=33.30"
        );
        assert_eq!(
            format_row(&Window::default()),
            "NFRAME PRESENT flips_seen=0 presented=0 dropped=0 acquire_us_p50=0 present_us_p50=0 interval_ms_p50=0.00 interval_ms_p95=0.00"
        );
    }

    #[test]
    fn percentiles_use_nearest_rank() {
        assert_eq!(percentile(&[], 50), 0);
        assert_eq!(percentile(&[9], 95), 9);
        let v: Vec<u32> = (1..=100).rev().collect();
        assert_eq!((percentile(&v, 50), percentile(&v, 95), percentile(&v, 100)), (50, 95, 100));
    }

    #[test]
    fn selector_needs_exactly_one() {
        assert!(!enabled_from(None));
        assert!(!enabled_from(Some("")));
        assert!(!enabled_from(Some("0")));
        assert!(!enabled_from(Some("true")));
        assert!(enabled_from(Some("1")));
        assert!(!enabled_from(Some(" 1 ")), "the reader's selector takes exactly 1");
    }

    #[test]
    fn off_case_arms_nothing_and_prints_no_row() {
        let _g = SERIAL.lock();
        mark_started(false);
        arm_window(1);
        assert!(!ARMED.load(Relaxed), "an unstarted native frame must not arm");
        note_flip();
        note_present(true, PresentTimes::default(), Instant::now());
        assert!(WINDOW.lock().is_none());
        assert_eq!(close_window(1), None);
    }

    #[test]
    fn window_counts_drops_and_intervals_then_resets() {
        let _g = SERIAL.lock();
        mark_started(true);
        // Outside a window nothing counts.
        note_flip();
        arm_window(9);
        let mb = std::sync::Arc::new(Mailbox::new());
        let sink = PresentSink::new(mb.clone());
        sink.flip(1, 0, 8, 8, 0);
        sink.flip(2, 0, 8, 8, 0); // replaces flip 1: dropped
        assert_eq!(mb.take().map(|f| f.ordinal), Some(2));
        let t0 = Instant::now();
        note_present(true, PresentTimes { acquire_us: 40, present_us: 20 }, t0);
        note_present(true, PresentTimes { acquire_us: 60, present_us: 30 }, t0 + Duration::from_millis(17));
        note_present(false, PresentTimes::default(), t0 + Duration::from_millis(40));
        // Another epoch does not close (or disarm) this window.
        assert_eq!(close_window(8), None);
        assert!(ARMED.load(Relaxed));
        assert_eq!(
            close_window(9).unwrap(),
            "NFRAME PRESENT flips_seen=2 presented=2 dropped=2 acquire_us_p50=40 present_us_p50=20 interval_ms_p50=17.00 interval_ms_p95=17.00"
        );
        // Closed: later events do not count and a second close gives nothing.
        note_flip();
        assert_eq!(close_window(9), None);
        // A new window starts from zero.
        arm_window(10);
        assert_eq!(
            close_window(10).unwrap(),
            "NFRAME PRESENT flips_seen=0 presented=0 dropped=0 acquire_us_p50=0 present_us_p50=0 interval_ms_p50=0.00 interval_ms_p95=0.00"
        );
        mark_started(false);
    }

    #[test]
    fn totals_count_with_no_window_open() {
        let _g = SERIAL.lock();
        mark_started(false);
        let read = totals();
        let (p0, d0) = read();
        // No window armed: the windowed counts do not move, the cumulative ones do.
        note_present(true, PresentTimes::default(), Instant::now());
        note_present(true, PresentTimes::default(), Instant::now());
        note_present(false, PresentTimes::default(), Instant::now());
        note_dropped();
        let mb = std::sync::Arc::new(Mailbox::new());
        let sink = PresentSink::new(mb.clone());
        sink.flip(1, 0, 8, 8, 0);
        sink.flip(2, 0, 8, 8, 0); // replaces flip 1: dropped
        let (p1, d1) = read();
        assert_eq!((p1 - p0, d1 - d0), (2, 3));
        assert!(WINDOW.lock().is_none());
    }

    #[test]
    fn mailbox_is_latest_wins_and_closes_after_draining() {
        let mb = Mailbox::new();
        let f = |n| Flip { ordinal: n, address: 0, width: 4, height: 4, format: 0 };
        assert!(!mb.post(f(1)));
        assert!(mb.post(f(2)));
        mb.close();
        assert_eq!(mb.take(), Some(f(2)));
        assert_eq!(mb.take(), None);
    }

    #[test]
    fn display_size_limits() {
        let f = |w, h| Flip { ordinal: 0, address: 0, width: w, height: h, format: 0 };
        assert!(f(1920, 1080).sized());
        assert!(f(3840, 2160).sized());
        assert!(!f(0, 1080).sized());
        assert!(!f(1920, 0).sized());
        assert!(!f(MAX_SIDE + 1, 8).sized());
    }

    #[test]
    fn display_size_is_the_last_sized_flips_and_unsized_flips_leave_it() {
        let _g = SERIAL.lock();
        DISPLAY_SIZE.store(0, Relaxed);
        assert_eq!(display_size(), None);
        let mb = std::sync::Arc::new(Mailbox::new());
        let sink = PresentSink::new(mb.clone());
        sink.flip(1, 0, 0, 1080, 0); // a zero side: not a size the clear takes
        assert_eq!(display_size(), None);
        sink.flip(2, 0, MAX_SIDE + 1, 8, 0);
        assert_eq!(display_size(), None);
        sink.flip(3, 0, 3840, 2160, 0);
        assert_eq!(display_size(), Some((3840, 2160)));
        sink.flip(4, 0, 1920, 0, 0);
        assert_eq!(display_size(), Some((3840, 2160)), "an unsized flip leaves the size");
        sink.flip(5, 0, 1920, 1080, 0);
        assert_eq!(display_size(), Some((1920, 1080)));
        sink.flip(6, 0, MAX_SIDE, MAX_SIDE, 0);
        assert_eq!(display_size(), Some((MAX_SIDE, MAX_SIDE)));
        DISPLAY_SIZE.store(0, Relaxed);
    }

    #[test]
    fn fit_size_is_the_old_fit_for_every_shape_pair() {
        let sizes = [0u32, 1, 64, 640, 1280, 1366, 1600, 1920, 2560, 3440, 3840, 5120, 7680];
        for &sw in &sizes {
            for &sh in &sizes {
                for &dw in &[64u32, 800, 1280, 1920, 2560, 3840, 5120] {
                    for &dh in &[64u32, 600, 720, 1080, 1440, 2160] {
                        let (_, _, fw, fh) = crate::gpu::vk::present::fit(sw, sh, dw, dh);
                        assert_eq!(fit_size(sw, sh, dw, dh), (fw, fh), "{sw}x{sh} in {dw}x{dh}");
                    }
                }
            }
        }
        // The shapes the title has: 16:9 into 16:10 gets bars above and below; 21:9 into 16:9 bars at the sides.
        assert_eq!(fit_size(3840, 2160, 1920, 1200), (1920, 1080));
        assert_eq!(fit_size(5040, 2160, 1920, 1080), (1920, 823));
        assert_eq!(fit_size(3840, 2160, 1920, 1080), (1920, 1080));
        assert_eq!(fit_size(3840, 2160, 1000, 1080), (1000, 563));
        assert_eq!(fit_size(2160, 2160, 1920, 1080), (1080, 1080));
    }

    #[test]
    fn area_without_a_window_is_none_whatever_the_display_size() {
        let _g = SERIAL.lock();
        // No test window is created: the native present has no area, from any display size or output.
        assert!(!window_up());
        assert_eq!(window_extent(), None);
        DISPLAY_SIZE.store(3840u64 << 32 | 2160, Relaxed);
        assert_eq!(area((3840, 2160)), None);
        DISPLAY_SIZE.store(0, Relaxed);
        assert_eq!(area((3840, 2160)), None);
    }
}
