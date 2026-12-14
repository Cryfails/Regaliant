//! The write-watch probe (live plan step L2, side-session item A1, owner G280 to G282): a COUNTED probe in the first live
//! debug boots. Set `DS_LIVE_WW_PROBE=1` to enable it in a debug executable.
//!
//! What it learns, for the owner's choice between a game-side streaming hook and a shipped watch (the plan marks a shipped
//! watch NATIVE while the gate text calls per-frame watches not native; that wording is his call):
//! * how many takes one flip needs (one per run of adjacent imported windows),
//! * how many pages one take finds written, and what a take costs (wall time of `GetWriteWatch` with reset),
//! * how many of the written pages lie under a texture surface the image store holds, whose descriptor did not change
//!   (a held surface is found again by its guest base and description; a changed description makes another surface, so a
//!   held surface's description is unchanged by construction). Those are the pages a streaming game rewrites under a
//!   texture without telling the GPU side anything: what a shipped watch would have to catch and a game-side hook would
//!   announce.
//!
//! Cost off: one cached bool read per flip. Cost on: per flip one pass over the imported windows (a lock, a sort-free walk of
//! at most `WINDOWS_MAX` entries), one `mem::take_written` per run and one merge of two sorted lists. The memory manager
//! records the reset in the shared history before other readers can use the queried range.
//!
//! Strict: a take that fails is counted (`ww_take_failed`) and its pages are unknown, never zero.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::OnceLock;

/// The probe's switch (the environment variable name).
pub const SWITCH: &str = "DS_LIVE_WW_PROBE";

/// Whether the probe is on in a debug executable: `DS_LIVE_WW_PROBE=1`, read once.
pub fn on() -> bool {
    if !cfg!(debug_assertions) {
        return false;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| on_from(std::env::var(SWITCH).ok().as_deref()))
}

/// The switch's value: only `1` turns it on.
pub fn on_from(value: Option<&str>) -> bool {
    value.map(str::trim) == Some("1")
}

static FLIPS: AtomicU64 = AtomicU64::new(0);
static TAKES: AtomicU64 = AtomicU64::new(0);
static FAILED: AtomicU64 = AtomicU64::new(0);
static PAGES: AtomicU64 = AtomicU64::new(0);
static NS: AtomicU64 = AtomicU64::new(0);
static MAX_TAKE_NS: AtomicU64 = AtomicU64::new(0);
static MAX_FLIP_PAGES: AtomicU64 = AtomicU64::new(0);
static MAX_FLIP_TAKES: AtomicU64 = AtomicU64::new(0);
static UNDER_PAGES: AtomicU64 = AtomicU64::new(0);
static UNDER_SURFACES: AtomicU64 = AtomicU64::new(0);
static BYTES_WATCHED: AtomicU64 = AtomicU64::new(0);
static UNDER_PORT_PAGES: AtomicU64 = AtomicU64::new(0);
static PORT_NOTES: AtomicU64 = AtomicU64::new(0);
static PORT_OVERFLOW: AtomicU64 = AtomicU64::new(0);

/// The guest ranges the port's own read code filled since the last take (`note_port_write`), and the ones noted in the flip
/// before (a write that a take caught may be noted just after it).
static PORT: std::sync::Mutex<(Vec<(u64, u64)>, Vec<(u64, u64)>)> = std::sync::Mutex::new((Vec::new(), Vec::new()));
/// The most ranges held between two takes; more are counted (`ww_port_overflow`) and the count says so.
const PORT_MAX: usize = 1 << 16;

/// The port's own code wrote guest `[base, base + len)` (the kernel read path: `mem::kernel_io` into the guest, and the
/// archive read of `hle/libs/ampr.rs`). A no-op unless the probe is on. This is what tells, of the pages written under an
/// unchanged texture, which the port wrote (event driven: the code that filled the range knows it). The same call is the
/// port-event source of the held-copy freshness rule (`copyfresh::note_port_write`), on or off.
pub fn note_port_write(base: u64, len: u64) {
    // The engine's own rule first, whatever the probe's switch says (`copyfresh`: event driven, one range insert).
    super::copyfresh::note_port_write(base, len);
    if super::selected() {
        // These callers supply a range at completion without a pre-write
        // map snapshot. The bytes invalidate a clip but cannot publish it.
        crate::mem::record_cpu_port_write(base, len, None);
    }
    note_port_observation(base, len);
}

pub(crate) fn note_port_observation(base: u64, len: u64) {
    if !on() || len == 0 {
        return;
    }
    PORT_NOTES.fetch_add(1, Relaxed);
    let mut g = PORT.lock().unwrap_or_else(|e| e.into_inner());
    if g.0.len() >= PORT_MAX {
        PORT_OVERFLOW.fetch_add(1, Relaxed);
        return;
    }
    g.0.push((base, base.saturating_add(len)));
}

/// How many of the ascending 4 KiB `pages` meet one of the `ranges` (`[start, end)`, any order).
pub fn pages_in_ranges(pages: &[u64], ranges: &[(u64, u64)]) -> u64 {
    let mut r: Vec<(u64, u64)> = ranges.to_vec();
    r.sort_unstable();
    let r = merge_runs(&r);
    pages
        .iter()
        .filter(|&&p| {
            let i = r.partition_point(|&(_, e)| e <= p);
            r.get(i).is_some_and(|&(s, _)| s < p + 4096)
        })
        .count() as u64
}

/// The caller index of `mem::WW_WHO_NAMES` the probe's takes are counted under ("other").
const WHO: usize = 7;
/// The most flips that print a line (the totals are on the status row without a limit).
const LINES_MAX: u64 = 12;

/// Merges sorted `(start, end)` ranges that touch or overlap into runs (the take count of a flip is the run count).
pub fn merge_runs(sorted: &[(u64, u64)]) -> Vec<(u64, u64)> {
    let mut out: Vec<(u64, u64)> = Vec::new();
    for &(s, e) in sorted {
        match out.last_mut() {
            Some(l) if s <= l.1 => l.1 = l.1.max(e),
            _ => out.push((s, e)),
        }
    }
    out
}

/// Of the written 4 KiB `pages` (ascending page addresses) and the held texture `surfaces` (`(start, len)` in bytes, any
/// order), how many pages lie under some surface and how many distinct surfaces have one: `(pages, surfaces)`.
pub fn under_surfaces(pages: &[u64], surfaces: &[(u64, u64)]) -> (u64, u64) {
    let mut s: Vec<(u64, u64)> = surfaces.iter().filter(|x| x.1 > 0).map(|&(a, l)| (a, a.saturating_add(l))).collect();
    s.sort_unstable();
    let (mut under, mut hit) = (0u64, 0u64);
    for &(a, e) in &s {
        // The first page whose 4 KiB meets [a, e).
        let first = pages.partition_point(|&p| p + 4096 <= a);
        let n = pages[first..].iter().take_while(|&&p| p < e).count() as u64;
        if n > 0 {
            hit += 1;
        }
        under += n;
    }
    (under, hit)
}

/// The pages of `pages` (ascending) under some surface, each once.
pub fn under_pages(pages: &[u64], surfaces: &[(u64, u64)]) -> Vec<u64> {
    pages
        .iter()
        .copied()
        .filter(|&p| surfaces.iter().any(|&(a, l)| l > 0 && a < p + 4096 && p < a.saturating_add(l)))
        .collect()
}

/// One flip's probe: takes the written pages of every run of `windows` (sorted `(start, end)` of the imported memory) and
/// counts them against `surfaces`. Call it once per flip from the gfx queue's reader; a no-op unless [`on`].
pub fn flip(windows: &[(u64, u64)], surfaces: &dyn Fn() -> Vec<(u64, u64)>) {
    if !on() {
        return;
    }
    let flip_no = FLIPS.fetch_add(1, Relaxed);
    let runs = merge_runs(windows);
    let mut pages: Vec<u64> = Vec::new();
    let (mut takes, mut failed, mut ns_flip) = (0u64, 0u64, 0u64);
    for &(s, e) in &runs {
        let t = std::time::Instant::now();
        let first = pages.len();
        let r = crate::mem::take_written(s, e - s, &mut pages, WHO);
        let ns = t.elapsed().as_nanos() as u64;
        takes += 1;
        ns_flip += ns;
        NS.fetch_add(ns, Relaxed);
        MAX_TAKE_NS.fetch_max(ns, Relaxed);
        BYTES_WATCHED.fetch_add(e - s, Relaxed);
        if r.is_none() {
            failed += 1;
            // A failed query tells nothing of its pages: whatever it appended is dropped, never counted as clean.
            pages.truncate(first);
        }
    }
    pages.sort_unstable();
    pages.dedup();
    // The ranges the port's own read code filled since the last take, with the ones noted just after the take before.
    let port: Vec<(u64, u64)> = {
        let mut g = PORT.lock().unwrap_or_else(|e| e.into_inner());
        let now = std::mem::take(&mut g.0);
        let mut all = std::mem::replace(&mut g.1, now.clone());
        all.extend(now);
        all
    };
    let (under, hit, under_port) = if pages.is_empty() {
        (0, 0, 0)
    } else {
        let surf = surfaces();
        let (under, hit) = under_surfaces(&pages, &surf);
        (under, hit, pages_in_ranges(&under_pages(&pages, &surf), &port))
    };
    UNDER_PORT_PAGES.fetch_add(under_port, Relaxed);
    TAKES.fetch_add(takes, Relaxed);
    FAILED.fetch_add(failed, Relaxed);
    PAGES.fetch_add(pages.len() as u64, Relaxed);
    UNDER_PAGES.fetch_add(under, Relaxed);
    UNDER_SURFACES.fetch_add(hit, Relaxed);
    MAX_FLIP_PAGES.fetch_max(pages.len() as u64, Relaxed);
    MAX_FLIP_TAKES.fetch_max(takes, Relaxed);
    if flip_no < LINES_MAX {
        crate::info!(
            "NFRAME LIVE ww_probe flip={flip_no} takes={takes} ww_take_failed={failed} dirty_pages={} take_ms={:.3} dirty_pages_under_unchanged_texture={under} textures_hit={hit} of_those_port_read_pages={under_port} port_ranges={} watched_runs={}",
            pages.len(),
            ns_flip as f64 / 1e6,
            port.len(),
            runs.len()
        );
    }
}

/// The probe's totals for the `NFRAME LIVE` status row; "ww_probe=off" when it is off (a probe, not a default).
pub fn row() -> String {
    if !on() {
        return "ww_probe=off".into();
    }
    let (flips, takes) = (FLIPS.load(Relaxed).max(1) as f64, TAKES.load(Relaxed));
    format!(
        "ww_probe=on ww_flips={} ww_takes={takes} ww_takes_per_flip={:.2} ww_take_failed={} ww_dirty_pages={} ww_dirty_pages_per_take={:.1} ww_take_us_avg={:.1} ww_take_us_max={:.1} ww_dirty_pages_flip_max={} ww_takes_flip_max={} ww_dirty_pages_under_unchanged_texture={} ww_textures_hit={} ww_under_pages_port_read={} ww_port_notes={} ww_port_overflow={} ww_watched_mib_per_flip={:.1}",
        FLIPS.load(Relaxed),
        takes as f64 / flips,
        FAILED.load(Relaxed),
        PAGES.load(Relaxed),
        PAGES.load(Relaxed) as f64 / takes.max(1) as f64,
        NS.load(Relaxed) as f64 / takes.max(1) as f64 / 1e3,
        MAX_TAKE_NS.load(Relaxed) as f64 / 1e3,
        MAX_FLIP_PAGES.load(Relaxed),
        MAX_FLIP_TAKES.load(Relaxed),
        UNDER_PAGES.load(Relaxed),
        UNDER_SURFACES.load(Relaxed),
        UNDER_PORT_PAGES.load(Relaxed),
        PORT_NOTES.load(Relaxed),
        PORT_OVERFLOW.load(Relaxed),
        BYTES_WATCHED.load(Relaxed) as f64 / flips / (1u64 << 20) as f64,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probe_is_off_unless_the_switch_is_one() {
        assert!(!on_from(None));
        assert!(!on_from(Some("0")));
        assert!(!on_from(Some("")));
        assert!(!on_from(Some("true")));
        assert!(on_from(Some("1")));
        assert!(on_from(Some(" 1 ")));
        // A process that did not set it never takes a mark and reports "off".
        if std::env::var_os(SWITCH).is_none() {
            assert!(!on());
            assert_eq!(row(), "ww_probe=off");
            flip(&[(0x1000, 0x2000)], &|| panic!("a probe that is off asks nothing"));
        }
    }

    #[test]
    fn port_written_ranges_are_found_among_pages() {
        let pages = [0x1000, 0x2000, 0x5000, 0x9000];
        // A range starting inside page 0x2000 and ending inside 0x5000 takes both; 0x9000 is outside; two ranges merge.
        assert_eq!(pages_in_ranges(&pages, &[(0x2ff0, 0x3010), (0x5000, 0x5010)]), 2);
        assert_eq!(pages_in_ranges(&pages, &[]), 0);
        assert_eq!(pages_in_ranges(&[], &[(0, 0x10000)]), 0);
        assert_eq!(under_pages(&pages, &[(0x1800, 0x1000), (0x2000, 0x10)]), vec![0x1000, 0x2000]);
        assert!(under_pages(&pages, &[(0x1000, 0)]).is_empty());
    }

    #[test]
    fn adjacent_windows_are_one_take() {
        assert_eq!(merge_runs(&[(0x10_0000, 0x20_0000), (0x20_0000, 0x30_0000), (0x40_0000, 0x50_0000)]), vec![(0x10_0000, 0x30_0000), (0x40_0000, 0x50_0000)]);
        assert_eq!(merge_runs(&[(0, 0x1000), (0x800, 0x3000)]), vec![(0, 0x3000)]);
        assert!(merge_runs(&[]).is_empty());
    }

    #[test]
    fn pages_under_a_texture_are_counted_once_per_surface() {
        let pages = [0x1000, 0x2000, 0x5000, 0x9000, 0xa000];
        // A texture over the first two pages, one over 0x9000 only (its end is inside the page), one over no page.
        let tex = [(0x1000, 0x2000), (0x9800, 0x100), (0x20_0000, 0x1000)];
        assert_eq!(under_surfaces(&pages, &tex), (3, 2));
        // Two surfaces over one page count it for each (two textures share the page).
        assert_eq!(under_surfaces(&[0x5000], &[(0x5000, 0x10), (0x5800, 0x10)]), (2, 2));
        assert_eq!(under_surfaces(&[], &tex), (0, 0));
        assert_eq!(under_surfaces(&pages, &[(0x1000, 0)]), (0, 0));
        // A surface that starts inside a page takes that page.
        assert_eq!(under_surfaces(&[0x5000], &[(0x5ff0, 0x20)]), (1, 1));
    }
}
