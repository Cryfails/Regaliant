use super::super::U;
use super::wire::{Capture, WINDOWS};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

const CHECK_HEADER: &str = "view\twindow\tfocus\tpicture\tmean_abs_diff\tshare_over_8\tnote";

#[derive(Default)]
pub(super) struct Check {
    pub focus: String,
    pub picture: String,
    pub difference: f64,
    pub share: f64,
}

#[derive(Default)]
pub(super) struct Checks {
    pub entries: BTreeMap<(String, String), Check>,
    pub faults: BTreeSet<&'static str>,
}

impl Checks {
    pub fn load(path: &Path) -> Self {
        let mut checks = Self::default();
        let Ok(contents) = std::fs::read_to_string(path) else {
            checks.faults.insert("checks_missing");
            return checks;
        };
        let mut lines = contents.trim_start_matches('\u{feff}').lines();
        if lines.next() != Some(CHECK_HEADER) {
            checks.faults.insert("checks_header");
            return checks;
        }
        for line in lines {
            let fields = line.split('\t').collect::<Vec<_>>();
            let [view, window, focus, picture, diff, share, _note] = fields.as_slice() else {
                checks.faults.insert("checks_row");
                continue;
            };
            let (Ok(difference), Ok(share)) = (diff.parse::<f64>(), share.parse::<f64>()) else {
                checks.faults.insert("checks_values");
                continue;
            };
            if !matches!(*view, "4-2" | "1-1")
                || !WINDOWS.contains(window)
                || !(0.0..=255.0).contains(&difference)
                || !(0.0..=1.0).contains(&share)
            {
                checks.faults.insert("checks_values");
                continue;
            }
            let check = Check {
                focus: focus.trim().to_ascii_lowercase(),
                picture: picture.trim().to_ascii_lowercase(),
                difference,
                share,
            };
            if checks.entries.insert((view.to_string(), window.to_string()), check).is_some() {
                checks.faults.insert("checks_duplicate");
            }
        }
        checks
    }

    pub fn get(&self, view: &str, win: &str) -> Option<&Check> {
        self.entries.get(&(view.into(), win.into()))
    }

    pub fn picture(&self, view: &str, win: &str) -> &'static str {
        if !self.faults.is_empty() {
            return "invalid";
        }
        let rows = ["A", "A2", win].map(|w| self.get(view, w));
        if rows.iter().any(Option::is_none) {
            return "missing";
        }
        let [a, a2, on] = rows.map(Option::unwrap);
        if !matches!(a.focus.as_str(), "yes" | "true" | "focused" | "1") || a.focus != a2.focus || a.focus != on.focus {
            return "focus";
        }
        if [a, a2, on].iter().any(|c| c.picture == "fail") {
            "fail"
        } else if [a, a2, on].iter().all(|c| c.picture == "pass") {
            "pass"
        } else {
            "unknown"
        }
    }
}

pub(super) struct Reference {
    pub flip: u64,
    pub counts: [u64; 4],
    pub us: f64,
    pub status: &'static str,
}

pub(super) fn reference(cap: &Capture) -> Vec<Reference> {
    let mut brackets = BTreeMap::<u64, Option<(u64, [u64; 4])>>::new();
    let [start, end, _] = cap.meta.ticks;
    for pair in cap.reference.windows(2) {
        let [a, b] = [pair[0], pair[1]];
        let spent = b[7].saturating_sub(a[0]);
        if a[1] != a[6]
            || b[1] != b[6]
            || a[6].checked_add(1) != Some(b[1])
            || a[2..6] != b[2..6]
            || cap.meta.frequency == 0
            || u128::from(spent) * 1_000_000 > u128::from(cap.meta.frequency) * u128::from(cap.meta.gap_us)
            || b[7] < start.saturating_sub(cap.meta.frequency / 100)
            || a[0] > end.saturating_add(cap.meta.frequency / 100)
        {
            continue;
        }
        brackets.entry(b[1]).and_modify(|v| *v = None).or_insert(Some((spent, [b[2], b[3], b[4], b[5]])));
    }
    let [first, last, _] = cap.meta.numbers;
    if first.checked_add(8) != Some(last) {
        return Vec::new();
    }
    ((first + 1)..=last)
        .map(|flip| {
            let boundary = |f| brackets.get(&f).copied().flatten();
            if let (Some((a, before)), Some((b, after))) = (boundary(flip - 1), boundary(flip)) {
                if (0..4).all(|i| before[i] <= after[i]) {
                    return Reference {
                        flip,
                        counts: std::array::from_fn(|i| after[i] - before[i]),
                        us: (a.max(b) as f64) * 1_000_000.0 / cap.meta.frequency as f64,
                        status: if cap.meta.flags & super::super::incomplete::SHARED_FRAMES != 0 {
                            "shared_frames"
                        } else {
                            "bracketed"
                        },
                    };
                }
            }
            Reference { flip, counts: [U; 4], us: f64::NAN, status: "missing" }
        })
        .collect()
}

#[derive(Clone, Copy)]
struct Frame {
    interval: f64,
    gpu: f64,
    cp: f64,
    worker: f64,
    slot: f64,
    foreign: f64,
}

#[derive(Default)]
pub(super) struct Frames {
    rows: BTreeMap<u64, Frame>,
    duplicate: BTreeSet<u64>,
}

impl Frames {
    pub fn load(dir: &Path) -> Self {
        let mut frames = Self::default();
        let Ok(files) = std::fs::read_dir(dir) else { return frames };
        for entry in files.flatten() {
            let path = entry.path();
            if !path.file_name().and_then(|n| n.to_str()).is_some_and(|n| {
                n.starts_with("flightrec-")
                    && n.ends_with(".csv")
                    && !n[10..n.len() - 4].is_empty()
                    && n[10..n.len() - 4].bytes().all(|b| b.is_ascii_digit())
            }) {
                continue;
            }
            let Ok(contents) = std::fs::read_to_string(path) else { continue };
            let mut lines = contents.lines();
            let Some(header) = lines.next() else { continue };
            let headings = header.split(',').collect::<Vec<_>>();
            let columns = ["flip", "interval_ms", "gpu_busy", "cp_frame", "cp_w_workers", "cp_w_slot", "cp_w_foreign"]
                .map(|n| headings.iter().position(|&column| column == n));
            let [Some(n), Some(i), Some(g), Some(c), Some(w), Some(s), Some(q)] = columns else { continue };
            for line in lines {
                let cells = line.split(',').collect::<Vec<_>>();
                let Some(flip) = cells.get(n).and_then(|s| s.parse::<u64>().ok()) else { continue };
                let read = |n: usize| cells.get(n).and_then(|s| s.parse::<f64>().ok()).filter(|&v| v.is_finite() && v >= 0.0);
                let [Some(interval), Some(gpu), Some(cp), Some(worker), Some(slot), Some(foreign)] =
                    [read(i), read(g), read(c), read(w), read(s), read(q)]
                else {
                    continue;
                };
                let next = Frame { interval, gpu, cp, worker, slot, foreign };
                if let Some(old) = frames.rows.insert(flip, next) {
                    if [old.interval, old.gpu, old.cp, old.worker, old.slot, old.foreign]
                        != [interval, gpu, cp, worker, slot, foreign]
                    {
                        frames.duplicate.insert(flip);
                    }
                }
            }
        }
        frames
    }

    pub fn measure(dir: &Path, display: &[u64]) -> Cost {
        let unique = display.iter().copied().collect::<BTreeSet<_>>();
        if unique.len() != 8 || unique.contains(&U) || !display.windows(2).all(|p| p[0].checked_add(1) == Some(p[1])) {
            return Cost::default();
        }
        let csv = Self::load(dir);
        let Some(frames) =
            display.iter().map(|n| csv.rows.get(n).filter(|_| !csv.duplicate.contains(n))).collect::<Option<Vec<_>>>()
        else {
            return Cost::default();
        };
        let mut times = frames.iter().map(|f| f.interval).collect::<Vec<_>>();
        times.sort_unstable_by(f64::total_cmp);
        let n = times.len();
        let mean = |get: fn(&Frame) -> f64| frames.iter().map(|f| get(f)).sum::<f64>() / n as f64;
        Cost {
            n,
            mean: mean(|f| f.interval),
            median: (times[(n - 1) / 2] + times[n / 2]) / 2.0,
            p95: times[(n * 95).div_ceil(100) - 1],
            gpu: mean(|f| f.gpu),
            cp: mean(|f| f.cp),
            worker: mean(|f| f.worker),
            slot: mean(|f| f.slot),
            foreign: mean(|f| f.foreign),
        }
    }
}

pub(super) struct Cost {
    pub n: usize,
    pub mean: f64,
    pub median: f64,
    pub p95: f64,
    pub gpu: f64,
    pub cp: f64,
    pub worker: f64,
    pub slot: f64,
    pub foreign: f64,
}

impl Default for Cost {
    fn default() -> Self {
        Self {
            n: 0,
            mean: f64::NAN,
            median: f64::NAN,
            p95: f64::NAN,
            gpu: f64::NAN,
            cp: f64::NAN,
            worker: f64::NAN,
            slot: f64::NAN,
            foreign: f64::NAN,
        }
    }
}
