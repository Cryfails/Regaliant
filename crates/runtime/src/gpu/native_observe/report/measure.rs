use super::super::{Series, U};
use super::wire::{Boundary, Capture};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

const CHECK_HEADER: &str = "view\twindow\tfocus\tpicture\tmean_abs_diff\tshare_over_8\tnote";

#[derive(Default)]
pub(super) struct Check {
    pub focus: String,
    pub picture: String,
    pub difference: f64,
    pub share: f64,
    pub note: String,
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
            let [view, window, focus, picture, diff, share, note] = fields.as_slice() else {
                checks.faults.insert("checks_row");
                continue;
            };
            let (Ok(difference), Ok(share)) = (diff.parse::<f64>(), share.parse::<f64>()) else {
                checks.faults.insert("checks_values");
                continue;
            };
            if !matches!(*view, "4-2" | "1-1")
                || ![Series::Normal, Series::Diagnostic, Series::EntryCoverage, Series::PacketDiagnostic].into_iter().any(|s| s.label_index(window).is_some())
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
                note: note.trim().to_owned(),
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

    pub(super) fn entry_pictures(&self, boot: &Boot, images: &[Option<Image>]) -> bool {
        let Some(focus) = boot.focus else { return false };
        self.faults.is_empty() && ["X", "E", "A"].into_iter().all(|label| {
            boot.series.label_index(label).and_then(|i| images.get(i)).is_some_and(Option::is_some)
                && self.get("4-2", label).is_some_and(|check| check.picture == "pass" && focus_value(&check.focus) == Some(focus))
        })
    }

    pub fn picture(&self, view: &str, win: &str, boot: &Boot, images: &[Option<Image>]) -> &'static str {
        if !self.faults.is_empty() {
            return "invalid";
        }
        let Some(focus) = boot.focus else { return "focus" };
        let [Some(a), Some(a2), Some(on)] = ["A", "A2", win].map(|w| self.get(view, w)) else { return "missing" };
        if [a, a2, on].iter().any(|c| focus_value(&c.focus) != Some(focus)) {
            return "focus";
        }
        if [a, a2, on].iter().any(|c| c.picture == "fail") {
            return "fail";
        }
        let Some([floor, from_a, from_a2]) = picture_differences(boot.series, win, images) else { return "missing" };
        if [a, a2, on].iter().all(|c| c.picture == "pass")
            && (!on.note.is_empty() || [from_a, from_a2].into_iter().all(|v| v[0] <= floor[0] && v[1] <= floor[1]))
        {
            "pass"
        } else {
            "unknown"
        }
    }
}

fn focus_value(value: &str) -> Option<bool> {
    match value {
        "yes" | "true" | "focused" | "1" => Some(true),
        "no" | "false" | "unfocused" | "0" => Some(false),
        _ => None,
    }
}

#[derive(Default)]
pub(super) struct Boot {
    pub series: Series,
    pub csv: Vec<Option<String>>,
    pub build: Option<String>,
    pub focus: Option<bool>,
    pub notes: bool,
    pub published_in_order: bool,
    pub dumps: Vec<Option<(u64, f64)>>,
    pub final_files: Vec<Option<String>>,
    pub armed_and_reset: Vec<bool>,
    shots: Vec<Option<String>>,
}

fn basename(value: &str) -> &str {
    value.trim().rsplit(['/', '\\']).next().unwrap_or("")
}

pub(super) fn read_focus(contents: &str, view: &str, series: Series, rounds: &[u64]) -> Option<bool> {
    let mut lines = contents.trim_start_matches('\u{feff}').lines();
    if lines.next()? != "stretch,yes,no" {
        return None;
    }
    if rounds.len() != series.entries().len() || rounds.contains(&0) {
        return None;
    }
    let mut states = vec![None; rounds.len()];
    for line in lines {
        let mut cells = line.split(',');
        let mut key = cells.next()?.split('|');
        let actual_view = key.next()?;
        let label = series.label_index(key.next()?)?;
        let round = key.next()?.parse::<u64>().ok()?;
        let yes = cells.next()?.parse::<u64>().ok()?;
        let no = cells.next()?.parse::<u64>().ok()?;
        if actual_view != view || round != rounds[label] || key.next().is_some() || cells.next().is_some() || states[label].is_some() {
            return None;
        }
        states[label] = Some(match (yes, no) {
            (1.., 0) => true,
            (0, 1..) => false,
            _ => return None,
        });
    }
    let state = states[0]?;
    states.iter().all(|s| *s == Some(state)).then_some(state)
}

impl Boot {
    fn new(series: Series) -> Self {
        let n = series.entries().len();
        Self {
            series, csv: vec![None; n], dumps: vec![None; n], final_files: vec![None; n],
            armed_and_reset: vec![false; n], shots: vec![None; n], ..Self::default()
        }
    }

    pub fn load(dir: &Path, area: &str) -> Self {
        let Ok(log) = std::fs::read_to_string(dir.join("dsport.log")) else { return Self::new(Series::Normal) };
        let focus = std::fs::read_to_string(dir.join("focus-samples.csv")).ok();
        Self::from_log(&log, focus.as_deref(), area)
    }

    fn from_log(log: &str, focus: Option<&str>, area: &str) -> Self {
        let (camera, section) = match area {
            "4-2" => ("v06", "sec6"),
            "1-1" => ("v01", "sec1"),
            _ => return Self::new(Series::Normal),
        };
        let series = if area == "4-2" && log.lines().any(|line| {
            line.split_once("][host] I: control: note ak start v06 X ")
                .is_some_and(|(_, round)| round.parse::<u64>().is_ok())
        }) {
            Series::EntryCoverage
        } else if area == "4-2" && log.lines().any(|line| {
            line.split_once("][host] I: control: note ak start v06 C ")
                .is_some_and(|(_, round)| round.parse::<u64>().is_ok())
        }) {
            Series::Diagnostic
        } else if log.lines().any(|line| {
            let start = format!("][host] I: control: note ak start {camera} K ");
            line.split_once(start.as_str()).is_some_and(|(_, round)| round.parse::<u64>().is_ok())
        }) {
            Series::PacketDiagnostic
        } else {
            Series::Normal
        };
        let conditions = series.entries();
        let mut result = Self::new(series);
        result.build = log.lines().nth(1)
            .and_then(|line| line.split_once(" (build ")?.1.split_once(')').map(|p| p.0))
            .filter(|s| super::wire::valid_build_id(s)).map(str::to_owned);
        let mut active = None;
        let mut rounds = vec![0; conditions.len()];
        let mut order = 0;
        let mut correct_view = false;
        let mut notes = true;
        let mut pending_profile = None;
        let mut pending_csv = None;
        let mut pending_shot = None;
        let mut final_count = 0;
        let mut published_in_order = true;
        let mut done = false;
        let mut arms = vec![false; conditions.len()];
        let mut before_status = vec![false; conditions.len()];
        let mut preflights = vec![false; conditions.len()];
        for line in log.lines() {
            if let Some(host) = line.split_once("][host] I: ").map(|p| p.1) {
                if let Some(note) = host.strip_prefix("control: note ak ") {
                    let words = note.split_whitespace().collect::<Vec<_>>();
                    match words.as_slice() {
                        ["view", v, s] => {
                            notes &= !correct_view && active.is_none() && order == 0 && *v == camera && *s == section;
                            correct_view = *v == camera && *s == section;
                        }
                        ["start" | "end", v, name, round] => {
                            let Some(i) = series.label_index(name) else { notes = false; continue };
                            let Ok(round) = round.parse::<u64>() else { notes = false; continue };
                            notes &= *v == camera && correct_view && round > 0;
                            if words[0] == "start" {
                                notes &= active.is_none() && i == order;
                                if active.is_some() {
                                    pending_profile = None;
                                    pending_csv = None;
                                    pending_shot = None;
                                }
                                active = Some(i);
                                rounds[i] = round;
                            } else {
                                notes &= active == Some(i) && rounds[i] == round;
                                active = None;
                                order += 1;
                                pending_profile = None;
                                pending_csv = None;
                                pending_shot = None;
                            }
                        }
                        ["done"] => {
                            published_in_order &= !done && active.is_none() && order == conditions.len() && final_count == conditions.len();
                            done = true;
                        }
                        _ => {}
                    }
                } else if let Some(path) = host.strip_prefix("control: native capture ") {
                    let file = basename(path);
                    if let Some(i) = file.strip_suffix(".obs").and_then(|stem| stem.rsplit('-').next()).and_then(|label| series.label_index(label)) {
                        published_in_order &= !done && i == final_count && result.final_files[i].is_none();
                        final_count += 1;
                        result.final_files[i] = Some(file.to_owned());
                    }
                } else if let Some(rest) = host.strip_prefix("native dump ") {
                    let words = rest.split_whitespace().collect::<Vec<_>>();
                    if let [label, "epoch", epoch, ms] = words.as_slice() {
                        if let Some(i) = series.label_index(label) {
                            result.dumps[i] = epoch.parse::<u64>().ok().zip(ms.strip_prefix("write_ms=").and_then(|n| n.parse::<f64>().ok()));
                        }
                    }
                } else if let Some(i) = active {
                    let arm = format!("control: 'native arm {} 8' at flip ", conditions[i].label);
                    if host.strip_prefix(arm.as_str()).is_some_and(|n| n.parse::<u64>().is_ok()) {
                        published_in_order &= !arms[i] && (i == 0 || result.final_files[i - 1].is_some());
                        arms[i] = true;
                    } else if let Some(command) = host.strip_prefix("control: 'native preflight ")
                        .and_then(|s| s.split_once("' at flip ").map(|(command, _)| command))
                    {
                        let expected = super::super::scheduled_preflight(series, conditions[i].label);
                        let valid = arms[i] && !before_status[i] && !result.armed_and_reset[i] && !preflights[i]
                            && expected.is_some_and(|k| command == format!("{} 8", k.name()));
                        published_in_order &= valid;
                        preflights[i] = true;
                    } else if host.starts_with("control: 'status' at flip ") && arms[i] && !result.armed_and_reset[i] {
                        before_status[i] = true;
                    } else if host.strip_prefix("control: 'profile reset' at flip ").is_some_and(|n| n.parse::<u64>().is_ok()) {
                        published_in_order &= !result.armed_and_reset[i] && arms[i];
                        result.armed_and_reset[i] = true;
                    } else if let Some(at) = host.strip_prefix("profile at flip ").and_then(|v| v.strip_suffix(':')).and_then(|n| n.parse::<u64>().ok()) {
                        if pending_profile.is_some() || result.csv[i].is_some() {
                            pending_profile = None;
                            pending_csv = None;
                            result.csv[i] = None;
                        } else {
                            pending_profile = Some(at);
                            pending_csv = None;
                        }
                    } else if let Some(at) = host.strip_prefix("control: 'profile report' at flip ").and_then(|n| n.parse::<u64>().ok()) {
                        if pending_profile.take() == Some(at) {
                            result.csv[i] = pending_csv.take();
                        }
                        pending_csv = None;
                    } else if let Some(shot) = host.strip_prefix("control: 'wshot ").and_then(|s| s.split_once("' at flip ").map(|p| p.0)) {
                        if shot == format!("{area}_{camera}_{}_{}", conditions[i].label, rounds[i]) && result.shots[i].is_none() {
                            pending_shot = Some(i);
                        }
                    }
                }
            } else if let Some(file) = line.trim_start().strip_prefix("flight recorder ").and_then(|s| s.split_once("raw records: ").map(|p| basename(p.1))) {
                if pending_profile.is_some() {
                    // The report header uses FRAMES. The CSV name uses the queued flip.
                    let ordinal = file.strip_prefix("flightrec-").and_then(|s| s.strip_suffix(".csv"));
                    if ordinal.is_some_and(|s| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()))
                        && pending_csv.is_none() {
                        pending_csv = Some(file.to_owned());
                    } else {
                        pending_profile = None;
                        pending_csv = None;
                    }
                }
            } else if let Some(shot) = line.split_once("][vblank] I: window shot of presented frame ").map(|p| p.1) {
                if let Some(i) = pending_shot.take() {
                    if let Some((n, path)) = shot.split_once(": ") {
                        let name = basename(path);
                        if n.parse::<u64>().is_ok() && name == format!("window-{n}.png") {
                            result.shots[i] = Some(name.to_owned());
                        }
                    }
                }
            }
        }
        result.notes = notes && correct_view && order == conditions.len();
        result.published_in_order = published_in_order && done && final_count == conditions.len() && result.armed_and_reset.iter().all(|&v| v);
        result.focus = focus.and_then(|s| read_focus(s, camera, series, &rounds));
        result
    }

    pub fn images(&self, dir: &Path) -> Vec<Option<Image>> {
        self.shots.iter().map(|shot| shot.as_ref().and_then(|file| Image::read(&dir.join(file)))).collect()
    }
}

#[cfg(test)]
mod log_tests {
    use super::*;
    use super::super::wire::WINDOWS;
    use std::fmt::Write;

    #[test]
    fn published_windows_use_the_csv_named_by_each_host_report() {
        let id = "1CF1C8B0C7A74F2DADAE18A892004DA81";
        let host = "[1][host] I:";
        let mut log = format!("startup\n{host} runtime (build {id})\n{host} control: note ak view v01 sec1\n");
        for (i, label) in WINDOWS.iter().enumerate() {
            writeln!(log, "{host} control: note ak start v01 {label} 1").unwrap();
            if i > 0 {
                writeln!(log, "{host} control: native capture native-{}.obs", WINDOWS[i - 1]).unwrap();
            }
            writeln!(log, "{host} control: 'native arm {label} 8' at flip 6001").unwrap();
            writeln!(log, "{host} control: 'profile reset' at flip 6002").unwrap();
            writeln!(log, "{host} profile at flip 6045:").unwrap();
            writeln!(log, "    flight recorder (test); raw records: flightrec-{}.csv", 6046 + i).unwrap();
            writeln!(log, "{host} control: 'profile report' at flip 6045").unwrap();
            writeln!(log, "{host} control: note ak end v01 {label} 1").unwrap();
        }
        let published = format!("{host} control: native capture native-A3.obs");
        let done = format!("{host} control: note ak done");
        let parse = |tail: String| Boot::from_log(&format!("{log}{tail}"), None, "1-1");
        let boot = parse(format!("{published}\n{done}"));
        assert!(boot.notes && boot.published_in_order);
        assert_eq!(boot.build.as_deref(), Some(id));
        assert_eq!(boot.csv[0].as_deref(), Some("flightrec-6046.csv"));
        assert!(!parse(format!("{done}\n{published}")).published_in_order);
    }

    #[test]
    fn entry_series_focus_and_dump_order_include_x_and_e() {
        let host = "[1][host] I:";
        let mut log = format!("startup
{host} runtime (build 1CF1C8B0C7A74F2DADAE18A892004DA81)
{host} control: note ak view v06 sec6
");
        let mut focus = String::from("stretch,yes,no
");
        let schedule = ["X", "E", "A", "O", "A2", "S", "A3"];
        for (i, label) in schedule.into_iter().enumerate() {
            writeln!(log, "{host} control: note ak start v06 {label} 1").unwrap();
            if i != 0 {
                writeln!(log, "{host} control: native capture native-{}.obs", schedule[i - 1]).unwrap();
            }
            writeln!(log, "{host} control: 'native arm {label} 8' at flip 100").unwrap();
            if label == "S" {
                writeln!(log, "{host} control: 'native preflight packets 8' at flip 100").unwrap();
            }
            writeln!(log, "{host} control: 'status' at flip 102").unwrap();
            writeln!(log, "{host} control: 'profile reset' at flip 103").unwrap();
            writeln!(log, "{host} control: note ak end v06 {label} 1").unwrap();
            writeln!(focus, "v06|{label}|1,0,1").unwrap();
        }
        writeln!(log, "{host} control: native capture native-A3.obs
{host} control: note ak done").unwrap();
        let boot = Boot::from_log(&log, Some(&focus), "4-2");
        assert_eq!(boot.series, Series::EntryCoverage);
        assert_eq!(boot.series.label_index("A"), Some(2));
        assert_eq!(boot.focus, Some(false));
        assert!(boot.notes && boot.published_in_order);
        let mixed = focus.replace("v06|E|1,0,1", "v06|E|1,1,0");
        assert_eq!(Boot::from_log(&log, Some(&mixed), "4-2").focus, None);
        let unexpected = log.replace("native preflight packets 8", "native preflight hits 8");
        assert!(!Boot::from_log(&unexpected, Some(&focus), "4-2").published_in_order);
    }

    #[test]
    fn picture_floor_uses_only_rgb_channels() {
        let pixel = |rgba: [u8; 4]| Image { size: [1, 1], stride: 5, raw: [&[0][..], &rgba].concat() };
        let a = pixel([0; 4]);
        assert_eq!(a.compare(&pixel([0, 0, 0, 255])), Some([0.0, 0.0]));
        assert_eq!(a.compare(&pixel([9, 0, 0, 0])), Some([3.0, 1.0 / 3.0]));
    }
}

pub(super) struct Image {
    size: [usize; 2],
    stride: usize,
    raw: Vec<u8>,
}

impl Image {
    // The runtime writes unfiltered RGBA8 PNGs. Bound the expansion before
    // reading the pixels and exclude PNG scanline filter bytes from the diff.
    fn read(path: &Path) -> Option<Self> {
        let info = std::fs::metadata(path).ok()?;
        if info.len() > 128 << 20 {
            return None;
        }
        let bytes = std::fs::read(path).ok()?;
        if bytes.get(..8)? != b"\x89PNG\r\n\x1a\n" || bytes.get(12..16)? != b"IHDR"
            || bytes.get(8..12)? != 13u32.to_be_bytes() || bytes.get(24..29)? != [8, 6, 0, 0, 0]
        {
            return None;
        }
        let read = |at: usize| Some(u32::from_be_bytes(bytes.get(at..at.checked_add(4)?)?.try_into().ok()?) as usize);
        let size = [read(16)?, read(20)?];
        if size.iter().any(|&v| !(1..=8192).contains(&v)) {
            return None;
        }
        let stride = size[0].checked_mul(4)?.checked_add(1)?;
        let length = stride.checked_mul(size[1])?;
        let mut at = 33usize;
        let mut compressed = Vec::new();
        loop {
            let len = read(at)?;
            let kind = bytes.get(at + 4..at + 8)?;
            let data_end = (at + 8).checked_add(len)?;
            if kind == b"IDAT" {
                compressed.extend_from_slice(bytes.get(at + 8..data_end)?);
            }
            at = data_end.checked_add(4)?;
            if kind == b"IEND" {
                if len != 0 || at != bytes.len() {
                    return None;
                }
                break;
            }
        }
        let raw = miniz_oxide::inflate::decompress_to_vec_zlib_with_limit(&compressed, length).ok()?;
        if raw.len() != length || raw.chunks_exact(stride).any(|row| row[0] != 0) {
            return None;
        }
        Some(Self { size, stride, raw })
    }

    fn compare(&self, other: &Self) -> Option<[f64; 2]> {
        if self.size != other.size {
            return None;
        }
        let mut sum = 0u64;
        let mut over = 0u64;
        for (a, b) in self.raw.chunks_exact(self.stride).zip(other.raw.chunks_exact(self.stride)) {
            for (left, right) in a[1..].chunks_exact(4).zip(b[1..].chunks_exact(4)) {
                for channel in 0..3 {
                    let diff = left[channel].abs_diff(right[channel]);
                    sum += u64::from(diff);
                    over += u64::from(diff > 8);
                }
            }
        }
        let channels = (3 * self.size[0] * self.size[1]) as f64;
        Some([sum as f64 / channels, over as f64 / channels])
    }
}

pub(super) fn picture_differences(series: Series, win: &str, images: &[Option<Image>]) -> Option<[[f64; 2]; 3]> {
    let get = |label| images.get(series.label_index(label)?)?.as_ref();
    let a = get("A")?;
    let a2 = get("A2")?;
    let on = get(win)?;
    Some([a.compare(a2)?, on.compare(a)?, on.compare(a2)?])
}


pub(super) fn bracket_miss(code: u64) -> &'static str {
    match code {
        0 => "bracketed",
        1 => "unseen",
        2 => "scratch_miss",
        3 => "accepted_receipt_missing",
        4 => "legacy_candidate_rejected",
        5 => "reference_full",
        6 => "timing_only",
        7 => "counters_changed",
        8 => "unordered_samples",
        9 => "over_2000us",
        _ => "unknown",
    }
}

pub(super) struct Reference {
    pub flip: u64,
    pub counts: [u64; 4],
    pub us: f64,
    pub status: &'static str,
}

pub(super) fn reference(cap: &Capture) -> Vec<Reference> {
    if super::super::has_accepted_edges(cap.meta.version) {
        if cap.meta.quiet {
            return Vec::new();
        }
        return fixed_reference(cap);
    }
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

fn fixed_reference(cap: &Capture) -> Vec<Reference> {
    let endpoint = |boundary: &Boundary| {
        if boundary.miss != 0 || cap.meta.frequency == 0 {
            return None;
        }
        let [before, after] = boundary.samples;
        let a = cap.reference.get(usize::try_from(before).ok()?)?;
        let b = cap.reference.get(usize::try_from(after).ok()?)?;
        let width = b[7].checked_sub(a[0])?;
        if before >= after || a[1] != a[6] || b[1] != b[6]
            || a[6].checked_add(1) != Some(boundary.sequence) || b[1] != boundary.sequence
            || a[2..6] != b[2..6] || a[0] > a[7] || b[0] > b[7]
            || a[7] > boundary.tick || boundary.tick > b[0] || a[7] >= b[0]
            || width != boundary.width
            || u128::from(width) * 1_000_000 > u128::from(cap.meta.frequency) * 2_000
        {
            return None;
        }
        Some((width, [b[2], b[3], b[4], b[5]]))
    };
    let Some(boundaries) = cap.meta.boundaries.get(..9) else { return Vec::new() };
    boundaries.windows(2).map(|pair| {
        let flip = pair[1].sequence;
        if let (Some((a, before)), Some((b, after))) = (endpoint(&pair[0]), endpoint(&pair[1])) {
            if (0..4).all(|i| before[i] <= after[i]) {
                return Reference {
                    flip,
                    counts: std::array::from_fn(|i| after[i] - before[i]),
                    us: a.max(b) as f64 * 1_000_000.0 / cap.meta.frequency as f64,
                    status: "bracketed",
                };
            }
        }
        Reference { flip, counts: [U; 4], us: f64::NAN, status: "missing" }
    }).collect()
}

pub(super) struct Frames;

impl Frames {
    pub fn measure(dir: &Path, file: Option<&str>, cap: &Capture) -> Cost {
        Self::matched(dir, file, cap).unwrap_or_else(|reason| Cost { reason, ..Cost::default() })
    }

    fn matched(dir: &Path, file: Option<&str>, cap: &Capture) -> Result<Cost, &'static str> {
        if !super::super::has_accepted_edges(cap.meta.version) {
            return Err("missing_accepted_to_shown_edge");
        }
        let contents = std::fs::read_to_string(dir.join(file.ok_or("missing_profile_csv")?)).map_err(|_| "unreadable_profile_csv")?;
        Self::from_csv(&contents, cap)
    }

    pub(super) fn from_csv(contents: &str, cap: &Capture) -> Result<Cost, &'static str> {
        let boundaries = cap.meta.boundaries.get(..9).ok_or("missing_accepted_to_shown_edge")?;
        if cap.meta.frequency == 0 || ["flip_bounds", "fixed_boundary_table", "contradictory_detail_flip", "window_level_or_epoch"]
            .iter().any(|reason| cap.faults.contains(*reason)) {
            return Err("invalid_fixed_display_window");
        }
        let edges = boundaries.iter().copied().map(Boundary::edge).collect::<Option<Vec<_>>>().ok_or("missing_accepted_to_shown_edge")?;
        let next_edge = |a: &[u64; 6], b: &[u64; 6]| {
            a[0].checked_add(1) == Some(b[0]) && a[1] == b[1]
                && a[3] < b[3] && a[4] < b[4] && a[5] < b[5]
        };
        if !edges.windows(2).all(|p| next_edge(&p[0], &p[1])) {
            return Err("intervening_or_stale_presentation");
        }
        if cap.meta.quiet {
            let guard = cap.meta.boundaries.get(9).copied().and_then(Boundary::edge)
                .ok_or("missing_accepted_to_shown_edge")?;
            if !next_edge(&edges[8], &guard) {
                return Err("intervening_or_stale_presentation");
            }
        }
        let mut lines = contents.lines();
        let headings = lines.next().ok_or("empty_profile_csv")?.split(',').collect::<Vec<_>>();
        let wanted = [
            "flip", "interval_ms", "gpu_busy", "cp_frame", "cp_w_workers", "cp_w_slot", "cp_w_foreign", "cp_cpu",
            "native_prev_ordinal", "native_prev_generation", "native_prev_submission",
            "native_prev_cp_tick", "native_prev_present_tick", "native_prev_shown_tick",
            "native_end_ordinal", "native_end_generation", "native_end_submission",
            "native_end_cp_tick", "native_end_present_tick", "native_end_shown_tick",
        ];
        let cols = wanted.map(|name| {
            let mut matches = headings.iter().enumerate().filter(|(_, col)| **col == name);
            let i = matches.next()?.0;
            matches.next().is_none().then_some(i)
        }).into_iter().collect::<Option<Vec<_>>>().ok_or("profile_csv_columns")?;
        let title_late_col = headings.iter().position(|&name| name == "path_title_late");
        let mut title_late = Vec::with_capacity(8);
        let mut values = Vec::<[f64; 7]>::with_capacity(8);
        let mut interval_sum_ticks = 0u128;
        let mut last = None;
        for (line_no, line) in lines.enumerate() {
            let cells = line.split(',').collect::<Vec<_>>();
            let read = |i: usize| cells.get(cols[i]).copied();
            let ordinal = read(0).and_then(|v| v.parse::<u64>().ok()).ok_or("profile_csv_ordinal")?;
            let Some(i) = edges[1..].iter().position(|e| e[0] == ordinal) else { continue };
            if i != values.len() || last.is_some_and(|n| line_no != n + 1) {
                return Err("duplicate_or_unordered_profile_row");
            }
            let given = (8..20).map(|i| read(i)?.parse::<u64>().ok()).collect::<Option<Vec<_>>>().ok_or("missing_profile_edge")?;
            if !given.into_iter().eq(edges[i..=i + 1].iter().flatten().copied()) {
                return Err("conflicting_profile_edge");
            }
            let nums = (1..8).map(|i| read(i)?.parse::<f64>().ok().filter(|v| v.is_finite() && *v >= 0.0))
                .collect::<Option<Vec<_>>>().ok_or("nonfinite_profile_value")?;
            let expect = |field| (edges[i + 1][field] - edges[i][field]) as f64 * 1_000.0 / cap.meta.frequency as f64;
            if nums[0] <= 0.0 || (nums[0] - expect(4)).abs() > 0.000_501 || (nums[2] - expect(3)).abs() > 0.000_501 {
                return Err("profile_edge_interval_mismatch");
            }
            let us = nums[0] * 1_000.0;
            if us >= i64::MAX as f64 || (us - us.round()).abs() > 0.000_001 {
                return Err("profile_interval_precision");
            }
            interval_sum_ticks += u128::from(edges[i + 1][4] - edges[i][4]);
            if let Some(value) = title_late_col.and_then(|col| cells.get(col))
                .and_then(|v| v.parse::<f64>().ok()).filter(|v| v.is_finite() && *v >= 0.0)
            {
                title_late.push(value);
            }
            values.push(nums.try_into().unwrap());
            last = Some(line_no);
        }
        if values.len() != 8 {
            return Err("missing_ending_profile_row");
        }
        let mut times = values.iter().map(|v| v[0]).collect::<Vec<_>>();
        times.sort_unstable_by(f64::total_cmp);
        let n = times.len();
        let mean = |i| values.iter().map(|v| v[i]).sum::<f64>() / n as f64;
        Ok(Cost {
            n, interval_sum_ticks: Some(interval_sum_ticks), frequency: cap.meta.frequency,
            mean: interval_sum_ticks as f64 * 1_000.0 / (n as f64 * cap.meta.frequency as f64),
            median: (times[3] + times[4]) / 2.0, p95: times[(n * 95).div_ceil(100) - 1],
            title_late: if title_late.len() == n { title_late.iter().sum::<f64>() / n as f64 } else { f64::NAN },
            title_late_max: if title_late.len() == n { title_late.into_iter().fold(0.0, f64::max) } else { f64::NAN },
            gpu: mean(1), cp: mean(2), worker: mean(3), slot: mean(4), foreign: mean(5), cp_cpu: mean(6), reason: "matched",
        })
    }
}

pub(super) struct Cost {
    pub n: usize,
    pub interval_sum_ticks: Option<u128>,
    pub frequency: u64,
    pub mean: f64,
    pub median: f64,
    pub p95: f64,
    pub gpu: f64,
    pub cp: f64,
    pub worker: f64,
    pub slot: f64,
    pub foreign: f64,
    pub cp_cpu: f64,
    pub title_late: f64,
    pub title_late_max: f64,
    pub reason: &'static str,
}

impl Default for Cost {
    fn default() -> Self {
        Self {
            n: 0, interval_sum_ticks: None, frequency: 0, mean: f64::NAN, median: f64::NAN, p95: f64::NAN, gpu: f64::NAN,
            cp: f64::NAN, worker: f64::NAN, slot: f64::NAN, foreign: f64::NAN, cp_cpu: f64::NAN,
            title_late: f64::NAN, title_late_max: f64::NAN, reason: "missing_capture",
        }
    }
}
