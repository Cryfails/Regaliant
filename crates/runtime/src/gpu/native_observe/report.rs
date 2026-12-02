use super::{Tag, U, code, incomplete};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt::Write;
use std::path::{Path, PathBuf};

#[cfg(test)]
mod fixtures;
mod measure;
mod reconcile;
mod repeat;
mod resources;
mod tables;
mod wire;

use crate::gpu::core2::rcsc;
use code::disposition as d;
use measure::{Checks, Cost, Frames, Reference};
use reconcile::{DISPATCH, DRAW, Join, Lower, SIDE, kind};
use tables::{print_aux, print_lower, print_repeat};
use wire::{Capture, LEVELS, WINDOWS};

const TARGETS: [u64; 6] = [
    rcsc::C_IND as u64,
    rcsc::C_SHADER as u64,
    rcsc::C_MEM as u64,
    rcsc::C_HAZARD as u64,
    rcsc::C_DESC as u64,
    rcsc::C_TRACK as u64,
];

fn num(v: u64) -> String {
    if v == U { "unknown".into() } else { v.to_string() }
}

fn hex(v: u64) -> String {
    if v == U { "unknown".into() } else { format!("{v:#x}") }
}

fn dimension(v: u64) -> String {
    if v == U { "all".into() } else { v.to_string() }
}

fn token(s: &str) -> String {
    s.chars().map(|c| if c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.' | '/') { c } else { '_' }).collect()
}

fn pct(n: u128, d: u128) -> String {
    if d == 0 { "unexercised".into() } else { format!("{:.2}", n as f64 / d as f64 * 100.0) }
}

fn ms(ticks: u128, hz: u64) -> f64 {
    ticks as f64 * 1000.0 / hz as f64
}

fn show_ms(n: f64) -> String {
    if n.is_finite() { format!("{n:.3}") } else { "unknown".into() }
}

fn class(n: u64) -> String {
    match n {
        n if n == u64::from(rcsc::C_IND) => "indirect_arguments",
        n if n == u64::from(rcsc::C_SHADER) => "shader_prepare",
        n if n == u64::from(rcsc::C_MEM) => "buffer_texture_sync",
        n if n == u64::from(rcsc::C_HAZARD) => "image_hazards",
        n if n == u64::from(rcsc::C_DESC) => "descriptors_binding",
        n if n == u64::from(rcsc::C_TRACK) => "write_tracking",
        U => "all",
        n => return n.to_string(),
    }
    .into()
}

fn detail(out: &mut String, view: &str, window: &str, kind: &str, value: &str) {
    let _ = writeln!(out, "OBS DETAIL view={view} window={window} kind={kind} value={value}");
}

#[derive(Clone, Copy, Default)]
struct Cover {
    executed: u64,
    explained: u64,
    ambiguous: u64,
}

impl Cover {
    fn add(&mut self, join: Join) {
        self.executed += 1;
        self.explained += matches!(join, Join::Explained(_)) as u64;
        self.ambiguous += (join == Join::Ambiguous) as u64;
    }

    fn unexplained(&self) -> u64 {
        self.executed - self.explained - self.ambiguous
    }
}

#[derive(Clone, Copy, Default)]
struct Time {
    explained: u128,
    total: u128,
    ambiguous: u128,
    raw: u128,
    excluded: u128,
    raw_unknown: u64,
}

impl Time {
    fn add(&mut self, n: u64, join: Join) {
        let n = u128::from(n);
        self.total += n;
        if matches!(join, Join::Explained(_)) {
            self.explained += n;
        }
        if join == Join::Ambiguous {
            self.ambiguous += n;
        }
    }

    fn merge(&mut self, t: Self) {
        self.explained += t.explained;
        self.total += t.total;
        self.ambiguous += t.ambiguous;
    }
}

#[derive(Default)]
struct Family {
    cover: Cover,
    unchecked: u64,
    effects: u64,
    resources: u64,
    target: Time,
}

#[derive(Default)]
struct Gap {
    commands: u64,
    uses: u64,
    ticks: u128,
    owners: usize,
}

type GapKey = (u64, u64, String, u64, String, String);
type CoverageKey = (u64, u64, String, u64);

#[derive(Default)]
struct Summary {
    valid: bool,
    cover: BTreeMap<CoverageKey, Cover>,
    totals: BTreeMap<u64, Cover>,
    classes: BTreeMap<(CoverageKey, u64), Time>,
    target: BTreeMap<(u64, u64), Time>,
    family: BTreeMap<String, Family>,
    gaps: BTreeMap<GapKey, Gap>,
    unknown_cardinality: bool,
    untimed: bool,
}

fn classify_time(cap: &Capture, lower: &Lower, report: &mut Summary, out: &mut String, view: &str) {
    let mut by_id = HashMap::new();
    let mut by_packet: HashMap<_, Vec<_>> = HashMap::new();
    for c in &lower.commands {
        by_id.insert(c.id, c);
        by_packet.entry(c.origin.packet).or_default().push(c);
    }
    let mut recorder = BTreeMap::<_, Time>::new();
    let mut observed = 0;
    for row in cap.rows.iter().filter(|r| r.tag == Tag::Class as u16) {
        let [reported_kind, class_id, ticks, _, op, disp, ..] = row.w;
        let anchor = if op == U || op == 0 { row.parent } else { op };
        let member = by_id.get(&anchor).copied();
        let packet = cap.get(anchor).filter(|r| r.tag == Tag::Packet as u16).or_else(|| cap.ancestor(row, Tag::Packet));
        let group = packet.and_then(|r| by_packet.get(&r.id)).map_or(&[][..], Vec::as_slice);
        let Some(flip) = cap.flip(row.tick) else {
            report.untimed |= member.is_some_and(|c| c.flip.is_some());
            continue;
        };
        let candidate = member.or_else(|| match group {
            [c] => Some(*c),
            _ => None,
        });
        let k = candidate.map(|c| c.kind).or_else(|| packet.map(|r| r.w[6])).filter(|&kind| kind == reported_kind).unwrap_or(U);
        let q = candidate.map(|c| c.origin.q).or_else(|| packet.and_then(|p| lower.origins.get(&p.id)).map(|o| o.q)).unwrap_or(U);
        let mut families = group.iter().filter(|c| c.kind == k).map(|c| c.family.as_str()).collect::<BTreeSet<_>>();
        let family = candidate
            .map(|c| c.family.clone())
            .unwrap_or_else(|| if families.len() == 1 { families.pop_first().unwrap().into() } else { "unknown".into() });
        if ticks == U {
            report.untimed = true;
            continue;
        }
        let timing = cap
            .children(row.id, Tag::Words)
            .filter(|r| r.w[0] == code::words::TIMING && r.w[1] == 0)
            .filter_map(|r| cap.definition(r.id, code::words::TIMING))
            .collect::<Vec<_>>();
        let reading = if let [fields] = timing.as_slice() {
            match fields.as_slice() {
                [raw, excluded, attempt, ordinal] if raw.checked_sub(*excluded) == Some(ticks) => {
                    Some((*raw, *excluded, *attempt, *ordinal))
                }
                _ => None,
            }
        } else {
            None
        };
        report.untimed |= reading.is_none() || class_id == U || disp == d::UNPROVEN || k == U;
        let explicit_scope = member.is_some_and(|c| {
            let attempt = cap.get(c.id).map_or(U, |r| r.w[7]);
            c.executed
                && c.kind == k
                && c.flip == Some(flip)
                && row.parent == c.id
                && reading.is_some_and(|(_, _, a, o)| a == attempt && o == c.ordinal)
                && cap.flips.iter().find(|f| f.n == flip).is_some_and(|f| row.tick.saturating_sub(f.begin) >= ticks)
        }) && matches!(disp, d::KEPT | d::OBSERVED | d::COMPLETE);
        let shared_owner = (disp == d::CONDITIONAL
            && member.is_none()
            && packet.is_some_and(|r| row.parent == r.id)
            && reading.is_some()
            && !group.is_empty())
        .then(|| {
            let c = group[0];
            matches!(c.join, Join::Explained(_)).then_some(c.join).filter(|&join| {
                let count = group.len() as u64;
                let ordinals = group.iter().map(|c| c.ordinal).collect::<BTreeSet<_>>();
                ordinals.len() == group.len()
                    && ordinals.last().is_some_and(|&last| last.checked_add(1) == Some(count))
                    && group
                        .iter()
                        .all(|c| c.join == join && c.executed && c.count == count && c.kind == k && c.flip == Some(flip))
            })
        })
        .flatten();
        let join = if let Some(join) = shared_owner {
            join
        } else if explicit_scope {
            member.unwrap().join
        } else if group.iter().any(|c| c.join == Join::Ambiguous) {
            Join::Ambiguous
        } else {
            Join::Unowned
        };
        let disposition = if candidate.is_some_and(|c| c.discarded) {
            "discarded"
        } else if candidate.is_some_and(|c| c.outcome == d::REJECTED) {
            "rejected"
        } else if matches!(join, Join::Explained(_)) {
            "explained"
        } else if join == Join::Ambiguous {
            "ambiguous"
        } else if disp == d::CONDITIONAL || member.is_none() && !group.is_empty() {
            "shared"
        } else {
            "unowned"
        };
        let class_row = report.classes.entry(((flip, q, family.clone(), k), class_id)).or_default();
        class_row.add(ticks, join);
        if let Some((raw, excluded, _, _)) = reading {
            class_row.raw += u128::from(raw);
            class_row.excluded += u128::from(excluded);
        } else {
            class_row.raw_unknown += 1;
        }
        recorder.entry((flip, q, family.clone(), k, class_id, row.writer, disposition)).or_default().add(ticks, join);
        if TARGETS.contains(&class_id) {
            observed += 1;
            report.target.entry((k, class_id)).or_default().add(ticks, join);
            report.family.entry(family.clone()).or_default().target.add(ticks, join);
            if !matches!(join, Join::Explained(_)) {
                let site = candidate.map_or(U, |c| site(cap, c.join).unwrap_or(c.writer_site));
                let why = gap_reason(candidate, disposition);
                let gap = report.gaps.entry((q, site, family, k, "recorder".into(), why)).or_default();
                gap.ticks += u128::from(ticks);
                gap.owners = gap.owners.max(candidate.map_or(0, |c| c.candidates));
            }
        }
    }
    report.untimed |= observed == 0;
    for ((flip, q, family, k, c, w, disp), ticks) in recorder {
        detail(
            out,
            view,
            &cap.meta.label,
            "recorder",
            &format!(
                "flip={flip},q={},family={family},kind={},class={},writer={w},disposition={disp},ticks={}",
                num(q),
                kind(k),
                class(c),
                ticks.total
            ),
        );
    }
}

fn gap_reason(c: Option<&reconcile::Command>, reason: &str) -> String {
    if let Some(c) = c.filter(|c| c.kind == DISPATCH && c.program != "unknown") {
        format!("{reason}:{}", c.program)
    } else {
        reason.into()
    }
}

fn site(cap: &Capture, join: Join) -> Option<u64> {
    match join {
        Join::Explained(owner) | Join::Incomplete(owner) => cap.get(owner).map(|r| r.w[0]),
        _ => None,
    }
}

fn evaluate(cap: &Capture, lower: &Lower, res: &resources::Resources, out: &mut String, view: &str) -> Summary {
    let mut summary = Summary::default();
    for c in lower.commands.iter().filter(|c| c.flip.is_some()) {
        if matches!(c.kind, DRAW | DISPATCH) && c.executed {
            let key = (c.flip.unwrap(), c.origin.q, c.family.clone(), c.kind);
            summary.cover.entry(key).or_default().add(c.join);
            summary.totals.entry(c.kind).or_default().add(c.join);
            let family = summary.family.entry(c.family.clone()).or_default();
            family.cover.add(c.join);
            family.unchecked += matches!(c.join, Join::Incomplete(_)) as u64;
            family.resources += res.unresolved.get(&c.id).copied().unwrap_or(0) + res.unchecked.contains(&c.id) as u64;
            if !matches!(c.join, Join::Explained(_)) {
                let gap = summary
                    .gaps
                    .entry((
                        c.origin.q,
                        site(cap, c.join).unwrap_or(c.writer_site),
                        c.family.clone(),
                        c.kind,
                        "command".into(),
                        gap_reason(Some(c), c.reason),
                    ))
                    .or_default();
                gap.commands += 1;
                gap.owners = gap.owners.max(c.candidates);
            }
        } else if c.kind == SIDE
            && (c.executed || c.outcome == d::OBSERVED || c.outcome == d::UNPROVEN)
            && !matches!(c.join, Join::Explained(_))
        {
            summary.family.entry(c.family.clone()).or_default().effects += 1;
        }
        if c.executed && c.count == U || c.ordinal == U && matches!(c.outcome, d::KEPT | d::PENDING) {
            summary.unknown_cardinality = true;
        }
    }
    for ((q, k, family, resource, why), uses) in &res.details {
        summary.gaps.entry((*q, U, family.clone(), *k, resource.clone(), (*why).into())).or_default().uses += uses;
    }
    for row in cap.rows.iter().filter(|r| r.tag == Tag::Gap as u16 && cap.flip(r.tick).is_some()) {
        let [reason, site, kind, family, resource, _, _, candidates] = row.w;
        let q = cap.ancestor(row, Tag::Packet).and_then(|p| lower.origins.get(&p.id)).map_or(U, |o| o.q);
        let gap = summary.gaps.entry((q, site, num(family), kind, num(resource), format!("wire_{}", hex(reason)))).or_default();
        if candidates != U {
            gap.owners = gap.owners.max(candidates as usize);
        }
    }
    classify_time(cap, lower, &mut summary, out, view);
    summary
}

#[derive(Default)]
struct Window {
    reference: Vec<Reference>,
    summary: Summary,
    cost: Cost,
    complete: bool,
    queues: bool,
    fingerprints: bool,
    drops: Option<u128>,
    reference_ok: bool,
    shared_frames: bool,
    hz: u64,
    identity: Option<((u64, u64), u64, u64, u64, String, String)>,
    detail: String,
}

fn window_paths(dir: &Path) -> (BTreeMap<String, Vec<PathBuf>>, bool) {
    let mut result = BTreeMap::<_, Vec<_>>::new();
    let Ok(files) = std::fs::read_dir(dir) else { return (result, false) };
    let mut clean = true;
    for entry in files {
        let Ok(entry) = entry else {
            clean = false;
            continue;
        };
        let path = entry.path();
        let ext = path.extension().and_then(|n| n.to_str());
        if !matches!(ext, Some("obs" | "partial")) {
            continue;
        }
        let label = path.file_stem().and_then(|s| s.to_str()).and_then(|s| s.rsplit('-').next());
        if let Some(label) = label.filter(|n| WINDOWS.contains(n)) {
            result.entry(label.to_string()).or_default().push(path);
        } else {
            clean = false;
        }
    }
    (result, clean)
}

fn load_view(dir: &Path, view: &str) -> [Window; 4] {
    let (paths, clean) = window_paths(dir);
    std::array::from_fn(|i| {
        let label = WINDOWS[i];
        let mut window = Window::default();
        let info = &mut window.detail;
        let Some([file]) = paths.get(label).map(Vec::as_slice) else {
            detail(
                info,
                view,
                label,
                "read",
                if paths.contains_key(label) { "duplicate_or_partial_capture" } else { "missing_capture" },
            );
            return window;
        };
        if file.extension().and_then(|s| s.to_str()) != Some("obs") {
            detail(info, view, label, "read", "partial_capture");
            return window;
        }
        let cap = match Capture::load(file) {
            Ok(cap) => cap,
            Err(e) => {
                detail(info, view, label, "read", &token(&e));
                return window;
            }
        };
        let m = &cap.meta;
        let [first, last, _] = m.numbers;
        window.hz = m.frequency;
        window.drops = Some(m.drops());
        window.fingerprints = m.fingerprints();
        window.identity = Some((m.boot, m.epoch, m.reset, m.stop, m.revision.clone(), m.build.clone()));
        window.shared_frames = m.flags & incomplete::SHARED_FRAMES != 0;
        window.reference = measure::reference(&cap);
        window.reference_ok =
            !window.shared_frames && window.reference.len() == 8 && window.reference.iter().all(|r| r.status == "bracketed");
        // The CSV keys on VideoOut's shown ordinal. V1 carries CP numbers
        // and reserve tickets. Neither is a proven display ordinal.
        window.cost = Frames::measure(dir, &[]);
        detail(info, view, label, "frame_alignment", "missing_accepted_to_shown_edge");
        for f in &cap.flips {
            detail(
                info,
                view,
                label,
                "accepted_flip",
                &format!("cp={},ticket={},begin={},end={}", f.n, num(f.ticket), f.begin, f.end),
            );
        }
        let lower = if m.level == 0 { Lower::default() } else { reconcile::lower(&cap) };
        window.queues = m.flags & (incomplete::QUEUE | incomplete::BATCH) == 0
            && !lower.faults.contains("unsettled_root")
            && !lower.faults.contains("submit_without_root")
            && !cap.faults.contains("queue_witness")
            && !cap.faults.contains("queue_manifest");
        let matched = m.level == 0 || window.reference_ok && reference_matches(&window.reference, &lower);
        window.complete = clean
            && cap.faults.is_empty()
            && lower.faults.is_empty()
            && m.label == label
            && m.level == LEVELS[i]
            && m.flags & !incomplete::SHARED_FRAMES == 0
            && matched;
        let _ = writeln!(
            info,
            "OBS WINDOW view={view} window={label} level={} first={} last={} flips={} queues={} writers={} rows={} bytes={} history_bytes={} drops={} incomplete={}",
            m.level,
            num(first),
            num(last),
            m.intervals,
            m.queues.len(),
            m.writers.iter().filter(|w| w[1] != 0 || w[3] != 0).count(),
            cap.rows.len(),
            cap.file_bytes,
            cap.history_bytes,
            m.drops(),
            m.flags
        );
        detail(
            info,
            view,
            label,
            "capture",
            &format!(
                "file={},revision={},build={},cmd_trim={},detail_budget={},history_budget={},reference_budget={},peak_bytes={}",
                token(file.file_name().and_then(|s| s.to_str()).unwrap_or("unknown")),
                token(&m.revision),
                token(&m.build),
                m.trim,
                m.memory[0],
                m.memory[1],
                m.memory[2],
                m.memory[3]
            ),
        );
        for why in cap.faults.iter().chain(&lower.faults) {
            detail(info, view, label, "validity_failure", why);
        }
        if window.shared_frames {
            detail(info, view, label, "validity_failure", "shared_FRAMES_no_accepted_boundary");
        } else if !matched {
            detail(info, view, label, "validity_failure", "unreconciled_executor_counts");
        }
        for w in m.writers.iter().filter(|w| w[1] != 0 || w[3] != 0) {
            let _ = writeln!(
                info,
                "OBS BUFFER window={label} writer={} rows={} pages={} high_water_bytes={} overflow=unknown reentrant=unknown no_writer=unknown definition_overflow=unknown",
                w[0],
                w[1] + w[3],
                w[2] + w[4],
                (w[1] + w[3]) * super::ROW_BYTES as u64
            );
        }
        detail(info, view, label, "drops", &m.drops.iter().map(u64::to_string).collect::<Vec<_>>().join(","));
        for r in &window.reference {
            let [cp_draw, cp_dispatch, exec_draw, exec_dispatch] = r.counts.map(num);
            let _ = writeln!(
                info,
                "OBS REF view={view} window={label} flip={} cp_draw={cp_draw} cp_dispatch={cp_dispatch} exec_draw={exec_draw} exec_dispatch={exec_dispatch} bracket_us={:.3} status={}",
                r.flip, r.us, r.status
            );
        }
        if m.level == 1 {
            let resources = resources::collect(&cap, &lower);
            window.summary = evaluate(&cap, &lower, &resources, info, view);
            print_lower(info, view, &cap, &lower);
            print_aux(info, view, &cap, &lower, &resources);
        } else if m.level == 2 {
            print_repeat(info, view, &cap, &lower);
        }
        window
    })
}

fn reference_matches(reference: &[Reference], lower: &Lower) -> bool {
    let mut counts = BTreeMap::<u64, [u64; 2]>::new();
    for c in lower.commands.iter().filter(|c| c.kind < SIDE && c.executed) {
        if let Some(flip) = c.flip {
            counts.entry(flip).or_default()[c.kind as usize] += 1;
        }
    }
    reference.iter().all(|r| counts.get(&r.flip).copied().unwrap_or_default() == [r.counts[2], r.counts[3]])
}

fn control_match(windows: &[Window; 4]) -> bool {
    let Some(identities) = windows.iter().map(|w| w.identity.as_ref()).collect::<Option<Vec<_>>>() else {
        return false;
    };
    identities.windows(2).all(|p| {
        let ((boot, epoch, _, stop, rev, build), (next_boot, next_epoch, reset, _, next_rev, next_build)) = (p[0], p[1]);
        boot == next_boot && epoch.checked_add(1) == Some(*next_epoch) && stop <= reset && rev == next_rev && build == next_build
    })
}

fn values(w: &Window, i: usize) -> Vec<u64> {
    w.reference.iter().map(|r| r.counts[i]).collect()
}

fn describe(values: &[u64]) -> String {
    values.iter().copied().map(num).collect::<Vec<_>>().join(",")
}

fn envelope(a: &[u64], a2: &[u64], observed: &[u64]) -> (String, bool) {
    if [a, a2, observed].iter().any(|v| v.len() != 8 || v.contains(&U)) {
        return ("insufficient".into(), false);
    }
    let low = a.iter().chain(a2).copied().min().unwrap();
    let high = a.iter().chain(a2).copied().max().unwrap();
    (format!("{low}..{high}"), observed.iter().all(|n| (low..=high).contains(n)))
}

fn write_validity(out: &mut String, view: &str, windows: &mut [Window; 4], checks: &Checks, same_revision: bool) {
    let consistent = same_revision && control_match(windows);
    let draw = windows.each_ref().map(|w| values(w, 2));
    let dispatch = windows.each_ref().map(|w| values(w, 3));
    let reference = windows.each_ref().map(|w| w.reference_ok);
    let controls_ok = windows[0].complete && windows[2].complete && reference[0] && reference[2];
    for (i, window) in windows.iter_mut().enumerate() {
        let name = WINDOWS[i];
        let picture = checks.picture(view, name);
        let (draw_spread, draw_ok) = envelope(&draw[0], &draw[2], &draw[i]);
        let (dispatch_spread, dispatch_ok) = envelope(&dispatch[0], &dispatch[2], &dispatch[i]);
        let fingerprints = window.fingerprints;
        let complete = consistent && window.complete && window.reference_ok && controls_ok;
        let zero_drops = window.drops == Some(0);
        let hard_invalid = !consistent
            || !zero_drops
            || !window.queues
            || !fingerprints
            || matches!(picture, "missing" | "invalid" | "fail" | "focus")
            || (!window.shared_frames && !window.complete && window.reference_ok);
        let result = if hard_invalid {
            "invalid"
        } else if !complete || picture == "unknown" {
            "insufficient"
        } else if draw_ok && dispatch_ok {
            "pass"
        } else {
            "invalid"
        };
        window.summary.valid = result == "pass";
        let drops = window.drops.map_or_else(|| "unknown".into(), |n| n.to_string());
        let _ = writeln!(
            out,
            "OBS VALID view={view} window={name} draw_spread={draw_spread} draw_on={} dispatch_spread={dispatch_spread} dispatch_on={} picture={picture} fingerprints={fingerprints} queues={} drops={drops} complete={complete} result={result}",
            describe(&draw[i]),
            describe(&dispatch[i]),
            window.queues
        );
        if !consistent {
            detail(out, view, name, "validity_failure", "inconsistent_revision_or_window_series");
        }
    }
}

fn targets(summary: &Summary, k: u64) -> Time {
    let mut t = Time::default();
    for (&(bucket, _), &time) in &summary.target {
        if k == U || k == bucket {
            t.merge(time);
        }
    }
    t
}

fn class_targets(s: &Summary, name: &str, k: u64, class: u64) -> Time {
    let mut time = Time::default();
    for (&(bucket, c), &t) in &s.target {
        let selected = match name {
            "all" => true,
            "residual" => !matches!(bucket, DRAW | DISPATCH),
            _ => k == bucket,
        };
        if c == class && selected {
            time.merge(t);
        }
    }
    time
}

fn write_direction(out: &mut String, view: &str, w: &Window) {
    let s = &w.summary;
    for (k, name) in [(DRAW, "draw"), (DISPATCH, "dispatch"), (U, "all")] {
        let mut cover = Cover::default();
        for (&kind, c) in &s.totals {
            if k == U || k == kind {
                cover.executed += c.executed;
                cover.explained += c.explained;
            }
        }
        let time = targets(s, k);
        let reaches = |t: Time| t.total == 0 || t.explained * 100 >= t.total * 99;
        let result = if !s.valid {
            "invalid"
        } else if s.unknown_cardinality || s.untimed {
            "insufficient"
        } else if cover.executed == 0 && time.total == 0 {
            "unexercised"
        } else if (cover.executed == 0 || u128::from(cover.explained) * 100 >= u128::from(cover.executed) * 99)
            && reaches(time)
            && TARGETS.iter().all(|&c| reaches(class_targets(s, name, k, c)))
        {
            "pass"
        } else {
            "below_target"
        };
        let _ = writeln!(
            out,
            "OBS DIRECTION view={view} kind={name} explained={} executed={} count_pct={} target_explained_ms={:.3} target_total_ms={:.3} target_pct={} target=99.00 result={result}",
            cover.explained,
            cover.executed,
            pct(cover.explained.into(), cover.executed.into()),
            ms(time.explained, w.hz),
            ms(time.total, w.hz),
            pct(time.explained, time.total)
        );
    }
    for (k, name) in [(DRAW, "draw"), (DISPATCH, "dispatch"), (SIDE, "side_effect"), (U, "residual"), (U, "all")] {
        for c in TARGETS {
            let time = class_targets(s, name, k, c);
            let _ = writeln!(
                out,
                "OBS DIRECTION_CLASS view={view} kind={name} class={} explained_ticks={} total_ticks={} explained_ms={:.3} total_ms={:.3} pct={}",
                class(c),
                time.explained,
                time.total,
                ms(time.explained, w.hz),
                ms(time.total, w.hz),
                pct(time.explained, time.total)
            );
        }
    }
}

fn write_stage(out: &mut String, a: &Window, b: &Window) {
    let families = a.summary.family.keys().chain(b.summary.family.keys()).collect::<BTreeSet<_>>();
    let empty = Family::default();
    for family in families {
        let x = a.summary.family.get(family).unwrap_or(&empty);
        let y = b.summary.family.get(family).unwrap_or(&empty);
        let unknown = [a, b].iter().any(|w| {
            w.summary.unknown_cardinality
                || w.summary.untimed
                || w.summary.family.get("unknown").is_some_and(|f| f.cover.executed != f.cover.explained || f.effects != 0)
                || w.summary.gaps.keys().any(|(_, _, f, _, _, _)| f == "unknown")
        });
        let unchecked = x.unchecked + y.unchecked;
        let effects = x.effects + y.effects;
        let resources = x.resources + y.resources;
        let result = if !a.summary.valid || !b.summary.valid {
            "invalid"
        } else if x.cover.executed == 0 || y.cover.executed == 0 {
            "unexercised"
        } else if family == "unknown"
            || unknown
            || unchecked != 0
            || effects != 0
            || resources != 0
            || x.cover.executed != x.cover.explained
            || y.cover.executed != y.cover.explained
        {
            "open"
        } else {
            "eligible"
        };
        let _ = writeln!(
            out,
            "OBS STAGE family={family} view42_executed={} view42_unexplained={} view42_ambiguous={} view11_executed={} view11_unexplained={} view11_ambiguous={} unchecked_values={unchecked} unresolved_effects={effects} unresolved_resources={resources} result={result}",
            x.cover.executed,
            x.cover.unexplained(),
            x.cover.ambiguous,
            y.cover.executed,
            y.cover.unexplained(),
            y.cover.ambiguous
        );
    }
    if a.summary.family.is_empty() && b.summary.family.is_empty() {
        let _ = writeln!(
            out,
            "OBS STAGE family=unknown view42_executed=0 view42_unexplained=0 view42_ambiguous=0 view11_executed=0 view11_unexplained=0 view11_ambiguous=0 unchecked_values=0 unresolved_effects=0 unresolved_resources=0 result=invalid"
        );
    }
}

fn write_cost(out: &mut String, view: &str, windows: &[Window; 4], checks: &Checks) {
    let off = (windows[0].cost.mean + windows[2].cost.mean) / 2.0;
    for (i, w) in windows.iter().enumerate() {
        let name = WINDOWS[i];
        let c = &w.cost;
        let delta = c.mean - off;
        let _ = writeln!(
            out,
            "OBS COST view={view} window={name} flips={} frame_mean_ms={:.3} frame_median_ms={:.3} frame_p95_ms={:.3} off_mean_ms={off:.3} delta_ms={delta:+.3} delta_pct={:+.2} gpu_ms={} gfx_cp_ms={} worker_wait_ms={}",
            c.n,
            c.mean,
            c.median,
            c.p95,
            delta * 100.0 / off,
            show_ms(c.gpu),
            show_ms(c.cp),
            show_ms(c.worker)
        );
        detail(out, view, name, "frame_wait", &format!("slot_ms={},other_queue_ms={}", show_ms(c.slot), show_ms(c.foreign)));
        if let Some(check) = checks.get(view, name) {
            detail(
                out,
                view,
                name,
                "picture",
                &format!(
                    "focus={},judgment={},mean_abs_diff={:.3},share_over_8={:.2}",
                    token(&check.focus),
                    token(&check.picture),
                    check.difference,
                    check.share * 100.0
                ),
            );
        }
        let mean = |i| {
            let values = values(w, i);
            if values.len() == 8 && !values.contains(&U) {
                values.iter().map(|&n| n as f64).sum::<f64>() / values.len() as f64
            } else {
                f64::NAN
            }
        };
        detail(out, view, name, "count_mean", &format!("draw={},dispatch={}", show_ms(mean(2)), show_ms(mean(3))));
    }
    detail(
        out,
        view,
        "all",
        "frame_delta",
        &format!(
            "S_minus_O_ms={},A2_minus_A_ms={}",
            show_ms(windows[3].cost.mean - windows[1].cost.mean),
            show_ms(windows[2].cost.mean - windows[0].cost.mean)
        ),
    );
}

fn write_detail(out: &mut String, view: &str, w: &Window) {
    let summary = &w.summary;
    for (&(flip, q, ref family, k), c) in &summary.cover {
        let _ = writeln!(
            out,
            "OBS COVER view={view} flip={flip} q={} family={family} kind={} explained={} executed={} ambiguous={} unexplained={} pct={}",
            num(q),
            kind(k),
            c.explained,
            c.executed,
            c.ambiguous,
            c.unexplained(),
            pct(c.explained.into(), c.executed.into())
        );
    }
    for (&((flip, q, ref family, k), c), t) in &summary.classes {
        let tick_value = |n| if t.raw_unknown == 0 { format!("{n}") } else { format!("{n}+unknown") };
        let name = if c == U { "unclassified".into() } else { class(c) };
        let _ = writeln!(
            out,
            "OBS CLASS view={view} flip={flip} q={} family={family} kind={} class={name} explained_ticks={} total_ticks={} raw_ticks={} excluded_ticks={} unexplained_ms={:.3} ambiguous_ms={:.3}",
            num(q),
            kind(k),
            t.explained,
            t.total,
            tick_value(t.raw),
            tick_value(t.excluded),
            ms(t.total - t.explained - t.ambiguous, w.hz),
            ms(t.ambiguous, w.hz)
        );
    }
    for ((q, site, family, k, resource, reason), g) in &summary.gaps {
        let family_time = summary.family.get(family).map_or(0, |f| f.target.total);
        let _ = writeln!(
            out,
            "OBS GAP view={view} q={} site={} family={family} kind={} resource={resource} reason={reason} commands={} uses={} target_ms={:.3} family_target_pct={} candidate_owners={}",
            num(*q),
            hex(*site),
            kind(*k),
            g.commands,
            g.uses,
            ms(g.ticks, w.hz),
            pct(g.ticks, family_time),
            g.owners
        );
    }
}

fn write_wall(out: &mut String, view: &str, w: &Window) {
    let s = &w.summary;
    let total = targets(s, U).total;
    for (family, f) in &s.family {
        let reason = if f.cover.ambiguous != 0 {
            "ambiguous_owner"
        } else if f.cover.unexplained() != 0 {
            "unexplained_owner"
        } else if f.resources != 0 {
            "resource_generation"
        } else if f.effects != 0 {
            "side_effect"
        } else if f.target.explained != f.target.total {
            "unowned_time"
        } else {
            continue;
        };
        let action = if !s.valid {
            "verify_capture"
        } else if f.target.total * 10 > total {
            "trace_family_round_2_above_wall_share"
        } else {
            "trace_family_round_2"
        };
        let _ = writeln!(
            out,
            "OBS WALL round=1 view={view} family={family} reason={reason} family_target_ticks={} view_target_ticks={total} family_target_pct={} owner_action={action}",
            f.target.total,
            pct(f.target.total, total)
        );
    }
}

pub(crate) fn report(view42: &Path, view11: &Path, checks: &Path) -> Result<String, String> {
    let checks = Checks::load(checks);
    let mut a = load_view(view42, "4-2");
    let mut b = load_view(view11, "1-1");
    let same_revision =
        a[0].identity.as_ref().zip(b[0].identity.as_ref()).is_some_and(|(a, b)| a.0 != b.0 && a.4 == b.4 && a.5 == b.5);
    let mut output = String::new();
    write_validity(&mut output, "4-2", &mut a, &checks, same_revision);
    write_validity(&mut output, "1-1", &mut b, &checks, same_revision);
    write_direction(&mut output, "4-2", &a[1]);
    write_direction(&mut output, "1-1", &b[1]);
    write_stage(&mut output, &a[1], &b[1]);
    for (view, windows) in [("4-2", a), ("1-1", b)] {
        for (w, label) in windows.iter().zip(WINDOWS) {
            if matches!(label, "O" | "S") && !w.summary.valid {
                detail(&mut output, view, label, "window_credit", "none_diagnostic_counts_only");
            }
            output.push_str(&w.detail);
        }
        write_detail(&mut output, view, &windows[1]);
        write_cost(&mut output, view, &windows, &checks);
        write_wall(&mut output, view, &windows[1]);
    }
    Ok(output)
}
