use super::{Series, Tag, U, code, incomplete};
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
use measure::{Boot, Checks, Cost, Frames, Image, Reference};
use reconcile::{DISPATCH, DRAW, Join, Lower, SIDE, kind};
use tables::{print_aux, print_lower, print_repeat};
use wire::Capture;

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

fn counter_summary(cap: &Capture, rows: &[[u64; super::population::WIDTH]], out: &mut String, view: &str) -> Summary {
    use super::population as p;
    let mut summary = Summary::default();
    let [start, end, _] = cap.meta.numbers;
    let mut class_samples = 0;
    for row in rows {
        let [flip, queue, family, reason, k] = <[u64; 5]>::try_from(&row[..5]).unwrap();
        let [members, calls, packets, unknown, substitute, grouped, rejected, no_ops, skipped] =
            <[u64; p::DISPOSITIONS]>::try_from(&row[5..5 + p::DISPOSITIONS]).unwrap();
        let family = ["unknown", "static_single", "static_dual", "cpu_list_57", "cpu_list_5d"][family as usize];
        let why = [
            "unique", "no_span", "ambiguous", "late_fill_unwitnessed", "stale_construction",
            "unsealed_writer", "translation_unproven", "list_unproven", "late_edit",
            "span_capacity", "operands_unverified", "clock_unverified", "no_execution",
            "carry_in_unknown", "shared", "ib_extent_unverified",
        ][reason as usize];
        detail(out, view, &cap.meta.label, "population", &format!(
            "flip={},queue={},family={family},kind={},resolution={why},members={members},calls={calls},packets={packets},unknown_cardinality={unknown},substitutions={substitute},grouped={grouped},rejects={rejected},no_ops={no_ops},skips={skipped}",
            num(flip), num(queue), kind(k),
        ));
        if flip == U {
            summary.untimed = true;
        }
        if start == U || end == U || !(start..end).contains(&flip) {
            continue;
        }
        let key = (flip, queue, family.to_owned(), k);
        let explained = reason == p::UNIQUE;
        let ambiguous = reason == p::AMBIGUOUS;
        let join = if explained { Join::Explained(0) } else if ambiguous { Join::Ambiguous } else { Join::Unowned };
        let mut gap_time = 0;
        if matches!(k, DRAW | DISPATCH) {
            summary.unknown_cardinality |= unknown != 0;
            if members != 0 {
                let cover = summary.cover.entry(key.clone()).or_default();
                let total = summary.totals.entry(k).or_default();
                let family_cover = summary.family.entry(family.to_owned()).or_default();
                for item in [cover, total, &mut family_cover.cover] {
                    item.executed += members;
                    item.explained += if explained { members } else { 0 };
                    item.ambiguous += if ambiguous { members } else { 0 };
                }
                if !explained {
                    family_cover.unchecked += members;
                }
            }
        }
        for (i, c) in row[5 + p::DISPOSITIONS..].chunks_exact(5).enumerate() {
            let [class_members, raw, excluded, reads, unreliable] = <[u64; 5]>::try_from(c).unwrap();
            if reads == 0 {
                continue;
            }
            let class_id = TARGETS.get(i).copied().unwrap_or(U);
            let net = raw - excluded;
            let t = summary.classes.entry((key.clone(), class_id)).or_default();
            t.add(net, join);
            t.raw += u128::from(raw);
            t.excluded += u128::from(excluded);
            summary.untimed |= unreliable != 0;
            detail(out, view, &cap.meta.label, "class_population", &format!(
                "flip={flip},queue={},family={family},kind={},resolution={why},class={},members={class_members},raw_ticks={raw},excluded_ticks={excluded},net_ticks={net},clock_reads={reads},unreliable_scopes={unreliable}",
                num(queue), kind(k), if class_id == U { "residual".to_owned() } else { class(class_id) },
            ));
            if class_id != U {
                class_samples += 1;
                summary.target.entry((k, class_id)).or_default().add(net, join);
                summary.family.entry(family.to_owned()).or_default().target.add(net, join);
                gap_time += u128::from(net);
            }
        }
        if !explained && (members != 0 || gap_time != 0) {
            let gap = summary.gaps.entry((queue, U, family.to_owned(), k, "recorder".into(), why.into())).or_default();
            gap.commands += members;
            gap.ticks += gap_time;
        }
    }
    summary.untimed |= class_samples == 0;
    summary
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
        let execution_flip = cap.flip(row.tick);
        let candidate = member.or_else(|| match group {
            [c] => Some(*c),
            _ => None,
        });
        let flip = if super::has_accepted_edges(cap.meta.version) {
            candidate.and_then(|c| c.flip).or_else(|| packet
                .and_then(|p| lower.origins.get(&p.id))
                .and_then(|o| o.cohort(cap))
                .filter(|n| cap.flips.iter().any(|f| f.n == *n)))
        } else {
            execution_flip
        };
        let Some(flip) = flip else {
            report.untimed |= execution_flip.is_some() && candidate.is_some_and(|c| c.executed);
            continue;
        };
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
                && execution_flip.is_some_and(|n| cap.flips.iter().any(|f| f.n == n && row.tick.saturating_sub(f.begin) >= ticks))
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
    manifest: bool,
    queues: bool,
    fingerprints: bool,
    drops: Option<u128>,
    reference_ok: bool,
    entry_hits: Option<u128>,
    shared_frames: bool,
    hz: u64,
    identity: Option<((u64, u64), u64, u64, u64, String, String)>,
    detail: String,
}

fn window_paths(dir: &Path, series: Series) -> (BTreeMap<String, Vec<PathBuf>>, bool) {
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
        if let Some(label) = label.filter(|n| series.label_index(n).is_some()) {
            result.entry(label.to_string()).or_default().push(path);
        } else {
            clean = false;
        }
    }
    (result, clean)
}

fn load_view(dir: &Path, view: &str, boot: &Boot) -> Vec<Window> {
    let (paths, clean) = window_paths(dir, boot.series);
    boot.series.entries().iter().enumerate().map(|(i, condition)| {
        let label = condition.label;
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
        let name = format!("native-{}-{}-{}-{}.obs", m.boot.0, m.boot.1, m.epoch, m.label);
        let series_matches = m.series == boot.series || (i == 0 && m.series == Series::Undecided);
        let timing_identity = series_matches && super::has_accepted_edges(m.version)
            && m.flags & incomplete::LEVEL == 0
            && m.label == label && m.level == condition.level && m.mask == condition.mask && m.quiet == condition.quiet
            && m.epoch == i as u64 + 1 && !cap.faults.contains("window_level_or_epoch")
            && file.file_name().and_then(|s| s.to_str()) == Some(name.as_str())
            && boot.final_files[i].as_deref() == Some(name.as_str())
            && boot.armed_and_reset[i]
            && boot.build.as_deref() == Some(m.build.as_str())
            && !cap.faults.contains("revision");
        window.manifest = clean && boot.published_in_order && timing_identity;
        window.cost = if timing_identity {
            Frames::measure(dir, boot.csv[i].as_deref(), &cap)
        } else {
            Cost { reason: "unmatched_capture_identity", ..Cost::default() }
        };
        detail(info, view, label, "frame_alignment", window.cost.reason);
        if let Some((epoch, write_ms)) = boot.dumps[i].filter(|(e, n)| *e == m.epoch && n.is_finite()) {
            detail(info, view, label, "dump", &format!("epoch={epoch},write_ms={write_ms:.3}"));
        }
        if let Some(sections) = &m.counter_sections {
            window.entry_hits = write_probe(info, view, label, m, sections);
        }
        if super::has_bounded_layout(m.version) {
            let [counter_bytes, submission_slots, submission_bytes, submission_drops, control_bytes] = m.allocation;
            detail(info, view, label, "producer_manifest", &format!(
                "series={:?},epoch={},level={},requested_mask={},effective_bits={},sampler={},selection={}",
                boot.series, m.epoch, m.level, m.mask, m.producers,
                if m.quiet { "ordinary" } else { "burst" },
                if m.mask == 0 { "generation_required" } else { "isolated_calls_counted" },
            ));
            detail(info, view, label, "storage", &format!(
                "counter_bytes={counter_bytes},counter_writers={},source_slots_per_writer={},queue_mark_slots={},submission_bytes={submission_bytes},submission_slots={submission_slots},submission_drops={submission_drops},control_bytes={control_bytes}",
                m.callers.len(), m.source_slots, super::QUEUE_MARK_SLOTS,
            ));
            if m.producers & super::group::CALLERS != 0 {
                for (index, kind) in ["draw", "dispatch", "side_effect"].into_iter().enumerate() {
                    let [calls, ticks, steps, resolved]: [u128; 4] = std::array::from_fn(|i| {
                        m.callers.iter().map(|w| u128::from(w[index * 4 + i])).sum()
                    });
                    detail(info, view, label, "caller_collection", &format!(
                        "kind={kind},calls={calls},ticks={ticks},steps={steps},resolved={resolved}"
                    ));
                }
            }
        }
        if super::has_accepted_edges(m.version) {
            let missing = m.boundaries.iter().filter(|b| b.miss != 0).count();
            detail(info, view, label, "reference_work", &format!(
                "burst_cycles={},bracket_misses={missing},sample_bytes={}",
                m.burst_cycles, cap.reference.len() as u64 * super::SAMPLE_BYTES
            ));
            for b in &m.boundaries {
                detail(info, view, label, "boundary", &format!(
                    "role=b{},sequence={},queue={},submission={},tick={},ticket={},ordinal={},generation={},presented={},shown={},before={},after={},width={},miss={},reason={}",
                    b.role, num(b.sequence), num(b.queue), num(b.submission), num(b.tick), num(b.ticket),
                    num(b.ordinal), num(b.generation), num(b.presented), num(b.shown),
                    num(b.samples[0]), num(b.samples[1]), num(b.width), b.miss, measure::bracket_miss(b.miss)
                ));
                if b.miss != 0 && b.samples.iter().all(|&i| i < cap.reference.len() as u64) {
                    let before = &cap.reference[b.samples[0] as usize];
                    let after = &cap.reference[b.samples[1] as usize];
                    for (i, counter) in ["cp_draw", "cp_dispatch", "exec_draw", "exec_dispatch"].iter().enumerate() {
                        let (a, z) = (before[i + 2], after[i + 2]);
                        let delta = i128::from(z) - i128::from(a);
                        detail(info, view, label, "bracket_counter", &format!(
                            "role=b{},counter={counter},before={a},after={z},delta={delta}", b.role
                        ));
                    }
                }
            }
        }
        for f in &cap.flips {
            detail(
                info,
                view,
                label,
                "accepted_flip",
                &format!("cp={},ticket={},begin={},end={}", f.n, num(f.ticket), f.begin, f.end),
            );
        }
        let lower = if m.version == 4 || m.producers & super::group::LOWER == 0 {
            Lower::default()
        } else {
            reconcile::lower(&cap)
        };
        let queue_section = m.counter_sections.as_ref().and_then(|s| s.payload.queues.as_ref());
        window.queues = m.flags & (incomplete::QUEUE | incomplete::BATCH) == 0
            && (m.version < 4 || m.producers & super::group::LOWER == 0 || queue_section.is_some())
            && !lower.faults.contains("unsettled_root")
            && !lower.faults.contains("submit_without_root")
            && !cap.faults.contains("queue_witness")
            && !cap.faults.contains("queue_manifest");
        let matched = m.producers & super::group::LOWER == 0
            || super::has_accepted_edges(m.version) && reconcile_executor(info, view, label, m);
        window.complete = window.manifest
            && cap.faults.is_empty()
            && lower.faults.is_empty()
            && m.label == label
            && m.level == condition.level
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
        if m.flags & incomplete::WATCH != 0 {
            detail(info, view, label, "watch", "missing_generation_qualified_examples");
        }
        if window.shared_frames {
            detail(info, view, label, "validity_failure", "shared_FRAMES_no_accepted_boundary");
        } else if !matched {
            detail(info, view, label, "validity_failure", "unreconciled_executor_counts");
        }
        for w in m.writers.iter().filter(|w| w[1] != 0 || w[3] != 0) {
            let _ = writeln!(
                info,
                "OBS BUFFER window={label} writer={} rows={} pages={} high_water_bytes={} overflow={drops} reentrant={drops} no_writer={drops} definition_overflow={drops}",
                w[0],
                w[1] + w[3],
                w[2] + w[4],
                (w[1] + w[3]) * super::ROW_BYTES as u64,
                drops = if m.drops() == 0 { "0" } else { "unknown" }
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
        if m.producers & super::group::LOWER != 0 && super::has_accepted_edges(m.version) && m.version < 4 {
            for k in [DRAW, DISPATCH] {
                let members = lower.commands.iter().filter(|c| c.kind == k && c.executed);
                let by_execution = members.clone().filter(|c| c.execution_flip.is_some()).count();
                let by_cohort = members.filter(|c| c.flip.is_some()).count();
                detail(info, view, label, "detailed_executor", &format!(
                    "kind={},execution_window={by_execution},submission_cohorts={by_cohort}", kind(k)
                ));
            }
            let mut populations = BTreeMap::<_, u64>::new();
            for c in lower.commands.iter().filter(|c| c.kind < SIDE && (c.flip.is_some() || c.execution_flip.is_some())) {
                let origin = &c.origin;
                *populations.entry((
                    origin.q, origin.submit, origin.accepted_buffer, origin.enqueue_sequence,
                    c.cohort, c.execution_flip, c.kind, c.executed, c.discarded,
                )).or_default() += 1;
            }
            for ((q, submission, buffer, enqueue, cohort, run, k, executed, discarded), count) in populations {
                detail(info, view, label, "cohort", &format!(
                    "queue={},submission={},buffer={},sequence_at_enqueue={},cohort={},execution_interval={},kind={},executed={executed},discarded={discarded},rows={count}",
                    num(q), num(submission), num(buffer), num(enqueue), num(cohort.unwrap_or(U)), num(run.unwrap_or(U)), kind(k)
                ));
            }
        }
        if m.version == 4 {
            if m.level == 2 && m.producers & super::group::LOWER != 0
                && m.counter_sections.as_ref().is_none_or(|s| s.payload.repeats.is_none())
            {
                detail(info, view, label, "repeat_counters", "unknown_missing_section");
            }
            if let Some((lost, capacity)) = m.counter_sections.as_ref().and_then(|s| s.payload.capacity.as_ref()) {
                for row in capacity {
                    let [record, key, a, b, c, d, e, _] = *row;
                    let value = match record {
                        0 => format!("resource={key},observed_before_reset={a},capacity={b},ceiling={c},peak_in_window={d},page_bytes={e},loss={lost}"),
                        1 => format!("loss_reason={key},count={a}"),
                        2 => format!("queue={},resource={a},peak={b}", num(key)),
                        _ => format!("demand_tokens={key},attempt_slots={a},cohort_slots={b},queue_slots={c},window_slots={d},bytes={e}"),
                    };
                    detail(info, view, label, "submission_capacity", &value);
                }
            }
            if let Some((_, cohorts)) = queue_section {
                for &[record, q, a, b, c, d, e, f] in cohorts {
                    let value = match record {
                        0 => format!("accepted={a},control={b},rejected_entries={c},begun={d},cpu_complete={e},rewound={f}"),
                        1 => format!("carry_in={a},carry_in_unknown={b},birth={c},pending_submissions={e},pending_buffers={f}"),
                        2 => format!("role={a},members={b},attempt_contributions={c},discarded={d},complete={e},failed={f}"),
                        3 => format!("role={a},device_lost={b},settled_contributions={c},submitted_members={d},submitted_contributions={e},open_at_stop={f}"),
                        _ => format!("submitted_start={},done_start={},submitted_stop={},done_stop={}", num(a), num(b), num(c), num(d)),
                    };
                    let q = if q == U - 1 { "unknown".into() } else { num(q) };
                    detail(info, view, label, "queue_cohort", &format!("queue={q},{value}"));
                }
            }
            if let Some((lost, spans)) = m.counter_sections.as_ref().and_then(|s| s.payload.spans.as_ref()) {
                let mut totals = BTreeMap::<u64, (u64, u128)>::new();
                for row in spans {
                    let counts = totals.entry(row[0]).or_default();
                    counts.0 += 1;
                    if matches!(row[0] & 0xff, 1 | 2 | 3 | 5) {
                        counts.1 += u128::from(row[9] - row[8]);
                    }
                }
                for (key, (rows, bytes)) in totals {
                    detail(info, view, label, "coarse_span", &format!(
                        "record={},family={},reason={},rows={rows},bytes={bytes},section_loss={lost}",
                        key & 0xff, (key >> 8) & 0xff, key >> 16,
                    ));
                }
            }
            if let Some((lost, watches)) = m.counter_sections.as_ref().and_then(|s| s.payload.watches.as_ref()) {
                let lifecycle = &watches[84];
                detail(info, view, label, "watch_lifecycle", &format!(
                    "input={},output={},published={},first_use={},invalidated={},reuse={},before_ready={},missing={},busy_or_full={},loss={lost}",
                    lifecycle[1], lifecycle[2], lifecycle[3], lifecycle[4], lifecycle[5], lifecycle[6],
                    lifecycle[7], lifecycle[8], lifecycle[9],
                ));
                for &[bank, slice, example, quota, seen, counted, selected, retained, incomplete, drop, rows, high] in &watches[..84] {
                    detail(info, view, label, "watch_quota", &format!(
                        "bank={bank},slice={slice},example={example},quota={quota},seen={seen},counted_only={counted},selected={selected},retained={retained},incomplete={incomplete},required_drop={drop},rows={rows},bytes={},high_water={high}",
                        rows * super::ROW_BYTES as u64,
                    ));
                }
            }
            if let Some((drops, rows)) = m.counter_sections.as_ref().and_then(|sections| sections.payload.population.as_ref()) {
                detail(info, view, label, "population_loss", &drops.to_string());
                window.summary = counter_summary(&cap, rows, info, view);
            }
            if m.level != 0 && m.mask == 0 {
                let resources = resources::collect(&cap, &lower);
                print_aux(info, view, &cap, &lower, &resources);
            }
        } else if m.level == 1 && matches!(boot.series, Series::Normal | Series::EntryCoverage) && label == "O" {
            let resources = resources::collect(&cap, &lower);
            window.summary = evaluate(&cap, &lower, &resources, info, view);
            print_lower(info, view, &cap, &lower);
            print_aux(info, view, &cap, &lower, &resources);
        } else if m.level == 2 {
            print_repeat(info, view, &cap, &lower);
        }
        window
    }).collect()
}

fn write_probe(out: &mut String, view: &str, window: &str, m: &wire::Metadata, sections: &wire::CounterSections) -> Option<u128> {
    use super::probe::{Kind, SITES};
    detail(out, view, window, "counter_sections", &format!(
        "missing_mask={:#x},entry_boot={},probe_bytes={},selection={},probe_state={}",
        sections.missing, sections.entry_boot, sections.probe_bytes, sections.selection, num(sections.probe_state),
    ));
    let probe = sections.probe.as_ref()?;
    let mut sites_complete = true;
    if probe.kind != Kind::Packets {
        for (i, &(rva, bytes, fingerprint)) in SITES.iter().enumerate() {
            let site = m.sites.iter().find(|site| site[0] == rva && site[1] == bytes as u64
                && site[2] == fingerprint && site[3] == fingerprint && site[4] == 1);
            sites_complete &= site.is_some();
            let control = if rva == 0xa1f290 || site.is_some_and(|s| s[5] == 1) {
                "shared"
            } else if site.is_some() {
                "bypass"
            } else {
                "unknown"
            };
            let fields = probe.bins.iter().map(|r| if site.is_some() { r[i + 1] } else { U }).collect::<Vec<_>>();
            detail(out, view, window, "entry_site", &format!(
                "kind={},rva={rva:#x},control={control},bins={}", probe.kind.name(), describe(&fields),
            ));
        }
    } else {
        for (n, kind) in ["draw", "dispatch", "other"].into_iter().enumerate() {
            for (i, unit) in ["attempts", "writes", "failures"].into_iter().enumerate() {
                let fields = probe.bins.iter().map(|r| r[1 + n * 3 + i]).collect::<Vec<_>>();
                detail(out, view, window, "packet_probe", &format!("kind={kind},unit={unit},bins={}", describe(&fields)));
            }
        }
    }
    let complete = probe.complete && sites_complete && probe.unassigned == 0 && probe.boundary == 0;
    let _ = writeln!(out,
        "OBS PROBE view={view} window={window} kind={} result={} origin={} cut_clock={} writers={} unassigned={} boundary={}",
        probe.kind.name(), if complete { "complete" } else { "incomplete" }, probe.origin, num(probe.cut),
        probe.writers, probe.unassigned, probe.boundary,
    );
    complete.then(|| probe.scored_hits()).flatten()
}

fn reconcile_executor(out: &mut String, view: &str, window: &str, m: &wire::Metadata) -> bool {
    if super::has_bounded_layout(m.version) {
        let sources = reconcile_sources(out, view, window, m);
        let interval = m.counter_sections.as_ref().is_none_or(|s| {
            matches!(s.cuts, [Some((a, true)), Some((b, true))] if a == b)
        });
        return sources && interval;
    }
    let mut valid = true;
    for k in 0..2 {
        let start = &m.audit[k];
        let end = &m.audit[k + 2];
        let rows = |a: &wire::Audit| a.writers.iter().map(|r| (r[0], *r)).collect::<BTreeMap<_, _>>();
        let logical = |a: &wire::Audit| a.logical.iter().map(|r| (r[0], *r)).collect::<BTreeMap<_, _>>();
        let (a, b) = (rows(start), rows(end));
        let (la, lb) = (logical(start), logical(end));
        let mut precise = start.present && end.present && start.precise && end.precise
            && a.len() == start.writers.len() && b.len() == end.writers.len()
            && la.len() == start.logical.len() && lb.len() == end.logical.len()
            && a.keys().all(|w| b.contains_key(w))
            && la.keys().all(|w| lb.contains_key(w)) && lb.keys().all(|&w| w < 128);
        let name = kind(k as u64);
        let mut model = 0i128;
        for (&writer, last) in &b {
            let [_, queue, seed, count, local, direct, ambiguous, reserved] = *last;
            let first = a.get(&writer).copied().unwrap_or([writer, queue, seed, 0, seed, 0, 0, 0]);
            let site = i128::from(count) - i128::from(first[3]);
            let direct_delta = i128::from(direct) - i128::from(first[5]);
            let published = site + i128::from(first[4]) - i128::from(local);
            model += published;
            let pre = la.get(&writer).copied().unwrap_or([writer, 0, 0, 0, 0, 0]);
            let post = lb.get(&writer).copied().unwrap_or([writer, 0, 0, 0, 0, 0]);
            let deltas: [i128; 5] = std::array::from_fn(|i| i128::from(post[i + 1]) - i128::from(pre[i + 1]));
            // These counters count a recorded command once, including replacements,
            // appended commands and attempts that are discarded after recording.
            let logical_residual = site - deltas[0];
            precise &= logical_residual == 0 && queue != U && m.queues.contains_key(&queue) && writer < 128
                && first[1] == queue && first[2] == seed && first[6..] == [0, 0] && ambiguous == 0 && reserved == 0
                && site >= 0 && published >= 0 && (0..=site).contains(&direct_delta)
                && deltas.iter().all(|&n| n >= 0) && deltas[4] == 0;
            detail(out, view, window, "executor_writer", &format!(
                "kind={name},writer={writer},queue={},site={site},unpublished_start={},unpublished_end={local},direct={direct_delta},published={published},logical={},physical={},replacement={},grouped={},unknown={},logical_residual={logical_residual}",
                num(queue), first[4], deltas[0], deltas[1], deltas[2], deltas[3], deltas[4]
            ));
        }
        for (&writer, row) in &lb {
            if !b.contains_key(&writer) && la.get(&writer) != Some(row) {
                precise = false;
            }
        }
        let status_delta = m.status[1][k + 1].checked_sub(m.status[0][k + 1]).map(i128::from);
        let residual = status_delta.map(|actual| actual - model);
        precise &= m.status.iter().all(|s| s[0] == 1) && residual == Some(0);
        let integer = |n: Option<i128>| n.map_or_else(|| "unknown".to_string(), |v| v.to_string());
        detail(out, view, window, "executor_reconciliation", &format!(
            "kind={name},status_delta={},accounted_delta={model},residual={},status={}",
            integer(status_delta), integer(residual), if precise { "matched" } else { "insufficient" }
        ));
        valid &= precise;
    }
    valid
}

fn reconcile_sources(out: &mut String, view: &str, window: &str, m: &wire::Metadata) -> bool {
    let mut valid = true;
    for index in 0..2 {
        let start = &m.audit[index];
        let end = &m.audit[index + 2];
        let table = |a: &wire::Audit| a.writers.iter().map(|r| ((r[0], r[1]), *r)).collect::<BTreeMap<_, _>>();
        let (first, last) = (table(start), table(end));
        let mut precise = start.present && end.present && start.precise && end.precise
            && first.len() == start.writers.len() && last.len() == end.writers.len()
            && first.keys().all(|k| last.contains_key(k));
        let mut by_queue = BTreeMap::<u64, [i128; 5]>::new();
        let mut by_writer = BTreeMap::<u64, i128>::new();
        let name = kind(index as u64);
        for (&(writer, queue), &row) in &last {
            let seed = row[2];
            let pre = first.get(&(writer, queue)).copied().unwrap_or([writer, queue, seed, 0, seed, 0, 0, 0]);
            let site = i128::from(row[3]) - i128::from(pre[3]);
            let direct = i128::from(row[5]) - i128::from(pre[5]);
            let pending_start = i128::from(pre[4]);
            let pending_end = i128::from(row[4]);
            let published = site + pending_start - pending_end;
            let counts = by_queue.entry(queue).or_default();
            for (sum, value) in counts.iter_mut().zip([site, pending_start, pending_end, direct, published]) {
                *sum += value;
            }
            *by_writer.entry(writer).or_default() += site;
            precise &= writer < 128 && pre[2] == seed && pre[6..] == [0, 0] && row[6..] == [0, 0]
                && site >= 0 && published >= 0 && (0..=site).contains(&direct)
                && (queue != U || (site == 0 && published == 0 && pending_start == 0 && pending_end == 0));
            detail(out, view, window, "executor_source", &format!(
                "kind={name},writer={writer},queue={},site={site},unpublished_start={pending_start},unpublished_end={pending_end},direct={direct},published={published}",
                num(queue),
            ));
        }
        let logical = |a: &wire::Audit| a.logical.iter().map(|r| (r[0], *r)).collect::<BTreeMap<_, _>>();
        let (a, b) = (logical(start), logical(end));
        precise &= a.len() == start.logical.len() && b.len() == end.logical.len() && a.keys().all(|w| b.contains_key(w));
        for (&writer, post) in &b {
            let pre = a.get(&writer).copied().unwrap_or([writer, 0, 0, 0, 0, 0]);
            let delta = i128::from(post[1]) - i128::from(pre[1]);
            precise &= writer < 128 && post[5] == pre[5] && by_writer.remove(&writer).unwrap_or(0) == delta;
        }
        precise &= by_writer.values().all(|&count| count == 0);
        let mut model = 0i128;
        for (queue, [site, pending_start, pending_end, direct, published]) in by_queue {
            model += published;
            detail(out, view, window, "executor_queue", &format!(
                "kind={name},queue={},site={site},unpublished_start={pending_start},unpublished_end={pending_end},direct={direct},published={published}",
                num(queue),
            ));
        }
        let actual = m.status[1][index + 1].checked_sub(m.status[0][index + 1]).map(i128::from);
        let residual = actual.map(|actual| actual - model);
        precise &= m.status.iter().all(|s| s[0] == 1) && residual == Some(0);
        let integer = |n: Option<i128>| n.map_or_else(|| "unknown".to_string(), |v| v.to_string());
        detail(out, view, window, "executor_reconciliation", &format!(
            "kind={name},status_delta={},accounted_delta={model},residual={},status={}",
            integer(actual), integer(residual), if precise { "matched" } else { "insufficient" }
        ));
        valid &= precise;
    }
    valid
}

fn control_match(windows: &[Window], selected: [usize; 3]) -> bool {
    let [Some(a), Some(b), Some(c)] = selected.map(|i| windows[i].identity.as_ref().filter(|_| windows[i].manifest)) else { return false };
    [a, b, c].windows(2).zip(selected.windows(2)).all(|(pair, labels)| {
        let ((boot, epoch, _, stop, rev, build), (next_boot, next_epoch, reset, _, next_rev, next_build)) = (pair[0], pair[1]);
        boot == next_boot && epoch.checked_add((labels[1] - labels[0]) as u64) == Some(*next_epoch)
            && stop < reset && rev == next_rev && build == next_build
    })
}

fn values(w: &Window, i: usize) -> Vec<u64> {
    w.reference.iter().map(|r| r.counts[i]).collect()
}

fn describe(values: &[u64]) -> String {
    if values.is_empty() {
        return "unknown".into();
    }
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

fn write_validity(out: &mut String, view: &str, windows: &mut [Window], checks: &Checks, boot: &Boot, images: &[Option<Image>], identity: bool) {
    let draw: Vec<_> = windows.iter().map(|w| values(w, 2)).collect();
    let dispatch: Vec<_> = windows.iter().map(|w| values(w, 3)).collect();
    let a = boot.series.label_index("A").unwrap();
    let a2 = boot.series.label_index("A2").unwrap();
    let controls = [a, a2].into_iter().all(|i| {
        let w = &windows[i];
        w.complete && w.reference_ok && w.drops == Some(0) && w.fingerprints
    });
    let conditions = boot.series.entries();
    for (i, condition) in conditions.iter().enumerate().filter(|(_, c)| c.level != 0) {
        let name = condition.label;
        let offs = conditions.iter().zip(windows.iter()).filter(|(c, _)| c.level == 0).map(|(_, w)| w);
        let same_boot = windows[i].identity.as_ref().is_some_and(|on| offs.clone().all(|w| {
            w.identity.as_ref().is_some_and(|off| on.0 == off.0 && on.4 == off.4 && on.5 == off.5)
        }));
        let (frame_gate, ceiling) = if same_boot {
            frame_ceiling(&windows[i].cost, offs.map(|w| &w.cost))
        } else {
            ("insufficient", f64::NAN)
        };
        let on = windows[i].cost.mean;
        let historical = match (view, name) {
            ("4-2", "C") => 1_105.609,
            ("4-2", "U") => 1_471.612,
            ("4-2", "P") => 178.246,
            ("1-1", "O") => 146.503,
            ("1-1", "S") => 125.894,
            _ => f64::NAN,
        };
        let _ = writeln!(out, "OBS FRAME_LIMIT view={view} window={name} result={frame_gate} ceiling_ms={} on_ms={} on_over_off={} r1c_on_ms={}",
            show_ms(ceiling), show_ms(on), show_ms(2.0 * on / ceiling), show_ms(historical));
        if name == "E" {
            let _ = writeln!(out, "OBS VALID view={view} window={name} result=insufficient reason=empty_entry_diagnostic");
            continue;
        }
        if matches!(boot.series, Series::Diagnostic | Series::PacketDiagnostic) {
            let (result, reason) = match frame_gate {
                "fail" => ("fail", "observer_frame_over_2x"),
                "pass" => ("insufficient", "isolated_diagnostic"),
                _ => ("insufficient", "display_timing_denominator"),
            };
            let _ = writeln!(out, "OBS VALID view={view} window={name} result={result} reason={reason}");
            continue;
        }
        let mut triplet = [a, a2, i];
        triplet.sort_unstable();
        let consistent = identity && control_match(windows, triplet);
        let picture = checks.picture(view, name, boot, images);
        let (draw_spread, draw_ok) = envelope(&draw[a], &draw[a2], &draw[i]);
        let (dispatch_spread, dispatch_ok) = envelope(&dispatch[a], &dispatch[a2], &dispatch[i]);
        let window = &mut windows[i];
        let (result, reason) = if frame_gate == "fail" {
            ("fail", "observer_frame_over_2x")
        } else if frame_gate == "insufficient" {
            ("insufficient", "display_timing_denominator")
        } else if !boot.notes || boot.focus.is_none() {
            ("insufficient", "fixed_view_or_focus")
        } else if !consistent {
            ("insufficient", "capture_or_build_identity")
        } else if !controls {
            ("insufficient", "count_controls")
        } else if window.drops.is_some_and(|d| d != 0) || !window.fingerprints || picture == "fail" {
            ("fail", "drops_fingerprint_or_picture")
        } else if !window.reference_ok {
            ("insufficient", "count_brackets")
        } else if !window.complete || !window.queues {
            ("insufficient", "capture_or_executor_evidence")
        } else if picture != "pass" {
            ("insufficient", "picture_evidence")
        } else if !draw_ok || !dispatch_ok {
            ("fail", "outside_count_envelope")
        } else {
            ("pass", "matched")
        };
        window.summary.valid = result == "pass";
        let focus = match boot.focus { Some(true) => "focused", Some(false) => "unfocused", None => "unknown" };
        let _ = writeln!(out,
            "OBS VALID view={view} window={name} result={result} reason={reason} focus={focus} picture={picture} draw_spread={draw_spread} draw_on={} dispatch_spread={dispatch_spread} dispatch_on={}",
            describe(&draw[i]), describe(&dispatch[i])
        );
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
        let count = |n: u64| if s.valid { n.to_string() } else { "unknown".into() };
        let fraction = |n, d| if s.valid { pct(n, d) } else { "unknown".into() };
        let elapsed = |n| if s.valid { show_ms(ms(n, w.hz)) } else { "unknown".into() };
        let _ = writeln!(
            out,
            "OBS DIRECTION view={view} kind={name} explained={} executed={} count_pct={} target_explained_ms={} target_total_ms={} target_pct={} target=99.00 result={result}",
            count(cover.explained),
            count(cover.executed),
            fraction(cover.explained.into(), cover.executed.into()),
            elapsed(time.explained),
            elapsed(time.total),
            fraction(time.explained, time.total)
        );
    }
    for (k, name) in [(DRAW, "draw"), (DISPATCH, "dispatch"), (SIDE, "side_effect"), (U, "residual"), (U, "all")] {
        for c in TARGETS {
            let time = class_targets(s, name, k, c);
            let ticks = |n: u128| if s.valid { n.to_string() } else { "unknown".into() };
            let elapsed = |n| if s.valid { show_ms(ms(n, w.hz)) } else { "unknown".into() };
            let _ = writeln!(
                out,
                "OBS DIRECTION_CLASS view={view} kind={name} class={} explained_ticks={} total_ticks={} explained_ms={} total_ms={} pct={}",
                class(c), ticks(time.explained), ticks(time.total), elapsed(time.explained), elapsed(time.total),
                if s.valid { pct(time.explained, time.total) } else { "unknown".into() }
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
        let show = |n: u64, valid| if valid { n.to_string() } else { "unknown".into() };
        let both = a.summary.valid && b.summary.valid;
        let _ = writeln!(
            out,
            "OBS STAGE family={family} view42_executed={} view42_unexplained={} view42_ambiguous={} view11_executed={} view11_unexplained={} view11_ambiguous={} unchecked_values={} unresolved_effects={} unresolved_resources={} result={result}",
            show(x.cover.executed, a.summary.valid),
            show(x.cover.unexplained(), a.summary.valid),
            show(x.cover.ambiguous, a.summary.valid),
            show(y.cover.executed, b.summary.valid),
            show(y.cover.unexplained(), b.summary.valid),
            show(y.cover.ambiguous, b.summary.valid),
            show(unchecked, both), show(effects, both), show(resources, both)
        );
    }
    if a.summary.family.is_empty() && b.summary.family.is_empty() {
        let _ = writeln!(
            out,
            "OBS STAGE family=unknown view42_executed=unknown view42_unexplained=unknown view42_ambiguous=unknown view11_executed=unknown view11_unexplained=unknown view11_ambiguous=unknown unchecked_values=unknown unresolved_effects=unknown unresolved_resources=unknown result=invalid"
        );
    }
}

fn frame_ceiling<'a>(on: &Cost, offs: impl IntoIterator<Item = &'a Cost>) -> (&'static str, f64) {
    let hz = on.frequency;
    let Some(on_ticks) = on.interval_sum_ticks.filter(|_| hz != 0 && on.n == 8) else {
        return ("insufficient", f64::NAN);
    };
    let mut off_count = 0u128;
    let mut off_ticks = 0u128;
    for off in offs {
        let Some(ticks) = off.interval_sum_ticks.filter(|_| off.n == 8 && off.frequency == hz) else {
            return ("insufficient", f64::NAN);
        };
        off_count += 1;
        off_ticks += ticks;
    }
    if off_ticks == 0 {
        return ("insufficient", f64::NAN);
    }
    let ceiling = 2_000.0 * off_ticks as f64 / (8.0 * off_count as f64 * hz as f64);
    (if on_ticks * off_count <= off_ticks * 2 { "pass" } else { "fail" }, ceiling)
}

fn bracket_price(left: &Cost, on: &Cost, right: &Cost, limit_ns: u64, eligible: bool) -> (f64, f64, f64, &'static str) {
    let hz = left.frequency;
    let spread = right.interval_sum_ticks.zip(left.interval_sum_ticks).map(|(r, l)| r as i128 - l as i128);
    let drift = spread.filter(|_| hz != 0 && right.frequency == hz)
        .map_or(f64::NAN, |n| n as f64 * 1_000.0 / (8.0 * hz as f64));
    if !eligible {
        return (drift, f64::NAN, f64::NAN, "view_focus_or_identity");
    }
    if hz == 0 || [left, on, right].iter().any(|c| c.n != 8 || c.frequency != hz || !c.mean.is_finite() || c.mean <= 0.0) {
        return (drift, f64::NAN, f64::NAN, "missing_matched_intervals");
    }
    let Some(spread) = spread else { return (drift, f64::NAN, f64::NAN, "missing_matched_intervals") };
    if spread.unsigned_abs() * 1_000_000_000 > u128::from(limit_ns) * 8 * u128::from(hz) {
        return (drift, f64::NAN, f64::NAN, "off_drift");
    }
    let baseline = (left.mean + right.mean) / 2.0;
    (drift, baseline, on.mean - baseline, "matched")
}

fn write_cost(out: &mut String, view: &str, windows: &[Window], boot: &Boot, checks: &Checks, images: &[Option<Image>]) {
    let limit_ns = if view == "4-2" { 1_840_750 } else { 1_126_875 };
    let limit = limit_ns as f64 / 1_000_000.0;
    let conditions = boot.series.entries();
    let mut deltas = Vec::new();
    for i in (1..conditions.len() - 1).filter(|&i| conditions[i].level != 0) {
        let name = conditions[i].label;
        let (l, r) = match name {
            "E" => ("X", "A"),
            "O" => ("A", "A2"),
            "S" => ("A2", "A3"),
            _ => (conditions[i - 1].label, conditions[i + 1].label),
        };
        let [l, r] = [l, r].map(|label| boot.series.label_index(label).unwrap());
        let indices = [l, i, r];
        let [left, on, right] = indices.map(|n| &windows[n].cost);
        let eligible = boot.notes && boot.focus.is_some() && control_match(windows, indices);
        let (drift, baseline, delta, reason) = bracket_price(left, on, right, limit_ns, eligible);
        deltas.push((name, delta));
        let result = if delta.is_finite() { "pass" } else { "insufficient" };
        let _ = writeln!(out,
            "OBS COST view={view} window={name} result={result} reason={reason} left={} left_ms={} on_ms={} right={} right_ms={} drift_ms={} spread_ms={limit:.6} baseline_ms={} delta_ms={} delta_pct={}",
            conditions[l].label, show_ms(left.mean), show_ms(on.mean), conditions[r].label, show_ms(right.mean), show_ms(drift),
            show_ms(baseline), show_ms(delta), show_ms(delta * 100.0 / baseline)
        );
        if name == "E" {
            let priced = windows[i].entry_hits.filter(|_| delta.is_finite()
                && indices.iter().all(|&n| windows[n].fingerprints)
                && checks.entry_pictures(boot, images));
            let ns = priced.map_or(f64::NAN, |hits| 8.0 * delta * 1_000_000.0 / hits as f64);
            let hits = windows[i].entry_hits.map_or_else(|| "unknown".into(), |n| n.to_string());
            let _ = writeln!(out,
                "OBS ENTRY_COST view={view} window=E result={} scored_hits={hits} ns_per_hit={}",
                if ns.is_finite() { "pass" } else { "insufficient" }, show_ms(ns),
            );
        }
    }
    if let [Some(o), Some(s)] = ["O", "S"].map(|name| boot.series.label_index(name)) {
        let delta = |label| deltas.iter().find(|&&(name, _)| name == label).map_or(f64::NAN, |&(_, n)| n);
        detail(out, view, "all", "frame_delta", &format!(
            "S_minus_O_ms={},incremental_signature_ms={}",
            show_ms(windows[s].cost.mean - windows[o].cost.mean), show_ms(delta("S") - delta("O"))
        ));
    } else {
        let probes: Vec<_> = conditions.iter().zip(windows).filter(|(c, _)| c.level != 0).collect();
        let reproduced: Vec<_> = probes.iter().zip(&deltas)
            .filter(|((_, w), (_, delta))| delta.is_finite() && w.cost.title_late_max >= 1_000.0)
            .map(|((c, _), _)| c.label).collect();
        let outcome = if !reproduced.is_empty() {
            reproduced.join(",")
        } else if probes.iter().zip(&deltas).all(|((_, w), (_, delta))| delta.is_finite() && w.cost.title_late_max.is_finite()) {
            "none_reproduced".into()
        } else {
            "insufficient".into()
        };
        detail(out, view, "all", "isolated_title_late_over_one_second", &outcome);
    }
}

fn write_measurements(out: &mut String, view: &str, windows: &[Window], checks: &Checks, boot: &Boot, images: &[Option<Image>]) {
    detail(out, view, "all", "capture_order", if boot.published_in_order { "published_before_done" } else { "incomplete" });
    for (i, w) in windows.iter().enumerate() {
        let name = boot.series.entries()[i].label;
        let c = &w.cost;
        let _ = writeln!(out,
            "OBS FRAME view={view} window={name} matched={} mean_ms={} median_ms={} p95_ms={} gpu_ms={} gfx_cp_ms={} cp_cpu_ms={} worker_wait_ms={} slot_wait_ms={} other_queue_wait_ms={} title_late_ms={} max_title_late_ms={} status={}",
            c.n, show_ms(c.mean), show_ms(c.median), show_ms(c.p95), show_ms(c.gpu), show_ms(c.cp),
            show_ms(c.cp_cpu), show_ms(c.worker), show_ms(c.slot), show_ms(c.foreign),
            show_ms(c.title_late), show_ms(c.title_late_max), c.reason
        );
        if let Some(check) = checks.get(view, name) {
            detail(out, view, name, "picture_judgment", &format!(
                "focus={},judgment={},mean_abs_diff={:.6},share_over_8={:.6},note={}",
                token(&check.focus), token(&check.picture), check.difference, check.share, token(&check.note)
            ));
        }
        if matches!(name, "O" | "S") {
            if let Some([floor, a, a2]) = measure::picture_differences(boot.series, name, images) {
                detail(out, view, name, "picture_differences", &format!(
                    "floor_mean={:.6},floor_share_over_8={:.6},A_mean={:.6},A_share_over_8={:.6},A2_mean={:.6},A2_share_over_8={:.6}",
                    floor[0], floor[1], a[0], a[1], a2[0], a2[1]
                ));
            }
        }
        for (k, label) in [(2, "draw"), (3, "dispatch")] {
            let values = values(w, k);
            let mean = if values.len() == 8 && !values.contains(&U) {
                values.iter().map(|&n| n as f64).sum::<f64>() / 8.0
            } else {
                f64::NAN
            };
            detail(out, view, name, "count_mean", &format!("kind={label},values={},mean={}", describe(&values), show_ms(mean)));
        }
    }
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
    let a_boot = Boot::load(view42, "4-2");
    let b_boot = Boot::load(view11, "1-1");
    let a_images = a_boot.images(view42);
    let b_images = b_boot.images(view11);
    let mut a = load_view(view42, "4-2", &a_boot);
    let mut b = load_view(view11, "1-1", &b_boot);
    let a_identity = a_boot.series.label_index("A").and_then(|i| a[i].identity.as_ref());
    let b_identity = b_boot.series.label_index("A").and_then(|i| b[i].identity.as_ref());
    let same_revision = a_identity.zip(b_identity).is_some_and(|(a, b)| a.0 != b.0 && a.4 == b.4 && a.5 == b.5);
    let mut output = String::new();
    write_validity(&mut output, "4-2", &mut a, &checks, &a_boot, &a_images, same_revision);
    write_cost(&mut output, "4-2", &a, &a_boot, &checks, &a_images);
    write_validity(&mut output, "1-1", &mut b, &checks, &b_boot, &b_images, same_revision);
    write_cost(&mut output, "1-1", &b, &b_boot, &checks, &b_images);
    let absent = Window::default();
    let a_o = a_boot.series.label_index("O").map_or(&absent, |i| &a[i]);
    let b_o = b_boot.series.label_index("O").map_or(&absent, |i| &b[i]);
    write_direction(&mut output, "4-2", a_o);
    write_direction(&mut output, "1-1", b_o);
    write_stage(&mut output, a_o, b_o);
    for (view, windows, boot, images) in [("4-2", a, a_boot, a_images), ("1-1", b, b_boot, b_images)] {
        for (w, condition) in windows.iter().zip(boot.series.entries()) {
            let label = condition.label;
            if matches!(label, "O" | "S") && !w.summary.valid {
                detail(&mut output, view, label, "window_credit", "none_diagnostic_counts_only");
            }
            output.push_str(&w.detail);
        }
        if let Some(o) = boot.series.label_index("O") {
            write_detail(&mut output, view, &windows[o]);
            write_wall(&mut output, view, &windows[o]);
        }
        write_measurements(&mut output, view, &windows, &checks, &boot, &images);
    }
    Ok(output)
}
