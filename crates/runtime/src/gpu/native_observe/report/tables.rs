use super::super::{Row, Tag, U, code, code::disposition as d, visibility as vis};
use super::reconcile::{Intervals, Join, Lower, kind, within};
use super::resources::Resources;
use super::wire::Capture;
use super::{class, detail, dimension, hex, ms, num, pct, site};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt::Write;

#[derive(Default)]
struct Counts {
    packets: u64,
    expanded: u64,
    executed: u64,
    noop: u64,
    rejected: u64,
    discarded: u64,
    replacement: u64,
    unknown: u64,
    vk_calls: u128,
    vk_unknown: u64,
}

pub(super) fn print_lower(out: &mut String, view: &str, cap: &Capture, lower: &Lower) {
    let mut counts = BTreeMap::<_, Counts>::new();
    for r in cap.rows.iter().filter(|r| r.tag == Tag::Packet as u16) {
        let origin = lower.origins.get(&r.id);
        let flip = if super::super::has_accepted_edges(cap.meta.version) { origin.and_then(|o| o.cohort(cap)) } else { cap.flip(r.tick) };
        let Some(flip) = flip.filter(|n| cap.flips.iter().any(|f| f.n == *n)) else { continue };
        counts.entry((flip, origin.map(|o| o.q), r.w[6])).or_default().packets += 1;
    }
    for c in &lower.commands {
        let Some(flip) = c.flip else { continue };
        let q = (c.origin.q != U).then_some(c.origin.q);
        let row = counts.entry((flip, q, c.kind)).or_default();
        row.expanded += (c.ordinal != U) as u64;
        row.executed += c.executed as u64;
        row.noop += (c.outcome == d::NO_OP) as u64;
        row.rejected += matches!(c.outcome, d::REJECTED | d::TRUNCATED | d::INVALID | d::UNSUPPORTED | d::FAILED) as u64;
        row.discarded += c.discarded as u64;
        row.replacement += (c.outcome == d::SUBSTITUTE && c.executed) as u64;
        row.unknown += (c.executed && c.count == U || c.ordinal == U && matches!(c.outcome, d::PENDING | d::KEPT)) as u64;
        if c.recorded {
            if let Some(calls) = c.vk_calls {
                row.vk_calls += u128::from(calls);
            } else {
                row.vk_unknown += 1;
            }
        }
    }
    let mut sums = BTreeMap::<_, Counts>::new();
    for ((flip, q, k), c) in counts {
        let sum = sums.entry((flip, k)).or_default();
        sum.packets += c.packets;
        sum.expanded += c.expanded;
        sum.executed += c.executed;
        sum.noop += c.noop;
        sum.rejected += c.rejected;
        sum.discarded += c.discarded;
        sum.replacement += c.replacement;
        sum.unknown += c.unknown;
        sum.vk_calls += c.vk_calls;
        sum.vk_unknown += c.vk_unknown;
        lower_line(out, view, flip, &num(q.unwrap_or(U)), k, &c);
    }
    for ((flip, k), c) in sums {
        lower_line(out, view, flip, "all", k, &c);
    }
}

fn lower_line(out: &mut String, view: &str, flip: u64, q: &str, k: u64, c: &Counts) {
    let vk_calls = if c.vk_unknown == 0 { c.vk_calls.to_string() } else { format!("{}+unknown", c.vk_calls) };
    let _ = writeln!(
        out,
        "OBS LOWER view={view} flip={flip} q={q} kind={} packets={} expanded={} executed={} vk_calls={vk_calls} noop={} rejected={} discarded={} replacement={} unknown_card_count={}",
        kind(k),
        c.packets,
        c.expanded,
        c.executed,
        c.noop,
        c.rejected,
        c.discarded,
        c.replacement,
        c.unknown
    );
}

#[derive(Default)]
struct Upper {
    entered: u64,
    candidates: u64,
    spans: u64,
    explained: u64,
    writer_only: u64,
    ambiguous: u64,
    unmatched: u64,
    rejected: u64,
}

fn upper(out: &mut String, view: &str, cap: &Capture, lower: &Lower) {
    let mut counters = BTreeMap::<_, Upper>::new();
    let mut used = HashMap::<u64, u64>::new();
    let mut spans = HashMap::<u64, BTreeMap<u64, u64>>::new();
    for r in cap.rows.iter().filter(|r| r.tag == Tag::Span as u16) {
        if let Some(u) = cap.ancestor(r, Tag::Upper) {
            *spans.entry(u.id).or_default().entry(r.w[5]).or_default() += 1;
        } else if let Some(flip) = cap.flip(r.tick) {
            let c = counters.entry((flip, r.w[4], U, r.w[5])).or_default();
            c.spans += 1;
            let flags = r.w[7];
            c.writer_only += (flags != U
                && flags & (code::span::WRITTEN | code::span::CALLER_VERIFIED)
                    == code::span::WRITTEN | code::span::CALLER_VERIFIED) as u64;
            c.rejected += (flags != U && flags & code::span::ALLOC_FAILED != 0) as u64;
        }
    }
    for c in lower.commands.iter().filter(|c| c.executed && c.flip.is_some()) {
        let site_id = site(cap, c.join).unwrap_or(c.writer_site);
        let family = c.family.parse::<u64>().unwrap_or(U);
        let row = counters.entry((c.flip.unwrap(), site_id, family, c.kind)).or_default();
        match c.join {
            Join::Explained(owner) => {
                row.explained += 1;
                *used.entry(owner).or_default() += 1;
            }
            Join::Incomplete(owner) => {
                *used.entry(owner).or_default() += 1;
            }
            Join::Ambiguous => row.ambiguous += 1,
            Join::WriterOnly => row.writer_only += 1,
            Join::Unowned => {}
        }
    }
    for r in cap.rows.iter().filter(|r| r.tag == Tag::Upper as u16) {
        let Some(flip) = cap.flip(r.tick) else { continue };
        let family = cap.children(r.id, Tag::Identity).map(|i| i.w[6]).collect::<BTreeSet<_>>();
        let family = if family.len() == 1 { *family.first().unwrap() } else { U };
        match spans.get(&r.id) {
            Some(kinds) => {
                for (&k, &n) in kinds {
                    let c = counters.entry((flip, r.w[0], family, k)).or_default();
                    c.entered += 1;
                    c.candidates += 1;
                    c.spans += n;
                    c.unmatched += (used.get(&r.id).copied().unwrap_or(0) == 0) as u64;
                }
            }
            None => {
                let c = counters.entry((flip, r.w[0], family, U)).or_default();
                c.entered += 1;
                c.candidates += 1;
                c.unmatched += 1;
            }
        }
    }
    for ((flip, site, family, k), c) in counters {
        let _ = writeln!(
            out,
            "OBS UPPER view={view} flip={flip} site={} family={} kind={} entered={} candidates={} spans={} explained={} writer_only={} ambiguous={} unmatched={} rejected={}",
            hex(site),
            num(family),
            kind(k),
            c.entered,
            c.candidates,
            c.spans,
            c.explained,
            c.writer_only,
            c.ambiguous,
            c.unmatched,
            c.rejected
        );
    }
    let cb = cap
        .rows
        .iter()
        .filter(|r| r.tag == Tag::Buffer as u16 && r.w[4] != U)
        .map(|r| (r.w[0], r.w[4]))
        .collect::<BTreeSet<_>>()
        .len();
    let no_cursor = cap.rows.iter().filter(|r| r.tag == Tag::Gap as u16 && r.w[0] == 0x201 && cap.flip(r.tick).is_some()).count();
    let material_unknown =
        cap.rows.iter().filter(|r| r.tag == Tag::Identity as u16 && r.w[4] == U && cap.flip(r.tick).is_some()).count();
    let mut origins = BTreeMap::<u64, [u64; 5]>::new();
    for c in lower.commands.iter().filter(|c| c.flip.is_some()) {
        let o = origins.entry(c.kind).or_default();
        o[0] += c.copied as u64;
        o[1] += c.patched as u64;
        o[2] += c
            .origin
            .path
            .last()
            .is_some_and(|p| p[4] > 1 && p[4] != U && cap.get(c.origin.packet).is_some_and(|r| p[4] != r.w[7]))
            as u64;
        o[3] += matches!(c.join, Join::Unowned | Join::WriterOnly) as u64;
        o[4] += (c.reason == "copy_origin_unknown") as u64;
    }
    for (k, [copied, patched, replayed, no_activation, copy_unknown]) in origins {
        let _ = writeln!(
            out,
            "OBS ORIGIN view={view} kind={} cb_epochs={cb} copied={copied} patched={patched} replayed={replayed} no_cursor={no_cursor} no_activation={no_activation} copy_unknown={copy_unknown} material_unknown={material_unknown}",
            kind(k)
        );
    }
}

#[derive(Default)]
struct Sync {
    ranges: u64,
    bytes: u128,
    waits: u64,
    ticks: u128,
}

struct Writers<'a>(Intervals<&'a Row>);

impl<'a> Writers<'a> {
    fn new(cap: &'a Capture) -> Self {
        let committed = cap
            .rows
            .iter()
            .filter(|r| r.tag == Tag::Sync as u16 && r.w[7] == code::sync::COMMITTED_WRITE)
            .filter_map(|r| super::wire::range(r.w[4], r.w[5]).map(|range| (range, r)))
            .collect();
        Self(Intervals::new(committed))
    }

    fn find(&self, seq: u64, base: u64, bytes: u64, queue: u64) -> Option<(u64, u64)> {
        if seq == U || seq == 0 {
            return None;
        }
        let range = super::wire::range(base, bytes)?;
        let mut values = self
            .0
            .query(&range)
            .filter(|(written, r)| {
                r.w[1] == seq && r.w[0] != U && r.w[6] != U && (queue == U || queue == r.w[0]) && within(written, &range)
            })
            .map(|(_, r)| (r.w[0], r.w[6]))
            .collect::<BTreeSet<_>>();
        if values.len() == 1 { values.pop_first() } else { None }
    }
}

fn sync(out: &mut String, view: &str, cap: &Capture, writers: &Writers<'_>) {
    let mut rows = BTreeMap::<_, Sync>::new();
    let hz = cap.meta.frequency;
    let mut batch_waits = [(0u64, 0u128); 2];
    let mut unresolved_queue = 0;
    for r in cap.rows.iter().filter(|r| r.tag == Tag::Sync as u16) {
        let Some(flip) = cap.flip(r.tick) else { continue };
        let [producer, sequence, consumer, kind, base, bytes, _, reason] = r.w;
        let producer = writers.find(sequence, base, bytes, producer).map_or(producer, |(q, _)| q);
        let row = rows.entry((flip, producer, consumer, kind, reason)).or_default();
        if super::wire::range(base, bytes).is_some() {
            row.ranges += 1;
            row.bytes += u128::from(bytes);
        }
        for wait in cap.children(r.id, Tag::Wait).filter(|w| w.w[6] != U && w.w[6] != 0) {
            row.waits += 1;
            row.ticks += u128::from(wait.w[6]);
            let bucket = match reason {
                code::sync::SLOT => Some(0),
                code::sync::LATEST_WRITER if producer == U || consumer == U => {
                    unresolved_queue += 1;
                    None
                }
                code::sync::LATEST_WRITER if producer != consumer => Some(1),
                _ => None,
            };
            if let Some(bucket) = bucket {
                batch_waits[bucket].0 += 1;
                batch_waits[bucket].1 += u128::from(wait.w[6]);
            }
        }
    }
    for ((flip, producer, consumer, k, reason), r) in rows {
        let _ = writeln!(
            out,
            "OBS SYNC view={view} flip={flip} class=buffer_texture_sync producer={} consumer={} kind={} reason={} ranges={} bytes={} waits={} wait_ms={:.3} class_ms=unknown",
            num(producer),
            num(consumer),
            kind(k),
            num(reason),
            r.ranges,
            r.bytes,
            r.waits,
            ms(r.ticks, hz)
        );
    }
    for (i, (k, (n, ticks))) in ["batch_slot", "other_queue"].into_iter().zip(batch_waits).enumerate() {
        let waits = if i == 1 && unresolved_queue != 0 { format!("{n}+{unresolved_queue}_unattributed") } else { n.to_string() };
        let _ = writeln!(
            out,
            "OBS BATCHWAIT view={view} kind={k} waits={waits} ms_per_flip={:.3}",
            ms(ticks, hz) / cap.flips.len() as f64
        );
    }
}

#[derive(Default)]
struct Vis {
    entries: u64,
    ranges: u64,
    requested: u128,
    loaded: u128,
    unknown_returns: u64,
    waits: u64,
    ticks: u128,
    timeouts: u64,
    held: u64,
    unknown_writer: u64,
}

fn visibility(out: &mut String, view: &str, cap: &Capture, writers: &Writers<'_>) {
    let mut rows = BTreeMap::<_, Vis>::new();
    let mut site = BTreeMap::<u64, [u64; 8]>::new();
    for r in cap.rows.iter().filter(|r| r.tag == Tag::Visibility as u16) {
        let Some(flip) = cap.flip(r.tick) else { continue };
        let [rva, evidence, base, bytes, _, mut writer, mut version, _] = r.w;
        let mut held = false;
        if evidence == vis::TITLE_COMPARE {
            for r in cap.children(r.id, Tag::Words).filter(|w| w.w[1] == 0) {
                if r.w[0] == vis::DEPTH_COMPARE {
                    held |= cap.definition(r.id, vis::DEPTH_COMPARE).is_some_and(|w| w.get(2) == Some(&1));
                } else if r.w[0] == vis::DEPTH_WRITER {
                    if let Some(def) = cap.definition(r.id, vis::DEPTH_WRITER) {
                        if let [gate, completed, candidate, state] = def.as_slice() {
                            let sequence = match *state {
                                vis::FAST if gate <= completed => *gate,
                                vis::ALREADY_COMPLETE | vis::WAITED => *candidate,
                                _ => U,
                            };
                            if let Some(resolved) = writers.find(sequence, base, bytes, U) {
                                (writer, version) = resolved;
                            }
                        }
                    }
                }
            }
            if held {
                (writer, version) = (U, U);
            }
        }
        let consumer = match evidence {
            1 | 3 | 4 | 7 => "title",
            5 | 6 => "helper",
            2 | 9..=14 => "port",
            _ => "unknown",
        };
        let row = rows.entry((flip, rva, consumer, writer, version)).or_default();
        let counts = site.entry(rva).or_default();
        let range = super::wire::range(base, bytes).is_some();
        row.ranges += range as u64;
        row.unknown_writer += (range && writer == U) as u64;
        match evidence {
            1 => {
                row.entries += 1;
                counts[0] += 1;
                if range {
                    row.loaded += u128::from(bytes);
                }
                row.held += held as u64;
            }
            2 | 11..=14 => counts[4] += 1,
            3 => row.entries += 1,
            4 => counts[1] += 1,
            5 => {
                counts[2] += 1;
                row.entries += 1;
                row.unknown_returns += 1;
                if bytes != U {
                    row.requested += u128::from(bytes);
                }
            }
            7 | 8 => counts[6] += 1,
            9 | 10 => counts[7] += 1,
            _ => {}
        }
        for w in cap.children(r.id, Tag::Wait).filter(|w| w.w[6] != 0 && w.w[6] != U && w.w[0] != vis::WALK_DECISION) {
            row.waits += 1;
            row.ticks += u128::from(w.w[6]);
            row.timeouts += (w.w[7] == vis::TIMED_OUT) as u64;
        }
    }
    for ((flip, rva, consumer, producer, version), r) in rows {
        let _ = writeln!(
            out,
            "OBS VIS view={view} flip={flip} site={} consumer={consumer} producer={} version={} entries={} ranges={} requested_bytes={} confirmed_load_bytes={} returned_bytes=0 unknown_returns={} waits={} wait_ms={:.3} timeouts={} held={} unknown_writer={}",
            hex(rva),
            num(producer),
            num(version),
            r.entries,
            r.ranges,
            r.requested,
            r.loaded,
            r.unknown_returns,
            r.waits,
            ms(r.ticks, cap.meta.frequency),
            r.timeouts,
            r.held,
            r.unknown_writer
        );
    }
    for (rva, [compare, walk, requests, completions, reads, labels, faults, releases]) in site {
        let _ = writeln!(
            out,
            "OBS VIS_EVIDENCE view={view} site={} title_compares={compare} walk_extents={walk} helper_requests={requests} helper_completions={completions} port_reads={reads} label_waits={labels} c4_faults={faults} explicit_releases={releases}",
            hex(rva)
        );
    }
}

pub(super) fn print_aux(out: &mut String, view: &str, cap: &Capture, lower: &Lower, resources: &Resources) {
    upper(out, view, cap, lower);
    let writers = Writers::new(cap);
    visibility(out, view, cap, &writers);
    sync(out, view, cap, &writers);
    for ((flip, q, k, name), r) in &resources.uses {
        let (covered, known, unknown) = r.generations();
        let _ = writeln!(
            out,
            "OBS RESOURCE view={view} flip={flip} q={} kind={} resource={name} uses_ready={} uses_total={} generations_ready={covered} generations_known={known} unknown_generation_candidates={unknown} first_seen={} first_before_ready={} first_bind_only={} created_unused={} late_write={} reused={} missing_free={}",
            num(*q),
            kind(*k),
            r.ready,
            r.all,
            r.first_seen,
            r.first_before_ready,
            r.first_bind_only,
            r.created_unused,
            r.late_write,
            r.reused,
            r.missing_free
        );
        detail(
            out,
            view,
            &cap.meta.label,
            "resource",
            &format!(
                "flip={flip},q={},kind={},resource={name},uses_pct={},generation_pct={},first_since_boundary=unknown,first_lifetime=unknown",
                num(*q),
                kind(*k),
                pct(r.ready.into(), r.all.into()),
                if unknown == 0 { pct(covered as u128, known as u128) } else { "indeterminate".into() }
            ),
        );
    }
    for (&publisher, p) in &resources.pubs {
        let _ = writeln!(
            out,
            "OBS PUBLISH view={view} publisher={} published={} ranges={} bytes={} used={} partial={} retired={} left_censored={} unknown_order={}",
            match publisher {
                1 => "shader".into(),
                2 => "texture_chunk".into(),
                n => num(n),
            },
            p.published,
            p.ranges,
            p.bytes,
            p.used,
            p.partial,
            p.retired,
            p.left_censored,
            p.unknown_order
        );
        detail(
            out,
            view,
            &cap.meta.label,
            "publisher",
            &format!("publisher={},no_observed_use={}", num(publisher), p.published - p.used),
        );
    }
}

pub(super) fn print_repeat(out: &mut String, view: &str, cap: &Capture, lower: &Lower) {
    let repeats = super::repeat::collect(cap, lower);
    for ((flip, q, family, k, c, component), r) in repeats.counts {
        let q = dimension(q);
        let component = ["program", "bound", "both"][component];
        let _ = writeln!(
            out,
            "OBS REPEAT view={view} flip={} q={q} family={family} kind={} class={} component={component} same={} changed={} unknown_signature={} ambiguous_occurrence={} no_previous={} comparable={} all_executed={} pct_all={} pct_comparable={}",
            dimension(flip),
            kind(k),
            class(c),
            r.same,
            r.changed,
            r.unknown,
            r.ambiguous,
            r.no_previous,
            r.comparable(),
            r.all(),
            pct(r.same.into(), r.all().into()),
            pct(r.same.into(), r.comparable().into())
        );
    }
    for ((identity_kind, identity, family, k), r) in repeats.distinct {
        let _ = writeln!(
            out,
            "OBS DISTINCT view={view} identity_kind={identity_kind} identity={identity} family={family} kind={} uses={} program_distinct={} bound_distinct={} pair_distinct={} incomplete={}",
            kind(k),
            r.uses,
            r.program.len(),
            r.bound.len(),
            r.pair.len(),
            r.incomplete
        );
    }
    detail(out, view, &cap.meta.label, "digest_collisions", &repeats.digest_collisions.to_string());
    let mut prices = BTreeMap::new();
    for row in &cap.rows {
        let [kind, start, len, component, slots, changing, rounds, ticks] = row.w;
        if row.tag == Tag::Words as u16 && kind == code::words::PRICE && start == 0 && len == 5
            && rounds != 0 && ticks != U && cap.meta.frequency != 0
        {
            let ns = ticks as f64 * 1e9 / (cap.meta.frequency as f64 * rounds as f64);
            prices.insert((component, slots, changing), ns);
            detail(out, view, &cap.meta.label, "encoder_price",
                &format!("component={component},slots={slots},changing={changing},ns={ns:.2}"));
        }
    }
    let mut mix = BTreeMap::<u64, u64>::new();
    let mut commands = 0;
    let mut unknown = 0;
    for cmd in lower.commands.iter().filter(|c| c.executed && c.kind < code::kind::SIDE_EFFECT && c.flip.is_some()) {
        commands += 1u64;
        let mut rows = cap.children(cmd.id, Tag::Signature).filter(|r| r.w[0] == code::signature::BOUND);
        match (rows.next(), rows.next()) {
            (Some(r), None) if r.w[5] != U => *mix.entry(r.w[5]).or_default() += 1,
            _ => unknown += 1,
        }
    }
    let mean = |component| -> Option<f64> {
        if unknown != 0 || commands == 0 { return None; }
        let mut total = 0.0;
        for (&slots, &count) in &mix {
            let bucket = [1, 8, 32, 128].into_iter().find(|&n| n >= slots)?;
            total += prices.get(&(component, bucket, 1))? * count as f64;
        }
        Some(total / commands as f64)
    };
    let stage = mean(code::signature::PROGRAM).unwrap_or(f64::NAN);
    let bound = mean(code::signature::BOUND).unwrap_or(f64::NAN);
    let slots = if unknown == 0 && commands != 0 {
        mix.iter().map(|(&s, &n)| s as f64 * n as f64).sum::<f64>() / commands as f64
    } else { f64::NAN };
    let estimate = (stage + bound) * commands as f64 / (1e6 * cap.flips.len() as f64);
    detail(out, view, &cap.meta.label, "price_projection",
        &format!("changing_keys,next_measured_slot_bucket,unknown_slots={unknown},commands={commands}"));
    let _ = writeln!(out, "OBS PRICE view={view} slots_per_command={slots:.2} stage_ns={stage:.2} bound_ns={bound:.2} projected_recorder_ms_per_flip={estimate:.3} signature_level=2");
}
